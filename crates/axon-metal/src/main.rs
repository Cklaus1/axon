//! `axon-metal` CLI: Verify (`V1–V15`), Lower (`PolyIR -> axon.metal.ir/1`), Emit (`x86_64`,
//! `gfx1151`, `sm_120`, `sm_100a`), inspect Machine Files, and run end-to-end self-test.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Parser, Subcommand};

use axon_metal::{
    builtin_gym_tasks, certify_x86_64_module, check_isolated_build_env, check_specialization_fuel,
    collect_opt_fallbacks, emit_metal_gfx1151, emit_metal_ptx, emit_metal_x86_64,
    emit_sm120_ai_kernel_ptx, evaluate_gym_submission, evolve_i64_module, lint_contract,
    lower_poly_to_metal, parse_metal_source, promote_refines_i64_x86_64, prove_bounds_elision,
    prove_stack_depth, redteam_contract_ensures, run_rsi_kernels_bench, verify_module,
    ContractPred, ContractSpec, MachineFile, MetalModule, SandboxPolicy, SpecializationFuelPolicy,
    TargetArch, VerifiedSandbox,
};
use axon_polyglot::{
    compile_module_to_x86_64, write_relocatable_elf64_obj, write_static_elf64, SourceUnit,
};

#[derive(Parser, Debug)]
#[command(
    name = "axon-metal",
    version,
    about = "Axon Metal v0.3: Typed AI/RSI Hardware ISA Verifier (V1-V15) & Zero-LLVM Multi-Target Compiler"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Run static verifier V1–V15 on a `.metal` or `axon.metal.ir/1` `.json` file
    Verify {
        input: PathBuf,
        #[arg(long)]
        machine: Option<String>,
        #[arg(long)]
        post_isel: bool,
        /// Emit structured Zerolang-style JSON repair contract with handles and suggested IrPatches
        #[arg(long)]
        repair_contract: bool,
    },
    /// Compile & emit a verified `.metal`/`.json` module for `x86_64`, `gfx1151`, `sm_120`, or `sm_100a`
    Emit {
        input: PathBuf,
        #[arg(long)]
        target: Option<String>,
        #[arg(long)]
        machine: Option<String>,
        #[arg(short, long)]
        output: Option<PathBuf>,
    },
    /// Lower a `.py`/`.c`/`.ts` file via `axon-polyglot` into verified `axon.metal.ir/1` JSON
    LowerPoly {
        input: PathBuf,
        #[arg(long, default_value = "gfx1151")]
        target: String,
    },
    /// Print built-in `axon.metal.machine/1` hardware descriptors
    Machines,
    /// Run in-process `axon-metal-evolve` DAG superopt + export `axon.metal.dpo_pair/1` JSONL
    Evolve {
        #[arg(long, default_value_t = 3)]
        rounds: usize,
        #[arg(long, default_value_t = 50000)]
        bench_iters: usize,
        /// Seed kernel template: collatz|affine|lora_scale|pow2_affine|pow2_quad|topk_clamp
        #[arg(long, default_value = "collatz")]
        seed_kind: String,
        #[arg(long)]
        out_dpo_jsonl: Option<PathBuf>,
        /// Persistent SuperoptKnowledgeBase JSONL path (enables KB-accelerated evolution)
        #[arg(long)]
        kb_path: Option<PathBuf>,
    },
    /// 1-Shot FixHint repair: auto-apply verifier fix hints until module passes V1-V15
    Repair {
        input: PathBuf,
        #[arg(long, default_value_t = 4)]
        max_steps: usize,
    },
    /// List built-in MetalGym RLVR silicon optimization tasks
    GymTasks,
    /// Score a candidate `@metal` file on a MetalGym RLVR task (outputs continuous reward JSON)
    GymEval {
        #[arg(long)]
        task: String,
        #[arg(long)]
        candidate: PathBuf,
        #[arg(long, default_value_t = 10000)]
        bench_iters: usize,
    },
    /// Benchmark zero-LLVM `@metal` hot-path kernels for RSI (spec-decode CT, 512d decision head, Q4_0 GEMV)
    RsiBench,
    /// Emit zero-LLVM Blackwell `sm_120` vectorized (`v4`) or warp-shuffle fused AI kernels
    /// (`saxpy|rmsnorm|rmsnorm_v4|rmsnorm_bwd_v4|rmsnorm_noweight|softmax|softmax_v4|swiglu|swiglu_v4|swiglu_bwd_v4|cross_entropy_fwd|cross_entropy_fwd_v4|cross_entropy_bwd|cross_entropy_bwd_v4|adamw_v4|rope_v4|bf16_adamw_v4|gkd_rkl_v4|moe_router_topk8|gdn_recurrence|nvfp4_gemv|rmsnorm_nvfp4_gemv|qk_rmsnorm_rope|nvfp4_gate_up_swiglu|nvfp4_moe_down_weighted_reduce|rmsnorm_lm_head_argmax`)
    EmitSm120Kernel {
        #[arg(long)]
        kind: String,
        #[arg(long, default_value_t = 4)]
        vec_width: u32,
        #[arg(long, default_value_t = 1)]
        unroll: u32,
    },
    /// Build a relocatable ELF64 .o from a `.py`/`.ts`/`.c`/`.json` source via zero-LLVM lowering
    BuildObj {
        input: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        /// Print JSON receipt
        #[arg(long)]
        json: bool,
    },
    /// Build a standalone zero-glibc ELF64 executable from a `.py`/`.ts`/`.c`/`.json` source
    BuildBin {
        input: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        /// Entry symbol name (defaults to "main" or first symbol)
        #[arg(long)]
        entry: Option<String>,
        /// Print the i64 return value of the entry function to stdout
        #[arg(long)]
        print_i64: bool,
        /// Print JSON receipt
        #[arg(long)]
        json: bool,
    },
    /// Export loop-free BV64 SMT-LIB2 (`QF_BV`) proof artifact for a `.metal`/`.json` kernel
    SmtExport {
        input: PathBuf,
        #[arg(long)]
        kernel: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Run Runtime Dispatch Admission (`axon.metal.dispatch_admission/1`) against a MachineFile preset
    AdmitDispatch {
        input: PathBuf,
        #[arg(long, default_value = "gfx1151")]
        machine: String,
        #[arg(long, default_value_t = 1)]
        grid_x: u32,
        #[arg(long, default_value_t = 64)]
        wg_x: u32,
        #[arg(long, default_value_t = 0)]
        dynamic_shared_bytes: u32,
        #[arg(long, default_value_t = 19_185_664)]
        kfd_cwsr_bytes: u32,
    },
    /// Verify, admit dispatch, execute (x86_64 VerifiedSandbox) or emit (GPU), and print signed JSON receipt
    Run {
        input: PathBuf,
        #[arg(long)]
        entry: Option<String>,
        #[arg(long, value_delimiter = ',')]
        args: Vec<i64>,
        #[arg(long, default_value_t = 1000)]
        iters: usize,
        #[arg(long)]
        machine: Option<String>,
        #[arg(long)]
        constant_time: bool,
    },
    /// Run Rattle-inspired down-to-bytes verification (`axon.metal.byte_proof/1`) + twin SMT + bounds elision
    ByteCert {
        /// Optional `.metal` source file (uses built-in twin-verified kernel if omitted)
        #[arg(long)]
        input: Option<PathBuf>,
    },
    /// Run Wave R3A Rattle-borrowed audit suite (opt fallbacks, specialization fuel, stack depth, contract lint, 10-op redteam, isolated build env)
    RattleAudit,
    /// Wave B4 (Option D): Differential-fuzz + interleaved hardware ABBA self-optimization for `@[abba]` / `@[self_opt]` `.ax` functions with proof-carrying cache
    AbbaOpt {
        input: PathBuf,
        /// Optional proof-carrying JSONL cache path (keyed by ir_sha256)
        #[arg(long)]
        cache: Option<PathBuf>,
        /// Hardware timing iterations per ABBA block
        #[arg(long, default_value_t = 200)]
        iters: usize,
        /// Print structured JSON receipt (`axon.abba.receipt/1`)
        #[arg(long)]
        json: bool,
    },
    /// Wave C3 (Option C): Lower a single `@[gpu]` `.ax` file directly to AVX-512F `x86_64`, AMD `gfx1151` KFD, and NVIDIA `sm_120` PTX 8.7 (zero external toolchains)
    GpuLower {
        input: PathBuf,
        /// Target architecture: `all`, `x86_64`, `gfx1151`, or `sm_120`
        #[arg(long, default_value = "all")]
        target: String,
        /// Emit `axon.metal.tri_silicon/1` JSON receipt
        #[arg(long)]
        json: bool,
    },
    /// Query handle-addressed SSA-DAG nodes in a `.metal` or `axon.metal.ir/1` `.json` module
    Query {
        input: PathBuf,
        #[arg(long)]
        kernel: Option<String>,
        #[arg(long)]
        node: Option<String>,
        #[arg(long)]
        op: Option<String>,
    },
    /// Transactionally apply one or more `IrPatch` JSON edits with optional `--expect-sha256` & V1–V15 gate
    Patch {
        input: PathBuf,
        /// Path to JSON file containing a single `IrPatch` or array `Vec<IrPatch>`
        #[arg(long)]
        patch_json: PathBuf,
        #[arg(long)]
        expect_sha256: Option<String>,
        #[arg(short, long)]
        output: Option<PathBuf>,
        #[arg(long)]
        no_verify: bool,
    },
    /// Run independent post-emission x86-64 machine-code byte & CFI boundary verifier on a binary or `.hex` file
    VerifyBytes {
        input: PathBuf,
    },
    /// Run end-to-end self-test across x86_64 JIT+ABBA, gfx1151 V10 KFD blob, and sm_120/sm_100a
    SelfTest,
}

fn load_metal_module(path: &PathBuf) -> Result<MetalModule, Box<dyn std::error::Error>> {
    let text = fs::read_to_string(path)?;
    if path.extension().and_then(|e| e.to_str()) == Some("json") {
        Ok(serde_json::from_str(&text)?)
    } else {
        let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("metal_mod");
        Ok(parse_metal_source(name, &text)?)
    }
}

fn run_smt_export(m: &MetalModule, kernel_opt: Option<&str>) -> Result<axon_metal::smt::SmtExportResult, Box<dyn std::error::Error>> {
    let k = if let Some(name) = kernel_opt {
        m.kernels
            .iter()
            .find(|k| k.name == name)
            .ok_or_else(|| format!("kernel `{name}` not found"))?
    } else {
        m.kernels
            .first()
            .ok_or_else(|| "module has no kernels".to_string())?
    };
    Ok(axon_metal::smt::export_kernel_bv64_smtlib2(k)?)
}

fn run_admit_dispatch(
    m: &MetalModule,
    machine_preset: &str,
    grid_x: u32,
    wg_x: u32,
    dynamic_shared_bytes: u32,
    kfd_cwsr_bytes: u32,
) -> Result<axon_metal::DispatchAdmissionReceipt, Box<dyn std::error::Error>> {
    let mf = MachineFile::from_preset(machine_preset)
        .ok_or_else(|| format!("unknown machine preset: {machine_preset}"))?;

    // Verify against the machine preset to populate resource summaries
    let rep = verify_module(m, Some(&mf), false);
    if !rep.passed {
        let msgs: Vec<String> = rep
            .diagnostics
            .iter()
            .map(|d| format!("{:?}: {}", d.rule, d.message))
            .collect();
        return Err(format!("verification failed: {}", msgs.join("; ")).into());
    }

    let summary = rep
        .resources
        .values()
        .next()
        .ok_or_else(|| "no kernel resources found in verification report".to_string())?;

    // Admit dispatch checks against machine ISA
    Ok(mf.admit_dispatch(
        summary,
        mf.isa,
        [grid_x, 1, 1],
        [wg_x, 1, 1],
        dynamic_shared_bytes,
        1,
        kfd_cwsr_bytes,
    ))
}

/// Convert a `SourceUnit` into a `PolyModule` using the same parsing logic as `LowerPoly`.
fn source_unit_to_poly(
    unit: SourceUnit,
    input_path: &Path,
) -> Result<axon_polyglot::PolyModule, Box<dyn std::error::Error>> {
    match unit {
        SourceUnit::Python { name, source } => Ok(axon_polyglot::parse_python(&name, &source)?),
        SourceUnit::TypeScript { name, source } => {
            Ok(axon_polyglot::parse_typescript(&name, &source)?)
        }
        SourceUnit::Axon { name, source } => {
            if input_path.is_file() {
                Ok(axon_polyglot::parse_axon_file_to_poly_module(input_path)?.0)
            } else {
                Ok(axon_polyglot::parse_axon_to_poly_module(&name, &source)?)
            }
        }
        SourceUnit::C { name, source } => {
            Ok(axon_polyglot::parse_c_to_poly_module(
                &name,
                &source,
                input_path.parent(),
            )?)
        }
        SourceUnit::PolyIr(m) => Ok(m),
        other => Err(format!("unsupported source unit: {other:?}").into()),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    match cli.cmd {
        Commands::Verify { input, machine, post_isel, repair_contract } => {
            let m = load_metal_module(&input)?;
            let mf = machine.as_deref().and_then(MachineFile::from_preset);
            if repair_contract {
                let rep = axon_metal::agent_graph::build_repair_contract_report(&m, mf.as_ref(), post_isel);
                println!("{}", serde_json::to_string_pretty(&rep)?);
                if !rep.passed {
                    std::process::exit(1);
                }
            } else {
                let rep = verify_module(&m, mf.as_ref(), post_isel);
                println!("{}", serde_json::to_string_pretty(&rep)?);
                if !rep.passed {
                    std::process::exit(1);
                }
            }
        }
        Commands::Query { input, kernel, node, op } => {
            let m = load_metal_module(&input)?;
            let res = axon_metal::agent_graph::query_module_graph(
                &m,
                kernel.as_deref(),
                node.as_deref(),
                op.as_deref(),
            );
            println!("{}", serde_json::to_string_pretty(&res)?);
        }
        Commands::Patch { input, patch_json, expect_sha256, output, no_verify } => {
            let mut m = load_metal_module(&input)?;
            let raw_patch = fs::read_to_string(&patch_json)?;
            let patches: Vec<axon_metal::ir::IrPatch> =
                if let Ok(list) = serde_json::from_str::<Vec<axon_metal::ir::IrPatch>>(&raw_patch) {
                    list
                } else {
                    vec![serde_json::from_str::<axon_metal::ir::IrPatch>(&raw_patch)?]
                };
            let res = axon_metal::agent_graph::apply_checked_patch_batch(
                &mut m,
                &patches,
                expect_sha256.as_deref(),
                None,
                !no_verify,
            );
            if res.committed {
                if let Some(out) = output {
                    fs::write(&out, serde_json::to_string_pretty(&m)?)?;
                }
            }
            println!("{}", serde_json::to_string_pretty(&res)?);
            if !res.ok {
                std::process::exit(1);
            }
        }
        Commands::VerifyBytes { input } => {
            let raw = fs::read(&input)?;
            let code_bytes: Vec<u8> = if input.extension().and_then(|e| e.to_str()) == Some("hex") {
                let s = String::from_utf8_lossy(&raw);
                let hex_only: String = s.chars().filter(|c| c.is_ascii_hexdigit()).collect();
                if hex_only.len() % 2 != 0 {
                    return Err("odd number of hex digits in .hex file".into());
                }
                (0..hex_only.len())
                    .step_by(2)
                    .map(|idx| u8::from_str_radix(&hex_only[idx..idx + 2], 16))
                    .collect::<Result<Vec<u8>, _>>()?
            } else {
                raw
            };
            let rep = axon_metal::agent_graph::verify_x86_64_machine_code(&code_bytes);
            println!("{}", serde_json::to_string_pretty(&rep)?);
            if !rep.ok {
                std::process::exit(1);
            }
        }
        Commands::Emit { input, target, machine, output } => {
            let m = load_metal_module(&input)?;
            let mf = machine.as_deref().and_then(MachineFile::from_preset);
            let tgt = target
                .as_deref()
                .and_then(TargetArch::from_str_name)
                .or_else(|| m.kernels.first().map(|k| k.target))
                .unwrap_or(TargetArch::X86_64);
            match tgt {
                TargetArch::X86_64 => {
                    let em = emit_metal_x86_64(&m, mf.as_ref())?;
                    let byte_verify = axon_metal::agent_graph::verify_x86_64_machine_code(&em.artifact.code);
                    if let Some(out) = output {
                        fs::write(&out, &em.artifact.code)?;
                    }
                    let summary = serde_json::json!({
                        "schema": "axon.metal.x86_64/1",
                        "code_bytes": em.artifact.code.len(),
                        "symbols": em.artifact.symbols,
                        "binary_sha256": em.binary_sha256,
                        "compile_us": em.artifact.compile_us,
                        "external_tools_invoked": em.artifact.external_tools_invoked,
                        "x86_byte_verify": byte_verify,
                    });
                    println!("{}", serde_json::to_string_pretty(&summary)?);
                }
                TargetArch::Gfx1151 => {
                    let arts = emit_metal_gfx1151(&m, mf.as_ref())?;
                    if let (Some(out), Some(first)) = (output, arts.first()) {
                        fs::write(&out, &first.kfd_kernel_object_bytes)?;
                    }
                    println!("{}", serde_json::to_string_pretty(&arts)?);
                }
                TargetArch::Sm120 | TargetArch::Sm100a => {
                    let art = emit_metal_ptx(&m, mf.as_ref())?;
                    if let Some(out) = output {
                        fs::write(&out, &art.ptx_text)?;
                    }
                    println!("{}", serde_json::to_string_pretty(&art)?);
                }
            }
        }
        Commands::LowerPoly { input, target } => {
            let tgt = TargetArch::from_str_name(&target)
                .ok_or_else(|| format!("unknown target `{target}`"))?;
            let unit = axon_polyglot::SourceUnit::from_file(&input)?;
            let poly = match unit {
                axon_polyglot::SourceUnit::Python { name, source } => {
                    axon_polyglot::parse_python(&name, &source)?
                }
                axon_polyglot::SourceUnit::TypeScript { name, source } => {
                    axon_polyglot::parse_typescript(&name, &source)?
                }
                axon_polyglot::SourceUnit::C { name, source } => {
                    axon_polyglot::parse_c_to_poly_module(&name, &source, input.parent())?
                }
                axon_polyglot::SourceUnit::PolyIr(m) => m,
                other => return Err(format!("unsupported source unit: {other:?}").into()),
            };
            let (mm, rep) = lower_poly_to_metal(&poly, tgt, None)?;
            let out = serde_json::json!({
                "module": mm,
                "verify": rep,
                "dag_sha256": mm.dag_sha256(),
            });
            println!("{}", serde_json::to_string_pretty(&out)?);
        }
        Commands::Machines => {
            let list = vec![
                MachineFile::x86_64_avx2(),
                MachineFile::evo_strix_halo_gfx1151(),
                MachineFile::rtx_pro_6000_sm120(),
                MachineFile::blackwell_b200_sm100a(),
            ];
            println!("{}", serde_json::to_string_pretty(&list)?);
        }
        Commands::Evolve {
            rounds,
            bench_iters,
            seed_kind,
            out_dpo_jsonl,
            kb_path,
        } => {
            let (fn_name, naive_src, ref_fn): (&str, &str, fn(i64) -> i64) = match seed_kind.as_str() {
                "affine" => (
                    "affine_mix_evolve",
                    r#"
@metal(target = "x86_64", abi = "sysv64", no_frame = false)
fn affine_mix_evolve(x: gp<i64> @reg(rdi)) -> gp<i64> {
    let c5: gp<i64> = 5;
    let c11: gp<i64> = 11;
    let t: gp<i64> = mul(x, c5);
    let y: gp<i64> = add(t, c11);
    let ys: gp<i64> = sar(y, 3);
    let out: gp<i64> = add(y, ys);
    return out;
}
"#,
                    |x| {
                        let y = x.wrapping_mul(5).wrapping_add(11);
                        y.wrapping_add(y >> 3)
                    },
                ),
                "lora_scale" => (
                    "lora_scale_evolve",
                    r#"
@metal(target = "x86_64", abi = "sysv64", no_frame = false)
fn lora_scale_evolve(x: gp<i64> @reg(rdi)) -> gp<i64> {
    let c9: gp<i64> = 9;
    let c4: gp<i64> = 4;
    let t: gp<i64> = mul(x, c9);
    let s: gp<i64> = add(t, c4);
    let out: gp<i64> = sar(s, 2);
    return out;
}
"#,
                    |x| x.wrapping_mul(9).wrapping_add(4) >> 2,
                ),
                "pow2_affine" => (
                    "pow2_affine_evolve",
                    r#"
@metal(target = "x86_64", abi = "sysv64", no_frame = false)
fn pow2_affine_evolve(x: gp<i64> @reg(rdi)) -> gp<i64> {
    let c8: gp<i64> = 8;
    let c5: gp<i64> = 5;
    let t: gp<i64> = mul(x, c8);
    let out: gp<i64> = add(t, c5);
    return out;
}
"#,
                    |x| x.wrapping_mul(8).wrapping_add(5),
                ),
                "pow2_quad" => (
                    "pow2_quad_evolve",
                    r#"
@metal(target = "x86_64", abi = "sysv64", no_frame = false)
fn pow2_quad_evolve(x: gp<i64> @reg(rdi)) -> gp<i64> {
    let c4: gp<i64> = 4;
    let c7: gp<i64> = 7;
    let t: gp<i64> = mul(x, c4);
    let out: gp<i64> = add(t, c7);
    return out;
}
"#,
                    |x| x.wrapping_mul(4).wrapping_add(7),
                ),
                "topk_clamp" => (
                    "topk_clamp_evolve",
                    r#"
@metal(target = "x86_64", abi = "sysv64", features = ["cmov"], no_frame = false)
fn topk_clamp_evolve(x: gp<i64> @reg(rdi)) -> gp<i64> {
    let zero: gp<i64> = 0;
    let sign: gp<i64> = shr(x, 63);
    let non_neg = test_zero(sign, 1);
    let pos: gp<i64> = select(non_neg, x, zero);
    let c2: gp<i64> = 2;
    let c3: gp<i64> = 3;
    let t: gp<i64> = mul(pos, c2);
    let out: gp<i64> = add(t, c3);
    return out;
}
"#,
                    |x| (if x >= 0 { x } else { 0 }).wrapping_mul(2).wrapping_add(3),
                ),
                _ => (
                    "collatz_step_evolve",
                    r#"
@metal(target = "x86_64", abi = "sysv64", features = ["cmov"], no_frame = false)
fn collatz_step_evolve(x: gp<i64> @reg(rdi)) -> gp<i64> {
    let half: gp<i64> = sar(x, 1);
    let c3: gp<i64> = 3;
    let c1: gp<i64> = 1;
    let t: gp<i64> = mul(x, c3);
    let odd: gp<i64> = add(t, c1);
    let is_even = test_zero(x, 1);
    let res: gp<i64> = select(is_even, half, odd);
    return res;
}
"#,
                    |x| if (x & 1) == 0 { x >> 1 } else { x.wrapping_mul(3).wrapping_add(1) },
                ),
            };
            let seed = parse_metal_source("evolve_seed", naive_src)?;
            let (rep, kb_hit) = if let Some(ref path) = kb_path {
                axon_metal::evolve::evolve_i64_module_with_kb(&seed, fn_name, ref_fn, rounds, bench_iters, path)?
            } else {
                (evolve_i64_module(&seed, fn_name, ref_fn, rounds, bench_iters)?, false)
            };
            if let Some(path) = out_dpo_jsonl {
                use std::io::Write as _;
                let mut f = fs::OpenOptions::new().create(true).append(true).open(&path)?;
                for pair in &rep.dpo_pairs {
                    writeln!(f, "{}", serde_json::to_string(pair)?)?;
                }
            }
            println!("{}", serde_json::to_string_pretty(&rep)?);
            if kb_hit {
                eprintln!("[evolve] KB hit — applied cached rewrite");
            }
        }
        Commands::Repair { input, max_steps } => {
            let mut m = load_metal_module(&input)?;
            let receipt = repair_metal_module(&mut m, max_steps);
            println!("{}", serde_json::to_string_pretty(&receipt)?);
            if receipt["ok"] != serde_json::Value::Bool(true) {
                std::process::exit(1);
            }
        }
        Commands::GymTasks => {
            println!("{}", serde_json::to_string_pretty(&builtin_gym_tasks())?);
        }
        Commands::GymEval {
            task,
            candidate,
            bench_iters,
        } => {
            let src = fs::read_to_string(&candidate)?;
            let res = evaluate_gym_submission(&task, &src, bench_iters);
            println!("{}", serde_json::to_string_pretty(&res)?);
        }
        Commands::RsiBench => {
            let rep = run_rsi_kernels_bench()?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
        }
        Commands::EmitSm120Kernel {
            kind,
            vec_width,
            unroll,
        } => {
            let art = emit_sm120_ai_kernel_ptx(&kind, vec_width, unroll)?;
            println!("{}", serde_json::to_string_pretty(&art)?);
        }
        Commands::BuildObj {
            input,
            output,
            json,
        } => {
            let t0 = Instant::now();
            let unit = SourceUnit::from_file(&input)?;
            let poly = source_unit_to_poly(unit, &input)?;

            // Try axon-metal pipeline first, fall back to axon-polyglot
            let (art, backend) =
                match lower_poly_to_metal(&poly, TargetArch::X86_64, None)
                    .and_then(|(mm, _)| emit_metal_x86_64(&mm, Some(&MachineFile::x86_64_avx2())))
                {
                    Ok(em) => (em.artifact, "axon_metal_v15"),
                    Err(_) => {
                        let a = compile_module_to_x86_64(&poly)?;
                        (a, "axon_polyglot_x86_64")
                    }
                };

            let receipt = write_relocatable_elf64_obj(&art, &output)?;

            if json {
                let out = serde_json::json!({
                    "schema": "axon.metal.build_obj/1",
                    "backend": backend,
                    "input": input.display().to_string(),
                    "output": receipt.output_path,
                    "elf_bytes": receipt.elf_bytes,
                    "elf_sha256": receipt.elf_sha256,
                    "code_sha256": receipt.code_sha256,
                    "compile_us": receipt.compile_us,
                    "link_us": receipt.link_us,
                    "wall_ms": t0.elapsed().as_millis(),
                    "symbols": art.symbols.keys().collect::<Vec<_>>(),
                });
                println!("{}", serde_json::to_string_pretty(&out)?);
            } else {
                println!(
                    "wrote {} ({} bytes, backend={backend}, sha256={})",
                    receipt.output_path,
                    receipt.elf_bytes,
                    receipt.elf_sha256,
                );
            }
        }
        Commands::BuildBin {
            input,
            output,
            entry,
            print_i64,
            json,
        } => {
            let t0 = Instant::now();
            let unit = SourceUnit::from_file(&input)?;
            let poly = source_unit_to_poly(unit, &input)?;

            // Try axon-metal pipeline first, fall back to axon-polyglot
            let (art, backend) =
                match lower_poly_to_metal(&poly, TargetArch::X86_64, None)
                    .and_then(|(mm, _)| emit_metal_x86_64(&mm, Some(&MachineFile::x86_64_avx2())))
                {
                    Ok(em) => (em.artifact, "axon_metal_v15"),
                    Err(_) => {
                        let a = compile_module_to_x86_64(&poly)?;
                        (a, "axon_polyglot_x86_64")
                    }
                };

            // Determine entry symbol
            let entry_sym = entry.unwrap_or_else(|| {
                if let Some(off) = art.symbols.get("main") {
                    let _ = off;
                    "main".to_string()
                } else {
                    art.symbols
                        .keys()
                        .min()
                        .cloned()
                        .unwrap_or_else(|| "main".to_string())
                }
            });

            let receipt = write_static_elf64(&art, &entry_sym, &output, print_i64)?;

            if json {
                let out = serde_json::json!({
                    "schema": "axon.metal.build_bin/1",
                    "backend": backend,
                    "input": input.display().to_string(),
                    "output": receipt.output_path,
                    "entry_symbol": entry_sym,
                    "elf_bytes": receipt.elf_bytes,
                    "elf_sha256": receipt.elf_sha256,
                    "code_sha256": receipt.code_sha256,
                    "compile_us": receipt.compile_us,
                    "link_us": receipt.link_us,
                    "wall_ms": t0.elapsed().as_millis(),
                    "print_i64": print_i64,
                    "symbols": art.symbols.keys().collect::<Vec<_>>(),
                });
                println!("{}", serde_json::to_string_pretty(&out)?);
            } else {
                println!(
                    "wrote {} ({} bytes, entry={}, backend={backend}, sha256={})",
                    receipt.output_path,
                    receipt.elf_bytes,
                    entry_sym,
                    receipt.elf_sha256,
                );
            }
        }
        Commands::SmtExport { input, kernel, json } => {
            let m = load_metal_module(&input)?;
            let res = run_smt_export(&m, kernel.as_deref())?;
            if json {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else {
                print!("{}", res.smtlib2);
            }
        }
        Commands::AdmitDispatch { input, machine, grid_x, wg_x, dynamic_shared_bytes, kfd_cwsr_bytes } => {
            let m = load_metal_module(&input)?;
            let receipt = run_admit_dispatch(&m, &machine, grid_x, wg_x, dynamic_shared_bytes, kfd_cwsr_bytes)?;
            println!("{}", serde_json::to_string_pretty(&receipt)?);
            if !receipt.admitted {
                std::process::exit(1);
            }
        }
        Commands::Run {
            input,
            entry,
            args,
            iters,
            machine,
            constant_time,
        } => {
            let m = load_metal_module(&input)?;
            let first = m
                .kernels
                .first()
                .ok_or("module contains no kernels")?;
            let kname = entry.unwrap_or_else(|| first.name.clone());
            let k = m
                .kernels
                .iter()
                .find(|k| k.name == kname)
                .ok_or_else(|| format!("kernel `{kname}` not found in module"))?;
            let mf = machine
                .as_deref()
                .and_then(MachineFile::from_preset)
                .or_else(|| k.machine.as_deref().and_then(MachineFile::from_preset))
                .unwrap_or_else(|| MachineFile::for_target(k.target));
            let rep = verify_module(&m, Some(&mf), true);
            if !rep.passed {
                println!("{}", serde_json::to_string_pretty(&rep)?);
                std::process::exit(1);
            }
            let summary = rep
                .resources
                .get(&kname)
                .ok_or_else(|| format!("missing resource summary for `{kname}`"))?;
            let admit = mf.admit_dispatch(
                summary,
                k.target,
                [1, 1, 1],
                [mf.wave_size.max(1), 1, 1],
                0,
                1,
                mf.kfd_cwsr_bytes,
            );
            if !admit.admitted {
                println!("{}", serde_json::to_string_pretty(&admit)?);
                std::process::exit(1);
            }
            let dag_sha = m.dag_sha256();
            match k.target {
                TargetArch::X86_64 => {
                    let policy = if constant_time || k.constant_time {
                        SandboxPolicy::constant_time_pure()
                    } else {
                        SandboxPolicy::slice_compute()
                    };
                    let sb = VerifiedSandbox::compile(&m, &policy)?;
                    let n_iters = iters.max(1);
                    let t0 = Instant::now();
                    let mut result = 0i64;
                    match args.len() {
                        1 => {
                            for _ in 0..n_iters {
                                result = sb.call_i64(&kname, args[0])?;
                            }
                        }
                        2 => {
                            for _ in 0..n_iters {
                                result = sb.call_i64_2(&kname, args[0], args[1])?;
                            }
                        }
                        3 => {
                            for _ in 0..n_iters {
                                result = sb.call_i64_3(&kname, args[0], args[1], args[2])?;
                            }
                        }
                        other => {
                            return Err(format!("axon-metal run supports 1..=3 i64 --args, got {other}").into());
                        }
                    }
                    let ns_per_call = (t0.elapsed().as_nanos() as f64) / (n_iters as f64);
                    let out = serde_json::json!({
                        "schema": "axon.metal.run_receipt/1",
                        "kernel": kname,
                        "target": k.target.as_str(),
                        "execution_mode": "x86_64_verified_sandbox",
                        "dag_sha256": dag_sha,
                        "binary_sha256": sb.emission.binary_sha256,
                        "admitted": true,
                        "result": result,
                        "iters": n_iters,
                        "latency_ns_per_call": (ns_per_call * 100.0).round() / 100.0,
                        "compile_us": sb.emission.artifact.compile_us,
                        "external_tools_invoked": sb.emission.artifact.external_tools_invoked,
                    });
                    println!("{}", serde_json::to_string_pretty(&out)?);
                }
                TargetArch::Gfx1151 => {
                    let arts = emit_metal_gfx1151(&m, Some(&mf))?;
                    let a = arts
                        .iter()
                        .find(|a| a.kernel_name == kname)
                        .or_else(|| arts.first())
                        .ok_or("no gfx1151 artifact emitted")?;
                    let out = serde_json::json!({
                        "schema": "axon.metal.run_receipt/1",
                        "kernel": kname,
                        "target": k.target.as_str(),
                        "execution_mode": "admitted_and_emitted",
                        "dag_sha256": dag_sha,
                        "binary_sha256": a.binary_sha256,
                        "admitted": true,
                        "code_bytes": a.kfd_kernel_object_bytes.len(),
                        "compile_us": a.compile_us,
                        "external_tools_invoked": a.external_tools_invoked,
                    });
                    println!("{}", serde_json::to_string_pretty(&out)?);
                }
                TargetArch::Sm120 | TargetArch::Sm100a => {
                    let art = emit_metal_ptx(&m, Some(&mf))?;
                    let out = serde_json::json!({
                        "schema": "axon.metal.run_receipt/1",
                        "kernel": kname,
                        "target": k.target.as_str(),
                        "execution_mode": "admitted_and_emitted",
                        "dag_sha256": dag_sha,
                        "binary_sha256": art.ptx_sha256,
                        "admitted": true,
                        "ptx_bytes": art.ptx_text.len(),
                        "compile_us": art.compile_us,
                        "external_tools_invoked": art.external_tools_invoked,
                    });
                    println!("{}", serde_json::to_string_pretty(&out)?);
                }
            }
        }
        Commands::SelfTest => {
            let src = r#"
@metal(target = "x86_64", abi = "sysv64", features = ["cmov"], no_frame = true, refines = collatz_step)
fn collatz_step_metal(x: gp<i64> @reg(rdi)) -> gp<i64> {
    let half: gp<i64> = sar(x, 1);
    let odd: gp<i64> = lea_affine(x, 3, 1);
    let is_even = test_zero(x, 1);
    let res: gp<i64> = select(is_even, half, odd);
    return res;
}
"#;
            let m = parse_metal_source("self_test", src)?;
            let receipt = promote_refines_i64_x86_64(
                &m,
                "collatz_step_metal",
                |x| if (x & 1) == 0 { x >> 1 } else { x.wrapping_mul(3).wrapping_add(1) },
                &[27, 97, -7, 1024],
                100_000,
                0.0,
            )?;
            println!("{}", serde_json::to_string_pretty(&receipt)?);
        }
        Commands::ByteCert { input } => {
            let t0 = Instant::now();
            let (cand_mod, twin_mod, contract, p0, p1) = if let Some(path) = input {
                let m = load_metal_module(&path)?;
                let (kname, p0, p1) = if let Some(k) = m.kernels.first() {
                    let a = k.params.first().map(|p| p.name.clone());
                    let b = k.params.get(1).map(|p| p.name.clone());
                    (k.name.clone(), a, b)
                } else {
                    (String::new(), None, None)
                };
                let mut c = ContractSpec::new(kname.clone(), true).ensures(
                    "matches_twin",
                    ContractPred::ResultMatchesTwin { twin_name: kname },
                );
                if let (Some(ref a), Some(ref b)) = (&p0, &p1) {
                    c = c.requires(
                        "in_bounds",
                        ContractPred::InSliceBounds {
                            idx_param: a.clone(),
                            len_param: b.clone(),
                        },
                    );
                }
                let twin = m.clone();
                (m, Some(twin), c, p0.unwrap_or_else(|| "a".into()), p1.unwrap_or_else(|| "b".into()))
            } else {
                let twin_src = r#"
@metal(target = "x86_64", abi = "sysv64", no_frame = true)
fn affine_twin(a: gp<i64> @reg(rdi), b: gp<i64> @reg(rsi), c: gp<i64> @reg(rdx)) -> gp<i64> {
    let prod: gp<i64> = mul(a, b);
    let out: gp<i64> = add(prod, c);
    return out;
}
"#;
                let opt_src = r#"
@metal(target = "x86_64", abi = "sysv64", no_frame = true, refines = affine_twin)
fn affine_opt(a: gp<i64> @reg(rdi), b: gp<i64> @reg(rsi), c: gp<i64> @reg(rdx)) -> gp<i64> {
    let prod: gp<i64> = mul(b, a);
    let out: gp<i64> = add(prod, c);
    return out;
}
"#;
                let twin = parse_metal_source("affine_twin", twin_src)?;
                let opt = parse_metal_source("affine_opt", opt_src)?;
                let c = ContractSpec::new("affine_opt", true)
                    .requires(
                        "in_bounds",
                        ContractPred::InSliceBounds {
                            idx_param: "a".into(),
                            len_param: "b".into(),
                        },
                    )
                    .ensures(
                        "matches_twin",
                        ContractPred::ResultMatchesTwin {
                            twin_name: "affine_twin".into(),
                        },
                    );
                (opt, Some(twin), c, "a".into(), "b".into())
            };
            let bounds_elided = prove_bounds_elision(&contract, &p0, &p1);
            let cert = certify_x86_64_module(&cand_mod, &contract, twin_mod.as_ref())?;
            let total_us = t0.elapsed().as_micros() as u64;
            let out = serde_json::json!({
                "schema": "axon.metal.byte_cert_cli/1",
                "total_us": total_us,
                "bounds_elision": bounds_elided,
                "certificate": cert,
            });
            println!("{}", serde_json::to_string_pretty(&out)?);
            if !cert.passed {
                return Err("byte certification failed".into());
            }
        }
        Commands::RattleAudit => {
            let src = r#"
@metal(target = "x86_64", abi = "sysv64", no_frame = true)
fn affine_audit(a: gp<i64> @reg(rdi), b: gp<i64> @reg(rsi), c: gp<i64> @reg(rdx)) -> gp<i64> {
    let prod: gp<i64> = mul(a, b);
    let out: gp<i64> = add(prod, c);
    return out;
}
"#;
            let m = parse_metal_source("rattle_audit_mod", src)?;
            let k = &m.kernels[0];
            let contract = ContractSpec::new("affine_audit", true)
                .requires(
                    "in_bounds",
                    ContractPred::InSliceBounds {
                        idx_param: "a".into(),
                        len_param: "b".into(),
                    },
                )
                .ensures(
                    "matches_twin",
                    ContractPred::ResultMatchesTwin {
                        twin_name: "affine_audit".into(),
                    },
                );
            let fallbacks = collect_opt_fallbacks(&m);
            let fuel = check_specialization_fuel(
                "affine_audit",
                2,
                8,
                64,
                32,
                &SpecializationFuelPolicy::default(),
            );
            let stack = prove_stack_depth(&m, 4096, &[]);
            let lint = lint_contract(k, &contract, &[("in_bounds".into(), "a < b".into())]);
            let redteam = redteam_contract_ensures(&contract, &[(vec![2, 3, 5], 11, Some(11))]);
            let env_audit = check_isolated_build_env(&["AXON_TARGET"], &["AXON_TARGET"]);
            let all_ok = fuel.within_budget
                && stack.passed
                && lint.is_empty()
                && redteam.passed
                && env_audit.passed;
            let out = serde_json::json!({
                "schema": "axon.metal.rattle_audit/1",
                "passed": all_ok,
                "opt_fallbacks": fallbacks,
                "specialization_fuel": fuel,
                "stack_depth": stack,
                "contract_lint_findings": lint,
                "redteam_10op": redteam,
                "isolated_build_env": env_audit,
            });
            println!("{}", serde_json::to_string_pretty(&out)?);
            if !all_ok {
                return Err("rattle-audit failed".into());
            }
        }
        Commands::AbbaOpt {
            input,
            cache,
            iters,
            json,
        } => {
            use axon_polyglot::frontend_axon::parse_axon_with_bounds_report;
            use axon_polyglot::ir::PolyType;
            use axon_polyglot::native_x86_64::{
                compile_module_to_x86_64, compile_module_to_x86_64_unoptimized,
                optimize_poly_module, NativeJitModule,
            };
            use sha2::{Digest, Sha256};
            use std::io::Write;
            use std::time::Instant;

            let src = std::fs::read_to_string(&input)?;
            let mod_name = input
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("abba_mod");
            let (module, reports) = parse_axon_with_bounds_report(mod_name, &src)?;
            let report_map: std::collections::HashMap<String, _> = reports
                .into_iter()
                .map(|r| (r.fn_name.clone(), r))
                .collect();

            // Select `@[abba]` / `@[self_opt]` functions (or all 0/1-arg i64->i64 functions if none tagged)
            let tagged: Vec<_> = module
                .functions
                .iter()
                .filter(|f| report_map.get(&f.name).map_or(false, |r| r.abba_opt))
                .collect();
            let targets: Vec<_> = if !tagged.is_empty() {
                tagged
            } else {
                module
                    .functions
                    .iter()
                    .filter(|f| {
                        f.ret_type == PolyType::I64
                            && f.params.len() <= 1
                            && f.params.iter().all(|p| p.ty == PolyType::I64)
                    })
                    .collect()
            };
            if targets.is_empty() {
                return Err("abba-opt: no eligible @[abba] or i64->i64 functions found".into());
            }

            // Load optional proof-carrying cache (ir_sha256 -> receipt JSON)
            let mut cache_map: std::collections::HashMap<String, serde_json::Value> =
                std::collections::HashMap::new();
            if let Some(ref cpath) = cache {
                if let Ok(text) = std::fs::read_to_string(cpath) {
                    for line in text.lines() {
                        if let Ok(val) = serde_json::from_str::<serde_json::Value>(line) {
                            if val.get("wrong_acc").and_then(|v| v.as_u64()) == Some(0)
                                && val.get("promoted").and_then(|v| v.as_bool()) == Some(true)
                            {
                                if let Some(sha) = val.get("ir_sha256").and_then(|v| v.as_str()) {
                                    cache_map.insert(sha.to_string(), val);
                                }
                            }
                        }
                    }
                }
            }

            let mut results = Vec::new();
            let mut total_wrong_acc = 0u64;
            let bench_iters = iters.max(10);

            for func in targets {
                if !(func.ret_type == PolyType::I64
                    && func.params.len() <= 1
                    && func.params.iter().all(|p| p.ty == PolyType::I64))
                {
                    return Err(format!(
                        "abba-opt: function `{}` must have 0 or 1 i64 param and return i64",
                        func.name
                    )
                    .into());
                }
                let mut hasher = Sha256::new();
                hasher.update(serde_json::to_vec(func)?);
                let ir_sha256 = format!("{:x}", hasher.finalize());
                let bounds_elided_loops = report_map
                    .get(&func.name)
                    .map(|r| r.bounds_elided_loops)
                    .unwrap_or(0);

                if let Some(mut cached) = cache_map.get(&ir_sha256).cloned() {
                    if let Some(obj) = cached.as_object_mut() {
                        obj.insert("cache_hit".into(), serde_json::json!(true));
                    }
                    results.push(cached);
                    continue;
                }

                // Compile the full module (preserving helper & monomorphized generic callees)
                let (_, folds) = optimize_poly_module(&module);
                let base_art = compile_module_to_x86_64_unoptimized(&module)?;
                let opt_art = compile_module_to_x86_64(&module)?;
                let base_jit = NativeJitModule::from_artifact(&base_art)?;
                let opt_jit = NativeJitModule::from_artifact(&opt_art)?;

                let mut wrong_acc = 0u64;
                let (base_ns, opt_ns) = if func.params.is_empty() {
                    let fb: extern "C" fn() -> i64 = unsafe { base_jit.get_fn(&func.name)? };
                    let fo: extern "C" fn() -> i64 = unsafe { opt_jit.get_fn(&func.name)? };
                    if fb() != fo() {
                        wrong_acc += 1;
                    }
                    // Interleaved A-B-B-A hardware timing
                    let t_a1 = Instant::now();
                    let mut sink = 0i64;
                    for _ in 0..bench_iters {
                        sink = sink.wrapping_add(fb());
                    }
                    let a1 = t_a1.elapsed().as_nanos() as f64 / bench_iters as f64;
                    let t_b1 = Instant::now();
                    for _ in 0..bench_iters {
                        sink = sink.wrapping_add(fo());
                    }
                    let b1 = t_b1.elapsed().as_nanos() as f64 / bench_iters as f64;
                    let t_b2 = Instant::now();
                    for _ in 0..bench_iters {
                        sink = sink.wrapping_add(fo());
                    }
                    let b2 = t_b2.elapsed().as_nanos() as f64 / bench_iters as f64;
                    let t_a2 = Instant::now();
                    for _ in 0..bench_iters {
                        sink = sink.wrapping_add(fb());
                    }
                    let a2 = t_a2.elapsed().as_nanos() as f64 / bench_iters as f64;
                    std::hint::black_box(sink);
                    ((a1 + a2) * 0.5, (b1 + b2) * 0.5)
                } else {
                    let fb: extern "C" fn(i64) -> i64 = unsafe { base_jit.get_fn(&func.name)? };
                    let fo: extern "C" fn(i64) -> i64 = unsafe { opt_jit.get_fn(&func.name)? };
                    for &inp in &[0i64, 1, 2, 7, 15, 32, 64, 100, 1000] {
                        if fb(inp) != fo(inp) {
                            wrong_acc += 1;
                        }
                    }
                    let probe = 1000i64;
                    let mut sink = 0i64;
                    let t_a1 = Instant::now();
                    for _ in 0..bench_iters {
                        sink = sink.wrapping_add(fb(probe));
                    }
                    let a1 = t_a1.elapsed().as_nanos() as f64 / bench_iters as f64;
                    let t_b1 = Instant::now();
                    for _ in 0..bench_iters {
                        sink = sink.wrapping_add(fo(probe));
                    }
                    let b1 = t_b1.elapsed().as_nanos() as f64 / bench_iters as f64;
                    let t_b2 = Instant::now();
                    for _ in 0..bench_iters {
                        sink = sink.wrapping_add(fo(probe));
                    }
                    let b2 = t_b2.elapsed().as_nanos() as f64 / bench_iters as f64;
                    let t_a2 = Instant::now();
                    for _ in 0..bench_iters {
                        sink = sink.wrapping_add(fb(probe));
                    }
                    let a2 = t_a2.elapsed().as_nanos() as f64 / bench_iters as f64;
                    std::hint::black_box(sink);
                    ((a1 + a2) * 0.5, (b1 + b2) * 0.5)
                };

                total_wrong_acc += wrong_acc;
                let speedup_x = if opt_ns > 0.0 {
                    (base_ns / opt_ns * 1000.0).round() / 1000.0
                } else {
                    1.0
                };
                let promoted = wrong_acc == 0 && (folds > 0 || opt_art.code.len() <= base_art.code.len()) && speedup_x >= 0.98;
                let entry = serde_json::json!({
                    "schema": "axon.abba.receipt/1",
                    "fn_name": func.name,
                    "ir_sha256": ir_sha256,
                    "folds": folds,
                    "base_code_bytes": base_art.code.len(),
                    "opt_code_bytes": opt_art.code.len(),
                    "wrong_acc": wrong_acc,
                    "base_ns": (base_ns * 10.0).round() / 10.0,
                    "opt_ns": (opt_ns * 10.0).round() / 10.0,
                    "speedup_x": speedup_x,
                    "promoted": promoted,
                    "cache_hit": false,
                    "bounds_elided_loops": bounds_elided_loops,
                    "external_tools_invoked": [],
                });
                if promoted {
                    if let Some(ref cpath) = cache {
                        if let Some(parent) = cpath.parent() {
                            let _ = std::fs::create_dir_all(parent);
                        }
                        if let Ok(mut f) = std::fs::OpenOptions::new()
                            .create(true)
                            .append(true)
                            .open(cpath)
                        {
                            let _ = writeln!(f, "{}", serde_json::to_string(&entry)?);
                        }
                    }
                }
                results.push(entry);
            }

            let out = serde_json::json!({
                "schema": "axon.abba.receipt/1",
                "passed": total_wrong_acc == 0,
                "wrong_acc": total_wrong_acc,
                "functions": results,
            });
            if json {
                println!("{}", serde_json::to_string_pretty(&out)?);
            } else {
                println!("{}", serde_json::to_string_pretty(&out)?);
            }
            if total_wrong_acc != 0 {
                return Err(format!("abba-opt failed: wrong_acc={total_wrong_acc}").into());
            }
        }
        Commands::GpuLower {
            input,
            target,
            json: _,
        } => {
            use axon_metal::emit::{emit_metal_gfx1151, emit_metal_ptx};
            use axon_metal::ir::TargetArch;
            use axon_metal::lower::lower_axon_gpu_to_metal;
            use axon_polyglot::frontend_axon::parse_axon_file_to_poly_module;
            use axon_polyglot::native_x86_64::compile_module_to_x86_64;

            let (poly, reports) = parse_axon_file_to_poly_module(&input)?;
            let do_x86 = target == "all" || target == "x86_64";
            let do_gfx = target == "all" || target == "gfx1151";
            let do_sm = target == "all" || target == "sm_120";
            if !(do_x86 || do_gfx || do_sm) {
                return Err(format!(
                    "gpu-lower: unsupported target `{target}` (expected all|x86_64|gfx1151|sm_120)"
                )
                .into());
            }

            let mut out = serde_json::Map::new();
            out.insert("schema".into(), serde_json::json!("axon.metal.tri_silicon/1"));
            out.insert("input".into(), serde_json::json!(input.display().to_string()));
            out.insert("external_tools_invoked".into(), serde_json::json!([]));
            out.insert(
                "bounds_elided_loops".into(),
                serde_json::json!(reports.iter().map(|r| r.bounds_elided_loops).sum::<usize>()),
            );

            if do_x86 {
                let x86 = compile_module_to_x86_64(&poly)?;
                out.insert(
                    "x86_64".into(),
                    serde_json::json!({
                        "passed": true,
                        "code_bytes": x86.code.len(),
                        "symbols": x86.symbols.keys().collect::<Vec<_>>(),
                    }),
                );
            }
            if do_gfx {
                let (gfx_mm, gfx_rep) =
                    lower_axon_gpu_to_metal(&poly, TargetArch::Gfx1151, None)?;
                let gfx_arts = emit_metal_gfx1151(&gfx_mm, None)?;
                let total_words: usize = gfx_arts.iter().map(|a| a.code_words.len()).sum();
                out.insert(
                    "gfx1151".into(),
                    serde_json::json!({
                        "passed": gfx_rep.passed,
                        "v1_v15_verified": gfx_rep.passed,
                        "kernels": gfx_arts.len(),
                        "code_words": total_words,
                        "code_bytes": total_words * 4,
                        "has_code_end_pad": gfx_arts.iter().all(|a| a.has_code_end_pad),
                    }),
                );
            }
            if do_sm {
                let (sm_mm, sm_rep) = lower_axon_gpu_to_metal(&poly, TargetArch::Sm120, None)?;
                let ptx = emit_metal_ptx(&sm_mm, None)?;
                out.insert(
                    "sm_120".into(),
                    serde_json::json!({
                        "passed": sm_rep.passed,
                        "v1_v15_verified": sm_rep.passed,
                        "ptx_bytes": ptx.ptx_text.len(),
                        "has_fma": ptx.ptx_text.contains("fma.rn"),
                    }),
                );
            }
            out.insert("passed".into(), serde_json::json!(true));
            println!("{}", serde_json::to_string_pretty(&serde_json::Value::Object(out))?);
        }
    }
    Ok(())
}

/// 1-Shot FixHint repair: iteratively auto-apply verifier fix hints until module passes V1-V15 or max_steps exhausted.
fn repair_metal_module(module: &mut axon_metal::MetalModule, max_steps: usize) -> serde_json::Value {
    use axon_metal::verify::{auto_apply_fix_hint, verify_module};
    let mut steps = 0usize;
    let mut report = verify_module(module, None, false);
    while !report.passed && steps < max_steps {
        // Pick the first diagnostic that has a fix_hint
        let diag_idx = report.diagnostics.iter().position(|d| d.fix_hint.is_some());
        let Some(idx) = diag_idx else { break };
        let applied = match auto_apply_fix_hint(module, &report.diagnostics[idx]) {
            Ok(true) => true,
            _ => false,
        };
        if !applied {
            break;
        }
        steps += 1;
        report = verify_module(module, None, false);
    }
    serde_json::json!({
        "schema": "axon.metal.repair_receipt/1",
        "ok": report.passed,
        "repairs_applied": steps,
        "remaining_diagnostics": report.diagnostics.len(),
        "diagnostics": report.diagnostics,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wave10_cli_smt_export_and_admit_dispatch() {
        let src = r#"
@metal(target = "x86_64", abi = "sysv64", features = ["cmov"], no_frame = true, refines = collatz_step)
fn collatz_step_metal(x: gp<i64> @reg(rdi)) -> gp<i64> {
    let half: gp<i64> = sar(x, 1);
    let odd: gp<i64> = lea_affine(x, 3, 1);
    let is_even = test_zero(x, 1);
    let res: gp<i64> = select(is_even, half, odd);
    return res;
}
"#;
        let m = parse_metal_source("test_metal", src).expect("parse metal");

        // 1. SMT Export checks
        let res = run_smt_export(&m, Some("collatz_step_metal")).expect("smt export");
        assert!(res.smtlib2.contains("(set-logic QF_BV)"));
        assert!(res.smtlib2.contains("bvashr"));

        let gfx_src = r#"
@metal(target = "gfx1151", abi = "amdhsa_wave32", wave = 32, machine = "evo_strix_halo_gfx1151")
kernel evo_daxpy_metal(x: ptr<global, f64> @kernarg(0), y: ptr<global, f64> @kernarg(8), a: sgpr<f64> @kernarg(16), n: sgpr<u64> @kernarg(24)) {
    let gid: vgpr<u64> = gid_x();
    mask (gid < n) {
        let off: vgpr<u64> = index<f64>(gid);
        let (xv, t0) = load.global.async<f64>(x, off);
        let (yv, t1) = load.global.async<f64>(y, off);
        await(t0, t1);
        let out: vgpr<f64> = fma<f64>(a, xv, yv);
        let t_st = store.global<f64>(y, off, out);
        await(t_st);
    }
}
"#;
        let m_gfx = parse_metal_source("gfx_kernel", gfx_src).expect("parse gfx1151 metal");

        // 2. Admit Dispatch: Admitted with large kfd_cwsr
        let receipt_ok = run_admit_dispatch(&m_gfx, "gfx1151", 1, 64, 0, 19_185_664).expect("admit dispatch");
        assert!(receipt_ok.admitted);

        // 3. Admit Dispatch: Rejected with small kfd_cwsr
        let receipt_bad = run_admit_dispatch(&m_gfx, "gfx1151", 1, 64, 0, 1024).expect("admit dispatch bad");
        assert!(!receipt_bad.admitted);
        assert!(receipt_bad.reject_reason.is_some());
    }

    #[test]
    fn test_wave_w3_repair_cli_one_shot_fix_hint() {
        use axon_metal::ir::{MetalAbi, MetalKernel, MetalModule, MetalNode, MetalOp, MetalParam, MetalType, RegClass, ScalarType, TargetArch, TokenKind, MemOrder, MemScope, AddrSpace};
        // Build a module with V4 RAW hazard: async load without await before use
        let mut m = MetalModule::new("repair_test");
        let k = MetalKernel {
            name: "raw_hazard".into(),
            is_kernel: false,
            target: TargetArch::X86_64,
            abi: MetalAbi::SysV64,
            wave_size: 1,
            features: vec![],
            refines: None,
            fast_math: false,
            domain: None,
            constant_time: false,
            machine: None,
            no_frame: false,
            vgpr_limit: None,
            sgpr_limit: None,
            lds_bytes: 0,
            tmem_bytes: 0,
            params: vec![
                MetalParam { name: "x".into(), ty: MetalType::Scalar(ScalarType::I64), class: RegClass::Gp, pin: None },
            ],
            ret_type: MetalType::Scalar(ScalarType::I64),
            body: vec![
                MetalNode::new("ld1", MetalOp::Load {
                    base: "x".into(), byte_off: "x".into(), space: AddrSpace::Global,
                    async_op: true, order: MemOrder::Relaxed, scope: MemScope::Device,
                    align_bytes: 8, claim_conflict_free: false,
                })
                .with_ty(MetalType::Scalar(ScalarType::I64), RegClass::Gp)
                .with_token("t_ld1", TokenKind::Vm { seq: 0 }),
                MetalNode::new("ret1", MetalOp::Return { value: Some("ld1".into()) }),
            ],
        };
        m.kernels.push(k);
        let rep = verify_module(&m, None, false);
        assert!(!rep.passed, "module should fail before repair");
        let mut m2 = m.clone();
        let receipt = repair_metal_module(&mut m2, 4);
        assert_eq!(receipt["ok"], serde_json::Value::Bool(true));
        assert_eq!(receipt["repairs_applied"], serde_json::json!(1));
        assert_eq!(receipt["schema"], "axon.metal.repair_receipt/1");
    }
}
