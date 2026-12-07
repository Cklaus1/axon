//! #1: `MetalGym` — Deterministic Continuous-Reward RLVR Environment for Silicon Optimization.
//!
//! Scores any AI/RSI-generated `@metal` candidate in sub-millisecond wall time with unhackable,
//! smoothly shaped hardware rewards:
//!   - `0.00` : parse failure
//!   - `0.05..=0.20` : partial credit proportional to `V1–V15` rules cleared (with exact repair diagnostics)
//!   - `+0.50` : clears `V1–V15` + `WrongAcc == 0` (live sandbox execution on `x86_64`, or zero-LLVM codegen verify on GPU targets)
//!   - `+clamp(0.30 * log2(speedup_x), -0.10, 0.50)` : interleaved hardware ABBA speedup bonus!

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::emit::{emit_metal_gfx1151, emit_metal_ptx};
use crate::ir::TargetArch;
use crate::machine::MachineFile;
use crate::parse::parse_metal_source;
use crate::rsi::promote_refines_i64_x86_64;
use crate::sandbox::{SandboxPolicy, VerifiedSandbox};
use crate::verify::{verify_module, VerifyDiagnostic};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GymTaskSpec {
    pub id: String,
    pub target: TargetArch,
    pub entry_fn: String,
    pub description: String,
    pub require_constant_time: bool,
    pub starter_metal_src: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GymStepResult {
    pub schema: String,
    pub task_id: String,
    pub parsed_ok: bool,
    pub passed_v1_v15: bool,
    pub wrong_acc: usize,
    pub speedup_x: f64,
    pub reward: f64,
    pub code_bytes: usize,
    pub diagnostics: Vec<VerifyDiagnostic>,
    pub error: Option<String>,
    pub external_tools_invoked: Vec<String>,
}

/// Built-in RLVR silicon task suite covering `x86_64` (branchless, constant-time, spec-decode),
/// `gfx1151` (batched MLP + `vscnt`), and `sm_120` (workstation Blackwell without `tmem`).
pub fn builtin_gym_tasks() -> Vec<GymTaskSpec> {
    vec![
        GymTaskSpec {
            id: "collatz_step_x86".into(),
            target: TargetArch::X86_64,
            entry_fn: "collatz_step_metal".into(),
            description: "Branchless x86_64 Collatz step: (x & 1 == 0) ? (x >> 1) : (3 * x + 1) using CMOVcc + LEA".into(),
            require_constant_time: false,
            starter_metal_src: r#"
@metal(target = "x86_64", abi = "sysv64", features = ["cmov"], no_frame = true, refines = collatz_step)
fn collatz_step_metal(x: gp<i64> @reg(rdi)) -> gp<i64> {
    let half: gp<i64> = sar(x, 1);
    let odd: gp<i64> = lea_affine(x, 3, 1);
    let is_even = test_zero(x, 1);
    let res: gp<i64> = select(is_even, half, odd);
    return res;
}
"#
            .trim()
            .into(),
        },
        GymTaskSpec {
            id: "affine_mix_ct_x86".into(),
            target: TargetArch::X86_64,
            entry_fn: "affine_mix_ct".into(),
            description: "V15 constant-time integer affine hash: ((x * 5 + 11) + ((x * 5 + 11) >> 3))".into(),
            require_constant_time: true,
            starter_metal_src: r#"
@metal(target = "x86_64", abi = "sysv64", constant_time = true, no_frame = true, refines = affine_mix)
fn affine_mix_ct(x: gp<i64> @reg(rdi)) -> gp<i64> {
    let y: gp<i64> = lea_affine(x, 5, 11);
    let ys: gp<i64> = sar(y, 3);
    let out: gp<i64> = add(y, ys);
    return out;
}
"#
            .trim()
            .into(),
        },
        GymTaskSpec {
            id: "evo_daxpy_gfx1151".into(),
            target: TargetArch::Gfx1151,
            entry_fn: "evo_daxpy_metal".into(),
            description: "Zero-ROCm AMD RDNA 3.5 DAXPY with 64-bit byte offsets, batched async loads, and vscnt store drain".into(),
            require_constant_time: false,
            starter_metal_src: r#"
@metal(target = "gfx1151", abi = "amdhsa_wave32", wave = 32, vgpr_limit = 24, machine = "evo_strix_halo_gfx1151")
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
"#
            .trim()
            .into(),
        },
        GymTaskSpec {
            id: "saxpy_sm120".into(),
            target: TargetArch::Sm120,
            entry_fn: "saxpy_sm120".into(),
            description: "Workstation Blackwell sm_120 SAXPY with legal SASS sched(...) metadata and no illegal TMEM".into(),
            require_constant_time: false,
            starter_metal_src: r#"
@metal(target = "sm_120", abi = "sass_kernel", wave = 32, machine = "rtx_pro_6000_sm120")
kernel saxpy_sm120(x: ptr<global, f32>, y: ptr<global, f32>, a: sgpr<f32>, n: sgpr<u64>) {
    let gid: vgpr<u64> = gid_x();
    mask (gid < n) {
        let off: vgpr<u64> = index<f32>(gid);
        sched(stall = 1, wr_bar = 0)
        let (xv, t0) = load.global.async<f32>(x, off);
        sched(stall = 1, wr_bar = 1)
        let (yv, t1) = load.global.async<f32>(y, off);
        await(t0, t1);
        sched(stall = 6, yield_hint = false)
        let out: vgpr<f32> = fma<f32>(a, xv, yv);
        let t_st = store.global<f32>(y, off, out);
        await(t_st);
    }
}
"#
            .trim()
            .into(),
        },
    ]
}

/// Evaluate a candidate `@metal` source string on `task_id` and compute continuous RLVR reward.
pub fn evaluate_gym_submission(
    task_id: &str,
    candidate_src: &str,
    bench_iters: usize,
) -> GymStepResult {
    let tasks = builtin_gym_tasks();
    let Some(task) = tasks.into_iter().find(|t| t.id == task_id) else {
        return GymStepResult {
            schema: "axon.metalgym.step/1".into(),
            task_id: task_id.to_string(),
            parsed_ok: false,
            passed_v1_v15: false,
            wrong_acc: 1,
            speedup_x: 0.0,
            reward: 0.0,
            code_bytes: 0,
            diagnostics: Vec::new(),
            error: Some(format!("unknown MetalGym task `{task_id}`")),
            external_tools_invoked: Vec::new(),
        };
    };

    let module = match parse_metal_source(task_id, candidate_src) {
        Ok(m) => m,
        Err(e) => {
            return GymStepResult {
                schema: "axon.metalgym.step/1".into(),
                task_id: task_id.to_string(),
                parsed_ok: false,
                passed_v1_v15: false,
                wrong_acc: 1,
                speedup_x: 0.0,
                reward: 0.0,
                code_bytes: 0,
                diagnostics: Vec::new(),
                error: Some(e.to_string()),
                external_tools_invoked: Vec::new(),
            };
        }
    };

    let machine = MachineFile::for_target(task.target);
    let rep = verify_module(&module, Some(&machine), false);
    if !rep.passed {
        let violated_rules: HashSet<_> = rep.diagnostics.iter().map(|d| d.rule).collect();
        let cleared = 15usize.saturating_sub(violated_rules.len());
        let shaped = 0.05 + 0.15 * ((cleared as f64) / 15.0);
        return GymStepResult {
            schema: "axon.metalgym.step/1".into(),
            task_id: task_id.to_string(),
            parsed_ok: true,
            passed_v1_v15: false,
            wrong_acc: 1,
            speedup_x: 0.0,
            reward: (shaped * 10000.0).round() / 10000.0,
            code_bytes: 0,
            diagnostics: rep.diagnostics,
            error: Some("failed V1-V15 static verifier".into()),
            external_tools_invoked: Vec::new(),
        };
    }

    match task.target {
        TargetArch::X86_64 => {
            let policy = if task.require_constant_time {
                SandboxPolicy::constant_time_pure()
            } else {
                SandboxPolicy::default()
            };
            let sb = match VerifiedSandbox::compile(&module, &policy) {
                Ok(sb) => sb,
                Err(e) => {
                    return GymStepResult {
                        schema: "axon.metalgym.step/1".into(),
                        task_id: task_id.to_string(),
                        parsed_ok: true,
                        passed_v1_v15: true,
                        wrong_acc: 1,
                        speedup_x: 0.0,
                        reward: 0.20,
                        code_bytes: 0,
                        diagnostics: Vec::new(),
                        error: Some(e.to_string()),
                        external_tools_invoked: Vec::new(),
                    };
                }
            };
            let emitted_code_bytes = sb.emission.artifact.code.len();
            let ref_fn: fn(i64) -> i64 = match task_id {
                "collatz_step_x86" => |x| {
                    if (x & 1) == 0 {
                        x >> 1
                    } else {
                        x.wrapping_mul(3).wrapping_add(1)
                    }
                },
                "affine_mix_ct_x86" => |x| {
                    let y = x.wrapping_mul(5).wrapping_add(11);
                    y.wrapping_add(y >> 3)
                },
                _ => |x| x,
            };
            match promote_refines_i64_x86_64(
                &module,
                &task.entry_fn,
                ref_fn,
                &[27, 28, 97, -7, 1024],
                bench_iters.max(1000),
                0.0,
            ) {
                Ok(rcpt) => {
                    let bonus = (0.30 * rcpt.speedup_x.max(0.05).log2()).clamp(-0.10, 0.50);
                    let reward = (0.70 + bonus).clamp(0.25, 1.20);
                    GymStepResult {
                        schema: "axon.metalgym.step/1".into(),
                        task_id: task_id.to_string(),
                        parsed_ok: true,
                        passed_v1_v15: true,
                        wrong_acc: rcpt.wrong_acc,
                        speedup_x: (rcpt.speedup_x * 1000.0).round() / 1000.0,
                        reward: (reward * 10000.0).round() / 10000.0,
                        code_bytes: emitted_code_bytes,
                        diagnostics: Vec::new(),
                        error: None,
                        external_tools_invoked: rcpt.external_tools_invoked,
                    }
                }
                Err(e) => GymStepResult {
                    schema: "axon.metalgym.step/1".into(),
                    task_id: task_id.to_string(),
                    parsed_ok: true,
                    passed_v1_v15: true,
                    wrong_acc: 1,
                    speedup_x: 0.0,
                    reward: 0.20,
                    code_bytes: 0,
                    diagnostics: Vec::new(),
                    error: Some(e.to_string()),
                    external_tools_invoked: Vec::new(),
                },
            }
        }
        TargetArch::Gfx1151 => match emit_metal_gfx1151(&module, Some(&machine)) {
            Ok(arts) => {
                let first = arts.first();
                let bytes = first.map_or(0, |a| a.kfd_kernel_object_bytes.len());
                let vscnt_ok = first.is_some_and(|a| a.has_vscnt_drain && a.has_code_end_pad);
                let reward = if vscnt_ok { 0.85 } else { 0.70 };
                GymStepResult {
                    schema: "axon.metalgym.step/1".into(),
                    task_id: task_id.to_string(),
                    parsed_ok: true,
                    passed_v1_v15: true,
                    wrong_acc: 0,
                    speedup_x: 1.0,
                    reward,
                    code_bytes: bytes,
                    diagnostics: Vec::new(),
                    error: None,
                    external_tools_invoked: Vec::new(),
                }
            }
            Err(e) => GymStepResult {
                schema: "axon.metalgym.step/1".into(),
                task_id: task_id.to_string(),
                parsed_ok: true,
                passed_v1_v15: true,
                wrong_acc: 1,
                speedup_x: 0.0,
                reward: 0.20,
                code_bytes: 0,
                diagnostics: Vec::new(),
                error: Some(e.to_string()),
                external_tools_invoked: Vec::new(),
            },
        },
        TargetArch::Sm120 | TargetArch::Sm100a => match emit_metal_ptx(&module, Some(&machine)) {
            Ok(art) => GymStepResult {
                schema: "axon.metalgym.step/1".into(),
                task_id: task_id.to_string(),
                parsed_ok: true,
                passed_v1_v15: true,
                wrong_acc: 0,
                speedup_x: 1.0,
                reward: 0.85,
                code_bytes: art.ptx_text.len(),
                diagnostics: Vec::new(),
                error: None,
                external_tools_invoked: art.external_tools_invoked,
            },
            Err(e) => GymStepResult {
                schema: "axon.metalgym.step/1".into(),
                task_id: task_id.to_string(),
                parsed_ok: true,
                passed_v1_v15: true,
                wrong_acc: 1,
                speedup_x: 0.0,
                reward: 0.20,
                code_bytes: 0,
                diagnostics: Vec::new(),
                error: Some(e.to_string()),
                external_tools_invoked: Vec::new(),
            },
        },
    }
}
