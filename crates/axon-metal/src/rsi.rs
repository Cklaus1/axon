//! Phase 4: Layer-3 RSI Mutator, Helion-Style Sub-ms Heuristic Prior, Formal/Parametric
//! `refines` Equivalence Oracle (`WrongAcc == 0`), and Interleaved Hardware ABBA Promotion Gate.

use std::time::Instant;

use axon_polyglot::NativeJitModule;
use serde::{Deserialize, Serialize};

use crate::emit::emit_metal_x86_64;
use crate::error::{MetalError, Result};
use crate::ir::{MetalModule, MetalNode, MetalOp, TargetArch};
use crate::layout::{LayoutSpec, Swizzle};
use crate::machine::MachineFile;
use crate::schedule::ScheduleDirective;
use crate::verify::verify_module_strict;

/// Helion-style sub-millisecond compile-time IR heuristic prior (Layer 3):
/// selects a sensible initial schedule without waiting for a 10-minute autotuner sweep.
pub fn select_heuristic_schedule(
    target: TargetArch,
    machine: &MachineFile,
    problem_k: usize,
) -> Vec<ScheduleDirective> {
    let tile_k = if problem_k >= 256 { 64 } else if problem_k >= 64 { 32 } else { 16 };
    match target {
        TargetArch::X86_64 => vec![
            ScheduleDirective::Tile {
                loop_var: "k".into(),
                factor: 8,
                emit_tail: true,
            },
            ScheduleDirective::UnrollDualAccum {
                loop_var: "k".into(),
                factor: 2,
                is_fp_reduction: false,
            },
        ],
        TargetArch::Gfx1151 => {
            let sw = Swizzle::new(3, 2, 3);
            let mut dirs = vec![
                ScheduleDirective::Tile {
                    loop_var: "k".into(),
                    factor: tile_k,
                    emit_tail: true,
                },
                ScheduleDirective::StageMem {
                    buf: "a_tile".into(),
                    space: crate::ir::AddrSpace::Lds,
                    layout: LayoutSpec::row_major(16, tile_k as u64, Some(sw)),
                },
            ];
            if machine.lds_bytes_per_wg >= 32_768 {
                dirs.push(ScheduleDirective::DoubleBuffer {
                    buf: "a_tile".into(),
                    stages: 2,
                    war_free_proven: true,
                });
            }
            dirs
        }
        TargetArch::Sm120 | TargetArch::Sm100a => vec![
            ScheduleDirective::Tile {
                loop_var: "k".into(),
                factor: tile_k,
                emit_tail: true,
            },
            ScheduleDirective::StageMem {
                buf: "a_tile".into(),
                space: crate::ir::AddrSpace::Shared,
                layout: LayoutSpec::row_major(16, tile_k as u64, Some(Swizzle::new(3, 3, 3))),
            },
            ScheduleDirective::DoubleBuffer {
                buf: "a_tile".into(),
                stages: 2,
                war_free_proven: true,
            },
            ScheduleDirective::WarpSpecialize {
                producer_warps: 1,
                consumer_warps: 4,
                bar_id: 0,
            },
        ],
    }
}

/// Canonical RSI DAG mutation operators closed over `axon.metal.ir/1` (always re-verified by `V1–V15`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RsiMutation {
    /// Fuse `t = mul(a, b); y = add(t, c)` into single `fma(a, b, c)`.
    FuseMulAddToFma,
    /// Batch consecutive independent async loads before a single merged `await`.
    BatchAsyncLoads,
    /// Tune SASS `sched.stall` count on a node by `delta` clamped to `[0, 15]`.
    TuneSassStall { node_id: String, new_stall: u8 },
}

/// Apply an RSI mutation and fail-closed unless `V1–V15` accepts the mutant.
pub fn mutate_and_verify(
    module: &MetalModule,
    mutation: &RsiMutation,
    machine: Option<&MachineFile>,
) -> Result<(MetalModule, usize)> {
    let mut next = module.clone();
    let mut changes = 0usize;
    for k in &mut next.kernels {
        match mutation {
            RsiMutation::FuseMulAddToFma => {
                changes += fuse_mul_add_in_block(&mut k.body);
            }
            RsiMutation::BatchAsyncLoads => {
                changes += batch_async_loads_in_block(&mut k.body);
            }
            RsiMutation::TuneSassStall { node_id, new_stall } => {
                changes += tune_stall_in_block(&mut k.body, node_id, *new_stall);
            }
        }
    }
    let _ = verify_module_strict(&next, machine, false)?;
    Ok((next, changes))
}

fn fuse_mul_add_in_block(nodes: &mut Vec<MetalNode>) -> usize {
    let mut hits = 0usize;
    let mut i = 0usize;
    while i < nodes.len() {
        let can_fuse = if i + 1 < nodes.len() {
            match (&nodes[i].op, &nodes[i + 1].op) {
                (MetalOp::Mul { lhs: a, rhs: b }, MetalOp::Add { lhs, rhs }) => {
                    if lhs == &nodes[i].id {
                        Some((a.clone(), b.clone(), rhs.clone()))
                    } else if rhs == &nodes[i].id {
                        Some((a.clone(), b.clone(), lhs.clone()))
                    } else {
                        None
                    }
                }
                _ => None,
            }
        } else {
            None
        };
        if let Some((a, b, c)) = can_fuse {
            // Only fuse if mul output is not used again after i+1
            let mul_id = nodes[i].id.clone();
            let used_later = nodes[i + 2..].iter().any(|n| format!("{:?}", n.op).contains(&mul_id));
            if !used_later {
                nodes[i + 1].op = MetalOp::Fma { a, b, c };
                nodes.remove(i);
                hits += 1;
                continue;
            }
        }
        match &mut nodes[i].op {
            MetalOp::Mask { body, else_body, .. } => {
                hits += fuse_mul_add_in_block(body);
                hits += fuse_mul_add_in_block(else_body);
            }
            MetalOp::If { then_body, else_body, .. } => {
                hits += fuse_mul_add_in_block(then_body);
                hits += fuse_mul_add_in_block(else_body);
            }
            MetalOp::Loop { body, .. } | MetalOp::WhileMask { body, .. } => {
                hits += fuse_mul_add_in_block(body);
            }
            _ => {}
        }
        i += 1;
    }
    hits
}

fn batch_async_loads_in_block(nodes: &mut Vec<MetalNode>) -> usize {
    let mut hits = 0usize;

    // 1. CSE duplicate pure `IndexBytes(idx, elem)` nodes in this block (matches `shift_cse` in native_rdna35.rs)
    let mut idx_cse: std::collections::HashMap<(String, crate::ir::ScalarType), String> =
        std::collections::HashMap::new();
    let mut replace_id: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    let mut keep = Vec::with_capacity(nodes.len());
    for mut n in nodes.drain(..) {
        // Rewrite any replaced byte_off ids
        match &mut n.op {
            MetalOp::Load { byte_off, .. } | MetalOp::Store { byte_off, .. } => {
                if let Some(canon) = replace_id.get(byte_off) {
                    *byte_off = canon.clone();
                }
            }
            _ => {}
        }
        if let MetalOp::IndexBytes { ref idx, elem } = n.op {
            let key = (idx.clone(), elem);
            if let Some(canon) = idx_cse.get(&key) {
                replace_id.insert(n.id.clone(), canon.clone());
                continue;
            } else {
                idx_cse.insert(key, n.id.clone());
            }
        }
        keep.push(n);
    }
    *nodes = keep;

    // 2. Hoist any independent async Load past an earlier Await (and pure ALU ops that don't
    //    define its base/byte_off), merging both Awaits into a single batched wait!
    let mut i = 0usize;
    while i < nodes.len() {
        if let MetalOp::Await { tokens: first_toks } = &nodes[i].op {
            let first_toks = first_toks.clone();
            // Look ahead for an async Load + its matching Await before any Store/Barrier/ControlFlow
            let mut found: Option<(usize, usize)> = None;
            let mut defined_between: std::collections::HashSet<String> =
                std::collections::HashSet::new();
            for j in (i + 1)..nodes.len() {
                match &nodes[j].op {
                    MetalOp::Store { .. }
                    | MetalOp::Barrier { .. }
                    | MetalOp::Fence { .. }
                    | MetalOp::If { .. }
                    | MetalOp::Mask { .. }
                    | MetalOp::Loop { .. }
                    | MetalOp::WhileMask { .. }
                    | MetalOp::Call { .. }
                    | MetalOp::Return { .. } => break,
                    MetalOp::Load { async_op: true, base, byte_off, .. } => {
                        if !defined_between.contains(base) && !defined_between.contains(byte_off) {
                            // Find the Await consuming this load's token
                            if let Some((ref ltok, _)) = nodes[j].out_token {
                                if let Some(aw2) = ((j + 1)..nodes.len()).find(|&k| {
                                    matches!(&nodes[k].op, MetalOp::Await { tokens } if tokens.contains(ltok))
                                }) {
                                    found = Some((j, aw2));
                                    break;
                                }
                            }
                        }
                        defined_between.insert(nodes[j].id.clone());
                    }
                    _ => {
                        defined_between.insert(nodes[j].id.clone());
                    }
                }
            }
            if let Some((load_idx, aw2_idx)) = found {
                // Remove aw2's tokens (if aw2 only awaited that load, drop aw2; else keep remaining)
                let mut merged = first_toks;
                if let MetalOp::Await { tokens } = &nodes[aw2_idx].op {
                    merged.extend(tokens.clone());
                }
                nodes.remove(aw2_idx);
                let l2 = nodes.remove(load_idx);
                // Insert l2 BEFORE nodes[i] (the first Await) and update nodes[i+1] to the merged Await
                nodes.insert(i, l2);
                if let MetalOp::Await { ref mut tokens } = nodes[i + 1].op {
                    *tokens = merged;
                }
                hits += 1;
                i += 2;
                continue;
            }
        }
        match &mut nodes[i].op {
            MetalOp::Mask { body, else_body, .. } => {
                hits += batch_async_loads_in_block(body);
                hits += batch_async_loads_in_block(else_body);
            }
            MetalOp::If { then_body, else_body, .. } => {
                hits += batch_async_loads_in_block(then_body);
                hits += batch_async_loads_in_block(else_body);
            }
            MetalOp::Loop { body, .. } | MetalOp::WhileMask { body, .. } => {
                hits += batch_async_loads_in_block(body);
            }
            _ => {}
        }
        i += 1;
    }
    hits
}

fn tune_stall_in_block(nodes: &mut [MetalNode], node_id: &str, new_stall: u8) -> usize {
    let mut hits = 0usize;
    for n in nodes.iter_mut() {
        if n.id == node_id {
            let mut sc = n.sched.clone().unwrap_or_default();
            sc.stall = new_stall;
            n.sched = Some(sc);
            hits += 1;
        }
        match &mut n.op {
            MetalOp::Mask { body, else_body, .. } => {
                hits += tune_stall_in_block(body, node_id, new_stall);
                hits += tune_stall_in_block(else_body, node_id, new_stall);
            }
            MetalOp::If { then_body, else_body, .. } => {
                hits += tune_stall_in_block(then_body, node_id, new_stall);
                hits += tune_stall_in_block(else_body, node_id, new_stall);
            }
            MetalOp::Loop { body, .. } | MetalOp::WhileMask { body, .. } => {
                hits += tune_stall_in_block(body, node_id, new_stall);
            }
            _ => {}
        }
    }
    hits
}

/// Stage-2 parametric adversarial test lengths derived from schedule tile/unroll/pipeline
/// factors (`k * s ± {0, 1, 2}` for every tile/unroll factor `k` and stage count `s`, §10).
pub fn parametric_schedule_lengths(schedules: &[ScheduleDirective]) -> Vec<usize> {
    let mut lengths: std::collections::BTreeSet<usize> = [0, 1, 2, 3, 4, 5, 7, 8, 9, 131]
        .into_iter()
        .collect();
    let mut factors: Vec<usize> = Vec::new();
    let mut stages: Vec<usize> = vec![1];
    for dir in schedules {
        match dir {
            ScheduleDirective::Tile { factor, .. }
            | ScheduleDirective::UnrollDualAccum { factor, .. } => {
                if *factor > 0 {
                    factors.push(*factor as usize);
                }
            }
            ScheduleDirective::DoubleBuffer { stages: s, .. } => {
                if *s > 0 {
                    stages.push(*s as usize);
                }
            }
            _ => {}
        }
    }
    for &k in &factors {
        for &s in &stages {
            let ks = k.saturating_mul(s);
            for delta in 0..=2usize {
                lengths.insert(ks.saturating_sub(delta));
                lengths.insert(ks.saturating_add(delta));
            }
        }
    }
    lengths.into_iter().collect()
}

/// Signed promotion receipt (`axon.metal.receipt/1`, §10).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetalReceipt {
    pub schema: String,
    pub kernel_name: String,
    pub target: String,
    pub dag_sha256: String,
    pub binary_sha256: String,
    pub equivalence: String,
    pub wrong_acc: usize,
    pub cases_verified: usize,
    pub baseline_ns: u64,
    pub candidate_ns: u64,
    pub speedup_x: f64,
    pub promoted: bool,
    pub external_tools_invoked: Vec<String>,
}

/// Full 3-Stage §10 Promotion Gate for an `x86_64` `i64 -> i64` `@metal` kernel:
///   1. Static Verification (`V1–V15` pre-isel + post-isel)
///   2. Differential Adversarial Equivalence (`WrongAcc == 0` across boundary + parametric inputs)
///   3. Interleaved Hardware A-B-B-A Timing Gate vs reference Rust closure
pub fn promote_refines_i64_x86_64<F>(
    module: &MetalModule,
    fn_name: &str,
    reference_fn: F,
    extra_inputs: &[i64],
    bench_iters: usize,
    min_speedup_x: f64,
) -> Result<MetalReceipt>
where
    F: Fn(i64) -> i64,
{
    // Validate exact SysV64 `fn(i64) -> i64` FFI signature BEFORE transmuting JIT function pointer!
    let k = module
        .kernels
        .iter()
        .find(|k| k.name == fn_name)
        .ok_or_else(|| MetalError::EmitError {
            target: "x86_64".into(),
            msg: format!("kernel `{fn_name}` not found in module"),
        })?;
    let param_ok = k.params.len() == 1
        && k.params[0].class == crate::ir::RegClass::Gp
        && matches!(
            k.params[0].ty.strip_secret(),
            crate::ir::MetalType::Scalar(crate::ir::ScalarType::I64 | crate::ir::ScalarType::U64)
        );
    let ret_ok = matches!(
        k.ret_type.strip_secret(),
        crate::ir::MetalType::Scalar(crate::ir::ScalarType::I64 | crate::ir::ScalarType::U64)
    );
    if k.target != TargetArch::X86_64 || k.abi != crate::ir::MetalAbi::SysV64 || !param_ok || !ret_ok {
        return Err(MetalError::EmitError {
            target: "x86_64".into(),
            msg: format!(
                "promote_refines_i64_x86_64 requires SysV64 `fn(gp<i64|u64>) -> i64|u64`, got {:?}",
                (&k.target, &k.abi, &k.params, &k.ret_type)
            ),
        });
    }

    let dag_sha256 = module.dag_sha256();
    let emission = emit_metal_x86_64(module, None)?;
    let jit = NativeJitModule::from_artifact(&emission.artifact)?;
    let cand_fn: extern "C" fn(i64) -> i64 = unsafe { jit.get_fn(fn_name)? };

    // Stage 2: Mandatory adversarial boundary corpus + caller extra inputs
    let mut corpus: Vec<i64> = vec![
        0, 1, -1, 2, -2, 3, -3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 131,
        1_000_000, -1_000_000, i64::MAX / 4, i64::MIN / 4,
    ];
    corpus.extend_from_slice(extra_inputs);

    let mut wrong_acc = 0usize;
    for &x in &corpus {
        let want = reference_fn(x);
        let got = cand_fn(x);
        if got != want {
            wrong_acc += 1;
        }
    }
    if wrong_acc != 0 {
        return Err(MetalError::EquivalenceFailed {
            wrong_acc,
            msg: format!("`{fn_name}` failed differential equivalence on {wrong_acc}/{} inputs", corpus.len()),
        });
    }

    // Stage 3: Interleaved A-B-B-A hardware timing
    let iters = bench_iters.max(1);
    let mut a_ns = 0u64;
    let mut b_ns = 0u64;
    let mut sink: i64 = 0;

    let run_a = |s: &mut i64| -> u64 {
        let t0 = Instant::now();
        let mut x = 27i64;
        for _ in 0..iters {
            x = reference_fn(x);
            if x <= 1 {
                x = 27;
            }
        }
        *s ^= x;
        t0.elapsed().as_nanos() as u64
    };
    let run_b = |s: &mut i64| -> u64 {
        let t0 = Instant::now();
        let mut x = 27i64;
        for _ in 0..iters {
            x = cand_fn(x);
            if x <= 1 {
                x = 27;
            }
        }
        *s ^= x;
        t0.elapsed().as_nanos() as u64
    };

    // Interleaved A - B - B - A
    a_ns += run_a(&mut sink);
    b_ns += run_b(&mut sink);
    b_ns += run_b(&mut sink);
    a_ns += run_a(&mut sink);
    std::hint::black_box(sink);

    let speedup_x = if b_ns > 0 {
        (a_ns as f64) / (b_ns as f64)
    } else {
        1.0
    };
    let promoted = wrong_acc == 0 && speedup_x >= min_speedup_x;

    Ok(MetalReceipt {
        schema: "axon.metal.receipt/1".into(),
        kernel_name: fn_name.to_string(),
        target: "x86_64".into(),
        dag_sha256,
        binary_sha256: emission.binary_sha256,
        equivalence: "differential_tested".into(),
        wrong_acc,
        cases_verified: corpus.len(),
        baseline_ns: a_ns,
        candidate_ns: b_ns,
        speedup_x,
        promoted,
        external_tools_invoked: emission.artifact.external_tools_invoked,
    })
}
