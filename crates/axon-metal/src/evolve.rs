//! #2: `axon-metal-evolve` — In-Process Typed DAG Superoptimizer & DPO Pair Harvester.
//!
//! Mutates `axon.metal.ir/1` DAGs directly in RAM (zero text parsing, zero LLVM, zero subprocesses),
//! gates every mutant through `VerifiedSandbox` (`V1–V15` + `WrongAcc == 0`), measures interleaved
//! hardware ABBA timing, and exports `axon.metal.dpo_pair/1` training pairs for RSI distillation.

use std::collections::HashMap;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::ir::{MetalModule, MetalNode, MetalOp};
use crate::rsi::{mutate_and_verify, RsiMutation};
use crate::sandbox::{SandboxPolicy, VerifiedSandbox};

/// Evolutionary DAG mutation operators over `axon.metal.ir/1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvolveOp {
    /// Replace `mul(x, 3|5|9)` (+ optional `add(_, c)`) with 1-cycle `LeaAffine(x, mul, c)`.
    StrengthReduceMulToLea,
    /// Replace `mul(x, 2^k)` (`k in 1..=62`) with 1-cycle `Shl(x, k)`.
    StrengthReduceMulPow2ToShift,
    /// Fuse `shl(x, 1|2|3)` followed by `add(_, c)` into 1-cycle `LeaAffine(x, 2|4|8, c)`.
    FuseShiftAddToLea,
    /// Enable `no_frame = true` on leaf functions (eliminates `push rbp; mov rbp, rsp; pop rbp`).
    EliminateLeafFrame,
    /// Fuse `mul(a, b) + c` -> `fma(a, b, c)`.
    FuseMulAddToFma,
    /// Batch independent async loads before a single merged `await`.
    BatchAsyncLoads,
}

/// DPO / RLVR training pair harvested whenever an evolved `@metal` kernel clears `V1–V15`,
/// `WrongAcc == 0`, and beats baseline hardware timing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetalDpoPair {
    pub schema: String,
    pub kernel_name: String,
    pub target: String,
    pub mutation_applied: String,
    pub rejected_dag_sha256: String,
    pub chosen_dag_sha256: String,
    pub rejected_dag: MetalModule,
    pub chosen_dag: MetalModule,
    pub baseline_ns: u64,
    pub winner_ns: u64,
    pub speedup_x: f64,
    pub wrong_acc: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvolveReport {
    pub schema: String,
    pub kernel_name: String,
    pub candidates_evaluated: usize,
    pub candidates_valid: usize,
    pub elapsed_ms: f64,
    pub evals_per_sec: f64,
    pub baseline_ns: u64,
    pub best_ns: u64,
    pub best_speedup_x: f64,
    pub best_mutations: Vec<String>,
    pub dpo_pairs_harvested: usize,
    pub dpo_pairs: Vec<MetalDpoPair>,
    pub best_module: MetalModule,
}

/// Apply an evolutionary DAG rewrite and verify `V1–V15`.
pub fn apply_evolve_op(module: &MetalModule, op: &EvolveOp) -> Result<(MetalModule, usize)> {
    match op {
        EvolveOp::FuseMulAddToFma => mutate_and_verify(module, &RsiMutation::FuseMulAddToFma, None),
        EvolveOp::BatchAsyncLoads => mutate_and_verify(module, &RsiMutation::BatchAsyncLoads, None),
        EvolveOp::EliminateLeafFrame => {
            let mut next = module.clone();
            let mut hits = 0usize;
            for k in &mut next.kernels {
                if !k.no_frame {
                    k.no_frame = true;
                    hits += 1;
                }
            }
            let _ = crate::verify::verify_module_strict(&next, None, false)?;
            Ok((next, hits))
        }
        EvolveOp::StrengthReduceMulToLea => {
            let mut next = module.clone();
            let mut hits = 0usize;
            for k in &mut next.kernels {
                hits += strength_reduce_mul_add_to_lea(&mut k.body);
            }
            let _ = crate::verify::verify_module_strict(&next, None, false)?;
            Ok((next, hits))
        }
        EvolveOp::StrengthReduceMulPow2ToShift => {
            let mut next = module.clone();
            let mut hits = 0usize;
            for k in &mut next.kernels {
                hits += strength_reduce_mul_pow2_to_shift(&mut k.body);
            }
            let _ = crate::verify::verify_module_strict(&next, None, false)?;
            Ok((next, hits))
        }
        EvolveOp::FuseShiftAddToLea => {
            let mut next = module.clone();
            let mut hits = 0usize;
            for k in &mut next.kernels {
                hits += fuse_shift_add_to_lea(&mut k.body);
            }
            let _ = crate::verify::verify_module_strict(&next, None, false)?;
            Ok((next, hits))
        }
    }
}

fn prune_dead_int_consts(nodes: &mut Vec<MetalNode>) {
    let mut used_ids: std::collections::HashSet<String> = std::collections::HashSet::new();
    for n in nodes.iter() {
        collect_used_ids(&n.op, &mut used_ids);
    }
    nodes.retain(|n| !matches!(n.op, MetalOp::IntConst { .. }) || used_ids.contains(&n.id));
}

fn strength_reduce_mul_pow2_to_shift(nodes: &mut Vec<MetalNode>) -> usize {
    let mut consts: HashMap<String, i64> = HashMap::new();
    for n in nodes.iter() {
        if let MetalOp::IntConst { value } = n.op {
            consts.insert(n.id.clone(), value);
        }
    }
    let mut hits = 0usize;
    for n in nodes.iter_mut() {
        let repl = match &n.op {
            MetalOp::Mul { lhs, rhs } => {
                if let Some(&k) = consts.get(rhs) {
                    if k > 1 && (k as u64).is_power_of_two() {
                        Some((lhs.clone(), (k as u64).trailing_zeros() as u8))
                    } else {
                        None
                    }
                } else if let Some(&k) = consts.get(lhs) {
                    if k > 1 && (k as u64).is_power_of_two() {
                        Some((rhs.clone(), (k as u64).trailing_zeros() as u8))
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some((val, shift)) = repl {
            n.op = MetalOp::Shl { val, shift };
            hits += 1;
        }
    }
    if hits > 0 {
        prune_dead_int_consts(nodes);
    }
    hits
}

fn fuse_shift_add_to_lea(nodes: &mut Vec<MetalNode>) -> usize {
    let mut consts: HashMap<String, i64> = HashMap::new();
    for n in nodes.iter() {
        if let MetalOp::IntConst { value } = n.op {
            consts.insert(n.id.clone(), value);
        }
    }
    let mut hits = 0usize;
    let mut i = 0usize;
    while i + 1 < nodes.len() {
        let shl_match = match &nodes[i].op {
            MetalOp::Shl { val, shift } if matches!(*shift, 1 | 2 | 3) => {
                Some((val.clone(), 1i64 << *shift))
            }
            _ => None,
        };
        if let Some((base, mul_k)) = shl_match {
            let tid = nodes[i].id.clone();
            let add_c = match &nodes[i + 1].op {
                MetalOp::Add { lhs, rhs } if lhs == &tid => consts.get(rhs).copied(),
                MetalOp::Add { lhs, rhs } if rhs == &tid => consts.get(lhs).copied(),
                _ => None,
            };
            if let Some(c) = add_c {
                if i32::try_from(c).is_ok()
                    && !nodes[i + 2..].iter().any(|n| node_uses_id(&n.op, &tid))
                {
                    nodes[i + 1].op = MetalOp::LeaAffine { base, mul: mul_k, add: c };
                    nodes.remove(i);
                    hits += 1;
                    continue;
                }
            }
        }
        i += 1;
    }
    if hits > 0 {
        prune_dead_int_consts(nodes);
    }
    hits
}

fn strength_reduce_mul_add_to_lea(nodes: &mut Vec<MetalNode>) -> usize {
    let mut consts: HashMap<String, i64> = HashMap::new();
    for n in nodes.iter() {
        if let MetalOp::IntConst { value } = n.op {
            consts.insert(n.id.clone(), value);
        }
    }
    let mut hits = 0usize;
    let mut i = 0usize;
    while i < nodes.len() {
        // Match `t = mul(x, k)` where k in {3, 5, 9}
        let mul_match = match &nodes[i].op {
            MetalOp::Mul { lhs, rhs } => {
                if let Some(&k) = consts.get(rhs) {
                    if matches!(k, 3 | 5 | 9) {
                        Some((lhs.clone(), k))
                    } else {
                        None
                    }
                } else if let Some(&k) = consts.get(lhs) {
                    if matches!(k, 3 | 5 | 9) {
                        Some((rhs.clone(), k))
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some((base, k)) = mul_match {
            // Check if next node is `add(t, c)` with i32 constant `c`
            let mut fused_add = false;
            if i + 1 < nodes.len() {
                let tid = nodes[i].id.clone();
                let add_c = match &nodes[i + 1].op {
                    MetalOp::Add { lhs, rhs } if lhs == &tid => consts.get(rhs).copied(),
                    MetalOp::Add { lhs, rhs } if rhs == &tid => consts.get(lhs).copied(),
                    _ => None,
                };
                if let Some(c) = add_c {
                    if i32::try_from(c).is_ok() {
                        // Ensure `tid` is not referenced after `i + 1`
                        let used_later = nodes[i + 2..]
                            .iter()
                            .any(|n| node_uses_id(&n.op, &tid));
                        if !used_later {
                            nodes[i + 1].op = MetalOp::LeaAffine { base: base.clone(), mul: k, add: c };
                            nodes.remove(i);
                            hits += 1;
                            fused_add = true;
                        }
                    }
                }
            }
            if !fused_add {
                nodes[i].op = MetalOp::LeaAffine { base, mul: k, add: 0 };
                hits += 1;
                i += 1;
            }
            continue;
        }
        i += 1;
    }
    // Prune unused IntConst nodes left dead after LEA fusion so register pressure drops too!
    let mut used_ids: std::collections::HashSet<String> = std::collections::HashSet::new();
    for n in nodes.iter() {
        collect_used_ids(&n.op, &mut used_ids);
    }
    nodes.retain(|n| !matches!(n.op, MetalOp::IntConst { .. }) || used_ids.contains(&n.id));
    hits
}

fn node_uses_id(op: &MetalOp, target: &str) -> bool {
    let mut s = std::collections::HashSet::new();
    collect_used_ids(op, &mut s);
    s.contains(target)
}

fn collect_used_ids(op: &MetalOp, out: &mut std::collections::HashSet<String>) {
    match op {
        MetalOp::Add { lhs, rhs }
        | MetalOp::Sub { lhs, rhs }
        | MetalOp::Mul { lhs, rhs }
        | MetalOp::Div { lhs, rhs, .. }
        | MetalOp::Rem { lhs, rhs, .. }
        | MetalOp::BitAnd { lhs, rhs }
        | MetalOp::BitOr { lhs, rhs }
        | MetalOp::BitXor { lhs, rhs }
        | MetalOp::Cmp { lhs, rhs, .. } => {
            out.insert(lhs.clone());
            out.insert(rhs.clone());
        }
        MetalOp::Fma { a, b, c } | MetalOp::MmaSync { a, b, c } | MetalOp::Wmma { a, b, c } => {
            out.insert(a.clone());
            out.insert(b.clone());
            out.insert(c.clone());
        }
        MetalOp::Select { cond, then_val, else_val } => {
            out.insert(cond.clone());
            out.insert(then_val.clone());
            out.insert(else_val.clone());
        }
        MetalOp::Sar { val, .. }
        | MetalOp::Shl { val, .. }
        | MetalOp::Shr { val, .. }
        | MetalOp::LeaAffine { base: val, .. }
        | MetalOp::IndexBytes { idx: val, .. }
        | MetalOp::Declassify { val }
        | MetalOp::ReadFirstLane { val }
        | MetalOp::VMov { val }
        | MetalOp::IntToFloat { val }
        | MetalOp::FloatToInt { val }
        | MetalOp::FloatToFloat { val }
        | MetalOp::Round { val, .. }
        | MetalOp::Abs { val }
        | MetalOp::SignExtend { val }
        | MetalOp::Sqrt { val } => {
            out.insert(val.clone());
        }
        MetalOp::Load { base, byte_off, .. } => {
            out.insert(base.clone());
            out.insert(byte_off.clone());
        }
        MetalOp::Store { base, byte_off, val, .. } => {
            out.insert(base.clone());
            out.insert(byte_off.clone());
            out.insert(val.clone());
        }
        MetalOp::Call { args, .. } => {
            for a in args {
                out.insert(a.clone());
            }
        }
        MetalOp::Return { value: Some(v) } => {
            out.insert(v.clone());
        }
        MetalOp::If { cond, then_body, else_body } => {
            out.insert(cond.clone());
            for n in then_body.iter().chain(else_body.iter()) {
                collect_used_ids(&n.op, out);
            }
        }
        MetalOp::Mask { cond, body, else_body } => {
            out.insert(cond.clone());
            for n in body.iter().chain(else_body.iter()) {
                collect_used_ids(&n.op, out);
            }
        }
        MetalOp::Loop { cond, body, .. } | MetalOp::WhileMask { cond, body } => {
            out.insert(cond.clone());
            for n in body {
                collect_used_ids(&n.op, out);
            }
        }
        MetalOp::CountedLoop { start, end, carries, body, .. } => {
            out.insert(start.clone());
            out.insert(end.clone());
            for c in carries {
                out.insert(c.init_id.clone());
                out.insert(c.next_id.clone());
            }
            for n in body {
                collect_used_ids(&n.op, out);
            }
        }
        _ => {}
    }
}

fn time_sandbox_abba(
    base: &VerifiedSandbox,
    cand: &VerifiedSandbox,
    fn_name: &str,
    iters: usize,
) -> Result<(u64, u64)> {
    let run = |sb: &VerifiedSandbox, sink: &mut i64| -> Result<u64> {
        let t0 = Instant::now();
        let mut x = 27i64;
        for _ in 0..iters {
            x = sb.call_i64(fn_name, x)?;
            if x <= 1 {
                x = 27;
            }
        }
        *sink ^= x;
        Ok(t0.elapsed().as_nanos() as u64)
    };
    let mut sink = 0i64;
    let a1 = run(base, &mut sink)?;
    let b1 = run(cand, &mut sink)?;
    let b2 = run(cand, &mut sink)?;
    let a2 = run(base, &mut sink)?;
    std::hint::black_box(sink);
    Ok((a1 + a2, b1 + b2))
}

/// Run in-process evolutionary DAG superoptimization on an `x86_64` `i64 -> i64` `@metal` module,
/// harvesting `WrongAcc == 0` verified `MetalDpoPair` winners.
pub fn evolve_i64_module<F>(
    seed: &MetalModule,
    fn_name: &str,
    reference_fn: F,
    rounds: usize,
    bench_iters: usize,
) -> Result<EvolveReport>
where
    F: Fn(i64) -> i64,
{
    let t_start = Instant::now();
    let policy = SandboxPolicy::default();
    let base_sb = VerifiedSandbox::compile(seed, &policy)?;
    let corpus: [i64; 18] = [0, 1, -1, 2, -2, 3, -3, 7, 16, 27, 28, 63, 64, 65, 97, 131, 1024, -1024];

    let mut best_mod = seed.clone();
    let mut best_sb = base_sb;
    let mut best_mutations: Vec<String> = Vec::new();
    let mut dpo_pairs: Vec<MetalDpoPair> = Vec::new();
    let mut evals = 0usize;
    let mut valid = 0usize;

    let ops = [
        ("strength_reduce_mul_to_lea", EvolveOp::StrengthReduceMulToLea),
        ("strength_reduce_mul_pow2_to_shift", EvolveOp::StrengthReduceMulPow2ToShift),
        ("fuse_shift_add_to_lea", EvolveOp::FuseShiftAddToLea),
        ("eliminate_leaf_frame", EvolveOp::EliminateLeafFrame),
    ];

    // Establish baseline vs self
    let (init_base_ns, _) = time_sandbox_abba(&best_sb, &best_sb, fn_name, bench_iters.max(100))?;
    let mut best_ns = init_base_ns;

    for _ in 0..rounds.max(1) {
        let mut improved_round = false;
        for (op_label, op) in &ops {
            evals += 1;
            let Ok((cand_mod, hits)) = apply_evolve_op(&best_mod, op) else {
                continue;
            };
            if hits == 0 {
                continue;
            }
            let Ok(cand_sb) = VerifiedSandbox::compile(&cand_mod, &policy) else {
                continue;
            };
            // Verify WrongAcc == 0 before timing!
            let mut wrong = 0usize;
            for &x in &corpus {
                match cand_sb.call_i64(fn_name, x) {
                    Ok(got) if got == reference_fn(x) => {}
                    _ => wrong += 1,
                }
            }
            if wrong != 0 {
                continue;
            }
            valid += 1;
            let (cur_base_ns, cand_ns) =
                time_sandbox_abba(&best_sb, &cand_sb, fn_name, bench_iters.max(100))?;
            let speedup = if cand_ns > 0 {
                (cur_base_ns as f64) / (cand_ns as f64)
            } else {
                1.0
            };
            // Accept if strictly faster OR strictly smaller code size with >= 0.98x speed!
            let smaller = cand_sb.emission.artifact.code.len() < best_sb.emission.artifact.code.len();
            if speedup > 1.01 || (smaller && speedup >= 0.98) {
                dpo_pairs.push(MetalDpoPair {
                    schema: "axon.metal.dpo_pair/1".into(),
                    kernel_name: fn_name.to_string(),
                    target: "x86_64".into(),
                    mutation_applied: (*op_label).to_string(),
                    rejected_dag_sha256: best_mod.dag_sha256(),
                    chosen_dag_sha256: cand_mod.dag_sha256(),
                    rejected_dag: best_mod.clone(),
                    chosen_dag: cand_mod.clone(),
                    baseline_ns: cur_base_ns,
                    winner_ns: cand_ns,
                    speedup_x: (speedup * 1000.0).round() / 1000.0,
                    wrong_acc: 0,
                });
                best_mod = cand_mod;
                best_sb = cand_sb;
                best_ns = cand_ns;
                best_mutations.push((*op_label).to_string());
                improved_round = true;
            }
        }
        if !improved_round {
            break;
        }
    }

    let elapsed_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    let evals_per_sec = if elapsed_ms > 0.0 {
        (evals as f64) / (elapsed_ms / 1000.0)
    } else {
        0.0
    };
    let best_speedup_x = if best_ns > 0 {
        (init_base_ns as f64) / (best_ns as f64)
    } else {
        1.0
    };

    Ok(EvolveReport {
        schema: "axon.metal.evolve/1".into(),
        kernel_name: fn_name.to_string(),
        candidates_evaluated: evals,
        candidates_valid: valid,
        elapsed_ms: (elapsed_ms * 100.0).round() / 100.0,
        evals_per_sec: (evals_per_sec * 10.0).round() / 10.0,
        baseline_ns: init_base_ns,
        best_ns,
        best_speedup_x: (best_speedup_x * 1000.0).round() / 1000.0,
        best_mutations,
        dpo_pairs_harvested: dpo_pairs.len(),
        dpo_pairs,
        best_module: best_mod,
    })
}
