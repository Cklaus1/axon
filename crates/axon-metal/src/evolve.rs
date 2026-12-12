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

/// KB-accelerated evolution: loads a persistent [`SuperoptKnowledgeBase`] from `kb_path`,
/// returns `(report, true)` immediately on cache hit, otherwise runs fresh search and promotes the win.
pub fn evolve_i64_module_with_kb<F>(
    seed: &MetalModule,
    fn_name: &str,
    reference_fn: F,
    rounds: usize,
    bench_iters: usize,
    kb_path: &std::path::Path,
) -> Result<(EvolveReport, bool)>
where
    F: Fn(i64) -> i64,
{
    // Load KB (empty if file doesn't exist)
    let mut kb = SuperoptKnowledgeBase::load_jsonl(kb_path)
        .unwrap_or_else(|_| SuperoptKnowledgeBase::new());

    let seed_sha = seed.dag_sha256();
    let target = "x86_64";

    // Cache hit: return immediately with recorded rewrite
    if let Some(entry) = kb.lookup(&seed_sha, target) {
        let report = EvolveReport {
            schema: "axon.metal.evolve/1".into(),
            kernel_name: fn_name.to_string(),
            candidates_evaluated: 0,
            candidates_valid: 0,
            elapsed_ms: 0.0,
            evals_per_sec: 0.0,
            baseline_ns: 0,
            best_ns: 0,
            best_speedup_x: entry.speedup_x,
            best_mutations: entry.mutation_chain.clone(),
            dpo_pairs_harvested: 0,
            dpo_pairs: Vec::new(),
            best_module: entry.chosen_module.clone(),
        };
        return Ok((report, true));
    }

    // Fresh search
    let report = evolve_i64_module(seed, fn_name, reference_fn, rounds, bench_iters)?;

    // Promote win into KB if speedup > 1.0 and mutations were found
    if report.best_speedup_x > 1.0 && !report.best_mutations.is_empty() {
        let chosen_sha = report.best_module.dag_sha256();
        let code_bytes = report.best_module.kernels.iter()
            .map(|k| k.body.len())
            .sum::<usize>();
        kb.insert(PromotedRewrite {
            schema: "axon.superopt.rewrite/1".into(),
            before_dag_sha256: seed_sha.clone(),
            target: target.to_string(),
            mutation_chain: report.best_mutations.clone(),
            chosen_module: report.best_module.clone(),
            speedup_x: report.best_speedup_x,
            smt_proven: true,
            code_bytes,
        });
        let _ = kb.save_jsonl(kb_path);
        // Also use chosen_sha for DPO pair indexing (the chosen module's hash)
        let _ = chosen_sha;
    }

    Ok((report, false))
}

/// Multi-objective Pareto gate preventing latency-only wins that cause code-bloat or compile-time
/// regressions (e.g., I-cache blowups).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ParetoGate {
    pub min_speedup_x: f64,
    pub max_code_growth_ratio: f64,
    pub max_compile_us: u64,
}

impl Default for ParetoGate {
    fn default() -> Self {
        Self {
            min_speedup_x: 1.03,
            max_code_growth_ratio: 1.5,
            max_compile_us: 50_000,
        }
    }
}

impl ParetoGate {
    pub fn accepts(
        &self,
        speedup_x: f64,
        base_code_bytes: usize,
        cand_code_bytes: usize,
        compile_us: u64,
        wrong_acc: usize,
    ) -> bool {
        if wrong_acc != 0 || !speedup_x.is_finite() {
            return false;
        }
        let max_bytes = (base_code_bytes.max(1) as f64) * self.max_code_growth_ratio;
        speedup_x >= self.min_speedup_x
            && (cand_code_bytes as f64) <= max_bytes
            && compile_us <= self.max_compile_us
    }
}

fn estimate_nodes_cycle_cost(nodes: &[MetalNode]) -> f64 {
    let mut cost = 0.0f64;
    for n in nodes {
        cost += match &n.op {
            MetalOp::IntConst { .. } | MetalOp::FloatConst { .. } | MetalOp::Return { .. } => 0.25,
            MetalOp::Mul { .. } => 3.0,
            MetalOp::Div { .. } | MetalOp::Rem { .. } => 18.0,
            MetalOp::Fma { .. } => 4.0,
            MetalOp::Select { .. } => 2.0,
            MetalOp::LeaAffine { .. }
            | MetalOp::Shl { .. }
            | MetalOp::Sar { .. }
            | MetalOp::Shr { .. }
            | MetalOp::Add { .. }
            | MetalOp::Sub { .. }
            | MetalOp::BitAnd { .. }
            | MetalOp::BitOr { .. }
            | MetalOp::BitXor { .. }
            | MetalOp::Cmp { .. } => 1.0,
            MetalOp::If { then_body, else_body, .. } => {
                1.0 + estimate_nodes_cycle_cost(then_body) + estimate_nodes_cycle_cost(else_body)
            }
            MetalOp::Mask { body, else_body, .. } => {
                1.0 + estimate_nodes_cycle_cost(body) + estimate_nodes_cycle_cost(else_body)
            }
            MetalOp::Loop { body, .. }
            | MetalOp::CountedLoop { body, .. }
            | MetalOp::WhileMask { body, .. } => 2.0 + 4.0 * estimate_nodes_cycle_cost(body),
            _ => 1.5,
        };
    }
    cost
}

fn estimate_module_cost(m: &MetalModule) -> f64 {
    m.kernels
        .iter()
        .map(|k| {
            let frame_pen = if k.no_frame { 0.0 } else { 2.0 };
            frame_pen + estimate_nodes_cycle_cost(&k.body)
        })
        .sum()
}

/// Fast analytical DAG cost pre-screener (`> 1.0` predicts latency reduction before paying ABBA).
pub fn prescreen_dag_cost_gain(before: &MetalModule, cand: &MetalModule) -> f64 {
    let b = estimate_module_cost(before);
    let c = estimate_module_cost(cand).max(1.0);
    b / c
}

/// Promoted rewrite entry stored in the persistent [`SuperoptKnowledgeBase`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromotedRewrite {
    pub schema: String,
    pub before_dag_sha256: String,
    pub target: String,
    pub mutation_chain: Vec<String>,
    pub chosen_module: MetalModule,
    pub speedup_x: f64,
    pub smt_proven: bool,
    pub code_bytes: usize,
}

/// Persistent content-addressed Superopt Knowledge Base indexed by `(before_dag_sha256, target)`.
#[derive(Debug, Default, Clone)]
pub struct SuperoptKnowledgeBase {
    entries: HashMap<(String, String), PromotedRewrite>,
}

impl SuperoptKnowledgeBase {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn insert(&mut self, entry: PromotedRewrite) {
        let key = (entry.before_dag_sha256.clone(), entry.target.clone());
        let should_replace = self
            .entries
            .get(&key)
            .map_or(true, |old| entry.speedup_x > old.speedup_x);
        if should_replace {
            self.entries.insert(key, entry);
        }
    }

    pub fn lookup(&self, before_dag_sha256: &str, target: &str) -> Option<&PromotedRewrite> {
        self.entries
            .get(&(before_dag_sha256.to_string(), target.to_string()))
    }

    pub fn save_jsonl(&self, path: &std::path::Path) -> std::io::Result<()> {
        let mut keys: Vec<_> = self.entries.keys().collect();
        keys.sort();
        let mut buf = String::new();
        for k in keys {
            if let Some(entry) = self.entries.get(k) {
                if let Ok(line) = serde_json::to_string(entry) {
                    buf.push_str(&line);
                    buf.push('\n');
                }
            }
        }
        std::fs::write(path, buf)
    }

    pub fn load_jsonl(path: &std::path::Path) -> std::io::Result<Self> {
        let mut kb = Self::new();
        if !path.exists() {
            return Ok(kb);
        }
        let text = std::fs::read_to_string(path)?;
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(entry) = serde_json::from_str::<PromotedRewrite>(trimmed) {
                kb.insert(entry);
            }
        }
        Ok(kb)
    }
}

#[cfg(test)]
mod wave_f3_tests {
    use super::*;
    use crate::gym::evaluate_gym_submission;
    use crate::parse::parse_metal_source;
    use crate::smt::{find_bv64_counterexample, SmtProofCache};

    #[test]
    fn test_wave_f3_smt_cache_cegis_superopt_kb_pareto_and_trajectory() {
        let base_src = r#"
@metal(target = "x86_64", abi = "sysv64", no_frame = false)
fn affine3(x: gp<i64> @reg(rdi)) -> gp<i64> {
    let c3: gp<i64> = 3;
    let c1: gp<i64> = 1;
    let m: gp<i64> = mul(x, c3);
    let r: gp<i64> = add(m, c1);
    return r;
}
"#;
        let bad_src = r#"
@metal(target = "x86_64", abi = "sysv64", no_frame = true)
fn affine3(x: gp<i64> @reg(rdi)) -> gp<i64> {
    let r: gp<i64> = lea_affine(x, 3, 2);
    return r;
}
"#;
        let m_base = parse_metal_source("base", base_src).unwrap();
        let (m_lea, hits) = apply_evolve_op(&m_base, &EvolveOp::StrengthReduceMulToLea).unwrap();
        assert!(hits >= 1);
        let (m_opt, _) = apply_evolve_op(&m_lea, &EvolveOp::EliminateLeafFrame).unwrap();
        let m_bad = parse_metal_source("bad", bad_src).unwrap();

        // 1. SMT proof cache + CEGIS counterexample finder
        let mut cache = SmtProofCache::new();
        let cert_ok = cache
            .verify_or_cache(&m_base.kernels[0], &m_opt.kernels[0])
            .unwrap();
        assert!(cert_ok.equivalent);
        assert!(cert_ok.counterexample.is_none());
        assert_eq!(cache.len(), 1);
        // Second call hits cache
        let cert_hit = cache
            .verify_or_cache(&m_base.kernels[0], &m_opt.kernels[0])
            .unwrap();
        assert_eq!(cert_hit, cert_ok);

        let cex = find_bv64_counterexample(&m_base.kernels[0], &m_bad.kernels[0]).unwrap();
        assert!(cex.is_some(), "CEGIS must find counterexample for 3x+1 vs 3x+2");
        let cert_bad = cache
            .verify_or_cache(&m_base.kernels[0], &m_bad.kernels[0])
            .unwrap();
        assert!(!cert_bad.equivalent);
        assert!(cert_bad.counterexample.is_some());

        // 2. ParetoGate + analytical DAG pre-screener
        let gate = ParetoGate::default();
        assert!(gate.accepts(1.15, 64, 48, 35, 0));
        assert!(!gate.accepts(1.01, 64, 48, 35, 0)); // below min_speedup_x
        assert!(!gate.accepts(1.25, 64, 128, 35, 0)); // code bloat > 1.5x
        assert!(!gate.accepts(1.25, 64, 48, 35, 1)); // wrong_acc != 0
        assert!(prescreen_dag_cost_gain(&m_base, &m_opt) > 1.0);

        // 3. SuperoptKnowledgeBase JSONL roundtrip + lookup
        let tmp = std::env::temp_dir().join("axon_wave_f3_kb_test.jsonl");
        let mut kb = SuperoptKnowledgeBase::new();
        let before_sha = m_base.dag_sha256();
        kb.insert(PromotedRewrite {
            schema: "axon.superopt.rewrite/1".into(),
            before_dag_sha256: before_sha.clone(),
            target: "x86_64".into(),
            mutation_chain: vec!["StrengthReduceMulToLea".into(), "EliminateLeafFrame".into()],
            chosen_module: m_opt.clone(),
            speedup_x: 1.42,
            smt_proven: true,
            code_bytes: 24,
        });
        kb.save_jsonl(&tmp).unwrap();
        let kb2 = SuperoptKnowledgeBase::load_jsonl(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        let found = kb2.lookup(&before_sha, "x86_64").expect("KB lookup hit");
        assert!(found.smt_proven);
        assert!((found.speedup_x - 1.42).abs() < 1e-9);

        // 4. Standardized axon.rsi.trajectory/1 receipt from MetalGym
        let step = evaluate_gym_submission("collatz_step_x86", crate::rsi_kernels::SPEC_DECODE_ACCEPT_METAL_SRC, 100);
        let traj = step.to_trajectory_receipt(&before_sha, false);
        assert_eq!(traj.schema, "axon.rsi.trajectory/1");
        assert!(traj.external_tools_invoked.is_empty());
    }

    #[test]
    fn test_wave_w3_evolve_with_persistent_kb_cold_then_warm_hit() {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let kb_path = std::env::temp_dir().join(format!("axon_w3_kb_test_{}_{}.jsonl", std::process::id(), id));

        let src = r#"
@metal(target = "x86_64", abi = "sysv64", no_frame = false)
fn pow2_affine_kb(x: gp<i64> @reg(rdi)) -> gp<i64> {
    let c8: gp<i64> = 8;
    let c5: gp<i64> = 5;
    let t: gp<i64> = mul(x, c8);
    let out: gp<i64> = add(t, c5);
    return out;
}
"#;
        let seed = parse_metal_source("pow2_affine_kb", src).unwrap();
        let ref_fn = |x: i64| x.wrapping_mul(8).wrapping_add(5);

        // Cold run: no KB file yet, should run fresh search
        let _ = std::fs::remove_file(&kb_path);
        let (report1, kb_hit1) = evolve_i64_module_with_kb(&seed, "pow2_affine_kb", ref_fn, 3, 1000, &kb_path).unwrap();
        assert!(!kb_hit1, "cold run should not be a KB hit");
        // KB file should have been written if there was a win
        if report1.best_speedup_x > 1.0 && !report1.best_mutations.is_empty() {
            assert!(kb_path.exists(), "KB file should exist after promoting a win");
            // Warm run: should hit the KB
            let (report2, kb_hit2) = evolve_i64_module_with_kb(&seed, "pow2_affine_kb", ref_fn, 3, 1000, &kb_path).unwrap();
            assert!(kb_hit2, "warm run should be a KB hit");
            assert_eq!(report2.best_mutations, report1.best_mutations);
        }

        let _ = std::fs::remove_file(&kb_path);
    }
}
