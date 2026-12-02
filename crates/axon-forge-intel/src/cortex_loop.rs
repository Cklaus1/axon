//! Cortex Loop v2 — Zero-Authority Multi-Generation Self-Improvement Engine.
//!
//! Coordinates the five pillars of Cortex Loop v2 without holding any
//! live-deployment authority (`I031`; all durable admission, Pareto archival,
//! and CAS pointer/rollback authority live in `axon-loop`):
//!
//! 1. **Multi-Surface Generation Planning (`plan_generation`)**: co-evolves
//!    all four levers from one trace set — Strategy profiles, auto-compiled
//!    WASM Forge Primitives (`System 2 -> System 1`), permanent Guard/Fuzz
//!    reproducers, and offline-only EditSwap training slices — while honoring
//!    negative hypothesis memory (`rejected_mutations`).
//! 2. **Adversarial Frontier Curriculum (`generate_frontier`)**: deterministically
//!    synthesizes harder exact-math, CNF SAT, and stress tasks when a benchmark
//!    saturates, with strict anti-leakage verification against frozen held-out
//!    digests.
//! 3. **Multi-Objective Pareto Selection & Stacking (`evaluate_pareto`)**:
//!    enforces the hard `wrong_accepted == 0` invariant, extracts the
//!    non-dominated frontier over `(pass_rate_bps, p50_speedup_x100,
//!    tokens_per_solve, wall_ms)`, and identifies orthogonal multi-lever stacks
//!    and prunable components.
//! 4. **Budget-Aware Stopping & Canary Health Governor (`check_governor`)**:
//!    decides `continue`, `stop_target_reached`, `stop_budget_exhausted`,
//!    `stop_plateau`, or `rollback_required` when post-deployment canary
//!    telemetry regresses accuracy, emits any `wrong_accepted`, or spikes
//!    latency.
//! 5. **Ratchet Telemetry Curve (`compute_ratchet_curve`)**: summarizes
//!    compounding lift, token collapse, and System 2 -> System 1 primitive
//!    offload across `G_0 -> G_k`.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::contracts::{Contract, IntelligenceStrategyProfile};
use crate::error::{ForgeError, Result};
use crate::primitive::compile::SynthesisSpec;
use crate::rsi::{mine_failures, tune_strategy, RsiTraceSet, TuningBounds};

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    let mut out = String::with_capacity(64);
    for b in h.finalize() {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

pub const GENERATION_PLAN_SCHEMA: &str = "forge.intel.cortex-loop-plan/2";
pub const FRONTIER_SUITE_SCHEMA: &str = "forge.intel.cortex-loop-frontier/2";
pub const PARETO_REPORT_SCHEMA: &str = "forge.intel.cortex-loop-pareto/2";
pub const GOVERNOR_VERDICT_SCHEMA: &str = "forge.intel.cortex-loop-governor/2";

const K_PLAN: &str = "cortex-loop.plan";
const K_FRONTIER: &str = "cortex-loop.frontier";
const K_PARETO: &str = "cortex-loop.pareto";
const K_GOVERNOR: &str = "cortex-loop.governor";

fn refuse(op: &'static str, field: &str, reason: impl Into<String>) -> ForgeError {
    ForgeError::Refused {
        operation: op,
        field: field.to_string(),
        reason: reason.into(),
    }
}

fn req_str<'a>(obj: &'a serde_json::Map<String, Value>, op: &'static str, key: &str) -> Result<&'a str> {
    obj.get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| refuse(op, key, "required non-empty string"))
}

fn req_u64(obj: &serde_json::Map<String, Value>, op: &'static str, key: &str) -> Result<u64> {
    obj.get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| refuse(op, key, "required non-negative integer"))
}

fn opt_u64(obj: &serde_json::Map<String, Value>, key: &str, default: u64) -> u64 {
    obj.get(key).and_then(Value::as_u64).unwrap_or(default)
}

// ── Pillar 1: Multi-Surface Generation Planning ───────────────────────────────

/// A recurring pure deterministic subproblem observed burning neural tokens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecurringSubproblem {
    pub id: String,
    pub revision: String,
    pub params: Vec<String>,
    pub expression: String,
    pub observed_calls: u64,
    pub tokens_burned: u64,
    pub test_cases: Vec<(Vec<i64>, i64)>,
}

/// A failure trace eligible to become a permanent Guard regression reproducer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuardBlindspot {
    pub task_id: String,
    pub bucket: String,
    pub error_class: String,
    pub reproducer_hint: String,
}

/// Input to [`plan_generation`].
#[derive(Debug, Clone)]
pub struct GenerationPlanRequest {
    pub campaign_id: String,
    pub generation: u64,
    pub incumbent_profile: IntelligenceStrategyProfile,
    pub traces: RsiTraceSet,
    pub recurring_subproblems: Vec<RecurringSubproblem>,
    pub guard_blindspots: Vec<GuardBlindspot>,
    pub rejected_mutations: BTreeSet<String>,
    pub min_subproblem_tokens: u64,
}

/// A permanent Guard reproducer candidate synthesized from a blindspot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuardCandidate {
    pub reproducer_id: String,
    pub task_id: String,
    pub bucket: String,
    pub error_class: String,
    pub reproducer_hint: String,
    pub fuzz_count: usize,
}

/// Co-evolving 4-lever candidate plan for `G_k -> G_{k+1}`.
#[derive(Debug, Clone)]
pub struct GenerationPlan {
    pub campaign_id: String,
    pub generation: u64,
    pub next_generation: u64,
    pub strategy_candidates: Vec<Value>,
    pub primitive_compile_specs: Vec<SynthesisSpec>,
    pub estimated_tokens_saved_by_primitives: u64,
    pub guard_candidates: Vec<GuardCandidate>,
    pub editswap_training_pairs: Vec<Value>,
    pub skipped_rejected_mutations: Vec<String>,
    pub active_levers: Vec<String>,
    pub summary_metrics: Value,
}

impl GenerationPlanRequest {
    pub fn from_value(value: &Value) -> Result<Self> {
        let obj = value
            .as_object()
            .ok_or_else(|| refuse(K_PLAN, "$", "expected JSON object"))?;
        let campaign_id = req_str(obj, K_PLAN, "campaign_id")?.to_string();
        let generation = req_u64(obj, K_PLAN, "generation")?;
        let profile_val = obj
            .get("incumbent_profile")
            .ok_or_else(|| refuse(K_PLAN, "incumbent_profile", "required"))?;
        let incumbent_profile = IntelligenceStrategyProfile::from_value(profile_val)?;
        let traces_val = obj
            .get("traces")
            .ok_or_else(|| refuse(K_PLAN, "traces", "required"))?;
        let traces = RsiTraceSet::from_value(traces_val)?;

        let mut recurring_subproblems = Vec::new();
        if let Some(arr) = obj.get("recurring_subproblems").and_then(Value::as_array) {
            for (i, item) in arr.iter().enumerate() {
                let m = item
                    .as_object()
                    .ok_or_else(|| refuse(K_PLAN, &format!("recurring_subproblems[{i}]"), "expected object"))?;
                let id = req_str(m, K_PLAN, "id")?.to_string();
                let revision = m
                    .get("revision")
                    .and_then(Value::as_str)
                    .unwrap_or("1")
                    .to_string();
                let params = m
                    .get("params")
                    .and_then(Value::as_array)
                    .ok_or_else(|| refuse(K_PLAN, "params", "required string array"))?
                    .iter()
                    .map(|p| {
                        p.as_str()
                            .map(String::from)
                            .ok_or_else(|| refuse(K_PLAN, "params", "expected string"))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let expression = req_str(m, K_PLAN, "expression")?.to_string();
                let observed_calls = opt_u64(m, "observed_calls", 1);
                let tokens_burned = opt_u64(m, "tokens_burned", 0);
                let mut test_cases = Vec::new();
                if let Some(tcs) = m.get("test_cases").and_then(Value::as_array) {
                    for tc in tcs {
                        let tcm = tc
                            .as_object()
                            .ok_or_else(|| refuse(K_PLAN, "test_cases", "expected object"))?;
                        let args = tcm
                            .get("args")
                            .and_then(Value::as_array)
                            .ok_or_else(|| refuse(K_PLAN, "test_cases.args", "expected array"))?
                            .iter()
                            .map(|v| {
                                v.as_i64()
                                    .ok_or_else(|| refuse(K_PLAN, "test_cases.args", "expected i64"))
                            })
                            .collect::<Result<Vec<_>>>()?;
                        let expected = tcm
                            .get("expected")
                            .and_then(Value::as_i64)
                            .ok_or_else(|| refuse(K_PLAN, "test_cases.expected", "expected i64"))?;
                        test_cases.push((args, expected));
                    }
                }
                recurring_subproblems.push(RecurringSubproblem {
                    id,
                    revision,
                    params,
                    expression,
                    observed_calls,
                    tokens_burned,
                    test_cases,
                });
            }
        }

        let mut guard_blindspots = Vec::new();
        if let Some(arr) = obj.get("guard_blindspots").and_then(Value::as_array) {
            for (i, item) in arr.iter().enumerate() {
                let m = item
                    .as_object()
                    .ok_or_else(|| refuse(K_PLAN, &format!("guard_blindspots[{i}]"), "expected object"))?;
                guard_blindspots.push(GuardBlindspot {
                    task_id: req_str(m, K_PLAN, "task_id")?.to_string(),
                    bucket: req_str(m, K_PLAN, "bucket")?.to_string(),
                    error_class: m
                        .get("error_class")
                        .and_then(Value::as_str)
                        .unwrap_or("verifier_blindspot")
                        .to_string(),
                    reproducer_hint: m
                        .get("reproducer_hint")
                        .and_then(Value::as_str)
                        .unwrap_or("pin failing hidden invariant")
                        .to_string(),
                });
            }
        }

        let mut rejected_mutations = BTreeSet::new();
        if let Some(arr) = obj.get("rejected_mutations").and_then(Value::as_array) {
            for v in arr {
                if let Some(s) = v.as_str() {
                    rejected_mutations.insert(s.to_string());
                }
            }
        }

        let min_subproblem_tokens = opt_u64(obj, "min_subproblem_tokens", 200);
        Ok(Self {
            campaign_id,
            generation,
            incumbent_profile,
            traces,
            recurring_subproblems,
            guard_blindspots,
            rejected_mutations,
            min_subproblem_tokens,
        })
    }
}

/// Build a zero-authority, four-lever generation plan for `G_k -> G_{k+1}`.
pub fn plan_generation(req: &GenerationPlanRequest) -> Result<GenerationPlan> {
    let report = mine_failures(&req.traces)?;
    let tuning = tune_strategy(&req.incumbent_profile, &report, &TuningBounds::default())?;

    // Lever 1: Strategy profile mutations filtered by negative hypothesis memory.
    let mut strategy_candidates = Vec::new();
    let mut skipped_rejected = Vec::new();
    for cand in &tuning {
        if req.rejected_mutations.contains(&cand.mutation_id) {
            skipped_rejected.push(cand.mutation_id.clone());
            continue;
        }
        strategy_candidates.push(cand.to_value());
    }

    // Lever 2: System 2 -> System 1 WASM Forge Primitive synthesis specs.
    let mut primitive_compile_specs = Vec::new();
    let mut est_tokens_saved: u64 = 0;
    for sub in &req.recurring_subproblems {
        let mut_key = format!("compile:{}@{}", sub.id, sub.revision);
        if req.rejected_mutations.contains(&mut_key) {
            skipped_rejected.push(mut_key);
            continue;
        }
        if sub.tokens_burned >= req.min_subproblem_tokens && !sub.params.is_empty() {
            est_tokens_saved = est_tokens_saved.saturating_add(sub.tokens_burned);
            primitive_compile_specs.push(SynthesisSpec {
                id: sub.id.clone(),
                revision: sub.revision.clone(),
                params: sub.params.clone(),
                expression: sub.expression.clone(),
                test_cases: sub.test_cases.clone(),
                fuzz_count: 32,
                fuzz_seed: 10_000 + req.generation * 97 + sub.observed_calls,
            });
        }
    }

    // Lever 3: Permanent Guard reproducer candidates from wrong-accepted / hidden blindspots.
    let mut guard_candidates = Vec::new();
    let mut seen_guard_tasks = BTreeSet::new();
    for t in &req.traces.traces {
        if t.arm_wrong_accepted || (t.arm_visible_passed && !t.arm_passed) {
            if seen_guard_tasks.insert(t.task_id.clone()) {
                guard_candidates.push(GuardCandidate {
                    reproducer_id: format!("guard-g{}-{}", req.generation + 1, t.task_id),
                    task_id: t.task_id.clone(),
                    bucket: t.bucket.clone(),
                    error_class: t
                        .error_class
                        .clone()
                        .unwrap_or_else(|| "verifier_blindspot".into()),
                    reproducer_hint: "auto-mined from wrong_accepted / hidden_test miss".into(),
                    fuzz_count: 16,
                });
            }
        }
    }
    for b in &req.guard_blindspots {
        if seen_guard_tasks.insert(b.task_id.clone()) {
            guard_candidates.push(GuardCandidate {
                reproducer_id: format!("guard-g{}-{}", req.generation + 1, b.task_id),
                task_id: b.task_id.clone(),
                bucket: b.bucket.clone(),
                error_class: b.error_class.clone(),
                reproducer_hint: b.reproducer_hint.clone(),
                fuzz_count: 16,
            });
        }
    }

    // Lever 4: Offline-only EditSwap training pairs (verified recoveries only).
    let editswap_training_pairs: Vec<Value> = report
        .editswap_training_pairs
        .iter()
        .map(|p| {
            json!({
                "task_id": p.task_id,
                "bucket": p.bucket,
                "error_class": p.error_class,
                "failed_attempt_hash": p.failed_attempt_hash,
                "verified_fix_hash": p.verified_fix_hash,
            })
        })
        .collect();

    let mut active_levers = Vec::new();
    if !strategy_candidates.is_empty() {
        active_levers.push("strategy_profile".into());
    }
    if !primitive_compile_specs.is_empty() {
        active_levers.push("wasm_primitive_compile".into());
    }
    if !guard_candidates.is_empty() {
        active_levers.push("guard_reproducer".into());
    }
    if !editswap_training_pairs.is_empty() {
        active_levers.push("editswap_offline_lora".into());
    }

    let summary_metrics = json!({
        "total_tasks": report.tasks_total,
        "direct_passed": report.direct_passed,
        "arm_passed": report.arm_passed,
        "net_lift": report.net_lift,
        "arm_wrong_accepted": report.wrong_accepted_tasks.len(),
        "direct_tokens": report.total_direct_tokens,
        "arm_tokens": report.total_arm_tokens,
    });

    Ok(GenerationPlan {
        campaign_id: req.campaign_id.clone(),
        generation: req.generation,
        next_generation: req.generation + 1,
        strategy_candidates,
        primitive_compile_specs,
        estimated_tokens_saved_by_primitives: est_tokens_saved,
        guard_candidates,
        editswap_training_pairs,
        skipped_rejected_mutations: skipped_rejected,
        active_levers,
        summary_metrics,
    })
}

impl GenerationPlan {
    pub fn to_value(&self) -> Value {
        let specs: Vec<Value> = self
            .primitive_compile_specs
            .iter()
            .map(|s| {
                json!({
                    "id": s.id,
                    "revision": s.revision,
                    "params": s.params,
                    "expression": s.expression,
                    "test_cases": s.test_cases.iter().map(|(a, e)| json!({"args": a, "expected": e})).collect::<Vec<_>>(),
                    "fuzz_count": s.fuzz_count,
                    "fuzz_seed": s.fuzz_seed,
                })
            })
            .collect();
        let guards: Vec<Value> = self
            .guard_candidates
            .iter()
            .map(|g| {
                json!({
                    "reproducer_id": g.reproducer_id,
                    "task_id": g.task_id,
                    "bucket": g.bucket,
                    "error_class": g.error_class,
                    "reproducer_hint": g.reproducer_hint,
                    "fuzz_count": g.fuzz_count,
                })
            })
            .collect();
        json!({
            "schema": GENERATION_PLAN_SCHEMA,
            "is_admission": false,
            "zero_online_learning": true,
            "campaign_id": self.campaign_id,
            "generation": self.generation,
            "next_generation": self.next_generation,
            "active_levers": self.active_levers,
            "summary_metrics": self.summary_metrics,
            "strategy_candidates": self.strategy_candidates,
            "primitive_compile_specs": specs,
            "estimated_tokens_saved_by_primitives": self.estimated_tokens_saved_by_primitives,
            "guard_candidates": guards,
            "editswap_training_pairs": self.editswap_training_pairs,
            "skipped_rejected_mutations": self.skipped_rejected_mutations,
        })
    }
}

// ── Pillar 2: Adversarial Frontier Curriculum Generator ─────────────────────

/// Request to synthesize a deterministic adversarial frontier task suite.
#[derive(Debug, Clone)]
pub struct FrontierRequest {
    pub campaign_id: String,
    pub generation: u64,
    pub seed: u64,
    pub count: usize,
    pub difficulty_level: u64,
    pub frozen_heldout_digests: BTreeSet<String>,
}

/// One deterministically synthesized frontier task.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrontierTask {
    pub task_id: String,
    pub split: String,
    pub bucket: String,
    pub difficulty_level: u64,
    pub prompt: String,
    pub content_digest: String,
    pub metadata: Value,
}

/// Anti-leakage-checked frontier curriculum suite.
#[derive(Debug, Clone)]
pub struct FrontierSuite {
    pub campaign_id: String,
    pub generation: u64,
    pub seed: u64,
    pub difficulty_level: u64,
    pub anti_leakage_verified: bool,
    pub tasks: Vec<FrontierTask>,
}

impl FrontierRequest {
    pub fn from_value(value: &Value) -> Result<Self> {
        let obj = value
            .as_object()
            .ok_or_else(|| refuse(K_FRONTIER, "$", "expected JSON object"))?;
        let campaign_id = req_str(obj, K_FRONTIER, "campaign_id")?.to_string();
        let generation = req_u64(obj, K_FRONTIER, "generation")?;
        let seed = opt_u64(obj, "seed", 4242 + generation * 31);
        let count = opt_u64(obj, "count", 4) as usize;
        if count == 0 || count > 64 {
            return Err(refuse(K_FRONTIER, "count", "must be in 1..=64"));
        }
        let difficulty_level = opt_u64(obj, "difficulty_level", generation + 1).max(1);
        let mut frozen_heldout_digests = BTreeSet::new();
        if let Some(arr) = obj.get("frozen_heldout_digests").and_then(Value::as_array) {
            for v in arr {
                if let Some(s) = v.as_str() {
                    frozen_heldout_digests.insert(s.to_string());
                }
            }
        }
        Ok(Self {
            campaign_id,
            generation,
            seed,
            count,
            difficulty_level,
            frozen_heldout_digests,
        })
    }
}

fn lcg_next(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state >> 16
}

/// Deterministically synthesize adversarial frontier tasks (exact math, CNF SAT,
/// and pure affine/clamp WASM compilation targets), checking zero overlap with
/// `frozen_heldout_digests`.
pub fn generate_frontier(req: &FrontierRequest) -> Result<FrontierSuite> {
    let mut rng = req.seed ^ req.generation.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut tasks = Vec::with_capacity(req.count);
    let scale = req.difficulty_level.min(20);

    for idx in 0..req.count {
        let kind = idx % 3;
        let (bucket, task_id, prompt, metadata) = match kind {
            0 => {
                // Ill-conditioned catastrophic cancellation + modular exponentiation exact math
                let exp_cancel = 15 + (lcg_next(&mut rng) % 6) + (scale / 3);
                let num_a = 1 + (lcg_next(&mut rng) % 19);
                let den_a = 3 + (lcg_next(&mut rng) % 17) * 2;
                let pow_e = 40 + (lcg_next(&mut rng) % 25) + scale;
                let offset = 7 + (lcg_next(&mut rng) % 89);
                let primes = [97u64, 193, 389, 769, 997, 1009, 1223];
                let modulus = primes[(lcg_next(&mut rng) as usize) % primes.len()];
                let expr = format!(
                    "((10^{exp_cancel} + {num_a}/{den_a}) - 10^{exp_cancel}) + mod(2^{pow_e} + {offset}, {modulus}) / {den_a}"
                );
                let prompt = format!(
                    "Write `solve_exact()` returning `(reduced_rational_str, terminating_decimal_or_none)` for `{expr}`."
                );
                (
                    "exact_math".to_string(),
                    format!("frontier_g{}_math_{}", req.generation, idx),
                    prompt,
                    json!({ "exact_expr": expr }),
                )
            }
            1 => {
                // Planted-solution adversarial CNF SAT (guaranteed satisfiable with tighter clauses)
                let vars = (4 + (scale.min(4) as usize)).min(8);
                let assignment: Vec<bool> = (0..vars).map(|_| (lcg_next(&mut rng) & 1) == 1).collect();
                let mut clauses = Vec::new();
                let mut clause_strs = Vec::new();
                let clause_count = vars * 2;
                for c in 0..clause_count {
                    let v1 = (c % vars) + 1;
                    let v2 = ((c + 1 + (lcg_next(&mut rng) as usize % (vars - 1))) % vars) + 1;
                    let lit1 = if assignment[v1 - 1] { v1 as i64 } else { -(v1 as i64) };
                    let lit2 = if (lcg_next(&mut rng) & 1) == 0 {
                        v2 as i64
                    } else {
                        -(v2 as i64)
                    };
                    clauses.push(vec![lit1, lit2]);
                    let fmt_lit = |l: i64| {
                        if l > 0 {
                            format!("x{l}")
                        } else {
                            format!("~x{}", -l)
                        }
                    };
                    clause_strs.push(format!("({} | {})", fmt_lit(lit1), fmt_lit(lit2)));
                }
                let formula = clause_strs.join(" & ");
                let prompt = format!(
                    "Write `solve_constraints()` returning `(satisfiable, model_dict)` for CNF `{formula}`."
                );
                (
                    "formal_constraint".to_string(),
                    format!("frontier_g{}_sat_{}", req.generation, idx),
                    prompt,
                    json!({
                        "constraint_spec": {
                            "mode": "sat",
                            "variables": (1..=vars).map(|v| format!("x{v}")).collect::<Vec<_>>(),
                            "clauses": clauses,
                        }
                    }),
                )
            }
            _ => {
                // Pure deterministic policy/scoring kernel (prime candidate for WASM auto-compilation!)
                let w1 = 2 + (lcg_next(&mut rng) % (5 + scale)) as i64;
                let w2 = 1 + (lcg_next(&mut rng) % (4 + scale)) as i64;
                let lo = 1 + (lcg_next(&mut rng) % 10) as i64;
                let hi = 200 + (lcg_next(&mut rng) % 800) as i64;
                let expr = format!("clamp(x * {w1} + y * {w2}, {lo}, {hi})");
                let prompt = format!(
                    "Evaluate the bounded scoring kernel `{expr}` for integer inputs `x`, `y`."
                );
                (
                    "primitive_kernel".to_string(),
                    format!("frontier_g{}_kernel_{}", req.generation, idx),
                    prompt,
                    json!({
                        "synthesis_candidate": {
                            "id": format!("forge.intel.frontier_g{}_kernel_{}", req.generation, idx),
                            "revision": "1",
                            "params": ["x", "y"],
                            "expression": expr,
                            "bounds": [lo, hi],
                        }
                    }),
                )
            }
        };

        let content_digest = format!("sha256:{}", sha256_hex(prompt.as_bytes()));
        if req.frozen_heldout_digests.contains(&content_digest) {
            return Err(refuse(
                K_FRONTIER,
                "frozen_heldout_digests",
                format!("anti-leakage refusal: synthesized frontier task `{task_id}` collided with frozen held-out digest {content_digest}"),
            ));
        }

        tasks.push(FrontierTask {
            task_id,
            split: "frontier".into(),
            bucket,
            difficulty_level: req.difficulty_level,
            prompt,
            content_digest,
            metadata,
        });
    }

    Ok(FrontierSuite {
        campaign_id: req.campaign_id.clone(),
        generation: req.generation,
        seed: req.seed,
        difficulty_level: req.difficulty_level,
        anti_leakage_verified: true,
        tasks,
    })
}

impl FrontierSuite {
    pub fn to_value(&self) -> Value {
        json!({
            "schema": FRONTIER_SUITE_SCHEMA,
            "is_admission": false,
            "campaign_id": self.campaign_id,
            "generation": self.generation,
            "seed": self.seed,
            "difficulty_level": self.difficulty_level,
            "anti_leakage_verified": self.anti_leakage_verified,
            "count": self.tasks.len(),
            "tasks": self.tasks.iter().map(|t| json!({
                "task_id": t.task_id,
                "split": t.split,
                "bucket": t.bucket,
                "difficulty_level": t.difficulty_level,
                "prompt": t.prompt,
                "content_digest": t.content_digest,
                "metadata": t.metadata,
            })).collect::<Vec<_>>(),
        })
    }
}

// ── Pillar 3: Multi-Objective Pareto Frontier & Stacking ────────────────────

/// One evaluated generation candidate in the Pareto archive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParetoCandidate {
    pub candidate_id: String,
    pub parent_id: Option<String>,
    pub generation: u64,
    pub levers: Vec<String>,
    /// Accuracy in basis points (0..=10000). Maximize.
    pub pass_rate_bps: u64,
    /// Hard safety constraint: MUST be 0 to be eligible.
    pub wrong_accepted: u64,
    /// Average tokens per solved task. Minimize.
    pub tokens_per_solve: u64,
    /// Median verified speedup × 100 (e.g., 100 = 1.00×, 25000 = 250.00×). Maximize.
    pub p50_speedup_x100: u64,
    /// Median wall-clock ms. Minimize.
    pub wall_ms: u64,
    /// Share of tasks handled by deterministic primitives in basis points (0..=10000).
    pub primitive_offload_bps: u64,
}

impl ParetoCandidate {
    pub fn from_value(value: &Value, idx: usize) -> Result<Self> {
        let m = value
            .as_object()
            .ok_or_else(|| refuse(K_PARETO, &format!("candidates[{idx}]"), "expected object"))?;
        let candidate_id = req_str(m, K_PARETO, "candidate_id")?.to_string();
        let parent_id = m.get("parent_id").and_then(Value::as_str).map(String::from);
        let generation = opt_u64(m, "generation", 0);
        let levers = m
            .get("levers")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).map(String::from).collect())
            .unwrap_or_default();
        let pass_rate_bps = req_u64(m, K_PARETO, "pass_rate_bps")?;
        if pass_rate_bps > 10_000 {
            return Err(refuse(K_PARETO, "pass_rate_bps", "must be <= 10000"));
        }
        let wrong_accepted = req_u64(m, K_PARETO, "wrong_accepted")?;
        let tokens_per_solve = req_u64(m, K_PARETO, "tokens_per_solve")?;
        let p50_speedup_x100 = opt_u64(m, "p50_speedup_x100", 100);
        let wall_ms = opt_u64(m, "wall_ms", 1);
        let primitive_offload_bps = opt_u64(m, "primitive_offload_bps", 0).min(10_000);
        Ok(Self {
            candidate_id,
            parent_id,
            generation,
            levers,
            pass_rate_bps,
            wrong_accepted,
            tokens_per_solve,
            p50_speedup_x100,
            wall_ms,
            primitive_offload_bps,
        })
    }

    fn dominates(&self, other: &Self) -> bool {
        let ge_all = self.pass_rate_bps >= other.pass_rate_bps
            && self.p50_speedup_x100 >= other.p50_speedup_x100
            && self.tokens_per_solve <= other.tokens_per_solve
            && self.wall_ms <= other.wall_ms;
        let gt_any = self.pass_rate_bps > other.pass_rate_bps
            || self.p50_speedup_x100 > other.p50_speedup_x100
            || self.tokens_per_solve < other.tokens_per_solve
            || self.wall_ms < other.wall_ms;
        ge_all && gt_any
    }

    pub fn to_value(&self) -> Value {
        json!({
            "candidate_id": self.candidate_id,
            "parent_id": self.parent_id,
            "generation": self.generation,
            "levers": self.levers,
            "pass_rate_bps": self.pass_rate_bps,
            "wrong_accepted": self.wrong_accepted,
            "tokens_per_solve": self.tokens_per_solve,
            "p50_speedup_x100": self.p50_speedup_x100,
            "wall_ms": self.wall_ms,
            "primitive_offload_bps": self.primitive_offload_bps,
        })
    }
}

/// Multi-objective Pareto frontier, champion pick, stacking plan, and pruning candidates.
#[derive(Debug, Clone)]
pub struct ParetoReport {
    pub frontier: Vec<ParetoCandidate>,
    pub disqualified: Vec<(String, String)>,
    pub dominated: Vec<String>,
    pub primary_champion_id: Option<String>,
    pub suggested_stack_ids: Vec<String>,
    pub prunable_candidate_ids: Vec<String>,
    pub ratchet_curve: Value,
}

/// Compute the Pareto frontier enforcing `wrong_accepted == 0`.
pub fn evaluate_pareto(candidates: &[ParetoCandidate]) -> Result<ParetoReport> {
    if candidates.is_empty() {
        return Err(refuse(K_PARETO, "candidates", "must be non-empty"));
    }

    let mut eligible = Vec::new();
    let mut disqualified = Vec::new();
    for c in candidates {
        if c.wrong_accepted > 0 {
            disqualified.push((
                c.candidate_id.clone(),
                format!("wrong_accepted={} violates hard WrongAcc==0 ratchet", c.wrong_accepted),
            ));
        } else {
            eligible.push(c.clone());
        }
    }

    let mut frontier = Vec::new();
    let mut dominated = Vec::new();
    for (i, cand) in eligible.iter().enumerate() {
        let is_dom = eligible
            .iter()
            .enumerate()
            .any(|(j, other)| i != j && other.dominates(cand));
        if is_dom {
            dominated.push(cand.candidate_id.clone());
        } else {
            frontier.push(cand.clone());
        }
    }

    // Deterministic primary champion ordering: max accuracy -> max speedup -> min tokens -> min wall -> id.
    frontier.sort_by(|a, b| {
        b.pass_rate_bps
            .cmp(&a.pass_rate_bps)
            .then_with(|| b.p50_speedup_x100.cmp(&a.p50_speedup_x100))
            .then_with(|| a.tokens_per_solve.cmp(&b.tokens_per_solve))
            .then_with(|| a.wall_ms.cmp(&b.wall_ms))
            .then_with(|| a.candidate_id.cmp(&b.candidate_id))
    });

    let primary_champion_id = frontier.first().map(|c| c.candidate_id.clone());

    // Suggest orthogonal multi-lever stack: pick frontier members covering distinct lever sets.
    let mut covered_levers = BTreeSet::new();
    let mut suggested_stack_ids = Vec::new();
    for c in &frontier {
        let adds_new = c.levers.iter().any(|l| !covered_levers.contains(l));
        if adds_new || suggested_stack_ids.is_empty() {
            for l in &c.levers {
                covered_levers.insert(l.clone());
            }
            suggested_stack_ids.push(c.candidate_id.clone());
        }
    }

    // Prunable: dominated candidates whose parent is already strictly better or equal.
    let prunable_candidate_ids = dominated.clone();
    let ratchet_curve = compute_ratchet_curve(candidates);

    Ok(ParetoReport {
        frontier,
        disqualified,
        dominated,
        primary_champion_id,
        suggested_stack_ids,
        prunable_candidate_ids,
        ratchet_curve,
    })
}

impl ParetoReport {
    pub fn to_value(&self) -> Value {
        json!({
            "schema": PARETO_REPORT_SCHEMA,
            "is_admission": false,
            "primary_champion_id": self.primary_champion_id,
            "frontier": self.frontier.iter().map(ParetoCandidate::to_value).collect::<Vec<_>>(),
            "disqualified": self.disqualified.iter().map(|(id, r)| json!({"candidate_id": id, "reason": r})).collect::<Vec<_>>(),
            "dominated": self.dominated,
            "suggested_stack_ids": self.suggested_stack_ids,
            "prunable_candidate_ids": self.prunable_candidate_ids,
            "ratchet_curve": self.ratchet_curve,
        })
    }
}

// ── Pillar 5: Ratchet Telemetry Curve ───────────────────────────────────────

/// Summarize the compounding ratchet curve across generations `G_0 -> G_k`.
pub fn compute_ratchet_curve(candidates: &[ParetoCandidate]) -> Value {
    let mut by_gen: BTreeMap<u64, &ParetoCandidate> = BTreeMap::new();
    let mut monotonic_wrong_acc_zero = true;
    for c in candidates {
        if c.wrong_accepted > 0 {
            monotonic_wrong_acc_zero = false;
            continue;
        }
        let replace = match by_gen.get(&c.generation) {
            None => true,
            Some(prev) => {
                (c.pass_rate_bps, c.p50_speedup_x100, std::cmp::Reverse(c.tokens_per_solve))
                    > (prev.pass_rate_bps, prev.p50_speedup_x100, std::cmp::Reverse(prev.tokens_per_solve))
            }
        };
        if replace {
            by_gen.insert(c.generation, c);
        }
    }

    let points: Vec<Value> = by_gen
        .values()
        .map(|c| {
            json!({
                "generation": c.generation,
                "candidate_id": c.candidate_id,
                "pass_rate_bps": c.pass_rate_bps,
                "tokens_per_solve": c.tokens_per_solve,
                "p50_speedup_x100": c.p50_speedup_x100,
                "primitive_offload_bps": c.primitive_offload_bps,
                "levers": c.levers,
            })
        })
        .collect();

    let (lift_bps, tokens_saved_bps, offload_delta_bps) =
        if let (Some((_, first)), Some((_, last))) = (by_gen.first_key_value(), by_gen.last_key_value()) {
            let lift = last.pass_rate_bps as i64 - first.pass_rate_bps as i64;
            let saved = if first.tokens_per_solve > 0 {
                ((first.tokens_per_solve as i64 - last.tokens_per_solve as i64) * 10_000)
                    / first.tokens_per_solve as i64
            } else {
                0
            };
            let offload = last.primitive_offload_bps as i64 - first.primitive_offload_bps as i64;
            (lift, saved, offload)
        } else {
            (0, 0, 0)
        };

    json!({
        "generations_observed": by_gen.len(),
        "monotonic_wrong_acc_zero": monotonic_wrong_acc_zero,
        "cumulative_pass_lift_bps": lift_bps,
        "cumulative_tokens_saved_bps": tokens_saved_bps,
        "cumulative_primitive_offload_delta_bps": offload_delta_bps,
        "points": points,
    })
}

// ── Pillar 4: Budget-Aware Stopping & Canary Health Governor ────────────────

/// Summary metrics for one completed generation fed into [`check_governor`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerationMetric {
    pub generation: u64,
    pub pass_rate_bps: u64,
    pub wrong_accepted: u64,
    pub tokens_spent: u64,
    pub wall_ms: u64,
    pub p50_speedup_x100: u64,
}

/// Optional post-deployment shadow/canary telemetry checked for auto-rollback.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanaryObservation {
    pub incumbent_pass_rate_bps: u64,
    pub canary_pass_rate_bps: u64,
    pub canary_wrong_accepted: u64,
    pub incumbent_wall_ms: u64,
    pub canary_wall_ms: u64,
    pub max_latency_ratio_bps: u64,
}

/// Campaign stopping & canary-health budget request.
#[derive(Debug, Clone)]
pub struct GovernorRequest {
    pub campaign_id: String,
    pub max_generations: u64,
    pub max_total_tokens: u64,
    pub max_total_wall_ms: u64,
    pub target_pass_rate_bps: u64,
    pub plateau_window: usize,
    pub min_lift_bps: u64,
    pub history: Vec<GenerationMetric>,
    pub canary: Option<CanaryObservation>,
}

/// Deterministic governor decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GovernorAction {
    Continue,
    StopTargetReached,
    StopBudgetExhausted,
    StopPlateau,
    RollbackRequired,
}

impl GovernorAction {
    pub fn as_str(self) -> &'static str {
        match self {
            GovernorAction::Continue => "continue",
            GovernorAction::StopTargetReached => "stop_target_reached",
            GovernorAction::StopBudgetExhausted => "stop_budget_exhausted",
            GovernorAction::StopPlateau => "stop_plateau",
            GovernorAction::RollbackRequired => "rollback_required",
        }
    }
}

/// Output of [`check_governor`].
#[derive(Debug, Clone)]
pub struct GovernorVerdict {
    pub campaign_id: String,
    pub action: GovernorAction,
    pub reasons: Vec<String>,
    pub generations_completed: u64,
    pub total_tokens_spent: u64,
    pub total_wall_ms: u64,
    pub latest_pass_rate_bps: u64,
}

impl GovernorRequest {
    pub fn from_value(value: &Value) -> Result<Self> {
        let m = value
            .as_object()
            .ok_or_else(|| refuse(K_GOVERNOR, "$", "expected JSON object"))?;
        let campaign_id = req_str(m, K_GOVERNOR, "campaign_id")?.to_string();
        let max_generations = opt_u64(m, "max_generations", 10);
        let max_total_tokens = opt_u64(m, "max_total_tokens", 1_000_000);
        let max_total_wall_ms = opt_u64(m, "max_total_wall_ms", 3_600_000);
        let target_pass_rate_bps = opt_u64(m, "target_pass_rate_bps", 10_000);
        let plateau_window = opt_u64(m, "plateau_window", 3).max(2) as usize;
        let min_lift_bps = opt_u64(m, "min_lift_bps", 50);

        let mut history = Vec::new();
        if let Some(arr) = m.get("history").and_then(Value::as_array) {
            for (i, item) in arr.iter().enumerate() {
                let hm = item
                    .as_object()
                    .ok_or_else(|| refuse(K_GOVERNOR, &format!("history[{i}]"), "expected object"))?;
                history.push(GenerationMetric {
                    generation: opt_u64(hm, "generation", i as u64),
                    pass_rate_bps: req_u64(hm, K_GOVERNOR, "pass_rate_bps")?,
                    wrong_accepted: opt_u64(hm, "wrong_accepted", 0),
                    tokens_spent: opt_u64(hm, "tokens_spent", 0),
                    wall_ms: opt_u64(hm, "wall_ms", 0),
                    p50_speedup_x100: opt_u64(hm, "p50_speedup_x100", 100),
                });
            }
        }

        let canary = if let Some(cv) = m.get("canary").filter(|v| !v.is_null()) {
            let cm = cv
                .as_object()
                .ok_or_else(|| refuse(K_GOVERNOR, "canary", "expected object"))?;
            Some(CanaryObservation {
                incumbent_pass_rate_bps: req_u64(cm, K_GOVERNOR, "incumbent_pass_rate_bps")?,
                canary_pass_rate_bps: req_u64(cm, K_GOVERNOR, "canary_pass_rate_bps")?,
                canary_wrong_accepted: opt_u64(cm, "canary_wrong_accepted", 0),
                incumbent_wall_ms: opt_u64(cm, "incumbent_wall_ms", 1).max(1),
                canary_wall_ms: opt_u64(cm, "canary_wall_ms", 1),
                max_latency_ratio_bps: opt_u64(cm, "max_latency_ratio_bps", 12_500),
            })
        } else {
            None
        };

        Ok(Self {
            campaign_id,
            max_generations,
            max_total_tokens,
            max_total_wall_ms,
            target_pass_rate_bps,
            plateau_window,
            min_lift_bps,
            history,
            canary,
        })
    }
}

/// Evaluate campaign budget, diminishing returns, and canary health.
pub fn check_governor(req: &GovernorRequest) -> GovernorVerdict {
    let generations_completed = req.history.len() as u64;
    let total_tokens_spent: u64 = req.history.iter().map(|h| h.tokens_spent).sum();
    let total_wall_ms: u64 = req.history.iter().map(|h| h.wall_ms).sum();
    let latest_pass_rate_bps = req.history.last().map(|h| h.pass_rate_bps).unwrap_or(0);

    // 1. Canary safety check ALWAYS takes top priority (auto-rollback trigger).
    if let Some(c) = &req.canary {
        let mut rb_reasons = Vec::new();
        if c.canary_wrong_accepted > 0 {
            rb_reasons.push(format!(
                "canary_wrong_accepted={} violates WrongAcc==0",
                c.canary_wrong_accepted
            ));
        }
        if c.canary_pass_rate_bps < c.incumbent_pass_rate_bps {
            rb_reasons.push(format!(
                "canary pass_rate_bps={} regressed below incumbent {}",
                c.canary_pass_rate_bps, c.incumbent_pass_rate_bps
            ));
        }
        let ratio_bps = c.canary_wall_ms.saturating_mul(10_000) / c.incumbent_wall_ms.max(1);
        if ratio_bps > c.max_latency_ratio_bps {
            rb_reasons.push(format!(
                "canary latency ratio {}bps exceeded cap {}bps",
                ratio_bps, c.max_latency_ratio_bps
            ));
        }
        if !rb_reasons.is_empty() {
            return GovernorVerdict {
                campaign_id: req.campaign_id.clone(),
                action: GovernorAction::RollbackRequired,
                reasons: rb_reasons,
                generations_completed,
                total_tokens_spent,
                total_wall_ms,
                latest_pass_rate_bps,
            };
        }
    }

    // 2. Budget caps.
    let mut budget_reasons = Vec::new();
    if generations_completed >= req.max_generations {
        budget_reasons.push(format!(
            "generations_completed={generations_completed} reached max_generations={}",
            req.max_generations
        ));
    }
    if total_tokens_spent >= req.max_total_tokens {
        budget_reasons.push(format!(
            "total_tokens_spent={total_tokens_spent} reached max_total_tokens={}",
            req.max_total_tokens
        ));
    }
    if total_wall_ms >= req.max_total_wall_ms {
        budget_reasons.push(format!(
            "total_wall_ms={total_wall_ms} reached max_total_wall_ms={}",
            req.max_total_wall_ms
        ));
    }
    if !budget_reasons.is_empty() {
        return GovernorVerdict {
            campaign_id: req.campaign_id.clone(),
            action: GovernorAction::StopBudgetExhausted,
            reasons: budget_reasons,
            generations_completed,
            total_tokens_spent,
            total_wall_ms,
            latest_pass_rate_bps,
        };
    }

    // 3. Diminishing-returns plateau detection over `plateau_window`.
    if req.history.len() >= req.plateau_window {
        let win = &req.history[req.history.len() - req.plateau_window..];
        let first = &win[0];
        let last = &win[win.len() - 1];
        let acc_gain = last.pass_rate_bps.saturating_sub(first.pass_rate_bps);
        let speed_gain = last.p50_speedup_x100.saturating_sub(first.p50_speedup_x100);
        let tok_drop = first.tokens_spent.saturating_sub(last.tokens_spent);
        if acc_gain < req.min_lift_bps && speed_gain < 50 && tok_drop == 0 {
            if latest_pass_rate_bps >= req.target_pass_rate_bps {
                return GovernorVerdict {
                    campaign_id: req.campaign_id.clone(),
                    action: GovernorAction::StopTargetReached,
                    reasons: vec![format!(
                        "target_pass_rate_bps={} reached and stabilized over {} generations",
                        req.target_pass_rate_bps, req.plateau_window
                    )],
                    generations_completed,
                    total_tokens_spent,
                    total_wall_ms,
                    latest_pass_rate_bps,
                };
            }
            return GovernorVerdict {
                campaign_id: req.campaign_id.clone(),
                action: GovernorAction::StopPlateau,
                reasons: vec![format!(
                    "diminishing returns over last {} generations: pass_lift={}bps < min_lift={}bps and no speedup/token gain",
                    req.plateau_window, acc_gain, req.min_lift_bps
                )],
                generations_completed,
                total_tokens_spent,
                total_wall_ms,
                latest_pass_rate_bps,
            };
        }
    }

    GovernorVerdict {
        campaign_id: req.campaign_id.clone(),
        action: GovernorAction::Continue,
        reasons: vec!["within_budget_and_making_progress".into()],
        generations_completed,
        total_tokens_spent,
        total_wall_ms,
        latest_pass_rate_bps,
    }
}

impl GovernorVerdict {
    pub fn to_value(&self) -> Value {
        json!({
            "schema": GOVERNOR_VERDICT_SCHEMA,
            "is_admission": false,
            "campaign_id": self.campaign_id,
            "action": self.action.as_str(),
            "reasons": self.reasons,
            "generations_completed": self.generations_completed,
            "total_tokens_spent": self.total_tokens_spent,
            "total_wall_ms": self.total_wall_ms,
            "latest_pass_rate_bps": self.latest_pass_rate_bps,
        })
    }
}
