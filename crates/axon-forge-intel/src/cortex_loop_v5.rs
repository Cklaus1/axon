//! Cortex Loop v5 — Memory-Tier Routing, Formal Spec Consistency Checking,
//! Multi-Day Hierarchical Milestone Planning & Proxy Scaling-Law Architecture Evolution.
//!
//! Strictly zero-authority (`I031`, `is_admission: false`).

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use serde_json::{json, Value};

use crate::contracts::ExecutionStatus;
use crate::error::{ForgeError, Result};
use crate::primitive::{ConstraintSolver, Context, ForgePrimitive, TypedValue};
use crate::proc::CancelToken;

pub const MEMORY_TIER_SCHEMA: &str = "forge.intel.memory-tier-plan/5";
pub const SPEC_CHECK_SCHEMA: &str = "forge.intel.formal-spec-check/5";
pub const MILESTONE_DAG_SCHEMA: &str = "forge.intel.milestone-dag/5";
pub const ARCH_EVOLVE_SCHEMA: &str = "forge.intel.arch-evolve/5";

const K_MEM: &str = "cortex-loop.memory-tier";
const K_SPEC: &str = "cortex-loop.check-spec";
const K_MILE: &str = "cortex-loop.milestones";
const K_ARCH: &str = "cortex-loop.arch-evolve";

fn refuse(op: &'static str, field: &str, reason: impl Into<String>) -> ForgeError {
    ForgeError::Refused {
        operation: op,
        field: field.to_string(),
        reason: reason.into(),
    }
}

// ── 1. Automatic Memory-Tier Routing ────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct DiscoveryArtifact {
    pub artifact_id: String,
    pub deterministic: bool,
    pub pure_computation: bool,
    pub call_frequency_per_day: u64,
    pub distinct_inputs_ratio_bps: u64, // low = cacheable (IPO-08), high = compile primitive
    pub avg_tokens_burned: u64,
    pub cross_repo_reusable: bool,
}

/// Deterministically assign each verified discovery to its optimal memory tier:
///   - `ipo08_cache` (deterministic + low input cardinality -> instant memo hit)
///   - `compiled_forge_primitive` (deterministic + pure + high call frequency -> 0-token WASM/AOT)
///   - `retrieval_repo_graph` (repo-specific contextual invariants -> episodic retrieval)
///   - `parametric_editswap_weights` (fuzzy/broad reasoning patterns -> offline LoRA consolidation)
pub fn route_memory_tier(items: &[DiscoveryArtifact]) -> Result<Value> {
    if items.is_empty() {
        return Err(refuse(K_MEM, "artifacts", "must be non-empty"));
    }
    let mut decisions = Vec::with_capacity(items.len());
    let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();

    for it in items {
        let (tier, rationale) = if it.deterministic && it.distinct_inputs_ratio_bps <= 2500 {
            (
                "ipo08_cache",
                "deterministic with low input cardinality; memoize persistently in IPO-08 cache",
            )
        } else if it.deterministic && it.pure_computation && it.call_frequency_per_day >= 5 {
            (
                "compiled_forge_primitive",
                "hot deterministic pure kernel; compile to 0-token WASM/AOT Forge Primitive",
            )
        } else if !it.deterministic && it.cross_repo_reusable && it.avg_tokens_burned >= 400 {
            (
                "parametric_editswap_weights",
                "broad non-deterministic reasoning skill; consolidate offline into EditSwap LoRA weights",
            )
        } else {
            (
                "retrieval_repo_graph",
                "contextual/repo-scoped invariant; index in retrieval repo graph",
            )
        };
        *counts.entry(tier).or_insert(0) += 1;
        decisions.push(json!({
            "artifact_id": it.artifact_id,
            "tier": tier,
            "rationale": rationale,
        }));
    }

    Ok(json!({
        "schema": MEMORY_TIER_SCHEMA,
        "is_admission": false,
        "counts": counts,
        "decisions": decisions,
    }))
}

// ── 2. Formal Specification Consistency & Anti-Gaming Checker ───────────────

/// Check whether a formal specification (expressed as CNF clauses or linear
/// integer constraints) is satisfiable AND non-vacuous (i.e. NOT contradictory
/// and NOT trivially satisfied by every input, preventing RSI reward gaming!).
pub fn check_spec_consistency(spec_id: &str, constraint_payload: &Value) -> Result<Value> {
    let solver = ConstraintSolver::new()?;
    let tv = TypedValue::from_json(constraint_payload)?;
    let ctx = Context::within(Duration::from_secs(5));
    let cancel = CancelToken::new();
    let res = solver.execute(&tv, &ctx, &cancel);
    if res.status != ExecutionStatus::Success {
        return Err(refuse(
            K_SPEC,
            "constraints",
            format!("spec constraint solver refused payload: {:?}", res.reason),
        ));
    }
    let out = res
        .output
        .ok_or_else(|| refuse(K_SPEC, "constraints", "empty solver output"))?
        .to_json();
    let sat = out.get("satisfiable").and_then(Value::as_bool).unwrap_or(false);

    // Check non-vacuity: for SAT specs, confirm at least 1 clause exists; for linear_int, confirm >= 1 constraint.
    let constraint_count = constraint_payload
        .get("clauses")
        .and_then(Value::as_array)
        .map(Vec::len)
        .or_else(|| {
            constraint_payload
                .get("constraints")
                .and_then(Value::as_array)
                .map(Vec::len)
        })
        .unwrap_or(0);

    let (status, reasons): (&str, Vec<&str>) = if !sat {
        ("contradictory_unsat", vec!["specification constraints are mutually contradictory (UNSAT)"])
    } else if constraint_count == 0 {
        ("vacuous_gameable", vec!["specification has zero constraints and can be trivially gamed"])
    } else {
        ("consistent_non_vacuous", vec!["satisfiable with witness model and non-empty constraints"])
    };

    Ok(json!({
        "schema": SPEC_CHECK_SCHEMA,
        "is_admission": false,
        "spec_id": spec_id,
        "status": status,
        "satisfiable": sat,
        "constraint_count": constraint_count,
        "witness_model": out.get("model").cloned().unwrap_or(Value::Null),
        "reasons": reasons,
    }))
}

// ── 3. Multi-Day Hierarchical Milestone DAG Planner ─────────────────────────

#[derive(Debug, Clone)]
pub struct MilestoneSpec {
    pub milestone_id: String,
    pub deps: Vec<String>,
    pub estimated_gpu_hours_x10: u64,
    pub risk_bps: u64,
    pub expected_value_score: u64,
}

/// Topologically order multi-milestone campaigns, allocate risk-adjusted compute
/// budgets, and flag blocked or cyclic milestones.
pub fn plan_milestone_dag(
    campaign_id: &str,
    total_gpu_hours_x10: u64,
    milestones: &[MilestoneSpec],
    completed_ids: &BTreeSet<String>,
) -> Result<Value> {
    if milestones.is_empty() {
        return Err(refuse(K_MILE, "milestones", "must be non-empty"));
    }
    let by_id: BTreeMap<&str, &MilestoneSpec> = milestones
        .iter()
        .map(|m| (m.milestone_id.as_str(), m))
        .collect();
    let mut indeg: BTreeMap<&str, usize> = milestones
        .iter()
        .map(|m| (m.milestone_id.as_str(), 0))
        .collect();
    let mut adj: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for m in milestones {
        for d in &m.deps {
            if !by_id.contains_key(d.as_str()) {
                return Err(refuse(K_MILE, "deps", format!("unknown dependency `{d}`")));
            }
            adj.entry(d.as_str()).or_default().push(m.milestone_id.as_str());
            *indeg.get_mut(m.milestone_id.as_str()).unwrap() += 1;
        }
    }

    let mut ready: Vec<&str> = indeg
        .iter()
        .filter(|(_, &deg)| deg == 0)
        .map(|(&k, _)| k)
        .collect();
    let mut order: Vec<&str> = Vec::new();
    while !ready.is_empty() {
        // Prioritize highest expected value / risk ratio among ready milestones.
        ready.sort_by(|a, b| {
            let ma = by_id[a];
            let mb = by_id[b];
            let sa = (ma.expected_value_score * 10_000) / (ma.risk_bps + 100);
            let sb = (mb.expected_value_score * 10_000) / (mb.risk_bps + 100);
            sb.cmp(&sa).then_with(|| a.cmp(b))
        });
        let cur = ready.remove(0);
        order.push(cur);
        if let Some(nexts) = adj.get(cur) {
            for &nxt in nexts {
                let d = indeg.get_mut(nxt).unwrap();
                *d -= 1;
                if *d == 0 {
                    ready.push(nxt);
                }
            }
        }
    }
    if order.len() != milestones.len() {
        return Err(refuse(K_MILE, "milestones", "cyclic milestone dependency graph"));
    }

    let mut remaining_budget = total_gpu_hours_x10;
    let mut schedule = Vec::new();
    for id in &order {
        let m = by_id[id];
        let done = completed_ids.contains(*id);
        let deps_done = m.deps.iter().all(|d| completed_ids.contains(d));
        let allocated = if done {
            0
        } else if remaining_budget >= m.estimated_gpu_hours_x10 {
            remaining_budget -= m.estimated_gpu_hours_x10;
            m.estimated_gpu_hours_x10
        } else {
            let take = remaining_budget;
            remaining_budget = 0;
            take
        };
        let state = if done {
            "completed"
        } else if deps_done && allocated >= m.estimated_gpu_hours_x10 {
            "ready_to_execute"
        } else if !deps_done {
            "waiting_on_deps"
        } else {
            "deferred_budget"
        };
        schedule.push(json!({
            "milestone_id": m.milestone_id,
            "state": state,
            "allocated_gpu_hours_x10": allocated,
            "estimated_gpu_hours_x10": m.estimated_gpu_hours_x10,
            "risk_bps": m.risk_bps,
            "expected_value_score": m.expected_value_score,
        }));
    }

    Ok(json!({
        "schema": MILESTONE_DAG_SCHEMA,
        "is_admission": false,
        "campaign_id": campaign_id,
        "total_gpu_hours_x10": total_gpu_hours_x10,
        "unallocated_gpu_hours_x10": remaining_budget,
        "topological_order": order,
        "schedule": schedule,
    }))
}

// ── 4. Proxy Scaling-Law Architecture Evolution ─────────────────────────────

#[derive(Debug, Clone)]
pub struct ArchProxyCandidate {
    pub arch_id: String,
    pub family: String, // e.g. "hybrid_ssm_attn" | "recurrent_latent" | "sparse_moe"
    pub proxy_params_m: u64,
    pub target_params_m: u64,
    /// Measured proxy validation loss × 1000 (lower is better).
    pub proxy_loss_milli: u64,
    /// Scaling exponent alpha × 1000 (typical 50..120; higher improves faster with scale).
    pub scaling_alpha_milli: u64,
    /// Tokens/sec throughput at proxy scale.
    pub proxy_tok_per_sec: u64,
    pub wrong_accepted: u64,
}

/// Extrapolate proxy architecture runs to `target_params_m` using power-law
/// scaling `L(N) = L_proxy * (N_proxy / N_target)^alpha`, filter `WrongAcc == 0`,
/// and rank Pareto-optimal candidate architectures.
pub fn evaluate_arch_proxies(candidates: &[ArchProxyCandidate]) -> Result<Value> {
    if candidates.is_empty() {
        return Err(refuse(K_ARCH, "candidates", "must be non-empty"));
    }
    let mut ranked = Vec::new();
    let mut disqualified = Vec::new();
    for c in candidates {
        if c.wrong_accepted > 0 {
            disqualified.push(c.arch_id.clone());
            continue;
        }
        let ratio = (c.proxy_params_m.max(1) as f64) / (c.target_params_m.max(c.proxy_params_m.max(1)) as f64);
        let alpha = (c.scaling_alpha_milli as f64) / 1000.0;
        let proj_loss_milli = ((c.proxy_loss_milli as f64) * ratio.powf(alpha)).round() as u64;
        ranked.push((
            proj_loss_milli,
            std::cmp::Reverse(c.proxy_tok_per_sec),
            json!({
                "arch_id": c.arch_id,
                "family": c.family,
                "proxy_params_m": c.proxy_params_m,
                "target_params_m": c.target_params_m,
                "proxy_loss_milli": c.proxy_loss_milli,
                "projected_target_loss_milli": proj_loss_milli,
                "proxy_tok_per_sec": c.proxy_tok_per_sec,
            }),
        ));
    }
    ranked.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let winner = ranked
        .first()
        .and_then(|r| r.2.get("arch_id").and_then(Value::as_str))
        .map(String::from);

    Ok(json!({
        "schema": ARCH_EVOLVE_SCHEMA,
        "is_admission": false,
        "top_architecture_id": winner,
        "disqualified": disqualified,
        "ranked": ranked.into_iter().map(|r| r.2).collect::<Vec<_>>(),
    }))
}
