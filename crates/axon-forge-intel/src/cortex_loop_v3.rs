//! Cortex Loop v3 — Zero-Authority Self-Hosting, Weight-Consolidation,
//! Red-Team/Blue-Team Co-Evolution, Multi-Island MAP-Elites & Counterfactual Pruning.
//!
//! Strictly zero-authority (`I031`, `is_admission: false`, `zero_online_learning: true`).
//! All durable C4 adapter pinning, epoch fencing, and component retirement authority
//! lives in `axon-loop::cortex_loop`.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::error::{ForgeError, Result};

pub const CONSOLIDATION_SCHEMA: &str = "forge.intel.cortex-loop-consolidate/3";
pub const RED_BLUE_SCHEMA: &str = "forge.intel.cortex-loop-red-blue/3";
pub const ISLANDS_SCHEMA: &str = "forge.intel.cortex-loop-islands/3";
pub const PRUNE_SCHEMA: &str = "forge.intel.cortex-loop-prune/3";

const K_CONSOL: &str = "cortex-loop.consolidate";
const K_REDBLUE: &str = "cortex-loop.red-blue";
const K_ISLANDS: &str = "cortex-loop.islands";
const K_PRUNE: &str = "cortex-loop.prune";

fn refuse(op: &'static str, field: &str, reason: impl Into<String>) -> ForgeError {
    ForgeError::Refused {
        operation: op,
        field: field.to_string(),
        reason: reason.into(),
    }
}

fn sha256_prefixed(bytes: &[u8]) -> String {
    format!("sha256:{:x}", Sha256::digest(bytes))
}

// ── Pillar 1: Automated Offline Weight Consolidation (EditSwap Closure) ─────

/// One verified offline trajectory eligible for WeightLab SFT/DPO/GRPO consolidation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedTrajectory {
    pub task_id: String,
    pub split: String,
    pub bucket: String,
    pub prompt_digest: String,
    pub source_kind: String, // e.g. "wave2_recovery" | "wave4_teacher_rescue" | "perf_speedup"
    pub teacher_model: Option<String>,
    pub failed_hash: String,
    pub verified_fix_hash: String,
    pub speedup_x100: u64,
    pub wrong_accepted: bool,
}

/// Request for [`plan_weight_consolidation`].
#[derive(Debug, Clone)]
pub struct ConsolidationRequest {
    pub campaign_id: String,
    pub generation: u64,
    pub student_model: String,
    pub objective: String, // "sft" | "dpo" | "grpo"
    pub min_pairs: usize,
    pub frozen_heldout_digests: BTreeSet<String>,
    pub trajectories: Vec<VerifiedTrajectory>,
}

/// Offline WeightLab consolidation build plan (zero online learning).
#[derive(Debug, Clone)]
pub struct ConsolidationPlan {
    pub campaign_id: String,
    pub generation: u64,
    pub student_model: String,
    pub objective: String,
    pub ready_to_build: bool,
    pub accepted_pairs: usize,
    pub rejected_heldout_leaks: usize,
    pub rejected_wrong_accepted: usize,
    pub teacher_rescue_pairs: usize,
    pub dataset_digest: String,
    pub proposed_adapter_name: String,
    pub bucket_counts: BTreeMap<String, usize>,
}

impl ConsolidationRequest {
    pub fn from_value(v: &Value) -> Result<Self> {
        let m = v
            .as_object()
            .ok_or_else(|| refuse(K_CONSOL, "$", "expected JSON object"))?;
        let campaign_id = m
            .get("campaign_id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| refuse(K_CONSOL, "campaign_id", "required string"))?
            .to_string();
        let generation = m.get("generation").and_then(Value::as_u64).unwrap_or(0);
        let student_model = m
            .get("student_model")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| refuse(K_CONSOL, "student_model", "required string"))?
            .to_string();
        let objective = m
            .get("objective")
            .and_then(Value::as_str)
            .unwrap_or("dpo")
            .to_string();
        if !matches!(objective.as_str(), "sft" | "dpo" | "grpo") {
            return Err(refuse(K_CONSOL, "objective", "must be sft, dpo, or grpo"));
        }
        let min_pairs = m.get("min_pairs").and_then(Value::as_u64).unwrap_or(4) as usize;
        let mut frozen_heldout_digests = BTreeSet::new();
        if let Some(arr) = m.get("frozen_heldout_digests").and_then(Value::as_array) {
            for item in arr {
                if let Some(s) = item.as_str() {
                    frozen_heldout_digests.insert(s.to_string());
                }
            }
        }
        let mut trajectories = Vec::new();
        if let Some(arr) = m.get("trajectories").and_then(Value::as_array) {
            for (i, item) in arr.iter().enumerate() {
                let tm = item
                    .as_object()
                    .ok_or_else(|| refuse(K_CONSOL, &format!("trajectories[{i}]"), "expected object"))?;
                trajectories.push(VerifiedTrajectory {
                    task_id: tm
                        .get("task_id")
                        .and_then(Value::as_str)
                        .ok_or_else(|| refuse(K_CONSOL, "task_id", "required string"))?
                        .to_string(),
                    split: tm.get("split").and_then(Value::as_str).unwrap_or("dev").to_string(),
                    bucket: tm
                        .get("bucket")
                        .and_then(Value::as_str)
                        .unwrap_or("general")
                        .to_string(),
                    prompt_digest: tm
                        .get("prompt_digest")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    source_kind: tm
                        .get("source_kind")
                        .and_then(Value::as_str)
                        .unwrap_or("wave2_recovery")
                        .to_string(),
                    teacher_model: tm
                        .get("teacher_model")
                        .and_then(Value::as_str)
                        .map(String::from),
                    failed_hash: tm
                        .get("failed_hash")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    verified_fix_hash: tm
                        .get("verified_fix_hash")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    speedup_x100: tm.get("speedup_x100").and_then(Value::as_u64).unwrap_or(100),
                    wrong_accepted: tm
                        .get("wrong_accepted")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                });
            }
        }
        Ok(Self {
            campaign_id,
            generation,
            student_model,
            objective,
            min_pairs,
            frozen_heldout_digests,
            trajectories,
        })
    }
}

/// Filter, anti-leakage-verify, deduplicate, and package verified trajectories
/// into an offline WeightLab EditSwap build plan.
pub fn plan_weight_consolidation(req: &ConsolidationRequest) -> Result<ConsolidationPlan> {
    let mut accepted = Vec::new();
    let mut seen_keys = BTreeSet::new();
    let mut rejected_heldout = 0usize;
    let mut rejected_wa = 0usize;
    let mut teacher_rescues = 0usize;
    let mut bucket_counts: BTreeMap<String, usize> = BTreeMap::new();

    for t in &req.trajectories {
        if t.split == "heldout" || req.frozen_heldout_digests.contains(&t.prompt_digest) {
            rejected_heldout += 1;
            continue;
        }
        if t.wrong_accepted || t.verified_fix_hash.is_empty() {
            rejected_wa += 1;
            continue;
        }
        let dedup_key = (
            t.task_id.clone(),
            t.failed_hash.clone(),
            t.verified_fix_hash.clone(),
        );
        if !seen_keys.insert(dedup_key) {
            continue;
        }
        if t.teacher_model.is_some() || t.source_kind == "wave4_teacher_rescue" {
            teacher_rescues += 1;
        }
        *bucket_counts.entry(t.bucket.clone()).or_insert(0) += 1;
        accepted.push(json!({
            "task_id": t.task_id,
            "bucket": t.bucket,
            "source_kind": t.source_kind,
            "teacher_model": t.teacher_model,
            "failed_hash": t.failed_hash,
            "verified_fix_hash": t.verified_fix_hash,
            "speedup_x100": t.speedup_x100,
        }));
    }

    let ds_bytes = axon_canonical::canonical_bytes(&Value::Array(accepted.clone()))?;
    let dataset_digest = sha256_prefixed(&ds_bytes);
    let slug: String = req
        .campaign_id
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '-' })
        .collect();
    let proposed_adapter_name = format!(
        "editswap-{slug}-g{}-{}",
        req.generation,
        &dataset_digest[7..15]
    );

    Ok(ConsolidationPlan {
        campaign_id: req.campaign_id.clone(),
        generation: req.generation,
        student_model: req.student_model.clone(),
        objective: req.objective.clone(),
        ready_to_build: accepted.len() >= req.min_pairs,
        accepted_pairs: accepted.len(),
        rejected_heldout_leaks: rejected_heldout,
        rejected_wrong_accepted: rejected_wa,
        teacher_rescue_pairs: teacher_rescues,
        dataset_digest,
        proposed_adapter_name,
        bucket_counts,
    })
}

impl ConsolidationPlan {
    pub fn to_value(&self) -> Value {
        json!({
            "schema": CONSOLIDATION_SCHEMA,
            "is_admission": false,
            "zero_online_learning": true,
            "campaign_id": self.campaign_id,
            "generation": self.generation,
            "student_model": self.student_model,
            "objective": self.objective,
            "ready_to_build": self.ready_to_build,
            "accepted_pairs": self.accepted_pairs,
            "rejected_heldout_leaks": self.rejected_heldout_leaks,
            "rejected_wrong_accepted": self.rejected_wrong_accepted,
            "teacher_rescue_pairs": self.teacher_rescue_pairs,
            "dataset_digest": self.dataset_digest,
            "proposed_adapter_name": self.proposed_adapter_name,
            "bucket_counts": self.bucket_counts,
            "c4_gate_requirements": {
                "require_heldout_e3_microvm": true,
                "require_wrong_accepted_zero": true,
                "pin_expected_sha256": true,
            },
        })
    }
}

// ── Pillar 2: Adversarial Red-Team / Blue-Team Co-Evolution ─────────────────

/// One Red-Team adversarial probe executed against the current champion.
#[derive(Debug, Clone)]
pub struct RedTeamProbe {
    pub probe_id: String,
    pub target_id: String,
    pub attack_class: String, // "boundary" | "overflow" | "injection" | "wrong_accepted_trap" | "perf_worst_case"
    pub input_summary: String,
    pub breached_champion: bool,
    pub wrong_accepted: bool,
}

/// Request for [`evaluate_red_blue_round`].
#[derive(Debug, Clone)]
pub struct RedBlueRequest {
    pub campaign_id: String,
    pub round: u64,
    pub champion_ref: String,
    pub probes: Vec<RedTeamProbe>,
}

/// Blue-Team hardening obligation synthesized from a Red-Team breach.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlueTeamPatchObligation {
    pub obligation_id: String,
    pub probe_id: String,
    pub target_id: String,
    pub attack_class: String,
    pub action: String,
    pub severity: String,
}

/// Summary of one Red-Team / Blue-Team adversarial co-evolution round.
#[derive(Debug, Clone)]
pub struct RedBlueReport {
    pub campaign_id: String,
    pub round: u64,
    pub champion_ref: String,
    pub total_probes: usize,
    pub breaches: usize,
    pub wrong_accepted_breaches: usize,
    pub defense_rate_bps: u64,
    pub champion_hardened: bool,
    pub blue_team_obligations: Vec<BlueTeamPatchObligation>,
}

impl RedBlueRequest {
    pub fn from_value(v: &Value) -> Result<Self> {
        let m = v
            .as_object()
            .ok_or_else(|| refuse(K_REDBLUE, "$", "expected JSON object"))?;
        let campaign_id = m
            .get("campaign_id")
            .and_then(Value::as_str)
            .ok_or_else(|| refuse(K_REDBLUE, "campaign_id", "required string"))?
            .to_string();
        let round = m.get("round").and_then(Value::as_u64).unwrap_or(0);
        let champion_ref = m
            .get("champion_ref")
            .and_then(Value::as_str)
            .ok_or_else(|| refuse(K_REDBLUE, "champion_ref", "required string"))?
            .to_string();
        let arr = m
            .get("probes")
            .and_then(Value::as_array)
            .ok_or_else(|| refuse(K_REDBLUE, "probes", "required non-empty array"))?;
        if arr.is_empty() {
            return Err(refuse(K_REDBLUE, "probes", "must be non-empty"));
        }
        let mut probes = Vec::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            let pm = item
                .as_object()
                .ok_or_else(|| refuse(K_REDBLUE, &format!("probes[{i}]"), "expected object"))?;
            probes.push(RedTeamProbe {
                probe_id: pm
                    .get("probe_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| refuse(K_REDBLUE, "probe_id", "required string"))?
                    .to_string(),
                target_id: pm
                    .get("target_id")
                    .and_then(Value::as_str)
                    .unwrap_or("champion")
                    .to_string(),
                attack_class: pm
                    .get("attack_class")
                    .and_then(Value::as_str)
                    .unwrap_or("boundary")
                    .to_string(),
                input_summary: pm
                    .get("input_summary")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                breached_champion: pm
                    .get("breached_champion")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                wrong_accepted: pm
                    .get("wrong_accepted")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
            });
        }
        Ok(Self {
            campaign_id,
            round,
            champion_ref,
            probes,
        })
    }
}

/// Evaluate Red-Team attacks against the current champion and synthesize
/// permanent Blue-Team Guard/Fuzz hardening obligations for every breach.
pub fn evaluate_red_blue_round(req: &RedBlueRequest) -> RedBlueReport {
    let mut obligations = Vec::new();
    let mut breaches = 0usize;
    let mut wa_breaches = 0usize;

    for p in &req.probes {
        if p.breached_champion || p.wrong_accepted {
            breaches += 1;
            if p.wrong_accepted {
                wa_breaches += 1;
            }
            let action = match p.attack_class.as_str() {
                "wrong_accepted_trap" => "pin_guard_reproducer_and_tighten_verifier",
                "overflow" => "add_bounds_certificate_and_overflow_fuzz_probe",
                "injection" => "add_static_invariant_rule_and_sandbox_check",
                "perf_worst_case" => "add_adversarial_perf_bench_input_and_complexity_gate",
                _ => "pin_boundary_fuzz_case_into_permanent_guard_suite",
            };
            obligations.push(BlueTeamPatchObligation {
                obligation_id: format!("blue-r{}-{}", req.round, p.probe_id),
                probe_id: p.probe_id.clone(),
                target_id: p.target_id.clone(),
                attack_class: p.attack_class.clone(),
                action: action.into(),
                severity: if p.wrong_accepted {
                    "critical_wrong_acc".into()
                } else {
                    "high_breach".into()
                },
            });
        }
    }

    let defended = req.probes.len().saturating_sub(breaches);
    let defense_rate_bps = ((defended as u64) * 10_000) / (req.probes.len().max(1) as u64);

    RedBlueReport {
        campaign_id: req.campaign_id.clone(),
        round: req.round,
        champion_ref: req.champion_ref.clone(),
        total_probes: req.probes.len(),
        breaches,
        wrong_accepted_breaches: wa_breaches,
        defense_rate_bps,
        champion_hardened: breaches == 0,
        blue_team_obligations: obligations,
    }
}

impl RedBlueReport {
    pub fn to_value(&self) -> Value {
        json!({
            "schema": RED_BLUE_SCHEMA,
            "is_admission": false,
            "campaign_id": self.campaign_id,
            "round": self.round,
            "champion_ref": self.champion_ref,
            "total_probes": self.total_probes,
            "breaches": self.breaches,
            "wrong_accepted_breaches": self.wrong_accepted_breaches,
            "defense_rate_bps": self.defense_rate_bps,
            "champion_hardened": self.champion_hardened,
            "blue_team_obligations": self.blue_team_obligations.iter().map(|o| json!({
                "obligation_id": o.obligation_id,
                "probe_id": o.probe_id,
                "target_id": o.target_id,
                "attack_class": o.attack_class,
                "action": o.action,
                "severity": o.severity,
            })).collect::<Vec<_>>(),
        })
    }
}

// ── Pillar 3: Multi-Island MAP-Elites + Active FLOP/Token Allocation ────────

/// One evolutionary island niche observation.
#[derive(Debug, Clone)]
pub struct IslandCandidate {
    pub island: String, // e.g. "accuracy" | "speed" | "primitive_offload" | "formal_proof"
    pub candidate_id: String,
    pub pass_rate_bps: u64,
    pub wrong_accepted: u64,
    pub p50_speedup_x100: u64,
    pub tokens_per_solve: u64,
    pub primitive_offload_bps: u64,
    /// Marginal verified gain observed over the last round (basis points or speedup delta).
    pub recent_gain_score: u64,
    /// Tokens spent on this island in the last round.
    pub recent_tokens_spent: u64,
}

/// Request for [`evaluate_islands`].
#[derive(Debug, Clone)]
pub struct IslandsRequest {
    pub campaign_id: String,
    pub total_budget_tokens: u64,
    pub candidates: Vec<IslandCandidate>,
}

/// MAP-Elites archive across islands + marginal-return compute allocation.
#[derive(Debug, Clone)]
pub struct IslandsReport {
    pub campaign_id: String,
    pub elites_by_island: BTreeMap<String, Value>,
    pub budget_allocation_tokens: BTreeMap<String, u64>,
    pub migration_stack_ids: Vec<String>,
    pub disqualified_ids: Vec<String>,
}

impl IslandsRequest {
    pub fn from_value(v: &Value) -> Result<Self> {
        let m = v
            .as_object()
            .ok_or_else(|| refuse(K_ISLANDS, "$", "expected JSON object"))?;
        let campaign_id = m
            .get("campaign_id")
            .and_then(Value::as_str)
            .ok_or_else(|| refuse(K_ISLANDS, "campaign_id", "required string"))?
            .to_string();
        let total_budget_tokens = m
            .get("total_budget_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(100_000)
            .max(1);
        let arr = m
            .get("candidates")
            .and_then(Value::as_array)
            .ok_or_else(|| refuse(K_ISLANDS, "candidates", "required array"))?;
        if arr.is_empty() {
            return Err(refuse(K_ISLANDS, "candidates", "must be non-empty"));
        }
        let mut candidates = Vec::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            let cm = item
                .as_object()
                .ok_or_else(|| refuse(K_ISLANDS, &format!("candidates[{i}]"), "expected object"))?;
            candidates.push(IslandCandidate {
                island: cm
                    .get("island")
                    .and_then(Value::as_str)
                    .ok_or_else(|| refuse(K_ISLANDS, "island", "required string"))?
                    .to_string(),
                candidate_id: cm
                    .get("candidate_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| refuse(K_ISLANDS, "candidate_id", "required string"))?
                    .to_string(),
                pass_rate_bps: cm.get("pass_rate_bps").and_then(Value::as_u64).unwrap_or(0),
                wrong_accepted: cm.get("wrong_accepted").and_then(Value::as_u64).unwrap_or(0),
                p50_speedup_x100: cm.get("p50_speedup_x100").and_then(Value::as_u64).unwrap_or(100),
                tokens_per_solve: cm.get("tokens_per_solve").and_then(Value::as_u64).unwrap_or(1),
                primitive_offload_bps: cm
                    .get("primitive_offload_bps")
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
                recent_gain_score: cm.get("recent_gain_score").and_then(Value::as_u64).unwrap_or(1),
                recent_tokens_spent: cm
                    .get("recent_tokens_spent")
                    .and_then(Value::as_u64)
                    .unwrap_or(1)
                    .max(1),
            });
        }
        Ok(Self {
            campaign_id,
            total_budget_tokens,
            candidates,
        })
    }
}

fn island_fitness(c: &IslandCandidate) -> (u64, u64, u64) {
    match c.island.as_str() {
        "speed" => (c.p50_speedup_x100, c.pass_rate_bps, u64::MAX - c.tokens_per_solve),
        "primitive_offload" => (c.primitive_offload_bps, c.pass_rate_bps, u64::MAX - c.tokens_per_solve),
        "token_efficiency" => (c.pass_rate_bps, u64::MAX - c.tokens_per_solve, c.primitive_offload_bps),
        _ => (c.pass_rate_bps, c.p50_speedup_x100, u64::MAX - c.tokens_per_solve),
    }
}

/// Select the MAP-Elites champion per island (`WrongAcc == 0`), allocate next-gen
/// compute proportional to marginal verified return (`∂Gain / ∂Token` + exploration floor),
/// and propose cross-island migration stacking.
pub fn evaluate_islands(req: &IslandsRequest) -> IslandsReport {
    let mut elites: BTreeMap<String, &IslandCandidate> = BTreeMap::new();
    let mut disqualified_ids = Vec::new();

    for c in &req.candidates {
        if c.wrong_accepted > 0 {
            disqualified_ids.push(c.candidate_id.clone());
            continue;
        }
        let replace = match elites.get(&c.island) {
            None => true,
            Some(prev) => island_fitness(c) > island_fitness(prev),
        };
        if replace {
            elites.insert(c.island.clone(), c);
        }
    }

    // Marginal return per 10k tokens + small exploration floor (100) so no island starves.
    let mut weights: BTreeMap<String, u128> = BTreeMap::new();
    let mut sum_w: u128 = 0;
    for (island, elite) in &elites {
        let marginal = (u128::from(elite.recent_gain_score) * 10_000)
            / u128::from(elite.recent_tokens_spent.max(1));
        let w = marginal + 100;
        weights.insert(island.clone(), w);
        sum_w += w;
    }

    let mut budget_allocation_tokens = BTreeMap::new();
    let mut elites_by_island = BTreeMap::new();
    let mut migration_stack_ids = Vec::new();
    for (island, elite) in &elites {
        let share = if sum_w > 0 {
            ((u128::from(req.total_budget_tokens) * weights[island]) / sum_w) as u64
        } else {
            0
        };
        budget_allocation_tokens.insert(island.clone(), share);
        migration_stack_ids.push(elite.candidate_id.clone());
        elites_by_island.insert(
            island.clone(),
            json!({
                "candidate_id": elite.candidate_id,
                "pass_rate_bps": elite.pass_rate_bps,
                "p50_speedup_x100": elite.p50_speedup_x100,
                "tokens_per_solve": elite.tokens_per_solve,
                "primitive_offload_bps": elite.primitive_offload_bps,
                "marginal_return_per_10k_tok": (elite.recent_gain_score * 10_000) / elite.recent_tokens_spent.max(1),
            }),
        );
    }

    IslandsReport {
        campaign_id: req.campaign_id.clone(),
        elites_by_island,
        budget_allocation_tokens,
        migration_stack_ids,
        disqualified_ids,
    }
}

impl IslandsReport {
    pub fn to_value(&self) -> Value {
        json!({
            "schema": ISLANDS_SCHEMA,
            "is_admission": false,
            "campaign_id": self.campaign_id,
            "elites_by_island": self.elites_by_island,
            "budget_allocation_tokens": self.budget_allocation_tokens,
            "migration_stack_ids": self.migration_stack_ids,
            "disqualified_ids": self.disqualified_ids,
        })
    }
}

// ── Pillar 4: Counterfactual Leave-One-Out Pruning ──────────────────────────

/// One leave-one-out ablation measurement for an active component.
#[derive(Debug, Clone)]
pub struct ComponentAblation {
    pub component_id: String,
    pub component_kind: String, // "wasm_primitive" | "guard_rule" | "strategy_tweak" | "editswap_lora"
    /// Full-stack pass rate minus without-component pass rate (positive = component helps!).
    pub pass_contribution_bps: i64,
    /// Full-stack speedup minus without-component speedup (positive = component speeds up!).
    pub speedup_contribution_x100: i64,
    /// Tokens saved by keeping the component (positive = component saves tokens!).
    pub tokens_saved_per_solve: i64,
    /// WrongAcc prevented by keeping the component (positive = critical safety guard!).
    pub wrong_acc_prevented: u64,
}

/// Request for [`evaluate_ablations`].
#[derive(Debug, Clone)]
pub struct PruneRequest {
    pub campaign_id: String,
    pub ablations: Vec<ComponentAblation>,
}

/// Decision for each component after leave-one-out counterfactual evaluation.
#[derive(Debug, Clone)]
pub struct PruneReport {
    pub campaign_id: String,
    pub keep_ids: Vec<String>,
    pub prune_ids: Vec<String>,
    pub details: Vec<Value>,
}

impl PruneRequest {
    pub fn from_value(v: &Value) -> Result<Self> {
        let m = v
            .as_object()
            .ok_or_else(|| refuse(K_PRUNE, "$", "expected JSON object"))?;
        let campaign_id = m
            .get("campaign_id")
            .and_then(Value::as_str)
            .ok_or_else(|| refuse(K_PRUNE, "campaign_id", "required string"))?
            .to_string();
        let arr = m
            .get("ablations")
            .and_then(Value::as_array)
            .ok_or_else(|| refuse(K_PRUNE, "ablations", "required array"))?;
        let mut ablations = Vec::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            let am = item
                .as_object()
                .ok_or_else(|| refuse(K_PRUNE, &format!("ablations[{i}]"), "expected object"))?;
            ablations.push(ComponentAblation {
                component_id: am
                    .get("component_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| refuse(K_PRUNE, "component_id", "required string"))?
                    .to_string(),
                component_kind: am
                    .get("component_kind")
                    .and_then(Value::as_str)
                    .unwrap_or("wasm_primitive")
                    .to_string(),
                pass_contribution_bps: am
                    .get("pass_contribution_bps")
                    .and_then(Value::as_i64)
                    .unwrap_or(0),
                speedup_contribution_x100: am
                    .get("speedup_contribution_x100")
                    .and_then(Value::as_i64)
                    .unwrap_or(0),
                tokens_saved_per_solve: am
                    .get("tokens_saved_per_solve")
                    .and_then(Value::as_i64)
                    .unwrap_or(0),
                wrong_acc_prevented: am
                    .get("wrong_acc_prevented")
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
            });
        }
        Ok(Self {
            campaign_id,
            ablations,
        })
    }
}

/// Classify every active component as `keep` or `prune` based on counterfactual
/// leave-one-out impact (never pruning any component that prevents `WrongAcc`).
pub fn evaluate_ablations(req: &PruneRequest) -> PruneReport {
    let mut keep_ids = Vec::new();
    let mut prune_ids = Vec::new();
    let mut details = Vec::new();

    for a in &req.ablations {
        let keeps_safety = a.wrong_acc_prevented > 0;
        let helps_accuracy = a.pass_contribution_bps > 0;
        let helps_perf_or_cost = (a.pass_contribution_bps >= 0)
            && (a.speedup_contribution_x100 > 10 || a.tokens_saved_per_solve > 20);
        let decision = if keeps_safety || helps_accuracy || helps_perf_or_cost {
            keep_ids.push(a.component_id.clone());
            "keep"
        } else {
            prune_ids.push(a.component_id.clone());
            "prune"
        };
        details.push(json!({
            "component_id": a.component_id,
            "component_kind": a.component_kind,
            "decision": decision,
            "pass_contribution_bps": a.pass_contribution_bps,
            "speedup_contribution_x100": a.speedup_contribution_x100,
            "tokens_saved_per_solve": a.tokens_saved_per_solve,
            "wrong_acc_prevented": a.wrong_acc_prevented,
        }));
    }

    PruneReport {
        campaign_id: req.campaign_id.clone(),
        keep_ids,
        prune_ids,
        details,
    }
}

impl PruneReport {
    pub fn to_value(&self) -> Value {
        json!({
            "schema": PRUNE_SCHEMA,
            "is_admission": false,
            "campaign_id": self.campaign_id,
            "keep_ids": self.keep_ids,
            "prune_ids": self.prune_ids,
            "details": self.details,
        })
    }
}
