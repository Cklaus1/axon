//! Cortex Loop v2 Durable Ratchet Ledger, Pareto Archive & Atomic Rollback (`axon-loop`).
//!
//! Owns the durable multi-generation state for Cortex Loop v2:
//! - [`record_generation`]: enforces the hard `wrong_accepted == 0` and monotonic
//!   accuracy ratchet invariants on promoted generations, stores the full
//!   content-addressed Generation Receipt in `cortex-loop-receipts/`, and
//!   journals [`Event::CortexLoopGeneration`] in the hash-chained ledger.
//! - [`archive`]: replays the ledger, verifies every stored receipt digest, and
//!   returns the active generation, epoch fence, non-dominated Pareto Archive,
//!   genealogy tree, permanent negative hypothesis memory (rejected/rolled-back
//!   mutations), and compounding Ratchet Curve (`G_0 -> G_k`).
//! - [`rollback`]: atomically rolls an active campaign back to an earlier
//!   verified generation (checking CAS `expected_epoch`), increments the
//!   campaign epoch fence, and permanently records the rolled-back mutation in
//!   negative hypothesis memory so future generations never retry it.

use std::collections::{BTreeMap, BTreeSet};

use axon_loop_contracts::{OpaqueRef, Ref};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{refused, LoopError, Result};
use crate::ledger::{Event, Tx};
use crate::store::{strict_record, Store};

/// Store directory holding content-addressed Generation Receipt documents.
pub const RECEIPTS: &str = "cortex-loop-receipts";

crate::record_tag!(RecordGenSchema, "axon.loop.cortex-loop-record/2");
crate::record_tag!(RollbackSchema, "axon.loop.cortex-loop-rollback/2");
crate::record_tag!(ConsolidateRecordSchema, "axon.loop.cortex-loop-consolidate/3");
crate::record_tag!(PruneRecordSchema, "axon.loop.cortex-loop-prune/3");
crate::record_tag!(FederatedImportSchema, "axon.loop.cortex-loop-federated-import/5");
crate::record_tag!(ArchiveViewSchema, "axon.loop.cortex-loop-archive/2");

/// Request for `axon-loop cortex-loop record --in FILE`.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecordGenerationRequest {
    pub schema: RecordGenSchema,
    pub campaign_id: String,
    pub generation: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_generation: Option<u64>,
    /// Expected campaign epoch fence (0 for first generation, increments on
    /// every promoted generation or rollback).
    pub expected_epoch: u64,
    pub incumbent_ref: String,
    pub candidate_ref: String,
    pub promoted: bool,
    /// Accuracy in basis points (0..=10000).
    pub pass_rate_bps: u64,
    /// Hard ratchet: promoted generations MUST have `wrong_accepted == 0`.
    pub wrong_accepted: u64,
    pub tokens_per_solve: u64,
    /// Median verified speedup × 100 (100 = 1.00×).
    pub p50_speedup_x100: u64,
    pub wall_ms: u64,
    /// Share of workload offloaded to deterministic Forge Primitives (0..=10000).
    pub primitive_offload_bps: u64,
    #[serde(default)]
    pub lever_kinds: Vec<String>,
    #[serde(default)]
    pub active_primitive_refs: Vec<String>,
    #[serde(default)]
    pub guard_reproducer_refs: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub editswap_sha256: Option<String>,
    #[serde(default)]
    pub rejected_mutation_ids: Vec<String>,
    pub issuer_ref: OpaqueRef,
    /// Full self-auditing receipt payload (scorecards, frontier digest, notes).
    pub receipt: Value,
}

/// Request for `axon-loop cortex-loop rollback --in FILE`.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RollbackRequest {
    pub schema: RollbackSchema,
    pub campaign_id: String,
    pub expected_epoch: u64,
    pub to_generation: u64,
    pub reason: String,
    pub negative_mutation_id: String,
    pub issuer_ref: OpaqueRef,
}

/// Request for `axon-loop cortex-loop consolidate --in FILE` (v3).
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecordConsolidationRequest {
    pub schema: ConsolidateRecordSchema,
    pub campaign_id: String,
    pub generation: u64,
    pub expected_epoch: u64,
    pub student_model: String,
    pub adapter_name: String,
    pub adapter_sha256: String,
    pub pairs_count: u64,
    pub heldout_pass_rate_bps: u64,
    pub heldout_wrong_accepted: u64,
    pub issuer_ref: OpaqueRef,
    pub receipt: Value,
}

/// Request for `axon-loop cortex-loop prune --in FILE` (v3).
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecordPruningRequest {
    pub schema: PruneRecordSchema,
    pub campaign_id: String,
    pub expected_epoch: u64,
    pub pruned_component_ids: Vec<String>,
    pub kept_component_ids: Vec<String>,
    pub reason: String,
    pub issuer_ref: OpaqueRef,
}

/// Request for `axon-loop cortex-loop import-bundle --in FILE` (v5).
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecordFederatedImportRequest {
    pub schema: FederatedImportSchema,
    pub campaign_id: String,
    pub expected_epoch: u64,
    pub origin_node_id: String,
    pub capability: String,
    pub bundle_digest: String,
    pub proof_kind: String,
    pub proof_verified: bool,
    pub wrong_accepted: u64,
    pub perf_speedup_ppm: u64,
    pub issuer_ref: OpaqueRef,
    pub receipt: Value,
}

pub fn parse_record_request(text: &str) -> Result<RecordGenerationRequest> {
    strict_record(text)
}

pub fn parse_rollback_request(text: &str) -> Result<RollbackRequest> {
    strict_record(text)
}

pub fn parse_consolidate_request(text: &str) -> Result<RecordConsolidationRequest> {
    strict_record(text)
}

pub fn parse_prune_request(text: &str) -> Result<RecordPruningRequest> {
    strict_record(text)
}

pub fn parse_federated_import_request(text: &str) -> Result<RecordFederatedImportRequest> {
    strict_record(text)
}

/// One generation record in the durable Cortex Loop v2 archive.
#[derive(Clone, PartialEq, Eq, Debug, Serialize)]
pub struct GenerationEntry {
    pub ledger_seq: u64,
    pub campaign_id: String,
    pub generation: u64,
    pub parent_generation: Option<u64>,
    pub campaign_epoch: u64,
    pub receipt_ref: Ref,
    pub incumbent_ref: String,
    pub candidate_ref: String,
    pub promoted: bool,
    pub rolled_back: bool,
    pub pass_rate_bps: u64,
    pub wrong_accepted: u64,
    pub tokens_per_solve: u64,
    pub p50_speedup_x100: u64,
    pub wall_ms: u64,
    pub primitive_offload_bps: u64,
    pub lever_kinds: Vec<String>,
    pub active_primitive_refs: Vec<String>,
    pub guard_reproducer_refs: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub editswap_sha256: Option<String>,
    pub issuer_ref: OpaqueRef,
}

/// One recorded atomic rollback event.
#[derive(Clone, PartialEq, Eq, Debug, Serialize)]
pub struct RollbackEntry {
    pub ledger_seq: u64,
    pub campaign_id: String,
    pub from_generation: u64,
    pub to_generation: u64,
    pub campaign_epoch: u64,
    pub reason: String,
    pub rolled_back_ref: String,
    pub restored_ref: String,
    pub negative_mutation_id: String,
    pub issuer_ref: OpaqueRef,
}

/// Compounding Ratchet Curve summary over `G_0 -> G_k`.
#[derive(Clone, PartialEq, Eq, Debug, Serialize)]
pub struct RatchetSummary {
    pub generations_recorded: usize,
    pub promoted_count: usize,
    pub rollback_count: usize,
    pub monotonic_wrong_acc_zero: bool,
    pub cumulative_pass_lift_bps: i64,
    pub cumulative_tokens_saved_bps: i64,
    pub cumulative_primitive_offload_delta_bps: i64,
    pub peak_p50_speedup_x100: u64,
}

/// One graduated offline EditSwap weight consolidation record (v3).
#[derive(Clone, PartialEq, Eq, Debug, Serialize)]
pub struct ConsolidationEntry {
    pub ledger_seq: u64,
    pub campaign_id: String,
    pub generation: u64,
    pub campaign_epoch: u64,
    pub student_model: String,
    pub adapter_name: String,
    pub adapter_sha256: String,
    pub pairs_count: u64,
    pub heldout_pass_rate_bps: u64,
    pub heldout_wrong_accepted: u64,
    pub receipt_ref: Ref,
    pub issuer_ref: OpaqueRef,
}

/// One counterfactual leave-one-out pruning record (v3).
#[derive(Clone, PartialEq, Eq, Debug, Serialize)]
pub struct PruningEntry {
    pub ledger_seq: u64,
    pub campaign_id: String,
    pub campaign_epoch: u64,
    pub pruned_component_ids: Vec<String>,
    pub kept_component_ids: Vec<String>,
    pub reason: String,
    pub issuer_ref: OpaqueRef,
}

/// One zero-trust federated multi-node skill bundle import record (v5).
#[derive(Clone, PartialEq, Eq, Debug, Serialize)]
pub struct FederatedImportEntry {
    pub ledger_seq: u64,
    pub campaign_id: String,
    pub campaign_epoch: u64,
    pub origin_node_id: String,
    pub capability: String,
    pub bundle_digest: String,
    pub proof_kind: String,
    pub perf_speedup_ppm: u64,
    pub receipt_ref: Ref,
    pub issuer_ref: OpaqueRef,
}

/// Full durable archive view returned by `axon-loop cortex-loop archive`.
#[derive(Clone, PartialEq, Eq, Debug, Serialize)]
pub struct CortexLoopArchiveView {
    pub schema: ArchiveViewSchema,
    pub campaign_id: String,
    pub campaign_epoch: u64,
    pub active_generation: Option<u64>,
    pub active_candidate_ref: Option<String>,
    pub pareto_frontier: Vec<GenerationEntry>,
    pub generations: Vec<GenerationEntry>,
    pub rollbacks: Vec<RollbackEntry>,
    pub consolidations: Vec<ConsolidationEntry>,
    pub prunings: Vec<PruningEntry>,
    pub federated_imports: Vec<FederatedImportEntry>,
    pub retired_components: Vec<String>,
    pub negative_hypothesis_memory: Vec<String>,
    pub ratchet_summary: RatchetSummary,
}

struct CampaignState {
    epoch: u64,
    active_gen: Option<u64>,
    active_ref: Option<String>,
    best_promoted_pass_bps: u64,
    gens: BTreeMap<u64, GenerationEntry>,
    rollbacks: Vec<RollbackEntry>,
    consolidations: Vec<ConsolidationEntry>,
    prunings: Vec<PruningEntry>,
    federated_imports: Vec<FederatedImportEntry>,
    retired_components: BTreeSet<String>,
    negative_memory: BTreeSet<String>,
}

fn replay_campaign(store: &Store, tx: &Tx<'_>, campaign_id: &str) -> Result<CampaignState> {
    let mut state = CampaignState {
        epoch: 0,
        active_gen: None,
        active_ref: None,
        best_promoted_pass_bps: 0,
        gens: BTreeMap::new(),
        rollbacks: Vec::new(),
        consolidations: Vec::new(),
        prunings: Vec::new(),
        federated_imports: Vec::new(),
        retired_components: BTreeSet::new(),
        negative_memory: BTreeSet::new(),
    };

    for e in tx.entries() {
        match &e.event {
            Event::CortexLoopGeneration {
                campaign_id: cid,
                generation,
                parent_generation,
                campaign_epoch,
                receipt_ref,
                incumbent_ref,
                candidate_ref,
                promoted,
                pass_rate_bps,
                wrong_accepted,
                tokens_per_solve,
                p50_speedup_x100,
                wall_ms,
                primitive_offload_bps,
                lever_kinds,
                active_primitive_refs,
                guard_reproducer_refs,
                editswap_sha256,
                rejected_mutation_ids,
                issuer_ref,
            } if cid == campaign_id => {
                // Verify receipt bytes match ledger `cl22:` digest on every replay.
                let _: Value = store.get_record(RECEIPTS, receipt_ref)?;
                for m in rejected_mutation_ids {
                    state.negative_memory.insert(m.clone());
                }
                let entry = GenerationEntry {
                    ledger_seq: e.seq,
                    campaign_id: cid.clone(),
                    generation: *generation,
                    parent_generation: *parent_generation,
                    campaign_epoch: *campaign_epoch,
                    receipt_ref: receipt_ref.clone(),
                    incumbent_ref: incumbent_ref.clone(),
                    candidate_ref: candidate_ref.clone(),
                    promoted: *promoted,
                    rolled_back: false,
                    pass_rate_bps: *pass_rate_bps,
                    wrong_accepted: *wrong_accepted,
                    tokens_per_solve: *tokens_per_solve,
                    p50_speedup_x100: *p50_speedup_x100,
                    wall_ms: *wall_ms,
                    primitive_offload_bps: *primitive_offload_bps,
                    lever_kinds: lever_kinds.clone(),
                    active_primitive_refs: active_primitive_refs.clone(),
                    guard_reproducer_refs: guard_reproducer_refs.clone(),
                    editswap_sha256: editswap_sha256.clone(),
                    issuer_ref: issuer_ref.clone(),
                };
                if *promoted {
                    state.epoch = *campaign_epoch;
                    state.active_gen = Some(*generation);
                    state.active_ref = Some(candidate_ref.clone());
                    if *pass_rate_bps > state.best_promoted_pass_bps {
                        state.best_promoted_pass_bps = *pass_rate_bps;
                    }
                }
                state.gens.insert(*generation, entry);
            }
            Event::CortexLoopRollback {
                campaign_id: cid,
                from_generation,
                to_generation,
                campaign_epoch,
                reason,
                rolled_back_ref,
                restored_ref,
                negative_mutation_id,
                issuer_ref,
            } if cid == campaign_id => {
                if let Some(g) = state.gens.get_mut(from_generation) {
                    g.rolled_back = true;
                }
                state.epoch = *campaign_epoch;
                state.active_gen = Some(*to_generation);
                state.active_ref = Some(restored_ref.clone());
                state.negative_memory.insert(negative_mutation_id.clone());
                // Recompute best active promoted pass rate excluding rolled-back generations.
                state.best_promoted_pass_bps = state
                    .gens
                    .values()
                    .filter(|g| g.promoted && !g.rolled_back)
                    .map(|g| g.pass_rate_bps)
                    .max()
                    .unwrap_or(0);
                state.rollbacks.push(RollbackEntry {
                    ledger_seq: e.seq,
                    campaign_id: cid.clone(),
                    from_generation: *from_generation,
                    to_generation: *to_generation,
                    campaign_epoch: *campaign_epoch,
                    reason: reason.clone(),
                    rolled_back_ref: rolled_back_ref.clone(),
                    restored_ref: restored_ref.clone(),
                    negative_mutation_id: negative_mutation_id.clone(),
                    issuer_ref: issuer_ref.clone(),
                });
            }
            Event::CortexLoopWeightConsolidation {
                campaign_id: cid,
                generation,
                campaign_epoch,
                student_model,
                adapter_name,
                adapter_sha256,
                pairs_count,
                heldout_pass_rate_bps,
                heldout_wrong_accepted,
                receipt_ref,
                issuer_ref,
            } if cid == campaign_id => {
                let _: Value = store.get_record(RECEIPTS, receipt_ref)?;
                state.epoch = *campaign_epoch;
                state.consolidations.push(ConsolidationEntry {
                    ledger_seq: e.seq,
                    campaign_id: cid.clone(),
                    generation: *generation,
                    campaign_epoch: *campaign_epoch,
                    student_model: student_model.clone(),
                    adapter_name: adapter_name.clone(),
                    adapter_sha256: adapter_sha256.clone(),
                    pairs_count: *pairs_count,
                    heldout_pass_rate_bps: *heldout_pass_rate_bps,
                    heldout_wrong_accepted: *heldout_wrong_accepted,
                    receipt_ref: receipt_ref.clone(),
                    issuer_ref: issuer_ref.clone(),
                });
            }
            Event::CortexLoopPruning {
                campaign_id: cid,
                campaign_epoch,
                pruned_component_ids,
                kept_component_ids,
                reason,
                issuer_ref,
            } if cid == campaign_id => {
                state.epoch = *campaign_epoch;
                for p in pruned_component_ids {
                    state.retired_components.insert(p.clone());
                }
                state.prunings.push(PruningEntry {
                    ledger_seq: e.seq,
                    campaign_id: cid.clone(),
                    campaign_epoch: *campaign_epoch,
                    pruned_component_ids: pruned_component_ids.clone(),
                    kept_component_ids: kept_component_ids.clone(),
                    reason: reason.clone(),
                    issuer_ref: issuer_ref.clone(),
                });
            }
            Event::CortexLoopFederatedImport {
                campaign_id: cid,
                campaign_epoch,
                origin_node_id,
                capability,
                bundle_digest,
                proof_kind,
                perf_speedup_ppm,
                receipt_ref,
                issuer_ref,
            } if cid == campaign_id => {
                let _: Value = store.get_record(RECEIPTS, receipt_ref)?;
                state.epoch = *campaign_epoch;
                state.federated_imports.push(FederatedImportEntry {
                    ledger_seq: e.seq,
                    campaign_id: cid.clone(),
                    campaign_epoch: *campaign_epoch,
                    origin_node_id: origin_node_id.clone(),
                    capability: capability.clone(),
                    bundle_digest: bundle_digest.clone(),
                    proof_kind: proof_kind.clone(),
                    perf_speedup_ppm: *perf_speedup_ppm,
                    receipt_ref: receipt_ref.clone(),
                    issuer_ref: issuer_ref.clone(),
                });
            }
            _ => {}
        }
    }

    Ok(state)
}

/// Record one Cortex Loop v2 generation into the durable hash-chained ledger.
///
/// Enforces:
/// - CAS `expected_epoch` fencing against stale writers;
/// - Unique sequential generation IDs;
/// - Hard `wrong_accepted == 0` invariant for promoted generations;
/// - Monotonic accuracy ratchet (`pass_rate_bps >= best_promoted_pass_rate_bps`)
///   for promoted generations.
pub fn record_generation(
    store: &Store,
    req: &RecordGenerationRequest,
) -> Result<GenerationEntry> {
    if req.campaign_id.is_empty() {
        return Err(refused("campaign_id must be non-empty"));
    }
    if req.pass_rate_bps > 10_000 || req.primitive_offload_bps > 10_000 {
        return Err(refused("basis-point fields must be <= 10000"));
    }
    if req.promoted && req.wrong_accepted > 0 {
        return Err(refused(format!(
            "cannot promote generation {}: wrong_accepted={} violates hard WrongAcc==0 ratchet",
            req.generation, req.wrong_accepted
        )));
    }

    let mut tx = Tx::begin(store)?;
    let state = replay_campaign(store, &tx, &req.campaign_id)?;

    if req.expected_epoch != state.epoch {
        return Err(LoopError::Conflict(format!(
            "campaign `{}` epoch conflict: expected {}, store is at {}",
            req.campaign_id, req.expected_epoch, state.epoch
        )));
    }
    if state.gens.contains_key(&req.generation) {
        return Err(refused(format!(
            "campaign `{}` already recorded generation {}",
            req.campaign_id, req.generation
        )));
    }
    if let Some(parent) = req.parent_generation {
        if !state.gens.contains_key(&parent) {
            return Err(refused(format!(
                "parent_generation {parent} not found in campaign `{}`",
                req.campaign_id
            )));
        }
    }
    if req.promoted && req.pass_rate_bps < state.best_promoted_pass_bps {
        return Err(refused(format!(
            "monotonic accuracy ratchet refused promotion of gen {}: pass_rate_bps={} < incumbent best {}",
            req.generation, req.pass_rate_bps, state.best_promoted_pass_bps
        )));
    }

    let next_epoch = if req.promoted {
        state.epoch + 1
    } else {
        state.epoch
    };

    let receipt_ref = store.put_cas(RECEIPTS, &req.receipt)?;
    let seq = tx.append(Event::CortexLoopGeneration {
        campaign_id: req.campaign_id.clone(),
        generation: req.generation,
        parent_generation: req.parent_generation,
        campaign_epoch: next_epoch,
        receipt_ref: receipt_ref.clone(),
        incumbent_ref: req.incumbent_ref.clone(),
        candidate_ref: req.candidate_ref.clone(),
        promoted: req.promoted,
        pass_rate_bps: req.pass_rate_bps,
        wrong_accepted: req.wrong_accepted,
        tokens_per_solve: req.tokens_per_solve,
        p50_speedup_x100: req.p50_speedup_x100,
        wall_ms: req.wall_ms,
        primitive_offload_bps: req.primitive_offload_bps,
        lever_kinds: req.lever_kinds.clone(),
        active_primitive_refs: req.active_primitive_refs.clone(),
        guard_reproducer_refs: req.guard_reproducer_refs.clone(),
        editswap_sha256: req.editswap_sha256.clone(),
        rejected_mutation_ids: req.rejected_mutation_ids.clone(),
        issuer_ref: req.issuer_ref.clone(),
    })?;

    Ok(GenerationEntry {
        ledger_seq: seq,
        campaign_id: req.campaign_id.clone(),
        generation: req.generation,
        parent_generation: req.parent_generation,
        campaign_epoch: next_epoch,
        receipt_ref,
        incumbent_ref: req.incumbent_ref.clone(),
        candidate_ref: req.candidate_ref.clone(),
        promoted: req.promoted,
        rolled_back: false,
        pass_rate_bps: req.pass_rate_bps,
        wrong_accepted: req.wrong_accepted,
        tokens_per_solve: req.tokens_per_solve,
        p50_speedup_x100: req.p50_speedup_x100,
        wall_ms: req.wall_ms,
        primitive_offload_bps: req.primitive_offload_bps,
        lever_kinds: req.lever_kinds.clone(),
        active_primitive_refs: req.active_primitive_refs.clone(),
        guard_reproducer_refs: req.guard_reproducer_refs.clone(),
        editswap_sha256: req.editswap_sha256.clone(),
        issuer_ref: req.issuer_ref.clone(),
    })
}

/// Atomically roll back a campaign's active generation to an earlier verified
/// generation, incrementing the epoch fence and recording a negative hypothesis.
pub fn rollback(store: &Store, req: &RollbackRequest) -> Result<RollbackEntry> {
    if req.reason.is_empty() || req.negative_mutation_id.is_empty() {
        return Err(refused("reason and negative_mutation_id must be non-empty"));
    }
    let mut tx = Tx::begin(store)?;
    let state = replay_campaign(store, &tx, &req.campaign_id)?;

    if req.expected_epoch != state.epoch {
        return Err(LoopError::Conflict(format!(
            "rollback epoch conflict on `{}`: expected {}, store is at {}",
            req.campaign_id, req.expected_epoch, state.epoch
        )));
    }
    let from_gen = state
        .active_gen
        .ok_or_else(|| refused("cannot rollback: no active promoted generation"))?;
    if req.to_generation >= from_gen {
        return Err(refused(format!(
            "to_generation {} must be strictly earlier than active generation {}",
            req.to_generation, from_gen
        )));
    }
    let target = state.gens.get(&req.to_generation).ok_or_else(|| {
        refused(format!(
            "target generation {} not found in campaign `{}`",
            req.to_generation, req.campaign_id
        ))
    })?;
    if !target.promoted || target.wrong_accepted > 0 || target.rolled_back {
        return Err(refused(format!(
            "target generation {} is not an eligible verified generation",
            req.to_generation
        )));
    }
    let rolled_back_ref = state
        .active_ref
        .clone()
        .unwrap_or_else(|| "none".to_string());
    let restored_ref = target.candidate_ref.clone();
    let next_epoch = state.epoch + 1;

    let seq = tx.append(Event::CortexLoopRollback {
        campaign_id: req.campaign_id.clone(),
        from_generation: from_gen,
        to_generation: req.to_generation,
        campaign_epoch: next_epoch,
        reason: req.reason.clone(),
        rolled_back_ref: rolled_back_ref.clone(),
        restored_ref: restored_ref.clone(),
        negative_mutation_id: req.negative_mutation_id.clone(),
        issuer_ref: req.issuer_ref.clone(),
    })?;

    Ok(RollbackEntry {
        ledger_seq: seq,
        campaign_id: req.campaign_id.clone(),
        from_generation: from_gen,
        to_generation: req.to_generation,
        campaign_epoch: next_epoch,
        reason: req.reason.clone(),
        rolled_back_ref,
        restored_ref,
        negative_mutation_id: req.negative_mutation_id.clone(),
        issuer_ref: req.issuer_ref.clone(),
    })
}

/// Record a C4-pinned offline EditSwap weight consolidation graduation (v3).
/// Enforces CAS `expected_epoch`, valid `sha256:` adapter pin, and `heldout_wrong_accepted == 0`.
pub fn record_consolidation(
    store: &Store,
    req: &RecordConsolidationRequest,
) -> Result<ConsolidationEntry> {
    if req.heldout_wrong_accepted > 0 {
        return Err(refused(format!(
            "cannot graduate adapter `{}`: heldout_wrong_accepted={} violates WrongAcc==0",
            req.adapter_name, req.heldout_wrong_accepted
        )));
    }
    let sha_ok = req
        .adapter_sha256
        .strip_prefix("sha256:")
        .is_some_and(|h| h.len() == 64 && h.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));
    if !sha_ok {
        return Err(refused("adapter_sha256 must be a valid sha256:<64 hex> digest"));
    }
    if req.pairs_count == 0 || req.heldout_pass_rate_bps > 10_000 {
        return Err(refused("invalid consolidation metrics"));
    }
    let mut tx = Tx::begin(store)?;
    let state = replay_campaign(store, &tx, &req.campaign_id)?;
    if req.expected_epoch != state.epoch {
        return Err(LoopError::Conflict(format!(
            "consolidation epoch conflict on `{}`: expected {}, store is at {}",
            req.campaign_id, req.expected_epoch, state.epoch
        )));
    }
    let next_epoch = state.epoch + 1;
    let receipt_ref = store.put_cas(RECEIPTS, &req.receipt)?;
    let seq = tx.append(Event::CortexLoopWeightConsolidation {
        campaign_id: req.campaign_id.clone(),
        generation: req.generation,
        campaign_epoch: next_epoch,
        student_model: req.student_model.clone(),
        adapter_name: req.adapter_name.clone(),
        adapter_sha256: req.adapter_sha256.clone(),
        pairs_count: req.pairs_count,
        heldout_pass_rate_bps: req.heldout_pass_rate_bps,
        heldout_wrong_accepted: req.heldout_wrong_accepted,
        receipt_ref: receipt_ref.clone(),
        issuer_ref: req.issuer_ref.clone(),
    })?;
    Ok(ConsolidationEntry {
        ledger_seq: seq,
        campaign_id: req.campaign_id.clone(),
        generation: req.generation,
        campaign_epoch: next_epoch,
        student_model: req.student_model.clone(),
        adapter_name: req.adapter_name.clone(),
        adapter_sha256: req.adapter_sha256.clone(),
        pairs_count: req.pairs_count,
        heldout_pass_rate_bps: req.heldout_pass_rate_bps,
        heldout_wrong_accepted: req.heldout_wrong_accepted,
        receipt_ref,
        issuer_ref: req.issuer_ref.clone(),
    })
}

/// Record a counterfactual leave-one-out pruning decision retiring dead-weight
/// components under CAS epoch fencing (v3).
pub fn record_pruning(store: &Store, req: &RecordPruningRequest) -> Result<PruningEntry> {
    if req.reason.is_empty() {
        return Err(refused("pruning reason must be non-empty"));
    }
    let mut tx = Tx::begin(store)?;
    let state = replay_campaign(store, &tx, &req.campaign_id)?;
    if req.expected_epoch != state.epoch {
        return Err(LoopError::Conflict(format!(
            "pruning epoch conflict on `{}`: expected {}, store is at {}",
            req.campaign_id, req.expected_epoch, state.epoch
        )));
    }
    let next_epoch = state.epoch + 1;
    let seq = tx.append(Event::CortexLoopPruning {
        campaign_id: req.campaign_id.clone(),
        campaign_epoch: next_epoch,
        pruned_component_ids: req.pruned_component_ids.clone(),
        kept_component_ids: req.kept_component_ids.clone(),
        reason: req.reason.clone(),
        issuer_ref: req.issuer_ref.clone(),
    })?;
    Ok(PruningEntry {
        ledger_seq: seq,
        campaign_id: req.campaign_id.clone(),
        campaign_epoch: next_epoch,
        pruned_component_ids: req.pruned_component_ids.clone(),
        kept_component_ids: req.kept_component_ids.clone(),
        reason: req.reason.clone(),
        issuer_ref: req.issuer_ref.clone(),
    })
}

/// Record a zero-trust federated multi-node skill bundle import (v5).
/// Enforces CAS `expected_epoch`, valid `sha256:` `bundle_digest`,
/// `proof_verified == true`, and `wrong_accepted == 0`.
pub fn record_federated_import(
    store: &Store,
    req: &RecordFederatedImportRequest,
) -> Result<FederatedImportEntry> {
    if req.campaign_id.is_empty() || req.origin_node_id.is_empty() || req.capability.is_empty() {
        return Err(refused("campaign_id, origin_node_id, and capability must be non-empty"));
    }
    if !req.proof_verified {
        return Err(refused(format!(
            "cannot import federated bundle `{}`: proof_verified is false",
            req.capability
        )));
    }
    if req.wrong_accepted > 0 {
        return Err(refused(format!(
            "cannot import federated bundle `{}`: wrong_accepted={} violates WrongAcc==0",
            req.capability, req.wrong_accepted
        )));
    }
    let sha_ok = req
        .bundle_digest
        .strip_prefix("sha256:")
        .is_some_and(|h| h.len() == 64 && h.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));
    if !sha_ok {
        return Err(refused("bundle_digest must be a valid sha256:<64 hex> digest"));
    }
    let mut tx = Tx::begin(store)?;
    let state = replay_campaign(store, &tx, &req.campaign_id)?;
    if req.expected_epoch != state.epoch {
        return Err(LoopError::Conflict(format!(
            "federated import epoch conflict on `{}`: expected {}, store is at {}",
            req.campaign_id, req.expected_epoch, state.epoch
        )));
    }
    let next_epoch = state.epoch + 1;
    let receipt_ref = store.put_cas(RECEIPTS, &req.receipt)?;
    let seq = tx.append(Event::CortexLoopFederatedImport {
        campaign_id: req.campaign_id.clone(),
        campaign_epoch: next_epoch,
        origin_node_id: req.origin_node_id.clone(),
        capability: req.capability.clone(),
        bundle_digest: req.bundle_digest.clone(),
        proof_kind: req.proof_kind.clone(),
        perf_speedup_ppm: req.perf_speedup_ppm,
        receipt_ref: receipt_ref.clone(),
        issuer_ref: req.issuer_ref.clone(),
    })?;
    Ok(FederatedImportEntry {
        ledger_seq: seq,
        campaign_id: req.campaign_id.clone(),
        campaign_epoch: next_epoch,
        origin_node_id: req.origin_node_id.clone(),
        capability: req.capability.clone(),
        bundle_digest: req.bundle_digest.clone(),
        proof_kind: req.proof_kind.clone(),
        perf_speedup_ppm: req.perf_speedup_ppm,
        receipt_ref,
        issuer_ref: req.issuer_ref.clone(),
    })
}

fn dominates(a: &GenerationEntry, b: &GenerationEntry) -> bool {
    let ge_all = a.pass_rate_bps >= b.pass_rate_bps
        && a.p50_speedup_x100 >= b.p50_speedup_x100
        && a.tokens_per_solve <= b.tokens_per_solve
        && a.wall_ms <= b.wall_ms;
    let gt_any = a.pass_rate_bps > b.pass_rate_bps
        || a.p50_speedup_x100 > b.p50_speedup_x100
        || a.tokens_per_solve < b.tokens_per_solve
        || a.wall_ms < b.wall_ms;
    ge_all && gt_any
}

/// Replay the ledger for `campaign_id` and return the live Pareto Archive,
/// negative hypothesis memory, and compounding Ratchet Curve.
pub fn archive(store: &Store, campaign_id: &str) -> Result<CortexLoopArchiveView> {
    let tx = Tx::begin(store)?;
    let state = replay_campaign(store, &tx, campaign_id)?;
    let generations: Vec<GenerationEntry> = state.gens.values().cloned().collect();

    let eligible: Vec<&GenerationEntry> = generations
        .iter()
        .filter(|g| g.wrong_accepted == 0 && !g.rolled_back)
        .collect();

    let mut pareto_frontier = Vec::new();
    for (i, g) in eligible.iter().enumerate() {
        let is_dom = eligible
            .iter()
            .enumerate()
            .any(|(j, other)| i != j && dominates(other, g));
        if !is_dom {
            pareto_frontier.push((*g).clone());
        }
    }
    pareto_frontier.sort_by(|a, b| {
        b.pass_rate_bps
            .cmp(&a.pass_rate_bps)
            .then_with(|| b.p50_speedup_x100.cmp(&a.p50_speedup_x100))
            .then_with(|| a.tokens_per_solve.cmp(&b.tokens_per_solve))
    });

    let active_promoted: Vec<&GenerationEntry> = generations
        .iter()
        .filter(|g| g.promoted && !g.rolled_back)
        .collect();
    let monotonic_wrong_acc_zero = active_promoted.iter().all(|g| g.wrong_accepted == 0);
    let (lift_bps, saved_bps, offload_delta_bps) =
        if let (Some(first), Some(last)) = (active_promoted.first(), active_promoted.last()) {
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
    let peak_speedup = active_promoted
        .iter()
        .map(|g| g.p50_speedup_x100)
        .max()
        .unwrap_or(100);

    Ok(CortexLoopArchiveView {
        schema: ArchiveViewSchema,
        campaign_id: campaign_id.to_string(),
        campaign_epoch: state.epoch,
        active_generation: state.active_gen,
        active_candidate_ref: state.active_ref,
        pareto_frontier,
        ratchet_summary: RatchetSummary {
            generations_recorded: generations.len(),
            promoted_count: active_promoted.len(),
            rollback_count: state.rollbacks.len(),
            monotonic_wrong_acc_zero,
            cumulative_pass_lift_bps: lift_bps,
            cumulative_tokens_saved_bps: saved_bps,
            cumulative_primitive_offload_delta_bps: offload_delta_bps,
            peak_p50_speedup_x100: peak_speedup,
        },
        generations,
        rollbacks: state.rollbacks,
        consolidations: state.consolidations,
        prunings: state.prunings,
        federated_imports: state.federated_imports,
        retired_components: state.retired_components.into_iter().collect(),
        negative_hypothesis_memory: state.negative_memory.into_iter().collect(),
    })
}
