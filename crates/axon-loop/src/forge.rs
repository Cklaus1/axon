//! FI-96 - Forge Intelligence documents attached to a registered experiment.
//!
//! A Forge `IntelligenceExperimentProfile` names its experiment by ONE string,
//! `<experiment_id>@<plan_ref>` (the two values `plan register` and
//! `plan show` print). This module records such a profile, and optionally the
//! results paired with it (`PerformanceReportPayload`s and
//! `IntelligenceEvidencePayload`s), against the experiment this store holds.
//!
//! It is a SIDE RECORD: a `forge_attachment` ledger entry that names the
//! documents by `cl22:` digest, their canonical bytes kept under
//! `forge-experiment-profiles/`, `forge-performance-reports/` and
//! `forge-evidence-payloads/`. The pilot plan document (a vendored v0.22
//! contract) is not changed, as with `evaluation_class` on the freeze.
//!
//! An attachment carries no authority and moves nothing. It does not change
//! the experiment's plan, freeze, assignment, evaluation or admission, and no
//! module that decides (`plan`, `evl`, `admission`, `pointer`, ...) reads it:
//! the only readers are [`attach`] (to find a repeat) and [`show`].
//!
//! The loop reads ONE field of a Forge document, `axon_experiment_ref`. The
//! rest is opaque: this crate does not depend on the Forge crate and does not
//! check a document against the Forge schemas. What it holds is "these bytes
//! were attached to this experiment under this plan", nothing about whether
//! they are true.
//!
//! Rules of [`attach`], each a refusal that writes nothing:
//!
//! * the experiment is registered in this store;
//! * the request's `plan_ref` is the experiment's CURRENT plan (its latest
//!   registration; after a freeze, the frozen plan);
//! * the profile's `axon_experiment_ref` is exactly
//!   `<experiment_id>@<plan_ref>`, and so is every performance report's (an
//!   evidence payload names no experiment and is not checked).
//!
//! The same content attached again is the entry already made (nothing is
//! written); different content appends a new entry. Nothing is overwritten:
//! an attachment made under a plan that was later replaced stays in the
//! ledger under the plan it named.
//!
//! The entry is fenced and authenticated as every ledger entry is: appended
//! under the store lock by a [`Tx`] that has verified the whole chain (and,
//! in a keyed store, every entry's MAC), and carries the scope's authority
//! epoch at the time, as a freeze does.

use crate::error::{refused, Result};
use crate::ledger::{Event, Tx};
use crate::store::{strict_record, Store};
use axon_loop_contracts::{AuthorityEpoch, Ref, Scope};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeSet;

/// Record kind (store directory) of attached `IntelligenceExperimentProfile`s.
pub const PROFILES: &str = "forge-experiment-profiles";
/// Record kind of attached `PerformanceReportPayload`s.
pub const PERFORMANCE_REPORTS: &str = "forge-performance-reports";
/// Record kind of attached `IntelligenceEvidencePayload`s.
pub const EVIDENCE_PAYLOADS: &str = "forge-evidence-payloads";

crate::record_tag!(AttachRequestSchema, "axon.loop.forge-attach-request/1");
crate::record_tag!(AttachmentsSchema, "axon.loop.forge-attachments/1");

/// What `forge attach` reads. The three document fields are Forge's own
/// documents, embedded whole; both lists may be empty.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AttachRequest {
    pub schema: AttachRequestSchema,
    pub experiment_id: String,
    pub plan_ref: Ref,
    pub profile: Value,
    pub performance_reports: Vec<Value>,
    pub evidence_payloads: Vec<Value>,
}

pub fn parse_request(text: &str) -> Result<AttachRequest> {
    strict_record(text)
}

/// One journalled attachment: the `forge_attachment` ledger entry at
/// `ledger_seq`. The two lists are sorted and hold no reference twice.
#[derive(Clone, PartialEq, Eq, Debug, Serialize)]
pub struct Attachment {
    pub ledger_seq: u64,
    pub experiment_id: String,
    pub scope: Scope,
    pub plan_ref: Ref,
    pub authority_epoch: AuthorityEpoch,
    pub profile_ref: Ref,
    pub performance_report_refs: Vec<Ref>,
    pub evidence_payload_refs: Vec<Ref>,
}

/// What [`attach`] returns: the entry, and whether this call made it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Attached {
    pub attachment: Attachment,
    pub recorded_now: bool,
}

/// A stored document, read back by the reference the ledger names.
#[derive(Clone, PartialEq, Eq, Debug, Serialize)]
pub struct StoredDocument {
    #[serde(rename = "ref")]
    pub reference: Ref,
    pub document: Value,
}

/// One attachment with its documents.
#[derive(Clone, PartialEq, Eq, Debug, Serialize)]
pub struct AttachmentView {
    pub ledger_seq: u64,
    /// The plan the attachment was made under (not necessarily the
    /// experiment's current one).
    pub plan_ref: Ref,
    pub authority_epoch: AuthorityEpoch,
    pub profile: StoredDocument,
    pub performance_reports: Vec<StoredDocument>,
    pub evidence_payloads: Vec<StoredDocument>,
}

/// What `forge show` reports: every attachment of one experiment, in ledger
/// order.
#[derive(Clone, PartialEq, Eq, Debug, Serialize)]
pub struct ExperimentAttachments {
    pub schema: AttachmentsSchema,
    pub experiment_id: String,
    pub scope: Scope,
    /// The experiment's current plan.
    pub plan_ref: Ref,
    pub attachments: Vec<AttachmentView>,
}

/// The experiment's scope and CURRENT plan: its latest registration. A frozen
/// plan cannot be registered again, so after a freeze this is the frozen plan.
fn registered(tx: &Tx, id: &str) -> Result<(Scope, Ref)> {
    match tx.latest_registration(id) {
        Some(Event::PlanRegistered {
            scope, plan_ref, ..
        }) => Ok((scope.clone(), plan_ref.clone())),
        _ => Err(refused(format!("no registered plan {id}"))),
    }
}

/// Every attachment journalled for `id`, in ledger order.
fn journalled(tx: &Tx, id: &str) -> Vec<Attachment> {
    tx.entries()
        .iter()
        .filter_map(|e| match &e.event {
            Event::ForgeAttachment {
                experiment_id,
                scope,
                plan_ref,
                authority_epoch,
                profile_ref,
                performance_report_refs,
                evidence_payload_refs,
            } if experiment_id == id => Some(Attachment {
                ledger_seq: e.seq,
                experiment_id: experiment_id.clone(),
                scope: scope.clone(),
                plan_ref: plan_ref.clone(),
                authority_epoch: *authority_epoch,
                profile_ref: profile_ref.clone(),
                performance_report_refs: performance_report_refs.clone(),
                evidence_payload_refs: evidence_payload_refs.clone(),
            }),
            _ => None,
        })
        .collect()
}

/// The one field of a Forge document the loop reads: `what` must name the
/// experiment as `want`, the `<experiment_id>@<plan_ref>` string.
fn names_experiment(what: &str, doc: &Value, want: &str) -> Result<()> {
    let found = doc.get("axon_experiment_ref").and_then(Value::as_str);
    if found != Some(want) {
        return Err(refused(format!(
            "{what}.axon_experiment_ref must be {want:?} (the experiment and its current plan), got {found:?}"
        )));
    }
    Ok(())
}

/// Store each document under its own digest. The references come back sorted
/// and without repeats: one spelling of a set, whatever order it was given in.
fn put_all(store: &Store, kind: &str, docs: &[Value]) -> Result<Vec<Ref>> {
    let mut refs = BTreeSet::new();
    for d in docs {
        refs.insert(store.put_cas(kind, d)?);
    }
    Ok(refs.into_iter().collect())
}

/// Attach Forge documents to a registered experiment (module docs: the rules).
pub fn attach(store: &Store, req: &AttachRequest) -> Result<Attached> {
    store.plan_dir(&req.experiment_id)?; // id validated before any fs call
    let mut tx = Tx::begin(store)?;
    let (scope, current) = registered(&tx, &req.experiment_id)?;
    if req.plan_ref != current {
        return Err(refused(format!(
            "plan_ref {} is not the current plan of experiment {} ({current})",
            req.plan_ref, req.experiment_id
        )));
    }
    let want = format!("{}@{current}", req.experiment_id);
    names_experiment("profile", &req.profile, &want)?;
    for (i, d) in req.performance_reports.iter().enumerate() {
        names_experiment(&format!("performance_reports[{i}]"), d, &want)?;
    }

    let profile_ref = store.put_cas(PROFILES, &req.profile)?;
    let performance_report_refs = put_all(store, PERFORMANCE_REPORTS, &req.performance_reports)?;
    let evidence_payload_refs = put_all(store, EVIDENCE_PAYLOADS, &req.evidence_payloads)?;
    let repeat = journalled(&tx, &req.experiment_id).into_iter().find(|a| {
        a.plan_ref == current
            && a.profile_ref == profile_ref
            && a.performance_report_refs == performance_report_refs
            && a.evidence_payload_refs == evidence_payload_refs
    });
    if let Some(attachment) = repeat {
        return Ok(Attached {
            attachment,
            recorded_now: false,
        });
    }
    let authority_epoch = tx.pointer(&scope).epoch;
    let ledger_seq = tx.append(Event::ForgeAttachment {
        experiment_id: req.experiment_id.clone(),
        scope: scope.clone(),
        plan_ref: current.clone(),
        authority_epoch,
        profile_ref: profile_ref.clone(),
        performance_report_refs: performance_report_refs.clone(),
        evidence_payload_refs: evidence_payload_refs.clone(),
    })?;
    Ok(Attached {
        attachment: Attachment {
            ledger_seq,
            experiment_id: req.experiment_id.clone(),
            scope,
            plan_ref: current,
            authority_epoch,
            profile_ref,
            performance_report_refs,
            evidence_payload_refs,
        },
        recorded_now: true,
    })
}

/// A stored document by reference, re-checked to digest to its name.
fn load(store: &Store, kind: &str, r: &Ref) -> Result<StoredDocument> {
    Ok(StoredDocument {
        reference: r.clone(),
        document: store.get_record(kind, r)?,
    })
}

fn load_all(store: &Store, kind: &str, refs: &[Ref]) -> Result<Vec<StoredDocument>> {
    refs.iter().map(|r| load(store, kind, r)).collect()
}

/// Every attachment of a registered experiment, each document read back by
/// the reference the ledger names.
pub fn show(store: &Store, id: &str) -> Result<ExperimentAttachments> {
    store.plan_dir(id)?;
    let tx = Tx::begin(store)?;
    let (scope, plan_ref) = registered(&tx, id)?;
    let mut attachments = Vec::new();
    for a in journalled(&tx, id) {
        attachments.push(AttachmentView {
            ledger_seq: a.ledger_seq,
            plan_ref: a.plan_ref,
            authority_epoch: a.authority_epoch,
            profile: load(store, PROFILES, &a.profile_ref)?,
            performance_reports: load_all(store, PERFORMANCE_REPORTS, &a.performance_report_refs)?,
            evidence_payloads: load_all(store, EVIDENCE_PAYLOADS, &a.evidence_payload_refs)?,
        });
    }
    Ok(ExperimentAttachments {
        schema: AttachmentsSchema,
        experiment_id: id.to_string(),
        scope,
        plan_ref,
        attachments,
    })
}
