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
crate::record_tag!(EvalBarsSchema, "axon.loop.forge-eval-bars/1");
crate::record_tag!(EvalIntakeSchema, "axon.loop.forge-evaluation-intake/1");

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

/// Preregistered evaluation bars for CX-33 Forge paired evaluation intake.
///
/// Defaults are strictly fail-closed: protected E3+ evidence with an
/// independent oracle and external execution receipt is required, `wrong_accepted`
/// must be 0, `recommendation` must be `"SUBMIT"`, and any measurement limitation
/// holds the candidate back from `SUBMIT_READY`.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreregisteredBars {
    pub schema: EvalBarsSchema,
    /// Minimum number of evaluated tasks in both baseline and candidate arms.
    pub min_tasks: u64,
    /// Maximum tolerated `wrong_accepted` count on the candidate arm (default 0).
    pub max_wrong_accepted: u64,
    /// Minimum improvement in `accepted` (`candidate.accepted - baseline.accepted`).
    pub min_accepted_delta: i64,
    /// Require at least one protected E3/E4/E5 PASS evidence payload with
    /// `oracle_independent_of_candidate == true`, `oracle_ref`, and `external_execution_ref`.
    pub require_protected_evidence: bool,
    /// Require the performance report's own `recommendation` to be `"SUBMIT"`.
    pub require_submit_recommendation: bool,
    /// When false (default), any non-empty `measurement_limitations` forces `HOLD`.
    pub allow_measurement_limitations: bool,
}

impl Default for PreregisteredBars {
    fn default() -> Self {
        Self {
            schema: EvalBarsSchema,
            min_tasks: 1,
            max_wrong_accepted: 0,
            min_accepted_delta: 0,
            require_protected_evidence: true,
            require_submit_recommendation: true,
            allow_measurement_limitations: false,
        }
    }
}

pub fn parse_bars(text: &str) -> Result<PreregisteredBars> {
    strict_record(text)
}

/// CX-33 paired evaluation intake decision over attached Forge artifacts.
///
/// Even `SubmitReady` is an evaluation intake verdict, NOT a unilateral
/// admission — CX-11 admission authority remains with the admitter.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum ForgeEvaluationDecision {
    #[serde(rename = "SUBMIT_READY")]
    SubmitReady,
    #[serde(rename = "HOLD")]
    Hold,
    #[serde(rename = "REJECT")]
    Reject,
}

/// Paired evaluation intake summary for one registered experiment's Forge
/// attachments under its current plan.
#[derive(Clone, PartialEq, Eq, Debug, Serialize)]
pub struct ForgeEvaluationIntake {
    pub schema: EvalIntakeSchema,
    pub experiment_id: String,
    pub scope: Scope,
    pub plan_ref: Ref,
    pub authority_epoch: AuthorityEpoch,
    pub evaluated_attachment_seqs: Vec<u64>,
    pub candidate_ref: Option<String>,
    pub incumbent_ref: Option<String>,
    pub decision: ForgeEvaluationDecision,
    pub reasons: Vec<String>,
    pub baseline_tasks_total: Option<u64>,
    pub candidate_tasks_total: Option<u64>,
    pub baseline_accepted: Option<u64>,
    pub candidate_accepted: Option<u64>,
    pub candidate_wrong_accepted: Option<u64>,
    pub protected_pass_payloads: u64,
    pub fail_payloads: u64,
    pub intake_ref: Ref,
}

fn is_protected_class(class: Option<&str>) -> bool {
    matches!(class, Some("E3" | "E4" | "E5"))
}

fn has_non_empty_str(obj: &Value, key: &str) -> bool {
    obj.get(key)
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty())
}

fn has_non_empty_array(obj: &Value, key: &str) -> bool {
    obj.get(key)
        .and_then(Value::as_array)
        .is_some_and(|a| !a.is_empty())
}

/// Evaluate all Forge attachments recorded under `experiment_id`'s current plan
/// against `bars`, returning a content-addressed [`ForgeEvaluationIntake`].
///
/// Research-tier, E2-only, unverified, or limitation-bearing reports stay
/// `HOLD`; regressions, `FAIL` evidence payloads, or forged `is_admission: true`
/// flags yield `REJECT`. Only fully verified protected runs beating
/// `direct_native` under all preregistered bars reach `SUBMIT_READY`.
pub fn evaluate(
    store: &Store,
    id: &str,
    bars: &PreregisteredBars,
) -> Result<ForgeEvaluationIntake> {
    store.plan_dir(id)?;
    let tx = Tx::begin(store)?;
    let (scope, plan_ref) = registered(&tx, id)?;
    let authority_epoch = tx.pointer(&scope).epoch;

    let current_attachments: Vec<Attachment> = journalled(&tx, id)
        .into_iter()
        .filter(|a| a.plan_ref == plan_ref)
        .collect();

    let mut evaluated_attachment_seqs = Vec::with_capacity(current_attachments.len());
    let mut reject_reasons = Vec::new();
    let mut hold_reasons = Vec::new();

    let mut candidate_ref: Option<String> = None;
    let mut incumbent_ref: Option<String> = None;
    let mut baseline_tasks_total: Option<u64> = None;
    let mut candidate_tasks_total: Option<u64> = None;
    let mut baseline_accepted: Option<u64> = None;
    let mut candidate_accepted: Option<u64> = None;
    let mut candidate_wrong_accepted: Option<u64> = None;
    let mut protected_pass_payloads: u64 = 0;
    let mut fail_payloads: u64 = 0;
    let mut saw_perf_report = false;

    if current_attachments.is_empty() {
        hold_reasons.push(format!(
            "no Forge attachments recorded under current plan {plan_ref}"
        ));
    }

    for att in &current_attachments {
        evaluated_attachment_seqs.push(att.ledger_seq);
        let profile = load(store, PROFILES, &att.profile_ref)?.document;
        if let Some(c) = profile.get("candidate_ref").and_then(Value::as_str) {
            candidate_ref = Some(c.to_string());
        }
        if let Some(inc) = profile.get("incumbent_ref").and_then(Value::as_str) {
            incumbent_ref = Some(inc.to_string());
        }
        let has_direct_native = profile
            .get("baselines")
            .and_then(Value::as_array)
            .is_some_and(|b| b.iter().any(|v| v.as_str() == Some("direct_native")));
        if !has_direct_native {
            hold_reasons.push(format!(
                "attachment {} profile does not include mandatory `direct_native` baseline",
                att.ledger_seq
            ));
        }

        for r in &att.performance_report_refs {
            saw_perf_report = true;
            let report = load(store, PERFORMANCE_REPORTS, r)?.document;
            if report.get("is_admission").and_then(Value::as_bool) != Some(false) {
                reject_reasons.push(format!(
                    "performance report {r} violates is_admission == false"
                ));
            }
            if !bars.allow_measurement_limitations
                && has_non_empty_array(&report, "measurement_limitations")
            {
                hold_reasons.push(format!(
                    "performance report {r} carries unresolved measurement_limitations"
                ));
            }
            match report.get("recommendation").and_then(Value::as_str) {
                Some("STOP") => reject_reasons.push(format!(
                    "performance report {r} recommends STOP"
                )),
                Some("SUBMIT") => {}
                other if bars.require_submit_recommendation => hold_reasons.push(format!(
                    "performance report {r} recommendation is {other:?}, not SUBMIT"
                )),
                _ => {}
            }

            let arms = report.get("arms").and_then(Value::as_array);
            let Some(arms) = arms else {
                reject_reasons.push(format!("performance report {r} missing `arms` array"));
                continue;
            };
            let base_arm = arms
                .iter()
                .find(|a| a.get("arm").and_then(Value::as_str) == Some("direct_native"));
            let cand_arm = arms
                .iter()
                .find(|a| a.get("arm").and_then(Value::as_str) != Some("direct_native"));
            let (Some(base), Some(cand)) = (base_arm, cand_arm) else {
                hold_reasons.push(format!(
                    "performance report {r} lacks both `direct_native` and candidate arms"
                ));
                continue;
            };

            let read_u64 = |obj: &Value, k: &str| obj.get(k).and_then(Value::as_u64);
            let (Some(bt), Some(ba), Some(bab)) = (
                read_u64(base, "tasks_total"),
                read_u64(base, "accepted"),
                read_u64(base, "abstained"),
            ) else {
                reject_reasons.push(format!(
                    "performance report {r} baseline arm missing task counts"
                ));
                continue;
            };
            let (Some(ct), Some(ca), Some(cab), Some(cw)) = (
                read_u64(cand, "tasks_total"),
                read_u64(cand, "accepted"),
                read_u64(cand, "abstained"),
                read_u64(cand, "wrong_accepted"),
            ) else {
                reject_reasons.push(format!(
                    "performance report {r} candidate arm missing task counts"
                ));
                continue;
            };

            baseline_tasks_total = Some(bt);
            candidate_tasks_total = Some(ct);
            baseline_accepted = Some(ba);
            candidate_accepted = Some(ca);
            candidate_wrong_accepted = Some(cw);

            if ba.saturating_add(bab) != bt || ca.saturating_add(cab) != ct {
                reject_reasons.push(format!(
                    "performance report {r} breaks all-task denominator (accepted + abstained != tasks_total)"
                ));
            }
            if bt != ct {
                hold_reasons.push(format!(
                    "performance report {r} has mismatched arm task totals ({bt} vs {ct})"
                ));
            }
            if bt < bars.min_tasks || ct < bars.min_tasks {
                hold_reasons.push(format!(
                    "performance report {r} has fewer than min_tasks ({}) tasks",
                    bars.min_tasks
                ));
            }
            if cw > bars.max_wrong_accepted {
                reject_reasons.push(format!(
                    "performance report {r} candidate wrong_accepted ({cw}) exceeds max_wrong_accepted ({})",
                    bars.max_wrong_accepted
                ));
            }
            let delta = (ca as i128) - (ba as i128);
            if delta < i128::from(bars.min_accepted_delta) {
                reject_reasons.push(format!(
                    "performance report {r} accepted delta ({delta}) is below min_accepted_delta ({})",
                    bars.min_accepted_delta
                ));
            }
        }

        for r in &att.evidence_payload_refs {
            let ev = load(store, EVIDENCE_PAYLOADS, r)?.document;
            if ev.get("is_admission").and_then(Value::as_bool) == Some(true) {
                reject_reasons.push(format!(
                    "evidence payload {r} illegally claims is_admission == true"
                ));
            }
            let ver = ev.get("verification_status").and_then(Value::as_str);
            let exec = ev.get("execution_status").and_then(Value::as_str);
            let class = ev.get("evidence_class").and_then(Value::as_str);
            if ver == Some("FAIL") {
                fail_payloads += 1;
                reject_reasons.push(format!("evidence payload {r} recorded FAIL"));
                continue;
            }
            let oracle_independent = ev
                .get("oracle_independent_of_candidate")
                .and_then(Value::as_bool)
                == Some(true);
            let has_oracle = has_non_empty_str(&ev, "oracle_ref");
            let has_receipt = has_non_empty_str(&ev, "external_execution_ref");
            let limited = !bars.allow_measurement_limitations && has_non_empty_array(&ev, "limits");
            if exec == Some("SUCCESS")
                && ver == Some("PASS")
                && is_protected_class(class)
                && oracle_independent
                && has_oracle
                && has_receipt
                && !limited
            {
                protected_pass_payloads += 1;
            }
        }
    }

    if !saw_perf_report && !current_attachments.is_empty() {
        hold_reasons.push("no PerformanceReportPayload attached under current plan".into());
    }
    if bars.require_protected_evidence && protected_pass_payloads == 0 {
        hold_reasons.push(
            "no protected E3/E4/E5 PASS evidence payload with independent oracle and execution receipt"
                .into(),
        );
    }

    let (decision, reasons) = if !reject_reasons.is_empty() {
        reject_reasons.extend(hold_reasons);
        (ForgeEvaluationDecision::Reject, reject_reasons)
    } else if !hold_reasons.is_empty() {
        (ForgeEvaluationDecision::Hold, hold_reasons)
    } else {
        (ForgeEvaluationDecision::SubmitReady, Vec::new())
    };

    let summary_for_digest = serde_json::json!({
        "schema": "axon.loop.forge-evaluation-intake/1",
        "experiment_id": id,
        "scope": scope,
        "plan_ref": plan_ref,
        "authority_epoch": authority_epoch,
        "evaluated_attachment_seqs": evaluated_attachment_seqs,
        "candidate_ref": candidate_ref,
        "incumbent_ref": incumbent_ref,
        "decision": decision,
        "reasons": reasons,
        "baseline_tasks_total": baseline_tasks_total,
        "candidate_tasks_total": candidate_tasks_total,
        "baseline_accepted": baseline_accepted,
        "candidate_accepted": candidate_accepted,
        "candidate_wrong_accepted": candidate_wrong_accepted,
        "protected_pass_payloads": protected_pass_payloads,
        "fail_payloads": fail_payloads,
    });
    let intake_ref = axon_loop_contracts::digest(&summary_for_digest)?;

    Ok(ForgeEvaluationIntake {
        schema: EvalIntakeSchema,
        experiment_id: id.to_string(),
        scope,
        plan_ref,
        authority_epoch,
        evaluated_attachment_seqs,
        candidate_ref,
        incumbent_ref,
        decision,
        reasons,
        baseline_tasks_total,
        candidate_tasks_total,
        baseline_accepted,
        candidate_accepted,
        candidate_wrong_accepted,
        protected_pass_payloads,
        fail_payloads,
        intake_ref,
    })
}
