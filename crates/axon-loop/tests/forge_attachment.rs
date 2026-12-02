//! FI-96: Forge Intelligence documents attached to a registered experiment as
//! a SIDE RECORD (`axon_loop::forge`), judged on the production route
//! (`forge::parse_request` + `forge::attach`, then `forge::show`).
//!
//! The pilot plan document, the freeze, the assignment, the evaluation and the
//! admission are not changed by an attachment and never read one. Each refusal
//! test is an ATTACK (one defect, everything else genuine) with its CONTROL
//! (the same request without the defect is attached).
//!
//! The Forge documents here are written by hand in the shape of the package
//! schemas: this crate has no dependency on `axon-forge-intel`. The documents
//! the Forge crate itself builds are attached through the real binary in that
//! crate's `tests/attach.rs`.

mod common;
use axon_loop::admission::Decision;
use axon_loop::error::LoopError;
use axon_loop::forge::{self, Attached};
use axon_loop::ledger::{Entry, Event, Head};
use axon_loop::plan::{self, PilotPlan};
use axon_loop::{pointer, Store};
use axon_loop_contracts::*;
use common::*;
use serde_json::{json, Value};
use std::path::Path;

const PROFILES: &str = "forge-experiment-profiles";
const REPORTS: &str = "forge-performance-reports";
const EVIDENCE: &str = "forge-evidence-payloads";

/// Register (not freeze) a complete plan for `id`; `repetitions` varies its
/// content, so its digest.
fn register(w: &World, id: &str, repetitions: u64) -> Ref {
    let mut v = complete_plan(id, &w.inc_ref, &w.cand_ref);
    v["repetitions"] = json!(repetitions);
    plan::register(&w.s, &PilotPlan::from_value(&v).unwrap()).unwrap()
}

/// `<experiment_id>@<plan_ref>`: the one string a Forge document names its
/// experiment by (FI-4).
fn experiment_ref(id: &str, plan_ref: &Ref) -> String {
    format!("{id}@{plan_ref}")
}

/// An `IntelligenceExperimentProfile` in the package schema's shape.
fn profile_doc(experiment_ref: &str, candidate: &str) -> Value {
    json!({
        "axon_experiment_ref": experiment_ref,
        "candidate_ref": candidate,
        "incumbent_ref": "strategy:baseline",
        "mutation_class": "loop_strategy",
        "hard_invariants": ["mandatory_obligations_preserved"],
        "baselines": ["direct_native", "incumbent"]
    })
}

/// A `PerformanceReportPayload`: only the fields the loop reads are
/// meaningful here, the rest is opaque to it.
fn report_doc(experiment_ref: &str, workload: &str) -> Value {
    json!({
        "axon_evidence_ref": r('e'),
        "axon_experiment_ref": experiment_ref,
        "candidate_ref": "strategy:fixed-1",
        "incumbent_ref": "strategy:baseline",
        "workload_ref": workload,
        "baselines": ["direct_native", "incumbent"],
        "arms": [],
        "lifecycle_costs": {},
        "measurement_limitations": ["fixture"],
        "recommendation": "no_recommendation",
        "is_admission": false
    })
}

/// An `IntelligenceEvidencePayload`.
fn evidence_doc(subject: &str) -> Value {
    json!({
        "axon_evidence_ref": r('d'),
        "kind": "guard_regression",
        "subject_ref": subject,
        "evidence_class": "E2",
        "execution_status": "success",
        "verification_status": "fail",
        "observations": {"classification": "demonstrated_regression"},
        "is_admission": false
    })
}

fn request(
    id: &str,
    plan_ref: &Ref,
    profile: &Value,
    reports: &[Value],
    evidence: &[Value],
) -> Value {
    json!({
        "schema": "axon.loop.forge-attach-request/1",
        "experiment_id": id,
        "plan_ref": plan_ref,
        "profile": profile,
        "performance_reports": reports,
        "evidence_payloads": evidence
    })
}

/// Attach the production way: parse the request's text, then attach.
fn attach(s: &Store, req: &Value) -> Result<Attached, LoopError> {
    forge::attach(s, &forge::parse_request(&req.to_string())?)
}

/// The honest request for `id` at `plan_ref`: a profile, one report, one
/// evidence payload.
fn honest(id: &str, plan_ref: &Ref) -> Value {
    let x = experiment_ref(id, plan_ref);
    request(
        id,
        plan_ref,
        &profile_doc(&x, "strategy:fixed-1"),
        &[report_doc(&x, "workload:w1")],
        &[evidence_doc("candidate:tree-1")],
    )
}

fn attachments(root: &Path) -> Vec<Entry> {
    read_ledger(root)
        .into_iter()
        .filter(|e| matches!(e.event, Event::ForgeAttachment { .. }))
        .collect()
}

/// The request is refused with `why`, exit 4, and the store is unchanged.
fn assert_refused(w: &World, case: &str, req: &Value, why: &str) {
    let before = snapshot(w.dir.path());
    match attach(&w.s, req) {
        Ok(a) => panic!(
            "ATTACK: {case} was attached as ledger entry {}",
            a.attachment.ledger_seq
        ),
        Err(e) => {
            assert_eq!(e.exit_code(), 4, "{case}: {e}");
            assert!(e.to_string().contains(why), "{case}: {e}");
        }
    }
    assert_eq!(
        snapshot(w.dir.path()),
        before,
        "{case}: a refusal wrote to the store"
    );
}

// ── the record ──────────────────────────────────────────────────────────────

#[test]
fn an_attachment_is_journalled_and_its_documents_are_read_back_by_digest() {
    let w = world();
    let plan_ref = register(&w, "exp", 1);
    let x = experiment_ref("exp", &plan_ref);
    let profile = profile_doc(&x, "strategy:fixed-1");
    let reports = [report_doc(&x, "workload:w2"), report_doc(&x, "workload:w1")];
    let evidence = [evidence_doc("candidate:tree-1")];
    let ledger_before = read_ledger(w.s.root()).len() as u64;

    let a = attach(
        &w.s,
        &request("exp", &plan_ref, &profile, &reports, &evidence),
    )
    .unwrap();
    assert!(a.recorded_now);
    assert_eq!(a.attachment.ledger_seq, ledger_before + 1);
    assert_eq!(a.attachment.plan_ref, plan_ref);
    assert_eq!(a.attachment.profile_ref, digest_value(&profile).unwrap());
    let mut report_refs: Vec<Ref> = reports.iter().map(|d| digest_value(d).unwrap()).collect();
    report_refs.sort();
    assert_eq!(
        a.attachment.performance_report_refs, report_refs,
        "one spelling: the references are sorted"
    );
    assert_eq!(
        a.attachment.evidence_payload_refs,
        vec![digest_value(&evidence[0]).unwrap()]
    );

    // The ledger entry carries the scope, the experiment, its plan, the
    // scope's authority epoch and the references: nothing else.
    let l = read_ledger(w.s.root());
    assert_eq!(l.len() as u64, ledger_before + 1);
    assert_eq!(
        l.last().unwrap().event,
        Event::ForgeAttachment {
            experiment_id: "exp".into(),
            scope: scope(),
            plan_ref: plan_ref.clone(),
            authority_epoch: pointer::load(&w.s, &scope()).unwrap().epoch,
            profile_ref: a.attachment.profile_ref.clone(),
            performance_report_refs: report_refs.clone(),
            evidence_payload_refs: a.attachment.evidence_payload_refs.clone(),
        }
    );

    // Each document is in the store under its own digest, as canonical bytes.
    for (kind, doc) in [
        (PROFILES, &profile),
        (REPORTS, &reports[0]),
        (REPORTS, &reports[1]),
        (EVIDENCE, &evidence[0]),
    ] {
        let name = digest_value(doc).unwrap();
        let bytes = std::fs::read(w.s.cas_path(kind, &name).unwrap()).unwrap();
        assert_eq!(bytes, canonical_bytes(doc).unwrap(), "{kind}");
        assert_eq!(
            w.s.get_cas_text(kind, &name).unwrap().as_bytes(),
            bytes.as_slice()
        );
    }

    // `show` reads every document back by the reference the ledger names.
    let shown = forge::show(&w.s, "exp").unwrap();
    assert_eq!(shown.experiment_id, "exp");
    assert_eq!(shown.scope, scope());
    assert_eq!(shown.plan_ref, plan_ref);
    assert_eq!(shown.attachments.len(), 1);
    let v = &shown.attachments[0];
    assert_eq!(v.ledger_seq, a.attachment.ledger_seq);
    assert_eq!(v.plan_ref, plan_ref);
    assert_eq!(v.authority_epoch, a.attachment.authority_epoch);
    assert_eq!(v.profile.reference, a.attachment.profile_ref);
    assert_eq!(v.profile.document, profile);
    let shown_reports: Vec<(Ref, Value)> = v
        .performance_reports
        .iter()
        .map(|d| (d.reference.clone(), d.document.clone()))
        .collect();
    let mut want: Vec<(Ref, Value)> = reports
        .iter()
        .map(|d| (digest_value(d).unwrap(), d.clone()))
        .collect();
    want.sort_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(shown_reports, want);
    assert_eq!(v.evidence_payloads.len(), 1);
    assert_eq!(v.evidence_payloads[0].document, evidence[0]);
    for d in std::iter::once(&v.profile)
        .chain(&v.performance_reports)
        .chain(&v.evidence_payloads)
    {
        assert_eq!(digest_value(&d.document).unwrap(), d.reference);
    }
}

#[test]
fn a_profile_alone_is_an_attachment_and_an_experiment_without_one_shows_none() {
    let w = world();
    let plan_ref = register(&w, "exp", 1);
    let shown = forge::show(&w.s, "exp").unwrap();
    assert_eq!(shown.plan_ref, plan_ref);
    assert!(shown.attachments.is_empty());

    let x = experiment_ref("exp", &plan_ref);
    let a = attach(
        &w.s,
        &request("exp", &plan_ref, &profile_doc(&x, "c"), &[], &[]),
    )
    .unwrap();
    assert!(a.attachment.performance_report_refs.is_empty());
    assert!(a.attachment.evidence_payload_refs.is_empty());
    let shown = forge::show(&w.s, "exp").unwrap();
    assert_eq!(shown.attachments.len(), 1);
    assert!(shown.attachments[0].performance_reports.is_empty());
    assert!(!w.s.root().join(REPORTS).exists());
    assert!(!w.s.root().join(EVIDENCE).exists());
}

// ── the rules ───────────────────────────────────────────────────────────────

#[test]
fn an_attachment_to_an_experiment_the_store_does_not_hold_is_refused() {
    let w = world();
    let plan_ref = register(&w, "exp", 1);
    // The plan digest is a real one; only the experiment is not registered.
    assert_refused(
        &w,
        "a Forge profile for an experiment that was never registered",
        &honest("exp-other", &plan_ref),
        "no registered plan exp-other",
    );
    match forge::show(&w.s, "exp-other") {
        Ok(v) => panic!(
            "ATTACK: attachments were shown for an unregistered experiment: {} entries",
            v.attachments.len()
        ),
        Err(e) => assert_eq!(e.exit_code(), 4, "{e}"),
    }
    // An id that is no path segment is refused before any file is touched.
    let outside = w.dir.path().parent().unwrap().join("fi96-outside");
    let e = attach(&w.s, &honest("../fi96-outside/evil", &plan_ref)).unwrap_err();
    assert_eq!(e.exit_code(), 2, "{e}");
    assert!(!outside.exists());
    attach(&w.s, &honest("exp", &plan_ref)).expect("control");
}

#[test]
fn an_attachment_naming_a_plan_that_is_not_the_current_one_is_refused() {
    let w = world();
    let first = register(&w, "exp", 1);
    let second = register(&w, "exp", 2);
    assert_ne!(first, second);
    // The profile names the experiment's CURRENT plan and is genuine; only
    // the request's own plan_ref is the replaced one. What the caller says it
    // attaches under must be what the experiment holds.
    assert_refused(
        &w,
        "a request under a replaced plan_ref, its profile naming the current plan",
        &request(
            "exp",
            &first,
            &profile_doc(&experiment_ref("exp", &second), "strategy:fixed-1"),
            &[],
            &[],
        ),
        "is not the current plan of experiment exp",
    );
    // Consistent in itself (the profile names the same stale plan): only the
    // plan is not the one the experiment holds now.
    assert_refused(
        &w,
        "a Forge profile for a plan the experiment no longer holds",
        &honest("exp", &first),
        "is not the current plan of experiment exp",
    );
    assert_refused(
        &w,
        "a Forge profile for a plan nobody registered",
        &honest("exp", &r('1')),
        "is not the current plan of experiment exp",
    );
    // Another experiment's plan is not this experiment's.
    let other = register(&w, "exp-b", 3);
    assert_refused(
        &w,
        "a Forge profile under another experiment's plan",
        &honest("exp", &other),
        "is not the current plan of experiment exp",
    );
    attach(&w.s, &honest("exp", &second)).expect("control");
}

#[test]
fn a_profile_that_names_another_experiment_or_plan_is_refused() {
    let w = world();
    let plan_ref = register(&w, "exp", 1);
    let other_plan = register(&w, "exp-b", 2);
    let good = experiment_ref("exp", &plan_ref);
    let mut missing = profile_doc(&good, "c");
    missing
        .as_object_mut()
        .unwrap()
        .remove("axon_experiment_ref");
    let mut not_text = profile_doc(&good, "c");
    not_text["axon_experiment_ref"] = json!({"experiment_id": "exp", "plan_ref": plan_ref});
    for (case, profile) in [
        (
            "a profile naming another experiment",
            profile_doc(&experiment_ref("exp-b", &plan_ref), "c"),
        ),
        (
            "a profile naming another plan",
            profile_doc(&experiment_ref("exp", &other_plan), "c"),
        ),
        (
            "a profile naming another experiment and its plan",
            profile_doc(&experiment_ref("exp-b", &other_plan), "c"),
        ),
        (
            "a profile naming the experiment without its plan",
            profile_doc("exp", "c"),
        ),
        (
            "a profile naming the plan without its experiment",
            profile_doc(plan_ref.as_str(), "c"),
        ),
        (
            "a profile naming the experiment in another spelling",
            profile_doc(&format!("exp @{plan_ref}"), "c"),
        ),
        (
            "a profile naming the experiment with a suffix",
            profile_doc(&format!("{good}@{plan_ref}"), "c"),
        ),
        ("a profile naming no experiment", missing),
        ("a profile whose experiment is not a string", not_text),
        ("a profile that is not an object", json!([good.clone()])),
        ("a profile that is the bare reference", json!(good.clone())),
    ] {
        assert_refused(
            &w,
            case,
            &request("exp", &plan_ref, &profile, &[], &[]),
            "profile.axon_experiment_ref must be",
        );
    }
    attach(
        &w.s,
        &request("exp", &plan_ref, &profile_doc(&good, "c"), &[], &[]),
    )
    .expect("control");
}

#[test]
fn a_performance_report_paired_with_another_experiment_is_refused() {
    let w = world();
    let plan_ref = register(&w, "exp", 1);
    let other_plan = register(&w, "exp-b", 2);
    let good = experiment_ref("exp", &plan_ref);
    let profile = profile_doc(&good, "c");
    let mut missing = report_doc(&good, "workload:w1");
    missing
        .as_object_mut()
        .unwrap()
        .remove("axon_experiment_ref");
    for (case, report) in [
        (
            "a performance report of another experiment",
            report_doc(&experiment_ref("exp-b", &other_plan), "workload:w1"),
        ),
        (
            "a performance report of another plan of this experiment",
            report_doc(&experiment_ref("exp", &other_plan), "workload:w1"),
        ),
        ("a performance report naming no experiment", missing),
    ] {
        // The defective report is the SECOND one: every report is checked.
        assert_refused(
            &w,
            case,
            &request(
                "exp",
                &plan_ref,
                &profile,
                &[report_doc(&good, "workload:w0"), report],
                &[],
            ),
            "performance_reports[1].axon_experiment_ref must be",
        );
    }
    attach(
        &w.s,
        &request(
            "exp",
            &plan_ref,
            &profile,
            &[
                report_doc(&good, "workload:w0"),
                report_doc(&good, "workload:w1"),
            ],
            &[],
        ),
    )
    .expect("control");
}

#[test]
fn a_request_outside_its_closed_shape_is_malformed() {
    let w = world();
    let plan_ref = register(&w, "exp", 1);
    let good = honest("exp", &plan_ref);
    let mut cases: Vec<(&str, Value)> = Vec::new();
    for field in [
        "schema",
        "experiment_id",
        "plan_ref",
        "profile",
        "performance_reports",
        "evidence_payloads",
    ] {
        let mut v = good.clone();
        v.as_object_mut().unwrap().remove(field);
        cases.push((field, v));
    }
    let mut v = good.clone();
    v["schema"] = json!("axon.loop.forge-attach-request/2");
    cases.push(("another schema", v));
    let mut v = good.clone();
    v["plan_ref"] = json!("sha256:".to_string() + &"a".repeat(63));
    cases.push(("a malformed plan_ref", v));
    let mut v = good.clone();
    v["admission_ref"] = json!(r('a'));
    cases.push(("an unknown field", v));
    let mut v = good.clone();
    v["performance_reports"] = json!({});
    cases.push(("reports that are no list", v));
    let before = snapshot(w.dir.path());
    for (case, v) in cases {
        match attach(&w.s, &v) {
            Ok(a) => panic!(
                "ATTACK: a request with {case} was attached as ledger entry {}",
                a.attachment.ledger_seq
            ),
            Err(e) => assert_eq!(e.exit_code(), 3, "{case}: {e}"),
        }
    }
    // A float anywhere in a document is outside the canonical profile.
    let text = good
        .to_string()
        .replacen("\"arms\":[]", "\"arms\":[1.5]", 1);
    assert_ne!(text, good.to_string(), "setup");
    let e = forge::parse_request(&text).unwrap_err();
    assert_eq!(e.exit_code(), 3, "{e}");
    assert_eq!(snapshot(w.dir.path()), before);
    attach(&w.s, &good).expect("control");
}

// ── duplicates and history ──────────────────────────────────────────────────

#[test]
fn an_identical_attachment_is_idempotent_and_a_different_one_appends() {
    let w = world();
    let plan_ref = register(&w, "exp", 1);
    let x = experiment_ref("exp", &plan_ref);
    let profile = profile_doc(&x, "strategy:fixed-1");
    let reports = [report_doc(&x, "workload:w1"), report_doc(&x, "workload:w2")];
    let first_req = request("exp", &plan_ref, &profile, &reports, &[]);
    let first = attach(&w.s, &first_req).unwrap();
    assert!(first.recorded_now);
    let after_first = snapshot(w.dir.path());

    // The same request again: the same entry, nothing written.
    let again = attach(&w.s, &first_req).unwrap();
    assert!(!again.recorded_now);
    assert_eq!(again.attachment, first.attachment);
    assert_eq!(snapshot(w.dir.path()), after_first);

    // The same documents, the reports listed in the other order and one of
    // them twice: the same content, so the same entry.
    let reordered = request(
        "exp",
        &plan_ref,
        &profile,
        &[reports[1].clone(), reports[0].clone(), reports[1].clone()],
        &[],
    );
    let again = attach(&w.s, &reordered).unwrap();
    assert!(!again.recorded_now);
    assert_eq!(again.attachment, first.attachment);
    assert_eq!(snapshot(w.dir.path()), after_first);

    // Different content appends: another profile, the same profile with
    // another report set, the same profile with an evidence payload.
    let other_profile = profile_doc(&x, "strategy:fixed-2");
    let second = attach(
        &w.s,
        &request("exp", &plan_ref, &other_profile, &reports, &[]),
    )
    .unwrap();
    let third = attach(
        &w.s,
        &request("exp", &plan_ref, &profile, &reports[..1], &[]),
    )
    .unwrap();
    let fourth = attach(
        &w.s,
        &request(
            "exp",
            &plan_ref,
            &profile,
            &reports,
            &[evidence_doc("candidate:tree-1")],
        ),
    )
    .unwrap();
    for (a, n) in [(&second, 1), (&third, 2), (&fourth, 3)] {
        assert!(a.recorded_now);
        assert_eq!(a.attachment.ledger_seq, first.attachment.ledger_seq + n);
    }

    // Nothing was overwritten: the first entry and every file it names are
    // the bytes they were, and `show` lists all four in ledger order.
    let now = snapshot(w.dir.path());
    for (path, bytes) in &after_first {
        let name = path.file_name().unwrap().to_string_lossy();
        if name == "ledger.jsonl" {
            assert!(now[path].starts_with(bytes), "the ledger only grew");
        } else if name != "ledger.head" {
            assert_eq!(&now[path], bytes, "{}", path.display());
        }
    }
    let shown = forge::show(&w.s, "exp").unwrap();
    let seqs: Vec<u64> = shown.attachments.iter().map(|a| a.ledger_seq).collect();
    assert_eq!(
        seqs,
        (0..4)
            .map(|n| first.attachment.ledger_seq + n)
            .collect::<Vec<_>>()
    );
    assert_eq!(shown.attachments[0].profile.document, profile);
    assert_eq!(shown.attachments[1].profile.document, other_profile);
    assert_eq!(shown.attachments[2].performance_reports.len(), 1);
    assert_eq!(shown.attachments[3].evidence_payloads.len(), 1);

    // An attachment of one experiment is not a duplicate for another.
    let plan_b = register(&w, "exp-b", 1);
    let b = attach(&w.s, &honest("exp-b", &plan_b)).unwrap();
    assert!(b.recorded_now);
    assert_eq!(forge::show(&w.s, "exp-b").unwrap().attachments.len(), 1);
    assert_eq!(forge::show(&w.s, "exp").unwrap().attachments.len(), 4);
}

#[test]
fn an_attachment_stays_with_the_plan_it_named_when_the_plan_is_replaced() {
    let w = world();
    let first = register(&w, "exp", 1);
    let a = attach(&w.s, &honest("exp", &first)).unwrap();
    // An attachment freezes nothing: the unfrozen plan is still replaceable.
    let second = register(&w, "exp", 2);
    assert_ne!(first, second);
    let shown = forge::show(&w.s, "exp").unwrap();
    assert_eq!(shown.plan_ref, second, "the experiment's current plan");
    assert_eq!(shown.attachments.len(), 1);
    assert_eq!(
        shown.attachments[0].plan_ref, first,
        "the attachment still names the plan it was made for"
    );
    assert_eq!(shown.attachments[0].ledger_seq, a.attachment.ledger_seq);
    // The old request is no duplicate to wave through: its plan is stale.
    assert_refused(
        &w,
        "a repeated attachment whose plan was replaced",
        &honest("exp", &first),
        "is not the current plan of experiment exp",
    );
    let b = attach(&w.s, &honest("exp", &second)).unwrap();
    assert!(b.recorded_now);
    assert_eq!(forge::show(&w.s, "exp").unwrap().attachments.len(), 2);
}

// ── no authority ────────────────────────────────────────────────────────────

/// Everything the loop decides from, for one experiment and its scope.
fn authority_state(w: &World, id: &str) -> Value {
    // Each call below takes the store lock; the ledger reads come last and
    // hold it alone.
    let mut state = json!({
        "plan": serde_json::to_value(plan::show(&w.s, id).unwrap()).unwrap(),
        "ready": plan::ready(&w.s, id).map(|f| serde_json::to_value(&f).unwrap())
            .map_err(|e| e.to_string()),
        "pointer": pointer::load(&w.s, &scope()).unwrap(),
        "resolve_pin": pointer::resolve(&w.s, &scope()).unwrap().pin,
        "revocations": pointer::revocations(&w.s, &scope()).unwrap(),
    });
    // `resolve` stamps its pin with the wall clock: not a state of the store.
    state["resolve_pin"]
        .as_object_mut()
        .unwrap()
        .remove("pinned_at_ms")
        .expect("the pin's clock");
    let tx = axon_loop::ledger::Tx::begin(&w.s).unwrap();
    state["assignment"] = json!(tx.assignment_of(id));
    state["evaluations"] = json!(tx.evaluations_of(id));
    state["admissions"] = json!(tx.admissions_of(id));
    state["hypotheses"] = json!(tx.hypotheses(&scope(), None).len());
    state
}

#[test]
fn attaching_changes_no_plan_freeze_assignment_evaluation_or_pointer_state() {
    let w = world();
    // Unfrozen: the plan stays registered and unfrozen.
    register_tasks(&w.s, 2);
    let plan_ref = register(&w, "exp", 1);
    let before = authority_state(&w, "exp");
    assert_eq!(before["plan"]["frozen_ref"], Value::Null);
    attach(&w.s, &honest("exp", &plan_ref)).unwrap();
    assert_eq!(authority_state(&w, "exp"), before);

    // Frozen, evaluated and admitted: an attachment is still accepted (the
    // frozen plan's digest is the experiment's current plan) and moves nothing.
    assert_eq!(plan::freeze(&w.s, "exp").unwrap(), plan_ref);
    let frozen = authority_state(&w, "exp");
    assert_eq!(frozen["plan"]["frozen_ref"], json!(plan_ref));
    let x = experiment_ref("exp", &plan_ref);
    attach(
        &w.s,
        &request("exp", &plan_ref, &profile_doc(&x, "after-freeze"), &[], &[]),
    )
    .unwrap();
    assert_eq!(authority_state(&w, "exp"), frozen);

    let specs = pair(&w.inc, &w.cand, 2, 2, 2, Some(100), Some(50));
    let (_, e) = evaluate(
        &w.s,
        &evl_request("exp", &w.inc, &w.cand, &specs, &EvlOpts::default()),
    )
    .unwrap();
    let (rec, adm) = admit(&w.s, "exp", &e, ADMITTER, false).unwrap();
    assert_eq!(rec.decision, Decision::Accept, "{:?}", rec.reasons);
    let decided = authority_state(&w, "exp");
    attach(
        &w.s,
        &request(
            "exp",
            &plan_ref,
            &profile_doc(&x, "after-admission"),
            &[],
            &[],
        ),
    )
    .unwrap();
    assert_eq!(authority_state(&w, "exp"), decided);
    // The admission derived again is the same record, and no attachment is an
    // admission: the experiment has exactly the one it had.
    let (again, adm_again) = admit(&w.s, "exp", &e, ADMITTER, false).unwrap();
    assert_eq!((again, adm_again), (rec, adm));
    assert_eq!(forge::show(&w.s, "exp").unwrap().attachments.len(), 3);
}

fn copy_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        let dst = to.join(e.file_name());
        if e.file_type().unwrap().is_dir() {
            copy_tree(&e.path(), &dst);
        } else {
            std::fs::copy(e.path(), &dst).unwrap();
        }
    }
}

/// ONE evaluated experiment, admitted in two copies of the same store: one
/// untouched, one holding attachments. The admission record has no clock in
/// it, so "decides identically" is byte equality of the record and its ref.
#[test]
fn admission_decides_identically_with_and_without_an_attachment() {
    for (cand_pass, want) in [(2, Decision::Accept), (0, Decision::Reject)] {
        let w = world();
        let plan_ref = freeze_plan(&w.s, "exp", &w.inc_ref, &w.cand_ref, |_| {}).unwrap();
        let specs = pair(&w.inc, &w.cand, 2, 2, cand_pass, Some(100), Some(50));
        let (_, e) = evaluate(
            &w.s,
            &evl_request("exp", &w.inc, &w.cand, &specs, &EvlOpts::default()),
        )
        .unwrap();

        let twin_dir = tempfile::tempdir().unwrap();
        copy_tree(w.dir.path(), twin_dir.path());
        let twin = Store::open_dir_keyed(twin_dir.path(), None).unwrap();
        // The twin's attachment contradicts the evaluation as loudly as a
        // Forge document can: it must weigh nothing.
        let x = experiment_ref("exp", &plan_ref);
        let mut report = report_doc(&x, "workload:w1");
        report["recommendation"] = json!(if want == Decision::Accept {
            "reject_candidate"
        } else {
            "adopt_candidate"
        });
        let a = forge::attach(
            &twin,
            &forge::parse_request(
                &request(
                    "exp",
                    &plan_ref,
                    &profile_doc(&x, "strategy:fixed-1"),
                    &[report],
                    &[evidence_doc("candidate:tree-1")],
                )
                .to_string(),
            )
            .unwrap(),
        )
        .unwrap();
        assert!(a.recorded_now);

        let (plain, plain_ref) = admit(&w.s, "exp", &e, ADMITTER, false).unwrap();
        let (with, with_ref) = admit(&twin, "exp", &e, ADMITTER, false).unwrap();
        assert_eq!(plain.decision, want, "{:?}", plain.reasons);
        if with != plain || with_ref != plain_ref {
            panic!(
                "ATTACK: an attachment changed the admission: {:?} {:?} without, {:?} {:?} with",
                plain.decision, plain.reasons, with.decision, with.reasons
            );
        }
        assert_eq!(
            std::fs::read(w.s.cas_path("admissions", &plain_ref).unwrap()).unwrap(),
            std::fs::read(twin.cas_path("admissions", &with_ref).unwrap()).unwrap()
        );
    }
}

/// The same flow run twice from nothing, one run attaching at EVERY stage
/// (before the freeze, after it, after the evaluation). Ledger sequence
/// numbers differ between the runs, and so do the episode documents (each
/// carries its run's clock), so the comparison is of what admission decided
/// and the facts it decided from: per arm the counts and every trial's
/// outcome and reason.
#[test]
fn an_attachment_at_any_stage_leaves_the_decision_and_its_facts_unchanged() {
    let decide = |attach_at_each_stage: bool| {
        let w = world();
        register_tasks(&w.s, 2);
        let plan_ref = register(&w, "exp", 1);
        let x = experiment_ref("exp", &plan_ref);
        let stage = |name: &str| {
            if attach_at_each_stage {
                let a = attach(
                    &w.s,
                    &request(
                        "exp",
                        &plan_ref,
                        &profile_doc(&x, name),
                        &[report_doc(&x, name)],
                        &[],
                    ),
                )
                .unwrap();
                assert!(a.recorded_now);
            }
        };
        stage("before-freeze");
        assert_eq!(plan::freeze(&w.s, "exp").unwrap(), plan_ref);
        stage("after-freeze");
        let specs = pair(&w.inc, &w.cand, 2, 2, 2, Some(100), Some(50));
        let (eval, e) = evaluate(
            &w.s,
            &evl_request("exp", &w.inc, &w.cand, &specs, &EvlOpts::default()),
        )
        .unwrap();
        stage("after-evaluation");
        let (rec, _) = admit(&w.s, "exp", &e, ADMITTER, false).unwrap();
        (
            rec.decision,
            rec.reasons.clone(),
            rec.plan_ref.clone(),
            rec.target_policy_ref.clone(),
            rec.candidate.clone(),
            rec.incumbent.clone(),
            rec.evaluated_at_epoch,
            eval.arms
                .iter()
                .map(|a| {
                    (
                        a.policy_ref.clone(),
                        (a.assigned, a.verified_pass, a.fail, a.unknown, a.missing),
                        a.trials
                            .iter()
                            .map(|t| {
                                (
                                    t.task_id.clone(),
                                    t.trial_id.clone(),
                                    t.outcome,
                                    t.reason.clone(),
                                )
                            })
                            .collect::<Vec<_>>(),
                    )
                })
                .collect::<Vec<_>>(),
        )
    };
    let without = decide(false);
    let with = decide(true);
    assert_eq!(without.0, Decision::Accept, "{:?}", without.1);
    assert_eq!(with, without);
}

/// The modules that decide never name the attachment: it is a record only
/// `forge` and the ledger's own accessor read.
#[test]
fn no_deciding_module_reads_the_attachment() {
    for (name, text) in [
        ("admission.rs", include_str!("../src/admission.rs")),
        ("evl.rs", include_str!("../src/evl.rs")),
        ("evo.rs", include_str!("../src/evo.rs")),
        ("intake.rs", include_str!("../src/intake.rs")),
        ("plan.rs", include_str!("../src/plan.rs")),
        ("pointer.rs", include_str!("../src/pointer.rs")),
        ("rules.rs", include_str!("../src/rules.rs")),
        ("safety.rs", include_str!("../src/safety.rs")),
        ("tasks.rs", include_str!("../src/tasks.rs")),
        ("candidates.rs", include_str!("../src/candidates.rs")),
        ("tel.rs", include_str!("../src/tel.rs")),
        ("price.rs", include_str!("../src/price.rs")),
    ] {
        for needle in [
            "ForgeAttachment",
            "forge_attachment",
            "crate::forge",
            "forge::",
        ] {
            assert!(!text.contains(needle), "{name} names {needle}");
        }
    }
    // And the module that writes it appends one event, the attachment.
    let forge = include_str!("../src/forge.rs");
    assert_eq!(forge.matches("tx.append(").count(), 1);
    assert_eq!(
        forge.matches("tx.append(Event::ForgeAttachment {").count(),
        1
    );
    assert_eq!(forge.matches("put_cas(").count(), 2, "profile, and put_all");
    assert_eq!(forge.matches("write_").count(), 0);
}

// ── authentication and fencing ──────────────────────────────────────────────

#[test]
fn the_attachment_records_the_scopes_authority_epoch_at_the_time() {
    let w = world();
    let plan_ref = register(&w, "exp", 1);
    let x = experiment_ref("exp", &plan_ref);
    let epoch = pointer::load(&w.s, &scope()).unwrap().epoch;
    assert_eq!(epoch.get(), 1, "setup: the world activated its incumbent");
    let first = attach(
        &w.s,
        &request("exp", &plan_ref, &profile_doc(&x, "one"), &[], &[]),
    )
    .unwrap();
    assert_eq!(first.attachment.authority_epoch, epoch);

    // The scope's authority moves (a pause); a later attachment says so, and
    // the earlier entry is not rewritten.
    pointer::transition(
        &w.s,
        &tparse(&transition(
            "pause-1", "pause", &w.inc_ref, None, 1, None, false,
        )),
    )
    .unwrap();
    let second = attach(
        &w.s,
        &request("exp", &plan_ref, &profile_doc(&x, "two"), &[], &[]),
    )
    .unwrap();
    assert_eq!(second.attachment.authority_epoch.get(), 2);
    // Identical content at a later epoch is still the entry already made.
    let again = attach(
        &w.s,
        &request("exp", &plan_ref, &profile_doc(&x, "one"), &[], &[]),
    )
    .unwrap();
    assert!(!again.recorded_now);
    assert_eq!(again.attachment, first.attachment);
    let epochs: Vec<u64> = forge::show(&w.s, "exp")
        .unwrap()
        .attachments
        .iter()
        .map(|a| a.authority_epoch.get())
        .collect();
    assert_eq!(epochs, [1, 2]);
}

/// Recovery: a crash between the ledger append and the head update leaves
/// the head one entry behind. The next open rolls the head forward as for
/// any entry (an attachment projects nothing), so the attachment is neither
/// lost nor made a second time.
#[test]
fn an_attachment_whose_head_update_was_lost_is_rolled_forward_once() {
    let head_seq = |root: &Path| -> u64 {
        let h: Head =
            serde_json::from_slice(&std::fs::read(root.join("ledger.head")).unwrap()).unwrap();
        h.seq
    };
    let w = world();
    let plan_ref = register(&w, "exp", 1);
    let first = attach(&w.s, &honest("exp", &plan_ref)).unwrap();
    let root = w.s.root().to_path_buf();
    let full = read_ledger(&root);
    let last = full.len() as u64;
    assert_eq!(first.attachment.ledger_seq, last);
    assert_eq!(head_seq(&root), last);

    forge_head(&root, &full[..full.len() - 1]);
    assert_eq!(head_seq(&root), last - 1, "setup: the head lags by one");
    let shown = forge::show(&w.s, "exp").unwrap();
    assert_eq!(shown.attachments.len(), 1);
    assert_eq!(shown.attachments[0].ledger_seq, last);
    assert_eq!(head_seq(&root), last, "the head was rolled forward");

    forge_head(&root, &full[..full.len() - 1]);
    let again = attach(&w.s, &honest("exp", &plan_ref)).unwrap();
    assert!(!again.recorded_now);
    assert_eq!(again.attachment, first.attachment);
    assert_eq!(read_ledger(&root), full);
    assert_eq!(head_seq(&root), last);
}

#[test]
fn in_a_keyed_store_the_attachment_is_authenticated_like_every_entry() {
    let w = world_keyed(Some(fixture_key()));
    let plan_ref = register(&w, "exp", 1);
    attach(&w.s, &honest("exp", &plan_ref)).unwrap();
    let l = attachments(w.s.root());
    assert_eq!(l.len(), 1);
    assert!(l[0].mac.is_some(), "the entry carries the ledger MAC");
    assert_eq!(forge::show(&w.s, "exp").unwrap().attachments.len(), 1);

    // A store writer without the key appends a well-chained attachment of
    // its own: the store is refused, by every verb.
    let x = experiment_ref("exp", &plan_ref);
    let planted = profile_doc(&x, "planted");
    let planted_ref = digest_value(&planted).unwrap();
    std::fs::write(
        w.s.cas_path(PROFILES, &planted_ref).unwrap(),
        canonical_bytes(&planted).unwrap(),
    )
    .unwrap();
    forged_append(
        w.s.root(),
        Event::ForgeAttachment {
            experiment_id: "exp".into(),
            scope: scope(),
            plan_ref: plan_ref.clone(),
            authority_epoch: AuthorityEpoch::new(1).unwrap(),
            profile_ref: planted_ref,
            performance_report_refs: vec![],
            evidence_payload_refs: vec![],
        },
    );
    match forge::show(&w.s, "exp") {
        Ok(v) => panic!(
            "ATTACK: an unauthenticated attachment was shown ({} entries)",
            v.attachments.len()
        ),
        Err(e) => {
            assert_eq!(e.exit_code(), 2, "{e}");
            assert!(e.to_string().contains("not authenticated"), "{e}");
        }
    }
    assert_eq!(
        attach(&w.s, &honest("exp", &plan_ref))
            .unwrap_err()
            .exit_code(),
        2
    );
    assert_eq!(pointer::load(&w.s, &scope()).unwrap_err().exit_code(), 2);
}

#[test]
fn a_stored_document_edited_or_removed_is_never_shown() {
    let w = world();
    let plan_ref = register(&w, "exp", 1);
    let a = attach(&w.s, &honest("exp", &plan_ref)).unwrap();
    forge::show(&w.s, "exp").expect("control");
    for (kind, name) in [
        (PROFILES, &a.attachment.profile_ref),
        (REPORTS, &a.attachment.performance_report_refs[0]),
        (EVIDENCE, &a.attachment.evidence_payload_refs[0]),
    ] {
        let path = w.s.cas_path(kind, name).unwrap();
        let original = std::fs::read(&path).unwrap();
        let mut doc: Value = serde_json::from_slice(&original).unwrap();
        doc["planted"] = json!(true);
        std::fs::write(&path, serde_json::to_vec(&doc).unwrap()).unwrap();
        match forge::show(&w.s, "exp") {
            Ok(_) => panic!("ATTACK: an edited {kind} document was shown under its old name"),
            Err(e) => assert!(
                e.to_string().contains("is corrupt: content digests to"),
                "{e}"
            ),
        }
        std::fs::remove_file(&path).unwrap();
        match forge::show(&w.s, "exp") {
            Ok(_) => panic!("ATTACK: a missing {kind} document was shown"),
            Err(e) => assert!(e.to_string().contains(&format!("no {kind} record")), "{e}"),
        }
        // Attaching the same content again restores the file; no new entry.
        let again = attach(&w.s, &honest("exp", &plan_ref)).unwrap();
        assert!(!again.recorded_now);
        assert_eq!(std::fs::read(&path).unwrap(), original);
        forge::show(&w.s, "exp").expect("restored");
    }
}

// ── the wire shape, and what an older binary does with it ───────────────────

#[test]
fn the_ledger_entry_has_one_closed_shape() {
    let event = Event::ForgeAttachment {
        experiment_id: "exp".into(),
        scope: scope(),
        plan_ref: r('1'),
        authority_epoch: AuthorityEpoch::new(3).unwrap(),
        profile_ref: r('2'),
        performance_report_refs: vec![r('3')],
        evidence_payload_refs: vec![],
    };
    let wire = serde_json::to_value(&event).unwrap();
    assert_eq!(
        wire,
        json!({
            "event": "forge_attachment",
            "experiment_id": "exp",
            "scope": scope(),
            "plan_ref": r('1'),
            "authority_epoch": 3,
            "profile_ref": r('2'),
            "performance_report_refs": [r('3')],
            "evidence_payload_refs": []
        })
    );
    assert_eq!(
        serde_json::from_value::<Event>(wire.clone()).unwrap(),
        event
    );
    // Closed: no field may be added, and none is optional.
    let mut extra = wire.clone();
    extra["admission_ref"] = json!(r('a'));
    assert!(serde_json::from_value::<Event>(extra).is_err());
    for field in [
        "experiment_id",
        "scope",
        "plan_ref",
        "authority_epoch",
        "profile_ref",
        "performance_report_refs",
        "evidence_payload_refs",
    ] {
        let mut v = wire.clone();
        v.as_object_mut().unwrap().remove(field);
        assert!(serde_json::from_value::<Event>(v).is_err(), "{field}");
    }
}

/// `Event` is a closed, internally tagged enum: a ledger line whose tag this
/// binary does not know makes the whole store unreadable (exit 2). That is
/// what an `axon-loop` built before FI-96 does with `forge_attachment`; the
/// same refusal is shown here with a tag this build does not know.
#[test]
fn a_store_holding_an_event_this_binary_does_not_know_is_refused() {
    let w = world();
    let plan_ref = register(&w, "exp", 1);
    attach(&w.s, &honest("exp", &plan_ref)).unwrap();
    pointer::load(&w.s, &scope()).expect("control");
    let path = w.s.root().join("ledger.jsonl");
    let text = std::fs::read_to_string(&path).unwrap();
    assert_eq!(text.matches("\"event\":\"forge_attachment\"").count(), 1);
    std::fs::write(
        &path,
        text.replace(
            "\"event\":\"forge_attachment\"",
            "\"event\":\"forge_attachment_of_a_later_build\"",
        ),
    )
    .unwrap();
    for e in [
        pointer::load(&w.s, &scope()).map(|_| ()).unwrap_err(),
        plan::show(&w.s, "exp").map(|_| ()).unwrap_err(),
        forge::show(&w.s, "exp").map(|_| ()).unwrap_err(),
    ] {
        assert_eq!(e.exit_code(), 2, "{e}");
        assert!(e.to_string().contains("unknown variant"), "{e}");
    }
}

/// The three directories of attached documents only ever hold
/// ledger-dependent state (a document is stored after its experiment's
/// registration was read from the ledger). Each refuses on its own when the
/// ledger, its head and its anchor are gone, as `plans/` does: a store is
/// never reissued a history around documents an earlier history attached.
/// The directory names are spelled here, not taken from the crate: a
/// document stored anywhere else is in a directory this check does not guard.
#[test]
fn each_attachment_directory_refuses_a_deleted_history_on_its_own() {
    const ALL: [&str; 14] = [
        "plans",
        "admissions",
        "evaluations",
        "baselines",
        "scopes",
        "episodes",
        "contexts",
        "candidate-sets",
        "task-manifests",
        "forge-primitives",
        "cortex-loop-receipts",
        PROFILES,
        REPORTS,
        EVIDENCE,
    ];
    for keep in [PROFILES, REPORTS, EVIDENCE] {
        let w = world();
        let plan_ref = register(&w, "exp", 1);
        attach(&w.s, &honest("exp", &plan_ref)).unwrap();
        let root = w.s.root().to_path_buf();
        assert!(root.join("plans").is_dir(), "setup: a registered plan");
        pointer::load(&w.s, &scope()).expect("control");
        for f in ["ledger.jsonl", "ledger.head", "ledger.anchor"] {
            std::fs::remove_file(root.join(f)).unwrap();
        }
        for d in ALL.iter().filter(|d| **d != keep) {
            let _ = std::fs::remove_dir_all(root.join(d));
        }
        match pointer::load(&w.s, &scope()) {
            Ok(_) => panic!(
                "ATTACK: a store whose ledger, head and anchor were deleted but whose {keep}/ remained reissued its history"
            ),
            Err(e) => {
                assert_eq!(e.exit_code(), 2, "{keep}: {e}");
                assert!(e.to_string().contains("ledger missing but"), "{keep}: {e}");
            }
        }
    }
}

// ── CX-33 paired evaluation intake (`forge evaluate`) ────────────────────────

fn forge_eval_request(
    id: &str,
    plan_ref: &Ref,
    recommendation: &str,
    cand_accepted: u64,
    cand_wrong: u64,
    limitations: Vec<&str>,
    evidence_class: &str,
    verification_status: &str,
    with_receipt: bool,
) -> forge::AttachRequest {
    let exp_ref = format!("{id}@{plan_ref}");
    let tasks_total = 20u64;
    let base_accepted = 15u64;
    let mut ev = json!({
        "axon_evidence_ref": r('e'),
        "kind": "oracle",
        "subject_ref": "cand:v2",
        "evidence_class": evidence_class,
        "execution_status": "SUCCESS",
        "verification_status": verification_status,
        "oracle_ref": "oracle:pinned-suite",
        "oracle_independent_of_candidate": true,
        "observations": {},
    });
    if with_receipt {
        ev["external_execution_ref"] = json!(r('f'));
    }
    forge::AttachRequest {
        schema: forge::AttachRequestSchema,
        experiment_id: id.into(),
        plan_ref: plan_ref.clone(),
        profile: json!({
            "axon_experiment_ref": exp_ref,
            "candidate_ref": "cand:v2",
            "incumbent_ref": "inc:v1",
            "mutation_class": "loop_strategy",
            "hard_invariants": ["inv:no-wrong-accept"],
            "baselines": ["direct_native"],
        }),
        performance_reports: vec![json!({
            "axon_evidence_ref": r('d'),
            "axon_experiment_ref": exp_ref,
            "candidate_ref": "cand:v2",
            "incumbent_ref": "inc:v1",
            "workload_ref": "wl:repair-20",
            "baselines": ["direct_native"],
            "arms": [
                {
                    "arm": "direct_native",
                    "tasks_total": tasks_total,
                    "verified_successes": base_accepted,
                    "accepted": base_accepted,
                    "wrong_accepted": 0,
                    "abstained": tasks_total - base_accepted,
                    "timed_out": 0,
                    "cancel_requested": 0,
                    "cancel_acknowledged": 0,
                    "metrics": {}
                },
                {
                    "arm": "cand:v2",
                    "tasks_total": tasks_total,
                    "verified_successes": cand_accepted,
                    "accepted": cand_accepted,
                    "wrong_accepted": cand_wrong,
                    "abstained": tasks_total - cand_accepted,
                    "timed_out": 0,
                    "cancel_requested": 0,
                    "cancel_acknowledged": 0,
                    "metrics": {}
                }
            ],
            "recommendation": recommendation,
            "is_admission": false,
            "measurement_limitations": limitations,
        })],
        evidence_payloads: vec![ev],
    }
}

#[test]
fn forge_evaluate_holds_research_tier_and_e2_and_submits_protected_verified_win() {
    use axon_loop::forge::{evaluate, ForgeEvaluationDecision, PreregisteredBars};

    // 1. E2-only or limitation-bearing attachment stays HOLD.
    let w_hold = world();
    let p_hold = register(&w_hold, "exp-hold", 1);
    forge::attach(
        &w_hold.s,
        &forge_eval_request("exp-hold", &p_hold, "SUBMIT", 18, 0, vec![], "E2", "PASS", false),
    )
    .unwrap();
    let res_hold = evaluate(&w_hold.s, "exp-hold", &PreregisteredBars::default()).unwrap();
    assert_eq!(res_hold.decision, ForgeEvaluationDecision::Hold);
    assert!(
        res_hold.reasons.iter().any(|r| r.contains("E3/E4/E5")),
        "{:?}",
        res_hold.reasons
    );

    // 2. Measurement limitations (e.g. mock/synthetic run) stay HOLD even with E3.
    let w_lim = world();
    let p_lim = register(&w_lim, "exp-lim", 1);
    forge::attach(
        &w_lim.s,
        &forge_eval_request(
            "exp-lim",
            &p_lim,
            "SUBMIT",
            18,
            0,
            vec!["device_ms unknown"],
            "E3",
            "PASS",
            true,
        ),
    )
    .unwrap();
    let res_lim = evaluate(&w_lim.s, "exp-lim", &PreregisteredBars::default()).unwrap();
    assert_eq!(res_lim.decision, ForgeEvaluationDecision::Hold);
    assert!(res_lim
        .reasons
        .iter()
        .any(|r| r.contains("measurement_limitations")));

    // 3. Wrong accepted > 0 or FAIL evidence yields REJECT.
    let w_rej = world();
    let p_rej = register(&w_rej, "exp-rej", 1);
    forge::attach(
        &w_rej.s,
        &forge_eval_request("exp-rej", &p_rej, "SUBMIT", 18, 1, vec![], "E3", "PASS", true),
    )
    .unwrap();
    let res_rej = evaluate(&w_rej.s, "exp-rej", &PreregisteredBars::default()).unwrap();
    assert_eq!(res_rej.decision, ForgeEvaluationDecision::Reject);
    assert!(res_rej.reasons.iter().any(|r| r.contains("wrong_accepted")));

    // 4. Protected E3 PASS with independent oracle + execution receipt + SUBMIT win -> SUBMIT_READY!
    let w_ok = world();
    let p_ok = register(&w_ok, "exp-ok", 1);
    forge::attach(
        &w_ok.s,
        &forge_eval_request("exp-ok", &p_ok, "SUBMIT", 18, 0, vec![], "E3", "PASS", true),
    )
    .unwrap();
    let bars = PreregisteredBars {
        min_tasks: 20,
        min_accepted_delta: 2,
        ..PreregisteredBars::default()
    };
    let res_ok = evaluate(&w_ok.s, "exp-ok", &bars).unwrap();
    assert_eq!(res_ok.decision, ForgeEvaluationDecision::SubmitReady);
    assert!(res_ok.reasons.is_empty(), "{:?}", res_ok.reasons);
    assert_eq!(res_ok.protected_pass_payloads, 1);
    assert_eq!(res_ok.baseline_accepted, Some(15));
    assert_eq!(res_ok.candidate_accepted, Some(18));
    assert!(res_ok.intake_ref.as_str().starts_with("cl22:"));
}

#[test]
fn cx34_live_primitive_registry_gates_on_submit_ready_and_i002() {
    use axon_loop::forge::{evaluate, PreregisteredBars};
    use axon_loop::primitives::{admit, list, show, AdmitPrimitiveSchema, PrimitiveAdmitRequest};

    let sample_manifest = |learned: bool| {
        json!({
            "schema": "forge.intel.primitive/1",
            "id": "forge.intel.compiled_clamp",
            "revision": "1",
            "kind": "deterministic_function",
            "implementations": [{
                "implementation_id": "compiled_wasm",
                "backend": "wasm",
                "artifact_digest": format!("sha256:{}", "a".repeat(64)),
                "numeric_profile": "exact_i64_wasm_mvp",
                "learned": learned
            }],
            "reference_implementation_id": "compiled_wasm"
        })
    };

    // 1. HOLD experiment (E2 only) MUST be refused CX-11 admission!
    let w_hold = world();
    let p_hold = register(&w_hold, "exp-p-hold", 1);
    forge::attach(
        &w_hold.s,
        &forge_eval_request("exp-p-hold", &p_hold, "SUBMIT", 18, 0, vec![], "E2", "PASS", false),
    )
    .unwrap();
    let ev_hold = evaluate(&w_hold.s, "exp-p-hold", &PreregisteredBars::default()).unwrap();
    let err_hold = admit(
        &w_hold.s,
        &PrimitiveAdmitRequest {
            schema: AdmitPrimitiveSchema,
            experiment_id: "exp-p-hold".into(),
            intake_ref: ev_hold.intake_ref,
            issuer_ref: OpaqueRef::new("op:admitter").unwrap(),
            manifest: sample_manifest(false),
            artifact_uri: Some("file:///tmp/module.wasm".into()),
        },
    )
    .unwrap_err();
    assert!(err_hold.to_string().contains("not SUBMIT_READY"), "{err_hold}");

    // 2. Protected E3 SUBMIT_READY experiment refuses `learned: true` (I002), then admits `learned: false`!
    let w_ok = world();
    let p_ok = register(&w_ok, "exp-p-ok", 1);
    forge::attach(
        &w_ok.s,
        &forge_eval_request("exp-p-ok", &p_ok, "SUBMIT", 18, 0, vec![], "E3", "PASS", true),
    )
    .unwrap();
    let ev_ok = evaluate(&w_ok.s, "exp-p-ok", &PreregisteredBars::default()).unwrap();

    let err_learned = admit(
        &w_ok.s,
        &PrimitiveAdmitRequest {
            schema: AdmitPrimitiveSchema,
            experiment_id: "exp-p-ok".into(),
            intake_ref: ev_ok.intake_ref.clone(),
            issuer_ref: OpaqueRef::new("op:admitter").unwrap(),
            manifest: sample_manifest(true),
            artifact_uri: None,
        },
    )
    .unwrap_err();
    assert!(err_learned.to_string().contains("learned == false"), "{err_learned}");

    let req = PrimitiveAdmitRequest {
        schema: AdmitPrimitiveSchema,
        experiment_id: "exp-p-ok".into(),
        intake_ref: ev_ok.intake_ref.clone(),
        issuer_ref: OpaqueRef::new("op:admitter").unwrap(),
        manifest: sample_manifest(false),
        artifact_uri: Some("file:///tmp/compiled_clamp.wasm".into()),
    };
    let (entry, recorded_now) = admit(&w_ok.s, &req).unwrap();
    assert!(recorded_now);
    assert_eq!(entry.capability, "forge.intel.compiled_clamp@1");

    // Idempotent repeat returns recorded_now == false with same ledger_seq.
    let (entry2, recorded2) = admit(&w_ok.s, &req).unwrap();
    assert!(!recorded2);
    assert_eq!(entry2.ledger_seq, entry.ledger_seq);

    // Live CX-34 list & show verify manifest bytes from ledger.
    let reg = list(&w_ok.s).unwrap();
    assert_eq!(reg.count, 1);
    let shown = show(&w_ok.s, "forge.intel.compiled_clamp@1").unwrap();
    assert_eq!(shown.entry.manifest_ref, entry.manifest_ref);
    assert_eq!(shown.manifest["id"], json!("forge.intel.compiled_clamp"));
}
