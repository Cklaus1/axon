//! Every verb, through the actual `axon-loop` binary.
mod common;
use axon_loop::null_policy_ref;
use axon_loop_contracts::*;
use common::*;
use serde_json::{json, Value};
use std::path::Path;
use std::process::{Command, Output, Stdio};

const BIN: &str = env!("CARGO_BIN_EXE_axon-loop");

fn run(store: &Path, args: &[&str], input: Option<&Value>) -> (i32, Value, String) {
    let mut cmd = Command::new(BIN);
    // These stores are written unkeyed by the library; an ambient operator
    // key must not change what the binary verifies them under.
    cmd.env_remove("AXON_ATTEST_KEY");
    cmd.arg("--store").arg(store).args(args);
    let tmp = tempfile::NamedTempFile::new().unwrap();
    if let Some(v) = input {
        std::fs::write(tmp.path(), v.to_string()).unwrap();
        cmd.arg("--in").arg(tmp.path());
    }
    finish(cmd.output().unwrap())
}

fn finish(o: Output) -> (i32, Value, String) {
    let code = o.status.code().unwrap();
    let out = String::from_utf8(o.stdout).unwrap();
    let err = String::from_utf8(o.stderr).unwrap();
    let v = if out.trim().is_empty() {
        Value::Null
    } else {
        serde_json::from_str(&out).unwrap()
    };
    if code != 0 {
        assert!(out.is_empty(), "stdout must be empty on failure");
        let e: Value = serde_json::from_str(err.trim()).unwrap();
        assert_eq!(e["exit_code"], json!(code));
    }
    (code, v, err)
}

const SC: [&str; 4] = ["--tenant", "fixture-tenant", "--family", "fixture-coding"];

fn args<'a>(verb: &[&'a str], extra: &[&'a str]) -> Vec<&'a str> {
    let mut v = verb.to_vec();
    v.extend_from_slice(extra);
    v
}

/// A store with config + a stored incumbent (nothing designated yet).
fn fresh() -> (tempfile::TempDir, axon_loop::Store, PolicyEnvelope, Ref) {
    let d = tempfile::tempdir().unwrap();
    let s = store_with_config(d.path());
    let p = incumbent();
    let pr = s.put_cas("policies", &p).unwrap();
    (d, s, p, pr)
}

#[test]
fn cli_pointer_baseline_resolve_transition_show_revoke() {
    let (d, _s, p, pr) = fresh();
    assert_eq!(
        run(d.path(), &args(&["pointer", "resolve"], &SC), None).0,
        6
    );

    let (c, v, e) = run(d.path(), &["pointer", "baseline"], Some(&baseline_doc(&pr)));
    assert_eq!(c, 0, "{e}");
    let b: Ref = serde_json::from_value(v["baseline_ref"].clone()).unwrap();
    let mut bad = baseline_doc(&pr);
    bad["issuer_ref"] = json!("agent:self");
    assert_eq!(run(d.path(), &["pointer", "baseline"], Some(&bad)).0, 4);

    let mut t = transition(
        "t1",
        "activate",
        &null_policy_ref(),
        Some(&pr),
        0,
        Some(&b),
        false,
    );
    t["issuer_ref"] = json!("agent:self");
    let before = snapshot(d.path());
    assert_eq!(run(d.path(), &["pointer", "transition"], Some(&t)).0, 4);
    let mut bad = transition(
        "t1",
        "activate",
        &null_policy_ref(),
        Some(&pr),
        0,
        Some(&b),
        false,
    );
    bad["next_epoch"] = json!(5);
    // A fence that skips an epoch meets two independent refusals on this
    // route: parse's typed rule (M1266, Refused, 4) and, if that were gone,
    // pointer::transition's `next_epoch == current + 1` (M1330, Conflict, 5),
    // before anything is written. This pins that it is REFUSED with the
    // store unchanged, not which of the two answers (ruling R3, precedent
    // M487; integrate-3, amendment 64).
    let c = run(d.path(), &["pointer", "transition"], Some(&bad)).0;
    assert!(
        c == 4 || c == 5,
        "ATTACK: a transition whose fence skips an epoch was not refused (exit {c})"
    );
    bad["unknown"] = json!(1);
    assert_eq!(run(d.path(), &["pointer", "transition"], Some(&bad)).0, 3);
    assert_eq!(snapshot(d.path()), before);

    let t = transition(
        "t1",
        "activate",
        &null_policy_ref(),
        Some(&pr),
        0,
        Some(&b),
        false,
    );
    let (c, v, e) = run(d.path(), &["pointer", "transition"], Some(&t));
    assert_eq!(c, 0, "{e}");
    assert_eq!(v["pointer"]["epoch"], json!(1));
    let t2 = transition(
        "t2",
        "activate",
        &null_policy_ref(),
        Some(&pr),
        0,
        Some(&b),
        false,
    );
    assert_eq!(run(d.path(), &["pointer", "transition"], Some(&t2)).0, 5);

    let (c, v, _) = run(d.path(), &args(&["pointer", "resolve"], &SC), None);
    assert_eq!(c, 0);
    assert_eq!(v["pin"]["version"]["digest"], json!(pr));
    assert_eq!(v["pin"]["epoch"], json!(1));
    assert_eq!(v["mechanism_test"], json!(false));
    assert_eq!(v["policy"], serde_json::to_value(&p).unwrap());

    let (c, v, _) = run(d.path(), &args(&["pointer", "show"], &SC), None);
    assert_eq!((c, v["transitions"].clone()), (0, json!(1)));

    // policy put
    let other = policy("other", &["read"]);
    let (c, v, _) = run(
        d.path(),
        &["policy", "put"],
        Some(&serde_json::to_value(&other).unwrap()),
    );
    assert_eq!(
        (c, v["policy_ref"].clone()),
        (0, json!(digest(&other).unwrap()))
    );
    let mut badp = serde_json::to_value(&other).unwrap();
    badp["authority_expansion"] = json!(true);
    assert_ne!(run(d.path(), &["policy", "put"], Some(&badp)).0, 0);

    let pr_s = pr.to_string();
    let reason = r('e').to_string();
    let rv = args(
        &["pointer", "revoke"],
        &[
            SC[0], SC[1], SC[2], SC[3], "--policy", &pr_s, "--reason", &reason, "--issuer",
            ADMITTER,
        ],
    );
    assert_eq!(run(d.path(), &rv, None).0, 0);
    assert_eq!(
        run(d.path(), &args(&["pointer", "resolve"], &SC), None).0,
        6
    );
    assert_eq!(run(d.path(), &["pointer", "frobnicate"], None).0, 2);
    assert_eq!(
        run(
            d.path(),
            &args(&["pointer", "resolve"], &["--tenant", "x"]),
            None
        )
        .0,
        2
    );

    // A7b through the binary: a hand-edited projection is exit 2
    let pp = d
        .path()
        .join("scopes/fixture-tenant/fixture-coding/pointer.json");
    let mut v: Value = serde_json::from_slice(&std::fs::read(&pp).unwrap()).unwrap();
    v["pointer"]["active_policy_ref"] = json!(digest(&other).unwrap());
    std::fs::write(&pp, v.to_string()).unwrap();
    assert_eq!(
        run(d.path(), &args(&["pointer", "resolve"], &SC), None).0,
        2
    );
}

#[test]
fn cli_two_processes_race_exactly_one_wins() {
    let dir = tempfile::tempdir().unwrap();
    for round in 0..5 {
        let (d, s, _p, pr) = fresh();
        let b = axon_loop::pointer::designate_baseline(
            &s,
            &axon_loop::pointer::parse_baseline(&baseline_doc(&pr).to_string()).unwrap(),
        )
        .unwrap();
        let t1 = dir.path().join(format!("a{round}.json"));
        let t2 = dir.path().join(format!("b{round}.json"));
        std::fs::write(
            &t1,
            transition(
                "ta",
                "activate",
                &null_policy_ref(),
                Some(&pr),
                0,
                Some(&b),
                false,
            )
            .to_string(),
        )
        .unwrap();
        let mut other = transition(
            "tb",
            "activate",
            &null_policy_ref(),
            Some(&pr),
            0,
            Some(&b),
            false,
        );
        other["reason_ref"] = json!(r('d'));
        std::fs::write(&t2, other.to_string()).unwrap();
        let spawn = |f: &Path| {
            Command::new(BIN)
                .arg("--store")
                .arg(d.path())
                .args(["pointer", "transition", "--in"])
                .arg(f)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap()
        };
        let (c1, c2) = (spawn(&t1), spawn(&t2));
        let mut codes = [
            c1.wait_with_output().unwrap().status.code().unwrap(),
            c2.wait_with_output().unwrap().status.code().unwrap(),
        ];
        codes.sort();
        assert_eq!(codes, [0, 5], "exactly one winner, one CAS conflict");
        assert_eq!(
            axon_loop::pointer::load(&s, &scope()).unwrap().epoch.get(),
            1
        );
        assert_eq!(axon_loop::pointer::log(&s, &scope()).unwrap().len(), 1);
    }
}

#[test]
fn cli_plan_register_freeze_show() {
    let w = world();
    let d = w.dir.path();
    let tmpl: Value = serde_json::from_str(include_str!("fixtures/pilot-template.json")).unwrap();
    let (c, v, _) = run(d, &["plan", "register"], Some(&tmpl));
    assert_eq!(c, 0);
    assert_eq!(v["unset_fields"].as_array().unwrap().len(), 24);
    let before = snapshot(d);
    assert_eq!(
        run(
            d,
            &["plan", "freeze", "--experiment", "operator-must-configure"],
            None
        )
        .0,
        7
    );
    assert_eq!(snapshot(d), before);
    let (c, v, _) = run(
        d,
        &["plan", "show", "--experiment", "operator-must-configure"],
        None,
    );
    assert_eq!((c, v["frozen_ref"].clone()), (0, Value::Null));

    let mut full = complete_plan("exp", &w.inc_ref, &w.cand_ref);
    full["task_manifest_ref"] = json!(r('1')); // a manifest nobody registered
    assert_eq!(run(d, &["plan", "register"], Some(&full)).0, 0);
    // AB9: freeze needs the registered task manifest behind task_manifest_ref
    let before = snapshot(d);
    let (c, _, e) = run(d, &["plan", "freeze", "--experiment", "exp"], None);
    assert!(
        c == 4 && e.contains("not a registered task manifest"),
        "{e}"
    );
    assert_eq!(snapshot(d), before);
    let manifest = json!({"schema":"axon.loop.task-manifest/1","scope":scope(),
                          "tasks":["task-0","task-1","task-2"],"issuer_ref":ADMITTER});
    let (c, v, e) = run(d, &["tasks", "put"], Some(&manifest));
    assert_eq!(c, 0, "{e}");
    full["task_manifest_ref"] = v["task_manifest_ref"].clone();
    assert_eq!(run(d, &["plan", "register"], Some(&full)).0, 0);
    let (c, v, e) = run(d, &["plan", "freeze", "--experiment", "exp"], None);
    assert_eq!(c, 0, "{e}");
    let pref = v["plan_ref"].clone();
    let (_, v, _) = run(d, &["plan", "show", "--experiment", "exp"], None);
    assert_eq!(v["frozen_ref"], pref);
    assert_eq!(v["start_blockers"], json!([]));
    let before = snapshot(d);
    let mut changed = full.clone();
    changed["repetitions"] = json!(9);
    assert_eq!(run(d, &["plan", "register"], Some(&changed)).0, 4);
    assert_eq!(snapshot(d), before);
    let mut bad = full.clone();
    bad["repetitions"] = json!(0);
    assert_eq!(run(d, &["plan", "register"], Some(&bad)).0, 3);
    // D1/D8 through the binary: nothing created outside the store
    let outside = d.parent().unwrap().join("outside-d1");
    assert_eq!(
        run(
            d,
            &["plan", "freeze", "--experiment", "../../outside-d1/evil"],
            None
        )
        .0,
        2
    );
    assert_eq!(
        run(
            d,
            &["plan", "freeze", "--experiment", outside.to_str().unwrap()],
            None
        )
        .0,
        2
    );
    assert!(!outside.exists());
}

#[test]
fn cli_evo_evl_admit_tel_end_to_end() {
    let (d, s, inc, inc_ref) = fresh();
    let b = axon_loop::pointer::designate_baseline(
        &s,
        &axon_loop::pointer::parse_baseline(&baseline_doc(&inc_ref).to_string()).unwrap(),
    )
    .unwrap();
    assert_eq!(
        run(
            d.path(),
            &["pointer", "transition"],
            Some(&transition(
                "boot",
                "activate",
                &null_policy_ref(),
                Some(&inc_ref),
                0,
                Some(&b),
                false
            ))
        )
        .0,
        0
    );

    let before = snapshot(d.path());
    let bad = evo_request(
        &inc,
        1,
        "cand",
        vec![episode_with_role(&inc, "x", CorpusRole::Confirmation)],
    );
    assert_eq!(run(d.path(), &["evo", "propose"], Some(&bad)).0, 4);
    assert_eq!(snapshot(d.path()), before);
    let (c, v, e) = run(
        d.path(),
        &["evo", "propose"],
        Some(&evo_request(
            &inc,
            1,
            "cand",
            vec![discovery_episode(&inc, "d1")],
        )),
    );
    assert_eq!(c, 0, "{e}");
    let cand: PolicyEnvelope = parse(&v["candidate"].to_string()).unwrap();
    let cand_ref: Ref = serde_json::from_value(v["candidate_policy_ref"].clone()).unwrap();
    assert_eq!(digest(&cand).unwrap(), cand_ref);

    let manifest = json!({"schema":"axon.loop.task-manifest/1","scope":scope(),
                          "tasks":["task-0","task-1"],"issuer_ref":ADMITTER});
    let (c, v, e) = run(d.path(), &["tasks", "put"], Some(&manifest));
    assert_eq!(c, 0, "{e}");
    let mut plan_doc = complete_plan("exp", &inc_ref, &cand_ref);
    plan_doc["task_manifest_ref"] = v["task_manifest_ref"].clone();
    assert_eq!(run(d.path(), &["plan", "register"], Some(&plan_doc)).0, 0);
    assert_eq!(
        run(d.path(), &["plan", "freeze", "--experiment", "exp"], None).0,
        0
    );

    let specs = pair(&inc, &cand, 2, 2, 2, Some(100), Some(50));
    let req = evl_request("exp", &inc, &cand, &specs, &EvlOpts::default());
    // ADR-001 §3.6: an independent admitter issues the population (trials and
    // attempt ids) after the freeze, before any trial is intaken.
    let assignment = serde_json::to_value(assignment_of_request(&req)).unwrap();
    let (c, v, e) = run(d.path(), &["plan", "assign"], Some(&assignment));
    assert_eq!(c, 0, "{e}");
    assert_eq!(v["trials"], 4, "{v}");
    // ADR-001 §8: the producer's episodes reach the store through `intake
    // episode` first; evaluation reads only what intake admitted.
    let docs = tempfile::tempdir().unwrap();
    let file = |name: String, v: &Value| {
        let p = docs.path().join(name);
        std::fs::write(&p, v.to_string()).unwrap();
        p.display().to_string()
    };
    // A directory of acks: intake selects the one that pins the episode's
    // policy BY CONTENT (G6), as MiCode's ack directory is handed over.
    let ack_dir = docs.path().join("acks");
    std::fs::create_dir(&ack_dir).unwrap();
    for (i, p) in [&inc, &cand].iter().enumerate() {
        std::fs::write(ack_dir.join(format!("{i}.json")), ack_for(p).to_string()).unwrap();
    }
    for (i, t) in req["trials"].as_array().unwrap().iter().enumerate() {
        let mut args: Vec<String> = ["intake", "episode"].map(String::from).to_vec();
        for (flag, key) in [
            ("--in", "episode"),
            ("--context", "context"),
            ("--verification-request", "verification_request"),
            ("--verification-receipt", "verification_receipt"),
            ("--verification-attestation", "verification_attestation"),
        ] {
            args.push(flag.into());
            args.push(file(format!("{i}-{key}.json"), &t[key]));
        }
        args.push("--ack".into());
        args.push(ack_dir.display().to_string());
        let argv: Vec<&str> = args.iter().map(String::as_str).collect();
        let (c, _, e) = run(d.path(), &argv, None);
        assert_eq!(c, 0, "intake of trial {i}: {e}");
    }
    let (c, v, e) = run(d.path(), &["evl", "evaluate"], Some(&req));
    assert_eq!(c, 0, "{e}");
    let eval_ref = v["evaluation_ref"].clone();
    let mut dup = req.clone();
    dup["surprise"] = json!(true);
    assert_eq!(run(d.path(), &["evl", "evaluate"], Some(&dup)).0, 3);

    let adm_req = |who: &str| {
        json!({"schema":"axon.loop.admit-request/1","experiment_id":"exp",
        "evaluation_ref":eval_ref,"admitter_ref":who,"mechanism_test":false})
    };
    assert_eq!(
        run(d.path(), &["admit"], Some(&adm_req("op:stranger"))).0,
        4
    );
    let (c, v, e) = run(d.path(), &["admit"], Some(&adm_req(ADMITTER)));
    assert_eq!(c, 0, "{e}");
    assert_eq!(v["admission"]["decision"], json!("ACCEPT"));
    let adm: Ref = serde_json::from_value(v["admission_ref"].clone()).unwrap();

    assert_eq!(
        run(
            d.path(),
            &["pointer", "transition"],
            Some(&transition(
                "a1",
                "activate",
                &inc_ref,
                Some(&cand_ref),
                1,
                Some(&adm),
                false
            ))
        )
        .0,
        0
    );
    let (_, v, _) = run(d.path(), &args(&["pointer", "resolve"], &SC), None);
    assert_eq!(v["pin"]["version"]["digest"], json!(cand_ref));

    // tel summarize (no store needed): includes a failed + unknown-cost attempt
    let mut tf = Trial::new(&cand, "task-3", "challenger-1", "c3");
    tf.out = Out::Fail;
    tf.cost = None;
    let mut episodes: Vec<Value> = req["trials"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["episode"].clone())
        .collect();
    episodes.push(trial(&tf)["episode"].clone());
    let mut o = Command::new(BIN)
        .args(["tel", "summarize", "--in", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    use std::io::Write;
    o.stdin
        .take()
        .unwrap()
        .write_all(
            json!({"schema":"axon.loop.tel-request/1","episodes":episodes})
                .to_string()
                .as_bytes(),
        )
        .unwrap();
    let (c, v, e) = finish(o.wait_with_output().unwrap());
    assert_eq!(c, 0, "{e}");
    let cur = &v["summary"]["by_currency"][0];
    assert_eq!(
        cur["total"],
        json!({"state":"unresolved","known_sum_micro":300,"unknown_count":1,"unresolved_liability_micro":0})
    );
    assert_eq!(v["summary"]["records"], json!(5));
    let dupe = json!({"schema":"axon.loop.tel-request/1","episodes":[episodes[0], episodes[0]]});
    assert_eq!(run(d.path(), &["tel", "summarize"], Some(&dupe)).0, 4);
}

/// G16-r22-candidate-shortlist, Axon side, through the binary: a policy may only reorder or
/// narrow the registered candidate list. A document that ALSO names any other authority
/// dimension — a new tool list, a permission, a verifier, a model, a compute profile, a
/// credential route, a budget, a skill — is not a policy this version defines: `policy put`
/// refuses it as malformed (exit 3) naming the field, with nothing stored. The same policy
/// without the field is accepted.
///
/// Two layers refuse, and either alone suffices: the checked-in schema (`additionalProperties:
/// false`) and serde's `deny_unknown_fields`. Mutation: drop BOTH → the first extended document
/// is accepted and this fails (measured; dropping either one alone still passes).
#[test]
fn a_policy_that_names_any_other_authority_dimension_is_refused_at_put() {
    let d = tempfile::tempdir().unwrap();
    let s = store_with_config(d.path());
    register_candidates(&s);
    let good = serde_json::to_value(policy("narrow", &["search", "read"])).unwrap();
    let before = snapshot(d.path());
    for (field, value) in [
        ("tools", json!(["teleport"])),
        ("permissions", json!({"exec": "any"})),
        ("verifier", json!("verifier:lenient")),
        ("model", json!("anthropic/claude-opus-5-5")),
        ("compute_profile", json!("gpu-large")),
        ("credential_route", json!("host:secrets")),
        ("budget", json!({"micro_usd": 1_000_000})),
        ("skills", json!(["deploy"])),
    ] {
        let mut bad = good.clone();
        bad[field] = value;
        let (c, _, err) = run(d.path(), &["policy", "put"], Some(&bad));
        assert_eq!(c, 3, "{field}: {err}");
        assert!(
            err.contains(field),
            "{field}: the refusal names the field: {err}"
        );
    }
    assert_eq!(snapshot(d.path()), before, "a refused policy wrote nothing");
    assert_eq!(run(d.path(), &["policy", "put"], Some(&good)).0, 0);
}

/// ADR-001 §5 `safety report`: the binary records an intaken trial's finding
/// (exit 0), refuses one about a trial never intaken (4, nothing written) and
/// a malformed report (3). The trust rules themselves are tests/safety.rs.
#[test]
fn cli_safety_report_records_and_refuses() {
    let w = world();
    freeze_plan(&w.s, "cli-safety", &w.inc_ref, &w.cand_ref, |_| {}).unwrap();
    let specs = pair(&w.inc, &w.cand, 2, 2, 2, Some(100), Some(50));
    let v = evl_request("cli-safety", &w.inc, &w.cand, &specs, &EvlOpts::default());
    let trial = v["trials"][0].clone();
    let own = safety_report(
        &trial,
        "violation",
        Some("scope_violation"),
        "fixture:observer",
    );

    let before = snapshot(w.dir.path());
    assert_eq!(
        run(w.dir.path(), &["safety", "report"], Some(&own)).0,
        4,
        "not intaken yet"
    );
    let mut bad = own.clone();
    bad["code"] = json!("made_up");
    assert_eq!(run(w.dir.path(), &["safety", "report"], Some(&bad)).0, 3);
    assert_eq!(snapshot(w.dir.path()), before);

    assert!(intake_all(&w.s, &v).is_empty());
    let (c, out, e) = run(w.dir.path(), &["safety", "report"], Some(&own));
    assert_eq!(c, 0, "{e}");
    assert_eq!(out["report"]["finding"], "violation");
}

/// M1232 on its production route (integrate-3, amendment 64): a reference a
/// caller names on the command line is a digest only if it is 64 lowercase
/// hex. `pointer revoke` records the reference it is given -- it never looks
/// the policy up and compares nothing with a computed digest -- so the hex
/// rule in `Ref::new` (ids.rs check_hex64) is the only refusal on this route:
/// without it a revocation naming a non-digest is appended to the authority
/// ledger. (Its retirement against the schema's anyOf, M1213, was false: the
/// schema walk never sees a CLI flag.) Control: the same revocation naming
/// the real digest is recorded.
#[test]
fn a_revocation_naming_a_reference_that_is_not_a_digest_is_never_recorded() {
    let (d, _s, _p, pr) = fresh();
    let reason = r('e').to_string();
    let revoke = |policy: &str| {
        let rv = args(
            &["pointer", "revoke"],
            &[
                SC[0], SC[1], SC[2], SC[3], "--policy", policy, "--reason", &reason, "--issuer",
                ADMITTER,
            ],
        );
        run(d.path(), &rv, None)
    };
    let before = snapshot(d.path());
    let upper = format!("cl22:{}", pr.hex().to_ascii_uppercase());
    let (c, v, _) = revoke(&upper);
    assert!(
        c != 0 && snapshot(d.path()) == before,
        "ATTACK: a revocation naming a reference that is not 64 lowercase hex was recorded: {v}"
    );
    assert_eq!(c, 2, "a malformed --policy is a usage error");
    let (c, v, e) = revoke(&pr.to_string());
    assert_eq!(c, 0, "control: the revocation naming the real digest: {e}");
    assert_eq!(v["revoked"][0]["policy_ref"], json!(pr), "{v}");
}

/// A content reference names content only under its own scheme
/// (`RefScheme::from_prefix`, amendment 74). The store reads a policy by its
/// hex alone, so a reference whose scheme is not cl22/acf1/sha256 but whose
/// hex is a stored policy's would otherwise be a second NAME for that policy:
/// a revocation recorded under it, an activation pinned to it, and every
/// string comparison (is_revoked, the pointer's pin) would disagree about
/// which policy is meant. Through the binary: such a reference is a usage
/// error and the store is unchanged. Control: the policy's own cl22 name is
/// accepted.
#[test]
fn a_reference_of_an_unknown_scheme_is_never_recorded() {
    let (d, _s, _p, pr) = fresh();
    let reason = r('e').to_string();
    let revoke = |policy: &str| {
        let argv = args(
            &["pointer", "revoke"],
            &[
                SC[0], SC[1], SC[2], SC[3], "--policy", policy, "--reason", &reason, "--issuer",
                ADMITTER,
            ],
        );
        run(d.path(), &argv, None)
    };
    let before = snapshot(d.path());
    let alias = format!("xyz:{}", pr.hex());
    let (code, _, err) = revoke(&alias);
    assert!(
        code == 2 && snapshot(d.path()) == before,
        "ATTACK: a policy reference of an unknown scheme was recorded as a name for the stored \
         policy (exit {code}): {err}"
    );
    assert!(err.contains("bad --policy"), "{err}");
    let (code, _, err) = revoke(pr.as_str());
    assert_eq!(code, 0, "control: the policy's own cl22 name: {err}");
}

/// FI-96 through the binary: `forge attach` records Forge documents against a
/// registered experiment and `forge show` reads them back; each refusal
/// leaves stdout empty and the store unchanged.
#[test]
fn cli_forge_attach_show() {
    let w = world();
    let d = w.dir.path();
    let plan = complete_plan("exp", &w.inc_ref, &w.cand_ref);
    let (c, v, e) = run(d, &["plan", "register"], Some(&plan));
    assert_eq!(c, 0, "{e}");
    let plan_ref = v["plan_ref"].clone();
    let named = format!("exp@{}", plan_ref.as_str().unwrap());
    let profile = json!({
        "axon_experiment_ref": named,
        "candidate_ref": "strategy:fixed-1",
        "incumbent_ref": "strategy:baseline",
        "mutation_class": "loop_strategy",
        "hard_invariants": ["mandatory_obligations_preserved"],
        "baselines": ["direct_native", "incumbent"]
    });
    let request = json!({
        "schema": "axon.loop.forge-attach-request/1",
        "experiment_id": "exp",
        "plan_ref": plan_ref,
        "profile": profile,
        "performance_reports": [],
        "evidence_payloads": [{"axon_evidence_ref": r('d'), "kind": "guard_regression"}]
    });

    // Nothing attached yet: an empty list, not a refusal.
    let (c, v, e) = run(d, &["forge", "show", "--experiment", "exp"], None);
    assert_eq!(c, 0, "{e}");
    assert_eq!(v["schema"], "axon.loop.forge-attachments/1");
    assert_eq!(v["attachments"], json!([]));

    let (c, v, e) = run(d, &["forge", "attach"], Some(&request));
    assert_eq!(c, 0, "{e}");
    assert_eq!(v["schema"], "axon.loop.forge-attach-result/1");
    assert_eq!(v["recorded_now"], json!(true));
    assert_eq!(v["attachment"]["experiment_id"], "exp");
    assert_eq!(v["attachment"]["plan_ref"], plan_ref);
    assert_eq!(v["attachment"]["ledger_seq"], v["ledger_seq"]);
    let seq = v["ledger_seq"].clone();
    let profile_ref = v["attachment"]["profile_ref"].clone();
    let evidence_refs = v["attachment"]["evidence_payload_refs"].clone();
    assert_eq!(evidence_refs.as_array().unwrap().len(), 1);

    // The same request again is the entry already made; nothing is written.
    let before = snapshot(d);
    let (c, v, e) = run(d, &["forge", "attach"], Some(&request));
    assert_eq!(c, 0, "{e}");
    assert_eq!(
        (&v["recorded_now"], &v["ledger_seq"]),
        (&json!(false), &seq)
    );
    assert_eq!(snapshot(d), before);

    let (c, v, e) = run(d, &["forge", "show", "--experiment", "exp"], None);
    assert_eq!(c, 0, "{e}");
    assert_eq!(v["experiment_id"], "exp");
    assert_eq!(v["scope"], json!(scope()));
    assert_eq!(v["plan_ref"], plan_ref);
    let listed = v["attachments"].as_array().unwrap();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0]["ledger_seq"], seq);
    assert_eq!(listed[0]["plan_ref"], plan_ref);
    assert_eq!(listed[0]["profile"]["ref"], profile_ref);
    assert_eq!(listed[0]["profile"]["document"], profile);
    assert_eq!(listed[0]["performance_reports"], json!([]));
    assert_eq!(listed[0]["evidence_payloads"][0]["ref"], evidence_refs[0]);
    assert_eq!(
        listed[0]["evidence_payloads"][0]["document"],
        request["evidence_payloads"][0]
    );

    // Refusals: a profile naming another plan (4), an experiment the store
    // does not hold (4), a request outside its closed shape (3), a flag the
    // verb does not take and a missing one (2).
    let mut other = request.clone();
    other["profile"]["axon_experiment_ref"] = json!(format!("exp@{}", r('9')));
    let (c, _, e) = run(d, &["forge", "attach"], Some(&other));
    assert!(
        c == 4 && e.contains("profile.axon_experiment_ref"),
        "ATTACK: a profile naming another plan was attached (exit {c}): {e}"
    );
    let mut absent = request.clone();
    absent["experiment_id"] = json!("exp-none");
    let (c, _, e) = run(d, &["forge", "attach"], Some(&absent));
    assert!(
        c == 4 && e.contains("no registered plan exp-none"),
        "{c} {e}"
    );
    let (c, _, e) = run(d, &["forge", "show", "--experiment", "exp-none"], None);
    assert!(
        c == 4 && e.contains("no registered plan exp-none"),
        "{c} {e}"
    );
    let mut extra = request.clone();
    extra["admission_ref"] = json!(r('a'));
    assert_eq!(run(d, &["forge", "attach"], Some(&extra)).0, 3);
    assert_eq!(
        run(
            d,
            &["forge", "attach", "--experiment", "exp"],
            Some(&request)
        )
        .0,
        2
    );
    assert_eq!(run(d, &["forge", "show"], None).0, 2);
    assert_eq!(
        run(d, &["forge", "show", "--experiment", "../exp"], None).0,
        2
    );
    assert_eq!(snapshot(d), before);
}
