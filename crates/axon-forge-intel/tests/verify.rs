//! FI-3: the verification engine. `plan`, `run`, `reduce`, observations and
//! the payload rule of spec section 2.

mod common;

use std::cell::RefCell;
use std::num::NonZeroU32;

use axon_forge_intel::attach::{evidence_payload, Observation};
use axon_forge_intel::contracts::{
    Contract, EvidenceClass, EvidenceKind, ExecutionStatus, VerificationStatus,
};
use axon_forge_intel::error::ForgeError;
use axon_forge_intel::proc::CancelToken;
use axon_forge_intel::verify::{
    plan, reduce, run, verification_status, Candidate, CheckOption, CheckOutcome, CheckRunner,
    CheckVerdict, ConsensusOutcome, ConsensusState, Event, EventBatch, Obligation,
    OracleDeclaration, PlannedCheck, RunOracle, RunResult,
};
use common::{SplitMix64, SEEDS};
use serde_json::{json, Map};

const EVIDENCE_REF: &str = "cl22:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

// ---------------------------------------------------------------- helpers

fn ok(run_id: &str, candidate: &str, method: &str) -> RunResult {
    RunResult {
        run_id: run_id.into(),
        candidate: Some(candidate.into()),
        method: method.into(),
        seed: 0,
        role: String::new(),
        execution_status: ExecutionStatus::Success,
        mechanical: true,
        oracle: None,
    }
}

fn ended(run_id: &str, status: ExecutionStatus) -> RunResult {
    RunResult {
        candidate: None,
        execution_status: status,
        ..ok(run_id, "", "m")
    }
}

fn with_oracle(mut r: RunResult, oracle_ref: &str, independent_of: &[&str]) -> RunResult {
    r.oracle = Some(RunOracle {
        oracle_ref: oracle_ref.into(),
        independent_of: independent_of.iter().map(|s| s.to_string()).collect(),
        independent_of_methods: Vec::new(),
    });
    r
}

fn done(r: RunResult) -> Event {
    Event::Completed(r)
}

fn started(run_id: &str) -> Event {
    Event::Started {
        run_id: run_id.into(),
    }
}

fn batch(quorum: u32, events: Vec<Event>) -> EventBatch {
    EventBatch {
        quorum: NonZeroU32::new(quorum).unwrap(),
        events,
    }
}

fn agreed(candidate: &str) -> ConsensusOutcome {
    ConsensusOutcome::Agreed {
        candidate: candidate.into(),
    }
}

/// Calls `visit` with every permutation of `items` (Heap's algorithm).
fn each_permutation<T: Clone>(items: &[T], visit: &mut dyn FnMut(&[T])) -> u64 {
    fn go<T>(k: usize, items: &mut [T], visit: &mut dyn FnMut(&[T]), n: &mut u64) {
        if k <= 1 {
            visit(items);
            *n += 1;
            return;
        }
        for i in 0..k {
            go(k - 1, items, visit, n);
            if k.is_multiple_of(2) {
                items.swap(i, k - 1);
            } else {
                items.swap(0, k - 1);
            }
        }
    }
    let mut items = items.to_vec();
    let mut n = 0;
    go(items.len(), &mut items, visit, &mut n);
    n
}

/// The pool of events generated batches draw from: few runs, few candidates
/// and few methods, so collisions of every kind are frequent.
fn random_event(rng: &mut SplitMix64) -> Event {
    let run_id = format!("r{}", rng.below(5));
    match rng.below(12) {
        0 => Event::CancelRequested,
        1 => Event::BudgetExhausted,
        2 | 3 => Event::Started { run_id },
        4 => done(ended(
            &run_id,
            [
                ExecutionStatus::Error,
                ExecutionStatus::Timeout,
                ExecutionStatus::Cancelled,
                ExecutionStatus::Unsupported,
            ][rng.below(4) as usize],
        )),
        _ => {
            let candidate = ["a", "b", "c"][rng.below(3) as usize];
            let method = ["m1", "m2", "m3"][rng.below(3) as usize];
            let mut r = ok(&run_id, candidate, method);
            r.seed = rng.below(3);
            r.role = ["", "sceptic"][rng.below(2) as usize].into();
            r.mechanical = !rng.chance(6);
            if rng.chance(8) {
                r.candidate = None;
            }
            if rng.chance(3) {
                let all: [&[&str]; 3] = [&["a", "b", "c"], &["a", "b"], &["c"]];
                r = with_oracle(r, "oracle:x", all[rng.below(3) as usize]);
            }
            done(r)
        }
    }
}

// ------------------------------------------------- status mapping (I006)

#[test]
fn execution_to_verification_is_total_and_only_success_can_pass() {
    use CheckVerdict::*;
    use ExecutionStatus as X;
    use VerificationStatus as V;
    let verdicts = [None, Some(Holds), Some(Violated), Some(Undetermined)];
    assert_eq!(X::ALL.len(), 5, "a new execution status needs a row here");
    let mut seen = 0;
    for &x in X::ALL {
        for v in verdicts {
            let got = verification_status(x, v);
            let want = match (x, v) {
                (X::Success, Some(Holds)) => V::Pass,
                (X::Success, Some(Violated)) => V::Fail,
                (X::Success, _) => V::Inconclusive,
                (X::Error, _) | (X::Timeout, _) => V::Inconclusive,
                (X::Cancelled, _) | (X::Unsupported, _) => V::NotRun,
            };
            assert_eq!(got, want, "{x} {v:?}");
            if x != X::Success {
                assert_ne!(got, V::Pass, "{x} must never pass");
                assert_ne!(got, V::Fail, "{x} is not a demonstrated defect");
            }
            seen += 1;
        }
    }
    assert_eq!(seen, 20);
}

// ------------------------------------------------------------- reduce

#[test]
fn every_permutation_of_every_batch_up_to_six_events_gives_one_state() {
    // Hand-built batches for the cases the rules name.
    let mut batches: Vec<EventBatch> = vec![batch(1, vec![])];
    batches.push(batch(
        2,
        vec![
            Event::CancelRequested,
            started("r1"),
            started("r2"),
            done(ok("r1", "a", "m1")),
            done(ok("r2", "a", "m2")),
            started("r3"),
        ],
    ));
    batches.push(batch(
        1,
        vec![
            done(ok("r1", "a", "m1")),
            done(ok("r2", "b", "m2")),
            done(with_oracle(ok("r3", "b", "m3"), "oracle:x", &["a", "b"])),
            Event::BudgetExhausted,
            started("r4"),
            done(ended("r5", ExecutionStatus::Timeout)),
        ],
    ));
    // The same run reporting two different results.
    batches.push(batch(
        1,
        vec![
            done(ok("r1", "a", "m1")),
            done(ok("r1", "b", "m1")),
            done(ok("r1", "a", "m1")),
            started("r1"),
        ],
    ));
    // A run completed twice: the dissenting run of a conflict with another
    // seed, the same run with an error, and one identical repeat.
    let mut reseeded = ok("r2", "b", "m2");
    reseeded.seed = 1;
    batches.push(batch(
        1,
        vec![
            done(ok("r1", "a", "m1")),
            done(ok("r2", "b", "m2")),
            done(reseeded),
            done(ok("r2", "b", "m2")),
        ],
    ));
    batches.push(batch(
        1,
        vec![
            done(ok("r1", "a", "m1")),
            done(ended("r2", ExecutionStatus::Error)),
            done(ok("r2", "b", "m2")),
            started("r2"),
            Event::CancelRequested,
        ],
    ));
    batches.push(batch(
        2,
        vec![
            done(ok("r1", "a", "m1")),
            done(ok("r2", "a", "m2")),
            done(ok("r2", "a", "m2")),
            done(ok("r1", "a", "m1")),
            done(ok("r2", "a", "m2")),
        ],
    ));
    for seed in SEEDS {
        let mut rng = SplitMix64::new(seed);
        for _ in 0..30 {
            let len = rng.below(7) as usize;
            let quorum = 1 + rng.below(3) as u32;
            batches.push(batch(
                quorum,
                (0..len).map(|_| random_event(&mut rng)).collect(),
            ));
        }
    }

    let mut permutations = 0u64;
    let mut outcomes = [0u32; 5];
    for (n, b) in batches.iter().enumerate() {
        assert!(b.events.len() <= 6);
        let reference = reduce(b);
        outcomes[match reference.outcome {
            ConsensusOutcome::Pending => 0,
            ConsensusOutcome::Agreed { .. } => 1,
            ConsensusOutcome::Conflict { .. } => 2,
            ConsensusOutcome::Resolved { .. } => 3,
            ConsensusOutcome::Undecided => 4,
        }] += 1;
        permutations += each_permutation(&b.events, &mut |events| {
            let got = reduce(&batch(b.quorum.get(), events.to_vec()));
            assert_eq!(
                got, reference,
                "batch {n} (seeds {SEEDS:?}, 30 batches per seed after 7 fixed ones): \
                 order {events:?}"
            );
        });
    }
    // Vacuity floors: the sweep really ran, and reached every outcome.
    assert_eq!(batches.len(), 7 + 8 * 30);
    assert!(permutations > 20_000, "only {permutations} permutations");
    assert!(
        outcomes.iter().all(|&n| n >= 3),
        "outcome coverage [pending, agreed, conflict, resolved, undecided] = {outcomes:?}"
    );
}

#[test]
fn a_cancel_before_a_completed_result_still_counts_the_result() {
    let state = reduce(&batch(
        2,
        vec![
            Event::CancelRequested,
            done(ok("r1", "a", "m1")),
            done(ok("r2", "a", "m2")),
            started("r3"),
        ],
    ));
    assert_eq!(state.outcome, agreed("a"));
    assert_eq!(state.verification_status, VerificationStatus::Pass);
    assert_eq!(state.counts.eligible, 2);
    assert!(state.cancel_requested);
    // The run that was only started is not counted as stopped: it is a
    // liability until a CANCELLED result confirms the stop.
    assert_eq!(state.counts.cancel_unconfirmed, 1);
    assert_eq!(state.counts.cancelled, 0);
    assert_eq!(state.counts.pending, 0);
    assert_eq!(state.liabilities, vec!["r3".to_string()]);

    // Without the results the same cancellation gives no pass.
    let alone = reduce(&batch(2, vec![Event::CancelRequested, started("r3")]));
    assert_eq!(alone.outcome, ConsensusOutcome::Undecided);
    assert_eq!(alone.verification_status, VerificationStatus::NotRun);
    assert_eq!(alone.execution_status, None);
}

#[test]
fn results_sharing_a_method_identity_count_once() {
    let mut events = Vec::new();
    for (n, role) in ["", "sceptic", "optimist", "auditor"].iter().enumerate() {
        let mut r = ok(&format!("r{n}"), "a", "m1");
        r.seed = n as u64;
        r.role = role.to_string();
        events.push(done(r));
    }
    let state = reduce(&batch(2, events.clone()));
    assert_eq!(state.outcome, ConsensusOutcome::Undecided);
    assert_ne!(state.verification_status, VerificationStatus::Pass);
    assert_eq!(state.tallies.len(), 1);
    assert_eq!(state.tallies[0].methods, vec!["m1".to_string()]);
    assert_eq!(state.tallies[0].results, 4);

    // One more run by the same method changes nothing; one by a second
    // method reaches the quorum.
    events.push(started("r9"));
    assert_eq!(
        reduce(&batch(2, events.clone())).outcome,
        ConsensusOutcome::Pending
    );
    events.push(done(ok("r9", "a", "m2")));
    assert_eq!(reduce(&batch(2, events)).outcome, agreed("a"));
}

#[test]
fn conflicting_eligible_results_block_fast_acceptance() {
    // Three distinct methods for `a`, quorum 2: accepted alone.
    let mut events = vec![
        done(ok("r1", "a", "m1")),
        done(ok("r2", "a", "m2")),
        done(ok("r3", "a", "m3")),
    ];
    assert_eq!(reduce(&batch(2, events.clone())).outcome, agreed("a"));
    // One eligible result for `b` blocks it, whatever the majority.
    events.push(done(ok("r4", "b", "m1")));
    let state = reduce(&batch(2, events.clone()));
    assert_eq!(
        state.outcome,
        ConsensusOutcome::Conflict {
            candidates: vec!["a".into(), "b".into()]
        }
    );
    assert_eq!(state.verification_status, VerificationStatus::Inconclusive);
    assert_eq!(state.execution_status, Some(ExecutionStatus::Success));
    assert_eq!(state.accepted_candidate(), None);

    // A result that is not eligible does not conflict: a fallback extraction,
    // a timeout, a missing candidate.
    let mut harmless = events[..3].to_vec();
    let mut fallback = ok("r5", "b", "m4");
    fallback.mechanical = false;
    harmless.push(done(fallback));
    harmless.push(done(ended("r6", ExecutionStatus::Timeout)));
    let state = reduce(&batch(2, harmless));
    assert_eq!(state.outcome, agreed("a"));
    assert_eq!(state.counts.ineligible, 1);
    assert_eq!(state.counts.timed_out, 1);
}

#[test]
fn a_conflict_is_resolved_only_by_an_oracle_independent_of_every_candidate() {
    let conflict = vec![
        done(ok("r1", "a", "m1")),
        done(ok("r2", "a", "m2")),
        done(ok("r3", "b", "m3")),
    ];
    let with = |extra: RunResult| {
        let mut events = conflict.clone();
        events.push(done(extra));
        reduce(&batch(2, events))
    };
    let is_conflict = |s: &ConsensusState| matches!(s.outcome, ConsensusOutcome::Conflict { .. });

    // Independent of both: resolves, to the minority candidate here.
    let state = with(with_oracle(ok("r4", "b", "m4"), "oracle:x", &["b", "a"]));
    assert_eq!(
        state.outcome,
        ConsensusOutcome::Resolved {
            candidate: "b".into(),
            oracle_refs: vec!["oracle:x".into()]
        }
    );
    assert_eq!(state.verification_status, VerificationStatus::Pass);
    assert_eq!(state.accepted_candidate(), Some("b"));

    // Independent of only one of the two: no resolution.
    assert!(is_conflict(&with(with_oracle(
        ok("r4", "b", "m4"),
        "oracle:x",
        &["a"]
    ))));
    // No oracle at all, however many more methods agree: no resolution.
    assert!(is_conflict(&with(ok("r4", "a", "m4"))));
    // An independent oracle result that is not eligible: no resolution.
    let mut timed_out = with_oracle(ok("r4", "b", "m4"), "oracle:x", &["a", "b"]);
    timed_out.execution_status = ExecutionStatus::Timeout;
    assert!(is_conflict(&with(timed_out)));
    // An independent oracle naming a third candidate must be independent of
    // that one too.
    assert!(is_conflict(&with(with_oracle(
        ok("r4", "c", "m4"),
        "oracle:x",
        &["a", "b"]
    ))));
    // Two independent oracles that disagree: no resolution.
    let mut events = conflict.clone();
    events.push(done(with_oracle(
        ok("r4", "a", "m4"),
        "oracle:x",
        &["a", "b"],
    )));
    events.push(done(with_oracle(
        ok("r5", "b", "m5"),
        "oracle:y",
        &["a", "b"],
    )));
    assert!(is_conflict(&reduce(&batch(2, events))));
}

#[test]
fn evidence_class_labels_are_not_an_order_in_the_reducer() {
    // The reducer has no class input at all: a result is described by its
    // method and its oracle declaration. Two results for different candidates
    // conflict whichever check produced them, and only the declared
    // independence resolves it.
    let state = reduce(&batch(
        1,
        vec![
            done(ok("r1", "a", "formal_certificate")),
            done(ok("r2", "b", "producer_assertion")),
        ],
    ));
    assert!(matches!(state.outcome, ConsensusOutcome::Conflict { .. }));
}

#[test]
fn a_timeout_error_cancellation_or_exhausted_budget_is_never_a_pass() {
    for status in [
        ExecutionStatus::Timeout,
        ExecutionStatus::Error,
        ExecutionStatus::Cancelled,
        ExecutionStatus::Unsupported,
    ] {
        // The result even names a candidate and a method.
        let mut r = ok("r1", "a", "m1");
        r.execution_status = status;
        let state = reduce(&batch(1, vec![done(r)]));
        assert_eq!(state.outcome, ConsensusOutcome::Undecided, "{status}");
        assert_ne!(state.verification_status, VerificationStatus::Pass);
        assert_eq!(state.execution_status, Some(status));
        assert!(state.tallies.is_empty());
        assert_eq!(state.counts.eligible, 0);
    }
    let spent = reduce(&batch(
        2,
        vec![
            Event::BudgetExhausted,
            done(ok("r1", "a", "m1")),
            started("r2"),
        ],
    ));
    assert_eq!(spent.outcome, ConsensusOutcome::Undecided);
    assert_eq!(spent.verification_status, VerificationStatus::Inconclusive);
    assert!(spent.budget_exhausted);
    // An exhausted budget does not remove a quorum that completed.
    let enough = reduce(&batch(
        1,
        vec![Event::BudgetExhausted, done(ok("r1", "a", "m1"))],
    ));
    assert_eq!(enough.outcome, agreed("a"));
}

#[test]
fn the_run_conditions_are_distinguished_and_sum_to_the_runs() {
    let state = reduce(&batch(
        3,
        vec![
            started("pending"),
            done(ok("passed", "a", "m1")),
            done(ended("failed", ExecutionStatus::Error)),
            done(ended("timed_out", ExecutionStatus::Timeout)),
            done(ended("cancelled", ExecutionStatus::Cancelled)),
            done(ended("unsupported", ExecutionStatus::Unsupported)),
        ],
    ));
    let c = state.counts;
    assert_eq!(
        (
            c.pending,
            c.eligible,
            c.failed,
            c.timed_out,
            c.cancelled,
            c.unsupported
        ),
        (1, 1, 1, 1, 1, 1)
    );
    assert_eq!(
        (c.ineligible, c.cancel_unconfirmed, c.inconsistent),
        (0, 0, 0)
    );
    assert_eq!(state.outcome, ConsensusOutcome::Pending);

    for seed in SEEDS {
        let mut rng = SplitMix64::new(seed);
        for _ in 0..200 {
            let events: Vec<Event> = (0..rng.below(12)).map(|_| random_event(&mut rng)).collect();
            let mut runs: Vec<&str> = events
                .iter()
                .filter_map(|e| match e {
                    Event::Started { run_id } => Some(run_id.as_str()),
                    Event::Completed(r) => Some(r.run_id.as_str()),
                    _ => None,
                })
                .collect();
            runs.sort_unstable();
            runs.dedup();
            let s = reduce(&batch(2, events.clone()));
            let c = s.counts;
            let sum = c.pending
                + c.eligible
                + c.ineligible
                + c.failed
                + c.timed_out
                + c.cancelled
                + c.cancel_unconfirmed
                + c.unsupported
                + c.inconsistent;
            assert_eq!(sum, runs.len() as u64, "seed {seed}: {events:?}");
            // PASS needs an eligible success; SUCCESS is exactly that.
            assert_eq!(
                s.execution_status == Some(ExecutionStatus::Success),
                c.eligible > 0,
                "seed {seed}"
            );
            if s.verification_status == VerificationStatus::Pass {
                assert!(s.accepted_candidate().is_some(), "seed {seed}");
                assert!(c.eligible > 0, "seed {seed}");
            }
        }
    }
}

#[test]
fn a_run_reporting_two_results_counts_for_neither_and_blocks_acceptance() {
    let state = reduce(&batch(
        1,
        vec![done(ok("r1", "a", "m1")), done(ok("r1", "b", "m1"))],
    ));
    assert_eq!(state.counts.inconsistent, 1);
    assert_eq!(state.counts.eligible, 0);
    assert!(state.tallies.is_empty());
    // Both candidates it named are in dispute.
    assert_eq!(
        state.outcome,
        ConsensusOutcome::Conflict {
            candidates: vec!["a".to_string(), "b".to_string()]
        }
    );
    assert_eq!(state.execution_status, Some(ExecutionStatus::Error));
    assert_eq!(state.verification_status, VerificationStatus::Inconclusive);
    // The identical result twice is one result.
    let state = reduce(&batch(
        1,
        vec![done(ok("r1", "a", "m1")), done(ok("r1", "a", "m1"))],
    ));
    assert_eq!(state.outcome, agreed("a"));
    assert_eq!(state.tallies[0].results, 1);
    assert_eq!(state.counts.inconsistent, 0);
}

#[test]
fn completing_the_dissenting_run_twice_does_not_remove_the_conflict() {
    let conflict = vec![done(ok("r1", "a", "m1")), done(ok("r2", "b", "m2"))];
    let before = reduce(&batch(1, conflict.clone()));
    let both = |names: &[&str]| ConsensusOutcome::Conflict {
        candidates: names.iter().map(|c| c.to_string()).collect(),
    };
    assert_eq!(before.outcome, both(&["a", "b"]));
    assert_eq!(before.verification_status, VerificationStatus::Inconclusive);

    let mut reseeded = ok("r2", "b", "m2");
    reseeded.seed = 1;
    let mut other_role = ok("r2", "b", "m2");
    other_role.role = "sceptic".into();
    let seconds = [
        (reseeded, vec!["a", "b"]),
        (other_role, vec!["a", "b"]),
        (ended("r2", ExecutionStatus::Error), vec!["a", "b"]),
        (ended("r2", ExecutionStatus::Timeout), vec!["a", "b"]),
        (ok("r2", "a", "m2"), vec!["a", "b"]),
        (ok("r2", "c", "m3"), vec!["a", "b", "c"]),
    ];
    for (second, candidates) in seconds {
        let mut events = conflict.clone();
        events.push(done(second.clone()));
        let state = reduce(&batch(1, events));
        assert_eq!(state.counts.inconsistent, 1, "{second:?}");
        assert_eq!(state.counts.eligible, 1, "{second:?}");
        assert_eq!(state.outcome, both(&candidates), "{second:?}");
        assert_eq!(state.accepted_candidate(), None, "{second:?}");
        assert_eq!(
            state.verification_status,
            VerificationStatus::Inconclusive,
            "{second:?}"
        );
        // The remaining candidate keeps its tally and gains nothing.
        assert_eq!(state.tallies.len(), 1);
        assert_eq!(state.tallies[0].candidate, "a");
    }

    // An independent oracle settles a conflict between consistent runs only.
    let settled = vec![
        done(ok("r1", "a", "m1")),
        done(ok("r2", "b", "m2")),
        done(with_oracle(ok("r3", "b", "m3"), "oracle:x", &["a", "b"])),
    ];
    assert!(matches!(
        reduce(&batch(1, settled.clone())).outcome,
        ConsensusOutcome::Resolved { .. }
    ));
    let mut events = settled;
    events.push(done(ended("r1", ExecutionStatus::Error)));
    let state = reduce(&batch(1, events));
    assert_eq!(state.outcome, both(&["a", "b"]));
    assert_eq!(state.verification_status, VerificationStatus::Inconclusive);

    // One candidate only: a quorum beside an inconsistent run is not a pass.
    let mut twice = ok("r2", "a", "m2");
    twice.seed = 7;
    let state = reduce(&batch(
        1,
        vec![
            done(ok("r1", "a", "m1")),
            done(ok("r2", "a", "m2")),
            done(twice),
            started("r3"),
        ],
    ));
    assert_eq!(state.outcome, ConsensusOutcome::Undecided);
    assert_eq!(state.verification_status, VerificationStatus::Inconclusive);
    assert_eq!(state.counts.pending, 1);
}

#[test]
fn no_batch_with_an_inconsistent_run_passes() {
    // Batches of the shared pool: five run ids, so a run often completes
    // more than once. `rest_passes` counts the batches that would pass if
    // the inconsistent runs were left out, which is what dropping them did.
    let (mut inconsistent, mut rest_passes) = (0u32, 0u32);
    for seed in SEEDS {
        let mut rng = SplitMix64::new(seed);
        for _ in 0..400 {
            let events: Vec<Event> = (0..rng.below(10)).map(|_| random_event(&mut rng)).collect();
            let mut results: std::collections::BTreeMap<&str, Vec<&RunResult>> =
                std::collections::BTreeMap::new();
            for event in &events {
                if let Event::Completed(r) = event {
                    let seen = results.entry(r.run_id.as_str()).or_default();
                    if !seen.contains(&r) {
                        seen.push(r);
                    }
                }
            }
            let twice: Vec<&str> = results
                .iter()
                .filter(|(_, seen)| seen.len() > 1)
                .map(|(run, _)| *run)
                .collect();
            let quorum = 1 + rng.below(2) as u32;
            let state = reduce(&batch(quorum, events.clone()));
            assert_eq!(state.counts.inconsistent, twice.len() as u64, "seed {seed}");
            if twice.is_empty() {
                continue;
            }
            inconsistent += 1;
            assert_eq!(state.accepted_candidate(), None, "seed {seed}: {events:?}");
            assert_ne!(
                state.verification_status,
                VerificationStatus::Pass,
                "seed {seed}: {events:?}"
            );
            let rest: Vec<Event> = events
                .iter()
                .filter(|e| match e {
                    Event::Started { run_id } => !twice.contains(&run_id.as_str()),
                    Event::Completed(r) => !twice.contains(&r.run_id.as_str()),
                    _ => true,
                })
                .cloned()
                .collect();
            if reduce(&batch(quorum, rest)).verification_status == VerificationStatus::Pass {
                rest_passes += 1;
            }
        }
    }
    assert!(inconsistent >= 500, "only {inconsistent} batches");
    assert!(rest_passes >= 50, "only {rest_passes} batches");
}

#[test]
fn an_event_batch_is_read_from_strict_json_and_refused_when_malformed() {
    let good = json!({"quorum": 2, "events": [
        {"type": "cancel_requested"},
        {"type": "started", "run_id": "r3"},
        {"type": "completed", "run_id": "r1", "candidate": "a", "method": "m1", "seed": 7,
         "role": "sceptic", "execution_status": "SUCCESS", "mechanical": true},
        {"type": "completed", "run_id": "r2", "candidate": "a", "method": "m2", "seed": 0,
         "role": "", "execution_status": "SUCCESS", "mechanical": true,
         "oracle": {"oracle_ref": "oracle:x", "independent_of": ["a"]}},
        {"type": "completed", "run_id": "r4", "candidate": null, "method": "m2", "seed": 0,
         "role": "", "execution_status": "TIMEOUT", "mechanical": true},
        {"type": "budget_exhausted"}
    ]});
    let parsed = EventBatch::parse(&good.to_string()).unwrap();
    assert_eq!(parsed.events.len(), 6);
    let state = reduce(&parsed);
    assert_eq!(state.outcome, agreed("a"));
    let v = state.to_value();
    assert_eq!(v["outcome"], json!({"state": "agreed", "candidate": "a"}));
    assert_eq!(v["verification_status"], "PASS");
    assert_eq!(v["execution_status"], "SUCCESS");
    assert_eq!(v["counts"]["timed_out"], 1);
    assert_eq!(v["liabilities"], json!(["r3"]));
    axon_canonical::canonical_bytes(&v).expect("the state record is canonical-profile JSON");

    let refused = |mutate: &dyn Fn(&mut serde_json::Value), path: &str| {
        let mut doc = good.clone();
        mutate(&mut doc);
        match EventBatch::parse(&doc.to_string()) {
            Err(ForgeError::Schema { path: got, .. }) => assert_eq!(got, path),
            other => panic!("{path}: expected a schema refusal, got {other:?}"),
        }
    };
    refused(&|d| d["quorum"] = json!(0), "$.quorum");
    refused(
        &|d| d["events"][0]["type"] = json!("finished"),
        "$.events[0].type",
    );
    refused(&|d| d["events"][1]["extra"] = json!(1), "$.events[1].extra");
    refused(
        &|d| d["events"][2]["execution_status"] = json!("PASS"),
        "$.events[2].execution_status",
    );
    refused(
        &|d| {
            d["events"][2].as_object_mut().unwrap().remove("mechanical");
        },
        "$.events[2].mechanical",
    );
    refused(
        &|d| d["events"][0]["run_id"] = json!("r"),
        "$.events[0].run_id",
    );
    assert!(matches!(
        EventBatch::parse(r#"{"quorum": 1, "quorum": 2, "events": []}"#),
        Err(ForgeError::Json(_))
    ));
    // The next valid call succeeds.
    assert!(EventBatch::parse(&good.to_string()).is_ok());
}

// ---------------------------------------------------------------- plan

fn option(method: &str, cost: u64) -> CheckOption {
    CheckOption {
        method: method.into(),
        kind: EvidenceKind::Property,
        evidence_class: EvidenceClass::E3,
        protected: false,
        cost,
    }
}

fn obligations() -> Vec<Obligation> {
    vec![
        Obligation {
            obligation_ref: "ob:tests".into(),
            mandatory: true,
            options: vec![option("pinned_tests", 900), option("zz_cheap", 900)],
        },
        Obligation {
            obligation_ref: "ob:types".into(),
            mandatory: true,
            options: vec![option("typecheck_full", 50), option("typecheck_fast", 5)],
        },
        Obligation {
            obligation_ref: "ob:mutation".into(),
            mandatory: false,
            options: vec![CheckOption {
                kind: EvidenceKind::Mutation,
                ..option("mutation", 5000)
            }],
        },
    ]
}

fn refused_field(result: Result<impl std::fmt::Debug, ForgeError>) -> String {
    match result {
        Err(ForgeError::Refused { field, .. }) => field,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn plan_orders_the_checks_and_picks_the_cheapest_option() {
    let p = plan("contract:c", &obligations(), "strategy:s").unwrap();
    assert_eq!(p.contract_ref(), "contract:c");
    assert_eq!(p.strategy_ref(), "strategy:s");
    let got: Vec<(&str, &str, u64)> = p
        .checks()
        .iter()
        .map(|c| (c.obligation_ref.as_str(), c.method.as_str(), c.cost))
        .collect();
    assert_eq!(
        got,
        vec![
            ("ob:tests", "pinned_tests", 900),
            ("ob:types", "typecheck_fast", 5),
            ("ob:mutation", "mutation", 5000),
        ]
    );
    assert_eq!(p.total_cost(), 5905);
    // The choice does not depend on the order options are listed in.
    let mut reversed = obligations();
    for o in &mut reversed {
        o.options.reverse();
    }
    assert_eq!(plan("contract:c", &reversed, "strategy:s").unwrap(), p);
    assert_eq!(p.to_value()["checks"][1]["method"], "typecheck_fast");
}

#[test]
fn a_plan_that_omits_a_mandatory_obligation_is_refused_whatever_it_saves() {
    let p = plan("contract:c", &obligations(), "strategy:s").unwrap();
    // Dropping the optional obligation is the legal saving.
    let cheaper = p.narrowed(&["ob:tests", "ob:types"]).unwrap();
    assert_eq!(cheaper.total_cost(), 905);
    assert_eq!(cheaper.checks().len(), 2);
    // Dropping the most expensive mandatory one is refused; so is dropping
    // the cheapest, and dropping everything.
    for keep in [
        &["ob:types", "ob:mutation"][..],
        &["ob:tests", "ob:mutation"][..],
        &["ob:mutation"][..],
        &[][..],
    ] {
        let err = p.narrowed(keep).unwrap_err();
        assert!(
            matches!(&err, ForgeError::Refused { operation: "verify.plan", field, reason }
                if field == "keep" && reason.contains("mandatory")),
            "{keep:?}: {err}"
        );
    }
    assert_eq!(
        refused_field(p.narrowed(&["ob:tests", "ob:types", "ob:nope"])),
        "keep[2]"
    );
    assert_eq!(
        refused_field(p.narrowed(&["ob:tests", "ob:tests", "ob:types"])),
        "keep[1]"
    );
    // The next valid call succeeds, and the original is unchanged.
    assert_eq!(p.narrowed(&["ob:types", "ob:tests"]).unwrap(), cheaper);
    assert_eq!(p.checks().len(), 3);

    // A mandatory obligation with no check is refused, not planned as met.
    let mut none = obligations();
    none[0].options.clear();
    assert_eq!(
        refused_field(plan("contract:c", &none, "strategy:s")),
        "obligations[0].options"
    );

    // A strategy profile's mandatory list must be covered.
    assert!(p.covers(&["ob:tests".into(), "ob:types".into()]).is_ok());
    assert_eq!(
        refused_field(cheaper.covers(&["ob:tests".into(), "ob:mutation".into()])),
        "mandatory_obligation_refs"
    );
}

#[test]
fn plan_refuses_malformed_input() {
    let obs = obligations();
    assert_eq!(refused_field(plan("", &obs, "s")), "contract_ref");
    assert_eq!(refused_field(plan("c", &obs, "")), "strategy_ref");
    assert_eq!(refused_field(plan("c", &[], "s")), "obligations");
    let mut dup = obligations();
    dup[2].obligation_ref = "ob:tests".into();
    assert_eq!(
        refused_field(plan("c", &dup, "s")),
        "obligations[2].obligation_ref"
    );
    let mut unnamed = obligations();
    unnamed[1].options[0].method.clear();
    assert_eq!(
        refused_field(plan("c", &unnamed, "s")),
        "obligations[1].options[0].method"
    );
    assert!(plan("c", &obs, "s").is_ok());
}

// ----------------------------------------------------------------- run

/// A scripted runner: the outcome is a function of (method, candidate).
struct Scripted {
    isolated: bool,
    /// What each outcome states about its own run. The same as `isolated`
    /// unless a test sets the two apart.
    outcome_isolated: bool,
    receipt: Option<&'static str>,
    cancel_after: Option<(usize, CancelToken)>,
    calls: RefCell<Vec<(String, String)>>,
}

impl Scripted {
    fn new(isolated: bool, receipt: Option<&'static str>) -> Self {
        Scripted {
            isolated,
            outcome_isolated: isolated,
            receipt,
            cancel_after: None,
            calls: RefCell::new(Vec::new()),
        }
    }
}

impl CheckRunner for Scripted {
    fn isolated(&self) -> bool {
        self.isolated
    }

    fn run_check(
        &self,
        check: &PlannedCheck,
        candidate: &Candidate,
        _: &CancelToken,
    ) -> CheckOutcome {
        self.calls
            .borrow_mut()
            .push((check.method.clone(), candidate.candidate_ref.clone()));
        if let Some((n, token)) = &self.cancel_after {
            if self.calls.borrow().len() >= *n {
                token.cancel();
            }
        }
        let (execution_status, verdict) =
            match (check.method.as_str(), candidate.candidate_ref.as_str()) {
                ("hang", _) => (ExecutionStatus::Timeout, Some(CheckVerdict::Holds)),
                ("crash", _) => (ExecutionStatus::Error, Some(CheckVerdict::Holds)),
                (_, "cand:bad") => (ExecutionStatus::Success, Some(CheckVerdict::Violated)),
                _ => (ExecutionStatus::Success, Some(CheckVerdict::Holds)),
            };
        let mut details = Map::new();
        details.insert("exit_code".into(), json!(0));
        CheckOutcome {
            execution_status,
            verdict,
            details,
            execution_receipt_ref: self.receipt.map(str::to_string),
            execution_hardware_isolated: self.outcome_isolated,
        }
    }
}

fn candidates(refs: &[&str]) -> Vec<Candidate> {
    refs.iter()
        .map(|r| Candidate {
            candidate_ref: r.to_string(),
        })
        .collect()
}

fn one_check(method: &str, class: EvidenceClass, protected: bool) -> Vec<Obligation> {
    vec![Obligation {
        obligation_ref: "ob:tests".into(),
        mandatory: true,
        options: vec![CheckOption {
            evidence_class: class,
            protected,
            ..option(method, 1)
        }],
    }]
}

fn oracle(independent_of: &[&str]) -> Vec<OracleDeclaration> {
    vec![OracleDeclaration {
        obligation_ref: "ob:tests".into(),
        oracle_ref: "oracle:pinned-suite".into(),
        independent_of: independent_of.iter().map(|s| s.to_string()).collect(),
    }]
}

#[test]
fn run_returns_one_observation_per_candidate_and_check_with_separate_statuses() {
    let p = plan("contract:c", &obligations(), "strategy:s").unwrap();
    let runner = Scripted::new(false, None);
    let obs = run(
        &p,
        &candidates(&["cand:good", "cand:bad"]),
        &[],
        &runner,
        &CancelToken::new(),
    )
    .unwrap();
    assert_eq!(obs.len(), 6);
    assert_eq!(runner.calls.borrow().len(), 6);
    let subjects: Vec<&str> = obs.iter().map(|o| o.subject_ref.as_str()).collect();
    assert_eq!(
        subjects,
        ["cand:good"; 3]
            .iter()
            .chain(&["cand:bad"; 3])
            .copied()
            .collect::<Vec<_>>()
    );
    for o in &obs[..3] {
        assert_eq!(
            (o.execution_status, o.verification_status),
            (ExecutionStatus::Success, VerificationStatus::Pass)
        );
    }
    for o in &obs[3..] {
        // SUCCESS means the check returned; the verdict is the other field.
        assert_eq!(
            (o.execution_status, o.verification_status),
            (ExecutionStatus::Success, VerificationStatus::Fail)
        );
    }
    assert_eq!(obs[2].kind, EvidenceKind::Mutation);
    assert_eq!(obs[1].methods, vec!["typecheck_fast".to_string()]);
    assert_eq!(obs[0].details["obligation_ref"], "ob:tests");
    assert_eq!(obs[0].details["check"]["exit_code"], 0);
    // Repeated runs are identical.
    let again = run(
        &p,
        &candidates(&["cand:good", "cand:bad"]),
        &[],
        &runner,
        &CancelToken::new(),
    )
    .unwrap();
    assert_eq!(again, obs);
}

#[test]
fn a_timeout_or_error_in_run_is_never_a_pass_even_with_a_holds_verdict() {
    for (method, status) in [
        ("hang", ExecutionStatus::Timeout),
        ("crash", ExecutionStatus::Error),
    ] {
        let p = plan("c", &one_check(method, EvidenceClass::E2, false), "s").unwrap();
        let obs = run(
            &p,
            &candidates(&["cand:good"]),
            &[],
            &Scripted::new(false, None),
            &CancelToken::new(),
        )
        .unwrap();
        assert_eq!(obs[0].execution_status, status);
        assert_eq!(obs[0].verification_status, VerificationStatus::Inconclusive);
        let payload = evidence_payload(&obs[0], EVIDENCE_REF).unwrap();
        assert_eq!(payload.execution_status, status);
        assert_ne!(payload.verification_status, VerificationStatus::Pass);
    }
}

#[test]
fn a_cancelled_run_records_the_remaining_checks_as_not_run() {
    let p = plan("contract:c", &obligations(), "strategy:s").unwrap();
    let token = CancelToken::new();
    let mut runner = Scripted::new(false, None);
    runner.cancel_after = Some((2, token.clone()));
    let obs = run(
        &p,
        &candidates(&["cand:good", "cand:bad"]),
        &[],
        &runner,
        &token,
    )
    .unwrap();
    assert_eq!(obs.len(), 6);
    assert_eq!(
        runner.calls.borrow().len(),
        2,
        "no check starts after the cancellation"
    );
    // The two completed results are kept.
    assert_eq!(obs[0].verification_status, VerificationStatus::Pass);
    assert_eq!(obs[1].verification_status, VerificationStatus::Pass);
    for o in &obs[2..] {
        assert_eq!(o.execution_status, ExecutionStatus::Cancelled);
        assert_eq!(o.verification_status, VerificationStatus::NotRun);
    }
    // A later call with a fresh token succeeds.
    let later = run(
        &p,
        &candidates(&["cand:good"]),
        &[],
        &Scripted::new(false, None),
        &CancelToken::new(),
    )
    .unwrap();
    assert!(later
        .iter()
        .all(|o| o.verification_status == VerificationStatus::Pass));
}

#[test]
fn a_protected_check_without_isolation_is_not_run() {
    let p = plan(
        "c",
        &one_check("pinned_tests", EvidenceClass::E3, true),
        "s",
    )
    .unwrap();
    let runner = Scripted::new(false, None);
    let obs = run(
        &p,
        &candidates(&["cand:good"]),
        &oracle(&["cand:good"]),
        &runner,
        &CancelToken::new(),
    )
    .unwrap();
    assert!(
        runner.calls.borrow().is_empty(),
        "the protected check was executed"
    );
    assert_eq!(obs[0].execution_status, ExecutionStatus::Unsupported);
    assert_eq!(obs[0].verification_status, VerificationStatus::NotRun);
    assert_eq!(obs[0].declared_class, EvidenceClass::E2);
    assert!(obs[0]
        .limits
        .iter()
        .any(|l| l.contains("isolation unavailable")));

    // An isolated runner that returns no receipt: the verdict is discarded.
    let runner = Scripted::new(true, None);
    let obs = run(
        &p,
        &candidates(&["cand:good"]),
        &oracle(&["cand:good"]),
        &runner,
        &CancelToken::new(),
    )
    .unwrap();
    assert_eq!(runner.calls.borrow().len(), 1);
    assert_eq!(obs[0].verification_status, VerificationStatus::Inconclusive);
    assert_eq!(obs[0].declared_class, EvidenceClass::E2);
}

#[test]
fn run_refuses_malformed_input_and_then_succeeds() {
    let p = plan("contract:c", &obligations(), "strategy:s").unwrap();
    let runner = Scripted::new(false, None);
    let token = CancelToken::new();
    assert_eq!(
        refused_field(run(&p, &[], &[], &runner, &token)),
        "candidates"
    );
    assert_eq!(
        refused_field(run(&p, &candidates(&["a", "a"]), &[], &runner, &token)),
        "candidates[1].candidate_ref"
    );
    assert_eq!(
        refused_field(run(&p, &candidates(&[""]), &[], &runner, &token)),
        "candidates[0].candidate_ref"
    );
    let mut stray = oracle(&[]);
    stray[0].obligation_ref = "ob:other".into();
    assert_eq!(
        refused_field(run(&p, &candidates(&["a"]), &stray, &runner, &token)),
        "oracle_refs[0].obligation_ref"
    );
    let twice = [oracle(&[]), oracle(&[])].concat();
    assert_eq!(
        refused_field(run(&p, &candidates(&["a"]), &twice, &runner, &token)),
        "oracle_refs[1].obligation_ref"
    );
    assert!(
        runner.calls.borrow().is_empty(),
        "a refused call ran a check"
    );
    assert_eq!(
        run(&p, &candidates(&["a"]), &[], &runner, &token)
            .unwrap()
            .len(),
        3
    );
}

// ------------------------------------------------ payload rule (I007)

/// Runs one E-`class` check on `cand:good` and returns its observation.
fn observe(
    class: EvidenceClass,
    protected: bool,
    oracles: &[OracleDeclaration],
    runner: &Scripted,
) -> Observation {
    let p = plan("c", &one_check("pinned_tests", class, protected), "s").unwrap();
    run(
        &p,
        &candidates(&["cand:good"]),
        oracles,
        runner,
        &CancelToken::new(),
    )
    .unwrap()
    .remove(0)
}

#[test]
fn an_observation_is_capped_at_e2_without_caller_references() {
    const RECEIPT: &str = "receipt:cx13-0001";
    for class in [EvidenceClass::E3, EvidenceClass::E4, EvidenceClass::E5] {
        // The crate's own process: no receipt, no oracle. The engine hands
        // the observation out at E2 and records the class the check declared.
        let own = observe(class, false, &[], &Scripted::new(false, None));
        assert_eq!(own.declared_class, EvidenceClass::E2);
        assert!(
            own.limits
                .iter()
                .any(|l| l.starts_with(&format!("declared {class}, reported as E2: oracle_ref"))),
            "{:?}",
            own.limits
        );
        // Relabelling it by hand does not get a payload of that class.
        let mut relabelled = own.clone();
        relabelled.declared_class = class;
        assert_eq!(
            refused_field(evidence_payload(&relabelled, EVIDENCE_REF)),
            "oracle_ref"
        );
        // Each of the three references alone, and each pair, is not enough.
        let no_oracle = observe(class, false, &[], &Scripted::new(true, Some(RECEIPT)));
        let no_receipt = observe(
            class,
            false,
            &oracle(&["cand:good"]),
            &Scripted::new(false, None),
        );
        let empty_receipt = observe(
            class,
            false,
            &oracle(&["cand:good"]),
            &Scripted::new(true, Some("")),
        );
        let not_independent = observe(
            class,
            false,
            &oracle(&["cand:other"]),
            &Scripted::new(true, Some(RECEIPT)),
        );
        for (name, o) in [
            ("no oracle", &no_oracle),
            ("no receipt", &no_receipt),
            ("empty receipt", &empty_receipt),
            ("oracle not independent", &not_independent),
        ] {
            assert_eq!(o.declared_class, EvidenceClass::E2, "{class} {name}");
            let payload = evidence_payload(o, EVIDENCE_REF).unwrap();
            assert_eq!(payload.evidence_class, EvidenceClass::E2, "{class} {name}");
            assert!(
                payload
                    .limits
                    .as_ref()
                    .unwrap()
                    .iter()
                    .any(|l| l.contains("reported as E2")),
                "{class} {name}: the downgrade is not recorded"
            );
            payload.check().unwrap();
        }
        // All three supplied by the caller: the declared class is kept.
        let full = observe(
            class,
            true,
            &oracle(&["cand:good"]),
            &Scripted::new(true, Some(RECEIPT)),
        );
        assert_eq!(full.declared_class, class);
        let payload = evidence_payload(&full, EVIDENCE_REF).unwrap();
        assert_eq!(payload.evidence_class, class);
        assert_eq!(payload.verification_status, VerificationStatus::Pass);
        assert_eq!(payload.oracle_ref.as_deref(), Some("oracle:pinned-suite"));
        assert_eq!(payload.oracle_independent_of_candidate, Some(true));
        assert_eq!(payload.external_execution_ref.as_deref(), Some(RECEIPT));
        assert_eq!(payload.limits, None);
        payload.check().unwrap();
    }
    // Classes that need no oracle are reported as declared.
    for class in [EvidenceClass::E0, EvidenceClass::E1, EvidenceClass::E2] {
        let o = observe(class, false, &[], &Scripted::new(false, None));
        assert_eq!(o.declared_class, class);
        assert_eq!(
            evidence_payload(&o, EVIDENCE_REF).unwrap().evidence_class,
            class
        );
    }
}

/// A seam that issues receipts but isolates nothing does not lift a class
/// above E2, and neither the runner's offer nor the outcome's statement is
/// enough alone.
#[test]
fn a_receipt_from_a_non_isolated_execution_does_not_lift_a_class_above_e2() {
    const RECEIPT: &str = "receipt:cx13-0002";
    for class in [EvidenceClass::E3, EvidenceClass::E4, EvidenceClass::E5] {
        let mut offered_only = Scripted::new(true, Some(RECEIPT));
        offered_only.outcome_isolated = false;
        let mut stated_only = Scripted::new(false, Some(RECEIPT));
        stated_only.outcome_isolated = true;
        for (name, runner) in [
            ("neither", Scripted::new(false, Some(RECEIPT))),
            (
                "the runner offers isolation, the outcome does not state it",
                offered_only,
            ),
            (
                "the outcome states isolation, the runner does not offer it",
                stated_only,
            ),
        ] {
            let o = observe(class, false, &oracle(&["cand:good"]), &runner);
            assert_eq!(o.declared_class, EvidenceClass::E2, "{class} {name}");
            assert!(!o.execution_hardware_isolated, "{class} {name}");
            assert!(
                o.limits.iter().any(|l| l.starts_with(&format!(
                    "declared {class}, reported as E2: execution_hardware_isolated: "
                )) && l.contains("receipt from a non-isolated execution")),
                "{class} {name}: {:?}",
                o.limits
            );
            // The verdict and the receipt are kept; only the class is lowered.
            let payload = evidence_payload(&o, EVIDENCE_REF).unwrap();
            assert_eq!(payload.evidence_class, EvidenceClass::E2, "{class} {name}");
            assert_eq!(payload.verification_status, VerificationStatus::Pass);
            assert_eq!(payload.external_execution_ref.as_deref(), Some(RECEIPT));
            payload.check().unwrap();
            // Relabelling it by hand does not get a payload of that class.
            let mut relabelled = o.clone();
            relabelled.declared_class = class;
            assert_eq!(
                refused_field(evidence_payload(&relabelled, EVIDENCE_REF)),
                "execution_hardware_isolated",
                "{class} {name}"
            );
        }
        // Offered and stated: the class stands.
        let both = observe(
            class,
            false,
            &oracle(&["cand:good"]),
            &Scripted::new(true, Some(RECEIPT)),
        );
        assert!(both.execution_hardware_isolated);
        assert_eq!(both.declared_class, class);
        assert_eq!(both.limits, Vec::<String>::new());
    }
}

#[test]
fn a_payload_is_built_only_with_a_caller_supplied_canonical_evidence_reference() {
    let o = observe(EvidenceClass::E2, false, &[], &Scripted::new(false, None));
    for bad in [
        "",
        "evidence-1",
        "cl22:abc",
        "CL22:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
        "md5:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
    ] {
        assert_eq!(
            refused_field(evidence_payload(&o, bad)),
            "axon_evidence_ref",
            "{bad:?}"
        );
    }
    let payload = evidence_payload(&o, EVIDENCE_REF).unwrap();
    assert_eq!(payload.axon_evidence_ref, EVIDENCE_REF);
    assert_eq!(payload.subject_ref, "cand:good");
    assert_eq!(payload.methods, Some(vec!["pinned_tests".to_string()]));
    // Both layers, and the canonical bytes round-trip.
    let bytes = payload.canonical_bytes().unwrap();
    let text = String::from_utf8(bytes).unwrap();
    assert!(text.contains(r#""is_admission":false"#));
    let back = axon_forge_intel::contracts::IntelligenceEvidencePayload::parse(&text).unwrap();
    assert_eq!(back, payload);

    // A hand-built observation claiming PASS on a timeout yields no payload.
    let mut forged = o.clone();
    forged.execution_status = ExecutionStatus::Timeout;
    assert_eq!(
        refused_field(evidence_payload(&forged, EVIDENCE_REF)),
        "verification_status"
    );
    let mut unnamed = o.clone();
    unnamed.subject_ref.clear();
    assert_eq!(
        refused_field(evidence_payload(&unnamed, EVIDENCE_REF)),
        "subject_ref"
    );
    assert!(evidence_payload(&o, EVIDENCE_REF).is_ok());
}

#[test]
fn a_consensus_state_becomes_an_e2_observation_and_payload() {
    let state = reduce(&batch(
        2,
        vec![
            done(ok("r1", "42", "m1")),
            done(ok("r2", "42", "m2")),
            done(ended("r3", ExecutionStatus::Timeout)),
            Event::CancelRequested,
            started("r4"),
        ],
    ));
    let o = state.observation("task:t1").unwrap();
    assert_eq!(o.kind, EvidenceKind::Consensus);
    assert_eq!(o.declared_class, EvidenceClass::E2);
    assert_eq!(o.methods, vec!["m1".to_string(), "m2".to_string()]);
    let payload = evidence_payload(&o, EVIDENCE_REF).unwrap();
    assert_eq!(payload.verification_status, VerificationStatus::Pass);
    assert_eq!(payload.observations["outcome"]["candidate"], "42");
    assert_eq!(payload.observations["counts"]["cancel_unconfirmed"], 1);
    assert!(payload
        .limits
        .unwrap()
        .iter()
        .any(|l| l.contains("without a confirmed stop")));

    // A resolved conflict is still reported as E2: the oracle and receipt of
    // a run result are the producer's declaration, not the caller's reference.
    let resolved = reduce(&batch(
        1,
        vec![
            done(ok("r1", "a", "m1")),
            done(with_oracle(ok("r2", "b", "m2"), "oracle:x", &["a", "b"])),
        ],
    ));
    assert!(matches!(
        resolved.outcome,
        ConsensusOutcome::Resolved { .. }
    ));
    assert_eq!(
        evidence_payload(&resolved.observation("task:t1").unwrap(), EVIDENCE_REF)
            .unwrap()
            .evidence_class,
        EvidenceClass::E2
    );

    // Nothing ended: nothing observed, no payload.
    let nothing = reduce(&batch(1, vec![started("r1")]));
    assert_eq!(nothing.outcome, ConsensusOutcome::Pending);
    assert_eq!(refused_field(nothing.observation("task:t1")), "event_batch");
}

#[test]
fn per_run_cancel_leaves_other_runs_pending_and_is_order_invariant() {
    let evs = vec![
        started("r1"),
        started("r2"),
        Event::CancelRun {
            run_id: "r1".into(),
        },
    ];
    let s1 = reduce(&batch(2, evs.clone()));
    let s2 = reduce(&batch(2, evs.into_iter().rev().collect()));
    assert_eq!(s1, s2);
    assert_eq!(s1.counts.cancel_unconfirmed, 1);
    assert_eq!(s1.counts.pending, 1);
    assert_eq!(s1.liabilities, vec!["r1"]);
    assert_eq!(s1.outcome, ConsensusOutcome::Pending);
    assert!(!s1.cancel_requested);
}

#[test]
fn oracle_independence_checks_conflicting_methods_when_declared() {
    let mut r_oracle = ok("r3", "a", "oracle_m");
    r_oracle.oracle = Some(RunOracle {
        oracle_ref: "oracle:1".into(),
        independent_of: vec!["a".into(), "b".into()],
        // Independent of m1 only, NOT m2 -> must NOT resolve conflict!
        independent_of_methods: vec!["m1".into()],
    });
    let conflict = reduce(&batch(
        1,
        vec![
            done(ok("r1", "a", "m1")),
            done(ok("r2", "b", "m2")),
            done(r_oracle.clone()),
        ],
    ));
    assert!(matches!(conflict.outcome, ConsensusOutcome::Conflict { .. }));

    // Declare independence from both m1 and m2 -> resolves!
    r_oracle.oracle.as_mut().unwrap().independent_of_methods =
        vec!["m1".into(), "m2".into()];
    let resolved = reduce(&batch(
        1,
        vec![
            done(ok("r1", "a", "m1")),
            done(ok("r2", "b", "m2")),
            done(r_oracle),
        ],
    ));
    assert!(matches!(
        resolved.outcome,
        ConsensusOutcome::Resolved { .. }
    ));
}
