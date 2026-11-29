//! FI-5: the strategy profile builder (I010, I011) and the closed mapping to
//! `cortex repair` flags, over valid and refused profiles.

mod common;

use axon_forge_intel::contracts::{
    Contract, IntelligenceStrategyProfile, StrategyBounds, StrategyKind, Termination, Wave,
    WaveAction,
};
use axon_forge_intel::error::ForgeError;
use axon_forge_intel::strategy::{
    baseline_profile, repair_flags, strategy_profile, RepairFlags, StrategyConfiguration,
};
use common::{pkg_dir, read_json, SplitMix64, SEEDS};

fn refused<T: std::fmt::Debug>(result: Result<T, ForgeError>) -> (String, String) {
    match result {
        Err(ForgeError::Refused {
            operation, field, ..
        }) => (operation.to_string(), field),
        other => panic!("expected a refusal, got {other:?}"),
    }
}

fn obligations() -> Vec<String> {
    vec!["obligation:hidden-check".to_string()]
}

/// The configuration of the PKG fixture profile.
fn fixture_configuration() -> StrategyConfiguration {
    let wave = |wave, action, max_fan_out| Wave {
        wave,
        action,
        max_fan_out,
        verification_plan_ref: None,
    };
    StrategyConfiguration {
        kind: StrategyKind::Search,
        max_depth: Some(1),
        max_concurrent_children: Some(4),
        max_iterations: Some(6),
        max_retries: Some(2),
        waves: vec![
            wave(0, WaveAction::FastPath, None),
            wave(1, WaveAction::IndependentMethods, Some(4)),
            wave(2, WaveAction::ReturnInconclusive, None),
        ],
        termination: vec![
            Termination::NoEvidenceGain,
            Termination::BudgetExhausted,
            Termination::Deadline,
        ],
        mandatory_obligation_refs: vec!["fixture:obligation".to_string()],
    }
}

#[test]
fn i010_the_builder_reproduces_the_package_fixture() {
    let fixtures = read_json(&pkg_dir().join("conformance/fixtures.json"));
    let base = &fixtures["bases"]["intelligence-strategy-profile"];
    assert!(base.is_object(), "the PKG fixture base was not found");
    let profile = strategy_profile("fixture:strategy", &fixture_configuration()).unwrap();
    assert_eq!(&profile.to_value(), base);
    assert_eq!(
        profile.canonical_bytes().unwrap(),
        axon_canonical::canonical_bytes(base).unwrap()
    );
}

#[test]
fn i010_a_profile_without_a_strategy_ref_is_refused() {
    let got = refused(strategy_profile("", &fixture_configuration()));
    assert_eq!(
        got,
        ("strategy.profile".to_string(), "strategy_ref".to_string())
    );
}

#[test]
fn i011_every_bound_is_required_and_within_its_minimum() {
    type Set = fn(&mut StrategyConfiguration, Option<u64>);
    let bounds: [(&str, Set, u64); 4] = [
        ("max_depth", |c, v| c.max_depth = v, 0),
        (
            "max_concurrent_children",
            |c, v| c.max_concurrent_children = v,
            1,
        ),
        ("max_iterations", |c, v| c.max_iterations = v, 1),
        ("max_retries", |c, v| c.max_retries = v, 0),
    ];
    for (name, set, minimum) in bounds {
        let field = format!("configuration.{name}");
        let mut missing = fixture_configuration();
        set(&mut missing, None);
        assert_eq!(refused(strategy_profile("s", &missing)).1, field);

        let mut zero = fixture_configuration();
        set(&mut zero, Some(0));
        let built = strategy_profile("s", &zero);
        if minimum == 0 {
            built.unwrap_or_else(|e| panic!("{name} = 0 is allowed: {e}"));
        } else {
            assert_eq!(refused(built).1, field);
        }
        let mut at_minimum = fixture_configuration();
        set(&mut at_minimum, Some(minimum));
        strategy_profile("s", &at_minimum).unwrap();
    }
}

#[test]
fn i011_mandatory_obligations_are_kept_and_no_ledger_or_state_is_carried() {
    let mut none = fixture_configuration();
    none.mandatory_obligation_refs.clear();
    assert_eq!(
        refused(strategy_profile("s", &none)).1,
        "configuration.mandatory_obligation_refs"
    );
    let mut empty = fixture_configuration();
    empty.mandatory_obligation_refs.push(String::new());
    assert_eq!(
        refused(strategy_profile("s", &empty)).1,
        "configuration.mandatory_obligation_refs[1]"
    );

    // The built document has the six schema properties and nothing else: no
    // budget ledger, no loop state.
    let profile = strategy_profile("s", &fixture_configuration()).unwrap();
    let value = profile.to_value();
    let keys: Vec<&str> = value
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    let mut expected = vec![
        "strategy_ref",
        "kind",
        "bounds",
        "waves",
        "termination",
        "mandatory_obligation_refs",
    ];
    let mut got = keys.clone();
    got.sort_unstable();
    expected.sort_unstable();
    assert_eq!(got, expected);
    // And the schema layer refuses a document that adds one.
    let mut with_ledger = value.clone();
    with_ledger["budget_ledger"] = serde_json::json!({});
    assert!(IntelligenceStrategyProfile::from_value(&with_ledger).is_err());
}

#[test]
fn malformed_waves_and_terminations_are_refused_by_name() {
    let mut no_waves = fixture_configuration();
    no_waves.waves.clear();
    assert_eq!(
        refused(strategy_profile("s", &no_waves)).1,
        "configuration.waves"
    );

    let mut twice = fixture_configuration();
    twice.waves[2].wave = 0;
    assert_eq!(
        refused(strategy_profile("s", &twice)).1,
        "configuration.waves[2].wave"
    );

    let mut no_fan = fixture_configuration();
    no_fan.waves[1].max_fan_out = Some(0);
    assert_eq!(
        refused(strategy_profile("s", &no_fan)).1,
        "configuration.waves[1].max_fan_out"
    );

    let mut endless = fixture_configuration();
    endless.termination.clear();
    assert_eq!(
        refused(strategy_profile("s", &endless)).1,
        "configuration.termination"
    );

    let mut repeated = fixture_configuration();
    repeated.termination.push(Termination::Deadline);
    assert_eq!(
        refused(strategy_profile("s", &repeated)).1,
        "configuration.termination[3]"
    );
}

// ------------------------------------------------- the closed mapping

fn repair(max_iterations: u64, max_fan_out: Option<u64>) -> IntelligenceStrategyProfile {
    let mut profile = strategy_profile(
        "strategy:fixed",
        &StrategyConfiguration::repair(max_iterations, 1, obligations()),
    )
    .unwrap();
    profile.waves[0].max_fan_out = max_fan_out;
    profile
}

#[test]
fn valid_profiles_map_to_the_two_flags() {
    for iterations in 1..=6 {
        for fan_out in [None, Some(1), Some(2), Some(3), Some(7)] {
            let flags = repair_flags(&repair(iterations, fan_out)).unwrap();
            assert_eq!(
                flags,
                RepairFlags {
                    max_proposals: iterations,
                    candidates: fan_out.unwrap_or(1),
                },
                "iterations {iterations}, fan-out {fan_out:?}"
            );
        }
    }
    assert_eq!(
        repair_flags(&repair(4, Some(3))).unwrap().to_args(),
        ["--max-proposals", "4", "--candidates", "3"]
    );
    // Large values are carried, not clamped.
    let mut big = repair(1, Some(1));
    big.bounds.max_iterations = u64::MAX;
    big.waves[0].max_fan_out = Some(u64::MAX);
    assert_eq!(repair_flags(&big).unwrap().max_proposals, u64::MAX);
    assert_eq!(repair_flags(&big).unwrap().candidates, u64::MAX);
}

#[test]
fn termination_and_obligations_do_not_take_part_in_the_mapping() {
    let mut profile = repair(3, Some(2));
    let flags = repair_flags(&profile).unwrap();
    profile.termination = Termination::ALL.to_vec();
    profile.mandatory_obligation_refs = vec!["a".into(), "b".into(), "c".into()];
    profile.strategy_ref = "strategy:other".into();
    assert_eq!(repair_flags(&profile).unwrap(), flags);
}

/// The first field the mapping refuses, decided here independently of the
/// implementation: the rule of the spec, in its stated order.
fn first_refused(profile: &IntelligenceStrategyProfile) -> Option<&'static str> {
    if profile.kind != StrategyKind::Repair {
        return Some("kind");
    }
    if profile.waves.len() != 1 {
        return Some("waves");
    }
    if profile.waves[0].action != WaveAction::Repair {
        return Some("waves[0].action");
    }
    if profile.waves[0].verification_plan_ref.is_some() {
        return Some("waves[0].verification_plan_ref");
    }
    if profile.bounds.max_depth != 0 {
        return Some("bounds.max_depth");
    }
    if profile.bounds.max_concurrent_children != 1 {
        return Some("bounds.max_concurrent_children");
    }
    if profile.bounds.max_retries != 0 {
        return Some("bounds.max_retries");
    }
    None
}

fn assert_mapping(profile: &IntelligenceStrategyProfile, why: &str) {
    // Every profile here is schema-valid: the refusal is the mapping's.
    profile
        .canonical_bytes()
        .unwrap_or_else(|e| panic!("{why}: not schema-valid: {e}"));
    match first_refused(profile) {
        None => {
            let flags = repair_flags(profile).unwrap_or_else(|e| panic!("{why}: {e}"));
            assert_eq!(flags.max_proposals, profile.bounds.max_iterations, "{why}");
            assert_eq!(
                flags.candidates,
                profile.waves[0].max_fan_out.unwrap_or(1),
                "{why}"
            );
            baseline_profile(profile).unwrap_or_else(|e| panic!("{why}: {e}"));
        }
        Some(field) => {
            let got = refused(repair_flags(profile));
            assert_eq!(
                got,
                ("strategy.map".to_string(), field.to_string()),
                "{why}"
            );
            assert_eq!(refused(baseline_profile(profile)).1, field, "{why}");
        }
    }
}

#[test]
fn every_profile_outside_the_mapping_is_refused_with_the_field_named() {
    // The small domain is enumerated: every kind, every action of the first
    // wave, one or two waves, with and without a plan, and each of the three
    // fixed bounds at and beside its required value.
    let (mut valid, mut invalid) = (0, 0);
    for kind in StrategyKind::ALL {
        for action in WaveAction::ALL {
            for wave_count in [1u64, 2] {
                for plan in [None, Some("plan:p".to_string())] {
                    for depth in [0, 1] {
                        for children in [1, 2] {
                            for retries in [0, 1] {
                                let profile = IntelligenceStrategyProfile {
                                    strategy_ref: "strategy:s".into(),
                                    kind: *kind,
                                    bounds: StrategyBounds {
                                        max_depth: depth,
                                        max_concurrent_children: children,
                                        max_iterations: 3,
                                        max_retries: retries,
                                    },
                                    waves: (0..wave_count)
                                        .map(|wave| Wave {
                                            wave,
                                            action: *action,
                                            max_fan_out: Some(2),
                                            verification_plan_ref: plan.clone(),
                                        })
                                        .collect(),
                                    termination: vec![Termination::Deadline],
                                    mandatory_obligation_refs: obligations(),
                                };
                                let why = format!(
                                    "{} / {} / {wave_count} wave(s) / plan {plan:?} / depth {depth} / children {children} / retries {retries}",
                                    kind.as_str(),
                                    action.as_str()
                                );
                                assert_mapping(&profile, &why);
                                if first_refused(&profile).is_none() {
                                    valid += 1;
                                } else {
                                    invalid += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    assert_eq!(
        valid, 1,
        "exactly one cell of the enumeration is executable"
    );
    assert_eq!(
        invalid,
        StrategyKind::ALL.len() * WaveAction::ALL.len() * 32 - 1
    );
}

#[test]
fn generated_profiles_follow_the_same_rule() {
    for seed in SEEDS {
        let mut rng = SplitMix64::new(seed);
        for n in 0..300 {
            // Mostly near the valid region, so both outcomes are frequent.
            let near = |rng: &mut SplitMix64, required: u64| {
                if rng.chance(6) {
                    required + 1 + rng.below(1 << 20)
                } else {
                    required
                }
            };
            let kind = if rng.chance(6) {
                StrategyKind::ALL[rng.below(StrategyKind::ALL.len() as u64) as usize]
            } else {
                StrategyKind::Repair
            };
            let wave_count = if rng.chance(6) { 2 + rng.below(3) } else { 1 };
            let waves = (0..wave_count)
                .map(|wave| Wave {
                    wave,
                    action: if rng.chance(6) {
                        WaveAction::ALL[rng.below(WaveAction::ALL.len() as u64) as usize]
                    } else {
                        WaveAction::Repair
                    },
                    max_fan_out: (!rng.chance(3)).then(|| 1 + rng.below(9)),
                    verification_plan_ref: rng.chance(8).then(|| "plan:p".to_string()),
                })
                .collect();
            let mut termination = Termination::ALL.to_vec();
            rng.shuffle(&mut termination);
            termination.truncate(1 + rng.below(Termination::ALL.len() as u64) as usize);
            let profile = IntelligenceStrategyProfile {
                strategy_ref: "strategy:s".into(),
                kind,
                bounds: StrategyBounds {
                    max_depth: near(&mut rng, 0),
                    max_concurrent_children: near(&mut rng, 1),
                    max_iterations: 1 + rng.below(1 << 30),
                    max_retries: near(&mut rng, 0),
                },
                waves,
                termination,
                mandatory_obligation_refs: obligations(),
            };
            assert_mapping(&profile, &format!("seed {seed}, profile {n}: {profile:?}"));
        }
    }
}

#[test]
fn hand_built_profiles_below_the_schema_minimums_are_refused_too() {
    let mut no_iterations = repair(1, Some(1));
    no_iterations.bounds.max_iterations = 0;
    assert_eq!(
        refused(repair_flags(&no_iterations)).1,
        "bounds.max_iterations"
    );
    let mut no_fan = repair(1, Some(1));
    no_fan.waves[0].max_fan_out = Some(0);
    assert_eq!(refused(repair_flags(&no_fan)).1, "waves[0].max_fan_out");
}

#[test]
fn the_baseline_is_the_profile_with_one_iteration_and_one_candidate() {
    for fan_out in [None, Some(1), Some(5)] {
        let profile = repair(9, fan_out);
        let baseline = baseline_profile(&profile).unwrap();
        assert_eq!(
            repair_flags(&baseline).unwrap(),
            RepairFlags {
                max_proposals: 1,
                candidates: 1
            }
        );
        // Nothing else moved.
        let mut expected = profile.clone();
        expected.bounds.max_iterations = 1;
        expected.waves[0].max_fan_out = Some(1);
        assert_eq!(baseline, expected);
        assert_eq!(baseline.termination, profile.termination);
        assert_eq!(
            baseline.mandatory_obligation_refs,
            profile.mandatory_obligation_refs
        );
        baseline.canonical_bytes().unwrap();
    }
}
