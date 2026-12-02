//! FI-10: the weight-space core compiler.
//!
//! Every qualification here except one runs over a domain of at most 2^16
//! points; `the_exhaustive_threshold_is_two_to_the_twenty` is the one run at
//! the limit, on a one-gate circuit.

mod common;

use std::collections::HashMap;
use std::fmt::Debug;

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use axon_forge_intel::attach::evidence_payload;
use axon_forge_intel::contracts::{
    document_ref, is_ref, validate_and_check, Contract, ContractKind, Dtype, EvidenceClass,
    EvidenceKind, Exactness, ExecutionStatus, Lowering, ForgePrimitiveManifest, NumericProfile,
    OverflowPolicy, ReaderKind, RuntimeSeamCapabilities, SeamOperations, Support,
    VerificationStatus, WeightSpaceCore, WireType, WriterKind,
};
use axon_forge_intel::error::ForgeError;
use axon_forge_intel::ws::example::{
    bracket_depth, bracket_depth_circuit, bracket_depth_request, tokens, BracketDepthReference,
    CLOSE, OPEN, OTHER,
};
use axon_forge_intel::ws::{
    certify, compile_core, core_document, exact_integer_limit, fit_binding, native,
    needed_operations, qualify, sparse, Circuit, CoreCompilation, CoreEvidence, CoreRequest,
    CoreSource, Decimal, Domain, DomainInput, EvalError, Fault, Gate, Method, NeededOperation, Op,
    Qualification, QualificationObservation, SamplePlan, SparseProgram, Term, Verdict, Wire,
    WireSpec, EXHAUSTIVE_LIMIT,
};

use common::{pkg_dir, read_json, scrambled_text, SplitMix64, SEEDS};

// ------------------------------------------------------------------ helpers

fn profile(dtype: Dtype) -> NumericProfile {
    NumericProfile {
        dtype,
        overflow_policy: OverflowPolicy::Reject,
        max_abs_intermediate: None,
    }
}

fn int(min: i64, max: i64) -> WireSpec {
    WireSpec::BoundedInt { min, max }
}

fn dec(text: &str) -> Decimal {
    Decimal::parse(text).unwrap_or_else(|| panic!("not a decimal: {text}"))
}

fn source(circuit: Circuit, dtype: Dtype) -> CoreSource {
    CoreSource {
        circuit,
        numeric_profile: profile(dtype),
        domain: None,
        sample: None,
    }
}

fn range(min: i64, max: i64) -> Domain {
    Domain {
        inputs: vec![DomainInput { min, max }],
    }
}

/// The refusal reason, after checking which operation refused which field.
#[track_caller]
fn refusal<T: Debug>(result: Result<T, ForgeError>, operation: &str, field: &str) -> String {
    match result {
        Err(ForgeError::Refused {
            operation: op,
            field: f,
            reason,
        }) => {
            assert_eq!((op, f.as_str()), (operation, field), "{reason}");
            reason
        }
        other => panic!("expected {operation} to refuse {field}, got {other:?}"),
    }
}

#[track_caller]
fn disagreement(qualification: &Qualification) -> &axon_forge_intel::ws::Disagreement {
    match &qualification.verdict {
        Verdict::NotExact(disagreement) => disagreement,
        Verdict::Exact(exactness) => panic!("expected a disagreement, got {exactness}"),
    }
}

fn fixture_base(kind: &str) -> Value {
    read_json(&pkg_dir().join("conformance/fixtures.json"))["bases"][kind].clone()
}

/// A `weight_space_core` manifest with a native reference implementation.
fn manifest() -> ForgePrimitiveManifest {
    let mut doc = fixture_base("forge-primitive-manifest");
    doc["id"] = json!("ws.bracket_depth");
    doc["kind"] = json!("weight_space_core");
    let manifest = ForgePrimitiveManifest::from_value(&doc).unwrap();
    manifest.check().unwrap();
    manifest
}

fn evidence_ref() -> String {
    format!("cl22:{}", "a".repeat(64))
}

fn evidence() -> CoreEvidence {
    CoreEvidence {
        id: "ws.bracket_depth.core".to_string(),
        revision: "1".to_string(),
        manifest: manifest(),
        exactness_evidence_refs: vec![evidence_ref()],
    }
}

/// `y = x + 1` for `x` in `0..=max_input`.
fn successor(max_input: i64) -> Circuit {
    Circuit {
        wires: vec![
            Wire::input("x", int(0, max_input)),
            Wire::affine(
                "y",
                int(1, max_input + 1),
                Decimal::int(1),
                &[("x", Decimal::int(1))],
            ),
        ],
        outputs: vec!["y".to_string()],
    }
}

fn successor_reference(inputs: &[i64], outputs: &mut [i64]) -> bool {
    outputs[0] = inputs[0] + 1;
    true
}

/// A direct evaluation of an integer source circuit, by name. It reads the
/// source form only: not the typed circuit, not a lowering.
fn eval_source(circuit: &Circuit, inputs: &[i64]) -> Vec<i64> {
    let mut values: HashMap<&str, i64> = HashMap::new();
    let mut next = inputs.iter();
    for wire in &circuit.wires {
        let value = match &wire.gate {
            Gate::Input => *next.next().expect("one value per input"),
            Gate::Relu { input } => values[input.as_str()].max(0),
            Gate::Affine { bias, terms } => {
                assert_eq!(bias.scale(), 0);
                terms.iter().fold(bias.mantissa(), |sum, term| {
                    assert_eq!(term.coeff.scale(), 0);
                    sum + term.coeff.mantissa() * values[term.wire.as_str()]
                })
            }
        };
        values.insert(&wire.name, value);
    }
    circuit
        .outputs
        .iter()
        .map(|name| values[name.as_str()])
        .collect()
}

/// A generated integer circuit with the range each wire can take, computed
/// here by interval arithmetic and declared with some slack.
struct Generated {
    circuit: Circuit,
    /// The tight interval of each wire.
    tight: Vec<(i64, i64)>,
}

fn generated_circuit(rng: &mut SplitMix64) -> Generated {
    let mut wires: Vec<Wire> = Vec::new();
    let mut tight: Vec<(i64, i64)> = Vec::new();
    for i in 0..1 + rng.below(3) {
        if rng.chance(4) {
            wires.push(Wire::input(format!("in{i}"), WireSpec::Bool));
            tight.push((0, 1));
        } else {
            let min = -(rng.below(9) as i64);
            let max = min + rng.below(13) as i64;
            wires.push(Wire::input(format!("in{i}"), int(min, max)));
            tight.push((min, max));
        }
    }
    for g in 0..1 + rng.below(10) {
        let name = format!("g{g}");
        let slack = |rng: &mut SplitMix64, (low, high): (i64, i64)| {
            int(low - rng.below(3) as i64, high + rng.below(3) as i64)
        };
        if rng.chance(3) {
            let from = rng.below(wires.len() as u64) as usize;
            let interval = (tight[from].0.max(0), tight[from].1.max(0));
            let input = wires[from].name.clone();
            wires.push(Wire::relu(name, slack(rng, interval), &input));
            tight.push(interval);
        } else {
            let mut order: Vec<usize> = (0..wires.len()).collect();
            rng.shuffle(&mut order);
            order.truncate(1 + rng.below(3) as usize);
            let bias = rng.below(11) as i64 - 5;
            let (mut low, mut high) = (bias, bias);
            let mut terms = Vec::new();
            for from in order {
                let coeff = rng.below(7) as i64 - 3;
                let (a, b) = (coeff * tight[from].0, coeff * tight[from].1);
                low += a.min(b);
                high += a.max(b);
                terms.push(Term {
                    wire: wires[from].name.clone(),
                    coeff: Decimal::int(coeff),
                });
            }
            wires.push(Wire {
                name,
                spec: slack(rng, (low, high)),
                gate: Gate::Affine {
                    bias: Decimal::int(bias),
                    terms,
                },
            });
            tight.push((low, high));
        }
    }
    let last = wires.len() - 1;
    let mut outputs = vec![wires[last].name.clone()];
    let other = rng.below(last as u64) as usize;
    if rng.chance(2) {
        outputs.push(wires[other].name.clone());
    }
    Generated {
        circuit: Circuit { wires, outputs },
        tight,
    }
}

fn generated_point(circuit: &Circuit, rng: &mut SplitMix64) -> Vec<i64> {
    circuit
        .wires
        .iter()
        .filter(|w| w.gate == Gate::Input)
        .map(|w| match w.spec {
            WireSpec::Bool => rng.below(2) as i64,
            WireSpec::BoundedInt { min, max } => min + rng.below((max - min + 1) as u64) as i64,
            WireSpec::FixedDecimal { .. } => unreachable!("generated circuits are integer"),
        })
        .collect()
}

/// The points of `tokens` bracket tokens in the order `qualify` enumerates:
/// lexicographic, the last token fastest.
fn token_points(tokens: u32) -> impl Iterator<Item = Vec<i64>> {
    (0..3_u32.pow(tokens)).map(move |index| {
        (0..tokens)
            .map(|position| {
                let digit = index / 3_u32.pow(tokens - 1 - position) % 3;
                i64::from(digit) - 1
            })
            .collect()
    })
}

// ----------------------------------------------------------------------- IR

fn fixed_point_circuit() -> Circuit {
    let fixed = |min: &str, max: &str| WireSpec::FixedDecimal {
        scale: 2,
        min: dec(min),
        max: dec(max),
    };
    Circuit {
        wires: vec![
            Wire::input("x", int(0, 40)),
            Wire::input("flag", WireSpec::Bool),
            Wire::affine(
                "scaled",
                fixed("0.5", "10.75"),
                dec("0.5"),
                &[("x", dec("0.25")), ("flag", dec("0.25"))],
            ),
            Wire::affine(
                "shifted",
                fixed("-4.5", "5.75"),
                dec("-5"),
                &[("scaled", Decimal::int(1))],
            ),
            Wire::relu("clipped", fixed("0", "5.75"), "shifted"),
        ],
        outputs: vec!["clipped".to_string()],
    }
}

#[test]
fn the_ir_types_wires_and_resolves_fixed_point_to_integers() {
    let circuit = fixed_point_circuit();
    let typed = circuit.check().unwrap();
    assert_eq!(
        typed.wire_types(),
        [WireType::Bool, WireType::BoundedInt, WireType::FixedDecimal]
    );
    let scaled = &typed.wires()[2];
    assert_eq!(
        (scaled.scale(), scaled.min(), scaled.max()),
        (2, 50, 1075),
        "a fixed-point wire carries value * 10^scale"
    );
    assert_eq!(
        scaled.op(),
        &Op::Affine {
            bias: 50,
            terms: vec![(0, 25), (1, 25)]
        }
    );
    assert_eq!(typed.wires()[4].op(), &Op::Relu { input: 3 });
    assert_eq!(
        typed.wires().iter().map(|w| w.depth()).collect::<Vec<_>>(),
        [0, 0, 1, 2, 3]
    );
    assert_eq!((typed.inputs(), typed.outputs()), (&[0, 1][..], &[4][..]));

    // 0.5 + 0.25 * 30 + 0.25 * 1 - 5 = 3.25; 0.5 + 0.25 * 3 - 5 is below zero.
    let program = native::lower(&typed);
    assert_eq!(program.run(&[30, 1]), Ok(vec![325]));
    assert_eq!(program.run(&[3, 0]), Ok(vec![0]));
    for dtype in [Dtype::Int64, Dtype::Fp32, Dtype::Fp64] {
        let tensor = sparse::lower(&typed, dtype);
        assert_eq!(tensor.layers.len(), 3, "one layer per circuit depth");
        assert_eq!(tensor.run(&[30, 1]), Ok(vec![325]), "{dtype}");
    }

    // The bound is by hand: |-500| + 1 * (50 + 25 * 40 + 25 * 1) = 1575.
    let certificate = certify(&typed, &profile(Dtype::Fp32)).unwrap();
    assert_eq!(
        certificate.numeric_profile().max_abs_intermediate,
        Some("1575".to_string())
    );
    assert_eq!(certificate.wires[3].proved, (-450, 575));

    // Outside the declared input range nothing is computed.
    assert_eq!(
        program.run(&[41, 0]),
        Err(EvalError::InputOutOfRange { input: 0 })
    );
    assert_eq!(
        program.run(&[1]),
        Err(EvalError::Arity {
            expected: 2,
            found: 1
        })
    );
}

#[test]
fn the_ir_refuses_an_ill_typed_circuit() {
    let base = || Circuit {
        wires: vec![
            Wire::input("x", int(0, 4)),
            Wire::affine("y", int(0, 8), Decimal::ZERO, &[("x", Decimal::int(2))]),
            Wire::relu("z", int(0, 8), "y"),
        ],
        outputs: vec!["z".to_string()],
    };
    base().check().unwrap();
    let y_terms = |terms: &[(&str, Decimal)]| Wire::affine("y", int(0, 8), Decimal::ZERO, terms);
    let half = dec("0.5");
    type Edit = Box<dyn Fn(&mut Circuit)>;
    let cases: Vec<(&str, &str, Edit)> = vec![
        (
            "a gate reads a later wire",
            "wires[1].gate.terms[0].wire",
            Box::new(move |c| c.wires[1] = y_terms(&[("z", Decimal::int(2))])),
        ),
        (
            "a gate reads itself",
            "wires[1].gate.terms[0].wire",
            Box::new(move |c| c.wires[1] = y_terms(&[("y", Decimal::int(2))])),
        ),
        (
            "a name is declared twice",
            "wires[2].name",
            Box::new(|c| c.wires[2].name = "x".to_string()),
        ),
        (
            "a name is empty",
            "wires[0].name",
            Box::new(|c| c.wires[0].name = String::new()),
        ),
        (
            "a ReLU changes the scale",
            "wires[2].gate.input",
            Box::new(|c| {
                c.wires[2].spec = WireSpec::FixedDecimal {
                    scale: 1,
                    min: Decimal::ZERO,
                    max: Decimal::int(8),
                }
            }),
        ),
        (
            "a coefficient needs rounding",
            "wires[1].gate.terms[0].coeff",
            Box::new(move |c| c.wires[1] = y_terms(&[("x", half)])),
        ),
        (
            "a bias needs rounding",
            "wires[1].gate.bias",
            Box::new(move |c| {
                c.wires[1] = Wire::affine("y", int(0, 8), half, &[("x", Decimal::int(2))])
            }),
        ),
        (
            "a range bound needs rounding",
            "wires[2].max",
            Box::new(|c| {
                c.wires[2].spec = WireSpec::FixedDecimal {
                    scale: 0,
                    min: Decimal::ZERO,
                    max: dec("8.5"),
                }
            }),
        ),
        (
            "a declared range is empty",
            "wires[0].min",
            Box::new(|c| c.wires[0].spec = int(5, 4)),
        ),
        (
            "a term repeats a wire",
            "wires[1].gate.terms[1].wire",
            Box::new(move |c| {
                c.wires[1] = y_terms(&[("x", Decimal::int(1)), ("x", Decimal::int(1))])
            }),
        ),
        (
            "there is no input gate",
            "wires",
            Box::new(|c| c.wires[0] = Wire::affine("x", int(0, 4), Decimal::ZERO, &[])),
        ),
        ("there is no wire", "wires", Box::new(|c| c.wires.clear())),
        (
            "an output names no wire",
            "outputs[0]",
            Box::new(|c| c.outputs = vec!["w".to_string()]),
        ),
        (
            "an output is listed twice",
            "outputs[1]",
            Box::new(|c| c.outputs = vec!["z".to_string(), "z".to_string()]),
        ),
        (
            "there is no output",
            "outputs",
            Box::new(|c| c.outputs.clear()),
        ),
    ];
    for (what, field, edit) in &cases {
        let mut circuit = base();
        edit(&mut circuit);
        let reason = refusal(circuit.check(), "ws.circuit", field);
        assert!(!reason.is_empty(), "{what}");
    }

    // The JSON form: a wire type the IR does not build, and an unknown key.
    let mut doc = base().to_value();
    doc["wires"][0]["type"] = json!("one_hot_symbol");
    refusal(Circuit::from_value(&doc), "ws.circuit", "$.wires[0].type");
    let mut doc = base().to_value();
    doc["wires"][1]["gate"]["weights"] = json!([]);
    match Circuit::from_value(&doc) {
        Err(ForgeError::Schema { kind, path, .. }) => {
            assert_eq!(
                (kind, path.as_str()),
                ("ws-core-source", "$.wires[1].gate.weights")
            )
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn the_ir_digest_is_reproducible_and_tracks_the_coefficients() {
    let circuit = fixed_point_circuit();
    let typed = circuit.check().unwrap();
    let canonical = axon_canonical::canonical_bytes(&circuit.to_value()).unwrap();
    assert_eq!(
        typed.ir_digest(),
        format!("sha256:{:x}", Sha256::digest(&canonical)),
        "the digest is of the canonical serialization"
    );

    // Key order, whitespace and the spelling of a decimal do not change it.
    for seed in SEEDS {
        let mut rng = SplitMix64::new(seed);
        let mut doc = circuit.to_value();
        doc["wires"][2]["gate"]["bias"] = json!("0.500");
        doc["wires"][3]["gate"]["terms"][0]["coeff"] = json!("1.0");
        let text = scrambled_text(&doc, &mut rng);
        let read = Circuit::from_value(&axon_canonical::parse_value(&text).unwrap()).unwrap();
        assert_eq!(read, circuit, "seed {seed:#x}");
        assert_eq!(
            read.check().unwrap().ir_digest(),
            typed.ir_digest(),
            "seed {seed:#x}"
        );
    }

    // A changed coefficient is another circuit.
    let mut changed = circuit.clone();
    changed.wires[3] = Wire::affine(
        "shifted",
        circuit.wires[3].spec,
        dec("-4.99"),
        &[("scaled", Decimal::int(1))],
    );
    assert_ne!(changed.check().unwrap().ir_digest(), typed.ir_digest());
}

// ------------------------------------------------------------------- bounds

#[test]
fn the_bounds_pass_refuses_a_wire_that_can_overflow() {
    let doubled = |min: i64, max: i64| Circuit {
        wires: vec![
            Wire::input("x", int(-3, 10)),
            Wire::affine("y", int(min, max), Decimal::ZERO, &[("x", Decimal::int(2))]),
        ],
        outputs: vec!["y".to_string()],
    };
    let typed = |min, max| doubled(min, max).check().unwrap();

    let certificate = certify(&typed(-6, 20), &profile(Dtype::Int64)).unwrap();
    assert_eq!(certificate.wires[1].proved, (-6, 20));
    assert_eq!(certificate.max_abs_intermediate, 20);

    let reason = refusal(
        certify(&typed(-6, 19), &profile(Dtype::Int64)),
        "ws.bounds",
        "wires.y",
    );
    assert!(reason.contains("[-6, 20]"), "{reason}");
    refusal(
        certify(&typed(-5, 20), &profile(Dtype::Int64)),
        "ws.bounds",
        "wires.y",
    );

    // `compile_core` stops at the same place and returns nothing.
    refusal(
        compile_core(
            &source(doubled(-6, 19), Dtype::Int64),
            &|i: &[i64], o: &mut [i64]| {
                o[0] = 2 * i[0];
                true
            },
        ),
        "ws.bounds",
        "wires.y",
    );

    // A wire that is in range for a reason intervals cannot see is refused
    // too: the pass is sound, not complete. `relu(x) - relu(x - 4)` is in
    // [0, 4] and its interval is [-6, 10].
    let clamp = Circuit {
        wires: vec![
            Wire::input("x", int(-3, 10)),
            Wire::relu("p", int(0, 10), "x"),
            Wire::affine("m", int(-7, 6), Decimal::int(-4), &[("x", Decimal::int(1))]),
            Wire::relu("q", int(0, 6), "m"),
            Wire::affine(
                "c",
                int(0, 4),
                Decimal::ZERO,
                &[("p", Decimal::int(1)), ("q", Decimal::int(-1))],
            ),
        ],
        outputs: vec!["c".to_string()],
    };
    let reason = refusal(
        certify(&clamp.check().unwrap(), &profile(Dtype::Int64)),
        "ws.bounds",
        "wires.c",
    );
    assert!(reason.contains("[-6, 10]"), "{reason}");
}

#[test]
fn the_bounds_pass_refuses_an_intermediate_past_the_numeric_profile() {
    assert_eq!(exact_integer_limit(Dtype::Fp32), 1 << 24);
    assert_eq!(exact_integer_limit(Dtype::Fp64), 1 << 53);
    assert_eq!(exact_integer_limit(Dtype::Int64), i64::MAX as u64);

    // y reaches 2^24 + 1: exact in int64 and fp64, not in fp32.
    let typed = successor(1 << 24).check().unwrap();
    for dtype in [Dtype::Int64, Dtype::Fp64] {
        let certificate = certify(&typed, &profile(dtype)).unwrap();
        assert_eq!(certificate.max_abs_intermediate, (1 << 24) + 1);
    }
    let reason = refusal(
        certify(&typed, &profile(Dtype::Fp32)),
        "ws.bounds",
        "numeric_profile.max_abs_intermediate",
    );
    assert!(reason.contains("16777217"), "{reason}");
    // One less and fp32 is proved.
    certify(
        &successor((1 << 24) - 1).check().unwrap(),
        &profile(Dtype::Fp32),
    )
    .unwrap();

    // A declared bound is a limit of its own, and cannot exceed the dtype's.
    let declared = |dtype, bound: &str| NumericProfile {
        max_abs_intermediate: Some(bound.to_string()),
        ..profile(dtype)
    };
    let small = successor(1000).check().unwrap();
    certify(&small, &declared(Dtype::Fp32, "1001")).unwrap();
    refusal(
        certify(&small, &declared(Dtype::Fp32, "1000")),
        "ws.bounds",
        "numeric_profile.max_abs_intermediate",
    );
    refusal(
        certify(&small, &declared(Dtype::Fp32, "16777217")),
        "ws.bounds",
        "numeric_profile.max_abs_intermediate",
    );

    // 64-bit arithmetic is not allowed to wrap either: 2^62 * 4 = 2^64.
    let wide = Circuit {
        wires: vec![
            Wire::input("x", int(0, 4)),
            Wire::affine(
                "y",
                int(0, i64::MAX),
                Decimal::ZERO,
                &[("x", Decimal::int(1 << 62))],
            ),
        ],
        outputs: vec!["y".to_string()],
    };
    refusal(
        certify(&wide.check().unwrap(), &profile(Dtype::Int64)),
        "ws.bounds",
        "numeric_profile.max_abs_intermediate",
    );

    // The IR has no saturating or wrapping gate, so those policies are refused.
    for policy in [OverflowPolicy::Saturate, OverflowPolicy::WrapDeclared] {
        refusal(
            certify(
                &small,
                &NumericProfile {
                    overflow_policy: policy,
                    ..profile(Dtype::Int64)
                },
            ),
            "ws.bounds",
            "numeric_profile.overflow_policy",
        );
    }
}

/// Measured: of 200 generated circuits, 190 have a gate whose declared range
/// can be made one step too tight. A run that finds fewer than this is not
/// exercising the refusal.
const TIGHTENED_FLOOR: usize = 180;

#[test]
fn the_bounds_certificate_is_sound_on_generated_circuits() {
    let mut tightened = 0;
    for seed in SEEDS {
        let mut rng = SplitMix64::new(seed);
        for round in 0..25 {
            let at = format!("seed {seed:#x} round {round}");
            let Generated { circuit, tight } = generated_circuit(&mut rng);
            let typed = circuit.check().unwrap_or_else(|e| panic!("{at}: {e}"));
            let certificate =
                certify(&typed, &profile(Dtype::Int64)).unwrap_or_else(|e| panic!("{at}: {e}"));
            assert_eq!(certificate.ir_digest, typed.ir_digest(), "{at}");
            let proved: Vec<(i64, i64)> = certificate.wires.iter().map(|w| w.proved).collect();
            assert_eq!(proved, tight, "{at}: the proved ranges");
            let widest = tight
                .iter()
                .map(|(low, high)| low.unsigned_abs().max(high.unsigned_abs()))
                .max()
                .unwrap();
            assert!(certificate.max_abs_intermediate >= widest, "{at}");

            // No run leaves the proved ranges.
            let program = native::lower(&typed);
            let mut runner = program.runner().unwrap();
            let mut outputs = vec![0; circuit.outputs.len()];
            for _ in 0..20 {
                let point = generated_point(&circuit, &mut rng);
                runner
                    .run(&point, &mut outputs)
                    .unwrap_or_else(|e| panic!("{at}: {point:?}: {e}"));
                for (slot, value) in runner.slots().iter().enumerate() {
                    assert!(
                        (tight[slot].0..=tight[slot].1).contains(value),
                        "{at}: {point:?}: wire {slot} is {value}, proved {:?}",
                        tight[slot]
                    );
                }
            }

            // Declaring one gate a single step tighter than its interval is an
            // overflow the pass must refuse.
            let candidates: Vec<usize> = (0..circuit.wires.len())
                .filter(|i| circuit.wires[*i].gate != Gate::Input && tight[*i].0 < tight[*i].1)
                .collect();
            if candidates.is_empty() {
                continue;
            }
            let victim = candidates[rng.below(candidates.len() as u64) as usize];
            let mut narrow = circuit.clone();
            let WireSpec::BoundedInt { min, max } = narrow.wires[victim].spec else {
                unreachable!("generated gates are bounded integers")
            };
            narrow.wires[victim].spec = if rng.chance(2) {
                int(min, tight[victim].1 - 1)
            } else {
                int(tight[victim].0 + 1, max)
            };
            refusal(
                certify(&narrow.check().unwrap(), &profile(Dtype::Int64)),
                "ws.bounds",
                &format!("wires.{}", circuit.wires[victim].name),
            );
            tightened += 1;
        }
    }
    assert!(
        tightened >= TIGHTENED_FLOOR,
        "{tightened} circuits tightened"
    );
}

/// Measured: all 200 generated circuits are provable in fp32 (their
/// intermediates stay far below 2^24).
const FP32_FLOOR: usize = 190;

#[test]
fn both_lowerings_agree_with_a_direct_evaluation_on_generated_circuits() {
    let mut in_fp32 = 0;
    for seed in SEEDS {
        let mut rng = SplitMix64::new(seed);
        for round in 0..25 {
            let at = format!("seed {seed:#x} round {round}");
            let Generated { circuit, .. } = generated_circuit(&mut rng);
            let typed = circuit.check().unwrap();
            certify(&typed, &profile(Dtype::Int64)).unwrap();
            let program = native::lower(&typed);
            let mut tensors = vec![
                sparse::lower(&typed, Dtype::Int64),
                sparse::lower(&typed, Dtype::Fp64),
            ];
            // A float profile is exact where the bounds pass proves it.
            if certify(&typed, &profile(Dtype::Fp32)).is_ok() {
                tensors.push(sparse::lower(&typed, Dtype::Fp32));
                in_fp32 += 1;
            }
            for _ in 0..20 {
                let point = generated_point(&circuit, &mut rng);
                let expected = Ok(eval_source(&circuit, &point));
                assert_eq!(program.run(&point), expected, "{at}: native at {point:?}");
                for tensor in &tensors {
                    assert_eq!(
                        tensor.run(&point),
                        expected,
                        "{at}: sparse {} at {point:?}",
                        tensor.dtype
                    );
                }
            }
        }
    }
    assert!(in_fp32 >= FP32_FLOOR, "{in_fp32} circuits provable in fp32");
}

// ------------------------------------------------------------------ example

#[test]
fn the_bracket_depth_reference_counts_as_written_by_hand() {
    assert_eq!(tokens("(a)"), [OPEN, OTHER, CLOSE]);
    for (max_depth, text, expected) in [
        (3, "", (0, true)),
        (3, "(()())", (0, true)),
        (3, "((x", (2, true)),
        (3, "(((", (3, true)),
        // The fourth opening bracket meets the maximum depth and is not counted.
        (3, "(((()", (2, false)),
        (2, "(((", (2, false)),
        // A closing bracket at depth 0 is not counted.
        (3, ")(", (1, false)),
        (3, "())", (0, false)),
        (1, "()()", (0, true)),
        (0, "x", (0, true)),
        (0, "(", (0, false)),
    ] {
        assert_eq!(
            bracket_depth(max_depth, &tokens(text)),
            Some(expected),
            "{text:?} to depth {max_depth}"
        );
    }
    assert_eq!(bracket_depth(3, &[OPEN, 2]), None, "2 is not a token");

    // As a reference it is undefined, not wrong, outside its contract.
    use axon_forge_intel::ws::NativeReference;
    let reference = BracketDepthReference { max_depth: 3 };
    let mut outputs = [9, 9];
    assert!(reference.eval(&tokens("(()"), &mut outputs));
    assert_eq!(outputs, [1, 1]);
    assert!(!reference.eval(&[5], &mut outputs));
    assert!(!reference.eval(&[OPEN], &mut [0]));
}

#[test]
fn the_example_is_proved_by_exhaustive_three_way_agreement() {
    // 3^10 = 59049 points, each run through both lowerings and the reference.
    let compilation = bracket_depth_request(10, 3, Dtype::Int64)
        .compile()
        .unwrap();
    let observation = &compilation.observation;
    let qualification = &observation.qualification;
    assert_eq!(qualification.domain.points(), 59_049);
    assert!(qualification.domain.points() <= 1 << 16);
    assert_eq!(qualification.method, Method::Exhaustive);
    assert_eq!(qualification.points_tested, 59_049);
    assert_eq!(
        qualification.verdict,
        Verdict::Exact(Exactness::ProvedWithinDomain)
    );
    assert_eq!(observation.verification_status(), VerificationStatus::Pass);
    assert_eq!(
        observation.lowerings,
        [Lowering::NativeInteger, Lowering::SparseTensor]
    );
    // Run in this process, with no receipt: agreement between executions.
    assert_eq!(observation.evidence_class(), EvidenceClass::E2);

    // The lowerings are the ones that were compared.
    let body = &compilation.body;
    let text = "(()(()))()";
    assert_eq!(body.native_integer.run(&tokens(text)), Ok(vec![0, 1]));
    assert_eq!(
        body.sparse_tensor.run(&tokens("((((xxxxxx")),
        Ok(vec![3, 0])
    );
    assert_eq!(body.sparse_tensor.dtype, Dtype::Int64);

    // The float profiles, on a smaller instance: the bound is proved, so the
    // float lowering is exact on every point.
    for dtype in [Dtype::Fp32, Dtype::Fp64] {
        let compilation = bracket_depth_request(6, 2, dtype).compile().unwrap();
        let qualification = &compilation.observation.qualification;
        assert_eq!(qualification.points_tested, 729, "{dtype}");
        assert_eq!(
            qualification.verdict,
            Verdict::Exact(Exactness::ProvedWithinDomain),
            "{dtype}"
        );
        assert_eq!(compilation.body.sparse_tensor.dtype, dtype);
        // The widest intermediate is `1 - faults`. The proved fault sum is 10,
        // not the 12 terms it has: the pass proves that neither of the first
        // two opening brackets can meet the maximum depth of 2.
        assert_eq!(compilation.body.certificate.max_abs_intermediate, 11);
    }

    // Compiling is a function of its input.
    let again = bracket_depth_request(6, 2, Dtype::Fp32).compile().unwrap();
    assert_eq!(
        again,
        bracket_depth_request(6, 2, Dtype::Fp32).compile().unwrap()
    );
}

/// The slot of a wire: its index in the source circuit.
fn slot(circuit: &Circuit, name: &str) -> u32 {
    circuit.wires.iter().position(|w| w.name == name).unwrap() as u32
}

/// The layer and row of a sparse program that write `slot`.
fn row_of(program: &SparseProgram, slot: u32) -> (usize, usize) {
    program
        .layers
        .iter()
        .enumerate()
        .find_map(|(layer, l)| Some((layer, l.rows.iter().position(|r| *r == slot)?)))
        .unwrap()
}

/// Measured: of 96 generated edits of the sparse lowering, 78 change an output
/// somewhere in the domain. The rest change none: for example a coefficient
/// on `over1`, which is always 0, or a ReLU added to a depth row, which is
/// never negative.
const VISIBLE_EDITS_FLOOR: usize = 70;

#[test]
fn a_wrong_sparse_lowering_is_caught() {
    const TOKENS: u32 = 5;
    const MAX_DEPTH: u32 = 2;
    let request = bracket_depth_request(TOKENS, MAX_DEPTH, Dtype::Int64);
    let compilation = request.compile().unwrap();
    let body = &compilation.body;
    let reference = BracketDepthReference {
        max_depth: MAX_DEPTH,
    };
    let domain = Domain::declared(&request.source.circuit.check().unwrap());
    let run = |tensor: &SparseProgram| {
        qualify(&body.native_integer, tensor, &reference, &domain, None).unwrap()
    };
    assert_eq!(
        run(&body.sparse_tensor).verdict,
        Verdict::Exact(Exactness::ProvedWithinDomain)
    );

    // A coefficient: the second token counts twice.
    let mut wrong = body.sparse_tensor.clone();
    let (layer, row) = row_of(&wrong, slot(&request.source.circuit, "s2"));
    let entry = wrong.layers[layer].row_ptr[row] as usize + 1;
    assert_eq!(
        wrong.layers[layer].cols[entry],
        slot(&request.source.circuit, "x2")
    );
    wrong.layers[layer].vals[entry] = 2;
    let qualification = run(&wrong);
    let found = disagreement(&qualification);
    assert_eq!(found.fault(), Fault::SparseTensor);
    // The enumeration starts at every token CLOSE and moves the last token
    // fastest. A first CLOSE clears `within` on both sides, so the doubled
    // second token has to show in the depth: `)(` leaves the wrong lowering
    // at 2 and the reference at 1, and the first tail that does not bring
    // both back to 0 is `)  `.
    assert_eq!(found.point, tokens(")()  "));
    assert_eq!(found.reference, Ok(vec![0, 0]));
    assert_eq!(found.native_integer, Ok(vec![0, 0]));
    assert_eq!(found.sparse_tensor, Ok(vec![1, 0]));
    assert_eq!(qualification.exactness(), None);
    // The point's index in that order, base 3 with CLOSE as digit 0, plus one.
    assert_eq!(qualification.points_tested, 2 * 27 + 3 + 1 + 1);

    // A dropped ReLU: a closing bracket at depth 0 goes below zero.
    let mut wrong = body.sparse_tensor.clone();
    let (layer, row) = row_of(&wrong, slot(&request.source.circuit, "p1"));
    assert!(wrong.layers[layer].relu[row]);
    wrong.layers[layer].relu[row] = false;
    let qualification = run(&wrong);
    let found = disagreement(&qualification);
    assert_eq!(found.fault(), Fault::SparseTensor);
    assert_eq!(found.point[0], CLOSE);

    // No document comes out of such an observation.
    let observation = QualificationObservation {
        qualification,
        ..compilation.observation.clone()
    };
    assert_eq!(observation.verification_status(), VerificationStatus::Fail);
    let reason = refusal(
        core_document(body, &observation, &evidence()),
        "ws.core_document",
        "observation.qualification",
    );
    assert!(reason.contains("not exact"), "{reason}");

    // Generated edits. Each verdict is checked against a comparison made
    // here, point by point, of the edited lowering with the hand-written
    // function: a visible edit is caught at its first point, an invisible one
    // is not reported.
    let mut visible = 0;
    for seed in SEEDS {
        let mut rng = SplitMix64::new(seed);
        for round in 0..12 {
            let mut edited = body.sparse_tensor.clone();
            let layer =
                &mut edited.layers[rng.below(body.sparse_tensor.layers.len() as u64) as usize];
            let step = if rng.chance(2) { 1 } else { -1 };
            let row = rng.below(layer.rows.len() as u64) as usize;
            let what = match rng.below(3) {
                // The first layer is the constant `d0` alone: it has no entry.
                0 if !layer.vals.is_empty() => {
                    let entry = rng.below(layer.vals.len() as u64) as usize;
                    layer.vals[entry] += step;
                    format!("coefficient {entry} by {step}")
                }
                0 | 1 => {
                    layer.bias[row] += step;
                    format!("bias of row {row} by {step}")
                }
                _ => {
                    layer.relu[row] = !layer.relu[row];
                    format!("ReLU of row {row}")
                }
            };
            let at = format!("seed {seed:#x} round {round}: {what}");
            let expected = token_points(TOKENS).find_map(|point| {
                let (depth, within) = bracket_depth(MAX_DEPTH, &point).unwrap();
                let outcome = edited.run(&point);
                (outcome != Ok(vec![i64::from(depth), i64::from(within)]))
                    .then_some((point, outcome))
            });
            let qualification = run(&edited);
            match (&qualification.verdict, expected) {
                (Verdict::NotExact(found), Some((point, outcome))) => {
                    assert_eq!(found.point, point, "{at}");
                    assert_eq!(found.sparse_tensor, outcome, "{at}");
                    assert_eq!(found.fault(), Fault::SparseTensor, "{at}");
                    visible += 1;
                }
                (Verdict::Exact(Exactness::ProvedWithinDomain), None) => {}
                (verdict, expected) => panic!("{at}: {verdict:?}, expected {expected:?}"),
            }
        }
    }
    assert!(visible >= VISIBLE_EDITS_FLOOR, "{visible} visible edits");
}

#[test]
fn a_wrong_circuit_is_caught_although_its_lowerings_agree() {
    // A wiring mistake that every range still fits: the third token is added
    // to the depth before the second token instead of the depth after it.
    let mut request = bracket_depth_request(6, 2, Dtype::Int64);
    let position = slot(&request.source.circuit, "s3") as usize;
    let Gate::Affine { terms, .. } = &mut request.source.circuit.wires[position].gate else {
        panic!("s3 is an affine gate")
    };
    assert_eq!(terms[0].wire, "d2");
    terms[0].wire = "d1".to_string();

    // It type-checks, its bounds are proved, and it lowers.
    let compilation = request.compile().unwrap();
    let observation = &compilation.observation;
    assert_eq!(observation.verification_status(), VerificationStatus::Fail);
    assert_eq!(observation.exactness(), None);
    let found = disagreement(&observation.qualification);
    assert_eq!(found.fault(), Fault::Circuit);
    assert_eq!(
        found.native_integer, found.sparse_tensor,
        "the two lowerings agree with each other: parity alone would have passed"
    );
    assert_ne!(found.native_integer, found.reference);
    // The first point in enumeration order (every token CLOSE first, the last
    // token fastest) where the depth after the second token matters.
    assert_eq!(found.point, tokens(")(    "));
    assert_eq!(found.reference, Ok(vec![1, 0]));
    assert_eq!(found.native_integer, Ok(vec![0, 0]));

    // The lowerings do agree on every point; only the reference tells.
    let body = &compilation.body;
    for point in token_points(6) {
        assert_eq!(
            body.native_integer.run(&point),
            body.sparse_tensor.run(&point)
        );
    }

    let reason = refusal(
        compilation.document(&evidence()),
        "ws.core_document",
        "observation.qualification",
    );
    assert!(reason.contains("not exact"), "{reason}");
    // The failed run is still an observation, and its payload says FAIL.
    let failed = compilation
        .observation
        .observation("ws.bracket_depth.core@1");
    assert_eq!(failed.execution_status, ExecutionStatus::Success);
    assert_eq!(failed.verification_status, VerificationStatus::Fail);
    assert_eq!(
        evidence_payload(&failed, &evidence_ref())
            .unwrap()
            .verification_status,
        VerificationStatus::Fail
    );

    // A circuit built for another maximum depth is another function.
    let mut request = bracket_depth_request(6, 2, Dtype::Int64);
    request.source.circuit = bracket_depth_circuit(6, 3);
    let compilation = request.compile().unwrap();
    let found = disagreement(&compilation.observation.qualification);
    assert_eq!(found.fault(), Fault::Circuit);
    assert_eq!(found.point, tokens(")))((("));
    assert_eq!(found.reference, Ok(vec![2, 0]));
    assert_eq!(found.native_integer, Ok(vec![3, 0]));
}

// ------------------------------------------------------------ float profile

#[test]
fn a_float_profile_past_its_bound_is_reported_not_exact() {
    const BOUND: i64 = 1 << 24;
    let circuit = successor(BOUND + 8);

    // The compiler does not get as far as a lowering: the bound is unprovable.
    refusal(
        compile_core(&source(circuit.clone(), Dtype::Fp32), &successor_reference),
        "ws.bounds",
        "numeric_profile.max_abs_intermediate",
    );

    // Lowered anyway, the float program is exact up to its bound and reported
    // not exact at the first point past it: 2^24 + 1 is not an fp32 value.
    let typed = circuit.check().unwrap();
    let program = native::lower(&typed);
    let run = |dtype, domain: &Domain, sample| {
        qualify(
            &program,
            &sparse::lower(&typed, dtype),
            &successor_reference,
            domain,
            sample,
        )
        .unwrap()
    };
    assert_eq!(
        run(Dtype::Fp32, &range(BOUND - 1000, BOUND - 1), None).verdict,
        Verdict::Exact(Exactness::ProvedWithinDomain)
    );
    let qualification = run(Dtype::Fp32, &range(BOUND - 4, BOUND + 4), None);
    let found = disagreement(&qualification);
    assert_eq!(found.point, [BOUND]);
    assert_eq!(found.fault(), Fault::SparseTensor);
    assert_eq!(found.reference, Ok(vec![BOUND + 1]));
    assert_eq!(found.native_integer, Ok(vec![BOUND + 1]));
    assert_eq!(found.sparse_tensor, Ok(vec![BOUND]));
    assert_eq!(qualification.points_tested, 5);

    // The same points are exact in fp64 and in int64.
    for dtype in [Dtype::Fp64, Dtype::Int64] {
        assert_eq!(
            run(dtype, &range(BOUND - 4, BOUND + 4), None).verdict,
            Verdict::Exact(Exactness::ProvedWithinDomain),
            "{dtype}"
        );
    }

    // A sampled run over the whole range reports it as well, and never as a
    // weaker kind of exactness.
    let plan = Some(SamplePlan {
        seed: 7,
        points: 64,
    });
    let whole = range(0, BOUND + 8);
    let qualification = run(Dtype::Fp32, &whole, plan);
    assert!(matches!(qualification.method, Method::Sampled(_)));
    assert_eq!(disagreement(&qualification).fault(), Fault::SparseTensor);
    assert_eq!(qualification.exactness(), None);
    assert_eq!(
        run(Dtype::Int64, &whole, plan).verdict,
        Verdict::Exact(Exactness::EmpiricallyQualified)
    );

    // fp64 has the same edge at 2^53.
    const WIDE: i64 = 1 << 53;
    let typed = successor(WIDE + 8).check().unwrap();
    let qualification = qualify(
        &native::lower(&typed),
        &sparse::lower(&typed, Dtype::Fp64),
        &successor_reference,
        &range(WIDE - 2, WIDE + 2),
        None,
    )
    .unwrap();
    let found = disagreement(&qualification);
    assert_eq!(found.point, [WIDE]);
    assert_eq!(found.sparse_tensor, Ok(vec![WIDE]));

    // A float output outside the 64-bit range is an error, not the value a
    // saturating cast would give; the same program in int64 overflows.
    let mut huge = sparse::lower(&successor(8).check().unwrap(), Dtype::Fp32);
    huge.layers[0].vals[0] = i64::MAX;
    huge.layers[0].bias[0] = i64::MAX;
    assert_eq!(huge.run(&[8]), Err(EvalError::NotIntegral { output: 0 }));
    huge.dtype = Dtype::Int64;
    assert_eq!(huge.run(&[8]), Err(EvalError::Overflow { slot: 1 }));
    assert_eq!(huge.run(&[0]), Ok(vec![i64::MAX]));
    let mut broken = sparse::lower(&successor(8).check().unwrap(), Dtype::Fp32);
    broken.layers[0].row_ptr = vec![0, 7];
    assert_eq!(broken.run(&[1]), Err(EvalError::Malformed));
}

// ---------------------------------------------------------------- threshold

#[test]
fn the_exhaustive_threshold_is_two_to_the_twenty() {
    assert_eq!(EXHAUSTIVE_LIMIT, 1 << 20);
    let limit = EXHAUSTIVE_LIMIT as i64;
    // The trivial circuit: one input, one identity gate.
    let circuit = Circuit {
        wires: vec![
            Wire::input("x", int(0, limit)),
            Wire::affine("y", int(0, limit), Decimal::ZERO, &[("x", Decimal::int(1))]),
        ],
        outputs: vec!["y".to_string()],
    };
    let typed = circuit.check().unwrap();
    let program = native::lower(&typed);
    let tensor = sparse::lower(&typed, Dtype::Int64);
    let identity = |inputs: &[i64], outputs: &mut [i64]| {
        outputs[0] = inputs[0];
        true
    };
    let run = |domain: &Domain, sample| qualify(&program, &tensor, &identity, domain, sample);
    let plan = SamplePlan {
        seed: 2026,
        points: 1000,
    };

    // Exactly 2^20 points: enumerated, whatever plan is offered.
    let at_limit = run(&range(0, limit - 1), Some(plan)).unwrap();
    assert_eq!(at_limit.domain.points(), 1 << 20);
    assert_eq!(at_limit.method, Method::Exhaustive);
    assert_eq!(at_limit.points_tested, 1 << 20);
    assert_eq!(
        at_limit.verdict,
        Verdict::Exact(Exactness::ProvedWithinDomain)
    );
    assert!(at_limit.scope().starts_with("every point (1048576)"));

    // One point more: not enumerated. Without a plan there is no result.
    let above = range(0, limit);
    assert_eq!(above.points(), (1 << 20) + 1);
    let reason = refusal(run(&above, None), "ws.qualify", "sample");
    assert!(reason.contains("1048577"), "{reason}");
    refusal(
        run(&above, Some(SamplePlan { seed: 1, points: 0 })),
        "ws.qualify",
        "sample.points",
    );
    let sampled = run(&above, Some(plan)).unwrap();
    assert_eq!(sampled.method, Method::Sampled(plan));
    // The plan's points and the four boundary runs of a one-input domain.
    assert_eq!(sampled.points_tested, 1004);
    assert_eq!(
        sampled.verdict,
        Verdict::Exact(Exactness::EmpiricallyQualified)
    );
    assert!(
        sampled.scope().starts_with("the tested points only"),
        "{}",
        sampled.scope()
    );
    assert_eq!(run(&above, Some(plan)).unwrap(), sampled, "same seed");

    // A domain is inside the declared input ranges and has the input arity.
    refusal(run(&range(-1, 5), None), "ws.qualify", "domain[0]");
    refusal(run(&range(0, limit + 1), None), "ws.qualify", "domain[0]");
    refusal(run(&range(5, 4), None), "ws.qualify", "domain[0]");
    let two = Domain {
        inputs: vec![DomainInput { min: 0, max: 1 }; 2],
    };
    refusal(run(&two, None), "ws.qualify", "domain");
}

// ----------------------------------------------------------------- document

fn compiled_example() -> CoreCompilation {
    bracket_depth_request(6, 2, Dtype::Fp32).compile().unwrap()
}

fn document_text(document: &WeightSpaceCore) -> String {
    String::from_utf8(document.canonical_bytes().unwrap()).unwrap()
}

/// The schema layer's answer for a produced document with one property set.
fn schema_accepts(document: &WeightSpaceCore, key: &str, value: Value) -> bool {
    let mut doc = document.to_value();
    doc[key] = value;
    WeightSpaceCore::from_value(&doc).is_ok()
}

#[test]
fn i014_a_core_is_immutable_and_proved_or_empirically_qualified() {
    let compilation = compiled_example();
    let document = compilation.document(&evidence()).unwrap();
    validate_and_check(ContractKind::WeightSpaceCore, &document_text(&document)).unwrap();

    let doc = document.to_value();
    assert_eq!(doc["mutable_parameters"], json!(false));
    assert_eq!(doc["exactness"], json!("proved_within_domain"));
    assert!(doc["exactness_domain"]
        .as_str()
        .unwrap()
        .starts_with("every point (729)"));
    assert!(!schema_accepts(
        &document,
        "mutable_parameters",
        json!(true)
    ));
    assert!(!schema_accepts(
        &document,
        "exactness",
        json!("approximate")
    ));
    assert!(schema_accepts(
        &document,
        "exactness",
        json!("empirically_qualified")
    ));

    // The type has the two values and no other.
    assert_eq!(
        Exactness::ALL,
        [
            Exactness::ProvedWithinDomain,
            Exactness::EmpiricallyQualified
        ]
    );
    assert_eq!(Exactness::from_wire("approximate"), None);

    // What the document says is what was compiled.
    let circuit = bracket_depth_circuit(6, 2);
    let canonical = axon_canonical::canonical_bytes(&circuit.to_value()).unwrap();
    assert_eq!(
        document.ir_digest,
        format!("sha256:{:x}", Sha256::digest(&canonical))
    );
    assert_eq!(document.wire_types, [WireType::Bool, WireType::BoundedInt]);
    assert_eq!(document.numeric_profile.dtype, Dtype::Fp32);
    assert_eq!(
        document.numeric_profile.overflow_policy,
        OverflowPolicy::Reject
    );
    assert_eq!(
        document.numeric_profile.max_abs_intermediate,
        Some("11".to_string())
    );

    // The references: the manifest, its native reference entry, the
    // certificate's document reference, and the caller's evidence.
    assert_eq!(document.primitive_ref, "ws.bracket_depth@1");
    assert_eq!(document.native_reference_ref, "ws.bracket_depth@1#ref");
    let certificate = &compilation.body.certificate;
    let certificate_text = String::from_utf8(certificate.canonical_bytes().unwrap()).unwrap();
    assert_eq!(
        document.bounds_certificate_ref,
        document_ref(&certificate_text).unwrap()
    );
    assert!(is_ref(&document.bounds_certificate_ref));
    assert_eq!(certificate.to_value()["ir_digest"], doc["ir_digest"]);
    assert_eq!(
        certificate.wires.len(),
        circuit.wires.len(),
        "the certificate has a proved range for every wire"
    );
    assert_eq!(document.exactness_evidence_refs, [evidence_ref()]);

    // An empirically qualified core says so, and says for what.
    let typed = successor(1 << 22).check().unwrap();
    let source = CoreSource {
        sample: Some(SamplePlan {
            seed: 11,
            points: 500,
        }),
        ..source(successor(1 << 22), Dtype::Fp32)
    };
    let compilation = compile_core(&source, &successor_reference).unwrap();
    assert_eq!(Domain::declared(&typed).points(), (1 << 22) + 1);
    let document = compilation.document(&evidence()).unwrap();
    assert_eq!(document.exactness, Exactness::EmpiricallyQualified);
    let scope = document.exactness_domain.clone().unwrap();
    assert!(
        scope.starts_with("the tested points only: 504 point(s)")
            && scope.contains("splitmix64 seed 11"),
        "{scope}"
    );
    validate_and_check(ContractKind::WeightSpaceCore, &document_text(&document)).unwrap();
}

#[test]
fn i015_a_core_always_has_a_native_integer_lowering() {
    for dtype in [Dtype::Int64, Dtype::Fp32, Dtype::Fp64] {
        let compilation = bracket_depth_request(4, 2, dtype).compile().unwrap();
        let body = &compilation.body;
        assert_eq!(
            body.lowerings(),
            [Lowering::NativeInteger, Lowering::SparseTensor],
            "{dtype}"
        );
        // It is a program that runs, in 64-bit integers whatever the profile.
        assert_eq!(body.native_integer.run(&tokens("(())")), Ok(vec![0, 1]));
        assert!(body.to_value()["lowerings"]["native_integer"]["ops"].is_array());

        let document = compilation.document(&evidence()).unwrap();
        assert_eq!(document.lowerings[0], Lowering::NativeInteger, "{dtype}");
        assert!(!schema_accepts(
            &document,
            "lowerings",
            json!(["sparse_tensor"])
        ));
        assert!(schema_accepts(
            &document,
            "lowerings",
            json!(["native_integer"])
        ));
    }
}

#[test]
fn a_qualification_is_the_shared_observation_and_a_payload_only_under_a_supplied_reference() {
    let compilation = compiled_example();
    let observation = compilation
        .observation
        .observation("ws.bracket_depth.core@1");
    assert_eq!(observation.kind, EvidenceKind::ExactnessQualification);
    assert_eq!(observation.subject_ref, "ws.bracket_depth.core@1");
    // In-process, no receipt: E2 and nothing higher.
    assert_eq!(observation.declared_class, EvidenceClass::E2);
    assert_eq!(observation.external_execution_ref, None);
    assert_eq!(observation.oracle_ref, None);
    assert_eq!(observation.execution_status, ExecutionStatus::Success);
    assert_eq!(observation.verification_status, VerificationStatus::Pass);
    assert_eq!(observation.methods, ["three_way_qualification:exhaustive"]);
    assert_eq!(
        observation.coverage.as_deref(),
        Some(compilation.observation.qualification.scope().as_str())
    );
    assert_eq!(
        Value::Object(observation.details.clone()),
        compilation.observation.to_value()
    );

    refusal(
        evidence_payload(&observation, ""),
        "attach.evidence_payload",
        "axon_evidence_ref",
    );
    let payload = evidence_payload(&observation, &evidence_ref()).unwrap();
    assert_eq!(payload.kind, EvidenceKind::ExactnessQualification);
    assert_eq!(payload.evidence_class, EvidenceClass::E2);
    assert_eq!(payload.axon_evidence_ref, evidence_ref());
    assert_eq!(
        payload.observations["ir_digest"],
        json!(compilation.body.ir_digest())
    );
    let text = String::from_utf8(payload.canonical_bytes().unwrap()).unwrap();
    validate_and_check(ContractKind::IntelligenceEvidencePayload, &text).unwrap();

    // The same run relabelled as a higher class gets no payload.
    let mut relabelled = observation.clone();
    relabelled.declared_class = EvidenceClass::E3;
    refusal(
        evidence_payload(&relabelled, &evidence_ref()),
        "attach.evidence_payload",
        "oracle_ref",
    );
    evidence_payload(&observation, &evidence_ref()).unwrap();
}

#[test]
fn a_document_needs_the_callers_evidence_references() {
    let compilation = compiled_example();
    let with = |edit: &dyn Fn(&mut CoreEvidence)| {
        let mut evidence = evidence();
        edit(&mut evidence);
        compilation.document(&evidence)
    };
    let manifest_with = |key: &'static str, value: Value| {
        move |evidence: &mut CoreEvidence| {
            let mut doc = evidence.manifest.to_value();
            if key == "backend" {
                doc["implementations"][0][key] = value.clone();
            } else {
                doc[key] = value.clone();
            }
            evidence.manifest = ForgePrimitiveManifest::from_value(&doc).unwrap();
        }
    };
    with(&|_| {}).unwrap();

    // The compiler has no evidence reference of its own to offer.
    let reason = refusal(
        with(&|e| e.exactness_evidence_refs.clear()),
        "ws.core_document",
        "evidence.exactness_evidence_refs",
    );
    assert!(reason.contains("supplied by the caller"), "{reason}");
    refusal(
        with(&|e| {
            e.exactness_evidence_refs
                .push("fixture:evidence".to_string())
        }),
        "ws.core_document",
        "evidence.exactness_evidence_refs[1]",
    );
    refusal(
        with(&manifest_with("kind", json!("deterministic_function"))),
        "ws.core_document",
        "evidence.manifest.kind",
    );
    refusal(
        with(&manifest_with("backend", json!("weight_space_core"))),
        "ws.core_document",
        "evidence.manifest.reference_implementation_id",
    );
    refusal(
        with(&|e| e.id = "Bracket Depth".to_string()),
        "ws.core_document",
        "evidence.id",
    );
    refusal(
        with(&|e| e.revision.clear()),
        "ws.core_document",
        "evidence.revision",
    );
    // A manifest that fails its own semantic check is refused as that.
    match with(&manifest_with(
        "reference_implementation_id",
        json!("missing"),
    )) {
        Err(ForgeError::Semantic { kind, path, .. }) => assert_eq!(
            (kind, path.as_str()),
            ("forge-primitive-manifest", "$.reference_implementation_id")
        ),
        other => panic!("{other:?}"),
    }

    // An observation of another body does not vouch for this one.
    let other = bracket_depth_request(5, 2, Dtype::Fp32).compile().unwrap();
    refusal(
        core_document(&compilation.body, &other.observation, &evidence()),
        "ws.core_document",
        "observation",
    );

    // The JSON form of the evidence.
    let doc = json!({
        "id": "ws.bracket_depth.core",
        "revision": "1",
        "manifest": manifest().to_value(),
        "exactness_evidence_refs": [evidence_ref()],
    });
    assert_eq!(CoreEvidence::from_value(&doc).unwrap(), evidence());
    let mut extra = doc.clone();
    extra["axon_evidence_ref"] = json!(evidence_ref());
    assert!(matches!(
        CoreEvidence::from_value(&extra),
        Err(ForgeError::Schema { .. })
    ));
}

#[test]
fn a_core_request_round_trips_through_json() {
    let mut request = bracket_depth_request(3, 2, Dtype::Fp32);
    request.source.numeric_profile.max_abs_intermediate = Some("64".to_string());
    request.source.domain = Some(Domain {
        inputs: vec![DomainInput { min: -1, max: 1 }; 3],
    });
    request.source.sample = Some(SamplePlan {
        seed: u64::MAX,
        points: 10,
    });
    let doc = request.to_value();
    for seed in SEEDS {
        let mut rng = SplitMix64::new(seed);
        let text = scrambled_text(&doc, &mut rng);
        let read = CoreRequest::from_value(&axon_canonical::parse_value(&text).unwrap());
        assert_eq!(read.unwrap(), request, "seed {seed:#x}");
    }
    assert_eq!(
        doc["native_reference"],
        json!({"kind": "bracket_depth", "max_depth": 2})
    );
    assert_eq!(doc["sample"]["seed"], json!(u64::MAX.to_string()));

    // The source alone is the same document without the reference.
    let mut source_doc = doc.clone();
    source_doc
        .as_object_mut()
        .unwrap()
        .remove("native_reference");
    assert_eq!(CoreSource::from_value(&source_doc).unwrap(), request.source);
    assert_eq!(request.source.to_value(), source_doc);

    let compilation = request.compile().unwrap();
    assert_eq!(compilation.observation.qualification.points_tested, 27);
    // Everything a compilation reports is canonical-profile JSON.
    let value = compilation.to_value();
    let bytes = axon_canonical::canonical_bytes(&value).unwrap();
    assert_eq!(
        axon_canonical::parse_value(std::str::from_utf8(&bytes).unwrap()).unwrap(),
        value
    );
    assert_eq!(value["observation"]["verification_status"], json!("PASS"));
    assert_eq!(value["observation"]["evidence_class"], json!("E2"));

    for (key, value, path) in [
        (
            "native_reference",
            json!({"kind": "sum"}),
            "$.native_reference.kind",
        ),
        ("schema", json!("forge.intel.ws-core/1"), "$.schema"),
        ("domain", json!([]), "$.domain"),
        (
            "sample",
            json!({"seed": 1, "points": "10"}),
            "$.sample.seed",
        ),
        ("lowerings", json!(["fused_kernel"]), "$.lowerings"),
    ] {
        let mut bad = doc.clone();
        bad[key] = value;
        match CoreRequest::from_value(&bad) {
            Err(ForgeError::Schema { kind, path: at, .. }) => {
                assert_eq!((kind, at.as_str()), ("ws-core-source", path))
            }
            other => panic!("{key}: {other:?}"),
        }
    }
}

// ------------------------------------------------------------------ binding

fn seam(operations: SeamOperations) -> RuntimeSeamCapabilities {
    let mut capabilities =
        RuntimeSeamCapabilities::from_value(&fixture_base("runtime-seam-capabilities")).unwrap();
    capabilities.operations = operations;
    capabilities
}

/// The projection whose eight operations are the base-3 digits of `index`.
fn operations(index: u32) -> SeamOperations {
    let digit = |position: u32| Support::ALL[(index / 3_u32.pow(position) % 3) as usize];
    SeamOperations {
        cancel_ack: digit(0),
        per_request_accounting: digit(1),
        adapter_load: digit(2),
        activation_read: digit(3),
        residual_write: digit(4),
        recurrence_profile: digit(5),
        tensor_handles: digit(6),
        offline_enforced: digit(7),
    }
}

#[test]
fn fit_binding_is_its_refusal_rule_and_nothing_else() {
    const CORE: &str = "ws.bracket_depth.core@1";
    const HOST: &str = "host:fixture";
    let all = |support| SeamOperations {
        cancel_ack: support,
        per_request_accounting: support,
        adapter_load: support,
        activation_read: support,
        residual_write: support,
        recurrence_profile: support,
        tensor_handles: support,
        offline_enforced: support,
    };
    let fit = |writer, operations| {
        fit_binding(
            CORE,
            HOST,
            ReaderKind::TokenTable,
            writer,
            &seam(operations),
        )
    };

    // Everything supported: the projection does not rule the binding out, and
    // there is still no host.
    match fit(WriterKind::FinalNormDirection, all(Support::Supported)) {
        Err(ForgeError::HostRequired { operation, reason }) => {
            assert_eq!(operation, "ws.fit_binding");
            assert!(
                reason.contains("FI-94") && reason.contains(CORE),
                "{reason}"
            );
        }
        other => panic!("{other:?}"),
    }

    // `unsupported` and `unknown` refuse alike, and name the operation.
    for missing in [Support::Unsupported, Support::Unknown] {
        let reason = refusal(
            fit(
                WriterKind::FinalNormDirection,
                SeamOperations {
                    activation_read: missing,
                    ..all(Support::Supported)
                },
            ),
            "ws.fit_binding",
            "capabilities.operations.activation_read",
        );
        assert!(reason.contains(missing.as_str()), "{reason}");
        refusal(
            fit(
                WriterKind::FinalNormDirection,
                SeamOperations {
                    residual_write: missing,
                    ..all(Support::Supported)
                },
            ),
            "ws.fit_binding",
            "capabilities.operations.residual_write",
        );
        // A binding that writes nothing does not need the write.
        assert!(matches!(
            fit(
                WriterKind::None,
                SeamOperations {
                    residual_write: missing,
                    ..all(Support::Supported)
                },
            ),
            Err(ForgeError::HostRequired { .. })
        ));
        // An operation no binding needs does not refuse one.
        assert!(matches!(
            fit(
                WriterKind::LatentReplace,
                SeamOperations {
                    activation_read: Support::Supported,
                    residual_write: Support::Supported,
                    ..all(missing)
                },
            ),
            Err(ForgeError::HostRequired { .. })
        ));
    }
    assert_eq!(
        needed_operations(ReaderKind::TrainedProbe, WriterKind::None),
        [NeededOperation::ActivationRead]
    );

    // Every projection, every reader and writer: never a binding; a refusal
    // exactly when a needed operation is not `supported`, naming the first.
    let (mut refusals, mut host_required) = (0, 0);
    for index in 0..3_u32.pow(8) {
        let capabilities = seam(operations(index));
        for reader in ReaderKind::ALL {
            for writer in WriterKind::ALL {
                let first_missing = needed_operations(*reader, *writer)
                    .into_iter()
                    .find(|o| o.support(&capabilities.operations) != Support::Supported);
                let at = format!("projection {index}, {reader}, {writer}");
                match (
                    fit_binding(CORE, HOST, *reader, *writer, &capabilities),
                    first_missing,
                ) {
                    (Err(ForgeError::Refused { field, .. }), Some(operation)) => {
                        assert_eq!(
                            field,
                            format!("capabilities.operations.{}", operation.as_str()),
                            "{at}"
                        );
                        refusals += 1;
                    }
                    (Err(ForgeError::HostRequired { .. }), None) => host_required += 1,
                    (result, _) => panic!("{at}: {result:?}"),
                }
            }
        }
    }
    // 3^8 projections times 12 bindings; by count, 1/3 of the projections
    // support the read and 1/9 the read and the write.
    assert_eq!(refusals + host_required, 78_732);
    assert_eq!(host_required, 6561 / 3 * 3 + 6561 / 9 * 9);
}

#[test]
fn host_precision_bf16_and_fp16_bounds_and_rounding() {
    use axon_forge_intel::ws::{certify_for_host_precision, HostPrecision};

    // Circuit computing x + y on [0, 300] + [0, 0] -> peak intermediate 300.
    let circuit = Circuit {
        wires: vec![
            Wire::input("x", WireSpec::BoundedInt { min: 0, max: 300 }),
            Wire::affine(
                "y",
                WireSpec::BoundedInt { min: 0, max: 300 },
                Decimal::int(0),
                &[("x", Decimal::int(1))],
            ),
        ],
        outputs: vec!["y".to_string()],
    }
    .check()
    .unwrap();
    let profile = NumericProfile {
        dtype: Dtype::Fp32,
        overflow_policy: OverflowPolicy::Reject,
        max_abs_intermediate: None,
    };
    // Exact in FP32 and FP16 (limit 2048), but exceeds BF16 exact integer limit (256).
    certify_for_host_precision(&circuit, &profile, HostPrecision::Fp16).unwrap();
    let err = certify_for_host_precision(&circuit, &profile, HostPrecision::Bf16).unwrap_err();
    assert!(err.to_string().contains("256"), "{err}");

    let sparse = axon_forge_intel::ws::sparse::lower(&circuit, Dtype::Fp32);
    // 257 rounds to 256 in BF16 (round-to-nearest-even), but is exact in FP16.
    assert_eq!(
        sparse.run_at_precision(&[257], HostPrecision::Bf16).unwrap(),
        vec![256]
    );
    assert_eq!(
        sparse.run_at_precision(&[257], HostPrecision::Fp16).unwrap(),
        vec![257]
    );
}
