//! Three-way qualification.
//!
//! The two lowerings of a circuit are run against an independent
//! [`NativeReference`] on the points of a declared [`Domain`]. A point agrees
//! when all three produce outputs and the outputs are equal; an evaluation
//! error on any side is a disagreement.
//!
//! * A domain of at most [`EXHAUSTIVE_LIMIT`] points is enumerated in full.
//!   Agreement on every point is `proved_within_domain`: a statement about
//!   that domain and nothing outside it.
//! * A larger domain needs a [`SamplePlan`]. Its boundary points (every input
//!   at an end of its range, and each input alone at the opposite end) and
//!   `points` points drawn from a seeded splitmix64 stream are tested.
//!   Agreement is `empirically_qualified`, for the tested points only.
//!
//! There is no third result. The first disagreement ends the run and is
//! returned with its point and the three outcomes ([`Verdict::NotExact`]);
//! nothing in this crate turns that into a document (I014).
//!
//! What agreement shows: the lowerings compute the reference function on the
//! tested points. Agreement between the two lowerings alone would show only
//! that the lowerings match each other, which holds for a wrong circuit too.

use serde_json::Value;

use crate::contracts::walk::{Obj, Out};
use crate::contracts::Exactness;
use crate::error::{ForgeError, Result};

use super::circuit::{integer, TypedCircuit, K};
use super::native::{NativeProgram, NativeRunner};
use super::sparse::{SparseProgram, SparseRunner};
use super::{EvalError, InputSlot, NativeReference};

const OP: &str = "ws.qualify";

/// The largest domain that is enumerated in full: 2^20 points.
pub const EXHAUSTIVE_LIMIT: u64 = 1 << 20;

/// The generator a sampled qualification draws from. With the seed it makes
/// the sample reproducible.
pub const SAMPLE_PRNG: &str = "splitmix64";

/// The range of one input in a domain, in raw units, inclusive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DomainInput {
    /// The smallest value.
    pub min: i64,
    /// The largest value.
    pub max: i64,
}

impl DomainInput {
    fn size(self) -> u128 {
        (i128::from(self.max) - i128::from(self.min) + 1).max(0) as u128
    }
}

/// The set of points a qualification speaks about: the product of one range
/// per input, in input order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Domain {
    /// One range per input.
    pub inputs: Vec<DomainInput>,
}

impl Domain {
    /// The whole declared input range of a circuit.
    pub fn declared(circuit: &TypedCircuit) -> Domain {
        Domain {
            inputs: circuit
                .inputs()
                .iter()
                .map(|i| {
                    let wire = &circuit.wires()[*i];
                    DomainInput {
                        min: wire.min(),
                        max: wire.max(),
                    }
                })
                .collect(),
        }
    }

    /// The number of points, saturating at `u128::MAX`.
    pub fn points(&self) -> u128 {
        self.inputs
            .iter()
            .fold(1, |product, input| product.saturating_mul(input.size()))
    }

    /// The ranges as text, in input order: `[-1,1] [0,7]`.
    pub fn describe(&self) -> String {
        self.inputs
            .iter()
            .map(|i| format!("[{},{}]", i.min, i.max))
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// The JSON form: an array of `{"min", "max"}` with decimal strings.
    pub fn to_value(&self) -> Value {
        Value::Array(
            self.inputs
                .iter()
                .map(|i| {
                    Out::new()
                        .put("min", i.min.to_string())
                        .put("max", i.max.to_string())
                        .done()
                })
                .collect(),
        )
    }

    pub(crate) fn read(items: Vec<(String, &Value)>) -> Result<Domain> {
        let mut inputs = Vec::with_capacity(items.len());
        for (path, item) in items {
            let mut o = Obj::new(K, path, item)?;
            let input = DomainInput {
                min: integer(&mut o, "min")?,
                max: integer(&mut o, "max")?,
            };
            o.finish()?;
            inputs.push(input);
        }
        Ok(Domain { inputs })
    }
}

/// A seeded sample, for a domain above [`EXHAUSTIVE_LIMIT`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SamplePlan {
    /// The seed of the [`SAMPLE_PRNG`] stream.
    pub seed: u64,
    /// The number of drawn points, at least one. The boundary points are
    /// tested in addition.
    pub points: u64,
}

/// How the points were chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    /// Every point of the domain.
    Exhaustive,
    /// The boundary points and a seeded sample.
    Sampled(SamplePlan),
}

/// What one party produced at a point.
pub type Outcome = std::result::Result<Vec<i64>, EvalError>;

/// Which party stands apart at a disagreement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fault {
    /// The `native_integer` lowering and the reference agree; the
    /// `sparse_tensor` lowering differs.
    SparseTensor,
    /// The `sparse_tensor` lowering and the reference agree; the
    /// `native_integer` lowering differs.
    NativeInteger,
    /// The lowerings agree with each other and not with the reference: the
    /// circuit and the reference compute different functions.
    Circuit,
    /// No two parties agree.
    NoTwoAgree,
}

impl Fault {
    /// The name used in JSON.
    pub fn as_str(self) -> &'static str {
        match self {
            Fault::SparseTensor => "sparse_tensor",
            Fault::NativeInteger => "native_integer",
            Fault::Circuit => "circuit",
            Fault::NoTwoAgree => "no_two_agree",
        }
    }
}

/// A point where the three parties do not agree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Disagreement {
    /// The inputs, raw, in input order.
    pub point: Vec<i64>,
    /// What the native reference produced.
    pub reference: Outcome,
    /// What the `native_integer` lowering produced.
    pub native_integer: Outcome,
    /// What the `sparse_tensor` lowering produced.
    pub sparse_tensor: Outcome,
}

impl Disagreement {
    /// Which party stands apart.
    pub fn fault(&self) -> Fault {
        let same = |a: &Outcome, b: &Outcome| matches!((a, b), (Ok(x), Ok(y)) if x == y);
        if same(&self.native_integer, &self.reference) {
            Fault::SparseTensor
        } else if same(&self.sparse_tensor, &self.reference) {
            Fault::NativeInteger
        } else if same(&self.native_integer, &self.sparse_tensor) {
            Fault::Circuit
        } else {
            Fault::NoTwoAgree
        }
    }

    /// The JSON form.
    pub fn to_value(&self) -> Value {
        let outcome = |o: &Outcome| match o {
            Ok(outputs) => Out::new().put("outputs", strings(outputs)).done(),
            Err(e) => Out::new().put("error", e.to_string()).done(),
        };
        Out::new()
            .put("point", strings(&self.point))
            .put("fault", self.fault().as_str())
            .put("reference", outcome(&self.reference))
            .put("native_integer", outcome(&self.native_integer))
            .put("sparse_tensor", outcome(&self.sparse_tensor))
            .done()
    }
}

fn strings(values: &[i64]) -> Value {
    Value::Array(values.iter().map(|v| v.to_string().into()).collect())
}

/// The result of a qualification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    /// Every tested point agrees.
    Exact(Exactness),
    /// A tested point disagrees. The first one found.
    NotExact(Disagreement),
}

/// A qualification run: what was tested, how, and the result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qualification {
    /// The domain the run is about.
    pub domain: Domain,
    /// How the points were chosen.
    pub method: Method,
    /// The number of points compared. On a disagreement, up to and including
    /// the disagreeing point.
    pub points_tested: u64,
    /// The result.
    pub verdict: Verdict,
}

impl Qualification {
    /// The exactness the run established, if any.
    pub fn exactness(&self) -> Option<Exactness> {
        match &self.verdict {
            Verdict::Exact(exactness) => Some(*exactness),
            Verdict::NotExact(_) => None,
        }
    }

    /// The scope the result holds for, as text: the `exactness_domain` of a
    /// core document.
    pub fn scope(&self) -> String {
        let ranges = self.domain.describe();
        match self.method {
            Method::Exhaustive => format!(
                "every point ({}) of the raw input ranges, in input order: {ranges}",
                self.domain.points()
            ),
            Method::Sampled(plan) => format!(
                "the tested points only: {} point(s), the boundary points and {} drawn with \
                 {SAMPLE_PRNG} seed {}, of the raw input ranges, in input order: {ranges}",
                self.points_tested, plan.points, plan.seed
            ),
        }
    }

    /// The JSON form.
    pub fn to_value(&self) -> Value {
        let out = Out::new()
            .put("domain", self.domain.to_value())
            .put("domain_points", self.domain.points().to_string())
            .put("points_tested", self.points_tested.to_string());
        let out = match self.method {
            Method::Exhaustive => out.put("method", "exhaustive"),
            Method::Sampled(plan) => out.put("method", "sampled").put(
                "sample",
                Out::new()
                    .put("prng", SAMPLE_PRNG)
                    .put("seed", plan.seed.to_string())
                    .put("points", plan.points.to_string())
                    .done(),
            ),
        };
        let out = match &self.verdict {
            Verdict::Exact(exactness) => out.put("exactness", *exactness),
            Verdict::NotExact(disagreement) => out.put("disagreement", disagreement.to_value()),
        };
        out.put("scope", self.scope()).done()
    }
}

fn refuse(field: impl Into<String>, reason: impl Into<String>) -> ForgeError {
    ForgeError::refused(OP, field, reason)
}

/// The three parties and their output buffers.
struct Parties<'a> {
    native: NativeRunner<'a>,
    sparse: SparseRunner<'a>,
    reference: &'a dyn NativeReference,
    native_out: Vec<i64>,
    sparse_out: Vec<i64>,
    reference_out: Vec<i64>,
}

impl Parties<'_> {
    /// Runs all three at `point`. `None` when they agree.
    fn compare(&mut self, point: &[i64]) -> Option<Disagreement> {
        let native = self.native.run(point, &mut self.native_out);
        let sparse = self.sparse.run(point, &mut self.sparse_out);
        let reference = if self.reference.eval(point, &mut self.reference_out) {
            Ok(())
        } else {
            Err(EvalError::Undefined)
        };
        if native.is_ok()
            && sparse.is_ok()
            && reference.is_ok()
            && self.native_out == self.reference_out
            && self.sparse_out == self.reference_out
        {
            return None;
        }
        let outcome = |status: std::result::Result<(), EvalError>, out: &[i64]| -> Outcome {
            status.map(|()| out.to_vec())
        };
        Some(Disagreement {
            point: point.to_vec(),
            reference: outcome(reference, &self.reference_out),
            native_integer: outcome(native, &self.native_out),
            sparse_tensor: outcome(sparse, &self.sparse_out),
        })
    }
}

/// splitmix64 (Steele, Lea, Flood 2014).
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Qualifies the two lowerings against the reference over `domain`.
///
/// Refuses, before any point is run: lowerings that do not have the same
/// inputs and output count or are malformed; a domain whose arity differs from
/// the inputs, or with a range that is empty or outside the declared range of
/// its input; a domain above [`EXHAUSTIVE_LIMIT`] points without a sample
/// plan, or with a plan of zero points. A plan given with a domain at or below
/// the limit is not used: the domain is enumerated.
///
/// A disagreement is not a refusal. It is the [`Verdict::NotExact`] of the
/// returned [`Qualification`].
pub fn qualify(
    native: &NativeProgram,
    sparse: &SparseProgram,
    reference: &dyn NativeReference,
    domain: &Domain,
    sample: Option<SamplePlan>,
) -> Result<Qualification> {
    let malformed = |which: &'static str| {
        move |_: EvalError| refuse(which, "the program does not have the shape of a lowering")
    };
    if native.inputs != sparse.inputs || native.outputs.len() != sparse.outputs.len() {
        return Err(refuse(
            "sparse_tensor",
            "the two lowerings do not have the same inputs and output count",
        ));
    }
    check_domain(domain, &native.inputs)?;
    let outputs = native.outputs.len();
    let mut parties = Parties {
        native: native.runner().map_err(malformed("native_integer"))?,
        sparse: sparse.runner().map_err(malformed("sparse_tensor"))?,
        reference,
        native_out: vec![0; outputs],
        sparse_out: vec![0; outputs],
        reference_out: vec![0; outputs],
    };
    let total = domain.points();
    let mut tested = 0_u64;
    let (method, disagreement) = if total <= u128::from(EXHAUSTIVE_LIMIT) {
        (
            Method::Exhaustive,
            enumerate(&mut parties, domain, &mut tested),
        )
    } else {
        let plan = sample.ok_or_else(|| {
            refuse(
                "sample",
                format!(
                    "the domain has {total} points, above {EXHAUSTIVE_LIMIT}: it is not \
                     enumerated, and a seeded sample plan is required"
                ),
            )
        })?;
        if plan.points == 0 {
            return Err(refuse("sample.points", "a sample has at least one point"));
        }
        (
            Method::Sampled(plan),
            sampled(&mut parties, domain, plan, &mut tested),
        )
    };
    let verdict = match (disagreement, method) {
        (Some(disagreement), _) => Verdict::NotExact(disagreement),
        (None, Method::Exhaustive) => Verdict::Exact(Exactness::ProvedWithinDomain),
        (None, Method::Sampled(_)) => Verdict::Exact(Exactness::EmpiricallyQualified),
    };
    Ok(Qualification {
        domain: domain.clone(),
        method,
        points_tested: tested,
        verdict,
    })
}

fn check_domain(domain: &Domain, inputs: &[InputSlot]) -> Result<()> {
    if domain.inputs.len() != inputs.len() {
        return Err(refuse(
            "domain",
            format!(
                "{} range(s) for a circuit with {} input(s)",
                domain.inputs.len(),
                inputs.len()
            ),
        ));
    }
    for (i, (range, input)) in domain.inputs.iter().zip(inputs).enumerate() {
        if range.min > range.max {
            return Err(refuse(format!("domain[{i}]"), "the range is empty"));
        }
        if range.min < input.min || range.max > input.max {
            return Err(refuse(
                format!("domain[{i}]"),
                format!(
                    "[{}, {}] is outside the declared range [{}, {}] of the input",
                    range.min, range.max, input.min, input.max
                ),
            ));
        }
    }
    Ok(())
}

/// Every point, in lexicographic order with the last input fastest.
fn enumerate(parties: &mut Parties<'_>, domain: &Domain, tested: &mut u64) -> Option<Disagreement> {
    let mut point: Vec<i64> = domain.inputs.iter().map(|i| i.min).collect();
    loop {
        *tested += 1;
        if let Some(disagreement) = parties.compare(&point) {
            return Some(disagreement);
        }
        let mut position = point.len();
        loop {
            if position == 0 {
                return None;
            }
            position -= 1;
            if point[position] < domain.inputs[position].max {
                point[position] += 1;
                break;
            }
            point[position] = domain.inputs[position].min;
        }
    }
}

/// The boundary points, then the seeded sample.
fn sampled(
    parties: &mut Parties<'_>,
    domain: &Domain,
    plan: SamplePlan,
    tested: &mut u64,
) -> Option<Disagreement> {
    let low: Vec<i64> = domain.inputs.iter().map(|i| i.min).collect();
    let high: Vec<i64> = domain.inputs.iter().map(|i| i.max).collect();
    let mut point = low.clone();
    let mut run = |point: &[i64]| {
        *tested += 1;
        parties.compare(point)
    };
    for (base, other) in [(&low, &high), (&high, &low)] {
        point.copy_from_slice(base);
        if let Some(disagreement) = run(&point) {
            return Some(disagreement);
        }
        for position in 0..point.len() {
            if base[position] == other[position] {
                continue;
            }
            point[position] = other[position];
            if let Some(disagreement) = run(&point) {
                return Some(disagreement);
            }
            point[position] = base[position];
        }
    }
    let mut rng = SplitMix64(plan.seed);
    for _ in 0..plan.points {
        for (value, range) in point.iter_mut().zip(&domain.inputs) {
            // The modulo bias is below 2^-64 times the range size; the sample
            // is a test set, not an estimate.
            let offset = u128::from(rng.next()) % range.size();
            *value = (i128::from(range.min) + offset as i128) as i64;
        }
        if let Some(disagreement) = run(&point) {
            return Some(disagreement);
        }
    }
    None
}
