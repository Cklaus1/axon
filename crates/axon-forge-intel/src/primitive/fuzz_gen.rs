//! Deterministic Property / Fuzz Test-Case Generator ForgePrimitive
//! (`forge.intel.property_fuzz_generator@1`).
//!
//! Generates Hypothesis-style bounded test cases from typed parameter specs
//! using a deterministic SplitMix64 stream:
//! - Emits adversarial corner cases first (empty lists/strings, boundary ints,
//!   duplicates, negative/zero values, escaped quotes/backslashes, `/0` & `/32`
//!   CIDRs) so verifier blindspots are exposed immediately;
//! - Fills remaining slots up to `count` (1..=64) deterministically from `seed`.

use std::collections::BTreeMap;

use crate::contracts::ForgePrimitiveManifest;
use crate::error::Result;
use crate::primitive::{
    Applicability, Context, ExecutionResult, ForgePrimitive, Native, ResourceEstimate, TypedValue,
};
use crate::proc::CancelToken;

/// Capability revision implemented by this ForgePrimitive.
pub const CAPABILITY: &str = "forge.intel.property_fuzz_generator@1";

/// Maximum generated cases per invocation.
pub const MAX_CASES: usize = 64;

/// Maximum parameters per signature.
pub const MAX_PARAMS: usize = 8;

const MANIFEST_JSON: &str = include_str!("../../manifests/property-fuzz-generator.manifest.json");
const MODEL_JSON: &str =
    include_str!("../../manifests/property-fuzz-generator.resource-model.json");
const SOURCE: &[u8] = include_bytes!("fuzz_gen.rs");

/// Deterministic bounded property/fuzz test-case generator ForgePrimitive.
#[derive(Debug, Clone)]
pub struct PropertyFuzzGenerator {
    native: Native,
}

impl PropertyFuzzGenerator {
    /// Embedded checked-in manifest JSON.
    pub const MANIFEST_JSON: &'static str = MANIFEST_JSON;
    /// Embedded source bytes hashed by the manifest's `artifact_digest`.
    pub const SOURCE: &'static [u8] = SOURCE;

    /// Load the checked-in manifest and verify its `artifact_digest`.
    pub fn new() -> Result<Self> {
        Ok(Self {
            native: Native::load(CAPABILITY, MANIFEST_JSON, MODEL_JSON, SOURCE)?,
        })
    }
}

impl ForgePrimitive for PropertyFuzzGenerator {
    fn manifest(&self) -> &ForgePrimitiveManifest {
        &self.native.manifest
    }

    fn supports(&self, input: &TypedValue, _context: &Context) -> Applicability {
        match parse_spec(input) {
            Some(_) => Applicability::Applicable,
            None => Applicability::Unsupported,
        }
    }

    fn estimate(&self, input: &TypedValue, context: &Context) -> ResourceEstimate {
        self.native.estimate(self.supports(input, context))
    }

    fn execute(
        &self,
        input: &TypedValue,
        context: &Context,
        cancellation: &CancelToken,
    ) -> ExecutionResult {
        let app = self.supports(input, context);
        self.native.execute(app, context, cancellation, || {
            let spec = parse_spec(input)?;
            let (out, steps) = generate_cases(&spec);
            Some((out, steps))
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParamKind {
    Int,
    Bool,
    IntList,
    IntervalList,
    String,
    CsvLine,
    Cidr,
}

#[derive(Debug, Clone)]
struct ParamSpec {
    name: String,
    kind: ParamKind,
    min: i64,
    max: i64,
}

#[derive(Debug, Clone)]
struct FuzzSpec {
    seed: i64,
    count: usize,
    params: Vec<ParamSpec>,
}

fn parse_spec(input: &TypedValue) -> Option<FuzzSpec> {
    let TypedValue::Record(root) = input else {
        return None;
    };
    if root.len() != 3 {
        return None;
    }
    let TypedValue::Integer(seed) = root.get("seed")? else {
        return None;
    };
    let TypedValue::Integer(count_i64) = root.get("count")? else {
        return None;
    };
    if *count_i64 < 1 || *count_i64 > MAX_CASES as i64 {
        return None;
    }
    let TypedValue::List(raw_params) = root.get("parameters")? else {
        return None;
    };
    if raw_params.is_empty() || raw_params.len() > MAX_PARAMS {
        return None;
    }
    let mut params = Vec::with_capacity(raw_params.len());
    for item in raw_params {
        let TypedValue::Record(rec) = item else {
            return None;
        };
        let TypedValue::Text(name) = rec.get("name")? else {
            return None;
        };
        if name.is_empty() {
            return None;
        }
        let TypedValue::Text(pt) = rec.get("param_type")? else {
            return None;
        };
        let kind = match pt.as_str() {
            "int" => ParamKind::Int,
            "bool" => ParamKind::Bool,
            "int_list" => ParamKind::IntList,
            "interval_list" => ParamKind::IntervalList,
            "string" => ParamKind::String,
            "csv_line" => ParamKind::CsvLine,
            "cidr" => ParamKind::Cidr,
            _ => return None,
        };
        let min = match rec.get("min") {
            None | Some(TypedValue::Null) => -10,
            Some(TypedValue::Integer(v)) => *v,
            _ => return None,
        };
        let max = match rec.get("max") {
            None | Some(TypedValue::Null) => 10,
            Some(TypedValue::Integer(v)) => *v,
            _ => return None,
        };
        if min > max {
            return None;
        }
        for k in rec.keys() {
            if !matches!(k.as_str(), "name" | "param_type" | "min" | "max") {
                return None;
            }
        }
        params.push(ParamSpec {
            name: name.clone(),
            kind,
            min,
            max,
        });
    }
    Some(FuzzSpec {
        seed: *seed,
        count: *count_i64 as usize,
        params,
    })
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn range_i64(&mut self, lo: i64, hi: i64) -> i64 {
        let span = (hi as i128 - lo as i128 + 1) as u128;
        if span == 0 {
            return lo;
        }
        let off = (self.next_u64() as u128) % span;
        (lo as i128 + off as i128) as i64
    }
}

fn corner_values(p: &ParamSpec) -> Vec<TypedValue> {
    let clamp = |v: i64| v.clamp(p.min, p.max);
    match p.kind {
        ParamKind::Int => vec![
            TypedValue::Integer(clamp(0)),
            TypedValue::Integer(p.min),
            TypedValue::Integer(p.max),
            TypedValue::Integer(clamp(-1)),
            TypedValue::Integer(clamp(1)),
        ],
        ParamKind::Bool => vec![TypedValue::Boolean(false), TypedValue::Boolean(true)],
        ParamKind::IntList => vec![
            TypedValue::List(vec![]),
            TypedValue::List(vec![TypedValue::Integer(clamp(0))]),
            TypedValue::List(vec![
                TypedValue::Integer(clamp(1)),
                TypedValue::Integer(clamp(1)),
                TypedValue::Integer(clamp(1)),
            ]),
            TypedValue::List(vec![
                TypedValue::Integer(p.max),
                TypedValue::Integer(clamp(0)),
                TypedValue::Integer(p.min),
            ]),
        ],
        ParamKind::IntervalList => vec![
            TypedValue::List(vec![]),
            TypedValue::List(vec![
                TypedValue::List(vec![TypedValue::Integer(1), TypedValue::Integer(4)]),
                TypedValue::List(vec![TypedValue::Integer(4), TypedValue::Integer(7)]),
            ]),
            TypedValue::List(vec![
                TypedValue::List(vec![TypedValue::Integer(1), TypedValue::Integer(10)]),
                TypedValue::List(vec![TypedValue::Integer(2), TypedValue::Integer(5)]),
            ]),
        ],
        ParamKind::String => vec![
            TypedValue::Text("".into()),
            TypedValue::Text("111222".into()),
            TypedValue::Text("a\\b\"c".into()),
            TypedValue::Text("\\\\\\".into()),
        ],
        ParamKind::CsvLine => vec![
            TypedValue::Text("".into()),
            TypedValue::Text("a,".into()),
            TypedValue::Text("\"a\"\"b\",\"c,d\",".into()),
            TypedValue::Text("\"\"".into()),
        ],
        ParamKind::Cidr => vec![
            TypedValue::Text("0.0.0.0/0".into()),
            TypedValue::Text("255.255.255.255/32".into()),
            TypedValue::Text("10.0.0.5/24".into()),
            TypedValue::Text("10.0.0.128/25".into()),
        ],
    }
}

fn random_value(p: &ParamSpec, rng: &mut SplitMix64) -> TypedValue {
    match p.kind {
        ParamKind::Int => TypedValue::Integer(rng.range_i64(p.min, p.max)),
        ParamKind::Bool => TypedValue::Boolean((rng.next_u64() & 1) == 1),
        ParamKind::IntList => {
            let len = (rng.next_u64() % 7) as usize;
            let items = (0..len)
                .map(|_| TypedValue::Integer(rng.range_i64(p.min, p.max)))
                .collect();
            TypedValue::List(items)
        }
        ParamKind::IntervalList => {
            let len = (rng.next_u64() % 5) as usize;
            let items = (0..len)
                .map(|_| {
                    let a = rng.range_i64(p.min, p.max);
                    let b = rng.range_i64(p.min, p.max);
                    TypedValue::List(vec![
                        TypedValue::Integer(a.min(b)),
                        TypedValue::Integer(a.max(b)),
                    ])
                })
                .collect();
            TypedValue::List(items)
        }
        ParamKind::String => {
            const ALPH: &[u8] = b"ab012\\\" ";
            let len = (rng.next_u64() % 9) as usize;
            let mut s = String::with_capacity(len);
            for _ in 0..len {
                let idx = (rng.next_u64() as usize) % ALPH.len();
                s.push(ALPH[idx] as char);
            }
            TypedValue::Text(s)
        }
        ParamKind::CsvLine => {
            const CELLS: [&str; 6] = ["a", "", "\"x,y\"", "\"q\"\"r\"", "123", "z"];
            let cols = 1 + (rng.next_u64() % 4) as usize;
            let mut parts = Vec::with_capacity(cols);
            for _ in 0..cols {
                parts.push(CELLS[(rng.next_u64() as usize) % CELLS.len()]);
            }
            TypedValue::Text(parts.join(","))
        }
        ParamKind::Cidr => {
            let a = rng.next_u64() % 256;
            let b = rng.next_u64() % 256;
            let c = rng.next_u64() % 256;
            let d = rng.next_u64() % 256;
            let pfx = [0, 8, 16, 24, 25, 30, 32][(rng.next_u64() as usize) % 7];
            TypedValue::Text(format!("{a}.{b}.{c}.{d}/{pfx}"))
        }
    }
}

fn generate_cases(spec: &FuzzSpec) -> (TypedValue, u64) {
    let mut rng = SplitMix64(spec.seed as u64);
    let corners: Vec<Vec<TypedValue>> = spec.params.iter().map(corner_values).collect();
    let max_corner = corners.iter().map(Vec::len).max().unwrap_or(0);
    let corner_count = max_corner.min(spec.count);

    let mut cases = Vec::with_capacity(spec.count);
    let mut steps = 0u64;

    for i in 0..spec.count {
        let mut rec = BTreeMap::new();
        for (p_idx, p) in spec.params.iter().enumerate() {
            let val = if i < corner_count {
                let cv = &corners[p_idx];
                cv[i % cv.len()].clone()
            } else {
                random_value(p, &mut rng)
            };
            rec.insert(p.name.clone(), val);
            steps += 1;
        }
        cases.push(TypedValue::Record(rec));
    }

    let mut out = BTreeMap::new();
    out.insert("seed".into(), TypedValue::Integer(spec.seed));
    out.insert(
        "corner_case_count".into(),
        TypedValue::Integer(corner_count as i64),
    );
    out.insert("cases".into(), TypedValue::List(cases));
    (TypedValue::Record(out), steps)
}
