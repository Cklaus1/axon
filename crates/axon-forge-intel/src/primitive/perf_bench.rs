//! Statistical performance benchmark adjudicator & equivalence-gated speedup oracle
//! (`forge.intel.perf_bench_oracle@1`).
//!
//! Deterministically evaluates timing (microseconds) and optional peak-memory
//! measurements of candidate implementations against a pinned baseline
//! (collected inside `linux-microvm-protected` or an isolated benchmark harness):
//! - **Equivalence-first gate:** any candidate with `equivalent == false` is
//!   hard-rejected (`WrongAcc == 0`) regardless of speedup.
//! - **Exact integer statistics:** nearest-rank `p25`, `p50`, `p75`, and `p95`
//!   over strictly positive microsecond samples (`u128` speedup in parts-per-million,
//!   zero floating-point drift).
//! - **Noise resistance:** optional `require_disjoint_iqr` requires candidate
//!   `p75 < baseline p25`, rejecting noisy microbenchmark fluctuations.
//! - **Memory ceiling:** rejects candidates exceeding optional `max_memory_bytes`.

use std::collections::{BTreeMap, BTreeSet};

use crate::contracts::ForgePrimitiveManifest;
use crate::error::Result;
use crate::primitive::{
    Applicability, Context, ExecutionResult, ForgePrimitive, Native, ResourceEstimate, TypedValue,
};
use crate::proc::CancelToken;

/// Capability revision implemented by this ForgePrimitive.
pub const CAPABILITY: &str = "forge.intel.perf_bench_oracle@1";

/// Maximum candidates accepted per invocation.
pub const MAX_CANDIDATES: usize = 64;
/// Maximum timing samples per baseline or candidate.
pub const MAX_SAMPLES: usize = 512;

const MANIFEST_JSON: &str = include_str!("../../manifests/perf-bench-oracle.manifest.json");
const MODEL_JSON: &str = include_str!("../../manifests/perf-bench-oracle.resource-model.json");
const SOURCE: &[u8] = include_bytes!("perf_bench.rs");

/// Equivalence-gated performance benchmark oracle ForgePrimitive.
#[derive(Debug, Clone)]
pub struct PerfBenchOracle {
    native: Native,
}

impl PerfBenchOracle {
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

impl ForgePrimitive for PerfBenchOracle {
    fn manifest(&self) -> &ForgePrimitiveManifest {
        &self.native.manifest
    }

    fn supports(&self, input: &TypedValue, _context: &Context) -> Applicability {
        match parse_input(input) {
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
            let parsed = parse_input(input)?;
            Some(evaluate_perf(&parsed))
        })
    }
}

struct CandPerf {
    candidate_ref: String,
    equivalent: bool,
    samples_us: Vec<i64>,
    peak_memory_bytes: Option<i64>,
    patch_lines: i64,
}

struct PerfInput {
    baseline_samples_us: Vec<i64>,
    candidates: Vec<CandPerf>,
    min_samples: usize,
    min_speedup_ppm: i64,
    require_disjoint_iqr: bool,
    max_memory_bytes: Option<i64>,
}

fn parse_positive_samples(v: &TypedValue) -> Option<Vec<i64>> {
    let TypedValue::List(items) = v else {
        return None;
    };
    if items.is_empty() || items.len() > MAX_SAMPLES {
        return None;
    }
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let TypedValue::Integer(us) = item else {
            return None;
        };
        if *us <= 0 {
            return None;
        }
        out.push(*us);
    }
    Some(out)
}

fn parse_input(input: &TypedValue) -> Option<PerfInput> {
    let TypedValue::Record(root) = input else {
        return None;
    };
    for k in root.keys() {
        if !matches!(
            k.as_str(),
            "baseline_samples_us"
                | "candidates"
                | "min_samples"
                | "min_speedup_ppm"
                | "require_disjoint_iqr"
                | "max_memory_bytes"
        ) {
            return None;
        }
    }
    let baseline_samples_us = parse_positive_samples(root.get("baseline_samples_us")?)?;
    let min_samples = match root.get("min_samples") {
        None => 3usize,
        Some(TypedValue::Integer(n)) if *n >= 1 && (*n as usize) <= MAX_SAMPLES => *n as usize,
        Some(_) => return None,
    };
    if baseline_samples_us.len() < min_samples {
        return None;
    }
    let min_speedup_ppm = match root.get("min_speedup_ppm") {
        None => 1_100_000,
        Some(TypedValue::Integer(ppm)) if *ppm >= 1_000_000 => *ppm,
        Some(_) => return None,
    };
    let require_disjoint_iqr = match root.get("require_disjoint_iqr") {
        None => true,
        Some(TypedValue::Boolean(b)) => *b,
        Some(_) => return None,
    };
    let max_memory_bytes = match root.get("max_memory_bytes") {
        None | Some(TypedValue::Null) => None,
        Some(TypedValue::Integer(m)) if *m > 0 => Some(*m),
        Some(_) => return None,
    };

    let TypedValue::List(cands) = root.get("candidates")? else {
        return None;
    };
    if cands.is_empty() || cands.len() > MAX_CANDIDATES {
        return None;
    }
    let mut seen = BTreeSet::new();
    let mut parsed_cands = Vec::with_capacity(cands.len());
    for item in cands {
        let TypedValue::Record(rec) = item else {
            return None;
        };
        for k in rec.keys() {
            if !matches!(
                k.as_str(),
                "candidate_ref"
                    | "equivalent"
                    | "samples_us"
                    | "peak_memory_bytes"
                    | "patch_lines"
            ) {
                return None;
            }
        }
        let TypedValue::Text(candidate_ref) = rec.get("candidate_ref")? else {
            return None;
        };
        if candidate_ref.is_empty() || !seen.insert(candidate_ref.clone()) {
            return None;
        }
        let TypedValue::Boolean(equivalent) = rec.get("equivalent")? else {
            return None;
        };
        let samples_us = match rec.get("samples_us") {
            Some(TypedValue::List(xs)) if xs.is_empty() => Vec::new(),
            Some(v) => parse_positive_samples(v)?,
            None => return None,
        };
        let peak_memory_bytes = match rec.get("peak_memory_bytes") {
            None | Some(TypedValue::Null) => None,
            Some(TypedValue::Integer(m)) if *m >= 0 => Some(*m),
            Some(_) => return None,
        };
        let patch_lines = match rec.get("patch_lines") {
            None => 0,
            Some(TypedValue::Integer(p)) if *p >= 0 => *p,
            Some(_) => return None,
        };
        parsed_cands.push(CandPerf {
            candidate_ref: candidate_ref.clone(),
            equivalent: *equivalent,
            samples_us,
            peak_memory_bytes,
            patch_lines,
        });
    }

    Some(PerfInput {
        baseline_samples_us,
        candidates: parsed_cands,
        min_samples,
        min_speedup_ppm,
        require_disjoint_iqr,
        max_memory_bytes,
    })
}

/// Exact integer nearest-rank percentile (`pct` in 1..=100) on a non-empty sorted slice.
fn nearest_rank(sorted: &[i64], pct: usize) -> i64 {
    let n = sorted.len();
    let rank = (pct * n).div_ceil(100).clamp(1, n);
    sorted[rank - 1]
}

fn format_speedup_ppm(ppm: i64) -> String {
    // Round to 2 decimal places: ppm / 10_000 gives hundredths of 1x.
    let hundredths = (ppm as u128 + 5_000) / 10_000;
    let whole = hundredths / 100;
    let frac = hundredths % 100;
    format!("{whole}.{frac:02}x")
}

fn evaluate_perf(input: &PerfInput) -> (TypedValue, u64) {
    let mut steps = 0u64;
    let mut base_sorted = input.baseline_samples_us.clone();
    base_sorted.sort_unstable();
    steps += base_sorted.len() as u64;

    let base_p25 = nearest_rank(&base_sorted, 25);
    let base_p50 = nearest_rank(&base_sorted, 50);
    let base_p75 = nearest_rank(&base_sorted, 75);
    let base_p95 = nearest_rank(&base_sorted, 95);

    struct Row {
        candidate_ref: String,
        eligible: bool,
        rejection_reason: Option<String>,
        p25_us: Option<i64>,
        p50_us: Option<i64>,
        p75_us: Option<i64>,
        p95_us: Option<i64>,
        speedup_ppm: Option<i64>,
        speedup_str: Option<String>,
        statistically_faster: bool,
        peak_memory_bytes: Option<i64>,
        patch_lines: i64,
    }

    let mut rejected_non_equiv = Vec::new();
    let mut rows = Vec::with_capacity(input.candidates.len());

    for c in &input.candidates {
        steps += c.samples_us.len() as u64 + 1;
        if !c.equivalent {
            rejected_non_equiv.push(c.candidate_ref.clone());
            rows.push(Row {
                candidate_ref: c.candidate_ref.clone(),
                eligible: false,
                rejection_reason: Some("equivalence_failed".into()),
                p25_us: None,
                p50_us: None,
                p75_us: None,
                p95_us: None,
                speedup_ppm: None,
                speedup_str: None,
                statistically_faster: false,
                peak_memory_bytes: c.peak_memory_bytes,
                patch_lines: c.patch_lines,
            });
            continue;
        }
        if c.samples_us.len() < input.min_samples {
            rows.push(Row {
                candidate_ref: c.candidate_ref.clone(),
                eligible: false,
                rejection_reason: Some("insufficient_samples".into()),
                p25_us: None,
                p50_us: None,
                p75_us: None,
                p95_us: None,
                speedup_ppm: None,
                speedup_str: None,
                statistically_faster: false,
                peak_memory_bytes: c.peak_memory_bytes,
                patch_lines: c.patch_lines,
            });
            continue;
        }

        let mut s = c.samples_us.clone();
        s.sort_unstable();
        let p25 = nearest_rank(&s, 25);
        let p50 = nearest_rank(&s, 50);
        let p75 = nearest_rank(&s, 75);
        let p95 = nearest_rank(&s, 95);
        let raw_ppm = ((base_p50 as u128) * 1_000_000u128) / (p50 as u128);
        let speedup_ppm = raw_ppm.min(i64::MAX as u128) as i64;
        let speedup_str = format_speedup_ppm(speedup_ppm);

        let mem_exceeded = match (input.max_memory_bytes, c.peak_memory_bytes) {
            (Some(cap), Some(used)) => used > cap,
            _ => false,
        };
        let iqr_ok = !input.require_disjoint_iqr || p75 < base_p25;
        let statistically_faster = p50 < base_p50 && iqr_ok;

        let (eligible, reason) = if mem_exceeded {
            (false, Some("memory_ceiling_exceeded".into()))
        } else if speedup_ppm < input.min_speedup_ppm {
            (false, Some("below_min_speedup".into()))
        } else if !statistically_faster {
            (false, Some("not_statistically_faster".into()))
        } else {
            (true, None)
        };

        rows.push(Row {
            candidate_ref: c.candidate_ref.clone(),
            eligible,
            rejection_reason: reason,
            p25_us: Some(p25),
            p50_us: Some(p50),
            p75_us: Some(p75),
            p95_us: Some(p95),
            speedup_ppm: Some(speedup_ppm),
            speedup_str: Some(speedup_str),
            statistically_faster,
            peak_memory_bytes: c.peak_memory_bytes,
            patch_lines: c.patch_lines,
        });
    }

    rows.sort_by(|a, b| {
        b.eligible
            .cmp(&a.eligible)
            .then_with(|| b.speedup_ppm.unwrap_or(0).cmp(&a.speedup_ppm.unwrap_or(0)))
            .then_with(|| a.p95_us.unwrap_or(i64::MAX).cmp(&b.p95_us.unwrap_or(i64::MAX)))
            .then_with(|| a.patch_lines.cmp(&b.patch_lines))
            .then_with(|| a.candidate_ref.cmp(&b.candidate_ref))
    });

    let best = rows.first().filter(|r| r.eligible);
    let best_ref = best
        .map(|r| TypedValue::Text(r.candidate_ref.clone()))
        .unwrap_or(TypedValue::Null);
    let best_speedup_ppm = best
        .and_then(|r| r.speedup_ppm)
        .map(TypedValue::Integer)
        .unwrap_or(TypedValue::Null);
    let best_speedup_str = best
        .and_then(|r| r.speedup_str.clone())
        .map(TypedValue::Text)
        .unwrap_or(TypedValue::Null);

    let ranked = rows
        .into_iter()
        .map(|r| {
            let mut rec = BTreeMap::new();
            rec.insert("candidate_ref".into(), TypedValue::Text(r.candidate_ref));
            rec.insert("eligible".into(), TypedValue::Boolean(r.eligible));
            rec.insert(
                "rejection_reason".into(),
                r.rejection_reason
                    .map(TypedValue::Text)
                    .unwrap_or(TypedValue::Null),
            );
            rec.insert(
                "p25_us".into(),
                r.p25_us.map(TypedValue::Integer).unwrap_or(TypedValue::Null),
            );
            rec.insert(
                "p50_us".into(),
                r.p50_us.map(TypedValue::Integer).unwrap_or(TypedValue::Null),
            );
            rec.insert(
                "p75_us".into(),
                r.p75_us.map(TypedValue::Integer).unwrap_or(TypedValue::Null),
            );
            rec.insert(
                "p95_us".into(),
                r.p95_us.map(TypedValue::Integer).unwrap_or(TypedValue::Null),
            );
            rec.insert(
                "speedup_ppm".into(),
                r.speedup_ppm
                    .map(TypedValue::Integer)
                    .unwrap_or(TypedValue::Null),
            );
            rec.insert(
                "speedup_str".into(),
                r.speedup_str
                    .map(TypedValue::Text)
                    .unwrap_or(TypedValue::Null),
            );
            rec.insert(
                "statistically_faster".into(),
                TypedValue::Boolean(r.statistically_faster),
            );
            rec.insert(
                "peak_memory_bytes".into(),
                r.peak_memory_bytes
                    .map(TypedValue::Integer)
                    .unwrap_or(TypedValue::Null),
            );
            TypedValue::Record(rec)
        })
        .collect();

    let mut out = BTreeMap::new();
    out.insert("baseline_p25_us".into(), TypedValue::Integer(base_p25));
    out.insert("baseline_p50_us".into(), TypedValue::Integer(base_p50));
    out.insert("baseline_p75_us".into(), TypedValue::Integer(base_p75));
    out.insert("baseline_p95_us".into(), TypedValue::Integer(base_p95));
    out.insert("best_candidate_ref".into(), best_ref);
    out.insert("best_speedup_ppm".into(), best_speedup_ppm);
    out.insert("best_speedup_str".into(), best_speedup_str);
    out.insert("ranked".into(), TypedValue::List(ranked));
    out.insert(
        "rejected_non_equivalent".into(),
        TypedValue::List(
            rejected_non_equiv
                .into_iter()
                .map(TypedValue::Text)
                .collect(),
        ),
    );
    (TypedValue::Record(out), steps)
}
