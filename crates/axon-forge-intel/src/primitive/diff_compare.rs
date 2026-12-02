//! Differential behavioral comparator & candidate ranker ForgePrimitive
//! (`forge.intel.differential_comparator@1`).
//!
//! Performs deterministic coding verification analysis over candidate runs:
//! - Groups candidates into behavioral equivalence clusters by canonical
//!   output fingerprint digest (`sha256:...`).
//! - Quarantines suspicious *generated* tests that fail 100% of candidates
//!   when at least two candidates exist and at least one passes every trusted
//!   test. Pinned *trusted* tests are NEVER quarantined.
//! - Ranks candidates hard-gate-first: trusted all-pass > trusted pass count >
//!   active generated pass count > smaller patch size > canonical candidate ref.

use std::collections::{BTreeMap, BTreeSet};

use sha2::{Digest, Sha256};

use crate::contracts::ForgePrimitiveManifest;
use crate::error::Result;
use crate::primitive::{
    Applicability, Context, ExecutionResult, ForgePrimitive, Native, ResourceEstimate, TypedValue,
};
use crate::proc::CancelToken;

/// The capability reference this ForgePrimitive implements.
pub const CAPABILITY: &str = "forge.intel.differential_comparator@1";

/// Maximum candidates accepted in one invocation.
pub const MAX_CANDIDATES: usize = 64;

const MANIFEST_JSON: &str = include_str!("../../manifests/differential-comparator.manifest.json");
const MODEL_JSON: &str = include_str!("../../manifests/differential-comparator.resource-model.json");
const SOURCE: &[u8] = include_bytes!("diff_compare.rs");

/// Differential behavioral comparator & candidate ranking ForgePrimitive.
#[derive(Debug, Clone)]
pub struct DifferentialComparator {
    native: Native,
}

impl DifferentialComparator {
    /// Embedded checked-in manifest JSON.
    pub const MANIFEST_JSON: &'static str = MANIFEST_JSON;
    /// Embedded source bytes hashed by the manifest's `artifact_digest`.
    pub const SOURCE: &'static [u8] = SOURCE;

    /// Load the checked-in manifest and verify its `artifact_digest` against
    /// this source file.
    pub fn new() -> Result<Self> {
        Ok(Self {
            native: Native::load(CAPABILITY, MANIFEST_JSON, MODEL_JSON, SOURCE)?,
        })
    }
}

impl ForgePrimitive for DifferentialComparator {
    fn manifest(&self) -> &ForgePrimitiveManifest {
        &self.native.manifest
    }

    fn supports(&self, input: &TypedValue, _context: &Context) -> Applicability {
        match parse_candidates(input) {
            Some(cands) if !cands.is_empty() && cands.len() <= MAX_CANDIDATES => {
                Applicability::Applicable
            }
            _ => Applicability::Unsupported,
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
            let candidates = parse_candidates(input)?;
            let (out, steps) = compare_candidates(&candidates);
            Some((out, steps))
        })
    }
}

/// One candidate's test, fingerprint, and optional performance benchmark summary.
#[derive(Debug, Clone)]
pub struct CandidateSnapshot {
    pub candidate_ref: String,
    pub patch_lines: i64,
    pub trusted_results: BTreeMap<String, bool>,
    pub generated_results: BTreeMap<String, bool>,
    pub fingerprints: BTreeMap<String, String>,
    /// Optional verified speedup ratio in parts-per-million (`1_000_000` = 1.00x).
    pub speedup_ppm: Option<i64>,
    /// Optional median runtime in microseconds (lower is faster).
    pub median_us: Option<i64>,
}

fn parse_bool_map(v: &TypedValue) -> Option<BTreeMap<String, bool>> {
    let TypedValue::Record(map) = v else {
        return None;
    };
    let mut out = BTreeMap::new();
    for (k, val) in map {
        let TypedValue::Boolean(b) = val else {
            return None;
        };
        out.insert(k.clone(), *b);
    }
    Some(out)
}

fn parse_text_map(v: &TypedValue) -> Option<BTreeMap<String, String>> {
    let TypedValue::Record(map) = v else {
        return None;
    };
    let mut out = BTreeMap::new();
    for (k, val) in map {
        let TypedValue::Text(s) = val else {
            return None;
        };
        out.insert(k.clone(), s.clone());
    }
    Some(out)
}

fn parse_candidates(input: &TypedValue) -> Option<Vec<CandidateSnapshot>> {
    let TypedValue::Record(root) = input else {
        return None;
    };
    if root.len() != 1 {
        return None;
    }
    let TypedValue::List(items) = root.get("candidates")? else {
        return None;
    };
    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let TypedValue::Record(rec) = item else {
            return None;
        };
        let TypedValue::Text(candidate_ref) = rec.get("candidate_ref")? else {
            return None;
        };
        if candidate_ref.is_empty() || !seen.insert(candidate_ref.clone()) {
            return None;
        }
        let TypedValue::Integer(patch_lines) = rec.get("patch_lines")? else {
            return None;
        };
        if *patch_lines < 0 {
            return None;
        }
        let trusted_results = parse_bool_map(rec.get("trusted_results")?)?;
        let generated_results = parse_bool_map(rec.get("generated_results")?)?;
        let fingerprints = parse_text_map(rec.get("fingerprints")?)?;
        for k in rec.keys() {
            if !matches!(
                k.as_str(),
                "candidate_ref"
                    | "patch_lines"
                    | "trusted_results"
                    | "generated_results"
                    | "fingerprints"
                    | "speedup_ppm"
                    | "median_us"
            ) {
                return None;
            }
        }
        let speedup_ppm = match rec.get("speedup_ppm") {
            None | Some(TypedValue::Null) => None,
            Some(TypedValue::Integer(v)) if *v >= 0 => Some(*v),
            Some(_) => return None,
        };
        let median_us = match rec.get("median_us") {
            None | Some(TypedValue::Null) => None,
            Some(TypedValue::Integer(v)) if *v > 0 => Some(*v),
            Some(_) => return None,
        };
        out.push(CandidateSnapshot {
            candidate_ref: candidate_ref.clone(),
            patch_lines: *patch_lines,
            trusted_results,
            generated_results,
            fingerprints,
            speedup_ppm,
            median_us,
        });
    }
    Some(out)
}

fn fingerprint_digest(fps: &BTreeMap<String, String>) -> String {
    let mut h = Sha256::new();
    h.update(b"FORGE-DIFF-FP\0v1\0");
    for (k, v) in fps {
        h.update((k.len() as u64).to_be_bytes());
        h.update(k.as_bytes());
        h.update((v.len() as u64).to_be_bytes());
        h.update(v.as_bytes());
    }
    format!("sha256:{:x}", h.finalize())
}

fn compare_candidates(candidates: &[CandidateSnapshot]) -> (TypedValue, u64) {
    let mut steps = 0u64;

    // 1. Collect all trusted test IDs (hard gates — never quarantined) and all generated test IDs.
    let mut all_trusted: BTreeSet<&str> = BTreeSet::new();
    let mut all_generated: BTreeSet<&str> = BTreeSet::new();
    for c in candidates {
        for k in c.trusted_results.keys() {
            all_trusted.insert(k.as_str());
        }
        for k in c.generated_results.keys() {
            all_generated.insert(k.as_str());
        }
        steps += (c.trusted_results.len() + c.generated_results.len() + c.fingerprints.len()) as u64
            + 1;
    }

    let trusted_pass_all = |c: &CandidateSnapshot| -> bool {
        all_trusted
            .iter()
            .all(|t| c.trusted_results.get(*t).copied().unwrap_or(false))
    };
    let any_passes_trusted = candidates.iter().any(&trusted_pass_all);

    // 2. Quarantine suspicious generated tests: fail 100% of candidates when >=2 candidates exist
    //    and at least one candidate passes every trusted test.
    let mut quarantined: BTreeSet<String> = BTreeSet::new();
    if candidates.len() >= 2 && any_passes_trusted {
        for test_id in &all_generated {
            let everyone_failed = candidates
                .iter()
                .all(|c| !c.generated_results.get(*test_id).copied().unwrap_or(false));
            if everyone_failed {
                quarantined.insert((*test_id).to_string());
            }
            steps += 1;
        }
    }

    // 3. Behavioral equivalence clusters by canonical fingerprint digest.
    let mut cluster_map: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut digest_by_cand: BTreeMap<String, String> = BTreeMap::new();
    for c in candidates {
        let d = fingerprint_digest(&c.fingerprints);
        cluster_map
            .entry(d.clone())
            .or_default()
            .push(c.candidate_ref.clone());
        digest_by_cand.insert(c.candidate_ref.clone(), d);
        steps += 1;
    }
    let mut clusters: Vec<TypedValue> = Vec::with_capacity(cluster_map.len());
    for (digest, mut members) in cluster_map {
        members.sort();
        let mut rec = BTreeMap::new();
        rec.insert("fingerprint_digest".into(), TypedValue::Text(digest));
        rec.insert(
            "members".into(),
            TypedValue::List(members.into_iter().map(TypedValue::Text).collect()),
        );
        clusters.push(TypedValue::Record(rec));
    }

    // 4. Hard-gate-first ranking.
    struct Scored<'a> {
        cand: &'a CandidateSnapshot,
        trusted_all: bool,
        trusted_passed: u64,
        generated_passed: u64,
    }
    let mut scored: Vec<Scored<'_>> = candidates
        .iter()
        .map(|cand| {
            let trusted_passed = all_trusted
                .iter()
                .filter(|t| cand.trusted_results.get(**t).copied().unwrap_or(false))
                .count() as u64;
            let trusted_all = trusted_passed == all_trusted.len() as u64;
            let generated_passed = all_generated
                .iter()
                .filter(|t| !quarantined.contains(**t))
                .filter(|t| cand.generated_results.get(**t).copied().unwrap_or(false))
                .count() as u64;
            Scored {
                cand,
                trusted_all,
                trusted_passed,
                generated_passed,
            }
        })
        .collect();
    scored.sort_by(|a, b| {
        b.trusted_all
            .cmp(&a.trusted_all)
            .then_with(|| b.trusted_passed.cmp(&a.trusted_passed))
            .then_with(|| b.generated_passed.cmp(&a.generated_passed))
            .then_with(|| {
                b.cand
                    .speedup_ppm
                    .unwrap_or(0)
                    .cmp(&a.cand.speedup_ppm.unwrap_or(0))
            })
            .then_with(|| {
                a.cand
                    .median_us
                    .unwrap_or(i64::MAX)
                    .cmp(&b.cand.median_us.unwrap_or(i64::MAX))
            })
            .then_with(|| a.cand.patch_lines.cmp(&b.cand.patch_lines))
            .then_with(|| a.cand.candidate_ref.cmp(&b.cand.candidate_ref))
    });

    let best_candidate_ref = scored
        .first()
        .filter(|s| s.trusted_all)
        .map(|s| TypedValue::Text(s.cand.candidate_ref.clone()))
        .unwrap_or(TypedValue::Null);

    let ranked = scored
        .into_iter()
        .map(|s| {
            let mut rec = BTreeMap::new();
            rec.insert(
                "candidate_ref".into(),
                TypedValue::Text(s.cand.candidate_ref.clone()),
            );
            rec.insert(
                "trusted_all_passed".into(),
                TypedValue::Boolean(s.trusted_all),
            );
            rec.insert(
                "trusted_passed".into(),
                TypedValue::Integer(s.trusted_passed as i64),
            );
            rec.insert(
                "active_generated_passed".into(),
                TypedValue::Integer(s.generated_passed as i64),
            );
            rec.insert("patch_lines".into(), TypedValue::Integer(s.cand.patch_lines));
            if let Some(sp) = s.cand.speedup_ppm {
                rec.insert("speedup_ppm".into(), TypedValue::Integer(sp));
            }
            if let Some(mu) = s.cand.median_us {
                rec.insert("median_us".into(), TypedValue::Integer(mu));
            }
            rec.insert(
                "fingerprint_digest".into(),
                TypedValue::Text(digest_by_cand[&s.cand.candidate_ref].clone()),
            );
            TypedValue::Record(rec)
        })
        .collect();

    let mut out = BTreeMap::new();
    out.insert("ranked".into(), TypedValue::List(ranked));
    out.insert("clusters".into(), TypedValue::List(clusters));
    out.insert(
        "quarantined_tests".into(),
        TypedValue::List(quarantined.into_iter().map(TypedValue::Text).collect()),
    );
    out.insert("best_candidate_ref".into(), best_candidate_ref);
    (TypedValue::Record(out), steps)
}
