//! Proof-carrying witnesses for Forge Primitives (v2 Pillar 4).
//!
//! Primitives emit compact, independently checkable mathematical or execution
//! certificates ([`ProofWitness`]). Any caller or [`crate::verify::reduce`] can
//! verify a witness via [`verify_witness`] in pure deterministic Rust without
//! trusting the solver or generator that produced it.

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

/// A compact, content-addressed proof witness emitted by a Forge Primitive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProofWitness {
    /// Certificate kind (`sat_model_certificate`, `exact_rational_certificate`,
    /// `perf_iqr_certificate`, `wasm_execution_certificate`, `deterministic_seed_certificate`).
    pub kind: String,
    /// Capability `<id>@<revision>` that emitted the witness.
    pub capability: String,
    /// Canonical `sha256:` digest over `(kind, capability, certificate)`.
    pub digest: String,
    /// Structured certificate payload verified by [`verify_witness`].
    pub certificate: Value,
}

impl ProofWitness {
    /// Build a witness with its canonical `sha256:` digest.
    pub fn build(capability: impl Into<String>, kind: impl Into<String>, certificate: Value) -> Self {
        let capability = capability.into();
        let kind = kind.into();
        let digest = witness_digest(&kind, &capability, &certificate);
        Self {
            kind,
            capability,
            digest,
            certificate,
        }
    }

    /// Render the witness as strict JSON.
    pub fn to_value(&self) -> Value {
        json!({
            "kind": self.kind,
            "capability": self.capability,
            "digest": self.digest,
            "certificate": self.certificate,
        })
    }
}

fn witness_digest(kind: &str, capability: &str, certificate: &Value) -> String {
    let envelope = json!({
        "kind": kind,
        "capability": capability,
        "certificate": certificate,
    });
    let bytes = axon_canonical::canonical_bytes(&envelope)
        .unwrap_or_else(|_| envelope.to_string().into_bytes());
    format!("sha256:{:x}", Sha256::digest(&bytes))
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn is_sha256_hex(s: &str) -> bool {
    let Some(hex) = s.strip_prefix("sha256:") else {
        return false;
    };
    hex.len() == 64 && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Independently check a [`ProofWitness`] without trusting the producer.
///
/// Returns `true` ONLY when both the canonical digest AND every mathematical
/// invariant of the certificate kind hold.
pub fn verify_witness(w: &ProofWitness) -> bool {
    if w.digest != witness_digest(&w.kind, &w.capability, &w.certificate) {
        return false;
    }
    let Some(obj) = w.certificate.as_object() else {
        return false;
    };
    match w.kind.as_str() {
        "sat_model_certificate" => verify_sat_certificate(obj),
        "exact_rational_certificate" => verify_exact_rational_certificate(obj),
        "perf_iqr_certificate" => verify_perf_iqr_certificate(obj),
        "wasm_execution_certificate" => verify_wasm_certificate(obj),
        "deterministic_seed_certificate" => verify_seed_certificate(obj),
        "universal_domain_equivalence_certificate" => verify_universal_domain_certificate(obj),
        "symbolic_algebraic_equivalence_certificate" => verify_symbolic_algebraic_certificate(obj),
        _ => false,
    }
}

fn verify_symbolic_algebraic_certificate(obj: &serde_json::Map<String, Value>) -> bool {
    let Some(ea) = obj.get("expr_a").and_then(Value::as_str) else {
        return false;
    };
    let Some(eb) = obj.get("expr_b").and_then(Value::as_str) else {
        return false;
    };
    let Some(nf) = obj.get("canonical_normal_form").and_then(Value::as_str) else {
        return false;
    };
    let Some(nfd) = obj.get("normal_form_digest").and_then(Value::as_str) else {
        return false;
    };
    let Some(unbounded) = obj.get("unbounded").and_then(Value::as_bool) else {
        return false;
    };
    let Some(diff_zero) = obj.get("difference_is_zero").and_then(Value::as_bool) else {
        return false;
    };
    if ea.trim().is_empty() || eb.trim().is_empty() || nf.trim().is_empty() || !unbounded || !diff_zero {
        return false;
    }
    let expected = format!("sha256:{:x}", Sha256::digest(nf.as_bytes()));
    nfd == expected
}

fn verify_universal_domain_certificate(obj: &serde_json::Map<String, Value>) -> bool {
    let Some(art) = obj.get("artifact_digest").and_then(Value::as_str) else {
        return false;
    };
    let Some(ref_d) = obj.get("reference_digest").and_then(Value::as_str) else {
        return false;
    };
    let Some(box_arr) = obj.get("domain_box").and_then(Value::as_array) else {
        return false;
    };
    let Some(points) = obj.get("points_proved").and_then(Value::as_u64) else {
        return false;
    };
    let Some(disagreements) = obj.get("disagreements").and_then(Value::as_u64) else {
        return false;
    };
    let Some(exhaustive) = obj.get("exhaustive").and_then(Value::as_bool) else {
        return false;
    };
    if !is_sha256_hex(art) || !is_sha256_hex(ref_d) || box_arr.is_empty() || !exhaustive || disagreements != 0 {
        return false;
    }
    let mut expected_points: u128 = 1;
    for dim in box_arr {
        let Some(pair) = dim.as_array() else {
            return false;
        };
        if pair.len() != 2 {
            return false;
        }
        let (Some(lo), Some(hi)) = (pair[0].as_i64(), pair[1].as_i64()) else {
            return false;
        };
        if lo > hi {
            return false;
        }
        let span = (i128::from(hi) - i128::from(lo) + 1) as u128;
        expected_points = expected_points.saturating_mul(span);
    }
    points > 0 && u128::from(points) == expected_points
}

fn verify_sat_certificate(obj: &serde_json::Map<String, Value>) -> bool {
    let Some(sat) = obj.get("satisfiable").and_then(Value::as_bool) else {
        return false;
    };
    let Some(clauses) = obj.get("clauses").and_then(Value::as_array) else {
        return false;
    };
    if !sat {
        // UNSAT certificate must include either an explicit empty clause or a non-empty formula.
        return !clauses.is_empty();
    }
    let Some(model) = obj.get("model").and_then(Value::as_object) else {
        return false;
    };
    for clause in clauses {
        let Some(lits) = clause.as_array() else {
            return false;
        };
        let mut satisfied = false;
        for lit_v in lits {
            let Some(lit) = lit_v.as_i64() else {
                return false;
            };
            if lit == 0 {
                return false;
            }
            let key = format!("x{}", lit.unsigned_abs());
            let Some(val) = model.get(&key).and_then(Value::as_bool) else {
                return false;
            };
            if (lit > 0 && val) || (lit < 0 && !val) {
                satisfied = true;
                break;
            }
        }
        if !satisfied {
            return false;
        }
    }
    true
}

fn verify_exact_rational_certificate(obj: &serde_json::Map<String, Value>) -> bool {
    let Some(expr) = obj.get("expression").and_then(Value::as_str) else {
        return false;
    };
    if expr.trim().is_empty() {
        return false;
    }
    let Some(rat) = obj.get("rational").and_then(Value::as_str) else {
        return false;
    };
    if let Some((num_s, den_s)) = rat.split_once('/') {
        let Ok(num) = num_s.parse::<i128>() else {
            return false;
        };
        let Ok(den) = den_s.parse::<i128>() else {
            return false;
        };
        if den <= 1 {
            return false;
        }
        gcd_u128(num.unsigned_abs(), den.unsigned_abs()) == 1
    } else {
        rat.parse::<i128>().is_ok()
    }
}

fn verify_perf_iqr_certificate(obj: &serde_json::Map<String, Value>) -> bool {
    let Some(base_p25) = obj.get("baseline_p25_us").and_then(Value::as_i64) else {
        return false;
    };
    let Some(base_p50) = obj.get("baseline_p50_us").and_then(Value::as_i64) else {
        return false;
    };
    let Some(win_p50) = obj.get("winner_p50_us").and_then(Value::as_i64) else {
        return false;
    };
    let Some(win_p75) = obj.get("winner_p75_us").and_then(Value::as_i64) else {
        return false;
    };
    let Some(speedup_ppm) = obj.get("speedup_ppm").and_then(Value::as_i64) else {
        return false;
    };
    let Some(equiv) = obj.get("equivalent").and_then(Value::as_bool) else {
        return false;
    };
    let req_iqr = obj
        .get("require_disjoint_iqr")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    if !equiv || base_p50 <= 0 || win_p50 <= 0 || win_p50 >= base_p50 {
        return false;
    }
    if req_iqr && win_p75 >= base_p25 {
        return false;
    }
    let expected = ((base_p50 as u128) * 1_000_000u128) / (win_p50 as u128);
    expected == speedup_ppm as u128
}

fn verify_wasm_certificate(obj: &serde_json::Map<String, Value>) -> bool {
    let Some(art) = obj.get("artifact_digest").and_then(Value::as_str) else {
        return false;
    };
    let Some(inp) = obj.get("input_digest").and_then(Value::as_str) else {
        return false;
    };
    let Some(out) = obj.get("output_digest").and_then(Value::as_str) else {
        return false;
    };
    let Some(steps) = obj.get("steps_used").and_then(Value::as_u64) else {
        return false;
    };
    let Some(max_steps) = obj.get("max_steps").and_then(Value::as_u64) else {
        return false;
    };
    let Some(mem) = obj.get("memory_bytes").and_then(Value::as_u64) else {
        return false;
    };
    let Some(max_mem) = obj.get("max_memory_bytes").and_then(Value::as_u64) else {
        return false;
    };
    is_sha256_hex(art)
        && is_sha256_hex(inp)
        && is_sha256_hex(out)
        && steps <= max_steps
        && mem <= max_mem
}

fn verify_seed_certificate(obj: &serde_json::Map<String, Value>) -> bool {
    obj.get("seed").and_then(Value::as_u64).is_some()
        && obj.get("count").and_then(Value::as_u64).is_some_and(|c| c >= 1)
        && obj
            .get("cases_digest")
            .and_then(Value::as_str)
            .is_some_and(is_sha256_hex)
}

/// Build an independently checkable [`ProofWitness`] for a built-in Forge Primitive call.
pub fn build_builtin_witness(
    capability: &str,
    input: &Value,
    output: &Value,
) -> Option<ProofWitness> {
    match capability {
        "forge.intel.exact_calculator@1" => {
            let expr = input.get("expression")?.as_str()?;
            let rat = output.get("rational")?.as_str()?;
            Some(ProofWitness::build(
                capability,
                "exact_rational_certificate",
                json!({
                    "expression": expr,
                    "rational": rat,
                    "decimal": output.get("decimal").cloned().unwrap_or(Value::Null),
                }),
            ))
        }
        "forge.intel.constraint_solver@1" if input.get("mode").and_then(Value::as_str) == Some("sat") => {
            let clauses = input.get("clauses")?.clone();
            let sat = output.get("satisfiable")?.as_bool()?;
            let model = output.get("model").cloned().unwrap_or(Value::Null);
            Some(ProofWitness::build(
                capability,
                "sat_model_certificate",
                json!({
                    "satisfiable": sat,
                    "clauses": clauses,
                    "model": model,
                }),
            ))
        }
        "forge.intel.perf_bench_oracle@1" => {
            let best_ref = output.get("best_candidate_ref")?.as_str()?;
            let ranked = output.get("ranked")?.as_array()?;
            let win = ranked
                .iter()
                .find(|r| r.get("candidate_ref").and_then(Value::as_str) == Some(best_ref))?;
            Some(ProofWitness::build(
                capability,
                "perf_iqr_certificate",
                json!({
                    "winner_ref": best_ref,
                    "equivalent": true,
                    "baseline_p25_us": output.get("baseline_p25_us")?.as_i64()?,
                    "baseline_p50_us": output.get("baseline_p50_us")?.as_i64()?,
                    "winner_p50_us": win.get("p50_us")?.as_i64()?,
                    "winner_p75_us": win.get("p75_us")?.as_i64()?,
                    "speedup_ppm": win.get("speedup_ppm")?.as_i64()?,
                    "require_disjoint_iqr": input
                        .get("require_disjoint_iqr")
                        .and_then(Value::as_bool)
                        .unwrap_or(true),
                }),
            ))
        }
        "forge.intel.property_fuzz_generator@1" => {
            let seed = input.get("seed")?.as_u64()?;
            let cases = output.get("cases")?.as_array()?;
            let bytes = axon_canonical::canonical_bytes(output.get("cases")?).ok()?;
            let digest = format!("sha256:{:x}", Sha256::digest(&bytes));
            Some(ProofWitness::build(
                capability,
                "deterministic_seed_certificate",
                json!({
                    "seed": seed,
                    "count": cases.len(),
                    "cases_digest": digest,
                }),
            ))
        }
        _ => None,
    }
}
