//! Phase 2 (`axond` v0.2) — Daemon-Derived Stratified Calibration Router (`route.*`, `OS-I5`).
//!
//! Enforces Council-hardened epistemic routing:
//! - Confidence is derived inside `axond` (never self-reported by untrusted callers).
//! - Outcomes (`record_outcome`) are accepted ONLY from disjoint-lineage adjudicators
//!   and are single-use per `decision_id` (no self-grading, no double-counting).
//! - Graduation to `LocalFastPath` is stratified by `(model_id, model_rev, task_class, policy_epoch)`,
//!   gated on `samples >= min_samples`, `ece <= max_ece`, `roc_auc >= min_auc`, and
//!   carries a mandatory periodic `audit_sampled` flag so fast-path never loses observability.

use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const ROUTER_STATE_SCHEMA: &str = "axon.os.router_state/1";

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CalibrationKey {
    pub model_id: String,
    pub model_rev: String,
    pub task_class: String,
    pub policy_epoch: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationPolicy {
    pub min_samples: usize,
    pub window_size: usize,
    pub min_auc: f64,
    pub max_ece: f64,
    pub min_conf: f64,
    pub audit_every_n: u64,
}

impl Default for CalibrationPolicy {
    fn default() -> Self {
        Self {
            min_samples: 20,
            window_size: 100,
            min_auc: 0.72,
            max_ece: 0.12,
            min_conf: 0.80,
            audit_every_n: 10,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationReport {
    pub key: CalibrationKey,
    pub samples: usize,
    pub ece: Option<f64>,
    pub brier: Option<f64>,
    pub roc_auc: Option<f64>,
    pub fitted_temperature: f64,
    pub post_ece: Option<f64>,
    pub eligible_for_fastpath: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RouteDecisionKind {
    LocalFastPath { audit_sampled: bool },
    DualReview,
    FrontierEscalate { reason: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouteDecision {
    pub decision_id: String,
    pub caller_lineage: String,
    pub key: CalibrationKey,
    pub daemon_confidence: f64,
    pub kind: RouteDecisionKind,
}

#[derive(Debug)]
pub struct CalibrationRouter {
    policy: CalibrationPolicy,
    windows: HashMap<CalibrationKey, VecDeque<(f64, bool)>>,
    pending: HashMap<String, (String, CalibrationKey, f64)>,
    pending_order: VecDeque<String>,
    decision_seq: u64,
    fastpath_seq: u64,
}

const MAX_PENDING_DECISIONS: usize = 4096;

impl CalibrationRouter {
    pub fn new(policy: CalibrationPolicy) -> Self {
        Self {
            policy,
            windows: HashMap::new(),
            pending: HashMap::new(),
            pending_order: VecDeque::new(),
            decision_seq: 0,
            fastpath_seq: 0,
        }
    }

    /// Issue a routing decision using daemon-derived confidence for `(caller_lineage, key)`.
    pub fn decide(
        &mut self,
        caller_lineage: &str,
        key: CalibrationKey,
        daemon_confidence: f64,
    ) -> RouteDecision {
        self.decision_seq = self.decision_seq.saturating_add(1);
        let decision_id = format!("dec_{}", self.decision_seq);

        if !daemon_confidence.is_finite() || !(0.0..=1.0).contains(&daemon_confidence) {
            return RouteDecision {
                decision_id,
                caller_lineage: caller_lineage.to_string(),
                key,
                daemon_confidence,
                kind: RouteDecisionKind::FrontierEscalate {
                    reason: "non_finite_or_oob_confidence".into(),
                },
            };
        }

        let report = self.calibration(&key);
        let kind = if report.samples < self.policy.min_samples {
            RouteDecisionKind::FrontierEscalate {
                reason: format!(
                    "insufficient_samples_{}_lt_{}",
                    report.samples, self.policy.min_samples
                ),
            }
        } else if report.ece.map(|e| e > self.policy.max_ece).unwrap_or(true) {
            RouteDecisionKind::FrontierEscalate {
                reason: "ece_above_cap".into(),
            }
        } else if report.roc_auc.map(|a| a < self.policy.min_auc).unwrap_or(true) {
            RouteDecisionKind::FrontierEscalate {
                reason: "auc_below_floor".into(),
            }
        } else if daemon_confidence < self.policy.min_conf {
            RouteDecisionKind::FrontierEscalate {
                reason: "confidence_below_min".into(),
            }
        } else {
            self.fastpath_seq = self.fastpath_seq.saturating_add(1);
            let step = self.policy.audit_every_n.max(1);
            let audit_sampled = self.fastpath_seq % step == 0;
            RouteDecisionKind::LocalFastPath { audit_sampled }
        };

        self.pending.insert(
            decision_id.clone(),
            (caller_lineage.to_string(), key.clone(), daemon_confidence),
        );
        self.pending_order.push_back(decision_id.clone());
        while self.pending.len() > MAX_PENDING_DECISIONS {
            if let Some(oldest) = self.pending_order.pop_front() {
                self.pending.remove(&oldest);
            } else {
                break;
            }
        }
        // Drain already-adjudicated front entries so pending_order stays bounded
        while let Some(front) = self.pending_order.front() {
            if !self.pending.contains_key(front.as_str()) {
                self.pending_order.pop_front();
            } else {
                break;
            }
        }

        RouteDecision {
            decision_id,
            caller_lineage: caller_lineage.to_string(),
            key,
            daemon_confidence,
            kind,
        }
    }

    /// Record ground-truth outcome from an independent disjoint-lineage adjudicator (`OS-I5`).
    pub fn record_outcome(
        &mut self,
        decision_id: &str,
        adjudicator_lineage: &str,
        ground_truth_ok: bool,
    ) -> Result<(), String> {
        let Some((caller_lineage, _, _)) = self.pending.get(decision_id) else {
            return Err(format!("unknown or already-adjudicated decision `{decision_id}`"));
        };
        if adjudicator_lineage.trim().is_empty() || adjudicator_lineage == caller_lineage {
            return Err(format!(
                "SelfGradingDenied: adjudicator `{adjudicator_lineage}` must be disjoint from caller `{caller_lineage}`"
            ));
        }
        let (_, key, conf) = self.pending.remove(decision_id).unwrap();
        let cap = self.policy.window_size.max(1);
        let win = self.windows.entry(key).or_default();
        win.push_back((conf, ground_truth_ok));
        while win.len() > cap {
            win.pop_front();
        }
        Ok(())
    }

    /// Compute stratified ECE, Brier score, ROC-AUC, and temperature scaling for `key`.
    pub fn calibration(&self, key: &CalibrationKey) -> CalibrationReport {
        let Some(win) = self.windows.get(key) else {
            return CalibrationReport {
                key: key.clone(),
                samples: 0,
                ece: None,
                brier: None,
                roc_auc: None,
                fitted_temperature: 1.0,
                post_ece: None,
                eligible_for_fastpath: false,
            };
        };
        if win.is_empty() {
            return CalibrationReport {
                key: key.clone(),
                samples: 0,
                ece: None,
                brier: None,
                roc_auc: None,
                fitted_temperature: 1.0,
                post_ece: None,
                eligible_for_fastpath: false,
            };
        }

        let samples: Vec<(f64, bool)> = win.iter().copied().collect();
        let ece = compute_ece(&samples, 10);
        let brier = compute_brier(&samples);
        let roc_auc = compute_roc_auc(&samples);
        let (fitted_temperature, post_ece) = fit_temperature(&samples);
        let eligible_for_fastpath = samples.len() >= self.policy.min_samples
            && ece <= self.policy.max_ece
            && roc_auc.map(|a| a >= self.policy.min_auc).unwrap_or(false);

        CalibrationReport {
            key: key.clone(),
            samples: samples.len(),
            ece: Some(ece),
            brier: Some(brier),
            roc_auc,
            fitted_temperature,
            post_ece: Some(post_ece),
            eligible_for_fastpath,
        }
    }

    /// Atomically persist calibrated routing windows and policy to `path` with a
    /// SHA-256 tamper-detection digest (`axon.os.router_state/1`).
    pub fn save_atomic(&self, path: &Path) -> Result<(), String> {
        use std::io::Write as _;
        static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

        let mut windows: Vec<(CalibrationKey, Vec<(f64, bool)>)> = self
            .windows
            .iter()
            .map(|(k, v)| (k.clone(), v.iter().copied().collect()))
            .collect();
        windows.sort_by(|(ka, _), (kb, _)| ka.cmp(kb));

        let body = serde_json::json!({
            "schema": ROUTER_STATE_SCHEMA,
            "policy": &self.policy,
            "windows": &windows,
            "decision_seq": self.decision_seq,
            "fastpath_seq": self.fastpath_seq,
        });
        let body_bytes =
            serde_json::to_vec(&body).map_err(|e| format!("serialize router body: {e}"))?;
        let digest = sha256_hex(&body_bytes);

        let full = serde_json::json!({
            "schema": ROUTER_STATE_SCHEMA,
            "policy": &self.policy,
            "windows": &windows,
            "decision_seq": self.decision_seq,
            "fastpath_seq": self.fastpath_seq,
            "digest_sha256": digest,
        });
        let full_bytes =
            serde_json::to_vec(&full).map_err(|e| format!("serialize router file: {e}"))?;

        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let fname = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("router_state.json");
        let tmp_path = path.with_file_name(format!(".{fname}.{}.{}.tmp", std::process::id(), seq));
        {
            let mut f = std::fs::File::create(&tmp_path)
                .map_err(|e| format!("create router tmp: {e}"))?;
            f.write_all(&full_bytes)
                .and_then(|_| f.sync_all())
                .map_err(|e| format!("write/sync router tmp: {e}"))?;
        }
        std::fs::rename(&tmp_path, path).map_err(|e| format!("atomic rename router: {e}"))?;
        Ok(())
    }

    /// Load and verify a persisted `CalibrationRouter` state file. Fails closed with
    /// `RouterStateTampered` on schema or SHA-256 digest mismatch.
    pub fn load_verified(path: &Path) -> Result<Self, String> {
        #[derive(Deserialize)]
        struct RouterStateFile {
            schema: String,
            policy: CalibrationPolicy,
            windows: Vec<(CalibrationKey, Vec<(f64, bool)>)>,
            decision_seq: u64,
            fastpath_seq: u64,
            digest_sha256: String,
        }

        let bytes = std::fs::read(path).map_err(|e| format!("read router state: {e}"))?;
        let parsed: RouterStateFile =
            serde_json::from_slice(&bytes).map_err(|e| format!("parse router state: {e}"))?;
        if parsed.schema != ROUTER_STATE_SCHEMA {
            return Err(format!(
                "RouterStateTampered: unsupported schema `{}`",
                parsed.schema
            ));
        }
        let body = serde_json::json!({
            "schema": &parsed.schema,
            "policy": &parsed.policy,
            "windows": &parsed.windows,
            "decision_seq": parsed.decision_seq,
            "fastpath_seq": parsed.fastpath_seq,
        });
        let body_bytes =
            serde_json::to_vec(&body).map_err(|e| format!("re-serialize router body: {e}"))?;
        let computed = sha256_hex(&body_bytes);
        if computed != parsed.digest_sha256 {
            return Err(format!(
                "RouterStateTampered: digest mismatch (expected {}, got {computed})",
                parsed.digest_sha256
            ));
        }

        let mut windows = HashMap::with_capacity(parsed.windows.len());
        let win_cap = parsed.policy.window_size.max(1);
        for (k, entries) in parsed.windows {
            let mut q = VecDeque::with_capacity(entries.len().min(win_cap));
            let skip = entries.len().saturating_sub(win_cap);
            for item in entries.into_iter().skip(skip) {
                q.push_back(item);
            }
            windows.insert(k, q);
        }
        Ok(Self {
            policy: parsed.policy,
            windows,
            pending: HashMap::new(),
            pending_order: VecDeque::new(),
            decision_seq: parsed.decision_seq,
            fastpath_seq: parsed.fastpath_seq,
        })
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let d = Sha256::digest(bytes);
    let mut out = String::with_capacity(d.len() * 2);
    for b in d {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

pub fn apply_temperature_scaling(p: f64, temperature: f64) -> f64 {
    let clamped = p.clamp(1e-6, 1.0 - 1e-6);
    let logit = (clamped / (1.0 - clamped)).ln();
    let scaled = logit / temperature.max(1e-3);
    1.0 / (1.0 + (-scaled).exp())
}

fn compute_brier(samples: &[(f64, bool)]) -> f64 {
    let n = samples.len() as f64;
    samples
        .iter()
        .map(|&(p, y)| {
            let yv = if y { 1.0 } else { 0.0 };
            (p - yv).powi(2)
        })
        .sum::<f64>()
        / n
}

fn compute_ece(samples: &[(f64, bool)], num_bins: usize) -> f64 {
    let n = samples.len() as f64;
    let mut ece = 0.0;
    for b in 0..num_bins {
        let lo = (b as f64) / (num_bins as f64);
        let hi = ((b + 1) as f64) / (num_bins as f64);
        let mut cnt = 0usize;
        let mut sum_p = 0.0;
        let mut sum_y = 0.0;
        for &(p, y) in samples {
            if (p >= lo && p < hi) || (b + 1 == num_bins && (p - 1.0).abs() <= 1e-12) {
                cnt += 1;
                sum_p += p;
                if y {
                    sum_y += 1.0;
                }
            }
        }
        if cnt > 0 {
            let cf = cnt as f64;
            ece += (cf / n) * ((sum_y / cf) - (sum_p / cf)).abs();
        }
    }
    ece
}

fn compute_roc_auc(samples: &[(f64, bool)]) -> Option<f64> {
    let pos: Vec<f64> = samples.iter().filter(|&&(_, y)| y).map(|&(p, _)| p).collect();
    let neg: Vec<f64> = samples.iter().filter(|&&(_, y)| !y).map(|&(p, _)| p).collect();
    if pos.is_empty() || neg.is_empty() {
        return None;
    }
    let mut wins = 0.0f64;
    for &ps in &pos {
        for &ns in &neg {
            if ps > ns {
                wins += 1.0;
            } else if (ps - ns).abs() <= 1e-12 {
                wins += 0.5;
            }
        }
    }
    Some(wins / ((pos.len() * neg.len()) as f64))
}

fn fit_temperature(samples: &[(f64, bool)]) -> (f64, f64) {
    let log_lo = 0.25f64.ln();
    let log_hi = 8.0f64.ln();
    let steps = 48usize;
    let mut best_t = 1.0f64;
    let mut best_brier = f64::INFINITY;
    let mut best_ece = compute_ece(samples, 10);
    for i in 0..=steps {
        let frac = (i as f64) / (steps as f64);
        let t = (log_lo + frac * (log_hi - log_lo)).exp();
        let scaled: Vec<(f64, bool)> = samples
            .iter()
            .map(|&(p, y)| (apply_temperature_scaling(p, t), y))
            .collect();
        let b = compute_brier(&scaled);
        if b < best_brier {
            best_brier = b;
            best_t = t;
            best_ece = compute_ece(&scaled, 10);
        }
    }
    (best_t, best_ece)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wave_os5_stratified_calibration_and_disjoint_adjudicator() {
        let mut router = CalibrationRouter::new(CalibrationPolicy {
            min_samples: 20,
            window_size: 100,
            min_auc: 0.72,
            max_ece: 0.12,
            min_conf: 0.80,
            audit_every_n: 3,
        });
        let key_rust = CalibrationKey {
            model_id: "axon-small-reviewer".into(),
            model_rev: "rev_1".into(),
            task_class: "rust_compiler".into(),
            policy_epoch: 1,
        };
        let key_simd = CalibrationKey {
            model_id: "axon-small-reviewer".into(),
            model_rev: "rev_1".into(),
            task_class: "simd_kernel".into(),
            policy_epoch: 1,
        };

        // 1. Cold start fails closed + NaN fails closed
        let cold = router.decide("agent_a", key_rust.clone(), 0.95);
        assert!(matches!(cold.kind, RouteDecisionKind::FrontierEscalate { .. }));
        let nan_dec = router.decide("agent_a", key_rust.clone(), f64::NAN);
        assert!(matches!(nan_dec.kind, RouteDecisionKind::FrontierEscalate { .. }));

        // 2. Self-grading MUST fail closed
        let self_err = router.record_outcome(&cold.decision_id, "agent_a", true).unwrap_err();
        assert!(self_err.starts_with("SelfGradingDenied"), "got: {self_err}");

        // 3. Feed 20 well-calibrated disjoint-lineage outcomes (10 positives @ 0.92, 10 negatives @ 0.08)
        router.record_outcome(&cold.decision_id, "neon_oracle", true).unwrap();
        for i in 0..19 {
            let (conf, ok) = if i % 2 == 1 { (0.92, true) } else { (0.08, false) };
            let d = router.decide("agent_a", key_rust.clone(), conf);
            router.record_outcome(&d.decision_id, "neon_oracle", ok).unwrap();
        }

        let rep = router.calibration(&key_rust);
        assert!(rep.eligible_for_fastpath, "well-calibrated model should graduate: {rep:?}");
        assert!(rep.roc_auc.unwrap() >= 0.95);
        assert!(rep.ece.unwrap() <= 0.12);

        // 4. Graduated calls enter LocalFastPath and hit periodic randomized audit (`audit_every_n = 3`)
        let d1 = router.decide("agent_a", key_rust.clone(), 0.93);
        let d2 = router.decide("agent_a", key_rust.clone(), 0.93);
        let d3 = router.decide("agent_a", key_rust.clone(), 0.93);
        assert_eq!(d1.kind, RouteDecisionKind::LocalFastPath { audit_sampled: false });
        assert_eq!(d2.kind, RouteDecisionKind::LocalFastPath { audit_sampled: false });
        assert_eq!(d3.kind, RouteDecisionKind::LocalFastPath { audit_sampled: true });

        // 5. Stratification: uncalibrated `simd_kernel` task_class MUST still fail closed!
        let simd_dec = router.decide("agent_a", key_simd, 0.99);
        assert!(matches!(simd_dec.kind, RouteDecisionKind::FrontierEscalate { .. }));
    }
}
