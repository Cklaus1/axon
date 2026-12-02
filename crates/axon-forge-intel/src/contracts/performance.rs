//! `PerformanceReportPayload` (`performance-report-payload.schema.json`).

use std::collections::BTreeMap;

use serde_json::Value;

use super::common::{require_experiment_ref, require_ref, Metric};
use super::experiment::DIRECT_NATIVE;
use super::walk::{str_enum, uint, ArrayRule, Obj, Out};
use super::{Contract, ContractKind};
use crate::error::{ForgeError, Result};

const K: &str = "performance-report-payload";

/// The metric keys every arm must carry. Further keys are allowed; every value
/// is a [`Metric`].
pub const REQUIRED_ARM_METRICS: [&str; 6] = [
    "wall_ms_p50",
    "wall_ms_p95",
    "device_ms_total",
    "peak_memory_bytes",
    "tokens_generated",
    "tokens_forced",
];

str_enum! {
    /// Advice to the proposer. Never an admission; there is no fourth value.
    Recommendation {
        Submit => "SUBMIT",
        Hold => "HOLD",
        Stop => "STOP",
    }
}

/// `break_even_requests` is optional and nullable, and the two are different
/// documents: absent says nothing, `null` says "no break-even" (the reason goes
/// in `measurement_limitations`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BreakEven {
    /// The property is absent.
    #[default]
    Absent,
    /// The property is present and `null`.
    Null,
    /// The property is an integer, at least 1.
    Requests(u64),
}

/// One arm of the comparison. Every count is against `tasks_total` (I022).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PerformanceArm {
    pub arm: String,
    /// The whole population, at least 1.
    pub tasks_total: u64,
    pub verified_successes: u64,
    pub accepted: u64,
    pub wrong_accepted: u64,
    pub abstained: u64,
    pub timed_out: u64,
    pub cancel_requested: u64,
    pub cancel_acknowledged: u64,
    /// Contains every key of [`REQUIRED_ARM_METRICS`].
    pub metrics: BTreeMap<String, Metric>,
}

/// Every lifecycle cost category (I020).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LifecycleCosts {
    pub discovery: Metric,
    pub compilation: Metric,
    pub evaluation: Metric,
    pub failed_research: Metric,
    pub maintenance: Metric,
}

impl LifecycleCosts {
    /// Reads the closed object of the five categories, each a metric.
    pub(crate) fn read(kind: &'static str, mut o: Obj<'_>) -> Result<LifecycleCosts> {
        let mut metric = |key: &'static str| -> Result<Metric> {
            let v = o.req(key)?;
            Metric::from_value(kind, o.at(key), v)
        };
        let out = LifecycleCosts {
            discovery: metric("discovery")?,
            compilation: metric("compilation")?,
            evaluation: metric("evaluation")?,
            failed_research: metric("failed_research")?,
            maintenance: metric("maintenance")?,
        };
        o.finish()?;
        Ok(out)
    }
}

/// A measured comparison of a candidate against an incumbent. Advice only:
/// `is_admission` is the constant `false` and is not a field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PerformanceReportPayload {
    pub axon_evidence_ref: String,
    pub axon_experiment_ref: String,
    pub candidate_ref: String,
    pub incumbent_ref: String,
    pub workload_ref: String,
    /// At least one; contains `direct_native` (I009).
    pub baselines: Vec<String>,
    /// At least two.
    pub arms: Vec<PerformanceArm>,
    pub lifecycle_costs: LifecycleCosts,
    pub break_even_requests: BreakEven,
    pub measurement_limitations: Vec<String>,
    pub recommendation: Recommendation,
}

impl Contract for PerformanceReportPayload {
    const KIND: ContractKind = ContractKind::PerformanceReportPayload;

    fn from_value(value: &Value) -> Result<Self> {
        let mut o = Obj::new(K, "$", value)?;
        let axon_evidence_ref = o.string("axon_evidence_ref", 1)?;
        let axon_experiment_ref = o.string("axon_experiment_ref", 1)?;
        let candidate_ref = o.string("candidate_ref", 1)?;
        let incumbent_ref = o.string("incumbent_ref", 1)?;
        let workload_ref = o.string("workload_ref", 1)?;
        let baselines = o.strings(
            "baselines",
            ArrayRule {
                contains: Some(DIRECT_NATIVE),
                ..ArrayRule::NON_EMPTY
            },
        )?;
        let mut arms = Vec::new();
        for (path, item) in o.array("arms", 2)? {
            let mut a = Obj::new(K, path, item)?;
            let arm = a.string("arm", 1)?;
            let tasks_total = a.uint("tasks_total", 1)?;
            let verified_successes = a.uint("verified_successes", 0)?;
            let accepted = a.uint("accepted", 0)?;
            let wrong_accepted = a.uint("wrong_accepted", 0)?;
            let abstained = a.uint("abstained", 0)?;
            let timed_out = a.uint("timed_out", 0)?;
            let cancel_requested = a.uint("cancel_requested", 0)?;
            let cancel_acknowledged = a.uint("cancel_acknowledged", 0)?;
            // An open map: six required keys, every value a metric.
            let m = a.object("metrics")?;
            let mut metrics = BTreeMap::new();
            for (key, v) in m.map() {
                metrics.insert(key.clone(), Metric::from_value(K, m.at(key), v)?);
            }
            for key in REQUIRED_ARM_METRICS {
                if !metrics.contains_key(key) {
                    return Err(ForgeError::schema(
                        K,
                        m.at(key),
                        format!("missing required property `{key}`"),
                    ));
                }
            }
            a.finish()?;
            arms.push(PerformanceArm {
                arm,
                tasks_total,
                verified_successes,
                accepted,
                wrong_accepted,
                abstained,
                timed_out,
                cancel_requested,
                cancel_acknowledged,
                metrics,
            });
        }
        let lifecycle_costs = LifecycleCosts::read(K, o.object("lifecycle_costs")?)?;
        // oneOf [integer >= 1, null]; absent is a third, distinct state.
        let break_even_requests = match o.opt("break_even_requests") {
            None => BreakEven::Absent,
            Some(Value::Null) => BreakEven::Null,
            Some(v) => BreakEven::Requests(uint(K, &o.at("break_even_requests"), v, 1)?),
        };
        let out = PerformanceReportPayload {
            axon_evidence_ref,
            axon_experiment_ref,
            candidate_ref,
            incumbent_ref,
            workload_ref,
            baselines,
            arms,
            lifecycle_costs,
            break_even_requests,
            measurement_limitations: o.strings("measurement_limitations", ArrayRule::ANY)?,
            recommendation: o.enumeration("recommendation")?,
        };
        o.const_false("is_admission")?;
        o.finish()?;
        Ok(out)
    }

    fn to_value(&self) -> Value {
        let arms: Vec<Value> = self
            .arms
            .iter()
            .map(|a| {
                let mut metrics = serde_json::Map::new();
                for (key, metric) in &a.metrics {
                    metrics.insert(key.clone(), metric.to_value());
                }
                Out::new()
                    .put("arm", a.arm.as_str())
                    .put("tasks_total", a.tasks_total)
                    .put("verified_successes", a.verified_successes)
                    .put("accepted", a.accepted)
                    .put("wrong_accepted", a.wrong_accepted)
                    .put("abstained", a.abstained)
                    .put("timed_out", a.timed_out)
                    .put("cancel_requested", a.cancel_requested)
                    .put("cancel_acknowledged", a.cancel_acknowledged)
                    .put("metrics", Value::Object(metrics))
                    .done()
            })
            .collect();
        let costs = Out::new()
            .put("discovery", self.lifecycle_costs.discovery.to_value())
            .put("compilation", self.lifecycle_costs.compilation.to_value())
            .put("evaluation", self.lifecycle_costs.evaluation.to_value())
            .put(
                "failed_research",
                self.lifecycle_costs.failed_research.to_value(),
            )
            .put("maintenance", self.lifecycle_costs.maintenance.to_value())
            .done();
        let out = Out::new()
            .put("axon_evidence_ref", self.axon_evidence_ref.as_str())
            .put("axon_experiment_ref", self.axon_experiment_ref.as_str())
            .put("candidate_ref", self.candidate_ref.as_str())
            .put("incumbent_ref", self.incumbent_ref.as_str())
            .put("workload_ref", self.workload_ref.as_str())
            .put("baselines", self.baselines.clone())
            .put("arms", arms)
            .put("lifecycle_costs", costs);
        let out = match self.break_even_requests {
            BreakEven::Absent => out,
            BreakEven::Null => out.put("break_even_requests", Value::Null),
            BreakEven::Requests(n) => out.put("break_even_requests", n),
        };
        out.put(
            "measurement_limitations",
            self.measurement_limitations.clone(),
        )
        .put("recommendation", self.recommendation)
        .put("is_admission", false)
        .done()
    }

    /// Both canonical references are well formed, arm names are unique, and no
    /// count exceeds its denominator: each of `verified_successes`, `accepted`,
    /// `wrong_accepted`, `abstained`, `timed_out` and `cancel_requested` is at
    /// most `tasks_total`; `wrong_accepted` is at most `accepted`;
    /// `cancel_acknowledged` is at most `cancel_requested`.
    fn check(&self) -> Result<()> {
        require_ref(K, "$.axon_evidence_ref", &self.axon_evidence_ref)?;
        require_experiment_ref(K, "$.axon_experiment_ref", &self.axon_experiment_ref)?;
        for (n, a) in self.arms.iter().enumerate() {
            if self.arms[..n].iter().any(|earlier| earlier.arm == a.arm) {
                return Err(ForgeError::semantic(
                    K,
                    format!("$.arms[{n}].arm"),
                    format!("duplicate arm name {:?}", a.arm),
                ));
            }
            let bounded = [
                (
                    "verified_successes",
                    a.verified_successes,
                    "tasks_total",
                    a.tasks_total,
                ),
                ("accepted", a.accepted, "tasks_total", a.tasks_total),
                (
                    "wrong_accepted",
                    a.wrong_accepted,
                    "tasks_total",
                    a.tasks_total,
                ),
                ("abstained", a.abstained, "tasks_total", a.tasks_total),
                ("timed_out", a.timed_out, "tasks_total", a.tasks_total),
                (
                    "cancel_requested",
                    a.cancel_requested,
                    "tasks_total",
                    a.tasks_total,
                ),
                ("wrong_accepted", a.wrong_accepted, "accepted", a.accepted),
                (
                    "cancel_acknowledged",
                    a.cancel_acknowledged,
                    "cancel_requested",
                    a.cancel_requested,
                ),
            ];
            for (name, count, of, denominator) in bounded {
                if count > denominator {
                    return Err(ForgeError::semantic(
                        K,
                        format!("$.arms[{n}].{name}"),
                        format!("{name} {count} exceeds {of} {denominator}"),
                    ));
                }
            }
            if a.accepted.saturating_add(a.abstained) != a.tasks_total {
                return Err(ForgeError::semantic(
                    K,
                    format!("$.arms[{n}].abstained"),
                    format!(
                        "accepted ({}) + abstained ({}) must equal tasks_total ({})",
                        a.accepted, a.abstained, a.tasks_total
                    ),
                ));
            }
        }
        Ok(())
    }
}
