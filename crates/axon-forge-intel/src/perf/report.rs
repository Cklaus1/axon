//! The performance report (FI-6): measurement rows in, a
//! [`PerformanceReportPayload`] out, and the Pareto view computed from one.
//!
//! # What a report is built from
//!
//! A [`MeasurementSet`]: the rows, the assigned tasks, which arm is the
//! incumbent and which the candidate, the three references the payload names,
//! the baselines and the lifecycle costs. Rows do not carry lifecycle costs,
//! so the caller states each one, as a quantity or as unknown with a reason.
//!
//! # Counts (I022)
//!
//! Every arm is counted against the assigned tasks. A (task, arm) pair with no
//! row, with two rows, or a row for a task that was not assigned, is refused:
//! a run that timed out or died is still a row, so a missing row is a lost
//! trial and not a zero.
//!
//! * `verified_successes`: rows whose verification status is `PASS`;
//! * `accepted`: rows whose claim is accepted; `wrong_accepted`: those of
//!   them that are not `PASS`; `abstained`: rows whose claim is not accepted,
//!   so `accepted + abstained == tasks_total`;
//! * `timed_out`, `cancel_requested`, `cancel_acknowledged`: rows with the
//!   flag.
//!
//! # Metrics (I021)
//!
//! All arithmetic is on integers: a quantity is a [`Decimal`], an exact count
//! of 10^-18, read from and written to a decimal string. A total is known only
//! when every run reports it in one unit; otherwise it is `null` with the
//! reason. A wall-time percentile is the nearest-rank value and is known only
//! when at least one run lies at or beyond it (`runs * (100 - p) >= 100`):
//! p50 needs 2 runs, p95 needs 20.
//!
//! Beyond the six required metrics an arm carries descriptive ones, which
//! no comparison reads: [`WALL_MS_TOTAL`] and [`PROPOSALS_USED_TOTAL`]; the
//! throughput [`TASKS_PER_MIN`] and [`VERIFIED_PER_MIN`], per minute of
//! `wall_ms_total`, unknown when the run makes no latency claim
//! ([`LATENCY_NOT_CLAIMED`]: overlapping runs share the minutes); and, from
//! the rows' `model_usage`, [`MODEL_CALLS_TOTAL`], [`TRUNCATED_CALLS_TOTAL`]
//! and [`SALVAGE_CALLS_TOTAL`], known only when every row of the arm has the
//! block, with the rates per call [`TRUNCATION_RATE`] and [`SALVAGE_RATE`].
//! A throughput or a rate is a quotient rounded down to 10^-18: it describes
//! and is never compared.
//!
//! # Advice
//!
//! The recommendation is advice to the proposer and never an admission.
//!
//! The cost is *not claimed* when [`COST_METRIC`] of any arm, or a lifecycle
//! cost the break-even reads (`discovery`, `maintenance`), is unknown. An
//! unknown cost is then no reason to hold: the report says it makes no cost
//! claim ([`COST_NOT_CLAIMED`]), `break_even_requests` is `null` with its
//! [`BREAK_EVEN`] line, and every comparison below reads verified successes
//! and latency only.
//!
//! The latency is *not claimed* when a row or the run record carries
//! [`LATENCY_NOT_CLAIMED`] (`bench run --jobs N` with N above 1: the runs
//! overlapped, so a wall time measures the neighbours too). An unknown wall
//! time is then no reason to hold, and every comparison below reads verified
//! successes and the cost, or verified successes alone when the cost is not
//! claimed either. A run record that says it is [`INCOMPLETE`] is refused.
//!
//! 1. `HOLD` when any row has a limitation that marks stub data
//!    ([`is_mock_limitation`]), or any other required metric of any arm or
//!    any other lifecycle cost is unknown, or a named baseline has no arm
//!    ([`BASELINE_NOT_MEASURED`]): the candidate was not compared with it;
//! 2. else `STOP` when the candidate has fewer verified successes than the
//!    incumbent, or the incumbent dominates it on (verified successes, cost,
//!    latency), or, when one of them is not claimed, on (verified successes,
//!    the claimed one);
//! 3. else `SUBMIT` when the candidate shows a measured benefit over every
//!    baseline ([`BASELINE_NOT_BEATEN`]) and either the cost is claimed and
//!    there is a break-even, which needs matched correctness and a measured
//!    positive saving, or the cost is not claimed, correctness is matched and
//!    the candidate has strictly more verified successes than the incumbent;
//! 4. else `HOLD`.
//!
//! Without a cost, a gain in latency alone over the incumbent never submits:
//! a strategy can buy latency with device work the report cannot see (more
//! parallel branches, a larger model, a warmer cache), so a faster candidate
//! may be a dearer one. More verified successes at matched correctness is
//! the one gain the report can claim without the cost.
//!
//! Correctness is matched when the candidate verifies every task the
//! incumbent verifies and has no more wrong acceptances. Against a baseline
//! the same holds, and the benefit is a placed Pareto point better than the
//! baseline's on at least one of the three axes, or, when one of cost and
//! latency is not claimed, more verified successes or a lower value of the
//! claimed one than the baseline's, or more verified successes when neither
//! is claimed (package `profiles/intelligence/SPEC.md` section 7: promoted
//! "only if it shows a measured benefit over the native and text-tool
//! baselines at matched correctness").

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde_json::Value;

use super::{is_mock_limitation, Measurement, ModelUsage};
use crate::contracts::walk::{ArrayRule, Obj, Out};
use crate::contracts::{
    is_decimal_string, BreakEven, Contract, LifecycleCosts, Metric, PerformanceArm,
    PerformanceReportPayload, Recommendation, VerificationStatus, DIRECT_NATIVE,
    REQUIRED_ARM_METRICS,
};
use crate::error::{ForgeError, Result};

/// The arm metric the cost axis and the saving are read from.
pub const COST_METRIC: &str = "device_ms_total";
/// The arm metric the latency axis is read from.
pub const LATENCY_METRIC: &str = "wall_ms_p50";
/// Total wall time of an arm, a metric beyond the six required ones.
pub const WALL_MS_TOTAL: &str = "wall_ms_total";
/// Total proposals an arm used, a metric beyond the six required ones.
pub const PROPOSALS_USED_TOTAL: &str = "proposals_used_total";
/// Tasks an arm ran per minute of its `wall_ms_total`, a descriptive metric.
pub const TASKS_PER_MIN: &str = "tasks_per_min";
/// Verified successes of an arm per minute of its `wall_ms_total`, a
/// descriptive metric.
pub const VERIFIED_PER_MIN: &str = "verified_per_min";
/// Model calls of an arm's rows, salvage follow-ups included, a descriptive
/// metric.
pub const MODEL_CALLS_TOTAL: &str = "model_calls_total";
/// Model calls of an arm's rows whose reply was cut at the reply cap, a
/// descriptive metric.
pub const TRUNCATED_CALLS_TOTAL: &str = "truncated_calls_total";
/// Salvage follow-ups of an arm's rows, a descriptive metric.
pub const SALVAGE_CALLS_TOTAL: &str = "salvage_calls_total";
/// [`TRUNCATED_CALLS_TOTAL`] per model call, a descriptive metric.
pub const TRUNCATION_RATE: &str = "truncation_rate";
/// [`SALVAGE_CALLS_TOTAL`] per model call, a descriptive metric.
pub const SALVAGE_RATE: &str = "salvage_rate";
/// The limitation that carries the reason for a `null` break-even starts with
/// this.
pub const BREAK_EVEN: &str = "break_even:";
/// The limitation for a named baseline that has no arm in the rows starts
/// with this.
pub const BASELINE_NOT_MEASURED: &str = "baseline_not_measured:";
/// The limitation for a measured baseline the candidate shows no benefit
/// over, at matched correctness, starts with this.
pub const BASELINE_NOT_BEATEN: &str = "baseline_not_beaten:";
/// The limitation for a report that makes no cost claim, because the cost
/// of an arm or a lifecycle cost the break-even reads is unknown, starts
/// with this.
pub const COST_NOT_CLAIMED: &str = "cost_not_claimed:";
/// The limitation for a report that makes no latency claim, because the
/// runs overlapped (`bench run --jobs N` with N above 1), starts with this.
/// The run record carries it as `latency_not_claimed: concurrent jobs N`.
pub const LATENCY_NOT_CLAIMED: &str = "latency_not_claimed:";
/// The limitation of a run record that lacks a row for some (task, arm)
/// pair starts with this: `incomplete: N of M rows missing`. A report is
/// never built from such a record.
pub const INCOMPLETE: &str = "incomplete:";

const FRACTION_DIGITS: usize = 18;
const ONE: i128 = 1_000_000_000_000_000_000;

/// An exact decimal quantity: an integer count of 10^-18.
///
/// It reads the PKG metric pattern `^-?(0|[1-9][0-9]*)(\.[0-9]+)?$` with at
/// most 20 integer digits and 18 significant fraction digits; anything larger
/// or finer is out of range and is reported as unknown, never rounded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Decimal(i128);

impl Decimal {
    /// Zero.
    pub const ZERO: Decimal = Decimal(0);

    /// `None` when `s` is not a decimal string or is out of range.
    pub fn parse(s: &str) -> Option<Decimal> {
        if !is_decimal_string(s) {
            return None;
        }
        let (negative, body) = match s.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, s),
        };
        let (whole, fraction) = body.split_once('.').unwrap_or((body, ""));
        let fraction = fraction.trim_end_matches('0');
        if whole.len() > 20 || fraction.len() > FRACTION_DIGITS {
            return None;
        }
        let mut magnitude = whole.parse::<i128>().ok()?.checked_mul(ONE)?;
        if !fraction.is_empty() {
            let mut units = fraction.parse::<i128>().ok()?;
            for _ in fraction.len()..FRACTION_DIGITS {
                units *= 10;
            }
            magnitude += units;
        }
        Some(Decimal(if negative { -magnitude } else { magnitude }))
    }

    /// The sum, `None` on overflow.
    pub fn checked_add(self, other: Decimal) -> Option<Decimal> {
        self.0.checked_add(other.0).map(Decimal)
    }

    /// The difference, `None` on overflow.
    pub fn checked_sub(self, other: Decimal) -> Option<Decimal> {
        self.0.checked_sub(other.0).map(Decimal)
    }
}

impl From<u64> for Decimal {
    fn from(n: u64) -> Decimal {
        // u64::MAX * 10^18 is below i128::MAX.
        Decimal(i128::from(n) * ONE)
    }
}

/// The shortest decimal string of the value: no trailing fraction zeros, no
/// `-0`.
impl fmt::Display for Decimal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let magnitude = self.0.unsigned_abs();
        let one = ONE.unsigned_abs();
        if self.0 < 0 {
            f.write_str("-")?;
        }
        write!(f, "{}", magnitude / one)?;
        let fraction = magnitude % one;
        if fraction != 0 {
            let digits = format!("{fraction:018}");
            write!(f, ".{}", digits.trim_end_matches('0'))?;
        }
        Ok(())
    }
}

/// The rows of one comparison, and what they are rows of.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeasurementSet {
    /// One row per (task, arm), in any order.
    pub rows: Vec<Measurement>,
    /// The assigned tasks: the denominator of every arm. At least one, no
    /// repeats.
    pub tasks: Vec<String>,
    /// The arm that is the incumbent.
    pub incumbent_arm: String,
    /// The arm that is the candidate; not the incumbent arm.
    pub candidate_arm: String,
    /// The incumbent's immutable reference, carried into the payload.
    pub incumbent_ref: String,
    /// The candidate's immutable reference, carried into the payload.
    pub candidate_ref: String,
    /// The workload's reference, carried into the payload.
    pub workload_ref: String,
    /// The baselines of the experiment; contains `direct_native` (I009). A
    /// baseline with no arm of that name in the rows is reported as not
    /// measured.
    pub baselines: Vec<String>,
    /// The five lifecycle cost categories (I020). The break-even reads
    /// `discovery` and `maintenance`, in the unit of [`COST_METRIC`].
    pub lifecycle_costs: LifecycleCosts,
    /// What the run record says of all its rows (its `limitations`), carried
    /// into `measurement_limitations` with the rows' own. A
    /// [`LATENCY_NOT_CLAIMED`] entry takes the latency axis out of every
    /// comparison; an [`INCOMPLETE`] entry is refused.
    pub limitations: Vec<String>,
}

impl MeasurementSet {
    /// Reads a set from two strict-parsed documents, the JSON input of
    /// `forge-intel perf report`.
    ///
    /// `run` holds what was measured: `tasks` and `rows`, and the record's
    /// `limitations` when it has them. The record
    /// [`crate::bench::BenchRun::to_value`] writes is such a document; its
    /// `arms` and `generator` say how the rows were made and are not read,
    /// and a record with `missing` pairs (an incomplete run) is refused.
    /// `comparison` is a closed object that says what the rows are rows of:
    /// `incumbent_arm`, `candidate_arm`, `incumbent_ref`, `candidate_ref`,
    /// `workload_ref`, `baselines` and `lifecycle_costs` (the five
    /// categories, each a metric). `candidate_arm` picks the candidate among
    /// the run's arms: a record with the salvage arm gives one report with
    /// `fixed_strategy` as the candidate and another with `salvage`.
    ///
    /// Only the shape is read here; [`report`] applies the rules.
    pub fn from_values(run: &Value, comparison: &Value) -> Result<MeasurementSet> {
        const RUN: &str = "measurement-run";
        const COMPARISON: &str = "measurement-comparison";
        let mut r = Obj::new(RUN, "$", run)?;
        if let Some(missing) = r.opt("missing") {
            let count = missing.as_array().map_or(0, Vec::len);
            return Err(r.refuse(
                "missing",
                format!(
                    "the run is incomplete: {count} (task, arm) pair(s) have no row; \
                     finish it with `bench run --resume`"
                ),
            ));
        }
        let tasks = r.strings("tasks", ArrayRule::ANY)?;
        let rows = r
            .array("rows", 0)?
            .into_iter()
            .map(|(_, row)| Measurement::from_value(row))
            .collect::<Result<Vec<_>>>()?;
        let limitations = r
            .strings_opt("limitations", ArrayRule::ANY)?
            .unwrap_or_default();
        r.opt("arms");
        r.opt("generator");
        r.opt("direct_generator");
        r.finish()?;
        let mut c = Obj::new(COMPARISON, "$", comparison)?;
        let set = MeasurementSet {
            rows,
            tasks,
            incumbent_arm: c.string("incumbent_arm", 0)?,
            candidate_arm: c.string("candidate_arm", 0)?,
            incumbent_ref: c.string("incumbent_ref", 0)?,
            candidate_ref: c.string("candidate_ref", 0)?,
            workload_ref: c.string("workload_ref", 0)?,
            baselines: c.strings("baselines", ArrayRule::ANY)?,
            lifecycle_costs: LifecycleCosts::read(COMPARISON, c.object("lifecycle_costs")?)?,
            limitations,
        };
        c.finish()?;
        Ok(set)
    }
}

/// The task names that occur in `rows`, ascending, each once: the assigned
/// tasks for a caller that holds no separate list. A task that no arm has a
/// row for cannot be seen this way.
pub fn tasks_in(rows: &[Measurement]) -> Vec<String> {
    let names: BTreeSet<&str> = rows.iter().map(|r| r.task.as_str()).collect();
    names.into_iter().map(str::to_string).collect()
}

fn refuse(field: impl Into<String>, reason: impl Into<String>) -> ForgeError {
    ForgeError::refused("perf.report", field, reason)
}

/// Refuses a known quantity below zero: nothing a row or a lifecycle cost
/// measures (time, tokens, bytes, cost) can be negative, and a negative entry
/// would otherwise be summed into a total or lower a cost. Zero written with
/// a sign is zero.
fn non_negative(field: impl Into<String>, metric: &Metric) -> Result<()> {
    match metric {
        Metric::Known { value, .. } if Decimal::parse(value).is_some_and(|d| d < Decimal::ZERO) => {
            Err(refuse(
                field,
                format!("{value} is negative; a measured quantity is at least zero"),
            ))
        }
        _ => Ok(()),
    }
}

/// Why there is no break-even.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NoBreakEven {
    /// A quantity the arithmetic needs is unknown.
    Unknown {
        /// `discovery`, `maintenance`, `incumbent cost` or `candidate cost`.
        quantity: &'static str,
        /// The reason the metric gives.
        reason: String,
    },
    /// The four quantities are not in one unit.
    UnitMismatch {
        /// The units of discovery, maintenance, incumbent cost and candidate
        /// cost (or all lifecycle costs and arm costs), in order.
        units: Vec<String>,
    },
    /// A lifecycle cost is negative.
    NegativeCost(&'static str),
    /// A quantity is outside what [`Decimal`] holds, or the result does not
    /// fit 64 bits.
    OutOfRange,
    /// No request was measured, so there is no per-request saving.
    NoRequests,
    /// The candidate costs exactly what the incumbent costs.
    ZeroSaving,
    /// The candidate costs more than the incumbent.
    NegativeSaving,
    /// The candidate misses a task the incumbent verifies, or accepts more
    /// wrong results. A saving bought with correctness is not a saving.
    CorrectnessNotMatched,
}

impl fmt::Display for NoBreakEven {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NoBreakEven::Unknown { quantity, reason } => {
                write!(f, "{quantity} is unknown: {reason}")
            }
            NoBreakEven::UnitMismatch { units } => write!(
                f,
                "the quantities are in different units: {}",
                units.join(", ")
            ),
            NoBreakEven::NegativeCost(quantity) => write!(f, "{quantity} is negative"),
            NoBreakEven::OutOfRange => {
                f.write_str("a quantity is outside the supported decimal range")
            }
            NoBreakEven::NoRequests => f.write_str("no request was measured"),
            NoBreakEven::ZeroSaving => f.write_str("the measured saving is zero"),
            NoBreakEven::NegativeSaving => f.write_str("the measured saving is negative"),
            NoBreakEven::CorrectnessNotMatched => f.write_str("correctness is not matched"),
        }
    }
}

/// The break-even request count: the least `N >= 1` with `N * s >= D + M`,
/// where `D` is `discovery`, `M` is `maintenance` and `s`, the per-request
/// saving, is `(incumbent_cost - candidate_cost) / requests`. That is
/// `ceil((D + M) / s)`, and 1 when `D + M` is zero.
///
/// Exact: the four quantities are scaled integers and the division is one
/// integer ceiling, `ceil((D + M) * requests / (incumbent_cost -
/// candidate_cost))`. Whether correctness is matched is the caller's
/// knowledge; [`report`] asks only when it is.
pub fn break_even(
    discovery: &Metric,
    maintenance: &Metric,
    incumbent_cost: &Metric,
    candidate_cost: &Metric,
    requests: u64,
) -> std::result::Result<u64, NoBreakEven> {
    let named = [
        ("discovery", discovery),
        ("maintenance", maintenance),
        ("incumbent cost", incumbent_cost),
        ("candidate cost", candidate_cost),
    ];
    let mut values = [Decimal::ZERO; 4];
    let mut units = [""; 4];
    for (slot, (quantity, metric)) in named.into_iter().enumerate() {
        match metric {
            Metric::Unknown { unknown_reason } => {
                return Err(NoBreakEven::Unknown {
                    quantity,
                    reason: unknown_reason.clone(),
                })
            }
            Metric::Known { value, unit, .. } => {
                values[slot] = Decimal::parse(value).ok_or(NoBreakEven::OutOfRange)?;
                units[slot] = unit.as_str();
            }
        }
    }
    if units.iter().any(|unit| *unit != units[0]) {
        return Err(NoBreakEven::UnitMismatch {
            units: units.iter().map(|u| (*u).to_string()).collect(),
        });
    }
    let [discovery, maintenance, incumbent, candidate] = values;
    for (quantity, value) in [("discovery", discovery), ("maintenance", maintenance)] {
        if value < Decimal::ZERO {
            return Err(NoBreakEven::NegativeCost(quantity));
        }
    }
    if requests == 0 {
        return Err(NoBreakEven::NoRequests);
    }
    let saving = incumbent
        .checked_sub(candidate)
        .ok_or(NoBreakEven::OutOfRange)?;
    if saving == Decimal::ZERO {
        return Err(NoBreakEven::ZeroSaving);
    }
    if saving < Decimal::ZERO {
        return Err(NoBreakEven::NegativeSaving);
    }
    let cost = discovery
        .checked_add(maintenance)
        .ok_or(NoBreakEven::OutOfRange)?;
    // Both are counts of 10^-18, so the scale cancels in the quotient.
    let numerator = cost
        .0
        .unsigned_abs()
        .checked_mul(u128::from(requests))
        .ok_or(NoBreakEven::OutOfRange)?;
    let count = numerator.div_ceil(saving.0.unsigned_abs());
    u64::try_from(count.max(1)).map_err(|_| NoBreakEven::OutOfRange)
}

/// Full lifecycle break-even: `ceil((D + M) / s)` where
/// `D = discovery + compilation + evaluation` and `M = maintenance`, all in the
/// unit of `incumbent_cost` and `candidate_cost` (CP6 / PERFORMANCE-SPEC §6).
pub fn break_even_lifecycle(
    costs: &LifecycleCosts,
    incumbent_cost: &Metric,
    candidate_cost: &Metric,
    requests: u64,
) -> std::result::Result<u64, NoBreakEven> {
    let named = [
        ("discovery", &costs.discovery),
        ("compilation", &costs.compilation),
        ("evaluation", &costs.evaluation),
        ("maintenance", &costs.maintenance),
        ("incumbent cost", incumbent_cost),
        ("candidate cost", candidate_cost),
    ];
    let mut values = [Decimal::ZERO; 6];
    let mut units = [""; 6];
    for (slot, (quantity, metric)) in named.into_iter().enumerate() {
        match metric {
            Metric::Unknown { unknown_reason } => {
                return Err(NoBreakEven::Unknown {
                    quantity,
                    reason: unknown_reason.clone(),
                })
            }
            Metric::Known { value, unit, .. } => {
                values[slot] = Decimal::parse(value).ok_or(NoBreakEven::OutOfRange)?;
                units[slot] = unit.as_str();
            }
        }
    }
    if units.iter().any(|unit| *unit != units[0]) {
        return Err(NoBreakEven::UnitMismatch {
            units: units.iter().map(|u| (*u).to_string()).collect(),
        });
    }
    let [discovery, compilation, evaluation, maintenance, incumbent, candidate] = values;
    for (quantity, value) in [
        ("discovery", discovery),
        ("compilation", compilation),
        ("evaluation", evaluation),
        ("maintenance", maintenance),
    ] {
        if value < Decimal::ZERO {
            return Err(NoBreakEven::NegativeCost(quantity));
        }
    }
    if requests == 0 {
        return Err(NoBreakEven::NoRequests);
    }
    let saving = incumbent
        .checked_sub(candidate)
        .ok_or(NoBreakEven::OutOfRange)?;
    if saving == Decimal::ZERO {
        return Err(NoBreakEven::ZeroSaving);
    }
    if saving < Decimal::ZERO {
        return Err(NoBreakEven::NegativeSaving);
    }
    let total_cost = discovery
        .checked_add(compilation)
        .and_then(|s| s.checked_add(evaluation))
        .and_then(|s| s.checked_add(maintenance))
        .ok_or(NoBreakEven::OutOfRange)?;
    let numerator = total_cost
        .0
        .unsigned_abs()
        .checked_mul(u128::from(requests))
        .ok_or(NoBreakEven::OutOfRange)?;
    let count = numerator.div_ceil(saving.0.unsigned_abs());
    u64::try_from(count.max(1)).map_err(|_| NoBreakEven::OutOfRange)
}

fn known(value: Decimal, unit: &str, runs: u64) -> Metric {
    Metric::Known {
        value: value.to_string(),
        unit: unit.to_string(),
        sample_count: Some(runs),
    }
}

#[derive(Clone, Copy)]
enum Fold {
    Sum,
    Max,
}

/// One quantity over the runs of an arm: known only when every run reports it
/// in one unit.
fn fold(per_run: &[&Metric], how: Fold) -> Metric {
    let runs = per_run.len() as u64;
    let unknown: Vec<&str> = per_run
        .iter()
        .filter_map(|metric| match metric {
            Metric::Unknown { unknown_reason } => Some(unknown_reason.as_str()),
            Metric::Known { .. } => None,
        })
        .collect();
    if let Some(first) = unknown.first() {
        return Metric::unknown(format!(
            "{} of {runs} runs did not report it: {first}",
            unknown.len()
        ));
    }
    let mut total: Option<(Decimal, &str)> = None;
    for metric in per_run {
        let Metric::Known { value, unit, .. } = metric else {
            continue;
        };
        let Some(value) = Decimal::parse(value) else {
            return Metric::unknown(format!("{value} is outside the supported decimal range"));
        };
        total = Some(match total {
            None => (value, unit.as_str()),
            Some((_, seen)) if seen != unit => {
                return Metric::unknown(format!(
                    "the runs report it in different units: {seen}, {unit}"
                ))
            }
            Some((so_far, seen)) => match how {
                Fold::Max => (so_far.max(value), seen),
                Fold::Sum => match so_far.checked_add(value) {
                    Some(sum) => (sum, seen),
                    None => {
                        return Metric::unknown("the total is outside the supported decimal range")
                    }
                },
            },
        });
    }
    match total {
        Some((value, unit)) => known(value, unit, runs),
        None => Metric::unknown("no run was measured"),
    }
}

/// The nearest-rank percentile of ascending wall times: the smallest value
/// with at least `p` percent of the runs at or below it.
fn percentile(ascending: &[u64], p: u64) -> Metric {
    let runs = ascending.len() as u64;
    let needed = 100u64.div_ceil(100 - p);
    if runs < needed {
        return Metric::unknown(format!(
            "too few samples: {runs} runs, p{p} needs at least {needed}"
        ));
    }
    let rank = (p * runs).div_ceil(100) as usize;
    known(Decimal::from(ascending[rank - 1]), "ms", runs)
}

fn passed(run: &Measurement) -> bool {
    run.verification_status == VerificationStatus::Pass
}

/// `numerator * scale / denominator` rounded down to 10^-18, as a metric in
/// `unit` over `runs`; unknown for a zero denominator (`zero` says why) or a
/// value out of range.
fn ratio(
    numerator: u64,
    scale: u64,
    denominator: u64,
    unit: &str,
    runs: u64,
    zero: &str,
) -> Metric {
    if denominator == 0 {
        return Metric::unknown(zero);
    }
    let value = i128::from(numerator)
        .checked_mul(i128::from(scale))
        .and_then(|n| n.checked_mul(ONE))
        .map(|n| Decimal(n / i128::from(denominator)))
        .filter(|d| Decimal::parse(&d.to_string()).is_some());
    match value {
        Some(value) => known(value, unit, runs),
        None => Metric::unknown("the value is outside the supported decimal range"),
    }
}

/// A count summed over the `model_usage` of every run, or why it is unknown.
fn usage_total(
    runs: &[&Measurement],
    pick: fn(&ModelUsage) -> u64,
) -> std::result::Result<u64, String> {
    let without = runs.iter().filter(|r| r.model_usage.is_none()).count();
    if without > 0 {
        return Err(format!(
            "{without} of {} runs carry no model_usage block",
            runs.len()
        ));
    }
    runs.iter()
        .filter_map(|r| r.model_usage.as_ref())
        .try_fold(0u64, |sum, u| sum.checked_add(pick(u)))
        .ok_or_else(|| "the total is outside the supported range".to_string())
}

/// One arm from its runs, which are one per assigned task. `latency_line` is
/// the run's [`LATENCY_NOT_CLAIMED`] limitation, if it has one.
fn arm(name: &str, runs: &[&Measurement], latency_line: Option<&str>) -> PerformanceArm {
    let count = |holds: fn(&Measurement) -> bool| runs.iter().filter(|r| holds(r)).count() as u64;
    let tasks_total = runs.len() as u64;
    let verified_successes = count(passed);

    let mut walls: Vec<u64> = runs.iter().map(|r| r.wall_ms).collect();
    walls.sort_unstable();
    let wall_sum = walls.iter().try_fold(0u64, |sum, w| sum.checked_add(*w));
    let wall_total = match wall_sum {
        Some(sum) => known(Decimal::from(sum), "ms", tasks_total),
        None => Metric::unknown("the total is outside the supported range"),
    };
    let per_min = |n: u64, unit: &str| match (latency_line, wall_sum) {
        (Some(line), _) => Metric::unknown(format!("not claimed: {line}")),
        (None, None) => Metric::unknown("the wall time total is outside the supported range"),
        (None, Some(ms)) => ratio(
            n,
            60_000,
            ms,
            unit,
            tasks_total,
            "no wall time was measured",
        ),
    };
    let calls = usage_total(runs, |u| u.calls);
    let usage_metric = |total: &std::result::Result<u64, String>| match total {
        Ok(n) => known(Decimal::from(*n), "calls", tasks_total),
        Err(why) => Metric::unknown(why.clone()),
    };
    let per_call = |part: &std::result::Result<u64, String>, unit: &str| match (part, &calls) {
        (Ok(n), Ok(calls)) => ratio(*n, 1, *calls, unit, tasks_total, "no model call was made"),
        (Err(why), _) | (_, Err(why)) => Metric::unknown(why.clone()),
    };
    let truncated = usage_total(runs, |u| u.truncated_calls);
    let salvage = usage_total(runs, |u| u.salvage_calls);
    let proposals: Vec<u64> = runs.iter().filter_map(|r| r.proposals_used).collect();
    let proposals_total = match proposals
        .iter()
        .try_fold(0u64, |sum, p| sum.checked_add(*p))
    {
        Some(sum) if proposals.len() == runs.len() => {
            known(Decimal::from(sum), "proposals", tasks_total)
        }
        Some(_) => Metric::unknown(format!(
            "{} of {tasks_total} runs reported no proposal count",
            runs.len() - proposals.len()
        )),
        None => Metric::unknown("the total is outside the supported range"),
    };
    let over = |pick: fn(&Measurement) -> &Metric, how: Fold| {
        let per_run: Vec<&Metric> = runs.iter().map(|r| pick(r)).collect();
        fold(&per_run, how)
    };

    let mut metrics = BTreeMap::new();
    let mut put = |key: &str, metric: Metric| {
        metrics.insert(key.to_string(), metric);
    };
    put("wall_ms_p50", percentile(&walls, 50));
    put("wall_ms_p95", percentile(&walls, 95));
    put("device_ms_total", over(|r| &r.device_ms, Fold::Sum));
    put(
        "peak_memory_bytes",
        over(|r| &r.peak_memory_bytes, Fold::Max),
    );
    put("tokens_generated", over(|r| &r.tokens_generated, Fold::Sum));
    put("tokens_forced", over(|r| &r.tokens_forced, Fold::Sum));
    put(WALL_MS_TOTAL, wall_total);
    put(PROPOSALS_USED_TOTAL, proposals_total);
    put(TASKS_PER_MIN, per_min(tasks_total, "tasks/min"));
    put(
        VERIFIED_PER_MIN,
        per_min(verified_successes, "verified/min"),
    );
    put(MODEL_CALLS_TOTAL, usage_metric(&calls));
    put(TRUNCATED_CALLS_TOTAL, usage_metric(&truncated));
    put(SALVAGE_CALLS_TOTAL, usage_metric(&salvage));
    put(TRUNCATION_RATE, per_call(&truncated, "truncated/call"));
    put(SALVAGE_RATE, per_call(&salvage, "salvage/call"));

    PerformanceArm {
        arm: name.to_string(),
        tasks_total,
        verified_successes,
        accepted: count(|r| r.claim.accepted),
        wrong_accepted: count(|r| r.claim.accepted && !passed(r)),
        abstained: count(|r| !r.claim.accepted),
        timed_out: count(|r| r.timed_out),
        cancel_requested: count(|r| r.cancel_requested),
        cancel_acknowledged: count(|r| r.cancel_acknowledged),
        metrics,
    }
}

/// The runs of every arm in task order: the incumbent arm, the candidate arm,
/// then every other arm of the rows by name.
fn runs_by_arm(m: &MeasurementSet) -> Result<Vec<(&str, Vec<&Measurement>)>> {
    if m.tasks.is_empty() {
        return Err(refuse("tasks", "no task was assigned"));
    }
    let mut position = BTreeMap::new();
    for (i, task) in m.tasks.iter().enumerate() {
        if task.is_empty() {
            return Err(refuse(format!("tasks[{i}]"), "a task name is non-empty"));
        }
        if position.insert(task.as_str(), i).is_some() {
            return Err(refuse(
                format!("tasks[{i}]"),
                format!("task {task:?} is assigned twice"),
            ));
        }
    }
    if m.incumbent_arm.is_empty() {
        return Err(refuse("incumbent_arm", "an arm name is non-empty"));
    }
    if m.candidate_arm.is_empty() {
        return Err(refuse("candidate_arm", "an arm name is non-empty"));
    }
    if m.candidate_arm == m.incumbent_arm {
        return Err(refuse(
            "candidate_arm",
            format!("{:?} is the incumbent arm", m.candidate_arm),
        ));
    }

    let mut names = vec![m.incumbent_arm.as_str(), m.candidate_arm.as_str()];
    let others: BTreeSet<&str> = m
        .rows
        .iter()
        .map(|r| r.arm.as_str())
        .filter(|arm| !names.contains(arm))
        .collect();
    names.extend(others);

    let mut slots: BTreeMap<&str, Vec<Option<&Measurement>>> = names
        .iter()
        .map(|name| (*name, vec![None; m.tasks.len()]))
        .collect();
    for (i, row) in m.rows.iter().enumerate() {
        row.check()
            .map_err(|e| refuse(format!("rows[{i}]"), e.to_string()))?;
        for (name, metric) in [
            ("tokens_generated", &row.tokens_generated),
            ("tokens_forced", &row.tokens_forced),
            ("device_ms", &row.device_ms),
            ("peak_memory_bytes", &row.peak_memory_bytes),
        ] {
            non_negative(format!("rows[{i}].{name}"), metric)?;
        }
        let Some(at) = position.get(row.task.as_str()) else {
            return Err(refuse(
                format!("rows[{i}].task"),
                format!("{:?} is not an assigned task", row.task),
            ));
        };
        let slot = slots
            .get_mut(row.arm.as_str())
            .and_then(|arm| arm.get_mut(*at))
            .ok_or_else(|| refuse(format!("rows[{i}].arm"), "the arm is not listed"))?;
        if slot.is_some() {
            return Err(refuse(
                format!("rows[{i}]"),
                format!("a second row for task {:?} in arm {:?}", row.task, row.arm),
            ));
        }
        *slot = Some(row);
    }

    let mut out = Vec::with_capacity(names.len());
    for name in names {
        let mut runs = Vec::with_capacity(m.tasks.len());
        for (slot, task) in slots.remove(name).unwrap_or_default().iter().zip(&m.tasks) {
            match slot {
                Some(row) => runs.push(*row),
                None => {
                    return Err(refuse(
                        "rows",
                        format!("arm {name:?} has no row for task {task:?}"),
                    ))
                }
            }
        }
        out.push((name, runs));
    }
    Ok(out)
}

/// Builds the report of one comparison.
///
/// Refuses, with the field named: an empty or repeated task list; equal or
/// empty arm names; a row that breaks a row invariant, names an unassigned
/// task or repeats a (task, arm) pair; an arm without a row for an assigned
/// task; baselines without `direct_native` (I009); an `axon_experiment_ref`
/// that is not `<experiment_id>@<plan_ref>` or an `axon_evidence_ref` that is
/// not a canonical reference (I004, I008); an empty candidate, incumbent or
/// workload reference; a negative quantity in a row or in a lifecycle cost;
/// a run whose limitations say it is [`INCOMPLETE`].
///
/// `break_even_requests` is always present: a count, or `null` with a
/// [`BREAK_EVEN`] entry in `measurement_limitations` that says why. The row
/// limitations and the run's ([`MeasurementSet::limitations`]) are carried
/// into `measurement_limitations` once each, in ascending order, so a stub
/// generator appears there as the row wrote it (`mock_generator: <name>`),
/// and any limitation [`is_mock_limitation`] recognises holds the
/// recommendation. The result does not depend on the order of the rows.
pub fn report(
    measurements: &MeasurementSet,
    axon_experiment_ref: &str,
    axon_evidence_ref: &str,
) -> Result<PerformanceReportPayload> {
    let m = measurements;
    if let Some(line) = m.limitations.iter().find(|l| l.starts_with(INCOMPLETE)) {
        return Err(refuse(
            "limitations",
            format!("{line}: a report is built from a complete run only"),
        ));
    }
    let by_arm = runs_by_arm(m)?;
    if !m.baselines.iter().any(|b| b == DIRECT_NATIVE) {
        return Err(refuse(
            "baselines",
            format!("the baselines do not contain {DIRECT_NATIVE:?} (I009)"),
        ));
    }
    if m.baselines.contains(&m.candidate_arm) {
        return Err(refuse(
            "candidate_arm",
            format!(
                "{:?} is a named baseline; a candidate is not compared with itself",
                m.candidate_arm
            ),
        ));
    }
    for (name, cost) in [
        ("discovery", &m.lifecycle_costs.discovery),
        ("compilation", &m.lifecycle_costs.compilation),
        ("evaluation", &m.lifecycle_costs.evaluation),
        ("failed_research", &m.lifecycle_costs.failed_research),
        ("maintenance", &m.lifecycle_costs.maintenance),
    ] {
        non_negative(format!("lifecycle_costs.{name}"), cost)?;
    }
    // The run makes no latency claim when its runs overlapped: the first
    // such limitation, whatever the order of the rows.
    let latency_line = m
        .rows
        .iter()
        .flat_map(|r| r.limitations.iter())
        .chain(&m.limitations)
        .filter(|l| l.starts_with(LATENCY_NOT_CLAIMED))
        .min();
    let arms: Vec<PerformanceArm> = by_arm
        .iter()
        .map(|(name, runs)| arm(name, runs, latency_line.map(String::as_str)))
        .collect();
    let (incumbent, candidate) = (&arms[0], &arms[1]);

    // Whether the candidate verifies every task arm `i` verifies and accepts
    // no more wrong results, for every arm `i`.
    let matched_by_arm: Vec<bool> = (0..arms.len())
        .map(|i| {
            candidate.wrong_accepted <= arms[i].wrong_accepted
                && by_arm[i]
                    .1
                    .iter()
                    .zip(&by_arm[1].1)
                    .all(|(theirs, ours)| !passed(theirs) || passed(ours))
        })
        .collect();
    let matched = matched_by_arm[0];
    let break_even = if matched {
        // `arm` writes the cost metric of every arm.
        break_even_lifecycle(
            &m.lifecycle_costs,
            &incumbent.metrics[COST_METRIC],
            &candidate.metrics[COST_METRIC],
            incumbent.tasks_total,
        )
    } else {
        Err(NoBreakEven::CorrectnessNotMatched)
    };

    let from_rows: BTreeSet<&str> = m
        .rows
        .iter()
        .flat_map(|r| r.limitations.iter())
        .chain(&m.limitations)
        .map(String::as_str)
        .collect();
    let mock = from_rows.iter().any(|l| is_mock_limitation(l));
    let latency_claimed = latency_line.is_none();
    let mut limitations: Vec<String> = from_rows.into_iter().map(str::to_string).collect();
    for baseline in &m.baselines {
        let entry = format!("{BASELINE_NOT_MEASURED} {baseline}");
        if !arms.iter().any(|a| a.arm == *baseline) && !limitations.contains(&entry) {
            limitations.push(entry);
        }
    }
    let cost_not_claimed = cost_not_claimed(&arms, &m.lifecycle_costs);
    let claims = Claims {
        cost: cost_not_claimed.is_none(),
        latency: latency_claimed,
    };
    limitations.extend(cost_not_claimed.map(|why| format!("{COST_NOT_CLAIMED} {why}")));
    let break_even_line = break_even
        .as_ref()
        .err()
        .map(|why| format!("{BREAK_EVEN} {why}"));

    let mut payload = PerformanceReportPayload {
        axon_evidence_ref: axon_evidence_ref.to_string(),
        axon_experiment_ref: axon_experiment_ref.to_string(),
        candidate_ref: m.candidate_ref.clone(),
        incumbent_ref: m.incumbent_ref.clone(),
        workload_ref: m.workload_ref.clone(),
        baselines: m.baselines.clone(),
        arms,
        lifecycle_costs: m.lifecycle_costs.clone(),
        break_even_requests: match break_even {
            Ok(requests) => BreakEven::Requests(requests),
            Err(_) => BreakEven::Null,
        },
        measurement_limitations: limitations,
        recommendation: Recommendation::Hold,
    };
    let not_beaten = not_beaten(&payload, &m.baselines, &matched_by_arm, claims);
    let beaten = not_beaten.is_empty();
    payload.measurement_limitations.extend(not_beaten);
    payload.measurement_limitations.extend(break_even_line);
    payload.recommendation = recommend(&payload, mock, beaten, matched, claims);
    // Both contract layers hold before the report leaves.
    PerformanceReportPayload::from_value(&payload.to_value())?;
    payload.check()?;
    Ok(payload)
}

/// Why the report makes no cost claim: the first unknown [`COST_METRIC`] of
/// an arm, in report order, else an unknown lifecycle cost needed for
/// break-even (`discovery`, `compilation`, `evaluation`, `maintenance`);
/// `None` when all of them are known.
fn cost_not_claimed(arms: &[PerformanceArm], costs: &LifecycleCosts) -> Option<String> {
    let unknown = |metric: Option<&Metric>| match metric {
        Some(Metric::Unknown { unknown_reason }) => Some(unknown_reason.clone()),
        Some(Metric::Known { .. }) | None => None,
    };
    arms.iter()
        .find_map(|arm| {
            unknown(arm.metrics.get(COST_METRIC))
                .map(|why| format!("{COST_METRIC} of {} is unknown: {why}", arm.arm))
        })
        .or_else(|| {
            [
                ("discovery", &costs.discovery),
                ("compilation", &costs.compilation),
                ("evaluation", &costs.evaluation),
                ("maintenance", &costs.maintenance),
            ]
            .into_iter()
            .find_map(|(name, metric)| {
                unknown(Some(metric)).map(|why| format!("{name} is unknown: {why}"))
            })
        })
}

/// The wall-time metrics: with the latency not claimed, an unknown one holds
/// nothing.
const WALL_TIME_METRICS: [&str; 2] = [LATENCY_METRIC, "wall_ms_p95"];

/// Which axes beside verified successes a report compares: the cost unless
/// [`COST_NOT_CLAIMED`], the latency unless [`LATENCY_NOT_CLAIMED`].
#[derive(Debug, Clone, Copy)]
struct Claims {
    cost: bool,
    latency: bool,
}

impl Claims {
    /// The axis compared beside verified successes when exactly one is
    /// claimed: its metric and its name.
    fn single(self) -> Option<(&'static str, &'static str)> {
        match (self.cost, self.latency) {
            (true, false) => Some((COST_METRIC, "cost")),
            (false, true) => Some((LATENCY_METRIC, "latency")),
            _ => None,
        }
    }
}

/// One [`BASELINE_NOT_BEATEN`] line for each measured baseline the candidate
/// (the report's second arm) shows no benefit over: correctness not matched
/// (`matched_by_arm` is indexed like the report's arms), either arm not
/// placed in the Pareto view, or no axis on which the candidate is better.
/// The axes are verified successes and the claimed ones of cost and latency.
fn not_beaten(
    report: &PerformanceReportPayload,
    baselines: &[String],
    matched_by_arm: &[bool],
    claims: Claims,
) -> Vec<String> {
    let view = ParetoView::of(report);
    let candidate = &report.arms[1].arm;
    let mut lines = Vec::new();
    for baseline in baselines {
        let Some(i) = report.arms.iter().position(|a| a.arm == *baseline) else {
            continue;
        };
        let (ours, theirs) = (&report.arms[1], &report.arms[i]);
        let why = if !matched_by_arm[i] {
            "correctness is not matched".to_string()
        } else if let Some((key, name)) = claims.single() {
            match (axis(ours, key), axis(theirs, key)) {
                (Ok((our_value, our_unit)), Ok((their_value, their_unit)))
                    if our_unit == their_unit =>
                {
                    if ours.verified_successes > theirs.verified_successes
                        || our_value < their_value
                    {
                        continue;
                    }
                    format!("the candidate is better on neither verified successes nor {name}")
                }
                (Ok((_, our_unit)), Ok((_, their_unit))) => {
                    format!("{key} is in {their_unit}, not {our_unit}")
                }
                (our_axis, their_axis) => {
                    let reasons: Vec<String> = [(candidate, our_axis), (baseline, their_axis)]
                        .into_iter()
                        .filter_map(|(arm, value)| {
                            value
                                .err()
                                .map(|reason| format!("{arm} is not compared: {reason}"))
                        })
                        .collect();
                    reasons.join("; ")
                }
            }
        } else if !claims.cost {
            // Neither cost nor latency: verified successes alone.
            if ours.verified_successes > theirs.verified_successes {
                continue;
            }
            "the candidate does not have more verified successes".to_string()
        } else {
            match (view.point(candidate), view.point(baseline)) {
                (Some(ours), Some(theirs)) => {
                    if ours.verified_successes > theirs.verified_successes
                        || ours.cost < theirs.cost
                        || ours.latency < theirs.latency
                    {
                        continue;
                    }
                    "the candidate is better on no axis".to_string()
                }
                _ => {
                    let reasons: Vec<String> = view
                        .unplaced
                        .iter()
                        .filter(|(arm, _)| arm == candidate || arm == baseline)
                        .map(|(arm, reason)| format!("{arm} is not placed: {reason}"))
                        .collect();
                    reasons.join("; ")
                }
            }
        };
        let line = format!("{BASELINE_NOT_BEATEN} {baseline}: {why}");
        if !lines.contains(&line) {
            lines.push(line);
        }
    }
    lines
}

/// Whether `a` dominates `b` on verified successes and the axis metric
/// `key`, of which less is better: no worse on both and better on one. An
/// axis that is not a known quantity in one unit for both dominates nothing.
fn dominates_on(a: &PerformanceArm, b: &PerformanceArm, key: &str) -> bool {
    match (axis(a, key), axis(b, key)) {
        (Ok((ours, our_unit)), Ok((theirs, their_unit))) if our_unit == their_unit => {
            a.verified_successes >= b.verified_successes
                && ours <= theirs
                && (a.verified_successes > b.verified_successes || ours < theirs)
        }
        _ => false,
    }
}

/// The advice for a report whose first arm is the incumbent and whose second
/// is the candidate; `beaten` is whether the candidate shows a benefit over
/// every measured baseline, `matched` whether its correctness is matched
/// against the incumbent, and `claims` which of cost and latency the report
/// claims. See the module documentation for the order of the rules.
fn recommend(
    report: &PerformanceReportPayload,
    mock: bool,
    beaten: bool,
    matched: bool,
    claims: Claims,
) -> Recommendation {
    let costs = &report.lifecycle_costs;
    // An axis that is not claimed is reported, and its unknown metrics hold
    // nothing.
    let unknown = report.arms.iter().any(|arm| {
        REQUIRED_ARM_METRICS
            .iter()
            .filter(|key| claims.cost || **key != COST_METRIC)
            .filter(|key| claims.latency || !WALL_TIME_METRICS.contains(*key))
            .any(|key| arm.metrics.get(*key).is_none_or(Metric::is_unknown))
    }) || [
        &costs.compilation,
        &costs.evaluation,
        &costs.failed_research,
    ]
    .into_iter()
    .chain(
        [&costs.discovery, &costs.maintenance]
            .into_iter()
            .filter(|_| claims.cost),
    )
    .any(Metric::is_unknown);
    let unmeasured = report
        .baselines
        .iter()
        .any(|b| !report.arms.iter().any(|a| a.arm == *b));
    if mock || unknown || unmeasured {
        return Recommendation::Hold;
    }
    let (incumbent, candidate) = (&report.arms[0], &report.arms[1]);
    if !(claims.cost && claims.latency) {
        let dominated = claims
            .single()
            .is_some_and(|(key, _)| dominates_on(incumbent, candidate, key));
        if candidate.verified_successes < incumbent.verified_successes || dominated {
            return Recommendation::Stop;
        }
        if claims.cost {
            // Without the latency the break-even, which reads the cost,
            // decides as it does with all three axes.
            return match report.break_even_requests {
                BreakEven::Requests(_) if beaten => Recommendation::Submit,
                BreakEven::Requests(_) | BreakEven::Null | BreakEven::Absent => {
                    Recommendation::Hold
                }
            };
        }
        // A latency gain alone may be bought with device work the report
        // cannot see: only more verified successes submits.
        return if matched && candidate.verified_successes > incumbent.verified_successes && beaten {
            Recommendation::Submit
        } else {
            Recommendation::Hold
        };
    }
    if candidate.verified_successes < incumbent.verified_successes
        || ParetoView::of(report).dominates(&incumbent.arm, &candidate.arm)
    {
        return Recommendation::Stop;
    }
    match report.break_even_requests {
        BreakEven::Requests(_) if beaten => Recommendation::Submit,
        BreakEven::Requests(_) | BreakEven::Null | BreakEven::Absent => Recommendation::Hold,
    }
}

/// An axis metric of an arm as a known quantity and its unit, or why it is
/// not one.
fn axis<'a>(arm: &'a PerformanceArm, key: &str) -> std::result::Result<(Decimal, &'a str), String> {
    match arm.metrics.get(key) {
        None => Err(format!("{key} is absent")),
        Some(Metric::Unknown { unknown_reason }) => {
            Err(format!("{key} is unknown: {unknown_reason}"))
        }
        Some(Metric::Known { value, unit, .. }) => Decimal::parse(value)
            .map(|v| (v, unit.as_str()))
            .ok_or_else(|| format!("{key} {value} is outside the supported decimal range")),
    }
}

/// One arm as a point: more verified successes is better; fewer wrong
/// acceptances, less cost, less p50 latency and less p95 tail latency are
/// better. The axes are never combined into one number.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParetoPoint {
    /// The arm name.
    pub arm: String,
    /// Verified successes against the view's `tasks_total`.
    pub verified_successes: u64,
    /// Wrongly accepted tasks (selective risk); fewer is better.
    pub wrong_accepted: u64,
    /// [`COST_METRIC`], in the view's `cost_unit`.
    pub cost: Decimal,
    /// [`LATENCY_METRIC`] (`wall_ms_p50`), in the view's `latency_unit`.
    pub latency: Decimal,
    /// Tail latency (`wall_ms_p95`), when known in `latency_unit`.
    pub latency_p95: Option<Decimal>,
}

impl ParetoPoint {
    /// Whether this point is no worse than `other` on every comparable axis
    /// (verified successes, wrong acceptances, cost, p50 latency, and p95
    /// latency when both arms report it) and better on at least one. Two equal
    /// points do not dominate each other.
    pub fn dominates(&self, other: &ParetoPoint) -> bool {
        let p95_no_worse = match (self.latency_p95, other.latency_p95) {
            (Some(a), Some(b)) => a <= b,
            _ => true,
        };
        let p95_better = match (self.latency_p95, other.latency_p95) {
            (Some(a), Some(b)) => a < b,
            _ => false,
        };
        let no_worse = self.verified_successes >= other.verified_successes
            && self.wrong_accepted <= other.wrong_accepted
            && self.cost <= other.cost
            && self.latency <= other.latency
            && p95_no_worse;
        let better = self.verified_successes > other.verified_successes
            || self.wrong_accepted < other.wrong_accepted
            || self.cost < other.cost
            || self.latency < other.latency
            || p95_better;
        no_worse && better
    }
}

/// The Pareto set of a report over (verified successes, cost, latency). A
/// crate-local view: it is computed from a report and is never part of the
/// payload, whose schema is closed.
///
/// An arm is placed only if it can be compared: both axis metrics known and
/// in range, in the units and against the denominator of the first arm that
/// can be placed. Every other arm is listed in `unplaced` with the reason,
/// and neither dominates nor is dominated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParetoView {
    /// The denominator the placed arms share; `None` when no arm is placed.
    pub tasks_total: Option<u64>,
    /// The unit of the cost axis; `None` when no arm is placed.
    pub cost_unit: Option<String>,
    /// The unit of the latency axis; `None` when no arm is placed.
    pub latency_unit: Option<String>,
    /// The placed arms, in report order.
    pub points: Vec<ParetoPoint>,
    /// The arms no placed arm dominates, in report order. Equal points are
    /// all in it.
    pub frontier: Vec<String>,
    /// The arms that could not be placed: arm name and reason, in report
    /// order.
    pub unplaced: Vec<(String, String)>,
}

impl ParetoView {
    /// The view of a report.
    pub fn of(report: &PerformanceReportPayload) -> ParetoView {
        let mut view = ParetoView {
            tasks_total: None,
            cost_unit: None,
            latency_unit: None,
            points: Vec::new(),
            frontier: Vec::new(),
            unplaced: Vec::new(),
        };
        for arm in &report.arms {
            let placed = axis(arm, COST_METRIC).and_then(|(cost, cost_unit)| {
                let (latency, latency_unit) = axis(arm, LATENCY_METRIC)?;
                let tasks_total = *view.tasks_total.get_or_insert(arm.tasks_total);
                if tasks_total != arm.tasks_total {
                    return Err(format!(
                        "tasks_total {} is not the {tasks_total} of the arms it is compared with",
                        arm.tasks_total
                    ));
                }
                for (key, unit, expected) in [
                    (COST_METRIC, cost_unit, &mut view.cost_unit),
                    (LATENCY_METRIC, latency_unit, &mut view.latency_unit),
                ] {
                    let expected = expected.get_or_insert_with(|| unit.to_string());
                    if expected != unit {
                        return Err(format!("{key} is in {unit}, not {expected}"));
                    }
                }
                let latency_p95 = match axis(arm, "wall_ms_p95") {
                    Ok((p95, p95_unit)) if p95_unit == latency_unit => Some(p95),
                    _ => None,
                };
                Ok(ParetoPoint {
                    arm: arm.arm.clone(),
                    verified_successes: arm.verified_successes,
                    wrong_accepted: arm.wrong_accepted,
                    cost,
                    latency,
                    latency_p95,
                })
            });
            match placed {
                Ok(point) => view.points.push(point),
                Err(reason) => view.unplaced.push((arm.arm.clone(), reason)),
            }
        }
        view.frontier = view
            .points
            .iter()
            .filter(|p| !view.points.iter().any(|other| other.dominates(p)))
            .map(|p| p.arm.clone())
            .collect();
        view
    }

    /// The point of a placed arm.
    pub fn point(&self, arm: &str) -> Option<&ParetoPoint> {
        self.points.iter().find(|p| p.arm == arm)
    }

    /// Whether `arm` dominates `other`. False when either is not placed.
    pub fn dominates(&self, arm: &str, other: &str) -> bool {
        match (self.point(arm), self.point(other)) {
            (Some(a), Some(b)) => a.dominates(b),
            _ => false,
        }
    }

    /// The view as a JSON value, for a caller that prints it beside the
    /// payload. Unknown units and denominator are `null`.
    pub fn to_value(&self) -> Value {
        let text = |s: &Option<String>| s.as_deref().map_or(Value::Null, Value::from);
        let points: Vec<Value> = self
            .points
            .iter()
            .map(|p| {
                Out::new()
                    .put("arm", p.arm.as_str())
                    .put("verified_successes", p.verified_successes)
                    .put("wrong_accepted", p.wrong_accepted)
                    .put("cost", p.cost.to_string())
                    .put("latency", p.latency.to_string())
                    .put(
                        "latency_p95",
                        p.latency_p95
                            .map_or(Value::Null, |v| Value::String(v.to_string())),
                    )
                    .done()
            })
            .collect();
        let unplaced: Vec<Value> = self
            .unplaced
            .iter()
            .map(|(arm, reason)| {
                Out::new()
                    .put("arm", arm.as_str())
                    .put("reason", reason.as_str())
                    .done()
            })
            .collect();
        Out::new()
            .put("cost_metric", COST_METRIC)
            .put("latency_metric", LATENCY_METRIC)
            .put(
                "tasks_total",
                self.tasks_total.map_or(Value::Null, Value::from),
            )
            .put("cost_unit", text(&self.cost_unit))
            .put("latency_unit", text(&self.latency_unit))
            .put("points", points)
            .put("frontier", self.frontier.clone())
            .put("unplaced", unplaced)
            .done()
    }
}

impl serde::Serialize for ParetoView {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        self.to_value().serialize(s)
    }
}
