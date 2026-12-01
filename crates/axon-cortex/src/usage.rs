//! What a generator's model calls cost: the `model_usage` block of
//! `cortex-repair/1`.
//!
//! One [`ModelCall`] per request a generator sent, in order, salvage
//! follow-ups included and marked. A count the reply did not carry is
//! UNKNOWN (`null`), never 0, and a total over calls is `null` as soon as one
//! call lacks it: a sum that silently skipped the unknown calls would report a
//! run as cheaper than it was.

/// One model request a generator sent.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelCall {
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    /// The part of `completion_tokens` spent reasoning, where the reply
    /// counts it separately.
    pub reasoning_tokens: Option<u64>,
    /// Why the reply stopped, as the provider names it (`stop`, `length`,
    /// `max_tokens`, ...).
    pub finish_reason: Option<String>,
    /// Wall time this process waited for the reply.
    pub latency_ms: u64,
    /// CERE: time the request ran on the device.
    pub device_ms: Option<u64>,
    /// CERE: time the request waited for the device.
    pub queue_ms: Option<u64>,
    /// A salvage follow-up to a reply cut at the cap, not a first request.
    pub salvage: bool,
}

/// The `model_usage` value for `calls`: `{"calls": [...], "totals": {...}}`.
/// `totals` holds every numeric key of a call: the sum over `calls`, or
/// `null` when any call lacks it (no calls: 0).
pub fn model_usage_json(calls: &[ModelCall]) -> serde_json::Value {
    type Count = fn(&ModelCall) -> Option<u64>;
    let counts: [(&str, Count); 6] = [
        ("prompt_tokens", |c| c.prompt_tokens),
        ("completion_tokens", |c| c.completion_tokens),
        ("reasoning_tokens", |c| c.reasoning_tokens),
        ("latency_ms", |c| Some(c.latency_ms)),
        ("device_ms", |c| c.device_ms),
        ("queue_ms", |c| c.queue_ms),
    ];
    let totals: serde_json::Map<String, serde_json::Value> = counts
        .iter()
        .map(|(key, count)| {
            let total = calls
                .iter()
                .try_fold(0u64, |sum, c| sum.checked_add(count(c)?));
            (key.to_string(), serde_json::json!(total))
        })
        .collect();
    let calls: Vec<serde_json::Value> = calls
        .iter()
        .map(|c| {
            serde_json::json!({
                "prompt_tokens": c.prompt_tokens,
                "completion_tokens": c.completion_tokens,
                "reasoning_tokens": c.reasoning_tokens,
                "finish_reason": c.finish_reason,
                "latency_ms": c.latency_ms,
                "device_ms": c.device_ms,
                "queue_ms": c.queue_ms,
                "salvage": c.salvage,
            })
        })
        .collect();
    serde_json::json!({ "calls": calls, "totals": totals })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call(completion: Option<u64>, device: Option<u64>, salvage: bool) -> ModelCall {
        ModelCall {
            prompt_tokens: Some(800),
            completion_tokens: completion,
            reasoning_tokens: None,
            finish_reason: Some("length".into()),
            latency_ms: 1000,
            device_ms: device,
            queue_ms: Some(2),
            salvage,
        }
    }

    #[test]
    fn totals_sum_known_counts_and_are_null_when_any_call_lacks_one() {
        let v = model_usage_json(&[
            call(Some(1024), Some(900), false),
            call(Some(30), None, true),
        ]);
        assert_eq!(
            v["totals"],
            serde_json::json!({
                "prompt_tokens": 1600,
                "completion_tokens": 1054,
                "reasoning_tokens": null,
                "latency_ms": 2000,
                "device_ms": null,
                "queue_ms": 4,
            })
        );
        assert_eq!(
            v["calls"][1],
            serde_json::json!({
                "prompt_tokens": 800,
                "completion_tokens": 30,
                "reasoning_tokens": null,
                "finish_reason": "length",
                "latency_ms": 1000,
                "device_ms": null,
                "queue_ms": 2,
                "salvage": true,
            })
        );
        assert_eq!(v["calls"][0]["salvage"], false);
    }

    /// No call is a total of 0, not unknown: nothing was spent.
    #[test]
    fn no_calls_total_zero() {
        let v = model_usage_json(&[]);
        assert_eq!(v["calls"], serde_json::json!([]));
        for k in [
            "prompt_tokens",
            "completion_tokens",
            "reasoning_tokens",
            "latency_ms",
            "device_ms",
            "queue_ms",
        ] {
            assert_eq!(v["totals"][k], 0, "{k}");
        }
    }

    /// A sum past `u64::MAX` is not a number this record can state.
    #[test]
    fn an_overflowing_total_is_null() {
        let mut big = call(Some(u64::MAX), Some(1), false);
        big.prompt_tokens = Some(1);
        let v = model_usage_json(&[big.clone(), big]);
        assert_eq!(v["totals"]["completion_tokens"], serde_json::Value::Null);
        assert_eq!(v["totals"]["prompt_tokens"], 2);
    }
}
