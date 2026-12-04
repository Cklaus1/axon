use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::upstream::UpstreamSnapshot;

#[derive(Debug, Default)]
pub struct ProxyStats {
    pub requests_total: AtomicU64,
    pub requests_in_flight: AtomicU64,
    pub requests_errors: AtomicU64,
    pub bytes_proxied_req: AtomicU64,
    pub bytes_proxied_resp: AtomicU64,
    pub failover_count: AtomicU64,
    pub tap_emitted_total: AtomicU64,
    pub tap_dropped_total: AtomicU64,
    pub tap_write_errors: AtomicU64,
}

impl ProxyStats {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn snapshot(&self, upstreams: Vec<UpstreamSnapshot>, tap_mode: &str) -> StatsSnapshot {
        let bytes_req = self.bytes_proxied_req.load(Ordering::Relaxed);
        let bytes_resp = self.bytes_proxied_resp.load(Ordering::Relaxed);
        let tap_emitted = self.tap_emitted_total.load(Ordering::Relaxed);
        let tap_dropped = self.tap_dropped_total.load(Ordering::Relaxed);

        StatsSnapshot {
            requests: self.requests_total.load(Ordering::Relaxed),
            requests_in_flight: self.requests_in_flight.load(Ordering::Relaxed),
            requests_errors: self.requests_errors.load(Ordering::Relaxed),
            bytes_proxied: bytes_req.saturating_add(bytes_resp),
            bytes_proxied_req: bytes_req,
            bytes_proxied_resp: bytes_resp,
            failover_count: self.failover_count.load(Ordering::Relaxed),
            tap_mode: tap_mode.to_string(),
            tap_emitted,
            tap_dropped,
            tap_write_errors: self.tap_write_errors.load(Ordering::Relaxed),
            upstreams,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StatsSnapshot {
    pub requests: u64,
    pub requests_in_flight: u64,
    pub requests_errors: u64,
    pub bytes_proxied: u64,
    pub bytes_proxied_req: u64,
    pub bytes_proxied_resp: u64,
    pub failover_count: u64,
    pub tap_mode: String,
    pub tap_emitted: u64,
    pub tap_dropped: u64,
    pub tap_write_errors: u64,
    pub upstreams: Vec<UpstreamSnapshot>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthSnapshot {
    pub status: String,
    pub healthy_upstreams: usize,
    pub total_enabled_upstreams: usize,
    pub upstreams: Vec<UpstreamSnapshot>,
}
