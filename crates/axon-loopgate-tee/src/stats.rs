use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

use crate::merkle_gate::MerkleReceiptChain;
use crate::upstream::UpstreamSnapshot;

const MAX_RETAINED_MERKLE_LEAVES: usize = 4096;

#[derive(Debug, Default)]
struct BoundedMerkleLedger {
    total_receipts: usize,
    epoch_chain: MerkleReceiptChain,
    rolling_anchor: Option<[u8; 32]>,
}

impl BoundedMerkleLedger {
    fn push(&mut self, payload: &[u8]) -> usize {
        if self.epoch_chain.len() >= MAX_RETAINED_MERKLE_LEAVES {
            let prev_root = self.epoch_chain.root();
            self.rolling_anchor = Some(prev_root);
            self.epoch_chain = MerkleReceiptChain::new();
            self.epoch_chain.push_receipt(&prev_root);
        }
        self.epoch_chain.push_receipt(payload);
        self.total_receipts = self.total_receipts.saturating_add(1);
        self.total_receipts
    }

    fn len(&self) -> usize {
        self.total_receipts
    }

    fn root_hex(&self) -> String {
        self.epoch_chain.root_hex()
    }
}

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
    merkle_chain: Mutex<BoundedMerkleLedger>,
}

impl ProxyStats {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record_merkle_receipt(&self, payload: &[u8]) -> usize {
        let mut chain = self
            .merkle_chain
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        chain.push(payload)
    }

    pub fn snapshot(&self, upstreams: Vec<UpstreamSnapshot>, tap_mode: &str) -> StatsSnapshot {
        let bytes_req = self.bytes_proxied_req.load(Ordering::Relaxed);
        let bytes_resp = self.bytes_proxied_resp.load(Ordering::Relaxed);
        let tap_emitted = self.tap_emitted_total.load(Ordering::Relaxed);
        let tap_dropped = self.tap_dropped_total.load(Ordering::Relaxed);
        let merkle_chain = self
            .merkle_chain
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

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
            merkle_chain_len: merkle_chain.len(),
            merkle_root_hex: merkle_chain.root_hex(),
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
    #[serde(default)]
    pub merkle_chain_len: usize,
    #[serde(default)]
    pub merkle_root_hex: String,
    pub upstreams: Vec<UpstreamSnapshot>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthSnapshot {
    pub status: String,
    pub healthy_upstreams: usize,
    pub total_enabled_upstreams: usize,
    pub upstreams: Vec<UpstreamSnapshot>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_merkle_receipt_updates_snapshot_deterministically() {
        let stats = ProxyStats::new();
        let payload = br#"{"method":"POST","path":"/v1/chat/completions"}"#;

        assert_eq!(stats.record_merkle_receipt(payload), 1);
        assert_eq!(stats.record_merkle_receipt(payload), 2);

        let snapshot = stats.snapshot(Vec::new(), "jsonl");
        assert_eq!(snapshot.merkle_chain_len, 2);
        assert_eq!(snapshot.merkle_root_hex.len(), 64);
        assert!(
            snapshot
                .merkle_root_hex
                .chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
        );

        let repeated = ProxyStats::new();
        assert_eq!(repeated.record_merkle_receipt(payload), 1);
        assert_eq!(repeated.record_merkle_receipt(payload), 2);
        let repeated_snapshot = repeated.snapshot(Vec::new(), "jsonl");
        assert_eq!(snapshot.merkle_root_hex, repeated_snapshot.merkle_root_hex);
    }
}
