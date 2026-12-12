//! Stage 5 — Per-GPU Unprivileged Broker Isolation (`gpu0` RSI ⊥ `gpu1` Prod) &
//! Content-Addressed Native Compile Cache (`CompileArtifactCache`).

use std::collections::{HashMap, VecDeque};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::promote::{SessionTable, SlicePolicy};

// ============================================================================
// 1. Per-GPU Isolated Broker Plane (`OS-I2`: Zero Shared Driver State)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuRole {
    RsiUntrusted,
    ProdInference,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuBrokerSpec {
    pub device_id: String,
    pub role: GpuRole,
    pub broker_socket_name: String,
    pub shared_driver_state: bool,
    pub vram_cap_bytes: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemfdSubmissionReceipt {
    pub submission_id: String,
    pub device_id: String,
    pub session_id: String,
    pub artifact_sha256: String,
    pub size_bytes: usize,
    pub seals_verified: bool,
}

pub struct GpuBrokerPlane {
    brokers: HashMap<String, GpuBrokerSpec>,
    queues: HashMap<String, Vec<MemfdSubmissionReceipt>>,
    seq: u64,
}

impl GpuBrokerPlane {
    /// Default dual-GPU plane isolating `gpu0` (RSI/untrusted) from `gpu1` (prod inference / `cered`).
    pub fn default_dual_gpu() -> Self {
        let mut brokers = HashMap::new();
        let mut queues = HashMap::new();
        for spec in [
            GpuBrokerSpec {
                device_id: "gpu0".into(),
                role: GpuRole::RsiUntrusted,
                broker_socket_name: "gpu0-rsi-broker.sock".into(),
                shared_driver_state: false,
                vram_cap_bytes: None,
            },
            GpuBrokerSpec {
                device_id: "gpu1".into(),
                role: GpuRole::ProdInference,
                broker_socket_name: "gpu1-prod-broker.sock".into(),
                shared_driver_state: false,
                vram_cap_bytes: None,
            },
        ] {
            queues.insert(spec.device_id.clone(), Vec::new());
            brokers.insert(spec.device_id.clone(), spec);
        }
        Self {
            brokers,
            queues,
            seq: 0,
        }
    }

    pub fn broker_spec(&self, device_id: &str) -> Option<&GpuBrokerSpec> {
        self.brokers.get(device_id)
    }

    pub fn queue_len(&self, device_id: &str) -> usize {
        self.queues.get(device_id).map(|q| q.len()).unwrap_or(0)
    }

    /// Admit an immutable sealed `memfd` artifact to an isolated per-GPU broker queue.
    /// Enforces whole-device slice authorization (`SlicePolicy`), zero shared driver state,
    /// full Linux `F_GET_SEALS` immutability, and valid 64-hex SHA-256 digest.
    #[allow(clippy::too_many_arguments)]
    pub fn admit_sealed_memfd(
        &mut self,
        sessions: &SessionTable,
        slices: &SlicePolicy,
        session_id: &str,
        device_id: &str,
        memfd_fd: std::os::fd::RawFd,
        artifact_sha256: &str,
        size_bytes: usize,
    ) -> Result<MemfdSubmissionReceipt, String> {
        let _slice = slices.check_slice_access(sessions, session_id, device_id)?;
        let spec = self
            .brokers
            .get(device_id)
            .ok_or_else(|| format!("unknown GPU broker `{device_id}`"))?;
        if spec.shared_driver_state {
            return Err(format!(
                "SharedDriverStateForbidden: broker `{device_id}` violates OS-I2"
            ));
        }
        crate::axond::verify_memfd_immutable_seals(memfd_fd)?;
        if artifact_sha256.len() != 64
            || !artifact_sha256.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Err("invalid artifact_sha256: expected 64 hex chars".into());
        }
        if size_bytes == 0 {
            return Err("empty artifact submission rejected".into());
        }

        self.seq = self.seq.saturating_add(1);
        let receipt = MemfdSubmissionReceipt {
            submission_id: format!("gpu_sub_{}_{}", device_id, self.seq),
            device_id: device_id.to_string(),
            session_id: session_id.to_string(),
            artifact_sha256: artifact_sha256.to_string(),
            size_bytes,
            seals_verified: true,
        };
        self.queues
            .entry(device_id.to_string())
            .or_default()
            .push(receipt.clone());
        Ok(receipt)
    }
}

// ============================================================================
// 2. Content-Addressed Native Compile / Verify Cache
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CachedCompileArtifact {
    pub key_sha256: String,
    pub target: String,
    pub verified: bool,
    pub payload_json: serde_json::Value,
    pub compile_us: u64,
    pub hits: u64,
}

pub struct CompileArtifactCache {
    max_entries: usize,
    entries: HashMap<String, CachedCompileArtifact>,
    order: VecDeque<String>,
}

impl CompileArtifactCache {
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    pub fn key_for(source: &str, target: &str, features: &str) -> String {
        let mut h = Sha256::new();
        h.update(target.as_bytes());
        h.update([0u8]);
        h.update(features.as_bytes());
        h.update([0u8]);
        h.update(source.as_bytes());
        let d = h.finalize();
        let mut out = String::with_capacity(d.len() * 2);
        for b in d {
            use std::fmt::Write as _;
            let _ = write!(&mut out, "{b:02x}");
        }
        out
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Look up by `(source, target, features)` SHA-256 key or invoke `compile_fn` once and cache.
    /// Returns `(entry, cache_hit)`.
    pub fn get_or_insert_with<F>(
        &mut self,
        source: &str,
        target: &str,
        features: &str,
        compile_fn: F,
    ) -> Result<(CachedCompileArtifact, bool), String>
    where
        F: FnOnce() -> Result<(bool, serde_json::Value), String>,
    {
        let key = Self::key_for(source, target, features);
        if let Some(existing) = self.entries.get_mut(&key) {
            existing.hits = existing.hits.saturating_add(1);
            return Ok((existing.clone(), true));
        }

        let t0 = Instant::now();
        let (verified, payload_json) = compile_fn()?;
        let compile_us = t0.elapsed().as_micros() as u64;
        let entry = CachedCompileArtifact {
            key_sha256: key.clone(),
            target: target.to_string(),
            verified,
            payload_json,
            compile_us,
            hits: 0,
        };

        while self.entries.len() >= self.max_entries {
            if let Some(oldest) = self.order.pop_front() {
                self.entries.remove(&oldest);
            } else {
                break;
            }
        }
        self.entries.insert(key.clone(), entry.clone());
        self.order.push_back(key);
        Ok((entry, false))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::promote::Right;
    use std::collections::BTreeSet;

    fn make_memfd(seal: bool) -> std::os::fd::RawFd {
        let name = b"axon_gpu_sub\0";
        let flags = if seal { libc::MFD_ALLOW_SEALING } else { 0 };
        let fd = unsafe { libc::memfd_create(name.as_ptr() as *const libc::c_char, flags) };
        assert!(fd >= 0);
        if seal {
            let req = libc::F_SEAL_WRITE
                | libc::F_SEAL_SHRINK
                | libc::F_SEAL_GROW
                | libc::F_SEAL_SEAL;
            assert_eq!(unsafe { libc::fcntl(fd, libc::F_ADD_SEALS, req) }, 0);
        }
        fd
    }

    #[test]
    fn test_stage5_gpu_broker_isolation_and_compile_cache() {
        // 1. Per-GPU broker isolation (gpu0 RSI ⊥ gpu1 prod)
        let mut plane = GpuBrokerPlane::default_dual_gpu();
        let g0 = plane.broker_spec("gpu0").unwrap();
        let g1 = plane.broker_spec("gpu1").unwrap();
        assert!(!g0.shared_driver_state);
        assert!(!g1.shared_driver_state);
        assert_ne!(g0.broker_socket_name, g1.broker_socket_name);
        assert_eq!(g0.role, GpuRole::RsiUntrusted);
        assert_eq!(g1.role, GpuRole::ProdInference);

        let mut sessions = SessionTable::new();
        let rsi = sessions.mint_root(
            "rsi_worker",
            "tenant_rsi",
            BTreeSet::from([Right::SiliconGpu0]),
            1000,
        );
        let slices = SlicePolicy::default();
        let sha = "a".repeat(64);

        let fd_sealed = make_memfd(true);
        let fd_unsealed = make_memfd(false);

        // RSI session MUST be denied on gpu1 even with a sealed memfd
        assert!(plane
            .admit_sealed_memfd(&sessions, &slices, &rsi.session_id, "gpu1", fd_sealed, &sha, 4096)
            .is_err());
        assert_eq!(plane.queue_len("gpu1"), 0);

        // RSI session MUST be denied on gpu0 with an unsealed memfd
        let unsealed_err = plane
            .admit_sealed_memfd(&sessions, &slices, &rsi.session_id, "gpu0", fd_unsealed, &sha, 4096)
            .unwrap_err();
        assert!(unsealed_err.starts_with("UnsealedMemfd"), "got: {unsealed_err}");

        // RSI session with sealed memfd on gpu0 is admitted
        let rec = plane
            .admit_sealed_memfd(&sessions, &slices, &rsi.session_id, "gpu0", fd_sealed, &sha, 4096)
            .expect("admit sealed gpu0 submission");
        assert!(rec.seals_verified);
        assert_eq!(plane.queue_len("gpu0"), 1);
        assert_eq!(plane.queue_len("gpu1"), 0);

        unsafe {
            libc::close(fd_sealed);
            libc::close(fd_unsealed);
        }

        // 2. Content-addressed CompileArtifactCache hit/miss & eviction
        let mut cache = CompileArtifactCache::new(2);
        let mut invocations = 0usize;
        let (e1, hit1) = cache
            .get_or_insert_with("fn a() {}", "x86_64", "v1_v15", || {
                invocations += 1;
                Ok((true, serde_json::json!({ "passed": true })))
            })
            .unwrap();
        assert!(!hit1);
        assert_eq!(e1.hits, 0);
        assert_eq!(invocations, 1);

        let (e2, hit2) = cache
            .get_or_insert_with("fn a() {}", "x86_64", "v1_v15", || {
                invocations += 1;
                Ok((true, serde_json::json!({ "passed": true })))
            })
            .unwrap();
        assert!(hit2);
        assert_eq!(e2.hits, 1);
        assert_eq!(invocations, 1, "cache hit must not re-run compile_fn");
    }
}
