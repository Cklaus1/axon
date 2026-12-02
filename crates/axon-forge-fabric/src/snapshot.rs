//! Firecracker KVM MicroVM Memory-Snapshot & OverlayFS CoW Restore Pool (`axon-forge-fabric`, v4).
//!
//! Pre-warmed Firecracker snapshots (`vmstate` + `mem` file) paired with
//! per-run OverlayFS CoW workspaces drop `linux-microvm-protected` check
//! startup from full Linux kernel boot (~200-500ms) down to single-digit ms
//! restores while preserving strict hardware KVM isolation and digest-pinned
//! artifact verification.

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

/// Isolation profile required for hardware-isolated E3/E4 receipts.
pub const PROTECTED_PROFILE: &str = "linux-microvm-protected";

/// Content-addressed Firecracker MicroVM memory snapshot descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MicroVmSnapshotManifest {
    pub snapshot_id: String,
    pub isolation_profile: String,
    pub vmlinux_sha256: String,
    pub rootfs_sha256: String,
    pub vmstate_path: PathBuf,
    pub vmstate_sha256: String,
    pub mem_file_path: PathBuf,
    pub mem_file_sha256: String,
    pub memory_mib: u32,
    pub vcpu_count: u8,
}

impl MicroVmSnapshotManifest {
    pub fn to_value(&self) -> Value {
        json!({
            "snapshot_id": self.snapshot_id,
            "isolation_profile": self.isolation_profile,
            "vmlinux_sha256": self.vmlinux_sha256,
            "rootfs_sha256": self.rootfs_sha256,
            "vmstate_path": self.vmstate_path.display().to_string(),
            "vmstate_sha256": self.vmstate_sha256,
            "mem_file_path": self.mem_file_path.display().to_string(),
            "mem_file_sha256": self.mem_file_sha256,
            "memory_mib": self.memory_mib,
            "vcpu_count": self.vcpu_count,
        })
    }
}

/// OverlayFS CoW restore plan for one isolated verification run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotRestorePlan {
    pub snapshot_id: String,
    pub run_id: String,
    pub isolation_profile: String,
    pub firecracker_load_payload: Value,
    pub overlay_upper_dir: PathBuf,
    pub overlay_work_dir: PathBuf,
    pub overlay_merged_dir: PathBuf,
}

fn sha256_bytes(input: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let mut msg = input.to_vec();
    let bit_len = (msg.len() as u64) * 8;
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([chunk[4 * i], chunk[4 * i + 1], chunk[4 * i + 2], chunk[4 * i + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
    }
    let mut out = String::from("sha256:");
    for word in h {
        out.push_str(&format!("{word:08x}"));
    }
    out
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    Ok(sha256_bytes(&bytes))
}

fn is_sha256(s: &str) -> bool {
    s.strip_prefix("sha256:")
        .is_some_and(|h| h.len() == 64 && h.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
}

/// Manages verified Firecracker memory snapshots and constructs CoW restore plans.
#[derive(Debug, Clone)]
pub struct FirecrackerSnapshotPool {
    manifest: MicroVmSnapshotManifest,
    overlay_root: PathBuf,
}

impl FirecrackerSnapshotPool {
    /// Load and cryptographically verify a Firecracker snapshot bundle on disk.
    /// Refuses missing/tampered `vmstate` or `mem` files or non-protected profiles.
    pub fn open_verified(
        manifest: MicroVmSnapshotManifest,
        overlay_root: impl Into<PathBuf>,
    ) -> Result<Self, String> {
        if manifest.isolation_profile != PROTECTED_PROFILE {
            return Err(format!(
                "refused: snapshot isolation_profile `{}` != `{PROTECTED_PROFILE}`",
                manifest.isolation_profile
            ));
        }
        if !is_sha256(&manifest.vmlinux_sha256) || !is_sha256(&manifest.rootfs_sha256) {
            return Err("refused: vmlinux_sha256 and rootfs_sha256 must be sha256:<64 hex>".into());
        }
        let actual_vm = sha256_file(&manifest.vmstate_path)?;
        if actual_vm != manifest.vmstate_sha256 {
            return Err(format!(
                "refused: vmstate digest mismatch (expected {}, got {actual_vm})",
                manifest.vmstate_sha256
            ));
        }
        let actual_mem = sha256_file(&manifest.mem_file_path)?;
        if actual_mem != manifest.mem_file_sha256 {
            return Err(format!(
                "refused: mem_file digest mismatch (expected {}, got {actual_mem})",
                manifest.mem_file_sha256
            ));
        }
        Ok(Self {
            manifest,
            overlay_root: overlay_root.into(),
        })
    }

    /// Build the exact Firecracker `PUT /snapshot/create` request payload.
    pub fn snapshot_create_payload(&self) -> Value {
        json!({
            "snapshot_type": "Full",
            "snapshot_path": self.manifest.vmstate_path.display().to_string(),
            "mem_file_path": self.manifest.mem_file_path.display().to_string(),
        })
    }

    /// Prepare an isolated OverlayFS CoW directory tree and exact Firecracker
    /// `PUT /snapshot/load` payload (diff-snapshot + resume enabled) for `run_id`.
    pub fn prepare_restore(&self, run_id: &str) -> Result<SnapshotRestorePlan, String> {
        if run_id.is_empty()
            || !run_id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            return Err("refused: run_id must be non-empty alphanumeric/hyphen/underscore".into());
        }
        let base = self.overlay_root.join(run_id);
        let upper = base.join("upper");
        let work = base.join("work");
        let merged = base.join("merged");
        for d in [&upper, &work, &merged] {
            fs::create_dir_all(d).map_err(|e| format!("create {}: {e}", d.display()))?;
        }

        let load_payload = json!({
            "snapshot_path": self.manifest.vmstate_path.display().to_string(),
            "mem_backend": {
                "backend_type": "File",
                "backend_path": self.manifest.mem_file_path.display().to_string(),
            },
            "enable_diff_snapshots": true,
            "resume_vm": true,
        });

        Ok(SnapshotRestorePlan {
            snapshot_id: self.manifest.snapshot_id.clone(),
            run_id: run_id.to_string(),
            isolation_profile: self.manifest.isolation_profile.clone(),
            firecracker_load_payload: load_payload,
            overlay_upper_dir: upper,
            overlay_work_dir: work,
            overlay_merged_dir: merged,
        })
    }

    pub fn manifest(&self) -> &MicroVmSnapshotManifest {
        &self.manifest
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_pool_verifies_digests_refuses_tampering_and_prepares_cow_restore() {
        let dir = tempfile::tempdir().unwrap();
        let vmstate = dir.path().join("vm.state");
        let memfile = dir.path().join("vm.mem");
        fs::write(&vmstate, b"firecracker-vmstate-v1").unwrap();
        fs::write(&memfile, b"firecracker-mem-image-v1").unwrap();

        let manifest = MicroVmSnapshotManifest {
            snapshot_id: "snap-linux-py-rust-v4".into(),
            isolation_profile: PROTECTED_PROFILE.into(),
            vmlinux_sha256: format!("sha256:{}", "a".repeat(64)),
            rootfs_sha256: format!("sha256:{}", "b".repeat(64)),
            vmstate_sha256: sha256_file(&vmstate).unwrap(),
            vmstate_path: vmstate.clone(),
            mem_file_sha256: sha256_file(&memfile).unwrap(),
            mem_file_path: memfile.clone(),
            memory_mib: 256,
            vcpu_count: 2,
        };

        let pool = FirecrackerSnapshotPool::open_verified(manifest.clone(), dir.path().join("overlays"))
            .unwrap();
        let plan = pool.prepare_restore("run_0001").unwrap();
        assert_eq!(plan.isolation_profile, PROTECTED_PROFILE);
        assert_eq!(plan.firecracker_load_payload["resume_vm"], json!(true));
        assert!(plan.overlay_upper_dir.is_dir());
        assert!(plan.overlay_work_dir.is_dir());
        assert!(plan.overlay_merged_dir.is_dir());

        // Tampering 1 byte of vm.mem MUST be refused!
        fs::write(&memfile, b"firecracker-mem-TAMPERED").unwrap();
        assert!(FirecrackerSnapshotPool::open_verified(manifest, dir.path().join("overlays")).is_err());
    }
}
