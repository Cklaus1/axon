//! Phase 1 (`axond` v0.1) — Authenticated Capability Sessions, Whole-Device Hardware-Slice
//! Isolation, Slot-Owned Policy Floors, Single-Use HMAC-Signed CAS Promotion Gate, and
//! Taint-Gated ACL Artifact Store (`docs/AXON_OS_AI_RSI_SPEC.md` OS-I1/I2/I4/I8/I9).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use ring::hmac;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::world::{SealedSnapshot, WorldManager};

// ============================================================================
// 1. Authenticated Capability Sessions (`OS-I8`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Right {
    WorldFork,
    SiliconGpu0,
    SiliconGpu1Prod,
    ShadowObserve,
    PromoteEvaluate,
    PromoteActivate,
    HarvestDataset,
    Delegate,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionRecord {
    pub session_id: String,
    pub parent_id: Option<String>,
    pub lineage_root: String,
    pub tenant: String,
    pub rights: BTreeSet<Right>,
    pub budget_remaining: u64,
    pub revoked: bool,
    pub generation: u64,
}

#[derive(Default)]
pub struct SessionTable {
    sessions: HashMap<String, SessionRecord>,
    next_seq: u64,
}

impl SessionTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn mint_root(
        &mut self,
        lineage_root: &str,
        tenant: &str,
        rights: BTreeSet<Right>,
        budget: u64,
    ) -> SessionRecord {
        self.next_seq = self.next_seq.saturating_add(1);
        let session_id = format!("sess_{}_{}", self.next_seq, lineage_root);
        let rec = SessionRecord {
            session_id: session_id.clone(),
            parent_id: None,
            lineage_root: lineage_root.to_string(),
            tenant: tenant.to_string(),
            rights,
            budget_remaining: budget,
            revoked: false,
            generation: 1,
        };
        self.sessions.insert(session_id, rec.clone());
        rec
    }

    /// Delegate an attenuated child session: requires active parent with `Right::Delegate`,
    /// intersects `child_rights = requested ∩ parent.rights`, and reserves `sub_budget`
    /// from `parent.budget_remaining`.
    pub fn delegate(
        &mut self,
        parent_id: &str,
        requested_rights: BTreeSet<Right>,
        sub_budget: u64,
    ) -> Result<SessionRecord, String> {
        let parent = self
            .sessions
            .get_mut(parent_id)
            .ok_or_else(|| format!("unknown parent session `{parent_id}`"))?;
        if parent.revoked {
            return Err(format!("parent session `{parent_id}` is revoked"));
        }
        if !parent.rights.contains(&Right::Delegate) {
            return Err(format!("session `{parent_id}` lacks Right::Delegate"));
        }
        if parent.budget_remaining < sub_budget {
            return Err(format!(
                "insufficient parent budget: have {}, requested {}",
                parent.budget_remaining, sub_budget
            ));
        }
        parent.budget_remaining -= sub_budget;
        let child_rights: BTreeSet<Right> =
            requested_rights.intersection(&parent.rights).copied().collect();
        let lineage_root = parent.lineage_root.clone();
        let tenant = parent.tenant.clone();
        let child_gen = parent.generation.saturating_add(1);

        self.next_seq = self.next_seq.saturating_add(1);
        let session_id = format!("sess_{}_{}", self.next_seq, lineage_root);
        let child = SessionRecord {
            session_id: session_id.clone(),
            parent_id: Some(parent_id.to_string()),
            lineage_root,
            tenant,
            rights: child_rights,
            budget_remaining: sub_budget,
            revoked: false,
            generation: child_gen,
        };
        self.sessions.insert(session_id, child.clone());
        Ok(child)
    }

    /// Revoke `session_id` and ALL transitive child descendants (`OS-I8`).
    pub fn revoke_cascade(&mut self, session_id: &str) -> usize {
        let mut to_revoke: Vec<String> = vec![session_id.to_string()];
        let mut idx = 0usize;
        while idx < to_revoke.len() {
            let cur = to_revoke[idx].clone();
            idx += 1;
            for (sid, rec) in &self.sessions {
                if rec.parent_id.as_deref() == Some(cur.as_str()) && !to_revoke.contains(sid) {
                    to_revoke.push(sid.clone());
                }
            }
        }
        let mut count = 0usize;
        for sid in to_revoke {
            if let Some(rec) = self.sessions.get_mut(&sid) {
                if !rec.revoked {
                    rec.revoked = true;
                    count += 1;
                }
            }
        }
        count
    }

    pub fn authorize(&self, session_id: &str, right: Right) -> Result<&SessionRecord, String> {
        let rec = self
            .sessions
            .get(session_id)
            .ok_or_else(|| format!("unauthenticated session `{session_id}`"))?;
        if rec.revoked {
            return Err(format!("session `{session_id}` is revoked"));
        }
        if !rec.rights.contains(&right) {
            return Err(format!("session `{session_id}` lacks required right `{right:?}`"));
        }
        Ok(rec)
    }

    pub fn get(&self, session_id: &str) -> Option<&SessionRecord> {
        self.sessions.get(session_id)
    }
}

// ============================================================================
// 2. Whole-Device Hardware-Slice Policy (`OS-I2`)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareSlice {
    pub device_id: String,
    pub exclusive: bool,
    pub vram_cap_bytes: Option<u64>,
    pub prod_reserved: bool,
}

pub struct SlicePolicy {
    slices: HashMap<String, HardwareSlice>,
}

impl Default for SlicePolicy {
    fn default() -> Self {
        let mut slices = HashMap::new();
        slices.insert(
            "gpu0".into(),
            HardwareSlice {
                device_id: "gpu0".into(),
                exclusive: true,
                vram_cap_bytes: None,
                prod_reserved: false,
            },
        );
        slices.insert(
            "gpu1".into(),
            HardwareSlice {
                device_id: "gpu1".into(),
                exclusive: true,
                vram_cap_bytes: None,
                prod_reserved: true,
            },
        );
        Self { slices }
    }
}

impl SlicePolicy {
    pub fn register_slice(&mut self, slice: HardwareSlice) -> Result<(), String> {
        if !slice.exclusive {
            return Err(format!(
                "SlicePolicy(OS-I2): non-exclusive slice `{}` rejected (whole-device exclusive required)",
                slice.device_id
            ));
        }
        self.slices.insert(slice.device_id.clone(), slice);
        Ok(())
    }

    pub fn check_slice_access(
        &self,
        sessions: &SessionTable,
        session_id: &str,
        device_id: &str,
    ) -> Result<&HardwareSlice, String> {
        let slice = self
            .slices
            .get(device_id)
            .ok_or_else(|| format!("unknown hardware slice `{device_id}`"))?;
        if !slice.exclusive {
            return Err(format!("hardware slice `{device_id}` is not exclusive"));
        }
        let needed = if slice.prod_reserved {
            Right::SiliconGpu1Prod
        } else {
            Right::SiliconGpu0
        };
        sessions.authorize(session_id, needed)?;
        Ok(slice)
    }
}

// ============================================================================
// 3. Slot-Owned Policy Floors & Single-Use Signed CAS Promotion Gate (`OS-I1`, `OS-I4`)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SlotPolicyFloor {
    pub slot_name: String,
    pub require_v1_v15: bool,
    pub require_wrong_acc_zero: bool,
    pub min_abba_speedup_x: f64,
    pub max_attempts_per_epoch: u32,
    pub protected_paths: Vec<String>,
}

impl SlotPolicyFloor {
    pub fn policy_digest(&self) -> String {
        let canon = serde_json::to_vec(self).unwrap_or_default();
        sha256_hex(&canon)
    }

    pub fn is_protected_path(&self, rel_path: &str) -> bool {
        let norm = rel_path.replace('\\', "/");
        self.protected_paths.iter().any(|rule| {
            let r = rule.replace('\\', "/");
            norm == r || norm.starts_with(&r) || norm.ends_with(&r)
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalEvidence {
    pub v1_v15_ok: bool,
    pub wrong_acc: usize,
    pub abba_speedup_x: f64,
    pub review_approved: bool,
    pub has_human_approval: bool,
    pub evidence_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromotionReceipt {
    pub snapshot_id: String,
    pub snapshot_digest: String,
    pub parent_base_gen: u64,
    pub target_slot: String,
    pub expected_slot_epoch: u64,
    pub policy_digest: String,
    pub evidence_digest: String,
    pub nonce: String,
    pub expires_at_ms: u64,
    pub signature_hex: String,
}

impl PromotionReceipt {
    fn signing_payload(&self) -> String {
        // Canonical JSON array: eliminates delimiter ambiguity for all field values.
        serde_json::to_string(&(
            "axon.os.promote/1",
            &self.snapshot_id,
            &self.snapshot_digest,
            self.parent_base_gen,
            &self.target_slot,
            self.expected_slot_epoch,
            &self.policy_digest,
            &self.evidence_digest,
            &self.nonce,
            self.expires_at_ms,
        ))
        .unwrap()
    }
}

pub struct PromotionGate {
    hmac_key: hmac::Key,
    slots: HashMap<String, SlotPolicyFloor>,
    slot_epochs: HashMap<String, u64>,
    lineage_attempts: HashMap<(String, String, u64), u32>,
    used_nonces: HashSet<String>,
    nonce_seq: u64,
}

impl PromotionGate {
    pub fn new(layer0_secret: &[u8]) -> Self {
        Self {
            hmac_key: hmac::Key::new(hmac::HMAC_SHA256, layer0_secret),
            slots: HashMap::new(),
            slot_epochs: HashMap::new(),
            lineage_attempts: HashMap::new(),
            used_nonces: HashSet::new(),
            nonce_seq: 0,
        }
    }

    pub fn register_slot(&mut self, floor: SlotPolicyFloor) {
        let name = floor.slot_name.clone();
        self.slots.insert(name.clone(), floor);
        self.slot_epochs.entry(name).or_insert(0);
    }

    pub fn slot_epoch(&self, slot_name: &str) -> Option<u64> {
        self.slot_epochs.get(slot_name).copied()
    }

    /// Evaluate an immutable `SealedSnapshot` against Layer-0 slot minimum policy.
    /// `extra_min_speedup_x` can ONLY strengthen the slot floor, never weaken it.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate(
        &mut self,
        sessions: &SessionTable,
        session_id: &str,
        snap: &SealedSnapshot,
        target_slot: &str,
        evidence: &EvalEvidence,
        extra_min_speedup_x: Option<f64>,
        now_ms: u64,
        ttl_ms: u64,
    ) -> Result<PromotionReceipt, String> {
        let sess = sessions.authorize(session_id, Right::PromoteEvaluate)?;
        let floor = self
            .slots
            .get(target_slot)
            .ok_or_else(|| format!("unknown target slot `{target_slot}`"))?
            .clone();
        let epoch = self.slot_epochs.get(target_slot).copied().unwrap_or(0);

        // Enforce per-lineage attempt budget (blocks ABBA statistical p-hacking)
        let att_key = (sess.lineage_root.clone(), target_slot.to_string(), epoch);
        let attempts = self.lineage_attempts.entry(att_key).or_insert(0);
        if *attempts >= floor.max_attempts_per_epoch {
            return Err(format!(
                "AttemptBudgetExhausted: lineage `{}` exhausted {} attempts on `{}` epoch {}",
                sess.lineage_root, floor.max_attempts_per_epoch, target_slot, epoch
            ));
        }
        *attempts += 1;

        // Enforce Layer-0 protected paths (`OS-I1`)
        for path in snap.diff.all_touched_paths() {
            if floor.is_protected_path(&path) && !evidence.has_human_approval {
                return Err(format!(
                    "ProtectedPathDenied: `{path}` requires explicit human approval token"
                ));
            }
        }

        // Enforce immutable slot floor (caller may only strengthen, never weaken)
        if floor.require_v1_v15 && !evidence.v1_v15_ok {
            return Err("PolicyFloorFailed: V1-V15 verification failed".into());
        }
        if floor.require_wrong_acc_zero && evidence.wrong_acc != 0 {
            return Err(format!("PolicyFloorFailed: wrong_acc={} != 0", evidence.wrong_acc));
        }
        if !evidence.review_approved {
            return Err("PolicyFloorFailed: dual review did not approve".into());
        }
        let eff_min_speedup = match extra_min_speedup_x {
            Some(x) if x.is_finite() => floor.min_abba_speedup_x.max(x),
            _ => floor.min_abba_speedup_x,
        };
        if !evidence.abba_speedup_x.is_finite() || evidence.abba_speedup_x < eff_min_speedup {
            return Err(format!(
                "PolicyFloorFailed: abba_speedup_x={} < required {}",
                evidence.abba_speedup_x, eff_min_speedup
            ));
        }

        self.nonce_seq = self.nonce_seq.saturating_add(1);
        let nonce = sha256_hex(
            format!("nonce:{}:{}:{}:{}", self.nonce_seq, snap.snapshot_id, target_slot, now_ms)
                .as_bytes(),
        );
        let mut receipt = PromotionReceipt {
            snapshot_id: snap.snapshot_id.clone(),
            snapshot_digest: snap.merkle_sha256.clone(),
            parent_base_gen: snap.base_gen,
            target_slot: target_slot.to_string(),
            expected_slot_epoch: epoch,
            policy_digest: floor.policy_digest(),
            evidence_digest: evidence.evidence_sha256.clone(),
            nonce,
            expires_at_ms: now_ms.saturating_add(ttl_ms),
            signature_hex: String::new(),
        };
        let tag = hmac::sign(&self.hmac_key, receipt.signing_payload().as_bytes());
        receipt.signature_hex = hex_encode(tag.as_ref());
        Ok(receipt)
    }

    /// Single atomic CAS activation combining receipt verification + `WorldManager` generation publish.
    pub fn activate(
        &mut self,
        sessions: &SessionTable,
        session_id: &str,
        worlds: &mut WorldManager,
        receipt: &PromotionReceipt,
        now_ms: u64,
    ) -> Result<u64, String> {
        let _ = sessions.authorize(session_id, Right::PromoteActivate)?;
        if now_ms > receipt.expires_at_ms {
            return Err(format!(
                "ReceiptExpired: now_ms={now_ms} > expires_at_ms={}",
                receipt.expires_at_ms
            ));
        }
        if self.used_nonces.contains(&receipt.nonce) {
            return Err(format!("NonceReplayed: receipt nonce `{}` already consumed", receipt.nonce));
        }
        let floor = self
            .slots
            .get(&receipt.target_slot)
            .ok_or_else(|| format!("unknown target slot `{}`", receipt.target_slot))?;
        let cur_epoch = self.slot_epochs.get(&receipt.target_slot).copied().unwrap_or(0);
        if receipt.expected_slot_epoch != cur_epoch {
            return Err(format!(
                "StaleEpoch: expected {}, current {}",
                receipt.expected_slot_epoch, cur_epoch
            ));
        }
        if receipt.policy_digest != floor.policy_digest() {
            return Err("PolicyMismatch: slot policy changed since receipt issuance".into());
        }
        let sig_bytes = hex_decode(&receipt.signature_hex)
            .ok_or_else(|| "InvalidSignature: malformed hex".to_string())?;
        hmac::verify(&self.hmac_key, receipt.signing_payload().as_bytes(), &sig_bytes)
            .map_err(|_| "InvalidSignature: HMAC verification failed".to_string())?;

        let snap = worlds
            .get_snapshot(&receipt.snapshot_id)
            .ok_or_else(|| format!("unknown snapshot `{}`", receipt.snapshot_id))?;
        if snap.merkle_sha256 != receipt.snapshot_digest {
            return Err("SnapshotDigestMismatch: snapshot digest does not match receipt".into());
        }

        let new_gen = worlds.publish_generation_cas(receipt.parent_base_gen, &receipt.snapshot_id)?;
        self.used_nonces.insert(receipt.nonce.clone());
        self.slot_epochs.insert(receipt.target_slot.clone(), cur_epoch.saturating_add(1));
        Ok(new_gen)
    }
}

// ============================================================================
// 4. Taint-Gated ACL Artifact Store (`OS-I9`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaintClass {
    Clean,
    UntrustedExternal,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactAcl {
    pub tenant: String,
    pub taint: TaintClass,
    pub attested_for_harvest: bool,
}

#[derive(Default)]
pub struct ArtifactStore {
    entries: BTreeMap<(String, String), (Vec<u8>, ArtifactAcl)>,
}

impl ArtifactStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn put(&mut self, bytes: Vec<u8>, acl: ArtifactAcl) -> String {
        let digest = sha256_hex(&bytes);
        let key = (acl.tenant.clone(), digest.clone());
        self.entries.insert(key, (bytes, acl));
        digest
    }

    /// Enforce tenant read ACL on digest lookup (`OS-I9`: digest is identity, NOT read authority).
    pub fn get(&self, digest: &str, caller_tenant: &str) -> Result<&[u8], String> {
        let key = (caller_tenant.to_string(), digest.to_string());
        let (bytes, _) = self
            .entries
            .get(&key)
            .ok_or_else(|| {
                format!("AccessDenied: artifact `{digest}` not owned by tenant `{caller_tenant}`")
            })?;
        Ok(bytes.as_slice())
    }

    /// Return only clean, independently attested digests owned by `caller_tenant` (`OS-I9`).
    pub fn harvest_clean_digests(&self, caller_tenant: &str) -> Vec<String> {
        self.entries
            .iter()
            .filter(|((tenant, _), (_, acl))| {
                tenant.as_str() == caller_tenant
                    && acl.taint == TaintClass::Clean
                    && acl.attested_for_harvest
            })
            .map(|((_, digest), _)| digest.clone())
            .collect()
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    hex_encode(&Sha256::digest(bytes))
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn hex_decode(s: &str) -> Option<Vec<u8>> {
    if s.len() % 2 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    let bytes = s.as_bytes();
    for i in (0..bytes.len()).step_by(2) {
        let hi = (bytes[i] as char).to_digit(16)?;
        let lo = (bytes[i + 1] as char).to_digit(16)?;
        out.push(((hi << 4) | lo) as u8);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn test_wave_os2_sessions_gpu_slice_cas_promotion_and_taint_acl() {
        // 1. Authenticated session delegation (intersection + budget deduction) & cascade revoke
        let mut sessions = SessionTable::new();
        let root_rights: BTreeSet<Right> = [
            Right::WorldFork,
            Right::SiliconGpu0,
            Right::PromoteEvaluate,
            Right::PromoteActivate,
            Right::Delegate,
        ]
        .into_iter()
        .collect();
        let root = sessions.mint_root("rsi_root", "tenant_a", root_rights, 1000);
        let req_child: BTreeSet<Right> = [
            Right::WorldFork,
            Right::SiliconGpu0,
            Right::SiliconGpu1Prod, // NOT held by root -> must be stripped!
            Right::PromoteEvaluate,
            Right::PromoteActivate,
        ]
        .into_iter()
        .collect();
        let child = sessions.delegate(&root.session_id, req_child, 300).expect("delegate");
        assert!(!child.rights.contains(&Right::SiliconGpu1Prod), "delegation must intersect rights");
        assert_eq!(sessions.get(&root.session_id).unwrap().budget_remaining, 700);

        // 2. Whole-device GPU slice isolation: gpu0 allowed, gpu1 prod_reserved DENIED
        let slices = SlicePolicy::default();
        assert!(slices.check_slice_access(&sessions, &child.session_id, "gpu0").is_ok());
        assert!(slices.check_slice_access(&sessions, &child.session_id, "gpu1").is_err());

        // 3. World + SlotPolicyFloor + PromotionGate
        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("axon_os_wave_os2_{pid}"));
        let seed = tmp.join("seed");
        let root_dir = tmp.join("root");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&seed).unwrap();
        fs::write(seed.join("kernel.ax"), "fn f() -> i64 { 1 }\n").unwrap();
        let mut worlds = WorldManager::open(&root_dir, Some(&seed)).unwrap();

        let mut gate = PromotionGate::new(b"layer0-test-secret-key-32bytes!!");
        gate.register_slot(SlotPolicyFloor {
            slot_name: "metal_slot".into(),
            require_v1_v15: true,
            require_wrong_acc_zero: true,
            min_abba_speedup_x: 1.03,
            max_attempts_per_epoch: 2,
            protected_paths: vec!["trainbench_baseline.json".into(), "verify.rs".into()],
        });

        let w = worlds.fork(0, "wave", &child.session_id).unwrap();
        // Touching a protected baseline file MUST fail without human approval
        fs::write(w.work_dir.join("trainbench_baseline.json"), "{}").unwrap();
        let snap_bad = worlds.seal(&w.world_id, "bad").unwrap();
        let good_ev = EvalEvidence {
            v1_v15_ok: true,
            wrong_acc: 0,
            abba_speedup_x: 1.15,
            review_approved: true,
            has_human_approval: false,
            evidence_sha256: "ev_sha_1".into(),
        };
        let prot_err = gate
            .evaluate(&sessions, &child.session_id, &snap_bad, "metal_slot", &good_ev, None, 1000, 5000)
            .unwrap_err();
        assert!(prot_err.starts_with("ProtectedPathDenied"), "got: {prot_err}");

        // Rollback, make clean kernel edit, evaluate -> attempt #2 succeeds!
        worlds.rollback(&w.world_id).unwrap();
        fs::write(w.work_dir.join("kernel.ax"), "fn f() -> i64 { 2 }\n").unwrap();
        let snap_ok = worlds.seal(&w.world_id, "ok").unwrap();
        // Caller trying to weaken speedup via extra_min_speedup_x=0.5 cannot weaken floor (1.03)
        let receipt = gate
            .evaluate(&sessions, &child.session_id, &snap_ok, "metal_slot", &good_ev, Some(0.5), 1000, 5000)
            .expect("attempt 2 should issue signed receipt");

        // Attempt #3 in same epoch MUST hit per-lineage AttemptBudgetExhausted
        let bud_err = gate
            .evaluate(&sessions, &child.session_id, &snap_ok, "metal_slot", &good_ev, None, 1000, 5000)
            .unwrap_err();
        assert!(bud_err.starts_with("AttemptBudgetExhausted"), "got: {bud_err}");

        // Forged signature and expired receipt fail closed
        let mut forged = receipt.clone();
        forged.signature_hex = "00".repeat(32);
        assert!(gate
            .activate(&sessions, &child.session_id, &mut worlds, &forged, 2000)
            .unwrap_err()
            .starts_with("InvalidSignature"));
        assert!(gate
            .activate(&sessions, &child.session_id, &mut worlds, &receipt, 99999)
            .unwrap_err()
            .starts_with("ReceiptExpired"));

        // Valid atomic CAS activation -> gen_1; replaying same receipt fails closed (NonceReplayed)!
        let gen1 = gate
            .activate(&sessions, &child.session_id, &mut worlds, &receipt, 2000)
            .expect("activate gen_1");
        assert_eq!(gen1, 1);
        assert_eq!(gate.slot_epoch("metal_slot"), Some(1));
        assert!(gate
            .activate(&sessions, &child.session_id, &mut worlds, &receipt, 2001)
            .unwrap_err()
            .starts_with("NonceReplayed"));

        // Cascade revocation kills child session immediately
        assert_eq!(sessions.revoke_cascade(&root.session_id), 2);
        assert!(sessions.authorize(&child.session_id, Right::WorldFork).is_err());

        // 4. Taint-gated ACL ArtifactStore (`OS-I9`)
        let mut store = ArtifactStore::new();
        let d_clean = store.put(
            b"verified_sft_pair".to_vec(),
            ArtifactAcl { tenant: "tenant_a".into(), taint: TaintClass::Clean, attested_for_harvest: true },
        );
        let d_tainted = store.put(
            b"prompt_injected".to_vec(),
            ArtifactAcl { tenant: "tenant_a".into(), taint: TaintClass::UntrustedExternal, attested_for_harvest: true },
        );
        assert!(store.get(&d_clean, "tenant_a").is_ok());
        assert!(store.get(&d_clean, "tenant_b").unwrap_err().starts_with("AccessDenied"));
        let harvested = store.harvest_clean_digests("tenant_a");
        assert_eq!(harvested, vec![d_clean]);
        assert!(!harvested.contains(&d_tainted));

        let _ = fs::remove_dir_all(&tmp);
    }
}
