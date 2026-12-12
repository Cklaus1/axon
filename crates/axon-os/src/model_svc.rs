//! Phase 2 (`axond` v0.2) — Tenant/Taint-Partitioned KV-Prefix Registry & Shadow-Slot Model Gate
//! (`docs/AXON_OS_AI_RSI_SPEC.md` §3.4, `OS-I9`).

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::promote::{Right, SessionTable, TaintClass};

// ============================================================================
// 1. Tenant/Lineage/Taint/Revision-Partitioned KV-Prefix Registry (`OS-I9`)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct KvScopeKey {
    pub security_domain: String,
    pub lineage_root: String,
    pub taint: TaintClass,
    pub model_rev: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KvPinRecord {
    pub kv_id: String,
    pub scope: KvScopeKey,
    pub prefix_sha256: String,
    pub token_count: usize,
    pub expires_at_ms: u64,
}

#[derive(Default)]
pub struct KvPrefixRegistry {
    pins: HashMap<(KvScopeKey, String), KvPinRecord>,
    seq: u64,
}

impl KvPrefixRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn hash_tokens(prefix_tokens: &[u32]) -> String {
        let mut h = Sha256::new();
        h.update((prefix_tokens.len() as u64).to_le_bytes());
        for &tok in prefix_tokens {
            h.update(tok.to_le_bytes());
        }
        let d = h.finalize();
        let mut out = String::with_capacity(d.len() * 2);
        for b in d {
            use std::fmt::Write as _;
            let _ = write!(&mut out, "{b:02x}");
        }
        out
    }

    /// Pin a KV prefix strictly within `scope` (`security_domain × lineage_root × taint × model_rev`).
    pub fn pin(
        &mut self,
        scope: KvScopeKey,
        prefix_tokens: &[u32],
        now_ms: u64,
        ttl_ms: u64,
    ) -> KvPinRecord {
        self.seq = self.seq.saturating_add(1);
        let prefix_sha256 = Self::hash_tokens(prefix_tokens);
        let rec = KvPinRecord {
            kv_id: format!("kv_{}_{}", self.seq, &prefix_sha256[..12]),
            scope: scope.clone(),
            prefix_sha256: prefix_sha256.clone(),
            token_count: prefix_tokens.len(),
            expires_at_ms: now_ms.saturating_add(ttl_ms),
        };
        if self.pins.len() >= 1024 {
            self.pins.retain(|_, v| now_ms <= v.expires_at_ms);
        }
        self.pins.insert((scope, prefix_sha256), rec.clone());
        rec
    }

    /// Lookup a pinned KV prefix ONLY when `(scope, prefix_sha256)` matches identically and is unexpired.
    pub fn lookup(
        &self,
        scope: &KvScopeKey,
        prefix_tokens: &[u32],
        now_ms: u64,
    ) -> Option<&KvPinRecord> {
        let prefix_sha256 = Self::hash_tokens(prefix_tokens);
        let rec = self.pins.get(&(scope.clone(), prefix_sha256))?;
        if now_ms <= rec.expires_at_ms {
            Some(rec)
        } else {
            None
        }
    }
}

// ============================================================================
// 2. Shadow-Slot Model Registry (`model.shadow_attach`, `Right::ShadowObserve`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShadowSlotState {
    Shadowing,
    Promoted,
    RolledBack,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShadowSlotRecord {
    pub slot_name: String,
    pub owner_tenant: String,
    pub candidate_model_id: String,
    pub state: ShadowSlotState,
    pub min_samples: usize,
    pub max_diff: f64,
    pub matched_samples: usize,
    pub max_observed_diff: f64,
    pub rollbacks: usize,
}

#[derive(Default)]
pub struct ShadowSlotRegistry {
    slots: HashMap<String, ShadowSlotRecord>,
}

impl ShadowSlotRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Attach a shadow candidate model to `slot_name`; requires dedicated `Right::ShadowObserve`.
    pub fn attach(
        &mut self,
        sessions: &SessionTable,
        session_id: &str,
        slot_name: &str,
        candidate_model_id: &str,
        min_samples: usize,
        max_diff: f64,
    ) -> Result<ShadowSlotRecord, String> {
        let sess = sessions.authorize(session_id, Right::ShadowObserve)?;
        if !max_diff.is_finite() || max_diff < 0.0 {
            return Err("ShadowSlotRegistry: max_diff must be finite and non-negative".into());
        }
        if let Some(existing) = self.slots.get(slot_name) {
            if existing.owner_tenant != sess.tenant {
                return Err(format!(
                    "ShadowSlotRegistry: slot `{slot_name}` is owned by another tenant"
                ));
            }
        }
        let rec = ShadowSlotRecord {
            slot_name: slot_name.to_string(),
            owner_tenant: sess.tenant.clone(),
            candidate_model_id: candidate_model_id.to_string(),
            state: ShadowSlotState::Shadowing,
            min_samples: min_samples.max(1),
            max_diff,
            matched_samples: 0,
            max_observed_diff: 0.0,
            rollbacks: 0,
        };
        self.slots.insert(slot_name.to_string(), rec.clone());
        Ok(rec)
    }

    /// Record a live shadow comparison error; requires `Right::ShadowObserve` and tenant ownership.
    /// Promotes after `min_samples` clean matches or immediately transitions to `RolledBack` on
    /// any drift or non-finite value.
    pub fn record_shadow_sample(
        &mut self,
        sessions: &SessionTable,
        session_id: &str,
        slot_name: &str,
        observed_diff: f64,
    ) -> Result<ShadowSlotRecord, String> {
        let sess = sessions.authorize(session_id, Right::ShadowObserve)?;
        let rec = self
            .slots
            .get_mut(slot_name)
            .ok_or_else(|| format!("unknown shadow slot `{slot_name}`"))?;
        if rec.owner_tenant != sess.tenant {
            return Err(format!(
                "ShadowSlotRegistry: tenant `{}` cannot mutate slot `{slot_name}`",
                sess.tenant
            ));
        }
        if rec.state == ShadowSlotState::RolledBack {
            return Ok(rec.clone());
        }
        if !observed_diff.is_finite() || observed_diff < 0.0 || observed_diff > rec.max_diff {
            rec.state = ShadowSlotState::RolledBack;
            rec.rollbacks = rec.rollbacks.saturating_add(1);
            if observed_diff.is_finite() && observed_diff > rec.max_observed_diff {
                rec.max_observed_diff = observed_diff;
            }
            return Ok(rec.clone());
        }
        if observed_diff > rec.max_observed_diff {
            rec.max_observed_diff = observed_diff;
        }
        rec.matched_samples = rec.matched_samples.saturating_add(1);
        if rec.state == ShadowSlotState::Shadowing && rec.matched_samples >= rec.min_samples {
            rec.state = ShadowSlotState::Promoted;
        }
        Ok(rec.clone())
    }

    pub fn get(&self, slot_name: &str) -> Option<&ShadowSlotRecord> {
        self.slots.get(slot_name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn test_wave_os5_kv_prefix_isolation_and_shadow_slot_gate() {
        // 1. KV-prefix isolation across security_domain, taint, model_rev, and TTL expiry
        let mut kv = KvPrefixRegistry::new();
        let scope_a = KvScopeKey {
            security_domain: "tenant_a".into(),
            lineage_root: "rsi_1".into(),
            taint: TaintClass::Clean,
            model_rev: "rev_1".into(),
        };
        let tokens = vec![101u32, 202, 303, 404];
        let pin = kv.pin(scope_a.clone(), &tokens, 1000, 5000);
        assert_eq!(pin.token_count, 4);

        assert!(kv.lookup(&scope_a, &tokens, 3000).is_some(), "same scope unexpired must hit");
        assert!(kv.lookup(&scope_a, &tokens, 7000).is_none(), "expired TTL must miss");

        let scope_other_tenant = KvScopeKey {
            security_domain: "tenant_b".into(),
            ..scope_a.clone()
        };
        assert!(
            kv.lookup(&scope_other_tenant, &tokens, 3000).is_none(),
            "cross-tenant KV lookup MUST miss"
        );

        let scope_tainted = KvScopeKey {
            taint: TaintClass::UntrustedExternal,
            ..scope_a.clone()
        };
        assert!(
            kv.lookup(&scope_tainted, &tokens, 3000).is_none(),
            "cross-taint KV lookup MUST miss"
        );

        // 2. ShadowSlotRegistry requires Right::ShadowObserve, promotes, and rolls back on drift
        let mut sessions = SessionTable::new();
        let no_shadow = sessions.mint_root("rsi_1", "tenant_a", BTreeSet::from([Right::WorldFork]), 100);
        let with_shadow = sessions.mint_root(
            "rsi_1",
            "tenant_a",
            BTreeSet::from([Right::ShadowObserve]),
            100,
        );

        let other_tenant_shadow = sessions.mint_root(
            "rsi_2",
            "tenant_b",
            BTreeSet::from([Right::ShadowObserve]),
            100,
        );

        let mut shadows = ShadowSlotRegistry::new();
        assert!(shadows
            .attach(&sessions, &no_shadow.session_id, "reviewer_head", "cand_v2", 3, 1e-6)
            .is_err());

        let s0 = shadows
            .attach(&sessions, &with_shadow.session_id, "reviewer_head", "cand_v2", 3, 1e-6)
            .expect("attach with Right::ShadowObserve");
        assert_eq!(s0.state, ShadowSlotState::Shadowing);

        // Cross-tenant hijack/sample MUST fail closed
        assert!(shadows
            .attach(&sessions, &other_tenant_shadow.session_id, "reviewer_head", "evil", 1, 1.0)
            .is_err());
        assert!(shadows
            .record_shadow_sample(&sessions, &other_tenant_shadow.session_id, "reviewer_head", 0.0)
            .is_err());

        assert_eq!(
            shadows
                .record_shadow_sample(&sessions, &with_shadow.session_id, "reviewer_head", 1e-8)
                .unwrap()
                .state,
            ShadowSlotState::Shadowing
        );
        assert_eq!(
            shadows
                .record_shadow_sample(&sessions, &with_shadow.session_id, "reviewer_head", 2e-8)
                .unwrap()
                .state,
            ShadowSlotState::Shadowing
        );
        assert_eq!(
            shadows
                .record_shadow_sample(&sessions, &with_shadow.session_id, "reviewer_head", 3e-8)
                .unwrap()
                .state,
            ShadowSlotState::Promoted
        );

        // Injected drift triggers immediate rollback
        let rb = shadows
            .record_shadow_sample(&sessions, &with_shadow.session_id, "reviewer_head", 0.05)
            .unwrap();
        assert_eq!(rb.state, ShadowSlotState::RolledBack);
        assert_eq!(rb.rollbacks, 1);
    }
}
