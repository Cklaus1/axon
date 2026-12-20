//! Wave P1: Mission Control — system settings, per-room budgets, provenance file listing.
use std::collections::BTreeMap;
use std::path::Path;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const MISSION_CONTROL_SCHEMA: &str = "axon.os.mission_control/1";
pub const MAX_HASH_BYTES: usize = 256 * 1024;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SystemSettings {
    pub power_profile: String,
    pub audio_volume_pct: u8,
    pub audio_muted: bool,
    pub wifi_enabled: bool,
    pub bluetooth_enabled: bool,
    pub vpn_mesh_active: bool,
    pub display_scale_pct: u16,
    pub hdr_enabled: bool,
}
impl Default for SystemSettings {
    fn default() -> Self { Self { power_profile: "balanced".into(), audio_volume_pct: 50, audio_muted: false, wifi_enabled: true, bluetooth_enabled: false, vpn_mesh_active: false, display_scale_pct: 100, hdr_enabled: false } }
}
impl SystemSettings {
    pub fn validate(&self) -> Result<(), String> {
        if !matches!(self.power_profile.as_str(), "balanced"|"performance"|"power_saver") { return Err(format!("invalid power_profile `{}`", self.power_profile)); }
        if self.audio_volume_pct > 100 { return Err("audio_volume_pct must be <= 100".into()); }
        if !(100..=300).contains(&self.display_scale_pct) { return Err("display_scale_pct must be 100..=300".into()); }
        Ok(())
    }
    /// Fail-closed: validate candidate, only then replace.
    pub fn apply_update(&mut self, next: SystemSettings) -> Result<(), String> { next.validate()?; *self = next; Ok(()) }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RoomBudget {
    pub room: String,
    pub usd_cap: f64, pub usd_used: f64,
    pub token_cap: u64, pub tokens_used: u64,
    pub wall_s_cap: u64, pub wall_s_used: u64,
    pub local_calls: u64, pub cloud_calls: u64,
}
impl RoomBudget {
    pub fn local_ratio(&self) -> f64 { let t = self.local_calls + self.cloud_calls; if t==0 {1.0} else {self.local_calls as f64 / t as f64} }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RoomBudgetLedger { pub rooms: BTreeMap<String, RoomBudget> }
impl RoomBudgetLedger {
    pub fn new() -> Self { Self::default() }
    pub fn set_budget(&mut self, room: &str, usd_cap: f64, token_cap: u64, wall_s_cap: u64) -> Result<(), String> {
        if usd_cap < 0.0 || !usd_cap.is_finite() { return Err("usd_cap must be finite and >= 0".into()); }
        let e = self.rooms.entry(room.to_string()).or_insert_with(|| RoomBudget{ room: room.to_string(), ..Default::default() });
        e.usd_cap = usd_cap; e.token_cap = token_cap; e.wall_s_cap = wall_s_cap; Ok(())
    }
    pub fn record_usage(&mut self, room: &str, usd: f64, tokens: u64, wall_s: u64, is_cloud: bool) -> Result<&RoomBudget, String> {
        if usd < 0.0 || !usd.is_finite() { return Err("usd must be finite and >= 0".into()); }
        let e = self.rooms.get_mut(room).ok_or_else(|| format!("unknown room `{room}`"))?;
        if e.usd_used + usd > e.usd_cap || e.tokens_used + tokens > e.token_cap || e.wall_s_used + wall_s > e.wall_s_cap {
            return Err("BudgetExceeded".into());
        }
        e.usd_used += usd; e.tokens_used += tokens; e.wall_s_used += wall_s;
        if is_cloud { e.cloud_calls += 1; } else { e.local_calls += 1; }
        Ok(e)
    }
    pub fn summary(&self) -> Vec<&RoomBudget> { self.rooms.values().collect() }
    pub fn get(&self, room: &str) -> Option<&RoomBudget> { self.rooms.get(room) }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProvenanceFileEntry {
    pub name: String, pub path: String, pub is_dir: bool, pub size: u64,
    pub sha256: Option<String>, pub provenance: Option<crate::human_agency::ProvenanceRecord>,
}

pub fn files_list_with_provenance(dir: &Path, provenance: &crate::human_agency::ProvenanceIndex, max_entries: usize) -> Result<Vec<ProvenanceFileEntry>, String> {
    let mut names: Vec<_> = std::fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))?.filter_map(|e| e.ok()).collect();
    names.sort_by_key(|e| e.file_name());
    let mut out = Vec::new();
    for entry in names.into_iter().take(max_entries) {
        let path = entry.path(); let name = entry.file_name().to_string_lossy().into_owned();
        let md = entry.metadata().map_err(|e| e.to_string())?;
        let is_dir = md.is_dir();
        let sha256 = if !is_dir && md.len() <= MAX_HASH_BYTES as u64 {
            std::fs::read(&path).ok().map(|b| hex(&Sha256::digest(&b)))
        } else { None };
        let prov = provenance.query_path(&path.to_string_lossy()).into_iter().next();
        out.push(ProvenanceFileEntry { name, path: path.to_string_lossy().into_owned(), is_dir, size: md.len(), sha256, provenance: prov });
    }
    Ok(out)
}
fn hex(b: &[u8]) -> String { b.iter().map(|x| format!("{x:02x}")).collect() }

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MissionControlSnapshot {
    pub schema: String, pub settings: SystemSettings, pub budgets: Vec<RoomBudget>,
    pub rooms_count: usize, pub pending_morning_diffs: usize, pub flight_events_count: usize,
    pub focus_mode: crate::human_agency::FocusMode,
}
impl MissionControlSnapshot {
    pub fn new(settings: SystemSettings, ledger: &RoomBudgetLedger, rooms_count: usize, pending_morning_diffs: usize, flight_events_count: usize, focus_mode: crate::human_agency::FocusMode) -> Self {
        Self { schema: MISSION_CONTROL_SCHEMA.into(), settings, budgets: ledger.summary().iter().map(|b| (*b).clone()).collect(), rooms_count, pending_morning_diffs, flight_events_count, focus_mode }
    }
}

pub fn render_mission_control_html() -> &'static str { include_str!("../../../os/desktop/mission_control.html") }

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn settings_validation() {
        assert!(SystemSettings::default().validate().is_ok());
        assert!(SystemSettings{ audio_volume_pct: 101, ..Default::default() }.validate().is_err());
        assert!(SystemSettings{ display_scale_pct: 99, ..Default::default() }.validate().is_err());
        assert!(SystemSettings{ display_scale_pct: 301, ..Default::default() }.validate().is_err());
        assert!(SystemSettings{ power_profile: "turbo".into(), ..Default::default() }.validate().is_err());
        let mut s = SystemSettings::default();
        assert!(s.apply_update(SystemSettings{ audio_volume_pct: 101, ..Default::default() }).is_err());
        assert_eq!(s.audio_volume_pct, 50); // fail-closed, unmutated
    }
    #[test] fn budget_fail_closed_and_ratio() {
        let mut l = RoomBudgetLedger::new();
        l.set_budget("r1", 10.0, 1000, 100).unwrap();
        l.record_usage("r1", 4.0, 100, 10, false).unwrap();
        l.record_usage("r1", 1.0, 100, 10, true).unwrap();
        assert!(l.record_usage("r1", 6.0, 1, 1, false).is_err()); // 5+6>10
        assert!(l.record_usage("r1", 1.0, 900, 1, false).is_err()); // tokens
        let b = l.get("r1").unwrap();
        assert_eq!((b.usd_used, b.tokens_used, b.local_calls, b.cloud_calls), (5.0, 200, 1, 1));
        assert_eq!(b.local_ratio(), 0.5);
        assert_eq!(l.summary().len(), 1);
    }
    #[test] fn files_provenance() {
        let dir = std::env::temp_dir().join(format!("mc_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir); std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("a.txt"), b"hello").unwrap();
        let mut idx = crate::human_agency::ProvenanceIndex::new();
        idx.record(crate::human_agency::ProvenanceRecord{ path: dir.join("a.txt").to_string_lossy().into_owned(), agent_id: "agent-1".into(), goal_id: "g1".into(), world_id: "w1".into(), merkle_sha256: String::new(), ts_ms: 1 });
        let entries = files_list_with_provenance(&dir, &idx, 10).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].sha256.as_deref(), Some("2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"));
        assert_eq!(entries[0].provenance.as_ref().unwrap().agent_id, "agent-1");
        let _ = std::fs::remove_dir_all(&dir);
    }
    #[test] fn snapshot_serializes() {
        let mut l = RoomBudgetLedger::new(); l.set_budget("r", 1.0, 10, 10).unwrap();
        let s = MissionControlSnapshot::new(SystemSettings::default(), &l, 1, 2, 3, crate::human_agency::FocusMode::CoPilot);
        let v = serde_json::to_string(&s).unwrap();
        assert!(v.contains(MISSION_CONTROL_SCHEMA));
        let back: MissionControlSnapshot = serde_json::from_str(&v).unwrap();
        assert_eq!(back, s);
    }
    #[test] fn html_renders() {
        let h = render_mission_control_html();
        for needle in ["Mission Control", "System Settings", "Budget", "Morning Diff", "File Explorer", "Panic", "Kill-Switch"] {
            assert!(h.contains(needle), "missing {needle}");
        }
        assert!(!h.contains("http://") && !h.contains("https://"), "zero-CDN");
    }
}
