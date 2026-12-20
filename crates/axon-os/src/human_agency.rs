use serde::{Deserialize, Serialize};
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FocusMode { DeepWork, CoPilot, OvernightAutopilot }
impl FocusMode {
    pub fn parse(s: &str) -> Option<Self> { match s { "deep_work" => Some(Self::DeepWork), "co_pilot" => Some(Self::CoPilot), "autopilot" | "overnight_autopilot" => Some(Self::OvernightAutopilot), _ => None } }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RiskTier { Tier0ReadSpeculative, Tier1ReversibleLocal, Tier2ExternalIrreversible }
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgencyAction { AutoRun, BatchMorningDiff, RequireExplicitApproval }
/// OS-HUMAN-1: tier0 always auto; tier1 auto if approved else batch; tier2 auto if approved else require.
pub fn agency_decision(tier: RiskTier, human_approved: bool) -> AgencyAction {
    match tier { RiskTier::Tier0ReadSpeculative => AgencyAction::AutoRun, RiskTier::Tier1ReversibleLocal => if human_approved { AgencyAction::AutoRun } else { AgencyAction::BatchMorningDiff }, RiskTier::Tier2ExternalIrreversible => if human_approved { AgencyAction::AutoRun } else { AgencyAction::RequireExplicitApproval } }
}
/// OS-HUMAN-2: DeepWork requires approval for tier>=1; CoPilot batches tier1; Autopilot auto-runs tier<=1, tier2 requires approval.
pub fn agency_decision_for_focus(mode: FocusMode, tier: RiskTier, human_approved: bool) -> AgencyAction {
    match mode {
        FocusMode::DeepWork => if tier == RiskTier::Tier0ReadSpeculative { AgencyAction::AutoRun } else if human_approved { AgencyAction::AutoRun } else { AgencyAction::RequireExplicitApproval },
        FocusMode::CoPilot => agency_decision(tier, human_approved),
        FocusMode::OvernightAutopilot => match tier { RiskTier::Tier2ExternalIrreversible => if human_approved { AgencyAction::AutoRun } else { AgencyAction::RequireExplicitApproval }, _ => AgencyAction::AutoRun },
    }
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProvenanceRecord { pub path: String, pub agent_id: String, pub goal_id: String, pub world_id: String, pub merkle_sha256: String, pub ts_ms: u64 }
#[derive(Default)]
pub struct ProvenanceIndex { records: Vec<ProvenanceRecord> }
impl ProvenanceIndex {
    pub fn new() -> Self { Self::default() }
    pub fn record(&mut self, r: ProvenanceRecord) { self.records.push(r); }
    pub fn all_records(&self) -> &[ProvenanceRecord] { &self.records }
    pub fn query_path(&self, path: &str) -> Vec<ProvenanceRecord> { self.records.iter().filter(|r| r.path == path).cloned().collect() }
}
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ThermalTelemetry { pub on_ac_power: bool, pub battery_pct: u8, pub max_temp_c: f64, pub p0_active: bool }
/// OS-THERM-1
pub fn evaluate_thermal_rsi_gate(t: &ThermalTelemetry) -> (bool, String) {
    if t.p0_active { return (false, "thermal gate: P0 active".into()); }
    if t.max_temp_c > 78.0 { return (false, "thermal gate: temperature above 78.0C".into()); }
    if !t.on_ac_power && t.battery_pct < 80 { return (false, "thermal gate: on battery below 80%".into()); }
    (true, "thermal gate: ok".into())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_wave_f1_human_agency_focus_provenance_and_thermal_gate() {
        assert_eq!(agency_decision(RiskTier::Tier0ReadSpeculative, false), AgencyAction::AutoRun);
        assert_eq!(agency_decision(RiskTier::Tier1ReversibleLocal, false), AgencyAction::BatchMorningDiff);
        assert_eq!(agency_decision(RiskTier::Tier2ExternalIrreversible, false), AgencyAction::RequireExplicitApproval);
        assert_eq!(agency_decision_for_focus(FocusMode::DeepWork, RiskTier::Tier1ReversibleLocal, false), AgencyAction::RequireExplicitApproval);
        assert_eq!(agency_decision_for_focus(FocusMode::OvernightAutopilot, RiskTier::Tier1ReversibleLocal, false), AgencyAction::AutoRun);
        let mut idx = ProvenanceIndex::new();
        idx.record(ProvenanceRecord { path: "a.ax".into(), agent_id: "a1".into(), goal_id: "g1".into(), world_id: "w1".into(), merkle_sha256: "abc".into(), ts_ms: 1 });
        assert_eq!(idx.query_path("a.ax").len(), 1);
        assert!(idx.query_path("b.ax").is_empty());
        assert!(evaluate_thermal_rsi_gate(&ThermalTelemetry { on_ac_power: true, battery_pct: 10, max_temp_c: 70.0, p0_active: false }).0);
        assert!(evaluate_thermal_rsi_gate(&ThermalTelemetry { on_ac_power: false, battery_pct: 80, max_temp_c: 78.0, p0_active: false }).0);
        assert!(!evaluate_thermal_rsi_gate(&ThermalTelemetry { on_ac_power: false, battery_pct: 79, max_temp_c: 70.0, p0_active: false }).0);
        assert!(!evaluate_thermal_rsi_gate(&ThermalTelemetry { on_ac_power: true, battery_pct: 100, max_temp_c: 78.1, p0_active: false }).0);
        assert!(!evaluate_thermal_rsi_gate(&ThermalTelemetry { on_ac_power: true, battery_pct: 100, max_temp_c: 70.0, p0_active: true }).0);
    }
}
