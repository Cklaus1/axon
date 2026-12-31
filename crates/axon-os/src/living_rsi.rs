//! Wave L7 (Option D) — "Living OS Dogfood Loop": Safe Shadow-Mode Idle Desktop RSI Daemon.
//!
//! Runs strictly in shadow mode when the machine is idle, cool (`<= 78.0°C`), on AC power,
//! unpaused, and strictly pinned to `gpu0` or `cpu` (hard-denying secondary production GPU).
//! Verified wins (`WrongAcc == 0` AND ABBA speedup `>= 5.0%`) are staged strictly as
//! human-approved `MorningDiffCard`s — active Slot A is NEVER mutated without human approval.

use serde::{Deserialize, Serialize};

use crate::axond::{now_epoch_ms, AxondState};
use crate::desktop_rsi::{MorningDiffCard, MORNING_DIFF_SCHEMA};

pub const LIVING_RSI_SCHEMA: &str = "axon.os.living_rsi/1";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShadowIdlePolicy {
    pub max_temp_c: f64,
    pub require_ac_power: bool,
    pub min_idle_secs: u64,
    pub shadow_only: bool,
    pub min_abba_speedup_pct: f64,
}

impl Default for ShadowIdlePolicy {
    fn default() -> Self {
        Self {
            max_temp_c: 78.0,
            require_ac_power: true,
            min_idle_secs: 300,
            shadow_only: true,
            min_abba_speedup_pct: 5.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShadowCycleReceipt {
    pub schema: String,
    pub staged: bool,
    pub shadow_only: bool,
    pub diff_id: String,
    pub world_id: String,
    pub snapshot_id: String,
    pub base_gen: u64,
    pub target_device: String,
    pub wrong_acc: u64,
    pub abba_speedup_pct: f64,
}

/// Fail-closed hardware/power/idle/device guard before launching any shadow RSI work.
pub fn evaluate_idle_guard(
    policy: &ShadowIdlePolicy,
    temp_c: f64,
    on_ac_power: bool,
    idle_secs: u64,
    rsi_paused: bool,
    target_device: &str,
) -> Result<(), String> {
    if !policy.shadow_only {
        return Err("LivingRsiDenied: active-slot auto-mutation forbidden; shadow_only must be true".into());
    }
    if rsi_paused {
        return Err("LivingRsiDenied: desktop RSI is paused by user".into());
    }
    if !temp_c.is_finite() || temp_c > policy.max_temp_c {
        return Err(format!(
            "LivingRsiDenied: thermal ceiling exceeded ({temp_c:.1}C > {:.1}C)",
            policy.max_temp_c
        ));
    }
    if policy.require_ac_power && !on_ac_power {
        return Err("LivingRsiDenied: running on battery (AC power required for idle RSI)".into());
    }
    if idle_secs < policy.min_idle_secs {
        return Err(format!(
            "LivingRsiDenied: workstation active (idle={idle_secs}s < {}s)",
            policy.min_idle_secs
        ));
    }
    if target_device != "gpu0" && target_device != "cpu" {
        return Err(format!(
            "LivingRsiDenied: target device `{target_device}` forbidden (strictly `gpu0` or `cpu` only)"
        ));
    }
    Ok(())
}

/// Execute one shadow-mode idle RSI cycle:
/// 1) Enforce active session + `evaluate_idle_guard`,
/// 2) Enforce `wrong_acc == 0` and `abba_speedup_pct >= policy.min_abba_speedup_pct`,
/// 3) Fork a speculative World, seal a snapshot, and stage a `MorningDiffCard` for human approval.
#[allow(clippy::too_many_arguments)]
pub fn run_shadow_cycle(
    state: &mut AxondState,
    sid: &str,
    policy: &ShadowIdlePolicy,
    temp_c: f64,
    on_ac_power: bool,
    idle_secs: u64,
    target_device: &str,
    title: &str,
    wrong_acc: u64,
    abba_speedup_pct: f64,
) -> Result<ShadowCycleReceipt, String> {
    let sess = state.require_active_session(sid)?;
    let caller_lineage = sess.lineage_root.clone();
    evaluate_idle_guard(
        policy,
        temp_c,
        on_ac_power,
        idle_secs,
        state.desktop_rsi.is_paused(),
        target_device,
    )?;
    if title.trim().is_empty() {
        return Err("LivingRsiDenied: empty candidate title".into());
    }
    if wrong_acc != 0 {
        return Err(format!(
            "LivingRsiDenied: differential correctness failed (WrongAcc={wrong_acc} != 0)"
        ));
    }
    if !abba_speedup_pct.is_finite() || abba_speedup_pct < policy.min_abba_speedup_pct {
        return Err(format!(
            "LivingRsiDenied: ABBA speedup below gate ({abba_speedup_pct:.2}% < {:.2}%)",
            policy.min_abba_speedup_pct
        ));
    }

    let base_gen = state.worlds.current_gen();
    let handle = state.worlds.fork(base_gen, title, sid)?;
    let snap = state.worlds.seal(&handle.world_id, title)?;

    let adjudicator_lineage = if caller_lineage == "axond_adjudicator_living_rsi" {
        "axond_adjudicator_living_rsi_alt".to_string()
    } else {
        "axond_adjudicator_living_rsi".to_string()
    };
    let diff_id = format!("shadow-{}-{}", handle.world_id, now_epoch_ms());
    let card = MorningDiffCard {
        schema: MORNING_DIFF_SCHEMA.into(),
        diff_id: diff_id.clone(),
        item_id: format!("shadow_item_{base_gen}_{}", handle.world_id),
        label: title.to_string(),
        summary: format!(
            "Shadow idle RSI verified on `{target_device}` (WrongAcc=0, ABBA +{abba_speedup_pct:.1}%)"
        ),
        base_gen,
        world_id: handle.world_id.clone(),
        snapshot_id: snap.snapshot_id.clone(),
        merkle_sha256: snap.merkle_sha256,
        abba_speedup_x: 1.0 + (abba_speedup_pct / 100.0),
        adjudicator_lineage,
        decision_id: format!("dec-shadow-{}", handle.world_id),
        status: "pending".into(),
    };
    let staged = state.desktop_rsi.stage_morning_diff(card);

    Ok(ShadowCycleReceipt {
        schema: LIVING_RSI_SCHEMA.into(),
        staged: true,
        shadow_only: true,
        diff_id: staged.diff_id,
        world_id: handle.world_id,
        snapshot_id: snap.snapshot_id,
        base_gen,
        target_device: target_device.to_string(),
        wrong_acc: 0,
        abba_speedup_pct,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::desktop_rsi::approve_morning_diff;

    fn test_state(tag: &str) -> (std::path::PathBuf, AxondState, String) {
        let dir = std::env::temp_dir().join(format!(
            "axon-living-rsi-{tag}-{}-{}",
            std::process::id(),
            now_epoch_ms()
        ));
        let seed = dir.join("seed");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&seed).unwrap();
        std::fs::write(seed.join("app.ax"), "fn main() -> i64 { 0 }\n").unwrap();
        let mut st = AxondState::new_for_root(&dir, Some(&seed)).unwrap();
        let sid = st.session_for_peer_uid(unsafe { libc::geteuid() });
        (dir, st, sid)
    }

    #[test]
    fn test_idle_guard_enforces_thermal_battery_pause_idle_and_device() {
        let pol = ShadowIdlePolicy::default();
        assert!(evaluate_idle_guard(&pol, 82.0, true, 600, false, "gpu0").is_err());
        assert!(evaluate_idle_guard(&pol, f64::NAN, true, 600, false, "gpu0").is_err());
        assert!(evaluate_idle_guard(&pol, 62.0, false, 600, false, "gpu0").is_err());
        assert!(evaluate_idle_guard(&pol, 62.0, true, 600, true, "gpu0").is_err());
        assert!(evaluate_idle_guard(&pol, 62.0, true, 120, false, "gpu0").is_err());
        assert!(evaluate_idle_guard(&pol, 62.0, true, 600, false, "gpu1").is_err());
        assert!(evaluate_idle_guard(&pol, 62.0, true, 600, false, "gpu0").is_ok());
        assert!(evaluate_idle_guard(&pol, 62.0, true, 600, false, "cpu").is_ok());
    }

    #[test]
    fn test_shadow_cycle_rejects_wrong_acc_and_low_speedup() {
        let (dir, mut st, sid) = test_state("reject");
        let pol = ShadowIdlePolicy::default();
        assert!(run_shadow_cycle(&mut st, &sid, &pol, 60.0, true, 400, "gpu0", "opt cat", 1, 15.0).is_err());
        assert!(run_shadow_cycle(&mut st, &sid, &pol, 60.0, true, 400, "gpu0", "opt cat", 0, 2.5).is_err());
        assert!(run_shadow_cycle(&mut st, &sid, &pol, 60.0, true, 400, "gpu0", "opt cat", 0, f64::NAN).is_err());
        assert_eq!(st.desktop_rsi.pending_diffs_count(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_shadow_cycle_stages_morning_diff_and_promotes_only_after_human_approval() {
        let (dir, mut st, sid) = test_state("approve");
        let pol = ShadowIdlePolicy::default();
        let gen_before = st.worlds.current_gen();
        let rec = run_shadow_cycle(
            &mut st,
            &sid,
            &pol,
            58.5,
            true,
            900,
            "gpu0",
            "Vectorize axon_grep inner loop",
            0,
            18.4,
        )
        .unwrap();
        assert!(rec.staged && rec.shadow_only);
        // Active generation MUST NOT change before explicit human approval.
        assert_eq!(st.worlds.current_gen(), gen_before);
        assert_eq!(st.desktop_rsi.pending_diffs_count(), 1);

        // Explicit human approval promotes generation atomically via CAS.
        let promoted = approve_morning_diff(&mut st, &sid, &rec.diff_id).unwrap();
        assert_eq!(promoted["approved"], true);
        assert_eq!(st.worlds.current_gen(), gen_before + 1);
        assert_eq!(st.desktop_rsi.pending_diffs_count(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
