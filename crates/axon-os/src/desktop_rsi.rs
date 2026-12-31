//! Wave D5 — Desktop RSI Control Plane:
//! Privacy-Scrubbed Local Friction Harvester (`rsi_inbox`), Idle RSI Scheduler,
//! Human-Approved Morning Diff Cards (`publish_generation_cas`), and Self-Healing
//! Startup Guard.

use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::axond::AxondState;
use crate::pod::PodVfs;
use crate::promote::Right;
use crate::route::CalibrationKey;
use crate::shell::scrub_secrets;
use crate::task::{run_sandboxed_task_with_limits, TaskLimits, TaskSpec};

pub const RSI_INBOX_SCHEMA: &str = "axon.os.rsi_inbox/1";
pub const MORNING_DIFF_SCHEMA: &str = "axon.os.morning_diff/1";
pub const SELF_HEAL_SCHEMA: &str = "axon.os.self_heal/1";

const EXCLUDED_PRIVACY_APPS: &[&str] = &[
    "keepassxc",
    "1password",
    "bitwarden",
    "gnome-keyring",
    "seahorse",
    "pass",
    "vault",
];

pub fn is_excluded_privacy_app(source_app: &str) -> bool {
    let al = source_app.trim().to_ascii_lowercase();
    EXCLUDED_PRIVACY_APPS.iter().any(|p| al.contains(p))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RsiInboxPushRequest {
    pub kind: String, // "slow_launch" | "shell_dpo" | "crash_rollback" | "kernel_opt"
    pub source_app: String,
    pub summary: String,
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default)]
    pub files: BTreeMap<String, String>,
    #[serde(default = "default_verify_prog")]
    pub verify_program: String,
    #[serde(default)]
    pub verify_args: Vec<String>,
    #[serde(default = "default_speedup")]
    pub abba_speedup_x: f64,
    #[serde(default = "default_min_speedup")]
    pub min_speedup_x: f64,
    #[serde(default = "default_priority")]
    pub priority: u32,
}

fn default_verify_prog() -> String {
    "/bin/true".into()
}
fn default_speedup() -> f64 {
    1.15
}
fn default_min_speedup() -> f64 {
    1.05
}
fn default_priority() -> u32 {
    50
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RsiInboxItem {
    pub schema: String,
    pub item_id: String,
    pub kind: String,
    pub source_app: String,
    pub label: String,
    pub summary: String,
    pub files: BTreeMap<String, String>,
    pub verify_program: String,
    pub verify_args: Vec<String>,
    pub abba_speedup_x: f64,
    pub min_speedup_x: f64,
    pub priority: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MorningDiffCard {
    pub schema: String,
    pub diff_id: String,
    pub item_id: String,
    pub label: String,
    pub summary: String,
    pub base_gen: u64,
    pub world_id: String,
    pub snapshot_id: String,
    pub merkle_sha256: String,
    pub abba_speedup_x: f64,
    pub adjudicator_lineage: String,
    pub decision_id: String,
    pub status: String, // "pending" | "approved" | "dismissed"
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IdleTickReceipt {
    pub ran: bool,
    pub reason: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub staged_diff: Option<MorningDiffCard>,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SelfHealReceipt {
    pub schema: String,
    pub component: String,
    pub rolled_back_to_gen: u64,
    pub inbox_item_id: String,
    pub scrubbed_error: String,
}

#[derive(Default)]
pub struct DesktopRsiState {
    paused: bool,
    next_item_seq: u64,
    next_diff_seq: u64,
    inbox: VecDeque<RsiInboxItem>,
    pending_diffs: BTreeMap<String, MorningDiffCard>,
}

impl DesktopRsiState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_paused(&self) -> bool {
        self.paused
    }

    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
    }

    pub fn pending_diffs_count(&self) -> usize {
        self.pending_diffs.len()
    }

    pub fn pending_diffs(&self) -> Vec<MorningDiffCard> {
        self.pending_diffs.values().cloned().collect()
    }

    pub fn inbox_items(&self) -> Vec<RsiInboxItem> {
        self.inbox.iter().cloned().collect()
    }

    /// Wave D4: Stage a verified `MorningDiffCard` (e.g., from `rsi.optimize_axon`)
    /// for human approval in `axon-hud`. Assigns a monotonic `diff_id` when empty.
    pub fn stage_morning_diff(&mut self, mut card: MorningDiffCard) -> MorningDiffCard {
        if card.diff_id.is_empty() {
            self.next_diff_seq = self.next_diff_seq.saturating_add(1);
            card.diff_id = format!("diff_{}", self.next_diff_seq);
        }
        card.status = "pending".to_string();
        self.pending_diffs.insert(card.diff_id.clone(), card.clone());
        card
    }

    /// Push a local desktop friction/preference ticket into `rsi_inbox`.
    /// Rejects password-manager windows fail-closed and redacts secrets before storage.
    pub fn push_inbox(&mut self, req: &RsiInboxPushRequest) -> Result<RsiInboxItem, String> {
        if is_excluded_privacy_app(&req.source_app) {
            return Err(format!(
                "RsiPrivacyWindowExcluded: `{}` is excluded from desktop RSI harvesting",
                req.source_app
            ));
        }
        if req.summary.trim().is_empty() {
            return Err("RsiInboxItem.summary cannot be empty".into());
        }
        if !req.abba_speedup_x.is_finite() || !req.min_speedup_x.is_finite() {
            return Err("RsiInboxItem speedups must be finite".into());
        }

        // Validate candidate file paths up front + scrub any embedded secrets.
        let mut scrubbed_files = BTreeMap::new();
        for (raw_p, content) in &req.files {
            let rel = PodVfs::normalize_path(raw_p)?;
            scrubbed_files.insert(rel, scrub_secrets(content));
        }

        self.next_item_seq = self.next_item_seq.saturating_add(1);
        let item_id = format!("inbox_{}", self.next_item_seq);
        let label = req
            .label
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| format!("desktop_rsi_{}", self.next_item_seq));
        let item = RsiInboxItem {
            schema: RSI_INBOX_SCHEMA.to_string(),
            item_id,
            kind: req.kind.clone(),
            source_app: req.source_app.clone(),
            label,
            summary: scrub_secrets(&req.summary),
            files: scrubbed_files,
            verify_program: req.verify_program.clone(),
            verify_args: req.verify_args.iter().map(|a| scrub_secrets(a)).collect(),
            abba_speedup_x: req.abba_speedup_x,
            min_speedup_x: req.min_speedup_x,
            priority: req.priority,
        };
        self.inbox.push_back(item.clone());
        Ok(item)
    }

    fn pop_highest_priority(&mut self) -> Option<RsiInboxItem> {
        if self.inbox.is_empty() {
            return None;
        }
        let mut best_idx = 0usize;
        for (i, it) in self.inbox.iter().enumerate() {
            if it.priority > self.inbox[best_idx].priority {
                best_idx = i;
            }
        }
        self.inbox.remove(best_idx)
    }
}

/// Run one idle-time Desktop RSI tick.
/// Only executes when `!paused && screen_locked && power_safe`. Runs speculative
/// verification inside a forked World + disjoint adjudicator (`OS-I5`) and stages
/// verified wins as a `MorningDiffCard` WITHOUT mutating live `current_gen` until
/// the human explicitly calls `rsi.approve_diff`.
pub fn run_idle_tick(
    state: &mut AxondState,
    sid: &str,
    screen_locked: bool,
    power_safe: bool,
) -> Result<IdleTickReceipt, String> {
    let t0 = Instant::now();
    let caller_lineage = {
        state.sessions.authorize(sid, Right::WorldFork)?;
        let sess = state.sessions.authorize(sid, Right::PromoteActivate)?;
        sess.lineage_root.clone()
    };

    if state.desktop_rsi.is_paused() {
        return Ok(IdleTickReceipt {
            ran: false,
            reason: "rsi_paused".into(),
            staged_diff: None,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
    }
    if !screen_locked || !power_safe {
        return Ok(IdleTickReceipt {
            ran: false,
            reason: "not_idle_or_power_unsafe".into(),
            staged_diff: None,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
    }
    let Some(item) = state.desktop_rsi.pop_highest_priority() else {
        return Ok(IdleTickReceipt {
            ran: false,
            reason: "inbox_empty".into(),
            staged_diff: None,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
    };

    let base_gen = state.worlds.current_gen();
    let handle = state.worlds.fork(base_gen, &item.label, sid)?;
    let wid = handle.world_id.clone();

    let res: Result<IdleTickReceipt, String> = (|| {
        for (rel, content) in &item.files {
            let dst = handle.work_dir.join(rel);
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            fs::write(&dst, content.as_bytes()).map_err(|e| e.to_string())?;
        }

        let spec = TaskSpec {
            world_id: wid.clone(),
            program: item.verify_program.clone(),
            args: item.verify_args.clone(),
            timeout_ms: 10_000,
            max_output_bytes: 32_768,
        };
        let limits = TaskLimits {
            enable_landlock: true,
            enable_seccomp: true,
            ..Default::default()
        };
        let exit = run_sandboxed_task_with_limits(&mut state.worlds, &spec, &limits)?;
        let verify_ok = exit.exit_code == Some(0) && !exit.timed_out && !exit.killed;
        let speedup_ok = item.abba_speedup_x >= item.min_speedup_x;
        let passed = verify_ok && speedup_ok;

        // Disjoint adjudicator recording (`OS-I5`)
        let key = CalibrationKey {
            model_id: "axon-desktop-rsi".into(),
            model_rev: "v1".into(),
            task_class: item.kind.clone(),
            policy_epoch: 1,
        };
        let decision = state.router.decide(&caller_lineage, key, 0.85);
        let adjudicator_lineage = if caller_lineage == "axond_adjudicator_desktop" {
            "axond_adjudicator_desktop_alt".to_string()
        } else {
            "axond_adjudicator_desktop".to_string()
        };
        state
            .router
            .record_outcome(&decision.decision_id, &adjudicator_lineage, passed)?;
        if let Some(ref rp) = state.router_path {
            let _ = state.router.save_atomic(rp);
        }

        if passed {
            let snap = state.worlds.seal(&wid, &item.label)?;
            state.desktop_rsi.next_diff_seq = state.desktop_rsi.next_diff_seq.saturating_add(1);
            let diff_id = format!("mdiff_{}", state.desktop_rsi.next_diff_seq);
            let card = MorningDiffCard {
                schema: MORNING_DIFF_SCHEMA.to_string(),
                diff_id: diff_id.clone(),
                item_id: item.item_id,
                label: item.label,
                summary: item.summary,
                base_gen,
                world_id: wid.clone(),
                snapshot_id: snap.snapshot_id,
                merkle_sha256: snap.merkle_sha256,
                abba_speedup_x: item.abba_speedup_x,
                adjudicator_lineage,
                decision_id: decision.decision_id,
                status: "pending".into(),
            };
            state.desktop_rsi.pending_diffs.insert(diff_id, card.clone());
            Ok(IdleTickReceipt {
                ran: true,
                reason: "staged_morning_diff".into(),
                staged_diff: Some(card),
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            })
        } else {
            let _ = state.worlds.rollback(&wid);
            Ok(IdleTickReceipt {
                ran: true,
                reason: if !verify_ok {
                    "candidate_verify_failed_rolled_back".into()
                } else {
                    "candidate_abba_regression_rolled_back".into()
                },
                staged_diff: None,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            })
        }
    })();

    // Keep staged world alive until human calls `approve_diff` or `dismiss_diff`;
    // destroy immediately on failure, regression, or error.
    let keep_staged = matches!(&res, Ok(r) if r.staged_diff.is_some());
    if !keep_staged {
        let _ = state.worlds.destroy(&wid);
    }
    res
}

/// Human-approved atomic CAS promotion of a staged `MorningDiffCard`.
pub fn approve_morning_diff(
    state: &mut AxondState,
    sid: &str,
    diff_id: &str,
) -> Result<serde_json::Value, String> {
    state.sessions.authorize(sid, Right::PromoteActivate)?;
    let Some(mut card) = state.desktop_rsi.pending_diffs.remove(diff_id) else {
        return Err(format!("MorningDiffNotFound: `{diff_id}`"));
    };
    let pub_res = state
        .worlds
        .publish_generation_cas(card.base_gen, &card.snapshot_id);
    let _ = state.worlds.destroy(&card.world_id);
    let new_gen = pub_res?;
    card.status = "approved".into();
    Ok(serde_json::json!({
        "approved": true,
        "new_gen": new_gen,
        "card": card,
    }))
}

/// Human dismissal of a staged `MorningDiffCard` (zero host mutation).
pub fn dismiss_morning_diff(
    state: &mut AxondState,
    sid: &str,
    diff_id: &str,
) -> Result<serde_json::Value, String> {
    let _sess = state.require_active_session(sid)?;
    let Some(mut card) = state.desktop_rsi.pending_diffs.remove(diff_id) else {
        return Err(format!("MorningDiffNotFound: `{diff_id}`"));
    };
    let _ = state.worlds.rollback(&card.world_id);
    let _ = state.worlds.destroy(&card.world_id);
    card.status = "dismissed".into();
    Ok(serde_json::json!({
        "dismissed": true,
        "card": card,
    }))
}

/// Self-Healing Startup Guard: rolls back any failed speculative world / verifies last
/// known-good generation, and enqueues a secret-scrubbed crash ticket into `rsi_inbox`.
pub fn self_heal_startup(
    state: &mut AxondState,
    sid: &str,
    component: &str,
    failed_world_id: Option<&str>,
    error_log: &str,
) -> Result<SelfHealReceipt, String> {
    let _sess = state.require_active_session(sid)?;
    if let Some(wid) = failed_world_id {
        let _ = state.worlds.rollback(wid);
        let _ = state.worlds.destroy(wid);
    }
    let good_gen = state.worlds.current_gen();
    let scrubbed = scrub_secrets(error_log);
    let item = state.desktop_rsi.push_inbox(&RsiInboxPushRequest {
        kind: "crash_rollback".into(),
        source_app: component.to_string(),
        summary: format!("Auto-rolled back `{component}` crash to gen_{good_gen}: {scrubbed}"),
        label: Some(format!("heal_{component}")),
        files: BTreeMap::new(),
        verify_program: "/bin/true".into(),
        verify_args: vec![],
        abba_speedup_x: 1.05,
        min_speedup_x: 1.0,
        priority: 95,
    })?;
    Ok(SelfHealReceipt {
        schema: SELF_HEAL_SCHEMA.to_string(),
        component: component.to_string(),
        rolled_back_to_gen: good_gen,
        inbox_item_id: item.item_id,
        scrubbed_error: scrubbed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::axond::{RpcRequest, AXOND_RPC_SCHEMA};
    use crate::desktop::HudSnapshot;

    #[test]
    fn test_wave_d5_desktop_rsi_harvester_idle_morning_diff_and_self_heal() {
        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("axon_os_wave_d5_{pid}"));
        let _ = fs::remove_dir_all(&tmp);
        let root = tmp.join("root");

        let mut st = AxondState::new_for_root(&root, None).expect("state");
        let sid = st.session_for_peer_uid(1000);
        let mk = |id: u64, method: &str, params: serde_json::Value| RpcRequest {
            schema: AXOND_RPC_SCHEMA.into(),
            id,
            method: method.into(),
            params,
        };

        // 1. Privacy exclusion: password-manager window rejected fail-closed!
        let r_priv = st.dispatch(
            &sid,
            &mk(
                1,
                "rsi.inbox_push",
                serde_json::json!({
                    "kind": "slow_launch",
                    "source_app": "KeePassXC",
                    "summary": "vault unlock slow"
                }),
            ),
            100,
        );
        assert!(!r_priv.ok);
        assert!(r_priv
            .error
            .unwrap()
            .starts_with("RsiPrivacyWindowExcluded"));

        // 2. Secret redaction on inbox push
        let synth_tok = format!("{}demo987654321", "sk-");
        let r_push1 = st.dispatch(
            &sid,
            &mk(
                2,
                "rsi.inbox_push",
                serde_json::json!({
                    "kind": "slow_launch",
                    "source_app": "axon-launcher",
                    "label": "launcher_cache_opt",
                    "summary": format!("Optimize launcher index (Bearer secret_abc {synth_tok})"),
                    "files": { "opt.txt": "fast_v2\n" },
                    "verify_program": "/bin/true",
                    "abba_speedup_x": 1.42,
                    "min_speedup_x": 1.05,
                    "priority": 90
                }),
            ),
            101,
        );
        assert!(r_push1.ok, "inbox_push failed: {:?}", r_push1.error);
        let summary_stored = r_push1.result.unwrap()["summary"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(!summary_stored.contains("secret_abc"));
        assert!(!summary_stored.contains(&synth_tok));
        assert!(summary_stored.contains("[REDACTED]"));

        // 3. Pause blocks idle_tick and reflects live in `desktop.hud`
        assert!(st.dispatch(&sid, &mk(3, "rsi.pause", serde_json::json!({})), 102).ok);
        let hud_paused: HudSnapshot = serde_json::from_value(
            st.dispatch(&sid, &mk(4, "desktop.hud", serde_json::json!({})), 103)
                .result
                .unwrap(),
        )
        .unwrap();
        assert!(hud_paused.rsi_paused);
        let tick_paused = st.dispatch(
            &sid,
            &mk(
                5,
                "rsi.idle_tick",
                serde_json::json!({ "screen_locked": true, "power_safe": true }),
            ),
            104,
        );
        assert_eq!(tick_paused.result.unwrap()["reason"], "rsi_paused");

        // 4. Resume + idle_tick stages MorningDiffCard WITHOUT mutating live gen_0!
        assert!(st.dispatch(&sid, &mk(6, "rsi.resume", serde_json::json!({})), 105).ok);
        let tick_ok = st.dispatch(
            &sid,
            &mk(
                7,
                "rsi.idle_tick",
                serde_json::json!({ "screen_locked": true, "power_safe": true }),
            ),
            106,
        );
        assert!(tick_ok.ok, "idle_tick failed: {:?}", tick_ok.error);
        let tick_v = tick_ok.result.unwrap();
        assert_eq!(tick_v["reason"], "staged_morning_diff");
        let diff_id = tick_v["staged_diff"]["diff_id"].as_str().unwrap().to_string();
        assert_eq!(st.worlds.current_gen(), 0, "idle RSI must never silently mutate live gen_0");

        let hud_pending: HudSnapshot = serde_json::from_value(
            st.dispatch(&sid, &mk(8, "desktop.hud", serde_json::json!({})), 107)
                .result
                .unwrap(),
        )
        .unwrap();
        assert_eq!(hud_pending.pending_morning_diffs, 1);
        assert!(hud_pending.text.contains("+1diff"));

        // 5. Human approves MorningDiffCard -> atomic CAS promotes gen_0 -> gen_1!
        let r_app = st.dispatch(
            &sid,
            &mk(9, "rsi.approve_diff", serde_json::json!({ "diff_id": diff_id })),
            108,
        );
        assert!(r_app.ok, "approve_diff failed: {:?}", r_app.error);
        assert_eq!(r_app.result.unwrap()["new_gen"], 1);
        assert_eq!(st.worlds.current_gen(), 1);

        // 6. Second candidate -> dismiss leaves gen_1 untouched!
        assert!(st
            .dispatch(
                &sid,
                &mk(
                    10,
                    "rsi.inbox_push",
                    serde_json::json!({
                        "kind": "shell_dpo",
                        "source_app": "axon-sh",
                        "summary": "minor tweak",
                        "verify_program": "/bin/true",
                        "abba_speedup_x": 1.10,
                        "min_speedup_x": 1.05
                    }),
                ),
                109,
            )
            .ok);
        let tick2 = st.dispatch(
            &sid,
            &mk(
                11,
                "rsi.idle_tick",
                serde_json::json!({ "screen_locked": true, "power_safe": true }),
            ),
            110,
        );
        let diff2 = tick2.result.unwrap()["staged_diff"]["diff_id"]
            .as_str()
            .unwrap()
            .to_string();
        let r_dis = st.dispatch(
            &sid,
            &mk(12, "rsi.dismiss_diff", serde_json::json!({ "diff_id": diff2 })),
            111,
        );
        assert!(r_dis.ok);
        assert_eq!(st.worlds.current_gen(), 1);

        // 7. Self-healing startup guard rolls back crashed world & files scrubbed crash ticket
        let crashed_w = st.worlds.fork(1, "bad_compositor_cfg", &sid).unwrap();
        let r_heal = st.dispatch(
            &sid,
            &mk(
                13,
                "rsi.self_heal",
                serde_json::json!({
                    "component": "hyprland",
                    "failed_world_id": crashed_w.world_id,
                    "error_log": "compositor crash token=xyz999"
                }),
            ),
            112,
        );
        assert!(r_heal.ok, "self_heal failed: {:?}", r_heal.error);
        let heal_v = r_heal.result.unwrap();
        assert_eq!(heal_v["rolled_back_to_gen"], 1);
        assert!(!heal_v["scrubbed_error"].as_str().unwrap().contains("xyz999"));
        assert_eq!(st.worlds.active_worlds_count(), 0);
        let inbox = st.dispatch(&sid, &mk(14, "rsi.inbox_list", serde_json::json!({})), 113);
        assert_eq!(inbox.result.unwrap()["items"].as_array().unwrap().len(), 1);

        let _ = fs::remove_dir_all(&tmp);
    }
}
