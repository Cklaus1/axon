//! Wave D2 — Wayland Desktop Control Plane: Agent Rooms, Panic Kill-Switch,
//! Fast Command Palette (`LauncherIndex`), Desktop Context, and Live Waybar/HUD JSON.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::killchan::{kill_channel, AtomicKillChannel, KillChannel, KillSender};
use crate::latch::LatchState;
use crate::promote::TaintClass;

pub const HUD_SCHEMA: &str = "axon.os.hud/1";
pub const PANIC_KILL_SCHEMA: &str = "axon.os.panic_kill/1";

const ROOM_BORDER_COLORS: &[&str] = &["#4fd1c5", "#f59e0b", "#ef4444", "#a78bfa", "#38bdf8"];

// ============================================================================
// 1. Agent Rooms (Wayland Workspace <-> Isolated axond World)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentRoom {
    pub room_id: String,
    pub name: String,
    pub workspace_id: u32,
    pub world_id: String,
    pub owner_session_id: String,
    pub isolation_tier: String,
    pub border_color: String,
    pub budget_ms: u64,
}

pub struct AgentRoomManager {
    rooms: BTreeMap<String, AgentRoom>,
    next_seq: u64,
    kill_tx: KillSender,
    kill_rx: AtomicKillChannel,
    panic_count: u64,
}

impl Default for AgentRoomManager {
    fn default() -> Self {
        Self::new()
    }
}

impl AgentRoomManager {
    pub fn new() -> Self {
        let (kill_tx, kill_rx) = kill_channel();
        Self {
            rooms: BTreeMap::new(),
            next_seq: 1,
            kill_tx,
            kill_rx,
            panic_count: 0,
        }
    }

    pub fn kill_channel_rx(&self) -> AtomicKillChannel {
        self.kill_rx.clone()
    }

    pub fn kill_latch_state(&self) -> LatchState {
        self.kill_rx.poll()
    }

    pub fn create_room(
        &mut self,
        name: &str,
        workspace_id: u32,
        world_id: String,
        owner_session_id: &str,
        isolation_tier: &str,
        budget_ms: u64,
    ) -> Result<AgentRoom, String> {
        if name.trim().is_empty() {
            return Err("AgentRoom name cannot be empty".into());
        }
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        let room_id = format!("room_{seq}_{}", name.trim().replace(' ', "_"));
        let border_color = match isolation_tier {
            "microvm" => "#ef4444",
            "landlock" => "#f59e0b",
            _ => ROOM_BORDER_COLORS[(seq as usize) % ROOM_BORDER_COLORS.len()],
        }
        .to_string();
        let room = AgentRoom {
            room_id: room_id.clone(),
            name: name.trim().to_string(),
            workspace_id,
            world_id,
            owner_session_id: owner_session_id.to_string(),
            isolation_tier: isolation_tier.to_string(),
            border_color,
            budget_ms,
        };
        self.rooms.insert(room_id, room.clone());
        Ok(room)
    }

    /// List only rooms owned by `requester_sid` (enforces cross-session room isolation).
    pub fn list_rooms_for_session(&self, requester_sid: &str) -> Vec<AgentRoom> {
        self.rooms
            .values()
            .filter(|r| r.owner_session_id == requester_sid)
            .cloned()
            .collect()
    }

    pub fn total_room_count(&self) -> usize {
        self.rooms.len()
    }

    pub fn destroy_room(&mut self, room_id: &str, requester_sid: &str) -> Result<AgentRoom, String> {
        let Some(existing) = self.rooms.get(room_id) else {
            return Err(format!("AgentRoomNotFound: `{room_id}`"));
        };
        if existing.owner_session_id != requester_sid {
            return Err(format!(
                "AgentRoomCrossSessionDenied: session `{requester_sid}` does not own `{room_id}`"
            ));
        }
        Ok(self.rooms.remove(room_id).unwrap())
    }

    /// Trip the `KillSender` latch, clear all Agent Rooms, and return their `world_id`s
    /// for immediate destruction (`Super+Escape` panic kill-switch).
    pub fn trip_panic_kill(&mut self) -> (Vec<String>, u64) {
        self.kill_tx.trip();
        self.panic_count = self.panic_count.saturating_add(1);
        let wids: Vec<String> = self.rooms.values().map(|r| r.world_id.clone()).collect();
        self.rooms.clear();
        // Reset a fresh kill channel for subsequent post-panic rooms while returning the
        // tripped generation count; any running watcher holding the previous `kill_rx`
        // observes `LatchState::Tripped` immediately!
        let (new_tx, new_rx) = kill_channel();
        self.kill_tx = new_tx;
        self.kill_rx = new_rx;
        (wids, self.panic_count)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PanicKillReceipt {
    pub schema: String,
    pub kill_latch_tripped: bool,
    pub rooms_terminated: usize,
    pub worlds_destroyed: usize,
    pub kvm_slots_drained: usize,
    pub desktop_session_preserved: bool,
    pub panic_seq: u64,
}

// ============================================================================
// 2. Capability-Gated Desktop Context (`desktop.context`)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DesktopContext {
    pub active_workspace: u32,
    pub active_window_title: String,
    pub active_app_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_room_id: Option<String>,
    pub taint: TaintClass,
}

impl Default for DesktopContext {
    fn default() -> Self {
        Self {
            active_workspace: 1,
            active_window_title: "axon-sh".into(),
            active_app_id: "kitty".into(),
            active_room_id: None,
            taint: TaintClass::Clean,
        }
    }
}

// ============================================================================
// 3. Fast Command Palette (`LauncherIndex`, < 25 ms query target)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LauncherEntry {
    pub kind: String, // "app" | "file" | "history" | "axonctl" | "ai"
    pub title: String,
    pub exec: String,
    #[serde(default)]
    pub keywords: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LauncherQueryResult {
    pub query: String,
    pub elapsed_ms: f64,
    pub hits: Vec<LauncherEntry>,
}

pub struct LauncherIndex {
    entries: Vec<LauncherEntry>,
}

impl Default for LauncherIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl LauncherIndex {
    pub fn new() -> Self {
        let mut entries = Vec::new();
        for (title, exec, kw) in [
            ("Axon Terminal (axon-sh)", "kitty --config os/desktop/kitty.conf axon-sh", "term bash shell"),
            ("Axon Browser (AI Sandboxed)", "axon-browser", "web chrome ai pod"),
            ("Axon Panic Kill-Switch", "axonctl desktop panic-kill", "kill stop emergency panic"),
            ("Axon Hardware Plan", "axonctl hw plan", "gpu driver firmware modalias"),
            ("Axon HUD Status", "axonctl desktop hud", "bar status world kvm"),
            ("Axon Warm KVM Pool", "axonctl pool warm 4", "microvm firecracker warm"),
        ] {
            entries.push(LauncherEntry {
                kind: "axonctl".into(),
                title: title.into(),
                exec: exec.into(),
                keywords: kw.into(),
            });
        }
        Self { entries }
    }

    pub fn add_entry(&mut self, entry: LauncherEntry) {
        self.entries.push(entry);
    }

    /// Scan standard Freedesktop `.desktop` files in `dir` (read-only).
    pub fn index_desktop_dir(&mut self, dir: &Path) {
        let Ok(rd) = fs::read_dir(dir) else { return };
        for ent in rd.flatten() {
            let p = ent.path();
            if p.extension().and_then(|s| s.to_str()) != Some("desktop") {
                continue;
            }
            let Ok(text) = fs::read_to_string(&p) else { continue };
            let mut name = None;
            let mut exec = None;
            let mut keywords = String::new();
            for line in text.lines() {
                if let Some(v) = line.strip_prefix("Name=") {
                    if name.is_none() {
                        name = Some(v.trim().to_string());
                    }
                } else if let Some(v) = line.strip_prefix("Exec=") {
                    if exec.is_none() {
                        exec = Some(v.trim().to_string());
                    }
                } else if let Some(v) = line.strip_prefix("Keywords=") {
                    keywords = v.trim().to_string();
                }
            }
            if let (Some(title), Some(exec_cmd)) = (name, exec) {
                self.entries.push(LauncherEntry {
                    kind: "app".into(),
                    title,
                    exec: exec_cmd,
                    keywords,
                });
            }
        }
    }

    pub fn index_history_lines<I: IntoIterator<Item = String>>(&mut self, lines: I) {
        for line in lines {
            let t = line.trim();
            if !t.is_empty() {
                self.entries.push(LauncherEntry {
                    kind: "history".into(),
                    title: t.to_string(),
                    exec: t.to_string(),
                    keywords: "shell history".into(),
                });
            }
        }
    }

    pub fn query(&self, raw_query: &str, limit: usize) -> LauncherQueryResult {
        let t0 = Instant::now();
        let q = raw_query.trim().to_ascii_lowercase();
        let mut scored: Vec<(i32, &LauncherEntry)> = Vec::new();
        for e in &self.entries {
            if q.is_empty() {
                scored.push((10, e));
                continue;
            }
            let tl = e.title.to_ascii_lowercase();
            let kl = e.keywords.to_ascii_lowercase();
            let el = e.exec.to_ascii_lowercase();
            let score = if tl == q {
                100
            } else if tl.starts_with(&q) {
                80
            } else if tl.contains(&q) {
                60
            } else if kl.contains(&q) || el.contains(&q) {
                40
            } else {
                0
            };
            if score > 0 {
                scored.push((score, e));
            }
        }
        scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.title.cmp(&b.1.title)));
        let mut hits: Vec<LauncherEntry> = scored
            .into_iter()
            .take(limit.max(1))
            .map(|(_, e)| e.clone())
            .collect();
        if !q.is_empty() {
            hits.push(LauncherEntry {
                kind: "ai".into(),
                title: format!("Ask Axon AI: ? {}", raw_query.trim()),
                exec: format!("axon-sh -c \"? {}\"", raw_query.trim().replace('"', "\\\"")),
                keywords: "ai assist".into(),
            });
        }
        LauncherQueryResult {
            query: raw_query.trim().to_string(),
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            hits,
        }
    }
}

// ============================================================================
// 4. Live Waybar / Status-Bar HUD JSON (`HudSnapshot`)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HudSnapshot {
    pub schema: String,
    pub active_worlds: usize,
    pub agent_rooms: usize,
    pub warm_kvm_ready: usize,
    pub warm_kvm_target: usize,
    pub gpu0_status: String,
    pub gpu1_status: String,
    pub pending_morning_diffs: usize,
    pub rsi_paused: bool,
    /// Waybar-compatible display fields (`text`, `tooltip`, `class`).
    pub text: String,
    pub tooltip: String,
    pub class: String,
}

/// Build a Waybar-compatible live HUD snapshot (strictly read-only; never touches GPU 1).
#[allow(clippy::too_many_arguments)]
pub fn build_hud_snapshot(
    active_worlds: usize,
    agent_rooms: usize,
    warm_kvm_ready: usize,
    warm_kvm_target: usize,
    pending_morning_diffs: usize,
    rsi_paused: bool,
) -> HudSnapshot {
    let gpu0_status = if Path::new("/dev/kfd").exists() || Path::new("/dev/dri/renderD128").exists() {
        "online(ro)".to_string()
    } else {
        "none".to_string()
    };
    let gpu1_status = "isolated(prod)".to_string();
    let text = format!(
        "AXON W:{active_worlds} R:{agent_rooms} KVM:{warm_kvm_ready}/{warm_kvm_target} RSI:{}{}",
        if rsi_paused { "PAUSED" } else { "OK" },
        if pending_morning_diffs > 0 {
            format!(" +{pending_morning_diffs}diff")
        } else {
            String::new()
        }
    );
    let tooltip = format!(
        "Worlds: {active_worlds} | Agent Rooms: {agent_rooms} | Warm KVM: {warm_kvm_ready}/{warm_kvm_target} | GPU0: {gpu0_status} | GPU1: {gpu1_status} | Super+Escape: Panic Kill"
    );
    let class = if rsi_paused {
        "paused".to_string()
    } else if pending_morning_diffs > 0 {
        "attention".to_string()
    } else {
        "healthy".to_string()
    };
    HudSnapshot {
        schema: HUD_SCHEMA.to_string(),
        active_worlds,
        agent_rooms,
        warm_kvm_ready,
        warm_kvm_target,
        gpu0_status,
        gpu1_status,
        pending_morning_diffs,
        rsi_paused,
        text,
        tooltip,
        class,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::axond::{AxondState, RpcRequest, AXOND_RPC_SCHEMA};
    use crate::promote::Right;
    use std::collections::BTreeSet;
    use std::process::{Command, Stdio};

    #[test]
    fn test_wave_d2_launcher_hud_agent_rooms_panic_kill_and_pool_drain() {
        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("axon_os_wave_d2_{pid}"));
        let _ = fs::remove_dir_all(&tmp);
        let apps_dir = tmp.join("apps");
        fs::create_dir_all(&apps_dir).unwrap();

        // 1. LauncherIndex < 25 ms query over 100 `.desktop` files + history
        for i in 0..100 {
            fs::write(
                apps_dir.join(format!("app_{i}.desktop")),
                format!("[Desktop Entry]\nName=Sample App {i}\nExec=/usr/bin/app_{i}\nKeywords=tool;dev;\n"),
            )
            .unwrap();
        }
        fs::write(
            apps_dir.join("firefox.desktop"),
            "[Desktop Entry]\nName=Firefox Web Browser\nExec=firefox\nKeywords=internet;web;\n",
        )
        .unwrap();
        let mut idx = LauncherIndex::new();
        idx.index_desktop_dir(&apps_dir);
        idx.index_history_lines(vec!["cargo test -p axon-os".into(), "git status".into()]);
        let q = idx.query("firefox", 10);
        assert!(q.elapsed_ms < 25.0, "launcher query took {:.2}ms (>=25ms)", q.elapsed_ms);
        assert!(q.hits.iter().any(|h| h.title.contains("Firefox")));
        assert!(q.hits.iter().any(|h| h.kind == "ai"));

        // 2. Agent Room isolation + desktop.context + HUD + panic_kill + microvm.pool_drain via AxondState
        let root = tmp.join("root");
        let mut st = AxondState::new_for_root(&root, None).expect("state");
        let rights: BTreeSet<Right> = [Right::WorldFork, Right::SiliconGpu0].into_iter().collect();
        let sid_a = st.sessions.mint_root("agent_a", "t_a", rights.clone(), 1000).session_id;
        let sid_b = st.sessions.mint_root("agent_b", "t_b", rights, 1000).session_id;

        let mk = |id: u64, method: &str, params: serde_json::Value| RpcRequest {
            schema: AXOND_RPC_SCHEMA.into(),
            id,
            method: method.into(),
            params,
        };

        let r_create = st.dispatch(
            &sid_a,
            &mk(
                1,
                "desktop.room_create",
                serde_json::json!({ "name": "repo_x", "workspace_id": 2, "isolation": "landlock" }),
            ),
            100,
        );
        assert!(r_create.ok, "room_create failed: {:?}", r_create.error);
        let room_id = r_create.result.as_ref().unwrap()["room_id"]
            .as_str()
            .unwrap()
            .to_string();
        assert_eq!(st.worlds.active_worlds_count(), 1);

        // Session B cannot see or destroy Session A's Agent Room!
        let r_list_b = st.dispatch(&sid_b, &mk(2, "desktop.room_list", serde_json::json!({})), 101);
        assert_eq!(r_list_b.result.unwrap()["rooms"].as_array().unwrap().len(), 0);
        let r_del_b = st.dispatch(
            &sid_b,
            &mk(3, "desktop.room_destroy", serde_json::json!({ "room_id": room_id })),
            102,
        );
        assert!(!r_del_b.ok, "cross-session room destroy must fail closed");

        // Live HUD JSON schema check
        let r_hud = st.dispatch(&sid_a, &mk(4, "desktop.hud", serde_json::json!({})), 103);
        assert!(r_hud.ok);
        let hud: HudSnapshot = serde_json::from_value(r_hud.result.unwrap()).unwrap();
        assert_eq!(hud.schema, HUD_SCHEMA);
        assert_eq!(hud.agent_rooms, 1);
        assert!(hud.text.contains("AXON W:1 R:1"));

        // Capture kill_rx BEFORE panic kill to verify KillChan trips!
        let rx_before = st.agent_rooms.kill_channel_rx();
        assert_eq!(rx_before.poll(), LatchState::Clear);

        // Panic Kill-Switch (`Super+Escape`) trips KillChan, destroys all Agent Rooms/Worlds,
        // and keeps `axond` desktop session alive!
        let r_panic = st.dispatch(&sid_a, &mk(5, "desktop.panic_kill", serde_json::json!({})), 104);
        assert!(r_panic.ok, "panic_kill failed: {:?}", r_panic.error);
        let rec: PanicKillReceipt = serde_json::from_value(r_panic.result.unwrap()).unwrap();
        assert!(rec.kill_latch_tripped);
        assert_eq!(rec.rooms_terminated, 1);
        assert_eq!(rec.worlds_destroyed, 1);
        assert!(rec.desktop_session_preserved);
        assert_eq!(rx_before.poll(), LatchState::Tripped);
        assert_eq!(st.worlds.active_worlds_count(), 0);

        // Suspend/Resume `microvm.pool_drain` works cleanly even when idle
        let r_drain = st.dispatch(&sid_a, &mk(6, "microvm.pool_drain", serde_json::json!({})), 105);
        assert!(r_drain.ok, "pool_drain failed: {:?}", r_drain.error);
        assert_eq!(r_drain.result.unwrap()["drained"], serde_json::Value::Bool(true));

        // Session still responsive post-panic
        let r_st = st.dispatch(&sid_a, &mk(7, "session.status", serde_json::json!({})), 106);
        assert!(r_st.ok);

        // 3. Headless Wayland smoke (`weston --backend=headless` in temp XDG_RUNTIME_DIR)
        if Path::new("/usr/bin/weston").is_file() {
            let xdg = tmp.join("xdg_rt");
            fs::create_dir_all(&xdg).unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(&xdg, fs::Permissions::from_mode(0o700));
            }
            if let Ok(mut child) = Command::new("/usr/bin/weston")
                .args(["--backend=headless", "--socket=axon-test-wl", "--no-config"])
                .env("XDG_RUNTIME_DIR", &xdg)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
            {
                let wl_sock = xdg.join("axon-test-wl");
                let deadline = Instant::now() + std::time::Duration::from_secs(3);
                while Instant::now() < deadline && !wl_sock.exists() {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                let sock_ok = wl_sock.exists();
                let _ = child.kill();
                let _ = child.wait();
                assert!(sock_ok, "headless weston failed to bind Wayland socket");
            }
        }

        let _ = fs::remove_dir_all(&tmp);
    }
}
