//! Wave M5 (Option D — #8): Real Background Autonomous Overnight RSI Worker (`axond --living-rsi`).
//!
//! Runs strictly in shadow mode on `gpu0` or `cpu` (hard-denying secondary production GPU),
//! respecting nightly candidate caps, thermal ceilings (`<= 78.0°C`), and user pause state.
//! Pops friction tickets from `rsi_inbox`, runs real sandboxed verification inside a
//! speculative forked World, records disjoint adjudicator outcomes (`OS-I5`), and stages
//! verified wins as live `MorningDiffCard`s — NEVER mutating active Slot A without human approval.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::axond::AxondState;
use crate::desktop_rsi::run_idle_tick;

pub const OVERNIGHT_RSI_SCHEMA: &str = "axon.os.overnight_rsi/1";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OvernightWorkerConfig {
    pub poll_interval_ms: u64,
    pub max_candidates_per_night: u64,
    pub max_temp_c: f64,
    pub target_device: String,
    pub require_ac_power: bool,
    pub shadow_only: bool,
}

impl Default for OvernightWorkerConfig {
    fn default() -> Self {
        Self {
            poll_interval_ms: 5_000,
            max_candidates_per_night: 4,
            max_temp_c: 78.0,
            target_device: "gpu0".into(),
            require_ac_power: true,
            shadow_only: true,
        }
    }
}

impl OvernightWorkerConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !self.shadow_only {
            return Err("OvernightRsiDenied: shadow_only must be true (active slot auto-mutation forbidden)".into());
        }
        if self.target_device != "gpu0" && self.target_device != "cpu" {
            return Err(format!(
                "OvernightRsiDenied: target_device `{}` forbidden (strictly `gpu0` or `cpu`)",
                self.target_device
            ));
        }
        if self.max_candidates_per_night == 0 || self.max_candidates_per_night > 64 {
            return Err("OvernightRsiDenied: max_candidates_per_night must be in 1..=64".into());
        }
        if !self.max_temp_c.is_finite() || self.max_temp_c <= 0.0 || self.max_temp_c > 85.0 {
            return Err("OvernightRsiDenied: max_temp_c must be in (0, 85]".into());
        }
        Ok(())
    }
}

fn read_host_max_thermal_c() -> Option<f64> {
    let entries = std::fs::read_dir("/sys/class/thermal").ok()?;
    let mut max_c: Option<f64> = None;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if !name.starts_with("thermal_zone") {
            continue;
        }
        if let Ok(raw) = std::fs::read_to_string(entry.path().join("temp")) {
            if let Ok(mc) = raw.trim().parse::<i64>() {
                let c = (mc as f64) / 1000.0;
                if (0.0..=140.0).contains(&c) {
                    max_c = Some(max_c.map_or(c, |m| m.max(c)));
                }
            }
        }
    }
    max_c
}

/// Strictly read-only AC/battery probe over a Linux `power_supply` sysfs directory.
/// Ignores peripheral/device batteries (`scope == "Device"`, e.g. wireless mice/keyboards).
/// Returns `true` if Mains/AC is online OR no system battery exists (desktop/workstation);
/// returns `false` if a system battery exists and no AC supply reports online.
pub fn is_power_supply_dir_on_ac(root: &std::path::Path) -> bool {
    let Ok(rd) = std::fs::read_dir(root) else {
        return true;
    };
    let mut saw_system_battery = false;
    let mut saw_mains_online = false;
    for entry in rd.flatten() {
        let p = entry.path();
        let scope = std::fs::read_to_string(p.join("scope"))
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        if scope == "device" {
            continue;
        }
        let kind = std::fs::read_to_string(p.join("type"))
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        if kind == "battery" {
            saw_system_battery = true;
        } else if kind == "mains" || kind == "usb" {
            if std::fs::read_to_string(p.join("online"))
                .unwrap_or_default()
                .trim()
                == "1"
            {
                saw_mains_online = true;
            }
        }
    }
    !saw_system_battery || saw_mains_online
}

/// Strictly read-only AC/battery probe via `/sys/class/power_supply`.
pub fn is_host_on_ac_power() -> bool {
    is_power_supply_dir_on_ac(std::path::Path::new("/sys/class/power_supply"))
}

pub struct OvernightRsiWorker {
    processed: Arc<AtomicU64>,
    staged: Arc<AtomicU64>,
    shutdown: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl OvernightRsiWorker {
    pub fn start(
        state: Arc<Mutex<AxondState>>,
        cfg: OvernightWorkerConfig,
        shutdown: Arc<AtomicBool>,
    ) -> Result<Self, String> {
        cfg.validate()?;
        let processed = Arc::new(AtomicU64::new(0));
        let staged = Arc::new(AtomicU64::new(0));
        let proc_c = Arc::clone(&processed);
        let stag_c = Arc::clone(&staged);
        let stop_c = Arc::clone(&shutdown);
        let poll_ms = cfg.poll_interval_ms.max(10);
        let owner_uid = unsafe { libc::geteuid() };

        let handle = thread::spawn(move || {
            while !stop_c.load(Ordering::Relaxed) {
                if proc_c.load(Ordering::Relaxed) < cfg.max_candidates_per_night {
                    let thermal_ok = read_host_max_thermal_c()
                        .map_or(true, |c| c <= cfg.max_temp_c);
                    let power_ok = !cfg.require_ac_power || is_host_on_ac_power();
                    if thermal_ok && power_ok {
                        if let Ok(mut guard) = state.lock() {
                            if !guard.desktop_rsi.is_paused()
                                && !guard.desktop_rsi.inbox_items().is_empty()
                            {
                                let sid = guard.session_for_peer_uid(owner_uid);
                                if let Ok(rec) = run_idle_tick(&mut guard, &sid, true, power_ok) {
                                    if rec.ran {
                                        proc_c.fetch_add(1, Ordering::Relaxed);
                                        if rec.staged_diff.is_some() {
                                            stag_c.fetch_add(1, Ordering::Relaxed);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                // Sleep in short slices so shutdown is responsive.
                let mut waited = 0u64;
                while waited < poll_ms && !stop_c.load(Ordering::Relaxed) {
                    let step = (poll_ms - waited).min(20);
                    thread::sleep(Duration::from_millis(step));
                    waited += step;
                }
            }
        });

        Ok(Self {
            processed,
            staged,
            shutdown,
            handle: Some(handle),
        })
    }

    pub fn processed_count(&self) -> u64 {
        self.processed.load(Ordering::Relaxed)
    }

    pub fn staged_count(&self) -> u64 {
        self.staged.load(Ordering::Relaxed)
    }

    pub fn shutdown(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for OvernightRsiWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::axond::now_epoch_ms;
    use crate::desktop_rsi::RsiInboxPushRequest;
    use crate::mc_server::MissionControlServer;
    use std::collections::BTreeMap;
    use std::io::{Read, Write};
    use std::net::TcpStream;

    fn make_state(tag: &str) -> (std::path::PathBuf, Arc<Mutex<AxondState>>) {
        let dir = std::env::temp_dir().join(format!(
            "axon-overnight-{tag}-{}-{}",
            std::process::id(),
            now_epoch_ms()
        ));
        let seed = dir.join("seed");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&seed).unwrap();
        std::fs::write(seed.join("core.ax"), "fn main() -> i64 { 0 }\n").unwrap();
        let st = AxondState::new_for_root(&dir, Some(&seed)).unwrap();
        (dir, Arc::new(Mutex::new(st)))
    }

    #[test]
    fn test_overnight_worker_rejects_non_gpu0_and_non_shadow() {
        let (dir, st) = make_state("reject");
        let stop = Arc::new(AtomicBool::new(false));
        let bad_dev = OvernightWorkerConfig {
            target_device: "gpu1".into(),
            ..Default::default()
        };
        assert!(OvernightRsiWorker::start(Arc::clone(&st), bad_dev, Arc::clone(&stop)).is_err());

        let bad_shadow = OvernightWorkerConfig {
            shadow_only: false,
            ..Default::default()
        };
        assert!(OvernightRsiWorker::start(Arc::clone(&st), bad_shadow, Arc::clone(&stop)).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_overnight_worker_respects_paused_and_cap() {
        let (dir, st) = make_state("paused");
        {
            let mut g = st.lock().unwrap();
            g.desktop_rsi.set_paused(true);
            g.desktop_rsi
                .push_inbox(&RsiInboxPushRequest {
                    kind: "kernel_opt".into(),
                    source_app: "axon-sh".into(),
                    summary: "speed up grep".into(),
                    label: Some("opt_grep".into()),
                    files: BTreeMap::new(),
                    verify_program: "/bin/true".into(),
                    verify_args: vec![],
                    abba_speedup_x: 1.25,
                    min_speedup_x: 1.05,
                    priority: 90,
                })
                .unwrap();
        }
        let stop = Arc::new(AtomicBool::new(false));
        let cfg = OvernightWorkerConfig {
            poll_interval_ms: 15,
            max_candidates_per_night: 1,
            target_device: "cpu".into(),
            ..Default::default()
        };
        let mut worker = OvernightRsiWorker::start(Arc::clone(&st), cfg, Arc::clone(&stop)).unwrap();
        thread::sleep(Duration::from_millis(80));
        assert_eq!(worker.processed_count(), 0, "paused RSI must not run");
        worker.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_overnight_worker_e2e_stages_diff_and_approves_via_live_mission_control() {
        let (dir, st) = make_state("e2e");
        let gen_before = st.lock().unwrap().worlds.current_gen();
        {
            let mut files = BTreeMap::new();
            files.insert("core.ax".into(), "fn main() -> i64 { 42 }\n".into());
            let mut g = st.lock().unwrap();
            g.desktop_rsi
                .push_inbox(&RsiInboxPushRequest {
                    kind: "kernel_opt".into(),
                    source_app: "axon-sh".into(),
                    summary: "Vectorize axon-cat loop (+25% ABBA)".into(),
                    label: Some("vec_cat".into()),
                    files,
                    verify_program: "/bin/true".into(),
                    verify_args: vec![],
                    abba_speedup_x: 1.25,
                    min_speedup_x: 1.05,
                    priority: 95,
                })
                .unwrap();
        }

        let stop_w = Arc::new(AtomicBool::new(false));
        let cfg = OvernightWorkerConfig {
            poll_interval_ms: 15,
            max_candidates_per_night: 2,
            target_device: "gpu0".into(),
            require_ac_power: false,
            ..Default::default()
        };
        let mut worker = OvernightRsiWorker::start(Arc::clone(&st), cfg, Arc::clone(&stop_w)).unwrap();

        // Wait up to 3s for background worker to execute real sandboxed verifier & stage MorningDiffCard.
        let mut diff_id = None;
        for _ in 0..100 {
            if worker.staged_count() >= 1 {
                let diffs = st.lock().unwrap().desktop_rsi.pending_diffs();
                if let Some(first) = diffs.first() {
                    diff_id = Some(first.diff_id.clone());
                    break;
                }
            }
            thread::sleep(Duration::from_millis(30));
        }
        let card_id = diff_id.expect("overnight worker must stage a MorningDiffCard");
        // Active generation MUST remain unchanged before human approval!
        assert_eq!(st.lock().unwrap().worlds.current_gen(), gen_before);

        // Approve live via MissionControlServer HTTP POST /api/rsi/approve!
        let stop_mc = Arc::new(AtomicBool::new(false));
        let mut mc = MissionControlServer::start(
            "127.0.0.1:0",
            None,
            Arc::clone(&st),
            Arc::clone(&stop_mc),
        )
        .unwrap();
        let body = serde_json::json!({ "card_id": card_id }).to_string();
        let mut stream = TcpStream::connect(mc.addr()).unwrap();
        let req = format!(
            "POST /api/rsi/approve HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            mc.token(),
            body.len()
        );
        stream.write_all(req.as_bytes()).unwrap();
        stream.flush().unwrap();
        let mut resp = String::new();
        let _ = stream.read_to_string(&mut resp);
        assert!(resp.starts_with("HTTP/1.1 200 OK"), "got: {resp}");
        assert_eq!(st.lock().unwrap().worlds.current_gen(), gen_before + 1);

        mc.shutdown();
        worker.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_power_supply_ac_detection_ignores_peripheral_device_batteries() {
        let base = std::env::temp_dir().join(format!(
            "axon-psu-test-{}-{}",
            std::process::id(),
            now_epoch_ms()
        ));
        let _ = std::fs::remove_dir_all(&base);
        // Case 1: Desktop with wireless mouse battery (scope=Device) -> AC power true.
        let hid = base.join("hidpp_battery_0");
        std::fs::create_dir_all(&hid).unwrap();
        std::fs::write(hid.join("type"), "Battery\n").unwrap();
        std::fs::write(hid.join("scope"), "Device\n").unwrap();
        std::fs::write(hid.join("online"), "0\n").unwrap();
        assert!(
            is_power_supply_dir_on_ac(&base),
            "peripheral Device battery must not look like an unplugged laptop"
        );

        // Case 2: Add a system battery with no Mains online -> false.
        let bat = base.join("BAT0");
        std::fs::create_dir_all(&bat).unwrap();
        std::fs::write(bat.join("type"), "Battery\n").unwrap();
        std::fs::write(bat.join("scope"), "System\n").unwrap();
        assert!(!is_power_supply_dir_on_ac(&base));

        // Case 3: Plug in Mains online=1 -> true.
        let ac = base.join("AC");
        std::fs::create_dir_all(&ac).unwrap();
        std::fs::write(ac.join("type"), "Mains\n").unwrap();
        std::fs::write(ac.join("online"), "1\n").unwrap();
        assert!(is_power_supply_dir_on_ac(&base));

        let _ = std::fs::remove_dir_all(&base);
    }
}
