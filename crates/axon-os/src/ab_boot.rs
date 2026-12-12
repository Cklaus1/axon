//! Stage 4 — A/B immutable OS generation manager + `axond` PID-1 supervisor primitives.
//!
//! - A/B boot slots (`SlotA`/`SlotB`) with atomic boot selection, automatic rollback on
//!   exhausted boot tries, and explicit healthy-commit on successful boot.
//! - State persisted as JSON; every mutation is tmp + rename atomic.
//! - PID-1 plan: mount/service tables for the modern Axon OS world with zero legacy
//!   services (`systemd`, `dbus`, `snapd`, `xorg`, `pulseaudio`); real mount syscalls are
//!   refused unless we genuinely are PID 1 and not simulating.

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// Linux mount flags and error codes needed for PID-1 real mounts.
#[cfg(target_os = "linux")]
use libc::{EBUSY, ENODEV};

/// One immutable OS boot slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BootSlot {
    A,
    B,
}

impl BootSlot {
    pub fn other(self) -> Self {
        match self {
            BootSlot::A => BootSlot::B,
            BootSlot::B => BootSlot::A,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            BootSlot::A => "a",
            BootSlot::B => "b",
        }
    }
}

/// Metadata for one slot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotMetadata {
    pub slot: BootSlot,
    pub generation: u64,
    pub rootfs_sha256: String,
    pub kernel_sha256: String,
    pub healthy: bool,
    pub tries_remaining: u32,
}

impl SlotMetadata {
    fn blank(slot: BootSlot) -> Self {
        SlotMetadata {
            slot,
            generation: 0,
            rootfs_sha256: String::new(),
            kernel_sha256: String::new(),
            healthy: false,
            tries_remaining: 0,
        }
    }
}

/// Full A/B boot state, persisted atomically as JSON.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AbBootState {
    pub active_slot: BootSlot,
    pub pending_slot: Option<BootSlot>,
    pub slot_a: SlotMetadata,
    pub slot_b: SlotMetadata,
    pub rollback_count: u64,
}

impl AbBootState {
    fn new_default() -> Self {
        let a = SlotMetadata {
            healthy: true,
            generation: 1,
            ..SlotMetadata::blank(BootSlot::A)
        };
        AbBootState {
            active_slot: BootSlot::A,
            pending_slot: None,
            slot_a: a,
            slot_b: SlotMetadata::blank(BootSlot::B),
            rollback_count: 0,
        }
    }

    fn slot_mut(&mut self, slot: BootSlot) -> &mut SlotMetadata {
        match slot {
            BootSlot::A => &mut self.slot_a,
            BootSlot::B => &mut self.slot_b,
        }
    }
}

/// A/B boot manager.
pub struct AbBootManager {
    state_path: PathBuf,
    state: AbBootState,
}

impl AbBootManager {
    pub fn open(state_path: impl Into<PathBuf>) -> Result<Self, String> {
        let sp = state_path.into();
        let state = if sp.exists() {
            let data = fs::read(&sp).map_err(|e| format!("read state: {e}"))?;
            serde_json::from_slice(&data).map_err(|e| format!("parse state: {e}"))?
        } else {
            let s = AbBootState::new_default();
            let data = serde_json::to_vec_pretty(&s).unwrap();
            Self::atomic_write(&sp, &data)?;
            s
        };
        Ok(AbBootManager { state_path: sp, state })
    }

    fn persist(&self) -> Result<(), String> {
        let data = serde_json::to_vec_pretty(&self.state).map_err(|e| format!("serialize: {e}"))?;
        Self::atomic_write(&self.state_path, &data)
    }

    fn atomic_write(path: &Path, data: &[u8]) -> Result<(), String> {
        let tmp = path.with_extension("tmp");
        fs::write(&tmp, data).map_err(|e| format!("write tmp: {e}"))?;
        fs::rename(&tmp, path).map_err(|e| format!("rename: {e}"))?;
        Ok(())
    }

    pub fn stage_inactive_slot(
        &mut self,
        rootfs_sha256: &str,
        kernel_sha256: &str,
        max_tries: u32,
    ) -> Result<SlotMetadata, String> {
        let inactive = self.state.active_slot.other();
        let sm = self.state.slot_mut(inactive);
        sm.generation += 1;
        sm.tries_remaining = max_tries;
        sm.rootfs_sha256 = rootfs_sha256.to_string();
        sm.kernel_sha256 = kernel_sha256.to_string();
        sm.healthy = false;
        let result = sm.clone();
        // sm borrow ends here
        self.state.pending_slot = Some(inactive);
        self.persist()?;
        Ok(result)
    }

    pub fn select_boot_slot(&mut self) -> Result<BootSlot, String> {
        if let Some(pending) = self.state.pending_slot {
            let sm = self.state.slot_mut(pending);
            if sm.tries_remaining > 0 {
                sm.tries_remaining -= 1;
                self.persist()?;
                return Ok(pending);
            } else {
                // Automatic rollback: tries exhausted
                self.state.pending_slot = None;
                self.state.rollback_count += 1;
                self.persist()?;
                return Ok(self.state.active_slot);
            }
        }
        Ok(self.state.active_slot)
    }

    pub fn commit_boot_healthy(&mut self, booted_slot: BootSlot) -> Result<(), String> {
        let sm = self.state.slot_mut(booted_slot);
        sm.healthy = true;
        self.state.active_slot = booted_slot;
        self.state.pending_slot = None;
        self.persist()
    }

    pub fn state(&self) -> &AbBootState {
        &self.state
    }
}

// ---------------------------------------------------------------------------
// PID-1 supervisor primitives
// ---------------------------------------------------------------------------

/// Mount specification for early-boot filesystems.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pid1MountSpec {
    pub source: String,
    pub target: String,
    pub fstype: String,
}

/// Service specification for the modern Axon OS PID-1 service table.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pid1ServiceSpec {
    pub name: String,
    pub program: String,
    pub isolated_gpu: Option<String>,
    pub critical: bool,
}

/// Receipt emitted after a PID-1 boot plan executes (or is simulated).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Pid1BootReceipt {
    pub pid: u32,
    pub simulated: bool,
    pub mounts_planned: Vec<Pid1MountSpec>,
    pub services_planned: Vec<Pid1ServiceSpec>,
    pub active_slot: BootSlot,
    pub ready_marker: String,
}

/// Default early mounts needed before any user-space service can start.
pub fn default_early_mounts() -> Vec<Pid1MountSpec> {
    vec![
        Pid1MountSpec { source: "proc".into(), target: "/proc".into(), fstype: "proc".into() },
        Pid1MountSpec { source: "sysfs".into(), target: "/sys".into(), fstype: "sysfs".into() },
        Pid1MountSpec { source: "devtmpfs".into(), target: "/dev".into(), fstype: "devtmpfs".into() },
        Pid1MountSpec { source: "tmpfs".into(), target: "/run".into(), fstype: "tmpfs".into() },
        Pid1MountSpec { source: "cgroup".into(), target: "/sys/fs/cgroup".into(), fstype: "cgroup2".into() },
    ]
}

/// Default modern service table — zero legacy services.
pub fn default_modern_services() -> Vec<Pid1ServiceSpec> {
    vec![
        Pid1ServiceSpec { name: "iwd".into(), program: "/usr/sbin/iwd".into(), isolated_gpu: None, critical: true },
        Pid1ServiceSpec { name: "nftables-wireguard".into(), program: "/usr/sbin/nft".into(), isolated_gpu: None, critical: true },
        Pid1ServiceSpec { name: "pipewire".into(), program: "/usr/bin/pipewire".into(), isolated_gpu: None, critical: false },
        Pid1ServiceSpec { name: "wayland-compositor".into(), program: "/usr/bin/dx".into(), isolated_gpu: Some("gpu0".into()), critical: true },
        Pid1ServiceSpec { name: "gpu0-rsi-broker".into(), program: "/usr/libexec/axon-gpu-broker".into(), isolated_gpu: Some("gpu0".into()), critical: true },
        Pid1ServiceSpec { name: "gpu1-prod-broker".into(), program: "/usr/libexec/axon-gpu-broker".into(), isolated_gpu: Some("gpu1".into()), critical: true },
    ]
}

/// Reap one zombie child (non-blocking). Returns number of reaped children.
pub fn reap_zombies_once() -> usize {
    let mut count = 0;
    loop {
        let mut status: libc::c_int = 0;
        let pid = unsafe { libc::waitpid(-1, &mut status, libc::WNOHANG) };
        if pid <= 0 { break; }
        count += 1;
    }
    count
}

/// Safe PID-1 poweroff / Firecracker exit guard.
///
/// STRICT invariant: if `std::process::id() != 1`, MUST return `Err` and NEVER
/// call `libc::reboot`. Only when we genuinely are PID 1 on Linux does it invoke
/// `sync()` + `reboot(...)` (`LINUX_REBOOT_CMD_RESTART` on Firecracker `reboot=k`
/// so the VMM exits cleanly with code 0, or `LINUX_REBOOT_CMD_POWER_OFF` on ACPI hosts).
#[cfg(target_os = "linux")]
pub fn poweroff_if_pid1() -> Result<(), String> {
    if std::process::id() != 1 {
        return Err("RefusingPoweroff: not PID 1".into());
    }
    let use_kbd_reset = std::fs::read_to_string("/proc/cmdline")
        .map(|s| s.split_whitespace().any(|tok| tok == "reboot=k"))
        .unwrap_or(false);
    let cmd = if use_kbd_reset {
        libc::LINUX_REBOOT_CMD_RESTART
    } else {
        libc::LINUX_REBOOT_CMD_POWER_OFF
    };
    unsafe {
        libc::sync();
        let ret = libc::reboot(cmd);
        if ret != 0 {
            let e = std::io::Error::last_os_error();
            return Err(format!("RefusingPoweroff: reboot syscall failed: {e}"));
        }
    }
    Ok(())
}

/// Non-Linux stub: always refuses.
#[cfg(not(target_os = "linux"))]
pub fn poweroff_if_pid1() -> Result<(), String> {
    Err("RefusingPoweroff: not PID 1".into())
}

/// Execute (or simulate) the PID-1 boot plan.
///
/// Refuses real mount syscalls unless `!simulate && std::process::id() == 1`.
/// If `ab_mgr` is `Some`, commits `booted_slot` as healthy.
pub fn boot_pid1_plan(
    simulate: bool,
    ab_mgr: Option<&mut AbBootManager>,
    booted_slot: BootSlot,
) -> Result<Pid1BootReceipt, String> {
    if !simulate && std::process::id() != 1 {
        return Err("refusing real mount syscalls: not PID 1 and not simulating".into());
    }

    // When we are real PID 1 on Linux, perform actual mount syscalls.
    #[cfg(target_os = "linux")]
    if !simulate && std::process::id() == 1 {
        for m in default_early_mounts() {
            let c_src = std::ffi::CString::new(m.source.as_str())
                .map_err(|e| format!("mount source CString: {e}"))?;
            let c_target = std::ffi::CString::new(m.target.as_str())
                .map_err(|e| format!("mount target CString: {e}"))?;
            let c_fstype = std::ffi::CString::new(m.fstype.as_str())
                .map_err(|e| format!("mount fstype CString: {e}"))?;
            // Ensure target directory exists.
            let _ = std::fs::create_dir_all(&m.target);
            let ret = unsafe {
                libc::mount(
                    c_src.as_ptr(),
                    c_target.as_ptr(),
                    c_fstype.as_ptr(),
                    0 as libc::c_ulong,
                    std::ptr::null(),
                )
            };
            if ret != 0 {
                let errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
                // EBUSY = already mounted by kernel (e.g. devtmpfs)
                if errno == EBUSY {
                    continue;
                }
                // ENODEV on devtmpfs = minimal microVM kernel; fall back to tmpfs on /dev.
                if errno == ENODEV && m.fstype == "devtmpfs" {
                    let c_tmp = std::ffi::CString::new("tmpfs").unwrap();
                    let _ = unsafe {
                        libc::mount(
                            c_tmp.as_ptr(),
                            c_target.as_ptr(),
                            c_tmp.as_ptr(),
                            0 as libc::c_ulong,
                            std::ptr::null(),
                        )
                    };
                    continue;
                }
                // ENODEV on cgroup2 = guest kernel lacks it, non-fatal
                if errno == ENODEV && m.fstype == "cgroup2" {
                    continue;
                }
                return Err(format!(
                    "mount {} on {} failed: errno {}",
                    m.fstype, m.target, errno
                ));
            }
        }
        // Ensure essential character devices (/dev/console, /dev/null, /dev/urandom) exist
        // and attach fd 0/1/2 to /dev/console if the kernel did not open an initial console.
        let devices: [(&str, u32, u32, libc::mode_t); 4] = [
            ("/dev/console", 5, 1, 0o600),
            ("/dev/null", 1, 3, 0o666),
            ("/dev/urandom", 1, 9, 0o666),
            ("/dev/kmsg", 1, 11, 0o666),
        ];
        for (path, major, minor, perm) in devices {
            if !Path::new(path).exists() {
                if let Ok(c_path) = std::ffi::CString::new(path) {
                    let dev = libc::makedev(major, minor);
                    unsafe {
                        let _ = libc::mknod(c_path.as_ptr(), libc::S_IFCHR | perm, dev);
                    }
                }
            }
        }
        if unsafe { libc::fcntl(1, libc::F_GETFD) } < 0 {
            if let Ok(c_con) = std::ffi::CString::new("/dev/console") {
                let fd = unsafe { libc::open(c_con.as_ptr(), libc::O_RDWR) };
                if fd >= 0 {
                    unsafe {
                        libc::dup2(fd, 0);
                        libc::dup2(fd, 1);
                        libc::dup2(fd, 2);
                        if fd > 2 {
                            libc::close(fd);
                        }
                    }
                }
            }
        }
    }

    if let Some(mgr) = ab_mgr {
        mgr.commit_boot_healthy(booted_slot)?;
    }

    let mounts = default_early_mounts();
    let services = default_modern_services();

    Ok(Pid1BootReceipt {
        pid: std::process::id(),
        simulated: simulate,
        mounts_planned: mounts,
        services_planned: services,
        active_slot: booted_slot,
        ready_marker: "AXOND_PID1_READY".into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stage4_ab_boot_rollback_and_pid1_supervisor() {
        // --- A/B boot rollback test ---
        let dir = std::env::temp_dir().join("axond_ab_boot_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let state_path = dir.join("boot_state.json");

        let mut mgr = AbBootManager::open(&state_path).unwrap();
        assert_eq!(mgr.state().active_slot, BootSlot::A);

        // Stage a new gen into SlotB (inactive)
        let staged = mgr.stage_inactive_slot("sha256rootfs", "sha256kernel", 2).unwrap();
        assert_eq!(staged.slot, BootSlot::B);
        assert_eq!(staged.generation, 1);
        assert_eq!(staged.tries_remaining, 2);

        // Select: picks pending B (tries 2->1)
        let boot = mgr.select_boot_slot().unwrap();
        assert_eq!(boot, BootSlot::B);

        // Exhaust tries: B -> A, B -> A again (0 tries)
        let boot2 = mgr.select_boot_slot().unwrap();
        assert_eq!(boot2, BootSlot::B);
        let boot3 = mgr.select_boot_slot().unwrap();
        // Tries exhausted -> automatic rollback to A
        assert_eq!(boot3, BootSlot::A);
        assert_eq!(mgr.state().rollback_count, 1);
        assert!(mgr.state().pending_slot.is_none());

        // --- Healthy commit + reload persistence ---
        let staged2 = mgr.stage_inactive_slot("sha256rootfs2", "sha256kernel2", 3).unwrap();
        assert_eq!(staged2.slot, BootSlot::B);
        let boot_sel = mgr.select_boot_slot().unwrap();
        assert_eq!(boot_sel, BootSlot::B);
        mgr.commit_boot_healthy(BootSlot::B).unwrap();
        assert_eq!(mgr.state().active_slot, BootSlot::B);
        assert!(mgr.state().slot_b.healthy);

        // Reload from disk
        let mgr2 = AbBootManager::open(&state_path).unwrap();
        assert_eq!(mgr2.state().active_slot, BootSlot::B);
        assert!(mgr2.state().slot_b.healthy);
        assert_eq!(mgr2.state().rollback_count, 1);

        // --- PID-1 supervisor plan (simulate) ---
        let receipt = boot_pid1_plan(true, None, BootSlot::B).unwrap();
        assert_eq!(receipt.ready_marker, "AXOND_PID1_READY");
        assert!(receipt.simulated);
        assert_eq!(receipt.mounts_planned.len(), 5);
        assert_eq!(receipt.services_planned.len(), 6);

        // Verify zero legacy services
        let legacy = ["systemd", "dbus", "snapd", "xorg", "pulseaudio"];
        for svc in &receipt.services_planned {
            assert!(!legacy.contains(&svc.name.as_str()),
                "legacy service found: {}", svc.name);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_wave_vm1_pid1_real_mount_guard_and_smoke_plan() {
        // 1. boot_pid1_plan(false, ...) fails closed when not PID 1.
        //    (We are never PID 1 in cargo test.)
        let real_result = boot_pid1_plan(false, None, BootSlot::A);
        assert!(real_result.is_err());
        assert!(real_result.unwrap_err().contains("refusing real mount syscalls"));

        // 2. poweroff_if_pid1() returns Err starting with "RefusingPoweroff".
        let po = poweroff_if_pid1();
        assert!(po.is_err());
        assert!(po.unwrap_err().starts_with("RefusingPoweroff"));

        // 3. boot_pid1_plan(true, ...) succeeds with ready_marker == "AXOND_PID1_READY".
        let receipt = boot_pid1_plan(true, None, BootSlot::A).unwrap();
        assert_eq!(receipt.ready_marker, "AXOND_PID1_READY");
        assert!(receipt.simulated);
        assert_eq!(receipt.active_slot, BootSlot::A);
    }
}
