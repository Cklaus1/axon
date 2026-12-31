//! Wave D0 — Universal Hardware Driver, Firmware & `modalias` Layer.
//!
//! Strictly READ-ONLY inspection of `/sys/bus/{pci,usb,hid,acpi}/devices/*/modalias`
//! and `/lib/modules/<release>/modules.alias` (never invokes `modprobe`/`rmmod`,
//! never writes `/sys`, and never sends any workload to any GPU).
//!
//! Produces deterministic, SHA-256-digested hardware & firmware pack plans for
//! content-addressed `PkgLayerStore` layers (`fw-amdgpu`, `fw-nvidia`, `fw-intel-wifi`,
//! `fw-sof-audio`, `mesa-vulkan`, `nvidia-icd`, `ubuntu-host-inherit`) and A/B
//! `hw-freeze` manifests (Slot A: machine-tailored minimal drivers; Slot B: universal recovery).

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const HW_PLAN_SCHEMA: &str = "axon.os.hw_plan/1";
pub const UNIVERSAL_RECOVERY_PACK: &str = "fw-universal-recovery";

fn sha256_hex(bytes: &[u8]) -> String {
    let d = Sha256::digest(bytes);
    let mut out = String::with_capacity(d.len() * 2);
    for b in d {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Iterative O(n*m) wildcard glob matcher supporting `*` and `?` (exact Linux `modules.alias` rules).
pub fn modalias_glob_match(pattern: &str, text: &str) -> bool {
    let p = pattern.as_bytes();
    let t = text.as_bytes();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_p = usize::MAX;
    let mut star_t = 0usize;

    while ti < t.len() {
        if pi < p.len() && p[pi] == b'*' {
            star_p = pi;
            star_t = ti;
            pi += 1;
        } else if pi < p.len() && (p[pi] == b'?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if star_p != usize::MAX {
            star_t += 1;
            pi = star_p + 1;
            ti = star_t;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HwDevice {
    pub bus: String,
    pub sysfs_name: String,
    pub modalias: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pci_vendor: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pci_class: Option<String>,
}

/// Read-only walk of `<sys_bus_root>/{pci,usb,hid,acpi}/devices/*/modalias`.
pub fn scan_sysfs_modalias(sys_bus_root: &Path) -> Vec<HwDevice> {
    let mut out = Vec::new();
    for bus in ["pci", "usb", "hid", "acpi"] {
        let base = sys_bus_root.join(bus).join("devices");
        let Ok(rd) = fs::read_dir(&base) else { continue };
        let mut entries: Vec<_> = rd.flatten().collect();
        entries.sort_by_key(|e| e.file_name());
        for ent in entries {
            let path = ent.path();
            let modalias_path = path.join("modalias");
            let Ok(raw) = fs::read_to_string(&modalias_path) else { continue };
            let modalias = raw.trim().to_string();
            if modalias.is_empty() {
                continue;
            }
            let (pci_vendor, pci_class) = if bus == "pci" {
                let v = fs::read_to_string(path.join("vendor"))
                    .ok()
                    .map(|s| s.trim().to_ascii_lowercase())
                    .filter(|s| !s.is_empty());
                let c = fs::read_to_string(path.join("class"))
                    .ok()
                    .map(|s| s.trim().to_ascii_lowercase())
                    .filter(|s| !s.is_empty());
                (v, c)
            } else {
                (None, None)
            };
            out.push(HwDevice {
                bus: bus.to_string(),
                sysfs_name: ent.file_name().to_string_lossy().to_string(),
                modalias,
                pci_vendor,
                pci_class,
            });
        }
    }
    out
}

/// Read-only probe of the live host's `/sys/bus` (never touches GPU compute or writes `/sys`).
pub fn probe_live_devices() -> Vec<HwDevice> {
    scan_sysfs_modalias(Path::new("/sys/bus"))
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AliasRule {
    pub pattern: String,
    pub module: String,
}

/// Parse Linux `modules.alias` (`alias <modalias_glob> <module>`).
pub fn parse_modules_alias(text: &str) -> Vec<AliasRule> {
    let mut out = Vec::new();
    for line in text.lines() {
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        let Some(rest) = l.strip_prefix("alias ") else { continue };
        let mut parts = rest.split_whitespace();
        if let (Some(pattern), Some(module)) = (parts.next(), parts.next()) {
            out.push(AliasRule {
                pattern: pattern.to_string(),
                module: module.to_string(),
            });
        }
    }
    out
}

/// Resolve all matching kernel modules for `modalias` from a `modules.alias` table.
pub fn resolve_modalias_all(modalias: &str, table: &[AliasRule]) -> Vec<String> {
    let mut out = Vec::new();
    for r in table {
        if modalias_glob_match(&r.pattern, modalias) && !out.contains(&r.module) {
            out.push(r.module.clone());
        }
    }
    out
}

/// Resolve the active running kernel's read-only `modules.alias` path, if present.
pub fn default_host_modules_alias() -> Option<PathBuf> {
    if let Ok(osrel) = fs::read_to_string("/proc/sys/kernel/osrelease") {
        let kver = osrel.trim();
        if !kver.is_empty() {
            let p = PathBuf::from(format!("/lib/modules/{kver}/modules.alias"));
            if p.is_file() {
                return Some(p);
            }
        }
    }
    let fallback = PathBuf::from("/etc/modules.alias");
    if fallback.is_file() {
        return Some(fallback);
    }
    None
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwarePackPlan {
    pub schema: String,
    pub mode: String,
    pub detected_device_count: usize,
    pub gpu_vendors: Vec<String>,
    pub matched_modules: Vec<String>,
    pub firmware_packs: Vec<String>,
    pub userspace_icds: Vec<String>,
    pub slot_a_freeze_modules: Vec<String>,
    pub slot_b_recovery_pack: String,
    pub plan_sha256: String,
}

fn pci_vendor_from_modalias(m: &str) -> Option<String> {
    let rest = m.strip_prefix("pci:v")?;
    if rest.len() >= 8 {
        let raw = rest[..8].trim_start_matches('0').to_ascii_lowercase();
        if !raw.is_empty() {
            return Some(format!("0x{raw}"));
        }
    }
    None
}

fn is_pci_display_device(dev: &HwDevice) -> bool {
    if let Some(ref cls) = dev.pci_class {
        // PCI base class 0x03xxxx = Display controller (VGA / 3D / Display)
        if cls.starts_with("0x03") {
            return true;
        }
    }
    // Modalias format includes `bc03` for display controller base class.
    dev.modalias.contains("bc03")
}

/// Build a deterministic content-addressed hardware driver, firmware, GPU ICD, and A/B
/// `hw-freeze` plan from probed devices and an optional `modules.alias` rule table.
pub fn build_hw_plan(
    devices: &[HwDevice],
    alias_rules: &[AliasRule],
    standalone: bool,
) -> HardwarePackPlan {
    let mut matched_modules = BTreeSet::new();
    let mut firmware_packs = BTreeSet::new();
    let mut userspace_icds = BTreeSet::new();
    let mut gpu_vendors = BTreeSet::new();

    for dev in devices {
        for m in resolve_modalias_all(&dev.modalias, alias_rules) {
            matched_modules.insert(m);
        }
        let vendor = dev
            .pci_vendor
            .clone()
            .or_else(|| pci_vendor_from_modalias(&dev.modalias));
        if dev.bus == "pci" && is_pci_display_device(dev) {
            match vendor.as_deref() {
                Some("0x1002") => {
                    gpu_vendors.insert("amd".to_string());
                    matched_modules.insert("amdgpu".to_string());
                    firmware_packs.insert("fw-amdgpu".to_string());
                    userspace_icds.insert("mesa-vulkan".to_string());
                }
                Some("0x10de") => {
                    gpu_vendors.insert("nvidia".to_string());
                    matched_modules.insert("nvidia_open".to_string());
                    firmware_packs.insert("fw-nvidia".to_string());
                    userspace_icds.insert("nvidia-icd".to_string());
                    userspace_icds.insert("nvidia-open-kmod".to_string());
                }
                Some("0x8086") => {
                    gpu_vendors.insert("intel".to_string());
                    matched_modules.insert("i915".to_string());
                    firmware_packs.insert("fw-intel-gpu".to_string());
                    userspace_icds.insert("mesa-vulkan".to_string());
                }
                Some("0x1af4") => {
                    gpu_vendors.insert("virtio".to_string());
                    matched_modules.insert("virtio_gpu".to_string());
                    userspace_icds.insert("mesa-vulkan".to_string());
                }
                _ => {}
            }
        }
    }

    // Map matched kernel modules to their content-addressed firmware packs.
    for m in &matched_modules {
        let ml = m.to_ascii_lowercase();
        if ml.starts_with("amdgpu") {
            firmware_packs.insert("fw-amdgpu".to_string());
            userspace_icds.insert("mesa-vulkan".to_string());
        } else if ml.starts_with("nvidia") {
            firmware_packs.insert("fw-nvidia".to_string());
            userspace_icds.insert("nvidia-icd".to_string());
        } else if ml == "i915" || ml == "xe" {
            firmware_packs.insert("fw-intel-gpu".to_string());
            userspace_icds.insert("mesa-vulkan".to_string());
        } else if ml.starts_with("iwlwifi") {
            firmware_packs.insert("fw-intel-wifi".to_string());
        } else if ml.starts_with("rtw89") || ml.starts_with("rtl") || ml == "r8169" {
            firmware_packs.insert("fw-realtek-net".to_string());
        } else if ml.starts_with("mt79") {
            firmware_packs.insert("fw-mediatek-wifi".to_string());
        } else if ml.starts_with("ath11k") || ml.starts_with("ath12k") {
            firmware_packs.insert("fw-qualcomm-wifi".to_string());
        } else if ml.starts_with("snd_sof") || ml.starts_with("snd_hda") {
            firmware_packs.insert("fw-sof-audio".to_string());
        } else if ml.starts_with("btusb") || ml.starts_with("btintel") || ml.starts_with("btrtl") {
            firmware_packs.insert("fw-bluetooth".to_string());
        }
    }

    let mode = if standalone {
        "standalone-modular".to_string()
    } else {
        firmware_packs.insert("ubuntu-host-inherit".to_string());
        "ubuntu-host-inherit".to_string()
    };

    let matched_vec: Vec<String> = matched_modules.into_iter().collect();
    let fw_vec: Vec<String> = firmware_packs.into_iter().collect();
    let icd_vec: Vec<String> = userspace_icds.into_iter().collect();
    let gpu_vec: Vec<String> = gpu_vendors.into_iter().collect();
    let slot_a_freeze_modules = matched_vec.clone();
    let slot_b_recovery_pack = UNIVERSAL_RECOVERY_PACK.to_string();

    let mut h = Sha256::new();
    h.update(HW_PLAN_SCHEMA.as_bytes());
    h.update(b"\0");
    h.update(mode.as_bytes());
    h.update(b"\0");
    for item in matched_vec
        .iter()
        .chain(fw_vec.iter())
        .chain(icd_vec.iter())
        .chain(gpu_vec.iter())
    {
        h.update(item.as_bytes());
        h.update(b"\n");
    }
    h.update(slot_b_recovery_pack.as_bytes());
    let plan_sha256 = sha256_hex(&h.finalize());

    HardwarePackPlan {
        schema: HW_PLAN_SCHEMA.to_string(),
        mode,
        detected_device_count: devices.len(),
        gpu_vendors: gpu_vec,
        matched_modules: matched_vec,
        firmware_packs: fw_vec,
        userspace_icds: icd_vec,
        slot_a_freeze_modules,
        slot_b_recovery_pack,
        plan_sha256,
    }
}

/// Build a read-only hardware plan for the current host (optionally loading its `modules.alias`).
pub fn plan_live_host(standalone: bool) -> HardwarePackPlan {
    let devices = probe_live_devices();
    let rules = default_host_modules_alias()
        .and_then(|p| fs::read_to_string(p).ok())
        .map(|txt| parse_modules_alias(&txt))
        .unwrap_or_default();
    build_hw_plan(&devices, &rules, standalone)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wave_d0_modalias_matching_icd_and_hw_freeze() {
        // 1. Iterative wildcard `*` and `?` matching
        assert!(modalias_glob_match("pci:v00001002d*bc03*", "pci:v00001002d00001586sv00001002sd00000124bc03sc80i00"));
        assert!(modalias_glob_match("pci:v000010DEd00002B??*", "pci:v000010DEd00002B85sv000010DEsd00001234bc03sc00i00"));
        assert!(!modalias_glob_match("pci:v000010DEd00002B??", "pci:v00001002d00001586"));
        assert!(modalias_glob_match("usb:v8087p0033*", "usb:v8087p0033d0000dcE0dsc01dp01"));

        // 2. Simulated sysfs + modules.alias -> GPU ICDs, firmware packs, and Slot A/B hw-freeze
        let alias_txt = "\
# synthetic desktop modules.alias
alias pci:v00001002d*bc03* amdgpu
alias pci:v00008086d00002725* iwlwifi
alias pci:v000010ECd00008168* r8169
alias pci:v00008086d000051C8* snd_sof_pci_intel_tgl
alias usb:v8087p0033* btusb
alias pci:v0000DEADd0000BEEF* unused_rare_driver
";
        let rules = parse_modules_alias(alias_txt);
        assert_eq!(rules.len(), 6);

        let devices = vec![
            HwDevice {
                bus: "pci".into(),
                sysfs_name: "0000:c1:00.0".into(),
                modalias: "pci:v00001002d00001586sv00001002sd00000124bc03sc80i00".into(),
                pci_vendor: Some("0x1002".into()),
                pci_class: Some("0x038000".into()),
            },
            HwDevice {
                bus: "pci".into(),
                sysfs_name: "0000:01:00.0".into(),
                modalias: "pci:v000010DEd00002BB1sv000010DEsd00000000bc03sc00i00".into(),
                pci_vendor: Some("0x10de".into()),
                pci_class: Some("0x030000".into()),
            },
            HwDevice {
                bus: "pci".into(),
                sysfs_name: "0000:02:00.0".into(),
                modalias: "pci:v00008086d00002725sv00008086sd00000024bc02sc80i00".into(),
                pci_vendor: Some("0x8086".into()),
                pci_class: Some("0x028000".into()),
            },
            HwDevice {
                bus: "pci".into(),
                sysfs_name: "0000:00:1f.3".into(),
                modalias: "pci:v00008086d000051C8sv00001028sd00000001bc04sc01i00".into(),
                pci_vendor: Some("0x8086".into()),
                pci_class: Some("0x040100".into()),
            },
            HwDevice {
                bus: "usb".into(),
                sysfs_name: "1-4:1.0".into(),
                modalias: "usb:v8087p0033d0000dcE0dsc01dp01".into(),
                pci_vendor: None,
                pci_class: None,
            },
        ];

        let plan_standalone = build_hw_plan(&devices, &rules, true);
        assert_eq!(plan_standalone.schema, HW_PLAN_SCHEMA);
        assert_eq!(plan_standalone.mode, "standalone-modular");
        assert!(plan_standalone.gpu_vendors.contains(&"amd".to_string()));
        assert!(plan_standalone.gpu_vendors.contains(&"nvidia".to_string()));
        assert!(plan_standalone.userspace_icds.contains(&"mesa-vulkan".to_string()));
        assert!(plan_standalone.userspace_icds.contains(&"nvidia-icd".to_string()));
        assert!(plan_standalone.firmware_packs.contains(&"fw-amdgpu".to_string()));
        assert!(plan_standalone.firmware_packs.contains(&"fw-nvidia".to_string()));
        assert!(plan_standalone.firmware_packs.contains(&"fw-intel-wifi".to_string()));
        assert!(plan_standalone.firmware_packs.contains(&"fw-sof-audio".to_string()));
        assert!(plan_standalone.firmware_packs.contains(&"fw-bluetooth".to_string()));
        assert!(!plan_standalone.firmware_packs.contains(&"ubuntu-host-inherit".to_string()));
        // hw-freeze prunes undetected modules out of Slot A while preserving Slot B recovery!
        assert!(plan_standalone.slot_a_freeze_modules.contains(&"amdgpu".to_string()));
        assert!(plan_standalone.slot_a_freeze_modules.contains(&"iwlwifi".to_string()));
        assert!(!plan_standalone.slot_a_freeze_modules.contains(&"unused_rare_driver".to_string()));
        assert_eq!(plan_standalone.slot_b_recovery_pack, UNIVERSAL_RECOVERY_PACK);
        assert_eq!(plan_standalone.plan_sha256.len(), 64);

        // Overlay mode includes ubuntu-host-inherit
        let plan_overlay = build_hw_plan(&devices, &rules, false);
        assert_eq!(plan_overlay.mode, "ubuntu-host-inherit");
        assert!(plan_overlay.firmware_packs.contains(&"ubuntu-host-inherit".to_string()));
        assert_ne!(plan_overlay.plan_sha256, plan_standalone.plan_sha256);
    }

    #[test]
    fn test_wave_d0_live_readonly_host_probe() {
        let plan = plan_live_host(false);
        assert_eq!(plan.schema, HW_PLAN_SCHEMA);
        assert!(
            plan.detected_device_count > 0,
            "live read-only /sys/bus probe should detect host devices"
        );
        assert_eq!(plan.slot_b_recovery_pack, UNIVERSAL_RECOVERY_PACK);
        assert_eq!(plan.plan_sha256.len(), 64);
        eprintln!(
            "WAVE_D0_HOST_PROBE devices={} gpus={:?} modules={} fw_packs={:?} icds={:?}",
            plan.detected_device_count,
            plan.gpu_vendors,
            plan.matched_modules.len(),
            plan.firmware_packs,
            plan.userspace_icds
        );
    }
}
