//! Unified Axon OS Installer Core (`axon-install` & `axond install`, Option A + D).
//!
//! Supports all 6 install modes with strict host safety locks and clean Ubuntu rollback:
//! - `workstation`    — Full A/B immutable rootfs (`slot_a`/`slot_b`) + Btrfs Worlds + Wayland + Ubuntu Compat World
//! - `dual_boot`      — Side-by-side install preserving Ubuntu as automatic `Slot B` rollback fallback
//! - `overlay`        — Zero-reboot in-place install inside a self-contained prefix with `rollback_manifest.json`
//! - `compute_node`   — Headless dual-GPU (`gpu0` RSI ⊥ `gpu1` prod) isolated brokers, zero desktop bloat
//! - `stateless_ram`  — Ephemeral RAM-only SquashFS + `axond` session with zero disk writes
//! - `fleet_blueprint`— Content-addressed SHA-256 `MachineBlueprint` deterministic clone

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::ab_boot::{AbBootManager, BootSlot};
use crate::gpu_broker::{GpuBrokerPlane, GpuBrokerSpec};
use crate::pkg_store::PkgLayerStore;
use crate::task::landlock_abi_version;
use crate::world::WorldManager;

pub const BLUEPRINT_SCHEMA: &str = "axon.os.blueprint/1";
pub const ROLLBACK_SCHEMA: &str = "axon.os.rollback/1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InstallMode {
    Workstation,
    DualBoot,
    Overlay,
    ComputeNode,
    StatelessRam,
    FleetBlueprint,
    #[serde(rename = "kvm_microvm")]
    KvmMicroVm,
    #[serde(rename = "browser_pod")]
    BrowserPod,
}

impl InstallMode {
    pub fn from_str_cli(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "1" | "workstation" => Ok(Self::Workstation),
            "2" | "dual-boot" | "dual_boot" | "dualboot" => Ok(Self::DualBoot),
            "3" | "overlay" => Ok(Self::Overlay),
            "4" | "compute" | "compute-node" | "compute_node" => Ok(Self::ComputeNode),
            "5" | "ram" | "stateless" | "stateless-ram" | "stateless_ram" => Ok(Self::StatelessRam),
            "6" | "fleet" | "blueprint" | "fleet-blueprint" | "fleet_blueprint" => {
                Ok(Self::FleetBlueprint)
            }
            "7" | "vm" | "microvm" | "kvm" | "kvm-microvm" | "kvm_microvm" => {
                Ok(Self::KvmMicroVm)
            }
            "8" | "pod" | "browser" | "browser-pod" | "browser_pod" | "wasm" => {
                Ok(Self::BrowserPod)
            }
            other => Err(format!(
                "unknown install mode `{other}` (expected workstation|dual-boot|overlay|compute|ram|fleet|vm|pod)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Workstation => "workstation",
            Self::DualBoot => "dual_boot",
            Self::Overlay => "overlay",
            Self::ComputeNode => "compute_node",
            Self::StatelessRam => "stateless_ram",
            Self::FleetBlueprint => "fleet_blueprint",
            Self::KvmMicroVm => "kvm_microvm",
            Self::BrowserPod => "browser_pod",
        }
    }
}

// ============================================================================
// 1. Read-Only Host Hardware & Silicon Prober (Zero GPU Load)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareProbe {
    pub cpu_cores: usize,
    pub has_avx2: bool,
    pub has_avx512: bool,
    pub total_ram_mib: u64,
    pub iommu_groups: usize,
    pub landlock_abi: Option<i32>,
    pub cgroup_v2: bool,
    pub drm_cards: Vec<String>,
    pub recommended_mode: InstallMode,
    pub metal_target_hint: String,
    pub has_kvm: bool,
    pub has_firecracker: bool,
    pub has_qemu: bool,
    pub recommended_hypervisor: String,
    pub has_wasmtime: bool,
}

impl HardwareProbe {
    /// Strictly read-only host hardware inspection (never sends load to any GPU).
    pub fn probe_host() -> Self {
        let cpuinfo = fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
        let cpu_cores = cpuinfo
            .lines()
            .filter(|l| l.starts_with("processor"))
            .count()
            .max(1);
        let flags_line = cpuinfo
            .lines()
            .find(|l| l.starts_with("flags"))
            .unwrap_or("");
        let has_avx2 = flags_line.split_whitespace().any(|f| f == "avx2");
        let has_avx512 = flags_line.split_whitespace().any(|f| f == "avx512f");

        let meminfo = fs::read_to_string("/proc/meminfo").unwrap_or_default();
        let total_ram_kib = meminfo
            .lines()
            .find(|l| l.starts_with("MemTotal:"))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(0);
        let total_ram_mib = total_ram_kib / 1024;

        let iommu_groups = fs::read_dir("/sys/kernel/iommu_groups")
            .map(|rd| rd.filter_map(Result::ok).count())
            .unwrap_or(0);

        let landlock_abi = landlock_abi_version();
        let cgroup_v2 = Path::new("/sys/fs/cgroup/cgroup.controllers").exists();

        let mut drm_cards: Vec<String> = fs::read_dir("/sys/class/drm")
            .map(|rd| {
                rd.filter_map(Result::ok)
                    .map(|e| e.file_name().to_string_lossy().into_owned())
                    .filter(|name| {
                        name.starts_with("card")
                            && name.len() > 4
                            && name[4..].bytes().all(|b| b.is_ascii_digit())
                    })
                    .collect()
            })
            .unwrap_or_default();
        drm_cards.sort();

        let recommended_mode = if drm_cards.len() >= 2 {
            InstallMode::ComputeNode
        } else {
            InstallMode::Workstation
        };

        let metal_target_hint = if has_avx512 {
            "x86_64-avx512".to_string()
        } else if has_avx2 {
            "x86_64-avx2".to_string()
        } else {
            "x86_64-base".to_string()
        };

        let has_kvm = Path::new("/dev/kvm").exists();
        let path_dirs: Vec<std::path::PathBuf> = std::env::var_os("PATH")
            .map(|p| std::env::split_paths(&p).collect())
            .unwrap_or_default();
        let which_in_path = |bin: &str| -> bool {
            path_dirs.iter().any(|dir| dir.join(bin).is_file())
        };
        let has_firecracker = ["/usr/local/bin/firecracker", "/usr/bin/firecracker"]
            .iter()
            .any(|p| Path::new(p).is_file())
            || which_in_path("firecracker");
        let has_qemu = ["/usr/bin/qemu-system-x86_64", "/usr/local/bin/qemu-system-x86_64"]
            .iter()
            .any(|p| Path::new(p).is_file())
            || which_in_path("qemu-system-x86_64");
        let recommended_hypervisor = if has_firecracker {
            "firecracker"
        } else if has_qemu {
            "qemu"
        } else {
            "none"
        };

        Self {
            cpu_cores,
            has_avx2,
            has_avx512,
            total_ram_mib,
            iommu_groups,
            landlock_abi,
            cgroup_v2,
            drm_cards,
            recommended_mode,
            metal_target_hint,
            has_kvm,
            has_firecracker,
            has_qemu,
            recommended_hypervisor: recommended_hypervisor.to_string(),
            has_wasmtime: crate::pod::find_wasmtime().is_some(),
        }
    }
}

// ============================================================================
// 2. A/B Partition & Install Planner + Ironclad Disk Safety Lock
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartitionSpec {
    pub name: String,
    pub size_mib: Option<u64>,
    pub fs_type: String,
    pub mount_point: String,
    pub read_only: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstallPlan {
    pub mode: InstallMode,
    pub target_disk: Option<String>,
    pub prefix_dir: PathBuf,
    pub dry_run: bool,
    pub partitions: Vec<PartitionSpec>,
    pub services: Vec<String>,
    pub gpu_isolation: Vec<GpuBrokerSpec>,
    pub enable_ubuntu_compat: bool,
    pub ubuntu_rollback_slot: Option<String>,
    pub kernel_config_path: String,
}

fn default_ab_partitions() -> Vec<PartitionSpec> {
    vec![
        PartitionSpec {
            name: "axon_efi".into(),
            size_mib: Some(512),
            fs_type: "vfat".into(),
            mount_point: "/boot/efi".into(),
            read_only: false,
        },
        PartitionSpec {
            name: "axon_slot_a".into(),
            size_mib: Some(8192),
            fs_type: "squashfs".into(),
            mount_point: "/".into(),
            read_only: true,
        },
        PartitionSpec {
            name: "axon_slot_b".into(),
            size_mib: Some(8192),
            fs_type: "squashfs".into(),
            mount_point: "/".into(),
            read_only: true,
        },
        PartitionSpec {
            name: "axon_worlds".into(),
            size_mib: None,
            fs_type: "btrfs".into(),
            mount_point: "/var/lib/axon/worlds".into(),
            read_only: false,
        },
    ]
}

fn default_dual_gpu_specs() -> Vec<GpuBrokerSpec> {
    let plane = GpuBrokerPlane::default_dual_gpu();
    let mut out = Vec::new();
    for dev in ["gpu0", "gpu1"] {
        if let Some(spec) = plane.broker_spec(dev) {
            out.push(spec.clone());
        }
    }
    out
}

pub fn build_install_plan(
    mode: InstallMode,
    target_disk: Option<&str>,
    prefix_dir: &Path,
    _probe: &HardwareProbe,
) -> Result<InstallPlan, String> {
    let clean_disk = target_disk
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from);

    let (partitions, services, enable_ubuntu_compat, ubuntu_rollback_slot) = match mode {
        InstallMode::Workstation => {
            if clean_disk.is_none() {
                return Err("Workstation mode requires --disk <device>".into());
            }
            (
                default_ab_partitions(),
                vec![
                    "axond".into(),
                    "iwd".into(),
                    "nftables-wireguard".into(),
                    "pipewire".into(),
                    "wayland-compositor".into(),
                    "gpu0-rsi-broker".into(),
                    "gpu1-prod-broker".into(),
                ],
                true,
                None,
            )
        }
        InstallMode::DualBoot => {
            if clean_disk.is_none() {
                return Err("DualBoot mode requires --disk <device>".into());
            }
            (
                vec![
                    PartitionSpec {
                        name: "existing_efi_shared".into(),
                        size_mib: None,
                        fs_type: "vfat".into(),
                        mount_point: "/boot/efi".into(),
                        read_only: false,
                    },
                    PartitionSpec {
                        name: "axon_slot_a".into(),
                        size_mib: Some(8192),
                        fs_type: "squashfs".into(),
                        mount_point: "/".into(),
                        read_only: true,
                    },
                    PartitionSpec {
                        name: "axon_worlds".into(),
                        size_mib: None,
                        fs_type: "btrfs".into(),
                        mount_point: "/var/lib/axon/worlds".into(),
                        read_only: false,
                    },
                ],
                vec![
                    "axond".into(),
                    "iwd".into(),
                    "nftables-wireguard".into(),
                    "pipewire".into(),
                    "wayland-compositor".into(),
                    "gpu0-rsi-broker".into(),
                    "gpu1-prod-broker".into(),
                ],
                true,
                Some("slot_b:existing_ubuntu_root".into()),
            )
        }
        InstallMode::Overlay => (
            Vec::new(),
            vec![
                "axond-overlay".into(),
                "gpu0-rsi-broker".into(),
                "gpu1-prod-broker".into(),
            ],
            true,
            Some("ubuntu_host_in_place_manifest_rollback".into()),
        ),
        InstallMode::ComputeNode => {
            if clean_disk.is_none() {
                return Err("ComputeNode mode requires --disk <device>".into());
            }
            (
                default_ab_partitions(),
                vec![
                    "axond".into(),
                    "nftables-wireguard".into(),
                    "gpu0-rsi-broker".into(),
                    "gpu1-prod-broker".into(),
                ],
                false,
                None,
            )
        }
        InstallMode::StatelessRam => (
            Vec::new(),
            vec![
                "axond".into(),
                "iwd".into(),
                "nftables-wireguard".into(),
                "gpu0-rsi-broker".into(),
            ],
            true,
            None,
        ),
        InstallMode::KvmMicroVm => (
            Vec::new(),
            vec!["axond".into(), "firecracker-or-qemu-vm".into()],
            false,
            Some("vm_bundle_prefix_delete".into()),
        ),
        InstallMode::BrowserPod => (
            Vec::new(),
            vec!["axon-pod-wasm".into()],
            false,
            Some("pod_bundle_prefix_delete".into()),
        ),
        InstallMode::FleetBlueprint => {
            let parts = if clean_disk.is_some() {
                default_ab_partitions()
            } else {
                Vec::new()
            };
            (
                parts,
                vec![
                    "axond".into(),
                    "nftables-wireguard".into(),
                    "gpu0-rsi-broker".into(),
                    "gpu1-prod-broker".into(),
                ],
                true,
                None,
            )
        }
    };

    Ok(InstallPlan {
        mode,
        target_disk: clean_disk,
        prefix_dir: prefix_dir.to_path_buf(),
        dry_run: true,
        partitions,
        services,
        gpu_isolation: default_dual_gpu_specs(),
        enable_ubuntu_compat,
        ubuntu_rollback_slot,
        kernel_config_path: "os/kernel/axon_modern_x86_64.config".into(),
    })
}

/// Ironclad safety lock guarding destructive disk operations.
pub fn validate_disk_write_guard(
    plan: &InstallPlan,
    confirm_disk: Option<&str>,
) -> Result<(), String> {
    if plan.dry_run {
        return Err("DryRunOnly: refusing disk write while plan.dry_run is true".into());
    }
    let Some(target) = plan.target_disk.as_deref() else {
        return Err("NoTargetDisk: plan has no target_disk".into());
    };
    if confirm_disk != Some(target) {
        return Err(format!(
            "DiskConfirmationMismatch: pass --confirm-disk {target} to authorize destructive write"
        ));
    }
    Ok(())
}

// ============================================================================
// 3. Tamper-Proof MachineBlueprint & Ubuntu RollbackManifest
// ============================================================================

fn sha256_hex(bytes: &[u8]) -> String {
    let d = Sha256::digest(bytes);
    let mut out = String::with_capacity(d.len() * 2);
    for b in d {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MachineBlueprint {
    pub schema: String,
    pub mode: InstallMode,
    pub metal_target_hint: String,
    pub active_profile: String,
    pub layer_digests: Vec<String>,
    pub ab_slot_a_sha256: String,
    pub gpu_brokers: Vec<GpuBrokerSpec>,
    pub enable_ubuntu_compat: bool,
    pub blueprint_sha256: String,
}

impl MachineBlueprint {
    pub fn compute_digest(&self) -> String {
        let canonical = serde_json::json!([
            &self.schema,
            self.mode.as_str(),
            &self.metal_target_hint,
            &self.active_profile,
            &self.layer_digests,
            &self.ab_slot_a_sha256,
            &self.gpu_brokers,
            self.enable_ubuntu_compat,
        ]);
        let bytes = serde_json::to_vec(&canonical).unwrap_or_default();
        sha256_hex(&bytes)
    }

    pub fn verify(&self) -> Result<(), String> {
        if self.schema != BLUEPRINT_SCHEMA {
            return Err(format!(
                "BlueprintSchemaMismatch: expected {BLUEPRINT_SCHEMA}, got `{}`",
                self.schema
            ));
        }
        let expected = self.compute_digest();
        if self.blueprint_sha256 != expected {
            return Err(format!(
                "BlueprintTampered: expected sha256 `{expected}`, got `{}`",
                self.blueprint_sha256
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RollbackManifest {
    pub schema: String,
    pub mode: InstallMode,
    pub prefix_dir: PathBuf,
    pub worlds_dir: PathBuf,
    pub managed_paths: Vec<PathBuf>,
    pub host_ubuntu_untouched: bool,
    pub fallback_boot_target: Option<String>,
    pub manifest_sha256: String,
}

impl RollbackManifest {
    pub fn compute_digest(&self) -> String {
        let canonical = serde_json::json!([
            &self.schema,
            self.mode.as_str(),
            &self.prefix_dir,
            &self.worlds_dir,
            &self.managed_paths,
            self.host_ubuntu_untouched,
            &self.fallback_boot_target,
        ]);
        let bytes = serde_json::to_vec(&canonical).unwrap_or_default();
        sha256_hex(&bytes)
    }

    pub fn verify(&self) -> Result<(), String> {
        if self.schema != ROLLBACK_SCHEMA {
            return Err(format!(
                "RollbackSchemaMismatch: expected {ROLLBACK_SCHEMA}, got `{}`",
                self.schema
            ));
        }
        let expected = self.compute_digest();
        if self.manifest_sha256 != expected {
            return Err("RollbackManifestTampered: sha256 mismatch".into());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RollbackReceipt {
    pub prefix_dir: PathBuf,
    pub removed_paths: usize,
    pub preserved_worlds_dir: Option<PathBuf>,
    pub host_ubuntu_restored: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OverlayInstallReceipt {
    pub prefix_dir: PathBuf,
    pub mode: InstallMode,
    pub world_root: PathBuf,
    pub pkg_store_root: PathBuf,
    pub ab_state_path: PathBuf,
    pub blueprint_path: PathBuf,
    pub rollback_manifest_path: PathBuf,
    pub blueprint: MachineBlueprint,
    pub metal_prewarm_passed: bool,
    pub metal_prewarm_us: Option<u64>,
}

fn prewarm_silicon_verifier() -> (bool, Option<u64>) {
    #[cfg(feature = "metal")]
    {
        let src = r#"
@metal(target = "x86_64", abi = "sysv64", features = ["cmov"], no_frame = true, refines = prewarm_step)
fn prewarm_step_metal(x: gp<i64> @reg(rdi)) -> gp<i64> {
    let half: gp<i64> = sar(x, 1);
    let odd: gp<i64> = lea_affine(x, 3, 1);
    let is_even = test_zero(x, 1);
    let res: gp<i64> = select(is_even, half, odd);
    return res;
}
"#;
        let t0 = std::time::Instant::now();
        match axon_metal::parse_metal_source("installer_prewarm", src) {
            Ok(m) => {
                let rep = axon_metal::verify::verify_module(&m, None, false);
                (rep.passed, Some(t0.elapsed().as_micros() as u64))
            }
            Err(_) => (false, Some(t0.elapsed().as_micros() as u64)),
        }
    }
    #[cfg(not(feature = "metal"))]
    {
        (false, None)
    }
}

/// Safely install Axon OS into a self-contained prefix (`Mode 3: Zero-Reboot Overlay`).
/// Never modifies host `/usr`, `/etc`, `/boot`, `apt`, or `cere-t4.service`.
/// Always writes `rollback_manifest.json` so `rollback_overlay_to_ubuntu` can cleanly revert.
pub fn execute_overlay_install(
    prefix_dir: &Path,
    seed_dir: Option<&Path>,
    mode: InstallMode,
    probe: &HardwareProbe,
) -> Result<OverlayInstallReceipt, String> {
    fs::create_dir_all(prefix_dir)
        .map_err(|e| format!("create prefix `{}` failed: {e}", prefix_dir.display()))?;

    let world_root = prefix_dir.join("worlds");
    let pkg_store_root = prefix_dir.join("pkg_store");
    let ab_state_path = prefix_dir.join("ab_boot_state.json");
    let blueprint_path = prefix_dir.join("blueprint.json");
    let rollback_manifest_path = prefix_dir.join("rollback_manifest.json");

    let _worlds = WorldManager::open(&world_root, seed_dir)
        .map_err(|e| format!("init WorldManager failed: {e}"))?;
    let mut store = PkgLayerStore::open(&pkg_store_root)
        .map_err(|e| format!("init PkgLayerStore failed: {e}"))?;

    let layer_manifest = if let Some(seed) = seed_dir {
        store.ingest_dir("axon-seed", "0.3.0", seed)?
    } else {
        let tmp_base = prefix_dir.join(".base_layer_src");
        fs::create_dir_all(&tmp_base).map_err(|e| e.to_string())?;
        fs::write(
            tmp_base.join("axon-release"),
            format!(
                "NAME=\"Axon OS\"\nVERSION=\"0.3\"\nMODE=\"{}\"\nTARGET=\"{}\"\n",
                mode.as_str(),
                probe.metal_target_hint
            ),
        )
        .map_err(|e| e.to_string())?;
        let man = store.ingest_dir("axon-os-base", "0.3.0", &tmp_base)?;
        let _ = fs::remove_dir_all(&tmp_base);
        man
    };

    let active_profile = "axon-base".to_string();
    let _gen = store.activate_profile(&active_profile, &[layer_manifest.merkle_sha256.clone()])?;

    let mut ab_mgr = AbBootManager::open(&ab_state_path)?;
    ab_mgr.commit_boot_healthy(BootSlot::A)?;
    let ab_slot_a_sha256 = layer_manifest.merkle_sha256.clone();

    let (metal_prewarm_passed, metal_prewarm_us) = prewarm_silicon_verifier();

    let mut blueprint = MachineBlueprint {
        schema: BLUEPRINT_SCHEMA.into(),
        mode,
        metal_target_hint: probe.metal_target_hint.clone(),
        active_profile,
        layer_digests: vec![layer_manifest.merkle_sha256],
        ab_slot_a_sha256,
        gpu_brokers: default_dual_gpu_specs(),
        enable_ubuntu_compat: mode != InstallMode::ComputeNode,
        blueprint_sha256: String::new(),
    };
    blueprint.blueprint_sha256 = blueprint.compute_digest();

    let bp_bytes = serde_json::to_vec_pretty(&blueprint).map_err(|e| e.to_string())?;
    fs::write(&blueprint_path, bp_bytes).map_err(|e| e.to_string())?;

    let mut rb = RollbackManifest {
        schema: ROLLBACK_SCHEMA.into(),
        mode,
        prefix_dir: prefix_dir.to_path_buf(),
        worlds_dir: world_root.clone(),
        managed_paths: vec![
            pkg_store_root.clone(),
            ab_state_path.clone(),
            blueprint_path.clone(),
            rollback_manifest_path.clone(),
        ],
        host_ubuntu_untouched: true,
        fallback_boot_target: Some("ubuntu_host_in_place".into()),
        manifest_sha256: String::new(),
    };
    if !is_strictly_within_prefix(&rb.worlds_dir, prefix_dir) {
        return Err(format!(
            "RollbackPathEscape: refusing worlds dir outside prefix: {}",
            rb.worlds_dir.display()
        ));
    }
    rb.manifest_sha256 = rb.compute_digest();
    let rb_bytes = serde_json::to_vec_pretty(&rb).map_err(|e| e.to_string())?;
    fs::write(&rollback_manifest_path, rb_bytes).map_err(|e| e.to_string())?;

    Ok(OverlayInstallReceipt {
        prefix_dir: prefix_dir.to_path_buf(),
        mode,
        world_root,
        pkg_store_root,
        ab_state_path,
        blueprint_path,
        rollback_manifest_path,
        blueprint,
        metal_prewarm_passed,
        metal_prewarm_us,
    })
}

/// Replay a verified content-addressed `MachineBlueprint` into `target_prefix` (Mode 6 Fleet Clone).
/// Fails closed if `blueprint.json` was tampered with or any referenced source layer fails SHA-256 verification.
pub fn replay_from_blueprint(
    blueprint_path: &Path,
    target_prefix: &Path,
    source_pkg_store: Option<&Path>,
) -> Result<OverlayInstallReceipt, String> {
    let bytes = fs::read(blueprint_path)
        .map_err(|e| format!("read blueprint `{}` failed: {e}", blueprint_path.display()))?;
    let blueprint: MachineBlueprint =
        serde_json::from_slice(&bytes).map_err(|e| format!("parse blueprint failed: {e}"))?;
    blueprint.verify()?;

    fs::create_dir_all(target_prefix)
        .map_err(|e| format!("create target_prefix `{}` failed: {e}", target_prefix.display()))?;

    let world_root = target_prefix.join("worlds");
    let pkg_store_root = target_prefix.join("pkg_store");
    let ab_state_path = target_prefix.join("ab_boot_state.json");
    let out_bp_path = target_prefix.join("blueprint.json");
    let rollback_manifest_path = target_prefix.join("rollback_manifest.json");

    let _worlds = WorldManager::open(&world_root, None)
        .map_err(|e| format!("init target WorldManager failed: {e}"))?;
    let mut dst_store = PkgLayerStore::open(&pkg_store_root)
        .map_err(|e| format!("init target PkgLayerStore failed: {e}"))?;

    if let Some(src_root) = source_pkg_store {
        let src_store = PkgLayerStore::open(src_root)
            .map_err(|e| format!("open source PkgLayerStore failed: {e}"))?;
        let mut cloned_digests = Vec::new();
        for digest in &blueprint.layer_digests {
            if !src_store.verify_layer(digest)? {
                return Err(format!(
                    "BlueprintSourceLayerCorrupt: source layer `{digest}` failed SHA-256 verification"
                ));
            }
            let src_layer_dir = src_store.layer_dir(digest);
            let man = dst_store.ingest_dir("cloned-layer", "0.3.0", &src_layer_dir)?;
            if &man.merkle_sha256 != digest {
                return Err(format!(
                    "BlueprintCloneDigestMismatch: expected `{digest}`, got `{}`",
                    man.merkle_sha256
                ));
            }
            cloned_digests.push(man.merkle_sha256);
        }
        if !cloned_digests.is_empty() {
            let _ = dst_store.activate_profile(&blueprint.active_profile, &cloned_digests)?;
        }
    }

    let mut ab_mgr = AbBootManager::open(&ab_state_path)?;
    ab_mgr.commit_boot_healthy(BootSlot::A)?;

    let (metal_prewarm_passed, metal_prewarm_us) = prewarm_silicon_verifier();
    fs::write(&out_bp_path, &bytes).map_err(|e| e.to_string())?;

    let mut rb = RollbackManifest {
        schema: ROLLBACK_SCHEMA.into(),
        mode: blueprint.mode,
        prefix_dir: target_prefix.to_path_buf(),
        worlds_dir: world_root.clone(),
        managed_paths: vec![
            pkg_store_root.clone(),
            ab_state_path.clone(),
            out_bp_path.clone(),
            rollback_manifest_path.clone(),
        ],
        host_ubuntu_untouched: true,
        fallback_boot_target: Some("ubuntu_host_in_place".into()),
        manifest_sha256: String::new(),
    };
    if !is_strictly_within_prefix(&rb.worlds_dir, target_prefix) {
        return Err(format!(
            "RollbackPathEscape: refusing worlds dir outside prefix: {}",
            rb.worlds_dir.display()
        ));
    }
    rb.manifest_sha256 = rb.compute_digest();
    let rb_bytes = serde_json::to_vec_pretty(&rb).map_err(|e| e.to_string())?;
    fs::write(&rollback_manifest_path, rb_bytes).map_err(|e| e.to_string())?;

    Ok(OverlayInstallReceipt {
        prefix_dir: target_prefix.to_path_buf(),
        mode: blueprint.mode,
        world_root,
        pkg_store_root,
        ab_state_path,
        blueprint_path: out_bp_path,
        rollback_manifest_path,
        blueprint,
        metal_prewarm_passed,
        metal_prewarm_us,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VmInstallReceipt {
    pub prefix_dir: PathBuf,
    pub hypervisor: String,
    pub has_kvm: bool,
    pub kernel_path: String,
    pub vm_config_path: PathBuf,
    pub launcher_path: PathBuf,
    pub rollback_manifest_path: PathBuf,
}

/// Resolve the hypervisor to use for a KVM MicroVM install.
fn resolve_vm_hypervisor(
    override_raw: Option<&str>,
    probe: &HardwareProbe,
) -> Result<String, String> {
    let normalized = override_raw
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);
    match normalized.as_deref() {
        None | Some("auto") => Ok(probe.recommended_hypervisor.clone()),
        Some("firecracker") => Ok("firecracker".into()),
        Some("qemu") => Ok("qemu".into()),
        Some(other) => Err(format!(
            "vm: unknown hypervisor `{other}` (expected auto|firecracker|qemu)"
        )),
    }
}

/// Execute a Mode 7 isolated KVM MicroVM install (zero host disk changes).
/// Writes `<prefix>/vm/vm_config.json`, `<prefix>/vm/launch_vm.sh` (0o755), and a valid
/// `rollback_manifest.json` so `rollback_overlay_to_ubuntu` cleanly removes the bundle.
pub fn execute_vm_install(
    prefix_dir: &Path,
    hypervisor_override: Option<&str>,
    kernel_path: Option<&str>,
    probe: &HardwareProbe,
) -> Result<VmInstallReceipt, String> {
    use std::os::unix::fs::PermissionsExt;

    let hypervisor = resolve_vm_hypervisor(hypervisor_override, probe)?;
    let default_kernel = if hypervisor == "firecracker" {
        "dist/guest-linux/vmlinux"
    } else {
        "target/axon-os-kernel/arch/x86/boot/bzImage"
    };
    let kernel = kernel_path
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(default_kernel)
        .to_string();

    let vm_dir = prefix_dir.join("vm");
    let worlds_dir = prefix_dir.join("worlds");
    fs::create_dir_all(&vm_dir)
        .map_err(|e| format!("create vm dir `{}` failed: {e}", vm_dir.display()))?;

    let vm_config_path = vm_dir.join("vm_config.json");
    let launcher_path = vm_dir.join("launch_vm.sh");
    let rollback_manifest_path = prefix_dir.join("rollback_manifest.json");

    let vm_cfg = if hypervisor == "firecracker" {
        serde_json::json!({
            "hypervisor": "firecracker",
            "has_kvm": probe.has_kvm,
            "boot-source": {
                "kernel_image_path": kernel,
                "boot_args": "console=ttyS0 reboot=k panic=1 pci=off init=/sbin/axond -- --pid1-smoke"
            },
            "machine-config": {
                "vcpu_count": 2,
                "mem_size_mib": 256
            }
        })
    } else {
        serde_json::json!({
            "hypervisor": "qemu",
            "has_kvm": probe.has_kvm,
            "kernel_image_path": kernel,
            "vcpu_count": 2,
            "mem_size_mib": 2048,
            "boot_args": "console=ttyS0 quiet init=/sbin/axond --pid1-smoke"
        })
    };
    fs::write(
        &vm_config_path,
        serde_json::to_vec_pretty(&vm_cfg).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("write vm_config.json failed: {e}"))?;

    let launcher_script = if hypervisor == "firecracker" {
        format!(
            "#!/usr/bin/env bash\nset -euo pipefail\nexec bash os/tests/boot_firecracker.sh --kernel '{}' \"$@\"\n",
            kernel.replace('\'', "'\\''")
        )
    } else {
        format!(
            "#!/usr/bin/env bash\nset -euo pipefail\nexec bash os/tests/boot_qemu.sh --kernel '{}' \"$@\"\n",
            kernel.replace('\'', "'\\''")
        )
    };
    fs::write(&launcher_path, launcher_script)
        .map_err(|e| format!("write launch_vm.sh failed: {e}"))?;
    fs::set_permissions(&launcher_path, fs::Permissions::from_mode(0o755))
        .map_err(|e| format!("chmod launch_vm.sh failed: {e}"))?;

    let mut rb = RollbackManifest {
        schema: ROLLBACK_SCHEMA.into(),
        mode: InstallMode::KvmMicroVm,
        prefix_dir: prefix_dir.to_path_buf(),
        worlds_dir,
        managed_paths: vec![vm_dir, rollback_manifest_path.clone()],
        host_ubuntu_untouched: true,
        fallback_boot_target: Some("vm_bundle_prefix_delete".into()),
        manifest_sha256: String::new(),
    };
    if !is_strictly_within_prefix(&rb.worlds_dir, prefix_dir) {
        return Err("RollbackPathEscape: worlds_dir outside prefix".into());
    }
    rb.manifest_sha256 = rb.compute_digest();
    fs::write(
        &rollback_manifest_path,
        serde_json::to_vec_pretty(&rb).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("write rollback_manifest.json failed: {e}"))?;

    Ok(VmInstallReceipt {
        prefix_dir: prefix_dir.to_path_buf(),
        hypervisor,
        has_kvm: probe.has_kvm,
        kernel_path: kernel,
        vm_config_path,
        launcher_path,
        rollback_manifest_path,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PodInstallReceipt {
    pub prefix_dir: PathBuf,
    pub pod_html_path: PathBuf,
    #[serde(default)]
    pub axon_wasm_path: Option<PathBuf>,
    #[serde(default)]
    pub axon_wasm_sha256: Option<String>,
    pub blueprint_path: PathBuf,
    pub rollback_manifest_path: PathBuf,
    pub has_wasmtime: bool,
}

/// Execute a Mode 8 Zero-Install Browser-Tab Axon Pod bundle export (`<prefix>/pod/axon_pod.html`).
/// When compiled `axon_wasm.wasm` is present, bundles it alongside `axon_pod.html` and records
/// its SHA-256 in the tamper-checked `MachineBlueprint`.
/// Zero host disk/OS changes; cleanly removable via `rollback_overlay_to_ubuntu`.
pub fn execute_pod_install(
    prefix_dir: &Path,
    probe: &HardwareProbe,
) -> Result<PodInstallReceipt, String> {
    let pod_dir = prefix_dir.join("pod");
    let worlds_dir = prefix_dir.join("worlds");
    fs::create_dir_all(&pod_dir)
        .map_err(|e| format!("create pod dir `{}` failed: {e}", pod_dir.display()))?;

    let pod_html_path = pod_dir.join("axon_pod.html");
    let blueprint_path = prefix_dir.join("blueprint.json");
    let rollback_manifest_path = prefix_dir.join("rollback_manifest.json");

    let mut axon_wasm_path = None;
    let mut axon_wasm_sha256 = None;
    if let Some(src_wasm) = crate::pod::resolve_axon_wasm_binary() {
        let dst_wasm = pod_dir.join("axon_wasm.wasm");
        let wasm_bytes = fs::read(&src_wasm)
            .map_err(|e| format!("read axon_wasm.wasm `{}` failed: {e}", src_wasm.display()))?;
        let wasm_sha = sha256_hex(&wasm_bytes);
        fs::write(&dst_wasm, &wasm_bytes)
            .map_err(|e| format!("write bundled axon_wasm.wasm failed: {e}"))?;
        axon_wasm_path = Some(dst_wasm);
        axon_wasm_sha256 = Some(wasm_sha);
    }

    let html = crate::pod::render_browser_pod_html_with_wasm(
        &probe.metal_target_hint,
        if axon_wasm_path.is_some() {
            Some("./axon_wasm.wasm")
        } else {
            None
        },
    );
    let html_sha = sha256_hex(html.as_bytes());
    fs::write(&pod_html_path, html.as_bytes())
        .map_err(|e| format!("write axon_pod.html failed: {e}"))?;

    let mut layer_digests = vec![html_sha.clone()];
    if let Some(ref wsha) = axon_wasm_sha256 {
        layer_digests.push(wsha.clone());
    }

    let mut blueprint = MachineBlueprint {
        schema: BLUEPRINT_SCHEMA.into(),
        mode: InstallMode::BrowserPod,
        metal_target_hint: probe.metal_target_hint.clone(),
        active_profile: "axon-pod-browser".into(),
        layer_digests,
        ab_slot_a_sha256: html_sha,
        gpu_brokers: Vec::new(),
        enable_ubuntu_compat: false,
        blueprint_sha256: String::new(),
    };
    blueprint.blueprint_sha256 = blueprint.compute_digest();
    fs::write(
        &blueprint_path,
        serde_json::to_vec_pretty(&blueprint).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("write pod blueprint.json failed: {e}"))?;

    let mut rb = RollbackManifest {
        schema: ROLLBACK_SCHEMA.into(),
        mode: InstallMode::BrowserPod,
        prefix_dir: prefix_dir.to_path_buf(),
        worlds_dir,
        managed_paths: vec![pod_dir, blueprint_path.clone(), rollback_manifest_path.clone()],
        host_ubuntu_untouched: true,
        fallback_boot_target: Some("pod_bundle_prefix_delete".into()),
        manifest_sha256: String::new(),
    };
    if !is_strictly_within_prefix(&rb.worlds_dir, prefix_dir) {
        return Err("RollbackPathEscape: worlds_dir outside prefix".into());
    }
    rb.manifest_sha256 = rb.compute_digest();
    fs::write(
        &rollback_manifest_path,
        serde_json::to_vec_pretty(&rb).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("write rollback_manifest.json failed: {e}"))?;

    Ok(PodInstallReceipt {
        prefix_dir: prefix_dir.to_path_buf(),
        pod_html_path,
        axon_wasm_path,
        axon_wasm_sha256,
        blueprint_path,
        rollback_manifest_path,
        has_wasmtime: probe.has_wasmtime,
    })
}

/// Verify that `path` is strictly contained within `prefix` and contains no
/// parent-directory (`..`) traversal components.
fn is_strictly_within_prefix(path: &Path, prefix: &Path) -> bool {
    if !path.starts_with(prefix) {
        return false;
    }
    !path.components().any(|c| matches!(c, std::path::Component::ParentDir))
}

/// Cleanly roll back a Mode 3 Overlay installation back to untouched Ubuntu.
/// By default (`purge_worlds == false`), preserves user Worlds in `<prefix>/worlds.preserved`
/// so no work is ever accidentally deleted; passing `purge_worlds == true` removes everything.
pub fn rollback_overlay_to_ubuntu(
    prefix_dir: &Path,
    purge_worlds: bool,
) -> Result<RollbackReceipt, String> {
    let manifest_path = prefix_dir.join("rollback_manifest.json");
    let bytes = fs::read(&manifest_path)
        .map_err(|e| format!("missing rollback_manifest.json in `{}`: {e}", prefix_dir.display()))?;
    let manifest: RollbackManifest =
        serde_json::from_slice(&bytes).map_err(|e| format!("parse rollback manifest failed: {e}"))?;
    manifest.verify()?;

    let mut removed_paths = 0usize;
    for path in &manifest.managed_paths {
        if !is_strictly_within_prefix(path, prefix_dir) {
            return Err(format!(
                "RollbackPathEscape: refusing to remove path outside prefix: {}",
                path.display()
            ));
        }
        if path.is_dir() {
            fs::remove_dir_all(path).map_err(|e| format!("remove dir {}: {e}", path.display()))?;
            removed_paths += 1;
        } else if path.is_file() {
            fs::remove_file(path).map_err(|e| format!("remove file {}: {e}", path.display()))?;
            removed_paths += 1;
        }
    }

    if !is_strictly_within_prefix(&manifest.worlds_dir, prefix_dir) {
        return Err(format!(
            "RollbackPathEscape: refusing to touch worlds_dir outside prefix: {}",
            manifest.worlds_dir.display()
        ));
    }

    let preserved_worlds_dir = if manifest.worlds_dir.exists() {
        if purge_worlds {
            fs::remove_dir_all(&manifest.worlds_dir)
                .map_err(|e| format!("purge worlds dir: {e}"))?;
            removed_paths += 1;
            None
        } else {
            let backup = prefix_dir.join("worlds.preserved");
            if backup.exists() {
                let _ = fs::remove_dir_all(&backup);
            }
            fs::rename(&manifest.worlds_dir, &backup)
                .map_err(|e| format!("preserve worlds dir: {e}"))?;
            Some(backup)
        }
    } else {
        None
    };

    if purge_worlds {
        let _ = fs::remove_dir(prefix_dir);
    }

    Ok(RollbackReceipt {
        prefix_dir: prefix_dir.to_path_buf(),
        removed_paths,
        preserved_worlds_dir,
        host_ubuntu_restored: manifest.host_ubuntu_untouched,
    })
}

// ============================================================================
// 4. Unified CLI & Interactive TUI Wizard (`axon-install` & `axond install`)
// ============================================================================

fn installer_usage() -> String {
    "Usage: axon-install <subcommand> [options]  (or: axond install <subcommand> [options])\n\
     Subcommands:\n\
       probe\n\
       plan --mode <workstation|dual-boot|overlay|compute|ram|fleet|vm|pod> [--disk <DEV>] [--prefix <DIR>]\n\
       overlay --prefix <DIR> [--seed <DIR>] [--export-blueprint <FILE>]\n\
       from-blueprint <BLUEPRINT_JSON> --prefix <DIR> [--source-store <DIR>]\n\
       rollback-ubuntu --prefix <DIR> [--purge]\n\
       vm --prefix <DIR> [--hypervisor auto|firecracker|qemu] [--kernel <PATH>]\n\
       pod --prefix <DIR>\n\
       wizard"
        .to_string()
}

fn read_prompt_line<R: std::io::BufRead, W: std::io::Write>(
    reader: &mut R,
    out: &mut W,
    prompt: &str,
) -> Result<String, String> {
    write!(out, "{prompt}").map_err(|e| e.to_string())?;
    out.flush().map_err(|e| e.to_string())?;
    let mut line = String::new();
    let _ = reader.read_line(&mut line).map_err(|e| e.to_string())?;
    Ok(line.trim().to_string())
}

/// Interactive TUI installer wizard writing prompts to `prompt_out` (stderr) and returning
/// structured JSON output for stdout. Disk modes ALWAYS produce a safe dry-run `InstallPlan`.
pub fn run_installer_wizard<R: std::io::BufRead, W: std::io::Write>(
    reader: &mut R,
    prompt_out: &mut W,
) -> Result<String, String> {
    let probe = HardwareProbe::probe_host();
    writeln!(
        prompt_out,
        "=== Axon OS Installer Wizard ===\n\
         Detected: {} CPU core(s), AVX2={}, AVX-512={}, RAM={} MiB, DRM GPUs={:?}, Landlock={:?}\n\
         Recommended mode: {}\n\n\
         Select install mode:\n\
           1) Workstation (A/B immutable rootfs + Btrfs Worlds + Wayland + Ubuntu Compat)\n\
           2) Dual-Boot (Side-by-side + Ubuntu preserved as automatic Slot B rollback)\n\
           3) Zero-Reboot Overlay (Safe in-place prefix + rollback_manifest.json)\n\
           4) Headless AI/RSI Compute Node (Dual-GPU gpu0 RSI ⊥ gpu1 Prod, zero desktop)\n\
           5) Stateless RAM-Only Live USB (Zero disk writes)\n\
           6) Fleet Blueprint Clone (SHA-256 content-addressed replication)\n\
           7) Isolated KVM MicroVM (Firecracker ~95ms / QEMU UEFI, zero host disk changes)\n\
           8) Browser-Tab Axon Pod (Zero-install single-file HTML/WASM + blueprint graduation)",
        probe.cpu_cores,
        probe.has_avx2,
        probe.has_avx512,
        probe.total_ram_mib,
        probe.drm_cards,
        probe.landlock_abi,
        probe.recommended_mode.as_str()
    )
    .map_err(|e| e.to_string())?;

    let mode_raw = read_prompt_line(
        reader,
        prompt_out,
        &format!("Mode [1-8, default {}]: ", probe.recommended_mode.as_str()),
    )?;
    let mode = if mode_raw.is_empty() {
        probe.recommended_mode
    } else {
        InstallMode::from_str_cli(&mode_raw)?
    };

    match mode {
        InstallMode::Overlay => {
            let prefix_raw = read_prompt_line(
                reader,
                prompt_out,
                "Overlay prefix directory [default /tmp/axon_os_overlay]: ",
            )?;
            let prefix = if prefix_raw.is_empty() {
                PathBuf::from("/tmp/axon_os_overlay")
            } else {
                PathBuf::from(prefix_raw)
            };
            let confirm = read_prompt_line(
                reader,
                prompt_out,
                &format!(
                    "Execute safe zero-reboot overlay install into `{}`? [y/N]: ",
                    prefix.display()
                ),
            )?;
            if matches!(confirm.to_ascii_lowercase().as_str(), "y" | "yes") {
                let rec = execute_overlay_install(&prefix, None, InstallMode::Overlay, &probe)?;
                serde_json::to_string_pretty(&rec).map_err(|e| e.to_string())
            } else {
                let plan = build_install_plan(InstallMode::Overlay, None, &prefix, &probe)?;
                serde_json::to_string_pretty(&plan).map_err(|e| e.to_string())
            }
        }
        InstallMode::Workstation | InstallMode::DualBoot | InstallMode::ComputeNode => {
            let disk_raw = read_prompt_line(
                reader,
                prompt_out,
                "Target block device for dry-run plan [default /dev/nvme0n1]: ",
            )?;
            let disk = if disk_raw.is_empty() {
                "/dev/nvme0n1".to_string()
            } else {
                disk_raw
            };
            let plan = build_install_plan(mode, Some(&disk), Path::new("/opt/axon-os"), &probe)?;
            serde_json::to_string_pretty(&plan).map_err(|e| e.to_string())
        }
        InstallMode::StatelessRam | InstallMode::FleetBlueprint => {
            let plan = build_install_plan(mode, None, Path::new("/opt/axon-os"), &probe)?;
            serde_json::to_string_pretty(&plan).map_err(|e| e.to_string())
        }
        InstallMode::KvmMicroVm => {
            let prefix_raw = read_prompt_line(
                reader,
                prompt_out,
                "VM bundle prefix directory [default /tmp/axon_os_vm]: ",
            )?;
            let prefix = if prefix_raw.is_empty() {
                PathBuf::from("/tmp/axon_os_vm")
            } else {
                PathBuf::from(prefix_raw)
            };
            let confirm = read_prompt_line(
                reader,
                prompt_out,
                &format!(
                    "Execute isolated KVM MicroVM install into `{}` (zero host disk changes)? [y/N]: ",
                    prefix.display()
                ),
            )?;
            if matches!(confirm.to_ascii_lowercase().as_str(), "y" | "yes") {
                let rec = execute_vm_install(&prefix, None, None, &probe)?;
                serde_json::to_string_pretty(&rec).map_err(|e| e.to_string())
            } else {
                let plan =
                    build_install_plan(InstallMode::KvmMicroVm, None, &prefix, &probe)?;
                serde_json::to_string_pretty(&plan).map_err(|e| e.to_string())
            }
        }
        InstallMode::BrowserPod => {
            let prefix_raw = read_prompt_line(
                reader,
                prompt_out,
                "Browser Pod export prefix [default /tmp/axon_os_pod]: ",
            )?;
            let prefix = if prefix_raw.is_empty() {
                PathBuf::from("/tmp/axon_os_pod")
            } else {
                PathBuf::from(prefix_raw)
            };
            let confirm = read_prompt_line(
                reader,
                prompt_out,
                &format!(
                    "Export standalone Browser-Tab Axon Pod into `{}`? [y/N]: ",
                    prefix.display()
                ),
            )?;
            if matches!(confirm.to_ascii_lowercase().as_str(), "y" | "yes") {
                let rec = execute_pod_install(&prefix, &probe)?;
                serde_json::to_string_pretty(&rec).map_err(|e| e.to_string())
            } else {
                let plan =
                    build_install_plan(InstallMode::BrowserPod, None, &prefix, &probe)?;
                serde_json::to_string_pretty(&plan).map_err(|e| e.to_string())
            }
        }
    }
}

/// Shared CLI dispatcher powering both `axon-install <args...>` and `axond install <args...>`.
pub fn run_installer_cli(args: &[String]) -> Result<String, String> {
    if args.is_empty() {
        return Ok(installer_usage());
    }
    match args[0].as_str() {
        "-h" | "--help" | "help" => Ok(installer_usage()),
        "probe" => {
            let probe = HardwareProbe::probe_host();
            serde_json::to_string_pretty(&probe).map_err(|e| e.to_string())
        }
        "plan" => {
            let mut mode = None;
            let mut disk: Option<String> = None;
            let mut prefix = PathBuf::from("/opt/axon-os");
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--mode" if i + 1 < args.len() => {
                        i += 1;
                        mode = Some(InstallMode::from_str_cli(&args[i])?);
                    }
                    "--disk" if i + 1 < args.len() => {
                        i += 1;
                        disk = Some(args[i].clone());
                    }
                    "--prefix" if i + 1 < args.len() => {
                        i += 1;
                        prefix = PathBuf::from(&args[i]);
                    }
                    other => return Err(format!("plan: unknown argument `{other}`")),
                }
                i += 1;
            }
            let probe = HardwareProbe::probe_host();
            let chosen = mode.unwrap_or(probe.recommended_mode);
            let plan = build_install_plan(chosen, disk.as_deref(), &prefix, &probe)?;
            serde_json::to_string_pretty(&plan).map_err(|e| e.to_string())
        }
        "overlay" => {
            let mut prefix: Option<PathBuf> = None;
            let mut seed: Option<PathBuf> = None;
            let mut export_bp: Option<PathBuf> = None;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--prefix" if i + 1 < args.len() => {
                        i += 1;
                        prefix = Some(PathBuf::from(&args[i]));
                    }
                    "--seed" if i + 1 < args.len() => {
                        i += 1;
                        seed = Some(PathBuf::from(&args[i]));
                    }
                    "--export-blueprint" if i + 1 < args.len() => {
                        i += 1;
                        export_bp = Some(PathBuf::from(&args[i]));
                    }
                    other => return Err(format!("overlay: unknown argument `{other}`")),
                }
                i += 1;
            }
            let prefix_dir = prefix.ok_or("overlay requires --prefix <DIR>")?;
            let probe = HardwareProbe::probe_host();
            let rec = execute_overlay_install(
                &prefix_dir,
                seed.as_deref(),
                InstallMode::Overlay,
                &probe,
            )?;
            if let Some(bp_out) = export_bp {
                if let Some(parent) = bp_out.parent() {
                    if !parent.as_os_str().is_empty() {
                        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                    }
                }
                fs::copy(&rec.blueprint_path, &bp_out)
                    .map_err(|e| format!("export blueprint to `{}` failed: {e}", bp_out.display()))?;
            }
            serde_json::to_string_pretty(&rec).map_err(|e| e.to_string())
        }
        "from-blueprint" => {
            if args.len() < 2 {
                return Err(
                    "usage: from-blueprint <BLUEPRINT_JSON> --prefix <DIR> [--source-store <DIR>]"
                        .into(),
                );
            }
            let bp_path = PathBuf::from(&args[1]);
            let mut prefix: Option<PathBuf> = None;
            let mut source_store: Option<PathBuf> = None;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--prefix" if i + 1 < args.len() => {
                        i += 1;
                        prefix = Some(PathBuf::from(&args[i]));
                    }
                    "--source-store" if i + 1 < args.len() => {
                        i += 1;
                        source_store = Some(PathBuf::from(&args[i]));
                    }
                    other => return Err(format!("from-blueprint: unknown argument `{other}`")),
                }
                i += 1;
            }
            let target_prefix = prefix.ok_or("from-blueprint requires --prefix <DIR>")?;
            let rec = replay_from_blueprint(&bp_path, &target_prefix, source_store.as_deref())?;
            serde_json::to_string_pretty(&rec).map_err(|e| e.to_string())
        }
        "vm" => {
            let mut prefix: Option<PathBuf> = None;
            let mut hypervisor: Option<String> = None;
            let mut kernel: Option<String> = None;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--prefix" if i + 1 < args.len() => {
                        i += 1;
                        prefix = Some(PathBuf::from(&args[i]));
                    }
                    "--hypervisor" if i + 1 < args.len() => {
                        i += 1;
                        hypervisor = Some(args[i].clone());
                    }
                    "--kernel" if i + 1 < args.len() => {
                        i += 1;
                        kernel = Some(args[i].clone());
                    }
                    other => return Err(format!("vm: unknown argument `{other}`")),
                }
                i += 1;
            }
            let prefix_dir = prefix.ok_or("vm requires --prefix <DIR>")?;
            let probe = HardwareProbe::probe_host();
            let rec = execute_vm_install(
                &prefix_dir,
                hypervisor.as_deref(),
                kernel.as_deref(),
                &probe,
            )?;
            serde_json::to_string_pretty(&rec).map_err(|e| e.to_string())
        }
        "pod" => {
            let mut prefix: Option<PathBuf> = None;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--prefix" if i + 1 < args.len() => {
                        i += 1;
                        prefix = Some(PathBuf::from(&args[i]));
                    }
                    other => return Err(format!("pod: unknown argument `{other}`")),
                }
                i += 1;
            }
            let prefix_dir = prefix.ok_or("pod requires --prefix <DIR>")?;
            let probe = HardwareProbe::probe_host();
            let rec = execute_pod_install(&prefix_dir, &probe)?;
            serde_json::to_string_pretty(&rec).map_err(|e| e.to_string())
        }
        "desktop" => {
            let mut prefix: Option<PathBuf> = None;
            let mut keymap = "ubuntu".to_string();
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--prefix" if i + 1 < args.len() => {
                        i += 1;
                        prefix = Some(PathBuf::from(&args[i]));
                    }
                    "--keymap" if i + 1 < args.len() => {
                        i += 1;
                        keymap = args[i].clone();
                    }
                    other => return Err(format!("desktop: unknown argument `{other}`")),
                }
                i += 1;
            }
            let prefix_dir = prefix.ok_or("desktop requires --prefix <DIR>")?;
            let plan = stage_desktop_session_install(&prefix_dir, &keymap)?;
            serde_json::to_string_pretty(&plan).map_err(|e| e.to_string())
        }
        "rollback-ubuntu" => {
            let mut prefix: Option<PathBuf> = None;
            let mut purge = false;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--prefix" if i + 1 < args.len() => {
                        i += 1;
                        prefix = Some(PathBuf::from(&args[i]));
                    }
                    "--purge" => purge = true,
                    other => return Err(format!("rollback-ubuntu: unknown argument `{other}`")),
                }
                i += 1;
            }
            let prefix_dir = prefix.ok_or("rollback-ubuntu requires --prefix <DIR>")?;
            let rec = rollback_overlay_to_ubuntu(&prefix_dir, purge)?;
            serde_json::to_string_pretty(&rec).map_err(|e| e.to_string())
        }
        "wizard" => {
            let stdin = std::io::stdin();
            let mut locked = stdin.lock();
            let mut stderr = std::io::stderr();
            run_installer_wizard(&mut locked, &mut stderr)
        }
        other => Err(format!("unknown installer subcommand `{other}`\n{}", installer_usage())),
    }
}

// ============================================================================
// Wave D6 — Non-Destructive Wayland Session Desktop Installer + Ubuntu Rollback
// ============================================================================

pub const DESKTOP_INSTALL_SCHEMA: &str = "axon.os.desktop_install/1";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DesktopSessionStagePlan {
    pub schema: String,
    pub profile: String,
    pub keymap_preset: String,
    pub driver_mode: String,
    pub staged_session_file: PathBuf,
    pub target_system_session_path: String,
    pub rollback_script_path: PathBuf,
    pub ubuntu_rollback_preserved: bool,
    pub hw_plan: crate::hw_drivers::HardwarePackPlan,
    pub plan_sha256: String,
}

/// Stage a non-destructive Axon OS Wayland Desktop session strictly inside `prefix_dir`
/// (never modifies host `/usr/share/wayland-sessions`, `/boot`, or user dotfiles).
pub fn stage_desktop_session_install(
    prefix_dir: &Path,
    keymap_preset: &str,
) -> Result<DesktopSessionStagePlan, String> {
    let keymap = match keymap_preset.trim().to_ascii_lowercase().as_str() {
        "ubuntu" => "ubuntu",
        "vim" => "vim",
        other => {
            return Err(format!(
                "DesktopInstallerInvalidKeymap: `{other}` (expected ubuntu|vim)"
            ));
        }
    };
    let ws_dir = prefix_dir.join("wayland-sessions");
    fs::create_dir_all(&ws_dir).map_err(|e| format!("mkdir wayland-sessions: {e}"))?;

    let staged_session_file = ws_dir.join("axon-desktop.desktop");
    let desktop_entry = format!(
        "[Desktop Entry]\n\
         Name=Axon OS Desktop ({keymap})\n\
         Comment=AI-Native Wayland Desktop backed by axond Worlds & Firecracker KVM\n\
         Exec=/usr/local/bin/axon-desktop-session --keymap {keymap}\n\
         Type=Application\n\
         DesktopNames=AxonOS;Hyprland\n"
    );
    fs::write(&staged_session_file, desktop_entry.as_bytes())
        .map_err(|e| format!("write axon-desktop.desktop: {e}"))?;

    let rollback_script_path = prefix_dir.join("rollback_to_ubuntu.sh");
    let rollback_script = "\
#!/usr/bin/env bash
# 1-click non-destructive rollback from Axon OS Desktop session back to stock Ubuntu.
set -euo pipefail
echo \"Axon OS Desktop rollback: select 'Ubuntu' at GDM/greetd login or remove staged session file.\"
echo \"Zero host Ubuntu packages, /boot entries, or user dotfiles were modified.\"
";
    fs::write(&rollback_script_path, rollback_script.as_bytes())
        .map_err(|e| format!("write rollback_to_ubuntu.sh: {e}"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&rollback_script_path, fs::Permissions::from_mode(0o755));
    }

    let hw_plan = crate::hw_drivers::plan_live_host(false);
    let mut h = Sha256::new();
    h.update(DESKTOP_INSTALL_SCHEMA.as_bytes());
    h.update(b"\0");
    h.update(keymap.as_bytes());
    h.update(b"\0");
    h.update(desktop_entry.as_bytes());
    h.update(b"\0");
    h.update(hw_plan.plan_sha256.as_bytes());
    let plan_sha256 = crate::microvm_task::hex_encode(&h.finalize());

    let plan = DesktopSessionStagePlan {
        schema: DESKTOP_INSTALL_SCHEMA.to_string(),
        profile: "desktop".to_string(),
        keymap_preset: keymap.to_string(),
        driver_mode: hw_plan.mode.clone(),
        staged_session_file,
        target_system_session_path: "/usr/share/wayland-sessions/axon-desktop.desktop".to_string(),
        rollback_script_path,
        ubuntu_rollback_preserved: true,
        hw_plan,
        plan_sha256,
    };
    fs::write(
        prefix_dir.join("desktop_session_plan.json"),
        serde_json::to_vec_pretty(&plan).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("write desktop_session_plan.json: {e}"))?;
    Ok(plan)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wave_i1_installer_probe_plans_blueprint_and_overlay() {
        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("axon_os_wave_i1_{pid}"));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        // 1. Read-only hardware probe
        let probe = HardwareProbe::probe_host();
        assert!(probe.cpu_cores >= 1);
        assert!(probe.total_ram_mib > 0);
        assert!(probe.metal_target_hint.starts_with("x86_64-"));

        // 2. All 6 install modes build clean, valid plans
        let ws = build_install_plan(
            InstallMode::Workstation,
            Some("/dev/nvme9n1"),
            &tmp.join("ws"),
            &probe,
        )
        .expect("workstation plan");
        assert!(ws.dry_run);
        assert_eq!(ws.partitions.len(), 4);
        assert!(ws.enable_ubuntu_compat);
        assert!(ws.services.iter().any(|s| s == "wayland-compositor"));

        let db = build_install_plan(
            InstallMode::DualBoot,
            Some("/dev/nvme9n1"),
            &tmp.join("db"),
            &probe,
        )
        .expect("dual-boot plan");
        assert_eq!(
            db.ubuntu_rollback_slot.as_deref(),
            Some("slot_b:existing_ubuntu_root")
        );

        let cn = build_install_plan(
            InstallMode::ComputeNode,
            Some("/dev/nvme9n1"),
            &tmp.join("cn"),
            &probe,
        )
        .expect("compute plan");
        assert!(!cn.enable_ubuntu_compat);
        assert!(!cn.services.iter().any(|s| s == "wayland-compositor"));
        assert!(!cn.services.iter().any(|s| s == "pipewire"));
        assert_eq!(cn.gpu_isolation.len(), 2);

        let ov = build_install_plan(InstallMode::Overlay, None, &tmp.join("ov"), &probe)
            .expect("overlay plan");
        assert!(ov.partitions.is_empty());
        assert!(ov.ubuntu_rollback_slot.is_some());

        let ram = build_install_plan(InstallMode::StatelessRam, None, &tmp.join("ram"), &probe)
            .expect("ram plan");
        assert!(ram.partitions.is_empty());

        let fl = build_install_plan(InstallMode::FleetBlueprint, None, &tmp.join("fl"), &probe)
            .expect("fleet plan");
        assert!(fl.partitions.is_empty());

        // 3. Ironclad disk write guard fails closed on dry_run, missing confirm, and mismatch
        assert!(validate_disk_write_guard(&ws, Some("/dev/nvme9n1"))
            .unwrap_err()
            .starts_with("DryRunOnly"));
        let mut armed = ws.clone();
        armed.dry_run = false;
        assert!(validate_disk_write_guard(&armed, None)
            .unwrap_err()
            .starts_with("DiskConfirmationMismatch"));
        assert!(validate_disk_write_guard(&armed, Some("/dev/sda"))
            .unwrap_err()
            .starts_with("DiskConfirmationMismatch"));
        assert!(validate_disk_write_guard(&armed, Some("/dev/nvme9n1")).is_ok());

        // 4. Live Mode 3 Overlay install + metal pre-warm + signed blueprint + Mode 6 clone replay
        let prefix_a = tmp.join("overlay_a");
        let rec_a = execute_overlay_install(&prefix_a, None, InstallMode::Overlay, &probe)
            .expect("execute_overlay_install");
        assert!(rec_a.blueprint_path.is_file());
        assert!(rec_a.rollback_manifest_path.is_file());
        rec_a.blueprint.verify().expect("blueprint sha256 valid");
        #[cfg(feature = "metal")]
        assert!(rec_a.metal_prewarm_passed, "metal prewarm must pass");

        let prefix_b = tmp.join("clone_b");
        let rec_b = replay_from_blueprint(
            &rec_a.blueprint_path,
            &prefix_b,
            Some(&rec_a.pkg_store_root),
        )
        .expect("replay_from_blueprint");
        assert_eq!(
            rec_b.blueprint.blueprint_sha256,
            rec_a.blueprint.blueprint_sha256
        );

        // 5. Blueprint tampering MUST fail closed
        let tampered_bp = tmp.join("tampered_bp.json");
        let raw_bp = fs::read_to_string(&rec_a.blueprint_path).unwrap();
        fs::write(&tampered_bp, raw_bp.replace("axon-base", "evil-base")).unwrap();
        let tamper_err = replay_from_blueprint(&tampered_bp, &tmp.join("clone_bad"), None)
            .unwrap_err();
        assert!(
            tamper_err.starts_with("BlueprintTampered"),
            "got: {tamper_err}"
        );

        // 6. Clean rollback back to Ubuntu (default preserves worlds; purge removes everything)
        let rb_keep = rollback_overlay_to_ubuntu(&prefix_a, false).expect("rollback keep worlds");
        assert!(rb_keep.host_ubuntu_restored);
        assert!(rb_keep.preserved_worlds_dir.as_ref().unwrap().is_dir());
        assert!(!rec_a.pkg_store_root.exists());
        assert!(!rec_a.blueprint_path.exists());

        let rb_purge = rollback_overlay_to_ubuntu(&prefix_b, true).expect("rollback purge");
        assert!(rb_purge.host_ubuntu_restored);
        assert!(rb_purge.preserved_worlds_dir.is_none());
        assert!(!prefix_b.exists());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_wave_i2_installer_cli_and_wizard_dispatch() {
        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("axon_os_wave_i2_{pid}"));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let sv = |slice: &[&str]| -> Vec<String> { slice.iter().map(|s| s.to_string()).collect() };

        // 1. CLI probe + plan
        let probe_json = run_installer_cli(&sv(&["probe"])).expect("cli probe");
        let probe_val: serde_json::Value = serde_json::from_str(&probe_json).unwrap();
        assert!(probe_val["cpu_cores"].as_u64().unwrap() >= 1);

        let plan_json = run_installer_cli(&sv(&["plan", "--mode", "compute", "--disk", "/dev/nvme9n1"]))
            .expect("cli plan");
        let plan_val: serde_json::Value = serde_json::from_str(&plan_json).unwrap();
        assert_eq!(plan_val["mode"], "compute_node");
        assert_eq!(plan_val["dry_run"], true);

        // 2. CLI overlay + export blueprint + from-blueprint clone + rollback-ubuntu
        let ov_dir = tmp.join("ov");
        let bp_file = tmp.join("exported_bp.json");
        let cl_dir = tmp.join("clone");

        let ov_json = run_installer_cli(&sv(&[
            "overlay",
            "--prefix",
            ov_dir.to_str().unwrap(),
            "--export-blueprint",
            bp_file.to_str().unwrap(),
        ]))
        .expect("cli overlay");
        let ov_val: serde_json::Value = serde_json::from_str(&ov_json).unwrap();
        assert!(bp_file.is_file());

        let cl_json = run_installer_cli(&sv(&[
            "from-blueprint",
            bp_file.to_str().unwrap(),
            "--prefix",
            cl_dir.to_str().unwrap(),
            "--source-store",
            ov_dir.join("pkg_store").to_str().unwrap(),
        ]))
        .expect("cli from-blueprint");
        let cl_val: serde_json::Value = serde_json::from_str(&cl_json).unwrap();
        assert_eq!(
            cl_val["blueprint"]["blueprint_sha256"],
            ov_val["blueprint"]["blueprint_sha256"]
        );

        let rb_keep = run_installer_cli(&sv(&["rollback-ubuntu", "--prefix", ov_dir.to_str().unwrap()]))
            .expect("cli rollback keep");
        let rb_keep_val: serde_json::Value = serde_json::from_str(&rb_keep).unwrap();
        assert_eq!(rb_keep_val["host_ubuntu_restored"], true);
        assert!(ov_dir.join("worlds.preserved").is_dir());

        let rb_purge = run_installer_cli(&sv(&[
            "rollback-ubuntu",
            "--prefix",
            cl_dir.to_str().unwrap(),
            "--purge",
        ]))
        .expect("cli rollback purge");
        let rb_purge_val: serde_json::Value = serde_json::from_str(&rb_purge).unwrap();
        assert_eq!(rb_purge_val["host_ubuntu_restored"], true);
        assert!(!cl_dir.exists());

        // 3. Scripted interactive TUI wizard choosing Mode 3 (overlay)
        let wiz_dir = tmp.join("wiz_ov");
        let script = format!("3\n{}\ny\n", wiz_dir.display());
        let mut cursor = std::io::Cursor::new(script.into_bytes());
        let mut prompt_buf = Vec::new();
        let wiz_json = run_installer_wizard(&mut cursor, &mut prompt_buf).expect("wizard");
        let wiz_val: serde_json::Value = serde_json::from_str(&wiz_json).unwrap();
        assert_eq!(wiz_val["mode"], "overlay");
        assert!(wiz_dir.join("blueprint.json").is_file());

        // 4. Path-traversal guard rejects `..` components
        assert!(!is_strictly_within_prefix(
            &tmp.join("ov/../escape"),
            &tmp.join("ov")
        ));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_wave_vm2_kvm_microvm_mode_and_hypervisor_probe() {
        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("axon_os_wave_vm2_{pid}"));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let sv = |slice: &[&str]| -> Vec<String> { slice.iter().map(|s| s.to_string()).collect() };

        // 1. Hardware probe detects KVM / Firecracker / QEMU cleanly
        let probe = HardwareProbe::probe_host();
        assert!(matches!(
            probe.recommended_hypervisor.as_str(),
            "firecracker" | "qemu" | "none"
        ));

        // 2. Mode 7 (`vm` / `7`) parses and plans with zero host partitions
        assert_eq!(InstallMode::from_str_cli("vm").unwrap(), InstallMode::KvmMicroVm);
        assert_eq!(InstallMode::from_str_cli("7").unwrap(), InstallMode::KvmMicroVm);
        let plan_json = run_installer_cli(&sv(&["plan", "--mode", "vm"])).expect("plan vm");
        let plan_val: serde_json::Value = serde_json::from_str(&plan_json).unwrap();
        assert_eq!(plan_val["mode"], "kvm_microvm");
        assert_eq!(plan_val["dry_run"], true);
        assert!(plan_val["partitions"].as_array().unwrap().is_empty());

        // 3. CLI `vm` install creates config, executable launcher, rollback manifest; `--purge` removes it
        let vm_prefix = tmp.join("vm_bundle");
        let vm_json = run_installer_cli(&sv(&[
            "vm",
            "--prefix",
            vm_prefix.to_str().unwrap(),
            "--hypervisor",
            "firecracker",
        ]))
        .expect("cli vm install");
        let vm_val: serde_json::Value = serde_json::from_str(&vm_json).unwrap();
        assert_eq!(vm_val["hypervisor"], "firecracker");
        assert!(vm_prefix.join("vm/vm_config.json").is_file());
        assert!(vm_prefix.join("vm/launch_vm.sh").is_file());
        assert!(vm_prefix.join("rollback_manifest.json").is_file());

        // Scripted wizard choosing Mode 7 (KvmMicroVm)
        let wiz_vm = tmp.join("wiz_vm");
        let script = format!("7\n{}\ny\n", wiz_vm.display());
        let mut cursor = std::io::Cursor::new(script.into_bytes());
        let mut prompt_buf = Vec::new();
        let wiz_json = run_installer_wizard(&mut cursor, &mut prompt_buf).expect("wizard vm");
        let wiz_val: serde_json::Value = serde_json::from_str(&wiz_json).unwrap();
        assert!(wiz_val["vm_config_path"].is_string());
        assert!(wiz_vm.join("vm/vm_config.json").is_file());

        // Clean rollback purge deletes VM bundle completely
        let rb = run_installer_cli(&sv(&[
            "rollback-ubuntu",
            "--prefix",
            vm_prefix.to_str().unwrap(),
            "--purge",
        ]))
        .expect("rollback vm bundle");
        let rb_val: serde_json::Value = serde_json::from_str(&rb).unwrap();
        assert_eq!(rb_val["host_ubuntu_restored"], true);
        assert!(!vm_prefix.exists());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_wave_d6_desktop_session_installer_and_ubuntu_rollback() {
        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("axon_os_wave_d6_inst_{pid}"));
        let _ = fs::remove_dir_all(&tmp);
        let prefix = tmp.join("desktop_stage");
        let sv = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();

        let out = run_installer_cli(&sv(&[
            "desktop",
            "--prefix",
            prefix.to_str().unwrap(),
            "--keymap",
            "vim",
        ]))
        .expect("install desktop");
        let plan: DesktopSessionStagePlan = serde_json::from_str(&out).unwrap();
        assert_eq!(plan.schema, DESKTOP_INSTALL_SCHEMA);
        assert_eq!(plan.profile, "desktop");
        assert_eq!(plan.keymap_preset, "vim");
        assert_eq!(plan.driver_mode, "ubuntu-host-inherit");
        assert!(plan.ubuntu_rollback_preserved);
        assert!(plan.staged_session_file.is_file());
        assert!(plan.rollback_script_path.is_file());
        assert!(prefix.join("desktop_session_plan.json").is_file());
        assert_eq!(plan.plan_sha256.len(), 64);

        // Invalid keymap fails closed
        assert!(stage_desktop_session_install(&prefix, "invalid_km").is_err());

        let _ = fs::remove_dir_all(&tmp);
    }
}
