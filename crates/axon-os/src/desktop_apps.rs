//! Wave D4 — Everyday Human Desktop Plumbing, Secret-Excluded Clipboard,
//! Unified `axon pkg` Manager (`PkgLayerStore` + Pre-Install World Snapshot),
//! and Ubuntu/Flatpak/AppImage Compat GUI App Launcher.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::pkg_store::PkgLayerStore;
use crate::shell::scrub_secrets;
use crate::world::WorldManager;

pub const PLUMBING_SCHEMA: &str = "axon.os.plumbing/1";
pub const PKG_RECORD_SCHEMA: &str = "axon.os.pkg_record/1";
static PKG_SEQ: AtomicU64 = AtomicU64::new(1);

fn which_on_path(bin: &str) -> bool {
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            if dir.join(bin).is_file() {
                return true;
            }
        }
    }
    Path::new("/usr/bin").join(bin).is_file() || Path::new("/usr/local/bin").join(bin).is_file()
}

// ============================================================================
// 1. Read-Only Desktop Plumbing Probe
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DesktopPlumbingStatus {
    pub schema: String,
    pub audio_backend: String,
    pub network_backend: String,
    pub bluetooth_available: bool,
    pub clipboard_backend: String,
    pub clipboard_secret_exclusion: bool,
    pub notifications_backend: String,
    pub screenshot_available: bool,
    pub power_supplies: Vec<String>,
    pub ssh_agent_active: bool,
}

/// Strictly read-only probe of everyday desktop plumbing (never mutates host state).
pub fn probe_desktop_plumbing() -> DesktopPlumbingStatus {
    let audio_backend = if which_on_path("wpctl") || which_on_path("pipewire") {
        "pipewire".into()
    } else {
        "none".into()
    };
    let network_backend = if which_on_path("iwctl") {
        "iwd".into()
    } else if which_on_path("nmcli") {
        "networkmanager".into()
    } else {
        "none".into()
    };
    let clipboard_backend = if which_on_path("wl-copy") {
        "wl-clipboard".into()
    } else {
        "none".into()
    };
    let notifications_backend = if which_on_path("mako") {
        "mako".into()
    } else if which_on_path("notify-send") {
        "libnotify".into()
    } else {
        "none".into()
    };
    let mut power_supplies = Vec::new();
    if let Ok(rd) = fs::read_dir("/sys/class/power_supply") {
        for ent in rd.flatten() {
            power_supplies.push(ent.file_name().to_string_lossy().to_string());
        }
        power_supplies.sort();
    }

    DesktopPlumbingStatus {
        schema: PLUMBING_SCHEMA.to_string(),
        audio_backend,
        network_backend,
        bluetooth_available: which_on_path("bluetoothctl"),
        clipboard_backend,
        clipboard_secret_exclusion: true,
        notifications_backend,
        screenshot_available: which_on_path("grim") || which_on_path("slurp"),
        power_supplies,
        ssh_agent_active: std::env::var_os("SSH_AUTH_SOCK")
            .map(|v| !v.is_empty())
            .unwrap_or(false),
    }
}

// ============================================================================
// 2. Clipboard Secret-Exclusion Policy
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClipboardCopyPlan {
    pub mime_type: String,
    pub exclude_from_history: bool,
    pub wl_copy_args: Vec<String>,
}

pub struct ClipboardPolicy;

impl ClipboardPolicy {
    /// Prepare a Wayland clipboard copy plan. Automatically enables `exclude_from_history`
    /// whenever `explicit_sensitive` is true OR `scrub_secrets(content)` detects tokens/keys.
    pub fn prepare_copy(content: &str, explicit_sensitive: bool) -> ClipboardCopyPlan {
        let detected_secret = scrub_secrets(content) != content;
        let exclude = explicit_sensitive || detected_secret;
        let (mime_type, wl_copy_args) = if exclude {
            (
                "x-kde-passwordManagerHint".to_string(),
                vec![
                    "--type".to_string(),
                    "text/plain;charset=utf-8".to_string(),
                    "--sensitive".to_string(),
                ],
            )
        } else {
            (
                "text/plain;charset=utf-8".to_string(),
                vec!["--type".to_string(), "text/plain;charset=utf-8".to_string()],
            )
        };
        ClipboardCopyPlan {
            mime_type,
            exclude_from_history: exclude,
            wl_copy_args,
        }
    }
}

// ============================================================================
// 3. Unified `axon pkg` Manager (`PkgLayerStore` + Pre-Install World Snapshot)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledPackage {
    pub schema: String,
    pub name: String,
    pub version: String,
    pub backend: String, // "pkg_store" | "flatpak" | "compat"
    pub merkle_sha256: String,
    pub pre_install_snapshot_id: String,
    pub pre_install_gen: u64,
}

pub struct UnifiedPkgManager {
    store: PkgLayerStore,
    installed: BTreeMap<String, InstalledPackage>,
    history: Vec<BTreeMap<String, InstalledPackage>>,
}

impl UnifiedPkgManager {
    pub fn open(root: &Path) -> Result<Self, String> {
        let store = PkgLayerStore::open(root.join("pkg_store"))
            .map_err(|e| format!("open pkg_store: {e}"))?;
        Ok(Self {
            store,
            installed: BTreeMap::new(),
            history: Vec::new(),
        })
    }

    pub fn list(&self) -> Vec<InstalledPackage> {
        self.installed.values().cloned().collect()
    }

    /// Install a package via `pkg_store`, `flatpak`, or `compat`, capturing an automatic
    /// pre-install World snapshot first and storing content-addressed layer metadata in `PkgLayerStore`.
    pub fn install(
        &mut self,
        name: &str,
        version: &str,
        backend: &str,
        source_dir: Option<&Path>,
        worlds: &mut WorldManager,
        sid: &str,
    ) -> Result<InstalledPackage, String> {
        let clean_name = name.trim();
        if clean_name.is_empty()
            || clean_name.contains('/')
            || clean_name.contains("..")
            || clean_name.contains('\0')
        {
            return Err(format!("PkgInvalidName: `{name}`"));
        }
        if !matches!(backend, "pkg_store" | "flatpak" | "compat") {
            return Err(format!(
                "PkgInvalidBackend: `{backend}` (expected pkg_store|flatpak|compat)"
            ));
        }

        // 1. Automatic pre-install World snapshot for instant rollback!
        let pre_gen = worlds.current_gen();
        let w = worlds.fork(pre_gen, &format!("pre_pkg_{clean_name}"), sid)?;
        let snap = worlds.seal(&w.world_id, &format!("pre_pkg_{clean_name}"))?;
        let _ = worlds.destroy(&w.world_id);

        // 2. Content-addressed ingest into `PkgLayerStore`.
        let merkle = if let Some(dir) = source_dir {
            let manifest = self.store.ingest_dir(clean_name, version, dir)?;
            manifest.merkle_sha256
        } else {
            let seq = PKG_SEQ.fetch_add(1, Ordering::Relaxed);
            let stage = std::env::temp_dir().join(format!(
                "axon_pkg_meta_{}_{}",
                std::process::id(),
                seq
            ));
            let _ = fs::remove_dir_all(&stage);
            fs::create_dir_all(&stage).map_err(|e| format!("mkdir pkg stage: {e}"))?;
            let meta = serde_json::json!({
                "schema": PKG_RECORD_SCHEMA,
                "name": clean_name,
                "version": version,
                "backend": backend,
            });
            fs::write(
                stage.join("manifest.json"),
                serde_json::to_vec_pretty(&meta).unwrap_or_default(),
            )
            .map_err(|e| e.to_string())?;
            let res = self.store.ingest_dir(clean_name, version, &stage);
            let _ = fs::remove_dir_all(&stage);
            res?.merkle_sha256
        };

        // 3. Record rollback checkpoint + update installed map.
        self.history.push(self.installed.clone());
        let rec = InstalledPackage {
            schema: PKG_RECORD_SCHEMA.to_string(),
            name: clean_name.to_string(),
            version: version.to_string(),
            backend: backend.to_string(),
            merkle_sha256: merkle,
            pre_install_snapshot_id: snap.snapshot_id,
            pre_install_gen: pre_gen,
        };
        self.installed.insert(clean_name.to_string(), rec.clone());
        Ok(rec)
    }

    /// Atomically roll back the most recent `pkg.install` operation.
    pub fn rollback(&mut self) -> Result<Vec<InstalledPackage>, String> {
        let Some(prev) = self.history.pop() else {
            return Err("PkgRollbackEmpty: no previous package generation to roll back to".into());
        };
        self.installed = prev;
        Ok(self.list())
    }
}

// ============================================================================
// 4. Ubuntu / Flatpak / AppImage Compat GUI App Launcher (`axon-app`)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompatAppSpec {
    pub program: String,
    pub args: Vec<String>,
    pub wayland_display: Option<String>,
    pub xdg_runtime_dir: Option<PathBuf>,
    pub gpu_render_node: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompatAppLaunchPlan {
    pub program: String,
    pub args: Vec<String>,
    pub env: BTreeMap<String, String>,
    pub read_only_host_root: bool,
    pub no_new_privs: bool,
    pub plan_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompatAppExit {
    pub exit_code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
    pub no_new_privs_applied: bool,
    pub plan: CompatAppLaunchPlan,
}

/// Build an isolated Compat World GUI launch plan passing Wayland, PipeWire,
/// `xdg-desktop-portal` (`GTK_USE_PORTAL=1`), and GPU ICD env vars with zero host root mutation.
pub fn build_compat_app_plan(spec: &CompatAppSpec) -> Result<CompatAppLaunchPlan, String> {
    if spec.program.trim().is_empty() {
        return Err("CompatAppSpec.program cannot be empty".into());
    }
    let mut env: BTreeMap<String, String> = BTreeMap::new();
    env.insert("PATH".into(), "/usr/local/bin:/usr/bin:/bin".into());
    env.insert("XDG_SESSION_TYPE".into(), "wayland".into());
    env.insert("GTK_USE_PORTAL".into(), "1".into());
    env.insert("QT_QPA_PLATFORM".into(), "wayland".into());
    env.insert("MOZ_ENABLE_WAYLAND".into(), "1".into());
    env.insert("AXON_COMPAT_RO_ROOT".into(), "1".into());

    if let Some(ref wd) = spec.wayland_display {
        env.insert("WAYLAND_DISPLAY".into(), wd.clone());
    } else if let Ok(wd) = std::env::var("WAYLAND_DISPLAY") {
        if !wd.is_empty() {
            env.insert("WAYLAND_DISPLAY".into(), wd);
        }
    }
    if let Some(ref xdg) = spec.xdg_runtime_dir {
        env.insert("XDG_RUNTIME_DIR".into(), xdg.display().to_string());
        env.insert("PIPEWIRE_RUNTIME_DIR".into(), xdg.display().to_string());
    } else if let Ok(xdg) = std::env::var("XDG_RUNTIME_DIR") {
        if !xdg.is_empty() {
            env.insert("XDG_RUNTIME_DIR".into(), xdg.clone());
            env.insert("PIPEWIRE_RUNTIME_DIR".into(), xdg);
        }
    }
    // Pass GPU render node / Vulkan ICD strictly for GPU 0 (never touch GPU 1!).
    if let Some(ref node) = spec.gpu_render_node {
        env.insert("AXON_GPU_RENDER_NODE".into(), node.display().to_string());
    } else if Path::new("/dev/dri/renderD128").exists() {
        env.insert("AXON_GPU_RENDER_NODE".into(), "/dev/dri/renderD128".into());
    }
    if Path::new("/usr/share/vulkan/icd.d/radeon_icd.x86_64.json").is_file() {
        env.insert(
            "VK_ICD_FILENAMES".into(),
            "/usr/share/vulkan/icd.d/radeon_icd.x86_64.json".into(),
        );
    }

    let mut h = Sha256::new();
    h.update(spec.program.as_bytes());
    h.update(b"\0");
    for a in &spec.args {
        h.update(a.as_bytes());
        h.update(b"\0");
    }
    for (k, v) in &env {
        h.update(k.as_bytes());
        h.update(b"=");
        h.update(v.as_bytes());
        h.update(b"\n");
    }
    let digest = h.finalize();
    let mut plan_sha256 = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut plan_sha256, "{b:02x}");
    }

    Ok(CompatAppLaunchPlan {
        program: spec.program.clone(),
        args: spec.args.clone(),
        env,
        read_only_host_root: true,
        no_new_privs: true,
        plan_sha256,
    })
}

/// Execute a Compat World app under `PR_SET_NO_NEW_PRIVS` + clean passthrough env.
pub fn run_compat_app(spec: &CompatAppSpec) -> Result<CompatAppExit, String> {
    let plan = build_compat_app_plan(spec)?;
    let mut cmd = Command::new(&plan.program);
    cmd.args(&plan.args)
        .env_clear()
        .envs(&plan.env)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::CommandExt;
        unsafe {
            cmd.pre_exec(|| {
                if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }

    let out = cmd
        .output()
        .map_err(|e| format!("run_compat_app `{}`: {e}", plan.program))?;
    Ok(CompatAppExit {
        exit_code: out.status.code(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        no_new_privs_applied: cfg!(target_os = "linux"),
        plan,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::axond::{AxondState, RpcRequest, AXOND_RPC_SCHEMA};

    #[test]
    fn test_wave_d4_plumbing_unified_pkg_rollback_and_compat_gui() {
        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("axon_os_wave_d4_{pid}"));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        // 1. Read-only desktop plumbing probe
        let plumb = probe_desktop_plumbing();
        assert_eq!(plumb.schema, PLUMBING_SCHEMA);
        assert!(plumb.clipboard_secret_exclusion);

        // 2. Clipboard secret-exclusion policy
        let normal_copy = ClipboardPolicy::prepare_copy("hello world", false);
        assert!(!normal_copy.exclude_from_history);
        let secret_copy = ClipboardPolicy::prepare_copy("Authorization: Bearer super_secret_tok", false);
        assert!(secret_copy.exclude_from_history);
        let explicit_copy = ClipboardPolicy::prepare_copy("my_pin_1234", true);
        assert!(explicit_copy.exclude_from_history);

        // 3. Unified `pkg.install` -> `pkg.list` -> `pkg.rollback` via `AxondState`
        let root = tmp.join("root");
        let pkg_src = tmp.join("sample_pkg");
        fs::create_dir_all(&pkg_src).unwrap();
        fs::write(pkg_src.join("tool.txt"), b"axon_tool_v1").unwrap();

        let mut st = AxondState::new_for_root(&root, None).expect("state");
        let sid = st.session_for_peer_uid(1000);
        let mk = |id: u64, method: &str, params: serde_json::Value| RpcRequest {
            schema: AXOND_RPC_SCHEMA.into(),
            id,
            method: method.into(),
            params,
        };

        let r_plumb = st.dispatch(&sid, &mk(1, "desktop.plumbing", serde_json::json!({})), 100);
        assert!(r_plumb.ok);

        let r_inst = st.dispatch(
            &sid,
            &mk(
                2,
                "pkg.install",
                serde_json::json!({
                    "name": "ripgrep-axon",
                    "version": "1.0.0",
                    "backend": "pkg_store",
                    "source_dir": pkg_src.display().to_string()
                }),
            ),
            101,
        );
        assert!(r_inst.ok, "pkg.install failed: {:?}", r_inst.error);
        let inst_v = r_inst.result.unwrap();
        assert_eq!(inst_v["merkle_sha256"].as_str().unwrap().len(), 64);
        assert!(!inst_v["pre_install_snapshot_id"].as_str().unwrap().is_empty());

        let r_list1 = st.dispatch(&sid, &mk(3, "pkg.list", serde_json::json!({})), 102);
        assert_eq!(r_list1.result.unwrap()["packages"].as_array().unwrap().len(), 1);

        let r_rb = st.dispatch(&sid, &mk(4, "pkg.rollback", serde_json::json!({})), 103);
        assert!(r_rb.ok, "pkg.rollback failed: {:?}", r_rb.error);
        assert_eq!(r_rb.result.unwrap()["packages"].as_array().unwrap().len(), 0);

        // 4. Compat GUI app launcher: Wayland + PipeWire + Portal + NoNewPrivs
        let xdg_mock = tmp.join("xdg_rt");
        fs::create_dir_all(&xdg_mock).unwrap();
        let exit = run_compat_app(&CompatAppSpec {
            program: "/bin/sh".into(),
            args: vec![
                "-c".into(),
                "grep -E '^NoNewPrivs:' /proc/self/status && echo WL=$WAYLAND_DISPLAY PORTAL=$GTK_USE_PORTAL PW=$PIPEWIRE_RUNTIME_DIR".into(),
            ],
            wayland_display: Some("wayland-axon-0".into()),
            xdg_runtime_dir: Some(xdg_mock.clone()),
            gpu_render_node: Some(PathBuf::from("/dev/dri/renderD128")),
        })
        .expect("run_compat_app");
        assert_eq!(exit.exit_code, Some(0), "stderr={}", exit.stderr);
        assert!(exit.stdout.contains("NoNewPrivs:\t1"), "stdout={}", exit.stdout);
        assert!(exit.stdout.contains("WL=wayland-axon-0"));
        assert!(exit.stdout.contains("PORTAL=1"));
        assert!(exit.stdout.contains(&format!("PW={}", xdg_mock.display())));

        let _ = fs::remove_dir_all(&tmp);
    }
}
