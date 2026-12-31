//! Wave U2 (Option A Pt 2 + Option D): User-Session Lifecycle Supervisor,
//! Staged Systemd User Units, Freedesktop `.desktop` Launchers & `axonctl dogfood`.
//!
//! Strictly non-destructive: stages all user units and `.desktop` launchers inside
//! the specified `out_dir` / `runtime_dir` (never mutating host `/etc/systemd` or `~/.config`),
//! binds all services strictly to `127.0.0.1` loopback, and enforces `gpu0_or_cpu_only`.

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::app_sdk::audit_apps_workspace;
use crate::doctor::run_doctor_audit;

pub const SESSION_SUPERVISOR_SCHEMA: &str = "axon.os.session_supervisor/1";
pub const DOGFOOD_REPORT_SCHEMA: &str = "axon.os.dogfood_report/1";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServiceSpec {
    pub name: String,
    pub exec_start: String,
    pub bind_addr: String,
    pub gpu_policy: String,
    pub restart_on_failure: bool,
    pub description: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionSupervisorPlan {
    pub schema: String,
    pub runtime_dir: String,
    pub services: Vec<ServiceSpec>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DogfoodReport {
    pub schema: String,
    pub checks_passed: usize,
    pub checks_total: usize,
    pub all_passed: bool,
    pub apps_audited: usize,
    pub doctor_compliance_pct: f64,
    pub staged_files: Vec<String>,
    pub gpu_isolated: bool,
}

fn is_safe_service_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        && !name.contains("..")
}

fn is_loopback_bind(addr: &str) -> bool {
    let trimmed = addr.trim();
    if trimmed.is_empty() {
        return true; // unix socket / local-only daemon
    }
    if trimmed.starts_with("unix://") || trimmed.starts_with('/') {
        return true;
    }
    trimmed.starts_with("127.0.0.1:")
        || trimmed == "127.0.0.1"
        || trimmed.starts_with("localhost:")
        || trimmed == "localhost"
        || trimmed.starts_with("[::1]:")
}

impl SessionSupervisorPlan {
    pub fn default_for_dir(runtime_dir: &Path) -> Self {
        let rt = runtime_dir.display().to_string();
        Self {
            schema: SESSION_SUPERVISOR_SCHEMA.into(),
            runtime_dir: rt.clone(),
            services: vec![
                ServiceSpec {
                    name: "axond".into(),
                    exec_start: format!("/usr/local/bin/axond --socket {rt}/axond.sock --root {rt}/worlds"),
                    bind_addr: format!("unix://{rt}/axond.sock"),
                    gpu_policy: "gpu0_or_cpu_only".into(),
                    restart_on_failure: true,
                    description: "Axon OS World, Containment & RSI Control Plane Daemon".into(),
                },
                ServiceSpec {
                    name: "axon-mc".into(),
                    exec_start: format!("/usr/local/bin/axon-mc --bind 127.0.0.1:18777 --root {rt}/worlds"),
                    bind_addr: "127.0.0.1:18777".into(),
                    gpu_policy: "gpu0_or_cpu_only".into(),
                    restart_on_failure: true,
                    description: "Axon OS Mission Control Authenticated HTTP/SSE Dashboard".into(),
                },
                ServiceSpec {
                    name: "omniworld-server".into(),
                    exec_start: format!("python3 /home/cklaus/projects/axon/tools/omniworld/omniworld_server.py --host 127.0.0.1 --port 18496 --db {rt}/omniworld.sqlite"),
                    bind_addr: "127.0.0.1:18496".into(),
                    gpu_policy: "gpu0_or_cpu_only".into(),
                    restart_on_failure: true,
                    description: "OmniSurface Dual-Mode Browser & 10-Provider PIM Sync API".into(),
                },
                ServiceSpec {
                    name: "omni-pim-syncd".into(),
                    exec_start: "python3 /home/cklaus/projects/axon/tools/omniworld/omni_pim_oauth_daemon.py --self-test".into(),
                    bind_addr: "127.0.0.1".into(),
                    gpu_policy: "gpu0_or_cpu_only".into(),
                    restart_on_failure: true,
                    description: "Axon OS Background PIM Pull-Sync & Focus-Mode Alert Daemon".into(),
                },
            ],
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.schema != SESSION_SUPERVISOR_SCHEMA {
            return Err("SessionSupervisorDenied: invalid schema".into());
        }
        if self.services.is_empty() {
            return Err("SessionSupervisorDenied: service list cannot be empty".into());
        }
        for svc in &self.services {
            if !is_safe_service_name(&svc.name) {
                return Err(format!("SessionSupervisorDenied: unsafe service name `{}`", svc.name));
            }
            if svc.exec_start.trim().is_empty() {
                return Err(format!("SessionSupervisorDenied: empty exec_start for `{}`", svc.name));
            }
            if svc.gpu_policy != "gpu0_or_cpu_only" {
                return Err(format!(
                    "SessionSupervisorDenied: service `{}` gpu_policy `{}` forbidden (must be gpu0_or_cpu_only)",
                    svc.name, svc.gpu_policy
                ));
            }
            if !is_loopback_bind(&svc.bind_addr) {
                return Err(format!(
                    "SessionSupervisorDenied: service `{}` bind_addr `{}` must be loopback/unix",
                    svc.name, svc.bind_addr
                ));
            }
            let lower = format!("{} {}", svc.exec_start, svc.bind_addr).to_ascii_lowercase();
            if lower.contains("0.0.0.0") || lower.contains("gpu1") || lower.contains("cere-t4") {
                return Err(format!(
                    "SessionSupervisorDenied: service `{}` violates host isolation invariant",
                    svc.name
                ));
            }
        }
        Ok(())
    }
}

pub fn render_user_systemd_unit(spec: &ServiceSpec) -> String {
    let restart = if spec.restart_on_failure {
        "on-failure"
    } else {
        "no"
    };
    format!(
        "[Unit]\nDescription={}\nAfter=graphical-session.target\n\n[Service]\nType=simple\nEnvironment=AXON_GPU_POLICY={}\nExecStart={}\nRestart={}\nRestartSec=2\nNoNewPrivileges=true\nPrivateTmp=true\n\n[Install]\nWantedBy=default.target\n",
        spec.description, spec.gpu_policy, spec.exec_start, restart
    )
}

pub fn render_app_desktop_entry(app_id: &str, name: &str, entrypoint: &str) -> String {
    format!(
        "[Desktop Entry]\nType=Application\nVersion=1.0\nName={name}\nComment=Axon OS Zero-Coupling Native App ({app_id})\nExec=/usr/local/bin/axon-browser --app-id {app_id} --entrypoint {entrypoint}\nIcon=utilities-terminal\nTerminal=false\nCategories=Utility;X-Axon-OS;\nX-Axon-AppId={app_id}\n"
    )
}

pub fn stage_user_session_bundle(
    plan: &SessionSupervisorPlan,
    out_dir: &Path,
    apps_root: Option<&Path>,
) -> Result<Vec<String>, String> {
    plan.validate()?;
    let unit_dir = out_dir.join("systemd-user");
    let apps_dir = out_dir.join("applications");
    fs::create_dir_all(&unit_dir).map_err(|e| format!("mkdir systemd-user: {e}"))?;
    fs::create_dir_all(&apps_dir).map_err(|e| format!("mkdir applications: {e}"))?;

    let mut staged = Vec::new();
    for svc in &plan.services {
        let p = unit_dir.join(format!("{}.service", svc.name));
        fs::write(&p, render_user_systemd_unit(svc)).map_err(|e| format!("write {}: {e}", p.display()))?;
        staged.push(p.display().to_string());
    }

    if let Some(aroot) = apps_root {
        let manifests = audit_apps_workspace(aroot)?;
        for m in manifests {
            let safe_id = m.id.replace('/', "_");
            let nice_name = m
                .id
                .split('.')
                .map(|seg| {
                    let mut ch = seg.chars();
                    match ch.next() {
                        Some(first) => format!("{}{}", first.to_ascii_uppercase(), ch.as_str()),
                        None => String::new(),
                    }
                })
                .collect::<Vec<_>>()
                .join(" ");
            let p = apps_dir.join(format!("{safe_id}.desktop"));
            fs::write(&p, render_app_desktop_entry(&m.id, &nice_name, &m.entrypoint))
                .map_err(|e| format!("write {}: {e}", p.display()))?;
            staged.push(p.display().to_string());
        }
    }

    Ok(staged)
}

pub fn run_dogfood_checklist(runtime_dir: &Path, apps_root: &Path) -> Result<DogfoodReport, String> {
    let plan = SessionSupervisorPlan::default_for_dir(runtime_dir);
    let mut checks_passed = 0usize;
    let checks_total = 4usize;

    // 1. Supervisor plan validates strictly loopback + gpu0_or_cpu_only
    plan.validate()?;
    checks_passed += 1;

    // 2. Zero-coupling .axapp workspace audit passes
    let apps = audit_apps_workspace(apps_root)?;
    if !apps.is_empty() {
        checks_passed += 1;
    }

    // 3. Stage complete user-session systemd + .desktop launchers into runtime_dir
    let staged_files = stage_user_session_bundle(&plan, runtime_dir, Some(apps_root))?;
    if staged_files.len() >= plan.services.len() + apps.len() {
        checks_passed += 1;
    }

    // 4. Live os.doctor audit
    let doc = run_doctor_audit(None, 0, 0, false);
    if doc.compliance_pct >= 80.0 {
        checks_passed += 1;
    }

    Ok(DogfoodReport {
        schema: DOGFOOD_REPORT_SCHEMA.into(),
        checks_passed,
        checks_total,
        all_passed: checks_passed == checks_total,
        apps_audited: apps.len(),
        doctor_compliance_pct: doc.compliance_pct,
        staged_files,
        gpu_isolated: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app_sdk::scaffold_app;

    #[test]
    fn test_plan_rejects_wildcard_bind_and_bad_gpu_policy() {
        let dir = std::env::temp_dir().join(format!("axon-sup-bad-{}", std::process::id()));
        let mut plan = SessionSupervisorPlan::default_for_dir(&dir);
        assert!(plan.validate().is_ok());

        plan.services[0].bind_addr = "0.0.0.0:18777".into();
        assert!(plan.validate().is_err());

        plan.services[0].bind_addr = "127.0.0.1:18777".into();
        plan.services[0].gpu_policy = "gpu1".into();
        assert!(plan.validate().is_err());
    }

    #[test]
    fn test_stage_bundle_and_dogfood_checklist() {
        let base = std::env::temp_dir().join(format!("axon-dogfood-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let apps_root = base.join("apps");
        scaffold_app(&apps_root.join("axon-notes"), "axon.notes", "wasm_ui").unwrap();
        scaffold_app(&apps_root.join("axon-browser"), "axon.browser", "wasm_ui").unwrap();

        let rt = base.join("runtime");
        let rep = run_dogfood_checklist(&rt, &apps_root).unwrap();
        assert_eq!(rep.schema, DOGFOOD_REPORT_SCHEMA);
        assert_eq!(rep.apps_audited, 2);
        assert!(rep.gpu_isolated);
        assert!(rt.join("systemd-user/axond.service").is_file());
        assert!(rt.join("applications/axon.notes.desktop").is_file());
        assert!(rt.join("applications/axon.browser.desktop").is_file());
        let unit = fs::read_to_string(rt.join("systemd-user/axon-mc.service")).unwrap();
        assert!(unit.contains("NoNewPrivileges=true") && unit.contains("127.0.0.1:18777"));

        let _ = fs::remove_dir_all(&base);
    }
}
