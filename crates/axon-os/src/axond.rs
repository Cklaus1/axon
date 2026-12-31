//! `axond` v0.1 — Authenticated AF_UNIX Length-Prefixed JSON-RPC Daemon
//! (`docs/AXON_OS_AI_RSI_SPEC.md` OS-I1..I9).

use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::promote::{
    ArtifactAcl, ArtifactStore, EvalEvidence, PromotionGate, PromotionReceipt, Right,
    SessionTable, SlicePolicy, TaintClass,
};
use crate::world::WorldManager;

pub const AXOND_RPC_SCHEMA: &str = "axon.os.rpc/1";

// ============================================================================
// Peer credentials (SO_PEERCRED)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeerCredentials {
    pub pid: u32,
    pub uid: u32,
    pub gid: u32,
}

/// Retrieve peer credentials from a connected Unix stream via `SO_PEERCRED` (Linux).
pub fn get_peer_credentials(stream: &std::os::unix::net::UnixStream) -> io::Result<PeerCredentials> {
    use std::os::fd::AsRawFd;
    let fd = stream.as_raw_fd();
    #[cfg(target_os = "linux")]
    {
        #[repr(C)]
        struct Ucred {
            pid: i32,
            uid: u32,
            gid: u32,
        }
        let mut ucred = Ucred { pid: 0, uid: 0, gid: 0 };
        let mut len: libc::socklen_t = std::mem::size_of::<Ucred>() as libc::socklen_t;
        let rc = unsafe {
            libc::getsockopt(
                fd,
                libc::SOL_SOCKET,
                libc::SO_PEERCRED,
                &mut ucred as *mut Ucred as *mut libc::c_void,
                &mut len as *mut libc::socklen_t,
            )
        };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(PeerCredentials {
            pid: ucred.pid as u32,
            uid: ucred.uid,
            gid: ucred.gid,
        })
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = fd;
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "SO_PEERCRED is only supported on Linux",
        ))
    }
}

// ============================================================================
// Secure socket binding
// ============================================================================

/// Bind a Unix domain listener at `socket_path` with `0o600` permissions.
/// Creates parent directories if needed; removes stale socket file if present.
pub fn bind_secure_socket(socket_path: &std::path::Path) -> io::Result<std::os::unix::net::UnixListener> {
    if let Some(parent) = socket_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    // Remove stale socket file
    if socket_path.exists() {
        let _ = std::fs::remove_file(socket_path);
    }
    let listener = std::os::unix::net::UnixListener::bind(socket_path)?;
    std::fs::set_permissions(socket_path, std::fs::Permissions::from_mode(0o600))?;
    Ok(listener)
}

// ============================================================================
// Epoch time helper
// ============================================================================

pub fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RpcRequest {
    pub schema: String,
    pub id: u64,
    pub method: String,
    pub params: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RpcResponse {
    pub schema: String,
    pub id: u64,
    pub ok: bool,
    pub result: Option<serde_json::Value>,
    pub error: Option<String>,
}

// ============================================================================
// Length-prefixed framing helpers
// ============================================================================

pub const MAX_FRAME_LEN: u32 = 4 * 1024 * 1024; // 4 MiB

pub fn write_frame<W: Write>(w: &mut W, bytes: &[u8]) -> io::Result<()> {
    let len: u32 = bytes.len()
        .try_into()
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "frame exceeds u32"))?;
    w.write_all(&len.to_be_bytes())?;
    w.write_all(bytes)?;
    Ok(())
}

pub fn read_frame<R: Read>(r: &mut R) -> io::Result<Option<Vec<u8>>> {
    let mut len_buf = [0u8; 4];
    match r.read_exact(&mut len_buf) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let len = u32::from_be_bytes(len_buf);
    if len > MAX_FRAME_LEN {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("frame length {len} exceeds cap {MAX_FRAME_LEN}"),
        ));
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf)?;
    Ok(Some(buf))
}

// ============================================================================
// Linux memfd seal verification
// ============================================================================

pub fn verify_memfd_immutable_seals(fd: std::os::fd::RawFd) -> Result<(), String> {
    let seals = unsafe { libc::fcntl(fd, libc::F_GET_SEALS) };
    if seals < 0 {
        return Err(format!(
            "F_GET_SEALS failed: {}",
            io::Error::last_os_error()
        ));
    }
    let required = libc::F_SEAL_WRITE | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_SEAL;
    if (seals as i32) & required != required {
        return Err(format!(
            "UnsealedMemfd: missing seals (have {seals:#x}, required {required:#x})"
        ));
    }
    Ok(())
}

// ============================================================================
// AxondState: authenticated session-bound RPC dispatch
// ============================================================================

pub struct AxondState {
    pub worlds: WorldManager,
    pub sessions: SessionTable,
    pub slices: SlicePolicy,
    pub promote: PromotionGate,
    pub artifacts: ArtifactStore,
    pub router: crate::route::CalibrationRouter,
    pub kv_registry: crate::model_svc::KvPrefixRegistry,
    pub shadows: crate::model_svc::ShadowSlotRegistry,
    pub peer_sessions: HashMap<u32, String>,
    pub compile_cache: crate::gpu_broker::CompileArtifactCache,
    pub microvm_pool: Option<std::sync::Arc<crate::microvm_pool::MicroVmPool>>,
    pub cache_path: Option<std::path::PathBuf>,
    pub router_path: Option<std::path::PathBuf>,
    pub agent_rooms: crate::desktop::AgentRoomManager,
    pub desktop_ctx: crate::desktop::DesktopContext,
    pub pkg_manager: crate::desktop_apps::UnifiedPkgManager,
    pub desktop_rsi: crate::desktop_rsi::DesktopRsiState,
    pub vault: crate::vault::VaultStore,
    pub focus_mode: crate::human_agency::FocusMode,
    pub provenance: crate::human_agency::ProvenanceIndex,
    pub thermal_override: Option<crate::human_agency::ThermalTelemetry>,
    pub memory: crate::memory_fabric::SemanticMemoryFabric,
    pub scheduler: crate::compute_sched::SiliconScheduler,
    pub sensor_bus: crate::sensor_bus::SensorBus,
    pub settings: crate::mission_control::SystemSettings,
    pub room_budgets: crate::mission_control::RoomBudgetLedger,
    pub keyring: crate::ecosystem::KeyringBridge,
    pub voice_copilot: crate::ecosystem::VoiceCopilotRuntime,
    pub intent_bus: crate::ecosystem::OsIntentBus,
    pub weight_pool: crate::ecosystem::ResidentWeightPool,
    pub signed_registry: crate::ecosystem::SignedRegistryClient,
    pub shield: crate::shield::ShieldEngine,
    pub dbus_secrets: crate::keyring_store::FreedesktopSecretsAdapter,
    pub ctap2: crate::keyring_store::Ctap2Fido2Verifier,
    pub fleet_mesh: crate::fleet_mesh::FleetMeshController,
}

fn parse_calibration_key(params: &serde_json::Value) -> Result<crate::route::CalibrationKey, String> {
    let model_id = params.get("model_id").and_then(|v| v.as_str()).ok_or("missing model_id")?;
    let model_rev = params.get("model_rev").and_then(|v| v.as_str()).ok_or("missing model_rev")?;
    let task_class = params.get("task_class").and_then(|v| v.as_str()).ok_or("missing task_class")?;
    let policy_epoch = params.get("policy_epoch").and_then(|v| v.as_u64()).unwrap_or(0);
    Ok(crate::route::CalibrationKey { model_id: model_id.to_string(), model_rev: model_rev.to_string(), task_class: task_class.to_string(), policy_epoch })
}

fn build_kv_scope(sess: &crate::promote::SessionRecord, params: &serde_json::Value) -> Result<crate::model_svc::KvScopeKey, String> {
    let taint = match params.get("taint").and_then(|v| v.as_str()) { Some("clean") => TaintClass::Clean, _ => TaintClass::UntrustedExternal };
    let model_rev = params.get("model_rev").and_then(|v| v.as_str()).ok_or("missing model_rev")?;
    Ok(crate::model_svc::KvScopeKey { security_domain: sess.tenant.clone(), lineage_root: sess.lineage_root.clone(), taint, model_rev: model_rev.to_string() })
}

impl AxondState {
    pub fn dispatch(&mut self, bound_session_id: &str, req: &RpcRequest, now_ms: u64) -> RpcResponse {
        let result = self.dispatch_inner(bound_session_id, req, now_ms);
        match result {
            Ok(value) => RpcResponse {
                schema: AXOND_RPC_SCHEMA.to_string(),
                id: req.id,
                ok: true,
                result: Some(value),
                error: None,
            },
            Err(err) => RpcResponse {
                schema: AXOND_RPC_SCHEMA.to_string(),
                id: req.id,
                ok: false,
                result: None,
                error: Some(err),
            },
        }
    }

    fn dispatch_inner(&mut self, sid: &str, req: &RpcRequest, now_ms: u64) -> Result<serde_json::Value, String> {
        match req.method.as_str() {
            "world.fork" => self.rpc_world_fork(sid, &req.params),
            "world.seal" => self.rpc_world_seal(sid, &req.params),
            "world.rollback" => self.rpc_world_rollback(sid, &req.params),
            "world.destroy" => self.rpc_world_destroy(sid, &req.params),
            "silicon.check_slice" => self.rpc_check_slice(sid, &req.params),
            "promote.evaluate" => self.rpc_promote_evaluate(sid, &req.params, now_ms),
            "promote.activate" => self.rpc_promote_activate(sid, &req.params, now_ms),
            "ledger.put_artifact" => self.rpc_put_artifact(sid, &req.params),
            "ledger.get_artifact" => self.rpc_get_artifact(sid, &req.params),
            "ledger.harvest_clean" => self.rpc_harvest_clean(sid, &req.params),
            "session.status" => self.rpc_session_status(sid),
            "session.checkpoint_verify" => self.rpc_session_checkpoint_verify(sid, &req.params),
            "task.run" => self.rpc_task_run(sid, &req.params),
            "route.decide" => self.rpc_route_decide(sid, &req.params),
            "route.record_outcome" => self.rpc_route_record_outcome(sid, &req.params),
            "route.calibration" => self.rpc_route_calibration(sid, &req.params),
            "model.kv_pin" => self.rpc_model_kv_pin(sid, &req.params, now_ms),
            "model.kv_lookup" => self.rpc_model_kv_lookup(sid, &req.params, now_ms),
            "model.shadow_attach" => self.rpc_model_shadow_attach(sid, &req.params),
            "model.shadow_sample" => self.rpc_model_shadow_sample(sid, &req.params),
            "silicon.verify" => self.rpc_silicon_verify(sid, &req.params),
            "silicon.repair" => self.rpc_silicon_repair(sid, &req.params),
            "pod.run_wasm" => self.rpc_pod_run_wasm(sid, &req.params),
            "microvm.pool_warm" => self.rpc_microvm_pool_warm(sid, &req.params),
            "microvm.pool_status" => self.rpc_microvm_pool_status(sid),
            "microvm.pool_drain" => self.rpc_microvm_pool_drain(sid),
            "world.ephemeral_run" => self.rpc_world_ephemeral_run(sid, &req.params),
            "rsi.run_candidate" => self.rpc_rsi_run_candidate(sid, &req.params),
            "voice.probe_backends" => self.rpc_voice_probe_backends(sid),
            "ergo.hidpi_config" => self.rpc_ergo_hidpi_config(sid, &req.params),
            "compat.proton_plan" => self.rpc_compat_proton_plan(sid, &req.params),
            "hw.probe" => self.rpc_hw_probe(sid),
            "hw.plan" => self.rpc_hw_plan(sid, &req.params),
            "desktop.room_create" => self.rpc_desktop_room_create(sid, &req.params),
            "desktop.room_list" => self.rpc_desktop_room_list(sid),
            "desktop.room_destroy" => self.rpc_desktop_room_destroy(sid, &req.params),
            "desktop.context" => self.rpc_desktop_context(sid, &req.params),
            "desktop.panic_kill" => self.rpc_desktop_panic_kill(sid),
            "desktop.hud" => self.rpc_desktop_hud(sid),
            "desktop.plumbing" => self.rpc_desktop_plumbing(sid),
            "pkg.install" => self.rpc_pkg_install(sid, &req.params),
            "pkg.list" => self.rpc_pkg_list(sid),
            "pkg.rollback" => self.rpc_pkg_rollback(sid),
            "rsi.inbox_push" => self.rpc_rsi_inbox_push(sid, &req.params),
            "rsi.inbox_list" => self.rpc_rsi_inbox_list(sid),
            "rsi.idle_tick" => self.rpc_rsi_idle_tick(sid, &req.params),
            "rsi.pending_diffs" => self.rpc_rsi_pending_diffs(sid),
            "rsi.approve_diff" => self.rpc_rsi_approve_diff(sid, &req.params),
            "rsi.dismiss_diff" => self.rpc_rsi_dismiss_diff(sid, &req.params),
            "rsi.pause" => self.rpc_rsi_pause(sid, true),
            "rsi.resume" => self.rpc_rsi_pause(sid, false),
            "rsi.self_heal" => self.rpc_rsi_self_heal(sid, &req.params),
            "rsi.optimize_axon" => self.rpc_rsi_optimize_axon(sid, &req.params),
            "axon.compile_native" => self.rpc_axon_compile_native(sid, &req.params),
            "axon.check" => self.rpc_axon_check(sid, &req.params),
            "axon.gpu_lower" => self.rpc_axon_gpu_lower(sid, &req.params),
            "vault.register" => self.rpc_vault_register(sid, &req.params),
            "vault.admit" => self.rpc_vault_admit(sid, &req.params),
            "human.focus_set" => self.rpc_human_focus_set(sid, &req.params),
            "human.focus_get" => self.rpc_human_focus_get(sid),
            "human.provenance_record" => self.rpc_provenance_record(sid, &req.params),
            "human.provenance_query" => self.rpc_provenance_query(sid, &req.params),
            "therm.gate_check" => self.rpc_therm_gate_check(sid, &req.params),
            "cu.read_slice" => self.rpc_cu_read_slice(sid, &req.params),
            "cu.wc" => self.rpc_cu_wc(sid, &req.params),
            "cu.grep" => self.rpc_cu_grep(sid, &req.params),
            "cu.stat" => self.rpc_cu_stat(sid, &req.params),
            "cu.ls" => self.rpc_cu_ls(sid, &req.params),
            "cu.hash" => self.rpc_cu_hash(sid, &req.params),
            "cu.find" => self.rpc_cu_find(sid, &req.params),
            "cu.diff" => self.rpc_cu_diff(sid, &req.params),
            "cu.mutate" => self.rpc_cu_mutate(sid, &req.params),
            "mem.index_dir" => self.rpc_mem_index_dir(sid, &req.params),
            "mem.query" => self.rpc_mem_query(sid, &req.params),
            "mem.search_bm25" | "memory.search" => self.rpc_mem_search_bm25(sid, &req.params),
            "mem.diff_gens" => self.rpc_mem_diff_gens(sid, &req.params),
            "sched.submit" => self.rpc_sched_submit(sid, &req.params),
            "sched.complete" => self.rpc_sched_complete(sid, &req.params),
            "sched.status" => self.rpc_sched_status(sid),
            "interop.import_oci" => self.rpc_interop_import_oci(sid, &req.params),
            "interop.export" => self.rpc_interop_export(sid, &req.params),
            "sensor.set_led" => self.rpc_sensor_set_led(sid, &req.params),
            "sensor.grant" => self.rpc_sensor_grant(sid, &req.params),
            "sensor.admit" => self.rpc_sensor_admit(sid, &req.params),
            "attest.sign" => self.rpc_attest_sign(sid, &req.params),
            "attest.tpm_status" => self.rpc_tpm_status(sid),
            "attest.tpm_quote" => self.rpc_tpm_quote(sid, &req.params),
            "attest.tpm_verify" => self.rpc_tpm_verify(sid, &req.params),
            "os.doctor" => self.rpc_os_doctor(sid),
            "monitor.activity" => self.rpc_monitor_activity(sid, &req.params),
            "mc.snapshot" => self.rpc_mc_snapshot(sid),
            "mc.settings_update" => self.rpc_mc_settings_update(sid, &req.params),
            "mc.budget_set" => self.rpc_mc_budget_set(sid, &req.params),
            "mc.budget_record" => self.rpc_mc_budget_record(sid, &req.params),
            "mc.files_list" => self.rpc_mc_files_list(sid, &req.params),
            "ship.luks_seal_status" => self.rpc_ship_luks_seal_status(sid),
            "ship.backup_world" => self.rpc_ship_backup_world(sid, &req.params),
            "ship.restore_world" => self.rpc_ship_restore_world(sid, &req.params),
            "ship.recovery_screen" => self.rpc_ship_recovery_screen(sid, &req.params),
            "keyring.status" => self.rpc_keyring_status(sid),
            "keyring.unlock" => self.rpc_keyring_unlock(sid, &req.params),
            "keyring.lock" => self.rpc_keyring_lock(sid),
            "keyring.dbus_call" => self.rpc_keyring_dbus_call(sid, &req.params),
            "keyring.ctap2_verify" => self.rpc_keyring_ctap2_verify(sid, &req.params),
            "voice.status" => self.rpc_voice_status(sid),
            "voice.dispatch" => self.rpc_voice_dispatch(sid, &req.params),
            "intent.register" => self.rpc_intent_register(sid, &req.params),
            "intent.invoke" => self.rpc_intent_invoke(sid, &req.params),
            "pool.seal_weight" => self.rpc_pool_seal_weight(sid, &req.params),
            "pool.reserve_kv" => self.rpc_pool_reserve_kv(sid, &req.params),
            "registry.status" => self.rpc_registry_status(sid),
            "appliance.plan" => self.rpc_appliance_plan(sid, &req.params),
            "shield.status" => self.rpc_shield_status(sid),
            "shield.scan_event" => self.rpc_shield_scan_event(sid, &req.params),
            "shield.quarantine_peer" => self.rpc_shield_quarantine_peer(sid, &req.params),
            "fleet.peers" => self.rpc_fleet_peers(sid),
            "fleet.quarantine_all" => self.rpc_fleet_quarantine_all(sid, &req.params),
            "fleet.dispatch_kvm" => self.rpc_fleet_dispatch_kvm(sid, &req.params),
            "shield.mobile_audit" => self.rpc_shield_mobile_audit(sid, &req.params),
            "shield.live_scan" => self.rpc_shield_live_scan(sid, &req.params),
            "oobe.plan" => self.rpc_oobe_plan(sid, &req.params),
            "rbac.check" => self.rpc_rbac_check(sid, &req.params),
            "rsi.shadow_cycle" => self.rpc_rsi_shadow_cycle(sid, &req.params),
            "app.validate" => self.rpc_app_validate(sid, &req.params),
            _ => Err(format!("unknown method `{}`", req.method)),
        }
    }


    fn rpc_fleet_peers(&self, sid:&str)->Result<serde_json::Value,String>{ let _=self.require_active_session(sid)?; Ok(serde_json::json!({"schema":crate::fleet_mesh::FLEET_MESH_SCHEMA,"peers":self.fleet_mesh.peers()})) }
    fn rpc_fleet_quarantine_all(&mut self, sid:&str, params:&serde_json::Value)->Result<serde_json::Value,String>{ let _=self.require_active_session(sid)?; let peer=params.get("peer_id").and_then(|v|v.as_str()).ok_or("missing peer_id")?; let reason=params.get("reason").and_then(|v|v.as_str()).unwrap_or("mesh-wide quarantine"); let b=self.fleet_mesh.quarantine_mesh_wide(peer,reason)?; Ok(serde_json::json!({"quarantined":peer,"broadcasts":b})) }
    fn rpc_fleet_dispatch_kvm(&self, sid:&str, params:&serde_json::Value)->Result<serde_json::Value,String>{ let _=self.require_active_session(sid)?; let from=params.get("from_peer").and_then(|v|v.as_str()).ok_or("missing from_peer")?; let label=params.get("task_label").and_then(|v|v.as_str()).ok_or("missing task_label")?; let r=self.fleet_mesh.route_remote_kvm(from,label)?; Ok(serde_json::json!(r)) }
    fn rpc_oobe_plan(&self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        crate::oobe_rbac::OobeProfile::from_params(params)?.to_json()
    }

    fn rpc_app_validate(&self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let manifest: crate::app_sdk::AppManifest =
            serde_json::from_value(params.clone()).map_err(|e| format!("app.validate: {e}"))?;
        crate::app_sdk::validate_manifest(&manifest)?;
        Ok(serde_json::json!({ "valid": true, "id": manifest.id, "kind": manifest.kind }))
    }

    fn rpc_rsi_shadow_cycle(&mut self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let pol = crate::living_rsi::ShadowIdlePolicy::default();
        let temp_c = params.get("temp_c").and_then(|v| v.as_f64()).ok_or("rsi.shadow_cycle: missing `temp_c`")?;
        let on_ac = params.get("on_ac_power").and_then(|v| v.as_bool()).ok_or("rsi.shadow_cycle: missing `on_ac_power`")?;
        let idle_secs = params.get("idle_secs").and_then(|v| v.as_u64()).ok_or("rsi.shadow_cycle: missing `idle_secs`")?;
        let target_device = params.get("target_device").and_then(|v| v.as_str()).ok_or("rsi.shadow_cycle: missing `target_device`")?;
        let title = params.get("title").and_then(|v| v.as_str()).ok_or("rsi.shadow_cycle: missing `title`")?;
        let wrong_acc = params.get("wrong_acc").and_then(|v| v.as_u64()).ok_or("rsi.shadow_cycle: missing `wrong_acc`")?;
        let speedup = params.get("abba_speedup_pct").and_then(|v| v.as_f64()).ok_or("rsi.shadow_cycle: missing `abba_speedup_pct`")?;
        let rec = crate::living_rsi::run_shadow_cycle(
            self,
            sid,
            &pol,
            temp_c,
            on_ac,
            idle_secs,
            target_device,
            title,
            wrong_acc,
            speedup,
        )?;
        serde_json::to_value(&rec).map_err(|e| e.to_string())
    }
    fn rpc_rbac_check(&self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let role = crate::oobe_rbac::Role::parse(params.get("role").and_then(|v| v.as_str()).ok_or("rbac.check: missing `role`")?)?;
        let action = crate::oobe_rbac::Action::parse(params.get("action").and_then(|v| v.as_str()).ok_or("rbac.check: missing `action`")?)?;
        let require_fido2 = params.get("require_fido2_login").and_then(|v| v.as_bool()).unwrap_or(false);
        let fido2 = params.get("fido2_authenticated").and_then(|v| v.as_bool()).unwrap_or(false);
        let allowed = crate::oobe_rbac::WorkstationRbac::new(require_fido2).check(role, action, fido2)?;
        Ok(serde_json::json!({"schema": crate::oobe_rbac::RBAC_SCHEMA, "role": format!("{role:?}"), "action": format!("{action:?}"), "allowed": allowed, "wipe_on_logout": role.wipe_on_logout()}))
    }

    /// `vault.register` — Wave F1 (OS-SEC-3): Register a handle-scoped secret (never returns raw value).
    fn rpc_vault_register(
        &mut self,
        sid: &str,
        params: &serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let handle = params
            .get("handle")
            .and_then(|v| v.as_str())
            .ok_or("vault.register: missing `handle`")?;
        if !handle.starts_with("secret://") || handle.len() <= "secret://".len() {
            return Err("vault.register: handle must start with `secret://`".into());
        }
        let secret_value = params
            .get("secret_value")
            .and_then(|v| v.as_str())
            .ok_or("vault.register: missing `secret_value`")?;
        let pinned_hosts: Vec<String> = params
            .get("pinned_hosts")
            .and_then(|v| v.as_array())
            .ok_or("vault.register: missing `pinned_hosts` array")?
            .iter()
            .filter_map(|v| v.as_str().map(String::from))
            .collect();
        if pinned_hosts.is_empty() {
            return Err("vault.register: at least one pinned host is required".into());
        }
        let header_name = params
            .get("header_name")
            .and_then(|v| v.as_str())
            .unwrap_or("Authorization")
            .to_string();
        let meta = self
            .vault
            .register(handle, secret_value, pinned_hosts, header_name);
        serde_json::to_value(&meta).map_err(|e| e.to_string())
    }

    /// `vault.admit` — Wave F1 (OS-SEC-2 & OS-SEC-3): Evaluate secret-broker admission (never exposes raw secret).
    fn rpc_vault_admit(
        &self,
        sid: &str,
        params: &serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let handle = params
            .get("handle")
            .and_then(|v| v.as_str())
            .ok_or("vault.admit: missing `handle`")?;
        let target_host = params
            .get("target_host")
            .and_then(|v| v.as_str())
            .ok_or("vault.admit: missing `target_host`")?;
        let session_granted = params
            .get("session_granted")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let taint = match params.get("taint").and_then(|v| v.as_str()) {
            Some("untrusted") | Some("untrusted_external") => TaintClass::UntrustedExternal,
            _ => TaintClass::Clean,
        };
        let human_approved = params
            .get("human_approved")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let adm = self
            .vault
            .admit(session_granted, handle, target_host, taint, human_approved)?;
        serde_json::to_value(&adm).map_err(|e| e.to_string())
    }

    /// `human.focus_set` — Wave F1 (OS-HUMAN-2): Switch active OS focus mode.
    fn rpc_human_focus_set(
        &mut self,
        sid: &str,
        params: &serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let raw = params
            .get("focus_mode")
            .and_then(|v| v.as_str())
            .ok_or("human.focus_set: missing `focus_mode`")?;
        let mode = crate::human_agency::FocusMode::parse(raw).ok_or_else(|| {
            format!("invalid focus_mode `{raw}` (expected deep_work|co_pilot|autopilot)")
        })?;
        self.focus_mode = mode;
        Ok(serde_json::json!({ "focus_mode": self.focus_mode }))
    }

    fn rpc_human_focus_get(&self, sid: &str) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        Ok(serde_json::json!({ "focus_mode": self.focus_mode }))
    }

    /// `human.provenance_record` — Wave F1 (OS-HUMAN-3): Record agent/goal/world attribution for a path.
    fn rpc_provenance_record(
        &mut self,
        sid: &str,
        params: &serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let rec: crate::human_agency::ProvenanceRecord = serde_json::from_value(params.clone())
            .map_err(|e| format!("human.provenance_record: {e}"))?;
        self.provenance.record(rec.clone());
        serde_json::to_value(&rec).map_err(|e| e.to_string())
    }

    /// `human.provenance_query` — Wave F1 (OS-HUMAN-3): Query attribution records for a path.
    fn rpc_provenance_query(
        &self,
        sid: &str,
        params: &serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let path = params
            .get("path")
            .and_then(|v| v.as_str())
            .ok_or("human.provenance_query: missing `path`")?;
        let records = self.provenance.query_path(path);
        Ok(serde_json::json!({
            "path": path,
            "count": records.len(),
            "records": records,
        }))
    }

    /// `therm.gate_check` — Wave F1 (OS-THERM-1): Live thermal/battery/P0 RSI admission check.
    fn rpc_therm_gate_check(
        &self,
        sid: &str,
        params: &serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let telemetry = if params.get("max_temp_c").is_some()
            || params.get("battery_pct").is_some()
            || params.get("p0_active").is_some()
            || params.get("on_ac_power").is_some()
        {
            crate::human_agency::ThermalTelemetry {
                on_ac_power: params
                    .get("on_ac_power")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true),
                battery_pct: params
                    .get("battery_pct")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(100) as u8,
                max_temp_c: params
                    .get("max_temp_c")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(50.0),
                p0_active: params
                    .get("p0_active")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
            }
        } else if let Some(ov) = self.thermal_override {
            ov
        } else {
            crate::human_agency::ThermalTelemetry {
                on_ac_power: true,
                battery_pct: 100,
                max_temp_c: 55.0,
                p0_active: false,
            }
        };
        let (allowed, reason) = crate::human_agency::evaluate_thermal_rsi_gate(&telemetry);
        Ok(serde_json::json!({
            "allowed": allowed,
            "reason": reason,
            "telemetry": telemetry,
        }))
    }

    fn parse_cu_taint(params: &serde_json::Value) -> TaintClass {
        match params.get("taint").and_then(|v| v.as_str()) {
            Some("untrusted") | Some("untrusted_external") => TaintClass::UntrustedExternal,
            _ => TaintClass::Clean,
        }
    }

    fn rpc_cu_read_slice(&self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let path = params.get("path").and_then(|v| v.as_str()).ok_or("cu.read_slice: missing `path`")?;
        let max_bytes = params.get("max_bytes").and_then(|v| v.as_u64()).unwrap_or(65536) as usize;
        let max_lines = params.get("max_lines").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let env = crate::coreutils_rpc::cu_read_slice(std::path::Path::new(path), max_bytes, max_lines, Self::parse_cu_taint(params))?;
        serde_json::to_value(&env).map_err(|e| e.to_string())
    }

    fn rpc_cu_wc(&self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let path = params.get("path").and_then(|v| v.as_str()).ok_or("cu.wc: missing `path`")?;
        let env = crate::coreutils_rpc::cu_wc(std::path::Path::new(path), Self::parse_cu_taint(params))?;
        serde_json::to_value(&env).map_err(|e| e.to_string())
    }

    fn rpc_cu_grep(&self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let path = params.get("path").and_then(|v| v.as_str()).ok_or("cu.grep: missing `path`")?;
        let pattern = params.get("pattern").and_then(|v| v.as_str()).ok_or("cu.grep: missing `pattern`")?;
        let max_lines = params.get("max_lines").and_then(|v| v.as_u64()).unwrap_or(200) as usize;
        let env = crate::coreutils_rpc::cu_grep(std::path::Path::new(path), pattern, max_lines, Self::parse_cu_taint(params))?;
        serde_json::to_value(&env).map_err(|e| e.to_string())
    }

    fn rpc_cu_stat(&self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let path = params.get("path").and_then(|v| v.as_str()).ok_or("cu.stat: missing `path`")?;
        let env = crate::coreutils_rpc::cu_stat(std::path::Path::new(path), Self::parse_cu_taint(params))?;
        serde_json::to_value(&env).map_err(|e| e.to_string())
    }

    fn rpc_cu_ls(&self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let dir = params.get("dir").or_else(|| params.get("path")).and_then(|v| v.as_str()).ok_or("cu.ls: missing `dir`")?;
        let max_entries = params.get("max_entries").and_then(|v| v.as_u64()).unwrap_or(256) as usize;
        let env = crate::coreutils_rpc::cu_ls(std::path::Path::new(dir), max_entries, Self::parse_cu_taint(params))?;
        serde_json::to_value(&env).map_err(|e| e.to_string())
    }

    fn rpc_cu_hash(&self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let path = params.get("path").and_then(|v| v.as_str()).ok_or("cu.hash: missing `path`")?;
        let env = crate::coreutils_rpc::cu_hash(std::path::Path::new(path), Self::parse_cu_taint(params))?;
        serde_json::to_value(&env).map_err(|e| e.to_string())
    }


    fn rpc_cu_find(&self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let root = params.get("root").or_else(|| params.get("dir")).or_else(|| params.get("path")).and_then(|v| v.as_str()).ok_or("cu.find: missing `root`")?;
        let env = crate::coreutils_rpc::cu_find(std::path::Path::new(root), params.get("name_contains").and_then(|v| v.as_str()), params.get("kind_filter").and_then(|v| v.as_str()), params.get("max_entries").and_then(|v| v.as_u64()).unwrap_or(256) as usize, Self::parse_cu_taint(params))?;
        serde_json::to_value(&env).map_err(|e| e.to_string())
    }
    fn rpc_cu_diff(&self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let a = params.get("path_a").or_else(|| params.get("a")).and_then(|v| v.as_str()).ok_or("cu.diff: missing `path_a`")?;
        let b = params.get("path_b").or_else(|| params.get("b")).and_then(|v| v.as_str()).ok_or("cu.diff: missing `path_b`")?;
        let env = crate::coreutils_rpc::cu_diff(std::path::Path::new(a), std::path::Path::new(b), params.get("max_hunks").and_then(|v| v.as_u64()).unwrap_or(100) as usize, Self::parse_cu_taint(params))?;
        serde_json::to_value(&env).map_err(|e| e.to_string())
    }
    fn rpc_cu_mutate(&self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let op = params.get("op").and_then(|v| v.as_str()).ok_or("cu.mutate: missing `op`")?;
        let src = params.get("src").or_else(|| params.get("path")).and_then(|v| v.as_str()).ok_or("cu.mutate: missing `src`")?;
        let env = crate::coreutils_rpc::cu_mutate(op, std::path::Path::new(src), params.get("dst").and_then(|v| v.as_str()).map(std::path::Path::new), params.get("mode").and_then(|v| v.as_u64()).map(|m| m as u32), params.get("dry_run").and_then(|v| v.as_bool()).unwrap_or(false), Self::parse_cu_taint(params))?;
        serde_json::to_value(&env).map_err(|e| e.to_string())
    }
    fn rpc_mem_index_dir(&mut self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let dir = params.get("dir").or_else(|| params.get("path")).and_then(|v| v.as_str()).ok_or("mem.index_dir: missing `dir`")?;
        let gen_id = params.get("gen_id").and_then(|v| v.as_u64()).unwrap_or_else(|| self.worlds.current_gen());
        let world_id = params.get("world_id").and_then(|v| v.as_str()).unwrap_or("gen_root");
        let merkle = params.get("merkle_sha256").and_then(|v| v.as_str()).unwrap_or("live");
        let ts_ms = params.get("ts_ms").and_then(|v| v.as_u64()).unwrap_or(0);
        let rec = self.memory.index_directory(std::path::Path::new(dir), gen_id, world_id, merkle, Self::parse_cu_taint(params), ts_ms)?;
        serde_json::to_value(&rec).map_err(|e| e.to_string())
    }

    fn rpc_mem_query(&self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let q = params.get("query").or_else(|| params.get("q")).and_then(|v| v.as_str()).ok_or("mem.query: missing `query`")?;
        let max_results = params.get("max_results").and_then(|v| v.as_u64()).unwrap_or(10) as usize;
        let clean_only = params.get("clean_only").and_then(|v| v.as_bool()).unwrap_or(true);
        let hits = self.memory.query(q, max_results, clean_only);
        Ok(serde_json::json!({ "query": q, "count": hits.len(), "hits": hits }))
    }

    fn rpc_mem_search_bm25(&self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let q = params.get("query").or_else(|| params.get("q")).and_then(|v| v.as_str()).ok_or("mem.search_bm25: missing `query`")?;
        let max_results = params.get("max_results").and_then(|v| v.as_u64()).unwrap_or(10) as usize;
        let clean_only = params.get("clean_only").and_then(|v| v.as_bool()).unwrap_or(true);
        let hits = self.memory.search_bm25(q, max_results, clean_only);
        Ok(serde_json::json!({ "query": q, "count": hits.len(), "hits": hits }))
    }

    fn rpc_mem_diff_gens(&self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let gen_a = params.get("gen_a").and_then(|v| v.as_u64()).ok_or("mem.diff_gens: missing `gen_a`")?;
        let gen_b = params.get("gen_b").and_then(|v| v.as_u64()).ok_or("mem.diff_gens: missing `gen_b`")?;
        let changed = self.memory.diff_gens(gen_a, gen_b);
        Ok(serde_json::json!({ "gen_a": gen_a, "gen_b": gen_b, "changed_paths": changed }))
    }

    fn rpc_sched_submit(&mut self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let pri_s = params.get("priority").and_then(|v| v.as_str()).unwrap_or("p1");
        let pri = crate::compute_sched::PriorityClass::parse(pri_s)
            .ok_or_else(|| format!("invalid priority `{pri_s}`"))?;
        let kind_s = params.get("kind").and_then(|v| v.as_str()).unwrap_or("interactive_dev");
        let kind = crate::compute_sched::WorkloadKind::parse(kind_s)
            .ok_or_else(|| format!("invalid kind `{kind_s}`"))?;
        let target_gpu = params.get("target_gpu").and_then(|v| v.as_u64()).unwrap_or(0) as u8;
        let label = params.get("label").and_then(|v| v.as_str()).unwrap_or("job");
        let job = self.scheduler.submit(pri, kind, target_gpu, label)?;
        serde_json::to_value(&job).map_err(|e| e.to_string())
    }

    fn rpc_sched_complete(&mut self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let job_id = params.get("job_id").and_then(|v| v.as_str()).ok_or("sched.complete: missing `job_id`")?;
        Ok(serde_json::json!({ "job_id": job_id, "completed": self.scheduler.complete(job_id) }))
    }

    fn rpc_sched_status(&self, sid: &str) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        serde_json::to_value(&self.scheduler.status()).map_err(|e| e.to_string())
    }

    fn rpc_interop_import_oci(&self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let oci_dir = params.get("oci_dir").and_then(|v| v.as_str()).ok_or("interop.import_oci: missing `oci_dir`")?;
        let dst_dir = params.get("dst_dir").and_then(|v| v.as_str()).ok_or("interop.import_oci: missing `dst_dir`")?;
        let rec = crate::interop::import_oci_layout(std::path::Path::new(oci_dir), std::path::Path::new(dst_dir))?;
        serde_json::to_value(&rec).map_err(|e| e.to_string())
    }

    fn rpc_interop_export(&self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let out_dir = params.get("out_dir").and_then(|v| v.as_str()).ok_or("interop.export: missing `out_dir`")?;
        let mem_entries = self.memory.export_entries();
        let rec = crate::interop::export_lossless_bundle(
            std::path::Path::new(out_dir),
            &mem_entries,
            self.provenance.all_records(),
            self.focus_mode,
        )?;
        serde_json::to_value(&rec).map_err(|e| e.to_string())
    }

    fn rpc_sensor_set_led(&mut self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let active = params.get("active").and_then(|v| v.as_bool()).ok_or("sensor.set_led: missing `active`")?;
        self.sensor_bus.set_hw_led(active);
        Ok(serde_json::json!({ "hw_led_active": self.sensor_bus.hw_led_active() }))
    }

    fn rpc_sensor_grant(&mut self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let sensor = params.get("sensor").and_then(|v| v.as_str()).ok_or("sensor.grant: missing `sensor`")?;
        let raw_lvl = params.get("level").and_then(|v| v.as_str()).ok_or("sensor.grant: missing `level`")?;
        let level = crate::sensor_bus::SensorAccessLevel::parse(raw_lvl)
            .ok_or_else(|| format!("invalid sensor level `{raw_lvl}`"))?;
        self.sensor_bus.grant(sensor, level);
        Ok(serde_json::json!({ "sensor": sensor, "level": level }))
    }

    fn rpc_sensor_admit(&self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let sensor = params.get("sensor").and_then(|v| v.as_str()).ok_or("sensor.admit: missing `sensor`")?;
        let raw_lvl = params.get("requested").and_then(|v| v.as_str()).ok_or("sensor.admit: missing `requested`")?;
        let level = crate::sensor_bus::SensorAccessLevel::parse(raw_lvl)
            .ok_or_else(|| format!("invalid sensor level `{raw_lvl}`"))?;
        let admitted = self.sensor_bus.admit(sensor, level)?;
        Ok(serde_json::json!({ "sensor": sensor, "requested": level, "admitted": admitted }))
    }

    fn rpc_attest_sign(&self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let path = params.get("path").and_then(|v| v.as_str()).ok_or("attest.sign: missing `path`")?;
        let compiler_id = params.get("compiler_id").and_then(|v| v.as_str()).unwrap_or("axon-metal");
        let verified_contracts = params.get("verified_contracts").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let key_env = std::env::var("AXON_ATTEST_KEY").unwrap_or_else(|_| "axon-os-local-dev-attest-key".into());
        let man = crate::sensor_bus::sign_artifact_provenance(
            std::path::Path::new(path),
            compiler_id,
            verified_contracts,
            key_env.as_bytes(),
        )?;
        serde_json::to_value(&man).map_err(|e| e.to_string())
    }

    fn rpc_tpm_status(&self, sid: &str) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        serde_json::to_value(crate::tpm_boot::probe_host_tpm()).map_err(|e| e.to_string())
    }
    fn rpc_tpm_quote(&self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let get = |k: &str, d: &str| params.get(k).and_then(|v| v.as_str()).unwrap_or(d).to_string();
        let input = crate::tpm_boot::BootMeasurementInput {
            slot: get("slot", "A"), generation: params.get("generation").and_then(|v| v.as_u64()).unwrap_or(0),
            kernel_sha256: get("kernel_sha256", &"00".repeat(32)), rootfs_sha256: get("rootfs_sha256", &"00".repeat(32)),
            invariants_sha256: get("invariants_sha256", &"00".repeat(32)), policy_tag: get("policy_tag", "default"),
        };
        let nonce = get("nonce_hex", "00");
        let key = std::env::var("AXON_ATTEST_KEY").unwrap_or_else(|_| "axon-os-local-dev-attest-key".into());
        let hw = crate::tpm_boot::probe_host_tpm();
        let quote = crate::tpm_boot::create_boot_quote(&input, &nonce, key.as_bytes(), Some(&hw));
        serde_json::to_value(&quote).map_err(|e| e.to_string())
    }
    fn rpc_tpm_verify(&self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let quote: crate::tpm_boot::TpmBootQuote = serde_json::from_value(
            params.get("quote").cloned().unwrap_or(serde_json::Value::Null),
        )
        .map_err(|e| format!("attest.tpm_verify: bad quote: {e}"))?;
        let expected = params
            .get("expected_nonce_hex")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .ok_or("attest.tpm_verify: missing or empty `expected_nonce_hex`")?;
        let key = std::env::var("AXON_ATTEST_KEY")
            .unwrap_or_else(|_| "axon-os-local-dev-attest-key".into());
        match crate::tpm_boot::verify_boot_quote(&quote, expected, key.as_bytes()) {
            Ok(()) => Ok(serde_json::json!({ "valid": true, "error": null })),
            Err(e) => Ok(serde_json::json!({ "valid": false, "error": e })),
        }
    }

    /// `os.doctor` — Wave E5 (Option D): Live read-only 15-subsystem AI-native OS compliance scorecard.
    fn rpc_os_doctor(&self, sid: &str) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let report = crate::doctor::run_doctor_audit(
            None,
            self.worlds.active_worlds_count(),
            self.desktop_rsi.pending_diffs_count(),
            self.desktop_rsi.is_paused(),
        );
        serde_json::to_value(&report).map_err(|e| e.to_string())
    }

    /// `hw.probe` — strictly read-only `/sys/bus/{pci,usb,hid,acpi}/devices/*/modalias` probe.
    fn rpc_hw_probe(&self, sid: &str) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let devices = crate::hw_drivers::probe_live_devices();
        Ok(serde_json::json!({
            "device_count": devices.len(),
            "devices": devices,
        }))
    }

    fn rpc_voice_probe_backends(&self, sid: &str) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        serde_json::to_value(crate::desktop_plus::probe_local_backends()).map_err(|e| e.to_string())
    }
    fn rpc_ergo_hidpi_config(&self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let output = params.get("output_name").and_then(|v| v.as_str()).ok_or("missing output_name")?;
        let raw_scale = params.get("scale_pct").and_then(|v| v.as_u64()).ok_or("missing scale_pct")?;
        let scale = u32::try_from(raw_scale).map_err(|_| "invalid scale_pct".to_string())?;
        crate::desktop_plus::render_wayland_hidpi_config(output, scale).map(|c| serde_json::json!({"schema": crate::desktop_plus::ERGO_SCHEMA, "output_name": output, "scale_pct": scale, "config": c}))
    }
    fn rpc_compat_proton_plan(&self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let get = |k: &str| params.get(k).and_then(|v| v.as_str()).ok_or_else(|| format!("missing {k}")).map(str::to_string);
        let plan = crate::desktop_plus::build_proton_launch_plan(&get("app_name")?, &get("exe_path")?, &get("render_node")?, &get("world_prefix")?)?;
        serde_json::to_value(&plan).map_err(|e| e.to_string())
    }

    /// `hw.plan` — read-only content-addressed hardware driver, firmware, GPU ICD, and
    /// A/B `hw-freeze` manifest planner (never mutates `/sys` or invokes `modprobe`).
    fn rpc_hw_plan(&self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let standalone = params
            .get("standalone")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let plan = crate::hw_drivers::plan_live_host(standalone);
        serde_json::to_value(&plan).map_err(|e| e.to_string())
    }

    /// `axon.compile_native` — Wave D3: Content-addressed zero-LLVM `.ax` → zero-glibc ELF64
    /// compiler backed by `CompileArtifactCache` (sub-millisecond SHA-256 cache hits across restarts).
    fn rpc_axon_compile_native(
        &mut self,
        sid: &str,
        params: &serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let source = load_axon_source_param(params)?;
        let print_i64 = params
            .get("print_i64")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let entry = params
            .get("entry")
            .and_then(|v| v.as_str())
            .unwrap_or("main");
        if entry.is_empty() || !entry.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            return Err(format!("invalid entry symbol `{entry}`"));
        }

        let target = "x86_64-linux-elf64-native";
        let features = format!("entry={entry};print_i64={print_i64}");
        let key = crate::gpu_broker::CompileArtifactCache::key_for(&source, target, &features);

        // If a cached entry points to a binary deleted externally, invalidate and recompile cleanly.
        if let Some(existing) = self.compile_cache.peek(&key) {
            let still_exists = existing
                .payload_json
                .get("binary_path")
                .and_then(|v| v.as_str())
                .map(|p| std::path::Path::new(p).is_file())
                .unwrap_or(false);
            if !still_exists {
                self.compile_cache.invalidate(&key);
            }
        }

        let bin_dir = self
            .cache_path
            .as_ref()
            .and_then(|p| p.parent())
            .map(|d| d.join("native_bin"))
            .unwrap_or_else(|| std::env::temp_dir().join("axon_os_native_bin"));
        let key_for_closure = key.clone();
        let src_for_closure = source.clone();

        let (entry_art, cache_hit) = self.compile_cache.get_or_insert_with(
            &source,
            target,
            &features,
            || {
                let axon_bin = locate_axon_bin().ok_or_else(|| {
                    "axon binary not found (set AXON_BIN or build target/release/axon)".to_string()
                })?;
                std::fs::create_dir_all(&bin_dir)
                    .map_err(|e| format!("create native_bin dir: {e}"))?;
                let seq = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0);
                let tmp_src = bin_dir.join(format!(".src_{}_{}.ax", std::process::id(), seq));
                let tmp_elf = bin_dir.join(format!(".elf_{}_{}.tmp", std::process::id(), seq));
                let final_elf = bin_dir.join(format!("{}.elf", &key_for_closure[..24]));

                std::fs::write(&tmp_src, src_for_closure.as_bytes())
                    .map_err(|e| format!("write temp .ax: {e}"))?;

                let mut cmd = std::process::Command::new(&axon_bin);
                cmd.arg("build").arg("--native");
                if print_i64 {
                    cmd.arg("--print-i64");
                }
                cmd.arg(&tmp_src).arg("-o").arg(&tmp_elf);
                let output = cmd.output();
                let _ = std::fs::remove_file(&tmp_src);

                let output = match output {
                    Ok(o) => o,
                    Err(e) => {
                        let _ = std::fs::remove_file(&tmp_elf);
                        return Err(format!("launch axon build --native: {e}"));
                    }
                };
                if !output.status.success() {
                    let _ = std::fs::remove_file(&tmp_elf);
                    let stderr = String::from_utf8_lossy(&output.stderr);
                    return Err(format!(
                        "axon build --native failed (rc={:?}): {}",
                        output.status.code(),
                        stderr.trim()
                    ));
                }
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt as _;
                    let _ = std::fs::set_permissions(&tmp_elf, std::fs::Permissions::from_mode(0o755));
                }
                std::fs::rename(&tmp_elf, &final_elf).map_err(|e| {
                    let _ = std::fs::remove_file(&tmp_elf);
                    format!("atomic install native elf: {e}")
                })?;
                let elf_bytes = std::fs::metadata(&final_elf).map(|m| m.len()).unwrap_or(0);
                Ok((
                    true,
                    serde_json::json!({
                        "binary_path": final_elf.to_string_lossy(),
                        "elf_bytes": elf_bytes,
                        "sha256": key_for_closure,
                        "print_i64": print_i64,
                        "entry": entry,
                    }),
                ))
            },
        )?;

        if !cache_hit {
            if let Some(ref p) = self.cache_path {
                let _ = self.compile_cache.save_atomic(p);
            }
        }

        Ok(serde_json::json!({
            "cache_hit": cache_hit,
            "sha256": entry_art.key_sha256,
            "binary_path": entry_art.payload_json["binary_path"],
            "elf_bytes": entry_art.payload_json["elf_bytes"],
            "compile_us": entry_art.compile_us,
            "hits": entry_art.hits,
            "verified": entry_art.verified,
        }))
    }

    /// `axon.check` — Wave D3: Run static contract verification (`axon check --diag-json`)
    /// returning structured `axon.diag/1` diagnostics and `FixHint` auto-repairs.
    fn rpc_axon_check(
        &self,
        sid: &str,
        params: &serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let axon_bin = locate_axon_bin().ok_or_else(|| {
            "axon binary not found (set AXON_BIN or build target/release/axon)".to_string()
        })?;

        let (check_path, cleanup_tmp) = if let Some(p) = params.get("path").and_then(|v| v.as_str()) {
            (std::path::PathBuf::from(p), false)
        } else if let Some(src) = params.get("source").and_then(|v| v.as_str()) {
            let seq = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let tmp = std::env::temp_dir().join(format!("axon_check_{}_{}.ax", std::process::id(), seq));
            std::fs::write(&tmp, src.as_bytes()).map_err(|e| format!("write temp .ax: {e}"))?;
            (tmp, true)
        } else {
            return Err("axon.check requires `path` or `source`".into());
        };

        let out = std::process::Command::new(&axon_bin)
            .arg("check")
            .arg("--diag-json")
            .arg(&check_path)
            .output();
        if cleanup_tmp {
            let _ = std::fs::remove_file(&check_path);
        }
        let out = out.map_err(|e| format!("launch axon check --diag-json: {e}"))?;
        let stdout_s = String::from_utf8_lossy(&out.stdout).to_string();
        let stderr_s = String::from_utf8_lossy(&out.stderr).to_string();
        let diag: serde_json::Value = serde_json::from_str(stdout_s.trim())
            .unwrap_or_else(|_| serde_json::json!({ "raw_stdout": stdout_s }));
        Ok(serde_json::json!({
            "ok": out.status.success(),
            "exit_code": out.status.code().unwrap_or(-1),
            "diag": diag,
            "stderr": stderr_s,
        }))
    }

    /// `axon.gpu_lower` — Wave E3: Content-addressed tri-silicon `@[gpu]` lowering
    /// (`x86_64` AVX-512F + AMD `gfx1151` RDNA3.5 + NVIDIA `sm_120` PTX 8.7) cached in
    /// persistent SHA-256 `CompileArtifactCache` with zero external toolchains.
    fn rpc_axon_gpu_lower(
        &mut self,
        sid: &str,
        params: &serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let source = load_axon_source_param(params)?;
        let target = params
            .get("target")
            .and_then(|v| v.as_str())
            .unwrap_or("all");
        if !matches!(target, "all" | "x86_64" | "gfx1151" | "sm_120") {
            return Err(format!(
                "invalid gpu_lower target `{target}` (expected all|x86_64|gfx1151|sm_120)"
            ));
        }

        let src_for_closure = source.clone();
        let target_owned = target.to_string();
        let (entry_art, cache_hit) = self.compile_cache.get_or_insert_with(
            &source,
            "tri-silicon-gpu-lower",
            target,
            || {
                let metal_bin = locate_axon_metal_bin().ok_or_else(|| {
                    "axon-metal binary not found (set AXON_METAL_BIN or build target/release/axon-metal)"
                        .to_string()
                })?;
                let seq = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0);
                let tmp_src = std::env::temp_dir().join(format!(
                    "axon_gpu_lower_{}_{}.ax",
                    std::process::id(),
                    seq
                ));
                std::fs::write(&tmp_src, src_for_closure.as_bytes())
                    .map_err(|e| format!("write temp .ax: {e}"))?;

                let out = std::process::Command::new(&metal_bin)
                    .arg("gpu-lower")
                    .arg("--json")
                    .arg("--target")
                    .arg(&target_owned)
                    .arg(&tmp_src)
                    .output();
                let _ = std::fs::remove_file(&tmp_src);

                let out = out.map_err(|e| format!("launch axon-metal gpu-lower: {e}"))?;
                if !out.status.success() {
                    let stderr = String::from_utf8_lossy(&out.stderr);
                    return Err(format!(
                        "axon-metal gpu-lower failed (rc={:?}): {}",
                        out.status.code(),
                        stderr.trim()
                    ));
                }
                let receipt: serde_json::Value = serde_json::from_slice(&out.stdout)
                    .map_err(|e| format!("parse gpu-lower JSON receipt: {e}"))?;
                let ext_empty = receipt
                    .get("external_tools_invoked")
                    .and_then(|v| v.as_array())
                    .map(|a| a.is_empty())
                    .unwrap_or(false);
                if !ext_empty {
                    return Err("tri-silicon gpu-lower violated zero-external-toolchain invariant".into());
                }
                let passed = receipt
                    .get("passed")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                if !passed {
                    return Err("tri-silicon gpu-lower verification failed".into());
                }
                Ok((true, receipt))
            },
        )?;

        if !cache_hit {
            if let Some(ref p) = self.cache_path {
                let _ = self.compile_cache.save_atomic(p);
            }
        }

        Ok(serde_json::json!({
            "cache_hit": cache_hit,
            "sha256": entry_art.key_sha256,
            "target": target,
            "compile_us": entry_art.compile_us,
            "hits": entry_art.hits,
            "verified": entry_art.verified,
            "receipt": entry_art.payload_json,
        }))
    }

    /// `rsi.optimize_axon` — Wave D4: Run proof-carrying `@[abba]` hardware ABBA
    /// self-optimization via `axon-metal abba-opt --json`, enforce `WrongAcc == 0`
    /// fail-closed, seal an audit World snapshot, and stage a `MorningDiffCard`
    /// for human approval in `axon-hud`.
    fn rpc_rsi_optimize_axon(
        &mut self,
        sid: &str,
        params: &serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        let sess = self.require_active_session(sid)?.clone();
        if self.desktop_rsi.is_paused() {
            return Err("DesktopRsiPaused: resume before running rsi.optimize_axon".into());
        }
        // OS-THERM-1 live gate: thermal_override, else params telemetry, else live probe if available.
        let thermal: Option<crate::human_agency::ThermalTelemetry> = self.thermal_override.or_else(|| {
            let p = params;
            if p.get("max_temp_c").is_some() || p.get("battery_pct").is_some() || p.get("p0_active").is_some() || p.get("on_ac_power").is_some() {
                Some(crate::human_agency::ThermalTelemetry { on_ac_power: p.get("on_ac_power").and_then(|v| v.as_bool()).unwrap_or(true), battery_pct: p.get("battery_pct").and_then(|v| v.as_u64()).unwrap_or(100) as u8, max_temp_c: p.get("max_temp_c").and_then(|v| v.as_f64()).unwrap_or(50.0), p0_active: p.get("p0_active").and_then(|v| v.as_bool()).unwrap_or(false) })
            } else { None }
        });
        if let Some(t) = thermal {
            let (ok, reason) = crate::human_agency::evaluate_thermal_rsi_gate(&t);
            if !ok { return Err(format!("ThermalRsiGateBlocked: {reason}")); }
        }
        let metal_bin = locate_axon_metal_bin().ok_or_else(|| {
            "axon-metal binary not found (set AXON_METAL_BIN or build target/release/axon-metal)"
                .to_string()
        })?;
        let iters = params
            .get("iters")
            .and_then(|v| v.as_u64())
            .unwrap_or(50)
            .clamp(5, 2000);
        let label = params
            .get("label")
            .and_then(|v| v.as_str())
            .unwrap_or("abba_axon_opt")
            .to_string();

        let (input_path, cleanup_tmp) = if let Some(p) = params.get("path").and_then(|v| v.as_str()) {
            (std::path::PathBuf::from(p), false)
        } else if let Some(src) = params.get("source").and_then(|v| v.as_str()) {
            let seq = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let tmp = std::env::temp_dir().join(format!(
                "axon_abba_opt_{}_{}.ax",
                std::process::id(),
                seq
            ));
            std::fs::write(&tmp, src.as_bytes()).map_err(|e| format!("write temp .ax: {e}"))?;
            (tmp, true)
        } else {
            return Err("rsi.optimize_axon requires `path` or `source`".into());
        };

        let cache_jsonl = self
            .cache_path
            .as_ref()
            .and_then(|p| p.parent())
            .map(|d| d.join("abba_cache.jsonl"));

        let mut cmd = std::process::Command::new(&metal_bin);
        cmd.arg("abba-opt")
            .arg("--json")
            .arg("--iters")
            .arg(iters.to_string());
        if let Some(ref c) = cache_jsonl {
            cmd.arg("--cache").arg(c);
        }
        cmd.arg(&input_path);
        let out = cmd.output();
        if cleanup_tmp {
            let _ = std::fs::remove_file(&input_path);
        }
        let out = out.map_err(|e| format!("launch axon-metal abba-opt: {e}"))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            return Err(format!(
                "axon-metal abba-opt failed (rc={:?}): {}",
                out.status.code(),
                stderr.trim()
            ));
        }

        let receipt: serde_json::Value = serde_json::from_slice(&out.stdout)
            .map_err(|e| format!("parse abba-opt receipt JSON: {e}"))?;
        let results = receipt
            .get("functions")
            .or_else(|| receipt.get("results"))
            .and_then(|v| v.as_array())
            .ok_or_else(|| "abba-opt receipt missing `functions` array".to_string())?;
        if results.is_empty() {
            return Err("abba-opt found zero @[abba]/@[self_opt] functions in input".into());
        }

        let mut max_speedup = 1.0_f64;
        let mut fn_summaries = Vec::new();
        for r in results {
            let wrong_acc = r.get("wrong_acc").and_then(|v| v.as_u64()).unwrap_or(1);
            if wrong_acc != 0 {
                let fn_name = r.get("fn_name").and_then(|v| v.as_str()).unwrap_or("unknown");
                return Err(format!(
                    "AbbaVerificationFailed: `{fn_name}` had wrong_acc={wrong_acc} (must be 0)"
                ));
            }
            let sp = r.get("speedup_x").and_then(|v| v.as_f64()).unwrap_or(1.0);
            if sp > max_speedup {
                max_speedup = sp;
            }
            let fn_name = r.get("fn_name").and_then(|v| v.as_str()).unwrap_or("fn");
            let folds = r.get("folds").and_then(|v| v.as_u64()).unwrap_or(0);
            let opt_ns = r.get("opt_ns").and_then(|v| v.as_f64()).unwrap_or(0.0);
            fn_summaries.push(format!("{fn_name}: {sp:.2}x ({opt_ns:.1}ns, folds={folds}, WrongAcc=0)"));
        }

        // Seal the verified ABBA receipt inside a speculative World for atomic CAS promotion.
        let base_gen = self.worlds.current_gen();
        let world = self
            .worlds
            .fork(base_gen, &label, sid)
            .map_err(|e| format!("world.fork for abba receipt: {e}"))?;
        let receipt_path = world.work_dir.join("abba_receipt.json");
        let _ = std::fs::write(
            &receipt_path,
            serde_json::to_vec_pretty(&receipt).unwrap_or_default(),
        );
        let snap = self
            .worlds
            .seal(&world.world_id, "abba_verified")
            .map_err(|e| format!("world.seal for abba receipt: {e}"))?;

        let decision_id = format!(
            "abba_{}",
            snap.merkle_sha256.chars().take(12).collect::<String>()
        );
        let card = self.desktop_rsi.stage_morning_diff(
            crate::desktop_rsi::MorningDiffCard {
                schema: "axon.os.morning_diff/1".to_string(),
                diff_id: String::new(),
                item_id: format!("abba_{}", label),
                label: label.clone(),
                summary: format!("@[abba] self-opt verified: {}", fn_summaries.join("; ")),
                base_gen,
                world_id: world.world_id,
                snapshot_id: snap.snapshot_id,
                merkle_sha256: snap.merkle_sha256,
                abba_speedup_x: max_speedup,
                adjudicator_lineage: format!("abba_hw_verifier:{}", sess.lineage_root),
                decision_id,
                status: "pending".to_string(),
            },
        );

        Ok(serde_json::json!({
            "receipt": receipt,
            "staged_diff": card,
            "pending_diffs_count": self.desktop_rsi.pending_diffs_count(),
        }))
    }

    fn rpc_microvm_pool_drain(&mut self, sid: &str) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let drained_slots = if let Some(pool) = self.microvm_pool.take() {
            let n = pool.status().standby_ready;
            pool.shutdown();
            n
        } else {
            0
        };
        Ok(serde_json::json!({
            "drained": true,
            "drained_slots": drained_slots,
        }))
    }

    fn rpc_desktop_room_create(
        &mut self,
        sid: &str,
        params: &serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        self.sessions.authorize(sid, Right::WorldFork)?;
        let name = params
            .get("name")
            .and_then(|v| v.as_str())
            .ok_or("missing room name")?;
        let workspace_id = params
            .get("workspace_id")
            .and_then(|v| v.as_u64())
            .unwrap_or(1) as u32;
        let isolation = params
            .get("isolation")
            .and_then(|v| v.as_str())
            .unwrap_or("landlock");
        let budget_ms = params
            .get("budget_ms")
            .and_then(|v| v.as_u64())
            .unwrap_or(60_000);
        let base_gen = params
            .get("base_gen")
            .and_then(|v| v.as_u64())
            .unwrap_or_else(|| self.worlds.current_gen());
        let handle = self.worlds.fork(base_gen, &format!("room_{name}"), sid)?;
        match self.agent_rooms.create_room(
            name,
            workspace_id,
            handle.world_id.clone(),
            sid,
            isolation,
            budget_ms,
        ) {
            Ok(room) => serde_json::to_value(&room).map_err(|e| e.to_string()),
            Err(e) => {
                let _ = self.worlds.destroy(&handle.world_id);
                Err(e)
            }
        }
    }

    fn rpc_desktop_room_list(&self, sid: &str) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let rooms = self.agent_rooms.list_rooms_for_session(sid);
        Ok(serde_json::json!({
            "count": rooms.len(),
            "rooms": rooms,
        }))
    }

    fn rpc_desktop_room_destroy(
        &mut self,
        sid: &str,
        params: &serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let room_id = params
            .get("room_id")
            .and_then(|v| v.as_str())
            .ok_or("missing room_id")?;
        let room = self.agent_rooms.destroy_room(room_id, sid)?;
        let _ = self.worlds.destroy(&room.world_id);
        Ok(serde_json::json!({
            "destroyed": true,
            "room_id": room.room_id,
            "world_id": room.world_id,
        }))
    }

    fn rpc_desktop_context(
        &mut self,
        sid: &str,
        params: &serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        if let Some(ws) = params.get("active_workspace").and_then(|v| v.as_u64()) {
            self.desktop_ctx.active_workspace = ws as u32;
        }
        if let Some(title) = params.get("active_window_title").and_then(|v| v.as_str()) {
            self.desktop_ctx.active_window_title = title.to_string();
        }
        if let Some(app_id) = params.get("active_app_id").and_then(|v| v.as_str()) {
            self.desktop_ctx.active_app_id = app_id.to_string();
        }
        if let Some(room) = params.get("active_room_id") {
            self.desktop_ctx.active_room_id = room.as_str().map(String::from);
        }
        serde_json::to_value(&self.desktop_ctx).map_err(|e| e.to_string())
    }

    fn rpc_desktop_panic_kill(&mut self, sid: &str) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let (room_wids, panic_seq) = self.agent_rooms.trip_panic_kill();
        let rooms_terminated = room_wids.len();
        let mut worlds_destroyed = 0usize;
        for wid in room_wids {
            if self.worlds.destroy(&wid).is_ok() {
                worlds_destroyed += 1;
            }
        }
        let kvm_slots_drained = if let Some(pool) = self.microvm_pool.take() {
            let n = pool.status().standby_ready;
            pool.shutdown();
            n
        } else {
            0
        };
        let rec = crate::desktop::PanicKillReceipt {
            schema: crate::desktop::PANIC_KILL_SCHEMA.to_string(),
            kill_latch_tripped: true,
            rooms_terminated,
            worlds_destroyed,
            kvm_slots_drained,
            desktop_session_preserved: true,
            panic_seq,
        };
        serde_json::to_value(&rec).map_err(|e| e.to_string())
    }

    fn rpc_desktop_hud(&self, sid: &str) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let (kvm_ready, kvm_target) = self
            .microvm_pool
            .as_ref()
            .map(|p| {
                let s = p.status();
                (s.standby_ready, s.standby_target)
            })
            .unwrap_or((0, 0));
        let snap = crate::desktop::build_hud_snapshot(
            self.worlds.active_worlds_count(),
            self.agent_rooms.total_room_count(),
            kvm_ready,
            kvm_target,
            self.desktop_rsi.pending_diffs_count(),
            self.desktop_rsi.is_paused(),
        );
        serde_json::to_value(&snap).map_err(|e| e.to_string())
    }

    fn rpc_desktop_plumbing(&self, sid: &str) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let st = crate::desktop_apps::probe_desktop_plumbing();
        serde_json::to_value(&st).map_err(|e| e.to_string())
    }

    fn rpc_pkg_install(
        &mut self,
        sid: &str,
        params: &serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        self.sessions.authorize(sid, Right::WorldFork)?;
        let name = params
            .get("name")
            .and_then(|v| v.as_str())
            .ok_or("missing package name")?;
        let version = params
            .get("version")
            .and_then(|v| v.as_str())
            .unwrap_or("1.0.0");
        let backend = params
            .get("backend")
            .and_then(|v| v.as_str())
            .unwrap_or("pkg_store");
        let source_dir = params
            .get("source_dir")
            .and_then(|v| v.as_str())
            .map(std::path::PathBuf::from);
        let rec = self.pkg_manager.install(
            name,
            version,
            backend,
            source_dir.as_deref(),
            &mut self.worlds,
            sid,
        )?;
        serde_json::to_value(&rec).map_err(|e| e.to_string())
    }

    fn rpc_pkg_list(&self, sid: &str) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let pkgs = self.pkg_manager.list();
        Ok(serde_json::json!({ "count": pkgs.len(), "packages": pkgs }))
    }

    fn rpc_pkg_rollback(&mut self, sid: &str) -> Result<serde_json::Value, String> {
        self.sessions.authorize(sid, Right::WorldFork)?;
        let pkgs = self.pkg_manager.rollback()?;
        Ok(serde_json::json!({ "rolled_back": true, "packages": pkgs }))
    }

    fn rpc_rsi_inbox_push(
        &mut self,
        sid: &str,
        params: &serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let req: crate::desktop_rsi::RsiInboxPushRequest = serde_json::from_value(params.clone())
            .map_err(|e| format!("invalid rsi.inbox_push params: {e}"))?;
        let item = self.desktop_rsi.push_inbox(&req)?;
        serde_json::to_value(&item).map_err(|e| e.to_string())
    }

    fn rpc_rsi_inbox_list(&self, sid: &str) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let items = self.desktop_rsi.inbox_items();
        Ok(serde_json::json!({ "count": items.len(), "items": items }))
    }

    fn rpc_rsi_idle_tick(
        &mut self,
        sid: &str,
        params: &serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        let screen_locked = params
            .get("screen_locked")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let power_safe = params
            .get("power_safe")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let rec = crate::desktop_rsi::run_idle_tick(self, sid, screen_locked, power_safe)?;
        serde_json::to_value(&rec).map_err(|e| e.to_string())
    }

    fn rpc_rsi_pending_diffs(&self, sid: &str) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let diffs = self.desktop_rsi.pending_diffs();
        Ok(serde_json::json!({ "count": diffs.len(), "diffs": diffs }))
    }

    fn rpc_rsi_approve_diff(
        &mut self,
        sid: &str,
        params: &serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        let diff_id = params
            .get("diff_id")
            .and_then(|v| v.as_str())
            .ok_or("missing diff_id")?;
        crate::desktop_rsi::approve_morning_diff(self, sid, diff_id)
    }

    fn rpc_rsi_dismiss_diff(
        &mut self,
        sid: &str,
        params: &serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        let diff_id = params
            .get("diff_id")
            .and_then(|v| v.as_str())
            .ok_or("missing diff_id")?;
        crate::desktop_rsi::dismiss_morning_diff(self, sid, diff_id)
    }

    fn rpc_rsi_pause(&mut self, sid: &str, paused: bool) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        self.desktop_rsi.set_paused(paused);
        Ok(serde_json::json!({ "paused": self.desktop_rsi.is_paused() }))
    }

    fn rpc_rsi_self_heal(
        &mut self,
        sid: &str,
        params: &serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        let component = params
            .get("component")
            .and_then(|v| v.as_str())
            .ok_or("missing component")?;
        let failed_wid = params.get("failed_world_id").and_then(|v| v.as_str());
        let err_log = params
            .get("error_log")
            .and_then(|v| v.as_str())
            .unwrap_or("startup failure");
        let rec = crate::desktop_rsi::self_heal_startup(self, sid, component, failed_wid, err_log)?;
        serde_json::to_value(&rec).map_err(|e| e.to_string())
    }

    fn rpc_world_fork(&mut self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        self.sessions.authorize(sid, Right::WorldFork)?;
        let base_gen = params.get("base_gen").and_then(|v| v.as_u64()).ok_or("missing base_gen")?;
        let label = params.get("label").and_then(|v| v.as_str()).ok_or("missing label")?;
        let handle = self.worlds.fork(base_gen, label, sid)?;
        serde_json::to_value(&handle).map_err(|e| e.to_string())
    }

    fn rpc_world_seal(&mut self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        self.sessions.authorize(sid, Right::WorldFork)?;
        let world_id = params.get("world_id").and_then(|v| v.as_str()).ok_or("missing world_id")?;
        let tag = params.get("tag").and_then(|v| v.as_str()).ok_or("missing tag")?;
        let snap = self.worlds.seal(world_id, tag)?;
        serde_json::to_value(&snap).map_err(|e| e.to_string())
    }

    fn rpc_world_rollback(&mut self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        self.sessions.authorize(sid, Right::WorldFork)?;
        let world_id = params.get("world_id").and_then(|v| v.as_str()).ok_or("missing world_id")?;
        let revoked = self.worlds.rollback(world_id)?;
        Ok(serde_json::json!({ "revoked_handles": revoked }))
    }

    fn rpc_world_destroy(&mut self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        self.sessions.authorize(sid, Right::WorldFork)?;
        let world_id = params.get("world_id").and_then(|v| v.as_str()).ok_or("missing world_id")?;
        let revoked = self.worlds.destroy(world_id)?;
        Ok(serde_json::json!({ "revoked_handles": revoked }))
    }

    /// Run a task in an ephemeral world that is ALWAYS destroyed before returning.
    fn rpc_world_ephemeral_run(&mut self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        self.sessions.authorize(sid, Right::WorldFork)?;
        let Some(param_map) = params.as_object() else {
            return Err("world.ephemeral_run requires JSON object params".into());
        };
        let base_gen = param_map.get("base_gen").and_then(|v| v.as_u64()).unwrap_or(0);
        let handle = self.worlds.fork(base_gen, "ephemeral", sid)?;
        let world_id = handle.world_id.clone();
        let mut task_map = param_map.clone();
        task_map.insert("world_id".to_string(), serde_json::Value::String(world_id.clone()));
        let task_params = serde_json::Value::Object(task_map);
        let result = self.rpc_task_run(sid, &task_params);
        // Always destroy the ephemeral world even on task failure
        let _ = self.worlds.destroy(&world_id);
        match result {
            Ok(val) => {
                let mut obj = val.as_object().cloned().unwrap_or_default();
                obj.insert("ephemeral_destroyed".to_string(), serde_json::Value::Bool(true));
                Ok(serde_json::Value::Object(obj))
            }
            Err(e) => Err(e),
        }
    }

    fn rpc_check_slice(&mut self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let device_id = params.get("device_id").and_then(|v| v.as_str()).ok_or("missing device_id")?;
        let slice = self.slices.check_slice_access(&self.sessions, sid, device_id)?;
        serde_json::to_value(slice).map_err(|e| e.to_string())
    }

    fn rpc_promote_evaluate(&mut self, sid: &str, params: &serde_json::Value, now_ms: u64) -> Result<serde_json::Value, String> {
        let snap_id = params.get("snapshot_id").and_then(|v| v.as_str()).ok_or("missing snapshot_id")?;
        let snap = self.worlds.get_snapshot(snap_id).cloned().ok_or(format!("unknown snapshot `{snap_id}`"))?;
        let target_slot = params.get("target_slot").and_then(|v| v.as_str()).ok_or("missing target_slot")?;
        let evidence: EvalEvidence = serde_json::from_value(params.get("evidence").cloned().unwrap_or(serde_json::Value::Null))
            .map_err(|e| format!("invalid evidence: {e}"))?;
        let extra_min_speedup_x = params.get("extra_min_speedup_x").and_then(|v| v.as_f64());
        let ttl_ms = params.get("ttl_ms").and_then(|v| v.as_u64()).unwrap_or(60_000);
        let receipt = self.promote.evaluate(&self.sessions, sid, &snap, target_slot, &evidence, extra_min_speedup_x, now_ms, ttl_ms)?;
        serde_json::to_value(&receipt).map_err(|e| e.to_string())
    }

    fn rpc_promote_activate(&mut self, sid: &str, params: &serde_json::Value, now_ms: u64) -> Result<serde_json::Value, String> {
        let receipt: PromotionReceipt = serde_json::from_value(params.get("receipt").cloned().unwrap_or(serde_json::Value::Null))
            .map_err(|e| format!("invalid receipt: {e}"))?;
        let new_gen = self.promote.activate(&self.sessions, sid, &mut self.worlds, &receipt, now_ms)?;
        Ok(serde_json::json!({ "new_gen": new_gen }))
    }

    fn rpc_put_artifact(&mut self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let sess = self.sessions.authorize(sid, Right::HarvestDataset)?;
        let data_utf8 = params.get("data_utf8").and_then(|v| v.as_str()).ok_or("missing data_utf8")?;
        let taint = match params.get("taint").and_then(|v| v.as_str()) {
            Some("clean") => TaintClass::Clean,
            _ => TaintClass::UntrustedExternal,
        };
        let attested = params.get("attested_for_harvest").and_then(|v| v.as_bool()).unwrap_or(false);
        let acl = ArtifactAcl { tenant: sess.tenant.clone(), taint, attested_for_harvest: attested };
        let digest = self.artifacts.put(data_utf8.as_bytes().to_vec(), acl);
        Ok(serde_json::json!({ "digest": digest }))
    }

    fn rpc_get_artifact(&mut self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let sess = self.sessions.authorize(sid, Right::HarvestDataset)?;
        let digest = params.get("digest").and_then(|v| v.as_str()).ok_or("missing digest")?;
        let bytes = self.artifacts.get(digest, &sess.tenant)?;
        let data_utf8 = String::from_utf8(bytes.to_vec()).map_err(|_| "non-utf8 artifact".to_string())?;
        Ok(serde_json::json!({ "data_utf8": data_utf8 }))
    }

    fn rpc_harvest_clean(&mut self, sid: &str, _params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let sess = self.sessions.authorize(sid, Right::HarvestDataset)?;
        let digests = self.artifacts.harvest_clean_digests(&sess.tenant);
        Ok(serde_json::json!({ "digests": digests }))
    }

    fn rpc_session_status(&mut self, sid: &str) -> Result<serde_json::Value, String> {
        let sess = self.sessions.authorize(sid, Right::WorldFork)?;
        Ok(serde_json::json!({
            "session_id": &sess.session_id,
            "lineage_root": &sess.lineage_root,
            "tenant": &sess.tenant,
            "budget_remaining": sess.budget_remaining,
            "current_gen": self.worlds.current_gen(),
        }))
    }

    fn rpc_session_checkpoint_verify(&mut self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.sessions.authorize(sid, Right::WorldFork)?;
        let raw_name = params
            .get("checkpoint_name")
            .or_else(|| params.get("path"))
            .and_then(|v| v.as_str())
            .ok_or("missing checkpoint_name")?;
        if raw_name.is_empty()
            || raw_name == "."
            || raw_name == ".."
            || raw_name.contains('/')
            || raw_name.contains('\\')
            || raw_name.contains("..")
        {
            return Err("invalid checkpoint filename (must be a plain filename within root/checkpoints)".into());
        }
        let confined = self.worlds.root_dir().join("checkpoints").join(raw_name);
        let key_hex = params.get("signing_key_hex").and_then(|v| v.as_str()).ok_or("missing signing_key_hex")?;
        if key_hex.is_empty() || key_hex.len() % 2 != 0 { return Err("bad hex".into()); }
        let key_bytes = (0..key_hex.len()).step_by(2).map(|i| u8::from_str_radix(&key_hex[i..i+2], 16).map_err(|_| "bad hex".to_string())).collect::<Result<Vec<u8>, _>>()?;
        let cp = crate::merkle_sync::load_and_verify_checkpoint(&confined, &key_bytes)?;
        Ok(serde_json::json!({ "verified": true, "checkpoint_id": cp.checkpoint_id, "world_gen": cp.world_gen, "schema": cp.schema, "merkle_sha256": cp.merkle_sha256 }))
    }

    pub(crate) fn require_active_session(&self, sid: &str) -> Result<&crate::promote::SessionRecord, String> {
        let rec = self.sessions.get(sid).ok_or_else(|| format!("unknown session `{sid}`"))?;
        if rec.revoked { return Err(format!("session `{sid}` is revoked")); }
        Ok(rec)
    }

    fn rpc_task_run(&mut self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        self.sessions.authorize(sid, Right::WorldFork)?;
        let world_id = params.get("world_id").and_then(|v| v.as_str()).ok_or("missing world_id")?;
        let world = self.worlds.get_world(world_id).cloned().ok_or(format!("unknown world `{world_id}`"))?;
        if world.session_id != sid { return Err("cross-session world access denied".into()); }
        let timeout_ms = params.get("timeout_ms").and_then(|v| v.as_u64()).unwrap_or(5000);
        let max_output_bytes = params.get("max_output_bytes").and_then(|v| v.as_u64()).unwrap_or(65536) as usize;

        let isolation_raw = match params.get("isolation") {
            None | Some(serde_json::Value::Null) => None,
            Some(v) => Some(v.as_str().ok_or("isolation must be a string")?),
        };
        if let Some(iso_str) = isolation_raw {
            let tier = crate::pod::TaskIsolationTier::from_str_cli(iso_str)?;
            match tier {
                crate::pod::TaskIsolationTier::Landlock => {
                    let program = params.get("program").and_then(|v| v.as_str()).ok_or("missing program")?;
                    let args: Vec<String> = params.get("args").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect()).unwrap_or_default();
                    let spec = crate::task::TaskSpec { world_id: world_id.to_string(), program: program.to_string(), args, timeout_ms, max_output_bytes };
                    let limits = crate::task::TaskLimits {
                        enable_landlock: true,
                        enable_seccomp: true,
                        ..Default::default()
                    };
                    let exit = crate::task::run_sandboxed_task_with_limits(&mut self.worlds, &spec, &limits)?;
                    let mut val = serde_json::to_value(&exit).map_err(|e| e.to_string())?;
                    if let Some(obj) = val.as_object_mut() {
                        obj.insert("isolation".into(), serde_json::Value::String("landlock".into()));
                        obj.insert("seccomp_applied".into(), serde_json::Value::Bool(cfg!(all(target_os = "linux", target_arch = "x86_64"))));
                    }
                    return Ok(val);
                }
                crate::pod::TaskIsolationTier::PodWasm => {
                    let module_bytes = if let Some(wat) = params.get("wat_utf8").and_then(|v| v.as_str()) {
                        wat.as_bytes().to_vec()
                    } else {
                        let program = params.get("program").and_then(|v| v.as_str()).ok_or("pod_wasm requires wat_utf8 or relative program path")?;
                        let rel = crate::pod::PodVfs::normalize_path(program)?;
                        let p = world.work_dir.join(&rel);
                        let meta = std::fs::symlink_metadata(&p).map_err(|e| format!("pod_wasm module `{rel}`: {e}"))?;
                        if meta.file_type().is_symlink() {
                            return Err("pod_wasm refuses symlinked module paths".into());
                        }
                        let canon_root = std::fs::canonicalize(&world.work_dir)
                            .map_err(|e| format!("canonicalize world dir: {e}"))?;
                        let canon_p = std::fs::canonicalize(&p)
                            .map_err(|e| format!("canonicalize pod_wasm module `{rel}`: {e}"))?;
                        if !canon_p.starts_with(&canon_root) {
                            return Err("pod_wasm refuses symlink traversal outside world dir".into());
                        }
                        std::fs::read(&canon_p).map_err(|e| format!("read pod_wasm module `{rel}`: {e}"))?
                    };
                    let fuel_limit = params.get("fuel_limit").and_then(|v| v.as_u64()).unwrap_or(100_000);
                    let mut vfs = crate::pod::PodVfs::default();
                    let exit = crate::pod::run_wasm_pod(
                        &mut vfs,
                        &crate::pod::WasmPodSpec { module_bytes, fuel_limit, timeout_ms },
                    )?;
                    return Ok(serde_json::json!({
                        "task_id": format!("pod_wasm_{}", world_id),
                        "exit_code": exit.exit_code,
                        "timed_out": false,
                        "killed": false,
                        "stdout": exit.stdout,
                        "stderr": exit.stderr,
                        "isolation": "pod_wasm",
                        "fuel_limit": exit.fuel_limit,
                        "elapsed_us": exit.elapsed_us,
                        "vfs_merkle_sha256": exit.vfs_merkle_sha256,
                    }));
                }
                crate::pod::TaskIsolationTier::MicroVm => {
                    let program = params.get("program").and_then(|v| v.as_str()).ok_or("missing program")?;
                    let args: Vec<String> = params.get("args").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect()).unwrap_or_default();
                    let spec = crate::task::TaskSpec { world_id: world_id.to_string(), program: program.to_string(), args, timeout_ms: timeout_ms.max(10_000), max_output_bytes };
                    if let Some(pool) = self.microvm_pool.clone() {
                        if pool.can_run_warm(program) {
                            let (exit, metrics) = pool.run_task(&mut self.worlds, &spec)?;
                            let mut val = serde_json::to_value(&exit).map_err(|e| e.to_string())?;
                            if let Some(obj) = val.as_object_mut() {
                                obj.insert("isolation".into(), serde_json::Value::String("microvm".into()));
                                obj.insert("pool_hit".into(), serde_json::Value::Bool(metrics.pool_hit));
                                obj.insert("restore_ms".into(), serde_json::json!(metrics.restore_ms));
                                obj.insert("rpc_ms".into(), serde_json::json!(metrics.rpc_ms));
                                obj.insert("total_ms".into(), serde_json::json!(metrics.total_ms));
                                obj.insert("zero_state_carryover".into(), serde_json::Value::Bool(metrics.zero_state_carryover));
                            }
                            return Ok(val);
                        }
                    }
                    let exit = crate::microvm_task::run_microvm_task(&mut self.worlds, &spec, None)?;
                    let mut val = serde_json::to_value(&exit).map_err(|e| e.to_string())?;
                    if let Some(obj) = val.as_object_mut() {
                        obj.insert("isolation".into(), serde_json::Value::String("microvm".into()));
                        obj.insert("pool_hit".into(), serde_json::Value::Bool(false));
                        obj.insert("zero_state_carryover".into(), serde_json::Value::Bool(true));
                    }
                    return Ok(val);
                }
            }
        }

        let program = params.get("program").and_then(|v| v.as_str()).ok_or("missing program")?;
        let args: Vec<String> = params.get("args").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect()).unwrap_or_default();
        let exit = crate::task::run_sandboxed_task(&mut self.worlds, &crate::task::TaskSpec { world_id: world_id.to_string(), program: program.to_string(), args, timeout_ms, max_output_bytes })?;
        serde_json::to_value(&exit).map_err(|e| e.to_string())
    }

    fn rpc_route_decide(&mut self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let sess = self.require_active_session(sid)?;
        let lineage = sess.lineage_root.clone();
        let key = parse_calibration_key(params)?;
        let daemon_confidence = params.get("daemon_confidence").and_then(|v| v.as_f64()).ok_or("missing daemon_confidence")?;
        let dec = self.router.decide(&lineage, key, daemon_confidence);
        serde_json::to_value(&dec).map_err(|e| e.to_string())
    }

    fn rpc_route_record_outcome(&mut self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let sess = self.sessions.authorize(sid, Right::PromoteEvaluate)?;
        let lineage = sess.lineage_root.clone();
        let decision_id = params.get("decision_id").and_then(|v| v.as_str()).ok_or("missing decision_id")?;
        let ground_truth_ok = params.get("ground_truth_ok").and_then(|v| v.as_bool()).ok_or("missing ground_truth_ok")?;
        self.router.record_outcome(decision_id, &lineage, ground_truth_ok)?;
        if let Some(ref rp) = self.router_path {
            let _ = self.router.save_atomic(rp);
        }
        Ok(serde_json::json!({ "ok": true }))
    }

    fn rpc_rsi_run_candidate(&mut self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let req: crate::rsi_loop::RsiCandidateRequest = serde_json::from_value(params.clone())
            .map_err(|e| format!("invalid rsi.run_candidate params: {e}"))?;
        let receipt = crate::rsi_loop::run_rsi_candidate(self, sid, &req)?;
        serde_json::to_value(&receipt).map_err(|e| e.to_string())
    }

    fn rpc_route_calibration(&self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let key = parse_calibration_key(params)?;
        let rep = self.router.calibration(&key);
        serde_json::to_value(&rep).map_err(|e| e.to_string())
    }

    fn rpc_model_kv_pin(&mut self, sid: &str, params: &serde_json::Value, now_ms: u64) -> Result<serde_json::Value, String> {
        let sess = self.require_active_session(sid)?;
        let scope = build_kv_scope(sess, params)?;
        let raw_tokens = params.get("prefix_tokens").and_then(|v| v.as_array()).ok_or("missing prefix_tokens")?;
        let mut prefix_tokens = Vec::with_capacity(raw_tokens.len());
        for v in raw_tokens {
            let n = v.as_u64().ok_or("prefix_tokens elements must be unsigned integers")?;
            let tok = u32::try_from(n).map_err(|_| "prefix_tokens element exceeds u32")?;
            prefix_tokens.push(tok);
        }
        let ttl_ms = params.get("ttl_ms").and_then(|v| v.as_u64()).unwrap_or(60_000);
        let rec = self.kv_registry.pin(scope, &prefix_tokens, now_ms, ttl_ms);
        serde_json::to_value(&rec).map_err(|e| e.to_string())
    }

    fn rpc_model_kv_lookup(&self, sid: &str, params: &serde_json::Value, now_ms: u64) -> Result<serde_json::Value, String> {
        let sess = self.require_active_session(sid)?;
        let scope = build_kv_scope(sess, params)?;
        let raw_tokens = params.get("prefix_tokens").and_then(|v| v.as_array()).ok_or("missing prefix_tokens")?;
        let mut prefix_tokens = Vec::with_capacity(raw_tokens.len());
        for v in raw_tokens {
            let n = v.as_u64().ok_or("prefix_tokens elements must be unsigned integers")?;
            let tok = u32::try_from(n).map_err(|_| "prefix_tokens element exceeds u32")?;
            prefix_tokens.push(tok);
        }
        Ok(serde_json::to_value(self.kv_registry.lookup(&scope, &prefix_tokens, now_ms).cloned()).map_err(|e| e.to_string())?)
    }

    fn rpc_model_shadow_attach(&mut self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let slot_name = params.get("slot_name").and_then(|v| v.as_str()).ok_or("missing slot_name")?;
        let candidate_model_id = params.get("candidate_model_id").and_then(|v| v.as_str()).ok_or("missing candidate_model_id")?;
        let min_samples = params.get("min_samples").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
        let max_diff = params.get("max_diff").and_then(|v| v.as_f64()).unwrap_or(1e-6);
        let rec = self.shadows.attach(&self.sessions, sid, slot_name, candidate_model_id, min_samples, max_diff)?;
        serde_json::to_value(&rec).map_err(|e| e.to_string())
    }

    fn rpc_model_shadow_sample(&mut self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let slot_name = params.get("slot_name").and_then(|v| v.as_str()).ok_or("missing slot_name")?;
        let observed_diff = params.get("observed_diff").and_then(|v| v.as_f64()).ok_or("missing observed_diff")?;
        let rec = self.shadows.record_shadow_sample(&self.sessions, sid, slot_name, observed_diff)?;
        serde_json::to_value(&rec).map_err(|e| e.to_string())
    }

    fn rpc_silicon_verify(&mut self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        #[cfg(feature = "metal")]
        let source = params.get("source").and_then(|v| v.as_str()).ok_or("missing source")?;
        #[cfg(not(feature = "metal"))]
        { let _ = params; }
        #[cfg(feature = "metal")]
        {
            let (entry, cache_hit) = self.compile_cache.get_or_insert_with(
                source,
                "metal_verify",
                "v1_v15",
                || {
                    let m = axon_metal::parse_metal_source("axond_verify", source)
                        .map_err(|e| e.to_string())?;
                    let rep = axon_metal::verify::verify_module(&m, None, false);
                    let passed = rep.passed;
                    let val = serde_json::to_value(&rep).map_err(|e| e.to_string())?;
                    Ok((passed, val))
                },
            )?;
            // Persist cache on miss (best-effort)
            if !cache_hit {
                if let Some(ref p) = self.cache_path {
                    let _ = self.compile_cache.save_atomic(p);
                }
            }
            let mut out = entry.payload_json;
            if let Some(obj) = out.as_object_mut() {
                obj.insert("cache_hit".into(), serde_json::Value::Bool(cache_hit));
            }
            Ok(out)
        }
        #[cfg(not(feature = "metal"))]
        {
            Err("MetalFeatureDisabled: rebuild axon-os with --features metal".into())
        }
    }

    fn rpc_silicon_repair(&self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        #[cfg(feature = "metal")]
        let source = params.get("source").and_then(|v| v.as_str()).ok_or("missing source")?;
        #[cfg(not(feature = "metal"))]
        { let _ = params; }
        #[cfg(feature = "metal")]
        {
            let max_steps = params.get("max_steps").and_then(|v| v.as_u64()).unwrap_or(4) as usize;
            let max_steps = max_steps.clamp(1, 16);
            let mut m = axon_metal::parse_metal_source("axond_repair", source).map_err(|e| e.to_string())?;
            let initial_rep = axon_metal::verify::verify_module(&m, None, false);
            let initial_diagnostics = initial_rep.diagnostics.len();
            let mut steps_applied = 0usize;
            let mut final_rep = initial_rep;
            if !final_rep.passed {
                for _ in 0..max_steps {
                    if final_rep.passed { break; }
                    let mut applied = false;
                    for diag in &final_rep.diagnostics {
                        if let Ok(true) = axon_metal::verify::auto_apply_fix_hint(&mut m, diag) {
                            steps_applied += 1;
                            final_rep = axon_metal::verify::verify_module(&m, None, false);
                            applied = true;
                            break;
                        }
                    }
                    if !applied { break; }
                }
            }
            serde_json::to_value(serde_json::json!({
                "initial_diagnostics": initial_diagnostics,
                "steps_applied": steps_applied,
                "passed": final_rep.passed,
                "final_report": final_rep
            })).map_err(|e| e.to_string())
        }
        #[cfg(not(feature = "metal"))]
        {
            Err("MetalFeatureDisabled: rebuild axon-os with --features metal".into())
        }
    }

    fn rpc_pod_run_wasm(
        &self,
        sid: &str,
        params: &serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let wat_utf8 = params
            .get("wat_utf8")
            .and_then(|v| v.as_str())
            .ok_or("missing wat_utf8")?;
        let fuel_limit = params
            .get("fuel_limit")
            .and_then(|v| v.as_u64())
            .unwrap_or(100_000);
        let timeout_ms = params
            .get("timeout_ms")
            .and_then(|v| v.as_u64())
            .unwrap_or(5_000);
        let mut vfs = crate::pod::PodVfs::default();
        if let Some(files) = params.get("files").and_then(|v| v.as_object()) {
            for (k, v) in files {
                let text = v
                    .as_str()
                    .ok_or_else(|| format!("files[{k}] must be a UTF-8 string"))?;
                vfs.write_file(k, text.as_bytes())?;
            }
        }
        let exit = crate::pod::run_wasm_pod(
            &mut vfs,
            &crate::pod::WasmPodSpec {
                module_bytes: wat_utf8.as_bytes().to_vec(),
                fuel_limit,
                timeout_ms,
            },
        )?;
        serde_json::to_value(&exit).map_err(|e| e.to_string())
    }

    /// Open a fresh `AxondState` rooted at `root_dir` with optional seed.
    pub fn new_for_root(
        root_dir: &std::path::Path,
        seed_dir: Option<&std::path::Path>,
    ) -> io::Result<Self> {
        use ring::rand::{SecureRandom, SystemRandom};
        let worlds = WorldManager::open(root_dir, seed_dir)?;
        let mut key_bytes = [0u8; 32];
        let rng = SystemRandom::new();
        rng.fill(&mut key_bytes)
            .map_err(|_| io::Error::other("SystemRandom failed to generate PromotionGate key"))?;
        let promote = PromotionGate::new(&key_bytes);
        let cache_path = Some(root_dir.join("compile_cache.json"));
        let compile_cache = if let Some(ref p) = cache_path {
            if p.exists() {
                crate::gpu_broker::CompileArtifactCache::load_verified(p, 256)
                    .unwrap_or_else(|_| crate::gpu_broker::CompileArtifactCache::new(256))
            } else {
                crate::gpu_broker::CompileArtifactCache::new(256)
            }
        } else {
            crate::gpu_broker::CompileArtifactCache::new(256)
        };
        let router_path = Some(root_dir.join("router_state.json"));
        let router = if let Some(ref p) = router_path {
            if p.exists() {
                crate::route::CalibrationRouter::load_verified(p).unwrap_or_else(|_| {
                    crate::route::CalibrationRouter::new(crate::route::CalibrationPolicy::default())
                })
            } else {
                crate::route::CalibrationRouter::new(crate::route::CalibrationPolicy::default())
            }
        } else {
            crate::route::CalibrationRouter::new(crate::route::CalibrationPolicy::default())
        };
        let pkg_manager = crate::desktop_apps::UnifiedPkgManager::open(root_dir)
            .map_err(io::Error::other)?;
        Ok(Self {
            worlds,
            sessions: SessionTable::new(),
            slices: SlicePolicy::default(),
            promote,
            artifacts: ArtifactStore::new(),
            router,
            kv_registry: crate::model_svc::KvPrefixRegistry::new(),
            shadows: crate::model_svc::ShadowSlotRegistry::new(),
            peer_sessions: HashMap::new(),
            compile_cache,
            microvm_pool: None,
            cache_path,
            router_path,
            agent_rooms: crate::desktop::AgentRoomManager::new(),
            desktop_ctx: crate::desktop::DesktopContext::default(),
            pkg_manager,
            desktop_rsi: crate::desktop_rsi::DesktopRsiState::new(),
            vault: crate::vault::VaultStore::new(),
            focus_mode: crate::human_agency::FocusMode::CoPilot,
            provenance: crate::human_agency::ProvenanceIndex::new(),
            thermal_override: None,
            memory: crate::memory_fabric::SemanticMemoryFabric::new(),
            scheduler: crate::compute_sched::SiliconScheduler::new(),
            sensor_bus: crate::sensor_bus::SensorBus::new(),
            settings: crate::mission_control::SystemSettings::default(),
            room_budgets: crate::mission_control::RoomBudgetLedger::new(),
            keyring: crate::ecosystem::KeyringBridge::default(),
            voice_copilot: crate::ecosystem::VoiceCopilotRuntime::new(),
            intent_bus: crate::ecosystem::OsIntentBus::new(),
            weight_pool: crate::ecosystem::ResidentWeightPool::new(4096),
            signed_registry: crate::ecosystem::SignedRegistryClient::default(),
            shield: crate::shield::ShieldEngine::new(),
            dbus_secrets: crate::keyring_store::FreedesktopSecretsAdapter::new_in(root_dir.join("keyrings")),
            ctap2: crate::keyring_store::Ctap2Fido2Verifier::new(),
        fleet_mesh: crate::fleet_mesh::FleetMeshController::new(),
        })
    }


    fn rpc_monitor_activity(&self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let lat: Vec<u64> = params.get("rpc_latencies_us").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_u64()).collect()).unwrap_or_default();
        let rooms = params.get("active_rooms").and_then(|v| v.as_u64()).map(|v| v as usize).unwrap_or_else(|| self.agent_rooms.total_room_count());
        let worlds = params.get("active_worlds").and_then(|v| v.as_u64()).map(|v| v as usize).unwrap_or_else(|| self.worlds.active_worlds_count());
        Ok(crate::activity_monitor::collect_host_activity(&lat, rooms, worlds).to_json())
    }
    fn rpc_mc_snapshot(&self, sid: &str) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let snap = crate::mission_control::MissionControlSnapshot::new(self.settings.clone(), &self.room_budgets, self.agent_rooms.total_room_count(), self.desktop_rsi.pending_diffs_count(), 0, self.focus_mode);
        serde_json::to_value(&snap).map_err(|e| e.to_string())
    }
    fn rpc_mc_settings_update(&mut self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let next: crate::mission_control::SystemSettings = serde_json::from_value(params.clone()).map_err(|e| e.to_string())?;
        self.settings.apply_update(next)?;
        serde_json::to_value(&self.settings).map_err(|e| e.to_string())
    }
    fn rpc_mc_budget_set(&mut self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let room = params.get("room").and_then(|v| v.as_str()).ok_or("missing room")?.to_string();
        let usd_cap = params.get("usd_cap").and_then(|v| v.as_f64()).ok_or("missing usd_cap")?;
        let token_cap = params.get("token_cap").and_then(|v| v.as_u64()).ok_or("missing token_cap")?;
        let wall_s_cap = params.get("wall_s_cap").and_then(|v| v.as_u64()).unwrap_or(0);
        self.room_budgets.set_budget(&room, usd_cap, token_cap, wall_s_cap)?;
        serde_json::to_value(self.room_budgets.get(&room)).map_err(|e| e.to_string())
    }
    fn rpc_mc_budget_record(&mut self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let room = params.get("room").and_then(|v| v.as_str()).ok_or("missing room")?.to_string();
        let usd = params.get("usd").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let tokens = params.get("tokens").and_then(|v| v.as_u64()).unwrap_or(0);
        let wall_s = params.get("wall_s").and_then(|v| v.as_u64()).unwrap_or(0);
        let is_cloud = params.get("is_cloud").and_then(|v| v.as_bool()).unwrap_or(false);
        let b = self.room_budgets.record_usage(&room, usd, tokens, wall_s, is_cloud)?;
        serde_json::to_value(b).map_err(|e| e.to_string())
    }
    fn rpc_mc_files_list(&self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let dir = params.get("dir").and_then(|v| v.as_str()).ok_or("missing dir")?;
        let max_entries = params.get("max_entries").and_then(|v| v.as_u64()).unwrap_or(100) as usize;
        let entries = crate::mission_control::files_list_with_provenance(std::path::Path::new(dir), &self.provenance, max_entries)?;
        serde_json::to_value(&entries).map_err(|e| e.to_string())
    }

    fn rpc_ship_luks_seal_status(&self, sid: &str) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let hw = crate::tpm_boot::probe_host_tpm();
        let pcr7_ready = hw.pcrs.contains_key(&7);
        let pcr8_ready = hw.pcrs.contains_key(&8);
        Ok(serde_json::json!({
            "schema": crate::ship_ready::LUKS_TPM_SEAL_SCHEMA,
            "hardware_tpm_present": hw.hardware_tpm_present,
            "tpm_version": hw.tpm_version,
            "tpmrm_device": hw.tpmrm_device,
            "pcr7_ready": pcr7_ready,
            "pcr8_ready": pcr8_ready,
            "policy_pcrs": [7, 8],
            "seal_ready": hw.hardware_tpm_present && pcr7_ready && pcr8_ready,
        }))
    }

    fn rpc_ship_backup_world(&self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let src_dir = params.get("src_dir").and_then(|v| v.as_str()).ok_or("ship.backup_world: missing `src_dir`")?;
        let bundle_path = params.get("bundle_path").and_then(|v| v.as_str()).ok_or("ship.backup_world: missing `bundle_path`")?;
        let key = params
            .get("passphrase")
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .or_else(|| std::env::var("AXON_BACKUP_KEY").ok())
            .unwrap_or_else(|| "axon-os-local-backup-key".into());
        let receipt = crate::ship_ready::backup_world_encrypted(
            std::path::Path::new(src_dir),
            std::path::Path::new(bundle_path),
            key.as_bytes(),
        )?;
        serde_json::to_value(&receipt).map_err(|e| e.to_string())
    }

    fn rpc_ship_restore_world(&self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let bundle_path = params.get("bundle_path").and_then(|v| v.as_str()).ok_or("ship.restore_world: missing `bundle_path`")?;
        let dst_dir = params.get("dst_dir").and_then(|v| v.as_str()).ok_or("ship.restore_world: missing `dst_dir`")?;
        let key = params
            .get("passphrase")
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .or_else(|| std::env::var("AXON_BACKUP_KEY").ok())
            .unwrap_or_else(|| "axon-os-local-backup-key".into());
        let receipt = crate::ship_ready::restore_world_encrypted(
            std::path::Path::new(bundle_path),
            std::path::Path::new(dst_dir),
            key.as_bytes(),
        )?;
        serde_json::to_value(&receipt).map_err(|e| e.to_string())
    }

    fn rpc_ship_recovery_screen(&self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let reason = params.get("crash_reason").and_then(|v| v.as_str()).unwrap_or("none (healthy)");
        let diff_summary = params.get("diff_summary").and_then(|v| v.as_str()).unwrap_or("no pending crash diff");
        let ab_state = crate::ab_boot::AbBootState {
            active_slot: crate::ab_boot::BootSlot::A,
            pending_slot: None,
            slot_a: crate::ab_boot::SlotMetadata {
                slot: crate::ab_boot::BootSlot::A,
                generation: 1,
                rootfs_sha256: String::new(),
                kernel_sha256: String::new(),
                healthy: true,
                tries_remaining: 0,
            },
            slot_b: crate::ab_boot::SlotMetadata {
                slot: crate::ab_boot::BootSlot::B,
                generation: 0,
                rootfs_sha256: String::new(),
                kernel_sha256: String::new(),
                healthy: false,
                tries_remaining: 0,
            },
            rollback_count: 0,
        };
        let screen = crate::ship_ready::build_recovery_screen(&ab_state, reason, diff_summary);
        serde_json::to_value(&screen).map_err(|e| e.to_string())
    }

    fn rpc_keyring_status(&self, sid: &str) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        serde_json::to_value(&self.keyring.status()).map_err(|e| e.to_string())
    }

    fn rpc_keyring_unlock(&mut self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let passphrase = params.get("passphrase").and_then(|v| v.as_str()).ok_or("keyring.unlock: missing `passphrase`")?;
        self.keyring.unlock(passphrase)?;
        serde_json::to_value(&self.keyring.status()).map_err(|e| e.to_string())
    }

    fn rpc_keyring_lock(&mut self, sid: &str) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        self.keyring.lock();
        serde_json::to_value(&self.keyring.status()).map_err(|e| e.to_string())
    }

    fn rpc_keyring_dbus_call(&mut self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let method = params.get("method").and_then(|v| v.as_str()).ok_or("keyring.dbus_call: missing `method`")?;
        let inner = params.get("params").cloned().unwrap_or(serde_json::json!({}));
        self.dbus_secrets.call(method, inner)
    }
    fn rpc_keyring_ctap2_verify(&mut self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let pubk = crate::microvm_task::hex_decode(params.get("public_key").and_then(|v| v.as_str()).ok_or("missing public_key")?)?;
        let sig = crate::microvm_task::hex_decode(params.get("signature").and_then(|v| v.as_str()).ok_or("missing signature")?)?;
        let raw_count = params.get("sign_count").and_then(|v| v.as_u64()).ok_or("keyring.ctap2_verify: missing `sign_count`")?;
        let sign_count = u32::try_from(raw_count).map_err(|_| "keyring.ctap2_verify: `sign_count` exceeds u32::MAX".to_string())?;
        let ok = self.ctap2.verify(&pubk, params.get("rp_id").and_then(|v| v.as_str()).unwrap_or(""), params.get("client_data_json").and_then(|v| v.as_str()).unwrap_or(""), sign_count, &sig)?;
        Ok(serde_json::json!({"verified": ok, "schema": crate::keyring_store::SCHEMA}))
    }
    fn rpc_voice_status(&self, sid: &str) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        serde_json::to_value(&self.voice_copilot.status()).map_err(|e| e.to_string())
    }

    fn rpc_voice_dispatch(&mut self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        if let Some(led) = params.get("hw_led").and_then(|v| v.as_bool()) {
            self.voice_copilot.set_hw_led(led);
        }
        if let Some(pz) = params.get("privacy_zone").and_then(|v| v.as_bool()) {
            self.voice_copilot.set_privacy_zone(pz);
        }
        let mode = params.get("mode").and_then(|v| v.as_str()).unwrap_or("asr");
        let payload = params.get("payload").and_then(|v| v.as_str()).ok_or("voice.dispatch: missing `payload`")?;
        let receipt = self.voice_copilot.dispatch(mode, payload)?;
        serde_json::to_value(&receipt).map_err(|e| e.to_string())
    }

    fn rpc_intent_register(&mut self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let name = params.get("name").and_then(|v| v.as_str()).ok_or("intent.register: missing `name`")?;
        let event_trigger = params.get("event_trigger").and_then(|v| v.as_str());
        let capability = params.get("capability").and_then(|v| v.as_str()).ok_or("intent.register: missing `capability`")?;
        let write_or_exec = params.get("write_or_exec").and_then(|v| v.as_bool()).unwrap_or(false);
        let taint = params.get("taint").and_then(|v| v.as_str()).unwrap_or("clean");
        let def = self.intent_bus.register(name, event_trigger, capability, write_or_exec, taint)?;
        serde_json::to_value(&def).map_err(|e| e.to_string())
    }

    fn rpc_intent_invoke(&self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let name = params.get("name").and_then(|v| v.as_str()).ok_or("intent.invoke: missing `name`")?;
        let caller_taint = params.get("caller_taint").and_then(|v| v.as_str());
        let approval_token = params.get("approval_token").and_then(|v| v.as_str());
        let receipt = self.intent_bus.invoke(name, caller_taint, approval_token)?;
        serde_json::to_value(&receipt).map_err(|e| e.to_string())
    }

    fn rpc_pool_seal_weight(&mut self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let weight_name = params.get("weight_name").and_then(|v| v.as_str()).ok_or("pool.seal_weight: missing `weight_name`")?;
        let payload = params.get("payload").and_then(|v| v.as_str()).ok_or("pool.seal_weight: missing `payload`")?;
        let slab = self.weight_pool.seal_weight(weight_name, payload.as_bytes())?;
        serde_json::to_value(&slab).map_err(|e| e.to_string())
    }

    fn rpc_pool_reserve_kv(&mut self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let scope_key = params.get("scope_key").and_then(|v| v.as_str()).ok_or("pool.reserve_kv: missing `scope_key`")?;
        let device = params.get("device").and_then(|v| v.as_str()).unwrap_or("gpu0");
        let pages = params.get("pages").and_then(|v| v.as_u64()).unwrap_or(16);
        let weight_name = params.get("weight_name").and_then(|v| v.as_str()).ok_or("pool.reserve_kv: missing `weight_name`")?;
        let res = self.weight_pool.reserve_kv(scope_key, device, pages, weight_name)?;
        serde_json::to_value(&res).map_err(|e| e.to_string())
    }

    fn rpc_registry_status(&self, sid: &str) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        serde_json::to_value(&self.signed_registry.status()).map_err(|e| e.to_string())
    }

    fn rpc_appliance_plan(&self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let raw_platform = params.get("platform").and_then(|v| v.as_str()).unwrap_or("linux");
        let bind_address = params.get("bind_address").and_then(|v| v.as_str()).unwrap_or("127.0.0.1");
        let platform = crate::appliance::TargetPlatform::parse(raw_platform)?;
        let kvm_available = std::path::Path::new("/dev/kvm").exists();
        let plan = crate::appliance::build_appliance_plan(platform, bind_address, kvm_available)?;
        serde_json::to_value(&plan).map_err(|e| e.to_string())
    }

    fn rpc_shield_status(&self, sid: &str) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        serde_json::to_value(&self.shield.status()).map_err(|e| e.to_string())
    }

    fn rpc_shield_scan_event(&mut self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let kind = params.get("kind").and_then(|v| v.as_str()).unwrap_or("dns");
        let ts = now_epoch_ms();
        match kind {
            "dns" => {
                let domain = params.get("domain").and_then(|v| v.as_str()).ok_or("shield.scan_event: missing `domain`")?;
                let verdict = self.shield.dns.evaluate_domain(domain);
                if verdict.blocked {
                    self.shield.record_alert(
                        ts,
                        crate::shield::ShieldAlert {
                            plugin: "ai_dns_sinkhole".into(),
                            rule_id: format!("DNS-{}", verdict.reason.to_uppercase()),
                            severity: verdict.severity,
                            mitre_tactic: Some("TA0011:CommandAndControl".into()),
                            summary: format!("Blocked domain `{}` ({})", verdict.domain, verdict.reason),
                            peer_id: params.get("peer_id").and_then(|v| v.as_str()).map(str::to_string),
                            recommended_action: "sinkhole_nxdomain".into(),
                        },
                    );
                }
                serde_json::to_value(&verdict).map_err(|e| e.to_string())
            }
            "egress" => {
                let payload = params.get("payload").and_then(|v| v.as_str()).unwrap_or("");
                let peer_id = params.get("peer_id").and_then(|v| v.as_str());
                if let Some(alert) = self.shield.exfil.inspect_egress(payload, peer_id) {
                    let rec = self.shield.record_alert(ts, alert);
                    serde_json::to_value(&rec).map_err(|e| e.to_string())
                } else {
                    Ok(serde_json::json!({ "clean": true }))
                }
            }
            other => Err(format!("shield.scan_event: unsupported kind `{other}`")),
        }
    }

    fn rpc_shield_quarantine_peer(&mut self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let peer_id = params.get("peer_id").and_then(|v| v.as_str()).ok_or("shield.quarantine_peer: missing `peer_id`")?;
        let reason = params.get("reason").and_then(|v| v.as_str()).unwrap_or("operator_rtr_quarantine");
        self.shield.firewall.quarantine_peer(peer_id, reason);
        let plan = crate::shield::build_rtr_containment_plan(peer_id, &[], reason);
        serde_json::to_value(&plan).map_err(|e| e.to_string())
    }

    fn rpc_shield_mobile_audit(&self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let model = params.get("device_model").and_then(|v| v.as_str()).unwrap_or("Android-Fold7");
        let mte_mode = match params.get("mte_mode").and_then(|v| v.as_str()).unwrap_or("sync") {
            "async" => crate::shield::ArmMteMode::Async,
            "disabled" => crate::shield::ArmMteMode::Disabled,
            "unsupported" => crate::shield::ArmMteMode::Unsupported,
            _ => crate::shield::ArmMteMode::Sync,
        };
        let str_list = |key: &str| -> Vec<String> {
            params
                .get(key)
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
                .unwrap_or_default()
        };
        let posture = crate::shield::AndroidDevicePosture {
            device_model: model.to_string(),
            mte_mode,
            aapm_enabled: params.get("aapm_enabled").and_then(|v| v.as_bool()).unwrap_or(true),
            two_g_disabled: params.get("two_g_disabled").and_then(|v| v.as_bool()).unwrap_or(true),
            usb_data_locked_while_locked: params.get("usb_data_locked").and_then(|v| v.as_bool()).unwrap_or(true),
            selinux_enforcing: params.get("selinux_enforcing").and_then(|v| v.as_bool()).unwrap_or(true),
            rogue_accessibility_services: str_list("rogue_accessibility_services"),
            rogue_device_admins: str_list("rogue_device_admins"),
            hours_since_last_reboot: params.get("hours_since_reboot").and_then(|v| v.as_u64()).unwrap_or(8) as u32,
        };
        let report = crate::shield::audit_android_hardening(&posture);
        serde_json::to_value(&report).map_err(|e| e.to_string())
    }

    fn rpc_shield_live_scan(&mut self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let proc_root = params.get("proc_root").and_then(|v| v.as_str()).unwrap_or("/proc");
        let max_pids = params.get("max_pids").and_then(|v| v.as_u64()).unwrap_or(128) as usize;
        let report = crate::shield_live::scan_proc_telemetry(
            std::path::Path::new(proc_root),
            &mut self.shield,
            max_pids,
        );
        serde_json::to_value(&report).map_err(|e| e.to_string())
    }
    fn rpc_microvm_pool_warm(&mut self, sid: &str, params: &serde_json::Value) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        let standby = params
            .get("standby_slots")
            .and_then(|v| v.as_u64())
            .unwrap_or(2) as usize;
        // Drop any previous pool first and give each generation a unique directory so
        // Drop::remove_dir_all can never delete a newly warmed pool's directory.
        self.microvm_pool = None;
        static POOL_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let gen = POOL_GEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let pool_dir = std::env::temp_dir().join(format!(
            "axon_os_microvm_pool_{}_{}_{}",
            std::process::id(),
            gen,
            standby
        ));
        let pool = crate::microvm_pool::MicroVmPool::warm(&pool_dir, standby, None)?;
        let st = pool.status();
        self.microvm_pool = Some(pool);
        serde_json::to_value(&st).map_err(|e| e.to_string())
    }

    fn rpc_microvm_pool_status(&self, sid: &str) -> Result<serde_json::Value, String> {
        let _sess = self.require_active_session(sid)?;
        if let Some(ref pool) = self.microvm_pool {
            serde_json::to_value(pool.status()).map_err(|e| e.to_string())
        } else {
            serde_json::to_value(crate::microvm_pool::WarmPoolStatus {
                warmed: false,
                standby_ready: 0,
                standby_target: 0,
                total_runs: 0,
                pool_hits: 0,
                snapshot_bytes: 0,
                last_total_ms: None,
                snapshot_cache_hit: false,
                warm_ms: 0.0,
            })
            .map_err(|e| e.to_string())
        }
    }

    /// Return the active session for `uid`, or mint a new root session via SO_PEERCRED continuity.
    pub fn session_for_peer_uid(&mut self, uid: u32) -> String {
        if let Some(sid) = self.peer_sessions.get(&uid) {
            // Verify session still exists and is active
            if self.sessions.get(sid).map(|r| !r.revoked).unwrap_or(false) {
                return sid.clone();
            }
        }
        let lineage = format!("uid_{uid}");
        let tenant = format!("uid_{uid}");
        let rights: std::collections::BTreeSet<Right> = [
            Right::WorldFork,
            Right::SiliconGpu0,
            Right::ShadowObserve,
            Right::PromoteEvaluate,
            Right::PromoteActivate,
            Right::HarvestDataset,
            Right::Delegate,
        ]
        .into_iter()
        .collect();
        let sess = self.sessions.mint_root(&lineage, &tenant, rights, 100_000);
        let sid = sess.session_id.clone();
        self.peer_sessions.insert(uid, sid.clone());
        sid
    }
}

// ============================================================================
// Streaming server & client helpers
// ============================================================================

pub fn serve_authenticated_stream(
    state: &mut AxondState,
    bound_session_id: &str,
    stream: &mut std::os::unix::net::UnixStream,
    now_ms: u64,
) -> io::Result<usize> {
    let mut frames_served = 0usize;
    while let Some(frame) = read_frame(stream)? {
        let req: RpcRequest = serde_json::from_slice(&frame)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        if req.schema != AXOND_RPC_SCHEMA {
            let resp = RpcResponse {
                schema: AXOND_RPC_SCHEMA.to_string(),
                id: req.id,
                ok: false,
                result: None,
                error: Some(format!(
                    "SchemaMismatch: expected {AXOND_RPC_SCHEMA}, got `{}`",
                    req.schema
                )),
            };
            let out = serde_json::to_vec(&resp)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            write_frame(stream, &out)?;
            continue;
        }
        let resp = state.dispatch(bound_session_id, &req, now_ms);
        let out = serde_json::to_vec(&resp)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        write_frame(stream, &out)?;
        frames_served += 1;
    }
    Ok(frames_served)
}

pub fn rpc_call(
    stream: &mut std::os::unix::net::UnixStream,
    req: &RpcRequest,
) -> io::Result<RpcResponse> {
    let payload = serde_json::to_vec(req)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    write_frame(stream, &payload)?;
    let frame = read_frame(stream)?
        .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "daemon closed connection"))?;
    let resp: RpcResponse = serde_json::from_slice(&frame)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    Ok(resp)
}

/// Locate the `axon` CLI binary supporting `--native` and `--diag-json`.
pub fn locate_axon_bin() -> Option<std::path::PathBuf> {
    if let Some(env_p) = std::env::var_os("AXON_BIN") {
        let p = std::path::PathBuf::from(env_p);
        if p.is_file() {
            return Some(p);
        }
    }
    let mut candidates: Vec<std::path::PathBuf> = Vec::new();
    // Prefer an in-repo fresh `--diag-json` axon CLI over any stale /usr/local/bin copy:
    // cwd target/ first, then the CARGO_MANIFEST_DIR workspace target, then the invoking
    // exe's sibling/parent `axon`. `system_cand` (/usr/local/bin/axon) and a PATH sweep are
    // pushed LAST so a repo-local build always wins when invoked from within the repo.
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("target/release/axon"));
        candidates.push(cwd.join("target/debug/axon"));
    }
    let manifest_root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    candidates.push(manifest_root.join("../../target/release/axon"));
    candidates.push(manifest_root.join("../../target/debug/axon"));
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            if let Some(grand) = dir.parent().and_then(|p| p.parent()) {
                candidates.push(grand.join("release/axon"));
            }
            candidates.push(dir.join("axon"));
            if let Some(parent) = dir.parent() {
                candidates.push(parent.join("axon"));
            }
        }
    }
    let system_cand = std::path::PathBuf::from("/usr/local/bin/axon");
    candidates.push(system_cand.clone());
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let p = dir.join("axon");
            if p != system_cand {
                candidates.push(p);
            }
        }
    }
    // Fail closed on a missing binary instead of silently preferring a stale /usr/local/bin copy.
    candidates.into_iter().find(|p| p.is_file())
}

/// Locate the `axon-metal` CLI binary supporting `abba-opt` and `gpu-lower`.
pub fn locate_axon_metal_bin() -> Option<std::path::PathBuf> {
    if let Some(env_p) = std::env::var_os("AXON_METAL_BIN") {
        let p = std::path::PathBuf::from(env_p);
        if p.is_file() {
            return Some(p);
        }
    }
    let mut candidates: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            if let Some(grand) = dir.parent().and_then(|p| p.parent()) {
                candidates.push(grand.join("release/axon-metal"));
            }
            candidates.push(dir.join("axon-metal"));
            if let Some(parent) = dir.parent() {
                candidates.push(parent.join("axon-metal"));
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("target/release/axon-metal"));
        candidates.push(cwd.join("target/debug/axon-metal"));
    }
    candidates.push(
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/release/axon-metal"),
    );
    candidates.push(std::path::PathBuf::from("/usr/local/bin/axon-metal"));
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            candidates.push(dir.join("axon-metal"));
        }
    }
    candidates.into_iter().find(|p| p.is_file())
}

fn load_axon_source_param(params: &serde_json::Value) -> Result<String, String> {
    if let Some(src) = params.get("source").and_then(|v| v.as_str()) {
        return Ok(src.to_string());
    }
    if let Some(path) = params.get("path").and_then(|v| v.as_str()) {
        return std::fs::read_to_string(path).map_err(|e| format!("read `{path}`: {e}"));
    }
    Err("missing `source` or `path` parameter".into())
}

// ============================================================================
// Concurrent Lock-Free RPC Dispatch & Multi-Client Server Loop (Wave A)
// ============================================================================

/// Dispatch a single RPC against a shared `Arc<Mutex<AxondState>>`, releasing the
/// global state lock while executing heavy `task.run` and `world.ephemeral_run`
/// workloads (Landlock+seccomp, WASI `pod_wasm`, or warm Firecracker `MicroVmPool`)
/// so multiple `AF_UNIX` clients execute truly in parallel.
pub fn dispatch_shared(
    state: &std::sync::Arc<std::sync::Mutex<AxondState>>,
    bound_session_id: &str,
    req: &RpcRequest,
    now_ms: u64,
) -> RpcResponse {
    if req.method == "rsi.run_candidate" {
        let res = serde_json::from_value::<crate::rsi_loop::RsiCandidateRequest>(req.params.clone())
            .map_err(|e| format!("invalid rsi.run_candidate params: {e}"))
            .and_then(|r| crate::rsi_loop::run_rsi_candidate_shared(state, bound_session_id, &r))
            .and_then(|rec| serde_json::to_value(&rec).map_err(|e| e.to_string()));
        return match res {
            Ok(value) => RpcResponse {
                schema: AXOND_RPC_SCHEMA.to_string(),
                id: req.id,
                ok: true,
                result: Some(value),
                error: None,
            },
            Err(err) => RpcResponse {
                schema: AXOND_RPC_SCHEMA.to_string(),
                id: req.id,
                ok: false,
                result: None,
                error: Some(err),
            },
        };
    }

    if req.method != "task.run" && req.method != "world.ephemeral_run" {
        let mut guard = match state.lock() {
            Ok(g) => g,
            Err(_) => {
                return RpcResponse {
                    schema: AXOND_RPC_SCHEMA.to_string(),
                    id: req.id,
                    ok: false,
                    result: None,
                    error: Some("AxondState mutex poisoned".into()),
                };
            }
        };
        return guard.dispatch(bound_session_id, req, now_ms);
    }

    let is_ephemeral = req.method == "world.ephemeral_run";
    let res: Result<serde_json::Value, String> = (|| {
        let Some(param_map) = req.params.as_object() else {
            return Err(format!("{} requires JSON object params", req.method));
        };
        let timeout_ms = param_map
            .get("timeout_ms")
            .and_then(|v| v.as_u64())
            .unwrap_or(5000);
        let max_output_bytes = param_map
            .get("max_output_bytes")
            .and_then(|v| v.as_u64())
            .unwrap_or(65536) as usize;
        let isolation_raw = match param_map.get("isolation") {
            None | Some(serde_json::Value::Null) => None,
            Some(v) => Some(v.as_str().ok_or("isolation must be a string")?.to_string()),
        };
        let tier = match isolation_raw.as_deref() {
            Some(s) => Some(crate::pod::TaskIsolationTier::from_str_cli(s)?),
            None => None,
        };

        static SHARED_TASK_SEQ: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(1);

        // Phase 1 (brief lock): authorize, fork if ephemeral, validate world ownership,
        // register handle, and snapshot paths + MicroVmPool handle.
        let (world_id, work_dir, target_dir, task_id, pool_opt) = {
            let mut guard = state
                .lock()
                .map_err(|_| "AxondState mutex poisoned".to_string())?;
            guard.sessions.authorize(bound_session_id, Right::WorldFork)?;
            let world = if is_ephemeral {
                let base_gen = param_map
                    .get("base_gen")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                guard.worlds.fork(base_gen, "ephemeral", bound_session_id)?
            } else {
                let wid = param_map
                    .get("world_id")
                    .and_then(|v| v.as_str())
                    .ok_or("missing world_id")?;
                let w = guard
                    .worlds
                    .get_world(wid)
                    .cloned()
                    .ok_or_else(|| format!("unknown world `{wid}`"))?;
                if w.session_id != bound_session_id {
                    return Err("cross-session world access denied".into());
                }
                w
            };
            let seq = SHARED_TASK_SEQ.fetch_add(1, Ordering::Relaxed);
            let tid = format!("conc_{}_{}", std::process::id(), seq);
            guard.worlds.register_world_handle(&world.world_id, &tid)?;
            (
                world.world_id,
                world.work_dir,
                world.target_dir,
                tid,
                guard.microvm_pool.clone(),
            )
        };

        // Phase 2 (UNLOCKED): execute heavy workload fully in parallel across clients!
        let exec_res: Result<serde_json::Value, String> = match tier {
            Some(crate::pod::TaskIsolationTier::PodWasm) => {
                let module_bytes = if let Some(wat) =
                    param_map.get("wat_utf8").and_then(|v| v.as_str())
                {
                    wat.as_bytes().to_vec()
                } else {
                    let program = param_map
                        .get("program")
                        .and_then(|v| v.as_str())
                        .ok_or("pod_wasm requires wat_utf8 or relative program path")?;
                    let rel = crate::pod::PodVfs::normalize_path(program)?;
                    let p = work_dir.join(&rel);
                    let meta = std::fs::symlink_metadata(&p)
                        .map_err(|e| format!("pod_wasm module `{rel}`: {e}"))?;
                    if meta.file_type().is_symlink() {
                        return Err("pod_wasm refuses symlinked module paths".into());
                    }
                    let canon_root = std::fs::canonicalize(&work_dir)
                        .map_err(|e| format!("canonicalize world dir: {e}"))?;
                    let canon_p = std::fs::canonicalize(&p)
                        .map_err(|e| format!("canonicalize pod_wasm module `{rel}`: {e}"))?;
                    if !canon_p.starts_with(&canon_root) {
                        return Err("pod_wasm refuses symlink traversal outside world dir".into());
                    }
                    std::fs::read(&canon_p)
                        .map_err(|e| format!("read pod_wasm module `{rel}`: {e}"))?
                };
                let fuel_limit = param_map
                    .get("fuel_limit")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(100_000);
                let mut vfs = crate::pod::PodVfs::default();
                crate::pod::run_wasm_pod(
                    &mut vfs,
                    &crate::pod::WasmPodSpec {
                        module_bytes,
                        fuel_limit,
                        timeout_ms,
                    },
                )
                .map(|exit| {
                    serde_json::json!({
                        "task_id": format!("pod_wasm_{}", world_id),
                        "exit_code": exit.exit_code,
                        "timed_out": false,
                        "killed": false,
                        "stdout": exit.stdout,
                        "stderr": exit.stderr,
                        "isolation": "pod_wasm",
                        "fuel_limit": exit.fuel_limit,
                        "elapsed_us": exit.elapsed_us,
                        "vfs_merkle_sha256": exit.vfs_merkle_sha256,
                    })
                })
            }
            Some(crate::pod::TaskIsolationTier::MicroVm) => {
                let program = param_map
                    .get("program")
                    .and_then(|v| v.as_str())
                    .ok_or("missing program")?;
                let args: Vec<String> = param_map
                    .get("args")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| v.as_str().map(String::from))
                            .collect()
                    })
                    .unwrap_or_default();
                let spec = crate::task::TaskSpec {
                    world_id: world_id.clone(),
                    program: program.to_string(),
                    args,
                    timeout_ms: timeout_ms.max(10_000),
                    max_output_bytes,
                };
                if let Some(pool) = pool_opt {
                    if pool.can_run_warm(program) {
                        pool.run_task_in_dir(&work_dir, &spec, task_id)
                            .and_then(|(exit, metrics)| {
                                let mut val =
                                    serde_json::to_value(&exit).map_err(|e| e.to_string())?;
                                if let Some(obj) = val.as_object_mut() {
                                    obj.insert(
                                        "isolation".into(),
                                        serde_json::Value::String("microvm".into()),
                                    );
                                    obj.insert(
                                        "pool_hit".into(),
                                        serde_json::Value::Bool(metrics.pool_hit),
                                    );
                                    obj.insert(
                                        "restore_ms".into(),
                                        serde_json::json!(metrics.restore_ms),
                                    );
                                    obj.insert("rpc_ms".into(), serde_json::json!(metrics.rpc_ms));
                                    obj.insert(
                                        "total_ms".into(),
                                        serde_json::json!(metrics.total_ms),
                                    );
                                    obj.insert(
                                        "zero_state_carryover".into(),
                                        serde_json::Value::Bool(metrics.zero_state_carryover),
                                    );
                                }
                                Ok(val)
                            })
                    } else {
                        let mut guard = state
                            .lock()
                            .map_err(|_| "AxondState mutex poisoned".to_string())?;
                        crate::microvm_task::run_microvm_task(&mut guard.worlds, &spec, None)
                            .and_then(|exit| {
                                let mut val =
                                    serde_json::to_value(&exit).map_err(|e| e.to_string())?;
                                if let Some(obj) = val.as_object_mut() {
                                    obj.insert(
                                        "isolation".into(),
                                        serde_json::Value::String("microvm".into()),
                                    );
                                    obj.insert("pool_hit".into(), serde_json::Value::Bool(false));
                                    obj.insert(
                                        "zero_state_carryover".into(),
                                        serde_json::Value::Bool(true),
                                    );
                                }
                                Ok(val)
                            })
                    }
                } else {
                    let mut guard = state
                        .lock()
                        .map_err(|_| "AxondState mutex poisoned".to_string())?;
                    crate::microvm_task::run_microvm_task(&mut guard.worlds, &spec, None).and_then(
                        |exit| {
                            let mut val =
                                serde_json::to_value(&exit).map_err(|e| e.to_string())?;
                            if let Some(obj) = val.as_object_mut() {
                                obj.insert(
                                    "isolation".into(),
                                    serde_json::Value::String("microvm".into()),
                                );
                                obj.insert("pool_hit".into(), serde_json::Value::Bool(false));
                                obj.insert(
                                    "zero_state_carryover".into(),
                                    serde_json::Value::Bool(true),
                                );
                            }
                            Ok(val)
                        },
                    )
                }
            }
            Some(crate::pod::TaskIsolationTier::Landlock) => {
                let program = param_map
                    .get("program")
                    .and_then(|v| v.as_str())
                    .ok_or("missing program")?;
                let args: Vec<String> = param_map
                    .get("args")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| v.as_str().map(String::from))
                            .collect()
                    })
                    .unwrap_or_default();
                let spec = crate::task::TaskSpec {
                    world_id: world_id.clone(),
                    program: program.to_string(),
                    args,
                    timeout_ms,
                    max_output_bytes,
                };
                let limits = crate::task::TaskLimits {
                    enable_landlock: true,
                    enable_seccomp: true,
                    ..Default::default()
                };
                crate::task::run_sandboxed_task_in_dir(
                    &work_dir,
                    &target_dir,
                    &world_id,
                    task_id,
                    &spec,
                    &limits,
                )
                .and_then(|exit| {
                    let mut val = serde_json::to_value(&exit).map_err(|e| e.to_string())?;
                    if let Some(obj) = val.as_object_mut() {
                        obj.insert(
                            "isolation".into(),
                            serde_json::Value::String("landlock".into()),
                        );
                        obj.insert(
                            "seccomp_applied".into(),
                            serde_json::Value::Bool(cfg!(all(
                                target_os = "linux",
                                target_arch = "x86_64"
                            ))),
                        );
                    }
                    Ok(val)
                })
            }
            None => {
                let program = param_map
                    .get("program")
                    .and_then(|v| v.as_str())
                    .ok_or("missing program")?;
                let args: Vec<String> = param_map
                    .get("args")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| v.as_str().map(String::from))
                            .collect()
                    })
                    .unwrap_or_default();
                let spec = crate::task::TaskSpec {
                    world_id: world_id.clone(),
                    program: program.to_string(),
                    args,
                    timeout_ms,
                    max_output_bytes,
                };
                crate::task::run_sandboxed_task_in_dir(
                    &work_dir,
                    &target_dir,
                    &world_id,
                    task_id,
                    &spec,
                    &crate::task::TaskLimits::default(),
                )
                .and_then(|exit| serde_json::to_value(&exit).map_err(|e| e.to_string()))
            }
        };

        // Phase 3 (brief lock): unconditionally destroy ephemeral world even on task error.
        if is_ephemeral {
            if let Ok(mut guard) = state.lock() {
                let _ = guard.worlds.destroy(&world_id);
            }
        }

        match exec_res {
            Ok(mut val) => {
                if is_ephemeral {
                    if let Some(obj) = val.as_object_mut() {
                        obj.insert(
                            "ephemeral_destroyed".to_string(),
                            serde_json::Value::Bool(true),
                        );
                    }
                }
                Ok(val)
            }
            Err(e) => Err(e),
        }
    })();

    match res {
        Ok(value) => RpcResponse {
            schema: AXOND_RPC_SCHEMA.to_string(),
            id: req.id,
            ok: true,
            result: Some(value),
            error: None,
        },
        Err(err) => RpcResponse {
            schema: AXOND_RPC_SCHEMA.to_string(),
            id: req.id,
            ok: false,
            result: None,
            error: Some(err),
        },
    }
}

pub fn serve_authenticated_stream_shared(
    state: &std::sync::Arc<std::sync::Mutex<AxondState>>,
    bound_session_id: &str,
    stream: &mut std::os::unix::net::UnixStream,
    shutdown: &AtomicBool,
) -> io::Result<usize> {
    let poll_timeout = Some(std::time::Duration::from_millis(150));
    let _ = stream.set_read_timeout(poll_timeout);
    let _ = stream.set_write_timeout(Some(std::time::Duration::from_secs(30)));
    let mut frames_served = 0usize;
    let mut last_activity = std::time::Instant::now();
    loop {
        if shutdown.load(Ordering::Relaxed) {
            break;
        }
        let frame = match read_frame(stream) {
            Ok(Some(f)) => {
                last_activity = std::time::Instant::now();
                f
            }
            Ok(None) => break,
            Err(ref e)
                if e.kind() == io::ErrorKind::WouldBlock
                    || e.kind() == io::ErrorKind::TimedOut =>
            {
                if shutdown.load(Ordering::Relaxed)
                    || last_activity.elapsed() >= std::time::Duration::from_secs(30)
                {
                    break;
                }
                continue;
            }
            Err(e) => return Err(e),
        };
        let req: RpcRequest = serde_json::from_slice(&frame)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        if req.schema != AXOND_RPC_SCHEMA {
            let resp = RpcResponse {
                schema: AXOND_RPC_SCHEMA.to_string(),
                id: req.id,
                ok: false,
                result: None,
                error: Some(format!(
                    "SchemaMismatch: expected {AXOND_RPC_SCHEMA}, got `{}`",
                    req.schema
                )),
            };
            let out = serde_json::to_vec(&resp)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            write_frame(stream, &out)?;
            continue;
        }
        let resp = dispatch_shared(state, bound_session_id, &req, now_epoch_ms());
        let out = serde_json::to_vec(&resp)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        write_frame(stream, &out)?;
        frames_served += 1;
    }
    Ok(frames_served)
}

/// Multi-client concurrent `axond` accept loop (Wave A).
/// Spawns a bounded worker thread per accepted `AF_UNIX` client (up to 64 concurrent),
/// authenticates each peer via `SO_PEERCRED`, and dispatches heavy task/KVM RPCs outside
/// the `AxondState` mutex. Joins all worker threads and shuts down `MicroVmPool` cleanly on exit.
pub fn run_server_loop_concurrent(
    listener: &std::os::unix::net::UnixListener,
    state: std::sync::Arc<std::sync::Mutex<AxondState>>,
    shutdown: &std::sync::Arc<AtomicBool>,
    max_connections: Option<usize>,
) -> io::Result<usize> {
    const MAX_ACTIVE_WORKERS: usize = 64;
    listener.set_nonblocking(true)?;
    let mut handled = 0usize;
    let active_workers = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut joins: Vec<std::thread::JoinHandle<()>> = Vec::new();

    loop {
        if shutdown.load(Ordering::Relaxed) {
            break;
        }
        if let Some(max) = max_connections {
            if handled >= max {
                break;
            }
        }
        joins.retain(|h| !h.is_finished());
        if active_workers.load(Ordering::Relaxed) >= MAX_ACTIVE_WORKERS {
            std::thread::sleep(std::time::Duration::from_millis(1));
            continue;
        }
        match listener.accept() {
            Ok((mut stream, _addr)) => {
                handled += 1;
                if stream.set_nonblocking(false).is_err() {
                    continue;
                }
                let Ok(cred) = get_peer_credentials(&stream) else {
                    continue;
                };
                let sid = match state.lock() {
                    Ok(mut guard) => guard.session_for_peer_uid(cred.uid),
                    Err(_) => continue,
                };
                let st = std::sync::Arc::clone(&state);
                let active = std::sync::Arc::clone(&active_workers);
                let stop = std::sync::Arc::clone(shutdown);
                active.fetch_add(1, Ordering::Relaxed);
                let h = std::thread::spawn(move || {
                    struct ActiveWorkerGuard(std::sync::Arc<std::sync::atomic::AtomicUsize>);
                    impl Drop for ActiveWorkerGuard {
                        fn drop(&mut self) {
                            self.0.fetch_sub(1, Ordering::Relaxed);
                        }
                    }
                    let _guard = ActiveWorkerGuard(active);
                    let _ = serve_authenticated_stream_shared(&st, &sid, &mut stream, &stop);
                });
                joins.push(h);
            }
            Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            Err(e) => {
                for h in joins {
                    let _ = h.join();
                }
                return Err(e);
            }
        }
    }

    for h in joins {
        let _ = h.join();
    }
    if let Ok(guard) = state.lock() {
        if let Some(ref pool) = guard.microvm_pool {
            pool.shutdown();
        }
    }
    Ok(handled)
}

// ============================================================================
// Server loop (Stage 1A — sequential legacy entrypoint)
// ============================================================================

/// Run the axond accept loop. Sets listener nonblocking, polls for shutdown,
/// authenticates each peer via SO_PEERCRED, and dispatches RPC frames.
/// Returns the number of connections handled.
pub fn run_server_loop(
    listener: &std::os::unix::net::UnixListener,
    state: &mut AxondState,
    shutdown: &AtomicBool,
    max_connections: Option<usize>,
) -> io::Result<usize> {
    listener.set_nonblocking(true)?;
    let mut handled = 0usize;
    loop {
        if shutdown.load(Ordering::Relaxed) {
            break;
        }
        if let Some(max) = max_connections {
            if handled >= max {
                break;
            }
        }
        match listener.accept() {
            Ok((mut stream, _addr)) => {
                handled += 1;
                if stream.set_nonblocking(false).is_err() {
                    continue;
                }
                let io_timeout = Some(std::time::Duration::from_secs(30));
                let _ = stream.set_read_timeout(io_timeout);
                let _ = stream.set_write_timeout(io_timeout);
                let Ok(cred) = get_peer_credentials(&stream) else {
                    continue;
                };
                let sid = state.session_for_peer_uid(cred.uid);
                // Ignore per-client disconnect or malformed-frame errors so one bad client cannot crash axond.
                let _ = serve_authenticated_stream(state, &sid, &mut stream, now_epoch_ms());
            }
            Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            Err(e) => return Err(e),
        }
    }
    Ok(handled)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::promote::SlotPolicyFloor;

    fn memfd_create_with_seals(seal: bool) -> std::os::fd::RawFd {
        let name = b"axond_test\0";
        let flags = if seal { libc::MFD_ALLOW_SEALING } else { 0 };
        let fd = unsafe { libc::memfd_create(name.as_ptr() as *const libc::c_char, flags) };
        assert!(fd >= 0, "memfd_create failed: {}", io::Error::last_os_error());
        if seal {
            let required = libc::F_SEAL_WRITE
                | libc::F_SEAL_SHRINK
                | libc::F_SEAL_GROW
                | libc::F_SEAL_SEAL;
            let rc = unsafe { libc::fcntl(fd, libc::F_ADD_SEALS, required) };
            assert_eq!(rc, 0, "F_ADD_SEALS failed: {}", io::Error::last_os_error());
        }
        fd
    }

    #[test]
    fn test_wave_os3_memfd_seal_verifier() {
        let fd_unsealed = memfd_create_with_seals(false);
        let err = verify_memfd_immutable_seals(fd_unsealed).unwrap_err();
        assert!(err.starts_with("UnsealedMemfd"), "got: {err}");
        unsafe { libc::close(fd_unsealed) };

        let fd_sealed = memfd_create_with_seals(true);
        verify_memfd_immutable_seals(fd_sealed).expect("fully sealed memfd must be admitted");
        unsafe { libc::close(fd_sealed) };
    }

    #[allow(dead_code)]
    fn req(id: u64, method: &str, params: serde_json::Value) -> RpcRequest {
        RpcRequest {
            schema: AXOND_RPC_SCHEMA.to_string(),
            id,
            method: method.to_string(),
            params,
        }
    }

    #[allow(dead_code)]
    fn build_state(tmp: &std::path::Path) -> AxondState {
        let root = tmp.join("root");
        let worlds = WorldManager::open(&root, None).expect("open worlds");
        let mut sessions = SessionTable::new();
        let rights: std::collections::BTreeSet<Right> = [
            Right::WorldFork,
            Right::SiliconGpu0,
            Right::PromoteEvaluate,
            Right::PromoteActivate,
            Right::HarvestDataset,
        ]
        .into_iter()
        .collect();
        let _sess = sessions.mint_root("wave_os3_root", "tenant_a", rights, 1000);
        let mut promote = PromotionGate::new(b"axond-wave-os3-layer0-secret!!");
        promote.register_slot(SlotPolicyFloor {
            slot_name: "metal_slot".into(),
            require_v1_v15: true,
            require_wrong_acc_zero: true,
            min_abba_speedup_x: 1.0,
            max_attempts_per_epoch: 8,
            protected_paths: vec![],
        });
        AxondState {
            worlds,
            sessions,
            slices: SlicePolicy::default(),
            promote,
            artifacts: ArtifactStore::new(),
            router: crate::route::CalibrationRouter::new(crate::route::CalibrationPolicy::default()),
            kv_registry: crate::model_svc::KvPrefixRegistry::new(),
            shadows: crate::model_svc::ShadowSlotRegistry::new(),
            peer_sessions: HashMap::new(),
            compile_cache: crate::gpu_broker::CompileArtifactCache::new(256),
            microvm_pool: None,
            cache_path: None,
            router_path: None,
            agent_rooms: crate::desktop::AgentRoomManager::new(),
            desktop_ctx: crate::desktop::DesktopContext::default(),
            pkg_manager: crate::desktop_apps::UnifiedPkgManager::open(&root)
                .expect("open pkg_manager"),
            desktop_rsi: crate::desktop_rsi::DesktopRsiState::new(),
            vault: crate::vault::VaultStore::new(),
            focus_mode: crate::human_agency::FocusMode::CoPilot,
            provenance: crate::human_agency::ProvenanceIndex::new(),
            thermal_override: None,
            memory: crate::memory_fabric::SemanticMemoryFabric::new(),
            scheduler: crate::compute_sched::SiliconScheduler::new(),
            sensor_bus: crate::sensor_bus::SensorBus::new(),
            settings: crate::mission_control::SystemSettings::default(),
            room_budgets: crate::mission_control::RoomBudgetLedger::new(),
            keyring: crate::ecosystem::KeyringBridge::default(),
            voice_copilot: crate::ecosystem::VoiceCopilotRuntime::new(),
            intent_bus: crate::ecosystem::OsIntentBus::new(),
            weight_pool: crate::ecosystem::ResidentWeightPool::new(4096),
            signed_registry: crate::ecosystem::SignedRegistryClient::default(),
            shield: crate::shield::ShieldEngine::new(),
            dbus_secrets: crate::keyring_store::FreedesktopSecretsAdapter::new(),
            ctap2: crate::keyring_store::Ctap2Fido2Verifier::new(),
        fleet_mesh: crate::fleet_mesh::FleetMeshController::new(),
        }
    }

    #[test]
    fn test_wave_f1_axond_vault_focus_and_thermal_rpc() {
        let tmp = std::env::temp_dir().join(format!("axon-f1-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp); std::fs::create_dir_all(&tmp).unwrap();
        let mut state = build_state(&tmp);
        let sid_owned = state.session_for_peer_uid(1000);
        let sid = sid_owned.as_str();
        let r = state.dispatch(sid, &req(1, "vault.register", serde_json::json!({"handle":"secret://api","secret_value":"topsecret","pinned_hosts":["api.example.com"],"header_name":"Authorization"})), 1);
        assert!(r.ok, "{:?}", r);
        let r = state.dispatch(sid, &req(1, "vault.admit", serde_json::json!({"handle":"secret://api","target_host":"api.example.com","session_granted":true,"taint":"clean"})), 1);
        assert!(r.ok, "{:?}", r);
        assert!(!serde_json::to_string(&r).unwrap().contains("topsecret"));
        let r = state.dispatch(sid, &req(1, "vault.admit", serde_json::json!({"handle":"secret://api","target_host":"evil.example.com","session_granted":true,"taint":"clean"})), 1);
        assert!(!r.ok);
        let r = state.dispatch(sid, &req(1, "human.focus_set", serde_json::json!({"focus_mode":"deep_work"})), 1);
        assert!(r.ok, "{:?}", r);
        let r = state.dispatch(sid, &req(1, "human.focus_get", serde_json::json!({})), 1);
        assert!(r.ok && r.result.as_ref().unwrap()["focus_mode"] == "deep_work", "{:?}", r);
        let r = state.dispatch(sid, &req(1, "human.provenance_record", serde_json::json!({"path":"x.ax","agent_id":"a","goal_id":"g","world_id":"w","merkle_sha256":"abc","ts_ms":1})), 1);
        assert!(r.ok, "{:?}", r);
        let r = state.dispatch(sid, &req(1, "human.provenance_query", serde_json::json!({"path":"x.ax"})), 1);
        assert!(r.ok && r.result.as_ref().unwrap()["records"].as_array().unwrap().len() == 1, "{:?}", r);
        let r = state.dispatch(sid, &req(1, "therm.gate_check", serde_json::json!({"on_ac_power":true,"battery_pct":100,"max_temp_c":70.0,"p0_active":false})), 1);
        assert!(r.ok && r.result.as_ref().unwrap()["allowed"] == true, "{:?}", r);
        state.thermal_override = Some(crate::human_agency::ThermalTelemetry { on_ac_power: true, battery_pct: 100, max_temp_c: 90.0, p0_active: false });
        let r = state.dispatch(sid, &req(1, "rsi.optimize_axon", serde_json::json!({"path":"x.ax"})), 1);
        assert!(!r.ok && r.error.as_deref().unwrap_or("").contains("ThermalRsiGateBlocked"), "{:?}", r);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_wave_f3_axond_cu_rpcs_sub_ms() {
        let tmp = std::env::temp_dir().join(format!("axon-f3-cu-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let f = tmp.join("doc.txt");
        std::fs::write(&f, "hello axon\nzero spawn cu rpc\nhello again\n").unwrap();
        let mut state = build_state(&tmp);
        let sid = state.session_for_peer_uid(1000);

        let r_wc = state.dispatch(&sid, &req(1, "cu.wc", serde_json::json!({"path": f.to_string_lossy()})), 1);
        assert!(r_wc.ok, "{:?}", r_wc);
        assert_eq!(r_wc.result.as_ref().unwrap()["result"]["lines"], 3);

        let r_grep = state.dispatch(&sid, &req(2, "cu.grep", serde_json::json!({"path": f.to_string_lossy(), "pattern": "hello"})), 1);
        assert!(r_grep.ok);
        assert_eq!(r_grep.result.as_ref().unwrap()["result"]["matches"], 2);

        let r_stat = state.dispatch(&sid, &req(3, "cu.stat", serde_json::json!({"path": f.to_string_lossy()})), 1);
        assert!(r_stat.ok && r_stat.result.as_ref().unwrap()["result"]["is_file"] == true);

        let r_ls = state.dispatch(&sid, &req(4, "cu.ls", serde_json::json!({"dir": tmp.to_string_lossy()})), 1);
        assert!(r_ls.ok && r_ls.result.as_ref().unwrap()["result"]["count"].as_u64().unwrap() >= 1);

        let r_hash = state.dispatch(&sid, &req(5, "cu.hash", serde_json::json!({"path": f.to_string_lossy()})), 1);
        assert!(r_hash.ok);
        assert_eq!(r_hash.result.as_ref().unwrap()["result"]["sha256"], r_wc.result.as_ref().unwrap()["result"]["sha256"]);

        let r_slice = state.dispatch(&sid, &req(6, "cu.read_slice", serde_json::json!({"path": f.to_string_lossy(), "max_bytes": 10})), 1);
        assert!(r_slice.ok && r_slice.result.as_ref().unwrap()["truncated"] == true);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_wave_f4_axond_mem_and_sched_rpcs() {
        let tmp = std::env::temp_dir().join(format!("axon-f4-rpc-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        std::fs::write(tmp.join("sched.ax"), "fn preempt_p3_on_p0() { ok }").unwrap();
        std::fs::write(tmp.join(".env"), "API_KEY=secret123").unwrap();

        let mut state = build_state(&tmp);
        let sid = state.session_for_peer_uid(1000);

        let r_idx = state.dispatch(&sid, &req(1, "mem.index_dir", serde_json::json!({"dir": tmp.to_string_lossy(), "gen_id": 1})), 1);
        assert!(r_idx.ok && r_idx.result.as_ref().unwrap()["skipped_privacy"] == 1);
        let r_q = state.dispatch(&sid, &req(2, "mem.query", serde_json::json!({"query": "preempt_p3_on_p0", "clean_only": true})), 1);
        assert!(r_q.ok && r_q.result.as_ref().unwrap()["count"] == 1);

        let r_bad = state.dispatch(&sid, &req(3, "sched.submit", serde_json::json!({"priority":"p3","kind":"rsi","target_gpu":1,"label":"bad"})), 1);
        assert!(!r_bad.ok && r_bad.error.as_deref().unwrap_or("").contains("GpuIsolationDenied"));

        let r_p3 = state.dispatch(&sid, &req(4, "sched.submit", serde_json::json!({"priority":"p3","kind":"rsi","target_gpu":0,"label":"bg"})), 1);
        assert!(r_p3.ok);
        let r_p0 = state.dispatch(&sid, &req(5, "sched.submit", serde_json::json!({"priority":"p0","kind":"dev","target_gpu":0,"label":"ui"})), 1);
        assert!(r_p0.ok);
        let r_st = state.dispatch(&sid, &req(6, "sched.status", serde_json::json!({})), 1);
        assert!(r_st.ok && r_st.result.as_ref().unwrap()["preempted_total"] == 1);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_wave_f5_axond_interop_sensor_attest() {
        let tmp = std::env::temp_dir().join(format!("axon-f5-rpc-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let bin = tmp.join("artifact.elf");
        std::fs::write(&bin, b"AXON_ELF64").unwrap();

        let mut state = build_state(&tmp);
        let sid = state.session_for_peer_uid(1000);

        let _ = state.dispatch(&sid, &req(1, "sensor.grant", serde_json::json!({"sensor":"mic","level":"attenuated"})), 1);
        let r_off = state.dispatch(&sid, &req(2, "sensor.admit", serde_json::json!({"sensor":"mic","requested":"attenuated"})), 1);
        assert!(!r_off.ok);
        let _ = state.dispatch(&sid, &req(3, "sensor.set_led", serde_json::json!({"active":true})), 1);
        let r_ok = state.dispatch(&sid, &req(4, "sensor.admit", serde_json::json!({"sensor":"mic","requested":"attenuated"})), 1);
        assert!(r_ok.ok && r_ok.result.as_ref().unwrap()["admitted"] == true);
        let r_raw = state.dispatch(&sid, &req(5, "sensor.admit", serde_json::json!({"sensor":"mic","requested":"raw"})), 1);
        assert!(!r_raw.ok);

        let r_att = state.dispatch(&sid, &req(6, "attest.sign", serde_json::json!({"path": bin.to_string_lossy(), "verified_contracts": 7})), 1);
        assert!(r_att.ok && r_att.result.as_ref().unwrap()["schema"] == "axon.os.provenance/1");

        let exp_dir = tmp.join("exp");
        let r_exp = state.dispatch(&sid, &req(7, "interop.export", serde_json::json!({"out_dir": exp_dir.to_string_lossy()})), 1);
        assert!(r_exp.ok && exp_dir.join("manifest.json").is_file());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_wave_os6_axond_phase2_task_route_model_and_metal_rpc() {
        use std::os::unix::net::UnixStream;

        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("axon_os_wave_os6_{pid}"));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let mut state = build_state(&tmp);
        let rights_a: std::collections::BTreeSet<Right> = [
            Right::WorldFork,
            Right::PromoteEvaluate,
            Right::ShadowObserve,
            Right::HarvestDataset,
        ]
        .into_iter()
        .collect();
        let sess_a = state.sessions.mint_root("rsi_agent_a", "tenant_a", rights_a, 500);
        let sess_eval = state.sessions.mint_root(
            "neon_oracle_b",
            "tenant_b",
            [Right::WorldFork, Right::PromoteEvaluate, Right::ShadowObserve].into_iter().collect(),
            500,
        );
        let sid_a = sess_a.session_id.clone();
        let sid_eval = sess_eval.session_id.clone();

        // 1. Over real AF_UNIX UnixStream::pair(), run world.fork -> task.run -> route -> model -> silicon
        let (mut client_a, mut server_a) = UnixStream::pair().expect("socketpair a");
        let client_handle = std::thread::spawn(move || {
            // 1a. Fork world + run sandboxed task verifying NoNewPrivs: 1
            let r_fork = rpc_call(&mut client_a, &req(1, "world.fork", serde_json::json!({
                "base_gen": 0,
                "label": "os6_task_world"
            }))).unwrap();
            assert!(r_fork.ok, "world.fork failed: {:?}", r_fork.error);
            let world_id = r_fork.result.unwrap()["world_id"].as_str().unwrap().to_string();

            let r_task = rpc_call(&mut client_a, &req(2, "task.run", serde_json::json!({
                "world_id": world_id,
                "program": "/bin/sh",
                "args": ["-c", "grep NoNewPrivs /proc/self/status"],
                "timeout_ms": 5000
            }))).unwrap();
            assert!(r_task.ok, "task.run failed: {:?}", r_task.error);
            let stdout = r_task.result.unwrap()["stdout"].as_str().unwrap().to_string();
            assert!(stdout.contains("NoNewPrivs:\t1"), "expected NoNewPrivs=1, got: {stdout}");

            // 2a. Route decide + self-grading MUST fail closed
            let r_dec = rpc_call(&mut client_a, &req(3, "route.decide", serde_json::json!({
                "model_id": "axon-small-reviewer",
                "model_rev": "rev1",
                "task_class": "rust_os",
                "policy_epoch": 1,
                "daemon_confidence": 0.95
            }))).unwrap();
            assert!(r_dec.ok);
            let decision_id = r_dec.result.unwrap()["decision_id"].as_str().unwrap().to_string();

            let r_self = rpc_call(&mut client_a, &req(4, "route.record_outcome", serde_json::json!({
                "decision_id": decision_id,
                "ground_truth_ok": true
            }))).unwrap();
            assert!(!r_self.ok);
            assert!(r_self.error.as_deref().unwrap_or("").starts_with("SelfGradingDenied"));

            // 3a. KV pin + same-tenant lookup hits
            let r_pin = rpc_call(&mut client_a, &req(5, "model.kv_pin", serde_json::json!({
                "taint": "clean",
                "model_rev": "rev1",
                "prefix_tokens": [10, 20, 30],
                "ttl_ms": 10000
            }))).unwrap();
            assert!(r_pin.ok);
            let r_hit = rpc_call(&mut client_a, &req(6, "model.kv_lookup", serde_json::json!({
                "taint": "clean",
                "model_rev": "rev1",
                "prefix_tokens": [10, 20, 30]
            }))).unwrap();
            assert!(r_hit.ok);
            assert!(r_hit.result.as_ref().unwrap().is_object(), "same-tenant KV lookup must hit");

            // 4. Shadow slot attach -> promote -> rollback on drift
            let r_att = rpc_call(&mut client_a, &req(7, "model.shadow_attach", serde_json::json!({
                "slot_name": "router_head",
                "candidate_model_id": "cand_v2",
                "min_samples": 2,
                "max_diff": 1e-5
            }))).unwrap();
            assert!(r_att.ok);
            let s1 = rpc_call(&mut client_a, &req(8, "model.shadow_sample", serde_json::json!({
                "slot_name": "router_head",
                "observed_diff": 1e-7
            }))).unwrap();
            assert_eq!(s1.result.unwrap()["state"], "shadowing");
            let s2 = rpc_call(&mut client_a, &req(9, "model.shadow_sample", serde_json::json!({
                "slot_name": "router_head",
                "observed_diff": 2e-7
            }))).unwrap();
            assert_eq!(s2.result.unwrap()["state"], "promoted");
            let s3 = rpc_call(&mut client_a, &req(10, "model.shadow_sample", serde_json::json!({
                "slot_name": "router_head",
                "observed_diff": 0.25
            }))).unwrap();
            assert_eq!(s3.result.unwrap()["state"], "rolled_back");

            // 5. silicon.verify & silicon.repair (metal feature vs non-metal fail-closed)
            let good_src = r#"
@metal(target = "x86_64", abi = "sysv64", features = ["cmov"], no_frame = true, refines = collatz_step)
fn collatz_step_metal(x: gp<i64> @reg(rdi)) -> gp<i64> {
    let half: gp<i64> = sar(x, 1);
    let odd: gp<i64> = lea_affine(x, 3, 1);
    let is_even = test_zero(x, 1);
    let res: gp<i64> = select(is_even, half, odd);
    return res;
}
"#;
            let r_ver = rpc_call(&mut client_a, &req(11, "silicon.verify", serde_json::json!({
                "source": good_src
            }))).unwrap();
            #[cfg(feature = "metal")]
            {
                assert!(r_ver.ok, "silicon.verify failed: {:?}", r_ver.error);
                assert_eq!(r_ver.result.unwrap()["passed"], true);

                let bad_raw_src = r#"
@metal(target = "gfx1151", abi = "amdhsa_wave32", wave = 32)
kernel bad_raw(x: ptr<global, f64> @kernarg(0), y: ptr<global, f64> @kernarg(8), n: sgpr<u64> @kernarg(16)) {
    let gid: vgpr<u64> = gid_x();
    mask (gid < n) {
        let off: vgpr<u64> = index<f64>(gid);
        let (xv, t0) = load.global.async<f64>(x, off);
        let st = store.global<f64>(y, off, xv);
        await(st);
    }
}
"#;
                let r_rep = rpc_call(&mut client_a, &req(12, "silicon.repair", serde_json::json!({
                    "source": bad_raw_src,
                    "max_steps": 4
                }))).unwrap();
                assert!(r_rep.ok, "silicon.repair failed: {:?}", r_rep.error);
                let body = r_rep.result.unwrap();
                assert!(body["steps_applied"].as_u64().unwrap() >= 1, "expected >=1 repair step: {body}");
                assert_eq!(body["passed"], true, "expected V4 auto-repair to pass: {body}");
            }
            #[cfg(not(feature = "metal"))]
            {
                assert!(!r_ver.ok);
                assert!(r_ver.error.as_deref().unwrap_or("").starts_with("MetalFeatureDisabled"));
            }

            (world_id, decision_id)
        });

        let served_a = serve_authenticated_stream(&mut state, &sid_a, &mut server_a, 1000).unwrap();
        assert!(served_a >= 11);
        let (world_id, decision_id) = client_handle.join().expect("client_a thread");

        // 6. Disjoint session/tenant (sess_eval): cross-session task.run DENIED,
        //    cross-tenant KV lookup MISSES, disjoint route.record_outcome SUCCEEDS!
        let r_xtask = state.dispatch(&sid_eval, &req(20, "task.run", serde_json::json!({
            "world_id": world_id,
            "program": "/bin/true",
            "args": []
        })), 1500);
        assert!(!r_xtask.ok, "cross-session task.run must fail closed");

        let r_xkv = state.dispatch(&sid_eval, &req(21, "model.kv_lookup", serde_json::json!({
            "taint": "clean",
            "model_rev": "rev1",
            "prefix_tokens": [10, 20, 30]
        })), 1500);
        assert!(r_xkv.ok);
        assert!(r_xkv.result.unwrap().is_null(), "cross-tenant KV lookup MUST miss");

        let r_adj = state.dispatch(&sid_eval, &req(22, "route.record_outcome", serde_json::json!({
            "decision_id": decision_id,
            "ground_truth_ok": true
        })), 1500);
        assert!(r_adj.ok, "disjoint-lineage adjudicator should succeed: {:?}", r_adj.error);

        let r_cal = state.dispatch(&sid_eval, &req(23, "route.calibration", serde_json::json!({
            "model_id": "axon-small-reviewer",
            "model_rev": "rev1",
            "task_class": "rust_os",
            "policy_epoch": 1
        })), 1500);
        assert!(r_cal.ok);
        assert_eq!(r_cal.result.unwrap()["samples"], 1);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_stage1a_live_af_unix_listener_so_peercred_and_shutdown() {
        use std::os::unix::net::UnixStream;
        use std::sync::Arc;

        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("axon_os_stage1a_{pid}"));
        let _ = std::fs::remove_dir_all(&tmp);
        let root = tmp.join("root");
        let sock = tmp.join("axond.sock");

        let listener = bind_secure_socket(&sock).expect("bind_secure_socket");
        let mode = std::fs::metadata(&sock).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "socket permissions must be 0600, got {mode:o}");

        let mut state = AxondState::new_for_root(&root, None).expect("new_for_root");
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_srv = Arc::clone(&shutdown);

        let srv = std::thread::spawn(move || {
            run_server_loop(&listener, &mut state, &shutdown_srv, None).expect("server loop")
        });

        // Client 1: authenticate via SO_PEERCRED, check status, and fork a world
        let world_id = {
            let mut c1 = UnixStream::connect(&sock).expect("connect client 1");
            let st = rpc_call(&mut c1, &req(1, "session.status", serde_json::json!({}))).unwrap();
            assert!(st.ok, "session.status failed: {:?}", st.error);
            let fork = rpc_call(
                &mut c1,
                &req(
                    2,
                    "world.fork",
                    serde_json::json!({ "base_gen": 0, "label": "stage1a_live" }),
                ),
            )
            .unwrap();
            assert!(fork.ok, "world.fork failed: {:?}", fork.error);
            fork.result.unwrap()["world_id"]
                .as_str()
                .unwrap()
                .to_string()
        };

        // Client 2: separate connection from same UID inherits session ownership and runs task + seal
        {
            let mut c2 = UnixStream::connect(&sock).expect("connect client 2");
            let tr = rpc_call(
                &mut c2,
                &req(
                    3,
                    "task.run",
                    serde_json::json!({
                        "world_id": world_id,
                        "program": "/bin/sh",
                        "args": ["-c", "grep NoNewPrivs /proc/self/status"],
                        "timeout_ms": 5000
                    }),
                ),
            )
            .unwrap();
            assert!(tr.ok, "task.run failed: {:?}", tr.error);
            assert!(tr.result.unwrap()["stdout"]
                .as_str()
                .unwrap()
                .contains("NoNewPrivs:\t1"));

            let seal = rpc_call(
                &mut c2,
                &req(
                    4,
                    "world.seal",
                    serde_json::json!({ "world_id": world_id, "tag": "v1" }),
                ),
            )
            .unwrap();
            assert!(seal.ok, "world.seal failed: {:?}", seal.error);
        }

        shutdown.store(true, Ordering::Relaxed);
        let handled = srv.join().expect("server thread join");
        assert_eq!(handled, 2);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_wave_t2_axond_three_tier_task_run_rpc() {
        use std::os::unix::net::UnixStream;

        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("axon_os_wave_t2_{pid}"));
        let _ = std::fs::remove_dir_all(&tmp);
        let seed = tmp.join("seed");
        let root = tmp.join("root");
        std::fs::create_dir_all(&seed).unwrap();
        std::fs::write(seed.join("tag.txt"), "tier2_kvm\n").unwrap();

        let mut state = AxondState::new_for_root(&root, Some(&seed)).expect("new_for_root");
        let sid = state.session_for_peer_uid(1000);
        let (mut client, mut server) = UnixStream::pair().expect("socketpair");

        let has_wasmtime = crate::pod::find_wasmtime().is_some();
        let has_microvm = std::path::Path::new("/dev/kvm").exists()
            && crate::microvm_task::find_firecracker().is_some()
            && crate::microvm_task::resolve_default_kernel().is_some()
            && crate::microvm_task::resolve_axond_binary().is_some();

        let h = std::thread::spawn(move || {
            let r_fork = rpc_call(
                &mut client,
                &req(1, "world.fork", serde_json::json!({ "base_gen": 0, "label": "three_tier" })),
            )
            .unwrap();
            assert!(r_fork.ok);
            let wid = r_fork.result.unwrap()["world_id"].as_str().unwrap().to_string();

            // Tier 1: Linux Landlock
            let r_ll = rpc_call(
                &mut client,
                &req(
                    2,
                    "task.run",
                    serde_json::json!({
                        "world_id": wid,
                        "isolation": "landlock",
                        "program": "/bin/sh",
                        "args": ["-c", "grep NoNewPrivs /proc/self/status"]
                    }),
                ),
            )
            .unwrap();
            assert!(r_ll.ok, "landlock tier failed: {:?}", r_ll.error);
            let b_ll = r_ll.result.unwrap();
            assert_eq!(b_ll["isolation"], "landlock");
            assert_eq!(b_ll["exit_code"], 0);
            assert!(b_ll["stdout"].as_str().unwrap().contains("NoNewPrivs:\t1"));

            // Tier 0: Fuel-capped WASI Pod
            if has_wasmtime {
                let r_pod = rpc_call(
                    &mut client,
                    &req(
                        3,
                        "task.run",
                        serde_json::json!({
                            "world_id": wid,
                            "isolation": "pod_wasm",
                            "wat_utf8": "(module (func (export \"_start\")))",
                            "fuel_limit": 50000
                        }),
                    ),
                )
                .unwrap();
                assert!(r_pod.ok, "pod_wasm tier failed: {:?}", r_pod.error);
                let b_pod = r_pod.result.unwrap();
                assert_eq!(b_pod["isolation"], "pod_wasm");
                assert_eq!(b_pod["exit_code"], 0);
            }

            // Tier 2: Real Hardware Firecracker KVM MicroVM
            if has_microvm {
                let r_vm = rpc_call(
                    &mut client,
                    &req(
                        4,
                        "task.run",
                        serde_json::json!({
                            "world_id": wid,
                            "isolation": "microvm",
                            "program": "/bin/sh",
                            "args": ["-c", "read x < tag.txt && echo MICROVM:$x"],
                            "timeout_ms": 10000
                        }),
                    ),
                )
                .unwrap();
                assert!(r_vm.ok, "microvm tier failed: {:?}", r_vm.error);
                let b_vm = r_vm.result.unwrap();
                assert_eq!(b_vm["isolation"], "microvm");
                assert_eq!(b_vm["exit_code"], 0);
                assert!(
                    b_vm["stdout"].as_str().unwrap().contains("MICROVM:tier2_kvm"),
                    "unexpected microvm stdout: {b_vm}"
                );
            }

            // Unknown isolation tier fails closed
            let r_bad = rpc_call(
                &mut client,
                &req(
                    5,
                    "task.run",
                    serde_json::json!({
                        "world_id": wid,
                        "isolation": "bogus",
                        "program": "/bin/true"
                    }),
                ),
            )
            .unwrap();
            assert!(!r_bad.ok);
        });

        let served = serve_authenticated_stream(&mut state, &sid, &mut server, 1000).unwrap();
        assert!(served >= 3);
        h.join().expect("client thread");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_wave_l2_ephemeral_run_and_persistent_compile_cache() {
        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("axon_os_wave_l2_eph_{pid}"));
        let _ = std::fs::remove_dir_all(&tmp);
        let root = tmp.join("root");
        let mut state = AxondState::new_for_root(&root, None).expect("new_for_root");
        let sid = state.session_for_peer_uid(1000);

        // 1. world.ephemeral_run with a failing task (non-existent program)
        let resp = state.dispatch(&sid, &RpcRequest {
            schema: AXOND_RPC_SCHEMA.to_string(),
            id: 1,
            method: "world.ephemeral_run".to_string(),
            params: serde_json::json!({
                "base_gen": 0,
                "program": "/nonexistent_binary_xyz",
                "args": [],
            }),
        }, 1000);
        // The task fails but the ephemeral world must still be destroyed cleanly
        assert_eq!(state.worlds.active_worlds_count(), 0, "ephemeral world must be destroyed even on error");
        if resp.ok {
            let val = resp.result.unwrap();
            assert_eq!(val["ephemeral_destroyed"], true);
        }

        // 2. world.ephemeral_run with a successful task
        let resp2 = state.dispatch(&sid, &RpcRequest {
            schema: AXOND_RPC_SCHEMA.to_string(),
            id: 2,
            method: "world.ephemeral_run".to_string(),
            params: serde_json::json!({
                "base_gen": 0,
                "program": "/bin/echo",
                "args": ["hello_ephemeral"],
            }),
        }, 1000);
        assert!(resp2.ok, "ephemeral_run with /bin/echo should succeed: {:?}", resp2.error);
        let v = resp2.result.unwrap();
        assert_eq!(v["ephemeral_destroyed"], true);
        // No worlds left active
        let active_count = state.worlds.active_worlds_count();
        assert_eq!(active_count, 0, "ephemeral world must be destroyed after run");

        // 3. CompileArtifactCache persistence across restarts
        let cache_path = root.join("compile_cache_test.json");
        let mut cache = crate::gpu_broker::CompileArtifactCache::new(8);
        cache.get_or_insert_with("src_x", "x86_64", "f1", || {
            Ok((true, serde_json::json!({"result": 42})))
        }).unwrap();
        cache.save_atomic(&cache_path).expect("save_atomic");
        // Simulate restart: load from disk
        let mut loaded = crate::gpu_broker::CompileArtifactCache::load_verified(&cache_path, 8).expect("load_verified");
        assert_eq!(loaded.len(), 1);
        // Verify the entry is usable
        let (entry, hit) = loaded.get_or_insert_with("src_x", "x86_64", "f1", || {
            Ok((false, serde_json::json!({"result": 0})))
        }).unwrap();
        assert!(hit, "persisted cache should hit");
        assert_eq!(entry.payload_json["result"], 42);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_wave_a_concurrent_axond_server_8way() {
        use std::os::unix::net::UnixStream;
        use std::sync::{Arc, Mutex};
        use std::time::Instant;

        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("axon_os_wave_a_conc_{pid}"));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let sock = tmp.join("axond.sock");
        let root = tmp.join("root");

        let state = Arc::new(Mutex::new(
            AxondState::new_for_root(&root, None).expect("new_for_root"),
        ));
        let listener = bind_secure_socket(&sock).expect("bind socket");
        let shutdown = Arc::new(AtomicBool::new(false));
        let srv_state = Arc::clone(&state);
        let srv_stop = Arc::clone(&shutdown);
        let srv = std::thread::spawn(move || {
            run_server_loop_concurrent(&listener, srv_state, &srv_stop, Some(8))
        });

        let t0 = Instant::now();
        let results: Vec<RpcResponse> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..8usize)
                .map(|i| {
                    let sp = sock.clone();
                    s.spawn(move || {
                        let mut stream = UnixStream::connect(&sp).expect("connect client");
                        let r = RpcRequest {
                            schema: AXOND_RPC_SCHEMA.to_string(),
                            id: 100 + i as u64,
                            method: "world.ephemeral_run".to_string(),
                            params: serde_json::json!({
                                "base_gen": 0,
                                "isolation": "landlock",
                                "program": "/bin/sh",
                                "args": ["-c", format!("sleep 0.08 && echo CONC_{i}")]
                            }),
                        };
                        rpc_call(&mut stream, &r).expect("rpc_call")
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;

        for (i, resp) in results.iter().enumerate() {
            assert!(resp.ok, "client {i} failed: {:?}", resp.error);
            let body = resp.result.as_ref().unwrap();
            assert_eq!(body["exit_code"], 0);
            assert_eq!(body["stdout"].as_str().unwrap().trim(), format!("CONC_{i}"));
            assert_eq!(body["ephemeral_destroyed"], true);
        }
        assert!(
            wall_ms < 520.0,
            "8 concurrent 80ms tasks should run in parallel (<520ms vs >=640ms serialized), took {wall_ms:.1}ms"
        );

        shutdown.store(true, Ordering::Relaxed);
        let handled = srv.join().expect("server thread").expect("server ok");
        assert_eq!(handled, 8);
        assert_eq!(state.lock().unwrap().worlds.active_worlds_count(), 0);
        eprintln!("WAVE_A_CONCURRENT_8WAY wall_ms={wall_ms:.2}");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_wave_d3_axon_compile_native_cache_hit_and_check() {
        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("axon_os_wave_d3_compile_{pid}"));
        let _ = std::fs::remove_dir_all(&tmp);
        let root = tmp.join("root");

        let mut st = AxondState::new_for_root(&root, None).expect("state");
        let sid = st.session_for_peer_uid(1000);

        let src = "@[verified]\nfn main() -> i64 {\n    let mut r: Result<i64, i64> = Ok(41)\n    let v = r?\n    v + 1\n}\n";
        let req1 = RpcRequest {
            schema: AXOND_RPC_SCHEMA.to_string(),
            id: 1,
            method: "axon.compile_native".to_string(),
            params: serde_json::json!({ "source": src, "print_i64": true }),
        };
        let r1 = st.dispatch(&sid, &req1, 100);
        assert!(r1.ok, "1st compile failed: {:?}", r1.error);
        let b1 = r1.result.unwrap();
        assert_eq!(b1["cache_hit"], false);
        assert_eq!(b1["verified"], true);
        let bin_path = b1["binary_path"].as_str().expect("binary_path").to_string();
        assert!(std::path::Path::new(&bin_path).is_file());
        assert!(b1["elf_bytes"].as_u64().unwrap() < 2048);

        // Execute the compiled zero-glibc ELF64 binary directly!
        let run_out = std::process::Command::new(&bin_path)
            .output()
            .expect("exec compiled .ax ELF64");
        assert!(run_out.status.success());
        assert_eq!(String::from_utf8_lossy(&run_out.stdout).trim(), "42");

        // 2nd identical compile must hit persistent SHA-256 CompileArtifactCache in sub-ms!
        let t0 = std::time::Instant::now();
        let req2 = RpcRequest {
            schema: AXOND_RPC_SCHEMA.to_string(),
            id: 2,
            method: "axon.compile_native".to_string(),
            params: serde_json::json!({ "source": src, "print_i64": true }),
        };
        let r2 = st.dispatch(&sid, &req2, 101);
        let hit_us = t0.elapsed().as_micros();
        assert!(r2.ok, "2nd compile failed: {:?}", r2.error);
        let b2 = r2.result.unwrap();
        assert_eq!(b2["cache_hit"], true);
        assert_eq!(b2["sha256"], b1["sha256"]);
        assert_eq!(b2["binary_path"], b1["binary_path"]);
        assert!(hit_us < 5000, "cache hit took {hit_us}us, expected < 5ms");

        // Verify `axon.check` returns structured `axon.diag/1` JSON with proved contract!
        let check_src = "fn pos(x: i64) -> i64\n    requires p { x >= 0 && x <= 100 }\n    ensures ok { result >= 0 }\n{\n    x + 1\n}\n";
        let req3 = RpcRequest {
            schema: AXOND_RPC_SCHEMA.to_string(),
            id: 3,
            method: "axon.check".to_string(),
            params: serde_json::json!({ "source": check_src }),
        };
        let r3 = st.dispatch(&sid, &req3, 102);
        assert!(r3.ok, "axon.check failed: {:?}", r3.error);
        let b3 = r3.result.unwrap();
        assert_eq!(b3["ok"], true);
        assert_eq!(b3["diag"]["schema"], "axon.diag/1");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_wave_d4_rsi_optimize_axon_stages_morning_diff() {
        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("axon_os_wave_d4_abba_{pid}"));
        let _ = std::fs::remove_dir_all(&tmp);
        let root = tmp.join("root");

        let mut st = AxondState::new_for_root(&root, None).expect("state");
        let sid = st.session_for_peer_uid(1000);

        let src = "@[abba]\n@[verified]\nfn poly_hot(x: i64) -> i64 {\n    let a = (x * 8) + (2 + 3)\n    a + (4 * 5)\n}\n";
        let req = RpcRequest {
            schema: AXOND_RPC_SCHEMA.to_string(),
            id: 1,
            method: "rsi.optimize_axon".to_string(),
            params: serde_json::json!({
                "source": src,
                "label": "poly_hot_opt",
                "iters": 20,
            }),
        };
        let resp = st.dispatch(&sid, &req, 200);
        assert!(resp.ok, "rsi.optimize_axon failed: {:?}", resp.error);
        let body = resp.result.unwrap();
        assert_eq!(body["pending_diffs_count"], 1);
        assert_eq!(body["receipt"]["schema"], "axon.abba.receipt/1");
        assert_eq!(body["receipt"]["wrong_acc"], 0);
        assert_eq!(body["receipt"]["functions"][0]["wrong_acc"], 0);
        let diff_id = body["staged_diff"]["diff_id"]
            .as_str()
            .expect("diff_id")
            .to_string();

        // Confirm `desktop.hud` now reflects the staged Morning Diff Card!
        let hud = st.dispatch(
            &sid,
            &RpcRequest {
                schema: AXOND_RPC_SCHEMA.to_string(),
                id: 2,
                method: "desktop.hud".to_string(),
                params: serde_json::json!({}),
            },
            201,
        );
        assert!(hud.ok);
        assert_eq!(hud.result.unwrap()["pending_morning_diffs"], 1);

        // Human approves the Morning Diff Card -> atomic CAS promotion gen_0 -> gen_1!
        let appr = st.dispatch(
            &sid,
            &RpcRequest {
                schema: AXOND_RPC_SCHEMA.to_string(),
                id: 3,
                method: "rsi.approve_diff".to_string(),
                params: serde_json::json!({ "diff_id": diff_id }),
            },
            202,
        );
        assert!(appr.ok, "approve_diff failed: {:?}", appr.error);
        assert_eq!(appr.result.unwrap()["new_gen"], 1);
        assert_eq!(st.worlds.current_gen(), 1);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_wave_e3_axon_gpu_lower_cached_tri_silicon() {
        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("axon_os_wave_e3_gpu_{pid}"));
        let _ = std::fs::remove_dir_all(&tmp);
        let root = tmp.join("root");

        let mut st = AxondState::new_for_root(&root, None).expect("state");
        let sid = st.session_for_peer_uid(1000);

        let src = r#"
@[gpu]
@[verified]
@[total]
fn fma3_f64(out: &mut [f64], a: &[f64], b: &[f64], c: &[f64])
    requires same_len { out.len() == a.len() && a.len() <= b.len() && a.len() <= c.len() }
{
    for i in 0..a.len() {
        out[i] = a[i] * b[i] + c[i]
    }
}
"#;
        let req1 = RpcRequest {
            schema: AXOND_RPC_SCHEMA.to_string(),
            id: 1,
            method: "axon.gpu_lower".to_string(),
            params: serde_json::json!({ "source": src, "target": "all" }),
        };
        let r1 = st.dispatch(&sid, &req1, 300);
        assert!(r1.ok, "1st gpu_lower failed: {:?}", r1.error);
        let b1 = r1.result.unwrap();
        assert_eq!(b1["cache_hit"], false);
        assert_eq!(b1["verified"], true);
        assert_eq!(b1["receipt"]["schema"], "axon.metal.tri_silicon/1");
        assert_eq!(b1["receipt"]["x86_64"]["passed"], true);
        assert_eq!(b1["receipt"]["gfx1151"]["v1_v15_verified"], true);
        assert_eq!(b1["receipt"]["sm_120"]["v1_v15_verified"], true);

        // 2nd identical lowering hits SHA-256 CompileArtifactCache in < 5ms!
        let t0 = std::time::Instant::now();
        let req2 = RpcRequest {
            schema: AXOND_RPC_SCHEMA.to_string(),
            id: 2,
            method: "axon.gpu_lower".to_string(),
            params: serde_json::json!({ "source": src, "target": "all" }),
        };
        let r2 = st.dispatch(&sid, &req2, 301);
        let hit_us = t0.elapsed().as_micros();
        assert!(r2.ok);
        let b2 = r2.result.unwrap();
        assert_eq!(b2["cache_hit"], true);
        assert_eq!(b2["sha256"], b1["sha256"]);
        assert!(hit_us < 5000, "gpu_lower cache hit took {hit_us}us");

        // Fail-closed on unsupported target
        let r_bad = st.dispatch(
            &sid,
            &RpcRequest {
                schema: AXOND_RPC_SCHEMA.to_string(),
                id: 3,
                method: "axon.gpu_lower".to_string(),
                params: serde_json::json!({ "source": src, "target": "invalid_arch" }),
            },
            302,
        );
        assert!(!r_bad.ok);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}