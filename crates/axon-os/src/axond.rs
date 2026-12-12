//! `axond` v0.1 — Authenticated AF_UNIX Length-Prefixed JSON-RPC Daemon
//! (`docs/AXON_OS_AI_RSI_SPEC.md` OS-I1..I9).

use std::io::{self, Read, Write};

use serde::{Deserialize, Serialize};

use crate::promote::{
    ArtifactAcl, ArtifactStore, EvalEvidence, PromotionGate, PromotionReceipt, Right,
    SessionTable, SlicePolicy, TaintClass,
};
use crate::world::WorldManager;

pub const AXOND_RPC_SCHEMA: &str = "axon.os.rpc/1";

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
            _ => Err(format!("unknown method `{}`", req.method)),
        }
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
        }
    }
}