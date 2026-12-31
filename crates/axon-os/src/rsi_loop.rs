//! Wave C — End-to-End Autonomous RSI Candidate Loop (`rsi.run_candidate`).
//!
//! Orchestrates a complete self-improvement wave inside `axond`:
//! 1. Authorize caller (`Right::WorldFork` + `Right::PromoteActivate`) & fork speculative world
//! 2. Materialize path-validated candidate files inside `world.work_dir`
//! 3. Run optional `@metal` V1–V15 static verification (cached in `CompileArtifactCache`)
//! 4. Execute verification command in Landlock+seccomp or warm Firecracker KVM (`MicroVmPool`)
//! 5. Record routing outcome via a strictly DISJOINT adjudicator lineage (`OS-I5`)
//! 6. Atomically promote via `publish_generation_cas` on verified win, OR barrier `rollback` on fail/regression
//! 7. Persist tamper-checked `CalibrationRouter` + `CompileArtifactCache` telemetry atomically.

use std::collections::BTreeMap;
use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::axond::AxondState;
use crate::pod::{PodVfs, TaskIsolationTier};
use crate::promote::Right;
use crate::route::CalibrationKey;
use crate::task::{
    run_sandboxed_task_in_dir, run_sandboxed_task_with_limits, TaskLimits, TaskSpec,
};

pub const RSI_RECEIPT_SCHEMA: &str = "axon.os.rsi_candidate_receipt/1";

fn default_one_f64() -> f64 {
    1.0
}
fn default_conf() -> f64 {
    0.90
}
fn default_task_class() -> String {
    "axon-os-rsi".into()
}
fn default_model_id() -> String {
    "micode".into()
}
fn default_model_rev() -> String {
    "v1".into()
}
fn default_timeout_ms() -> u64 {
    10_000
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RsiCandidateRequest {
    #[serde(default)]
    pub base_gen: Option<u64>,
    pub label: String,
    #[serde(default)]
    pub files: BTreeMap<String, String>,
    #[serde(default)]
    pub metal_source: Option<String>,
    pub verify_program: String,
    #[serde(default)]
    pub verify_args: Vec<String>,
    #[serde(default)]
    pub isolation: Option<String>,
    #[serde(default = "default_one_f64")]
    pub abba_speedup_x: f64,
    #[serde(default = "default_one_f64")]
    pub min_speedup_x: f64,
    #[serde(default = "default_task_class")]
    pub task_class: String,
    #[serde(default = "default_model_id")]
    pub model_id: String,
    #[serde(default = "default_model_rev")]
    pub model_rev: String,
    #[serde(default)]
    pub policy_epoch: u64,
    #[serde(default = "default_conf")]
    pub daemon_confidence: f64,
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RsiCandidateReceipt {
    pub schema: String,
    pub promoted: bool,
    pub rolled_back: bool,
    pub old_gen: u64,
    pub new_gen: u64,
    pub world_id: String,
    pub snapshot_id: Option<String>,
    pub merkle_sha256: Option<String>,
    pub silicon_verified: bool,
    pub verify_exit_code: Option<i32>,
    pub verify_stdout: String,
    pub verify_stderr: String,
    pub decision_id: String,
    pub adjudicator_lineage: String,
    pub reason: String,
    pub elapsed_ms: f64,
}

/// Execute one complete autonomous RSI candidate wave against `state`.
pub fn run_rsi_candidate(
    state: &mut AxondState,
    sid: &str,
    req: &RsiCandidateRequest,
) -> Result<RsiCandidateReceipt, String> {
    let t0 = Instant::now();
    if req.label.trim().is_empty() {
        return Err("RsiCandidateRequest.label cannot be empty".into());
    }
    if req.verify_program.trim().is_empty() {
        return Err("RsiCandidateRequest.verify_program cannot be empty".into());
    }
    if !req.abba_speedup_x.is_finite() || !req.min_speedup_x.is_finite() {
        return Err("RsiCandidateRequest speedup values must be finite".into());
    }

    let caller_lineage = {
        state.sessions.authorize(sid, Right::WorldFork)?;
        let sess = state.sessions.authorize(sid, Right::PromoteActivate)?;
        sess.lineage_root.clone()
    };

    // Validate all candidate file paths BEFORE forking a world (fail fast on traversal).
    let mut normalized_files: Vec<(String, String)> = Vec::with_capacity(req.files.len());
    for (raw_path, content) in &req.files {
        let rel = PodVfs::normalize_path(raw_path)?;
        normalized_files.push((rel, content.clone()));
    }

    let isolation_tier = match req.isolation.as_deref() {
        None => TaskIsolationTier::Landlock,
        Some(s) => TaskIsolationTier::from_str_cli(s)?,
    };

    let base_gen = req.base_gen.unwrap_or_else(|| state.worlds.current_gen());
    let handle = state.worlds.fork(base_gen, &req.label, sid)?;
    let world_id = handle.world_id.clone();

    let inner_res: Result<RsiCandidateReceipt, String> = (|| {
        // 1. Materialize candidate files into speculative world.work_dir
        for (rel, content) in &normalized_files {
            let dst = handle.work_dir.join(rel);
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("create parent `{}`: {e}", parent.display()))?;
            }
            fs::write(&dst, content.as_bytes())
                .map_err(|e| format!("write candidate file `{rel}`: {e}"))?;
        }

        // 2. Optional V1-V15 silicon verification via content-addressed CompileArtifactCache
        let mut silicon_verified = true;
        let mut silicon_reason: Option<String> = None;
        if let Some(ref metal_src) = req.metal_source {
            #[cfg(feature = "metal")]
            {
                match state.compile_cache.get_or_insert_with(
                    metal_src,
                    "metal_verify",
                    "v1_v15",
                    || {
                        let parsed = axon_metal::parse_metal_source("rsi_candidate", metal_src)
                            .map_err(|e| format!("parse error: {e}"))?;
                        let rep = axon_metal::verify::verify_module(&parsed, None, false);
                        let passed = rep.passed;
                        let val = serde_json::to_value(&rep).map_err(|e| e.to_string())?;
                        Ok((passed, val))
                    },
                ) {
                    Ok((entry, cache_hit)) => {
                        if !cache_hit {
                            if let Some(ref p) = state.cache_path {
                                let _ = state.compile_cache.save_atomic(p);
                            }
                        }
                        silicon_verified = entry.verified;
                        if !silicon_verified {
                            silicon_reason = Some("silicon V1-V15 verification failed".into());
                        }
                    }
                    Err(e) => {
                        silicon_verified = false;
                        silicon_reason = Some(format!("silicon verify error: {e}"));
                    }
                }
            }
            #[cfg(not(feature = "metal"))]
            {
                let _ = metal_src;
                silicon_verified = false;
                silicon_reason =
                    Some("metal_source provided but axon-os built without `--features metal`".into());
            }
        }

        // 3. Execute verification command in the chosen hardware/kernel isolation tier
        let spec = TaskSpec {
            world_id: world_id.clone(),
            program: req.verify_program.clone(),
            args: req.verify_args.clone(),
            timeout_ms: req.timeout_ms.max(1_000),
            max_output_bytes: 65_536,
        };
        let exit = match isolation_tier {
            TaskIsolationTier::Landlock => {
                let limits = TaskLimits {
                    enable_landlock: true,
                    enable_seccomp: true,
                    ..Default::default()
                };
                run_sandboxed_task_with_limits(&mut state.worlds, &spec, &limits)?
            }
            TaskIsolationTier::MicroVm => {
                if let Some(pool) = state.microvm_pool.clone() {
                    if pool.can_run_warm(&spec.program) {
                        pool.run_task(&mut state.worlds, &spec)?.0
                    } else {
                        crate::microvm_task::run_microvm_task(&mut state.worlds, &spec, None)?
                    }
                } else {
                    crate::microvm_task::run_microvm_task(&mut state.worlds, &spec, None)?
                }
            }
            TaskIsolationTier::PodWasm => {
                return Err("rsi.run_candidate supports `landlock` or `microvm` verify isolation".into());
            }
        };

        let verify_ok = exit.exit_code == Some(0) && !exit.timed_out && !exit.killed;
        let speedup_ok = req.abba_speedup_x >= req.min_speedup_x;
        let passed = silicon_verified && verify_ok && speedup_ok;

        // 4. Route decision + strictly DISJOINT adjudicator outcome recording (`OS-I5`)
        let key = CalibrationKey {
            model_id: req.model_id.clone(),
            model_rev: req.model_rev.clone(),
            task_class: req.task_class.clone(),
            policy_epoch: req.policy_epoch,
        };
        let decision = state
            .router
            .decide(&caller_lineage, key, req.daemon_confidence);
        let adjudicator_lineage = if caller_lineage == "axond_adjudicator_kernel" {
            "axond_adjudicator_kernel_alt".to_string()
        } else {
            "axond_adjudicator_kernel".to_string()
        };
        state
            .router
            .record_outcome(&decision.decision_id, &adjudicator_lineage, passed)?;
        if let Some(ref rp) = state.router_path {
            let _ = state.router.save_atomic(rp);
        }

        // 5. Atomic CAS promotion on verified win, OR barrier rollback on failure/regression
        if passed {
            let snap = state.worlds.seal(&world_id, &req.label)?;
            let new_gen = state
                .worlds
                .publish_generation_cas(base_gen, &snap.snapshot_id)?;
            Ok(RsiCandidateReceipt {
                schema: RSI_RECEIPT_SCHEMA.to_string(),
                promoted: true,
                rolled_back: false,
                old_gen: base_gen,
                new_gen,
                world_id: world_id.clone(),
                snapshot_id: Some(snap.snapshot_id),
                merkle_sha256: Some(snap.merkle_sha256),
                silicon_verified,
                verify_exit_code: exit.exit_code,
                verify_stdout: exit.stdout,
                verify_stderr: exit.stderr,
                decision_id: decision.decision_id,
                adjudicator_lineage,
                reason: "promoted_cas_verified".into(),
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            })
        } else {
            let _ = state.worlds.rollback(&world_id);
            let reason = if let Some(sr) = silicon_reason {
                sr
            } else if !verify_ok {
                format!(
                    "verify command failed (exit={:?}, timed_out={})",
                    exit.exit_code, exit.timed_out
                )
            } else {
                format!(
                    "abba regression ({:.3}x < min {:.3}x)",
                    req.abba_speedup_x, req.min_speedup_x
                )
            };
            Ok(RsiCandidateReceipt {
                schema: RSI_RECEIPT_SCHEMA.to_string(),
                promoted: false,
                rolled_back: true,
                old_gen: base_gen,
                new_gen: base_gen,
                world_id: world_id.clone(),
                snapshot_id: None,
                merkle_sha256: None,
                silicon_verified,
                verify_exit_code: exit.exit_code,
                verify_stdout: exit.stdout,
                verify_stderr: exit.stderr,
                decision_id: decision.decision_id,
                adjudicator_lineage,
                reason,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            })
        }
    })();

    // Always clean up speculative world directory regardless of outcome.
    let _ = state.worlds.destroy(&world_id);
    inner_res
}

/// Concurrent lock-free autonomous RSI candidate loop (Wave E).
/// Holds `AxondState`'s mutex ONLY for short metadata operations (auth/fork/metal-cache and
/// disjoint adjudication/CAS/destroy), executing candidate file writes and hardware/kernel
/// verification (`Landlock+seccomp` or warm `MicroVmPool`) completely OUTSIDE the mutex so
/// multiple RSI candidates execute in parallel across clients.
pub fn run_rsi_candidate_shared(
    state: &Arc<Mutex<AxondState>>,
    sid: &str,
    req: &RsiCandidateRequest,
) -> Result<RsiCandidateReceipt, String> {
    let t0 = Instant::now();
    if req.label.trim().is_empty() {
        return Err("RsiCandidateRequest.label cannot be empty".into());
    }
    if req.verify_program.trim().is_empty() {
        return Err("RsiCandidateRequest.verify_program cannot be empty".into());
    }
    if !req.abba_speedup_x.is_finite() || !req.min_speedup_x.is_finite() {
        return Err("RsiCandidateRequest speedup values must be finite".into());
    }

    let mut normalized_files: Vec<(String, String)> = Vec::with_capacity(req.files.len());
    for (raw_path, content) in &req.files {
        let rel = PodVfs::normalize_path(raw_path)?;
        normalized_files.push((rel, content.clone()));
    }

    let isolation_tier = match req.isolation.as_deref() {
        None => TaskIsolationTier::Landlock,
        Some(s) => TaskIsolationTier::from_str_cli(s)?,
    };
    if matches!(isolation_tier, TaskIsolationTier::PodWasm) {
        return Err("rsi.run_candidate supports `landlock` or `microvm` verify isolation".into());
    }

    static RSI_TASK_SEQ: AtomicU64 = AtomicU64::new(1);

    // Phase 1 (brief lock): authorize, fork speculative world, optional V1-V15 metal verify,
    // and snapshot paths + MicroVmPool handle.
    let (
        caller_lineage,
        base_gen,
        world_id,
        work_dir,
        target_dir,
        task_id,
        pool_opt,
        silicon_verified,
        silicon_reason,
    ) = {
        let mut guard = state
            .lock()
            .map_err(|_| "AxondState mutex poisoned".to_string())?;
        guard.sessions.authorize(sid, Right::WorldFork)?;
        let caller_lineage = {
            let sess = guard.sessions.authorize(sid, Right::PromoteActivate)?;
            sess.lineage_root.clone()
        };
        let base_gen = req.base_gen.unwrap_or_else(|| guard.worlds.current_gen());
        let handle = guard.worlds.fork(base_gen, &req.label, sid)?;
        let seq = RSI_TASK_SEQ.fetch_add(1, Ordering::Relaxed);
        let task_id = format!("rsi_{}_{}", std::process::id(), seq);
        guard.worlds.register_world_handle(&handle.world_id, &task_id)?;

        let mut silicon_verified = true;
        let mut silicon_reason: Option<String> = None;
        if let Some(ref metal_src) = req.metal_source {
            #[cfg(feature = "metal")]
            {
                match guard.compile_cache.get_or_insert_with(
                    metal_src,
                    "metal_verify",
                    "v1_v15",
                    || {
                        let parsed = axon_metal::parse_metal_source("rsi_candidate", metal_src)
                            .map_err(|e| format!("parse error: {e}"))?;
                        let rep = axon_metal::verify::verify_module(&parsed, None, false);
                        let passed = rep.passed;
                        let val = serde_json::to_value(&rep).map_err(|e| e.to_string())?;
                        Ok((passed, val))
                    },
                ) {
                    Ok((entry, cache_hit)) => {
                        if !cache_hit {
                            if let Some(ref p) = guard.cache_path {
                                let _ = guard.compile_cache.save_atomic(p);
                            }
                        }
                        silicon_verified = entry.verified;
                        if !silicon_verified {
                            silicon_reason = Some("silicon V1-V15 verification failed".into());
                        }
                    }
                    Err(e) => {
                        silicon_verified = false;
                        silicon_reason = Some(format!("silicon verify error: {e}"));
                    }
                }
            }
            #[cfg(not(feature = "metal"))]
            {
                let _ = metal_src;
                silicon_verified = false;
                silicon_reason = Some(
                    "metal_source provided but axon-os built without `--features metal`".into(),
                );
            }
        }

        (
            caller_lineage,
            base_gen,
            handle.world_id,
            handle.work_dir,
            handle.target_dir,
            task_id,
            guard.microvm_pool.clone(),
            silicon_verified,
            silicon_reason,
        )
    };

    // Phase 2 (UNLOCKED): materialize candidate files and run verification workload in parallel!
    let exec_res = (|| {
        for (rel, content) in &normalized_files {
            let dst = work_dir.join(rel);
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("create parent `{}`: {e}", parent.display()))?;
            }
            fs::write(&dst, content.as_bytes())
                .map_err(|e| format!("write candidate file `{rel}`: {e}"))?;
        }
        let spec = TaskSpec {
            world_id: world_id.clone(),
            program: req.verify_program.clone(),
            args: req.verify_args.clone(),
            timeout_ms: req.timeout_ms.max(1_000),
            max_output_bytes: 65_536,
        };
        match isolation_tier {
            TaskIsolationTier::Landlock => {
                let limits = TaskLimits {
                    enable_landlock: true,
                    enable_seccomp: true,
                    ..Default::default()
                };
                run_sandboxed_task_in_dir(
                    &work_dir,
                    &target_dir,
                    &world_id,
                    task_id,
                    &spec,
                    &limits,
                )
            }
            TaskIsolationTier::MicroVm => {
                if let Some(pool) = pool_opt {
                    if pool.can_run_warm(&spec.program) {
                        pool.run_task_in_dir(&work_dir, &spec, task_id)
                            .map(|(exit, _)| exit)
                    } else {
                        let mut guard = state
                            .lock()
                            .map_err(|_| "AxondState mutex poisoned".to_string())?;
                        crate::microvm_task::run_microvm_task(&mut guard.worlds, &spec, None)
                    }
                } else {
                    let mut guard = state
                        .lock()
                        .map_err(|_| "AxondState mutex poisoned".to_string())?;
                    crate::microvm_task::run_microvm_task(&mut guard.worlds, &spec, None)
                }
            }
            TaskIsolationTier::PodWasm => {
                Err("rsi.run_candidate supports `landlock` or `microvm` verify isolation".into())
            }
        }
    })();

    // Phase 3 (brief lock): disjoint adjudication, CAS promote or barrier rollback, and cleanup.
    let mut guard = state
        .lock()
        .map_err(|_| "AxondState mutex poisoned".to_string())?;
    let final_res: Result<RsiCandidateReceipt, String> = (|| {
        let exit = exec_res?;
        let verify_ok = exit.exit_code == Some(0) && !exit.timed_out && !exit.killed;
        let speedup_ok = req.abba_speedup_x >= req.min_speedup_x;
        let passed = silicon_verified && verify_ok && speedup_ok;

        let key = CalibrationKey {
            model_id: req.model_id.clone(),
            model_rev: req.model_rev.clone(),
            task_class: req.task_class.clone(),
            policy_epoch: req.policy_epoch,
        };
        let decision = guard
            .router
            .decide(&caller_lineage, key, req.daemon_confidence);
        let adjudicator_lineage = if caller_lineage == "axond_adjudicator_kernel" {
            "axond_adjudicator_kernel_alt".to_string()
        } else {
            "axond_adjudicator_kernel".to_string()
        };
        guard
            .router
            .record_outcome(&decision.decision_id, &adjudicator_lineage, passed)?;
        if let Some(ref rp) = guard.router_path {
            let _ = guard.router.save_atomic(rp);
        }

        if passed {
            let snap = guard.worlds.seal(&world_id, &req.label)?;
            let new_gen = guard
                .worlds
                .publish_generation_cas(base_gen, &snap.snapshot_id)?;
            Ok(RsiCandidateReceipt {
                schema: RSI_RECEIPT_SCHEMA.to_string(),
                promoted: true,
                rolled_back: false,
                old_gen: base_gen,
                new_gen,
                world_id: world_id.clone(),
                snapshot_id: Some(snap.snapshot_id),
                merkle_sha256: Some(snap.merkle_sha256),
                silicon_verified,
                verify_exit_code: exit.exit_code,
                verify_stdout: exit.stdout,
                verify_stderr: exit.stderr,
                decision_id: decision.decision_id,
                adjudicator_lineage,
                reason: "promoted_cas_verified".into(),
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            })
        } else {
            let _ = guard.worlds.rollback(&world_id);
            let reason = if let Some(sr) = silicon_reason {
                sr
            } else if !verify_ok {
                format!(
                    "verify command failed (exit={:?}, timed_out={})",
                    exit.exit_code, exit.timed_out
                )
            } else {
                format!(
                    "abba regression ({:.3}x < min {:.3}x)",
                    req.abba_speedup_x, req.min_speedup_x
                )
            };
            Ok(RsiCandidateReceipt {
                schema: RSI_RECEIPT_SCHEMA.to_string(),
                promoted: false,
                rolled_back: true,
                old_gen: base_gen,
                new_gen: base_gen,
                world_id: world_id.clone(),
                snapshot_id: None,
                merkle_sha256: None,
                silicon_verified,
                verify_exit_code: exit.exit_code,
                verify_stdout: exit.stdout,
                verify_stderr: exit.stderr,
                decision_id: decision.decision_id,
                adjudicator_lineage,
                reason,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            })
        }
    })();

    let _ = guard.worlds.destroy(&world_id);
    final_res
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::axond::{RpcRequest, AXOND_RPC_SCHEMA};

    #[test]
    fn test_wave_c_autonomous_rsi_loop_promote_rollback_and_router_persist() {
        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("axon_os_wave_c_rsi_{pid}"));
        let _ = fs::remove_dir_all(&tmp);
        let seed = tmp.join("seed");
        let root = tmp.join("root");
        fs::create_dir_all(&seed).unwrap();
        fs::write(seed.join("kernel.ax"), "fn main() -> i64 { return 1; }\n").unwrap();

        let mut state = AxondState::new_for_root(&root, Some(&seed)).expect("new_for_root");
        let sid = state.session_for_peer_uid(1000);

        // 1. Winning RSI candidate -> promotes gen_0 -> gen_1 atomically via CAS!
        let win_resp = state.dispatch(
            &sid,
            &RpcRequest {
                schema: AXOND_RPC_SCHEMA.into(),
                id: 1,
                method: "rsi.run_candidate".into(),
                params: serde_json::json!({
                    "label": "wave_win",
                    "files": { "kernel.ax": "fn main() -> i64 { return 42; }\n" },
                    "verify_program": "/bin/sh",
                    "verify_args": ["-c", "grep -q 'return 42' kernel.ax && echo VERIFY_WIN"],
                    "abba_speedup_x": 1.25,
                    "min_speedup_x": 1.05,
                    "task_class": "axon-os-rsi",
                    "model_id": "micode",
                    "model_rev": "v1",
                    "policy_epoch": 1,
                    "daemon_confidence": 0.92
                }),
            },
            1000,
        );
        assert!(win_resp.ok, "win rsi.run_candidate failed: {:?}", win_resp.error);
        let win: RsiCandidateReceipt = serde_json::from_value(win_resp.result.unwrap()).unwrap();
        assert!(win.promoted);
        assert!(!win.rolled_back);
        assert_eq!(win.old_gen, 0);
        assert_eq!(win.new_gen, 1);
        assert_eq!(state.worlds.current_gen(), 1);
        assert_eq!(state.worlds.active_worlds_count(), 0);
        assert_eq!(
            fs::read_to_string(state.worlds.gen_dir(1).join("kernel.ax")).unwrap(),
            "fn main() -> i64 { return 42; }\n"
        );

        // 2. Regressing candidate (abba_speedup_x < min_speedup_x) -> rolled back, stays gen_1!
        let reg_resp = state.dispatch(
            &sid,
            &RpcRequest {
                schema: AXOND_RPC_SCHEMA.into(),
                id: 2,
                method: "rsi.run_candidate".into(),
                params: serde_json::json!({
                    "label": "wave_regress",
                    "files": { "kernel.ax": "fn main() -> i64 { return 999; }\n" },
                    "verify_program": "/bin/true",
                    "verify_args": [],
                    "abba_speedup_x": 0.92,
                    "min_speedup_x": 1.05,
                    "task_class": "axon-os-rsi",
                    "model_id": "micode",
                    "model_rev": "v1",
                    "policy_epoch": 1,
                    "daemon_confidence": 0.85
                }),
            },
            1001,
        );
        assert!(reg_resp.ok, "reg rsi.run_candidate failed: {:?}", reg_resp.error);
        let reg: RsiCandidateReceipt = serde_json::from_value(reg_resp.result.unwrap()).unwrap();
        assert!(!reg.promoted);
        assert!(reg.rolled_back);
        assert_eq!(reg.new_gen, 1);
        assert_eq!(state.worlds.current_gen(), 1);
        assert_eq!(state.worlds.active_worlds_count(), 0);
        assert!(reg.reason.contains("abba regression"));

        // 3. Simulate axond restart -> CalibrationRouter persists 2 verified samples across restarts!
        drop(state);
        let state2 = AxondState::new_for_root(&root, None).expect("reopen root");
        let rep = state2.router.calibration(&CalibrationKey {
            model_id: "micode".into(),
            model_rev: "v1".into(),
            task_class: "axon-os-rsi".into(),
            policy_epoch: 1,
        });
        assert_eq!(
            rep.samples, 2,
            "persisted router state must retain both RSI wave outcomes across restart"
        );

        // 4. Tampering with router_state.json must fail closed with RouterStateTampered!
        let rpath = root.join("router_state.json");
        assert!(rpath.is_file());
        let mut val: serde_json::Value =
            serde_json::from_slice(&fs::read(&rpath).unwrap()).unwrap();
        val["decision_seq"] = serde_json::json!(999999);
        fs::write(&rpath, serde_json::to_vec(&val).unwrap()).unwrap();
        let err = crate::route::CalibrationRouter::load_verified(&rpath).unwrap_err();
        assert!(
            err.starts_with("RouterStateTampered"),
            "expected RouterStateTampered, got: {err}"
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_wave_e_concurrent_rsi_candidates_4way() {
        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("axon_os_wave_e_rsi4_{pid}"));
        let _ = fs::remove_dir_all(&tmp);
        let root = tmp.join("root");
        let state = Arc::new(Mutex::new(AxondState::new_for_root(&root, None).unwrap()));
        let sid = state.lock().unwrap().session_for_peer_uid(1000);

        let t0 = Instant::now();
        let res: Vec<crate::axond::RpcResponse> = std::thread::scope(|s| {
            let hs: Vec<_> = (0..4usize)
                .map(|i| {
                    let st = Arc::clone(&state);
                    let sid_c = sid.clone();
                    s.spawn(move || {
                        crate::axond::dispatch_shared(
                            &st,
                            &sid_c,
                            &RpcRequest {
                                schema: AXOND_RPC_SCHEMA.into(),
                                id: 500 + i as u64,
                                method: "rsi.run_candidate".into(),
                                params: serde_json::json!({
                                    "label": format!("cand_{i}"),
                                    "base_gen": 0,
                                    "isolation": "landlock",
                                    "verify_program": "/bin/sh",
                                    "verify_args": ["-c", "sleep 0.08 && exit 1"],
                                    "abba_speedup_x": 0.9,
                                    "min_speedup_x": 1.05
                                }),
                            },
                            2000 + i as u64,
                        )
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        for r in &res {
            assert!(r.ok, "concurrent rsi candidate failed: {:?}", r.error);
        }
        assert!(
            wall_ms < 260.0,
            "4 concurrent 80ms RSI candidates must run in parallel (<260ms vs >=320ms serialized), took {wall_ms:.1}ms"
        );
        assert_eq!(state.lock().unwrap().worlds.active_worlds_count(), 0);
        eprintln!("WAVE_E_CONCURRENT_RSI_4WAY wall_ms={wall_ms:.2}");
        let _ = fs::remove_dir_all(&tmp);
    }
}
