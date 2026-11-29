#![allow(dead_code)]
//! Shared fixtures: the Fabric test configuration the `axon-fabric` submit
//! tests use for a registered check (`crates/axon-fabric/tests/common`), with
//! the same values: a real interpreter behind a spawn-counting wrapper, a real
//! `axon-loop` authority store, a real journal file, and the
//! `process_scoped/local-interpreter` backend, which needs no guest image.
//!
//! The interpreter comes from `script_spawn::workspace_bin` only. A binary
//! that cannot be built FAILS the test; it is never skipped.

use std::path::{Path, PathBuf};
use std::time::Duration;

use axon_forge_fabric::FabricConfig;
use axon_forge_intel::proc::ProcRequest;
use axon_loop::store::{Config, ConfigSchema};
use axon_loop_contracts::{AuthorityEpoch, ExecutionReceipt, OpaqueRef, PolicyTransition, Scope};
use serde_json::{json, Value};

#[path = "../../../axon-fabric/tests/common/exec.rs"]
pub mod exec;
#[path = "../../../axon-core/tests/script_spawn/mod.rs"]
pub mod script_spawn;

pub use exec::write_executable;

pub const ADMITTER: &str = "admitter:fabric-test";
pub const PRINCIPAL: &str = "principal:test";
pub const CHECK_ID: &str = "axon-test-local";

/// A caller-supplied CX-32 evidence identity. Nothing in this crate or in
/// `axon-forge-intel` mints one.
pub const EVIDENCE_REF: &str =
    "cl22:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

/// `t_ok` holds and `t_bad` is violated.
pub const FIXTURE: &str = "\
fn double(n: i64) -> i64 { n * 2 }
@[test]
fn t_ok() { assert_eq(double(2), 4) }
@[test]
fn t_bad() { assert_eq(double(2), 5) }
";

/// The same file with `double` broken: `t_ok` is violated.
pub const BROKEN: &str = "\
fn double(n: i64) -> i64 { n * 3 }
@[test]
fn t_ok() { assert_eq(double(2), 4) }
@[test]
fn t_bad() { assert_eq(double(2), 5) }
";

/// A grant with nothing but the filesystem.
pub const GRANT_FS: &str = "\
profile = \"restricted\"
[grant]
fs_read = [\"*\"]
fs_write = [\"*\"]
max_label = \"internal\"
[grant.budget]
cost_micro = 1000
";

/// The interpreter built for this tree.
pub fn axon_bin() -> PathBuf {
    script_spawn::workspace_bin(
        "AXON_BIN",
        &[
            "build",
            "-p",
            "axon-core",
            "--no-default-features",
            "--bin",
            "axon",
        ],
        "axon",
    )
    .canonicalize()
    .unwrap()
}

pub fn sha256_file(p: &Path) -> String {
    use sha2::{Digest, Sha256};
    format!("{:x}", Sha256::digest(std::fs::read(p).unwrap()))
}

pub fn scope() -> Scope {
    axon_fabric::submit::scope("tenant-t", "family-f").unwrap()
}

/// Write a check registry holding `exe` under [`CHECK_ID`].
pub fn write_registry(path: &Path, exe: &Path) {
    std::fs::write(
        path,
        json!({
            "schema": "cortex-check-registry/1",
            "executors": [{"id": CHECK_ID, "path": exe, "sha256": sha256_file(exe)}],
        })
        .to_string(),
    )
    .unwrap();
}

/// Write a grant registry binding each (grant_ref, principal, body).
pub fn write_grant_registry(path: &Path, grants: &[(&str, &str, &str)]) {
    let dir = path.parent().unwrap();
    let entries: Vec<Value> = grants
        .iter()
        .map(|(gref, principal, body)| {
            let file = format!("{}.axgrant", gref.replace(':', "_"));
            std::fs::write(dir.join(&file), body).unwrap();
            let sha = sha256_file(&dir.join(&file));
            json!({"grant_ref": gref, "principal_ref": principal, "path": file, "sha256": sha})
        })
        .collect();
    std::fs::write(
        path,
        json!({"schema": "axon-fabric-grant-registry/1", "grants": entries}).to_string(),
    )
    .unwrap();
}

pub struct Env {
    pub dir: tempfile::TempDir,
    pub grant_registry: PathBuf,
    pub ws: PathBuf,
    pub journal: PathBuf,
    pub store: PathBuf,
    pub registry: PathBuf,
    pub spawns: PathBuf,
    /// The registered check executable: a wrapper that appends one line to
    /// `spawns` per invocation and then runs the real interpreter.
    pub exe: PathBuf,
}

impl Env {
    pub fn new() -> Env {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let ws = root.join("ws");
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::write(ws.join("f.ax"), FIXTURE).unwrap();
        let spawns = root.join("spawns.log");
        let exe = root.join("axon-counting.sh");
        write_executable(
            &exe,
            format!(
                "#!/bin/sh\necho \"$1\" >> '{}'\nexec '{}' \"$@\"\n",
                spawns.display(),
                axon_bin().display()
            ),
            0o755,
        );
        let store = root.join("loop-store");
        let st = axon_loop::Store::open_dir(&store).unwrap();
        st.write_config(&Config {
            schema: ConfigSchema,
            trusted_admitters: vec![OpaqueRef::new(ADMITTER).unwrap()],
            trusted_verifiers: vec![],
            trusted_observers: vec![],
            verifier_keys: Default::default(),
            verifier_pins: Default::default(),
            task_acceptance: Default::default(),
            protected_scopes: Vec::new(),
            trusted_monitors: Vec::new(),
            monitor_keys: Default::default(),
            observer_keys: Default::default(),
        })
        .unwrap();
        let registry = root.join("registry.json");
        write_registry(&registry, &exe);
        let gdir = root.join("grants");
        std::fs::create_dir_all(&gdir).unwrap();
        let grant_registry = gdir.join("grants.json");
        write_grant_registry(
            &grant_registry,
            &[
                ("grant:test", PRINCIPAL, GRANT_FS),
                ("grant:other", "principal:other", GRANT_FS),
            ],
        );
        Env {
            grant_registry,
            journal: root.join("ops.journal"),
            ws,
            store,
            registry,
            spawns,
            exe,
            dir,
        }
    }

    pub fn root(&self) -> PathBuf {
        self.dir.path().canonicalize().unwrap()
    }

    /// Fabric's operator configuration, as the `axon-fabric` tests build it.
    pub fn submit_config(&self, expected_epoch: u64) -> axon_fabric::SubmitConfig {
        axon_fabric::SubmitConfig {
            journal: self.journal.clone(),
            registry: axon_cortex::runner::CheckRegistry::load(&self.registry).unwrap(),
            epoch: axon_fabric::EpochSource::LoopStore {
                store: self.store.clone(),
                scope: scope(),
            },
            expected_epoch: AuthorityEpoch::new(expected_epoch).unwrap(),
            workspace: self.ws.clone(),
            state_dir: self.root().join("fabric-state"),
            budget: axon_fabric::ResourceVector {
                model_micro_usd: 1_000,
                exec_ms: 1_000_000,
                verify_ms: 1_000_000,
                retries: 100,
            },
            grants: axon_fabric::GrantRegistry::load(&self.grant_registry).unwrap(),
            linux: None,
            protected_host: None,
            observer: None,
            pre_launch_hook: None,
            fault_hook: None,
        }
    }

    /// The adapter configuration: every identity in it is the caller's.
    pub fn config(&self, operation_prefix: &str) -> FabricConfig {
        FabricConfig {
            submit: self.submit_config(0),
            check_id: CHECK_ID.into(),
            principal_ref: PRINCIPAL.into(),
            grant_ref: "grant:test".into(),
            policy_digest: format!("acf1:{}", "c".repeat(64)),
            required: serde_json::from_value(json!({
                "engine": "axon_interpreter",
                "hardware_isolation": false,
                "os": "none",
                "architecture": "x86_64",
                "network_mode": "deny",
                "checkpoint_kind": "none"
            }))
            .unwrap(),
            limits: serde_json::from_value(json!({
                "cpu_millicores": 1000,
                "memory_bytes": 268435456,
                "disk_bytes": 268435456,
                "wall_time_ms": 60000,
                "output_bytes": 1048576,
                "max_cost_micro": 100,
                "currency_code": "USD",
                "price_schedule_ref": "unpriced:test"
            }))
            .unwrap(),
            task_id: "task-1".into(),
            trial_id: "trial-1".into(),
            operation_prefix: operation_prefix.into(),
        }
    }

    /// A request naming the registered check, over `f.ax` in the workspace.
    pub fn request(&self, filter: &str) -> ProcRequest {
        ProcRequest::new(&self.exe, Duration::from_secs(60))
            .with_args(["f.ax", filter])
            .in_dir(&self.ws)
    }

    /// Advance the scope's authority epoch by one (a trusted pause).
    pub fn bump_epoch(&self) -> u64 {
        let st = axon_loop::Store::open_dir(&self.store).unwrap();
        let cur = axon_loop::epoch::current(&st, &scope()).unwrap().get();
        let p = axon_loop::pointer::load(&st, &scope()).unwrap();
        let t: PolicyTransition = axon_loop_contracts::parse(
            &json!({
                "schema": "axon.closed-loop.transition/1",
                "transition_id": format!("bump-{cur}"),
                "kind": "pause",
                "scope": scope(),
                "expected_policy_ref": p.expected_ref(),
                "target_policy_ref": null,
                "expected_epoch": cur,
                "next_epoch": cur + 1,
                "admission_ref": null,
                "reason_ref": format!("cl22:{}", "e".repeat(64)),
                "issuer_ref": ADMITTER,
                "mechanism_test": true
            })
            .to_string(),
        )
        .unwrap();
        axon_loop::pointer::transition(&st, &t).unwrap();
        cur + 1
    }

    pub fn journal_text(&self) -> String {
        std::fs::read_to_string(&self.journal).unwrap_or_default()
    }

    /// Launch records in the journal: the durable "an effect was dispatched".
    pub fn launch_records(&self) -> usize {
        self.journal_text()
            .lines()
            .filter(|l| l.contains("\"kind\":\"launched\""))
            .count()
    }

    /// Invocations of the registered check executable.
    pub fn spawn_count(&self) -> usize {
        std::fs::read_to_string(&self.spawns)
            .map(|s| s.lines().count())
            .unwrap_or(0)
    }

    /// The receipt Fabric's journal holds for `operation_id`, read by the test
    /// itself, and its content reference.
    pub fn recorded_receipt(&self, operation_id: &str) -> (ExecutionReceipt, String) {
        let journal = axon_fabric::Journal::open_unreconciled(&self.journal)
            .unwrap()
            .expect("a journal");
        let view = journal
            .view(&axon_loop_contracts::OperationId::new(operation_id).unwrap())
            .unwrap_or_else(|| panic!("operation {operation_id} is not in the journal"));
        let receipt: ExecutionReceipt =
            serde_json::from_value(view.outcome.expect("an outcome")["receipt"].clone()).unwrap();
        let reference = axon_loop_contracts::digest(&receipt).unwrap();
        (receipt, reference.as_str().to_string())
    }
}
