//! `axon-os` — the Axon OS containment supervisor (R21).
//!
//! Run an untrusted Axon program under a declared, proven capability + budget
//! grant; enforce it; audit it into a tamper-evident record; replay it; fail
//! closed on any over-reach. See `governance/specs/R21-axon-os-supervisor.md`.
//!
//! Build status: S1 (data model + manifest parse/validate) landed. The pure
//! core (`manifest`/`grant`/`verdict`) carries no I/O; later slices add the
//! gate (S3), record (S4), supervisor over a `Runtime` seam (S5), the real
//! `AxonCoreRuntime` (S6), and the CLI (S7).

pub mod activity_monitor;
pub mod app_sdk;
pub mod ab_boot;
pub mod appliance;
pub mod approval;
pub mod axond;
pub mod backup;
pub mod browser;
pub mod cli;
pub mod coalition;
pub mod compute_sched;
pub mod coreutils_rpc;
pub mod corrigible;
pub mod desktop;
pub mod desktop_apps;
pub mod desktop_plus;
pub mod desktop_rsi;
pub mod doctor;
pub mod ebpf_loader;
pub mod ecosystem;
pub mod fleet_mesh;
pub mod gate;
pub mod gpu_broker;
pub mod human_agency;
pub mod hw_drivers;
pub mod installer;
pub mod interop;
pub mod grant;
pub mod keyring_store;
pub mod killchan;
pub mod latch;
pub mod ledger;
pub mod live_transport;
pub mod living_rsi;
pub mod manifest;
pub mod mc_server;
pub mod oobe_rbac;
pub mod overnight_rsi;
pub mod memfd_ipc;
pub mod memory_fabric;
pub mod merkle_sync;
pub mod mesh_coord;
pub mod mesh_net;
pub mod microvm_pool;
pub mod mission_control;
pub mod microvm_task;
pub mod model_svc;
pub mod monitor;
pub mod state_wal;
pub mod ota_updater;
pub mod pod;
pub mod pod_bridge;
pub mod private_path;
pub mod profile;
pub mod pkg_store;
pub mod promote;
pub mod record;
pub mod repair_envelope;
pub mod replay;
pub mod route;
pub mod rsi_loop;
pub mod run_ledger;
pub mod runtime;
pub mod sensor_bus;
pub mod session_supervisor;
pub mod shell;
pub mod shield;
pub mod shield_cross_os;
pub use shield_cross_os::{
    CrossOsEventKind, CrossOsIngestHub, CrossOsTelemetryEvent, CrossOsVerdict, EndpointOs,
};
pub mod shield_kernel_enforcer;
pub mod shield_agent_canary;
pub mod shield_capture;
pub mod shield_dpi;
pub mod shield_enterprise;
pub mod shield_feeds_egress;
pub mod shield_live;
pub mod shield_stateful;
pub mod ship_ready;
pub mod supervisor;
pub mod task;
pub mod tpm_boot;
pub mod vault;
pub mod verdict;
pub mod world;

pub use approval::{
    canonical_grant, verify_approval, ApprovalKey, TokenFields, VerifiedToken, APPROVAL_KEY_ENV,
    EMPTY_IMPORTS_DIGEST, RECORD_DOMAIN, TOKEN_DOMAIN, TOKEN_SCHEMA,
};
pub use gate::{admit, Admission, DeclaredEffects};
pub use grant::{Budget, EffectSet, ExecPolicy, Grant, Label};
pub use manifest::{parse as parse_manifest, JobManifest};
pub use record::{
    build as build_record, verify as verify_record, verify_job as verify_record_job, AuditEvent,
    RawEvent, RunRecord, Sealing, VerifyMismatch,
};
pub use repair_envelope::{ENVELOPE_SCHEMA, ENVELOPE_SEED_DOMAIN, ENVELOPE_SIG_DOMAIN};
pub use runtime::{
    run_bounded_job, BoundedRun, CapturedRun, Isolation, IsolationRequirement, PrincipalHandle,
    ProgramSource, RunOutcome, SandboxOutcome, Runtime,
};
pub use supervisor::run as supervise;
pub use supervisor::run_requiring as supervise_requiring;
pub use verdict::Verdict;