//! Integration test verifying `WarmSnapshotPool` exposure via both the
//! `axon_vm` library API and the `axon-vm warm-pool-probe` CLI harness.

use std::path::PathBuf;
use std::process::Command;

use axon_vm::{probe_warm_snapshot_pool, WarmPoolProbeReport, WarmSnapshotPool};

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_axon-vm"))
}

#[test]
fn library_reexports_warm_snapshot_pool_and_probes_cow_restore_in_ms() {
    let dir = tempfile::tempdir().unwrap();
    let report = probe_warm_snapshot_pool(4, dir.path(), None, None, None, None).unwrap();
    assert!(report.ok);
    assert_eq!(report.mode, "self_contained_uds");
    assert_eq!(report.slots, 4);
    assert!(report.cow_reflink_all);
    assert_eq!(report.receipts.len(), 4);
    assert!(
        report.max_restore_ms < 500.0,
        "expected millisecond restore latency, got max={:.3}ms",
        report.max_restore_ms
    );

    // Also verify direct WarmSnapshotPool constructor is cleanly exported from axon_vm root.
    let vmstate = dir.path().join("probe.vmstate");
    let mem = dir.path().join("probe.mem");
    let pool = WarmSnapshotPool::new(vmstate, mem, None, dir.path().join("extra-slots")).unwrap();
    assert!(pool.vmstate_path.is_file());
}

#[test]
fn cli_warm_pool_probe_json_reports_millisecond_restore() {
    let dir = tempfile::tempdir().unwrap();
    let out = Command::new(bin())
        .args([
            "warm-pool-probe",
            "--slots",
            "6",
            "--work-root",
            dir.path().to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("spawn axon-vm warm-pool-probe");
    assert!(
        out.status.success(),
        "warm-pool-probe exited {:?}: stderr={}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    let report: WarmPoolProbeReport = serde_json::from_str(stdout.trim()).unwrap();
    assert!(report.ok);
    assert_eq!(report.schema, "axon-vm-warm-pool-probe/1");
    assert_eq!(report.slots, 6);
    assert!(report.cow_reflink_all);
    assert!(
        report.avg_restore_ms < 200.0 && report.max_restore_ms < 500.0,
        "unexpected restore latency: avg={:.3}ms max={:.3}ms",
        report.avg_restore_ms,
        report.max_restore_ms
    );
    eprintln!(
        "warm-pool-probe CLI benchmark (6 slots): avg={:.3}ms min={:.3}ms max={:.3}ms wall={:.3}ms",
        report.avg_restore_ms, report.min_restore_ms, report.max_restore_ms, report.total_wall_ms
    );
}
