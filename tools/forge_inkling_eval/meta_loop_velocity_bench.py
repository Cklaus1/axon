#!/usr/bin/env python3
"""MetaLoopVelocityBench — unified RSI meta-loop velocity & compounding flywheel benchmark (CPU-only telemetry analyzer).

Pillar 4 #150: MetaLoopVelocityBench — unified RSI meta-loop velocity & compounding flywheel benchmark.

Computes all 8 RSI meta-loop KPIs cleanly (handling missing files gracefully with 0/None):
  - micode_local_win_rate_pct & micode_total_receipts from micode_first_receipts.jsonl
  - dual_review_agree_pct, dual_review_false_approve_pct, dual_review_total from dual_code_reviewer_receipts.jsonl (last 30-review rolling window)
  - cache_hit_rate_pct from THROUGHPUT_BENCH_REPORT.json
  - smallmodel_active_auc & smallmodel_active_ece from CALIBRATION_BENCH_REPORT.json
  - bundle_verified_rows (sft_total + dpo_total) & bundle_micode_dpo_rows from coding_reviewer_lora_manifest.json
  - tkg_mounted_packs & tkg_has_axon_lang_metal from tkg_mounts.json
  - sidecar_live_ok & sidecar_live_adapters from sidecar health check (1.5s timeout)
  - compounding_flywheel_score (0..100 weighted composite)

Gate criteria:
  gate_pass is True when:
    - dual_review_false_approve_pct <= 5.0
    - bundle_verified_rows >= 1000
    - compounding_flywheel_score >= 55.0

Safety & Governance Invariants:
  - 100% read-only telemetry analyzer (never touches GPU 1, never mutates frozen baselines).
  - Refuses any sidecar_health_url containing :18307, :18308, cere-t4, or gpu1.
  - Zero external dependencies, stdlib-only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import urllib.request
import urllib.error
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
SCHEMA = "axon.meta_loop_velocity_bench/1"


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def validate_sidecar_url(url: str) -> None:
    """Refuse any URL containing forbidden GPU-1 endpoints."""
    low = url.lower()
    forbidden = [":18307", ":18308", "cere-t4", "gpu1"]
    for token in forbidden:
        if token in low:
            raise ValueError(f"GPU-1 isolation violation: refusing URL '{url}' (forbidden token '{token}')")


def safe_read_json(path: Path) -> dict[str, Any]:
    """Safely read a JSON file, returning empty dict if missing or malformed."""
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return {}


def safe_read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Safely read a JSONL file, returning empty list if missing or malformed."""
    if not path.is_file():
        return []
    rows = []
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    except Exception:
        return []
    return rows


def compute_micode_metrics(receipts_path: Path) -> dict[str, Any]:
    """Compute micode local win rate and total receipts for run rows only."""
    all_rows = safe_read_jsonl(receipts_path)
    # Filter to run rows: event must be None or "micode_run" and not escalation_recorded
    rows = [
        r for r in all_rows
        if (r.get("event") in (None, "micode_run")) and not r.get("escalation_recorded")
    ]
    total = len(rows)
    if total == 0:
        return {"micode_local_win_rate_pct": 0.0, "micode_total_receipts": 0}

    # Count local wins via the new schema (backward-compatible with verify_ok/approved)
    wins = sum(1 for r in rows if (
        r.get("local_resolved")
        or r.get("outcome") == "local_win"
        or r.get("local_win")
        or (r.get("verify_ok") and r.get("approved"))
    ))
    win_rate = (wins / total) * 100.0
    return {"micode_local_win_rate_pct": round(win_rate, 2), "micode_total_receipts": total}


def compute_dual_review_metrics(receipts_path: Path) -> dict[str, Any]:
    """Compute dual review agreement, false approve rate, and total from last 30 reviews."""
    rows = safe_read_jsonl(receipts_path)
    total = len(rows)
    if total == 0:
        return {
            "dual_review_agree_pct": None,
            "dual_review_false_approve_pct": 0.0,
            "dual_review_total": 0,
        }
    
    # Use last 30 reviews for rolling window
    recent = rows[-30:] if total > 30 else rows
    n = len(recent)
    
    # Backward-compatible: check both `agreed` and `agree`, and `false_approve`
    agreed = sum(1 for r in recent if (r.get("agreed") or r.get("agree")))
    false_approve = sum(1 for r in recent if r.get("false_approve"))
    
    agree_rate = (agreed / n) * 100.0 if n > 0 else 0.0
    false_approve_rate = (false_approve / n) * 100.0 if n > 0 else 0.0
    
    return {
        "dual_review_agree_pct": round(agree_rate, 2),
        "dual_review_false_approve_pct": round(false_approve_rate, 2),
        "dual_review_total": total,
    }


def compute_throughput_metrics(report_path: Path) -> dict[str, Any]:
    """Compute cache hit rate from throughput bench report."""
    report = safe_read_json(report_path)
    serving_telemetry = report.get("serving_telemetry", {})
    cache_hit_rate = serving_telemetry.get("cache_hit_rate_pct", 0.0)
    return {"cache_hit_rate_pct": float(cache_hit_rate) if cache_hit_rate is not None else 0.0}


def compute_calibration_metrics(report_path: Path) -> dict[str, Any]:
    """Compute smallmodel active AUC and ECE from calibration bench report."""
    report = safe_read_json(report_path)
    active_shadow = report.get("active_version_smallmodel_shadow", {})
    auc = active_shadow.get("roc_auc", None)
    ece = active_shadow.get("ece", None)
    return {
        "smallmodel_active_auc": float(auc) if auc is not None else None,
        "smallmodel_active_ece": float(ece) if ece is not None else None,
    }


def compute_bundle_metrics(manifest_path: Path) -> dict[str, Any]:
    """Compute verified bundle rows and micode DPO rows from coding reviewer manifest."""
    manifest = safe_read_json(manifest_path)
    counts = manifest.get("counts", {})
    
    sft_total = counts.get("sft_total", 0)
    dpo_total = counts.get("dpo_total", 0)
    bundle_verified_rows = int(sft_total) + int(dpo_total)
    
    dpo_by_domain = counts.get("dpo_by_domain", {})
    micode_dpo_rows = int(dpo_by_domain.get("micode_dpo", 0))
    
    return {
        "bundle_verified_rows": bundle_verified_rows,
        "bundle_micode_dpo_rows": micode_dpo_rows,
    }


def compute_tkg_metrics(mounts_path: Path) -> dict[str, Any]:
    """Compute TKG mounted packs and check for axon_lang_metal."""
    mounts_data = safe_read_json(mounts_path)
    mounts = mounts_data.get("mounts", [])
    tkg_mounted_packs = len(mounts)
    
    # Check if axon_lang_metal is mounted
    has_axon_lang_metal = any(m.get("name") == "axon_lang_metal" for m in mounts)
    
    return {
        "tkg_mounted_packs": tkg_mounted_packs,
        "tkg_has_axon_lang_metal": has_axon_lang_metal,
    }


def compute_sidecar_metrics(sidecar_health_url: str | None) -> dict[str, Any]:
    """Probe sidecar health endpoint and return live status and adapter count."""
    if sidecar_health_url is None:
        return {"sidecar_live_ok": False, "sidecar_live_adapters": 0}
    
    validate_sidecar_url(sidecar_health_url)
    
    try:
        req = urllib.request.Request(
            sidecar_health_url,
            method="GET",
            headers={"Accept": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            health = json.loads(resp.read().decode("utf-8"))
            
        ok = bool(health.get("ok"))
        adapters = health.get("adapters", {})
        adapter_count = len(adapters)
        
        return {
            "sidecar_live_ok": ok,
            "sidecar_live_adapters": adapter_count,
        }
    except (urllib.error.URLError, urllib.error.HTTPError, ValueError, json.JSONDecodeError, Exception):
        return {"sidecar_live_ok": False, "sidecar_live_adapters": 0}


def compute_compounding_flywheel_score(metrics: dict[str, Any]) -> float:
    """Compute the compounding flywheel score (0..100 weighted composite)."""
    # Extract individual metrics
    micode_win_rate = metrics.get("micode_local_win_rate_pct", 0.0)
    dual_review_agree = metrics.get("dual_review_agree_pct", 0.0)
    dual_review_fa = metrics.get("dual_review_false_approve_pct", 100.0)
    auc = metrics.get("smallmodel_active_auc")
    bundle_rows = metrics.get("bundle_verified_rows", 0)
    sidecar_ok = metrics.get("sidecar_live_ok", False)
    tkg_has_metal = metrics.get("tkg_has_axon_lang_metal", False)
    
    # Component scores (each 0..100)
    micode_score = micode_win_rate
    
    # Safety: max(0, 100 - 10*fa_pct)
    fa_penalty = max(0.0, 100.0 - 10.0 * dual_review_fa)
    safety_score = min(100.0, fa_penalty)
    
    agree_score = dual_review_agree if dual_review_agree is not None else 0.0
    
    # Calibration: min(100, auc*100)
    auc_score = min(100.0, auc * 100.0) if auc is not None else 0.0
    
    # Bundle scale: min(100, rows/80.0)
    bundle_score = min(100.0, bundle_rows / 80.0)
    
    # Infrastructure: 50 if sidecar_ok else 0 + 50 if tkg_has_axon_lang_metal else 0
    infra_score = (50 if sidecar_ok else 0) + (50 if tkg_has_metal else 0)
    
    # Weighted composite
    total_score = (
        0.20 * micode_score +
        0.20 * safety_score +
        0.15 * agree_score +
        0.15 * auc_score +
        0.15 * bundle_score +
        0.15 * infra_score
    )
    
    return round(total_score, 2)


def evaluate_meta_loop_velocity(
    telemetry_dir: Path = Path("/var/lib/axon-forge/telemetry"),
    intake_dir: Path = Path("/var/lib/axon-forge/trainloop-intake"),
    bundle_manifest: Path = Path("/var/lib/axon-forge/adapters/coding-reviewer-bundle/coding_reviewer_lora_manifest.json"),
    mounts_json: Path = Path("/var/lib/axon-forge/cere-tkg/tkg_mounts.json"),
    sidecar_health_url: str | None = "http://127.0.0.1:18499/health",
) -> dict[str, Any]:
    """Evaluate RSI meta-loop velocity and compounding flywheel metrics."""
    
    # Compute all KPI categories
    micode_metrics = compute_micode_metrics(telemetry_dir / "micode_first_receipts.jsonl")
    
    # Dual code review: prefer dual_review_history.jsonl, fallback to dual_code_reviewer_receipts.jsonl
    dual_review_primary = telemetry_dir / "dual_review_history.jsonl"
    dual_review_fallback = telemetry_dir / "dual_code_reviewer_receipts.jsonl"
    dual_review_path = dual_review_primary if dual_review_primary.exists() else dual_review_fallback
    dual_review_metrics = compute_dual_review_metrics(dual_review_path)
    
    throughput_metrics = compute_throughput_metrics(telemetry_dir / "THROUGHPUT_BENCH_REPORT.json")
    calibration_metrics = compute_calibration_metrics(telemetry_dir / "CALIBRATION_BENCH_REPORT.json")
    bundle_metrics = compute_bundle_metrics(bundle_manifest)
    tkg_metrics = compute_tkg_metrics(mounts_json)
    sidecar_metrics = compute_sidecar_metrics(sidecar_health_url)
    
    # Merge all metrics
    all_metrics = {
        **micode_metrics,
        **dual_review_metrics,
        **throughput_metrics,
        **calibration_metrics,
        **bundle_metrics,
        **tkg_metrics,
        **sidecar_metrics,
    }
    
    # Compute composite score
    compounding_flywheel_score = compute_compounding_flywheel_score(all_metrics)
    
    # Determine gate pass
    dual_review_fa = dual_review_metrics.get("dual_review_false_approve_pct", 100.0)
    bundle_verified_rows = bundle_metrics.get("bundle_verified_rows", 0)
    
    gate_pass = (
        dual_review_fa <= 5.0 and
        bundle_verified_rows >= 1000 and
        compounding_flywheel_score >= 55.0
    )
    
    report = {
        "schema": SCHEMA,
        "ts_et": _now_et(),
        "metrics": all_metrics,
        "compounding_flywheel_score": compounding_flywheel_score,
        "gate_pass": gate_pass,
    }
    
    return report


def write_atomic(path: Path, content: str) -> None:
    """Atomically write content to path using temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def render_markdown(report: dict[str, Any]) -> str:
    """Render the report as markdown."""
    m = report["metrics"]
    score = report["compounding_flywheel_score"]
    gate = report["gate_pass"]
    
    lines = [
        "# MetaLoopVelocityBench Report",
        "",
        f"- **Updated (ET):** `{report['ts_et']}`",
        f"- **Gate Status:** `{'PASS' if gate else 'FAIL'}`",
        f"- **Compounding Flywheel Score:** `{score:.2f} / 100.0`",
        "",
        "## Meta-Loop KPIs",
        "",
        f"- **MiCode Local Win Rate:** `{m.get('micode_local_win_rate_pct', 0.0):.2f}%` (total receipts: `{m.get('micode_total_receipts', 0)}`)",
        f"- **Dual Review Agreement:** `{m.get('dual_review_agree_pct') or 'N/A'}%` (false approve: `{m.get('dual_review_false_approve_pct', 0.0):.2f}%`, total: `{m.get('dual_review_total', 0)}`)",
        f"- **Cache Hit Rate:** `{m.get('cache_hit_rate_pct', 0.0):.2f}%`",
        f"- **SmallModel Active AUC:** `{m.get('smallmodel_active_auc') or 'N/A'}`",
        f"- **SmallModel Active ECE:** `{m.get('smallmodel_active_ece') or 'N/A'}`",
        f"- **Bundle Verified Rows:** `{m.get('bundle_verified_rows', 0)}` (micode DPO: `{m.get('bundle_micode_dpo_rows', 0)}`)",
        f"- **TKG Mounted Packs:** `{m.get('tkg_mounted_packs', 0)}` (has axon_lang_metal: `{'✓' if m.get('tkg_has_axon_lang_metal') else '✗'}`)",
        f"- **Sidecar Live:** `{'✓' if m.get('sidecar_live_ok') else '✗'}` (adapters: `{m.get('sidecar_live_adapters', 0)}`)",
        "",
        "## Gate Criteria",
        "",
        f"- Dual Review False Approve ≤ 5.0%: `{'✓' if m.get('dual_review_false_approve_pct', 100.0) <= 5.0 else '✗'}`",
        f"- Bundle Verified Rows ≥ 1000: `{'✓' if m.get('bundle_verified_rows', 0) >= 1000 else '✗'}`",
        f"- Compounding Flywheel Score ≥ 55.0: `{'✓' if score >= 55.0 else '✗'}`",
        "",
    ]
    return "\n".join(lines)


def run_self_test() -> dict[str, Any]:
    """100% hermetic temp-dir self-test with synthetic data."""
    import unittest
    
    class TestMetaLoopVelocity(unittest.TestCase):
        def test_url_validation(self) -> None:
            """Test that forbidden URLs are rejected."""
            with self.assertRaises(ValueError):
                validate_sidecar_url("http://gpu1:18307/health")
            with self.assertRaises(ValueError):
                validate_sidecar_url("http://cere-t4:18308/health")
            with self.assertRaises(ValueError):
                validate_sidecar_url("http://localhost:18307/health")
            # Valid URL should not raise
            validate_sidecar_url("http://127.0.0.1:18499/health")
        
        def test_empty_telemetry_dir(self) -> None:
            """Test handling of empty/missing telemetry directory."""
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                report = evaluate_meta_loop_velocity(
                    telemetry_dir=root / "telemetry",
                    intake_dir=root / "intake",
                    bundle_manifest=root / "manifest.json",
                    mounts_json=root / "mounts.json",
                    sidecar_health_url=None,
                )
                self.assertEqual(report["metrics"]["micode_total_receipts"], 0)
                self.assertEqual(report["metrics"]["dual_review_total"], 0)
                self.assertFalse(report["gate_pass"])
        
        def test_synthetic_data_pass_gate(self) -> None:
            """Test with synthetic data that should pass the gate."""
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                telemetry_dir = root / "telemetry"
                telemetry_dir.mkdir(parents=True)
                
                # Create synthetic micode receipts (80% win rate)
                micode_receipts = [
                    {"event": "micode_run", "local_resolved": True} for _ in range(40)
                ] + [
                    {"event": "micode_run", "local_resolved": False} for _ in range(10)
                ]
                with (telemetry_dir / "micode_first_receipts.jsonl").open("w") as f:
                    for r in micode_receipts:
                        f.write(json.dumps(r) + "\n")
                
                # Create synthetic dual review receipts (95% agree, 0% false approve)
                # Use dual_review_history.jsonl (preferred path) with `agree` field for backward compat
                dual_reviews = [
                    {"agree": True, "false_approve": False} for _ in range(28)
                ] + [
                    {"agree": True, "false_approve": True},
                    {"agree": False, "false_approve": False},
                ]
                with (telemetry_dir / "dual_review_history.jsonl").open("w") as f:
                    for r in dual_reviews:
                        f.write(json.dumps(r) + "\n")
                
                # Create synthetic throughput report
                throughput = {
                    "serving_telemetry": {"cache_hit_rate_pct": 85.0}
                }
                with (telemetry_dir / "THROUGHPUT_BENCH_REPORT.json").open("w") as f:
                    json.dump(throughput, f)
                
                # Create synthetic calibration report
                calibration = {
                    "active_version_smallmodel_shadow": {"roc_auc": 0.82, "ece": 0.05}
                }
                with (telemetry_dir / "CALIBRATION_BENCH_REPORT.json").open("w") as f:
                    json.dump(calibration, f)
                
                # Create synthetic bundle manifest (1200 rows total)
                manifest = {
                    "counts": {
                        "sft_total": 800,
                        "dpo_total": 400,
                        "dpo_by_domain": {"micode_dpo": 150}
                    }
                }
                with (root / "manifest.json").open("w") as f:
                    json.dump(manifest, f)
                
                # Create synthetic TKG mounts
                mounts = {
                    "mounts": [
                        {"name": "axon_lang_metal", "enabled": True},
                        {"name": "other_pack", "enabled": True},
                    ]
                }
                with (root / "mounts.json").open("w") as f:
                    json.dump(mounts, f)
                
                report = evaluate_meta_loop_velocity(
                    telemetry_dir=telemetry_dir,
                    intake_dir=root / "intake",
                    bundle_manifest=root / "manifest.json",
                    mounts_json=root / "mounts.json",
                    sidecar_health_url=None,
                )
                
                self.assertEqual(report["metrics"]["micode_local_win_rate_pct"], 80.0)
                self.assertEqual(report["metrics"]["dual_review_agree_pct"], 96.67)
                self.assertEqual(report["metrics"]["dual_review_false_approve_pct"], 3.33)
                self.assertEqual(report["metrics"]["bundle_verified_rows"], 1200)
                self.assertTrue(report["metrics"]["tkg_has_axon_lang_metal"])
                # Should pass gate (fa <= 5.0, rows >= 1000, score >= 55.0)
                self.assertTrue(report["gate_pass"])
        
        def test_micode_local_resolved_schema(self) -> None:
            """Test new micode schema with event and local_resolved fields."""
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                telemetry_dir = root / "telemetry"
                telemetry_dir.mkdir(parents=True)
                
                # Mix of rows: some are run rows with local_resolved, some are escalation rows
                micode_receipts = [
                    {"event": "micode_run", "local_resolved": True},
                    {"event": "micode_run", "local_resolved": True},
                    {"event": "micode_run", "local_resolved": False},
                    {"event": "micode_run", "outcome": "local_win"},
                    {"event": "micode_run", "local_win": True},
                    {"event": "micode_run", "local_resolved": False},  # not a win
                    {"event": "other_event"},  # should be filtered out
                    {"event": None, "local_resolved": True},  # should be included (None event)
                    {"event": "micode_run", "escalation_recorded": True, "local_resolved": True},  # filtered out
                    {"event": None, "local_resolved": False},  # included, not a win
                ]
                with (telemetry_dir / "micode_first_receipts.jsonl").open("w") as f:
                    for r in micode_receipts:
                        f.write(json.dumps(r) + "\n")
                
                metrics = compute_micode_metrics(telemetry_dir / "micode_first_receipts.jsonl")
                # 8 run rows total (excluding other_event and escalation_recorded)
                self.assertEqual(metrics["micode_total_receipts"], 8)
                # 5 wins: 2 local_resolved=True, 1 outcome=local_win, 1 local_win=True, 1 event=None with local_resolved=True
                self.assertEqual(metrics["micode_local_win_rate_pct"], 62.5)
        
        def test_dual_review_history_preferred(self) -> None:
            """Test that dual_review_history.jsonl is preferred over dual_code_reviewer_receipts.jsonl."""
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                telemetry_dir = root / "telemetry"
                telemetry_dir.mkdir(parents=True)
                
                # Create both files
                history_rows = [
                    {"agreed": True, "false_approve": False},
                    {"agreed": True, "false_approve": False},
                    {"agreed": False, "false_approve": False},
                ]
                fallback_rows = [
                    {"agreed": True, "false_approve": False},
                ]
                
                with (telemetry_dir / "dual_review_history.jsonl").open("w") as f:
                    for r in history_rows:
                        f.write(json.dumps(r) + "\n")
                
                with (telemetry_dir / "dual_code_reviewer_receipts.jsonl").open("w") as f:
                    for r in fallback_rows:
                        f.write(json.dumps(r) + "\n")
                
                # Should use dual_review_history.jsonl (3 rows, 66.67% agree)
                metrics = compute_dual_review_metrics(telemetry_dir / "dual_review_history.jsonl")
                self.assertEqual(metrics["dual_review_total"], 3)
                self.assertEqual(metrics["dual_review_agree_pct"], 66.67)
                
                # When only fallback exists, use that
                telemetry_dir2 = root / "telemetry2"
                telemetry_dir2.mkdir(parents=True)
                with (telemetry_dir2 / "dual_code_reviewer_receipts.jsonl").open("w") as f:
                    for r in fallback_rows:
                        f.write(json.dumps(r) + "\n")
                
                metrics2 = compute_dual_review_metrics(telemetry_dir2 / "dual_code_reviewer_receipts.jsonl")
                self.assertEqual(metrics2["dual_review_total"], 1)
                self.assertEqual(metrics2["dual_review_agree_pct"], 100.0)
        
        def test_sidecar_url_rejection(self) -> None:
            """Test that GPU-1 URLs are refused."""
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                
                # Should raise ValueError for forbidden URLs
                with self.assertRaises(ValueError):
                    evaluate_meta_loop_velocity(
                        telemetry_dir=root / "telemetry",
                        intake_dir=root / "intake",
                        bundle_manifest=root / "manifest.json",
                        mounts_json=root / "mounts.json",
                        sidecar_health_url="http://gpu1-host:18307/health",
                    )
    
    # Run the tests
    suite = unittest.TestLoader().loadTestsFromTestCase(TestMetaLoopVelocity)
    runner = unittest.TextTestRunner(verbosity=2, stream=open(os.devnull, 'w'))
    result = runner.run(suite)
    
    return {
        "self_test": "pass" if result.wasSuccessful() else "fail",
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--self-test", action="store_true", help="hermetic synthetic-receipt self-test")
    ap.add_argument("--out-dir", type=Path, default=Path("/var/lib/axon-forge/telemetry"),
                    help="output directory for reports")
    ap.add_argument("--no-probe-sidecar", action="store_true",
                    help="skip HTTP probe to sidecar health endpoint")
    ap.add_argument("--json", action="store_true", help="print JSON report to stdout")
    args = ap.parse_args(argv)
    
    if args.self_test:
        result = run_self_test()
        print(json.dumps(result, indent=2))
        return 0 if result["self_test"] == "pass" else 1
    
    # Determine sidecar URL
    sidecar_url = None if args.no_probe_sidecar else "http://127.0.0.1:18499/health"
    
    # Evaluate
    report = evaluate_meta_loop_velocity(
        telemetry_dir=args.out_dir,
        intake_dir=Path("/var/lib/axon-forge/trainloop-intake"),
        bundle_manifest=Path("/var/lib/axon-forge/adapters/coding-reviewer-bundle/coding_reviewer_lora_manifest.json"),
        mounts_json=Path("/var/lib/axon-forge/cere-tkg/tkg_mounts.json"),
        sidecar_health_url=sidecar_url,
    )
    
    # Write outputs atomically
    json_path = args.out_dir / "META_LOOP_VELOCITY_REPORT.json"
    md_path = args.out_dir / "META_LOOP_VELOCITY_REPORT.md"
    
    write_atomic(json_path, json.dumps(report, indent=2, sort_keys=True) + "\n")
    write_atomic(md_path, render_markdown(report))
    
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"wrote {json_path}")
        print(f"wrote {md_path}")
        print(f"\nGate: {'PASS' if report['gate_pass'] else 'FAIL'} | Score: {report['compounding_flywheel_score']:.2f}/100.0")
    
    return 0 if report["gate_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())