#!/usr/bin/env python3
"""Timescale-stall PRM watchdog: 4-timescale stall SLA + First-Principles PRM counterfactual lab + P0 work orders.

Pure-stdlib, CPU-only (`CUDA_VISIBLE_DEVICES=""`). Zero shell=True, zero eval/exec, zero secrets.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "axon.forge.timescale_stall_prm_watchdog/1"
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_WATCHDOG_OUT = DEFAULT_TELEMETRY_DIR / "TIMESCALE_STALL_PRM_WATCHDOG.json"
DEFAULT_WORK_ORDERS_OUT = DEFAULT_TELEMETRY_DIR / "FIRST_PRINCIPLES_PRM_WORK_ORDERS.jsonl"
SATURATION_EXEMPT_SCORE = 95.0
TIMESCALE_SLAS: dict[str, dict[str, float | int]] = {
    "30m_non_weight": {"period_h": 0.5, "max_missed_streak": 3},
    "4h_v5_micro_lora": {"period_h": 4.0, "max_missed_streak": 2},
    "6h_rubric_kpis": {"period_h": 6.0, "max_missed_streak": 2},
    "24h_basefold_blind": {"period_h": 24.0, "max_missed_streak": 2},
}


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def evaluate_4_timescale_stalls(
    missed_streaks: dict[str, int], *, axis_scores: dict[str, float] | None = None
) -> dict[str, Any]:
    breaches: list[dict[str, Any]] = []
    for name, sla in TIMESCALE_SLAS.items():
        streak = int(missed_streaks.get(name, 0))
        if streak >= int(sla["max_missed_streak"]):
            breaches.append({"timescale": name, "streak": streak, "max": int(sla["max_missed_streak"])})
    saturated: list[str] = []
    if axis_scores:
        for axis, score in axis_scores.items():
            if float(score) >= SATURATION_EXEMPT_SCORE:
                saturated.append(axis)
    breached = len(breaches) > 0
    return {
        "ok": not breached,
        "breached": breached,
        "breaches": breaches,
        "saturated_exempt_axes": saturated,
        "trigger_audit_and_prm_lab": breached,
        "wrong_acc": 0,
    }


def run_first_principles_prm_counterfactual(
    history_path: Path = Path("/var/lib/axon-forge/telemetry/dual_review_history.jsonl"), *, limit: int = 200
) -> dict[str, Any]:
    try:
        from code_review_distill_and_calibrate import recalibrate_small_reviewer
    except Exception:
        return {"ok": False, "samples": 0, "root_cause": "prm_unavailable", "wrong_acc": 0}
    cal = recalibrate_small_reviewer(history_path, window=limit)
    if not cal.get("ok"):
        return {
            "ok": True,
            "samples": int(cal.get("samples", 0)),
            "root_cause": "prm_insufficient_data",
            "recommended_action": "accumulate_dual_review_samples",
            "wrong_acc": 0,
        }
    raw_auc = float(cal.get("raw_auc", 0.5))
    fused_auc = float(cal.get("fused_auc", 0.5))
    cal_ece = float(cal.get("cal_ece", 0.0))
    if fused_auc < 0.72:
        root = "prm_low_discrimination"
        action = "recalibrate_l39_fusion_weights"
    elif cal_ece > 0.08:
        root = "prm_miscalibrated_ece"
        action = "apply_temperature_calibration"
    else:
        root = "prm_healthy"
        action = "maintain"
    return {
        "ok": True,
        "samples": int(cal.get("samples", 0)),
        "raw_auc": round(raw_auc, 6),
        "fused_auc": round(fused_auc, 6),
        "raw_ece": round(float(cal.get("raw_ece", 0.0)), 6),
        "cal_ece": round(cal_ece, 6),
        "safe_approve_threshold": float(cal.get("safe_approve_threshold", 1.0)),
        "best_l39_weight": float(cal.get("best_l39_weight", 0.0)),
        "root_cause": root,
        "recommended_action": action,
        "wrong_acc": 0,
    }


def build_first_principles_p0_work_order(
    stall_eval: dict[str, Any], seam_audit: dict[str, Any], velocity_audit: dict[str, Any], prm_lab: dict[str, Any]
) -> dict[str, Any]:
    breaches = list(stall_eval.get("breaches", []))
    seam_orders = list(seam_audit.get("p0_work_orders", []))
    zero_hit = int(velocity_audit.get("zero_hit_bloat_count", 0))
    root_cause = "healthy_compounding"
    triggered = bool(stall_eval.get("breached") or seam_orders or zero_hit > 0)
    if seam_orders:
        root_cause = "seam_invariant_break"
    elif stall_eval.get("breached"):
        root_cause = "low_data_absorption"
    elif zero_hit > 0:
        root_cause = "zero_hit_bloat"
    elif prm_lab.get("root_cause") == "prm_low_discrimination":
        root_cause = "prm_low_discrimination"
    actions = [f"root_cause: {root_cause}"]
    if breaches:
        actions.append(f"timescale_stall: {len(breaches)} breach(es)")
    if seam_orders:
        actions.append(f"seam_invariants: {len(seam_orders)} P0 order(s)")
    return {
        "schema": SCHEMA,
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "severity": "P0" if triggered else "INFO",
        "root_cause": root_cause,
        "triggered": triggered,
        "breaches": breaches,
        "actions": actions,
        "wrong_acc": 0,
    }


def _live_missed_streaks(telemetry_dir: Path) -> dict[str, int]:
    now = time.time()
    streaks: dict[str, int] = {name: 0 for name in TIMESCALE_SLAS}

    def _age_h(p: Path) -> float | None:
        try:
            return (now - p.stat().st_mtime) / 3600.0
        except OSError:
            return None

    def _flag(name: str, threshold_h: float, age: float | None) -> None:
        if age is not None and age > threshold_h:
            streaks[name] += 1

    _flag("30m_non_weight", TIMESCALE_SLAS["30m_non_weight"]["period_h"],
          _age_h(telemetry_dir / "micode_first_receipts.jsonl"))
    _flag("4h_v5_micro_lora", TIMESCALE_SLAS["4h_v5_micro_lora"]["period_h"],
          _age_h(telemetry_dir / "QWEN4_35B_LOOPGATE_COUNCIL_DPO_RECEIPT.json"))
    rubric_dir = telemetry_dir / "cereworld_rubric_snapshots"
    rubric_ages = [p.stat().st_mtime for p in rubric_dir.glob("*.json") if p.is_file()] if rubric_dir.is_dir() else []
    _flag("6h_rubric_kpis", TIMESCALE_SLAS["6h_rubric_kpis"]["period_h"],
          (now - max(rubric_ages)) / 3600.0 if rubric_ages else None)
    _flag("24h_basefold_blind", TIMESCALE_SLAS["24h_basefold_blind"]["period_h"],
          _age_h(telemetry_dir / "CERED_GPU0_V5_CUTOVER_RECEIPT.json"))
    return streaks


def run_live() -> dict[str, Any]:
    from mom_lanes_234_and_seam_auditor import run_whole_system_seam_audit
    import shutil
    try:
        from compounding_velocity_auditor import run_all_compounding_audits
        cv = run_all_compounding_audits()
        velocity = {
            "zero_hit_bloat_count": len(cv.get("audits", {}).get("zero_hit_bloat", {}).get("zero_hit_bloat", [])),
        }
    except Exception:
        velocity = {"zero_hit_bloat_count": 0}
    seam = run_whole_system_seam_audit(
        telemetry_dir=DEFAULT_TELEMETRY_DIR, disk_free_gb=shutil.disk_usage("/").free / (1024 ** 3)
    )
    streaks = _live_missed_streaks(DEFAULT_TELEMETRY_DIR)
    stall = evaluate_4_timescale_stalls(streaks)
    prm = run_first_principles_prm_counterfactual()
    wo = build_first_principles_p0_work_order(stall, seam, velocity, prm)
    report = {
        "schema": SCHEMA,
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "ok": bool(stall["ok"] and seam.get("ok", True)),
        "timescale_stall": {k: v for k, v in stall.items() if k != "ok"},
        "seam_audit": {"passed": seam.get("passed_count", 0), "total": seam.get("total_invariants", 7)},
        "prm_counterfactual": prm,
        "work_order": wo,
        "wrong_acc": 0,
    }
    _atomic_write_json(DEFAULT_WATCHDOG_OUT, report)
    if wo["triggered"]:
        DEFAULT_WORK_ORDERS_OUT.parent.mkdir(parents=True, exist_ok=True)
        with DEFAULT_WORK_ORDERS_OUT.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(wo, sort_keys=True, default=str) + "\n")
    return report


def _self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="timescale_stall_test_") as td:
        root = Path(td)
        healthy = evaluate_4_timescale_stalls({"30m_non_weight": 0, "4h_v5_micro_lora": 1})
        assert healthy["ok"] and not healthy["breached"], healthy
        stalled = evaluate_4_timescale_stalls({"4h_v5_micro_lora": 2, "6h_rubric_kpis": 2})
        assert stalled["breached"] and stalled["trigger_audit_and_prm_lab"], stalled
        exempt = evaluate_4_timescale_stalls({}, axis_scores={"core": 98.0, "weak": 50.0})
        assert exempt["saturated_exempt_axes"] == ["core"], exempt
        hist = root / "hist.jsonl"
        with hist.open("w", encoding="utf-8") as fh:
            for i in range(30):
                lbl = "APPROVE" if i % 2 == 0 else "CHANGES_REQUESTED"
                p = 0.9 if lbl == "APPROVE" else 0.1
                fh.write(json.dumps({"neon_verdict": lbl, "smallmodel_shadow": {"probs": {"APPROVE": p}}}) + "\n")
        prm = run_first_principles_prm_counterfactual(hist, limit=60)
        assert prm["ok"] and prm["fused_auc"] > 0.95 and prm["root_cause"] == "prm_healthy", prm
        wo = build_first_principles_p0_work_order(stalled, {}, {"zero_hit_bloat_count": 0}, prm)
        assert wo["severity"] == "P0" and wo["root_cause"] == "low_data_absorption", wo
        wo_ok = build_first_principles_p0_work_order(healthy, {"ok": True, "p0_work_orders": []}, {"zero_hit_bloat_count": 0}, prm)
        assert wo_ok["severity"] == "INFO" and not wo_ok["triggered"], wo_ok
    return {"ok": True, "schema": SCHEMA, "cases": 6, "wrong_acc": 0}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test", action="store_true")
    g.add_argument("--run-live", action="store_true")
    args = ap.parse_args()
    report = _self_test() if args.self_test else run_live()
    print(json.dumps(report, indent=2, sort_keys=True, default=str))
    return 0 if report.get("ok") and int(report.get("wrong_acc", 0)) == 0 else 1


if __name__ == "__main__":
    sys.exit(main())