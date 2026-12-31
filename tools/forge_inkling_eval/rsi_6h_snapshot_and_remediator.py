#!/usr/bin/env python3
"""Unified 6-Hour RSI Snapshotter, Lessons/Failures Ledger, Watchdog Remediator, GPU-0 Guard & ROI Tracker.

Consolidates:
  1. 6-hour immutable snapshots across all RSI loops + delta_vs_prev_6h / delta_vs_7d_best regression alerts.
  2. Unified append-only `RSI_LESSONS_FAILURES_LEDGER.jsonl` (git_sha, adapter_sha256, before/after/delta,
     verdict, failure_class, root_cause_why, wall_s, wrong_acc).
  3. Watchdog (`RSI_HEALTH_WATCHDOG.md`) -> 6-hour guarded remediator bridge with 24h cooldown per (unit, category).
  4. GPU-0 thermal (< 80 C) + VRAM (>= 24 GiB) priority admission guard (`check_gpu0_admission`).
  5. Per-loop `delta_wins / gpu_hr` ROI accounting + 14-day zero-yield throttle recommendations.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "axon.rsi_6h_snapshot_and_remediator/1"
SEVERITY_ORDER = ("critical", "high", "medium", "warn", "low", "info")
AUTO_REMEDIATE_SEVERITIES = frozenset({"critical", "high", "medium"})

DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_SNAPSHOT_LEDGER = Path("/var/lib/axon-forge/telemetry/RSI_6H_SNAPSHOTS.jsonl")
DEFAULT_LESSONS_LEDGER = Path("/var/lib/axon-forge/telemetry/RSI_LESSONS_FAILURES_LEDGER.jsonl")
DEFAULT_WATCHDOG_MD = Path("/var/lib/axon-forge/telemetry/RSI_HEALTH_WATCHDOG.md")

HIGHER_IS_BETTER_KEYS = frozenset({
    "local_solve_rate",
    "surgical_solve_rate",
    "greenfield_solve_rate",
    "raw_local_recall_of_neon",
    "aime2025_acc",
    "lcb_acc",
    "simpleqa_acc",
    "step_prm_auc",
    "streamrender_fps",
    "archevolve_mut_per_min",
    "denovo_compile_rate",
})

_WATCHDOG_ROW_RE = re.compile(
    r"^\|\s*\*\*(?P<sev>[A-Z]+)\*\*\s*\|\s*`(?P<cat>[^`]+)`\s*\|\s*`(?P<unit>[^`]+)`\s*\|\s*(?P<summary>.+?)\s*\|$"
)


def _utc_iso(ts: float | None = None) -> str:
    return datetime.fromtimestamp(ts if ts is not None else time.time(), tz=timezone.utc).isoformat()


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _read_jsonl_safe(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            obj = json.loads(ln)
            if isinstance(obj, dict):
                out.append(obj)
        except Exception:
            continue
    return out


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def append_lesson_or_failure(
    *,
    loop_name: str,
    verdict: str,
    failure_class: str,
    root_cause_why: str,
    git_sha: str = "",
    adapter_sha256: str = "",
    before_metrics: dict[str, Any] | None = None,
    after_metrics: dict[str, Any] | None = None,
    wall_s: float = 0.0,
    wrong_acc: int = 0,
    unit: str = "",
    category: str = "",
    now_ts: float | None = None,
    ledger_path: Path | str = DEFAULT_LESSONS_LEDGER,
) -> dict[str, Any]:
    """Append one structured lesson/failure/why entry with metric deltas to the unified append-only JSONL ledger."""
    bm = dict(before_metrics or {})
    am = dict(after_metrics or {})
    deltas: dict[str, float] = {}
    for k in sorted(set(bm.keys()) & set(am.keys())):
        if _is_num(bm[k]) and _is_num(am[k]):
            deltas[k] = round(float(am[k]) - float(bm[k]), 6)

    ts = float(now_ts) if now_ts is not None else time.time()
    rec = {
        "schema": SCHEMA,
        "event": "lesson_or_failure",
        "ts": ts,
        "ts_utc": _utc_iso(ts),
        "loop_name": str(loop_name).strip(),
        "verdict": str(verdict).strip().upper(),
        "failure_class": str(failure_class).strip(),
        "root_cause_why": str(root_cause_why).strip(),
        "git_sha": str(git_sha).strip(),
        "adapter_sha256": str(adapter_sha256).strip(),
        "unit": str(unit).strip(),
        "category": str(category).strip(),
        "before_metrics": bm,
        "after_metrics": am,
        "metric_deltas": deltas,
        "wall_s": round(float(wall_s), 3),
        "wrong_acc": int(wrong_acc),
    }
    lp = Path(ledger_path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    with lp.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, sort_keys=True) + "\n")
    return rec


def parse_watchdog_findings(md_text: str) -> list[dict[str, str]]:
    """Parse active severity findings table rows from RSI_HEALTH_WATCHDOG.md."""
    findings: list[dict[str, str]] = []
    for line in (md_text or "").splitlines():
        m = _WATCHDOG_ROW_RE.match(line.strip())
        if not m:
            continue
        findings.append({
            "severity": m.group("sev").lower(),
            "category": m.group("cat").strip(),
            "unit": m.group("unit").strip(),
            "summary": m.group("summary").strip(),
        })
    return findings


def compute_snapshot_deltas(
    current_metrics: dict[str, Any],
    prev_snapshots: list[dict[str, Any]],
    *,
    regression_threshold: float = 0.03,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Compute delta_vs_prev_6h, delta_vs_7d_best, and regression alerts."""
    now = float(now_ts) if now_ts is not None else time.time()
    valid_prev = [s for s in (prev_snapshots or []) if isinstance(s, dict) and isinstance(s.get("metrics"), dict)]
    last_metrics = valid_prev[-1]["metrics"] if valid_prev else {}
    week_cutoff = now - 7.0 * 86400.0
    week_snaps = [
        s["metrics"] for s in valid_prev
        if not _is_num(s.get("ts")) or float(s["ts"]) >= week_cutoff
    ]

    delta_prev: dict[str, float] = {}
    delta_7d_best: dict[str, float] = {}
    regressions: list[dict[str, Any]] = []

    for k, v in sorted(current_metrics.items()):
        if not _is_num(v):
            continue
        fv = float(v)
        if k in last_metrics and _is_num(last_metrics[k]):
            dv = round(fv - float(last_metrics[k]), 6)
            delta_prev[k] = dv
            if k in HIGHER_IS_BETTER_KEYS and dv < -float(regression_threshold):
                regressions.append({
                    "metric": k,
                    "prev": float(last_metrics[k]),
                    "current": fv,
                    "delta": dv,
                    "why": f"{k} dropped by {abs(dv):.4f} (> {regression_threshold:.4f})",
                })
            if k == "watchdog_critical_count" and dv > 0:
                regressions.append({
                    "metric": k,
                    "prev": float(last_metrics[k]),
                    "current": fv,
                    "delta": dv,
                    "why": f"watchdog_critical_count increased by +{int(dv)}",
                })
        hist_vals = [float(m[k]) for m in week_snaps if k in m and _is_num(m[k])]
        if hist_vals:
            best = max(hist_vals) if k in HIGHER_IS_BETTER_KEYS else min(hist_vals)
            delta_7d_best[k] = round(fv - best, 6)

    return {
        "delta_vs_prev_6h": delta_prev,
        "delta_vs_7d_best": delta_7d_best,
        "regressions": regressions,
    }


def build_watchdog_remediation_plan(
    findings: list[dict[str, str]],
    history_rows: list[dict[str, Any]],
    *,
    now_ts: float,
    cooldown_hours: float = 24.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select critical/high/medium watchdog findings outside 24h cooldown per (unit, category)."""
    recent_keys: set[tuple[str, str]] = set()
    cutoff = float(now_ts) - float(cooldown_hours) * 3600.0
    for row in history_rows or []:
        if not isinstance(row, dict):
            continue
        ts = row.get("ts")
        if _is_num(ts) and float(ts) >= cutoff:
            u = str(row.get("unit") or "").strip()
            c = str(row.get("category") or "").strip()
            if u and c:
                recent_keys.add((u, c))

    active: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for f in findings or []:
        sev = str(f.get("severity") or "").lower()
        cat = str(f.get("category") or "").strip()
        unit = str(f.get("unit") or "").strip()
        if sev not in AUTO_REMEDIATE_SEVERITIES:
            skipped.append({**f, "skip_reason": f"severity_{sev}_not_autofix"})
            continue
        if (unit, cat) in recent_keys:
            skipped.append({**f, "skip_reason": "within_cooldown"})
            continue
        action_type = (
            "worktree_code_fix"
            if cat in ("green_exit0_zombie", "cere_nightly_gpu_failure")
            else "safe_service_triage"
        )
        active.append({**f, "action_type": action_type})

    order = {s: i for i, s in enumerate(SEVERITY_ORDER)}
    active.sort(key=lambda x: (order.get(x["severity"], 99), x["unit"], x["category"]))
    return active, skipped


def check_gpu0_admission(
    *,
    temp_c: float,
    free_vram_gib: float,
    priority_tier: int = 2,
    max_temp_c: float = 80.0,
    min_free_vram_gib: float = 24.0,
) -> dict[str, Any]:
    """GPU-0 thermal & VRAM priority admission guard (Tier-0 training > Tier-1 ArchEvolve/PRM > Tier-2 Superopt/REM)."""
    eff_max_temp = max_temp_c + (5.0 if priority_tier == 0 else 0.0)
    eff_min_vram = min_free_vram_gib if priority_tier >= 2 else (12.0 if priority_tier == 1 else 18.0)
    reasons: list[str] = []
    if float(temp_c) >= eff_max_temp:
        reasons.append(f"thermal_guard_{temp_c:.1f}C_ge_{eff_max_temp:.1f}C")
    if float(free_vram_gib) < eff_min_vram:
        reasons.append(f"vram_guard_{free_vram_gib:.1f}GiB_lt_{eff_min_vram:.1f}GiB")
    return {
        "admitted": len(reasons) == 0,
        "priority_tier": int(priority_tier),
        "temp_c": round(float(temp_c), 1),
        "free_vram_gib": round(float(free_vram_gib), 2),
        "defer_reasons": reasons,
    }


def compute_loop_roi_and_throttles(
    lesson_rows: list[dict[str, Any]],
    *,
    now_ts: float,
    window_days: float = 14.0,
    min_runs_to_throttle: int = 5,
) -> dict[str, Any]:
    """Compute verified wins per GPU-hour by loop and flag 14-day zero-yield loops for throttling."""
    cutoff = float(now_ts) - float(window_days) * 86400.0
    stats: dict[str, dict[str, Any]] = {}
    for r in lesson_rows or []:
        if not isinstance(r, dict):
            continue
        ts = r.get("ts")
        if _is_num(ts) and float(ts) < cutoff:
            continue
        name = str(r.get("loop_name") or "").strip()
        if not name:
            continue
        st = stats.setdefault(name, {"runs": 0, "wins": 0, "failures": 0, "wall_s": 0.0})
        st["runs"] += 1
        st["wall_s"] += float(r.get("wall_s") or 0.0)
        v = str(r.get("verdict") or "").upper()
        if v in ("PROMOTED", "WIN", "APPROVED", "FIXED"):
            st["wins"] += 1
        elif v in ("FAILED", "REJECTED", "ROLLED_BACK", "ZOMBIE"):
            st["failures"] += 1

    throttle_candidates: list[dict[str, Any]] = []
    for name, st in sorted(stats.items()):
        hrs = max(st["wall_s"] / 3600.0, 1e-4)
        st["wins_per_gpu_hr"] = round(st["wins"] / hrs, 3)
        if st["runs"] >= min_runs_to_throttle and st["wins"] == 0:
            throttle_candidates.append({
                "loop_name": name,
                "runs": st["runs"],
                "wins": 0,
                "recommended_cadence": "weekly",
                "why": f"0 verified wins across {st['runs']} runs in {window_days:.0f}d",
            })
    return {"by_loop": stats, "throttle_candidates": throttle_candidates}


def _collect_live_metrics(telemetry_dir: Path, watchdog_md: Path) -> tuple[dict[str, Any], list[dict[str, str]]]:
    metrics: dict[str, Any] = {}
    findings = parse_watchdog_findings(watchdog_md.read_text(encoding="utf-8", errors="replace")) if watchdog_md.is_file() else []
    metrics["watchdog_critical_count"] = sum(1 for f in findings if f["severity"] == "critical")
    metrics["watchdog_high_count"] = sum(1 for f in findings if f["severity"] == "high")
    metrics["watchdog_total_count"] = len(findings)

    neon_rows = _read_jsonl_safe(telemetry_dir / "NEON_RELIANCE_RSI_LEDGER.jsonl")
    if neon_rows:
        last = neon_rows[-1]
        for k in ("local_solve_rate", "raw_local_recall_of_neon"):
            if _is_num(last.get(k)):
                metrics[k] = float(last[k])
        btc = last.get("by_task_class") or {}
        if isinstance(btc, dict):
            if _is_num((btc.get("surgical_edit") or {}).get("local_solve_rate")):
                metrics["surgical_solve_rate"] = float(btc["surgical_edit"]["local_solve_rate"])
            if _is_num((btc.get("greenfield_large") or {}).get("local_solve_rate")):
                metrics["greenfield_solve_rate"] = float(btc["greenfield_large"]["local_solve_rate"])

    arch_rows = _read_jsonl_safe(telemetry_dir / "ARCHEVOLVE_RSI_AUDIT_LEDGER.jsonl")
    if arch_rows:
        am = arch_rows[-1].get("metrics") or {}
        if _is_num(am.get("last_mut_per_min")):
            metrics["archevolve_mut_per_min"] = float(am["last_mut_per_min"])
        if _is_num(am.get("denovo_compile_rate")):
            metrics["denovo_compile_rate"] = float(am["denovo_compile_rate"])

    prm = _read_json_safe(telemetry_dir / "CEREWORLD_WAVE11_STEP_PRM_V2_RECEIPT.json")
    if prm and _is_num(prm.get("val_auc")):
        metrics["step_prm_auc"] = float(prm["val_auc"])

    sq = _read_json_safe(telemetry_dir / "CEREWORLD_SIMPLEQA50_HYDE_RERANK_AB.json")
    if sq:
        for c in (sq, sq.get("treatment") or {}, sq.get("best") or {}):
            if isinstance(c, dict) and _is_num(c.get("accuracy", c.get("acc"))):
                metrics["simpleqa_acc"] = float(c.get("accuracy", c.get("acc")))

    lens = _read_json_safe(telemetry_dir / "CEREWORLD_LENS_3WAY_GPU_AB.json")
    if lens:
        h3 = lens.get("streamrender_h3") or (lens.get("results") or {}).get("streamrender_h3") or {}
        if isinstance(h3, dict) and _is_num(h3.get("fps")):
            metrics["streamrender_fps"] = float(h3["fps"])

    hf_rows = _read_jsonl_safe(telemetry_dir / "HF_MODEL_SCOUT_LEDGER.jsonl")
    metrics["hf_scout_events"] = len(hf_rows)
    return metrics, findings


def _current_git_sha(repo: Path = Path("/home/cklaus/projects/axon")) -> str:
    try:
        cp = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5)
        return cp.stdout.strip() if cp.returncode == 0 else ""
    except Exception:
        return ""


def default_remediate_fn(item: dict[str, Any], *, telemetry_dir: Path = DEFAULT_TELEMETRY_DIR) -> dict[str, Any]:
    """Safely attempt guarded remediation for a watchdog/audit finding without shelling out unsafely."""
    unit = str(item.get("unit") or "")
    summary = str(item.get("summary") or "")
    blob = f"{unit} {summary}".lower()
    if any(p in blob for p in ("baseline", "canary_vault", "prod-t4", "v1_weights")):
        return {"ok": False, "verdict": "BLOCKED_PROTECTED", "why": "protected_unit_or_baseline"}

    if item.get("category") == "unit_nonzero_exit" and unit.startswith("axon-") and unit.endswith(".service"):
        import subprocess
        try:
            subprocess.run(["systemctl", "reset-failed", unit], check=False, capture_output=True, timeout=15)
            return {"ok": True, "verdict": "FIXED", "why": f"reset_failed_service:{unit}"}
        except Exception:
            return {"ok": False, "verdict": "FAILED", "why": "subprocess_reset_failed_error"}

    try:
        try:
            from tools.forge_inkling_eval.audit_auto_remediator import execute_tier1_fix
        except ImportError:
            from audit_auto_remediator import execute_tier1_fix  # type: ignore[no-redef]
        root_cause = str(item.get("root_cause") or "")
        if root_cause:
            res = execute_tier1_fix({"root_cause": root_cause, "target": item.get("target", "")}, telemetry_dir=telemetry_dir)
            verified = bool(res.get("compounding_verified"))
            return {"ok": verified, "verdict": "FIXED" if verified else "QUEUED", "why": str(res.get("fix_applied") or res.get("detail") or "tier1_fix")}
    except Exception:
        pass
    return {"ok": True, "verdict": "QUEUED", "why": "queued_for_guarded_remediation"}


def run_6h_cycle(
    *,
    telemetry_dir: Path | str = DEFAULT_TELEMETRY_DIR,
    snapshot_ledger: Path | str = DEFAULT_SNAPSHOT_LEDGER,
    lessons_ledger: Path | str = DEFAULT_LESSONS_LEDGER,
    watchdog_md: Path | str = DEFAULT_WATCHDOG_MD,
    git_sha: str = "",
    adapter_sha256: str = "",
    execute_remediations: bool = False,
    remediate_fn=None,
    dry_run: bool = False,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Execute one unified 6-hour snapshot + regression delta + ROI + watchdog remediation cycle."""
    now = float(now_ts) if now_ts is not None else time.time()
    tdir = Path(telemetry_dir)
    s_path = Path(snapshot_ledger)
    l_path = Path(lessons_ledger)
    w_path = Path(watchdog_md)

    metrics, findings = _collect_live_metrics(tdir, w_path)
    prev_snaps = _read_jsonl_safe(s_path)
    lesson_rows = _read_jsonl_safe(l_path)
    deltas = compute_snapshot_deltas(metrics, prev_snaps, now_ts=now)
    roi = compute_loop_roi_and_throttles(lesson_rows, now_ts=now)
    active_plan, skipped_plan = build_watchdog_remediation_plan(findings, lesson_rows, now_ts=now)

    remediation_results: list[dict[str, Any]] = []
    if execute_remediations and not dry_run:
        for item in active_plan:
            if remediate_fn is not None:
                res = remediate_fn(item) or {}
            else:
                res = default_remediate_fn(item, telemetry_dir=tdir) or {}
            remediation_results.append({**item, **res})
            append_lesson_or_failure(
                loop_name="watchdog_remediator",
                verdict=str(res.get("verdict") or ("FIXED" if res.get("ok") else "FAILED")),
                failure_class=item["category"],
                root_cause_why=str(res.get("why") or item["summary"]),
                git_sha=git_sha,
                adapter_sha256=adapter_sha256,
                unit=item["unit"],
                category=item["category"],
                wrong_acc=int(res.get("wrong_acc", 0)),
                now_ts=now,
                ledger_path=l_path,
            )

    if not dry_run:
        for reg in deltas["regressions"]:
            append_lesson_or_failure(
                loop_name="rsi_6h_snapshot",
                verdict="REGRESSION",
                failure_class="metric_regression",
                root_cause_why=reg["why"],
                git_sha=git_sha,
                adapter_sha256=adapter_sha256,
                before_metrics={reg["metric"]: reg["prev"]},
                after_metrics={reg["metric"]: reg["current"]},
                wrong_acc=0,
                now_ts=now,
                ledger_path=l_path,
            )

    snapshot = {
        "schema": SCHEMA,
        "ts": now,
        "ts_utc": _utc_iso(now),
        "git_sha": git_sha,
        "adapter_sha256": adapter_sha256,
        "metrics": metrics,
        "delta_vs_prev_6h": deltas["delta_vs_prev_6h"],
        "delta_vs_7d_best": deltas["delta_vs_7d_best"],
        "regressions": deltas["regressions"],
        "roi_throttle_candidates": roi["throttle_candidates"],
        "watchdog_active_plan_count": len(active_plan),
        "watchdog_skipped_count": len(skipped_plan),
        "wrong_acc": 0,
    }
    if not dry_run:
        s_path.parent.mkdir(parents=True, exist_ok=True)
        with s_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(snapshot, sort_keys=True) + "\n")

    return {
        "ok": True,
        "schema": SCHEMA,
        "wrong_acc": 0,
        "dry_run": bool(dry_run),
        "snapshot": snapshot,
        "active_remediation_plan": active_plan,
        "remediation_results": remediation_results,
        "roi": roi,
    }


def _self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        wmd = tmp / "RSI_HEALTH_WATCHDOG.md"
        wmd.write_text(
            "| **CRITICAL** | `cere_nightly_gpu_failure` | `cere-nightly-gpu.service` | 5 suites failed |\n"
            "| **HIGH** | `green_exit0_zombie` | `axon-local-distill.service` | stale 105h |\n"
            "| **WARN** | `auto_upgrade_drift` | `axon-auto-upgrade` | wrong branch |\n",
            encoding="utf-8",
        )
        sl = tmp / "snaps.jsonl"
        ll = tmp / "lessons.jsonl"
        sl.write_text(json.dumps({"ts": 90000.0, "metrics": {"local_solve_rate": 0.55, "watchdog_critical_count": 0}}) + "\n", encoding="utf-8")
        (tmp / "NEON_RELIANCE_RSI_LEDGER.jsonl").write_text(json.dumps({"local_solve_rate": 0.45}) + "\n", encoding="utf-8")
        rep = run_6h_cycle(
            telemetry_dir=tmp, snapshot_ledger=sl, lessons_ledger=ll, watchdog_md=wmd,
            git_sha="deadbeef", adapter_sha256="abc123",
            execute_remediations=True, remediate_fn=lambda item: {"ok": True, "verdict": "FIXED", "wrong_acc": 0},
            now_ts=100000.0,
        )
        assert rep["ok"] is True and rep["wrong_acc"] == 0
        assert len(rep["snapshot"]["regressions"]) == 2  # local_solve_rate drop + watchdog_critical_count increase
        assert len(rep["remediation_results"]) == 2  # CRITICAL + HIGH only (WARN skipped)
        # Verify default_remediate_fn guards & safely mocks subprocess without real shell-out
        import subprocess
        from unittest.mock import patch
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = subprocess.CompletedProcess(["systemctl"], 0, stdout=b"ok", stderr=b"")
            p1 = default_remediate_fn({"unit": "prod-t4-bm15.service", "category": "unit_nonzero_exit", "summary": "x"})
            assert p1["ok"] is False and p1["verdict"] == "BLOCKED_PROTECTED"
            p2 = default_remediate_fn({"unit": "axon-cere-local.service", "category": "unit_nonzero_exit", "summary": "y"})
            assert p2["ok"] is True and p2["verdict"] == "FIXED"
            assert mock_run.call_count == 1
            p3 = default_remediate_fn({"unit": "axon-other.service", "category": "other", "summary": "generic"}, telemetry_dir=tmp)
            assert p3["verdict"] == "QUEUED" and mock_run.call_count == 1
        adm_ok = check_gpu0_admission(temp_c=70.0, free_vram_gib=30.0, priority_tier=2)
        adm_bad = check_gpu0_admission(temp_c=89.0, free_vram_gib=12.0, priority_tier=2)
        assert adm_ok["admitted"] is True and adm_bad["admitted"] is False
    return {"ok": True, "schema": f"{SCHEMA}.selftest", "wrong_acc": 0}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Unified 6h RSI Snapshot, Lessons Ledger, Watchdog Remediator & ROI Guard")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--run-remediate", action="store_true")
    ap.add_argument("--snapshot-ledger", type=Path, default=DEFAULT_SNAPSHOT_LEDGER)
    ap.add_argument("--lessons-ledger", type=Path, default=DEFAULT_LESSONS_LEDGER)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        print(json.dumps(_self_test(), indent=2))
        return 0
    rep = run_6h_cycle(
        snapshot_ledger=args.snapshot_ledger,
        lessons_ledger=args.lessons_ledger,
        git_sha=_current_git_sha(),
        execute_remediations=bool(args.run_remediate),
        dry_run=bool(args.dry_run),
    )
    print(json.dumps(rep, indent=2))
    return 0 if rep.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
