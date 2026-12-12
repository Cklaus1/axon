#!/usr/bin/env python3
"""CalibrationBench: Epistemic Uncertainty, ECE, Brier Score, and Selective Risk-Coverage.

Replays `dual_review_history.jsonl` (comparing `smallmodel_shadow` predicted APPROVE probabilities
against Neon ground-truth verdicts) PLUS a deterministic calibration math canary:
  - Expected Calibration Error (ECE, 10 bins)
  - Brier Score (mean squared probability error)
  - Risk-Coverage operating point: highest local auto-approve coverage achievable at <= 2% false-approve rate
  - Optimal auto-approve confidence threshold recommendation
"""

from __future__ import annotations

import argparse
import json
import tempfile
import math
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def compute_roc_auc(samples: list[tuple[float, int]]) -> float | None:
    """Exact binary ROC-AUC via Mann-Whitney U statistic."""
    pos = [p for p, y in samples if y == 1]
    neg = [p for p, y in samples if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for ps in pos:
        for ns in neg:
            if ps > ns:
                wins += 1.0
            elif ps == ns:
                wins += 0.5
    return round(wins / float(len(pos) * len(neg)), 4)


def compute_calibration_metrics(samples: list[tuple[float, int]], num_bins: int = 10) -> dict[str, Any]:
    """Compute ECE, Brier score, ROC-AUC, and optimal selective auto-approve threshold for (p_approve, y_true)."""
    n = len(samples)
    if n == 0:
        return {
            "samples": 0,
            "brier_score": None,
            "ece": None,
            "roc_auc": None,
            "max_coverage_at_2pct_risk_pct": None,
            "recommended_approve_threshold": None,
        }

    brier = sum((p - y) ** 2 for p, y in samples) / n
    ece = 0.0
    for b in range(num_bins):
        lo = b / num_bins
        hi = (b + 1) / num_bins
        bucket = [(p, y) for p, y in samples if (lo <= p < hi) or (b == num_bins - 1 and p == 1.0)]
        if not bucket:
            continue
        avg_conf = sum(p for p, _ in bucket) / len(bucket)
        avg_acc = sum(y for _, y in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(avg_acc - avg_conf)

    # Selective risk-coverage sweep for auto-approving when p_approve >= threshold
    best_cov = 0.0
    best_thr: float | None = None
    for step in range(50, 100):
        thr = step / 100.0
        accepted = [(p, y) for p, y in samples if p >= thr]
        if not accepted:
            continue
        false_approves = sum(1 for _, y in accepted if y == 0)
        risk = false_approves / len(accepted)
        cov = len(accepted) / n
        if risk <= 0.02 and cov > best_cov:
            best_cov = cov
            best_thr = round(thr, 2)

    return {
        "samples": n,
        "brier_score": round(brier, 4),
        "ece": round(ece, 4),
        "roc_auc": compute_roc_auc(samples),
        "max_coverage_at_2pct_risk_pct": round(best_cov * 100.0, 2),
        "recommended_approve_threshold": best_thr,
    }


def apply_temperature_scaling(p: float, temperature: float) -> float:
    """Apply temperature scaling to a probability value.

    Clamps p to [1e-6, 1.0 - 1e-6], computes logit, scales by 1/max(T, 1e-3),
    and returns the calibrated sigmoid probability.
    """
    p = max(1e-6, min(1.0 - 1e-6, p))
    logit = math.log(p / (1.0 - p))
    scaled_logit = logit / max(temperature, 1e-3)
    return 1.0 / (1.0 + math.exp(-scaled_logit))


def fit_temperature_scaling(samples: list[tuple[float, int]]) -> dict[str, Any]:
    """Fit a temperature parameter to minimize NLL on samples.

    Returns dict with keys: temperature, pre_ece, post_ece, pre_brier, post_brier,
    roc_auc, samples.
    """
    if not samples:
        return {
            "temperature": 1.0,
            "pre_ece": None,
            "post_ece": None,
            "pre_brier": None,
            "post_brier": None,
            "roc_auc": None,
            "samples": 0,
        }

    # Grid search over temperature values
    best_t = 1.0
    best_nll = float("inf")
    n = len(samples)

    # Deterministic log-spaced grid in [0.25, 8.0]
    import math as m
    t_min, t_max = 0.25, 8.0
    for i in range(60):
        t = t_min * (t_max / t_min) ** (i / 59.0)

        # Compute NLL for this temperature
        nll = 0.0
        for p, y in samples:
            p_clamped = apply_temperature_scaling(p, t)
            p_clamped = max(1e-9, min(1.0 - 1e-9, p_clamped))
            if y == 1:
                nll -= m.log(p_clamped)
            else:
                nll -= m.log(1.0 - p_clamped)

        if nll < best_nll:
            best_nll = nll
            best_t = t

    # Compute metrics before and after calibration
    pre_metrics = compute_calibration_metrics(samples)

    # Apply temperature scaling to all samples
    calibrated_samples = [(apply_temperature_scaling(p, best_t), y) for p, y in samples]
    post_metrics = compute_calibration_metrics(calibrated_samples)

    return {
        "temperature": round(best_t, 4),
        "pre_ece": pre_metrics["ece"],
        "post_ece": post_metrics["ece"],
        "pre_brier": pre_metrics["brier_score"],
        "post_brier": post_metrics["brier_score"],
        "roc_auc": post_metrics["roc_auc"],
        "samples": len(samples),
    }


def run_calibration_canary() -> dict[str, Any]:
    """Verify calibration math cleanly distinguishes well-calibrated vs overconfident predictors."""
    well_calibrated = [(0.9, 1)] * 9 + [(0.9, 0)] + [(0.1, 0)] * 9 + [(0.1, 1)]
    overconfident = [(0.98, 0)] * 10 + [(0.02, 1)] * 10
    good = compute_calibration_metrics(well_calibrated)
    bad = compute_calibration_metrics(overconfident)
    ok = (
        good["ece"] is not None
        and bad["ece"] is not None
        and good["ece"] < 0.05
        and bad["ece"] > 0.85
        and good["brier_score"] < 0.12
        and bad["brier_score"] > 0.9
    )
    return {"pass": ok, "well_calibrated": good, "overconfident": bad}


def extract_live_shadow_samples(history_path: Path) -> list[tuple[float, int]]:
    if not history_path.is_file():
        return []
    out: list[tuple[float, int]] = []
    for ln in history_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
        except Exception:
            continue
        shadow = obj.get("smallmodel_shadow")
        neon_v = str(obj.get("neon_verdict") or "").upper()
        if not isinstance(shadow, dict) or not shadow.get("available"):
            continue
        if neon_v not in ("APPROVE", "CHANGES_REQUESTED"):
            continue
        probs = shadow.get("probs") or {}
        if "APPROVE" not in probs:
            continue
        try:
            p_app = max(0.0, min(1.0, float(probs["APPROVE"])))
        except (TypeError, ValueError):
            continue
        y_true = 1 if neon_v == "APPROVE" else 0
        out.append((p_app, y_true))
    return out


def extract_live_shadow_samples_by_version(
    history_path: Path,
) -> tuple[list[tuple[float, int]], str | None, list[tuple[float, int]]]:
    """Parse dual_review_history.jsonl and return (all_samples, latest_version, latest_version_samples).

    *all_samples* is the full list of valid (p_approve, y_true) pairs.
    *latest_version* is the ``smallmodel_shadow.version`` of the most recent valid
    receipt whose version string is non-empty (or ``None`` if no receipt carries one).
    *latest_version_samples* is the subset of samples produced by that version.
    """
    if not history_path.is_file():
        return [], None, []
    all_samples: list[tuple[float, int]] = []
    latest_version: str | None = None
    entries: list[tuple[float, int, str | None]] = []
    for ln in history_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
        except Exception:
            continue
        shadow = obj.get("smallmodel_shadow")
        neon_v = str(obj.get("neon_verdict") or "").upper()
        if not isinstance(shadow, dict) or not shadow.get("available"):
            continue
        if neon_v not in ("APPROVE", "CHANGES_REQUESTED"):
            continue
        probs = shadow.get("probs") or {}
        if "APPROVE" not in probs:
            continue
        try:
            p_app = max(0.0, min(1.0, float(probs["APPROVE"])))
        except (TypeError, ValueError):
            continue
        y_true = 1 if neon_v == "APPROVE" else 0
        all_samples.append((p_app, y_true))
        ver = shadow.get("version")
        if not (isinstance(ver, str) and ver):
            ver = None
        entries.append((p_app, y_true, ver))

    # Determine the latest non-empty version.
    for _p, _y, ver in entries:
        if ver is not None:
            latest_version = ver

    if latest_version is not None:
        latest_version_samples = [(p, y) for p, y, v in entries if v == latest_version]
    else:
        latest_version_samples = []

    return all_samples, latest_version, latest_version_samples


def run_calibration_bench(
    *,
    history_path: Path = DEFAULT_TELEMETRY_DIR / "dual_review_history.jsonl",
    out_dir: Path | None = None,
) -> dict[str, Any]:
    canary = run_calibration_canary()
    all_samples, latest_version, latest_samples = extract_live_shadow_samples_by_version(history_path)
    live_samples = all_samples
    live_metrics = compute_calibration_metrics(live_samples)
    active_metrics = compute_calibration_metrics(latest_samples)
    gate_pass = bool(canary["pass"])
    report = {
        "schema": "axon.calibration_bench.report/1",
        "ts_et": _now_et(),
        "canary": canary,
        "live_smallmodel_shadow": {
            "present": len(live_samples) > 0,
            **live_metrics,
        },
        "active_version_smallmodel_shadow": {
            "present": len(latest_samples) > 0,
            "version": latest_version,
            **active_metrics,
        },
        "temperature_calibration": fit_temperature_scaling(latest_samples) if latest_samples else None,
        "gate_pass": gate_pass,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "CALIBRATION_BENCH_REPORT.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (out_dir / "CALIBRATION_BENCH_REPORT.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def render_markdown(report: dict[str, Any]) -> str:
    live = report["live_smallmodel_shadow"]
    lines = [
        "# CalibrationBench Report",
        "",
        f"- **Updated (ET):** `{report['ts_et']}`",
        f"- **Calibration Math Canary:** `{'PASS' if report['canary']['pass'] else 'FAIL'}`",
        f"- **Live SmallModel Shadow:** samples=`{live['samples']}` ECE=`{live['ece']}` Brier=`{live['brier_score']}` AUC=`{live.get('roc_auc')}` max_cov@<=2%risk=`{live['max_coverage_at_2pct_risk_pct']}%` thr=`{live['recommended_approve_threshold']}`",
    ]
    av = report.get("active_version_smallmodel_shadow")
    if av and av.get("present"):
        lines.append(
            f"- **Active Version SmallModel Shadow:** version=`{av['version']}` samples=`{av['samples']}` ECE=`{av['ece']}` Brier=`{av['brier_score']}` AUC=`{av.get('roc_auc')}` max_cov@<=2%risk=`{av['max_coverage_at_2pct_risk_pct']}%` thr=`{av['recommended_approve_threshold']}`"
        )
    lines.append("")
    return "\n".join(lines)


def _selftest() -> int:
    import sys
    import unittest

    class TestCalibrationBench(unittest.TestCase):
        def test_mixed_versions_separate_cleanly(self) -> None:
            with tempfile.TemporaryDirectory() as td:
                hist = Path(td) / "dual_review_history.jsonl"
                rows = [
                    {"smallmodel_shadow": {"available": True, "probs": {"APPROVE": 0.8}, "version": "v1"}, "neon_verdict": "APPROVE"},
                    {"smallmodel_shadow": {"available": True, "probs": {"APPROVE": 0.3}, "version": "v1"}, "neon_verdict": "CHANGES_REQUESTED"},
                    {"smallmodel_shadow": {"available": True, "probs": {"APPROVE": 0.9}, "version": "v2"}, "neon_verdict": "APPROVE"},
                    {"smallmodel_shadow": {"available": True, "probs": {"APPROVE": 0.7}, "version": "v2"}, "neon_verdict": "APPROVE"},
                    {"smallmodel_shadow": {"available": True, "probs": {"APPROVE": 0.6}, "version": ""}, "neon_verdict": "APPROVE"},
                ]
                hist.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
                all_s, latest_ver, latest_s = extract_live_shadow_samples_by_version(hist)
                self.assertEqual(len(all_s), 5)
                self.assertEqual(latest_ver, "v2")
                self.assertEqual(len(latest_s), 2)
                self.assertEqual(latest_s, [(0.9, 1), (0.7, 1)])

        def test_no_version_returns_none(self) -> None:
            with tempfile.TemporaryDirectory() as td:
                hist = Path(td) / "dual_review_history.jsonl"
                rows = [
                    {"smallmodel_shadow": {"available": True, "probs": {"APPROVE": 0.8}}, "neon_verdict": "APPROVE"},
                    {"smallmodel_shadow": {"available": True, "probs": {"APPROVE": 0.3}}, "neon_verdict": "CHANGES_REQUESTED"},
                ]
                hist.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
                all_s, latest_ver, latest_s = extract_live_shadow_samples_by_version(hist)
                self.assertEqual(len(all_s), 2)
                self.assertIsNone(latest_ver)
                self.assertEqual(latest_s, [])

        def test_missing_file_returns_empty(self) -> None:
            all_s, latest_ver, latest_s = extract_live_shadow_samples_by_version(Path("/nonexistent/path.jsonl"))
            self.assertEqual(all_s, [])
            self.assertIsNone(latest_ver)
            self.assertEqual(latest_s, [])

        def test_run_calibration_bench_includes_active_version(self) -> None:
            with tempfile.TemporaryDirectory() as td:
                hist = Path(td) / "dual_review_history.jsonl"
                rows = [
                    {"smallmodel_shadow": {"available": True, "probs": {"APPROVE": 0.9}, "version": "v2"}, "neon_verdict": "APPROVE"},
                    {"smallmodel_shadow": {"available": True, "probs": {"APPROVE": 0.1}, "version": "v2"}, "neon_verdict": "CHANGES_REQUESTED"},
                ]
                hist.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
                report = run_calibration_bench(history_path=hist)
                av = report["active_version_smallmodel_shadow"]
                self.assertTrue(av["present"])
                self.assertEqual(av["version"], "v2")
                self.assertEqual(av["samples"], 2)
                md = render_markdown(report)
                self.assertIn("Active Version SmallModel Shadow", md)
                self.assertIn("v2", md)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestCalibrationBench)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if res.wasSuccessful() else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CalibrationBench: epistemic calibration and risk-coverage benchmark")
    ap.add_argument("--history", type=Path, default=DEFAULT_TELEMETRY_DIR / "dual_review_history.jsonl")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--selftest", action="store_true", help="Run hermetic unit tests")
    args = ap.parse_args(argv)
    if args.selftest:
        return _selftest()
    rep = run_calibration_bench(history_path=args.history, out_dir=args.out_dir)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(render_markdown(rep))
    return 0 if rep["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
