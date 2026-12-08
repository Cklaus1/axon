#!/usr/bin/env python3
"""ConvergenceBench: Multi-Snapshot Compounding Velocity vs. Oscillation & Regression Debt.

Pure read-only audit of RSI trajectory health:
  1. Multi-snapshot compounding slope across `rsi_north_star_history.jsonl` (CompileBench, HarnessBench, TrainBench).
  2. Oscillation & revert-churn ratio over the last 7 days in tracked git repos (catches A->B->A busywork loops).
  3. Deterministic compounding-vs-oscillation detector canary (proves sign-flip oscillation is flagged).
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_AXON_REPO = Path("/home/cklaus/projects/axon")


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def compute_series_dynamics(series: list[float]) -> dict[str, Any]:
    """Compute OLS slope, net gain, and sign-flip oscillation ratio for a KPI trajectory."""
    n = len(series)
    if n < 2:
        return {"points": n, "slope_per_step": 0.0, "net_delta": 0.0, "oscillation_ratio": 0.0}
    mx = (n - 1) / 2.0
    my = sum(series) / n
    num = sum((i - mx) * (y - my) for i, y in enumerate(series))
    den = sum((i - mx) ** 2 for i in range(n))
    slope = round(num / den, 6) if den > 0 else 0.0
    net_delta = round(series[-1] - series[0], 4)

    # Count direction reversals across non-zero deltas
    signs: list[int] = []
    for a, b in zip(series, series[1:]):
        diff = b - a
        if abs(diff) > 1e-9:
            signs.append(1 if diff > 0 else -1)
    flips = sum(1 for a, b in zip(signs, signs[1:]) if a != b)
    osc = round(flips / max(1, len(signs) - 1), 4) if len(signs) >= 2 else 0.0
    return {
        "points": n,
        "slope_per_step": slope,
        "net_delta": net_delta,
        "oscillation_ratio": osc,
    }


def audit_north_star_history(history_path: Path) -> dict[str, Any]:
    if not history_path.is_file():
        return {"present": False, "snapshots": 0, "series": {}}
    cb_vals: list[float] = []
    hb_vals: list[float] = []
    tb_vals: list[float] = []
    rows = 0
    for ln in history_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
        except Exception:
            continue
        k = obj.get("kpis") or {}
        rows += 1
        cb = (k.get("compilebench") or {}).get("geomean_speedup_vs_ref")
        hb = (k.get("harnessbench") or {}).get("pass_at_1")
        tb = (k.get("trainbench_training_speedup") or {}).get("training_speedup_kpi")
        if isinstance(cb, (int, float)):
            cb_vals.append(float(cb))
        if isinstance(hb, (int, float)):
            hb_vals.append(float(hb))
        if isinstance(tb, (int, float)):
            tb_vals.append(float(tb))

    series = {
        "compilebench_geomean": compute_series_dynamics(cb_vals),
        "harnessbench_pass_at_1": compute_series_dynamics(hb_vals),
        "trainbench_speedup": compute_series_dynamics(tb_vals),
    }
    compounding_kpis = sum(1 for s in series.values() if s["points"] >= 2 and s["net_delta"] >= 0.0)
    tracked_kpis = sum(1 for s in series.values() if s["points"] >= 2)
    compounding_pct = round((compounding_kpis / tracked_kpis) * 100.0, 2) if tracked_kpis else 100.0
    return {
        "present": rows > 0,
        "snapshots": rows,
        "compounding_kpis": compounding_kpis,
        "tracked_kpis": tracked_kpis,
        "non_regressing_kpi_pct": compounding_pct,
        "series": series,
    }


def audit_git_revert_churn(repo: Path, since: str = "7 days ago") -> dict[str, Any]:
    if not (repo / ".git").exists():
        return {"present": False, "commits_7d": 0, "reverts_7d": 0, "revert_rate_pct": 0.0}
    res = subprocess.run(
        ["git", "-C", str(repo), "log", f"--since={since}", "--pretty=format:%s"],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return {"present": False, "commits_7d": 0, "reverts_7d": 0, "revert_rate_pct": 0.0}
    subjects = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    total = len(subjects)
    reverts = sum(1 for s in subjects if s.lower().startswith("revert ") or "rollback" in s.lower())
    rate = round((reverts / total) * 100.0, 2) if total else 0.0
    return {
        "present": True,
        "repo": repo.name,
        "commits_7d": total,
        "reverts_7d": reverts,
        "revert_rate_pct": rate,
    }


def run_convergence_canary() -> dict[str, Any]:
    compounding = compute_series_dynamics([1.0, 1.2, 1.45, 1.75, 2.1, 2.5])
    oscillating = compute_series_dynamics([1.0, 2.0, 1.0, 2.0, 1.0, 2.0])
    ok = (
        compounding["slope_per_step"] > 0.25
        and compounding["oscillation_ratio"] == 0.0
        and oscillating["oscillation_ratio"] >= 0.9
    )
    return {"pass": ok, "compounding": compounding, "oscillating": oscillating}


def run_convergence_bench(
    *,
    history_path: Path = DEFAULT_TELEMETRY_DIR / "rsi_north_star_history.jsonl",
    repo: Path = DEFAULT_AXON_REPO,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    canary = run_convergence_canary()
    hist = audit_north_star_history(history_path)
    churn = audit_git_revert_churn(repo)
    gate_pass = bool(canary["pass"] and churn["revert_rate_pct"] <= 15.0)
    report = {
        "schema": "axon.convergence_bench.report/1",
        "ts_et": _now_et(),
        "canary": canary,
        "history": hist,
        "git_churn": churn,
        "gate_pass": gate_pass,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "CONVERGENCE_BENCH_REPORT.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (out_dir / "CONVERGENCE_BENCH_REPORT.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def render_markdown(report: dict[str, Any]) -> str:
    h = report["history"]
    g = report["git_churn"]
    return "\n".join(
        [
            "# ConvergenceBench Report",
            "",
            f"- **Updated (ET):** `{report['ts_et']}`",
            f"- **Dynamics Canary:** `{'PASS' if report['canary']['pass'] else 'FAIL'}`",
            f"- **North-Star History:** snapshots=`{h['snapshots']}` non_regressing_kpis=`{h.get('compounding_kpis', 0)}/{h.get('tracked_kpis', 0)}` (`{h.get('non_regressing_kpi_pct', 100.0)}%`)",
            f"- **7d Git Churn:** commits=`{g['commits_7d']}` reverts=`{g['reverts_7d']}` (`{g['revert_rate_pct']}%`)",
            "",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ConvergenceBench: compounding velocity and oscillation debt benchmark")
    ap.add_argument("--history", type=Path, default=DEFAULT_TELEMETRY_DIR / "rsi_north_star_history.jsonl")
    ap.add_argument("--repo", type=Path, default=DEFAULT_AXON_REPO)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    rep = run_convergence_bench(history_path=args.history, repo=args.repo, out_dir=args.out_dir)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(render_markdown(rep))
    return 0 if rep["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
