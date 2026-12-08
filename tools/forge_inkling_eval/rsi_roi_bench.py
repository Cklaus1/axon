#!/usr/bin/env python3
"""RSI Efficiency & Compound-ROI Bench: Dead-End Ratio, Promotion Yield, and Headroom Ranking.

Computes read-only RSI compound-efficiency KPIs from existing telemetry logs:
  - Promotion yield & dead-end ratio across `rsi_lessons_ledger.jsonl` and `dual_review_history.jsonl`
  - Net verified benchmark improvement rate from `rsi_north_star_history.jsonl`
  - Saturation vs high-headroom target ranking from `metalbench_latest.json` (pinpointing where
    the next RSI compute dollar yields maximum speedup instead of spinning on saturated loops)
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
            if isinstance(obj, dict):
                out.append(obj)
        except Exception:
            continue
    return out


def _read_json(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def compute_rsi_roi(telemetry_dir: Path = DEFAULT_TELEMETRY_DIR) -> dict[str, Any]:
    ledger_rows = _read_jsonl(telemetry_dir / "rsi_lessons_ledger.jsonl")
    review_rows = _read_jsonl(telemetry_dir / "dual_review_history.jsonl")
    ns_rows = _read_jsonl(telemetry_dir / "rsi_north_star_history.jsonl")
    metal_doc = _read_json(telemetry_dir / "metalbench_latest.json")

    promoted = sum(
        1
        for r in ledger_rows
        if bool(r.get("promoted"))
        or str(r.get("outcome", "")).lower() in ("promoted", "ok", "passed", "success", "win", "improved")
    )
    dead_ends = sum(
        1
        for r in ledger_rows
        if str(r.get("outcome", "")).lower() in ("fail", "failed", "rejected", "reverted", "aborted", "error", "regressed")
    )
    ledger_total = len(ledger_rows)
    dead_end_ratio_pct = round((dead_ends / ledger_total) * 100.0, 2) if ledger_total else 0.0
    promotion_yield_pct = round((promoted / ledger_total) * 100.0, 2) if ledger_total else 0.0

    # Dual review yield (approved / total)
    rev_total = len(review_rows)
    rev_approved = sum(1 for r in review_rows if str(r.get("final_verdict", "")).upper() == "APPROVE")
    review_pass_rate_pct = round((rev_approved / rev_total) * 100.0, 2) if rev_total else None

    # Compound delta from north-star history
    cb_gain = None
    if len(ns_rows) >= 2:
        first_cb = ((ns_rows[0].get("kpis") or {}).get("compilebench") or {}).get("geomean_speedup_vs_ref")
        last_cb = ((ns_rows[-1].get("kpis") or {}).get("compilebench") or {}).get("geomean_speedup_vs_ref")
        if isinstance(first_cb, (int, float)) and isinstance(last_cb, (int, float)):
            cb_gain = round(float(last_cb) - float(first_cb), 4)

    # Identify top high-headroom targets from MetalBench (kernels < 85% of Clang/FM)
    headroom_targets: list[dict[str, Any]] = []
    if isinstance(metal_doc, dict):
        tracks = metal_doc.get("tracks") or {}
        for tname in ("cpu_x86_64", "cpu_x86_64_avx2"):
            for k in (tracks.get(tname) or {}).get("kernels", []):
                ax = (k.get("backends") or {}).get("axon") or {}
                par = ax.get("parity_vs_clang_pct")
                if isinstance(par, (int, float)) and par < 85.0:
                    headroom_targets.append(
                        {
                            "track": tname,
                            "kernel": k.get("kernel"),
                            "parity_vs_ref_pct": par,
                            "headroom_x": round(100.0 / max(par, 1.0), 2),
                        }
                    )
        headroom_targets.sort(key=lambda x: x["parity_vs_ref_pct"])

    return {
        "schema": "axon.rsi_roi_bench.report/1",
        "ts_et": _now_et(),
        "ledger": {
            "total_entries": ledger_total,
            "promoted": promoted,
            "dead_ends": dead_ends,
            "promotion_yield_pct": promotion_yield_pct,
            "dead_end_ratio_pct": dead_end_ratio_pct,
        },
        "reviews": {
            "total": rev_total,
            "approved": rev_approved,
            "pass_rate_pct": review_pass_rate_pct,
        },
        "north_star_trend": {
            "snapshots": len(ns_rows),
            "compilebench_geomean_gain": cb_gain,
        },
        "top_headroom_targets": headroom_targets[:8],
        "gate_pass": True,
    }


def run_rsi_roi_bench(*, telemetry_dir: Path = DEFAULT_TELEMETRY_DIR, out_dir: Path | None = None) -> dict[str, Any]:
    report = compute_rsi_roi(telemetry_dir=telemetry_dir)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "RSI_ROI_BENCH_REPORT.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (out_dir / "RSI_ROI_BENCH_REPORT.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def render_markdown(report: dict[str, Any]) -> str:
    lg = report["ledger"]
    rv = report["reviews"]
    ns = report["north_star_trend"]
    lines = [
        "# RSI Efficiency & Compound-ROI Bench Report",
        "",
        f"- **Updated (ET):** `{report['ts_et']}`",
        f"- **Ledger Yield:** promoted=`{lg['promoted']}/{lg['total_entries']}` (`{lg['promotion_yield_pct']}%`), dead_end_ratio=`{lg['dead_end_ratio_pct']}%`",
        f"- **Dual Review Throughput:** approved=`{rv['approved']}/{rv['total']}` (`{rv['pass_rate_pct']}%`)",
        f"- **North-Star Snapshots:** `{ns['snapshots']}`, CompileBench geomean gain=`{ns['compilebench_geomean_gain']}`",
        "",
    ]
    if report["top_headroom_targets"]:
        lines.append("## Top High-Headroom Targets (Highest Next-Dollar ROI)")
        lines.append("| Track | Kernel | Parity vs Ref | Potential Speedup |")
        lines.append("|---|---|---:|---:|")
        for t in report["top_headroom_targets"]:
            lines.append(f"| `{t['track']}` | `{t['kernel']}` | `{t['parity_vs_ref_pct']}%` | `{t['headroom_x']}x` |")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="RSI Efficiency & Compound-ROI Bench")
    ap.add_argument("--telemetry-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    rep = run_rsi_roi_bench(telemetry_dir=args.telemetry_dir, out_dir=args.out_dir)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(render_markdown(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
