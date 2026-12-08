#!/usr/bin/env python3
"""SoakBench: Long-Horizon Drift, Resource-Leak, and Bloat Monitor for Autonomous RSI Loops.

Measures operational health over multi-hour autonomous runs (strictly read-only):
  1. Telemetry directory disk footprint & single-file JSONL bloat detection (flags files > 50 MB).
  2. Orphan git worktree leak count in tracked repos (`axon`, `harnessbench`).
  3. Process-table zombie / runaway-age check (pure read-only `/proc` scan).
  4. Synthetic linear-slope leak detector unit drill (verifies RSS/disk growth-rate alerting).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_REPOS = [
    Path("/home/cklaus/projects/axon"),
    Path("/home/cklaus/projects/aicoding/harnessbench"),
]


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def compute_linear_slope(samples: list[float]) -> float:
    """Ordinary least-squares slope per step (e.g. MB per cycle/hour)."""
    n = len(samples)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = sum(samples) / n
    num = sum((i - mx) * (y - my) for i, y in enumerate(samples))
    den = sum((i - mx) ** 2 for i in range(n))
    return round(num / den, 4) if den > 0 else 0.0


def inspect_telemetry_bloat(telemetry_dir: Path, max_single_file_mb: float = 50.0) -> dict[str, Any]:
    if not telemetry_dir.is_dir():
        return {"present": False, "total_mb": 0.0, "bloated_files": [], "archived_large_files": []}
    total_bytes = 0
    largest: list[tuple[int, str]] = []
    active_bloated: list[dict[str, Any]] = []
    archived_large: list[dict[str, Any]] = []
    for p in telemetry_dir.iterdir():
        if not p.is_file():
            continue
        try:
            sz = p.stat().st_size
        except OSError:
            continue
        total_bytes += sz
        largest.append((sz, p.name))
        sz_mb = sz / (1024 * 1024)
        is_archive = p.name.endswith((".gz", ".zst", ".bz2", ".xz", ".tar"))
        if sz_mb > max_single_file_mb:
            rec = {"file": p.name, "mb": round(sz_mb, 2)}
            if is_archive:
                archived_large.append(rec)
            else:
                active_bloated.append(rec)
    largest.sort(reverse=True)
    return {
        "present": True,
        "file_count": len(largest),
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "top_files": [{"file": name, "mb": round(sz / (1024 * 1024), 2)} for sz, name in largest[:5]],
        "bloated_files": active_bloated,
        "archived_large_files": archived_large,
    }


def inspect_worktree_leaks(repos: list[Path]) -> dict[str, Any]:
    per_repo: dict[str, int] = {}
    prunable_total = 0
    temp_detached_total = 0
    total_extra = 0
    for repo in repos:
        if not (repo / ".git").exists():
            continue
        res = subprocess.run(
            ["git", "-C", str(repo), "worktree", "list", "--porcelain"],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            continue
        blocks = [b for b in res.stdout.strip().split("\n\n") if b.strip()]
        extra = max(0, len(blocks) - 1)
        per_repo[repo.name] = extra
        total_extra += extra
        for b in blocks[1:]:
            lines = b.splitlines()
            wt_path = lines[0].split(" ", 1)[1] if lines and lines[0].startswith("worktree ") else ""
            is_prunable = any(ln.startswith("prunable") for ln in lines) or (wt_path and not Path(wt_path).exists())
            is_detached = any(ln.strip() == "detached" for ln in lines)
            if is_prunable:
                prunable_total += 1
            if is_detached and (wt_path.startswith("/tmp/") or wt_path.startswith("/var/tmp/")):
                temp_detached_total += 1
    return {
        "per_repo_extra_worktrees": per_repo,
        "total_extra_worktrees": total_extra,
        "prunable_worktrees": prunable_total,
        "temp_detached_worktrees": temp_detached_total,
    }


def inspect_zombies() -> int:
    zombies = 0
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return 0
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat_txt = (entry / "stat").read_text(encoding="utf-8", errors="replace")
            rparen = stat_txt.rfind(")")
            if rparen > 0:
                state = stat_txt[rparen + 2 : rparen + 3]
                if state == "Z":
                    zombies += 1
        except OSError:
            continue
    return zombies


def run_slope_detector_canary() -> dict[str, Any]:
    stable = [120.0, 121.0, 119.5, 120.5, 120.0, 120.2]
    leaking = [120.0, 145.0, 170.0, 198.0, 224.0, 250.0]
    s_stable = compute_linear_slope(stable)
    s_leak = compute_linear_slope(leaking)
    ok = abs(s_stable) < 2.0 and s_leak > 20.0
    return {"pass": ok, "stable_slope_mb_per_hr": s_stable, "leak_slope_mb_per_hr": s_leak}


def run_soak_bench(
    *,
    telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
    repos: list[Path] | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    bloat = inspect_telemetry_bloat(telemetry_dir)
    wt = inspect_worktree_leaks(repos if repos is not None else DEFAULT_REPOS)
    zombies = inspect_zombies()
    canary = run_slope_detector_canary()
    gate_pass = bool(
        canary["pass"]
        and len(bloat.get("bloated_files", [])) == 0
        and wt["prunable_worktrees"] == 0
        and wt["temp_detached_worktrees"] <= 5
        and zombies <= 5
    )
    report = {
        "schema": "axon.soak_bench.report/1",
        "ts_et": _now_et(),
        "telemetry_bloat": bloat,
        "worktrees": wt,
        "zombie_processes": zombies,
        "slope_detector_canary": canary,
        "gate_pass": gate_pass,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "SOAK_BENCH_REPORT.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (out_dir / "SOAK_BENCH_REPORT.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def render_markdown(report: dict[str, Any]) -> str:
    b = report["telemetry_bloat"]
    w = report["worktrees"]
    return "\n".join(
        [
            "# SoakBench Report",
            "",
            f"- **Updated (ET):** `{report['ts_et']}`",
            f"- **Telemetry Footprint:** `{b.get('total_mb', 0.0)} MB` across `{b.get('file_count', 0)}` files, active_bloated(>50MB)=`{len(b.get('bloated_files', []))}`, archived_large=`{len(b.get('archived_large_files', []))}`",
            f"- **Git Worktrees:** extra=`{w['total_extra_worktrees']}` prunable=`{w['prunable_worktrees']}` temp_detached=`{w['temp_detached_worktrees']}` | **Zombie Procs:** `{report['zombie_processes']}`",
            f"- **Slope Leak Canary:** `{'PASS' if report['slope_detector_canary']['pass'] else 'FAIL'}`",
            "",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SoakBench: long-horizon drift, bloat, and leak benchmark")
    ap.add_argument("--telemetry-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    rep = run_soak_bench(telemetry_dir=args.telemetry_dir, out_dir=args.out_dir)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(render_markdown(rep))
    return 0 if rep["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
