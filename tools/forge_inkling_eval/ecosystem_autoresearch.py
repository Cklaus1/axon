#!/usr/bin/env python3
"""
Ecosystem autoresearch loop for the Axon compiler (compilebench) and MiCode (harnessbench).

Each cycle is cheap, CPU-only, and append-only:

  --target axon    latest `compilebench` records (or, without --dry-run, a fast 25-module
                   `axon check`) -> `autoresearch.axon/1` row in autoresearch_axon_ledger.jsonl
  --target micode  latest `harnessbench/results/runs-*.jsonl` (optionally a `--live-probe`)
                   -> `autoresearch.micode/1` row in autoresearch_micode_ledger.jsonl
  --target all     axon + micode, then the report
  --target report  only regenerate AUTORESEARCH_REPORT.md (Loopgate RSI + Axon + MiCode)

Every row carries `improvements`, `performance`, `issues`, `next_experiments`,
`keep_or_revert`. A hard `evo` blackout (03:50-07:05 America/New_York) makes axon/micode/all return
`status: skipped_blackout` without touching anything.

Stdlib only. The live-probe command for MiCode comes from $AUTORESEARCH_MICODE_PROBE_CMD
(shell-split); with no command configured the probe is recorded as unconfigured.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

try:
    import eval_graduation as _eval_grad  # type: ignore
except Exception:
    _eval_grad = None

SCHEMA_AXON = "autoresearch.axon/1"
SCHEMA_MICODE = "autoresearch.micode/1"

DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_AXON_ROOT = Path("/home/cklaus/projects/axon")
DEFAULT_COMPILEBENCH_DIR = Path("/home/cklaus/projects/aicoding/compilebench")
DEFAULT_HARNESSBENCH_DIR = Path("/home/cklaus/projects/aicoding/harnessbench")
DEFAULT_HARD_TASKS_JSONL = Path("/var/lib/axon-forge/looped_coder_data/auto_graduated_hard_tasks.jsonl")

# EVO blackout window: 03:50-07:05 America/New_York (evals own the box).
# Compared against UTC datetimes via the ET offset (DST-safe).
BLACKOUT_TZ = ZoneInfo("America/New_York")
BLACKOUT_START = (3, 50)
BLACKOUT_END = (7, 5)

AXON_CHECK_MODULES = 25
AXON_GRADUATED_MODULES_STEP = 20
AXON_GRADUATED_MODULES_MAX = 125
AXON_CEILING_SCORE = 0.98
AXON_CEILING_RUNS = 3
AXON_CHECK_TIMEOUT_S = 60.0
SLOW_CHECK_MS = 5000.0
MICODE_MIN_SUCCESS = 0.80
MICODE_CEILING_SCORE = 0.98
MICODE_CEILING_RUNS = 3
MICODE_CEILING_HARD_TIERS = [
    "05-boundary-bug-sweep",
    "06-recover-after-error",
    "09-context-marathon",
    "10-context-marathon-ledger",
    "12-deprecated-call-sweep",
    "13-rust-borrow-perf-fix",
    "14-python-polyglot-bugfix",
    "15-multi-file-regression-triage",
]
MICODE_CEILING_NEXT_EXPERIMENT = (
    "Harness ceiling saturated (mean_score >= "
    f"{MICODE_CEILING_SCORE:.2f} for {MICODE_CEILING_RUNS} consecutive runs): "
    "escalate to the hard tier — " + ", ".join(MICODE_CEILING_HARD_TIERS))


# ── Helpers ─────────────────────────────────────────────────────────────────


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def iso_utc(ts: dt.datetime) -> str:
    return ts.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def is_in_evo_blackout(now_utc: dt.datetime) -> bool:
    """True inside [03:50, 07:05) America/New_York, given a UTC datetime."""
    t = now_utc.astimezone(dt.timezone.utc) if now_utc.tzinfo else now_utc.replace(tzinfo=dt.timezone.utc)
    et = t.astimezone(BLACKOUT_TZ)
    return BLACKOUT_START <= (et.hour, et.minute) < BLACKOUT_END


def _num(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _mean(vals: list[float]) -> float | None:
    return round(statistics.fmean(vals), 4) if vals else None


def read_jsonl(path: Path, max_rows: int = 5000) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    rows.append(obj)
    except OSError:
        return []
    return rows[-max_rows:]


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")


def default_run_cmd(cmd: list[str], timeout_s: float = 60.0, cwd: Path | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        p = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout_s, cwd=str(cwd) if cwd else None, check=False
        )
        rc, out, err = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        rc, out, err = 124, "", "timeout"
    except OSError as exc:
        rc, out, err = 127, "", str(exc)
    return {
        "returncode": rc,
        "stdout": out,
        "stderr": err,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def _load_regression_guard(compilebench_dir: Path) -> Any | None:
    path = compilebench_dir / "harness" / "regression_guard.py"
    if not path.is_file():
        return None
    try:
        spec = importlib.util.spec_from_file_location("_cb_regression_guard", path)
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod if hasattr(mod, "classify_tma_bottleneck") else None
    except Exception:
        return None


def decide_keep_or_revert(issues: list[str], regressions: list[str]) -> str:
    if regressions:
        return "revert"
    return "hold" if issues else "keep"


# ── Axon target ─────────────────────────────────────────────────────────────


def summarize_compilebench_run(run_dir: Path) -> dict[str, Any]:
    """Aggregate `compilebench-record/1` JSON files of one run directory."""
    statuses: dict[str, int] = {}
    walls: list[float] = []
    profile_metrics: dict[str, Any] | None = None
    n = 0
    for rec_path in sorted((run_dir / "records").glob("*.json")):
        try:
            rec = json.loads(rec_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(rec, dict):
            continue
        n += 1
        st = str(rec.get("status", "UNKNOWN"))
        statuses[st] = statuses.get(st, 0) + 1
        for s in (rec.get("runtime") or {}).get("samples") or []:
            w = _num(s.get("wall_s")) if isinstance(s, dict) else None
            if w is not None:
                walls.append(w)
        prof = rec.get("profile") or {}
        if profile_metrics is None and isinstance(prof, dict):
            m = prof.get("perf_metrics") or prof.get("metrics")
            if isinstance(m, dict) and m:
                profile_metrics = m
    return {
        "run_id": run_dir.name,
        "records": n,
        "status_counts": statuses,
        "ok_records": statuses.get("OK", 0),
        "na_records": statuses.get("NOT_APPLICABLE", 0),
        "applicable_records": n - statuses.get("NOT_APPLICABLE", 0),
        "mean_wall_s": _mean(walls),
        "profile_metrics": profile_metrics,
    }


def latest_compilebench_run(compilebench_dir: Path) -> Path | None:
    """Return the latest full CompileBench run directory.

    Prefers `results/latest-full` (resolved) so alphabetical `latest-smoke` symlinks
    (1-record smoke runs) never shadow full multi-benchmark runs.
    """
    root = compilebench_dir / "results"
    latest_full = root / "latest-full"
    try:
        if latest_full.is_dir() and (latest_full / "records").is_dir():
            return latest_full.resolve()
        # Exclude symlinks (latest, latest-smoke, latest-full) so timestamps sort cleanly
        real_runs = sorted(
            p for p in root.iterdir()
            if p.is_dir() and not p.is_symlink() and (p / "records").is_dir()
        )
        # Prefer the newest run with >= 6 records (full suite) when available
        full_runs = [p for p in real_runs if len(list((p / "records").glob("*.json"))) >= 6]
        if full_runs:
            return full_runs[-1]
        if real_runs:
            return real_runs[-1]
        fallback = sorted(p for p in root.iterdir() if p.is_dir() and (p / "records").is_dir())
        return fallback[-1] if fallback else None
    except OSError:
        return None


_USE_IMPORT_RE = re.compile(r"^\s*use\s+", re.MULTILINE)
# Multi-file harness fixtures / deliberate-failure security demos: never standalone-positive checkable.
NON_STANDALONE_AXON_MODULES = frozenset({
    "contained_violation.ax",
    "agent_task_evil.ax",
    "agent_task_subtle.ax",
    "agent_task_llm_generated.ax",
})
_NEGATIVE_AXON_PATH_PARTS = frozenset({".archive", "fixtures", "cve", "target", ".git"})
_NEGATIVE_AXON_NAME_FRAGMENTS = ("bad_", "_fail", "fail_", "_error", "errors", "violation", "invalid")


def resolve_axon_bin(axon_root: Path, compilebench_dir: Path | None = None) -> Path | None:
    """Prefer repo release binary if newer/equal than compilebench snapshot; else snapshot, then debug."""
    repo_release = axon_root / "target" / "release" / "axon"
    snapshot = (compilebench_dir / ".toolchains" / "axon-target" / "release" / "axon") if compilebench_dir else None
    if repo_release.is_file():
        if snapshot is None or not snapshot.is_file():
            return repo_release
        try:
            if repo_release.stat().st_mtime >= snapshot.stat().st_mtime:
                return repo_release
        except OSError:
            return repo_release
        return snapshot
    if snapshot is not None and snapshot.is_file():
        return snapshot
    debug = axon_root / "target" / "debug" / "axon"
    return debug if debug.is_file() else None


def is_standalone_axon_module(path: Path) -> bool:
    """True when the `.ax` file needs no sibling module (`use ...`) and is not a known negative fixture."""
    name_low = path.name.lower()
    if path.name in NON_STANDALONE_AXON_MODULES:
        return False
    if any(part in _NEGATIVE_AXON_PATH_PARTS for part in path.parts):
        return False
    if any(frag in name_low for frag in _NEGATIVE_AXON_NAME_FRAGMENTS):
        return False
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return _USE_IMPORT_RE.search(text) is None


def select_standalone_axon_modules(
    examples_dir: Path,
    limit: int = AXON_CHECK_MODULES,
    *,
    include_subdirs: bool = False,
) -> list[Path]:
    """Up to `limit` sorted standalone positive `.ax` files (excluding deliberate negative/archive fixtures)."""
    picked: list[Path] = []
    seen: set[Path] = set()
    root = Path(examples_dir)
    candidates = sorted(root.glob("*.ax"))
    if include_subdirs:
        candidates.extend(sorted(root.rglob("*.ax")))
        bench_dir = root.parent / "benchmarks"
        if bench_dir.is_dir():
            candidates.extend(sorted(bench_dir.rglob("*.ax")))
    for p in candidates:
        rp = p.resolve()
        if rp in seen:
            continue
        seen.add(rp)
        if is_standalone_axon_module(p):
            picked.append(p)
            if len(picked) >= limit:
                break
    return picked


def axon_check_saturated(
    prior_rows: list[dict[str, Any]],
    *,
    threshold: float = AXON_CEILING_SCORE,
    needed: int = AXON_CEILING_RUNS,
) -> tuple[bool, int]:
    """Return `(saturated, streak)` when `passed / modules >= threshold` for `needed` recent runs."""
    streak = 0
    for r in reversed(prior_rows):
        chk = ((r.get("performance") or {}).get("check")) or {}
        mods = int(chk.get("modules") or 0)
        passed = int(chk.get("passed") or 0)
        if mods > 0 and (passed / mods) >= threshold:
            streak += 1
        else:
            break
    return (streak >= needed), streak


def run_axon_cycle(
    *,
    out_dir: Path,
    now: dt.datetime,
    dry_run: bool,
    axon_root: Path = DEFAULT_AXON_ROOT,
    compilebench_dir: Path = DEFAULT_COMPILEBENCH_DIR,
    cmd_fn: Callable[..., dict[str, Any]] = default_run_cmd,
    hard_tasks_path: Path | None = None,
) -> dict[str, Any]:
    ledger = out_dir / "autoresearch_axon_ledger.jsonl"
    prior_rows = read_jsonl(ledger, 50)
    prev = (prior_rows or [None])[-1]

    # Signal #9 auto-graduation check: widen module check pool when saturated (>=0.98 x3)
    local_sat, sat_streak = axon_check_saturated(prior_rows)
    sig9_sat = False
    sig9_hard_tasks: list[dict[str, Any]] = []
    ceiling_path = out_dir / "eval_ceiling_and_graduates.jsonl"
    resolved_hard_tasks = (
        hard_tasks_path
        if hard_tasks_path is not None
        else (DEFAULT_HARD_TASKS_JSONL if out_dir == DEFAULT_OUT_DIR else out_dir / "auto_graduated_hard_tasks.jsonl")
    )
    if _eval_grad is not None:
        if ceiling_path.is_file():
            sig9_sat, _ = _eval_grad.is_suite_saturated(
                ("autoresearch_axon:",),
                ceiling_path=ceiling_path,
                threshold=AXON_CEILING_SCORE,
                min_consecutive=AXON_CEILING_RUNS,
            )
        if resolved_hard_tasks.is_file():
            sig9_hard_tasks = _eval_grad.load_signal9_hard_tasks(resolved_hard_tasks, max_tasks=64)

    graduated_active = local_sat or sig9_sat
    prev_limit = int((((prev or {}).get("performance") or {}).get("check") or {}).get("modules") or AXON_CHECK_MODULES)
    module_limit = (
        min(AXON_GRADUATED_MODULES_MAX, max(AXON_CHECK_MODULES, prev_limit) + AXON_GRADUATED_MODULES_STEP)
        if graduated_active
        else AXON_CHECK_MODULES
    )

    run_dir = latest_compilebench_run(compilebench_dir)
    cb = summarize_compilebench_run(run_dir) if run_dir else None

    check: dict[str, Any] | None = None
    if not dry_run:
        axon_bin = resolve_axon_bin(axon_root, compilebench_dir)
        modules = select_standalone_axon_modules(
            axon_root / "examples" / "asi",
            limit=module_limit,
            include_subdirs=graduated_active,
        )
        if axon_bin is not None and modules:
            passed, total_ms = 0, 0.0
            for m in modules:
                res = cmd_fn([str(axon_bin), "check", str(m)], timeout_s=AXON_CHECK_TIMEOUT_S, cwd=axon_root)
                total_ms += float(res.get("elapsed_ms") or 0.0)
                passed += 1 if int(res.get("returncode", 1)) == 0 else 0
            check = {
                "modules": len(modules),
                "passed": passed,
                "total_ms": round(total_ms, 2),
            }
            if graduated_active:
                check["auto_graduated"] = True
                check["module_limit"] = module_limit
        else:
            check = {"modules": 0, "passed": 0, "total_ms": 0.0, "skipped": "axon_binary_or_modules_missing"}

    tma: dict[str, Any] | None = None
    if cb and cb.get("profile_metrics"):
        guard = _load_regression_guard(compilebench_dir)
        if guard is not None:
            try:
                tma = guard.classify_tma_bottleneck(cb["profile_metrics"])
            except Exception as exc:
                tma = {"error": str(exc)[:160]}

    issues: list[str] = []
    regressions: list[str] = []
    if cb is None:
        issues.append("no_compilebench_records")
    elif cb["records"]:
        app_n = cb.get("applicable_records", cb["records"])
        if app_n and cb["ok_records"] < app_n:
            issues.append(f"compilebench_non_ok_records={app_n - cb['ok_records']}")
    if check and check.get("modules") and check["passed"] < check["modules"]:
        regressions.append(f"axon_check_failures={check['modules'] - check['passed']}")
    if check and check.get("modules") and check["total_ms"] / check["modules"] > SLOW_CHECK_MS:
        issues.append("axon_check_slow")
    prev_perf = (prev or {}).get("performance") or {}
    prev_wall = _num(prev_perf.get("mean_wall_s"))
    prev_records = int(prev_perf.get("records") or 0)
    cur_wall = cb["mean_wall_s"] if cb else None
    cur_records = int(cb["records"]) if cb else 0
    same_suite = (prev_records == 0) or (cur_records == 0) or (prev_records == cur_records)
    wall_delta = (
        round(cur_wall - prev_wall, 6)
        if same_suite and cur_wall is not None and prev_wall is not None
        else None
    )
    if wall_delta is not None and prev_wall and wall_delta > 0.10 * prev_wall:
        regressions.append("mean_wall_s_regressed>10%")
    if tma and tma.get("dominant"):
        issues.append(f"tma_dominant={tma['dominant']}")

    cb_tickets_path = out_dir / "compilebench_rsi_tickets.jsonl"
    cb_tickets_raw = read_jsonl(cb_tickets_path, 500) if cb_tickets_path.is_file() else []
    # Deduplicate by (bench, row) keeping latest ticket and dropping superseded pre-fix Python-vs-C tickets
    cb_latest_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for t in cb_tickets_raw:
        if not isinstance(t, dict) or not t.get("bench") or not t.get("row"):
            continue
        if t.get("row") == "axon-polyglot-python" and t.get("baseline_row") not in (None, "python"):
            continue
        cb_latest_by_key[(str(t["bench"]), str(t["row"]))] = t
    cb_tickets_top = sorted(
        cb_latest_by_key.values(),
        key=lambda t: float(_num(t.get("worst_ratio")) or _num(t.get("trigger_ratio")) or _num(t.get("ratio")) or 0.0),
        reverse=True,
    )[:5]

    next_experiments: list[str] = []
    if regressions:
        next_experiments.append("Bisect the regression: rerun arr-sum axon-native vs previous commit")
    if cb is None:
        next_experiments.append("Run compilebench harness/run.py --bench arr-sum --lang axon-native --runs 1")
    for tk in cb_tickets_top[:3]:
        ratio = _num(tk.get("worst_ratio")) or _num(tk.get("ratio"))
        ratio_s = f"{ratio:.2f}x" if ratio is not None else "trailing"
        tma_b = tk.get("tma_bottleneck") or "unknown"
        base_r = tk.get("baseline_row") or "baseline"
        next_experiments.append(
            f"CompileBench RSI ticket {tk['bench']} ({tk['row']} {ratio_s} vs {base_r}, tma={tma_b})"
        )
    if tma and tma.get("dominant"):
        hints = ((tma.get("categories") or [{}])[0].get("hints") or [])[:2]
        for h in hints:
            next_experiments.append(f"TMA {tma['dominant']}: {h.get('action') or h.get('id')}")
        if not hints:
            next_experiments.append(f"Investigate {tma['dominant']}-bound hot loop in arr-sum")
    if "axon_check_slow" in issues:
        next_experiments.append("Profile `axon check` front-end (parse/typecheck) on the slowest module")
    if not next_experiments:
        next_experiments.append("No blockers: widen the fast check to the next 10 modules")

    row = {
        "schema": SCHEMA_AXON,
        "ts": iso_utc(now),
        "target": "axon",
        "dry_run": dry_run,
        "improvements": {"mean_wall_s_delta": wall_delta, "ok_records": cb["ok_records"] if cb else None},
        "performance": {
            "mean_wall_s": cur_wall,
            "run_id": cb["run_id"] if cb else None,
            "records": cb["records"] if cb else 0,
            "check": check,
            "tma_dominant": (tma or {}).get("dominant"),
            "compilebench_rsi_tickets": len(cb_tickets_raw),
        },
        "issues": issues + regressions,
        "next_experiments": next_experiments,
        "keep_or_revert": decide_keep_or_revert(issues, regressions),
    }
    if graduated_active:
        row["auto_graduated"] = True
        row["graduated_module_limit"] = module_limit
        row["saturation_streak"] = sat_streak
        row["signal9_hard_tasks_available"] = len(sig9_hard_tasks)
    if not dry_run:
        append_jsonl(ledger, row)
    return row


# ── MiCode target ───────────────────────────────────────────────────────────


def latest_harnessbench_runs(harnessbench_dir: Path) -> Path | None:
    try:
        files = sorted((harnessbench_dir / "results").glob("runs-*.jsonl"), key=lambda p: p.stat().st_mtime)
    except OSError:
        return None
    return files[-1] if files else None


def summarize_harnessbench_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    ok = sum(1 for r in rows if r.get("status") == "success")
    scores = [v for v in (_num(r.get("overallScore")) for r in rows) if v is not None]
    durs = [v for v in (_num(r.get("durationMs")) for r in rows) if v is not None]
    cost = sum(v for v in (_num(r.get("costUsd")) for r in rows) if v is not None)
    tool_err = sum(int(_num(r.get("toolErrorCount")) or 0) for r in rows)
    tool_calls = sum(int(_num(r.get("toolCallCount")) or 0) for r in rows)
    return {
        "runs": n,
        "success_rate": round(ok / n, 4) if n else None,
        "mean_score": _mean(scores),
        "mean_duration_ms": _mean(durs),
        "cost_usd": round(cost, 6),
        "tool_error_rate": round(tool_err / tool_calls, 4) if tool_calls else None,
    }


def _mean_score_of(row: dict[str, Any]) -> float | None:
    perf = row.get("performance") or {}
    return _num(perf.get("mean_score"))


def ceiling_saturated(
    current: float | None,
    prior_rows: list[dict[str, Any]],
    *,
    threshold: float = MICODE_CEILING_SCORE,
    needed: int = MICODE_CEILING_RUNS,
) -> bool:
    """True when `mean_score >= threshold` held for `needed` consecutive runs
    (the current cycle plus recent ledger rows, newest first)."""
    scores = [current] + [_mean_score_of(r) for r in prior_rows]
    streak = 0
    for val in scores:
        if val is not None and val >= threshold:
            streak += 1
            if streak >= needed:
                return True
        else:
            return False
    return False


def summarize_live_micode_receipts(receipts_path: Path, window: int = 100) -> dict[str, Any] | None:
    """Aggregate the last `window` `micode_run` receipts from micode_first_runner.jsonl.

    Returns None when the file is missing or carries fewer than 5 run receipts.
    """
    rows = read_jsonl(receipts_path, window * 3)
    runs = [r for r in rows if r.get("event") == "micode_run"]
    runs = runs[-window:]
    if len(runs) < 5:
        return None
    n = len(runs)
    resolved = sum(1 for r in runs if r.get("local_resolved") is True)
    verified = sum(1 for r in runs if r.get("verify_ok") is True)
    errs = sum(1 for r in runs if r.get("verify_ok") is not True and bool(r.get("error_tail")))
    success_rate = round(resolved / n, 4)
    latencies = [v for v in (_num(r.get("latency_ms")) for r in runs) if v is not None]
    by_task_class: dict[str, dict[str, Any]] = {}
    for r in runs:
        cls = str(r.get("task_class") or "unknown")
        agg = by_task_class.setdefault(cls, {"runs": 0, "resolved": 0})
        agg["runs"] += 1
        agg["resolved"] += int(r.get("local_resolved") is True)
    for cls, agg in by_task_class.items():
        agg["solve_rate"] = round(agg["resolved"] / agg["runs"], 4) if agg["runs"] else None
        del agg["resolved"]
    arms: dict[str, dict[str, int]] = {}
    for r in runs:
        sab = r.get("strategy_ab")
        if not isinstance(sab, dict):
            continue
        arm = str(sab.get("arm") or "")
        agg = arms.setdefault(arm, {"runs": 0, "resolved": 0})
        agg["runs"] += 1
        agg["resolved"] += int(r.get("local_resolved") is True)
    treat = arms.get("orch_persistent_hybrid", {"runs": 0, "resolved": 0})
    ctrl = arms.get("seq_k1_fast_control", {"runs": 0, "resolved": 0})
    strategy_ab_uplift: dict[str, Any] = {
        "treatment_runs": treat["runs"],
        "treatment_solve_rate": round(treat["resolved"] / treat["runs"], 4) if treat["runs"] else None,
        "control_runs": ctrl["runs"],
        "control_solve_rate": round(ctrl["resolved"] / ctrl["runs"], 4) if ctrl["runs"] else None,
        "ate_pp": None,
    }
    if (strategy_ab_uplift["treatment_solve_rate"] is not None
            and strategy_ab_uplift["control_solve_rate"] is not None):
        strategy_ab_uplift["ate_pp"] = round(
            (strategy_ab_uplift["treatment_solve_rate"] - strategy_ab_uplift["control_solve_rate"]) * 100.0, 4)
    return {
        "runs": n,
        "success_rate": success_rate,
        "mean_score": success_rate,
        "verify_pass_rate": round(verified / n, 4),
        "mean_duration_ms": round(statistics.fmean(latencies), 2) if latencies else None,
        "tool_error_rate": round(errs / n, 4),
        "cost_usd": 0.0,
        "by_task_class": by_task_class,
        "strategy_ab_uplift": strategy_ab_uplift,
    }


def load_coding_strategy_bench(out_dir: Path) -> dict[str, Any] | None:
    """Read out_dir / CODING_STRATEGY_BENCH_REPORT.json, or None when missing/invalid."""
    path = out_dir / "CODING_STRATEGY_BENCH_REPORT.json"
    try:
        rep = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(rep, dict) or not rep.get("winner"):
        return None
    leaderboard = rep.get("leaderboard")
    if not isinstance(leaderboard, list):
        leaderboard = []
    winner_row = next((r for r in leaderboard if isinstance(r, dict) and r.get("strategy") == rep.get("winner")), None)
    return {
        "ts_utc": rep.get("ts_utc") or rep.get("ts") or iso_utc(utc_now()),
        "winner": rep.get("winner"),
        "wrong_acc": rep.get("wrong_acc"),
        "winner_composite": (winner_row or {}).get("composite_score"),
        "winner_solve_rate": (winner_row or {}).get("solve_rate"),
        "strategies": [
            {"strategy": r.get("strategy"), "solve_rate": r.get("solve_rate"),
             "composite_score": r.get("composite_score")}
            for r in leaderboard if isinstance(r, dict)
        ],
    }


def sample_graduated_hard_tier_batch(sig9_tasks: list[dict[str, Any]], *, cycle_idx: int, batch_size: int = 5) -> dict[str, Any]:
    """Deterministic rotating wrap-around batch of graduated hard tasks for `cycle_idx`."""
    if not sig9_tasks:
        return {"total": 0, "batch_size": 0, "offset": 0, "task_ids": [], "failure_diag_counts": {}}
    total = len(sig9_tasks)
    size = min(batch_size, total)
    offset = (cycle_idx * batch_size) % total
    batch = [sig9_tasks[(offset + i) % total] for i in range(size)]
    task_ids = [str(t.get("task_id") or t.get("dedup_key") or "") for t in batch]
    diag_counts: dict[str, int] = {}
    for t in batch:
        key = str(
            t.get("failure_diag_name")
            or t.get("signal9_failure_diag")
            or t.get("failure_diag")
            or "unknown"
        )
        diag_counts[key] = diag_counts.get(key, 0) + 1
    return {"total": total, "batch_size": size, "offset": offset, "task_ids": task_ids,
            "failure_diag_counts": diag_counts}


def run_micode_cycle(
    *,
    out_dir: Path,
    now: dt.datetime,
    dry_run: bool,
    live_probe: bool = False,
    harnessbench_dir: Path = DEFAULT_HARNESSBENCH_DIR,
    cmd_fn: Callable[..., dict[str, Any]] = default_run_cmd,
    probe_cmd: list[str] | None = None,
    hard_tasks_path: Path | None = None,
) -> dict[str, Any]:
    ledger = out_dir / "autoresearch_micode_ledger.jsonl"
    prior_micode = read_jsonl(ledger, 50)
    prev = (prior_micode or [None])[-1]

    src = latest_harnessbench_runs(harnessbench_dir)
    static_summary = summarize_harnessbench_rows(read_jsonl(src)) if src else None

    live_summary = summarize_live_micode_receipts(out_dir / "micode_first_receipts.jsonl")
    strategy_bench = load_coding_strategy_bench(out_dir)
    eval_mode = "live_receipts" if live_summary is not None else "static_harnessbench"
    if live_summary is not None:
        same_mode_prior = [r for r in prior_micode if r.get("eval_source_mode") == "live_receipts"]
        prev = (same_mode_prior or [None])[-1]
    else:
        same_mode_prior = [r for r in prior_micode if r.get("eval_source_mode") != "live_receipts"]
        prev = (same_mode_prior or [None])[-1]
    # NOTE: strategy_bench is read BEFORE the optional hard_tier_probe runs
    # coding_strategy_bench.py below. That is intentional and matches the
    # existing perf_bench ordering above: the probe's fresh report becomes
    # visible on the next cycle's row, while this cycle still surfaces the
    # last-known leaderboard. Do not reorder without updating render_report.
    summary = live_summary if live_summary is not None else static_summary

    resolved_ht = (
        hard_tasks_path
        if hard_tasks_path is not None
        else (DEFAULT_HARD_TASKS_JSONL if out_dir == DEFAULT_OUT_DIR else out_dir / "auto_graduated_hard_tasks.jsonl")
    )
    sig9_tasks: list[dict[str, Any]] = []
    if _eval_grad is not None and resolved_ht.is_file():
        try:
            sig9_tasks = _eval_grad.load_signal9_hard_tasks(resolved_ht, max_tasks=64)
        except Exception:
            sig9_tasks = []
    hard_tier_batch = sample_graduated_hard_tier_batch(sig9_tasks, cycle_idx=len(prior_micode), batch_size=5)

    probe: dict[str, Any] | None = None
    if live_probe and not dry_run:
        cmd = probe_cmd if probe_cmd is not None else shlex.split(os.environ.get("AUTORESEARCH_MICODE_PROBE_CMD", ""))
        if cmd:
            res = cmd_fn(cmd, timeout_s=120.0, cwd=harnessbench_dir)
            probe = {"ok": int(res.get("returncode", 1)) == 0, "elapsed_ms": res.get("elapsed_ms")}
        else:
            probe = {"ok": None, "skipped": "AUTORESEARCH_MICODE_PROBE_CMD_unset"}

    issues: list[str] = []
    regressions: list[str] = []
    if summary is None or not summary["runs"]:
        issues.append("no_harnessbench_runs")
    else:
        if summary["success_rate"] is not None and summary["success_rate"] < MICODE_MIN_SUCCESS:
            issues.append(f"success_rate<{MICODE_MIN_SUCCESS:.2f}")
        if (summary["tool_error_rate"] or 0.0) > 0.20:
            issues.append("tool_error_rate>0.20")
    if probe and probe.get("ok") is False:
        regressions.append("live_probe_failed")
    prev_sr = _num(((prev or {}).get("performance") or {}).get("success_rate"))
    cur_sr = summary["success_rate"] if summary else None
    sr_delta = round(cur_sr - prev_sr, 4) if cur_sr is not None and prev_sr is not None else None
    if sr_delta is not None and sr_delta < -0.05:
        regressions.append("success_rate_dropped>5pt")

    next_experiments: list[str] = []
    if regressions:
        next_experiments.append("Rerun the failing harnessbench tasks on the previous harness pin to isolate the regression")
    if "no_harnessbench_runs" in issues:
        next_experiments.append("Run `npm run bench` for a 3-task subset to seed runs-*.jsonl")
    if f"success_rate<{MICODE_MIN_SUCCESS:.2f}" in issues:
        next_experiments.append("Group failing tasks by criteria type and fix the most common failing criterion first")
    if "tool_error_rate>0.20" in issues:
        next_experiments.append("Inspect tool-call errors per harness; tighten tool schemas for the top offender")
    if live_summary is not None:
        ceiling = ceiling_saturated(
            summary["mean_score"] if summary else None,
            [r for r in prior_micode if r.get("eval_source_mode") == "live_receipts"],
        )
    else:
        ceiling = ceiling_saturated(
            summary["mean_score"] if summary else None,
            prior_micode,
        )
    sig9_ceiling_path = out_dir / "eval_ceiling_and_graduates.jsonl"
    if live_summary is None and not ceiling and _eval_grad is not None and sig9_ceiling_path.is_file():
        ceiling, _ = _eval_grad.is_suite_saturated(
            ("autoresearch_micode:",),
            ceiling_path=sig9_ceiling_path,
            threshold=MICODE_CEILING_SCORE,
            min_consecutive=MICODE_CEILING_RUNS,
        )
    graduated_sig9_ids: list[str] = []
    graduated_manifest_path: str | None = None
    if ceiling:
        issues.append("ceiling_saturated")
        next_experiments.append(MICODE_CEILING_NEXT_EXPERIMENT)
        resolved_ht_local = resolved_ht
        if _eval_grad is not None and resolved_ht_local.is_file() and not sig9_tasks:
            try:
                sig9_tasks = _eval_grad.load_signal9_hard_tasks(resolved_ht_local, max_tasks=64)
            except Exception:
                sig9_tasks = []
        graduated_sig9_ids = [str(t.get("task_id") or "") for t in sig9_tasks if t.get("task_id")]
        if not dry_run and _eval_grad is not None:
            m_path = _eval_grad.write_graduation_manifest(
                out_dir / "micode_graduated_hard_tier.json",
                {
                    "suite": "autoresearch_micode:micode",
                    "ceiling_threshold": MICODE_CEILING_SCORE,
                    "ceiling_runs": MICODE_CEILING_RUNS,
                    "recommended_hard_tier": list(MICODE_CEILING_HARD_TIERS),
                    "signal9_hard_task_count": len(graduated_sig9_ids),
                    "signal9_hard_task_ids": graduated_sig9_ids,
                },
            )
            graduated_manifest_path = str(m_path)

    perf_bench: dict[str, Any] | None = None
    if not dry_run:
        try:
            import micode_perf_bench as _mpb  # type: ignore[import-not-found]
            rep = _mpb.run_benchmark(quick=not live_probe, runs=3)
            _mpb.write_report(rep, out_dir=out_dir)
            perf_bench = {
                "status": rep.get("status"),
                "binary_mb": rep.get("binary_mb"),
                "is_stripped": rep.get("is_stripped"),
                "startup_version_ms": rep.get("startup_version_ms"),
                "max_rss_mb": rep.get("max_rss_mb"),
                "kv_cache_hit_ratio": rep.get("kv_cache_hit_ratio"),
                "issues": rep.get("issues") or [],
            }
            if rep.get("status") != "OK":
                for p_issue in rep.get("issues") or []:
                    issues.append(f"perf_bench:{p_issue}")
        except Exception as exc:
            perf_bench = {"status": "ERROR", "error": str(exc)[:120]}

    hard_tier_probe: dict[str, Any] | None = None
    bench_script = Path(__file__).resolve().parent / "coding_strategy_bench.py"
    if live_summary is not None and not dry_run and out_dir == DEFAULT_OUT_DIR and bench_script.is_file():
        try:
            res = cmd_fn([sys.executable, str(bench_script), "--trials", "2"], timeout_s=30.0)
            hard_tier_probe = {"ok": int(res.get("returncode", 1)) == 0, "elapsed_ms": res.get("elapsed_ms")}
        except Exception as exc:
            hard_tier_probe = {"ok": False, "error": str(exc)[:120]}

    row = {
        "schema": SCHEMA_MICODE,
        "ts": iso_utc(now),
        "target": "micode",
        "dry_run": dry_run,
        "source": str(out_dir / "micode_first_receipts.jsonl") if live_summary is not None else (str(src) if src else None),
        "eval_source_mode": eval_mode,
        "improvements": {
            "success_rate_delta": sr_delta,
            "mean_score": summary["mean_score"] if summary else None,
        },
        "performance": {
            **(summary or {}),
            "probe": probe,
            "perf_bench": perf_bench,
            "static_harnessbench": static_summary if live_summary is not None else None,
            "coding_strategy_bench": strategy_bench,
            "strategy_ab_uplift": live_summary.get("strategy_ab_uplift") if live_summary else None,
            "hard_tier_rolling_batch": hard_tier_batch,
            "hard_tier_probe": hard_tier_probe,
        },
        "issues": issues + regressions,
        "next_experiments": next_experiments,
        "keep_or_revert": decide_keep_or_revert(issues, regressions),
    }
    row["active_tier"] = "graduated_hard_tier" if ceiling else "base"
    if ceiling:
        row["ceiling_saturated"] = True
        row["recommended_hard_tier"] = list(MICODE_CEILING_HARD_TIERS)
        row["auto_graduated"] = True
        row["signal9_hard_task_count"] = len(graduated_sig9_ids)
        if graduated_sig9_ids:
            row["signal9_hard_task_ids"] = graduated_sig9_ids[:15]
        if graduated_manifest_path:
            row["graduated_manifest_path"] = graduated_manifest_path
    if not dry_run:
        append_jsonl(ledger, row)
    return row


# ── Report ──────────────────────────────────────────────────────────────────


def _fmt(val: Any) -> str:
    return "—" if val is None else (f"{val:.4g}" if isinstance(val, float) else str(val))


def render_report(out_dir: Path, now: dt.datetime) -> str:
    rsi = (read_jsonl(out_dir / "rsi_cycle_ledger.jsonl", 50) or [None])[-1]
    axon = (read_jsonl(out_dir / "autoresearch_axon_ledger.jsonl", 50) or [None])[-1]
    mic = (read_jsonl(out_dir / "autoresearch_micode_ledger.jsonl", 50) or [None])[-1]
    lines = ["# Ecosystem Autoresearch Report", "", f"- **Generated:** `{iso_utc(now)}`", ""]

    lines += ["## Loopgate RSI", ""]
    if rsi is None:
        lines.append("_No Loopgate RSI cycles recorded._")
    else:
        ln = rsi.get("learning") or {}
        lines += [
            f"- Cycle `{rsi.get('cycle_id')}` (`{rsi.get('mode')}` / `{rsi.get('status')}`) at `{rsi.get('ts')}`",
            f"- Brier Δ `{_fmt(ln.get('brier_delta'))}`, ECE Δ `{_fmt(ln.get('ece_delta'))}`, "
            f"WrongAcc `{ln.get('wrong_acc', 0)}`, promoted `{ln.get('promoted', False)}`",
        ]
        diag = rsi.get("diagnostics") or {}
        for exp in (diag.get("next_experiments") or [])[:3]:
            lines.append(f"- Next: {exp}")

    for title, row in (("Axon (compilebench)", axon), ("MiCode (harnessbench)", mic)):
        lines += ["", f"## {title}", ""]
        if row is None:
            lines.append("_No autoresearch cycles recorded._")
            continue
        lines += [
            f"- `{row.get('schema')}` at `{row.get('ts')}` — **{row.get('keep_or_revert')}**",
            f"- Improvements: `{json.dumps(row.get('improvements'), sort_keys=True)}`",
            f"- Issues: {', '.join('`%s`' % i for i in row.get('issues') or []) or '✅ none'}",
            "- Next experiments:",
        ]
        for i, exp in enumerate(row.get("next_experiments") or [], 1):
            lines.append(f"  {i}. {exp}")
        if row.get("recommended_hard_tier"):
            lines.append(f"- Recommended hard tier: `{', '.join(row['recommended_hard_tier'])}`")
        if row.get("auto_graduated"):
            lines.append(
                f"- Auto-graduation: **ACTIVE** (`signal9_hard_tasks={row.get('signal9_hard_task_count', row.get('signal9_hard_tasks_available', 0))}`"
                + (f", `module_limit={row.get('graduated_module_limit')}`" if row.get("graduated_module_limit") else "")
                + (f", manifest=`{row.get('graduated_manifest_path')}`" if row.get("graduated_manifest_path") else "")
                + ")"
            )
    lines.append("")
    return "\n".join(lines)


def write_report(out_dir: Path, now: dt.datetime) -> Path:
    path = out_dir / "AUTORESEARCH_REPORT.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".md.tmp.{os.getpid()}")
    tmp.write_text(render_report(out_dir, now), encoding="utf-8")
    os.replace(tmp, path)
    return path


# ── CLI ─────────────────────────────────────────────────────────────────────


def run(
    target: str,
    *,
    out_dir: Path,
    dry_run: bool = False,
    live_probe: bool = False,
    now: dt.datetime | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    now = now or utc_now()
    if target != "report" and is_in_evo_blackout(now):
        return {"status": "skipped_blackout", "target": target, "ts": iso_utc(now), "reason": "evo_blackout_0350_0705_et"}
    result: dict[str, Any] = {"status": "ok", "target": target, "ts": iso_utc(now), "dry_run": dry_run}
    if target in ("axon", "all"):
        result["axon"] = run_axon_cycle(
            out_dir=out_dir, now=now, dry_run=dry_run, **{k: v for k, v in kwargs.items() if k in ("axon_root", "compilebench_dir", "cmd_fn")}
        )
    if target in ("micode", "all"):
        result["micode"] = run_micode_cycle(
            out_dir=out_dir,
            now=now,
            dry_run=dry_run,
            live_probe=live_probe,
            **{k: v for k, v in kwargs.items() if k in ("harnessbench_dir", "cmd_fn", "probe_cmd")},
        )
    if not dry_run:
        result["report_path"] = str(write_report(out_dir, now))
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Axon + MiCode ecosystem autoresearch")
    ap.add_argument("--target", required=True, choices=["axon", "micode", "all", "report"])
    ap.add_argument("--dry-run", action="store_true", help="Read-only: no ledger/report writes, no subprocesses")
    ap.add_argument("--live-probe", action="store_true", help="MiCode: run the configured fast probe command")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args(argv)
    res = run(args.target, out_dir=args.out_dir, dry_run=args.dry_run, live_probe=args.live_probe)
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
