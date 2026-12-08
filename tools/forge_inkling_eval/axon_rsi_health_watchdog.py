#!/usr/bin/env python3
"""Axon RSI Health Watchdog (New Loop #2 — Pure CPU, every 2h).

Inspects all active Axon / Loopgate / CERE RSI systemd timers and units plus
`/var/lib/axon-forge/` sinks (`trainloop-intake/*.jsonl`, `telemetry/*.jsonl`,
`telemetry/auto_upgrade_ledger.jsonl`, `telemetry/superopt.lock.json`).

Specifically hunts for "green exit-0 zombies" and silent breaks:
  a. Any loop returning `rc=0` whose output sink hasn't grown in `> SLA` hours
     (default 6h, configurable per-sink) or whose recent journal lines show
     repeated `written: 0` / `written=0` / `wins=0` zero-output cycles.
  b. Any expected DPO/telemetry sink sitting at `0 bytes`
     (e.g. `failure_recovery_dpo.jsonl`, or any empty `.jsonl` sink).
  c. Consecutive `deferred_gpu0_busy` runs (`>= 3`) on `loopgate-rsi-nightly`.
  d. `axon-auto-upgrade` head/watch-path drift or persistent `skipped_not_built`
     / `failed_*` / `deferred_busy` status across components.
  e. `cere-nightly-gpu` non-zero exit status (`ExecMainStatus != 0` or failed
     systemd result), plus superopt lockfile integrity (`wrong_acc != 0`).

Writes (unless `--check` read-only mode or `--self-test`):
  - `/var/lib/axon-forge/telemetry/rsi_health_watchdog.json`
  - `/var/lib/axon-forge/telemetry/rsi_health_watchdog_history.jsonl` (append)
  - `/var/lib/axon-forge/telemetry/RSI_HEALTH_WATCHDOG.md` (ET timestamps)

STRICT SAFETY:
  - Pure CPU, read-only against systemd (`systemctl`, `journalctl`) and all
    monitored telemetry/intake sinks.
  - NEVER restarts any service, NEVER touches GPU 1 (`cere-t4.service`),
    NEVER touches `evo` or `megapc-wsl`, NEVER overwrites
    `/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json`.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

SCHEMA = "axon.rsi.health_watchdog/1"
HISTORY_SCHEMA = "axon.rsi.health_watchdog.history/1"
ET_TZ = ZoneInfo("America/New_York")
UTC_TZ = dt.timezone.utc

DEFAULT_FORGE_DIR = Path("/var/lib/axon-forge")
DEFAULT_TELEMETRY_DIR = DEFAULT_FORGE_DIR / "telemetry"
DEFAULT_INTAKE_DIR = DEFAULT_FORGE_DIR / "trainloop-intake"

DEFAULT_JSON_OUT = DEFAULT_TELEMETRY_DIR / "rsi_health_watchdog.json"
DEFAULT_HISTORY_OUT = DEFAULT_TELEMETRY_DIR / "rsi_health_watchdog_history.jsonl"
DEFAULT_MD_OUT = DEFAULT_TELEMETRY_DIR / "RSI_HEALTH_WATCHDOG.md"

# Default per-sink freshness SLAs (hours) for known recurring RSI sinks.
# Any sink linked to an active loop not listed here inherits --default-sla-hours (6.0h).
DEFAULT_SINK_SLA_HOURS: dict[str, float] = {
    "trainloop-intake/local_distill_dpo.jsonl": 6.0,
    "trainloop-intake/failure_recovery_dpo.jsonl": 6.0,
    "trainloop-intake/curated_latest.jsonl": 6.0,
    "trainloop-intake/trainloop_verified_trajectories.jsonl": 6.0,
    "telemetry/rsi_cycle_ledger.jsonl": 6.0,
    "telemetry/auto_upgrade_ledger.jsonl": 2.0,
    "telemetry/hourly_metrics_ledger.jsonl": 3.0,
    "telemetry/looped_rsi_ledger.jsonl": 6.0,
    "telemetry/superopt_wins_dapo.jsonl": 12.0,
    "telemetry/superopt_worker_ledger.jsonl": 12.0,
    "telemetry/superopt_pr_factory_ledger.jsonl": 12.0,
    "telemetry/fleet_rsi_sync_ledger.jsonl": 6.0,
    "telemetry/pipeline_spans.jsonl": 6.0,
    "telemetry/daily_trend.jsonl": 30.0,
    "telemetry/cere_math_telemetry.jsonl": 6.0,
}

# Expected non-empty DPO / telemetry sinks that MUST NOT be 0 bytes.
EXPECTED_NONEMPTY_SINKS: tuple[str, ...] = (
    "trainloop-intake/failure_recovery_dpo.jsonl",
    "trainloop-intake/local_distill_dpo.jsonl",
    "trainloop-intake/curated_latest.jsonl",
    "trainloop-intake/trainloop_verified_trajectories.jsonl",
    "telemetry/rsi_cycle_ledger.jsonl",
    "telemetry/auto_upgrade_ledger.jsonl",
    "telemetry/hourly_metrics_ledger.jsonl",
    "telemetry/superopt_hot_loop_tickets.jsonl",
    "telemetry/superopt_wins_dapo.jsonl",
)

# Mapping from RSI systemd service -> primary output sink (relative to forge_dir) & expected cadence SLA.
MONITORED_LOOPS: tuple[dict[str, Any], ...] = (
    {
        "service": "axon-local-distill.service",
        "timer": "axon-local-distill.timer",
        "sink": "trainloop-intake/local_distill_dpo.jsonl",
        "sla_hours": 6.0,
        "zero_output_patterns": [
            r'"written"\s*:\s*0\b',
            r"\bwritten[=:]\s*0\b",
            r'"distill"\s*:\s*0\b.*"student_err"\s*:\s*[1-9]\d*\b',
        ],
        "ignore_patterns": [r'"written"\s*:\s*[1-9]\d*\b'],
    },
    {
        "service": "loopgate-rsi-fast.service",
        "timer": "loopgate-rsi-fast.timer",
        "sink": "telemetry/rsi_cycle_ledger.jsonl",
        "sla_hours": 6.0,
        "zero_output_patterns": [r'"written"\s*:\s*0\b', r"\bwritten[=:]\s*0\b"],
    },
    {
        "service": "loopgate-rsi-nightly.service",
        "timer": "loopgate-rsi-nightly.timer",
        "sink": "trainloop-intake/failure_recovery_dpo.jsonl",
        "sla_hours": 6.0,
        "zero_output_patterns": [r'"status"\s*:\s*"deferred_gpu0_busy"'],
    },
    {
        "service": "axon-superopt-worker.service",
        "timer": "axon-superopt-worker.timer",
        "sink": "telemetry/superopt_worker_ledger.jsonl",
        "sla_hours": 12.0,
        "zero_output_patterns": [r"\bprocessed=0\b", r"\bwins=0\b", r'"written"\s*:\s*0\b'],
        "ignore_patterns": [r"\bdeferred_non_c=[1-9]\d*\b", r"\bprocessed=[1-9]\d*\b"],
    },
    {
        "service": "axon-superopt-pr-factory.service",
        "timer": "axon-superopt-pr-factory.timer",
        "sink": "telemetry/superopt_pr_factory_ledger.jsonl",
        "sla_hours": 12.0,
        "zero_output_patterns": [r"\bstatus=failed_micode\b", r"\bstatus=failed_worktree\b"],
    },
    {
        "service": "axon-rsi-telemetry-capture.service",
        "timer": "axon-rsi-telemetry-capture.timer",
        "sink": "telemetry/pipeline_spans.jsonl",
        "sla_hours": 6.0,
        "zero_output_patterns": [r'"written"\s*:\s*0\b'],
    },
    {
        "service": "axon-looped-v5-rsi.service",
        "timer": "axon-looped-v5-rsi.timer",
        "sink": "telemetry/looped_rsi_ledger.jsonl",
        "sla_hours": 6.0,
        "zero_output_patterns": [r'"written"\s*:\s*0\b'],
    },
    {
        "service": "axon-auto-upgrade.service",
        "timer": "axon-auto-upgrade.timer",
        "sink": "telemetry/auto_upgrade_ledger.jsonl",
        "sla_hours": 2.0,
        "zero_output_patterns": [],
    },
    {
        "service": "axon-metrics-hourly.service",
        "timer": "axon-metrics-hourly.timer",
        "sink": "telemetry/hourly_metrics_ledger.jsonl",
        "sla_hours": 3.0,
        "zero_output_patterns": [],
    },
    {
        "service": "axon-fleet-rsi-sync.service",
        "timer": "axon-fleet-rsi-sync.timer",
        "sink": "telemetry/fleet_rsi_sync_ledger.jsonl",
        "sla_hours": 6.0,
        "zero_output_patterns": [],
    },
    {
        "service": "axon-agy-harvester.service",
        "timer": "axon-agy-harvester.timer",
        "sink": "looped_coder_data/agy_frontier/agy_frontier_dapo_pairs.jsonl",
        "sla_hours": 12.0,
        "zero_output_patterns": [],
    },
    {
        "service": "axon-autoresearch.service",
        "timer": "axon-autoresearch.timer",
        "sink": "telemetry/autoresearch_axon_ledger.jsonl",
        "sla_hours": 12.0,
        "zero_output_patterns": [],
    },
    {
        "service": "axon-compiler-curriculum.service",
        "timer": "axon-compiler-curriculum.timer",
        "sink": "telemetry/COMPILER_CURRICULUM_REPORT.md",
        "sla_hours": 12.0,
        "zero_output_patterns": [],
    },
    {
        "service": "axon-forge-telemetry-daily.service",
        "timer": "axon-forge-telemetry-daily.timer",
        "sink": "telemetry/daily_trend.jsonl",
        "sla_hours": 30.0,
        "zero_output_patterns": [],
    },
    {
        "service": "cere-nightly-gpu.service",
        "timer": "cere-nightly-gpu.timer",
        "sink": None,
        "sla_hours": 30.0,
        "zero_output_patterns": [],
    },
    {
        "service": "cere-math-rsi.service",
        "timer": "cere-math-rsi.timer",
        "sink": "telemetry/cere_math_telemetry.jsonl",
        "sla_hours": 6.0,
        "zero_output_patterns": [r'"all_pass"\s*:\s*false\b', r'"verify_all_pass"\s*:\s*false\b'],
    },
)

UNIT_FILTER_RE = re.compile(
    r"(axon|loopgate|cere|forge|rsi|trainloop)", re.IGNORECASE
)

SEVERITY_ORDER = {"critical": 0, "high": 1, "warn": 2, "info": 3}

CmdRunner = Callable[[list[str], int], tuple[int, str, str]]


@dataclasses.dataclass
class Finding:
    finding_id: str
    category: str
    severity: str  # critical | high | warn | info
    unit_or_sink: str
    summary: str
    evidence: dict[str, Any] = dataclasses.field(default_factory=dict)
    recommended_action: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def format_timestamps(now_utc: dt.datetime | None = None) -> tuple[str, str]:
    now = now_utc or dt.datetime.now(UTC_TZ)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC_TZ)
    now_et = now.astimezone(ET_TZ)
    return (
        now.astimezone(UTC_TZ).strftime("%Y-%m-%dT%H:%M:%SZ"),
        now_et.strftime("%Y-%m-%d %H:%M:%S %Z"),
    )


def default_cmd_runner(argv: list[str], timeout: int = 15) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 127, "", str(exc)


def list_rsi_timers(runner: CmdRunner = default_cmd_runner) -> list[dict[str, str]]:
    """Return active/loaded Axon/Loopgate/CERE RSI timers from systemctl."""
    rc, out, _ = runner(
        ["systemctl", "list-timers", "--all", "--no-pager", "--no-legend"],
        15,
    )
    if rc != 0 or not out.strip():
        return []
    timers: list[dict[str, str]] = []
    for line in out.splitlines():
        line = line.strip()
        if not line or not UNIT_FILTER_RE.search(line):
            continue
        parts = line.split()
        unit = ""
        activates = ""
        for tok in parts:
            if tok.endswith(".timer"):
                unit = tok
            elif tok.endswith(".service"):
                activates = tok
        if unit:
            timers.append(
                {
                    "timer": unit,
                    "service": activates or unit.replace(".timer", ".service"),
                    "raw": line,
                }
            )
    return timers


def get_unit_status(
    unit: str, runner: CmdRunner = default_cmd_runner
) -> dict[str, Any]:
    """Read key systemd properties for a unit via `systemctl show` (read-only)."""
    props = [
        "LoadState",
        "ActiveState",
        "SubState",
        "Result",
        "ExecMainStatus",
        "ExecMainCode",
        "ExecMainExitTimestamp",
        "UnitFileState",
    ]
    argv = ["systemctl", "show", unit]
    for p in props:
        argv.extend(["-p", p])
    rc, out, err = runner(argv, 10)
    info: dict[str, Any] = {
        "unit": unit,
        "query_ok": rc == 0,
        "error": err.strip() if rc != 0 else "",
    }
    for line in out.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            info[k.strip()] = v.strip()
    try:
        info["exec_main_status_int"] = int(info.get("ExecMainStatus", "0") or 0)
    except ValueError:
        info["exec_main_status_int"] = -1
    return info


def get_journal_lines(
    unit: str, lines: int = 80, runner: CmdRunner = default_cmd_runner
) -> list[str]:
    """Fetch recent journal lines for a unit (read-only)."""
    rc, out, _ = runner(
        ["journalctl", "-u", unit, "-n", str(lines), "--no-pager", "-o", "short-iso"],
        15,
    )
    if rc != 0 or not out:
        return []
    return [ln for ln in out.splitlines() if ln.strip()]


def inspect_sink_file(
    path: Path, now_utc: dt.datetime, sla_hours: float
) -> dict[str, Any]:
    """Inspect a single sink file's existence, byte size, line count, and age."""
    if not path.exists():
        return {
            "path": str(path),
            "exists": False,
            "size_bytes": 0,
            "age_hours": None,
            "mtime_utc": None,
            "mtime_et": None,
            "sla_hours": sla_hours,
            "stale": True,
            "zero_bytes": True,
        }
    try:
        st = path.stat()
    except OSError as exc:
        return {
            "path": str(path),
            "exists": False,
            "size_bytes": 0,
            "age_hours": None,
            "error": str(exc),
            "sla_hours": sla_hours,
            "stale": True,
            "zero_bytes": True,
        }
    mtime_dt = dt.datetime.fromtimestamp(st.st_mtime, tz=UTC_TZ)
    age_h = max(0.0, (now_utc - mtime_dt).total_seconds() / 3600.0)
    mtime_utc, mtime_et = format_timestamps(mtime_dt)
    return {
        "path": str(path),
        "exists": True,
        "size_bytes": st.st_size,
        "age_hours": round(age_h, 2),
        "mtime_utc": mtime_utc,
        "mtime_et": mtime_et,
        "sla_hours": sla_hours,
        "stale": age_h > sla_hours,
        "zero_bytes": st.st_size == 0,
    }


def parse_jsonl_tail(path: Path, max_lines: int = 200) -> list[dict[str, Any]]:
    """Read up to the last `max_lines` valid JSON objects from a JSONL file."""
    if not path.is_file():
        return []
    try:
        raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    out: list[dict[str, Any]] = []
    for ln in raw_lines[-max_lines:]:
        ln = ln.strip()
        if not ln:
            continue
        try:
            obj = json.loads(ln)
            if isinstance(obj, dict):
                out.append(obj)
        except json.JSONDecodeError:
            continue
    return out


def count_trailing_matches(
    lines: list[str],
    patterns: list[str],
    ignore_patterns: list[str] | None = None,
) -> tuple[int, list[str]]:
    """Count consecutive matching output events from the tail of a unit journal.

    Filters out systemd lifecycle boilerplate (`Starting ...`, `Finished ...`,
    `Deactivated successfully`) so we look at actual script payload lines.
    """
    if not patterns or not lines:
        return 0, []
    compiled = [re.compile(p) for p in patterns]
    compiled_ignore = [re.compile(p) for p in (ignore_patterns or [])]
    payload_lines = [
        ln
        for ln in lines
        if not (
            "systemd[" in ln
            and (
                "Starting " in ln
                or "Finished " in ln
                or "Deactivated successfully" in ln
                or "Consumed " in ln
            )
        )
    ]
    # Group multi-line JSON blocks or per-run lines by detecting run markers or
    # scanning payload lines matching either the target pattern or any run summary.
    # For single-line JSON/log tools (like axon-local-distill, axon-superopt-worker),
    # each payload line is one run. For multi-line JSON (like loopgate-rsi-nightly),
    # look specifically at `"status":` lines if present.
    matched_runs: list[str] = []
    status_lines = [
        ln
        for ln in payload_lines
        if '"status"' in ln or '"written"' in ln or "wins=" in ln or "status=" in ln
    ]
    candidates = status_lines if status_lines else payload_lines
    consecutive = 0
    for ln in reversed(candidates):
        if any(rx.search(ln) for rx in compiled) and not any(rx.search(ln) for rx in compiled_ignore):
            consecutive += 1
            matched_runs.append(ln[-180:])
        else:
            break
    return consecutive, matched_runs[:5]


def check_green_exit0_zombies(
    forge_dir: Path,
    now_utc: dt.datetime,
    default_sla_hours: float,
    zero_run_threshold: int,
    unit_statuses: dict[str, dict[str, Any]],
    journals: dict[str, list[str]],
    findings: list[Finding],
) -> list[dict[str, Any]]:
    """Detector (a): rc=0 loops whose sink hasn't grown > SLA or repeatedly emit 0 output."""
    loop_reports: list[dict[str, Any]] = []
    for cfg in MONITORED_LOOPS:
        svc = cfg["service"]
        uinfo = unit_statuses.get(svc, {})
        load_state = uinfo.get("LoadState", "unknown")
        if load_state == "not-found":
            continue
        rc_val = uinfo.get("exec_main_status_int", 0)
        result = uinfo.get("Result", "")
        is_green_exit0 = (rc_val == 0) and (result in ("success", ""))

        sink_rel = cfg.get("sink")
        sla_h = float(cfg.get("sla_hours") or default_sla_hours)
        sink_info: dict[str, Any] | None = None
        if sink_rel:
            sink_info = inspect_sink_file(forge_dir / sink_rel, now_utc, sla_h)

        jlines = journals.get(svc, [])
        patterns = list(cfg.get("zero_output_patterns") or [])
        ignore_patterns = list(cfg.get("ignore_patterns") or [])
        consec_zero, sample_lines = count_trailing_matches(jlines, patterns, ignore_patterns)

        status = "healthy"
        if not is_green_exit0:
            status = "failed"
        elif sink_info and sink_info["stale"]:
            status = "zombie_stale_sink"
            findings.append(
                Finding(
                    finding_id=f"zombie-stale-{svc}",
                    category="green_exit0_zombie",
                    severity="high",
                    unit_or_sink=f"{svc} -> {sink_rel}",
                    summary=(
                        f"{svc} exited rc=0 ({result or 'ok'}), but sink {sink_rel} "
                        f"has not grown in {sink_info['age_hours']}h (SLA {sla_h}h; "
                        f"size={sink_info['size_bytes']}B)"
                    ),
                    evidence={
                        "service": svc,
                        "exec_main_status": rc_val,
                        "last_exit": uinfo.get("ExecMainExitTimestamp", ""),
                        "sink": sink_info,
                    },
                    recommended_action=(
                        f"Inspect `journalctl -u {svc} -n 40` for silent no-op guards, "
                        f"empty upstream queues, or skipped inputs."
                    ),
                )
            )

        if is_green_exit0 and consec_zero >= zero_run_threshold:
            if status == "healthy":
                status = "zombie_zero_output"
            # Avoid duplicating loopgate-rsi-nightly deferred_gpu0_busy (handled by Detector c)
            if svc != "loopgate-rsi-nightly.service":
                findings.append(
                    Finding(
                        finding_id=f"zombie-zero-output-{svc}",
                        category="green_exit0_zombie",
                        severity="high",
                        unit_or_sink=svc,
                        summary=(
                            f"{svc} exited rc=0 with {consec_zero} consecutive zero-output "
                            f"runs (threshold >= {zero_run_threshold})"
                        ),
                        evidence={
                            "service": svc,
                            "consecutive_zero_runs": consec_zero,
                            "samples": sample_lines[:3],
                        },
                        recommended_action=(
                            f"Check why {svc} is exiting 0 while producing 0 rows/wins "
                            f"(e.g., upstream filter, language mismatch, or guard lock)."
                        ),
                    )
                )

        loop_reports.append(
            {
                "service": svc,
                "timer": cfg.get("timer"),
                "load_state": load_state,
                "active_state": uinfo.get("ActiveState", ""),
                "result": result,
                "exec_main_status": rc_val,
                "last_exit": uinfo.get("ExecMainExitTimestamp", ""),
                "sink": sink_rel,
                "sink_info": sink_info,
                "consecutive_zero_output_runs": consec_zero,
                "health": status,
            }
        )
    return loop_reports


def check_zero_byte_sinks(
    forge_dir: Path,
    now_utc: dt.datetime,
    default_sla_hours: float,
    findings: list[Finding],
) -> list[dict[str, Any]]:
    """Detector (b): Flag any expected DPO/telemetry sink at 0 bytes (or missing), plus any 0B jsonl."""
    zero_sinks: list[dict[str, Any]] = []
    seen_paths: set[str] = set()

    for rel in EXPECTED_NONEMPTY_SINKS:
        p = forge_dir / rel
        seen_paths.add(str(p))
        info = inspect_sink_file(p, now_utc, DEFAULT_SINK_SLA_HOURS.get(rel, default_sla_hours))
        if not info["exists"] or info["zero_bytes"]:
            zero_sinks.append({"rel_path": rel, "expected": True, **info})
            findings.append(
                Finding(
                    finding_id=f"zero-byte-sink-{rel.replace('/', '_')}",
                    category="zero_byte_sink",
                    severity="critical" if "dpo" in rel.lower() else "high",
                    unit_or_sink=rel,
                    summary=(
                        f"Expected RSI sink `{rel}` is "
                        f"{'MISSING' if not info['exists'] else '0 bytes (empty)'}"
                    ),
                    evidence=info,
                    recommended_action=(
                        f"Verify producer loop writing to `{p}`; a 0-byte DPO/telemetry sink "
                        f"indicates a silent pipeline break or unpopulated harvester."
                    ),
                )
            )

    # Also scan trainloop-intake/*.jsonl and telemetry/*.jsonl for any unexpected 0-byte files.
    for subdir in ("trainloop-intake", "telemetry"):
        d = forge_dir / subdir
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.jsonl")):
            if str(p) in seen_paths:
                continue
            try:
                sz = p.stat().st_size
            except OSError:
                continue
            if sz == 0:
                rel = f"{subdir}/{p.name}"
                info = inspect_sink_file(p, now_utc, default_sla_hours)
                zero_sinks.append({"rel_path": rel, "expected": False, **info})
                findings.append(
                    Finding(
                        finding_id=f"zero-byte-discovered-{rel.replace('/', '_')}",
                        category="zero_byte_sink",
                        severity="warn",
                        unit_or_sink=rel,
                        summary=f"Discovered 0-byte JSONL sink `{rel}`",
                        evidence=info,
                        recommended_action=f"Check whether `{rel}` producer is active or deprecated.",
                    )
                )
    return zero_sinks


def check_loopgate_nightly_deferrals(
    forge_dir: Path,
    journals: dict[str, list[str]],
    defer_threshold: int,
    findings: list[Finding],
) -> dict[str, Any]:
    """Detector (c): Consecutive `deferred_gpu0_busy` runs (>= 3) on `loopgate-rsi-nightly`."""
    svc = "loopgate-rsi-nightly.service"
    jlines = journals.get(svc, [])
    consec_journal, samples = count_trailing_matches(
        jlines, [r'"status"\s*:\s*"deferred_gpu0_busy"', r"deferred_gpu0_busy"]
    )

    # Also cross-check rsi_cycle_ledger.jsonl for nightly deferred_gpu0_busy records.
    ledger_rows = parse_jsonl_tail(forge_dir / "telemetry" / "rsi_cycle_ledger.jsonl", 100)
    nightly_rows = [
        r for r in ledger_rows if str(r.get("mode", "")).lower() == "nightly"
    ]
    consec_ledger = 0
    for r in reversed(nightly_rows):
        st = str(r.get("status", "")).lower()
        reason = str(r.get("lora_skip_reason", "")).lower()
        if "deferred_gpu0_busy" in st or "gpu0_vram_busy" in reason:
            consec_ledger += 1
        else:
            break

    consecutive = max(consec_journal, consec_ledger)
    # Extract last GPU0 VRAM reason if present
    last_reason = ""
    for ln in reversed(jlines):
        if "lora_skip_reason" in ln or "gpu0_vram_busy" in ln:
            last_reason = ln.strip()[-160:]
            break

    summary_dict = {
        "service": svc,
        "consecutive_deferred_journal": consec_journal,
        "consecutive_deferred_ledger": consec_ledger,
        "consecutive_deferred_max": consecutive,
        "threshold": defer_threshold,
        "last_reason": last_reason,
    }
    if consecutive >= defer_threshold:
        findings.append(
            Finding(
                finding_id="loopgate-nightly-deferred-gpu0-busy",
                category="consecutive_deferred_gpu0_busy",
                severity="high",
                unit_or_sink=svc,
                summary=(
                    f"{svc} has {consecutive} consecutive `deferred_gpu0_busy` runs "
                    f"(threshold >= {defer_threshold}); nightly LoRA consolidation is starved"
                ),
                evidence={**summary_dict, "samples": samples[:3]},
                recommended_action=(
                    "Coordinate GPU0 preemption/drain window with `cere-inkling-dev.service` "
                    "or verify the nightly GPU0 reservation ticket before consolidation."
                ),
            )
        )
    return summary_dict


def check_auto_upgrade_health(
    forge_dir: Path,
    skip_threshold: int,
    findings: list[Finding],
) -> dict[str, Any]:
    """Detector (d): `axon-auto-upgrade` head/watch-path drift or `skipped_not_built` persistence."""
    ledger_path = forge_dir / "telemetry" / "auto_upgrade_ledger.jsonl"
    deployed_shas_path = forge_dir / "telemetry" / "last_deployed_shas.json"
    rows = parse_jsonl_tail(ledger_path, 40)
    last_deployed: dict[str, str] = {}
    if deployed_shas_path.is_file():
        try:
            raw = json.loads(deployed_shas_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                last_deployed = {str(k): str(v) for k, v in raw.items()}
        except (OSError, json.JSONDecodeError):
            pass

    if not rows:
        findings.append(
            Finding(
                finding_id="auto-upgrade-ledger-empty",
                category="auto_upgrade_drift",
                severity="high",
                unit_or_sink="telemetry/auto_upgrade_ledger.jsonl",
                summary="auto_upgrade_ledger.jsonl is missing or has no parseable entries",
                evidence={"path": str(ledger_path)},
                recommended_action="Check `axon-auto-upgrade.service` logs and timer.",
            )
        )
        return {"rows_inspected": 0, "components": {}}

    # Track per-component status streaks across ledger runs.
    comp_history: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        for c in row.get("components") or []:
            if not isinstance(c, dict) or not c.get("component"):
                continue
            cname = str(c["component"])
            comp_history.setdefault(cname, []).append(c)

    comp_summary: dict[str, Any] = {}
    for cname, hist in sorted(comp_history.items()):
        latest = hist[-1]
        latest_status = str(latest.get("status", "unknown"))
        latest_detail = str(latest.get("detail", ""))
        latest_head = str(latest.get("head", ""))

        consec_skipped = 0
        for c in reversed(hist):
            if str(c.get("status", "")) == "skipped_not_built":
                consec_skipped += 1
            else:
                break

        consec_failed = 0
        for c in reversed(hist):
            if str(c.get("status", "")).startswith("failed"):
                consec_failed += 1
            else:
                break

        consec_deferred_busy = 0
        for c in reversed(hist):
            if str(c.get("status", "")) == "deferred_busy":
                consec_deferred_busy += 1
            else:
                break

        deployed_sha = last_deployed.get(cname, "")
        head_drift = bool(
            deployed_sha
            and latest_head
            and deployed_sha != latest_head
            and latest_status not in ("deployed",)
        )

        comp_summary[cname] = {
            "latest_status": latest_status,
            "latest_detail": latest_detail[:180],
            "latest_head": latest_head[:12],
            "last_deployed_sha": deployed_sha[:12],
            "head_drift": head_drift,
            "consecutive_skipped_not_built": consec_skipped,
            "consecutive_failed": consec_failed,
            "consecutive_deferred_busy": consec_deferred_busy,
        }

        if consec_skipped >= skip_threshold:
            findings.append(
                Finding(
                    finding_id=f"auto-upgrade-skipped-not-built-{cname}",
                    category="auto_upgrade_drift",
                    severity="high",
                    unit_or_sink=f"axon-auto-upgrade:{cname}",
                    summary=(
                        f"axon-auto-upgrade component `{cname}` stuck in `skipped_not_built` "
                        f"for {consec_skipped} consecutive runs ({latest_detail[:120]})"
                    ),
                    evidence=comp_summary[cname],
                    recommended_action=(
                        f"Rebuild or repin artifact/library hash for `{cname}` so auto-upgrade "
                        f"can deploy HEAD {latest_head[:12]}."
                    ),
                )
            )
        elif consec_failed >= 1:
            findings.append(
                Finding(
                    finding_id=f"auto-upgrade-failed-{cname}",
                    category="auto_upgrade_drift",
                    severity="high",
                    unit_or_sink=f"axon-auto-upgrade:{cname}",
                    summary=(
                        f"axon-auto-upgrade component `{cname}` failing ({latest_status}, "
                        f"{consec_failed} consecutive runs): {latest_detail[:120]}"
                    ),
                    evidence=comp_summary[cname],
                    recommended_action=f"Check auto-upgrade test/build failure for `{cname}`.",
                )
            )
        elif head_drift:
            # Distinguishes harmless watch-path non-match vs real drift
            is_watch_path_skip = "none in watch paths" in latest_detail.lower() or "outside" in latest_detail.lower()
            sev = "info" if is_watch_path_skip else "warn"
            if not is_watch_path_skip or consec_deferred_busy >= skip_threshold:
                findings.append(
                    Finding(
                        finding_id=f"auto-upgrade-head-drift-{cname}",
                        category="auto_upgrade_drift",
                        severity=sev if consec_deferred_busy < skip_threshold else "warn",
                        unit_or_sink=f"axon-auto-upgrade:{cname}",
                        summary=(
                            f"axon-auto-upgrade component `{cname}` head drift: "
                            f"HEAD {latest_head[:12]} != deployed {deployed_sha[:12]} "
                            f"(status={latest_status}: {latest_detail[:100]})"
                        ),
                        evidence=comp_summary[cname],
                        recommended_action=(
                            f"Verify watch-path config or deferred busy lock for `{cname}`."
                        ),
                    )
                )
        elif is_watch_path_only := ("none in watch paths" in latest_detail.lower() and deployed_sha and latest_head and deployed_sha != latest_head):
            # Already handled above when head_drift True
            _ = is_watch_path_only

    return {
        "rows_inspected": len(rows),
        "latest_finished_utc": rows[-1].get("finished_utc", ""),
        "components": comp_summary,
    }


def check_cere_nightly_and_unit_failures(
    unit_statuses: dict[str, dict[str, Any]],
    findings: list[Finding],
) -> list[dict[str, Any]]:
    """Detector (e): Non-zero exit status on `cere-nightly-gpu` and any monitored RSI unit."""
    failures: list[dict[str, Any]] = []
    for unit, info in sorted(unit_statuses.items()):
        if info.get("LoadState") == "not-found":
            continue
        rc_val = info.get("exec_main_status_int", 0)
        result = str(info.get("Result", ""))
        active = str(info.get("ActiveState", ""))
        is_failed = rc_val != 0 or result not in ("", "success") or active == "failed"
        if not is_failed:
            continue
        is_cere_nightly = unit == "cere-nightly-gpu.service"
        entry = {
            "unit": unit,
            "exec_main_status": rc_val,
            "result": result,
            "active_state": active,
            "last_exit": info.get("ExecMainExitTimestamp", ""),
        }
        nightly_detail = ""
        if is_cere_nightly:
            nightly_dir = Path("/home/cklaus/projects/aicoding/cere/wt/tmp/nightly")
            if nightly_dir.is_dir():
                jsons = sorted(nightly_dir.glob("20*.json"))
                if jsons:
                    try:
                        nd = json.loads(jsons[-1].read_text(encoding="utf-8"))
                        suites = nd.get("suites") if isinstance(nd, dict) else (nd if isinstance(nd, list) else [])
                        if isinstance(suites, list):
                            n_pass = sum(1 for s in suites if isinstance(s, dict) and s.get("rc") == 0)
                            failed_names = [str(s.get("suite") or s.get("name")) for s in suites if isinstance(s, dict) and s.get("rc") == 1]
                            refused_names = [str(s.get("suite") or s.get("name")) for s in suites if isinstance(s, dict) and s.get("rc") == 3]
                            entry["nightly_report"] = str(jsons[-1])
                            entry["nightly_pass"] = n_pass
                            entry["nightly_failed_suites"] = failed_names[:10]
                            entry["nightly_refused_suites"] = refused_names[:10]
                            nightly_detail = f" [pass={n_pass}, fail={failed_names[:5]}, refused={len(refused_names)}]"
                    except Exception:
                        pass
        failures.append(entry)
        findings.append(
            Finding(
                finding_id=f"nonzero-exit-{unit}",
                category="cere_nightly_gpu_failure" if is_cere_nightly else "unit_nonzero_exit",
                severity="critical" if is_cere_nightly else "high",
                unit_or_sink=unit,
                summary=(
                    f"{unit} last exited with non-zero status rc={rc_val} "
                    f"(Result={result or 'unknown'}, ActiveState={active}, "
                    f"exit={info.get('ExecMainExitTimestamp', 'unknown')}){nightly_detail}"
                ),
                evidence=entry,
                recommended_action=(
                    f"Inspect failing suite logs in /home/cklaus/projects/aicoding/cere/wt/tmp/nightly/ "
                    f"or run `journalctl -u {unit} -n 60 --no-pager`."
                    if is_cere_nightly
                    else f"Run `journalctl -u {unit} -n 60 --no-pager` to diagnose failure."
                ),
            )
        )
    return failures


def check_superopt_lockfile(
    forge_dir: Path, findings: list[Finding]
) -> dict[str, Any]:
    """Check `telemetry/superopt.lock.json` integrity and WrongAcc==0 invariant."""
    lock_path = forge_dir / "telemetry" / "superopt.lock.json"
    if not lock_path.is_file():
        findings.append(
            Finding(
                finding_id="superopt-lockfile-missing",
                category="superopt_lockfile",
                severity="warn",
                unit_or_sink="telemetry/superopt.lock.json",
                summary="superopt.lock.json is missing",
                evidence={"path": str(lock_path)},
                recommended_action="Run axon_superopt_worker.py to regenerate lockfile.",
            )
        )
        return {"present": False, "entries_count": 0, "nonzero_wrong_acc": []}

    try:
        doc = json.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        findings.append(
            Finding(
                finding_id="superopt-lockfile-corrupt",
                category="superopt_lockfile",
                severity="critical",
                unit_or_sink="telemetry/superopt.lock.json",
                summary=f"superopt.lock.json failed to parse: {exc}",
                evidence={"path": str(lock_path), "error": str(exc)},
                recommended_action="Repair or restore telemetry/superopt.lock.json.",
            )
        )
        return {"present": True, "parse_error": str(exc), "entries_count": 0}

    entries = doc.get("entries")
    if isinstance(entries, dict):
        items = list(entries.items())
    elif isinstance(entries, list):
        items = [(str(i), v) for i, v in enumerate(entries)]
    else:
        items = []

    nonzero_wa: list[dict[str, Any]] = []
    for k, v in items:
        if not isinstance(v, dict):
            continue
        wa = v.get("wrong_acc", 0)
        try:
            wa_int = int(wa) if wa is not None else 0
        except (TypeError, ValueError):
            wa_int = 1
        if wa_int != 0:
            nonzero_wa.append(
                {"key": k, "fn_name": v.get("fn_name", ""), "wrong_acc": wa_int}
            )

    if nonzero_wa:
        findings.append(
            Finding(
                finding_id="superopt-lockfile-wrong-acc",
                category="superopt_lockfile",
                severity="critical",
                unit_or_sink="telemetry/superopt.lock.json",
                summary=(
                    f"superopt.lock.json contains {len(nonzero_wa)} entries with "
                    f"wrong_acc != 0 (correctness gate violation!)"
                ),
                evidence={"nonzero_wrong_acc": nonzero_wa},
                recommended_action="Quarantine offending entries immediately (WrongAcc must be 0).",
            )
        )

    return {
        "present": True,
        "schema_version": doc.get("schema_version"),
        "entries_count": len(items),
        "nonzero_wrong_acc": nonzero_wa,
    }


def check_cere_math_perf_regressions(
    forge_dir: Path, findings: list[Finding]
) -> dict[str, Any]:
    """Check `telemetry/cere_math_rsi_ledger.jsonl` for `cere_math_perf_regression` or verify failures."""
    ledger_path = forge_dir / "telemetry" / "cere_math_rsi_ledger.jsonl"
    if not ledger_path.is_file():
        return {
            "present": False,
            "rows_inspected": 0,
            "cere_math_perf_regression": False,
            "regressed_benchmarks": [],
            "latest_status": None,
        }

    rows = parse_jsonl_tail(ledger_path, 50)
    if not rows:
        return {
            "present": True,
            "rows_inspected": 0,
            "cere_math_perf_regression": False,
            "regressed_benchmarks": [],
            "latest_status": "empty",
        }

    latest = rows[-1]
    regressed: list[dict[str, Any]] = []
    raw_reg = latest.get("regressed_benchmarks")
    if isinstance(raw_reg, list):
        regressed = [r for r in raw_reg if isinstance(r, dict)]
    if not regressed:
        cmp_info = latest.get("bench_comparison")
        if isinstance(cmp_info, dict) and isinstance(cmp_info.get("rows"), list):
            regressed = [
                r
                for r in cmp_info["rows"]
                if isinstance(r, dict) and str(r.get("verdict") or "").upper() == "REGRESSED"
            ]

    is_regressed = bool(
        latest.get("cere_math_perf_regression")
        or str(latest.get("status") or "").lower() == "regressed"
        or str(latest.get("bench_overall_verdict") or "").upper() == "REGRESSED"
        or regressed
    )

    if is_regressed:
        names = [str(r.get("name") or "unknown") for r in regressed]
        detail_bits = [
            f"{r.get('name', '?')} ({r.get('delta_pct', '?')}% / +{r.get('delta_ms', '?')}ms)"
            for r in regressed[:5]
        ]
        summary = (
            f"cere-math performance regression detected in latest RSI cycle "
            f"({len(regressed) or 1} benchmark(s): {', '.join(detail_bits) if detail_bits else 'REGRESSED'})"
        )
        findings.append(
            Finding(
                finding_id="cere-math-perf-regression",
                category="cere_math_perf_regression",
                severity="high",
                unit_or_sink="telemetry/cere_math_rsi_ledger.jsonl",
                summary=summary,
                evidence={
                    "cycle_id": latest.get("cycle_id"),
                    "ts_utc": latest.get("ts_utc"),
                    "regressed_benchmarks": regressed,
                    "regressed_names": names,
                },
                recommended_action=(
                    "Inspect `telemetry/CERE_MATH_RSI_REPORT.md` and compare recent `crates/cere-math` "
                    "commits against `telemetry/cere_math_perf_baseline.json`."
                ),
            )
        )

    if latest.get("verify_all_pass") is False or latest.get("s2a_all_pass") is False:
        findings.append(
            Finding(
                finding_id="cere-math-verify-failed",
                category="cere_math_verify_failure",
                severity="critical",
                unit_or_sink="telemetry/cere_math_rsi_ledger.jsonl",
                summary=(
                    f"cere-math verification failed in latest RSI cycle "
                    f"(verify_all_pass={latest.get('verify_all_pass')}, s2a_all_pass={latest.get('s2a_all_pass')})"
                ),
                evidence={
                    "cycle_id": latest.get("cycle_id"),
                    "ts_utc": latest.get("ts_utc"),
                    "status": latest.get("status"),
                },
                recommended_action="Run `cere-math verify-all` / `cere-math software check-s2a --json` to inspect gate failure.",
            )
        )

    return {
        "present": True,
        "rows_inspected": len(rows),
        "latest_cycle_id": latest.get("cycle_id"),
        "latest_ts_utc": latest.get("ts_utc"),
        "latest_status": latest.get("status"),
        "verify_all_pass": latest.get("verify_all_pass"),
        "s2a_all_pass": latest.get("s2a_all_pass"),
        "cere_math_perf_regression": is_regressed,
        "regressed_benchmarks": regressed,
    }


DEFAULT_HARNESSBENCH_DIR = Path("/home/cklaus/projects/aicoding/harnessbench")
DEFAULT_COMPILEBENCH_DIR = Path("/home/cklaus/projects/aicoding/compilebench")
# Intentionally frozen snapshots excluded from daily harness-upgrade.ts auto-upgrades.
FROZEN_HARNESSBENCH_PINS = frozenset({"open-claude-code"})


def check_harnessbench_pin_freshness(
    *,
    harnessbench_dir: Path | None,
    now_utc: dt.datetime,
    findings: list[Finding],
    max_stale_days: float = 14.0,
) -> dict[str, Any]:
    """Detect HarnessBench pins stuck on patch-conflict/build-fail or stale > max_stale_days."""
    if harnessbench_dir is None or not harnessbench_dir.is_dir():
        return {"present": False, "stale_pins": [], "frozen_pins": [], "conflicted": []}
    pins_path = harnessbench_dir / "harness-pins.json"
    log_path = harnessbench_dir / ".bench-scratch" / "harness-upgrade.log"
    stale_pins: list[dict[str, Any]] = []
    frozen_pins: list[str] = []
    conflicted: list[dict[str, Any]] = []

    if pins_path.is_file():
        try:
            pins = json.loads(pins_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pins = {}
        if isinstance(pins, dict):
            for name, info in sorted(pins.items()):
                if not isinstance(info, dict):
                    continue
                if bool(info.get("frozen")) or name in FROZEN_HARNESSBENCH_PINS:
                    frozen_pins.append(name)
                    continue
                promoted_raw = str(info.get("promotedAt") or "").strip()
                if not promoted_raw:
                    continue
                try:
                    ts = dt.datetime.fromisoformat(promoted_raw.replace("Z", "+00:00"))
                    if ts.tzinfo is None:
                        ts = ts.replace(tzinfo=UTC_TZ)
                    age_days = (now_utc - ts.astimezone(UTC_TZ)).total_seconds() / 86400.0
                except ValueError:
                    continue
                if age_days > max_stale_days:
                    stale_pins.append({"harness": name, "age_days": round(age_days, 1), "sha": str(info.get("sha") or info.get("version") or "")[:12]})

    if log_path.is_file():
        try:
            lines = [ln.strip() for ln in log_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        except OSError:
            lines = []
        summary_lines = [ln for ln in lines if ln.startswith("harness-upgrade ")]
        if summary_lines:
            last_summary = summary_lines[-1]
            for tok in last_summary.split()[2:]:
                if "=" not in tok:
                    continue
                hname, hstatus = tok.split("=", 1)
                if hstatus in ("patch-conflict", "build-fail"):
                    conflicted.append({"harness": hname, "status": hstatus})

    if conflicted:
        names = ", ".join(f"{c['harness']}={c['status']}" for c in conflicted)
        findings.append(
            Finding(
                finding_id="harnessbench-upgrade-conflict",
                category="harnessbench_pin_stale",
                severity="warn",
                unit_or_sink="harnessbench/harness-pins.json",
                summary=f"HarnessBench auto-upgrade blocked on {len(conflicted)} harness(es): {names}",
                evidence={"conflicted": conflicted},
                recommended_action="Rebase failing patches in harnessbench/patches/<harness>/ and run `bin/harness-upgrade.ts --only <harness>`.",
            )
        )
    if stale_pins:
        names = ", ".join(f"{s['harness']} ({s['age_days']}d)" for s in stale_pins)
        findings.append(
            Finding(
                finding_id="harnessbench-pins-stale",
                category="harnessbench_pin_stale",
                severity="warn",
                unit_or_sink="harnessbench/harness-pins.json",
                summary=f"{len(stale_pins)} HarnessBench pin(s) older than {int(max_stale_days)}d: {names}",
                evidence={"stale_pins": stale_pins, "max_stale_days": max_stale_days},
                recommended_action="Run `harnessbench/bin/harness-upgrade-cron.sh` to refresh stale harness pins.",
            )
        )
    return {"present": True, "stale_pins": stale_pins, "frozen_pins": frozen_pins, "conflicted": conflicted}


def check_compilebench_freshness(
    *,
    compilebench_dir: Path | None,
    now_utc: dt.datetime,
    findings: list[Finding],
    max_age_hours: float = 48.0,
    min_records: int = 16,
) -> dict[str, Any]:
    """Detect stale or sparse CompileBench results/latest-full baseline."""
    if compilebench_dir is None or not compilebench_dir.is_dir():
        return {"present": False}
    latest_full = compilebench_dir / "results" / "latest-full"
    if not latest_full.exists():
        findings.append(
            Finding(
                finding_id="compilebench-latest-full-missing",
                category="compilebench_stale",
                severity="warn",
                unit_or_sink="compilebench/results/latest-full",
                summary="CompileBench results/latest-full symlink is missing",
                evidence={"path": str(latest_full)},
                recommended_action="Run `systemctl start axon-compilebench-nightly.service` to populate results/latest-full.",
            )
        )
        return {"present": True, "exists": False}
    try:
        resolved = latest_full.resolve()
        records = list((resolved / "records").glob("*.json")) if (resolved / "records").is_dir() else []
        mtime = dt.datetime.fromtimestamp(resolved.stat().st_mtime, tz=UTC_TZ)
        age_hours = (now_utc - mtime).total_seconds() / 3600.0
    except OSError:
        return {"present": True, "exists": False}
    if age_hours > max_age_hours or len(records) < min_records:
        findings.append(
            Finding(
                finding_id="compilebench-latest-full-stale",
                category="compilebench_stale",
                severity="warn",
                unit_or_sink="compilebench/results/latest-full",
                summary=(
                    f"CompileBench results/latest-full ({resolved.name}) is "
                    f"{age_hours:.1f}h old with {len(records)} records "
                    f"(SLA: <={max_age_hours:.0f}h, >={min_records} records)"
                ),
                evidence={"run_dir": resolved.name, "age_hours": round(age_hours, 2), "records": len(records)},
                recommended_action="Run `systemctl start axon-compilebench-nightly.service` to refresh results/latest-full.",
            )
        )
    return {"present": True, "exists": True, "run_dir": resolved.name, "age_hours": round(age_hours, 2), "records": len(records)}


def check_shm_and_tmp_headroom(
    *,
    findings: list[Finding],
    min_shm_free_mb: float = 512.0,
    min_tmp_free_mb: float = 2048.0,
    paths: tuple[tuple[str, float], ...] = (("/dev/shm", 512.0), ("/tmp", 2048.0)),
) -> dict[str, Any]:
    """Preflight check on /dev/shm and /tmp free headroom so WeightLab/CompileBench never OOM/ENOSPC."""
    out: dict[str, Any] = {}
    for mount_path, threshold_mb in paths:
        if not Path(mount_path).exists():
            continue
        try:
            st = os.statvfs(mount_path)
            free_mb = round((st.f_bavail * st.f_frsize) / (1024.0 * 1024.0), 1)
            total_mb = round((st.f_blocks * st.f_frsize) / (1024.0 * 1024.0), 1)
        except OSError:
            continue
        eff_min = min_shm_free_mb if mount_path == "/dev/shm" else (min_tmp_free_mb if mount_path == "/tmp" else threshold_mb)
        ok = free_mb >= eff_min
        out[mount_path] = {"free_mb": free_mb, "total_mb": total_mb, "min_free_mb": eff_min, "ok": ok}
        if not ok:
            findings.append(
                Finding(
                    finding_id=f"headroom-low-{mount_path.strip('/').replace('/', '-')}",
                    category="storage_headroom",
                    severity="high",
                    unit_or_sink=mount_path,
                    summary=f"{mount_path} free space {free_mb:.1f} MB is below {eff_min:.0f} MB preflight threshold",
                    evidence=out[mount_path],
                    recommended_action=f"Run `systemctl start axon-cache-gc.service` and prune stale files under {mount_path}.",
                )
            )
    return out


def check_fusen_router_tool_canary(
    *,
    canary_url: str | None,
    findings: list[Finding],
    timeout_s: float = 3.0,
) -> dict[str, Any]:
    """Read-only probe of Fusen Router `/v1/fusen/tool-canary` endpoint."""
    if not canary_url:
        return {"checked": False}
    import urllib.request
    try:
        req = urllib.request.Request(canary_url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
        ok = bool(body.get("ok"))
        if not ok:
            findings.append(
                Finding(
                    finding_id="fusen-router-tool-canary-failed",
                    category="router_tool_canary",
                    severity="critical",
                    unit_or_sink="axon-fusen-router.service",
                    summary="Fusen Router /v1/fusen/tool-canary reported ok=false (tool-call translation broken)",
                    evidence={"url": canary_url, "body": body},
                    recommended_action="Inspect tools/forge_inkling_eval/fusen_router.py OpenAI tool adapter and run tests_fusen_router.py.",
                )
            )
        return {"checked": True, "ok": ok, "tier_tool_calls": body.get("tier_tool_calls") or {}}
    except Exception as exc:
        findings.append(
            Finding(
                finding_id="fusen-router-tool-canary-unreachable",
                category="router_tool_canary",
                severity="warn",
                unit_or_sink="axon-fusen-router.service",
                summary=f"Fusen Router /v1/fusen/tool-canary unreachable: {str(exc)[:120]}",
                evidence={"url": canary_url, "error": str(exc)[:200]},
                recommended_action="Check `systemctl status axon-fusen-router.service` and restart if needed.",
            )
        )
        return {"checked": True, "ok": False, "error": str(exc)[:160]}


def check_weightlab_health(
    *,
    health_url: str | None,
    findings: list[Finding],
    timeout_s: float = 3.0,
) -> dict[str, Any]:
    """Read-only probe of GPU 0 Warm WeightLab daemon `/healthz` endpoint."""
    if not health_url:
        return {"checked": False}
    import urllib.request
    try:
        req = urllib.request.Request(health_url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
        ok = bool(body.get("ok", True)) and str(body.get("status", "ok")).lower() in ("ok", "ready", "healthy")
        if not ok:
            findings.append(
                Finding(
                    finding_id="weightlab-health-unhealthy",
                    category="weightlab_health",
                    severity="high",
                    unit_or_sink="axon-forge-warm-weightlab.service",
                    summary=f"Warm WeightLab /healthz reported unhealthy status: {body}",
                    evidence={"url": health_url, "body": body},
                    recommended_action="Check `journalctl -u axon-forge-warm-weightlab.service -n 40` and restart if needed.",
                )
            )
        return {"checked": True, "ok": ok, "body": body}
    except Exception as exc:
        findings.append(
            Finding(
                finding_id="weightlab-health-unreachable",
                category="weightlab_health",
                severity="warn",
                unit_or_sink="axon-forge-warm-weightlab.service",
                summary=f"Warm WeightLab /healthz unreachable: {str(exc)[:120]}",
                evidence={"url": health_url, "error": str(exc)[:200]},
                recommended_action="Check `systemctl status axon-forge-warm-weightlab.service`.",
            )
        )
        return {"checked": True, "ok": False, "error": str(exc)[:160]}



def check_rlvr_contamination_audit(
    forge_dir: Path,
) -> dict[str, Any]:
    """Read-only fail-closed check of telemetry/rlvr_contamination_audit.json.

    If the file is missing, returns {"skipped": True, "status": "ok"} so hermetic
    temp tests pass cleanly. If present and unreadable, non-dict JSON, `clean is not True`,
    or `contamination_hits > 0`, returns {"status": "alert", "severity": "critical", ...}.
    """
    path = forge_dir / "telemetry" / "rlvr_contamination_audit.json"
    if not path.exists():
        return {"skipped": True, "status": "ok", "path": str(path)}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        return {
            "skipped": False,
            "status": "alert",
            "severity": "critical",
            "error": str(exc)[:160],
            "path": str(path),
            "evidence": {"error_type": type(exc).__name__, "error_msg": str(exc)[:200]},
        }
    if not isinstance(data, dict):
        return {
            "skipped": False,
            "status": "alert",
            "severity": "critical",
            "error": f"expected JSON object, got {type(data).__name__}",
            "path": str(path),
            "evidence": {"raw_type": type(data).__name__, "data_sample": str(data)[:100]},
        }
    clean = data.get("clean")
    try:
        contamination_hits = int(data.get("contamination_hits", 0) or 0)
    except (TypeError, ValueError):
        contamination_hits = -1
    if clean is not True or contamination_hits != 0:
        return {
            "skipped": False,
            "status": "alert",
            "severity": "critical",
            "path": str(path),
            "clean": clean,
            "contamination_hits": contamination_hits,
            "evidence": {"clean": clean, "contamination_hits": contamination_hits},
        }
    return {
        "skipped": False,
        "status": "ok",
        "path": str(path),
        "clean": True,
        "contamination_hits": 0,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render human-readable RSI_HEALTH_WATCHDOG.md with ET timestamps."""
    lines: list[str] = []
    overall = report["overall_status"].upper()
    counts = report["severity_counts"]
    lines.append(f"# Axon RSI Health Watchdog — {overall}")
    lines.append("")
    lines.append(f"- **Checked (ET):** `{report['ts_et']}` (`{report['ts_utc']}`)")
    lines.append(
        f"- **Findings:** `{report['finding_count']}` total "
        f"(critical=`{counts['critical']}`, high=`{counts['high']}`, "
        f"warn=`{counts['warn']}`, info=`{counts['info']}`)"
    )
    lines.append(
        f"- **Active RSI Timers Discovered:** `{len(report['active_timers'])}` | "
        f"**Superopt Lock Entries:** `{report['superopt_lock'].get('entries_count', 0)}` "
        f"(wrong_acc!=0: `{len(report['superopt_lock'].get('nonzero_wrong_acc', []))}`)"
    )
    lines.append("")

    lines.append("## Active Findings (Sorted by Severity)")
    lines.append("")
    if not report["findings"]:
        lines.append("_All monitored RSI loops, sinks, and units are healthy._")
    else:
        lines.append("| Severity | Category | Unit / Sink | Summary |")
        lines.append("|---|---|---|---|")
        for f in report["findings"]:
            sev = f["severity"].upper()
            cat = f["category"]
            target = f["unit_or_sink"].replace("|", "\\|")
            summ = f["summary"].replace("|", "\\|")
            lines.append(f"| **{sev}** | `{cat}` | `{target}` | {summ} |")
    lines.append("")

    lines.append("## Monitored RSI Loops & Sinks")
    lines.append("")
    lines.append("| Service | rc | Result | Sink | Size (B) | Age (h) / SLA (h) | Zero-Out Streak | Health |")
    lines.append("|---|---:|---|---|---:|---:|---:|---|")
    for lp in report["loops"]:
        si = lp.get("sink_info") or {}
        sz = si.get("size_bytes", "-") if si else "-"
        age = f"{si.get('age_hours', '-')}/{si.get('sla_hours', '-')}" if si else "-"
        lines.append(
            f"| `{lp['service']}` | `{lp['exec_main_status']}` | `{lp['result'] or '-'}` "
            f"| `{lp['sink'] or '-'}` | `{sz}` | `{age}` "
            f"| `{lp['consecutive_zero_output_runs']}` | `{lp['health']}` |"
        )
    lines.append("")

    lines.append("## Auto-Upgrade Component Health")
    lines.append("")
    au_comps = report["auto_upgrade"].get("components") or {}
    if au_comps:
        lines.append("| Component | Latest Status | HEAD | Deployed SHA | Skipped Streak | Detail |")
        lines.append("|---|---|---|---|---:|---|")
        for cname, cinfo in au_comps.items():
            detail = str(cinfo.get("latest_detail", "")).replace("|", "\\|")[:90]
            lines.append(
                f"| `{cname}` | `{cinfo['latest_status']}` | `{cinfo['latest_head'] or '-'}` "
                f"| `{cinfo['last_deployed_sha'] or '-'}` | `{cinfo['consecutive_skipped_not_built']}` "
                f"| {detail} |"
            )
    else:
        lines.append("_No auto_upgrade_ledger.jsonl component rows found._")
    lines.append("")

    lg = report["loopgate_nightly"]
    lines.append("## Loopgate Nightly GPU0 Deferral Monitor")
    lines.append("")
    lines.append(
        f"- Consecutive `deferred_gpu0_busy`: **`{lg['consecutive_deferred_max']}`** "
        f"(journal=`{lg['consecutive_deferred_journal']}`, ledger=`{lg['consecutive_deferred_ledger']}`, "
        f"threshold=`{lg['threshold']}`)"
    )
    if lg.get("last_reason"):
        lines.append(f"- Last reason: `{lg['last_reason']}`")
    lines.append("")

    cm = report.get("cere_math_rsi") or {}
    if cm.get("present"):
        lines.append("## CERE Math RSI Monitor")
        lines.append("")
        lines.append(
            f"- Latest status: **`{cm.get('latest_status') or '-'}`** | "
            f"`verify_all_pass={cm.get('verify_all_pass')}` | "
            f"`s2a_all_pass={cm.get('s2a_all_pass')}` | "
            f"`cere_math_perf_regression={cm.get('cere_math_perf_regression')}`"
        )
        lines.append("")
    return "\n".join(lines)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def check_metal_rsi_health(
    *,
    forge_dir: Path,
    now_utc: dt.datetime,
    findings: list[Finding],
    cycle_sla_hours: float = 3.0,
    evo_sla_hours: float = 2.0,
) -> dict[str, Any]:
    """Monitor Axon Metal RSI hourly cycle and Evo 30m harvester for freshness, status, and WrongAcc==0."""
    metal_dir = forge_dir / "metal_rsi"
    if not metal_dir.is_dir():
        return {"present": False, "skipped": True}
    cycle_p = metal_dir / "latest_cycle.json"
    evo_p = metal_dir / "evo_harvester_status.json"
    out: dict[str, Any] = {"present": True, "cycle": None, "evo_harvester": None}

    def _audit_status_file(path: Path, tag: str, sla_hours: float) -> dict[str, Any] | None:
        if not path.is_file():
            return None
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            findings.append(
                Finding(
                    finding_id=f"metal-rsi-{tag}-corrupt",
                    category="metal_rsi",
                    severity="high",
                    unit_or_sink=str(path),
                    summary=f"Axon Metal RSI status file corrupt: {exc}",
                    evidence={"path": str(path)},
                    recommended_action=f"Inspect and rerun {tag} service.",
                )
            )
            return {"error": str(exc)}
        age_h: float | None = None
        ts_raw = doc.get("ts_utc")
        if isinstance(ts_raw, str):
            try:
                ts_dt = dt.datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
                age_h = round((now_utc - ts_dt).total_seconds() / 3600.0, 2)
            except Exception:
                age_h = None
        wrong_acc = int(doc.get("wrong_acc", doc.get("total_wrong_acc", 0)) or 0)
        if wrong_acc != 0:
            findings.append(
                Finding(
                    finding_id=f"metal-rsi-{tag}-wrong-acc",
                    category="metal_rsi",
                    severity="critical",
                    unit_or_sink=str(path),
                    summary=f"Axon Metal RSI `{tag}` reported wrong_acc={wrong_acc}",
                    evidence={"path": str(path), "wrong_acc": wrong_acc},
                    recommended_action=f"Investigate `{tag}` kernel verification immediately.",
                )
            )
        if doc.get("status") == "FAIL" or doc.get("error"):
            findings.append(
                Finding(
                    finding_id=f"metal-rsi-{tag}-failed",
                    category="metal_rsi",
                    severity="high",
                    unit_or_sink=str(path),
                    summary=f"Axon Metal RSI `{tag}` failed: {doc.get('error') or doc.get('status')}",
                    evidence={"path": str(path), "status": doc.get("status"), "error": doc.get("error")},
                    recommended_action=f"Inspect `journalctl -u {tag}.service -n 50`.",
                )
            )
        if age_h is not None and age_h > sla_hours:
            findings.append(
                Finding(
                    finding_id=f"metal-rsi-{tag}-stale",
                    category="metal_rsi",
                    severity="warn",
                    unit_or_sink=str(path),
                    summary=f"Axon Metal RSI `{tag}` telemetry stale ({age_h}h > {sla_hours}h SLA)",
                    evidence={"path": str(path), "age_hours": age_h, "sla_hours": sla_hours},
                    recommended_action=f"Check `systemctl status {tag}.timer`.",
                )
            )
        return {
            "ts_utc": ts_raw,
            "age_hours": age_h,
            "wrong_acc": wrong_acc,
            "status": doc.get("status") or ("PASS" if not doc.get("error") else "FAIL"),
        }

    out["cycle"] = _audit_status_file(cycle_p, "axon-metal-rsi", cycle_sla_hours)
    out["evo_harvester"] = _audit_status_file(evo_p, "evo-metal-harvester", evo_sla_hours)
    return out


def run_watchdog(
    *,
    forge_dir: Path = DEFAULT_FORGE_DIR,
    default_sla_hours: float = 6.0,
    zero_run_threshold: int = 3,
    defer_threshold: int = 3,
    skip_threshold: int = 3,
    harnessbench_dir: Path | None = None,
    compilebench_dir: Path | None = None,
    runner: CmdRunner = default_cmd_runner,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Execute all watchdog detectors and assemble structured health report."""
    now = now_utc or dt.datetime.now(UTC_TZ)
    ts_utc, ts_et = format_timestamps(now)

    active_timers = list_rsi_timers(runner=runner)

    # Collect status & recent journals for all monitored loops + any extra discovered RSI services.
    units_to_check: list[str] = [cfg["service"] for cfg in MONITORED_LOOPS]
    for t in active_timers:
        svc = t.get("service", "")
        if svc and svc not in units_to_check:
            units_to_check.append(svc)

    unit_statuses: dict[str, dict[str, Any]] = {}
    journals: dict[str, list[str]] = {}
    monitored_set = {cfg["service"] for cfg in MONITORED_LOOPS}
    for u in units_to_check:
        unit_statuses[u] = get_unit_status(u, runner=runner)
        if u in monitored_set:
            journals[u] = get_journal_lines(u, lines=250, runner=runner)

    findings: list[Finding] = []

    loops = check_green_exit0_zombies(
        forge_dir=forge_dir,
        now_utc=now,
        default_sla_hours=default_sla_hours,
        zero_run_threshold=zero_run_threshold,
        unit_statuses=unit_statuses,
        journals=journals,
        findings=findings,
    )
    zero_sinks = check_zero_byte_sinks(
        forge_dir=forge_dir,
        now_utc=now,
        default_sla_hours=default_sla_hours,
        findings=findings,
    )
    loopgate_nightly = check_loopgate_nightly_deferrals(
        forge_dir=forge_dir,
        journals=journals,
        defer_threshold=defer_threshold,
        findings=findings,
    )
    auto_upgrade = check_auto_upgrade_health(
        forge_dir=forge_dir,
        skip_threshold=skip_threshold,
        findings=findings,
    )
    unit_failures = check_cere_nightly_and_unit_failures(
        unit_statuses=unit_statuses,
        findings=findings,
    )
    superopt_lock = check_superopt_lockfile(
        forge_dir=forge_dir,
        findings=findings,
    )
    cere_math_rsi = check_cere_math_perf_regressions(
        forge_dir=forge_dir,
        findings=findings,
    )
    resolved_hb = harnessbench_dir if harnessbench_dir is not None else (
        DEFAULT_HARNESSBENCH_DIR if forge_dir == DEFAULT_FORGE_DIR else None
    )
    resolved_cb = compilebench_dir if compilebench_dir is not None else (
        DEFAULT_COMPILEBENCH_DIR if forge_dir == DEFAULT_FORGE_DIR else None
    )
    harnessbench_freshness = check_harnessbench_pin_freshness(
        harnessbench_dir=resolved_hb,
        now_utc=now,
        findings=findings,
    )
    compilebench_freshness = check_compilebench_freshness(
        compilebench_dir=resolved_cb,
        now_utc=now,
        findings=findings,
    )
    headroom = check_shm_and_tmp_headroom(findings=findings)
    canary_url = (
        os.environ.get("FUSEN_TOOL_CANARY_URL", "http://127.0.0.1:18496/v1/fusen/tool-canary")
        if forge_dir == DEFAULT_FORGE_DIR
        else None
    )
    fusen_tool_canary = check_fusen_router_tool_canary(
        canary_url=canary_url,
        findings=findings,
    )
    weightlab_url = (
        os.environ.get("WEIGHTLAB_HEALTH_URL", "http://127.0.0.1:18495/healthz")
        if forge_dir == DEFAULT_FORGE_DIR
        else None
    )
    weightlab_health = check_weightlab_health(
        health_url=weightlab_url,
        findings=findings,
    )
    metal_rsi_health = check_metal_rsi_health(
        forge_dir=forge_dir,
        now_utc=now,
        findings=findings,
    )

    rlvr_contamination = check_rlvr_contamination_audit(forge_dir)
    if rlvr_contamination.get("status") == "alert" and not rlvr_contamination.get("skipped"):
        contamination_hits = rlvr_contamination.get("contamination_hits", 0)
        err = rlvr_contamination.get("error")
        summary = (
            f"RLVR contamination audit error: {err}"
            if err
            else f"RLVR contamination audit clean={rlvr_contamination.get('clean')} with contamination_hits={contamination_hits}"
        )
        evidence: dict[str, Any] = {"path": rlvr_contamination.get("path")}
        if err:
            evidence["error"] = err
        else:
            evidence["clean"] = rlvr_contamination.get("clean")
            evidence["contamination_hits"] = contamination_hits
        findings.append(
            Finding(
                finding_id="rlvr-contamination-critical",
                category="rlvr_contamination",
                severity="critical",
                unit_or_sink="telemetry/rlvr_contamination_audit.json",
                summary=summary,
                evidence=evidence,
                recommended_action="Inspect telemetry/rlvr_contamination_audit.json and rerun the RLVR contamination audit.",
            )
        )

    findings.sort(key=lambda f: (SEVERITY_ORDER.get(f.severity, 9), f.category, f.finding_id))
    sev_counts = {"critical": 0, "high": 0, "warn": 0, "info": 0}
    for f in findings:
        sev_counts[f.severity] = sev_counts.get(f.severity, 0) + 1

    if sev_counts["critical"] > 0:
        overall = "critical"
    elif sev_counts["high"] > 0:
        overall = "degraded"
    elif sev_counts["warn"] > 0:
        overall = "warn"
    else:
        overall = "healthy"

    return {
        "schema": SCHEMA,
        "ts_utc": ts_utc,
        "ts_et": ts_et,
        "overall_status": overall,
        "finding_count": len(findings),
        "severity_counts": sev_counts,
        "findings": [f.to_dict() for f in findings],
        "active_timers": active_timers,
        "loops": loops,
        "zero_byte_sinks": zero_sinks,
        "loopgate_nightly": loopgate_nightly,
        "auto_upgrade": auto_upgrade,
        "unit_failures": unit_failures,
        "metal_rsi_health": metal_rsi_health,
        "superopt_lock": superopt_lock,
        "cere_math_rsi": cere_math_rsi,
        "harnessbench_freshness": harnessbench_freshness,
        "compilebench_freshness": compilebench_freshness,
        "headroom": headroom,
        "fusen_tool_canary": fusen_tool_canary,
        "weightlab_health": weightlab_health,
        "rlvr_contamination": rlvr_contamination,
    }


def persist_watchdog_outputs(
    report: dict[str, Any],
    *,
    json_out: Path = DEFAULT_JSON_OUT,
    history_out: Path = DEFAULT_HISTORY_OUT,
    md_out: Path = DEFAULT_MD_OUT,
) -> None:
    """Write structured JSON snapshot, append history JSONL, and write Markdown report."""
    atomic_write_text(json_out, json.dumps(report, indent=2, sort_keys=True) + "\n")

    history_row = {
        "schema": HISTORY_SCHEMA,
        "ts_utc": report["ts_utc"],
        "ts_et": report["ts_et"],
        "overall_status": report["overall_status"],
        "finding_count": report["finding_count"],
        "severity_counts": report["severity_counts"],
        "finding_ids": [f["finding_id"] for f in report["findings"]],
        "loopgate_nightly_deferred_streak": report["loopgate_nightly"]["consecutive_deferred_max"],
        "zero_byte_sink_count": len(report["zero_byte_sinks"]),
        "unit_failure_count": len(report["unit_failures"]),
    }
    history_out.parent.mkdir(parents=True, exist_ok=True)
    with history_out.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(history_row, sort_keys=True) + "\n")

    atomic_write_text(md_out, render_markdown_report(report))


# ---------------------------------------------------------------------------
# Hermetic Self-Test Suite
# ---------------------------------------------------------------------------
class _WatchdogSelfTest(unittest.TestCase):
    def test_detects_all_five_failure_classes_and_writes_outputs(self) -> None:
        now = dt.datetime(2026, 12, 5, 0, 30, 0, tzinfo=UTC_TZ)
        with tempfile.TemporaryDirectory(prefix="rsi_watchdog_test_") as td:
            forge = Path(td)
            intake = forge / "trainloop-intake"
            telem = forge / "telemetry"
            intake.mkdir(parents=True)
            telem.mkdir(parents=True)

            # Populate expected sinks; make failure_recovery_dpo 0 bytes and local_distill stale (14h old).
            for rel in EXPECTED_NONEMPTY_SINKS:
                p = forge / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text('{"ok": true}\n', encoding="utf-8")
            (intake / "failure_recovery_dpo.jsonl").write_text("", encoding="utf-8")
            stale_ts = (now - dt.timedelta(hours=14)).timestamp()
            os.utime(intake / "local_distill_dpo.jsonl", (stale_ts, stale_ts))

            # Auto-upgrade ledger with 4 consecutive skipped_not_built on gpu0_inkling_serve.
            au_rows = []
            for i in range(4):
                au_rows.append(
                    json.dumps(
                        {
                            "finished_utc": f"2026-12-05T00:0{i}:00Z",
                            "components": [
                                {
                                    "component": "gpu0_inkling_serve",
                                    "status": "skipped_not_built",
                                    "head": "aaaa1111bbbb",
                                    "detail": "library_sha256 mismatch",
                                },
                                {
                                    "component": "micode",
                                    "status": "up_to_date",
                                    "head": "cccc2222dddd",
                                    "detail": "HEAD == last deployed",
                                },
                            ],
                        }
                    )
                )
            (telem / "auto_upgrade_ledger.jsonl").write_text("\n".join(au_rows) + "\n", encoding="utf-8")
            (telem / "last_deployed_shas.json").write_text(
                json.dumps({"gpu0_inkling_serve": "999900001111", "micode": "cccc2222dddd"}),
                encoding="utf-8",
            )

            # Superopt lockfile with 1 bad wrong_acc entry.
            (telem / "superopt.lock.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "entries": {
                            "k1": {"fn_name": "good_fn", "wrong_acc": 0},
                            "k2": {"fn_name": "bad_fn", "wrong_acc": 2},
                        },
                    }
                ),
                encoding="utf-8",
            )

            # Mock systemctl + journalctl runner.
            def fake_runner(argv: list[str], timeout: int = 15) -> tuple[int, str, str]:
                _ = timeout
                if argv[:2] == ["systemctl", "list-timers"]:
                    return (
                        0,
                        "Sat 2026-12-05 01:00:00 EST 30min ago axon-local-distill.timer axon-local-distill.service\n"
                        "Sat 2026-12-05 02:00:00 EST 17h ago cere-nightly-gpu.timer cere-nightly-gpu.service\n",
                        "",
                    )
                if argv[:2] == ["systemctl", "show"]:
                    unit = argv[2]
                    if unit == "cere-nightly-gpu.service":
                        return (
                            0,
                            "LoadState=loaded\nActiveState=inactive\nSubState=dead\n"
                            "Result=success\nExecMainStatus=1\nExecMainExitTimestamp=Fri 2026-12-04 04:34:09 EST\n",
                            "",
                        )
                    return (
                        0,
                        "LoadState=loaded\nActiveState=inactive\nSubState=dead\n"
                        "Result=success\nExecMainStatus=0\nExecMainExitTimestamp=Fri 2026-12-04 19:00:00 EST\n",
                        "",
                    )
                if argv[0] == "journalctl":
                    unit = argv[2]
                    if unit == "axon-local-distill.service":
                        return (
                            0,
                            "\n".join(
                                f'2026-12-04T1{i}:50:00-0500 host python3[1]: {{"written": 0, "distill": 0}}'
                                for i in range(4)
                            ),
                            "",
                        )
                    if unit == "loopgate-rsi-nightly.service":
                        return (
                            0,
                            "\n".join(
                                f'2026-12-04T1{i}:00:00-0500 host python3[2]:   "status": "deferred_gpu0_busy",'
                                for i in range(3)
                            ),
                            "",
                        )
                    return 0, "", ""
                return 0, "", ""

            report = run_watchdog(forge_dir=forge, runner=fake_runner, now_utc=now)
            cats = {f["category"] for f in report["findings"]}
            self.assertIn("green_exit0_zombie", cats)
            self.assertIn("zero_byte_sink", cats)
            self.assertIn("consecutive_deferred_gpu0_busy", cats)
            self.assertIn("auto_upgrade_drift", cats)
            self.assertIn("cere_nightly_gpu_failure", cats)
            self.assertIn("superopt_lockfile", cats)
            self.assertEqual(report["overall_status"], "critical")

            # Verify persistence writes JSON, JSONL history, and Markdown with ET timestamp.
            jout = telem / "rsi_health_watchdog.json"
            hout = telem / "rsi_health_watchdog_history.jsonl"
            mout = telem / "RSI_HEALTH_WATCHDOG.md"
            persist_watchdog_outputs(report, json_out=jout, history_out=hout, md_out=mout)
            self.assertTrue(jout.is_file())
            self.assertEqual(len(hout.read_text().splitlines()), 1)
            md_text = mout.read_text()
            self.assertIn("EST", md_text)
            self.assertIn("cere-nightly-gpu.service", md_text)
            self.assertIn("failure_recovery_dpo.jsonl", md_text)

    def test_healthy_system_reports_zero_findings(self) -> None:
        now = dt.datetime(2026, 12, 5, 0, 30, 0, tzinfo=UTC_TZ)
        with tempfile.TemporaryDirectory(prefix="rsi_watchdog_ok_") as td:
            forge = Path(td)
            for rel in list(EXPECTED_NONEMPTY_SINKS) + [
                "telemetry/pipeline_spans.jsonl",
                "telemetry/looped_rsi_ledger.jsonl",
                "telemetry/fleet_rsi_sync_ledger.jsonl",
                "looped_coder_data/agy_frontier/agy_frontier_dapo_pairs.jsonl",
                "telemetry/autoresearch_axon_ledger.jsonl",
                "telemetry/COMPILER_CURRICULUM_REPORT.md",
                "telemetry/daily_trend.jsonl",
                "telemetry/cere_math_telemetry.jsonl",
                "telemetry/superopt_worker_ledger.jsonl",
                "telemetry/superopt_pr_factory_ledger.jsonl",
            ]:
                p = forge / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text('{"ok": true}\n', encoding="utf-8")

            (forge / "telemetry" / "auto_upgrade_ledger.jsonl").write_text(
                json.dumps(
                    {
                        "finished_utc": "2026-12-05T00:10:00Z",
                        "components": [
                            {"component": "micode", "status": "up_to_date", "head": "abc123", "detail": "ok"}
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (forge / "telemetry" / "superopt.lock.json").write_text(
                json.dumps({"schema_version": 1, "entries": {"k": {"fn_name": "f", "wrong_acc": 0}}}),
                encoding="utf-8",
            )

            def healthy_runner(argv: list[str], timeout: int = 15) -> tuple[int, str, str]:
                _ = timeout
                if argv[:2] == ["systemctl", "list-timers"]:
                    return 0, "", ""
                if argv[:2] == ["systemctl", "show"]:
                    return (
                        0,
                        "LoadState=loaded\nActiveState=inactive\nSubState=dead\n"
                        "Result=success\nExecMainStatus=0\nExecMainExitTimestamp=Fri 2026-12-04 19:20:00 EST\n",
                        "",
                    )
                return 0, '2026-12-04T19:20:00-0500 h python3[1]: {"written": 5, "status": "ok"}\n', ""

            report = run_watchdog(forge_dir=forge, runner=healthy_runner, now_utc=now)
            self.assertEqual(report["overall_status"], "healthy", report["findings"])
            self.assertEqual(report["finding_count"], 0)

    def test_detects_cere_math_perf_regression_and_stale_sink(self) -> None:
        now = dt.datetime(2026, 12, 5, 0, 30, 0, tzinfo=UTC_TZ)
        with tempfile.TemporaryDirectory(prefix="rsi_watchdog_cmath_") as td:
            forge = Path(td)
            for rel in list(EXPECTED_NONEMPTY_SINKS) + [
                "telemetry/pipeline_spans.jsonl",
                "telemetry/looped_rsi_ledger.jsonl",
                "telemetry/fleet_rsi_sync_ledger.jsonl",
                "looped_coder_data/agy_frontier/agy_frontier_dapo_pairs.jsonl",
                "telemetry/autoresearch_axon_ledger.jsonl",
                "telemetry/COMPILER_CURRICULUM_REPORT.md",
                "telemetry/daily_trend.jsonl",
                "telemetry/cere_math_telemetry.jsonl",
                "telemetry/superopt_worker_ledger.jsonl",
                "telemetry/superopt_pr_factory_ledger.jsonl",
            ]:
                p = forge / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text('{"ok": true}\n', encoding="utf-8")

            # Make cere_math_telemetry.jsonl stale (> 6.0h SLA)
            stale_ts = (now - dt.timedelta(hours=8)).timestamp()
            os.utime(forge / "telemetry" / "cere_math_telemetry.jsonl", (stale_ts, stale_ts))

            # Record a cere_math_perf_regression in cere_math_rsi_ledger.jsonl
            (forge / "telemetry" / "cere_math_rsi_ledger.jsonl").write_text(
                json.dumps(
                    {
                        "cycle_id": "cere-math-rsi-test",
                        "ts_utc": "2026-12-05T00:10:00Z",
                        "status": "regressed",
                        "verify_all_pass": True,
                        "s2a_all_pass": True,
                        "cere_math_perf_regression": True,
                        "bench_overall_verdict": "REGRESSED",
                        "regressed_benchmarks": [
                            {"name": "import_inkling-2-mini", "delta_ms": 1.2, "delta_pct": 25.0, "verdict": "REGRESSED"}
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (forge / "telemetry" / "auto_upgrade_ledger.jsonl").write_text(
                json.dumps(
                    {
                        "finished_utc": "2026-12-05T00:10:00Z",
                        "components": [
                            {"component": "cere_math", "status": "up_to_date", "head": "abc123", "detail": "ok"}
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (forge / "telemetry" / "superopt.lock.json").write_text(
                json.dumps({"schema_version": 1, "entries": {"k": {"fn_name": "f", "wrong_acc": 0}}}),
                encoding="utf-8",
            )

            def runner(argv: list[str], timeout: int = 15) -> tuple[int, str, str]:
                _ = timeout
                if argv[:2] == ["systemctl", "list-timers"]:
                    return 0, "", ""
                if argv[:2] == ["systemctl", "show"]:
                    return (
                        0,
                        "LoadState=loaded\nActiveState=inactive\nSubState=dead\n"
                        "Result=success\nExecMainStatus=0\nExecMainExitTimestamp=Fri 2026-12-04 19:20:00 EST\n",
                        "",
                    )
                return 0, "", ""

            report = run_watchdog(forge_dir=forge, runner=runner, now_utc=now)
            cats = {f["category"] for f in report["findings"]}
            fids = {f["finding_id"] for f in report["findings"]}
            self.assertIn("cere_math_perf_regression", cats)
            self.assertIn("cere-math-perf-regression", fids)
            self.assertIn("zombie-stale-cere-math-rsi.service", fids)
            self.assertTrue(report["cere_math_rsi"]["cere_math_perf_regression"])

    def test_detects_harnessbench_and_compilebench_staleness(self) -> None:
        now = dt.datetime(2026, 12, 5, 22, 0, 0, tzinfo=UTC_TZ)
        with tempfile.TemporaryDirectory(prefix="rsi_watchdog_fresh_") as td:
            root = Path(td)
            hb = root / "harnessbench"
            (hb / ".bench-scratch").mkdir(parents=True)
            (hb / "harness-pins.json").write_text(
                json.dumps(
                    {
                        "micode": {"sha": "90752b1e", "promotedAt": "2026-12-05T20:00:00Z"},
                        "codex": {"sha": "7924f954", "promotedAt": "2026-11-14T08:00:00Z"},
                        "open-claude-code": {"sha": "5b1db554", "promotedAt": "2026-10-01T00:00:00Z"},
                        "legacy-frozen": {"sha": "12345678", "promotedAt": "2026-10-01T00:00:00Z", "frozen": True},
                    }
                ),
                encoding="utf-8",
            )
            (hb / ".bench-scratch" / "harness-upgrade.log").write_text(
                "harness-upgrade 2026-12-05T08:32:00Z: micode=promoted codex=patch-conflict\n",
                encoding="utf-8",
            )
            cb = root / "compilebench"
            (cb / "results").mkdir(parents=True)

            findings: list[Finding] = []
            hb_res = check_harnessbench_pin_freshness(harnessbench_dir=hb, now_utc=now, findings=findings)
            cb_res = check_compilebench_freshness(compilebench_dir=cb, now_utc=now, findings=findings)
            fids = {f.finding_id for f in findings}
            self.assertIn("harnessbench-upgrade-conflict", fids)
            self.assertIn("harnessbench-pins-stale", fids)
            self.assertIn("compilebench-latest-full-missing", fids)
            self.assertEqual(len(hb_res["conflicted"]), 1)
            self.assertEqual([s["harness"] for s in hb_res["stale_pins"]], ["codex"])
            self.assertEqual(hb_res["frozen_pins"], ["legacy-frozen", "open-claude-code"])
            self.assertFalse(cb_res["exists"])


    def test_check_rlvr_contamination_audit_handles_corrupt_json(self) -> None:
        """Wave 5 RSI #2: Test check_rlvr_contamination_audit with corrupt/invalid JSON inputs."""
        now = dt.datetime(2026, 12, 5, 0, 30, 0, tzinfo=UTC_TZ)

        with tempfile.TemporaryDirectory(prefix="rsi_watchdog_test_") as td:
            forge = Path(td)
            telem = forge / "telemetry"
            telem.mkdir(parents=True)

            # Test case (a): non-dict JSON ('[]')
            audit_path = telem / "rlvr_contamination_audit.json"
            audit_path.write_text('[]', encoding="utf-8")
            result = check_rlvr_contamination_audit(forge)
            self.assertEqual(result["status"], "alert")
            self.assertEqual(result["severity"], "critical")
            self.assertIn("expected JSON object, got list", result["error"])
            self.assertIn("evidence", result)

            # Test case (b): missing 'clean' field with contamination_hits=3
            audit_path.write_text('{"contamination_hits": 3}', encoding="utf-8")
            result = check_rlvr_contamination_audit(forge)
            self.assertEqual(result["status"], "alert")
            self.assertEqual(result["severity"], "critical")
            self.assertEqual(result["clean"], None)
            self.assertEqual(result["contamination_hits"], 3)
            self.assertIn("evidence", result)

            # Test case (c): invalid JSON
            audit_path.write_text('{invalid json}', encoding="utf-8")
            result = check_rlvr_contamination_audit(forge)
            self.assertEqual(result["status"], "alert")
            self.assertEqual(result["severity"], "critical")
            self.assertTrue(bool(result.get("error")), f"Expected parse error, got: {result}")
            self.assertIn("evidence", result)

            # Verify that run_watchdog emits critical Finding with summary/evidence for corrupt JSON
            def fake_runner(argv: list[str], timeout: int = 15) -> tuple[int, str, str]:
                _ = timeout
                return (0, "", "")

            report = run_watchdog(forge_dir=forge, runner=fake_runner, now_utc=now)
            critical_findings = [f for f in report["findings"] if f["severity"] == "critical"]
            self.assertGreater(len(critical_findings), 0, "Should have at least one critical finding")

            contamination_findings = [f for f in critical_findings if "contamination" in f["category"].lower()]
            self.assertGreater(len(contamination_findings), 0, "Should have contamination-related critical finding")

            # Verify Finding.summary and Finding.evidence include error info
            for finding in contamination_findings:
                summary = finding.get("summary", "")
                evidence = finding.get("evidence", {})
                self.assertTrue(
                    any(x in summary.lower() or str(x).lower() in str(evidence).lower() 
                        for x in ["alert", "critical", "contamination", "clean", "error"]),
                    f"Finding {finding['category']} should have relevant summary/evidence"
                )


def run_self_tests() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(_WatchdogSelfTest)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if res.wasSuccessful() else 1


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="axon-rsi-health-watchdog",
        description="Detect green exit-0 zombies and silent RSI pipeline breaks.",
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="Read-only live check (does NOT write telemetry output files).",
    )
    p.add_argument(
        "--self-test",
        action="store_true",
        help="Run hermetic self-test suite and exit.",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Print full JSON report to stdout.",
    )
    p.add_argument(
        "--fail-on-critical",
        action="store_true",
        help="Exit non-zero (2) if any critical finding is detected.",
    )
    p.add_argument(
        "--forge-dir",
        type=Path,
        default=DEFAULT_FORGE_DIR,
        help=f"Base axon-forge state dir (default: {DEFAULT_FORGE_DIR}).",
    )
    p.add_argument(
        "--default-sla-hours",
        type=float,
        default=6.0,
        help="Default max sink age in hours before flagging stale zombie (default: 6.0).",
    )
    p.add_argument(
        "--zero-run-threshold",
        type=int,
        default=3,
        help="Consecutive zero-output rc=0 runs before flagging zombie (default: 3).",
    )
    p.add_argument(
        "--defer-threshold",
        type=int,
        default=3,
        help="Consecutive deferred_gpu0_busy runs on loopgate-rsi-nightly (default: 3).",
    )
    p.add_argument(
        "--skip-threshold",
        type=int,
        default=3,
        help="Consecutive skipped_not_built runs in auto-upgrade before alerting (default: 3).",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.self_test:
        return run_self_tests()

    report = run_watchdog(
        forge_dir=args.forge_dir,
        default_sla_hours=args.default_sla_hours,
        zero_run_threshold=args.zero_run_threshold,
        defer_threshold=args.defer_threshold,
        skip_threshold=args.skip_threshold,
    )

    if not args.check:
        telem = args.forge_dir / "telemetry"
        persist_watchdog_outputs(
            report,
            json_out=telem / "rsi_health_watchdog.json",
            history_out=telem / "rsi_health_watchdog_history.jsonl",
            md_out=telem / "RSI_HEALTH_WATCHDOG.md",
        )

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        mode_tag = "CHECK(read-only)" if args.check else "WRITE"
        sc = report["severity_counts"]
        print(
            f"[axon-rsi-health-watchdog] {report['ts_et']} | mode={mode_tag} | "
            f"status={report['overall_status'].upper()} | findings={report['finding_count']} "
            f"(crit={sc['critical']} high={sc['high']} warn={sc['warn']} info={sc['info']})"
        )
        for f in report["findings"]:
            print(f"  - [{f['severity'].upper():8s}] ({f['category']}) {f['unit_or_sink']}: {f['summary']}")

    if args.fail_on_critical and report["severity_counts"]["critical"] > 0:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
