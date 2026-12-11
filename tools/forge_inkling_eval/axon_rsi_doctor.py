#!/usr/bin/env python3
"""Axon RSI Full-Stack Healthcheck CLI (Pillar 10 #453 + Pillar 8 #381).

Single-command doctor that aggregates seven pure check functions into a
structured report.  Every check accepts injectable paths/runners so
`--self-test` is 100 % hermetic (no host, systemd, GPU, or network calls).

STRICT SAFETY:
  - `cere-t4.service` (GPU 1) is verified READ-ONLY via `systemctl is-active`.
    NEVER restart, stop, or send load.
  - GPU 0 VRAM query uses ONLY `nvidia-smi -i 0`; GPU 1 is never touched.
  - GPU-1 URL tokens (``18307``, ``18308``, ``cere-t4``, ``cuda:1``) are
    refused with ``ValueError`` before any socket is opened.
  - Frozen baselines (``axon_tools_perf_baseline.json``,
    ``trainbench_baseline.json``, ``trainbench_track_b_baseline.json``)
    are never written.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Callable

SCHEMA = "axon.rsi_doctor/1"

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

FORBIDDEN_GPU1_TOKENS = ("18307", "18308", "cere-t4", "cuda:1")

FROZEN_BASELINE_NAMES = (
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
)

SYSTEMD_SERVICES = (
    "cere-t4.service",
    "axon-fusen-router.service",
    "axon-forge-warm-weightlab.service",
    "axon-gpu0-lora-sidecar.service",
)

# Unit-name prefixes that belong to the RSI fleet (axon/cere/loopgate tooling).
RSI_UNIT_PREFIXES = ("axon-", "cere-", "loopgate-")

DEFAULT_REPO_ROOT = Path("/home/cklaus/projects/axon")
DEFAULT_BASELINES_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_BIN_DIR = Path("/usr/local/bin")
DEFAULT_COMPILEBENCH_LATEST = Path(
    "/home/cklaus/projects/aicoding/compilebench/results/latest-full"
)
DEFAULT_METAL_SRC = DEFAULT_REPO_ROOT / "crates" / "axon-metal" / "src"

# Injectable runner type: ``runner(argv, timeout) -> (rc, stdout, stderr)``
CmdRunner = Callable[[list[str], int], tuple[int, str, str]]
# Injectable opener type: ``opener(url) -> dict`` (parsed JSON)
OpenerFn = Callable[[str], dict[str, Any]]


def default_cmd_runner(argv: list[str], timeout: int = 15) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            argv, capture_output=True, text=True, timeout=timeout, check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 127, "", str(exc)


def default_http_opener(url: str) -> dict[str, Any]:
    import urllib.request
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=5) as resp:
        body = json.loads(resp.read().decode("utf-8", errors="replace"))
    if not isinstance(body, dict):
        raise ValueError(f"Expected JSON object from {url}, got {type(body).__name__}")
    return body


# ---------------------------------------------------------------------------
# Check functions — each returns a dict with name/ok/severity/detail
# ---------------------------------------------------------------------------

def check_systemd_services(
    services: tuple[str, ...] = SYSTEMD_SERVICES,
    runner: CmdRunner = default_cmd_runner,
) -> dict[str, Any]:
    """Verify each service is ``active`` via read-only ``systemctl is-active``.

    NEVER restarts, stops, or touches any service.  Read-only probe only.
    """
    results: list[dict[str, str]] = []
    all_ok = True
    for svc in services:
        rc, out, _err = runner(["systemctl", "is-active", svc], 10)
        state = out.strip().lower()
        active = state == "active"
        results.append({"service": svc, "state": state, "active": active})
        if not active:
            all_ok = False

    detail = (
        "All 4 services active"
        if all_ok
        else ", ".join(
            f"{r['service']}={r['state']}" for r in results if not r["active"]
        )
    )
    return {
        "name": "systemd_services",
        "ok": all_ok,
        "severity": "blocker" if not all_ok else "ok",
        "detail": detail,
        "services": results,
    }


def check_frozen_baselines(
    paths: tuple[Path, ...] = tuple(
        DEFAULT_BASELINES_DIR / name for name in FROZEN_BASELINE_NAMES
    ),
) -> dict[str, Any]:
    """Verify the 3 frozen baseline files exist, parse as JSON, and report
    SHA-256 prefix + mtime.  Read-only — never writes."""
    entries: list[dict[str, Any]] = []
    all_ok = True
    for p in paths:
        entry: dict[str, Any] = {"path": str(p), "exists": p.is_file()}
        if not p.is_file():
            entry["error"] = "missing"
            all_ok = False
            entries.append(entry)
            continue
        try:
            raw = p.read_bytes()
            json.loads(raw)
            entry["valid_json"] = True
            entry["sha256_prefix"] = hashlib.sha256(raw).hexdigest()[:16]
            entry["mtime"] = dt.datetime.fromtimestamp(
                p.stat().st_mtime, tz=dt.timezone.utc
            ).isoformat()
        except (json.JSONDecodeError, OSError) as exc:
            entry["valid_json"] = False
            entry["error"] = str(exc)[:120]
            all_ok = False
        entries.append(entry)

    ok_count = sum(1 for e in entries if e.get("exists") and e.get("valid_json"))
    detail = (
        f"{ok_count}/{len(paths)} baselines valid"
        if all_ok
        else "; ".join(
            f"{e['path'].split('/')[-1]}: {e.get('error', 'invalid')}"
            for e in entries
            if not (e.get("exists") and e.get("valid_json"))
        )
    )
    return {
        "name": "frozen_baselines",
        "ok": all_ok,
        "severity": "blocker" if not all_ok else "ok",
        "detail": detail,
        "baselines": entries,
    }


def check_tmp_diff_clean(tmp_dir: Path = Path("/tmp")) -> dict[str, Any]:
    """Verify zero stray ``/tmp/*.diff`` files (warning if >0)."""
    diffs = sorted(tmp_dir.glob("*.diff"))
    ok = len(diffs) == 0
    detail = (
        "No stray .diff files"
        if ok
        else f"{len(diffs)} stray .diff file(s): {', '.join(d.name for d in diffs[:5])}"
    )
    return {
        "name": "tmp_diff_clean",
        "ok": ok,
        "severity": "warning" if not ok else "ok",
        "detail": detail,
        "stray_count": len(diffs),
        "stray_files": [str(d) for d in diffs[:10]],
    }


def check_binary_freshness(
    repo_root: Path = DEFAULT_REPO_ROOT,
    bin_paths: tuple[Path, ...] = (
        Path("/usr/local/bin/axon-metal"),
        Path("/usr/local/bin/axon-cc"),
    ),
    src_glob: str = "*.rs",
    metal_src_dir: Path | None = None,
) -> dict[str, Any]:
    """Compare newest mtime of ``crates/axon-metal/src/*.rs`` against installed
    binaries.  Warning if binaries are older than source."""
    src_dir = metal_src_dir or (repo_root / "crates" / "axon-metal" / "src")
    rs_files = sorted(src_dir.glob(src_glob)) if src_dir.is_dir() else []
    if not rs_files:
        return {
            "name": "binary_freshness",
            "ok": True,
            "severity": "ok",
            "detail": "No axon-metal source files found (skipped)",
            "stale_binaries": [],
        }

    newest_src = max(p.stat().st_mtime for p in rs_files)
    stale: list[dict[str, Any]] = []
    for bp in bin_paths:
        if not bp.exists():
            stale.append({"path": str(bp), "error": "missing"})
            continue
        bin_mtime = bp.stat().st_mtime
        if bin_mtime < newest_src:
            age_hours = (newest_src - bin_mtime) / 3600.0
            stale.append({
                "path": str(bp),
                "age_hours": round(age_hours, 1),
                "src_newer_by_hours": round(age_hours, 1),
            })

    ok = len(stale) == 0
    detail = (
        "Binaries up to date"
        if ok
        else "; ".join(
            f"{s['path'].split('/')[-1]} "
            f"({s.get('src_newer_by_hours', '?')}h stale)"
            if "src_newer_by_hours" in s
            else f"{s['path'].split('/')[-1]} ({s.get('error', '?')})"
            for s in stale
        )
    )
    return {
        "name": "binary_freshness",
        "ok": ok,
        "severity": "warning" if not ok else "ok",
        "detail": detail,
        "newest_src_mtime": newest_src,
        "stale_binaries": stale,
    }


def check_lora_sidecar_health(
    url: str = "http://127.0.0.1:18499/health",
    opener: OpenerFn = default_http_opener,
) -> dict[str, Any]:
    """Fetch GPU-0 LoRA sidecar ``/health``, verify ``ok==True``,
    ``device=='cuda:0'``, and list loaded adapter SHA-256 prefixes.

    Refuses GPU-1 URLs (``18307``, ``18308``, ``cere-t4``, ``cuda:1``)
    with ``ValueError`` before opening any socket.
    """
    url_lower = url.lower()
    for token in FORBIDDEN_GPU1_TOKENS:
        if token in url_lower:
            raise ValueError(
                f"SAFETY BLOCK: refused GPU-1 URL token '{token}' in {url!r}"
            )

    try:
        body = opener(url)
    except Exception as exc:
        return {
            "name": "lora_sidecar_health",
            "ok": False,
            "severity": "blocker",
            "detail": f"Unreachable: {str(exc)[:160]}",
            "url": url,
        }

    ok_flag = body.get("ok") is True
    device = str(body.get("device", ""))
    device_ok = device == "cuda:0"
    adapters: dict[str, Any] = body.get("adapters", {})
    adapter_list: list[dict[str, str]] = []
    if isinstance(adapters, dict):
        for name, info in sorted(adapters.items()):
            if isinstance(info, dict):
                sha = str(info.get("adapter_sha256", ""))
                adapter_list.append({
                    "name": name,
                    "sha256_prefix": sha[:16] if sha else "",
                    "present": info.get("present", False),
                })

    all_ok = ok_flag and device_ok
    parts: list[str] = []
    if not ok_flag:
        parts.append(f"ok={body.get('ok')!r}")
    if not device_ok:
        parts.append(f"device={device!r}")
    detail = "healthy" if all_ok else "; ".join(parts)

    return {
        "name": "lora_sidecar_health",
        "ok": all_ok,
        "severity": "blocker" if not all_ok else "ok",
        "detail": detail,
        "url": url,
        "adapters": adapter_list,
    }


def check_gpu0_vram_headroom(
    min_free_mib: int = 4096,
    runner: CmdRunner = default_cmd_runner,
) -> dict[str, Any]:
    """Query ONLY GPU 0 VRAM via ``nvidia-smi -i 0``.  NEVER touches GPU 1."""
    argv = [
        "nvidia-smi", "-i", "0",
        "--query-gpu=memory.used,memory.free",
        "--format=csv,noheader,nounits",
    ]
    rc, out, err = runner(argv, 10)
    if rc != 0:
        return {
            "name": "gpu0_vram_headroom",
            "ok": False,
            "severity": "warning",
            "detail": f"nvidia-smi failed (rc={rc}): {err.strip()[:120]}",
            "min_free_mib": min_free_mib,
        }

    parts = [p.strip() for p in out.strip().split(",")]
    if len(parts) < 2:
        return {
            "name": "gpu0_vram_headroom",
            "ok": False,
            "severity": "warning",
            "detail": f"Unexpected nvidia-smi output: {out.strip()[:120]}",
            "min_free_mib": min_free_mib,
        }

    try:
        used_mib = int(parts[0])
        free_mib = int(parts[1])
    except ValueError:
        return {
            "name": "gpu0_vram_headroom",
            "ok": False,
            "severity": "warning",
            "detail": f"Cannot parse nvidia-smi values: {out.strip()[:120]}",
            "min_free_mib": min_free_mib,
        }

    ok = free_mib >= min_free_mib
    detail = (
        f"GPU 0 free={free_mib} MiB (>= {min_free_mib} MiB)"
        if ok
        else f"GPU 0 free={free_mib} MiB < {min_free_mib} MiB required"
    )
    return {
        "name": "gpu0_vram_headroom",
        "ok": ok,
        "severity": "warning" if not ok else "ok",
        "detail": detail,
        "used_mib": used_mib,
        "free_mib": free_mib,
        "min_free_mib": min_free_mib,
    }


def check_disk_headroom(
    paths: tuple[Path, ...] = (Path("/"),),
    min_free_gb: float = 20.0,
    disk_usage_fn: Callable[[str], Any] = shutil.disk_usage,
) -> dict[str, Any]:
    """Verify each path has sufficient free space via ``shutil.disk_usage``."""
    entries: list[dict[str, Any]] = []
    all_ok = True
    for p in paths:
        try:
            usage = disk_usage_fn(str(p))
            free_gb = usage.free / (1024**3)
            total_gb = usage.total / (1024**3)
            ok = free_gb >= min_free_gb
            entries.append({
                "path": str(p),
                "free_gb": round(free_gb, 1),
                "total_gb": round(total_gb, 1),
                "ok": ok,
            })
            if not ok:
                all_ok = False
        except OSError as exc:
            entries.append({"path": str(p), "error": str(exc)[:120], "ok": False})
            all_ok = False

    detail = (
        "; ".join(
            f"{e['path']} free={e['free_gb']} GiB" for e in entries
        )
        if all_ok
        else "; ".join(
            f"{e['path']} "
            f"({'low: ' + str(e.get('free_gb', '?')) + ' GiB' if 'free_gb' in e else e.get('error', '?')})"
            for e in entries
            if not e["ok"]
        )
    )
    return {
        "name": "disk_headroom",
        "ok": all_ok,
        "severity": "warning" if not all_ok else "ok",
        "detail": detail,
        "min_free_gb": min_free_gb,
        "mounts": entries,
    }


def check_compilebench_freshness(
    latest_full: Path = DEFAULT_COMPILEBENCH_LATEST,
    max_age_hours: float = 24.0,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Verify the CompileBench ``latest-full`` result dir is fresh.

    Resolves ``latest_full`` (following symlinks) and reads the mtime of the
    resolved directory.  A missing dir or a stale age is a *warning*, never a
    blocker, so clean hosts without compilebench do not hard-fail.
    """
    if not latest_full.exists():
        return {
            "name": "compilebench_freshness",
            "ok": False,
            "severity": "warning",
            "detail": f"CompileBench latest-full missing ({latest_full})",
            "path": str(latest_full),
        }
    resolved = latest_full.resolve()
    try:
        mtime = resolved.stat().st_mtime
    except OSError as exc:
        return {
            "name": "compilebench_freshness",
            "ok": False,
            "severity": "warning",
            "detail": f"CompileBench latest-full unreadable: {str(exc)[:120]}",
            "path": str(latest_full),
        }
    now = now_ts if now_ts is not None else dt.datetime.now().timestamp()
    age_hours = (now - mtime) / 3600.0
    if age_hours > max_age_hours:
        return {
            "name": "compilebench_freshness",
            "ok": False,
            "severity": "warning",
            "detail": (
                f"CompileBench latest-full is stale "
                f"({age_hours:.1f}h > {max_age_hours:.0f}h)"
            ),
            "path": str(latest_full),
            "age_hours": round(age_hours, 1),
        }
    return {
        "name": "compilebench_freshness",
        "ok": True,
        "severity": "ok",
        "detail": (
            f"CompileBench latest-full fresh "
            f"({age_hours:.1f}h <= {max_age_hours:.0f}h)"
        ),
        "path": str(latest_full),
        "age_hours": round(age_hours, 1),
    }


# ---------------------------------------------------------------------------
# Aggregator
# ---------------------------------------------------------------------------

def check_runaway_cpu_procs(
    min_cpu_pct: float = 80.0,
    min_elapsed_s: int = 2700,
    runner: CmdRunner = default_cmd_runner,
) -> dict[str, Any]:
    """Detect runaway bench/test/tool python processes consuming high CPU.

    Flags only non-daemon processes where ``pcpu >= min_cpu_pct`` AND
    ``etimes >= min_elapsed_s`` AND the command line matches bench/test/tool
    signatures.  Long-running daemons (``cered``, ``warm_weightlab``, sidecars,
    routers) and ``--serve`` processes are never flagged.
    """
    rc, out, _err = runner(["ps", "-eo", "pid,pcpu,etimes,cmd", "--no-headers"], 10)
    if rc != 0:
        return {
            "name": "runaway_cpu_procs",
            "ok": False,
            "severity": "warning",
            "detail": f"ps failed (rc={rc})",
            "runaway_procs": [],
        }

    flagged: list[dict[str, Any]] = []
    for ln in out.splitlines():
        parts = ln.split(None, 3)
        if len(parts) < 4:
            continue
        pid_str, pcpu_str, etimes_str, cmd = parts
        try:
            pcpu = float(pcpu_str)
            etimes = int(etimes_str)
        except ValueError:
            continue
        if pcpu < min_cpu_pct or etimes < min_elapsed_s:
            continue
        # Flag only non-daemon runaway bench/test/tool python processes
        is_bench_tool = (
            "--self-test" in cmd
            or "--bench" in cmd
            or (
                "python" in cmd.lower()
                and "tools/" in cmd
                and "--serve" not in cmd
                and "sidecar" not in cmd
                and "warm_weightlab" not in cmd
                and "fusen_router" not in cmd
            )
        )
        if is_bench_tool:
            flagged.append({
                "pid": pid_str,
                "pcpu": pcpu,
                "elapsed_m": round(etimes / 60, 1),
                "cmd": cmd[:120],
            })

    if not flagged:
        return {
            "name": "runaway_cpu_procs",
            "ok": True,
            "severity": "ok",
            "detail": "0 runaway bench/test procs",
            "runaway_procs": [],
        }
    return {
        "name": "runaway_cpu_procs",
        "ok": False,
        "severity": "warning",
        "detail": f"{len(flagged)} runaway proc(s): " + ", ".join(
            f"pid={p['pid']}({p['elapsed_m']}m)" for p in flagged[:4]
        ),
        "runaway_procs": flagged,
    }


def check_rsi_failed_units(
    prefixes: tuple[str, ...] = RSI_UNIT_PREFIXES,
    runner: CmdRunner = default_cmd_runner,
) -> dict[str, Any]:
    """Read-only probe: count failed systemd services that belong to the RSI fleet.

    Runs ``systemctl list-units --type=service --state=failed --no-legend --plain``
    and filters unit names to those starting with any of ``prefixes``.  NEVER
    restarts, stops, or touches any service.  Read-only probe only.
    """
    rc, out, _err = runner(
        [
            "systemctl", "list-units", "--type=service",
            "--state=failed", "--no-legend", "--plain",
        ],
        10,
    )
    if rc != 0:
        return {
            "name": "rsi_failed_units",
            "ok": False,
            "severity": "warning",
            "detail": f"systemctl list-units failed (rc={rc})",
            "failed_units": [],
        }

    failed: list[str] = []
    for line in out.splitlines():
        unit = line.split()
        if not unit:
            continue
        first = unit[0]
        if first.startswith(prefixes):
            failed.append(first)

    if not failed:
        return {
            "name": "rsi_failed_units",
            "ok": True,
            "severity": "ok",
            "detail": "0 failed RSI services",
            "failed_units": [],
        }
    return {
        "name": "rsi_failed_units",
        "ok": False,
        "severity": "warning",
        "detail": f"{len(failed)} failed RSI service(s): " + ", ".join(failed[:6]),
        "failed_units": failed,
    }


def run_doctor(
    *,
    services: tuple[str, ...] = SYSTEMD_SERVICES,
    baselines_dir: Path = DEFAULT_BASELINES_DIR,
    tmp_dir: Path = Path("/tmp"),
    repo_root: Path = DEFAULT_REPO_ROOT,
    bin_paths: tuple[Path, ...] = (
        Path("/usr/local/bin/axon-metal"),
        Path("/usr/local/bin/axon-cc"),
    ),
    sidecar_url: str = "http://127.0.0.1:18499/health",
    min_free_mib: int = 4096,
    min_free_gb: float = 20.0,
    compilebench_latest: Path = DEFAULT_COMPILEBENCH_LATEST,
    compilebench_max_age_hours: float = 24.0,
    now_ts: float | None = None,
    runner: CmdRunner = default_cmd_runner,
    opener: OpenerFn = default_http_opener,
    disk_usage_fn: Callable[[str], Any] = shutil.disk_usage,
) -> dict[str, Any]:
    """Run all checks and return the structured doctor report."""
    baseline_paths = tuple(baselines_dir / name for name in FROZEN_BASELINE_NAMES)

    checks: list[dict[str, Any]] = []
    checks.append(check_systemd_services(services, runner))
    checks.append(check_frozen_baselines(baseline_paths))
    checks.append(check_tmp_diff_clean(tmp_dir))
    checks.append(check_binary_freshness(repo_root, bin_paths))
    checks.append(check_lora_sidecar_health(sidecar_url, opener))
    checks.append(check_gpu0_vram_headroom(min_free_mib, runner))
    checks.append(check_rsi_failed_units(runner=runner))
    checks.append(check_disk_headroom((Path("/"),), min_free_gb, disk_usage_fn))
    checks.append(
        check_compilebench_freshness(
            compilebench_latest, compilebench_max_age_hours, now_ts
        )
    )
    checks.append(check_runaway_cpu_procs(runner=runner))

    blockers_failed = sum(1 for c in checks if not c["ok"] and c["severity"] == "blocker")
    warnings = sum(1 for c in checks if not c["ok"] and c["severity"] == "warning")

    return {
        "schema": SCHEMA,
        "ok": blockers_failed == 0,
        "blockers_failed": blockers_failed,
        "warnings": warnings,
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Renderers
# ---------------------------------------------------------------------------

def render_table(report: dict[str, Any]) -> str:
    """Render a human-readable table from the doctor report."""
    lines: list[str] = []
    status = "PASS" if report["ok"] else "FAIL"
    lines.append(f"axon-rsi-doctor  schema={report['schema']}  status={status}")
    lines.append(
        f"  blockers_failed={report['blockers_failed']}  "
        f"warnings={report['warnings']}  "
        f"checks={len(report['checks'])}"
    )
    lines.append("")
    lines.append(f"  {'STATUS':<8} {'SEVERITY':<10} {'CHECK':<24} DETAIL")
    lines.append(f"  {'-'*6:<8} {'-'*8:<10} {'-'*22:<24} {'-'*40}")
    for c in report["checks"]:
        icon = "OK" if c["ok"] else "FAIL"
        sev = c["severity"]
        name = c["name"]
        detail = c["detail"]
        lines.append(f"  {icon:<8} {sev:<10} {name:<24} {detail}")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Hermetic Self-Test Suite (100% zero host/systemd/GPU calls)
# ---------------------------------------------------------------------------

class _DoctorSelfTest(unittest.TestCase):

    def _make_ok_runner(self) -> CmdRunner:
        """Runner that reports all services active and GPU0 with plenty of headroom."""
        def runner(argv: list[str], timeout: int = 15) -> tuple[int, str, str]:
            if argv[:2] == ["systemctl", "is-active"]:
                return (0, "active\n", "")
            if argv[0] == "nvidia-smi":
                return (0, "8192, 57344\n", "")  # 8 GiB used, 56 GiB free
            return (0, "", "")
        return runner

    def _make_fail_runner(self) -> CmdRunner:
        """Runner that reports one service inactive and GPU0 low on VRAM."""
        def runner(argv: list[str], timeout: int = 15) -> tuple[int, str, str]:
            if argv[:2] == ["systemctl", "is-active"]:
                if "axon-fusen-router" in argv[2]:
                    return (3, "inactive\n", "")
                return (0, "active\n", "")
            if argv[0] == "nvidia-smi":
                return (0, "58000, 1024\n", "")  # only 1 GiB free
            return (0, "", "")
        return runner

    def _ok_opener(self, url: str) -> dict[str, Any]:
        return {
            "ok": True,
            "device": "cuda:0",
            "adapters": {
                "axon-reviewer-lora": {
                    "adapter_sha256": "a" * 64,
                    "present": True,
                },
            },
        }

    def _bad_opener(self, url: str) -> dict[str, Any]:
        return {"ok": False, "device": "cuda:1", "adapters": {}}

    # -- systemd services --------------------------------------------------

    def test_systemd_all_active(self) -> None:
        result = check_systemd_services(runner=self._make_ok_runner())
        self.assertTrue(result["ok"])
        self.assertEqual(len(result["services"]), 4)
        for svc in result["services"]:
            self.assertTrue(svc["active"])

    def test_systemd_one_inactive(self) -> None:
        result = check_systemd_services(runner=self._make_fail_runner())
        self.assertFalse(result["ok"])
        self.assertEqual(result["severity"], "blocker")
        inactive = [s for s in result["services"] if not s["active"]]
        self.assertEqual(len(inactive), 1)
        self.assertIn("axon-fusen-router", inactive[0]["service"])

    # -- frozen baselines ---------------------------------------------------

    def test_frozen_baselines_pass(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            paths = []
            for name in FROZEN_BASELINE_NAMES:
                p = base / name
                p.write_text('{"ok": true}', encoding="utf-8")
                paths.append(p)
            result = check_frozen_baselines(tuple(paths))
            self.assertTrue(result["ok"])
            self.assertEqual(len(result["baselines"]), 3)
            for entry in result["baselines"]:
                self.assertTrue(entry["valid_json"])
                self.assertGreater(len(entry["sha256_prefix"]), 0)
                self.assertTrue(entry["mtime"])

    def test_frozen_baselines_missing_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            p = base / "axon_tools_perf_baseline.json"
            p.write_text('{}', encoding="utf-8")
            paths = [p, base / "trainbench_baseline.json", base / "trainbench_track_b_baseline.json"]
            result = check_frozen_baselines(tuple(paths))
            self.assertFalse(result["ok"])
            self.assertEqual(result["severity"], "blocker")
            missing = [e for e in result["baselines"] if not e["exists"]]
            self.assertEqual(len(missing), 2)

    def test_frozen_baselines_invalid_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            p = base / "trainbench_baseline.json"
            p.write_text("NOT JSON", encoding="utf-8")
            result = check_frozen_baselines((p,))
            self.assertFalse(result["ok"])
            self.assertFalse(result["baselines"][0]["valid_json"])

    # -- tmp diff clean -----------------------------------------------------

    def test_tmp_diff_clean_ok(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            result = check_tmp_diff_clean(Path(td))
            self.assertTrue(result["ok"])
            self.assertEqual(result["stray_count"], 0)

    def test_tmp_diff_clean_warning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            (base / "stray1.diff").write_text("x", encoding="utf-8")
            (base / "stray2.diff").write_text("y", encoding="utf-8")
            result = check_tmp_diff_clean(base)
            self.assertFalse(result["ok"])
            self.assertEqual(result["severity"], "warning")
            self.assertEqual(result["stray_count"], 2)

    # -- binary freshness ---------------------------------------------------

    def test_binary_freshness_ok(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            src = base / "crates" / "axon-metal" / "src"
            src.mkdir(parents=True)
            rs = src / "kernel.rs"
            rs.write_text("pub fn f() {}", encoding="utf-8")
            # Set source mtime to T-3600, binary to T-1800 (binary newer)
            old_ts = dt.datetime.now().timestamp() - 3600
            new_ts = dt.datetime.now().timestamp() - 1800
            os.utime(rs, (old_ts, old_ts))
            bin1 = base / "axon-metal"
            bin1.write_text("binary", encoding="utf-8")
            os.utime(bin1, (new_ts, new_ts))
            bin2 = base / "axon-cc"
            bin2.write_text("binary", encoding="utf-8")
            os.utime(bin2, (new_ts, new_ts))
            result = check_binary_freshness(
                repo_root=base,
                bin_paths=(bin1, bin2),
                metal_src_dir=src,
            )
            self.assertTrue(result["ok"])
            self.assertEqual(len(result["stale_binaries"]), 0)

    def test_binary_freshness_stale(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            src = base / "crates" / "axon-metal" / "src"
            src.mkdir(parents=True)
            rs = src / "kernel.rs"
            rs.write_text("pub fn f() {}", encoding="utf-8")
            # Source is very recent; binary is old
            new_ts = dt.datetime.now().timestamp()
            old_ts = new_ts - 7200
            os.utime(rs, (new_ts, new_ts))
            bin1 = base / "axon-metal"
            bin1.write_text("binary", encoding="utf-8")
            os.utime(bin1, (old_ts, old_ts))
            result = check_binary_freshness(
                repo_root=base,
                bin_paths=(bin1,),
                metal_src_dir=src,
            )
            self.assertFalse(result["ok"])
            self.assertEqual(result["severity"], "warning")
            self.assertEqual(len(result["stale_binaries"]), 1)

    # -- LoRA sidecar health ------------------------------------------------

    def test_sidecar_health_ok(self) -> None:
        result = check_lora_sidecar_health(opener=self._ok_opener)
        self.assertTrue(result["ok"])
        self.assertEqual(len(result["adapters"]), 1)
        self.assertEqual(result["adapters"][0]["sha256_prefix"], "a" * 16)

    def test_sidecar_health_bad(self) -> None:
        result = check_lora_sidecar_health(opener=self._bad_opener)
        self.assertFalse(result["ok"])
        self.assertEqual(result["severity"], "blocker")

    def test_sidecar_refuses_gpu1_urls(self) -> None:
        forbidden_urls = [
            "http://127.0.0.1:18307/health",
            "http://127.0.0.1:18308/health",
            "http://cere-t4.local:8080/health",
            "http://127.0.0.1:8080/health?device=cuda:1",
        ]
        for url in forbidden_urls:
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    check_lora_sidecar_health(url, opener=self._ok_opener)

    # -- GPU 0 VRAM headroom ------------------------------------------------

    def test_gpu0_vram_ok(self) -> None:
        result = check_gpu0_vram_headroom(min_free_mib=4096, runner=self._make_ok_runner())
        self.assertTrue(result["ok"])
        self.assertEqual(result["free_mib"], 57344)

    def test_gpu0_vram_low(self) -> None:
        result = check_gpu0_vram_headroom(min_free_mib=4096, runner=self._make_fail_runner())
        self.assertFalse(result["ok"])
        self.assertEqual(result["severity"], "warning")
        self.assertEqual(result["free_mib"], 1024)

    def test_gpu0_vram_never_queries_gpu1(self) -> None:
        """The runner must receive `-i 0`, never `-i 1`."""
        calls: list[list[str]] = []
        def recording_runner(argv: list[str], timeout: int = 15) -> tuple[int, str, str]:
            calls.append(argv)
            return (0, "8192, 57344\n", "")
        check_gpu0_vram_headroom(runner=recording_runner)
        self.assertEqual(len(calls), 1)
        self.assertIn("0", calls[0])
        self.assertNotIn("1", [a for a in calls[0] if a.isdigit()])

    # -- disk headroom ------------------------------------------------------

    def test_disk_headroom_ok(self) -> None:
        def fake_usage(path: str) -> Any:
            return type("Usage", (), {"free": 100 * 1024**3, "total": 500 * 1024**3})()
        result = check_disk_headroom(min_free_gb=20.0, disk_usage_fn=fake_usage)
        self.assertTrue(result["ok"])

    def test_disk_headroom_low(self) -> None:
        def fake_usage(path: str) -> Any:
            return type("Usage", (), {"free": 5 * 1024**3, "total": 500 * 1024**3})()
        result = check_disk_headroom(min_free_gb=20.0, disk_usage_fn=fake_usage)
        self.assertFalse(result["ok"])
        self.assertEqual(result["severity"], "warning")

    # -- RSI failed units ---------------------------------------------------

    def test_rsi_failed_units_none(self) -> None:
        """0 failed RSI services, even when an unrelated service is failed."""
        def runner(argv: list[str], timeout: int = 15) -> tuple[int, str, str]:
            assert argv[:2] == ["systemctl", "list-units"], argv
            return (
                0,
                "foo.service loaded failed failed Unrelated\n",
                "",
            )
        result = check_rsi_failed_units(runner=runner)
        self.assertTrue(result["ok"])
        self.assertEqual(result["severity"], "ok")
        self.assertEqual(result["detail"], "0 failed RSI services")
        self.assertEqual(result["failed_units"], [])

    def test_rsi_failed_units_present(self) -> None:
        """1+ failed RSI services -> ok=False, severity=warning."""
        def runner(argv: list[str], timeout: int = 15) -> tuple[int, str, str]:
            assert argv[:2] == ["systemctl", "list-units"], argv
            return (
                0,
                "axon-gpu-superopt-worker.service loaded failed failed Axon worker\n"
                "foo.service loaded failed failed Unrelated\n"
                "cere-research.service loaded failed failed CERE\n"
                "unrelated-timer.service loaded failed failed Not ours\n",
                "",
            )
        result = check_rsi_failed_units(runner=runner)
        self.assertFalse(result["ok"])
        self.assertEqual(result["severity"], "warning")
        self.assertEqual(
            result["failed_units"],
            ["axon-gpu-superopt-worker.service", "cere-research.service"],
        )
        self.assertIn("2 failed RSI service(s)", result["detail"])
        self.assertIn("axon-gpu-superopt-worker.service", result["detail"])

    def test_rsi_failed_units_systemctl_error(self) -> None:
        """Non-zero rc from systemctl list-units -> warning with empty list."""
        def runner(argv: list[str], timeout: int = 15) -> tuple[int, str, str]:
            return (1, "", "Failed to connect to bus\n")
        result = check_rsi_failed_units(runner=runner)
        self.assertFalse(result["ok"])
        self.assertEqual(result["severity"], "warning")
        self.assertIn("systemctl list-units failed (rc=1)", result["detail"])
        self.assertEqual(result["failed_units"], [])

    # -- compilebench freshness ---------------------------------------------

    def test_compilebench_fresh_ok(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            now_ts = dt.datetime.now().timestamp()
            fresh_ts = now_ts - 3600  # 1h old
            os.utime(base, (fresh_ts, fresh_ts))
            result = check_compilebench_freshness(
                latest_full=base, max_age_hours=24.0, now_ts=now_ts
            )
            self.assertTrue(result["ok"])
            self.assertEqual(result["severity"], "ok")
            self.assertIn("fresh", result["detail"])

    def test_compilebench_stale_warn(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            now_ts = dt.datetime.now().timestamp()
            stale_ts = now_ts - 90000  # 25h old
            os.utime(base, (stale_ts, stale_ts))
            result = check_compilebench_freshness(
                latest_full=base, max_age_hours=24.0, now_ts=now_ts
            )
            self.assertFalse(result["ok"])
            self.assertEqual(result["severity"], "warning")
            # NOT a blocker so clean hosts without compilebench do not hard-fail
            self.assertNotEqual(result["severity"], "blocker")
            self.assertIn("stale", result["detail"])

    def test_compilebench_missing_warn(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "no-such-latest-full"
            result = check_compilebench_freshness(latest_full=missing)
            self.assertFalse(result["ok"])
            self.assertEqual(result["severity"], "warning")
            self.assertNotEqual(result["severity"], "blocker")
            self.assertIn("missing", result["detail"])

    # -- run_doctor aggregation --------------------------------------------

    def test_run_doctor_all_pass(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            # Create frozen baselines
            for name in FROZEN_BASELINE_NAMES:
                (base / name).write_text('{"ok": true}', encoding="utf-8")
            baseline_paths = tuple(base / n for n in FROZEN_BASELINE_NAMES)

            # Create source + binary for freshness
            src = base / "crates" / "axon-metal" / "src"
            src.mkdir(parents=True)
            rs = src / "k.rs"
            rs.write_text("fn f(){}", encoding="utf-8")
            bin1 = base / "axon-metal"
            bin1.write_text("b", encoding="utf-8")
            bin2 = base / "axon-cc"
            bin2.write_text("b", encoding="utf-8")

            def usage(path: str) -> Any:
                return type("U", (), {"free": 200 * 1024**3, "total": 1000 * 1024**3})()

            cb = base / "compilebench-latest-full"
            cb.mkdir()
            os.utime(cb, (now_ts := dt.datetime.now().timestamp(), now_ts))

            report = run_doctor(
                baselines_dir=base,
                tmp_dir=base / "empty_tmp",
                repo_root=base,
                bin_paths=(bin1, bin2),
                sidecar_url="http://127.0.0.1:18499/health",
                compilebench_latest=cb,
                now_ts=now_ts,
                runner=self._make_ok_runner(),
                opener=self._ok_opener,
                disk_usage_fn=usage,
            )
            self.assertEqual(report["schema"], SCHEMA)
            self.assertTrue(report["ok"])
            self.assertEqual(report["blockers_failed"], 0)
            self.assertEqual(report["warnings"], 0)
            self.assertEqual(len(report["checks"]), 10)

    def test_run_doctor_blocker_propagates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            # No baselines created -> missing -> blocker
            report = run_doctor(
                baselines_dir=base,
                tmp_dir=base / "empty_tmp",
                repo_root=base,
                bin_paths=(base / "noexist",),
                runner=self._make_fail_runner(),  # one service inactive
                opener=self._bad_opener,
                disk_usage_fn=lambda p: type("U", (), {"free": 200 * 1024**3, "total": 1000 * 1024**3})(),
            )
            self.assertFalse(report["ok"])
            self.assertGreater(report["blockers_failed"], 0)

    # -- renderer -----------------------------------------------------------

    def test_render_table(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            for name in FROZEN_BASELINE_NAMES:
                (base / name).write_text('{}', encoding="utf-8")
            cb = base / "cb-latest-full"
            cb.mkdir()
            report = run_doctor(
                baselines_dir=base,
                tmp_dir=base,
                repo_root=base,
                bin_paths=(),
                compilebench_latest=cb,
                runner=self._make_ok_runner(),
                opener=self._ok_opener,
                disk_usage_fn=lambda p: type("U", (), {"free": 200 * 1024**3, "total": 1000 * 1024**3})(),
            )
            text = render_table(report)
            self.assertIn("axon.rsi_doctor/1", text)
            self.assertIn("PASS", text)
            self.assertIn("systemd_services", text)
            self.assertIn("frozen_baselines", text)
            self.assertIn("compilebench_freshness", text)

    # -- edge cases ---------------------------------------------------------

    def test_binary_freshness_no_source(self) -> None:
        """No source files -> skipped, always ok."""
        with tempfile.TemporaryDirectory() as td:
            result = check_binary_freshness(
                repo_root=Path(td),
                bin_paths=(Path(td) / "fake",),
                metal_src_dir=Path(td) / "nonexistent",
            )
            self.assertTrue(result["ok"])

    def test_gpu0_vram_parse_error(self) -> None:
        def bad_runner(argv: list[str], timeout: int = 15) -> tuple[int, str, str]:
            return (0, "notanumber,alsoanumber\n", "")
        result = check_gpu0_vram_headroom(runner=bad_runner)
        self.assertFalse(result["ok"])
        self.assertIn("Cannot parse", result["detail"])

    def test_gpu0_vram_nvidia_smi_failure(self) -> None:
        def fail_runner(argv: list[str], timeout: int = 15) -> tuple[int, str, str]:
            return (1, "", "NVIDIA-SMI has failed\n")
        result = check_gpu0_vram_headroom(runner=fail_runner)
        self.assertFalse(result["ok"])

    # -- runaway cpu procs ---------------------------------------------------

    def test_runaway_cpu_procs_clean(self) -> None:
        """Clean ps output: daemons and normal processes are not flagged."""
        def clean_runner(argv: list[str], timeout: int = 15) -> tuple[int, str, str]:
            assert argv[:1] == ["ps"], argv
            return (
                0,
                # Long-running cered daemon (high cpu but a daemon, not bench/test)
                "  1001  0.1  86400 /usr/bin/python3 /usr/local/bin/cered --serve\n"
                # warm_weightlab daemon
                "  1002  0.2  7200  python3 /opt/forge/warm_weightlab --serve\n"
                # fusen_router daemon
                "  1003  0.3  5400  python3 tools/fusen_router.py\n"
                # sidecar process
                "  1004  0.5  3600  python3 tools/gpu0_lora_sidecar.py --serve\n"
                # Normal short-lived process (low cpu)
                "  1005  5.0    60  python3 tools/some_tool.py\n"
                # High cpu but short elapsed (under min_elapsed_s)
                "  1006 99.0   100  python3 tools/foo.py --self-test\n"
                # High cpu but not a bench/test/tool process
                "  1007 95.0  9000  /usr/bin/myapp --background\n",
                "",
            )
        result = check_runaway_cpu_procs(runner=clean_runner)
        self.assertTrue(result["ok"])
        self.assertEqual(result["severity"], "ok")
        self.assertEqual(result["detail"], "0 runaway bench/test procs")
        self.assertEqual(result["runaway_procs"], [])

    def test_runaway_cpu_procs_flagged(self) -> None:
        """A 99.8% CPU, 11000s elapsed --self-test process is flagged."""
        def flagged_runner(argv: list[str], timeout: int = 15) -> tuple[int, str, str]:
            assert argv[:1] == ["ps"], argv
            return (
                0,
                "  2001 99.8 11000 python3 tools/foo.py --self-test\n",
                "",
            )
        result = check_runaway_cpu_procs(runner=flagged_runner)
        self.assertFalse(result["ok"])
        self.assertEqual(result["severity"], "warning")
        self.assertIn("1 runaway proc(s)", result["detail"])
        self.assertIn("pid=2001", result["detail"])
        self.assertEqual(len(result["runaway_procs"]), 1)
        self.assertEqual(result["runaway_procs"][0]["pid"], "2001")

    def test_runaway_cpu_procs_ps_failure(self) -> None:
        """ps returning non-zero rc -> warning with empty list."""
        def fail_runner(argv: list[str], timeout: int = 15) -> tuple[int, str, str]:
            return (1, "", "ps: command not found\n")
        result = check_runaway_cpu_procs(runner=fail_runner)
        self.assertFalse(result["ok"])
        self.assertEqual(result["severity"], "warning")
        self.assertIn("ps failed", result["detail"])
        self.assertEqual(result["runaway_procs"], [])

    def test_runaway_cpu_procs_tools_python_flagged(self) -> None:
        """A long-running python tools/ process (no --serve/sidecar) is flagged."""
        def tools_runner(argv: list[str], timeout: int = 15) -> tuple[int, str, str]:
            assert argv[:1] == ["ps"], argv
            return (
                0,
                "  3001 85.0  4000 python3 tools/heavy_compute.py\n"
                "  3002 82.0  3000 python3 tools/bench_runner.py --bench\n",
                "",
            )
        result = check_runaway_cpu_procs(runner=tools_runner)
        self.assertFalse(result["ok"])
        self.assertEqual(result["severity"], "warning")
        self.assertEqual(len(result["runaway_procs"]), 2)
        self.assertIn("2 runaway proc(s)", result["detail"])


def _run_self_test() -> None:
    import os
    import io

    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(_DoctorSelfTest)
    runner = unittest.TextTestRunner(
        stream=io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace"),
        verbosity=2,
    )
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Axon RSI full-stack healthcheck (Pillar 10 #453 + Pillar 8 #381)",
    )
    parser.add_argument(
        "--json", action="store_true",
        help="Output machine-readable JSON instead of human table",
    )
    parser.add_argument(
        "--self-test", action="store_true",
        help="Run hermetic self-test suite (zero host/systemd/GPU calls)",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        _run_self_test()
        return 0  # unreachable; _run_self_test calls sys.exit

    report = run_doctor()
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print(render_table(report))

    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())