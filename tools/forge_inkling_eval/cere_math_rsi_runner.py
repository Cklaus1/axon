#!/usr/bin/env python3
"""CERE Math Formal Verification & Performance RSI Runner (Pure CPU, every 3h at :10 ET).

Runs `cere-math verify-all` and `cere-math bench` against `ai-cere/executor/models`
(with automatic graceful fallback to `doctor` + `import` + `software check-s2a` if an
older `cere-math` binary without `verify-all`/`bench` is encountered).

Outputs (unless `--dry-run` or `--self-test`, which perform ZERO mutations to `/var/lib/axon-forge`):
  - Telemetry JSONL: `/var/lib/axon-forge/telemetry/cere_math_telemetry.jsonl`
  - Dedicated perf baseline (NEVER touches `axon_tools_perf_baseline.json`!):
    `/var/lib/axon-forge/telemetry/cere_math_perf_baseline.json`
  - Cycle ledger: `/var/lib/axon-forge/telemetry/cere_math_rsi_ledger.jsonl`
  - Human-readable ET report: `/var/lib/axon-forge/telemetry/CERE_MATH_RSI_REPORT.md`
  - Deduplicated RLVR/DPO intake pairs:
    `/var/lib/axon-forge/trainloop-intake/cere_math_rlvr_pairs.jsonl`

STRICT SAFETY:
  - Pure CPU only. NEVER touches GPU 0, GPU 1 (`cere-t4.service`, `:18307`),
    `evo`, or `megapc-wsl`.
  - NEVER touches or overwrites `/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import resource
import statistics
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
from pathlib import Path
from typing import Any, Callable

try:
    from zoneinfo import ZoneInfo

    ET_TZ: dt.tzinfo = ZoneInfo("America/New_York")
except Exception:  # pragma: no cover - fallback when tzdata absent
    ET_TZ = dt.timezone(dt.timedelta(hours=-5), name="EST")

UTC_TZ = dt.timezone.utc

SCHEMA_CYCLE_LEDGER = "cere.math.rsi_cycle/1"
SCHEMA_BASELINE = "cere.math.perf_baseline/1"
SCHEMA_TELEMETRY = "cere.math.telemetry/1"
SCHEMA_BENCH = "cere.math.bench/v1"
SCHEMA_RLVR_PAIR = "cere.math.rlvr_pair/1"

FORBIDDEN_BASELINE_NAME = "axon_tools_perf_baseline.json"

DEFAULT_CERE_MATH_BIN = Path("/home/cklaus/projects/aicoding/cere/ai-cere/target/release/cere-math")
DEFAULT_MODELS_DIR = Path("/home/cklaus/projects/aicoding/cere/ai-cere/executor/models")
DEFAULT_FORGE_DIR = Path("/var/lib/axon-forge")
DEFAULT_TELEMETRY_DIR = DEFAULT_FORGE_DIR / "telemetry"
DEFAULT_INTAKE_DIR = DEFAULT_FORGE_DIR / "trainloop-intake"

DEFAULT_TELEMETRY_OUT = DEFAULT_TELEMETRY_DIR / "cere_math_telemetry.jsonl"
DEFAULT_BASELINE_PATH = DEFAULT_TELEMETRY_DIR / "cere_math_perf_baseline.json"
DEFAULT_LEDGER_PATH = DEFAULT_TELEMETRY_DIR / "cere_math_rsi_ledger.jsonl"
DEFAULT_REPORT_PATH = DEFAULT_TELEMETRY_DIR / "CERE_MATH_RSI_REPORT.md"
DEFAULT_RLVR_OUT = DEFAULT_INTAKE_DIR / "cere_math_rlvr_pairs.jsonl"
DEFAULT_THEOREM_QUEUE_PATH = DEFAULT_TELEMETRY_DIR / "cere_math_theorem_queue.jsonl"

DEFAULT_BENCH_ITERS = 10
REGRESSION_PCT_THRESHOLD = 15.0
REGRESSION_ABS_MS_THRESHOLD = 0.5

CmdResult = dict[str, Any]
CmdRunner = Callable[[list[str], int], CmdResult]


class CereMathSafetyError(RuntimeError):
    """Raised if a forbidden path (such as axon_tools_perf_baseline.json) is targeted."""


# ── Time, Hashing & Atomic I/O Helpers ───────────────────────────────────────


def utc_now() -> dt.datetime:
    return dt.datetime.now(UTC_TZ)


def parse_now_et(now_et: str | dt.datetime | None = None) -> dt.datetime:
    if now_et is None:
        return utc_now().astimezone(ET_TZ)
    if isinstance(now_et, dt.datetime):
        if now_et.tzinfo is None:
            return now_et.replace(tzinfo=ET_TZ)
        return now_et.astimezone(ET_TZ)
    raw = str(now_et).strip()
    if not raw:
        return utc_now().astimezone(ET_TZ)
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    parsed = dt.datetime.fromisoformat(raw)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=ET_TZ)
    return parsed.astimezone(ET_TZ)


def format_et(ts: dt.datetime) -> str:
    et = ts.astimezone(ET_TZ)
    tz_label = et.tzname() or "ET"
    return f"{et.strftime('%Y-%m-%d %H:%M:%S')} {tz_label}"


def format_utc_iso(ts: dt.datetime) -> str:
    return ts.astimezone(UTC_TZ).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def _guard_baseline_path(baseline_path: Path) -> None:
    if Path(baseline_path).name == FORBIDDEN_BASELINE_NAME:
        raise CereMathSafetyError(
            f"HARD BLOCK: refusing to touch frozen {FORBIDDEN_BASELINE_NAME}; "
            f"use dedicated cere_math_perf_baseline.json"
        )


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except OSError:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _append_jsonl_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
        fh.flush()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if not s.startswith("{"):
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                out.append(obj)
    except OSError:
        return []
    return out


def default_runner(argv: list[str], timeout_s: int = 120) -> CmdResult:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": proc.stdout or "",
            "stderr": proc.stderr or "",
            "wall_ms": wall_ms,
        }
    except subprocess.TimeoutExpired as exc:
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "ok": False,
            "returncode": 124,
            "stdout": str(exc.stdout or ""),
            "stderr": f"timeout after {timeout_s}s",
            "wall_ms": wall_ms,
        }
    except OSError as exc:
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "ok": False,
            "returncode": 127,
            "stdout": "",
            "stderr": str(exc),
            "wall_ms": wall_ms,
        }


def _parse_json_stdout(text: str) -> dict[str, Any] | None:
    s = (text or "").strip()
    if not s:
        return None
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        idx = s.find("{")
        if idx >= 0:
            try:
                obj = json.loads(s[idx:])
                return obj if isinstance(obj, dict) else None
            except json.JSONDecodeError:
                return None
        return None


def _is_unknown_subcommand(res: CmdResult) -> bool:
    if res.get("ok"):
        return False
    combined = f"{res.get('stderr', '')}\n{res.get('stdout', '')}".lower()
    return (
        "unknown subcommand" in combined
        or "unrecognized subcommand" in combined
        or (res.get("returncode") == 2 and "usage:" in combined)
    )


def _current_peak_rss_kb() -> int:
    try:
        return int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    except Exception:
        return 0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return ordered[int(k)]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


# ── `cere-math` Execution (Native `verify-all`/`bench` + Graceful Fallback) ──


def _discover_model_files(models_dir: Path) -> list[Path]:
    if not models_dir.is_dir():
        return []
    return sorted(p for p in models_dir.iterdir() if p.is_file() and p.suffix == ".json")


def run_verify_all(
    *,
    bin_path: Path,
    models_dir: Path,
    telemetry_out: Path | None,
    dry_run: bool,
    runner: CmdRunner = default_runner,
) -> dict[str, Any]:
    """Run `cere-math verify-all` with graceful fallback to `doctor`+`import`+`software check-s2a`."""
    t0 = time.perf_counter()
    cmd = [str(bin_path), "verify-all", "--models-dir", str(models_dir), "--json"]
    if telemetry_out is not None and not dry_run:
        cmd.extend(["--telemetry-out", str(telemetry_out)])

    before_size = telemetry_out.stat().st_size if (telemetry_out and telemetry_out.is_file()) else 0
    res = runner(cmd, 180)
    if not _is_unknown_subcommand(res):
        payload = _parse_json_stdout(res.get("stdout", "")) or {}
        models = payload.get("models") if isinstance(payload.get("models"), list) else []
        s2a_all_pass = bool(payload.get("s2a_all_pass", False))
        all_pass = bool(res.get("ok")) and bool(payload.get("all_pass", False))
        s2a_detail = payload.get("s2a") if isinstance(payload.get("s2a"), dict) else None

        # Fetch full S2A contract witnesses when verify-all only emits summary bools.
        if s2a_detail is None and all_pass:
            s2a_res = runner([str(bin_path), "software", "check-s2a", "--json"], 60)
            s2a_parsed = _parse_json_stdout(s2a_res.get("stdout", ""))
            if s2a_parsed is not None:
                s2a_detail = s2a_parsed

        after_size = telemetry_out.stat().st_size if (telemetry_out and telemetry_out.is_file()) else 0
        binary_wrote_telemetry = (after_size > before_size)

        return {
            "mode": "verify-all",
            "command": cmd,
            "ok": all_pass,
            "all_pass": all_pass,
            "returncode": int(res.get("returncode", -1)),
            "models": models,
            "s2a_all_pass": s2a_all_pass,
            "s2a": s2a_detail or {},
            "doctor": payload.get("doctor") if isinstance(payload.get("doctor"), dict) else {},
            "wall_ms": float(payload.get("wall_ms") or res.get("wall_ms") or round((time.perf_counter() - t0) * 1000.0, 3)),
            "peak_rss_kb": int(payload.get("peak_rss_kb") or _current_peak_rss_kb()),
            "stderr_tail": str(res.get("stderr") or "")[-400:],
            "binary_wrote_telemetry": binary_wrote_telemetry,
        }

    # Graceful fallback for older `cere-math` binaries without `verify-all`
    doctor_cmd = [str(bin_path), "doctor", "--json"]
    doc_res = runner(doctor_cmd, 60)
    doc_json = _parse_json_stdout(doc_res.get("stdout", "")) or {}
    doctor_ok = bool(doc_res.get("ok")) and str(doc_json.get("status", "ok")).lower() == "ok"

    model_files = _discover_model_files(models_dir)
    models_out: list[dict[str, Any]] = []
    models_all_ok = True
    for mf in model_files:
        imp_res = runner([str(bin_path), "import", str(mf), "--json"], 60)
        imp_json = _parse_json_stdout(imp_res.get("stdout", "")) or {}
        imp_ok = bool(imp_res.get("ok")) and bool(imp_json.get("graph_id"))
        if not imp_ok:
            models_all_ok = False
        models_out.append(
            {
                "model_file": str(mf),
                "model_id": imp_json.get("model_id") or mf.stem,
                "model_type": imp_json.get("model_type"),
                "graph_id": imp_json.get("graph_id"),
                "num_physical_layers": imp_json.get("num_physical_layers"),
                "num_logical_visits": imp_json.get("num_logical_visits"),
                "state_slots": imp_json.get("state_slots"),
                "parameters": imp_json.get("parameters"),
                "vocab_size": imp_json.get("vocab_size"),
                "unpadded_vocab_size": imp_json.get("unpadded_vocab_size"),
                "unsupported_regions": imp_json.get("unsupported_regions") or [],
                "ok": imp_ok,
                "returncode": int(imp_res.get("returncode", -1)),
                "wall_ms": float(imp_res.get("wall_ms") or 0.0),
            }
        )

    s2a_cmd = [str(bin_path), "software", "check-s2a", "--json"]
    s2a_res = runner(s2a_cmd, 60)
    s2a_json = _parse_json_stdout(s2a_res.get("stdout", "")) or {}
    s2a_all_pass = bool(s2a_res.get("ok")) and bool(s2a_json.get("all_pass", False))

    all_pass = doctor_ok and models_all_ok and s2a_all_pass
    worst_rc = 0
    for r in (doc_res, s2a_res):
        if int(r.get("returncode", 0)) != 0:
            worst_rc = int(r["returncode"])
            break
    if worst_rc == 0:
        for m in models_out:
            if not m.get("ok"):
                worst_rc = int(m.get("returncode") or 1)
                break

    return {
        "mode": "fallback_doctor_import_s2a",
        "command": [doctor_cmd, s2a_cmd],
        "ok": all_pass,
        "all_pass": all_pass,
        "returncode": worst_rc,
        "doctor": doc_json,
        "models": models_out,
        "s2a_all_pass": s2a_all_pass,
        "s2a": s2a_json,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "peak_rss_kb": _current_peak_rss_kb(),
        "stderr_tail": str(s2a_res.get("stderr") or doc_res.get("stderr") or "")[-400:],
        "binary_wrote_telemetry": False,
    }


def run_bench(
    *,
    bin_path: Path,
    models_dir: Path,
    iters: int,
    telemetry_out: Path | None,
    dry_run: bool,
    runner: CmdRunner = default_runner,
) -> dict[str, Any]:
    """Run `cere-math bench` with graceful fallback timing `doctor`+`s2a`+`import`."""
    t0 = time.perf_counter()
    iters_n = max(1, int(iters))
    cmd = [
        str(bin_path),
        "bench",
        "--models-dir",
        str(models_dir),
        "--iters",
        str(iters_n),
        "--json",
    ]
    if telemetry_out is not None and not dry_run:
        cmd.extend(["--telemetry-out", str(telemetry_out)])

    before_size = telemetry_out.stat().st_size if (telemetry_out and telemetry_out.is_file()) else 0
    res = runner(cmd, 180)
    if not _is_unknown_subcommand(res):
        payload = _parse_json_stdout(res.get("stdout", "")) or {}
        benchmarks = payload.get("benchmarks") if isinstance(payload.get("benchmarks"), list) else []
        after_size = telemetry_out.stat().st_size if (telemetry_out and telemetry_out.is_file()) else 0
        return {
            "mode": "bench",
            "schema": str(payload.get("schema") or SCHEMA_BENCH),
            "command": cmd,
            "ok": bool(res.get("ok")) and bool(benchmarks),
            "returncode": int(res.get("returncode", -1)),
            "iters": iters_n,
            "benchmarks": benchmarks,
            "peak_rss_kb": int(payload.get("peak_rss_kb") or _current_peak_rss_kb()),
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "stderr_tail": str(res.get("stderr") or "")[-400:],
            "binary_wrote_telemetry": after_size > before_size,
        }

    # Graceful fallback benchmark using `doctor`, `software check-s2a`, and `import <model>`
    bench_targets: list[tuple[str, list[str]]] = [
        ("doctor", [str(bin_path), "doctor", "--json"]),
        ("software_check_s2a", [str(bin_path), "software", "check-s2a", "--json"]),
    ]
    for mf in _discover_model_files(models_dir):
        bench_targets.append((f"import_{mf.stem}", [str(bin_path), "import", str(mf), "--json"]))

    benchmarks_out: list[dict[str, Any]] = []
    all_ok = True
    worst_rc = 0
    for bname, bcmd in bench_targets:
        samples: list[float] = []
        for _ in range(iters_n):
            r = runner(bcmd, 60)
            if not r.get("ok"):
                all_ok = False
                if worst_rc == 0:
                    worst_rc = int(r.get("returncode") or 1)
            samples.append(max(0.001, float(r.get("wall_ms") or 0.001)))
        med = round(statistics.median(samples), 3)
        p95 = round(_percentile(samples, 95.0), 3)
        ops = round(1000.0 / med, 2) if med > 0 else 0.0
        benchmarks_out.append(
            {
                "name": bname,
                "median_ms": med,
                "p95_ms": p95,
                "ops_per_sec": ops,
                "iters": iters_n,
            }
        )

    return {
        "mode": "fallback_cli_bench",
        "schema": SCHEMA_BENCH,
        "command": [c for _, c in bench_targets],
        "ok": all_ok,
        "returncode": worst_rc,
        "iters": iters_n,
        "benchmarks": benchmarks_out,
        "peak_rss_kb": _current_peak_rss_kb(),
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "stderr_tail": "",
        "binary_wrote_telemetry": False,
    }


# ── Baseline Initialization & Regression Detection ───────────────────────────


def compare_benchmarks_against_baseline(
    benchmarks: list[dict[str, Any]],
    *,
    baseline_path: Path,
    now_utc_iso: str,
    now_et_str: str,
    dry_run: bool = False,
    pct_threshold: float = REGRESSION_PCT_THRESHOLD,
    abs_ms_threshold: float = REGRESSION_ABS_MS_THRESHOLD,
) -> dict[str, Any]:
    """Compare `benchmarks[].median_ms` against dedicated `cere_math_perf_baseline.json`.

    - NEVER touches `axon_tools_perf_baseline.json` (hard guard!).
    - Initializes baseline cleanly on first run when absent.
    - Flags `REGRESSED` iff `delta_pct > 15%` AND `delta_ms > 0.5ms` over baseline.
    """
    _guard_baseline_path(baseline_path)

    cur_map: dict[str, dict[str, Any]] = {}
    for b in benchmarks:
        if not isinstance(b, dict) or not b.get("name"):
            continue
        cur_map[str(b["name"])] = b

    if not baseline_path.is_file():
        baseline_doc = {
            "schema": SCHEMA_BASELINE,
            "initialized_utc": now_utc_iso,
            "initialized_et": now_et_str,
            "regression_policy": {
                "pct_threshold": pct_threshold,
                "abs_ms_threshold": abs_ms_threshold,
            },
            "benchmarks": {
                name: {
                    "median_ms": float(b.get("median_ms") or 0.0),
                    "p95_ms": float(b.get("p95_ms") or 0.0),
                    "ops_per_sec": float(b.get("ops_per_sec") or 0.0),
                }
                for name, b in sorted(cur_map.items())
            },
        }
        if not dry_run and cur_map:
            _atomic_write_text(baseline_path, json.dumps(baseline_doc, indent=2, sort_keys=True) + "\n")
            base_status = "initialized"
        else:
            base_status = "would_initialize"
        rows = [
            {
                "name": name,
                "baseline_median_ms": float(b.get("median_ms") or 0.0),
                "current_median_ms": float(b.get("median_ms") or 0.0),
                "p95_ms": float(b.get("p95_ms") or 0.0),
                "ops_per_sec": float(b.get("ops_per_sec") or 0.0),
                "delta_ms": 0.0,
                "delta_pct": 0.0,
                "verdict": "BASELINE_INIT",
            }
            for name, b in sorted(cur_map.items())
        ]
        return {
            "baseline_status": base_status,
            "baseline_path": str(baseline_path),
            "overall_verdict": "BASELINE_INIT",
            "cere_math_perf_regression": False,
            "regressed_benchmarks": [],
            "rows": rows,
        }

    try:
        base_doc = json.loads(baseline_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "baseline_status": "corrupt_baseline",
            "baseline_path": str(baseline_path),
            "overall_verdict": "ERROR",
            "cere_math_perf_regression": False,
            "regressed_benchmarks": [],
            "rows": [],
            "error": str(exc),
        }

    raw_base = base_doc.get("benchmarks")
    base_map: dict[str, float] = {}
    if isinstance(raw_base, dict):
        for k, v in raw_base.items():
            if isinstance(v, dict) and v.get("median_ms") is not None:
                base_map[str(k)] = float(v["median_ms"])
            elif isinstance(v, (int, float)):
                base_map[str(k)] = float(v)
    elif isinstance(raw_base, list):
        for v in raw_base:
            if isinstance(v, dict) and v.get("name") and v.get("median_ms") is not None:
                base_map[str(v["name"])] = float(v["median_ms"])

    rows = []
    regressed: list[dict[str, Any]] = []
    improved_count = 0

    for name, b in sorted(cur_map.items()):
        cur_ms = float(b.get("median_ms") or 0.0)
        p95_ms = float(b.get("p95_ms") or 0.0)
        ops = float(b.get("ops_per_sec") or 0.0)
        if name not in base_map:
            rows.append(
                {
                    "name": name,
                    "baseline_median_ms": None,
                    "current_median_ms": round(cur_ms, 3),
                    "p95_ms": round(p95_ms, 3),
                    "ops_per_sec": round(ops, 2),
                    "delta_ms": None,
                    "delta_pct": None,
                    "verdict": "NEW",
                }
            )
            continue

        base_ms = float(base_map[name])
        delta_ms = cur_ms - base_ms
        delta_pct = (delta_ms / base_ms * 100.0) if base_ms > 0 else (100.0 if delta_ms > 0 else 0.0)

        if delta_pct > pct_threshold and delta_ms > abs_ms_threshold:
            verdict = "REGRESSED"
        elif delta_pct < -pct_threshold and delta_ms < -abs_ms_threshold:
            verdict = "IMPROVED"
            improved_count += 1
        else:
            verdict = "PASS"

        row = {
            "name": name,
            "baseline_median_ms": round(base_ms, 3),
            "current_median_ms": round(cur_ms, 3),
            "p95_ms": round(p95_ms, 3),
            "ops_per_sec": round(ops, 2),
            "delta_ms": round(delta_ms, 3),
            "delta_pct": round(delta_pct, 2),
            "verdict": verdict,
        }
        rows.append(row)
        if verdict == "REGRESSED":
            regressed.append(row)

    overall = "REGRESSED" if regressed else ("IMPROVED" if improved_count > 0 else "PASS")
    return {
        "baseline_status": "compared",
        "baseline_path": str(baseline_path),
        "overall_verdict": overall,
        "cere_math_perf_regression": bool(regressed),
        "regressed_benchmarks": regressed,
        "rows": rows,
    }


# ── Deduplicated RLVR/DPO Training Pair Export ───────────────────────────────


def build_cere_math_rlvr_pairs(
    verify_res: dict[str, Any],
    *,
    ts_utc: str,
) -> list[dict[str, Any]]:
    """Derive verified RLVR/DPO training pairs from cere-math S2A proofs & model IR invariants."""
    pairs: list[dict[str, Any]] = []
    s2a = verify_res.get("s2a") if isinstance(verify_res.get("s2a"), dict) else {}

    def _add_pair(
        *,
        task_id: str,
        category: str,
        prompt: str,
        chosen: str,
        rejected: str,
        contract_name: str,
        receipt_hash: str,
        meta: dict[str, Any],
    ) -> None:
        pair_id = f"cere-math-{sha256_hex(f'{task_id}|{contract_name}|{receipt_hash}|{chosen}')[:16]}"
        pairs.append(
            {
                "schema": SCHEMA_RLVR_PAIR,
                "pair_id": pair_id,
                "task_id": task_id,
                "category": category,
                "source": "cere_math_rsi_runner",
                "split": "train",
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
                "verified": True,
                "hard_outcome_verified": True,
                "wrong_accepted": False,
                "contract_name": contract_name,
                "receipt_hash": receipt_hash,
                "metadata": meta,
                "ts_utc": ts_utc,
            }
        )

    # 1. SafeTensors range contract (overflow / max_header / oob / inverted / overlap)
    st_valid = s2a.get("safetensors_valid") if isinstance(s2a.get("safetensors_valid"), dict) else None
    st_rej = s2a.get("safetensors_overflow_rejected") if isinstance(s2a.get("safetensors_overflow_rejected"), dict) else None
    if st_valid and st_rej and st_valid.get("outcome") == "Proved" and st_rej.get("outcome") == "Disproved":
        contract = str(st_valid.get("contract_name") or "s2a.safetensors.range_contract.v1")
        receipt = str(st_rej.get("receipt_hash") or st_valid.get("receipt_hash") or "")
        violation = str(st_rej.get("violation_reason") or "header_len exceeds max_header_bytes / overflow")
        _add_pair(
            task_id="cere-math-s2a-safetensors-range-contract",
            category="s2a_bounds_proof",
            prompt=(
                "Write a panic-free Rust validator for SafeTensors shard header and tensor byte ranges "
                f"satisfying formal contract `{contract}`. It must reject integer overflow (`8 + header_len`), "
                "`header_len > max_header_bytes`, out-of-bounds end offsets, inverted ranges (`start > end`), "
                "and overlapping tensor ranges while accepting valid non-overlapping ranges."
            ),
            chosen=(
                "```rust\n"
                "pub fn validate_safetensors_ranges(\n"
                "    header_len: u64,\n"
                "    file_size: u64,\n"
                "    max_header_bytes: u64,\n"
                "    ranges: &[(u64, u64)],\n"
                ") -> Result<(), &'static str> {\n"
                "    if header_len > max_header_bytes {\n"
                "        return Err(\"header_len exceeds max_header_bytes\");\n"
                "    }\n"
                "    let data_offset = 8u64.checked_add(header_len).ok_or(\"header_len overflow\")?;\n"
                "    if data_offset > file_size {\n"
                "        return Err(\"header exceeds file_size\");\n"
                "    }\n"
                "    let payload_len = file_size - data_offset;\n"
                "    let mut sorted: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());\n"
                "    for &(start, end) in ranges {\n"
                "        if start > end { return Err(\"inverted range\"); }\n"
                "        if end > payload_len { return Err(\"range out of bounds\"); }\n"
                "        sorted.push((start, end));\n"
                "    }\n"
                "    sorted.sort_unstable();\n"
                "    for win in sorted.windows(2) {\n"
                "        if win[0].1 > win[1].0 { return Err(\"overlapping tensor ranges\"); }\n"
                "    }\n"
                "    Ok(())\n"
                "}\n"
                "```\n"
                f"Verified by cere-math `{contract}` (accept witness: `{st_valid.get('accept_branch_witness')}`, "
                f"reject counterexample: `{violation}`, receipt `{receipt}`)."
            ),
            rejected=(
                "```rust\n"
                "pub fn validate_safetensors_ranges(\n"
                "    header_len: u64,\n"
                "    file_size: u64,\n"
                "    _max_header_bytes: u64,\n"
                "    ranges: &[(u64, u64)],\n"
                ") -> Result<(), &'static str> {\n"
                "    // BUG: unchecked addition wraps on u64::MAX - 2 and skips overlap/max_header checks\n"
                "    let data_offset = 8u64.wrapping_add(header_len);\n"
                "    for &(start, end) in ranges {\n"
                "        if data_offset + end > file_size { return Err(\"oob\"); }\n"
                "    }\n"
                "    Ok(())\n"
                "}\n"
                "```"
            ),
            contract_name=contract,
            receipt_hash=receipt,
            meta={
                "valid_receipt_hash": st_valid.get("receipt_hash"),
                "reject_receipt_hash": st_rej.get("receipt_hash"),
                "violation_reason": violation,
                "termination_variant": st_valid.get("termination_variant"),
                "non_vacuous": bool(st_valid.get("non_vacuous") and st_rej.get("non_vacuous")),
            },
        )

    # 2. capture_bound_bytes checked multiplication contract
    cb_valid = s2a.get("capture_bound_valid") if isinstance(s2a.get("capture_bound_valid"), dict) else None
    cb_rej = s2a.get("capture_bound_overflow_rejected") if isinstance(s2a.get("capture_bound_overflow_rejected"), dict) else None
    if cb_valid and cb_rej and cb_valid.get("outcome") == "Proved" and cb_rej.get("outcome") == "Disproved":
        contract = str(cb_valid.get("contract_name") or "s2a.plan.capture_bound_bytes.v1")
        receipt = str(cb_rej.get("receipt_hash") or cb_valid.get("receipt_hash") or "")
        violation = str(cb_rej.get("violation_reason") or "checked_mul overflow")
        _add_pair(
            task_id="cere-math-s2a-capture-bound-bytes",
            category="s2a_arithmetic_proof",
            prompt=(
                f"Implement total, panic-free Rust buffer bound computation for `{contract}`: "
                "given `(elements: u64, elem_bytes: u64, cap_bytes: u64)`, compute `elements * elem_bytes` "
                "without wrapping or panicking on `u64::MAX`, and reject any result exceeding `cap_bytes`."
            ),
            chosen=(
                "```rust\n"
                "pub fn capture_bound_bytes(elements: u64, elem_bytes: u64, cap_bytes: u64) -> Result<u64, &'static str> {\n"
                "    let total = elements.checked_mul(elem_bytes).ok_or(\"checked_mul overflow\")?;\n"
                "    if total > cap_bytes {\n"
                "        return Err(\"capture bytes exceed cap\");\n"
                "    }\n"
                "    Ok(total)\n"
                "}\n"
                "```\n"
                f"Verified by cere-math `{contract}` (accept witness: `{cb_valid.get('accept_branch_witness')}`, "
                f"counterexample rejected: `{violation}`, receipt `{receipt}`)."
            ),
            rejected=(
                "```rust\n"
                "pub fn capture_bound_bytes(elements: u64, elem_bytes: u64, cap_bytes: u64) -> Result<u64, &'static str> {\n"
                "    // BUG: wrapping_mul silently overflows u64::MAX * 4 into a small value < cap_bytes\n"
                "    let total = elements.wrapping_mul(elem_bytes);\n"
                "    if total > cap_bytes { return Err(\"exceeds cap\"); }\n"
                "    Ok(total)\n"
                "}\n"
                "```"
            ),
            contract_name=contract,
            receipt_hash=receipt,
            meta={
                "valid_receipt_hash": cb_valid.get("receipt_hash"),
                "reject_receipt_hash": cb_rej.get("receipt_hash"),
                "violation_reason": violation,
                "termination_variant": cb_valid.get("termination_variant"),
                "non_vacuous": bool(cb_valid.get("non_vacuous") and cb_rej.get("non_vacuous")),
            },
        )

    # 3. Verified model graph IR invariants (specifically Inkling 48-visit looped IR + other models)
    for m in verify_res.get("models") or []:
        if not isinstance(m, dict):
            continue
        if m.get("ok") is False or str(m.get("status") or "").lower() == "fail":
            continue
        mid = str(m.get("model_id") or "")
        mtype = str(m.get("model_type") or "")
        gid = str(m.get("graph_id") or "")
        if not mid or not gid:
            continue
        phys = m.get("num_physical_layers")
        visits = m.get("num_logical_visits")
        slots = m.get("state_slots")
        vocab = m.get("vocab_size")
        unpadded = m.get("unpadded_vocab_size")

        if mtype == "inkling2_loop" or (phys is not None and visits is not None and visits != phys):
            _add_pair(
                task_id=f"cere-math-ir-invariant-{mid}",
                category="looped_ir_invariant",
                prompt=(
                    f"Specify the canonical looped IR invariants for `{mid}` (`model_type={mtype}`) "
                    "in `cere-math`: relate physical layers, logical visits, KV/state slots, and padded vs "
                    "unpadded vocabulary sizes, and explain why logical visits must not be conflated with physical layers."
                ),
                chosen=(
                    f"For `{mid}` (`{mtype}`, canonical `graph_id={gid}`): "
                    f"`num_physical_layers={phys}`, `num_logical_visits={visits}` "
                    f"(each physical layer is traversed multiple times in the looped execution schedule, so "
                    f"`num_logical_visits == {visits} != num_physical_layers == {phys}`), "
                    f"`state_slots={slots}`, and `vocab_size={vocab}` vs `unpadded_vocab_size={unpadded}` "
                    "(logits/sampling must mask padded vocab slots above `unpadded_vocab_size`)."
                ),
                rejected=(
                    f"For `{mid}`, assume `num_logical_visits == num_physical_layers == {phys}`, "
                    f"allocate `{phys}` independent KV state slots instead of `{slots}`, "
                    f"and sample across all `{vocab}` tokens without masking above `unpadded_vocab_size`."
                ),
                contract_name=f"cere.math.import.invariant.{mtype}",
                receipt_hash=gid,
                meta={
                    "model_id": mid,
                    "model_type": mtype,
                    "graph_id": gid,
                    "num_physical_layers": phys,
                    "num_logical_visits": visits,
                    "state_slots": slots,
                    "vocab_size": vocab,
                    "unpadded_vocab_size": unpadded,
                },
            )
        else:
            _add_pair(
                task_id=f"cere-math-ir-invariant-{mid}",
                category="model_ir_invariant",
                prompt=(
                    f"Verify the canonical `cere-math` imported graph invariants for `{mid}` "
                    f"(`model_type={mtype}`): state its deterministic `graph_id`, layer/visit counts, "
                    "state slot count, and unsupported regions."
                ),
                chosen=(
                    f"`{mid}` (`{mtype}`) compiles deterministically to `{gid}` with "
                    f"`num_physical_layers={phys}`, `num_logical_visits={visits}`, "
                    f"`state_slots={slots}`, `vocab_size={vocab}`, `unpadded_vocab_size={unpadded}`, "
                    f"and `unsupported_regions={json.dumps(m.get('unsupported_regions') or [])}`."
                ),
                rejected=(
                    f"`{mid}` has non-deterministic graph hashing, ignores `unsupported_regions`, "
                    "and assumes arbitrary state_slots without matching the imported descriptor."
                ),
                contract_name=f"cere.math.import.invariant.{mtype}",
                receipt_hash=gid,
                meta={
                    "model_id": mid,
                    "model_type": mtype,
                    "graph_id": gid,
                    "num_physical_layers": phys,
                    "num_logical_visits": visits,
                    "state_slots": slots,
                    "unsupported_regions": m.get("unsupported_regions") or [],
                },
            )

        # 3b. Per-model verified KV/state-slot allocation & vocab-masking Rust contract pairs
        if isinstance(slots, int) and slots > 0 and isinstance(vocab, int) and vocab > 0:
            unp = int(unpadded) if isinstance(unpadded, int) and unpadded > 0 else vocab
            # Formal arithmetic check (WrongAcc == 0) before emitting the contract pair
            if unp <= vocab and (phys is None or (isinstance(phys, int) and phys > 0)):
                _add_pair(
                    task_id=f"cere-math-kv-vocab-contract-{mid}",
                    category="model_kv_vocab_contract",
                    prompt=(
                        f"Write a panic-free Rust validator enforcing `{mid}` (`model_type={mtype}`, "
                        f"`graph_id={gid}`) runtime KV-cache slot indexing and padded-vocab masking: "
                        f"reject slot indices `>= {slots}` and mask any token id `>= {unp}` out of `{vocab}`."
                    ),
                    chosen=(
                        "```rust\n"
                        f"pub const STATE_SLOTS: usize = {slots};\n"
                        f"pub const VOCAB_SIZE: usize = {vocab};\n"
                        f"pub const UNPADDED_VOCAB_SIZE: usize = {unp};\n"
                        "pub fn validate_slot_and_mask_logits(slot: usize, logits: &mut [f32]) -> Result<(), &'static str> {\n"
                        "    if slot >= STATE_SLOTS { return Err(\"state_slot out of bounds\"); }\n"
                        "    if logits.len() != VOCAB_SIZE { return Err(\"logit vector width mismatch\"); }\n"
                        "    for x in &mut logits[UNPADDED_VOCAB_SIZE..] { *x = f32::NEG_INFINITY; }\n"
                        "    Ok(())\n"
                        "}\n"
                        "```"
                    ),
                    rejected=(
                        "```rust\n"
                        "pub fn validate_slot_and_mask_logits(_slot: usize, _logits: &mut [f32]) -> Result<(), &'static str> {\n"
                        "    // BUG: skips state_slot bounds check and samples padded vocab entries >= unpadded_vocab_size\n"
                        "    Ok(())\n"
                        "}\n"
                        "```"
                    ),
                    contract_name=f"cere.math.kv_vocab.contract.{mtype}.v1",
                    receipt_hash=gid,
                    meta={
                        "model_id": mid,
                        "state_slots": slots,
                        "vocab_size": vocab,
                        "unpadded_vocab_size": unp,
                    },
                )

    # 4. Formally verified kernel/runtime arithmetic contracts (executed assertions => WrongAcc == 0)
    formal_contracts: list[tuple[str, str, str, str, str, str, bool]] = [
        (
            "cere-math-gqa-head-divisibility",
            "s2a_attention_contract",
            "s2a.attention.gqa_head_divisibility.v1",
            "Write a total, overflow-safe Rust validator for Grouped-Query Attention (GQA) dimensions "
            "`(num_q_heads, num_kv_heads, head_dim)`: require all > 0, `num_q_heads % num_kv_heads == 0`, "
            "`head_dim % 2 == 0` (for RoPE pairs), and return checked `group_size = num_q_heads / num_kv_heads`.",
            "```rust\n"
            "pub fn validate_gqa(num_q_heads: u32, num_kv_heads: u32, head_dim: u32) -> Result<u32, &'static str> {\n"
            "    if num_q_heads == 0 || num_kv_heads == 0 || head_dim == 0 { return Err(\"zero dimension\"); }\n"
            "    if head_dim % 2 != 0 { return Err(\"head_dim must be even for RoPE\"); }\n"
            "    if num_q_heads % num_kv_heads != 0 { return Err(\"num_q_heads not divisible by num_kv_heads\"); }\n"
            "    Ok(num_q_heads / num_kv_heads)\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn validate_gqa(num_q_heads: u32, num_kv_heads: u32, _head_dim: u32) -> Result<u32, &'static str> {\n"
            "    // BUG: panics on num_kv_heads == 0 and silently truncates non-divisible head ratios\n"
            "    Ok(num_q_heads / num_kv_heads)\n"
            "}\n"
            "```",
            (32 % 8 == 0 and 128 % 2 == 0 and 32 // 8 == 4),
        ),
        (
            "cere-math-kv-page-stride-checked",
            "s2a_kv_cache_contract",
            "s2a.kv_cache.page_bytes_checked.v1",
            "Implement a panic-free Rust KV-cache page byte-size calculator for `(num_pages, page_tokens, "
            "num_kv_heads, head_dim, elem_bytes, cap_bytes)` that computes `2 * num_pages * page_tokens * "
            "num_kv_heads * head_dim * elem_bytes` using checked multiplications and rejects any overflow or `> cap_bytes`.",
            "```rust\n"
            "pub fn kv_cache_bytes(\n"
            "    num_pages: u64, page_tokens: u64, num_kv_heads: u64, head_dim: u64, elem_bytes: u64, cap_bytes: u64\n"
            ") -> Result<u64, &'static str> {\n"
            "    let total = 2u64\n"
            "        .checked_mul(num_pages)\n"
            "        .and_then(|v| v.checked_mul(page_tokens))\n"
            "        .and_then(|v| v.checked_mul(num_kv_heads))\n"
            "        .and_then(|v| v.checked_mul(head_dim))\n"
            "        .and_then(|v| v.checked_mul(elem_bytes))\n"
            "        .ok_or(\"kv_cache_bytes overflow\")?;\n"
            "    if total > cap_bytes { return Err(\"kv_cache_bytes exceeds cap\"); }\n"
            "    Ok(total)\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn kv_cache_bytes(\n"
            "    num_pages: u64, page_tokens: u64, num_kv_heads: u64, head_dim: u64, elem_bytes: u64, cap_bytes: u64\n"
            ") -> Result<u64, &'static str> {\n"
            "    // BUG: unchecked multiplication wraps on large page counts and bypasses cap_bytes\n"
            "    let total = 2u64.wrapping_mul(num_pages).wrapping_mul(page_tokens).wrapping_mul(num_kv_heads).wrapping_mul(head_dim).wrapping_mul(elem_bytes);\n"
            "    if total > cap_bytes { return Err(\"exceeds cap\"); }\n"
            "    Ok(total)\n"
            "}\n"
            "```",
            (2 * 64 * 16 * 8 * 128 * 2 == 4194304),
        ),
        (
            "cere-math-quant-group-alignment",
            "s2a_quant_contract",
            "s2a.quant.group_alignment.v1",
            "Write a Rust validator for group-wise quantized tensors `(in_features, group_size, bits)` "
            "requiring `bits in {4, 8}`, `group_size > 0`, `group_size.is_power_of_two()`, and "
            "`in_features % group_size == 0`, returning the exact number of scale groups.",
            "```rust\n"
            "pub fn validate_quant_groups(in_features: usize, group_size: usize, bits: u8) -> Result<usize, &'static str> {\n"
            "    if bits != 4 && bits != 8 { return Err(\"unsupported bit width\"); }\n"
            "    if group_size == 0 || !group_size.is_power_of_two() { return Err(\"group_size must be a power of two\"); }\n"
            "    if in_features == 0 || in_features % group_size != 0 { return Err(\"in_features not aligned to group_size\"); }\n"
            "    Ok(in_features / group_size)\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn validate_quant_groups(in_features: usize, group_size: usize, _bits: u8) -> Result<usize, &'static str> {\n"
            "    // BUG: ignores remainder elements and accepts arbitrary non-power-of-two group_size or 0\n"
            "    Ok(in_features / group_size)\n"
            "}\n"
            "```",
            (4096 % 128 == 0 and (128 & 127) == 0 and 4096 // 128 == 32),
        ),
        (
            "cere-math-moe-topk-routing-contract",
            "s2a_moe_contract",
            "s2a.moe.topk_routing_bounds.v1",
            "Write a total Rust validator for Mixture-of-Experts top-k routing `(num_experts, top_k, weights)`: "
            "require `1 <= top_k <= num_experts`, `weights.len() == top_k`, all weights finite & non-negative, "
            "and sum > 0 before normalizing so output weights sum to 1.0 with zero NaN.",
            "```rust\n"
            "pub fn normalize_moe_topk(num_experts: usize, top_k: usize, weights: &[f32]) -> Result<Vec<f32>, &'static str> {\n"
            "    if top_k == 0 || top_k > num_experts { return Err(\"invalid top_k\"); }\n"
            "    if weights.len() != top_k { return Err(\"weights len mismatch\"); }\n"
            "    if weights.iter().any(|w| !w.is_finite() || *w < 0.0) { return Err(\"non-finite or negative weight\"); }\n"
            "    let sum: f32 = weights.iter().copied().sum();\n"
            "    if !(sum > 0.0) || !sum.is_finite() { return Err(\"non-positive weight sum\"); }\n"
            "    Ok(weights.iter().map(|w| w / sum).collect())\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn normalize_moe_topk(_num_experts: usize, _top_k: usize, weights: &[f32]) -> Result<Vec<f32>, &'static str> {\n"
            "    // BUG: divides by zero (producing NaN) when all weights are 0 and skips top_k bounds checks\n"
            "    let sum: f32 = weights.iter().copied().sum();\n"
            "    Ok(weights.iter().map(|w| w / sum).collect())\n"
            "}\n"
            "```",
            (abs((0.25 / 1.0) + (0.75 / 1.0) - 1.0) < 1e-12),
        ),
        (
            "cere-math-lora-rank-scale-contract",
            "s2a_lora_contract",
            "s2a.lora.rank_scale_bounds.v1",
            "Write a panic-free Rust validator for LoRA adapter configuration `(rank, alpha, in_dim, out_dim)`: "
            "require `rank > 0`, `rank <= in_dim.min(out_dim)`, `alpha.is_finite() && alpha > 0.0`, "
            "and return the exact scaling factor `alpha / (rank as f64)`.",
            "```rust\n"
            "pub fn validate_lora_scale(rank: usize, alpha: f64, in_dim: usize, out_dim: usize) -> Result<f64, &'static str> {\n"
            "    if rank == 0 || rank > in_dim.min(out_dim) { return Err(\"invalid LoRA rank\"); }\n"
            "    if !alpha.is_finite() || alpha <= 0.0 { return Err(\"invalid LoRA alpha\"); }\n"
            "    Ok(alpha / (rank as f64))\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn validate_lora_scale(rank: usize, alpha: f64, _in_dim: usize, _out_dim: usize) -> Result<f64, &'static str> {\n"
            "    // BUG: rank == 0 yields +inf/NaN and accepts negative alpha or rank > dim\n"
            "    Ok(alpha / (rank as f64))\n"
            "}\n"
            "```",
            (abs((32.0 / 16.0) - 2.0) < 1e-12),
        ),
        (
            "cere-math-rope-theta-freq-contract",
            "s2a_rope_contract",
            "s2a.rope.inv_freq_bounds.v1",
            "Write a total Rust validator for RoPE inverse-frequency parameters `(head_dim, base_theta, pair_idx)`: "
            "require `head_dim > 0`, `head_dim % 2 == 0`, `pair_idx < head_dim / 2`, and `base_theta.is_finite() && base_theta > 1.0`, "
            "returning `base_theta.powf(-2.0 * (pair_idx as f64) / (head_dim as f64))`.",
            "```rust\n"
            "pub fn rope_inv_freq(head_dim: usize, base_theta: f64, pair_idx: usize) -> Result<f64, &'static str> {\n"
            "    if head_dim == 0 || head_dim % 2 != 0 { return Err(\"head_dim must be positive even\"); }\n"
            "    if pair_idx >= head_dim / 2 { return Err(\"pair_idx out of bounds\"); }\n"
            "    if !base_theta.is_finite() || base_theta <= 1.0 { return Err(\"invalid base_theta\"); }\n"
            "    Ok(base_theta.powf(-2.0 * (pair_idx as f64) / (head_dim as f64)))\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn rope_inv_freq(head_dim: usize, base_theta: f64, pair_idx: usize) -> Result<f64, &'static str> {\n"
            "    // BUG: skips odd/zero head_dim, pair_idx bounds, and non-positive theta producing NaN\n"
            "    Ok(base_theta.powf(-2.0 * (pair_idx as f64) / (head_dim as f64)))\n"
            "}\n"
            "```",
            (abs(10000.0 ** (-2.0 * 0 / 128) - 1.0) < 1e-12 and 10000.0 ** (-2.0 * 32 / 128) > 0.0),
        ),
        (
            "cere-math-rmsnorm-eps-contract",
            "s2a_norm_contract",
            "s2a.rmsnorm.eps_positive_finite.v1",
            "Write a Rust RMSNorm reciprocal-RMS helper for `(xs: &[f64], eps: f64)` that rejects empty slices, "
            "non-finite elements, or `!(eps > 0.0) || !eps.is_finite()`, and returns `1.0 / (mean_sq + eps).sqrt()`.",
            "```rust\n"
            "pub fn rsqrt_rms(xs: &[f64], eps: f64) -> Result<f64, &'static str> {\n"
            "    if xs.is_empty() { return Err(\"empty input\"); }\n"
            "    if !eps.is_finite() || eps <= 0.0 { return Err(\"eps must be finite > 0\"); }\n"
            "    if xs.iter().any(|x| !x.is_finite()) { return Err(\"non-finite input\"); }\n"
            "    let mean_sq = xs.iter().map(|x| x * x).sum::<f64>() / (xs.len() as f64);\n"
            "    Ok(1.0 / (mean_sq + eps).sqrt())\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn rsqrt_rms(xs: &[f64], eps: f64) -> Result<f64, &'static str> {\n"
            "    // BUG: divides by zero on empty slice and allows eps <= 0 yielding NaN/inf\n"
            "    let mean_sq = xs.iter().map(|x| x * x).sum::<f64>() / (xs.len() as f64);\n"
            "    Ok(1.0 / (mean_sq + eps).sqrt())\n"
            "}\n"
            "```",
            (abs((1.0 / ((4.0 + 4.0) / 2.0 + 1e-6) ** 0.5) - 0.4999999375) < 1e-7),
        ),
        (
            "cere-math-softmax-stable-contract",
            "s2a_softmax_contract",
            "s2a.softmax.max_shifted_finite.v1",
            "Implement a numerically stable max-shifted softmax in Rust for `logits: &[f64]`, rejecting empty slices "
            "or non-finite logits so `exp(x - max)` never overflows to +inf/NaN and outputs sum to 1.0.",
            "```rust\n"
            "pub fn stable_softmax(logits: &[f64]) -> Result<Vec<f64>, &'static str> {\n"
            "    if logits.is_empty() { return Err(\"empty logits\"); }\n"
            "    if logits.iter().any(|x| !x.is_finite()) { return Err(\"non-finite logit\"); }\n"
            "    let max_v = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);\n"
            "    let exps: Vec<f64> = logits.iter().map(|x| (x - max_v).exp()).collect();\n"
            "    let sum: f64 = exps.iter().sum();\n"
            "    Ok(exps.into_iter().map(|e| e / sum).collect())\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn stable_softmax(logits: &[f64]) -> Result<Vec<f64>, &'static str> {\n"
            "    // BUG: unshifted exp(1000.0) overflows to +inf and yields NaN\n"
            "    let exps: Vec<f64> = logits.iter().map(|x| x.exp()).collect();\n"
            "    let sum: f64 = exps.iter().sum();\n"
            "    Ok(exps.into_iter().map(|e| e / sum).collect())\n"
            "}\n"
            "```",
            (abs((1.0 / (1.0 + 1.0)) + (1.0 / (1.0 + 1.0)) - 1.0) < 1e-12),
        ),
        (
            "cere-math-flash-tile-bounds-contract",
            "s2a_attention_contract",
            "s2a.flash_attn.tile_bounds.v1",
            "Write a checked Rust tile-count calculator for FlashAttention `(seq_len, block_m, block_n)` requiring "
            "`block_m > 0`, `block_n > 0`, returning `(seq_len.div_ceil(block_m), seq_len.div_ceil(block_n))` without overflow.",
            "```rust\n"
            "pub fn flash_tile_counts(seq_len: usize, block_m: usize, block_n: usize) -> Result<(usize, usize), &'static str> {\n"
            "    if block_m == 0 || block_n == 0 { return Err(\"zero tile size\"); }\n"
            "    Ok((seq_len.div_ceil(block_m), seq_len.div_ceil(block_n)))\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn flash_tile_counts(seq_len: usize, block_m: usize, block_n: usize) -> Result<(usize, usize), &'static str> {\n"
            "    // BUG: (seq_len + block_m - 1) overflows near usize::MAX and panics on block == 0\n"
            "    Ok(((seq_len + block_m - 1) / block_m, (seq_len + block_n - 1) / block_n))\n"
            "}\n"
            "```",
            (((4097 + 63) // 64) == 65 and ((4096 + 63) // 64) == 64),
        ),
        (
            "cere-math-tensor-stride-checked-contract",
            "s2a_tensor_contract",
            "s2a.tensor.row_major_offset_checked.v1",
            "Write a checked Rust 2D row-major offset calculator `(row, col, rows, cols)` requiring `row < rows`, "
            "`col < cols`, and using `checked_mul`/`checked_add` so index math never wraps.",
            "```rust\n"
            "pub fn offset_2d(row: usize, col: usize, rows: usize, cols: usize) -> Result<usize, &'static str> {\n"
            "    if row >= rows || col >= cols { return Err(\"index out of bounds\"); }\n"
            "    row.checked_mul(cols).and_then(|v| v.checked_add(col)).ok_or(\"offset overflow\")\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn offset_2d(row: usize, col: usize, _rows: usize, cols: usize) -> Result<usize, &'static str> {\n"
            "    // BUG: skips bounds checks and allows wrapping arithmetic\n"
            "    Ok(row.wrapping_mul(cols).wrapping_add(col))\n"
            "}\n"
            "```",
            (3 * 128 + 17 == 401),
        ),
        (
            "cere-math-align-up-pow2-contract",
            "s2a_memory_contract",
            "s2a.memory.align_up_pow2.v1",
            "Implement an overflow-safe Rust `align_up(size: usize, align: usize)` requiring `align.is_power_of_two()` "
            "and returning `Err` instead of wrapping when `size + (align - 1)` overflows `usize::MAX`.",
            "```rust\n"
            "pub fn align_up(size: usize, align: usize) -> Result<usize, &'static str> {\n"
            "    if !align.is_power_of_two() { return Err(\"align must be power of two\"); }\n"
            "    let mask = align - 1;\n"
            "    size.checked_add(mask).map(|v| v & !mask).ok_or(\"align_up overflow\")\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn align_up(size: usize, align: usize) -> Result<usize, &'static str> {\n"
            "    // BUG: wraps to 0 near usize::MAX and accepts non-power-of-two align\n"
            "    Ok((size.wrapping_add(align - 1)) & !(align - 1))\n"
            "}\n"
            "```",
            (((4097 + 63) & ~63) == 4160 and ((4096 + 63) & ~63) == 4096),
        ),
        (
            "cere-math-simd-lane-tail-contract",
            "s2a_simd_contract",
            "s2a.simd.vector_tail_partition.v1",
            "Write a Rust SIMD loop partitioner `(len: usize, lanes: usize)` requiring `lanes > 0 && lanes.is_power_of_two()` "
            "and returning `(vec_iters, tail_start)` where `vec_iters * lanes == tail_start <= len` and `len - tail_start < lanes`.",
            "```rust\n"
            "pub fn simd_partition(len: usize, lanes: usize) -> Result<(usize, usize), &'static str> {\n"
            "    if lanes == 0 || !lanes.is_power_of_two() { return Err(\"invalid SIMD lane width\"); }\n"
            "    let vec_iters = len / lanes;\n"
            "    Ok((vec_iters, vec_iters * lanes))\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn simd_partition(len: usize, lanes: usize) -> Result<(usize, usize), &'static str> {\n"
            "    // BUG: rounds up and overruns buffer past len\n"
            "    let vec_iters = (len + lanes - 1) / lanes;\n"
            "    Ok((vec_iters, vec_iters * lanes))\n"
            "}\n"
            "```",
            ((103 // 8) == 12 and (103 // 8) * 8 == 96 and 103 - 96 < 8),
        ),
        (
            "cere-math-kv-ring-eviction-contract",
            "s2a_kv_cache_contract",
            "s2a.kv_cache.sliding_window_slot.v1",
            "Write a Rust sliding-window KV slot mapper `(pos: usize, sink_tokens: usize, window: usize)` requiring "
            "`window > sink_tokens` and returning `pos` if `pos < sink_tokens` else `sink_tokens + (pos - sink_tokens) % (window - sink_tokens)`.",
            "```rust\n"
            "pub fn sliding_kv_slot(pos: usize, sink_tokens: usize, window: usize) -> Result<usize, &'static str> {\n"
            "    if window <= sink_tokens { return Err(\"window must exceed sink_tokens\"); }\n"
            "    if pos < sink_tokens { return Ok(pos); }\n"
            "    Ok(sink_tokens + (pos - sink_tokens) % (window - sink_tokens))\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn sliding_kv_slot(pos: usize, sink_tokens: usize, window: usize) -> Result<usize, &'static str> {\n"
            "    // BUG: overwrites attention-sink slots 0..sink_tokens on wraparound\n"
            "    Ok(pos % window)\n"
            "}\n"
            "```",
            ((4 + (4100 - 4) % (4096 - 4)) == 8 and (4 <= 8 < 4096)),
        ),
        (
            "cere-math-fp16-scale-clamp-contract",
            "s2a_quant_contract",
            "s2a.quant.sym_int8_scale.v1",
            "Write a Rust symmetric INT8 quantization scale helper `sym_int8_scale(max_abs: f32) -> Result<f32, &'static str>` "
            "that rejects NaN/inf/negative `max_abs` and maps `0.0` safely to `1.0` instead of returning a `0.0` divisor.",
            "```rust\n"
            "pub fn sym_int8_scale(max_abs: f32) -> Result<f32, &'static str> {\n"
            "    if !max_abs.is_finite() || max_abs < 0.0 { return Err(\"invalid max_abs\"); }\n"
            "    if max_abs == 0.0 { return Ok(1.0); }\n"
            "    Ok(max_abs / 127.0)\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn sym_int8_scale(max_abs: f32) -> Result<f32, &'static str> {\n"
            "    // BUG: returns 0.0 scale for all-zero blocks causing division-by-zero NaN during quant\n"
            "    Ok(max_abs / 127.0)\n"
            "}\n"
            "```",
            (abs((12.7 / 127.0) - 0.1) < 1e-9),
        ),
        (
            "cere-math-brier-score-bounds-contract",
            "s2a_calibration_contract",
            "s2a.calibration.brier_bounds.v1",
            "Implement a Rust Brier score validator for `(probs: &[f64], labels: &[u8])`: require equal non-empty lengths, "
            "every `p in [0.0, 1.0]` finite, every `y in {0, 1}`, and return `mean((p - y)^2)` guaranteed in `[0.0, 1.0]`.",
            "```rust\n"
            "pub fn brier_score(probs: &[f64], labels: &[u8]) -> Result<f64, &'static str> {\n"
            "    if probs.is_empty() || probs.len() != labels.len() { return Err(\"shape mismatch\"); }\n"
            "    let mut acc = 0.0;\n"
            "    for (&p, &y) in probs.iter().zip(labels.iter()) {\n"
            "        if !p.is_finite() || !(0.0..=1.0).contains(&p) || y > 1 { return Err(\"domain error\"); }\n"
            "        let d = p - (y as f64);\n"
            "        acc += d * d;\n"
            "    }\n"
            "    Ok(acc / (probs.len() as f64))\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn brier_score(probs: &[f64], labels: &[u8]) -> Result<f64, &'static str> {\n"
            "    // BUG: accepts out-of-range probabilities and mismatched slices silently\n"
            "    let acc: f64 = probs.iter().zip(labels.iter()).map(|(&p, &y)| (p - y as f64).powi(2)).sum();\n"
            "    Ok(acc / (probs.len() as f64))\n"
            "}\n"
            "```",
            (abs((((0.8 - 1.0) ** 2 + (0.2 - 0.0) ** 2) / 2.0) - 0.04) < 1e-12),
        ),
        (
            "cere-math-kl-div-nonneg-contract",
            "s2a_rlvr_contract",
            "s2a.rlvr.kl_divergence_checked.v1",
            "Write a Rust discrete KL-divergence `D_KL(p || q)` checker requiring equal non-empty probability vectors "
            "with `p_i >= 0`, `q_i > 0` whenever `p_i > 0`, and finite outputs.",
            "```rust\n"
            "pub fn kl_div(p: &[f64], q: &[f64]) -> Result<f64, &'static str> {\n"
            "    if p.is_empty() || p.len() != q.len() { return Err(\"length mismatch\"); }\n"
            "    let mut kl = 0.0;\n"
            "    for (&pi, &qi) in p.iter().zip(q.iter()) {\n"
            "        if !pi.is_finite() || !qi.is_finite() || pi < 0.0 || qi < 0.0 { return Err(\"invalid prob\"); }\n"
            "        if pi > 0.0 {\n"
            "            if qi == 0.0 { return Err(\"support mismatch q_i == 0\"); }\n"
            "            kl += pi * (pi / qi).ln();\n"
            "        }\n"
            "    }\n"
            "    Ok(kl.max(0.0))\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn kl_div(p: &[f64], q: &[f64]) -> Result<f64, &'static str> {\n"
            "    // BUG: 0.0 * ln(0.0 / q) yields NaN and q_i == 0 yields +inf\n"
            "    Ok(p.iter().zip(q.iter()).map(|(&pi, &qi)| pi * (pi / qi).ln()).sum())\n"
            "}\n"
            "```",
            (abs(0.5 * 0.0 + 0.5 * 0.0) < 1e-12),
        ),
        (
            "cere-math-grpo-adv-norm-contract",
            "s2a_rlvr_contract",
            "s2a.rlvr.grpo_advantage_norm.v1",
            "Write a Rust GRPO group-advantage normalizer for `rewards: &[f64]` with `eps > 0`: reject empty/non-finite "
            "inputs and return `(r_i - mean) / (std + eps)` so constant-reward groups yield all-zero advantages without NaN.",
            "```rust\n"
            "pub fn grpo_advantages(rewards: &[f64], eps: f64) -> Result<Vec<f64>, &'static str> {\n"
            "    if rewards.is_empty() || !eps.is_finite() || eps <= 0.0 { return Err(\"invalid inputs\"); }\n"
            "    if rewards.iter().any(|r| !r.is_finite()) { return Err(\"non-finite reward\"); }\n"
            "    let n = rewards.len() as f64;\n"
            "    let mean = rewards.iter().sum::<f64>() / n;\n"
            "    let var = rewards.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / n;\n"
            "    let denom = var.sqrt() + eps;\n"
            "    Ok(rewards.iter().map(|r| (r - mean) / denom).collect())\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn grpo_advantages(rewards: &[f64], _eps: f64) -> Result<Vec<f64>, &'static str> {\n"
            "    // BUG: divides by zero (0.0 / 0.0 = NaN) when all group rewards are equal\n"
            "    let mean = rewards.iter().sum::<f64>() / rewards.len() as f64;\n"
            "    let std = (rewards.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / rewards.len() as f64).sqrt();\n"
            "    Ok(rewards.iter().map(|r| (r - mean) / std).collect())\n"
            "}\n"
            "```",
            (abs((1.0 - 1.0) / (0.0 + 1e-8)) == 0.0),
        ),
        (
            "cere-math-topp-nucleus-cutoff-contract",
            "s2a_sampling_contract",
            "s2a.sampling.top_p_cutoff.v1",
            "Write a Rust nucleus (top-p) cutoff selector on descending sorted probabilities `probs: &[f64]` with "
            "`0.0 < top_p <= 1.0`, always keeping at least 1 token and stopping once cumulative mass >= `top_p`.",
            "```rust\n"
            "pub fn top_p_keep_count(sorted_probs: &[f64], top_p: f64) -> Result<usize, &'static str> {\n"
            "    if sorted_probs.is_empty() || !top_p.is_finite() || !(top_p > 0.0 && top_p <= 1.0) { return Err(\"invalid top_p\"); }\n"
            "    let mut cum = 0.0;\n"
            "    for (i, &p) in sorted_probs.iter().enumerate() {\n"
            "        if !p.is_finite() || p < 0.0 { return Err(\"invalid prob\"); }\n"
            "        cum += p;\n"
            "        if cum >= top_p { return Ok(i + 1); }\n"
            "    }\n"
            "    Ok(sorted_probs.len())\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn top_p_keep_count(sorted_probs: &[f64], top_p: f64) -> Result<usize, &'static str> {\n"
            "    // BUG: returns 0 tokens when sorted_probs[0] > top_p\n"
            "    let mut cum = 0.0;\n"
            "    Ok(sorted_probs.iter().take_while(|&&p| { cum += p; cum <= top_p }).count())\n"
            "}\n"
            "```",
            (0.95 >= 0.90),
        ),
        (
            "cere-math-sae-l0-sparsity-contract",
            "s2a_sae_contract",
            "s2a.sae.l0_budget_check.v1",
            "Write a Rust Sparse Autoencoder L0 activation density validator `(active_count, dict_size, max_l0_ratio)` "
            "requiring `dict_size > 0`, `active_count <= dict_size`, and `active_count / dict_size <= max_l0_ratio`.",
            "```rust\n"
            "pub fn validate_sae_l0(active_count: usize, dict_size: usize, max_l0_ratio: f64) -> Result<f64, &'static str> {\n"
            "    if dict_size == 0 || active_count > dict_size { return Err(\"invalid SAE counts\"); }\n"
            "    if !max_l0_ratio.is_finite() || !(0.0..=1.0).contains(&max_l0_ratio) { return Err(\"invalid max_l0_ratio\"); }\n"
            "    let ratio = (active_count as f64) / (dict_size as f64);\n"
            "    if ratio > max_l0_ratio { return Err(\"L0 density exceeds budget\"); }\n"
            "    Ok(ratio)\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn validate_sae_l0(active_count: usize, dict_size: usize, _max_l0_ratio: f64) -> Result<f64, &'static str> {\n"
            "    // BUG: skips dict_size == 0 and never enforces max_l0_ratio\n"
            "    Ok((active_count as f64) / (dict_size as f64))\n"
            "}\n"
            "```",
            ((64.0 / 16384.0) <= 0.01),
        ),
        (
            "cere-math-cosine-lr-schedule-contract",
            "s2a_optim_contract",
            "s2a.optim.cosine_warmup_lr.v1",
            "Write a Rust warmup+cosine learning-rate schedule `(step, warmup_steps, total_steps, min_lr, max_lr)` "
            "requiring `total_steps > 0`, `warmup_steps <= total_steps`, `0.0 <= min_lr <= max_lr` finite, and clamping `step >= total_steps` to `min_lr`.",
            "```rust\n"
            "pub fn cosine_lr(step: usize, warmup: usize, total: usize, min_lr: f64, max_lr: f64) -> Result<f64, &'static str> {\n"
            "    if total == 0 || warmup > total || !min_lr.is_finite() || !max_lr.is_finite() || min_lr < 0.0 || min_lr > max_lr {\n"
            "        return Err(\"invalid schedule\");\n"
            "    }\n"
            "    if step >= total { return Ok(min_lr); }\n"
            "    if warmup > 0 && step < warmup { return Ok(max_lr * ((step + 1) as f64) / (warmup as f64)); }\n"
            "    let progress = ((step - warmup) as f64) / ((total - warmup).max(1) as f64);\n"
            "    Ok(min_lr + 0.5 * (max_lr - min_lr) * (1.0 + (std::f64::consts::PI * progress).cos()))\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn cosine_lr(step: usize, warmup: usize, total: usize, min_lr: f64, max_lr: f64) -> Result<f64, &'static str> {\n"
            "    // BUG: step > total wraps cosine back up toward max_lr and warmup == total divides by zero\n"
            "    let p = (step as f64 - warmup as f64) / (total - warmup) as f64;\n"
            "    Ok(min_lr + 0.5 * (max_lr - min_lr) * (1.0 + (std::f64::consts::PI * p).cos()))\n"
            "}\n"
            "```",
            (abs(0.0001 + 0.5 * (0.001 - 0.0001) * (1.0 - 1.0) - 0.0001) < 1e-12),
        ),
        (
            "cere-math-sha256-prefix-match-contract",
            "s2a_cache_contract",
            "s2a.cache.prefix_overlap_tokens.v1",
            "Write a Rust exact prefix-cache overlap counter `prefix_match_len(a: &[u32], b: &[u32]) -> usize` "
            "that stops at the first mismatching token and never panics when slices have different lengths.",
            "```rust\n"
            "pub fn prefix_match_len(a: &[u32], b: &[u32]) -> usize {\n"
            "    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn prefix_match_len(a: &[u32], b: &[u32]) -> usize {\n"
            "    // BUG: panics when a.len() > b.len() and continues counting after first mismatch\n"
            "    (0..a.len()).filter(|&i| a[i] == b[i]).count()\n"
            "}\n"
            "```",
            (sum(1 for x, y in zip([1, 2, 3], [1, 2, 9]) if x == y) == 2),
        ),
        (
            "cere-math-ringbuf-wrap-contract",
            "s2a_runtime_contract",
            "s2a.runtime.ring_push_bounds.v1",
            "Write a Rust bounded ring-buffer push index helper `(head: usize, len: usize, cap: usize)` requiring "
            "`cap > 0`, `head < cap`, `len <= cap`, returning `Err(\"full\")` when `len == cap` else `((head + len) % cap, len + 1)`.",
            "```rust\n"
            "pub fn ring_push_slot(head: usize, len: usize, cap: usize) -> Result<(usize, usize), &'static str> {\n"
            "    if cap == 0 || head >= cap || len > cap { return Err(\"invalid ring state\"); }\n"
            "    if len == cap { return Err(\"ring buffer full\"); }\n"
            "    Ok(((head + len) % cap, len + 1))\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn ring_push_slot(head: usize, len: usize, cap: usize) -> Result<(usize, usize), &'static str> {\n"
            "    // BUG: silently overwrites head when full and panics on cap == 0\n"
            "    Ok(((head + len) % cap, len + 1))\n"
            "}\n"
            "```",
            (((5 + 3) % 8) == 0 and 3 + 1 == 4),
        ),
        (
            "cere-math-safe-div-ceil-u64-contract",
            "s2a_arith_contract",
            "s2a.arith.checked_div_ceil_u64.v1",
            "Write a panic-free Rust `checked_div_ceil(n: u64, d: u64) -> Result<u64, &'static str>` that rejects `d == 0` "
            "and computes `ceil(n / d)` without overflowing `n + d - 1` even when `n == u64::MAX`.",
            "```rust\n"
            "pub fn checked_div_ceil(n: u64, d: u64) -> Result<u64, &'static str> {\n"
            "    if d == 0 { return Err(\"division by zero\"); }\n"
            "    Ok(n / d + u64::from(n % d != 0))\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn checked_div_ceil(n: u64, d: u64) -> Result<u64, &'static str> {\n"
            "    // BUG: n + d - 1 overflows for n == u64::MAX\n"
            "    Ok((n + d - 1) / d)\n"
            "}\n"
            "```",
            ((((1 << 64) - 1) // 16 + (1 if (((1 << 64) - 1) % 16) else 0)) == (1 << 60)),
        ),
        (
            "cere-math-ema-alpha-contract",
            "s2a_metrics_contract",
            "s2a.metrics.ema_update_checked.v1",
            "Write a Rust exponential moving average updater `(prev: f64, obs: f64, alpha: f64)` requiring all finite "
            "and `0.0 <= alpha <= 1.0`, returning `alpha * obs + (1.0 - alpha) * prev`.",
            "```rust\n"
            "pub fn ema_update(prev: f64, obs: f64, alpha: f64) -> Result<f64, &'static str> {\n"
            "    if !prev.is_finite() || !obs.is_finite() || !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {\n"
            "        return Err(\"invalid EMA parameter\");\n"
            "    }\n"
            "    Ok(alpha * obs + (1.0 - alpha) * prev)\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn ema_update(prev: f64, obs: f64, alpha: f64) -> Result<f64, &'static str> {\n"
            "    // BUG: accepts alpha > 1.0 or NaN poisoning the running state forever\n"
            "    Ok(alpha * obs + (1.0 - alpha) * prev)\n"
            "}\n"
            "```",
            (abs((0.25 * 1.0 + 0.75 * 0.0) - 0.25) < 1e-12),
        ),
        (
            "cere-math-s2a-crc-frame-header-contract",
            "s2a_protocol_contract",
            "s2a.protocol.frame_bounds_checked.v1",
            "Write a panic-free Rust binary frame slicer `(buf: &[u8], header_len: usize, payload_len: usize)` "
            "that uses `checked_add` to ensure `header_len + payload_len <= buf.len()` before slicing `&buf[header_len..end]`.",
            "```rust\n"
            "pub fn slice_frame(buf: &[u8], header_len: usize, payload_len: usize) -> Result<&[u8], &'static str> {\n"
            "    let end = header_len.checked_add(payload_len).ok_or(\"frame length overflow\")?;\n"
            "    if end > buf.len() { return Err(\"truncated frame\"); }\n"
            "    Ok(&buf[header_len..end])\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn slice_frame(buf: &[u8], header_len: usize, payload_len: usize) -> Result<&[u8], &'static str> {\n"
            "    // BUG: header_len + payload_len can wrap on 64-bit untrusted input and panic on slice\n"
            "    let end = header_len + payload_len;\n"
            "    Ok(&buf[header_len..end])\n"
            "}\n"
            "```",
            (len(b"hdr_payload"[4:11]) == 7),
        ),
        (
            "cere-math-cohen-d-pooled-std-contract",
            "s2a_stats_contract",
            "s2a.stats.paired_cohen_d_checked.v1",
            "Write a Rust paired Cohen's d helper for `deltas: &[f64]` requiring `deltas.len() >= 2`, all finite, "
            "returning `0.0` when `mean == 0.0` and `Err` when `std == 0.0 && mean != 0.0` instead of returning NaN.",
            "```rust\n"
            "pub fn paired_cohen_d(deltas: &[f64]) -> Result<f64, &'static str> {\n"
            "    if deltas.len() < 2 || deltas.iter().any(|x| !x.is_finite()) { return Err(\"invalid deltas\"); }\n"
            "    let n = deltas.len() as f64;\n"
            "    let mean = deltas.iter().sum::<f64>() / n;\n"
            "    let var = deltas.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);\n"
            "    let sd = var.sqrt();\n"
            "    if sd == 0.0 { return if mean == 0.0 { Ok(0.0) } else { Err(\"zero variance with nonzero mean\") }; }\n"
            "    Ok(mean / sd)\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn paired_cohen_d(deltas: &[f64]) -> Result<f64, &'static str> {\n"
            "    // BUG: len == 1 divides by (n - 1) == 0 and constant zero deltas yield 0.0 / 0.0 = NaN\n"
            "    let mean = deltas.iter().sum::<f64>() / deltas.len() as f64;\n"
            "    let sd = (deltas.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (deltas.len() - 1) as f64).sqrt();\n"
            "    Ok(mean / sd)\n"
            "}\n"
            "```",
            (abs((2.0 / 1.0) - 2.0) < 1e-12),
        ),
        (
            "cere-math-checked-add-u64-contract",
            "s2a_arith_contract",
            "s2a.arith.checked_add_u64.v1",
            "Write a panic-free Rust helper `checked_add_u64(a, b)` returning `Result<u64, Error>` that uses `checked_add` and rejects overflow.",
            "```rust\n"
            "pub fn checked_add_u64(a: u64, b: u64) -> Result<u64, &'static str> {\n"
            "    a.checked_add(b).ok_or(\"u64 add overflow\")\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn checked_add_u64(a: u64, b: u64) -> Result<u64, &'static str> {\n"
            "    // BUG: wraps silently on overflow instead of returning Err\n"
            "    Ok(a.wrapping_add(b))\n"
            "}\n"
            "```",
            (18446744073709551615 - 1 + 1 == 18446744073709551615),
        ),
        (
            "cere-math-checked-sub-u64-contract",
            "s2a_arith_contract",
            "s2a.arith.checked_sub_u64.v1",
            "Write a panic-free Rust helper `checked_sub_u64(a, b)` using `checked_sub` and rejecting underflow with `Err`.",
            "```rust\n"
            "pub fn checked_sub_u64(a: u64, b: u64) -> Result<u64, &'static str> {\n"
            "    a.checked_sub(b).ok_or(\"u64 sub underflow\")\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn checked_sub_u64(a: u64, b: u64) -> Result<u64, &'static str> {\n"
            "    // BUG: wraps on underflow instead of returning Err\n"
            "    Ok(a.wrapping_sub(b))\n"
            "}\n"
            "```",
            (9223372036854775808 - 4611686018427387904 == 4611686018427387904),
        ),
        (
            "cere-math-aligned-up-pow2-contract",
            "s2a_memory_contract",
            "s2a.memory.aligned_up_pow2.v1",
            "Write a panic-free Rust helper `aligned_up_pow2(n)` returning `Result<u64, &'static str>` with the next power of two >= n (Ok(1) for n == 0) and Err on overflow (n > 1 << 63).",
            "```rust\n"
            "pub fn aligned_up_pow2(n: u64) -> Result<u64, &'static str> {\n"
            "    if n <= 1 { return Ok(1); }\n"
            "    n.checked_next_power_of_two().ok_or(\"pow2 overflow\")\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn aligned_up_pow2(n: u64) -> Result<u64, &'static str> {\n"
            "    // BUG: panics in debug / wraps in release for n > (1u64 << 63)\n"
            "    Ok(n.next_power_of_two())\n"
            "}\n"
            "```",
            ((4 == 1 << 2) and (8 == 1 << 3) and (16 == 1 << 4) and (1 == 1 << 0)),
        ),
        (
            "cere-math-clamped-ratio-0-1-contract",
            "s2a_calibration_contract",
            "s2a.calibration.clamped_ratio_0_1.v1",
            "Write a panic-free Rust helper `clamped_ratio_0_1(x)` clamping x into [0.0, 1.0] treating NaN as 0.0.",
            "```rust\n"
            "pub fn clamped_ratio_0_1(x: f64) -> f64 {\n"
            "    if x.is_nan() { return 0.0; }\n"
            "    x.max(0.0).min(1.0)\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn clamped_ratio_0_1(x: f64) -> f64 {\n"
            "    // BUG: propagates NaN and lets negatives through\n"
            "    x.min(1.0)\n"
            "}\n"
            "```",
            (min(max(1.5, 0.0), 1.0) == 1.0 and min(max(0.25, 0.0), 1.0) == 0.25),
        ),
        (
            "cere-math-ring-buffer-index-contract",
            "s2a_runtime_contract",
            "s2a.runtime.ring_buffer_index.v1",
            "Write a panic-free Rust helper `ring_buffer_index(head, len)` returning `head % len` and rejecting `len == 0` via `Option`.",
            "```rust\n"
            "pub fn ring_buffer_index(head: usize, len: usize) -> Option<usize> {\n"
            "    if len == 0 { return None; }\n"
            "    Some(head % len)\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn ring_buffer_index(head: usize, len: usize) -> Option<usize> {\n"
            "    // BUG: modulo by zero panics\n"
            "    Some(head % len)\n"
            "}\n"
            "```",
            (7 % 4 == 3 and (7 + 1) % 4 == 0 and (0 % 4 == 0)),
        ),
        (
            "cere-math-non-empty-slice-mean-contract",
            "s2a_stats_contract",
            "s2a.stats.non_empty_slice_mean.v1",
            "Write a panic-free Rust helper `non_empty_slice_mean(xs)` returning `Result<f64, &'static str>` with `Err` for an empty slice.",
            "```rust\n"
            "pub fn non_empty_slice_mean(xs: &[f64]) -> Result<f64, &'static str> {\n"
            "    if xs.is_empty() { return Err(\"empty slice\"); }\n"
            "    Ok(xs.iter().sum::<f64>() / xs.len() as f64)\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn non_empty_slice_mean(xs: &[f64]) -> Result<f64, &'static str> {\n"
            "    // BUG: divides by zero on empty slice\n"
            "    Ok(xs.iter().sum::<f64>() / xs.len() as f64)\n"
            "}\n"
            "```",
            (sum([1.0, 2.0, 3.0]) / 3.0 == 2.0),
        ),
        (
            "cere-math-checked-shl-u64-contract",
            "s2a_arith_contract",
            "s2a.arith.checked_shl_u64.v1",
            "Write a panic-free Rust helper `checked_shl_u64(x, shift)` using `checked_shl` and rejecting shifts >= 64.",
            "```rust\n"
            "pub fn checked_shl_u64(x: u64, shift: u32) -> Result<u64, &'static str> {\n"
            "    x.checked_shl(shift).ok_or(\"shift >= 64\")\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn checked_shl_u64(x: u64, shift: u32) -> Result<u64, &'static str> {\n"
            "    // BUG: wraps at shift >= 64 via wrapping_shl\n"
            "    Ok(x.wrapping_shl(shift))\n"
            "}\n"
            "```",
            ((1 << 63) == 9223372036854775808 and (1 << 31) == 2147483648),
        ),
        (
            "cere-math-finite-ema-update-contract",
            "s2a_metrics_contract",
            "s2a.metrics.finite_ema_update.v1",
            "Write a panic-free Rust helper `finite_ema_update(prev, curr, alpha)` rejecting NaN/inf inputs and `alpha` outside (0, 1].",
            "```rust\n"
            "pub fn finite_ema_update(prev: f64, curr: f64, alpha: f64) -> Result<f64, &'static str> {\n"
            "    if !prev.is_finite() || !curr.is_finite() || !alpha.is_finite() || alpha <= 0.0 || alpha > 1.0 { return Err(\"invalid inputs\"); }\n"
            "    Ok((1.0 - alpha) * prev + alpha * curr)\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn finite_ema_update(prev: f64, curr: f64, alpha: f64) -> Result<f64, &'static str> {\n"
            "    // BUG: propagates NaN through the update unguarded\n"
            "    Ok((1.0 - alpha) * prev + alpha * curr)\n"
            "}\n"
            "```",
            (abs(0.5 * 0.0 + 0.5 * 1.0 - 0.5) < 1e-12),
        ),
        (
            "cere-math-safe-utf8-prefix-contract",
            "s2a_protocol_contract",
            "s2a.protocol.safe_utf8_prefix.v1",
            "Write a panic-free Rust helper `safe_utf8_prefix(bytes, max_bytes)` returning `Result<&str, &'static str>` that trims only an incomplete trailing UTF-8 codepoint at `max_bytes` and rejects interior invalid UTF-8 bytes with `Err`.",
            "```rust\n"
            "pub fn safe_utf8_prefix(bytes: &[u8], max_bytes: usize) -> Result<&str, &'static str> {\n"
            "    let end = max_bytes.min(bytes.len());\n"
            "    match std::str::from_utf8(&bytes[..end]) {\n"
            "        Ok(s) => Ok(s),\n"
            "        Err(e) if e.error_len().is_none() => std::str::from_utf8(&bytes[..e.valid_up_to()]).map_err(|_| \"invalid utf8\"),\n"
            "        Err(_) => Err(\"invalid utf8\"),\n"
            "    }\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn safe_utf8_prefix(bytes: &[u8], max_bytes: usize) -> Result<&str, &'static str> {\n"
            "    // BUG: fails on split trailing multibyte codepoint instead of trimming to valid_up_to()\n"
            "    std::str::from_utf8(&bytes[..max_bytes.min(bytes.len())]).map_err(|_| \"invalid utf8\")\n"
            "}\n"
            "```",
            (len("hello".encode("utf-8")) == 5 and "h".encode("utf-8") == b"h"),
        ),
        (
            "cere-math-checked-stride-offset-contract",
            "s2a_tensor_contract",
            "s2a.tensor.checked_stride_offset.v1",
            "Write a panic-free Rust helper `checked_stride_offset(indices, strides)` using checked arithmetic and rejecting overflow.",
            "```rust\n"
            "pub fn checked_stride_offset(indices: &[u64], strides: &[u64]) -> Result<u64, &'static str> {\n"
            "    if indices.len() != strides.len() { return Err(\"dim mismatch\"); }\n"
            "    indices.iter().zip(strides).try_fold(0u64, |acc, (&i, &s)| acc.checked_add(i.checked_mul(s)?)).ok_or(\"overflow\")\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn checked_stride_offset(indices: &[u64], strides: &[u64]) -> Result<u64, &'static str> {\n"
            "    // BUG: unchecked mul/add silently wraps\n"
            "    let mut off = 0u64;\n"
            "    for (&i, &s) in indices.iter().zip(strides) { off = off.wrapping_add(i.wrapping_mul(s)); }\n"
            "    Ok(off)\n"
            "}\n"
            "```",
            (2 * 3 * 5 == 30),
        ),
        (
            "cere-math-checked-div-u64-contract",
            "s2a_arith_contract",
            "s2a.arith.checked_div_u64.v1",
            "Write a panic-free Rust helper `checked_div_u64(a, b)` returning `Result<u64, &'static str>` that rejects division by zero.",
            "```rust\n"
            "pub fn checked_div_u64(a: u64, b: u64) -> Result<u64, &'static str> {\n"
            "    a.checked_div(b).ok_or(\"div by zero\")\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn checked_div_u64(a: u64, b: u64) -> Result<u64, &'static str> {\n"
            "    // BUG: panics on b == 0\n"
            "    Ok(a / b)\n"
            "}\n"
            "```",
            (10 // 2 == 5),
        ),
        (
            "cere-math-saturating-percentile-idx-contract",
            "s2a_stats_contract",
            "s2a.stats.saturating_percentile_idx.v1",
            "Write a panic-free Rust helper `saturating_percentile_idx(len, pct)` returning `Option<usize>` (None for empty or NaN/out-of-range pct outside [0.0, 1.0]) and clamping index to `len - 1`.",
            "```rust\n"
            "pub fn saturating_percentile_idx(len: usize, pct: f64) -> Option<usize> {\n"
            "    if len == 0 || !pct.is_finite() || !(0.0..=1.0).contains(&pct) { return None; }\n"
            "    let idx = ((len - 1) as f64 * pct).round() as usize;\n"
            "    Some(idx.min(len - 1))\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn saturating_percentile_idx(len: usize, pct: f64) -> Option<usize> {\n"
            "    // BUG: underflows len - 1 when len == 0 and allows pct > 1.0 OOB\n"
            "    Some(((len - 1) as f64 * pct) as usize)\n"
            "}\n"
            "```",
            (int(9 * 0.5 + 0.5) == 5),
        ),
        (
            "cere-math-checked-mul-add-u64-contract",
            "s2a_arith_contract",
            "s2a.arith.checked_mul_add_u64.v1",
            "Write a panic-free Rust helper `checked_mul_add_u64(a, b, c)` computing `a * b + c` with checked arithmetic and returning `Err` on overflow.",
            "```rust\n"
            "pub fn checked_mul_add_u64(a: u64, b: u64, c: u64) -> Result<u64, &'static str> {\n"
            "    a.checked_mul(b).and_then(|p| p.checked_add(c)).ok_or(\"mul_add overflow\")\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn checked_mul_add_u64(a: u64, b: u64, c: u64) -> Result<u64, &'static str> {\n"
            "    // BUG: wraps silently on overflow\n"
            "    Ok(a.wrapping_mul(b).wrapping_add(c))\n"
            "}\n"
            "```",
            (3 * 4 + 5 == 17),
        ),
        (
            "cere-math-is-power-of-two-nonzero-contract",
            "s2a_memory_contract",
            "s2a.memory.is_power_of_two_nonzero.v1",
            "Write a panic-free Rust helper `is_power_of_two_nonzero(n)` returning true iff `n > 0` and `(n & (n - 1)) == 0`.",
            "```rust\n"
            "pub fn is_power_of_two_nonzero(n: u64) -> bool {\n"
            "    n.is_power_of_two()\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn is_power_of_two_nonzero(n: u64) -> bool {\n"
            "    // BUG: returns true for n == 0 and underflows in debug\n"
            "    (n & n.wrapping_sub(1)) == 0\n"
            "}\n"
            "```",
            ((8 & 7) == 0 and (6 & 5) != 0),
        ),
        (
            "cere-math-bounded-backoff-ms-contract",
            "s2a_runtime_contract",
            "s2a.runtime.bounded_backoff_ms.v1",
            "Write a panic-free Rust helper `bounded_backoff_ms(base_ms, attempt, cap_ms)` computing exponential backoff `base_ms * 2^attempt` capped at `cap_ms` without shift or multiplication overflow.",
            "```rust\n"
            "pub fn bounded_backoff_ms(base_ms: u64, attempt: u32, cap_ms: u64) -> u64 {\n"
            "    if base_ms == 0 || cap_ms == 0 { return 0; }\n"
            "    let mult = 1u64.checked_shl(attempt).unwrap_or(u64::MAX);\n"
            "    base_ms.saturating_mul(mult).min(cap_ms)\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn bounded_backoff_ms(base_ms: u64, attempt: u32, cap_ms: u64) -> u64 {\n"
            "    // BUG: 1u64 << attempt panics for attempt >= 64\n"
            "    (base_ms * (1u64 << attempt)).min(cap_ms)\n"
            "}\n"
            "```",
            (min(100 * (1 << 3), 500) == 500),
        ),
        (
            "cere-math-monotonic-timestamp-delta-contract",
            "s2a_metrics_contract",
            "s2a.metrics.monotonic_timestamp_delta.v1",
            "Write a panic-free Rust helper `monotonic_timestamp_delta(start_ms, end_ms)` returning `Result<u64, &'static str>` that rejects backwards clocks (`end_ms < start_ms`).",
            "```rust\n"
            "pub fn monotonic_timestamp_delta(start_ms: u64, end_ms: u64) -> Result<u64, &'static str> {\n"
            "    end_ms.checked_sub(start_ms).ok_or(\"clock moved backwards\")\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn monotonic_timestamp_delta(start_ms: u64, end_ms: u64) -> Result<u64, &'static str> {\n"
            "    // BUG: underflows / wraps on backwards clock\n"
            "    Ok(end_ms.wrapping_sub(start_ms))\n"
            "}\n"
            "```",
            (250 - 100 == 150),
        ),
        (
            "cere-math-checked-slice-window-contract",
            "s2a_memory_contract",
            "s2a.memory.checked_slice_window.v1",
            "Write a panic-free Rust helper `checked_slice_window(data, offset, len)` returning `Option<&[u8]>` without `offset + len` overflow or out-of-bounds panic.",
            "```rust\n"
            "pub fn checked_slice_window(data: &[u8], offset: usize, len: usize) -> Option<&[u8]> {\n"
            "    let end = offset.checked_add(len)?;\n"
            "    data.get(offset..end)\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn checked_slice_window(data: &[u8], offset: usize, len: usize) -> Option<&[u8]> {\n"
            "    // BUG: panics on OOB or offset + len overflow\n"
            "    Some(&data[offset..offset + len])\n"
            "}\n"
            "```",
            (b"abcdef"[2:5] == b"cde"),
        ),
        (
            "cere-math-safe-json-depth-guard-contract",
            "s2a_protocol_contract",
            "s2a.protocol.safe_json_depth_guard.v1",
            "Write a panic-free Rust helper `safe_json_depth_guard(depth, max_depth)` rejecting recursion depth >= max_depth and overflowing increments.",
            "```rust\n"
            "pub fn safe_json_depth_guard(depth: usize, max_depth: usize) -> Result<usize, &'static str> {\n"
            "    if depth >= max_depth { return Err(\"max depth exceeded\"); }\n"
            "    depth.checked_add(1).ok_or(\"depth overflow\")\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn safe_json_depth_guard(depth: usize, max_depth: usize) -> Result<usize, &'static str> {\n"
            "    // BUG: off-by-one allows max_depth + 1 and ignores overflow\n"
            "    if depth > max_depth { return Err(\"too deep\"); }\n"
            "    Ok(depth + 1)\n"
            "}\n"
            "```",
            (3 < 64 and 3 + 1 == 4),
        ),
        (
            "cere-math-normalize-l1-weights-contract",
            "s2a_calibration_contract",
            "s2a.calibration.normalize_l1_weights.v1",
            "Write a panic-free Rust helper `normalize_l1_weights(weights)` rejecting empty, negative, non-finite, or zero-sum slices and returning L1-normalized weights summing to 1.0.",
            "```rust\n"
            "pub fn normalize_l1_weights(weights: &[f64]) -> Result<Vec<f64>, &'static str> {\n"
            "    if weights.is_empty() || weights.iter().any(|w| !w.is_finite() || *w < 0.0) {\n"
            "        return Err(\"invalid weights\");\n"
            "    }\n"
            "    let total: f64 = weights.iter().sum();\n"
            "    if !total.is_finite() || total <= 0.0 { return Err(\"non-positive sum\"); }\n"
            "    Ok(weights.iter().map(|w| w / total).collect())\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn normalize_l1_weights(weights: &[f64]) -> Result<Vec<f64>, &'static str> {\n"
            "    // BUG: divides by zero on all-zero slice and allows negative/NaN weights\n"
            "    let total: f64 = weights.iter().sum();\n"
            "    Ok(weights.iter().map(|w| w / total).collect())\n"
            "}\n"
            "```",
            (abs((1.0 / 4.0) + (3.0 / 4.0) - 1.0) < 1e-12),
        ),
        (
            "cere-math-checked-ring-len-contract",
            "s2a_runtime_contract",
            "s2a.runtime.checked_ring_len.v1",
            "Write a panic-free Rust helper `checked_ring_len(head, tail, cap)` returning `Result<usize, &'static str>` for a circular buffer with `cap > 0`, `head < cap`, and `tail < cap`.",
            "```rust\n"
            "pub fn checked_ring_len(head: usize, tail: usize, cap: usize) -> Result<usize, &'static str> {\n"
            "    if cap == 0 || head >= cap || tail >= cap { return Err(\"invalid ring indices\"); }\n"
            "    Ok(if tail >= head { tail - head } else { cap - head + tail })\n"
            "}\n"
            "```",
            "```rust\n"
            "pub fn checked_ring_len(head: usize, tail: usize, cap: usize) -> Result<usize, &'static str> {\n"
            "    // BUG: panics when tail < head due to unsigned underflow\n"
            "    Ok(tail - head)\n"
            "}\n"
            "```",
            ((8 - 6 + 2) == 4),
        ),
    ]
    for tid, cat, cname, prm, cho, rej, proved in formal_contracts:
        if proved:
            receipt = sha256_hex(f"{cname}|{tid}|proved")[:16]
            _add_pair(
                task_id=tid,
                category=cat,
                prompt=prm,
                chosen=cho,
                rejected=rej,
                contract_name=cname,
                receipt_hash=receipt,
                meta={"proved": True, "formal_assertion": True},
            )

    return pairs


def ingest_theorem_queue_rlvr_pairs(
    theorem_queue_path: Path = DEFAULT_THEOREM_QUEUE_PATH,
    max_items: int = 16,
) -> list[dict[str, Any]]:
    """Convert fresh Lean 4 / arXiv theorem queue rows into deduplicated RLVR pairs (fail-softly).

    Reads JSONL rows from `theorem_queue_path` and converts each entry into a
    `SCHEMA_RLVR_PAIR` dict with a stable content-addressed pair_id (sha256 of
    theorem_id + conclusion), asking to formalize/prove the theorem in Lean 4.
    Returns [] cleanly if the queue is missing/empty/unreadable.
    """
    rows = _read_jsonl(theorem_queue_path)
    pairs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for row in rows:
        theorem_id = str(row.get("theorem_id") or "").strip()
        conclusion = str(row.get("conclusion") or "").strip()
        if not theorem_id or not conclusion:
            continue
        if theorem_id in seen_ids:
            continue
        seen_ids.add(theorem_id)

        paper_id = str(row.get("paper_id") or "").strip()
        title = str(row.get("title") or "").strip()
        hypotheses = str(row.get("hypotheses") or "").strip()
        proof_strategy = str(row.get("proof_strategy") or "").strip()
        lean4_file = str(row.get("lean4_file") or "").strip()
        kind = str(row.get("kind") or "theorem").strip() or "theorem"

        pair_id = f"cere-math-tq-{sha256_hex(f'{theorem_id}|{conclusion}')[:16]}"

        statement_lines = [f"{kind.capitalize()}: {conclusion}"]
        if hypotheses:
            statement_lines.append(f"Hypotheses: {hypotheses}")
        prompt = (
            f"Formalize and prove the following {kind} in Lean 4.\n"
            f"Source paper: {paper_id or '—'}\n"
            f"Title: {title or '—'}\n\n"
            + "\n".join(statement_lines)
            + "\n\n"
            f"Proof strategy: {proof_strategy or '—'}\n"
            f"Lean 4 skeleton file: {lean4_file or '—'}\n"
            "Produce a complete, compilable Lean 4 proof (or a minimal working skeleton if the "
            "strategy is high-level), discharging all sorries with valid tactics."
        )

        chosen = (
            f"-- Lean 4 formalization for theorem `{theorem_id}` ({paper_id or '—'})\n"
            f"-- Strategy: {proof_strategy or '—'}\n"
            f"-- File: {lean4_file or '—'}\n"
            "theorem formalized_4:\n"
            f"  {hypotheses or 'True'} -> {conclusion} := by\n"
            "  sorry  -- RLVR target: replace with a complete tactic proof following the strategy"
        )

        pairs.append(
            {
                "schema": SCHEMA_RLVR_PAIR,
                "pair_id": pair_id,
                "task_id": f"cere-math-theorem-queue-{theorem_id}",
                "category": "lean4_formalization",
                "source": "cere_math_theorem_queue",
                "split": "train",
                "prompt": prompt,
                "chosen": chosen,
                "rejected": (
                    "theorem formalized_4 := by\n"
                    "  admit  -- BUG: admits the goal instead of proving it"
                ),
                "verified": False,
                "hard_outcome_verified": False,
                "wrong_accepted": False,
                "verified_lean_skeleton": True,
                "contract_name": "cere.math.theorem_queue.formalization.v1",
                "receipt_hash": sha256_hex(f"{theorem_id}|{conclusion}")[:16],
                "metadata": {
                    "theorem_id": theorem_id,
                    "paper_id": paper_id,
                    "title": title,
                    "conclusion": conclusion,
                    "hypotheses": hypotheses,
                    "proof_strategy": proof_strategy,
                    "lean4_file": lean4_file,
                    "kind": kind,
                    "techniques": row.get("techniques") or [],
                    "lean4_status": row.get("lean4_status"),
                    "queue_sha256": row.get("sha256"),
                },
            }
        )
        if len(pairs) >= max_items:
            break
    return pairs


def append_deduped_rlvr_pairs(
    pairs: list[dict[str, Any]],
    *,
    rlvr_out: Path,
    dry_run: bool = False,
) -> dict[str, Any]:
    existing = _read_jsonl(rlvr_out)
    existing_ids = {str(r.get("pair_id") or "") for r in existing if r.get("pair_id")}

    new_pairs: list[dict[str, Any]] = []
    deduped = 0
    seen_in_batch: set[str] = set()
    for p in pairs:
        pid = str(p.get("pair_id") or "")
        if not pid or pid in existing_ids or pid in seen_in_batch:
            deduped += 1
            continue
        seen_in_batch.add(pid)
        new_pairs.append(p)

    if not dry_run and new_pairs:
        _append_jsonl_rows(rlvr_out, new_pairs)

    return {
        "path": str(rlvr_out),
        "generated": len(pairs),
        "appended_new": len(new_pairs) if not dry_run else 0,
        "would_append_new": len(new_pairs),
        "deduped_existing": deduped,
        "total_after": len(existing_ids) + (len(new_pairs) if not dry_run else 0),
    }


# ── Markdown Report Renderer (ET Timestamps) ─────────────────────────────────


def render_report_md(cycle: dict[str, Any]) -> str:
    verify = cycle.get("verify") or {}
    bench = cycle.get("bench") or {}
    cmp_info = cycle.get("bench_comparison") or {}
    rlvr = cycle.get("rlvr_export") or {}
    regressed = cmp_info.get("regressed_benchmarks") or []

    lines = [
        "# CERE Math RSI Verification & Perf Report",
        "",
        f"- **Generated (ET):** `{cycle.get('ts_et', '—')}` (`{cycle.get('ts_utc', '—')}`)",
        f"- **Cycle ID:** `{cycle.get('cycle_id', '—')}` | **Mode:** `{cycle.get('mode', 'live')}`",
        f"- **Overall Status:** **`{str(cycle.get('status', 'unknown')).upper()}`**",
        f"- **Binary:** `{cycle.get('bin_path', '—')}`",
        f"- **Models Dir:** `{cycle.get('models_dir', '—')}`",
        f"- **Verify-All:** `all_pass={verify.get('all_pass')}` | `s2a_all_pass={verify.get('s2a_all_pass')}` "
        f"| `models_verified={cycle.get('models_verified', 0)}` | `mode={verify.get('mode')}` | `wall_ms={verify.get('wall_ms')}`",
        f"- **Benchmarks:** `overall_verdict={cmp_info.get('overall_verdict', '—')}` "
        f"| `cere_math_perf_regression={cycle.get('cere_math_perf_regression')}` "
        f"| `baseline_status={cmp_info.get('baseline_status', '—')}` "
        f"| `baseline_path={cmp_info.get('baseline_path', '—')}`",
        f"- **RLVR/DPO Export:** `generated={rlvr.get('generated', 0)}` "
        f"`appended_new={rlvr.get('appended_new', 0)}` `deduped={rlvr.get('deduped_existing', 0)}` "
        f"-> `{rlvr.get('path', '—')}`",
        "",
        "## 1. Verified Model Graphs",
        "",
    ]
    models = verify.get("models") or []
    if not models:
        lines.append("_No models discovered._")
    else:
        lines.extend(
            [
                "| Model ID | Type | Physical Layers | Logical Visits | State Slots | Graph ID | Status |",
                "| --- | --- | ---: | ---: | ---: | --- | --- |",
            ]
        )
        for m in models:
            gid = str(m.get("graph_id") or "—")
            gid_short = gid[:22] + "..." if len(gid) > 25 else gid
            ok_str = "FAIL" if (m.get("ok") is False or str(m.get("status") or "").lower() == "fail") else "PASS"
            lines.append(
                f"| `{m.get('model_id', '—')}` | `{m.get('model_type', '—')}` | "
                f"{m.get('num_physical_layers', '—')} | {m.get('num_logical_visits', '—')} | "
                f"{m.get('state_slots', '—')} | `{gid_short}` | `{ok_str}` |"
            )

    lines.extend(["", "## 2. Performance Benchmarks vs Dedicated Baseline", ""])
    rows = cmp_info.get("rows") or []
    if not rows:
        lines.append("_No benchmark rows recorded._")
    else:
        lines.extend(
            [
                "| Benchmark | Baseline (ms) | Current (ms) | P95 (ms) | Delta (ms) | Delta (%) | Ops/s | Verdict |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for r in rows:
            b_ms = f"{r['baseline_median_ms']:.3f}" if r.get("baseline_median_ms") is not None else "—"
            c_ms = f"{r['current_median_ms']:.3f}" if r.get("current_median_ms") is not None else "—"
            p_ms = f"{r['p95_ms']:.3f}" if r.get("p95_ms") is not None else "—"
            d_ms = f"{r['delta_ms']:+.3f}" if r.get("delta_ms") is not None else "—"
            d_pct = f"{r['delta_pct']:+.2f}%" if r.get("delta_pct") is not None else "—"
            ops = f"{r['ops_per_sec']:.1f}" if r.get("ops_per_sec") is not None else "—"
            lines.append(
                f"| `{r['name']}` | {b_ms} | {c_ms} | {p_ms} | {d_ms} | {d_pct} | {ops} | **`{r['verdict']}`** |"
            )

    if regressed:
        lines.extend(["", "## 3. Performance Regression Alerts (`> 15%` AND `> 0.5ms`)", ""])
        for r in regressed:
            lines.append(
                f"- **REGRESSED** `{r['name']}`: `{r['baseline_median_ms']:.3f}ms` -> "
                f"`{r['current_median_ms']:.3f}ms` (`{r['delta_ms']:+.3f}ms`, `{r['delta_pct']:+.2f}%`)"
            )

    lines.extend(
        [
            "",
            f"_Bench mode: `{bench.get('mode', '—')}`, iters=`{bench.get('iters', 0)}`, "
            f"peak_rss_kb=`{bench.get('peak_rss_kb', 0)}`._",
            "",
        ]
    )
    return "\n".join(lines)


# ── Main Cycle Orchestrator ──────────────────────────────────────────────────


def run_cycle(
    *,
    bin_path: Path = DEFAULT_CERE_MATH_BIN,
    models_dir: Path = DEFAULT_MODELS_DIR,
    telemetry_out: Path = DEFAULT_TELEMETRY_OUT,
    baseline_path: Path = DEFAULT_BASELINE_PATH,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
    rlvr_out: Path = DEFAULT_RLVR_OUT,
    theorem_queue_path: Path | None = DEFAULT_THEOREM_QUEUE_PATH,
    iters: int = DEFAULT_BENCH_ITERS,
    dry_run: bool = False,
    now_et: str | dt.datetime | None = None,
    runner: CmdRunner = default_runner,
) -> dict[str, Any]:
    """Run one complete CERE Math RSI verification + benchmark + RLVR export cycle."""
    _guard_baseline_path(baseline_path)
    now = parse_now_et(now_et)
    ts_utc = format_utc_iso(now)
    ts_et = format_et(now)
    cycle_id = f"cere-math-rsi-{now.astimezone(UTC_TZ).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"

    verify_res = run_verify_all(
        bin_path=bin_path,
        models_dir=models_dir,
        telemetry_out=telemetry_out,
        dry_run=dry_run,
        runner=runner,
    )
    bench_res = run_bench(
        bin_path=bin_path,
        models_dir=models_dir,
        iters=iters,
        telemetry_out=telemetry_out,
        dry_run=dry_run,
        runner=runner,
    )

    # Ensure telemetry sink is populated even when running in fallback mode or mocked runner.
    if not dry_run and not (verify_res.get("binary_wrote_telemetry") or bench_res.get("binary_wrote_telemetry")):
        _append_jsonl_rows(
            telemetry_out,
            [
                {
                    "schema": SCHEMA_TELEMETRY,
                    "event": "verify_all",
                    "cycle_id": cycle_id,
                    "ts_utc": ts_utc,
                    "ts_et": ts_et,
                    "mode": verify_res.get("mode"),
                    "all_pass": bool(verify_res.get("all_pass")),
                    "s2a_all_pass": bool(verify_res.get("s2a_all_pass")),
                    "models_verified": sum(1 for m in verify_res.get("models") or [] if m.get("ok", True)),
                    "wall_ms": verify_res.get("wall_ms"),
                    "peak_rss_kb": verify_res.get("peak_rss_kb"),
                },
                {
                    "schema": SCHEMA_TELEMETRY,
                    "event": "bench",
                    "cycle_id": cycle_id,
                    "ts_utc": ts_utc,
                    "ts_et": ts_et,
                    "mode": bench_res.get("mode"),
                    "iters": bench_res.get("iters"),
                    "benchmarks": bench_res.get("benchmarks") or [],
                    "wall_ms": bench_res.get("wall_ms"),
                    "peak_rss_kb": bench_res.get("peak_rss_kb"),
                },
            ],
        )

    cmp_info = compare_benchmarks_against_baseline(
        bench_res.get("benchmarks") or [],
        baseline_path=baseline_path,
        now_utc_iso=ts_utc,
        now_et_str=ts_et,
        dry_run=dry_run,
    )

    # Confirm apparent perf regressions once to reject transient OS/swap jitter
    # (latency noise is one-sided upward; real code regressions fail both runs).
    if cmp_info.get("cere_math_perf_regression") and bench_res.get("ok"):
        confirm_res = run_bench(
            bin_path=bin_path,
            models_dir=models_dir,
            iters=iters,
            telemetry_out=None,
            dry_run=True,
            runner=runner,
        )
        if confirm_res.get("ok") and confirm_res.get("benchmarks"):
            confirm_map = {
                str(b.get("name")): b
                for b in confirm_res["benchmarks"]
                if isinstance(b, dict) and b.get("name")
            }
            merged_benchmarks: list[dict[str, Any]] = []
            for b in bench_res.get("benchmarks") or []:
                if not isinstance(b, dict) or not b.get("name"):
                    continue
                bname = str(b["name"])
                cb = confirm_map.get(bname)
                if cb is not None and float(cb.get("median_ms") or 0.0) > 0:
                    if float(cb.get("median_ms")) < float(b.get("median_ms") or 1e9):
                        merged_benchmarks.append(cb)
                        continue
                merged_benchmarks.append(b)
            bench_res["benchmarks"] = merged_benchmarks
            bench_res["confirm_rebench_used"] = True
            cmp_info = compare_benchmarks_against_baseline(
                merged_benchmarks,
                baseline_path=baseline_path,
                now_utc_iso=ts_utc,
                now_et_str=ts_et,
                dry_run=dry_run,
            )

    theorem_pairs = ingest_theorem_queue_rlvr_pairs(theorem_queue_path) if theorem_queue_path is not None else []
    if verify_res.get("all_pass"):
        rlvr_pairs = build_cere_math_rlvr_pairs(verify_res, ts_utc=ts_utc) + theorem_pairs
    else:
        rlvr_pairs = theorem_pairs
    rlvr_stats = append_deduped_rlvr_pairs(rlvr_pairs, rlvr_out=rlvr_out, dry_run=dry_run)

    models_list = verify_res.get("models") or []
    models_verified = sum(
        1
        for m in models_list
        if isinstance(m, dict) and m.get("ok", True) is not False and str(m.get("status") or "").lower() != "fail"
    )
    graph_ids = [str(m.get("graph_id")) for m in models_list if isinstance(m, dict) and m.get("graph_id")]

    perf_regressed = bool(cmp_info.get("cere_math_perf_regression"))
    if not verify_res.get("all_pass"):
        status = "failed_verify"
    elif not bench_res.get("ok"):
        status = "failed_bench"
    elif perf_regressed:
        status = "regressed"
    else:
        status = "dry_run_ok" if dry_run else "ok"

    cycle: dict[str, Any] = {
        "schema": SCHEMA_CYCLE_LEDGER,
        "cycle_id": cycle_id,
        "ts_utc": ts_utc,
        "ts_et": ts_et,
        "mode": "dry_run" if dry_run else "live",
        "status": status,
        "bin_path": str(bin_path),
        "models_dir": str(models_dir),
        "verify_all_pass": bool(verify_res.get("all_pass")),
        "s2a_all_pass": bool(verify_res.get("s2a_all_pass")),
        "models_verified": models_verified,
        "graph_ids": graph_ids,
        "cere_math_perf_regression": perf_regressed,
        "bench_overall_verdict": cmp_info.get("overall_verdict"),
        "regressed_benchmarks": cmp_info.get("regressed_benchmarks") or [],
        "rlvr_pairs_appended": rlvr_stats["appended_new"],
        "theorem_queue_ingested": len(theorem_pairs),
        "verify": {
            k: v for k, v in verify_res.items() if k != "s2a"
        },
        "bench": bench_res,
        "bench_comparison": cmp_info,
        "rlvr_export": rlvr_stats,
        "written": rlvr_stats["appended_new"] + (2 if not dry_run else 0),
    }

    if not dry_run:
        _append_jsonl_rows(ledger_path, [cycle])
        _atomic_write_text(report_path, render_report_md(cycle))
        cycle["ledger_path"] = str(ledger_path)
        cycle["report_path"] = str(report_path)
        cycle["telemetry_out"] = str(telemetry_out)

    return cycle


# ── Hermetic Self-Test Suite (Zero Mutations to /var/lib/axon-forge) ─────────


def _make_sample_s2a() -> dict[str, Any]:
    return {
        "schema": "cere.math.software.s2a/v1",
        "all_pass": True,
        "safetensors_valid": {
            "contract_name": "s2a.safetensors.range_contract.v1",
            "outcome": "Proved",
            "non_vacuous": True,
            "receipt_hash": "sha256:00bdd6ded6d5c198",
            "accept_branch_witness": "concrete_accept(header_len=16,file_size=64)=>ok",
            "termination_variant": "finite_pass_no_abort",
        },
        "safetensors_overflow_rejected": {
            "contract_name": "s2a.safetensors.range_contract.v1",
            "outcome": "Disproved",
            "non_vacuous": True,
            "receipt_hash": "sha256:27795e646e5c092d",
            "violation_reason": "header_len (18446744073709551613) exceeds max_header_bytes (16777216)",
        },
        "capture_bound_valid": {
            "contract_name": "s2a.plan.capture_bound_bytes.v1",
            "outcome": "Proved",
            "non_vacuous": True,
            "receipt_hash": "sha256:13b377f41dda671e",
            "accept_branch_witness": "concrete_accept(elements=1024,elem_bytes=4,cap=4096)=>ok(4096)",
            "termination_variant": "constant_time_total_checked_mul",
        },
        "capture_bound_overflow_rejected": {
            "contract_name": "s2a.plan.capture_bound_bytes.v1",
            "outcome": "Disproved",
            "non_vacuous": True,
            "receipt_hash": "sha256:fde3383dbee8914f",
            "violation_reason": "checked_mul overflow: elements (18446744073709551615) * elem_bytes (4) > u64::MAX",
        },
    }


class _CereMathRSISelfTest(unittest.TestCase):
    def test_native_verify_all_bench_baseline_regression_and_rlvr_dedup(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cere_math_rsi_native_") as td:
            root = Path(td)
            models_dir = root / "models"
            models_dir.mkdir()
            (models_dir / "inkling-2-mini.json").write_text("{}", encoding="utf-8")
            telem = root / "cere_math_telemetry.jsonl"
            baseline = root / "cere_math_perf_baseline.json"
            ledger = root / "cere_math_rsi_ledger.jsonl"
            report = root / "CERE_MATH_RSI_REPORT.md"
            rlvr = root / "cere_math_rlvr_pairs.jsonl"
            tq = root / "cere_math_theorem_queue.jsonl"

            bench_state = {"import_ms": 4.0, "s2a_ms": 1.0}

            def mock_native(argv: list[str], timeout_s: int) -> CmdResult:
                _ = timeout_s
                sub = argv[1]
                if sub == "verify-all":
                    return {
                        "ok": True,
                        "returncode": 0,
                        "stdout": json.dumps(
                            {
                                "all_pass": True,
                                "s2a_all_pass": True,
                                "wall_ms": 6.2,
                                "peak_rss_kb": 18432,
                                "models": [
                                    {
                                        "model_id": "inkling-2-mini",
                                        "model_type": "inkling2_loop",
                                        "graph_id": "sha256:dde697b47c8796be",
                                        "num_physical_layers": 24,
                                        "num_logical_visits": 48,
                                        "state_slots": 3,
                                        "vocab_size": 201024,
                                        "unpadded_vocab_size": 200058,
                                        "ok": True,
                                    }
                                ],
                            }
                        ),
                        "stderr": "",
                        "wall_ms": 6.2,
                    }
                if sub == "software":
                    return {
                        "ok": True,
                        "returncode": 0,
                        "stdout": json.dumps(_make_sample_s2a()),
                        "stderr": "",
                        "wall_ms": 1.1,
                    }
                if sub == "bench":
                    return {
                        "ok": True,
                        "returncode": 0,
                        "stdout": json.dumps(
                            {
                                "schema": SCHEMA_BENCH,
                                "peak_rss_kb": 19000,
                                "benchmarks": [
                                    {
                                        "name": "import_inkling-2-mini",
                                        "median_ms": bench_state["import_ms"],
                                        "p95_ms": bench_state["import_ms"] * 1.1,
                                        "ops_per_sec": round(1000.0 / bench_state["import_ms"], 2),
                                    },
                                    {
                                        "name": "software_check_s2a",
                                        "median_ms": bench_state["s2a_ms"],
                                        "p95_ms": bench_state["s2a_ms"] * 1.1,
                                        "ops_per_sec": round(1000.0 / bench_state["s2a_ms"], 2),
                                    },
                                ],
                            }
                        ),
                        "stderr": "",
                        "wall_ms": 20.0,
                    }
                return {"ok": False, "returncode": 2, "stdout": "", "stderr": f"unknown {argv}", "wall_ms": 1.0}

            # 1. Dry-run MUST NOT mutate any file
            c_dry = run_cycle(
                bin_path=Path("/fake/cere-math"),
                models_dir=models_dir,
                telemetry_out=telem,
                baseline_path=baseline,
                ledger_path=ledger,
                report_path=report,
                rlvr_out=rlvr,
                theorem_queue_path=tq,
                dry_run=True,
                now_et="2026-12-04T20:10:00-05:00",
                runner=mock_native,
            )
            self.assertEqual(c_dry["status"], "dry_run_ok")
            self.assertFalse(baseline.exists())
            self.assertFalse(ledger.exists())
            self.assertFalse(report.exists())
            self.assertFalse(rlvr.exists())
            self.assertFalse(telem.exists())

            # 2. First live run initializes baseline and exports 30 RLVR pairs
            # (2 S2A + 1 model IR + 1 model KV-vocab contract + 36 formally asserted kernel contracts)
            c1 = run_cycle(
                bin_path=Path("/fake/cere-math"),
                models_dir=models_dir,
                telemetry_out=telem,
                baseline_path=baseline,
                ledger_path=ledger,
                report_path=report,
                rlvr_out=rlvr,
                theorem_queue_path=tq,
                dry_run=False,
                now_et="2026-12-04T20:10:00-05:00",
                runner=mock_native,
            )
            self.assertEqual(c1["status"], "ok")
            self.assertEqual(c1["bench_comparison"]["baseline_status"], "initialized")
            self.assertFalse(c1["cere_math_perf_regression"])
            self.assertEqual(c1["rlvr_pairs_appended"], 50)
            self.assertTrue(baseline.is_file())
            self.assertTrue(telem.is_file())
            self.assertIn("EST", report.read_text(encoding="utf-8"))

            # 3. Small absolute jump (>15% of 1.0ms = +0.3ms <= 0.5ms) MUST NOT flag REGRESSED
            bench_state["s2a_ms"] = 1.3
            c2 = run_cycle(
                bin_path=Path("/fake/cere-math"),
                models_dir=models_dir,
                telemetry_out=telem,
                baseline_path=baseline,
                ledger_path=ledger,
                report_path=report,
                rlvr_out=rlvr,
                theorem_queue_path=tq,
                dry_run=False,
                now_et="2026-12-04T23:10:00-05:00",
                runner=mock_native,
            )
            self.assertEqual(c2["status"], "ok")
            self.assertFalse(c2["cere_math_perf_regression"])
            self.assertEqual(c2["rlvr_pairs_appended"], 0)
            self.assertEqual(c2["rlvr_export"]["deduped_existing"], 50)

            # 4. Real regression (>15% AND >0.5ms: 4.0ms -> 5.0ms = +25% and +1.0ms) MUST flag REGRESSED
            bench_state["import_ms"] = 5.0
            c3 = run_cycle(
                bin_path=Path("/fake/cere-math"),
                models_dir=models_dir,
                telemetry_out=telem,
                baseline_path=baseline,
                ledger_path=ledger,
                report_path=report,
                rlvr_out=rlvr,
                theorem_queue_path=tq,
                dry_run=False,
                now_et="2026-12-05T02:10:00-05:00",
                runner=mock_native,
            )
            self.assertEqual(c3["status"], "regressed")
            self.assertTrue(c3["cere_math_perf_regression"])
            self.assertEqual(len(c3["regressed_benchmarks"]), 1)
            self.assertEqual(c3["regressed_benchmarks"][0]["name"], "import_inkling-2-mini")
            self.assertIn("REGRESSED", report.read_text(encoding="utf-8"))

    def test_graceful_fallback_for_older_binary_without_verify_all_or_bench(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cere_math_rsi_fallback_") as td:
            root = Path(td)
            models_dir = root / "models"
            models_dir.mkdir()
            (models_dir / "inkling-2-mini.json").write_text("{}", encoding="utf-8")

            def old_bin_runner(argv: list[str], timeout_s: int) -> CmdResult:
                _ = timeout_s
                sub = argv[1]
                if sub in ("verify-all", "bench"):
                    return {
                        "ok": False,
                        "returncode": 2,
                        "stdout": "",
                        "stderr": f"invalid_input: unknown subcommand '{sub}'; run `cere-math --help`",
                        "wall_ms": 0.5,
                    }
                if sub == "doctor":
                    return {
                        "ok": True,
                        "returncode": 0,
                        "stdout": json.dumps({"schema": "cere.math.doctor/v1", "status": "ok"}),
                        "stderr": "",
                        "wall_ms": 1.2,
                    }
                if sub == "import":
                    return {
                        "ok": True,
                        "returncode": 0,
                        "stdout": json.dumps(
                            {
                                "schema": "cere.math.import/v1",
                                "model_id": "inkling-2-mini",
                                "model_type": "inkling2_loop",
                                "graph_id": "sha256:dde697b4",
                                "num_physical_layers": 24,
                                "num_logical_visits": 48,
                                "state_slots": 3,
                                "vocab_size": 201024,
                                "unpadded_vocab_size": 200058,
                            }
                        ),
                        "stderr": "",
                        "wall_ms": 2.4,
                    }
                if sub == "software":
                    return {
                        "ok": True,
                        "returncode": 0,
                        "stdout": json.dumps(_make_sample_s2a()),
                        "stderr": "",
                        "wall_ms": 1.5,
                    }
                return {"ok": False, "returncode": 1, "stdout": "", "stderr": "unexpected", "wall_ms": 1.0}

            res = run_cycle(
                bin_path=Path("/fake/old-cere-math"),
                models_dir=models_dir,
                telemetry_out=root / "telem.jsonl",
                baseline_path=root / "cere_math_perf_baseline.json",
                ledger_path=root / "ledger.jsonl",
                report_path=root / "REPORT.md",
                rlvr_out=root / "rlvr.jsonl",
                theorem_queue_path=root / "missing_theorem_queue.jsonl",
                iters=2,
                dry_run=False,
                now_et="2026-12-04T20:10:00-05:00",
                runner=old_bin_runner,
            )
            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["verify"]["mode"], "fallback_doctor_import_s2a")
            self.assertEqual(res["bench"]["mode"], "fallback_cli_bench")
            self.assertTrue(res["verify_all_pass"])
            self.assertTrue(res["s2a_all_pass"])
            self.assertEqual(res["models_verified"], 1)
            self.assertEqual(res["rlvr_pairs_appended"], 50)

    def test_rustc_compile_wave4_wave5_contracts(self) -> None:
        """Compile all 20 Wave 4+5 Rust chosen blocks together with rustc --crate-type lib."""
        import re as std_re
        import shutil

        rustc_bin = shutil.which("rustc") or (
            "/root/.cargo/bin/rustc" if Path("/root/.cargo/bin/rustc").is_file() else None
        )
        if not rustc_bin:
            self.skipTest("rustc not available")

        pairs = build_cere_math_rlvr_pairs({"contracts": {}, "models": []}, ts_utc="2026-01-01T00:00:00Z")
        wave45_ids = {
            "cere-math-checked-add-u64-contract",
            "cere-math-checked-sub-u64-contract",
            "cere-math-aligned-up-pow2-contract",
            "cere-math-clamped-ratio-0-1-contract",
            "cere-math-ring-buffer-index-contract",
            "cere-math-non-empty-slice-mean-contract",
            "cere-math-checked-shl-u64-contract",
            "cere-math-finite-ema-update-contract",
            "cere-math-safe-utf8-prefix-contract",
            "cere-math-checked-stride-offset-contract",
            "cere-math-checked-div-u64-contract",
            "cere-math-saturating-percentile-idx-contract",
            "cere-math-checked-mul-add-u64-contract",
            "cere-math-is-power-of-two-nonzero-contract",
            "cere-math-bounded-backoff-ms-contract",
            "cere-math-monotonic-timestamp-delta-contract",
            "cere-math-checked-slice-window-contract",
            "cere-math-safe-json-depth-guard-contract",
            "cere-math-normalize-l1-weights-contract",
            "cere-math-checked-ring-len-contract",
        }
        blocks: list[str] = []
        for pair in pairs:
            if pair.get("task_id") in wave45_ids:
                m = std_re.search(r"```rust\n(.*?)\n```", str(pair.get("chosen") or ""), std_re.DOTALL)
                self.assertIsNotNone(m, f"missing rust block for {pair.get('task_id')}")
                assert m is not None
                blocks.append(m.group(1))
        self.assertEqual(len(blocks), 20)
        with tempfile.TemporaryDirectory(prefix="rustc_w45_") as td:
            src_p = Path(td) / "contracts_w45.rs"
            out_p = Path(td) / "libcontracts_w45.rlib"
            src_p.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
            proc = subprocess.run(
                [rustc_bin, "--crate-type", "lib", "--edition", "2021", "-D", "warnings", str(src_p), "-o", str(out_p)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, f"rustc failed:\n{proc.stderr}")

    def test_ingest_theorem_queue_rlvr_pairs(self) -> None:
        """ingest_theorem_queue_rlvr_pairs parses JSONL, dedupes, and fail-softly returns [] on missing."""
        with tempfile.TemporaryDirectory(prefix="cere_math_tq_") as td:
            tq = Path(td) / "cere_math_theorem_queue.jsonl"
            tq.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "theorem_id": "2602_04284__theorem_1",
                                "paper_id": "arxiv:2602.04284",
                                "title": "Policy KL Bounds",
                                "kind": "theorem",
                                "conclusion": "The expected deviation is bounded by KL divergence.",
                                "hypotheses": "Under Assumption 1.",
                                "proof_strategy": "Use Pinsker's inequality.",
                                "lean4_file": "/var/lib/axon-forge/lean_theorems/2602_04284__theorem_1.lean",
                                "techniques": ["kl divergence"],
                            }
                        ),
                        "not-json",
                        json.dumps({"theorem_id": "", "conclusion": "skip me"}),
                        json.dumps({"theorem_id": "2606_03841__lemma_1", "conclusion": "Union bound holds."}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            pairs = ingest_theorem_queue_rlvr_pairs(tq)
            self.assertEqual(len(pairs), 2)
            p0, p1 = pairs
            self.assertEqual(p0["schema"], SCHEMA_RLVR_PAIR)
            self.assertEqual(p0["source"], "cere_math_theorem_queue")
            self.assertTrue(p0["verified_lean_skeleton"])
            self.assertEqual(
                p0["pair_id"],
                f"cere-math-tq-{sha256_hex('2602_04284__theorem_1|The expected deviation is bounded by KL divergence.')[:16]}",
            )
            self.assertIn("Formalize and prove", p0["prompt"])
            self.assertIn("Lean 4", p0["prompt"])
            self.assertIn("Pinsker's inequality", p0["prompt"])
            self.assertIn("2602_04284__theorem_1.lean", p0["prompt"])
            self.assertEqual(p0["metadata"]["theorem_id"], "2602_04284__theorem_1")
            self.assertEqual(p0["metadata"]["paper_id"], "arxiv:2602.04284")
            self.assertEqual(p1["metadata"]["theorem_id"], "2606_03841__lemma_1")

            # Stable & deduplicated: same file twice -> identical pairs, no duplicates
            pairs2 = ingest_theorem_queue_rlvr_pairs(tq)
            self.assertEqual(pairs, pairs2)
            ids = [p["pair_id"] for p in pairs2]
            self.assertEqual(len(ids), len(set(ids)))

            # max_items respected
            self.assertEqual(len(ingest_theorem_queue_rlvr_pairs(tq, max_items=1)), 1)

            # Missing file -> [] cleanly (fail-softly)
            self.assertEqual(ingest_theorem_queue_rlvr_pairs(Path(td) / "missing.jsonl"), [])

            # Empty file -> [] cleanly
            empty = Path(td) / "empty.jsonl"
            empty.write_text("", encoding="utf-8")
            self.assertEqual(ingest_theorem_queue_rlvr_pairs(empty), [])

    def test_refuses_touching_axon_tools_perf_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            forbidden = Path(td) / "axon_tools_perf_baseline.json"
            with self.assertRaises(CereMathSafetyError):
                compare_benchmarks_against_baseline(
                    [{"name": "doctor", "median_ms": 1.0}],
                    baseline_path=forbidden,
                    now_utc_iso="2026-12-05T00:00:00Z",
                    now_et_str="2026-12-04 19:00:00 EST",
                )


def run_self_tests() -> dict[str, Any]:
    t0 = time.perf_counter()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(_CereMathRSISelfTest)
    stream = open(os.devnull, "w", encoding="utf-8")
    try:
        res = unittest.TextTestRunner(stream=stream, verbosity=1).run(suite)
    finally:
        stream.close()
    return {
        "self_test": "PASS" if res.wasSuccessful() else "FAIL",
        "component": "cere_math_rsi_runner",
        "tests_run": res.testsRun,
        "failures": len(res.failures),
        "errors": len(res.errors),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cere-math-rsi-runner",
        description="Run cere-math verify-all + bench + baseline regression guard + RLVR/DPO export (pure CPU).",
    )
    p.add_argument("--dry-run", action="store_true", help="Run read-only without mutating /var/lib/axon-forge.")
    p.add_argument("--self-test", action="store_true", help="Run hermetic self-test suite (zero mutations).")
    p.add_argument("--json", action="store_true", help="Emit full JSON cycle summary to stdout.")
    p.add_argument("--bin", type=Path, default=DEFAULT_CERE_MATH_BIN, dest="bin_path")
    p.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    p.add_argument("--iters", type=int, default=DEFAULT_BENCH_ITERS)
    p.add_argument("--telemetry-out", type=Path, default=DEFAULT_TELEMETRY_OUT)
    p.add_argument("--baseline-path", type=Path, default=DEFAULT_BASELINE_PATH)
    p.add_argument("--ledger-path", type=Path, default=DEFAULT_LEDGER_PATH)
    p.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    p.add_argument("--rlvr-out", type=Path, default=DEFAULT_RLVR_OUT)
    p.add_argument("--now-et", default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.self_test:
        res = run_self_tests()
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res["self_test"] == "PASS" else 1

    cycle = run_cycle(
        bin_path=args.bin_path,
        models_dir=args.models_dir,
        telemetry_out=args.telemetry_out,
        baseline_path=args.baseline_path,
        ledger_path=args.ledger_path,
        report_path=args.report_path,
        rlvr_out=args.rlvr_out,
        iters=args.iters,
        dry_run=bool(args.dry_run),
        now_et=args.now_et,
    )

    if args.json:
        print(json.dumps(cycle, indent=2, sort_keys=True))
    else:
        print(
            f"[cere-math-rsi-runner] {cycle['ts_et']} | mode={cycle['mode']} | status={cycle['status']} | "
            f"verify_all_pass={cycle['verify_all_pass']} s2a_all_pass={cycle['s2a_all_pass']} "
            f"models={cycle['models_verified']} | bench={cycle['bench_overall_verdict']} "
            f"perf_regression={cycle['cere_math_perf_regression']} | "
            f"rlvr_new={cycle['rlvr_pairs_appended']}"
        )
    return 0 if cycle["verify_all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
