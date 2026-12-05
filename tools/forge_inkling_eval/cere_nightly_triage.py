#!/usr/bin/env python3
"""CERE Nightly GPU Sweep Triage Engine (New Loop #6 + Gap #7).

Reads the latest `/home/cklaus/projects/aicoding/cere/wt/tmp/nightly/YYYY-MM-DD.json`
and corresponding build/D9/suite logs under `wt/tmp/nightly/YYYY-MM-DD/logs/`
(strictly READ-ONLY against `ai-cere` and nightly outputs; NEVER touches GPU 0, GPU 1,
`evo`, or `megapc-wsl`).

Classifies every non-pass item into 4 deterministic root-cause buckets:
  1. `env_or_lock_refused`  — rc=3/2 refusals, lock contention, GPU1 busy, missing model build,
                              pinned library_sha256 mismatch, CUDA OOM, host-RAM floor,
                              `/dev/shm` `share_charge: ... no_room`, cgroup OOM kill (137),
                              or pure `CERE_ERR_CAPACITY` (`status -3`) with zero logic/assertion failures.
  2. `timeout`              — `verdict == "timeout"` or `rc == 124` (SIGTERM/SIGKILL wall cap).
  3. `build_failure`        — failed build step (`rc != 0`) or compile/link/cmake/cargo/nvcc error.
  4. `real_code_regression` — genuine assertion/bitdiff/accuracy/memory-bound-assertion or
                              internal device failure (`AssertionError`, `differing > 0`,
                              `CERE_ERR_INTERNAL` `status -6`, `status -1/-2`, `SIGSEGV`, etc.).
                              Fail-safe: any suite with BOTH capacity errors and a genuine code/internal
                              failure is promoted to `real_code_regression` so real bugs are never hidden.

Outputs:
  - `/var/lib/axon-forge/telemetry/CERE_NIGHTLY_TRIAGE_REPORT.md` (ET timestamps)
  - `/var/lib/axon-forge/telemetry/cere_nightly_triage.jsonl` (appended structured record;
    high-priority P1 regression tickets emitted ONLY for genuine `real_code_regression` items!)

Also provides `--check-cere-math-proofs` hook: checks `<ai-cere>/crates/cere-math`,
reporting `ready_pending_m1` cleanly until M1 lands and invoking `cere-math proof verify`
once present.

Stdlib Python 3 only.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Callable

try:
    from zoneinfo import ZoneInfo

    ET_TZ: dt.tzinfo = ZoneInfo("America/New_York")
except Exception:  # pragma: no cover - fallback when tzdata missing
    ET_TZ = dt.timezone(dt.timedelta(hours=-5), name="EST")

SCHEMA_TRIAGE = "axon.cere_nightly_triage/1"

DEFAULT_NIGHTLY_DIR = Path("/home/cklaus/projects/aicoding/cere/wt/tmp/nightly")
DEFAULT_AI_CERE_DIR = Path("/home/cklaus/projects/aicoding/cere/ai-cere")
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_REPORT_PATH = DEFAULT_TELEMETRY_DIR / "CERE_NIGHTLY_TRIAGE_REPORT.md"
DEFAULT_JSONL_PATH = DEFAULT_TELEMETRY_DIR / "cere_nightly_triage.jsonl"

DATE_JSON_RE = re.compile(r"^\d{4}-\d{2}-\d{2}\.json$")

# Canonical 4 root-cause buckets
BUCKET_ENV_OR_LOCK_REFUSED = "env_or_lock_refused"
BUCKET_TIMEOUT = "timeout"
BUCKET_BUILD_FAILURE = "build_failure"
BUCKET_REAL_CODE_REGRESSION = "real_code_regression"
ALL_BUCKETS = (
    BUCKET_REAL_CODE_REGRESSION,
    BUCKET_BUILD_FAILURE,
    BUCKET_TIMEOUT,
    BUCKET_ENV_OR_LOCK_REFUSED,
)

# Regex patterns for deterministic classification
_RE_CAPACITY_STATUS_M3 = re.compile(r"(?:returned status -3\b|failed \(status -3\b|CERE_ERR_CAPACITY)")
_RE_INTERNAL_OR_LOGIC_STATUS = re.compile(
    r"(?:returned status -(?:1|2|4|5|6)\b|failed \(status -(?:1|2|4|5|6)\b|CERE_ERR_(?:INTERNAL|ARGUMENT|UNSUPPORTED))"
)
_RE_CUDA_OOM = re.compile(r"(?:torch\.OutOfMemoryError|CUDA out of memory|cudaErrorMemoryAllocation)", re.IGNORECASE)
_RE_HOST_RAM_FLOOR = re.compile(r"(?:MemAvailable \d+ B < table|spec host-memory floor|environment:\s*host RAM)", re.IGNORECASE)
_RE_SHM_NO_ROOM = re.compile(r"(?:share_charge:.*no_room|exited 137\b|Out of memory: Killed process|oom-kill)", re.IGNORECASE)
_RE_REFUSED = re.compile(
    r"(?:native_dev (?:preflight|test): refused:|native_parity: refused:|gpu_queue: (?:refused|exit 3 \(refused\))|lock contention|flock)",
    re.IGNORECASE,
)
_RE_BUILD_ERROR = re.compile(
    r"(?:error\[E\d+\]:|fatal error:|undefined reference to|CMake Error|ninja: build stopped|nvcc fatal|error: could not compile|ld returned 1 exit status)",
    re.IGNORECASE,
)
_RE_TIMEOUT = re.compile(r"(?:timed out|timeout expired|killed after \d+\s*s|exit(?:ed)? 124\b)", re.IGNORECASE)
_RE_ASSERTION_OR_REGRESSION = re.compile(
    r"(?:AssertionError:|Assertion .* failed|bitdiff|differing=[1-9]\d*|\"differing\":\s*[1-9]\d*|\"passed\":\s*false|Segmentation fault|SIGSEGV|SIGABRT)",
    re.IGNORECASE,
)
_RE_PYTHON_EXC = re.compile(
    r"^\s*(?:[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception)|AssertionError|oracle\.OracleError|torch\.OutOfMemoryError):\s+"
)


# ── Time & Atomic I/O Helpers ────────────────────────────────────────────────


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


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
    return ts.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
        fh.flush()


# ── Nightly Discovery & Log Block Parsing ────────────────────────────────────


def find_latest_nightly_json(nightly_dir: Path = DEFAULT_NIGHTLY_DIR) -> Path | None:
    """Locate the newest `YYYY-MM-DD.json` summary under `nightly_dir`."""
    if not nightly_dir.is_dir():
        return None
    matches = sorted(
        (p for p in nightly_dir.iterdir() if p.is_file() and DATE_JSON_RE.match(p.name)),
        key=lambda p: p.name,
    )
    return matches[-1] if matches else None


def _extract_unittest_blocks(lines: list[str]) -> list[dict[str, Any]]:
    """Parse Python unittest `FAIL:` / `ERROR:` blocks (including optional docstrings) with exact line numbers."""
    blocks: list[dict[str, Any]] = []
    n = len(lines)
    i = 0
    while i < n:
        line = lines[i]
        if line.startswith(("FAIL: ", "ERROR: ")):
            kind = "FAIL" if line.startswith("FAIL: ") else "ERROR"
            header = line.strip()
            header_lineno = i + 1
            j = i + 1
            # Skip optional multi-line test docstring between FAIL:/ERROR: header and the `-----` divider.
            k = j
            while k < n and (k - j) <= 10 and not lines[k].startswith(("=====", "-----", "Ran ", "FAIL: ", "ERROR: ")):
                k += 1
            if k < n and lines[k].startswith("-----"):
                j = k + 1
            body: list[tuple[int, str]] = []
            while j < n and not lines[j].startswith(("=====", "-----", "Ran ", "FAIL: ", "ERROR: ")):
                body.append((j + 1, lines[j]))
                j += 1
            # Find the last exception/error line inside this block
            exc_lines = [(ln, txt.strip()) for ln, txt in body if _RE_PYTHON_EXC.match(txt)]
            last_nonempty = [(ln, txt.strip()) for ln, txt in body if txt.strip()]
            primary_ln, primary_txt = exc_lines[-1] if exc_lines else (last_nonempty[-1] if last_nonempty else (header_lineno, header))
            blocks.append(
                {
                    "kind": kind,
                    "header_lineno": header_lineno,
                    "header": header,
                    "primary_lineno": primary_ln,
                    "primary_line": primary_txt,
                    "all_text": "\n".join(txt for _, txt in body),
                }
            )
            i = j
        else:
            i += 1
    return blocks


def _is_env_only_block(block: dict[str, Any]) -> tuple[bool, str]:
    """Return `(True, sub_cause)` if a single FAIL/ERROR block is purely env/capacity/OOM."""
    txt = f"{block['primary_line']}\n{block['all_text']}"
    # If block has an explicit assertion or non-capacity status (-6/-1/-2), it is NEVER env-only!
    if _RE_ASSERTION_OR_REGRESSION.search(txt):
        return False, "assertion_or_bitdiff"
    if _RE_INTERNAL_OR_LOGIC_STATUS.search(txt):
        return False, "cere_internal_or_logic_status"

    if _RE_CUDA_OOM.search(txt):
        return True, "cuda_oom"
    if _RE_HOST_RAM_FLOOR.search(txt):
        return True, "host_ram_floor"
    if _RE_CAPACITY_STATUS_M3.search(txt):
        return True, "cere_err_capacity_status_m3"
    if _RE_SHM_NO_ROOM.search(txt):
        return True, "cereshare_oom_or_no_room"
    if _RE_REFUSED.search(txt):
        return True, "lock_or_preflight_refused"
    return False, "test_failure"


def _infer_refusal_sub_cause(log_text: str) -> str:
    low = log_text.lower()
    if "gpu1 has" in low and "compute app" in low:
        return "refused_gpu1_busy"
    if "no build in" in low or "build.json" in low:
        return "refused_missing_model_build"
    if "pins library_sha256" in low:
        return "refused_library_sha256_mismatch"
    if "build.lock" in low or "lock" in low:
        return "refused_lock_contention"
    return "refused_rc3"


def _extract_matching_lines(
    lines: list[str],
    pattern: re.Pattern[str],
    *,
    max_lines: int = 8,
) -> list[str]:
    out: list[str] = []
    seen_txt: set[str] = set()
    for idx, line in enumerate(lines, start=1):
        s = line.strip()
        if not s:
            continue
        if pattern.search(s) and s not in seen_txt:
            seen_txt.add(s)
            out.append(f"L{idx}: {s[:280]}")
            if len(out) >= max_lines:
                break
    return out


# ── Deterministic Classifier ─────────────────────────────────────────────────


def classify_nightly_item(
    *,
    item_kind: str,  # "build" | "d9" | "suite"
    item: dict[str, Any],
    log_text: str = "",
) -> dict[str, Any]:
    """Deterministically classify one non-pass nightly item and extract exact offending lines."""
    if item_kind == "build":
        name = f"build:{item.get('step', 'unknown')}"
        verdict = "fail" if int(item.get("rc") or 0) != 0 else "pass"
    elif item_kind == "d9":
        name = f"d9:{item.get('native_config', 'unknown')}"
        verdict = str(item.get("verdict") or "unknown").lower()
    else:
        name = str(item.get("suite") or "unknown")
        verdict = str(item.get("verdict") or "unknown").lower()

    rc = item.get("rc")
    lines = log_text.splitlines() if log_text else []
    cause_hint = str(item.get("cause") or "")
    triage_meta = item.get("triage") if isinstance(item.get("triage"), dict) else None

    bucket = BUCKET_REAL_CODE_REGRESSION
    sub_cause = "unclassified_failure"
    offending_lines: list[str] = []
    regression_blocks: list[dict[str, Any]] = []
    env_blocks: list[dict[str, Any]] = []

    # 1. Build steps with rc != 0 -> build_failure
    if item_kind == "build":
        bucket = BUCKET_BUILD_FAILURE
        sub_cause = f"build_step_rc_{rc}"
        offending_lines = _extract_matching_lines(lines, _RE_BUILD_ERROR, max_lines=8)
        if not offending_lines and lines:
            offending_lines = [f"L{len(lines) - len(lines[-5:]) + i + 1}: {l.strip()[:280]}" for i, l in enumerate(lines[-5:]) if l.strip()]

    # 2. Timeouts (verdict == "timeout" or rc == 124)
    elif verdict == "timeout" or rc == 124:
        bucket = BUCKET_TIMEOUT
        if _RE_SHM_NO_ROOM.search(log_text):
            sub_cause = "timeout_under_shm_no_room"
        else:
            sub_cause = "suite_timeout_rc124"
        offending_lines = _extract_matching_lines(
            lines,
            re.compile(r"(?:share_charge:.*no_room|timeout|timed out|SIGTERM|SIGKILL|refused:)", re.IGNORECASE),
            max_lines=6,
        )
        if not offending_lines and lines:
            offending_lines = [f"L{len(lines) - len(lines[-4:]) + i + 1}: {l.strip()[:280]}" for i, l in enumerate(lines[-4:]) if l.strip()]

    # 3. Refused (verdict == "refused" or rc in (2, 3))
    elif verdict == "refused" or rc in (2, 3):
        bucket = BUCKET_ENV_OR_LOCK_REFUSED
        sub_cause = _infer_refusal_sub_cause(log_text)
        offending_lines = _extract_matching_lines(lines, _RE_REFUSED, max_lines=6)
        if not offending_lines and lines:
            offending_lines = [f"L{idx}: {l.strip()[:280]}" for idx, l in enumerate(lines[-5:], start=max(1, len(lines) - 4)) if l.strip()]

    # 4. Suite / D9 failures: inspect every unittest FAIL/ERROR block first!
    else:
        blocks = _extract_unittest_blocks(lines)
        if blocks:
            sub_counts: Counter[str] = Counter()
            for blk in blocks:
                is_env, sc = _is_env_only_block(blk)
                if is_env:
                    env_blocks.append(blk)
                    sub_counts[sc] += 1
                else:
                    regression_blocks.append(blk)
                    sub_counts[sc] += 1

            if regression_blocks:
                # Genuine code/assertion/internal failure present — ALWAYS classify as real_code_regression!
                bucket = BUCKET_REAL_CODE_REGRESSION
                # Determine primary regression sub-cause
                reg_text = "\n".join(b["primary_line"] + "\n" + b["all_text"] for b in regression_blocks)
                if _RE_BUILD_ERROR.search(reg_text):
                    bucket = BUCKET_BUILD_FAILURE
                    sub_cause = "compile_or_link_error"
                elif "AssertionError:" in reg_text:
                    sub_cause = "assertion_failure"
                elif _RE_INTERNAL_OR_LOGIC_STATUS.search(reg_text):
                    sub_cause = "cere_err_internal_or_logic"
                elif "differing" in reg_text or "bitdiff" in reg_text.lower():
                    sub_cause = "bitdiff_or_accuracy_mismatch"
                else:
                    sub_cause = "test_exception"

                for blk in regression_blocks[:6]:
                    offending_lines.append(f"L{blk['header_lineno']}: {blk['header'][:240]}")
                    offending_lines.append(f"L{blk['primary_lineno']}: {blk['primary_line'][:280]}")
            else:
                # Every single FAIL/ERROR block was strictly env/OOM/capacity!
                bucket = BUCKET_ENV_OR_LOCK_REFUSED
                top_sc = sub_counts.most_common(1)[0][0]
                sub_cause = top_sc
                seen_err: set[str] = set()
                for blk in env_blocks:
                    key = blk["primary_line"]
                    if key not in seen_err:
                        seen_err.add(key)
                        offending_lines.append(f"L{blk['header_lineno']}: {blk['header'][:240]}")
                        offending_lines.append(f"L{blk['primary_lineno']}: {blk['primary_line'][:280]}")
                    if len(offending_lines) >= 6:
                        break
        else:
            # No unittest FAIL:/ERROR: blocks — inspect top-level log lines
            if _RE_BUILD_ERROR.search(log_text):
                bucket = BUCKET_BUILD_FAILURE
                sub_cause = "build_or_compile_error"
                offending_lines = _extract_matching_lines(lines, _RE_BUILD_ERROR, max_lines=6)
            elif _RE_ASSERTION_OR_REGRESSION.search(log_text) or _RE_INTERNAL_OR_LOGIC_STATUS.search(log_text):
                bucket = BUCKET_REAL_CODE_REGRESSION
                sub_cause = "assertion_or_internal_error"
                offending_lines = _extract_matching_lines(
                    lines,
                    re.compile(r"(?:AssertionError|returned status -(?:1|2|4|5|6)|differing|SIGSEGV)", re.IGNORECASE),
                    max_lines=6,
                )
            elif (
                _RE_SHM_NO_ROOM.search(log_text)
                or _RE_CUDA_OOM.search(log_text)
                or _RE_HOST_RAM_FLOOR.search(log_text)
                or _RE_CAPACITY_STATUS_M3.search(log_text)
                or _RE_REFUSED.search(log_text)
                or cause_hint.lower().startswith("environment:")
            ):
                bucket = BUCKET_ENV_OR_LOCK_REFUSED
                if "exited 137" in log_text:
                    sub_cause = "cereshare_oom_kill_137"
                elif _RE_CUDA_OOM.search(log_text):
                    sub_cause = "cuda_oom"
                elif _RE_HOST_RAM_FLOOR.search(log_text):
                    sub_cause = "host_ram_floor"
                elif _RE_CAPACITY_STATUS_M3.search(log_text):
                    sub_cause = "cere_err_capacity_status_m3"
                elif _RE_SHM_NO_ROOM.search(log_text):
                    sub_cause = "cereshare_no_room"
                else:
                    sub_cause = "env_or_refused"
                offending_lines = _extract_matching_lines(
                    lines,
                    re.compile(
                        r"(?:exited 137|share_charge:.*no_room|OutOfMemoryError|MemAvailable|returned status -3|failed \(status -3|refused:|native_dev test: failed:)",
                        re.IGNORECASE,
                    ),
                    max_lines=6,
                )
            else:
                bucket = BUCKET_REAL_CODE_REGRESSION
                sub_cause = "unclassified_suite_failure"
                offending_lines = [
                    f"L{idx}: {l.strip()[:280]}"
                    for idx, l in enumerate(lines[-6:], start=max(1, len(lines) - 5))
                    if l.strip()
                ]

    alert_priority = (
        "P1_HIGH"
        if bucket in (BUCKET_REAL_CODE_REGRESSION, BUCKET_BUILD_FAILURE)
        else ("P2_TIMEOUT" if bucket == BUCKET_TIMEOUT else "SUPPRESSED_ENV_NOISE")
    )

    return {
        "item_kind": item_kind,
        "name": name,
        "verdict": verdict,
        "rc": rc,
        "seconds": item.get("seconds"),
        "tests": item.get("tests"),
        "failures": item.get("failures"),
        "errors": item.get("errors"),
        "nightly_cause_hint": cause_hint or None,
        "bucket": bucket,
        "sub_cause": sub_cause,
        "alert_priority": alert_priority,
        "regression_block_count": len(regression_blocks),
        "env_block_count": len(env_blocks),
        "log_path": item.get("log"),
        "offending_lines": offending_lines,
        "mem_available_min_gib": (
            round(float(item["mem_available_min"]) / (1024**3), 2)
            if isinstance(item.get("mem_available_min"), (int, float))
            else None
        ),
        "has_nightly_triage_meta": triage_meta is not None,
    }


# ── `cere-math` Proof Verifier Hook ──────────────────────────────────────────


def _parse_json_output(raw: str) -> dict[str, Any] | None:
    s = (raw or "").strip()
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


def _is_unknown_cere_math_subcommand(res: dict[str, Any]) -> bool:
    if res.get("ok"):
        return False
    combined = f"{res.get('stderr') or ''}\n{res.get('stdout') or ''}".lower()
    return (
        "unknown subcommand" in combined
        or "unrecognized subcommand" in combined
        or (res.get("returncode") == 2 and "usage:" in combined)
    )


def check_cere_math_proofs(
    ai_cere_dir: Path = DEFAULT_AI_CERE_DIR,
    *,
    executor: Callable[[list[str], int], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Check `crates/cere-math` in `ai-cere`: report `ready_pending_m1` if absent; otherwise invoke
    `cere-math verify-all --models-dir <ai-cere>/executor/models --json` (with graceful fallback
    to `doctor` + `import` + `software check-s2a` for older binaries)."""
    crate_dir = ai_cere_dir / "crates" / "cere-math"
    if not crate_dir.is_dir():
        return {
            "status": "ready_pending_m1",
            "exists": False,
            "crate_path": str(crate_dir),
            "command": None,
            "verified_model_count": 0,
            "graph_ids": [],
            "s2a_all_pass": False,
            "detail": "crates/cere-math not yet present in ai-cere; proof verification hook ready pending M1.",
        }

    # Prefer compiled release/debug binary if present, else `cargo run --release -p cere-math --bin cere-math --`
    candidates = [
        ai_cere_dir / "target" / "release" / "cere-math",
        ai_cere_dir / "target" / "debug" / "cere-math",
    ]
    bin_path = next((p for p in candidates if p.is_file() and os.access(p, os.X_OK)), None)
    if bin_path is None:
        which_bin = shutil.which("cere-math")
        if which_bin:
            bin_path = Path(which_bin)

    if bin_path is not None:
        cmd_prefix = [str(bin_path)]
    else:
        workspace_manifest = ai_cere_dir / "Cargo.toml"
        manifest = workspace_manifest if workspace_manifest.is_file() else (crate_dir / "Cargo.toml")
        cmd_prefix = [
            "cargo",
            "run",
            "--release",
            "--manifest-path",
            str(manifest),
            "-p",
            "cere-math",
            "--bin",
            "cere-math",
            "--",
        ]

    models_dir = ai_cere_dir / "executor" / "models"
    verify_cmd = [*cmd_prefix, "verify-all", "--models-dir", str(models_dir), "--json"]

    def _default_exec(argv: list[str], timeout_s: int) -> dict[str, Any]:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s, check=False)
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": (proc.stdout or "")[-65536:],
            "stderr": (proc.stderr or "")[-4000:],
        }

    exec_fn = executor or _default_exec
    try:
        res = exec_fn(verify_cmd, 300)
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "fail",
            "exists": True,
            "crate_path": str(crate_dir),
            "command": verify_cmd,
            "verified_model_count": 0,
            "graph_ids": [],
            "s2a_all_pass": False,
            "detail": f"cere-math verify-all exception: {exc}",
        }

    # Native `verify-all` path
    if not _is_unknown_cere_math_subcommand(res):
        payload = _parse_json_output(str(res.get("stdout") or "")) or {}
        rc = int(res.get("returncode") if res.get("returncode") is not None else (0 if res.get("ok") else 1))
        raw_models = payload.get("models") if isinstance(payload.get("models"), list) else []
        verified_models = [
            m for m in raw_models
            if isinstance(m, dict)
            and m.get("ok", True) is not False
            and str(m.get("status") or "").lower() != "fail"
            and m.get("graph_id")
        ]
        graph_ids = [str(m["graph_id"]) for m in verified_models]
        s2a_all_pass = bool(payload.get("s2a_all_pass", False))
        all_pass_flag = payload.get("all_pass")
        passed = (
            rc == 0
            and bool(res.get("ok"))
            and (all_pass_flag is True if all_pass_flag is not None else True)
            and s2a_all_pass
        )
        return {
            "status": "pass" if passed else "fail",
            "exists": True,
            "mode": "verify-all",
            "crate_path": str(crate_dir),
            "models_dir": str(models_dir),
            "command": verify_cmd,
            "returncode": rc,
            "verified_model_count": len(verified_models),
            "graph_ids": graph_ids,
            "s2a_all_pass": s2a_all_pass,
            "wall_ms": payload.get("wall_ms"),
            "peak_rss_kb": payload.get("peak_rss_kb"),
            "stdout_tail": (res.get("stdout") or "")[-500:],
            "stderr_tail": (res.get("stderr") or "")[-500:],
            "detail": (
                f"cere-math verify-all passed: {len(verified_models)} model(s) verified, s2a_all_pass={s2a_all_pass}."
                if passed
                else f"cere-math verify-all failed (rc={rc}, s2a_all_pass={s2a_all_pass}, models={len(verified_models)})."
            ),
        }

    # Graceful fallback for older binaries: `doctor --json` + `import <model.json> --json` + `software check-s2a --json`
    doc_cmd = [*cmd_prefix, "doctor", "--json"]
    s2a_cmd = [*cmd_prefix, "software", "check-s2a", "--json"]
    try:
        doc_res = exec_fn(doc_cmd, 120)
        doc_json = _parse_json_output(str(doc_res.get("stdout") or "")) or {}
        doc_ok = bool(doc_res.get("ok")) and int(doc_res.get("returncode", 0)) == 0 and str(doc_json.get("status", "ok")).lower() == "ok"

        graph_ids: list[str] = []
        models_ok = True
        model_rc = 0
        if models_dir.is_dir():
            for mf in sorted(p for p in models_dir.iterdir() if p.is_file() and p.suffix == ".json"):
                imp_res = exec_fn([*cmd_prefix, "import", str(mf), "--json"], 120)
                imp_json = _parse_json_output(str(imp_res.get("stdout") or "")) or {}
                if bool(imp_res.get("ok")) and int(imp_res.get("returncode", 0)) == 0 and imp_json.get("graph_id"):
                    graph_ids.append(str(imp_json["graph_id"]))
                else:
                    models_ok = False
                    if model_rc == 0:
                        model_rc = int(imp_res.get("returncode") or 1)

        s2a_res = exec_fn(s2a_cmd, 120)
        s2a_json = _parse_json_output(str(s2a_res.get("stdout") or "")) or {}
        s2a_all_pass = bool(s2a_res.get("ok")) and int(s2a_res.get("returncode", 0)) == 0 and bool(s2a_json.get("all_pass", False))
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "fail",
            "exists": True,
            "mode": "fallback_doctor_s2a",
            "crate_path": str(crate_dir),
            "models_dir": str(models_dir),
            "command": [doc_cmd, s2a_cmd],
            "verified_model_count": 0,
            "graph_ids": [],
            "s2a_all_pass": False,
            "detail": f"cere-math fallback exception: {exc}",
        }

    passed = doc_ok and models_ok and s2a_all_pass
    worst_rc = 0
    for cand_rc in (int(doc_res.get("returncode") or 0), model_rc, int(s2a_res.get("returncode") or 0)):
        if cand_rc != 0:
            worst_rc = cand_rc
            break
    if not passed and worst_rc == 0:
        worst_rc = 1

    return {
        "status": "pass" if passed else "fail",
        "exists": True,
        "mode": "fallback_doctor_s2a",
        "crate_path": str(crate_dir),
        "models_dir": str(models_dir),
        "command": [doc_cmd, s2a_cmd],
        "returncode": worst_rc,
        "verified_model_count": len(graph_ids),
        "graph_ids": graph_ids,
        "s2a_all_pass": s2a_all_pass,
        "stdout_tail": (s2a_res.get("stdout") or "")[-500:],
        "stderr_tail": (s2a_res.get("stderr") or doc_res.get("stderr") or "")[-500:],
        "detail": (
            f"cere-math fallback (doctor+import+s2a) passed: {len(graph_ids)} model(s) verified, s2a_all_pass={s2a_all_pass}."
            if passed
            else f"cere-math fallback failed (rc={worst_rc}, doc_ok={doc_ok}, models_ok={models_ok}, s2a_all_pass={s2a_all_pass})."
        ),
    }


# ── Triage Orchestrator & Report Renderer ────────────────────────────────────


def render_triage_report_md(record: dict[str, Any]) -> str:
    """Render `/var/lib/axon-forge/telemetry/CERE_NIGHTLY_TRIAGE_REPORT.md` with ET timestamps."""
    nc = record.get("nightly_counts") or {}
    bc = record.get("bucket_counts") or {}
    tickets = record.get("regression_tickets") or []
    items = record.get("items") or []
    math_hook = record.get("cere_math_proofs")

    lines = [
        "# CERE Nightly GPU Triage Report (Loop #6)",
        "",
        f"- **Generated (ET):** `{record.get('ts_et', '—')}` (`{record.get('ts_utc', '—')}`)",
        f"- **Triage Run ID:** `{record.get('triage_id', '—')}`",
        f"- **Nightly Sweep Date:** `{record.get('nightly_date', '—')}` | **SHA:** `{(record.get('nightly_sha') or '—')[:12]}`",
        f"- **Source Summary:** `{record.get('nightly_json_path', '—')}`",
        f"- **Raw Nightly Counts:** `pass={nc.get('pass', 0)}`, `fail={nc.get('fail', 0)}`, `refused={nc.get('refused', 0)}`, `timeout={nc.get('timeout', 0)}`, `builds_failed={nc.get('builds_failed', 0)}`, `environment={nc.get('environment', 0)}`",
        f"- **Alert-Fatigue Reduction:** `{record.get('raw_non_pass_count', 0)}` raw non-pass items -> **`{len(tickets)}` high-priority regression ticket(s)** (`{record.get('alert_reduction_pct', 0.0):.1f}%` noise eliminated)",
        "",
        "## 1. Deterministic Root-Cause Breakdown",
        "",
        "| Root-Cause Bucket | Count | Alert Policy | Sub-Causes |",
        "| --- | ---: | --- | --- |",
    ]
    sub_by_bucket: dict[str, Counter[str]] = {b: Counter() for b in ALL_BUCKETS}
    for it in items:
        sub_by_bucket.setdefault(it["bucket"], Counter())[it["sub_cause"]] += 1

    policy_map = {
        BUCKET_REAL_CODE_REGRESSION: "EMIT P1 HIGH-PRIORITY TICKET",
        BUCKET_BUILD_FAILURE: "EMIT P1 HIGH-PRIORITY TICKET",
        BUCKET_TIMEOUT: "P2 Timeout Watch (No Regression Ticket)",
        BUCKET_ENV_OR_LOCK_REFUSED: "SUPPRESSED (Env / Capacity / Lock Noise)",
    }
    for b in ALL_BUCKETS:
        sc_str = ", ".join(f"`{k}` ({v})" for k, v in sub_by_bucket.get(b, Counter()).most_common()) or "—"
        lines.append(f"| `{b}` | {bc.get(b, 0)} | {policy_map[b]} | {sc_str} |")

    lines.extend(["", "## 2. High-Priority `real_code_regression` Tickets", ""])
    if not tickets:
        lines.append("_Zero genuine `real_code_regression` tickets detected in this nightly sweep._")
    else:
        for idx, t in enumerate(tickets, start=1):
            lines.append(
                f"### Ticket #{idx}: `{t['name']}` (`{t['sub_cause']}`, rc={t.get('rc')}, fails={t.get('failures')}, errs={t.get('errors')})"
            )
            lines.append(f"- **Log:** `{t.get('log_path') or '—'}`")
            if t.get("env_block_count"):
                lines.append(
                    f"- **Mixed-Signal Note:** Also had `{t['env_block_count']}` capacity/env error block(s), "
                    f"but `{t['regression_block_count']}` genuine code/internal failure block(s) promoted this suite to `real_code_regression`."
                )
            lines.append("- **Exact Offending Lines:**")
            for ol in t.get("offending_lines") or []:
                lines.append(f"  - `{ol}`")
            lines.append("")

    # Timeouts
    timeout_items = [it for it in items if it["bucket"] == BUCKET_TIMEOUT]
    lines.extend(["## 3. Timeouts (`timeout`)", ""])
    if not timeout_items:
        lines.append("_None._")
    else:
        lines.extend(
            [
                "| Suite | Sub-Cause | rc | Wall (s) | Exact Offending Line |",
                "| --- | --- | ---: | ---: | --- |",
            ]
        )
        for it in timeout_items:
            first_ol = (it.get("offending_lines") or ["—"])[0].replace("|", "\\|")
            lines.append(
                f"| `{it['name']}` | `{it['sub_cause']}` | {it.get('rc')} | {it.get('seconds')} | `{first_ol[:160]}` |"
            )

    # Env / Lock Refused
    env_items = [it for it in items if it["bucket"] == BUCKET_ENV_OR_LOCK_REFUSED]
    lines.extend(["", "## 4. Suppressed Environment / Capacity / Lock Refusals (`env_or_lock_refused`)", ""])
    if not env_items:
        lines.append("_None._")
    else:
        lines.extend(
            [
                "| Item | Verdict | rc | Sub-Cause | Exact Offending Line |",
                "| --- | --- | ---: | --- | --- |",
            ]
        )
        for it in env_items:
            ols = it.get("offending_lines") or ["—"]
            # Prefer specific diagnostic line (refused reason or exception line) over generic wrapper lines
            picked = next(
                (
                    l
                    for l in ols
                    if any(
                        tok in l
                        for tok in (
                            "native_dev preflight: refused:",
                            "native_dev test: refused:",
                            "native_parity: refused:",
                            "OracleError:",
                            "OutOfMemoryError:",
                            "exited 137",
                            "MemAvailable",
                        )
                    )
                ),
                ols[-1],
            )
            first_ol = picked.replace("|", "\\|")
            lines.append(
                f"| `{it['name']}` | `{it['verdict']}` | {it.get('rc')} | `{it['sub_cause']}` | `{first_ol[:160]}` |"
            )

    # Build failures
    build_items = [it for it in items if it["bucket"] == BUCKET_BUILD_FAILURE]
    if build_items:
        lines.extend(["", "## 5. Build Failures (`build_failure`)", ""])
        for it in build_items:
            lines.append(f"- `{it['name']}` (rc={it.get('rc')}): `{(it.get('offending_lines') or ['—'])[0]}`")

    # cere-math proof hook
    if math_hook is not None:
        gids = math_hook.get("graph_ids") or []
        lines.extend(
            [
                "",
                "## `cere-math` Proof Verifier Hook (`--check-cere-math-proofs`)",
                "",
                f"- **Status:** `{math_hook.get('status')}` (`exists={math_hook.get('exists')}`, `mode={math_hook.get('mode', '—')}`)",
                f"- **Crate Path:** `{math_hook.get('crate_path')}`",
                f"- **Verified Models:** `{math_hook.get('verified_model_count', 0)}` | **S2A All Pass:** `{math_hook.get('s2a_all_pass')}`",
                f"- **Graph IDs:** `{', '.join(gids) if gids else '—'}`",
                f"- **Detail:** {math_hook.get('detail')}",
            ]
        )

    lines.append("")
    return "\n".join(lines)


def run_triage(
    *,
    nightly_json_path: Path | None = None,
    nightly_dir: Path = DEFAULT_NIGHTLY_DIR,
    report_path: Path = DEFAULT_REPORT_PATH,
    jsonl_path: Path = DEFAULT_JSONL_PATH,
    ai_cere_dir: Path = DEFAULT_AI_CERE_DIR,
    check_math_proofs: bool = False,
    now_et: str | dt.datetime | None = None,
    write_outputs: bool = True,
    math_executor: Callable[[list[str], int], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run deterministic triage on the latest (or specified) CERE nightly GPU JSON + logs."""
    now = parse_now_et(now_et)
    triage_id = f"cere-triage-{now.astimezone(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"

    target_json = nightly_json_path if nightly_json_path is not None else find_latest_nightly_json(nightly_dir)
    if target_json is None or not target_json.is_file():
        raise FileNotFoundError(f"No nightly summary JSON found (checked {target_json or nightly_dir})")

    summary = json.loads(target_json.read_text(encoding="utf-8"))
    classified: list[dict[str, Any]] = []

    def _read_log(path_str: str | None) -> str:
        if not path_str:
            return ""
        p = Path(path_str)
        if not p.is_file():
            # Fallback relative to nightly_json_path parent/<date>/logs/<basename>
            alt = target_json.parent / str(summary.get("date") or "") / "logs" / p.name
            if alt.is_file():
                p = alt
            else:
                return ""
        try:
            return p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""

    # 1. Failed builds
    for b in summary.get("builds") or []:
        if int(b.get("rc") or 0) != 0:
            classified.append(classify_nightly_item(item_kind="build", item=b, log_text=_read_log(b.get("log"))))

    # 2. Non-pass D9 checks
    for d9 in summary.get("d9") or []:
        if str(d9.get("verdict") or "").lower() != "pass":
            classified.append(classify_nightly_item(item_kind="d9", item=d9, log_text=_read_log(d9.get("log"))))

    # 3. Non-pass GPU suites
    for suite in summary.get("suites") or []:
        if str(suite.get("verdict") or "").lower() != "pass":
            classified.append(classify_nightly_item(item_kind="suite", item=suite, log_text=_read_log(suite.get("log"))))

    bucket_counts = {b: 0 for b in ALL_BUCKETS}
    sub_cause_counts: Counter[str] = Counter()
    for it in classified:
        bucket_counts[it["bucket"]] = bucket_counts.get(it["bucket"], 0) + 1
        sub_cause_counts[f"{it['bucket']}:{it['sub_cause']}"] += 1

    # High-priority tickets emitted ONLY for genuine `real_code_regression` items!
    regression_tickets = [
        {
            "ticket_id": f"{summary.get('date', 'unknown')}-{it['name']}",
            "priority": "P1_HIGH",
            "bucket": it["bucket"],
            "name": it["name"],
            "sub_cause": it["sub_cause"],
            "rc": it["rc"],
            "failures": it["failures"],
            "errors": it["errors"],
            "regression_block_count": it["regression_block_count"],
            "env_block_count": it["env_block_count"],
            "log_path": it["log_path"],
            "offending_lines": it["offending_lines"],
        }
        for it in classified
        if it["bucket"] == BUCKET_REAL_CODE_REGRESSION
    ]

    raw_non_pass = len(classified)
    suppressed = raw_non_pass - len(regression_tickets)
    reduction_pct = round((suppressed / raw_non_pass) * 100.0, 1) if raw_non_pass > 0 else 0.0

    math_proof_status = (
        check_cere_math_proofs(ai_cere_dir, executor=math_executor) if check_math_proofs else None
    )

    record: dict[str, Any] = {
        "schema": SCHEMA_TRIAGE,
        "triage_id": triage_id,
        "ts_utc": format_utc_iso(now),
        "ts_et": format_et(now),
        "nightly_date": summary.get("date"),
        "nightly_sha": summary.get("sha"),
        "nightly_started": summary.get("started"),
        "nightly_finished": summary.get("finished"),
        "nightly_json_path": str(target_json),
        "nightly_counts": summary.get("counts") or {},
        "raw_non_pass_count": raw_non_pass,
        "bucket_counts": bucket_counts,
        "sub_cause_counts": dict(sub_cause_counts),
        "high_priority_ticket_count": len(regression_tickets),
        "suppressed_non_regression_count": suppressed,
        "alert_reduction_pct": reduction_pct,
        "regression_tickets": regression_tickets,
        "items": classified,
        "cere_math_proofs": math_proof_status,
    }

    if write_outputs:
        md = render_triage_report_md(record)
        _atomic_write_text(report_path, md)
        _append_jsonl(jsonl_path, record)
        record["report_path"] = str(report_path)
        record["jsonl_path"] = str(jsonl_path)

    return record


# ── Fast In-Process Self-Test ────────────────────────────────────────────────


def self_test() -> dict[str, Any]:
    """Verify all 4 triage buckets, mixed-signal promotion, line extraction, and cere-math hook."""
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="cere_nightly_triage_selftest_") as td:
        tmp = Path(td)
        logs = tmp / "2026-12-04" / "logs"
        logs.mkdir(parents=True, exist_ok=True)

        # 1. Refused (rc=3)
        log_ref = logs / "suite-twocard.log"
        log_ref.write_text("native_dev test: refused: GPU1 has 1 compute app(s) (pids [13138])\n", encoding="utf-8")

        # 2. Pure CUDA OOM -> env_or_lock_refused
        log_oom = logs / "suite-k2.log"
        log_oom.write_text(
            "======================================================================\n"
            "ERROR: test_fp8 (test_k2.K2.test_fp8)\n"
            "----------------------------------------------------------------------\n"
            "Traceback (most recent call last):\n"
            "  File \"test_k2.py\", line 10\n"
            "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 4.74 GiB.\n",
            encoding="utf-8",
        )

        # 3. Pure CERE_ERR_CAPACITY status -3 -> env_or_lock_refused
        log_cap = logs / "suite-cap.log"
        log_cap.write_text(
            "======================================================================\n"
            "ERROR: setUpClass (test_m.M)\n"
            "----------------------------------------------------------------------\n"
            "oracle.OracleError: ALLOCATE (cere_ktest_model_create*) returned status -3\n",
            encoding="utf-8",
        )

        # 4. Timeout (rc=124) -> timeout
        log_to = logs / "suite-p3b.log"
        log_to.write_text("share_charge: /dev/shm/cere-host/x (47.7 GiB): no_room\n", encoding="utf-8")

        # 5. Build failure -> build_failure
        log_bld = logs / "build-native.log"
        log_bld.write_text("nvcc fatal   : Unsupported gpu architecture\n", encoding="utf-8")

        # 6. Mixed status -3 AND status -6 -> MUST promote to real_code_regression!
        log_mix = logs / "suite-graph.log"
        log_mix.write_text(
            "======================================================================\n"
            "ERROR: setUpClass (test_graph.G1)\n"
            "----------------------------------------------------------------------\n"
            "oracle.OracleError: ALLOCATE (cere_ktest_model_create*) returned status -3\n"
            "======================================================================\n"
            "FAIL: test_launches (test_graph.G2.test_launches)\n"
            "----------------------------------------------------------------------\n"
            "oracle.OracleError: cere_ktest_graph_launches returned status -6\n",
            encoding="utf-8",
        )

        # 7. Real assertion regression -> real_code_regression
        log_reg = logs / "suite-k10.log"
        log_reg.write_text(
            "======================================================================\n"
            "FAIL: test_device_use (test_k10.K10.test_device_use)\n"
            "----------------------------------------------------------------------\n"
            "AssertionError: False is not true : K10 device use 92092956672 exceeds 85899345920\n",
            encoding="utf-8",
        )

        summary = {
            "schema": "cere-nightly-gpu-v1",
            "date": "2026-12-04",
            "sha": "deadbeef1234",
            "builds": [{"step": "native", "rc": 1, "seconds": 12, "log": str(log_bld)}],
            "d9": [],
            "suites": [
                {"suite": "pass_one", "verdict": "pass", "rc": 0},
                {"suite": "twocard", "verdict": "refused", "rc": 3, "log": str(log_ref)},
                {"suite": "k2", "verdict": "fail", "rc": 1, "failures": 0, "errors": 1, "log": str(log_oom)},
                {"suite": "cap", "verdict": "fail", "rc": 1, "failures": 0, "errors": 1, "log": str(log_cap)},
                {"suite": "p3b", "verdict": "timeout", "rc": 124, "seconds": 900, "log": str(log_to)},
                {"suite": "graph", "verdict": "fail", "rc": 1, "failures": 1, "errors": 1, "log": str(log_mix)},
                {"suite": "k10", "verdict": "fail", "rc": 1, "failures": 1, "errors": 0, "log": str(log_reg)},
            ],
            "counts": {"pass": 1, "fail": 4, "refused": 1, "timeout": 1, "builds_failed": 1, "environment": 2},
        }
        sjson = tmp / "2026-12-04.json"
        sjson.write_text(json.dumps(summary), encoding="utf-8")

        fake_cere = tmp / "ai-cere-empty"
        fake_cere.mkdir()
        rec = run_triage(
            nightly_json_path=sjson,
            report_path=tmp / "CERE_NIGHTLY_TRIAGE_REPORT.md",
            jsonl_path=tmp / "cere_nightly_triage.jsonl",
            ai_cere_dir=fake_cere,
            check_math_proofs=True,
            now_et="2026-12-04T05:30:00-05:00",
            write_outputs=True,
        )
        bc = rec["bucket_counts"]
        assert bc[BUCKET_ENV_OR_LOCK_REFUSED] == 3, bc
        assert bc[BUCKET_TIMEOUT] == 1, bc
        assert bc[BUCKET_BUILD_FAILURE] == 1, bc
        assert bc[BUCKET_REAL_CODE_REGRESSION] == 2, bc

        # High-priority regression tickets ONLY for genuine real_code_regression (graph + k10)
        ticket_names = {t["name"] for t in rec["regression_tickets"]}
        assert ticket_names == {"graph", "k10"}, ticket_names
        assert rec["cere_math_proofs"]["status"] == "ready_pending_m1"

        # Verify cere-math hook invokes `verify-all --models-dir ... --json` once crate directory exists
        (fake_cere / "crates" / "cere-math").mkdir(parents=True)
        (fake_cere / "executor" / "models").mkdir(parents=True)
        seen_cmds: list[list[str]] = []

        def fake_math_exec(cmd: list[str], timeout_s: int) -> dict[str, Any]:
            seen_cmds.append(cmd)
            return {
                "ok": True,
                "returncode": 0,
                "stdout": json.dumps(
                    {
                        "all_pass": True,
                        "s2a_all_pass": True,
                        "models": [
                            {"model_id": "inkling-2-mini", "graph_id": "sha256:dde697b4", "ok": True},
                            {"model_id": "dice-8b", "graph_id": "sha256:d5943aae", "ok": True},
                        ],
                    }
                ),
                "stderr": "",
            }

        m_res = check_cere_math_proofs(fake_cere, executor=fake_math_exec)
        assert m_res["status"] == "pass", m_res
        assert m_res["verified_model_count"] == 2, m_res
        assert m_res["graph_ids"] == ["sha256:dde697b4", "sha256:d5943aae"], m_res
        assert m_res["s2a_all_pass"] is True
        assert "verify-all" in seen_cmds[0] and "--models-dir" in seen_cmds[0] and "--json" in seen_cmds[0]

        # Verify fail-closed when exit != 0
        def fake_math_fail(cmd: list[str], timeout_s: int) -> dict[str, Any]:
            return {
                "ok": False,
                "returncode": 5,
                "stdout": json.dumps({"all_pass": False, "s2a_all_pass": False, "models": []}),
                "stderr": "gate_failed",
            }

        m_fail = check_cere_math_proofs(fake_cere, executor=fake_math_fail)
        assert m_fail["status"] == "fail", m_fail

        md = (tmp / "CERE_NIGHTLY_TRIAGE_REPORT.md").read_text(encoding="utf-8")
        assert "2026-12-04 05:30:00 EST" in md
        assert "AssertionError" in md
        assert "ready_pending_m1" in md

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "self_test": "PASS",
        "component": "cere_nightly_triage",
        "checks": [
            "bucket_env_or_lock_refused",
            "bucket_timeout",
            "bucket_build_failure",
            "bucket_real_code_regression_and_mixed_signal_promotion",
            "exact_offending_log_line_extraction",
            "high_priority_ticket_noise_suppression",
            "cere_math_proofs_hook_pending_and_present",
        ],
        "elapsed_ms": elapsed_ms,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="CERE Nightly GPU Triage Engine (Loop #6 — deterministic root-cause classification + cere-math proof hook)"
    )
    ap.add_argument("--self-test", action="store_true", help="Run fast in-process self-test.")
    ap.add_argument("--nightly-json", type=Path, default=None, help="Explicit path to YYYY-MM-DD.json (default: latest in --nightly-dir).")
    ap.add_argument("--nightly-dir", type=Path, default=DEFAULT_NIGHTLY_DIR)
    ap.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_PATH)
    ap.add_argument("--jsonl-out", type=Path, default=DEFAULT_JSONL_PATH)
    ap.add_argument("--ai-cere-dir", type=Path, default=DEFAULT_AI_CERE_DIR)
    ap.add_argument(
        "--check-cere-math-proofs",
        action="store_true",
        default=False,
        help="Check crates/cere-math in ai-cere (reports ready_pending_m1 until M1 lands; runs cere-math proof verify once present).",
    )
    ap.add_argument("--now-et", default=None)
    ap.add_argument("--no-write", action="store_true", default=False, help="Do not write report or JSONL outputs.")
    ap.add_argument("--json", action="store_true", default=False, help="Print full JSON triage record to stdout.")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
        return 0

    rec = run_triage(
        nightly_json_path=args.nightly_json,
        nightly_dir=args.nightly_dir,
        report_path=args.report_out,
        jsonl_path=args.jsonl_out,
        ai_cere_dir=args.ai_cere_dir,
        check_math_proofs=bool(args.check_cere_math_proofs),
        now_et=args.now_et,
        write_outputs=not bool(args.no_write),
    )

    if args.json:
        print(json.dumps(rec, indent=2, sort_keys=True))
    else:
        bc = rec["bucket_counts"]
        print(
            f"[cere_nightly_triage] date={rec['nightly_date']} et={rec['ts_et']} "
            f"non_pass={rec['raw_non_pass_count']} -> "
            f"real_code_regression={bc['real_code_regression']} "
            f"build_failure={bc['build_failure']} "
            f"timeout={bc['timeout']} "
            f"env_or_lock_refused={bc['env_or_lock_refused']} "
            f"(noise_eliminated={rec['alert_reduction_pct']}%)"
        )
        for t in rec["regression_tickets"]:
            print(f"  [P1 TICKET] {t['name']} ({t['sub_cause']}): {(t['offending_lines'] or ['—'])[-1]}")
        if rec.get("cere_math_proofs"):
            mp = rec["cere_math_proofs"]
            print(f"  [cere-math] status={mp['status']} ({mp['detail']})")
        if rec.get("report_path"):
            print(f"  report: {rec['report_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
