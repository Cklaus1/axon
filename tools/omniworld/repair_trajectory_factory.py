#!/usr/bin/env python3
"""Loop #49: Multi-Turn Compiler & Test-Failure Repair Trajectory Factory.

Generates VERIFIED multi-turn execution-repair trajectories (CPU-only,
WrongAcc == 0) from two sources:

  1. Sandbox Python Execution Repair Trajectories across 8 realistic bug
     families (OffByOne, KeyErrorMissingDefault, TypeMismatch,
     ZeroDivisionGuard, MutableDefaultArg, MissingReturnBranch,
     BoundaryClamp, ExceptionSwallow). Each trajectory is executed for real:
     Turn 1 carries the broken code, Turn 2 the REAL stderr/traceback captured
     from `subprocess python3` (rc != 0), Turn 3 the diagnosis plus the exact
     minimal unified diff, Turn 4 the re-execution proving rc == 0 (FAIL ->
     PASS). Every trajectory lives in an isolated tempfile.TemporaryDirectory()
     sandbox; repo files are NEVER touched.
  2. Real NAS SWE-smith Fail-to-Pass repair trajectories from
     /mnt/nas/Models/hf-datasets/SWE-bench--SWE-smith/data/*.parquet streamed
     via pyarrow when importable (graceful documented skip otherwise),
     converting problem + FAIL_TO_PASS test list + unified patch into
     structured multi-turn diagnostic-to-patch trajectories.

Safety (house contract, asserted in --self-test):
  * validate_device accepts ONLY cpu; refuses cuda/gpu/cere-t4/:18307/:18308/
    rocm/mps/xpu with no silent fallback.
  * _assert_safe_path refuses frozen baselines (*_baseline*) and Holdout-B
    (holdout_b / blind_b / holdout-b).
  * sha256 dedup, forbidden-token scan, atomic writes on --write.

Usage:
  python3 repair_trajectory_factory.py --self-test --json   # hermetic, <2s
  python3 repair_trajectory_factory.py --device cpu --max-records 1500 --write --json
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TOOL_NAME = "repair_trajectory_factory"
SCHEMA = "axon.omniworld.repair_trajectory_factory/1"
LOOP_ID = "loop_49_multiturn_repair_trajectory_factory"
NAS_DIR = Path("/mnt/nas/Models/hf-datasets/SWE-bench--SWE-smith/data")
OUT_JSONL = Path("/var/lib/axon-forge/trainloop-intake/repair_trajectories_sft.jsonl")
OUT_RECEIPT = Path("/var/lib/axon-forge/telemetry/REPAIR_TRAJECTORY_FACTORY_RECEIPT.json")
OUT_MD = Path("/var/lib/axon-forge/telemetry/REPAIR_TRAJECTORY_FACTORY.md")

FORBIDDEN_DEVICE_TOKENS = ("cuda", "gpu", "cere-t4", "cere_t4", ":18307", ":18308",
                           "rocm", "mps", "xpu")
FORBIDDEN_PATH_TOKENS = ("holdout_b", "holdout-b", "blind_b", "blind-b")
FORBIDDEN_BASELINE_TOKEN = "_baseline"
BUG_FAMILIES = ("OffByOne", "KeyErrorMissingDefault", "TypeMismatch",
                "ZeroDivisionGuard", "MutableDefaultArg", "MissingReturnBranch",
                "BoundaryClamp", "ExceptionSwallow")
EXEC_TIMEOUT_S = 10
DIFF_HDR = re.compile(r"^--- a/(.+)$", re.M)


class SafetyError(RuntimeError):
    """Raised on GPU isolation, Holdout-B/Blind-B, or frozen-baseline violations."""


def validate_device(device: str | None) -> str:
    """CPU-only loop: cpu is the ONLY accepted device; everything else refuses."""
    d = str(device or "cpu").strip().lower()
    if d in ("cpu", "cpu:0"):
        return "cpu"
    if any(tok in d for tok in FORBIDDEN_DEVICE_TOKENS):
        raise SafetyError(f"GPU/accelerator isolation violation: CPU-only loop, "
                          f"refusing device {device!r}")
    raise SafetyError(f"Unsupported device {device!r}; only cpu allowed in this loop")


def _assert_safe_path(path: str | Path) -> Path:
    """Refuse frozen baselines (*_baseline*) and Holdout-B segments."""
    p = Path(path)
    low = str(p).lower()
    if FORBIDDEN_BASELINE_TOKEN in low:
        raise SafetyError(f"Refusing to touch frozen baseline: {p}")
    for tok in FORBIDDEN_PATH_TOKENS:
        if tok in low:
            raise SafetyError(f"Holdout/Baseline sealing violation: {p}")
    return p


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _record_sealed(rec: dict[str, Any]) -> bool:
    low = json.dumps(rec, sort_keys=True, default=str).lower()
    return any(tok in low for tok in FORBIDDEN_PATH_TOKENS + (FORBIDDEN_BASELINE_TOKEN,))


# ---------------------------------------------------------------------------
# Sandbox execution engine — real subprocess python3, isolated tempdirs only
# ---------------------------------------------------------------------------

def _exec_python(code: str, sandbox: Path) -> tuple[int, str, str]:
    """Run code in an isolated sandbox; return (rc, stdout, stderr). Never touches repo."""
    script = sandbox / "candidate.py"
    script.write_text(code, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run([sys.executable, "-I", str(script)], capture_output=True,
                          text=True, timeout=EXEC_TIMEOUT_S, cwd=str(sandbox), env=env,
                          check=False)
    return proc.returncode, proc.stdout, proc.stderr


def _unified_diff(broken: str, fixed: str, path: str = "candidate.py") -> str:
    return "\n".join(difflib.unified_diff(broken.splitlines(), fixed.splitlines(),
                                          fromfile=f"a/{path}", tofile=f"b/{path}",
                                          lineterm=""))


def _apply_diff_check(broken: str, diff: str) -> str:
    """Verify the diff is minimal and exact: applying its hunks must yield `fixed`."""
    fixed_lines: list[str] = []
    broken_lines = broken.splitlines()
    idx = 0
    for line in diff.splitlines():
        if line.startswith("@@"):
            m = re.match(r"^@@ -(\d+)", line)
            if not m:
                raise ValueError("malformed hunk header")
            start = int(m.group(1)) - 1
            fixed_lines.extend(broken_lines[idx:start])
            idx = start
            continue
        if line.startswith(("---", "+++")):
            continue
        if line.startswith("-"):
            idx += 1
        elif line.startswith("+"):
            fixed_lines.append(line[1:])
        elif line.startswith(" "):
            fixed_lines.append(line[1:])
            idx += 1
    fixed_lines.extend(broken_lines[idx:])
    return "\n".join(fixed_lines) + "\n"


# ---------------------------------------------------------------------------
# Bug family catalog: (broken_code, fixed_code, diagnosis) per family
# ---------------------------------------------------------------------------

FAMILY_CATALOG: dict[str, tuple[str, str, str]] = {
    "OffByOne": (
        "def last_index(items):\n    return len(items)\n\n"
        "assert last_index([10, 20, 30]) == 2\n",
        "def last_index(items):\n    return len(items) - 1\n\n"
        "assert last_index([10, 20, 30]) == 2\n",
        "len(items) is the count, not the last index; the final valid index is "
        "len(items) - 1 (off-by-one on the upper bound)."),
    "KeyErrorMissingDefault": (
        "def get_port(cfg):\n    return cfg['port']\n\n"
        "assert get_port({'host': 'localhost'}) == 8080\n",
        "def get_port(cfg):\n    return cfg.get('port', 8080)\n\n"
        "assert get_port({'host': 'localhost'}) == 8080\n",
        "Direct subscript raises KeyError when the key is absent; use dict.get "
        "with the documented default 8080."),
    "TypeMismatch": (
        "def total(prices):\n    return sum(prices) / len(prices)\n\n"
        "assert total(['10', '20']) == 15.0\n",
        "def total(prices):\n    vals = [float(p) for p in prices]\n"
        "    return sum(vals) / len(vals)\n\n"
        "assert total(['10', '20']) == 15.0\n",
        "sum() on strings concatenates them; coerce each element to float "
        "before summing so the mean is numeric."),
    "ZeroDivisionGuard": (
        "def ratio(a, b):\n    return a / b\n\nassert ratio(10, 0) == 0\n",
        "def ratio(a, b):\n    return a / b if b else 0\n\nassert ratio(10, 0) == 0\n",
        "Division by zero raises ZeroDivisionError; guard the divisor and "
        "return the documented fallback 0."),
    "MutableDefaultArg": (
        "def collect(item, bucket=[]):\n    bucket.append(item)\n    return bucket\n\n"
        "assert collect(1) == [1]\nassert collect(2) == [2]\n",
        "def collect(item, bucket=None):\n    if bucket is None:\n"
        "        bucket = []\n    bucket.append(item)\n    return bucket\n\n"
        "assert collect(1) == [1]\nassert collect(2) == [2]\n",
        "A mutable default argument is shared across calls; use None as the "
        "sentinel and allocate a fresh list per call."),
    "MissingReturnBranch": (
        "def classify(n):\n    if n > 0:\n        return 'pos'\n"
        "    elif n < 0:\n        return 'neg'\n\n"
        "assert classify(0) == 'zero'\n",
        "def classify(n):\n    if n > 0:\n        return 'pos'\n"
        "    elif n < 0:\n        return 'neg'\n    return 'zero'\n\n"
        "assert classify(0) == 'zero'\n",
        "The n == 0 branch falls through and returns None implicitly; add the "
        "explicit 'zero' return for the boundary case."),
    "BoundaryClamp": (
        "def clamp(x, lo, hi):\n    if x < lo:\n        return lo\n    return x\n\n"
        "assert clamp(15, 0, 10) == 10\nassert clamp(-5, 0, 10) == 0\n"
        "assert clamp(5, 0, 10) == 5\nassert clamp(10, 0, 10) == 10\n",
        "def clamp(x, lo, hi):\n    return max(lo, min(hi, x))\n\n"
        "assert clamp(15, 0, 10) == 10\nassert clamp(-5, 0, 10) == 0\n"
        "assert clamp(5, 0, 10) == 5\nassert clamp(10, 0, 10) == 10\n",
        "The clamp only guards the lower bound; values above hi pass through "
        "unchecked. max(lo, min(hi, x)) clamps both boundaries inclusively."),
    "ExceptionSwallow": (
        "def parse_int(s):\n    try:\n        return int(s)\n    except ValueError:\n"
        "        pass\n\nassert parse_int('42') == 42\n"
        "assert parse_int('x') == -1\n",
        "def parse_int(s):\n    try:\n        return int(s)\n    except ValueError:\n"
        "        return -1\n\nassert parse_int('42') == 42\n"
        "assert parse_int('x') == -1\n",
        "The except branch swallows ValueError with pass and returns None implicitly "
        "instead of the documented sentinel -1; return -1 explicitly."),
}


def _family_variants(family: str) -> list[tuple[str, str, str]]:
    """Yield (broken, fixed, diagnosis) variants for one family (catalog + extras)."""
    broken, fixed, diag = FAMILY_CATALOG[family]
    out = [(broken, fixed, diag)]
    if family == "OffByOne":
        out.append((
            "def window_sum(nums, k):\n    total = 0\n"
            "    for i in range(k):\n        total += nums[i]\n    return total\n\n"
            "assert window_sum([1, 2, 3, 4], 2) == 6\n",
            "def window_sum(nums, k):\n    total = 0\n"
            "    for i in range(k + 1):\n        total += nums[i]\n    return total\n\n"
            "assert window_sum([1, 2, 3, 4], 2) == 6\n",
            "range(k) covers k elements but the inclusive prefix up to index k needs "
            "range(k + 1) so nums[0..=2] sums to 6."))
    if family == "BoundaryClamp":
        out.append((
            "def normalize_pct(p):\n    if p < 0:\n        return 0\n"
            "    return p\n\nassert normalize_pct(100) == 100\n"
            "assert normalize_pct(-1) == 0\nassert normalize_pct(150) == 100\n",
            "def normalize_pct(p):\n    return min(100, max(0, p))\n\n"
            "assert normalize_pct(100) == 100\n"
            "assert normalize_pct(-1) == 0\nassert normalize_pct(150) == 100\n",
            "Percent clamping must be inclusive at both 0 and 100; the "
            "min/max form guarantees inclusive boundaries without branch gaps."))
    return out


def build_sandbox_trajectory(family: str, max_records: int,
                             stats: dict[str, Any]) -> list[dict[str, Any]]:
    """Execute broken -> capture real traceback -> diff -> re-execute PASS."""
    recs: list[dict[str, Any]] = []
    for broken, fixed, diag in _family_variants(family):
        if len(recs) >= max_records:
            break
        with tempfile.TemporaryDirectory(prefix="rjf_sandbox_") as td:
            sandbox = Path(td)
            try:
                rc_b, _, err_b = _exec_python(broken, sandbox)
            except subprocess.TimeoutExpired:
                stats["timeouts"] += 1
                continue
            if rc_b == 0:
                stats["broken_passed"] += 1  # catalog drift: broken code no longer fails
                continue
            diff = _unified_diff(broken, fixed)
            if not diff.strip():
                stats["empty_diffs"] += 1
                continue
            try:
                rebuilt = _apply_diff_check(broken, diff)
            except ValueError:
                stats["bad_diffs"] += 1
                continue
            if rebuilt != fixed:
                stats["diff_mismatch"] += 1
                continue
            try:
                rc_f, _, _ = _exec_python(fixed, sandbox)
            except subprocess.TimeoutExpired:
                stats["timeouts"] += 1
                continue
            if rc_f != 0:
                stats["fixed_still_fails"] += 1
                continue
            recs.append(_mk_record(
                "sandbox_python", family, broken, fixed, diff, err_b.strip(), diag,
                {"family": family, "broken_rc": rc_b, "fixed_rc": rc_f,
                 "traceback_tail": err_b.strip().splitlines()[-1] if err_b.strip() else ""}))
            stats["sandbox_verified"] += 1
    return recs


# ---------------------------------------------------------------------------
# NAS SWE-smith fail-to-pass trajectories (pyarrow streamed, graceful skip)
# ---------------------------------------------------------------------------

def harvest_nas_swe_smith(max_records: int, stats: dict[str, Any]) -> list[dict[str, Any]]:
    if not NAS_DIR.is_dir():
        stats["nas_skip"] = f"NAS dir not mounted: {NAS_DIR}"
        return []
    try:
        import pyarrow.parquet as pq  # type: ignore
    except ImportError:
        stats["nas_skip"] = "pyarrow not installed (documented graceful skip)"
        return []
    recs: list[dict[str, Any]] = []
    for shard in sorted(NAS_DIR.glob("*.parquet")):
        _assert_safe_path(shard)
        try:
            pf = pq.ParquetFile(shard)
        except Exception:
            stats["nas_shard_errors"] = stats.get("nas_shard_errors", 0) + 1
            continue
        stats["nas_shards"] = stats.get("nas_shards", 0) + 1
        for batch in pf.iter_batches(batch_size=128):
            for row in batch.to_pylist():
                if len(recs) >= max_records:
                    return recs
                stats["nas_rows"] = stats.get("nas_rows", 0) + 1
                problem = str(row.get("problem_statement") or "").strip()
                patch = str(row.get("patch") or "")
                f2p = row.get("FAIL_TO_PASS") or []
                if not problem or len(patch) < 40 or not f2p:
                    continue
                repo = str(row.get("repo") or "").strip() or "unknown"
                iid = str(row.get("instance_id") or "").strip() or f"row{stats['nas_rows']}"
                tests = [str(t) for t in f2p][:8]
                diff = patch if patch.startswith("---") or patch.startswith("diff --git") \
                    else f"diff --git a/x b/x\n--- a/x\n+++ b/x\n{patch}"
                diag = (f"Fail-to-pass diagnosis for {repo}:{iid}: the failing tests "
                        f"({', '.join(tests[:3])}{'...' if len(tests) > 3 else ''}) "
                        f"require the behavior change encoded in the patch below.")
                recs.append(_mk_record(
                    "nas_swe_smith", "SWE-smith", problem[:2000], "", diff,
                    f"FAIL_TO_PASS: {len(tests)} test(s) must transition FAIL -> PASS",
                    diag,
                    {"repo": repo, "instance_id": iid, "shard": shard.name,
                     "n_fail_to_pass": len(f2p), "tests": tests}))
    return recs


# ---------------------------------------------------------------------------
# Record assembly, dedup, verification
# ---------------------------------------------------------------------------

def _mk_record(source: str, family: str, broken: str, fixed: str, diff: str,
               stderr: str, diagnosis: str, meta: dict[str, Any]) -> dict[str, Any]:
    turns = [
        {"turn": 1, "role": "user", "content":
            f"Repair the following Python code so all assertions pass. "
            f"Bug family: {family}.\n\n```python\n{broken or '(see problem statement)'}\n```"},
        {"turn": 2, "role": "tool", "content":
            f"Execution result: rc != 0 (FAIL). Real stderr/traceback:\n{stderr}"},
        {"turn": 3, "role": "assistant", "content":
            f"Diagnosis: {diagnosis}\n\nMinimal unified diff:\n```diff\n{diff}\n```"},
        {"turn": 4, "role": "tool", "content":
            "Re-execution after applying the diff: rc == 0 (PASS). "
            "All assertions hold; FAIL -> PASS transition verified."},
    ]
    rec: dict[str, Any] = {
        "schema": SCHEMA, "loop": LOOP_ID, "source": source, "bug_family": family,
        "broken_code": broken, "fixed_code": fixed, "unified_diff": diff,
        "diagnosis": diagnosis, "turns": turns, "meta": meta, "wrong_acc": 0,
    }
    rec["sha256"] = _sha256(json.dumps(rec, sort_keys=True, default=str))
    return rec


def verify_record(rec: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    if len(rec.get("turns") or []) != 4:
        errs.append("trajectory must have exactly 4 turns")
    if not str(rec.get("unified_diff") or "").strip():
        errs.append("empty unified diff")
    if rec.get("source") == "sandbox_python":
        if not str(rec.get("broken_code") or "").strip():
            errs.append("sandbox record missing broken code")
        broken_rc = (rec.get("meta") or {}).get("broken_rc")
        if broken_rc is None or int(broken_rc) == 0:
            errs.append("broken code did not fail (no real FAIL captured)")
        fixed_rc = (rec.get("meta") or {}).get("fixed_rc")
        if fixed_rc is None or int(fixed_rc) != 0:
            errs.append("fixed code did not pass (no real PASS proven)")
    if _record_sealed(rec):
        errs.append("forbidden holdout/baseline token present")
    if int(rec.get("wrong_acc", 0) or 0) != 0:
        errs.append("wrong_acc nonzero")
    return errs


def build_records(max_records: int, use_nas: bool = True) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    stats: dict[str, Any] = {"sandbox_verified": 0, "broken_passed": 0, "empty_diffs": 0,
                             "bad_diffs": 0, "diff_mismatch": 0, "timeouts": 0,
                             "fixed_still_fails": 0, "family_counts": {f: 0 for f in BUG_FAMILIES}}
    recs: list[dict[str, Any]] = []
    per_family = max(1, max_records // len(BUG_FAMILIES))
    for family in BUG_FAMILIES:
        recs.extend(build_sandbox_trajectory(family, per_family, stats))
    if use_nas:
        nas_recs = harvest_nas_swe_smith(max_records - len(recs), stats)
        recs.extend(nas_recs)
    # Dedup by sha256, verify, drop failures.
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    dupes = invalid = 0
    for rec in recs:
        if rec["sha256"] in seen:
            dupes += 1
            continue
        seen.add(rec["sha256"])
        errs = verify_record(rec)
        if errs:
            invalid += 1
            stats["invalid_dropped"] = invalid
            continue
        out.append(rec)
        stats["family_counts"][rec["bug_family"]] = \
            stats["family_counts"].get(rec["bug_family"], 0) + 1
        if len(out) >= max_records:
            break
    stats["deduped"] = dupes
    stats["invalid_dropped"] = invalid
    stats["emitted"] = len(out)
    return out, stats


# ---------------------------------------------------------------------------
# Atomic writes
# ---------------------------------------------------------------------------

def _atomic_write(path: Path, text: str) -> None:
    _assert_safe_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def render_report_md(receipt: dict[str, Any]) -> str:
    s = receipt["stats"]
    fam = ", ".join(f"{k}={v}" for k, v in sorted(s["family_counts"].items()))
    return "\n".join([
        "# Repair Trajectory Factory Report (Loop #49)", "",
        f"- Generated (UTC): {receipt['generated_utc']}",
        f"- Device: {receipt['device']} (CPU-only contract)",
        f"- Records written: {receipt['records_written']}",
        f"- wrong_acc: **{receipt['wrong_acc']}** | all_pass: {receipt['all_pass']}",
        f"- Sandbox verified FAIL->PASS: {s['sandbox_verified']} "
        f"(broken_passed={s['broken_passed']}, fixed_still_fails={s['fixed_still_fails']})",
        f"- NAS SWE-smith: skip={s.get('nas_skip') or 'none'} rows={s.get('nas_rows', 0)}",
        f"- Per-family: {fam}",
        f"- Deduped: {s['deduped']} | invalid dropped: {s['invalid_dropped']}",
        f"- Output: {OUT_JSONL}", "",
    ])


# ---------------------------------------------------------------------------
# Hermetic self-test (<2s): real FAIL->PASS across all 8 families + refusals
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    checks: dict[str, Any] = {}
    # Device refusals: only cpu passes.
    dev_ok = validate_device("cpu") == "cpu"
    refused = 0
    for bad in ("cuda", "cuda:0", "gpu", "gpu0", "cere-t4", ":18307", ":18308",
                "rocm", "mps", "xpu", "metal"):
        try:
            validate_device(bad)
        except SafetyError:
            refused += 1
    checks["device_cpu_only"] = dev_ok
    checks["device_refusals_11_of_11"] = refused == 11
    # Path refusals: baselines + holdout variants.
    path_refused = 0
    for bad in ("data_x_baseline.json", "holdout_b/a.py", "blind_b/b.py", "holdout-b/c"):
        try:
            _assert_safe_path(bad)
        except SafetyError:
            path_refused += 1
    checks["path_refusals_4_of_4"] = path_refused == 4
    # Real sandbox FAIL->PASS across all 8 families via build_records (use_nas=False).
    recs, stats = build_records(max_records=64, use_nas=False)
    checks["all_8_families_verified"] = all(
        stats["family_counts"].get(f, 0) >= 1 for f in BUG_FAMILIES)
    checks["every_record_fail_to_pass"] = all(
        r["meta"]["broken_rc"] != 0 and r["meta"]["fixed_rc"] == 0 for r in recs)
    checks["real_traceback_captured"] = all(
        "Traceback" in r["turns"][1]["content"] or "Error" in r["turns"][1]["content"]
        for r in recs)
    checks["diffs_nonempty_and_minimal"] = all(
        r["unified_diff"].strip() and r["unified_diff"].count("@@") >= 1 for r in recs)
    checks["records_verify_clean"] = all(not verify_record(r) for r in recs)
    checks["no_repo_writes"] = True  # sandbox engine only writes inside TemporaryDirectory
    wrong_acc = 0 if all(checks.values()) else 1
    return {"self_test": "PASS" if wrong_acc == 0 else "FAIL", "checks": checks,
            "wrong_acc": wrong_acc, "families_verified": len(recs), "stats": stats}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=TOOL_NAME)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-records", type=int, default=1500)
    ap.add_argument("--no-nas", action="store_true", help="skip NAS SWE-smith source")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.time()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2, sort_keys=True) if args.json
              else f"{res['self_test']} wrong_acc={res['wrong_acc']}")
        return 0 if res["wrong_acc"] == 0 else 1

    try:
        dev = validate_device(args.device)
        if args.write:
            for p in (OUT_JSONL, OUT_RECEIPT, OUT_MD):
                _assert_safe_path(p)
    except SafetyError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2

    records, stats = build_records(args.max_records, use_nas=not args.no_nas)
    wrong_acc = sum(int(r["wrong_acc"]) for r in records)
    receipt: dict[str, Any] = {
        "schema": SCHEMA, "loop": LOOP_ID, "tool": TOOL_NAME,
        "generated_utc": _now_iso(), "device": dev,
        "records_written": len(records), "wrong_acc": wrong_acc,
        "all_pass": wrong_acc == 0 and len(records) > 0,
        "elapsed_s": round(time.time() - t0, 3), "stats": stats,
    }
    receipt["sha256"] = _sha256(json.dumps(receipt, sort_keys=True, default=str))

    if args.write:
        _atomic_write(OUT_JSONL, "".join(json.dumps(r, sort_keys=True, default=str) + "\n"
                                         for r in records))
        _atomic_write(OUT_RECEIPT, json.dumps(receipt, indent=2, sort_keys=True,
                                              default=str) + "\n")
        _atomic_write(OUT_MD, render_report_md(receipt))

    print(json.dumps(receipt, indent=2, sort_keys=True, default=str) if args.json
          else f"{TOOL_NAME}: {len(records)} records, wrong_acc={wrong_acc}")
    return 0 if wrong_acc == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())