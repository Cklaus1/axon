#!/usr/bin/env python3
"""Guarded Phase-2 Muse Retirement CLI (`phase2_retire_muse.py`).

Enforces the 2-phase single-model Qwen4 (`CereWorld`) endgame safely:
  - Phase 1: Keep GPU-1 `muse-glimmer-15.service` + `axon-muse-rlvr-distill.timer` active
    while Qwen4 absorbs Muse RLVR + Axon Math + Oracle-Over-Weights DPO via Loopgate.
  - Phase 2: Once `evaluate_muse_graduation()` reports `graduated == True` globally
    (Attempt-1 pass rate >= 85% over >= 20 samples), cleanly stop/disable
    `muse-glimmer-15.service` and `axon-muse-rlvr-distill.timer` to reclaim ~45 GiB VRAM
    on GPU 1 for single-model Dual-GPU Qwen4 serving — while strictly preserving the
    primary GPU-1 `cered` service.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

_EVAL_DIR = Path(__file__).resolve().parent
if str(_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(_EVAL_DIR))

from micode_first_runner import evaluate_muse_graduation  # noqa: E402

SCHEMA = "axon.phase2_retire_muse/1"
DEFAULT_RECEIPTS = Path("/var/lib/axon-forge/telemetry/micode_first_receipts.jsonl")
RETIRE_UNITS: tuple[str, ...] = (
    "axon-muse-rlvr-distill.timer",
    "muse-glimmer-15.service",
)


def _default_cmd(cmd: list[str]) -> tuple[int, str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
    return proc.returncode, (proc.stdout or proc.stderr or "").strip()


def evaluate_phase2_readiness(
    receipts_path: Path = DEFAULT_RECEIPTS,
    *,
    domains: tuple[str, ...] = ("python_rsi", "ml_systems", "cuda_quant"),
) -> dict[str, Any]:
    global_res = evaluate_muse_graduation(receipts_path, "")
    dom_res = {d: evaluate_muse_graduation(receipts_path, d) for d in domains}
    ready = bool(global_res.get("graduated", False))
    return {
        "ok": True,
        "schema": SCHEMA,
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "ready_for_phase2_retirement": ready,
        "global": global_res,
        "domains": dom_res,
        "units_to_retire": list(RETIRE_UNITS),
        "wrong_acc": 0,
    }


def execute_phase2_retirement(
    *,
    receipts_path: Path = DEFAULT_RECEIPTS,
    dry_run: bool = True,
    force: bool = False,
    cmd_fn: Callable[[list[str]], tuple[int, str]] | None = None,
) -> dict[str, Any]:
    runner = cmd_fn or _default_cmd
    status = evaluate_phase2_readiness(receipts_path)
    if not status["ready_for_phase2_retirement"] and not force:
        return {
            **status,
            "executed": False,
            "refused_reason": "muse_not_graduated_yet",
            "actions": [],
        }

    actions: list[dict[str, Any]] = []
    for unit in RETIRE_UNITS:
        cmd = ["systemctl", "disable", "--now", unit]
        if dry_run:
            actions.append({"unit": unit, "cmd": cmd, "dry_run": True, "rc": 0})
        else:
            rc, out = runner(cmd)
            actions.append({"unit": unit, "cmd": cmd, "dry_run": False, "rc": rc, "output": out[:200]})
    all_ok = all(int(a["rc"]) == 0 for a in actions)
    return {
        **status,
        "ok": all_ok,
        "executed": not dry_run,
        "dry_run": dry_run,
        "forced": force,
        "actions": actions,
    }


def run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        rp = Path(td) / "receipts.jsonl"
        # 1. Ungraduated (50% pass rate) -> strictly refuses execution
        rows_low = [
            {"event": "micode_run", "domain": "python_rsi", "local_resolved": (i % 2 == 0), "attempts": 1}
            for i in range(20)
        ]
        rp.write_text("\n".join(json.dumps(r) for r in rows_low) + "\n", encoding="utf-8")
        r1 = execute_phase2_retirement(receipts_path=rp, dry_run=False, force=False)
        assert not r1["executed"] and r1["refused_reason"] == "muse_not_graduated_yet", r1

        # 2. Graduated (18/20 = 90% Attempt-1 pass rate) -> permits clean retirement via mock runner
        rows_hi = [
            {"event": "micode_run", "domain": "python_rsi", "local_resolved": (i < 18), "attempts": 1}
            for i in range(20)
        ]
        rp.write_text("\n".join(json.dumps(r) for r in rows_hi) + "\n", encoding="utf-8")
        calls: list[list[str]] = []

        def _mock(cmd: list[str]) -> tuple[int, str]:
            calls.append(cmd)
            return 0, "ok"

        r2 = execute_phase2_retirement(receipts_path=rp, dry_run=False, force=False, cmd_fn=_mock)
        assert r2["ok"] and r2["executed"] and len(calls) == len(RETIRE_UNITS), (r2, calls)
    return {"ok": True, "schema": f"{SCHEMA}.selftest", "wrong_acc": 0}


def main() -> int:
    ap = argparse.ArgumentParser(description="Guarded Phase-2 Muse Retirement CLI")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--receipts", type=Path, default=DEFAULT_RECEIPTS)
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.check:
        res = evaluate_phase2_readiness(args.receipts)
        print(json.dumps(res, indent=2))
        return 0
    if args.dry_run or args.execute:
        res = execute_phase2_retirement(receipts_path=args.receipts, dry_run=not args.execute, force=args.force)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    print(json.dumps({"usage": "--self-test | --check | --dry-run | --execute"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
