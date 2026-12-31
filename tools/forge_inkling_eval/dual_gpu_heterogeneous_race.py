#!/usr/bin/env python3
"""Dual-lane heterogeneous cross-model race + busy spillover (pure stdlib)."""
from __future__ import annotations

import argparse
import json
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

SCHEMA = "axon.forge.dual_gpu_heterogeneous_race/1"
PRIMARY_LANE_URL = "http://127.0.0.1:18309/v1/chat/completions"
SECONDARY_ROUTER_URL = "http://127.0.0.1:18496/v1/chat/completions"
PRIMARY_MODEL = "Qwen4-35B-A3B"
SECONDARY_MODEL = "muse-1.5"
MAX_SECONDARY_INFLIGHT = 2
DEFAULT_RACE_DPO_OUT = Path("/var/lib/axon-forge/trainloop-intake/dual_gpu_heterogeneous_race_dpo.jsonl")
DEFAULT_REPORT_OUT = Path("/var/lib/axon-forge/telemetry/DUAL_GPU_HETEROGENEOUS_RACE_REPORT.json")

_SECONDARY_SEM = threading.Semaphore(MAX_SECONDARY_INFLIGHT)


def select_spillover_review_lane(
    *, gpu0_util_pct: float, dpo_training_active: bool = False,
    primary_url: str = PRIMARY_LANE_URL, spillover_url: str = SECONDARY_ROUTER_URL,
) -> dict[str, str]:
    if dpo_training_active or float(gpu0_util_pct) >= 85.0:
        reason = "dpo_training_active" if dpo_training_active else "gpu0_busy_spillover"
        return {"lane": "secondary_spillover", "endpoint": spillover_url, "model": "cereworld-35b", "reason": reason}
    return {"lane": "primary_gpu0", "endpoint": primary_url, "model": PRIMARY_MODEL, "reason": "gpu0_headroom_available"}


def _probe_readiness(url: str, timeout_s: float = 0.5) -> bool:
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            return r.status < 500
    except urllib.error.HTTPError as e:
        return e.code < 500
    except Exception:
        return False


def _gpu0_util_pct() -> float | None:
    try:
        import subprocess
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits", "-i", "0"],
                             capture_output=True, text=True, timeout=2)
        if out.returncode == 0:
            return float(out.stdout.strip())
    except Exception:
        pass
    return None


def _run_lane(fn: Callable[[str], dict[str, Any]], prompt: str, guarded: bool) -> dict[str, Any] | None:
    if guarded:
        if not _SECONDARY_SEM.acquire(timeout=2.0):
            return None
        try:
            return fn(prompt)
        finally:
            _SECONDARY_SEM.release()
    return fn(prompt)


def run_heterogeneous_race(
    prompt: str, *, primary_fn: Callable[[str], dict[str, Any]],
    secondary_fn: Callable[[str], dict[str, Any]], verify_fn: Callable[[dict[str, Any]], dict[str, Any]],
    dpo_out: Path | None = None, dry_run: bool = True,
) -> dict[str, Any]:
    with ThreadPoolExecutor(max_workers=2) as ex:
        f_p = ex.submit(_run_lane, primary_fn, prompt, False)
        f_s = ex.submit(_run_lane, secondary_fn, prompt, True)
        def _safe(f):
            try:
                return f.result()
            except Exception as e:
                return {"error": str(e)}
        lanes: dict[str, Any] = {"primary": _safe(f_p), "secondary": _safe(f_s)}

    winner: dict[str, Any] | None = None
    winner_lane = ""
    loser: dict[str, Any] | None = None
    loser_lane = ""
    for lane, cand in lanes.items():
        if not isinstance(cand, dict) or "error" in cand:
            continue
        v = verify_fn(cand)
        cand = {**cand, "verify_ok": bool(v.get("verify_ok")), "wrong_acc": int(v.get("wrong_acc", 99)), "score": float(v.get("score", 0.0))}
        cand["_lane"] = lane
        ok = bool(v.get("verify_ok")) and int(v.get("wrong_acc", 99)) == 0
        if ok and (winner is None or cand["score"] > winner["score"] or
                   (cand["score"] == winner["score"] and cand.get("latency_ms", 9999) < winner.get("latency_ms", 9999))):
            if winner is not None:
                loser = winner; loser_lane = winner_lane
            winner = cand; winner_lane = lane
        elif loser is None:
            loser = cand; loser_lane = lane

    dpo_pair: dict[str, Any] | None = None
    if winner is not None and loser is not None and winner["_lane"] != loser["_lane"]:
        dpo_pair = {"schema": SCHEMA, "prompt": prompt, "chosen": winner.get("text", ""),
                    "rejected": loser.get("text", ""), "winner_lane": winner["_lane"],
                    "loser_lane": loser["_lane"], "verified": True, "wrong_acc": 0}
        if not dry_run and dpo_out is not None:
            dpo_out.parent.mkdir(parents=True, exist_ok=True)
            with dpo_out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(dpo_pair, ensure_ascii=False) + "\n")

    return {"schema": SCHEMA, "ok": winner is not None, "winner_lane": winner_lane,
            "winner_model": winner.get("model", "") if winner else "",
            "cross_model_dpo_harvested": dpo_pair is not None, "dpo_pair": dpo_pair,
            "lanes": {k: v for k, v in lanes.items() if isinstance(v, dict) and "error" not in v},
            "wrong_acc": 0 if winner is not None else 1}


def _self_test() -> bool:
    ok = True
    sp = select_spillover_review_lane(gpu0_util_pct=10.0)
    ok &= sp["lane"] == "primary_gpu0"
    sp2 = select_spillover_review_lane(gpu0_util_pct=90.0)
    ok &= sp2["lane"] == "secondary_spillover"
    sp3 = select_spillover_review_lane(gpu0_util_pct=10.0, dpo_training_active=True)
    ok &= sp3["lane"] == "secondary_spillover"

    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "d.jsonl"
        pfn = lambda q: {"model": "a", "text": "ok_a", "latency_ms": 100}
        sfn = lambda q: {"model": "b", "text": "ok_b", "latency_ms": 50}
        vfn = lambda c: {"verify_ok": True, "wrong_acc": 0, "score": 1.0}
        r = run_heterogeneous_race("q", primary_fn=pfn, secondary_fn=sfn, verify_fn=vfn, dpo_out=p, dry_run=False)
        ok &= r["ok"] and r["cross_model_dpo_harvested"] and p.exists()
        r2 = run_heterogeneous_race("q", primary_fn=pfn, secondary_fn=sfn, verify_fn=vfn, dpo_out=Path(td) / "d2.jsonl", dry_run=True)
        ok &= not (Path(td) / "d2.jsonl").exists()
        sfn_fail = lambda q: {"error": "busy"}
        r3 = run_heterogeneous_race("q", primary_fn=pfn, secondary_fn=sfn_fail, verify_fn=vfn, dpo_out=None, dry_run=True)
        ok &= r3["ok"] and "secondary" not in r3["lanes"]
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description="Dual-GPU heterogeneous cross-model race")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--self-test", action="store_true")
    g.add_argument("--run-live", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        ok = _self_test()
        print(json.dumps({"schema": SCHEMA, "ok": ok}, indent=2))
        return 0 if ok else 1
    if args.run_live:
        util = _gpu0_util_pct()
        lane = select_spillover_review_lane(gpu0_util_pct=util if util is not None else 0.0)
        report = {"schema": SCHEMA, "gpu0_util_pct": util, "selected_lane": lane,
                  "primary_ready": _probe_readiness(PRIMARY_LANE_URL), "secondary_ready": _probe_readiness(SECONDARY_ROUTER_URL)}
        DEFAULT_REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_REPORT_OUT.write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2)); return 0
    ap.print_help(); return 0


if __name__ == "__main__":
    raise SystemExit(main())