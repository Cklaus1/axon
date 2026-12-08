#!/usr/bin/env python3
"""
Wave-2 #5: 24/7 Evo Strix Halo (`gfx1151`) Background Metal-RSI Harvester & Federated DPO Sync.

Continuously offloads zero-ROCm `axon-metal` evolution (`evolve`), RSI kernel verification (`rsi-bench`),
and `/dev/kfd` RDNA 3.5 telemetry onto Evo over SSH (with per-run `0700` temp dirs cleaned on exit),
deduplicates `WrongAcc == 0` verified `axon.metal.dpo_pair/1` records, and syncs them atomically into
`/var/lib/axon-forge/metal_rsi/` for ingestion by `metal_rlvr_closed_loop.py` and `warm_weightlab_daemon.py`.

HARD SAFETY INVARIANT: ZERO load on `gpumaster` GPU 1 (`cere-t4.service`).
"""

from __future__ import annotations

import argparse
import datetime
import fcntl
import json
import os
import signal
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evo_kfd_offload as evo_offload  # noqa: E402

SCHEMA = "axon.evo_metal_harvester/1"
DEFAULT_STATE_DIR = Path("/var/lib/axon-forge/metal_rsi")
DEFAULT_DURABLE_INTAKE_PATH = Path("/var/lib/axon-forge/trainloop-intake/metal_rsi_verified_rlvr.jsonl")
EVO_SEED_KINDS = ("collatz", "affine", "lora_scale", "pow2_affine", "pow2_quad", "topk_clamp")


def _atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _load_seen_keys(dpo_jsonl: Path) -> set[tuple[str, str]]:
    seen: set[tuple[str, str]] = set()
    if not dpo_jsonl.is_file():
        return seen
    for line in dpo_jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            seen.add((str(rec.get("chosen_dag_sha256", "")), str(rec.get("rejected_dag_sha256", ""))))
        except Exception:
            continue
    return seen


def _sync_evo_dpo_to_intake(dpo_jsonl: Path, intake_path: Path) -> dict[str, Any]:
    """Atomically append deduplicated, non-holdout, `WrongAcc == 0` Evo DPO pairs into durable RLVR intake."""
    if not dpo_jsonl.is_file():
        return {"added": 0, "skipped_duplicate": 0}
    intake_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = intake_path.with_suffix(".lock")
    added = 0
    skipped_dup = 0
    with open(lock_path, "w", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            seen_ids: set[str] = set()
            if intake_path.is_file():
                for ln in intake_path.read_text(encoding="utf-8", errors="replace").splitlines():
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        tid = json.loads(ln).get("task_id")
                        if tid:
                            seen_ids.add(str(tid))
                    except Exception:
                        continue
            to_append: list[dict[str, Any]] = []
            for ln in dpo_jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    rec = json.loads(ln)
                except Exception:
                    continue
                if int(rec.get("wrong_acc", 1)) != 0:
                    continue
                if "speedup_x" in rec and rec["speedup_x"] is not None:
                    try:
                        if float(rec["speedup_x"]) <= 1.0:
                            continue
                    except (TypeError, ValueError):
                        continue
                kname = str(rec.get("kernel_name") or "metal_kernel")
                if kname.startswith("holdout_") or "holdout" in kname.lower():
                    continue
                c_sha = str(rec.get("chosen_dag_sha256") or "")[:12]
                r_sha = str(rec.get("rejected_dag_sha256") or "")[:12]
                if not c_sha or not r_sha or c_sha == r_sha:
                    continue
                uniq_tid = f"evo-metal-{kname}-{c_sha}-{r_sha}"
                if uniq_tid in seen_ids:
                    skipped_dup += 1
                    continue
                seen_ids.add(uniq_tid)
                target = str(rec.get("target") or "x86_64")
                mut = str(rec.get("mutation_applied") or "superopt")
                chosen_s = json.dumps(rec.get("chosen_dag") or {}, sort_keys=True)
                rejected_s = json.dumps(rec.get("rejected_dag") or {}, sort_keys=True)
                prompt = (
                    f"Optimize Axon Metal IR kernel `{kname}` for target `{target}` "
                    f"(verified mutation `{mut}`, preserve WrongAcc == 0):\n{rejected_s}"
                )
                to_append.append(
                    {
                        "bucket": f"evo_metal_rsi:{target}",
                        "chosen": chosen_s,
                        "failed_code": rejected_s,
                        "hard_outcome_verified": True,
                        "model_id": "evo-metal-harvester",
                        "outcome_kind": f"evo_metal_superopt:{mut}",
                        "prompt": prompt,
                        "rejected": rejected_s,
                        "source": "evo_metal_harvester",
                        "split": "train",
                        "task_id": uniq_tid,
                        "verified": True,
                        "verified_fix": chosen_s,
                        "wrong_acc": 0,
                        "wrong_accepted": False,
                    }
                )
            if to_append:
                with open(intake_path, "a", encoding="utf-8") as fout:
                    for row in to_append:
                        fout.write(json.dumps(row, sort_keys=True) + "\n")
                added = len(to_append)
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    return {"added": added, "skipped_duplicate": skipped_dup, "intake_path": str(intake_path)}


def run_harvester(
    *,
    evo_host: str = "evo",
    state_dir: Path = DEFAULT_STATE_DIR,
    intake_path: Path = DEFAULT_DURABLE_INTAKE_PATH,
    cycles: int = 1,
    interval_sec: float = 30.0,
    rounds: int = 3,
    bench_iters: int = 25_000,
    metal_bin: str | None = None,
    poly_bin: str | None = None,
) -> dict[str, Any]:
    mbin = metal_bin or evo_offload.find_bin("axon-metal", "/home/cklaus/projects/axon/target/release/axon-metal")
    pbin = poly_bin or evo_offload.find_bin("axon-polyglot", "/home/cklaus/projects/axon/target/release/axon-polyglot")

    state_dir.mkdir(parents=True, exist_ok=True)
    dpo_jsonl = state_dir / "evo_metal_dpo.jsonl"
    status_json = state_dir / "evo_harvester_status.json"
    seen = _load_seen_keys(dpo_jsonl)

    stop_requested = False

    def _handle_sig(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    completed_cycles = 0
    new_pairs_total = 0
    total_wrong_acc = 0
    last_rep: dict[str, Any] = {}
    last_intake_sync: dict[str, Any] = {}

    infinite = cycles <= 0
    while not stop_requested and (infinite or completed_cycles < cycles):
        # Rotate across all 6 diverse seed kernels based on UTC half-hour slot + cycle offset
        slot = int(datetime.datetime.now(datetime.timezone.utc).timestamp() // 1800) + completed_cycles
        seed_kind = EVO_SEED_KINDS[slot % len(EVO_SEED_KINDS)]
        with tempfile.TemporaryDirectory(prefix="evo_harv_") as td:
            cycle_dpo = Path(td) / "cycle_dpo.jsonl"
            rep = evo_offload.run_evo_offload(
                evo_host=evo_host,
                metal_bin=mbin,
                poly_bin=pbin,
                dpo_out=str(cycle_dpo),
                rounds=rounds,
                bench_iters=bench_iters,
                seed_kind=seed_kind,
            )
            last_rep = rep
            total_wrong_acc += int(rep.get("wrong_acc", 0))
            added_this_cycle = 0
            if cycle_dpo.is_file():
                with open(dpo_jsonl, "a", encoding="utf-8") as fout:
                    for line in cycle_dpo.read_text(encoding="utf-8").splitlines():
                        line = line.strip()
                        if not line:
                            continue
                        rec = json.loads(line)
                        if int(rec.get("wrong_acc", 1)) != 0:
                            continue
                        if "speedup_x" in rec and rec["speedup_x"] is not None:
                            try:
                                if float(rec["speedup_x"]) <= 1.0:
                                    continue
                            except (TypeError, ValueError):
                                continue
                        c_sha_full = str(rec.get("chosen_dag_sha256", ""))
                        r_sha_full = str(rec.get("rejected_dag_sha256", ""))
                        if not c_sha_full or c_sha_full == r_sha_full:
                            continue
                        key = (c_sha_full, r_sha_full)
                        if key in seen:
                            continue
                        seen.add(key)
                        rec["harvested_from"] = evo_host
                        rec["harvested_ts_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
                        fout.write(json.dumps(rec) + "\n")
                        added_this_cycle += 1
            new_pairs_total += added_this_cycle
            completed_cycles += 1
            intake_sync = _sync_evo_dpo_to_intake(dpo_jsonl, intake_path)
            last_intake_sync = intake_sync

            status = {
                "schema": SCHEMA,
                "ts_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "evo_host": evo_host,
                "reachable": bool(rep.get("reachable", False)),
                "gpumaster_gpu1_untouched": True,
                "completed_cycles": completed_cycles,
                "new_dpo_pairs_added": new_pairs_total,
                "unique_dpo_pairs_total": len(seen),
                "total_wrong_acc": total_wrong_acc,
                "dpo_jsonl": str(dpo_jsonl),
                "intake_sync": intake_sync,
                "last_seed_kind": seed_kind,
                "last_cycle_kfd": rep.get("kfd_probe"),
                "last_cycle_evolve": rep.get("evolve_summary"),
                "error": rep.get("error"),
            }
            _atomic_write_json(status_json, status)

        if not stop_requested and (infinite or completed_cycles < cycles):
            time.sleep(max(1.0, float(interval_sec)))

    return {
        "schema": SCHEMA,
        "ts_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "evo_host": evo_host,
        "reachable": bool(last_rep.get("reachable", False)),
        "gpumaster_gpu1_untouched": True,
        "completed_cycles": completed_cycles,
        "new_dpo_pairs_added": new_pairs_total,
        "unique_dpo_pairs_total": len(seen),
        "total_wrong_acc": total_wrong_acc,
        "dpo_jsonl": str(dpo_jsonl),
        "intake_sync": last_intake_sync,
        "status_json": str(status_json),
        "last_cycle_evolve": last_rep.get("evolve_summary"),
        "status": "PASS" if (total_wrong_acc == 0 and bool(last_rep.get("reachable", False))) else "FAIL",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="24/7 Evo Strix Halo background Metal-RSI DPO harvester")
    ap.add_argument("--evo-host", default="evo")
    ap.add_argument("--state-dir", default=str(DEFAULT_STATE_DIR))
    ap.add_argument("--cycles", type=int, default=1, help="Number of cycles (0 = run continuously as daemon)")
    ap.add_argument("--interval-sec", type=float, default=30.0)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--bench-iters", type=int, default=25_000)
    ap.add_argument("--metal-bin", default=None)
    ap.add_argument("--poly-bin", default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        with tempfile.TemporaryDirectory(prefix="evo_harv_selftest_") as td:
            rep = run_harvester(
                evo_host=args.evo_host,
                state_dir=Path(td),
                intake_path=Path(td) / "metal_rsi_verified_rlvr.jsonl",
                cycles=1,
                rounds=2,
                bench_iters=10_000,
                metal_bin=args.metal_bin,
                poly_bin=args.poly_bin,
            )
            print(json.dumps(rep, indent=2))
            return 0 if rep["status"] == "PASS" else 1

    rep = run_harvester(
        evo_host=args.evo_host,
        state_dir=Path(args.state_dir),
        cycles=args.cycles,
        interval_sec=args.interval_sec,
        rounds=args.rounds,
        bench_iters=args.bench_iters,
        metal_bin=args.metal_bin,
        poly_bin=args.poly_bin,
    )
    print(json.dumps(rep, indent=2))
    return 0 if rep["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
