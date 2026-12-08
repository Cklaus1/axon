#!/usr/bin/env python3
"""
Scheduled Axon Metal RSI Cycle & 24-72h Compounding Telemetry Tracker (`axon_metal_rsi_cycle.py`).

Designed for `axon-metal-rsi.timer` (hourly, Nice=15, CUDA_VISIBLE_DEVICES=0, ZERO GPU 1 load):
  1. Runs `metal_llm_selfplay.py --use-live-llm --live-gpu0` across train + held-out MetalGym v3 tasks.
  2. Runs `evolve_gpu0.py` (Blackwell GPU 0 `v4` SAXPY + fused RMSNorm + fused Softmax, `WrongAcc == 0`).
  3. Runs `metal_autopromote.py` (zero-LLVM x86_64 superopt + promotion receipt).
  4. Benchmarks real `axon_train_smallmodel.py` GPU 0 training step time (using live `@metal` RMSNorm).
  5. Atomically appends deduplicated, NON-HOLDOUT, `WrongAcc == 0` verified trajectories in the exact
     `trainloop_verified_trajectories.jsonl` schema into `/var/lib/axon-forge/trainloop-intake/` so
     `axon-on-policy-rlvr.timer` and `warm_weightlab_daemon` train on them automatically (strictly
     excluding `holdout_*` tasks to preserve zero holdout contamination!).
  6. Appends a timestamped compounding-gain snapshot to `/var/lib/axon-forge/metal_rsi/compounding_history.jsonl`.

HARD SAFETY INVARIANT: Strictly GPU 0 ONLY (`CUDA_VISIBLE_DEVICES=0`). GPU 1 (`cere-t4.service`) is NEVER touched.
"""

from __future__ import annotations

import argparse
import datetime
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evolve_gpu0  # noqa: E402
import metal_autopromote  # noqa: E402
import metal_llm_selfplay  # noqa: E402

SCHEMA = "axon.metal.rsi_cycle/1"
DEFAULT_STATE_DIR = Path("/var/lib/axon-forge/metal_rsi")
DEFAULT_INTAKE_PATH = Path("/var/lib/axon-forge/trainloop-intake/metal_rsi_verified_rlvr.jsonl")
DEFAULT_TORCH_VENV_PYTHON = Path("/home/cklaus/projects/aicoding/cere/wt/tmp/agent-lora/venv/bin/python")


def _atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _bench_smallmodel_gpu0_step(iters: int = 8) -> dict[str, Any]:
    """Measure real `axon_train_smallmodel.py` forward+backward step latency on GPU 0 via `@metal` RMSNorm."""
    if not DEFAULT_TORCH_VENV_PYTHON.is_file():
        return {"available": False, "error": "torch venv python not found"}
    code = (
        "import json, sys, time, torch\n"
        "sys.path.insert(0, '/home/cklaus/projects/axon/tools/forge_inkling_eval')\n"
        "import axon_train_smallmodel as sm\n"
        "cfg = sm.AxonSmallModelConfig(vocab_size=256, n_layer=4, n_head=4, n_embd=256, use_gated_deltanet=False, use_fp8_linear=False)\n"
        "mdl = sm.build_axon_smallmodel(cfg).to('cuda:0')\n"
        "opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3)\n"
        "x = torch.randint(0, 256, (8, 64), device='cuda:0')\n"
        "y = torch.randint(0, 256, (8, 64), device='cuda:0')\n"
        "for _ in range(2):\n"
        "    opt.zero_grad(set_to_none=True); _, l = mdl(x, targets=y); l.backward(); opt.step()\n"
        "torch.cuda.synchronize(0)\n"
        "t0 = time.perf_counter()\n"
        f"for _ in range({int(iters)}):\n"
        "    opt.zero_grad(set_to_none=True); _, l = mdl(x, targets=y); l.backward(); opt.step()\n"
        "torch.cuda.synchronize(0)\n"
        f"ms = ((time.perf_counter() - t0) * 1000.0) / {max(1, int(iters))}\n"
        "print(json.dumps({'available': True, 'step_ms': round(ms, 3), 'final_loss': round(float(l.item()), 4), 'finite': bool(torch.isfinite(l))}))\n"
    )
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0"
    p = subprocess.run(
        [str(DEFAULT_TORCH_VENV_PYTHON), "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )
    if p.returncode != 0:
        return {"available": False, "error": (p.stderr or p.stdout).strip()[-300:]}
    try:
        return json.loads(p.stdout.strip().splitlines()[-1])
    except Exception as e:
        return {"available": False, "error": str(e)}


def _merge_verified_into_intake(
    selfplay_traj_path: Path,
    intake_path: Path,
    cycle_id: str,
) -> dict[str, Any]:
    """Append deduplicated, NON-HOLDOUT, `WrongAcc == 0` trajectories into `trainloop_verified_trajectories.jsonl`."""
    if not selfplay_traj_path.is_file():
        return {"added": 0, "skipped_holdout": 0, "skipped_duplicate": 0}
    raw_lines = [ln.strip() for ln in selfplay_traj_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    intake_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = intake_path.with_suffix(".lock")

    added = 0
    skipped_holdout = 0
    skipped_dup = 0
    with open(lock_path, "w", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            seen_ids: set[str] = set()
            if intake_path.is_file():
                with open(intake_path, "r", encoding="utf-8", errors="replace") as fin:
                    for line in fin:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            rec = json.loads(line)
                            tid = rec.get("task_id")
                            if tid:
                                seen_ids.add(str(tid))
                        except Exception:
                            continue

            to_append: list[dict[str, Any]] = []
            for ln in raw_lines:
                rec = json.loads(ln)
                if int(rec.get("wrong_acc", 1)) != 0 or not rec.get("passed"):
                    continue
                task_name = str(rec.get("task_id", ""))
                # STRICT ANTI-CONTAMINATION GUARD: NEVER train on holdout_* tasks!
                if task_name.startswith("holdout_") or "holdout" in str(rec.get("episode_kind", "")):
                    skipped_holdout += 1
                    continue
                chosen = str(rec.get("chosen", ""))
                rejected = str(rec.get("rejected", ""))
                pair_hash = hashlib.sha256(f"{task_name}|{chosen}|{rejected}".encode("utf-8")).hexdigest()[:12]
                uniq_task_id = f"metal-{task_name}-{pair_hash}"
                if uniq_task_id in seen_ids:
                    skipped_dup += 1
                    continue
                seen_ids.add(uniq_task_id)
                to_append.append(
                    {
                        "bucket": f"metal_rsi:{rec.get('target', 'unknown')}",
                        "chosen": chosen,
                        "failed_code": rejected,
                        "hard_outcome_verified": True,
                        "model_id": "axon-metal-rsi",
                        "outcome_kind": "metal_v1_v15_repair_to_verified",
                        "prompt": str(rec.get("prompt", "")),
                        "rejected": rejected,
                        "source_session_id": f"metal-rsi-{cycle_id}",
                        "split": "train",
                        "task_id": uniq_task_id,
                        "verified": True,
                        "verified_fix": chosen,
                        "wrong_accepted": False,
                    }
                )

            if to_append:
                with open(intake_path, "a", encoding="utf-8") as fout:
                    for item in to_append:
                        fout.write(json.dumps(item) + "\n")
                added = len(to_append)
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    return {"added": added, "skipped_holdout": skipped_holdout, "skipped_duplicate": skipped_dup}


def _cere_nightly_gpu_active() -> bool:
    """Return True if `cere-nightly-gpu.service` is currently active/activating on GPU 0."""
    try:
        p = subprocess.run(
            ["systemctl", "is-active", "cere-nightly-gpu.service"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return p.stdout.strip() in ("active", "activating")
    except Exception:
        return False


def run_cycle(
    *,
    state_dir: Path = DEFAULT_STATE_DIR,
    intake_path: Path | None = DEFAULT_INTAKE_PATH,
    use_live_llm: bool = True,
    live_gpu0: bool = True,
) -> dict[str, Any]:
    state_dir.mkdir(parents=True, exist_ok=True)
    now_dt = datetime.datetime.now(datetime.timezone.utc)
    ts_utc = now_dt.isoformat()
    cycle_id = now_dt.strftime("%Y%m%dT%H%M%SZ")
    # Cycle-seeded parametric rotation across all 10 non-holdout tasks so every hourly run harvests fresh pairs
    cycle_seed = int(now_dt.timestamp() // 60) % 100_000 + 1

    gpu0_deferred_reason: str | None = None
    effective_live_gpu0 = bool(live_gpu0)
    effective_live_llm = bool(use_live_llm)
    if (effective_live_gpu0 or effective_live_llm) and _cere_nightly_gpu_active():
        gpu0_deferred_reason = "cere_nightly_gpu_active"
        effective_live_gpu0 = False
        effective_live_llm = False

    with tempfile.TemporaryDirectory(prefix="metal_cycle_") as td:
        sp = metal_llm_selfplay.run_selfplay(
            out_dir=Path(td),
            use_live_llm=effective_live_llm,
            seed=cycle_seed,
            live_gpu0=effective_live_gpu0,
            trigger_weightlab=False,
        )
        intake_merge = (
            _merge_verified_into_intake(Path(sp["trajectories_jsonl"]), intake_path, cycle_id)
            if intake_path is not None
            else {"added": 0, "skipped_holdout": 0, "skipped_duplicate": 0}
        )

    gpu0_rep = evolve_gpu0.run_evolve_gpu0(out_dpo_jsonl=str(state_dir / "gpu0_dpo_pairs.jsonl")) if effective_live_gpu0 else None
    promo_rep = metal_autopromote.run_autopromote(
        rounds=3,
        bench_iters=15_000,
        out_receipt=state_dir / "latest_promotion_receipt.json",
    )
    sm_step = _bench_smallmodel_gpu0_step(iters=8) if effective_live_gpu0 else {"available": False, "deferred_reason": gpu0_deferred_reason}
    holdout_v4 = (
        metal_llm_selfplay.run_holdout_v4_from_scratch(live_gpu0=effective_live_gpu0)
        if effective_live_llm
        else {"count": 0, "passed_count": 0, "pass_at_1": None, "mean_reward": None, "tasks": [], "deferred_reason": gpu0_deferred_reason}
    )

    # Separate held-out MetalGym v3 metrics from train tasks for honest 24-72h compounding tracking
    holdout_eps = [e for e in sp.get("episodes", []) if str(e.get("task_id", "")).startswith("holdout_")]
    holdout_turn1_llm_ok = sum(
        1
        for e in holdout_eps
        if any(t.get("action") == "live_local_llm_proposal" and t.get("passed_v1_v15") and int(t.get("wrong_acc", 1)) == 0 for t in e.get("turns", []))
    )
    holdout_pass_rate = round(holdout_turn1_llm_ok / max(1, len(holdout_eps)), 4) if holdout_eps else 0.0
    holdout_mean_reward = round(
        sum(float(e.get("final_reward", 0.0)) for e in holdout_eps) / max(1, len(holdout_eps)),
        4,
    ) if holdout_eps else 0.0

    wrong_acc = (
        int(sp.get("wrong_acc", 0))
        + int((gpu0_rep or {}).get("total_wrong_acc", 0))
        + int(promo_rep.get("wrong_acc", 0))
    )

    snapshot = {
        "schema": SCHEMA,
        "cycle_id": cycle_id,
        "ts_utc": ts_utc,
        "gpu1_untouched": True,
        "gpu0_deferred_reason": gpu0_deferred_reason,
        "wrong_acc": wrong_acc,
        "selfplay": {
            "episodes_run": sp.get("episodes_run"),
            "llm_proposals_attempted": sp.get("llm_proposals_attempted"),
            "llm_proposals_passed_v1_v15": sp.get("llm_proposals_passed_v1_v15"),
            "before_after_eval": sp.get("before_after_eval"),
        },
        "holdout_v3": {
            "tasks": [e.get("task_id") for e in holdout_eps],
            "count": len(holdout_eps),
            "turn1_live_llm_pass_count": holdout_turn1_llm_ok,
            "turn1_live_llm_pass_at_1": holdout_pass_rate,
            "mean_final_reward": holdout_mean_reward,
        },
        "holdout_v4_from_scratch": holdout_v4,
        "gpu0_evolve": {
            "saxpy_winner": (gpu0_rep or {}).get("saxpy_winner"),
            "fused_rmsnorm_us": ((gpu0_rep or {}).get("fused_rmsnorm") or {}).get("per_launch_us"),
            "fused_softmax_us": ((gpu0_rep or {}).get("fused_softmax") or {}).get("per_launch_us"),
        } if gpu0_rep else None,
        "smallmodel_gpu0_step": sm_step,
        "autopromote": {
            "promoted": promo_rep.get("promoted"),
            "best_speedup_x": promo_rep.get("best_speedup_x"),
        },
        "intake_merge": intake_merge,
        "status": "PASS" if wrong_acc == 0 else "FAIL",
    }

    hist_path = state_dir / "compounding_history.jsonl"
    with open(hist_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(snapshot) + "\n")
    _atomic_write_json(state_dir / "latest_cycle.json", snapshot)
    return snapshot


def summarize_compounding(state_dir: Path = DEFAULT_STATE_DIR) -> dict[str, Any]:
    hist_path = state_dir / "compounding_history.jsonl"
    if not hist_path.is_file():
        return {"schema": "axon.metal.compounding_report/1", "cycles": 0}
    rows = [json.loads(ln) for ln in hist_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not rows:
        return {"schema": "axon.metal.compounding_report/1", "cycles": 0}
    first, latest = rows[0], rows[-1]
    h0 = (first.get("holdout_v3") or {}).get("turn1_live_llm_pass_at_1", 0.0)
    h1 = (latest.get("holdout_v3") or {}).get("turn1_live_llm_pass_at_1", 0.0)
    s0 = (first.get("smallmodel_gpu0_step") or {}).get("step_ms")
    s1 = (latest.get("smallmodel_gpu0_step") or {}).get("step_ms")
    h4_rows = [r for r in rows if (r.get("holdout_v4_from_scratch") or {}).get("pass_at_1") is not None]
    h4_first = (h4_rows[0]["holdout_v4_from_scratch"]["pass_at_1"]) if h4_rows else None
    h4_latest = (h4_rows[-1]["holdout_v4_from_scratch"]["pass_at_1"]) if h4_rows else None
    h4_delta = round(float(h4_latest) - float(h4_first), 4) if (h4_first is not None and h4_latest is not None) else None
    return {
        "schema": "axon.metal.compounding_report/1",
        "cycles": len(rows),
        "first_ts_utc": first.get("ts_utc"),
        "latest_ts_utc": latest.get("ts_utc"),
        "holdout_v3_pass_at_1_first": h0,
        "holdout_v3_pass_at_1_latest": h1,
        "holdout_v3_pass_at_1_delta": round(float(h1) - float(h0), 4),
        "holdout_v4_from_scratch_pass_at_1_first": h4_first,
        "holdout_v4_from_scratch_pass_at_1_latest": h4_latest,
        "holdout_v4_from_scratch_pass_at_1_delta": h4_delta,
        "smallmodel_gpu0_step_ms_first": s0,
        "smallmodel_gpu0_step_ms_latest": s1,
        "total_intake_added": sum(int((r.get("intake_merge") or {}).get("added", 0)) for r in rows),
        "total_wrong_acc": sum(int(r.get("wrong_acc", 0)) for r in rows),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Scheduled Axon Metal RSI cycle + 24-72h compounding tracker")
    ap.add_argument("--state-dir", default=str(DEFAULT_STATE_DIR))
    ap.add_argument("--intake-jsonl", default=str(DEFAULT_INTAKE_PATH))
    ap.add_argument("--no-intake", action="store_true")
    ap.add_argument("--no-live-llm", action="store_true")
    ap.add_argument("--no-gpu0", action="store_true")
    ap.add_argument("--report", action="store_true", help="Print 24-72h compounding delta report")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.report:
        print(json.dumps(summarize_compounding(Path(args.state_dir)), indent=2))
        return 0

    if args.self_test:
        with tempfile.TemporaryDirectory(prefix="metal_cycle_selftest_") as td:
            td_p = Path(td)
            rep = run_cycle(
                state_dir=td_p / "state",
                intake_path=td_p / "intake.jsonl",
                use_live_llm=not args.no_live_llm,
                live_gpu0=not args.no_gpu0,
            )
            print(json.dumps(rep, indent=2))
            return 0 if rep["status"] == "PASS" else 1

    rep = run_cycle(
        state_dir=Path(args.state_dir),
        intake_path=None if args.no_intake else Path(args.intake_jsonl),
        use_live_llm=not args.no_live_llm,
        live_gpu0=not args.no_gpu0,
    )
    print(json.dumps(rep, indent=2))
    return 0 if rep["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
