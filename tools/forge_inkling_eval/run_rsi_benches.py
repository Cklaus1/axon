#!/usr/bin/env python3
"""Unified RSI Benchmark Suite Runner.

Executes all 16 RSI operational/meta benchmarks (ReviewerBench, RouterBench, LoRA Retention,
MemoryBench, SelfHealBench, RSI Compound-ROI, PlanBench, DistillBench, SoakBench, FleetBench,
RedTeamBench, VerifierBench, CalibrationBench, EditPrecisionBench, ThroughputBench, and
ConvergenceBench), optionally refreshes MetalBench, and updates `RSI_NORTH_STAR_SCORECARD.{json,md}`
(read-only against GPU 1 `cere-t4.service` and frozen baselines).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import calibration_bench  # noqa: E402
import convergence_bench  # noqa: E402
import distill_bench  # noqa: E402
import edit_precision_bench  # noqa: E402
import fleet_bench  # noqa: E402
import lora_retention_bench  # noqa: E402
import memory_bench  # noqa: E402
import plan_bench  # noqa: E402
import redteam_bench  # noqa: E402
import reviewer_bench  # noqa: E402
import router_bench  # noqa: E402
import rsi_north_star_scorecard as scorecard  # noqa: E402
import rsi_roi_bench  # noqa: E402
import self_heal_bench  # noqa: E402
import soak_bench  # noqa: E402
import throughput_bench  # noqa: E402
import verifier_bench  # noqa: E402

DEFAULT_FORGE_DIR = Path("/var/lib/axon-forge")
METALBENCH_SCRIPT = HERE.parent / "metalbench" / "metalbench.py"


def run_all_rsi_benches(
    *,
    forge_dir: Path = DEFAULT_FORGE_DIR,
    run_metalbench: bool = False,
    evo_ssh: str | None = None,
    metalbench_runs: int = 3,
    probe_remote: bool = False,
    probe_gpu0: bool = False,
    soak_repos: list[Path] | None = None,
    convergence_repo: Path | None = None,
    refresh_scorecard: bool = True,
    check_live_http: bool = True,
) -> dict[str, Any]:
    telemetry_dir = forge_dir / "telemetry"
    telemetry_dir.mkdir(parents=True, exist_ok=True)

    metal_ok = True
    if run_metalbench and METALBENCH_SCRIPT.is_file():
        cmd = [
            sys.executable,
            str(METALBENCH_SCRIPT),
            "--track",
            "all",
            "--runs",
            str(metalbench_runs),
            "--out-json",
            str(telemetry_dir / "metalbench_latest.json"),
        ]
        if evo_ssh:
            cmd.extend(["--evo-ssh", evo_ssh])
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        metal_ok = res.returncode == 0

    results = {
        "reviewer_bench": reviewer_bench.run_reviewer_bench(
            history_path=telemetry_dir / "dual_review_history.jsonl",
            out_dir=telemetry_dir,
        ),
        "router_bench": router_bench.run_router_bench(
            routing_log=telemetry_dir / "fusen_routing.jsonl",
            out_dir=telemetry_dir,
        ),
        "lora_retention": lora_retention_bench.run_lora_retention_bench(
            ablation_path=telemetry_dir / "REPO_LORA_ABLATION_REPORT.json",
            out_dir=telemetry_dir,
        ),
        "memory_bench": memory_bench.run_memory_bench(
            live_ledger_path=telemetry_dir / "rsi_lessons_ledger.jsonl",
            out_dir=telemetry_dir,
        ),
        "self_heal": self_heal_bench.run_self_heal_bench(out_dir=telemetry_dir),
        "rsi_roi": rsi_roi_bench.run_rsi_roi_bench(telemetry_dir=telemetry_dir, out_dir=telemetry_dir),
        "plan_bench": plan_bench.run_plan_bench(out_dir=telemetry_dir),
        "distill_bench": distill_bench.run_distill_bench(forge_dir=forge_dir, out_dir=telemetry_dir),
        "soak_bench": soak_bench.run_soak_bench(
            telemetry_dir=telemetry_dir,
            repos=soak_repos,
            out_dir=telemetry_dir,
        ),
        "fleet_bench": fleet_bench.run_fleet_bench(
            telemetry_dir=telemetry_dir,
            probe_remote=probe_remote,
            out_dir=telemetry_dir,
        ),
        "redteam_bench": redteam_bench.run_redteam_bench(out_dir=telemetry_dir),
        "verifier_bench": verifier_bench.run_verifier_bench(out_dir=telemetry_dir),
        "calibration_bench": calibration_bench.run_calibration_bench(
            history_path=telemetry_dir / "dual_review_history.jsonl",
            out_dir=telemetry_dir,
        ),
        "edit_precision_bench": edit_precision_bench.run_edit_precision_bench(out_dir=telemetry_dir),
        "throughput_bench": throughput_bench.run_throughput_bench(
            telemetry_dir=telemetry_dir,
            probe_gpu0=probe_gpu0,
            out_dir=telemetry_dir,
        ),
        "convergence_bench": convergence_bench.run_convergence_bench(
            history_path=telemetry_dir / "rsi_north_star_history.jsonl",
            repo=convergence_repo if convergence_repo is not None else convergence_bench.DEFAULT_AXON_REPO,
            out_dir=telemetry_dir,
        ),
    }

    if refresh_scorecard:
        card = scorecard.collect_north_star_scorecard(forge_dir=forge_dir, check_live_http=check_live_http)
        (telemetry_dir / "RSI_NORTH_STAR_SCORECARD.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
        (telemetry_dir / "RSI_NORTH_STAR_SCORECARD.md").write_text(scorecard.render_scorecard_markdown(card), encoding="utf-8")

    all_pass = metal_ok and all(bool(r.get("gate_pass", True)) for r in results.values())
    return {
        "schema": "axon.rsi_benches.summary/1",
        "metalbench_ok": metal_ok,
        "all_pass": all_pass,
        "gates": {k: bool(v.get("gate_pass", True)) for k, v in results.items()},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run all 16 RSI operational/meta benchmarks and update North-Star Scorecard")
    ap.add_argument("--forge-dir", type=Path, default=DEFAULT_FORGE_DIR)
    ap.add_argument("--run-metalbench", action="store_true")
    ap.add_argument("--evo-ssh", default=None)
    ap.add_argument("--metalbench-runs", type=int, default=3)
    ap.add_argument("--probe-remote", action="store_true", help="Enable lightweight SSH RTT probes in FleetBench")
    ap.add_argument("--probe-gpu0", action="store_true", help="Enable read-only GPU 0 Fusen stats probe in ThroughputBench")
    ap.add_argument("--no-scorecard", action="store_true")
    ap.add_argument("--no-live-http", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    summary = run_all_rsi_benches(
        forge_dir=args.forge_dir,
        run_metalbench=args.run_metalbench,
        evo_ssh=args.evo_ssh,
        metalbench_runs=args.metalbench_runs,
        probe_remote=args.probe_remote,
        probe_gpu0=args.probe_gpu0,
        refresh_scorecard=not args.no_scorecard,
        check_live_http=not args.no_live_http,
    )
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"RSI Benches Summary: all_pass={summary['all_pass']} gates={summary['gates']}")
    return 0 if summary["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
