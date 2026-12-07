#!/usr/bin/env python3
"""
MetalGym — Continuous-Reward RLVR Silicon Optimization Environment (Python wrapper).

Wraps `axon-metal` (`gym-tasks`, `gym-eval`, `evolve`, `rsi-bench`) so GRPO/RLVR
trainers (`cere_grpo_rlvr.py`, `axon_smallmodel_rsi_runner.py`) can score AI-generated
`@metal` kernels in sub-millisecond wall time and harvest `WrongAcc == 0` DPO pairs.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from typing import Any


def find_metal_bin(explicit: str | None = None) -> str:
    if explicit:
        return explicit
    for cand in (
        "/home/cklaus/projects/axon/target/release/axon-metal",
        "/usr/local/bin/axon-metal",
        shutil.which("axon-metal"),
    ):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError("axon-metal binary not found; pass --metal-bin")


class MetalGymEnv:
    """Stateless sub-ms RLVR environment backed by `axon-metal` V1-V15 + VerifiedSandbox."""

    def __init__(self, metal_bin: str | None = None, bench_iters: int = 10_000) -> None:
        self.metal_bin = find_metal_bin(metal_bin)
        self.bench_iters = max(100, int(bench_iters))

    def list_tasks(self) -> list[dict[str, Any]]:
        res = subprocess.run(
            [self.metal_bin, "gym-tasks"],
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(res.stdout)

    def step(self, task_id: str, candidate_metal_src: str) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix="metalgym_") as td:
            cand_path = os.path.join(td, "candidate.metal")
            with open(cand_path, "w", encoding="utf-8") as f:
                f.write(candidate_metal_src)
            res = subprocess.run(
                [
                    self.metal_bin,
                    "gym-eval",
                    "--task",
                    task_id,
                    "--candidate",
                    cand_path,
                    "--bench-iters",
                    str(self.bench_iters),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            return json.loads(res.stdout)

    def harvest_dpo(self, out_jsonl: str | None = None, rounds: int = 3) -> dict[str, Any]:
        cmd = [
            self.metal_bin,
            "evolve",
            "--rounds",
            str(rounds),
            "--bench-iters",
            str(self.bench_iters),
        ]
        if out_jsonl:
            cmd.extend(["--out-dpo-jsonl", out_jsonl])
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return json.loads(res.stdout)

    def bench_rsi_kernels(self) -> dict[str, Any]:
        res = subprocess.run(
            [self.metal_bin, "rsi-bench"],
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(res.stdout)


def run_self_test(env: MetalGymEnv) -> dict[str, Any]:
    tasks = env.list_tasks()
    results = []
    for t in tasks:
        r = env.step(t["id"], t["starter_metal_src"])
        if not r["passed_v1_v15"] or r["wrong_acc"] != 0 or r["reward"] < 0.60:
            raise AssertionError(f"MetalGym task {t['id']} failed self-test: {r}")
        results.append(
            {
                "task": t["id"],
                "target": t["target"],
                "reward": r["reward"],
                "wrong_acc": r["wrong_acc"],
                "speedup_x": r["speedup_x"],
            }
        )
    bad = env.step("collatz_step_x86", "@metal(broken")
    assert bad["reward"] == 0.0
    ev = env.harvest_dpo(rounds=3)
    assert ev["dpo_pairs_harvested"] >= 1
    rsi = env.bench_rsi_kernels()
    assert rsi["total_wrong_acc"] == 0
    return {
        "schema": "axon.metalgym.self_test/1",
        "tasks": results,
        "evolve_dpo_pairs": ev["dpo_pairs_harvested"],
        "evolve_evals_per_sec": ev["evals_per_sec"],
        "rsi_kernels": rsi["kernels"],
        "status": "PASS",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="MetalGym RLVR silicon optimization environment")
    ap.add_argument("--metal-bin", default=None, help="Path to axon-metal binary")
    ap.add_argument("--bench-iters", type=int, default=10_000)
    ap.add_argument("--self-test", action="store_true", help="Run full MetalGym + evolve + RSI kernel self-test")
    ap.add_argument("--export-dpo", default=None, help="Append harvested axon.metal.dpo_pair/1 records to JSONL")
    args = ap.parse_args()

    env = MetalGymEnv(metal_bin=args.metal_bin, bench_iters=args.bench_iters)
    if args.export_dpo:
        rep = env.harvest_dpo(out_jsonl=args.export_dpo)
        print(json.dumps({"exported": args.export_dpo, "dpo_pairs_harvested": rep["dpo_pairs_harvested"]}, indent=2))
        return 0
    if args.self_test:
        print(json.dumps(run_self_test(env), indent=2))
        return 0
    print(json.dumps(env.list_tasks(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
