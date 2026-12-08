#!/usr/bin/env python3
"""
#5: Zero-ROCm Evo Strix Halo (`gfx1151`) Background RSI Offload Worker.

Dispatches zero-LLVM `axon-metal` RSI evolution (`evolve` DPO harvesting),
RSI hot-path kernel verification (`rsi-bench`), and `/dev/kfd` RDNA 3.5 queue/probe
telemetry directly onto Evo (40-CU Strix Halo / 128 GB UMA) over SSH with ZERO ROCm
and ZERO load on `gpumaster` GPU 1 (`cere-t4.service`).
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import shlex
import shutil
import subprocess
import sys
import uuid
from typing import Any


SCHEMA = "axon.evo_rsi_offload/1"


def find_bin(name: str, fallback: str) -> str:
    for cand in (fallback, f"/usr/local/bin/{name}", shutil.which(name)):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError(f"{name} binary not found")


def run_evo_offload(
    evo_host: str,
    metal_bin: str,
    poly_bin: str,
    dpo_out: str | None,
    rounds: int,
    bench_iters: int,
    seed_kind: str = "collatz",
) -> dict[str, Any]:
    run_id = uuid.uuid4().hex[:12]
    remote_dir = f"/tmp/axon-evo-offload-{run_id}"
    remote_metal = f"{remote_dir}/axon-metal"
    remote_poly = f"{remote_dir}/axon-polyglot"
    q_dir = shlex.quote(remote_dir)
    q_metal = shlex.quote(remote_metal)
    q_poly = shlex.quote(remote_poly)

    mk = subprocess.run(
        ["ssh", "-o", "ConnectTimeout=5", "-o", "BatchMode=yes", evo_host, f"mkdir -p -m 0700 {q_dir}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if mk.returncode != 0:
        return {
            "schema": SCHEMA,
            "evo_host": evo_host,
            "reachable": False,
            "error": (mk.stderr or mk.stdout or "ssh mkdir failed").strip(),
            "wrong_acc": 0,
        }

    def cleanup_remote() -> None:
        subprocess.run(
            ["ssh", "-o", "ConnectTimeout=5", "-o", "BatchMode=yes", evo_host, f"rm -rf {q_dir}"],
            capture_output=True,
            text=True,
            check=False,
        )

    for local_p, remote_p in ((metal_bin, remote_metal), (poly_bin, remote_poly)):
        scp = subprocess.run(
            ["scp", "-q", "-o", "ConnectTimeout=5", "-o", "BatchMode=yes", local_p, f"{evo_host}:{remote_p}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if scp.returncode != 0:
            cleanup_remote()
            return {
                "schema": SCHEMA,
                "evo_host": evo_host,
                "reachable": False,
                "error": (scp.stderr or scp.stdout or "scp failed").strip(),
                "wrong_acc": 0,
            }

    q_seed = shlex.quote(str(seed_kind))
    remote_script = (
        f"trap 'rm -rf {q_dir}' EXIT && "
        f"chmod +x {q_metal} {q_poly} && "
        f"echo '===KFD===' && {q_poly} kfd-probe && "
        f"echo '===RSI===' && {q_metal} rsi-bench && "
        f"echo '===EVOLVE===' && {q_metal} evolve --seed-kind {q_seed} --rounds {int(rounds)} --bench-iters {int(bench_iters)}"
    )
    ssh = subprocess.run(
        ["ssh", "-o", "ConnectTimeout=5", "-o", "BatchMode=yes", evo_host, remote_script],
        capture_output=True,
        text=True,
        check=False,
    )
    if ssh.returncode != 0:
        return {
            "schema": SCHEMA,
            "evo_host": evo_host,
            "reachable": True,
            "error": (ssh.stderr or ssh.stdout or "ssh command failed").strip(),
            "wrong_acc": 1,
        }

    raw = ssh.stdout
    def extract(tag: str, next_tag: str | None) -> dict[str, Any]:
        s = raw.split(tag, 1)[1]
        if next_tag:
            s = s.split(next_tag, 1)[0]
        return json.loads(s.strip())

    kfd_rep = extract("===KFD===", "===RSI===")
    rsi_rep = extract("===RSI===", "===EVOLVE===")
    evo_rep = extract("===EVOLVE===", None)

    if dpo_out and evo_rep.get("dpo_pairs"):
        os.makedirs(os.path.dirname(os.path.abspath(dpo_out)), exist_ok=True)
        with open(dpo_out, "a", encoding="utf-8") as f:
            for pair in evo_rep["dpo_pairs"]:
                f.write(json.dumps(pair) + "\n")

    wrong_acc = int(rsi_rep.get("total_wrong_acc", 0))
    return {
        "schema": SCHEMA,
        "ts_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "evo_host": evo_host,
        "reachable": True,
        "gpumaster_gpu1_untouched": True,
        "kfd_probe": {
            "kfd_device_present": kfd_rep.get("kfd_device_present"),
            "gpu_nodes": len(kfd_rep.get("gpu_nodes", [])),
            "arch": (kfd_rep.get("gpu_nodes") or [{}])[0].get("gfx_arch_name"),
            "cu_count": (kfd_rep.get("gpu_nodes") or [{}])[0].get("cu_count"),
        },
        "rsi_kernels": rsi_rep.get("kernels", []),
        "evolve_summary": {
            "candidates_evaluated": evo_rep.get("candidates_evaluated"),
            "candidates_valid": evo_rep.get("candidates_valid"),
            "evals_per_sec": evo_rep.get("evals_per_sec"),
            "best_speedup_x": evo_rep.get("best_speedup_x"),
            "best_mutations": evo_rep.get("best_mutations"),
            "dpo_pairs_harvested": evo_rep.get("dpo_pairs_harvested"),
        },
        "dpo_exported_to": dpo_out,
        "wrong_acc": wrong_acc,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-ROCm Evo Strix Halo background RSI offload worker")
    ap.add_argument("--evo-host", default="evo", help="SSH host for Evo Strix Halo")
    ap.add_argument("--metal-bin", default=None)
    ap.add_argument("--poly-bin", default=None)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--bench-iters", type=int, default=50_000)
    ap.add_argument("--seed-kind", default="collatz", help="Seed kernel for axon-metal evolve")
    ap.add_argument("--out-dpo-jsonl", default=None, help="Append harvested DPO pairs to local JSONL file")
    args = ap.parse_args()

    metal_bin = args.metal_bin or find_bin("axon-metal", "/home/cklaus/projects/axon/target/release/axon-metal")
    poly_bin = args.poly_bin or find_bin("axon-polyglot", "/home/cklaus/projects/axon/target/release/axon-polyglot")
    rep = run_evo_offload(args.evo_host, metal_bin, poly_bin, args.out_dpo_jsonl, args.rounds, args.bench_iters, seed_kind=args.seed_kind)
    print(json.dumps(rep, indent=2))
    return 0 if rep.get("wrong_acc", 0) == 0 and not rep.get("error") else 1


if __name__ == "__main__":
    raise SystemExit(main())
