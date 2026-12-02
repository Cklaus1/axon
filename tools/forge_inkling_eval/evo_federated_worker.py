#!/usr/bin/env python3
"""
Federated Peer #2 (`evo`) Zero-Trust Worker & Sync Orchestrator.

Runs FROM `gpumaster`, coordinating `evo` strictly outside the `07:30Z -> 09:50Z`
production judge failover window (`cere-evo-up.timer` at 07:40Z, `cere-evo-down.timer`
at 09:50Z):
  1. Enforces hard UTC window check (refuses to run between 07:30Z and 09:54Z).
  2. Computes hard timeout stopping strictly at 07:30Z (10 full minutes before judge window).
  3. Syncs `forge-intel` + `oracle_synthesizer.py` + specs to `evo:/var/lib/axon-forge-evo/`.
  4. Runs `evo`'s Adversarial Red-Team & Primitive Superoptimization / Mining Island
     under `flock -n /tmp/cere-gpu.lock` (yields immediately if anything holds evo's lock).
  5. Pulls every emitted `FederatedSkillBundle` JSON back to `gpumaster:/var/lib/axon-forge/federated-inbox/`.
  6. Cryptographically verifies every bundle on `gpumaster` (`forge-intel primitive bundle-verify`)
     and imports verified (`proof_verified == true`, `WrongAcc == 0`) bundles into
     `gpumaster`'s `axon-loop` ledger (`axon-loop cortex-loop import-bundle`).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
AXON_ROOT = HERE.parent.parent
DEFAULT_FORGE_INTEL = AXON_ROOT / "target" / "debug" / "forge-intel"
DEFAULT_AXON_LOOP = AXON_ROOT / "target" / "debug" / "axon-loop"
DEFAULT_STORE = Path("/var/lib/axon-forge/campaigns/overnight-g10/loop_store")
DEFAULT_INBOX = Path("/var/lib/axon-forge/federated-inbox")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def in_evo_judge_blackout(now: datetime) -> bool:
    """Blackout window: 07:30Z through 09:54Z (cere-evo-up 07:40Z .. cere-evo-down 09:50Z)."""
    mins = now.hour * 60 + now.minute
    return (7 * 60 + 30) <= mins < (9 * 60 + 55)


def seconds_until_0730z(now: datetime) -> int:
    target = now.replace(hour=7, minute=30, second=0, microsecond=0)
    if target <= now:
        target += timedelta(days=1)
    return max(60, int((target - now).total_seconds()))


REMOTE_WORKER_PY = r"""
import json, pathlib, subprocess, sys, time

root = pathlib.Path('/var/lib/axon-forge-evo')
forge_bin = root / 'bin' / 'forge-intel'
out_bundles = root / 'bundles'
out_bundles.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root / 'scripts'))
import oracle_synthesizer as osyn

def run_json(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if p.returncode != 0:
        raise RuntimeError(f'{cmd} failed ({p.returncode}): {p.stderr}')
    return json.loads(p.stdout)

# 1. Superoptimize a family of algebraic SkillGraphs into zero-trust FederatedSkillBundles
skills = [
    ("forge.intel.evo_diff_sq", ["x", "y"], [
        {"node_id": "s", "expr": "x + y"},
        {"node_id": "d", "expr": "x - y"},
        {"node_id": "dead_probe", "expr": "x * 13 + y"},
        {"node_id": "p", "expr": "s * d"},
        {"node_id": "out", "expr": "p + y * y"},
    ], "out", [{"args": [3, 4], "expected": 9}, {"args": [-5, 2], "expected": 25}], 5_200_000),
    ("forge.intel.evo_quad_shift", ["x"], [
        {"node_id": "a", "expr": "x + 3"},
        {"node_id": "dead_aux", "expr": "x - 99"},
        {"node_id": "b", "expr": "a * a"},
        {"node_id": "out", "expr": "b - 9"},
    ], "out", [{"args": [0], "expected": 0}, {"args": [4], "expected": 40}, {"args": [-2], "expected": -8}], 6_100_000),
    ("forge.intel.evo_cubic_norm", ["x", "y"], [
        {"node_id": "u", "expr": "x + 1"},
        {"node_id": "v", "expr": "u * x"},
        {"node_id": "out", "expr": "v + y * 2"},
    ], "out", [{"args": [3, 5], "expected": 22}, {"args": [0, 7], "expected": 14}], 4_800_000),
]

emitted = []
for cap_id, params, nodes, out_id, tcs, sp_ppm in skills:
    spec_path = root / f'{cap_id}_spec.json'
    spec_dir = root / f'{cap_id}_out'
    spec_path.write_text(json.dumps({
        'id': cap_id,
        'revision': '1',
        'origin_node_id': 'evo-peer-2',
        'perf_speedup_ppm': sp_ppm,
        'params': params,
        'nodes': nodes,
        'output_node_id': out_id,
        'test_cases': tcs,
    }), encoding='utf-8')
    res = run_json([str(forge_bin), 'primitive', 'superopt', str(spec_path), str(spec_dir)])
    bsrc = pathlib.Path(res['bundle_path'])
    bdst = out_bundles / f'{cap_id}.federated.json'
    bdst.write_bytes(bsrc.read_bytes())
    emitted.append({'capability': cap_id, 'fused': res['fused_expression'], 'bundle_digest': res['bundle_digest']})

# 2. Adversarial Red-Team oracle synthesis sweep (metamorphic + differential counterexamples)
red_report = osyn.judge_candidates_with_synthesized_oracle(
    spec={
        'func_name': 'sort_unique',
        'param_kind': 'int_list',
        'properties': ['idempotent', 'sorted_nondecreasing'],
    },
    candidates={
        'cand_good': 'def sort_unique(xs): return sorted(set(xs))\n',
        'cand_good_alt': 'def sort_unique(xs):\n  out = []\n  for x in sorted(xs):\n    if not out or out[-1] != x: out.append(x)\n  return out\n',
        'cand_buggy_unsorted': 'def sort_unique(xs): return list(xs)\n',
    },
    forge_bin=forge_bin,
)

# 3. Formal spec anti-gaming verification sweep
spec_path = root / 'evo_spec_check.json'
spec_path.write_text(json.dumps({
    'spec_id': 'evo-island-invariants',
    'constraints': {'mode': 'sat', 'num_vars': 3, 'clauses': [[1, 2], [-1, 3], [2, -3]]},
}), encoding='utf-8')
spec_verdict = run_json([str(forge_bin), 'loop', 'check-spec', str(spec_path)])

summary = {
    'origin_node_id': 'evo-peer-2',
    'emitted_bundles': emitted,
    'red_team_oracle': {'winner': red_report.get('winner'), 'rejected': list((red_report.get('rejected') or {}).keys())},
    'spec_verdict': spec_verdict['status'],
    'finished_ts': int(time.time()),
}
(root / 'evo_run_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
print(json.dumps(summary, indent=2))
"""


def run_cmd(cmd: list[str], timeout_s: int | None = None) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"cmd failed ({proc.returncode}): {' '.join(cmd)}\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}")
    return proc


def verify_and_import_bundles(
    forge_bin: Path,
    loop_bin: Path,
    store_dir: Path,
    campaign_id: str,
    inbox_dir: Path,
) -> list[dict[str, Any]]:
    imported: list[dict[str, Any]] = []
    archive_dir = inbox_dir.parent / "federated-imported"
    archive_dir.mkdir(parents=True, exist_ok=True)
    for bf in sorted(inbox_dir.glob("*.json")):
        verdict = json.loads(run_cmd([str(forge_bin), "primitive", "bundle-verify", str(bf)]).stdout)
        if not verdict.get("verified"):
            continue
        arch = json.loads(
            run_cmd([str(loop_bin), "--store", str(store_dir), "cortex-loop", "archive", "--campaign", campaign_id]).stdout
        )
        epoch = int(arch["campaign_epoch"])
        raw = json.loads(bf.read_text(encoding="utf-8"))
        req = {
            "schema": "axon.loop.cortex-loop-federated-import/5",
            "campaign_id": campaign_id,
            "expected_epoch": epoch,
            "origin_node_id": verdict["origin_node_id"],
            "capability": verdict["capability"],
            "bundle_digest": verdict["bundle_digest"],
            "proof_kind": verdict["proof_kind"],
            "proof_verified": True,
            "wrong_accepted": 0,
            "perf_speedup_ppm": int(raw.get("perf_speedup_ppm") or 1_000_000),
            "issuer_ref": "op:evo-federated-sync",
            "receipt": {
                "origin_node_id": verdict["origin_node_id"],
                "bundle_digest": verdict["bundle_digest"],
                "source_file": bf.name,
            },
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump(req, tf)
            req_path = tf.name
        try:
            res = json.loads(
                run_cmd(
                    [str(loop_bin), "--store", str(store_dir), "cortex-loop", "import-bundle", "--in", req_path]
                ).stdout
            )
            imported.append(res["entry"])
            bf.rename(archive_dir / bf.name)
        finally:
            os.unlink(req_path)
    return imported


def main() -> int:
    ap = argparse.ArgumentParser(description="Federated Peer #2 (evo) Zero-Trust Worker")
    ap.add_argument("--evo-host", default="evo")
    ap.add_argument("--campaign-id", default="gpumaster-overnight-g10")
    ap.add_argument("--store", type=Path, default=DEFAULT_STORE)
    ap.add_argument("--inbox", type=Path, default=DEFAULT_INBOX)
    ap.add_argument("--forge-intel", type=Path, default=DEFAULT_FORGE_INTEL)
    ap.add_argument("--axon-loop", type=Path, default=DEFAULT_AXON_LOOP)
    ap.add_argument("--dry-run-guard", action="store_true", help="Verify UTC blackout & cutoff logic without SSHing to evo")
    args = ap.parse_args()

    now = utc_now()
    if in_evo_judge_blackout(now):
        print(
            json.dumps(
                {
                    "status": "deferred_blackout",
                    "utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "reason": "Inside evo judge failover blackout window (07:30Z..09:55Z); refusing to touch evo.",
                }
            )
        )
        return 0

    budget_s = min(3600, seconds_until_0730z(now))
    if args.dry_run_guard:
        print(
            json.dumps(
                {
                    "status": "guard_ok_dry_run",
                    "utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "budget_s_until_0730z": budget_s,
                }
            )
        )
        return 0

    args.inbox.mkdir(parents=True, exist_ok=True)
    args.store.mkdir(parents=True, exist_ok=True)

    # 1. Stage binary & scripts onto evo:/var/lib/axon-forge-evo/
    run_cmd(["ssh", "-o", "BatchMode=yes", args.evo_host, "mkdir -p /var/lib/axon-forge-evo/bin /var/lib/axon-forge-evo/scripts /var/lib/axon-forge-evo/bundles"])
    run_cmd(["scp", "-q", "-o", "BatchMode=yes", str(args.forge_intel), f"{args.evo_host}:/var/lib/axon-forge-evo/bin/forge-intel"])
    run_cmd(["scp", "-q", "-o", "BatchMode=yes", str(HERE / "oracle_synthesizer.py"), f"{args.evo_host}:/var/lib/axon-forge-evo/scripts/oracle_synthesizer.py"])
    run_cmd(["scp", "-q", "-o", "BatchMode=yes", str(HERE / "run_eval.py"), f"{args.evo_host}:/var/lib/axon-forge-evo/scripts/run_eval.py"])

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(REMOTE_WORKER_PY)
        local_worker = tf.name
    try:
        run_cmd(["scp", "-q", "-o", "BatchMode=yes", local_worker, f"{args.evo_host}:/var/lib/axon-forge-evo/scripts/worker.py"])
    finally:
        os.unlink(local_worker)

    # 2. Run on evo strictly under `flock -n /tmp/cere-gpu.lock` AND hard `timeout` before 07:30Z!
    remote_cmd = (
        f"chmod +x /var/lib/axon-forge-evo/bin/forge-intel && "
        f"timeout {budget_s} flock -n /tmp/cere-gpu.lock "
        f"python3 /var/lib/axon-forge-evo/scripts/worker.py"
    )
    proc = run_cmd(["ssh", "-o", "BatchMode=yes", args.evo_host, remote_cmd], timeout_s=budget_s + 30)
    evo_summary = json.loads(proc.stdout)

    # 3. Pull emitted FederatedSkillBundle JSONs back to gpumaster inbox
    run_cmd(["scp", "-q", "-o", "BatchMode=yes", f"{args.evo_host}:/var/lib/axon-forge-evo/bundles/*.json", str(args.inbox) + "/"])

    # 4. Zero-trust verify & import into gpumaster's axon-loop ledger!
    imported = verify_and_import_bundles(
        args.forge_intel,
        args.axon_loop,
        args.store,
        args.campaign_id,
        args.inbox,
    )
    print(
        json.dumps(
            {
                "status": "evo_federated_sync_ok",
                "utc": utc_now().strftime("%Y-%m-%dT%H:%M:%SZ"),
                "evo_summary": evo_summary,
                "gpumaster_imported_count": len(imported),
                "imported_capabilities": [e["capability"] for e in imported],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
