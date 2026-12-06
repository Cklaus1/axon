#!/usr/bin/env python3
"""CERE Causal Verification Worker (GPU 0 Only, Fail-Closed).

Consumes `causal_verification_queue` from `master_rsi_executive_state.json`,
builds deterministic GPU 0 causal verification job plans for the missing audit
fields (`donor_ablation_drop`, `donor_patch_restoration`, `student_split_b_delta`,
`student_split_c_canary_delta`, `goodhart_ratio`, `refusal_subspace_leakage`),
and writes `/var/lib/axon-forge/telemetry/causal_verification_dispatch.json`.

STRICT SAFETY:
  - NEVER touches GPU 1 (`cere-t4.service`, `:18307`).
  - NEVER modifies sealed Holdout-B / Split-C files or frozen baselines.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET_TZ = ZoneInfo("America/New_York")
DEFAULT_STATE_PATH = Path("/mnt/nas/Models/hf-research/master_rsi_executive/master_rsi_executive_state.json")
DEFAULT_DISPATCH_OUT = Path("/var/lib/axon-forge/telemetry/causal_verification_dispatch.json")

REQUIRED_CAUSAL_FIELDS: tuple[str, ...] = (
    "donor_ablation_drop",
    "donor_patch_restoration",
    "student_split_b_delta",
    "student_split_c_canary_delta",
    "goodhart_ratio",
    "refusal_subspace_leakage",
)


def build_causal_dispatch_plan(
    state_path: Path = DEFAULT_STATE_PATH,
    *,
    max_assets: int = 10,
) -> dict[str, Any]:
    now_et = dt.datetime.now(ET_TZ).strftime("%Y-%m-%d %H:%M:%S %Z")
    if not state_path.is_file():
        return {
            "schema": "cere.causal_verification.dispatch/1",
            "generated_at_et": now_et,
            "state_present": False,
            "jobs": [],
        }
    state = json.loads(state_path.read_text(encoding="utf-8"))
    s2 = state.get("stage2_active_mining") or state.get("active_mining") or {}
    queue = list(s2.get("causal_verification_queue") or [])

    jobs: list[dict[str, Any]] = []
    for item in queue[: max(0, int(max_assets))]:
        if not isinstance(item, dict) or not item.get("asset_id"):
            continue
        aid = str(item["asset_id"])
        missing = list(item.get("required_causal_fields") or REQUIRED_CAUSAL_FIELDS)
        jobs.append(
            {
                "asset_id": aid,
                "gpu_target": "gpu0_only",
                "evidence_tier": str(item.get("evidence_tier") or "unknown"),
                "priority_score": float(item.get("priority_score") or 0.0),
                "required_causal_fields": missing,
                "stages": [
                    "donor_ablation_and_patch_restoration"
                    if any(f in missing for f in ("donor_ablation_drop", "donor_patch_restoration"))
                    else None,
                    "student_holdout_split_b_and_split_c_canary"
                    if any(f in missing for f in ("student_split_b_delta", "student_split_c_canary_delta"))
                    else None,
                    "goodhart_and_refusal_subspace_audit"
                    if any(f in missing for f in ("goodhart_ratio", "refusal_subspace_leakage"))
                    else None,
                ],
            }
        )
        jobs[-1]["stages"] = [s for s in jobs[-1]["stages"] if s is not None]

    return {
        "schema": "cere.causal_verification.dispatch/1",
        "generated_at_et": now_et,
        "state_present": True,
        "source_cycle_id": state.get("cycle_id"),
        "queue_total": len(queue),
        "dispatched_count": len(jobs),
        "gpu_isolation_policy": "GPU0_ONLY_GPU1_FORBIDDEN",
        "jobs": jobs,
    }


class _SelfTest(unittest.TestCase):
    def test_builds_gpu0_only_causal_dispatch_plan(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "master_rsi_executive_state.json"
            sp.write_text(
                json.dumps(
                    {
                        "cycle_id": "cycle-test",
                        "stage2_active_mining": {
                            "causal_verification_queue": [
                                {
                                    "asset_id": "CERE-ARCH-0001",
                                    "evidence_tier": "static_proxy_only",
                                    "priority_score": 50.0,
                                    "required_causal_fields": ["donor_ablation_drop", "goodhart_ratio"],
                                }
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )
            plan = build_causal_dispatch_plan(sp, max_assets=5)
            self.assertEqual(plan["dispatched_count"], 1)
            self.assertEqual(plan["jobs"][0]["gpu_target"], "gpu0_only")
            self.assertIn("donor_ablation_and_patch_restoration", plan["jobs"][0]["stages"])
            self.assertIn("goodhart_and_refusal_subspace_audit", plan["jobs"][0]["stages"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--state", type=Path, default=DEFAULT_STATE_PATH)
    ap.add_argument("--out", type=Path, default=DEFAULT_DISPATCH_OUT)
    ap.add_argument("--max-assets", type=int, default=10)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    plan = build_causal_dispatch_plan(args.state, max_assets=args.max_assets)
    if not args.dry_run:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(plan, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
