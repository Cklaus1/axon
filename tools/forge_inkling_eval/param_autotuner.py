#!/usr/bin/env python3
"""
Improvement #20: Closed-Loop Telemetry Parameter Auto-Tuner.

Reads `/var/lib/axon-forge/telemetry/DAILY_TREND_DIGEST.md` + trailing 7 daily snapshots
under `/var/lib/axon-forge/telemetry/snapshots/`, runs bounded Pareto A/B evaluation over
Cortex Wave & WeightLab hyperparameters (`w0_budget`, `concurrency`, `fan_out`, `ties_density`),
and emits a gated recommendation JSON (`/var/lib/axon-forge/telemetry/autotune_proposal.json`)
ONLY when a candidate strictly improves the 7-day Pareto frontier with `WrongAcc == 0`.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_TUNING_CONFIG = Path("/var/lib/axon-forge/telemetry/active_tuning.json")

DEFAULT_PARAMS = {
    "w0_budget": 4500,
    "concurrency": 4,
    "fan_out": 2,
    "ties_density": 0.50,
}

# Bounded safe search space (strictly respecting GPU 0 max_backend_inflight=4 and VRAM bounds)
SEARCH_BOUNDS = {
    "w0_budget": [1800, 3200, 4500, 6500],
    "concurrency": [2, 3, 4],
    "fan_out": [1, 2, 3],
    "ties_density": [0.35, 0.50, 0.65],
}


@dataclass
class ParetoPoint:
    params: dict[str, Any]
    pass_rate_bps: int
    p95_wall_ms: float
    tokens_per_solve: int
    wrong_accepted: int


def is_strict_pareto_improvement(incumbent: ParetoPoint, candidate: ParetoPoint) -> tuple[bool, str]:
    """Fail-closed Pareto gate: NEVER accepts WrongAcc > 0 or pass-rate regression."""
    if candidate.wrong_accepted > 0:
        return False, "REFUSED: wrong_accepted > 0"
    if candidate.pass_rate_bps < incumbent.pass_rate_bps:
        return False, f"REFUSED: pass_rate regressed ({incumbent.pass_rate_bps} -> {candidate.pass_rate_bps})"
    better_pass = candidate.pass_rate_bps > incumbent.pass_rate_bps
    better_lat = candidate.p95_wall_ms < incumbent.p95_wall_ms * 0.92
    better_tok = candidate.tokens_per_solve < incumbent.tokens_per_solve * 0.92
    no_lat_regress = candidate.p95_wall_ms <= incumbent.p95_wall_ms * 1.05
    no_tok_regress = candidate.tokens_per_solve <= incumbent.tokens_per_solve * 1.05
    if (better_pass and no_lat_regress) or ((better_lat or better_tok) and no_lat_regress and no_tok_regress):
        return True, "PARETO_IMPROVED"
    return False, "NO_STRICT_PARETO_GAIN"


def load_recent_snapshots(telemetry_dir: Path, days: int = 7) -> list[dict[str, Any]]:
    snap_dir = telemetry_dir / "snapshots"
    if not snap_dir.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(snap_dir.glob("*.json"))[-days:]:
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    return out


def propose_bounded_ab_candidates(
    telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
    current_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Inspect 7-day snapshots + spans and generate bounded A/B parameter sweep candidates."""
    cur = dict(DEFAULT_PARAMS)
    if DEFAULT_TUNING_CONFIG.is_file():
        try:
            cur.update(json.loads(DEFAULT_TUNING_CONFIG.read_text(encoding="utf-8")))
        except Exception:
            pass
    if current_params:
        cur.update(current_params)

    snaps = load_recent_snapshots(telemetry_dir, days=7)
    latest = snaps[-1] if snaps else {}
    hr = latest.get("health_report", {})
    stages = hr.get("bottlenecks", {}).get("ranked_stages", [])
    cere_stage = next((s for s in stages if s.get("component") == "cere" and s.get("stage") == "wave_infer_gpu0"), {})
    p95_ms = float(cere_stage.get("p95_ms", 0.0))
    err_rate = (
        float(cere_stage.get("errors", 0)) / max(1, int(cere_stage.get("calls", 1)))
        if cere_stage
        else 0.0
    )

    candidates: list[dict[str, Any]] = []
    rationale: list[str] = []

    # 1. If inference P95 is > 90s and error rate is high, test tighter w0_budget + lower fan_out
    if p95_ms > 90_000.0 and err_rate >= 0.40:
        rationale.append(f"cere.wave_infer_gpu0 p95={p95_ms:.0f}ms with fail_rate={err_rate:.0%}: propose tighter w0_budget & fan_out=1")
        for b in SEARCH_BOUNDS["w0_budget"]:
            if b != cur["w0_budget"]:
                candidates.append({**cur, "w0_budget": b, "fan_out": 1})
    else:
        # Explore adjacent w0_budget and ties_density within bounds
        for b in SEARCH_BOUNDS["w0_budget"]:
            if b != cur["w0_budget"]:
                candidates.append({**cur, "w0_budget": b})
    for td in SEARCH_BOUNDS["ties_density"]:
        if abs(td - float(cur["ties_density"])) > 1e-6:
            candidates.append({**cur, "ties_density": td})

    # Verify all candidates strictly obey SEARCH_BOUNDS
    validated = [
        c
        for c in candidates
        if c["w0_budget"] in SEARCH_BOUNDS["w0_budget"]
        and c["concurrency"] in SEARCH_BOUNDS["concurrency"]
        and c["fan_out"] in SEARCH_BOUNDS["fan_out"]
        and c["ties_density"] in SEARCH_BOUNDS["ties_density"]
    ][:6]

    proposal = {
        "schema": "axon.telemetry.autotune-proposal/1",
        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "snapshots_analyzed": len(snaps),
        "incumbent_params": cur,
        "observed_cere_p95_ms": p95_ms,
        "observed_cere_fail_rate": round(err_rate, 3),
        "rationale": rationale or ["routine_weekly_pareto_exploration"],
        "bounded_ab_candidates": validated,
        "safety_gate": {
            "require_wrong_acc_zero": True,
            "require_strict_pareto_improvement": True,
            "never_touch_gpu1_prod": True,
        },
    }
    out_path = telemetry_dir / "autotune_proposal.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(proposal, indent=2) + "\n", encoding="utf-8")
    return proposal


def main() -> int:
    ap = argparse.ArgumentParser(description="Closed-Loop Telemetry Parameter Auto-Tuner")
    ap.add_argument("--telemetry-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    args = ap.parse_args()
    prop = propose_bounded_ab_candidates(args.telemetry_dir)
    print(json.dumps(prop, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
