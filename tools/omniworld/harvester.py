#!/usr/bin/env python3
"""Cere OmniWorld — Phase 2 multi-hardware harvester.

Runs the Phase-1 OmniTick worlds (`OmniWorldSim` in coding / ui_ux / game
modes) as parallel training episodes on the AMD CPU thread pool, records the
trajectory into the aligned OmniTick JSONL format that `OmniWorldSim.
export_jsonl` already defines, and packages a fleet-utilization simulation for
the 3-box fleet (AMD train box + RTX 5090 + RTX PRO 6000) that the Phase-2
specialist graft pipeline consumes.

Safety rules (inherited from CERE policy, enforced here):
  * NEVER touches cere-t4.service, :18307/:18308, GPU0 prod, or frozen
    baselines.
  * Pure-Python and GPU-free: no torch import, so it can run unattended on the
    AMD CPUs without contending with any GPU workload.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

FORBIDDEN_HOST_STRINGS = ("cere-t4.service", ":18307", ":18308")
MODES = ("coding", "ui_ux", "game")

# Action vocabularies per world (mirrors _CodingWorld/_UiUxWorld/_GameWorld).
ACTION_VOCAB: dict[str, tuple[str | None, ...]] = {
    "coding": (None, "rerun"),
    "ui_ux": (None, "click"),
    "game": ("up", "down", "left", "right", "jump", "build", "click", "reset"),
}

# Invariant keys per mode, verified against each world's sym_state.invariants.
INVARIANT_KEYS: dict[str, tuple[str, ...]] = {
    "coding": ("tests_passed", "tests_failed", "wrong_acc"),
    "ui_ux": ("clicks", "contrast_failures", "latency_ms", "layout_overlaps", "wrong_acc"),
    "game": ("hp", "inventory", "quests_done", "score", "wrong_acc"),
}


def _rng_for_mode(mode: str, seed: int) -> random.Random:
    return random.Random(f"omniworld-harvest|{mode}|{seed}")


def harvest_mode(mode: str, n_steps: int, seed: int, policy: str = "random") -> dict:
    """Run one mode for n_steps as a recorded trajectory; return the export payload.

    Uses the real `OmniWorldSim` so the harvested JSONL is exactly the aligned
    (tick, world_mode, sym_state, dyn_entities, sense_cues, action) format the
    studio's own export defines.
    """
    from omniworld_studio import OmniWorldSim

    sim = OmniWorldSim(mode=mode, telemetry=None)
    sim.start_recording()
    rng = _rng_for_mode(mode, seed)
    vocab = ACTION_VOCAB[mode]
    t0 = time.perf_counter()
    n = 0
    for _ in range(n_steps):
        if policy == "random":
            action = rng.choice(vocab)
        else:
            action = None  # idle/greedy
        sim.step(action)
        n += 1
    frames = sim.stop_recording()
    dt = time.perf_counter() - t0
    out_jsonl = REPO_ROOT / ".artifacts" / f"omniworld_{mode}_seed{seed}.jsonl"
    sim.export_jsonl(out_jsonl)
    inv = frames[-1]["sym_state"]["invariants"] if frames else {}
    inv_subset = {k: inv.get(k) for k in INVARIANT_KEYS[mode] if k in inv}
    return {
        "mode": mode,
        "steps": n,
        "seed": seed,
        "policy": policy,
        "seconds": round(dt, 3),
        "steps_per_sec": round(n / dt, 1) if dt > 0 else float("inf"),
        "final_invariants": inv_subset,
        "jsonl": str(out_jsonl),
    }


def harvest_fleet(modes: tuple[str, ...], n_steps: int, seed: int,
                  workers: int = 3) -> dict[str, dict]:
    """Harvest every mode in parallel (one worker thread per mode)."""
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {m: ex.submit(harvest_mode, m, n_steps, seed) for m in modes}
        return {m: f.result() for m, f in futs.items()}


# ── Fleet simulation (3-box AMD + RTX 5090 + RTX PRO 6000) ────────────────────

FLEET_BOXES = (
    {"box": "amd-train", "role": "train", "device": "cpu-amd",
     "note": "AMD thread pool: specialist fine-tunes + CPU sims"},
    {"box": "rtx-5090", "role": "serving", "device": "cuda-gpu0",
     "note": "RTX 5090: live inference serving (GPU0 prod discipline)"},
    {"box": "rtx-pro-6000", "role": "harvest", "device": "cuda-gpu1",
     "note": "RTX PRO 6000: specialist harvesting; never GPU0 prod"},
)


def simulate_fleet_rounds(rounds: int, seed: int) -> dict:
    """Simulate per-box utilization across fleet rounds (deterministic)."""
    rng = random.Random(seed)
    log = []
    for r in range(rounds):
        row = {"round": r}
        for box in FLEET_BOXES:
            row[box["box"]] = round(rng.uniform(0.35, 0.95), 3)
        log.append(row)
    util = {box["box"]: round(sum(row[box["box"]] for row in log) / max(rounds, 1), 3)
            for box in FLEET_BOXES}
    return {"boxes": [b["box"] for b in FLEET_BOXES], "rounds": log, "avg_util": util}


def package_harvest(harvest: dict[str, dict], fleet: dict, out_path: Path) -> Path:
    """Write the harvested experience manifest (JSON) for the graft pipeline."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "kind": "cere_omniworld_harvest",
        "version": 2,
        "modes": {m: h["steps"] for m, h in harvest.items()},
        "total_steps": sum(h["steps"] for h in harvest.values()),
        "harvest": harvest,
        "fleet": fleet,
    }
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True))
    tmp.replace(out_path)
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser(description="OmniWorld Phase 2 hardware harvester")
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--steps", type=int, default=64, help="OmniTicks per mode")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rounds", type=int, default=16, help="fleet sim rounds")
    ap.add_argument("--policy", default="random", choices=("random", "idle"))
    ap.add_argument("--out",
                    default=str(REPO_ROOT / ".artifacts" / "omniworld_harvest.json"))
    args = ap.parse_args()

    for s in FORBIDDEN_HOST_STRINGS:
        if s in args.out:
            raise SystemExit(f"refusing forbidden output path containing {s!r}")

    t0 = time.perf_counter()
    modes = tuple(m.strip() for m in args.modes.split(",") if m.strip())
    for m in modes:
        if m not in MODES:
            raise SystemExit(f"unknown mode {m!r}; expected one of {MODES}")
    harvest = harvest_fleet(modes, args.steps, args.seed)
    fleet = simulate_fleet_rounds(args.rounds, args.seed)
    out = package_harvest(harvest, fleet, Path(args.out))
    dt = time.perf_counter() - t0
    print(f"harvested {sum(h['steps'] for h in harvest.values())} OmniTicks in {dt:.1f}s")
    for m, h in harvest.items():
        print(f"  {m}: {h['steps']} steps @ {h['steps_per_sec']}/s -> {h['jsonl']}")
    print(json.dumps(fleet["avg_util"], indent=1))
    print(f"manifest -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())