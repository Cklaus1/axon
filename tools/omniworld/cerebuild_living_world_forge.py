#!/usr/bin/env python3
"""cerebuild_living_world_forge.py: Deterministic living-world procedural state forge."""
from __future__ import annotations
import json, sys
from typing import Any

def forge_world_tick(state: dict[str, Any], tick: int) -> dict[str, Any]:
    if not isinstance(state, dict) or not isinstance(tick, int) or tick < 0: raise ValueError("bad world tick")
    energy = float(state.get("energy", 100.0))
    entropy = float(state.get("entropy", 0.0)) + 0.1 * (tick + 1)
    energy = max(0.0, energy - 0.5 * (tick + 1))
    return {"ok": True, "tick": tick, "energy": round(energy, 4), "entropy": round(entropy, 4)}

def run_self_test() -> dict[str, Any]:
    s = {"energy": 100.0, "entropy": 0.0}
    r = forge_world_tick(s, 3)
    assert r["ok"] and r["energy"] == 98.0 and abs(r["entropy"] - 0.1 * (3 + 1)) < 1e-9
    return {"self_test": "PASS", "passed": 1, "failed": 0}

def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--self-test" in argv: print(json.dumps(run_self_test())); return 0
    if len(argv) < 2: print("usage: cerebuild_living_world_forge.py <state.json> <tick> [out.json]"); return 2
    with open(argv[1], "r", encoding="utf-8") as f: state = json.load(f)
    tick = int(argv[2])
    out = json.dumps(forge_world_tick(state, tick), ensure_ascii=False)
    if len(argv) >= 4:
        with open(argv[3], "w", encoding="utf-8") as f: f.write(out)
    else: print(out)
    return 0

if __name__ == "__main__": sys.exit(main())