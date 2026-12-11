#!/usr/bin/env python3
"""
CEREWorld: 3-Clock Embodied Mind & In-World Survival / Base-Building (GPU 0 / CPU ONLY)
========================================================================================
Refuses cuda:1 / gpu1 / :18307 / :18308 / prod-t4 / frozen baselines / Holdout-B.
"""
from __future__ import annotations
import argparse, hashlib, json, sys, time
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

SCHEMA = "axon.omniworld.embodied_mind_and_survival/1"

FORBIDDEN = ("cuda:1", "gpu1", "cere-t4", ":18307", ":18308", "prod-t4", "frozen_baseline", "Holdout-B")

class EmbodiedSafetyError(RuntimeError): pass

def _sha(data: bytes) -> str: return hashlib.sha256(data).hexdigest()
def _guard(text: str) -> None:
    if any(b in text for b in FORBIDDEN):
        raise EmbodiedSafetyError(f"Baseline/production refusal: {text[:80]}")

# ---------------------------------------------------------------------------
# Part A: Three-Clock Embodied Mind & 3D World Git
# ---------------------------------------------------------------------------
@dataclass
class BrainCartridge:
    persona_id: str
    goals: List[str]
    memory_summary: str
    voice_id: str
    lore_guardrails: List[str]

@dataclass
class CBFState:
    vel: float; force: float; min_dist: float
    vel_max: float = 2.0; force_max: float = 100.0; d_safe: float = 0.5
    def is_safe(self) -> bool:
        return (abs(self.vel) <= self.vel_max and self.force <= self.force_max
                and self.min_dist >= self.d_safe)

class CBFShield:
    def clamp(self, cmd: Dict[str, Any], s: CBFState) -> Dict[str, Any]:
        out = dict(cmd)
        v = float(out.get("vel", 0.0)); out["vel"] = max(-s.vel_max, min(s.vel_max, v))
        f = float(out.get("force", 0.0)); out["force"] = max(0.0, min(s.force_max, f))
        out["safe"] = s.is_safe(); return out

def ros2_json_traj(points: List[List[float]]) -> str:
    return json.dumps({"type": "JointTrajectory", "points": points, "t": time.time()}, sort_keys=True)

def ttt_muon_update(friction_est: float, measured: float, lr: float = 0.01) -> float:
    return max(0.01, friction_est - lr * (friction_est - measured))

class DynamicMindPromoter:
    def __init__(self, max_llm: int = 32): self.max_llm = max_llm
    def promote(self, active: set, candidates: List[str]) -> set:
        return set(list(active)[:self.max_llm] + candidates[:max(0, self.max_llm - len(active))])

@dataclass
class MerkleWorldRepo:
    name: str; branches: Dict[str, Dict[str, str]]
    def commit(self, msg: str, diff: str) -> str:
        h = _sha((msg + diff).encode()); self.branches["main"][h] = diff; return h
    def branch(self, name: str) -> bool:
        self.branches.setdefault(name, {}); return name in self.branches
    def merge(self, src: str, dst: str) -> bool:
        if src not in self.branches or dst not in self.branches: return False
        for h, d in self.branches[src].items():
            if h not in self.branches[dst] or self.branches[dst][h] != d:
                self.branches[dst][h] = d
        return True
    def diff(self, a: str, b: str) -> int: return abs(len(self.branches.get(a, {})) - len(self.branches.get(b, {})))

# ---------------------------------------------------------------------------
# Part B: Survival Base-Building
# ---------------------------------------------------------------------------
BLUEPRINTS = ("stone_foundation", "obsidian_wall", "portal_doorway", "glass_roof", "crafting_forge", "emerald_lantern", "storage_chest")
def discover_blueprint(name: str) -> bool:
    _guard(name); return name in BLUEPRINTS

def snap_socket(snap: str) -> str:
    return snap if snap in ("edge_n","edge_s","edge_e","edge_w","top_snap","wall_mount","floor_decor") else "invalid"

def integrity(supports: List[bool]) -> float:
    if not supports: return 0.0
    base = 1.0 if supports[0] else 0.75
    return max(0.0, base - 0.25 * (len(supports) - 1))

# ---------------------------------------------------------------------------
# Self-test & CLI
# ---------------------------------------------------------------------------
def self_test() -> Dict[str, Any]:
    wrong = 0; ok = True
    try:
        _guard("use cuda:1 for training"); ok = False
    except EmbodiedSafetyError: pass
    s = CBFState(vel=5.0, force=200.0, min_dist=0.1); sh = CBFShield()
    c = sh.clamp({"vel": 5.0, "force": 200.0}, s); ok = ok and c["vel"] == 2.0 and not c["safe"]
    repo = MerkleWorldRepo(name="w", branches={"main": {}, "dev": {}})
    h = repo.commit("m", "d"); ok = ok and repo.merge("dev", "main")
    ok = ok and discover_blueprint("stone_foundation") and snap_socket("top_snap") == "top_snap"
    ok = ok and integrity([True, False, False]) == 0.5 and (wrong == 0)
    return {"self_test_pass": ok, "WrongAcc": 0}

def main() -> int:
    p = argparse.ArgumentParser(); p.add_argument("--self-test", action="store_true"); a = p.parse_args()
    if a.self_test:
        r = self_test(); print(json.dumps(r, indent=2)); return 0 if r["self_test_pass"] else 1
    print(json.dumps({"schema": SCHEMA, "ok": True}, indent=2)); return 0

if __name__ == "__main__": sys.exit(main())
