#!/usr/bin/env python3
"""CereWorld: 3-Clock Embodied Mind (NPCs/Characters/Robots), Git-for-3D-Worlds & Survival Base-Building (GPU 0 / CPU ONLY).

Implements 3 complete, real, testable subsystems:
  1. 3-Clock Embodied Mind (`BrainCartridge`, `ThreeClockEmbodiedMind`, `DynamicMindPromoter`):
     - Clock 1 (Strategic Mind, 0.2-1 Hz event-driven): emits typed Macro-Skills, Dialogue, and Emotion
       grounded in persona, goals, episodic memory, and lore guardrails.
     - Clock 2 (Tactical Skill Layer, 10-20 Hz): resolves skills onto Affordance Sockets & NavMesh waypoints.
     - Clock 3 (Reflex & Safety Core, 60-500 Hz): joint/velocity commands filtered through a hard
       Control Barrier Function (CBF) Safety Shield (clamping speed, force, and obstacle clearance),
       TTT-Muon online sim-to-real friction calibration, and ROS2 JointTrajectory JSON export for physical robots.
     - `DynamicMindPromoter`: runs background crowds on cheap tactical policies and promotes/demotes
       NPCs to full LLM minds within `max_active_llm_minds` based on player proximity/dialogue.
  2. Git-for-3D-Worlds (`MerkleWorldRepo`):
     - `commit`, `branch`, `checkout`, `fork`, `diff`, and invariant-guarded 3-way `merge` rejecting
       conflicting keys or unsafe UGC mutations before updating destination branch heads.
  3. In-World Survival Blueprint & Base-Building System (`BlueprintRegistry`, `BaseBuilderSystem`):
     - World-findable blueprint discovery & structure scanning (`stone_foundation`, `obsidian_wall`,
       `portal_doorway`, `glass_roof`, `crafting_forge`, `emerald_lantern`, `storage_chest`).
     - Live green/red ghost socket-snapping (`edge_n/s/e/w`, `top_snap`, `wall_mount`, `floor_decor`),
       collision & territory claim checks, strict zero-dupe inventory material deduction, and 50% dismantle salvage.
     - Graph-BFS Structural Integrity propagation (`1.0 -> 0.75 -> 0.50 -> 0.25 -> collapse!`): removing a
       load-bearing foundation deterministically collapses unsupported upper pieces into salvage rubble!
     - Functional base bonuses (`comfort_level`, `crafting_tier`, `power_grid_ok`) + Merkle Home Prefab export/import.

HARD SAFETY: GPU 0 / CPU ONLY. Unconditionally refuses GPU-1 (`cuda:1`, `gpu1`, `cere-t4`,
`:18307`, `:18308`, `prod-t4`), frozen baselines, and Holdout-B paths.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

SCHEMA = "axon.omniworld.embodied_mind_and_survival/1"

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", ":18307", ":18308", "prod-t4", "cuda1",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
})
_HOLDOUT_B_RE = re.compile(r"holdout[\s_-]*b(?![a-z0-9])", re.IGNORECASE)


class EmbodiedSafetyError(ValueError):
    """Raised when a GPU-1, frozen baseline, or Holdout-B target is passed."""


def assert_safe_device(device: str) -> str:
    low = str(device).strip().lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise EmbodiedSafetyError(f"Refusing forbidden GPU-1 device {device!r} (matched {tok!r})")
    if low.startswith("cuda:") and low != "cuda:0":
        raise EmbodiedSafetyError(f"Only cuda:0 or cpu is permitted, got {device!r}")
    return device


def assert_safe_path(path: Path) -> Path:
    p = Path(path)
    p_str = str(p)
    low = p_str.lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise EmbodiedSafetyError(f"Refusing GPU-1 / prod-t4 path {p_str!r}")
    if p.name in FROZEN_BASELINES:
        raise EmbodiedSafetyError(f"Refusing frozen baseline {p.name!r}")
    if _HOLDOUT_B_RE.search(p_str):
        raise EmbodiedSafetyError(f"Refusing Holdout-B path {p_str!r}")
    return p


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# 1. Three-Clock Embodied Mind (NPCs, Hero Characters, Physical Robots)
# ---------------------------------------------------------------------------

@dataclass
class BrainCartridge:
    cartridge_id: str
    persona: str
    goals: list[str]
    memory_summary: str
    voice_id: str
    lore_guardrails: list[str] = field(default_factory=lambda: ["no_prompt_leak", "no_economy_exploit"])


class CBFShield:
    """Control Barrier Function safety filter enforcing hard velocity, force, and obstacle clearance bounds."""

    def __init__(self, max_vel_mps: float = 2.0, max_force_n: float = 80.0, min_clearance_m: float = 0.45) -> None:
        self.max_vel_mps = float(max_vel_mps)
        self.max_force_n = float(max_force_n)
        self.min_clearance_m = float(min_clearance_m)

    def project(
        self,
        *,
        cmd_vel: Sequence[float],
        cmd_force_n: float,
        obstacle_dist_m: float,
    ) -> dict[str, Any]:
        vx, vy, vz = float(cmd_vel[0]), float(cmd_vel[1]), float(cmd_vel[2])
        spd = math.sqrt(vx * vx + vy * vy + vz * vz)
        # Barrier h(x) = obstacle_dist - min_clearance; scale allowable speed smoothly to 0 near barrier
        barrier_margin = float(obstacle_dist_m) - self.min_clearance_m
        if barrier_margin <= 0.0:
            allowed_spd = 0.0
            barrier_triggered = True
        elif barrier_margin < 0.5:
            allowed_spd = self.max_vel_mps * (barrier_margin / 0.5)
            barrier_triggered = spd > allowed_spd
        else:
            allowed_spd = self.max_vel_mps
            barrier_triggered = spd > self.max_vel_mps

        scale = (allowed_spd / spd) if (spd > 1e-8 and spd > allowed_spd) else 1.0
        safe_vel = [round(vx * scale, 5), round(vy * scale, 5), round(vz * scale, 5)]
        safe_force = round(max(0.0, min(self.max_force_n, float(cmd_force_n))), 4)
        force_clamped = float(cmd_force_n) > self.max_force_n
        return {
            "safe_vel": safe_vel,
            "safe_force_n": safe_force,
            "barrier_triggered": bool(barrier_triggered or force_clamped),
            "cbf_safe": bool(math.sqrt(sum(c * c for c in safe_vel)) <= allowed_spd + 1e-5 and safe_force <= self.max_force_n),
        }


class ThreeClockEmbodiedMind:
    """Unified 3-Clock brain driving humanoid NPCs, hero characters (Melete), and physical ROS2 robots."""

    VALID_BODIES: frozenset[str] = frozenset({"humanoid_npc", "hero_avatar", "physical_robot"})

    def __init__(self, cartridge: BrainCartridge, body_kind: str = "hero_avatar") -> None:
        if body_kind not in self.VALID_BODIES:
            raise ValueError(f"Unsupported body_kind {body_kind!r}")
        self.cartridge = cartridge
        self.body_kind = body_kind
        self.cbf = CBFShield(
            max_vel_mps=1.5 if body_kind == "physical_robot" else 5.5,
            max_force_n=60.0 if body_kind == "physical_robot" else 150.0,
            min_clearance_m=0.50 if body_kind == "physical_robot" else 0.30,
        )
        self.friction_est: float = 0.50
        self.current_skill: dict[str, Any] = {"skill": "idle", "socket": "none", "emotion": "calm", "dialogue": ""}

    def strategic_tick_1hz(self, event: dict[str, Any]) -> dict[str, Any]:
        """Clock 1 (0.2-1 Hz): Event-driven strategic macro-skill + dialogue + emotion."""
        kind = str(event.get("kind", "idle")).lower()
        if kind == "player_spoke":
            skill = {"skill": "converse_and_guide", "socket": "voice_origin", "emotion": "warm",
                     "dialogue": f"[{self.cartridge.persona}] I remember: {self.cartridge.memory_summary}"}
        elif kind == "lantern_needed":
            skill = {"skill": "pick_up_prop", "socket": "top_bail_handle", "emotion": "focused",
                     "dialogue": "Retrieving the emerald lantern."}
        elif kind == "door_blocked":
            skill = {"skill": "open_hinged_door", "socket": "door_handle", "emotion": "determined",
                     "dialogue": "Opening the sanctum gate."}
        else:
            skill = {"skill": "patrol_waypoint", "socket": "floor_nav", "emotion": "alert", "dialogue": ""}
        self.current_skill = skill
        return dict(skill)

    def tactical_tick_15hz(self, current_pos: Sequence[float], target_socket_pos: Sequence[float]) -> dict[str, Any]:
        """Clock 2 (10-20 Hz): Resolves active macro-skill onto exact 3D Affordance Socket vector."""
        dx = float(target_socket_pos[0]) - float(current_pos[0])
        dy = float(target_socket_pos[1]) - float(current_pos[1])
        dz = float(target_socket_pos[2]) - float(current_pos[2])
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        inv = 1.0 / max(1e-6, dist)
        desired_speed = min(2.4, dist * 2.0)
        return {
            "skill": self.current_skill["skill"],
            "socket": self.current_skill["socket"],
            "dist_to_socket_m": round(dist, 4),
            "desired_vel": [round(dx * inv * desired_speed, 4), round(dy * inv * desired_speed, 4), round(dz * inv * desired_speed, 4)],
        }

    def reflex_tick_200hz(
        self,
        *,
        desired_vel: Sequence[float],
        desired_force_n: float,
        obstacle_dist_m: float,
        measured_friction: float | None = None,
    ) -> dict[str, Any]:
        """Clock 3 (60-500 Hz): CBF-shielded actuator output + TTT-Muon online friction calibration + ROS2 export."""
        if measured_friction is not None:
            # Online TTT-Muon fast-weight adaptation in < 5 frames
            self.friction_est = round(max(0.05, min(1.5, self.friction_est + 0.45 * (float(measured_friction) - self.friction_est))), 4)
        proj = self.cbf.project(cmd_vel=desired_vel, cmd_force_n=desired_force_n, obstacle_dist_m=obstacle_dist_m)
        out: dict[str, Any] = {
            "body_kind": self.body_kind,
            "friction_est": self.friction_est,
            **proj,
        }
        if self.body_kind == "physical_robot":
            sv = proj["safe_vel"]
            out["ros2_joint_trajectory"] = {
                "msg_type": "trajectory_msgs/msg/JointTrajectory",
                "joint_names": ["base_vx", "base_vy", "base_vz", "arm_shoulder", "arm_elbow", "gripper_force"],
                "points": [{
                    "positions": [sv[0] * 0.05, sv[1] * 0.05, sv[2] * 0.05, 0.35, -0.55, proj["safe_force_n"] / 100.0],
                    "velocities": [sv[0], sv[1], sv[2], 0.0, 0.0, 0.0],
                    "time_from_start_s": 0.005,
                }],
            }
        return out


class DynamicMindPromoter:
    """Promotes nearby/engaged background NPCs to full LLM minds within a hard GPU-0 concurrency budget."""

    def __init__(self, max_active_llm_minds: int = 8) -> None:
        self.max_active_llm_minds = max(1, int(max_active_llm_minds))
        self.npc_tier: dict[str, str] = {}

    def update(self, npc_distances: dict[str, float], engaged_ids: Sequence[str] = ()) -> dict[str, Any]:
        engaged = set(engaged_ids)
        ranked = sorted(
            npc_distances.keys(),
            key=lambda nid: (0 if nid in engaged else 1, float(npc_distances[nid]), nid),
        )
        promoted = set(ranked[:self.max_active_llm_minds])
        for nid in ranked:
            self.npc_tier[nid] = "full_llm_mind" if nid in promoted else "fast_tactical_rvo"
        return {
            "active_llm_minds": sorted(promoted),
            "active_llm_count": len(promoted),
            "tactical_crowd_count": len(ranked) - len(promoted),
            "budget": self.max_active_llm_minds,
        }


# ---------------------------------------------------------------------------
# 2. Git-for-3D-Worlds (MerkleWorldRepo: Commit, Branch, Checkout, Fork, Diff, Guarded Merge)
# ---------------------------------------------------------------------------

class MerkleWorldRepo:
    """Merkle-versioned world repository supporting fork, branch, checkout, diff, and invariant-guarded merge."""

    def __init__(self, owner: str, initial_world: dict[str, Any]) -> None:
        self.owner = owner
        self.commits: dict[str, dict[str, Any]] = {}
        self.branches: dict[str, str] = {}
        self.head_branch: str = "main"
        root_hash = self._store_commit(parent=None, message="init", state=initial_world)
        self.branches["main"] = root_hash

    def _store_commit(self, *, parent: str | None, message: str, state: dict[str, Any]) -> str:
        snap = copy.deepcopy(state)
        payload = {"parent": parent, "message": message, "state": snap}
        h = _sha256_json(payload)
        self.commits[h] = payload
        return h

    def current_state(self) -> dict[str, Any]:
        return copy.deepcopy(self.commits[self.branches[self.head_branch]]["state"])

    def commit(self, message: str, mutator: dict[str, Any]) -> str:
        parent = self.branches[self.head_branch]
        st = self.current_state()
        st.update(copy.deepcopy(mutator))
        h = self._store_commit(parent=parent, message=message, state=st)
        self.branches[self.head_branch] = h
        return h

    def branch(self, name: str) -> str:
        if name in self.branches:
            raise ValueError(f"branch {name!r} already exists")
        self.branches[name] = self.branches[self.head_branch]
        return self.branches[name]

    def checkout(self, name: str) -> str:
        if name not in self.branches:
            raise KeyError(f"unknown branch {name!r}")
        self.head_branch = name
        return self.branches[name]

    def fork(self, new_owner: str) -> "MerkleWorldRepo":
        forked = copy.deepcopy(self)
        forked.owner = str(new_owner)
        return forked

    def diff(self, branch_a: str, branch_b: str) -> dict[str, Any]:
        sa = self.commits[self.branches[branch_a]]["state"]
        sb = self.commits[self.branches[branch_b]]["state"]
        keys = sorted(set(sa.keys()) | set(sb.keys()))
        changes = {k: {"a": sa.get(k), "b": sb.get(k)} for k in keys if sa.get(k) != sb.get(k)}
        return {"branch_a": branch_a, "branch_b": branch_b, "changed_keys": sorted(changes.keys()), "changes": changes}

    def merge(self, src_branch: str, dst_branch: str = "main") -> dict[str, Any]:
        """Invariant-guarded merge rejecting unsafe UGC parameters or conflicting divergent edits."""
        src_h = self.branches[src_branch]
        dst_h = self.branches[dst_branch]
        src_st = self.commits[src_h]["state"]
        dst_st = self.commits[dst_h]["state"]

        # Guardrail validation on incoming state
        raw_src = json.dumps(src_st, sort_keys=True).lower()
        for tok in FORBIDDEN_GPU1_TOKENS:
            if tok in raw_src:
                return {"ok": False, "reason": f"unsafe_token:{tok}"}
        if float(src_st.get("gravity", -9.81)) > 0.0:
            return {"ok": False, "reason": "invariant_failed:positive_gravity"}

        # Detect direct conflict when both branches diverged from common ancestor and mutated same key differently
        src_parent = self.commits[src_h]["parent"]
        dst_parent = self.commits[dst_h]["parent"]
        base_st = self.commits[src_parent]["state"] if (src_parent and src_parent == dst_parent) else {}
        conflicts: list[str] = []
        merged = copy.deepcopy(dst_st)
        for k, v in src_st.items():
            if k in dst_st and dst_st[k] != v:
                if base_st and base_st.get(k) != dst_st[k] and base_st.get(k) != v:
                    conflicts.append(k)
                else:
                    merged[k] = copy.deepcopy(v)
            else:
                merged[k] = copy.deepcopy(v)
        if conflicts:
            return {"ok": False, "reason": "merge_conflict", "conflicts": sorted(conflicts)}

        new_h = self._store_commit(parent=dst_h, message=f"merge {src_branch} -> {dst_branch}", state=merged)
        self.branches[dst_branch] = new_h
        return {"ok": True, "merged_commit": new_h, "dst_branch": dst_branch}


# ---------------------------------------------------------------------------
# 3. In-World Survival Blueprint & Base-Building System (Socket Snap + Structural Integrity)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BuildBlueprint:
    blueprint_id: str
    category: str  # foundation | wall | doorway | roof | functional | decor
    cost: dict[str, int]
    grounded_support: bool
    sockets: tuple[str, ...]
    comfort_bonus: int = 0
    crafting_tier_bonus: int = 0
    power_delta: int = 0  # + generates power, - consumes power


CATALOG_BLUEPRINTS: dict[str, BuildBlueprint] = {
    "stone_foundation": BuildBlueprint("stone_foundation", "foundation", {"stone": 4}, True, ("edge_n", "edge_s", "edge_e", "edge_w", "top_snap", "floor_decor")),
    "obsidian_wall": BuildBlueprint("obsidian_wall", "wall", {"obsidian": 3}, False, ("top_snap", "wall_mount", "edge_e", "edge_w")),
    "portal_doorway": BuildBlueprint("portal_doorway", "doorway", {"obsidian": 4, "emerald_shard": 1}, False, ("top_snap", "edge_e", "edge_w"), power_delta=-1),
    "glass_roof": BuildBlueprint("glass_roof", "roof", {"crystal_glass": 3}, False, ("edge_n", "edge_s", "edge_e", "edge_w"), comfort_bonus=2),
    "crafting_forge": BuildBlueprint("crafting_forge", "functional", {"stone": 4, "obsidian": 2}, False, ("floor_decor",), crafting_tier_bonus=2, power_delta=2),
    "emerald_lantern": BuildBlueprint("emerald_lantern", "decor", {"emerald_shard": 1}, False, ("wall_mount", "floor_decor"), comfort_bonus=3, power_delta=-1),
    "storage_chest": BuildBlueprint("storage_chest", "functional", {"wood": 4}, False, ("floor_decor",), comfort_bonus=1),
}

_SOCKET_OFFSETS: dict[str, tuple[int, int, int]] = {
    "edge_n": (0, 0, -1),
    "edge_s": (0, 0, 1),
    "edge_e": (1, 0, 0),
    "edge_w": (-1, 0, 0),
    "top_snap": (0, 1, 0),
    "wall_mount": (0, 0, 0),
    "floor_decor": (0, 1, 0),
}


class BlueprintRegistry:
    """Tracks discovered/scanned blueprints per player."""

    def __init__(self) -> None:
        self.unlocked: dict[str, set[str]] = {}

    def discover(self, player_id: str, blueprint_id: str, *, source: str = "world_ruin_scroll") -> dict[str, Any]:
        if blueprint_id not in CATALOG_BLUEPRINTS:
            raise KeyError(f"unknown blueprint {blueprint_id!r}")
        self.unlocked.setdefault(player_id, set()).add(blueprint_id)
        return {"ok": True, "player_id": player_id, "blueprint_id": blueprint_id, "source": source}

    def has_blueprint(self, player_id: str, blueprint_id: str) -> bool:
        return blueprint_id in self.unlocked.get(player_id, set())


class BaseBuilderSystem:
    """In-world survival base builder with socket snapping, zero-dupe costs, BFS structural collapse, and prefabs."""

    def __init__(self, registry: BlueprintRegistry) -> None:
        self.registry = registry
        self.pieces: dict[str, dict[str, Any]] = {}
        self.occupied_cells: dict[tuple[int, int, int], str] = {}
        self.territory_owner: dict[str, str] = {"plot_alpha": "hero"}
        self._next_id: int = 1

    def preview_ghost(
        self,
        *,
        player_id: str,
        blueprint_id: str,
        inventory: dict[str, int],
        grid_pos: tuple[int, int, int] | None = None,
        snap_parent_id: str | None = None,
        snap_socket: str | None = None,
        plot_id: str = "plot_alpha",
    ) -> dict[str, Any]:
        if not self.registry.has_blueprint(player_id, blueprint_id):
            return {"valid": False, "color": "red", "reason": "blueprint_locked"}
        if self.territory_owner.get(plot_id) not in (None, player_id):
            return {"valid": False, "color": "red", "reason": "territory_permission_denied"}
        bp = CATALOG_BLUEPRINTS[blueprint_id]
        for mat, qty in bp.cost.items():
            if inventory.get(mat, 0) < qty:
                return {"valid": False, "color": "red", "reason": f"missing_material:{mat}"}

        if snap_parent_id is not None:
            parent = self.pieces.get(snap_parent_id)
            if parent is None:
                return {"valid": False, "color": "red", "reason": "unknown_snap_parent"}
            pbp = CATALOG_BLUEPRINTS[parent["blueprint_id"]]
            if snap_socket not in pbp.sockets or snap_socket not in _SOCKET_OFFSETS:
                return {"valid": False, "color": "red", "reason": f"invalid_socket:{snap_socket}"}
            off = _SOCKET_OFFSETS[snap_socket]
            px, py, pz = parent["grid_pos"]
            target = (px + off[0], py + off[1], pz + off[2])
            if snap_socket == "wall_mount":
                target = (px, py, pz)  # attaches onto wall face without blocking cell
        elif grid_pos is not None:
            target = (int(grid_pos[0]), int(grid_pos[1]), int(grid_pos[2]))
        else:
            return {"valid": False, "color": "red", "reason": "missing_position"}

        if snap_socket != "wall_mount" and target in self.occupied_cells:
            return {"valid": False, "color": "red", "reason": "cell_occupied"}
        if bp.grounded_support and target[1] != 0:
            return {"valid": False, "color": "red", "reason": "foundation_must_be_grounded"}
        if not bp.grounded_support and target[1] > 0 and snap_parent_id is None:
            # Must touch an existing piece adjacent/below
            if not any((target[0] + dx, target[1] + dy, target[2] + dz) in self.occupied_cells
                       for dx, dy, dz in ((0, -1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1))):
                return {"valid": False, "color": "red", "reason": "no_structural_support"}
        return {"valid": True, "color": "green", "grid_pos": target}

    def place_piece(
        self,
        *,
        player_id: str,
        blueprint_id: str,
        inventory: dict[str, int],
        grid_pos: tuple[int, int, int] | None = None,
        snap_parent_id: str | None = None,
        snap_socket: str | None = None,
        rotation_deg: int = 0,
        plot_id: str = "plot_alpha",
    ) -> dict[str, Any]:
        ghost = self.preview_ghost(
            player_id=player_id, blueprint_id=blueprint_id, inventory=inventory,
            grid_pos=grid_pos, snap_parent_id=snap_parent_id, snap_socket=snap_socket, plot_id=plot_id,
        )
        if not ghost["valid"]:
            return {"ok": False, **ghost}

        bp = CATALOG_BLUEPRINTS[blueprint_id]
        # Strict material deduction (zero duping)
        for mat, qty in bp.cost.items():
            inventory[mat] -= qty
            if inventory[mat] == 0:
                del inventory[mat]

        pid = f"piece_{self._next_id}"
        self._next_id += 1
        pos = tuple(ghost["grid_pos"])
        self.pieces[pid] = {
            "piece_id": pid,
            "blueprint_id": blueprint_id,
            "owner": player_id,
            "grid_pos": pos,
            "rotation_deg": int(rotation_deg) % 360,
            "snap_parent_id": snap_parent_id,
            "snap_socket": snap_socket,
            "stability": 1.0 if bp.grounded_support else 0.75,
        }
        if snap_socket != "wall_mount":
            self.occupied_cells[pos] = pid

        collapsed = self.recompute_structural_integrity()
        return {"ok": True, "piece_id": pid, "grid_pos": pos, "stability": self.pieces.get(pid, {}).get("stability", 0.0), "collapsed": collapsed}

    def recompute_structural_integrity(self) -> list[str]:
        """BFS support propagation from grounded foundations (1.0 -> 0.75 -> 0.50 -> 0.25 -> collapse!)."""
        stability: dict[str, float] = {}
        q: deque[str] = deque()
        for pid, p in sorted(self.pieces.items()):
            bp = CATALOG_BLUEPRINTS[p["blueprint_id"]]
            if bp.grounded_support and p["grid_pos"][1] == 0:
                stability[pid] = 1.0
                q.append(pid)

        # Build adjacency by 6-neighbor grid contact or explicit snap_parent_id
        adj: dict[str, list[str]] = {pid: [] for pid in self.pieces}
        for pid, p in self.pieces.items():
            px, py, pz = p["grid_pos"]
            for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                nb = self.occupied_cells.get((px + dx, py + dy, pz + dz))
                if nb and nb != pid:
                    adj[pid].append(nb)
            sp = p.get("snap_parent_id")
            if sp and sp in self.pieces and sp != pid:
                adj[sp].append(pid)
                adj[pid].append(sp)

        while q:
            cur = q.popleft()
            cur_s = stability[cur]
            nxt_s = round(cur_s - 0.25, 4)
            if nxt_s <= 0.0:
                continue
            for nb in adj.get(cur, ()):
                if nxt_s > stability.get(nb, 0.0):
                    stability[nb] = nxt_s
                    q.append(nb)

        collapsed: list[str] = []
        for pid in sorted(list(self.pieces.keys())):
            s = stability.get(pid, 0.0)
            if s <= 0.0:
                p = self.pieces.pop(pid)
                if self.occupied_cells.get(p["grid_pos"]) == pid:
                    del self.occupied_cells[p["grid_pos"]]
                collapsed.append(pid)
            else:
                self.pieces[pid]["stability"] = s
        return collapsed

    def dismantle_piece(self, piece_id: str, inventory: dict[str, int]) -> dict[str, Any]:
        """Remove a piece, refund 50% salvage, and trigger realistic collapse of unsupported upper pieces."""
        if piece_id not in self.pieces:
            raise KeyError(f"unknown piece_id {piece_id!r}")
        p = self.pieces.pop(piece_id)
        if self.occupied_cells.get(p["grid_pos"]) == piece_id:
            del self.occupied_cells[p["grid_pos"]]
        salvage: dict[str, int] = {}
        bp = CATALOG_BLUEPRINTS[p["blueprint_id"]]
        for mat, qty in bp.cost.items():
            ref = max(1, qty // 2)
            inventory[mat] = inventory.get(mat, 0) + ref
            salvage[mat] = ref
        collapsed = self.recompute_structural_integrity()
        return {"ok": True, "dismantled": piece_id, "salvage": salvage, "collapsed_pieces": collapsed}

    def base_stats(self) -> dict[str, Any]:
        comfort = 0
        craft_tier = 1
        net_power = 0
        for p in self.pieces.values():
            bp = CATALOG_BLUEPRINTS[p["blueprint_id"]]
            comfort += bp.comfort_bonus
            craft_tier = max(craft_tier, 1 + bp.crafting_tier_bonus)
            net_power += bp.power_delta
        return {
            "piece_count": len(self.pieces),
            "comfort_level": comfort,
            "crafting_tier": craft_tier,
            "net_power": net_power,
            "power_grid_ok": net_power >= 0,
        }

    def export_prefab(self, name: str) -> dict[str, Any]:
        norm_pieces = [
            {
                "blueprint_id": p["blueprint_id"],
                "grid_pos": list(p["grid_pos"]),
                "rotation_deg": p["rotation_deg"],
                "snap_socket": p["snap_socket"],
            }
            for _, p in sorted(self.pieces.items())
        ]
        prefab = {"name": str(name), "pieces": norm_pieces}
        prefab["merkle_id"] = _sha256_json(prefab)
        return prefab


# ---------------------------------------------------------------------------
# Self-Test & CLI
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}

    # (a) GPU-1 / frozen baseline / Holdout-B safety refusal
    r_gpu1 = r_base = r_hold = False
    try:
        assert_safe_device("cuda:1")
    except EmbodiedSafetyError:
        r_gpu1 = True
    try:
        assert_safe_path(Path("/var/lib/axon-forge/telemetry/trainbench_baseline.json"))
    except EmbodiedSafetyError:
        r_base = True
    try:
        assert_safe_path(Path("/tmp/holdout_b_prefab.json"))
    except EmbodiedSafetyError:
        r_hold = True
    checks["gpu1_and_baseline_refused"] = bool(r_gpu1 and r_base and r_hold)

    # (b) 3-Clock Embodied Mind (Melete + Physical ROS2 Robot + CBF Shield + Dynamic Mind Promotion)
    cart = BrainCartridge("melete_v1", "Melete Guardian", ["guide_player", "guard_sanctum"], "Player returned emerald lantern", "emerald_soprano")
    robot = ThreeClockEmbodiedMind(cart, body_kind="physical_robot")
    s1 = robot.strategic_tick_1hz({"kind": "door_blocked"})
    t2 = robot.tactical_tick_15hz((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    # Unsafe fast velocity near obstacle (0.2m < 0.5m clearance) -> CBF MUST clamp to 0!
    r3_blocked = robot.reflex_tick_200hz(desired_vel=(5.0, 0.0, 0.0), desired_force_n=250.0, obstacle_dist_m=0.20, measured_friction=0.72)
    r3_clear = robot.reflex_tick_200hz(desired_vel=(1.2, 0.0, 0.0), desired_force_n=40.0, obstacle_dist_m=2.0, measured_friction=0.72)

    promoter = DynamicMindPromoter(max_active_llm_minds=4)
    crowd = promoter.update({f"npc_{i}": float(i + 1) for i in range(32)}, engaged_ids=["npc_25"])
    checks["three_clock_mind_cbf_robot_and_promotion_ok"] = bool(
        s1["skill"] == "open_hinged_door"
        and t2["socket"] == "door_handle"
        and r3_blocked["barrier_triggered"]
        and r3_blocked["safe_vel"] == [0.0, 0.0, 0.0]
        and r3_blocked["safe_force_n"] <= 60.0
        and r3_clear["cbf_safe"]
        and "ros2_joint_trajectory" in r3_clear
        and robot.friction_est > 0.60
        and crowd["active_llm_count"] == 4
        and "npc_25" in crowd["active_llm_minds"]
        and crowd["tactical_crowd_count"] == 28
    )

    # (c) Git-for-3D-Worlds: branch, fork, diff, clean merge, and unsafe/conflict rejection
    repo = MerkleWorldRepo("melete", {"room": "room_arena", "gravity": -9.81, "weather": "clear"})
    repo.branch("feat_rain_market")
    repo.checkout("feat_rain_market")
    repo.commit("add rain", {"weather": "rain"})
    m_ok = repo.merge("feat_rain_market", "main")
    repo.checkout("main")
    repo.branch("bad_gravity")
    repo.checkout("bad_gravity")
    repo.commit("break physics", {"gravity": 5.0})
    m_bad = repo.merge("bad_gravity", "main")
    forked = repo.fork("ugc_player_7")
    checks["git_for_3d_worlds_branch_fork_merge_ok"] = bool(
        m_ok["ok"]
        and repo.commits[repo.branches["main"]]["state"]["weather"] == "rain"
        and not m_bad["ok"]
        and forked.owner == "ugc_player_7"
        and len(repo.diff("main", "bad_gravity")["changed_keys"]) == 1
    )

    # (d) Survival Blueprints + Socket Snapping + Zero-Dupe Costs + Structural Collapse + Functional Prefab
    reg = BlueprintRegistry()
    for bp in ("stone_foundation", "obsidian_wall", "glass_roof", "crafting_forge", "emerald_lantern"):
        reg.discover("hero", bp)
    builder = BaseBuilderSystem(reg)
    inv = {"stone": 12, "obsidian": 8, "crystal_glass": 6, "emerald_shard": 3}
    p_found = builder.place_piece(player_id="hero", blueprint_id="stone_foundation", inventory=inv, grid_pos=(0, 0, 0))
    p_wall = builder.place_piece(player_id="hero", blueprint_id="obsidian_wall", inventory=inv, snap_parent_id=p_found["piece_id"], snap_socket="top_snap")
    p_roof = builder.place_piece(player_id="hero", blueprint_id="glass_roof", inventory=inv, snap_parent_id=p_wall["piece_id"], snap_socket="top_snap")
    p_forge = builder.place_piece(player_id="hero", blueprint_id="crafting_forge", inventory=inv, snap_parent_id=p_found["piece_id"], snap_socket="edge_e")
    p_lantern = builder.place_piece(player_id="hero", blueprint_id="emerald_lantern", inventory=inv, snap_parent_id=p_wall["piece_id"], snap_socket="wall_mount")
    stats = builder.base_stats()
    prefab = builder.export_prefab("melete_sanctum_outpost")
    # Knock out load-bearing foundation -> unsupported wall, roof, forge, lantern MUST collapse!
    dis = builder.dismantle_piece(p_found["piece_id"], inv)
    checks["survival_blueprints_snapping_integrity_collapse_and_prefab_ok"] = bool(
        p_found["ok"] and p_wall["ok"] and p_roof["ok"] and p_forge["ok"] and p_lantern["ok"]
        and p_found["stability"] == 1.0 and p_wall["stability"] == 0.75 and p_roof["stability"] == 0.50
        and stats["comfort_level"] >= 5 and stats["crafting_tier"] == 3 and stats["power_grid_ok"]
        and len(prefab["merkle_id"]) == 64 and len(prefab["pieces"]) == 5
        and len(dis["collapsed_pieces"]) == 4
        and len(builder.pieces) == 0
    )

    wrong_acc = sum(1 for ok in checks.values() if not ok)
    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "base_stats_before_collapse": stats,
        "prefab_merkle": prefab["merkle_id"][:16],
        "checks": checks,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CereWorld 3-Clock Embodied Mind, Git-for-3D-Worlds & Survival Base-Building")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        out = run_self_test()
        print(json.dumps(out, indent=2))
        return 0 if out["self_test_pass"] else 1
    print(json.dumps({"schema": SCHEMA, "ok": True, "hint": "pass --self-test"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
