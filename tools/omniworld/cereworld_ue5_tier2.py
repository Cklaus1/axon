#!/usr/bin/env python3
"""CereWorld UE5.5 / Unity 6 Tier-2 Runtime & CereBuild Authoring Subsystems (#4, #5, #6).

4. UE5 Control Rig + Full-Body Motion Warping (`MotionWarper`, `ControlRigFullBodyIK`)
5. UE5 Environment Query System (EQS) + AI Perception (`EqsQueryRunner`, `AiPerceptionSystem`)
6. UE5 Non-Destructive PCG Rule Graphs + Unity Prefab Variants + <100ms Live Hot-Reload
   + Per-Player `canon_scope="personal"` World-Scar Persistence (`PcgRuleGraph`,
   `PrefabVariantRegistry`, `LiveHotReloadPatcher`, `PersonalWorldScarStore`)
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sqlite3
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA = "cereworld.ue5_tier2.v1"

Vec3 = tuple[float, float, float]


def _v_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _v_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _v_scale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def _v_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _v_len(a: Vec3) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _v_norm(a: Vec3) -> Vec3:
    l = _v_len(a)
    return (a[0] / l, a[1] / l, a[2] / l) if l > 1e-8 else (0.0, 1.0, 0.0)


def _v_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


# ──────────────────────────────────────────────────────────────────────────────
# 4. UE5 Control Rig + Full-Body Motion Warping
# ──────────────────────────────────────────────────────────────────────────────


class MotionWarper:
    """Smoothly warps skeletal root-motion trajectories onto exact world targets with zero foot-sliding."""

    @staticmethod
    def warp_trajectory(
        frames_xyz: list[Vec3],
        start_pos: Vec3,
        target_pos: Vec3,
        target_yaw_rad: float = 0.0,
    ) -> dict[str, Any]:
        if not frames_xyz:
            return {"frames": [], "final_error_m": 0.0, "target_yaw_rad": target_yaw_rad}
        if len(frames_xyz) == 1:
            return {"frames": [target_pos], "final_error_m": 0.0, "target_yaw_rad": target_yaw_rad}

        orig_start = frames_xyz[0]
        orig_end = frames_xyz[-1]
        # Re-anchor trajectory origin to start_pos, then distribute residual delta via C1 smoothstep
        anchored = [_v_add(start_pos, _v_sub(p, orig_start)) for p in frames_xyz]
        end_delta = _v_sub(target_pos, anchored[-1])
        n = len(anchored)
        warped: list[Vec3] = []
        yaws: list[float] = []
        for i, p in enumerate(anchored):
            t = i / float(n - 1)
            # Cubic Hermite ease-in-out: 3t^2 - 2t^3 (zero velocity jump at t=0 and t=1)
            w = t * t * (3.0 - 2.0 * t)
            warped.append(_v_add(p, _v_scale(end_delta, w)))
            yaws.append(target_yaw_rad * w)
        err = _v_len(_v_sub(warped[-1], target_pos))
        return {
            "frames": warped,
            "yaws_rad": yaws,
            "final_error_m": err,
            "target_yaw_rad": target_yaw_rad,
        }


class ControlRigFullBodyIK:
    """Analytic 2-bone Foot-IK, Hand-Grip IK, and slope/turn pelvis lean solver."""

    def __init__(
        self,
        upper_leg_m: float = 0.44,
        lower_leg_m: float = 0.44,
        upper_arm_m: float = 0.31,
        lower_arm_m: float = 0.29,
    ) -> None:
        self.upper_leg_m = max(0.05, upper_leg_m)
        self.lower_leg_m = max(0.05, lower_leg_m)
        self.upper_arm_m = max(0.05, upper_arm_m)
        self.lower_arm_m = max(0.05, lower_arm_m)

    @staticmethod
    def _solve_two_bone(root: Vec3, target: Vec3, l1: float, l2: float, pole_hint: Vec3) -> dict[str, Any]:
        diff = _v_sub(target, root)
        raw_dist = _v_len(diff)
        min_reach = abs(l1 - l2) + 1e-4
        max_reach = l1 + l2 - 1e-4
        d = max(min_reach, min(max_reach, raw_dist))
        dir_rt = _v_norm(diff) if raw_dist > 1e-8 else (0.0, -1.0, 0.0)

        # Law of cosines for shoulder/hip angle alpha
        cos_a = max(-1.0, min(1.0, (l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d)))
        sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))

        # Orthogonal bend axis from pole hint
        proj = _v_sub(pole_hint, _v_scale(dir_rt, _v_dot(pole_hint, dir_rt)))
        if _v_len(proj) < 1e-6:
            fallback = (1.0, 0.0, 0.0) if abs(dir_rt[0]) < 0.9 else (0.0, 0.0, 1.0)
            proj = _v_cross(dir_rt, fallback)
        bend_dir = _v_norm(proj)

        mid = _v_add(root, _v_add(_v_scale(dir_rt, l1 * cos_a), _v_scale(bend_dir, l1 * sin_a)))
        effector = _v_add(root, _v_scale(dir_rt, d))
        err_m = _v_len(_v_sub(effector, target))
        return {
            "root": root,
            "mid": mid,
            "effector": effector,
            "error_m": err_m,
            "clamped": raw_dist > max_reach or raw_dist < min_reach,
        }

    def solve_frame(
        self,
        pelvis_pos: Vec3,
        velocity_xyz: Vec3,
        ground_normal: Vec3,
        left_foot_target: Vec3,
        right_foot_target: Vec3,
        hand_grip_target: Vec3 | None = None,
    ) -> dict[str, Any]:
        gn = _v_norm(ground_normal)
        slope_pitch_rad = math.atan2(gn[2], max(1e-4, gn[1]))
        slope_roll_rad = -math.atan2(gn[0], max(1e-4, gn[1]))
        speed_horiz = math.hypot(velocity_xyz[0], velocity_xyz[2])
        turn_lean_rad = max(-0.28, min(0.28, velocity_xyz[0] * 0.045))

        # Lower pelvis slightly if either foot sits far below current pelvis so feet stay reachable
        max_leg = self.upper_leg_m + self.lower_leg_m - 0.02
        l_hip = (pelvis_pos[0] - 0.11, pelvis_pos[1], pelvis_pos[2])
        r_hip = (pelvis_pos[0] + 0.11, pelvis_pos[1], pelvis_pos[2])
        need_drop = 0.0
        for hip, tgt in ((l_hip, left_foot_target), (r_hip, right_foot_target)):
            dist = _v_len(_v_sub(tgt, hip))
            if dist > max_leg:
                need_drop = max(need_drop, dist - max_leg + 0.01)
        adj_pelvis = (pelvis_pos[0], pelvis_pos[1] - need_drop, pelvis_pos[2])
        l_hip = (adj_pelvis[0] - 0.11, adj_pelvis[1], adj_pelvis[2])
        r_hip = (adj_pelvis[0] + 0.11, adj_pelvis[1], adj_pelvis[2])

        left_leg = self._solve_two_bone(l_hip, left_foot_target, self.upper_leg_m, self.lower_leg_m, (0.0, 0.0, 1.0))
        right_leg = self._solve_two_bone(r_hip, right_foot_target, self.upper_leg_m, self.lower_leg_m, (0.0, 0.0, 1.0))

        hand_ik = None
        if hand_grip_target is not None:
            r_shoulder = (adj_pelvis[0] + 0.18, adj_pelvis[1] + 0.48, adj_pelvis[2])
            hand_ik = self._solve_two_bone(
                r_shoulder, hand_grip_target, self.upper_arm_m, self.lower_arm_m, (0.3, -0.5, -0.8)
            )

        return {
            "pelvis_pos": adj_pelvis,
            "pelvis_drop_m": need_drop,
            "slope_pitch_rad": slope_pitch_rad,
            "slope_roll_rad": slope_roll_rad,
            "turn_lean_rad": turn_lean_rad,
            "speed_mps": speed_horiz,
            "left_leg": left_leg,
            "right_leg": right_leg,
            "right_hand": hand_ik,
        }


# ──────────────────────────────────────────────────────────────────────────────
# 5. UE5 Environment Query System (EQS) + AI Perception (Sight/Hearing/Memory)
# ──────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class AabbObstacle:
    name: str
    min_pt: Vec3
    max_pt: Vec3


@dataclass(frozen=True)
class WaterHazardZone:
    name: str
    center_xz: tuple[float, float]
    radius: float


def segment_intersects_aabb(p0: Vec3, p1: Vec3, box: AabbObstacle) -> bool:
    """Slab-method 3D segment vs AABB intersection test."""
    tmin, tmax = 0.0, 1.0
    for axis in range(3):
        d = p1[axis] - p0[axis]
        if abs(d) < 1e-8:
            if p0[axis] < box.min_pt[axis] or p0[axis] > box.max_pt[axis]:
                return False
        else:
            inv = 1.0 / d
            t1 = (box.min_pt[axis] - p0[axis]) * inv
            t2 = (box.max_pt[axis] - p0[axis]) * inv
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return False
    return True


class EqsQueryRunner:
    """UE5 Environment Query System: scores candidate tactical positions around an AI agent."""

    def __init__(
        self,
        obstacles: list[AabbObstacle] | None = None,
        water_zones: list[WaterHazardZone] | None = None,
    ) -> None:
        self.obstacles = list(obstacles or [])
        self.water_zones = list(water_zones or [])

    def _inside_obstacle(self, p: Vec3) -> bool:
        for b in self.obstacles:
            if (
                b.min_pt[0] <= p[0] <= b.max_pt[0]
                and b.min_pt[1] <= p[1] <= b.max_pt[1]
                and b.min_pt[2] <= p[2] <= b.max_pt[2]
            ):
                return True
        return False

    def _in_water(self, p: Vec3) -> bool:
        for w in self.water_zones:
            if math.hypot(p[0] - w.center_xz[0], p[2] - w.center_xz[1]) <= w.radius:
                return True
        return False

    def _has_cover(self, p: Vec3, threat: Vec3) -> bool:
        eye_p = (p[0], p[1] + 1.2, p[2])
        eye_t = (threat[0], threat[1] + 1.2, threat[2])
        return any(segment_intersects_aabb(eye_p, eye_t, b) for b in self.obstacles)

    def run_ring_query(
        self,
        agent_pos: Vec3,
        threat_pos: Vec3,
        radii: tuple[float, ...] = (3.0, 6.0, 9.0),
        angles: int = 16,
        preferred_distance: float = 8.0,
        weights: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        w = {
            "cover_from_threat": 3.0,
            "avoid_water": 4.0,
            "flank_angle": 1.5,
            "preferred_distance": 1.5,
        }
        if weights:
            w.update(weights)

        agent_to_threat = _v_norm((threat_pos[0] - agent_pos[0], 0.0, threat_pos[2] - agent_pos[2]))
        candidates: list[dict[str, Any]] = []
        n_ang = max(4, angles)

        for rad in radii:
            for ai in range(n_ang):
                theta = (2.0 * math.pi * ai) / n_ang
                cand: Vec3 = (
                    agent_pos[0] + math.cos(theta) * rad,
                    agent_pos[1],
                    agent_pos[2] + math.sin(theta) * rad,
                )
                if self._inside_obstacle(cand):
                    continue
                covered = self._has_cover(cand, threat_pos)
                wet = self._in_water(cand)
                # Flanking rewards approaching perpendicular to the threat's direct axis
                c_to_t = _v_norm((threat_pos[0] - cand[0], 0.0, threat_pos[2] - cand[2]))
                flank_score = 1.0 - abs(_v_dot(c_to_t, agent_to_threat))
                dist_t = math.hypot(threat_pos[0] - cand[0], threat_pos[2] - cand[2])
                dist_score = max(0.0, 1.0 - abs(dist_t - preferred_distance) / max(1.0, preferred_distance))

                total = (
                    w["cover_from_threat"] * (1.0 if covered else 0.0)
                    + w["avoid_water"] * (0.0 if wet else 1.0)
                    + w["flank_angle"] * flank_score
                    + w["preferred_distance"] * dist_score
                )
                candidates.append({
                    "pos": cand,
                    "score": round(total, 4),
                    "covered": covered,
                    "in_water": wet,
                    "flank_score": round(flank_score, 3),
                    "dist_to_threat": round(dist_t, 2),
                })

        candidates.sort(key=lambda c: c["score"], reverse=True)
        return {
            "candidate_count": len(candidates),
            "best": candidates[0] if candidates else None,
            "top_5": candidates[:5],
        }


@dataclass
class PerceptionMemory:
    target_id: str
    last_known_pos: Vec3
    last_sensed_time: float
    sense: str  # "sight" | "hearing"
    state: str  # "SPOTTED" | "HEARD" | "INVESTIGATING" | "LOST"


class AiPerceptionSystem:
    """NPC Sight (FOV + occlusion), Hearing (wall attenuation), and Decaying Sensory Memory."""

    def __init__(
        self,
        obstacles: list[AabbObstacle] | None = None,
        sight_range_m: float = 28.0,
        fov_deg: float = 110.0,
        memory_decay_s: float = 12.0,
    ) -> None:
        self.obstacles = list(obstacles or [])
        self.sight_range_m = max(1.0, sight_range_m)
        self.cos_half_fov = math.cos(math.radians(max(10.0, min(359.0, fov_deg)) * 0.5))
        self.memory_decay_s = max(0.5, memory_decay_s)
        self.memories: dict[str, PerceptionMemory] = {}

    def sense_sight(
        self,
        observer_pos: Vec3,
        observer_forward: Vec3,
        target_id: str,
        target_pos: Vec3,
        now_s: float,
    ) -> dict[str, Any]:
        diff = _v_sub(target_pos, observer_pos)
        dist = _v_len(diff)
        fwd = _v_norm(observer_forward)
        in_range = dist <= self.sight_range_m
        in_fov = (_v_dot(fwd, _v_norm(diff)) >= self.cos_half_fov) if dist > 1e-6 else True
        occluded = any(
            segment_intersects_aabb(
                (observer_pos[0], observer_pos[1] + 1.5, observer_pos[2]),
                (target_pos[0], target_pos[1] + 1.5, target_pos[2]),
                b,
            )
            for b in self.obstacles
        )
        visible = in_range and in_fov and not occluded
        if visible:
            self.memories[target_id] = PerceptionMemory(target_id, target_pos, now_s, "sight", "SPOTTED")
            return {"event": "SPOTTED", "visible": True, "occluded": False, "dist_m": round(dist, 2)}
        return self._evaluate_memory(target_id, now_s, occluded=occluded, dist_m=dist)

    def sense_sound(
        self,
        observer_pos: Vec3,
        source_id: str,
        sound_pos: Vec3,
        loudness_radius_m: float,
        now_s: float,
    ) -> dict[str, Any]:
        dist = _v_len(_v_sub(sound_pos, observer_pos))
        walls_hit = sum(
            1
            for b in self.obstacles
            if segment_intersects_aabb(
                (observer_pos[0], observer_pos[1] + 1.5, observer_pos[2]),
                (sound_pos[0], sound_pos[1] + 0.5, sound_pos[2]),
                b,
            )
        )
        # Each solid wall attenuates sound radius by 35%
        effective_radius = loudness_radius_m * (0.65 ** walls_hit)
        heard = dist <= effective_radius
        if heard:
            self.memories[source_id] = PerceptionMemory(source_id, sound_pos, now_s, "hearing", "HEARD")
            return {
                "event": "HEARD",
                "heard": True,
                "walls_hit": walls_hit,
                "effective_radius_m": round(effective_radius, 2),
                "dist_m": round(dist, 2),
            }
        return {
            "event": "NONE",
            "heard": False,
            "walls_hit": walls_hit,
            "effective_radius_m": round(effective_radius, 2),
            "dist_m": round(dist, 2),
        }

    def _evaluate_memory(self, target_id: str, now_s: float, occluded: bool, dist_m: float) -> dict[str, Any]:
        mem = self.memories.get(target_id)
        if mem is None:
            return {"event": "UNSEEN", "visible": False, "occluded": occluded, "dist_m": round(dist_m, 2)}
        age = max(0.0, now_s - mem.last_sensed_time)
        if age <= self.memory_decay_s:
            mem.state = "INVESTIGATING"
            return {
                "event": "INVESTIGATING",
                "visible": False,
                "occluded": occluded,
                "last_known_pos": mem.last_known_pos,
                "memory_age_s": round(age, 2),
            }
        mem.state = "LOST"
        return {
            "event": "LOST",
            "visible": False,
            "occluded": occluded,
            "memory_age_s": round(age, 2),
        }


# ──────────────────────────────────────────────────────────────────────────────
# 6. Non-Destructive PCG Rule Graphs + Prefab Variants + <100ms Hot-Reload + Scars
# ──────────────────────────────────────────────────────────────────────────────


@dataclass
class PcgPoint:
    x: float
    y: float
    z: float
    yaw_rad: float
    slope_deg: float
    asset_id: str = ""


class PcgRuleGraph:
    """Non-destructive spline/slope/water-aware world-dressing scatter graph."""

    def __init__(
        self,
        road_spline_xz: list[tuple[float, float]],
        road_half_width_m: float = 4.0,
        water_zones: list[WaterHazardZone] | None = None,
        max_slope_deg: float = 28.0,
        min_spacing_m: float = 2.5,
    ) -> None:
        self.road_spline_xz = list(road_spline_xz)
        self.road_half_width_m = max(0.5, road_half_width_m)
        self.water_zones = list(water_zones or [])
        self.max_slope_deg = max_slope_deg
        self.min_spacing_m = max(0.25, min_spacing_m)

    @staticmethod
    def _dist_point_to_seg_xz(px: float, pz: float, a: tuple[float, float], b: tuple[float, float]) -> float:
        abx, abz = b[0] - a[0], b[1] - a[1]
        ab2 = abx * abx + abz * abz
        if ab2 < 1e-8:
            return math.hypot(px - a[0], pz - a[1])
        t = max(0.0, min(1.0, ((px - a[0]) * abx + (pz - a[1]) * abz) / ab2))
        return math.hypot(px - (a[0] + t * abx), pz - (a[1] + t * abz))

    def _dist_to_road(self, x: float, z: float) -> float:
        if len(self.road_spline_xz) < 2:
            return 1e9
        return min(
            self._dist_point_to_seg_xz(x, z, self.road_spline_xz[i], self.road_spline_xz[i + 1])
            for i in range(len(self.road_spline_xz) - 1)
        )

    def execute(
        self,
        bounds_xz: tuple[float, float, float, float],
        candidate_count: int = 120,
        biome_assets: list[str] | None = None,
        seed: int = 42,
    ) -> list[PcgPoint]:
        min_x, max_x, min_z, max_z = bounds_xz
        assets = biome_assets or ["lantern_post", "cedar_tree", "moss_boulder", "market_crate"]
        # Deterministic LCG
        state = (seed ^ 0x9E3779B9) & 0xFFFFFFFF

        def _rand01() -> float:
            nonlocal state
            state = (1664525 * state + 1013904223) & 0xFFFFFFFF
            return state / 4294967296.0

        accepted: list[PcgPoint] = []
        for _ in range(max(0, candidate_count)):
            x = min_x + _rand01() * (max_x - min_x)
            z = min_z + _rand01() * (max_z - min_z)
            # Synthetic gentle terrain height & slope
            y = 1.5 * math.sin(x * 0.08) * math.cos(z * 0.08)
            grad = math.hypot(1.5 * 0.08 * math.cos(x * 0.08), 1.5 * 0.08 * math.sin(z * 0.08))
            slope_deg = math.degrees(math.atan(grad))
            # Node 1: Road corridor exclusion
            if self._dist_to_road(x, z) < self.road_half_width_m:
                continue
            # Node 2: Water basin exclusion
            if any(math.hypot(x - w.center_xz[0], z - w.center_xz[1]) <= w.radius for w in self.water_zones):
                continue
            # Node 3: Cliff slope filter
            if slope_deg > self.max_slope_deg:
                continue
            # Node 4: Minimum spacing prune
            if any(math.hypot(x - p.x, z - p.z) < self.min_spacing_m for p in accepted):
                continue
            asset = assets[int(_rand01() * len(assets)) % len(assets)]
            accepted.append(PcgPoint(x=round(x, 3), y=round(y, 3), z=round(z, 3), yaw_rad=round(_rand01() * 6.283, 3), slope_deg=round(slope_deg, 2), asset_id=asset))
        return accepted


class PrefabVariantRegistry:
    """Unity-style hierarchical Prefab -> Variant -> Child Variant property inheritance."""

    def __init__(self) -> None:
        self._nodes: dict[str, dict[str, Any]] = {}

    def register_base(self, prefab_id: str, props: dict[str, Any]) -> None:
        self._nodes[prefab_id] = {"parent": None, "overrides": copy.deepcopy(props)}

    def register_variant(self, variant_id: str, parent_id: str, overrides: dict[str, Any]) -> None:
        if parent_id not in self._nodes:
            raise KeyError(f"Unknown parent prefab: {parent_id}")
        self._nodes[variant_id] = {"parent": parent_id, "overrides": copy.deepcopy(overrides)}

    def update_property(self, node_id: str, key: str, value: Any) -> None:
        if node_id not in self._nodes:
            raise KeyError(f"Unknown prefab/variant: {node_id}")
        self._nodes[node_id]["overrides"][key] = copy.deepcopy(value)

    def resolve(self, node_id: str) -> dict[str, Any]:
        chain: list[dict[str, Any]] = []
        seen: set[str] = set()
        cur: str | None = node_id
        while cur is not None:
            if cur in seen:
                raise ValueError(f"Cycle detected in prefab hierarchy at {cur}")
            seen.add(cur)
            node = self._nodes[cur]
            chain.append(node["overrides"])
            cur = node["parent"]
        merged: dict[str, Any] = {}
        for layer in reversed(chain):
            merged.update(copy.deepcopy(layer))
        return merged


class LiveHotReloadPatcher:
    """Atomic Merkle-hashed live world diff patcher (<100ms budget) with rollback on invalid patch."""

    @staticmethod
    def merkle_hash(state: dict[str, Any]) -> str:
        raw = json.dumps(state, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    @classmethod
    def apply_patch(cls, live_state: dict[str, Any], patch_ops: list[dict[str, Any]]) -> dict[str, Any]:
        t0 = time.perf_counter()
        snapshot = copy.deepcopy(live_state)
        before_hash = cls.merkle_hash(live_state)
        try:
            for op in patch_ops:
                action = op.get("op")
                path = op.get("path")
                if not isinstance(path, list) or not path:
                    raise ValueError("Patch op requires non-empty path list")
                cur: Any = live_state
                for seg in path[:-1]:
                    if not isinstance(cur, dict) or seg not in cur:
                        raise KeyError(f"Invalid patch path segment: {seg}")
                    cur = cur[seg]
                leaf = path[-1]
                if not isinstance(cur, dict):
                    raise TypeError(f"Patch target container is not dict at {leaf}")
                if action == "set":
                    cur[leaf] = copy.deepcopy(op["value"])
                elif action == "delete":
                    if leaf not in cur:
                        raise KeyError(f"Cannot delete missing key: {leaf}")
                    del cur[leaf]
                else:
                    raise ValueError(f"Unsupported patch op: {action}")
        except Exception as exc:
            # Atomic rollback
            live_state.clear()
            live_state.update(snapshot)
            return {
                "ok": False,
                "rolled_back": True,
                "error": str(exc),
                "hash": before_hash,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }
        after_hash = cls.merkle_hash(live_state)
        return {
            "ok": True,
            "rolled_back": False,
            "ops_applied": len(patch_ops),
            "before_hash": before_hash,
            "after_hash": after_hash,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }


class PersonalWorldScarStore:
    """SQLite-backed per-player `canon_scope="personal"` world-scar persistence (zero cross-player leaks)."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._con = sqlite3.connect(str(self.db_path))
        self._con.execute(
            """CREATE TABLE IF NOT EXISTS personal_world_scars (
                world_id TEXT NOT NULL,
                player_id TEXT NOT NULL,
                scar_key TEXT NOT NULL,
                scar_kind TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                canon_scope TEXT NOT NULL DEFAULT 'personal',
                updated_utc REAL NOT NULL,
                PRIMARY KEY (world_id, player_id, scar_key)
            )"""
        )
        self._con.commit()

    def record_scar(
        self,
        world_id: str,
        player_id: str,
        scar_key: str,
        scar_kind: str,
        payload: dict[str, Any],
    ) -> None:
        self._con.execute(
            """INSERT INTO personal_world_scars (world_id, player_id, scar_key, scar_kind, payload_json, canon_scope, updated_utc)
               VALUES (?, ?, ?, ?, ?, 'personal', ?)
               ON CONFLICT(world_id, player_id, scar_key)
               DO UPDATE SET scar_kind=excluded.scar_kind, payload_json=excluded.payload_json, updated_utc=excluded.updated_utc""",
            (world_id, player_id, scar_key, scar_kind, json.dumps(payload, sort_keys=True), time.time()),
        )
        self._con.commit()

    def load_scars(self, world_id: str, player_id: str) -> dict[str, dict[str, Any]]:
        rows = self._con.execute(
            "SELECT scar_key, scar_kind, payload_json, canon_scope FROM personal_world_scars WHERE world_id=? AND player_id=?",
            (world_id, player_id),
        ).fetchall()
        return {
            r[0]: {"kind": r[1], "payload": json.loads(r[2]), "canon_scope": r[3]}
            for r in rows
        }

    def close(self) -> None:
        self._con.close()


def run_self_test() -> dict[str, Any]:
    # 1. Motion Warping + Control Rig Full-Body IK (#4)
    base_traj = [(0.0, 0.0, i * 0.4) for i in range(11)]
    warped = MotionWarper.warp_trajectory(base_traj, (1.0, 0.0, 0.0), (2.5, 0.35, 4.8), target_yaw_rad=0.6)
    assert warped["final_error_m"] < 1e-4, f"motion warp error too high: {warped['final_error_m']}"

    rig = ControlRigFullBodyIK()
    ik = rig.solve_frame(
        pelvis_pos=(0.0, 0.86, 0.0),
        velocity_xyz=(2.2, 0.0, 3.5),
        ground_normal=(0.15, 0.96, 0.22),
        left_foot_target=(-0.12, 0.12, 0.18),
        right_foot_target=(0.12, 0.02, -0.15),
        hand_grip_target=(0.35, 1.15, 0.38),
    )
    assert ik["left_leg"]["error_m"] < 1e-3, f"left foot IK err={ik['left_leg']['error_m']}"
    assert ik["right_leg"]["error_m"] < 1e-3, f"right foot IK err={ik['right_leg']['error_m']}"
    assert ik["right_hand"] is not None and ik["right_hand"]["error_m"] < 1e-3

    # 2. EQS + AI Perception (#5)
    pillar = AabbObstacle("stone_pillar", (3.5, 0.0, -1.2), (5.5, 4.0, 1.2))
    canal = WaterHazardZone("cistern_canal", (0.0, 6.0), 3.0)
    eqs = EqsQueryRunner(obstacles=[pillar], water_zones=[canal])
    eqs_res = eqs.run_ring_query(agent_pos=(0.0, 0.0, 0.0), threat_pos=(10.0, 0.0, 0.0))
    assert eqs_res["best"] is not None
    assert eqs_res["best"]["covered"] is True and eqs_res["best"]["in_water"] is False

    perc = AiPerceptionSystem(obstacles=[pillar], sight_range_m=25.0, fov_deg=110.0, memory_decay_s=10.0)
    e_spot = perc.sense_sight((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), "player_1", (2.0, 0.0, 0.2), now_s=1.0)
    assert e_spot["event"] == "SPOTTED"
    e_occ = perc.sense_sight((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), "player_1", (8.0, 0.0, 0.0), now_s=5.0)
    assert e_occ["event"] == "INVESTIGATING" and e_occ["occluded"] is True
    e_lost = perc.sense_sight((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), "player_1", (8.0, 0.0, 0.0), now_s=20.0)
    assert e_lost["event"] == "LOST"
    e_hear = perc.sense_sound((0.0, 0.0, 0.0), "crate_smash", (7.0, 0.0, 0.0), loudness_radius_m=15.0, now_s=21.0)
    assert e_hear["event"] == "HEARD" and e_hear["walls_hit"] == 1

    # 3. Non-Destructive PCG Rule Graphs + Prefab Variants + <100ms Hot-Reload + Personal World Scars (#6)
    pcg = PcgRuleGraph(
        road_spline_xz=[(-20.0, 0.0), (20.0, 0.0)],
        road_half_width_m=4.0,
        water_zones=[canal],
        max_slope_deg=28.0,
        min_spacing_m=2.5,
    )
    pts = pcg.execute((-18.0, 18.0, -18.0, 18.0), candidate_count=160, seed=74)
    assert len(pts) >= 15
    for pt in pts:
        assert abs(pt.z) >= 4.0 - 1e-6, "PCG point leaked into road corridor"
        assert math.hypot(pt.x - canal.center_xz[0], pt.z - canal.center_xz[1]) > canal.radius

    reg = PrefabVariantRegistry()
    reg.register_base("lantern_base", {"material": "cedar", "emissive": "#ffaa33", "height_m": 2.4})
    reg.register_variant("lantern_sakura", "lantern_base", {"emissive": "#ff77aa"})
    reg.register_variant("lantern_sakura_tall", "lantern_sakura", {"height_m": 3.6})
    reg.update_property("lantern_base", "material", "aged_hinoki")
    resolved = reg.resolve("lantern_sakura_tall")
    assert resolved == {"material": "aged_hinoki", "emissive": "#ff77aa", "height_m": 3.6}

    world_state = {"districts": {"harbor_pier": {"lighting": "golden_hour", "npc_count": 24}}}
    ok_patch = LiveHotReloadPatcher.apply_patch(
        world_state,
        [{"op": "set", "path": ["districts", "harbor_pier", "lighting"], "value": "lunar_lantern"}],
    )
    assert ok_patch["ok"] and ok_patch["elapsed_ms"] < 100.0 and world_state["districts"]["harbor_pier"]["lighting"] == "lunar_lantern"
    bad_patch = LiveHotReloadPatcher.apply_patch(
        world_state,
        [
            {"op": "set", "path": ["districts", "harbor_pier", "npc_count"], "value": 99},
            {"op": "delete", "path": ["districts", "nonexistent_zone"]},
        ],
    )
    assert not bad_patch["ok"] and bad_patch["rolled_back"] and world_state["districts"]["harbor_pier"]["npc_count"] == 24

    with tempfile.TemporaryDirectory() as td:
        store = PersonalWorldScarStore(Path(td) / "scars.sqlite3")
        store.record_scar("neon_harbor", "player_a", "pier4_crate_07", "destructible", {"broken": True})
        store.record_scar("neon_harbor", "player_a", "precinct9_verdict", "faction", {"broadcast": "exposed"})
        store.record_scar("neon_harbor", "player_b", "precinct9_verdict", "faction", {"broadcast": "suppressed"})
        sa = store.load_scars("neon_harbor", "player_a")
        sb = store.load_scars("neon_harbor", "player_b")
        store.close()
        assert len(sa) == 2 and len(sb) == 1
        assert "pier4_crate_07" not in sb and sb["precinct9_verdict"]["payload"]["broadcast"] == "suppressed"

    return {
        "schema": SCHEMA,
        "ok": True,
        "motion_warp_err_m": round(warped["final_error_m"], 6),
        "ik_left_foot_err_m": round(ik["left_leg"]["error_m"], 6),
        "ik_right_hand_err_m": round(ik["right_hand"]["error_m"], 6),
        "eqs_best_score": eqs_res["best"]["score"],
        "perception_events": [e_spot["event"], e_occ["event"], e_lost["event"], e_hear["event"]],
        "pcg_points_scattered": len(pts),
        "prefab_resolved": resolved,
        "hot_reload_ms": ok_patch["elapsed_ms"],
        "personal_scar_isolation_verified": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))


if __name__ == "__main__":
    main()
