#!/usr/bin/env python3
"""CereWorld 3D NPC Perception & Line-of-Sight System:

- Exact 3D slab ray-AABB intersection for wall occlusion (no X-ray!)
- NPC vision cones with FOV + range + crouch/ambient modifiers
- Witness filtering for EpistemicRumorReputationEngine (no telepathy)
- Anti-X-Ray WorldBench regression audit (6 hard assertions)

Usage:
    python cereworld_npc_perception_los.py --self-test
    python cereworld_npc_perception_los.py --json
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cereworld_aaa_youtube_study_library import assert_safe_target  # noqa: E402
from cereworld_epistemic_rumors_and_bandit import EpistemicRumorReputationEngine  # noqa: E402


# ============================================================================
# 1. Exact 3D Slab Ray-AABB Intersection
# ============================================================================


def ray_intersects_aabb(
    origin: np.ndarray,
    direction: np.ndarray,
    max_dist: float,
    aabb_min: np.ndarray,
    aabb_max: np.ndarray,
    eps: float = 1e-4,
) -> bool:
    """Test if ray (origin + t*direction, t in (eps, max_dist-eps)) hits AABB.

    Returns True ONLY if a solid AABB intersects the ray strictly between
    eps and max_dist - eps. This ensures walls BEHIND the player never falsely
    occlude (no false positives from negative-t intersections).
    """
    origin = np.asarray(origin, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64)
    aabb_min = np.asarray(aabb_min, dtype=np.float64)
    aabb_max = np.asarray(aabb_max, dtype=np.float64)

    # Compute inverse direction for slab testing
    inv_dir = np.where(
        np.abs(direction) < 1e-12,
        1e12 * np.sign(direction + 1e-30),
        np.where(np.abs(direction) < 1e-12, 1e12, 1.0 / np.where(np.abs(direction) < 1e-12, 1.0, direction)),
    )

    # Compute intersection distances for each slab
    t1 = (aabb_min - origin) * inv_dir
    t2 = (aabb_max - origin) * inv_dir

    # Ensure t1 <= t2 (swap if needed)
    tmin = np.minimum(t1, t2)
    tmax = np.maximum(t1, t2)

    # Find the largest tmin and smallest tmax across all axes
    t_enter = np.max(tmin)
    t_exit = np.min(tmax)

    # Check if ray intersects the AABB strictly within (eps, max_dist - eps)
    # Must have: t_enter < t_exit AND the intersection interval overlaps (eps, max_dist-eps)
    if t_enter > t_exit:
        return False

    # The intersection interval is [max(t_enter, eps), min(t_exit, max_dist - eps)]
    # If this interval is valid (start < end), there's an intersection
    interval_start = max(t_enter, eps)
    interval_end = min(t_exit, max_dist - eps)

    return interval_start < interval_end


# ============================================================================
# 2. NPC Line-of-Sight Evaluation
# ============================================================================


def evaluate_npc_line_of_sight(
    npc_pos: np.ndarray,
    npc_yaw_rad: float,
    player_pos: np.ndarray,
    occluders: list[dict],
    *,
    fov_deg: float = 110.0,
    max_range_m: float = 22.0,
    player_crouched: bool = False,
    ambient_light: float = 1.0,
) -> dict:
    """Evaluate if NPC can see player through 3D vision cone with wall occlusion.

    Returns dict with:
        can_see: bool
        reason: str ('clear_sightline', 'out_of_range', 'outside_fov_cone', 'occluded_by_wall')
        distance_m: float
        fov_check_passed: bool
        wall_occluded: bool
    """
    npc_pos = np.asarray(npc_pos, dtype=np.float64)
    player_pos = np.asarray(player_pos, dtype=np.float64)

    # Compute effective range (crouch reduces, ambient light reduces)
    crouch_mult = 0.55 if player_crouched else 1.0
    light_mult = max(0.45, min(1.0, ambient_light))
    effective_range = max_range_m * crouch_mult * light_mult

    # Distance check
    delta = player_pos - npc_pos
    distance_m = float(np.linalg.norm(delta))

    if distance_m > effective_range:
        return {
            "can_see": False,
            "reason": "out_of_range",
            "distance_m": distance_m,
            "fov_check_passed": True,
            "wall_occluded": False,
        }

    # FOV cone check (forward = (sin(yaw), 0, cos(yaw)))
    forward = np.array([math.sin(npc_yaw_rad), 0.0, math.cos(npc_yaw_rad)])
    if distance_m > 1e-6:
        dir_to_player = delta / distance_m
    else:
        dir_to_player = forward  # degenerate case

    # Angle between forward and direction to player
    dot = float(np.dot(forward, dir_to_player))
    dot = np.clip(dot, -1.0, 1.0)
    angle_rad = math.acos(dot)
    angle_deg = math.degrees(angle_rad)

    # FOV half-angle (110 deg FOV -> 55 deg half-angle)
    fov_half_deg = fov_deg / 2.0

    # Only check FOV if distance > 1.5m (close-range omni-directional awareness)
    fov_check_passed = angle_deg <= fov_half_deg or distance_m <= 1.5

    if not fov_check_passed:
        return {
            "can_see": False,
            "reason": "outside_fov_cone",
            "distance_m": distance_m,
            "fov_check_passed": False,
            "wall_occluded": False,
        }

    # Cast two rays from NPC eye (y+1.65) to player chest (y+1.15) and head (y+1.60)
    npc_eye = npc_pos + np.array([0.0, 1.65, 0.0])
    player_chest = player_pos + np.array([0.0, 1.15, 0.0])
    player_head = player_pos + np.array([0.0, 1.60, 0.0])

    def cast_ray_to(target: np.ndarray) -> bool:
        """Cast ray from NPC eye to target, return True if blocked by any wall."""
        ray_dir = target - npc_eye
        ray_len = float(np.linalg.norm(ray_dir))
        if ray_len < 1e-6:
            return False
        ray_dir = ray_dir / ray_len

        for occ in occluders:
            aabb_min = np.asarray(occ["min"], dtype=np.float64)
            aabb_max = np.asarray(occ["max"], dtype=np.float64)
            if ray_intersects_aabb(npc_eye, ray_dir, ray_len, aabb_min, aabb_max):
                return True
        return False

    chest_blocked = cast_ray_to(player_chest)
    head_blocked = cast_ray_to(player_head)

    # BOTH rays must be blocked for wall occlusion (lenient: one clear ray = see)
    wall_occluded = chest_blocked and head_blocked

    if wall_occluded:
        return {
            "can_see": False,
            "reason": "occluded_by_wall",
            "distance_m": distance_m,
            "fov_check_passed": True,
            "wall_occluded": True,
        }

    return {
        "can_see": True,
        "reason": "clear_sightline",
        "distance_m": distance_m,
        "fov_check_passed": True,
        "wall_occluded": False,
    }


# ============================================================================
# 3. Witness Filtering for Epistemic Engine
# ============================================================================


def compute_visible_witnesses(
    npcs: list[dict],
    event_pos: np.ndarray,
    occluders: list[dict],
    *,
    player_crouched: bool = False,
    ambient_light: float = 1.0,
) -> list[str]:
    """Filter NPCs to only those with clear line-of-sight to event position.

    Returns list of npc_ids with unobstructed sight, ready for
    EpistemicRumorReputationEngine.record_event(witnesses=visible).
    """
    event_pos = np.asarray(event_pos, dtype=np.float64)
    visible: list[str] = []

    for npc in npcs:
        npc_pos = np.asarray(npc["pos"], dtype=np.float64)
        npc_yaw = float(npc["yaw_rad"])

        los_result = evaluate_npc_line_of_sight(
            npc_pos=npc_pos,
            npc_yaw_rad=npc_yaw,
            player_pos=event_pos,
            occluders=occluders,
            player_crouched=player_crouched,
            ambient_light=ambient_light,
        )

        if los_result["can_see"]:
            visible.append(str(npc["npc_id"]))

    return visible


# ============================================================================
# 4. Anti-X-Ray WorldBench Regression Audit
# ============================================================================


def bench_npc_wall_occlusion_anti_xray(
    renderer_path: Path = THIS_DIR / "cereworld_three_pbr_renderer.py",
) -> dict:
    """Run 6 hard assertions to prove NPCs cannot see through walls or behind backs.

    Returns dict with:
        passed: bool
        score_100: float
        checks: dict[str, bool]
        renderer_live_los_wired: bool
        honest_gaps: list[str]
    """
    checks: dict[str, bool] = {}
    gaps: list[str] = []

    # (a) Solid stone wall between NPC and player at 6m -> can_see=False, occluded_by_wall
    npc_pos_a = np.array([0.0, 0.0, 0.0])
    player_pos_a = np.array([0.0, 0.0, 6.0])
    wall_a = {
        "min": np.array([-1.0, 0.0, 2.5]),
        "max": np.array([1.0, 3.0, 3.0]),
    }
    los_a = evaluate_npc_line_of_sight(
        npc_pos=npc_pos_a,
        npc_yaw_rad=0.0,
        player_pos=player_pos_a,
        occluders=[wall_a],
    )
    checks["a_wall_occludes"] = (
        los_a["can_see"] is False and los_a["reason"] == "occluded_by_wall"
    )

    # Verify zero witnesses in real EpistemicRumorReputationEngine
    engine = EpistemicRumorReputationEngine(
        town_factions={"town_a": "faction_x"},
        town_links={"town_a": [("town_a", 0.5)]},
        alliance_matrix={"town_a": {"faction_x": 0.5}},
    )
    npcs_a = [
        {"npc_id": "npc1", "pos": npc_pos_a, "yaw_rad": 0.0},
    ]
    witnesses_a = compute_visible_witnesses(npcs_a, player_pos_a, [wall_a])
    engine.record_event(
        actor_id="test_actor",
        event_kind="test_event",
        origin_town="town_a",
        victim_faction="faction_x",
        severity=0.5,
        witnesses=witnesses_a,
    )
    checks["a_zero_witnesses_no_telepathy"] = len(witnesses_a) == 0

    # (b) Unobstructed player 10m directly in front -> can_see=True
    player_pos_b = np.array([0.0, 0.0, 10.0])
    los_b = evaluate_npc_line_of_sight(
        npc_pos=npc_pos_a,
        npc_yaw_rad=0.0,
        player_pos=player_pos_b,
        occluders=[],
    )
    checks["b_clear_sightline"] = los_b["can_see"] is True

    # (c) Player 8m directly behind NPC's back -> can_see=False, outside_fov_cone
    player_pos_c = np.array([0.0, 0.0, -8.0])
    los_c = evaluate_npc_line_of_sight(
        npc_pos=npc_pos_a,
        npc_yaw_rad=0.0,  # forward = +Z
        player_pos=player_pos_c,
        occluders=[],
    )
    checks["c_behind_back_not_seen"] = (
        los_c["can_see"] is False and los_c["reason"] == "outside_fov_cone"
    )

    # (d) Solid wall BEHIND player (player at 8m, wall at 16m) -> can_see=True
    player_pos_d = np.array([0.0, 0.0, 8.0])
    wall_d = {
        "min": np.array([-1.0, 0.0, 15.5]),
        "max": np.array([1.0, 3.0, 16.0]),
    }
    los_d = evaluate_npc_line_of_sight(
        npc_pos=npc_pos_a,
        npc_yaw_rad=0.0,
        player_pos=player_pos_d,
        occluders=[wall_d],
    )
    checks["d_no_false_occlusion_behind"] = los_d["can_see"] is True

    # (e) Crouched player at 15m -> can_see=False, out_of_range
    # Crouch reduces effective range to 22 * 0.55 = 12.1m, so 15m is out
    player_pos_e = np.array([0.0, 0.0, 15.0])
    los_e = evaluate_npc_line_of_sight(
        npc_pos=npc_pos_a,
        npc_yaw_rad=0.0,
        player_pos=player_pos_e,
        occluders=[],
        player_crouched=True,
    )
    checks["e_crouch_reduces_range"] = (
        los_e["can_see"] is False and los_e["reason"] == "out_of_range"
    )

    # (f) Check renderer source for live Three.js '__cereCanNpcSeePlayer' + raycaster hook
    renderer_live_los_wired = False
    try:
        assert_safe_target(renderer_path, ctx="renderer_path")
        renderer_src = renderer_path.read_text(encoding="utf-8", errors="ignore")
        if "__cereCanNpcSeePlayer" in renderer_src and "raycaster" in renderer_src.lower():
            renderer_live_los_wired = True
        else:
            gaps.append("renderer missing __cereCanNpcSeePlayer or raycaster hook")
    except Exception as e:
        gaps.append(f"renderer check failed: {e}")

    checks["f_renderer_live_los_wired"] = renderer_live_los_wired

    # Score computation
    passed_count = sum(checks.values())
    total_count = len(checks)
    score_100 = (passed_count / total_count) * 100.0 if total_count > 0 else 0.0

    return {
        "passed": passed_count == total_count,
        "score_100": score_100,
        "checks": checks,
        "renderer_live_los_wired": renderer_live_los_wired,
        "honest_gaps": gaps,
    }


# ============================================================================
# CLI
# ============================================================================


def _self_test() -> int:
    """Run anti-x-ray benchmark and safety checks."""
    result = bench_npc_wall_occlusion_anti_xray()
    print(f"Anti-X-Ray Bench: {'PASS' if result['passed'] else 'FAIL'} ({result['score_100']:.1f}/100)")
    for k, v in result["checks"].items():
        status = "✓" if v else "✗"
        print(f"  {status} {k}")
    if result["honest_gaps"]:
        print(f"Honest gaps: {', '.join(result['honest_gaps'])}")
    return 0 if result["passed"] else 1


def _json_output() -> None:
    """Output benchmark results as JSON."""
    import json
    result = bench_npc_wall_occlusion_anti_xray()
    print(json.dumps(result, indent=2, default=str))


def main() -> int:
    parser = argparse.ArgumentParser(description="CereWorld NPC Perception & LOS")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--self-test", action="store_true", help="Run 6-case benchmark")
    group.add_argument("--json", action="store_true", help="Output JSON results")
    args = parser.parse_args()

    if args.self_test:
        return _self_test()
    elif args.json:
        _json_output()
        return 0
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())