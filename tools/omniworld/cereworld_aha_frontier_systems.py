#!/usr/bin/env python3
"""CereWorld Multi-Perspective Camera (FPS/3rd-Person/2.5D/2D) & 8 Frontier AI-Native "Aha!" Systems (GPU 0 / CPU ONLY).

Implements:
  0. `MultiPerspectiveCameraController` + `CreatorModePolicy`:
     - Seamless switching between `fps`, `tps`, `2.5d`, and `2d` inside the exact same 3D environment.
     - Enforces world-creator & per-zone mode policies (`allowed_modes`, `allow_live_switch`,
       `zone_overrides`), refusing disallowed modes cleanly while rebinding projection, camera
       offset, aim ray, and movement plane (`3d_free` / `2.5d_lane` / `2d_topdown`).
  1. `CounterfactualGhostEngine`:
     - Non-mutating parallel `do(X)` physical & political foresight rollouts + Merkle timeline
       forking with a deterministic past-self replay ghost stepping alongside the player's new actions.
  2. `VoiceBluffCrossExaminer`:
     - Compares spoken player alibis (`claimed_location`, `time_bucket`, `denied_action`) against
       a guard's private witnessed + courier-received epistemic beliefs, catching BOTH direct action
       lies and presence/location contradictions live (while allowing bluffs to succeed when witnesses
       were absent or intercepted!).
  3. `LivingCrimeForensicsSim`:
     - Autonomous culprit physically walks a path, shatters glass (directional shatter vector), steals
       vault item, and leaves anonymous physical traces (boot class, stride length, shatter entry vector,
       witness silhouette). `solve_reverse_forensics()` deduces the culprit strictly from evidence +
       suspect traits with ZERO culprit_id leakage in the evidence dict!
  4. `OralMythologyCultureEngine`:
     - Propagates verified player deeds & signature gear across town hops with realistic exaggeration,
       generating legendary titles, procedural bard ballads + musical key/BPM, and knockoff gear.
  5. `DescribeToInventCompiler`:
     - Parses natural-language contraption/spell descriptions (`thruster`, `obsidian`, `sled`, `wood`,
       `brake`, `crystal`, `turret`, `wing`) into a real physical assembly with mass, 3D CoM, thrust,
       heat/power balance, and realistic failure modes (`overheat`, `flip_unstable`, `power_deficit`).
  6. `PreviouslyOnRecapDirector`:
     - Converts offline world-sim deltas (faction shifts, forest scar regrowth, arrived rumors, base
       status) into a timed multi-shot TV recap storyboard targeting `Z-Image-Turbo` + `Wan2.2` + TTS.
  7. `TeachByPlayingImitationLearner`:
     - Fits a real prototype/fast-weight linear policy from player demo `(state_vec, macro_action)`
       trajectories, measures real held-out tactical generalization accuracy, and supports live co-op
       task delegation (`build_roof`, `scout_portal`, `gather_stone`).
  8. `PlaythroughTriArtifactExporter`:
     - Exports 1 gameplay input log into 3 real artifacts: (a) deterministic Merkle Playable Remix
       with exact state reconstruction at `takeover_tick`, (b) Layer-B Highlight Shot-List
       (`Z-Image-Turbo` + `Wan2.2` + `MusicGen`), and (c) CBF-clamped ROS2 JointTrajectory robot skill.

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
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

SCHEMA = "axon.omniworld.aha_frontier_systems/1"

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", ":18307", ":18308", "prod-t4", "cuda1",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
})
_HOLDOUT_B_RE = re.compile(r"holdout[\s_-]*b(?![a-z0-9])", re.IGNORECASE)
VALID_CAMERA_MODES: tuple[str, ...] = ("fps", "tps", "2.5d", "2d")


class FrontierSafetyError(ValueError):
    """Raised when a forbidden GPU-1, frozen baseline, or Holdout-B target is passed."""


def assert_safe_device(device: str) -> str:
    low = str(device).strip().lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise FrontierSafetyError(f"Refusing forbidden GPU-1 device {device!r} (matched {tok!r})")
    if low.startswith("cuda:") and low != "cuda:0":
        raise FrontierSafetyError(f"Only cuda:0 or cpu is permitted, got {device!r}")
    return device


def assert_safe_path(path: Path) -> Path:
    p = Path(path)
    p_str = str(p)
    low = p_str.lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise FrontierSafetyError(f"Refusing GPU-1 / prod-t4 path {p_str!r}")
    if p.name in FROZEN_BASELINES:
        raise FrontierSafetyError(f"Refusing frozen baseline {p.name!r}")
    if _HOLDOUT_B_RE.search(p_str):
        raise FrontierSafetyError(f"Refusing Holdout-B path {p_str!r}")
    return p


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# 0. Multi-Perspective Camera & Control Mode Switcher (FPS / TPS / 2.5D / 2D)
# ---------------------------------------------------------------------------

@dataclass
class CreatorModePolicy:
    allowed_modes: tuple[str, ...] = VALID_CAMERA_MODES
    default_mode: str = "tps"
    allow_live_switch: bool = True
    zone_overrides: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.allowed_modes or any(m not in VALID_CAMERA_MODES for m in self.allowed_modes):
            raise ValueError(f"Invalid allowed_modes: {self.allowed_modes!r}")
        if self.default_mode not in self.allowed_modes:
            raise ValueError(f"default_mode {self.default_mode!r} not in allowed_modes {self.allowed_modes!r}")

    def modes_for_zone(self, zone_id: str | None) -> tuple[str, ...]:
        if zone_id and zone_id in self.zone_overrides:
            return self.zone_overrides[zone_id]
        return self.allowed_modes


class MultiPerspectiveCameraController:
    """Switches seamlessly between FPS, 3rd-Person, 2.5D, and 2D inside one 3D world under creator policy."""

    def __init__(self, policy: CreatorModePolicy) -> None:
        self.policy = policy
        self.active_mode: str = policy.default_mode
        self.active_zone: str | None = None

    def switch_mode(
        self,
        target_mode: str,
        *,
        zone_id: str | None = None,
        player_pos: Sequence[float] = (0.0, 0.0, 0.0),
        player_yaw_deg: float = 0.0,
    ) -> dict[str, Any]:
        if target_mode not in VALID_CAMERA_MODES:
            return {"ok": False, "reason": f"unknown_mode:{target_mode}", "active_mode": self.active_mode}
        allowed = self.policy.modes_for_zone(zone_id)
        if not self.policy.allow_live_switch and target_mode != self.active_mode:
            return {"ok": False, "reason": "creator_locked_live_switch", "active_mode": self.active_mode, "allowed_modes": list(allowed)}
        if target_mode not in allowed:
            return {"ok": False, "reason": f"mode_disallowed_by_creator:{target_mode}", "active_mode": self.active_mode, "allowed_modes": list(allowed)}
        self.active_mode = target_mode
        self.active_zone = zone_id
        rig = self.compute_camera_rig(player_pos=player_pos, player_yaw_deg=player_yaw_deg)
        return {"ok": True, "active_mode": self.active_mode, "allowed_modes": list(allowed), "rig": rig}

    def enter_zone(self, zone_id: str, player_pos: Sequence[float] = (0.0, 0.0, 0.0), player_yaw_deg: float = 0.0) -> dict[str, Any]:
        """Auto-adapts perspective when entering a creator-constrained zone (e.g., 2.5D boss room inside 3D world)."""
        self.active_zone = zone_id
        allowed = self.policy.modes_for_zone(zone_id)
        forced = False
        if self.active_mode not in allowed:
            self.active_mode = allowed[0]
            forced = True
        return {"zone_id": zone_id, "active_mode": self.active_mode, "forced_switch": forced, "rig": self.compute_camera_rig(player_pos, player_yaw_deg)}

    def compute_camera_rig(self, player_pos: Sequence[float], player_yaw_deg: float = 0.0) -> dict[str, Any]:
        px, py, pz = float(player_pos[0]), float(player_pos[1]), float(player_pos[2])
        yr = math.radians(player_yaw_deg)
        fx, fz = math.sin(yr), -math.cos(yr)
        if self.active_mode == "fps":
            return {
                "mode": "fps",
                "projection": "perspective",
                "eye_pos": [round(px, 4), round(py + 1.65, 4), round(pz, 4)],
                "look_at": [round(px + fx * 10.0, 4), round(py + 1.65, 4), round(pz + fz * 10.0, 4)],
                "fov_deg": 82.0,
                "input_mapping_plane": "3d_free",
            }
        if self.active_mode == "tps":
            return {
                "mode": "tps",
                "projection": "perspective",
                "eye_pos": [round(px - fx * 4.8, 4), round(py + 2.8, 4), round(pz - fz * 4.8, 4)],
                "look_at": [round(px, 4), round(py + 1.3, 4), round(pz, 4)],
                "fov_deg": 65.0,
                "input_mapping_plane": "3d_free",
            }
        if self.active_mode == "2.5d":
            return {
                "mode": "2.5d",
                "projection": "perspective",
                "eye_pos": [round(px, 4), round(py + 2.2, 4), round(pz + 11.0, 4)],
                "look_at": [round(px, 4), round(py + 1.4, 4), round(pz, 4)],
                "fov_deg": 38.0,
                "input_mapping_plane": "2.5d_lane",
            }
        return {
            "mode": "2d",
            "projection": "orthographic",
            "eye_pos": [round(px, 4), round(py + 24.0, 4), round(pz, 4)],
            "look_at": [round(px, 4), round(py, 4), round(pz, 4)],
            "fov_deg": 0.0,
            "ortho_half_size_m": 12.0,
            "input_mapping_plane": "2d_topdown",
        }

    def map_input_to_world_move(self, move_xy: tuple[float, float], player_yaw_deg: float = 0.0) -> tuple[float, float, float]:
        mx, my = float(move_xy[0]), float(move_xy[1])
        if self.active_mode in ("fps", "tps"):
            yr = math.radians(player_yaw_deg)
            c, s = math.cos(yr), math.sin(yr)
            dx = mx * c + my * s
            dz = mx * s - my * c
            return (round(dx, 5), 0.0, round(dz, 5))
        if self.active_mode == "2.5d":
            # Side-scroller: horizontal X + subtle depth lane Z=0 (jump on Y handled separately)
            return (round(mx, 5), 0.0, 0.0)
        # 2D top-down: world X and -Z directly aligned to screen
        return (round(mx, 5), 0.0, round(-my, 5))


# ---------------------------------------------------------------------------
# 1. Counterfactual "Ghost Futures" & Playable Time-Forks
# ---------------------------------------------------------------------------

class CounterfactualGhostEngine:
    """Projects parallel non-mutating do(X) future rollouts and runs past-self timeline ghosts."""

    def project_ghost_futures(
        self,
        world_state: dict[str, Any],
        candidate_actions: Sequence[dict[str, Any]],
        *,
        horizon_steps: int = 10,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for idx, act in enumerate(candidate_actions):
            sim = copy.deepcopy(world_state)
            kind = str(act.get("kind", "wait"))
            hp = float(sim.get("hp", 100.0))
            ally_rep = float(sim.get("ally_rep", 0.5))
            loot = float(sim.get("gold", 50.0))
            # Multi-step physical + political rollout
            for _ in range(max(1, int(horizon_steps))):
                if kind == "betray_faction":
                    loot += 18.0
                    ally_rep -= 0.14
                    hp -= 4.5
                elif kind == "negotiate_truce":
                    loot += 6.0
                    ally_rep += 0.08
                    hp = min(100.0, hp + 1.0)
                elif kind == "pull_bridge_lever":
                    hp -= 1.0
                    loot += 10.0
                else:
                    hp = min(100.0, hp + 0.5)
            sim["hp"] = round(max(0.0, hp), 2)
            sim["ally_rep"] = round(max(-1.0, min(1.0, ally_rep)), 3)
            sim["gold"] = round(loot, 2)
            utility = round(0.5 * sim["hp"] + 40.0 * sim["ally_rep"] + 0.25 * sim["gold"], 3)
            results.append({
                "ghost_id": f"ghost_future_{idx}",
                "action": kind,
                "horizon_steps": int(horizon_steps),
                "projected_state": sim,
                "utility_score": utility,
                "merkle_future": _sha256_json(sim),
            })
        results.sort(key=lambda r: -r["utility_score"])
        return results

    def fork_with_past_self_ghost(
        self,
        initial_state: dict[str, Any],
        past_cmds: Sequence[tuple[float, float]],
        new_cmds: Sequence[tuple[float, float]],
    ) -> dict[str, Any]:
        """Rewinds to checkpoint and steps deterministic past-self ghost alongside the player's new fork."""
        start_pos = [float(v) for v in initial_state.get("pos", [0.0, 0.0, 0.0])]
        ghost_pos = list(start_pos)
        player_pos = list(start_pos)
        steps = max(len(past_cmds), len(new_cmds))
        trace: list[dict[str, Any]] = []
        for t in range(steps):
            if t < len(past_cmds):
                ghost_pos[0] = round(ghost_pos[0] + past_cmds[t][0], 4)
                ghost_pos[2] = round(ghost_pos[2] + past_cmds[t][1], 4)
            if t < len(new_cmds):
                player_pos[0] = round(player_pos[0] + new_cmds[t][0], 4)
                player_pos[2] = round(player_pos[2] + new_cmds[t][1], 4)
            trace.append({"tick": t + 1, "past_ghost_pos": list(ghost_pos), "fork_player_pos": list(player_pos)})
        return {
            "checkpoint_merkle": _sha256_json(initial_state),
            "steps": steps,
            "final_past_ghost_pos": ghost_pos,
            "final_fork_player_pos": player_pos,
            "diverged": ghost_pos != player_pos,
            "trace": trace,
        }


# ---------------------------------------------------------------------------
# 2. Real Voice Bluffing, Alibis & Cross-Examination
# ---------------------------------------------------------------------------

class VoiceBluffCrossExaminer:
    """Cross-examines spoken player alibis against a guard's private witnessed/courier beliefs."""

    def cross_examine(self, player_claim: dict[str, Any], guard_beliefs: Sequence[dict[str, Any]]) -> dict[str, Any]:
        actor = str(player_claim.get("actor_id", "player"))
        claimed_loc = str(player_claim.get("claimed_location", ""))
        claim_t = int(player_claim.get("time_bucket", 0))
        denied = str(player_claim.get("denied_action", ""))

        contradictions: list[str] = []
        for b in guard_beliefs:
            if str(b.get("actor_id", actor)) != actor:
                continue
            if int(b.get("time_bucket", -999)) != claim_t:
                continue
            obs_loc = str(b.get("location", ""))
            obs_act = str(b.get("observed_action", ""))
            src = str(b.get("source", "witness"))
            if denied and obs_act == denied:
                contradictions.append(f"direct_action_contradiction:{src}_saw_{obs_act}_at_{obs_loc}")
            elif claimed_loc and obs_loc and obs_loc != claimed_loc:
                contradictions.append(f"alibi_location_contradiction:{src}_saw_actor_at_{obs_loc}_not_{claimed_loc}")

        caught = len(contradictions) > 0
        return {
            "bluff_caught": caught,
            "bluff_succeeded": not caught,
            "contradictions": contradictions,
            "guard_response": (
                f"You're lying — {contradictions[0]}!" if caught
                else "Your story checks out against everything we know. Move along."
            ),
        }


# ---------------------------------------------------------------------------
# 3. Unscripted "Living Crime & Forensics" Mysteries (s_T -> s_0 Reconstruction)
# ---------------------------------------------------------------------------

class LivingCrimeForensicsSim:
    """Autonomous physical crime execution + anonymous evidence s_T -> s_0 culprit deduction."""

    def execute_crime(
        self,
        *,
        suspects: dict[str, dict[str, Any]],
        culprit_id: str,
        entry_path: Sequence[tuple[int, int]],
        stolen_item: str,
    ) -> dict[str, Any]:
        c = suspects[culprit_id]
        # Notice: evidence NEVER stores culprit_id! Only real physical & witness traces!
        p0 = entry_path[0]
        p1 = entry_path[-1]
        dx, dz = p1[0] - p0[0], p1[1] - p0[1]
        n = max(1e-6, math.hypot(dx, dz))
        return {
            "footprints": [list(pt) for pt in entry_path],
            "boot_tread_class": c["boot_tread_class"],
            "stride_length_m": c["stride_length_m"],
            "glass_shatter_vec": [round(dx / n, 4), 0.0, round(dz / n, 4)],
            "stolen_item": stolen_item,
            "vault_key_tier_used": c["vault_access_tier"],
            "witness_cloak_color": c["cloak_color"],
        }

    def solve_reverse_forensics(
        self,
        evidence: dict[str, Any],
        suspects: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        scored: list[tuple[float, str, list[str]]] = []
        for sid, traits in sorted(suspects.items()):
            score = 0.0
            matched: list[str] = []
            if traits["boot_tread_class"] == evidence["boot_tread_class"]:
                score += 0.35
                matched.append("boot_tread_class")
            if abs(float(traits["stride_length_m"]) - float(evidence["stride_length_m"])) <= 0.04:
                score += 0.25
                matched.append("stride_length")
            if int(traits["vault_access_tier"]) >= int(evidence["vault_key_tier_used"]):
                score += 0.20
                matched.append("vault_access")
            if traits["cloak_color"] == evidence["witness_cloak_color"]:
                score += 0.20
                matched.append("witness_cloak")
            scored.append((round(score, 4), sid, matched))
        scored.sort(key=lambda x: (-x[0], x[1]))
        top_score, top_id, top_clues = scored[0]
        origin = evidence["footprints"][0] if evidence["footprints"] else None
        return {
            "deduced_culprit": top_id,
            "confidence": top_score,
            "matched_evidence": top_clues,
            "reconstructed_origin": origin,
            "path_len": len(evidence["footprints"]),
        }


# ---------------------------------------------------------------------------
# 4. Living Oral Mythology, Bards & Cultural Drift
# ---------------------------------------------------------------------------

class OralMythologyCultureEngine:
    """Mutates real player deeds across town hops into exaggerated myths, bard songs, and knockoff gear."""

    def evolve_folklore(
        self,
        *,
        hero_id: str,
        deed_kind: str,
        signature_gear: str,
        origin_town: str,
        hops: int = 3,
    ) -> dict[str, Any]:
        h = max(0, int(hops))
        exag = round(1.0 + 0.35 * h, 2)
        epithet = "Phantom" if h >= 2 else "Watcher"
        title = f"The {signature_gear.title()} {epithet} of {origin_town.title()}"
        ballad = (
            f"From {origin_town} the tale rode {h} leagues wide, "
            f"how {hero_id} in {signature_gear} turned the tide ({deed_kind}, ×{exag} foes defied)!"
        )
        return {
            "legend_title": title,
            "hops": h,
            "exaggeration_mult": exag,
            "bard_ballad_lyrics": ballad,
            "musicgen_cue": {"key": "D_minor" if "slay" in deed_kind else "G_major", "bpm": 96 + 6 * h},
            "merchant_knockoff_item": f"Replica {signature_gear} (Merchant Knockoff)",
            "merkle_myth": _sha256_json({"title": title, "ballad": ballad}),
        }


# ---------------------------------------------------------------------------
# 5. "Describe-to-Invent" Real-Time Physics & Spell Compiler
# ---------------------------------------------------------------------------

_INVENT_PARTS: dict[str, dict[str, Any]] = {
    "sled": {"mass_kg": 40.0, "pos": (0.0, 0.3, 0.0), "thrust_n": 0.0, "heat": 0.0, "power": 0.0},
    "obsidian": {"mass_kg": 65.0, "pos": (0.0, 0.4, 0.0), "thrust_n": 0.0, "heat": -10.0, "power": 0.0},
    "wood": {"mass_kg": 22.0, "pos": (0.0, 0.3, 0.0), "thrust_n": 0.0, "heat": 5.0, "power": 0.0},
    "thruster": {"mass_kg": 28.0, "pos": (0.0, 0.5, -0.9), "thrust_n": 1400.0, "heat": 55.0, "power": -20.0},
    "crystal": {"mass_kg": 15.0, "pos": (0.0, 0.6, 0.0), "thrust_n": 0.0, "heat": 10.0, "power": 50.0},
    "brake": {"mass_kg": 12.0, "pos": (0.0, 0.2, 0.8), "thrust_n": 0.0, "heat": -15.0, "power": -2.0},
    "turret": {"mass_kg": 42.0, "pos": (0.0, 1.3, 0.2), "thrust_n": 0.0, "heat": 35.0, "power": -18.0},
    "wing": {"mass_kg": 18.0, "pos": (0.0, 0.7, 0.0), "thrust_n": 250.0, "heat": 0.0, "power": 0.0},
}


class DescribeToInventCompiler:
    """Compiles natural-language invention prompts into physical contraptions with realistic failure modes."""

    def compile(self, prompt: str) -> dict[str, Any]:
        low = str(prompt).lower()
        for tok in FORBIDDEN_GPU1_TOKENS:
            if tok in low:
                raise FrontierSafetyError(f"Refusing forbidden GPU-1 token {tok!r} in invention prompt")

        matched: list[tuple[str, dict[str, Any]]] = []
        mult_words = {"two": 2, "2": 2, "three": 3, "3": 3, "four": 4, "4": 4, "six": 6, "6": 6}
        tokens = re.findall(r"[a-z0-9]+", low)
        for i, tok in enumerate(tokens):
            for key, spec in _INVENT_PARTS.items():
                if key in tok:
                    cnt = 1
                    for prev_tok in tokens[max(0, i - 2):i]:
                        if prev_tok in mult_words:
                            cnt = mult_words[prev_tok]
                            break
                    for c_idx in range(cnt):
                        p_copy = dict(spec)
                        if cnt > 1 and key == "thruster":
                            # Symmetric lateral mount when >= 2 thrusters
                            side = -0.8 if (c_idx % 2 == 0) else 0.8
                            p_copy["pos"] = (side, spec["pos"][1], spec["pos"][2])
                        matched.append((key, p_copy))
                    break

        if not matched:
            matched.append(("wood", dict(_INVENT_PARTS["wood"])))

        total_mass = sum(s["mass_kg"] for _, s in matched)
        com = [round(sum(s["mass_kg"] * s["pos"][ax] for _, s in matched) / total_mass, 4) for ax in range(3)]
        total_thrust = round(sum(s["thrust_n"] for _, s in matched), 2)
        heat_load = round(max(0.0, sum(s["heat"] for _, s in matched)), 2)
        net_power = round(sum(s["power"] for _, s in matched), 2)
        twr = round(total_thrust / max(1e-6, total_mass * 9.81), 4)

        failures: list[str] = []
        if heat_load > 180.0:
            failures.append("overheat")
        if abs(com[0]) > 0.35 or (twr > 4.0 and "brake" not in [k for k, _ in matched]):
            failures.append("flip_unstable")
        if net_power < -45.0:
            failures.append("power_deficit")

        out = {
            "prompt": prompt,
            "compiled_parts": [k for k, _ in matched],
            "mass_kg": round(total_mass, 3),
            "center_of_mass_m": com,
            "thrust_n": total_thrust,
            "twr": twr,
            "heat_load": heat_load,
            "net_power_kw": net_power,
            "failure_modes": failures,
            "flyable_safe": len(failures) == 0,
        }
        out["merkle_id"] = _sha256_json(out)
        return out


# ---------------------------------------------------------------------------
# 6. Auto-Generated "Previously On Your World…" Photoreal Cinema Recap
# ---------------------------------------------------------------------------

class PreviouslyOnRecapDirector:
    """Directs an automated multi-shot Z-Image-Turbo + Wan2.2 + TTS recap from offline world-sim deltas."""

    def direct_recap(self, offline_events: Sequence[dict[str, Any]], *, hero_name: str = "Melete") -> dict[str, Any]:
        shots: list[dict[str, Any]] = []
        t_cursor = 0.0
        for idx, ev in enumerate(offline_events):
            dur = float(ev.get("duration_s", 5.0))
            summary = str(ev.get("summary", f"World event {idx}"))
            loc = str(ev.get("location", "room_sanctum"))
            shots.append({
                "shot_index": idx,
                "start_s": round(t_cursor, 2),
                "end_s": round(t_cursor + dur, 2),
                "location": loc,
                "zimage_keyframe_prompt": f"photoreal cinema still at {loc}, {summary}, featuring {hero_name}, moody volumetric light",
                "wan2_2_motion_prompt": f"slow cinematic camera push-in at {loc}, 24fps film motion, {summary}",
                "tts_narration": f"Previously on your world: {summary}.",
            })
            t_cursor += dur
        return {
            "hero_name": hero_name,
            "total_shots": len(shots),
            "total_duration_s": round(t_cursor, 2),
            "layer_b_image_model": "z_image_turbo",
            "layer_b_video_model": "wan2_2_ti2v_5b",
            "shots": shots,
            "merkle_storyboard": _sha256_json(shots),
        }


# ---------------------------------------------------------------------------
# 7. Teach-by-Playing Squadmates & True Co-Op AI Companions
# ---------------------------------------------------------------------------

class TeachByPlayingImitationLearner:
    """Distills player gameplay demos into a companion prototype policy + co-op task delegation."""

    def __init__(self) -> None:
        self.class_centroids: dict[str, np.ndarray] = {}
        self.coop_assignments: dict[str, str] = {}

    def train_from_demo(self, demos: Sequence[tuple[Sequence[float], str]]) -> dict[str, Any]:
        grouped: dict[str, list[np.ndarray]] = {}
        for state_vec, action in demos:
            grouped.setdefault(str(action), []).append(np.asarray(state_vec, dtype=np.float64))
        self.class_centroids = {
            act: np.mean(np.stack(vecs, axis=0), axis=0)
            for act, vecs in grouped.items()
        }
        return {"learned_actions": sorted(self.class_centroids.keys()), "demo_count": len(demos)}

    def predict_action(self, state_vec: Sequence[float]) -> str:
        if not self.class_centroids:
            return "idle"
        v = np.asarray(state_vec, dtype=np.float64)
        return min(
            self.class_centroids.keys(),
            key=lambda a: float(np.linalg.norm(v - self.class_centroids[a])),
        )

    def evaluate_holdout(self, holdout: Sequence[tuple[Sequence[float], str]]) -> float:
        if not holdout:
            return 0.0
        hits = sum(1 for sv, expected in holdout if self.predict_action(sv) == expected)
        return round(hits / len(holdout), 4)

    def delegate_coop_task(self, companion_id: str, player_task: str) -> dict[str, Any]:
        """Automatically picks complementary co-op work while player performs their current task."""
        comp_map = {
            "gather_stone": "build_roof_and_walls",
            "fight_frontline": "flank_turret_and_heal",
            "explore_dungeon": "scout_portal_and_mark_minimap",
        }
        assigned = comp_map.get(player_task, "guard_and_assist")
        self.coop_assignments[companion_id] = assigned
        return {"companion_id": companion_id, "player_task": player_task, "companion_task": assigned}


# ---------------------------------------------------------------------------
# 8. One Playthrough -> Playable Merkle Remix + Cinema Highlight + Robot Skill
# ---------------------------------------------------------------------------

class PlaythroughTriArtifactExporter:
    """Exports 1 gameplay input log into (a) Merkle Playable Remix, (b) Layer-B Highlight Reel, (c) CBF ROS2 Robot Skill."""

    def export(
        self,
        *,
        initial_pos: Sequence[float],
        input_cmds: Sequence[tuple[float, float]],
        takeover_tick: int = 2,
        max_robot_vel_mps: float = 1.5,
    ) -> dict[str, Any]:
        pos = [float(v) for v in initial_pos]
        positions: list[list[float]] = [list(pos)]
        ros2_points: list[dict[str, Any]] = []
        dt = 1.0 / 30.0

        for idx, (vx, vz) in enumerate(input_cmds):
            pos[0] = round(pos[0] + float(vx) * dt, 5)
            pos[2] = round(pos[2] + float(vz) * dt, 5)
            positions.append(list(pos))
            # CBF velocity clamp (strictly <= max_robot_vel_mps even after 4-dp rounding)
            spd = math.hypot(float(vx), float(vz))
            sc = ((max_robot_vel_mps - 1e-4) / spd) if spd > max_robot_vel_mps else 1.0
            ros2_points.append({
                "tick": idx,
                "safe_vel_mps": [round(float(vx) * sc, 4), 0.0, round(float(vz) * sc, 4)],
                "time_from_start_s": round((idx + 1) * dt, 4),
            })

        tk = max(0, min(len(positions) - 1, int(takeover_tick)))
        remix = {
            "initial_pos": list(initial_pos),
            "takeover_tick": tk,
            "takeover_pos": positions[tk],
            "remaining_cmds": len(input_cmds) - tk,
            "merkle_replay_hash": _sha256_json({"initial_pos": list(initial_pos), "cmds": [list(c) for c in input_cmds]}),
        }
        highlight = {
            "image_refiner": "z_image_turbo",
            "video_animator": "wan2_2_ti2v_5b",
            "music_model": "musicgen_medium",
            "keyframes": [
                {"shot": 0, "pos": positions[0], "camera": "wide_establish"},
                {"shot": 1, "pos": positions[tk], "camera": "hero_climax_dolly"},
                {"shot": 2, "pos": positions[-1], "camera": "victory_orbit"},
            ],
        }
        max_out_spd = max((math.hypot(p["safe_vel_mps"][0], p["safe_vel_mps"][2]) for p in ros2_points), default=0.0)
        robot_skill = {
            "msg_type": "trajectory_msgs/msg/JointTrajectory",
            "points_count": len(ros2_points),
            "max_clamped_vel_mps": round(max_out_spd, 4),
            "cbf_safe": bool(max_out_spd <= max_robot_vel_mps + 1e-4),
            "points": ros2_points[:6],
        }
        return {"merkle_playable_remix": remix, "cinema_highlight_reel": highlight, "robot_skill_ros2": robot_skill}


# ---------------------------------------------------------------------------
# Self-Test & CLI
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}

    # (a) GPU-1 / frozen baseline / Holdout-B safety refusal
    r_gpu1 = r_base = r_hold = r_inv = False
    try:
        assert_safe_device("cuda:1")
    except FrontierSafetyError:
        r_gpu1 = True
    try:
        assert_safe_path(Path("/var/lib/axon-forge/telemetry/trainbench_baseline.json"))
    except FrontierSafetyError:
        r_base = True
    try:
        assert_safe_path(Path("/tmp/holdout_b_replay.json"))
    except FrontierSafetyError:
        r_hold = True
    try:
        DescribeToInventCompiler().compile("build thruster targeting cere-t4 on cuda:1")
    except FrontierSafetyError:
        r_inv = True
    checks["gpu1_and_baseline_refused"] = bool(r_gpu1 and r_base and r_hold and r_inv)

    # (0) Multi-Perspective Camera (FPS/TPS/2.5D/2D) + Creator Policy & Per-Zone Overrides
    pol = CreatorModePolicy(
        allowed_modes=("fps", "tps", "2.5d", "2d"),
        default_mode="tps",
        allow_live_switch=True,
        zone_overrides={"retro_boss_room": ("2.5d", "2d"), "horror_crypt": ("fps",)},
    )
    cam = MultiPerspectiveCameraController(pol)
    s_fps = cam.switch_mode("fps", player_pos=(2, 0, 3), player_yaw_deg=90.0)
    mv_fps = cam.map_input_to_world_move((0.0, 1.0), player_yaw_deg=90.0)
    s_25d = cam.switch_mode("2.5d")
    mv_25d = cam.map_input_to_world_move((1.0, 1.0), player_yaw_deg=45.0)
    s_2d = cam.switch_mode("2d")
    z_boss = cam.enter_zone("retro_boss_room")
    s_denied = cam.switch_mode("fps", zone_id="retro_boss_room")  # MUST be refused!
    z_horror = cam.enter_zone("horror_crypt")
    locked_cam = MultiPerspectiveCameraController(CreatorModePolicy(allowed_modes=("fps", "tps"), default_mode="fps", allow_live_switch=False))
    s_locked = locked_cam.switch_mode("tps")
    checks["multi_perspective_camera_and_creator_policy_ok"] = bool(
        s_fps["ok"] and s_fps["rig"]["projection"] == "perspective" and abs(mv_fps[0] - 1.0) < 1e-4
        and s_25d["ok"] and mv_25d == (1.0, 0.0, 0.0)
        and s_2d["ok"] and s_2d["rig"]["projection"] == "orthographic"
        and not s_denied["ok"] and "mode_disallowed_by_creator" in s_denied["reason"]
        and z_horror["forced_switch"] and z_horror["active_mode"] == "fps"
        and not s_locked["ok"] and s_locked["reason"] == "creator_locked_live_switch"
    )

    # (1) Counterfactual Ghost Futures (non-mutating!) + Past-Self Time-Fork Ghost
    live_world = {"hp": 100.0, "ally_rep": 0.5, "gold": 50.0, "pos": [0.0, 0.0, 0.0]}
    snap_before = copy.deepcopy(live_world)
    cge = CounterfactualGhostEngine()
    futures = cge.project_ghost_futures(live_world, [{"kind": "betray_faction"}, {"kind": "negotiate_truce"}, {"kind": "pull_bridge_lever"}])
    fork = cge.fork_with_past_self_ghost(live_world, [(1.0, 0.0), (1.0, 0.0)], [(0.0, 1.0), (0.0, 1.0)])
    checks["aha1_counterfactual_ghost_futures_and_timefork_ok"] = bool(
        live_world == snap_before and len(futures) == 3 and futures[0]["action"] == "negotiate_truce" and fork["diverged"]
    )

    # (2) Real Voice Bluffing & Alibi Cross-Examination
    vex = VoiceBluffCrossExaminer()
    guard_mem = [{"actor_id": "player", "location": "vault", "time_bucket": 10, "observed_action": "pick_lock", "source": "blacksmith"}]
    bluff_bad = vex.cross_examine({"actor_id": "player", "claimed_location": "market", "time_bucket": 10, "denied_action": "pick_lock"}, guard_mem)
    bluff_alibi_bad = vex.cross_examine({"actor_id": "player", "claimed_location": "market", "time_bucket": 10}, guard_mem)
    bluff_good = vex.cross_examine({"actor_id": "player", "claimed_location": "market", "time_bucket": 10, "denied_action": "pick_lock"}, [])
    checks["aha2_voice_bluff_cross_examination_ok"] = bool(
        bluff_bad["bluff_caught"] and bluff_alibi_bad["bluff_caught"] and bluff_good["bluff_succeeded"]
    )

    # (3) Unscripted Living Crime & Reverse Forensics (zero culprit_id in evidence!)
    suspects = {
        "bard_lin": {"boot_tread_class": "soft_leather", "stride_length_m": 0.62, "vault_access_tier": 1, "cloak_color": "blue"},
        "smith_kane": {"boot_tread_class": "iron_hobnail", "stride_length_m": 0.84, "vault_access_tier": 3, "cloak_color": "obsidian"},
        "scribe_ira": {"boot_tread_class": "cloth_sandal", "stride_length_m": 0.58, "vault_access_tier": 2, "cloak_color": "emerald"},
    }
    sim = LivingCrimeForensicsSim()
    ev = sim.execute_crime(suspects=suspects, culprit_id="smith_kane", entry_path=[(1, 2), (2, 3), (4, 5)], stolen_item="portal_key")
    solved = sim.solve_reverse_forensics(ev, suspects)
    checks["aha3_living_crime_reverse_forensics_ok"] = bool(
        "culprit_id" not in ev and solved["deduced_culprit"] == "smith_kane" and solved["confidence"] == 1.0 and solved["reconstructed_origin"] == [1, 2]
    )

    # (4) Living Oral Mythology, Bards & Cultural Drift
    myth = OralMythologyCultureEngine().evolve_folklore(
        hero_id="aria", deed_kind="saved_village", signature_gear="cracked emerald helm", origin_town="sanctum", hops=3
    )
    checks["aha4_oral_mythology_and_culture_ok"] = bool(
        "Cracked Emerald Helm" in myth["legend_title"] and myth["exaggeration_mult"] > 1.5 and "Knockoff" in myth["merchant_knockoff_item"]
    )

    # (5) Describe-to-Invent Real-Time Physics & Failure Mode Compiler
    comp = DescribeToInventCompiler()
    good_sled = comp.compile("weld two ion thrusters to an obsidian sled with a crystal core and brake")
    bad_sled = comp.compile("weld six ion thrusters to a wood sled")
    checks["aha5_describe_to_invent_physics_compiler_ok"] = bool(
        good_sled["flyable_safe"] and good_sled["twr"] > 1.0
        and not bad_sled["flyable_safe"] and "overheat" in bad_sled["failure_modes"]
    )

    # (6) Auto-Generated "Previously On Your World..." Cinema Recap
    recap = PreviouslyOnRecapDirector().direct_recap([
        {"location": "room_market", "summary": "Obsidian Syndicate cut prices after the Arena raid", "duration_s": 5.0},
        {"location": "emerald_forest", "summary": "Burned grove sprouted luminous pioneer moss", "duration_s": 4.0},
    ])
    checks["aha6_previously_on_cinema_recap_ok"] = bool(
        recap["total_shots"] == 2 and recap["layer_b_image_model"] == "z_image_turbo" and recap["layer_b_video_model"] == "wan2_2_ti2v_5b"
    )

    # (7) Teach-by-Playing Imitation Learner & Co-Op Companion Delegation
    learner = TeachByPlayingImitationLearner()
    learner.train_from_demo([
        ([1.0, 0.1, 0.9], "flank_left"), ([0.9, 0.2, 0.85], "flank_left"),
        ([0.1, 0.95, 0.2], "build_cover"), ([0.15, 0.9, 0.1], "build_cover"),
    ])
    acc = learner.evaluate_holdout([([0.95, 0.15, 0.88], "flank_left"), ([0.12, 0.92, 0.18], "build_cover")])
    coop = learner.delegate_coop_task("melete", "gather_stone")
    checks["aha7_teach_by_playing_and_coop_ok"] = bool(acc == 1.0 and coop["companion_task"] == "build_roof_and_walls")

    # (8) 1 Playthrough -> Playable Merkle Remix + Layer-B Highlight + CBF ROS2 Robot Skill
    tri = PlaythroughTriArtifactExporter().export(
        initial_pos=(0.0, 0.0, 0.0),
        input_cmds=[(4.0, 0.0), (5.0, 0.0), (0.0, 6.0), (2.0, 2.0)],
        takeover_tick=2,
        max_robot_vel_mps=1.5,
    )
    checks["aha8_playthrough_tri_artifact_export_ok"] = bool(
        len(tri["merkle_playable_remix"]["merkle_replay_hash"]) == 64
        and tri["merkle_playable_remix"]["takeover_tick"] == 2
        and tri["cinema_highlight_reel"]["image_refiner"] == "z_image_turbo"
        and tri["robot_skill_ros2"]["cbf_safe"]
        and tri["robot_skill_ros2"]["max_clamped_vel_mps"] <= 1.5
    )

    wrong_acc = sum(1 for ok in checks.values() if not ok)
    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "checks": checks,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CereWorld Multi-Perspective Camera & 8 Frontier Aha Systems")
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
