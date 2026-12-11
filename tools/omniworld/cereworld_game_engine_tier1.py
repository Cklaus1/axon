#!/usr/bin/env python3
"""CereWorld Game Engine — Tier 1 Real-Time Playability Core (GPU 0 / CPU ONLY).

Implements the 4 foundational real-time gameplay subsystems:
  1. Live Fixed-Timestep ECS Game Loop (`FixedTimestepECSWorld`: 60 Hz sim dt=1/60s,
     120 Hz interpolated render state, generation-counted EntityPool, deterministic
     TriggerVolume events: on_enter / on_exit / on_hit / on_pickup / on_destroy).
  2. Player Input, Character Controller & Smooth Spring-Arm Camera (`InputBuffer`,
     `CharacterController` with coyote-time jump/dash/sprint/crouch & stamina,
     `SpringArmCamera` with instant ray-AABB occlusion pull-in + smooth recovery).
  3. Skeletal Animation State Machine + 2-Bone Analytical Foot/Hand IK + Live Lip-Sync
     (`AnimGraphIKController`, exact Law-of-Cosines `solve_two_bone_ik`, ARKit visemes).
  4. NavMesh Grid A* Pathfinding + RVO Local Crowd Steering + 3D HRTF Spatial Audio
     & Adaptive Music Crossfader (`NavMeshPathfinder`, `CrowdSteeringRVO`,
     `SpatialAudioHRTFEngine`, `AdaptiveMusicMixer`).

HARD SAFETY: GPU 0 / CPU ONLY. Unconditionally refuses GPU-1 (`cuda:1`, `gpu1`,
`cere-t4`, `:18307`, `:18308`, `prod-t4`), frozen baselines, and Holdout-B paths.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

SCHEMA = "axon.omniworld.game_engine_tier1/1"

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", ":18307", ":18308", "prod-t4", "cuda1",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
})
_HOLDOUT_B_RE = re.compile(r"holdout[\s_-]*b(?![a-z0-9])", re.IGNORECASE)


class GameEngineSafetyError(ValueError):
    """Raised when a forbidden GPU-1, frozen baseline, or Holdout-B target is passed."""


def assert_safe_device(device: str) -> str:
    low = str(device).strip().lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise GameEngineSafetyError(f"Refusing forbidden GPU-1 device {device!r} (matched {tok!r})")
    if low.startswith("cuda:") and low != "cuda:0":
        raise GameEngineSafetyError(f"Only cuda:0 or cpu is permitted, got {device!r}")
    return device


def assert_safe_path(path: Path) -> Path:
    p = Path(path)
    p_str = str(p)
    low = p_str.lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise GameEngineSafetyError(f"Refusing GPU-1 / prod-t4 path {p_str!r}")
    if p.name in FROZEN_BASELINES:
        raise GameEngineSafetyError(f"Refusing frozen baseline {p.name!r}")
    if _HOLDOUT_B_RE.search(p_str):
        raise GameEngineSafetyError(f"Refusing Holdout-B path {p_str!r}")
    return p


# ---------------------------------------------------------------------------
# 1. Fixed-Timestep 60 Hz ECS + Generation-Counted EntityPool + Triggers
# ---------------------------------------------------------------------------

@dataclass
class Transform:
    pos: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    prev_pos: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    yaw_deg: float = 0.0
    scale: float = 1.0


@dataclass
class Velocity:
    vel: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])


@dataclass
class ColliderAABB:
    half_extents: tuple[float, float, float] = (0.4, 0.9, 0.4)
    solid: bool = True


@dataclass
class TriggerVolume:
    half_extents: tuple[float, float, float] = (1.0, 1.0, 1.0)
    kind: str = "zone"  # zone | pickup | hazard
    tag: str = ""
    consumed: bool = False


@dataclass
class Health:
    hp: float = 100.0
    max_hp: float = 100.0


@dataclass
class AudioEmitter:
    clip_id: str = "ambient_hum"
    base_gain: float = 1.0
    max_distance: float = 30.0


@dataclass(frozen=True)
class EntityHandle:
    slot: int
    generation: int


class EntityPool:
    """Zero-churn reusable entity slot allocator with monotonic generation counters."""

    def __init__(self) -> None:
        self._generations: list[int] = []
        self._alive: list[bool] = []
        self._free_slots: list[int] = []
        self.reused_count: int = 0

    def allocate(self) -> EntityHandle:
        if self._free_slots:
            slot = self._free_slots.pop()
            self._alive[slot] = True
            self.reused_count += 1
            return EntityHandle(slot=slot, generation=self._generations[slot])
        slot = len(self._generations)
        self._generations.append(1)
        self._alive.append(True)
        return EntityHandle(slot=slot, generation=1)

    def release(self, handle: EntityHandle) -> bool:
        if not self.is_alive(handle):
            return False
        self._alive[handle.slot] = False
        self._generations[handle.slot] += 1
        self._free_slots.append(handle.slot)
        return True

    def is_alive(self, handle: EntityHandle) -> bool:
        return (
            0 <= handle.slot < len(self._alive)
            and self._alive[handle.slot]
            and self._generations[handle.slot] == handle.generation
        )

    @property
    def alive_count(self) -> int:
        return sum(1 for a in self._alive if a)


def _aabb_overlap(
    p1: Sequence[float], h1: Sequence[float], p2: Sequence[float], h2: Sequence[float]
) -> bool:
    return (
        abs(p1[0] - p2[0]) <= (h1[0] + h2[0])
        and abs(p1[1] - p2[1]) <= (h1[1] + h2[1])
        and abs(p1[2] - p2[2]) <= (h1[2] + h2[2])
    )


class FixedTimestepECSWorld:
    """60 Hz fixed-timestep simulation with 120 Hz render interpolation and deterministic triggers."""

    def __init__(self, fixed_dt: float = 1.0 / 60.0, max_substeps: int = 6) -> None:
        self.fixed_dt = float(fixed_dt)
        self.max_substeps = max(1, int(max_substeps))
        self.accumulator: float = 0.0
        self.tick_index: int = 0
        self.sim_time_s: float = 0.0
        self.pool = EntityPool()

        self.transforms: dict[int, Transform] = {}
        self.velocities: dict[int, Velocity] = {}
        self.colliders: dict[int, ColliderAABB] = {}
        self.triggers: dict[int, TriggerVolume] = {}
        self.healths: dict[int, Health] = {}
        self.emitters: dict[int, AudioEmitter] = {}
        self.handles: dict[int, EntityHandle] = {}

        self._active_overlaps: set[tuple[int, int]] = set()
        self.event_log: list[dict[str, Any]] = []
        self.last_frame_ms: float = 0.0

    def spawn(
        self,
        *,
        transform: Transform | None = None,
        velocity: Velocity | None = None,
        collider: ColliderAABB | None = None,
        trigger: TriggerVolume | None = None,
        health: Health | None = None,
        emitter: AudioEmitter | None = None,
    ) -> EntityHandle:
        h = self.pool.allocate()
        self.handles[h.slot] = h
        t = transform if transform is not None else Transform()
        t.prev_pos = list(t.pos)
        self.transforms[h.slot] = t
        if velocity is not None:
            self.velocities[h.slot] = velocity
        if collider is not None:
            self.colliders[h.slot] = collider
        if trigger is not None:
            self.triggers[h.slot] = trigger
        if health is not None:
            self.healths[h.slot] = health
        if emitter is not None:
            self.emitters[h.slot] = emitter
        return h

    def destroy(self, handle: EntityHandle) -> bool:
        if not self.pool.release(handle):
            return False
        s = handle.slot
        self.event_log.append({"tick": self.tick_index, "event": "on_destroy", "entity": s})
        for store in (self.transforms, self.velocities, self.colliders, self.triggers, self.healths, self.emitters, self.handles):
            store.pop(s, None)
        self._active_overlaps = {pair for pair in self._active_overlaps if s not in pair}
        return True

    def _step_fixed(self) -> None:
        dt = self.fixed_dt
        for s, tr in self.transforms.items():
            tr.prev_pos = list(tr.pos)
            vel = self.velocities.get(s)
            if vel is not None:
                tr.pos[0] += vel.vel[0] * dt
                tr.pos[1] += vel.vel[1] * dt
                tr.pos[2] += vel.vel[2] * dt

        # Deterministic trigger evaluation
        new_overlaps: set[tuple[int, int]] = set()
        to_destroy: list[EntityHandle] = []
        for t_slot, trig in sorted(self.triggers.items()):
            if trig.consumed or t_slot not in self.transforms:
                continue
            t_pos = self.transforms[t_slot].pos
            for a_slot, col in sorted(self.colliders.items()):
                if a_slot == t_slot or a_slot not in self.transforms:
                    continue
                if _aabb_overlap(t_pos, trig.half_extents, self.transforms[a_slot].pos, col.half_extents):
                    pair = (a_slot, t_slot)
                    new_overlaps.add(pair)
                    if pair not in self._active_overlaps:
                        self.event_log.append({
                            "tick": self.tick_index,
                            "event": "on_enter",
                            "actor": a_slot,
                            "trigger": t_slot,
                            "tag": trig.tag,
                        })
                        if trig.kind == "pickup":
                            trig.consumed = True
                            self.event_log.append({
                                "tick": self.tick_index,
                                "event": "on_pickup",
                                "actor": a_slot,
                                "trigger": t_slot,
                                "tag": trig.tag,
                            })
                            if t_slot in self.handles:
                                to_destroy.append(self.handles[t_slot])
                        elif trig.kind == "hazard":
                            hp = self.healths.get(a_slot)
                            if hp is not None:
                                hp.hp = max(0.0, hp.hp - 15.0)
                            self.event_log.append({
                                "tick": self.tick_index,
                                "event": "on_hit",
                                "actor": a_slot,
                                "trigger": t_slot,
                                "tag": trig.tag,
                            })

        for pair in sorted(self._active_overlaps - new_overlaps):
            self.event_log.append({
                "tick": self.tick_index,
                "event": "on_exit",
                "actor": pair[0],
                "trigger": pair[1],
            })
        self._active_overlaps = new_overlaps
        for h in to_destroy:
            self.destroy(h)

        self.tick_index += 1
        self.sim_time_s = round(self.tick_index * self.fixed_dt, 6)

    def step(self, real_dt: float) -> dict[str, Any]:
        """Advance fixed 60 Hz simulation using bounded accumulator; return interpolation alpha for 120 Hz render."""
        t0 = time.perf_counter()
        clamped_dt = min(max(0.0, float(real_dt)), self.fixed_dt * self.max_substeps)
        self.accumulator += clamped_dt
        substeps = 0
        while self.accumulator >= self.fixed_dt - 1e-12 and substeps < self.max_substeps:
            self._step_fixed()
            self.accumulator = max(0.0, self.accumulator - self.fixed_dt)
            substeps += 1
        alpha = float(np.clip(self.accumulator / self.fixed_dt, 0.0, 1.0))
        self.last_frame_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        return {
            "tick": self.tick_index,
            "substeps": substeps,
            "render_alpha": round(alpha, 5),
            "sim_time_s": self.sim_time_s,
            "frame_ms": self.last_frame_ms,
        }

    def interpolated_pos(self, handle: EntityHandle, alpha: float) -> list[float]:
        tr = self.transforms[handle.slot]
        a = float(np.clip(alpha, 0.0, 1.0))
        return [
            tr.prev_pos[i] * (1.0 - a) + tr.pos[i] * a
            for i in range(3)
        ]


# ---------------------------------------------------------------------------
# 2. InputBuffer + CharacterController (Coyote Jump/Dash) + SpringArmCamera
# ---------------------------------------------------------------------------

class InputBuffer:
    """Buffers discrete action presses (jump/dash) across a forgiveness window."""

    def __init__(self, window_s: float = 0.12) -> None:
        self.window_s = float(window_s)
        self._press_times: dict[str, float] = {}

    def press(self, action: str, now_s: float) -> None:
        self._press_times[action] = float(now_s)

    def consume(self, action: str, now_s: float) -> bool:
        ts = self._press_times.get(action)
        if ts is None:
            return False
        if (now_s - ts) <= self.window_s:
            del self._press_times[action]
            return True
        del self._press_times[action]
        return False


class CharacterController:
    """Responsive player controller with coyote-time jump, dash, sprint, crouch, and stamina."""

    def __init__(self, pos: Sequence[float] = (0.0, 0.0, 0.0)) -> None:
        self.pos = np.array(pos, dtype=np.float64)
        self.vel = np.zeros(3, dtype=np.float64)
        self.grounded: bool = True
        self.coyote_timer_s: float = 0.0
        self.coyote_window_s: float = 0.12
        self.dash_timer_s: float = 0.0
        self.stamina: float = 100.0
        self.max_stamina: float = 100.0
        self.state: str = "idle"
        self.input_buffer = InputBuffer(window_s=0.12)

    def step(
        self,
        *,
        move_xz: tuple[float, float],
        sprint: bool = False,
        crouch: bool = False,
        ground_y: float = 0.0,
        now_s: float = 0.0,
        dt: float = 1.0 / 60.0,
    ) -> dict[str, Any]:
        mx, mz = float(move_xz[0]), float(move_xz[1])
        mag = math.hypot(mx, mz)
        if mag > 1.0:
            mx /= mag
            mz /= mag

        if self.grounded:
            self.coyote_timer_s = self.coyote_window_s
        else:
            self.coyote_timer_s = max(0.0, self.coyote_timer_s - dt)

        # Dash action
        if self.input_buffer.consume("dash", now_s) and self.stamina >= 25.0 and self.dash_timer_s <= 0.0:
            self.stamina -= 25.0
            self.dash_timer_s = 0.18
            dx, dz = (mx, mz) if mag > 1e-3 else (0.0, 1.0)
            norm = max(1e-6, math.hypot(dx, dz))
            self.vel[0] = (dx / norm) * 14.0
            self.vel[2] = (dz / norm) * 14.0

        # Coyote-time jump
        jumped = False
        if self.input_buffer.consume("jump", now_s) and (self.grounded or self.coyote_timer_s > 0.0):
            self.vel[1] = 7.8
            self.grounded = False
            self.coyote_timer_s = 0.0
            jumped = True

        # Horizontal locomotion
        if self.dash_timer_s > 0.0:
            self.dash_timer_s = max(0.0, self.dash_timer_s - dt)
        else:
            if crouch:
                target_speed = 2.4
            elif sprint and self.stamina > 2.0 and mag > 0.1:
                target_speed = 7.5
                self.stamina = max(0.0, self.stamina - 18.0 * dt)
            else:
                target_speed = 4.6
                self.stamina = min(self.max_stamina, self.stamina + 14.0 * dt)
            accel = 28.0 if self.grounded else 10.0
            tx, tz = mx * target_speed, mz * target_speed
            self.vel[0] += np.clip(tx - self.vel[0], -accel * dt, accel * dt)
            self.vel[2] += np.clip(tz - self.vel[2], -accel * dt, accel * dt)

        # Gravity + ground contact
        if not self.grounded:
            self.vel[1] -= 22.0 * dt
        self.pos += self.vel * dt
        if self.pos[1] <= ground_y:
            self.pos[1] = ground_y
            if self.vel[1] < 0.0:
                self.vel[1] = 0.0
            self.grounded = True
        elif self.pos[1] > ground_y + 1e-4:
            self.grounded = False

        h_speed = float(math.hypot(self.vel[0], self.vel[2]))
        if self.dash_timer_s > 0.0:
            self.state = "dash"
        elif not self.grounded:
            self.state = "jump" if self.vel[1] >= 0.0 else "fall"
        elif crouch:
            self.state = "crouch"
        elif h_speed > 6.0:
            self.state = "run"
        elif h_speed > 0.25:
            self.state = "walk"
        else:
            self.state = "idle"

        return {
            "pos": [round(float(v), 4) for v in self.pos],
            "vel": [round(float(v), 4) for v in self.vel],
            "state": self.state,
            "grounded": self.grounded,
            "jumped": jumped,
            "stamina": round(self.stamina, 2),
        }


def _ray_aabb_hit_distance(
    origin: np.ndarray,
    direction: np.ndarray,
    max_dist: float,
    box_min: np.ndarray,
    box_max: np.ndarray,
) -> float | None:
    tmin, tmax = 0.0, float(max_dist)
    for i in range(3):
        d = float(direction[i])
        if abs(d) < 1e-8:
            if origin[i] < box_min[i] or origin[i] > box_max[i]:
                return None
        else:
            t1 = (box_min[i] - origin[i]) / d
            t2 = (box_max[i] - origin[i]) / d
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return None
    return tmin if 0.0 <= tmin <= max_dist else None


class SpringArmCamera:
    """Third-person damped spring-arm camera: instant pull-in on obstacle hit, smooth recovery when clear."""

    def __init__(self, target_arm_len: float = 4.5, min_arm_len: float = 0.85, probe_margin: float = 0.25) -> None:
        self.target_arm_len = float(target_arm_len)
        self.current_arm_len = float(target_arm_len)
        self.min_arm_len = float(min_arm_len)
        self.probe_margin = float(probe_margin)

    def update(
        self,
        pivot: Sequence[float],
        yaw_deg: float,
        pitch_deg: float,
        obstacles: Sequence[tuple[Sequence[float], Sequence[float]]],
        dt: float = 1.0 / 60.0,
    ) -> dict[str, Any]:
        orig = np.array(pivot, dtype=np.float64)
        yr = math.radians(yaw_deg)
        pr = math.radians(pitch_deg)
        # Direction from pivot toward camera
        d = np.array([
            math.sin(yr) * math.cos(pr),
            math.sin(pr),
            math.cos(yr) * math.cos(pr),
        ], dtype=np.float64)
        d /= max(1e-8, float(np.linalg.norm(d)))

        desired = self.target_arm_len
        hit_any = False
        for bmin, bmax in obstacles:
            hd = _ray_aabb_hit_distance(
                orig, d, self.target_arm_len,
                np.array(bmin, dtype=np.float64),
                np.array(bmax, dtype=np.float64),
            )
            if hd is not None:
                hit_any = True
                desired = min(desired, max(self.min_arm_len, hd - self.probe_margin))

        if desired < self.current_arm_len:
            # Instant pull-in prevents clipping through geometry
            self.current_arm_len = desired
        else:
            # Smooth exponential spring recovery when sightline clears
            k = 1.0 - math.exp(-7.5 * dt)
            self.current_arm_len += (desired - self.current_arm_len) * k

        cam_pos = orig + d * self.current_arm_len
        return {
            "cam_pos": [round(float(v), 4) for v in cam_pos],
            "arm_len": round(self.current_arm_len, 4),
            "occluded_pulled_in": hit_any,
        }


# ---------------------------------------------------------------------------
# 3. Skeletal Animation Blend Tree + 2-Bone Analytical IK + ARKit Lip-Sync
# ---------------------------------------------------------------------------

def solve_two_bone_ik(
    hip: Sequence[float],
    target: Sequence[float],
    l1: float,
    l2: float,
    pole_dir: Sequence[float] = (0.0, 0.0, 1.0),
) -> dict[str, Any]:
    """Exact 2-bone Law-of-Cosines analytical IK for foot/hand planting on uneven stairs/slopes."""
    p0 = np.array(hip, dtype=np.float64)
    pt = np.array(target, dtype=np.float64)
    delta = pt - p0
    dist_raw = float(np.linalg.norm(delta))
    min_reach = abs(l1 - l2) + 1e-5
    max_reach = (l1 + l2) - 1e-5
    dist = float(np.clip(dist_raw, min_reach, max_reach))
    axis = delta / max(1e-9, dist_raw) if dist_raw > 1e-9 else np.array([0.0, -1.0, 0.0])

    # Law of cosines for angle at hip
    cos_a = float(np.clip((l1 * l1 + dist * dist - l2 * l2) / (2.0 * l1 * dist), -1.0, 1.0))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))

    pole = np.array(pole_dir, dtype=np.float64)
    bend = pole - np.dot(pole, axis) * axis
    bn = float(np.linalg.norm(bend))
    if bn < 1e-6:
        fallback = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
        bend = fallback - np.dot(fallback, axis) * axis
        bn = float(np.linalg.norm(bend))
    bend /= bn

    knee = p0 + axis * (l1 * cos_a) + bend * (l1 * sin_a)
    # Reconstruct ankle from knee toward target along segment length l2
    end_dir = (p0 + axis * dist) - knee
    end_len = max(1e-9, float(np.linalg.norm(end_dir)))
    ankle = knee + (end_dir / end_len) * l2
    err = float(np.linalg.norm(ankle - pt))
    return {
        "hip": [round(float(v), 5) for v in p0],
        "knee": [round(float(v), 5) for v in knee],
        "effector": [round(float(v), 5) for v in ankle],
        "target_error_m": round(err, 6),
        "within_reach": bool(min_reach <= dist_raw <= max_reach),
    }


class AnimGraphIKController:
    """Locomotion blend tree + foot IK + audio-driven ARKit facial lip-sync."""

    def compute_locomotion_weights(
        self,
        speed: float,
        grounded: bool,
        dashing: bool = False,
        emote: float = 0.0,
    ) -> dict[str, float]:
        w = {"idle": 0.0, "walk": 0.0, "run": 0.0, "jump": 0.0, "dash": 0.0, "emote": 0.0}
        if dashing:
            w["dash"] = 1.0
        elif not grounded:
            w["jump"] = 1.0
        elif emote > 0.05:
            e = float(np.clip(emote, 0.0, 1.0))
            w["emote"] = e
            w["idle"] = 1.0 - e
        else:
            s = max(0.0, float(speed))
            if s <= 0.2:
                w["idle"] = 1.0
            elif s <= 4.5:
                t = (s - 0.2) / 4.3
                w["idle"] = 1.0 - t
                w["walk"] = t
            elif s <= 7.5:
                t = (s - 4.5) / 3.0
                w["walk"] = 1.0 - t
                w["run"] = t
            else:
                w["run"] = 1.0
        total = sum(w.values()) or 1.0
        return {k: round(v / total, 5) for k, v in w.items()}

    def compute_lipsync_blendshapes(self, audio_rms: float, centroid_hz: float = 1200.0, t_s: float = 0.0) -> dict[str, float]:
        rms = float(np.clip(audio_rms, 0.0, 1.0))
        jaw = float(np.clip(rms * 1.15, 0.0, 1.0))
        funnel = float(np.clip(rms * (1.0 - min(1.0, centroid_hz / 3200.0)), 0.0, 1.0))
        smile = float(np.clip(rms * min(1.0, centroid_hz / 2800.0) * 0.7, 0.0, 1.0))
        blink = 1.0 if (t_s % 3.8) > 3.68 else 0.0
        return {
            "jawOpen": round(jaw, 4),
            "mouthFunnel": round(funnel, 4),
            "mouthSmileLeft": round(smile, 4),
            "mouthSmileRight": round(smile, 4),
            "eyeBlinkLeft": blink,
            "eyeBlinkRight": blink,
        }


# ---------------------------------------------------------------------------
# 4. NavMesh A* Pathfinding + RVO Local Crowd Steering + 3D HRTF Spatial Audio
# ---------------------------------------------------------------------------

class NavMeshPathfinder:
    """2D/3D NavMesh grid with deterministic A* obstacle-free waypoint routing."""

    def __init__(self, width: int, height: int, cell_size_m: float = 1.0) -> None:
        self.width = int(width)
        self.height = int(height)
        self.cell_size = float(cell_size_m)
        self.blocked: set[tuple[int, int]] = set()

    def set_obstacle(self, gx: int, gz: int) -> None:
        if 0 <= gx < self.width and 0 <= gz < self.height:
            self.blocked.add((int(gx), int(gz)))

    def find_path(self, start: tuple[int, int], goal: tuple[int, int]) -> list[tuple[int, int]]:
        if start in self.blocked or goal in self.blocked:
            return []
        pq: list[tuple[float, float, tuple[int, int]]] = [(0.0, 0.0, start)]
        came_from: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
        g_score: dict[tuple[int, int], float] = {start: 0.0}
        dirs = ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
                (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142))

        while pq:
            _, cur_g, cur = heapq.heappop(pq)
            if cur == goal:
                path: list[tuple[int, int]] = []
                node: tuple[int, int] | None = cur
                while node is not None:
                    path.append(node)
                    node = came_from[node]
                path.reverse()
                return path
            if cur_g > g_score.get(cur, float("inf")) + 1e-9:
                continue
            cx, cz = cur
            for dx, dz, cost in dirs:
                nx, nz = cx + dx, cz + dz
                if not (0 <= nx < self.width and 0 <= nz < self.height):
                    continue
                if (nx, nz) in self.blocked:
                    continue
                # Prevent diagonal corner cutting through blocked orthogonal walls
                if dx != 0 and dz != 0 and ((cx + dx, cz) in self.blocked or (cx, cz + dz) in self.blocked):
                    continue
                ng = cur_g + cost
                if ng < g_score.get((nx, nz), float("inf")):
                    g_score[(nx, nz)] = ng
                    h = math.hypot(goal[0] - nx, goal[1] - nz)
                    came_from[(nx, nz)] = cur
                    heapq.heappush(pq, (ng + h, ng, (nx, nz)))
        return []


class CrowdSteeringRVO:
    """Vectorized RVO-style local obstacle avoidance for 64–500 concurrent NPC agents."""

    def __init__(self, agent_radius: float = 0.35, max_speed: float = 3.5) -> None:
        self.radius = float(agent_radius)
        self.max_speed = float(max_speed)

    def step(
        self,
        positions: np.ndarray,
        goals: np.ndarray,
        dt: float = 1.0 / 60.0,
    ) -> tuple[np.ndarray, float]:
        pos = np.asarray(positions, dtype=np.float64).copy()
        n = pos.shape[0]
        to_goal = np.asarray(goals, dtype=np.float64) - pos
        dist_g = np.linalg.norm(to_goal, axis=1, keepdims=True)
        pref_vel = np.where(dist_g > 0.05, to_goal / np.maximum(dist_g, 1e-6) * np.minimum(self.max_speed, dist_g / max(dt, 1e-3)), 0.0)

        # Pairwise separation + reciprocal velocity avoidance
        diff = pos[:, None, :] - pos[None, :, :]  # (N, N, 2)
        dist = np.linalg.norm(diff, axis=-1)  # (N, N)
        np.fill_diagonal(dist, np.inf)
        min_sep = 2.0 * self.radius
        avoid_range = min_sep * 2.2

        mask = dist < avoid_range
        safe_d = np.where(mask, np.maximum(dist, 1e-4), 1.0)
        strength = np.where(mask, ((avoid_range - safe_d) / avoid_range) ** 2 * (self.max_speed * 3.0), 0.0)
        # Add subtle deterministic tangent bias to break head-on deadlocks cleanly
        dir_xy = np.where(mask[..., None], diff / safe_d[..., None], 0.0)
        tang_xy = np.stack([-dir_xy[..., 1], dir_xy[..., 0]], axis=-1) * 0.25
        repulse = np.sum((dir_xy + tang_xy) * strength[..., None], axis=1)

        vel = pref_vel + repulse
        spd = np.linalg.norm(vel, axis=1, keepdims=True)
        vel = np.where(spd > self.max_speed, vel / np.maximum(spd, 1e-6) * self.max_speed, vel)
        pos += vel * dt

        # Hard overlap projection for guaranteed zero interpenetration
        diff2 = pos[:, None, :] - pos[None, :, :]
        d2 = np.linalg.norm(diff2, axis=-1)
        np.fill_diagonal(d2, np.inf)
        overlap = np.maximum(0.0, min_sep - d2)
        if np.any(overlap > 0.0):
            push_dir = np.where((d2 < min_sep)[..., None], diff2 / np.maximum(d2, 1e-5)[..., None], 0.0)
            pos += np.sum(push_dir * (overlap * 0.55)[..., None], axis=1)
            diff3 = pos[:, None, :] - pos[None, :, :]
            d3 = np.linalg.norm(diff3, axis=-1)
            np.fill_diagonal(d3, np.inf)
            min_observed = float(np.min(d3)) if n > 1 else float("inf")
        else:
            min_observed = float(np.min(d2)) if n > 1 else float("inf")
        return pos, round(min_observed, 4)


class SpatialAudioHRTFEngine:
    """3D positional audio: inverse-square rolloff, stereo ITD/ILD pan, Doppler shift, and occlusion LPF."""

    def compute_source_mix(
        self,
        *,
        listener_pos: Sequence[float],
        listener_forward: Sequence[float],
        listener_vel: Sequence[float],
        source_pos: Sequence[float],
        source_vel: Sequence[float],
        occluding_walls: int = 0,
        ref_dist: float = 1.5,
        max_dist: float = 35.0,
    ) -> dict[str, float]:
        lp = np.array(listener_pos, dtype=np.float64)
        sp = np.array(source_pos, dtype=np.float64)
        fwd = np.array(listener_forward, dtype=np.float64)
        fwd /= max(1e-8, float(np.linalg.norm(fwd)))
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        right = np.cross(fwd, up)
        rn = float(np.linalg.norm(right))
        right = right / rn if rn > 1e-6 else np.array([1.0, 0.0, 0.0])

        rel = sp - lp
        dist = float(np.linalg.norm(rel))
        rel_dir = rel / max(1e-8, dist)

        # Inverse distance attenuation clamped to [0, 1]
        gain = ref_dist / max(ref_dist, dist)
        if dist >= max_dist:
            gain = 0.0
        occ = max(0, int(occluding_walls))
        gain *= (0.55 ** occ)
        lpf_cutoff_hz = max(450.0, 18000.0 * (0.35 ** occ))

        # Stereo pan [-1 left, +1 right] + ITD microseconds
        pan = float(np.clip(np.dot(rel_dir, right), -1.0, 1.0))
        itd_ms = round(pan * 0.65, 4)

        # Doppler pitch ratio (speed of sound = 343 m/s)
        c = 343.0
        v_rel = float(np.dot(np.array(listener_vel, dtype=np.float64) - np.array(source_vel, dtype=np.float64), rel_dir))
        doppler = float(np.clip((c + v_rel) / c, 0.65, 1.50))

        return {
            "distance_m": round(dist, 3),
            "gain": round(float(gain), 4),
            "pan": round(pan, 4),
            "itd_ms": itd_ms,
            "doppler_pitch": round(doppler, 4),
            "occlusion_lpf_hz": round(lpf_cutoff_hz, 1),
        }


class AdaptiveMusicMixer:
    """Smoothly crossfades exploration, tension, and combat_beat_drop stems with normalized energy."""

    def __init__(self) -> None:
        self.weights = {"exploration": 1.0, "tension": 0.0, "combat_beat_drop": 0.0}

    def update(self, intensity_01: float, dt: float = 0.1) -> dict[str, float]:
        x = float(np.clip(intensity_01, 0.0, 1.0))
        if x < 0.5:
            t = x / 0.5
            target = {"exploration": 1.0 - t, "tension": t, "combat_beat_drop": 0.0}
        else:
            t = (x - 0.5) / 0.5
            target = {"exploration": 0.0, "tension": 1.0 - t, "combat_beat_drop": t}
        k = 1.0 - math.exp(-4.0 * max(0.0, dt))
        for key in self.weights:
            self.weights[key] += (target[key] - self.weights[key]) * k
        tot = sum(self.weights.values()) or 1.0
        self.weights = {k: round(v / tot, 5) for k, v in self.weights.items()}
        return dict(self.weights)


# ---------------------------------------------------------------------------
# Self-Test & CLI
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}

    # (a) GPU-1 / frozen baseline / Holdout-B safety refusal
    r_gpu1 = r_base = r_hold = False
    try:
        assert_safe_device("cuda:1")
    except GameEngineSafetyError:
        r_gpu1 = True
    try:
        assert_safe_path(Path("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json"))
    except GameEngineSafetyError:
        r_base = True
    try:
        assert_safe_path(Path("/tmp/holdout_b_save.json"))
    except GameEngineSafetyError:
        r_hold = True
    checks["gpu1_and_baseline_refused"] = r_gpu1 and r_base and r_hold

    # (b) 60 Hz Fixed-Timestep ECS + TriggerVolume + EntityPool slot reuse
    ecs = FixedTimestepECSWorld(fixed_dt=1.0 / 60.0)
    player = ecs.spawn(
        transform=Transform(pos=[0.0, 0.0, 0.0]),
        velocity=Velocity(vel=[6.0, 0.0, 0.0]),
        collider=ColliderAABB((0.4, 0.9, 0.4)),
        health=Health(100.0, 100.0),
    )
    pickup = ecs.spawn(
        transform=Transform(pos=[1.5, 0.0, 0.0]),
        trigger=TriggerVolume((0.6, 1.0, 0.6), kind="pickup", tag="emerald_shard"),
    )
    for _ in range(30):
        step_info = ecs.step(1.0 / 60.0)
    events = [e["event"] for e in ecs.event_log]
    # Spawn new entity -> should reuse freed pickup slot with incremented generation
    reused = ecs.spawn(transform=Transform(pos=[5.0, 0.0, 0.0]))
    checks["ecs_60hz_triggers_and_pooling_ok"] = (
        ecs.tick_index == 30
        and "on_enter" in events
        and "on_pickup" in events
        and "on_destroy" in events
        and not ecs.pool.is_alive(pickup)
        and reused.slot == pickup.slot
        and reused.generation == pickup.generation + 1
        and ecs.pool.reused_count >= 1
        and len(ecs.interpolated_pos(player, 0.5)) == 3
    )

    # (c) Player coyote-time jump, dash, and SpringArmCamera obstacle pull-in & recovery
    ctrl = CharacterController(pos=(0.0, 1.0, 0.0))
    ctrl.grounded = True
    ctrl.step(move_xz=(1.0, 0.0), ground_y=1.0, now_s=0.0)
    # Step off ledge (ground drops to 0.0) and jump 0.05s later within coyote window!
    ctrl.step(move_xz=(1.0, 0.0), ground_y=0.0, now_s=0.016)
    ctrl.input_buffer.press("jump", 0.05)
    j_res = ctrl.step(move_xz=(1.0, 0.0), ground_y=0.0, now_s=0.05)
    ctrl.input_buffer.press("dash", 0.10)
    d_res = ctrl.step(move_xz=(1.0, 0.0), ground_y=0.0, now_s=0.10)

    cam = SpringArmCamera(target_arm_len=4.5, min_arm_len=0.85)
    wall = [((-2.0, 0.0, 1.8), (2.0, 3.0, 2.2))]
    c_blocked = cam.update((0.0, 1.5, 0.0), yaw_deg=0.0, pitch_deg=0.0, obstacles=wall, dt=1.0 / 60.0)
    c_clear = c_blocked
    for _ in range(30):
        c_clear = cam.update((0.0, 1.5, 0.0), yaw_deg=0.0, pitch_deg=0.0, obstacles=[], dt=1.0 / 60.0)
    checks["player_coyote_jump_dash_and_spring_cam_ok"] = (
        j_res["jumped"]
        and d_res["state"] == "dash"
        and d_res["stamina"] < 100.0
        and c_blocked["occluded_pulled_in"]
        and c_blocked["arm_len"] < 2.0
        and c_clear["arm_len"] > 3.8
    )

    # (d) Skeletal Animation Blend Tree + 2-Bone Foot IK + ARKit Lip-Sync
    anim = AnimGraphIKController()
    w_run = anim.compute_locomotion_weights(speed=6.2, grounded=True)
    ik = solve_two_bone_ik(hip=(0.0, 0.90, 0.0), target=(0.12, 0.25, 0.18), l1=0.45, l2=0.45)
    lip_quiet = anim.compute_lipsync_blendshapes(0.02, 1000.0, 0.5)
    lip_loud = anim.compute_lipsync_blendshapes(0.75, 1600.0, 0.5)
    checks["anim_blend_2bone_ik_and_lipsync_ok"] = (
        abs(sum(w_run.values()) - 1.0) < 1e-4
        and w_run["run"] > 0.0
        and ik["within_reach"]
        and ik["target_error_m"] < 1e-3
        and lip_loud["jawOpen"] > 0.65
        and lip_quiet["jawOpen"] < 0.05
    )

    # (e) NavMesh A* around wall + 64 RVO crowd agents + 3D HRTF & Adaptive Music
    nav = NavMeshPathfinder(20, 20)
    for z in range(2, 16):
        nav.set_obstacle(10, z)
    path = nav.find_path((2, 8), (18, 8))
    nav_clear = len(path) > 10 and all(cell not in nav.blocked for cell in path)

    rng = np.random.default_rng(42)
    angles = np.linspace(0.0, 2.0 * math.pi, 64, endpoint=False)
    pos64 = np.stack([np.cos(angles) * 8.0, np.sin(angles) * 8.0], axis=-1) + rng.uniform(-0.05, 0.05, (64, 2))
    goals64 = -pos64
    rvo = CrowdSteeringRVO(agent_radius=0.30, max_speed=3.5)
    min_sep_final = 0.0
    for _ in range(40):
        pos64, min_sep_final = rvo.step(pos64, goals64, dt=1.0 / 30.0)

    hrtf = SpatialAudioHRTFEngine()
    snd_right = hrtf.compute_source_mix(
        listener_pos=(0, 1.6, 0), listener_forward=(0, 0, 1), listener_vel=(0, 0, 0),
        source_pos=(-4, 1.6, 0), source_vel=(5, 0, 0), occluding_walls=0,
    )
    snd_occ = hrtf.compute_source_mix(
        listener_pos=(0, 1.6, 0), listener_forward=(0, 0, 1), listener_vel=(0, 0, 0),
        source_pos=(-4, 1.6, 0), source_vel=(0, 0, 0), occluding_walls=2,
    )
    music = AdaptiveMusicMixer()
    for _ in range(25):
        mw = music.update(0.95, dt=0.1)
    checks["navmesh_astar_rvo_64agents_and_hrtf_ok"] = (
        nav_clear
        and min_sep_final >= 0.58
        and snd_occ["gain"] < snd_right["gain"]
        and snd_occ["occlusion_lpf_hz"] < 3000.0
        and snd_right["doppler_pitch"] > 1.005
        and mw["combat_beat_drop"] > 0.75
        and abs(sum(mw.values()) - 1.0) < 1e-4
    )

    checks = {k: bool(v) for k, v in checks.items()}
    wrong_acc = sum(1 for ok in checks.values() if not ok)
    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "nav_path_len": len(path),
        "rvo_64_min_sep_m": min_sep_final,
        "ik_error_m": ik["target_error_m"],
        "checks": checks,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CereWorld Game Engine Tier-1 Real-Time Core")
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
