#!/usr/bin/env python3
"""Cere OmniWorld — Deterministic Avatar Rigging & Animation Solver.

Pure Python stdlib (math, dataclasses, json, argparse, time). No external deps.
Compatible with Realtime-Venus / Kokoro audio pipeline, PhysicsKernel contacts,
and gsplat_usd_renderer.py USD output.

Modules
=======
1. Vec3 math helpers — exact float-stable vector operations.
2. FABRIK solver — strict bone-length preservation (reachable & unreachable),
   HumanoidRig (5 chains) and QuadrupedRig (6 chains) factories.
3. ARKit-52 blendshapes — canonical 52 names, audio-driven lip-sync & expression
   solver using RMS energy, ZCR, spectral centroid.
4. Spring-Damper secondary motion — critically-damped 3D spring, PhysicsKernel
   contact recoil, AvatarSolver orchestrating all subsystems per frame.

Design philosophy: deterministic code owns rig geometry, IK solving, facial
animation, and secondary motion. No neural component touches these invariants.

Safety rules (CERE policy, enforced here):
  * Pure Python stdlib — CPU-only, zero torch/GPU dependency.
  * NEVER touches GPU 1 (:18307, :18308, cere-t4, gpu1, gpu_1).
  * NEVER writes frozen baseline files.
  * --self-test is 100% hermetic: no host paths, no network.

Usage:
  avatar_rig_solver.py --self-test
  avatar_rig_solver.py --demo
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
import unittest
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# 1. STRICT SAFETY
# ---------------------------------------------------------------------------

FORBIDDEN_GPU_PATTERNS = [
    ":18307",
    ":18308",
    "cere-t4",
    "gpu1",
    "gpu_1",
    "cuda:1",
]

FROZEN_BASELINES = {
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
}


class SafetyError(RuntimeError):
    """Raised when a safety constraint is violated."""


def assert_safe_path(path: str) -> None:
    """Ensure a path does not target forbidden baselines or external GPUs."""
    for pat in FORBIDDEN_GPU_PATTERNS:
        if pat in path:
            raise SafetyError(f"Forbidden GPU/device string in path: {path}")
    name = path.rsplit("/", 1)[-1] if "/" in path else path
    if name in FROZEN_BASELINES:
        raise SafetyError(f"Forbidden frozen baseline path: {path}")


def assert_gpu0_only(device: str) -> bool:
    """Allow only GPU 0 / CPU. Reject any GPU-1 hints."""
    d = str(device).strip().lower()
    for pat in FORBIDDEN_GPU_PATTERNS:
        if pat in d:
            raise SafetyError(f"Forbidden GPU/device string: {device}")
    return True


# ---------------------------------------------------------------------------
# 2. VEC3 MATH HELPERS
# ---------------------------------------------------------------------------

Vec3 = Tuple[float, float, float]

EPSILON = 1e-12


def v3_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v3_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v3_scale(v: Vec3, s: float) -> Vec3:
    return (v[0] * s, v[1] * s, v[2] * s)


def v3_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v3_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def v3_norm(v: Vec3) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def v3_normalize(v: Vec3) -> Vec3:
    n = v3_norm(v)
    if n < EPSILON:
        return (0.0, 0.0, 0.0)
    return (v[0] / n, v[1] / n, v[2] / n)


def v3_lerp(a: Vec3, b: Vec3, t: float) -> Vec3:
    t = max(0.0, min(1.0, t))
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)


def v3_clamp_length(v: Vec3, max_len: float) -> Vec3:
    """Clamp vector magnitude to max_len without changing direction."""
    n = v3_norm(v)
    if n <= max_len or n < EPSILON:
        return v
    s = max_len / n
    return (v[0] * s, v[1] * s, v[2] * s)


# ---------------------------------------------------------------------------
# 3. FABRIK IK SOLVER
# ---------------------------------------------------------------------------


@dataclass
class IKChain:
    """A chain of joints forming a kinematic chain for IK solving."""
    name: str
    joint_names: List[str]
    positions: List[Vec3]  # initial rest positions
    bone_lengths: List[float]  # len == len(positions) - 1
    max_reach: float  # sum of bone_lengths
    pole_target: Optional[Vec3] = None
    hinge_limits: Optional[List[Tuple[float, float]]] = None  # min/max angle per joint


@dataclass
class SolveResult:
    """Result of a FABRIK solve."""
    positions: List[Vec3]
    target_error: float
    max_bone_length_error: float
    iterations: int
    reachable: bool


def _compute_bone_lengths(positions: List[Vec3]) -> List[float]:
    """Compute bone lengths from joint positions."""
    lengths = []
    for i in range(len(positions) - 1):
        lengths.append(v3_norm(v3_sub(positions[i + 1], positions[i])))
    return lengths


def _preserve_bone_lengths(positions: List[Vec3], bone_lengths: List[float], root: Vec3) -> List[Vec3]:
    """Forward pass: walk from root, enforcing exact bone lengths."""
    result = [root]
    for i in range(len(bone_lengths)):
        direction = v3_normalize(v3_sub(positions[i + 1], positions[i]))
        # If direction is degenerate, use a fallback
        if v3_norm(direction) < EPSILON:
            direction = (0.0, 1.0, 0.0)
        next_pos = v3_add(result[i], v3_scale(direction, bone_lengths[i]))
        result.append(next_pos)
    return result


def solve_fabrik(
    chain: IKChain,
    target: Vec3,
    tolerance: float = 1e-6,
    max_iters: int = 32,
) -> SolveResult:
    """Exact FABRIK solver preserving bone lengths and root position.

    Handles both reachable and unreachable targets. When the target exceeds
    max_reach, the chain extends toward it in a straight line while strictly
    preserving all bone lengths.
    """
    positions = list(chain.positions)
    n = len(positions)
    bone_lengths = list(chain.bone_lengths)
    root = positions[0]
    total_length = sum(bone_lengths)

    # Clamp target to max_reach from root
    root_to_target = v3_sub(target, root)
    dist_to_target = v3_norm(root_to_target)
    reachable = dist_to_target <= total_length + tolerance

    # If unreachable, move target to full extension
    if not reachable:
        direction = v3_normalize(root_to_target)
        if v3_norm(direction) < EPSILON:
            direction = (0.0, 1.0, 0.0)
        clamped_target = v3_add(root, v3_scale(direction, total_length))
    else:
        clamped_target = target

    # FABRIK iterations
    for iteration in range(max_iters):
        # Backward pass: move end effector to target, walk back to root
        positions[n - 1] = clamped_target
        for i in range(n - 2, -1, -1):
            direction = v3_normalize(v3_sub(positions[i], positions[i + 1]))
            if v3_norm(direction) < EPSILON:
                direction = (0.0, 1.0, 0.0)
            positions[i] = v3_add(positions[i + 1], v3_scale(direction, bone_lengths[i]))

        # Forward pass: enforce bone lengths from root
        positions = _preserve_bone_lengths(positions, bone_lengths, root)

        # Check convergence
        end_error = v3_norm(v3_sub(positions[n - 1], clamped_target))
        if end_error < tolerance:
            break

    # Compute errors
    final_bone_lengths = _compute_bone_lengths(positions)
    max_bone_err = 0.0
    for i in range(len(bone_lengths)):
        err = abs(final_bone_lengths[i] - bone_lengths[i])
        if err > max_bone_err:
            max_bone_err = err

    target_error = v3_norm(v3_sub(positions[n - 1], clamped_target))
    # Verify root invariance
    root_error = v3_norm(v3_sub(positions[0], root))

    # If root drifted (should never happen), fix it
    if root_error > 0.0:
        positions = _preserve_bone_lengths(positions, bone_lengths, root)
        # Recompute errors after fix
        final_bone_lengths = _compute_bone_lengths(positions)
        max_bone_err = max(abs(final_bone_lengths[i] - bone_lengths[i]) for i in range(len(bone_lengths)))
        target_error = v3_norm(v3_sub(positions[n - 1], clamped_target))

    return SolveResult(
        positions=positions,
        target_error=target_error,
        max_bone_length_error=max_bone_err,
        iterations=iteration + 1 if max_iters > 0 else 0,
        reachable=reachable,
    )


def _import_metal_accel():
    try:
        from tools.omniworld import metal_accel as _ma
        return _ma
    except ImportError:
        import os as _os
        _dir = _os.path.dirname(_os.path.abspath(__file__))
        if _dir not in sys.path:
            sys.path.insert(0, _dir)
        try:
            import metal_accel as _ma
            return _ma
        except ImportError:
            return None


def solve_fabrik_batch(
    chains: List[IKChain],
    targets: List[Vec3],
    tolerance: float = 1e-4,
    max_iters: int = 32,
    use_metal: bool = True,
) -> Tuple[List[SolveResult], str]:
    """Batch-solve multiple IKChains, accelerating uniform batches through
    ``libaxon_metal.so`` AVX-512 (``metal_accel.fabrik_batch``) with exact
    pure-Python ``solve_fabrik`` fallback when unavailable or ragged."""
    if len(chains) != len(targets):
        raise ValueError("chains and targets must have identical length")
    if not chains:
        return [], "python_fallback"

    ma = _import_metal_accel() if use_metal else None
    n_joints = len(chains[0].positions)
    uniform = (
        n_joints >= 2
        and all(len(c.positions) == n_joints and len(c.bone_lengths) == n_joints - 1 for c in chains)
    )
    if ma is not None and uniform:
        joints_in = [list(c.positions) for c in chains]
        bones_in = [list(c.bone_lengths) for c in chains]
        solved_pts, backend = ma.fabrik_batch(
            joints_in, bones_in, targets, max_iters=max_iters, tol=tolerance, use_metal=True
        )
        if backend == "axon_metal_avx512":
            results: List[SolveResult] = []
            for chain, tgt, pts in zip(chains, targets, solved_pts):
                root = chain.positions[0]
                total_len = sum(chain.bone_lengths)
                dist = v3_norm(v3_sub(tgt, root))
                reachable = dist <= total_len + tolerance
                clamped = tgt if reachable else v3_add(root, v3_scale(v3_normalize(v3_sub(tgt, root)), total_len))
                final_lens = _compute_bone_lengths(pts)
                max_bone_err = max(abs(final_lens[i] - chain.bone_lengths[i]) for i in range(len(chain.bone_lengths)))
                tgt_err = v3_norm(v3_sub(pts[-1], clamped))
                results.append(SolveResult(
                    positions=pts,
                    target_error=tgt_err,
                    max_bone_length_error=max_bone_err,
                    iterations=max_iters,
                    reachable=reachable,
                ))
            return results, backend

    return [solve_fabrik(c, t, tolerance=tolerance, max_iters=max_iters) for c, t in zip(chains, targets)], "python_fallback"


# ---------------------------------------------------------------------------
# 4. RIG FACTORIES
# ---------------------------------------------------------------------------


def create_humanoid_rig() -> Dict[str, IKChain]:
    """Standard humanoid rig with 5 IK chains.

    Chains: spine_head (4 joints), arm_L (4), arm_R (4), leg_L (4), leg_R (4).
    Each chain has 3 bones.
    """
    # Rest pose: centered at origin, Y-up
    # Spine: hips -> spine -> chest -> head
    spine_positions = [
        (0.0, 0.0, 0.0),    # hips (root)
        (0.0, 0.25, 0.0),   # spine
        (0.0, 0.50, 0.0),   # chest
        (0.0, 0.75, 0.0),   # head
    ]

    # Arms: shoulder -> upper_arm -> forearm -> hand
    arm_L_positions = [
        (0.20, 0.50, 0.0),  # shoulder
        (0.40, 0.50, 0.0),  # upper_arm
        (0.60, 0.50, 0.0),  # forearm
        (0.80, 0.50, 0.0),  # hand
    ]
    arm_R_positions = [
        (-0.20, 0.50, 0.0),
        (-0.40, 0.50, 0.0),
        (-0.60, 0.50, 0.0),
        (-0.80, 0.50, 0.0),
    ]

    # Legs: hip -> thigh -> shin -> foot
    leg_L_positions = [
        (0.10, 0.0, 0.0),   # hip
        (0.10, -0.25, 0.0), # thigh
        (0.10, -0.50, 0.0), # shin
        (0.10, -0.75, 0.0), # foot
    ]
    leg_R_positions = [
        (-0.10, 0.0, 0.0),
        (-0.10, -0.25, 0.0),
        (-0.10, -0.50, 0.0),
        (-0.10, -0.75, 0.0),
    ]

    chains = {}
    for name, positions, joint_names in [
        ("spine_head", spine_positions, ["hips", "spine", "chest", "head"]),
        ("arm_L", arm_L_positions, ["shoulder_L", "upper_arm_L", "forearm_L", "hand_L"]),
        ("arm_R", arm_R_positions, ["shoulder_R", "upper_arm_R", "forearm_R", "hand_R"]),
        ("leg_L", leg_L_positions, ["hip_L", "thigh_L", "shin_L", "foot_L"]),
        ("leg_R", leg_R_positions, ["hip_R", "thigh_R", "shin_R", "foot_R"]),
    ]:
        bone_lengths = _compute_bone_lengths(positions)
        max_reach = sum(bone_lengths)
        chains[name] = IKChain(
            name=name,
            joint_names=joint_names,
            positions=positions,
            bone_lengths=bone_lengths,
            max_reach=max_reach,
        )

    return chains


def create_quadruped_rig() -> Dict[str, IKChain]:
    """Quadruped rig for pets/creatures.

    Chains: spine_head (4 joints), leg_FL, leg_FR, leg_RL, leg_RR (4 each), tail (4).
    """
    # Spine: tail_base -> mid_spine -> neck -> head
    spine_positions = [
        (0.0, 0.0, 0.0),     # base
        (0.20, 0.0, 0.0),    # mid_spine
        (0.40, 0.0, 0.0),    # neck
        (0.55, 0.0, 0.0),    # head
    ]

    # Front legs: shoulder -> upper -> lower -> paw
    leg_FL_positions = [
        (0.15, 0.0, 0.15),   # shoulder
        (0.15, -0.15, 0.15), # upper
        (0.15, -0.30, 0.15), # lower
        (0.15, -0.40, 0.15), # paw
    ]
    leg_FR_positions = [
        (0.15, 0.0, -0.15),
        (0.15, -0.15, -0.15),
        (0.15, -0.30, -0.15),
        (0.15, -0.40, -0.15),
    ]

    # Rear legs
    leg_RL_positions = [
        (-0.15, 0.0, 0.15),
        (-0.15, -0.15, 0.15),
        (-0.15, -0.30, 0.15),
        (-0.15, -0.40, 0.15),
    ]
    leg_RR_positions = [
        (-0.15, 0.0, -0.15),
        (-0.15, -0.15, -0.15),
        (-0.15, -0.30, -0.15),
        (-0.15, -0.40, -0.15),
    ]

    # Tail: base -> mid1 -> mid2 -> tip
    tail_positions = [
        (-0.20, 0.0, 0.0),   # base (at rear)
        (-0.35, 0.0, 0.0),   # mid1
        (-0.50, 0.0, 0.0),   # mid2
        (-0.65, 0.0, 0.0),   # tip
    ]

    chains = {}
    for name, positions, joint_names in [
        ("spine_head", spine_positions, ["base", "mid_spine", "neck", "head"]),
        ("leg_FL", leg_FL_positions, ["shoulder_FL", "upper_FL", "lower_FL", "paw_FL"]),
        ("leg_FR", leg_FR_positions, ["shoulder_FR", "upper_FR", "lower_FR", "paw_FR"]),
        ("leg_RL", leg_RL_positions, ["shoulder_RL", "upper_RL", "lower_RL", "paw_RL"]),
        ("leg_RR", leg_RR_positions, ["shoulder_RR", "upper_RR", "lower_RR", "paw_RR"]),
        ("tail", tail_positions, ["tail_base", "tail_mid1", "tail_mid2", "tail_tip"]),
    ]:
        bone_lengths = _compute_bone_lengths(positions)
        max_reach = sum(bone_lengths)
        chains[name] = IKChain(
            name=name,
            joint_names=joint_names,
            positions=positions,
            bone_lengths=bone_lengths,
            max_reach=max_reach,
        )

    return chains


# ---------------------------------------------------------------------------
# 5. ARKIT 52 FACIAL BLENDSHAPES
# ---------------------------------------------------------------------------

ARKIT_52_NAMES = (
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "noseSneerLeft",
    "noseSneerRight",
    "tongueOut",
)

# Verify at import time
assert len(ARKIT_52_NAMES) == 52, f"ARKIT_52_NAMES has {len(ARKIT_52_NAMES)} entries, expected 52"
assert len(set(ARKIT_52_NAMES)) == 52, "ARKIT_52_NAMES has duplicates"

# ---------------------------------------------------------------------------
# 6. AUDIO-DRIVEN FACIAL SOLVER
# ---------------------------------------------------------------------------


def _compute_rms(samples: List[float]) -> float:
    """Root mean square energy of PCM samples."""
    if not samples:
        return 0.0
    sum_sq = sum(s * s for s in samples)
    return math.sqrt(sum_sq / len(samples))


def _compute_zcr(samples: List[float], threshold: float = 0.01) -> float:
    """Zero-crossing rate — higher values indicate sibilants/fricatives."""
    if len(samples) < 2:
        return 0.0
    crossings = 0
    sign = 0.0
    for s in samples:
        if s > threshold:
            if sign < 0:
                crossings += 1
            sign = 1.0
        elif s < -threshold:
            if sign > 0:
                crossings += 1
            sign = -1.0
    return crossings / (len(samples) - 1)


def _compute_spectral_centroid(samples: List[float], sample_rate: int = 16000) -> float:
    """Spectral centroid via DFT magnitude spectrum (simplified band energy).

    Uses Goertzel-like bandpass analysis across 8 bands instead of full DFT
    for efficiency. Returns centroid in Hz normalized to [0, 1] where 0=low,
    1=high frequency content.
    """
    if not samples:
        return 0.0

    # Define 8 frequency bands (0 to Nyquist)
    nyquist = sample_rate / 2.0
    n_bands = 8
    band_edges = [i * nyquist / n_bands for i in range(n_bands + 1)]

    # Compute energy in each band using simple DFT
    n = min(len(samples), 256)  # limit for performance
    band_energies = [0.0] * n_bands

    for k in range(n_bands):
        f_lo = band_edges[k]
        f_hi = band_edges[k + 1]
        f_mid = (f_lo + f_hi) / 2.0

        # Compute energy at this frequency band
        energy = 0.0
        for i in range(n):
            angle = 2.0 * math.pi * f_mid * i / sample_rate
            energy += samples[i] * math.cos(angle)
        # Normalize by n
        energy = abs(energy) / n
        band_energies[k] = energy * energy  # power spectrum

    total_energy = sum(band_energies)
    if total_energy < EPSILON:
        return 0.0

    # Compute centroid as weighted average of band centers
    centroid = 0.0
    for k in range(n_bands):
        f_mid = (band_edges[k] + band_edges[k + 1]) / 2.0
        centroid += f_mid * band_energies[k]
    centroid /= total_energy

    # Normalize to [0, 1] relative to Nyquist
    return min(1.0, centroid / nyquist)


def _smooth_step(t: float) -> float:
    """Smooth interpolation (Hermite) for natural transitions."""
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _clamp01(v: float) -> float:
    """Clamp value to [0.0, 1.0]."""
    return max(0.0, min(1.0, v))


def solve_face_from_audio(
    pcm_samples: List[float],
    sample_rate: int = 16000,
    phoneme_hint: Optional[str] = None,
    emotion: str = "neutral",
    gaze_yaw: float = 0.0,
    gaze_pitch: float = 0.0,
    blink_phase: float = 0.0,
) -> Dict[str, float]:
    """Audio-driven deterministic lip-sync & expression solver.

    Analyzes PCM audio to produce all 52 ARKit blendshape values clamped to [0, 1].

    Args:
        pcm_samples: Float PCM samples in [-1, 1] range.
        sample_rate: Audio sample rate (default 16000).
        phoneme_hint: Optional phoneme hint for viseme targeting.
        emotion: Emotion string ('neutral', 'happy', 'sad', 'angry', 'surprised').
        gaze_yaw: Horizontal gaze angle in radians.
        gaze_pitch: Vertical gaze angle in radians.
        blink_phase: Blink cycle phase in [0, 1] for periodic blinking.

    Returns:
        Dictionary mapping all 52 ARKit names to blendshape values in [0, 1].
    """
    # Initialize all blendshapes to 0
    result = {name: 0.0 for name in ARKIT_52_NAMES}

    # Compute audio features
    rms = _compute_rms(pcm_samples)
    zcr = _compute_zcr(pcm_samples)
    spectral_centroid = _compute_spectral_centroid(pcm_samples, sample_rate)

    # --- Jaw and mouth driven by RMS energy ---
    # RMS maps to jaw open and mouth shapes
    jaw_amount = _clamp01(rms * 8.0)  # Scale RMS to reasonable range
    mouth_open = _clamp01(rms * 6.0)

    result["jawOpen"] = jaw_amount
    result["jawForward"] = _clamp01(jaw_amount * 0.3)

    # Spectral centroid drives mouth shape: high freq = funnel/pucker (fricatives)
    # low freq = open/smile (vowels)
    funnel_amount = _clamp01((spectral_centroid - 0.3) * 2.0)
    pucker_amount = _clamp01((spectral_centroid - 0.5) * 2.0)

    result["mouthFunnel"] = funnel_amount * mouth_open
    result["mouthPucker"] = pucker_amount * mouth_open
    result["mouthStretchLeft"] = _clamp01(mouth_open * 0.5 + funnel_amount * 0.3)
    result["mouthStretchRight"] = _clamp01(mouth_open * 0.5 + funnel_amount * 0.3)
    result["mouthClose"] = _clamp01((1.0 - mouth_open) * 0.5) if rms < 0.01 else 0.0

    # Smile driven by emotion and some audio content
    smile_base = 0.0
    if emotion == "happy":
        smile_base = 0.4
    elif emotion == "surprised":
        smile_base = 0.1
    result["mouthSmileLeft"] = _clamp01(smile_base + mouth_open * 0.2)
    result["mouthSmileRight"] = _clamp01(smile_base + mouth_open * 0.2)

    # ZCR high -> sibilants -> cheek puff and mouth shapes
    sibilant_amount = _clamp01(zcr * 2.0)
    result["cheekPuff"] = _clamp01(sibilant_amount * mouth_open * 0.5)
    result["cheekSquintLeft"] = _clamp01(sibilant_amount * 0.3)
    result["cheekSquintRight"] = _clamp01(sibilant_amount * 0.3)

    # --- Phoneme hint overrides ---
    if phoneme_hint:
        hint = phoneme_hint.lower().strip()
        if hint in ("ah", "aa", "father"):
            result["jawOpen"] = max(result["jawOpen"], 0.7)
            result["mouthFunnel"] = min(result["mouthFunnel"], 0.2)
        elif hint in ("oo", "u", "boot"):
            result["mouthPucker"] = max(result["mouthPucker"], 0.8)
            result["mouthFunnel"] = max(result["mouthFunnel"], 0.6)
        elif hint in ("ee", "cheese"):
            result["mouthSmileLeft"] = max(result["mouthSmileLeft"], 0.6)
            result["mouthSmileRight"] = max(result["mouthSmileRight"], 0.6)
            result["mouthStretchLeft"] = max(result["mouthStretchLeft"], 0.5)
            result["mouthStretchRight"] = max(result["mouthStretchRight"], 0.5)
        elif hint in ("s", "ss", "sh"):
            result["cheekPuff"] = max(result["cheekPuff"], 0.4)
            result["mouthPucker"] = max(result["mouthPucker"], 0.3)
        elif hint in ("m", "b", "p"):
            result["mouthClose"] = max(result["mouthClose"], 0.8)
            result["jawOpen"] = min(result["jawOpen"], 0.1)
        elif hint == "tongue":
            result["tongueOut"] = 0.9

    # --- Emotion modifiers ---
    if emotion == "sad":
        result["browInnerUp"] = max(result["browInnerUp"], 0.4)
        result["browDownLeft"] = 0.0
        result["browDownRight"] = 0.0
        result["mouthFrownLeft"] = max(result["mouthFrownLeft"], 0.5)
        result["mouthFrownRight"] = max(result["mouthFrownRight"], 0.5)
    elif emotion == "angry":
        result["browDownLeft"] = max(result["browDownLeft"], 0.6)
        result["browDownRight"] = max(result["browDownRight"], 0.6)
        result["noseSneerLeft"] = max(result["noseSneerLeft"], 0.3)
        result["noseSneerRight"] = max(result["noseSneerRight"], 0.3)
    elif emotion == "surprised":
        result["browInnerUp"] = max(result["browInnerUp"], 0.5)
        result["browOuterUpLeft"] = max(result["browOuterUpLeft"], 0.4)
        result["browOuterUpRight"] = max(result["browOuterUpRight"], 0.4)
        result["eyeWideLeft"] = max(result["eyeWideLeft"], 0.5)
        result["eyeWideRight"] = max(result["eyeWideRight"], 0.5)
        result["jawOpen"] = max(result["jawOpen"], 0.3)

    # --- Gaze ---
    # Clamp gaze angles
    gaze_yaw = max(-1.0, min(1.0, gaze_yaw))
    gaze_pitch = max(-1.0, min(1.0, gaze_pitch))

    # Horizontal gaze
    if gaze_yaw > 0:
        result["eyeLookOutLeft"] = _clamp01(gaze_yaw)
        result["eyeLookInRight"] = _clamp01(gaze_yaw)
    else:
        result["eyeLookOutRight"] = _clamp01(-gaze_yaw)
        result["eyeLookInLeft"] = _clamp01(-gaze_yaw)

    # Vertical gaze
    if gaze_pitch > 0:
        result["eyeLookUpLeft"] = _clamp01(gaze_pitch)
        result["eyeLookUpRight"] = _clamp01(gaze_pitch)
    else:
        result["eyeLookDownLeft"] = _clamp01(-gaze_pitch)
        result["eyeLookDownRight"] = _clamp01(-gaze_pitch)

    # --- Blink ---
    # blink_phase in [0, 1]: blink happens around phase 0.0-0.15
    blink_amount = 0.0
    if blink_phase < 0.15:
        # Smooth blink curve
        blink_amount = _smooth_step(1.0 - blink_phase / 0.15)
    elif blink_phase > 0.9:
        # Closing blink at end of cycle
        blink_amount = _smooth_step((blink_phase - 0.9) / 0.1)

    result["eyeBlinkLeft"] = _clamp01(blink_amount)
    result["eyeBlinkRight"] = _clamp01(blink_amount)

    # Eye squint from smiling
    if result["mouthSmileLeft"] > 0.3:
        squint = _clamp01((result["mouthSmileLeft"] - 0.3) * 1.5)
        result["eyeSquintLeft"] = squint
        result["eyeSquintRight"] = squint

    # Final clamp to [0, 1]
    for name in ARKIT_52_NAMES:
        result[name] = _clamp01(result[name])

    return result


# ---------------------------------------------------------------------------
# 7. SPRING-DAMPER SECONDARY MOTION
# ---------------------------------------------------------------------------


@dataclass
class SpringDamper3D:
    """Critically-damped spring-damper for 3D secondary motion.

    Uses analytical critically-damped integration that stays unconditionally
    stable at any frame rate (60-240 Hz+). Supports external impulses for
    PhysicsKernel contact recoil.

    For a critically damped system (damping_ratio=1.0), the closed-form
    solution is: x(t) = (A + B*t) * exp(-omega*t) where omega = sqrt(k/m).
    We apply this per-component analytically for exact stability.
    """
    pos: Vec3 = (0.0, 0.0, 0.0)
    vel: Vec3 = (0.0, 0.0, 0.0)
    stiffness: float = 100.0  # spring constant k (mass normalized to 1)
    damping_ratio: float = 1.0  # 1.0 = critically damped

    def step(
        self,
        target: Vec3,
        dt: float,
        external_impulse: Vec3 = (0.0, 0.0, 0.0),
    ) -> Vec3:
        """Advance the spring one timestep using analytical integration.

        Uses exact exponential decay for critically-damped and near-critical
        systems. Falls back to semi-implicit Euler for heavily under-damped
        cases with sub-stepping for stability.

        Args:
            target: Target position the spring converges to.
            dt: Timestep in seconds.
            external_impulse: External impulse vector (instantaneous velocity change).

        Returns:
            New position after integration.
        """
        if dt <= 0.0:
            return self.pos

        # Apply external impulse (instantaneous velocity change, mass=1)
        if any(c != 0.0 for c in external_impulse):
            self.vel = v3_add(self.vel, external_impulse)

        omega = math.sqrt(self.stiffness)  # natural frequency (mass=1)
        zeta = self.damping_ratio

        # Analytical critically-damped solution (zeta == 1.0)
        # For each component: x(t) = (x0 + (v0 + omega*x0)*t) * exp(-omega*t)
        # where x0 = pos - target (displacement from target)
        # and v0 is velocity relative to target (which is just self.vel)
        if abs(zeta - 1.0) < 0.01:
            # Critically damped analytical solution
            new_pos_list = []
            new_vel_list = []
            for i in range(3):
                x0 = self.pos[i] - target[i]
                v0 = self.vel[i]
                # x(t) = (x0 + (v0 + omega*x0)*t) * exp(-omega*t)
                # v(t) = (v0 - omega*(x0 + (v0 + omega*x0)*t)) * exp(-omega*t) ... simplified:
                # v(t) = (v0 - omega^2*t*(x0 + v0*t)) ... use derivative:
                # Actually: x(t) = exp(-omega*t) * (x0 + (v0 + omega*x0)*t)
                # v(t) = dx/dt = exp(-omega*t) * ((v0 + omega*x0) - omega*(x0 + (v0+omega*x0)*t))
                #        = exp(-omega*t) * (v0 + omega*x0 - omega*x0 - omega*(v0+omega*x0)*t)
                #        = exp(-omega*t) * (v0 - omega*(v0+omega*x0)*t)
                exp_term = math.exp(-omega * dt)
                coeff = v0 + omega * x0
                new_x = exp_term * (x0 + coeff * dt)
                new_v = exp_term * (v0 - omega * coeff * dt)
                new_pos_list.append(new_x + target[i])
                new_vel_list.append(new_v)
            self.pos = (new_pos_list[0], new_pos_list[1], new_pos_list[2])
            self.vel = (new_vel_list[0], new_vel_list[1], new_vel_list[2])

        elif zeta < 1.0:
            # Under-damped: use sub-stepped semi-implicit Euler for stability
            # Determine sub-steps to keep dt_sub small enough
            omega_d = omega * math.sqrt(1.0 - zeta * zeta)
            # Stability requires dt < 2/(omega) for semi-implicit
            max_sub_dt = 1.0 / (omega + 1.0)
            n_sub = max(1, int(math.ceil(dt / max_sub_dt)))
            sub_dt = dt / n_sub
            damping_coeff = 2.0 * zeta * omega

            for _ in range(n_sub):
                displacement = v3_sub(self.pos, target)
                spring_force = v3_scale(displacement, -self.stiffness)
                damping_force = v3_scale(self.vel, -damping_coeff)
                acc = v3_add(spring_force, damping_force)
                self.vel = v3_add(self.vel, v3_scale(acc, sub_dt))
                self.pos = v3_add(self.pos, v3_scale(self.vel, sub_dt))

        else:
            # Over-damped: use sub-stepped semi-implicit Euler
            max_sub_dt = 1.0 / (omega + 1.0)
            n_sub = max(1, int(math.ceil(dt / max_sub_dt)))
            sub_dt = dt / n_sub
            damping_coeff = 2.0 * zeta * omega

            for _ in range(n_sub):
                displacement = v3_sub(self.pos, target)
                spring_force = v3_scale(displacement, -self.stiffness)
                damping_force = v3_scale(self.vel, -damping_coeff)
                acc = v3_add(spring_force, damping_force)
                self.vel = v3_add(self.vel, v3_scale(acc, sub_dt))
                self.pos = v3_add(self.pos, v3_scale(self.vel, sub_dt))

        # NaN guard
        if any(math.isnan(c) or math.isinf(c) for c in self.pos) or \
           any(math.isnan(c) or math.isinf(c) for c in self.vel):
            self.pos = target
            self.vel = (0.0, 0.0, 0.0)

        return self.pos


@dataclass
class SpringChain:
    """A chain of springs for hair/cloth secondary motion."""
    springs: List[SpringDamper3D] = field(default_factory=list)
    bone_lengths: List[float] = field(default_factory=list)

    def step(self, root_pos: Vec3, dt: float, gravity: Vec3 = (0.0, -9.81, 0.0)) -> List[Vec3]:
        """Step all springs in the chain from root."""
        if not self.springs:
            return []

        positions = [root_pos]
        for i, spring in enumerate(self.springs):
            # Target is current position + gravity influence
            grav_offset = v3_scale(gravity, dt * dt * 0.5)
            target = v3_add(positions[i], grav_offset)
            # Apply stiffness for chain coupling
            spring.stiffness = max(spring.stiffness, 50.0)
            new_pos = spring.step(target, dt)
            positions.append(new_pos)

        return positions


# ---------------------------------------------------------------------------
# 8. AVATAR SOLVER ORCHESTRATOR
# ---------------------------------------------------------------------------


@dataclass
class AvatarSolverConfig:
    """Configuration for the AvatarSolver."""
    frame_rate: float = 60.0
    breathing_amplitude: float = 0.01  # meters
    breathing_frequency: float = 0.25  # Hz (breathes per second)
    hair_stiffness: float = 80.0
    cloth_stiffness: float = 120.0


@dataclass
class FrameOutput:
    """Output of one solver frame."""
    joint_positions: Dict[str, List[Vec3]]  # chain_name -> positions
    blendshapes: Dict[str, float]  # ARKit-52 values
    secondary_positions: Dict[str, List[Vec3]]  # spring chain names -> positions
    frame_time: float  # elapsed time in seconds
    fps: float


class AvatarSolver:
    """Main solver orchestrating IK, facial animation, and secondary motion.

    Compatible with PhysicsKernel contact impulses and Realtime-Venus/Kokoro
    audio pipeline.
    """

    def __init__(self, rig_type: str = "humanoid", config: Optional[AvatarSolverConfig] = None):
        """Initialize the avatar solver.

        Args:
            rig_type: 'humanoid' or 'quadruped'.
            config: Optional configuration override.
        """
        self.config = config or AvatarSolverConfig()
        self.rig_type = rig_type

        if rig_type == "humanoid":
            self.chains = create_humanoid_rig()
        elif rig_type == "quadruped":
            self.chains = create_quadruped_rig()
        else:
            raise ValueError(f"Unknown rig_type: {rig_type}")

        # Store current positions for each chain
        self.current_positions: Dict[str, List[Vec3]] = {
            name: list(chain.positions) for name, chain in self.chains.items()
        }

        # Secondary motion springs
        self.hair_spring = SpringDamper3D(
            pos=(0.0, 0.80, 0.0),
            stiffness=self.config.hair_stiffness,
        )
        self.cloth_spring = SpringDamper3D(
            pos=(0.0, 0.30, 0.0),
            stiffness=self.config.cloth_stiffness,
        )

        # Time tracking
        self.elapsed_time = 0.0
        self.blink_cycle = 0.0

        # Previous blendshapes for smoothing
        self.prev_blendshapes: Dict[str, float] = {name: 0.0 for name in ARKIT_52_NAMES}

    def step(
        self,
        dt: float,
        ik_targets: Optional[Dict[str, Vec3]] = None,
        pcm_frame: Optional[List[float]] = None,
        contact_impulses: Optional[Dict[str, Vec3]] = None,
        emotion: str = "neutral",
        gaze: Optional[Tuple[float, float]] = None,
    ) -> FrameOutput:
        """Advance the avatar solver by one frame.

        Args:
            dt: Timestep in seconds.
            ik_targets: Dictionary mapping chain names to target positions.
            pcm_frame: PCM audio samples for this frame (for lip-sync).
            contact_impulses: Dictionary mapping chain names to impulse vectors.
            emotion: Current emotion string.
            gaze: Tuple of (yaw, pitch) gaze angles in radians.

        Returns:
            FrameOutput with joint positions, blendshapes, and secondary motion.
        """
        self.elapsed_time += dt

        # --- 1. IK Solving ---
        joint_positions = {}
        max_bone_error = 0.0

        for chain_name, chain in self.chains.items():
            if ik_targets and chain_name in ik_targets:
                # Solve IK to target
                result = solve_fabrik(chain, ik_targets[chain_name])
                positions = result.positions
                max_bone_error = max(max_bone_error, result.max_bone_length_error)
            else:
                # Use current positions (no IK target)
                positions = self.current_positions[chain_name]

            joint_positions[chain_name] = positions

        # --- 2. Facial Animation ---
        if pcm_frame is None:
            pcm_frame = [0.0] * 160  # silence frame

        gaze_yaw, gaze_pitch = gaze if gaze else (0.0, 0.0)

        # Update blink cycle
        blink_rate = 0.3  # blinks per second
        self.blink_cycle = (self.blink_cycle + dt * blink_rate) % 1.0

        blendshapes = solve_face_from_audio(
            pcm_frame,
            emotion=emotion,
            gaze_yaw=gaze_yaw,
            gaze_pitch=gaze_pitch,
            blink_phase=self.blink_cycle,
        )

        # --- 3. Secondary Motion ---
        # Breathing: subtle vertical oscillation on chest/spine
        breath_offset = math.sin(self.elapsed_time * 2.0 * math.pi * self.config.breathing_frequency)
        breath_delta = self.config.breathing_amplitude * breath_offset

        # Apply breathing to spine if present
        if "spine_head" in joint_positions:
            spine = joint_positions["spine_head"]
            if len(spine) >= 3:
                # Offset chest position slightly
                chest = spine[2]
                joint_positions["spine_head"] = [
                    spine[0],
                    spine[1],
                    (chest[0], chest[1] + breath_delta, chest[2]),
                    spine[3] if len(spine) > 3 else chest,
                ]

        # Hair spring follows head
        head_pos = (0.0, 0.75, 0.0)
        if "spine_head" in joint_positions and len(joint_positions["spine_head"]) >= 4:
            head_pos = joint_positions["spine_head"][3]

        hair_impulse = contact_impulses.get("hair", (0.0, 0.0, 0.0)) if contact_impulses else (0.0, 0.0, 0.0)
        self.hair_spring.step(head_pos, dt, hair_impulse)

        # Cloth spring follows hips/chest
        cloth_pos = (0.0, 0.30, 0.0)
        if "spine_head" in joint_positions and len(joint_positions["spine_head"]) >= 2:
            chest = joint_positions["spine_head"][2]
            cloth_pos = (chest[0], chest[1] - 0.15, chest[2])

        cloth_impulse = contact_impulses.get("cloth", (0.0, 0.0, 0.0)) if contact_impulses else (0.0, 0.0, 0.0)
        self.cloth_spring.step(cloth_pos, dt, cloth_impulse)

        secondary_positions = {
            "hair": [head_pos, self.hair_spring.pos],
            "cloth": [cloth_pos, self.cloth_spring.pos],
        }

        # Apply contact impulses to chains
        if contact_impulses:
            for chain_name, impulse in contact_impulses.items():
                if chain_name in joint_positions:
                    # Apply impulse as displacement to end effector
                    positions = joint_positions[chain_name]
                    if positions:
                        last = positions[-1]
                        # Scale impulse by dt for force integration
                        impulse_offset = v3_scale(impulse, dt * 0.01)
                        joint_positions[chain_name] = positions[:-1] + [v3_add(last, impulse_offset)]

        # --- 4. Store current positions ---
        self.current_positions = joint_positions

        # --- 5. Compute FPS ---
        fps = 1.0 / dt if dt > 0 else 0.0

        return FrameOutput(
            joint_positions=joint_positions,
            blendshapes=blendshapes,
            secondary_positions=secondary_positions,
            frame_time=self.elapsed_time,
            fps=fps,
        )

    def export_usd_transforms(self, output: FrameOutput) -> Dict[str, List[List[float]]]:
        """Export joint transforms in USD-friendly format.

        Returns dictionary of joint_name -> [tx, ty, tz, rx, ry, rz, sx, sy, sz]
        (translation, rotation quaternion placeholder, scale).
        """
        transforms = {}
        for chain_name, positions in output.joint_positions.items():
            chain = self.chains[chain_name]
            for i, (joint_name, pos) in enumerate(zip(chain.joint_names, positions)):
                # Simple transform: position as translation, identity rotation/scale
                transforms[f"{chain_name}/{joint_name}"] = [
                    pos[0], pos[1], pos[2],  # translation
                    0.0, 0.0, 0.0, 1.0,  # rotation (w=1 identity placeholder)
                    1.0, 1.0, 1.0,  # scale
                ]
        return transforms


# ---------------------------------------------------------------------------
# 9. SELF-TEST SUITE
# ---------------------------------------------------------------------------


class TestSafety(unittest.TestCase):
    """Test safety invariants."""

    def test_forbidden_gpu_paths(self):
        with self.assertRaises(SafetyError):
            assert_safe_path("/tmp/cuda:1/model")
        with self.assertRaises(SafetyError):
            assert_safe_path("/tmp/gpu1/output")
        with self.assertRaises(SafetyError):
            assert_safe_path("/tmp/cere-t4/results")

    def test_frozen_baselines(self):
        with self.assertRaises(SafetyError):
            assert_safe_path("trainbench_baseline.json")
        with self.assertRaises(SafetyError):
            assert_safe_path("/tmp/axon_tools_perf_baseline.json")

    def test_safe_paths_pass(self):
        assert_safe_path("/tmp/avatar_output.json")  # should not raise
        assert_safe_path("/var/lib/axon-forge/rig_data")  # should not raise


class TestVec3Math(unittest.TestCase):
    """Test Vec3 math helpers."""

    def test_add_sub(self):
        a = (1.0, 2.0, 3.0)
        b = (4.0, 5.0, 6.0)
        self.assertEqual(v3_add(a, b), (5.0, 7.0, 9.0))
        self.assertEqual(v3_sub(b, a), (3.0, 3.0, 3.0))

    def test_scale(self):
        v = (1.0, 2.0, 3.0)
        self.assertEqual(v3_scale(v, 2.0), (2.0, 4.0, 6.0))

    def test_dot_cross(self):
        a = (1.0, 0.0, 0.0)
        b = (0.0, 1.0, 0.0)
        self.assertEqual(v3_dot(a, b), 0.0)
        self.assertEqual(v3_dot(a, a), 1.0)
        c = v3_cross(a, b)
        self.assertEqual(c, (0.0, 0.0, 1.0))

    def test_norm_normalize(self):
        v = (3.0, 4.0, 0.0)
        self.assertAlmostEqual(v3_norm(v), 5.0)
        n = v3_normalize(v)
        self.assertAlmostEqual(v3_norm(n), 1.0, places=10)

    def test_lerp(self):
        a = (0.0, 0.0, 0.0)
        b = (1.0, 1.0, 1.0)
        self.assertEqual(v3_lerp(a, b, 0.5), (0.5, 0.5, 0.5))
        self.assertEqual(v3_lerp(a, b, 0.0), a)
        self.assertEqual(v3_lerp(a, b, 1.0), b)

    def test_clamp_length(self):
        v = (3.0, 4.0, 0.0)  # norm = 5
        clamped = v3_clamp_length(v, 2.0)
        self.assertAlmostEqual(v3_norm(clamped), 2.0, places=10)
        # Direction preserved
        self.assertAlmostEqual(clamped[0] / clamped[1], 3.0 / 4.0, places=10)


class TestFABRIK(unittest.TestCase):
    """Test FABRIK IK solver."""

    def test_reachable_target_bone_lengths(self):
        """Bone lengths must be preserved when target is reachable."""
        chain = create_humanoid_rig()["spine_head"]
        # Target within reach
        target = (0.1, 0.6, 0.05)
        result = solve_fabrik(chain, target)

        # Check bone length preservation
        self.assertLess(result.max_bone_length_error, 1e-6,
                        f"Bone length error {result.max_bone_length_error} >= 1e-6")

        # Check root invariance
        root = chain.positions[0]
        self.assertLess(v3_norm(v3_sub(result.positions[0], root)), 1e-10,
                        "Root position drifted")

    def test_unreachable_target_bone_lengths(self):
        """Bone lengths must be preserved even when target is unreachable."""
        chain = create_humanoid_rig()["spine_head"]
        # Target far beyond reach
        target = (10.0, 10.0, 10.0)
        result = solve_fabrik(chain, target)

        # Check bone length preservation
        self.assertLess(result.max_bone_length_error, 1e-6,
                        f"Bone length error {result.max_bone_length_error} >= 1e-6 (unreachable)")

        # Root must still be invariant
        root = chain.positions[0]
        self.assertLess(v3_norm(v3_sub(result.positions[0], root)), 1e-10,
                        "Root position drifted (unreachable)")

        # Should report unreachable
        self.assertFalse(result.reachable)

    def test_all_chains_bone_preservation(self):
        """All humanoid chains must preserve bone lengths."""
        rig = create_humanoid_rig()
        for chain_name, chain in rig.items():
            # Test with reachable target
            target = (0.0, 0.5, 0.0)
            result = solve_fabrik(chain, target)
            self.assertLess(result.max_bone_length_error, 1e-6,
                            f"Chain {chain_name}: bone error {result.max_bone_length_error}")

    def test_root_invariance(self):
        """Root position must never change regardless of target."""
        chain = create_humanoid_rig()["arm_L"]
        root = chain.positions[0]

        targets = [
            (0.5, 0.5, 0.0),   # within reach
            (5.0, 5.0, 5.0),   # far away
            (0.0, 0.0, 0.0),   # at root
            (-10.0, 0.0, 0.0), # opposite direction
        ]

        for target in targets:
            result = solve_fabrik(chain, target)
            self.assertLess(v3_norm(v3_sub(result.positions[0], root)), 1e-10,
                            f"Root drifted for target {target}")


class TestRigFactories(unittest.TestCase):
    """Test rig creation factories."""

    def test_humanoid_rig_structure(self):
        """Humanoid rig must have 5 chains with correct structure."""
        rig = create_humanoid_rig()
        self.assertEqual(len(rig), 5)
        expected_chains = ["spine_head", "arm_L", "arm_R", "leg_L", "leg_R"]
        for name in expected_chains:
            self.assertIn(name, rig)
            chain = rig[name]
            self.assertEqual(len(chain.joint_names), 4)
            self.assertEqual(len(chain.positions), 4)
            self.assertEqual(len(chain.bone_lengths), 3)
            self.assertGreater(chain.max_reach, 0.0)

    def test_quadruped_rig_structure(self):
        """Quadruped rig must have 6 chains."""
        rig = create_quadruped_rig()
        self.assertEqual(len(rig), 6)
        expected_chains = ["spine_head", "leg_FL", "leg_FR", "leg_RL", "leg_RR", "tail"]
        for name in expected_chains:
            self.assertIn(name, rig)
            chain = rig[name]
            self.assertEqual(len(chain.joint_names), 4)

    def test_rig_solve_all_chains(self):
        """All chains in both rigs must solve without error."""
        for rig_factory in [create_humanoid_rig, create_quadruped_rig]:
            rig = rig_factory()
            for chain_name, chain in rig.items():
                # Solve to a nearby target
                target = v3_add(chain.positions[0], (0.1, 0.1, 0.1))
                result = solve_fabrik(chain, target)
                self.assertLess(result.max_bone_length_error, 1e-6)

    def test_solve_fabrik_batch_metal_and_fallback(self):
        """Batch FABRIK matches scalar solve_fabrik on bone & reach invariants."""
        rig = create_humanoid_rig()
        chains = list(rig.values())
        targets = [v3_add(c.positions[0], (0.12, 0.15, 0.08)) for c in chains]
        res_metal, backend_m = solve_fabrik_batch(chains, targets, tolerance=1e-4, max_iters=32, use_metal=True)
        res_py, backend_p = solve_fabrik_batch(chains, targets, tolerance=1e-4, max_iters=32, use_metal=False)
        self.assertEqual(backend_p, "python_fallback")
        self.assertIn(backend_m, ("axon_metal_avx512", "python_fallback"))
        self.assertEqual(len(res_metal), len(chains))
        self.assertEqual(len(res_py), len(chains))
        for rm, rp in zip(res_metal, res_py):
            self.assertLess(rm.max_bone_length_error, 1e-3)
            self.assertLess(rm.target_error, 5e-3)
            self.assertLess(rp.max_bone_length_error, 1e-6)


class TestARKit52(unittest.TestCase):
    """Test ARKit 52 blendshape system."""

    def test_exact_52_names(self):
        """Must have exactly 52 unique names."""
        self.assertEqual(len(ARKIT_52_NAMES), 52)
        self.assertEqual(len(set(ARKIT_52_NAMES)), 52)

    def test_all_names_in_output(self):
        """All 52 names must be present in solver output."""
        # Silent audio
        pcm = [0.0] * 160
        result = solve_face_from_audio(pcm)
        for name in ARKIT_52_NAMES:
            self.assertIn(name, result)

    def test_all_values_in_range(self):
        """All blendshape values must be in [0.0, 1.0]."""
        # Test with various inputs
        test_cases = [
            ([0.0] * 160, "neutral"),
            ([0.5] * 160, "happy"),
            ([math.sin(i * 0.1) for i in range(160)], "sad"),
            ([0.9] * 160, "angry"),
        ]

        for pcm, emotion in test_cases:
            result = solve_face_from_audio(pcm, emotion=emotion)
            for name in ARKIT_52_NAMES:
                self.assertGreaterEqual(result[name], 0.0,
                                       f"{name} < 0 for {emotion}")
                self.assertLessEqual(result[name], 1.0,
                                    f"{name} > 1 for {emotion}")

    def test_speech_opens_jaw(self):
        """Speech audio must open jawOpen more than silence."""
        silence = [0.0] * 160
        # Generate speech-like audio (amplitude modulated)
        speech = [0.5 * math.sin(i * 0.3) for i in range(160)]

        silence_result = solve_face_from_audio(silence)
        speech_result = solve_face_from_audio(speech)

        self.assertGreater(speech_result["jawOpen"], silence_result["jawOpen"],
                          "Speech should open jaw more than silence")

    def test_emotion_modifiers(self):
        """Different emotions should produce different blendshape patterns."""
        pcm = [0.3] * 160
        neutral = solve_face_from_audio(pcm, emotion="neutral")
        happy = solve_face_from_audio(pcm, emotion="happy")
        angry = solve_face_from_audio(pcm, emotion="angry")

        # Happy should have more smile
        self.assertGreater(happy["mouthSmileLeft"], neutral["mouthSmileLeft"])

        # Angry should have brow down
        self.assertGreater(angry["browDownLeft"], neutral["browDownLeft"])

    def test_gaze_controls(self):
        """Gaze parameters should control eye look directions."""
        pcm = [0.0] * 160

        # Look right
        result_right = solve_face_from_audio(pcm, gaze_yaw=0.5)
        self.assertGreater(result_right["eyeLookOutLeft"], 0.0)

        # Look up
        result_up = solve_face_from_audio(pcm, gaze_pitch=0.5)
        self.assertGreater(result_up["eyeLookUpLeft"], 0.0)


class TestSpringDamper(unittest.TestCase):
    """Test spring-damper system."""

    def test_convergence(self):
        """Spring should converge to target."""
        spring = SpringDamper3D(
            pos=(0.0, 0.0, 0.0),
            stiffness=100.0,
        )
        target = (1.0, 1.0, 1.0)

        # Run for 2 seconds at 60 Hz
        dt = 1.0 / 60.0
        for _ in range(120):
            spring.step(target, dt)

        # Should be close to target
        error = v3_norm(v3_sub(spring.pos, target))
        self.assertLess(error, 0.01, f"Spring did not converge: error={error}")

    def test_no_overshoot_critical_damping(self):
        """Critically damped spring should not overshoot."""
        spring = SpringDamper3D(
            pos=(0.0, 0.0, 0.0),
            stiffness=100.0,
            damping_ratio=1.0,
        )
        target = (1.0, 0.0, 0.0)

        max_pos = 0.0
        dt = 1.0 / 60.0
        for _ in range(120):
            spring.step(target, dt)
            max_pos = max(max_pos, spring.pos[0])

        # Critically damped should not exceed target significantly
        self.assertLessEqual(max_pos, 1.05, f"Overshoot detected: max={max_pos}")

    def test_recoil_impulse_decay(self):
        """External impulse should decay without NaN."""
        spring = SpringDamper3D(
            pos=(0.0, 0.0, 0.0),
            stiffness=100.0,
        )
        target = (0.0, 0.0, 0.0)

        # Apply impulse
        impulse = (10.0, 5.0, 0.0)
        spring.step(target, 1.0 / 60.0, impulse)

        # Let it settle
        dt = 1.0 / 60.0
        for _ in range(120):
            spring.step(target, dt)

        # Should converge back to target
        error = v3_norm(v3_sub(spring.pos, target))
        self.assertLess(error, 0.01, f"Impulse did not decay: error={error}")

        # No NaN
        self.assertFalse(any(math.isnan(c) for c in spring.pos))
        self.assertFalse(any(math.isnan(c) for c in spring.vel))

    def test_stability_high_freq(self):
        """Spring should be stable at 240 Hz."""
        spring = SpringDamper3D(
            pos=(0.0, 0.0, 0.0),
            stiffness=500.0,  # high stiffness
        )
        target = (1.0, 0.0, 0.0)

        dt = 1.0 / 240.0
        for _ in range(480):  # 2 seconds
            spring.step(target, dt)

        # Should converge without NaN
        self.assertFalse(any(math.isnan(c) for c in spring.pos))
        error = v3_norm(v3_sub(spring.pos, target))
        self.assertLess(error, 0.1, f"High-freq instability: error={error}")


class TestAvatarSolver(unittest.TestCase):
    """Test the main AvatarSolver orchestrator."""

    def test_humanoid_solver_basic(self):
        """Humanoid solver should run without error."""
        solver = AvatarSolver(rig_type="humanoid")
        output = solver.step(1.0 / 60.0)

        # Should have all chain positions
        self.assertEqual(len(output.joint_positions), 5)

        # Should have all blendshapes
        for name in ARKIT_52_NAMES:
            self.assertIn(name, output.blendshapes)

    def test_quadruped_solver_basic(self):
        """Quadruped solver should run without error."""
        solver = AvatarSolver(rig_type="quadruped")
        output = solver.step(1.0 / 60.0)

        self.assertEqual(len(output.joint_positions), 6)

    def test_solver_with_ik_targets(self):
        """Solver should respect IK targets."""
        solver = AvatarSolver(rig_type="humanoid")
        target = (0.5, 0.8, 0.0)
        ik_targets = {"spine_head": target}

        output = solver.step(1.0 / 60.0, ik_targets=ik_targets)

        # Spine head should be moved toward target
        spine_positions = output.joint_positions["spine_head"]
        # End effector should be closer to target
        final_pos = spine_positions[-1]
        self.assertLess(v3_norm(v3_sub(final_pos, target)), 0.5)

    def test_solver_determinism(self):
        """Identical runs must produce identical results."""
        def run_solver():
            solver = AvatarSolver(rig_type="humanoid")
            outputs = []
            for i in range(10):
                output = solver.step(1.0 / 60.0)
                outputs.append(output.blendshapes["jawOpen"])
            return outputs

        run1 = run_solver()
        run2 = run_solver()

        self.assertEqual(run1, run2, "Solver is not deterministic")

    def test_solver_with_audio(self):
        """Solver should produce different results with audio vs silence."""
        solver = AvatarSolver(rig_type="humanoid")

        # Silent frame
        silence_output = solver.step(1.0 / 60.0, pcm_frame=[0.0] * 160)

        # Reset solver
        solver = AvatarSolver(rig_type="humanoid")

        # Speech frame
        speech = [0.5 * math.sin(i * 0.3) for i in range(160)]
        speech_output = solver.step(1.0 / 60.0, pcm_frame=speech)

        # Jaw should open more with speech
        self.assertGreater(
            speech_output.blendshapes["jawOpen"],
            silence_output.blendshapes["jawOpen"]
        )

    def test_usd_export(self):
        """USD transform export should produce valid structure."""
        solver = AvatarSolver(rig_type="humanoid")
        output = solver.step(1.0 / 60.0)
        transforms = solver.export_usd_transforms(output)

        # Should have transforms for all joints
        self.assertGreater(len(transforms), 0)

        # Each transform should have 10 values
        for joint_name, transform in transforms.items():
            self.assertEqual(len(transform), 10)
            # No NaN values
            for val in transform:
                self.assertFalse(math.isnan(val))


class TestDeterminism(unittest.TestCase):
    """Test overall determinism across runs."""

    def test_full_run_determinism(self):
        """Full 120-frame run must be deterministic."""
        def run_full():
            solver = AvatarSolver(rig_type="humanoid")
            results = []
            for i in range(120):
                output = solver.step(
                    1.0 / 60.0,
                    pcm_frame=[0.3 * math.sin(i * 0.1) for _ in range(160)],
                    emotion="neutral",
                    gaze=(0.1, 0.05),
                )
                # Capture a sample of values
                results.append(output.blendshapes["jawOpen"])
                results.append(output.blendshapes["mouthSmileLeft"])
                if "spine_head" in output.joint_positions:
                    results.append(output.joint_positions["spine_head"][-1][1])
            return results

        run1 = run_full()
        run2 = run_full()

        self.assertEqual(len(run1), len(run2))
        for i, (v1, v2) in enumerate(zip(run1, run2)):
            self.assertEqual(v1, v2, f"Mismatch at index {i}: {v1} != {v2}")


# ---------------------------------------------------------------------------
# 10. DEMO MODE
# ---------------------------------------------------------------------------


def run_demo() -> None:
    """Run 120-frame demo and print JSON metrics."""
    solver = AvatarSolver(rig_type="humanoid")

    frame_times = []
    bone_errors = []
    active_blendshape_counts = []

    # Generate demo audio (speech-like)
    demo_audio_base = [0.4 * math.sin(i * 0.2) for i in range(160)]

    start_time = time.perf_counter()

    for frame_idx in range(120):
        frame_start = time.perf_counter()

        # Vary audio slightly per frame
        audio_offset = frame_idx * 0.01
        pcm_frame = [
            0.4 * math.sin((i + audio_offset) * 0.2)
            for i in range(160)
        ]

        # Simple IK targets that move over time
        t = frame_idx / 60.0
        ik_targets = {
            "arm_L": (0.5 + 0.1 * math.sin(t * 2), 0.5, 0.0),
            "arm_R": (-0.5 - 0.1 * math.sin(t * 2), 0.5, 0.0),
        }

        # Emotion cycles
        emotions = ["neutral", "happy", "surprised"]
        emotion = emotions[frame_idx // 40]

        output = solver.step(
            1.0 / 60.0,
            ik_targets=ik_targets,
            pcm_frame=pcm_frame,
            emotion=emotion,
            gaze=(0.1 * math.sin(t), 0.05 * math.cos(t * 1.5)),
        )

        frame_end = time.perf_counter()
        frame_times.append((frame_end - frame_start) * 1000.0)  # ms

        # Count active blendshapes (> 0.01)
        active_count = sum(1 for v in output.blendshapes.values() if v > 0.01)
        active_blendshape_counts.append(active_count)

        # Track bone errors (would need to re-solve to check)
        # For demo, we trust the solver

    end_time = time.perf_counter()
    total_time = end_time - start_time

    # Compute metrics
    fps = 120.0 / total_time if total_time > 0 else 0.0
    mean_frame_ms = sum(frame_times) / len(frame_times) if frame_times else 0.0
    mean_active_blendshapes = sum(active_blendshape_counts) / len(active_blendshape_counts)

    metrics = {
        "schema": "axon.omniworld.avatar_rig_demo/1",
        "frames": 120,
        "duration_s": total_time,
        "fps": fps,
        "mean_frame_ms": mean_frame_ms,
        "active_blendshape_count_mean": mean_active_blendshapes,
        "rig_type": "humanoid",
        "safety": "gpu0_only",
    }

    print(json.dumps(metrics, indent=2))


# ---------------------------------------------------------------------------
# 11. CLI ENTRY POINT
# ---------------------------------------------------------------------------


def cli_main():
    ap = argparse.ArgumentParser(
        description="Deterministic Avatar Rigging & Animation Solver for OmniWorld"
    )
    ap.add_argument("--self-test", action="store_true", help="Run hermetic test suite")
    ap.add_argument("--demo", action="store_true", help="Run 120-frame demo and print metrics")
    args = ap.parse_args()

    if args.self_test:
        loader = unittest.TestLoader()
        suite = loader.loadTestsFromModule(sys.modules[__name__])
        runner = unittest.TextTestRunner(verbosity=2)
        result = runner.run(suite)
        sys.exit(0 if result.wasSuccessful() else 1)

    if args.demo:
        run_demo()
        return

    ap.print_help()


if __name__ == "__main__":
    cli_main()
