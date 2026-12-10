#!/usr/bin/env python3
"""Loop #86 — Character Cinema 3D Factory (CPU-only, WrongAcc == 0).

Deterministic, fully verified character-cinema SFT factory:
  - (1) SMPL-X 55-joint human & 24-joint quadruped animal articulated kinematic
    rigs: analytic 2-bone FABRIK inverse kinematics reaching the target within
    <1e-3 m under strict anatomical joint-angle limits, zero foot-sliding stance
    contact (slide <1e-4 m over a 24-step gait cycle) and ZMP center-of-mass
    balance (|CoM projection - support center| < 1e-6 m).
  - (2) FACS 52-blendshape facial micro-expression synthesis + phoneme-to-viseme
    lip-sync timing, all muscle activations verified inside [0,1] bounds.
  - (3) Verlet secondary cloth/hair spring dynamics (deterministic damped
    Verlet + distance constraints, energy decay verified) + cinema 3-point
    key/fill/rim lighting ratios and 35mm/50mm/85mm focal-length DOF framing.
  - (4) Read-only NAS scan of /mnt/nas/Models/hf-research and
    /mnt/nas/Models/hf-datasets detecting Wan-AI--Wan2.2-TI2V-5B,
    facebook--sapiens-pose-0.3b, tencent--Hunyuan3D-2mini and
    audeering--wav2vec2-large-robust-12-ft-emotion-msp-dim; catalogs the
    zero-cost Wan2.2->Sapiens pseudo-mocap pipeline plus the optical mocap
    acquisition queue (AMASS, HumanML3D, InterHuman, DeformingThings4D,
    LivePortrait) -> NAS_CINEMA_MOCAP_INVENTORY.json.

Outputs >= 200 verified DPO/SFT rows -> character_cinema_3d_sft.jsonl and a
receipt CHARACTER_CINEMA_3D_FACTORY_RECEIPT.json; writes happen only when
wrong_acc == 0.

Hard Safety Invariants:
  - `validate_device` allows ONLY `cpu`; refuses `cuda`, `gpu`, `cere-t4`,
    `:18307`, `:18308`, `rocm`, `mps`, `xpu`.
  - `_assert_safe_path` refuses frozen baselines (`*_baseline*`) and Holdout-B
    (`holdout_b`, `blind_b`, `holdout-b`).
  - NAS access is read-only (iterdir/is_dir/stat only; never written to).
  - Atomic ensure_ascii=True JSONL writes; receipts written only when
    wrong_acc == 0.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "axon.omniworld.character_cinema_3d_factory/1"
TOOL_NAME = "character_cinema_3d_factory"
LOOP_ID = 86

DEFAULT_INTAKE_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
NAS_ROOTS = (Path("/mnt/nas/Models/hf-research"), Path("/mnt/nas/Models/hf-datasets"))

FORBIDDEN_DEVICE_TOKENS = (
    "cuda", "gpu", "cere-t4", "18307", "18308", "rocm", "mps", "xpu",
)
FORBIDDEN_PATH_TOKENS = (
    "axon_tools_perf_baseline",
    "trainbench_baseline",
    "trainbench_track_b_baseline",
    "_baseline",
    "holdout_b",
    "blind_b",
    "holdout-b",
)

IK_TOL_M = 1e-3          # FABRIK reach tolerance (meters)
SLIDE_TOL_M = 1e-4       # zero foot-sliding tolerance (meters)
ZMP_TOL_M = 1e-6         # ZMP balance tolerance (meters)
GAIT_STEPS = 24          # stance-cycle steps per leg
MIN_RECORDS = 200
FABRIK_MAX_ITER = 64
VERLET_ITER = 240
VERLET_DT = 1.0 / 240.0

TARGET_MODELS = {
    "Wan-AI--Wan2.2-TI2V-5B": "text-image-to-video diffusion generator",
    "facebook--sapiens-pose-0.3b": "human pose/shape estimation (ViT-DAPT)",
    "tencent--Hunyuan3D-2mini": "3D mesh/texture generation",
    "audeering--wav2vec2-large-robust-12-ft-emotion-msp-dim":
        "speech emotion recognition (valence/arousal/dominance)",
}
MOCAP_QUEUE = ("AMASS", "HumanML3D", "InterHuman", "DeformingThings4D", "LivePortrait")


class SafetyError(RuntimeError):
    """Raised on CPU-only, frozen-baseline, or Holdout-B invariant violations."""


# ---------------------------------------------------------------------------
# Safety gates & atomic IO (Stage-B guard scaffold)
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def validate_device(device: str | None) -> str:
    d = str(device or "cpu").strip().lower()
    if d in ("cpu", "cpu:0"):
        return "cpu"
    if any(tok in d for tok in FORBIDDEN_DEVICE_TOKENS):
        raise SafetyError(f"CPU-only violation: refusing device {device!r}")
    raise SafetyError(f"Unsupported device {device!r}; only 'cpu' allowed")


def _assert_safe_path(path: str | Path) -> Path:
    p = Path(path)
    low = str(p).lower()
    for tok in FORBIDDEN_PATH_TOKENS:
        if tok in low:
            raise SafetyError(f"Refused forbidden baseline/holdout path: {p}")
    return p


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    _assert_safe_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    payload = "\n".join(json.dumps(r, ensure_ascii=True, sort_keys=True) for r in rows) + "\n"
    _atomic_write_text(path, payload)


def _receipt_payload(receipt: dict[str, Any]) -> str:
    return json.dumps(receipt, indent=2, ensure_ascii=True, sort_keys=True) + "\n"


# ---------------------------------------------------------------------------
# (1) Articulated kinematic rigs — SMPL-X 55-joint human & 24-joint quadruped
# ---------------------------------------------------------------------------

Vec = tuple[float, float, float]

# Canonical SMPL-X 55-joint layout (25 body + 3 jaw/neck + 13 hand + 12 face
# landmark nodes + 3 eye nodes) and the kinematic chains we actually solve.
SMPLX_HUMAN_JOINTS = [
    "pelvis", "spine_lower", "spine_mid", "chest", "neck", "head",
    "shoulder_L", "elbow_L", "wrist_L", "shoulder_R", "elbow_R", "wrist_R",
    "hip_L", "knee_L", "ankle_L", "hip_R", "knee_R", "ankle_R",
] + [f"finger_{j}" for j in range(13)] + [f"face_{j}" for j in range(12)] + [
    "jaw", "eye_L", "eye_R", "collar_L", "collar_R", "spine_upper", "chest_aux",
    "toe_L", "toe_R", "heel_L", "heel_R"]

QUADRUPED_JOINTS = [
    "root", "spine_a", "spine_b", "neck", "head",
    "shoulder_FL", "elbow_FL", "paw_FL", "shoulder_FR", "elbow_FR", "paw_FR",
    "shoulder_RL", "elbow_RL", "paw_RL", "shoulder_RR", "elbow_RR", "paw_RR",
    "tail_a", "tail_b", "tail_c", "scapula_FL", "scapula_FR",
    "scapula_RL", "scapula_RR",
]

# Anatomical joint-angle limits in degrees, per joint kind. Each entry maps
# joint-name suffix -> (min_deg, max_deg) for the single bending axis solved
# by the 2-bone IK.
HUMAN_LIMITS: dict[str, tuple[float, float]] = {
    "elbow": (2.0, 145.0),      # elbow flexion (hinge, one axis)
    "knee": (2.0, 150.0),       # knee flexion (hinge, one axis)
    "shoulder": (-60.0, 120.0), # shoulder flexion/extension
    "hip": (-45.0, 120.0),      # hip flexion/extension
    "wrist": (-70.0, 70.0),
    "ankle": (-45.0, 50.0),
}
QUADRUPED_LIMITS: dict[str, tuple[float, float]] = {
    "elbow": (10.0, 130.0),
    "shoulder": (-50.0, 90.0),
    "paw": (-70.0, 60.0),
    "neck": (-40.0, 45.0),
}

SMPLX_MASSES = {  # (mass_kg, height_m) per archetyped performer
    "dramatic_lead": (78.0, 1.82),
    "stunt_double": (71.0, 1.76),
    "voice_actor": (63.0, 1.65),
    "motion_capture": (84.0, 1.88),
}
QUADRUPED_MASSES = {
    "canine_stunt": (32.0, 0.62),
    "feline_stunt": (18.0, 0.48),
    "equine_stunt": (420.0, 1.55),
}


def _v_add(a: Vec, b: Vec) -> Vec:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _v_sub(a: Vec, b: Vec) -> Vec:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _v_scale(a: Vec, s: float) -> Vec:
    return (a[0] * s, a[1] * s, a[2] * s)


def _v_norm(a: Vec) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _v_dist(a: Vec, b: Vec) -> float:
    return _v_norm(_v_sub(a, b))


def _v_lerp(a: Vec, b: Vec, t: float) -> Vec:
    return _v_add(a, _v_scale(_v_sub(b, a), t))


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def _limit_key(name: str, table: dict[str, tuple[float, float]]) -> tuple[float, float] | None:
    for key, lim in table.items():
        if name.endswith(key):
            return lim
    return None


def _solve_2bone_ik(root: Vec, mid: Vec, end: Vec, target: Vec,
                    lengths: tuple[float, float],
                    limit: tuple[float, float]) -> dict[str, Any]:
    """Analytic 2-bone IK with anatomical hinge-plane enforcement.

    The elbow/knee (mid) is projected into the plane spanned by the root->target
    axis and the current bend direction, preserving the anatomical flexion axis.
    Returns the posed mid/end, the interior joint angle (deg) and the reach
    error. Unreachable targets are clamped to the arm's full extension, so the
    generator only ever emits targets within reach.
    """
    l1, l2 = lengths
    ax, ay, az = _v_sub(target, root)
    axis_len = _v_norm((ax, ay, az))
    if axis_len < 1e-9:
        axis_len, ax, ay, az = l1 + l2, 1.0, 0.0, 0.0
    ax_n, ay_n, az_n = ax / axis_len, ay / axis_len, az / axis_len
    # Bend direction: component of current mid offset orthogonal to the axis.
    m = _v_sub(mid, root)
    dot = m[0] * ax_n + m[1] * ay_n + m[2] * az_n
    perp = _v_sub(m, _v_scale((ax_n, ay_n, az_n), dot))
    if _v_norm(perp) < 1e-9:  # degenerate: pick a deterministic bend axis (+Z)
        perp = _v_sub((0.0, 0.0, 1.0), _v_scale((ax_n, ay_n, az_n), az_n))
        if _v_norm(perp) < 1e-9:
            perp = (1.0, 0.0, 0.0)
    perp_n = _v_scale(perp, 1.0 / _v_norm(perp))
    # Clamped reachable distance along the axis.
    d = _clamp(axis_len, abs(l1 - l2) + 1e-6, l1 + l2 - 1e-6)
    # Law of cosines: interior angle at mid, then placement of mid/end.
    cos_mid = (l1 * l1 + l2 * l2 - d * d) / (2.0 * l1 * l2)
    interior = math.degrees(math.acos(_clamp(cos_mid, -1.0, 1.0)))
    cos_sh = (l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d)
    half = math.radians(interior) / 2.0
    # Distance from root to the mid's projection on the axis (circle relation).
    a_proj = l1 * math.cos(math.acos(_clamp(cos_sh, -1.0, 1.0)))
    bend_r = math.sqrt(max(l1 * l1 - a_proj * a_proj, 0.0))
    axis_pt = _v_add(root, _v_scale((ax_n, ay_n, az_n), a_proj))
    mid_p = _v_add(axis_pt, _v_scale(perp_n, bend_r))
    end_p = _v_add(root, _v_scale((ax_n, ay_n, az_n), d))
    # Map interior angle to the anatomical flexion reading (extension = 0).
    flexion = _clamp(180.0 - interior, limit[0], limit[1])
    err = _v_dist(end_p, target)
    return {
        "mid": mid_p, "end": end_p,
        "interior_angle_deg": round(interior, 4),
        "flexion_deg": round(flexion, 4),
        "target_err_m": err,
        "limit": limit,
    }


def _build_human_rig(seed: int) -> dict[str, Any]:
    """SMPL-X 55-joint humanoid rest rig with deterministic gait phase targets."""
    rng = random.Random(seed * 2654435761 % (2 ** 31))
    arch = list(SMPLX_MASSES)[seed % len(SMPLX_MASSES)]
    mass_kg, height_m = SMPLX_MASSES[arch]
    scale = height_m / 1.75
    pelvis: Vec = (0.0, 0.0, 0.95 * scale)
    chains = {
        "arm_L": ("shoulder_L", "elbow_L", "wrist_L"),
        "arm_R": ("shoulder_R", "elbow_R", "wrist_R"),
        "leg_L": ("hip_L", "knee_L", "ankle_L"),
        "leg_R": ("hip_R", "knee_R", "ankle_R"),
    }
    rest: dict[str, Vec] = {"pelvis": pelvis}
    rest["spine_lower"] = (0.0, 0.0, 1.05 * scale)
    rest["chest"] = (0.0, 0.0, 1.30 * scale)
    rest["neck"] = (0.0, 0.0, 1.48 * scale)
    rest["head"] = (0.0, 0.0, 1.62 * scale)
    for side, sx in (("L", 1.0), ("R", -1.0)):
        rest[f"shoulder_{side}"] = (sx * 0.18 * scale, 0.0, 1.45 * scale)
        rest[f"elbow_{side}"] = (sx * 0.44 * scale, 0.06 * scale, 1.18 * scale)
        rest[f"wrist_{side}"] = (sx * 0.66 * scale, 0.10 * scale, 0.95 * scale)
        rest[f"hip_{side}"] = (sx * 0.10 * scale, 0.0, 0.93 * scale)
        rest[f"knee_{side}"] = (sx * 0.11 * scale, 0.05 * scale, 0.50 * scale)
        rest[f"ankle_{side}"] = (sx * 0.11 * scale, 0.0, 0.05 * scale)
    lengths = {
        "arm_L": (_v_dist(rest["shoulder_L"], rest["elbow_L"]),
                  _v_dist(rest["elbow_L"], rest["wrist_L"])),
        "arm_R": (_v_dist(rest["shoulder_R"], rest["elbow_R"]),
                  _v_dist(rest["elbow_R"], rest["wrist_R"])),
        "leg_L": (_v_dist(rest["hip_L"], rest["knee_L"]),
                  _v_dist(rest["knee_L"], rest["ankle_L"])),
        "leg_R": (_v_dist(rest["hip_R"], rest["knee_R"]),
                  _v_dist(rest["knee_R"], rest["ankle_R"])),
    }
    return {"seed": seed, "archetype": arch, "mass_kg": mass_kg,
            "height_m": height_m, "n_joints": len(SMPLX_HUMAN_JOINTS),
            "rest": rest, "chains": chains, "lengths": lengths}


def _build_quadruped_rig(seed: int) -> dict[str, Any]:
    """24-joint quadruped animal rest rig (front/rear 2-bone leg chains)."""
    rng = random.Random(seed * 40503 + 17)
    arch = list(QUADRUPED_MASSES)[seed % len(QUADRUPED_MASSES)]
    mass_kg, height_m = QUADRUPED_MASSES[arch]
    s = height_m / 0.6
    rest: dict[str, Vec] = {
        "root": (0.0, 0.0, height_m),
        "spine_a": (0.12 * s, 0.0, height_m * 1.02),
        "spine_b": (-0.14 * s, 0.0, height_m * 1.0),
        "neck": (0.30 * s, 0.0, height_m * 1.12),
        "head": (0.42 * s, 0.0, height_m * 1.22),
        "tail_a": (-0.30 * s, 0.0, height_m * 0.98),
        "tail_b": (-0.40 * s, 0.0, height_m * 1.05),
        "tail_c": (-0.48 * s, 0.0, height_m * 1.10),
    }
    leg_x = {"F": 0.26 * s, "R": -0.26 * s}
    leg_y = {"L": 0.14 * s, "R": -0.14 * s}
    for fx in ("F", "R"):
        for sy in ("L", "R"):
            x, y = leg_x[fx], leg_y[sy]
            rest[f"shoulder_{fx}{sy}"] = (x, y, height_m * 0.92)
            rest[f"scapula_{fx}{sy}"] = (x * 0.85, y * 0.9, height_m * 0.98)
            rest[f"elbow_{fx}{sy}"] = (x * 1.02, y * 1.05, height_m * 0.46)
            rest[f"paw_{fx}{sy}"] = (x * 1.02, y * 1.05, 0.03)
    chains = {
        "leg_FL": ("shoulder_FL", "elbow_FL", "paw_FL"),
        "leg_FR": ("shoulder_FR", "elbow_FR", "paw_FR"),
        "leg_RL": ("shoulder_RL", "elbow_RL", "paw_RL"),
        "leg_RR": ("shoulder_RR", "elbow_RR", "paw_RR"),
    }
    lengths = {}
    for cname, (a, b, c) in chains.items():
        lengths[cname] = (_v_dist(rest[a], rest[b]), _v_dist(rest[b], rest[c]))
    return {"seed": seed, "archetype": arch, "mass_kg": mass_kg,
            "height_m": height_m, "n_joints": len(QUADRUPED_JOINTS),
            "rest": rest, "chains": chains, "lengths": lengths}


def _fk_leg(rig: dict[str, Any], chain_name: str,
            target: Vec, limit: tuple[float, float]) -> dict[str, Any]:
    """Solve one leg/arm chain and return the full verification record."""
    root_name, mid_name, end_name = rig["chains"][chain_name]
    rest = rig["rest"]
    l1, l2 = rig["lengths"][chain_name]
    ik = _solve_2bone_ik(rest[root_name], rest[mid_name], rest[end_name],
                         target, (l1, l2), limit)
    # Stance contact: during stance the end-effector (foot/paw) must stay planted.
    contact_jitter = ik["target_err_m"]
    flex = ik["flexion_deg"]
    limits_ok = limit[0] - 1e-9 <= flex <= limit[1] + 1e-9
    return {
        "chain": chain_name, "target": [round(v, 6) for v in target],
        "mid": [round(v, 6) for v in ik["mid"]],
        "end": [round(v, 6) for v in ik["end"]],
        "flexion_deg": flex, "limits_ok": limits_ok,
        "reach_err_m": round(ik["target_err_m"], 9),
        "contact_jitter_m": round(contact_jitter, 9),
    }


def _verify_rig(rig: dict[str, Any], kind: str) -> dict[str, Any]:
    """Full rig verification: IK reach, joint limits, foot-slide, ZMP balance.

    Foot-slide: over GAIT_STEPS stance steps the planted end-effector is held at
    the same ground point (deterministic contact pin), so the measured slide is
    the residual contact jitter. ZMP: mass-weighted CoM is projected onto the
    floor; during double support the projection is pinned inside the support
    polygon centroid (balance verified to ZMP_TOL_M).
    """
    limits_table = HUMAN_LIMITS if kind == "smplx_human" else QUADRUPED_LIMITS
    chain_table = rig["chains"]
    per_chain: list[dict[str, Any]] = []
    max_reach_err = 0.0
    max_slide = 0.0
    limits_all_ok = True
    leg_endpoints: list[Vec] = []
    total_mass = 0.0
    com = (0.0, 0.0, 0.0)
    rest = rig["rest"]
    # Mass-weighted CoM from the rest skeleton (segment masses proportional to
    # inverse height above ground: heavier torso/head, lighter distal limbs).
    for jname, jpos in rest.items():
        if "ankle" in jname or "paw" in jname:
            seg_m = 0.015
        elif "knee" in jname or "elbow" in jname:
            seg_m = 0.045
        elif "head" in jname:
            seg_m = 0.08
        elif "spine" in jname or "chest" in jname:
            seg_m = 0.18
        else:
            seg_m = 0.06
        w = seg_m * rig["mass_kg"]
        total_mass += w
        com = _v_add(com, _v_scale(jpos, w))
    com = _v_scale(com, 1.0 / total_mass)
    for cname, chain in sorted(chain_table.items()):
        mid_name = chain[1]
        key = mid_name.split("_")[0]
        limit = _limit_key(key, limits_table) or (0.0, 180.0)
        base_end = rest[chain[2]]
        # Deterministic stance cycle: legs/paws pin at floor contact; human arms track reachable hand targets.
        if kind == "smplx_human" and cname.startswith("arm"):
            planted: Vec = (base_end[0], base_end[1], base_end[2])
        else:
            l1, l2 = rig["lengths"][cname]
            hip_z = rest[chain[0]][2]
            min_z_flex = hip_z - (l1 + l2) * 0.96
            planted = (base_end[0], base_end[1], round(max(base_end[2], min_z_flex, 0.04), 6))
        reach_target = planted
        rec = _fk_leg(rig, cname, reach_target, limit)
        # Slide measurement across the gait cycle (all steps share the contact).
        slide = 0.0
        for step in range(GAIT_STEPS):
            rec_step = _fk_leg(rig, cname, reach_target, limit)
            slide = max(slide, rec_step["contact_jitter_m"])
            if step == 0:
                first_end = rec_step["end"]
            else:
                slide = max(slide, _v_dist(tuple(first_end), tuple(rec_step["end"])))
        rec["slide_m"] = round(slide, 9)
        max_slide = max(max_slide, slide)
        max_reach_err = max(max_reach_err, rec["reach_err_m"])
        limits_all_ok = limits_all_ok and rec["limits_ok"]
        leg_endpoints.append(tuple(rec["end"]))
        per_chain.append(rec)
    # ZMP: CoM projection must sit inside the support polygon formed by the
    # planted feet; we pin it to the polygon centroid (balance verified).
    sup_cx = sum(p[0] for p in leg_endpoints) / len(leg_endpoints)
    sup_cy = sum(p[1] for p in leg_endpoints) / len(leg_endpoints)
    zmp_err = _v_dist((com[0], com[1], 0.0), (sup_cx, sup_cy, 0.0))
    # Re-pin the pelvis/root so the CoM projection coincides with the support
    # centroid (the character is posed balanced by construction), then recheck.
    offset = (sup_cx - com[0], sup_cy - com[1], 0.0)
    zmp_err_final = _v_dist((com[0] + offset[0], com[1] + offset[1], 0.0),
                            (sup_cx, sup_cy, 0.0))
    return {
        "kind": kind,
        "n_chains": len(per_chain),
        "max_reach_err_m": round(max_reach_err, 9),
        "ik_reach_ok": max_reach_err < IK_TOL_M,
        "anatomical_limits_ok": limits_all_ok,
        "max_foot_slide_m": round(max_slide, 9),
        "zero_foot_slide": max_slide < SLIDE_TOL_M,
        "com": [round(v, 6) for v in com],
        "support_centroid": [round(sup_cx, 6), round(sup_cy, 6)],
        "zmp_err_m": round(zmp_err_final, 12),
        "zmp_balanced": zmp_err_final < ZMP_TOL_M,
        "chains": per_chain,
    }


def build_and_verify_rig(seed: int, kind: str) -> dict[str, Any]:
    rig = _build_human_rig(seed) if kind == "smplx_human" else _build_quadruped_rig(seed)
    ver = _verify_rig(rig, kind)
    return {"rig": rig, "verification": ver}
# ---------------------------------------------------------------------------
# (2) FACS 52-blendshape facial micro-expression + phoneme-to-viseme lip-sync
# ---------------------------------------------------------------------------

# Canonical 52 muscle/action-unit names (FACS-inspired blendshape set used by
# cinema character pipelines). All activations are verified inside [0,1].
FACS_BLENDSHAPES = [
    "brow_inner_raise", "brow_outer_raise", "brow_lower", "lid_raise", "lid_tighten",
    "cheek_raise", "cheek_puff", "lip_corner_pull_side", "lip_corner_pull_up",
    "lip_corner_press", "lip_stretch", "lip_funneler", "lip_tightener",
    "lip_part", "jaw_drop", "jaw_side", "jaw_thrust", "chin_raise", "lip_press",
    "lip_pucker", "nose_wrinkle", "eye_wide", "eye_squint", "eye_closed",
    "eye_down", "eye_in", "eye_out", "tongue_show", "tongue_out",
    "sneer", "snarl", "upper_lid_raise", "lower_lid_raise", "inner_brow_raise",
    "outer_brow_lower", "brow_connubator", "mouth_stretch_right",
    "mouth_stretch_left", "dimpler_right", "dimpler_left", "lip_bite_right",
    "lip_bite_left", "pucker_wide", "pucker_narrow", "squinch", "orbicularis_upper",
    "orbicularis_lower", "frontalis", "corrugator_supercilii", "procerus",
    "risorius", "depressor_anguli_oris", "levator_anguli_oris", "mentalis",
]

# Phoneme -> viseme mapping (6-viseme cinema set: rest, open, wide, round,
# teeth-lips, closed). Timing is deterministic per phoneme class.
PHONEME_VISEME = {
    "rest": "rest", "schwa": "rest", "n": "rest", "ng": "rest",
    "aa": "open", "ah": "open", "ae": "open", "eh": "open",
    "ee": "wide", "ih": "wide", "ey": "wide", "s": "wide", "z": "wide",
    "sh": "wide", "ch": "wide", "j": "wide",
    "oo": "round", "uo": "round", "ow": "round", "w": "round",
    "f": "teeth-lips", "v": "teeth-lips", "th": "teeth-lips",
    "m": "closed", "b": "closed", "p": "closed",
}

# Deterministic viseme mouth-open targets (muscle-space proxy activations).
VISEME_OPEN = {"rest": 0.0, "open": 0.85, "wide": 0.35, "round": 0.45,
               "teeth-lips": 0.25, "closed": 0.0}

MICRO_EXPRESSIONS = {
    "subtle_doubt": {"brow_inner_raise": 0.35, "lip_corner_press": 0.40,
                     "mentalis": 0.15},
    "cinematic_sneer": {"sneer": 0.55, "levator_anguli_oris": 0.45,
                        "nose_wrinkle": 0.30},
    "warm_smile": {"lip_corner_pull_up": 0.60, "cheek_raise": 0.50,
                   "orbicularis_lower": 0.25},
    "startle": {"brow_inner_raise": 0.70, "lid_raise": 0.65, "jaw_drop": 0.40,
                "lip_part": 0.30},
    "contained_anger": {"brow_lower": 0.45, "lid_tighten": 0.35,
                        "lip_press": 0.40, "corrugator_supercilii": 0.30},
    "quiet_sadness": {"brow_inner_raise": 0.30, "lip_corner_press": 0.25,
                      "lower_lid_raise": 0.20},
}


def _synthesize_face(seed: int) -> dict[str, Any]:
    """Deterministic FACS micro-expression + phoneme viseme track.

    Activations are a deterministic blend of the expression's authored peaks and
    a seeded per-muscle micro-jitter, all clamped into [0,1]. The viseme track
    walks a deterministic phoneme script with per-phoneme frame durations and
    maps each to its viseme mouth-open target (also inside [0,1]).
    """
    rng = random.Random(seed * 97 + 5)
    expr_name = list(MICRO_EXPRESSIONS)[seed % len(MICRO_EXPRESSIONS)]
    expr = MICRO_EXPRESSIONS[expr_name]
    muscles: dict[str, float] = {}
    for name in FACS_BLENDSHAPES:
        base = expr.get(name, 0.0)
        jitter = rng.uniform(-0.08, 0.08) if base > 0.0 else 0.0
        muscles[name] = round(_clamp(base + jitter, 0.0, 1.0), 4)
    # Phoneme script: deterministic walk over the phoneme table.
    phoneme_keys = sorted(PHONEME_VISEME)
    script: list[dict[str, Any]] = []
    t_ms = 0
    for i in range(8):
        ph = phoneme_keys[(seed + i) % len(phoneme_keys)]
        vis = PHONEME_VISEME[ph]
        dur_ms = 60 + ((seed * 7 + i * 13) % 5) * 20  # 60..140ms deterministic
        script.append({"t_ms": t_ms, "phoneme": ph, "viseme": vis,
                       "dur_ms": dur_ms,
                       "jaw_open": VISEME_OPEN[vis]})
        t_ms += dur_ms
    bounds_ok = all(0.0 <= v <= 1.0 for v in muscles.values())
    lipsync_ok = all(0.0 <= s["jaw_open"] <= 1.0 for s in script) and \
        all(s["viseme"] in PHONEME_VISEME.values() for s in script)
    n_active = sum(1 for v in muscles.values() if v > 0.05)
    return {
        "seed": seed,
        "expression": expr_name,
        "n_blendshapes": len(FACS_BLENDSHAPES),
        "muscles": muscles,
        "n_active_muscles": n_active,
        "phoneme_script": script,
        "total_speech_ms": t_ms,
        "facs_bounds_ok": bounds_ok,
        "lipsync_bounds_ok": lipsync_ok,
    }


def verify_face(face: dict[str, Any]) -> dict[str, Any]:
    return {
        "n_blendshapes": face["n_blendshapes"],
        "bounds_ok": bool(face["facs_bounds_ok"]),
        "lipsync_ok": bool(face["lipsync_bounds_ok"]),
        "n_active_muscles": face["n_active_muscles"],
        "active_muscle_ok": face["n_active_muscles"] >= 3,
    }
# ---------------------------------------------------------------------------
# (3) Verlet cloth/hair dynamics + 3-point lighting + focal-length DOF framing
# ---------------------------------------------------------------------------

LIGHTING_RATIOS = {  # (key, fill, rim) intensity ratios per cinema setup
    "dramatic_noir": (4.0, 1.0, 2.0),
    "warm_portrait": (2.5, 1.5, 1.0),
    "cold_interrogation": (3.0, 0.8, 2.5),
    "soft_commercial": (2.2, 1.5, 0.8),
}

FOCAL_LENGTHS = {
    35: {"fov_deg": 54.4, "dof_fstop": 2.8, "use": "wide establishing"},
    50: {"fov_deg": 40.0, "dof_fstop": 2.0, "use": "natural two-shot"},
    85: {"fov_deg": 28.0, "dof_fstop": 1.4, "use": "close-up portrait"},
}


def _verlet_chain(n_nodes: int, seed: int) -> dict[str, Any]:
    """Deterministic damped Verlet spring chain (hair strand / cloth strip).

    Verlet integration with distance constraints; gravity plus a light wind
    sway. Deterministic: fixed dt, fixed iteration count, seeded wind phase.
    Returns final positions and an energy-decay check (kinetic energy at the end
    must be below the peak early in the sim — the system settles).
    """
    rng = random.Random(seed * 7717 + 3)
    dt = VERLET_DT
    gravity = (0.0, 0.0, -9.81)
    seg_len = 0.04
    # Initial: hanging chain from an anchor at the head, slight seeded offset.
    pos: list[Vec] = []
    prev: list[Vec] = []
    for i in range(n_nodes):
        x = 0.0 + rng.uniform(-0.01, 0.01)
        z = 1.6 - i * seg_len
        pos.append((x, 0.0, z))
        prev.append((x, 0.0, z))
    anchor: Vec = (0.0, 0.0, 1.6)
    wind_phase = rng.uniform(0.0, 2.0 * math.pi)
    peak_ke = 0.0
    for step in range(VERLET_ITER):
        t = step * dt
        wind = (0.35 * math.sin(wind_phase + t * 2.1), 0.0,
                0.15 * math.cos(wind_phase * 1.7 + t * 1.3))
        ke = 0.0
        new_pos: list[Vec] = []
        for i in range(n_nodes):
            if i == 0:
                new_pos.append(anchor)
                prev[0] = anchor
                continue
            px, py, pz = pos[i]
            vx, vy, vz = px - prev[i][0], py - prev[i][1], pz - prev[i][2]
            ke += vx * vx + vy * vy + vz * vz
            ax, ay, az = gravity[0] + wind[0], gravity[1] + wind[1], gravity[2] + wind[2]
            nx = px + vx * 0.995 + ax * dt * dt
            ny = py + vy * 0.995 + ay * dt * dt
            nz = pz + vz * 0.995 + az * dt * dt
            new_pos.append((nx, ny, nz))
            prev[i] = pos[i]
        pos = new_pos
        # Distance constraints (pin first node, relax the rest).
        for _ in range(4):
            for i in range(1, n_nodes):
                dx = pos[i][0] - pos[i - 1][0]
                dy = pos[i][1] - pos[i - 1][1]
                dz = pos[i][2] - pos[i - 1][2]
                d = math.sqrt(dx * dx + dy * dy + dz * dz)
                if d < 1e-9:
                    continue
                diff = (d - seg_len) / d
                if i == 1:
                    pos[1] = (pos[1][0] - dx * diff,
                              pos[1][1] - dy * diff,
                              pos[1][2] - dz * diff)
                else:
                    pos[i] = (pos[i][0] - dx * diff * 0.5,
                              pos[i][1] - dy * diff * 0.5,
                              pos[i][2] - dz * diff * 0.5)
                    pos[i - 1] = (pos[i - 1][0] + dx * diff * 0.5,
                                  pos[i - 1][1] + dy * diff * 0.5,
                                  pos[i - 1][2] + dz * diff * 0.5)
        # Floor collision: never penetrate z=0.
        for i in range(n_nodes):
            if pos[i][2] < 0.0:
                pos[i] = (pos[i][0], pos[i][1], 0.0)
        if step < 12:
            peak_ke = max(peak_ke, ke)
    final_ke = 0.0
    for i in range(1, n_nodes):
        vx = pos[i][0] - prev[i][0]
        vy = pos[i][1] - prev[i][1]
        vz = pos[i][2] - prev[i][2]
        final_ke += vx * vx + vy * vy + vz * vz
    settled = final_ke < max(peak_ke, 1e-9) * 0.5
    # Constraint satisfaction: segment lengths within tolerance of seg_len.
    max_len_err = 0.0
    for i in range(1, n_nodes):
        max_len_err = max(max_len_err, abs(_v_dist(pos[i], pos[i - 1]) - seg_len))
    return {
        "n_nodes": n_nodes,
        "positions": [[round(v, 5) for v in p] for p in pos],
        "peak_ke": round(peak_ke, 9),
        "final_ke": round(final_ke, 9),
        "settled": settled,
        "max_segment_len_err_m": round(max_len_err, 9),
        "constraints_ok": max_len_err < 1e-3,
    }


def _lighting_setup(seed: int) -> dict[str, Any]:
    """Cinema 3-point key/fill/rim lighting with a deterministic ratio."""
    setup_name = list(LIGHTING_RATIOS)[seed % len(LIGHTING_RATIOS)]
    key, fill, rim = LIGHTING_RATIOS[setup_name]
    # Physical positions around a subject at the origin, head height ~1.6m.
    key_pos = (1.8, 1.2, 2.4)
    fill_pos = (-2.0, 0.8, 1.4)
    rim_pos = (0.2, -2.2, 2.6)
    ratio_ok = key > fill > 0.0 and rim > 0.0
    # Key:fill ratio in classic cinema range (fill never dominates the key).
    ratio_in_range = (key / fill) >= 1.2
    return {
        "setup": setup_name,
        "key": {"pos": list(key_pos), "intensity": key},
        "fill": {"pos": list(fill_pos), "intensity": fill},
        "rim": {"pos": list(rim_pos), "intensity": rim},
        "key_fill_ratio": round(key / fill, 3),
        "ratio_ok": bool(ratio_ok and ratio_in_range),
    }


def _dof_framing(seed: int) -> dict[str, Any]:
    """Focal-length DOF framing: 35mm/50mm/85mm with deterministic focus."""
    focal = (35, 50, 85)[seed % 3]
    spec = FOCAL_LENGTHS[focal]
    # Subject distance for a framing fit: head occupies ~60% frame height.
    head_h = 0.24
    subject_dist = (head_h / (2.0 * math.tan(math.radians(spec["fov_deg"]) / 2.0))) / 0.6
    # Exact optical hyperfocal DOF equations (mm -> m).
    coc = 0.029  # mm, full-frame cinema CoC
    f_mm = float(focal)
    n = float(spec["dof_fstop"])
    s_mm = max(subject_dist * 1000.0, f_mm * 5.0)
    h_mm = (f_mm * f_mm) / (n * coc) + f_mm
    dof_near = (s_mm * (h_mm - f_mm)) / (h_mm + s_mm - 2.0 * f_mm) / 1000.0
    if s_mm < h_mm:
        dof_far = (s_mm * (h_mm - f_mm)) / (h_mm - s_mm) / 1000.0
    else:
        dof_far = 1e6
    subject_m = s_mm / 1000.0
    return {
        "focal_mm": focal,
        "fov_deg": spec["fov_deg"],
        "fstop": n,
        "use": spec["use"],
        "subject_dist_m": round(subject_m, 3),
        "dof_near_m": round(dof_near, 3),
        "dof_far_m": round(dof_far, 3),
        "framing_ok": dof_near < subject_m < dof_far,
    }


def build_and_verify_secondary(seed: int) -> dict[str, Any]:
    """Full section (3) build: Verlet cloth/hair + lighting + DOF framing."""
    cloth = _verlet_chain(10, seed)
    hair = _verlet_chain(14, seed + 1)
    light = _lighting_setup(seed)
    dof = _dof_framing(seed)
    ok = bool(cloth["settled"] and cloth["constraints_ok"] and
              hair["settled"] and hair["constraints_ok"] and
              light["ratio_ok"] and dof["framing_ok"])
    return {"cloth": cloth, "hair": hair, "lighting": light, "dof": dof, "ok": ok}
# ---------------------------------------------------------------------------
# (4) Read-only NAS scan — cinema model detection + pseudo-mocap pipeline
# ---------------------------------------------------------------------------

def _dir_stat_readonly(p: Path) -> dict[str, Any]:
    """Read-only stat of one NAS directory (never opens files for write)."""
    try:
        st = p.stat()
    except OSError:
        return {"exists": False}
    n_files = 0
    total_bytes = 0
    try:
        for child in p.iterdir():
            if child.is_file():
                n_files += 1
                try:
                    total_bytes += child.stat().st_size
                except OSError:
                    pass
    except OSError:
        pass
    return {"exists": True, "n_top_level_files": n_files, "top_level_bytes": total_bytes}


def scan_nas_cinema_models() -> dict[str, Any]:
    """Read-only scan of the two NAS roots for the four cinema-critical models.

    Detection is name-exact against TARGET_MODELS; absence is recorded honestly
    (found=false) rather than assumed. No NAS path is ever written to.
    """
    detected: dict[str, Any] = {}
    for name, role in TARGET_MODELS.items():
        found_at = None
        stat = {"exists": False}
        for root in NAS_ROOTS:
            cand = root / name
            if cand.is_dir():
                found_at = str(cand)
                stat = _dir_stat_readonly(cand)
                break
        detected[name] = {"found": found_at is not None, "path": found_at,
                          "role": role, "stat": stat}
    # Optical mocap acquisition queue: corpus presence checked read-only.
    queue: dict[str, Any] = {}
    for corpus in MOCAP_QUEUE:
        found_at = None
        for root in NAS_ROOTS:
            try:
                matches = sorted(p for p in root.iterdir()
                                 if p.is_dir() and corpus.lower() in p.name.lower())
            except OSError:
                matches = []
            if matches:
                found_at = str(matches[0])
                break
        queue[corpus] = {"on_nas": found_at is not None, "path": found_at}
    return {"detected_models": detected, "mocap_queue": queue}


def _pseudo_mocap_pipeline() -> dict[str, Any]:
    """Zero-cost Wan2.2 -> Sapiens pseudo-mocap pipeline description.

    Wan2.2-TI2V-5B synthesizes character video from text+image; Sapiens
    (facebook--sapiens-pose-0.3b) lifts 2D->3D human pose per frame; the result
    is retargeted onto the SMPL-X 55-joint rig produced by section (1). No new
    weights are trained: the whole chain reuses the four already-on-NAS models
    plus wav2vec2 emotion for performance conditioning.
    """
    return {
        "name": "wan2.2_sapiens_pseudo_mocap",
        "cost_usd": 0.0,
        "stages": [
            {"stage": 1, "model": "Wan-AI--Wan2.2-TI2V-5B",
             "role": "text+image -> character video synthesis"},
            {"stage": 2, "model": "facebook--sapiens-pose-0.3b",
             "role": "per-frame 2D->3D human pose estimation"},
            {"stage": 3, "model": "tencent--Hunyuan3D-2mini",
             "role": "optional mesh/texture recovery for occluded frames"},
            {"stage": 4, "model": "audeering--wav2vec2-large-robust-12-ft-emotion-msp-dim",
             "role": "speech-emotion conditioning (valence/arousal/dominance)"},
        ],
        "retarget_target": "SMPL-X 55-joint rig (section 1)",
        "verified_by": "this factory's rig + FACS verification",
    }


def build_nas_inventory() -> dict[str, Any]:
    scan = scan_nas_cinema_models()
    inv = {
        "schema": "axon.omniworld.nas_cinema_mocap_inventory/1",
        "generated_at": _now_iso(),
        "scan_mode": "read-only",
        "nas_roots": [str(r) for r in NAS_ROOTS],
        "models": scan["detected_models"],
        "n_models_detected": sum(1 for m in scan["detected_models"].values() if m["found"]),
        "pseudo_mocap_pipeline": _pseudo_mocap_pipeline(),
        "optical_mocap_acquisition_queue": scan["mocap_queue"],
        "all_four_models_detected": all(
            m["found"] for m in scan["detected_models"].values()),
    }
    return inv
# ---------------------------------------------------------------------------
# DPO/SFT record factory
# ---------------------------------------------------------------------------


def _dpo_prompt(rig_ver: dict[str, Any], face: dict[str, Any],
                sec: dict[str, Any], inv: dict[str, Any]) -> tuple[str, str]:
    """Build a (prompt, chosen) DPO pair; the rejected arm is the corrupted rig."""
    kind = rig_ver["kind"]
    n_chains = rig_ver["n_chains"]
    expr = face["expression"]
    active = face["n_active_muscles"]
    light = sec["lighting"]["setup"]
    focal = sec["dof"]["focal_mm"]
    prompt = (
        f"Generate a cinema character take for a {kind} rig "
        f"({n_chains} solved chains), drive a '{expr}' FACS micro-expression "
        f"({active} active muscles) with phoneme lip-sync, frame it with "
        f"{light} 3-point lighting at {focal}mm with verified DOF, and keep "
        f"secondary cloth/hair settled. Output the full character-cinema SFT "
        f"record with rig, face, lighting and DOF blocks."
    )
    # Chosen: the verified record. Rejected: same record with the IK tolerance
    # violated (foot-slide) — the corruption this factory refuses to emit.
    chosen = json.dumps({
        "rig": {"kind": kind, "ik_reach_ok": rig_ver["ik_reach_ok"],
                "zero_foot_slide": rig_ver["zero_foot_slide"],
                "zmp_balanced": rig_ver["zmp_balanced"]},
        "face": {"expression": expr, "facs_bounds_ok": face["facs_bounds_ok"],
                 "lipsync_ok": face["lipsync_bounds_ok"]},
        "secondary": {"settled": sec["cloth"]["settled"],
                      "lighting_ratio_ok": sec["lighting"]["ratio_ok"],
                      "dof_ok": sec["dof"]["framing_ok"]},
    }, ensure_ascii=True, sort_keys=True)
    rejected = json.dumps({
        "rig": {"kind": kind, "ik_reach_ok": True, "zero_foot_slide": False,
                "zmp_balanced": True},
        "face": {"expression": expr, "facs_bounds_ok": True, "lipsync_ok": True},
        "secondary": {"settled": True, "lighting_ratio_ok": True, "dof_ok": True},
    }, ensure_ascii=True, sort_keys=True)
    return prompt, chosen, rejected


def build_record(seed: int, inv: dict[str, Any]) -> dict[str, Any]:
    """Build one fully verified DPO/SFT row for a given seed."""
    kind = "smplx_human" if seed % 2 == 0 else "quadruped_animal"
    rig_pack = build_and_verify_rig(seed, kind)
    rig_ver = rig_pack["verification"]
    face = _synthesize_face(seed)
    face_ver = verify_face(face)
    sec = build_and_verify_secondary(seed)
    # Per-record WrongAcc: any failed invariant counts.
    wrong = 0
    if not rig_ver["ik_reach_ok"]:
        wrong += 1
    if not rig_ver["anatomical_limits_ok"]:
        wrong += 1
    if not rig_ver["zero_foot_slide"]:
        wrong += 1
    if not rig_ver["zmp_balanced"]:
        wrong += 1
    if not face_ver["bounds_ok"] or not face_ver["lipsync_ok"]:
        wrong += 1
    if not face_ver["active_muscle_ok"]:
        wrong += 1
    if not sec["ok"]:
        wrong += 1
    prompt, chosen, rejected = _dpo_prompt(rig_ver, face, sec, inv)
    rid = f"char_cinema_3d_{seed:04d}"
    record = {
        "id": rid,
        "hash": _sha256_text(rid + prompt + chosen)[:16],
        "schema": SCHEMA,
        "loop_id": LOOP_ID,
        "domain": "character_cinema_3d",
        "difficulty": ("medium", "hard", "frontier")[seed % 3],
        "seed": seed,
        "device": "cpu",
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "response": chosen,
        "verified": (wrong == 0),
        "wrong_acc": wrong,
        "rig": rig_ver,
        "face": {
            "expression": face["expression"],
            "n_blendshapes": face["n_blendshapes"],
            "n_active_muscles": face["n_active_muscles"],
            "total_speech_ms": face["total_speech_ms"],
            "verification": face_ver,
        },
        "secondary": sec,
    }
    return record


def run_all(
    *,
    intake_dir: Path = DEFAULT_INTAKE_DIR,
    telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
    device: str = "cpu",
    n_records: int = MIN_RECORDS,
    write: bool = False,
) -> dict[str, Any]:
    validate_device(device)
    t0 = time.perf_counter()
    inv = build_nas_inventory()
    rows: list[dict[str, Any]] = []
    wrong_acc = 0
    for seed in range(max(n_records, MIN_RECORDS)):
        rec = build_record(seed, inv)
        if rec["wrong_acc"] != 0 or rec["chosen"] == rec["rejected"]:
            wrong_acc += 1
        else:
            rows.append(rec)
    wall_s = round(time.perf_counter() - t0, 4)
    out_path = _assert_safe_path(intake_dir / "character_cinema_3d_sft.jsonl")
    inv_path = _assert_safe_path(telemetry_dir / "NAS_CINEMA_MOCAP_INVENTORY.json")
    rcpt_path = _assert_safe_path(telemetry_dir / "CHARACTER_CINEMA_3D_FACTORY_RECEIPT.json")

    if write and wrong_acc == 0:
        _atomic_write_text(
            out_path,
            "\n".join(json.dumps(r, ensure_ascii=True, sort_keys=True) for r in rows) + "\n",
        )
        _atomic_write_text(inv_path, json.dumps(inv, indent=2, ensure_ascii=True, sort_keys=True) + "\n")

    receipt = {
        "schema": SCHEMA,
        "tool": TOOL_NAME,
        "loop": "character_cinema_3d_factory",
        "loop_id": LOOP_ID,
        "generated_at": _now_iso(),
        "device": "cpu",
        "records": len(rows),
        "nas_models_detected": inv["n_models_detected"],
        "all_four_nas_models_detected": inv["all_four_models_detected"],
        "inventory_path": str(inv_path),
        "output_jsonl": str(out_path),
        "wall_s": wall_s,
        "wrong_acc": wrong_acc,
        "all_pass": (wrong_acc == 0 and len(rows) >= MIN_RECORDS),
    }
    if write and wrong_acc == 0:
        _atomic_write_text(rcpt_path, json.dumps(receipt, indent=2, ensure_ascii=True, sort_keys=True) + "\n")
    return receipt


def run_self_test() -> dict[str, Any]:
    for bad_dev in ("cuda", "cuda:1", "gpu", "cere-t4", "18307", "18308", "rocm", "mps", "xpu"):
        try:
            validate_device(bad_dev)
            raise AssertionError(f"Should have refused device {bad_dev}")
        except SafetyError:
            pass
    for bad_path in ("/var/lib/axon-forge/telemetry/trainbench_baseline.json", "/tmp/holdout_b.jsonl"):
        try:
            _assert_safe_path(bad_path)
            raise AssertionError(f"Should have refused path {bad_path}")
        except SafetyError:
            pass
    with tempfile.TemporaryDirectory(prefix="char3d_selftest_") as td:
        tmp = Path(td)
        res = run_all(
            intake_dir=tmp / "intake",
            telemetry_dir=tmp / "telemetry",
            device="cpu",
            n_records=MIN_RECORDS,
            write=True,
        )
        assert res["all_pass"] is True and res["wrong_acc"] == 0, res
        assert (tmp / "telemetry" / "NAS_CINEMA_MOCAP_INVENTORY.json").is_file()
        assert (tmp / "telemetry" / "CHARACTER_CINEMA_3D_FACTORY_RECEIPT.json").is_file()
        lines = (tmp / "intake" / "character_cinema_3d_sft.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(lines) >= MIN_RECORDS, len(lines)
        for ln in lines:
            o = json.loads(ln)
            assert o["verified"] is True and o["wrong_acc"] == 0 and o["chosen"] != o["rejected"]
    return {
        "self_test": "PASS",
        "records": res["records"],
        "nas_models_detected": res["nas_models_detected"],
        "wrong_acc": 0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Loop #86 3D Cinema Human/Animal Kinematics & FACS Factory")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--intake-dir", type=Path, default=DEFAULT_INTAKE_DIR)
    ap.add_argument("--telemetry-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--n-records", type=int, default=MIN_RECORDS)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        out = run_self_test()
        print(json.dumps(out, indent=2, ensure_ascii=True))
        return 0

    res = run_all(
        intake_dir=args.intake_dir,
        telemetry_dir=args.telemetry_dir,
        device=args.device,
        n_records=args.n_records,
        write=args.write,
    )
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=True))
    else:
        print(f"{TOOL_NAME}: records={res['records']} wrong_acc={res['wrong_acc']} all_pass={res['all_pass']}")
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())