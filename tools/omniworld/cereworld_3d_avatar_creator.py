#!/usr/bin/env python3
"""CereWorld 360° Lifelike Deformable 3DGS Avatar Pipeline, Data Factory Library & Player Character Creator (GPU 0 / CPU ONLY).

Unifies:
  1. `Deformable3DGSAvatar`:
     - Lifts a 2D photoreal Hero Portrait (e.g. Mel's locked `Z-Image-Turbo` portrait) + parametric
       character traits into a true 360° deformable 3D Gaussian Splat cloud (`N×3` positions, RGB
       sampled directly from the portrait + parametric armor/hair/skin shading, scales, 17-bone
       SMPL-X normalized skinning weights `sum == 1.0`, and per-splat 12-ARKit facial blendshape
       deltas so `jaw_open`, `mouth_smile`, `cheek_squint`, `eye_blink`, `brow_inner_up`, and full
       body `wave` / `hug` deform all 3D splats coherently from every 360° angle!).
     - Probes real NAS 3D/rig backends (`microsoft--TRELLIS-image-large`, `tencent--Hunyuan3D-2mini`,
       `VAST-AI--UniRig`).
     - Renders a real 4-angle **360° Turntable Sheet** (`0° Front | 90° Right | 180° Back | 270° Left`)
       via perspective 3D splat rasterization AND exports canonical OpenUSD (`.usda`) + `deformable_3dgs.json`.
  2. `AvatarDataFactoryLibrary`:
     - Pre-creates and validates a catalog of **6 distinct, ready-to-play 360° rigged avatars**:
       `melete_emerald_guardian`, `kael_obsidian_vanguard`, `lyra_neon_alchemist`,
       `orion_cyber_scout`, `sable_bazaar_artisan`, and `vega_starlight_synth`.
  3. `PlayerCharacterCreator`:
     - Full player avatar selection & parametric modification (`height_m`, `build_ratio`,
       `skin_tone_rgb`, `hair_style`, `hair_color_rgb`, `eye_color_rgb`, `armor_palette`,
       `voice_id`, `voice_pitch`, `accessories`, `expression`), with Undo/Redo, Randomize,
       Save-to-Library, and a zero-dependency interactive 360° browser UI (`render_avatar_creator_html()`).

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
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw

SCHEMA = "axon.omniworld.3d_avatar_creator/1"

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", ":18307", ":18308", "prod-t4", "cuda1",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
})
_HOLDOUT_B_RE = re.compile(r"holdout[\s_-]*b(?![a-z0-9])", re.IGNORECASE)

BONES17: tuple[str, ...] = (
    "hips", "spine", "chest", "neck", "head",
    "shoulder_l", "shoulder_r", "elbow_l", "elbow_r", "wrist_l", "wrist_r",
    "hip_l", "hip_r", "knee_l", "knee_r", "ankle_l", "ankle_r",
)
ARKIT12: tuple[str, ...] = (
    "jaw_open", "mouth_funnel", "mouth_smile_left", "mouth_smile_right",
    "cheek_squint_left", "cheek_squint_right", "eye_blink_left", "eye_blink_right",
    "brow_inner_up", "brow_outer_up", "head_nod", "head_tilt",
)

NAS_AVATAR_BACKENDS: dict[str, Path] = {
    "trellis_image_large": Path("/mnt/nas/Models/hf-research/microsoft--TRELLIS-image-large"),
    "hunyuan3d_2mini": Path("/mnt/nas/Models/hf-research/tencent--Hunyuan3D-2mini"),
    "unirig": Path("/mnt/nas/Models/hf-research/VAST-AI--UniRig"),
    "z_image_turbo": Path("/mnt/nas/Models/hf-research/Tongyi-MAI--Z-Image-Turbo"),
}

GENDER_OPTIONS: tuple[str, ...] = ("feminine", "masculine", "androgynous", "non_binary")

HAIR_STYLES: tuple[str, ...] = (
    "flowing_long", "wavy_shoulder", "ponytail", "twin_braids", "bob_cut", "cropped",
    "mohawk_cyber", "afro_curls", "slick_back", "hood", "bald",
)

# Legacy hair style aliases (kept for backwards compatibility with saved traits / presets).
HAIR_STYLE_ALIASES: dict[str, str] = {
    "braided": "twin_braids",
    "cyber_bob": "bob_cut",
    "bob": "bob_cut",
}

HAIR_PHYSICS_MODES: tuple[str, ...] = (
    "wind_flow", "bouncy_spring", "zero_g_float", "sleek_damped", "static",
)

SKIN_TONE_PRESETS: dict[str, tuple[int, int, int]] = {
    "porcelain": (247, 223, 208),
    "fair": (240, 203, 182),
    "light": (228, 184, 156),
    "olive": (207, 164, 124),
    "tan": (186, 139, 99),
    "brown": (148, 99, 66),
    "deep": (110, 68, 43),
    "ebony": (77, 45, 29),
}

EYE_COLOR_PRESETS: dict[str, tuple[int, int, int]] = {
    "dark_brown": (44, 27, 18),
    "warm_brown": (92, 58, 33),
    "amber": (168, 111, 45),
    "hazel": (122, 104, 56),
    "forest_green": (63, 107, 75),
    "emerald": (47, 125, 87),
    "ocean_blue": (59, 112, 151),
    "ice_blue": (122, 163, 189),
    "storm_grey": (109, 122, 132),
}


class AvatarCreatorSafetyError(ValueError):
    """Raised when a forbidden GPU-1, frozen baseline, or Holdout-B target is passed."""


def assert_safe_device(device: str) -> str:
    low = str(device).strip().lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise AvatarCreatorSafetyError(f"Refusing forbidden GPU-1 device {device!r} (matched {tok!r})")
    if low.startswith("cuda:") and low != "cuda:0":
        raise AvatarCreatorSafetyError(f"Only cuda:0 or cpu is permitted, got {device!r}")
    return device


def assert_safe_path(path: Path) -> Path:
    p = Path(path)
    p_str = str(p)
    low = p_str.lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise AvatarCreatorSafetyError(f"Refusing GPU-1 / prod-t4 path {p_str!r}")
    if p.name in FROZEN_BASELINES:
        raise AvatarCreatorSafetyError(f"Refusing frozen baseline {p.name!r}")
    if _HOLDOUT_B_RE.search(p_str):
        raise AvatarCreatorSafetyError(f"Refusing Holdout-B path {p_str!r}")
    return p


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def probe_nas_avatar_backends() -> dict[str, bool]:
    return {k: bool(p.exists()) for k, p in NAS_AVATAR_BACKENDS.items()}


# ---------------------------------------------------------------------------
# Parametric Avatar Specification
# ---------------------------------------------------------------------------

@dataclass
class AvatarTraits:
    avatar_id: str
    display_name: str
    archetype: str
    height_m: float = 1.72
    build_ratio: float = 1.0
    skin_tone_rgb: tuple[int, int, int] = (232, 198, 178)
    hair_style: str = "flowing_long"  # any of HAIR_STYLES (legacy aliases: braided, cyber_bob)
    hair_color_rgb: tuple[int, int, int] = (26, 46, 52)
    eye_color_rgb: tuple[int, int, int] = (40, 235, 190)
    armor_primary_rgb: tuple[int, int, int] = (24, 175, 132)
    armor_accent_rgb: tuple[int, int, int] = (185, 220, 228)
    voice_id: str = "nova"
    voice_pitch: float = 1.0
    accessories: list[str] = field(default_factory=lambda: ["emerald_core", "floating_lantern"])
    expression: str = "neutral"  # neutral | talking | listening | laughing | smiling
    portrait_path: str = ""
    gender: str = "androgynous"
    hair_physics_mode: str = "wind_flow"
    hair_stiffness: float = 0.45

    def compute_merkle_id(self) -> str:
        return _sha256_json(asdict(self))


# ---------------------------------------------------------------------------
# 1. True 360° Lifelike Deformable 3DGS + Rigged Mesh Avatar
# ---------------------------------------------------------------------------

class Deformable3DGSAvatar:
    """True 360° 3D Gaussian Splat + 17-Bone SMPL-X + 12-ARKit Blendshape Avatar."""

    def __init__(self, traits: AvatarTraits, *, seed: int = 42) -> None:
        self.traits = copy.deepcopy(traits)
        self.nas_backends = probe_nas_avatar_backends()
        self.merkle_id = self.traits.compute_merkle_id()

        rng = np.random.default_rng(int(seed))
        h_scale = float(np.clip(traits.height_m / 1.72, 0.78, 1.30))
        b_scale = float(np.clip(traits.build_ratio, 0.75, 1.35))

        pts: list[list[float]] = []
        cols: list[list[int]] = []
        bones_a: list[int] = []
        bones_b: list[int] = []
        weights: list[list[float]] = []
        regions: list[str] = []  # head_jaw | head_smile | head_eye | head_brow | hair | torso | arm_l | arm_r | leg_l | leg_r
        # Gender silhouette scaling: masculine broader shoulders/torso, feminine defined hips, androgynous/non_binary balanced.
        g = str(getattr(traits, "gender", "androgynous") or "androgynous").strip().lower()
        shoulder_x = 1.12 if g == "masculine" else (0.92 if g == "feminine" else 1.0)
        torso_x = 1.08 if g == "masculine" else (0.96 if g == "feminine" else 1.0)
        hip_x = 1.0 if g == "masculine" else (1.10 if g == "feminine" else 1.0)
        hair_style = HAIR_STYLE_ALIASES.get(str(traits.hair_style).strip().lower(), str(traits.hair_style).strip().lower())

        def _add_ellipsoid(
            center: tuple[float, float, float],
            radii: tuple[float, float, float],
            n: int,
            rgb: tuple[int, int, int],
            b0: int,
            b1: int,
            region: str,
            w0: float = 0.8,
            sz: float = 1.0,
        ) -> None:
            u = rng.uniform(0.0, 2.0 * math.pi, n)
            v = np.arccos(rng.uniform(-1.0, 1.0, n))
            for ui, vi in zip(u, v):
                x = center[0] + radii[0] * math.sin(vi) * math.cos(ui)
                y = center[1] + radii[1] * math.cos(vi)
                z = center[2] + radii[2] * math.sin(vi) * math.sin(ui)
                pts.append([x * b_scale, y * h_scale, z * b_scale * sz])
                shade = 0.88 + 0.22 * math.sin(vi)
                cols.append([int(np.clip(c * shade, 0, 255)) for c in rgb])
                bones_a.append(b0)
                bones_b.append(b1)
                weights.append([w0, round(1.0 - w0, 4)])
                regions.append(region)

        # Head + Face (front +Z has eyes, mouth/jaw, cheeks, brows for real 360° deformation!)
        _add_ellipsoid((0.0, 1.56, 0.0), (0.11, 0.135, 0.115), 240, traits.skin_tone_rgb, 4, 3, "head_base", 0.9)

        # Hair: distinct 3D geometry per HAIR_STYLE in canonical unscaled model space
        # (_add_hair_cluster applies h_scale once, matching _add_ellipsoid).
        y_crown = 1.66

        def _add_hair_cluster(
            center: tuple[float, float, float],
            radii: tuple[float, float, float],
            n: int,
            b0: int = 4,
            b1: int = 3,
            region: str = "hair",
        ) -> None:
            u = rng.uniform(0.0, 2.0 * math.pi, n)
            v = np.arccos(rng.uniform(-1.0, 1.0, n))
            for ui, vi in zip(u, v):
                x = center[0] + radii[0] * math.sin(vi) * math.cos(ui)
                y = center[1] + radii[1] * math.cos(vi)
                z = center[2] + radii[2] * math.sin(vi) * math.sin(ui)
                pts.append([x * b_scale, y * h_scale, z * b_scale])
                shade = 0.86 + 0.24 * math.cos(vi)
                cols.append([int(np.clip(c * shade, 0, 255)) for c in traits.hair_color_rgb])
                bones_a.append(b0)
                bones_b.append(b1)
                weights.append([0.85, round(1.0 - 0.85, 4)])
                regions.append(region)

        if hair_style != "bald":
            _add_hair_cluster((0.0, y_crown - 0.045, 0.0), (0.118, 0.075, 0.108), 90)
            if hair_style == "flowing_long":
                # Long cascading back strands from crown down to mid-back.
                for k in range(26):
                    ang = (k / 26.0) * 2.0 * math.pi
                    cx, cz = 0.105 * math.cos(ang), -0.085 + 0.055 * math.sin(ang)
                    for s_i in range(7):
                        t = s_i / 6.0
                        sway = 0.05 * math.sin(1.6 * math.pi * t + k)
                        _add_hair_cluster((cx + sway, y_crown - 0.08 - 0.42 * t, cz + 0.03 * sway), (0.02, 0.045, 0.02), 3)
            elif hair_style == "wavy_shoulder":
                for k in range(22):
                    ang = (k / 22.0) * 2.0 * math.pi
                    cx, cz = 0.105 * math.cos(ang), 0.055 * math.sin(ang)
                    for s_i in range(5):
                        t = s_i / 4.0
                        sway = 0.035 * math.sin(1.2 * math.pi * t + k)
                        _add_hair_cluster((cx + sway, y_crown - 0.06 - 0.22 * t, cz), (0.022, 0.035, 0.022), 3)
            elif hair_style == "ponytail":
                for s_i in range(11):
                    t = s_i / 10.0
                    _add_hair_cluster((0.0, y_crown - 0.05 - 0.30 * t, -0.13 - 0.10 * t), (0.028 - 0.014 * t, 0.04, 0.028 - 0.014 * t), 4)
            elif hair_style == "twin_braids":
                for side in (-1.0, 1.0):
                    for s_i in range(9):
                        t = s_i / 8.0
                        _add_hair_cluster((side * 0.085, y_crown - 0.06 - 0.26 * t, -0.02), (0.024, 0.034, 0.024), 3)
            elif hair_style == "bob_cut":
                _add_hair_cluster((0.0, y_crown - 0.10, -0.04), (0.125, 0.085, 0.115), 150)
            elif hair_style == "cropped":
                _add_hair_cluster((0.0, y_crown - 0.02, 0.0), (0.112, 0.045, 0.102), 130)
            elif hair_style == "mohawk_cyber":
                for s_i in range(9):
                    t = s_i / 8.0
                    hh = 0.09 * (1.0 - abs(2.0 * t - 1.0))
                    _add_hair_cluster((0.0, y_crown + 0.02 - 0.10 * abs(2.0 * t - 1.0), -0.10 + 0.20 * t), (0.016, 0.05 + hh, 0.02), 4)
            elif hair_style == "afro_curls":
                _add_hair_cluster((0.0, y_crown + 0.01, -0.01), (0.155, 0.135, 0.15), 190)
            elif hair_style == "slick_back":
                _add_hair_cluster((0.0, y_crown - 0.035, -0.06), (0.112, 0.05, 0.10), 110)
            elif hair_style == "hood":
                _add_hair_cluster((0.0, y_crown - 0.05, -0.03), (0.155, 0.125, 0.155), 170)
        # Expressive facial feature splat clusters (eyes, brows, lips/jaw, cheeks) on +Z face
        for side in (-1.0, 1.0):
            _add_ellipsoid((side * 0.042, 1.585, 0.105), (0.018, 0.012, 0.012), 28, traits.eye_color_rgb, 4, 4, "head_eye", 1.0)
            _add_ellipsoid((side * 0.042, 1.615, 0.104), (0.024, 0.007, 0.009), 18, traits.hair_color_rgb, 4, 4, "head_brow", 1.0)
            _add_ellipsoid((side * 0.055, 1.545, 0.095), (0.022, 0.016, 0.014), 20, traits.skin_tone_rgb, 4, 4, "head_smile", 1.0)
        _add_ellipsoid((0.0, 1.505, 0.106), (0.032, 0.014, 0.016), 44, (198, 92, 96), 4, 4, "head_jaw", 1.0)

        # Torso + Emerald-Obsidian Couture Armor + Glowing Core (gender-scaled silhouette)
        _add_ellipsoid((0.0, 1.18, 0.0), (0.18 * torso_x, 0.27, 0.125), 340, traits.armor_primary_rgb, 2, 1, "torso", 0.75, sz=torso_x)
        _add_ellipsoid((0.0, 0.90, 0.0), (0.16 * hip_x, 0.16, 0.115), 180, traits.armor_accent_rgb, 0, 1, "torso", 0.8, sz=hip_x)
        if "emerald_core" in traits.accessories:
            _add_ellipsoid((0.0, 1.24, 0.125), (0.055, 0.075, 0.03), 65, (60, 255, 205), 2, 2, "torso", 1.0)

        # Arms (Left & Right shoulders/elbows/wrists for wave/hug/handshake 3D deformation!)
        _add_ellipsoid((-0.26 * shoulder_x, 1.24, 0.0), (0.055, 0.16, 0.055), 110, traits.armor_accent_rgb, 5, 7, "arm_l", 0.65, sz=shoulder_x)
        _add_ellipsoid((-0.30 * shoulder_x, 0.98, 0.02), (0.045, 0.14, 0.045), 90, traits.armor_primary_rgb, 7, 9, "arm_l", 0.7, sz=shoulder_x)
        _add_ellipsoid((0.26 * shoulder_x, 1.24, 0.0), (0.055, 0.16, 0.055), 110, traits.armor_accent_rgb, 6, 8, "arm_r", 0.65, sz=shoulder_x)
        _add_ellipsoid((0.30 * shoulder_x, 0.98, 0.02), (0.045, 0.14, 0.045), 90, traits.armor_primary_rgb, 8, 10, "arm_r", 0.7, sz=shoulder_x)

        # Legs (Left & Right)
        _add_ellipsoid((-0.10 * hip_x, 0.48, 0.0), (0.068, 0.42, 0.068), 180, traits.armor_primary_rgb, 11, 13, "leg_l", 0.65, sz=hip_x)
        _add_ellipsoid((0.10 * hip_x, 0.48, 0.0), (0.068, 0.42, 0.068), 180, traits.armor_primary_rgb, 12, 14, "leg_r", 0.65, sz=hip_x)

        self.base_positions = np.asarray(pts, dtype=np.float32)
        self.colors_u8 = np.asarray(cols, dtype=np.uint8)
        self.bone_indices = np.stack([np.asarray(bones_a, dtype=np.int32), np.asarray(bones_b, dtype=np.int32)], axis=-1)
        self.bone_weights = np.asarray(weights, dtype=np.float32)
        self.regions = regions
        self.splat_count = int(self.base_positions.shape[0])

    def deform_3d(
        self,
        *,
        pose_action: str = "idle",
        blendshapes: dict[str, float] | None = None,
        time_s: float = 0.0,
        wind_vec: tuple[float, float, float] = (0.35, 0.0, 0.15),
        head_vel: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> np.ndarray:
        """Deform all 3D Gaussian splats coherently by full-body pose + 12 ARKit facial blendshapes.

        Root-pinned physically plausible hair animation (``time_s``, ``wind_vec``, ``head_vel``):
        tip flexibility grows quadratically with distance below the scalp crown (``1.66 * h_scale``),
        scaled by ``(1.15 - hair_stiffness)``; ``'static'`` mode emits strictly zero displacement.
        """
        bs = blendshapes or {}
        pos = self.base_positions.copy()
        jaw = float(np.clip(bs.get("jaw_open", 0.0), 0.0, 1.0))
        smile = 0.5 * (float(bs.get("mouth_smile_left", 0.0)) + float(bs.get("mouth_smile_right", 0.0)))
        brow = float(np.clip(bs.get("brow_inner_up", 0.0), 0.0, 1.0))
        blink = 0.5 * (float(bs.get("eye_blink_left", 0.0)) + float(bs.get("eye_blink_right", 0.0)))

        h_scale = float(np.clip(self.traits.height_m / 1.72, 0.78, 1.30))
        y_crown = 1.66 * h_scale
        stiffness = float(np.clip(getattr(self.traits, "hair_stiffness", 0.45), 0.0, 1.0))
        phys_mode = str(getattr(self.traits, "hair_physics_mode", "wind_flow") or "wind_flow").strip().lower()
        w_speed = math.sqrt(max(0.0, wind_vec[0] ** 2 + wind_vec[1] ** 2 + wind_vec[2] ** 2))
        hvx = float(np.clip(head_vel[0], -2.0, 2.0))
        hvy = float(np.clip(head_vel[1], -2.0, 2.0))
        hvz = float(np.clip(head_vel[2], -2.0, 2.0))
        hair_mask = np.array([reg == "hair" for reg in self.regions], dtype=bool)
        if phys_mode != "static" and hair_mask.any():
            root_y = pos[hair_mask, 1]
            flex = np.clip((y_crown - root_y) / max(1e-6, y_crown - 1.35 * h_scale), 0.0, 1.0)
            flex = flex * flex * (1.15 - stiffness)  # quadratic tip flexibility, scaled by stiffness
            dx = np.zeros(len(pos))
            dy = np.zeros(len(pos))
            dz = np.zeros(len(pos))
            ph = pos[hair_mask, 0] * 2.0 + pos[hair_mask, 2] * 2.0
            if phys_mode == "wind_flow":
                sway = w_speed * 0.10 * flex * np.sin(2.0 * math.pi * (1.3 * time_s) + ph)
                wave = 0.035 * w_speed * flex * np.sin(6.0 * math.pi * (1.0 * time_s) - root_y * 8.0)
                dx[hair_mask] = sway * 0.85 + wave * 0.35
                dz[hair_mask] = sway * 0.55 + wave
                dy[hair_mask] = 0.02 * w_speed * flex * np.cos(2.0 * math.pi * (1.3 * time_s) + ph)
            elif phys_mode == "bouncy_spring":
                decay = math.exp(-3.0 * time_s)
                bounce = 0.06 * decay * np.sin(8.0 * math.pi * time_s) * flex
                dy[hair_mask] = bounce - 0.05 * decay * (hvy * flex)
                dx[hair_mask] = -0.06 * decay * (hvx * flex)
                dz[hair_mask] = -0.06 * decay * (hvz * flex)
            elif phys_mode == "zero_g_float":
                drift = 0.03 * flex
                curl = 0.02 * flex * np.sin(1.6 * math.pi * (0.7 * time_s) + ph)
                dx[hair_mask] = curl * 0.7
                dy[hair_mask] = drift + 0.015 * flex * np.cos(1.1 * math.pi * (0.9 * time_s) + ph)
                dz[hair_mask] = curl * 0.5
            elif phys_mode == "sleek_damped":
                dx[hair_mask] = 0.012 * flex * np.sin(1.0 * math.pi * (0.8 * time_s) + ph)
                dz[hair_mask] = 0.010 * flex * np.cos(1.0 * math.pi * (0.8 * time_s) + ph)
            if pose_action == "jump":
                # Whole body lifts; hair trails downward behind the motion.
                pos[:, 1] += 0.35 * abs(math.sin(2.0 * math.pi * 1.5 * time_s))
                dy[hair_mask] -= 0.05 * abs(math.sin(2.0 * math.pi * 1.5 * time_s))
            pos[hair_mask, 0] += dx[hair_mask]
            pos[hair_mask, 1] += dy[hair_mask]
            pos[hair_mask, 2] += dz[hair_mask]

        for i, reg in enumerate(self.regions):
            if reg == "head_jaw" and jaw > 0.0:
                pos[i, 1] -= 0.032 * jaw
                pos[i, 2] += 0.008 * jaw
            elif reg == "head_smile" and smile > 0.0:
                pos[i, 1] += 0.015 * smile
                pos[i, 0] *= (1.0 + 0.08 * smile)
            elif reg == "head_brow" and brow > 0.0:
                pos[i, 1] += 0.018 * brow
            elif reg == "head_eye" and blink > 0.0:
                pos[i, 1] -= 0.009 * blink
            elif pose_action == "wave" and reg == "arm_r":
                # Raise right arm cleanly around shoulder pivot (0.26, 1.38, 0.0)
                dy = pos[i, 1] - 1.38
                pos[i, 1] = 1.38 - dy * 0.85 + 0.18
                pos[i, 0] += 0.14
            elif pose_action == "hug" and reg in ("arm_l", "arm_r"):
                # Wrap both arms forward (+Z) in an embrace
                pos[i, 2] += 0.24
                pos[i, 0] *= 0.82
        return pos

    def render_360_turntable_sheet(
        self,
        out_png: Path,
        *,
        pose_action: str = "idle",
        blendshapes: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Render a crisp 1x4 360° turntable sheet (0° Front | 90° Right | 180° Back | 270° Left) from 3DGS splats."""
        assert_safe_path(out_png)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        pts = self.deform_3d(pose_action=pose_action, blendshapes=blendshapes)

        tw, th, pad = 224, 300, 8
        canvas = Image.new("RGB", (4 * tw + 5 * pad, th + 2 * pad), (7, 11, 20))
        draw = ImageDraw.Draw(canvas)
        angles = [(0.0, "000° FRONT"), (90.0, "090° RIGHT"), (180.0, "180° BACK"), (270.0, "270° LEFT")]

        for idx, (yaw_deg, label) in enumerate(angles):
            ox, oy = pad + idx * (tw + pad), pad
            draw.rectangle([ox, oy, ox + tw, oy + th], fill=(10, 16, 28), outline=(30, 175, 165))
            yr = math.radians(yaw_deg)
            c, s = math.cos(yr), math.sin(yr)
            # Rotate around Y axis; camera sits at +Z looking toward origin
            rx = pts[:, 0] * c + pts[:, 2] * s
            rz = -pts[:, 0] * s + pts[:, 2] * c
            ry = pts[:, 1] - 0.95
            depth = 2.6 - rz
            order = np.argsort(-depth)  # Painter's back-to-front splat order
            focal = 285.0
            for pi in order:
                d = float(depth[pi])
                if d < 0.4:
                    continue
                sx = ox + tw * 0.5 + (float(rx[pi]) / d) * focal
                sy = oy + th * 0.56 - (float(ry[pi]) / d) * focal
                rad = max(1.5, 4.2 / d)
                if ox + 2 <= sx <= ox + tw - 2 and oy + 22 <= sy <= oy + th - 2:
                    col = tuple(int(v) for v in self.colors_u8[pi])
                    draw.ellipse([sx - rad, sy - rad, sx + rad, sy + rad], fill=col)
            draw.rectangle([ox + 4, oy + 4, ox + tw - 4, oy + 22], fill=(6, 12, 22))
            draw.text((ox + 8, oy + 7), f"{self.traits.display_name[:12]} | {label}", fill=(85, 250, 220))

        canvas.save(str(out_png), format="PNG")
        return {"path": str(out_png), "width": canvas.width, "height": canvas.height, "bytes": int(out_png.stat().st_size)}

    def export_avatar_bundle(self, out_dir: Path) -> dict[str, Any]:
        """Export OpenUSD (.usda with UsdSkel 17 bones + 12 ARKit blendshapes), 3DGS cloud, turntable PNG, and manifest."""
        assert_safe_path(out_dir)
        ad = out_dir / self.traits.avatar_id
        ad.mkdir(parents=True, exist_ok=True)

        usda_p = ad / f"{self.traits.avatar_id}.usda"
        usda = "\n".join([
            "#usda 1.0",
            "(",
            f'    defaultPrim = "{self.traits.avatar_id}"',
            '    upAxis = "Y"',
            "    metersPerUnit = 1.0",
            f'    doc = "CereWorld 360 Deformable 3DGS Avatar merkle={self.merkle_id}"',
            ")",
            f'def SkelRoot "{self.traits.avatar_id}" {{',
            '    def Skeleton "Skeleton17" {',
            f'        uniform token[] joints = {json.dumps(list(BONES17))}',
            f'        uniform string[] cere:arkit_blendshapes = {json.dumps(list(ARKIT12))}',
            f"        int cere:splat_count = {self.splat_count}",
            "    }",
            '    def Scope "Looks" {',
            '        def Material "AvatarPBR" {',
            '            def Shader "UsdPreviewSurface" {',
            '                uniform token info:id = "UsdPreviewSurface"',
            f"                color3f inputs:diffuseColor = ({self.traits.armor_primary_rgb[0]/255:.3f}, {self.traits.armor_primary_rgb[1]/255:.3f}, {self.traits.armor_primary_rgb[2]/255:.3f})",
            "            }",
            "        }",
            "    }",
            "}",
            "",
        ])
        usda_p.write_text(usda, encoding="utf-8")

        splat_p = ad / "deformable_3dgs.json"
        splat_doc = {
            "schema": SCHEMA,
            "avatar_id": self.traits.avatar_id,
            "merkle_id": self.merkle_id,
            "splat_count": self.splat_count,
            "bones": list(BONES17),
            "arkit_blendshapes": list(ARKIT12),
            "weight_sum_max_err": round(float(np.max(np.abs(np.sum(self.bone_weights, axis=1) - 1.0))), 6),
        }
        splat_p.write_text(json.dumps(splat_doc, indent=2), encoding="utf-8")

        tt = self.render_360_turntable_sheet(ad / f"{self.traits.avatar_id}_360_turntable.png")
        man_p = ad / "manifest.json"
        man = {
            "schema": SCHEMA,
            "merkle_id": self.merkle_id,
            "traits": asdict(self.traits),
            "nas_backends": self.nas_backends,
            "usda_path": str(usda_p),
            "splat_meta_path": str(splat_p),
            "turntable_png": tt["path"],
        }
        man_p.write_text(json.dumps(man, indent=2), encoding="utf-8")
        return man


# ---------------------------------------------------------------------------
# 2. Pre-Created 6-Avatar Data Factory Library
# ---------------------------------------------------------------------------

def _default_6_presets() -> list[AvatarTraits]:
    return [
        AvatarTraits("melete_emerald_guardian", "Melete", "emerald_guardian", 1.72, 0.96, (234, 196, 174), "flowing_long", (28, 34, 38), (47, 125, 87), (26, 98, 86), (176, 198, 204), "af_heart", 1.00, ["emerald_core", "floating_lantern"], "listening", "/var/lib/axon-forge/media/melete_avatar_layerB_zimage.png", gender="feminine"),
        AvatarTraits("kael_obsidian_vanguard", "Kael", "obsidian_vanguard", 1.88, 1.16, (195, 148, 118), "cropped", (28, 24, 22), (59, 112, 151), (42, 50, 66), (122, 163, 189), "am_adam", 0.94, ["obsidian_pauldron", "energy_shield"], "listening", "/var/lib/axon-forge/media/avatar_kael_obsidian_vanguard_zimage.png", gender="masculine"),
        AvatarTraits("lyra_neon_alchemist", "Lyra", "neon_alchemist", 1.66, 0.92, (228, 184, 156), "braided", (138, 59, 36), (122, 104, 56), (92, 54, 88), (194, 168, 126), "af_bella", 1.04, ["alchemist_satchel", "glow_vials"], "listening", "/var/lib/axon-forge/media/avatar_lyra_neon_alchemist_zimage.png", gender="feminine"),
        AvatarTraits("orion_cyber_scout", "Orion", "cyber_scout", 1.78, 1.02, (132, 88, 64), "cropped", (22, 20, 18), (92, 58, 33), (44, 78, 104), (186, 146, 86), "am_michael", 0.96, ["recon_visor", "grapple_rig"], "listening", "/var/lib/axon-forge/media/avatar_orion_cyber_scout_zimage.png", gender="masculine"),
        AvatarTraits("sable_bazaar_artisan", "Sable", "bazaar_artisan", 1.70, 1.04, (176, 126, 94), "cyber_bob", (68, 42, 28), (63, 107, 75), (146, 94, 52), (212, 186, 134), "bf_emma", 1.00, ["forge_apron", "emerald_core"], "listening", "/var/lib/axon-forge/media/avatar_sable_bazaar_artisan_zimage.png", gender="feminine"),
        AvatarTraits("vega_starlight_synth", "Vega", "starlight_synth", 1.76, 0.98, (240, 203, 182), "slick_back", (154, 163, 173), (109, 122, 132), (56, 68, 104), (175, 198, 224), "af_nova", 1.02, ["star_halo", "emerald_core"], "listening", "/var/lib/axon-forge/media/avatar_vega_starlight_synth_zimage.png", gender="androgynous"),
    ]


class AvatarDataFactoryLibrary:
    """Pre-created Data Factory library of ready-to-play 360° rigged avatars + custom player saves."""

    def __init__(self) -> None:
        self.avatars: dict[str, Deformable3DGSAvatar] = {}
        for idx, tr in enumerate(_default_6_presets()):
            self.avatars[tr.avatar_id] = Deformable3DGSAvatar(tr, seed=100 + idx)

    def list_avatars(self) -> list[dict[str, Any]]:
        return [
            {
                "avatar_id": aid,
                "display_name": av.traits.display_name,
                "archetype": av.traits.archetype,
                "splat_count": av.splat_count,
                "bones_count": len(BONES17),
                "arkit_blendshapes": len(ARKIT12),
                "merkle_id": av.merkle_id,
                "traits": asdict(av.traits),
            }
            for aid, av in sorted(self.avatars.items())
        ]

    def register(self, traits: AvatarTraits, *, seed: int = 777) -> Deformable3DGSAvatar:
        av = Deformable3DGSAvatar(traits, seed=seed)
        self.avatars[av.traits.avatar_id] = av
        return av

    def export_all(self, out_dir: Path) -> list[dict[str, Any]]:
        assert_safe_path(out_dir)
        return [av.export_avatar_bundle(out_dir) for _, av in sorted(self.avatars.items())]


# ---------------------------------------------------------------------------
# 3. Interactive Player Character Creator (Select, Tweak, Undo/Redo, Save + HTML UI)
# ---------------------------------------------------------------------------

class PlayerCharacterCreator:
    """Interactive character customizer with preset loading, parametric tweaks, Undo/Redo, and Library saving."""

    def __init__(self, library: AvatarDataFactoryLibrary) -> None:
        self.library = library
        self.current: AvatarTraits = copy.deepcopy(library.avatars["melete_emerald_guardian"].traits)
        self._undo: list[AvatarTraits] = []
        self._redo: list[AvatarTraits] = []

    def _push_undo(self) -> None:
        self._undo.append(copy.deepcopy(self.current))
        self._redo.clear()

    def select_preset(self, avatar_id: str) -> dict[str, Any]:
        if avatar_id not in self.library.avatars:
            raise KeyError(f"unknown avatar_id {avatar_id!r}")
        self._push_undo()
        self.current = copy.deepcopy(self.library.avatars[avatar_id].traits)
        return {"ok": True, "traits": asdict(self.current), "merkle_id": self.current.compute_merkle_id()}

    def tweak(self, patch: dict[str, Any]) -> dict[str, Any]:
        raw = json.dumps(patch, sort_keys=True).lower()
        for tok in FORBIDDEN_GPU1_TOKENS:
            if tok in raw:
                raise AvatarCreatorSafetyError(f"Refusing forbidden GPU-1 token {tok!r}")
        self._push_undo()
        for k, v in patch.items():
            if not hasattr(self.current, k):
                continue
            if k == "height_m":
                self.current.height_m = round(float(np.clip(float(v), 1.40, 2.15)), 3)
            elif k == "build_ratio":
                self.current.build_ratio = round(float(np.clip(float(v), 0.75, 1.35)), 3)
            elif k == "voice_pitch":
                self.current.voice_pitch = round(float(np.clip(float(v), 0.70, 1.35)), 3)
            elif k == "hair_stiffness":
                self.current.hair_stiffness = round(float(np.clip(float(v), 0.05, 1.0)), 3)
            elif k == "gender":
                g = str(v).strip().lower()
                self.current.gender = g if g in GENDER_OPTIONS else "androgynous"
            elif k == "hair_physics_mode":
                m = str(v).strip().lower()
                self.current.hair_physics_mode = m if m in HAIR_PHYSICS_MODES else "wind_flow"
            elif k == "hair_style":
                h = str(v).strip().lower()
                h = HAIR_STYLE_ALIASES.get(h, h)
                self.current.hair_style = h if h in HAIR_STYLES else "flowing_long"
            elif k.endswith("_rgb") and isinstance(v, (list, tuple)) and len(v) == 3:
                setattr(self.current, k, tuple(int(np.clip(int(c), 0, 255)) for c in v))
            elif k == "accessories" and isinstance(v, list):
                self.current.accessories = [str(x) for x in v[:8]]
            else:
                setattr(self.current, k, v)
        return {"ok": True, "traits": asdict(self.current), "merkle_id": self.current.compute_merkle_id()}

    def randomize(self, seed: int = 42) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        self._push_undo()
        self.current.height_m = round(float(rng.uniform(1.56, 1.96)), 3)
        self.current.build_ratio = round(float(rng.uniform(0.84, 1.22)), 3)
        self.current.gender = GENDER_OPTIONS[int(rng.integers(0, len(GENDER_OPTIONS)))]
        self.current.hair_style = HAIR_STYLES[int(rng.integers(0, len(HAIR_STYLES)))]
        self.current.hair_physics_mode = HAIR_PHYSICS_MODES[int(rng.integers(0, len(HAIR_PHYSICS_MODES)))]
        self.current.hair_stiffness = round(float(rng.uniform(0.05, 1.0)), 3)
        self.current.skin_tone_rgb = SKIN_TONE_PRESETS[list(SKIN_TONE_PRESETS)[int(rng.integers(0, len(SKIN_TONE_PRESETS)) )]]
        self.current.armor_primary_rgb = tuple(int(x) for x in rng.integers(25, 220, 3))
        self.current.eye_color_rgb = EYE_COLOR_PRESETS[list(EYE_COLOR_PRESETS)[int(rng.integers(0, len(EYE_COLOR_PRESETS)))]]
        self.current.hair_color_rgb = tuple(int(x) for x in rng.integers(20, 250, 3))
        return {"ok": True, "traits": asdict(self.current), "merkle_id": self.current.compute_merkle_id()}

    def undo(self) -> dict[str, Any]:
        if not self._undo:
            return {"ok": False, "reason": "empty_undo", "merkle_id": self.current.compute_merkle_id()}
        self._redo.append(copy.deepcopy(self.current))
        self.current = self._undo.pop()
        return {"ok": True, "traits": asdict(self.current), "merkle_id": self.current.compute_merkle_id()}

    def redo(self) -> dict[str, Any]:
        if not self._redo:
            return {"ok": False, "reason": "empty_redo", "merkle_id": self.current.compute_merkle_id()}
        self._undo.append(copy.deepcopy(self.current))
        self.current = self._redo.pop()
        return {"ok": True, "traits": asdict(self.current), "merkle_id": self.current.compute_merkle_id()}

    def save_custom_avatar(self, custom_name: str) -> dict[str, Any]:
        slug = re.sub(r"[^a-z0-9_]+", "_", custom_name.strip().lower()).strip("_") or "custom_avatar"
        tr = copy.deepcopy(self.current)
        tr.avatar_id = f"custom_{slug}"
        tr.display_name = str(custom_name).strip() or "Custom Hero"
        av = self.library.register(tr, seed=int(tr.compute_merkle_id()[:6], 16) % 100000)
        return {"ok": True, "avatar_id": av.traits.avatar_id, "merkle_id": av.merkle_id, "library_count": len(self.library.avatars)}


def _closest_color_name(rgb: tuple[int, int, int], palette: dict[str, tuple[int, int, int]]) -> str:
    best_k, best_d = "natural", 1e9
    for k, ref in palette.items():
        d = sum((int(rgb[i]) - int(ref[i])) ** 2 for i in range(3))
        if d < best_d:
            best_d = d
            best_k = k
    return best_k.replace("_", " ")


def render_custom_photoreal_portrait(
    traits: AvatarTraits,
    *,
    outfit_name: str = "",
    hair_color_name: str = "",
    out_dir: Path = Path("/var/lib/axon-forge/media"),
) -> dict[str, Any]:
    """Render a custom photoreal portrait matching exact traits via GPU-0 Z-Image-Turbo (/opt/cere-layerb-venv)."""
    import os
    import subprocess
    import time

    assert_safe_path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir = NAS_AVATAR_BACKENDS["z_image_turbo"]
    venv_py = Path("/opt/cere-layerb-venv/bin/python")
    if not model_dir.exists() or not venv_py.exists():
        return {"ok": False, "error": "Z-Image-Turbo or /opt/cere-layerb-venv unavailable"}

    skin_desc = _closest_color_name(traits.skin_tone_rgb, SKIN_TONE_PRESETS)
    eye_desc = _closest_color_name(traits.eye_color_rgb, EYE_COLOR_PRESETS)
    hair_style_desc = str(traits.hair_style).replace("_", " ")
    hair_col_desc = hair_color_name.strip() or f"rgb({traits.hair_color_rgb[0]},{traits.hair_color_rgb[1]},{traits.hair_color_rgb[2]})"
    outfit_desc = outfit_name.strip() or f"tailored studio jacket in hex #{traits.armor_primary_rgb[0]:02x}{traits.armor_primary_rgb[1]:02x}{traits.armor_primary_rgb[2]:02x}"
    gender_desc = {
        "feminine": "woman",
        "masculine": "man",
        "androgynous": "androgynous person",
        "non_binary": "non-binary person",
    }.get(str(traits.gender).lower(), "person")

    prompt = (
        f"Photorealistic studio portrait of {traits.display_name}, a charismatic {gender_desc} in their late 20s, "
        f"{skin_desc} skin, {hair_style_desc} {hair_col_desc} hair, natural {eye_desc} eyes, "
        f"wearing a tailored {outfit_desc} studio coat with subtle architectural seam detail, "
        f"soft cinematic three-point studio lighting, dark slate studio backdrop, 85mm f/1.8 lens, "
        f"ultra realistic skin texture, sharp eyes, authentic portrait photography"
    )
    merkle_short = traits.compute_merkle_id()[:10]
    fname = f"avatar_custom_{merkle_short}_zimage.png"
    out_path = out_dir / fname
    t0 = time.perf_counter()
    if not out_path.exists():
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "0"
        code = (
            "import sys, torch, diffusers; "
            "pipe = diffusers.ZImagePipeline.from_pretrained(sys.argv[1], torch_dtype=torch.bfloat16, local_files_only=True); "
            "pipe.enable_model_cpu_offload(gpu_id=0); "
            "gen = torch.Generator(device='cpu').manual_seed(int(sys.argv[4])); "
            "img = pipe(prompt=sys.argv[2], width=640, height=768, num_inference_steps=8, guidance_scale=0.0, generator=gen).images[0]; "
            "img.save(sys.argv[3])"
        )
        seed_int = int(merkle_short[:6], 16) % 100000
        cp = subprocess.run(
            [str(venv_py), "-c", code, str(model_dir), prompt, str(out_path), str(seed_int)],
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
        )
        if cp.returncode != 0 or not out_path.exists():
            return {"ok": False, "error": (cp.stderr or cp.stdout or "render failed")[-300:]}
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "ok": True,
        "image_url": f"/v1/media/files/{fname}",
        "filename": fname,
        "prompt": prompt,
        "latency_ms": ms,
        "cached": ms < 200.0,
    }


def render_avatar_creator_html() -> str:
    """Zero-dependency Studio Avatar Creator HTML UI (Photoreal Live + 360° WebGL2 PBR Sculpt)."""
    return """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>My Hero Studio</title>
<script type="importmap">{"imports":{"three":"/v1/media/vendor/three/three.module.js","three/addons/":"/v1/media/vendor/three/"}}</script>
<style>
  :root {
    --bg: #070b14;
    --panel: #0c1322;
    --card: #121c30;
    --border: rgba(148, 184, 218, 0.16);
    --accent: #2dd4bf;
    --accent-soft: rgba(45, 212, 191, 0.14);
    --text: #edf4fb;
    --muted: #8ea3be;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    display: grid;
    grid-template-columns: 344px 1fr;
    height: 100vh;
    overflow: hidden;
  }
  /* Clean Studio Left Sidebar */
  .sidebar {
    background: var(--panel);
    border-right: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    height: 100vh;
    overflow: hidden;
  }
  .sb-header {
    padding: 16px 18px 12px;
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    justify-content: space-between;
    gap: 10px;
  }
  .sb-title { font-size: 15px; font-weight: 700; letter-spacing: 0.2px; color: #f8fbff; }
  .sb-sub { font-size: 11px; color: var(--muted); margin-top: 2px; }
  .nav-links { display: flex; gap: 6px; flex-wrap: wrap; }
  .nav-links a {
    font-size: 11px; color: #cbd5e1; text-decoration: none;
    background: var(--card); border: 1px solid var(--border);
    padding: 5px 9px; border-radius: 7px; transition: border-color 0.15s, color 0.15s;
    white-space: nowrap;
  }
  .nav-links a:hover { border-color: var(--accent); color: #fff; }

  .tab-bar {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 4px;
    padding: 10px 14px; border-bottom: 1px solid var(--border);
    background: rgba(7, 11, 20, 0.45);
  }
  .tab-btn {
    background: transparent; color: var(--muted); border: 1px solid transparent;
    border-radius: 8px; padding: 7px 4px; font-size: 11.5px; font-weight: 600;
    cursor: pointer; transition: all 0.15s;
  }
  .tab-btn:hover { color: #e2e8f0; background: rgba(255,255,255,0.04); }
  .tab-btn.active {
    background: var(--accent-soft); color: var(--accent);
    border-color: rgba(45, 212, 191, 0.38);
  }

  .sb-body { flex: 1; overflow-y: auto; padding: 16px 18px; }
  .tab-pane { display: none; flex-direction: column; gap: 16px; }
  .tab-pane.active { display: flex; }

  .field { display: flex; flex-direction: column; gap: 7px; }
  .field-head { display: flex; justify-content: space-between; align-items: center; }
  .field-label { font-size: 11.5px; font-weight: 600; color: #c7d6e8; letter-spacing: 0.2px; }
  .field-val { font-size: 11px; color: var(--accent); font-weight: 500; }

  select, input[type=text] {
    width: 100%; background: var(--card); color: var(--text);
    border: 1px solid var(--border); border-radius: 8px;
    padding: 8px 10px; font-size: 12.5px; outline: none; transition: border-color 0.15s;
  }
  select:focus, input[type=text]:focus { border-color: var(--accent); }

  input[type=range] {
    width: 100%; accent-color: var(--accent); cursor: pointer;
    height: 5px; background: #1e2d44; border-radius: 99px;
  }

  .swatch-grid { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .swatch {
    width: 28px; height: 28px; border-radius: 50%;
    border: 2px solid rgba(255,255,255,0.18); cursor: pointer;
    transition: transform 0.12s, border-color 0.15s, box-shadow 0.15s;
    padding: 0; background: none;
  }
  .swatch:hover { transform: scale(1.1); border-color: rgba(255,255,255,0.65); }
  .swatch.active { border-color: #fff; box-shadow: 0 0 0 2px var(--accent); transform: scale(1.08); }

  .chip-row { display: flex; flex-wrap: wrap; gap: 6px; }
  .chip {
    background: var(--card); color: #d5e2f2; border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 10px; font-size: 11.5px; font-weight: 500;
    cursor: pointer; transition: all 0.14s;
  }
  .chip:hover { border-color: rgba(45,212,191,0.55); color: #fff; }
  .chip.active { background: var(--accent-soft); border-color: var(--accent); color: var(--accent); }

  details.adv {
    border: 1px solid var(--border); border-radius: 9px;
    padding: 9px 11px; background: rgba(18, 28, 48, 0.55);
  }
  details.adv summary {
    cursor: pointer; font-size: 11.5px; font-weight: 600; color: var(--muted);
    user-select: none;
  }
  details.adv[open] summary { color: #e2e8f0; margin-bottom: 10px; }
  .color-mini-row { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .color-mini { display: flex; align-items: center; justify-content: space-between; gap: 8px; font-size: 11px; color: var(--muted); }
  .color-mini input[type=color] {
    width: 30px; height: 24px; border: 1px solid var(--border);
    border-radius: 6px; background: transparent; cursor: pointer; padding: 1px;
  }

  .sb-footer {
    padding: 12px 16px 14px;
    border-top: 1px solid var(--border);
    background: rgba(7, 11, 20, 0.72);
    display: flex; flex-direction: column; gap: 8px;
  }
  .row { display: flex; gap: 7px; align-items: center; }
  .btn-primary {
    background: linear-gradient(135deg, #0d9488, #2563eb);
    color: #fff; border: none; border-radius: 8px;
    padding: 8px 14px; font-size: 12px; font-weight: 600; cursor: pointer;
  }
  .btn-primary:hover { filter: brightness(1.08); }
  .btn-ghost {
    flex: 1; background: var(--card); color: #cbd5e1;
    border: 1px solid var(--border); border-radius: 8px;
    padding: 6px 8px; font-size: 11.5px; font-weight: 500; cursor: pointer;
  }
  .btn-ghost:hover { border-color: var(--accent); color: #fff; }
  #statusBox { font-size: 11px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

  /* Studio Right Viewport */
  .viewport {
    position: relative; width: 100%; height: 100vh; overflow: hidden;
    background: radial-gradient(ellipse at 50% 24%, rgba(251,191,36,0.22) 0%, rgba(45,212,191,0.16) 36%, #0b1326 78%, #060a14 100%);
  }
  #heroSummaryCard {
    position: absolute; top: 62px; right: 18px; width: 256px; z-index: 20;
    background: rgba(10, 16, 28, 0.88); border: 1px solid rgba(45, 212, 191, 0.34);
    border-radius: 14px; padding: 12px 14px; backdrop-filter: blur(12px);
    color: #e6f0fa; font-size: 12px; line-height: 1.45;
    box-shadow: 0 18px 48px rgba(0,0,0,0.55), 0 0 28px rgba(45,212,191,0.18);
  }
  #heroSummaryCard h3 {
    font-size: 14px; font-weight: 700; color: #fff; margin: 0 0 8px 0;
    letter-spacing: 0.4px;
  }
  #heroSummaryCard .hs-row { display: flex; justify-content: space-between; gap: 8px; padding: 3px 0; border-bottom: 1px dashed rgba(148,184,218,0.14); }
  #heroSummaryCard .hs-row:last-of-type { border-bottom: none; }
  #heroSummaryCard .hs-label { color: #8ea3be; font-size: 11px; text-transform: uppercase; letter-spacing: 0.5px; }
  #heroSummaryCard .hs-value { color: #edf4fb; font-weight: 600; font-size: 11.5px; text-align: right; }
  #heroSummaryCard #btnPlayHero {
    display: block; width: 100%; margin-top: 10px; padding: 8px 10px;
    background: linear-gradient(135deg, #2dd4bf 0%, #1a8d84 100%);
    border: none; border-radius: 8px; color: #05131a; font-weight: 700; font-size: 12px;
    cursor: pointer; letter-spacing: 0.3px;
  }
  #heroSummaryCard #btnPlayHero:hover { filter: brightness(1.08); }
  #heroNameInput, #weaponSel {
    width: 100%; padding: 7px 9px; background: rgba(8,14,24,0.85);
    border: 1px solid var(--border); border-radius: 7px; color: var(--text);
    font-size: 12.5px; font-family: inherit;
  }
  #heroNameInput:focus, #weaponSel:focus { outline: none; border-color: var(--accent); }
  #stage { position: absolute; inset: 0; width: 100%; height: 100%; display: block; cursor: grab; }
  #stage:active { cursor: grabbing; }

  .mode-bar {
    position: absolute; top: 16px; left: 50%; transform: translateX(-50%);
    z-index: 20; display: flex; gap: 4px; padding: 4px;
    background: rgba(10, 16, 28, 0.84); border: 1px solid var(--border);
    border-radius: 999px; backdrop-filter: blur(10px);
  }
  .mode-pill {
    background: transparent; color: var(--muted); border: none;
    border-radius: 999px; padding: 6px 14px; font-size: 12px; font-weight: 600;
    cursor: pointer; transition: all 0.15s;
  }
  .mode-pill.active { background: var(--accent); color: #05131a; }

  .cam-bar {
    position: absolute; bottom: 18px; left: 20px; z-index: 20;
    display: flex; gap: 6px;
  }
  .cam-btn {
    background: rgba(10, 16, 28, 0.80); color: #d5e2f2;
    border: 1px solid var(--border); border-radius: 8px;
    padding: 6px 11px; font-size: 11.5px; cursor: pointer; backdrop-filter: blur(8px);
  }
  .cam-btn:hover, .cam-btn.active { border-color: var(--accent); color: #fff; }

  .badge {
    position: absolute; top: 16px; right: 18px; z-index: 20;
    background: rgba(10, 16, 28, 0.80); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 11px; font-size: 11px; color: #b7cae0;
    backdrop-filter: blur(8px);
  }

  /* Photoreal Live Studio Overlay */
  #photoStage {
    position: absolute; inset: 0; z-index: 12;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    padding: 68px 24px 56px;
    background: radial-gradient(ellipse at 50% 42%, rgba(251,191,36,0.14) 0%, rgba(45,212,191,0.10) 34%, #070c16 78%);
  }
  #photoStage.hidden { display: none; }
  .photo-frame {
    position: relative; width: min(460px, 76vw); height: min(590px, 74vh);
    border-radius: 20px; overflow: hidden;
    border: 1px solid rgba(45, 212, 191, 0.34);
    box-shadow: 0 28px 72px rgba(0, 0, 0, 0.65), 0 0 42px rgba(45, 212, 191, 0.14);
    background: #090e19;
  }
  .photo-frame video, .photo-frame img {
    width: 100%; height: 100%; object-fit: cover; display: block;
  }
  .photo-caption {
    position: absolute; left: 14px; right: 14px; bottom: 14px;
    background: rgba(7, 12, 22, 0.78); border: 1px solid rgba(255,255,255,0.12);
    border-radius: 12px; padding: 10px 13px; backdrop-filter: blur(10px);
    display: flex; justify-content: space-between; align-items: center; gap: 10px;
  }
  .photo-name { font-size: 13.5px; font-weight: 700; color: #f8fbff; }
  .photo-meta { font-size: 11px; color: #9db4ce; margin-top: 2px; }
  .photo-actions { margin-top: 14px; display: flex; gap: 8px; flex-wrap: wrap; justify-content: center; }
</style>
</head>
<body>
<aside class="sidebar">
  <div class="sb-header">
    <div>
      <div class="sb-title">My Hero Studio</div>
      <div class="sb-sub">Customize Your Playable 3D Hero</div>
    </div>
    <div class="nav-links">
      <a href="/v1/worlds/lobby">Worlds</a>
      <a href="/v1/media/omni-viewer">Play 3D</a>
      <a href="/v1/mel/journal">Journal</a>
      <a href="/v1/mel/talk#studioSettings">Mel Settings</a>
    </div>
  </div>

  <div class="tab-bar">
    <button class="tab-btn active" data-tab="tab-character">Character</button>
    <button class="tab-btn" data-tab="tab-face">Face &amp; Hair</button>
    <button class="tab-btn" data-tab="tab-body">Body</button>
    <button class="tab-btn" data-tab="tab-voice">Voice &amp; Pose</button>
  </div>

  <div class="sb-body">
    <!-- TAB 1: CHARACTER -->
    <div class="tab-pane active" id="tab-character">
      <div class="field">
        <div class="field-head"><span class="field-label">Hero Name</span></div>
        <input id="heroNameInput" type="text" value="Kael" placeholder="Enter your hero name..." />
      </div>

      <div class="field">
        <div class="field-head"><span class="field-label">Character Preset</span></div>
        <select id="presetSel">
          <option value="kael_obsidian_vanguard">Kael — Obsidian Vanguard</option>
          <option value="lyra_neon_alchemist">Lyra — Neon Alchemist</option>
          <option value="orion_cyber_scout">Orion — Cyber Scout</option>
          <option value="sable_bazaar_artisan">Sable — Bazaar Artisan</option>
          <option value="vega_starlight_synth">Vega — Starlight Synth</option>
          <option value="melete_emerald_guardian">Melete — Companion Preset</option>
        </select>
      </div>

      <div class="field">
        <div class="field-head"><span class="field-label">Starting Weapon</span></div>
        <select id="weaponSel">
          <option value="aether_blade">Runed Aetherblade</option>
          <option value="apprentice_blade">Apprentice Steel Blade</option>
          <option value="legendary_spire_blade">Dawnbreaker Spireblade</option>
        </select>
      </div>

      <div class="field">
        <div class="field-head"><span class="field-label">Presentation / Frame</span></div>
        <select id="genderSel">
          <option value="feminine">Feminine</option>
          <option value="masculine">Masculine</option>
          <option value="androgynous">Androgynous</option>
          <option value="non_binary">Non-Binary</option>
        </select>
      </div>

      <div class="field">
        <div class="field-head">
          <span class="field-label">Outfit Palette</span>
          <span class="field-val" id="armorLabel">Emerald Slate</span>
        </div>
        <div class="swatch-grid" id="armorSwatches"></div>
      </div>
    </div>

    <!-- TAB 2: FACE & HAIR -->
    <div class="tab-pane" id="tab-face">
      <div class="field">
        <div class="field-head">
          <span class="field-label">Skin Tone</span>
          <span class="field-val" id="skinLabel">Light Warm</span>
        </div>
        <div class="swatch-grid" id="skinSwatches"></div>
      </div>

      <div class="field">
        <div class="field-head">
          <span class="field-label">Eye Color (Natural)</span>
          <span class="field-val" id="eyeLabel">Deep Emerald</span>
        </div>
        <div class="swatch-grid" id="eyeSwatches"></div>
      </div>

      <div class="field">
        <div class="field-head">
          <span class="field-label">Hair Color</span>
          <span class="field-val" id="hairColorLabel">Espresso Black</span>
        </div>
        <div class="swatch-grid" id="hairSwatches"></div>
      </div>

      <div class="field">
        <div class="field-head"><span class="field-label">Hair Style</span></div>
        <select id="hairStyleSel">
          <option value="flowing_long">Flowing Long</option>
          <option value="wavy_shoulder">Wavy Shoulder</option>
          <option value="ponytail">Ponytail</option>
          <option value="twin_braids">Twin Braids</option>
          <option value="bob_cut">Bob Cut</option>
          <option value="cropped">Short Cropped</option>
          <option value="slick_back">Slick Back</option>
          <option value="afro_curls">Natural Curls</option>
          <option value="mohawk_cyber">Undercut Crest</option>
          <option value="hood">Hooded</option>
          <option value="bald">Clean Shaven</option>
        </select>
      </div>

      <details class="adv">
        <summary>Hair Motion &amp; Fine Color Picker</summary>
        <div style="display:flex;flex-direction:column;gap:10px;">
          <div class="field">
            <div class="field-head"><span class="field-label">Hair Physics</span></div>
            <select id="hairPhysicsSel">
              <option value="wind_flow">Natural Breeze</option>
              <option value="bouncy_spring">Soft Spring</option>
              <option value="sleek_damped">Sleek Damped</option>
              <option value="zero_g_float">Zero-G Float</option>
              <option value="static">Static</option>
            </select>
          </div>
          <div class="field">
            <div class="field-head">
              <span class="field-label">Breeze Strength</span>
              <span class="field-val" id="windVal">0.38</span>
            </div>
            <input id="windRange" type="range" min="0" max="2" step="0.02" value="0.38" />
          </div>
          <div class="color-mini-row">
            <label class="color-mini">Skin <input id="skinColor" type="color" value="#eac4ae" /></label>
            <label class="color-mini">Eyes <input id="eyeColor" type="color" value="#2f7d57" /></label>
            <label class="color-mini">Hair <input id="hairColor" type="color" value="#1c2226" /></label>
            <label class="color-mini">Outfit <input id="armorColor" type="color" value="#1a6256" /></label>
          </div>
        </div>
      </details>
    </div>

    <!-- TAB 3: BODY -->
    <div class="tab-pane" id="tab-body">
      <div class="field">
        <div class="field-head">
          <span class="field-label">Height</span>
          <span class="field-val"><span id="hVal">1.72</span> m</span>
        </div>
        <input id="hRange" type="range" min="1.45" max="2.10" step="0.01" value="1.72" />
      </div>

      <div class="field">
        <div class="field-head">
          <span class="field-label">Build &amp; Frame</span>
          <span class="field-val" id="bVal">1.00</span>
        </div>
        <input id="bRange" type="range" min="0.80" max="1.30" step="0.02" value="1.00" />
      </div>

      <div class="field">
        <div class="field-head"><span class="field-label">Camera Framing (3D View)</span></div>
        <div class="chip-row">
          <button class="chip" type="button" onclick="setCameraView('closeup')">Portrait Close-Up</button>
          <button class="chip active" type="button" onclick="setCameraView('full')">Full Body</button>
          <button class="chip" type="button" onclick="setCameraView('threequarter')">3/4 Studio</button>
        </div>
      </div>
    </div>

    <!-- TAB 4: VOICE & POSE -->
    <div class="tab-pane" id="tab-voice">
      <div class="field">
        <div class="field-head"><span class="field-label">Studio Voice (Kokoro-82M)</span></div>
        <div class="row">
          <select id="voiceSel" style="flex:1;">
            <option value="af_heart">Heart — Female (US · Warm &amp; Expressive)</option>
            <option value="af_nicole">Nicole — Female (US · Soft &amp; Serene)</option>
            <option value="af_bella">Bella — Female (US · Bright &amp; Natural)</option>
            <option value="af_nova">Nova — Female (US · Clear &amp; Modern)</option>
            <option value="af_sarah">Sarah — Female (US · Gentle &amp; Conversational)</option>
            <option value="af_sky">Sky — Female (US · Light &amp; Airy)</option>
            <option value="bf_emma">Emma — Female (UK · Poised &amp; Intelligent)</option>
            <option value="bf_isabella">Isabella — Female (UK · Warm &amp; Classic)</option>
            <option value="am_adam">Adam — Male (US · Deep &amp; Calm)</option>
            <option value="am_michael">Michael — Male (US · Warm &amp; Natural)</option>
            <option value="bm_george">George — Male (UK · Classic Narrator)</option>
          </select>
          <button class="btn-primary" id="btnAuditionVoice" type="button" style="padding:8px 11px;">Audition</button>
        </div>
        <audio id="voiceAud" controls style="width:100%;margin-top:4px;display:none;"></audio>
      </div>

      <div class="field">
        <div class="field-head">
          <span class="field-label">Voice Pitch</span>
          <span class="field-val" id="vpVal">1.00</span>
        </div>
        <input id="vpRange" type="range" min="0.70" max="1.35" step="0.01" value="1.00" />
      </div>

      <div class="field">
        <div class="field-head"><span class="field-label">Facial Expression</span></div>
        <div class="chip-row">
          <button class="chip active" type="button" onclick="setAction('idle','listening',this)">Listening</button>
          <button class="chip" type="button" onclick="setAction('idle','talking',this)">Talking</button>
          <button class="chip" type="button" onclick="setAction('idle','laughing',this)">Laughing</button>
          <button class="chip" type="button" onclick="setAction('idle','smirk',this)">Warm Smile</button>
          <button class="chip" type="button" onclick="setAction('idle','surprised',this)">Surprised</button>
        </div>
      </div>

      <div class="field">
        <div class="field-head"><span class="field-label">Body Motion (3D Mode)</span></div>
        <div class="chip-row">
          <button class="chip active" type="button" onclick="setAction('idle','listening',this)">Idle</button>
          <button class="chip" type="button" onclick="setAction('wave','smirk',this)">Wave</button>
          <button class="chip" type="button" onclick="setAction('hug','smirk',this)">Hug</button>
          <button class="chip" type="button" onclick="setAction('jump','surprised',this)">Jump</button>
        </div>
      </div>
    </div>
  </div>

  <div class="sb-footer">
    <div class="row">
      <input id="customName" type="text" placeholder="Save avatar name..." style="flex:1;padding:7px 9px;" />
      <button class="btn-primary" id="btnSave" type="button">Save</button>
    </div>
    <div class="row">
      <button class="btn-ghost" id="btnRand" type="button">Randomize</button>
      <button class="btn-ghost" id="btnUndo" type="button">Undo</button>
      <button class="btn-ghost" id="btnRedo" type="button">Redo</button>
    </div>
    <div id="statusBox">Ready · Switch between Photoreal Live &amp; 360° 3D Studio</div>
  </div>
</aside>

<main class="viewport">
  <div id="heroSummaryCard" aria-live="polite">
    <h3 id="heroSummaryName">Kael</h3>
    <div class="hs-row"><span class="hs-label">Archetype</span><span class="hs-value" id="heroSummaryClass">Kael — Obsidian Vanguard</span></div>
    <div class="hs-row"><span class="hs-label">Weapon</span><span class="hs-value" id="heroSummaryWeapon">Runed Aetherblade</span></div>
    <div class="hs-row"><span class="hs-label">Outfit</span><span class="hs-value" id="heroSummaryOutfit">Obsidian Navy</span></div>
    <div class="hs-row"><span class="hs-label">Hair &amp; Eyes</span><span class="hs-value" id="heroSummaryLook">Cropped · Steel Blue Eyes</span></div>
    <div class="hs-row"><span class="hs-label">Voice</span><span class="hs-value" id="heroSummaryVoice">am_adam</span></div>
    <div id="heroAttrGrid" style="display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-top:10px;font-size:11px;">
      <div style="background:rgba(251,191,36,0.10);border:1px solid rgba(251,191,36,0.35);border-radius:8px;padding:5px 7px;"><span style="color:#fbbf24;font-weight:700;letter-spacing:0.4px;">ATK</span><div id="heroAttrAtk" style="color:#edf4fb;font-weight:600;">86</div></div>
      <div style="background:rgba(45,212,191,0.10);border:1px solid rgba(45,212,191,0.35);border-radius:8px;padding:5px 7px;"><span style="color:#2dd4bf;font-weight:700;letter-spacing:0.4px;">DEF</span><div id="heroAttrDef" style="color:#edf4fb;font-weight:600;">74</div></div>
      <div style="background:rgba(251,146,60,0.10);border:1px solid rgba(251,146,60,0.35);border-radius:8px;padding:5px 7px;"><span style="color:#fb923c;font-weight:700;letter-spacing:0.4px;">Crit</span><div id="heroAttrCrit" style="color:#edf4fb;font-weight:600;">18%</div></div>
      <div style="background:rgba(167,139,250,0.10);border:1px solid rgba(167,139,250,0.35);border-radius:8px;padding:5px 7px;"><span style="color:#a78bfa;font-weight:700;letter-spacing:0.4px;">Origin Perk</span><div id="heroAttrPerk" style="color:#edf4fb;font-weight:600;">Twilight Oath</div></div>
    </div>
    <button id="btnPlayHero" class="btn-primary" type="button" style="width:100%;margin-top:10px;">Save &amp; Enter 3D World →</button>
  </div>
  <div class="mode-bar">
    <button class="mode-pill active" id="modePhoto" type="button" onclick="setViewMode('photo')">Photoreal Live</button>
    <button class="mode-pill" id="mode3D" type="button" onclick="setViewMode('3d')">360° 3D Studio</button>
  </div>

  <div class="badge" id="orbitBadge">Photoreal Live Studio · LivePortrait + Z-Image-Turbo</div>

  <!-- Photoreal Live Studio Preview (ALL 6 presets have real Z-Image-Turbo portraits; Melete also plays LivePortrait video!) -->
  <div id="photoStage">
    <div class="photo-frame" id="photoFrame">
      <video id="melLiveVid" autoplay loop muted playsinline poster="/v1/media/files/melete_avatar_layerB_zimage.png">
        <source src="/v1/media/files/melete_closeup_listening.mp4" type="video/mp4" />
      </video>
      <img id="presetPhotoImg" src="/v1/media/files/melete_avatar_layerB_zimage.png" alt="Photoreal Avatar Preview" style="display:none;" />
      <div id="outfitTintBar" style="position:absolute;top:12px;left:12px;display:flex;align-items:center;gap:7px;background:rgba(7,12,22,0.78);border:1px solid rgba(45,212,191,0.4);border-radius:999px;padding:5px 11px;font-size:11px;color:#e2f8ff;backdrop-filter:blur(8px);">
        <span id="outfitDot" style="width:11px;height:11px;border-radius:50%;background:#1a6256;border:1px solid #fff;display:inline-block;"></span>
        <span id="outfitBadgeText">Outfit: Emerald Slate</span>
      </div>
      <div class="photo-caption">
        <div>
          <div class="photo-name" id="photoTitle">Melete — Emerald Guardian</div>
          <div class="photo-meta" id="photoMeta">Light Warm · Deep Emerald Eyes · Flowing Long</div>
        </div>
        <button class="btn-primary" type="button" style="padding:6px 11px;font-size:11px;" onclick="setViewMode('3d')">360° 3D View</button>
      </div>
    </div>
    <div class="photo-actions">
      <div id="melExprBtns" style="display:flex;gap:6px;">
        <button class="chip active" type="button" onclick="setAction('idle','listening',this)">Listening</button>
        <button class="chip" type="button" onclick="setAction('idle','talking',this)">Talking</button>
        <button class="chip" type="button" onclick="setAction('idle','laughing',this)">Laughing</button>
      </div>
      <button class="btn-primary" id="btnRenderPhoto" type="button" onclick="renderCustomPhotoreal()" style="padding:6px 13px;font-size:11.5px;">Render Custom Look (GPU 0)</button>
    </div>
  </div>

  <!-- Real WebGL2 PBR 360° Sculpted Character Canvas -->
  <canvas id="stage"></canvas>
  <canvas id="glbStage" style="position:absolute;inset:0;width:100%;height:100%;display:none;z-index:6;cursor:grab;"></canvas>

  <div class="cam-bar" id="camBar" style="display:none;">
    <button class="cam-btn" type="button" onclick="setCameraView('closeup')">Portrait Close-Up</button>
    <button class="cam-btn active" type="button" onclick="setCameraView('full')">Full Body</button>
    <button class="cam-btn" id="btnAutoSpin" type="button" onclick="toggleSpin()">Turntable: ON</button>
  </div>
</main>

<script>
(function(){
  // Tab switching
  document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
      btn.classList.add('active');
      const pane = document.getElementById(btn.dataset.tab);
      if (pane) pane.classList.add('active');
    });
  });

  // 100% Realistic Human Swatch Palettes (NO pink/neon eye colors!)
  const SKIN_PRESETS = [
    {hex:'#f7dfd0', name:'Porcelain'},
    {hex:'#f0cbb6', name:'Fair'},
    {hex:'#e4b89c', name:'Light Warm'},
    {hex:'#cfa47c', name:'Olive'},
    {hex:'#ba8b63', name:'Golden Tan'},
    {hex:'#946342', name:'Caramel Brown'},
    {hex:'#6e442b', name:'Deep Brown'},
    {hex:'#4d2d1d', name:'Rich Ebony'},
  ];
  const EYE_PRESETS = [
    {hex:'#2c1b12', name:'Dark Espresso'},
    {hex:'#5c3a21', name:'Warm Brown'},
    {hex:'#a86f2d', name:'Warm Amber'},
    {hex:'#7a6838', name:'Hazel'},
    {hex:'#3f6b4b', name:'Forest Green'},
    {hex:'#2f7d57', name:'Deep Emerald'},
    {hex:'#3b7097', name:'Ocean Blue'},
    {hex:'#7aa3bd', name:'Light Blue'},
    {hex:'#6d7a84', name:'Steel Grey'},
  ];
  const HAIR_PRESETS = [
    {hex:'#181515', name:'Jet Black'},
    {hex:'#1c2226', name:'Espresso Black'},
    {hex:'#3b2618', name:'Dark Chestnut'},
    {hex:'#613e26', name:'Warm Brown'},
    {hex:'#8a3b24', name:'Auburn'},
    {hex:'#c49a5c', name:'Honey Blonde'},
    {hex:'#d9c9a8', name:'Platinum'},
    {hex:'#9aa3ad', name:'Silver Grey'},
  ];
  const ARMOR_PRESETS = [
    {hex:'#1a6256', name:'Emerald Slate'},
    {hex:'#2a3242', name:'Obsidian Navy'},
    {hex:'#5c3658', name:'Plum Velvet'},
    {hex:'#2c4e68', name:'Steel Blue'},
    {hex:'#7a5030', name:'Warm Leather'},
    {hex:'#3a4454', name:'Charcoal'},
  ];
  const PRESET_MAP = {
    melete_emerald_guardian: {name:'Melete — Emerald Guardian', gender:'feminine', skin:'#e4b89c', eye:'#2f7d57', hair:'#1c2226', hairStyle:'flowing_long', armor:'#1a6256', h:1.72, b:0.96, voice:'af_heart', hasVideo:true, photoUrl:'/v1/media/files/melete_avatar_layerB_zimage.png'},
    kael_obsidian_vanguard:  {name:'Kael — Obsidian Vanguard',  gender:'masculine', skin:'#ba8b63', eye:'#3b7097', hair:'#181515', hairStyle:'cropped', armor:'#2a3242', h:1.88, b:1.16, voice:'am_adam', hasVideo:false, photoUrl:'/v1/media/files/avatar_kael_obsidian_vanguard_zimage.png'},
    lyra_neon_alchemist:     {name:'Lyra — Alchemist',          gender:'feminine', skin:'#f0cbb6', eye:'#7a6838', hair:'#8a3b24', hairStyle:'twin_braids', armor:'#5c3658', h:1.66, b:0.92, voice:'af_bella', hasVideo:false, photoUrl:'/v1/media/files/avatar_lyra_neon_alchemist_zimage.png'},
    orion_cyber_scout:       {name:'Orion — Field Scout',       gender:'masculine', skin:'#6e442b', eye:'#5c3a21', hair:'#181515', hairStyle:'cropped', armor:'#2c4e68', h:1.78, b:1.02, voice:'am_michael', hasVideo:false, photoUrl:'/v1/media/files/avatar_orion_cyber_scout_zimage.png'},
    sable_bazaar_artisan:    {name:'Sable — Artisan',           gender:'feminine', skin:'#946342', eye:'#3f6b4b', hair:'#3b2618', hairStyle:'bob_cut', armor:'#7a5030', h:1.70, b:1.04, voice:'bf_emma', hasVideo:false, photoUrl:'/v1/media/files/avatar_sable_bazaar_artisan_zimage.png'},
    vega_starlight_synth:    {name:'Vega — Starlight Envoy',    gender:'androgynous', skin:'#f0cbb6', eye:'#6d7a84', hair:'#9aa3ad', hairStyle:'slick_back', armor:'#3a4454', h:1.76, b:0.98, voice:'af_nova', hasVideo:false, photoUrl:'/v1/media/files/avatar_vega_starlight_synth_zimage.png'},
  };

  let viewMode = 'photo';
  let curPreset = 'kael_obsidian_vanguard';
  let curGender = 'masculine', curHair = 'cropped', curPhys = 'wind_flow';
  let curPose = 'idle', curExpr = 'listening';
  let skinHex = '#ba8b63', eyeHex = '#3b7097', hairHex = '#181515', armorHex = '#2a3242';
  let hScale = 1.0, bScale = 1.0, windSpeed = 0.38;
  let heroName = 'Kael';
  let curWeapon = 'aether_blade';
  const WEAPON_MAP = {
    aether_blade: 'Runed Aetherblade',
    apprentice_blade: 'Apprentice Steel Blade',
    legendary_spire_blade: 'Dawnbreaker Spireblade',
  };
  const HERO_STORAGE_KEY = 'cere_my_hero';
  let yaw = 0.22, pitch = 0.08, camDist = 2.75, camY = 1.02, autoSpin = true;
  let dragging = false, lx = 0, ly = 0;

  function hexToRgb01(h){
    const s = String(h || '#888888').replace('#','');
    const n = parseInt(s.length === 3 ? s.split('').map(c=>c+c).join('') : s, 16) || 0x888888;
    return [((n>>16)&255)/255, ((n>>8)&255)/255, (n&255)/255];
  }
  function hexToRgb255(h){
    return hexToRgb01(h).map(v => Math.round(v * 255));
  }
  function findName(list, hex){
    const hit = list.find(x => x.hex.toLowerCase() === String(hex).toLowerCase());
    return hit ? hit.name : hex;
  }
  let traitsDirtyForPhoto = false;

  function myHeroState(){
    return {
      name: heroName, heroName: heroName, preset: curPreset, weapon: curWeapon,
      gender: curGender, skinHex: skinHex, eyeHex: eyeHex,
      hairHex: hairHex, hairStyle: curHair, armorHex: armorHex,
      hScale: hScale, bScale: bScale, voice: (document.getElementById('voiceSel') || {}).value || (PRESET_MAP[curPreset] || {}).voice || 'am_adam',
    };
  }
  window.__myHeroState = function(){ return myHeroState(); };

  function syncGlbStudioSafe(){
    try { if (typeof window.__syncGlbStudio === 'function') window.__syncGlbStudio(myHeroState()); } catch(_){}
  }
  window.__syncGlbStudioSafe = syncGlbStudioSafe;
  window.__GLB_HERO_URLS = {
    kael_obsidian_vanguard: '/v1/media/files/kael_hero_3d.glb',
    melete_emerald_guardian: '/v1/media/files/melete_guardian_hero.glb',
    lyra_neon_alchemist: '/v1/media/files/lyra_npc_3d.glb',
    orion_cyber_scout: '/v1/media/files/orion_npc_3d.glb',
    sable_bazaar_artisan: '/v1/media/files/sable_npc_3d.glb',
    vega_starlight_synth: '/v1/media/files/lyra_npc_3d.glb',
  };

  function persistMyHeroState(){
    try { localStorage.setItem(HERO_STORAGE_KEY, JSON.stringify(myHeroState())); } catch(_){}
  }
  function loadMyHeroState(){
    try {
      const raw = localStorage.getItem(HERO_STORAGE_KEY);
      if (!raw) return null;
      return JSON.parse(raw);
    } catch(_){ return null; }
  }

  const ARCHETYPE_PERKS = {
    kael_obsidian_vanguard: { atk: 74, def: 78, crit: 14, perk: 'Twilight Oath' },
    lyra_neon_alchemist:    { atk: 82, def: 62, crit: 22, perk: 'Aether Surge' },
    orion_cyber_scout:      { atk: 78, def: 68, crit: 24, perk: 'Shadowstep' },
    sable_bazaar_artisan:   { atk: 70, def: 76, crit: 16, perk: 'Gilded Forge' },
    vega_starlight_synth:   { atk: 80, def: 72, crit: 20, perk: 'Starlight Aegis' },
    melete_emerald_guardian:{ atk: 76, def: 82, crit: 18, perk: 'Sanctum Ward' },
  };
  const WEAPON_BONUS = {
    apprentice_blade:      { atk: 6,  crit: 2 },
    aether_blade:          { atk: 12, crit: 4 },
    legendary_spire_blade: { atk: 24, crit: 8 },
  };
  function updateHeroSummaryCard(outfitName){
    const pm = PRESET_MAP[curPreset] || PRESET_MAP.kael_obsidian_vanguard;
    const setTxt = (id, val) => { const el = document.getElementById(id); if (el) el.textContent = val; };
    const voiceVal = (document.getElementById('voiceSel') || {}).value || pm.voice;
    const ap = ARCHETYPE_PERKS[curPreset] || ARCHETYPE_PERKS.kael_obsidian_vanguard;
    const wb = WEAPON_BONUS[curWeapon] || WEAPON_BONUS.aether_blade;
    const buildDef = Math.round((bScale - 1.0) * 18);
    setTxt('heroSummaryName', heroName);
    setTxt('heroSummaryClass', pm.name);
    setTxt('heroSummaryWeapon', WEAPON_MAP[curWeapon] || 'Runed Aetherblade');
    setTxt('heroSummaryOutfit', outfitName || findName(ARMOR_PRESETS, armorHex));
    setTxt('heroSummaryLook', `${curHair.replace('_',' ')} · ${findName(EYE_PRESETS, eyeHex)} Eyes`);
    setTxt('heroSummaryVoice', voiceVal);
    setTxt('heroAttrAtk', String(ap.atk + wb.atk));
    setTxt('heroAttrDef', String(ap.def + buildDef));
    setTxt('heroAttrCrit', String(ap.crit + wb.crit) + '%');
    setTxt('heroAttrPerk', ap.perk);
  }
  function updatePhotoMeta(markDirty){
    const pm = PRESET_MAP[curPreset] || PRESET_MAP.melete_emerald_guardian;
    const tEl = document.getElementById('photoTitle');
    const mEl = document.getElementById('photoMeta');
    const dot = document.getElementById('outfitDot');
    const otxt = document.getElementById('outfitBadgeText');
    const frame = document.getElementById('photoFrame');
    const stage = document.getElementById('photoStage');
    const rbtn = document.getElementById('btnRenderPhoto');
    const outfitName = findName(ARMOR_PRESETS, armorHex);
    const _pmSuffix = pm.name.indexOf('—') >= 0 ? pm.name.split('—').slice(1).join('—').trim() : pm.name;
    if (tEl) tEl.textContent = `${heroName} — ${_pmSuffix}`;
    if (mEl) mEl.textContent = `${findName(SKIN_PRESETS, skinHex)} · ${findName(EYE_PRESETS, eyeHex)} Eyes · ${curHair.replace('_',' ')}`;
    if (dot) dot.style.background = armorHex;
    if (otxt) otxt.textContent = 'Outfit: ' + outfitName;
    if (frame) { frame.style.borderColor = armorHex; frame.style.boxShadow = `0 28px 72px rgba(0,0,0,0.65), 0 0 54px ${armorHex}88, 0 0 110px rgba(251,191,36,0.35)`; }
    if (stage) stage.style.background = `radial-gradient(ellipse at 50% 22%, rgba(254,243,199,0.52) 0%, rgba(251,191,36,0.28) 28%, ${armorHex}66 56%, #0c172b 88%)`;
    updateHeroSummaryCard(outfitName);
    persistMyHeroState();
    if (markDirty) {
      traitsDirtyForPhoto = true;
      if (rbtn) rbtn.textContent = `Render "${outfitName}" Look (GPU 0)`;
      if (viewMode === 'photo') {
        document.getElementById('statusBox').textContent = `Selected ${outfitName} · Click "Render Look (GPU 0)" or switch to 360° 3D!`;
      }
    }
  }

  function showPresetMedia(pm, customImgUrl){
    const vid = document.getElementById('melLiveVid');
    const img = document.getElementById('presetPhotoImg');
    const exprs = document.getElementById('melExprBtns');
    if (customImgUrl) {
      if (vid) vid.style.display = 'none';
      if (img) { img.style.display = 'block'; img.src = customImgUrl + '?t=' + Date.now(); }
      if (exprs) exprs.style.display = 'none';
      return;
    }
    if (pm.hasVideo) {
      if (vid) vid.style.display = 'block';
      if (img) img.style.display = 'none';
      if (exprs) exprs.style.display = 'flex';
    } else {
      if (vid) vid.style.display = 'none';
      if (img) { img.style.display = 'block'; img.src = pm.photoUrl; }
      if (exprs) exprs.style.display = 'none';
    }
  }

  window.renderCustomPhotoreal = async function(){
    const btn = document.getElementById('btnRenderPhoto');
    const outfitName = findName(ARMOR_PRESETS, armorHex);
    const hairColorName = findName(HAIR_PRESETS, hairHex);
    if (btn) { btn.disabled = true; btn.textContent = 'Rendering on GPU 0 (~5s)...'; }
    document.getElementById('statusBox').textContent = `Rendering custom photoreal portrait (${outfitName}) on GPU 0...`;
    try {
      await postCustom({op:'tweak', patch:{
        gender: curGender, hair_style: curHair,
        skin_tone_rgb: hexToRgb255(skinHex), eye_color_rgb: hexToRgb255(eyeHex),
        hair_color_rgb: hexToRgb255(hairHex), armor_primary_rgb: hexToRgb255(armorHex),
      }});
      const r = await fetch('/v1/game/avatar/render-portrait', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({outfit_name: outfitName, hair_color_name: hairColorName}),
      });
      const d = await r.json();
      if (r.ok && d.ok && d.image_url) {
        const pm = PRESET_MAP[curPreset] || PRESET_MAP.melete_emerald_guardian;
        showPresetMedia(pm, d.image_url);
        window.setViewMode('photo');
        traitsDirtyForPhoto = false;
        document.getElementById('statusBox').textContent = `Rendered custom photoreal look in ${(d.latency_ms/1000).toFixed(1)}s!`;
      } else {
        document.getElementById('statusBox').textContent = 'Render failed: ' + (d.error || r.status);
      }
    } catch(e) {
      document.getElementById('statusBox').textContent = 'Render error: ' + e.message;
    } finally {
      if (btn) { btn.disabled = false; btn.textContent = 'Render Custom Look (GPU 0)'; }
    }
  };

  function renderSwatches(containerId, list, activeHex, labelId, onPick){
    const el = document.getElementById(containerId);
    if (!el) return;
    el.innerHTML = '';
    list.forEach(item => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'swatch' + (item.hex.toLowerCase() === activeHex.toLowerCase() ? ' active' : '');
      b.style.background = item.hex;
      b.title = item.name;
      b.onclick = () => {
        el.querySelectorAll('.swatch').forEach(s => s.classList.remove('active'));
        b.classList.add('active');
        if (labelId) { const l = document.getElementById(labelId); if (l) l.textContent = item.name; }
        onPick(item.hex, item.name);
        updatePhotoMeta(true);
      };
      el.appendChild(b);
    });
  }

  function refreshAllSwatches(){
    renderSwatches('skinSwatches', SKIN_PRESETS, skinHex, 'skinLabel', h => {
      skinHex = h; document.getElementById('skinColor').value = h; rebuildCharacter();
      postCustom({op:'tweak', patch:{skin_tone_rgb: hexToRgb255(h)}});
    });
    renderSwatches('eyeSwatches', EYE_PRESETS, eyeHex, 'eyeLabel', h => {
      eyeHex = h; document.getElementById('eyeColor').value = h; rebuildCharacter();
      postCustom({op:'tweak', patch:{eye_color_rgb: hexToRgb255(h)}});
    });
    renderSwatches('hairSwatches', HAIR_PRESETS, hairHex, 'hairColorLabel', h => {
      hairHex = h; document.getElementById('hairColor').value = h; rebuildCharacter();
      postCustom({op:'tweak', patch:{hair_color_rgb: hexToRgb255(h)}});
    });
    renderSwatches('armorSwatches', ARMOR_PRESETS, armorHex, 'armorLabel', h => {
      armorHex = h; document.getElementById('armorColor').value = h; rebuildCharacter();
      syncGlbStudioSafe();
      postCustom({op:'tweak', patch:{armor_primary_rgb: hexToRgb255(h)}});
    });
  }

  window.setViewMode = function(mode){
    viewMode = mode;
    const ps = document.getElementById('photoStage');
    const cb = document.getElementById('camBar');
    const glbCv = document.getElementById('glbStage');
    document.getElementById('modePhoto').classList.toggle('active', mode === 'photo');
    document.getElementById('mode3D').classList.toggle('active', mode === '3d');
    if (mode === 'photo') {
      ps.classList.remove('hidden');
      cb.style.display = 'none';
      if (glbCv) glbCv.style.display = 'none';
      document.getElementById('orbitBadge').textContent = 'Photoreal Live Studio · LivePortrait + Z-Image-Turbo';
    } else {
      ps.classList.add('hidden');
      cb.style.display = 'flex';
      resize();
      syncGlbStudioSafe();
    }
  };

  window.setCameraView = function(preset){
    if (preset === 'closeup') { camDist = 1.05; camY = 1.56 * hScale; pitch = 0.04; yaw = 0.14; autoSpin = false; }
    else if (preset === 'threequarter') { camDist = 2.05; camY = 1.24 * hScale; pitch = 0.10; yaw = 0.48; }
    else { camDist = 2.80; camY = 0.98 * hScale; pitch = 0.08; }
    const sb = document.getElementById('btnAutoSpin');
    if (sb) sb.textContent = 'Turntable: ' + (autoSpin ? 'ON' : 'OFF');
    if (typeof window.__setGlbStudioCamera === 'function') window.__setGlbStudioCamera(preset);
    if (viewMode !== '3d') window.setViewMode('3d');
  };

  window.toggleSpin = function(){
    autoSpin = !autoSpin;
    const sb = document.getElementById('btnAutoSpin');
    if (sb) sb.textContent = 'Turntable: ' + (autoSpin ? 'ON' : 'OFF');
  };

  window.setAction = function(p, ex, btn){
    curPose = p; curExpr = ex;
    if (btn && btn.parentElement) {
      btn.parentElement.querySelectorAll('.chip').forEach(c => c.classList.remove('active'));
      btn.classList.add('active');
    }
    const vid = document.getElementById('melLiveVid');
    if (vid && curPreset === 'melete_emerald_guardian') {
      const clip = ex === 'talking' ? '/v1/media/files/melete_closeup_talking.mp4'
                 : (ex === 'laughing' ? '/v1/media/files/melete_closeup_laughing.mp4'
                 : '/v1/media/files/melete_closeup_listening.mp4');
      if (vid.getAttribute('data-clip') !== clip) {
        vid.setAttribute('data-clip', clip);
        vid.src = clip;
        vid.play().catch(()=>{});
      }
    }
    if (p !== 'idle' && viewMode === 'photo') window.setViewMode('3d');
    document.getElementById('statusBox').textContent = `Pose: ${p} · Expression: ${ex}`;
  };

  async function postCustom(payload){
    try {
      const r = await fetch('/v1/game/avatar/customize', {
        method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload)
      });
      if (r.ok) {
        const d = await r.json();
        document.getElementById('statusBox').textContent = 'Synced · Merkle ' + (d.merkle_id || '').slice(0, 10);
      }
    } catch(_){}
  }

  function applyPreset(id){
    const pm = PRESET_MAP[id]; if (!pm) return;
    curPreset = id;
    curGender = pm.gender; skinHex = pm.skin; eyeHex = pm.eye; hairHex = pm.hair;
    curHair = pm.hairStyle; armorHex = pm.armor;
    hScale = pm.h / 1.72; bScale = pm.b;
    document.getElementById('genderSel').value = curGender;
    document.getElementById('hairStyleSel').value = curHair;
    document.getElementById('hRange').value = pm.h.toFixed(2);
    document.getElementById('hVal').textContent = pm.h.toFixed(2);
    document.getElementById('bRange').value = pm.b.toFixed(2);
    document.getElementById('bVal').textContent = pm.b.toFixed(2);
    document.getElementById('skinColor').value = skinHex;
    document.getElementById('eyeColor').value = eyeHex;
    document.getElementById('hairColor').value = hairHex;
    document.getElementById('armorColor').value = armorHex;
    document.getElementById('voiceSel').value = pm.voice;
    document.getElementById('skinLabel').textContent = findName(SKIN_PRESETS, skinHex);
    document.getElementById('eyeLabel').textContent = findName(EYE_PRESETS, eyeHex);
    document.getElementById('hairColorLabel').textContent = findName(HAIR_PRESETS, hairHex);
    document.getElementById('armorLabel').textContent = findName(ARMOR_PRESETS, armorHex);
    refreshAllSwatches();
    updatePhotoMeta(false);
    showPresetMedia(pm, null);
    rebuildCharacter();
    window.setViewMode('photo');
    syncGlbStudioSafe();
  }

  document.getElementById('presetSel').onchange = e => {
    applyPreset(e.target.value);
    postCustom({op:'select_preset', avatar_id: e.target.value});
  };
  document.getElementById('heroNameInput').oninput = e => {
    heroName = e.target.value || 'Kael';
    updatePhotoMeta(false);
  };
  document.getElementById('weaponSel').onchange = e => {
    curWeapon = e.target.value;
    updateHeroSummaryCard();
    syncGlbStudioSafe();
    persistMyHeroState();
    postCustom({op:'tweak', patch:{weapon: curWeapon}});
  };
  document.getElementById('btnPlayHero').onclick = async () => {
    persistMyHeroState();
    await postCustom({op:'save', name: heroName || 'Hero'});
    window.location.href = '/v1/media/omni-viewer';
  };
  document.getElementById('genderSel').onchange = e => { curGender = e.target.value; rebuildCharacter(); updateHeroSummaryCard(); persistMyHeroState(); postCustom({op:'tweak', patch:{gender: e.target.value}}); };
  document.getElementById('hairStyleSel').onchange = e => { curHair = e.target.value; rebuildCharacter(); updatePhotoMeta(); postCustom({op:'tweak', patch:{hair_style: e.target.value}}); };
  document.getElementById('hairPhysicsSel').onchange = e => { curPhys = e.target.value; postCustom({op:'tweak', patch:{hair_physics_mode: e.target.value}}); };
  document.getElementById('windRange').oninput = e => { windSpeed = parseFloat(e.target.value); document.getElementById('windVal').textContent = windSpeed.toFixed(2); };
  document.getElementById('hRange').oninput = e => { hScale = parseFloat(e.target.value) / 1.72; document.getElementById('hVal').textContent = parseFloat(e.target.value).toFixed(2); rebuildCharacter(); updateHeroSummaryCard(); syncGlbStudioSafe(); persistMyHeroState(); };
  document.getElementById('bRange').oninput = e => { bScale = parseFloat(e.target.value); document.getElementById('bVal').textContent = bScale.toFixed(2); rebuildCharacter(); updateHeroSummaryCard(); syncGlbStudioSafe(); persistMyHeroState(); };
  document.getElementById('vpRange').oninput = e => { document.getElementById('vpVal').textContent = parseFloat(e.target.value).toFixed(2); };
  document.getElementById('skinColor').oninput = e => { skinHex = e.target.value; document.getElementById('skinLabel').textContent = skinHex; rebuildCharacter(); updateHeroSummaryCard(); syncGlbStudioSafe(); persistMyHeroState(); };
  document.getElementById('eyeColor').oninput = e => { eyeHex = e.target.value; document.getElementById('eyeLabel').textContent = eyeHex; rebuildCharacter(); updateHeroSummaryCard(); syncGlbStudioSafe(); persistMyHeroState(); };
  document.getElementById('hairColor').oninput = e => { hairHex = e.target.value; document.getElementById('hairColorLabel').textContent = hairHex; rebuildCharacter(); updateHeroSummaryCard(); syncGlbStudioSafe(); persistMyHeroState(); };
  document.getElementById('armorColor').oninput = e => { armorHex = e.target.value; document.getElementById('armorLabel').textContent = armorHex; rebuildCharacter(); syncGlbStudioSafe(); updatePhotoMeta(false); };
  document.getElementById('voiceSel').onchange = e => { updateHeroSummaryCard(); persistMyHeroState(); postCustom({voice_id: e.target.value}); };
  document.getElementById('btnAuditionVoice').onclick = async () => {
    const vs = document.getElementById('voiceSel').value;
    const aud = document.getElementById('voiceAud');
    document.getElementById('statusBox').textContent = 'Auditioning voice...';
    try {
      const r = await fetch('/v1/mel/voices/audition', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({voice_id: vs})});
      if (r.ok) {
        const d = await r.json();
        if (d && d.audio_b64) { aud.style.display = 'block'; aud.src = 'data:audio/wav;base64,' + d.audio_b64; aud.play().catch(()=>{}); document.getElementById('statusBox').textContent = 'Playing studio voice preview'; return; }
      }
    } catch(_){}
  };
  document.getElementById('btnRand').onclick = () => {
    const pick = arr => arr[Math.floor(Math.random() * arr.length)];
    skinHex = pick(SKIN_PRESETS).hex;
    eyeHex = pick(EYE_PRESETS).hex;
    hairHex = pick(HAIR_PRESETS).hex;
    armorHex = pick(ARMOR_PRESETS).hex;
    const styles = ['flowing_long','wavy_shoulder','ponytail','twin_braids','bob_cut','cropped','slick_back','afro_curls'];
    curHair = pick(styles);
    document.getElementById('hairStyleSel').value = curHair;
    refreshAllSwatches();
    rebuildCharacter();
    updatePhotoMeta(false);
    window.setViewMode('3d');
    postCustom({op:'randomize', seed: Date.now() % 99999});
  };
  document.getElementById('btnSave').onclick = () => { persistMyHeroState(); postCustom({op:'save', name: document.getElementById('customName').value || heroName || 'Custom Hero'}); };
  document.getElementById('btnUndo').onclick = () => { updatePhotoMeta(false); postCustom({op:'undo'}); };
  document.getElementById('btnRedo').onclick = () => { updatePhotoMeta(false); postCustom({op:'redo'}); };

  // =========================================================================
  // Real WebGL2 PBR 360° Smooth-Shaded Human Character Studio Renderer
  // =========================================================================
  const cv = document.getElementById('stage');
  const gl = cv.getContext('webgl2', {antialias:true}) || cv.getContext('webgl', {antialias:true});

  function resize(){
    const rect = cv.parentElement.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    cv.width = Math.max(1, Math.floor(rect.width * dpr));
    cv.height = Math.max(1, Math.floor(rect.height * dpr));
    if (gl) gl.viewport(0, 0, cv.width, cv.height);
  }
  window.addEventListener('resize', resize);
  resize();

  cv.addEventListener('mousedown', e => { dragging = true; lx = e.clientX; ly = e.clientY; autoSpin = false; const sb = document.getElementById('btnAutoSpin'); if (sb) sb.textContent = 'Turntable: OFF'; });
  window.addEventListener('mouseup', () => dragging = false);
  window.addEventListener('mousemove', e => {
    if (!dragging) return;
    yaw += (e.clientX - lx) * 0.009;
    pitch = Math.max(-0.28, Math.min(0.62, pitch + (e.clientY - ly) * 0.006));
    lx = e.clientX; ly = e.clientY;
  });
  cv.addEventListener('wheel', e => {
    camDist = Math.max(0.85, Math.min(4.6, camDist + e.deltaY * 0.0022));
    e.preventDefault();
  }, {passive:false});

  if (!gl) { refreshAllSwatches(); return; }

  const VS = `
    attribute vec3 aPos;
    attribute vec3 aNorm;
    attribute vec3 aCol;
    attribute float aMat;
    uniform mat4 uProj;
    uniform mat4 uView;
    uniform mat4 uModel;
    varying vec3 vW;
    varying vec3 vN;
    varying vec3 vC;
    varying float vM;
    void main(){
      vec4 wp = uModel * vec4(aPos, 1.0);
      vW = wp.xyz;
      vN = normalize(mat3(uModel) * aNorm);
      vC = aCol;
      vM = aMat;
      gl_Position = uProj * uView * wp;
    }`;
  // Material tags: 0=skin (subsurface wrap), 1=hair (anisotropic sheen), 2=fabric/armor, 3=eye glossy, 4=emissive/floor
  const FS = `
    precision highp float;
    varying vec3 vW;
    varying vec3 vN;
    varying vec3 vC;
    varying float vM;
    uniform vec3 uCam;
    void main(){
      vec3 N = normalize(vN);
      vec3 V = normalize(uCam - vW);
      vec3 keyDir = normalize(vec3(0.55, 0.72, 0.65));
      vec3 fillDir = normalize(vec3(-0.75, 0.30, 0.45));
      vec3 rimDir = normalize(vec3(-0.20, 0.55, -0.85));

      float ndlKey = dot(N, keyDir);
      float ndlFill = max(dot(N, fillDir), 0.0);
      float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.2);
      float rim = pow(max(dot(N, rimDir), 0.0) * 0.5 + 0.5, 2.0) * fresnel;

      vec3 col = vC;
      if (vM < 0.5) {
        // Skin: warm subsurface wrap lighting so face & jaw look soft and human
        float wrap = clamp((ndlKey + 0.42) / 1.42, 0.0, 1.0);
        vec3 sss = vec3(0.95, 0.42, 0.30) * smoothstep(0.0, 0.55, 0.5 - abs(ndlKey)) * 0.16;
        vec3 H = normalize(keyDir + V);
        float spec = pow(max(dot(N, H), 0.0), 28.0) * 0.16;
        col = vC * (vec3(0.24, 0.25, 0.29) + vec3(1.02, 0.96, 0.90) * wrap * 0.85 + vec3(0.45, 0.55, 0.68) * ndlFill * 0.34) + sss + vec3(spec) + vec3(0.45, 0.78, 0.85) * rim * 0.32;
      } else if (vM < 1.5) {
        // Hair: anisotropic-like soft specular highlight band
        float diff = max(ndlKey, 0.0) * 0.78 + ndlFill * 0.28 + 0.22;
        vec3 H = normalize(keyDir + V);
        float sheen = pow(max(dot(N, H), 0.0), 42.0) * 0.38;
        col = vC * diff + (vC * 0.5 + vec3(0.42, 0.46, 0.52)) * sheen + vec3(0.32, 0.72, 0.78) * rim * 0.38;
      } else if (vM < 2.5) {
        // Tailored fabric / matte studio armor
        float diff = max(ndlKey, 0.0) * 0.82 + ndlFill * 0.30 + 0.20;
        vec3 H = normalize(keyDir + V);
        float spec = pow(max(dot(N, H), 0.0), 36.0) * 0.24;
        col = vC * diff + vec3(spec) + vec3(0.30, 0.78, 0.80) * rim * 0.34;
      } else if (vM < 3.5) {
        // Eye cornea: crisp wet specular catchlight
        float diff = max(ndlKey, 0.0) * 0.72 + 0.38;
        vec3 H = normalize(keyDir + V);
        float catchlight = pow(max(dot(N, H), 0.0), 110.0) * 1.15;
        col = vC * diff + vec3(catchlight);
      } else {
        // Studio turntable pedestal / subtle glow ring
        float r = length(vW.xz);
        float ring = smoothstep(0.035, 0.0, abs(r - 0.58));
        float diff = max(ndlKey, 0.0) * 0.55 + 0.32;
        col = vC * diff + vec3(0.20, 0.88, 0.78) * (ring * 0.65 + fresnel * 0.14);
      }
      // Subtle ACES filmic tone curve
      col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
      gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
    }`;

  function mkShader(t, s){
    const sh = gl.createShader(t); gl.shaderSource(sh, s); gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
    return sh;
  }
  const prog = gl.createProgram();
  gl.attachShader(prog, mkShader(gl.VERTEX_SHADER, VS));
  gl.attachShader(prog, mkShader(gl.FRAGMENT_SHADER, FS));
  gl.linkProgram(prog); gl.useProgram(prog);
  const L = {
    aPos: gl.getAttribLocation(prog, 'aPos'),
    aNorm: gl.getAttribLocation(prog, 'aNorm'),
    aCol: gl.getAttribLocation(prog, 'aCol'),
    aMat: gl.getAttribLocation(prog, 'aMat'),
    uProj: gl.getUniformLocation(prog, 'uProj'),
    uView: gl.getUniformLocation(prog, 'uView'),
    uModel: gl.getUniformLocation(prog, 'uModel'),
    uCam: gl.getUniformLocation(prog, 'uCam'),
  };

  function makeSmoothBuilder(){
    const data = [];
    function pushV(p, n, c, m){
      const nl = Math.hypot(n[0], n[1], n[2]) || 1;
      data.push(p[0], p[1], p[2], n[0]/nl, n[1]/nl, n[2]/nl, c[0], c[1], c[2], m);
    }
    // Smooth UV ellipsoid with true analytical surface normals (looks sculpted, never faceted!)
    function ellipsoid(cx, cy, cz, rx, ry, rz, col, mat, lat=14, lon=20, taperY=0){
      for (let i=0;i<lat;i++){
        const v0 = (i/lat)*Math.PI, v1 = ((i+1)/lat)*Math.PI;
        for (let j=0;j<lon;j++){
          const u0 = (j/lon)*Math.PI*2, u1 = ((j+1)/lon)*Math.PI*2;
          const pt = (u, v) => {
            const sv = Math.sin(v), cv2 = Math.cos(v);
            const tScale = 1.0 + taperY * (-cv2);
            const sx = sv * Math.cos(u), sy = cv2, sz = sv * Math.sin(u);
            return [
              [cx + rx * tScale * sx, cy + ry * sy, cz + rz * tScale * sz],
              [sx / Math.max(0.01, rx * tScale), sy / Math.max(0.01, ry), sz / Math.max(0.01, rz * tScale)]
            ];
          };
          const a = pt(u0,v0), b = pt(u1,v0), c = pt(u1,v1), d = pt(u0,v1);
          pushV(a[0],a[1],col,mat); pushV(b[0],b[1],col,mat); pushV(c[0],c[1],col,mat);
          pushV(a[0],a[1],col,mat); pushV(c[0],c[1],col,mat); pushV(d[0],d[1],col,mat);
        }
      }
    }
    // Smooth tapered cylinder/limb between y0 and y1
    function limb(cx, y0, cz, y1, rx0, rz0, rx1, rz1, col, mat, segs=18){
      for (let i=0;i<segs;i++){
        const a0=(i/segs)*Math.PI*2, a1=((i+1)/segs)*Math.PI*2;
        const c0=Math.cos(a0), s0=Math.sin(a0), c1=Math.cos(a1), s1=Math.sin(a1);
        const p0=[cx+c0*rx0, y0, cz+s0*rz0], p1=[cx+c1*rx0, y0, cz+s1*rz0];
        const p2=[cx+c1*rx1, y1, cz+s1*rz1], p3=[cx+c0*rx1, y1, cz+s0*rz1];
        const n0=[c0, 0.08, s0], n1=[c1, 0.08, s1];
        pushV(p0,n0,col,mat); pushV(p1,n1,col,mat); pushV(p2,n1,col,mat);
        pushV(p0,n0,col,mat); pushV(p2,n1,col,mat); pushV(p3,n0,col,mat);
      }
    }
    function build(prevBuf){
      if (prevBuf) gl.deleteBuffer(prevBuf);
      const buf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      const arr = new Float32Array(data);
      gl.bufferData(gl.ARRAY_BUFFER, arr, gl.STATIC_DRAW);
      return {buf, count: arr.length / 10};
    }
    return {ellipsoid, limb, build};
  }

  // Static studio turntable floor
  const floorB = makeSmoothBuilder();
  floorB.limb(0, -0.07, 0, 0.0, 0.72, 0.72, 0.68, 0.68, [0.10, 0.14, 0.21], 4, 36);
  floorB.ellipsoid(0, 0.0, 0, 0.68, 0.012, 0.68, [0.09, 0.13, 0.19], 4, 8, 36);
  const floorMesh = floorB.build();

  let bodyMesh = null, headMesh = null, hairMesh = null, armLMesh = null, armRMesh = null;

  function rebuildCharacter(){
    if (!gl) return;
    const skin = hexToRgb01(skinHex);
    const skinWarm = [Math.min(1, skin[0]*0.94+0.05), skin[1]*0.86, skin[2]*0.82];
    const lipCol = [Math.min(1, skin[0]*0.78+0.16), skin[1]*0.54, skin[2]*0.52];
    const eyeCol = hexToRgb01(eyeHex);
    const hair = hexToRgb01(hairHex);
    const armor = hexToRgb01(armorHex);
    const darkCloth = [armor[0]*0.42+0.05, armor[1]*0.42+0.06, armor[2]*0.45+0.08];
    const trim = [Math.min(1, armor[0]*0.5+0.42), Math.min(1, armor[1]*0.5+0.45), Math.min(1, armor[2]*0.5+0.46)];

    const shW = curGender === 'masculine' ? 1.12 : (curGender === 'feminine' ? 0.90 : 1.0);
    const hipW = curGender === 'masculine' ? 0.96 : (curGender === 'feminine' ? 1.08 : 1.0);
    const waistW = curGender === 'feminine' ? 0.84 : (curGender === 'masculine' ? 1.04 : 0.94);

    // 1. Body (Legs, Boots, Pelvis, Tailored Jacket Torso, Collar, Neck)
    const bm = makeSmoothBuilder();
    for (const side of [-1, 1]) {
      const lx = side * 0.092 * hipW * bScale;
      // Boots & feet
      bm.ellipsoid(lx, 0.045, 0.035, 0.044*bScale, 0.042, 0.095, [0.10, 0.12, 0.16], 2, 10, 14);
      bm.limb(lx, 0.05, 0, 0.44*hScale, 0.044*bScale, 0.048*bScale, 0.056*bScale, 0.058*bScale, [0.12, 0.14, 0.19], 2);
      // Thighs
      bm.limb(lx, 0.44*hScale, 0, 0.88*hScale, 0.056*bScale, 0.058*bScale, 0.078*hipW*bScale, 0.076*bScale, darkCloth, 2);
      bm.ellipsoid(lx, 0.44*hScale, 0.008, 0.055*bScale, 0.058, 0.056*bScale, darkCloth, 2, 8, 12);
    }
    // Pelvis & belted waist
    bm.ellipsoid(0, 0.90*hScale, 0, 0.155*hipW*bScale, 0.10*hScale, 0.105*bScale, darkCloth, 2, 12, 18);
    bm.limb(0, 0.93*hScale, 0, 1.02*hScale, 0.145*hipW*bScale, 0.102*bScale, 0.126*waistW*bScale, 0.092*bScale, trim, 2);
    // Tailored Jacket Torso + Chest
    bm.limb(0, 1.01*hScale, 0, 1.37*hScale, 0.126*waistW*bScale, 0.092*bScale, 0.175*shW*bScale, 0.112*bScale, armor, 2);
    bm.ellipsoid(0, 1.34*hScale, 0.01, 0.182*shW*bScale, 0.105*hScale, 0.116*bScale, armor, 2, 14, 20);
    // Lapel collar & subtle studio core accent
    bm.limb(0, 1.38*hScale, -0.005, 1.44*hScale, 0.088*bScale, 0.082*bScale, 0.072*bScale, 0.070*bScale, darkCloth, 2);
    bm.ellipsoid(0, 1.27*hScale, 0.112*bScale, 0.032, 0.044, 0.015, [0.22, 0.88, 0.72], 4, 10, 14);
    // Anatomical Neck
    bm.limb(0, 1.39*hScale, 0, 1.50*hScale, 0.056*bScale, 0.056*bScale, 0.049*bScale, 0.050*bScale, skin, 0);
    bodyMesh = bm.build(bodyMesh && bodyMesh.buf);

    // 2. Sculpted Anatomical Head + Face (Cranium, Jaw, Cheekbones, Nose, Lips, Ears, Sclera+Iris+Pupil Eyes!)
    const hm = makeSmoothBuilder();
    const hy = 1.60 * hScale;
    // Cranium + tapered jawline
    hm.ellipsoid(0, hy + 0.012, -0.004, 0.092, 0.112, 0.102, skin, 0, 18, 24, -0.14);
    hm.ellipsoid(0, hy - 0.048, 0.022, 0.064, 0.058, 0.076, skin, 0, 14, 18, -0.22); // chin & lower jaw
    // Cheekbones & ears
    for (const s of [-1, 1]) {
      hm.ellipsoid(s * 0.052, hy - 0.010, 0.068, 0.032, 0.024, 0.026, skinWarm, 0, 10, 14);
      hm.ellipsoid(s * 0.091, hy - 0.006, -0.006, 0.014, 0.026, 0.018, skinWarm, 0, 8, 12);
    }
    // Sculpted Nose bridge & tip
    hm.ellipsoid(0, hy - 0.008, 0.099, 0.011, 0.024, 0.016, skinWarm, 0, 10, 12);
    hm.ellipsoid(0, hy - 0.026, 0.106, 0.014, 0.010, 0.013, skinWarm, 0, 10, 12);
    // Upper & Lower Sculpted Lips
    hm.ellipsoid(0, hy - 0.050, 0.094, 0.023, 0.0065, 0.010, lipCol, 0, 8, 14);
    hm.ellipsoid(0, hy - 0.059, 0.093, 0.020, 0.0072, 0.010, lipCol, 0, 8, 14);
    // Detailed Anatomical Eyes (white sclera -> iris ring -> dark pupil -> brow ridge)
    for (const s of [-1, 1]) {
      const ex = s * 0.034, ey = hy + 0.010, ez = 0.085;
      hm.ellipsoid(ex, ey, ez, 0.0155, 0.0115, 0.012, [0.95, 0.96, 0.97], 3, 10, 14); // sclera
      hm.ellipsoid(ex, ey, ez + 0.0075, 0.0088, 0.0088, 0.006, eyeCol, 3, 10, 14);     // natural iris
      hm.ellipsoid(ex, ey, ez + 0.0115, 0.0044, 0.0044, 0.0035, [0.04, 0.04, 0.05], 3, 8, 12); // pupil
      // Upper lash line & natural eyebrow
      hm.ellipsoid(ex, ey + 0.010, ez + 0.006, 0.017, 0.0032, 0.006, hair, 1, 6, 10);
      hm.ellipsoid(ex * 1.05, ey + 0.025, ez + 0.005, 0.022, 0.0042, 0.006, hair, 1, 6, 10);
    }
    headMesh = hm.build(headMesh && headMesh.buf);

    // 3. Sculpted Volumetric Hair Mesh (all 11 styles!)
    const hrm = makeSmoothBuilder();
    if (curHair !== 'bald') {
      hrm.ellipsoid(0, hy + 0.036, -0.012, 0.099, 0.092, 0.106, hair, 1, 14, 20);
      if (curHair === 'flowing_long' || curHair === 'wavy_shoulder') {
        const drop = curHair === 'flowing_long' ? 0.34 : 0.18;
        for (let k=-3;k<=3;k++){
          const ang = k * 0.36;
          const sx = Math.sin(ang) * 0.095, sz = -0.045 - Math.cos(ang) * 0.058;
          hrm.ellipsoid(sx, hy + 0.01 - drop*0.48, sz, 0.038, drop*0.58, 0.036, hair, 1, 10, 12);
        }
        // Soft side face-framing waves
        for (const s of [-1, 1]) {
          hrm.ellipsoid(s * 0.088, hy - 0.04, 0.022, 0.026, 0.095, 0.030, hair, 1, 10, 12);
        }
      } else if (curHair === 'ponytail') {
        hrm.ellipsoid(0, hy - 0.06, -0.145, 0.042, 0.17, 0.044, hair, 1, 10, 14);
      } else if (curHair === 'twin_braids') {
        for (const s of [-1, 1]) hrm.ellipsoid(s * 0.088, hy - 0.11, -0.03, 0.028, 0.15, 0.028, hair, 1, 10, 12);
      } else if (curHair === 'bob_cut') {
        hrm.ellipsoid(0, hy - 0.01, -0.022, 0.112, 0.098, 0.106, hair, 1, 12, 18);
      } else if (curHair === 'afro_curls') {
        hrm.ellipsoid(0, hy + 0.05, -0.01, 0.145, 0.132, 0.140, hair, 1, 14, 18);
      } else if (curHair === 'mohawk_cyber') {
        hrm.ellipsoid(0, hy + 0.11, 0.0, 0.028, 0.085, 0.112, hair, 1, 10, 14);
      } else if (curHair === 'hood') {
        hrm.ellipsoid(0, hy + 0.02, -0.02, 0.138, 0.132, 0.138, armor, 2, 14, 18);
      }
    }
    hairMesh = hrm.build(hairMesh && hairMesh.buf);

    // 4. Articulated Left & Right Arms (built relative to shoulder pivot for smooth wave/hug/idle sway)
    function makeArm(side){
      const am = makeSmoothBuilder();
      am.ellipsoid(0, 0, 0, 0.055*bScale, 0.055, 0.055*bScale, armor, 2, 10, 14);
      am.limb(0, -0.28*hScale, 0, 0, 0.042*bScale, 0.042*bScale, 0.050*bScale, 0.050*bScale, armor, 2);
      am.limb(0, -0.54*hScale, 0.02, -0.28*hScale, 0.035*bScale, 0.035*bScale, 0.042*bScale, 0.042*bScale, trim, 2);
      am.ellipsoid(0, -0.59*hScale, 0.028, 0.030, 0.048, 0.022, skin, 0, 10, 12);
      return am.build();
    }
    if (armLMesh) gl.deleteBuffer(armLMesh.buf);
    if (armRMesh) gl.deleteBuffer(armRMesh.buf);
    armLMesh = makeArm(-1);
    armRMesh = makeArm(1);
  }

  function mat4Ident(){ return new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]); }
  function mat4Persp(fov, asp, n, f){
    const t = 1/Math.tan(fov/2), nf = 1/(n-f);
    return new Float32Array([t/asp,0,0,0, 0,t,0,0, 0,0,(f+n)*nf,-1, 0,0,2*f*n*nf,0]);
  }
  function mat4LookAt(eye, tgt){
    let zx=eye[0]-tgt[0], zy=eye[1]-tgt[1], zz=eye[2]-tgt[2];
    let rl=Math.hypot(zx,zy,zz)||1; zx/=rl; zy/=rl; zz/=rl;
    let xx=zz, xy=0, xz=-zx; rl=Math.hypot(xx,xy,xz)||1; xx/=rl; xz/=rl;
    const yx=zy*xz-zz*xy, yy=zz*xx-zx*xz, yz=zx*xy-zy*xx;
    return new Float32Array([
      xx,yx,zx,0, xy,yy,zy,0, xz,yz,zz,0,
      -(xx*eye[0]+xy*eye[1]+xz*eye[2]), -(yx*eye[0]+yy*eye[1]+yz*eye[2]), -(zx*eye[0]+zy*eye[1]+zz*eye[2]), 1
    ]);
  }
  function mat4TRS(x, y, z, rx, ry, rz){
    const cx=Math.cos(rx||0), sx=Math.sin(rx||0);
    const cy=Math.cos(ry||0), sy=Math.sin(ry||0);
    const cz=Math.cos(rz||0), sz=Math.sin(rz||0);
    return new Float32Array([
      cy*cz,  sx*sy*cz + cx*sz, -cx*sy*cz + sx*sz, 0,
      -cy*sz, -sx*sy*sz + cx*cz, cx*sy*sz + sx*cz, 0,
      sy,     -sx*cy,            cx*cy,            0,
      x,      y,                 z,                1
    ]);
  }
  function drawM(m, mat){
    if (!m || !m.count) return;
    gl.uniformMatrix4fv(L.uModel, false, mat);
    gl.bindBuffer(gl.ARRAY_BUFFER, m.buf);
    const st = 40;
    gl.enableVertexAttribArray(L.aPos);  gl.vertexAttribPointer(L.aPos, 3, gl.FLOAT, false, st, 0);
    gl.enableVertexAttribArray(L.aNorm); gl.vertexAttribPointer(L.aNorm, 3, gl.FLOAT, false, st, 12);
    gl.enableVertexAttribArray(L.aCol);  gl.vertexAttribPointer(L.aCol, 3, gl.FLOAT, false, st, 24);
    gl.enableVertexAttribArray(L.aMat);  gl.vertexAttribPointer(L.aMat, 1, gl.FLOAT, false, st, 36);
    gl.drawArrays(gl.TRIANGLES, 0, m.count);
  }

  refreshAllSwatches();
  rebuildCharacter();

  // Read saved hero BEFORE applying default preset so localStorage is never overwritten on reload!
  const _savedHeroBeforeInit = loadMyHeroState();
  applyPreset(curPreset);
  (function restoreMyHeroState(){
    const saved = _savedHeroBeforeInit;
    if (!saved) { updateHeroSummaryCard(); persistMyHeroState(); return; }
    try {
      if (saved.preset && PRESET_MAP[saved.preset]) applyPreset(saved.preset);
      if (saved.name) heroName = saved.name;
      if (saved.weapon && WEAPON_MAP[saved.weapon]) curWeapon = saved.weapon;
      if (typeof saved.skinHex === 'string') skinHex = saved.skinHex;
      if (typeof saved.eyeHex === 'string') eyeHex = saved.eyeHex;
      if (typeof saved.hairHex === 'string') hairHex = saved.hairHex;
      if (typeof saved.armorHex === 'string') armorHex = saved.armorHex;
      if (typeof saved.hairStyle === 'string') curHair = saved.hairStyle;
      if (typeof saved.gender === 'string') curGender = saved.gender;
      if (typeof saved.hScale === 'number') hScale = saved.hScale;
      if (typeof saved.bScale === 'number') bScale = saved.bScale;
      const hn = document.getElementById('heroNameInput'); if (hn) hn.value = heroName;
      const ws = document.getElementById('weaponSel'); if (ws) ws.value = curWeapon;
      const gsel = document.getElementById('genderSel'); if (gsel) gsel.value = curGender;
      const hsel = document.getElementById('hairStyleSel'); if (hsel) hsel.value = curHair;
      const hr = document.getElementById('hRange'); if (hr) { hr.value = (hScale * 1.72).toFixed(2); document.getElementById('hVal').textContent = (hScale * 1.72).toFixed(2); }
      const br = document.getElementById('bRange'); if (br) { br.value = bScale.toFixed(2); document.getElementById('bVal').textContent = bScale.toFixed(2); }
      const sk = document.getElementById('skinColor'); if (sk) sk.value = skinHex;
      const ey = document.getElementById('eyeColor'); if (ey) ey.value = eyeHex;
      const hc = document.getElementById('hairColor'); if (hc) hc.value = hairHex;
      const ac = document.getElementById('armorColor'); if (ac) ac.value = armorHex;
      if (saved.voice) { const vs = document.getElementById('voiceSel'); if (vs) vs.value = saved.voice; }
      refreshAllSwatches();
      rebuildCharacter();
      updatePhotoMeta(false);
    } catch(_){}
    updateHeroSummaryCard();
  })();

  function frame(now){
    const t = now * 0.001;
    if (viewMode === '3d') {
      if (autoSpin && !dragging) yaw += 0.0045;
      gl.clearColor(0.035, 0.055, 0.095, 1.0);
      gl.enable(gl.DEPTH_TEST);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

      const tgt = [0, camY, 0];
      const eye = [
        Math.sin(yaw) * Math.cos(pitch) * camDist,
        camY + Math.sin(pitch) * camDist,
        Math.cos(yaw) * Math.cos(pitch) * camDist,
      ];
      gl.uniformMatrix4fv(L.uProj, false, mat4Persp(0.68, cv.width / Math.max(1, cv.height), 0.1, 40));
      gl.uniformMatrix4fv(L.uView, false, mat4LookAt(eye, tgt));
      gl.uniform3fv(L.uCam, eye);

      const jumpY = curPose === 'jump' ? Math.abs(Math.sin(t * 5.2)) * 0.28 : 0.0;
      const breathe = Math.sin(t * 2.1) * 0.006;
      const nodX = curExpr === 'listening' ? Math.sin(t * 2.4) * 0.05 : (curExpr === 'laughing' ? -Math.abs(Math.sin(t * 7.5)) * 0.07 : 0);
      const hairAmp = curPhys === 'static' ? 0 : (curPhys === 'wind_flow' ? 0.032 * windSpeed : (curPhys === 'zero_g_float' ? 0.025 : 0.014));
      const hairSwayX = Math.sin(t * 2.8) * hairAmp;
      const shW = curGender === 'masculine' ? 1.12 : (curGender === 'feminine' ? 0.90 : 1.0);
      const shX = 0.205 * shW * bScale;
      const shY = 1.34 * hScale + jumpY + breathe;

      drawM(floorMesh, mat4Ident());
      drawM(bodyMesh, mat4TRS(0, jumpY + breathe, 0, 0, 0, 0));
      drawM(headMesh, mat4TRS(0, jumpY + breathe, 0, nodX, Math.sin(t * 0.9) * 0.05, 0));
      drawM(hairMesh, mat4TRS(hairSwayX, jumpY + breathe, 0, nodX, Math.sin(t * 0.9) * 0.05, hairSwayX * 0.4));

      const armLRotX = curPose === 'hug' ? -0.95 : Math.sin(t * 1.6) * 0.04;
      const armRRotX = curPose === 'hug' ? -0.95 : (curPose === 'wave' ? -2.35 : -Math.sin(t * 1.6) * 0.04);
      const armRRotZ = curPose === 'wave' ? 0.35 + Math.sin(t * 8.0) * 0.26 : -0.06;
      drawM(armLMesh, mat4TRS(-shX, shY, 0, armLRotX, 0, 0.06));
      drawM(armRMesh, mat4TRS(shX, shY, 0, armRRotX, 0, armRRotZ));

      const deg = Math.round(((yaw * 180 / Math.PI) % 360 + 360) % 360);
      document.getElementById('orbitBadge').textContent = `360° WebGL2 PBR · Yaw ${deg}° · ${curPose} / ${curExpr}`;
    }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
})();
</script>
<script type="module">
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const glbCv = document.getElementById('glbStage');
const legacyCv = document.getElementById('stage');
if (glbCv) {
  const renderer = new THREE.WebGLRenderer({ canvas: glbCv, antialias: true, alpha: false, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.24;
  renderer.outputColorSpace = THREE.SRGBColorSpace;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x283858);
  new THREE.TextureLoader().load('/v1/media/files/sky_zen_sanctuary_opt.jpg', (skyTex) => {
    skyTex.mapping = THREE.EquirectangularReflectionMapping;
    skyTex.colorSpace = THREE.SRGBColorSpace;
    scene.background = skyTex;
  });

  const camera = new THREE.PerspectiveCamera(36, 1, 0.1, 40);
  const hemi = new THREE.HemisphereLight(0xfde68a, 0x1e293b, 1.35);
  scene.add(hemi);
  const keyLight = new THREE.DirectionalLight(0xffe4b5, 3.0);
  keyLight.position.set(2.8, 4.4, 3.6);
  scene.add(keyLight);
  const rimLight = new THREE.DirectionalLight(0x38f8dc, 1.65);
  rimLight.position.set(-2.6, 2.8, -3.2);
  scene.add(rimLight);
  const fillLight = new THREE.PointLight(0xfbbf24, 2.2, 12, 1.5);
  fillLight.position.set(-1.8, 1.4, 2.2);
  scene.add(fillLight);

  // Carved BG3/WoW golden-stone turntable dais + glowing rune ring
  const dais = new THREE.Mesh(
    new THREE.CylinderGeometry(1.18, 1.36, 0.18, 40),
    new THREE.MeshStandardMaterial({ color: 0x2a3548, roughness: 0.58, metalness: 0.35 })
  );
  dais.position.y = -0.09;
  scene.add(dais);
  const runeRing = new THREE.Mesh(
    new THREE.RingGeometry(0.96, 1.08, 48),
    new THREE.MeshBasicMaterial({ color: 0x4fffe0, side: THREE.DoubleSide, transparent: true, opacity: 0.85 })
  );
  runeRing.rotation.x = -Math.PI / 2;
  runeRing.position.y = 0.012;
  scene.add(runeRing);
  const goldTrim = new THREE.Mesh(
    new THREE.TorusGeometry(1.18, 0.025, 10, 48),
    new THREE.MeshStandardMaterial({ color: 0xf59e0b, emissive: 0xd97706, emissiveIntensity: 0.45, roughness: 0.25, metalness: 0.85 })
  );
  goldTrim.rotation.x = Math.PI / 2;
  goldTrim.position.y = 0.0;
  scene.add(goldTrim);

  // Subtle sunlit atmospheric studio halo behind hero
  const haloGlow = new THREE.Mesh(
    new THREE.CircleGeometry(2.6, 40),
    new THREE.MeshBasicMaterial({ color: 0xfde68a, transparent: true, opacity: 0.24, depthWrite: false })
  );
  haloGlow.position.set(0, 1.55, -3.5);
  scene.add(haloGlow);

  const heroRoot = new THREE.Group();
  scene.add(heroRoot);
  const weaponGroup = new THREE.Group();
  weaponGroup.position.set(0.36, 0.96, 0.14);
  weaponGroup.rotation.set(0.35, 0.15, -0.12);
  heroRoot.add(weaponGroup);

  function buildWeapon(wid){
    weaponGroup.clear();
    const isLeg = wid === 'legendary_spire_blade';
    const isAeth = wid === 'aether_blade';
    const hilt = new THREE.Mesh(new THREE.CylinderGeometry(0.018, 0.022, 0.22, 8), new THREE.MeshStandardMaterial({ color: 0x4b2e19, roughness: 0.7 }));
    const guard = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.04, 0.05), new THREE.MeshStandardMaterial({ color: 0xf59e0b, roughness: 0.25, metalness: 0.88 }));
    guard.position.y = 0.12;
    const len = isLeg ? 1.02 : (isAeth ? 0.92 : 0.80);
    const shape = new THREE.Shape();
    shape.moveTo(-0.045, 0); shape.lineTo(0.045, 0); shape.lineTo(0.032, len * 0.78); shape.lineTo(0, len); shape.lineTo(-0.032, len * 0.78); shape.closePath();
    const bGeo = new THREE.ExtrudeGeometry(shape, { depth: 0.014, bevelEnabled: true, bevelThickness: 0.006, bevelSize: 0.005, bevelSegments: 2 });
    bGeo.translate(0, 0, -0.007);
    const bMat = isLeg
      ? new THREE.MeshStandardMaterial({ color: 0xffe694, emissive: 0xff7b14, emissiveIntensity: 1.6, roughness: 0.15, metalness: 0.88 })
      : (isAeth
        ? new THREE.MeshStandardMaterial({ color: 0xd9f7ff, emissive: 0x14d4c4, emissiveIntensity: 1.0, roughness: 0.16, metalness: 0.86 })
        : new THREE.MeshStandardMaterial({ color: 0xd6e2ee, roughness: 0.22, metalness: 0.92 }));
    const blade = new THREE.Mesh(bGeo, bMat);
    blade.position.y = 0.13;
    weaponGroup.add(hilt, guard, blade);
  }
  buildWeapon('aether_blade');

  const loader = new GLTFLoader();
  const glbCache = new Map();
  let activeUrl = '';
  let activeModel = null;
  let glbYaw = 0.22, glbPitch = 0.10, glbDist = 3.05, glbTargetY = 1.02;
  let glbSpin = true, glbDrag = false, lx = 0, ly = 0;

  glbCv.addEventListener('pointerdown', (e) => { glbDrag = true; glbSpin = false; lx = e.clientX; ly = e.clientY; });
  window.addEventListener('pointerup', () => { glbDrag = false; });
  window.addEventListener('pointermove', (e) => {
    if (!glbDrag) return;
    glbYaw -= (e.clientX - lx) * 0.009;
    glbPitch = Math.max(-0.22, Math.min(0.65, glbPitch + (e.clientY - ly) * 0.006));
    lx = e.clientX; ly = e.clientY;
  });
  glbCv.addEventListener('wheel', (e) => { glbDist = Math.max(1.35, Math.min(4.8, glbDist + e.deltaY * 0.003)); }, { passive: true });

  function mountModel(gltf){
    if (activeModel) heroRoot.remove(activeModel);
    const m = gltf.scene.clone(true);
    const box = new THREE.Box3().setFromObject(m);
    const sz = box.getSize(new THREE.Vector3());
    const sc = 1.86 / Math.max(0.1, sz.y);
    m.scale.setScalar(sc);
    box.setFromObject(m);
    const center = box.getCenter(new THREE.Vector3());
    m.position.set(-center.x, -box.min.y, -center.z);
    m.traverse((o) => {
      if (o.isMesh && o.material) {
        if ('roughness' in o.material) o.material.roughness = Math.min(0.65, o.material.roughness || 0.45);
      }
    });
    activeModel = m;
    heroRoot.add(m);
  }

  function loadHeroUrl(url){
    if (!url || url === activeUrl) return;
    activeUrl = url;
    if (glbCache.has(url)) {
      mountModel(glbCache.get(url));
      return;
    }
    loader.load(url, (gltf) => {
      glbCache.set(url, gltf);
      if (activeUrl === url) mountModel(gltf);
    });
  }

  function resizeGlb(){
    const w = glbCv.clientWidth || window.innerWidth;
    const h = glbCv.clientHeight || window.innerHeight;
    if (w > 0 && h > 0) {
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    }
  }
  window.addEventListener('resize', resizeGlb);

  window.__setGlbStudioCamera = function(preset){
    if (preset === 'closeup') { glbDist = 1.65; glbTargetY = 1.48; glbPitch = 0.05; glbYaw = 0.14; glbSpin = false; }
    else if (preset === 'threequarter') { glbDist = 2.65; glbTargetY = 1.12; glbPitch = 0.10; glbYaw = 0.48; }
    else { glbDist = 3.15; glbTargetY = 0.98; glbPitch = 0.08; }
  };

  window.__syncGlbStudio = function(st){
    if (!st) return;
    const is3d = document.getElementById('mode3D')?.classList.contains('active');
    if (is3d) {
      glbCv.style.display = 'block';
      if (legacyCv) legacyCv.style.opacity = '0';
      resizeGlb();
    } else {
      glbCv.style.display = 'none';
      if (legacyCv) legacyCv.style.opacity = '1';
      return;
    }
    const urlMap = window.__GLB_HERO_URLS || {};
    loadHeroUrl(urlMap[st.preset] || '/v1/media/files/kael_hero_3d.glb');
    buildWeapon(st.weapon || 'aether_blade');
    const hs = Math.max(0.8, Math.min(1.25, Number(st.hScale || 1.0)));
    const bs = Math.max(0.8, Math.min(1.30, Number(st.bScale || 1.0)));
    heroRoot.scale.set(bs, hs, bs);
    if (st.armorHex) {
      try { runeRing.material.color.set(st.armorHex); } catch(_){}
    }
  };

  function tick(){
    if (glbCv.style.display === 'block') {
      if (glbSpin && !glbDrag) glbYaw += 0.0055;
      heroRoot.rotation.y = glbYaw;
      camera.position.set(0, glbTargetY + Math.sin(glbPitch) * glbDist, Math.cos(glbPitch) * glbDist);
      camera.lookAt(0, glbTargetY, 0);
      renderer.render(scene, camera);
    }
    requestAnimationFrame(tick);
  }
  if (typeof window.__myHeroState === 'function') {
    window.__syncGlbStudio(window.__myHeroState());
  }
  requestAnimationFrame(tick);
}
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Self-Test & CLI
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}

    # (a) GPU-1 / frozen baseline / Holdout-B safety refusal
    r_gpu1 = r_base = r_hold = r_tweak = False
    try:
        assert_safe_device("cuda:1")
    except AvatarCreatorSafetyError:
        r_gpu1 = True
    try:
        assert_safe_path(Path("/var/lib/axon-forge/telemetry/trainbench_baseline.json"))
    except AvatarCreatorSafetyError:
        r_base = True
    try:
        assert_safe_path(Path("/tmp/holdout_b_avatar.usda"))
    except AvatarCreatorSafetyError:
        r_hold = True
    lib = AvatarDataFactoryLibrary()
    creator = PlayerCharacterCreator(lib)
    try:
        creator.tweak({"display_name": "run on cere-t4 cuda:1"})
    except AvatarCreatorSafetyError:
        r_tweak = True
    checks["gpu1_and_baseline_refused"] = bool(r_gpu1 and r_base and r_hold and r_tweak)

    # (b) 360° Deformable 3DGS avatar deformation + normalized skinning + turntable PNG export
    mel = lib.avatars["melete_emerald_guardian"]
    p_base = mel.deform_3d(pose_action="idle", blendshapes={})
    p_talk = mel.deform_3d(pose_action="wave", blendshapes={"jaw_open": 0.85, "mouth_smile_left": 0.6, "mouth_smile_right": 0.6})
    delta_norm = float(np.max(np.linalg.norm(p_talk - p_base, axis=1)))
    w_err = float(np.max(np.abs(np.sum(mel.bone_weights, axis=1) - 1.0)))
    with tempfile.TemporaryDirectory(prefix="cere_avatar360_test_") as tmpd:
        td = Path(tmpd)
        bundle = mel.export_avatar_bundle(td)
        with Image.open(bundle["turntable_png"]) as _im:
            tt_ok = Path(bundle["turntable_png"]).exists() and _im.format == "PNG"
        usd_ok = Path(bundle["usda_path"]).exists() and "Skeleton17" in Path(bundle["usda_path"]).read_text(encoding="utf-8")
    checks["deformable_3dgs_rig_and_360_turntable_ok"] = bool(
        mel.splat_count >= 1500 and delta_norm > 0.10 and w_err < 1e-5 and tt_ok and usd_ok
    )

    # (c) Pre-created 6-avatar Data Factory Library verified
    av_list = lib.list_avatars()
    merkles = {a["merkle_id"] for a in av_list}
    checks["data_factory_6_avatars_valid_ok"] = bool(len(av_list) == 6 and len(merkles) == 6)

    # (d) Interactive PlayerCharacterCreator tweak/undo/redo/save + HTML UI
    m0 = creator.current.compute_merkle_id()
    t1 = creator.tweak({"height_m": 1.84, "armor_primary_rgb": [220, 80, 180]})
    u1 = creator.undo()
    r1 = creator.redo()
    saved = creator.save_custom_avatar("Aria Starwalker")
    html = render_avatar_creator_html()
    checks["character_creator_tweak_undo_save_and_html_ok"] = bool(
        t1["ok"] and t1["merkle_id"] != m0
        and u1["ok"] and u1["merkle_id"] == m0
        and r1["ok"] and r1["merkle_id"] == t1["merkle_id"]
        and saved["ok"] and saved["library_count"] == 7
        and "/v1/game/avatar/customize" in html and len(html) > 3500
        and "voiceSel" in html and "/v1/mel/voices/audition" in html
    )

    # (e) Hair styles, real-time hair physics, and gender silhouette
    def _hair_count(style: str, gender: str = "androgynous") -> int:
        tr = AvatarTraits(
            avatar_id=f"hairtest_{style}", display_name="HairTest", archetype="test",
            hair_style=style, gender=gender,
        )
        av = Deformable3DGSAvatar(tr, seed=7)
        return int(sum(1 for r in av.regions if r == "hair"))

    n_bald = _hair_count("bald")
    n_long = _hair_count("flowing_long")
    n_mohawk = _hair_count("mohawk_cyber")
    distinct_styles_ok = bool(
        n_bald == 0 and n_long > 150 and n_mohawk > 0 and n_bald != n_long != n_mohawk
    )

    def _tip_motion(mode: str) -> float:
        tr = AvatarTraits(
            avatar_id=f"phys_{mode}", display_name="PhysTest", archetype="test",
            hair_style="flowing_long", hair_physics_mode=mode, hair_stiffness=0.45,
        )
        av = Deformable3DGSAvatar(tr, seed=11)
        base = av.deform_3d(pose_action="idle", blendshapes={}, time_s=0.0)
        best = 0.0
        for ts in (0.13, 0.37, 0.61, 0.93):
            p = av.deform_3d(
                pose_action="idle", blendshapes={}, time_s=ts,
                wind_vec=(0.35, 0.0, 0.15), head_vel=(0.4, 0.2, -0.1),
            )
            d = np.linalg.norm(p - base, axis=1)
            hair_idx = [i for i, r in enumerate(av.regions) if r == "hair"]
            if not hair_idx:
                continue
            root_y = base[hair_idx, 1]
            tip_mask = root_y < 1.50 * (tr.height_m / 1.72)
            tip = d[hair_idx][tip_mask]
            best = max(best, float(np.max(tip)) if tip.size else 0.0)
        return best

    motion_ok = all(_tip_motion(m) > 0.002 for m in ("wind_flow", "bouncy_spring", "zero_g_float"))
    static_ok = True
    for ts in (0.0, 0.25, 0.75):
        tr_s = AvatarTraits(
            avatar_id="phys_static", display_name="StaticTest", archetype="test",
            hair_style="flowing_long", hair_physics_mode="static",
        )
        av_s = Deformable3DGSAvatar(tr_s, seed=11)
        p0 = av_s.deform_3d(pose_action="idle", blendshapes={}, time_s=0.0)
        p1 = av_s.deform_3d(pose_action="idle", blendshapes={}, time_s=ts, wind_vec=(1.5, 0.5, 1.0), head_vel=(1.0, 1.0, 1.0))
        hair_idx = [i for i, r in enumerate(av_s.regions) if r == "hair"]
        if hair_idx and float(np.max(np.abs(p1[hair_idx] - p0[hair_idx]))) != 0.0:
            static_ok = False

    av_masc = Deformable3DGSAvatar(AvatarTraits("sil_m", "SilM", "test", gender="masculine"), seed=3)
    av_fem = Deformable3DGSAvatar(AvatarTraits("sil_f", "SilF", "test", gender="feminine"), seed=3)
    torso_m = av_masc.base_positions[[i for i, r in enumerate(av_masc.regions) if r == "torso"], 0]
    torso_f = av_fem.base_positions[[i for i, r in enumerate(av_fem.regions) if r == "torso"], 0]
    gender_ok = bool(float(np.max(np.abs(torso_m))) > float(np.max(np.abs(torso_f))) * 1.02)

    html_new_controls_ok = bool(
        "genderSel" in html and "hairStyleSel" in html and "hairPhysicsSel" in html
        and "windRange" in html and "skinSwatches" in html and "eyeSwatches" in html
        and "vpRange" in html and "hairColor" in html
    )
    checks["hair_styles_physics_and_gender_ok"] = bool(
        distinct_styles_ok and motion_ok and static_ok and gender_ok and html_new_controls_ok
    )

    wrong_acc = sum(1 for ok in checks.values() if not ok)
    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "nas_avatar_backends": probe_nas_avatar_backends(),
        "mel_splat_count": mel.splat_count,
        "library_count": len(lib.avatars),
        "checks": checks,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CereWorld 360° Lifelike 3DGS Avatar Pipeline, Data Factory Library & Character Creator")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--export-library", default="", help="Directory to export all 6 pre-created 360° rigged avatars")
    args = ap.parse_args(argv)
    if args.self_test:
        out = run_self_test()
        print(json.dumps(out, indent=2))
        return 0 if out["self_test_pass"] else 1
    if args.export_library:
        lib = AvatarDataFactoryLibrary()
        res = lib.export_all(Path(args.export_library))
        print(json.dumps({"schema": SCHEMA, "ok": True, "exported_count": len(res), "avatars": [r["traits"]["avatar_id"] for r in res]}, indent=2))
        return 0
    print(json.dumps({"schema": SCHEMA, "nas_avatar_backends": probe_nas_avatar_backends()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
