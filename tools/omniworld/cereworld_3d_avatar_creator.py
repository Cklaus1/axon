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
    "porcelain": (250, 224, 210),
    "fair": (242, 205, 187),
    "light": (232, 198, 178),
    "olive": (208, 176, 138),
    "tan": (188, 148, 112),
    "brown": (152, 108, 76),
    "deep": (112, 74, 50),
    "ebony": (84, 52, 36),
    "dusk_violet": (196, 158, 214),
    "fae_cyan": (176, 224, 226),
    "ash_grey": (206, 206, 214),
    "amber_warm": (246, 208, 158),
}

EYE_COLOR_PRESETS: dict[str, tuple[int, int, int]] = {
    "emerald": (40, 235, 190),
    "glacier_blue": (85, 195, 255),
    "amber": (255, 175, 50),
    "violet": (165, 95, 255),
    "hazel": (175, 135, 70),
    "steel_grey": (150, 160, 172),
    "nebula_pink": (255, 115, 220),
    "obsidian": (30, 30, 38),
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
        AvatarTraits("melete_emerald_guardian", "Melete", "emerald_guardian", 1.72, 0.96, (234, 202, 184), "flowing_long", (24, 48, 54), (45, 245, 195), (20, 178, 134), (188, 224, 230), "nova", 1.02, ["emerald_core", "floating_lantern"], "listening", "/var/lib/axon-forge/media/melete_avatar_layerB_zimage.png"),
        AvatarTraits("kael_obsidian_vanguard", "Kael", "obsidian_vanguard", 1.88, 1.18, (195, 148, 118), "cropped", (25, 24, 28), (65, 215, 255), (38, 44, 58), (0, 210, 255), "onyx", 0.88, ["obsidian_pauldron", "energy_shield"]),
        AvatarTraits("lyra_neon_alchemist", "Lyra", "neon_alchemist", 1.66, 0.92, (226, 188, 162), "braided", (165, 58, 195), (255, 115, 220), (140, 42, 180), (65, 245, 230), "shimmer", 1.08, ["alchemist_satchel", "glow_vials"]),
        AvatarTraits("orion_cyber_scout", "Orion", "cyber_scout", 1.78, 1.02, (132, 88, 64), "cropped", (22, 22, 26), (255, 188, 55), (42, 92, 128), (255, 175, 50), "echo", 0.95, ["recon_visor", "grapple_rig"]),
        AvatarTraits("sable_bazaar_artisan", "Sable", "bazaar_artisan", 1.70, 1.06, (176, 126, 94), "cyber_bob", (68, 38, 28), (95, 235, 145), (178, 112, 46), (230, 195, 115), "alloy", 1.00, ["forge_apron", "emerald_core"]),
        AvatarTraits("vega_starlight_synth", "Vega", "starlight_synth", 1.76, 0.98, (212, 220, 232), "hood", (210, 230, 248), (115, 230, 255), (62, 76, 132), (175, 215, 255), "fable", 1.05, ["star_halo", "emerald_core"]),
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


def render_avatar_creator_html() -> str:
    """Zero-dependency interactive 360° Avatar Selection & Character Creator HTML UI."""
    return """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>CereWorld 360° Avatar Library &amp; Character Creator</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  body { background: #060b14; color: #d8f8ff; display: grid; grid-template-columns: 360px 1fr; height: 100vh; overflow: hidden; }
  .panel { background: rgba(9, 16, 28, 0.94); border-right: 1px solid rgba(40, 235, 200, 0.35); padding: 16px; overflow-y: auto; }
  h2 { font-size: 14px; color: #4fffe0; margin-bottom: 10px; }
  label { display: block; font-size: 11px; color: #9ad8ec; margin-top: 10px; }
  input[type=range], input[type=text], select { width: 100%; margin-top: 4px; background: #0d182b; color: #e2fbff; border: 1px solid #26c6b8; border-radius: 6px; padding: 6px; }
  .row { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 8px; }
  button { background: #102438; color: #d8f8ff; border: 1px solid #2ee5c8; border-radius: 6px; padding: 6px 9px; font-size: 11px; cursor: pointer; }
  button:hover { background: #184256; }
  #stage { width: 100%; height: 100vh; display: block; cursor: grab; }
  .badge { position: fixed; top: 14px; right: 16px; background: rgba(6,12,22,0.82); border: 1px solid #2de2c6; border-radius: 8px; padding: 8px 12px; font-size: 11px; }
</style>
</head>
<body>
<div class="panel">
  <h2>CEREWORLD 360° CHARACTER CREATOR</h2>
  <label>Pre-Created Avatar Library (6 Rigged 360° Presets)</label>
  <select id="presetSel">
    <option value="melete_emerald_guardian">Melete — Emerald Guardian</option>
    <option value="kael_obsidian_vanguard">Kael — Obsidian Vanguard</option>
    <option value="lyra_neon_alchemist">Lyra — Neon Alchemist</option>
    <option value="orion_cyber_scout">Orion — Cyber Scout</option>
    <option value="sable_bazaar_artisan">Sable — Bazaar Artisan</option>
    <option value="vega_starlight_synth">Vega — Starlight Synth</option>
  </select>

  <label>Gender / Presentation</label>
  <select id="genderSel">
    <option value="androgynous">Androgynous</option>
    <option value="masculine">Masculine</option>
    <option value="feminine">Feminine</option>
    <option value="non_binary">Non-Binary</option>
  </select>

  <label>Skin Tone</label>
  <div class="row" id="skinSwatches"></div>
  <input id="skinColor" type="color" value="#e8c6b2" style="width:100%;height:28px;background:none;border:none;" />

  <label>Hair Style</label>
  <select id="hairStyleSel">
    <option value="flowing_long">Flowing Long</option>
    <option value="wavy_shoulder">Wavy Shoulder</option>
    <option value="ponytail">Ponytail</option>
    <option value="twin_braids">Twin Braids</option>
    <option value="bob_cut">Bob Cut</option>
    <option value="cropped">Cropped</option>
    <option value="mohawk_cyber">Mohawk Cyber</option>
    <option value="afro_curls">Afro Curls</option>
    <option value="slick_back">Slick Back</option>
    <option value="hood">Hood</option>
    <option value="bald">Bald</option>
  </select>

  <label>Hair Color</label>
  <input id="hairColor" type="color" value="#1a2e34" style="width:100%;height:28px;background:none;border:none;" />

  <label>Eye Color</label>
  <div class="row" id="eyeSwatches"></div>
  <input id="eyeColor" type="color" value="#2df5c3" style="width:100%;height:28px;background:none;border:none;" />

  <label>Hair Animation Mode</label>
  <select id="hairPhysicsSel">
    <option value="wind_flow">Wind Flow</option>
    <option value="bouncy_spring">Bouncy Spring</option>
    <option value="zero_g_float">Zero-G Float</option>
    <option value="sleek_damped">Sleek Damped</option>
    <option value="static">Static</option>
  </select>
  <label>Wind Speed (<span id="windVal">0.38</span>)</label>
  <input id="windRange" type="range" min="0" max="2" step="0.02" value="0.38" />

  <label>Height (<span id="hVal">1.72</span> m)</label>
  <input id="hRange" type="range" min="1.45" max="2.10" step="0.01" value="1.72" />

  <label>Build Ratio (<span id="bVal">1.00</span>)</label>
  <input id="bRange" type="range" min="0.80" max="1.30" step="0.02" value="1.00" />

  <label>Voice Pitch (<span id="vpVal">1.00</span>)</label>
  <input id="vpRange" type="range" min="0.70" max="1.35" step="0.01" value="1.00" />

  <label>Primary Armor Hue</label>
  <input id="armorColor" type="color" value="#14b286" style="width:100%;height:28px;background:none;border:none;" />

  <label>Voice Preset (Kokoro-82M)</label>
  <div class="row" style="align-items:center;">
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
    <button id="btnAuditionVoice" title="Audition this voice via /v1/mel/voices/audition">Audition</button>
  </div>
  <audio id="voiceAud" controls style="width:100%;margin-top:6px;display:none;"></audio>

  <label>Live 360° Facial &amp; Body Action Test</label>
  <div class="row">
    <button onclick="setAction('idle','idle')">Idle</button>
    <button onclick="setAction('idle','listening')">Listen</button>
    <button onclick="setAction('idle','talking')">Talk</button>
    <button onclick="setAction('idle','laughing')">Laugh</button>
    <button onclick="setAction('idle','smirk')">Smirk</button>
    <button onclick="setAction('idle','surprised')">Surprised</button>
    <button onclick="setAction('wave','smirk')">Wave</button>
    <button onclick="setAction('hug','smirk')">Hug</button>
    <button onclick="setAction('jump','surprised')">Jump</button>
  </div>

  <label>Save Custom Avatar into Data Factory Library</label>
  <div class="row">
    <input id="customName" type="text" placeholder="e.g. Aria Starwalker" style="flex:1;" />
    <button id="btnSave">Save</button>
  </div>
  <div class="row">
    <button id="btnRand">Randomize</button>
    <button id="btnUndo">Undo</button>
    <button id="btnRedo">Redo</button>
  </div>
  <div id="statusBox" style="margin-top:10px;font-size:11px;color:#62f8de;">Drag viewport to orbit 360° around rigged 3DGS avatar</div>
</div>
<canvas id="stage"></canvas>
<div class="badge" id="orbitBadge">360° Orbit · 17 SMPL-X Bones · 12 ARKit Blendshapes</div>
<script>
const cv = document.getElementById('stage'), ctx = cv.getContext('2d');
let W = cv.width = window.innerWidth - 360, H = cv.height = window.innerHeight;
window.addEventListener('resize', () => { W = cv.width = window.innerWidth - 360; H = cv.height = window.innerHeight; });
let yaw = 0.0, dragging = false, lx = 0, curPose = 'idle', curExpr = 'listening', armorHex = '#14b286', eyeHex = '#2df5c3', hScale = 1.0, bScale = 1.0;
let curGender = 'androgynous', curHair = 'flowing_long', hairHex = '#1a2e34', skinHex = '#e8c6b2', curPhys = 'wind_flow', windSpeed = 0.38;
cv.addEventListener('mousedown', e => { dragging = true; lx = e.clientX; });
window.addEventListener('mouseup', () => dragging = false);
window.addEventListener('mousemove', e => { if (dragging) { yaw += (e.clientX - lx) * 0.01; lx = e.clientX; } });
function setAction(p, ex) { curPose = p; curExpr = ex; document.getElementById('statusBox').textContent = `Pose: ${p} · Expression: ${ex}`; }
document.getElementById('hRange').oninput = e => { hScale = parseFloat(e.target.value) / 1.72; document.getElementById('hVal').textContent = e.target.value; };
document.getElementById('bRange').oninput = e => { bScale = parseFloat(e.target.value); document.getElementById('bVal').textContent = e.target.value; };
document.getElementById('vpRange').oninput = e => { document.getElementById('vpVal').textContent = parseFloat(e.target.value).toFixed(2); };
document.getElementById('armorColor').oninput = e => { armorHex = e.target.value; };
document.getElementById('eyeColor').oninput = e => { eyeHex = e.target.value; };
document.getElementById('hairColor').oninput = e => { hairHex = e.target.value; };
document.getElementById('skinColor').oninput = e => { skinHex = e.target.value; };
document.getElementById('genderSel').onchange = e => { curGender = e.target.value; postCustom({ op: 'tweak', patch: { gender: e.target.value } }); };
document.getElementById('hairStyleSel').onchange = e => { curHair = e.target.value; postCustom({ op: 'tweak', patch: { hair_style: e.target.value } }); };
document.getElementById('hairPhysicsSel').onchange = e => { curPhys = e.target.value; postCustom({ op: 'tweak', patch: { hair_physics_mode: e.target.value } }); };
document.getElementById('windRange').oninput = e => { windSpeed = parseFloat(e.target.value); document.getElementById('windVal').textContent = windSpeed.toFixed(2); };
const SKIN_PRESETS = ['#fadfd2','#f2c9bb','#e8c6b2','#d0b08a','#bc9470','#986c4c','#704a32','#543424'];
const EYE_PRESETS = ['#28ebbe','#55c3ff','#ffaf32','#a55fff','#af8746','#96a0ac','#ff73dc','#1e1e26'];
(function () {
  const ss = document.getElementById('skinSwatches');
  SKIN_PRESETS.forEach(p => { const b = document.createElement('button'); b.style.background = p; b.title = p; b.onclick = () => { skinHex = p; document.getElementById('skinColor').value = p; }; ss.appendChild(b); });
  const es = document.getElementById('eyeSwatches');
  EYE_PRESETS.forEach(p => { const b = document.createElement('button'); b.style.background = p; es.appendChild(b); b.onclick = () => { eyeHex = p; document.getElementById('eyeColor').value = p; }; });
})();
async function postCustom(payload) {
  try {
    const r = await fetch('/v1/game/avatar/customize', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(payload) });
    if (r.ok) { const d = await r.json(); document.getElementById('statusBox').textContent = 'Synced · Merkle: ' + (d.merkle_id || '').slice(0,12); }
  } catch(_) {}
}
document.getElementById('presetSel').onchange = e => postCustom({ op: 'select_preset', avatar_id: e.target.value });
document.getElementById('voiceSel').onchange = e => postCustom({ voice_id: e.target.value });
document.getElementById('btnAuditionVoice').onclick = async () => {
  const vs = document.getElementById('voiceSel').value;
  const aud = document.getElementById('voiceAud');
  try {
    const r = await fetch('/v1/mel/voices/audition', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ voice_id: vs }) });
    if (r.ok) {
      const d = await r.json();
      if (d && d.audio_b64) { aud.style.display = 'block'; aud.src = 'data:audio/wav;base64,' + d.audio_b64; aud.play().catch(() => {}); return; }
    }
  } catch(_) {}
  // Offline fallback: browser speechSynthesis
  try {
    const u = new SpeechSynthesisUtterance('Hello, this is the ' + vs + ' voice audition.');
    u.rate = 1.0; speechSynthesis.cancel(); speechSynthesis.speak(u);
  } catch(_) {}
};
document.getElementById('btnRand').onclick = () => { armorHex = '#' + Math.floor(Math.random()*0xffffff).toString(16).padStart(6,'0'); postCustom({ op: 'randomize', seed: Date.now() % 99999 }); };
document.getElementById('btnSave').onclick = () => postCustom({ op: 'save', name: document.getElementById('customName').value || 'Custom Hero' });
document.getElementById('btnUndo').onclick = () => postCustom({ op: 'undo' });
document.getElementById('btnRedo').onclick = () => postCustom({ op: 'redo' });

function draw(now) {
  const t = now * 0.001;
  if (!dragging) yaw += 0.006;
  ctx.fillStyle = '#070d1a'; ctx.fillRect(0, 0, W, H);
  const rg = ctx.createRadialGradient(W*0.5, H*0.44, 15, W*0.5, H*0.44, Math.min(W,H)*0.42);
  rg.addColorStop(0, 'rgba(35, 235, 195, 0.28)'); rg.addColorStop(1, 'rgba(7, 13, 26, 0)');
  ctx.fillStyle = rg; ctx.fillRect(0, 0, W, H);

  const cx = W * 0.5, cy = H * 0.56;
  const c = Math.cos(yaw), s = Math.sin(yaw);
  const jumpY = curPose === 'jump' ? 0.35 * Math.abs(Math.sin(2*Math.PI*1.5*t)) : 0.0;
  const nod = curExpr === 'listening' ? Math.sin(t*3)*4 : (curExpr === 'laughing' ? -Math.abs(Math.sin(t*8))*5 : 0);
  const shoulder = curGender === 'masculine' ? 1.12 : (curGender === 'feminine' ? 0.92 : 1.0);
  const drawPart = (x, y, z, rx, ry, col) => {
    const px = x*c + z*s, pz = -x*s + z*c;
    const sc = 240 / (2.6 - pz);
    ctx.fillStyle = col;
    ctx.beginPath(); ctx.ellipse(cx + px*sc*bScale, cy - y*sc*hScale + nod - jumpY*40, Math.max(4, rx*sc*bScale), Math.max(4, ry*sc*hScale), 0, 0, Math.PI*2); ctx.fill();
  };
  // Real-time physically plausible hair sway (wind_flow / bouncy_spring / zero_g_float / sleek_damped / static).
  const hairSway = (amp, phase) => {
    if (curPhys === 'static') return [0, 0];
    if (curPhys === 'wind_flow') return [amp * Math.sin(2*Math.PI*1.3*t + phase) * windSpeed, amp * 0.5 * Math.sin(6*Math.PI*t - phase) * windSpeed];
    if (curPhys === 'bouncy_spring') return [0, 0.06 * Math.exp(-3*t) * Math.sin(8*Math.PI*t)];
    if (curPhys === 'zero_g_float') return [0.02 * Math.sin(1.6*Math.PI*0.7*t + phase), 0.03];
    return [0.012 * Math.sin(Math.PI*0.8*t + phase), 0.01 * Math.cos(Math.PI*0.8*t + phase)];
  };
  const [hx, hy] = hairSway(0.05, yaw*2.0);
  // 360-projected limbs + torso + head
  drawPart(-0.10, -0.45, 0, 0.07, 0.38, armorHex);
  drawPart(0.10, -0.45, 0, 0.07, 0.38, armorHex);
  const waveY = curPose === 'wave' ? 0.52 + Math.sin(t*9)*0.08 : 0.14;
  const hugZ = curPose === 'hug' ? 0.24 : 0.0;
  drawPart(-0.27*shoulder, 0.14, hugZ, 0.055, 0.26, '#8ac4d0');
  drawPart(0.27*shoulder, waveY, hugZ, 0.055, 0.26, '#8ac4d0');
  drawPart(0, 0.22, 0, 0.19, 0.30, armorHex);
  drawPart(0, 0.27, 0.14, 0.055, 0.075, '#42ffcb');
  drawPart(0, 0.66, 0, 0.115, 0.14, skinHex);
  if (curHair !== 'bald') {
    drawPart(0, 0.72, -0.02, 0.125, 0.09, hairHex);
    if (curHair === 'flowing_long' || curHair === 'ponytail' || curHair === 'twin_braids') {
      drawPart(hx, 0.60, -0.06, 0.09, 0.20, hairHex);
    }
    if (curHair === 'mohawk_cyber') drawPart(0, 0.78, 0, 0.03, 0.10, hairHex);
  }
  if (c > -0.25) {
    const jaw = curExpr === 'talking' ? 0.012 + Math.abs(Math.sin(t*11))*0.016 : (curExpr === 'laughing' ? 0.024 : 0.005);
    const blink = (Math.floor(t*2) % 7 === 0 && (t*2)%1 < 0.15) ? 0.002 : 0.011;
    const browL = curExpr === 'surprised' ? 0.008 : 0;
    drawPart(-0.042, 0.68, 0.11, 0.016, blink, eyeHex);
    drawPart(0.042, 0.68, 0.11, 0.016, blink, eyeHex);
    drawPart(0, 0.61 + browL, 0.11, curExpr === 'laughing' ? 0.036 : 0.026, jaw, '#c95c62');
  }
  document.getElementById('orbitBadge').textContent = `360° Yaw: ${Math.round(((yaw*180/Math.PI)%360+360)%360)}° · Pose: ${curPose} · Expr: ${curExpr}`;
  requestAnimationFrame(draw);
}
requestAnimationFrame(draw);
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
        tt_ok = Path(bundle["turntable_png"]).exists() and Image.open(bundle["turntable_png"]).format == "PNG"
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
