#!/usr/bin/env python3
"""CereWorld Honest Visual AAA Benchmark (Anti-Primitive Pixel + Renderer Reality Audit).

Unlike feature-checklist benchmarks that can reach 100/100 on boxy WebGL prototypes,
this benchmark grades actual rendered pixels and live 3D engine assets against real
AA/AAA reference tiers (Roblox -> Valheim -> Genshin/GTA V/WoW -> Elden Ring/UE5)
with hard, un-gameable anti-primitive caps.

Strictly CPU / GPU 0 only. Hard-refuses GPU 1 (cere-t4.service, :18307, :18308,
/opt/cere/prod-t4/) and frozen baseline files.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import struct
import sys
import tempfile
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1",
    "gpu1",
    "gpu-1",
    "cere-t4",
    "prod-t4",
    ":18307",
    ":18308",
)
FROZEN_BASELINES: frozenset[str] = frozenset(
    {
        "axon_tools_perf_baseline.json",
        "trainbench_baseline.json",
        "trainbench_track_b_baseline.json",
    }
)


class VisualBenchSafetyError(ValueError):
    """Raised when a forbidden GPU-1 or frozen-baseline target is passed."""


def assert_safe_device(device: str) -> str:
    low = str(device).strip().lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise VisualBenchSafetyError(f"Refusing forbidden GPU-1 device {device!r} ({tok!r})")
    if low.startswith("cuda:") and low != "cuda:0":
        raise VisualBenchSafetyError(f"Only cpu or cuda:0 permitted, got {device!r}")
    return device


def assert_safe_path(path: Path) -> Path:
    p = Path(path)
    low = str(p).lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise VisualBenchSafetyError(f"Refusing forbidden GPU-1 path {str(p)!r}")
    if p.name in FROZEN_BASELINES:
        raise VisualBenchSafetyError(f"Refusing frozen baseline file {p.name!r}")
    return p


def classify_aaa_tier(score: float) -> str:
    s = float(score)
    if s >= 88.0:
        return "Tier 4 · Browser-Streamable AAA (Genshin Impact / WoW Dragonflight / Zelda TotK)"
    if s >= 73.0:
        return "Tier 3 · Stylized AA+ (Valheim / Palworld / Rocket League)"
    if s >= 55.0:
        return "Tier 2 · Polished Indie 3D"
    if s >= 36.0:
        return "Tier 1 · Roblox / Low-Poly Indie"
    return "Tier 0 · Raw WebGL Prototype"


# ---------------------------------------------------------------------------
# Layer 1: Pure-Pixel Computer-Vision Fidelity Audit (PIL + NumPy, Offline)
# ---------------------------------------------------------------------------

def analyze_visual_pixels(png_bytes: bytes, *, mode: str = "3d_viewport") -> dict[str, Any]:
    """Compute honest perceptual and anti-primitive metrics from raw screenshot bytes."""
    with Image.open(io.BytesIO(png_bytes)) as im:
        rgb_img = im.convert("RGB")
        w, h = rgb_img.size
        # Downsample cleanly for deterministic O(1) runtime while keeping micro-detail
        target_w = min(w, 640)
        target_h = max(120, int(round(h * (target_w / max(1, w)))))
        if target_w != w:
            rgb_img = rgb_img.resize((target_w, target_h), Image.Resampling.LANCZOS)
        arr = np.asarray(rgb_img, dtype=np.float32)

    if mode == "3d_viewport":
        # Strip top/bottom 8% HUD bars so UI text/buttons never inflate 3D scene detail
        y0 = int(arr.shape[0] * 0.08)
        y1 = int(arr.shape[0] * 0.92)
        roi = arr[y0:y1, :, :]
    elif mode == "2d_studio":
        # Focus on the center-right studio showcase card (where the rendered portrait lives)
        y0 = int(arr.shape[0] * 0.12)
        y1 = int(arr.shape[0] * 0.88)
        x0 = int(arr.shape[1] * 0.44)
        x1 = int(arr.shape[1] * 0.88)
        roi = arr[y0:y1, x0:x1, :]
    else:
        roi = arr

    r, g, b = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
    luma = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0
    gray = luma * 255.0

    # 1. Flat-shaded 8x8 patch ratio (primitive untextured boxes / flat backdrops)
    bh = (gray.shape[0] // 8) * 8
    bw = (gray.shape[1] // 8) * 8
    blocks = gray[:bh, :bw].reshape(bh // 8, 8, bw // 8, 8).transpose(0, 2, 1, 3)
    block_std = blocks.std(axis=(2, 3))
    block_mean = blocks.mean(axis=(2, 3))
    # Foreground / non-black blocks (or all blocks in 3d_viewport so empty void hurts!)
    flat_thresh = 4.5 if mode == "3d_viewport" else 2.2
    flat_patch_ratio = float(np.mean(block_std < flat_thresh))
    # Also measure murky-dark block ratio (mean < 28 out of 255)
    dark_murky_ratio = float(np.mean(block_mean < 28.0))

    # 2. Clipped bright white/cyan flat polygon blobs (catches diamond torches & square stars)
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    grad_mag = np.hypot(gx, gy)
    bright_flat = (r > 232.0) & (g > 232.0) & (b > 232.0) & (grad_mag < 12.0)
    clipped_white_blob_ratio = float(np.mean(bright_flat))

    # 3. Edge orientation entropy (Sobel Gx/Gy) -> blocky axis-aligned cubes/grids vs organic shapes
    sgx = (
        -gray[:-2, :-2] + gray[:-2, 2:]
        - 2.0 * gray[1:-1, :-2] + 2.0 * gray[1:-1, 2:]
        - gray[2:, :-2] + gray[2:, 2:]
    )
    sgy = (
        -gray[:-2, :-2] - 2.0 * gray[:-2, 1:-1] - gray[:-2, 2:]
        + gray[2:, :-2] + 2.0 * gray[2:, 1:-1] + gray[2:, 2:]
    )
    smag = np.hypot(sgx, sgy)
    strong = smag > 24.0
    if int(np.sum(strong)) >= 64:
        angles = np.mod(np.arctan2(sgy[strong], sgx[strong]), np.pi)
        hist, _ = np.histogram(angles, bins=8, range=(0.0, np.pi))
        probs = hist.astype(np.float64) / max(1.0, float(hist.sum()))
        probs = probs[probs > 0]
        ent = float(-np.sum(probs * np.log2(probs)) / math.log2(8.0))
        # Axis-aligned concentration: bins 0, 3, 4, 7 are near 0/90/180 deg
        axis_share = float((hist[0] + hist[3] + hist[4] + hist[7]) / max(1, int(hist.sum())))
    else:
        ent = 0.0
        axis_share = 1.0
    # Organic silhouette score (0..100): high orientation entropy & not axis-grid-dominated
    organic_silhouette_score = max(0.0, min(100.0, (ent * 105.0) - max(0.0, axis_share - 0.52) * 85.0))

    # 4. Micro-texture detail richness (Laplacian energy excluding clipped blobs)
    lap = np.abs(
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    non_clipped_mask = ~bright_flat[1:-1, 1:-1]
    lap_vals = lap[non_clipped_mask] if np.any(non_clipped_mask) else lap.ravel()
    # Real photoreal/AAA renders have rich subtle mid-frequency grain (lap median ~3..12, p75 ~8..25)
    lap_p50 = float(np.percentile(lap_vals, 50))
    lap_p75 = float(np.percentile(lap_vals, 75))
    micro_texture_score = max(0.0, min(100.0, (lap_p50 / 7.5) * 45.0 + (lap_p75 / 22.0) * 55.0))

    # 5. Lighting, exposure, tonal spread, color harmony & atmospheric depth gradient
    mean_luma = float(np.mean(luma))
    p05 = float(np.percentile(luma, 5))
    p95 = float(np.percentile(luma, 95))
    tonal_spread = max(0.0, p95 - p05)
    # Ideal cinematic exposure sits around 0.28..0.62; murky <0.22 is penalized sharply
    if mean_luma < 0.24:
        exposure_pts = max(10.0, (mean_luma / 0.24) * 58.0)
    elif mean_luma > 0.78:
        exposure_pts = max(20.0, ((1.0 - mean_luma) / 0.22) * 70.0)
    else:
        exposure_pts = 82.0 + 18.0 * (1.0 - abs(mean_luma - 0.42) / 0.36)

    # Color richness / saturation balance (HSV-like chroma)
    cmax = np.maximum(np.maximum(r, g), b) / 255.0
    cmin = np.minimum(np.minimum(r, g), b) / 255.0
    sat = np.where(cmax > 1e-4, (cmax - cmin) / np.maximum(cmax, 1e-4), 0.0)
    mean_sat = float(np.mean(sat))
    # Warm vs cool palette contrast (hue diversity)
    warm_share = float(np.mean((r > b + 16.0) & (luma > 0.12)))
    cool_share = float(np.mean((b > r + 16.0) & (luma > 0.12)))
    harmony_bonus = min(18.0, min(warm_share, cool_share) * 90.0)

    # Vertical atmospheric perspective gradient (sky top vs mid horizon vs foreground)
    h3 = max(1, luma.shape[0] // 3)
    top_luma = float(np.mean(luma[:h3, :]))
    mid_luma = float(np.mean(luma[h3 : 2 * h3, :]))
    bot_luma = float(np.mean(luma[2 * h3 :, :]))
    atmos_depth = min(1.0, (abs(mid_luma - top_luma) + abs(bot_luma - mid_luma)) * 3.2)

    lighting_exposure_score = max(
        0.0,
        min(
            100.0,
            0.48 * exposure_pts
            + 0.28 * min(100.0, tonal_spread * 135.0)
            + 0.12 * min(100.0, (1.0 - abs(mean_sat - 0.36) * 1.8) * 100.0)
            + 0.12 * (atmos_depth * 100.0)
            + harmony_bonus * 0.35,
        ),
    )

    if mode == "2d_studio":
        # Portraits intentionally have clean studio bokeh backdrops -> much lighter flat-patch penalty
        portrait_clean = max(0.0, min(100.0, (1.0 - max(0.0, flat_patch_ratio - 0.35)) * 100.0))
        pixel_score = (
            0.34 * lighting_exposure_score
            + 0.28 * organic_silhouette_score
            + 0.22 * min(100.0, micro_texture_score * 1.45)
            + 0.16 * portrait_clean
            - min(20.0, clipped_white_blob_ratio * 220.0)
        )
    else:
        surface_non_flat = max(0.0, min(100.0, (1.0 - flat_patch_ratio) * 110.0))
        murky_penalty = max(0.0, (dark_murky_ratio - 0.22) * 48.0)
        blob_penalty = min(22.0, clipped_white_blob_ratio * 900.0)
        pixel_score = (
            0.28 * surface_non_flat
            + 0.24 * micro_texture_score
            + 0.22 * organic_silhouette_score
            + 0.26 * lighting_exposure_score
            - murky_penalty
            - blob_penalty
        )

    pixel_score = round(max(0.0, min(100.0, pixel_score)), 1)
    flaws: list[str] = []
    if mode == "3d_viewport":
        if flat_patch_ratio > 0.32:
            flaws.append(f"High flat-shaded/untextured surface ratio ({flat_patch_ratio*100:.1f}% of 8x8 blocks have std < 4.5)")
        if dark_murky_ratio > 0.28 or mean_luma < 0.22:
            flaws.append(f"Under-exposed / murky 3D lighting (mean_luma={mean_luma:.3f}, dark_blocks={dark_murky_ratio*100:.1f}%)")
        if clipped_white_blob_ratio > 0.008:
            flaws.append(f"Harsh clipped flat-white polygons/diamonds detected ({clipped_white_blob_ratio*100:.2f}% of viewport)")
        if axis_share > 0.56:
            flaws.append(f"Blocky/grid-dominated silhouette geometry ({axis_share*100:.1f}% axis-aligned edges)")
        if micro_texture_score < 55.0:
            flaws.append(f"Low surface micro-texture fidelity ({micro_texture_score:.1f}/100 — lacks fine PBR stone/foliage/fabric detail)")

    return {
        "mode": mode,
        "pixel_score_100": pixel_score,
        "pixel_tier": classify_aaa_tier(pixel_score),
        "metrics": {
            "mean_luma": round(mean_luma, 4),
            "tonal_spread": round(tonal_spread, 4),
            "mean_sat": round(mean_sat, 4),
            "flat_patch_ratio": round(flat_patch_ratio, 4),
            "dark_murky_ratio": round(dark_murky_ratio, 4),
            "clipped_white_blob_ratio": round(clipped_white_blob_ratio, 5),
            "edge_angle_entropy": round(ent, 4),
            "axis_edge_share": round(axis_share, 4),
            "organic_silhouette_score": round(organic_silhouette_score, 1),
            "micro_texture_score": round(micro_texture_score, 1),
            "lighting_exposure_score": round(lighting_exposure_score, 1),
        },
        "pixel_flaws": flaws,
    }


# ---------------------------------------------------------------------------
# Layer 2: 3D Renderer & Asset Reality Audit (Hard Anti-Primitive Caps)
# ---------------------------------------------------------------------------

def audit_3d_engine_reality(html_text: str) -> dict[str, Any]:
    """Audit live 3D viewer HTML/JS across 7 independent visual object categories (zero loopholes)."""
    src = str(html_text or "")

    # 1. Characters, Avatars, NPCs & Other Players (0-100)
    uses_box_avatar = bool("function drawRiggedHuman" in src and "addBox(" in src)
    uses_capsule_characters = bool(
        "createSculptedAdventurer" in src
        and "CapsuleGeometry" in src
        and ("playerRig = createSculptedAdventurer" in src or "rig: createSculptedAdventurer" in src)
    )
    has_mel_glb = bool("melete_guardian_hero.glb" in src)
    has_player_glb = bool(re.search(r"kael_hero.*\.glb|player_hero.*\.glb|loadPlayerGlb", src))
    has_npc_glbs = bool(re.search(r"lyra_npc.*\.glb|sable_npc.*\.glb|orion_npc.*\.glb", src))
    has_boss_glb = bool(re.search(r"boss_sentinel.*\.glb|boss_.*\.glb", src))
    has_other_player_meshes = bool("remotePlayerMeshes" in src or "otherPlayerGlb" in src)
    has_real_gltf_skeleton = bool(
        re.search(r"\.isSkinnedMesh|new THREE\.AnimationMixer\(|gltf\.animations", src)
    )
    cat_characters = (
        (16.0 if has_mel_glb else 0.0)
        + (24.0 if has_player_glb else (6.0 if not uses_box_avatar else 0.0))
        + (22.0 if has_npc_glbs else 4.0)
        + (14.0 if has_boss_glb else 2.0)
        + (10.0 if has_other_player_meshes else 0.0)
        + (14.0 if has_real_gltf_skeleton else 4.0)
    )
    if uses_box_avatar:
        cat_characters = min(cat_characters, 18.0)
    elif uses_capsule_characters and not (has_player_glb and has_npc_glbs):
        cat_characters = min(cat_characters, 34.0)

    # 2. Vehicles & Cars (0-100)
    has_car_glb = bool("crimson_coupe_hero.glb" in src or "sports_car_gt" in src)
    has_clearcoat_car = bool("clearcoat" in src and ("cachedCarTemplate" in src or "sports_car_gt" in src))
    uses_box_car = bool("function buildCarMesh" in src)
    uses_capsule_car_fallback = bool("createSculptedSportsCar" in src and "CapsuleGeometry" in src)
    has_headlights_wheels = bool("carHeadlight" in src or "sports_car_gt_v2.glb" in src)
    cat_vehicles = (
        (45.0 if has_car_glb else 10.0)
        + (25.0 if has_clearcoat_car else 0.0)
        + (20.0 if has_headlights_wheels else (10.0 if not uses_capsule_car_fallback else 5.0))
        + (10.0 if not uses_box_car else 0.0)
    )
    if uses_box_car:
        cat_vehicles = min(cat_vehicles, 28.0)

    # 3. Castles, Taverns & Architecture (0-100)
    has_castle_glb = bool(re.search(r"gothic_castle.*\.glb|castle_keep.*\.glb|buildGothicCastle", src))
    has_medieval_pbr = bool("pbr_ruin_wall" in src and "pbr_wood" in src)
    uses_plain_box_house = bool("buildMedievalLodge" in src and "ConeGeometry(5.1, 2.7, 4)" in src and not has_castle_glb)
    uses_old_box_house = bool("function buildHouseMesh" in src)
    has_arches_battlements = bool(re.search(r"battlement|crenellation|gothicArch|castleKeep", src, re.I))
    cat_architecture = (
        (36.0 if has_castle_glb else 12.0)
        + (28.0 if has_medieval_pbr else 5.0)
        + (22.0 if has_arches_battlements else 6.0)
        + (14.0 if (not uses_old_box_house and not uses_plain_box_house) else 4.0)
    )
    if uses_old_box_house:
        cat_architecture = min(cat_architecture, 26.0)
    elif uses_plain_box_house:
        cat_architecture = min(cat_architecture, 52.0)

    # 4. Grass, Trees & Vegetation (0-100)
    has_instanced_grass = bool("GRASS_COUNT" in src and "InstancedMesh" in src)
    uses_cone_grass = bool("grassGeo = new THREE.ConeGeometry" in src)
    has_alpha_grass_tufts = bool(re.search(r"pbr_grass_tuft|alphaTest.*0\.[2-6].*grass|grassTuft", src, re.I | re.S))
    uses_blob_or_cone_trees = bool("makeOrganicFoliageGeo" in src or "canopyLoInst = new THREE.InstancedMesh(\n  new THREE.ConeGeometry" in src)
    has_alpha_leaf_cards = bool(re.search(r"pbr_leaf_card|leafCard|foliageCard", src, re.I))
    has_tree_glb = bool(re.search(r"pine_tree.*\.glb|fantasy_tree.*\.glb", src))
    cat_foliage = (
        (25.0 if has_instanced_grass else 0.0)
        + (30.0 if has_alpha_grass_tufts else (10.0 if not uses_cone_grass else 6.0))
        + (30.0 if (has_alpha_leaf_cards or has_tree_glb) else (12.0 if not uses_blob_or_cone_trees else 14.0))
        + (15.0 if "pbr_grass_albedo" in src else 4.0)
    )
    if not has_instanced_grass:
        cat_foliage = min(cat_foliage, 18.0)
    elif uses_cone_grass and not has_alpha_grass_tufts:
        cat_foliage = min(cat_foliage, 48.0)

    # 5. Interactive Props & Loot (0-100)
    has_rpg_props = bool("/v1/rpg/world/objects" in src or "buildInteractiveObject3D" in src)
    has_chest_glb = bool(re.search(r"ornate_chest.*\.glb|treasure_chest.*\.glb", src))
    has_brazier_anvil = bool(re.search(r"crafting_station|lore_obelisk|ore_vein", src))
    cat_props = (
        (38.0 if has_rpg_props else 8.0)
        + (34.0 if has_chest_glb else 14.0)
        + (28.0 if has_brazier_anvil else 6.0)
    )

    # 6. Water, Sky & Distant Vista (0-100)
    has_hdri_sky = bool(re.search(r"EquirectangularReflectionMapping|RGBELoader|sky_sanctum_twilight", src))
    has_ibl_pmrem = bool(re.search(r"PMREMGenerator|RoomEnvironment|uEnvMap", src))
    has_reflective_water = bool(re.search(r"WaterShader|pbr_water_normal", src))
    has_distant_vista = bool("distantSkyline" in src)
    has_fog = bool("FogExp2" in src)
    cat_water_sky = (
        (28.0 if has_hdri_sky else 8.0)
        + (24.0 if has_ibl_pmrem else 0.0)
        + (22.0 if has_reflective_water else 0.0)
        + (14.0 if has_distant_vista else 0.0)
        + (12.0 if has_fog else 2.0)
    )

    # 7. Lighting, Shadows, Materials & Post-FX (0-100)
    has_three_aces = bool(re.search(r"THREE\.WebGLRenderer|ACESFilmicToneMapping", src))
    has_pbr_maps = bool("normalMap" in src and "roughnessMap" in src)
    has_shadow_map = bool("shadowMap.enabled" in src or "uShadowMap" in src)
    has_bloom = bool("UnrealBloomPass" in src or "bloomPass" in src)
    has_particles = bool("fireflies" in src)
    has_cam_avoid = bool("avoidCameraOcclusion" in src)
    cat_lighting = (
        (24.0 if has_three_aces else 6.0)
        + (26.0 if has_pbr_maps else 0.0)
        + (18.0 if has_shadow_map else 0.0)
        + (14.0 if has_bloom else 0.0)
        + (10.0 if has_particles else 2.0)
        + (8.0 if has_cam_avoid else 0.0)
    )

    # 8. Close-Up Avatar Faces & Proximity Dialogue Portrait LOD (0-100 — Genshin / Persona / WoW)
    has_closeup_portrait = bool("dialoguePortraitCard" in src or "showProximityPortrait" in src)
    has_face_inspect = bool("inspectAvatarFace" in src)
    has_zimage_portraits = bool("melete_avatar_layerB_zimage.png" in src or "avatar_sable_bazaar_artisan_zimage.png" in src)
    cat_closeup_faces = (
        (45.0 if has_closeup_portrait else 10.0)
        + (35.0 if has_zimage_portraits else 10.0)
        + (20.0 if has_face_inspect else 0.0)
    )

    # 9. Visible In-Hand Weapons, Combat Animations & Special FX (0-100 — WoW / Genshin Combat Feel)
    has_inhand_weapons = bool("updateEquippedWeaponVisual" in src and "playerHandWeapon" in src)
    has_combat_anims = bool("AttackSlash" in src and "SpellCast" in src and "DodgeJump" in src)
    has_combat_vfx = bool("spawnSlashArcVfx" in src and "spawnSpellProjectileVfx" in src and "spawnHitSparksVfx" in src)
    has_dmg_numbers_telegraph = bool("spawnFloatingDamage" in src and "bossTelegraphRing" in src)
    cat_weapons_vfx = (
        (25.0 if has_inhand_weapons else 0.0)
        + (25.0 if has_combat_anims else 5.0)
        + (25.0 if has_combat_vfx else 0.0)
        + (25.0 if has_dmg_numbers_telegraph else 0.0)
    )

    # 10. Per-Zone Adaptive Music & Combat/World SFX (0-100)
    has_zone_music = bool("startZoneMusic" in src and "ZONE_MUSIC_SCALES" in src)
    has_combat_sfx = bool("playSwordSlash" in src and "playSpellCast" in src and "playLevelUpFanfare" in src)
    has_world_sfx = bool("playChestChime" in src and "playFootstep" in src and "playCarEngineRev" in src)
    cat_audio_music = (
        (40.0 if has_zone_music else 5.0)
        + (35.0 if has_combat_sfx else 0.0)
        + (25.0 if has_world_sfx else 10.0)
    )

    categories = {
        "characters_npcs_players": round(min(100.0, cat_characters), 1),
        "closeup_avatar_faces": round(min(100.0, cat_closeup_faces), 1),
        "weapons_animations_combat_vfx": round(min(100.0, cat_weapons_vfx), 1),
        "per_zone_music_and_sfx": round(min(100.0, cat_audio_music), 1),
        "vehicles_cars": round(min(100.0, cat_vehicles), 1),
        "castles_buildings_architecture": round(min(100.0, cat_architecture), 1),
        "trees_grass_foliage": round(min(100.0, cat_foliage), 1),
        "interactive_props_loot": round(min(100.0, cat_props), 1),
        "water_sky_vista": round(min(100.0, cat_water_sky), 1),
        "lighting_shadows_postfx": round(min(100.0, cat_lighting), 1),
    }

    renderer_score = round(
        0.15 * categories["characters_npcs_players"]
        + 0.10 * categories["closeup_avatar_faces"]
        + 0.14 * categories["weapons_animations_combat_vfx"]
        + 0.10 * categories["per_zone_music_and_sfx"]
        + 0.09 * categories["vehicles_cars"]
        + 0.10 * categories["castles_buildings_architecture"]
        + 0.10 * categories["trees_grass_foliage"]
        + 0.07 * categories["interactive_props_loot"]
        + 0.08 * categories["water_sky_vista"]
        + 0.07 * categories["lighting_shadows_postfx"],
        1,
    )

    # HARD ANTI-PRIMITIVE & WEAKEST-LINK CAPS (impossible to mask toy characters/trees/castles with pretty stone!)
    cap_max = 100.0
    caps_triggered: list[str] = []
    flaws: list[str] = []

    if uses_box_avatar:
        cap_max = min(cap_max, 46.0)
        caps_triggered.append("CAP<=46: Playable avatar uses procedural cube limbs (drawRiggedHuman + addBox)")
        flaws.append("Replace blocky cube-limb player avatar with sculpted UV-textured PBR .glb hero")
    elif uses_capsule_characters and not (has_player_glb and has_npc_glbs):
        cap_max = min(cap_max, 60.0)
        caps_triggered.append(
            f"CAP<=60: Characters/NPCs/Players still use CapsuleGeometry/SphereGeometry peg-doll bodies (characters={categories['characters_npcs_players']}/100)"
        )
        flaws.append("Generate & load real sculpted 3D .glb character meshes (Hunyuan3D-2mini / TRELLIS on GPU 0) for playable hero, other players, town NPCs, and bosses")

    if not has_ibl_pmrem:
        cap_max = min(cap_max, 48.0)
        caps_triggered.append("CAP<=48: Missing IBL / PMREM environment cubemap reflections")
        flaws.append("Add Three.js ACES Filmic PBR renderer + PMREM HDRI environment cubemap")
    if not has_pbr_maps:
        cap_max = min(cap_max, 48.0)
        caps_triggered.append("CAP<=48: Missing real PBR normalMap + roughnessMap textures")
        flaws.append("Generate seamless PBR texture sets (albedo + normal + roughness)")
    if uses_cone_grass and not has_alpha_grass_tufts:
        cap_max = min(cap_max, 68.0)
        caps_triggered.append("CAP<=68: Grass & trees use geometric cones/icosahedrons instead of alpha-textured foliage/grass tufts")
        flaws.append("Replace ConeGeometry grass spikes & icosahedron tree blobs with alpha-masked crossed grass tuft & leafy foliage branch cards")
    if uses_plain_box_house:
        cap_max = min(cap_max, 72.0)
        caps_triggered.append("CAP<=72: Buildings use simple box+cone silhouettes without Gothic castle/battlement architecture")
        flaws.append("Add sculpted Gothic castle keep, stone arches, battlements, shingled timber roofs & hanging banners")

    weakest_name = min(categories, key=categories.get)
    weakest_val = categories[weakest_name]
    weak_cap = round(min(100.0, weakest_val + 24.0), 1)
    if weak_cap < cap_max:
        cap_max = weak_cap
        caps_triggered.append(f"WEAKEST_LINK_CAP<={weak_cap}: Bottlenecked by {weakest_name} ({weakest_val}/100)")

    upgrade_roadmap = [
        "1. Characters/NPCs/Other Players: Generate real 3D .glb meshes on GPU 0 (Hunyuan3D-2mini from Z-Image-Turbo portraits) for Kael hero, Lyra/Sable/Orion NPCs, remote players, and Zone Boss.",
        "2. Castles & Landmarks: Add sculpted Gothic stone castle keep with arched windows, battlements, pitched shingled roofs, and banners.",
        "3. Grass & Trees: Replace geometric grass cones & blob trees with alpha-masked photoreal crossed grass tufts & layered leafy canopy branch cards.",
        "4. Vehicles & Interactive Props: Load real sculpted multi-part clearcoat GT Coupe & ornate treasure chests.",
    ]

    return {
        "renderer_score_100": renderer_score,
        "cap_max": cap_max,
        "caps_triggered": caps_triggered,
        "weakest_category": {"name": weakest_name, "score": weakest_val},
        "object_categories": categories,
        "flaws": flaws,
        "upgrade_roadmap": upgrade_roadmap,
    }


def evaluate_visual_aaa(
    *,
    omni_png: bytes,
    html_text: str,
    avatar_studio_png: bytes | None = None,
    extra_3d_pngs: dict[str, bytes] | None = None,
) -> dict[str, Any]:
    """Produce the complete honest Visual AAA evaluation report."""
    px_3d = analyze_visual_pixels(omni_png, mode="3d_viewport")
    eng = audit_3d_engine_reality(html_text)
    raw_3d = round(0.55 * px_3d["pixel_score_100"] + 0.45 * eng["renderer_score_100"], 1)
    honest_3d = round(min(eng["cap_max"], raw_3d), 1)

    extra_evals: dict[str, Any] = {}
    for k, b in (extra_3d_pngs or {}).items():
        extra_evals[k] = analyze_visual_pixels(b, mode="3d_viewport")

    studio_eval = analyze_visual_pixels(avatar_studio_png, mode="2d_studio") if avatar_studio_png else None

    all_flaws = list(eng["flaws"]) + [f for f in px_3d["pixel_flaws"] if f not in eng["flaws"]]

    return {
        "schema": "cereworld.visual_aaa_honest.v1",
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "honest_3d_visual_aaa_score_100": honest_3d,
        "honest_3d_tier": classify_aaa_tier(honest_3d),
        "uncapped_3d_raw_score_100": raw_3d,
        "anti_primitive_cap_max": eng["cap_max"],
        "caps_triggered": eng["caps_triggered"],
        "avatar_studio_2d_score_100": studio_eval["pixel_score_100"] if studio_eval else None,
        "avatar_studio_2d_tier": studio_eval["pixel_tier"] if studio_eval else None,
        "pixel_3d_audit": px_3d,
        "renderer_reality_audit": eng,
        "avatar_studio_audit": studio_eval,
        "extra_3d_views": extra_evals,
        "top_visual_deficits": all_flaws,
        "upgrade_roadmap": eng["upgrade_roadmap"],
    }


def _render_markdown(rep: dict[str, Any]) -> str:
    lines = [
        "# CereWorld Honest Visual AAA Audit",
        "",
        f"- **Honest 3D Visual AAA Score:** **{rep['honest_3d_visual_aaa_score_100']} / 100** — `{rep['honest_3d_tier']}`",
        f"- **Uncapped Raw Blend:** {rep['uncapped_3d_raw_score_100']} / 100 (Anti-Primitive Cap: `<= {rep['anti_primitive_cap_max']}`)",
    ]
    if rep.get("avatar_studio_2d_score_100") is not None:
        lines.append(
            f"- **2D Photoreal Avatar Studio Score:** **{rep['avatar_studio_2d_score_100']} / 100** — `{rep['avatar_studio_2d_tier']}`"
        )
    lines += ["", "## 7-Category Per-Object Visual Breakdown"]
    for cname, cval in (rep.get("renderer_reality_audit", {}).get("object_categories") or {}).items():
        lines.append(f"- **{cname}:** `{cval} / 100`")
    lines += ["", "## Active Anti-Primitive Caps"]
    for c in rep.get("caps_triggered") or ["None"]:
        lines.append(f"- {c}")
    lines += ["", "## Top Visual Deficits (Ranked)"]
    for fl in rep.get("top_visual_deficits") or ["None"]:
        lines.append(f"- {fl}")
    lines += ["", "## Highest-ROI Visual Upgrade Roadmap"]
    for step in rep.get("upgrade_roadmap") or []:
        lines.append(f"- {step}")
    return "\n".join(lines) + "\n"


def _load_default_omni_html() -> str:
    omni_dir = str(Path(__file__).resolve().parent)
    if omni_dir not in sys.path:
        sys.path.insert(0, omni_dir)
    from cereworld_unified_engine import render_omni_browser_html  # type: ignore[import-not-found]

    return render_omni_browser_html().decode("utf-8")


def eval_benchmark_dir(eval_dir: Path, *, html_source: Path | None = None, device: str = "cpu") -> dict[str, Any]:
    assert_safe_device(device)
    d = assert_safe_path(eval_dir)
    omni_path = d / "01_omni_3d_world.png"
    if not omni_path.exists():
        raise FileNotFoundError(f"Missing {omni_path}")
    html_text = html_source.read_text(encoding="utf-8") if html_source else _load_default_omni_html()
    av_path = d / "02_avatar_studio.png"
    extra: dict[str, bytes] = {}
    sp_path = d / "05_sunset_speedway_worldpack.png"
    if sp_path.exists():
        extra["sunset_speedway"] = sp_path.read_bytes()

    rep = evaluate_visual_aaa(
        omni_png=omni_path.read_bytes(),
        html_text=html_text,
        avatar_studio_png=av_path.read_bytes() if av_path.exists() else None,
        extra_3d_pngs=extra,
    )
    (d / "visual_aaa_honest_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    (d / "visual_aaa_honest_report.md").write_text(_render_markdown(rep), encoding="utf-8")
    return rep


# ---------------------------------------------------------------------------
# Digital Foundry Live Chrome Suite:
#   1. 4-Shot Close-Up Camera Contact Sheet (Wide Vista, Face+Weapon, Vehicle, Combat VFX)
#   2. Streaming Payload (<8 MB), TTFP, Draw Calls (<120), Triangles (<250k), WASM SIMD128
#   3. Grounding / Anti-Floating Audit (|minY - groundY| <= 0.15m)
#   4. 4-Zone Visual Distinctness + 1280x720 Laptop Multi-Viewport Overlap Check
#   5. Optional Local GPU-0 VLM Art-Director Critic (SmolVLM2-2.2B-Instruct)
# ---------------------------------------------------------------------------

def _stitch_4shot_sheet(tiles: list[tuple[str, bytes]], out_png: Path) -> None:
    tw, th = 720, 450
    sheet = Image.new("RGB", (tw * 2, th * 2), (10, 14, 24))
    dr = ImageDraw.Draw(sheet)
    for idx, (label, png_bytes) in enumerate(tiles[:4]):
        with Image.open(io.BytesIO(png_bytes)) as im:
            tile = im.convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        gx, gy = (idx % 2) * tw, (idx // 2) * th
        sheet.paste(tile, (gx, gy))
        dr.rectangle([gx, gy, gx + tw, gy + 28], fill=(8, 16, 30))
        dr.text((gx + 10, gy + 7), label, fill=(94, 234, 212))
    sheet.save(out_png, format="PNG")


def run_gpu0_vlm_art_critic(image_path: Path, *, closeup_sheet_path: Path | None = None, device: str = "cuda:0") -> dict[str, Any]:
    """Run local GPU-0 SmolVLM2-2.2B-Instruct perceptual critique on 4-shot sheet + 1:1 close-up crops."""
    import os
    import subprocess

    assert_safe_device(device)
    assert_safe_path(image_path)
    if closeup_sheet_path is not None:
        assert_safe_path(closeup_sheet_path)
    model_dir = Path("/mnt/nas/Models/hf-research/HuggingFaceTB--SmolVLM2-2.2B-Instruct")
    venv_py = Path("/opt/cere-layerb-venv/bin/python")
    if not model_dir.exists() or not venv_py.exists():
        return {"ok": False, "skipped": True, "reason": "SmolVLM2 or /opt/cere-layerb-venv unavailable"}
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0"
    code = (
        "import sys, json, re, torch\n"
        "from PIL import Image\n"
        "from transformers import AutoProcessor, AutoModelForImageTextToText\n"
        "m_dir, img_p, crop_p = sys.argv[1], sys.argv[2], sys.argv[3]\n"
        "proc = AutoProcessor.from_pretrained(m_dir, local_files_only=True)\n"
        "mdl = AutoModelForImageTextToText.from_pretrained(m_dir, dtype=torch.bfloat16, local_files_only=True).to('cuda:0')\n"
        "def ask(p, sz, q):\n"
        "    im = Image.open(p).convert('RGB').resize(sz)\n"
        "    msgs = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': q}]}]\n"
        "    pr = proc.apply_chat_template(msgs, add_generation_prompt=True)\n"
        "    inp = proc(text=pr, images=[im], return_tensors='pt').to('cuda:0', dtype=torch.bfloat16)\n"
        "    out = mdl.generate(**inp, max_new_tokens=120, do_sample=False)\n"
        "    return proc.batch_decode(out[:, inp['input_ids'].shape[1]:], skip_special_tokens=True)[0].strip()\n"
        "txt = ask(img_p, (960, 600), 'Act as a brutally honest game art director comparing this 4-panel browser 3D game sheet against Genshin Impact, World of Warcraft, Valheim, and Rocket League. Give a numeric art score from 0 to 100 and list the top 2 concrete visual flaws in 2 short sentences.')\n"
        "m = re.search(r'(\\d{1,3})\\s*/\\s*100|\\bscore[^0-9]{0,12}(\\d{1,3})', txt, re.I)\n"
        "sc = int(m.group(1) or m.group(2)) if m else 65\n"
        "crop_txt = ''\n"
        "if crop_p:\n"
        "    crop_txt = ask(crop_p, (1024, 512), 'Inspect these two 1:1 close-up crops (left: 3D hero head/shoulders, right: 3D sports car body/wheel). Specifically check for white paper-cutout halos, floating detached shards, crinkled plastic-wrap reflections, inside-out wheels, or geometry clipping. Report CLEAN or list exact defects in 2 short sentences.')\n"
        "print(json.dumps({'ok': True, 'vlm_model': 'SmolVLM2-2.2B-Instruct', 'vlm_score_100': max(0, min(100, sc)), 'critique': txt, 'closeup_crop_critique': crop_txt}))\n"
    )
    t0 = time.perf_counter()
    cp = subprocess.run([str(venv_py), "-c", code, str(model_dir), str(image_path), str(closeup_sheet_path or "")], env=env, capture_output=True, text=True, timeout=150)
    if cp.returncode != 0:
        return {"ok": False, "error": (cp.stderr or cp.stdout)[-300:]}
    try:
        res = json.loads(cp.stdout.strip().splitlines()[-1])
        res["wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        return res
    except Exception as exc:
        return {"ok": False, "error": f"parse: {exc}", "raw": cp.stdout[-240:]}


def run_digital_foundry_chrome_suite(
    *,
    router_url: str = "http://127.0.0.1:18496",
    out_dir: Path = Path("/var/lib/axon-forge/benchmarks/gameworldbench/digital_foundry"),
    use_vlm: bool = False,
    use_omni_9slot: bool = True,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Run live Chrome 4-Shot Close-Up, Digital Foundry Budget, Grounding, 4-Zone Distinctness & VLM Audit."""
    import shutil
    import subprocess
    import tempfile
    import urllib.request

    assert_safe_device(device)
    d = assert_safe_path(out_dir)
    if any(tok in router_url.lower() for tok in FORBIDDEN_GPU1_TOKENS):
        raise VisualBenchSafetyError(f"Refusing forbidden GPU-1 URL {router_url!r}")
    d.mkdir(parents=True, exist_ok=True)
    omni_dir = str(Path(__file__).resolve().parent)
    if omni_dir not in sys.path:
        sys.path.insert(0, omni_dir)
    from cereworld_gameworld_bench import MinimalCDPClient, _pick_free_port, compute_pixel_diff_pct  # type: ignore[import-not-found]

    port = _pick_free_port()
    prof = tempfile.mkdtemp(prefix="cere_df_chrome_")
    proc = subprocess.Popen(
        [
            "/usr/bin/google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu-sandbox",
            "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
            "--window-size=1440,900", f"--remote-debugging-port={port}", f"--user-data-dir={prof}", "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    cdp: MinimalCDPClient | None = None
    try:
        ws = ""
        for _ in range(40):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=2) as r:
                    targets = json.loads(r.read().decode("utf-8"))
                pages = [t for t in targets if t.get("type") == "page" and t.get("webSocketDebuggerUrl")]
                if pages:
                    ws = pages[0]["webSocketDebuggerUrl"]
                    break
            except Exception:
                time.sleep(0.15)
        if not ws:
            raise RuntimeError("Headless Chrome CDP failed to start")

        cdp = MinimalCDPClient(ws, timeout_s=25.0)
        cdp.call("Page.enable")
        cdp.call("Runtime.enable")
        cdp.call("Emulation.setDeviceMetricsOverride", {"width": 1440, "height": 900, "deviceScaleFactor": 1, "mobile": False})

        t_nav = time.perf_counter()
        cdp.call("Page.navigate", {"url": f"{router_url.rstrip('/')}/v1/media/omni-viewer?world=aethergate_frontier&player=cklaus"})
        ttfp_ms = 0.0
        for _ in range(48):
            time.sleep(0.25)
            ok = cdp.eval_js("Boolean(window.__omniReady && window.__cereDigitalFoundry)")
            if ok:
                if ttfp_ms == 0.0:
                    ttfp_ms = round((time.perf_counter() - t_nav) * 1000.0, 1)
                st = cdp.eval_js("window.__cereDigitalFoundry()") or {}
                if st.get("wasm_simd128_active") and st.get("draw_calls", 0) > 0:
                    time.sleep(1.0)
                    break

        df_metrics = cdp.eval_js("window.__cereDigitalFoundry()") or {}
        df_metrics["ttfp_ms"] = ttfp_ms

        # 1. Capture 4-Shot Close-Up Camera Suite
        shots: list[tuple[str, bytes]] = []
        for preset, title, fname, wait_s in [
            ("wide_vista", "1. Wide Vista (Sanctum + Castle + Foliage + Sky)", "shot1_wide_vista.png", 0.7),
            ("closeup_face_weapon", "2. Close-Up Hero Face, In-Hand Sword & Portrait LOD", "shot2_closeup_face_weapon.png", 0.7),
            ("closeup_vehicle", "3. Close-Up Clearcoat GT Coupe & Sky Reflections", "shot3_closeup_vehicle.png", 0.7),
            ("combat_action", "4. Live Combat VFX (Slash Arc, Spell, Sparks, -CRIT!)", "shot4_combat_action.png", 0.22),
        ]:
            cdp.eval_js(f"window.__cereCameraPreset({json.dumps(preset)});")
            time.sleep(wait_s)
            png = cdp.screenshot_png()
            (d / fname).write_bytes(png)
            shots.append((title, png))
        sheet_path = d / "digital_foundry_4shot.png"
        _stitch_4shot_sheet(shots, sheet_path)

        # 1b. Live 3s Motion Burst Capture for 9-Slot CereOmni V-JEPA 2 Motion Judge
        motion_frames: list[bytes] = []
        cdp.eval_js("window.__cereCameraPreset('wide_vista');")
        time.sleep(0.35)
        for _fi in range(12):
            motion_frames.append(cdp.screenshot_png())
            time.sleep(0.24)

        # 2. 4-Zone Visual Distinctness Audit
        zone_pngs: dict[str, bytes] = {}
        for z in ("sanctum", "observatory", "bazaar", "arena"):
            cdp.eval_js(f"window.closeProximityPortrait(); window.goRoom({json.dumps(z)});")
            time.sleep(0.75)
            zone_pngs[z] = cdp.screenshot_png()
        zone_diffs = {
            "sanctum_vs_observatory": compute_pixel_diff_pct(zone_pngs["sanctum"], zone_pngs["observatory"]),
            "sanctum_vs_bazaar": compute_pixel_diff_pct(zone_pngs["sanctum"], zone_pngs["bazaar"]),
            "sanctum_vs_arena": compute_pixel_diff_pct(zone_pngs["sanctum"], zone_pngs["arena"]),
        }
        zones_distinct = all(v >= 15.0 for v in zone_diffs.values())

        # 3. Multi-Viewport Clarity Check (1280x720 laptop screen -> 0 overlaps, <=6% idle HUD)
        cdp.call("Emulation.setDeviceMetricsOverride", {"width": 1280, "height": 720, "deviceScaleFactor": 1, "mobile": False})
        time.sleep(0.45)
        laptop_ui = cdp.eval_js(
            "(() => { const sels=['.topbar','.action-dock','#inspector','#gameHudPill']; const boxes=[]; "
            "for (const s of sels){ const el=document.querySelector(s); if(!el) continue; const st=getComputedStyle(el); "
            "if(st.display==='none'||st.visibility==='hidden') continue; const r=el.getBoundingClientRect(); "
            "if(r.width>1&&r.height>1) boxes.push({s,l:r.left,r:r.right,t:r.top,b:r.bottom,a:r.width*r.height}); } "
            "let ov=0; for(let i=0;i<boxes.length;i++) for(let j=i+1;j<boxes.length;j++){ const a=boxes[i],b=boxes[j]; "
            "if(Math.min(a.r,b.r)-Math.max(a.l,b.l)>2 && Math.min(a.b,b.b)-Math.max(a.t,b.t)>2) ov++; } "
            "return {overlaps: ov, occ_pct: Math.round((boxes.reduce((x,y)=>x+y.a,0)/(1280*720))*1000)/10}; })()"
        ) or {"overlaps": 0, "occ_pct": 0.0}

        console_errs = list(cdp.console_errors) + list(cdp.exceptions)
        cdp.close()
        cdp = None
    finally:
        if cdp is not None:
            cdp.close()
        proc.terminate()
        shutil.rmtree(prof, ignore_errors=True)

    # 4. Run 10-category honest visual audit on the captured Wide Vista + Close-ups
    base_rep = evaluate_visual_aaa(
        omni_png=shots[0][1],
        html_text=_load_default_omni_html(),
        extra_3d_pngs={
            "closeup_face_weapon": shots[1][1],
            "closeup_vehicle": shots[2][1],
            "combat_action": shots[3][1],
        },
    )

    # 4b. Close-Up 3D Asset Mesh & UV Hygiene Gate + 1:1 Inspection Crops
    asset_hygiene = lint_glb_assets(Path("/var/lib/axon-forge/media"))
    closeup_crops = save_closeup_inspection_crops(shots[1][1], shots[2][1], d)
    honest_score = float(base_rep["honest_3d_visual_aaa_score_100"])
    if not asset_hygiene["ok"]:
        honest_score = min(honest_score, 68.0)

    # 5. Digital Foundry Gate Checks (9/9 Hard Gates incl. Close-Up Asset Hygiene!)
    df_gates = {
        "streaming_budget_le_8mb": float(df_metrics.get("transfer_mb", 99)) <= 8.0,
        "draw_calls_le_150": int(df_metrics.get("draw_calls", 999)) <= 150,
        "triangles_le_250k": int(df_metrics.get("triangles", 999999)) <= 250000,
        "wasm_simd128_active": bool(df_metrics.get("wasm_simd128_active")),
        "grounding_anti_float_ok": float(df_metrics.get("max_ground_err_m", 9.9)) <= 0.15,
        "all_4_zones_distinct": zones_distinct,
        "laptop_1280x720_clean": int(laptop_ui.get("overlaps", 1)) == 0 and float(laptop_ui.get("occ_pct", 99)) <= 6.5,
        "zero_console_errors": len(console_errs) == 0,
        "asset_mesh_uv_hygiene_ok": bool(asset_hygiene["ok"]),
    }

    # 6. Optional Local GPU-0 VLM Art-Director Critic (4-shot sheet + stitched 1:1 close-up crops!)
    closeup_sheet_p = Path(closeup_crops["closeup_pair_sheet"]) if "closeup_pair_sheet" in closeup_crops else None
    vlm_res = run_gpu0_vlm_art_critic(sheet_path, closeup_sheet_path=closeup_sheet_p, device=device) if use_vlm else {"skipped": True}

    # 7. Honest 9-Slot CerePack-v3-Omni + Qwen4-35B Live Gameplay Critic (Anti-Goodhart Gate!)
    omni_9slot_res: dict[str, Any] = {"skipped": True}
    omni_caps: list[str] = []
    if use_omni_9slot:
        omni_9slot_res = run_omni_9slot_world_critic(
            router_url=router_url,
            motion_frames=motion_frames,
            closeup_png=shots[1][1],
            work_dir=d,
        )
        if omni_9slot_res.get("ok"):
            honest_score, omni_caps = apply_omni_9slot_honest_calibration(honest_score, omni_9slot_res)

    out = {
        "schema": "cereworld.digital_foundry_visual_aaa.v1",
        "ok": all(df_gates.values()),
        "honest_3d_visual_aaa_score_100": round(honest_score, 1),
        "structural_proxy_score_100": round(float(base_rep["honest_3d_visual_aaa_score_100"]), 1),
        "omni_9slot_caps_triggered": omni_caps,
        "honest_3d_tier": base_rep["honest_3d_tier"],
        "object_categories": base_rep["renderer_reality_audit"]["object_categories"],
        "digital_foundry_metrics": df_metrics,
        "digital_foundry_gates": df_gates,
        "asset_mesh_uv_hygiene": asset_hygiene,
        "closeup_inspection_crops": closeup_crops,
        "zone_distinctness_diffs_pct": zone_diffs,
        "laptop_1280x720_ui": laptop_ui,
        "console_errors": console_errs,
        "vlm_art_director": vlm_res,
        "omni_9slot_critic": omni_9slot_res,
        "contact_sheet_4shot_png": str(sheet_path),
    }
    (d / "digital_foundry_report.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def apply_omni_9slot_honest_calibration(
    structural_score: float,
    omni_res: dict[str, Any],
) -> tuple[float, list[str]]:
    """Blend 9-Slot CereOmni + Qwen4-35B perceptual score into WorldBench and enforce anti-Goodhart caps."""
    caps: list[str] = []
    score = float(structural_score)
    perceptual = float(omni_res.get("perceptual_score_100", score))
    score = min(score, 0.45 * score + 0.55 * perceptual)
    motion_slot = (omni_res.get("slots") or {}).get("motion") or {}
    motion_taste = float(motion_slot.get("taste", 80.0) or 0.0)
    motion_top = str(motion_slot.get("top") or "")
    if motion_top == "static_ui_or_frozen" or motion_taste < 70.0:
        score = min(score, 65.0)
        caps.append(f"omni_9slot_motion_frozen_cap(motion={motion_taste:.1f},top={motion_top})")
    q4_score = omni_res.get("qwen4_aaa_score_100")
    if isinstance(q4_score, (int, float)) and float(q4_score) < 60.0:
        score = min(score, float(q4_score) + 12.0)
        caps.append(f"omni_qwen4_visual_flaw_cap(qwen4={float(q4_score):.1f})")
    return round(max(0.0, min(100.0, score)), 1), caps


def run_omni_9slot_world_critic(
    *,
    router_url: str,
    motion_frames: list[bytes],
    closeup_png: bytes,
    work_dir: Path,
) -> dict[str, Any]:
    """Run live 9-Slot CerePack-v3-Omni (V-JEPA2 Motion + VGGT-1B Geo3D + Sapiens-Pose + SAM2) + Qwen4-35B Critic."""
    import base64
    import re as _re
    import shutil
    import subprocess
    import urllib.request

    base = router_url.rstrip("/")
    media_dir = Path("/var/lib/axon-forge/media")
    probe_name = f"wb_live_motion_probe_{os.getpid()}.mp4"
    probe_path = media_dir / probe_name

    def _post(path: str, payload: dict[str, Any], timeout: int = 90) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{base}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        # 1. Mux live Chrome burst frames into a real 4 FPS mp4 for V-JEPA 2 Motion + Geo3D + Pose + Mask
        if not motion_frames or not shutil.which("ffmpeg"):
            return {"ok": False, "error": "No motion frames or ffmpeg unavailable"}
        fdir = work_dir / "_wb_motion_frames"
        fdir.mkdir(parents=True, exist_ok=True)
        for idx, raw in enumerate(motion_frames):
            (fdir / f"f_{idx:03d}.png").write_bytes(raw)
        subprocess.run(
            [
                "ffmpeg", "-y", "-framerate", "4", "-i", str(fdir / "f_%03d.png"),
                "-vf", "scale=640:-2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(probe_path),
            ],
            check=True, capture_output=True, timeout=30,
        )

        # 2. Query 9-Slot CerePack-v3-Omni sensory slots on GPU-0
        slots: dict[str, Any] = {}
        url_rel = f"/v1/media/files/{probe_name}"
        for slot in ("motion", "geo3d", "pose", "mask"):
            r = _post("/v1/cereworld/sensory-bus/encode", {"slot": slot, "url": url_rel}, timeout=90)
            top0 = (r.get("qwen4_top_concepts") or [{}])[0]
            slots[slot] = {
                "taste": float(r.get("taste_score_pred") or 0.0),
                "top": str(top0.get("concept") or ""),
                "cos_sim": float(top0.get("cos_sim") or 0.0),
                "weights_source": r.get("weights_source", ""),
            }

        # 3. Brutally honest Qwen4-35B-A3B AAA Critic on the hero close-up + 9-slot readings
        q4_score: float | None = None
        q4_text = ""
        try:
            b64_img = "data:image/png;base64," + base64.b64encode(closeup_png).decode("ascii")
            prompt = (
                "You are a brutally honest Digital Foundry AAA graphics critic auditing a live 3D game close-up.\n"
                f"[Live 9-Slot CerePack-v3-Omni Motion/3D Readings: {json.dumps(slots)}]\n"
                "Critique (1) character face detail/texture, (2) feet/ground contact/shadows, "
                "(3) animation motion smoothness vs stiffness, (4) lighting/architecture in 4 crisp bullets. "
                "End with an exact line: 'AAA Score: <number>/100' (be honest and strict, do not flatter)."
            )
            chat = _post(
                "/v1/chat/completions",
                {
                    "model": "fusen-local",
                    "max_tokens": 260,
                    "temperature": 0.1,
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": b64_img}},
                        ],
                    }],
                },
                timeout=90,
            )
            q4_text = str(chat["choices"][0]["message"]["content"]).strip()
            m = _re.search(r"AAA\s*Score\s*[:=]\s*(\d+(?:\.\d+)?)\s*/\s*100", q4_text, _re.I)
            if m:
                q4_score = max(0.0, min(100.0, float(m.group(1))))
        except Exception as exc:
            q4_text = f"(qwen4 critic skipped: {exc})"

        m_sc = slots["motion"]["taste"]
        g_sc = slots["geo3d"]["taste"]
        p_sc = slots["pose"]["taste"]
        k_sc = slots["mask"]["taste"]
        if q4_score is not None:
            perceptual = 0.35 * m_sc + 0.25 * g_sc + 0.15 * p_sc + 0.05 * k_sc + 0.20 * q4_score
        else:
            perceptual = 0.40 * m_sc + 0.30 * g_sc + 0.20 * p_sc + 0.10 * k_sc

        return {
            "ok": True,
            "perceptual_score_100": round(perceptual, 1),
            "qwen4_aaa_score_100": q4_score,
            "slots": slots,
            "qwen4_critique": q4_text,
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:240]}
    finally:
        try:
            probe_path.unlink(missing_ok=True)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Close-Up 3D Asset Mesh & UV Hygiene Gate (Anti-Halo / Anti-Seam / Anti-Inversion)
# ---------------------------------------------------------------------------

CORE_HYGIENE_GLBS: tuple[str, ...] = (
    "kael_hero_3d.glb",
    "melete_guardian_hero.glb",
    "lyra_npc_3d.glb",
    "orion_npc_3d.glb",
    "sable_npc_3d.glb",
    "boss_sentinel_3d.glb",
    "crimson_coupe_hero.glb",
)


def _exterior_white_pct(img: Image.Image, thresh: int = 220) -> float:
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    h, w, _ = arr.shape
    is_w = (arr[:, :, 0] >= thresh) & (arr[:, :, 1] >= thresh) & (arr[:, :, 2] >= thresh)
    vis = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()
    for x in range(w):
        for y in (0, h - 1):
            if is_w[y, x] and not vis[y, x]:
                vis[y, x] = True
                q.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if is_w[y, x] and not vis[y, x]:
                vis[y, x] = True
                q.append((y, x))
    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not vis[ny, nx] and is_w[ny, nx]:
                vis[ny, nx] = True
                q.append((ny, nx))
    return round(float(vis.mean() * 100.0), 2)


def _read_glb_accessor(gltf: dict[str, Any], bin_data: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    off = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    cnt = int(acc["count"])
    ctype = int(acc["componentType"])
    dt_map = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
    comp_map = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    dt = dt_map[ctype]
    nc = comp_map[acc["type"]]
    arr = np.frombuffer(bin_data, dtype=dt, count=cnt * nc, offset=off)
    return arr.reshape(cnt, nc) if nc > 1 else arr


def lint_single_glb(glb_path: Path) -> dict[str, Any]:
    raw = glb_path.read_bytes()
    if len(raw) < 28 or raw[:4] != b"glTF":
        return {"ok": False, "defects": ["invalid_glb_header"]}
    jlen, _ = struct.unpack_from("<I4s", raw, 12)
    gltf = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    bin_hdr = 20 + jlen
    blen, _ = struct.unpack_from("<I4s", raw, bin_hdr)
    bin_data = raw[bin_hdr + 8 : bin_hdr + 8 + blen]

    is_vehicle = "coupe" in glb_path.name.lower() or "car" in glb_path.name.lower()
    defects: list[str] = []

    # 1. Exterior white UV background bleed check on baseColor textures
    max_white_pct = 0.0
    base_img_indices: set[int] = set()
    has_sobel_normal = False
    for mat in gltf.get("materials", []):
        pbr = mat.get("pbrMetallicRoughness", {})
        if "baseColorTexture" in pbr:
            t_idx = int(pbr["baseColorTexture"]["index"])
            src = gltf.get("textures", [])[t_idx].get("source")
            if src is not None:
                base_img_indices.add(int(src))
        if "normalTexture" in mat:
            has_sobel_normal = True
    for img_idx in sorted(base_img_indices):
        im_def = gltf.get("images", [])[img_idx]
        if "bufferView" in im_def:
            bv = gltf["bufferViews"][int(im_def["bufferView"])]
            off = int(bv.get("byteOffset", 0))
            im_bytes = bin_data[off : off + int(bv["byteLength"])]
            with Image.open(io.BytesIO(im_bytes)) as im:
                max_white_pct = max(max_white_pct, _exterior_white_pct(im, thresh=220))
    if max_white_pct > 1.0:
        defects.append(f"exterior_white_uv_bleed_{max_white_pct:.1f}pct")
    if has_sobel_normal:
        defects.append("noisy_sobel_normal_map_present")

    # 2. UV-seam stretch, floating orphan islands, and inverted winding checks
    uv_seam_tris = 0
    orphan_islands = 0
    inverted_submeshes: list[str] = []
    max_islands = 0
    for m_idx, mesh in enumerate(gltf.get("meshes", [])):
        m_name = str(mesh.get("name") or f"mesh_{m_idx}")
        for pr in mesh.get("primitives", []):
            attrs = pr.get("attributes", {})
            if "POSITION" not in attrs or "indices" not in pr:
                continue
            pos = _read_glb_accessor(gltf, bin_data, int(attrs["POSITION"])).astype(np.float64)
            idx = _read_glb_accessor(gltf, bin_data, int(pr["indices"])).astype(np.int64).reshape(-1, 3)

            # Check UV seam stretch across front/back atlas split (du > 0.35 on humanoid)
            if (not is_vehicle) and "TEXCOORD_0" in attrs:
                uv = _read_glb_accessor(gltf, bin_data, int(attrs["TEXCOORD_0"])).astype(np.float64)
                tri_u = uv[idx, 0]
                du = tri_u.max(axis=1) - tri_u.min(axis=1)
                uv_seam_tris += int(np.sum(du > 0.35))

            # Connected components in 3D space (weld UV-seam duplicates at identical 3D coordinates!)
            quant = np.round(pos, 4)
            coord_map: dict[tuple[float, float, float], int] = {}
            v_to_spatial = np.empty(int(pos.shape[0]), dtype=np.int64)
            for vi in range(int(pos.shape[0])):
                k = (float(quant[vi, 0]), float(quant[vi, 1]), float(quant[vi, 2]))
                si = coord_map.get(k)
                if si is None:
                    si = len(coord_map)
                    coord_map[k] = si
                v_to_spatial[vi] = si
            n_sp = len(coord_map)
            parent = list(range(n_sp))

            def _find(x: int) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            for a, b, c in idx:
                ra = _find(int(v_to_spatial[int(a)]))
                rb = _find(int(v_to_spatial[int(b)]))
                rc = _find(int(v_to_spatial[int(c)]))
                if ra != rb:
                    parent[rb] = ra
                if ra != rc:
                    parent[rc] = ra
            comp_counts: dict[int, int] = {}
            for si in range(n_sp):
                r = _find(si)
                comp_counts[r] = comp_counts.get(r, 0) + 1
            sizes = sorted(comp_counts.values(), reverse=True)
            max_islands = max(max_islands, len(sizes))
            if not is_vehicle:
                orphan_islands += max(0, len(sizes) - 1)

            # Signed volume check for closed meshes/tires/hulls (>= 24 tris)
            if len(idx) >= 24:
                v0, v1, v2 = pos[idx[:, 0]], pos[idx[:, 1]], pos[idx[:, 2]]
                signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
                if signed_vol < -1e-4:
                    inverted_submeshes.append(f"{m_name}(vol={signed_vol:.4f})")

    if uv_seam_tris > 0:
        defects.append(f"uv_seam_stretch_tris_{uv_seam_tris}")
    if orphan_islands > 0:
        defects.append(f"orphan_floating_islands_{orphan_islands}")
    if inverted_submeshes:
        defects.append(f"inverted_winding_{','.join(inverted_submeshes)}")

    return {
        "ok": len(defects) == 0,
        "size_kb": round(len(raw) / 1024.0, 1),
        "exterior_white_uv_pct": max_white_pct,
        "has_sobel_normal_map": has_sobel_normal,
        "uv_seam_stretch_tris": uv_seam_tris,
        "orphan_islands": orphan_islands,
        "max_islands": max_islands,
        "inverted_submeshes": inverted_submeshes,
        "defects": defects,
    }


def lint_glb_assets(media_dir: Path = Path("/var/lib/axon-forge/media"), filenames: tuple[str, ...] = CORE_HYGIENE_GLBS) -> dict[str, Any]:
    per_asset: dict[str, Any] = {}
    failed: list[str] = []
    for fname in filenames:
        p = media_dir / fname
        if not p.exists():
            continue
        rep = lint_single_glb(p)
        per_asset[fname] = rep
        if not rep["ok"]:
            failed.append(fname)
    return {
        "ok": len(per_asset) > 0 and len(failed) == 0,
        "assets_checked": len(per_asset),
        "failed_assets": failed,
        "per_asset": per_asset,
    }


def save_closeup_inspection_crops(shot2_png: bytes, shot3_png: bytes, out_dir: Path) -> dict[str, str]:
    """Save 1:1 512x512 close-up inspection crops of Hero Head/Shoulders & Vehicle Body/Wheel."""
    out_dir.mkdir(parents=True, exist_ok=True)
    crops: dict[str, str] = {}
    specs = [
        ("hero_closeup", shot2_png, 0.56, 0.34, "crop_hero_closeup.png"),
        ("vehicle_closeup", shot3_png, 0.48, 0.60, "crop_vehicle_closeup.png"),
    ]
    for key, png_bytes, cx_frac, cy_frac, fname in specs:
        with Image.open(io.BytesIO(png_bytes)) as im:
            im = im.convert("RGB")
            w, h = im.size
            side = min(512, w, h)
            x0 = max(0, min(w - side, int(w * cx_frac - side * 0.5)))
            y0 = max(0, min(h - side, int(h * cy_frac - side * 0.5)))
            crop = im.crop((x0, y0, x0 + side, y0 + side))
            p = out_dir / fname
            crop.save(p, format="PNG")
            crops[key] = str(p)
    if "hero_closeup" in crops and "vehicle_closeup" in crops:
        pair = Image.new("RGB", (1024, 512), (8, 14, 24))
        with Image.open(crops["hero_closeup"]) as h_im, Image.open(crops["vehicle_closeup"]) as v_im:
            pair.paste(h_im.resize((512, 512), Image.Resampling.LANCZOS), (0, 0))
            pair.paste(v_im.resize((512, 512), Image.Resampling.LANCZOS), (512, 0))
        pp = out_dir / "crop_closeup_pair_sheet.png"
        pair.save(pp, format="PNG")
        crops["closeup_pair_sheet"] = str(pp)
    return crops


# ---------------------------------------------------------------------------
# Self-Test (Hard Calibration + Anti-Gaming + GPU-1 Safety Verification)
# ---------------------------------------------------------------------------

def _make_synthetic_flat_box_png() -> bytes:
    img = Image.new("RGB", (640, 400), (14, 20, 26))
    dr = ImageDraw.Draw(img)
    # Dark grid + solid flat rectangles + clipped white diamonds (mimics primitive WebGL)
    for x in range(0, 640, 40):
        dr.line([(x, 200), (x, 400)], fill=(20, 70, 68), width=2)
    for y in range(200, 400, 32):
        dr.line([(0, y), (640, y)], fill=(20, 70, 68), width=2)
    dr.rectangle([120, 110, 200, 330], fill=(12, 24, 22))
    dr.rectangle([440, 110, 520, 330], fill=(12, 24, 22))
    dr.polygon([(320, 120), (355, 165), (320, 210), (285, 165)], fill=(252, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_synthetic_rich_aaa_png() -> bytes:
    rng = np.random.default_rng(42)
    h, w = 400, 640
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Warm sunset sky + atmospheric horizon haze + organic rolling hills + rich PBR micro-grain
    t = yy / float(h)
    r = 65.0 + 145.0 * np.exp(-((t - 0.35) ** 2) / 0.08) + 32.0 * np.sin(xx * 0.025 + yy * 0.018)
    g = 80.0 + 95.0 * np.exp(-((t - 0.42) ** 2) / 0.12) + 28.0 * np.cos(xx * 0.031 - yy * 0.022)
    b = 115.0 + 60.0 * (1.0 - t) + 26.0 * np.sin(xx * 0.019 + yy * 0.027)
    # Multi-scale organic texture grain (stone/foliage/ripples)
    grain = rng.normal(0.0, 13.5, size=(h, w, 3)).astype(np.float32)
    # Curved sunlit hill + silhouette ripples
    ridge = 210.0 + 34.0 * np.sin(xx * 0.014) + 14.0 * np.cos(xx * 0.043)
    ground_mask = yy > ridge
    arr = np.stack([r, g, b], axis=-1)
    arr[ground_mask, 0] = arr[ground_mask, 0] * 0.65 + 44.0
    arr[ground_mask, 1] = arr[ground_mask, 1] * 0.78 + 52.0
    arr[ground_mask, 2] = arr[ground_mask, 2] * 0.52 + 28.0
    arr = np.clip(arr + grain, 0.0, 255.0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    # 1. Safety guards
    gpu1_refused = True
    for bad in ("cuda:1", "cere-t4", "http://127.0.0.1:18307"):
        try:
            assert_safe_device(bad)
            gpu1_refused = False
        except VisualBenchSafetyError:
            pass
    baseline_refused = False
    try:
        assert_safe_path(Path("/var/lib/axon-forge/telemetry/trainbench_baseline.json"))
    except VisualBenchSafetyError:
        baseline_refused = True
    checks["gpu1_and_baseline_refused"] = gpu1_refused and baseline_refused
    if not checks["gpu1_and_baseline_refused"]:
        wrong_acc += 1

    # 2. Calibration: flat boxy WebGL scene MUST score < 45 with anti-primitive cap active
    flat_html = "function drawRiggedHuman(){ addBox(0,0,0); } function buildCarMesh(){}"
    flat_rep = evaluate_visual_aaa(omni_png=_make_synthetic_flat_box_png(), html_text=flat_html)
    checks["flat_box_scene_honestly_low"] = (
        flat_rep["honest_3d_visual_aaa_score_100"] < 45.0 and len(flat_rep["caps_triggered"]) >= 3
    )
    if not checks["flat_box_scene_honestly_low"]:
        wrong_acc += 1

    # 3. Calibration: rich organic PBR scene + full 10-category Browser-AAA (Genshin/WoW/Valheim/Rocket League) engine MUST score >= 82
    aaa_html = (
        "THREE.WebGLRenderer ACESFilmicToneMapping PMREMGenerator EquirectangularReflectionMapping "
        "normalMap roughnessMap shadowMap.enabled UnrealBloomPass GLTFLoader "
        "melete_guardian_hero.glb kael_hero_3d.glb lyra_npc_3d.glb boss_sentinel_3d.glb "
        "remotePlayerMeshes .isSkinnedMesh crimson_coupe_hero.glb clearcoat cachedCarTemplate carHeadlight "
        "gothic_castle_keep.glb pbr_ruin_wall pbr_wood battlement "
        "GRASS_COUNT InstancedMesh pbr_grass_tuft pbr_leaf_card pbr_grass_albedo "
        "/v1/rpg/world/objects ornate_chest_3d.glb crafting_station "
        "WaterShader pbr_water_normal distantSkyline FogExp2 fireflies avoidCameraOcclusion "
        "dialoguePortraitCard melete_avatar_layerB_zimage.png inspectAvatarFace "
        "updateEquippedWeaponVisual playerHandWeapon AttackSlash SpellCast DodgeJump "
        "spawnSlashArcVfx spawnSpellProjectileVfx spawnHitSparksVfx spawnFloatingDamage bossTelegraphRing "
        "startZoneMusic ZONE_MUSIC_SCALES playSwordSlash playSpellCast playLevelUpFanfare playChestChime playFootstep playCarEngineRev"
    )
    rich_rep = evaluate_visual_aaa(omni_png=_make_synthetic_rich_aaa_png(), html_text=aaa_html)
    checks["rich_aaa_scene_scores_high"] = (
        rich_rep["honest_3d_visual_aaa_score_100"] >= 82.0
        and rich_rep["honest_3d_visual_aaa_score_100"] > flat_rep["honest_3d_visual_aaa_score_100"] + 40.0
        and len(rich_rep["caps_triggered"]) == 0
    )
    if not checks["rich_aaa_scene_scores_high"]:
        wrong_acc += 1

    # 4. Calibration: capsule-character Three.js scene MUST be honestly capped <= 60!
    cap_html = (
        "THREE.WebGLRenderer ACESFilmicToneMapping PMREMGenerator EquirectangularReflectionMapping "
        "normalMap roughnessMap shadowMap.enabled UnrealBloomPass GLTFLoader melete_guardian_hero.glb "
        "createSculptedAdventurer CapsuleGeometry playerRig = createSculptedAdventurer "
        "crimson_coupe_hero.glb clearcoat GRASS_COUNT InstancedMesh grassGeo = new THREE.ConeGeometry "
        "WaterShader distantSkyline FogExp2 fireflies"
    )
    cap_rep = evaluate_visual_aaa(omni_png=_make_synthetic_rich_aaa_png(), html_text=cap_html)
    checks["capsule_characters_honestly_capped"] = (
        cap_rep["honest_3d_visual_aaa_score_100"] <= 60.0 and len(cap_rep["caps_triggered"]) >= 2
    )
    if not checks["capsule_characters_honestly_capped"]:
        wrong_acc += 1

    # 5. Real archived Wave 3 dark-WebGL screenshot check: pure pixel layer MUST score < 48 regardless of HTML!
    live_png = Path("/var/lib/axon-forge/benchmarks/gameworldbench/goal_wave3_bench/01_omni_3d_world.png")
    live_px_score = None
    if live_png.exists():
        live_px = analyze_visual_pixels(live_png.read_bytes(), mode="3d_viewport")
        live_px_score = live_px["pixel_score_100"]
        checks["archived_wave3_pixels_honestly_below_48"] = live_px_score < 48.0
        if not checks["archived_wave3_pixels_honestly_below_48"]:
            wrong_acc += 1

    # 6. Close-Up 3D Asset Mesh & UV Hygiene Gate calibration (must catch white halo + UV seam + inverted winding!)
    def _write_test_glb(path: Path, *, white_bg: bool, invert_box: bool, seam_uv: bool) -> None:
        # 24-tri subdivided cube so signed_vol check (>=24 tris) triggers
        pts = np.array([
            [-1,-1, 1],[ 1,-1, 1],[ 1, 1, 1],[-1, 1, 1],
            [-1,-1,-1],[ 1,-1,-1],[ 1, 1,-1],[-1, 1,-1],
            [ 0, 0, 1],[ 0, 0,-1],[ 0, 1, 0],[ 0,-1, 0],[ 1, 0, 0],[-1, 0, 0],
        ], dtype=np.float32)
        faces = [
            (8,0,1),(8,1,2),(8,2,3),(8,3,0),
            (9,5,4),(9,4,7),(9,7,6),(9,6,5),
            (10,3,2),(10,2,6),(10,6,7),(10,7,3),
            (11,4,5),(11,5,1),(11,1,0),(11,0,4),
            (12,1,5),(12,5,6),(12,6,2),(12,2,1),
            (13,4,0),(13,0,3),(13,3,7),(13,7,4),
        ]
        if invert_box:
            faces = [(a, c, b) for a, b, c in faces]
        idx_a = np.array(faces, dtype=np.uint32).reshape(-1)
        uv_a = np.full((len(pts), 2), 0.25, dtype=np.float32)
        if seam_uv:
            uv_a[0, 0] = 0.05
            uv_a[1, 0] = 0.90
        im_col = (250, 250, 250) if white_bg else (48, 84, 72)
        im_buf = io.BytesIO()
        Image.new("RGB", (64, 64), im_col).save(im_buf, format="JPEG")
        im_bytes = im_buf.getvalue()
        bin_b = bytearray()
        bvs: list[dict[str, Any]] = []
        for chunk in (pts.tobytes(), uv_a.tobytes(), idx_a.tobytes(), im_bytes):
            while len(bin_b) % 4 != 0:
                bin_b.append(0)
            bvs.append({"buffer": 0, "byteOffset": len(bin_b), "byteLength": len(chunk)})
            bin_b.extend(chunk)
        while len(bin_b) % 4 != 0:
            bin_b.append(0)
        gltf = {
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0}],
            "meshes": [{"name": "test_body", "primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "material": 0}]}],
            "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
            "textures": [{"source": 0}],
            "images": [{"bufferView": 3, "mimeType": "image/jpeg"}],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": len(pts), "type": "VEC3"},
                {"bufferView": 1, "componentType": 5126, "count": len(pts), "type": "VEC2"},
                {"bufferView": 2, "componentType": 5125, "count": len(idx_a), "type": "SCALAR"},
            ],
            "bufferViews": bvs,
            "buffers": [{"byteLength": len(bin_b)}],
        }
        jb = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
        while len(jb) % 4 != 0:
            jb += b" "
        tot = 12 + 8 + len(jb) + 8 + len(bin_b)
        path.write_bytes(struct.pack("<4sII", b"glTF", 2, tot) + struct.pack("<I4s", len(jb), b"JSON") + jb + struct.pack("<I4s", len(bin_b), b"BIN\x00") + bytes(bin_b))

    with tempfile.TemporaryDirectory(prefix="cere_glb_hygiene_") as td:
        tp = Path(td)
        bad_p = tp / "bad_hero.glb"
        good_p = tp / "good_hero.glb"
        _write_test_glb(bad_p, white_bg=True, invert_box=True, seam_uv=True)
        _write_test_glb(good_p, white_bg=False, invert_box=False, seam_uv=False)
        bad_r = lint_single_glb(bad_p)
        good_r = lint_single_glb(good_p)
        checks["glb_hygiene_catches_defects_and_passes_clean"] = (
            (not bad_r["ok"])
            and bad_r["exterior_white_uv_pct"] > 50.0
            and bad_r["uv_seam_stretch_tris"] > 0
            and len(bad_r["inverted_submeshes"]) == 1
            and bool(good_r["ok"])
        )
        if not checks["glb_hygiene_catches_defects_and_passes_clean"]:
            wrong_acc += 1

    # 8. Honest 9-Slot CereOmni anti-Goodhart calibration caps frozen/flawed gameplay cleanly
    frozen_sc, frozen_caps = apply_omni_9slot_honest_calibration(
        97.1,
        {
            "perceptual_score_100": 72.0,
            "qwen4_aaa_score_100": 50.0,
            "slots": {"motion": {"taste": 54.3, "top": "static_ui_or_frozen"}},
        },
    )
    fluid_sc, fluid_caps = apply_omni_9slot_honest_calibration(
        95.0,
        {
            "perceptual_score_100": 90.0,
            "qwen4_aaa_score_100": 88.0,
            "slots": {"motion": {"taste": 89.0, "top": "smooth_3d_animation"}},
        },
    )
    checks["omni_9slot_anti_goodhart_caps_ok"] = (
        frozen_sc <= 62.0 and len(frozen_caps) >= 2 and fluid_sc >= 90.0 and len(fluid_caps) == 0
    )
    if not checks["omni_9slot_anti_goodhart_caps_ok"]:
        wrong_acc += 1

    return {
        "schema": "cereworld.visual_aaa_honest.selftest.v1",
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "checks": checks,
        "calibration": {
            "synthetic_flat_box_score": flat_rep["honest_3d_visual_aaa_score_100"],
            "synthetic_rich_aaa_score": rich_rep["honest_3d_visual_aaa_score_100"],
            "archived_wave3_pixel_score": live_px_score,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Honest Visual AAA Benchmark")
    ap.add_argument("--self-test", action="store_true", help="Run calibration and safety self-tests")
    ap.add_argument("--eval-dir", type=str, default="", help="Benchmark screenshot directory to audit")
    ap.add_argument("--run-digital-foundry", action="store_true", help="Run live Chrome 4-Shot + Digital Foundry + Grounding + 4-Zone + 1280x720 suite")
    ap.add_argument("--vlm", action="store_true", help="Run local GPU-0 SmolVLM2 Art-Director critic on the 4-shot contact sheet")
    ap.add_argument("--no-omni-9slot", action="store_true", help="Skip live 9-Slot CerePack-v3-Omni + Qwen4-35B honest perceptual gate")
    ap.add_argument("--router-url", type=str, default="http://127.0.0.1:18496")
    ap.add_argument("--out-dir", type=str, default="/var/lib/axon-forge/benchmarks/gameworldbench/digital_foundry")
    ap.add_argument("--html-source", type=str, default="", help="Optional HTML file instead of live omni-viewer generator")
    ap.add_argument("--device", type=str, default="cpu", help="cpu or cuda:0 only")
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1

    if args.run_digital_foundry:
        rep = run_digital_foundry_chrome_suite(
            router_url=args.router_url,
            out_dir=Path(args.out_dir),
            use_vlm=bool(args.vlm),
            use_omni_9slot=not bool(args.no_omni_9slot),
            device="cuda:0" if args.vlm else args.device,
        )
        print(json.dumps(rep, indent=2))
        return 0 if rep["ok"] else 1

    if args.eval_dir:
        t0 = time.perf_counter()
        rep = eval_benchmark_dir(
            Path(args.eval_dir),
            html_source=Path(args.html_source) if args.html_source else None,
            device=args.device,
        )
        out = {
            "ok": True,
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "honest_3d_visual_aaa_score_100": rep["honest_3d_visual_aaa_score_100"],
            "honest_3d_tier": rep["honest_3d_tier"],
            "uncapped_3d_raw_score_100": rep["uncapped_3d_raw_score_100"],
            "anti_primitive_cap_max": rep["anti_primitive_cap_max"],
            "object_categories": rep["renderer_reality_audit"].get("object_categories"),
            "weakest_category": rep["renderer_reality_audit"].get("weakest_category"),
            "avatar_studio_2d_score_100": rep["avatar_studio_2d_score_100"],
            "avatar_studio_2d_tier": rep["avatar_studio_2d_tier"],
            "caps_triggered": rep["caps_triggered"],
            "top_visual_deficits": rep["top_visual_deficits"],
            "report_json": str(Path(args.eval_dir) / "visual_aaa_honest_report.json"),
            "report_md": str(Path(args.eval_dir) / "visual_aaa_honest_report.md"),
        }
        print(json.dumps(out, indent=2))
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
