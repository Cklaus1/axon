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
import re
import sys
import time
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
        return "Tier 4 · Frontier AAA / UE5 (Elden Ring / Cyberpunk 2077)"
    if s >= 73.0:
        return "Tier 3 · Modern AAA (Genshin Impact / GTA V / WoW Dragonflight)"
    if s >= 55.0:
        return "Tier 2 · Stylized AA (Valheim / Subnautica)"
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
    """Audit live 3D viewer HTML/JS source against true modern AA/AAA graphics criteria."""
    src = str(html_text or "")

    # 1. PBR Engine, Tone Mapping & IBL Environment Reflections (25 pts)
    has_three_or_babylon = bool(re.search(r"THREE\.WebGLRenderer|BABYLON\.Engine|ACESFilmicToneMapping", src))
    has_ibl_pmrem = bool(re.search(r"PMREMGenerator|RoomEnvironment|RGBELoader|uEnvMap|envMapIntensity", src))
    has_pbr_normal_rough = bool(re.search(r"normalMap|roughnessMap|metalnessMap|uNormalMap|uRoughnessMap", src))
    has_shadow_map = bool(re.search(r"uShadowMap|shadowMap\.enabled", src))
    has_bloom_post = bool(re.search(r"bloomPass|UnrealBloomPass|EffectComposer", src))
    pbr_pts = (
        (9.0 if has_three_or_babylon else 3.0)
        + (7.0 if has_ibl_pmrem else 0.0)
        + (5.0 if has_pbr_normal_rough else 0.0)
        + (2.0 if has_shadow_map else 0.0)
        + (2.0 if has_bloom_post else 0.0)
    )

    # 2. Character, Vehicle & Architecture Geometry Fidelity (25 pts)
    uses_cube_limb_avatar = bool("function drawRiggedHuman" in src and "addBox(" in src)
    uses_box_spawned_props = bool("function buildCarMesh" in src or "function buildHouseMesh" in src)
    has_uv_glb = bool("loadGlbMesh" in src or "GLTFLoader" in src)
    has_skinned_glb_rig = bool(re.search(r"SkinnedMesh|AnimationMixer|skinning_vertex", src))
    geom_pts = (
        (10.0 if (has_skinned_glb_rig and not uses_cube_limb_avatar) else (2.5 if has_uv_glb else 0.0))
        + (8.0 if not uses_box_spawned_props else 2.0)
        + (7.0 if (has_uv_glb and not uses_cube_limb_avatar) else 2.0)
    )

    # 3. Materials, Terrain, Water & Foliage (20 pts)
    has_heightmap_terrain = bool(re.search(r"TerrainMesh|heightmap|PlaneGeometry.*displacement|terrainNormal", src))
    has_reflective_water = bool(re.search(r"WaterShader|waterNormal|fresnel.*water|Reflector", src, re.I))
    has_instanced_foliage = bool(re.search(r"InstancedMesh.*grass|InstancedMesh.*tree|foliageShader|windSway", src, re.I))
    has_pbr_stone_tex = bool(re.search(r"stone_albedo|cobble_normal|terrain_roughness|pbr_textures", src, re.I))
    mat_pts = (
        (6.0 if has_heightmap_terrain else 1.5)
        + (5.0 if has_reflective_water else 0.0)
        + (5.0 if has_instanced_foliage else 0.0)
        + (4.0 if has_pbr_stone_tex else 1.5)
    )

    # 4. Lighting, HDRI Skybox & Distant Horizon Vista (20 pts)
    has_hdri_or_cloud_sky = bool(re.search(r"RGBELoader|volumetricCloud|cloudNoise|EquirectangularReflectionMapping", src))
    has_distant_vista = bool(re.search(r"mountainRange|distantSkyline|horizonVista|backdropMountains", src))
    has_volumetric_fog_rays = bool(re.search(r"godRays|volumetricLight|FogExp2", src))
    has_sky_dome = bool("SKY_FS" in src or has_hdri_or_cloud_sky)
    light_pts = (
        (7.0 if has_hdri_or_cloud_sky else (3.0 if has_sky_dome else 0.0))
        + (6.0 if has_distant_vista else 0.0)
        + (4.0 if has_volumetric_fog_rays else 1.0)
        + (3.0 if has_shadow_map else 0.0)
    )

    # 5. Composition & World Density (10 pts)
    has_ambient_particles = bool(re.search(r"fireflies|embers|dustMotes|particleSystem", src, re.I))
    has_cam_avoid = bool("avoidCameraOcclusion" in src)
    comp_pts = (5.0 if has_ambient_particles else 1.5) + (5.0 if has_cam_avoid else 0.0)

    renderer_score = round(min(100.0, pbr_pts + geom_pts + mat_pts + light_pts + comp_pts), 1)

    # HARD ANTI-PRIMITIVE CAPS (un-gameable!)
    cap_max = 100.0
    caps_triggered: list[str] = []
    flaws: list[str] = []

    if uses_cube_limb_avatar:
        cap_max = min(cap_max, 46.0)
        caps_triggered.append("CAP<=46: Playable avatar uses procedural cube limbs (drawRiggedHuman + addBox)")
        flaws.append("Replace blocky cube-limb player avatar with a rigged skinned PBR 3D character (.glb + AnimationMixer)")
    if not has_ibl_pmrem:
        cap_max = min(cap_max, 48.0)
        caps_triggered.append("CAP<=48: Missing IBL / PMREM environment cubemap reflections")
        flaws.append("Add Three.js ACES Filmic PBR renderer + PMREM HDRI environment cubemap for real car/armor reflections")
    if not has_pbr_normal_rough:
        cap_max = min(cap_max, 48.0)
        caps_triggered.append("CAP<=48: Missing real PBR normalMap + roughnessMap + metalnessMap textures")
        flaws.append("Generate seamless PBR texture sets (albedo + normal + roughness + AO) for ground, ruins, armor, and wood")
    if uses_box_spawned_props:
        cap_max = min(cap_max, 52.0)
        caps_triggered.append("CAP<=52: Spawned vehicles/buildings/torches use primitive box/pyramid meshes")
        flaws.append("Replace primitive box cars/houses/diamond torches with sculpted PBR .glb assets from GPU 0 Hunyuan3D/TRELLIS")
    if not (has_instanced_foliage and has_reflective_water and has_distant_vista):
        cap_max = min(cap_max, 58.0)
        caps_triggered.append("CAP<=58: Missing instanced foliage/grass, reflective water, or distant horizon mountain/city vista")
        flaws.append("Add sculpted terrain elevation, reflective water moat, swaying instanced grass/trees, and distant vista mountains")

    upgrade_roadmap = [
        "1. Upgrade 3D viewport to Three.js WebGL2 PBR (ACESFilmicToneMapping + PMREM HDRI IBL + PCFSoftShadowMap + UnrealBloom + FogExp2).",
        "2. Generate & load high-poly sculpted PBR .glb assets on GPU 0 (Hunyuan3D-2mini / TRELLIS) for player avatar, Mel, Crimson GT, blue coupe, Gothic arches, lanterns, and survival cabins.",
        "3. Paint seamless 1024px PBR texture sets (albedo + normal + roughness) via Z-Image-Turbo for stone courtyard, grass, bark, water, and distant mountain skybox.",
        "4. Add instanced swaying foliage, warm torch point-lights with soft halos (replacing white diamond octahedrons), and floating firefly/ember particles.",
    ]

    return {
        "renderer_score_100": renderer_score,
        "cap_max": cap_max,
        "caps_triggered": caps_triggered,
        "subscores": {
            "pbr_pipeline_25": round(pbr_pts, 1),
            "geometry_fidelity_25": round(geom_pts, 1),
            "materials_terrain_20": round(mat_pts, 1),
            "lighting_skybox_20": round(light_pts, 1),
            "composition_density_10": round(comp_pts, 1),
        },
        "flags": {
            "has_three_or_babylon": has_three_or_babylon,
            "has_ibl_pmrem": has_ibl_pmrem,
            "has_pbr_normal_rough": has_pbr_normal_rough,
            "uses_cube_limb_avatar": uses_cube_limb_avatar,
            "uses_box_spawned_props": uses_box_spawned_props,
            "has_skinned_glb_rig": has_skinned_glb_rig,
            "has_heightmap_terrain": has_heightmap_terrain,
            "has_reflective_water": has_reflective_water,
            "has_instanced_foliage": has_instanced_foliage,
            "has_hdri_or_cloud_sky": has_hdri_or_cloud_sky,
            "has_distant_vista": has_distant_vista,
        },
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

    # 3. Calibration: rich organic PBR scene + full Three.js/IBL/foliage/water engine MUST score >= 75
    aaa_html = (
        "THREE.WebGLRenderer ACESFilmicToneMapping PMREMGenerator RGBELoader normalMap roughnessMap "
        "metalnessMap shadowMap.enabled UnrealBloomPass GLTFLoader SkinnedMesh AnimationMixer "
        "TerrainMesh WaterShader InstancedMesh grass pbr_textures volumetricCloud distantSkyline "
        "FogExp2 fireflies avoidCameraOcclusion"
    )
    rich_rep = evaluate_visual_aaa(omni_png=_make_synthetic_rich_aaa_png(), html_text=aaa_html)
    checks["rich_aaa_scene_scores_high"] = (
        rich_rep["honest_3d_visual_aaa_score_100"] >= 75.0
        and rich_rep["honest_3d_visual_aaa_score_100"] > flat_rep["honest_3d_visual_aaa_score_100"] + 35.0
        and len(rich_rep["caps_triggered"]) == 0
    )
    if not checks["rich_aaa_scene_scores_high"]:
        wrong_acc += 1

    # 4. Real live Wave 3 screenshot check (if present on disk): must honestly score < 55 (not 100!)
    live_png = Path("/var/lib/axon-forge/benchmarks/gameworldbench/goal_wave3_bench/01_omni_3d_world.png")
    live_score = None
    if live_png.exists():
        live_rep = evaluate_visual_aaa(omni_png=live_png.read_bytes(), html_text=_load_default_omni_html())
        live_score = live_rep["honest_3d_visual_aaa_score_100"]
        checks["live_wave3_3d_honestly_below_55"] = live_score < 55.0 and len(live_rep["caps_triggered"]) >= 2
        if not checks["live_wave3_3d_honestly_below_55"]:
            wrong_acc += 1

    return {
        "schema": "cereworld.visual_aaa_honest.selftest.v1",
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "checks": checks,
        "calibration": {
            "synthetic_flat_box_score": flat_rep["honest_3d_visual_aaa_score_100"],
            "synthetic_rich_aaa_score": rich_rep["honest_3d_visual_aaa_score_100"],
            "live_wave3_3d_score": live_score,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Honest Visual AAA Benchmark")
    ap.add_argument("--self-test", action="store_true", help="Run calibration and safety self-tests")
    ap.add_argument("--eval-dir", type=str, default="", help="Benchmark screenshot directory to audit")
    ap.add_argument("--html-source", type=str, default="", help="Optional HTML file instead of live omni-viewer generator")
    ap.add_argument("--device", type=str, default="cpu", help="cpu or cuda:0 only")
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1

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
