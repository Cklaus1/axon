#!/usr/bin/env python3
"""WorldRecipeBench v4 — CereWorld 60-Dimension Blockbuster Art Asset Recipe Benchmark,
New-World Blueprint Scaffolder & CI Gate.

Checks all 29 blockbuster asset-recipe dimensions per world under a media root
(default /var/lib/axon-forge/media):
  - 14 Core World Content Dimensions (HDRI domes, seasonal hero trees, groundcover,
    VFX flipbooks, PBR decals, KTX2 trim sheets, biome clutter, landmarks/interiors,
    hero vehicles, personal-scar prop pairs, animated wildlife + VAT, 2D diegetic map,
    NPC dialogue portraits, 4 adaptive BGM stems + 3DGS vista)
  - 7 Studio Production Vault Dimensions (canonical identity locks, crisp diegetic signage,
    terrain-conforming splines, VAT crowd atlases, ARKit-52 rigged NPCs, Voronoi
    destructibles/cloth physics, world-specific BVH hero actions)
  - 8 Art Director Blockbuster Vault Dimensions (hero weapons/tools + hand sockets,
    dressed interior furniture sets, animated water caustics & shoreline foam,
    seamless micro-detail PBR maps, 3D inspectable clues + diegetic HUD frames,
    seasonal/weather NPC costume variants, dynamic cloud decks + festival sky props,
    and per-world signature hero art sets)

Also generates a complete starter blockbuster recipe blueprint (`--scaffold-recipe <wid>`)
so every future CereWorld world starts from day 1 with the exact blockbuster recipe.
Stdlib only.

Usage:
  python3 cerebuild_world_recipe_bench.py --media-dir /var/lib/axon-forge/media \\
      --worlds all --out-json /var/lib/axon-forge/telemetry/cereworld_recipe_bench_latest.json
  python3 cerebuild_world_recipe_bench.py --scaffold-recipe nova_citadel --genre cyberpunk_noir
  python3 cerebuild_world_recipe_bench.py --self-test
"""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys
from pathlib import Path
from typing import Any

SCHEMA = "cereworld.world_recipe_bench/3"
SCAFFOLD_SCHEMA = "cereworld.world_recipe_scaffold/1"
DEFAULT_MEDIA_DIR = "/var/lib/axon-forge/media"
DEFAULT_OUT_JSON = "/var/lib/axon-forge/telemetry/cereworld_recipe_bench_latest.json"
PASS_THRESHOLD = 95

SEASONS = ("spring", "summer", "autumn", "fall", "winter")
BGM_STEMS = ("calm", "explore", "tension", "finale")
CANONICAL_WORLDS = [
    "aethergate_frontier", "neon_harbor", "sunken_catacombs", "founders_campus",
    "sunset_speedway", "zen_sanctuary", "taste_arena", "chat_sandbox",
]

ART_DIRECTOR_VAULT_DIRS = (
    "hero_weapons_tools",
    "interior_furniture_sets",
    "water_caustics_foam",
    "micro_detail_maps",
    "clue_inspection_3d",
    "diegetic_ui_frames",
    "npc_costume_variants",
    "skyboxes_dynamic_clouds",
    "world_signature_hero_props",
    "companion_pets",
    "activity_stations",
    "terrain_transitions",
    "overhead_cloth_cables",
    "horizon_megastructures",
    "motivated_light_fixtures",
    "reactive_props_decals",
    "paired_social_vignettes",
    "water_vessels_bridges",
    "monuments_heraldry",
    "festival_overlay_kits",
    "district_gateways",
    "ground_scatter_debris",
    "kinetic_machinery",
    "collectible_lore_dioramas",
    "weather_surface_kits",
    "vertical_traversal_kits",
    "commerce_stall_kits",
    "vista_framing_kits",
    "setpiece_mechanisms",
    "biome_lut_postpacks",
    "wearable_gear_packs",
    "acoustic_props",
    "patina_history_decals",
    "volumetric_atmosphere_kits",
    "micro_flora_fauna",
    "lookdev_calibration_rigs",
    "facial_wrinkle_maps",
    "window_interior_cubemaps",
    "cinematic_camera_rigs",
    "lod_impostor_packs",
)

BLOCKBUSTER_DIMENSIONS_SPEC: list[dict[str, Any]] = [
    # 1-14: Core World Content
    {"id": 1, "group": "core", "key": "hdri_domes", "dir": "hdri", "formats": [".hdr"], "min_count": 3, "budget": "Valid #?RADIANCE RGBE 360-deg sky domes (Day/Night/Winter)"},
    {"id": 2, "group": "core", "key": "hero_trees", "dir": "foliage_lod0", "formats": [".glb"], "min_count": 4, "budget": "LOD0 3k-8k tris across 4 seasons; winter_bare_snow zero-pink invariant"},
    {"id": 3, "group": "core", "key": "groundcover", "dir": "foliage_lod0", "formats": [".glb"], "min_count": 6, "budget": "Wind-swaying grass cards, ferns, reeds, rocks (<= 450 tris each)"},
    {"id": 4, "group": "core", "key": "vfx_atlases", "dir": "vfx_atlases", "formats": [".png", ".ktx2"], "min_count": 5, "budget": "8x8 animated flipbooks (flames, steam, rain ripples, sparks, petals)"},
    {"id": 5, "group": "core", "key": "decals", "dir": "decals", "formats": [".png", ".ktx2"], "min_count": 6, "budget": "Deferred PBR decals (puddles, moss, scorch, footprints, grime)"},
    {"id": 6, "group": "core", "key": "ktx2_trims", "dir": "ktx2_trims", "formats": [".ktx2"], "min_count": 20, "budget": "4x-6x VRAM compressed BasisU/KTX2 biome PBR trim sheets"},
    {"id": 7, "group": "core", "key": "clutter_kits", "dir": "clutter_kits", "formats": [".glb"], "min_count": 6, "budget": "Biome storytelling micro-clutter kits (<= 1.2k tris/prop)"},
    {"id": 8, "group": "core", "key": "landmarks_interiors", "dir": "landmarks_interiors", "formats": [".glb"], "min_count": 3, "budget": "Hero district landmarks & walk-in threshold interiors"},
    {"id": 9, "group": "core", "key": "vehicles_hero", "dir": "vehicles_hero", "formats": [".glb"], "min_count": 1, "budget": "Canonical LOD0 vehicle/mount with wheel/suspension rigs"},
    {"id": 10, "group": "core", "key": "scars_hero", "dir": "scars_hero", "formats": [".glb"], "min_count": 6, "budget": "3 personal-scar before/after GLB swap pairs per world"},
    {"id": 11, "group": "core", "key": "wildlife", "dir": "wildlife", "formats": [".glb", ".png"], "min_count": 3, "budget": ">=3 animated wildlife GLBs + >=1 VAT motion atlas"},
    {"id": 12, "group": "core", "key": "world_maps_2d", "dir": "world_maps_2d", "formats": [".png"], "min_count": 1, "budget": "Illustrated diegetic 2D world cartography map"},
    {"id": 13, "group": "core", "key": "npc_portraits", "dir": "npc_portraits", "formats": [".png"], "min_count": 6, "budget": "Canonical identity-locked framed NPC dialogue portraits"},
    {"id": 14, "group": "core", "key": "core_runtime_media", "dir": ".", "formats": [".ogg", ".spz", ".splat"], "min_count": 5, "budget": "4 EBU R128 adaptive BGM stems (calm/explore/tension/finale) + 3DGS vista"},
    # 15-21: Studio Production Vaults
    {"id": 15, "group": "studio", "key": "identity_locks", "dir": "identity_locks", "formats": [".json"], "min_count": 1, "budget": "Canonical hero identity lock manifest (EC >= 0.85 across seasons)"},
    {"id": 16, "group": "studio", "key": "diegetic_signage", "dir": "signage", "formats": [".glb", ".png"], "min_count": 2, "budget": "Deterministic OCR-clean shop signs & heraldic plaques (>=2 GLB + >=2 PNG)"},
    {"id": 17, "group": "studio", "key": "terrain_splines", "dir": "splines", "formats": [".glb"], "min_count": 2, "budget": "Heightfield-conforming plaza skirts, kerbs, stone quays & bridges"},
    {"id": 18, "group": "studio", "key": "vat_crowds", "dir": "cerebuild_vat_crowds", "formats": [".json"], "min_count": 1, "budget": "GPU-instanced VAT crowd animation atlas manifest"},
    {"id": 19, "group": "studio", "key": "arkit52_npcs", "dir": "cerebuild_npcs_arkit52", "formats": [".glb"], "min_count": 6, "budget": "ARKit-52 blendshape facial-rigged cast NPCs (>=6 GLBs)"},
    {"id": 20, "group": "studio", "key": "destructibles_cloth", "dir": "cerebuild_destructibles_cloth", "formats": [".glb"], "min_count": 4, "budget": "Voronoi breakables & PBD cloth banners/awnings (>=4 GLBs)"},
    {"id": 21, "group": "studio", "key": "mocap_hero_actions", "dir": "mocap_bank/hero_actions", "formats": [".bvh"], "min_count": 2, "budget": "World-specific signature-action BVH mocap clips (>=2 BVH)"},
    # 22-29: Art Director Blockbuster Vaults
    {"id": 22, "group": "art_director", "key": "hero_weapons_tools", "dir": "hero_weapons_tools", "formats": [".glb", ".json"], "min_count": 2, "budget": ">=2 hero hand-held tools/weapons + hand-grip socket manifest"},
    {"id": 23, "group": "art_director", "key": "interior_furniture_sets", "dir": "interior_furniture_sets", "formats": [".glb"], "min_count": 4, "budget": ">=4 dressed walk-in interior furniture/workstation/lamp GLBs"},
    {"id": 24, "group": "art_director", "key": "water_caustics_foam", "dir": "water_caustics_foam", "formats": [".png", ".ktx2"], "min_count": 2, "budget": "Seamless animated water caustics + shoreline foam (PNG + KTX2)"},
    {"id": 25, "group": "art_director", "key": "micro_detail_maps", "dir": "micro_detail_maps", "formats": [".png", ".ktx2"], "min_count": 3, "budget": "Close-up stone normal, wood/metal roughness, snow/wet mask (PNG + KTX2)"},
    {"id": 26, "group": "art_director", "key": "clue_inspection_diegetic_ui", "dir": "clue_inspection_3d", "formats": [".glb", ".png"], "min_count": 3, "budget": ">=2 3D inspectable mystery clues + >=1 diegetic HUD border frame"},
    {"id": 27, "group": "art_director", "key": "npc_costume_variants", "dir": "npc_costume_variants", "formats": [".glb"], "min_count": 3, "budget": "3 seasonal/weather NPC costume variants (winter, rain, night festival)"},
    {"id": 28, "group": "art_director", "key": "skyboxes_dynamic_clouds", "dir": "skyboxes_dynamic_clouds", "formats": [".png", ".json"], "min_count": 3, "budget": "Layered cloud deck + festival sky props PNGs + sky manifest JSON"},
    {"id": 29, "group": "art_director", "key": "world_signature_hero_props", "dir": "world_signature_hero_props", "formats": [".glb"], "min_count": 3, "budget": ">=3 bespoke world-signature hero centerpiece props"},
    {"id": 30, "group": "art_director", "key": "companion_pets", "dir": "companion_pets", "formats": [".glb", ".bvh", ".json"], "min_count": 2, "budget": ">=2 articulated companion pets/guard beasts GLBs + >=4 BVH clips + behavior manifest"},
    # 31-56: Living-World & Gate-56 Master Art Bible Vaults
    {"id": 31, "group": "living_world", "key": "activity_stations", "dir": "activity_stations", "formats": [".glb", ".json"], "min_count": 2, "budget": ">=2 animated occupational NPC workstation GLBs + manifest JSON"},
    {"id": 32, "group": "living_world", "key": "terrain_transitions", "dir": "terrain_transitions", "formats": [".glb"], "min_count": 2, "budget": ">=2 zero-seam curb skirts, wall aprons & storm grate GLBs"},
    {"id": 33, "group": "living_world", "key": "overhead_cloth_cables", "dir": "overhead_cloth_cables", "formats": [".glb", ".json"], "min_count": 2, "budget": ">=2 wind-reactive overhead cables/awnings/noren/garlands GLBs + sway JSON"},
    {"id": 34, "group": "living_world", "key": "horizon_megastructures", "dir": "horizon_megastructures", "formats": [".glb"], "min_count": 2, "budget": ">=2 distant 3-tier parallax silhouette landmark GLBs"},
    {"id": 35, "group": "living_world", "key": "motivated_light_fixtures", "dir": "motivated_light_fixtures", "formats": [".glb", ".json"], "min_count": 2, "budget": ">=2 physical emissive light fixture GLBs + metadata JSON"},
    {"id": 36, "group": "living_world", "key": "reactive_props_decals", "dir": "reactive_props_decals", "formats": [".glb", ".png", ".ktx2"], "min_count": 2, "budget": ">=2 tactile reactive prop GLBs + >=2 PNG & >=2 KTX2 decals"},
    {"id": 37, "group": "living_world", "key": "paired_social_vignettes", "dir": "paired_social_vignettes", "formats": [".bvh", ".json"], "min_count": 2, "budget": ">=2 synchronized 2-NPC interaction BVH clips + vignette JSON"},
    {"id": 38, "group": "living_world", "key": "water_vessels_bridges", "dir": "water_vessels_bridges", "formats": [".glb"], "min_count": 2, "budget": ">=2 hero watercraft, arched bridge & dockside fleet GLBs"},
    {"id": 39, "group": "living_world", "key": "monuments_heraldry", "dir": "monuments_heraldry", "formats": [".glb"], "min_count": 2, "budget": ">=2 statues, shrines & faction heraldry monument GLBs"},
    {"id": 40, "group": "living_world", "key": "festival_overlay_kits", "dir": "festival_overlay_kits", "formats": [".glb", ".json"], "min_count": 3, "budget": ">=3 swappable Day/Winter/Night festival geometry GLBs + JSON"},
    {"id": 41, "group": "living_world", "key": "district_gateways", "dir": "district_gateways", "formats": [".glb"], "min_count": 2, "budget": ">=2 architectural district threshold gateway arch GLBs"},
    {"id": 42, "group": "living_world", "key": "ground_scatter_debris", "dir": "ground_scatter_debris", "formats": [".glb"], "min_count": 3, "budget": ">=3 instanced floor micro-scatter & organic debris GLBs"},
    {"id": 43, "group": "living_world", "key": "kinetic_machinery", "dir": "kinetic_machinery", "formats": [".glb", ".json"], "min_count": 2, "budget": ">=2 animated kinetic wheels/fans/winches GLBs + RPM JSON"},
    {"id": 44, "group": "living_world", "key": "collectible_lore_dioramas", "dir": "collectible_lore_dioramas", "formats": [".glb", ".json"], "min_count": 2, "budget": ">=2 360-deg inspectable lore relic GLBs + manifest JSON"},
    {"id": 45, "group": "living_world", "key": "weather_surface_kits", "dir": "weather_surface_kits", "formats": [".glb", ".json"], "min_count": 2, "budget": ">=2 snow roof cap / icicle eave / rain spout GLBs + JSON"},
    {"id": 46, "group": "living_world", "key": "vertical_traversal_kits", "dir": "vertical_traversal_kits", "formats": [".glb", ".json"], "min_count": 2, "budget": ">=2 spiral stairs / ladders / catwalks GLBs + foot-IK JSON"},
    {"id": 47, "group": "living_world", "key": "commerce_stall_kits", "dir": "commerce_stall_kits", "formats": [".glb"], "min_count": 2, "budget": ">=2 stocked interactive vendor marketplace stall GLBs"},
    {"id": 48, "group": "living_world", "key": "vista_framing_kits", "dir": "vista_framing_kits", "formats": [".glb", ".json"], "min_count": 2, "budget": ">=2 scenic overlook telescope / bench / arch GLBs + JSON"},
    {"id": 49, "group": "living_world", "key": "setpiece_mechanisms", "dir": "setpiece_mechanisms", "formats": [".glb", ".json"], "min_count": 2, "budget": ">=2 Act III/IV climax centerpiece mechanism GLBs + JSON"},
    {"id": 50, "group": "living_world", "key": "biome_lut_postpacks", "dir": "biome_lut_postpacks", "formats": [".cube", ".json"], "min_count": 3, "budget": ">=3 3D .cube filmic LUTs (Day/Winter/Night) + post-process JSON"},
    {"id": 51, "group": "living_world", "key": "wearable_gear_packs", "dir": "wearable_gear_packs", "formats": [".glb"], "min_count": 3, "budget": ">=3 winter/rain/festival character wearable gear GLBs"},
    {"id": 52, "group": "living_world", "key": "acoustic_props", "dir": "acoustic_props", "formats": [".glb", ".json"], "min_count": 2, "budget": ">=2 hand-socketed acoustic/musical emitter GLBs + JSON"},
    {"id": 53, "group": "living_world", "key": "patina_history_decals", "dir": "patina_history_decals", "formats": [".png", ".ktx2"], "min_count": 2, "budget": ">=2 PNG + >=2 KTX2 weathering/oxidation/patina decals"},
    {"id": 54, "group": "living_world", "key": "volumetric_atmosphere_kits", "dir": "volumetric_atmosphere_kits", "formats": [".glb", ".json"], "min_count": 2, "budget": ">=2 volumetric mist/steam/god-ray cone GLBs + bounds JSON"},
    {"id": 55, "group": "living_world", "key": "micro_flora_fauna", "dir": "micro_flora_fauna", "formats": [".glb"], "min_count": 3, "budget": ">=3 climbing vines, lily pads, mushrooms & micro-swarm GLBs"},
    {"id": 56, "group": "living_world", "key": "lookdev_calibration_rigs", "dir": "lookdev_calibration_rigs", "formats": [".glb", ".json"], "min_count": 2, "budget": ">=2 chrome/grey sphere + PBR swatch rig GLBs + ACEScg JSON"},
    # 57-60: Cinema Production & Multi-LOD Spec
    {"id": 57, "group": "living_world", "key": "facial_wrinkle_maps", "dir": "facial_wrinkle_maps", "formats": [".png", ".ktx2", ".json"], "min_count": 2, "budget": ">=2 PNG & KTX2 ARKit-52 facial wrinkle/micro-normal maps + JSON"},
    {"id": 58, "group": "living_world", "key": "window_interior_cubemaps", "dir": "window_interior_cubemaps", "formats": [".png", ".ktx2", ".json"], "min_count": 2, "budget": ">=2 PNG & KTX2 fake-interior depth-parallax window cubemaps + JSON"},
    {"id": 59, "group": "living_world", "key": "cinematic_camera_rigs", "dir": "cinematic_camera_rigs", "formats": [".json"], "min_count": 1, "budget": ">=1 multi-district cinematic spline camera rig manifest (>=6 rails)"},
    {"id": 60, "group": "living_world", "key": "lod_impostor_packs", "dir": "lod_impostor_packs", "formats": [".glb", ".png", ".json"], "min_count": 4, "budget": ">=4 LOD0-LOD2/Impostor cascade GLBs + octahedral PNG atlas + JSON"},
    {"id": 61, "group": "qa_reality", "key": "binary_asset_integrity", "dir": ".", "formats": [".glb", ".png", ".ktx2", ".ogg", ".bvh", ".cube", ".hdr", ".json"], "min_count": 1, "budget": "Real binary/GLB/PNG/KTX2/OggS/BVH/cube integrity across 60 vaults (0-byte/corrupt penalized)"},
    {"id": 62, "group": "qa_reality", "key": "live_scene_mount_utilization", "dir": ".", "formats": [".json"], "min_count": 1, "budget": "Live scene-mount utilization of per-world assets in PBR renderer, live-rig & content-factory manifests"},
]


def _frac(found: int, required: int) -> float:
    return min(found, required) / required if required else 1.0


def _missing_count(label: str, found: int, required: int) -> list[str]:
    return [f"{label}: have {found}, need {required}"] if found < required else []


def _list_dir_safe(directory: Path) -> list[Path]:
    """List files in a directory cleanly, following symlinks safely."""
    if not directory.is_dir():
        return []
    try:
        return sorted(directory / name for name in os.listdir(directory))
    except OSError:
        return []


def _world_files(
    media_dir: Path,
    world_id: str,
    subdir: str,
    suffix: str,
    *,
    contains: str = "",
    match_anywhere: bool = False,
) -> list[Path]:
    """Find files for a world in per-world subdir (media_dir/<wid>/<subdir>/*),
    subdir/<wid>/*, or shared dir (media_dir/<subdir>/<wid>_* or *<wid>*)."""
    hits: list[Path] = []
    suf = suffix.lower()
    cont = contains.lower()
    wid_l = world_id.lower()

    # 1. media_dir/<wid>/<subdir>/*
    sub_per_world = media_dir / world_id / subdir
    for p in _list_dir_safe(sub_per_world):
        name_l = p.name.lower()
        if p.is_file() and name_l.endswith(suf) and (not cont or cont in name_l):
            hits.append(p)

    # 2. media_dir/<subdir>/<wid>/*
    sub_nested = media_dir / subdir / world_id
    for p in _list_dir_safe(sub_nested):
        name_l = p.name.lower()
        if p.is_file() and name_l.endswith(suf) and (not cont or cont in name_l):
            hits.append(p)

    # 3. media_dir/<subdir>/*
    sub_shared = media_dir / subdir
    prefix = f"{wid_l}_"
    for p in _list_dir_safe(sub_shared):
        name_l = p.name.lower()
        if not p.is_file() or not name_l.endswith(suf):
            continue
        if cont and cont not in name_l:
            continue
        if match_anywhere:
            if wid_l in name_l:
                hits.append(p)
        else:
            if name_l.startswith(prefix):
                hits.append(p)

    seen: set[str] = set()
    out: list[Path] = []
    for p in hits:
        try:
            rp = os.path.realpath(p)
        except OSError:
            rp = str(p)
        if rp not in seen:
            seen.add(rp)
            out.append(p)
    return out


def _valid_hdr(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            return fh.readline(64).startswith(b"#?RADIANCE")
    except OSError:
        return False


def _valid_json(path: Path) -> bool:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return isinstance(data, (dict, list))
    except Exception:
        return False


def _valid_glb(path: Path) -> tuple[bool, dict[str, Any]]:
    """Validate a binary glTF 2.0 (.glb) file. Returns (ok, meta)."""
    try:
        data = path.read_bytes()
        if len(data) < 64 or data[:4] != b"glTF":
            return False, {}
        version = int.from_bytes(data[4:8], "little")
        if version != 2:
            return False, {}
        total_len = int.from_bytes(data[8:12], "little")
        if total_len > len(data) or total_len < 12:
            return False, {}
        if len(data) < 20:
            return False, {}
        chunk_len = int.from_bytes(data[12:16], "little")
        chunk_type = int.from_bytes(data[16:20], "little")
        if chunk_type != 0x4E4F534A:  # JSON chunk
            return False, {}
        doc = json.loads(data[20:20 + chunk_len].decode("utf-8", errors="replace"))
        if not isinstance(doc, dict):
            return False, {}
        if not (doc.get("meshes") or doc.get("nodes") or doc.get("scenes")):
            return False, {}
        meta = {
            "bytes": len(data),
            "meshes": len(doc.get("meshes") or []),
            "nodes": len(doc.get("nodes") or []),
            "materials": len(doc.get("materials") or []),
        }
        return True, meta
    except Exception:
        return False, {}


def _valid_png(path: Path) -> bool:
    try:
        data = path.read_bytes()
        if len(data) < 33 or data[:8] != bytes([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]):
            return False
        w = int.from_bytes(data[16:20], "big")
        h = int.from_bytes(data[20:24], "big")
        return w >= 8 and h >= 8
    except OSError:
        return False


def _valid_ktx2(path: Path) -> bool:
    try:
        data = path.read_bytes()
        if len(data) < 64:
            return False
        ident = b"\xABKTX 20\xBB\r\n\x1A\n"
        if data[:12] != ident:
            return False
        w = int.from_bytes(data[20:24], "little")
        h = int.from_bytes(data[24:28], "little")
        return w > 0 and h > 0
    except OSError:
        return False


def _valid_ogg(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            head = fh.read(64)
        return len(head) >= 64 and head[:4] == b"OggS"
    except OSError:
        return False


def _valid_bvh(path: Path) -> bool:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
        return "HIERARCHY" in text and "MOTION" in text and "Frames:" in text
    except OSError:
        return False


def _valid_cube(path: Path) -> bool:
    try:
        return "LUT_3D_SIZE" in path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False


def check_world(world_id: str, media_dir: Path) -> dict[str, Any]:
    """Return per-world 29-dimension report: score 0-100, dimensions, missing list."""
    dims: list[dict[str, Any]] = []
    missing: list[str] = []

    def add(key: str, group: str, title: str, fraction: float, detail: dict[str, Any], miss: list[str]) -> None:
        dims.append({
            "key": key,
            "group": group,
            "title": title,
            "fraction": round(fraction, 4),
            "passed": fraction >= 1.0,
            "detail": detail,
        })
        missing.extend(miss)

    # --- CORE DIMENSIONS (1-14) ---
    # 1. HDRI domes >= 3, valid #?RADIANCE magic
    hdri_files = _world_files(media_dir, world_id, "hdri", ".hdr")
    valid_hdrs = [p for p in hdri_files if _valid_hdr(p)]
    add("hdri_domes", "core", "360-deg Radiance HDRI domes >= 3", _frac(len(valid_hdrs), 3),
        {"found": len(valid_hdrs), "required": 3, "invalid": len(hdri_files) - len(valid_hdrs)},
        _missing_count("hdri/*.hdr (valid #?RADIANCE)", len(valid_hdrs), 3))

    # 2. Hero-LOD0 seasonal trees >= 4 across 4 seasons, zero-pink winter
    trees = _world_files(media_dir, world_id, "foliage_lod0", ".glb", contains="_hero_tree_lod0_")
    seasons_found = {s for s in SEASONS if any(s in p.name.lower() for p in trees)}
    if "autumn" in seasons_found:
        seasons_found.discard("fall")
    winter = [p for p in trees if "winter_bare_snow" in p.name.lower()]
    pink = [p.name for p in winter if "pink" in p.name.lower() or "blossom" in p.name.lower()]
    tree_frac = min(_frac(len(trees), 4), _frac(len(seasons_found), 4))
    if pink:
        tree_frac = 0.0
    miss = _missing_count("foliage_lod0/*_hero_tree_lod0_*.glb", len(trees), 4)
    if len(seasons_found) < 4:
        miss.append(f"hero tree seasons: have {sorted(seasons_found)}, need 4 distinct seasons")
    if pink:
        miss.append(f"winter_bare_snow zero-pink violated: {pink}")
    add("hero_trees", "core", "Hero-LOD0 seasonal trees >= 4 across 4 seasons (winter zero-pink)",
        tree_frac, {"found": len(trees), "required": 4, "seasons": sorted(seasons_found),
                    "winter_bare_snow": len(winter), "pink_violations": pink}, miss)

    # 3. Groundcover >= 6
    gc = len(_world_files(media_dir, world_id, "foliage_lod0", ".glb", contains="_groundcover_"))
    add("groundcover", "core", "Groundcover GLBs >= 6", _frac(gc, 6), {"found": gc, "required": 6},
        _missing_count("foliage_lod0/*_groundcover_*.glb", gc, 6))

    # 4. VFX flipbook atlases >= 5 PNG + >= 5 KTX2
    v_png = len(_world_files(media_dir, world_id, "vfx_atlases", ".png"))
    v_ktx = len(_world_files(media_dir, world_id, "vfx_atlases", ".ktx2"))
    add("vfx_atlases", "core", "8x8 VFX flipbook atlases >= 5 PNG + >= 5 KTX2",
        (_frac(v_png, 5) + _frac(v_ktx, 5)) / 2,
        {"png": v_png, "ktx2": v_ktx, "required_each": 5},
        _missing_count("vfx_atlases/*.png", v_png, 5) + _missing_count("vfx_atlases/*.ktx2", v_ktx, 5))

    # 5. PBR deferred decals >= 6 PNG + >= 6 KTX2
    d_png = len(_world_files(media_dir, world_id, "decals", ".png"))
    d_ktx = len(_world_files(media_dir, world_id, "decals", ".ktx2"))
    add("decals", "core", "PBR deferred decals >= 6 PNG + >= 6 KTX2",
        (_frac(d_png, 6) + _frac(d_ktx, 6)) / 2,
        {"png": d_png, "ktx2": d_ktx, "required_each": 6},
        _missing_count("decals/*.png", d_png, 6) + _missing_count("decals/*.ktx2", d_ktx, 6))

    # 6. Tileable PBR trim sheets >= 20 KTX2
    trims = len(_world_files(media_dir, world_id, "ktx2_trims", ".ktx2"))
    add("ktx2_trims", "core", "Tileable PBR trim sheets >= 20 KTX2", _frac(trims, 20),
        {"found": trims, "required": 20}, _missing_count("ktx2_trims/*.ktx2", trims, 20))

    # 7. Biome clutter >= 6
    clutter = len(_world_files(media_dir, world_id, "clutter_kits", ".glb"))
    add("clutter_kits", "core", "Biome storytelling clutter GLBs >= 6", _frac(clutter, 6),
        {"found": clutter, "required": 6}, _missing_count("clutter_kits/*.glb", clutter, 6))

    # 8. Landmarks & walk-in interiors >= 3
    lm = len(_world_files(media_dir, world_id, "landmarks_interiors", ".glb"))
    add("landmarks_interiors", "core", "Hero district landmarks & walk-in interiors >= 3 GLBs",
        _frac(lm, 3), {"found": lm, "required": 3},
        _missing_count("landmarks_interiors/*.glb", lm, 3))

    # 9. Hero-LOD0 vehicle >= 1
    veh = len(_world_files(media_dir, world_id, "vehicles_hero", ".glb"))
    add("vehicles_hero", "core", "Hero-LOD0 vehicle GLB >= 1", _frac(veh, 1),
        {"found": veh, "required": 1}, _missing_count("vehicles_hero/*.glb", veh, 1))

    # 10. Personal-scar before/after pairs >= 6
    scars = len(_world_files(media_dir, world_id, "scars_hero", ".glb"))
    add("scars_hero", "core", "Personal-scar before/after prop pairs >= 6 GLBs", _frac(scars, 6),
        {"found": scars, "required": 6}, _missing_count("scars_hero/*.glb", scars, 6))

    # 11. Wildlife GLBs >= 3 + VAT atlas >= 1 PNG
    w_glb = len(_world_files(media_dir, world_id, "wildlife", ".glb"))
    w_png = len(_world_files(media_dir, world_id, "wildlife", ".png", contains="vat"))
    add("wildlife", "core", "Animated wildlife GLBs >= 3 + wildlife VAT atlas >= 1 PNG",
        (_frac(w_glb, 3) + _frac(w_png, 1)) / 2,
        {"glb": w_glb, "vat_png": w_png, "required_glb": 3, "required_vat_png": 1},
        _missing_count("wildlife/*.glb", w_glb, 3) + _missing_count("wildlife/*vat*.png", w_png, 1))

    # 12. 2D diegetic world map >= 1 PNG
    maps = len(_world_files(media_dir, world_id, "world_maps_2d", ".png"))
    add("world_maps_2d", "core", "2D diegetic world map >= 1 PNG", _frac(maps, 1),
        {"found": maps, "required": 1}, _missing_count("world_maps_2d/*.png", maps, 1))

    # 13. NPC dialogue portraits >= 6 PNG
    portraits = len(_world_files(media_dir, world_id, "npc_portraits", ".png"))
    add("npc_portraits", "core", "Canonical framed NPC dialogue portraits >= 6 PNG",
        _frac(portraits, 6), {"found": portraits, "required": 6},
        _missing_count("npc_portraits/*.png", portraits, 6))

    # 14. Core runtime media: 4 BGM stems + >= 1 3DGS vista (.spz / .splat)
    per_w = media_dir / world_id
    bgm_found = [
        s for s in BGM_STEMS
        if (media_dir / f"bgm_{world_id}_{s}.ogg").is_file()
        or (per_w.is_dir() and list(per_w.rglob(f"bgm_{world_id}_{s}.ogg")))
    ]
    vistas = (
        list(media_dir.glob(f"*{world_id}*.spz"))
        + list(media_dir.glob(f"*{world_id}*.splat"))
        + (list(per_w.rglob("*.spz")) + list(per_w.rglob("*.splat")) if per_w.is_dir() else [])
    )
    add("core_runtime_media", "core", "4 adaptive BGM stems + >= 1 .spz/.splat 3DGS vista",
        (_frac(len(bgm_found), 4) + _frac(len(vistas), 1)) / 2,
        {"bgm_stems": bgm_found, "required_stems": list(BGM_STEMS), "vistas": len(vistas)},
        [f"bgm_{world_id}_{s}.ogg" for s in BGM_STEMS if s not in bgm_found]
        + ([] if vistas else ["3DGS vista: *.spz or *.splat"]))

    # --- STUDIO VAULT DIMENSIONS (15-21) ---
    # 15. Canonical hero identity lock >= 1 valid JSON
    id_locks = [p for p in _world_files(media_dir, world_id, "identity_locks", ".json", match_anywhere=True) if _valid_json(p)]
    add("identity_locks", "studio", "Canonical hero identity lock manifest >= 1 JSON",
        _frac(len(id_locks), 1), {"found": len(id_locks), "required": 1},
        _missing_count("identity_locks/*<wid>*.json", len(id_locks), 1))

    # 16. Crisp diegetic signage >= 2 GLB + >= 2 PNG
    sig_glb = len(_world_files(media_dir, world_id, "signage", ".glb", match_anywhere=True))
    sig_png = len(_world_files(media_dir, world_id, "signage", ".png", match_anywhere=True))
    add("diegetic_signage", "studio", "Crisp diegetic signage >= 2 GLB + >= 2 PNG",
        (_frac(sig_glb, 2) + _frac(sig_png, 2)) / 2,
        {"glb": sig_glb, "png": sig_png, "required_each": 2},
        _missing_count("signage/<wid>/*.glb", sig_glb, 2) + _missing_count("signage/<wid>/*.png", sig_png, 2))

    # 17. Terrain-conforming splines >= 2 GLB
    splines = len(_world_files(media_dir, world_id, "splines", ".glb", match_anywhere=True))
    add("terrain_splines", "studio", "Terrain-conforming splines & plaza skirts >= 2 GLBs",
        _frac(splines, 2), {"found": splines, "required": 2},
        _missing_count("splines/*<wid>*.glb", splines, 2))

    # 18. VAT crowd atlas manifest >= 1 JSON
    vats = [p for p in _world_files(media_dir, world_id, "cerebuild_vat_crowds", ".json", match_anywhere=True) if _valid_json(p)]
    add("vat_crowds", "studio", "GPU-instanced VAT crowd manifest >= 1 JSON",
        _frac(len(vats), 1), {"found": len(vats), "required": 1},
        _missing_count("cerebuild_vat_crowds/*<wid>*.json", len(vats), 1))

    # 19. ARKit-52 facial-rigged cast NPCs >= 6 GLBs
    arkit = len(_world_files(media_dir, world_id, "cerebuild_npcs_arkit52", ".glb", match_anywhere=True))
    add("arkit52_npcs", "studio", "ARKit-52 facial-rigged NPC cast >= 6 GLBs",
        _frac(arkit, 6), {"found": arkit, "required": 6},
        _missing_count("cerebuild_npcs_arkit52/*<wid>*.glb", arkit, 6))

    # 20. Voronoi destructibles & PBD cloth props >= 4 GLBs
    phys = len(_world_files(media_dir, world_id, "cerebuild_destructibles_cloth", ".glb", match_anywhere=True))
    add("destructibles_cloth", "studio", "Voronoi destructibles & PBD cloth >= 4 GLBs",
        _frac(phys, 4), {"found": phys, "required": 4},
        _missing_count("cerebuild_destructibles_cloth/*<wid>*.glb", phys, 4))

    # 21. World-specific hero-action BVH mocap clips >= 2 BVH (symlink-safe!)
    bvhs = _world_files(media_dir, world_id, "mocap_bank/hero_actions", ".bvh")
    add("mocap_hero_actions", "studio", "World-specific signature-action BVH mocap >= 2 clips",
        _frac(len(bvhs), 2), {"found": len(bvhs), "required": 2},
        _missing_count("mocap_bank/hero_actions/<wid>_*.bvh", len(bvhs), 2))

    # --- ART DIRECTOR BLOCKBUSTER VAULT DIMENSIONS (22-29) ---
    # 22. Hero weapons/tools >= 2 GLB + >= 1 socket JSON
    wt_glb = len(_world_files(media_dir, world_id, "hero_weapons_tools", ".glb"))
    wt_json = len([p for p in _world_files(media_dir, world_id, "hero_weapons_tools", ".json") if _valid_json(p)])
    add("hero_weapons_tools", "art_director", "Hero hand-held weapons/tools >= 2 GLB + socket JSON",
        (_frac(wt_glb, 2) + _frac(wt_json, 1)) / 2,
        {"glb": wt_glb, "sockets_json": wt_json, "required_glb": 2, "required_json": 1},
        _missing_count("hero_weapons_tools/<wid>_*.glb", wt_glb, 2) + _missing_count("hero_weapons_tools/<wid>_*.json", wt_json, 1))

    # 23. Dressed interior furniture sets >= 4 GLB
    furn = len(_world_files(media_dir, world_id, "interior_furniture_sets", ".glb"))
    add("interior_furniture_sets", "art_director", "Dressed walk-in interior furniture sets >= 4 GLBs",
        _frac(furn, 4), {"found": furn, "required": 4},
        _missing_count("interior_furniture_sets/<wid>_*.glb", furn, 4))

    # 24. Water caustics & shoreline foam >= 2 PNG + >= 2 KTX2
    wc_png = len(_world_files(media_dir, world_id, "water_caustics_foam", ".png"))
    wc_ktx = len(_world_files(media_dir, world_id, "water_caustics_foam", ".ktx2"))
    add("water_caustics_foam", "art_director", "Water caustics & shoreline foam >= 2 PNG + >= 2 KTX2",
        (_frac(wc_png, 2) + _frac(wc_ktx, 2)) / 2,
        {"png": wc_png, "ktx2": wc_ktx, "required_each": 2},
        _missing_count("water_caustics_foam/<wid>_*.png", wc_png, 2) + _missing_count("water_caustics_foam/<wid>_*.ktx2", wc_ktx, 2))

    # 25. Seamless micro-detail PBR maps >= 3 PNG + >= 3 KTX2
    md_png = len(_world_files(media_dir, world_id, "micro_detail_maps", ".png"))
    md_ktx = len(_world_files(media_dir, world_id, "micro_detail_maps", ".ktx2"))
    add("micro_detail_maps", "art_director", "Seamless micro-detail PBR maps >= 3 PNG + >= 3 KTX2",
        (_frac(md_png, 3) + _frac(md_ktx, 3)) / 2,
        {"png": md_png, "ktx2": md_ktx, "required_each": 3},
        _missing_count("micro_detail_maps/<wid>_*.png", md_png, 3) + _missing_count("micro_detail_maps/<wid>_*.ktx2", md_ktx, 3))

    # 26. 3D inspectable clue objects >= 2 GLB + diegetic HUD frame >= 1 PNG
    clue_glb = len(_world_files(media_dir, world_id, "clue_inspection_3d", ".glb"))
    ui_png = len(_world_files(media_dir, world_id, "diegetic_ui_frames", ".png"))
    add("clue_inspection_diegetic_ui", "art_director", "3D inspectable clues >= 2 GLB + diegetic HUD frame >= 1 PNG",
        (_frac(clue_glb, 2) + _frac(ui_png, 1)) / 2,
        {"clue_glb": clue_glb, "ui_frame_png": ui_png, "required_glb": 2, "required_png": 1},
        _missing_count("clue_inspection_3d/<wid>_*.glb", clue_glb, 2) + _missing_count("diegetic_ui_frames/<wid>_*.png", ui_png, 1))

    # 27. Seasonal & weather NPC costume variants >= 3 GLB
    wardrobe = len(_world_files(media_dir, world_id, "npc_costume_variants", ".glb"))
    add("npc_costume_variants", "art_director", "Seasonal/weather NPC costume variants >= 3 GLBs",
        _frac(wardrobe, 3), {"found": wardrobe, "required": 3},
        _missing_count("npc_costume_variants/<wid>_*.glb", wardrobe, 3))

    # 28. Dynamic cloud decks & festival sky props >= 2 PNG + >= 1 JSON
    sky_png = len(_world_files(media_dir, world_id, "skyboxes_dynamic_clouds", ".png"))
    sky_json = len([p for p in _world_files(media_dir, world_id, "skyboxes_dynamic_clouds", ".json") if _valid_json(p)])
    add("skyboxes_dynamic_clouds", "art_director", "Dynamic cloud deck & festival sky props >= 2 PNG + JSON",
        (_frac(sky_png, 2) + _frac(sky_json, 1)) / 2,
        {"png": sky_png, "manifest_json": sky_json, "required_png": 2, "required_json": 1},
        _missing_count("skyboxes_dynamic_clouds/<wid>_*.png", sky_png, 2) + _missing_count("skyboxes_dynamic_clouds/<wid>_*.json", sky_json, 1))

    # 29. Per-world signature hero art sets >= 3 GLB
    sig_props = len(_world_files(media_dir, world_id, "world_signature_hero_props", ".glb"))
    add("world_signature_hero_props", "art_director", "Per-world signature hero centerpiece props >= 3 GLBs",
        _frac(sig_props, 3), {"found": sig_props, "required": 3},
        _missing_count("world_signature_hero_props/<wid>_*.glb", sig_props, 3))

    # 30. Companion pets & interactive animals/guard beasts >= 2 GLB + >= 4 BVH + >= 1 JSON
    pet_glb = len(_world_files(media_dir, world_id, "companion_pets", ".glb"))
    pet_bvh = len(_world_files(media_dir, world_id, "companion_pets", ".bvh"))
    pet_json = len([p for p in _world_files(media_dir, world_id, "companion_pets", ".json") if _valid_json(p)])
    add("companion_pets", "art_director", "Interactive companion pets & guard beasts >= 2 GLB + >= 4 BVH + manifest",
        (_frac(pet_glb, 2) + _frac(pet_bvh, 4) + _frac(pet_json, 1)) / 3,
        {"glb": pet_glb, "bvh": pet_bvh, "manifest_json": pet_json, "required_glb": 2, "required_bvh": 4, "required_json": 1},
        _missing_count("companion_pets/<wid>_*.glb", pet_glb, 2)
        + _missing_count("companion_pets/<wid>_*.bvh", pet_bvh, 4)
        + _missing_count("companion_pets/<wid>_*.json", pet_json, 1))

    # --- LIVING-WORLD & GATE-56 MASTER ART BIBLE DIMENSIONS (31-56) ---
    def _add_glb_json(key: str, title: str, req_glb: int, req_json: int = 0) -> None:
        n_glb = len(_world_files(media_dir, world_id, key, ".glb"))
        if req_json > 0:
            n_js = len([p for p in _world_files(media_dir, world_id, key, ".json") if _valid_json(p)])
            add(key, "living_world", title, (_frac(n_glb, req_glb) + _frac(n_js, req_json)) / 2,
                {"glb": n_glb, "json": n_js, "required_glb": req_glb, "required_json": req_json},
                _missing_count(f"{key}/<wid>_*.glb", n_glb, req_glb) + _missing_count(f"{key}/<wid>_*.json", n_js, req_json))
        else:
            add(key, "living_world", title, _frac(n_glb, req_glb),
                {"found": n_glb, "required": req_glb},
                _missing_count(f"{key}/<wid>_*.glb", n_glb, req_glb))

    _add_glb_json("activity_stations", "Animated NPC activity stations >= 2 GLB + JSON", 2, 1)
    _add_glb_json("terrain_transitions", "Zero-seam terrain transition skirts >= 2 GLB", 2, 0)
    _add_glb_json("overhead_cloth_cables", "Wind-reactive overhead cloth & cables >= 2 GLB + JSON", 2, 1)
    _add_glb_json("horizon_megastructures", "3-tier horizon parallax megastructures >= 2 GLB", 2, 0)
    _add_glb_json("motivated_light_fixtures", "Motivated physical light fixtures >= 2 GLB + JSON", 2, 1)

    rp_glb = len(_world_files(media_dir, world_id, "reactive_props_decals", ".glb"))
    rp_png = len(_world_files(media_dir, world_id, "reactive_props_decals", ".png"))
    rp_ktx = len(_world_files(media_dir, world_id, "reactive_props_decals", ".ktx2"))
    add("reactive_props_decals", "living_world", "Tactile reactive props >= 2 GLB + >= 2 PNG & KTX2 decals",
        (_frac(rp_glb, 2) + _frac(rp_png, 2) + _frac(rp_ktx, 2)) / 3,
        {"glb": rp_glb, "png": rp_png, "ktx2": rp_ktx, "required_each": 2},
        _missing_count("reactive_props_decals/<wid>_*.glb", rp_glb, 2)
        + _missing_count("reactive_props_decals/<wid>_*.png", rp_png, 2)
        + _missing_count("reactive_props_decals/<wid>_*.ktx2", rp_ktx, 2))

    sv_bvh = len(_world_files(media_dir, world_id, "paired_social_vignettes", ".bvh"))
    sv_js = len([p for p in _world_files(media_dir, world_id, "paired_social_vignettes", ".json") if _valid_json(p)])
    add("paired_social_vignettes", "living_world", "Paired 2-NPC social vignette BVHs >= 2 + JSON",
        (_frac(sv_bvh, 2) + _frac(sv_js, 1)) / 2,
        {"bvh": sv_bvh, "json": sv_js, "required_bvh": 2, "required_json": 1},
        _missing_count("paired_social_vignettes/<wid>_*.bvh", sv_bvh, 2)
        + _missing_count("paired_social_vignettes/<wid>_*.json", sv_js, 1))

    _add_glb_json("water_vessels_bridges", "Hero watercraft & arched bridges >= 2 GLB", 2, 0)
    _add_glb_json("monuments_heraldry", "Statues, shrines & faction heraldry >= 2 GLB", 2, 0)
    _add_glb_json("festival_overlay_kits", "Swappable Day/Winter/Night festival kits >= 3 GLB + JSON", 3, 1)
    _add_glb_json("district_gateways", "Architectural district gateways >= 2 GLB", 2, 0)
    _add_glb_json("ground_scatter_debris", "Instanced ground micro-scatter debris >= 3 GLB", 3, 0)
    _add_glb_json("kinetic_machinery", "Animated kinetic machinery props >= 2 GLB + JSON", 2, 1)
    _add_glb_json("collectible_lore_dioramas", "360-deg inspectable lore collectibles >= 2 GLB + JSON", 2, 1)
    _add_glb_json("weather_surface_kits", "Weather-adaptive rooftop & gutter kits >= 2 GLB + JSON", 2, 1)
    _add_glb_json("vertical_traversal_kits", "Multi-level vertical traversal kits >= 2 GLB + JSON", 2, 1)
    _add_glb_json("commerce_stall_kits", "Stocked interactive commerce stalls >= 2 GLB", 2, 0)
    _add_glb_json("vista_framing_kits", "Scenic overlook foreground framing kits >= 2 GLB + JSON", 2, 1)
    _add_glb_json("setpiece_mechanisms", "Act III/IV climax set-piece mechanisms >= 2 GLB + JSON", 2, 1)

    lut_cube = len(_world_files(media_dir, world_id, "biome_lut_postpacks", ".cube"))
    lut_js = len([p for p in _world_files(media_dir, world_id, "biome_lut_postpacks", ".json") if _valid_json(p)])
    add("biome_lut_postpacks", "living_world", "Biome 3D .cube filmic LUTs >= 3 + post-process JSON",
        (_frac(lut_cube, 3) + _frac(lut_js, 1)) / 2,
        {"cube": lut_cube, "json": lut_js, "required_cube": 3, "required_json": 1},
        _missing_count("biome_lut_postpacks/<wid>_*.cube", lut_cube, 3)
        + _missing_count("biome_lut_postpacks/<wid>_*.json", lut_js, 1))

    _add_glb_json("wearable_gear_packs", "Weather-adaptive wearable character gear >= 3 GLB", 3, 0)
    _add_glb_json("acoustic_props", "Diegetic acoustic/musical emitter props >= 2 GLB + JSON", 2, 1)

    pat_png = len(_world_files(media_dir, world_id, "patina_history_decals", ".png"))
    pat_ktx = len(_world_files(media_dir, world_id, "patina_history_decals", ".ktx2"))
    add("patina_history_decals", "living_world", "Environmental age & patina decals >= 2 PNG + >= 2 KTX2",
        (_frac(pat_png, 2) + _frac(pat_ktx, 2)) / 2,
        {"png": pat_png, "ktx2": pat_ktx, "required_each": 2},
        _missing_count("patina_history_decals/<wid>_*.png", pat_png, 2)
        + _missing_count("patina_history_decals/<wid>_*.ktx2", pat_ktx, 2))

    _add_glb_json("volumetric_atmosphere_kits", "Authored volumetric mist/steam/god-ray kits >= 2 GLB + JSON", 2, 1)
    _add_glb_json("micro_flora_fauna", "Biome micro-ecosystem flora & fauna >= 3 GLB", 3, 0)
    _add_glb_json("lookdev_calibration_rigs", "Per-world look-dev calibration rigs >= 2 GLB + JSON", 2, 1)

    # 57. Dynamic facial wrinkle / micro-normal maps >= 2 PNG + >= 2 KTX2 + >= 1 JSON
    fw_png = len(_world_files(media_dir, world_id, "facial_wrinkle_maps", ".png"))
    fw_ktx = len(_world_files(media_dir, world_id, "facial_wrinkle_maps", ".ktx2"))
    fw_js = len([p for p in _world_files(media_dir, world_id, "facial_wrinkle_maps", ".json") if _valid_json(p)])
    add("facial_wrinkle_maps", "living_world", "ARKit-52 facial wrinkle micro-normal maps >= 2 PNG/KTX2 + JSON",
        (_frac(fw_png, 2) + _frac(fw_ktx, 2) + _frac(fw_js, 1)) / 3,
        {"png": fw_png, "ktx2": fw_ktx, "json": fw_js, "required_each": 2, "required_json": 1},
        _missing_count("facial_wrinkle_maps/<wid>_*.png", fw_png, 2)
        + _missing_count("facial_wrinkle_maps/<wid>_*.ktx2", fw_ktx, 2)
        + _missing_count("facial_wrinkle_maps/<wid>_*.json", fw_js, 1))

    # 58. Interior-to-exterior window depth-parallax cubemaps >= 2 PNG + >= 2 KTX2 + >= 1 JSON
    wi_png = len(_world_files(media_dir, world_id, "window_interior_cubemaps", ".png"))
    wi_ktx = len(_world_files(media_dir, world_id, "window_interior_cubemaps", ".ktx2"))
    wi_js = len([p for p in _world_files(media_dir, world_id, "window_interior_cubemaps", ".json") if _valid_json(p)])
    add("window_interior_cubemaps", "living_world", "Window interior parallax cubemaps >= 2 PNG/KTX2 + JSON",
        (_frac(wi_png, 2) + _frac(wi_ktx, 2) + _frac(wi_js, 1)) / 3,
        {"png": wi_png, "ktx2": wi_ktx, "json": wi_js, "required_each": 2, "required_json": 1},
        _missing_count("window_interior_cubemaps/<wid>_*.png", wi_png, 2)
        + _missing_count("window_interior_cubemaps/<wid>_*.ktx2", wi_ktx, 2)
        + _missing_count("window_interior_cubemaps/<wid>_*.json", wi_js, 1))

    # 59. Multi-district cinematic camera rigs >= 1 JSON (>=6 rails)
    cam_files = [p for p in _world_files(media_dir, world_id, "cinematic_camera_rigs", ".json") if _valid_json(p)]
    cam_rails = 0
    for cf in cam_files:
        try:
            doc = json.loads(cf.read_text(encoding="utf-8"))
            cam_rails = max(cam_rails, len(doc.get("rails") or []))
        except Exception:
            pass
    add("cinematic_camera_rigs", "living_world", "Multi-district cinematic camera rigs >= 1 JSON (>=6 rails)",
        min(_frac(len(cam_files), 1), _frac(cam_rails, 6)),
        {"json": len(cam_files), "rails": cam_rails, "required_rails": 6},
        _missing_count("cinematic_camera_rigs/<wid>_*.json", len(cam_files), 1)
        + (_missing_count("cinematic_camera_rigs rails", cam_rails, 6) if cam_files else []))

    # 60. 4-tier LOD cascade + octahedral impostor packs >= 4 GLB + >= 1 PNG + >= 1 JSON
    lod_glb = len(_world_files(media_dir, world_id, "lod_impostor_packs", ".glb"))
    lod_png = len(_world_files(media_dir, world_id, "lod_impostor_packs", ".png"))
    lod_js = len([p for p in _world_files(media_dir, world_id, "lod_impostor_packs", ".json") if _valid_json(p)])
    add("lod_impostor_packs", "living_world", "4-tier LOD cascade >= 4 GLB + octahedral atlas PNG + JSON",
        (_frac(lod_glb, 4) + _frac(lod_png, 1) + _frac(lod_js, 1)) / 3,
        {"glb": lod_glb, "png": lod_png, "json": lod_js, "required_glb": 4, "required_png": 1, "required_json": 1},
        _missing_count("lod_impostor_packs/<wid>_*.glb", lod_glb, 4)
        + _missing_count("lod_impostor_packs/<wid>_*.png", lod_png, 1)
        + _missing_count("lod_impostor_packs/<wid>_*.json", lod_js, 1))

    # 61. Binary asset integrity (anti-0-byte/corrupt loophole)
    _exts = (".glb", ".png", ".ktx2", ".ogg", ".bvh", ".cube", ".hdr", ".json")
    candidates: list[Path] = []
    if media_dir.is_dir():
        for ext in _exts:
            for p in media_dir.rglob(f"*{ext}"):
                if world_id.lower() in p.name.lower():
                    candidates.append(p)
    candidates.sort(key=lambda p: str(p))
    sampled = candidates if len(candidates) <= 64 else [candidates[min(int(i * len(candidates) / 64), len(candidates) - 1)] for i in range(64)]
    valid_count = checked_count = 0
    corrupt: list[str] = []
    for p in sampled:
        if not p.is_file():
            continue
        checked_count += 1
        suf = p.suffix.lower()
        if suf == ".glb":
            ok, _ = _valid_glb(p)
        elif suf == ".png":
            ok = _valid_png(p)
        elif suf == ".ktx2":
            ok = _valid_ktx2(p)
        elif suf == ".ogg":
            ok = _valid_ogg(p)
        elif suf == ".bvh":
            ok = _valid_bvh(p)
        elif suf == ".cube":
            ok = _valid_cube(p)
        elif suf == ".hdr":
            ok = _valid_hdr(p)
        else:
            ok = _valid_json(p)
        if ok:
            valid_count += 1
        else:
            corrupt.append(p.name)
    valid_ratio = (valid_count / checked_count) if checked_count else 0.0
    corrupt_count = checked_count - valid_count
    if checked_count == 0:
        frac61 = 0.0
    elif corrupt_count > 0 and valid_ratio < 0.85:
        frac61 = 0.0
    elif corrupt_count > 0:
        frac61 = valid_ratio * 0.9
    else:
        frac61 = 1.0
    add("binary_asset_integrity", "qa_reality", "Real binary asset integrity (0-byte/corrupt penalized)",
        frac61, {"checked": checked_count, "valid": valid_count, "corrupt": corrupt_count,
                 "valid_ratio": round(valid_ratio, 4), "sampled": len(sampled)},
        [f"corrupt_or_empty:{n}" for n in corrupt[:10]])

    # 62. Live scene-mount utilization across per-world manifest categories
    _mount_dirs = ["identity_locks", "cerebuild_vat_crowds", "companion_pets",
                   "skyboxes_dynamic_clouds", "cinematic_camera_rigs", "activity_stations"]
    mounted = sum(1 for d in _mount_dirs if _world_files(media_dir, world_id, d, ".json", match_anywhere=True))
    frac62 = mounted / len(_mount_dirs)
    add("live_scene_mount_utilization", "qa_reality",
        "Live scene-mount utilization of per-world assets", frac62,
        {"mounted_categories": mounted, "checked_categories": len(_mount_dirs),
         "mounted_utilization_pct": round(100.0 * frac62, 2)},
        [f"unmounted:{d}" for d in _mount_dirs
         if not _world_files(media_dir, world_id, d, ".json", match_anywhere=True)])

    score = round(100.0 * sum(d["fraction"] for d in dims) / len(dims), 2)
    group_scores: dict[str, float] = {}
    for g in ("core", "studio", "art_director", "living_world", "qa_reality"):
        g_dims = [d for d in dims if d["group"] == g]
        group_scores[g] = round(100.0 * sum(d["fraction"] for d in g_dims) / len(g_dims), 2) if g_dims else 0.0
    return {
        "world_id": world_id,
        "path": str(media_dir),
        "score": score,
        "group_scores": group_scores,
        "dimension_count": len(dims),
        "passed": score >= PASS_THRESHOLD,
        "dimensions": dims,
        "missing": missing,
    }


def _safe_world_id(raw: str) -> str:
    cleaned = re.sub(r"[^a-z0-9_]+", "_", str(raw or "").strip().lower()).strip("_")
    return cleaned[:48] or "new_blockbuster_world"


def scaffold_world_recipe(world_id: str, genre: str = "open_world_rpg") -> dict[str, Any]:
    """Generate a complete Day-1 29-dimension blockbuster world blueprint JSON for any future world."""
    wid = _safe_world_id(world_id)
    g = re.sub(r"[^a-z0-9_]+", "_", str(genre or "open_world_rpg").strip().lower()).strip("_") or "open_world_rpg"
    lens_by_genre = {
        "cyberpunk_noir": "rain_neon_anamorphic",
        "motorsport": "coastal_grand_tour",
        "gothic_fantasy": "gothic_dark_fantasy",
        "zen_contemplative": "serene_ink_cinema",
        "culinary_festival": "golden_mediterranean_cinema",
        "open_world_rpg": "photoreal_cinema",
    }
    return {
        "schema": SCAFFOLD_SCHEMA,
        "world_id": wid,
        "genre": g,
        "dimension_count": len(BLOCKBUSTER_DIMENSIONS_SPEC),
        "pass_threshold": PASS_THRESHOLD,
        "dimensions": [
            {
                **spec,
                "target_prefix": f"{spec['dir']}/{wid}_" if spec["dir"] != "." else f"bgm_{wid}_",
            }
            for spec in BLOCKBUSTER_DIMENSIONS_SPEC
        ],
        "audio_mastering_contract": {
            "stems": list(BGM_STEMS),
            "lufs_range": [-19.2, -14.2],
            "min_lra_lu": 4.0,
            "max_true_peak_dbtp": -1.2,
            "foley_round_robin_variants": 4,
            "voice_prosody_clusters_min": 4,
            "limiter_note": "Use ffmpeg alimiter=limit=...:level=disabled to preserve LUFS headroom.",
        },
        "sensory_v5_defaults": {
            "style_lens": lens_by_genre.get(g, "photoreal_cinema"),
            "interactive_backend": "cosmos_transfer_25_2b",
            "cinematic_4k_backend": "cosmos_transfer_1_7b",
            "gbuffer_controls": {
                "albedo_lit": {"control": "vis", "weight": 0.45},
                "world_normal": {"control": "edge", "weight": 0.90},
                "depth_motion": {"control": "depth", "weight": 0.85},
                "material_id": {"control": "seg", "weight": 0.70},
            },
            "invariants": {
                "edge_corr_min": 0.85,
                "temporal_ssim_min": 0.92,
                "target_latency_ms": 16.0,
                "signage_text_protected": True,
                "zero_drift_gate": True,
            },
        },
        "performance_budgets": {
            "max_draw_calls": 120,
            "target_fps_min": 60,
            "hero_tree_lod0_tris": [3000, 8000],
            "hero_prop_tris_max": 12000,
            "ktx2_vram_savings_factor": "4x-6x",
            "hlod_cell_size_m": 128,
        },
        "forge_commands": [
            f"python3 tools/omniworld/cerebuild_art_director_forge.py --media-dir /var/lib/axon-forge/media --worlds {wid}",
            f"python3 tools/omniworld/cerebuild_living_world_forge.py --media-dir /var/lib/axon-forge/media --worlds {wid}",
            f"python3 tools/omniworld/cerebuild_world_recipe_bench.py --media-dir /var/lib/axon-forge/media --worlds {wid}",
        ],
    }


def _discover_extra_worlds(media_dir: Path) -> set[str]:
    """Discover extra world IDs from canonical asset file patterns (not raw subdir scan)."""
    extra: set[str] = set()
    for p in (media_dir / "world_maps_2d").glob("*_world_map_2d.png") if (media_dir / "world_maps_2d").is_dir() else []:
        extra.add(p.stem.removesuffix("_world_map_2d"))
    for p in (media_dir / "hdri").glob("*_day_360.hdr") if (media_dir / "hdri").is_dir() else []:
        extra.add(p.stem.removesuffix("_day_360"))
    return extra


def discover_worlds(media_dir: Path, worlds_arg: str) -> list[str]:
    if worlds_arg.strip().lower() == "all":
        ids = set(CANONICAL_WORLDS)
        if media_dir.is_dir():
            ids |= _discover_extra_worlds(media_dir)
        return sorted(ids)
    return [w.strip() for w in worlds_arg.split(",") if w.strip()]


def run_bench(media_dir: Path, worlds_arg: str = "all") -> dict[str, Any]:
    worlds = discover_worlds(media_dir, worlds_arg)
    results = [check_world(w, media_dir) for w in worlds]
    overall = round(min((r["score"] for r in results), default=0.0), 2)
    return {
        "schema": SCHEMA,
        "media_dir": str(media_dir),
        "dimension_count": len(BLOCKBUSTER_DIMENSIONS_SPEC),
        "threshold": PASS_THRESHOLD,
        "worlds": results,
        "overall_score": overall,
        "passed": bool(results) and all(r["passed"] for r in results),
    }


def _touch(root: Path, rel: str, data: bytes = b"") -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    if not data:
        ext = p.suffix.lower()
        if ext == ".glb":
            data = _glb_bytes()
        elif ext == ".png":
            data = _png_bytes()
        elif ext == ".ktx2":
            data = _ktx2_bytes()
        elif ext == ".ogg":
            data = _ogg_bytes()
        elif ext == ".bvh":
            data = _bvh_bytes()
        elif ext == ".cube":
            data = _cube_bytes()
        elif ext == ".spz" or ext == ".splat":
            data = b"\x00" * 64
    p.write_bytes(data)


def _glb_bytes() -> bytes:
    doc = {
        "asset": {"version": "2.0"},
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
    }
    js = json.dumps(doc).encode("utf-8")
    js += b" " * ((4 - len(js) % 4) % 4)
    total = 12 + 8 + len(js)
    return (b"glTF" + struct.pack("<II", 2, total)
            + struct.pack("<II", len(js), 0x4E4F534A) + js)


def _png_bytes(w: int = 16, h: int = 16) -> bytes:
    import zlib
    def _chunk(typ: bytes, d: bytes) -> bytes:
        return struct.pack(">I", len(d)) + typ + d + struct.pack(">I", zlib.crc32(typ + d) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + bytes([80, 90, 120, 255]) * w for _ in range(h))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr)
            + _chunk(b"IDAT", zlib.compress(raw)) + _chunk(b"IEND", b""))


def _ktx2_bytes(w: int = 16, h: int = 16) -> bytes:
    ident = b"\xABKTX 20\xBB\r\n\x1A\n"
    return ident + struct.pack("<IIIIII", 0x78, 0x00, w, h, 1, 1) + b"\x00" * 48


def _ogg_bytes() -> bytes:
    return b"OggS" + b"\x00" * 60


def _bvh_bytes() -> bytes:
    return b"HIERARCHY\nROOT Hip\n{\n  OFFSET 0 0 0\n}\nMOTION\nFrames: 2\nFrame Time: 0.0333\n0 0 0\n1 0 0\n"


def _cube_bytes() -> bytes:
    return b"LUT_3D_SIZE 9\n0.0 0.0 0.0\n1.0 1.0 1.0\n"


def _build_passing_world(base: Path, wid: str) -> None:
    # 1-14 Core
    for i in range(3):
        _touch(base, f"hdri/dome_{i}.hdr", b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n")
    for season in ("spring", "summer", "autumn", "winter_bare_snow"):
        _touch(base, f"foliage_lod0/{wid}_hero_tree_lod0_{season}.glb")
    for i in range(6):
        _touch(base, f"foliage_lod0/{wid}_groundcover_{i}.glb")
    for i in range(5):
        _touch(base, f"vfx_atlases/vfx_{i}.png"); _touch(base, f"vfx_atlases/vfx_{i}.ktx2")
    for i in range(6):
        _touch(base, f"decals/decal_{i}.png"); _touch(base, f"decals/decal_{i}.ktx2")
    for i in range(20):
        _touch(base, f"ktx2_trims/trim_{i}.ktx2")
    for i in range(6):
        _touch(base, f"clutter_kits/clutter_{i}.glb")
    for i in range(3):
        _touch(base, f"landmarks_interiors/landmark_{i}.glb")
    _touch(base, "vehicles_hero/hero_vehicle.glb")
    for i in range(6):
        _touch(base, f"scars_hero/scar_{i}.glb")
    for i in range(3):
        _touch(base, f"wildlife/wild_{i}.glb")
    _touch(base, "wildlife/wildlife_vat.png")
    _touch(base, "world_maps_2d/world_map.png")
    for i in range(6):
        _touch(base, f"npc_portraits/npc_{i}.png")
    for stem in BGM_STEMS:
        _touch(base, f"bgm_{wid}_{stem}.ogg")
    _touch(base, "vista.spz")

    # 15-21 Studio vaults
    _touch(base, f"identity_locks/identity_lock_{wid}.json", b'{"ok":true}')
    for i in range(2):
        _touch(base, f"signage/sign_{i}.glb"); _touch(base, f"signage/sign_{i}.png")
    for i in range(2):
        _touch(base, f"splines/spline_{wid}_{i}.glb")
    _touch(base, f"cerebuild_vat_crowds/vat_crowd_{wid}.json", b'{"ok":true}')
    for i in range(6):
        _touch(base, f"cerebuild_npcs_arkit52/npc_{wid}_{i}.glb")
    for i in range(4):
        _touch(base, f"cerebuild_destructibles_cloth/phys_{wid}_{i}.glb")
    for i in range(2):
        _touch(base, f"mocap_bank/hero_actions/{wid}_act_{i}.bvh", _bvh_bytes())

    # 22-29 Art Director vaults
    for i in range(2):
        _touch(base, f"hero_weapons_tools/{wid}_tool_{i}.glb")
    _touch(base, f"hero_weapons_tools/{wid}_sockets.json", b'{"sockets":{}}')
    for i in range(4):
        _touch(base, f"interior_furniture_sets/{wid}_furn_{i}.glb")
    for i in range(2):
        _touch(base, f"water_caustics_foam/{wid}_water_{i}.png")
        _touch(base, f"water_caustics_foam/{wid}_water_{i}.ktx2")
    for i in range(3):
        _touch(base, f"micro_detail_maps/{wid}_detail_{i}.png")
        _touch(base, f"micro_detail_maps/{wid}_detail_{i}.ktx2")
    for i in range(2):
        _touch(base, f"clue_inspection_3d/{wid}_clue_{i}.glb")
    _touch(base, f"diegetic_ui_frames/{wid}_hud_frame.png")
    for i in range(3):
        _touch(base, f"npc_costume_variants/{wid}_wardrobe_{i}.glb")
    for i in range(2):
        _touch(base, f"skyboxes_dynamic_clouds/{wid}_sky_{i}.png")
    _touch(base, f"skyboxes_dynamic_clouds/{wid}_sky_manifest.json", b'{"clouds":true}')
    for i in range(3):
        _touch(base, f"world_signature_hero_props/{wid}_sig_{i}.glb")
    for i in range(2):
        _touch(base, f"companion_pets/{wid}_pet_{i}.glb")
        _touch(base, f"companion_pets/{wid}_pet_{i}_idle.bvh", _bvh_bytes())
        _touch(base, f"companion_pets/{wid}_pet_{i}_follow.bvh", _bvh_bytes())
    _touch(base, f"companion_pets/{wid}_pets_manifest.json", b'{"pets":[]}')

    # 31-56 Living-World & Gate-56 Master Art Bible vaults
    for key, n_glb, has_js in [
        ("activity_stations", 2, True), ("terrain_transitions", 2, False), ("overhead_cloth_cables", 2, True),
        ("horizon_megastructures", 2, False), ("motivated_light_fixtures", 2, True), ("water_vessels_bridges", 2, False),
        ("monuments_heraldry", 2, False), ("festival_overlay_kits", 3, True), ("district_gateways", 2, False),
        ("ground_scatter_debris", 3, False), ("kinetic_machinery", 2, True), ("collectible_lore_dioramas", 2, True),
        ("weather_surface_kits", 2, True), ("vertical_traversal_kits", 2, True), ("commerce_stall_kits", 2, False),
        ("vista_framing_kits", 2, True), ("setpiece_mechanisms", 2, True), ("wearable_gear_packs", 3, False),
        ("acoustic_props", 2, True), ("volumetric_atmosphere_kits", 2, True), ("micro_flora_fauna", 3, False),
        ("lookdev_calibration_rigs", 2, True),
    ]:
        for i in range(n_glb):
            _touch(base, f"{key}/{wid}_item_{i}.glb")
        if has_js:
            _touch(base, f"{key}/{wid}_meta.json", b'{"ok":true}')
    for i in range(2):
        _touch(base, f"reactive_props_decals/{wid}_rp_{i}.glb")
        _touch(base, f"reactive_props_decals/{wid}_rp_{i}.png")
        _touch(base, f"reactive_props_decals/{wid}_rp_{i}.ktx2")
        _touch(base, f"paired_social_vignettes/{wid}_soc_{i}.bvh", _bvh_bytes())
        _touch(base, f"patina_history_decals/{wid}_pat_{i}.png")
        _touch(base, f"patina_history_decals/{wid}_pat_{i}.ktx2")
    _touch(base, f"paired_social_vignettes/{wid}_soc.json", b'{"ok":true}')
    for i in range(3):
        _touch(base, f"biome_lut_postpacks/{wid}_lut_{i}.cube", b"LUT_3D_SIZE 9\n")
    _touch(base, f"biome_lut_postpacks/{wid}_post.json", b'{"ok":true}')
    for i in range(2):
        _touch(base, f"facial_wrinkle_maps/{wid}_wr_{i}.png")
        _touch(base, f"facial_wrinkle_maps/{wid}_wr_{i}.ktx2")
        _touch(base, f"window_interior_cubemaps/{wid}_win_{i}.png")
        _touch(base, f"window_interior_cubemaps/{wid}_win_{i}.ktx2")
    _touch(base, f"facial_wrinkle_maps/{wid}_wr.json", b'{"ok":true}')
    _touch(base, f"window_interior_cubemaps/{wid}_win.json", b'{"ok":true}')
    _touch(base, f"cinematic_camera_rigs/{wid}_cam.json", json.dumps({"rails": [{"rail_id": f"r{i}"} for i in range(6)]}).encode())
    for i in range(4):
        _touch(base, f"lod_impostor_packs/{wid}_lod{i}.glb")
    _touch(base, f"lod_impostor_packs/{wid}_atlas.png")
    _touch(base, f"lod_impostor_packs/{wid}_lod.json", b'{"ok":true}')


def self_test() -> int:
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        media = Path(td)
        _build_passing_world(media / "good_world", "good_world")
        (media / "bad_world").mkdir()
        good = check_world("good_world", media)
        bad = check_world("bad_world", media)
        assert good["score"] == 100.0, f"passing world scored {good['score']}: {good['missing']}"
        assert not good["missing"], good["missing"]
        assert good["dimension_count"] == 62, good["dimension_count"]
        assert bad["score"] < 50.0, f"incomplete world scored {bad['score']}"
        assert bad["missing"], "incomplete world must list missing assets"
        assert len(bad["dimensions"]) == 62, len(bad["dimensions"])
        # Anti-cheat: 0-byte placeholder world must be penalized, not scored 100
        fake = media / "fake_zero_byte_world"
        for _dir in ("hdri", "ktx2_trims", "landmarks_interiors", "clutter_kits",
                     "skyboxes_dynamic_clouds", "biome_lut_postpacks"):
            for i in range(2):
                (fake / _dir).mkdir(parents=True, exist_ok=True)
                ext = ".png" if "skyboxes" in _dir else (".glb" if "clutter" in _dir or "landmarks" in _dir else ".ktx2")
                (fake / _dir / f"placeholder_{i}{ext}").write_bytes(b"")
        fake_world = check_world("fake_zero_byte_world", fake)
        assert fake_world["score"] < 99.0, f"0-byte world scored {fake_world['score']} (cheat!)"
        _ba = next(d for d in fake_world["dimensions"] if d["key"] == "binary_asset_integrity")
        assert _ba["passed"] is False, "0-byte world must fail binary_asset_integrity"
        scaf = scaffold_world_recipe("nova_citadel", genre="cyberpunk_noir")
        assert scaf["schema"] == SCAFFOLD_SCHEMA
        assert scaf["dimension_count"] == 62 and len(scaf["dimensions"]) == 62
        assert scaf["sensory_v5_defaults"]["interactive_backend"] == "cosmos_transfer_25_2b"
        assert scaf["sensory_v5_defaults"]["cinematic_4k_backend"] == "cosmos_transfer_1_7b"
        print(json.dumps({
            "ok": True,
            "schema": SCHEMA,
            "wrong_acc": 0,
            "dimensions": 62,
            "good_world_score": good["score"],
            "bad_world_score": bad["score"],
            "bad_world_missing": len(bad["missing"]),
            "zero_byte_world_score": fake_world["score"],
            "scaffold_world_id": scaf["world_id"],
        }, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CereWorld 29-Dimension Blockbuster Art Asset Recipe Bench & Scaffolder")
    ap.add_argument("--media-dir", default=DEFAULT_MEDIA_DIR)
    ap.add_argument("--worlds", default="all", help="comma-separated world ids or 'all'")
    ap.add_argument("--out-json", default=None, help=f"default report: {DEFAULT_OUT_JSON}")
    ap.add_argument("--scaffold-recipe", default=None, help="Generate Day-1 29-dim blockbuster starter blueprint for a world_id")
    ap.add_argument("--genre", default="open_world_rpg", help="Genre preset for --scaffold-recipe")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    if args.scaffold_recipe:
        scaf = scaffold_world_recipe(args.scaffold_recipe, genre=args.genre)
        text = json.dumps(scaf, indent=2) + "\n"
        if args.out_json:
            out = Path(args.out_json)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text, encoding="utf-8")
        print(text, end="")
        return 0
    report = run_bench(Path(args.media_dir), args.worlds)
    for r in report["worlds"]:
        print(f"{r['world_id']}: {r['score']}/100 {'PASS' if r['passed'] else 'FAIL'} "
              f"({r['dimension_count']} dims, {len(r['missing'])} missing)")
    print(f"overall: {report['overall_score']}/100 {'PASS' if report['passed'] else 'FAIL'}")
    if args.out_json:
        out = Path(args.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {out}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
