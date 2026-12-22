#!/usr/bin/env python3
"""WorldRecipeBench v2 — CereWorld 29-Dimension Blockbuster Art Asset Recipe Benchmark,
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
import sys
from pathlib import Path
from typing import Any

SCHEMA = "cereworld.world_recipe_bench/2"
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

    score = round(100.0 * sum(d["fraction"] for d in dims) / len(dims), 2)
    group_scores: dict[str, float] = {}
    for g in ("core", "studio", "art_director"):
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
    p.write_bytes(data)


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
        _touch(base, f"mocap_bank/hero_actions/{wid}_act_{i}.bvh", b"HIERARCHY\n")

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
        _touch(base, f"companion_pets/{wid}_pet_{i}_idle.bvh", b"HIERARCHY\n")
        _touch(base, f"companion_pets/{wid}_pet_{i}_follow.bvh", b"HIERARCHY\n")
    _touch(base, f"companion_pets/{wid}_pets_manifest.json", b'{"pets":[]}')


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
        assert good["dimension_count"] == 30, good["dimension_count"]
        assert bad["score"] < 50.0, f"incomplete world scored {bad['score']}"
        assert bad["missing"], "incomplete world must list missing assets"
        assert len(bad["dimensions"]) == 30, len(bad["dimensions"])
        scaf = scaffold_world_recipe("nova_citadel", genre="cyberpunk_noir")
        assert scaf["schema"] == SCAFFOLD_SCHEMA
        assert scaf["dimension_count"] == 30 and len(scaf["dimensions"]) == 30
        assert scaf["sensory_v5_defaults"]["interactive_backend"] == "cosmos_transfer_25_2b"
        assert scaf["sensory_v5_defaults"]["cinematic_4k_backend"] == "cosmos_transfer_1_7b"
        print(json.dumps({
            "ok": True,
            "schema": SCHEMA,
            "wrong_acc": 0,
            "dimensions": 30,
            "good_world_score": good["score"],
            "bad_world_score": bad["score"],
            "bad_world_missing": len(bad["missing"]),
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
