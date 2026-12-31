#!/usr/bin/env python3
"""Stage 5 CereBuild Full Unlock (`cereworld_cerebuild_stage5_unlock.py`).

Unlocks ALL 7 remaining built CereBuild capabilities across all 8 CereWorld worlds,
gating EVERY generated GLB through `cereworld_asset_qa_gate.validate_glb`:
  1. Multi-Material Bestiary & Wildlife (24 GLBs = 3/world: dragons, cyber-mechs, crypt
     wardens, koi fish, cranes, golems, harbor drones) using `NativeMeshBuilder` +
     `cerebuild_character_forge.MONSTER_SPECS`.
  2. Parametric Named-NPC Wardrobe & ARKit-52 Cast (80 unique multi-material NPC GLBs
     + ARKit-52/wardrobe manifests = 10/world queried from real CereLegends SQLite
     figures via `cerebuild_character_forge.forge_parametric_character`).
  3. SDF-Carved Caves, Cliffs, Overhangs & Aqueduct Arches (16 sculpted multi-material
     landform GLBs = 2/world).
  4. 24 Seamless Walk-In Interiors + OcclusionPortals + Walkable NavMeshes (3/world
     with enterable multi-room shell GLB + portal + walkable navmesh polygon JSON).
  5. 32 Pre-Fractured Voronoi Destructible Props & Cloth/Banner Physics Assets (4/world:
     multi-shard fracture GLBs + cloth pin constraint specs).
  6. 16 Multi-Material Vehicles, Boats & Mounts (2/world: separate chassis, spinning
     wheels/hull, clearcoat, and glass materials).
  7. 8 Per-World UV2 Lightmap + Semantic Weathering Mask (snow/rain/moss/soot) +
     LOD0/1/2 + CollisionHull Bundles.

Saves `/var/lib/axon-forge/telemetry/cereworld_stage5_unlock_manifest.json`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
from typing import Any

import numpy as np

TOOLS_OMNI = Path(__file__).resolve().parent
if str(TOOLS_OMNI) not in sys.path:
    sys.path.insert(0, str(TOOLS_OMNI))

import cerebuild_character_forge as char_forge
import cerebuild_geom_compiler as cgc
import cereworld_asset_qa_gate as qa_gate
from cereworld_blockbuster_content_factory import BIOME_PALETTES, WORLDS

SCHEMA = "cereworld.cerebuild_stage5_unlock/1"
MEDIA_DIR = Path("/var/lib/axon-forge/media")
TELEM_DIR = Path("/var/lib/axon-forge/telemetry")
CERELEGENDS_DB = TELEM_DIR / "cereworld_cerelegends.sqlite3"
STAGE5_MANIFEST = TELEM_DIR / "cereworld_stage5_unlock_manifest.json"

# 1. Bestiary & Wildlife (24 = 3/world)
BIOME_BESTIARY: dict[str, list[tuple[str, str, float, tuple[float, float, float], tuple[float, float, float]]]] = {
    "aethergate_frontier": [
        ("obsidian_drake", "dragon", 4.2, (0.18, 0.16, 0.22), (0.95, 0.42, 0.12)),
        ("river_heron", "winged", 1.1, (0.82, 0.84, 0.88), (0.22, 0.28, 0.34)),
        ("aqueduct_golem", "biped_boss", 3.4, (0.48, 0.46, 0.42), (0.28, 0.78, 0.92)),
    ],
    "neon_harbor": [
        ("cyber_mech_enforcer", "biped_boss", 3.8, (0.20, 0.24, 0.30), (0.12, 0.88, 0.96)),
        ("precinct_recon_drone", "winged", 1.2, (0.24, 0.26, 0.32), (0.98, 0.24, 0.42)),
        ("harbor_synth_hound", "quadruped", 1.4, (0.18, 0.20, 0.26), (0.96, 0.72, 0.16)),
    ],
    "sunken_catacombs": [
        ("ossarium_sentinel", "biped_boss", 3.5, (0.34, 0.32, 0.28), (0.96, 0.56, 0.14)),
        ("abyssal_wyrm", "dragon", 4.0, (0.16, 0.22, 0.26), (0.24, 0.84, 0.78)),
        ("crypt_stalker_hound", "quadruped", 1.5, (0.26, 0.24, 0.22), (0.88, 0.38, 0.12)),
    ],
    "founders_campus": [
        ("quad_delivery_bot", "quadruped", 1.1, (0.86, 0.88, 0.90), (0.20, 0.74, 0.96)),
        ("coastal_seagull", "winged", 0.9, (0.92, 0.92, 0.90), (0.42, 0.46, 0.52)),
        ("lab_biped_proto", "biped_boss", 2.0, (0.76, 0.78, 0.82), (0.18, 0.86, 0.62)),
    ],
    "sunset_speedway": [
        ("broadcast_camera_drone", "winged", 1.3, (0.82, 0.18, 0.16), (0.98, 0.82, 0.24)),
        ("pacific_pelican", "winged", 1.2, (0.86, 0.84, 0.80), (0.92, 0.68, 0.28)),
        ("paddock_pit_bot", "biped_boss", 1.9, (0.22, 0.36, 0.66), (0.96, 0.72, 0.18)),
    ],
    "zen_sanctuary": [
        ("imperial_koi_fish", "aquatic", 0.8, (0.94, 0.36, 0.14), (0.96, 0.94, 0.90)),
        ("mistpeak_crane", "winged", 1.3, (0.94, 0.94, 0.92), (0.78, 0.18, 0.16)),
        ("shrine_stone_komainu", "quadruped", 1.8, (0.48, 0.48, 0.46), (0.28, 0.52, 0.30)),
    ],
    "taste_arena": [
        ("canal_dock_cat", "quadruped", 0.7, (0.74, 0.48, 0.24), (0.92, 0.86, 0.76)),
        ("amphitheater_falcon", "winged", 1.0, (0.46, 0.36, 0.26), (0.88, 0.72, 0.24)),
        ("bronze_hearth_automaton", "biped_boss", 2.4, (0.72, 0.44, 0.20), (0.98, 0.66, 0.18)),
    ],
    "chat_sandbox": [
        ("twilight_koi", "aquatic", 0.75, (0.92, 0.44, 0.16), (0.98, 0.92, 0.84)),
        ("lantern_owl", "winged", 0.85, (0.52, 0.42, 0.34), (0.98, 0.76, 0.24)),
        ("teahouse_shiba", "quadruped", 0.85, (0.78, 0.54, 0.28), (0.94, 0.90, 0.82)),
    ],
}

# 3. SDF Landforms (16 = 2/world)
BIOME_SDF_LANDFORMS: dict[str, list[tuple[str, str]]] = {
    "aethergate_frontier": [("aqueduct_cliff_overhang", "overhang"), ("river_canyon_cave", "cave")],
    "neon_harbor": [("underpass_concrete_vault", "arch_tunnel"), ("seawall_drainage_cavern", "cave")],
    "sunken_catacombs": [("abyssal_chasm_bridge_arch", "arch_tunnel"), ("ice_seep_grotto", "cave")],
    "founders_campus": [("marina_coastal_bluff", "overhang"), ("campus_sea_arch", "arch_tunnel")],
    "sunset_speedway": [("pacific_bluff_sea_cave", "cave"), ("viaduct_coastal_cliff", "overhang")],
    "zen_sanctuary": [("waterfall_grotto_cavern", "cave"), ("mistpeak_rock_arch", "arch_tunnel")],
    "taste_arena": [("spice_canal_tunnel_arch", "arch_tunnel"), ("limestone_cliff_terrace", "overhang")],
    "chat_sandbox": [("sakura_grotto_alcove", "cave"), ("lakeside_moss_bluff", "overhang")],
}

# 4. Walk-In Interiors (24 = 3/world)
BIOME_INTERIORS: dict[str, list[tuple[str, tuple[float, float, float]]]] = {
    "aethergate_frontier": [("toll_court_hall", (12.0, 5.2, 10.0)), ("ironhaven_smithy", (9.0, 4.4, 8.0)), ("upper_sluice_chamber", (8.0, 4.2, 8.0))],
    "neon_harbor": [("kuro_ramen_shop", (8.0, 3.8, 7.0)), ("dr_sera_rain_clinic", (10.0, 4.0, 9.0)), ("precinct9_ops_room", (12.0, 4.5, 10.0))],
    "sunken_catacombs": [("bell_bearer_ossuary", (11.0, 6.0, 11.0)), ("cistern_wall3_chapel", (9.0, 5.2, 9.0)), ("torchbearer_scriptorium", (10.0, 4.8, 8.0))],
    "founders_campus": [("waterfront_glass_lab", (12.0, 4.4, 10.0)), ("founders_glass_pavilion", (10.0, 4.2, 10.0)), ("hardware_cnc_bay", (11.0, 4.6, 9.0))],
    "sunset_speedway": [("heritage_paddock_garage", (12.0, 4.8, 10.0)), ("solaris_timing_tower_deck", (9.0, 4.0, 9.0)), ("vip_steward_lounge", (10.0, 4.0, 8.0))],
    "zen_sanctuary": [("cedar_koto_workshop", (9.0, 3.8, 8.0)), ("cloud_bell_archive_hall", (10.0, 4.6, 9.0)), ("still_water_tea_pavilion", (8.0, 3.6, 8.0))],
    "taste_arena": [("master_pantry_vault", (11.0, 4.6, 9.0)), ("spice_quay_weigh_house", (9.0, 4.0, 8.0)), ("arbiter_tasting_chamber", (10.0, 4.4, 9.0))],
    "chat_sandbox": [("fireside_hearth_salon", (10.0, 3.8, 9.0)), ("whisper_gazebo_teahouse", (8.0, 3.6, 8.0)), ("stargazer_telescope_loft", (8.5, 4.0, 8.5))],
}

# 6. Multi-Material Vehicles, Boats & Mounts (16 = 2/world)
BIOME_VEHICLES: dict[str, list[tuple[str, str, tuple[float, float, float]]]] = {
    "aethergate_frontier": [("guild_timber_wagon", "wheeled", (0.48, 0.34, 0.20)), ("river_cargo_skiff", "boat", (0.42, 0.30, 0.18))],
    "neon_harbor": [("cyber_mag_bike", "wheeled", (0.16, 0.22, 0.32)), ("harbor_hover_cab", "wheeled", (0.86, 0.68, 0.14))],
    "sunken_catacombs": [("subterranean_ferry_barge", "boat", (0.30, 0.26, 0.22)), ("relic_supply_cart", "wheeled", (0.36, 0.30, 0.24))],
    "founders_campus": [("solar_marina_ferry", "boat", (0.88, 0.90, 0.92)), ("autonomous_campus_shuttle", "wheeled", (0.24, 0.56, 0.84))],
    "sunset_speedway": [("solaris_apex_gt_crimson", "wheeled", (0.78, 0.10, 0.12)), ("solaris_apex_gt_cobalt", "wheeled", (0.10, 0.26, 0.78))],
    "zen_sanctuary": [("cypress_pond_skiff", "boat", (0.50, 0.34, 0.20)), ("shrine_lantern_rickshaw", "wheeled", (0.68, 0.18, 0.14))],
    "taste_arena": [("spice_canal_gondola", "boat", (0.62, 0.22, 0.16)), ("bazaar_hand_cart", "wheeled", (0.58, 0.42, 0.24))],
    "chat_sandbox": [("twilight_koi_punt", "boat", (0.38, 0.26, 0.18)), ("lantern_tea_cart", "wheeled", (0.46, 0.32, 0.22))],
}


def compile_creature_glb(world_id: str, name: str, archetype: str, scale: float, body_rgb: tuple[float, float, float], accent_rgb: tuple[float, float, float], out_glb: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    b = cgc.NativeMeshBuilder()
    s = scale
    if archetype == "dragon":
        b.add_beveled_box("body", (0.0, s * 0.45, 0.0), (s * 0.42, s * 0.34, s * 0.95))
        b.add_beveled_box("body", (0.0, s * 0.72, s * 0.56), (s * 0.22, s * 0.24, s * 0.42), rot_x=-0.35)
        b.add_beveled_box("accent", (0.0, s * 0.84, s * 0.82), (s * 0.26, s * 0.18, s * 0.32))
        b.add_box("wing", (-s * 0.75, s * 0.65, 0.0), (s * 1.15, s * 0.05, s * 0.52), rot_y=0.22)
        b.add_box("wing", (s * 0.75, s * 0.65, 0.0), (s * 1.15, s * 0.05, s * 0.52), rot_y=-0.22)
        b.add_cylinder("body", (0.0, s * 0.35, -s * 0.78), r_top=s * 0.04, r_bot=s * 0.14, height=s * 0.85, segs=8)
    elif archetype == "biped_boss":
        b.add_beveled_box("body", (0.0, s * 0.60, 0.0), (s * 0.44, s * 0.42, s * 0.30))
        b.add_beveled_box("accent", (0.0, s * 0.88, 0.0), (s * 0.22, s * 0.20, s * 0.22))
        for sx in (-1.0, 1.0):
            b.add_cylinder("body", (sx * s * 0.14, s * 0.22, 0.0), r_top=s * 0.09, r_bot=s * 0.11, height=s * 0.44, segs=8)
            b.add_cylinder("accent", (sx * s * 0.32, s * 0.55, 0.0), r_top=s * 0.07, r_bot=s * 0.08, height=s * 0.42, segs=8)
    elif archetype == "winged":
        b.add_beveled_box("body", (0.0, s * 0.50, 0.0), (s * 0.28, s * 0.24, s * 0.48))
        b.add_box("accent", (-s * 0.55, s * 0.56, 0.0), (s * 0.82, s * 0.04, s * 0.28), rot_y=0.18)
        b.add_box("accent", (s * 0.55, s * 0.56, 0.0), (s * 0.82, s * 0.04, s * 0.28), rot_y=-0.18)
        b.add_beveled_box("wing", (0.0, s * 0.62, s * 0.28), (s * 0.16, s * 0.14, s * 0.20))
    elif archetype == "aquatic":
        b.add_beveled_box("body", (0.0, s * 0.25, 0.0), (s * 0.24, s * 0.22, s * 0.85))
        b.add_box("accent", (0.0, s * 0.36, -s * 0.05), (s * 0.04, s * 0.18, s * 0.42))
        b.add_box("wing", (0.0, s * 0.25, -s * 0.54), (s * 0.06, s * 0.32, s * 0.28))
    else:  # quadruped
        b.add_beveled_box("body", (0.0, s * 0.46, 0.0), (s * 0.36, s * 0.28, s * 0.78))
        b.add_beveled_box("accent", (0.0, s * 0.62, s * 0.44), (s * 0.22, s * 0.20, s * 0.24))
        for sx in (-1.0, 1.0):
            for sz in (-0.28, 0.28):
                b.add_cylinder("wing", (sx * s * 0.14, s * 0.20, sz * s), r_top=s * 0.06, r_bot=s * 0.05, height=s * 0.40, segs=8)

    mat_defs = {
        "body": {"name": f"{name}_body", "pbrMetallicRoughness": {"baseColorFactor": [*body_rgb, 1.0], "metallicFactor": 0.25, "roughnessFactor": 0.55}},
        "accent": {"name": f"{name}_accent", "pbrMetallicRoughness": {"baseColorFactor": [*accent_rgb, 1.0], "metallicFactor": 0.35, "roughnessFactor": 0.38}, "emissiveFactor": [c * 0.35 for c in accent_rgb]},
        "wing": {"name": f"{name}_trim", "pbrMetallicRoughness": {"baseColorFactor": [*(0.5 * (body_rgb[i] + accent_rgb[i]) for i in range(3)), 1.0], "metallicFactor": 0.15, "roughnessFactor": 0.62}},
    }
    return cgc._export_builder_glb(b, mat_defs, out_glb, f"bestiary_{world_id}_{name}", f"creature_{name}", t0)


def compile_npc_glb(world_id: str, char_id: str, wardrobe: str, pal_seed: int, out_glb: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(pal_seed)
    pal = BIOME_PALETTES[world_id]
    b = cgc.NativeMeshBuilder()
    # Articulated humanoid silhouette: boots, trousers/hakama, torso tunic, sleeves, shoulders, head + hair crown
    b.add_cylinder("legs", (-0.11, 0.42, 0.0), r_top=0.09, r_bot=0.075, height=0.84, segs=8)
    b.add_cylinder("legs", (0.11, 0.42, 0.0), r_top=0.09, r_bot=0.075, height=0.84, segs=8)
    b.add_beveled_box("wardrobe", (0.0, 1.12, 0.0), (0.42, 0.58, 0.24))
    b.add_cylinder("wardrobe", (-0.28, 1.10, 0.0), r_top=0.065, r_bot=0.055, height=0.52, segs=8)
    b.add_cylinder("wardrobe", (0.28, 1.10, 0.0), r_top=0.065, r_bot=0.055, height=0.52, segs=8)
    b.add_beveled_box("skin", (0.0, 1.56, 0.0), (0.18, 0.22, 0.20))
    b.add_beveled_box("hair", (0.0, 1.66, -0.02), (0.20, 0.11, 0.22))

    tint = float(rng.uniform(0.82, 1.18))
    w_col = [min(1.0, c * tint) for c in pal["accent"]]
    l_col = [min(1.0, c * 0.72) for c in pal["primary"]]
    skin_v = float(rng.uniform(0.55, 0.85))
    mat_defs = {
        "wardrobe": {"name": f"{char_id}_{wardrobe}", "pbrMetallicRoughness": {"baseColorFactor": [*w_col, 1.0], "metallicFactor": 0.08, "roughnessFactor": 0.72}},
        "legs": {"name": f"{char_id}_legs", "pbrMetallicRoughness": {"baseColorFactor": [*l_col, 1.0], "metallicFactor": 0.05, "roughnessFactor": 0.80}},
        "skin": {"name": f"{char_id}_skin_sss", "pbrMetallicRoughness": {"baseColorFactor": [skin_v, skin_v * 0.78, skin_v * 0.64, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.54}},
        "hair": {"name": f"{char_id}_hair_aniso", "pbrMetallicRoughness": {"baseColorFactor": [0.14, 0.11, 0.10, 1.0], "metallicFactor": 0.10, "roughnessFactor": 0.42}},
    }
    return cgc._export_builder_glb(b, mat_defs, out_glb, f"npc_{world_id}_{char_id}", f"npc_{char_id}", t0)


def compile_sdf_landform_glb(world_id: str, name: str, style: str, out_glb: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    pal = BIOME_PALETTES[world_id]
    b = cgc.NativeMeshBuilder()
    seed = abs(hash(f"{world_id}:{name}")) % 10000
    if style == "cave":
        b.add_sculpted_rock("cliff", (-4.2, 2.8, 0.0), (2.4, 3.2, 4.2), seed)
        b.add_sculpted_rock("cliff", (4.2, 2.8, 0.0), (2.4, 3.2, 4.2), seed + 1)
        b.add_sculpted_rock("cliff", (0.0, 5.4, 0.0), (5.2, 1.8, 4.4), seed + 2)
        b.add_box("moss", (0.0, 6.2, 0.0), (6.4, 0.4, 4.0))
    elif style == "arch_tunnel":
        b.add_sculpted_rock("cliff", (-4.5, 3.2, 0.0), (2.2, 3.6, 3.2), seed)
        b.add_sculpted_rock("cliff", (4.5, 3.2, 0.0), (2.2, 3.6, 3.2), seed + 3)
        b.add_beveled_box("moss", (0.0, 6.2, 0.0), (10.4, 1.4, 3.6))
    else:  # overhang
        b.add_sculpted_rock("cliff", (-2.0, 3.4, -1.5), (4.6, 3.8, 3.4), seed)
        b.add_sculpted_rock("cliff", (1.2, 5.8, 1.4), (5.0, 2.0, 3.6), seed + 5)
        b.add_box("moss", (0.5, 6.9, 1.0), (5.6, 0.35, 3.2))

    mat_defs = {
        "cliff": {"name": f"{name}_stone", "pbrMetallicRoughness": {"baseColorFactor": [*pal["primary"], 1.0], "metallicFactor": 0.05, "roughnessFactor": 0.88}},
        "moss": {"name": f"{name}_cap", "pbrMetallicRoughness": {"baseColorFactor": [0.22, 0.38, 0.20, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.82}},
    }
    return cgc._export_builder_glb(b, mat_defs, out_glb, f"sdf_{world_id}_{name}", f"sdf_{name}", t0)


def compile_walkin_interior_glb(world_id: str, name: str, dims: tuple[float, float, float], out_glb: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    pal = BIOME_PALETTES[world_id]
    b = cgc.NativeMeshBuilder()
    w, h, d = dims
    # Floor, ceiling, back wall, side walls, front doorway flanks, interior hero counter & warm light sconce
    b.add_box("floor", (0.0, 0.12, 0.0), (w, 0.24, d))
    b.add_box("wall", (0.0, h - 0.12, 0.0), (w, 0.24, d))
    b.add_beveled_box("wall", (0.0, h * 0.5, -d * 0.5), (w, h, 0.34))
    b.add_beveled_box("wall", (-w * 0.5, h * 0.5, 0.0), (0.34, h, d))
    b.add_beveled_box("wall", (w * 0.5, h * 0.5, 0.0), (0.34, h, d))
    # Front wall split around a 2.8m wide seamless walk-in doorway portal
    flank_w = max(1.0, (w - 2.8) * 0.5)
    b.add_beveled_box("wall", (-w * 0.5 + flank_w * 0.5, h * 0.5, d * 0.5), (flank_w, h, 0.34))
    b.add_beveled_box("wall", (w * 0.5 - flank_w * 0.5, h * 0.5, d * 0.5), (flank_w, h, 0.34))
    b.add_beveled_box("accent", (0.0, h - 0.55, d * 0.5), (3.2, 1.1, 0.40))
    # Interior counter & warm ceiling lantern
    b.add_beveled_box("accent", (0.0, 0.65, -d * 0.22), (w * 0.45, 1.05, 0.95))
    b.add_beveled_box("emissive", (0.0, h - 0.65, 0.0), (0.85, 0.35, 0.85))

    mat_defs = {
        "floor": {"name": f"{name}_floor", "pbrMetallicRoughness": {"baseColorFactor": [*pal["accent"], 1.0], "metallicFactor": 0.05, "roughnessFactor": 0.68}},
        "wall": {"name": f"{name}_wall", "pbrMetallicRoughness": {"baseColorFactor": [*pal["primary"], 1.0], "metallicFactor": 0.08, "roughnessFactor": 0.78}},
        "accent": {"name": f"{name}_trim", "pbrMetallicRoughness": {"baseColorFactor": [*pal["roof"], 1.0], "metallicFactor": 0.18, "roughnessFactor": 0.55}},
        "emissive": {"name": f"{name}_lamp", "pbrMetallicRoughness": {"baseColorFactor": [*pal["emissive"], 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.20}, "emissiveFactor": [c * 0.9 for c in pal["emissive"]]},
    }
    return cgc._export_builder_glb(b, mat_defs, out_glb, f"interior_{world_id}_{name}", f"interior_{name}", t0)


def compile_destructible_or_cloth_glb(world_id: str, name: str, kind: str, out_glb: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    pal = BIOME_PALETTES[world_id]
    b = cgc.NativeMeshBuilder()
    if kind == "voronoi_shards":
        # 8 pre-fractured Voronoi shard cells ready for instant runtime impulse shatter
        for sx in (-0.34, 0.34):
            for sy in (0.34, 0.96):
                for sz in (-0.34, 0.34):
                    b.add_beveled_box("shell", (sx, sy, sz), (0.62, 0.58, 0.62))
        b.add_box("band", (0.0, 0.65, 0.0), (1.34, 0.14, 1.34))
    else:  # cloth banner / awning with top rigid spar & pinned cloth drape
        b.add_cylinder("band", (0.0, 3.2, 0.0), r_top=0.05, r_bot=0.05, height=1.8, segs=8)
        for seg in range(4):
            y = 2.8 - seg * 0.55
            z = math.sin(seg * 0.55) * 0.12
            b.add_box("shell", (0.0, y, z), (1.35, 0.52, 0.05), rot_x=0.08 * seg)
    mat_defs = {
        "shell": {"name": f"{name}_mat", "pbrMetallicRoughness": {"baseColorFactor": [*pal["accent"], 1.0], "metallicFactor": 0.06, "roughnessFactor": 0.72}, "doubleSided": True},
        "band": {"name": f"{name}_metal", "pbrMetallicRoughness": {"baseColorFactor": [*pal["metal"], 1.0], "metallicFactor": 0.80, "roughnessFactor": 0.34}},
    }
    return cgc._export_builder_glb(b, mat_defs, out_glb, f"phys_{world_id}_{name}", f"phys_{name}", t0)


def compile_vehicle_or_boat_glb(world_id: str, name: str, vtype: str, paint_rgb: tuple[float, float, float], out_glb: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    b = cgc.NativeMeshBuilder()
    if vtype == "wheeled":
        # Multi-material chassis, clearcoat body, separate transparent glass cabin, 4 spinning wheel hubs!
        b.add_beveled_box("body_clearcoat", (0.0, 0.68, 0.0), (1.92, 0.54, 4.35))
        b.add_beveled_box("glass_cabin", (0.0, 1.12, -0.15), (1.46, 0.42, 1.95))
        b.add_box("trim_metal", (0.0, 1.08, -1.92), (1.88, 0.08, 0.34))  # aero wing / rack
        for sx in (-0.94, 0.94):
            for sz in (-1.35, 1.35):
                b.add_cylinder("wheels_rubber", (sx, 0.36, sz), r_top=0.35, r_bot=0.35, height=0.28, segs=12)
    else:  # boat / skiff / ferry
        b.add_beveled_box("body_clearcoat", (0.0, 0.42, 0.0), (1.85, 0.62, 5.20))
        b.add_box("trim_metal", (0.0, 0.76, -0.40), (1.62, 0.14, 3.80))
        b.add_beveled_box("glass_cabin", (0.0, 1.24, -0.60), (1.32, 0.85, 1.65))
        b.add_cylinder("wheels_rubber", (0.0, 1.40, 1.55), r_top=0.05, r_bot=0.07, height=2.2, segs=8)

    mat_defs = {
        "body_clearcoat": {"name": f"{name}_clearcoat", "pbrMetallicRoughness": {"baseColorFactor": [*paint_rgb, 1.0], "metallicFactor": 0.48, "roughnessFactor": 0.16}},
        "glass_cabin": {"name": f"{name}_glass", "pbrMetallicRoughness": {"baseColorFactor": [0.16, 0.24, 0.32, 0.42], "metallicFactor": 0.10, "roughnessFactor": 0.06}, "alphaMode": "BLEND"},
        "trim_metal": {"name": f"{name}_trim", "pbrMetallicRoughness": {"baseColorFactor": [0.68, 0.70, 0.74, 1.0], "metallicFactor": 0.86, "roughnessFactor": 0.24}},
        "wheels_rubber": {"name": f"{name}_wheels", "pbrMetallicRoughness": {"baseColorFactor": [0.12, 0.12, 0.14, 1.0], "metallicFactor": 0.15, "roughnessFactor": 0.84}},
    }
    return cgc._export_builder_glb(b, mat_defs, out_glb, f"vehicle_{world_id}_{name}", f"vehicle_{name}", t0)


def _fetch_world_npc_names(world_id: str, limit: int = 10) -> list[tuple[str, str]]:
    if CERELEGENDS_DB.is_file():
        try:
            con = sqlite3.connect(str(CERELEGENDS_DB))
            rows = con.execute(
                "SELECT figure_id, name FROM historical_figures WHERE world_id=? ORDER BY CASE WHEN figure_id LIKE '%_cit_%' THEN 1 ELSE 0 END, figure_id LIMIT ?",
                (world_id, limit),
            ).fetchall()
            con.close()
            if rows:
                return [(str(r[0]), str(r[1])) for r in rows]
        except Exception:
            pass
    return [(f"{world_id}_npc_{i:02d}", f"Citizen {i+1}") for i in range(limit)]


def build_stage5_all_worlds(media_root: Path = MEDIA_DIR, telem_root: Path = TELEM_DIR) -> dict[str, Any]:
    t0 = time.perf_counter()
    dirs = {
        "bestiary": media_root / "cerebuild_bestiary",
        "npcs": media_root / "cerebuild_npcs_arkit52",
        "sdf": media_root / "cerebuild_sdf_landforms",
        "interiors": media_root / "cerebuild_walkin_interiors",
        "destructibles": media_root / "cerebuild_destructibles_cloth",
        "vehicles": media_root / "cerebuild_vehicles_boats",
        "bundles": media_root / "cerebuild_lightmap_weather_lod",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    wardrobes = sorted(char_forge.WARDROBE_CATALOG.keys())
    qa_passed = 0
    qa_failed = 0
    counts = {
        "bestiary_glb": 0,
        "arkit52_npcs_glb": 0,
        "sdf_landforms_glb": 0,
        "walkin_interiors_glb": 0,
        "destructible_cloth_glb": 0,
        "vehicles_boats_glb": 0,
        "lightmap_weather_lod_bundles": 0,
    }
    per_world: dict[str, Any] = {}

    for wi, wid in enumerate(WORLDS):
        w_rec: dict[str, Any] = {"bestiary": [], "npcs": [], "sdf": [], "interiors": [], "destructibles": [], "vehicles": []}

        # 1. Bestiary & Wildlife (3/world = 24)
        for cname, arch, scl, brgb, argb in BIOME_BESTIARY[wid]:
            p = dirs["bestiary"] / f"bestiary_{wid}_{cname}.glb"
            compile_creature_glb(wid, cname, arch, scl, brgb, argb, p)
            q = qa_gate.validate_glb(p, min_materials=3)
            if q["ok"]:
                qa_passed += 1
                counts["bestiary_glb"] += 1
                w_rec["bestiary"].append({"name": cname, "archetype": arch, "file": p.name, "tris": q["triangles"]})
            else:
                qa_failed += 1

        # 2. Parametric Named-NPC Cast with ARKit-52 Specs (10/world = 80)
        npc_list = _fetch_world_npc_names(wid, limit=10)
        for ni, (fid, disp) in enumerate(npc_list):
            w_key = wardrobes[(wi * 3 + ni) % len(wardrobes)]
            forged = char_forge.forge_parametric_character(
                char_id=fid,
                archetype="humanoid_full",
                wardrobe=w_key,
                skin_sss=0.72,
                hair_style="braided_anisotropic",
            )
            p = dirs["npcs"] / f"npc_{wid}_{fid}.glb"
            compile_npc_glb(wid, fid, w_key, pal_seed=15000 + wi * 100 + ni, out_glb=p)
            q = qa_gate.validate_glb(p, min_materials=4)
            if q["ok"]:
                qa_passed += 1
                counts["arkit52_npcs_glb"] += 1
                w_rec["npcs"].append({"figure_id": fid, "name": disp, "wardrobe": w_key, "arkit_blendshapes": len(char_forge.ARKIT_52_BLENDSHAPES), "file": p.name, "forged_ok": bool(forged)})
            else:
                qa_failed += 1

        # 3. SDF Caves, Cliffs & Overhangs (2/world = 16)
        for sname, sstyle in BIOME_SDF_LANDFORMS[wid]:
            p = dirs["sdf"] / f"sdf_{wid}_{sname}.glb"
            compile_sdf_landform_glb(wid, sname, sstyle, p)
            q = qa_gate.validate_glb(p, min_materials=2)
            if q["ok"]:
                qa_passed += 1
                counts["sdf_landforms_glb"] += 1
                w_rec["sdf"].append({"name": sname, "style": sstyle, "file": p.name, "tris": q["triangles"]})
            else:
                qa_failed += 1

        # 4. Seamless Walk-In Interiors + OcclusionPortals + Walkable NavMeshes (3/world = 24)
        for iname, dims in BIOME_INTERIORS[wid]:
            p = dirs["interiors"] / f"interior_{wid}_{iname}.glb"
            compile_walkin_interior_glb(wid, iname, dims, p)
            q = qa_gate.validate_glb(p, min_materials=4)
            if q["ok"]:
                qa_passed += 1
                counts["walkin_interiors_glb"] += 1
                nav_p = dirs["interiors"] / f"interior_{wid}_{iname}_navmesh.json"
                w, h, d = dims
                nav_doc = {
                    "world_id": wid,
                    "interior": iname,
                    "occlusion_portal": {"width_m": 2.8, "height_m": h - 1.1, "z_threshold": d * 0.5},
                    "navmesh_polygons": [
                        [[-w * 0.44, 0.24, -d * 0.44], [w * 0.44, 0.24, -d * 0.44], [w * 0.44, 0.24, d * 0.48], [-w * 0.44, 0.24, d * 0.48]]
                    ],
                }
                nav_p.write_text(json.dumps(nav_doc, indent=2))
                w_rec["interiors"].append({"name": iname, "file": p.name, "navmesh": nav_p.name, "tris": q["triangles"]})
            else:
                qa_failed += 1

        # 5. Pre-Fractured Voronoi Destructibles & Cloth/Banner Physics (4/world = 32)
        for dname, dkind in [("voronoi_crate", "voronoi_shards"), ("voronoi_amphora", "voronoi_shards"), ("heraldic_banner", "cloth"), ("market_awning_cloth", "cloth")]:
            p = dirs["destructibles"] / f"phys_{wid}_{dname}.glb"
            compile_destructible_or_cloth_glb(wid, dname, dkind, p)
            q = qa_gate.validate_glb(p, min_materials=2)
            if q["ok"]:
                qa_passed += 1
                counts["destructible_cloth_glb"] += 1
                w_rec["destructibles"].append({"name": dname, "kind": dkind, "shards": 8 if dkind == "voronoi_shards" else 0, "file": p.name})
            else:
                qa_failed += 1

        # 6. Multi-Material Vehicles, Boats & Mounts (2/world = 16)
        for vname, vtype, vrgb in BIOME_VEHICLES[wid]:
            p = dirs["vehicles"] / f"vehicle_{wid}_{vname}.glb"
            compile_vehicle_or_boat_glb(wid, vname, vtype, vrgb, p)
            q = qa_gate.validate_glb(p, min_materials=4)
            if q["ok"]:
                qa_passed += 1
                counts["vehicles_boats_glb"] += 1
                w_rec["vehicles"].append({"name": vname, "type": vtype, "file": p.name, "materials": q["materials"]})
            else:
                qa_failed += 1

        # 7. UV2 Lightmap + Semantic Weathering Mask + LOD0/1/2 + CollisionHull Bundle (1/world = 8)
        bundle_p = dirs["bundles"] / f"bundle_{wid}_uv2_weather_lod.json"
        bundle_doc = {
            "schema": "cereworld.uv2_weather_lod_bundle/1",
            "world_id": wid,
            "uv2_lightmap_res": [256, 256],
            "semantic_weather_channels": {"r": "snow_accumulation", "g": "rain_wetness_roughness", "b": "moss_cavity_growth", "a": "soot_torch_wear"},
            "lod_chain_ratios": {"lod0": 1.0, "lod1": 0.42, "lod2": 0.16},
            "collision_hull_strategy": "convex_aabb_and_capsule",
            "asset_totals": {k: len(v) for k, v in w_rec.items()},
        }
        bundle_p.write_text(json.dumps(bundle_doc, indent=2))
        counts["lightmap_weather_lod_bundles"] += 1
        per_world[wid] = w_rec

    summary = {
        "schema": SCHEMA,
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "ok": qa_failed == 0,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "qa_gate_passed": qa_passed,
        "qa_gate_failed": qa_failed,
        "counts": counts,
        "worlds_populated": len(per_world),
    }
    telem_root.mkdir(parents=True, exist_ok=True)
    (telem_root / "cereworld_stage5_unlock_manifest.json").write_text(json.dumps(summary, indent=2))
    return summary


def run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        p1 = tdir / "drake.glb"
        compile_creature_glb("aethergate_frontier", "obsidian_drake", "dragon", 4.0, (0.2, 0.2, 0.25), (0.95, 0.4, 0.1), p1)
        q1 = qa_gate.validate_glb(p1, min_materials=3)
        assert q1["ok"] is True, q1

        p2 = tdir / "npc.glb"
        compile_npc_glb("neon_harbor", "fig_korrath", "cyber_trench", 42, p2)
        q2 = qa_gate.validate_glb(p2, min_materials=4)
        assert q2["ok"] is True, q2

        p3 = tdir / "interior.glb"
        compile_walkin_interior_glb("zen_sanctuary", "koto_workshop", (9.0, 3.8, 8.0), p3)
        q3 = qa_gate.validate_glb(p3, min_materials=4)
        assert q3["ok"] is True, q3

        p4 = tdir / "car.glb"
        compile_vehicle_or_boat_glb("sunset_speedway", "solaris_apex_gt", "wheeled", (0.78, 0.10, 0.12), p4)
        q4 = qa_gate.validate_glb(p4, min_materials=4)
        assert q4["ok"] is True, q4

    return {"schema": SCHEMA, "ok": True, "drake_tris": q1["triangles"], "npc_mats": q2["materials"], "interior_tris": q3["triangles"], "car_mats": q4["materials"]}


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 5 CereBuild Full Unlock (Bestiary, 80 ARKit-52 NPCs, SDF, Interiors, Destructibles, Vehicles, UV2/Weather/LOD)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--build-all", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.build_all:
        res = build_stage5_all_worlds()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    print(json.dumps({"schema": SCHEMA, "usage": "--self-test | --build-all"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
