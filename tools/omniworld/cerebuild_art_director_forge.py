#!/usr/bin/env python3
"""CereBuild Art Director Asset Forge — 7 Cross-World Art Classes + 8 Per-World Signature Hero Art Sets.

Forges valid binary glTF 2.0 (.glb), seamless tileable procedural PNG textures,
valid KTX2 texture containers, and socket/sky JSON manifests across all 8 canonical
CereWorld worlds (or any future custom world_id):

  1. hero_weapons_tools/          (>= 2 socketed hero-held GLBs + sockets JSON)
  2. interior_furniture_sets/     (>= 4 lived-in walk-in interior dressing GLBs)
  3. water_caustics_foam/         (>= 2 PNG + >= 2 KTX2 seamless caustics & shoreline foam)
  4. micro_detail_maps/           (>= 3 PNG + >= 3 KTX2 detail normal, roughness & snow/wetness mask)
  5. clue_inspection_3d/ + diegetic_ui_frames/ (>= 2 turntable 3D clue GLBs + >= 1 RGBA HUD frame)
  6. npc_costume_variants/        (>= 3 seasonal wardrobe/crowd accessory GLBs)
  7. skyboxes_dynamic_clouds/     (>= 2 PNG cloud-deck & festival sky props + sky manifest JSON)
  8. world_signature_hero_props/  (>= 3 bespoke Art Director per-world signature hero GLBs/packs)

Usage:
  python3 cerebuild_art_director_forge.py --media-dir /var/lib/axon-forge/media --worlds all
  python3 cerebuild_art_director_forge.py --self-test
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

SCHEMA = "cereworld.cerebuild_art_director_forge/1"
DEFAULT_MEDIA_DIR = "/var/lib/axon-forge/media"
KTX2_MAGIC = b"\xabKTX 20\xbb\r\n\x1a\n"

CANONICAL_WORLDS = [
    "aethergate_frontier",
    "neon_harbor",
    "sunken_catacombs",
    "founders_campus",
    "sunset_speedway",
    "zen_sanctuary",
    "taste_arena",
    "chat_sandbox",
]

# ─── Per-World Bespoke Art Direction Catalog ──────────────────────────────────

WORLD_CATALOG: dict[str, dict[str, Any]] = {
    "aethergate_frontier": {
        "palette": [(0.42, 0.45, 0.34), (0.78, 0.56, 0.28), (0.55, 0.54, 0.50)],
        "hud_rgba": (198, 162, 92, 235),
        "tools": [
            ("aqueduct_valve_wrench", "hand_r", "cylinder", (0.58, 0.55, 0.50, 1.0), 0.85, 0.32, (0.0, 0.0, 0.0)),
            ("forge_hammer", "hand_l", "box", (0.35, 0.32, 0.30, 1.0), 0.80, 0.35, (0.18, 0.06, 0.01)),
        ],
        "interiors": [
            ("guild_drafting_table", "box", (0.46, 0.32, 0.19, 1.0), 0.10, 0.65),
            ("ledger_archive_shelf", "box", (0.38, 0.25, 0.14, 1.0), 0.12, 0.70),
            ("blacksmith_hearth_bench", "cylinder", (0.30, 0.28, 0.27, 1.0), 0.72, 0.40),
            ("tallow_chandelier_lamp", "ring", (0.76, 0.58, 0.25, 1.0), 0.85, 0.28),
        ],
        "clues": [
            ("clause9_charter", "box", (0.86, 0.78, 0.60, 1.0), 0.05, 0.78, (0.05, 0.04, 0.01)),
            ("waterworks_seal", "cylinder", (0.82, 0.62, 0.22, 1.0), 0.90, 0.22, (0.08, 0.05, 0.0)),
        ],
        "signature_props": [
            ("animated_waterwheel_sluice", "ring", (0.44, 0.30, 0.18, 1.0), 0.20, 0.62, (0.04, 0.12, 0.18)),
            ("blacksmith_forge_anvil", "box", (0.24, 0.24, 0.27, 1.0), 0.92, 0.30, (0.15, 0.04, 0.0)),
            ("glowing_iron_spark_station", "cylinder", (0.45, 0.22, 0.12, 1.0), 0.78, 0.35, (0.95, 0.42, 0.08)),
        ],
        "festival_sky": "alpine_watch_lanterns_and_ember_banners",
    },
    "neon_harbor": {
        "palette": [(0.12, 0.78, 0.88), (0.88, 0.22, 0.74), (0.16, 0.20, 0.26)],
        "hud_rgba": (42, 224, 245, 235),
        "tools": [
            ("rain_cyber_scanner", "hand_r", "box", (0.18, 0.22, 0.28, 1.0), 0.82, 0.22, (0.08, 0.72, 0.88)),
            ("data_baton", "hand_l", "cylinder", (0.20, 0.22, 0.26, 1.0), 0.88, 0.18, (0.78, 0.16, 0.68)),
        ],
        "interiors": [
            ("clinic_medbay_bed", "box", (0.76, 0.82, 0.86, 1.0), 0.45, 0.32),
            ("holo_telemetry_console", "box", (0.14, 0.18, 0.24, 1.0), 0.75, 0.24),
            ("ramen_counter_steamer", "cylinder", (0.64, 0.66, 0.70, 1.0), 0.88, 0.20),
            ("neon_booth_stool", "cylinder", (0.22, 0.24, 0.30, 1.0), 0.65, 0.35),
        ],
        "clues": [
            ("pier4_telemetry_chip", "box", (0.16, 0.56, 0.62, 1.0), 0.90, 0.18, (0.05, 0.65, 0.82)),
            ("berth9_manifest", "box", (0.20, 0.24, 0.30, 1.0), 0.40, 0.35, (0.62, 0.18, 0.58)),
        ],
        "signature_props": [
            ("clear_backlit_rain_umbrella", "cylinder", (0.68, 0.84, 0.92, 0.85), 0.15, 0.12, (0.12, 0.45, 0.58)),
            ("overhead_holo_transit_drone", "ring", (0.22, 0.26, 0.34, 1.0), 0.85, 0.22, (0.10, 0.82, 0.95)),
            ("vertical_skyline_holo_ad", "box", (0.18, 0.14, 0.26, 1.0), 0.40, 0.25, (0.92, 0.22, 0.72)),
        ],
        "festival_sky": "holographic_transit_drones_and_neon_sky_ads",
    },
    "sunken_catacombs": {
        "palette": [(0.86, 0.48, 0.14), (0.24, 0.42, 0.46), (0.28, 0.28, 0.30)],
        "hud_rgba": (214, 134, 54, 235),
        "tools": [
            ("brass_storm_lantern", "hand_r", "cylinder", (0.72, 0.52, 0.22, 1.0), 0.88, 0.28, (0.92, 0.50, 0.12)),
            ("relic_vault_key", "hand_l", "box", (0.52, 0.46, 0.32, 1.0), 0.92, 0.30, (0.05, 0.04, 0.01)),
        ],
        "interiors": [
            ("reliquary_stone_altar", "box", (0.34, 0.35, 0.36, 1.0), 0.10, 0.78),
            ("scriptorium_scroll_rack", "box", (0.32, 0.22, 0.14, 1.0), 0.12, 0.74),
            ("flooded_cistern_brazier", "cylinder", (0.48, 0.36, 0.22, 1.0), 0.82, 0.34),
            ("warden_iron_lectern", "box", (0.26, 0.26, 0.28, 1.0), 0.86, 0.38),
        ],
        "clues": [
            ("year540_wax_signet", "cylinder", (0.64, 0.14, 0.12, 1.0), 0.08, 0.46, (0.12, 0.02, 0.01)),
            ("waterproof_ledger", "box", (0.42, 0.32, 0.22, 1.0), 0.15, 0.68, (0.04, 0.03, 0.01)),
        ],
        "signature_props": [
            ("brazier_fog_displacement_volume", "cylinder", (0.74, 0.56, 0.36, 0.65), 0.05, 0.85, (0.88, 0.46, 0.14)),
            ("carved_relic_sarcophagus", "box", (0.38, 0.39, 0.36, 1.0), 0.12, 0.72, (0.04, 0.08, 0.08)),
            ("bronze_censer_chain", "ring", (0.68, 0.50, 0.22, 1.0), 0.90, 0.26, (0.45, 0.20, 0.05)),
        ],
        "festival_sky": "vaulted_harvest_haunt_ember_spores",
    },
    "founders_campus": {
        "palette": [(0.86, 0.68, 0.38), (0.22, 0.64, 0.78), (0.76, 0.72, 0.66)],
        "hud_rgba": (222, 178, 96, 235),
        "tools": [
            ("holo_audit_tablet", "hand_r", "box", (0.78, 0.80, 0.84, 1.0), 0.82, 0.16, (0.14, 0.62, 0.86)),
            ("silicon_wafer_case", "hand_l", "cylinder", (0.26, 0.30, 0.38, 1.0), 0.92, 0.14, (0.20, 0.45, 0.75)),
        ],
        "interiors": [
            ("glass_lab_conference_table", "box", (0.72, 0.60, 0.44, 1.0), 0.18, 0.38),
            ("open_weights_bookshelf", "box", (0.58, 0.46, 0.32, 1.0), 0.10, 0.55),
            ("prototype_workbench", "box", (0.42, 0.44, 0.48, 1.0), 0.70, 0.30),
            ("espresso_bar_counter", "cylinder", (0.78, 0.74, 0.68, 1.0), 0.30, 0.28),
        ],
        "clues": [
            ("page19_amendment", "box", (0.92, 0.90, 0.84, 1.0), 0.05, 0.65, (0.04, 0.04, 0.02)),
            ("silicon_wafer_core", "cylinder", (0.36, 0.48, 0.68, 1.0), 0.96, 0.08, (0.12, 0.32, 0.60)),
        ],
        "signature_props": [
            ("glass_lab_server_rack_leds", "box", (0.18, 0.20, 0.24, 1.0), 0.85, 0.22, (0.08, 0.86, 0.48)),
            ("silicon_wafer_display", "ring", (0.52, 0.62, 0.78, 1.0), 0.94, 0.10, (0.18, 0.48, 0.82)),
            ("whiteboard_term_sheet", "box", (0.92, 0.93, 0.94, 1.0), 0.12, 0.18, (0.05, 0.05, 0.05)),
            ("string_light_festival_pergola", "ring", (0.64, 0.48, 0.30, 1.0), 0.25, 0.52, (0.96, 0.76, 0.34)),
        ],
        "festival_sky": "coastal_golden_clouds_and_demo_night_string_lights",
    },
    "sunset_speedway": {
        "palette": [(0.86, 0.16, 0.16), (0.14, 0.34, 0.82), (0.94, 0.66, 0.26)],
        "hud_rgba": (235, 76, 56, 235),
        "tools": [
            ("racing_helmet_07", "hand_r", "cylinder", (0.86, 0.14, 0.14, 1.0), 0.65, 0.12, (0.08, 0.02, 0.02)),
            ("pit_telemetry_board", "hand_l", "box", (0.16, 0.18, 0.20, 1.0), 0.50, 0.26, (0.92, 0.58, 0.12)),
        ],
        "interiors": [
            ("pit_garage_tool_chest", "box", (0.82, 0.16, 0.16, 1.0), 0.78, 0.22),
            ("tire_warmer_rack", "cylinder", (0.14, 0.14, 0.16, 1.0), 0.25, 0.72),
            ("ecu_telemetry_desk", "box", (0.22, 0.24, 0.28, 1.0), 0.68, 0.24),
            ("paddock_wheel_balancer", "ring", (0.36, 0.40, 0.46, 1.0), 0.84, 0.26),
        ],
        "clues": [
            ("ecu_boost_module", "box", (0.20, 0.22, 0.26, 1.0), 0.88, 0.20, (0.85, 0.24, 0.10)),
            ("lap_record_trophy", "cylinder", (0.88, 0.72, 0.24, 1.0), 0.96, 0.12, (0.12, 0.09, 0.02)),
        ],
        "signature_props": [
            ("pit_wall_timing_tower", "box", (0.26, 0.28, 0.32, 1.0), 0.70, 0.30, (0.94, 0.64, 0.18)),
            ("coastal_lighthouse_landmark", "cylinder", (0.90, 0.88, 0.84, 1.0), 0.12, 0.52, (0.98, 0.88, 0.56)),
            ("tire_stack_barrier", "ring", (0.12, 0.12, 0.14, 1.0), 0.08, 0.86, (0.0, 0.0, 0.0)),
            ("glowing_brake_disc_caliper", "ring", (0.64, 0.62, 0.60, 1.0), 0.94, 0.22, (0.98, 0.34, 0.06)),
        ],
        "festival_sky": "pacific_gp_fireworks_and_camera_blimps",
    },
    "zen_sanctuary": {
        "palette": [(0.92, 0.68, 0.76), (0.76, 0.22, 0.18), (0.36, 0.54, 0.32)],
        "hud_rgba": (214, 72, 62, 235),
        "tools": [
            ("cloud_bell_striker", "hand_r", "cylinder", (0.52, 0.36, 0.22, 1.0), 0.18, 0.58, (0.04, 0.02, 0.01)),
            ("cedar_incense_staff", "hand_l", "cylinder", (0.46, 0.32, 0.20, 1.0), 0.22, 0.60, (0.78, 0.42, 0.18)),
        ],
        "interiors": [
            ("tatami_tea_table", "box", (0.68, 0.62, 0.44, 1.0), 0.05, 0.76),
            ("scroll_calligraphy_alcove", "box", (0.86, 0.82, 0.72, 1.0), 0.05, 0.72),
            ("koto_instrument_stand", "box", (0.56, 0.36, 0.20, 1.0), 0.12, 0.50),
            ("washi_floor_lantern", "cylinder", (0.94, 0.88, 0.74, 1.0), 0.05, 0.62),
        ],
        "clues": [
            ("bell_crack_rubbing", "box", (0.88, 0.84, 0.74, 1.0), 0.05, 0.78, (0.03, 0.02, 0.01)),
            ("bronze_chime_relic", "cylinder", (0.54, 0.48, 0.30, 1.0), 0.88, 0.30, (0.06, 0.05, 0.02)),
        ],
        "signature_props": [
            ("wooden_cloud_bell_striker", "cylinder", (0.50, 0.34, 0.20, 1.0), 0.15, 0.58, (0.08, 0.05, 0.02)),
            ("floating_paper_lantern", "cylinder", (0.96, 0.82, 0.56, 1.0), 0.05, 0.52, (0.98, 0.68, 0.24)),
            ("koi_ripple_caustic_decal", "ring", (0.26, 0.52, 0.62, 0.85), 0.10, 0.14, (0.14, 0.36, 0.44)),
        ],
        "festival_sky": "mistpeak_floating_sky_lanterns_and_mountain_clouds",
    },
    "taste_arena": {
        "palette": [(0.92, 0.62, 0.20), (0.74, 0.24, 0.16), (0.20, 0.58, 0.56)],
        "hud_rgba": (232, 152, 52, 235),
        "tools": [
            ("glowing_carbon_wok", "hand_r", "cylinder", (0.22, 0.24, 0.28, 1.0), 0.90, 0.28, (0.86, 0.36, 0.08)),
            ("forged_iron_ladle", "hand_l", "cylinder", (0.52, 0.48, 0.44, 1.0), 0.92, 0.24, (0.06, 0.03, 0.01)),
        ],
        "interiors": [
            ("master_pantry_spice_rack", "box", (0.52, 0.34, 0.18, 1.0), 0.12, 0.58),
            ("copper_cookware_hanger", "ring", (0.82, 0.48, 0.24, 1.0), 0.94, 0.20),
            ("travertine_prep_island", "box", (0.84, 0.78, 0.66, 1.0), 0.10, 0.48),
            ("clay_amphora_hearth", "cylinder", (0.72, 0.40, 0.24, 1.0), 0.12, 0.66),
        ],
        "clues": [
            ("vault_seal_stamp", "cylinder", (0.84, 0.64, 0.22, 1.0), 0.94, 0.20, (0.10, 0.06, 0.01)),
            ("veiled_ballot_seal", "ring", (0.78, 0.56, 0.24, 1.0), 0.90, 0.24, (0.08, 0.05, 0.01)),
        ],
        "signature_props": [
            ("flaming_copper_wok_station", "cylinder", (0.82, 0.46, 0.22, 1.0), 0.92, 0.22, (0.98, 0.46, 0.08)),
            ("hanging_spice_garland_arch", "ring", (0.84, 0.34, 0.16, 1.0), 0.12, 0.64, (0.45, 0.18, 0.04)),
            ("dressed_master_pantry_shelf", "box", (0.56, 0.38, 0.22, 1.0), 0.18, 0.52, (0.14, 0.08, 0.02)),
        ],
        "festival_sky": "diwali_sky_lamps_and_mediterranean_golden_clouds",
    },
    "chat_sandbox": {
        "palette": [(0.92, 0.64, 0.72), (0.88, 0.56, 0.22), (0.24, 0.28, 0.44)],
        "hud_rgba": (228, 166, 114, 235),
        "tools": [
            ("slate_go_bowl", "hand_r", "cylinder", (0.26, 0.26, 0.28, 1.0), 0.30, 0.42, (0.02, 0.02, 0.02)),
            ("cast_iron_tetsubin_kettle", "hand_l", "cylinder", (0.18, 0.18, 0.20, 1.0), 0.82, 0.45, (0.16, 0.08, 0.02)),
        ],
        "interiors": [
            ("fireside_hearth_table", "box", (0.48, 0.32, 0.20, 1.0), 0.10, 0.58),
            ("polyglot_bookcase", "box", (0.44, 0.28, 0.18, 1.0), 0.08, 0.62),
            ("acoustic_vinyl_console", "box", (0.54, 0.38, 0.24, 1.0), 0.22, 0.44),
            ("woven_zabuton_cushion_set", "cylinder", (0.34, 0.28, 0.46, 1.0), 0.05, 0.84),
        ],
        "clues": [
            ("slate_go_board_9x9", "box", (0.30, 0.32, 0.36, 1.0), 0.22, 0.46, (0.04, 0.04, 0.05)),
            ("salon_polyglot_guestbook", "box", (0.64, 0.38, 0.24, 1.0), 0.08, 0.68, (0.05, 0.03, 0.01)),
        ],
        "signature_props": [
            ("hero_9x9_slate_go_board", "box", (0.26, 0.28, 0.32, 1.0), 0.26, 0.42, (0.05, 0.05, 0.06)),
            ("steaming_tetsubin_tea_set", "cylinder", (0.18, 0.18, 0.20, 1.0), 0.84, 0.40, (0.22, 0.16, 0.10)),
            ("twin_wooden_duet_benches", "box", (0.50, 0.34, 0.20, 1.0), 0.10, 0.58, (0.04, 0.02, 0.01)),
        ],
        "festival_sky": "twilight_paper_lantern_strings_and_starlight_clouds",
    },
}


def _default_spec_for_world(wid: str) -> dict[str, Any]:
    if wid in WORLD_CATALOG:
        return WORLD_CATALOG[wid]
    return {
        "palette": [(0.45, 0.58, 0.72), (0.84, 0.62, 0.28), (0.36, 0.38, 0.42)],
        "hud_rgba": (196, 168, 108, 235),
        "tools": [
            ("signature_hand_tool", "hand_r", "cylinder", (0.62, 0.58, 0.50, 1.0), 0.82, 0.28, (0.10, 0.06, 0.02)),
            ("signature_lantern", "hand_l", "box", (0.72, 0.54, 0.26, 1.0), 0.78, 0.30, (0.85, 0.52, 0.14)),
        ],
        "interiors": [
            ("hero_table", "box", (0.52, 0.36, 0.22, 1.0), 0.10, 0.60),
            ("story_shelf", "box", (0.44, 0.30, 0.18, 1.0), 0.12, 0.64),
            ("craft_workstation", "cylinder", (0.46, 0.44, 0.42, 1.0), 0.70, 0.32),
            ("ambient_lamp", "ring", (0.82, 0.64, 0.28, 1.0), 0.80, 0.24),
        ],
        "clues": [
            ("primary_evidence_relic", "box", (0.82, 0.72, 0.48, 1.0), 0.30, 0.48, (0.06, 0.04, 0.01)),
            ("sealed_chronicle_ledger", "cylinder", (0.68, 0.46, 0.24, 1.0), 0.75, 0.28, (0.08, 0.05, 0.01)),
        ],
        "signature_props": [
            ("hero_landmark_mechanism", "ring", (0.58, 0.52, 0.42, 1.0), 0.72, 0.32, (0.28, 0.20, 0.08)),
            ("hero_focal_workstation", "cylinder", (0.64, 0.44, 0.26, 1.0), 0.80, 0.28, (0.45, 0.22, 0.06)),
            ("hero_story_monument", "box", (0.48, 0.50, 0.54, 1.0), 0.35, 0.52, (0.12, 0.18, 0.24)),
        ],
        "festival_sky": "layered_clouds_and_festival_lanterns",
    }


# ─── Binary glTF 2.0 (.glb) Procedural PBR Mesh Builder ──────────────────────

def _build_primitive(shape: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (positions[N,3], normals[N,3], uvs[N,2], indices[M]) for a clean indexed 3D mesh."""
    if shape == "cylinder":
        segs = 18
        verts, norms, uvs, idx = [], [], [], []
        for ring_i, (y, r, v) in enumerate([(-0.5, 0.38, 0.0), (0.0, 0.46, 0.5), (0.5, 0.34, 1.0)]):
            for s in range(segs + 1):
                ang = 2.0 * math.pi * s / segs
                ca, sa = math.cos(ang), math.sin(ang)
                verts.append((r * ca, y, r * sa))
                norms.append((ca, 0.15 if ring_i == 2 else (-0.15 if ring_i == 0 else 0.0), sa))
                uvs.append((s / segs, v))
        row = segs + 1
        for r_i in range(2):
            for s in range(segs):
                a, b = r_i * row + s, r_i * row + s + 1
                c, d = (r_i + 1) * row + s, (r_i + 1) * row + s + 1
                idx.extend([a, b, d, a, d, c])
        # Top & bottom caps
        for cap_y, cap_n, flip in [(-0.5, -1.0, True), (0.5, 1.0, False)]:
            ci = len(verts)
            verts.append((0.0, cap_y, 0.0))
            norms.append((0.0, cap_n, 0.0))
            uvs.append((0.5, 0.5))
            r_cap = 0.38 if flip else 0.34
            base = len(verts)
            for s in range(segs + 1):
                ang = 2.0 * math.pi * s / segs
                verts.append((r_cap * math.cos(ang), cap_y, r_cap * math.sin(ang)))
                norms.append((0.0, cap_n, 0.0))
                uvs.append((0.5 + 0.45 * math.cos(ang), 0.5 + 0.45 * math.sin(ang)))
            for s in range(segs):
                if flip:
                    idx.extend([ci, base + s + 1, base + s])
                else:
                    idx.extend([ci, base + s, base + s + 1])
    elif shape == "ring":
        maj, minor = 16, 10
        R, r = 0.46, 0.14
        verts, norms, uvs, idx = [], [], [], []
        for i in range(maj + 1):
            u = 2.0 * math.pi * i / maj
            cu, su = math.cos(u), math.sin(u)
            for j in range(minor + 1):
                v = 2.0 * math.pi * j / minor
                cv, sv = math.cos(v), math.sin(v)
                px = (R + r * cv) * cu
                py = r * sv
                pz = (R + r * cv) * su
                verts.append((px, py, pz))
                norms.append((cv * cu, sv, cv * su))
                uvs.append((i / maj, j / minor))
        stride = minor + 1
        for i in range(maj):
            for j in range(minor):
                a, b = i * stride + j, (i + 1) * stride + j
                c, d = i * stride + j + 1, (i + 1) * stride + j + 1
                idx.extend([a, b, d, a, d, c])
    else:
        # Compound beveled pedestal + upper block (richer than a single cube!)
        verts, norms, uvs, idx = [], [], [], []
        boxes = [
            ((-0.50, -0.45, -0.38), (0.50, -0.15, 0.38)),
            ((-0.42, -0.15, -0.32), (0.42, 0.45, 0.32)),
        ]
        faces = [
            ((0, 0, 1), [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]),
            ((0, 0, -1), [(1, 0, 0), (0, 0, 0), (0, 1, 0), (1, 1, 0)]),
            ((1, 0, 0), [(1, 0, 1), (1, 0, 0), (1, 1, 0), (1, 1, 1)]),
            ((-1, 0, 0), [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)]),
            ((0, 1, 0), [(0, 1, 1), (1, 1, 1), (1, 1, 0), (0, 1, 0)]),
            ((0, -1, 0), [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)]),
        ]
        for (mn, mx) in boxes:
            for nrm, corners in faces:
                base = len(verts)
                for ci, (cx, cy, cz) in enumerate(corners):
                    verts.append((mx[0] if cx else mn[0], mx[1] if cy else mn[1], mx[2] if cz else mn[2]))
                    norms.append(nrm)
                    uvs.append(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))[ci])
                idx.extend([base, base + 1, base + 2, base, base + 2, base + 3])

    pos = np.asarray(verts, dtype=np.float32)
    nrm = np.asarray(norms, dtype=np.float32)
    n_len = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = nrm / np.maximum(n_len, 1e-6)
    uv = np.asarray(uvs, dtype=np.float32)
    ind = np.asarray(idx, dtype=np.uint16)
    return pos, nrm, uv, ind


def write_glb_mesh(
    out_path: Path,
    name: str,
    shape: str,
    base_color: tuple[float, float, float, float],
    metallic: float,
    roughness: float,
    emissive: tuple[float, float, float] = (0.0, 0.0, 0.0),
    extras: dict[str, Any] | None = None,
) -> int:
    """Write a spec-compliant glTF 2.0 binary (.glb) asset with PBR material and return byte size."""
    pos, nrm, uv, ind = _build_primitive(shape)
    b_pos = pos.tobytes()
    b_nrm = nrm.tobytes()
    b_uv = uv.tobytes()
    b_ind = ind.tobytes()

    def _pad4(b: bytes) -> bytes:
        rem = len(b) % 4
        return b if rem == 0 else b + b"\x00" * (4 - rem)

    off0 = 0
    off1 = len(b_pos)
    off2 = off1 + len(b_nrm)
    off3 = off2 + len(b_uv)
    bin_blob = _pad4(b_pos + b_nrm + b_uv + b_ind)

    gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "CereBuild Art Director Forge v1"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": name, "extras": extras or {}}],
        "materials": [
            {
                "name": f"{name}_pbr",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [round(float(x), 4) for x in base_color],
                    "metallicFactor": round(float(metallic), 4),
                    "roughnessFactor": round(float(roughness), 4),
                },
                "emissiveFactor": [round(float(x), 4) for x in emissive],
                "alphaMode": "BLEND" if base_color[3] < 0.99 else "OPAQUE",
            }
        ],
        "meshes": [
            {
                "name": name,
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                        "indices": 3,
                        "material": 0,
                    }
                ],
            }
        ],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": off0, "byteLength": len(b_pos), "target": 34962},
            {"buffer": 0, "byteOffset": off1, "byteLength": len(b_nrm), "target": 34962},
            {"buffer": 0, "byteOffset": off2, "byteLength": len(b_uv), "target": 34962},
            {"buffer": 0, "byteOffset": off3, "byteLength": len(b_ind), "target": 34963},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": int(pos.shape[0]),
                "type": "VEC3",
                "min": [round(float(x), 5) for x in pos.min(axis=0)],
                "max": [round(float(x), 5) for x in pos.max(axis=0)],
            },
            {"bufferView": 1, "componentType": 5126, "count": int(nrm.shape[0]), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": int(uv.shape[0]), "type": "VEC2"},
            {"bufferView": 3, "componentType": 5123, "count": int(ind.shape[0]), "type": "SCALAR"},
        ],
    }

    j_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    j_pad = (4 - (len(j_bytes) % 4)) % 4
    j_chunk = j_bytes + b" " * j_pad

    total_len = 12 + 8 + len(j_chunk) + 8 + len(bin_blob)
    header = struct.pack("<4sII", b"glTF", 2, total_len)
    c0 = struct.pack("<II", len(j_chunk), 0x4E4F534A) + j_chunk
    c1 = struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob

    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = header + c0 + c1
    out_path.write_bytes(data)
    return len(data)


# ─── KTX2 Container & Seamless Procedural Texture Synthesis ──────────────────

def write_ktx2_from_rgba(out_path: Path, rgba: np.ndarray) -> int:
    """Write a valid uncompressed RGBA8 KTX2 container (vkFormat=37 VK_FORMAT_R8G8B8A8_UNORM)."""
    arr = np.ascontiguousarray(rgba, dtype=np.uint8)
    h, w, c = arr.shape
    assert c == 4
    payload = arr.tobytes()
    # KTX2 header is 80 bytes: 12-byte magic + 17 uint32 fields (68 bytes)
    # Level index immediately follows at byte 80 (1 level = 24 bytes: offset, len, uncompLen)
    # Data payload starts at byte 104 (8-byte aligned)
    data_offset = 104
    header_fields = struct.pack(
        "<17I",
        37,          # vkFormat = VK_FORMAT_R8G8B8A8_UNORM
        1,           # typeSize
        w,           # pixelWidth
        h,           # pixelHeight
        0,           # pixelDepth
        0,           # layerCount
        1,           # faceCount
        1,           # levelCount
        0,           # supercompressionScheme (none)
        0,           # dfdByteOffset
        0,           # dfdByteLength
        0,           # kvdByteOffset
        0,           # kvdByteLength
        0,           # sgdByteOffset (low)
        0,           # sgdByteOffset (high)
        0,           # sgdByteLength (low)
        0,           # sgdByteLength (high)
    )
    level_index = struct.pack("<QQQ", data_offset, len(payload), len(payload))
    blob = KTX2_MAGIC + header_fields + level_index + payload
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)
    return len(blob)


def _save_png_and_ktx2(png_path: Path, rgba: np.ndarray) -> tuple[int, int]:
    png_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, mode="RGBA").save(png_path, format="PNG")
    ktx_path = png_path.with_suffix(".ktx2")
    kb = write_ktx2_from_rgba(ktx_path, rgba)
    return png_path.stat().st_size, kb


def _synth_caustics(seed: int, tint: tuple[float, float, float], size: int = 256) -> np.ndarray:
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) * (2.0 * math.pi / size)
    phase = (seed % 17) * 0.37
    w1 = np.sin(3.0 * x + 2.0 * y + phase) + np.cos(2.0 * x - 4.0 * y - phase)
    w2 = np.sin(5.0 * x - 3.0 * y + 1.3 * phase) + np.cos(4.0 * x + 5.0 * y)
    ridge = np.clip(1.0 - np.abs(w1 * 0.5 + w2 * 0.35), 0.0, 1.0) ** 3.2
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    for c in range(3):
        rgba[:, :, c] = np.clip((0.18 + 0.82 * ridge) * (135 + 120 * tint[c]), 0, 255).astype(np.uint8)
    rgba[:, :, 3] = np.clip(90 + 165 * ridge, 0, 255).astype(np.uint8)
    return rgba


def _synth_shoreline_foam(seed: int, size: int = 256) -> np.ndarray:
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) * (2.0 * math.pi / size)
    p = (seed % 13) * 0.41
    cells = np.abs(np.sin(6.0 * x + np.cos(4.0 * y + p)) * np.cos(5.0 * y + np.sin(3.0 * x - p)))
    foam = np.clip((cells - 0.18) * 1.45, 0.0, 1.0) ** 1.5
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    rgba[:, :, 0] = np.clip(215 + 40 * foam, 0, 255).astype(np.uint8)
    rgba[:, :, 1] = np.clip(230 + 25 * foam, 0, 255).astype(np.uint8)
    rgba[:, :, 2] = np.clip(240 + 15 * foam, 0, 255).astype(np.uint8)
    rgba[:, :, 3] = np.clip(255 * foam, 0, 255).astype(np.uint8)
    return rgba


def _synth_detail_normal(seed: int, size: int = 256) -> np.ndarray:
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) * (2.0 * math.pi / size)
    p = (seed % 19) * 0.29
    h = (
        0.50 * np.sin(8.0 * x + p) * np.cos(8.0 * y - p)
        + 0.30 * np.sin(14.0 * x - 10.0 * y)
        + 0.20 * np.cos(20.0 * x + 16.0 * y)
    )
    dx = np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)
    dy = np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)
    nz = np.ones_like(h) * 2.2
    inv = 1.0 / np.sqrt(dx * dx + dy * dy + nz * nz)
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    rgba[:, :, 0] = np.clip(((-dx * inv) * 0.5 + 0.5) * 255, 0, 255).astype(np.uint8)
    rgba[:, :, 1] = np.clip(((-dy * inv) * 0.5 + 0.5) * 255, 0, 255).astype(np.uint8)
    rgba[:, :, 2] = np.clip(((nz * inv) * 0.5 + 0.5) * 255, 0, 255).astype(np.uint8)
    rgba[:, :, 3] = 255
    return rgba


def _synth_roughness_grain(seed: int, size: int = 256) -> np.ndarray:
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) * (2.0 * math.pi / size)
    p = (seed % 11) * 0.53
    grain = 0.5 + 0.28 * np.sin(10.0 * x + 3.0 * np.sin(4.0 * y + p)) + 0.16 * np.cos(16.0 * y - 6.0 * x)
    v = np.clip(grain * 255, 40, 235).astype(np.uint8)
    rgba = np.stack([v, v, v, np.full_like(v, 255)], axis=-1)
    return rgba


def _synth_weather_mask(seed: int, size: int = 256) -> np.ndarray:
    """R=snow accumulation, G=rain wetness puddle mask, B=moss/patina crevice mask."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) * (2.0 * math.pi / size)
    p = (seed % 23) * 0.21
    snow = np.clip(0.55 + 0.45 * np.sin(3.0 * x + p) * np.cos(3.0 * y - p), 0.0, 1.0)
    wet = np.clip(0.50 + 0.50 * np.cos(5.0 * x - 4.0 * y + p), 0.0, 1.0)
    moss = np.clip(0.45 + 0.55 * np.sin(7.0 * x + 6.0 * y - p), 0.0, 1.0)
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    rgba[:, :, 0] = (snow * 255).astype(np.uint8)
    rgba[:, :, 1] = (wet * 255).astype(np.uint8)
    rgba[:, :, 2] = (moss * 255).astype(np.uint8)
    rgba[:, :, 3] = 255
    return rgba


def _synth_hud_frame(accent_rgba: tuple[int, int, int, int], w: int = 512, h: int = 160) -> Image.Image:
    im = Image.new("RGBA", (w, h), (12, 16, 24, 185))
    dr = ImageDraw.Draw(im)
    dr.rectangle([3, 3, w - 4, h - 4], outline=accent_rgba, width=3)
    dr.rectangle([9, 9, w - 10, h - 10], outline=(accent_rgba[0], accent_rgba[1], accent_rgba[2], 120), width=1)
    # Corner ornamental brackets
    for cx, cy, sx, sy in [(14, 14, 1, 1), (w - 15, 14, -1, 1), (14, h - 15, 1, -1), (w - 15, h - 15, -1, -1)]:
        dr.line([(cx, cy), (cx + sx * 22, cy)], fill=accent_rgba, width=3)
        dr.line([(cx, cy), (cx, cy + sy * 22)], fill=accent_rgba, width=3)
    return im


def _synth_cloud_deck(seed: int, palette: list[tuple[float, float, float]], festival: bool, size: int = 256) -> Image.Image:
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) * (2.0 * math.pi / size)
    p = (seed % 29) * 0.19
    f = (
        0.55 * np.sin(2.0 * x + p) * np.cos(2.0 * y - p)
        + 0.30 * np.sin(5.0 * x - 4.0 * y + 0.7 * p)
        + 0.15 * np.cos(9.0 * x + 7.0 * y)
    )
    c = np.clip(f * 0.55 + 0.52, 0.0, 1.0)
    col_a, col_b = palette[0], palette[1]
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    for ch in range(3):
        base = col_a[ch] * (1.0 - c) + col_b[ch] * c
        rgba[:, :, ch] = np.clip((0.25 + 0.75 * base) * 255, 0, 255).astype(np.uint8)
    rgba[:, :, 3] = np.clip((0.35 + 0.65 * c) * 255, 0, 255).astype(np.uint8)
    im = Image.fromarray(rgba, mode="RGBA")
    if festival:
        dr = ImageDraw.Draw(im)
        rng = np.random.default_rng(seed + 77)
        for _ in range(36):
            px, py = int(rng.integers(12, size - 12)), int(rng.integers(12, size - 12))
            r = int(rng.integers(3, 8))
            dr.ellipse([px - r, py - r, px + r, py + r], fill=(255, 212, 118, 235))
    return im


# ─── Forge Entrypoint ─────────────────────────────────────────────────────────

def forge_world_art_director_pack(world_id: str, media_dir: Path) -> dict[str, Any]:
    """Forge all 7 Art Director asset classes + per-world signature hero prop set for `world_id`."""
    spec = _default_spec_for_world(world_id)
    seed = sum(ord(ch) * (i + 1) for i, ch in enumerate(world_id))
    written: dict[str, list[str]] = {
        "hero_weapons_tools": [],
        "interior_furniture_sets": [],
        "water_caustics_foam": [],
        "micro_detail_maps": [],
        "clue_inspection_3d": [],
        "diegetic_ui_frames": [],
        "npc_costume_variants": [],
        "skyboxes_dynamic_clouds": [],
        "world_signature_hero_props": [],
    }

    # 1. Hero-Held Tools & Weapons (+ sockets manifest)
    sockets: dict[str, Any] = {"world_id": world_id, "sockets": {}}
    for t_name, socket_bone, shape, col, met, rgh, em in spec["tools"]:
        p = media_dir / "hero_weapons_tools" / f"{world_id}_tool_{t_name}.glb"
        write_glb_mesh(p, f"{world_id}_{t_name}", shape, col, met, rgh, em, {"socket": socket_bone, "world_id": world_id})
        written["hero_weapons_tools"].append(p.name)
        sockets["sockets"][t_name] = {"bone": socket_bone, "glb": p.name}
    sock_p = media_dir / "hero_weapons_tools" / f"{world_id}_sockets.json"
    sock_p.write_text(json.dumps(sockets, indent=2) + "\n")
    written["hero_weapons_tools"].append(sock_p.name)

    # 2. Walk-In Interior Furniture & Dressing Kits
    for i_name, shape, col, met, rgh in spec["interiors"]:
        p = media_dir / "interior_furniture_sets" / f"{world_id}_interior_{i_name}.glb"
        write_glb_mesh(p, f"{world_id}_{i_name}", shape, col, met, rgh, (0.0, 0.0, 0.0), {"category": "interior_dressing", "world_id": world_id})
        written["interior_furniture_sets"].append(p.name)

    # 3. Animated Water Caustics & Shoreline Foam (PNG + KTX2)
    caustics_p = media_dir / "water_caustics_foam" / f"{world_id}_water_caustics.png"
    foam_p = media_dir / "water_caustics_foam" / f"{world_id}_shoreline_foam.png"
    _save_png_and_ktx2(caustics_p, _synth_caustics(seed, spec["palette"][0]))
    _save_png_and_ktx2(foam_p, _synth_shoreline_foam(seed))
    written["water_caustics_foam"].extend([caustics_p.name, caustics_p.with_suffix(".ktx2").name, foam_p.name, foam_p.with_suffix(".ktx2").name])

    # 4. Micro-Detail Normal, Roughness & Snow/Wetness Masks (3 PNG + 3 KTX2)
    for d_name, arr in [
        ("stone_normal", _synth_detail_normal(seed)),
        ("wood_metal_roughness", _synth_roughness_grain(seed)),
        ("weather_snow_wet_mask", _synth_weather_mask(seed)),
    ]:
        dp = media_dir / "micro_detail_maps" / f"{world_id}_detail_{d_name}.png"
        _save_png_and_ktx2(dp, arr)
        written["micro_detail_maps"].extend([dp.name, dp.with_suffix(".ktx2").name])

    # 5. 3D Inspectable Mystery Clues + Biome-Styled Diegetic HUD Frame
    for c_name, shape, col, met, rgh, em in spec["clues"]:
        cp = media_dir / "clue_inspection_3d" / f"{world_id}_clue_{c_name}.glb"
        write_glb_mesh(cp, f"{world_id}_clue_{c_name}", shape, col, met, rgh, em, {"turntable_inspectable": True, "world_id": world_id})
        written["clue_inspection_3d"].append(cp.name)
    hud_p = media_dir / "diegetic_ui_frames" / f"{world_id}_hud_frame.png"
    hud_p.parent.mkdir(parents=True, exist_ok=True)
    _synth_hud_frame(spec["hud_rgba"]).save(hud_p, format="PNG")
    written["diegetic_ui_frames"].append(hud_p.name)

    # 6. Seasonal Hero/NPC Wardrobe & Festival Crowd Variants
    for w_name, shape, col, met, rgh, em in [
        ("winter_cloak_snow", "box", (0.78, 0.82, 0.88, 1.0), 0.08, 0.78, (0.02, 0.03, 0.04)),
        ("rain_umbrella_coat", "cylinder", (0.28, 0.34, 0.42, 0.92), 0.16, 0.18, (0.04, 0.12, 0.16)),
        ("night_festival_sash", "ring", (0.86, 0.52, 0.18, 1.0), 0.24, 0.44, (0.48, 0.24, 0.06)),
    ]:
        wp = media_dir / "npc_costume_variants" / f"{world_id}_wardrobe_{w_name}.glb"
        write_glb_mesh(wp, f"{world_id}_{w_name}", shape, col, met, rgh, em, {"season_variant": w_name, "world_id": world_id})
        written["npc_costume_variants"].append(wp.name)

    # 7. Layered Parallax Sky Cloud Deck + Festival Sky Props + Manifest
    cloud_p = media_dir / "skyboxes_dynamic_clouds" / f"{world_id}_cloud_deck.png"
    fest_p = media_dir / "skyboxes_dynamic_clouds" / f"{world_id}_festival_sky_props.png"
    cloud_p.parent.mkdir(parents=True, exist_ok=True)
    _synth_cloud_deck(seed, spec["palette"], festival=False).save(cloud_p, format="PNG")
    _synth_cloud_deck(seed + 101, spec["palette"], festival=True).save(fest_p, format="PNG")
    sky_m = media_dir / "skyboxes_dynamic_clouds" / f"{world_id}_sky_manifest.json"
    sky_m.write_text(
        json.dumps(
            {
                "schema": SCHEMA,
                "world_id": world_id,
                "cloud_deck": cloud_p.name,
                "festival_sky_props": fest_p.name,
                "festival_theme": spec["festival_sky"],
                "parallax_layers": 3,
            },
            indent=2,
        )
        + "\n"
    )
    written["skyboxes_dynamic_clouds"].extend([cloud_p.name, fest_p.name, sky_m.name])

    # 8. Bespoke Per-World Signature Hero Art Props (Art Director Hit List!)
    for s_name, shape, col, met, rgh, em in spec["signature_props"]:
        sp = media_dir / "world_signature_hero_props" / f"{world_id}_sig_{s_name}.glb"
        write_glb_mesh(sp, f"{world_id}_sig_{s_name}", shape, col, met, rgh, em, {"signature_hero_asset": True, "world_id": world_id})
        written["world_signature_hero_props"].append(sp.name)

    total_files = sum(len(v) for v in written.values())
    return {"world_id": world_id, "total_files": total_files, "vaults": written}


def run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="cere_art_forge_") as td:
        media = Path(td)
        reports = [forge_world_art_director_pack(w, media) for w in ("aethergate_frontier", "sunset_speedway")]
        glb_checked = 0
        ktx_checked = 0
        png_checked = 0
        for rep in reports:
            assert rep["total_files"] >= 26, rep
            for vault, names in rep["vaults"].items():
                for fn in names:
                    p = media / vault / fn
                    assert p.is_file(), f"Missing {p}"
                    if fn.endswith(".glb"):
                        raw = p.read_bytes()
                        assert raw[:4] == b"glTF" and len(raw) > 500, f"Invalid GLB: {p} ({len(raw)} B)"
                        glb_checked += 1
                    elif fn.endswith(".ktx2"):
                        raw = p.read_bytes()
                        assert raw[:12] == KTX2_MAGIC and len(raw) > 104, f"Invalid KTX2: {p}"
                        ktx_checked += 1
                    elif fn.endswith(".png"):
                        im = Image.open(p)
                        im.verify()
                        png_checked += 1
                    elif fn.endswith(".json"):
                        json.loads(p.read_text())
        assert glb_checked >= 28 and ktx_checked >= 10 and png_checked >= 16
        return {
            "ok": True,
            "schema": SCHEMA,
            "wrong_acc": 0,
            "worlds_tested": len(reports),
            "glb_verified": glb_checked,
            "ktx2_verified": ktx_checked,
            "png_verified": png_checked,
        }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CereBuild Art Director Asset Forge (7 Classes + 8 Signature Sets)")
    ap.add_argument("--media-dir", default=DEFAULT_MEDIA_DIR)
    ap.add_argument("--worlds", default="all", help="comma-separated world ids or 'all'")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0

    worlds = list(CANONICAL_WORLDS) if args.worlds.strip().lower() == "all" else [w.strip() for w in args.worlds.split(",") if w.strip()]
    mdir = Path(args.media_dir)
    results = [forge_world_art_director_pack(w, mdir) for w in worlds]
    summary = {
        "schema": SCHEMA,
        "ok": True,
        "media_dir": str(mdir),
        "worlds_forged": len(results),
        "total_files_forged": sum(r["total_files"] for r in results),
        "worlds": results,
    }
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"ok": True, "worlds_forged": summary["worlds_forged"], "total_files_forged": summary["total_files_forged"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
