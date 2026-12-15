#!/usr/bin/env python3
"""CereWorld Layer-4 AAA Engine, Traversal, Interiors, Dungeons, Workshop & WebGPU Streaming (WorldBench v4.0 Gates 44 & 45 / Dims 61 & 62).

Implements all 6 Layer-4 AAA systems backed by thread-safe SQLite (explicit con.close() via
contextlib.closing under a reentrant lock) across ALL 8 CereWorlds:
  1. Biome-Signature 3D Traversal (get_traversal_spec): unique signature mechanics per world
     (cyber_grapple_hook + wall_run in neon_harbor, cedar_kite_glide in zen_sanctuary,
     crypt_swim_dive in sunken_catacombs, spectral_double_jump in aethergate_frontier,
     nitro_ramp_boost in sunset_speedway, etc.) with stamina_cost, max_speed_mps,
     gravity_scale, cooldown_ms, hotkey.
  2. Seamless Walk-In Building Interiors (get_seamless_interiors): named furnished interiors
     per world with zero_loading_screen=True, door_trigger_aabb, indoor_reverb_wet,
     indoor_lighting_exposure.
  3. Instanced Multi-Room Co-Op Dungeons, Raids & Boss Rush Pantheon (list_dungeons,
     create_dungeon_instance, advance_dungeon_room, submit_pantheon_run, get_boss_rush_pantheon):
     1-4 player private 3-room instances (puzzle_gate, mid_boss, raid_boss) plus an 8-boss
     Lv.50-100 Pantheon leaderboard.
  4. Live 3D Vehicle Livery & Weapon Customization Workshop (get_workshop_catalog,
     get_player_customization, save_customization): PBR paint_hex, finish
     (metallic/matte/pearlescent/clearcoat), metalness, roughness, decal_id, aero_wing,
     weapon_hilt, blade_emissive_hex — validated & persisted.
  5. Community World-State Mutations (get_world_mutations, contribute_world_mutation):
     persistent community goals per world that unlock permanent 3D map shifts (flowing
     aqueduct water, lit harbor streetlamps, smokeless zen sky, ...) with concrete
     3d_scene_mutations params.
  6. IndexedDB/CacheStorage Asset Cache (<400ms Reload) + WebGPU Renderer Path
     (get_engine_streaming_spec): cache_version, target_reload_ms=350, webgpu_opt_in=True,
     webgl2_fallback=True, cached_asset_tiers=['meshopt_glb', 'ktx2', 'opus', 'avif'].

WorldBench v4.0 Gates:
  - Gate 44 (Dim 61 — Biome Traversal, Seamless Interiors, Instanced Dungeons/Pantheon)
  - Gate 45 (Dim 62 — Livery/Weapon Workshop, Community Mutations, WebGPU/IndexedDB Streaming)
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import os
import re
import sqlite3
import tempfile
import threading
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCHEMA = "cereworld.aaa_layer4_traversal_engine.v1"
GATE44_SCHEMA = "cereworld.gate44_aaa_layer4_traversal_dungeons.v40"
GATE45_SCHEMA = "cereworld.gate45_aaa_layer4_workshop_mutations_streaming.v40"

ALL_WORLDS: Tuple[str, ...] = (
    "aethergate_frontier",
    "neon_harbor",
    "zen_sanctuary",
    "sunset_speedway",
    "sunken_catacombs",
    "taste_arena",
    "founders_campus",
    "chat_sandbox",
)

DEFAULT_DB_PATH = Path("/var/lib/axon-forge/telemetry/cereworld_aaa_layer4.sqlite3")
DEFAULT_GATE44_OUT = Path("/var/lib/axon-forge/benchmarks/gameworldbench/worldbench_gate44_layer4_traversal_dungeons.json")
DEFAULT_GATE45_OUT = Path("/var/lib/axon-forge/benchmarks/gameworldbench/worldbench_gate45_layer4_workshop_mutations_streaming.json")

FORBIDDEN_PATHS = (
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
)


def assert_safe_target(path: Path | str) -> Path:
    p = Path(path).resolve()
    s = str(p)
    for bad in FORBIDDEN_PATHS:
        if bad in s:
            raise ValueError(f"Refusing to touch protected baseline path: {s}")
    return p


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    p = assert_safe_target(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(p)


def _clean_id(val: str, default: str = "guest", max_len: int = 48) -> str:
    s = str(val or "").strip().lstrip("@")
    safe = "".join(ch for ch in s if ch.isalnum() or ch in ("_", "-", "."))[:max_len]
    return safe or default


def _clean_text(val: str, max_len: int = 200) -> str:
    return html.escape(str(val or "").strip()[:max_len], quote=True)


def _hex_ok(val: str) -> bool:
    return bool(re.fullmatch(r"#(?:[0-9a-fA-F]{6}|[0-9a-fA-F]{8})", str(val or "")))


# ---------------------------------------------------------------------------
# 1. Biome-Signature 3D Traversal (unique signature mechanics per world)
# ---------------------------------------------------------------------------

TRAVERSAL_SPECS: Dict[str, Dict[str, Any]] = {
    "aethergate_frontier": {
        "signature": "spectral_double_jump",
        "mechanics": [
            {"id": "spectral_double_jump", "name": "Spectral Aether Double Jump", "hotkey": "SPACE", "stamina_cost": 18.0, "cooldown_ms": 900},
            {"id": "rift_blink_dash", "name": "Rift Blink Dash", "hotkey": "SHIFT", "stamina_cost": 24.0, "cooldown_ms": 2400},
            {"id": "cliff_skyroll", "name": "Cliff-Skyroll Mantle", "hotkey": "E", "stamina_cost": 12.0, "cooldown_ms": 1500},
        ],
        "max_speed_mps": 14.5,
        "gravity_scale": 0.82,
        "cooldown_ms": 900,
        "stamina_cost": 18.0,
        "hotkey": "SPACE",
        "aether_glide_enabled": True,
        "cliff_mantle_height_m": 2.6,
        "spectral_trail_hex": "#8b5cf6",
    },
    "neon_harbor": {
        "signature": "cyber_grapple_hook",
        "mechanics": [
            {"id": "cyber_grapple_hook", "name": "Cyber Grapple Hook", "hotkey": "Q", "stamina_cost": 14.0, "cooldown_ms": 1100},
            {"id": "wall_run", "name": "Neon Wall-Run", "hotkey": "SPACE", "stamina_cost": 20.0, "cooldown_ms": 1400},
            {"id": "skybridge_zipline", "name": "Skybridge Zipline Snap", "hotkey": "E", "stamina_cost": 10.0, "cooldown_ms": 1800},
        ],
        "max_speed_mps": 19.0,
        "gravity_scale": 0.88,
        "cooldown_ms": 1100,
        "stamina_cost": 14.0,
        "hotkey": "Q",
        "grapple_range_m": 48.0,
        "wall_run_stamina_drain_per_s": 9.0,
        "grapple_cable_hex": "#22d3ee",
    },
    "zen_sanctuary": {
        "signature": "cedar_kite_glide",
        "mechanics": [
            {"id": "cedar_kite_glide", "name": "Cedar-Kite Glide", "hotkey": "G", "stamina_cost": 8.0, "cooldown_ms": 700},
            {"id": "guiding_wind", "name": "Guiding Wind Uplift", "hotkey": "SPACE", "stamina_cost": 6.0, "cooldown_ms": 1200},
            {"id": "lotus_pond_hopper", "name": "Lotus Koi Pond Hopper", "hotkey": "E", "stamina_cost": 10.0, "cooldown_ms": 1000},
        ],
        "max_speed_mps": 11.0,
        "gravity_scale": 0.62,
        "cooldown_ms": 700,
        "stamina_cost": 8.0,
        "hotkey": "G",
        "thermal_lift_mps": 2.4,
        "glide_lift_multiplier": 1.4,
        "kite_sail_hex": "#f472b6",
    },
    "sunset_speedway": {
        "signature": "nitro_ramp_boost",
        "mechanics": [
            {"id": "nitro_ramp_boost", "name": "Nitro Ramp Boost Chain", "hotkey": "L2", "stamina_cost": 26.0, "cooldown_ms": 3000},
            {"id": "drift_charge", "name": "Drift-Charge Slipstream", "hotkey": "R1", "stamina_cost": 12.0, "cooldown_ms": 900},
            {"id": "canyon_wall_ride", "name": "Canyon Wall Ride", "hotkey": "SPACE", "stamina_cost": 18.0, "cooldown_ms": 2000},
        ],
        "max_speed_mps": 42.0,
        "gravity_scale": 0.95,
        "cooldown_ms": 3000,
        "stamina_cost": 26.0,
        "hotkey": "L2",
        "boost_multiplier": 1.65,
        "ramp_launch_speed_mps": 34.0,
        "nitro_flame_hex": "#fb923c",
    },
    "sunken_catacombs": {
        "signature": "crypt_swim_dive",
        "mechanics": [
            {"id": "crypt_swim_dive", "name": "Crypt Swim & Duck Dive", "hotkey": "C", "stamina_cost": 22.0, "cooldown_ms": 1300},
            {"id": "lantern_torch_throw", "name": "Lantern Torch Throw", "hotkey": "G", "stamina_cost": 8.0, "cooldown_ms": 2200},
            {"id": "vault_current_ride", "name": "Vault Current Ride", "hotkey": "SHIFT", "stamina_cost": 16.0, "cooldown_ms": 1900},
        ],
        "max_speed_mps": 8.5,
        "gravity_scale": 0.78,
        "cooldown_ms": 1300,
        "stamina_cost": 22.0,
        "hotkey": "C",
        "oxygen_s": 95.0,
        "dive_depth_max_m": 24.0,
        "lantern_glow_hex": "#fbbf24",
    },
    "taste_arena": {
        "signature": "tempo_bounce_pads",
        "mechanics": [
            {"id": "tempo_bounce_pads", "name": "Tempo Bounce Pads", "hotkey": "SPACE", "stamina_cost": 12.0, "cooldown_ms": 800},
            {"id": "beat_slide", "name": "Beat-Slide Rail Grind", "hotkey": "R1", "stamina_cost": 10.0, "cooldown_ms": 950},
            {"id": "conductor_dash", "name": "Conductor Baton Dash", "hotkey": "SHIFT", "stamina_cost": 18.0, "cooldown_ms": 1600},
        ],
        "max_speed_mps": 16.0,
        "gravity_scale": 0.9,
        "cooldown_ms": 800,
        "stamina_cost": 12.0,
        "hotkey": "SPACE",
        "bounce_impulse_mps": 9.5,
        "beat_sync_tolerance_ms": 60,
        "pad_glow_hex": "#e879f9",
    },
    "founders_campus": {
        "signature": "hoverboard_flow",
        "mechanics": [
            {"id": "hoverboard_flow", "name": "Hoverboard Campus Flow", "hotkey": "Q", "stamina_cost": 10.0, "cooldown_ms": 850},
            {"id": "rail_grind", "name": "Lab Rail Grind", "hotkey": "R1", "stamina_cost": 12.0, "cooldown_ms": 1100},
            {"id": "rooftop_leap", "name": "Rooftop Lecture-Hall Leap", "hotkey": "SPACE", "stamina_cost": 16.0, "cooldown_ms": 1700},
        ],
        "max_speed_mps": 17.5,
        "gravity_scale": 0.86,
        "cooldown_ms": 850,
        "stamina_cost": 10.0,
        "hotkey": "Q",
        "hoverboard_top_speed_mps": 18.0,
        "trick_window_ms": 260,
        "deck_led_hex": "#34d399",
    },
    "chat_sandbox": {
        "signature": "fireside_fly_carpet",
        "mechanics": [
            {"id": "fireside_fly_carpet", "name": "Fireside Fly-Carpet Drift", "hotkey": "G", "stamina_cost": 6.0, "cooldown_ms": 600},
            {"id": "ember_hop", "name": "Ember Hearth Hop", "hotkey": "SPACE", "stamina_cost": 8.0, "cooldown_ms": 900},
            {"id": "story_rail_ride", "name": "Storyline Rail Ride", "hotkey": "E", "stamina_cost": 10.0, "cooldown_ms": 1200},
        ],
        "max_speed_mps": 12.0,
        "gravity_scale": 0.7,
        "cooldown_ms": 600,
        "stamina_cost": 6.0,
        "hotkey": "G",
        "carpet_hover_height_m": 1.2,
        "story_rail_radius_m": 30.0,
        "carpet_weave_hex": "#f59e0b",
    },
}


def get_traversal_spec(world_id: str) -> Dict[str, Any]:
    wid = world_id if world_id in TRAVERSAL_SPECS else "aethergate_frontier"
    spec = dict(TRAVERSAL_SPECS[wid])
    spec["world_id"] = wid
    return spec


# ---------------------------------------------------------------------------
# 2. Seamless Walk-In Building Interiors (zero loading screens)
# ---------------------------------------------------------------------------

INTERIOR_SPECS: Dict[str, Dict[str, Any]] = {
    wid: {
        "interiors": [
            {
                "interior_id": f"int_{wid}_sanctum",
                "name": name,
                "furniture": furniture,
                "door_trigger_aabb": {"min": [-1.6, 0.0, -1.6], "max": [1.6, 2.4, 1.6]},
                "indoor_reverb_wet": wet,
                "indoor_lighting_exposure": exposure,
            }
            for name, furniture, wet, exposure in per_world
        ],
        "zero_loading_screen": True,
        "streaming_hysteresis_m": 3.0,
        "prewarm_radius_m": 22.0,
    }
    for wid, per_world in {
        "aethergate_frontier": [
            ("Obsidian Archive Hall", ["rune_table", "war_rack", "hearth_fire"], 0.55, 1.15),
            ("Skybridge Observatory", ["orrery", "star_map_table", "brass_scope"], 0.7, 1.0),
        ],
        "neon_harbor": [
            ("Kuro Ramen Stall", ["ramen_bar", "stool_row", "neon_menu_board"], 0.35, 1.3),
            ("Brolly Clinic Atrium", ["triage_desk", "holo_vitals", "med_cabinet"], 0.25, 1.2),
        ],
        "zen_sanctuary": [
            ("Pagoda Tea Chamber", ["tea_table", "shoji_screen", "koto_stand"], 0.6, 1.05),
            ("Koi Pavilion", ["lotus_pond_rim", "lantern_rail", "rest_cushion"], 0.5, 1.1),
        ],
        "sunset_speedway": [
            ("Copper Canyon Pit Garage", ["lift_rack", "tool_wall", "nitro_recharge"], 0.3, 1.25),
            ("Sunset Grandstand Lounge", ["broadcast_booth", "fan_seats", "trophy_shelf"], 0.45, 1.15),
        ],
        "sunken_catacombs": [
            ("Epitaph Crypt Vestibule", ["brazier_stand", "relic_rack", "torch_sconce"], 0.8, 0.9),
            ("Vault Archive of Names", ["name_stele", "ledger_desk", "seal_chest"], 0.85, 0.85),
        ],
        "taste_arena": [
            ("Curator's Tuning Studio", ["pedestal_three", "acoustic_panels", "bronze_calf"], 0.4, 1.2),
            ("Blind-Ear Duel Hall", ["duel_podium", "audience_ring", "laurel_case"], 0.55, 1.1),
        ],
        "founders_campus": [
            ("Mentor Pod B", ["pitch_screen", "whiteboard_wall", "seed_deck_desk"], 0.3, 1.25),
            ("Waterfront Demo Hall", ["stage_riser", "audience_rows", "projector_rig"], 0.65, 1.1),
        ],
        "chat_sandbox": [
            ("Fireside Parlor", ["hearth_fire", "bookshelf", "tea_kettle"], 0.5, 1.15),
            ("Babel-Fish Booth", ["voice_booth", "language_board", "comfy_bench"], 0.35, 1.2),
        ],
    }.items()
}


def get_seamless_interiors(world_id: str) -> Dict[str, Any]:
    wid = world_id if world_id in INTERIOR_SPECS else "aethergate_frontier"
    out = dict(INTERIOR_SPECS[wid])
    out["world_id"] = wid
    return out
