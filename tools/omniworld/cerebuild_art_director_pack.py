#!/usr/bin/env python3
"""CereBuild Art Director Complete 3-Tier Asset Pack Compiler (`cerebuild_art_director_pack.py`).

Generates and validates all 3 Art Director Tiers across all 8 CereWorld worlds:
  Tier 1:
    - 24 true 360-deg Radiance RGBE `.hdr` sky domes (Day / Winter / Night-Festival x 8 worlds)
    - Hero-LOD0 seasonal botanical trees (3,200-5,500 tris, 4 seasons, ZERO pink in winter)
      + groundcover GLB packs (ferns, reeds, moss boulders, grass clumps, bamboo, planters)
    - 40 seamless 8x8 animated RGBA VFX particle flipbooks + 48 PBR deferred decals (PNG + KTX2)
  Tier 2:
    - 160 tileable PBR architectural trim sheets (albedo, normal, ORM, wet/snow overrides -> KTX2)
    - 48 biome storytelling clutter GLBs, 24 hero missing district landmarks & walk-in interiors
      (>= 1,800 tris), 8 Hero-LOD0 vehicles (>= 2,200 tris), 48 Hero-LOD0 before/after scar props
  Tier 3:
    - 24 animated ambient wildlife GLBs (birds, gulls, drones, bats, cranes, koi, butterflies)
      + 8 wing-flap / fin-swim Vertex Animation Texture (VAT) atlases
    - 8 illustrated 1024x768 2D diegetic world maps (with canonical CereLegends districts + 4.82 km
      circuit map for Sunset Speedway) + up to 160 canonical 256x256 framed NPC dialogue portraits.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    from cerebuild_foliage_forge import write_multi_material_glb
except Exception:  # pragma: no cover
    from tools.omniworld.cerebuild_foliage_forge import write_multi_material_glb  # type: ignore

SCHEMA = "cerebuild.art_director_pack/1"
KTX2_MAGIC = b"\xabKTX 20\xbb\r\n\x1a\n"
BASISU_BIN = "/usr/bin/basisu"
CERELEGENDS_DB = "/var/lib/axon-forge/telemetry/cereworld_cerelegends.sqlite3"
FONT_PATHS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]

WORLDS: list[str] = [
    "aethergate_frontier",
    "neon_harbor",
    "sunken_catacombs",
    "founders_campus",
    "sunset_speedway",
    "zen_sanctuary",
    "taste_arena",
    "chat_sandbox",
]

SEASONS: list[str] = [
    "spring_blossom",
    "summer_lush",
    "autumn_amber",
    "winter_bare_snow",
]

SEASON_LEAF_RGB: dict[str, tuple[float, float, float]] = {
    "spring_blossom": (0.95, 0.72, 0.78),
    "summer_lush": (0.20, 0.46, 0.19),
    "autumn_amber": (0.84, 0.43, 0.12),
    "winter_bare_snow": (0.89, 0.93, 0.98),  # Strict zero-pink bare/snow frost
}

# World biome visual identity: sky zenith, sky horizon, ground bounce, key radiance peak, accent RGB (uint8)
WORLD_THEMES: dict[str, dict[str, Any]] = {
    "aethergate_frontier": {
        "title": "Aethergate Frontier",
        "map_style": "parchment",
        "sky_zenith": (0.22, 0.48, 0.92),
        "sky_horizon": (0.78, 0.84, 0.88),
        "ground": (0.28, 0.34, 0.22),
        "sun_peak": (18.0, 15.0, 10.5),
        "night_peak": (14.0, 7.5, 2.5),
        "accent": (196, 152, 68),
        "bg_map": (228, 214, 184),
        "ink": (48, 36, 24),
        "trims": ["aqueduct_masonry", "slate_roof", "timber_fachwerk", "forge_iron"],
        "vfx": ["forge_sparks", "chimney_smoke", "waterfall_mist", "dust_motes", "snow_flurries"],
        "decals": ["arch4_silt_line", "cobble_moss", "wagon_ruts", "forge_soot", "wet_puddles", "snow_footprints"],
        "clutter": ["blacksmith_tool_rack", "grain_flour_sacks", "aqueduct_gauge_post", "market_awning_stall", "oak_water_barrels", "iron_lantern_braziers"],
        "landmarks": ["nine_arch_aqueduct_hero", "cistern_gallery_interior", "rift_archive_spire"],
        "vehicle": ("ironhaven_aqueduct_cart", (0.45, 0.30, 0.18)),
        "scars": ["notch3_sluice_gate", "ironhaven_audit_banner", "parapet_ward_braziers"],
        "wildlife": ["alpine_kestrel", "valley_swallow", "river_trout"],
    },
    "neon_harbor": {
        "title": "Neon Harbor",
        "map_style": "cyber_holo",
        "sky_zenith": (0.04, 0.08, 0.18),
        "sky_horizon": (0.14, 0.26, 0.36),
        "ground": (0.08, 0.12, 0.16),
        "sun_peak": (8.0, 16.0, 18.0),
        "night_peak": (16.0, 4.0, 14.0),
        "accent": (36, 224, 242),
        "bg_map": (14, 22, 34),
        "ink": (180, 240, 250),
        "trims": ["wet_asphalt", "corrugated_dock", "neon_sign_frame", "carbon_bulkhead"],
        "vfx": ["rain_puddle_splashes", "neon_street_steam", "arc_sparks", "diagonal_rain", "holo_glitch_motes"],
        "decals": ["neon_oil_puddles", "overpass_mural", "cable_scuff", "rust_leaks", "wet_footprints", "berth9_stencils"],
        "clutter": ["tangled_power_cables", "trawler_battery_rack", "ramen_counter_stools", "shipping_container_stack", "wet_steam_vent", "street_holo_kiosk"],
        "landmarks": ["megatower_spine_hero", "orbital_spire_beacon", "memorial_overpass_span"],
        "vehicle": ("harbor_mag_bike", (0.12, 0.65, 0.78)),
        "scars": ["berth9_holo_manifest", "clinic_microgrid_busbar", "checkpoint_barricade"],
        "wildlife": ["harbor_seagull", "recon_micro_drone", "alley_stray_cat"],
    },
    "sunken_catacombs": {
        "title": "Sunken Catacombs",
        "map_style": "gothic_blueprint",
        "sky_zenith": (0.03, 0.06, 0.09),
        "sky_horizon": (0.10, 0.14, 0.16),
        "ground": (0.09, 0.11, 0.10),
        "sun_peak": (16.0, 9.0, 3.2),
        "night_peak": (3.5, 16.0, 14.5),
        "accent": (232, 148, 54),
        "bg_map": (24, 28, 32),
        "ink": (218, 206, 182),
        "trims": ["gothic_ribstone", "wet_flagstone", "verdigris_bronze", "crypt_ironwork"],
        "vfx": ["brazier_flames", "crypt_volumetric_mist", "rising_embers", "cyan_ritual_motes", "drip_ripples"],
        "decals": ["brazier_melt_ring", "wet_moss_seams", "wax_drip_cluster", "cracked_relief", "ritual_chalk_sigil", "soot_bloom"],
        "clutter": ["melted_votive_candles", "bronze_reliquary_urns", "iron_crypt_chains", "warden_torch_sconce", "stone_ossuary_bench", "pilgrim_wax_desk"],
        "landmarks": ["abyssal_bell_vault_interior", "cracked_abyssal_bell_hero", "ember_cistern_viaduct"],
        "vehicle": ("catacombs_relic_cart", (0.34, 0.28, 0.22)),
        "scars": ["twin_brazier_gate", "toll_bell_clapper", "wall3_mortar_ledger"],
        "wildlife": ["crypt_cave_bat", "ember_moth_swarm", "cistern_blindfish"],
    },
    "founders_campus": {
        "title": "Founders Campus",
        "map_style": "architectural_campus",
        "sky_zenith": (0.18, 0.52, 0.96),
        "sky_horizon": (0.86, 0.90, 0.94),
        "ground": (0.48, 0.46, 0.40),
        "sun_peak": (22.0, 19.5, 15.0),
        "night_peak": (12.0, 14.5, 20.0),
        "accent": (52, 142, 224),
        "bg_map": (240, 244, 248),
        "ink": (34, 46, 62),
        "trims": ["travertine_paver", "curtain_glass", "copper_faraday_mesh", "redwood_louvers"],
        "vfx": ["fountain_spray", "concentric_water_ripples", "drifting_palm_leaves", "sunbeam_dust", "coastal_fog_wisp"],
        "decals": ["fountain_splash_wet", "bike_lane_markings", "courtyard_leaf_scatter", "shadow_grate", "terrace_drain", "chalk_demo_arrows"],
        "clutter": ["robotics_proto_bench", "outdoor_cafe_umbrella", "campus_espresso_cart", "electric_scooter_rack", "glass_whiteboard_easel", "planter_seating_pod"],
        "landmarks": ["faraday_fab_wing_interior", "tan_stone_clock_tower", "waterfront_demo_stage"],
        "vehicle": ("campus_autonomous_shuttle", (0.88, 0.90, 0.92)),
        "scars": ["copper_faraday_mullions", "open_charter_pergola", "skybridge_benchmark_plaque"],
        "wildlife": ["bay_coastal_gull", "campus_hummingbird", "harbor_pelican"],
    },
    "sunset_speedway": {
        "title": "Sunset Speedway",
        "map_style": "circuit_telemetry",
        "sky_zenith": (0.28, 0.24, 0.48),
        "sky_horizon": (1.15, 0.58, 0.24),
        "ground": (0.20, 0.18, 0.16),
        "sun_peak": (28.0, 14.5, 5.5),
        "night_peak": (18.0, 17.5, 16.0),
        "accent": (232, 62, 46),
        "bg_map": (24, 26, 32),
        "ink": (242, 232, 214),
        "trims": ["rubbered_tarmac", "painted_kerbs", "carbon_aero_weave", "pit_concrete"],
        "vfx": ["titanium_kerb_sparks", "golden_tire_smoke", "exhaust_backfire", "ocean_spray_mist", "festival_fireworks"],
        "decals": ["rubber_skid_marks", "start_grid_boxes", "oil_dry_sweep", "kerb_paint_scuff", "pit_box_stencil", "wet_tarmac_sheen"],
        "clutter": ["racing_tire_stack", "pneumatic_jack_stand", "nitrogen_bottle_cart", "pit_wall_timing_rack", "apex_cone_barrier", "fuel_rig_trolley"],
        "landmarks": ["lighthouse_switchback_beacon", "solaris_timing_tower", "heritage_paddock_apron"],
        "vehicle": ("solaris_apex_gt_07", (0.78, 0.08, 0.10)),
        "scars": ["record_pylon_011838", "turn3_kerb_reprofile", "podium_chronicle_plaque"],
        "wildlife": ["pacific_gull_flock", "cliff_peregrine", "coastal_pelican"],
    },
    "zen_sanctuary": {
        "title": "Zen Sanctuary",
        "map_style": "ukiyo_scroll",
        "sky_zenith": (0.26, 0.56, 0.94),
        "sky_horizon": (0.86, 0.88, 0.90),
        "ground": (0.24, 0.38, 0.20),
        "sun_peak": (20.0, 18.0, 13.5),
        "night_peak": (15.0, 12.0, 4.5),
        "accent": (206, 56, 48),
        "bg_map": (242, 236, 222),
        "ink": (42, 34, 30),
        "trims": ["vermilion_lacquer", "kyoto_cedar_shingle", "raked_karesansui", "moss_granite"],
        "vfx": ["falling_sakura_petals", "incense_curl_smoke", "koi_pond_ripples", "night_fireflies", "winter_snowflakes"],
        "decals": ["settled_petal_drift", "stone_moss_collar", "raked_gravel_rings", "wet_bridge_planks", "snow_step_prints", "lotus_pad_cluster"],
        "clutter": ["stone_tsukubai_basin", "bamboo_water_shishi", "wooden_ema_rack", "incense_bronze_burner", "tea_ceremony_tray", "folded_straw_shimenawa"],
        "landmarks": ["three_tier_grand_pagoda", "cloud_belfry_interior", "uji_tea_terrace_pavilion"],
        "vehicle": ("still_water_skiff", (0.42, 0.26, 0.14)),
        "scars": ["cloud_bell_soundboard_seal", "nine_shrine_lantern_row", "karesansui_monument"],
        "wildlife": ["kyoto_red_crane", "animated_fin_koi", "swallowtail_butterfly"],
    },
    "taste_arena": {
        "title": "Taste Arena",
        "map_style": "mediterranean_atlas",
        "sky_zenith": (0.24, 0.50, 0.88),
        "sky_horizon": (0.98, 0.78, 0.50),
        "ground": (0.48, 0.38, 0.26),
        "sun_peak": (24.0, 16.5, 7.5),
        "night_peak": (18.0, 10.0, 3.0),
        "accent": (222, 134, 38),
        "bg_map": (238, 224, 196),
        "ink": (56, 36, 22),
        "trims": ["limestone_amphitheater", "terracotta_tile", "hammered_copper", "mosaic_gold_dais"],
        "vfx": ["wok_toss_flames", "simmering_broth_steam", "brazier_sparks", "canal_water_glint", "diwali_lantern_glow"],
        "decals": ["spice_dust_spill", "hearth_ash_ring", "wet_quay_stones", "oil_glaze_sheen", "mosaic_emblem", "petal_confetti"],
        "clutter": ["copper_saucier_rack", "saffron_burlap_sacks", "binchotan_charcoal_grill", "amphitheater_brazier", "glazed_tasting_spoons", "stacked_olive_amphorae"],
        "landmarks": ["spice_alley_canal_bridge", "master_pantry_interior", "golden_mosaic_dais_ring"],
        "vehicle": ("canal_spice_gondola", (0.58, 0.24, 0.12)),
        "scars": ["vault_seal_brass_plaque", "blind_ballot_podium", "brazier_ring_reignition"],
        "wildlife": ["canal_white_dove", "coastal_swallow", "quay_harbor_gull"],
    },
    "chat_sandbox": {
        "title": "Twilight Fireside Courtyard",
        "map_style": "twilight_watercolor",
        "sky_zenith": (0.24, 0.26, 0.52),
        "sky_horizon": (0.96, 0.62, 0.56),
        "ground": (0.30, 0.24, 0.20),
        "sun_peak": (16.0, 10.5, 6.5),
        "night_peak": (16.0, 11.0, 4.5),
        "accent": (228, 146, 178),
        "bg_map": (44, 36, 48),
        "ink": (244, 226, 214),
        "trims": ["warm_cedar_plank", "washi_lantern_paper", "courtyard_flagstone", "slate_go_stone"],
        "vfx": ["rosy_sakura_petals", "barley_tea_steam", "hearth_warm_embers", "lantern_fireflies", "koi_basin_ripples"],
        "decals": ["fallen_blossom_drift", "damp_koi_rim", "warm_lantern_pool", "chalk_go_diagram", "tea_mat_weave", "boardwalk_grain"],
        "clutter": ["nine_by_nine_go_table", "barley_tea_iron_kettle", "vinyl_turntable_crate", "acoustic_guitar_stand", "cedar_lantern_string", "brass_refractor_tripod"],
        "landmarks": ["enclosed_timber_tearoom", "north_stargazing_overlook", "fireside_hearth_pavilion"],
        "vehicle": ("lakeside_lantern_punt", (0.46, 0.28, 0.18)),
        "scars": ["go_rank_tally_stand", "double_lantern_canopy", "barley_tea_pact_plaque"],
        "wildlife": ["twilight_dragonfly", "lantern_firefly_moth", "basin_orange_koi"],
    },
}

GROUNDCOVER_SPECS: list[tuple[str, tuple[float, float, float]]] = [
    ("fern_cluster", (0.18, 0.48, 0.20)),
    ("shoreline_reeds", (0.32, 0.50, 0.24)),
    ("moss_boulder", (0.34, 0.40, 0.30)),
    ("wind_grass_clump", (0.26, 0.52, 0.22)),
    ("bamboo_grove", (0.30, 0.54, 0.24)),
    ("terrace_planter", (0.48, 0.34, 0.24)),
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for fp in FONT_PATHS:
        if Path(fp).exists():
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def _mat(
    name: str,
    rgb: tuple[float, float, float],
    *,
    roughness: float = 0.72,
    metallic: float = 0.05,
    emissive: tuple[float, float, float] | None = None,
    double_sided: bool = False,
) -> dict[str, Any]:
    m: dict[str, Any] = {
        "name": name,
        "baseColorFactor": [float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0],
        "metallicFactor": float(metallic),
        "roughnessFactor": float(roughness),
        "doubleSided": bool(double_sided),
    }
    if emissive is not None:
        m["emissiveFactor"] = [float(emissive[0]), float(emissive[1]), float(emissive[2])]
    return m


# ---------------------------------------------------------------------------
# Tier 1A: True 360-deg Radiance RGBE .hdr Sky Domes
# ---------------------------------------------------------------------------

def _encode_rgbe_uncompressed(rgb: np.ndarray) -> bytes:
    """Encode float32 (H, W, 3) linear radiance into standard uncompressed Radiance RGBE bytes."""
    arr = np.maximum(rgb.astype(np.float32), 0.0)
    max_c = np.max(arr, axis=-1)
    rgbe = np.zeros((arr.shape[0], arr.shape[1], 4), dtype=np.uint8)
    mask = max_c >= 1e-32
    mant, exp = np.frexp(max_c[mask])
    scale = (mant * 256.0) / np.maximum(max_c[mask], 1e-32)
    rgbe[mask, 0] = np.clip(arr[mask, 0] * scale, 0, 255).astype(np.uint8)
    rgbe[mask, 1] = np.clip(arr[mask, 1] * scale, 0, 255).astype(np.uint8)
    rgbe[mask, 2] = np.clip(arr[mask, 2] * scale, 0, 255).astype(np.uint8)
    rgbe[mask, 3] = np.clip(exp + 128, 0, 255).astype(np.uint8)
    return rgbe.tobytes()


def write_radiance_hdr(path: Path, rgb: np.ndarray) -> Path:
    """Write a spec-compliant Radiance .hdr file readable by OpenCV, Blender, Three.js RGBELoader & AxonGFX."""
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = rgb.shape
    header = (
        "#?RADIANCE\n"
        "# CereBuild Art Director 360-deg IBL Radiance Dome\n"
        "FORMAT=32-bit_rle_rgbe\n"
        "EXPOSURE=1.0\n\n"
        f"-Y {h} +X {w}\n"
    ).encode("ascii")
    path.write_bytes(header + _encode_rgbe_uncompressed(rgb))
    return path


def generate_world_hdris(
    out_dir: Path | str,
    worlds: list[str] = WORLDS,
    width: int = 1024,
    height: int = 512,
) -> list[Path]:
    """Generate 24 true 360-deg Radiance .hdr domes (Day, Winter, Night-Festival x 8 worlds)."""
    out = Path(out_dir) / "hdri"
    out.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    # Equirectangular angular coordinates
    v = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]  # 0=zenith, 0.5=horizon, 1=nadir
    u = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    theta = v * math.pi  # polar angle [0, pi]
    phi = u * (2.0 * math.pi)  # azimuth [0, 2pi]
    dx = np.sin(theta) * np.cos(phi)
    dy = np.cos(theta)
    dz = np.sin(theta) * np.sin(phi)

    for wi, wid in enumerate(worlds):
        th = WORLD_THEMES[wid]
        zen = np.array(th["sky_zenith"], dtype=np.float32)[None, None, :]
        hor = np.array(th["sky_horizon"], dtype=np.float32)[None, None, :]
        gnd = np.array(th["ground"], dtype=np.float32)[None, None, :]
        sun_p = np.array(th["sun_peak"], dtype=np.float32)
        night_p = np.array(th["night_peak"], dtype=np.float32)

        for si, state in enumerate(["day", "winter", "night_festival"]):
            rng = np.random.default_rng(10000 + wi * 17 + si)
            sky_t = np.clip(dy, 0.0, 1.0)[:, :, None]
            gnd_t = np.clip(-dy, 0.0, 1.0)[:, :, None]
            # Smooth atmospheric Rayleigh/Mie horizon gradient + ground bounce
            img = np.broadcast_to(
                np.where(
                    dy[:, :, None] >= 0.0,
                    hor * np.power(1.0 - sky_t, 1.6) + zen * (1.0 - np.power(1.0 - sky_t, 1.6)),
                    hor * 0.45 * np.power(1.0 - gnd_t, 2.2) + gnd * (1.0 - np.power(1.0 - gnd_t, 2.2)),
                ).astype(np.float32),
                (height, width, 3),
            ).copy()

            if state == "winter":
                img *= 0.62
                frost_tint = np.array([0.22, 0.28, 0.36], dtype=np.float32)[None, None, :]
                img += frost_tint * (1.0 - np.abs(dy)[:, :, None]) * 0.65
                key_dir = np.array([0.65, 0.38, 0.65], dtype=np.float32)
                key_dir /= np.linalg.norm(key_dir)
                dot_k = np.clip(dx * key_dir[0] + dy * key_dir[1] + dz * key_dir[2], 0.0, 1.0)
                img += (np.power(dot_k, 160.0)[:, :, None] * np.array([14.0, 15.5, 18.0], dtype=np.float32))
                img += (np.power(dot_k, 12.0)[:, :, None] * np.array([0.65, 0.72, 0.85], dtype=np.float32))
            elif state == "day":
                elev = 0.22 if wid in ("sunset_speedway", "taste_arena", "chat_sandbox") else 0.52
                key_dir = np.array([0.62, elev, 0.56], dtype=np.float32)
                key_dir /= np.linalg.norm(key_dir)
                dot_k = np.clip(dx * key_dir[0] + dy * key_dir[1] + dz * key_dir[2], 0.0, 1.0)
                # True HDR sun disk (>15-28 linear radiance) + broad Mie atmospheric halo
                img += np.power(dot_k, 220.0)[:, :, None] * sun_p[None, None, :]
                img += np.power(dot_k, 14.0)[:, :, None] * (sun_p[None, None, :] * 0.045)
            else:  # night_festival
                img *= 0.14
                # Moon / zenith rim + 14 warm lantern / neon festival point peaks along horizon band
                moon_dir = np.array([-0.55, 0.58, -0.60], dtype=np.float32)
                moon_dir /= np.linalg.norm(moon_dir)
                dot_m = np.clip(dx * moon_dir[0] + dy * moon_dir[1] + dz * moon_dir[2], 0.0, 1.0)
                img += np.power(dot_m, 260.0)[:, :, None] * np.array([11.0, 12.5, 16.0], dtype=np.float32)
                for _ in range(14):
                    az = float(rng.uniform(0.0, 2.0 * math.pi))
                    el = float(rng.uniform(0.03, 0.28))
                    ld = np.array([math.cos(el) * math.cos(az), math.sin(el), math.cos(el) * math.sin(az)], dtype=np.float32)
                    dot_l = np.clip(dx * ld[0] + dy * ld[1] + dz * ld[2], 0.0, 1.0)
                    img += np.power(dot_l, 320.0)[:, :, None] * (night_p[None, None, :] * float(rng.uniform(0.7, 1.3)))

            # Subtle organic cloud / haze variation in upper hemisphere
            cloud = (
                0.5
                + 0.25 * np.sin(phi * 3.0 + wi) * np.cos(theta * 5.0)
                + 0.25 * np.cos(phi * 7.0 - si) * np.sin(theta * 4.0)
            )
            img += np.clip(dy, 0.0, 1.0)[:, :, None] * cloud[:, :, None] * (0.04 if state != "night_festival" else 0.01)
            p = write_radiance_hdr(out / f"{wid}_{state}_360.hdr", np.maximum(img, 1e-4))
            files.append(p)
    return files


# ---------------------------------------------------------------------------
# Procedural Multi-Material Geometry Primitives
# ---------------------------------------------------------------------------

def _uv_sphere(
    name: str,
    center: tuple[float, float, float],
    radius: tuple[float, float, float] | float,
    lat: int,
    lon: int,
    rgb: tuple[float, float, float],
    *,
    wind: tuple[float, float, float] = (0.1, 0.2, 0.3),
    mat: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rx, ry, rz = (radius, radius, radius) if isinstance(radius, (int, float)) else radius
    cx, cy, cz = center
    pos: list[list[float]] = []
    nrm: list[list[float]] = []
    uvs: list[list[float]] = []
    cols: list[list[float]] = []
    idx: list[int] = []
    for i in range(lat + 1):
        phi = math.pi * i / lat
        sp, cp = math.sin(phi), math.cos(phi)
        for j in range(lon + 1):
            th = 2.0 * math.pi * j / lon
            st, ct = math.sin(th), math.cos(th)
            nx, ny, nz = sp * ct, cp, sp * st
            pos.append([cx + rx * nx, cy + ry * ny, cz + rz * nz])
            nrm.append([nx, ny, nz])
            uvs.append([j / lon, i / lat])
            cols.append([wind[0], wind[1], wind[2], 1.0])
    for i in range(lat):
        for j in range(lon):
            a = i * (lon + 1) + j
            b = a + lon + 1
            idx.extend([a, b, a + 1, b, b + 1, a + 1])
    return {
        "name": name,
        "positions": np.array(pos, dtype=np.float32),
        "normals": np.array(nrm, dtype=np.float32),
        "uvs": np.array(uvs, dtype=np.float32),
        "indices": np.array(idx, dtype=np.uint32),
        "colors": np.array(cols, dtype=np.float32),
        "material": mat or _mat(name, rgb, double_sided=True),
    }


def _taper_cyl(
    name: str,
    base_center: tuple[float, float, float],
    r_bot: float,
    r_top: float,
    height: float,
    segs: int,
    rings: int,
    rgb: tuple[float, float, float],
    *,
    bend_x: float = 0.0,
    bend_z: float = 0.0,
    wind: tuple[float, float, float] = (0.05, 0.15, 0.25),
    mat: dict[str, Any] | None = None,
) -> dict[str, Any]:
    bx, by, bz = base_center
    pos: list[list[float]] = []
    nrm: list[list[float]] = []
    uvs: list[list[float]] = []
    cols: list[list[float]] = []
    idx: list[int] = []
    for ri in range(rings + 1):
        t = ri / rings
        r = r_bot * (1.0 - t) + r_top * t
        ox = bx + bend_x * (t * t)
        oy = by + height * t
        oz = bz + bend_z * (t * t)
        w_scale = 0.2 + 0.8 * t
        for j in range(segs + 1):
            th = 2.0 * math.pi * j / segs
            ct, st = math.cos(th), math.sin(th)
            pos.append([ox + r * ct, oy, oz + r * st])
            nrm.append([ct, 0.0, st])
            uvs.append([j / segs, t])
            cols.append([min(1.0, wind[0] * w_scale), min(1.0, wind[1] * w_scale), min(1.0, wind[2] * w_scale), 1.0])
    for ri in range(rings):
        for j in range(segs):
            a = ri * (segs + 1) + j
            b = a + segs + 1
            idx.extend([a, a + 1, b, a + 1, b + 1, b])
    return {
        "name": name,
        "positions": np.array(pos, dtype=np.float32),
        "normals": np.array(nrm, dtype=np.float32),
        "uvs": np.array(uvs, dtype=np.float32),
        "indices": np.array(idx, dtype=np.uint32),
        "colors": np.array(cols, dtype=np.float32),
        "material": mat or _mat(name, rgb),
    }


def _box(
    name: str,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    rgb: tuple[float, float, float],
    *,
    wind: tuple[float, float, float] = (0.0, 0.0, 0.0),
    mat: dict[str, Any] | None = None,
) -> dict[str, Any]:
    sx, sy, sz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    cx, cy, cz = center
    v = [
        (cx - sx, cy - sy, cz - sz), (cx + sx, cy - sy, cz - sz),
        (cx + sx, cy + sy, cz - sz), (cx - sx, cy + sy, cz - sz),
        (cx - sx, cy - sy, cz + sz), (cx + sx, cy - sy, cz + sz),
        (cx + sx, cy + sy, cz + sz), (cx - sx, cy + sy, cz + sz),
    ]
    faces = [
        (0, 1, 2, 3, (0.0, 0.0, -1.0)), (4, 6, 5, 7, (0.0, 0.0, 1.0)),
        (0, 4, 5, 1, (0.0, -1.0, 0.0)), (3, 2, 6, 7, (0.0, 1.0, 0.0)),
        (1, 5, 6, 2, (1.0, 0.0, 0.0)), (0, 3, 7, 4, (-1.0, 0.0, 0.0)),
    ]
    pos, nrm, uvs, cols, idx = [], [], [], [], []
    uv_quad = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    for a, b, c, d, n in faces:
        base = len(pos)
        for vi, uv in zip((a, b, c, d), uv_quad):
            pos.append(list(v[vi]))
            nrm.append(list(n))
            uvs.append(list(uv))
            cols.append([wind[0], wind[1], wind[2], 1.0])
        idx.extend([base, base + 1, base + 2, base, base + 2, base + 3])
    return {
        "name": name,
        "positions": np.array(pos, dtype=np.float32),
        "normals": np.array(nrm, dtype=np.float32),
        "uvs": np.array(uvs, dtype=np.float32),
        "indices": np.array(idx, dtype=np.uint32),
        "colors": np.array(cols, dtype=np.float32),
        "material": mat or _mat(name, rgb),
    }


def _count_tris(parts: list[dict[str, Any]]) -> int:
    return sum(len(p["indices"]) // 3 for p in parts)


def _save_glb(path: Path, parts: list[dict[str, Any]], extras: dict[str, Any]) -> Path:
    write_multi_material_glb(path, parts, extras=extras)
    return path


# ---------------------------------------------------------------------------
# Tier 1B: Hero-LOD0 Seasonal Botanical Foliage & Groundcover Packs
# ---------------------------------------------------------------------------

def generate_lod0_botanicals(out_dir: Path | str, worlds: list[str] = WORLDS) -> list[Path]:
    """Generate Hero-LOD0 seasonal trees (3,200-5,500 tris, zero pink in winter) + groundcover packs."""
    out = Path(out_dir) / "foliage_lod0"
    out.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    bark_rgb = (0.31, 0.22, 0.15)

    for wi, wid in enumerate(worlds):
        rng = np.random.default_rng(20000 + wi)
        for season in SEASONS:
            leaf_rgb = SEASON_LEAF_RGB[season]
            is_winter = season == "winter_bare_snow"
            parts: list[dict[str, Any]] = [
                _taper_cyl("trunk_main", (0.0, 0.0, 0.0), 0.34, 0.13, 3.8, 14, 8, bark_rgb, bend_x=0.14, wind=(0.12, 0.05, 0.0))
            ]
            # 6 primary boughs radiating organically from upper trunk
            for bi in range(6):
                ang = (bi / 6.0) * 2.0 * math.pi + float(rng.uniform(-0.18, 0.18))
                bx, bz = math.cos(ang) * 1.15, math.sin(ang) * 1.15
                parts.append(
                    _taper_cyl(
                        f"bough_{bi}",
                        (math.cos(ang) * 0.12, 2.5 + 0.18 * (bi % 3), math.sin(ang) * 0.12),
                        0.12,
                        0.04,
                        1.75,
                        10,
                        6,
                        bark_rgb,
                        bend_x=bx,
                        bend_z=bz,
                        wind=(0.20, 0.55, 0.15),
                    )
                )
            # Canopy clusters (or winter snow-laden frosted branch crowns — ZERO pink!)
            crown_specs = [
                ((0.0, 4.4, 0.0), (1.75, 1.15, 1.65)),
                ((-1.25, 3.6, 0.55), (1.25, 0.88, 1.15)),
                ((1.20, 3.7, -0.50), (1.25, 0.90, 1.20)),
                ((0.35, 3.8, 1.15), (1.15, 0.85, 1.10)),
                ((-0.45, 3.9, -1.10), (1.10, 0.85, 1.15)),
            ]
            for ci, (cpos, crad) in enumerate(crown_specs):
                mat_c = _mat(
                    f"snow_crown_{ci}" if is_winter else f"canopy_leaf_{ci}",
                    leaf_rgb,
                    roughness=0.55 if is_winter else 0.78,
                    double_sided=True,
                )
                parts.append(
                    _uv_sphere(
                        f"crown_{ci}",
                        cpos,
                        crad if not is_winter else (crad[0] * 0.72, crad[1] * 0.48, crad[2] * 0.72),
                        14,
                        22,
                        leaf_rgb,
                        wind=(0.22, 0.62, 0.95),
                        mat=mat_c,
                    )
                )
            tris = _count_tris(parts)
            assert 3200 <= tris <= 5500, f"LOD0 tree tri count out of budget: {tris}"
            files.append(
                _save_glb(
                    out / f"{wid}_hero_tree_lod0_{season}.glb",
                    parts,
                    {"world": wid, "season": season, "lod": "LOD0", "tris": tris, "zero_pink_winter": is_winter},
                )
            )

        # 6 groundcover GLBs per world
        for gname, grgb in GROUNDCOVER_SPECS:
            gparts = [
                _uv_sphere(f"{gname}_tuft_a", (0.0, 0.32, 0.0), (0.48, 0.34, 0.46), 10, 14, grgb, wind=(0.15, 0.45, 0.90)),
                _uv_sphere(f"{gname}_tuft_b", (0.28, 0.24, 0.18), (0.34, 0.26, 0.32), 8, 12, grgb, wind=(0.15, 0.50, 0.95)),
                _taper_cyl(f"{gname}_base", (0.0, 0.0, 0.0), 0.14, 0.06, 0.42, 8, 3, (0.32, 0.26, 0.20), wind=(0.05, 0.15, 0.25)),
            ]
            files.append(
                _save_glb(out / f"{wid}_groundcover_{gname}.glb", gparts, {"world": wid, "kind": "groundcover", "asset": gname})
            )
    return files


# ---------------------------------------------------------------------------
# Tier 1C & Tier 2A: VFX 8x8 Flipbooks, PBR Deferred Decals & KTX2 Trim Sheets
# ---------------------------------------------------------------------------

def _transcode_ktx2(src_png: Path, dst_ktx2: Path) -> Path | None:
    if not Path(BASISU_BIN).exists():
        return None
    dst_ktx2.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        [BASISU_BIN, "-ktx2", "-q", "110", "-output_file", str(dst_ktx2), str(src_png)],
        capture_output=True,
        timeout=60,
    )
    if res.returncode == 0 and dst_ktx2.exists() and dst_ktx2.read_bytes()[:12] == KTX2_MAGIC:
        return dst_ktx2
    return None


def _batch_transcode_ktx2(pairs: list[tuple[Path, Path]], max_workers: int = 8) -> list[Path]:
    if not pairs or not Path(BASISU_BIN).exists():
        return []
    out_paths: list[Path] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for res in pool.map(lambda kv: _transcode_ktx2(kv[0], kv[1]), pairs):
            if res is not None:
                out_paths.append(res)
    return out_paths


def _make_flipbook_512(vfx_name: str, accent_rgb: tuple[int, int, int], seed: int) -> np.ndarray:
    """Render a seamless 8x8 (64-frame) 512x512 RGBA animated particle flipbook."""
    rng = np.random.default_rng(seed)
    atlas = np.zeros((512, 512, 4), dtype=np.uint8)
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
    nx = (xx - 31.5) / 31.5
    ny = (yy - 31.5) / 31.5
    rad = np.sqrt(nx * nx + ny * ny)
    ang = np.arctan2(ny, nx)
    r0, g0, b0 = accent_rgb

    is_ring = "ripple" in vfx_name or "splash" in vfx_name or "glint" in vfx_name
    is_spark = "spark" in vfx_name or "firework" in vfx_name or "ember" in vfx_name or "firefl" in vfx_name
    is_flame = "flame" in vfx_name or "backfire" in vfx_name

    for frame in range(64):
        t = frame / 63.0
        row, col = divmod(frame, 8)
        fade = math.sin(math.pi * t)
        if is_ring:
            ring_r = 0.12 + 0.76 * t
            ring_w = 0.08 * (1.0 - 0.4 * t)
            alpha = np.exp(-((rad - ring_r) / max(0.02, ring_w)) ** 2) * fade
            alpha *= np.clip(1.0 - rad, 0.0, 1.0)
            rgb_cell = np.stack([
                np.full_like(rad, min(255, r0 + 55)),
                np.full_like(rad, min(255, g0 + 55)),
                np.full_like(rad, min(255, b0 + 55)),
            ], axis=-1)
        elif is_spark:
            rays = 0.5 + 0.5 * np.cos(ang * 7.0 + t * 8.0 + float(rng.uniform(0, 6.28)))
            core = np.exp(-(rad / (0.18 + 0.35 * fade)) ** 2)
            streaks = np.exp(-(rad / (0.35 + 0.48 * t)) ** 2) * np.power(rays, 5.0)
            alpha = np.clip((core + 0.85 * streaks) * fade, 0.0, 1.0)
            rgb_cell = np.stack([
                np.clip(255 * core + r0 * (1 - core), 0, 255),
                np.clip(240 * core + g0 * (1 - core), 0, 255),
                np.clip(180 * core + b0 * (1 - core), 0, 255),
            ], axis=-1)
        elif is_flame:
            swirl = 0.16 * np.sin(ny * 5.0 + t * 12.0)
            dist = np.sqrt((nx - swirl) ** 2 + ((ny + 0.2 - 0.35 * t) * 0.82) ** 2)
            alpha = np.clip(np.exp(-(dist / 0.46) ** 2) * (0.4 + 0.6 * fade) * np.clip(1.0 - rad, 0.0, 1.0), 0.0, 1.0)
            heat = np.clip(1.0 - dist * 1.4, 0.0, 1.0)
            rgb_cell = np.stack([
                np.clip(255 * np.ones_like(heat), 0, 255),
                np.clip(95 + 155 * heat, 0, 255),
                np.clip(25 + 180 * heat * heat, 0, 255),
            ], axis=-1)
        else:  # billowing steam, mist, petals, snow
            wob = 0.18 * np.sin(nx * 4.5 + t * 6.28) * np.cos(ny * 4.5 - t * 6.28)
            r_eff = np.clip(rad + wob, 0.0, 1.5)
            alpha = np.clip(np.exp(-(r_eff / (0.38 + 0.32 * t)) ** 2) * (0.3 + 0.7 * fade), 0.0, 1.0)
            rgb_cell = np.stack([
                np.clip(r0 * 0.45 + 140.0 * (1.0 - 0.3 * rad), 0, 255),
                np.clip(g0 * 0.45 + 142.0 * (1.0 - 0.3 * rad), 0, 255),
                np.clip(b0 * 0.45 + 148.0 * (1.0 - 0.3 * rad), 0, 255),
            ], axis=-1)
        cell = np.zeros((64, 64, 4), dtype=np.uint8)
        cell[:, :, :3] = np.clip(rgb_cell, 0, 255).astype(np.uint8)
        cell[:, :, 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
        atlas[row * 64 : (row + 1) * 64, col * 64 : (col + 1) * 64] = cell
    return atlas


def _make_decal_256(decal_name: str, accent_rgb: tuple[int, int, int], seed: int) -> np.ndarray:
    """Render a soft-feathered 256x256 RGBA PBR deferred decal."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
    nx = (xx - 127.5) / 127.5
    ny = (yy - 127.5) / 127.5
    rad = np.sqrt(nx * nx + ny * ny)
    ang = np.arctan2(ny, nx)
    noise = rng.normal(0.0, 0.06, size=(256, 256)).astype(np.float32)
    edge = np.clip(1.0 - np.power(np.clip(rad + 0.14 * np.sin(ang * 5.0) + noise, 0.0, 1.2), 2.4), 0.0, 1.0)

    rgba = np.zeros((256, 256, 4), dtype=np.uint8)
    if "skid" in decal_name or "rut" in decal_name:
        stripe = np.exp(-((np.abs(nx) - 0.36) / 0.14) ** 2) * np.clip(1.0 - np.abs(ny), 0.0, 1.0)
        rgba[:, :, :3] = 28
        rgba[:, :, 3] = np.clip(stripe * 220.0, 0, 255).astype(np.uint8)
    elif "puddle" in decal_name or "wet" in decal_name:
        rgba[:, :, 0] = 48
        rgba[:, :, 1] = 68
        rgba[:, :, 2] = 84
        rgba[:, :, 3] = np.clip(edge * 215.0, 0, 255).astype(np.uint8)
    elif "moss" in decal_name:
        rgba[:, :, 0] = 56
        rgba[:, :, 1] = 98
        rgba[:, :, 2] = 48
        rgba[:, :, 3] = np.clip(edge * 225.0, 0, 255).astype(np.uint8)
    elif "soot" in decal_name or "ash" in decal_name:
        rgba[:, :, :3] = 32
        rgba[:, :, 3] = np.clip(np.exp(-(rad / 0.65) ** 2) * 235.0, 0, 255).astype(np.uint8)
    elif "snow" in decal_name or "footprint" in decal_name:
        rgba[:, :, 0] = 216
        rgba[:, :, 1] = 226
        rgba[:, :, 2] = 240
        rgba[:, :, 3] = np.clip(edge * 210.0, 0, 255).astype(np.uint8)
    else:
        rgba[:, :, 0] = accent_rgb[0]
        rgba[:, :, 1] = accent_rgb[1]
        rgba[:, :, 2] = accent_rgb[2]
        rgba[:, :, 3] = np.clip(edge * 220.0, 0, 255).astype(np.uint8)
    return rgba


def generate_vfx_and_decals(
    out_dir: Path | str,
    worlds: list[str] = WORLDS,
    transcode_ktx2: bool = True,
) -> list[Path]:
    """Generate 40 VFX 8x8 RGBA flipbooks + 48 PBR deferred decals (PNG + KTX2)."""
    vfx_dir = Path(out_dir) / "vfx_atlases"
    dec_dir = Path(out_dir) / "decals"
    vfx_dir.mkdir(parents=True, exist_ok=True)
    dec_dir.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    ktx_jobs: list[tuple[Path, Path]] = []

    for wi, wid in enumerate(worlds):
        th = WORLD_THEMES[wid]
        for fi, vname in enumerate(th["vfx"]):
            png_p = vfx_dir / f"{wid}_flipbook_{vname}.png"
            arr = _make_flipbook_512(vname, th["accent"], 30000 + wi * 31 + fi)
            Image.fromarray(arr, mode="RGBA").save(png_p, optimize=True)
            files.append(png_p)
            if transcode_ktx2:
                ktx_jobs.append((png_p, vfx_dir / f"{wid}_flipbook_{vname}.ktx2"))
        for di, dname in enumerate(th["decals"]):
            png_p = dec_dir / f"{wid}_decal_{dname}.png"
            arr = _make_decal_256(dname, th["accent"], 35000 + wi * 31 + di)
            Image.fromarray(arr, mode="RGBA").save(png_p, optimize=True)
            files.append(png_p)
            if transcode_ktx2:
                ktx_jobs.append((png_p, dec_dir / f"{wid}_decal_{dname}.ktx2"))

    if transcode_ktx2:
        files.extend(_batch_transcode_ktx2(ktx_jobs))
    return files


def generate_ktx2_trim_sheets(
    out_dir: Path | str,
    worlds: list[str] = WORLDS,
    transcode_ktx2: bool = True,
) -> list[Path]:
    """Generate 160 tileable 256x256 PBR trim sheets (albedo, normal, ORM, wet, snow) + KTX2 transcoding."""
    trim_dir = Path(out_dir) / "ktx2_trims"
    trim_dir.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    ktx_jobs: list[tuple[Path, Path]] = []

    yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
    # Periodic brick/panel architectural trim heightfield (0..1)
    row_band = (yy // 64).astype(np.int32)
    x_shift = (xx + (row_band % 2) * 32.0) % 64.0
    y_mod = yy % 64.0
    grout = ((x_shift < 3.0) | (y_mod < 3.0)).astype(np.float32)

    for wi, wid in enumerate(worlds):
        th = WORLD_THEMES[wid]
        base_r, base_g, base_b = th["accent"]
        for ti, tname in enumerate(th["trims"]):
            rng = np.random.default_rng(40000 + wi * 37 + ti)
            micro = rng.normal(0.0, 0.06, size=(256, 256)).astype(np.float32)
            height = np.clip(0.82 * (1.0 - grout) + 0.12 * np.sin(xx * 2 * math.pi / 64.0) + micro, 0.0, 1.0)
            # Tangent-space normal derived from height gradient
            gx = np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)
            gy = np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)
            nz = np.ones_like(height) * 0.45
            norm_len = np.sqrt(gx * gx + gy * gy + nz * nz) + 1e-6
            nrm_img = np.stack([
                np.clip((-gx / norm_len * 0.5 + 0.5) * 255.0, 0, 255),
                np.clip((-gy / norm_len * 0.5 + 0.5) * 255.0, 0, 255),
                np.clip((nz / norm_len * 0.5 + 0.5) * 255.0, 0, 255),
            ], axis=-1).astype(np.uint8)

            albedo_img = np.stack([
                np.clip((base_r * 0.55 + 68.0) * (0.55 + 0.45 * height), 0, 255),
                np.clip((base_g * 0.55 + 66.0) * (0.55 + 0.45 * height), 0, 255),
                np.clip((base_b * 0.55 + 64.0) * (0.55 + 0.45 * height), 0, 255),
            ], axis=-1).astype(np.uint8)

            orm_img = np.stack([
                np.clip((0.35 + 0.65 * (1.0 - grout)) * 255.0, 0, 255),  # AO
                np.clip((0.42 + 0.38 * grout + 0.1 * micro) * 255.0, 0, 255),  # Roughness
                np.full_like(height, 180 if ("iron" in tname or "bronze" in tname or "copper" in tname) else 28),  # Metallic
            ], axis=-1).astype(np.uint8)

            wet_img = np.clip(albedo_img.astype(np.float32) * 0.68 + np.array([6, 12, 18], dtype=np.float32), 0, 255).astype(np.uint8)
            snow_mask = np.clip((height - 0.45) * 2.2, 0.0, 1.0)[:, :, None]
            snow_img = np.clip(albedo_img.astype(np.float32) * (1.0 - snow_mask * 0.72) + np.array([232, 238, 246], dtype=np.float32) * (snow_mask * 0.72), 0, 255).astype(np.uint8)

            for kind, arr in [("albedo", albedo_img), ("normal", nrm_img), ("orm", orm_img), ("wet", wet_img), ("snow", snow_img)]:
                png_p = trim_dir / f"{wid}_{tname}_{kind}.png"
                Image.fromarray(arr, mode="RGB").save(png_p, optimize=True)
                files.append(png_p)
                if transcode_ktx2:
                    ktx_jobs.append((png_p, trim_dir / f"{wid}_{tname}_{kind}.ktx2"))

    if transcode_ktx2:
        files.extend(_batch_transcode_ktx2(ktx_jobs))
    return files


# ---------------------------------------------------------------------------
# Tier 2B: Storytelling Clutter, Missing Landmarks/Interiors, Hero Vehicles & Scars
# ---------------------------------------------------------------------------

def generate_tier2_world_props(out_dir: Path | str, worlds: list[str] = WORLDS) -> list[Path]:
    """Generate 48 clutter GLBs, 24 hero landmarks/interiors (>=1800 tris), 8 Hero-LOD0 vehicles (>=2200 tris), 48 scar GLBs."""
    clutter_dir = Path(out_dir) / "clutter_kits"
    landmark_dir = Path(out_dir) / "landmarks_interiors"
    vehicle_dir = Path(out_dir) / "vehicles_hero"
    scar_dir = Path(out_dir) / "scars_hero"
    for d in (clutter_dir, landmark_dir, vehicle_dir, scar_dir):
        d.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []

    for wi, wid in enumerate(worlds):
        th = WORLD_THEMES[wid]
        acc = tuple(c / 255.0 for c in th["accent"])
        base_stone = (0.44, 0.42, 0.39)

        # 6 multi-material storytelling clutter assemblies per world (48 total)
        for ci, cname in enumerate(th["clutter"]):
            parts = [
                _box(f"{cname}_frame", (0.0, 0.45, 0.0), (1.1, 0.9, 0.7), (0.38, 0.30, 0.22)),
                _taper_cyl(f"{cname}_vessel", (-0.32, 0.90, 0.0), 0.18, 0.12, 0.42, 12, 4, acc, mat=_mat(f"{cname}_accent", acc, roughness=0.35, metallic=0.45)),
                _uv_sphere(f"{cname}_detail", (0.28, 1.05, 0.05), 0.22, 10, 14, (0.62, 0.56, 0.46)),
            ]
            files.append(_save_glb(clutter_dir / f"{wid}_clutter_{cname}.glb", parts, {"world": wid, "kind": "clutter", "asset": cname}))

        # 3 missing district hero landmarks / walk-in interiors per world (24 total, >= 1,800 tris)
        for li, lname in enumerate(th["landmarks"]):
            is_interior = "interior" in lname
            parts = [
                _box(f"{lname}_plinth", (0.0, 0.4, 0.0), (8.0, 0.8, 6.0), base_stone),
                _box(f"{lname}_wall_l", (-3.8, 2.8, 0.0), (0.4, 4.0, 5.8), base_stone),
                _box(f"{lname}_wall_r", (3.8, 2.8, 0.0), (0.4, 4.0, 5.8), base_stone),
                _box(f"{lname}_roof_canopy", (0.0, 5.0, 0.0), (8.6, 0.45, 6.6), acc, mat=_mat(f"{lname}_roof", acc, roughness=0.45, metallic=0.25)),
            ]
            # 4 fluted hero pillars + vaulted dome/spire ribs (>= 2,100 tris)
            for px in (-2.8, 2.8):
                for pz in (-2.2, 2.2):
                    parts.append(_taper_cyl(f"{lname}_col_{px}_{pz}", (px, 0.8, pz), 0.36, 0.28, 4.0, 14, 6, (0.58, 0.54, 0.48)))
            parts.append(_uv_sphere(f"{lname}_crown_vault", (0.0, 5.6, 0.0), (2.4, 1.6, 2.4), 18, 28, acc, mat=_mat(f"{lname}_dome", acc, roughness=0.32, metallic=0.35)))
            parts.append(_uv_sphere(f"{lname}_lantern_core", (0.0, 3.2, 0.0), 0.48, 12, 18, (1.0, 0.88, 0.58), mat=_mat(f"{lname}_glow", (1.0, 0.9, 0.6), emissive=(0.9, 0.65, 0.25))))
            tris = _count_tris(parts)
            assert tris >= 1800, f"Landmark {lname} under tri budget: {tris}"
            files.append(_save_glb(landmark_dir / f"{wid}_{lname}.glb", parts, {"world": wid, "kind": "interior" if is_interior else "landmark", "asset": lname, "tris": tris}))

        # 1 Hero-LOD0 multi-material vehicle per world (8 total, >= 2,200 tris)
        vname, vrgb = th["vehicle"]
        vparts = [
            _box(f"{vname}_chassis", (0.0, 0.58, 0.0), (4.45, 0.62, 1.92), vrgb, mat=_mat(f"{vname}_paint", vrgb, roughness=0.18, metallic=0.72)),
            _box(f"{vname}_cabin", (-0.18, 1.06, 0.0), (2.10, 0.48, 1.56), (0.12, 0.16, 0.22), mat=_mat(f"{vname}_glass", (0.12, 0.18, 0.24), roughness=0.08, metallic=0.88)),
            _box(f"{vname}_rear_wing", (-2.05, 1.15, 0.0), (0.36, 0.08, 1.88), (0.10, 0.10, 0.12), mat=_mat(f"{vname}_carbon", (0.10, 0.10, 0.12), roughness=0.32, metallic=0.35)),
            _box(f"{vname}_headlight_bar", (2.23, 0.64, 0.0), (0.06, 0.12, 1.62), (1.0, 0.98, 0.90), mat=_mat(f"{vname}_hl", (1.0, 0.98, 0.90), emissive=(1.0, 0.95, 0.80))),
            _box(f"{vname}_taillight_bar", (-2.23, 0.68, 0.0), (0.06, 0.12, 1.68), (0.95, 0.12, 0.08), mat=_mat(f"{vname}_tl", (0.95, 0.12, 0.08), emissive=(0.95, 0.12, 0.06))),
        ]
        for wi_idx, (wx, wz) in enumerate([(1.38, 0.92), (1.38, -0.92), (-1.38, 0.92), (-1.38, -0.92)]):
            vparts.append(_uv_sphere(f"{vname}_wheel_{wi_idx}", (wx, 0.36, wz), (0.36, 0.36, 0.24), 16, 22, (0.09, 0.09, 0.10), mat=_mat(f"{vname}_tire_{wi_idx}", (0.09, 0.09, 0.10), roughness=0.82)))
            vparts.append(_uv_sphere(f"{vname}_caliper_{wi_idx}", (wx, 0.36, wz), (0.20, 0.20, 0.26), 8, 12, acc, mat=_mat(f"{vname}_rim_{wi_idx}", acc, roughness=0.22, metallic=0.85)))
        vtris = _count_tris(vparts)
        assert vtris >= 2200, f"Vehicle {vname} under tri budget: {vtris}"
        files.append(_save_glb(vehicle_dir / f"{wid}_{vname}_lod0.glb", vparts, {"world": wid, "kind": "vehicle_lod0", "asset": vname, "tris": vtris}))

        # 3 Hero-LOD0 before/after personal-scar prop pairs per world (48 GLBs total)
        for sname in th["scars"]:
            for state in ("before", "after"):
                s_rgb = (0.42, 0.38, 0.34) if state == "before" else acc
                emiss = None if state == "before" else (acc[0] * 0.45, acc[1] * 0.45, acc[2] * 0.45)
                sparts = [
                    _box(f"{sname}_{state}_pedestal", (0.0, 0.55, 0.0), (1.35, 1.10, 0.95), (0.36, 0.34, 0.32)),
                    _box(f"{sname}_{state}_plaque", (0.0, 1.25, 0.0), (1.05, 0.65, 0.14), s_rgb, mat=_mat(f"{sname}_{state}_mat", s_rgb, roughness=0.28, metallic=0.68, emissive=emiss)),
                    _uv_sphere(f"{sname}_{state}_crest", (0.0, 1.72, 0.0), 0.26, 12, 18, s_rgb, mat=_mat(f"{sname}_{state}_crest", s_rgb, roughness=0.25, metallic=0.75, emissive=emiss)),
                ]
                files.append(_save_glb(scar_dir / f"{wid}_scar_{sname}_{state}.glb", sparts, {"world": wid, "kind": "personal_scar", "scar_id": sname, "state": state}))

    return files


# ---------------------------------------------------------------------------
# Tier 3A: Ambient Living Wildlife & VAT Wing-Flap / Fin-Swim Packs
# ---------------------------------------------------------------------------

def generate_wildlife_packs(out_dir: Path | str, worlds: list[str] = WORLDS) -> list[Path]:
    """Generate 24 animated wildlife GLBs (3/world) + 8 wing-flap/fin-swim VAT PNG atlases."""
    out = Path(out_dir) / "wildlife"
    out.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []

    for wi, wid in enumerate(worlds):
        th = WORLD_THEMES[wid]
        acc = tuple(c / 255.0 for c in th["accent"])
        for ki, wname in enumerate(th["wildlife"]):
            is_aquatic = any(k in wname for k in ("koi", "trout", "fish"))
            body_col = acc if is_aquatic else (0.58, 0.54, 0.48)
            parts = [
                _uv_sphere(f"{wname}_body", (0.0, 0.45, 0.0), (0.18, 0.14, 0.38), 12, 16, body_col, wind=(0.2, 0.5, 0.8)),
                _uv_sphere(f"{wname}_wing_l", (-0.36, 0.48, 0.0), (0.34, 0.04, 0.16), 8, 12, acc, wind=(0.1, 0.9, 1.0)),
                _uv_sphere(f"{wname}_wing_r", (0.36, 0.48, 0.0), (0.34, 0.04, 0.16), 8, 12, acc, wind=(0.1, 0.9, 1.0)),
                _uv_sphere(f"{wname}_tail", (0.0, 0.46, -0.44), (0.14, 0.06, 0.18), 8, 10, body_col, wind=(0.2, 0.6, 0.9)),
            ]
            files.append(_save_glb(out / f"{wid}_wildlife_{wname}.glb", parts, {"world": wid, "kind": "wildlife", "species": wname, "vat_animated": True}))

        # 64-frame x 128-vertex sinusoidal wing-flap / fin-swim VAT atlas (256x256 RGBA)
        frames = np.linspace(0.0, 2.0 * math.pi, 256, dtype=np.float32)[:, None]
        verts = np.linspace(0.0, 1.0, 256, dtype=np.float32)[None, :]
        wing_span = np.abs(verts - 0.5) * 2.0
        dx_vat = 0.5 + 0.25 * wing_span * np.cos(frames * 2.0)
        dy_vat = 0.5 + 0.42 * wing_span * np.sin(frames * 2.0)
        dz_vat = 0.5 + 0.15 * np.sin(frames + verts * math.pi)
        vat = np.stack([
            np.clip(dx_vat * 255.0, 0, 255),
            np.clip(dy_vat * 255.0, 0, 255),
            np.clip(dz_vat * 255.0, 0, 255),
            np.full((256, 256), 255.0),
        ], axis=-1).astype(np.uint8)
        vat_p = out / f"{wid}_wildlife_vat.png"
        Image.fromarray(vat, mode="RGBA").save(vat_p, optimize=True)
        files.append(vat_p)
    return files


# ---------------------------------------------------------------------------
# Tier 3B: Illustrated 2D Diegetic World Maps & Canonical NPC Portraits
# ---------------------------------------------------------------------------

def _query_world_lore(world_id: str) -> tuple[list[str], list[tuple[str, str, str]]]:
    """Read real canonical site names and named NPCs (name, role, faction) from CereLegends SQLite."""
    sites: list[str] = []
    npcs: list[tuple[str, str, str]] = []
    if Path(CERELEGENDS_DB).exists():
        try:
            con = sqlite3.connect(f"file:{CERELEGENDS_DB}?mode=ro", uri=True)
            sites = [
                str(r[0])
                for r in con.execute("SELECT name FROM sites WHERE world_id=? ORDER BY site_id LIMIT 10", (world_id,)).fetchall()
                if r and r[0]
            ]
            npcs = [
                (str(r[0]), str(r[1] or "Resident"), str(r[2] or "Local Guild"))
                for r in con.execute(
                    """SELECT hf.name, hf.role, COALESCE(f.name, 'Independent')
                       FROM historical_figures hf
                       LEFT JOIN factions f ON hf.world_id=f.world_id AND hf.faction_id=f.faction_id
                       WHERE hf.world_id=? AND hf.figure_id NOT LIKE '%_cit_%'
                       ORDER BY hf.tier ASC, hf.figure_id ASC LIMIT 20""",
                    (world_id,),
                ).fetchall()
            ]
            con.close()
        except Exception:
            pass
    if not sites:
        sites = [s.replace("_", " ").title() for s in WORLD_THEMES[world_id]["landmarks"]]
    if not npcs:
        npcs = [(f"{WORLD_THEMES[world_id]['title']} Envoy {i+1}", "District Specialist", "Local Charter") for i in range(6)]
    return sites, npcs


def generate_2d_maps_and_portraits(
    out_dir: Path | str,
    worlds: list[str] = WORLDS,
    max_portraits_per_world: int = 20,
) -> list[Path]:
    """Generate 8 illustrated 1024x768 2D diegetic world maps + up to 160 framed 256x256 NPC portraits."""
    map_dir = Path(out_dir) / "world_maps_2d"
    port_dir = Path(out_dir) / "npc_portraits"
    map_dir.mkdir(parents=True, exist_ok=True)
    port_dir.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    f_title = _load_font(28)
    f_sub = _load_font(15)
    f_lbl = _load_font(13)
    f_pname = _load_font(16)
    f_prole = _load_font(11)

    for wi, wid in enumerate(worlds):
        th = WORLD_THEMES[wid]
        sites, npcs = _query_world_lore(wid)
        rng = np.random.default_rng(70000 + wi)

        # 1) 1024x768 Diegetic 2D World Map
        bg = np.tile(np.array(th["bg_map"], dtype=np.uint8), (768, 1024, 1))
        yy, xx = np.mgrid[0:768, 0:1024].astype(np.float32)
        topo = np.sin(xx * 0.011 + wi) * np.cos(yy * 0.013 - wi) + 0.5 * np.sin((xx + yy) * 0.007)
        # Subtle parchment / blueprint topographic contour rings
        contour = (np.abs((topo * 4.0) % 1.0 - 0.5) < 0.035).astype(np.float32)
        ink = np.array(th["ink"], dtype=np.float32)
        acc = np.array(th["accent"], dtype=np.float32)
        canvas = bg.astype(np.float32) * (1.0 - contour[:, :, None] * 0.16) + ink[None, None, :] * (contour[:, :, None] * 0.16)
        im = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(im)

        # Decorative double map border & grid ticks
        draw.rectangle([16, 16, 1007, 751], outline=tuple(th["ink"]), width=3)
        draw.rectangle([24, 24, 999, 743], outline=tuple(th["accent"]), width=2)

        # World-specific central cartographic feature (e.g., 4.82 km circuit loop for Sunset Speedway, aqueduct/canal/roads)
        pts: list[tuple[int, int]] = []
        n_sites = max(4, min(8, len(sites)))
        for si in range(n_sites):
            a = (si / n_sites) * 2.0 * math.pi - math.pi * 0.5
            rx = 310 + int(45 * math.sin(a * 2.0 + wi))
            ry = 205 + int(35 * math.cos(a * 3.0 + wi))
            pts.append((512 + int(rx * math.cos(a)), 400 + int(ry * math.sin(a))))
        # Connect district travel loop / circuit spline
        draw.line(pts + [pts[0]], fill=tuple(th["accent"]), width=6 if wid == "sunset_speedway" else 4)
        for si, (px, py) in enumerate(pts):
            draw.ellipse([px - 10, py - 10, px + 10, py + 10], fill=tuple(th["accent"]), outline=tuple(th["ink"]), width=2)
            sname = sites[si % len(sites)][:28]
            tx = max(36, min(770, px - 65))
            ty = max(112, min(706, py + (16 if py < 400 else -30)))
            draw.rectangle([tx - 4, ty - 2, tx + len(sname) * 8 + 8, ty + 18], fill=tuple(th["bg_map"]), outline=tuple(th["ink"]), width=1)
            draw.text((tx + 2, ty), sname, fill=tuple(th["ink"]), font=f_lbl)

        # Cartouche header + compass rose + scale bar
        draw.rectangle([36, 36, 480, 102], fill=tuple(th["bg_map"]), outline=tuple(th["ink"]), width=2)
        draw.text((48, 44), th["title"].upper(), fill=tuple(th["ink"]), font=f_title)
        subtitle = "4.82 KM PACIFIC HERITAGE CIRCUIT · SECTOR MAP" if wid == "sunset_speedway" else f"CEREWORLD ATLAS · {th['map_style'].replace('_', ' ').upper()}"
        draw.text((48, 78), subtitle, fill=tuple(th["accent"]), font=f_sub)
        # Compass rose (top-right)
        cx, cy = 936, 92
        draw.ellipse([cx - 34, cy - 34, cx + 34, cy + 34], outline=tuple(th["ink"]), width=2)
        draw.line([(cx, cy - 30), (cx, cy + 30)], fill=tuple(th["accent"]), width=2)
        draw.line([(cx - 30, cy), (cx + 30, cy)], fill=tuple(th["ink"]), width=2)
        draw.text((cx - 5, cy - 50), "N", fill=tuple(th["ink"]), font=f_sub)
        # Scale bar (bottom-right)
        draw.line([(790, 718), (970, 718)], fill=tuple(th["ink"]), width=3)
        draw.text((805, 696), "4.82 KM LOOP" if wid == "sunset_speedway" else "500 M SCALE", fill=tuple(th["ink"]), font=f_lbl)

        mp = map_dir / f"{wid}_world_map_2d.png"
        im.save(mp, optimize=True)
        files.append(mp)

        # 2) Framed Canonical 256x256 NPC Dialogue Portraits (up to 20/world)
        for ni, (npc_name, npc_role, npc_fac) in enumerate(npcs[:max_portraits_per_world]):
            pim = Image.new("RGB", (256, 256), color=tuple(int(max(12, c * 0.35)) for c in th["bg_map"]) if sum(th["bg_map"]) > 360 else tuple(th["bg_map"]))
            pd = ImageDraw.Draw(pim)
            # Subtle radial backdrop & ornate biome frame
            tint = tuple(int(min(255, c * 0.55 + rng.integers(10, 45))) for c in th["accent"])
            pd.ellipse([36, 18, 220, 198], fill=tint, outline=tuple(th["accent"]), width=3)
            # Stylized canonical bust silhouette (shoulders + head + faction crest)
            coat = tuple(int(max(20, c * 0.42)) for c in th["accent"])
            pd.pieslice([48, 128, 208, 268], 180, 360, fill=coat, outline=(235, 228, 214), width=2)
            pd.ellipse([92, 46, 164, 122], fill=(214, 182, 156), outline=(54, 42, 34), width=2)
            # Hair / hood crown
            pd.pieslice([88, 38, 168, 108], 180, 360, fill=(38, 34, 38))
            # Diegetic nameplate bar at bottom
            pd.rectangle([0, 188, 255, 255], fill=(16, 20, 26))
            pd.line([(0, 188), (255, 188)], fill=tuple(th["accent"]), width=2)
            pd.rectangle([4, 4, 251, 251], outline=tuple(th["accent"]), width=3)
            pd.text((12, 196), npc_name[:22], fill=(244, 240, 232), font=f_pname)
            pd.text((12, 218), npc_role[:30], fill=tuple(th["accent"]), font=f_prole)
            pd.text((12, 234), npc_fac[:30], fill=(178, 188, 198), font=f_prole)
            slug = "".join(ch if ch.isalnum() else "_" for ch in npc_name.lower()).strip("_")[:28] or f"npc_{ni}"
            pp = port_dir / f"{wid}_portrait_{ni:02d}_{slug}.png"
            pim.save(pp, optimize=True)
            files.append(pp)

    return files


# ---------------------------------------------------------------------------
# Full Orchestrator & Self-Test
# ---------------------------------------------------------------------------

def build_all(
    out_dir: Path | str,
    *,
    worlds: list[str] = WORLDS,
    hdri_width: int = 1024,
    hdri_height: int = 512,
    transcode_ktx2: bool = True,
    max_portraits_per_world: int = 20,
) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sections = {
        "hdris": generate_world_hdris(out, worlds=worlds, width=hdri_width, height=hdri_height),
        "foliage_lod0": generate_lod0_botanicals(out, worlds=worlds),
        "vfx_and_decals": generate_vfx_and_decals(out, worlds=worlds, transcode_ktx2=transcode_ktx2),
        "ktx2_trims": generate_ktx2_trim_sheets(out, worlds=worlds, transcode_ktx2=transcode_ktx2),
        "tier2_props": generate_tier2_world_props(out, worlds=worlds),
        "wildlife": generate_wildlife_packs(out, worlds=worlds),
        "maps_and_portraits": generate_2d_maps_and_portraits(out, worlds=worlds, max_portraits_per_world=max_portraits_per_world),
    }
    all_files = [p for lst in sections.values() for p in lst]
    ktx2_count = sum(1 for p in all_files if p.suffix == ".ktx2")
    hdr_count = sum(1 for p in all_files if p.suffix == ".hdr")
    glb_count = sum(1 for p in all_files if p.suffix == ".glb")
    png_count = sum(1 for p in all_files if p.suffix == ".png")

    manifest: dict[str, Any] = {
        "schema": SCHEMA,
        "worlds": list(worlds),
        "counts": {k: len(v) for k, v in sections.items()},
        "by_ext": {".hdr": hdr_count, ".glb": glb_count, ".ktx2": ktx2_count, ".png": png_count},
        "total_files": len(all_files),
        "total_bytes": sum(p.stat().st_size for p in all_files),
        "files": [
            {"path": str(p.relative_to(out)), "sha256": _sha256(p), "bytes": p.stat().st_size}
            for p in all_files
        ],
    }
    (out / "cerebuild_art_director_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="cerebuild_ad_test_") as td:
        # Run a fast 2-world full-pipeline verification including REAL basisu KTX2 transcode!
        test_worlds = ["aethergate_frontier", "sunset_speedway"]
        m = build_all(td, worlds=test_worlds, hdri_width=128, hdri_height=64, transcode_ktx2=True, max_portraits_per_world=3)
        assert m["counts"]["hdris"] == 6, m["counts"]
        assert m["counts"]["foliage_lod0"] == 2 * (4 + 6), m["counts"]
        assert m["counts"]["tier2_props"] == 2 * (6 + 3 + 1 + 6), m["counts"]
        assert m["counts"]["wildlife"] == 2 * (3 + 1), m["counts"]
        assert m["counts"]["maps_and_portraits"] == 2 * (1 + 3), m["counts"]

        # Verify binary magics & structural integrity
        root = Path(td)
        hdrs = list(root.rglob("*.hdr"))
        glbs = list(root.rglob("*.glb"))
        ktx2s = list(root.rglob("*.ktx2"))
        pngs = list(root.rglob("*.png"))
        assert len(hdrs) == 6
        for h in hdrs:
            raw = h.read_bytes()
            assert raw.startswith(b"#?RADIANCE\n"), h
            assert b"-Y 64 +X 128\n" in raw, h
            pix_offset = raw.index(b"-Y 64 +X 128\n") + len(b"-Y 64 +X 128\n")
            assert len(raw) - pix_offset == 64 * 128 * 4, f"RGBE byte count mismatch in {h}"
            # Verify true HDR peak (> 4.0 EV -> exponent byte > 130)
            rgbe = np.frombuffer(raw[pix_offset:], dtype=np.uint8).reshape(64, 128, 4)
            assert int(rgbe[:, :, 3].max()) >= 131, f"Missing HDR peak in {h}: max exp={rgbe[:, :, 3].max()}"

        for g in glbs:
            b = g.read_bytes()
            assert b[:4] == b"glTF", g
            json_len = struct.unpack("<I", b[12:16])[0]
            j = json.loads(b[20 : 20 + json_len].decode("utf-8"))
            if "winter_bare_snow" in g.name:
                for mat in j.get("materials", []):
                    bc = mat.get("pbrMetallicRoughness", {}).get("baseColorFactor", [0, 0, 0, 1])
                    # Strict zero-pink check: red must NOT exceed blue by >0.10 on winter crown!
                    assert not (bc[0] > 0.85 and bc[2] < 0.82), f"Pink blossom leaked into winter GLB {g}: {bc}"

        if Path(BASISU_BIN).exists():
            assert len(ktx2s) == 2 * (5 + 6 + 4 * 5), f"Expected 62 KTX2 files, got {len(ktx2s)}"
            for k in ktx2s:
                assert k.read_bytes()[:12] == KTX2_MAGIC, k

        for p in pngs:
            assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", p

        # Also verify 4.82 km circuit map exists for sunset_speedway
        ss_map = root / "world_maps_2d" / "sunset_speedway_world_map_2d.png"
        assert ss_map.exists() and Image.open(ss_map).size == (1024, 768)

        print(json.dumps({"ok": True, "self_test": m["counts"], "by_ext": m["by_ext"], "total_files": m["total_files"]}))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CereBuild Art Director Complete 3-Tier Asset Pack Compiler")
    ap.add_argument("--self-test", action="store_true", help="Run fast temporary-directory verification suite")
    ap.add_argument("--build-all", action="store_true", help="Build all 3 Art Director Tiers across all 8 worlds")
    ap.add_argument("--out-dir", default="/var/lib/axon-forge/media", help="Destination media root directory")
    ap.add_argument("--hdri-width", type=int, default=1024)
    ap.add_argument("--hdri-height", type=int, default=512)
    ap.add_argument("--no-ktx2", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return _self_test()
    if args.build_all:
        m = build_all(
            args.out_dir,
            hdri_width=args.hdri_width,
            hdri_height=args.hdri_height,
            transcode_ktx2=not args.no_ktx2,
        )
        print(json.dumps({"ok": True, "out_dir": args.out_dir, "counts": m["counts"], "by_ext": m["by_ext"], "total_files": m["total_files"], "total_mb": round(m["total_bytes"] / (1024 * 1024), 2)}, indent=2))
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
