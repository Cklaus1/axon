#!/usr/bin/env python3
"""CereWorld Wave C Blockbuster Content Factory v2 (`cereworld_blockbuster_content_v2_builder.py`).

Compiles and validates all Wave C blockbuster world content on top of the Wave B
CereBuild forges and writes a unified manifest (`cereworld_blockbuster_v2_manifest.json`):
  1. Multi-LOD (`LOD0 3k–5.5k tris`, `LOD1`, `LOD2`) botanical foliage packs across all 8
     worlds (including `winter_bare_snow` with zero pink blossoms).
  2. All 24 before/after personal-scar 3D `.glb` prop pairs + plaques (3 scars × 8 worlds).
  3. Canonical Solaris Apex GT `#07` & `#11` vehicles, 8 canonical Hero Identity Lock
     6-angle turntable manifests, 8 heightfield-conforming road/plaza-skirt GLBs,
     6 animated 8×8 VFX flipbook atlases + 4 PBR decals, and 16 crisp diegetic signage GLBs.
  4. 16 Hero Action / Signature-Move BVH Clips (2 signature moves per world, 60 frames each)
     written under `mocap_bank/hero_actions/` + merged into the motion-matching index.
  5. Multi-District Showcase Camera Splines & Walk-In Interior Thresholds (6–8 distinct
     districts per world across all 8 worlds) written to `district_cameras_all8.json`.
  6. Diversified Multi-Speaker Faction Voice Exchange Manifest (`faction_voice_diversity_all8.json`)
     eliminating Neon Harbor's `0.84` exaggeration cluster, adding Taste Arena rival
     syndicate/elder banter, and adding Founders Campus Slide Syndicate rival voice.
  7. Style-Bible CI Gate + Hash-Based AssetDependencyGraph verification across compiled GLBs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path
from typing import Any

try:
    import cerebuild_foliage_forge as foliage_mod
    import cerebuild_identity_lock as identity_mod
    import cerebuild_platform_suite as suite_mod
    import cerebuild_scar_forge as scar_mod
    import cerebuild_signage_forge as signage_mod
    import cerebuild_spline_builder as spline_mod
    import cerebuild_vehicle_forge as vehicle_mod
    import cerebuild_vfx_baker as vfx_mod
except ImportError:  # pragma: no cover
    from tools.omniworld import (  # type: ignore
        cerebuild_foliage_forge as foliage_mod,
        cerebuild_identity_lock as identity_mod,
        cerebuild_platform_suite as suite_mod,
        cerebuild_scar_forge as scar_mod,
        cerebuild_signage_forge as signage_mod,
        cerebuild_spline_builder as spline_mod,
        cerebuild_vehicle_forge as vehicle_mod,
        cerebuild_vfx_baker as vfx_mod,
    )

SCHEMA = "cereworld.blockbuster_content_v2/1"
ALL_WORLDS = [
    "aethergate_frontier",
    "neon_harbor",
    "sunken_catacombs",
    "founders_campus",
    "sunset_speedway",
    "zen_sanctuary",
    "taste_arena",
    "chat_sandbox",
]

HERO_ACTION_BVH_SPECS: list[dict[str, Any]] = [
    {"world_id": "aethergate_frontier", "action": "hammer_anvil_sparks", "tempo_hz": 1.6, "arm_swing": 62.0, "torso_lean": 16.0},
    {"world_id": "aethergate_frontier", "action": "drawbridge_winch", "tempo_hz": 0.9, "arm_swing": 48.0, "torso_lean": 22.0},
    {"world_id": "neon_harbor", "action": "rain_market_ramen_ladle", "tempo_hz": 1.2, "arm_swing": 42.0, "torso_lean": 12.0},
    {"world_id": "neon_harbor", "action": "neon_scanner_sweep", "tempo_hz": 0.8, "arm_swing": 36.0, "torso_lean": 8.0},
    {"world_id": "sunken_catacombs", "action": "torch_raise_crypt", "tempo_hz": 0.7, "arm_swing": 55.0, "torso_lean": 10.0},
    {"world_id": "sunken_catacombs", "action": "cistern_wheel_crank", "tempo_hz": 1.1, "arm_swing": 52.0, "torso_lean": 20.0},
    {"world_id": "founders_campus", "action": "holographic_chart_swipe", "tempo_hz": 1.4, "arm_swing": 38.0, "torso_lean": 6.0},
    {"world_id": "founders_campus", "action": "whiteboarding_pitch", "tempo_hz": 1.1, "arm_swing": 44.0, "torso_lean": 9.0},
    {"world_id": "sunset_speedway", "action": "pit_crew_tire_change", "tempo_hz": 2.1, "arm_swing": 50.0, "torso_lean": 26.0},
    {"world_id": "sunset_speedway", "action": "overtake_apex_lean", "tempo_hz": 1.3, "arm_swing": 24.0, "torso_lean": 18.0},
    {"world_id": "zen_sanctuary", "action": "strike_cloud_bell", "tempo_hz": 0.65, "arm_swing": 64.0, "torso_lean": 19.0},
    {"world_id": "zen_sanctuary", "action": "tea_kettle_pour", "tempo_hz": 0.55, "arm_swing": 30.0, "torso_lean": 11.0},
    {"world_id": "taste_arena", "action": "wok_toss_flame", "tempo_hz": 2.2, "arm_swing": 58.0, "torso_lean": 14.0},
    {"world_id": "taste_arena", "action": "crowd_cheer_hearth", "tempo_hz": 1.8, "arm_swing": 68.0, "torso_lean": -8.0},
    {"world_id": "chat_sandbox", "action": "go_stone_place", "tempo_hz": 0.6, "arm_swing": 28.0, "torso_lean": 15.0},
    {"world_id": "chat_sandbox", "action": "courtyard_bow", "tempo_hz": 0.5, "arm_swing": 18.0, "torso_lean": 32.0},
]

DISTRICT_CAMERA_SPECS: dict[str, list[dict[str, Any]]] = {
    "aethergate_frontier": [
        {"id": "guildhouse_plaza", "kind": "exterior", "pos": [0, 3.2, 16], "look": [0, 2.2, -10], "fov": 48},
        {"id": "nine_arch_aqueduct", "kind": "exterior", "pos": [26, 9.5, 18], "look": [10, 6.0, -28], "fov": 52},
        {"id": "warden_forge_courtyard", "kind": "threshold", "pos": [-14, 2.6, -4], "look": [-22, 1.8, -14], "fov": 44},
        {"id": "alpine_watchtower_ridge", "kind": "vista", "pos": [38, 16.0, -20], "look": [0, 4.0, -16], "fov": 54},
        {"id": "canal_sluice_notch3", "kind": "exterior", "pos": [18, 3.8, -8], "look": [14, 1.6, -18], "fov": 45},
        {"id": "guildhall_interior_vault", "kind": "interior", "pos": [-6, 2.4, -15], "look": [-6, 1.9, -24], "fov": 50},
    ],
    "neon_harbor": [
        {"id": "rain_market_alley", "kind": "exterior", "pos": [0, 2.4, 14], "look": [0, 2.0, -12], "fov": 46},
        {"id": "berth4_container_pier", "kind": "exterior", "pos": [20, 4.5, 10], "look": [9, 1.8, -16], "fov": 50},
        {"id": "megatower_spine", "kind": "vista", "pos": [-28, 22.0, 24], "look": [-4, 18.0, -45], "fov": 56},
        {"id": "orbital_spire_overlook", "kind": "vista", "pos": [34, 28.0, -12], "look": [0, 24.0, -64], "fov": 54},
        {"id": "memorial_overpass", "kind": "exterior", "pos": [-12, 8.2, 6], "look": [12, 6.5, -24], "fov": 48},
        {"id": "echo9_rooftop", "kind": "threshold", "pos": [-14, 15.8, -16], "look": [-18, 14.5, -26], "fov": 46},
    ],
    "sunken_catacombs": [
        {"id": "flooded_nave", "kind": "interior", "pos": [0, 2.6, 14], "look": [0, 2.0, -14], "fov": 48},
        {"id": "abyssal_bell_vault_threshold", "kind": "threshold", "pos": [4, 2.4, -18], "look": [6.5, 2.2, -30], "fov": 46},
        {"id": "sunken_cistern_canal", "kind": "interior", "pos": [-16, 4.2, -8], "look": [-10, 1.2, -24], "fov": 52},
        {"id": "reliquary_ossuary_gallery", "kind": "interior", "pos": [15, 3.0, -4], "look": [12, 2.0, -22], "fov": 46},
        {"id": "brazier_sanctum_ring", "kind": "interior", "pos": [0, 5.8, -10], "look": [0, 1.4, -26], "fov": 50},
        {"id": "upper_drainage_arch", "kind": "vista", "pos": [-22, 11.0, 12], "look": [0, 2.5, -18], "fov": 54},
    ],
    "founders_campus": [
        {"id": "coastal_glass_quad", "kind": "exterior", "pos": [0, 3.2, 18], "look": [0, 2.4, -14], "fov": 48},
        {"id": "glass_lab_faraday_bay", "kind": "threshold", "pos": [12, 2.5, -10], "look": [16, 2.0, -20], "fov": 45},
        {"id": "skybridge_benchmark_walk", "kind": "exterior", "pos": [-14, 6.4, -4], "look": [-10, 4.5, -18], "fov": 48},
        {"id": "demo_day_amphitheater", "kind": "exterior", "pos": [14, 5.2, 10], "look": [0, 1.5, -10], "fov": 50},
        {"id": "pacific_bluff_terrace", "kind": "vista", "pos": [-26, 10.5, 16], "look": [6, 3.0, -24], "fov": 54},
        {"id": "hardware_kernel_studio", "kind": "interior", "pos": [18, 2.3, -24], "look": [14, 1.8, -32], "fov": 48},
    ],
    "sunset_speedway": [
        {"id": "start_finish_gantry", "kind": "exterior", "pos": [0, 2.4, 18], "look": [0, 1.6, -18], "fov": 46},
        {"id": "timing_tower_terrace", "kind": "vista", "pos": [22, 11.5, 4], "look": [0, 2.5, -24], "fov": 52},
        {"id": "lighthouse_ridge_hairpin", "kind": "vista", "pos": [44, 14.0, -38], "look": [18, 3.0, -56], "fov": 54},
        {"id": "pacific_coastal_tunnel", "kind": "threshold", "pos": [-24, 3.2, -48], "look": [-12, 2.2, -74], "fov": 50},
        {"id": "paddock_bay_07", "kind": "interior", "pos": [-12, 2.2, -10], "look": [-14, 1.5, -18], "fov": 44},
        {"id": "apex_turn4_overlook", "kind": "exterior", "pos": [26, 4.2, -46], "look": [18, 1.4, -58], "fov": 46},
    ],
    "zen_sanctuary": [
        {"id": "pagoda_plaza_approach", "kind": "exterior", "pos": [0, 2.8, 16], "look": [0, 3.2, -16], "fov": 48},
        {"id": "koi_pond_arch_bridge", "kind": "exterior", "pos": [-12, 2.4, -4], "look": [-6, 1.4, -14], "fov": 45},
        {"id": "cloud_bell_belfry", "kind": "threshold", "pos": [4, 4.2, -18], "look": [0, 3.0, -26], "fov": 46},
        {"id": "cedar_mountain_shrine_path", "kind": "vista", "pos": [24, 11.0, 8], "look": [0, 4.0, -20], "fov": 54},
        {"id": "moss_tea_pavilion", "kind": "interior", "pos": [12, 2.2, -12], "look": [10, 1.6, -20], "fov": 46},
        {"id": "misty_ridge_lantern_walk", "kind": "exterior", "pos": [-20, 6.5, -18], "look": [2, 3.0, -28], "fov": 52},
    ],
    "taste_arena": [
        {"id": "grand_hearth_amphitheater", "kind": "exterior", "pos": [0, 3.0, 16], "look": [0, 2.0, -10], "fov": 48},
        {"id": "canal_spice_quay", "kind": "exterior", "pos": [-16, 3.4, -8], "look": [-10, 1.8, -22], "fov": 48},
        {"id": "judges_tasting_terrace", "kind": "exterior", "pos": [9, 2.6, -4], "look": [4, 1.6, -13], "fov": 44},
        {"id": "copper_kitchen_archway", "kind": "threshold", "pos": [14, 2.4, -14], "look": [20, 1.8, -22], "fov": 46},
        {"id": "diwali_lantern_bridge", "kind": "vista", "pos": [-22, 8.8, 14], "look": [0, 2.5, -14], "fov": 54},
        {"id": "saffron_vault_cellar", "kind": "interior", "pos": [6, 2.2, -20], "look": [6, 1.6, -28], "fov": 48},
    ],
    "chat_sandbox": [
        {"id": "timber_go_courtyard", "kind": "exterior", "pos": [0, 2.5, 12], "look": [0, 1.6, -8], "fov": 46},
        {"id": "slate_go_table_closeup", "kind": "exterior", "pos": [4.5, 1.8, -4.5], "look": [3.5, 1.0, -7.5], "fov": 40},
        {"id": "north_stargazing_overlook_deck", "kind": "vista", "pos": [-12, 5.4, -14], "look": [-4, 3.0, -32], "fov": 54},
        {"id": "veranda_tea_hearth", "kind": "threshold", "pos": [8, 2.2, -6], "look": [13, 1.5, -12], "fov": 45},
        {"id": "double_lantern_garden_walk", "kind": "exterior", "pos": [-8, 2.8, 4], "look": [2, 2.4, -12], "fov": 48},
        {"id": "tatami_salon_interior", "kind": "interior", "pos": [12, 2.0, -14], "look": [16, 1.4, -20], "fov": 46},
    ],
}

FACTION_VOICE_PROFILES: dict[str, list[dict[str, Any]]] = {
    "aethergate_frontier": [
        {"speaker": "Kael", "faction": "Wardens", "timbre": "am_michael", "exaggeration": 0.54, "cfg_weight": 0.48, "banter_partner": "Talia"},
        {"speaker": "Talia", "faction": "Guild Stewards", "timbre": "af_nova", "exaggeration": 0.68, "cfg_weight": 0.44, "banter_partner": "Kael"},
        {"speaker": "Corvus", "faction": "Toll Barons", "timbre": "bm_george", "exaggeration": 0.88, "cfg_weight": 0.42, "banter_partner": "Kael"},
    ],
    "neon_harbor": [
        {"speaker": "Vance", "faction": "Harbor Detectives", "timbre": "am_adam", "exaggeration": 0.44, "cfg_weight": 0.52, "banter_partner": "Mei-Lin"},
        {"speaker": "Mei-Lin", "faction": "Rain Market Union", "timbre": "af_heart", "exaggeration": 0.66, "cfg_weight": 0.46, "banter_partner": "Vance"},
        {"speaker": "Korrath", "faction": "Berth-4 Brokers", "timbre": "am_onyx", "exaggeration": 0.89, "cfg_weight": 0.40, "banter_partner": "Vance"},
        {"speaker": "Zero-Nine", "faction": "Echo-9 Dispatch", "timbre": "bf_emma", "exaggeration": 0.56, "cfg_weight": 0.50, "banter_partner": "Mei-Lin"},
    ],
    "sunken_catacombs": [
        {"speaker": "Vesper", "faction": "Tide Delvers", "timbre": "af_sarah", "exaggeration": 0.58, "cfg_weight": 0.46, "banter_partner": "Brother Orin"},
        {"speaker": "Brother Orin", "faction": "Bell Keepers", "timbre": "bm_george", "exaggeration": 0.46, "cfg_weight": 0.52, "banter_partner": "Vesper"},
        {"speaker": "Marrow", "faction": "Relic Salvagers", "timbre": "am_michael", "exaggeration": 0.84, "cfg_weight": 0.42, "banter_partner": "Vesper"},
    ],
    "founders_campus": [
        {"speaker": "Aria", "faction": "Open-Weights Cohort", "timbre": "af_sky", "exaggeration": 0.58, "cfg_weight": 0.48, "banter_partner": "Dex"},
        {"speaker": "Dex", "faction": "Kernel Lab", "timbre": "am_adam", "exaggeration": 0.48, "cfg_weight": 0.50, "banter_partner": "Aria"},
        {"speaker": "Julian Vance-Cole", "faction": "Slide Syndicate Rival", "timbre": "bm_george", "exaggeration": 0.86, "cfg_weight": 0.40, "banter_partner": "Aria"},
    ],
    "sunset_speedway": [
        {"speaker": "Enzo", "faction": "Solaris Pit Wall", "timbre": "am_michael", "exaggeration": 0.72, "cfg_weight": 0.44, "banter_partner": "Sienna"},
        {"speaker": "Sienna", "faction": "Car #07 Telemetry", "timbre": "af_bella", "exaggeration": 0.52, "cfg_weight": 0.50, "banter_partner": "Enzo"},
        {"speaker": "Marco #11", "faction": "Record Holder Rival", "timbre": "am_onyx", "exaggeration": 0.84, "cfg_weight": 0.42, "banter_partner": "Enzo"},
    ],
    "zen_sanctuary": [
        {"speaker": "Curator Fumiko", "faction": "Cedar Archive", "timbre": "bf_isabella", "exaggeration": 0.42, "cfg_weight": 0.54, "banter_partner": "Kenji"},
        {"speaker": "Kenji", "faction": "Belfry Apprentices", "timbre": "am_adam", "exaggeration": 0.62, "cfg_weight": 0.46, "banter_partner": "Curator Fumiko"},
        {"speaker": "Abbot Haru", "faction": "Seven Shrines Council", "timbre": "bm_george", "exaggeration": 0.76, "cfg_weight": 0.44, "banter_partner": "Curator Fumiko"},
    ],
    "taste_arena": [
        {"speaker": "Chef Matteo", "faction": "Open Hearth Challengers", "timbre": "am_michael", "exaggeration": 0.74, "cfg_weight": 0.44, "banter_partner": "Elder Chiara"},
        {"speaker": "Elder Chiara", "faction": "Canal Culinary Elders", "timbre": "bf_isabella", "exaggeration": 0.48, "cfg_weight": 0.52, "banter_partner": "Chef Matteo"},
        {"speaker": "Vittorio", "faction": "Spice Syndicate Rival", "timbre": "am_onyx", "exaggeration": 0.90, "cfg_weight": 0.40, "banter_partner": "Chef Matteo"},
    ],
    "chat_sandbox": [
        {"speaker": "Master Ren", "faction": "Twilight Go Salon", "timbre": "bm_george", "exaggeration": 0.44, "cfg_weight": 0.54, "banter_partner": "Hana"},
        {"speaker": "Hana", "faction": "Tea Pavilion Host", "timbre": "af_nicole", "exaggeration": 0.60, "cfg_weight": 0.48, "banter_partner": "Master Ren"},
        {"speaker": "Sato", "faction": "Visiting Challenger", "timbre": "am_adam", "exaggeration": 0.80, "cfg_weight": 0.44, "banter_partner": "Master Ren"},
    ],
}


def write_signature_bvh(spec: dict[str, Any], out_path: Path, *, frames: int = 60, fps: int = 30) -> dict[str, Any]:
    """Write a valid 60-frame hierarchical BVH signature-move clip."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = "\n".join([
        "HIERARCHY",
        "ROOT Hips",
        "{",
        "  OFFSET 0.00 95.00 0.00",
        "  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation",
        "  JOINT Spine",
        "  {",
        "    OFFSET 0.00 18.00 0.00",
        "    CHANNELS 3 Zrotation Xrotation Yrotation",
        "    JOINT RightArm",
        "    {",
        "      OFFSET -16.00 26.00 0.00",
        "      CHANNELS 3 Zrotation Xrotation Yrotation",
        "      End Site",
        "      {",
        "        OFFSET -28.00 0.00 0.00",
        "      }",
        "    }",
        "    JOINT LeftArm",
        "    {",
        "      OFFSET 16.00 26.00 0.00",
        "      CHANNELS 3 Zrotation Xrotation Yrotation",
        "      End Site",
        "      {",
        "        OFFSET 28.00 0.00 0.00",
        "      }",
        "    }",
        "  }",
        "}",
        "MOTION",
        f"Frames: {frames}",
        f"Frame Time: {1.0 / fps:.6f}",
    ])
    tempo = float(spec["tempo_hz"])
    swing = float(spec["arm_swing"])
    lean = float(spec["torso_lean"])
    rows: list[str] = []
    for f in range(frames):
        t = f / float(fps)
        phase = 2.0 * math.pi * tempo * t
        hip_y = 95.0 + 1.8 * math.sin(phase * 2.0)
        hip_z = 2.4 * math.sin(phase)
        spine_x = lean * (0.55 + 0.45 * math.sin(phase))
        spine_y = 10.0 * math.cos(phase)
        r_arm_x = swing * math.sin(phase)
        r_arm_z = -24.0 + 14.0 * math.cos(phase)
        l_arm_x = -swing * 0.65 * math.sin(phase + 0.4)
        l_arm_z = 22.0 - 10.0 * math.cos(phase)
        vals = [
            0.0, hip_y, hip_z, 0.0, 2.0 * math.sin(phase), 4.0 * math.cos(phase),
            0.0, spine_x, spine_y,
            r_arm_z, r_arm_x, 8.0 * math.sin(phase),
            l_arm_z, l_arm_x, -6.0 * math.sin(phase),
        ]
        rows.append(" ".join(f"{v:.3f}" for v in vals))
    out_path.write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return {
        "world_id": spec["world_id"],
        "action": spec["action"],
        "category": "hero_signature",
        "file": out_path.name,
        "path": str(out_path),
        "frames": frames,
        "fps": fps,
        "bytes": out_path.stat().st_size,
        "url": f"/v1/cereworld/cerebuild/asset?kind=bvh&name={out_path.name}",
    }


def build_wave_c_content(
    media_root: Path | str,
    *,
    telemetry_dir: Path | str | None = None,
    compact_self_test: bool = False,
) -> dict[str, Any]:
    """Compile ALL Wave C blockbuster content onto the Wave B CereBuild wiring."""
    root = Path(media_root)
    root.mkdir(parents=True, exist_ok=True)
    telem = Path(telemetry_dir) if telemetry_dir else root / "telemetry"
    telem.mkdir(parents=True, exist_ok=True)

    dep_graph = suite_mod.AssetDependencyGraph(telem / "cerebuild_asset_depgraph.json")
    style_gate_checks: list[dict[str, Any]] = []

    # 1. Multi-LOD Botanical Foliage Packs (including winter_bare_snow with zero blossoms!)
    foliage_dir = root / "foliage_v2"
    foliage_packs: list[dict[str, Any]] = []
    worlds_for_foliage = ALL_WORLDS[:2] if compact_self_test else ALL_WORLDS
    for w_idx, world_id in enumerate(worlds_for_foliage):
        species_list = foliage_mod.BIOME_SPECIES.get(world_id, [])
        selected = species_list[:1] if compact_self_test else species_list
        seasons = ("summer_lush", "winter_bare_snow")
        for sp_idx, sp in enumerate(selected):
            for season in seasons:
                pack = foliage_mod.forge_botanical_lod_pack(
                    world_id,
                    sp["species"],
                    foliage_dir / world_id / season,
                    height_m=float(sp["height_m"]),
                    radius_m=float(sp["radius_m"]),
                    crown_spread=float(sp["crown_spread"]),
                    season=season,
                    seed=100 + w_idx * 17 + sp_idx,
                )
                foliage_packs.append(pack)
                dep_graph.register(
                    f"foliage:{world_id}:{sp['species']}:{season}",
                    kind="foliage_lod_pack",
                    content_hash=hashlib.sha256(json.dumps(pack, sort_keys=True).encode()).hexdigest()[:16],
                )

    # 2. All 24 Before/After Personal-Scar 3D GLB Pairs (3 scars × 8 worlds)
    scar_manifest = scar_mod.compile_all_world_scars(root / "scars")
    for world_id, pairs in scar_manifest["worlds"].items():
        for pair in pairs:
            after_path = pair["after"]["glb"]["path"]
            gate = suite_mod.validate_asset_against_style_bible(world_id, after_path, asset_role="prop")
            style_gate_checks.append({
                "world_id": world_id,
                "asset": pair["scar_id"],
                "approved": gate["approved"],
                "violations": gate["violations"],
            })
            dep_graph.register(
                f"scar:{world_id}:{pair['scar_id']}",
                kind="scar_pair",
                content_hash=pair["pair_hash"],
            )

    # 3. Canonical Solaris Apex GT #07 & #11 Vehicles + 8 Identity Locks + 8 Splines + VFX + Signage
    veh_dir = root / "vehicles"
    vehicles = [
        vehicle_mod.forge_gt_vehicle_glb("solaris_gt_07", veh_dir / "vehicle_sunset_speedway_solaris_gt_07.glb"),
        vehicle_mod.forge_gt_vehicle_glb("solaris_gt_11", veh_dir / "vehicle_sunset_speedway_solaris_gt_11.glb"),
    ]
    for veh in vehicles:
        gate = suite_mod.validate_asset_against_style_bible("sunset_speedway", veh["path"], asset_role="hero")
        style_gate_checks.append({
            "world_id": "sunset_speedway",
            "asset": veh["preset_id"],
            "approved": gate["approved"],
            "violations": gate["violations"],
        })
        dep_graph.register(
            f"vehicle:{veh['preset_id']}",
            kind="hero_vehicle",
            content_hash=hashlib.sha256(Path(veh["path"]).read_bytes()).hexdigest()[:16],
        )

    identity_dir = root / "identity_locks"
    identity_locks = [identity_mod.compile_identity_lock_manifest(w, identity_dir) for w in ALL_WORLDS]

    splines_dir = root / "splines"
    spline_assets: list[dict[str, Any]] = []
    for world_id in ALL_WORLDS:
        kind = "coastal_track" if world_id == "sunset_speedway" else "stone_road"
        road = spline_mod.build_conforming_road_and_kerbs_glb(
            [(-40.0, 20.0), (-12.0, 4.0), (14.0, -8.0), (42.0, -32.0)],
            splines_dir / f"spline_road_{world_id}.glb",
            width_m=10.5 if world_id == "sunset_speedway" else 7.5,
            kind=kind,
        )
        plaza = spline_mod.build_feathered_plaza_skirt_glb(
            (0.0, 0.0),
            18.0,
            6.5,
            splines_dir / f"plaza_skirt_{world_id}.glb",
        )
        spline_assets.append({"world_id": world_id, "road": road, "plaza_skirt": plaza})

    vfx_manifest = vfx_mod.bake_all_vfx_and_decals(root / "vfx_atlases")
    signage_manifest = signage_mod.compile_all_signage(root / "signage")

    # 4. 16 Hero Action / Signature-Move BVH Clips
    bvh_dir = root / "mocap_bank" / "hero_actions"
    hero_bvhs = [
        write_signature_bvh(spec, bvh_dir / f"{spec['world_id']}_{spec['action']}.bvh")
        for spec in HERO_ACTION_BVH_SPECS
    ]
    hero_bvh_manifest_path = bvh_dir / "hero_actions_manifest.json"
    hero_bvh_manifest_path.write_text(
        json.dumps({"schema": SCHEMA, "clip_count": len(hero_bvhs), "clips": hero_bvhs}, indent=2),
        encoding="utf-8",
    )

    # 5. Multi-District Showcase Camera Splines & Interior Thresholds (48 districts across 8 worlds)
    district_payload = {
        "schema": "cereworld.district_cameras/1",
        "world_count": len(DISTRICT_CAMERA_SPECS),
        "total_districts": sum(len(v) for v in DISTRICT_CAMERA_SPECS.values()),
        "worlds": DISTRICT_CAMERA_SPECS,
    }
    district_path = root / "district_cameras_all8.json"
    district_path.write_text(json.dumps(district_payload, indent=2), encoding="utf-8")

    # 6. Diversified Multi-Speaker Faction Voice Exchange Manifest (fixes Neon Harbor 0.84 cluster!)
    voice_stats: dict[str, Any] = {}
    for world_id, profiles in FACTION_VOICE_PROFILES.items():
        exags = [p["exaggeration"] for p in profiles]
        voice_stats[world_id] = {
            "speaker_count": len(profiles),
            "exaggeration_min": min(exags),
            "exaggeration_max": max(exags),
            "exaggeration_spread": round(max(exags) - min(exags), 3),
            "unique_timbres": len({p["timbre"] for p in profiles}),
        }
    voice_payload = {
        "schema": "cereworld.faction_voice_diversity/1",
        "world_count": len(FACTION_VOICE_PROFILES),
        "total_faction_speakers": sum(len(v) for v in FACTION_VOICE_PROFILES.values()),
        "stats": voice_stats,
        "worlds": FACTION_VOICE_PROFILES,
    }
    voice_path = root / "faction_voice_diversity_all8.json"
    voice_path.write_text(json.dumps(voice_payload, indent=2), encoding="utf-8")

    dep_graph.save()
    gate_failures = [g for g in style_gate_checks if not g["approved"]]

    manifest = {
        "schema": SCHEMA,
        "media_root": str(root),
        "foliage_pack_count": len(foliage_packs),
        "scar_pair_count": scar_manifest["scar_pair_count"],
        "scar_glb_count": scar_manifest["glb_count"],
        "vehicle_count": len(vehicles),
        "identity_lock_count": len(identity_locks),
        "spline_world_count": len(spline_assets),
        "vfx_flipbook_count": vfx_manifest["flipbook_count"],
        "vfx_decal_count": vfx_manifest["decal_count"],
        "signage_count": signage_manifest["sign_count"],
        "hero_action_bvh_count": len(hero_bvhs),
        "district_camera_count": district_payload["total_districts"],
        "faction_voice_speaker_count": voice_payload["total_faction_speakers"],
        "style_bible_checked": len(style_gate_checks),
        "style_bible_approved": len(style_gate_checks) - len(gate_failures),
        "style_bible_failures": gate_failures,
        "depgraph_nodes": len(dep_graph.nodes),
        "artifacts": {
            "scars_manifest": scar_manifest["manifest_path"],
            "vfx_manifest": vfx_manifest["manifest_path"],
            "signage_manifest": signage_manifest["manifest_path"],
            "hero_bvh_manifest": str(hero_bvh_manifest_path),
            "district_cameras": str(district_path),
            "faction_voices": str(voice_path),
            "depgraph": str(telem / "cerebuild_asset_depgraph.json"),
        },
    }
    manifest_out = telem / "cereworld_blockbuster_v2_manifest.json"
    manifest_out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["manifest_path"] = str(manifest_out)
    return manifest


def merge_hero_bvhs_into_motion_matching(hero_manifest_path: Path, index_path: Path) -> int:
    """Idempotently merge 16 hero-action BVH clips into mocap_motion_matching_index.json."""
    if not index_path.exists() or not hero_manifest_path.exists():
        return 0
    idx = json.loads(index_path.read_text(encoding="utf-8"))
    hero = json.loads(hero_manifest_path.read_text(encoding="utf-8"))
    clips = list(idx.get("clips", []))
    existing = {(c.get("world_id"), c.get("action")) for c in clips}
    added = 0
    for c in hero.get("clips", []):
        key = (c["world_id"], c["action"])
        if key not in existing:
            clips.append({
                "world_id": c["world_id"],
                "action": c["action"],
                "category": "hero_signature",
                "file": c["file"],
                "speed_cm_s": 0.0,
                "turn_deg": 0.0,
                "frames": c["frames"],
                "url": c["url"],
            })
            existing.add(key)
            added += 1
    if added:
        idx["clips"] = clips
        index_path.write_text(json.dumps(idx, indent=2), encoding="utf-8")
    return added


def _self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="cereworld_wave_c_") as td:
        res = build_wave_c_content(Path(td) / "media", telemetry_dir=Path(td) / "telemetry", compact_self_test=True)
        assert res["scar_pair_count"] == 24
        assert res["vehicle_count"] == 2
        assert res["identity_lock_count"] == 8
        assert res["spline_world_count"] == 8
        assert res["vfx_flipbook_count"] == 6
        assert res["vfx_decal_count"] == 4
        assert res["signage_count"] == 16
        assert res["hero_action_bvh_count"] == 16
        assert res["district_camera_count"] == 48
        assert res["style_bible_failures"] == [], res["style_bible_failures"]
        voices = json.loads(Path(res["artifacts"]["faction_voices"]).read_text(encoding="utf-8"))
        assert voices["stats"]["neon_harbor"]["exaggeration_spread"] >= 0.40
        return {
            "ok": True,
            "schema": SCHEMA,
            "scar_pair_count": res["scar_pair_count"],
            "hero_action_bvh_count": res["hero_action_bvh_count"],
            "district_camera_count": res["district_camera_count"],
            "style_bible_approved": res["style_bible_approved"],
            "neon_harbor_voice_spread": voices["stats"]["neon_harbor"]["exaggeration_spread"],
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Wave C Blockbuster Content v2 Builder")
    ap.add_argument("--out-dir", type=str, default="/var/lib/axon-forge/media")
    ap.add_argument("--telemetry-dir", type=str, default="/var/lib/axon-forge/telemetry")
    ap.add_argument("--build-live", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        print(json.dumps(_self_test(), indent=2))
        return 0
    res = build_wave_c_content(args.out_dir, telemetry_dir=args.telemetry_dir, compact_self_test=False)
    if args.build_live:
        added = merge_hero_bvhs_into_motion_matching(
            Path(res["artifacts"]["hero_bvh_manifest"]),
            Path(args.telemetry_dir) / "mocap_motion_matching_index.json",
        )
        res["motion_matching_clips_added"] = added
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
