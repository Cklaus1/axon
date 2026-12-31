#!/usr/bin/env python3
"""CereWorld WorldBench v4.9 — 56-Gate / 73-Dimension Unified Executive Runner.

Unifies WorldBench v2 (Gates 1-8), WorldBench v3 (Gates 9-17), the 6-head neural
critic suite (Gate 18), the craft/soak/security suite (Gates 19-31), the
economy/liveops/seasonal suite (Gates 32-33), the multilingual voice
accent/codeswitch critic (Gate 34), the v3.6 content-depth/craft-ceiling,
progression-pacing/zero-dead-levels, and ethical lootbox/rarity gates (35-37),
the v3.7 art-compression/NAS provenance + AAA blockbuster core-loop and
retention/viral-platform gates (38-40), the v3.8 Layer-2 feel & acoustics
endgame gate (41), the v3.9 Layer-3 visual sim/radar & commerce/tournaments
gates (42-43), the v4.0 Layer-4 traversal/interiors/workshop/mutations &
dungeons/cache/WebGPU gates (44-45), the v4.1 Layer-5 embodied 3D/mobile/
netcode-voice & Stripe/GDPR/COPPA/anti-cheat gates (46-47), and the v4.2
Layer-6 ecology/scripting/cloudsave & adaptive music/postfx/cutscenes gates
(48-49), the v4.3 Layer-7 8-world feature placement MEL council gate (50),
the v4.4 AAA placed-feature content depth benchmark gate (51), the v4.5 AAA
blockbuster content depth target benchmark gate (52), and the v4.6 AAA map
topology/pacing/sightlines gate (53) into a single
70-Dimension, 11-Pillar, 6-World executive scorecard with an honest top-25 gap
backlog, 11 trained neural critic model metrics, and a clean Markdown dashboard.

Outputs (atomic, guarded by assert_safe_target) into --out-dir
(default /var/lib/axon-forge/benchmarks/gameworldbench):
  - worldbench_v3_full_report.json
  - aaa_53dim_full_scorecard.json (legacy name aaa_50dim_full_scorecard.json also written)
  - WORLDBENCH_V3_EXECUTIVE_REPORT.md
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cereworld_aaa_youtube_study_library import assert_safe_target  # noqa: E402

SCHEMA = "cereworld.worldbench_v3_full.v46"
BENCH_DIR = Path("/var/lib/axon-forge/benchmarks/gameworldbench")
V2_REPORT_PATH = BENCH_DIR / "worldbench_v2_gates_report.json"
V2_SCORECARD_PATH = BENCH_DIR / "aaa_16dim_world_scorecard.json"
DEFAULT_OUT_DIR = BENCH_DIR
GATE18_MANIFEST_PATH = Path("/var/lib/axon-forge/models/cereworld_6head_critics/manifest.json")

ALL_WORLDS: tuple[str, ...] = (
    "aethergate_frontier",
    "neon_harbor",
    "zen_sanctuary",
    "sunset_speedway",
    "sunken_catacombs",
    "chat_sandbox",
    "founders_campus",
    "taste_arena",
)

DIM_LABELS: dict[int, str] = {
    1: "world_scale_geography",
    2: "visual_art_biome_identity",
    3: "character_roster_closeup",
    4: "bestiary_boss_encounters",
    5: "narrative_dialogue_voice",
    6: "quests_missions_pacing",
    7: "core_gameplay_feel",
    8: "economy_loot_progression",
    9: "audio_adaptive_soundscape",
    10: "client_perf_sync_a11y",
    11: "architecture_prop_taxonomy",
    12: "pbr_shader_aaa_parity",
    13: "weather_volumetrics_cycle",
    14: "living_world_ai_traffic",
    15: "interactivity_interiors_verticality",
    16: "diegetic_lore_storytelling",
    17: "waveform_audio_music_craft",
    18: "foley_spatial_avsync_voice",
    19: "active_gameplay_combat_handling",
    20: "level_1_to_10_days_1_3_retention",
    21: "blind_narrative_choice_consequence",
    22: "beyond_aaa_epistemic_npc_society",
    23: "beyond_aaa_director_dynamic_world",
    24: "beyond_aaa_cocreation_rsi_velocity",
    25: "ux_controls_persistence_integrity",
    26: "social_multiplayer_liveops",
    27: "replayability_fun_emergence",
    28: "world_creator_studio_flexibility",
    # Dims 29-34: Gate 18 — 6-head neural critics
    29: "neural_motion_game_feel",
    30: "neural_av_sync_acoustics",
    31: "neural_3d_spatial_defect_free",
    32: "neural_player_flow_retention",
    33: "neural_lore_nli_voice_id",
    34: "neural_ux_legibility_affordance",
    # Dims 35-47: Gates 19-31 — craft / soak / security / device / marketplace
    35: "level_design_reachability_sightlines",
    36: "ai_skill_expression_ceiling",
    37: "cross_asset_cohesion_scale_unity",
    38: "long_session_memory_soak_stability",
    39: "netcode_anticheat_jitter_resilience",
    40: "full_accessibility_ergonomics",
    41: "tactile_physics_world_toybox",
    42: "streaming_bandwidth_compression",
    43: "multilingual_i18n_layout_resilience",
    44: "npc_prompt_security_human_calibration",
    45: "cross_device_hardware_input_matrix",
    46: "production_observability_slos",
    47: "marketplace_collusion_provenance",
    # Dims 48-49: Gates 32-33 — economy / liveops / seasonal
    48: "real_money_economy_liveops_cadence",
    49: "seasonal_holiday_coherence_localization",
    # Dim 50: Gate 34 — multilingual voice accent codeswitch
    50: "multilingual_voice_accent_codeswitch",
    # Dims 51-53: Gates 35-36 — content depth/craft ceiling + progression pacing
    51: "aaa_content_depth_inventory",
    52: "aaa_content_craft_ceiling",
    53: "progression_pacing_zero_dead_levels",
    # Dim 54: Gate 37 — ethical loot boxes / rarity compliance
    54: "ethical_lootbox_rarity_compliance",
    # Dims 55-57: Gates 38-40 — v3.7 art compression + AAA blockbuster systems
    55: "art_compression_nas_pareto",
    56: "aaa_blockbuster_core_loop",
    57: "aaa_retention_viral_platform",
    # Dim 58: Gate 41 — v3.8 Layer-2 feel & acoustics endgame
    58: "aaa_layer2_feel_acoustics_endgame",
    # Dims 59-60: Gates 42-43 — v3.9 Layer-3 visual sim, radar, commerce & tournaments
    59: "aaa_layer3_visual_sim_radar",
    60: "aaa_layer3_commerce_tournaments_achievements",
    # Dims 61-62: Gates 44-45 — v4.0 Layer-4 traversal, interiors, workshop, dungeons & WebGPU
    61: "aaa_layer4_traversal_interiors_workshop",
    62: "aaa_layer4_dungeons_cache_webgpu",
    # Dims 63-64: Gates 46-47 — v4.1 Layer-5 embodied 3D, mobile touch, netcode/voice & compliance/payouts
    63: "aaa_layer5_embodied3d_mobile_netcode",
    64: "aaa_layer5_payouts_compliance_anticheat",
    # Dims 65-66: Gates 48-49 — v4.2 Layer-6 ecology/scripting/cloudsave & adaptive music/postfx/cutscenes
    65: "aaa_layer6_ecology_scripting_cloudsave",
    66: "aaa_layer6_adaptive_music_postfx_cutscenes",
    # Dim 67: Gate 50 — v4.3 Layer-7 8-world feature placement MEL council
    67: "aaa_8world_feature_placement_mel_council",
    # Dim 68: Gate 51 — v4.4 AAA placed-feature content depth benchmark
    68: "aaa_placed_feature_content_depth",
    # Dim 69: Gate 52 — v4.5 AAA blockbuster content depth target benchmark
    69: "aaa_blockbuster_content_depth_target",
    # Dim 70: Gate 53 — v4.6 AAA map topology/pacing/sightlines
    70: "aaa_map_topology_pacing_sightlines",
    # Dim 71: Gate 54 — v4.7 Top-100 real-world 3D game QA (combat/death/bbox/stealth/race)
    71: "top100_realworld_3d_qa_combat_bbox",
    # Dim 72: Gate 55 — v4.8 Next Top-200 AAA world QA issues
    72: "next_top200_aaa_qa_issues",
    # Dim 73: Gate 56 — v4.9 Bible <-> World Parity & Story-to-Map Alignment
    73: "bible_world_parity_story_map_alignment",
    # Dims 74-77: Gates 57-60 — v5.0 4-Lens Blockbuster Suite (WorldBench v5.0)
    74: "game_designer_feel_sightlines_crosstalk",
    75: "art_director_composition_grounding_temporal",
    76: "critic_antislop_pacing_peak_moments",
    77: "tech_axongfx_tail_latency_abr_navsweep",
}

PILLARS: dict[str, list[int]] = {
    "graphics_visual_craft": [1, 2, 3, 11, 12, 13, 75],
    "audio_music_foley_voice": [9, 17, 18, 30, 50],
    "gameplay_l1_10_economy_ux": [4, 7, 8, 10, 19, 20, 25, 26, 27, 74],
    "narrative_dialogue_consequence": [5, 6, 16, 21, 33, 73, 76],
    "beyond_aaa_ai_rsi": [14, 15, 22, 23, 24],
    "world_creator_flexibility": [28],
    "neural_6head_critics": [29, 31, 32, 34],
    "craft_soak_security_scale": [35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47],
    "liveops_monetization_seasonal": [48, 49, 54],
    "content_depth_craft_pacing": [51, 52, 53, 68, 69],
    "aaa_blockbuster_platform_and_compression": [55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 70, 71, 72, 77],
}

GATE_META: list[dict[str, Any]] = [
    {"gate": 1, "name": "client_perf_frame_pacing", "suite": "v2", "dims": [10]},
    {"gate": 2, "name": "multiplayer_sync_concurrency", "suite": "v2", "dims": [26]},
    {"gate": 3, "name": "colorblind_accessibility", "suite": "v2", "dims": [10]},
    {"gate": 4, "name": "multiangle_360_biomes", "suite": "v2", "dims": [2, 13]},
    {"gate": 5, "name": "world_distinctness_anticlone", "suite": "v2", "dims": [1, 2, 3]},
    {"gate": 6, "name": "character_8angle_closeup", "suite": "v2", "dims": [3]},
    {"gate": 7, "name": "world_assets_and_pbr_shader_audit", "suite": "v2", "dims": [11, 12]},
    {"gate": 8, "name": "aaa_6gap_frontier_benches", "suite": "v2", "dims": [4, 5, 6, 7, 8, 16]},
    {"gate": 9, "name": "audio_music_foley_voice_v3", "suite": "v3", "dims": [17, 18]},
    {"gate": 10, "name": "active_gameplay_core_loop_v3", "suite": "v3", "dims": [19]},
    {"gate": 11, "name": "level_1_to_10_days_1_3_v3", "suite": "v3", "dims": [20]},
    {"gate": 12, "name": "blind_narrative_consequence_v3", "suite": "v3", "dims": [21]},
    {"gate": 13, "name": "beyond_aaa_epistemic_society_v3", "suite": "v3", "dims": [22]},
    {"gate": 14, "name": "beyond_aaa_director_cocreation_v3", "suite": "v3", "dims": [23, 24]},
    {"gate": 15, "name": "ux_controls_persistence_v3", "suite": "v3", "dims": [25]},
    {"gate": 16, "name": "social_multiplayer_liveops_v3", "suite": "v3", "dims": [26, 27]},
    {"gate": 17, "name": "world_creator_studio_flexibility_v3", "suite": "v3", "dims": [28]},
    {"gate": 18, "name": "neural_6head_specialized_critics_v3", "suite": "v3.2", "dims": [29, 30, 31, 32, 33, 34]},
    {"gate": 19, "name": "level_design_reachability_sightlines_v3", "suite": "v3.3", "dims": [35]},
    {"gate": 20, "name": "ai_skill_expression_ceiling_v3", "suite": "v3.3", "dims": [36]},
    {"gate": 21, "name": "cross_asset_cohesion_scale_unity_v3", "suite": "v3.3", "dims": [37]},
    {"gate": 22, "name": "long_session_memory_soak_stability_v3", "suite": "v3.3", "dims": [38]},
    {"gate": 23, "name": "netcode_anticheat_jitter_resilience_v3", "suite": "v3.3", "dims": [39]},
    {"gate": 24, "name": "full_accessibility_ergonomics_v3", "suite": "v3.3", "dims": [40]},
    {"gate": 25, "name": "tactile_physics_world_toybox_v3", "suite": "v3.3", "dims": [41]},
    {"gate": 26, "name": "streaming_bandwidth_compression_v3", "suite": "v3.3", "dims": [42]},
    {"gate": 27, "name": "multilingual_i18n_layout_resilience_v3", "suite": "v3.3", "dims": [43]},
    {"gate": 28, "name": "npc_prompt_security_human_calibration_v3", "suite": "v3.3", "dims": [44]},
    {"gate": 29, "name": "cross_device_hardware_input_matrix_v3", "suite": "v3.3", "dims": [45]},
    {"gate": 30, "name": "production_observability_slos_v3", "suite": "v3.3", "dims": [46]},
    {"gate": 31, "name": "marketplace_collusion_provenance_v3", "suite": "v3.3", "dims": [47]},
    {"gate": 32, "name": "real_money_economy_liveops_cadence_v3", "suite": "v3.4", "dims": [48]},
    {"gate": 33, "name": "seasonal_holiday_coherence_localization_v3", "suite": "v3.4", "dims": [49]},
    {"gate": 34, "name": "multilingual_voice_accent_codeswitch_v3", "suite": "v3.5", "dims": [50]},
    {"gate": 35, "name": "aaa_content_depth_and_craft_ceiling_v36", "suite": "v3.6", "dims": [51, 52]},
    {"gate": 36, "name": "progression_pacing_and_zero_dead_levels_v36", "suite": "v3.6", "dims": [53]},
    {"gate": 37, "name": "ethical_lootbox_rarity_and_compliance_v36", "suite": "v3.6", "dims": [54]},
    {"gate": 38, "name": "art_compression_nas_archevolve_v37", "suite": "v3.7", "dims": [55]},
    {"gate": 39, "name": "aaa_blockbuster_core_loop_v37", "suite": "v3.7", "dims": [56]},
    {"gate": 40, "name": "aaa_retention_viral_platform_v37", "suite": "v3.7", "dims": [57]},
    {"gate": 41, "name": "aaa_layer2_feel_acoustics_endgame_v38", "suite": "v3.8", "dims": [58]},
    {"gate": 42, "name": "aaa_layer3_visual_sim_radar_v39", "suite": "v3.9", "dims": [59]},
    {"gate": 43, "name": "aaa_layer3_commerce_tournaments_achievements_v39", "suite": "v3.9", "dims": [60]},
    {"gate": 44, "name": "aaa_layer4_traversal_interiors_workshop_v40", "suite": "v4.0", "dims": [61]},
    {"gate": 45, "name": "aaa_layer4_dungeons_cache_webgpu_v40", "suite": "v4.0", "dims": [62]},
    {"gate": 46, "name": "aaa_layer5_embodied3d_mobile_netcode_v41", "suite": "v4.1", "dims": [63]},
    {"gate": 47, "name": "aaa_layer5_payouts_compliance_anticheat_v41", "suite": "v4.1", "dims": [64]},
    {"gate": 48, "name": "aaa_layer6_ecology_scripting_cloudsave_v42", "suite": "v4.2", "dims": [65]},
    {"gate": 49, "name": "aaa_layer6_adaptive_music_postfx_cutscenes_v42", "suite": "v4.2", "dims": [66]},
    {"gate": 50, "name": "aaa_8world_feature_placement_mel_council_v43", "suite": "v4.3", "dims": [67]},
    {"gate": 51, "name": "aaa_placed_feature_content_depth_v44", "suite": "v4.4", "dims": [68]},
    {"gate": 52, "name": "aaa_blockbuster_content_depth_target_v45", "suite": "v4.5", "dims": [69]},
    {"gate": 53, "name": "aaa_map_topology_pacing_sightlines_v46", "suite": "v4.6", "dims": [70]},
    {"gate": 54, "name": "top100_realworld_3d_qa_combat_bbox_v47", "suite": "v4.7", "dims": [71]},
    {"gate": 55, "name": "next_top200_aaa_qa_issues_v48", "suite": "v4.8", "dims": [72]},
    {"gate": 56, "name": "bible_world_parity_story_map_alignment_v49", "suite": "v4.9", "dims": [73]},
    {"gate": 57, "name": "4lens_game_designer_feel_sightlines_crosstalk_v50", "suite": "v5.0", "dims": [74]},
    {"gate": 58, "name": "4lens_art_director_composition_grounding_temporal_v50", "suite": "v5.0", "dims": [75]},
    {"gate": 59, "name": "4lens_critic_antislop_pacing_peak_moments_v50", "suite": "v5.0", "dims": [76]},
    {"gate": 60, "name": "4lens_tech_axongfx_tail_latency_abr_navsweep_v50", "suite": "v5.0", "dims": [77]},
]

# Per-gate result key -> per-world dim key in each sub-suite's payload.
# v3 gates (9-17) use "dimNN_<name>"; craft gates (19-31) use "dimNN_<name>";
# economy gates (32-33) use "dimNN_<name>"; gate 18 uses "dimNN_neural_<name>".
V3_GATE_DIM_KEYS: dict[str, dict[int, str]] = {
    "gate_9": {17: "dim17_waveform_audio_music_craft", 18: "dim18_foley_spatial_avsync_voice"},
    "gate_10": {19: "dim19_active_gameplay_combat_handling"},
    "gate_11": {20: "dim20_level_1_to_10_days_1_3_retention"},
    "gate_12": {21: "dim21_blind_narrative_choice_consequence"},
    "gate_13": {22: "dim22_beyond_aaa_epistemic_npc_society"},
    "gate_14": {23: "dim23_beyond_aaa_director_dynamic_world", 24: "dim24_beyond_aaa_cocreation_rsi_velocity"},
    "gate_15": {25: "dim25_ux_controls_persistence_integrity"},
    "gate_16": {26: "dim26_social_multiplayer_liveops", 27: "dim27_replayability_fun_emergence"},
    "gate_17": {28: "dim28_world_creator_studio_flexibility"},
    "gate_18": {
        29: "dim29_neural_motion_game_feel",
        30: "dim30_neural_av_sync_acoustics",
        31: "dim31_neural_3d_spatial_defect_free",
        32: "dim32_neural_player_flow_retention",
        33: "dim33_neural_lore_nli_voice_id",
        34: "dim34_neural_ux_legibility_affordance",
    },
    "gate_19": {35: "dim35_level_design_reachability_sightlines"},
    "gate_20": {36: "dim36_ai_skill_expression_ceiling"},
    "gate_21": {37: "dim37_cross_asset_cohesion_scale_unity"},
    "gate_22": {38: "dim38_long_session_memory_soak_stability"},
    "gate_23": {39: "dim39_netcode_anticheat_jitter_resilience"},
    "gate_24": {40: "dim40_full_accessibility_ergonomics"},
    "gate_25": {41: "dim41_tactile_physics_world_toybox"},
    "gate_26": {42: "dim42_streaming_bandwidth_compression"},
    "gate_27": {43: "dim43_multilingual_i18n_layout_resilience"},
    "gate_28": {44: "dim44_npc_prompt_security_human_calibration"},
    "gate_29": {45: "dim45_cross_device_hardware_input_matrix"},
    "gate_30": {46: "dim46_production_observability_slos"},
    "gate_31": {47: "dim47_marketplace_collusion_provenance"},
    "gate_32": {48: "dim48_real_money_economy_liveops_cadence"},
    "gate_33": {49: "dim49_seasonal_holiday_coherence_localization"},
    "gate_34": {50: "dim50_multilingual_voice_accent_codeswitch"},
    "gate_35": {51: "dim51_aaa_content_depth_inventory", 52: "dim52_aaa_content_craft_ceiling"},
    "gate_36": {53: "dim53_progression_pacing_zero_dead_levels"},
    "gate_37": {54: "dim54_ethical_lootbox_rarity_compliance"},
    "gate_38": {55: "dim55_art_compression_nas_pareto"},
    "gate_39": {56: "dim56_aaa_core_loop"},
    "gate_40": {57: "dim57_aaa_retention_viral"},
    "gate_41": {58: "dim58_aaa_layer2_feel_acoustics_endgame"},
    "gate_42": {59: "dim59_layer3_visual_sim_radar"},
    "gate_43": {60: "dim60_layer3_commerce_tournaments_achievements"},
    "gate_44": {61: "dim61_layer4_traversal_interiors_workshop"},
    "gate_45": {62: "dim62_layer4_dungeons_cache_webgpu"},
    "gate_46": {63: "dim63_layer5_embodied3d_mobile_netcode"},
    "gate_47": {64: "dim64_layer5_payouts_compliance_anticheat"},
    "gate_48": {65: "dim65_layer6_ecology_scripting_cloudsave"},
    "gate_49": {66: "dim66_layer6_adaptive_music_postfx_cutscenes"},
    "gate_50": {67: "dim67_8world_placement_mel_council"},
    "gate_51": {68: "dim68_aaa_placed_feature_content_depth"},
    "gate_52": {69: "dim69_aaa_blockbuster_content_depth_target"},
    "gate_53": {70: "dim70_aaa_map_topology_pacing_sightlines"},
    "gate_54": {71: "dim71_top100_qa_score"},
    "gate_55": {72: "dim72_next_top200_qa_score"},
    "gate_56": {73: "dim73_bible_world_parity_score"},
    "gate_57": {74: "dim74_game_designer_feel_sightlines_crosstalk"},
    "gate_58": {75: "dim75_art_director_composition_grounding_temporal"},
    "gate_59": {76: "dim76_critic_antislop_pacing_peak_moments"},
    "gate_60": {77: "dim77_tech_axongfx_tail_latency_abr_navsweep"},
}

# Per-gate result key -> aggregate "mean_dimNN" key used when a sub-suite reports
# uniform per-world scores (craft/soak/security/economy gates share one score).
GATE_MEAN_KEYS: dict[str, int] = {
    "gate_19": 35, "gate_20": 36, "gate_21": 37, "gate_22": 38, "gate_23": 39,
    "gate_24": 40, "gate_25": 41, "gate_26": 42, "gate_27": 43, "gate_28": 44,
    "gate_29": 45, "gate_30": 46, "gate_31": 47, "gate_32": 48, "gate_33": 49,
    "gate_34": 50,
    "gate_35": 51,
    "gate_36": 53,
    "gate_37": 54,
    "gate_38": 55,
    "gate_39": 56,
    "gate_40": 57,
    "gate_41": 58,
    "gate_42": 59,
    "gate_43": 60,
    "gate_44": 61,
    "gate_45": 62,
    "gate_46": 63,
    "gate_47": 64,
    "gate_48": 65,
    "gate_49": 66,
    "gate_50": 67,
    "gate_51": 68,
    "gate_52": 69,
    "gate_53": 70,
    "gate_54": 71,
    "gate_55": 72,
    "gate_56": 73,
    "gate_57": 74,
    "gate_58": 75,
    "gate_59": 76,
    "gate_60": 77,
}

# Gate pass fields per suite shape.
GATE_PASS_KEYS: dict[str, list[str]] = {
    "passed": ["passed"],
    "gate_pass": ["gate_pass"],
    "worldbench": ["ok"],
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    assert_safe_target(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def _atomic_write_text(path: Path, text: str) -> None:
    assert_safe_target(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _run_v3_gates(
    worlds: tuple[str, ...],
    *,
    skip_ml: bool,
    skip_llm: bool,
    with_browser: bool,
) -> dict[str, Any]:
    """Execute all v3 suite gates (9-18, 19-31, 32-34, 35-36)."""
    t0 = time.perf_counter()
    results: dict[str, Any] = {"ok": True, "gates": {}}

    # Gates 9-17: existing v3 suite modules
    import cereworld_audio_worldbench_v3 as wav3
    results["gates"]["gate_9"] = wav3.run_audio_worldbench_v3(
        worlds, run_ml=not skip_ml, run_browser=with_browser
    )

    import cereworld_gameplay_l1_10_bench_v3 as g10v3
    results["gates"]["gate_10"] = g10v3.bench_active_gameplay_core_loop(worlds, run_browser=with_browser)
    results["gates"]["gate_11"] = g10v3.bench_level_1_to_10_days_1_3(worlds)

    import cereworld_narrative_beyond_aaa_v3 as nav3
    narr = nav3.run_narrative_beyond_aaa_v3(worlds, run_llm=not skip_llm)
    results["gates"]["gate_12"] = narr["gate_12"]
    results["gates"]["gate_13"] = narr["gate_13"]
    results["gates"]["gate_14"] = narr["gate_14"]

    import cereworld_ux_social_creator_v3 as ux3
    ux = ux3.run_ux_social_creator_v3(worlds, run_browser=with_browser)
    results["gates"]["gate_15"] = ux["gate_15"]
    results["gates"]["gate_16"] = ux["gate_16"]
    results["gates"]["gate_17"] = ux["gate_17"]

    # Gate 18: 6-head neural critics (skip_ml -> read manifest.json if present)
    if skip_ml:
        g18: dict[str, Any] = {"ok": False, "gate": 18, "skipped": True}
        if GATE18_MANIFEST_PATH.is_file():
            try:
                manifest = json.loads(GATE18_MANIFEST_PATH.read_text(encoding="utf-8"))
                g18 = {
                    "ok": True,
                    "gate": 18,
                    "gate_name": "neural_6head_specialized_critics_v3",
                    "skipped": True,
                    "loaded_from_manifest": str(GATE18_MANIFEST_PATH),
                    "models": manifest.get("models") or {},
                    "per_world": manifest.get("per_world") or {},
                    "overall_gate18_mean_100": manifest.get("overall_gate18_mean_100") or 0.0,
                    "passed": bool(manifest.get("passed", False)),
                }
            except (OSError, ValueError) as exc:
                g18["error"] = f"manifest unreadable: {exc}"
        results["gates"]["gate_18"] = g18
    else:
        import cereworld_6head_neural_critics_v3 as nc6
        results["gates"]["gate_18"] = nc6.eval_all_6_critics(worlds)

    # Gates 19-31: craft / soak / security / device / marketplace suite
    import cereworld_craft_soak_security_v3 as css
    css_res = css.run_craft_soak_security_v3(
        worlds, run_browser=with_browser, run_live_http=with_browser
    )
    for gkey in css_res:
        if gkey.startswith("gate_"):
            results["gates"][gkey] = css_res[gkey]

    # Gates 32-33: economy / liveops / seasonal suite
    import cereworld_economy_liveops_seasonal_v3 as econ
    econ_res = econ.run_economy_liveops_seasonal_v3(worlds)
    results["gates"]["gate_32"] = econ_res["gate_32"]
    results["gates"]["gate_33"] = econ_res["gate_33"]
    results["models"] = econ_res.get("models") or {}

    # Gate 34: multilingual voice accent codeswitch critic
    import cereworld_accent_codeswitch_critic_v3 as acs
    results["gates"]["gate_34"] = acs.run_accent_codeswitch_gate34(
        worlds, auto_train_if_missing=not skip_ml
    )

    # Gates 35-36: v3.6 content depth / craft ceiling + progression pacing / zero
    # dead levels. Wrapped so a missing or failing sub-suite never aborts the run
    # (each records a skipped/no-data payload and the scorecard falls back to 0).
    try:
        import cereworld_content_depth_craft_v36 as v36_dc
        results["gates"]["gate_35"] = v36_dc.run_gate35_audit(worlds)
    except Exception as exc:  # noqa: BLE001 - degrade gracefully
        results["gates"]["gate_35"] = {
            "gate": 35, "skipped": True, "error": str(exc),
            "per_world": {w: {} for w in worlds}, "honest_gaps": [],
        }

    try:
        import cereworld_progression_pacing_gate_v36 as v36_pp
        results["gates"]["gate_36"] = v36_pp.run_gate36_audit(worlds)
    except Exception as exc:  # noqa: BLE001 - degrade gracefully
        results["gates"]["gate_36"] = {
            "gate": 36, "skipped": True, "error": str(exc),
            "per_world": {w: {} for w in worlds}, "honest_gaps": [],
        }

    try:
        import cereworld_ethical_lootbox_gate_v36 as v36_el
        results["gates"]["gate_37"] = v36_el.run_gate37_audit(worlds=worlds)
    except Exception as exc:  # noqa: BLE001 - degrade gracefully
        results["gates"]["gate_37"] = {
            "gate": 37, "skipped": True, "error": str(exc),
            "per_world": {w: {} for w in worlds}, "honest_gaps": [],
        }

    try:
        import cereworld_art_compression_archevolve as art_comp
        results["gates"]["gate_38"] = art_comp.run_gate38_audit(worlds=worlds)
    except Exception as exc:  # noqa: BLE001 - degrade gracefully
        results["gates"]["gate_38"] = {
            "gate": 38, "skipped": True, "error": str(exc),
            "per_world": {w: {} for w in worlds}, "honest_gaps": [],
        }

    try:
        import cereworld_aaa_blockbuster_systems as blockbuster
        results["gates"]["gate_39"] = blockbuster.run_gate39_audit(worlds=worlds)
    except Exception as exc:  # noqa: BLE001 - degrade gracefully
        results["gates"]["gate_39"] = {
            "gate": 39, "skipped": True, "error": str(exc),
            "per_world": {w: {} for w in worlds}, "honest_gaps": [],
        }

    try:
        import cereworld_aaa_blockbuster_systems as blockbuster
        results["gates"]["gate_40"] = blockbuster.run_gate40_audit(worlds=worlds)
    except Exception as exc:  # noqa: BLE001 - degrade gracefully
        results["gates"]["gate_40"] = {
            "gate": 40, "skipped": True, "error": str(exc),
            "per_world": {w: {} for w in worlds}, "honest_gaps": [],
        }

    try:
        import cereworld_aaa_layer2_polish_endgame as layer2
        results["gates"]["gate_41"] = layer2.run_gate41_audit(worlds=worlds)
    except Exception as exc:  # noqa: BLE001 - degrade gracefully
        results["gates"]["gate_41"] = {
            "gate": 41, "skipped": True, "error": str(exc),
            "per_world": {w: {} for w in worlds}, "honest_gaps": [],
        }

    try:
        import cereworld_aaa_layer3_world_commerce as layer3
        results["gates"]["gate_42"] = layer3.run_gate42_audit(worlds=worlds)
    except Exception as exc:  # noqa: BLE001 - degrade gracefully
        results["gates"]["gate_42"] = {
            "gate": 42, "skipped": True, "error": str(exc),
            "per_world": {w: {} for w in worlds}, "honest_gaps": [],
        }

    try:
        import cereworld_aaa_layer3_world_commerce as layer3
        results["gates"]["gate_43"] = layer3.run_gate43_audit(worlds=worlds)
    except Exception as exc:  # noqa: BLE001 - degrade gracefully
        results["gates"]["gate_43"] = {
            "gate": 43, "skipped": True, "error": str(exc),
            "per_world": {w: {} for w in worlds}, "honest_gaps": [],
        }

    try:
        import cereworld_aaa_layer4_traversal_engine as layer4
        results["gates"]["gate_44"] = layer4.run_gate44_audit(worlds=worlds)
    except Exception as exc:  # noqa: BLE001 - degrade gracefully
        results["gates"]["gate_44"] = {
            "gate": 44, "skipped": True, "error": str(exc),
            "per_world": {w: {} for w in worlds}, "honest_gaps": [],
        }

    try:
        import cereworld_aaa_layer4_traversal_engine as layer4
        results["gates"]["gate_45"] = layer4.run_gate45_audit(worlds=worlds)
    except Exception as exc:  # noqa: BLE001 - degrade gracefully
        results["gates"]["gate_45"] = {
            "gate": 45, "skipped": True, "error": str(exc),
            "per_world": {w: {} for w in worlds}, "honest_gaps": [],
        }

    try:
        import cereworld_aaa_layer5_netcode_compliance as layer5
        results["gates"]["gate_46"] = layer5.run_gate46_audit(worlds=worlds)
    except Exception as exc:  # noqa: BLE001 - degrade gracefully
        results["gates"]["gate_46"] = {
            "gate": 46, "skipped": True, "error": str(exc),
            "per_world": {w: {} for w in worlds}, "honest_gaps": [],
        }

    try:
        import cereworld_aaa_layer5_netcode_compliance as layer5
        results["gates"]["gate_47"] = layer5.run_gate47_audit(worlds=worlds)
    except Exception as exc:  # noqa: BLE001 - degrade gracefully
        results["gates"]["gate_47"] = {
            "gate": 47, "skipped": True, "error": str(exc),
            "per_world": {w: {} for w in worlds}, "honest_gaps": [],
        }

    try:
        import cereworld_aaa_layer6_ecology_sdk_cinematics as layer6_eco
        results["gates"]["gate_48"] = layer6_eco.run_gate48_audit(worlds=worlds)
    except Exception as exc:  # noqa: BLE001 - degrade gracefully
        results["gates"]["gate_48"] = {
            "gate": 48, "skipped": True, "error": str(exc),
            "per_world": {w: {} for w in worlds}, "honest_gaps": [],
        }

    try:
        import cereworld_aaa_layer6_ecology_sdk_cinematics as layer6_eco
        results["gates"]["gate_49"] = layer6_eco.run_gate49_audit(worlds=worlds)
    except Exception as exc:  # noqa: BLE001 - degrade gracefully
        results["gates"]["gate_49"] = {
            "gate": 49, "skipped": True, "error": str(exc),
            "per_world": {w: {} for w in worlds}, "honest_gaps": [],
        }

    try:
        import cereworld_world_feature_placements as wfp
        results["gates"]["gate_50"] = wfp.run_gate50_audit(worlds=worlds)
    except Exception as exc:  # noqa: BLE001 - degrade gracefully
        results["gates"]["gate_50"] = {
            "gate": 50, "skipped": True, "error": str(exc),
            "per_world": {w: {} for w in worlds}, "honest_gaps": [],
        }

    try:
        import cereworld_world_feature_placements as wfp
        results["gates"]["gate_51"] = wfp.run_gate51_audit(worlds=worlds)
    except Exception as exc:  # noqa: BLE001 - degrade gracefully
        results["gates"]["gate_51"] = {
            "gate": 51, "skipped": True, "error": str(exc),
            "per_world": {w: {} for w in worlds}, "honest_gaps": [],
        }

    try:
        import cereworld_world_feature_placements as wfp
        results["gates"]["gate_52"] = wfp.run_gate52_audit(worlds=worlds)
    except Exception as exc:  # noqa: BLE001 - degrade gracefully
        results["gates"]["gate_52"] = {
            "gate": 52, "skipped": True, "error": str(exc),
            "per_world": {w: {} for w in worlds}, "honest_gaps": [],
        }

    try:
        import cereworld_world_feature_placements as wfp
        results["gates"]["gate_53"] = wfp.run_gate53_audit(worlds=worlds)
    except Exception as exc:  # noqa: BLE001 - degrade gracefully
        results["gates"]["gate_53"] = {
            "gate": 53, "skipped": True, "error": str(exc),
            "per_world": {w: {} for w in worlds}, "honest_gaps": [],
        }

    try:
        import cereworld_top100_qa_gate54 as qa54
        if qa54.DEFAULT_OUT_JSON.is_file() and not with_browser:
            results["gates"]["gate_54"] = json.loads(qa54.DEFAULT_OUT_JSON.read_text(encoding="utf-8"))
        else:
            results["gates"]["gate_54"] = qa54.run_gate54_audit(worlds=qa54.ALL_8_WORLDS, live_chrome=True)
    except Exception as exc:  # noqa: BLE001 - degrade gracefully
        results["gates"]["gate_54"] = {
            "gate": 54, "skipped": True, "error": str(exc),
            "per_world": {w: {} for w in worlds}, "honest_gaps": [],
        }

    try:
        import cereworld_top300_qa_gate55 as qa55
        if qa55.DEFAULT_OUT_JSON.is_file() and not with_browser:
            results["gates"]["gate_55"] = json.loads(qa55.DEFAULT_OUT_JSON.read_text(encoding="utf-8"))
        else:
            results["gates"]["gate_55"] = qa55.run_gate55_audit(worlds=qa55.ALL_8_WORLDS, live_chrome=with_browser)
    except Exception as exc:  # noqa: BLE001 - degrade gracefully
        results["gates"]["gate_55"] = {
            "gate": 55, "skipped": True, "error": str(exc),
            "per_world": {w: {} for w in worlds}, "honest_gaps": [],
        }

    try:
        import cereworld_worldbench_gate56_bible_parity as bp56
        results["gates"]["gate_56"] = bp56.run_gate56_audit(worlds=bp56.ALL_8_WORLDS, write_json=True)
    except Exception as exc:  # noqa: BLE001 - degrade gracefully
        results["gates"]["gate_56"] = {
            "gate": 56, "skipped": True, "error": str(exc),
            "per_world": {w: {} for w in worlds}, "honest_gaps": [],
        }

    try:
        import cereworld_blockbuster_4lens_bench as bl4
        _r4 = bl4.run_all_4lens(worlds=worlds, live=with_browser, write_json=True)
        for _gk in ("gate_57", "gate_58", "gate_59", "gate_60"):
            results["gates"][_gk] = _r4["gates"][_gk]
    except Exception as exc:  # noqa: BLE001 - degrade gracefully
        for _gn, _gd in ((57, 74), (58, 75), (59, 76), (60, 77)):
            results["gates"][f"gate_{_gn}"] = {
                "gate": _gn, "skipped": True, "error": str(exc),
                "per_world": {w: {} for w in worlds}, "honest_gaps": [],
                "mean_dim{_gd}": 0.0, "gate_pass": False,
            }

    results["wall_s"] = round(time.perf_counter() - t0, 2)
    return results


def _load_v2_data(
    *,
    reuse_v2: bool,
    run_v2_live: bool,
    worlds: tuple[str, ...],
) -> dict[str, Any]:
    """Load or execute WorldBench v2 data (16-Dim Scorecard & 8 Gates)."""
    if run_v2_live:
        import cereworld_worldbench_v2_gates as wb2
        return wb2.run_worldbench_v2_gates(worlds=worlds)

    if V2_REPORT_PATH.is_file():
        return json.loads(V2_REPORT_PATH.read_text(encoding="utf-8"))

    return {
        "ok": False,
        "gates": {},
        "aaa_16dim_scorecard": {"per_world": {}},
        "error": f"v2 report not found at {V2_REPORT_PATH}; use --run-v2-live to generate",
    }


def _gate_passed(gate_data: dict[str, Any]) -> bool | None:
    """Best-effort PASS/FAIL extraction across sub-suite return shapes."""
    for key in ("passed", "gate_pass", "ok"):
        if key in gate_data:
            return bool(gate_data[key])
    return None


def _extract_50dim_scorecard(
    v2_report: dict[str, Any],
    v3_results: dict[str, Any],
) -> dict[str, Any]:
    """Aggregate v2 (dims 1-16) + v3 (dims 17-57) into a unified scorecard."""
    v2_card = v2_report.get("aaa_16dim_scorecard") or v2_report.get("aaa_10dim_scorecard") or {}
    v2_gates = v2_report.get("gates") or {}
    v3_gates = v3_results.get("gates") or {}
    per_world: dict[str, Any] = {}

    for wid in ALL_WORLDS:
        dims: dict[int, float] = {i: 0.0 for i in range(1, max(DIM_LABELS) + 1)}
        gaps: list[str] = []
        world_gate_data: dict[int, Any] = {}

        # v2 dims 1-16
        v2_pw = (v2_card.get("per_world") or {}).get(wid) or {}
        v2_dims = v2_pw.get("dimensions") or {}
        for i in range(1, 17):
            dims[i] = float(v2_dims.get(DIM_LABELS.get(i, ""), 0.0) or 0.0)

        # v2 gate data + gaps
        for gate_num, gate_name in [
            (1, "client_perf_frame_pacing"),
            (2, "multiplayer_sync_concurrency"),
            (3, "colorblind_accessibility"),
            (4, "multiangle_360_biomes"),
            (5, "world_distinctness_anticlone"),
            (6, "character_8angle_closeup"),
            (7, "world_assets_and_pbr_shader_audit"),
            (8, "aaa_6gap_frontier_benches"),
        ]:
            gate_data = v2_gates.get(gate_name) or {}
            if gate_data:
                world_gate_data[gate_num] = gate_data
                gate_gaps = gate_data.get("honest_gaps") or []
                if isinstance(gate_gaps, list):
                    gaps.extend([f"[Gate {gate_num}] {g}" for g in gate_gaps if isinstance(g, str)])

        # v3 gates 9-33: per-gate dim key maps
        for gkey, dim_map in V3_GATE_DIM_KEYS.items():
            gate_data = v3_gates.get(gkey) or {}
            if not gate_data:
                continue
            gate_num = int(gkey.split("_")[1])
            world_gate_data[gate_num] = gate_data
            pw_data = (gate_data.get("per_world") or {}).get(wid) or {}
            for dim_num, pw_key in dim_map.items():
                val = pw_data.get(pw_key)
                if val is None:
                    mean_key = f"mean_dim{dim_num}"
                    val = gate_data.get(mean_key)
                dims[dim_num] = float(val or 0.0)
            for gap in pw_data.get("honest_gaps") or []:
                if isinstance(gap, str):
                    gaps.append(f"[Gate {gate_num}] {gap}")
            for gap in gate_data.get("honest_gaps") or []:
                if isinstance(gap, str):
                    gaps.append(f"[Gate {gate_num}] {gap}")
            for item in pw_data.get("missing_creator_superpowers") or []:
                if isinstance(item, str):
                    gaps.append(f"[Gate {gate_num}] missing_creator_superpower: {item}")

        composite = round(sum(dims.values()) / float(len(dims)), 1)
        per_world[wid] = {
            "dimensions": {DIM_LABELS[i]: dims[i] for i in range(1, max(DIM_LABELS) + 1)},
            "composite_50dim": composite,
            "honest_gaps": gaps,
            "gate_data": world_gate_data,
        }

    overall = round(
        sum(w["composite_50dim"] for w in per_world.values()) / max(len(per_world), 1), 1
    ) if per_world else 0.0

    return {
        "schema": "cereworld.aaa_50dim_full_scorecard.v37",
        "ts_utc": _utc_now(),
        "overall_composite_50dim": overall,
        "overall_composite_49dim": overall,  # backward-compat alias
        "dimensions_count": len(DIM_LABELS),
        "per_world": per_world,
    }


def _collect_neural_critic_models(
    v3_results: dict[str, Any],
    *,
    model_dir: Path,
    human_tom_res: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect all 11 trained neural critic model metrics (Gate 18: Models 1-6,
    Gate 28: Model 7, Gate 31: Model 8, Gate 32: Model 9, Gate 34: Model 10,
    Human-ToM: Model 11)."""
    v3_gates = v3_results.get("gates") or {}
    models: dict[str, Any] = {}

    # Models 1-6 from Gate 18
    g18 = v3_gates.get("gate_18") or {}
    for fname, meta in (g18.get("models") or {}).items():
        if not isinstance(meta, dict):
            continue
        models[fname] = {
            "gate": 18,
            "model_number": len(models) + 1,
            "dim": meta.get("dim"),
            "backbone": meta.get("backbone", ""),
            "val_roc_auc": meta.get("val_roc_auc", 0.0),
            "val_acc": meta.get("val_acc"),
            "checkpoint": meta.get("checkpoint") or str(model_dir / fname),
        }

    # Model 7 from Gate 28 (npc_prompt_guard_head.pt)
    g28 = v3_gates.get("gate_28") or {}
    guard = g28.get("npc_prompt_guard_model") or {}
    if guard:
        models["npc_prompt_guard_head.pt"] = {
            "gate": 28,
            "model_number": 7,
            "dim": 44,
            "backbone": "hash_text_features_mlp",
            "val_roc_auc": guard.get("val_roc_auc", 0.0),
            "val_acc": guard.get("val_acc_pct"),
            "redteam_block_pct": guard.get("redteam_block_pct"),
            "checkpoint": guard.get("checkpoint") or str(model_dir / "npc_prompt_guard_head.pt"),
        }

    # Model 8 from Gate 31 (market_collusion_head.pt)
    g31 = v3_gates.get("gate_31") or {}
    mkt = g31.get("market_collusion_model") or {}
    if mkt:
        models["market_collusion_head.pt"] = {
            "gate": 31,
            "model_number": 8,
            "dim": 47,
            "backbone": "trade_graph_features_mlp",
            "val_roc_auc": mkt.get("val_roc_auc", 0.0),
            "val_acc": mkt.get("val_acc_pct"),
            "checkpoint": mkt.get("checkpoint") or str(model_dir / "market_collusion_head.pt"),
        }

    # Model 9 from Gate 32 (liveops_offer_fatigue_head.pt)
    for fname, meta in (v3_results.get("models") or {}).items():
        if not isinstance(meta, dict):
            continue
        models[fname] = {
            "gate": 32,
            "model_number": 9,
            "dim": 48,
            "backbone": "offer_fatigue_features_mlp",
            "val_roc_auc": meta.get("val_roc_auc", 0.0),
            "val_acc": meta.get("val_acc"),
            "checkpoint": meta.get("path") or str(model_dir / fname),
        }

    # Model 10 from Gate 34 (accent_codeswitch_head.pt)
    g34 = v3_gates.get("gate_34") or {}
    acs_meta = g34.get("model_10") or {}
    if acs_meta:
        models["accent_codeswitch_head.pt"] = {
            "gate": 34,
            "model_number": 10,
            "dim": 50,
            "backbone": acs_meta.get("backbone", "accent_codeswitch_mlp"),
            "val_roc_auc": acs_meta.get("val_roc_auc", 0.0),
            "accent_macro_roc_auc": acs_meta.get("accent_macro_roc_auc", 0.0),
            "codeswitch_roc_auc": acs_meta.get("codeswitch_roc_auc", 0.0),
            "checkpoint": acs_meta.get("checkpoint") or str(model_dir / "accent_codeswitch_head.pt"),
        }

    # Model 11 from Human-ToM Mind Core (human_tom_mind_core.pt)
    if human_tom_res is not None:
        models["human_tom_mind_core.pt"] = {
            "gate": "Human-ToM",
            "model_number": 11,
            "dim": "social_attention_belief_intent",
            "backbone": "householder_social_attention_gru",
            "val_roc_auc": human_tom_res.get("metrics", {}).get("val_surprise_auc", 0.0),
            "val_goal_acc": human_tom_res.get("metrics", {}).get("val_goal_acc", 0.0),
            "causal_leak_max": human_tom_res.get("metrics", {}).get("causal_leak_max", 0.0),
            "latency_ms": human_tom_res.get("metrics", {}).get("latency_ms", 0.0),
            "checkpoint": str(model_dir / "human_tom_mind_core.pt"),
        }

    # Stable ordering: model number ascending
    return {k: v for k, v in sorted(models.items(), key=lambda kv: kv[1].get("model_number", 99))}


def _compute_pillar_rollups(scorecard: dict[str, Any]) -> dict[str, Any]:
    """Aggregate all dimensions into executive pillar rollups per world and overall."""
    per_world: dict[str, Any] = {}

    for wid, world_data in (scorecard.get("per_world") or {}).items():
        dims = world_data.get("dimensions") or {}
        pillars: dict[str, Any] = {}
        for pillar_name, dim_nums in PILLARS.items():
            pillar_scores = [float(dims.get(DIM_LABELS[d], 0.0) or 0.0) for d in dim_nums]
            pillars[pillar_name] = {
                "score_100": round(sum(pillar_scores) / max(len(pillar_scores), 1), 1),
                "dims": [DIM_LABELS[d] for d in dim_nums],
                "dim_count": len(dim_nums),
            }
        per_world[wid] = pillars

    overall: dict[str, Any] = {}
    for pillar_name in PILLARS:
        all_scores = [p[pillar_name]["score_100"] for p in per_world.values()]
        overall[pillar_name] = {
            "score_100": round(sum(all_scores) / max(len(all_scores), 1), 1),
            "dims": PILLARS[pillar_name],
        }

    return {"per_world": per_world, "overall": overall}


def _compute_remediation_targets(
    v3_results: dict[str, Any],
    scorecard: dict[str, Any],
    human_tom_res: dict[str, Any] | None = None,
    overrides: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute explicit Wave Remediation Targets tracking across all 6 worlds."""
    v3_gates = v3_results.get("gates") or {}

    targets: dict[str, Any] = {}

    # 1. audio_bgm_30s_and_foley_cohesion
    target_1_failed_worlds = []
    dim17_vals, dim18_vals, dim30_vals = [], [], []
    gap_hits = {"short_bgm_loops": 0, "low_zone_track_count": 0, "limited_sfx_catalog": 0}

    g9 = v3_gates.get("gate_9") or {}
    g18 = v3_gates.get("gate_18") or {}

    for wid in ALL_WORLDS:
        # Gate 9 checks
        g9_pw = (g9.get("per_world") or {}).get(wid) or {}
        d17 = float(g9_pw.get("dim17_waveform_audio_music_craft") or g9.get("mean_dim17") or 0.0)
        d18 = float(g9_pw.get("dim18_foley_spatial_avsync_voice") or g9.get("mean_dim18") or 0.0)
        dim17_vals.append(d17)
        dim18_vals.append(d18)

        world_gaps = [g for g in (g9_pw.get("honest_gaps") or []) if isinstance(g, str)]
        world_has_audio_gap = False
        for gap in world_gaps:
            if "short_bgm_loops" in gap:
                gap_hits["short_bgm_loops"] += 1
                world_has_audio_gap = True
            if "low_zone_track_count" in gap:
                gap_hits["low_zone_track_count"] += 1
                world_has_audio_gap = True
            if "limited_sfx_catalog" in gap:
                gap_hits["limited_sfx_catalog"] += 1
                world_has_audio_gap = True

        # Gate 18 Dim 30 check
        g18_pw = (g18.get("per_world") or {}).get(wid) or {}
        d30 = float(g18_pw.get("dim30_neural_av_sync_acoustics") or g18.get("mean_dim30") or 0.0)
        dim30_vals.append(d30)

        if d30 < 75.0 or world_has_audio_gap:
            target_1_failed_worlds.append(wid)

    worlds_passed_1 = 6 - len(target_1_failed_worlds)
    targets["audio_bgm_30s_and_foley_cohesion"] = {
        "worlds_passed": worlds_passed_1,
        "mean_dim17": round(sum(dim17_vals) / 6.0, 2),
        "mean_dim18": round(sum(dim18_vals) / 6.0, 2),
        "mean_dim30": round(sum(dim30_vals) / 6.0, 2),
        "status": "PASS" if worlds_passed_1 == 6 else "FAIL",
        "failed_worlds": target_1_failed_worlds,
        "gap_counts": gap_hits,
    }

    # 2. narrative_subtext_and_zero_lore_contradictions
    target_2_failed_worlds = []
    blind_critics = []
    total_lore_contradictions = 0

    g12 = v3_gates.get("gate_12") or {}
    for wid in ALL_WORLDS:
        g12_pw = (g12.get("per_world") or {}).get(wid) or {}
        blind_dict = g12_pw.get("blind_llm_critic") if isinstance(g12_pw.get("blind_llm_critic"), dict) else {}
        critic_val = float(
            blind_dict.get("mean_100")
            if blind_dict.get("mean_100") is not None
            else (g12_pw.get("blind_llm_critic_mean_100") or g12.get("mean_blind_llm_critic") or 0.0)
        )
        blind_critics.append(critic_val)

        # Gate 18 Dim 33 check
        g18_pw = (g18.get("per_world") or {}).get(wid) or {}
        lore_contradictions = int(g18_pw.get("lore_contradiction_count") or 0)
        total_lore_contradictions += lore_contradictions

        if critic_val < 70.0 or lore_contradictions > 0:
            target_2_failed_worlds.append(wid)

    worlds_passed_2 = 6 - len(target_2_failed_worlds)
    min_blind_critic = round(min(blind_critics), 2) if blind_critics else 0.0
    targets["narrative_subtext_and_zero_lore_contradictions"] = {
        "worlds_passed": worlds_passed_2,
        "min_blind_critic": min_blind_critic,
        "total_lore_contradictions": total_lore_contradictions,
        "status": "PASS" if worlds_passed_2 == 6 else "FAIL",
        "failed_worlds": target_2_failed_worlds,
    }

    # 3. motion_feel_hud_contrast_and_reload_persistence
    target_3_failed_worlds = []
    dim29_vals, dim34_vals = [], []
    reload_mismatches = 0

    g15 = v3_gates.get("gate_15") or {}
    for wid in ALL_WORLDS:
        # Dim 29 and Dim 34 from Gate 18
        g18_pw = (g18.get("per_world") or {}).get(wid) or {}
        d29 = float(g18_pw.get("dim29_neural_motion_game_feel") or g18.get("mean_dim29") or 0.0)
        d34 = float(g18_pw.get("dim34_neural_ux_legibility_affordance") or g18.get("mean_dim34") or 0.0)
        dim29_vals.append(d29)
        dim34_vals.append(d34)

        # Progression roundtrip from Gate 15
        g15_pw = (g15.get("per_world") or {}).get(wid) or {}
        roundtrip_ok = bool(g15_pw.get("progression_roundtrip_ok") if "progression_roundtrip_ok" in g15_pw else g15.get("progression_roundtrip_ok", False))
        if not roundtrip_ok:
            reload_mismatches += 1

        if d29 < 75.0 or d34 < 80.0 or not roundtrip_ok:
            target_3_failed_worlds.append(wid)

    worlds_passed_3 = 6 - len(target_3_failed_worlds)
    min_dim29 = round(min(dim29_vals), 2) if dim29_vals else 0.0
    min_dim34 = round(min(dim34_vals), 2) if dim34_vals else 0.0

    targets["motion_feel_hud_contrast_and_reload_persistence"] = {
        "worlds_passed": worlds_passed_3,
        "min_dim29": min_dim29,
        "min_dim34": min_dim34,
        "reload_mismatches": reload_mismatches,
        "status": "PASS" if worlds_passed_3 == 6 else "FAIL",
        "failed_worlds": target_3_failed_worlds,
    }

    # 4. npc_wall_occlusion_anti_xray (hard 3D wall-raycast + vision-cone + zero-telepathy check)
    try:
        import cereworld_npc_perception_los as npc_los
        los_res = npc_los.bench_npc_wall_occlusion_anti_xray()
        los_pass = bool(los_res.get("passed"))
        targets["npc_wall_occlusion_anti_xray"] = {
            "worlds_passed": len(ALL_WORLDS) if los_pass else 0,
            "score_100": float(los_res.get("score_100", 0.0)),
            "renderer_live_los_wired": bool(los_res.get("renderer_live_los_wired", False)),
            "checks": los_res.get("checks") or {},
            "status": "PASS" if los_pass else "FAIL",
        }
    except Exception as exc:
        targets["npc_wall_occlusion_anti_xray"] = {
            "worlds_passed": 0,
            "score_100": 0.0,
            "renderer_live_los_wired": False,
            "error": str(exc),
            "status": "FAIL",
        }

    # 5. spatial_analytics_flight_recorder (hard PostHog-for-3D-Worlds + 10Hz POV flight recorder check)
    try:
        import cereworld_spatial_analytics_engine as spatial_eng
        sp_res = spatial_eng.bench_spatial_analytics_and_flight_recorder()
        sp_pass = bool(sp_res.get("passed"))
        targets["spatial_analytics_flight_recorder"] = {
            "worlds_passed": len(ALL_WORLDS) if sp_pass else 0,
            "score_100": float(sp_res.get("score_100", 0.0)),
            "status": "PASS" if sp_pass else "FAIL",
            "extrapolated_mb_per_hr": sp_res.get("extrapolated_mb_per_hr"),
            "renderer_wired": bool(sp_res.get("renderer_wired", False)),
            "router_wired": bool(sp_res.get("router_wired", False)),
            "checks": sp_res.get("checks") or {},
        }
    except Exception as exc:
        targets["spatial_analytics_flight_recorder"] = {
            "worlds_passed": 0,
            "score_100": 0.0,
            "status": "FAIL",
            "extrapolated_mb_per_hr": None,
            "renderer_wired": False,
            "router_wired": False,
            "checks": {},
            "error": str(exc),
        }

    # 6. human_tom_mind_core (hard causal social-attention + belief/intent tracking check)
    if human_tom_res is not None:
        tom_pass = bool(human_tom_res.get("pass"))
        targets["human_tom_mind_core"] = {
            "worlds_passed": len(ALL_WORLDS) if tom_pass else 0,
            "score_100": float(human_tom_res.get("score_100", 0.0)),
            "status": "PASS" if tom_pass else "FAIL",
            "causal_leak_max": human_tom_res.get("metrics", {}).get("causal_leak_max", 0.0),
            "val_goal_acc": human_tom_res.get("metrics", {}).get("val_goal_acc", 0.0),
            "val_surprise_auc": human_tom_res.get("metrics", {}).get("val_surprise_auc", 0.0),
            "latency_ms": human_tom_res.get("metrics", {}).get("latency_ms", 0.0),
            "checks": human_tom_res.get("checks") or {},
        }
    else:
        targets["human_tom_mind_core"] = {
            "worlds_passed": 0,
            "score_100": 0.0,
            "status": "FAIL",
            "causal_leak_max": 0.0,
            "val_goal_acc": 0.0,
            "val_surprise_auc": 0.0,
            "latency_ms": 0.0,
            "checks": {},
            "error": "bench_human_tom_mind_core not executed",
        }

    # 7. living_avatar_pack (LOD + neural skeletal sim + living face/voice)
    try:
        from cereworld_hero_autolod_pipeline import run_self_test as lod_test
        from cereworld_living_face_and_voice_vc import run_self_test as face_test
        lod_res = lod_test()
        face_res = face_test()
        if overrides and "neural_skeletal_sim" in overrides:
            skel_res = overrides["neural_skeletal_sim"]
        else:
            from cereworld_neural_skeletal_sim import bench as skel_bench
            skel_res = skel_bench()
        pack_results = {
            "auto_lod_pipeline": lod_res,
            "neural_skeletal_sim": skel_res,
            "living_face_voice": face_res,
        }
        passed_count = 0
        for _name, res in pack_results.items():
            if int(res.get("WrongAcc", 1)) == 0:
                passed_count += 1
        score_100 = 100.0 if passed_count == 3 else round(100.0 * passed_count / 3.0, 1)
        targets["living_avatar_pack"] = {
            "worlds_passed": len(ALL_WORLDS) if passed_count == 3 else 0,
            "score_100": score_100,
            "passed_components": passed_count,
            "checks": {"passed": passed_count == 3, **pack_results},
            "status": "PASS" if score_100 == 100.0 else "FAIL",
        }
    except Exception as exc:
        targets["living_avatar_pack"] = {
            "worlds_passed": 0,
            "score_100": 0.0,
            "passed_components": 0,
            "checks": {},
            "status": "FAIL",
            "error": str(exc),
        }

    # 8. polyglot_babel_engine (30-language real-time native dub/subtitle routing)
    try:
        from cereworld_polyglot_babel_engine import bench_polyglot_babel
        babel_res = bench_polyglot_babel()
        babel_passed = bool(babel_res.get("passed"))
        metrics = babel_res.get("metrics") or {}
        targets["polyglot_babel_engine"] = {
            "worlds_passed": len(ALL_WORLDS) if babel_passed else 0,
            "score_100": float(babel_res.get("score_100", 0.0)),
            "status": "PASS" if babel_passed else "FAIL",
            "supported_languages": metrics.get("supported_languages"),
            "route_5_listeners_cpu_ms": metrics.get("route_5_listeners_cpu_ms"),
            "checks": babel_res.get("checks") or {},
        }
    except Exception as exc:
        targets["polyglot_babel_engine"] = {
            "worlds_passed": 0,
            "score_100": 0.0,
            "status": "FAIL",
            "supported_languages": None,
            "route_5_listeners_cpu_ms": None,
            "checks": {},
            "error": str(exc),
        }

    # 9. human_presence_pillars (proxemics, episodic memory, hand IK, duplex barge-in)
    try:
        from cereworld_human_presence_pillars import bench_human_presence
        presence_res = bench_human_presence()
        presence_passed = bool(presence_res.get("passed"))
        metrics = presence_res.get("metrics") or {}
        targets["human_presence_pillars"] = {
            "worlds_passed": len(ALL_WORLDS) if presence_passed else 0,
            "score_100": float(presence_res.get("score_100", 0.0)),
            "status": "PASS" if presence_passed else "FAIL",
            "hand_ik_error_m": metrics.get("hand_ik_error_m"),
            "barge_in_yield_ms": metrics.get("barge_in_yield_ms"),
            "checks": presence_res.get("checks") or {},
        }
    except Exception as exc:
        targets["human_presence_pillars"] = {
            "worlds_passed": 0,
            "score_100": 0.0,
            "status": "FAIL",
            "hand_ik_error_m": None,
            "barge_in_yield_ms": None,
            "checks": {},
            "error": str(exc),
        }

    # 10. cyber_living_media (living media robots, screens, transit stations)
    try:
        from cereworld_cyber_living_media import bench_cyber_living_media
        cyber_res = bench_cyber_living_media()
        cyber_passed = bool(cyber_res.get("passed"))
        targets["cyber_living_media"] = {
            "worlds_passed": len(ALL_WORLDS) if cyber_passed else 0,
            "score_100": float(cyber_res.get("score_100", 0.0)),
            "status": "PASS" if cyber_passed else "FAIL",
            "robot_count": cyber_res.get("robot_count"),
            "screen_count": cyber_res.get("screen_count"),
            "station_count": cyber_res.get("station_count"),
            "checks": cyber_res.get("checks") or {},
        }
    except Exception as exc:
        targets["cyber_living_media"] = {
            "worlds_passed": 0,
            "score_100": 0.0,
            "status": "FAIL",
            "robot_count": None,
            "screen_count": None,
            "station_count": None,
            "checks": {},
            "error": str(exc),
        }

    # 11. founders_campus_3d_conf (districts, matrix portals)
    try:
        from cereworld_founders_campus import bench_founders_campus
        founders_res = bench_founders_campus()
        founders_passed = bool(founders_res.get("passed"))
        targets["founders_campus_3d_conf"] = {
            "worlds_passed": len(ALL_WORLDS) if founders_passed else 0,
            "score_100": float(founders_res.get("score_100", 0.0)),
            "status": "PASS" if founders_passed else "FAIL",
            "districts": founders_res.get("districts"),
            "matrix_portals": founders_res.get("matrix_portals"),
            "checks": founders_res.get("checks") or {},
        }
    except Exception as exc:
        targets["founders_campus_3d_conf"] = {
            "worlds_passed": 0,
            "score_100": 0.0,
            "status": "FAIL",
            "districts": None,
            "matrix_portals": None,
            "checks": {},
            "error": str(exc),
        }

    # 12. onboarding_funnel_l1_to_l3 (homepage audit, MEL personas, council synthesis)
    try:
        from cereworld_onboarding_funnel_gauntlet import bench_onboarding_funnel
        onboarding_res = bench_onboarding_funnel()
        onboarding_passed = bool(onboarding_res.get("passed"))
        metrics = onboarding_res.get("metrics") or {}
        targets["onboarding_funnel_l1_to_l3"] = {
            "worlds_passed": metrics.get("core_worlds", 0) if onboarding_passed else 0,
            "score_100": float(onboarding_res.get("score_100", 0.0)),
            "status": "PASS" if onboarding_passed else "FAIL",
            "core_worlds": metrics.get("core_worlds"),
            "mel_personas": metrics.get("mel_personas"),
            "overall_nps": metrics.get("overall_nps"),
            "venture_city_score_100": metrics.get("venture_city_score_100"),
            "checks": onboarding_res.get("checks") or {},
        }
    except Exception as exc:
        targets["onboarding_funnel_l1_to_l3"] = {
            "worlds_passed": 0,
            "score_100": 0.0,
            "status": "FAIL",
            "core_worlds": None,
            "mel_personas": None,
            "overall_nps": None,
            "venture_city_score_100": None,
            "checks": {},
            "error": str(exc),
        }

    # 13. world_lab_cocreation (prototype duels, proposal board, co-creator leaderboard)
    try:
        from cereworld_world_lab import WorldLabStore, SEED_PROTOTYPE_DUELS, WORLDS as LAB_WORLDS
        lab = WorldLabStore(":memory:")
        try:
            worlds_seeded = sorted(SEED_PROTOTYPE_DUELS.keys())
            checks: dict[str, Any] = {}

            duels_cur = lab.conn.execute("SELECT duel_id, world_id FROM prototype_duels")
            seeded_duels = [dict(r) for r in duels_cur.fetchall()]
            seeded_worlds = sorted({d["world_id"] for d in seeded_duels})
            checks["all_core_worlds_seeded"] = seeded_worlds == sorted(LAB_WORLDS)

            author_id = "wb_v3_cocreator"
            vote_res = lab.vote_prototype("founders_campus", seeded_duels[0]["duel_id"], "a", author_id)
            checks["prototype_vote_awards_25"] = int(vote_res.get("points_awarded", 0)) == 25

            prop = lab.submit_proposal("founders_campus", author_id, "Worldbench Co-Creation Check", "Seeded proposal for worldbench verification")
            proposal_id = prop.get("proposal_id")
            checks["proposal_submitted"] = bool(proposal_id)

            lab.vote_proposal(proposal_id, "wb_v3_voter_1", "up")
            lab.vote_proposal(proposal_id, "wb_v3_voter_2", "up")

            ship_res = lab.mark_proposal_shipped(proposal_id, "wb_v3_god_mode", "Shipped by worldbench self-test")
            checks["shipped_status"] = ship_res.get("status") == "shipped"

            points = lab._get_player_points(author_id)
            cocreator_points_verified = int(points.get("total_points", 0))
            checks["co_creator_points_575"] = cocreator_points_verified == 575
            checks["shipped_proposal_count"] = int(points.get("proposals_shipped", 0)) == 1

            snapshot = lab.get_lab_snapshot("founders_campus")
            checks["credit_plaque_awarded"] = len(snapshot.get("credit_plaques") or []) == 1

            import tempfile
            with tempfile.TemporaryDirectory(prefix="wb_v3_packaging_") as tmpdir:
                pkg_lab = WorldLabStore(":memory:", bandit_db_path=str(Path(tmpdir) / "bandit.sqlite3"))
                try:
                    pkg_duel = pkg_lab.get_packaging_card_duel("founders_campus", "wb_v3_card_voter")
                    card_duel_ok = bool(
                        pkg_duel.get("card_a", {}).get("thumbnail_url")
                        and pkg_duel.get("card_b", {}).get("title")
                    )
                    suggestion = pkg_lab.suggest_packaging_variant(
                        "founders_campus",
                        "wb_v3_packaging_designer",
                        "thumbnail",
                        "PITCH LIVE IN 3D",
                        "apple_editorial",
                        "text",
                        out_dir=Path(tmpdir),
                    )
                    challenge_ok = bool(
                        suggestion.get("ok")
                        and suggestion.get("points_awarded") == 75
                        and suggestion.get("prize_tier") == "challenger_spawned"
                    )
                    variant_id = str((suggestion.get("arm") or {}).get("variant_id", ""))
                    bstore = pkg_lab._open_bandit()
                    try:
                        bstore._conn.execute(
                            """UPDATE packaging_arms
                               SET status='finalist', impressions=500, clicks=495,
                                   spawns=480, lv3_starts=460
                               WHERE world_id='founders_campus'
                                 AND arm_type='thumbnail' AND variant_id=?""",
                            (variant_id,),
                        )
                        bstore._conn.commit()
                    finally:
                        bstore.close()
                    prizes = pkg_lab.evaluate_packaging_co_creator_prizes("founders_campus")
                    awarded_tiers = {
                        str(item.get("prize_tier"))
                        for item in (prizes.get("newly_awarded") or [])
                        if item.get("suggested_by") == "wb_v3_packaging_designer"
                    }
                    checks["packaging_card_duel_and_prizes_ok"] = bool(
                        card_duel_ok
                        and challenge_ok
                        and {"top5_finalist", "bandit_winner"}.issubset(awarded_tiers)
                    )
                finally:
                    pkg_lab.conn.close()

            passed = bool(
                checks.get("all_core_worlds_seeded")
                and checks.get("prototype_vote_awards_25")
                and checks.get("proposal_submitted")
                and checks.get("shipped_status")
                and checks.get("co_creator_points_575")
                and checks.get("shipped_proposal_count")
                and checks.get("credit_plaque_awarded")
                and checks.get("packaging_card_duel_and_prizes_ok")
            )
        finally:
            lab.conn.close()

        targets["world_lab_cocreation"] = {
            "worlds_passed": len(LAB_WORLDS) if passed else 0,
            "score_100": 100.0 if passed else 0.0,
            "status": "PASS" if passed else "FAIL",
            "worlds_seeded": worlds_seeded,
            "cocreator_points_verified": cocreator_points_verified,
            "checks": checks,
        }
    except Exception as exc:
        targets["world_lab_cocreation"] = {
            "worlds_passed": 0,
            "score_100": 0.0,
            "status": "FAIL",
            "worlds_seeded": None,
            "cocreator_points_verified": None,
            "checks": {},
            "error": str(exc),
        }

    # 14. cinematic_trailer_growth_kit (10 image ads + real MP4 trailers)
    try:
        from cereworld_cinematic_trailer_creator import bench_cinematic_trailer_kit
        kit_res = bench_cinematic_trailer_kit()
        passed = bool(kit_res.get("passed") or kit_res.get("pass") or kit_res.get("WrongAcc", 1) == 0)
        targets["cinematic_trailer_growth_kit"] = {
            "worlds_passed": 6 if passed else 0,
            "score_100": float(kit_res.get("score_100") or (100.0 if passed else 0.0)),
            "status": "PASS" if passed else "FAIL",
            "counts": kit_res.get("counts") or {},
            "checks": kit_res.get("checks") or {},
        }
    except Exception as exc:
        targets["cinematic_trailer_growth_kit"] = {
            "worlds_passed": 0,
            "score_100": 0.0,
            "status": "FAIL",
            "counts": {},
            "checks": {},
            "error": str(exc),
        }

    # 15. thumbnail_ab_bandit_70 (70 real thumbnails + AB bandit routing)
    try:
        from cereworld_thumbnail_ab_bandit import bench_thumbnail_ab_bandit
        thumb_res = bench_thumbnail_ab_bandit()
        passed = bool(thumb_res.get("passed") or thumb_res.get("pass") or thumb_res.get("WrongAcc", 1) == 0)
        targets["thumbnail_ab_bandit_70"] = {
            "worlds_passed": 8 if passed else 0,
            "worlds_passed_max": 8,
            "score_100": float(thumb_res.get("score_100") or (100.0 if passed else 0.0)),
            "status": "PASS" if passed else "FAIL",
            "metrics": thumb_res.get("metrics") or {},
            "checks": thumb_res.get("checks") or {},
        }
    except Exception as exc:
        targets["thumbnail_ab_bandit_70"] = {
            "worlds_passed": 0,
            "score_100": 0.0,
            "status": "FAIL",
            "metrics": {},
            "checks": {},
            "error": str(exc),
        }

    # 16. friends_lounge_social (Aria privacy, opt-in matching, and invite links)
    try:
        from cereworld_friends_lounge import bench_friends_lounge
        lounge_res = bench_friends_lounge()
        passed = bool(
            lounge_res.get("passed")
            or lounge_res.get("pass")
            or lounge_res.get("WrongAcc", 1) == 0
        )
        targets["friends_lounge_social"] = {
            "worlds_passed": 1 if passed else 0,
            "score_100": float(lounge_res.get("score_100") or (100.0 if passed else 0.0)),
            "status": "PASS" if passed else "FAIL",
            "checks": lounge_res.get("checks") or {},
        }
    except Exception as exc:
        targets["friends_lounge_social"] = {
            "worlds_passed": 0,
            "score_100": 0.0,
            "status": "FAIL",
            "checks": {},
            "error": str(exc),
        }

    # 17. crafting_and_blueprints (Item/Gear crafting + 3D blueprint fabrication)
    try:
        from cereworld_crafting_blueprints import bench_crafting_blueprints
        craft_bp_res = bench_crafting_blueprints()
        cb_passed = bool(
            craft_bp_res.get("passed")
            or craft_bp_res.get("pass")
            or craft_bp_res.get("WrongAcc", 1) == 0
        )
        targets["crafting_and_blueprints"] = {
            "worlds_passed": craft_bp_res.get("worlds_covered", 0) if cb_passed else 0,
            "worlds_passed_max": 8,
            "score_100": float(craft_bp_res.get("score_100") or (100.0 if cb_passed else 0.0)),
            "status": "PASS" if cb_passed else "FAIL",
            "checks": craft_bp_res.get("checks") or {},
        }
    except Exception as exc:
        targets["crafting_and_blueprints"] = {
            "worlds_passed": 0,
            "worlds_passed_max": 8,
            "score_100": 0.0,
            "status": "FAIL",
            "checks": {},
            "error": str(exc),
        }

    return targets


def _collect_top_roi_backlog(
    v2_report: dict[str, Any],
    v3_results: dict[str, Any],
) -> list[dict[str, Any]]:
    """Collect all honest_gaps and missing_creator_superpowers across all gates
    and produce a prioritized top-25 ROI action backlog."""
    backlog: list[dict[str, Any]] = []

    v2_gates = v2_report.get("gates") or {}
    for gate_num, gate_name in [
        (1, "client_perf_frame_pacing"),
        (2, "multiplayer_sync_concurrency"),
        (3, "colorblind_accessibility"),
        (4, "multiangle_360_biomes"),
        (5, "world_distinctness_anticlone"),
        (6, "character_8angle_closeup"),
        (7, "world_assets_and_pbr_shader_audit"),
        (8, "aaa_6gap_frontier_benches"),
    ]:
        gate_data = v2_gates.get(gate_name) or {}
        for gap in gate_data.get("honest_gaps") or []:
            if isinstance(gap, str):
                backlog.append({
                    "gate": gate_num, "gate_name": gate_name, "gap": gap, "priority": 1,
                })

    v3_gates = v3_results.get("gates") or {}
    for gkey, dim_map in V3_GATE_DIM_KEYS.items():
        gate_num = int(gkey.split("_")[1])
        gate_name = GATE_META[gate_num - 1]["name"]
        gate_data = v3_gates.get(gkey) or {}
        if not gate_data:
            continue
        for wid, world_data in (gate_data.get("per_world") or {}).items():
            if not isinstance(world_data, dict):
                continue
            for gap in world_data.get("honest_gaps") or []:
                if isinstance(gap, str):
                    backlog.append({
                        "gate": gate_num, "gate_name": gate_name, "world": wid,
                        "gap": gap, "priority": 1,
                    })
            for item in world_data.get("missing_creator_superpowers") or []:
                if isinstance(item, str):
                    backlog.append({
                        "gate": gate_num, "gate_name": gate_name, "world": wid,
                        "gap": f"missing_creator_superpower: {item}", "priority": 2,
                    })
        # Suite-level gaps not tied to one world
        for gap in gate_data.get("honest_gaps") or []:
            if isinstance(gap, str):
                backlog.append({
                    "gate": gate_num, "gate_name": gate_name,
                    "gap": gap, "priority": 1,
                })

    gap_counts = Counter(item["gap"] for item in backlog)
    for item in backlog:
        item["frequency"] = gap_counts[item["gap"]]
        item["priority_score"] = 100 - (item["priority"] * 10) - (item["frequency"] * 2)

    backlog.sort(key=lambda x: x.get("priority_score", 0), reverse=True)
    return backlog[:25]


def _render_markdown_report(
    report: dict[str, Any],
    scorecard: dict[str, Any],
    pillars: dict[str, Any],
    models: dict[str, Any],
    backlog: list[dict[str, Any]],
) -> str:
    """Render the WORLDBENCH_V3_EXECUTIVE_REPORT.md dashboard."""
    lines: list[str] = []
    lines.append(f"# CereWorld WorldBench v4.8 — Executive Report")
    lines.append("")
    lines.append(f"- **Generated:** {report.get('ts_utc')}")
    lines.append(f"- **Schema:** {SCHEMA}")
    lines.append(
        f"- **Gates:** {len(GATE_META)} | **Dimensions:** {len(DIM_LABELS)} | "
        f"**Pillars:** {len(PILLARS)} | **Neural Critic Models:** {len(models)}"
    )
    lines.append(
        f"- **Overall {len(DIM_LABELS)}-Dim Composite:** "
        f"{scorecard.get('overall_composite_50dim', scorecard.get('overall_composite_49dim', 0.0))} / 100"
    )
    lines.append("")

    # 9-Pillar summary
    lines.append(f"## {len(PILLARS)}-Pillar Summary (overall)")
    lines.append("")
    lines.append("| Pillar | Score | Dims |")
    lines.append("|---|---|---|")
    for pname, pdata in (pillars.get("overall") or {}).items():
        lines.append(f"| {pname} | {pdata['score_100']} | {pdata['dim_count'] if 'dim_count' in pdata else len(pdata.get('dims', []))} |")
    lines.append("")

    # 6-World 50-Dim composite table
    lines.append(f"## 6-World {len(DIM_LABELS)}-Dimension Composite Scorecard")
    lines.append("")
    header = "| World | Composite | " + " | ".join(p for p in PILLARS) + " |"
    sep = "|---|---|" + "|".join(["---"] * len(PILLARS)) + "|"
    lines.append(header)
    lines.append(sep)
    for wid, wdata in (scorecard.get("per_world") or {}).items():
        pw_pillars = (pillars.get("per_world") or {}).get(wid) or {}
        cells = [str((pw_pillars.get(p) or {}).get("score_100", 0.0)) for p in PILLARS]
        lines.append(f"| {wid} | {wdata.get('composite_50dim', wdata.get('composite_49dim', 0.0))} | " + " | ".join(cells) + " |")
    lines.append("")

    # Full dimension grid
    lines.append(f"## {len(DIM_LABELS)}-Dimension Detail Grid")
    lines.append("")
    dim_header = "| World | " + " | ".join(f"{i}:{DIM_LABELS[i][:22]}" for i in range(1, max(DIM_LABELS) + 1)) + " |"
    lines.append(dim_header)
    lines.append("|" + "---|" * (max(DIM_LABELS) + 1))
    for wid, wdata in (scorecard.get("per_world") or {}).items():
        dims = wdata.get("dimensions") or {}
        cells = [str(dims.get(DIM_LABELS[i], 0.0)) for i in range(1, max(DIM_LABELS) + 1)]
        lines.append(f"| {wid} | " + " | ".join(cells) + " |")
    lines.append("")

    # 34-Gate PASS/FAIL table
    lines.append(f"## {len(GATE_META)}-Gate PASS / FAIL Table")
    lines.append("")
    lines.append("| Gate | Name | Suite | Status |")
    lines.append("|---|---|---|---|")
    for meta in GATE_META:
        gnum = meta["gate"]
        status = _gate_status(report, gnum)
        lines.append(f"| {gnum} | {meta['name']} | {meta['suite']} | {status} |")
    lines.append("")

    # Neural critic models ROC-AUC table
    lines.append("## 11 Neural Critic Models — ROC-AUC")
    lines.append("")
    lines.append("| # | Model | Gate | Dim | Backbone | Val ROC-AUC | Checkpoint |")
    lines.append("|---|---|---|---|---|---|---|")
    for fname, meta in models.items():
        lines.append(
            f"| {meta.get('model_number', '?')} | {fname} | {meta.get('gate', '?')} | "
            f"{meta.get('dim', '?')} | {meta.get('backbone', '')} | {meta.get('val_roc_auc', 0.0)} | "
            f"{meta.get('checkpoint', '')} |"
        )
    lines.append("")

    # Model #11 Human-ToM Mind Core summary line
    tom_res = report.get("human_tom_result") or {}
    tom_pass = "PASS" if tom_res.get("pass") else "FAIL"
    tom_score = tom_res.get("score_100", 0.0)
    tom_leak = tom_res.get("metrics", {}).get("causal_leak_max", 0.0)
    tom_goal_acc = tom_res.get("metrics", {}).get("val_goal_acc", 0.0)
    tom_auc = tom_res.get("metrics", {}).get("val_surprise_auc", 0.5)
    tom_latency = tom_res.get("metrics", {}).get("latency_ms", 0.0)
    lines.append(
        f"- Model #11 Human-ToM Mind Core: score_100={tom_score}, "
        f"pass/fail={tom_pass}, causal_leak_max={tom_leak}, "
        f"val_goal_acc={tom_goal_acc}, val_surprise_auc={tom_auc}, "
        f"latency_ms={tom_latency}"
    )
    lines.append("")

    remediation = report.get("remediation_targets") or {}
    if remediation:
        lines.append("## Wave Remediation Targets (Hard Regression Checks)")
        lines.append("")
        lines.append("| Target | Status | Worlds Passed | Details |")
        lines.append("|---|---|---|---|")
        for t_name, t_data in remediation.items():
            status = t_data.get("status", "FAIL")
            wp = t_data.get("worlds_passed", 0)
            if t_name == "audio_bgm_30s_and_foley_cohesion":
                detail = f"mean D17: {t_data.get('mean_dim17')}, mean D18: {t_data.get('mean_dim18')}, mean D30: {t_data.get('mean_dim30')}"
            elif t_name == "narrative_subtext_and_zero_lore_contradictions":
                detail = f"min blind critic: {t_data.get('min_blind_critic')}, total contradictions: {t_data.get('total_lore_contradictions')}"
            elif t_name == "motion_feel_hud_contrast_and_reload_persistence":
                detail = f"min D29: {t_data.get('min_dim29')}, min D34: {t_data.get('min_dim34')}, reload mismatches: {t_data.get('reload_mismatches')}"
            elif t_name == "npc_wall_occlusion_anti_xray":
                detail = f"score: {t_data.get('score_100')}, live_renderer_los: {t_data.get('renderer_live_los_wired')}"
            elif t_name == "spatial_analytics_flight_recorder":
                detail = f"score: {t_data.get('score_100')}, mb/hr: {t_data.get('extrapolated_mb_per_hr')}, renderer_wired: {t_data.get('renderer_wired')}, router_wired: {t_data.get('router_wired')}"
            elif t_name == "human_tom_mind_core":
                detail = f"score: {t_data.get('score_100')}, causal_leak: {t_data.get('causal_leak_max')}, goal_acc: {t_data.get('val_goal_acc')}, surprise_auc: {t_data.get('val_surprise_auc')}, latency: {t_data.get('latency_ms')}"
            elif t_name == "living_avatar_pack":
                detail = f"score: {t_data.get('score_100')}, passed_components: {t_data.get('passed_components')}"
            elif t_name == "polyglot_babel_engine":
                detail = f"score: {t_data.get('score_100')}, languages: {t_data.get('supported_languages')}, 5-listener CPU ms: {t_data.get('route_5_listeners_cpu_ms')}"
            elif t_name == "human_presence_pillars":
                detail = f"score: {t_data.get('score_100')}, hand_ik_error_m: {t_data.get('hand_ik_error_m')}, barge_in_yield_ms: {t_data.get('barge_in_yield_ms')}"
            elif t_name == "cyber_living_media":
                detail = f"score: {t_data.get('score_100')}, robots: {t_data.get('robot_count')}, screens: {t_data.get('screen_count')}, stations: {t_data.get('station_count')}"
            elif t_name == "founders_campus_3d_conf":
                detail = f"score: {t_data.get('score_100')}, districts: {t_data.get('districts')}, portals: {t_data.get('matrix_portals')}"
            elif t_name == "onboarding_funnel_l1_to_l3":
                detail = f"score: {t_data.get('score_100')}, core_worlds: {t_data.get('core_worlds')}, mel_personas: {t_data.get('mel_personas')}, nps: {t_data.get('overall_nps')}, venture_city: {t_data.get('venture_city_score_100')}"
            elif t_name == "world_lab_cocreation":
                detail = f"score: {t_data.get('score_100')}, worlds_seeded: {len(t_data.get('worlds_seeded') or [])}, co_creator_points: {t_data.get('cocreator_points_verified')}"
            elif t_name == "cinematic_trailer_growth_kit":
                detail = f"score: {t_data.get('score_100')}, ads: {t_data.get('counts', {}).get('ads', '?')}, trailers: {t_data.get('counts', {}).get('trailers', '?')}"
            elif t_name == "thumbnail_ab_bandit_70":
                detail = f"score: {t_data.get('score_100')}, thumbnails: {t_data.get('metrics', {}).get('total_thumbnails', '?')}, dhash_unique_ok: {(t_data.get('metrics', {}) or {}).get('all_unique_dhashes_ok', '?')}"
            elif t_name == "friends_lounge_social":
                check_count = len(t_data.get("checks") or {})
                detail = f"score: {t_data.get('score_100')}, checks: {check_count}"
            elif t_name == "crafting_and_blueprints":
                check_count = len(t_data.get("checks") or {})
                detail = f"score: {t_data.get('score_100')}, checks: {check_count}, worlds: {t_data.get('worlds_passed', '?')}/{t_data.get('worlds_passed_max', 8)}"
            else:
                detail = str(t_data)
            denominator = t_data.get("worlds_passed_max", 6)
            lines.append(f"| {t_name} | {status} | {wp}/{denominator} | {detail} |")
        lines.append("")

    # Top-25 prioritized honest gap backlog
    lines.append("## Top-25 Prioritized Honest Gap Backlog")
    lines.append("")
    lines.append("| # | Gate | World | Gap | Priority Score |")
    lines.append("|---|---|---|---|---|")
    for idx, item in enumerate(backlog, start=1):
        lines.append(
            f"| {idx} | {item.get('gate', '?')} | {item.get('world', 'global')} | "
            f"{item.get('gap', '')} | {item.get('priority_score', 0)} |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def _gate_status(report: dict[str, Any], gate_num: int) -> str:
    """PASS/FAIL/SKIP/NONE status for a gate from the full report."""
    gates = (report.get("gate_results") or {})
    # v2 gates keyed by name
    v2_names = {1: "client_perf_frame_pacing", 2: "multiplayer_sync_concurrency",
                3: "colorblind_accessibility", 4: "multiangle_360_biomes",
                5: "world_distinctness_anticlone", 6: "character_8angle_closeup",
                7: "world_assets_and_pbr_shader_audit", 8: "aaa_6gap_frontier_benches"}
    if gate_num in v2_names:
        gd = (gates.get("v2") or {}).get(v2_names[gate_num])
        if not gd:
            return "NO DATA"
        return "PASS" if gd.get("ok") or gd.get("passed") or gd.get("gate_pass") else "FAIL"
    gd = (gates.get("v3") or {}).get(f"gate_{gate_num}")
    if not gd:
        return "NO DATA"
    if gd.get("skipped"):
        return "SKIP"
    st = _gate_passed(gd)
    if st is None:
        return "NO DATA"
    return "PASS" if st else "FAIL"


def _run_self_test(out_dir: Path) -> int:
    """Fast (<5s) self-test: 69-dim aggregation, 11-pillar rollup, markdown render,
    atomic writes in a tempdir. No heavy ML/browser suites."""
    t0 = time.perf_counter()
    assert_safe_target(out_dir)

    fake_v2 = {
        "ok": True,
        "gates": {
            "client_perf_frame_pacing": {"ok": True, "honest_gaps": ["frame_pacing_jitter_12hz"]},
            "aaa_6gap_frontier_benches": {"ok": False, "honest_gaps": ["boss_silhouette_unclear"]},
        },
        "aaa_16dim_scorecard": {
            "per_world": {
                wid: {"dimensions": {DIM_LABELS[i]: 55.0 + i for i in range(1, 17)}}
                for wid in ALL_WORLDS
            },
        },
    }

    fake_gates: dict[str, Any] = {}
    for gkey, dim_map in V3_GATE_DIM_KEYS.items():
        gnum = int(gkey.split("_")[1])
        pw = {}
        for wid in ALL_WORLDS:
            pw[wid] = {k: 60.0 + (dim % 7) for dim, k in dim_map.items()}
            pw[wid]["honest_gaps"] = [f"{gkey}_gap_for_{wid}"]
        fake_gates[gkey] = {
            "gate": gnum,
            "passed": gnum % 2 == 1,
            "per_world": pw,
            "honest_gaps": [f"{gkey}_global_gap"],
        }

    fake_gates["gate_18"]["models"] = {
        f"head_{i}_neural_critic_head.pt": {
            "dim": 28 + i, "backbone": f"test_backbone_{i}",
            "val_roc_auc": 0.80 + i * 0.01, "val_acc": 0.85,
            "checkpoint": f"/models/head_{i}_neural_critic_head.pt",
        }
        for i in range(1, 7)
    }
    fake_gates["gate_28"]["npc_prompt_guard_model"] = {
        "val_roc_auc": 0.93, "val_acc_pct": 91.0, "checkpoint": "/models/npc_prompt_guard_head.pt",
    }
    fake_gates["gate_31"]["market_collusion_model"] = {
        "val_roc_auc": 0.91, "val_acc_pct": 89.0, "checkpoint": "/models/market_collusion_head.pt",
    }
    fake_gates["gate_34"] = {
        "gate": 34,
        "passed": True,
        "per_world": {wid: {"dim50_multilingual_voice_accent_codeswitch": 60.0 + (hash(wid) % 7)} for wid in ALL_WORLDS},
        "honest_gaps": ["gate_34_global_gap"],
        "model_10": {
            "backbone": "accent_codeswitch_mlp",
            "val_roc_auc": 0.94,
            "accent_macro_roc_auc": 0.88,
            "codeswitch_roc_auc": 0.91,
            "checkpoint": "/models/accent_codeswitch_head.pt",
        },
    }
    # v3.6/v3.7 gates 35-40: content depth / craft ceiling, progression pacing,
    # ethical lootboxes, art compression, and AAA blockbuster systems. Shape matches
    # each sub-suite's payloads (gate_pass + per_world dimNN_* keys) so aggregation
    # is exercised.
    fake_gates["gate_35"] = {
        "gate": 35,
        "gate_pass": True,
        "per_world": {
            wid: {
                "dim51_aaa_content_depth_inventory": 92.0 + (hash(wid) % 5),
                "dim52_aaa_content_craft_ceiling": 90.0 + (hash(wid) % 5),
                "honest_gaps": ["gate_35_gap_for_" + wid],
            }
            for wid in ALL_WORLDS
        },
        "honest_gaps": ["gate_35_global_gap"],
    }
    fake_gates["gate_36"] = {
        "gate": 36,
        "gate_pass": True,
        "per_world": {
            wid: {
                "dim53_progression_pacing_zero_dead_levels": 95.0 + (hash(wid) % 4),
                "honest_gaps": ["gate_36_gap_for_" + wid],
            }
            for wid in ALL_WORLDS
        },
        "honest_gaps": ["gate_36_global_gap"],
    }
    fake_gates["gate_37"] = {
        "gate": 37,
        "gate_pass": True,
        "per_world": {
            wid: {
                "dim54_ethical_lootbox_rarity_compliance": 92.0 + (hash(wid) % 5),
                "honest_gaps": ["gate_37_gap_for_" + wid],
            }
            for wid in ALL_WORLDS
        },
        "honest_gaps": ["gate_37_global_gap"],
    }
    fake_gates["gate_38"] = {
        "gate": 38,
        "gate_pass": True,
        "per_world": {
            wid: {
                "dim55_art_compression_nas_pareto": 91.0 + (hash(wid) % 5),
                "honest_gaps": ["gate_38_gap_for_" + wid],
            }
            for wid in ALL_WORLDS
        },
        "honest_gaps": ["gate_38_global_gap"],
    }
    fake_gates["gate_39"] = {
        "gate": 39,
        "gate_pass": True,
        "per_world": {
            wid: {
                "dim56_aaa_core_loop": 94.0 + (hash(wid) % 4),
                "honest_gaps": ["gate_39_gap_for_" + wid],
            }
            for wid in ALL_WORLDS
        },
        "honest_gaps": ["gate_39_global_gap"],
    }
    fake_gates["gate_40"] = {
        "gate": 40,
        "gate_pass": True,
        "per_world": {
            wid: {
                "dim57_aaa_retention_viral": 93.0 + (hash(wid) % 5),
                "honest_gaps": ["gate_40_gap_for_" + wid],
            }
            for wid in ALL_WORLDS
        },
        "honest_gaps": ["gate_40_global_gap"],
    }
    fake_gates["gate_41"] = {
        "gate": 41,
        "gate_pass": True,
        "per_world": {
            wid: {
                "dim58_aaa_layer2_feel_acoustics_endgame": 95.0 + (hash(wid) % 3),
                "honest_gaps": ["gate_41_gap_for_" + wid],
            }
            for wid in ALL_WORLDS
        },
        "honest_gaps": ["gate_41_global_gap"],
    }
    fake_gates["gate_42"] = {
        "gate": 42,
        "gate_pass": True,
        "per_world": {
            wid: {
                "dim59_layer3_visual_sim_radar": 95.0 + (hash(wid) % 3),
                "honest_gaps": ["gate_42_gap_for_" + wid],
            }
            for wid in ALL_WORLDS
        },
        "honest_gaps": ["gate_42_global_gap"],
    }
    fake_gates["gate_43"] = {
        "gate": 43,
        "gate_pass": True,
        "per_world": {
            wid: {
                "dim60_layer3_commerce_tournaments_achievements": 95.0 + (hash(wid) % 3),
                "honest_gaps": ["gate_43_gap_for_" + wid],
            }
            for wid in ALL_WORLDS
        },
        "honest_gaps": ["gate_43_global_gap"],
    }
    fake_gates["gate_44"] = {
        "gate": 44,
        "gate_pass": True,
        "per_world": {
            wid: {
                "dim61_layer4_traversal_interiors_workshop": 95.0 + (hash(wid) % 3),
                "honest_gaps": ["gate_44_gap_for_" + wid],
            }
            for wid in ALL_WORLDS
        },
        "honest_gaps": ["gate_44_global_gap"],
    }
    fake_gates["gate_45"] = {
        "gate": 45,
        "gate_pass": True,
        "per_world": {
            wid: {
                "dim62_layer4_dungeons_cache_webgpu": 95.0 + (hash(wid) % 3),
                "honest_gaps": ["gate_45_gap_for_" + wid],
            }
            for wid in ALL_WORLDS
        },
        "honest_gaps": ["gate_45_global_gap"],
    }
    fake_gates["gate_46"] = {
        "gate": 46,
        "gate_pass": True,
        "per_world": {
            wid: {
                "dim63_layer5_embodied3d_mobile_netcode": 96.0 + (hash(wid) % 3),
                "honest_gaps": ["gate_46_gap_for_" + wid],
            }
            for wid in ALL_WORLDS
        },
        "honest_gaps": ["gate_46_global_gap"],
    }
    fake_gates["gate_47"] = {
        "gate": 47,
        "gate_pass": True,
        "per_world": {
            wid: {
                "dim64_layer5_payouts_compliance_anticheat": 96.0 + (hash(wid) % 3),
                "honest_gaps": ["gate_47_gap_for_" + wid],
            }
            for wid in ALL_WORLDS
        },
        "honest_gaps": ["gate_47_global_gap"],
    }
    fake_gates["gate_48"] = {
        "gate": 48,
        "gate_pass": True,
        "per_world": {
            wid: {
                "dim65_layer6_ecology_scripting_cloudsave": 96.0 + (hash(wid) % 3),
                "honest_gaps": ["gate_48_gap_for_" + wid],
            }
            for wid in ALL_WORLDS
        },
        "honest_gaps": ["gate_48_global_gap"],
    }
    fake_gates["gate_49"] = {
        "gate": 49,
        "gate_pass": True,
        "per_world": {
            wid: {
                "dim66_layer6_adaptive_music_postfx_cutscenes": 96.0 + (hash(wid) % 3),
                "honest_gaps": ["gate_49_gap_for_" + wid],
            }
            for wid in ALL_WORLDS
        },
        "honest_gaps": ["gate_49_global_gap"],
    }
    fake_gates["gate_50"] = {
        "gate": 50,
        "gate_pass": True,
        "per_world": {
            wid: {
                "dim67_8world_placement_mel_council": 97.0 + (hash(wid) % 3),
                "honest_gaps": ["gate_50_gap_for_" + wid],
            }
            for wid in ALL_WORLDS
        },
        "honest_gaps": ["gate_50_global_gap"],
    }
    fake_gates["gate_51"] = {
        "gate": 51,
        "gate_pass": True,
        "per_world": {
            wid: {
                "dim68_aaa_placed_feature_content_depth": 95.0 + (hash(wid) % 3),
                "honest_gaps": ["gate_51_gap_for_" + wid],
            }
            for wid in ALL_WORLDS
        },
        "honest_gaps": ["gate_51_global_gap"],
    }
    fake_gates["gate_52"] = {
        "gate": 52,
        "gate_pass": True,
        "per_world": {
            wid: {
                "dim69_aaa_blockbuster_content_depth_target": 99.0 + (hash(wid) % 2),
                "honest_gaps": ["gate_52_gap_for_" + wid],
            }
            for wid in ALL_WORLDS
        },
        "honest_gaps": ["gate_52_global_gap"],
    }
    fake_gates["gate_53"] = {
        "gate": 53,
        "gate_pass": True,
        "per_world": {
            wid: {
                "dim70_aaa_map_topology_pacing_sightlines": 98.0 + (hash(wid) % 3),
                "honest_gaps": ["gate_53_gap_for_" + wid],
            }
            for wid in ALL_WORLDS
        },
        "honest_gaps": ["gate_53_global_gap"],
    }
    fake_gates["gate_54"] = {
        "gate": 54,
        "gate_pass": True,
        "per_world": {
            wid: {
                "dim71_top100_qa_score": 98.0,
                "honest_gaps": ["gate_54_gap_for_" + wid],
            }
            for wid in ALL_WORLDS
        },
        "honest_gaps": ["gate_54_global_gap"],
    }
    fake_gates["gate_55"] = {
        "gate": 55,
        "gate_pass": True,
        "per_world": {
            wid: {
                "dim72_next_top200_qa_score": 98.0,
                "honest_gaps": ["gate_55_gap_for_" + wid],
            }
            for wid in ALL_WORLDS
        },
        "honest_gaps": ["gate_55_global_gap"],
    }
    fake_gates["gate_56"] = {
        "gate": 56,
        "gate_pass": True,
        "per_world": {
            wid: {
                "dim73_bible_world_parity_score": 100.0,
                "honest_gaps": ["gate_56_gap_for_" + wid],
            }
            for wid in ALL_WORLDS
        },
        "honest_gaps": ["gate_56_global_gap"],
    }
    for _gnum, _dim in ((57, 74), (58, 75), (59, 76), (60, 77)):
        fake_gates[f"gate_{_gnum}"] = {
            "gate": _gnum,
            "gate_pass": True,
            "per_world": {
                wid: {
                    f"dim{_dim}_blk_score": 90.0 + (hash(wid) % 5),
                    "honest_gaps": [f"gate_{_gnum}_gap_for_{wid}"],
                }
                for wid in ALL_WORLDS
            },
            "honest_gaps": [f"gate_{_gnum}_global_gap"],
        }
    fake_v3 = {"ok": True, "gates": fake_gates, "models": {
        "liveops_offer_fatigue_head.pt": {
            "val_roc_auc": 0.95, "val_acc": 0.92, "path": "/models/liveops_offer_fatigue_head.pt",
        },
    }}

    scorecard = _extract_50dim_scorecard(fake_v2, fake_v3)
    assert scorecard["dimensions_count"] == len(DIM_LABELS)
    assert len(scorecard["per_world"]) == len(ALL_WORLDS)
    for wid, wdata in scorecard["per_world"].items():
        assert len(wdata["dimensions"]) == len(DIM_LABELS), f"{wid} missing dims"
        assert 0.0 <= wdata["composite_50dim"] <= 100.0

    pillars = _compute_pillar_rollups(scorecard)
    assert len(pillars["overall"]) == 11, "expected 11 pillars"
    covered_dims = sorted({d for plist in PILLARS.values() for d in plist})
    assert covered_dims == list(range(1, max(DIM_LABELS) + 1)), f"pillars must cover all dims, got {covered_dims}"
    # No duplicate dims across pillars
    dim_seen: set[int] = set()
    for plist in PILLARS.values():
        for d in plist:
            assert d not in dim_seen, f"dim {d} appears in multiple pillars"
            dim_seen.add(d)
    assert len(dim_seen) == sum(len(p) for p in PILLARS.values()), "pillar dim counts mismatch"
    for pname, pdata in pillars["overall"].items():
        assert 0.0 <= pdata["score_100"] <= 100.0, f"{pname} out of range"

    fake_tom_res = {
        "schema": "cereworld.human_tom_mind_core.v1",
        "pass": True,
        "score_100": 100.0,
        "trained_ckpt": False,
        "metrics": {
            "causal_leak_max": 0.0,
            "val_surprise_auc": 0.95,
            "val_goal_acc": 0.92,
            "latency_ms": 1.5,
        },
        "checks": {
            "causal_zero": True,
            "surprise_auc": True,
            "goal_inference": True,
            "latency": True,
            "schema": True,
        },
        "WrongAcc": 0,
    }

    models = _collect_neural_critic_models(
        fake_v3, model_dir=Path("/models"), human_tom_res=fake_tom_res
    )
    assert len(models) == 11, f"expected 11 models, got {len(models)}"
    assert [m["model_number"] for m in models.values()] == list(range(1, 12))
    for meta in models.values():
        assert 0.0 <= float(meta["val_roc_auc"]) <= 1.0

    backlog = _collect_top_roi_backlog(fake_v2, fake_v3)
    assert len(backlog) <= 25 and backlog, "backlog must be non-empty and <= 25"

    # Deterministic stand-in for the heavy CPU neural-skeletal-sim bench,
    # whose 2ms crowd-sim budget is host-speed dependent (not a language failure).
    fake_skel_res = {
        "schema": "cereworld.neural_skeletal_sim.v1",
        "loaded_checkpoint": True,
        "checkpoint": "/models/neural_skeletal_motion_prior.pt",
        "ckpt_metrics": {"held_out_mse": 2.3e-05, "WrongAcc": 0},
        "max_foot_ground_error_m": 0.0,
        "crowd_sim_ms": 0.05,
        "tier_counts": {"full_52bone_pd_ik": 6, "mid_17bone_procedural": 30, "far_gpu_instanced": 14},
        "score_100": 100.0,
        "passed": True,
        "WrongAcc": 0,
    }
    remediation = _compute_remediation_targets(
        fake_v3, scorecard, human_tom_res=fake_tom_res,
        overrides={"neural_skeletal_sim": fake_skel_res},
    )
    expected_targets = {
        "audio_bgm_30s_and_foley_cohesion",
        "narrative_subtext_and_zero_lore_contradictions",
        "motion_feel_hud_contrast_and_reload_persistence",
        "npc_wall_occlusion_anti_xray",
        "spatial_analytics_flight_recorder",
        "human_tom_mind_core",
        "living_avatar_pack",
        "polyglot_babel_engine",
        "human_presence_pillars",
        "cyber_living_media",
        "founders_campus_3d_conf",
        "onboarding_funnel_l1_to_l3",
        "world_lab_cocreation",
        "cinematic_trailer_growth_kit",
        "thumbnail_ab_bandit_70",
        "friends_lounge_social",
        "crafting_and_blueprints",
    }
    assert set(remediation.keys()) == expected_targets, f"missing targets: {expected_targets - set(remediation.keys())}"
    assert remediation["living_avatar_pack"]["score_100"] == 100.0
    assert remediation["living_avatar_pack"]["status"] == "PASS"
    assert remediation["polyglot_babel_engine"]["score_100"] == 100.0
    assert remediation["polyglot_babel_engine"]["status"] == "PASS"
    assert remediation["human_presence_pillars"]["score_100"] == 100.0
    assert remediation["human_presence_pillars"]["status"] == "PASS"
    assert remediation["cyber_living_media"]["score_100"] == 100.0
    assert remediation["cyber_living_media"]["status"] == "PASS"
    assert remediation["founders_campus_3d_conf"]["score_100"] == 100.0
    assert remediation["founders_campus_3d_conf"]["status"] == "PASS"
    assert remediation["onboarding_funnel_l1_to_l3"]["score_100"] == 100.0
    assert remediation["onboarding_funnel_l1_to_l3"]["status"] == "PASS"
    assert remediation["world_lab_cocreation"]["score_100"] == 100.0
    assert remediation["world_lab_cocreation"]["status"] == "PASS"
    assert remediation["cinematic_trailer_growth_kit"]["score_100"] == 100.0
    assert remediation["cinematic_trailer_growth_kit"]["status"] == "PASS"
    assert remediation["thumbnail_ab_bandit_70"]["score_100"] == 100.0
    assert remediation["thumbnail_ab_bandit_70"]["status"] == "PASS"
    assert remediation["friends_lounge_social"]["score_100"] == 100.0
    assert remediation["friends_lounge_social"]["status"] == "PASS"
    assert remediation["crafting_and_blueprints"]["score_100"] == 100.0
    assert remediation["crafting_and_blueprints"]["status"] == "PASS"
    assert remediation["crafting_and_blueprints"]["worlds_passed"] == 8

    report = {
        "schema": SCHEMA,
        "ts_utc": _utc_now(),
        "gate_results": {"v2": fake_v2["gates"], "v3": fake_gates},
        "remediation_targets": remediation,
        "human_tom_result": fake_tom_res,
    }
    md = _render_markdown_report(report, scorecard, pillars, models, backlog)
    assert "Model #11 Human-ToM Mind Core" in md
    assert "# CereWorld WorldBench v4.8" in md
    assert "## 11-Pillar Summary" in md
    assert f"## {len(GATE_META)}-Gate PASS / FAIL Table" in md
    assert "aaa_content_depth_and_craft_ceiling_v36" in md
    assert "progression_pacing_and_zero_dead_levels_v36" in md
    assert "ethical_lootbox_rarity_and_compliance_v36" in md
    assert "art_compression_nas_archevolve_v37" in md
    assert "aaa_blockbuster_core_loop_v37" in md
    assert "aaa_retention_viral_platform_v37" in md
    assert "aaa_layer2_feel_acoustics_endgame_v38" in md
    assert "aaa_layer3_visual_sim_radar_v39" in md
    assert "aaa_layer3_commerce_tournaments_achievements_v39" in md
    assert "aaa_layer4_traversal_interiors_workshop_v40" in md
    assert "aaa_layer4_dungeons_cache_webgpu_v40" in md
    assert "aaa_layer5_embodied3d_mobile_netcode_v41" in md
    assert "aaa_layer5_payouts_compliance_anticheat_v41" in md
    assert "aaa_layer6_ecology_scripting_cloudsave_v42" in md
    assert "aaa_layer6_adaptive_music_postfx_cutscenes_v42" in md
    assert "aaa_8world_feature_placement_mel_council_v43" in md
    assert "aaa_placed_feature_content_depth_v44" in md
    assert "aaa_blockbuster_content_depth_target_v45" in md
    assert "aaa_map_topology_pacing_sightlines_v46" in md
    assert "## 11 Neural Critic Models" in md
    assert "## Top-25 Prioritized Honest Gap Backlog" in md
    assert "## Wave Remediation Targets (Hard Regression Checks)" in md
    for t in expected_targets:
        assert t in json.dumps(report), f"missing {t} in JSON report"
        assert t in md, f"missing {t} in rendered Markdown"

    with tempfile.TemporaryDirectory(prefix="wb35_selftest_") as td:
        tmp_out = Path(td)
        p1 = tmp_out / "worldbench_v3_full_report.json"
        p2 = tmp_out / "aaa_50dim_full_scorecard.json"
        p3 = tmp_out / "WORLDBENCH_V3_EXECUTIVE_REPORT.md"
        _atomic_write_json(p1, report)
        _atomic_write_json(p2, scorecard)
        _atomic_write_text(p3, md)
        assert p1.is_file() and p2.is_file() and p3.is_file()
        rep_loaded = json.loads(p1.read_text(encoding="utf-8"))
        assert rep_loaded["schema"] == SCHEMA
        assert "npc_wall_occlusion_anti_xray" in (rep_loaded.get("remediation_targets") or {})
        assert json.loads(p2.read_text(encoding="utf-8"))["dimensions_count"] == len(DIM_LABELS)
        md_txt = p3.read_text(encoding="utf-8")
        assert md_txt.startswith("# CereWorld WorldBench v4.8")
        assert "npc_wall_occlusion_anti_xray" in md_txt
        # No leftover .tmp files
        assert not list(tmp_out.glob("*.tmp")), "atomic writes left temp files behind"

    wall = round(time.perf_counter() - t0, 2)
    print(f"[self-test] PASS ({len(DIM_LABELS)}-dim aggregation, {len(PILLARS)}-pillar rollup, markdown render, atomic writes; {wall}s)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld WorldBench v4.8 Executive Runner (55 Gates / 72 Dims)")
    ap.add_argument("--reuse-v2", action="store_true", default=True,
                    help="Reuse saved WorldBench v2 report (default)")
    ap.add_argument("--run-v2-live", action="store_true",
                    help="Execute WorldBench v2 gates live instead of reusing")
    ap.add_argument("--with-browser", action="store_true",
                    help="Enable browser/live-HTTP dependent gates (soak, netcode, SLO)")
    ap.add_argument("--skip-ml", action="store_true",
                    help="Skip heavy ML suites (Gate 18 reads manifest.json if present)")
    ap.add_argument("--skip-llm", action="store_true",
                    help="Skip LLM-dependent narrative gates")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                    help=f"Output directory (default {DEFAULT_OUT_DIR})")
    ap.add_argument("--worlds", default=",".join(ALL_WORLDS),
                    help="Comma-separated world IDs")
    ap.add_argument("--self-test", action="store_true",
                    help="Run fast (<5s) aggregation/render/write self-test and exit")
    ap.add_argument("--run-live", action="store_true",
                    help="Execute the full 53-gate benchmark live (no reuse) instead of cached data")
    args = ap.parse_args()

    if args.self_test:
        return _run_self_test(args.out_dir)

    worlds = tuple(w.strip() for w in args.worlds.split(",") if w.strip())
    if not worlds:
        print("error: --worlds resolved to empty list", file=sys.stderr)
        return 2

    t0 = time.perf_counter()
    out_dir = args.out_dir
    assert_safe_target(out_dir)

    v2_report = _load_v2_data(
        reuse_v2=not (args.run_v2_live or args.run_live),
        run_v2_live=args.run_v2_live or args.run_live,
        worlds=worlds,
    )
    v3_results = _run_v3_gates(
        worlds,
        skip_ml=args.skip_ml,
        skip_llm=args.skip_llm,
        with_browser=args.with_browser,
    )

    scorecard = _extract_50dim_scorecard(v2_report, v3_results)
    pillars = _compute_pillar_rollups(scorecard)

    try:
        from cereworld_human_tom_mind_core import bench_human_tom_mind_core

        human_tom_res = bench_human_tom_mind_core()
    except Exception as exc:
        human_tom_res = {
            "schema": "cereworld.human_tom_mind_core.v1",
            "pass": False,
            "score_100": 0.0,
            "trained_ckpt": False,
            "metrics": {
                "causal_leak_max": 1.0,
                "val_surprise_auc": 0.5,
                "val_goal_acc": 0.0,
                "latency_ms": 0.0,
            },
            "checks": {},
            "error": str(exc),
            "WrongAcc": 1,
        }

    models = _collect_neural_critic_models(
        v3_results,
        model_dir=Path("/var/lib/axon-forge/models/cereworld_6head_critics"),
        human_tom_res=human_tom_res,
    )
    backlog = _collect_top_roi_backlog(v2_report, v3_results)
    remediation = _compute_remediation_targets(
        v3_results, scorecard, human_tom_res=human_tom_res
    )

    report: dict[str, Any] = {
        "schema": SCHEMA,
        "ts_utc": _utc_now(),
        "wall_s": round(time.perf_counter() - t0, 2),
        "worlds": list(worlds),
        "flags": {
            "run_v2_live": args.run_v2_live or args.run_live,
            "with_browser": args.with_browser,
            "skip_ml": args.skip_ml,
            "skip_llm": args.skip_llm,
        },
        "gate_results": {"v2": v2_report.get("gates") or {}, "v3": v3_results.get("gates") or {}},
        "neural_critic_models": models,
        "human_tom_result": human_tom_res,
        "pillar_rollups": pillars,
        "top_roi_backlog": backlog,
        "remediation_targets": remediation,
    }

    _atomic_write_json(out_dir / "worldbench_v3_full_report.json", report)
    _atomic_write_json(out_dir / "aaa_50dim_full_scorecard.json", scorecard)
    # JSON sidecar artifact: the full machine-readable executive report for downstream
    # dashboards / CI consumers that need structured (not Markdown) access.
    _atomic_write_json(out_dir / "worldbench_v3_executive_report.json", report)
    md = _render_markdown_report(report, scorecard, pillars, models, backlog)
    _atomic_write_text(out_dir / "WORLDBENCH_V3_EXECUTIVE_REPORT.md", md)

    print(json.dumps({
        "ok": True,
        "schema": SCHEMA,
        "overall_composite_50dim": scorecard["overall_composite_50dim"],
        "models": len(models),
        "backlog": len(backlog),
        "wall_s": report["wall_s"],
        "out_dir": str(out_dir),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())