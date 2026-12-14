#!/usr/bin/env python3
"""CereWorld WorldBench v3 — 17-Gate Unified Executive Runner.

Unifies WorldBench v2 (Gates 1-8) and WorldBench v3 (Gates 9-17) into a single
28-Dimension, 6-World scorecard with 6-Pillar rollups, an honest top-ROI gap
backlog, and a clean Markdown executive dashboard.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cereworld_aaa_youtube_study_library import assert_safe_target  # noqa: E402

SCHEMA = "cereworld.worldbench_v3_full"
BENCH_DIR = Path("/var/lib/axon-forge/benchmarks/gameworldbench")
V2_REPORT_PATH = BENCH_DIR / "worldbench_v2_gates_report.json"
V2_SCORECARD_PATH = BENCH_DIR / "aaa_16dim_world_scorecard.json"
DEFAULT_OUT_DIR = BENCH_DIR

ALL_WORLDS: tuple[str, ...] = (
    "aethergate_frontier",
    "neon_harbor",
    "zen_sanctuary",
    "sunset_speedway",
    "sunken_catacombs",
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
}

PILLARS: dict[str, list[int]] = {
    "graphics_visual_craft": [1, 2, 3, 11, 12, 13],
    "audio_music_foley_voice": [9, 17, 18],
    "gameplay_l1_10_economy_ux": [4, 7, 8, 10, 19, 20, 25, 26, 27],
    "narrative_dialogue_consequence": [5, 6, 16, 21],
    "beyond_aaa_ai_rsi": [14, 15, 22, 23, 24],
    "world_creator_flexibility": [28],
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
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    assert_safe_target(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def _run_v3_gates(
    worlds: tuple[str, ...],
    *,
    skip_ml: bool,
    skip_llm: bool,
    with_browser: bool,
) -> dict[str, Any]:
    """Execute all v3 suite gates (9-17)."""
    t0 = time.perf_counter()
    results: dict[str, Any] = {"ok": True, "gates": {}}

    # Gate 9: Audio
    import cereworld_audio_worldbench_v3 as wav3
    results["gates"]["gate_9"] = wav3.run_audio_worldbench_v3(
        worlds, run_ml=not skip_ml, run_browser=with_browser
    )

    # Gates 10-11: Gameplay & L1->10
    import cereworld_gameplay_l1_10_bench_v3 as g10v3
    g10 = g10v3.bench_active_gameplay_core_loop(worlds, run_browser=with_browser)
    g11 = g10v3.bench_level_1_to_10_days_1_3(worlds)
    results["gates"]["gate_10"] = g10
    results["gates"]["gate_11"] = g11

    # Gates 12-14: Narrative & Beyond-AAA
    import cereworld_narrative_beyond_aaa_v3 as nav3
    narr = nav3.run_narrative_beyond_aaa_v3(worlds, run_llm=not skip_llm)
    results["gates"]["gate_12"] = narr["gate_12"]
    results["gates"]["gate_13"] = narr["gate_13"]
    results["gates"]["gate_14"] = narr["gate_14"]

    # Gates 15-17: UX, Social, Creator
    import cereworld_ux_social_creator_v3 as ux3
    ux = ux3.run_ux_social_creator_v3(worlds, run_browser=with_browser)
    results["gates"]["gate_15"] = ux["gate_15"]
    results["gates"]["gate_16"] = ux["gate_16"]
    results["gates"]["gate_17"] = ux["gate_17"]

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

    # Default: reuse saved report from disk
    if V2_REPORT_PATH.is_file():
        return json.loads(V2_REPORT_PATH.read_text(encoding="utf-8"))

    # Fallback: return empty structure if not found
    return {
        "ok": False,
        "gates": {},
        "aaa_16dim_scorecard": {"per_world": {}},
        "error": f"v2 report not found at {V2_REPORT_PATH}; use --run-v2-live to generate",
    }


def _extract_28dim_scorecard(
    v2_report: dict[str, Any],
    v3_results: dict[str, Any],
) -> dict[str, Any]:
    """Aggregate v2 (16 dims) and v3 (12 dims) into unified 28-Dim scorecard."""
    # Start with v2 per_world data
    v2_card = v2_report.get("aaa_16dim_scorecard") or v2_report.get("aaa_10dim_scorecard") or {}
    per_world: dict[str, Any] = {}

    for wid in ALL_WORLDS:
        # Initialize dims dict (0 means missing)
        dims: dict[int, float] = {i: 0.0 for i in range(1, 29)}
        gaps: list[str] = []
        world_gate_data: dict[int, Any] = {}

        # Fill in v2 dims (1-16)
        v2_pw = (v2_card.get("per_world") or {}).get(wid) or {}
        v2_dims = v2_pw.get("dimensions") or {}
        for i in range(1, 17):
            dims[i] = float(v2_dims.get(DIM_LABELS.get(i, ""), 0.0) or 0.0)

        # Collect v2 gate data
        v2_gates = v2_report.get("gates") or {}
        for gate_num, gate_name, dims_affected in [
            (1, "client_perf_frame_pacing", [10]),
            (2, "multiplayer_sync_concurrency", [26]),
            (3, "colorblind_accessibility", [10]),
            (4, "multiangle_360_biomes", [2, 13]),
            (5, "world_distinctness_anticlone", [1, 2, 3]),
            (6, "character_8angle_closeup", [3]),
            (7, "world_assets_and_pbr_shader_audit", [11, 12]),
            (8, "aaa_6gap_frontier_benches", [4, 5, 6, 7, 8, 16]),
        ]:
            gate_data = v2_gates.get(gate_name) or {}
            if gate_data:
                world_gate_data[gate_num] = gate_data
                # Collect gaps
                gate_gaps = gate_data.get("honest_gaps") or []
                if isinstance(gate_gaps, list):
                    gaps.extend([f"[Gate {gate_num}] {g}" for g in gate_gaps if isinstance(g, str)])

        # Fill in v3 dims (17-28)
        v3_gates = v3_results.get("gates") or {}

        # Gate 9 (Dims 17, 18)
        g9 = v3_gates.get("gate_9") or {}
        if g9:
            world_gate_data[9] = g9
            g9_pw = (g9.get("per_world") or {}).get(wid) or {}
            dims[17] = float(g9_pw.get("dim17_waveform_audio_music_craft") or 0.0)
            dims[18] = float(g9_pw.get("dim18_foley_spatial_avsync_voice") or 0.0)
            gaps.extend([f"[Gate 9] {g}" for g in (g9_pw.get("honest_gaps") or [])])

        # Gate 10 (Dim 19)
        g10 = v3_gates.get("gate_10") or {}
        if g10:
            world_gate_data[10] = g10
            g10_pw = (g10.get("per_world") or {}).get(wid) or {}
            dims[19] = float(g10_pw.get("dim19_active_gameplay_combat_handling") or 0.0)
            gaps.extend([f"[Gate 10] {g}" for g in (g10_pw.get("honest_gaps") or [])])

        # Gate 11 (Dim 20)
        g11 = v3_gates.get("gate_11") or {}
        if g11:
            world_gate_data[11] = g11
            g11_pw = (g11.get("per_world") or {}).get(wid) or {}
            dims[20] = float(g11_pw.get("dim20_level_1_to_10_days_1_3_retention") or 0.0)
            gaps.extend([f"[Gate 11] {g}" for g in (g11_pw.get("honest_gaps") or [])])

        # Gate 12 (Dim 21)
        g12 = v3_gates.get("gate_12") or {}
        if g12:
            world_gate_data[12] = g12
            g12_pw = (g12.get("per_world") or {}).get(wid) or {}
            dims[21] = float(g12_pw.get("dim21_blind_narrative_choice_consequence") or 0.0)
            gaps.extend([f"[Gate 12] {g}" for g in (g12_pw.get("honest_gaps") or [])])

        # Gate 13 (Dim 22)
        g13 = v3_gates.get("gate_13") or {}
        if g13:
            world_gate_data[13] = g13
            g13_pw = (g13.get("per_world") or {}).get(wid) or {}
            dims[22] = float(g13_pw.get("dim22_beyond_aaa_epistemic_npc_society") or 0.0)
            gaps.extend([f"[Gate 13] {g}" for g in (g13_pw.get("honest_gaps") or [])])

        # Gate 14 (Dims 23, 24)
        g14 = v3_gates.get("gate_14") or {}
        if g14:
            world_gate_data[14] = g14
            g14_pw = (g14.get("per_world") or {}).get(wid) or {}
            dims[23] = float(g14_pw.get("dim23_beyond_aaa_director_dynamic_world") or 0.0)
            dims[24] = float(g14_pw.get("dim24_beyond_aaa_cocreation_rsi_velocity") or 0.0)

        # Gate 15 (Dim 25)
        g15 = v3_gates.get("gate_15") or {}
        if g15:
            world_gate_data[15] = g15
            g15_pw = (g15.get("per_world") or {}).get(wid) or {}
            dims[25] = float(g15_pw.get("dim25_ux_controls_persistence_integrity") or 0.0)
            gaps.extend([f"[Gate 15] {g}" for g in (g15_pw.get("honest_gaps") or [])])

        # Gate 16 (Dims 26, 27)
        g16 = v3_gates.get("gate_16") or {}
        if g16:
            world_gate_data[16] = g16
            g16_pw = (g16.get("per_world") or {}).get(wid) or {}
            dims[26] = float(g16_pw.get("dim26_social_multiplayer_liveops") or 0.0)
            dims[27] = float(g16_pw.get("dim27_replayability_fun_emergence") or 0.0)

        # Gate 17 (Dim 28)
        g17 = v3_gates.get("gate_17") or {}
        if g17:
            world_gate_data[17] = g17
            g17_pw = (g17.get("per_world") or {}).get(wid) or {}
            dims[28] = float(g17_pw.get("dim28_world_creator_studio_flexibility") or 0.0)
            gaps.extend([f"[Gate 17] {g}" for g in (g17_pw.get("honest_gaps") or [])])
            gaps.extend([f"[Gate 17] {g}" for g in (g17_pw.get("missing_creator_superpowers") or [])])

        # Compute composite (mean of all 28 dims)
        composite = round(sum(dims.values()) / 28.0, 1)

        per_world[wid] = {
            "dimensions": {DIM_LABELS[i]: dims[i] for i in range(1, 29)},
            "composite_28dim": composite,
            "honest_gaps": gaps,
            "gate_data": world_gate_data,
        }

    overall = round(sum(w["composite_28dim"] for w in per_world.values()) / max(len(per_world), 1), 1) if per_world else 0.0

    return {
        "schema": "cereworld.aaa_28dim_beyond_scorecard.v1",
        "ts_utc": _utc_now(),
        "overall_composite_28dim": overall,
        "dimensions_count": 28,
        "per_world": per_world,
    }


def _compute_pillar_rollups(scorecard: dict[str, Any]) -> dict[str, Any]:
    """Aggregate 28 dimensions into 6 clear pillar rollups per world and overall."""
    per_world: dict[str, Any] = {}

    for wid, world_data in (scorecard.get("per_world") or {}).items():
        dims = world_data.get("dimensions") or {}
        pillars: dict[str, Any] = {}

        for pillar_name, dim_nums in PILLARS.items():
            pillar_scores = [float(dims.get(DIM_LABELS[d], 0.0) or 0.0) for d in dim_nums]
            pillar_avg = round(sum(pillar_scores) / max(len(pillar_scores), 1), 1)
            pillars[pillar_name] = {
                "score_100": pillar_avg,
                "dims": [DIM_LABELS[d] for d in dim_nums],
                "dim_count": len(dim_nums),
            }

        per_world[wid] = pillars

    # Compute overall pillar averages
    overall: dict[str, Any] = {}
    for pillar_name in PILLARS:
        all_scores = [p[pillar_name]["score_100"] for p in per_world.values()]
        overall[pillar_name] = {
            "score_100": round(sum(all_scores) / max(len(all_scores), 1), 1),
            "dims": PILLARS[pillar_name],
        }

    return {
        "per_world": per_world,
        "overall": overall,
    }


def _collect_top_roi_backlog(
    v2_report: dict[str, Any],
    v3_results: dict[str, Any],
) -> list[dict[str, Any]]:
    """Collect all honest_gaps and missing_creator_superpowers across all 17 gates
    and produce a prioritized top-ROI action backlog."""
    backlog: list[dict[str, Any]] = []

    # Collect from v2 gates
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
        gaps = gate_data.get("honest_gaps") or []
        for gap in gaps:
            if isinstance(gap, str):
                backlog.append({
                    "gate": gate_num,
                    "gate_name": gate_name,
                    "gap": gap,
                    "priority": 1,  # baseline priority
                })

    # Collect from v3 gates
    v3_gates = v3_results.get("gates") or {}
    for gate_key, gate_num, gate_name in [
        ("gate_9", 9, "audio_music_foley_voice_v3"),
        ("gate_10", 10, "active_gameplay_core_loop_v3"),
        ("gate_11", 11, "level_1_to_10_days_1_3_v3"),
        ("gate_12", 12, "blind_narrative_consequence_v3"),
        ("gate_13", 13, "beyond_aaa_epistemic_society_v3"),
        ("gate_14", 14, "beyond_aaa_director_cocreation_v3"),
        ("gate_15", 15, "ux_controls_persistence_v3"),
        ("gate_16", 16, "social_multiplayer_liveops_v3"),
        ("gate_17", 17, "world_creator_studio_flexibility_v3"),
    ]:
        gate_data = v3_gates.get(gate_key) or {}
        per_world = gate_data.get("per_world") or {}
        for wid, world_data in per_world.items():
            gaps = world_data.get("honest_gaps") or []
            missing = world_data.get("missing_creator_superpowers") or []
            for gap in gaps:
                if isinstance(gap, str):
                    backlog.append({
                        "gate": gate_num,
                        "gate_name": gate_name,
                        "world": wid,
                        "gap": gap,
                        "priority": 1,
                    })
            for item in missing:
                if isinstance(item, str):
                    backlog.append({
                        "gate": gate_num,
                        "gate_name": gate_name,
                        "world": wid,
                        "gap": f"missing_creator_superpower: {item}",
                        "priority": 2,  # creator superpowers are higher priority
                    })

    # De-duplicate and prioritize (simple heuristic: fewer occurrences = higher impact)
    from collections import Counter
    gap_counts = Counter(item["gap"] for item in backlog)
    for item in backlog:
        # Higher priority (lower number) if the gap appears less often
        item["frequency"] = gap_counts[item["gap"]]
        item["priority_score"] = 100 - (item["priority"] * 10) - (item["frequency"] * 2)

    # Sort by priority_score descending (highest ROI first)
    backlog.sort(key=lambda x: x.get("priority_score", 0), reverse=True)

    return backlog[:50]  # Return top 50 highest-ROI actions
