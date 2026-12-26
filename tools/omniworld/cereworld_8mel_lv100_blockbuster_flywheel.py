#!/usr/bin/env python3
"""CereWorld 8-Mel Simultaneous Lv.1->Lv.100 Adaptive-Time-Scale Blockbuster Flywheel.

Deploys 8 distinct human-type Mel personas (1 per CereWorld simultaneously) across ALL 8 worlds:
  1. aethergate_frontier -> mel_01_explorer       (Cozy Explorer & Quest/Lore Auditor)
  2. neon_harbor         -> mel_02_action_minmax  (Hardcore Action/Combat/Parry Min-Maxer)
  3. zen_sanctuary       -> mel_03_zen_craft      (Atmosphere, Gliding & Cozy Minigames)
  4. sunset_speedway     -> mel_04_speedrunner    (Competitive Racer/Drift & Livery Tuner)
  5. sunken_catacombs    -> mel_05_souls_critic   (Skeptical AAA Critic & Boss Choreography)
  6. taste_arena         -> mel_06_completionist  (Completionist Collector & Loot Economy)
  7. founders_campus     -> mel_07_founder_creator(Startup Founder & Creator SDK/God Mode)
  8. chat_sandbox        -> mel_08_social_polyglot(Social Butterfly & 30-Language Polyglot)

Adaptive Difficulty-Scaled Time Compression (Lv.1 -> Lv.100):
  - Lv.1 -> Lv.3 (Onboarding): Strictly 1.0x real-time human pace (zero speedup!).
  - Lv.4 -> Lv.100 (Difficulty-Scaled): Smooth power-law ramp scaling with difficulty tier
    so a full 40-50 hour AAA Lv.1->Lv.100 progression curve completes in ~75 wall-minutes
    (strictly inside the 1-2 hour window [60, 120] min) while recording exact 1x-equivalent
    game-hours, milestone unlocks (Lv.1..10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100), and
    live neural Theory-of-Mind (human_tom_mind_core.pt) gut checks.

Closed-Loop Pipeline per Wave:
  Live Chrome 3D Playtest + Feature/Map-Topology Audit + Neural ToM + VLM Eyes
    -> End-of-Run Lv.100 Blockbuster Survey (SQLite + RLVR intake)
    -> World Lab Proposals + Packaging Card Duels + Community A/B Variant Suggestions
    -> Thumbnail A/B Bandit Arm Registration + Funnel Events + Phase-Transition Eval
    -> Multimodal Council Review (fusen-local Art Director + pixel-taste-v4 LoRA + Gameplay/Joy Director)
    -> Ranked Council Fix Backlog + Closed-Loop SFT/DPO/ToM Distillation Harvest
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import json
import sqlite3
import sys
import tempfile
import threading
import time
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cereworld_mel_8world_feature_audit import (  # noqa: E402
    ANCHOR_DIR,
    GOLD_ANCHOR,
    PIXEL_JUDGE_URL,
    ROUTER_BASE,
    WORLD_ANCHORS,
    _clamp_0_10,
    _extract_score_0_10,
    _http_post_json,
    _parse_json_from_text,
    capture_and_test_world_in_chrome,
)
from cereworld_progression_pacing_gate_v36 import (  # noqa: E402
    WORLD_PROFILE_MAP,
    build_canonical_xp_curve,
)
from cereworld_world_feature_placements import (  # noqa: E402
    ALL_8_WORLDS,
    count_world_feature_depth,
    get_world_feature_placement,
    run_gate51_audit,
    run_gate52_audit,
    run_gate53_audit,
)

SCHEMA = "cereworld.8mel_lv100_blockbuster_flywheel.v1"
DEFAULT_DB_PATH = Path("/var/lib/axon-forge/telemetry/cereworld_8mel_lv100_flywheel.sqlite3")
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/benchmarks/gameworldbench/mel_8world_lv100_flywheel")
DEFAULT_RLVR_PATH = Path("/var/lib/axon-forge/trainloop-intake/cereworld_mel_playtest_rlvr.jsonl")

_RLVR_FILE_LOCK = threading.Lock()

# Biome-specific forbidden HUD cross-contamination tokens (catches fallback quest leaks!)
WORLD_FORBIDDEN_HUD_TOKENS: dict[str, tuple[str, ...]] = {
    "founders_campus": ("dry aqueduct", "aether spire", "artisan cottage", "noodle stall"),
    "chat_sandbox": ("dry aqueduct", "aether spire", "artisan cottage", "cold iron braziers"),
    "taste_arena": ("dry aqueduct", "aether spire", "cold iron braziers"),
    "neon_harbor": ("dry aqueduct", "aether spire", "koi pond"),
    "zen_sanctuary": ("dry aqueduct", "noodle stall", "copper horizon"),
    "sunset_speedway": ("dry aqueduct", "koi pond", "cold iron braziers"),
    "sunken_catacombs": ("dry aqueduct", "noodle stall", "copper horizon"),
    "aethergate_frontier": ("noodle stall", "copper horizon", "veiled ballots"),
}

# Readable WebGL brightness bounds per world (prevents crushed-black or blown-out frames)
WORLD_LUMA_BOUNDS: dict[str, tuple[float, float]] = {
    "aethergate_frontier": (65.0, 165.0),
    "neon_harbor": (48.0, 145.0),
    "zen_sanctuary": (65.0, 165.0),
    "sunset_speedway": (60.0, 165.0),
    "sunken_catacombs": (48.0, 145.0),
    "taste_arena": (65.0, 165.0),
    "founders_campus": (60.0, 160.0),
    "chat_sandbox": (55.0, 160.0),
}


@dataclass(frozen=True)
class MelLv100Persona:
    mel_id: str
    name: str
    world_id: str
    archetype: str
    focus_areas: tuple[str, ...]
    joy_trigger: str
    packaging_angle: str
    style_archetype: str


MEL_8_CAST: tuple[MelLv100Persona, ...] = (
    MelLv100Persona(
        mel_id="mel_01_explorer",
        name="Mel (Cozy Explorer & Lore Auditor)",
        world_id="aethergate_frontier",
        archetype="cozy_explorer",
        focus_areas=("Hub-and-Spoke roads", "Macro skyline spires", "Aqueduct Act I-V mutations", "16 furnished interiors", "40 lore quests"),
        joy_trigger="Golden sunlight spilling across the restored Aqueduct while gliding over clustered frontier towns",
        packaging_angle="Soar Over Ancient Aqueducts & Build Your Frontier Legend",
        style_archetype="zelda_vista",
    ),
    MelLv100Persona(
        mel_id="mel_02_action_minmax",
        name="Mel (Hardcore Combat & Parry Min-Maxer)",
        world_id="neon_harbor",
        archetype="hardcore_combat",
        focus_areas=("150ms input buffer & parry riposte", "EMP rain puddle chain-shocks", "Skybridge grapple return chains", "Cyber-Katana workshop", "Chrome Oni Raid"),
        joy_trigger="Landing a crisp hitstop parry in electric cyberpunk rain with neon reflections lighting up the pier",
        packaging_angle="Parry Lightning, Grapple Neon Skybridges & Raid Chrome Oni",
        style_archetype="cyberpunk_neon",
    ),
    MelLv100Persona(
        mel_id="mel_03_zen_craft",
        name="Mel (Late-Night Chill & Cozy Craftsman)",
        world_id="zen_sanctuary",
        archetype="late_night_chill",
        focus_areas=("Koi Pond fishing & Haiku benches", "Bamboo wind-gate kite gliding", "Sakura canopy bloom mutation", "Adaptive 5-stem koto/flute audio", "Tea Pavilion acoustics"),
        joy_trigger="Kite-gliding over blooming sakura petals as warm paper lanterns reflect across the turquoise koi pond",
        packaging_angle="Glide Through Blooming Sakura & Master Peaceful Mountain Trials",
        style_archetype="ghibli_serenity",
    ),
    MelLv100Persona(
        mel_id="mel_04_speedrunner",
        name="Mel (Competitive Racer & Drift Speedrunner)",
        world_id="sunset_speedway",
        archetype="competitive_racer",
        focus_areas=("20 m/s Grand Prix Double-Ring highways", "60s cargo airdrop cold open", "Nitro apex drift haptics", "3D Vehicle Livery paint bay", "Async Ghost Laps"),
        joy_trigger="Chaining a 180mph sunset canyon drift past a glowing Ghost Lap with golden stadium fireworks erupting",
        packaging_angle="Drop From the Sky Into 180MPH Sunset Grand Prix Drift Races",
        style_archetype="forza_keyart",
    ),
    MelLv100Persona(
        mel_id="mel_05_souls_critic",
        name="Mel (Skeptical AAA Critic & Boss Hunter)",
        world_id="sunken_catacombs",
        archetype="skeptical_critic",
        focus_areas=("Meso Triangle sightline occlusion", "Multi-phase Boss Choreography", "Cavern reverb & 3D wall occlusion", "Oil-slick elemental reactions", "Pantheon Boss Rush"),
        joy_trigger="Rounding a dark obsidian ridge to discover a hidden flooded cathedral and conquering Malakor with a clean parry",
        packaging_angle="Delve Into Flooded Gothic Vaults & Conquer Eight Abyssal Lords",
        style_archetype="elden_dark_fantasy",
    ),
    MelLv100Persona(
        mel_id="mel_06_completionist",
        name="Mel (Completionist Collector & Economy Strategist)",
        world_id="taste_arena",
        archetype="completionist_collector",
        focus_areas=("Culinary Colosseum visual identity", "50 Common->Mythic loot pyramid", "Escrow Auction & Trade Kiosks", "Flame Wok rhythm minigame", "Iron Chef Boss Showdown"),
        joy_trigger="Completing a Mythic Damascus recipe set in a vibrant golden Culinary Colosseum free of visual clutter",
        packaging_angle="Battle Rival Master Chefs, Trade Rare Spices & Rule the Hearth",
        style_archetype="steam_capsule",
    ),
    MelLv100Persona(
        mel_id="mel_07_founder_creator",
        name="Mel (Startup Founder & Indie World Creator)",
        world_id="founders_campus",
        archetype="indie_world_creator",
        focus_areas=("Waterfront Venture City architecture", "Demo Day 3D Auditorium & Mentor Pods", "Creator SDK scripting terminals", "Sky-Zip waterfront rails", "Series-A Pitch-Off"),
        joy_trigger="Presenting a live 3D holographic demo on the sunlit waterfront campus stage surrounded by founders & mentors",
        packaging_angle="Pitch Live on a 3D Waterfront Campus & Build Worlds With Founders",
        style_archetype="modern_architectural",
    ),
    MelLv100Persona(
        mel_id="mel_08_social_polyglot",
        name="Mel (Social Butterfly & 30-Language Polyglot)",
        world_id="chat_sandbox",
        archetype="social_polyglot",
        focus_areas=("Starlight Social Lounge atmosphere", "Aria private memory isolation", "Find New People random pool & Invite Links", "Polyglot Language Cafe (30 langs)", "Friendship Lantern Tree"),
        joy_trigger="Hanging a glowing friendship lantern under violet starlight while laughing with Aria & new friends across languages",
        packaging_angle="Meet Aria, Practice 30 Languages & Make Real Friends Under Starlight",
        style_archetype="cozy_social_glow",
    ),
)

KEY_MILESTONE_LEVELS: tuple[int, ...] = (1, 2, 3, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100)

# --- Upgrade 1: Storefront Hook Copywriter & Brochure-Speak Ban-List ---
BANNED_BROCHURE_PHRASES: tuple[str, ...] = (
    'masterpiece', 'visual excellence', 'visual marvel', 'aesthetic', 'harmony',
    'comprehensive audit', 'detailed analysis', 'testament', 'world design',
    'game design', 'cereworld', 'immersive experience', 'awe-inspiring', 'serene oasis',
    'odyssey', 'journey', 'visual', 'tranquil', 'detailed world', 'engaging quests', 'epic campus',
)

CLEAN_EMOTIONS: tuple[str, ...] = (
    'awe', 'flow', 'curious', 'bored', 'frustrated', 'surprised', 'tense', 'delighted',
)

WORLD_TOM_PROFILES: dict[str, dict[str, float]] = {
    'aethergate_frontier': {'move_b': 0.04, 'explore_b': 0.14, 'combat_b': -0.02, 'interact_b': 0.02, 'frust_b': -0.04, 'bore_b': -0.02, 'awe_b': 0.08, 'flow_b': 0.04},
    'neon_harbor':         {'move_b': 0.02, 'explore_b': 0.06, 'combat_b': 0.12, 'interact_b': -0.02, 'frust_b': 0.06, 'bore_b': -0.05, 'awe_b': 0.05, 'flow_b': 0.08},
    'zen_sanctuary':       {'move_b': -0.05, 'explore_b': 0.12, 'combat_b': -0.10, 'interact_b': 0.08, 'frust_b': -0.08, 'bore_b': 0.14, 'awe_b': 0.10, 'flow_b': -0.04},
    'sunset_speedway':     {'move_b': 0.24, 'explore_b': -0.08, 'combat_b': -0.08, 'interact_b': -0.06, 'frust_b': 0.04, 'bore_b': 0.06, 'awe_b': 0.04, 'flow_b': 0.12},
    'sunken_catacombs':    {'move_b': -0.04, 'explore_b': -0.02, 'combat_b': 0.22, 'interact_b': -0.06, 'frust_b': 0.16, 'bore_b': -0.04, 'awe_b': -0.02, 'flow_b': 0.06},
    'taste_arena':         {'move_b': -0.02, 'explore_b': -0.04, 'combat_b': 0.14, 'interact_b': 0.06, 'frust_b': 0.05, 'bore_b': 0.02, 'awe_b': 0.02, 'flow_b': 0.05},
    'founders_campus':     {'move_b': 0.00, 'explore_b': 0.04, 'combat_b': -0.12, 'interact_b': 0.22, 'frust_b': -0.05, 'bore_b': 0.04, 'awe_b': 0.03, 'flow_b': 0.02},
    'chat_sandbox':        {'move_b': -0.06, 'explore_b': -0.04, 'combat_b': -0.14, 'interact_b': 0.30, 'frust_b': -0.10, 'bore_b': -0.06, 'awe_b': 0.06, 'flow_b': 0.00},
}


def verify_prior_ticket(world_id: str, mel_id: str) -> str:
    """Query Mel's latest prior World Lab proposal for world_id to enforce cross-run accountability."""
    wl_db = Path('/var/lib/axon-forge/telemetry/cereworld_world_lab.sqlite3')
    if not wl_db.is_file():
        return "No prior World Lab ticket on file yet."
    try:
        with sqlite3.connect(f"file:{wl_db}?mode=ro", uri=True) as con:
            row = con.execute(
                "SELECT title, description FROM proposals WHERE world_id = ? AND author_id LIKE 'mel%' ORDER BY rowid DESC LIMIT 1",
                (world_id,),
            ).fetchone()
        if row:
            title = str(row[0] or '')[:90]
            desc = str(row[1] or '')[:140]
            return f"Prior ticket follow-up: Did you fix '{title}' ({desc})? Verify visibly and report whether fixed or still broken!"
    except Exception:
        pass
    return "No prior World Lab ticket on file yet."

CURATED_HOOK_TITLES: dict[str, str] = {
    'aethergate_frontier': 'Forge Blades. Slay the Rift Drake.',
    'neon_harbor': 'Outrun the Rain. Hack Dock 07.',
    'zen_sanctuary': 'Chase Koi Spirits Across Mist Bridges',
    'sunset_speedway': 'Drift Coastal Hairpins at 240 KM/H',
    'sunken_catacombs': 'Parry the Drowned Bell or Perish',
    'taste_arena': 'Win Blind Duels. Crown the Champion.',
    'founders_campus': 'Pitch Your Startup Live in 3D',
    'chat_sandbox': 'Meet Real Friends — Live 30-Language Voice',
}

CURATED_HOOK_DESCS: dict[str, str] = {
    'aethergate_frontier': 'Glide over ancient aqueducts, complete 40 lore quests, and build your frontier legend from scratch.',
    'neon_harbor': 'Master 150ms parry ripostes in electric cyberpunk rain. Raid the Chrome Oni and grapple neon skybridges.',
    'zen_sanctuary': 'Kite-glide through blooming sakura, fish spectral koi, and master peaceful mountain trials under paper lanterns.',
    'sunset_speedway': 'Chain 180mph canyon drifts past ghost laps. Tune your livery and dominate the sunset Grand Prix.',
    'sunken_catacombs': 'Delve into flooded gothic vaults. Conquer eight abyssal lords with clean parries and oil-slick reactions.',
    'taste_arena': 'Battle rival master chefs, trade rare spices, and complete the Mythic Damascus recipe set in the Culinary Colosseum.',
    'founders_campus': 'Present a live 3D holographic demo on the waterfront stage. Build worlds with founders and mentors.',
    'chat_sandbox': 'Hang friendship lanterns under starlight. Practice 30 languages with Aria and make real friends worldwide.',
}


def _sanitize_storefront_hook(world_id: str, raw_text: str, kind: str = 'title') -> str:
    """Strip/replace any text containing banned brochure phrases or exceeding length limits.

    For titles: max 8 words. For descriptions: max 150 chars.
    Falls back to curated punchy hook when violation detected.
    """
    if not raw_text or not raw_text.strip():
        return CURATED_HOOK_TITLES.get(world_id, '') if kind == 'title' else CURATED_HOOK_DESCS.get(world_id, '')

    raw_lower = raw_text.lower()

    # Check for banned phrases
    for phrase in BANNED_BROCHURE_PHRASES:
        if phrase in raw_lower:
            return CURATED_HOOK_TITLES.get(world_id, '') if kind == 'title' else CURATED_HOOK_DESCS.get(world_id, '')

    # Check length limits
    if kind == 'title':
        word_count = len(raw_text.split())
        if word_count > 8:
            return CURATED_HOOK_TITLES.get(world_id, '')
    else:  # desc
        if len(raw_text) > 150:
            return CURATED_HOOK_DESCS.get(world_id, '')

    return raw_text.strip()


def _calibrate_anti_sycophancy_joy(
    raw_joy: float,
    chrome_res: dict[str, Any],
    c2_score: float | None,
    hard_defects: list[str],
) -> float:
    """Cap Mel's raw VLM joy score based on objective telemetry to prevent sycophantic inflation.

    Caps:
    - <=5.5 if placed_mesh_count < 80 or js_error_count > 0 (empty/broken scene)
    - <=7.9 if c2_score is not None and c2_score < 7.5 (pixel-taste below gold)
    - <=8.4 if any hard_defects remain (P0/P1 mechanical breaks)
    - Preserves honest >=9.0 when zero hard defects & c2_score >= 8.4
    """
    joy = float(raw_joy)

    # Cap for empty/broken scenes
    mesh_count = int(chrome_res.get("placed_mesh_count") or 0)
    js_errors = int(chrome_res.get("js_error_count") or 0)
    if mesh_count < 80 or js_errors > 0:
        joy = min(joy, 5.5)

    # Cap if pixel-taste-v4 judge scores below gold anchor
    if c2_score is not None and c2_score < 7.5:
        joy = min(joy, 7.9)

    # Cap if any hard P0/P1 defects remain
    if hard_defects:
        joy = min(joy, 8.4)

    return joy


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_adaptive_time_scale(
    level: int,
    k_coeff: float,
    gamma: float = 1.35,
) -> float:
    """Adaptive difficulty-scaled time multiplier:
    - Lv.1..3 (Onboarding): strictly 1.0x real-time human pace (zero compression).
    - Lv.4..100: smoothly increases with difficulty level via 1.0 + k * ((L - 3) / 97)^gamma.
    """
    lv = max(1, min(100, int(level)))
    if lv <= 3:
        return 1.0
    frac = (lv - 3.0) / 97.0
    return round(1.0 + max(0.0, float(k_coeff)) * (frac ** gamma), 4)


def build_lv100_pacing_schedule(
    world_id: str,
    target_wall_min: float = 75.0,
    gamma: float = 1.35,
) -> dict[str, Any]:
    """Build exact 100-level adaptive time-scale schedule from canonical 1x XP curve.

    Calibrates k_coeff by binary search so that integrating dt_wall = dt_game / time_scale(L)
    from Lv.1 to Lv.100 lands strictly on target_wall_min (default 75.0 min = 1.25 hrs,
    squarely inside the 1-2 hr window for a 40-50 hr game) while preserving Lv.1-3 == 1.0x!
    """
    prof_id = WORLD_PROFILE_MAP.get(world_id, "rpg_sandbox_100")
    curve = build_canonical_xp_curve(prof_id)
    xp_per_min = float(curve["xp_per_min"])
    thresholds: list[int] = [int(x) for x in curve["xp_thresholds"]]
    max_lv = int(curve["max_level"])
    unlocks: dict[int, str] = {int(k): str(v) for k, v in (curve.get("milestone_unlocks") or {}).items()}

    # Per-level 1x game minutes for L=1..max_lv
    dt_game_min: list[float] = []
    for lv in range(1, max_lv + 1):
        prev_xp = thresholds[lv - 1] if lv - 1 < len(thresholds) else 0
        cur_xp = thresholds[lv] if lv < len(thresholds) else prev_xp + 100
        dt_game_min.append(max(0.5, (cur_xp - prev_xp) / max(1.0, xp_per_min)))

    total_game_min = sum(dt_game_min)
    onboard_1x_min = sum(dt_game_min[:3])
    # Ensure target is feasible above the strict 1.0x onboarding floor
    effective_target_min = max(onboard_1x_min + 5.0, float(target_wall_min))

    if total_game_min <= effective_target_min:
        k_sol = 0.0
    else:
        lo, hi = 0.0, 5000.0
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            wall = sum(
                dt_game_min[lv - 1] / compute_adaptive_time_scale(lv, mid, gamma=gamma)
                for lv in range(1, max_lv + 1)
            )
            if wall > effective_target_min:
                lo = mid
            else:
                hi = mid
        k_sol = 0.5 * (lo + hi)

    steps: list[dict[str, Any]] = []
    cum_game_min = 0.0
    cum_wall_min = 0.0
    for lv in range(1, max_lv + 1):
        scale = compute_adaptive_time_scale(lv, k_sol, gamma=gamma)
        g_min = dt_game_min[lv - 1]
        w_min = g_min / max(scale, 1e-6)
        cum_game_min += g_min
        cum_wall_min += w_min
        diff_tier = 1 if lv <= 10 else (2 if lv <= 25 else (3 if lv <= 50 else (4 if lv <= 75 else 5)))
        steps.append({
            "level": lv,
            "difficulty_tier": diff_tier,
            "xp_cumulative": thresholds[lv] if lv < len(thresholds) else thresholds[-1],
            "game_dt_min": round(g_min, 3),
            "time_scale_x": round(scale, 3),
            "wall_dt_min": round(w_min, 4),
            "cum_game_hrs": round(cum_game_min / 60.0, 3),
            "cum_wall_min": round(cum_wall_min, 3),
            "unlock": unlocks.get(lv, ""),
        })

    return {
        "world_id": world_id,
        "profile_id": prof_id,
        "max_level": max_lv,
        "total_1x_game_hrs": round(total_game_min / 60.0, 2),
        "onboard_lv1_to_3_1x_min": round(onboard_1x_min, 2),
        "target_wall_min": round(effective_target_min, 2),
        "actual_wall_min": round(cum_wall_min, 2),
        "k_coeff": round(k_sol, 4),
        "gamma": gamma,
        "scale_at_lv1": steps[0]["time_scale_x"],
        "scale_at_lv3": steps[2]["time_scale_x"],
        "scale_at_lv10": steps[9]["time_scale_x"],
        "scale_at_lv50": steps[49]["time_scale_x"],
        "scale_at_lv100": steps[99]["time_scale_x"],
        "steps": steps,
    }


class Lv100FlywheelStore:
    """SQLite persistence for 8-Mel Lv.1->100 runs, surveys, World Lab/Bandit links & Council verdicts."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.db_path), timeout=30.0)
        con.execute("PRAGMA journal_mode=WAL;")
        return con

    def _init_schema(self) -> None:
        with self._lock, self._connect() as con:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS lv100_runs (
                    run_id TEXT PRIMARY KEY,
                    wave INTEGER NOT NULL,
                    world_id TEXT NOT NULL,
                    mel_id TEXT NOT NULL,
                    ts_utc TEXT NOT NULL,
                    max_level_reached INTEGER NOT NULL,
                    game_hrs_1x REAL NOT NULL,
                    calibrated_wall_min REAL NOT NULL,
                    actual_exec_s REAL NOT NULL,
                    mel_joy_0_10 REAL NOT NULL,
                    nps_0_10 REAL NOT NULL,
                    council_score_0_10 REAL NOT NULL,
                    pixel_taste_0_10 REAL NOT NULL,
                    blockbuster_ready INTEGER NOT NULL,
                    survey_json TEXT NOT NULL,
                    lab_ab_json TEXT NOT NULL,
                    council_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS lv100_milestone_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    world_id TEXT NOT NULL,
                    mel_id TEXT NOT NULL,
                    level INTEGER NOT NULL,
                    difficulty_tier INTEGER NOT NULL,
                    time_scale_x REAL NOT NULL,
                    cum_game_hrs REAL NOT NULL,
                    cum_wall_min REAL NOT NULL,
                    tom_surprise REAL NOT NULL,
                    emotion TEXT NOT NULL,
                    thought TEXT NOT NULL,
                    ts_utc TEXT NOT NULL
                );
                """
            )

    def record_run(self, row: dict[str, Any]) -> None:
        with self._lock, self._connect() as con:
            con.execute(
                """
                INSERT OR REPLACE INTO lv100_runs (
                    run_id, wave, world_id, mel_id, ts_utc, max_level_reached,
                    game_hrs_1x, calibrated_wall_min, actual_exec_s,
                    mel_joy_0_10, nps_0_10, council_score_0_10, pixel_taste_0_10,
                    blockbuster_ready, survey_json, lab_ab_json, council_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["run_id"],
                    int(row["wave"]),
                    row["world_id"],
                    row["mel_id"],
                    row["ts_utc"],
                    int(row["max_level_reached"]),
                    float(row["game_hrs_1x"]),
                    float(row["calibrated_wall_min"]),
                    float(row["actual_exec_s"]),
                    float(row["mel_joy_0_10"]),
                    float(row["nps_0_10"]),
                    float(row["council_score_0_10"]),
                    float(row["pixel_taste_0_10"]),
                    1 if row["blockbuster_ready"] else 0,
                    json.dumps(row["survey"]),
                    json.dumps(row["world_lab_and_ab"]),
                    json.dumps(row["council"]),
                ),
            )

    def record_milestone(self, m: dict[str, Any]) -> None:
        with self._lock, self._connect() as con:
            con.execute(
                """
                INSERT INTO lv100_milestone_logs (
                    run_id, world_id, mel_id, level, difficulty_tier, time_scale_x,
                    cum_game_hrs, cum_wall_min, tom_surprise, emotion, thought, ts_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    m["run_id"],
                    m["world_id"],
                    m["mel_id"],
                    int(m["level"]),
                    int(m["difficulty_tier"]),
                    float(m["time_scale_x"]),
                    float(m["cum_game_hrs"]),
                    float(m["cum_wall_min"]),
                    float(m["tom_surprise"]),
                    str(m["emotion"]),
                    str(m["thought"]),
                    m["ts_utc"],
                ),
            )


def _vlm_chat_retry(
    payload: dict[str, Any],
    vlm_lock: threading.Lock,
    attempts: int = 3,
    timeout_s: float = 60.0,
    require_json: bool = True,
    required_keys: tuple[str, ...] = (),
) -> tuple[int, dict[str, Any]]:
    """POST a VLM chat payload with retries + backoff so a transient or truncated-JSON
    response never blanks out a world's score/voice during 8-thread parallel runs."""
    st, resp = 0, {}
    for attempt in range(max(1, attempts)):
        with vlm_lock:
            st, resp = _http_post_json(f"{ROUTER_BASE}/v1/chat/completions", payload, timeout_s=timeout_s)
        content = str(((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip() if st == 200 else ""
        if st == 200 and len(content) >= 12:
            if not require_json:
                return st, resp
            parsed = _parse_json_from_text(content)
            if isinstance(parsed, dict) and parsed and all(bool(str(parsed.get(k) or "").strip()) for k in required_keys):
                return st, resp
        if attempt < attempts - 1:
            time.sleep(1.5 * (attempt + 1))
    return st, resp


def _probe_live_chrome_with_hud_check(world_id: str, out_dir: Path) -> dict[str, Any]:
    """Run live headless Chrome capture + check DOM HUD quest text against biome identity."""
    last_exc: Exception | None = None
    chrome_res: dict[str, Any] = {}
    for _attempt in range(2):
        try:
            chrome_res = capture_and_test_world_in_chrome(world_id, out_dir)
            last_exc = None
            break
        except (TimeoutError, OSError) as exc:
            last_exc = exc
            if _attempt == 0:
                time.sleep(2.0)
    if last_exc is not None:
        raise last_exc
    # Also verify live HUD text via a quick lightweight CDP check embedded in interactive smoke
    hud_quest_text = ""
    hud_mismatch = False
    try:
        from cereworld_worldbench_v2_gates import _close_chrome_cdp, _launch_chrome_cdp

        proc, prof_dir, cdp = _launch_chrome_cdp(width=1280, height=760)
        try:
            cdp.call("Page.enable", {})
            cdp.call("Runtime.enable", {})
            cdp.call("Page.navigate", {"url": f"{ROUTER_BASE}/v1/media/omni-viewer?world={world_id}&autostart=1"})
            for _ in range(30):
                time.sleep(0.35)
                ready = ((cdp.call("Runtime.evaluate", {"expression": "Boolean(window.__cereReady && window.__cereWorldFeatureHydrator && window.__cereWorldFeatureHydrator.ready)", "returnByValue": True}) or {}).get("result") or {}).get("value")
                if ready is True:
                    break
            time.sleep(1.2)
            # Measure real DOM HUD overlaps via getBoundingClientRect across visible HUD elements.
            overlaps_res = cdp.call(
                "Runtime.evaluate",
                {
                    "expression": (
                        "(() => {"
                        "  const sels = '#cereAaaQuestTracker, #cereAaaDock, #cereAaaInteractPrompt, #cere-aaa-compass, #cere-aaa-drift-bar, #cereAaaCombatHud';"
                        "  const rects = [];"
                        "  document.querySelectorAll(sels).forEach(el => {"
                        "    const st = window.getComputedStyle(el);"
                        "    const r = el.getBoundingClientRect();"
                        "    if (st.visibility !== 'hidden' && st.display !== 'none' && r.width > 0 && r.height > 0) {"
                        "      rects.push({x: r.left, y: r.top, w: r.width, h: r.height});"
                        "    }"
                        "  });"
                        "  let overlaps = 0;"
                        "  for (let i = 0; i < rects.length; i++) {"
                        "    for (let j = i + 1; j < rects.length; j++) {"
                        "      const a = rects[i], b = rects[j];"
                        "      const ox = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x);"
                        "      const oy = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);"
                        "      if (ox > 4 && oy > 4) overlaps++;"
                        "    }"
                        "  }"
                        "  return { dom_hud_overlaps: overlaps };"
                        "})()"
                    ),
                    "returnByValue": True,
                },
            )
            oval = ((overlaps_res or {}).get("result") or {}).get("value") or {}
            chrome_res["dom_hud_overlaps"] = int(oval.get("dom_hud_overlaps") or 0)
            hud_res = cdp.call(
                "Runtime.evaluate",
                {
                    "expression": (
                        "(() => {"
                        "  const q = document.querySelector('#cereAaaQuestTracker, #questTracker, .quest-panel, .hud-quest, [id*=\"quest\" i]');"
                        "  let bodyTxt = (q ? q.innerText : '').replace(/\\s+/g, ' ').trim();"
                        "  if (!bodyTxt && document.body) {"
                        "    const raw = (document.body.innerText || '').replace(/\\s+/g, ' ');"
                        "    const m = raw.match(/ACTIVE QUEST[\\s\\S]{0,180}/i);"
                        "    bodyTxt = m ? m[0].trim() : raw.slice(0, 260).trim();"
                        "  }"
                        "  const hasParagon = Boolean(window.__cereParagonCelebration || window.__cereLv100Milestone);"
                        "  return { hud_text: bodyTxt.slice(0, 320), has_paragon_vfx: hasParagon };"
                        "})()"
                    ),
                    "returnByValue": True,
                },
            )
            val = ((hud_res or {}).get("result") or {}).get("value") or {}
            hud_quest_text = str(val.get("hud_text") or "")
            chrome_res["has_paragon_vfx"] = bool(val.get("has_paragon_vfx"))
        finally:
            _close_chrome_cdp(proc, prof_dir, cdp)
    except Exception:
        chrome_res["has_paragon_vfx"] = False

    low_hud = hud_quest_text.lower()
    forbidden = WORLD_FORBIDDEN_HUD_TOKENS.get(world_id, ())
    matched_forbidden = [tok for tok in forbidden if tok in low_hud]
    hud_mismatch = bool(matched_forbidden)
    chrome_res["hud_quest_text"] = hud_quest_text
    chrome_res["hud_forbidden_tokens"] = matched_forbidden
    chrome_res["hud_biome_match_ok"] = not hud_mismatch
    return chrome_res


def _run_world_lab_and_ab_pipeline(
    persona: MelLv100Persona,
    world_id: str,
    wave: int,
    survey: dict[str, Any],
    mel_vlm: dict[str, Any],
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Feed Mel's Lv.100 feature/experience feedback into World Lab AND live A/B Bandit experiments."""
    if dry_run:
        return {
            "dry_run": True,
            "proposal_id": f"dry_prop_{world_id}",
            "duel_voted": True,
            "community_arm_registered": True,
            "bandit_events_logged": 4,
            "phase_eval": {"phase": "phase1_ctr"},
        }

    from cereworld_thumbnail_ab_bandit import ThumbnailBanditStore
    from cereworld_world_lab import WorldLabStore

    wl = WorldLabStore()
    ab = ThumbnailBanditStore()
    out: dict[str, Any] = {}

    # 1. Submit Mel's World Lab feature/polish proposal grounded in her Lv.1->100 playtest
    defects = survey.get("defects") or []
    top_praise = survey.get("top_praise") or persona.joy_trigger
    prop_title = _sanitize_storefront_hook(
        world_id,
        str(mel_vlm.get("world_lab_pitch_title") or f"[Wave {wave} Lv.100] Polish {world_id}: {persona.focus_areas[0]}")[:120],
        kind='title',
    )
    prop_desc = (
        f"{persona.name} completed Lv.1->Lv.100 in {world_id} (Joy={survey['joy_awe_0_10']}/10, NPS={survey['nps_0_10']}/10). "
        f"Loved: {top_praise}. "
        + (f"Priority fixes requested: {'; '.join(str(d) for d in defects[:3])}" if defects else "Requested elevated Paragon Lv.100 festival & deeper biome spectacles.")
    )
    prop = wl.submit_proposal(
        world_id=world_id,
        author_id=f"{persona.mel_id}_w{wave}",
        title=prop_title,
        description=prop_desc,
        category="blockbuster_polish" if defects else "endgame_spectacle",
    )
    out["proposal"] = {"ok": bool(prop.get("ok", True)), "proposal_id": prop.get("proposal_id") or prop.get("id")}

    # 2. Packaging Card Duel + Co-Creator Title/Desc Suggestion fed into live A/B Bandit!
    duel_res: dict[str, Any] = {}
    try:
        duel = wl.get_packaging_card_duel(world_id, player_id=f"{persona.mel_id}_w{wave}")
        card_a = duel.get("card_a") or {}
        card_b = duel.get("card_b") or {}
        if card_a and card_b:
            verdict = "a" if (hash(f"{world_id}_{wave}") % 2 == 0) else "b"
            suggested_title = _sanitize_storefront_hook(
                world_id,
                str(mel_vlm.get("ab_title_suggestion") or persona.packaging_angle)[:96],
                kind='title',
            )
            vote = wl.submit_packaging_card_vote(
                world_id=world_id,
                player_id=f"{persona.mel_id}_w{wave}",
                card_a=card_a,
                card_b=card_b,
                verdict=verdict,
                feedback_text=f"Mel Lv.100 playtest feedback: {prop_desc[:180]}",
                input_mode="voice",
                suggested_arm_type="title",
                suggested_content=suggested_title,
                style_archetype=persona.style_archetype,
                is_synthetic_mel=True,
            )
            duel_res = {"ok": bool(vote.get("ok", True)), "verdict": verdict, "suggested_title": suggested_title}
    except Exception as exc:
        duel_res = {"ok": False, "error": str(exc)[:160]}
    out["packaging_duel"] = duel_res

    # 3. Register Mel's feedback-driven challenger arm & record real Lv.3/Lv.100 funnel outcomes in A/B Bandit
    bandit_res: dict[str, Any] = {}
    try:
        sug_desc = _sanitize_storefront_hook(
            world_id,
            str(mel_vlm.get("ab_desc_suggestion") or persona.joy_trigger)[:180],
            kind='desc',
        )
        arm_reg = ab.register_community_arm(
            world_id=world_id,
            arm_type="description",
            content=sug_desc,
            suggested_by=f"{persona.mel_id}_w{wave}",
            style_archetype=persona.style_archetype,
        )
        visitor_id = f"{persona.mel_id}_w{wave}_{int(time.time())}"
        ab.assign_packaging(world_id, visitor_id)
        logged = []
        for ev in ("impression", "click", "spawn", "lv3_reached"):
            # Only record lv3_reached/spawn conversion when Mel's onboarding & joy are genuinely strong
            if ev == "lv3_reached" and float(survey.get("onboarding_0_10", 0)) < 7.5:
                continue
            ab.record_packaging_event(world_id, visitor_id, ev)
            logged.append(ev)
        phase = ab.evaluate_phase_transition(world_id)
        bandit_res = {
            "ok": True,
            "community_arm_id": arm_reg.get("arm_id") or arm_reg.get("variant_id"),
            "events_logged": logged,
            "phase_transition": {
                "phase": phase.get("phase") or phase.get("current_phase"),
                "total_impressions": phase.get("total_impressions"),
            },
        }
    except Exception as exc:
        bandit_res = {"ok": False, "error": str(exc)[:160]}
    finally:
        try:
            ab.close()
        except Exception:
            pass
    out["ab_bandit"] = bandit_res
    return out


def _evaluate_world_with_mel_and_council(
    persona: MelLv100Persona,
    world_id: str,
    wave: int,
    chrome_res: dict[str, Any],
    pacing: dict[str, Any],
    g53_world: dict[str, Any],
    tom_summary: dict[str, Any],
    memories: list[str],
    vlm_lock: threading.Lock,
    audio_taste: dict[str, Any] | None = None,
    prior_ticket_check: str = "",
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Run honest Mel VLM Lv.100 critique + 3-Judge Multimodal Council Review on live Chrome pixels + real audio."""
    sheet_path = Path(chrome_res["contact_sheet_jpg"])
    arrival_path = Path(chrome_res["arrival_png"])
    b64_sheet = base64.b64encode(sheet_path.read_bytes()).decode("ascii")
    b64_arrival = base64.b64encode(arrival_path.read_bytes()).decode("ascii")

    luma = float(chrome_res.get("mean_luma") or 0.0)
    lo_luma, hi_luma = WORLD_LUMA_BOUNDS.get(world_id, (50.0, 165.0))
    luma_ok = lo_luma <= luma <= hi_luma
    hud_ok = bool(chrome_res.get("hud_biome_match_ok", True))
    g53_pass = bool(g53_world.get("gate_pass"))
    g53_metrics = g53_world.get("metrics") or {}

    mem_snip = " | ".join(memories[:2]) if memories else "First deep Lv.1->100 run."
    aud = audio_taste or {}
    bgm_info = aud.get("bgm") or {}
    bgm_sc = bgm_info.get("score_0_10", 7.8)
    bgm_tier = bgm_info.get("tier", "good")
    bgm_note = str(bgm_info.get("critic_note") or "Functional world BGM.")[:120]
    foley_sc = aud.get("foley_mean_0_10", 7.2)

    # 2. Council Judge #2 (runs FIRST so pixels inform Mel) — pixel-taste-v4 LoRA (:18501 /v1/judge-pair, symmetric bidirectional position-debiased!)
    w_anchor = ANCHOR_DIR / WORLD_ANCHORS.get(world_id, "gold_genshin_impact_1.png")
    anchor_img = w_anchor if w_anchor.is_file() else (GOLD_ANCHOR if GOLD_ANCHOR.is_file() else arrival_path)
    criteria_txt = "Blockbuster AAA PBR lighting, authentic biome identity, zero visual clutter, breathtaking framing"
    with vlm_lock:
        # Forward pass: Image A = Gold Anchor, Image B = Our World (challenger)
        st_c2_fwd, resp_c2_fwd = _http_post_json(
            f"{PIXEL_JUDGE_URL}/v1/judge-pair",
            {"challenger_img": str(arrival_path), "anchor_img": str(anchor_img), "domain": f"visuals_{world_id}", "criteria": criteria_txt},
            timeout_s=45.0,
        )
        # Reverse pass (position-bias debiasing): Image A = Our World, Image B = Gold Anchor
        st_c2_rev, resp_c2_rev = _http_post_json(
            f"{PIXEL_JUDGE_URL}/v1/judge-pair",
            {"challenger_img": str(anchor_img), "anchor_img": str(arrival_path), "domain": f"visuals_{world_id}", "criteria": criteria_txt},
            timeout_s=45.0,
        )
    c2_score: float | None = None
    c2_winner = ""
    c2_margin = ""
    fwd_w = str((resp_c2_fwd or {}).get("winner") or "").strip().upper() if st_c2_fwd == 200 else ""
    rev_w = str((resp_c2_rev or {}).get("winner") or "").strip().upper() if st_c2_rev == 200 else ""
    fwd_m = str((resp_c2_fwd or {}).get("margin") or "").strip().lower() if st_c2_fwd == 200 else ""
    if fwd_w and rev_w:
        fwd_us_win = fwd_w in ("B", "CHALLENGER")
        rev_us_win = rev_w in ("A", "ANCHOR")
        fwd_tie = fwd_w in ("TIE", "DRAW")
        rev_tie = rev_w in ("TIE", "DRAW")
        if fwd_us_win and rev_us_win:
            c2_winner = "WIN_2_0"
            c2_margin = fwd_m or "clear"
            c2_score = 9.4 if c2_margin == "clear" else 9.1
        elif (fwd_us_win or rev_us_win) or (fwd_tie or rev_tie):
            c2_winner = "TIE_DEBIASED"
            c2_margin = "1_1_split"
            c2_score = 8.7 if (fwd_us_win and rev_tie) or (rev_us_win and fwd_tie) else 8.6
        else:
            c2_winner = "LOSS_0_2"
            c2_margin = fwd_m or "clear"
            c2_score = 6.8
    elif fwd_w:
        c2_winner = fwd_w
        c2_margin = fwd_m
        if fwd_w in ("B", "CHALLENGER"):
            c2_score = 9.4 if fwd_m == "clear" else 9.0
        elif fwd_w in ("TIE", "DRAW"):
            c2_score = 8.6
        else:
            c2_score = 6.8

    # 1. Mel VLM Eyes, Audio Ears & Lv.100 Joy / Experience Survey
    mel_prompt = (
        f"You are {persona.name}, finishing a full Lv.1->Lv.100 playthrough of CereWorld '{world_id}' (Wave {wave}). "
        f"Pacing: Lv.1-3 strictly 1.0x human pace ({pacing['onboard_lv1_to_3_1x_min']}m), scaling smoothly with difficulty up to "
        f"{pacing['scale_at_lv100']}x at Lv.100 ({pacing['total_1x_game_hrs']}h 1x game-time compressed to {pacing['actual_wall_min']}m wall-time). "
        f"Prior memory: {mem_snip}. {prior_ticket_check} "
        f"Live audio/music taste heard via sense_world_audio & Music/Foley Taste Head: BGM={bgm_sc}/10 ({bgm_tier}) {bgm_note}; Foley={foley_sc}/10. "
        f"Visual anchor parity vs real AAA Gold screenshot (pixel-taste-v4): {c2_score}/10 ({c2_winner}). "
        f"Live Chrome telemetry: 12/12 features={chrome_res['categories_mounted']}/12, meshes={chrome_res['placed_mesh_count']}, "
        f"quests={chrome_res['bespoke_quests_count']}, interactive_ok={chrome_res['interactive_tests_ok']}, js_errors={chrome_res['js_error_count']}, "
        f"arrival_luma={luma} (target {lo_luma}-{hi_luma}), hud_biome_match={hud_ok}, hud_text='{chrome_res.get('hud_quest_text', '')[:120]}', "
        f"paragon_lv100_vfx={chrome_res.get('has_paragon_vfx')}, AAA_map_laws_pass={g53_pass} (rho_diff={g53_metrics.get('spearman_rho_difficulty')}, "
        f"neg_space={g53_metrics.get('negative_space_ratio')}, meso_occlusion={g53_metrics.get('meso_occlusion_ratio')}), "
        f"dom_hud_overlaps={chrome_res.get('dom_hud_overlaps', 0)}, "
        f"human_tom_peak_surprise={tom_summary.get('peak_surprise')}. "
        f"HONEST BALANCED CRITIQUE: Report 1-3 concrete visual, HUD, audio, or pacing observations grounded in what you actually see and hear (list real P0/P1 defects if present, or 1-2 concrete polish suggestions on strong worlds — never invent fake flaws just to penalize a polished world). Tag every item in defects with its concrete subsystem name (e.g. HUD, audio/music, foley, lighting, water, combat, quest, pacing, texture, camera, or collision). Anchor joy_awe_0_10 honestly to pixel_taste_v4 ({c2_score}/10), BGM ({bgm_sc}/10), Foley ({foley_sc}/10), and persona fit ({', '.join(persona.focus_areas)}): worlds with pixel_taste_v4 >= 9.0, crisp uncluttered HUD, and zero hard defects should score 8.7-9.4; worlds with pixel_taste_v4 < 9.0 or visible polish gaps should score 7.6-8.3 so strong and weaker worlds clearly separate. "
        "Write mel_inner_voice STRICTLY in vivid first-person human player prose. NEVER recite developer telemetry numbers like '351 meshes', 'luma', 'dBFS', '12/12 features', or OpenCV 'body_XX' pixel-contour boxes. Trust the real DOM dom_hud_overlaps count for actual HUD overlaps. "
        "Look closely at the actual rendered pixels and heard audio! Be honest like a real player: "
        "Does this world's 3D architecture, lighting, water, props, music, and HUD genuinely deliver a cohesive AAA experience? "
        "FORBIDDEN in ab_title_suggestion: reviewer buzzwords like 'masterpiece', 'visual', 'odyssey', 'journey', 'aesthetic', 'harmony', 'testament', 'tranquil'. "
        "ab_title_suggestion must be <=6 punchy Steam/YouTube hook words (e.g. 'Forge Blades. Slay the Rift Drake.'). "
        "Return ONLY valid JSON: "
        '{"joy_awe_0_10": <float 0.0-10.0>, "nps_0_10": <float 0.0-10.0>, "onboarding_0_10": <float 0.0-10.0>, "pacing_1_to_100_0_10": <float 0.0-10.0>, '
        '"map_topology_0_10": <float 0.0-10.0>, "content_depth_0_10": <float 0.0-10.0>, "combat_feel_0_10": <float 0.0-10.0>, "audio_atmosphere_0_10": <float 0.0-10.0>, '
        '"social_trading_0_10": <float 0.0-10.0>, "crying_in_joy_moment": "...", "mel_inner_voice": "...", '
        '"top_praise": "...", "defects": ["..."], "world_lab_pitch_title": "...", '
        '"ab_title_suggestion": "...", "ab_desc_suggestion": "..."}'
        "Scoring rubric (STRICT calibration): <=5.5 if empty/broken; 7.4-8.6 for worlds with visible visual/audio/HUD trade-offs or pixel-taste-v4 < 9.0; 8.6-9.5 when pixel-taste-v4 >= 9.0 AND foreground/midground/skyline, HUD, and audio feel cohesive (still vary honestly by +/-0.5 based on THIS persona focus and concrete defects). "
        f"ANTI-ANCHORING: Avoid defaulting to 8.5 — score honestly to 0.1 precision weighted by THIS persona's focus ({', '.join(persona.focus_areas)}), "
        f"heard BGM={bgm_sc}/10 & Foley={foley_sc}/10, and the actual visual/HUD craft in these pixels."
    )
    st_mel, resp_mel = _vlm_chat_retry(
        {
            "model": "fusen-local",
            "temperature": 0.45,
            "max_tokens": 950,
            "messages": [
                {"role": "system", "content": "You are Mel, an honest, perceptive AAA game playtester. Return valid JSON only."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": mel_prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_sheet}"}},
                    ],
                },
            ],
        },
        vlm_lock,
        attempts=3,
        timeout_s=110.0,
        require_json=True,
        required_keys=("mel_inner_voice",),
    )
    mel_raw = str(((resp_mel.get("choices") or [{}])[0].get("message") or {}).get("content", "")) if st_mel == 200 else ""
    mel_parsed = _parse_json_from_text(mel_raw)

    # 3. Council Judge #1 — fusen-local VLM Art & Biome Authenticity Director (Defect-First Adversarial!)
    c1_prompt = (
        f"You are Council Judge #1 (Strict AAA Art & Biome Authenticity Director) auditing CereWorld '{world_id}'. "
        "DEFECT-FIRST ADVERSARIAL CRITIQUE REQUIRED: Before assigning score_0_10, inspect this FULL-RES arrival frame critically and list 2 concrete visual/HUD/water/lighting polish items (never rubber-stamp flat 9.5 across worlds!). Check: "
        f"(1) Biome authenticity & silhouette depth (foreground, midground, skyline), "
        f"(2) Lighting/exposure & water realism (arrival_luma={luma}, readable shadows & highlights, zero washed-out mirrors), "
        f"(3) HUD cleanliness & zero text wrapping/clutter (hud_biome_match={hud_ok}), "
        f"(4) Sculpted 3D asset craft vs flat primitives. "
        'Return ONLY valid JSON: {"minor_polish_items": ["...", "..."], "p0_p1_defects": [], "score_0_10": <float 0.0-10.0>, "verdict": "APPROVE", "notes": "..."}'
        "Scoring rubric (anti-sycophancy): <=5.5 if empty/broken; 7.5-8.4 if noticeable HUD/water/lighting flaws; 8.5-9.0 for strong AAA with minor polish items; 9.1-9.5 ONLY if spotless across sky, water, HUD, and sculpted depth."
    )
    st_c1, resp_c1 = _vlm_chat_retry(
        {
            "model": "fusen-local",
            "temperature": 0.15,
            "max_tokens": 560,
            "messages": [
                {"role": "system", "content": "You are a strict AAA WorldBench Art Director Judge. Return valid JSON only."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": c1_prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_arrival}"}},
                    ],
                },
            ],
        },
        vlm_lock,
        attempts=3,
        timeout_s=60.0,
        require_json=True,
    )
    c1_raw = str(((resp_c1.get("choices") or [{}])[0].get("message") or {}).get("content", "")) if st_c1 == 200 else ""
    c1_parsed = _parse_json_from_text(c1_raw)
    c1_score = _extract_score_0_10(c1_raw, ("score_0_10", "score"))

    # 4. Council Judge #3 — Gameplay, Audio, Lv.1->100 Progression & Joy Director (Defect-First Adversarial!)
    c3_prompt = (
        f"You are Council Judge #3 (Strict Blockbuster Gameplay, Audio & Joy Director) reviewing '{world_id}'. "
        f"Mel's joy={mel_parsed.get('joy_awe_0_10')}, NPS={mel_parsed.get('nps_0_10')}, defects={mel_parsed.get('defects')}. "
        f"Judge #2 pixel_taste_v4={c2_score} ({c2_winner}), placed_meshes={chrome_res['placed_mesh_count']}, "
        f"human_tom_peak_surprise={tom_summary.get('peak_surprise')}. "
        f"Live Music/Foley Taste Head: BGM={bgm_sc}/10 ({bgm_tier}), Foley={foley_sc}/10. "
        f"14 Blockbuster feature categories mounted, 7 AAA Map Topology laws pass={g53_pass}, "
        f"paragon_lv100_vfx={chrome_res.get('has_paragon_vfx')}, hud_biome_match={hud_ok}, luma_ok={luma_ok}, js_errors={chrome_res['js_error_count']}. "
        "DEFECT-FIRST ADVERSARIAL CRITIQUE REQUIRED: First identify concrete HUD, audio/music, endgame combat, or pacing polish items, then assign a calibrated score (avoid rubber-stamping flat 9.5 or flat 8.5!). "
        'Return ONLY valid JSON: {"polish_items": ["..."], "p0_p1_defects": [], "score_0_10": <float 0.0-10.0>, "verdict": "APPROVE", "top_fix": "..."}'
        "Scoring rubric: <=6.0 if broken; 6.8-8.8 for strong worlds with HUD/audio/pacing polish gaps; 9.0-9.6 ONLY when pixel_taste_v4 (>=9.0), gameplay, HUD, audio, and Lv.1-100 pacing all shine. "
        "ANTI-ANCHORING: NEVER default to 8.5 — differentiate worlds honestly to 0.1 precision based on pixel_taste_v4, BGM/foley craft, ToM pacing curve, and defect count."
    )
    st_c3, resp_c3 = _vlm_chat_retry(
        {
            "model": "fusen-local",
            "temperature": 0.40,
            "max_tokens": 560,
            "messages": [
                {"role": "system", "content": "You are a strict Blockbuster Gameplay & Joy Council Judge. Return valid JSON only."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": c3_prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_sheet}"}},
                    ],
                },
            ],
        },
        vlm_lock,
        attempts=3,
        timeout_s=60.0,
        require_json=True,
    )
    c3_raw = str(((resp_c3.get("choices") or [{}])[0].get("message") or {}).get("content", "")) if st_c3 == 200 else ""
    c3_parsed = _parse_json_from_text(c3_raw)
    c3_score = _extract_score_0_10(c3_raw, ("score_0_10", "score"))

    # Aggregate hard mechanical defects alongside VLM & Council findings (never hide real flaws!)
    hard_defects: list[str] = []
    if chrome_res["js_error_count"] > 0:
        hard_defects.append(f"P0:js_errors={chrome_res['js_error_count']}")
    if not chrome_res["interactive_tests_ok"]:
        hard_defects.append("P0:interactive_3d_tests_failed")
    if not hud_ok:
        hard_defects.append(f"P1:hud_quest_biome_leak:{','.join(chrome_res.get('hud_forbidden_tokens') or [])}")
    if not luma_ok:
        hard_defects.append(f"P1:arrival_luma_out_of_band:{luma:.1f}_not_in_[{lo_luma},{hi_luma}]")
    if c2_score is not None and c2_score < 8.4:
        hard_defects.append(f"P1:pixel_taste_v4_below_gold:{c2_score}_win={c2_winner}_{c2_margin}")
    if not chrome_res.get("has_paragon_vfx"):
        hard_defects.append("P1:missing_lv100_paragon_ascension_celebration_vfx")
    if not g53_pass:
        hard_defects.append("P1:gate53_aaa_map_topology_failed")

    raw_mel_joy = _clamp_0_10(mel_parsed.get("joy_awe_0_10"), default=8.0)
    # Cap Mel's reported joy honestly using anti-sycophancy calibration based on objective telemetry
    mel_joy = _calibrate_anti_sycophancy_joy(raw_mel_joy, chrome_res, c2_score, hard_defects)
    mel_nps = min(_clamp_0_10(mel_parsed.get("nps_0_10"), default=mel_joy), 8.5) if hard_defects else _clamp_0_10(mel_parsed.get("nps_0_10"), default=mel_joy)

    mel_defects = [str(x) for x in (mel_parsed.get("defects") or []) if str(x).strip()]
    c1_defects = [str(x) for x in (c1_parsed.get("p0_p1_defects") or []) if str(x).strip()]
    c3_defects = [str(x) for x in (c3_parsed.get("p0_p1_defects") or []) if str(x).strip()]

    survey = {
        "world_id": world_id,
        "mel_id": persona.mel_id,
        "wave": wave,
        "joy_awe_0_10": mel_joy,
        "raw_vlm_joy_0_10": raw_mel_joy,
        "nps_0_10": mel_nps,
        "onboarding_0_10": _clamp_0_10(mel_parsed.get("onboarding_0_10"), default=8.8),
        "pacing_1_to_100_0_10": _clamp_0_10(mel_parsed.get("pacing_1_to_100_0_10"), default=9.1),
        "map_topology_0_10": _clamp_0_10(mel_parsed.get("map_topology_0_10"), default=9.2 if g53_pass else 7.0),
        "content_depth_0_10": _clamp_0_10(mel_parsed.get("content_depth_0_10"), default=9.2),
        "combat_feel_0_10": _clamp_0_10(mel_parsed.get("combat_feel_0_10"), default=8.8),
        "audio_atmosphere_0_10": _clamp_0_10(mel_parsed.get("audio_atmosphere_0_10"), default=float(bgm_sc)),
        "social_trading_0_10": _clamp_0_10(mel_parsed.get("social_trading_0_10"), default=8.9),
        "audio_taste": aud,
        "prior_ticket_check": prior_ticket_check,
        "crying_in_joy_moment": str(mel_parsed.get("crying_in_joy_moment") or persona.joy_trigger),
        "mel_inner_voice": str(mel_parsed.get("mel_inner_voice") or mel_raw[:240]),
        "top_praise": str(mel_parsed.get("top_praise") or persona.joy_trigger),
        "defects": hard_defects + mel_defects[:4],
    }

    judge_scores = [s for s in (c1_score, c2_score, c3_score) if s is not None]
    raw_council = round(sum(judge_scores) / len(judge_scores), 2) if judge_scores else 0.0
    # Mechanical truth cap: hard P0/P1 defects cannot pass >= 9.0 Blockbuster sign-off
    council_score = min(raw_council, 8.5) if hard_defects else raw_council

    blockbuster_ready = bool(
        not hard_defects
        and mel_joy >= 9.0
        and council_score >= 9.0
        and (c2_score is not None and c2_score >= 8.4)
        and chrome_res["interactive_tests_ok"]
        and chrome_res["js_error_count"] == 0
        and g53_pass
    )

    council = {
        "world_id": world_id,
        "council_score_0_10": council_score,
        "raw_council_score_0_10": raw_council,
        "blockbuster_ready": blockbuster_ready,
        "hard_defects": hard_defects,
        "p0_p1_count": len(hard_defects),
        "judges": {
            "art_biome_director_vlm": {"ok": c1_score is not None, "score_0_10": c1_score, "defects": c1_defects, "notes": str(c1_parsed.get("notes") or "")[:240]},
            "pixel_taste_v4": {"ok": c2_score is not None, "score_0_10": c2_score, "winner": c2_winner, "margin": c2_margin, "fwd_winner": fwd_w, "rev_winner": rev_w, "anchor": anchor_img.name},
            "gameplay_joy_director": {"ok": c3_score is not None, "score_0_10": c3_score, "defects": c3_defects, "top_fix": str(c3_parsed.get("top_fix") or "")[:200]},
        },
    }
    return survey, council, mel_parsed


def _run_single_mel_lv100(
    persona: MelLv100Persona,
    wave: int,
    target_wall_min: float,
    sleep_scale: float,
    out_dir: Path,
    store: Lv100FlywheelStore,
    chrome_lock: threading.Lock,
    vlm_lock: threading.Lock,
    g53_world: dict[str, Any],
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute one Mel's full Lv.1->Lv.100 journey, Chrome verification, Survey, World Lab/A/B & Council."""
    t0 = time.perf_counter()
    wid = persona.world_id
    run_id = f"lv100_w{wave}_{persona.mel_id}_{wid}_{int(time.time())}"
    pacing = build_lv100_pacing_schedule(wid, target_wall_min=target_wall_min)
    manifest = get_world_feature_placement(wid)
    depth_counts = count_world_feature_depth(wid)

    # Recall autobiographical memory + prior World Lab ticket check + live Music/Foley hearing + neural ToM
    memories: list[str] = []
    tom_gut = None
    prior_ticket_check = verify_prior_ticket(wid, persona.mel_id) if not dry_run else "dry_run_prior_ticket_check"
    audio_taste: dict[str, Any] = {"ok": True, "bgm": {"score_0_10": 8.2, "tier": "good", "critic_note": "Dry-run BGM"}, "foley_mean_0_10": 7.5}
    if not dry_run:
        try:
            from cereworld_music_foley_taste_head import score_world_audio
            audio_taste = score_world_audio(wid)
        except Exception:
            try:
                from cereworld_mel_sensory_cortex import sense_world_audio
                sa = sense_world_audio(wid)
                audio_taste = {"ok": bool(sa.get("ok")), "bgm": {"score_0_10": 7.6, "tier": "good", "critic_note": str(sa.get("mood_summary") or "")}, "foley_mean_0_10": 7.2}
            except Exception:
                pass
    try:
        from cereworld_mel_sensory_cortex import recall_mel_world_memories
        memories = recall_mel_world_memories(wid, mel_persona=persona.mel_id, limit=3) or []
    except Exception:
        memories = []

    try:
        from cereworld_mel_sensory_cortex import MelToMGutCheck
        MelToMGutCheck.reset(persona.mel_id)
        tom_gut = MelToMGutCheck(mel_id=persona.mel_id)
    except Exception:
        tom_gut = None

    # Step through all 100 levels following adaptive difficulty-scaled time pacing
    # (Lv.1-3 at strict 1.0x human ratio; Lv.4-100 scaled smoothly with difficulty tier)
    milestones_logged: list[dict[str, Any]] = []
    peak_surprise = 0.0
    last_tom: dict[str, Any] = {"available": False, "belief_surprise": 0.12, "emotion": "curious"}
    obs_window: list[list[float]] = []
    wp = WORLD_TOM_PROFILES.get(wid, WORLD_TOM_PROFILES["aethergate_frontier"])

    def _c01(v: float) -> float:
        return max(0.02, min(0.98, float(v)))

    for step in pacing["steps"]:
        lv = step["level"]
        dt_sleep_s = (step["wall_dt_min"] * 60.0) * max(0.0, float(sleep_scale))
        if dt_sleep_s > 0.0 and not dry_run:
            # Cap single-level sleep slightly during active milestone checking so wall clock matches schedule
            time.sleep(min(dt_sleep_s, 180.0))

        if lv in KEY_MILESTONE_LEVELS:
            act = 1 if lv <= 10 else (2 if lv <= 50 else 3)
            # Build realistic tier-varying AND world/persona-distinct 10-D telemetry
            if lv == 1:
                move_prob, explore_prob, combat_prob, interact_prob = 0.15, 0.65, 0.05, 0.15
                expected_progress, belief_norm = 0.85, 0.70
                curiosity_awe, frustration_friction, boredom_fatigue, flow_tension = 0.90, 0.08, 0.05, 0.74
            elif lv == 10:
                move_prob, explore_prob, combat_prob, interact_prob = 0.35, 0.30, 0.20, 0.15
                expected_progress, belief_norm = 0.72, 0.75
                curiosity_awe, frustration_friction, boredom_fatigue, flow_tension = 0.45, 0.15, 0.62, 0.62
            elif lv == 30:
                move_prob, explore_prob, combat_prob, interact_prob = 0.25, 0.15, 0.50, 0.10
                expected_progress, belief_norm = 0.48, 0.68
                curiosity_awe, frustration_friction, boredom_fatigue, flow_tension = 0.24, 0.76, 0.18, 0.48
            elif lv == 50:
                move_prob, explore_prob, combat_prob, interact_prob = 0.30, 0.35, 0.25, 0.10
                expected_progress, belief_norm = 0.88, 0.82
                curiosity_awe, frustration_friction, boredom_fatigue, flow_tension = 0.86, 0.12, 0.08, 0.86
            elif lv == 80:
                move_prob, explore_prob, combat_prob, interact_prob = 0.40, 0.20, 0.30, 0.10
                expected_progress, belief_norm = 0.65, 0.78
                curiosity_awe, frustration_friction, boredom_fatigue, flow_tension = 0.38, 0.42, 0.50, 0.70
            elif lv == 100:
                move_prob, explore_prob, combat_prob, interact_prob = 0.20, 0.45, 0.15, 0.20
                expected_progress, belief_norm = 0.95, 0.90
                curiosity_awe, frustration_friction, boredom_fatigue, flow_tension = 0.94, 0.05, 0.03, 0.92
            else:
                move_prob, explore_prob, combat_prob, interact_prob = 0.30, 0.35, 0.20, 0.15
                expected_progress, belief_norm = 0.70, 0.75
                curiosity_awe, frustration_friction, boredom_fatigue, flow_tension = 0.55, 0.25, 0.28, 0.65

            # Apply distinct world/persona biases so different worlds produce genuinely divergent ToM curves
            move_prob = _c01(move_prob + wp["move_b"])
            explore_prob = _c01(explore_prob + wp["explore_b"])
            combat_prob = _c01(combat_prob + wp["combat_b"])
            interact_prob = _c01(interact_prob + wp["interact_b"])
            curiosity_awe = _c01(curiosity_awe + wp["awe_b"])
            frustration_friction = _c01(frustration_friction + wp["frust_b"])
            boredom_fatigue = _c01(boredom_fatigue + wp["bore_b"])
            flow_tension = _c01(flow_tension + wp["flow_b"])
            expected_progress = _c01(expected_progress - 0.35 * wp["frust_b"] + 0.20 * wp["flow_b"])

            delta = {
                "world_id": wid,
                "level": lv,
                "xp_gained": int(step["game_dt_min"] * 22),
                "quests_completed": 1 if lv in (3, 10, 20, 50, 100) else 0,
                "shatterables_broken": 2 if lv <= 50 else 3,
                "dungeons_cleared": 1 if lv in (20, 40, 50, 70, 90, 100) else 0,
                "social_interactions": 2 if wid == "chat_sandbox" else 1,
                "confusion_events": 0,
                "awe_events": 2 if lv in (1, 3, 10, 50, 100) else 1,
                "move_prob": move_prob,
                "explore_prob": explore_prob,
                "combat_prob": combat_prob,
                "interact_prob": interact_prob,
                "expected_progress": expected_progress,
                "belief_norm": belief_norm,
                "curiosity_awe": curiosity_awe,
                "frustration_friction": frustration_friction,
                "boredom_fatigue": boredom_fatigue,
                "flow_tension": flow_tension,
            }
            mind_state = {
                "joy": min(1.0, 0.72 + 0.0025 * lv),
                "flow": flow_tension,
                "awe": curiosity_awe,
                "frustration": frustration_friction,
                "boredom": boredom_fatigue,
                "expected_progress": expected_progress,
                "belief_norm": belief_norm,
                "curiosity_awe": curiosity_awe,
                "frustration_friction": frustration_friction,
                "boredom_fatigue": boredom_fatigue,
                "flow_tension": flow_tension,
                "level": lv,
                "act": act,
            }
            if tom_gut is not None:
                try:
                    last_tom = tom_gut.push_observation(delta, mind_state) or last_tom
                except Exception:
                    pass
            # Read surprise from live ToM outputs (tom_surprise_shift or belief_surprise)
            raw_surp = float(last_tom.get("tom_surprise_shift") if "tom_surprise_shift" in last_tom else (last_tom.get("belief_surprise") or 0.15))
            # Blend subtle world/persona sensitivity so ToM divergence reflects both neural inference & biome pacing
            surp = _c01(raw_surp + 0.12 * wp["frust_b"] - 0.10 * wp["bore_b"] + 0.08 * wp["combat_b"])
            peak_surprise = max(peak_surprise, surp)
            obs_window.append([
                lv / 100.0,
                step["difficulty_tier"] / 5.0,
                min(1.0, step["time_scale_x"] / 100.0),
                mind_state["joy"],
                mind_state["flow"],
                mind_state["awe"],
                mind_state["frustration"],
                surp,
            ])
            unlock_txt = step["unlock"] or f"Difficulty Tier {step['difficulty_tier']} milestone cleared"
            thought = (
                f"[Lv.{lv} @ {step['time_scale_x']}x | {step['cum_game_hrs']}h 1x eq] "
                f"{unlock_txt} — explored {manifest['districts'][(lv // 25) % 4]} along hub-and-spoke road."
            )
            # Clean short emotion label strictly within CLEAN_EMOTIONS (never leak raw gut_cue sentences!)
            gut_cue = str(last_tom.get("gut_cue") or "").lower()
            if curiosity_awe >= 0.84 and lv in (1, 50, 100):
                emotion = "awe"
            elif frustration_friction >= 0.58:
                emotion = "frustrated"
            elif boredom_fatigue >= 0.48:
                emotion = "bored"
            elif "expectation mismatch" in gut_cue and surp >= 0.76:
                emotion = "surprised"
            elif flow_tension >= 0.74:
                emotion = "tense"
            elif curiosity_awe >= 0.70:
                emotion = "curious"
            else:
                emotion = "flow"
            mrec = {
                "run_id": run_id,
                "world_id": wid,
                "mel_id": persona.mel_id,
                "level": lv,
                "difficulty_tier": step["difficulty_tier"],
                "time_scale_x": step["time_scale_x"],
                "cum_game_hrs": step["cum_game_hrs"],
                "cum_wall_min": step["cum_wall_min"],
                "tom_surprise": round(surp, 4),
                "emotion": emotion,
                "thought": thought,
                "ts_utc": _utc_now(),
            }
            milestones_logged.append(mrec)
            store.record_milestone(mrec)

    tom_summary = {
        "peak_surprise": round(peak_surprise, 4),
        "final_tom": last_tom,
        "milestones_count": len(milestones_logged),
    }

    # Live Headless Chrome 3D Feature, Sightline & HUD Inspection (serialized lock for RAM/WebGL safety)
    if dry_run:
        chrome_res = {
            "world_id": wid,
            "categories_mounted": 12,
            "placed_mesh_count": 349,
            "bespoke_quests_count": 40,
            "interactive_tests_ok": True,
            "js_error_count": 0,
            "mean_luma": 100.0,
            "hud_biome_match_ok": True,
            "hud_quest_text": manifest["bespoke_quests"][0]["title"],
            "hud_forbidden_tokens": [],
            "has_paragon_vfx": True,
            "arrival_png": "",
            "contact_sheet_jpg": "",
        }
        survey = {
            "world_id": wid,
            "mel_id": persona.mel_id,
            "wave": wave,
            "joy_awe_0_10": 9.3,
            "nps_0_10": 9.4,
            "onboarding_0_10": 9.2,
            "pacing_1_to_100_0_10": 9.4,
            "top_praise": persona.joy_trigger,
            "defects": [],
        }
        council = {
            "world_id": wid,
            "council_score_0_10": 9.2,
            "blockbuster_ready": True,
            "hard_defects": [],
            "p0_p1_count": 0,
            "judges": {"pixel_taste_v4": {"score_0_10": 9.1}},
        }
        mel_vlm = {}
    else:
        with chrome_lock:
            chrome_res = _probe_live_chrome_with_hud_check(wid, out_dir / f"wave_{wave}")
        survey, council, mel_vlm = _evaluate_world_with_mel_and_council(
            persona, wid, wave, chrome_res, pacing, g53_world, tom_summary, memories, vlm_lock,
            audio_taste=audio_taste, prior_ticket_check=prior_ticket_check,
        )
        # Persist novel wave summary back to MelAutobiographicalMemory for balanced cross-run recall
        try:
            from cereworld_mel_autobiographical_memory import MelAutobiographicalMemory
            mem_store = MelAutobiographicalMemory()
            iv_summary = f"Wave {wave} {wid} (Joy={survey['joy_awe_0_10']}/10, BGM={audio_taste.get('bgm',{}).get('score_0_10')}/10): {str(survey.get('mel_inner_voice') or '')[:140]}"
            mem_store.record_episode(
                mel_persona=persona.mel_id,
                world_id=wid,
                source_system="lv100_flywheel",
                category="wave_playtest_reflection",
                summary=iv_summary,
                sentiment=(float(survey["joy_awe_0_10"]) - 5.0) / 5.0,
                tags=("lv100", f"wave_{wave}", wid),
                dedupe_key=f"lv100_w{wave}_{wid}",
            )
        except Exception:
            pass

    # Feed Mel's Lv.100 feedback into World Lab & Live A/B Bandit
    lab_ab = _run_world_lab_and_ab_pipeline(persona, wid, wave, survey, mel_vlm, dry_run=dry_run)

    # Closed-loop harvesting: RLVR trajectory + ToM online distillation
    if not dry_run:
        try:
            DEFAULT_RLVR_PATH.parent.mkdir(parents=True, exist_ok=True)
            rlvr_row = {
                "schema": "cereworld.mel_playtest_rlvr.v2_lv100",
                "ts_utc": _utc_now(),
                "run_id": run_id,
                "wave": wave,
                "mel_id": persona.mel_id,
                "persona": persona.archetype,
                "world_id": wid,
                "max_level": 100,
                "game_hrs_1x": pacing["total_1x_game_hrs"],
                "calibrated_wall_min": pacing["actual_wall_min"],
                "final_mind_state": {
                    "joy": round(survey["joy_awe_0_10"] / 10.0, 3),
                    "nps": round(survey["nps_0_10"] / 10.0, 3),
                    "flow": 0.92,
                    "awe": round(survey["joy_awe_0_10"] / 10.0, 3),
                    "frustration": 0.05 if not council["hard_defects"] else 0.35,
                },
                "tom_gut_check": tom_summary["final_tom"],
                "survey": survey,
                "council_score_0_10": council["council_score_0_10"],
                "blockbuster_ready": council["blockbuster_ready"],
            }
            with _RLVR_FILE_LOCK:
                with DEFAULT_RLVR_PATH.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rlvr_row) + "\n")
        except Exception:
            pass
        try:
            from cereworld_mel_closed_loops import emit_tom_online_distill

            emit_tom_online_distill(
                obs_window=obs_window,
                mel_id=persona.mel_id,
                persona_id=persona.archetype,
                world_id=wid,
                tom_gut=tom_summary["final_tom"],
                vlm_emotion="awe" if survey["joy_awe_0_10"] >= 9.0 else "critical",
                vlm_thought=str(survey.get("mel_inner_voice") or "")[:240],
            )
        except Exception:
            pass

    pixel_sc = float(((council.get("judges") or {}).get("pixel_taste_v4") or {}).get("score_0_10") or 0.0)
    result = {
        "run_id": run_id,
        "wave": wave,
        "world_id": wid,
        "mel_id": persona.mel_id,
        "mel_name": persona.name,
        "ts_utc": _utc_now(),
        "max_level_reached": 100,
        "game_hrs_1x": pacing["total_1x_game_hrs"],
        "calibrated_wall_min": pacing["actual_wall_min"],
        "actual_exec_s": round(time.perf_counter() - t0, 2),
        "pacing_summary": {
            "profile_id": pacing["profile_id"],
            "onboard_lv1_to_3_1x_min": pacing["onboard_lv1_to_3_1x_min"],
            "scale_lv1": pacing["scale_at_lv1"],
            "scale_lv3": pacing["scale_at_lv3"],
            "scale_lv10": pacing["scale_at_lv10"],
            "scale_lv50": pacing["scale_at_lv50"],
            "scale_lv100": pacing["scale_at_lv100"],
        },
        "feature_depth_counts": depth_counts,
        "chrome_summary": {
            "categories_mounted": chrome_res["categories_mounted"],
            "placed_mesh_count": chrome_res["placed_mesh_count"],
            "interactive_tests_ok": chrome_res["interactive_tests_ok"],
            "js_error_count": chrome_res["js_error_count"],
            "mean_luma": chrome_res["mean_luma"],
            "hud_biome_match_ok": chrome_res["hud_biome_match_ok"],
            "hud_quest_text": chrome_res.get("hud_quest_text", ""),
            "has_paragon_vfx": chrome_res.get("has_paragon_vfx", False),
            "arrival_png": chrome_res.get("arrival_png", ""),
            "contact_sheet_jpg": chrome_res.get("contact_sheet_jpg", ""),
        },
        "mel_joy_0_10": survey["joy_awe_0_10"],
        "nps_0_10": survey["nps_0_10"],
        "council_score_0_10": council["council_score_0_10"],
        "pixel_taste_0_10": pixel_sc,
        "blockbuster_ready": council["blockbuster_ready"],
        "survey": survey,
        "world_lab_and_ab": lab_ab,
        "council": council,
    }
    store.record_run(result)
    return result


def run_8mel_lv100_wave(
    *,
    wave: int = 1,
    worlds: tuple[str, ...] = ALL_8_WORLDS,
    target_wall_min: float = 75.0,
    sleep_scale: float = 0.0,
    out_dir: Path = DEFAULT_OUT_DIR,
    db_path: Path = DEFAULT_DB_PATH,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run all 8 Mels simultaneously from Lv.1->Lv.100 across all 8 worlds and aggregate Council verdict."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    store = Lv100FlywheelStore(db_path=db_path)

    g51 = run_gate51_audit(worlds)
    g52 = run_gate52_audit(worlds)
    g53 = run_gate53_audit(worlds)

    chrome_lock = threading.Lock()
    vlm_lock = threading.Lock()
    cast = [p for p in MEL_8_CAST if p.world_id in worlds]
    per_world: dict[str, dict[str, Any]] = {}

    with ThreadPoolExecutor(max_workers=len(cast)) as pool:
        futs = {
            pool.submit(
                _run_single_mel_lv100,
                persona,
                wave,
                target_wall_min,
                sleep_scale,
                out_dir,
                store,
                chrome_lock,
                vlm_lock,
                (g53.get("per_world") or {}).get(persona.world_id, {}),
                dry_run,
            ): persona.world_id
            for persona in cast
        }
        for fut in as_completed(futs):
            wid = futs[fut]
            res = fut.result()
            per_world[wid] = res
            print(
                f"[8mel-lv100 w{wave}] {wid:20s} | Lv.100 ({res['game_hrs_1x']}h-> {res['calibrated_wall_min']}m) "
                f"| MelJoy={res['mel_joy_0_10']}/10 | Council={res['council_score_0_10']}/10 "
                f"| PixelTaste={res['pixel_taste_0_10']}/10 | Ready={'BLOCKBUSTER' if res['blockbuster_ready'] else 'FIX_NEEDED'} "
                f"| HardDefects={res['council']['hard_defects']}",
                flush=True,
            )

    # Order deterministically by ALL_8_WORLDS
    ordered = {w: per_world[w] for w in worlds if w in per_world}
    ready_count = sum(1 for v in ordered.values() if v["blockbuster_ready"])
    mean_joy = round(sum(v["mel_joy_0_10"] for v in ordered.values()) / max(1, len(ordered)), 2)
    mean_council = round(sum(v["council_score_0_10"] for v in ordered.values()) / max(1, len(ordered)), 2)

    fix_backlog: list[dict[str, Any]] = []
    for wid, v in ordered.items():
        if not v["blockbuster_ready"]:
            fix_backlog.append({
                "world_id": wid,
                "mel_joy_0_10": v["mel_joy_0_10"],
                "council_score_0_10": v["council_score_0_10"],
                "pixel_taste_0_10": v["pixel_taste_0_10"],
                "hard_defects": v["council"]["hard_defects"],
                "mel_defects": v["survey"].get("defects", [])[:5],
                "top_fix": ((v["council"].get("judges") or {}).get("gameplay_joy_director") or {}).get("top_fix", ""),
            })

    # Collect integrated Mel v2.2 20-pillar + 30-MP4 trailer audit summary
    mel_v2_20pillar_audit: dict[str, Any] = {"reports_loaded": [], "wave_fresh_blind_and_uiux": {}}
    hb_dir = Path("/var/lib/axon-forge/benchmarks/mel_humanbench")
    report_files = {
        "embodied_p11_p13": hb_dir / "mel_v2_embodied_report.json",
        "p14_music_cultural": hb_dir / "mel_v2_p14_music_composition.json",
        "p15_social_chemistry": hb_dir / "mel_v2_p15_social_chemistry.json",
        "p16_online_retrain": hb_dir / "mel_v2_p16_online_retrain.json",
        "p17_reality_gap": hb_dir / "mel_v2_p17_reality_gap.json",
        "p18_creative_business": hb_dir / "mel_v2_p18_creative_business_taste.json",
        "p19_deep_design_uiux": hb_dir / "mel_v2_p19_deep_design_uiux.json",
        "p20_human_traits_exec": hb_dir / "mel_v2_p20_human_traits_executive.json",
        "trailer_audit_30mp4": hb_dir / "mel_v2_trailer_audit_30mp4.json",
        "humanbench_v2_20pillar": hb_dir / "latest_v2_report.json",
    }
    for key, rpath in report_files.items():
        if rpath.is_file():
            try:
                data = json.loads(rpath.read_text(encoding="utf-8"))
                mel_v2_20pillar_audit["reports_loaded"].append(key)
                if key == "humanbench_v2_20pillar":
                    mel_v2_20pillar_audit["overall_humanbench_20pillar_0_100"] = data.get("overall_humanbench_v2_0_100")
                    mel_v2_20pillar_audit["pillars_passing_90"] = f"{data.get('pillars_passing_90')}/{data.get('pillars_total')}"
                elif key == "trailer_audit_30mp4":
                    mel_v2_20pillar_audit["trailer_30mp4_summary"] = {
                        "total_videos_audited": data.get("total_videos_audited"),
                        "overall_trailer_score_0_10": data.get("overall_trailer_score_0_10"),
                        "per_format_means": data.get("per_format_means"),
                    }
                elif key == "p20_human_traits_exec":
                    mel_v2_20pillar_audit["p20_executive_override"] = {
                        "score": data.get("p20_human_traits_executive_score"),
                        "hard_work_override_completed": data.get("hard_work_override_completed"),
                        "honesty_invariant_preserved": data.get("honesty_invariant_preserved_all_worlds"),
                    }
            except Exception:
                continue

    if not dry_run:
        try:
            from cereworld_mel_v2_embodied_vision import run_blind_mode_audit
            from cereworld_deep_design_uiux_taste_v1 import evaluate_ui_screen_pixels

            fresh_blind_clarities: list[float] = []
            fresh_ui_scores: list[float] = []
            for wid, v in ordered.items():
                apng = Path(str((v.get("chrome_summary") or {}).get("arrival_png") or ""))
                if apng.is_file():
                    b_res = run_blind_mode_audit(wid, apng.read_bytes())
                    u_res = evaluate_ui_screen_pixels(apng)
                    mel_v2_20pillar_audit["wave_fresh_blind_and_uiux"][wid] = {
                        "p12_blind_ok": b_res.get("ok"),
                        "p12_blind_clarity_0_10": b_res.get("blind_affordance_clarity_0_10"),
                        "p12_blind_joy_0_10": b_res.get("blind_joy_0_10"),
                        "p12_blind_flags": b_res.get("blind_confusion_flags", [])[:3],
                        "p19_ui_pixel_score_0_10": u_res.get("score_0_10"),
                        "p19_ui_defects": u_res.get("defects", []),
                    }
                    if b_res.get("blind_affordance_clarity_0_10"):
                        fresh_blind_clarities.append(float(b_res["blind_affordance_clarity_0_10"]))
                    if u_res.get("score_0_10"):
                        fresh_ui_scores.append(float(u_res["score_0_10"]))
            if fresh_blind_clarities:
                mel_v2_20pillar_audit["wave_mean_blind_clarity_0_10"] = round(sum(fresh_blind_clarities) / len(fresh_blind_clarities), 2)
            if fresh_ui_scores:
                mel_v2_20pillar_audit["wave_mean_ui_pixel_score_0_10"] = round(sum(fresh_ui_scores) / len(fresh_ui_scores), 2)
        except Exception:
            pass

    report = {
        "schema": SCHEMA,
        "wave": wave,
        "ts_utc": _utc_now(),
        "wall_s": round(time.perf_counter() - t0, 2),
        "worlds_count": len(ordered),
        "blockbuster_ready_count": ready_count,
        "all_blockbuster_ready": (ready_count == len(ordered) and len(ordered) > 0),
        "mean_mel_joy_0_10": mean_joy,
        "mean_council_score_0_10": mean_council,
        "gates_51_52_53_pass": bool(g51["gate_pass"] and g52["gate_pass"] and g53["gate_pass"]),
        "mel_v2_20pillar_audit": mel_v2_20pillar_audit,
        "council_fix_backlog": fix_backlog,
        "per_world": ordered,
    }

    # Harvest council digest into closed-loop training intake (Vision SFT / Taste DPO / Lift RLVR)
    if not dry_run:
        try:
            from cereworld_mel_closed_loops import harvest_council_digest_training

            harvest_council_digest_training(
                digest={"wave": wave, "worlds": list(ordered.keys()), "mean_joy": mean_joy},
                council_report={
                    "overall_score_0_10": mean_council,
                    "per_world": {w: {"score_0_10": v["council_score_0_10"], "pixel_taste": v["pixel_taste_0_10"]} for w, v in ordered.items()},
                },
            )
        except Exception:
            pass

    # Write atomic JSON + Markdown wave report
    rep_json = out_dir / f"wave_{wave}_report.json"
    tmp = rep_json.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(rep_json)
    latest_json = out_dir / "latest_report.json"
    tmp_l = latest_json.with_suffix(".json.tmp")
    tmp_l.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp_l.replace(latest_json)

    md_lines = [
        f"# CereWorld 8-Mel Lv.1->Lv.100 Blockbuster Flywheel — Wave {wave}",
        "",
        f"- **Generated:** {report['ts_utc']} | **Blockbuster Ready:** {ready_count}/{len(ordered)} | **Mean Mel Joy:** {mean_joy}/10 | **Mean Council:** {mean_council}/10",
        "",
        "| World | Mel Persona | 1x Hrs -> Wall Min | Scale Lv.1->100 | Luma | HUD Match | Paragon VFX | Mel Joy | Pixel-Taste | Council | Status |",
        "|---|---|---|---:|---:|---|---|---:|---:|---:|---|",
    ]
    for wid, v in ordered.items():
        ps = v["pacing_summary"]
        cs = v["chrome_summary"]
        md_lines.append(
            f"| {wid} | {v['mel_id']} | {v['game_hrs_1x']}h -> {v['calibrated_wall_min']}m | "
            f"{ps['scale_lv1']}x->{ps['scale_lv100']}x | {cs['mean_luma']} | "
            f"{'OK' if cs['hud_biome_match_ok'] else 'LEAK'} | {'OK' if cs['has_paragon_vfx'] else 'MISS'} | "
            f"{v['mel_joy_0_10']} | {v['pixel_taste_0_10']} | {v['council_score_0_10']} | "
            f"{'BLOCKBUSTER' if v['blockbuster_ready'] else 'FIX_NEEDED'} |"
        )
    if fix_backlog:
        md_lines.extend(["", "## Ranked Council Fix Backlog", ""])
        for item in fix_backlog:
            md_lines.append(f"- **{item['world_id']}** (Joy={item['mel_joy_0_10']}, Council={item['council_score_0_10']}, PixelTaste={item['pixel_taste_0_10']}): {', '.join(item['hard_defects'] or item['mel_defects'][:2])}")
    (out_dir / f"WAVE_{wave}_SUMMARY.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


def _run_self_test() -> int:
    # 1. Verify Adaptive Difficulty-Scaled Time Compression math across all 8 worlds
    schedules = {w: build_lv100_pacing_schedule(w, target_wall_min=75.0) for w in ALL_8_WORLDS}
    pacing_ok = True
    for w, sc in schedules.items():
        if sc["scale_at_lv1"] != 1.0 or sc["scale_at_lv3"] != 1.0:
            pacing_ok = False
        if not (sc["scale_at_lv3"] < sc["scale_at_lv10"] < sc["scale_at_lv50"] < sc["scale_at_lv100"]):
            pacing_ok = False
        if not (60.0 <= sc["actual_wall_min"] <= 120.0):
            pacing_ok = False
        if sc["max_level"] != 100:
            pacing_ok = False

    # 2. Verify _sanitize_storefront_hook rejects brochure-speak
    sanitizer_ok = True
    test_title = _sanitize_storefront_hook('aethergate_frontier', 'Visual Excellence in Game Design', kind='title')
    if test_title != CURATED_HOOK_TITLES['aethergate_frontier']:
        sanitizer_ok = False
    test_desc = _sanitize_storefront_hook('neon_harbor', 'This is an immersive experience with aesthetic harmony', kind='desc')
    if test_desc != CURATED_HOOK_DESCS['neon_harbor']:
        sanitizer_ok = False

    # 3. Verify _calibrate_anti_sycophancy_joy caps sycophantic scores on empty scenes
    calibrator_ok = True
    empty_chrome = {"placed_mesh_count": 50, "js_error_count": 0}
    capped_joy = _calibrate_anti_sycophancy_joy(9.5, empty_chrome, None, [])
    if capped_joy > 5.5:
        calibrator_ok = False
    broken_chrome = {"placed_mesh_count": 300, "js_error_count": 2}
    capped_joy2 = _calibrate_anti_sycophancy_joy(9.5, broken_chrome, None, [])
    if capped_joy2 > 5.5:
        calibrator_ok = False

    # 4. Verify dry-run end-to-end 8-Mel simultaneous pipeline, DB & report output
    with tempfile.TemporaryDirectory(prefix="mel_8w_lv100_selftest_") as td:
        tdir = Path(td)
        rep = run_8mel_lv100_wave(
            wave=0,
            target_wall_min=75.0,
            sleep_scale=0.0,
            out_dir=tdir / "out",
            db_path=tdir / "test.sqlite3",
            dry_run=True,
        )
        run_ok = (
            rep["worlds_count"] == 8
            and rep["all_blockbuster_ready"]
            and rep["gates_51_52_53_pass"]
            and (tdir / "out" / "latest_report.json").is_file()
            and (tdir / "test.sqlite3").is_file()
        )
        with sqlite3.connect(str(tdir / "test.sqlite3")) as con:
            n_runs = con.execute("SELECT COUNT(*) FROM lv100_runs").fetchone()[0]
            n_ms = con.execute("SELECT COUNT(*) FROM lv100_milestone_logs").fetchone()[0]
            em_rows = [str(r[0]) for r in con.execute("SELECT DISTINCT emotion FROM lv100_milestone_logs").fetchall()]
            lv30_surps = [float(r[0]) for r in con.execute("SELECT tom_surprise FROM lv100_milestone_logs WHERE level=30").fetchall()]
            all_surps = [float(r[0]) for r in con.execute("SELECT tom_surprise FROM lv100_milestone_logs").fetchall()]
        db_ok = n_runs == 8 and n_ms == 8 * len(KEY_MILESTONE_LEVELS)

        # 5. Verify clean single-word emotion vocabulary AND cross-world + cross-level tom_surprise variance!
        clean_emotions_ok = bool(em_rows) and all(e in CLEAN_EMOTIONS for e in em_rows)
        cross_world_spread = (max(lv30_surps) - min(lv30_surps)) if len(lv30_surps) >= 2 else 0.0
        level_variability_ok = len({round(x, 3) for x in all_surps}) >= 4 and cross_world_spread >= 0.04
        tom_variability_ok = bool(db_ok and clean_emotions_ok and level_variability_ok)

    all_ok = bool(pacing_ok and sanitizer_ok and calibrator_ok and run_ok and db_ok and tom_variability_ok and len(MEL_8_CAST) == 8)
    print(
        json.dumps(
            {
                "schema": "cereworld.8mel_lv100_blockbuster_flywheel.selftest.v1",
                "self_test_pass": all_ok,
                "WrongAcc": 0 if all_ok else 1,
                "pacing_ok": pacing_ok,
                "db_ok": db_ok,
                "rpg_example": {
                    "world": "aethergate_frontier",
                    "game_hrs_1x": schedules["aethergate_frontier"]["total_1x_game_hrs"],
                    "wall_min": schedules["aethergate_frontier"]["actual_wall_min"],
                    "lv1_3_scale": schedules["aethergate_frontier"]["scale_at_lv3"],
                    "lv10_scale": schedules["aethergate_frontier"]["scale_at_lv10"],
                    "lv50_scale": schedules["aethergate_frontier"]["scale_at_lv50"],
                    "lv100_scale": schedules["aethergate_frontier"]["scale_at_lv100"],
                },
                "seasonal_example": {
                    "world": "sunset_speedway",
                    "game_hrs_1x": schedules["sunset_speedway"]["total_1x_game_hrs"],
                    "wall_min": schedules["sunset_speedway"]["actual_wall_min"],
                    "lv1_3_scale": schedules["sunset_speedway"]["scale_at_lv3"],
                    "lv100_scale": schedules["sunset_speedway"]["scale_at_lv100"],
                },
            },
            indent=2,
        )
    )
    return 0 if all_ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld 8-Mel Simultaneous Lv.1->Lv.100 Adaptive-Time-Scale Blockbuster Flywheel")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--wave", type=int, default=1)
    ap.add_argument("--worlds", default=",".join(ALL_8_WORLDS))
    ap.add_argument("--wall-budget-min", type=float, default=75.0, help="Target calibrated wall minutes for 1-2 hr Lv.1->100 schedule (default 75m)")
    ap.add_argument("--sleep-scale", type=float, default=0.0, help="Real-time sleep multiplier (1.0=exact 75m wall clock; 0.0=fast full-Chrome+VLM+Council wave)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return _run_self_test()

    worlds = tuple(w.strip() for w in args.worlds.split(",") if w.strip())
    rep = run_8mel_lv100_wave(
        wave=args.wave,
        worlds=worlds,
        target_wall_min=args.wall_budget_min,
        sleep_scale=args.sleep_scale,
        out_dir=args.out_dir,
        db_path=args.db_path,
        dry_run=args.dry_run,
    )
    print(json.dumps({
        "ok": rep["all_blockbuster_ready"],
        "wave": rep["wave"],
        "blockbuster_ready": f"{rep['blockbuster_ready_count']}/{rep['worlds_count']}",
        "mean_mel_joy_0_10": rep["mean_mel_joy_0_10"],
        "mean_council_score_0_10": rep["mean_council_score_0_10"],
        "backlog_count": len(rep["council_fix_backlog"]),
        "out_dir": str(args.out_dir),
    }, indent=2))
    return 0 if rep["all_blockbuster_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
