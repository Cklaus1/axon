#!/usr/bin/env python3
"""CereWorld WorldPack v1 — Config-Driven Worlds, Feature Flags & Deterministic A/B Rollouts.

Allows any 3D world to boot purely from a compact, Merkle-hashed downloadable JSON config:
  - Declarative UI theme, HUD density, topbar zones, allowed camera modes & spawn catalog
  - Runtime feature flags (sky_dome, realtime_shadows, bloom_postfx, prompt_bar, etc.)
  - Deterministic A/B experiment assignment (SHA-256 bucketing by player_id + exp_id + salt)
  - URL/API flag & experiment overrides (?flag=bloom_postfx:0&exp=exp_opening_atmos:golden_sunset_v1)
  - Exposure telemetry JSONL logging + strict GPU-1 & frozen-baseline safety guards
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "cereworld.worldpack.v1"

# Hard host safety guards (never touch GPU 1 or frozen perf/train baselines)
FORBIDDEN_PORTS: frozenset[str] = frozenset({"18307", "18308"})
FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "cere-t4",
    "/opt/cere/prod-t4",
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
)

VALID_WORLD_ID = re.compile(r"^[a-z0-9_-]{1,48}$")
VALID_FLAG_KEY = re.compile(r"^[a-z0-9_]{1,48}$")

DEFAULT_FEATURE_FLAGS: dict[str, bool] = {
    "sky_dome": True,
    "realtime_shadows": True,
    "bloom_postfx": True,
    "prompt_bar": True,
    "minimap": True,
    "gameplay_drawer": True,
    "survival_building": True,
    "epistemic_rumors": True,
    "wfc_dungeon": True,
    "ghost_futures": True,
    "vehicle_driving": True,
    "playable_avatar": True,
    "world_audio": True,
    "adaptive_music": True,
    "roaming_npcs": True,
    "camera_occlusion_avoidance": True,
    "huddle_voice_video": True,
    "public_sandbox_editor": False,
}

DEFAULT_CHAT_CONFIG: dict[str, Any] = {
    "enabled": True,
    "proximity_radius_m": 25.0,
    "allow_shout": True,
    "shout_cooldown_s": 10,
    "allow_dm": True,
    "chat_bubbles": True,
    "bubble_duration_s": 6,
    "ai_proximity_replies": True,
    "slow_mode_s": 0,
}

DEFAULT_I18N_CONFIG: dict[str, Any] = {
    "default_locale": "en",
    "supported_locales": ["en", "es", "ja", "pt", "ko", "de", "fr"],
    "auto_translate_chat": True,
    "regional_affinity": {"NA": 1.0, "EU": 1.0, "LATAM": 1.0, "APAC": 1.0, "JP": 1.0, "KR": 1.0},
    "strings": {
        "en": {"play_cta": "Play Now", "zone_sanctum": "Sanctum", "quests": "Quests"},
        "es": {"play_cta": "Jugar Ahora", "zone_sanctum": "Santuario", "quests": "Misiones"},
        "ja": {"play_cta": "今すぐプレイ", "zone_sanctum": "聖域", "quests": "クエスト"},
        "pt": {"play_cta": "Jogar Agora", "zone_sanctum": "Santuário", "quests": "Missões"},
        "ko": {"play_cta": "지금 플레이", "zone_sanctum": "성소", "quests": "퀘스트"},
        "de": {"play_cta": "Jetzt Spielen", "zone_sanctum": "Sanktum", "quests": "Quests"},
        "fr": {"play_cta": "Jouer", "zone_sanctum": "Sanctuaire", "quests": "Quêtes"},
    },
}

DEFAULT_WORLD_REGION_AFFINITY: dict[str, dict[str, float]] = {
    "aethergate_frontier": {"NA": 1.35, "EU": 1.25, "LATAM": 1.05, "APAC": 1.15, "JP": 1.05, "KR": 1.40},
    "sunset_speedway": {"NA": 1.20, "EU": 1.20, "LATAM": 1.45, "APAC": 1.10, "JP": 0.95, "KR": 1.05},
    "zen_sanctuary": {"NA": 1.00, "EU": 1.10, "LATAM": 0.95, "APAC": 1.30, "JP": 1.55, "KR": 1.20},
}

DEFAULT_EXPERIMENTS: list[dict[str, Any]] = [
    {
        "id": "exp_opening_atmos",
        "salt": "atmos_2026_v1",
        "enabled": True,
        "traffic_pct": 100,
        "description": "Tests Emerald Night vs Golden Sunset opening atmosphere.",
        "variants": [
            {"name": "control", "weight": 50, "patch": {}},
            {"name": "golden_sunset_v1", "weight": 50, "patch": {"default_atmos_idx": 1}},
        ],
    },
    {
        "id": "exp_hud_density",
        "salt": "hud_2026_v1",
        "enabled": True,
        "traffic_pct": 100,
        "description": "Tests standard HUD vs ultra-minimal HUD chrome.",
        "variants": [
            {"name": "standard", "weight": 50, "patch": {}},
            {"name": "ultra_minimal", "weight": 50, "patch": {"ui": {"hud_density": "minimal"}}},
        ],
    },
    {
        "id": "exp_portrait_bandit",
        "salt": "portrait_2026_v1",
        "enabled": True,
        "traffic_pct": 100,
        "description": "Bandit split between Z-Image-Turbo and FLUX.2-klein portrait packs.",
        "variants": [
            {"name": "zimage_turbo_v1", "weight": 65, "patch": {"ui": {"portrait_engine": "zimage_turbo"}}},
            {"name": "flux_klein_v1", "weight": 35, "patch": {"ui": {"portrait_engine": "flux_klein"}}},
        ],
    },
]


def _sha256_canonical(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _is_forbidden_text(payload: str) -> bool:
    low = str(payload).lower()
    if any(f":{p}" in low or f'"{p}"' in low for p in FORBIDDEN_PORTS):
        return True
    return any(sub in low for sub in FORBIDDEN_SUBSTRINGS)


def sanitize_world_id(world_id: str) -> str:
    """Normalize and validate world_id, rejecting path traversal or invalid chars."""
    if not isinstance(world_id, str):
        raise ValueError("world_id must be a string")
    norm = world_id.strip().lower()
    if ".." in norm or "/" in norm or "\\" in norm:
        raise ValueError(f"unsafe world_id: {world_id!r}")
    if not VALID_WORLD_ID.fullmatch(norm):
        raise ValueError(f"invalid world_id: {world_id!r}")
    return norm


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def validate_worldpack(pack: dict[str, Any]) -> dict[str, Any]:
    """Validate worldpack schema & safety guards; return idempotent canonical copy with merkle_root."""
    if not isinstance(pack, dict):
        raise ValueError("worldpack must be a dict")
    for key in ("world_id", "title", "ui", "atmosphere", "zones", "feature_flags"):
        if key not in pack:
            raise ValueError(f"missing required key: {key!r}")
    wid = sanitize_world_id(str(pack["world_id"]))
    if not isinstance(pack["ui"], dict):
        raise ValueError("ui must be a dict")
    if not isinstance(pack["feature_flags"], dict):
        raise ValueError("feature_flags must be a dict")
    if not isinstance(pack["atmosphere"], list) or len(pack["atmosphere"]) == 0:
        raise ValueError("atmosphere must be a non-empty list")
    if not isinstance(pack["zones"], list) or len(pack["zones"]) == 0:
        raise ValueError("zones must be a non-empty list")
    if len(pack["zones"]) > 64:
        raise ValueError("zones count exceeds limit (64)")
    entities = pack.get("entities", [])
    if not isinstance(entities, list):
        raise ValueError("entities must be a list")
    if len(entities) > 256:
        raise ValueError("entity count exceeds limit (256)")
    if _is_forbidden_text(json.dumps(pack, sort_keys=True)):
        raise ValueError("forbidden GPU-1 or frozen-baseline reference detected in worldpack")

    canon = copy.deepcopy(pack)
    canon["schema"] = SCHEMA
    canon["world_id"] = wid
    # Merge missing default feature flags as booleans for forward compatibility
    merged_flags = dict(DEFAULT_FEATURE_FLAGS)
    for fk, fv in canon["feature_flags"].items():
        if VALID_FLAG_KEY.fullmatch(str(fk)):
            merged_flags[str(fk)] = bool(fv)
    canon["feature_flags"] = merged_flags
    # Merge missing default chat config cleanly (preserve booleans/numbers explicitly)
    canon_chat = dict(DEFAULT_CHAT_CONFIG)
    if isinstance(canon.get("chat"), dict):
        for ck, cv in canon["chat"].items():
            if ck in DEFAULT_CHAT_CONFIG and isinstance(DEFAULT_CHAT_CONFIG[ck], bool):
                canon_chat[ck] = bool(cv)
            elif ck in DEFAULT_CHAT_CONFIG and isinstance(DEFAULT_CHAT_CONFIG[ck], (int, float)):
                canon_chat[ck] = float(cv) if isinstance(DEFAULT_CHAT_CONFIG[ck], float) else int(cv)
    canon["chat"] = canon_chat
    # Merge portable i18n & regional discovery affinity metadata
    base_i18n = copy.deepcopy(DEFAULT_I18N_CONFIG)
    if wid in DEFAULT_WORLD_REGION_AFFINITY:
        base_i18n["regional_affinity"] = dict(DEFAULT_WORLD_REGION_AFFINITY[wid])
    if isinstance(canon.get("i18n"), dict):
        base_i18n = _deep_merge(base_i18n, canon["i18n"])
    canon["i18n"] = base_i18n
    # Strip transient hash keys before computing idempotent merkle_root
    canon.pop("merkle_root", None)
    canon.pop("resolved_merkle_root", None)
    canon["merkle_root"] = _sha256_canonical(canon)
    return canon


def _build_default_worldpacks() -> dict[str, dict[str, Any]]:
    raw_packs: list[dict[str, Any]] = [
        {
            "world_id": "aethergate_frontier",
            "title": "Aethergate Frontier",
            "genre": "high_fantasy_rpg",
            "thumbnail_url": "/v1/media/files/thumb_aethergate_frontier.jpg",
            "description": "Explore a sprawling fantasy realm of four living districts: the sacred Emerald Sanctum, the radiant city of Aurelia, the Starlight Observatory, the bustling Ironhaven Bazaar, and the gladiator grounds of the Obsidian Arena.",
            "default_atmos_idx": 0,
            "atmosphere": ["Emerald Night", "Golden Sunset", "Cyber Storm"],
            "zones": [
                {"id": "sanctum", "label": "Sanctum", "target": [0, 2.0, 0], "yaw": 0.08, "pitch": 0.24, "dist": 11.8},
                {"id": "observatory", "label": "Observatory", "target": [0, 3.0, -24], "yaw": 0.35, "pitch": 0.28, "dist": 14.0},
                {"id": "arena", "label": "Arena", "target": [24, 2.0, 0], "yaw": 1.25, "pitch": 0.30, "dist": 16.5},
                {"id": "bazaar", "label": "Bazaar", "target": [-24, 2.0, 0], "yaw": -1.1, "pitch": 0.28, "dist": 14.5},
            ],
            "ui": {
                "accent": "#2dd4bf",
                "panel_bg": "rgba(9,16,28,.82)",
                "hud_density": "standard",
                "portrait_engine": "zimage_turbo",
                "brand_label": "CEREWORLD 3D",
            },
            "camera_modes": {
                "allowed": ["3rd_person", "1st_person", "2.5d", "free_orbit"],
                "default": "3rd_person",
            },
            "camera_framing": {"target": [0, 2.0, 0], "yaw": 0.08, "pitch": 0.24, "dist": 11.8},
            "feature_flags": dict(DEFAULT_FEATURE_FLAGS),
            "assets": {
                "mel_hero": "/v1/media/files/melete_guardian_hero.glb",
                "starter_car": "/v1/media/files/crimson_coupe_hero.glb",
            },
            "entities": [
                {"id": "starter_car", "name": "Crimson Sports Car (Starter)", "kind": "car", "position": [4.6, 0.0, 8.2], "asset": "starter_car", "drivable": True},
            ],
            "spawn_catalog": ["car", "boat", "house", "tower", "bridge", "portal", "crystal", "avatar"],
        },
        {
            "world_id": "sunset_speedway",
            "title": "Sunset Speedway",
            "genre": "arcade_motorsport",
            "thumbnail_url": "/v1/media/files/thumb_sunset_speedway.jpg",
            "description": "Race the Crimson GT Coupe along a sun-drenched coastal circuit at golden hour, drifting past the ocean through sweeping turns and a glowing start-finish straight.",
            "default_atmos_idx": 1,
            "atmosphere": ["Emerald Night", "Golden Sunset", "Cyber Storm"],
            "zones": [
                {"id": "sanctum", "label": "Start Grid", "target": [4.6, 1.5, 8.2], "yaw": 0.42, "pitch": 0.22, "dist": 9.6},
                {"id": "arena", "label": "Drift Ring", "target": [24, 2.0, 0], "yaw": 1.25, "pitch": 0.30, "dist": 16.5},
                {"id": "bazaar", "label": "Pit Row", "target": [-24, 2.0, 0], "yaw": -1.1, "pitch": 0.28, "dist": 14.5},
            ],
            "ui": {
                "accent": "#f59e0b",
                "panel_bg": "rgba(22,14,10,.84)",
                "hud_density": "standard",
                "portrait_engine": "zimage_turbo",
                "brand_label": "SUNSET SPEEDWAY",
            },
            "camera_modes": {
                "allowed": ["3rd_person", "1st_person", "free_orbit"],
                "default": "3rd_person",
            },
            "camera_framing": {"target": [4.6, 1.5, 8.2], "yaw": 0.42, "pitch": 0.22, "dist": 9.6},
            "feature_flags": {
                **DEFAULT_FEATURE_FLAGS,
                "survival_building": False,
                "epistemic_rumors": False,
                "wfc_dungeon": False,
                "ghost_futures": True,
                "vehicle_driving": True,
                "prompt_bar": True,
            },
            "assets": {
                "mel_hero": "/v1/media/files/melete_guardian_hero.glb",
                "starter_car": "/v1/media/files/crimson_coupe_hero.glb",
            },
            "entities": [
                {"id": "starter_car", "name": "Crimson GT Coupe", "kind": "car", "position": [4.6, 0.0, 8.2], "asset": "starter_car", "drivable": True},
            ],
            "spawn_catalog": ["car", "boat", "bridge", "tower"],
        },
        {
            "world_id": "zen_sanctuary",
            "title": "Zen Sanctuary",
            "genre": "cozy_ghibli_zen",
            "thumbnail_url": "/v1/media/files/thumb_zen_sanctuary.jpg",
            "description": "Wander a tranquil sakura dawn temple grounds: a tiered pagoda rises above a vermilion Torii gate, koi drift through a mirror-still pond, and a peaceful building awaits your quiet touch.",
            "default_atmos_idx": 0,
            "atmosphere": ["Emerald Night", "Golden Sunset", "Cyber Storm"],
            "zones": [
                {"id": "sanctum", "label": "Courtyard", "target": [0, 2.0, 0], "yaw": 0.08, "pitch": 0.24, "dist": 11.8},
                {"id": "observatory", "label": "Starlight Deck", "target": [0, 3.0, -24], "yaw": 0.35, "pitch": 0.28, "dist": 14.0},
            ],
            "ui": {
                "accent": "#38bdf8",
                "panel_bg": "rgba(8,18,32,.80)",
                "hud_density": "minimal",
                "portrait_engine": "zimage_turbo",
                "brand_label": "ZEN SANCTUARY",
            },
            "camera_modes": {
                "allowed": ["3rd_person", "free_orbit"],
                "default": "3rd_person",
            },
            "camera_framing": {"target": [0, 2.0, 0], "yaw": 0.08, "pitch": 0.24, "dist": 11.8},
            "feature_flags": {
                **DEFAULT_FEATURE_FLAGS,
                "survival_building": True,
                "prompt_bar": True,
                "epistemic_rumors": False,
                "wfc_dungeon": False,
                "ghost_futures": False,
                "vehicle_driving": False,
            },
            "assets": {
                "mel_hero": "/v1/media/files/melete_guardian_hero.glb",
            },
            "entities": [],
            "spawn_catalog": ["house", "tree", "fountain", "bridge", "crystal", "avatar"],
        },
        {
            "world_id": "taste_arena",
            "title": "Taste Arena (Hot or Not)",
            "genre": "arcade_minigame",
            "thumbnail_url": "/v1/media/files/thumb_taste_arena.jpg",
            "description": "Step into the 3D Taste Gallery: compare soundtracks, rotating characters, sculpted landmarks, and visual effects to win votes and climb the Critic Leaderboard.",
            "default_atmos_idx": 0,
            "atmosphere": ["Emerald Night", "Golden Sunset", "Cyber Storm"],
            "ui": {
                "accent": "#fbbf24",
                "panel_bg": "rgba(7,12,22,.86)",
                "hud_density": "minimal",
                "portrait_engine": "zimage_turbo",
                "brand_label": "TASTE ARENA",
            },
            "zones": [
                {"id": "sanctum", "label": "Taste Gallery", "target": [0, 2.0, 0], "yaw": 0.0, "pitch": 0.18, "dist": 14.5},
            ],
            "camera_modes": {
                "allowed": ["3rd_person", "free_orbit"],
                "default": "free_orbit",
            },
            "camera_framing": {"target": [0, 2.0, 0], "yaw": 0.0, "pitch": 0.18, "dist": 14.5},
            "feature_flags": {
                **DEFAULT_FEATURE_FLAGS,
                "survival_building": False,
                "prompt_bar": True,
                "epistemic_rumors": False,
                "wfc_dungeon": False,
                "ghost_futures": False,
                "vehicle_driving": False,
            },
            "assets": {
                "mel_hero": "/v1/media/files/melete_guardian_hero.glb",
            },
            "entities": [],
            "spawn_catalog": ["avatar", "crystal"],
        },
        {
            "world_id": "neon_harbor",
            "title": "Neon Harbor",
            "genre": "scifi_cyberpunk",
            "thumbnail_url": "/v1/media/files/thumb_neon_harbor.jpg",
            "description": "Drive a rain-slicked cyberpunk skyline: holo-barges glide between mega-towers while neon billboards bleed cyan and magenta across wet asphalt and harbor cranes.",
            "default_atmos_idx": 4,
            "atmosphere": ["Emerald Night", "Golden Sunset", "Cyber Storm"],
            "zones": [
                {"id": "sanctum", "label": "Harbor Core", "target": [0, 2.0, 0], "yaw": 0.08, "pitch": 0.24, "dist": 12.5},
                {"id": "arena", "label": "Skyline Loop", "target": [24, 2.0, 0], "yaw": 1.25, "pitch": 0.30, "dist": 16.5},
                {"id": "bazaar", "label": "Night Market", "target": [-24, 2.0, 0], "yaw": -1.1, "pitch": 0.28, "dist": 14.5},
            ],
            "ui": {
                "accent": "#22d3ee",
                "panel_bg": "rgba(6,14,24,.86)",
                "hud_density": "standard",
                "portrait_engine": "zimage_turbo",
                "brand_label": "NEON HARBOR",
            },
            "camera_modes": {
                "allowed": ["3rd_person", "1st_person", "free_orbit"],
                "default": "3rd_person",
            },
            "camera_framing": {"target": [0, 2.0, 0], "yaw": 0.08, "pitch": 0.24, "dist": 12.5},
            "feature_flags": {
                **DEFAULT_FEATURE_FLAGS,
                "survival_building": False,
                "epistemic_rumors": False,
                "wfc_dungeon": False,
                "ghost_futures": True,
                "vehicle_driving": True,
                "prompt_bar": True,
            },
            "assets": {
                "mel_hero": "/v1/media/files/melete_guardian_hero.glb",
                "starter_car": "/v1/media/files/crimson_coupe_hero.glb",
            },
            "entities": [
                {"id": "starter_car", "name": "Crimson GT Coupe", "kind": "car", "position": [4.6, 0.0, 8.2], "asset": "starter_car", "drivable": True},
            ],
            "spawn_catalog": ["car", "boat", "tower", "portal", "crystal", "avatar"],
        },
        {
            "world_id": "sunken_catacombs",
            "title": "Sunken Rift Catacombs",
            "genre": "horror_dungeon",
            "thumbnail_url": "/v1/media/files/thumb_sunken_catacombs.jpg",
            "description": "Descend into torchlit gothic stone crypts where braziers flicker across carved columns, purple fog drifts over a sunken rift, and an amethyst obelisk hums with ancient power.",
            "default_atmos_idx": 3,
            "atmosphere": ["Emerald Night", "Golden Sunset", "Cyber Storm"],
            "zones": [
                {"id": "sanctum", "label": "Crypt Floor", "target": [0, 2.0, 0], "yaw": 0.08, "pitch": 0.24, "dist": 11.8},
                {"id": "observatory", "label": "Rift Obelisk", "target": [0, 3.0, -11.5], "yaw": 0.35, "pitch": 0.28, "dist": 14.0},
            ],
            "ui": {
                "accent": "#a855f7",
                "panel_bg": "rgba(12,6,20,.88)",
                "hud_density": "minimal",
                "portrait_engine": "zimage_turbo",
                "brand_label": "SUNKEN CATACOMBS",
            },
            "camera_modes": {
                "allowed": ["3rd_person", "1st_person", "free_orbit"],
                "default": "3rd_person",
            },
            "camera_framing": {"target": [0, 2.0, 0], "yaw": 0.08, "pitch": 0.24, "dist": 11.8},
            "feature_flags": {
                **DEFAULT_FEATURE_FLAGS,
                "survival_building": False,
                "epistemic_rumors": True,
                "wfc_dungeon": True,
                "ghost_futures": False,
                "vehicle_driving": False,
                "prompt_bar": True,
            },
            "assets": {
                "mel_hero": "/v1/media/files/melete_guardian_hero.glb",
            },
            "entities": [],
            "spawn_catalog": ["crystal", "portal", "avatar"],
        },
        {
            "world_id": "founders_campus",
            "title": "Venture City \u2014 Founders Campus",
            "genre": "modern_social_hub",
            "thumbnail_url": "/v1/media/files/thumb_founders_campus.jpg",
            "description": "Meet founders, mentors, and investors in a sunlit SF-meets-Miami 3D waterfront campus: pitch live on the giant Demo Day Auditorium screen with WebRTC screen-share, chat naturally with spatial proximity audio, host private 1-on-1s in soundproof Mentor Pods, or step through Matrix portals to any world.",
            "default_atmos_idx": 1,
            "atmosphere": ["Sunlit Bay", "Golden Sunset", "Evening Rooftop"],
            "zones": [
                {"id": "demo_day_auditorium", "label": "Demo Day Auditorium", "target": [0, 2.0, 0], "yaw": 0.1, "pitch": 0.22, "dist": 13.0},
                {"id": "founder_studios", "label": "Founder Studios", "target": [0, 2.0, -12], "yaw": 0.25, "pitch": 0.24, "dist": 12.5},
                {"id": "mentor_pods", "label": "Mentor Pods", "target": [0, 2.0, 12], "yaw": -0.2, "pitch": 0.24, "dist": 12.5},
                {"id": "waterfront_boulevard", "label": "Waterfront Boulevard", "target": [0, 2.0, -24], "yaw": 0.4, "pitch": 0.26, "dist": 15.0},
                {"id": "matrix_construct_lobby", "label": "Matrix Construct Lobby", "target": [0, 3.0, 24], "yaw": -0.35, "pitch": 0.28, "dist": 14.0},
            ],
            "ui": {
                "accent": "#38bdf8",
                "panel_bg": "rgba(10,20,38,.86)",
                "hud_density": "standard",
                "portrait_engine": "zimage_turbo",
                "brand_label": "VENTURE CITY",
            },
            "camera_modes": {
                "allowed": ["3rd_person", "1st_person", "free_orbit"],
                "default": "3rd_person",
            },
            "camera_framing": {"target": [0, 2.0, 0], "yaw": 0.1, "pitch": 0.22, "dist": 13.0},
            "feature_flags": {
                **DEFAULT_FEATURE_FLAGS,
                "vehicle_driving": True,
                "prompt_bar": True,
            },
            "assets": {
                "mel_hero": "/v1/media/files/nyx_cyber_hero.glb",
                "starter_car": "/v1/media/files/crimson_coupe_hero.glb",
            },
            "entities": [
                {"id": "starter_car", "name": "Venture EV Coupe", "kind": "car", "position": [10.0, 0.0, 30.0], "asset": "starter_car", "drivable": True},
            ],
            "spawn_catalog": ["car", "tower", "portal", "avatar"],
        },
        {
            "world_id": "chat_sandbox",
            "title": "Make New Friends \u2014 Aria\u0027s Social Lounge",
            "genre": "modern_social_hub",
            "thumbnail_url": "/v1/media/files/thumb_chat_sandbox.jpg",
            "description": "Step into Aria\u0027s Social Lounge: a warm, inviting 3D hub for casual conversation and friendship. Wander the sun-drenched Welcome Plaza, sip coffee in the cozy Language Cafe, catch a live set at the Acoustic Amphitheater, or unwind under the stars on the Starlight Pier.",
            "default_atmos_idx": 0,
            "atmosphere": ["Golden Lounge", "Starlight Pier", "Cozy Rain Cafe"],
            "zones": [
                {"id": "welcome_plaza", "label": "Welcome Plaza", "target": [0, 2.0, 0], "yaw": 0.0, "pitch": 0.22, "dist": 12.0},
                {"id": "language_cafe", "label": "Language Cafe", "target": [0, 2.0, -14], "yaw": 0.25, "pitch": 0.24, "dist": 13.0},
                {"id": "acoustic_amphitheater", "label": "Acoustic Amphitheater", "target": [0, 2.0, 14], "yaw": -0.2, "pitch": 0.26, "dist": 14.0},
                {"id": "starlight_pier", "label": "Starlight Pier", "target": [0, 3.0, 24], "yaw": 0.35, "pitch": 0.28, "dist": 15.0},
            ],
            "ui": {
                "accent": "#a855f7",
                "panel_bg": "rgba(18,10,30,.86)",
                "hud_density": "standard",
                "portrait_engine": "zimage_turbo",
                "brand_label": "FRIENDS LOUNGE",
            },
            "camera_modes": {
                "allowed": ["3rd_person", "1st_person", "free_orbit"],
                "default": "3rd_person",
            },
            "camera_framing": {"target": [0, 2.0, 0], "yaw": 0.0, "pitch": 0.22, "dist": 12.0},
            "feature_flags": {
                **DEFAULT_FEATURE_FLAGS,
                "vehicle_driving": False,
                "prompt_bar": True,
            },
            "assets": {
                "mel_hero": "/v1/media/files/nyx_cyber_hero.glb",
            },
            "entities": [],
            "spawn_catalog": ["avatar", "portal", "crystal"],
        },
    ]
    return {p["world_id"]: validate_worldpack(p) for p in raw_packs}


DEFAULT_WORLDPACKS: dict[str, dict[str, Any]] = _build_default_worldpacks()


def parse_flag_override_str(raw: str) -> dict[str, bool]:
    """Parse 'bloom_postfx:0,prompt_bar:1,sky_dome:false' into {flag: bool}."""
    out: dict[str, bool] = {}
    if not raw:
        return out
    for part in str(raw).split(","):
        part = part.strip()
        if not part or ":" not in part:
            continue
        k, v = part.split(":", 1)
        k = k.strip().lower()
        v_low = v.strip().lower()
        if not VALID_FLAG_KEY.fullmatch(k):
            continue
        if v_low in ("1", "true", "on", "yes"):
            out[k] = True
        elif v_low in ("0", "false", "off", "no"):
            out[k] = False
    return out


def parse_exp_override_str(raw: str) -> dict[str, str]:
    """Parse 'exp_opening_atmos:golden_sunset_v1,exp_hud_density:ultra_minimal' into {exp_id: variant}."""
    out: dict[str, str] = {}
    if not raw:
        return out
    for part in str(raw).split(","):
        part = part.strip()
        if not part or ":" not in part:
            continue
        k, v = part.split(":", 1)
        k = k.strip()
        v = v.strip()
        if VALID_WORLD_ID.fullmatch(k.lower()) and VALID_WORLD_ID.fullmatch(v.lower()):
            out[k] = v
    return out


def _assign_variant(exp: dict[str, Any], player_id: str, forced_variant: str | None = None) -> tuple[str, dict[str, Any]]:
    variants = exp.get("variants") or []
    if not variants:
        return "control", {}
    if forced_variant:
        for v in variants:
            if v.get("name") == forced_variant:
                return str(v["name"]), dict(v.get("patch") or {})
    if not exp.get("enabled", True):
        return str(variants[0]["name"]), dict(variants[0].get("patch") or {})

    salt = str(exp.get("salt") or exp.get("id") or "")
    digest = hashlib.sha256(f"{player_id}:{exp['id']}:{salt}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") % 100
    traffic_pct = int(exp.get("traffic_pct", 100))
    if bucket >= traffic_pct:
        return str(variants[0]["name"]), dict(variants[0].get("patch") or {})

    total_weight = sum(max(0, int(v.get("weight", 0))) for v in variants) or 1
    scaled = int.from_bytes(digest[4:8], "big") % total_weight
    acc = 0
    for v in variants:
        acc += max(0, int(v.get("weight", 0)))
        if scaled < acc:
            return str(v["name"]), dict(v.get("patch") or {})
    return str(variants[0]["name"]), dict(variants[0].get("patch") or {})


class WorldPackStore:
    """Persistent store + deterministic experiment resolver for downloadable CereWorld WorldPacks."""

    def __init__(
        self,
        storage_dir: Path = Path("/var/lib/axon-forge/worldpacks"),
        telemetry_path: Path = Path("/var/lib/axon-forge/telemetry/worldpack_experiments.jsonl"),
        experiments: list[dict[str, Any]] | None = None,
    ) -> None:
        self.storage_dir = Path(storage_dir)
        self.telemetry_path = Path(telemetry_path)
        self.experiments = copy.deepcopy(experiments if experiments is not None else DEFAULT_EXPERIMENTS)

    def _safe_pack_path(self, world_id: str) -> Path:
        wid = sanitize_world_id(world_id)
        p = (self.storage_dir / f"{wid}.json").resolve()
        if self.storage_dir.resolve() not in p.parents:
            raise ValueError(f"path escapes storage_dir: {world_id!r}")
        if _is_forbidden_text(str(p)):
            raise ValueError("forbidden storage path")
        return p

    def list_worlds(self) -> list[dict[str, Any]]:
        worlds: dict[str, dict[str, Any]] = {}
        for wid, pack in DEFAULT_WORLDPACKS.items():
            worlds[wid] = {
                "world_id": wid,
                "title": pack["title"],
                "description": pack.get("description", ""),
                "accent": pack["ui"].get("accent", "#2dd4bf"),
                "genre": pack.get("genre", "high_fantasy_rpg"),
                "thumbnail_url": pack.get("thumbnail_url", f"/v1/media/files/thumb_{wid}.jpg"),
                "source": "builtin",
                "merkle_root": pack["merkle_root"],
                "config_url": f"/v1/worlds/{wid}/config.json",
                "play_url": f"/v1/media/omni-viewer?world={wid}",
            }
        if self.storage_dir.exists():
            for fp in sorted(self.storage_dir.glob("*.json")):
                try:
                    raw = json.loads(fp.read_text(encoding="utf-8"))
                    pack = validate_worldpack(raw)
                    wid = pack["world_id"]
                    worlds[wid] = {
                        "world_id": wid,
                        "title": pack["title"],
                        "description": pack.get("description", ""),
                        "accent": pack["ui"].get("accent", "#2dd4bf"),
                        "genre": pack.get("genre", "high_fantasy_rpg"),
                        "thumbnail_url": pack.get("thumbnail_url", f"/v1/media/files/thumb_{wid}.jpg"),
                        "source": "custom",
                        "merkle_root": pack["merkle_root"],
                        "config_url": f"/v1/worlds/{wid}/config.json",
                        "play_url": f"/v1/media/omni-viewer?world={wid}",
                    }
                except Exception:
                    continue
        return list(worlds.values())

    def get_worldpack(self, world_id: str) -> dict[str, Any]:
        wid = sanitize_world_id(world_id)
        fp = self._safe_pack_path(wid)
        if fp.exists():
            return validate_worldpack(json.loads(fp.read_text(encoding="utf-8")))
        if wid in DEFAULT_WORLDPACKS:
            return copy.deepcopy(DEFAULT_WORLDPACKS[wid])
        raise KeyError(f"unknown world_id: {wid!r}")

    def save_worldpack(self, world_id: str, pack: dict[str, Any]) -> dict[str, Any]:
        wid = sanitize_world_id(world_id)
        candidate = copy.deepcopy(pack)
        candidate["world_id"] = wid
        canon = validate_worldpack(candidate)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        dest = self._safe_pack_path(wid)
        tmp = dest.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(canon, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, dest)
        return canon

    def resolve_worldpack(
        self,
        world_id: str = "aethergate_frontier",
        player_id: str = "anon",
        flag_overrides: dict[str, bool] | None = None,
        exp_overrides: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Resolve WorldPack + deterministic A/B experiments + flag overrides + resolved_merkle_root."""
        base = self.get_worldpack(world_id)
        resolved = copy.deepcopy(base)
        pid = str(player_id or "anon").strip()[:64] or "anon"
        exp_ov = dict(exp_overrides or {})
        assignments: dict[str, str] = {}

        # Only apply opening-atmos experiment on worlds that opt in or when explicitly forced
        # (so themed worlds like sunset_speedway keep their intentional golden sunset unless forced)
        for exp in self.experiments:
            eid = str(exp["id"])
            forced = exp_ov.get(eid)
            if eid == "exp_opening_atmos" and base["world_id"] != "aethergate_frontier" and not forced:
                assignments[eid] = "world_locked"
                continue
            v_name, patch = _assign_variant(exp, pid, forced_variant=forced)
            assignments[eid] = v_name
            if patch:
                # Never let anon default change baseline aethergate_frontier unless player_id != 'anon' or forced
                if pid == "anon" and not forced:
                    assignments[eid] = str((exp.get("variants") or [{"name": "control"}])[0]["name"])
                else:
                    resolved = _deep_merge(resolved, patch)

        applied_flags: dict[str, bool] = {}
        for fk, fv in (flag_overrides or {}).items():
            if VALID_FLAG_KEY.fullmatch(str(fk)):
                resolved["feature_flags"][str(fk)] = bool(fv)
                applied_flags[str(fk)] = bool(fv)

        resolved["player_id"] = pid
        resolved["experiment_assignments"] = assignments
        resolved["applied_flag_overrides"] = applied_flags
        resolved.pop("resolved_merkle_root", None)
        resolved["resolved_merkle_root"] = _sha256_canonical(resolved)
        return resolved

    def record_exposure(
        self,
        world_id: str,
        player_id: str,
        assignments: dict[str, str],
        event: str = "load",
        metric: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        wid = sanitize_world_id(world_id)
        if _is_forbidden_text(str(self.telemetry_path)):
            raise ValueError("forbidden telemetry path")
        rec = {
            "schema": "cereworld.worldpack.exposure.v1",
            "ts_utc": datetime.now(timezone.utc).isoformat(),
            "world_id": wid,
            "player_id": str(player_id or "anon")[:64],
            "event": str(event or "load")[:48],
            "assignments": dict(assignments or {}),
            "metric": dict(metric or {}),
        }
        self.telemetry_path.parent.mkdir(parents=True, exist_ok=True)
        with self.telemetry_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
        return rec


def run_self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}

    # 1. Idempotent Merkle root across all built-in WorldPacks
    idem_ok = True
    for wid, pack in DEFAULT_WORLDPACKS.items():
        v1 = validate_worldpack(pack)
        v2 = validate_worldpack(v1)
        if v1["merkle_root"] != pack["merkle_root"] or v2["merkle_root"] != v1["merkle_root"]:
            idem_ok = False
    checks["idempotent_merkle_roots"] = idem_ok

    # 2. Path traversal, uppercase normalization, entity limit & GPU-1 safety guards
    bad_path = bad_gpu1 = bad_ent = False
    try:
        sanitize_world_id("../etc/passwd")
    except ValueError:
        bad_path = True
    norm_upper = sanitize_world_id("My_World-01") == "my_world-01"
    try:
        evil = copy.deepcopy(DEFAULT_WORLDPACKS["aethergate_frontier"])
        evil["assets"]["bad"] = "http://127.0.0.1:18307/v1/chat"
        validate_worldpack(evil)
    except ValueError:
        bad_gpu1 = True
    try:
        huge = copy.deepcopy(DEFAULT_WORLDPACKS["aethergate_frontier"])
        huge["entities"] = [{"id": f"e{i}"} for i in range(260)]
        validate_worldpack(huge)
    except ValueError:
        bad_ent = True
    checks["safety_and_validation_guards"] = bool(bad_path and norm_upper and bad_gpu1 and bad_ent)

    with tempfile.TemporaryDirectory(prefix="cere_worldpack_test_") as td:
        store = WorldPackStore(
            storage_dir=Path(td) / "worldpacks",
            telemetry_path=Path(td) / "exposures.jsonl",
        )

        # 3. Deterministic A/B bucketing stability across repeated calls
        r1 = store.resolve_worldpack("aethergate_frontier", player_id="player_alice")
        r2 = store.resolve_worldpack("aethergate_frontier", player_id="player_alice")
        # Also verify bucket diversity across 20 players
        seen_atmos = {
            store.resolve_worldpack("aethergate_frontier", player_id=f"user_{i}")["experiment_assignments"]["exp_opening_atmos"]
            for i in range(20)
        }
        checks["deterministic_ab_bucketing"] = bool(
            r1["resolved_merkle_root"] == r2["resolved_merkle_root"]
            and r1["experiment_assignments"] == r2["experiment_assignments"]
            and len(seen_atmos) == 2
        )

        # 4. Flag & experiment overrides precedence
        flags = parse_flag_override_str("bloom_postfx:0,prompt_bar:false,sky_dome:1")
        exps = parse_exp_override_str("exp_opening_atmos:golden_sunset_v1,exp_hud_density:ultra_minimal")
        ov = store.resolve_worldpack("aethergate_frontier", player_id="anon", flag_overrides=flags, exp_overrides=exps)
        checks["flag_and_exp_overrides_ok"] = bool(
            ov["feature_flags"]["bloom_postfx"] is False
            and ov["feature_flags"]["prompt_bar"] is False
            and ov["feature_flags"]["sky_dome"] is True
            and ov["default_atmos_idx"] == 1
            and ov["ui"]["hud_density"] == "minimal"
            and ov["experiment_assignments"]["exp_opening_atmos"] == "golden_sunset_v1"
        )

        # 5. Custom world save / reload / list roundtrip + Merkle determinism
        custom = copy.deepcopy(DEFAULT_WORLDPACKS["sunset_speedway"])
        custom["title"] = "Neon Harbor Night Drift"
        custom["ui"]["accent"] = "#ec4899"
        saved = store.save_worldpack("neon_harbor", custom)
        loaded = store.get_worldpack("neon_harbor")
        wids = {w["world_id"] for w in store.list_worlds()}
        checks["custom_world_roundtrip_ok"] = bool(
            saved["merkle_root"] == loaded["merkle_root"]
            and loaded["title"] == "Neon Harbor Night Drift"
            and {"aethergate_frontier", "sunset_speedway", "zen_sanctuary", "neon_harbor"}.issubset(wids)
        )

        # 6. Exposure telemetry JSONL logging
        rec = store.record_exposure("sunset_speedway", "player_alice", ov["experiment_assignments"], event="load", metric={"fps": 60})
        lines = (Path(td) / "exposures.jsonl").read_text(encoding="utf-8").strip().splitlines()
        checks["exposure_telemetry_ok"] = bool(len(lines) == 1 and json.loads(lines[0])["world_id"] == "sunset_speedway" and rec["event"] == "load")

    wrong_acc = sum(1 for ok in checks.values() if not ok)
    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld WorldPack v1 — Config, Feature Flags & A/B Experiments")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--resolve", default="")
    ap.add_argument("--player", default="anon")
    ap.add_argument("--flags", default="")
    ap.add_argument("--exps", default="")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    store = WorldPackStore()
    if args.list:
        print(json.dumps({"worlds": store.list_worlds(), "experiments": store.experiments}, indent=2))
        return 0
    if args.resolve:
        out = store.resolve_worldpack(
            args.resolve,
            player_id=args.player,
            flag_overrides=parse_flag_override_str(args.flags),
            exp_overrides=parse_exp_override_str(args.exps),
        )
        print(json.dumps(out, indent=2))
        return 0
    print(json.dumps({"schema": SCHEMA, "builtin_worlds": list(DEFAULT_WORLDPACKS.keys())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
