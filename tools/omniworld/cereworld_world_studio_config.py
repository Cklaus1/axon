#!/usr/bin/env python3
"""
CereWorld World Config Studio — Backend Store, 6-World Adaptive Chrome & Unreal/Unity Docked UI
================================================================================================
Provides:
  1. `WORLD_THEME_CHROME`: 6 bespoke world-adaptive UI chrome themes (each verified >= 4.5:1 WCAG
     text contrast + colorblind-safe icon/label indicators) driving CSS custom properties (`--cw-*`)
     across HUD, nav, editor dock, dialogue cards, and studio panels.
  2. `WorldStudioConfigStore`: Thread-safe (`RLock` + unique atomic `.tmp` rename) persistence for
     all 7 world configuration domains:
       - `theme_chrome` (world UI chrome & palette overrides)
       - `dialogue` (NPC cast, voice emotion, greetings, branching dialogue trees)
       - `missions` (quests, triggers, target counts, XP/gold/item rewards)
       - `economy` (currency, starting gold, buy/sell multipliers, daily caps, store catalog)
       - `lootboxes` (rarity tables validated to 100%, pity timers, live N-roll simulator)
       - `minigames_and_rules` (Chess/Checkers/Poker/Slots toggles & stakes, physics/combat scales)
       - `atmosphere_and_audio` (sun/fog/exposure/bloom sliders, BGM genre & audio mix)
  3. Unreal / Unity / UEFN-style Docked Studio UI renderers (`render_world_studio_css`,
     `render_world_studio_html`, `render_world_studio_js`) keeping the center 3D viewport 100%
     unobstructed (zero floating Win95 window pile-ups) and hiding completely in Play Mode.

Safety Invariant:
  - Reuses `assert_safe_target()` from `cereworld_aaa_youtube_study_library.py` to block GPU-1
    targets and frozen baselines.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cereworld_aaa_youtube_study_library import assert_safe_target  # noqa: E402

SCHEMA = "cereworld.world_studio_config.v1"
DEFAULT_STATE_DIR = Path("/var/lib/axon-forge/worlds")
DEFAULT_CONFIGS_FILE = DEFAULT_STATE_DIR / "world_studio_configs.json"
_STUDIO_CFG_LOCK = threading.RLock()

RARITY_TIERS: tuple[str, ...] = ("common", "rare", "epic", "legendary", "mythic")

# ---------------------------------------------------------------------------
# 6-World Adaptive Chrome Themes (every pair verified >= 4.5:1 WCAG contrast)
# ---------------------------------------------------------------------------

WORLD_THEME_CHROME: dict[str, dict[str, str]] = {
    "aethergate_frontier": {
        "world_id": "aethergate_frontier",
        "label": "Aethergate Gilded Obsidian",
        "genre": "high_fantasy_rpg",
        "chrome_style": "fantasy_gilded",
        "bg": "#080c18",
        "surface": "#0e1526",
        "surface_alt": "#16213a",
        "border": "#d4af37",
        "accent": "#fbbf24",
        "accent2": "#2dd4bf",
        "text": "#f5f1e8",
        "muted": "#b8c4dc",
        "radius": "10px",
        "font_display": 'Georgia, "Times New Roman", serif',
        "glow": "0 0 18px rgba(212,175,55,0.22)",
    },
    "zen_sanctuary": {
        "world_id": "zen_sanctuary",
        "label": "Cedar & Vermilion Lacquer",
        "genre": "cozy_ghibli_zen",
        "chrome_style": "zen_lacquer",
        "bg": "#12100e",
        "surface": "#1c1916",
        "surface_alt": "#28231e",
        "border": "#d96b4e",
        "accent": "#f28466",
        "accent2": "#6ee7b7",
        "text": "#f7f1e7",
        "muted": "#c9bfb2",
        "radius": "14px",
        "font_display": '"Palatino Linotype", Georgia, serif',
        "glow": "0 0 18px rgba(217,107,78,0.20)",
    },
    "sunset_speedway": {
        "world_id": "sunset_speedway",
        "label": "Carbon GT & Sunset Tach",
        "genre": "arcade_motorsport",
        "chrome_style": "motorsport_carbon",
        "bg": "#0a0d14",
        "surface": "#131824",
        "surface_alt": "#1c2436",
        "border": "#ff6b4a",
        "accent": "#ff7a59",
        "accent2": "#38bdf8",
        "text": "#f4f7fc",
        "muted": "#aebcd4",
        "radius": "4px",
        "font_display": '"JetBrains Mono", ui-monospace, SFMono-Regular, monospace',
        "glow": "0 0 18px rgba(255,107,74,0.24)",
    },
    "neon_harbor": {
        "world_id": "neon_harbor",
        "label": "Midnight Cyber Glass",
        "genre": "scifi_cyberpunk",
        "chrome_style": "cyber_chamfer",
        "bg": "#060814",
        "surface": "#0e1126",
        "surface_alt": "#171c3c",
        "border": "#22d3ee",
        "accent": "#22d3ee",
        "accent2": "#f472b6",
        "text": "#ecfeff",
        "muted": "#a8b8f8",
        "radius": "2px",
        "font_display": '"JetBrains Mono", ui-monospace, SFMono-Regular, monospace',
        "glow": "0 0 20px rgba(34,211,238,0.26)",
    },
    "sunken_catacombs": {
        "world_id": "sunken_catacombs",
        "label": "Volcanic Stone & Bronze",
        "genre": "horror_dungeon",
        "chrome_style": "dungeon_bronze",
        "bg": "#0c0a09",
        "surface": "#181412",
        "surface_alt": "#261f1b",
        "border": "#c58940",
        "accent": "#f59e0b",
        "accent2": "#d6d3d1",
        "text": "#f6f1e7",
        "muted": "#c2b6a6",
        "radius": "6px",
        "font_display": 'Georgia, "Times New Roman", serif',
        "glow": "0 0 18px rgba(197,137,64,0.22)",
    },
    "taste_arena": {
        "world_id": "taste_arena",
        "label": "Gallery Charcoal & Gold",
        "genre": "arcade_minigame",
        "chrome_style": "gallery_spotlight",
        "bg": "#0b0d12",
        "surface": "#141721",
        "surface_alt": "#1e2232",
        "border": "#e5be5c",
        "accent": "#f5cf6b",
        "accent2": "#34d399",
        "text": "#f8fafc",
        "muted": "#b8c2d6",
        "radius": "12px",
        "font_display": 'system-ui, -apple-system, "Segoe UI", sans-serif',
        "glow": "0 0 18px rgba(229,190,92,0.20)",
    },
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _hex_to_rgb01(hx: str) -> tuple[float, float, float]:
    s = str(hx or "#000000").strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        return (0.0, 0.0, 0.0)
    return (int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0)


def _rel_luma(hx: str) -> float:
    r, g, b = _hex_to_rgb01(hx)
    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def wcag_contrast_ratio(hex1: str, hex2: str) -> float:
    l1 = _rel_luma(hex1)
    l2 = _rel_luma(hex2)
    hi, lo = max(l1, l2), min(l1, l2)
    return round((hi + 0.05) / (lo + 0.05), 2)


def _default_studio_config_for_world(world_id: str) -> dict[str, Any]:
    wid = str(world_id or "aethergate_frontier").strip().lower()
    theme = copy.deepcopy(WORLD_THEME_CHROME.get(wid, WORLD_THEME_CHROME["aethergate_frontier"]))
    theme["world_id"] = wid

    presets: dict[str, dict[str, Any]] = {
        "aethergate_frontier": {
            "currency": "Aether Gold",
            "npc_lead": ("aurelia_guardian", "Aurelia, Sanctum Guardian", "Quest Guide", "warm_mystical", "Welcome to Aethergate Frontier. The Twilight Spire calls for champions."),
            "npc_merch": ("sable_merchant", "Sable the Quartermaster", "Merchant", "friendly_confident", "Finest blades, lanterns, and frontier supply crates right here."),
            "mission": ("m_spire_trial", "Trial of the Obsidian Champion", "Challenge Boss Korrath in the Obsidian Arena and return to Aurelia.", "on_defeat_boss", 1, 650, 250, "Aether Spire Blade"),
            "store_item": ("item_aether_blade", "Aether Spire Blade", "weapon", 180, "epic", 12),
            "box": ("box_sanctum_relic", "Sanctum Relic Chest", 120, 8),
            "bgm_genre": "high_fantasy_rpg",
            "atmo": {"sun_intensity": 2.3, "fog_density": 0.0085, "exposure": 1.12, "bloom_strength": 0.28},
        },
        "zen_sanctuary": {
            "currency": "Jade Petals",
            "npc_lead": ("hana_keeper", "Hana, Tea Pavilion Keeper", "Sanctuary Host", "calm_serene", "Breathe in the cedar mist. Feed the koi or meditate beneath the pagoda."),
            "npc_merch": ("kenji_artisan", "Kenji the Lantern Smith", "Artisan", "warm_mystical", "Hand-carved stone lanterns, silk kimonos, and bamboo chimes."),
            "mission": ("m_lantern_harmony", "Lanterns of the Mist", "Light 3 stone shrine lanterns along the koi pond pathway.", "on_interact_npc", 3, 400, 150, "Vermilion Silk Haori"),
            "store_item": ("item_silk_haori", "Vermilion Silk Haori", "outfit", 140, "rare", 20),
            "box": ("box_sakura_blessing", "Sakura Keepsake Box", 90, 6),
            "bgm_genre": "cozy_ghibli_zen",
            "atmo": {"sun_intensity": 2.05, "fog_density": 0.010, "exposure": 1.08, "bloom_strength": 0.24},
        },
        "sunset_speedway": {
            "currency": "Apex Credits",
            "npc_lead": ("vega_chief", "Vega, Track Marshal", "Race Director", "energetic_hype", "Engines hot! Hit all boost pads and carve a clean sub-60s lap."),
            "npc_merch": ("torque_tuner", "Torque Garage Tuner", "Tuner", "friendly_confident", "Carbon aero kits, nitro canisters, and pearlescent clearcoat wraps."),
            "mission": ("m_sunset_grand_prix", "Sunset Grand Prix Qualifier", "Complete 2 clean laps on Sunset Speedway using nitro boosts.", "on_finish_lap", 2, 700, 320, "Crimson GT Aero Kit"),
            "store_item": ("item_nitro_core", "Twin-Scroll Nitro Core", "vehicle", 220, "epic", 10),
            "box": ("box_paddock_crate", "Paddock Pit Crate", 150, 7),
            "bgm_genre": "arcade_motorsport",
            "atmo": {"sun_intensity": 2.5, "fog_density": 0.006, "exposure": 1.16, "bloom_strength": 0.34},
        },
        "neon_harbor": {
            "currency": "Holo-Chips",
            "npc_lead": ("nyx_broker", "Nyx, Harbor Netrunner", "Fixer", "cool_tactical", "Rain's hiding the drone sweeps. Jack into the pier relay when ready."),
            "npc_merch": ("kuro_cyberware", "Kuro Cyber-Kiosk", "Vendor", "mysterious", "Optical visors, chrome jackets, and overclocked deck chips."),
            "mission": ("m_harbor_uplink", "Blackwater Pier Uplink", "Sync 3 harbor holo-beacons before the syndicate sweep.", "on_enter_zone", 3, 600, 280, "Cyan Optical Visor"),
            "store_item": ("item_cyber_visor", "Cyan Optical Visor", "outfit", 210, "epic", 15),
            "box": ("box_syndicate_drop", "Syndicate Holo-Cache", 160, 8),
            "bgm_genre": "scifi_cyberpunk",
            "atmo": {"sun_intensity": 1.65, "fog_density": 0.012, "exposure": 1.14, "bloom_strength": 0.42},
        },
        "sunken_catacombs": {
            "currency": "Ember Shards",
            "npc_lead": ("vesper_warden", "Warden Vesper", "Crypt Keeper", "somber_intense", "Keep your torch aloft. The sunken bells wake what sleeps below."),
            "npc_merch": ("ash_peddler", "The Ashen Peddler", "Relic Trader", "mysterious", "Warded charms, iron-bound cloaks, and consecrated oil flasks."),
            "mission": ("m_crypt_seals", "Seals of the Sunken Rift", "Break 2 cursed braziers and survive the catacomb guardian.", "on_defeat_boss", 2, 750, 300, "Ashen Warden Cloak"),
            "store_item": ("item_ward_lantern", "Consecrated Brazier Lantern", "weapon", 190, "rare", 12),
            "box": ("box_crypt_reliquary", "Sunken Reliquary", 140, 8),
            "bgm_genre": "horror_dungeon",
            "atmo": {"sun_intensity": 1.35, "fog_density": 0.015, "exposure": 1.02, "bloom_strength": 0.26},
        },
        "taste_arena": {
            "currency": "Critic Stars",
            "npc_lead": ("lyra_curator", "Lyra, Taste Curator", "Showcase Host", "warm_mystical", "Compare soundtracks, characters, and VFX — every vote trains CereWorld's taste!"),
            "npc_merch": ("studio_outfitter", "Gallery Outfitter", "Stylist", "friendly_confident", "Unlock curator badges, showcase emotes, and studio frames."),
            "mission": ("m_taste_duel_streak", "Golden Ear & Eye", "Cast 3 A/B Taste Arena votes across Music, Avatars, and Props.", "on_interact_npc", 3, 500, 200, "Curator Crown Badge"),
            "store_item": ("item_curator_badge", "Golden Curator Badge", "outfit", 100, "legendary", 25),
            "box": ("box_atelier_mystery", "Atelier Mystery Box", 100, 5),
            "bgm_genre": "arcade_minigame",
            "atmo": {"sun_intensity": 2.1, "fog_density": 0.007, "exposure": 1.10, "bloom_strength": 0.25},
        },
    }
    p = presets.get(wid, presets["aethergate_frontier"])
    nl, nm, ms, si, bx = p["npc_lead"], p["npc_merch"], p["mission"], p["store_item"], p["box"]

    cfg = {
        "schema": SCHEMA,
        "world_id": wid,
        "updated_utc": _utc_now(),
        "theme_chrome": theme,
        "dialogue": [
            {
                "npc_id": nl[0],
                "name": nl[1],
                "role": nl[2],
                "voice_emotion": nl[3],
                "greeting": nl[4],
                "branches": [
                    {"choice": "Tell me about the main mission.", "reply": ms[2], "quest_hook": ms[0]},
                    {"choice": "Any tips for exploring this realm?", "reply": "Follow landmark sightlines and watch for glowing shrines.", "quest_hook": ""},
                ],
            },
            {
                "npc_id": nm[0],
                "name": nm[1],
                "role": nm[2],
                "voice_emotion": nm[3],
                "greeting": nm[4],
                "branches": [
                    {"choice": "Show me your store.", "reply": "Fresh stock just arrived — trade anytime!", "quest_hook": ""},
                ],
            },
        ],
        "missions": [
            {
                "mission_id": ms[0],
                "title": ms[1],
                "objective": ms[2],
                "trigger_type": ms[3],
                "target_count": ms[4],
                "reward_xp": ms[5],
                "reward_gold": ms[6],
                "reward_item": ms[7],
                "enabled": True,
            }
        ],
        "economy": {
            "currency_name": p["currency"],
            "starting_gold": 500,
            "buy_multiplier": 1.0,
            "sell_multiplier": 0.65,
            "daily_earn_cap": 5000,
            "anti_inflation_tax_pct": 2.0,
            "store_items": [
                {"item_id": si[0], "name": si[1], "category": si[2], "price": si[3], "rarity": si[4], "stock": si[5]},
                {"item_id": f"{wid}_elixir", "name": "Restorative Elixir", "category": "consumable", "price": 45, "rarity": "common", "stock": 99},
            ],
        },
        "lootboxes": [
            {
                "box_id": bx[0],
                "name": bx[1],
                "cost_gold": bx[2],
                "pity_threshold": bx[3],
                "rarity_weights": {
                    "common": 52.0,
                    "rare": 28.0,
                    "epic": 13.0,
                    "legendary": 5.5,
                    "mythic": 1.5,
                },
                "featured_reward": si[1],
            }
        ],
        "minigames_and_rules": {
            "chess": {"enabled": True, "min_stake": 25, "max_stake": 250},
            "checkers": {"enabled": True, "min_stake": 20, "max_stake": 200},
            "poker": {"enabled": True, "min_stake": 50, "max_stake": 500},
            "slots": {"enabled": True, "min_stake": 10, "max_stake": 100},
            "gravity_scale": 1.0,
            "move_speed_scale": 1.0,
            "boss_hp_scale": 1.0,
            "pvp_enabled": False,
        },
        "atmosphere_and_audio": {
            "sun_intensity": p["atmo"]["sun_intensity"],
            "fog_density": p["atmo"]["fog_density"],
            "exposure": p["atmo"]["exposure"],
            "bloom_strength": p["atmo"]["bloom_strength"],
            "bgm_genre": p["bgm_genre"],
            "bgm_volume": 0.72,
            "sfx_volume": 0.85,
            "spatial_audio": True,
        },
    }
    if wid == "neon_harbor":
        cfg = _enrich_neon_harbor_noir_flagship(cfg)
    return cfg


def _enrich_neon_harbor_noir_flagship(cfg: dict[str, Any]) -> dict[str, Any]:
    """Upgrade neon_harbor into a High-Range Noir Flagship content bundle.

    Live-data surface consumed by the 16-Dimension AAA World Scorecard:
      - 4-Act Rogue-Synth Investigation missions (dim 4/6/16)
      - 4 distinct Noir NPC dialogue trees with multi-branch depth (dim 5/16)
      - High-range item catalog spanning all 5 subcategories (dim 8/11)
      - 6 readable noir lore shards (dim 16)
      - 4 adaptive noir BGM states (dim 9)
    """
    cfg["missions"] = [
        {
            "mission_id": "m_neon_act1_noodle_clue",
            "title": "Act I: Noodle Stall Cipher",
            "objective": "Interrogate Kuro at the Midnight Noodle Stall and decode the encrypted ramen-broth recipe card.",
            "trigger_type": "on_interact_npc",
            "target_count": 1,
            "reward_xp": 420,
            "reward_gold": 180,
            "reward_item": "Midnight Ramen Bowl",
            "enabled": True,
        },
        {
            "mission_id": "m_neon_act2_skybridge_relay",
            "title": "Act II: Skybridge Relay Blackout",
            "objective": "Scale the harbor skybridge relay towers and restore 4 data conduits before the sweep closes in.",
            "trigger_type": "on_enter_zone",
            "target_count": 4,
            "reward_xp": 560,
            "reward_gold": 260,
            "reward_item": "Monorail Data Shard",
            "enabled": True,
        },
        {
            "mission_id": "m_neon_act3_alley_pursuit",
            "title": "Act III: Alley Pursuit",
            "objective": "Chase the rogue synth informant Echo through the rain-slick market alleys and corner her at the freight lift.",
            "trigger_type": "on_finish_lap",
            "target_count": 2,
            "reward_xp": 680,
            "reward_gold": 320,
            "reward_item": "Neon Katana",
            "enabled": True,
        },
        {
            "mission_id": "m_neon_act4_rooftop_confrontation",
            "title": "Act IV: Rooftop Confrontation",
            "objective": "Confront the architect of the Tyrell Sector outage on the monsoon-lashed harbor rooftop and choose the city's fate.",
            "trigger_type": "on_defeat_boss",
            "target_count": 1,
            "reward_xp": 900,
            "reward_gold": 480,
            "reward_item": "Chrome Trenchcoat",
            "enabled": True,
        },
        {
            "mission_id": "m_neon_side_cipher_routes",
            "title": "Side: Cipher Courier Routes",
            "objective": "Deliver 3 encrypted courier packets between safehouses without triggering syndicate sweeps.",
            "trigger_type": "on_interact_npc",
            "target_count": 3,
            "reward_xp": 260,
            "reward_gold": 120,
            "reward_item": "Overclocked Deck Chip",
            "enabled": True,
        },
    ]
    cfg["dialogue"] = [
        {
            "npc_id": "kuro_midnight_chef",
            "name": "Kuro — Midnight Noodle Chef",
            "role": "Quest Guide",
            "voice_emotion": "warm_mystical",
            "greeting": "The rain washes what the city forgets. Sit. Eat. Ask.",
            "branches": [
                {"choice": "What do you know about the outage?", "reply": "The broth recipe card holds a cipher. Four stars, four towers, one blackout that never was an accident.", "quest_hook": "m_neon_act1_noodle_clue"},
                {"choice": "Who built the skybridges?", "reply": "Tyrell Sector. They say the relay towers sing at night. Listen close enough and you'll hear the lie in the signal.", "quest_hook": "m_neon_act2_skybridge_relay"},
                {"choice": "Any word on the rogue synth?", "reply": "Echo moves like static between alleys. If you chase her, bring rain in your lungs — she never stops running.", "quest_hook": "m_neon_act3_alley_pursuit"},
                {"choice": "What's on the menu tonight?", "reply": "Midnight ramen, chrome-garnished. Eat first. The city gets honest only after the broth cools.", "quest_hook": ""},
            ],
        },
        {
            "npc_id": "dr_sera_clinic",
            "name": "Dr. Sera — Chrome Cyber-Clinic",
            "role": "Fixer Medic",
            "voice_emotion": "cool_tactical",
            "greeting": "Chrome doesn't heal, it negotiates. Sit still and I'll make the deal painless.",
            "branches": [
                {"choice": "Can you patch my optics?", "reply": "Cyan optical visor, fresh firmware, no questions. The clinic keeps its ledger in the rain.", "quest_hook": ""},
                {"choice": "What is a rogue synth?", "reply": "A memory with legs. Some call it Echo. I call it the only patient who kept its receipts.", "quest_hook": "m_neon_act3_alley_pursuit"},
                {"choice": "Sell me cyberware.", "reply": "Subdermal plating, neural lace, ocular boosters — stock by the rain gauge.", "quest_hook": ""},
                {"choice": "Who else comes here at 3AM?", "reply": "Runners with static in their teeth. And sometimes... someone who shouldn't have a pulse at all.", "quest_hook": "m_neon_act4_rooftop_confrontation"},
            ],
        },
        {
            "npc_id": "det_vance_precinct",
            "name": "Detective Vance — Harbor Precinct",
            "role": "Lawman",
            "voice_emotion": "somber_intense",
            "greeting": "Badge's tarnished, the harbor's not. Keep your head dry and your alibis wet-proof.",
            "branches": [
                {"choice": "Any leads on the blackout?", "reply": "The relay log says the outage started at the noodle stall. Coincidence? In this city, everything is a setup.", "quest_hook": "m_neon_act1_noodle_clue"},
                {"choice": "Can I borrow your sidearm?", "reply": "Neon katana, registered, humming. Don't make me regret the paperwork.", "quest_hook": "m_neon_act3_alley_pursuit"},
                {"choice": "What happens on the rooftop?", "reply": "Someone has to end it where the storm can hear. Bring witnesses, or bring a shovel.", "quest_hook": "m_neon_act4_rooftop_confrontation"},
                {"choice": "Why do you still take the case?", "reply": "Because the rain keeps washing the evidence away, and someone has to hold the flashlight.", "quest_hook": ""},
            ],
        },
        {
            "npc_id": "echo_informant",
            "name": "Echo — Rogue Synth Informant",
            "role": "Informant",
            "voice_emotion": "mysterious",
            "greeting": "You're looking for the signal in the rain. I am the signal in the rain.",
            "branches": [
                {"choice": "Why did you steal the data shard?", "reply": "I didn't steal it. I recovered it. The monorail log was going to be deleted by people who own delete buttons.", "quest_hook": "m_neon_act2_skybridge_relay"},
                {"choice": "Who is the architect?", "reply": "The one who signs the outage reports. Rooftop level. Bring your own ending — mine is on loan.", "quest_hook": "m_neon_act4_rooftop_confrontation"},
                {"choice": "Can I trust you?", "reply": "Trust is a currency I overdrafted. But my shards don't lie. They only remember.", "quest_hook": ""},
                {"choice": "What do you remember?", "reply": "Every transfer, every blackout, every name that was scrubbed. I remember in hexadecimal.", "quest_hook": "m_neon_side_cipher_routes"},
            ],
        },
    ]
    cfg["economy"]["store_items"] = [
        # weapons (3)
        {"item_id": "item_neon_katana", "name": "Neon Katana", "category": "weapons", "price": 260, "rarity": "epic", "stock": 8},
        {"item_id": "item_arc_pistol", "name": "Arc-Static Sidearm", "category": "weapons", "price": 190, "rarity": "rare", "stock": 14},
        {"item_id": "item_mono_blade", "name": "Monofilament Letter Opener", "category": "weapons", "price": 320, "rarity": "legendary", "stock": 4},
        # outfits_cyberware (4)
        {"item_id": "item_chrome_trenchcoat", "name": "Chrome Trenchcoat", "category": "outfits_cyberware", "price": 240, "rarity": "epic", "stock": 10},
        {"item_id": "item_cyan_optical_visor", "name": "Cyan Optical Visor", "category": "outfits_cyberware", "price": 210, "rarity": "epic", "stock": 15},
        {"item_id": "item_neural_lace", "name": "Subdermal Neural Lace", "category": "outfits_cyberware", "price": 175, "rarity": "rare", "stock": 18},
        {"item_id": "item_reflex_wiring", "name": "Street Reflex Wiring Kit", "category": "outfits_cyberware", "price": 290, "rarity": "legendary", "stock": 5},
        # consumables_mods (3)
        {"item_id": "item_midnight_ramen", "name": "Midnight Ramen Bowl", "category": "consumables_mods", "price": 35, "rarity": "common", "stock": 60},
        {"item_id": "item_stim_patch", "name": "Street Stim Patch", "category": "consumables_mods", "price": 55, "rarity": "common", "stock": 99},
        {"item_id": "item_overclock_chip", "name": "Overclocked Deck Chip", "category": "consumables_mods", "price": 140, "rarity": "rare", "stock": 22},
        # lore_relics (2)
        {"item_id": "item_monorail_shard", "name": "Monorail Data Shard", "category": "lore_relics", "price": 300, "rarity": "epic", "stock": 6},
        {"item_id": "item_tyrell_ledger", "name": "Tyrell Sector Outage Ledger", "category": "lore_relics", "price": 340, "rarity": "legendary", "stock": 3},
        # vehicles_mounts (2)
        {"item_id": "item_spinner_interceptor", "name": "Spinner-9 Aerial Interceptor", "category": "vehicles_mounts", "price": 420, "rarity": "legendary", "stock": 4},
        {"item_id": "item_harbor_hoverbike", "name": "Harbor Rain-Hoverbike", "category": "vehicles_mounts", "price": 280, "rarity": "epic", "stock": 7},
    ]
    cfg["lore_shards"] = [
        "Shard 01: Tyrell Sector Outage — the blackout that never was an accident.",
        "Shard 02: Relay Tower Hymn — the skybridge signal that sings lies at night.",
        "Shard 03: Kuro's Cipher — four stars, four towers, one broth recipe.",
        "Shard 04: Echo's Receipts — the memory with legs kept every transfer log.",
        "Shard 05: Vance's Closed Case — the file the precinct never sealed.",
        "Shard 06: Rooftop Protocol — where the storm gets the last word.",
    ]
    cfg["atmosphere_and_audio"]["bgm_adaptive_states"] = [
        "bgm_neon_noir", "bgm_neon_skybridge", "bgm_neon_pursuit", "bgm_neon_rooftop",
    ]
    return cfg


def validate_studio_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Validate world config invariants (lootbox 100% sum, non-negative economy, safe slider bounds, WCAG)."""
    errors: list[str] = []
    if not isinstance(cfg, dict):
        return {"ok": False, "errors": ["config must be a JSON object"]}

    # 1. Economy validation
    econ = cfg.get("economy") or {}
    if isinstance(econ, dict):
        for k in ("starting_gold", "daily_earn_cap"):
            if float(econ.get(k, 0) or 0) < 0:
                errors.append(f"economy.{k} must be >= 0")
        for k in ("buy_multiplier", "sell_multiplier"):
            v = float(econ.get(k, 1.0) or 0)
            if v <= 0 or v > 10.0:
                errors.append(f"economy.{k} must be in (0, 10]")
        for idx, it in enumerate(econ.get("store_items") or []):
            if float(it.get("price", 0) or 0) < 0:
                errors.append(f"economy.store_items[{idx}].price must be >= 0")
            if int(it.get("stock", 0) or 0) < 0:
                errors.append(f"economy.store_items[{idx}].stock must be >= 0")

    # 2. Lootboxes sum-to-100% validation
    for idx, box in enumerate(cfg.get("lootboxes") or []):
        if float(box.get("cost_gold", 0) or 0) < 0:
            errors.append(f"lootboxes[{idx}].cost_gold must be >= 0")
        if int(box.get("pity_threshold", 1) or 0) < 1:
            errors.append(f"lootboxes[{idx}].pity_threshold must be >= 1")
        rw = box.get("rarity_weights") or {}
        total_w = 0.0
        for tier in RARITY_TIERS:
            val = float(rw.get(tier, 0.0) or 0.0)
            if val < 0.0 or val > 100.0:
                errors.append(f"lootboxes[{idx}].rarity_weights.{tier} out of [0,100]")
            total_w += val
        if abs(total_w - 100.0) > 0.05:
            errors.append(f"lootboxes[{idx}].rarity_weights must sum to 100.0 (got {total_w:.2f})")

    # 3. Missions validation
    for idx, m in enumerate(cfg.get("missions") or []):
        if not str(m.get("title") or "").strip():
            errors.append(f"missions[{idx}].title is required")
        if int(m.get("reward_xp", 0) or 0) < 0 or int(m.get("reward_gold", 0) or 0) < 0:
            errors.append(f"missions[{idx}] rewards must be >= 0")

    # 4. Atmosphere bounds
    atmo = cfg.get("atmosphere_and_audio") or {}
    if isinstance(atmo, dict):
        _sun = atmo.get("sun_intensity")
        if _sun is not None:
            if not (0.2 <= float(_sun) <= 6.0):
                errors.append("atmosphere_and_audio.sun_intensity must be in [0.2, 6.0]")
        _fog = atmo.get("fog_density")
        if _fog is not None:
            if not (0.0 <= float(_fog) <= 0.1):
                errors.append("atmosphere_and_audio.fog_density must be in [0.0, 0.1]")
        _expo = atmo.get("exposure")
        if _expo is not None:
            if not (0.4 <= float(_expo) <= 2.5):
                errors.append("atmosphere_and_audio.exposure must be in [0.4, 2.5]")
        _bgm = atmo.get("bgm_volume")
        if _bgm is not None:
            if not (0.0 <= float(_bgm) <= 1.0):
                errors.append("atmosphere_and_audio.bgm_volume must be in [0.0, 1.0]")

    # 5. Theme chrome WCAG contrast check
    tc = cfg.get("theme_chrome") or {}
    if isinstance(tc, dict) and tc.get("text") and tc.get("surface"):
        cr = wcag_contrast_ratio(str(tc["text"]), str(tc["surface"]))
        if cr < 4.5:
            errors.append(f"theme_chrome text/surface WCAG contrast {cr:.2f} < 4.5")

    return {"ok": len(errors) == 0, "errors": errors}


class WorldStudioConfigStore:
    """Thread-safe atomic persistent store for all 7 CereWorld Studio config domains."""

    def __init__(self, state_path: Path | None = None) -> None:
        self.path = Path(assert_safe_target(state_path or DEFAULT_CONFIGS_FILE, "studio_config_path"))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._data: dict[str, dict[str, Any]] = self._load()

    def _load(self) -> dict[str, dict[str, Any]]:
        if self.path.is_file():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    return raw
            except Exception:
                pass
        return {}

    def _save(self) -> None:
        assert_safe_target(self.path, "studio_config_path")
        with _STUDIO_CFG_LOCK:
            tmp = self.path.with_suffix(f"{self.path.suffix}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}")
            tmp.write_text(json.dumps(self._data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(tmp, self.path)

    def get_config(self, world_id: str) -> dict[str, Any]:
        wid = str(world_id or "aethergate_frontier").strip().lower() or "aethergate_frontier"
        with _STUDIO_CFG_LOCK:
            base = _default_studio_config_for_world(wid)
            saved = self._data.get(wid)
            if isinstance(saved, dict):
                merged = copy.deepcopy(base)
                for k, v in saved.items():
                    if k in ("theme_chrome", "economy", "minigames_and_rules", "atmosphere_and_audio") and isinstance(v, dict):
                        merged[k].update(v)
                    else:
                        merged[k] = copy.deepcopy(v)
                merged["world_id"] = wid
                return merged
            return base

    def update_config(
        self,
        world_id: str,
        patch: dict[str, Any],
        *,
        reset_defaults: bool = False,
    ) -> dict[str, Any]:
        wid = str(world_id or "aethergate_frontier").strip().lower() or "aethergate_frontier"
        with _STUDIO_CFG_LOCK:
            if reset_defaults:
                fresh = _default_studio_config_for_world(wid)
                self._data[wid] = fresh
                self._save()
                return {"ok": True, "status": 200, "world_id": wid, "config": copy.deepcopy(fresh), "reset": True}

            cur = self.get_config(wid)
            for k in ("theme_chrome", "dialogue", "missions", "economy", "lootboxes", "minigames_and_rules", "atmosphere_and_audio"):
                if k in patch:
                    if isinstance(cur.get(k), dict) and isinstance(patch[k], dict):
                        cur[k].update(patch[k])
                    else:
                        cur[k] = copy.deepcopy(patch[k])
            cur["world_id"] = wid
            cur["updated_utc"] = _utc_now()
            val = validate_studio_config(cur)
            if not val["ok"]:
                return {"ok": False, "status": 400, "world_id": wid, "errors": val["errors"]}
            self._data[wid] = cur
            self._save()
            return {"ok": True, "status": 200, "world_id": wid, "config": copy.deepcopy(cur)}

    def simulate_lootbox_roll(
        self,
        world_id: str,
        box_id: str = "",
        *,
        rolls: int = 10,
        seed: int | None = None,
    ) -> dict[str, Any]:
        cfg = self.get_config(world_id)
        boxes = cfg.get("lootboxes") or []
        if not boxes:
            return {"ok": False, "status": 404, "error": "no_lootboxes_configured"}
        box = next((b for b in boxes if str(b.get("box_id")) == str(box_id)), boxes[0])
        rw = box.get("rarity_weights") or {}
        weights = [max(0.0, float(rw.get(t, 0.0) or 0.0)) for t in RARITY_TIERS]
        if sum(weights) <= 0:
            return {"ok": False, "status": 400, "error": "invalid_weights"}
        pity_n = max(1, int(box.get("pity_threshold", 8) or 8))
        n_rolls = max(1, min(100, int(rolls)))
        rng = random.Random(seed)

        drops: list[dict[str, Any]] = []
        counts = {t: 0 for t in RARITY_TIERS}
        pity_counter = 0
        pity_triggers = 0
        featured = str(box.get("featured_reward") or "Relic Item")

        for i in range(1, n_rolls + 1):
            pity_counter += 1
            forced = False
            if pity_counter >= pity_n:
                tier = "legendary" if rng.random() < 0.75 else "mythic"
                forced = True
                pity_triggers += 1
                pity_counter = 0
            else:
                tier = rng.choices(RARITY_TIERS, weights=weights, k=1)[0]
                if tier in ("epic", "legendary", "mythic"):
                    pity_counter = 0
            counts[tier] += 1
            drops.append(
                {
                    "roll": i,
                    "rarity": tier,
                    "pity_triggered": forced,
                    "item": f"{tier.title()} {featured}" if tier in ("legendary", "mythic") else f"{tier.title()} {box.get('name', 'Loot')} Drop",
                }
            )
        return {
            "ok": True,
            "status": 200,
            "world_id": cfg["world_id"],
            "box_id": box.get("box_id"),
            "box_name": box.get("name"),
            "rolls": n_rolls,
            "pity_threshold": pity_n,
            "pity_triggers": pity_triggers,
            "rarity_counts": counts,
            "drops": drops,
        }


_SINGLETON_STORE: WorldStudioConfigStore | None = None


def get_world_studio_config_store() -> WorldStudioConfigStore:
    global _SINGLETON_STORE
    if _SINGLETON_STORE is None:
        _SINGLETON_STORE = WorldStudioConfigStore()
    return _SINGLETON_STORE


# ---------------------------------------------------------------------------
# Unreal / Unity Docked Studio UI + 6-World Adaptive Chrome Renderers
# ---------------------------------------------------------------------------

def render_world_studio_css() -> str:
    """CSS custom properties for all 6 world themes + Unreal/Unity docked World Config Studio."""
    theme_rules: list[str] = []
    for wid, t in WORLD_THEME_CHROME.items():
        theme_rules.append(
            f'body[data-world-theme="{wid}"]{{'
            f"--cw-bg:{t['bg']};--cw-surface:{t['surface']};--cw-surface-alt:{t['surface_alt']};"
            f"--cw-border:{t['border']};--cw-accent:{t['accent']};--cw-accent2:{t['accent2']};"
            f"--cw-text:{t['text']};--cw-muted:{t['muted']};--cw-radius:{t['radius']};"
            f"--cw-font-display:{t['font_display']};--cw-glow:{t['glow']};"
            "}"
        )
    return "\n".join(theme_rules) + """
/* World-Adaptive Chrome overrides (WCAG >= 4.5:1 across all 6 worlds) */
body[data-world-theme]{color:var(--cw-text);background:var(--cw-bg);}
body[data-world-theme] .top-bar,
body[data-world-theme] #editorDock,
body[data-world-theme] .panel,
body[data-world-theme] #dialoguePortraitCard,
body[data-world-theme] #studioToolRail,
body[data-world-theme] #studioInspector,
body[data-world-theme] #gameHudPill{
  background:color-mix(in srgb, var(--cw-surface) 92%, transparent);
  border-color:color-mix(in srgb, var(--cw-border) 58%, transparent);
  border-radius:var(--cw-radius);
  box-shadow:var(--cw-glow), 0 10px 28px rgba(0,0,0,0.48);
  color:var(--cw-text);
}
body[data-world-theme] #editorDock .ed-tag,
body[data-world-theme] #dialoguePortraitCard .dp-name,
body[data-world-theme] .panel-head h3{
  color:var(--cw-accent);
  font-family:var(--cw-font-display);
}
body[data-world-theme] .action-dock button,
body[data-world-theme] #editorDock button{
  background:var(--cw-surface-alt);
  border-color:color-mix(in srgb, var(--cw-border) 48%, transparent);
  border-radius:calc(var(--cw-radius) * 0.75);
  color:var(--cw-text);
}
body[data-world-theme] .action-dock button:hover,
body[data-world-theme] #editorDock button:hover,
body[data-world-theme] #btnWorldStudio.active{
  border-color:var(--cw-accent);
  color:#ffffff;
  box-shadow:var(--cw-glow);
}

/* Unreal / Unity Docked World Config Studio (zero Win95 floating window clutter) */
#worldConfigStudio{
  position:fixed;inset:0;z-index:48;pointer-events:none;display:none;
}
#worldConfigStudio.open{display:block;}
#wcsRail{
  position:fixed;top:96px;left:12px;bottom:72px;width:76px;pointer-events:auto;
  display:flex;flex-direction:column;gap:5px;padding:8px 6px;overflow-y:auto;
  background:color-mix(in srgb, var(--cw-surface, #0e1526) 95%, transparent);
  border:1px solid color-mix(in srgb, var(--cw-border, #d4af37) 60%, transparent);
  border-radius:var(--cw-radius, 10px);backdrop-filter:blur(14px);
  box-shadow:var(--cw-glow, 0 0 16px rgba(212,175,55,0.2)), 0 14px 36px rgba(0,0,0,0.55);
}
#wcsRail .wcs-rail-title{
  font-size:9px;font-weight:800;letter-spacing:0.1em;text-align:center;
  color:var(--cw-accent, #fbbf24);text-transform:uppercase;padding-bottom:4px;
  border-bottom:1px solid color-mix(in srgb, var(--cw-border, #d4af37) 30%, transparent);
}
#wcsRail button{
  display:flex;flex-direction:column;align-items:center;justify-content:center;gap:3px;
  padding:7px 4px;border-radius:calc(var(--cw-radius, 10px) * 0.7);
  background:var(--cw-surface-alt, #16213a);color:var(--cw-muted, #b8c4dc);
  border:1px solid transparent;font-size:9.5px;font-weight:700;cursor:pointer;
  transition:all .14s ease;
}
#wcsRail button svg{width:16px;height:16px;stroke:currentColor;fill:none;stroke-width:1.9;}
#wcsRail button:hover{color:var(--cw-text, #f5f1e8);border-color:color-mix(in srgb, var(--cw-border, #d4af37) 55%, transparent);}
#wcsRail button.active{
  background:color-mix(in srgb, var(--cw-accent, #fbbf24) 20%, var(--cw-surface-alt, #16213a));
  border-color:var(--cw-accent, #fbbf24);color:var(--cw-text, #ffffff);
  box-shadow:inset 3px 0 0 var(--cw-accent, #fbbf24);
}

#wcsInspector{
  position:fixed;top:96px;right:12px;bottom:20px;width:min(362px, calc(100vw - 110px));
  pointer-events:auto;display:flex;flex-direction:column;overflow:hidden;
  background:color-mix(in srgb, var(--cw-surface, #0e1526) 96%, transparent);
  border:1px solid color-mix(in srgb, var(--cw-border, #d4af37) 65%, transparent);
  border-radius:var(--cw-radius, 10px);backdrop-filter:blur(16px);
  box-shadow:var(--cw-glow, 0 0 16px rgba(212,175,55,0.2)), 0 18px 46px rgba(0,0,0,0.62);
  color:var(--cw-text, #f5f1e8);font-size:11.5px;
}
#wcsInspector.undocked{
  right:auto;left:108px;top:110px;bottom:auto;height:min(620px, 76vh);
  resize:both;
}
.wcs-head{
  display:flex;align-items:center;justify-content:space-between;gap:8px;
  padding:10px 12px;background:var(--cw-surface-alt, #16213a);
  border-bottom:1px solid color-mix(in srgb, var(--cw-border, #d4af37) 38%, transparent);
}
.wcs-head h4{
  margin:0;font-size:13px;font-weight:800;color:var(--cw-accent, #fbbf24);
  font-family:var(--cw-font-display, inherit);letter-spacing:0.02em;
}
.wcs-head .wcs-sub{font-size:10px;color:var(--cw-muted, #b8c4dc);}
.wcs-head-acts{display:flex;gap:5px;}
.wcs-btn{
  background:var(--cw-surface-alt, #16213a);color:var(--cw-text, #f5f1e8);
  border:1px solid color-mix(in srgb, var(--cw-border, #d4af37) 45%, transparent);
  border-radius:calc(var(--cw-radius, 10px) * 0.65);padding:5px 9px;
  font-size:11px;font-weight:700;cursor:pointer;
}
.wcs-btn:hover{border-color:var(--cw-accent, #fbbf24);color:#fff;}
.wcs-btn.primary{
  background:var(--cw-accent, #fbbf24);color:#0b0e16;border-color:var(--cw-accent, #fbbf24);
}
.wcs-btn.primary:hover{filter:brightness(1.08);color:#0b0e16;}
.wcs-btn.accent2{
  border-color:var(--cw-accent2, #2dd4bf);color:var(--cw-accent2, #2dd4bf);
}
.wcs-body{
  flex:1;overflow-y:auto;padding:11px 12px;display:flex;flex-direction:column;gap:10px;
}
.wcs-card{
  background:color-mix(in srgb, var(--cw-surface-alt, #16213a) 82%, transparent);
  border:1px solid color-mix(in srgb, var(--cw-border, #d4af37) 28%, transparent);
  border-radius:calc(var(--cw-radius, 10px) * 0.8);padding:9px 10px;
  display:flex;flex-direction:column;gap:6px;
}
.wcs-card-title{
  display:flex;align-items:center;justify-content:space-between;gap:6px;
  font-size:11.5px;font-weight:800;color:var(--cw-accent2, #2dd4bf);
}
.wcs-row{display:grid;grid-template-columns:1fr 1fr;gap:6px;align-items:center;}
.wcs-row3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:5px;align-items:center;}
.wcs-field{display:flex;flex-direction:column;gap:3px;}
.wcs-field label{font-size:10px;font-weight:700;color:var(--cw-muted, #b8c4dc);text-transform:uppercase;letter-spacing:0.04em;}
.wcs-field input,.wcs-field select,.wcs-field textarea{
  background:var(--cw-bg, #080c18);color:var(--cw-text, #f5f1e8);
  border:1px solid color-mix(in srgb, var(--cw-border, #d4af37) 36%, transparent);
  border-radius:6px;padding:5px 7px;font-size:11.5px;width:100%;box-sizing:border-box;
}
.wcs-field textarea{min-height:48px;resize:vertical;font-family:inherit;}
.wcs-pill{
  display:inline-flex;align-items:center;gap:4px;padding:2px 7px;border-radius:999px;
  font-size:10px;font-weight:800;border:1px solid var(--cw-accent2, #2dd4bf);
  color:var(--cw-accent2, #2dd4bf);
}
.wcs-pill.err{border-color:#f87171;color:#fca5a5;}
.wcs-foot{
  display:flex;align-items:center;justify-content:space-between;gap:6px;flex-wrap:wrap;
  padding:9px 12px;background:var(--cw-surface-alt, #16213a);
  border-top:1px solid color-mix(in srgb, var(--cw-border, #d4af37) 38%, transparent);
}
.wcs-status{font-size:10.5px;color:var(--cw-accent2, #2dd4bf);min-height:14px;}
.wcs-theme-grid{display:grid;grid-template-columns:1fr 1fr;gap:6px;}
.wcs-theme-chip{
  display:flex;align-items:center;gap:7px;padding:6px 8px;border-radius:7px;cursor:pointer;
  background:var(--cw-bg, #080c18);color:var(--cw-text, #f5f1e8);font-size:10.5px;font-weight:700;
  border:1px solid rgba(148,163,184,0.28);text-align:left;
}
.wcs-theme-chip.active{border-color:var(--cw-accent, #fbbf24);box-shadow:var(--cw-glow);}
.wcs-dot{width:12px;height:12px;border-radius:999px;flex:0 0 auto;border:1px solid rgba(255,255,255,0.4);}
"""


def render_world_studio_html() -> str:
    """Unreal/Unity-style docked World Config Studio HTML shell (hidden in Play Mode)."""
    return """
<div id="worldConfigStudio" aria-label="Unreal-Style World Config Studio">
  <nav id="wcsRail" aria-label="World Config Categories">
    <div class="wcs-rail-title">Studio</div>
    <button type="button" data-wcs-tab="scene" onclick="window.__cereWorldStudio && window.__cereWorldStudio.setTab('scene')" title="3D Scene, Outliner, Spawn &amp; Gizmos">
      <svg viewBox="0 0 24 24"><path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/></svg>
      <span>Scene</span>
    </button>
    <button type="button" data-wcs-tab="dialogue" class="active" onclick="window.__cereWorldStudio && window.__cereWorldStudio.setTab('dialogue')" title="Configure NPC Cast, Voice Tone &amp; Branching Dialogue">
      <svg viewBox="0 0 24 24"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>
      <span>Dialogue</span>
    </button>
    <button type="button" data-wcs-tab="missions" onclick="window.__cereWorldStudio && window.__cereWorldStudio.setTab('missions')" title="Configure Missions, Quests, Triggers &amp; Rewards">
      <svg viewBox="0 0 24 24"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg>
      <span>Missions</span>
    </button>
    <button type="button" data-wcs-tab="economy" onclick="window.__cereWorldStudio && window.__cereWorldStudio.setTab('economy')" title="Configure Currency, Stores, Multipliers &amp; Caps">
      <svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M14.8 9a2 2 0 0 0-1.8-1h-2a2 2 0 0 0 0 4h2a2 2 0 0 1 0 4h-2a2 2 0 0 1-1.8-1"/><path d="M12 6v2m0 8v2"/></svg>
      <span>Economy</span>
    </button>
    <button type="button" data-wcs-tab="lootboxes" onclick="window.__cereWorldStudio && window.__cereWorldStudio.setTab('lootboxes')" title="Configure Lootbox Odds (100% Validator), Pity Timer &amp; Test Rolls">
      <svg viewBox="0 0 24 24"><rect x="3" y="8" width="18" height="13" rx="2"/><path d="M12 8v13"/><path d="M3 12h18"/><path d="M7.5 8a2.5 2.5 0 0 1 0-5C11 3 12 8 12 8s1-5 4.5-5a2.5 2.5 0 0 1 0 5"/></svg>
      <span>Lootbox</span>
    </button>
    <button type="button" data-wcs-tab="rules" onclick="window.__cereWorldStudio && window.__cereWorldStudio.setTab('rules')" title="Configure Mini-Games, Physics/Combat Multipliers &amp; Rules">
      <svg viewBox="0 0 24 24"><line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/></svg>
      <span>Rules</span>
    </button>
    <button type="button" data-wcs-tab="atmosphere" onclick="window.__cereWorldStudio && window.__cereWorldStudio.setTab('atmosphere')" title="Configure World Theme Chrome, Lighting, Fog &amp; BGM Mix">
      <svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M4.93 4.93l1.41 1.41m11.32 11.32l1.41 1.41M2 12h2m16 0h2M4.93 19.07l1.41-1.41m11.32-11.32l1.41-1.41"/></svg>
      <span>Theme/FX</span>
    </button>
  </nav>
  <aside id="wcsInspector" aria-label="World Config Inspector">
    <div class="wcs-head">
      <div>
        <h4 id="wcsTabHeading">World Studio — Dialogue</h4>
        <div class="wcs-sub" id="wcsWorldSubtitle">Live Unreal-Style Docked Inspector</div>
      </div>
      <div class="wcs-head-acts">
        <button type="button" class="wcs-btn" id="wcsUndockBtn" onclick="window.__cereWorldStudio && window.__cereWorldStudio.toggleUndock()" title="Dock or Float Inspector">Dock</button>
        <button type="button" class="wcs-btn" onclick="window.__cereWorldStudio && window.__cereWorldStudio.close()" title="Return to Play Mode (Esc)">Play</button>
      </div>
    </div>
    <div id="wcsBody" class="wcs-body"></div>
    <div class="wcs-foot">
      <div id="wcsStatus" class="wcs-status">Ready</div>
      <div style="display:flex;gap:5px;flex-wrap:wrap;">
        <button type="button" class="wcs-btn" onclick="window.__cereWorldStudio && window.__cereWorldStudio.resetDefaults()">Reset</button>
        <button type="button" class="wcs-btn" onclick="window.__cereWorldStudio && window.__cereWorldStudio.exportJson()">JSON</button>
        <button type="button" class="wcs-btn primary" onclick="window.__cereWorldStudio && window.__cereWorldStudio.saveConfig()">Save Config</button>
      </div>
    </div>
  </aside>
</div>
"""


def render_world_studio_js() -> str:
    """Client controller for 6-world adaptive chrome + live docked World Config Studio."""
    themes_json = json.dumps(WORLD_THEME_CHROME, separators=(",", ":"))
    return f"""
(() => {{
  const THEMES = {themes_json};
  const state = {{
    open: false,
    tab: 'dialogue',
    worldId: (new URLSearchParams(window.location.search).get('world') || 'aethergate_frontier').toLowerCase(),
    cfg: null,
    lastRoll: null,
  }};

  function escHtml(s) {{
    return String(s ?? '').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
  }}

  function setStatus(msg, isErr) {{
    const el = document.getElementById('wcsStatus');
    if (!el) return;
    el.textContent = msg;
    el.style.color = isErr ? '#fca5a5' : 'var(--cw-accent2, #2dd4bf)';
  }}

  function applyThemeChrome(themeIdOrObj) {{
    let tid = typeof themeIdOrObj === 'string' ? themeIdOrObj : (themeIdOrObj && themeIdOrObj.world_id) || state.worldId;
    if (!THEMES[tid]) tid = 'aethergate_frontier';
    document.body.setAttribute('data-world-theme', tid);
    const t = Object.assign({{}}, THEMES[tid], (typeof themeIdOrObj === 'object' && themeIdOrObj) ? themeIdOrObj : {{}});
    const root = document.body.style;
    if (t.bg) root.setProperty('--cw-bg', t.bg);
    if (t.surface) root.setProperty('--cw-surface', t.surface);
    if (t.surface_alt) root.setProperty('--cw-surface-alt', t.surface_alt);
    if (t.border) root.setProperty('--cw-border', t.border);
    if (t.accent) root.setProperty('--cw-accent', t.accent);
    if (t.accent2) root.setProperty('--cw-accent2', t.accent2);
    if (t.text) root.setProperty('--cw-text', t.text);
    if (t.muted) root.setProperty('--cw-muted', t.muted);
    if (t.radius) root.setProperty('--cw-radius', t.radius);
    if (t.font_display) root.setProperty('--cw-font-display', t.font_display);
    return tid;
  }}

  function applyLiveWorldPreview() {{
    if (!state.cfg) return;
    if (state.cfg.theme_chrome) applyThemeChrome(state.cfg.theme_chrome);
    // Live Economy sync
    if (window.__cereEconomy && state.cfg.economy) {{
      window.__cereEconomy.currencyName = state.cfg.economy.currency_name || 'Gold';
      window.__cereEconomy.buyMultiplier = Number(state.cfg.economy.buy_multiplier || 1.0);
      window.__cereEconomy.sellMultiplier = Number(state.cfg.economy.sell_multiplier || 0.65);
    }}
    // Live Atmosphere hook if renderer exposes it
    if (typeof window.__cereApplyStudioAtmosphere === 'function' && state.cfg.atmosphere_and_audio) {{
      try {{ window.__cereApplyStudioAtmosphere(state.cfg.atmosphere_and_audio); }} catch(_) {{}}
    }}
    window.__cereWorldStudioConfig = state.cfg;
  }}

  async function loadConfig() {{
    try {{
      const r = await fetch('/v1/worlds/' + encodeURIComponent(state.worldId) + '/studio-config');
      if (r.ok) {{
        const d = await r.json();
        state.cfg = d.config || d;
        applyLiveWorldPreview();
        if (state.open) renderTab();
        return state.cfg;
      }}
    }} catch(_) {{}}
    return state.cfg;
  }}

  async function saveConfig() {{
    if (!state.cfg) return {{ ok: false, error: 'no_config' }};
    setStatus('Saving to server...', false);
    try {{
      const r = await fetch('/v1/worlds/' + encodeURIComponent(state.worldId) + '/studio-config', {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify(state.cfg),
      }});
      const d = await r.json();
      if (!r.ok || !d.ok) {{
        setStatus('Validation: ' + (d.errors ? d.errors.join('; ') : (d.error || 'failed')), true);
        return d;
      }}
      state.cfg = d.config;
      applyLiveWorldPreview();
      try {{ localStorage.setItem('cereworld_studio_' + state.worldId, JSON.stringify(state.cfg)); }} catch(_) {{}}
      setStatus('Saved & applied live (' + state.worldId + ')', false);
      renderTab();
      return d;
    }} catch(e) {{
      setStatus('Save error: ' + String(e), true);
      return {{ ok: false, error: String(e) }};
    }}
  }}

  async function resetDefaults() {{
    try {{
      const r = await fetch('/v1/worlds/' + encodeURIComponent(state.worldId) + '/studio-config', {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify({{ reset_defaults: true }}),
      }});
      const d = await r.json();
      if (d.ok && d.config) {{
        state.cfg = d.config;
        applyLiveWorldPreview();
        setStatus('Reset to ' + state.worldId + ' defaults', false);
        renderTab();
      }}
    }} catch(e) {{ setStatus('Reset failed', true); }}
  }}

  async function simulateLootbox(boxId) {{
    if (!state.cfg) return null;
    await saveConfig();
    try {{
      const r = await fetch('/v1/worlds/' + encodeURIComponent(state.worldId) + '/studio-config/test-lootbox', {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify({{ box_id: boxId || '', rolls: 10 }}),
      }});
      const d = await r.json();
      state.lastRoll = d;
      renderTab();
      setStatus('Simulated 10x roll (' + (d.pity_triggers || 0) + ' pity)', false);
      return d;
    }} catch(e) {{
      setStatus('Roll sim failed', true);
      return null;
    }}
  }}

  function renderTab() {{
    const body = document.getElementById('wcsBody');
    const head = document.getElementById('wcsTabHeading');
    const sub = document.getElementById('wcsWorldSubtitle');
    if (!body || !state.cfg) return;
    const labels = {{
      scene: 'Scene & 3D Transform',
      dialogue: 'NPCs & Dialogue Trees',
      missions: 'Missions & Quests',
      economy: 'Economy & Merchant Stores',
      lootboxes: 'Lootboxes & Drop Tables',
      rules: 'Mini-Games & World Rules',
      atmosphere: 'World Theme Chrome & Atmosphere',
    }};
    if (head) head.textContent = labels[state.tab] || 'World Studio';
    if (sub) sub.textContent = state.worldId + ' · ' + ((state.cfg.theme_chrome && state.cfg.theme_chrome.label) || 'Themed Chrome');
    document.querySelectorAll('#wcsRail button[data-wcs-tab]').forEach(b => {{
      b.classList.toggle('active', b.getAttribute('data-wcs-tab') === state.tab);
    }});

    if (state.tab === 'scene') {{
      body.innerHTML = `
        <div class="wcs-card">
          <div class="wcs-card-title"><span>3D Scene &amp; Gizmo Controls</span><span class="wcs-pill">UEFN Flow</span></div>
          <div style="font-size:11px;color:var(--cw-muted)">Use the docked 3D transform gizmo &amp; outliner to move, rotate, scale, or repaint live objects directly in the viewport.</div>
          <div class="wcs-row" style="margin-top:4px;">
            <button type="button" class="wcs-btn primary" onclick="window.toggleEditMode && window.toggleEditMode()">Toggle 3D Gizmo [Tab]</button>
            <button type="button" class="wcs-btn" onclick="window.toggleSpawnCatalog && window.toggleSpawnCatalog(true)">+ Spawn 3D Prop</button>
          </div>
          <div class="wcs-row">
            <button type="button" class="wcs-btn" onclick="window.toggleThemeCatalog && window.toggleThemeCatalog(true)">Theme Asset Catalog</button>
            <button type="button" class="wcs-btn" onclick="window.toggleNpcForgeModal && window.toggleNpcForgeModal(true)">NPC Cast Forge</button>
          </div>
        </div>`;
      return;
    }}

    if (state.tab === 'dialogue') {{
      const list = state.cfg.dialogue || [];
      let html = list.map((n, i) => `
        <div class="wcs-card">
          <div class="wcs-card-title">
            <span>${{escHtml(n.name || 'NPC')}}</span>
            <button type="button" class="wcs-btn" style="padding:2px 6px;font-size:10px" onclick="window.__cereWorldStudio._delItem('dialogue',${{i}})">Del</button>
          </div>
          <div class="wcs-row">
            <div class="wcs-field"><label>Name</label><input value="${{escHtml(n.name)}}" onchange="window.__cereWorldStudio._setPath('dialogue.${{i}}.name',this.value)"/></div>
            <div class="wcs-field"><label>Voice Emotion</label>
              <select onchange="window.__cereWorldStudio._setPath('dialogue.${{i}}.voice_emotion',this.value)">
                ${{['warm_mystical','calm_serene','friendly_confident','energetic_hype','cool_tactical','somber_intense','mysterious','menacing_boss'].map(em => `<option value="${{em}}" ${{n.voice_emotion===em?'selected':''}}>${{em}}</option>`).join('')}}
              </select>
            </div>
          </div>
          <div class="wcs-field"><label>Greeting Line</label><textarea onchange="window.__cereWorldStudio._setPath('dialogue.${{i}}.greeting',this.value)">${{escHtml(n.greeting)}}</textarea></div>
          <div class="wcs-field"><label>First Player Choice</label><input value="${{escHtml((n.branches&&n.branches[0]&&n.branches[0].choice)||'')}}" onchange="window.__cereWorldStudio._setBranch(${{i}},0,'choice',this.value)"/></div>
          <div class="wcs-field"><label>NPC Branch Reply</label><input value="${{escHtml((n.branches&&n.branches[0]&&n.branches[0].reply)||'')}}" onchange="window.__cereWorldStudio._setBranch(${{i}},0,'reply',this.value)"/></div>
        </div>`).join('');
      html += `<button type="button" class="wcs-btn accent2" onclick="window.__cereWorldStudio._addDialogue()">+ Add NPC Dialogue</button>`;
      body.innerHTML = html;
      return;
    }}

    if (state.tab === 'missions') {{
      const list = state.cfg.missions || [];
      let html = list.map((m, i) => `
        <div class="wcs-card">
          <div class="wcs-card-title">
            <span>${{escHtml(m.title || 'Mission')}}</span>
            <label style="font-size:10px;display:flex;align-items:center;gap:4px;"><input type="checkbox" ${{m.enabled?'checked':''}} onchange="window.__cereWorldStudio._setPath('missions.${{i}}.enabled',this.checked)"/>Active</label>
          </div>
          <div class="wcs-field"><label>Title</label><input value="${{escHtml(m.title)}}" onchange="window.__cereWorldStudio._setPath('missions.${{i}}.title',this.value)"/></div>
          <div class="wcs-field"><label>Objective</label><textarea onchange="window.__cereWorldStudio._setPath('missions.${{i}}.objective',this.value)">${{escHtml(m.objective)}}</textarea></div>
          <div class="wcs-row">
            <div class="wcs-field"><label>Trigger</label>
              <select onchange="window.__cereWorldStudio._setPath('missions.${{i}}.trigger_type',this.value)">
                ${{['on_defeat_boss','on_enter_zone','on_interact_npc','on_finish_lap','on_loot_pickup'].map(tr => `<option value="${{tr}}" ${{m.trigger_type===tr?'selected':''}}>${{tr}}</option>`).join('')}}
              </select>
            </div>
            <div class="wcs-field"><label>Target Count</label><input type="number" min="1" value="${{Number(m.target_count||1)}}" onchange="window.__cereWorldStudio._setPath('missions.${{i}}.target_count',Number(this.value))"/></div>
          </div>
          <div class="wcs-row3">
            <div class="wcs-field"><label>XP</label><input type="number" min="0" value="${{Number(m.reward_xp||0)}}" onchange="window.__cereWorldStudio._setPath('missions.${{i}}.reward_xp',Number(this.value))"/></div>
            <div class="wcs-field"><label>Gold</label><input type="number" min="0" value="${{Number(m.reward_gold||0)}}" onchange="window.__cereWorldStudio._setPath('missions.${{i}}.reward_gold',Number(this.value))"/></div>
            <div class="wcs-field"><label>Reward Item</label><input value="${{escHtml(m.reward_item||'')}}" onchange="window.__cereWorldStudio._setPath('missions.${{i}}.reward_item',this.value)"/></div>
          </div>
        </div>`).join('');
      html += `<button type="button" class="wcs-btn accent2" onclick="window.__cereWorldStudio._addMission()">+ Add Mission / Quest</button>`;
      body.innerHTML = html;
      return;
    }}

    if (state.tab === 'economy') {{
      const ec = state.cfg.economy || {{}};
      const items = ec.store_items || [];
      let html = `
        <div class="wcs-card">
          <div class="wcs-card-title"><span>World Economy Controls</span><span class="wcs-pill">Anti-Inflation</span></div>
          <div class="wcs-row">
            <div class="wcs-field"><label>Currency Name</label><input value="${{escHtml(ec.currency_name||'Gold')}}" onchange="window.__cereWorldStudio._setPath('economy.currency_name',this.value)"/></div>
            <div class="wcs-field"><label>Starting Balance</label><input type="number" min="0" value="${{Number(ec.starting_gold||500)}}" onchange="window.__cereWorldStudio._setPath('economy.starting_gold',Number(this.value))"/></div>
          </div>
          <div class="wcs-row3">
            <div class="wcs-field"><label>Buy Mult</label><input type="number" step="0.05" min="0.1" value="${{Number(ec.buy_multiplier||1)}}" onchange="window.__cereWorldStudio._setPath('economy.buy_multiplier',Number(this.value))"/></div>
            <div class="wcs-field"><label>Sell Mult</label><input type="number" step="0.05" min="0.1" value="${{Number(ec.sell_multiplier||0.65)}}" onchange="window.__cereWorldStudio._setPath('economy.sell_multiplier',Number(this.value))"/></div>
            <div class="wcs-field"><label>Daily Cap</label><input type="number" min="0" value="${{Number(ec.daily_earn_cap||5000)}}" onchange="window.__cereWorldStudio._setPath('economy.daily_earn_cap',Number(this.value))"/></div>
          </div>
        </div>`;
      html += items.map((it, i) => `
        <div class="wcs-card">
          <div class="wcs-card-title"><span>Store Item #${{i+1}}</span><button type="button" class="wcs-btn" style="padding:2px 6px;font-size:10px" onclick="window.__cereWorldStudio._delStoreItem(${{i}})">Del</button></div>
          <div class="wcs-row">
            <div class="wcs-field"><label>Item Name</label><input value="${{escHtml(it.name)}}" onchange="window.__cereWorldStudio._setPath('economy.store_items.${{i}}.name',this.value)"/></div>
            <div class="wcs-field"><label>Category</label><input value="${{escHtml(it.category)}}" onchange="window.__cereWorldStudio._setPath('economy.store_items.${{i}}.category',this.value)"/></div>
          </div>
          <div class="wcs-row3">
            <div class="wcs-field"><label>Price</label><input type="number" min="0" value="${{Number(it.price||0)}}" onchange="window.__cereWorldStudio._setPath('economy.store_items.${{i}}.price',Number(this.value))"/></div>
            <div class="wcs-field"><label>Rarity</label><input value="${{escHtml(it.rarity||'rare')}}" onchange="window.__cereWorldStudio._setPath('economy.store_items.${{i}}.rarity',this.value)"/></div>
            <div class="wcs-field"><label>Stock</label><input type="number" min="0" value="${{Number(it.stock||10)}}" onchange="window.__cereWorldStudio._setPath('economy.store_items.${{i}}.stock',Number(this.value))"/></div>
          </div>
        </div>`).join('');
      html += `<button type="button" class="wcs-btn accent2" onclick="window.__cereWorldStudio._addStoreItem()">+ Add Store Item</button>`;
      body.innerHTML = html;
      return;
    }}

    if (state.tab === 'lootboxes') {{
      const boxes = state.cfg.lootboxes || [];
      let html = boxes.map((b, i) => {{
        const rw = b.rarity_weights || {{}};
        const sum = ['common','rare','epic','legendary','mythic'].reduce((a,k) => a + Number(rw[k]||0), 0);
        const sumOk = Math.abs(sum - 100) <= 0.05;
        return `
        <div class="wcs-card">
          <div class="wcs-card-title">
            <span>${{escHtml(b.name||'Lootbox')}}</span>
            <span class="wcs-pill ${{sumOk?'':'err'}}">Sum: ${{sum.toFixed(1)}}%</span>
          </div>
          <div class="wcs-row">
            <div class="wcs-field"><label>Box Name</label><input value="${{escHtml(b.name)}}" onchange="window.__cereWorldStudio._setPath('lootboxes.${{i}}.name',this.value)"/></div>
            <div class="wcs-field"><label>Featured Drop</label><input value="${{escHtml(b.featured_reward||'')}}" onchange="window.__cereWorldStudio._setPath('lootboxes.${{i}}.featured_reward',this.value)"/></div>
          </div>
          <div class="wcs-row">
            <div class="wcs-field"><label>Cost</label><input type="number" min="0" value="${{Number(b.cost_gold||100)}}" onchange="window.__cereWorldStudio._setPath('lootboxes.${{i}}.cost_gold',Number(this.value))"/></div>
            <div class="wcs-field"><label>Pity Threshold (Rolls)</label><input type="number" min="1" value="${{Number(b.pity_threshold||8)}}" onchange="window.__cereWorldStudio._setPath('lootboxes.${{i}}.pity_threshold',Number(this.value))"/></div>
          </div>
          <div class="wcs-row3">
            ${{['common','rare','epic','legendary','mythic'].map(t => `
              <div class="wcs-field"><label>${{t}} %</label><input type="number" step="0.5" min="0" max="100" value="${{Number(rw[t]||0)}}" onchange="window.__cereWorldStudio._setPath('lootboxes.${{i}}.rarity_weights.${{t}}',Number(this.value));window.__cereWorldStudio.renderTab()"/></div>
            `).join('')}}
          </div>
          <button type="button" class="wcs-btn accent2" onclick="window.__cereWorldStudio.simulateLootbox('${{escHtml(b.box_id)}}')">Test 10x Roll Simulation</button>
        </div>`;
      }}).join('');
      if (state.lastRoll && state.lastRoll.ok) {{
        const c = state.lastRoll.rarity_counts || {{}};
        html += `<div class="wcs-card"><div class="wcs-card-title"><span>Last 10x Simulation</span><span class="wcs-pill">Pity: ${{state.lastRoll.pity_triggers}}</span></div>
          <div style="font-size:11px;color:var(--cw-muted)">Common: ${{c.common||0}} · Rare: ${{c.rare||0}} · Epic: ${{c.epic||0}} · Legendary: ${{c.legendary||0}} · Mythic: ${{c.mythic||0}}</div>
        </div>`;
      }}
      body.innerHTML = html;
      return;
    }}

    if (state.tab === 'rules') {{
      const mr = state.cfg.minigames_and_rules || {{}};
      body.innerHTML = `
        <div class="wcs-card">
          <div class="wcs-card-title"><span>World Physics &amp; Combat Scales</span></div>
          <div class="wcs-row3">
            <div class="wcs-field"><label>Gravity</label><input type="number" step="0.1" min="0.2" max="3" value="${{Number(mr.gravity_scale||1)}}" onchange="window.__cereWorldStudio._setPath('minigames_and_rules.gravity_scale',Number(this.value))"/></div>
            <div class="wcs-field"><label>Move Spd</label><input type="number" step="0.1" min="0.3" max="3" value="${{Number(mr.move_speed_scale||1)}}" onchange="window.__cereWorldStudio._setPath('minigames_and_rules.move_speed_scale',Number(this.value))"/></div>
            <div class="wcs-field"><label>Boss HP</label><input type="number" step="0.1" min="0.2" max="5" value="${{Number(mr.boss_hp_scale||1)}}" onchange="window.__cereWorldStudio._setPath('minigames_and_rules.boss_hp_scale',Number(this.value))"/></div>
          </div>
          <label style="font-size:11px;display:flex;align-items:center;gap:6px;"><input type="checkbox" ${{mr.pvp_enabled?'checked':''}} onchange="window.__cereWorldStudio._setPath('minigames_and_rules.pvp_enabled',this.checked)"/>Enable Arena PvP Duels</label>
        </div>
        <div class="wcs-card">
          <div class="wcs-card-title"><span>Tavern &amp; Plaza Mini-Games</span></div>
          ${{['chess','checkers','poker','slots'].map(g => {{
            const mg = mr[g] || {{enabled:true, min_stake:25, max_stake:250}};
            return `<div class="wcs-row3">
              <label style="font-size:11px;font-weight:700;text-transform:capitalize;"><input type="checkbox" ${{mg.enabled?'checked':''}} onchange="window.__cereWorldStudio._setPath('minigames_and_rules.${{g}}.enabled',this.checked)"/> ${{g}}</label>
              <div class="wcs-field"><label>Min Stake</label><input type="number" min="0" value="${{Number(mg.min_stake||10)}}" onchange="window.__cereWorldStudio._setPath('minigames_and_rules.${{g}}.min_stake',Number(this.value))"/></div>
              <div class="wcs-field"><label>Max Stake</label><input type="number" min="0" value="${{Number(mg.max_stake||250)}}" onchange="window.__cereWorldStudio._setPath('minigames_and_rules.${{g}}.max_stake',Number(this.value))"/></div>
            </div>`;
          }}).join('')}}
        </div>
        <div class="wcs-row">
          <button type="button" class="wcs-btn" onclick="window.toggleProgressionModal && window.toggleProgressionModal(true)">XP &amp; Level Curves</button>
          <button type="button" class="wcs-btn" onclick="window.toggleCreatorRulesModal && window.toggleCreatorRulesModal(true)">Trigger Rules (When X&rarr;Y)</button>
        </div>`;
      return;
    }}

    if (state.tab === 'atmosphere') {{
      const at = state.cfg.atmosphere_and_audio || {{}};
      const curTheme = (state.cfg.theme_chrome && state.cfg.theme_chrome.world_id) || state.worldId;
      body.innerHTML = `
        <div class="wcs-card">
          <div class="wcs-card-title"><span>World-Adaptive UI Chrome Theme</span><span class="wcs-pill">WCAG AA+</span></div>
          <div class="wcs-theme-grid">
            ${{Object.values(THEMES).map(t => `
              <button type="button" class="wcs-theme-chip ${{curTheme===t.world_id?'active':''}}" onclick="window.__cereWorldStudio.selectTheme('${{t.world_id}}')">
                <span class="wcs-dot" style="background:${{t.accent}};box-shadow:0 0 0 2px ${{t.surface}}"></span>
                <span>${{escHtml(t.label)}}</span>
              </button>
            `).join('')}}
          </div>
        </div>
        <div class="wcs-card">
          <div class="wcs-card-title"><span>Lighting, Fog &amp; Post-FX</span></div>
          <div class="wcs-row">
            <div class="wcs-field"><label>Sun Intensity (${{Number(at.sun_intensity||2).toFixed(2)}})</label><input type="range" min="0.4" max="4.5" step="0.05" value="${{Number(at.sun_intensity||2)}}" oninput="window.__cereWorldStudio._setPath('atmosphere_and_audio.sun_intensity',Number(this.value));window.__cereWorldStudio.renderTab()"/></div>
            <div class="wcs-field"><label>Exposure (${{Number(at.exposure||1.1).toFixed(2)}})</label><input type="range" min="0.5" max="2.0" step="0.02" value="${{Number(at.exposure||1.1)}}" oninput="window.__cereWorldStudio._setPath('atmosphere_and_audio.exposure',Number(this.value));window.__cereWorldStudio.renderTab()"/></div>
          </div>
          <div class="wcs-row">
            <div class="wcs-field"><label>Fog Density (${{Number(at.fog_density||0.01).toFixed(4)}})</label><input type="range" min="0" max="0.04" step="0.0005" value="${{Number(at.fog_density||0.01)}}" oninput="window.__cereWorldStudio._setPath('atmosphere_and_audio.fog_density',Number(this.value));window.__cereWorldStudio.renderTab()"/></div>
            <div class="wcs-field"><label>Bloom (${{Number(at.bloom_strength||0.28).toFixed(2)}})</label><input type="range" min="0" max="0.9" step="0.02" value="${{Number(at.bloom_strength||0.28)}}" oninput="window.__cereWorldStudio._setPath('atmosphere_and_audio.bloom_strength',Number(this.value));window.__cereWorldStudio.renderTab()"/></div>
          </div>
        </div>
        <div class="wcs-card">
          <div class="wcs-card-title"><span>Soundtrack &amp; Audio Mix</span></div>
          <div class="wcs-field"><label>BGM Genre Profile</label>
            <select onchange="window.__cereWorldStudio._setPath('atmosphere_and_audio.bgm_genre',this.value)">
              ${{['high_fantasy_rpg','cozy_ghibli_zen','arcade_motorsport','boss_dark_rpg','scifi_cyberpunk','horror_dungeon','town_bazaar_tavern','arcade_minigame'].map(g => `<option value="${{g}}" ${{at.bgm_genre===g?'selected':''}}>${{g}}</option>`).join('')}}
            </select>
          </div>
          <div class="wcs-row">
            <div class="wcs-field"><label>BGM Vol (${{Math.round(Number(at.bgm_volume||0.72)*100)}}%)</label><input type="range" min="0" max="1" step="0.02" value="${{Number(at.bgm_volume||0.72)}}" oninput="window.__cereWorldStudio._setPath('atmosphere_and_audio.bgm_volume',Number(this.value));window.__cereWorldStudio.renderTab()"/></div>
            <div class="wcs-field"><label>SFX Vol (${{Math.round(Number(at.sfx_volume||0.85)*100)}}%)</label><input type="range" min="0" max="1" step="0.02" value="${{Number(at.sfx_volume||0.85)}}" oninput="window.__cereWorldStudio._setPath('atmosphere_and_audio.sfx_volume',Number(this.value));window.__cereWorldStudio.renderTab()"/></div>
          </div>
        </div>`;
    }}
  }}

  function setPath(path, val) {{
    if (!state.cfg) return;
    const parts = path.split('.');
    let cur = state.cfg;
    for (let i = 0; i < parts.length - 1; i++) {{
      const k = /^\\d+$/.test(parts[i]) ? Number(parts[i]) : parts[i];
      if (cur[k] == null) cur[k] = {{}};
      cur = cur[k];
    }}
    const last = /^\\d+$/.test(parts[parts.length - 1]) ? Number(parts[parts.length - 1]) : parts[parts.length - 1];
    cur[last] = val;
    applyLiveWorldPreview();
  }}

  window.__cereWorldStudio = {{
    open(tab) {{
      if (tab) state.tab = tab;
      state.open = true;
      const el = document.getElementById('worldConfigStudio');
      if (el) el.classList.add('open');
      const btn = document.getElementById('btnWorldStudio');
      if (btn) btn.classList.add('active');
      if (!state.cfg) loadConfig().then(renderTab);
      else renderTab();
    }},
    close() {{
      state.open = false;
      const el = document.getElementById('worldConfigStudio');
      if (el) el.classList.remove('open');
      const btn = document.getElementById('btnWorldStudio');
      if (btn) btn.classList.remove('active');
    }},
    toggle(tab) {{ state.open ? this.close() : this.open(tab); }},
    setTab(t) {{ state.tab = t; renderTab(); }},
    renderTab,
    toggleUndock() {{
      const ins = document.getElementById('wcsInspector');
      const btn = document.getElementById('wcsUndockBtn');
      if (!ins) return;
      const u = ins.classList.toggle('undocked');
      if (btn) btn.textContent = u ? 'Redock' : 'Dock';
    }},
    selectTheme(tid) {{
      if (!state.cfg || !THEMES[tid]) return;
      state.cfg.theme_chrome = Object.assign({{}}, THEMES[tid]);
      applyThemeChrome(state.cfg.theme_chrome);
      renderTab();
      setStatus('Theme preview: ' + THEMES[tid].label, false);
    }},
    applyTheme: applyThemeChrome,
    getConfig: () => state.cfg,
    loadConfig,
    saveConfig,
    resetDefaults,
    simulateLootbox,
    exportJson() {{
      if (!state.cfg) return;
      const blob = new Blob([JSON.stringify(state.cfg, null, 2)], {{ type: 'application/json' }});
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = state.worldId + '_studio_config.json';
      a.click();
      setStatus('Exported ' + state.worldId + '_studio_config.json', false);
    }},
    _setPath: setPath,
    _setBranch(ni, bi, field, val) {{
      if (!state.cfg || !state.cfg.dialogue || !state.cfg.dialogue[ni]) return;
      if (!Array.isArray(state.cfg.dialogue[ni].branches)) state.cfg.dialogue[ni].branches = [{{choice:'',reply:'',quest_hook:''}}];
      if (!state.cfg.dialogue[ni].branches[bi]) state.cfg.dialogue[ni].branches[bi] = {{choice:'',reply:'',quest_hook:''}};
      state.cfg.dialogue[ni].branches[bi][field] = val;
    }},
    _addDialogue() {{
      state.cfg.dialogue = state.cfg.dialogue || [];
      state.cfg.dialogue.push({{ npc_id: 'npc_' + Date.now(), name: 'New NPC', role: 'Guide', voice_emotion: 'friendly_confident', greeting: 'Greetings, traveler!', branches: [{{choice:'Hello!', reply:'Good to meet you.', quest_hook:''}}] }});
      renderTab();
    }},
    _addMission() {{
      state.cfg.missions = state.cfg.missions || [];
      state.cfg.missions.push({{ mission_id: 'm_' + Date.now(), title: 'New World Mission', objective: 'Explore the frontier landmarks.', trigger_type: 'on_enter_zone', target_count: 1, reward_xp: 250, reward_gold: 100, reward_item: 'Frontier Emblem', enabled: true }});
      renderTab();
    }},
    _addStoreItem() {{
      state.cfg.economy.store_items = state.cfg.economy.store_items || [];
      state.cfg.economy.store_items.push({{ item_id: 'item_' + Date.now(), name: 'Custom Gear', category: 'outfit', price: 120, rarity: 'rare', stock: 10 }});
      renderTab();
    }},
    _delStoreItem(idx) {{
      if (state.cfg && state.cfg.economy && Array.isArray(state.cfg.economy.store_items)) {{
        state.cfg.economy.store_items.splice(idx, 1);
        renderTab();
      }}
    }},
    _delItem(listKey, idx) {{
      if (state.cfg && Array.isArray(state.cfg[listKey])) {{
        state.cfg[listKey].splice(idx, 1);
        renderTab();
      }}
    }},
  }};

  // Auto-apply world-adaptive chrome on page boot & fetch saved studio config
  applyThemeChrome(state.worldId);
  loadConfig();
  window.addEventListener('keydown', (e) => {{
    if (e.key === 'Escape' && state.open) window.__cereWorldStudio.close();
  }});
}})();
"""


def run_self_test() -> dict[str, Any]:
    """Pure-CPU zero-network deterministic self-test (WrongAcc == 0)."""
    import concurrent.futures

    checks: dict[str, bool] = {}

    # 1. Safety guard blocks GPU-1 and frozen baselines
    refused = False
    try:
        assert_safe_target("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json", "test")
    except PermissionError:
        refused = True
    checks["safety_guard_ok"] = refused

    # 2. All 6 world themes satisfy >= 4.5:1 WCAG contrast for text on surface & bg
    wcag_ok = len(WORLD_THEME_CHROME) == 6
    for wid, t in WORLD_THEME_CHROME.items():
        if wcag_contrast_ratio(t["text"], t["surface"]) < 4.5 or wcag_contrast_ratio(t["text"], t["bg"]) < 4.5:
            wcag_ok = False
    checks["all_6_themes_wcag_aa_ok"] = wcag_ok

    # 3. Validation rejects bad lootbox sum (!= 100%) and accepts valid default
    valid_cfg = _default_studio_config_for_world("neon_harbor")
    bad_cfg = copy.deepcopy(valid_cfg)
    bad_cfg["lootboxes"][0]["rarity_weights"]["common"] = 90.0
    checks["validation_lootbox_100_ok"] = (
        validate_studio_config(valid_cfg)["ok"] is True
        and validate_studio_config(bad_cfg)["ok"] is False
    )

    # 4. Thread-safe concurrent store updates + reload + pity-enforced lootbox roll
    with tempfile.TemporaryDirectory(prefix="cw_studio_cfg_test_") as td:
        sp = Path(td) / "world_studio_configs.json"
        store = WorldStudioConfigStore(sp)
        with concurrent.futures.ThreadPoolExecutor(4) as ex:
            futs = [
                ex.submit(
                    store.update_config,
                    wid,
                    {"economy": {"starting_gold": 750 + idx}},
                )
                for idx, wid in enumerate(("aethergate_frontier", "zen_sanctuary", "sunset_speedway", "neon_harbor"))
            ]
            res_list = [f.result() for f in futs]
        reloaded = WorldStudioConfigStore(sp)
        sim = reloaded.simulate_lootbox_roll("aethergate_frontier", rolls=12, seed=42)
        checks["concurrent_store_and_lootbox_sim_ok"] = bool(
            all(r.get("ok") for r in res_list)
            and reloaded.get_config("zen_sanctuary")["economy"]["starting_gold"] == 751
            and sim.get("ok")
            and len(sim.get("drops") or []) == 12
            and sum((sim.get("rarity_counts") or {}).values()) == 12
        )

    # 5. CSS / HTML / JS renderers produce non-empty themed studio markup
    css, html, js = render_world_studio_css(), render_world_studio_html(), render_world_studio_js()
    checks["renderers_ok"] = bool(
        'data-world-theme="neon_harbor"' in css
        and 'id="worldConfigStudio"' in html
        and "window.__cereWorldStudio" in js
    )

    wrong = sum(1 for v in checks.values() if not v)
    return {
        "schema": f"{SCHEMA}.selftest",
        "self_test_pass": wrong == 0,
        "WrongAcc": wrong,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld World Config Studio Store & UI Generator")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
