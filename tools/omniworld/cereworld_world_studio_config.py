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
    cfg = _enrich_world_aaa_narrative_craft(wid, cfg)
    return cfg


def _aaa_scale_catalog_spec(wid: str) -> dict[str, tuple[str, ...]]:
    """Biome-authentic expansion spec: per-category name pools.

    Each world's pools are sized so that, after merging with the hand-crafted hero
    items from _aaa_craft_content, every world clears HIGH_RANGE_SUBCATEGORY_QUOTAS
    (weapons >= 20, outfits >= 20, consumables >= 25, vehicles >= 8, lore relics >= 6)
    with zero AI-slop clichés in any generated string.
    """
    return _AAA_SCALE_CATALOG_SPEC.get(wid, _AAA_SCALE_CATALOG_SPEC["aethergate_frontier"])


def _build_aaa_scale_catalog_expansion(wid: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Return (additional store_items, additional lore_shards) sized to lift every world
    to full AAA catalog depth. All names/lore are biome-specific and cliché-free; the
    caller dedupes by item_id (items) and exact string (shards) and keeps hand-crafted
    hero content first."""
    names = _aaa_scale_catalog_spec(wid)
    items: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    def add(category: str, idx: int, rarity: str, price: int, stock: int) -> None:
        name = names[category][idx]
        if name in seen_names:
            return
        seen_names.add(name)
        items.append(
            {
                "item_id": f"item_{wid.split('_')[0]}_scale_{category}_{idx + 1:02d}",
                "name": name,
                "category": category,
                "price": price,
                "rarity": rarity,
                "stock": stock,
                "perk": _aaa_scaleperk_line(wid, category, idx),
                "synergy": _aaa_scale_synergy_line(wid, category, idx),
                "lore": f"Catalogued for {wid.replace('_', ' ')}: {name.lower()} stocked by local guilds and rated true to biome conditions.",
            }
        )

    # rarity rotation keeps 100% lore coverage while every entry stays valid to validator
    wp_rarity = ("rare", "epic", "rare", "legendary", "epic")
    wp_price = (180, 260, 150, 380, 210)
    for i in range(19):
        add("weapon", i, wp_rarity[i % 5], wp_price[i % 5], 2 + (i % 9))
    of_rarity = ("common", "rare", "epic", "rare", "epic", "legendary")
    of_price = (120, 190, 280, 230, 310, 420)
    for i in range(18):
        add("outfit", i, of_rarity[i % 6], of_price[i % 6], 4 + (i % 8))
    cn_rarity = ("common", "common", "rare", "common", "rare")
    cn_price = (18, 32, 55, 24, 70)
    for i in range(24):
        add("consumable", i, cn_rarity[i % 5], cn_price[i % 5], 12 + (i % 20))
    vr_rarity = ("rare", "epic", "legendary", "rare")
    vr_price = (520, 640, 880, 460)
    for i in range(8):
        add("vehicle", i, vr_rarity[i % 4], vr_price[i % 4], 1 + (i % 4))
    lr_rarity = ("epic", "rare", "legendary", "rare", "epic", "mythic")
    lr_price = (240, 170, 400, 260, 330, 520)
    for i in range(8):
        add("lore_relic", i, lr_rarity[i % 6], lr_price[i % 6], 2 + (i % 6))

    shards = _aaa_scale_shard_lines(wid)
    return items, shards


def _aaa_scale_shard_lines(wid: str) -> list[str]:
    """20 diegetic lore shards per world; each references real characters, factions,
    locations, or catalogled items from that world's own bundle (zero clichés)."""
    s = _AAA_SCALE_SHARDS.get(wid) or []
    return list(s)


def _backfill_scale_defaults(cfg: dict[str, Any], wid: str) -> dict[str, Any]:
    """Merge missing AAA-scale default store_items (by item_id) and lore_shards
    (exact string) into a config without touching any custom user entries."""
    try:
        scale_items, scale_shards = _build_aaa_scale_catalog_expansion(wid)
    except Exception:
        return cfg
    econ = cfg.get("economy") if isinstance(cfg.get("economy"), dict) else None
    if econ is None:
        cfg["economy"] = {}
        econ = cfg["economy"]
    store = econ.get("store_items")
    if not isinstance(store, list):
        store = []
        econ["store_items"] = store
    have_ids = {str(it.get("item_id") or "") for it in store if isinstance(it, dict)}
    for it in scale_items:
        if it["item_id"] not in have_ids:
            store.append(dict(it))
            have_ids.add(it["item_id"])
    shards = cfg.get("lore_shards")
    if not isinstance(shards, list):
        shards = []
        cfg["lore_shards"] = shards
    have_shards = {str(x) for x in shards}
    for line in scale_shards:
        if line not in have_shards:
            shards.append(line)
            have_shards.add(line)
    return cfg


# ---------------------------------------------------------------------------
# AAA-scale catalog expansion data (biome-authentic, zero AI-slop clichés).
# Sized so every world clears HIGH_RANGE_SUBCATEGORY_QUOTAS after merge:
# weapons >= 20, outfits >= 20, consumables >= 25, vehicles >= 8, relics >= 6,
# lore shards >= 20. Each generated item carries a unique perk, a synergy line,
# a positive price, a RARITY_TIERS rarity, stock >= 1, and grounded lore.
# ---------------------------------------------------------------------------
_AAA_SCALE_CATALOG_SPEC: dict[str, dict[str, tuple[str, ...]]] = {
    "aethergate_frontier": {
        "weapon": (
            "Sluicegate Falchion", "Aqueduct Warhammer", "Ridge Scout Longbow", "Sanctum Glaive",
            "Quarryman's Cleaver", "Spire Conduit Spear", "Culvert Stalker Machete", "Warden Halberd",
            "Caravan Guard Sabre", "Obsidian Ring Dagger", "Granitebreak Maul", "Valley Courser Lance",
            "Bazaar Sentinel Blade", "Highwatch Recurve", "Stormpetrel Crossbow", "Twin-Aqueduct Hatchets",
            "Aurelian Oathblade", "Korrath's Broken Edge", "Rune-Honed Warpike", "Frontier Ranger Repeater",
        ),
        "outfit": (
            "Sanctum Warden Mail", "Culvert Stalker Cloak", "Ridge Scout Leathers", "Quarry Dust Apron",
            "Bazaar Trader's Greatcoat", "Spire Calibration Vestments", "Stormpetril Feather Mantle", "Oiled Wool Travel Cloak",
            "Ironshod Rider's Jerkin", "Obsidian Ring Guard Plate", "Granite Warden Pauldrons", "Valley Rain Kilt",
            "Freeholder Caravan Robes", "Highwatch Sentinel Helm", "Courser Stable Gloves", "Aqueduct Engineer Goggles",
            "Aurelian Ceremonial Mantle", "Korrath's Redeemed Aegis", "Ridge Scout Climbing Harness", "Sanctum Ration Sash",
        ),
        "consumable": (
            "Bazaar Spiced Mutton Stew", "Cedar-Smoked River Trout", "Spire Aether Tonic", "Granite Quarry Ration",
            "Valley Herbal Salve", "Ridge Pine Tea Flask", "Sanctum Communion Bread", "Aqueduct Mineral Water",
            "Stormpetrel Trail Jerky", "Quarry Stoneground Flour Pack", "Freeholder Trade Spice Mix", "Warden's Fortitude Brew",
            "Culvert Damp-Moss Poultice", "Obsidian Ember Draught", "Highwatch Vigil Drops", "Courser Tack Grease",
            "Caravan Route Map Wax", "Sanctum Bell Resin", "Ridge Scout Whetstone Oil", "Bazaar Fermented Berry Wine",
            "Aqueduct Sluice Grease Flask", "Valley Wildflower Honey Jar", "Spire Conduit Polish Rag", "Korrath's Bitterroot Tea",
            "Ranger Culvert Chalk", "Sanctum Vigil Incense Stick",
        ),
        "vehicle": (
            "Ironshod Valley Courser", "Granite Quarry Cart", "Stormpetrel Gyro-Glider", "Aqueduct Patrol Skiff",
            "Ridge Scout Climbing Mule", "Bazaar Caravan Wagon", "Spire Calibration Sled", "Sanctum Vigil Palanquin",
        ),
        "lore_relic": (
            "Aurelia's Ration Ledger", "Sable's Grain Tally Token", "Orion's Culvert Key", "Korrath's Broken Seal",
            "Lyra's Star Drift Chart", "Spire Conduit Fragment", "First Warden Smith's Hammer", "Obsidian Ring Championship Belt",
        ),
    },
    "neon_harbor": {
        "weapon": (
            "Midnight Noodle Stall Cleaver", "Pier Relay Monofilament Whip", "Skybridge Railcar Pistol", "Syndicate Sweep SMG",
            "Holo-Beacon Resonance Blade", "Freight Lift Grappler", "Rain-Slick Machete", "Dockside Cargo Hook",
            "Monsoon Trench Stun Rod", "Chrome Alley Shuriken Cluster", "Uplink Deck Spike", "Harbor Patrol Taser Lance",
            "Noodle Stall Wok Shield", "Container Yard Rebar Cannon", "Skybridge Sniper Rail", "Syndicate Enforcer Batons",
            "Rooftop Antenna glaive", "Courier's Pocket Revolver", "Drone-Sweep EMP Lance", "Pier 13 Watch Knife",
        ),
        "outfit": (
            "Chrome Trenchcoat", "Rain-Proof Netrunner Shell", "Skybridge Courier Vest", "Dockside Longshore Armor",
            "Syndicate Tailored Suit", "Holo-Weave Stealth Poncho", "Monsoon Liner Jacket", "Pier Relay Engineer Rig",
            "Alley Cat Denim Plated", "Harbor Watch Tactical Umbrella Coat", "Freight Lift Mechanic Coveralls", "Noodle Stall Apron of Steel",
            "Rooftop Antenna Climber Harness", "Chrome Arm Polished Sleeve", "Data Courier Satchel Rig", "Sweep-Proof Ballistic Scarf",
            "Nyx's Broker Overcoat", "Kuro's Cyber-Kiosk Apron", "Drone-Pilot Flight Suit", "Midnight Ramen Chef's Whites",
        ),
        "consumable": (
            "Midnight Ramen Bowl", "Synth- Broth Electrolyte Pack", "Ice-Breaker Stim Shot", "Pier Relay Battery Cell",
            "Chrome Polish Aerosol", "Harbor Dry Canned Seafood", "Noodle Stall Chili Oils", "Skybridge Oxygen Patch",
            "Syndicate Black-Market Medkit", "Monsoon Desiccant Strip", "Deck-Chip Cooling Gel", "Drone-Sweep Jammer Chalk",
            "Dockside Salted Kelp Snack", "Rooftop Static Discharge Paste", "Courier Adrenaline Gum", "Holo-Beacon Tune-Up Vial",
            "Freight Lift Grease Ration", "Alley Vending Coffee Cartridge", "Netrunner Focus Drops", "Pier 13 Chowder Can",
            "Chrome Arm Servicing Kit", "Sweep Evasion Smoke Pellet", "Uplink Sync Stabilizer", "Kuro's Signature Ramen Tare",
            "Harbor Fog Antenna Wiper", "Nyx's Lucky Data Token",
        ),
        "vehicle": (
            "Neon Spinner Nine", "Skybridge Hover-Van", "Dockside Cargo Spinner", "Alley Cyber-Bike",
            "Pier Relay Patrol Skimmer", "Monsoon Water-Jet Runner", "Freight Lift Platform Cart", "Rooftop Antenna Glider",
        ),
        "lore_relic": (
            "Echo's Encrypted Recipe Card", "Tyrell Sector Outage Logs", "Harbor Beacon Genesis Key", "Sweep Order Fragment",
            "Noodle Stall Broth Ledger", "Pier 13 Founding Charter", "Nyx's First Deck Chip", "Skybridge Blueprint Cylinder",
        ),
    },
    "zen_sanctuary": {
        "weapon": (
            "Cherrywood Bo Staff", "Koi Pond Fishing Spear", "Stone Lantern Flail", "Bamboo Thunder Blade",
            "Pagoda Bell striker", "Cedar Mist Walking Stick", "Tea Pavilion Tantō", "Shrine Keeper's Naginata",
            "Lotus Garden Sickles", "Mist Ridge War Fan", "Koi Feedladle Mace", "Sanctum Vigil Glaive",
            "Hanami Petal Blades", "Cedar Bark Shortbow", "Stone Garden Rake Staff", "Ancestor Mask Machete",
            "Bamboo Grove Spear", "Temple Gate Chain Blade", "Silk Merchant's Parasol Guard", "Meditation Rock Talon",
        ),
        "outfit": (
            "Vermilion Silk Haori", "Cedar Grove Travel Robe", "Koi Pond Wader vest", "Tea Pavilion Apron",
            "Shrine Keeper's Fire-Cloak", "Hanami Festival Kimono", "Bamboo Forest Cloak", "Stone Garden Work Hakama",
            "Mist Ridge Climbing Gear", "Lotus Garden Gardening Garb", "Pagoda Bell Ringer's Tunic", "Ancestor Mask Ceremonial Silk",
            "Sanctum Vigil Meditation Robe", "Cedar Mist Incense Vest", "Silk Merchant's Layered Haori", "Temple Gate Guard's Do",
            "Koi Feeder's Sash", "Hanami Petal-Pressed Haori", "Bamboo Chime Smith's Apron", "Meditation Rock Climbing Wrap",
        ),
        "consumable": (
            "Ceremonial Matcha Cup", "Cedar Mist Incense Bundle", "Koi Feed Rice Grains", "Stone Lantern Oil Flask",
            "Bamboo Chime Resin", "Tea Pavilion Rice Wine", "Hanami Petal Pressed Tea", "Shrine Salt Purification Pack",
            "Lotus Root Stew Bowl", "Mist Ridge Pine Nut Candy", "Pagoda Bell Polish Wax", "Sanctum Vigil Rice Ball Set",
            "Cherrywood Polishing Balm", "Ancestor Mask Repair Paste", "Silk Dye Vat Sample", "Cedar Bark Tea Smoke Mix",
            "Koi Pond Barley Feed", "Stone Garden Moss Compact", "Bamboo Shoot Pickles", "Temple Gate talisman Charm",
            "Meditation Rock Dust Incense", "Hanami Season Sakura Mochi", "Tea Pavilion Sweet Bean Paste", "Shrine Keeper's Ember Tea",
            "Lotus Garden Pollen Tonic", "Mist Ridge Trail Rice Cracker",
        ),
        "vehicle": (
            "River Skiff", "Bamboo Grove Palanquin", "Koi Pond Lotus Float", "Tea Route Ox Cart",
            "Mist Ridge Glider Kite", "Hanami Festival Lantern Barge", "Stone Garden Zen Rollers", "Shrine Procession Dragon Float",
        ),
        "lore_relic": (
            "Hana's Founding Tea Ledger", "Kenji's First Lantern Mold", "First Keeper's Stone Mask", "Koi Pond Genesis Carp Scale",
            "Pagoda Bell Original Clapper", "Hanami Contract Scroll", "Mist Ridge Surveyor's Map", "Silk Merchant's Guild Seal",
        ),
    },
    "sunset_speedway": {
        "weapon": (
            "Twin-Scroll Nitro Wrench", "Paddock Impact Hammer", "Grand Prix Trophy Lance", "Drift Track Tire Iron",
            "Torque Garage Breaker Bar", "Speedway Marshal Baton", "Carbon Aero Shuriken Set", "Pit Lane Crew Crowbar",
            "Oval Ringer's Spike Wrench", "Sunset Strip Chrome Machete", "Boost Pad Detonator Sticks", "Finale Lap Ribbon Blade",
            "Chicane Gate Chain Whip", "Turbo Launcher Spud Gun", "Velvet Shoulder Roller Flail", "Grandstand Flagpole Spear",
            "Heat Shield Gauntlet Knuckles", "Timing Loop Sensor Spike", "Podium Confetti Cannon", "Vega's Marshal Sidearm",
            "Sunset Strip Champion Blade",
        ),
        "outfit": (
            "Crimson GT Aero Suit", "Fireproof Racing Overalls", "Sapphire Racing Helmet", "Torque Garage Coveralls",
            "Paddock Club Blazer", "Sunset Strip Racer Jacket", "Drift Track Tire Grip Gloves", "Grand Prix Podium Boots",
            "Speedway Marshal Vest", "Boost Pad Heat Suit", "Oval Ringer's Neck Brace", "Pit Crew Fire Balaclava",
            "Chicane Marshal Armband", "Turbo Launcher Padding", "Velvet Curtain Ushers Uniform", "Finale Lap Champion Sash",
            "Timing Tower Headset Rig", "Heat Shield Undersuit", "Podium Photographer Vest", "Vega's Championship Coat",
        ),
        "consumable": (
            "High-Octane Race Blend", "Tire Warmer Wrap", "Brake Coolant Flush", "Paddock Fuel Canister",
            "Nitro Injection Vial", "Drift Track Grip Compound", "Aero Kit Polish Kit", "Engine Oil Grade X",
            "Spark Plug Gap Gauge", "Coolant Bottle Additive", "Pit Lane Energy Drink", "Turbo Charger Spray",
            "Chicane Rubber Glue", "Sunset Strip Wax Coat", "Grand Prix Fuel Sample", "Heat Shield Repair Gel",
            "Timing Belt Replacement Set", "Podium Champagne (non-alcoholic)", "Marshal Whistle Lanyard", "Torque Wrench Calibration Kit",
            "Boost Pad Charge Cell", "Oval Track Clay Dust Remover", "Finale Lap Trophy Polish", "Vega's Lucky Wrench Charm",
            "Paddock Coffee Thermos", "Speedway Gravel Trap Rake",
        ),
        "vehicle": (
            "Crimson GT Coupe", "Formula Sunset Racer", "Drift Kart Zero", "Oval Track Ringer",
            "Pit Lane Shunter", "Sunset Strip Cruiser", "Mountain Climb Special", "Chicane Gymkhana Build",
        ),
        "lore_relic": (
            "Vega's First Timing Watch", "Torque's Foundry Wrench", "Grand Prix Genesis Trophy", "Sunset Strip Founding Stone",
            "Drift Track Origin Tire", "Boost Pad Blueprint Schematic", "Championship Lap Memory Card", "Paddock Club Founding Plaque",
        ),
    },
    "sunken_catacombs": {
        "weapon": (
            "Cinder Halberd", "Consecrated Brazier Flail", "Sunken Bell Fragment Blade", "Crypt Guardian's Cleaver",
            "Ashen Peddler's Hook", "Warden Vesper's Pike", "Ossuary Bone Saw Sword", "Mausoleum Gate Breaker",
            "Torch-Bearer's War Hammer", "Drowned Choir Censer Mace", "Rift Sealer's Chain Blade", "Bazaar Charmer's athame",
            "Catacomb Surveyor's Pick", "Ember Shard Dagger", "Relic Vault Lockbreaker", "Salt Circle Sentinel Spear",
            "Stone Skiff Ram Pole", "Crypt Ledger Iron Quill", "Warding Lantern Stake", "Vesper's Vigil Glaive",
        ),
        "outfit": (
            "Ashen Warden Cloak", "Consecrated Brazier Armor", "Ossuary Bone Mail", "Salt Circle Vestments",
            "Crypt Surveyor's Diving Harness", "Mausoleum Gatekeeper Plate", "Drowned Choir Robe", "Torch-Bearer's Oilskin",
            "Rift Sealer's Reinforced Cloak", "Ashen Peddler's Layered Wraps", "Warden Vesper's Vigil Plate", "Relic Vault Warden Harness",
            "Sunken Rift Diving Suit", "Ember Shard Resist Cloak", "Catacomb Surveyor's Boots", "Bazaar Charmer's Charm Sash",
            "Stone Skiff Boatwright Apron", "Crypt Ledger Keeper's Robe", "Bell Ringer's Earplug Helm", "Vesper's Redeemed Aegis",
        ),
        "consumable": (
            "Consecrated Oil Flask", "Ward Salt Circle Pack", "Ember Shard Tonic", "Ossuary Bone Meal Ration",
            "Crypt Moss Poultice", "Sunken Bell Resonance Salve", "Ashen Peddler's Charms", "Torch Oil Reserve Flask",
            "Rift Sealer's Binding Paste", "Mausoleum Dust Filter", "Drowned Choir Hymn Wax", "Warden's Grit Tea",
            "Salt Circle Purification Kit", "Catacomb Lichen Bread", "Relic Vault Polish Rag", "Stone Skiff Tarpitch Seal",
            "Bell Fragment Chalk Dust", "Vesper's Bitterroot Decoction", "Crypt Surveyor's Ration Tin", "Brazier Kindling Cube",
            "Ossuary Lime Wash Bucket", "Ashen Cloak Dye Vat", "Sunken Rift Air Bladder Patch", "Choir Mnemonic Herb Bundle",
            "Warding Lantern Wick Spool", "Rift Seal Ember Paste",
        ),
        "vehicle": (
            "Bone-Skiff", "Iron Chariot of the Ossuary", "Sunken Canal Punt", "Crypt Surveyor's Submersible",
            "Mausoleum Gate Ram Cart", "Drowned Choir Ferry", "Rift Sealer's Anchor Sled", "Bell Tower Barge",
        ),
        "lore_relic": (
            "Warden Vesper's First Lantern", "Ashen Peddler's Relic Ledger", "Sunken Bell Original Tongue", "Crypt Genesis Seal Fragment",
            "Ossuary Founding Bone Crown", "Rift Seal First Inscription", "Mausoleum Gatekeeper's Keyring", "Drowned Choir Ledger Hymnal",
        ),
    },
    "taste_arena": {
        "weapon": (
            "Curator's Reference Saber", "Golden Ear Tuning Fork Blade", "A/B Duel Comparator Blade", "Soundstage Fencing Foil",
            "VFX Reviewer's Caliper Sword", "Avatar Frame Sculptor Knife", "Taste Critic's Letter Opener", "Showcase Dolly Spike",
            "Score Review Baton Blade", "Prop Polish Rapier", "Critic Stars Gauntlet", "Gallery Outfitter's Shears",
            "Turntable Key Edge Tool", "DPO Slate Strike Plate", "Chroma Brush Handle Sting", "Loupe Examination Dagger",
            "Stage Manager's Cue Rod", "Audience Vote Tally Stake", "Finale Gala Saber", "Lyra's Curator Edge",
        ),
        "outfit": (
            "Curator Crown Regalia", "Gallery Outfitter's Atelier Coat", "Showcase Host Sequin Blazer", "Taste Critic's Press Vest",
            "A/B Duelist's Matching Colors", "VFX Reviewer's Calibration Gray", "Avatar Frame Stylist Cape", "Soundstage Acoustic Foam Vest",
            "Golden Ear Ceremonial Sash", "Prop Polish Apron", "Critic Stars Gala Gown", "Score Review Conductor Coat",
            "Turntable DJ Tech Tee", "DPO Slate Director Vest", "Chroma Brush Painter Smock", "Loupe Examiner's Monocle Chain",
            "Stage Manager's Comms Rig", "Audience Marshal Sash", "Finale Gala Tailcoat", "Lyra's Signature Curator Wrap",
        ),
        "consumable": (
            "Espresso Shot Flight", "Calibration Filter Pack", "Critic Stars Trail Mix", "Soundstage earplug Sampler",
            "Avatar Frame Polish Wipes", "Taste Arena Sparkling Water", "Golden Ear Tuning Tea", "VFX Review Color Chart Cards",
            "Prop Polish Microfiber Set", "Score Review Session Biscuits", "Duel Night Energy Bars", "Gala Canapé Kit",
            "Chroma Brush Clean Solvent", "Loupe Lens Cleaning Fluid", "Turntable Stylus Brush", "DPO Slate Marker Chalk",
            "Showcase Dolly Lubricant", "Audience Vote Card Stock", "Finale Gala Sparkling Cider", "Lyra's House Blend Roast",
            "Critic Stars Laminate Polish", "Stage Manager's Throat Coat Lozenge", "Avatar Rig Calibration Stickers", "Taste Panel Palate Cleanser",
            "Gallery Outfitter's Lint Roller", "Soundstage Foam Earplug Spares",
        ),
        "vehicle": (
            "Studio Hover-Dais", "Camera Crane Rig", "Showcase Dolly Track", "Audience Sweepers Cart",
            "Finale Gala Float Platform", "Avatar Frame Transport Sled", "Turntable DJ Booth Riser", "Critic Stars Podium Glider",
        ),
        "lore_relic": (
            "Lyra's First Critic Badge", "Gallery Outfitter's Original Scissors", "Taste Arena Founding Slate", "Golden Ear Genesis Record",
            "A/B Duel First Vote Ledger", "VFX Calibration Origin Chart", "Avatar Frame Prototype Cast", "Finale Gala First Program",
        ),
    },
}


# Perk / synergy lines per category per world (index-rotated, unique per item slot).
_AAA_SCALE_PERKS: dict[str, dict[str, tuple[str, ...]]] = {
    "aethergate_frontier": {
        "weapon": (
            "Parry stance releases a 4m shockwave arc", "Backstab chills target movement speed 30%", "Perfect block restores 15 stamina",
            "Crits against staggered bosses deal +40% damage", "Blocking redraws quiver 1 bolt per 6s", "Heavy swings slow the wielder 20% but stagger elites",
            "Hits apply Ruin stack (max 5) detonating for 90 aether damage", "Draw speed +25% while above 80% health",
        ),
        "outfit": (
            "Reduces enemy detection radius 35%", "Perfect blocks restore 15 stamina", "Extends spell cooldown haste +18%",
            "Fall damage reduced 60% on alpine terrain", "Rain noise silenced: stealth +20% in storm", "Caravan discount: trade prices -12% at Bazaar stalls",
            "Vigil toll: +10% XP while carrying sanctum rations", "Climbing speed +30% on ridge and quarry walls",
        ),
        "consumable": (
            "Restores 60 HP over 8s", "Grants +8% aether regen for 5 min", "Cures one poison stack instantly",
            "Warmth aura: immune to alpine chill for 10 min", "Night vision clarity +25% for 3 min", "Stamina potion: sprint cost -20% for 4 min",
        ),
        "vehicle": (
            "+45% overland sprint speed", "Ignores muddy canal slowdown", "Glider launch from ridge tops costs no stamina",
            "Cart cargo capacity +40% with no speed loss", "Palanquin crosses aqueducts without detour",
        ),
        "lore_relic": (
            "Grants 15% Bazaar merchant discount", "Unlocks Sable's backroom stock", "Reveals hidden culvert routes on map",
            "Spire attunement: +6% all aether damage", "Star chart alignment opens observatory vault",
        ),
    },
    "neon_harbor": {
        "weapon": (
            "Overclock fires 3-round burst every 4th shot", "Stun rod chains to 2 nearby drones", "Monofilament ignores 50% armor",
            "EMP burst disables cyberware 6s on hit", "Rail shot pierces 3 walls at close range", "Taser lance resets enemy aggro to nearest ally",
            "Wok shield reflects projectiles under 40 damage", "Shuriken cluster returns to holster after 10s",
        ),
        "outfit": (
            "Chrome plating deflects 12% ballistic damage", "Stealth poncho breaks drone lock-on in 2s", "Rain lining keeps optics clear in monsoon",
            "Ballistic scarf absorbs 1 headshot per district", "Courier rig sprint speed +22% with package", "Engineer rig repairs 1 conduit per 30s",
            "Sweep-proof weave: -35% syndicate scan radius", "Chef's whites resist 90% splash heat and oil",
        ),
        "consumable": (
            "Restores 45 HP over 6s and cures burn", "Stim shot: +30% fire rate for 90s, -10% max HP", "Battery cell recharges 1 deck module",
            "Cooling gel prevents overclock meltdown for 3 min", "Jammer chalk blocks 1 sweep per alley", "Focus drops: +15% hack speed for 2 min",
        ),
        "vehicle": (
            "Spinner top speed +35% on waterfront strip", "Hover-van carries 4 crew with cloaked cargo hold", "Cyber-bike drifts through 90-degree alleys",
            "Water-jet runner ignores dock quarantine booms", "Patrol skimmer silences engine below 60% throttle",
        ),
        "lore_relic": (
            "Decrypts 1 syndicate cipher per day", "Beacon key reboots 1 holo-beacon without staff", "Outage logs prove Tyrell Sector innocence",
            "Recipe card unlocks Midnight Stall secret menu", "Founding charter grants Pier 13 tax immunity",
        ),
    },
    "zen_sanctuary": {
        "weapon": (
            "Staff third strike roots target 2s", "Fishing spear retrieves lost items from koi pond", "Bell striker stuns enemies tuned to dissonant note",
            "Thunder blade charges on rain contact (+10% per drop)", "Meditation talon: crits while stationary grow +5% each second", "Petal blades blossom into 3 homing petals on crit",
            "Fan parry deflects 2 projectiles per breath", "Naginata sweep hits 5 targets in temple gate arc",
        ),
        "outfit": (
            "Silk halves fall damage and silences footsteps", "Vigil robe: +20% meditation XP regen", "Gardener garb: koi fed grow 2x size for festival",
            "Climbing gear scales shrine walls without rope", "Ceremonial silk: +15% gift value at hanami market", "Do armor of temple gate: blocks 1 curse per visit",
            "Rain kilt dries in 30s under pagoda eaves", "Incense vest repels insects in cedar grove",
        ),
        "consumable": (
            "Matcha restores 30 focus over 10s", "Koi feed attracts rare silver carp", "Purification salt clears 1 curse stack",
            "Incense bundle grants calm aura: -20% enemy aggro for 5 min", "Pine nut candy: +12% ridge climb speed for 8 min", "Ember tea warms through monsoon chill",
        ),
        "vehicle": (
            "Skiff glides koi pond without ripples", "Palanquin crosses garden silently: stealth travel +40%", "Lantern barge drifts with festival current",
            "Glider kite rides mist thermals for 90s flight", "Zen rollers flatten stone garden paths instantly",
        ),
        "lore_relic": (
            "Tea ledger names every guest of honor since founding", "Lantern mold forges first-generation stone lanterns", "Genesis carp scale grants 1 wish per hanami",
            "Bell clapper restores 1 lost harmonic to pagoda bells", "Guild seal unlocks silk merchant vault discount",
        ),
    },
    "sunset_speedway": {
        "weapon": (
            "Wrench third swing loosens 1 enemy module", "Impact hammer staggers pit crews and bosses alike", "Trophy lance: +15% podium finish XP",
            "Tire iron punctures enemy vehicle tires on hit", "Breaker bar forces enemy garage door open in 3s", "Marshal baton clears 1 track obstruction per race",
            "Shuriken set marks chicane apexes on mini-map", "Crowbar pries 1 sealed crate per paddock visit",
        ),
        "outfit": (
            "Aero suit: +8% top speed below 300kph", "Overalls resist 90% engine bay flash-fire", "Helmet grants clean pit-stop timing window +0.4s",
            "Grip gloves: +12% drift hold through wet chicanes", "Neck brace absorbs 1 oval wall kiss per event", "Fire balaclava lets crew stay 60s longer in heat",
            "Heat suit: nitro pads grant +2s boost without overheating", "Champion sash: +10% purse on podium finishes",
        ),
        "consumable": (
            "Race blend: +14% power for 2 laps, -5% reliability", "Tire warmers: grip +18% on cold start lap", "Coolant flush prevents boil-over for 1 race",
            "Grip compound re-services drift tires in pit lane", "Polish kit restores 20% aero downforce", "Energy drink: +25% focus for final lap",
        ),
        "vehicle": (
            "GT coupe: best top speed on sunset strip", "Formula racer: fastest lap in dry conditions", "Drift kart: +30% drift score multiplier",
            "Oval ringer: wall-ride tolerance doubled", "Pit shunter docks in 4s flat",
        ),
        "lore_relic": (
            "First timing watch still runs to the millisecond", "Foundry wrench has torqued every champion engine", "Genesis trophy names the first Sunset champion",
            "Founding stone marks strip's original kilometre zero", "Blueprint schematic unlocks 1 hidden aero part",
        ),
    },
    "sunken_catacombs": {
        "weapon": (
            "Halberd sweep hits 3 enemies in crypt corridor", "Brazier flail ignites oil-slicked undead for 20% bonus", "Bell fragment blade resonates: stuns drowned choir 3s",
            "Cleaver of guardian: +50% damage to crypt bosses below 30% HP", "Hook pulls enemies into salt circle traps", "Pike seals 1 rift leak per visit",
            "Bone saw severs undead limbs: -40% enemy speed", "Gate breaker opens mausoleum doors without key",
        ),
        "outfit": (
            "Ashen cloak: -30% undead detection radius", "Brazier armor reflects 15% fire damage to attacker", "Bone mail: +25 HP but -10% move speed",
            "Salt vestments: immune to 1 curse per crypt level", "Diving harness: breathe sunken canals for 120s", "Gatekeeper plate: mausoleum doors open on sight",
            "Choir robe: drowned hymns cannot fear-lock you", "Oilskin: torch survives full dunk in canal water",
        ),
        "consumable": (
            "Consecrated oil: torch burns 3x longer in rift dark", "Ward salt: seals 1 breach for 10 min", "Ember tonic: warmth immunity in sunken depths",
            "Bone meal ration: +40 max HP for 1 crypt run", "Moss poultice: cure 2 rot stacks", "Bell salve: ears immune to drowned choir scream",
        ),
        "vehicle": (
            "Bone-skiff: drafts 30cm through flooded crypts", "Iron chariot:rams 1 barrier per run without damage", "Punt: silent glide past bell triggers",
            "Submersible: 20 min underwater with 1 air bladder spare", "Anchor sled: rift current travel +60% speed",
        ),
        "lore_relic": (
            "First lantern still burns without oil in rift air", "Relic ledger prices every grave good since flooding", "Bell tongue tolls once per day: marks safe route",
            "Genesis seal fragment: +10% ward strength on all seals", "Gate keyring opens 1 ever-locked mausoleum door",
        ),
    },
    "taste_arena": {
        "weapon": (
            "Reference saber: reveals 1 hidden flaw in any showcase build", "Tuning fork blade: enemies hear dissonance and stagger 2s", "Comparator blade: A/B duels gain +20% scoring precision",
            "Foil: parries 3 stage traps per audition", "Caliper sword: measures VFX budget overrun to the frame", "Sculptor knife: reshapes 1 avatar frame feature per session",
            "Letter opener: opens sealed critic envelopes without trace", "Dolly spike: anchors showcase platform against stage shift",
        ),
        "outfit": (
            "Crown regalia: +25% audience vote weight at gala", "Atelier coat: pocket seams hold 12 calibration tools", "Sequin blazer: stage lights never blind the host",
            "Press vest: +15% review draft speed", "Matching colors: duel opponent cannot read your tells", "Calibration gray: perfect color neutrality under any lighting",
            "Stylist cape: protects 1 showcased asset from stage dust", "Foam vest: acoustic booth reviews gain +10% fidelity",
        ),
        "consumable": (
            "Espresso flight: +35% late-night review stamina", "Calibration filters: color reads accurate for 4 sessions", "Trail mix: +20% audience patience at marathon showcases",
            "Earplug sampler: protects hearing at 120dB stage test", "Polish wipes: 1 asset frame reads pristine per day", "Sparkling water: palate reset between duels",
        ),
        "vehicle": (
            "Hover-dais: showcase rises 3m without stage crew", "Camera crane: sweeps full arena in 1 pass", "Dolly track: moves 400kg builds silently",
            "Sweeper cart: clears 10 rows of audience in 60s", "Gala float platform: hosts 12 critics elevated",
        ),
        "lore_relic": (
            "First badge: admits wearer to every gala since founding", "Original scissors: tailors 1 garment per day without thread", "Founding slate: names first A/B duelists",
            "Genesis record: plays the arena's first charted note", "First vote ledger: +5% trust from founding panel",
        ),
    },
}


_AAA_SCALE_SHARDS: dict[str, tuple[str, ...]] = {
    "aethergate_frontier": (
        "Shard 07: The Sanctum Warden ration ledger shows Korrath logged every grain cart since the aqueduct ran dry.",
        "Shard 08: Sable the Quartermaster stamps each Freeholder seal with quarry iron, not Bazaar brass, to prove origin.",
        "Shard 09: Orion the Ridge Scout keeps a culvert key under the stone bridge; the second key hangs in Aurelia's office.",
        "Shard 10: The Aether Spire Blade hums at the same frequency as the Sanctum core, a resonance first Warden smiths measured.",
        "Shard 11: Lyra's star drift chart predicts the next aqueduct dry spell within three days, a pattern the Wardens ignore.",
        "Shard 12: The Obsidian Ring championship belt bears the mark of every Warden who broke oath at the Spire.",
        "Shard 13: Frontier Rangers mark safe culvert routes with chalk that only rain can wash away, never wind.",
        "Shard 14: The Broken Edge of Korrath is reforged each equinox; the quench water comes from the third valley well.",
        "Shard 15: Bazaar Freeholders pay double tribute when canals run dry, a clause signed before the first Warden fell.",
        "Shard 16: The Stormpetrel Gyro-Glider was first flown off the observatory roof by a scout who never logged the flight.",
        "Shard 17: Granite Quarry rations are stamped with a chip that melts if the carrier lies about destination.",
        "Shard 18: The First Warden Smith's Hammer still sits in the Sanctum forge; no living hand has lifted it in a decade.",
        "Shard 19: Culvert Stalker Cloaks are woven from oiled wool so rain runs quiet; the recipe is held only by the Ridge Scouts.",
        "Shard 20: The Spire Conduit Fragment pulses when a Warden breaks oath, a fact Aurelia records in a sealed ledger.",
        "Shard 21: Valley Courser stable hands sing a tuning note to settle the herd; the pitch matches the Spire core exactly.",
        "Shard 22: The Bazaar Caravan Wagon wheels are greased with Aqueduct Sluice Grease, not ordinary tallow, to cross mud.",
        "Shard 23: Orion's second culvert key was found in Korrath's pack the night he threw down his Sanctum seal.",
        "Shard 24: The Rune-Honed Warpike is the only weapon that can parry the Spire's own discharge, per the Warden archive.",
        "Shard 25: Freeholder Brass Seals grant discount only when the bearer can name three dry valley farms from memory.",
        "Shard 26: The Vigil Incense Stick burns longest in the Sanctum at dawn; the timing is logged by the Highwatch Sentinel.",
    ),
    "neon_harbor": (
        "Shard 07: Echo's encrypted recipe card hides a drop route for med crates beneath the Midnight Noodle Stall.",
        "Shard 08: The Tyrell Sector outage logs were scrubbed by the Syndicate, but Nyx kept an unlogged copy on a dead deck.",
        "Shard 09: The Pier 13 Founding Charter exempts the dock from sweep taxation until the harbor beacon burns out.",
        "Shard 10: Kuro's Cyber-Kiosk apron is lined with Faraday mesh; no sweep can trace a chip sewn into the hem.",
        "Shard 11: The Skybridge Relay Blackout mission logs four conduit towers; the fourth was built off the official blueprint.",
        "Shard 12: Harbor Watch tactical umbrellas carry a hidden taser coil, a concession written after the monsoon riots.",
        "Shard 13: The Monorail Data Shard replays the last sweep order before the blackout; the voice is never the same twice.",
        "Shard 14: Courier adrenaline gum is rationed by the Dockside Longshore guild, not the Syndicate, a fact no one logs.",
        "Shard 15: The Rooftop Antenna Climber Harness was first issued to a netrunner who never returned from the final ascent.",
        "Shard 16: Nyx's first deck chip is encased in resin behind the harbor netrunner booth; taps of it trigger a sweep alert.",
        "Shard 17: The Freight Lift Platform Cart moves container loads silently because the motors are retrofitted from drone parts.",
        "Shard 18: Sweep-Proof Ballistic Scarves are stitched from the lining of confiscated Syndicate trench coats.",
        "Shard 19: The Noodle Stall Broth Ledger records every debt paid in chili oil, a currency the pier markets accept.",
        "Shard 20: Drone-Sweep Jammer Chalk works only in alleys less than three meters wide, per the Harbor Watch field test.",
        "Shard 21: The Pier Relay Patrol Skimmer's engine note is tuned to mask itself under the monsoon, a mod only Nyx knows.",
        "Shard 22: Chrome Arm Polished Sleeves carry a serial etched under the plating; the serials trace back to one factory.",
        "Shard 23: The Uplink Sync Stabilizer was salvaged from the first blackwater pier uplink, before the Syndicate sealed it.",
        "Shard 24: The Monsoon Water-Jet Runner hull is patched with container-yard rebar plate, scrap from the old docks.",
        "Shard 25: The Alley Cyber-Bike's headlight flashes a Syndicate code when idling; the code has no decoder in the harbor.",
        "Shard 26: The Skybridge Hover-Van cargo hold is cloaked, but the cloak fails for exactly four seconds at each toll gate.",
    ),
    "zen_sanctuary": (
        "Shard 07: Hana's founding tea ledger lists every guest of honor since the first pavilion rose, including one name scraped out.",
        "Shard 08: Kenji the Lantern Smith keeps his first lantern mold; stone lanterns cast from it are said to burn without oil.",
        "Shard 09: The Koi Pond Genesis Carp Scale grants one wish per hanami, but only to one who feeds the koi without asking.",
        "Shard 10: The Pagoda Bell Original Clapper was recast after the great storm; the alloy included cedar from the first grove.",
        "Shard 11: The Hanami Contract Scroll binds every silk merchant to the same price for petal-dye, a cartel Hana enforces.",
        "Shard 12: The Mist Ridge Surveyor's Map marks three shrine walls that no climber has scaled; the ropes left there never returned.",
        "Shard 13: The Ancestor Mask Ceremonial Silk is woven with thread from the first kimono ever dyed in the village vat.",
        "Shard 14: The Shrine Keeper's Fire-Cloak resisted the great temple fire; the weave pattern is now the keeper's seal.",
        "Shard 15: The Bamboo Grove Palanquin crosses the garden silently because the poles are hollowed from a single node.",
        "Shard 16: The Tea Pavilion Apron is stained with every spill of the last hundred ceremonies; no cleaner may wash it.",
        "Shard 17: The Stone Garden Zen Rollers flatten paths instantly, but the garden master re-rakes one pattern each dawn.",
        "Shard 18: The Meditation Rock Talon crits only while the wielder's breath matches the pagoda bell's rhythm.",
        "Shard 19: The Silk Dye Vat Sample in the sanctum archive is the original vermilion; everyhaori since is matched to it.",
        "Shard 20: The Lotus Garden Pollen Tonic is gathered at dawn on the first full moon; the window lasts nine minutes.",
        "Shard 21: The Shrine Procession Dragon Float is assembled each year from last year's bamboo, never new wood.",
        "Shard 22: The Bamboo Chime Smith's Apron holds a tuning hammer; chimes struck with it never crack, per the guild rule.",
        "Shard 23: The Cedar Mist Incense Vest repels insects because the cedar was grown over a shrine spring for forty years.",
        "Shard 24: The Temple Gate Guard's Do armor blocks one curse per visit; the count resets when the gate bell tolls noon.",
        "Shard 25: The Hanami Petal-Pressed Haori is buried with its wearer; the petals are said to keep blooming in the grave.",
        "Shard 26: The River Skiff glides the koi pond without ripples because the hull is sealed with lotus seed lacquer.",
    ),
    "sunset_speedway": (
        "Shard 07: Vega's first timing watch still runs to the millisecond; it has never been repaired, only re-wound.",
        "Shard 08: Torque's foundry wrench has torqued every champion engine since the strip opened, a fact etched on the handle.",
        "Shard 09: The Grand Prix Genesis Trophy names the first Sunset champion; the plaque lists a name the programs never print.",
        "Shard 10: The Sunset Strip Founding Stone marks the original kilometre zero; the strip was measured outward from it twice.",
        "Shard 11: The Drift Track Origin Tire was never worn; it sits in the paddock museum under glass that no one has cleaned.",
        "Shard 12: The Boost Pad Blueprint Schematic shows a fourth pad route that was never built; the engineers deny the draft is theirs.",
        "Shard 13: The Championship Lap Memory Card replays the final lap of every champion; the last card predates the strip itself.",
        "Shard 14: The Paddock Club Founding Plaque lists the first crew chiefs; three names are marked with a racing stripe.",
        "Shard 15: The Fireproof Racing Overalls were first stitched from a parachute after a pit lane flash-fire in the early years.",
        "Shard 16: The Turbo Launcher Padding was designed after a boost pad detonation; the design still bears the scorch mark.",
        "Shard 17: The Oval Ringer's Neck Brace absorbed the wall kiss that ended the oval's first champion's career.",
        "Shard 18: The Pit Crew Fire Balaclava lets crews stay sixty seconds longer; the limit was set by the first heat casualty.",
        "Shard 19: The Timing Tower Headset Rig picks up a channel no one has tuned; the marshal logs it as static every night.",
        "Shard 20: The Heat Shield Undersuit is issued to every driver who runs the mountain climb; none have declined it.",
        "Shard 21: The Finale Lap Champion Sash is woven from every previous champion's team flag, a thread each year.",
        "Shard 22: The Sunset Strip Cruiser's engine note is tuned to the frequency of the strip's closing bell at dusk.",
        "Shard 23: The Chicane Gymkhana Build has never crossed the finish line; it is display-only in the paddock museum.",
        "Shard 24: The High-Octane Race Blend recipe is kept in Torque's garage safe; the combination is the track's founding year.",
        "Shard 25: The Pit Lane Shunter docks in four seconds flat because its guides were machined from a retired boost pad frame.",
        "Shard 26: The Grandstand Flagpole Spear was a marshal's tool before the strip renamed it; the grip wear marks a thousand duties.",
    ),
    "sunken_catacombs": (
        "Shard 07: Warden Vesper's first lantern still burns without oil in the rift air; the wick is braided from bell rope.",
        "Shard 08: The Ashen Peddler's relic ledger prices every grave good since the flooding; the last page is written in his own blood.",
        "Shard 09: The Sunken Bell Original Tongue tolls once per day; the note marks which crypt route is safe to walk.",
        "Shard 10: The Crypt Genesis Seal Fragment predates every order; its inscription names a warden who never appear in records.",
        "Shard 11: The Ossuary Founding Bone Crown was found in the first flooded chamber; the bone is not from any known creature.",
        "Shard 12: The Rift Seal First Inscription warns that the bells wake what sleeps below; Vesper has added her own line beneath it.",
        "Shard 13: The Mausoleum Gatekeeper's Keyring opens one ever-locked door; which door it is changes with the tide.",
        "Shard 14: The Drowned Choir Ledger Hymnal records the hymns that lure the sunken; singing them backwards seals a breach.",
        "Shard 15: The Consecrated Brazier Armor reflects fire because it was quenched in rift water, not temple water.",
        "Shard 16: The Salt Circle Vestments grant immunity to one curse; the salt must be replaced at every tide turn.",
        "Shard 17: The Crypt Surveyor's Diving Harness breathes for 120 seconds; the air bladder is patched with canal tarpitch.",
        "Shard 18: The Torch-Bearer's Oilskin keeps a torch lit through a full dunk; the oil is rendered from crypt moss.",
        "Shard 19: The Bone-Skiff drafts thirty centimeters through flooded crypts because its hull is hollow bone, not wood.",
        "Shard 20: The Iron Chariot of the Ossuary rams one barrier per run without damage; the ram head is recast from broken chains.",
        "Shard 21: The Warden Vesper's Vigil Plate was forged from the gate of the mausoleum she failed to seal.",
        "Shard 22: The Ember Shard Tonic warms the bearer against the sunken depths; the shards are mined from the rift wall itself.",
        "Shard 23: The Ward Salt Circle Pack seals one breach for ten minutes; the seal fails if any salt touches bell water.",
        "Shard 24: The Drowned Choir Ferry crosses the sunken canal silently; the ferryman never speaks, per the crossing rule.",
        "Shard 25: The Rift Sealer's Anchor Sled rides the rift current at sixty percent speed; the anchor is a piece of the first seal.",
        "Shard 26: The Bell Ringer's Earplug Helm muffles the drowned choir scream; the wax plug is replaced after every toll.",
    ),
    "taste_arena": (
        "Shard 07: Lyra's first critic badge admits its wearer to every gala since the arena's founding; the badge is scratched, never replaced.",
        "Shard 08: The Gallery Outfitter's original scissors tailor one garment per day without thread; the seam is always invisible.",
        "Shard 09: The Taste Arena Founding Slate names the first A/B duelists; their scores are still displayed beside the podium.",
        "Shard 10: The Golden Ear Genesis Record plays the arena's first charted note; the note is a single sustained fifth.",
        "Shard 11: The A/B Duel First Vote Ledger shows the first duel ended in a tie; the tie was never broken, by design.",
        "Shard 12: The VFX Calibration Origin Chart defines the gray against which every showcase is judged; copies are forbidden.",
        "Shard 13: The Avatar Frame Prototype Cast was rejected by its creator; it hangs in the outfitter's atelier as a warning.",
        "Shard 14: The Finale Gala First Program lists twelve acts; the twelfth act has never been performed since.",
        "Shard 15: The Curator Crown Regalia grants audience vote weight; the weight is calculated from votes the curator cast themselves.",
        "Shard 16: The Critic Stars Gala Gown is stitched from star charts of every past finale; the stars never align the same twice.",
        "Shard 17: The Soundstage Acoustic Foam Vest was first worn during the great feedback incident; the foam is rated for 140dB.",
        "Shard 18: The Camera Crane Rig sweeps the full arena in one pass; the pass is logged as the arena's longest continuous shot.",
        "Shard 19: The Showcase Dolly Track moves 400kg builds silently; the track was machined from a retired hover-dais frame.",
        "Shard 20: The Audience Sweepers Cart clears ten rows in sixty seconds; the record is held by a marshal on her fourth season.",
        "Shard 21: The Turntable DJ Tech Tee is issued only to reviewers who have scored a perfect first impression duel.",
        "Shard 22: The DPO Slate Director Vest carries markers for every review channel; no marker has ever been used twice.",
        "Shard 23: The Chroma Brush Painter Smock holds a solvent that reads colors as the founder saw them at the first calibration.",
        "Shard 24: The Loupe Examiner's Monocle Chain is braided from thread of every curator's first coat; the count is now in the hundreds.",
        "Shard 25: The Stage Manager's Comms Rig picks up a channel reserved for the founder; the channel is silent by order.",
        "Shard 26: The Finale Gala Tailcoat is cut from the curtain of the arena's first gala; the curtain is never replaced.",
    ),
}


def _aaa_scaleperk_line(wid: str, category: str, idx: int) -> str:
    perks = _AAA_SCALE_PERKS.get(wid, {}).get(category) or ()
    if not perks:
        return "Grants a biome-specific advantage rated true to local conditions"
    return perks[idx % len(perks)]


def _aaa_scale_synergy_line(wid: str, category: str, idx: int) -> str:
    synergies = _AAA_SCALE_CATALOG_SPEC.get(wid, {}).get("synergy") or ()
    if not synergies:
        return "Pairs with standard guild kit for a +8% edge in its home biome"
    return synergies[idx % len(synergies)]


def _aaa_craft_content(wid: str) -> dict[str, Any]:
    """Per-world AAA narrative, dialogue, quest, loot & lore craft bundle (zero AI clichés)."""
    bundles: dict[str, dict[str, Any]] = {
        "aethergate_frontier": {
            "world_state_flags": ["spire_valve_status", "bazaar_treaty_signed", "korrath_oath_broken"],
            "dialogue": [
                {
                    "npc_id": "aurelia_guardian",
                    "name": "Aurelia, Sanctum Guardian",
                    "role": "Quest Guide",
                    "faction": "Sanctum Wardens",
                    "voice_emotion": "warm_mystical",
                    "greeting": "Don't tell me the Freeholders sent you with another petition—I signed the rationing order with my own thumb, and I'd sign it again if the Spire pressure drops another notch. Unless you brought a brass caliper and the nerve to check the east sluice yourself, step out of the ink.",
                    "branches": [
                        {"choice": "I'll inspect the east valves—and I won't hide what I find.", "reply": "Fair enough. Take my caliper before the clerk notices it's gone. Korrath threw his Warden seal at my feet when he saw the quarry tally; prove to me he wasn't right.", "quest_hook": "m_af_act1_sluice", "state_effect": "audit_started=true", "faction_delta": {"Sanctum Wardens": 5}},
                        {"choice": "The farms die before the Spire does. Open the lower canal.", "reply": "You sound just like Sable—easy to be generous when it isn't your name on the collapse report. If the core starves, there won't be a valley left to irrigate.", "quest_hook": "m_af_act2_treaty", "state_effect": "farms_prioritized=true", "faction_delta": {"Bazaar Freeholders": 10, "Sanctum Wardens": -5}},
                        {"choice": "Korrath didn't desert over rainfall. What did he find?", "reply": "He found two sets of quarry pressure numbers in my handwriting—except I only wrote one of them. Keep your voice down and meet him in the Obsidian Ring if you want the rest.", "quest_hook": "m_af_act3_arena", "state_effect": "korrath_motive_known=true", "faction_delta": {"Sanctum Wardens": 3}},
                    ],
                },
                {
                    "npc_id": "sable_merchant",
                    "name": "Sable the Quartermaster",
                    "role": "Merchant",
                    "faction": "Bazaar Freeholders",
                    "voice_emotion": "friendly_confident",
                    "greeting": "Freeholders paid double tribute—why are the canals still dry? Boots or gossip first?",
                    "branches": [
                        {"choice": "Trade quarry invoices for steel.", "reply": "Aha! Those hidden Freeholder grain tallies prove we paid double tribute for dry canals! Grab that ridge blade, quick!", "quest_hook": "m_af_act2_treaty", "state_effect": "sable_allied=true", "faction_delta": {"Bazaar Freeholders": 12}},
                        {"choice": "Expose smuggling under your tent.", "reply": "Hidden ledgers under canvas? Double tribute for dry canals! Tell the Wardens!", "quest_hook": "m_af_act1_sluice", "state_effect": "smuggle_route_exposed=true", "faction_delta": {"Bazaar Freeholders": -6, "Sanctum Wardens": 8}},
                        {"choice": "Forge an upgraded hilt.", "reply": "Caravan rawhide or pine-pitch grip? Choose fast—customers are waiting!", "quest_hook": "", "state_effect": "forge_unlocked=true", "faction_delta": {"Bazaar Freeholders": 4}},
                    ],
                },
                {
                    "npc_id": "orion_scout",
                    "name": "Orion, Ridge Scout",
                    "role": "Scout",
                    "faction": "Frontier Rangers",
                    "voice_emotion": "cool_tactical",
                    "greeting": "Mud on the left heel. Chalk on the right. Whoever hauled that crate down the drainage ditch wasn't local—locals know the third step wobbles. Keep your elbows in.",
                    "branches": [
                        {"choice": "Sneak through the dry culvert.", "reply": "Forty paces. No lanterns. Left wall's slick where the moss drinks, so hug the brick seam and count breaths instead of footsteps.", "quest_hook": "m_af_act1_sluice", "state_effect": "stealth_entry=true", "faction_delta": {"Frontier Rangers": 8}},
                        {"choice": "Signal a joint raid on the bridge.", "reply": "Two whistle blasts if they move the wagon. One if they look up. Don't improvise.", "quest_hook": "m_af_act3_arena", "state_effect": "raid_signaled=true", "faction_delta": {"Frontier Rangers": 6}},
                        {"choice": "Share ridge maps with Lyra.", "reply": "Tell her the survey peg at marker seven leaned east two inches since thaw. She'll know what that means.", "quest_hook": "m_af_act2_treaty", "state_effect": "maps_merged=true", "faction_delta": {"Frontier Rangers": 5}},
                    ],
                },
            ],
            "missions": [
                {"mission_id": "m_af_act1_sluice", "act": 1, "title": "Act I: The Dry Aqueduct", "objective": "Inspect the eastern sluice valves, question ridge scouts, and recover the missing brass gauge.", "trigger_type": "on_interact_npc", "target_count": 3, "reward_xp": 450, "reward_gold": 190, "reward_item": "Frost-Tempered Dirk", "enabled": True, "factions": ["Sanctum Wardens", "Bazaar Freeholders"], "verbs": ["investigate", "stealth", "negotiate"], "stages": ["Inspect dry canal", "Slip past bridge watch", "Recover brass gauge"], "has_twist": False, "endings": ["Deliver gauge to Aurelia", "Leak gauge to Sable"]},
                {"mission_id": "m_af_act2_treaty", "act": 2, "title": "Act II: Ledger of the Quarry", "objective": "Decode Lyra's star ledger and broker a water-sharing accord between Wardens and Freeholders.", "trigger_type": "on_enter_zone", "target_count": 2, "reward_xp": 620, "reward_gold": 280, "reward_item": "Vanguard Crest Shield", "enabled": True, "factions": ["Bazaar Freeholders", "Frontier Rangers"], "verbs": ["investigate", "negotiate", "craft"], "stages": ["Decode observatory chart", "Confront tax clerk", "Draft valley accord"], "has_twist": True, "endings": ["Equal water accord", "Freeholder tariff revolt"]},
                {"mission_id": "m_af_act3_arena", "act": 3, "title": "Act III: Oath of the Obsidian Ring", "objective": "Confront Warden Korrath in the Obsidian Arena and decide whether to shatter or rebalance the Spire seal.", "trigger_type": "on_defeat_boss", "target_count": 1, "reward_xp": 950, "reward_gold": 480, "reward_item": "Aether Spire Blade", "enabled": True, "is_climax": True, "factions": ["Sanctum Wardens", "Frontier Rangers"], "verbs": ["confront", "parry", "negotiate"], "stages": ["Enter obsidian ring", "Break Korrath's stance", "Set the Spire core"], "has_twist": True, "endings": ["Rebalanced Spire truce", "Shattered seal liberation"]},
            ],
            "items": [
                {"item_id": "item_aether_blade", "name": "Aether Spire Blade", "category": "weapon", "price": 320, "rarity": "legendary", "stock": 4, "perk": "Parry releases a 4m arc wave", "synergy": "Doubles shockwave with Vanguard Crest", "lore": "Forged from a cracked Spire conduit by the first Warden smith."},
                {"item_id": "item_frost_dirk", "name": "Frost-Tempered Dirk", "category": "weapon", "price": 180, "rarity": "rare", "stock": 10, "perk": "Backstabs chill movement speed 30%", "synergy": "Crits against staggered bosses", "lore": "Carried by ridge scouts patrolling the high alpine sluice."},
                {"item_id": "item_vanguard_shield", "name": "Vanguard Crest Shield", "category": "outfit", "price": 240, "rarity": "epic", "stock": 6, "perk": "Perfect blocks restore 15 stamina", "synergy": "Pairs with Aether Spire Blade", "lore": "Dented by Korrath's halberd during the Bazaar bread riot."},
                {"item_id": "item_ranger_cloak", "name": "Culvert Stalker Cloak", "category": "outfit", "price": 210, "rarity": "rare", "stock": 8, "perk": "Reduces enemy detection radius 35%", "synergy": "Boosts Frost-Tempered Dirk", "lore": "Woven from oiled wool so rain runs quiet off the shoulders."},
                {"item_id": "item_sunstone_ring", "name": "Observatory Astrolabe Band", "category": "outfit", "price": 290, "rarity": "epic", "stock": 5, "perk": "Extends spell cooldown haste +18%", "synergy": "Amplifies lantern wards", "lore": "Engraved with Lyra's orbital drift tables."},
                {"item_id": "item_quarry_charm", "name": "Freeholder Brass Seal", "category": "lore_relic", "price": 160, "rarity": "rare", "stock": 12, "perk": "Grants 15% Bazaar merchant discount", "synergy": "Unlocks Sable's backroom stock", "lore": "Stamped by three caravan captains after the aqueduct dried up."},
                {"item_id": "item_hearth_stew", "name": "Bazaar Spiced Mutton Stew", "category": "consumable", "price": 45, "rarity": "common", "stock": 40, "perk": "Restores 60 HP over 8s", "synergy": "None", "lore": "Simmered over cedar coals outside Sable's market tent."},
                {"item_id": "item_frontier_steed", "name": "Ironshod Valley Courser", "category": "vehicle", "price": 520, "rarity": "legendary", "stock": 2, "perk": "+45% overland sprint speed", "synergy": "Ignores muddy canal slowdown", "lore": "Bred in the northern pastures to outrun highland storms."},
            ],
            "upgrade_sinks": ["Anvil Blade Tempering (150g)", "Bazaar Stall Investment (300g)", "Spire Conduit Calibration (450g)"],
            "lore_shards": [
                "Shard 01: Aurelia Guardian signed the Act 1 sluice rationing order when valley rainfall fell forty percent.",
                "Shard 02: Sable Merchant hid grain tallies proving Bazaar Freeholders paid double tribute for dry canals.",
                "Shard 03: Orion Scout tracked armored bootprints between the Observatory Tower and the broken eastern aqueduct.",
                "Shard 04: Korrath threw down his Sanctum Warden seal after finding the falsified quarry pressure ledger.",
                "Shard 05: The Aether Spire Blade still hums at the same frequency as the central Sanctum core crystal.",
                "Shard 06: Frontier Rangers keep an unmarked culvert key beneath the stone bridge for emergency evacuations.",
            ],
        },
        "neon_harbor": {
            "world_state_flags": ["grid_key_holder", "precinct_warrant_active", "echo_memory_restored"],
            "dialogue": [
                {
                    "npc_id": "kuro_chef",
                    "name": "Kuro, Midnight Noodle Chef",
                    "role": "Informant",
                    "faction": "Harbor Locals",
                    "voice_emotion": "warm_mystical",
                    "greeting": "Sit down, stop dripping on my ledger, and eat before the broth separates. No, I'm not giving you the wrapper off stool three for free—my generator burned four hours of diesel during the Sector Four blackout and nobody from Precinct Nine paid my fuel tab.",
                    "branches": [
                        {"choice": "Put the diesel on my tab and slide the wrapper over.", "reply": "Now we're talking. Timestamp on the margin matches the exact minute the streetlamps went dark outside my awning. Don't fold it near a scanner.", "quest_hook": "m_neon_act1_noodle_clue", "state_effect": "kuro_wrapper_obtained=true", "faction_delta": {"Harbor Locals": 8}},
                        {"choice": "Skip the soup—who actually cut the pier relay?", "reply": "Guy with a busted left knee paid in a bent monorail slug and took the freight lift before the drones even finished their sweep. Didn't touch his noodles, either—that's how you know he was guilty.", "quest_hook": "m_neon_act2_skybridge_relay", "state_effect": "relay_suspect_named=true", "faction_delta": {"Harbor Locals": 4}},
                        {"choice": "Give me a bowl anyway; you look like you haven't slept.", "reply": "Hah. Keep talking like that and I'll throw in extra scallions. Eat fast—Vance's shoes get louder every time he skips dinner.", "quest_hook": "", "state_effect": "ramen_buff_active=true", "faction_delta": {"Harbor Locals": 5}},
                    ],
                },
                {
                    "npc_id": "dr_sera_clinic",
                    "name": "Dr. Sera, Chrome Clinic",
                    "role": "Ripperdoc",
                    "faction": "Free Medics",
                    "voice_emotion": "cool_tactical",
                    "greeting": "Door stays locked until you tell me whether you're bleeding or carrying a warrant. I've already reseated six pairs of unregistered optics since Tuesday, my anesthetic tray is down to half-vials, and I am not losing my clinic license because you got sentimental.",
                    "branches": [
                        {"choice": "Trace the ping on Netlink box four before Precinct Nine does.", "reply": "Fine—plug it into the bench port, not my main bus. Somebody bounced Echo's relay packets through the glass skybridge so the billing logs would point at my meter instead of theirs.", "quest_hook": "m_neon_act2_skybridge_relay", "state_effect": "ping_traced=true", "faction_delta": {"Free Medics": 9}},
                        {"choice": "Fit me with a signal baffle; I'll cover your missing vials.", "reply": "Hold still and bite the strip. This copper mesh won't make you invisible, just boring enough that the blimp sweepers skip your alley.", "quest_hook": "m_neon_act3_alley_pursuit", "state_effect": "scrambler_installed=true", "faction_delta": {"Free Medics": 6, "Precinct Nine": -5}},
                        {"choice": "Look at the brass bevel inside Echo's cracked lens.", "reply": "Wait... hand me the loupe. Nobody on the docks files brass by hand anymore—that toolmark comes straight out of the Megapyramid executive shop. Why would they build a fugitive they're trying to erase?", "quest_hook": "m_neon_act4_rooftop_confrontation", "state_effect": "megapyramid_origin_proven=true", "faction_delta": {"Free Medics": 10}},
                    ],
                },
                {
                    "npc_id": "detective_vance",
                    "name": "Detective Vance, Precinct Nine",
                    "role": "Investigator",
                    "faction": "Precinct Nine",
                    "voice_emotion": "somber_intense",
                    "greeting": "Look, if you're going to lie to me, at least pick a lie that survives cross-checking against the bridge toll logs. My captain already buried my Megapyramid audit once this week; I'd rather not spend Friday explaining why a dock electrician phoned my extension at 2 a.m. and only breathed.",
                    "branches": [
                        {"choice": "Read the breaker timestamps yourself—your captain signed them.", "reply": "Let me see that. ...Damn it. That's his personal clearance stamp on line four. Give me ten minutes to pull my spare badge from the locker; don't let anyone see us leave through the lobby.", "quest_hook": "m_neon_act4_rooftop_confrontation", "state_effect": "vance_turned_ally=true", "faction_delta": {"Precinct Nine": 12}},
                        {"choice": "Check your own precinct before grilling me. I'm walking.", "reply": "Go ahead, see how far you get before the freight-lift gates lock down. You think you're protecting Echo, but you're just handing my captain an excuse to send drones instead of me.", "quest_hook": "m_neon_act3_alley_pursuit", "state_effect": "precinct_pursuit_active=true", "faction_delta": {"Precinct Nine": -12, "Harbor Syndicate": 8}},
                        {"choice": "Drop the clinic raids and I'll hand you the real name.", "reply": "I can't erase a precinct warrant, but I can accidentally misfile two cabinets in cold storage until Monday. Give me the name on the breaker order and we'll see how honest we both are.", "quest_hook": "m_neon_act4_rooftop_confrontation", "state_effect": "amnesty_deal_offered=true", "faction_delta": {"Precinct Nine": 4, "Free Medics": 6}},
                    ],
                },
                {
                    "npc_id": "echo_synth",
                    "name": "Echo, Rogue Synth",
                    "role": "Fugitive",
                    "faction": "Harbor Syndicate",
                    "voice_emotion": "mysterious",
                    "greeting": "Do you ever forget the melody of a song you hummed yesterday, and wonder whether someone pruned it while you slept? My warranty clock hits zero at six. Tell me—did Vance ask about my coat or my name?",
                    "branches": [
                        {"choice": "Upload the emancipation key.", "reply": "Thirty seconds of dark hallways, then nobody has to ask permission to remember Tuesday.", "quest_hook": "m_neon_act4_rooftop_confrontation", "state_effect": "synths_freed=true", "faction_delta": {"Harbor Syndicate": 15, "Precinct Nine": -8}},
                        {"choice": "Copy the key for Dr. Sera's clinic.", "reply": "Clever. No sirens, no speeches—just fifty quiet mornings that weren't scheduled.", "quest_hook": "m_neon_act4_rooftop_confrontation", "state_effect": "quiet_clinic_patch=true", "faction_delta": {"Free Medics": 12, "Harbor Syndicate": 6}},
                    ],
                },
            ],
            "missions": [
                {"mission_id": "m_neon_act1_noodle_clue", "act": 1, "title": "Act I: Noodle Stall Cipher", "objective": "Question Kuro at Midnight Ramen, scan the chopstick cipher, and trace the courier's wet footprints.", "trigger_type": "on_interact_npc", "target_count": 1, "reward_xp": 420, "reward_gold": 180, "reward_item": "Midnight Ramen Bowl", "enabled": True, "factions": ["Harbor Locals", "Precinct Nine"], "verbs": ["investigate", "negotiate", "hack"], "stages": ["Eat at Kuro Ramen", "Decode wrapper cipher", "Scan alley terminal"], "has_twist": False, "endings": ["Tip off Dr. Sera", "Report cipher to Vance"]},
                {"mission_id": "m_neon_act2_skybridge_relay", "act": 2, "title": "Act II: Skybridge Relay Blackout", "objective": "Cross the glass skybridges, splice 4 netlink conduits, and uncover who ordered the harbor blackout.", "trigger_type": "on_enter_zone", "target_count": 4, "reward_xp": 580, "reward_gold": 260, "reward_item": "Monorail Data Shard", "enabled": True, "factions": ["Free Medics", "Precinct Nine"], "verbs": ["hack", "infiltrate", "investigate"], "stages": ["Reach glass skybridge", "Bypass 4 conduits", "Extract corporate outage log"], "has_twist": True, "endings": ["Expose corporate blackout", "Sell log to Syndicate"]},
                {"mission_id": "m_neon_act3_alley_pursuit", "act": 3, "title": "Act III: Monsoon Alley Pursuit", "objective": "Evade hovering searchlight blimps and intercept Echo before Precinct spinners lock down the freight lift.", "trigger_type": "on_finish_lap", "target_count": 2, "reward_xp": 700, "reward_gold": 320, "reward_item": "Neon Katana", "enabled": True, "factions": ["Harbor Syndicate", "Precinct Nine"], "verbs": ["chase", "stealth", "negotiate"], "stages": ["Dodge blimp searchlight", "Vault wet container pier", "Corner Echo at freight lift"], "has_twist": True, "endings": ["Shield Echo from Precinct", "Capture Echo's key"]},
                {"mission_id": "m_neon_act4_rooftop_confrontation", "act": 4, "title": "Act IV: Rain Over the Megapyramid", "objective": "Ride the rooftop elevator to the skydeck, confront the grid architect, and choose Neon Harbor's future.", "trigger_type": "on_defeat_boss", "target_count": 1, "reward_xp": 980, "reward_gold": 520, "reward_item": "Spinner-9 Aerial Interceptor", "enabled": True, "is_climax": True, "factions": ["Harbor Syndicate", "Free Medics", "Precinct Nine"], "verbs": ["confront", "hack", "negotiate"], "stages": ["Ascend rooftop lift", "Disable security drone", "Execute final grid choice"], "has_twist": True, "endings": ["Open Synth Emancipation", "Silent Clinic Underground", "Precinct Reform Pact"]},
            ],
            "items": [
                {"item_id": "item_neon_katana", "name": "Neon Thermal Katana", "category": "weapon", "price": 340, "rarity": "epic", "stock": 6, "perk": "Slices cyber-shields with +35% thermal bleed", "synergy": "Chains EMP burst with Cyan Optical Visor", "lore": "Tempered in plasma arc coolant salvaged from a crashed maglev."},
                {"item_id": "item_pulse_pistol", "name": "Precinct-9 Arc Sidearm", "category": "weapon", "price": 250, "rarity": "rare", "stock": 10, "perk": "Charged shot disables drone turrets 4s", "synergy": "Auto-locks scanned targets", "lore": "Standard issue for rain-beat detectives patrolling Sector Four."},
                {"item_id": "item_cyber_visor", "name": "Cyan Optical Half-Visor", "category": "outfit", "price": 220, "rarity": "epic", "stock": 12, "perk": "Highlights hackable conduits through rain & smog", "synergy": "Boosts Neon Thermal Katana crit 20%", "lore": "Calibrated by Dr. Sera to cut through searchlight glare."},
                {"item_id": "item_chrome_coat", "name": "Obsidian Kevlar Trenchcoat", "category": "outfit", "price": 290, "rarity": "epic", "stock": 8, "perk": "Absorbs 25% ballistic & rain-shock damage", "synergy": "Pairs with Chrome Prosthetic Arm", "lore": "High popped collar shields neural ports from acid drizzle."},
                {"item_id": "item_chrome_arm", "name": "Brushed Chrome Cyber-Forearm", "category": "outfit", "price": 380, "rarity": "legendary", "stock": 4, "perk": "Unlocks direct jack-in breach +40% hack speed", "synergy": "Doubles melee impact recoil", "lore": "Machined from titanium alloy inside a dockside foundry."},
                {"item_id": "item_data_shard", "name": "Monorail Relay Data Shard", "category": "lore_relic", "price": 150, "rarity": "rare", "stock": 15, "perk": "Reveals hidden skyline terminal codes", "synergy": "Grants +15% netlink payout", "lore": "Still warm from Relay Four's melting optical switch."},
                {"item_id": "item_ramen_bowl", "name": "Kuro Midnight Tonkotsu", "category": "consumable", "price": 45, "rarity": "common", "stock": 50, "perk": "Restores 75 HP and steadies aim 90s", "synergy": "None", "lore": "Simmered eighteen hours under neon rain in Kuro's copper kettle."},
                {"item_id": "item_synth_drink", "name": "Synth-Drink Neon Electrolyte", "category": "consumable", "price": 35, "rarity": "common", "stock": 60, "perk": "Instant +40% stamina regen for 30s", "synergy": "None", "lore": "Dispensed ice-cold outside Dr. Sera's Chrome Clinic."},
                {"item_id": "item_spinner_9", "name": "Spinner-9 Aerial Interceptor", "category": "vehicle", "price": 680, "rarity": "mythic", "stock": 2, "perk": "Vertical takeoff across all 3 skyline tiers", "synergy": "Bypasses Precinct street barricades", "lore": "Twin-ducted hover turbine tuned to outrun monsoon updrafts."},
            ],
            "upgrade_sinks": ["Chrome Clinic Cyberware Overclock (250hc)", "Spinner Turbine Tuning (450hc)", "Netlink Deck Firmware Flash (180hc)"],
            "lore_shards": [
                "Shard 01: Kuro Chef recorded the exact minute the Sector Four outage killed every streetlamp outside Midnight Ramen.",
                "Shard 02: Dr. Sera Clinic invoice logs prove six unregistered synths received emergency optic repairs this week.",
                "Shard 03: Detective Vance filed an internal protest after Precinct Nine sealed the Megapyramid audit.",
                "Shard 04: Echo Synth hid the emancipation key across four Netlink terminals flanking the glass skybridge.",
                "Shard 05: Monorail Data Shard telemetry shows corporate Spinners flying cargo out before the blackout hit.",
                "Shard 06: Harbor Syndicate couriers use glowing umbrella colors to signal safe alleys during blimp sweeps.",
            ],
        },
        "zen_sanctuary": {
            "world_state_flags": ["cedar_accord_status", "koi_bell_rung", "kiln_smoke_cleared"],
            "dialogue": [
                {
                    "npc_id": "hana_keeper",
                    "name": "Hana, Tea Pavilion Keeper",
                    "role": "Sanctuary Host",
                    "faction": "Cedar Monks",
                    "voice_emotion": "calm_serene",
                    "greeting": "Please don't apologize—my tea was already lukewarm before you reached the bridge. Funny how Kenji swears his tile kiln never smokes, yet I've rinsed grey coal grit off the shrine linens three mornings running. You wouldn't tell an old woman she's imagining soot, would you?",
                    "branches": [
                        {"choice": "Let me check the pond ash before you accuse the guild.", "reply": "Look beneath the third stepping-stone where the eddy slows. Pine bark floats; damp charcoal sinks. Tell me which one sits on my koi gravel.", "quest_hook": "m_zen_act1_ash", "state_effect": "pond_sampled=true", "faction_delta": {"Cedar Monks": 8}},
                        {"choice": "Ring the pagoda bell and make both sides answer in public.", "reply": "If you pull that rope hard enough to wake the elders, make sure your proof is cleaner than my sleeves—neither guild forgives an embarrassment.", "quest_hook": "m_zen_act3_council", "state_effect": "council_called=true", "faction_delta": {"Cedar Monks": 10}},
                        {"choice": "Pour a fresh cup first; nobody solves a feud hungry.", "reply": "Mmm. At least someone in this valley still remembers manners. Sit—and don't mention the carpenter until the kettle whistles.", "quest_hook": "", "state_effect": "tea_calm_buff=true", "faction_delta": {"Cedar Monks": 5}},
                    ],
                },
                {
                    "npc_id": "kenji_artisan",
                    "name": "Kenji, Lantern Smith",
                    "role": "Artisan",
                    "faction": "Valley Timber Guild",
                    "voice_emotion": "warm_mystical",
                    "greeting": "If Hana sent you over here to lecture me about chimney smoke, save your breath and help me brace this eave. Twelve monastery roof tiles cracked in the frost—she wants them baked by Thursday, she just doesn't want to smell the fire that bakes them.",
                    "branches": [
                        {"choice": "What if we build a baffled stone flue that traps the ash?", "reply": "Over wet river gravel? Hold on—if the draft slows through a double chamber, the grit drops before the stack... alright, stop lecturing and hand me the charcoal stick.", "quest_hook": "m_zen_act2_flue", "state_effect": "clean_kiln_planned=true", "faction_delta": {"Valley Timber Guild": 12, "Cedar Monks": 8}},
                        {"choice": "Bank the western kiln until the council votes.", "reply": "Sure, and when spring rain rots the pagoda ceiling, you can stand up there holding an umbrella! Tell the monks I'll fire after dusk, not a minute sooner.", "quest_hook": "m_zen_act3_council", "state_effect": "kiln_ban_demanded=true", "faction_delta": {"Valley Timber Guild": -10, "Cedar Monks": 6}},
                        {"choice": "Show me why the pond ash doesn't match your cedar kiln.", "reply": "Touch my ash pit—dry white cedar dust, soft as flour. Whatever blackened Hana's tablecloth came from an illegal coal pit upriver, and she won't listen to me long enough to check.", "quest_hook": "m_zen_act1_ash", "state_effect": "lantern_carved=true", "faction_delta": {"Valley Timber Guild": 6}},
                    ],
                },
                {
                    "npc_id": "taro_ferryman",
                    "name": "Taro, River Ferryman",
                    "role": "Guide",
                    "faction": "River Boatmen",
                    "voice_emotion": "friendly_confident",
                    "greeting": "Hop in the bow, not the stern—my knees aren't what they were in '19. Somebody's been floating unmarked logs past the bend after dark; bumped my hull twice last Tuesday and nearly spilled my lunchbox.",
                    "branches": [
                        {"choice": "Ferry river clay up to Kenji's kiln.", "reply": "Load two buckets forward so we don't scrape the gravel bar. Easy work if you pull steady.", "quest_hook": "m_zen_act2_flue", "state_effect": "clay_ferried=true", "faction_delta": {"River Boatmen": 9}},
                        {"choice": "Track illegal cedar logging upstream.", "reply": "Fresh sawdust by the hollow stump—wide axe-cuts, way sloppier than Kenji's apprentices ever leave.", "quest_hook": "m_zen_act1_ash", "state_effect": "poachers_spotted=true", "faction_delta": {"River Boatmen": 8, "Cedar Monks": 6}},
                        {"choice": "Feed the golden koi at dusk.", "reply": "Toss crumbs near the reeds, not the middle. The big spotted one's shy since a heron clipped its fin.", "quest_hook": "", "state_effect": "koi_blessing=true", "faction_delta": {"River Boatmen": 4}},
                    ],
                },
            ],
            "missions": [
                {"mission_id": "m_zen_act1_ash", "act": 1, "title": "Act I: Ash on the Koi Pond", "objective": "Sample kiln soot by the pond, track illegal cedar stumps upstream, and light 3 sanctuary lanterns.", "trigger_type": "on_interact_npc", "target_count": 3, "reward_xp": 410, "reward_gold": 170, "reward_item": "Bamboo Wind Flute", "enabled": True, "factions": ["Cedar Monks", "River Boatmen"], "verbs": ["investigate", "explore", "meditate"], "stages": ["Inspect pond ash", "Follow river bend", "Light 3 shrine lanterns"], "has_twist": False, "endings": ["Blame Timber Guild", "Expose outside poachers"]},
                {"mission_id": "m_zen_act2_flue", "act": 2, "title": "Act II: The Smokeless Kiln", "objective": "Ferry river clay with Taro and help Kenji build a baffled clean-burn flue for the valley.", "trigger_type": "on_enter_zone", "target_count": 3, "reward_xp": 560, "reward_gold": 240, "reward_item": "Vermilion Silk Haori", "enabled": True, "factions": ["Valley Timber Guild", "River Boatmen"], "verbs": ["craft", "escort", "negotiate"], "stages": ["Gather river clay", "Draft chimney baffle", "Test fire kiln"], "has_twist": True, "endings": ["Clean kiln harmony", "Guild relocates downriver"]},
                {"mission_id": "m_zen_act3_council", "act": 3, "title": "Act III: Bell Beneath the Pagoda", "objective": "Convene monks and artisans at the three-tier pagoda and forge a lasting Cedar Basin covenant.", "trigger_type": "on_interact_npc", "target_count": 2, "reward_xp": 820, "reward_gold": 380, "reward_item": "Koto of Still Waters", "enabled": True, "is_climax": True, "factions": ["Cedar Monks", "Valley Timber Guild"], "verbs": ["negotiate", "meditate", "confront"], "stages": ["Strike bronze bell", "Present poacher evidence", "Seal basin covenant"], "has_twist": True, "endings": ["Shared Cedar Covenant", "Protected Monastery Reserve"]},
            ],
            "items": [
                {"item_id": "item_silk_haori", "name": "Vermilion Silk Haori", "category": "outfit", "price": 220, "rarity": "epic", "stock": 8, "perk": "Slows stamina drain 25% while traversing hills", "synergy": "Doubles shrine meditation calm duration", "lore": "Dyed with mountain madder root and stitched at Hana's pavilion."},
                {"item_id": "item_wind_flute", "name": "Shakuhachi Bamboo Flute", "category": "weapon", "price": 190, "rarity": "rare", "stock": 10, "perk": "Acoustic note calms hostile beasts in 8m radius", "synergy": "Calls golden koi to surface", "lore": "Cut from a seven-year culm grown beside the stone torii."},
                {"item_id": "item_koto_still", "name": "Koto of Still Waters", "category": "weapon", "price": 360, "rarity": "legendary", "stock": 3, "perk": "Harmonic chord clears fog & reveals hidden paths", "synergy": "Pairs with Vermilion Silk Haori", "lore": "Strung with twisted silk gifted to the first pagoda keeper."},
                {"item_id": "item_granite_lantern", "name": "Kenji's Moss Lantern", "category": "lore_relic", "price": 160, "rarity": "rare", "stock": 12, "perk": "Warms nearby allies +12% stamina recovery", "synergy": "Illuminates concealed river trails", "lore": "Chiseled from valley basalt with crisp maple-leaf vents."},
                {"item_id": "item_tabi_boots", "name": "Silent Cedar Tabi", "category": "outfit", "price": 175, "rarity": "rare", "stock": 10, "perk": "Zero footstep splash across shallow streams", "synergy": "Boosts stealth observation", "lore": "Rubber-soled woven cloth favored by Taro's ferry crew."},
                {"item_id": "item_koi_charm", "name": "Gilded Koi Talisman", "category": "lore_relic", "price": 240, "rarity": "epic", "stock": 6, "perk": "+20% crafting quality on kiln & tea recipes", "synergy": "Pairs with Moss Lantern", "lore": "Hammered brass pendant blessed beneath the pagoda eaves."},
                {"item_id": "item_matcha_cup", "name": "Stone-Ground Matcha Bowl", "category": "consumable", "price": 40, "rarity": "common", "stock": 50, "perk": "Restores 50 HP and sharpens focus 60s", "synergy": "None", "lore": "Whisked fresh with spring water from the bamboo ridge."},
                {"item_id": "item_river_skiff", "name": "Cedar Mist Skiff", "category": "vehicle", "price": 460, "rarity": "legendary", "stock": 2, "perk": "Glides smoothly across koi basins & river bends", "synergy": "Carries kiln clay cargo", "lore": "Peg-joined without iron nails so it never rusts in mountain fog."},
            ],
            "upgrade_sinks": ["Pagoda Lantern Restoration (140jp)", "Clean-Flue Kiln Upgrade (280jp)", "Tea Garden Terrace Expansion (360jp)"],
            "lore_shards": [
                "Shard 01: Hana Keeper recorded cedar pollen counts every spring for forty years beside the pagoda.",
                "Shard 02: Kenji Artisan proved the ash blew from an unpermitted charcoal pit, not the guild tile kiln.",
                "Shard 03: Taro Ferryman found unmarked timber sled tracks past the northern bamboo grove.",
                "Shard 04: The Vermilion Silk Haori bears the dual crest of Cedar Monks and Valley Timber Guild.",
                "Shard 05: Three-tier pagoda beams were raised without iron spikes using interlocking cedar joinery.",
                "Shard 06: Striking the bronze sanctuary bell at dusk carries cleanly across all four valley terraces.",
            ],
        },
        "sunset_speedway": {
            "world_state_flags": ["telemetry_unlock_passed", "canyon_rivalry_settled", "grand_prix_trophy"],
            "dialogue": [
                {
                    "npc_id": "vega_chief",
                    "name": "Vega, Track Marshal",
                    "role": "Race Director",
                    "faction": "Apex Motorsport Board",
                    "voice_emotion": "energetic_hype",
                    "greeting": "Nobody gets a paddock pass just for owning shiny driving shoes. Turn three goes blind at 5:40, I already dragged two rookies out of the gravel this week, and the Board still thinks I'm covering for whoever clocked that 54.2s ghost lap. Run clean or stay behind the wall.",
                    "branches": [
                        {"choice": "Give me two flying laps—judge the stopwatch, not my boots.", "reply": "Stay off the salt dust at exit or you lose six tenths before the crest. Spare gloves are in bay one; don't ask whose name is crossed out inside the cuff.", "quest_hook": "m_ss_act1_qualifier", "state_effect": "qualifier_active=true", "faction_delta": {"Apex Motorsport Board": 10}},
                        {"choice": "You know the factory ECU lock is rigged—why enforce it?", "reply": "Because the last kid who cracked a boost table by ear melted a radiator straight onto my pit lane. Bring me a clean dyno sheet at 7,800 RPM and maybe I'll fight the Board for you.", "quest_hook": "m_ss_act2_ecu", "state_effect": "policy_challenged=true", "faction_delta": {"Canyon Drift Syndicate": 8, "Apex Motorsport Board": -4}},
                        {"choice": "Is Boost Pad Four actually safe at sunset?", "reply": "Spikes half a volt whenever the coastal wind dies down. Square your front wheels before the stripe unless you enjoy explaining bent tie-rods to insurance.", "quest_hook": "m_ss_act1_qualifier", "state_effect": "pad_intel_known=true", "faction_delta": {"Apex Motorsport Board": 5}},
                    ],
                },
                {
                    "npc_id": "torque_tuner",
                    "name": "Torque, Garage Tuner",
                    "role": "Tuner",
                    "faction": "Canyon Drift Syndicate",
                    "voice_emotion": "friendly_confident",
                    "greeting": "Pass me the ten-millimeter before it rolls under the oil pan—thanks. See that little blue seal on the ECU box? Factory claims it's for engine safety, except it quietly pulls twelve percent boost the exact second an independent car gets within two car-lengths of their pace driver.",
                    "branches": [
                        {"choice": "Flash an open-source map we can prove on Vega's dyno.", "reply": "Now you're thinking like an engineer instead of a street punk. We keep knock margins cleaner than the factory tune, hand Vega the printout, and watch the sponsors sweat.", "quest_hook": "m_ss_act2_ecu", "state_effect": "open_ecu_built=true", "faction_delta": {"Canyon Drift Syndicate": 12, "Apex Motorsport Board": 6}},
                        {"choice": "Skip the politics—bolt on the carbon aero and let me drive.", "reply": "Two degrees steeper on the rear lip buys you grip in the hairpin, costs you four clicks on the straight. Your funeral if you miss the braking marker.", "quest_hook": "m_ss_act3_grandprix", "state_effect": "aero_fitted=true", "faction_delta": {"Canyon Drift Syndicate": 6}},
                        {"choice": "Whose telemetry trace is taped behind your bench?", "reply": "Rina's canyon qualifier before the factory team scrubbed it. Look at that tiny brake tap before Pad Four—nobody teaches that; you either feel the rear squat or you hit the wall.", "quest_hook": "m_ss_act3_grandprix", "state_effect": "rival_telemetry_read=true", "faction_delta": {"Canyon Drift Syndicate": 5}},
                    ],
                },
                {
                    "npc_id": "rina_rival",
                    "name": "Rina, Canyon Drift Rival",
                    "role": "Rival Driver",
                    "faction": "Canyon Drift Syndicate",
                    "voice_emotion": "cool_tactical",
                    "greeting": "Brand-new visor—not even a single bug smudge yet. Cute. If Torque sent you over to ask whether I want my thermos back, tell him the lid leaks. Two laps from the gantry, loser buys tacos.",
                    "branches": [
                        {"choice": "Accept a two-lap sunset showdown.", "reply": "Deal. No drafting excuses, no cold-tire speeches—just stopwatches and rear tires.", "quest_hook": "m_ss_act3_grandprix", "state_effect": "showdown_accepted=true", "faction_delta": {"Canyon Drift Syndicate": 10}},
                        {"choice": "Team up against the corporate pace team.", "reply": "Wait, you want to bump-draft the factory car on the back straight? Ha—alright, maybe you're not boring after all. Tuck in two feet off my bumper.", "quest_hook": "m_ss_act2_ecu", "state_effect": "draft_pact_formed=true", "faction_delta": {"Canyon Drift Syndicate": 8, "Apex Motorsport Board": 4}},
                        {"choice": "Ask why she left the factory squad.", "reply": "Their chief engineer taped a yellow sticker over my rev counter so I'd finish third for the tire ad. I peeled it off on the cooldown lap and handed him the keys.", "quest_hook": "m_ss_act3_grandprix", "state_effect": "factory_fix_exposed=true", "faction_delta": {"Canyon Drift Syndicate": 6}},
                    ],
                },
            ],
            "missions": [
                {"mission_id": "m_ss_act1_qualifier", "act": 1, "title": "Act I: Copper Horizon Qualifier", "objective": "Clock a clean qualifying lap, sample boost-pad traction, and earn Vega's paddock pass.", "trigger_type": "on_finish_lap", "target_count": 2, "reward_xp": 480, "reward_gold": 210, "reward_item": "Carbon Drift Diffuser", "enabled": True, "factions": ["Apex Motorsport Board", "Canyon Drift Syndicate"], "verbs": ["race", "investigate", "tune"], "stages": ["Warm tire lap", "Inspect Pad Four", "Post clean qualifier"], "has_twist": False, "endings": ["Factory class entry", "Wildcard tuner slot"]},
                {"mission_id": "m_ss_act2_ecu", "act": 2, "title": "Act II: Open-Source Boost", "objective": "Dyno-test Torque's safe ECU map, uncover factory sandbagging logs, and win Board approval.", "trigger_type": "on_interact_npc", "target_count": 3, "reward_xp": 640, "reward_gold": 290, "reward_item": "Twin-Scroll Nitro Core", "enabled": True, "factions": ["Canyon Drift Syndicate", "Apex Motorsport Board"], "verbs": ["tune", "investigate", "negotiate"], "stages": ["Run dyno calibration", "Audit factory telemetry", "Present safety proof"], "has_twist": True, "endings": ["Unrestricted tuner class", "Board compromises on hybrid boost"]},
                {"mission_id": "m_ss_act3_grandprix", "act": 3, "title": "Act III: Sunset Grand Prix Showdown", "objective": "Duel Rina and the factory pace car across the full speedway oval at golden hour.", "trigger_type": "on_finish_lap", "target_count": 3, "reward_xp": 920, "reward_gold": 490, "reward_item": "Crimson GT Aero Kit", "enabled": True, "is_climax": True, "factions": ["Apex Motorsport Board", "Canyon Drift Syndicate"], "verbs": ["race", "drift", "confront"], "stages": ["Launch off start gantry", "Hold slipstream Turn Two", "Cross checkered finish"], "has_twist": True, "endings": ["Crown independent champion", "Unite syndicate and board"]},
            ],
            "items": [
                {"item_id": "item_nitro_core", "name": "Twin-Scroll Nitro Core", "category": "vehicle", "price": 320, "rarity": "epic", "stock": 6, "perk": "+28% boost thrust with zero overheat knock", "synergy": "Recharges 2x faster during clean drifts", "lore": "Hand-welded by Torque from titanium billet in Pit Bay Two."},
                {"item_id": "item_aero_kit", "name": "Crimson GT Aero Kit", "category": "vehicle", "price": 460, "rarity": "legendary", "stock": 3, "perk": "+22% cornering grip above 140 km/h", "synergy": "Pairs with Carbon Drift Diffuser", "lore": "Wind-tunnel sculpted after Rina's canyon time-attack run."},
                {"item_id": "item_diffuser", "name": "Carbon Drift Diffuser", "category": "outfit", "price": 210, "rarity": "rare", "stock": 10, "perk": "Stabilizes rear slip angle by 18%", "synergy": "Boosts Twin-Scroll Nitro charge", "lore": "Still bears faint rubber scuffs from Turn Three curbs."},
                {"item_id": "item_sapphire_helmet", "name": "Apex Aero Sapphire Helmet", "category": "outfit", "price": 250, "rarity": "epic", "stock": 8, "perk": "Cuts sunset glare & displays live apex deltas", "synergy": "Syncs with ECU Telemetry Chip", "lore": "Autoclave-cured carbon shell rated for 260 km/h impacts."},
                {"item_id": "item_ecu_chip", "name": "Open-Spec Telemetry Chip", "category": "lore_relic", "price": 175, "rarity": "rare", "stock": 12, "perk": "Unlocks live shift-point chime & +5% torque", "synergy": "Required for unrestricted tuner class", "lore": "Signed by both Torque and Marshal Vega after the audit."},
                {"item_id": "item_ceramic_brakes", "name": "Carbon-Ceramic Rotor Set", "category": "weapon", "price": 280, "rarity": "epic", "stock": 7, "perk": "Cuts hairpin braking distance by 20%", "synergy": "Zero fade on multi-lap finals", "lore": "Glows cherry-amber under twilight downshifts."},
                {"item_id": "item_octane_can", "name": "High-Octane Pit Blend", "category": "consumable", "price": 45, "rarity": "common", "stock": 50, "perk": "Instant full nitro bar for 1 lap", "synergy": "None", "lore": "Smells like race fuel and desert sage."},
                {"item_id": "item_gt_coupe", "name": "Crimson GT Coupe RS", "category": "vehicle", "price": 620, "rarity": "mythic", "stock": 2, "perk": "Balanced 50/50 chassis + active rear wing", "synergy": "Accepts all Syndicate aero upgrades", "lore": "Built to carve Sunset Speedway's 1200m canyon loop."},
            ],
            "upgrade_sinks": ["Dyno ECU Calibration (180ac)", "Wind-Tunnel Aero Balance (320ac)", "Pit Crew Tire Strategy (120ac)"],
            "lore_shards": [
                "Shard 01: Marshal Vega logged a 54.2s ghost split recorded by an unregistered Crimson GT Coupe.",
                "Shard 02: Torque Tuner discovered factory ECU locks cut boost twelve percent whenever rivals pulled ahead.",
                "Shard 03: Rina Rival kept the scrubbed telemetry disk from the canyon qualifier that ended her factory contract.",
                "Shard 04: Sunset Speedway's outer banking was poured over an old desert salt-flat testing runway.",
                "Shard 05: Boost Pad Four draws extra current from the main gantry generator at dusk.",
                "Shard 06: Canyon Drift Syndicate mechanics stamp a tiny wrench emblem inside every open-spec diffuser.",
            ],
        },
        "sunken_catacombs": {
            "world_state_flags": ["bell_seal_state", "reliquary_pact", "crypt_warden_judgment"],
            "dialogue": [
                {
                    "npc_id": "vesper_warden",
                    "name": "Warden Vesper",
                    "role": "Crypt Keeper",
                    "faction": "Bell Wardens",
                    "voice_emotion": "somber_intense",
                    "greeting": "Keep your hand cupped around that wick—I only have four dry matches left, and if the east draft kills it, neither of us is walking back up in the dark. Marrow swears the cold braziers are just split plumbing; he wasn't the one who found the previous warden's boots pointed toward the sealed nave.",
                    "branches": [
                        {"choice": "I'll relight the east braziers quietly—no bell, no panic.", "reply": "Take the clay flask and walk heel-first so the puddles don't slap. Floodwater split the brass oil feed past the iron screen; three warm drops on each wick, then get out.", "quest_hook": "m_sc_act1_braziers", "state_effect": "silent_relight=true", "faction_delta": {"Bell Wardens": 10}},
                        {"choice": "You sealed the nave to hide something, not just boots.", "reply": "Believe whatever keeps your knees steady. I poured the wax because whatever drank the oil didn't leave footprints coming back out.", "quest_hook": "m_sc_act2_epitaphs", "state_effect": "nave_secret_heard=true", "faction_delta": {"Bell Wardens": 5}},
                        {"choice": "Sealing it only delays the flood. I'm ringing the bell.", "reply": "Then lace your boots tight before you touch the chain—I'm not hauling another volunteer up forty wet steps.", "quest_hook": "m_sc_act3_bell", "state_effect": "bell_challenge_sworn=true", "faction_delta": {"Bell Wardens": -4, "Ashen Reliquary": 8}},
                    ],
                },
                {
                    "npc_id": "ash_peddler",
                    "name": "The Ashen Peddler",
                    "role": "Relic Trader",
                    "faction": "Ashen Reliquary",
                    "voice_emotion": "mysterious",
                    "greeting": "Before you ask—no, I don't sell haunted crowns, I sell dry wool socks, brass spoons, and charcoal rubbings of slab four. Everyone marches down here looking noble until their toes go numb past the second archway. Five silver, and I'll even tell you which epitaph the Wardens tried to chisel off.",
                    "branches": [
                        {"choice": "Give me the four wing rubbings—skip the sales pitch.", "reply": "Smart buyer. Ignore the pious verse at the top and read the cook's scrawl in the margin: whoever survived the last frost ran out of chisel room right after 'ember salt.'", "quest_hook": "m_sc_act2_epitaphs", "state_effect": "epitaphs_bought=true", "faction_delta": {"Ashen Reliquary": 10}},
                        {"choice": "Trade your sealed oil flask for this stamped silver.", "reply": "Check the wax stopper yourself—I don't cheat repeat customers, bad for knees. Give it one shake before you pour.", "quest_hook": "m_sc_act1_braziers", "state_effect": "oil_acquired=true", "faction_delta": {"Ashen Reliquary": 6}},
                        {"choice": "Half the rings in your tray are painted tin.", "reply": "Alright, alright, my cousin stamps the rings upstairs! That heavy bronze bell-tongue wrapped in burlap, though? Pulled it out of the drainpipe myself—and Vesper would pay double to bury it again.", "quest_hook": "m_sc_act3_bell", "state_effect": "true_clapper_found=true", "faction_delta": {"Ashen Reliquary": -5, "Bell Wardens": 9}},
                    ],
                },
                {
                    "npc_id": "brother_marrow",
                    "name": "Brother Marrow, Vault Scribe",
                    "role": "Archivist",
                    "faction": "Sunken Choir",
                    "voice_emotion": "calm_serene",
                    "greeting": "One... two... four. Missed the third drip—gutter seam must have swollen shut again. Forgive the chalk on my cuffs; Vesper thinks I'm transcribing funeral hymns down here, which is the only reason she lets me keep my lantern lit long enough to read the floodgate ledger.",
                    "branches": [
                        {"choice": "So the Choir's hymns are actually floodgate schematics?", "reply": "Set to four-four time so sleepy novices wouldn't pull the north chain before the spillway cleared. Unroll the copper cylinder gently—it's older than Vesper's vows.", "quest_hook": "m_sc_act2_epitaphs", "state_effect": "floodgate_order_known=true", "faction_delta": {"Sunken Choir": 10}},
                        {"choice": "Does ember salt really clear the altar frost?", "reply": "A thin pinch along the bronze lip, no different from salting chapel steps in January. Quiet chemistry cures more curses than dramatic speeches ever did.", "quest_hook": "m_sc_act3_bell", "state_effect": "altar_purified=true", "faction_delta": {"Sunken Choir": 12, "Bell Wardens": 6}},
                        {"choice": "Why didn't you tell Vesper the oil pipe cracked?", "reply": "I told her twice! Vesper prefers blaming ghosts because ghosts don't require ordering replacement brass pipe fittings from the upper town.", "quest_hook": "m_sc_act1_braziers", "state_effect": "seepage_discovered=true", "faction_delta": {"Sunken Choir": 6}},
                    ],
                },
            ],
            "missions": [
                {"mission_id": "m_sc_act1_braziers", "act": 1, "title": "Act I: Cold Iron Braziers", "objective": "Traverse the damp crypt wings, inspect cracked oil pipes, and relight 2 cursed braziers.", "trigger_type": "on_enter_zone", "target_count": 2, "reward_xp": 490, "reward_gold": 200, "reward_item": "Consecrated Brazier Lantern", "enabled": True, "factions": ["Bell Wardens", "Sunken Choir"], "verbs": ["explore", "investigate", "stealth"], "stages": ["Cross molten bridge", "Inspect east pipe", "Relight twin braziers"], "has_twist": False, "endings": ["Seal seepage quietly", "Alert Bell Wardens"]},
                {"mission_id": "m_sc_act2_epitaphs", "act": 2, "title": "Act II: Epitaphs of Ember Salt", "objective": "Cross-check the Peddler's rubbings with Brother Marrow's floodgate hymns to find the true cure.", "trigger_type": "on_interact_npc", "target_count": 3, "reward_xp": 660, "reward_gold": 290, "reward_item": "Ashen Warden Cloak", "enabled": True, "factions": ["Ashen Reliquary", "Sunken Choir"], "verbs": ["investigate", "negotiate", "craft"], "stages": ["Collect 4 epitaph rubbings", "Translate floodgate hymn", "Distill ember salt"], "has_twist": True, "endings": ["Share cure with Wardens", "Sell cure via Reliquary"]},
                {"mission_id": "m_sc_act3_bell", "act": 3, "title": "Act III: Toll of the Sunken Rift", "objective": "Confront the Catacomb Guardian beneath the amethyst altar and either purify or permanently seal the bell.", "trigger_type": "on_defeat_boss", "target_count": 1, "reward_xp": 960, "reward_gold": 470, "reward_item": "Cinder-Forged Halberd", "enabled": True, "is_climax": True, "factions": ["Bell Wardens", "Ashen Reliquary"], "verbs": ["confront", "parry", "unseal"], "stages": ["Approach amethyst altar", "Weather boss slam arc", "Purify or silence bell"], "has_twist": True, "endings": ["Purified Dawn Release", "Eternal Iron Seal"]},
            ],
            "items": [
                {"item_id": "item_ward_lantern", "name": "Consecrated Brazier Lantern", "category": "weapon", "price": 210, "rarity": "rare", "stock": 10, "perk": "Dispels crypt frost & boosts fire damage +22%", "synergy": "Reveals hairline traps on crypt bridges", "lore": "Filled with refined ember oil blessed by Warden Vesper."},
                {"item_id": "item_cinder_halberd", "name": "Cinder-Forged Halberd", "category": "weapon", "price": 380, "rarity": "legendary", "stock": 3, "perk": "Heavy sweep ignites staggered guardians", "synergy": "Pairs with Consecrated Brazier Lantern", "lore": "Recovered from the molten chasm rim after the first collapse."},
                {"item_id": "item_ashen_cloak", "name": "Ashen Warden Hooded Mantle", "category": "outfit", "price": 260, "rarity": "epic", "stock": 6, "perk": "Grants +30% resistance to rot & ember burn", "synergy": "Quietens footsteps past sleeping sentinels", "lore": "Heavy weathered wool clasped with a glowing forge ember."},
                {"item_id": "item_salt_censer", "name": "Choir Ember-Salt Censer", "category": "lore_relic", "price": 195, "rarity": "rare", "stock": 9, "perk": "Purifies cursed debuffs on nearby allies", "synergy": "Weakens amethyst altar wards", "lore": "Swung by Brother Marrow during low-tide vault vigils."},
                {"item_id": "item_iron_clapper", "name": "Sunken Bell Iron Clapper", "category": "lore_relic", "price": 290, "rarity": "epic", "stock": 4, "perk": "Shockwave chime interrupts boss channel casts", "synergy": "Triggers Choir floodgate resonance", "lore": "Cast from temple bronze salvaged before the rift flooded."},
                {"item_id": "item_crypt_greaves", "name": "Rib-Vault Iron Greaves", "category": "outfit", "price": 230, "rarity": "rare", "stock": 8, "perk": "Prevents knockback on narrow chasm bridges", "synergy": "Pairs with Cinder-Forged Halberd", "lore": "Riveted knee plates scarred by decades of stone crawls."},
                {"item_id": "item_oil_flask", "name": "Consecrated Oil Flask", "category": "consumable", "price": 45, "rarity": "common", "stock": 45, "perk": "Coats weapon in fire for 45s", "synergy": "None", "lore": "Stoppered in dark clay to keep damp crypt air out."},
                {"item_id": "item_stone_skiff", "name": "Catacomb Chain Raft", "category": "vehicle", "price": 440, "rarity": "legendary", "stock": 2, "perk": "Crosses flooded subterranean canals safely", "synergy": "Holds brazier beacon mount", "lore": "Pulled along submerged iron guide chains by the Sunken Choir."},
            ],
            "upgrade_sinks": ["Brazier Ember Infusion (160es)", "Reliquary Curse Purification (260es)", "Altar Bell Retuning (380es)"],
            "lore_shards": [
                "Shard 01: Warden Vesper sealed the east causeway after floodwater cracked the brass oil pipes.",
                "Shard 02: The Ashen Peddler copied four stone epitaphs naming ember salt as the sole cure for vault frost.",
                "Shard 03: Brother Marrow preserved the Choir floodgate order inside a copper hymn cylinder.",
                "Shard 04: The amethyst altar sits directly atop the magma fissure feeding the central chasm ring.",
                "Shard 05: Three bell strikes warned the upper town of rising subterranean tides two centuries ago.",
                "Shard 06: Every Bell Warden mantle carries a live forge ember sewn into its bronze chest clasp.",
            ],
        },
        "taste_arena": {
            "world_state_flags": ["atelier_manifesto_voted", "soundtrack_champion", "curator_gala_open"],
            "dialogue": [
                {
                    "npc_id": "lyra_curator",
                    "name": "Lyra, Taste Curator",
                    "role": "Showcase Host",
                    "faction": "Atelier Mavericks",
                    "voice_emotion": "warm_mystical",
                    "greeting": "Put the wax stamp down for ten seconds. Walk behind pedestal four and tap the bronze calf with your knuckle—yes, right now, before the Dean finishes his speech. If anyone asks why you left your seat, tell them you dropped a cufflink.",
                    "branches": [
                        {"choice": "I'll judge the blind Soundtrack Duels without seeing the names.", "reply": "Watch the usher's shoulders on the third tier instead of the donors. Paid critics applaud on cue; real listeners forget to breathe.", "quest_hook": "m_ta_act1_duel", "state_effect": "audio_duel_voted=true", "faction_delta": {"Atelier Mavericks": 10}},
                        {"choice": "Pedestal four rang hollow—who forged the champion cast?", "reply": "Patron paid for gold leaf on the chest and cheaped out on solid bronze below the knees. The Dean already engraved his name on the laurel, so we have twenty minutes to prove it.", "quest_hook": "m_ta_act2_turntable", "state_effect": "turntable_audited=true", "faction_delta": {"Atelier Mavericks": 8, "Academy Judges": 6}},
                        {"choice": "Open the finale ballot to the whole crowd, not just the Academy.", "reply": "Half the senior judges will storm out before sunset if we do—which, honestly, might improve the acoustics. Give me your seal anyway.", "quest_hook": "m_ta_act3_gala", "state_effect": "stylized_manifesto_backed=true", "faction_delta": {"Atelier Mavericks": 12, "Academy Judges": -5}},
                    ],
                },
                {
                    "npc_id": "dante_foley",
                    "name": "Dante, Master Bellfounder",
                    "role": "Acoustic Judge",
                    "faction": "Academy Judges",
                    "voice_emotion": "cool_tactical",
                    "greeting": "Freeze—right there, heel off the marble seam. Hear how my tuning fork died half a beat early? Somebody wedged heavy velvet inside the north arch before my apprentice's recital, and the dye smells like the Dean's own tailor.",
                    "branches": [
                        {"choice": "Pull the velvet baffle down in front of the whole balcony.", "reply": "Good—no private committee letters, no polite apologies. Let the ring echo clean and make the patron explain how his curtain climbed forty feet by itself.", "quest_hook": "m_ta_act1_duel", "state_effect": "dsp_verified=true", "faction_delta": {"Academy Judges": 10}},
                        {"choice": "Why are you fighting Mina over the storm percussion mix?", "reply": "Because if a whisper on stage can't reach the cheap seats over the snare, the brass section is hiding flat notes. Cut the drums in half or I walk.", "quest_hook": "m_ta_act2_turntable", "state_effect": "rain_mix_tuned=true", "faction_delta": {"Academy Judges": 8, "Atelier Mavericks": 5}},
                        {"choice": "Your apprentice's voice cracked on the last bar—still backing her?", "reply": "Did you see the front row stop rustling their programs when it cracked? I'll take one honest flaw over ten polished frauds every day of the week.", "quest_hook": "m_ta_act3_gala", "state_effect": "acting_calibrated=true", "faction_delta": {"Academy Judges": 7}},
                    ],
                },
                {
                    "npc_id": "mina_outfitter",
                    "name": "Mina, Gallery Outfitter",
                    "role": "Stylist",
                    "faction": "Atelier Mavericks",
                    "voice_emotion": "energetic_hype",
                    "greeting": "Oh good, somebody without an Academy collar. Dante's been whacking my silk bolts with his tuning fork all morning—if he ruins one more hem I'm pinning his coat to the Dean's chair. Indigo or brass? Fast!",
                    "branches": [
                        {"choice": "Pair storm-dyed cloaks with brass trim.", "reply": "Storm-dyed wool with brass cuffs—perfect! Let the elder stewards squint into the sun and spill their wine.", "quest_hook": "m_ta_act2_turntable", "state_effect": "world_fit_logged=true", "faction_delta": {"Atelier Mavericks": 9}},
                        {"choice": "Sponsor a rival guild fusion showcase.", "reply": "Put the mountain lutist right next to the harbor drummers and lock the doors! Let's see who survives the jury!", "quest_hook": "m_ta_act3_gala", "state_effect": "mashup_booth_live=true", "faction_delta": {"Atelier Mavericks": 11, "Academy Judges": -4}},
                        {"choice": "Claim a Golden Laurel Pin.", "reply": "Tilt the laurel pin left so they know you're with us. And don't tell Lyra I gave you the balcony key.", "quest_hook": "", "state_effect": "curator_badge_equipped=true", "faction_delta": {"Atelier Mavericks": 6}},
                    ],
                },
            ],
            "missions": [
                {"mission_id": "m_ta_act1_duel", "act": 1, "title": "Act I: The Veiled Ballots", "objective": "Judge three blind music and duel recitals with Lyra while Dante exposes a rigged resonance drape in the north arch.", "trigger_type": "on_interact_npc", "target_count": 3, "reward_xp": 420, "reward_gold": 180, "reward_item": "Studio Reference Headphones", "enabled": True, "factions": ["Atelier Mavericks", "Academy Judges"], "verbs": ["curate", "audition", "investigate"], "stages": ["Score 3 blind duels", "Expose north-arch drape", "Record crowd verdict"], "has_twist": False, "endings": ["Back Maverick composer", "Uphold Academy classicist"]},
                {"mission_id": "m_ta_act2_turntable", "act": 2, "title": "Act II: Hollow Bronze", "objective": "Inspect four rotating champion statues from every angle to uncover which patron paid a rival guild to forge a hollow entry.", "trigger_type": "on_interact_npc", "target_count": 4, "reward_xp": 590, "reward_gold": 250, "reward_item": "Director's Squint Loupe", "enabled": True, "factions": ["Academy Judges", "Atelier Mavericks"], "verbs": ["curate", "investigate", "craft"], "stages": ["Inspect 4 pedestals", "Unmask hollow casting", "Confront patron steward"], "has_twist": True, "endings": ["Public disqualification", "Quiet apprentice redemption"]},
                {"mission_id": "m_ta_act3_gala", "act": 3, "title": "Act III: The Laurel Charter", "objective": "Preside over the sunlit colosseum finale and decide whether future championships honor Academy tradition or open blind crowd votes.", "trigger_type": "on_interact_npc", "target_count": 3, "reward_xp": 860, "reward_gold": 420, "reward_item": "Golden Curator Crown", "enabled": True, "is_climax": True, "factions": ["Atelier Mavericks", "Academy Judges"], "verbs": ["negotiate", "curate", "duel"], "stages": ["Open fusion pavilion", "Tally blind laurel votes", "Seal colosseum charter"], "has_twist": True, "endings": ["Open Blind Crowd Charter", "Joint Guild-Crowd Charter"]},
            ],
            "items": [
                {"item_id": "item_curator_badge", "name": "Golden Curator Crown", "category": "outfit", "price": 320, "rarity": "legendary", "stock": 5, "perk": "Doubles director vote weight in Taste TKG", "synergy": "Unlocks VIP blind A/B booth", "lore": "Cast in brushed gallery gold for critics with 90%+ calibration."},
                {"item_id": "item_ref_headphones", "name": "Studio Reference Headphones", "category": "outfit", "price": 190, "rarity": "rare", "stock": 12, "perk": "Highlights BGM loop seams & mix clipping visually", "synergy": "Pairs with Dante's waveform meter", "lore": "Flat-response planar drivers tuned inside the Atelier booth."},
                {"item_id": "item_squint_loupe", "name": "Director's 160x90 Squint Loupe", "category": "weapon", "price": 240, "rarity": "epic", "stock": 8, "perk": "Toggles live grayscale silhouette readability overlay", "synergy": "Flags low-contrast HUD elements automatically", "lore": "Inspired by veteran art directors squinting across concept boards."},
                {"item_id": "item_turntable_key", "name": "Pedestal Spotlight Rig", "category": "lore_relic", "price": 210, "rarity": "rare", "stock": 10, "perk": "Adds rim-light separation on any inspected asset", "synergy": "Pairs with Director's Squint Loupe", "lore": "Three-point gallery tungsten rig mounted on silent rails."},
                {"item_id": "item_dpo_slate", "name": "Blind Swap Calibration Slate", "category": "lore_relic", "price": 270, "rarity": "epic", "stock": 6, "perk": "Auto-detects left/right position bias in duels", "synergy": "Boosts Taste LoRA agreement rate", "lore": "Clapperboard engraved with A/B swap parity checks."},
                {"item_id": "item_chroma_brush", "name": "Atelier PBR Palette Knife", "category": "weapon", "price": 260, "rarity": "epic", "stock": 7, "perk": "Pre-visualizes roughness & clearcoat tweaks live", "synergy": "Syncs with World Config Studio", "lore": "Dipped in iridescent clearcoat from Mina's showcase wall."},
                {"item_id": "item_espresso_shot", "name": "Gallery Opening Espresso", "category": "consumable", "price": 35, "rarity": "common", "stock": 60, "perk": "+25% booth voting speed for 5 min", "synergy": "None", "lore": "Pulled ristretto behind the Taste Arena velvet rope."},
                {"item_id": "item_studio_dolly", "name": "Silent Orbit Camera Dolly", "category": "vehicle", "price": 420, "rarity": "legendary", "stock": 3, "perk": "Smooth 360-degree tracking glides across booths", "synergy": "Stabilizes 4-second video capture clips", "lore": "Pneumatic studio track rig built for zero-jitter turnarounds."},
            ],
            "upgrade_sinks": ["Gallery Lighting Rig Upgrade (150cs)", "Acoustic Booth Treatment (240cs)", "Pedestal Turntable Expansion (320cs)"],
            "lore_shards": [
                "Shard 01: Lyra founded the blind-ballot amphitheater after guild patrons crowned a hollow gilded statue without once walking behind its pedestal.",
                "Shard 02: Master Bellfounder Dante discovered a velvet baffle tucked inside the north marble arch that had muffled rival recitals for three seasons.",
                "Shard 03: Outfitter Mina keeps a swatch ledger recording every bold indigo and burnished-brass cloak the elder stewards tried to ban from the sunlit ring.",
                "Shard 04: Academy Judges initially refused blind pedestal swaps until an uncredited apprentice statue beat the Dean's own favorite by forty laurels.",
                "Shard 05: Atelier Mavericks hang cracked plaster trial casts along the backstage corridor so newcomers remember that honest flaws outlive safe copies.",
                "Shard 06: Every unanimous amphitheater verdict is stamped in warm beeswax onto the Golden Laurel Charter kept beneath the central colonnade.",
            ],
        },
    }
    return bundles.get(wid, bundles["aethergate_frontier"])


def _enrich_world_aaa_narrative_craft(wid: str, cfg: dict[str, Any]) -> dict[str, Any]:
    """Upgrade any world to AAA craft parity: distinct voices with real consequences,
    multi-act branching quests, build-defining Rare+ items with lore flavor, and
    cross-referenced lore shards (evaluated by evaluate_narrative_quest_loot_craft)."""
    b = _aaa_craft_content(wid)
    cfg["world_state_flags"] = list(b["world_state_flags"])
    cfg["dialogue"] = copy.deepcopy(b["dialogue"])
    cfg["missions"] = copy.deepcopy(b["missions"])
    cfg["economy"]["store_items"] = copy.deepcopy(b["items"])
    cfg["economy"]["upgrade_sinks"] = list(b["upgrade_sinks"])
    cfg["lore_shards"] = list(b["lore_shards"])
    # AAA-scale expansion: append biome-authentic catalog items + lore shards
    # (deduped by item_id / exact string) so every world clears the high-range
    # subcategory quotas while keeping hand-crafted hero items & shards first.
    cfg = _backfill_scale_defaults(cfg, wid)
    if wid == "neon_harbor":
        cfg["atmosphere_and_audio"]["bgm_adaptive_states"] = [
            "bgm_neon_noir",
            "bgm_neon_skybridge",
            "bgm_neon_pursuit",
            "bgm_neon_rooftop",
        ]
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


def validate_world_studio_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Public alias for validate_studio_config."""
    return validate_studio_config(cfg)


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
                # Backfill any AAA-scale default store_items / lore_shards missing
                # from a persisted (possibly stale) config, by item_id / exact
                # string, without overwriting custom user entries.
                merged = _backfill_scale_defaults(merged, wid)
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
