#!/usr/bin/env python3
"""CereWorld WoW-Grade 7-Day RPG, Combat, Interactive World & Living Economy Engine.

Server-authoritative, thread-safe, zero-dupe progression and living-world engine:
  - G1: 7 Daily Story Chapters, 28 unique multi-step quests (4/day), 16 lore entries,
        4 Faction Reputation ladders (Hated -> Exalted).
  - G2: Lv 1-20 XP progression, 4 classes (Guardian, Riftblade, Arcanist, Ranger),
        16 active skills, 4 gear slots (weapon, armor, relic, mount) with real stat
        recomputation, and 8 enemies including 4 named zone bosses + Melete AI assist.
  - G3: 36 stateful interactive 3D world objects across 4 zones (8 kinds: chest,
        ore_vein, herb_node, lore_obelisk, crafting_station, inn_hearth, door_lever,
        waystone) with real 3D coordinates for live world rendering.
  - G4: Living MMO Economy — NPC vendors with buy/sell spreads, cross-town regional
        pricing (24% spread), Auction House with 5% listing-fee gold sink & atomic
        escrow, atomic zero-dupe P2P trade, and multi-step crafting recipes.

Strictly CPU-only. Hard-refuses GPU 1 tokens and frozen baseline paths.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1",
    "gpu1",
    "gpu-1",
    "cere-t4",
    "prod-t4",
    ":18307",
    ":18308",
)
FROZEN_BASELINES: frozenset[str] = frozenset(
    {
        "axon_tools_perf_baseline.json",
        "trainbench_baseline.json",
        "trainbench_track_b_baseline.json",
    }
)


class RPGEngineSafetyError(ValueError):
    """Raised on forbidden GPU-1 or frozen baseline paths."""


def assert_safe_path(path: Path) -> Path:
    p = Path(path)
    low = str(p).lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise RPGEngineSafetyError(f"Refusing forbidden GPU-1 path {str(p)!r}")
    if p.name in FROZEN_BASELINES:
        raise RPGEngineSafetyError(f"Refusing frozen baseline {p.name!r}")
    return p


MAX_LEVEL = 20

CLASSES: list[dict[str, Any]] = [
    {"class_id": "guardian", "name": "Emerald Guardian", "role": "Tank / Aegis", "base_hp": 140, "base_atk": 16, "base_def": 12},
    {"class_id": "riftblade", "name": "Riftblade", "role": "Melee DPS", "base_hp": 115, "base_atk": 22, "base_def": 8},
    {"class_id": "arcanist", "name": "Starlight Arcanist", "role": "Spellcaster", "base_hp": 100, "base_atk": 25, "base_def": 6},
    {"class_id": "ranger", "name": "Frontier Ranger", "role": "Ranged Crit", "base_hp": 110, "base_atk": 20, "base_def": 8},
]

ALL_SKILLS: list[dict[str, Any]] = [
    {"skill_id": "basic_strike", "name": "Aether Strike", "class_id": "any", "unlock_lv": 1, "dmg_mult": 1.0, "flat_dmg": 6, "heal": 0},
    {"skill_id": "aether_slash", "name": "Emerald Cleave", "class_id": "any", "unlock_lv": 1, "dmg_mult": 1.45, "flat_dmg": 12, "heal": 0},
    {"skill_id": "shield_bash", "name": "Aegis Bash", "class_id": "guardian", "unlock_lv": 1, "dmg_mult": 1.15, "flat_dmg": 10, "heal": 8},
    {"skill_id": "emerald_mend", "name": "Sanctum Mend", "class_id": "any", "unlock_lv": 1, "dmg_mult": 0.4, "flat_dmg": 4, "heal": 35},
    {"skill_id": "bastion_slam", "name": "Bastion Slam", "class_id": "guardian", "unlock_lv": 4, "dmg_mult": 1.5, "flat_dmg": 14, "heal": 10},
    {"skill_id": "guardian_oath", "name": "Oath of Iron", "class_id": "guardian", "unlock_lv": 8, "dmg_mult": 1.2, "flat_dmg": 10, "heal": 42},
    {"skill_id": "sanctuary_nova", "name": "Sanctuary Nova", "class_id": "guardian", "unlock_lv": 14, "dmg_mult": 1.9, "flat_dmg": 26, "heal": 25},
    {"skill_id": "rift_lunge", "name": "Rift Lunge", "class_id": "riftblade", "unlock_lv": 2, "dmg_mult": 1.6, "flat_dmg": 15, "heal": 0},
    {"skill_id": "phantom_flurry", "name": "Phantom Flurry", "class_id": "riftblade", "unlock_lv": 6, "dmg_mult": 1.85, "flat_dmg": 20, "heal": 0},
    {"skill_id": "void_execute", "name": "Void Execute", "class_id": "riftblade", "unlock_lv": 12, "dmg_mult": 2.25, "flat_dmg": 32, "heal": 0},
    {"skill_id": "starlight_bolt", "name": "Starlight Bolt", "class_id": "arcanist", "unlock_lv": 2, "dmg_mult": 1.55, "flat_dmg": 16, "heal": 0},
    {"skill_id": "aurora_comet", "name": "Aurora Comet", "class_id": "arcanist", "unlock_lv": 7, "dmg_mult": 2.0, "flat_dmg": 24, "heal": 0},
    {"skill_id": "chronos_nova", "name": "Chronos Nova", "class_id": "arcanist", "unlock_lv": 15, "dmg_mult": 2.4, "flat_dmg": 38, "heal": 15},
    {"skill_id": "piercing_volley", "name": "Piercing Volley", "class_id": "ranger", "unlock_lv": 2, "dmg_mult": 1.5, "flat_dmg": 14, "heal": 0},
    {"skill_id": "hawk_ambush", "name": "Hawk Ambush", "class_id": "ranger", "unlock_lv": 7, "dmg_mult": 1.95, "flat_dmg": 22, "heal": 0},
    {"skill_id": "tempest_barrage", "name": "Tempest Barrage", "class_id": "ranger", "unlock_lv": 14, "dmg_mult": 2.3, "flat_dmg": 34, "heal": 0},
]
SKILL_BY_ID = {s["skill_id"]: s for s in ALL_SKILLS}

ITEM_CATALOG: dict[str, dict[str, Any]] = {
    # Consumables & Materials
    "health_potion": {"name": "Crimson Health Potion", "rarity": "Common", "slot": None, "buy_price": 24, "sell_price": 13, "heal": 60},
    "mana_elixir": {"name": "Starlight Mana Elixir", "rarity": "Common", "slot": None, "buy_price": 28, "sell_price": 15, "heal": 25},
    "iron_ore": {"name": "Ironhaven Ore", "rarity": "Common", "slot": None, "buy_price": 14, "sell_price": 8},
    "obsidian_ore": {"name": "Volcanic Obsidian Ore", "rarity": "Uncommon", "slot": None, "buy_price": 26, "sell_price": 14},
    "aether_shard": {"name": "Luminous Aether Shard", "rarity": "Rare", "slot": None, "buy_price": 42, "sell_price": 23},
    "wood": {"name": "Sanctum Oak Timber", "rarity": "Common", "slot": None, "buy_price": 10, "sell_price": 5},
    "moonleaf": {"name": "Moonleaf Herb", "rarity": "Common", "slot": None, "buy_price": 12, "sell_price": 6},
    "iron_ingot": {"name": "Forged Iron Ingot", "rarity": "Uncommon", "slot": None, "buy_price": 34, "sell_price": 19},
    "obsidian_ingot": {"name": "Tempered Obsidian Ingot", "rarity": "Rare", "slot": None, "buy_price": 62, "sell_price": 34},
    # Equipment across 4 slots (weapon, armor, relic, mount)
    "apprentice_blade": {"name": "Apprentice Sanctum Blade", "rarity": "Common", "slot": "weapon", "atk": 6, "def": 0, "hp": 0, "buy_price": 45, "sell_price": 24},
    "aether_blade": {"name": "Runed Aetherblade", "rarity": "Rare", "slot": "weapon", "atk": 18, "def": 2, "hp": 15, "buy_price": 210, "sell_price": 115},
    "legendary_spire_blade": {"name": "Dawnbreaker Spireblade", "rarity": "Legendary", "slot": "weapon", "atk": 38, "def": 6, "hp": 40, "buy_price": 950, "sell_price": 520},
    "traveler_tunic": {"name": "Sanctum Traveler Tunic", "rarity": "Common", "slot": "armor", "atk": 0, "def": 5, "hp": 20, "buy_price": 40, "sell_price": 22},
    "obsidian_plate": {"name": "Obsidian Bastion Plate", "rarity": "Epic", "slot": "armor", "atk": 4, "def": 18, "hp": 65, "buy_price": 380, "sell_price": 205},
    "emerald_charm": {"name": "Emerald Wayfarer Charm", "rarity": "Uncommon", "slot": "relic", "atk": 3, "def": 3, "hp": 25, "buy_price": 90, "sell_price": 49},
    "starlight_relic": {"name": "Astrolabe Sovereign Relic", "rarity": "Epic", "slot": "relic", "atk": 14, "def": 8, "hp": 50, "buy_price": 420, "sell_price": 230},
    "crimson_gt_key": {"name": "Crimson GT Coupe Key", "rarity": "Rare", "slot": "mount", "atk": 0, "def": 4, "hp": 15, "speed_bonus": 2.4, "buy_price": 260, "sell_price": 140},
    "aether_charger": {"name": "Aetherwind War-Mount", "rarity": "Legendary", "slot": "mount", "atk": 6, "def": 10, "hp": 45, "speed_bonus": 3.2, "buy_price": 780, "sell_price": 425},
}

CRAFT_RECIPES: list[dict[str, Any]] = [
    {"recipe_id": "iron_ingot", "name": "Smelt Iron Ingot", "station": "Blacksmith Forge", "inputs": {"iron_ore": 2}, "output": "iron_ingot", "qty": 1, "xp": 25},
    {"recipe_id": "obsidian_ingot", "name": "Forge Obsidian Ingot", "station": "Blacksmith Forge", "inputs": {"obsidian_ore": 2, "wood": 1}, "output": "obsidian_ingot", "qty": 1, "xp": 45},
    {"recipe_id": "health_potion", "name": "Brew Crimson Potion", "station": "Alchemy Table", "inputs": {"moonleaf": 2}, "output": "health_potion", "qty": 2, "xp": 20},
    {"recipe_id": "aether_blade", "name": "Forge Runed Aetherblade", "station": "Blacksmith Forge", "inputs": {"iron_ore": 2, "aether_shard": 1}, "output": "aether_blade", "qty": 1, "xp": 85},
    {"recipe_id": "obsidian_plate", "name": "Hammer Obsidian Plate", "station": "Blacksmith Forge", "inputs": {"obsidian_ore": 3, "iron_ore": 2}, "output": "obsidian_plate", "qty": 1, "xp": 110},
    {"recipe_id": "starlight_relic", "name": "Inscribe Starlight Relic", "station": "Enchanting Anvil", "inputs": {"aether_shard": 2, "moonleaf": 2}, "output": "starlight_relic", "qty": 1, "xp": 125},
    {"recipe_id": "legendary_spire_blade", "name": "Ascend Dawnbreaker Spireblade", "station": "Enchanting Anvil", "inputs": {"aether_shard": 3, "obsidian_ore": 3, "iron_ore": 2}, "output": "legendary_spire_blade", "qty": 1, "xp": 240},
]
RECIPE_BY_ID = {r["recipe_id"]: r for r in CRAFT_RECIPES}

ALL_ENEMIES: list[dict[str, Any]] = [
    {"enemy_id": "sanctum_wraith", "name": "Sanctum Rift Wraith", "zone": "sanctum", "level": 1, "max_hp": 55, "atk": 8, "xp": 65, "gold": 28, "loot": "aether_shard", "is_boss": False, "pos": [11.5, 0.0, -7.5]},
    {"enemy_id": "bazaar_brigand", "name": "Ironhaven Smuggler", "zone": "bazaar", "level": 4, "max_hp": 95, "atk": 13, "xp": 110, "gold": 48, "loot": "iron_ore", "is_boss": False, "pos": [-19.0, 0.0, 14.0]},
    {"enemy_id": "rift_stalker", "name": "Starlight Rift Stalker", "zone": "observatory", "level": 7, "max_hp": 140, "atk": 18, "xp": 165, "gold": 72, "loot": "aether_shard", "is_boss": False, "pos": [21.0, 0.0, 15.0]},
    {"enemy_id": "obsidian_golem", "name": "Obsidian Crucible Golem", "zone": "arena", "level": 10, "max_hp": 210, "atk": 24, "xp": 240, "gold": 105, "loot": "obsidian_ore", "is_boss": False, "pos": [16.0, 0.0, -21.0]},
    {"enemy_id": "boss_sanctum_sentinel", "name": "Warden Vaelor (Zone Boss)", "zone": "sanctum", "level": 5, "max_hp": 180, "atk": 19, "xp": 320, "gold": 180, "loot": "aether_blade", "is_boss": True, "pos": [0.0, 0.0, -18.5]},
    {"enemy_id": "boss_arena_champion", "name": "Korrath the Undefeated (Arena Boss)", "zone": "arena", "level": 10, "max_hp": 310, "atk": 28, "xp": 540, "gold": 320, "loot": "obsidian_plate", "is_boss": True, "pos": [24.0, 0.0, -18.0]},
    {"enemy_id": "boss_obsidian_drake", "name": "Ignis Obsidian Drake (World Boss)", "zone": "bazaar", "level": 15, "max_hp": 460, "atk": 36, "xp": 860, "gold": 520, "loot": "starlight_relic", "is_boss": True, "pos": [-26.0, 0.0, -16.0]},
    {"enemy_id": "boss_aether_archon", "name": "Malakor, Aether Archon (Day 7 Raid Boss)", "zone": "observatory", "level": 20, "max_hp": 680, "atk": 48, "xp": 1500, "gold": 1200, "loot": "legendary_spire_blade", "is_boss": True, "pos": [0.0, 0.0, 27.0]},
]
ENEMY_BY_ID = {e["enemy_id"]: e for e in ALL_ENEMIES}

FACTIONS: list[dict[str, Any]] = [
    {"faction_id": "emerald_order", "name": "Emerald Order of the Sanctum", "zone": "sanctum"},
    {"faction_id": "starlight_scholars", "name": "Starlight Observatory Conclave", "zone": "observatory"},
    {"faction_id": "ironhaven_guild", "name": "Ironhaven Merchant Guild", "zone": "bazaar"},
    {"faction_id": "obsidian_vanguard", "name": "Obsidian Arena Vanguard", "zone": "arena"},
]

STORY_CHAPTERS: list[dict[str, Any]] = [
    {"day": 1, "title": "Day 1 · Awakening at Emerald Sanctum", "zone": "sanctum", "summary": "Answer Melete's call, gather Sanctum resources, forge your first runed weapon, and push back the Rift Wraiths."},
    {"day": 2, "title": "Day 2 · Whispers of the Starlight Observatory", "zone": "observatory", "summary": "Decode ancient sky obelisks, repair the Starlight Astrolabe, and expose a forged courier rumor."},
    {"day": 3, "title": "Day 3 · Ironhaven Bazaar & Guild Charter", "zone": "bazaar", "summary": "Master cross-town trade spreads, list goods on the Auction House, and break the Ironhaven smuggler ring."},
    {"day": 4, "title": "Day 4 · Trials of the Obsidian Arena", "zone": "arena", "summary": "Prove your build in the Obsidian Arena gauntlet, mine volcanic obsidian, and best Korrath the Undefeated."},
    {"day": 5, "title": "Day 5 · Shadows in the Sunken Rift", "zone": "observatory", "summary": "Descend into procedural WFC dungeons, craft Starlight relics, and stabilize the collapsing timeline."},
    {"day": 6, "title": "Day 6 · Siege of the Twin Towns", "zone": "bazaar", "summary": "Fortify your survival bastion, intercept war-couriers before panic spreads, and fell the Obsidian Drake."},
    {"day": 7, "title": "Day 7 · Ascension at the Aether Spire", "zone": "sanctum", "summary": "Unite all four factions, ascend the Dawnbreaker Spireblade, and vanquish Malakor, the Aether Archon."},
]

CAMPAIGN_QUESTS: list[dict[str, Any]] = [
    # Day 1 (4 multi-step quests)
    {"quest_id": "d1_q1_sanctum_oath", "day": 1, "zone": "sanctum", "faction": "emerald_order", "title": "Oath of the Emerald Sanctum", "steps": ["Speak with Melete at the Sanctum Dais", "Activate the Sanctum Waystone", "Claim Rested XP at the Sanctum Hearth"], "reward_xp": 120, "reward_gold": 60, "reward_item": "emerald_charm"},
    {"quest_id": "d1_q2_first_harvest", "day": 1, "zone": "sanctum", "faction": "emerald_order", "title": "Stone, Ore & Moonleaf", "steps": ["Mine an Ironhaven Ore Vein", "Harvest a Moonleaf Herb cluster"], "reward_xp": 130, "reward_gold": 65, "reward_item": "iron_ore"},
    {"quest_id": "d1_q3_wraith_banish", "day": 1, "zone": "sanctum", "faction": "emerald_order", "title": "Banish the Rift Wraiths", "steps": ["Engage a Sanctum Rift Wraith in combat", "Collect a Luminous Aether Shard from the rift"], "reward_xp": 160, "reward_gold": 80, "reward_item": "health_potion"},
    {"quest_id": "d1_q4_first_forge", "day": 1, "zone": "sanctum", "faction": "ironhaven_guild", "title": "Steel in the Embers", "steps": ["Visit the Sanctum Blacksmith Forge", "Craft a Runed Aetherblade"], "reward_xp": 200, "reward_gold": 100, "reward_item": "aether_blade"},
    # Day 2
    {"quest_id": "d2_q1_obelisk_cipher", "day": 2, "zone": "observatory", "faction": "starlight_scholars", "title": "Cipher of the Six Obelisks", "steps": ["Read the North Star Obelisk", "Read the Eclipse Lore Obelisk"], "reward_xp": 210, "reward_gold": 110, "reward_item": "mana_elixir"},
    {"quest_id": "d2_q2_astrolabe_lens", "day": 2, "zone": "observatory", "faction": "starlight_scholars", "title": "Shattered Astrolabe Lens", "steps": ["Open the Observatory Vault Chest", "Pull the Astrolabe Conduit Lever"], "reward_xp": 230, "reward_gold": 120, "reward_item": "aether_shard"},
    {"quest_id": "d2_q3_stalker_hunt", "day": 2, "zone": "observatory", "faction": "starlight_scholars", "title": "Prey of the Starlight Ridge", "steps": ["Track and defeat a Starlight Rift Stalker", "Report findings to Starlight Scholar"], "reward_xp": 260, "reward_gold": 135, "reward_item": "iron_ingot"},
    {"quest_id": "d2_q4_sentinel_duel", "day": 2, "zone": "sanctum", "faction": "emerald_order", "title": "Trial of Warden Vaelor", "steps": ["Challenge Warden Vaelor (Zone Boss)", "Claim the Sentinel's Sigil"], "reward_xp": 340, "reward_gold": 200, "reward_item": "aether_blade"},
    # Day 3
    {"quest_id": "d3_q1_bazaar_ledger", "day": 3, "zone": "bazaar", "faction": "ironhaven_guild", "title": "Charter of Ironhaven Bazaar", "steps": ["Buy provisions from a Bazaar Merchant", "List an item on the World Auction House"], "reward_xp": 260, "reward_gold": 150, "reward_item": "iron_ore"},
    {"quest_id": "d3_q2_caravan_spread", "day": 3, "zone": "bazaar", "faction": "ironhaven_guild", "title": "Arbitrage Across the Roads", "steps": ["Inspect regional town price spreads", "Complete a zero-dupe Player Trade"], "reward_xp": 280, "reward_gold": 175, "reward_item": "crimson_gt_key"},
    {"quest_id": "d3_q3_smuggler_cove", "day": 3, "zone": "bazaar", "faction": "ironhaven_guild", "title": "Break the Smuggler Ring", "steps": ["Defeat an Ironhaven Smuggler", "Loot the Hidden Bazaar Chest"], "reward_xp": 310, "reward_gold": 180, "reward_item": "obsidian_ore"},
    {"quest_id": "d3_q4_tavern_rumor", "day": 3, "zone": "bazaar", "faction": "ironhaven_guild", "title": "Whispers at the Golden Hearth", "steps": ["Rest at the Bazaar Tavern Hearth", "Intercept a fleeing town rumor courier"], "reward_xp": 330, "reward_gold": 190, "reward_item": "health_potion"},
    # Day 4
    {"quest_id": "d4_q1_arena_entry", "day": 4, "zone": "arena", "faction": "obsidian_vanguard", "title": "Blood and Obsidian", "steps": ["Unlock the Obsidian Arena Gate Lever", "Mine a Volcanic Obsidian Vein"], "reward_xp": 340, "reward_gold": 210, "reward_item": "obsidian_ore"},
    {"quest_id": "d4_q2_golem_core", "day": 4, "zone": "arena", "faction": "obsidian_vanguard", "title": "Heart of the Crucible", "steps": ["Defeat an Obsidian Crucible Golem", "Smelt a Tempered Obsidian Ingot"], "reward_xp": 380, "reward_gold": 230, "reward_item": "obsidian_ingot"},
    {"quest_id": "d4_q3_plate_forging", "day": 4, "zone": "arena", "faction": "obsidian_vanguard", "title": "Armor of the Vanguard", "steps": ["Gather Obsidian & Iron ore", "Craft Obsidian Bastion Plate"], "reward_xp": 410, "reward_gold": 250, "reward_item": "obsidian_plate"},
    {"quest_id": "d4_q4_korrath_boss", "day": 4, "zone": "arena", "faction": "obsidian_vanguard", "title": "Crown of the Arena", "steps": ["Defeat Korrath the Undefeated (Arena Boss)", "Claim the Vanguard Banner"], "reward_xp": 540, "reward_gold": 350, "reward_item": "obsidian_plate"},
    # Day 5
    {"quest_id": "d5_q1_wfc_descent", "day": 5, "zone": "observatory", "faction": "starlight_scholars", "title": "Into the Sunken Rift", "steps": ["Enter a procedural WFC Dungeon", "Survive and extract Rift Loot"], "reward_xp": 460, "reward_gold": 290, "reward_item": "aether_shard"},
    {"quest_id": "d5_q2_ghost_foresight", "day": 5, "zone": "observatory", "faction": "starlight_scholars", "title": "Echoes of Ten Seconds", "steps": ["Trigger a 10-second Counterfactual Ghost Future", "Read the Chronos Obelisk"], "reward_xp": 480, "reward_gold": 310, "reward_item": "mana_elixir"},
    {"quest_id": "d5_q3_relic_inscribe", "day": 5, "zone": "observatory", "faction": "starlight_scholars", "title": "Sovereign of the Stars", "steps": ["Visit the Enchanting Anvil", "Craft an Astrolabe Sovereign Relic"], "reward_xp": 520, "reward_gold": 340, "reward_item": "starlight_relic"},
    {"quest_id": "d5_q4_rift_alchemy", "day": 5, "zone": "sanctum", "faction": "emerald_order", "title": "Tonics for the Coming Storm", "steps": ["Harvest Sunroot & Moonleaf nodes", "Brew potions at the Alchemy Table"], "reward_xp": 500, "reward_gold": 320, "reward_item": "health_potion"},
    # Day 6
    {"quest_id": "d6_q1_fortify_bastion", "day": 6, "zone": "sanctum", "faction": "emerald_order", "title": "Bastion Against the Dusk", "steps": ["Place 2 survival base structures in the Sanctum", "Inspect structural stability"], "reward_xp": 560, "reward_gold": 380, "reward_item": "wood"},
    {"quest_id": "d6_q2_courier_web", "day": 6, "zone": "bazaar", "faction": "ironhaven_guild", "title": "Alliance of the Twin Towns", "steps": ["Deliver aid to Ironhaven merchants", "Check faction standings across both towns"], "reward_xp": 590, "reward_gold": 410, "reward_item": "aether_shard"},
    {"quest_id": "d6_q3_vault_breach", "day": 6, "zone": "arena", "faction": "obsidian_vanguard", "title": "Vault of the War-Mounts", "steps": ["Open the Sealed Vault Lever", "Loot the War-Mount Treasury Chest"], "reward_xp": 630, "reward_gold": 450, "reward_item": "aether_charger"},
    {"quest_id": "d6_q4_obsidian_drake", "day": 6, "zone": "bazaar", "faction": "obsidian_vanguard", "title": "Fall of the Obsidian Drake", "steps": ["Engage Ignis Obsidian Drake (World Boss)", "Claim the Drake's Aether Heart"], "reward_xp": 880, "reward_gold": 620, "reward_item": "starlight_relic"},
    # Day 7
    {"quest_id": "d7_q1_spire_keys", "day": 7, "zone": "sanctum", "faction": "emerald_order", "title": "Keys of the Four Orders", "steps": ["Attune the Sanctum & Observatory Waystones", "Read the Founding Chronicle Obelisk"], "reward_xp": 740, "reward_gold": 540, "reward_item": "aether_shard"},
    {"quest_id": "d7_q2_dawnbreaker", "day": 7, "zone": "sanctum", "faction": "ironhaven_guild", "title": "Forge the Dawnbreaker", "steps": ["Assemble Aether Shards & Obsidian Ore", "Ascend the Legendary Dawnbreaker Spireblade"], "reward_xp": 920, "reward_gold": 700, "reward_item": "legendary_spire_blade"},
    {"quest_id": "d7_q3_melete_vanguard", "day": 7, "zone": "observatory", "faction": "starlight_scholars", "title": "Stand Beside Melete", "steps": ["Rally Melete in Proximity Chat", "Open the Aether Spire Sanctum Gate"], "reward_xp": 840, "reward_gold": 650, "reward_item": "health_potion"},
    {"quest_id": "d7_q4_aether_archon", "day": 7, "zone": "observatory", "faction": "emerald_order", "title": "Ascension at the Aether Spire", "steps": ["Challenge Malakor, the Aether Archon (Lv 20 Boss)", "Seal the Great Rift and claim Sovereign title"], "reward_xp": 1500, "reward_gold": 1400, "reward_item": "legendary_spire_blade"},
]
QUEST_BY_ID = {q["quest_id"]: q for q in CAMPAIGN_QUESTS}

LORE_ENTRIES: list[dict[str, Any]] = [
    {"lore_id": f"lore_{i:02d}", "title": t, "zone": z, "excerpt": ex}
    for i, (t, z, ex) in enumerate(
        [
            ("Chronicle of the First AetherGate", "sanctum", "Before the Twin Towns split, the Emerald Order anchored the world's Merkle spine beneath the Sanctum crystal."),
            ("Melete's Vow", "sanctum", "Created to remember every traveler's choices without telepathy, Melete keeps a living journal of deeds and rumors."),
            ("The Shattered Astrolabe", "observatory", "Scholars mapped ten-second ghost futures until the Great Rift cracked their meridian ring."),
            ("Guild Law of Zero Duplication", "bazaar", "Ironhaven's merchants enforce atomic coin conservation—every minted piece traces back to its mine or quest."),
            ("Arena of Unbroken Stone", "arena", "Korrath forged the Obsidian Arena atop a volcanic vent where unstable structures collapse into real rubble."),
            ("Why Couriers Carry Truth", "bazaar", "No town learns of a crime until a witness or caravan crosses the road; intercept the messenger and history bends."),
            ("Moonleaf & Alchemical Waters", "sanctum", "Silver-veined herbs flourish along the Sanctum moat, distilling into crimson restorative draughts."),
            ("The Six Pillars of Dawn", "sanctum", "Carved in basalt and inlaid with aurora runes, the Sanctum colonnade marks the cardinal portals."),
            ("Obsidian Drake's Slumber", "bazaar", "Ignis nested near the southern trade ridge after a caravan spilled raw Aether shards into the ravine."),
            ("Sunken Rift Geometry", "observatory", "Every expedition reshapes the Sunken Rift through Wave Function Collapse, yet always leaves one solvable path."),
            ("Dawnbreaker Metallurgy", "arena", "Fusing Volcanic Obsidian with three Luminous Aether Shards yields a blade that sings near rift portals."),
            ("The Starlight Conclave", "observatory", "Astronomers trade rare relics for verified field sightings from frontier scouts."),
            ("Sanctum Hearth Rest", "sanctum", "Travelers who warm themselves at an inn hearth gain +50% Rested XP for their next battles."),
            ("Crimson GT Prototype", "bazaar", "An off-world artificer left behind a twin-turbo grand tourer tuned for Sunset Speedway."),
            ("Malakor's Ambition", "observatory", "The Aether Archon seeks to collapse all branched timelines into a single static checkpoint."),
            ("Age of Living Worlds", "sanctum", "Every player who builds, trades, and fights leaves a permanent Merkle imprint for the next traveler."),
        ],
        start=1,
    )
]

# 36 Stateful Interactive 3D World Objects across 4 zones & 8 distinct kinds
WORLD_OBJECTS: list[dict[str, Any]] = [
    # 8 Treasure Chests
    {"object_id": "chest_sanctum_east", "name": "Gilded Sanctum Chest", "kind": "chest", "zone": "sanctum", "pos": [8.8, 0.4, 3.2], "reward_item": "emerald_charm", "reward_gold": 45, "xp": 35},
    {"object_id": "chest_sanctum_west", "name": "Moss-Covered Relic Chest", "kind": "chest", "zone": "sanctum", "pos": [-9.2, 0.4, -4.4], "reward_item": "health_potion", "reward_gold": 38, "xp": 30},
    {"object_id": "chest_obs_vault", "name": "Observatory Vault Chest", "kind": "chest", "zone": "observatory", "pos": [18.5, 0.4, 12.0], "reward_item": "aether_shard", "reward_gold": 65, "xp": 50},
    {"object_id": "chest_obs_terrace", "name": "Starlight Terrace Coffer", "kind": "chest", "zone": "observatory", "pos": [14.0, 0.4, 21.0], "reward_item": "mana_elixir", "reward_gold": 55, "xp": 45},
    {"object_id": "chest_bazaar_alley", "name": "Hidden Bazaar Chest", "kind": "chest", "zone": "bazaar", "pos": [-16.5, 0.4, 11.2], "reward_item": "obsidian_ore", "reward_gold": 70, "xp": 55},
    {"object_id": "chest_bazaar_dock", "name": "Merchant Guild Lockbox", "kind": "chest", "zone": "bazaar", "pos": [-22.0, 0.4, 4.5], "reward_item": "iron_ingot", "reward_gold": 60, "xp": 45},
    {"object_id": "chest_arena_pit", "name": "Gladiator's Spoils Chest", "kind": "chest", "zone": "arena", "pos": [15.5, 0.4, -14.5], "reward_item": "obsidian_ingot", "reward_gold": 85, "xp": 65},
    {"object_id": "chest_arena_vault", "name": "War-Mount Treasury Chest", "kind": "chest", "zone": "arena", "pos": [22.5, 0.4, -22.0], "reward_item": "aether_shard", "reward_gold": 110, "xp": 80},
    # 6 Ore Veins
    {"object_id": "ore_sanctum_1", "name": "Rich Ironhaven Ore Vein", "kind": "ore_vein", "zone": "sanctum", "pos": [12.4, 0.3, -2.5], "reward_item": "iron_ore", "reward_gold": 8, "xp": 28},
    {"object_id": "ore_sanctum_2", "name": "Crystalline Aether Vein", "kind": "ore_vein", "zone": "sanctum", "pos": [-12.0, 0.3, 6.4], "reward_item": "aether_shard", "reward_gold": 12, "xp": 36},
    {"object_id": "ore_obs_1", "name": "Starlight Quartz Seam", "kind": "ore_vein", "zone": "observatory", "pos": [16.8, 0.3, 17.5], "reward_item": "aether_shard", "reward_gold": 14, "xp": 40},
    {"object_id": "ore_bazaar_1", "name": "Ridge Iron Deposit", "kind": "ore_vein", "zone": "bazaar", "pos": [-14.2, 0.3, 18.0], "reward_item": "iron_ore", "reward_gold": 10, "xp": 30},
    {"object_id": "ore_arena_1", "name": "Volcanic Obsidian Vein", "kind": "ore_vein", "zone": "arena", "pos": [19.5, 0.3, -11.0], "reward_item": "obsidian_ore", "reward_gold": 16, "xp": 44},
    {"object_id": "ore_arena_2", "name": "Deep Crucible Obsidian", "kind": "ore_vein", "zone": "arena", "pos": [11.0, 0.3, -23.0], "reward_item": "obsidian_ore", "reward_gold": 18, "xp": 48},
    # 6 Herb Nodes
    {"object_id": "herb_sanctum_1", "name": "Moonleaf Cluster", "kind": "herb_node", "zone": "sanctum", "pos": [-6.5, 0.2, 9.6], "reward_item": "moonleaf", "reward_gold": 5, "xp": 22},
    {"object_id": "herb_sanctum_2", "name": "Emerald Clover Patch", "kind": "herb_node", "zone": "sanctum", "pos": [7.4, 0.2, -9.8], "reward_item": "moonleaf", "reward_gold": 5, "xp": 22},
    {"object_id": "herb_obs_1", "name": "Starbloom Blossom", "kind": "herb_node", "zone": "observatory", "pos": [11.0, 0.2, 14.5], "reward_item": "moonleaf", "reward_gold": 7, "xp": 26},
    {"object_id": "herb_bazaar_1", "name": "Sunroot Wilds", "kind": "herb_node", "zone": "bazaar", "pos": [-11.5, 0.2, -12.0], "reward_item": "moonleaf", "reward_gold": 6, "xp": 25},
    {"object_id": "herb_bazaar_2", "name": "Riverside Sage", "kind": "herb_node", "zone": "bazaar", "pos": [-18.5, 0.2, -5.5], "reward_item": "wood", "reward_gold": 6, "xp": 24},
    {"object_id": "herb_arena_1", "name": "Cinderbloom Fern", "kind": "herb_node", "zone": "arena", "pos": [8.5, 0.2, -17.0], "reward_item": "moonleaf", "reward_gold": 8, "xp": 28},
    # 6 Lore Obelisks
    {"object_id": "obelisk_founding", "name": "Founding Chronicle Obelisk", "kind": "lore_obelisk", "zone": "sanctum", "pos": [0.0, 0.4, -11.5], "lore_id": "lore_01", "xp": 40},
    {"object_id": "obelisk_melete", "name": "Melete's Memory Stele", "kind": "lore_obelisk", "zone": "sanctum", "pos": [-8.2, 0.4, 1.5], "lore_id": "lore_02", "xp": 40},
    {"object_id": "obelisk_north_star", "name": "North Star Obelisk", "kind": "lore_obelisk", "zone": "observatory", "pos": [22.0, 0.4, 9.0], "lore_id": "lore_03", "xp": 45},
    {"object_id": "obelisk_eclipse", "name": "Eclipse Chronos Obelisk", "kind": "lore_obelisk", "zone": "observatory", "pos": [8.0, 0.4, 24.0], "lore_id": "lore_10", "xp": 50},
    {"object_id": "obelisk_guild", "name": "Ironhaven Guild Charter Stone", "kind": "lore_obelisk", "zone": "bazaar", "pos": [-15.0, 0.4, 2.0], "lore_id": "lore_04", "xp": 45},
    {"object_id": "obelisk_arena", "name": "Vanguard Champion Monument", "kind": "lore_obelisk", "zone": "arena", "pos": [23.0, 0.4, -9.0], "lore_id": "lore_05", "xp": 50},
    # 3 Crafting Stations
    {"object_id": "station_forge", "name": "Sanctum Blacksmith Forge", "kind": "crafting_station", "zone": "sanctum", "pos": [10.2, 0.4, 7.6], "station": "Blacksmith Forge", "xp": 20},
    {"object_id": "station_alchemy", "name": "Moonleaf Alchemy Table", "kind": "crafting_station", "zone": "bazaar", "pos": [-12.5, 0.4, 9.5], "station": "Alchemy Table", "xp": 20},
    {"object_id": "station_anvil", "name": "Starlight Enchanting Anvil", "kind": "crafting_station", "zone": "observatory", "pos": [13.5, 0.4, 11.0], "station": "Enchanting Anvil", "xp": 25},
    # 2 Inns (Rested XP)
    {"object_id": "inn_sanctum", "name": "Emerald Sanctum Hearth Inn", "kind": "inn_hearth", "zone": "sanctum", "pos": [-10.8, 0.4, -9.5], "xp": 25},
    {"object_id": "inn_bazaar", "name": "Golden Lantern Tavern", "kind": "inn_hearth", "zone": "bazaar", "pos": [-20.0, 0.4, 16.5], "xp": 25},
    # 3 Interactive Doors / Levers
    {"object_id": "lever_astrolabe", "name": "Astrolabe Conduit Lever", "kind": "door_lever", "zone": "observatory", "pos": [19.0, 0.4, 19.5], "xp": 35},
    {"object_id": "lever_arena_gate", "name": "Obsidian Arena Gate Lever", "kind": "door_lever", "zone": "arena", "pos": [12.5, 0.4, -12.0], "xp": 35},
    {"object_id": "lever_spire_vault", "name": "Sealed Aether Vault Lever", "kind": "door_lever", "zone": "arena", "pos": [21.0, 0.4, -20.5], "xp": 45},
    # 2 Fast-Travel Portal Waystones
    {"object_id": "waystone_sanctum", "name": "Sanctum Prime Waystone", "kind": "waystone", "zone": "sanctum", "pos": [0.0, 0.5, 11.2], "xp": 30},
    {"object_id": "waystone_observatory", "name": "Observatory Summit Waystone", "kind": "waystone", "zone": "observatory", "pos": [16.5, 0.5, 24.5], "xp": 30},
]
OBJECT_BY_ID = {o["object_id"]: o for o in WORLD_OBJECTS}

TOWN_MULTIPLIERS: dict[str, float] = {
    "sanctum": 1.00,
    "observatory": 1.12,
    "bazaar": 0.92,
    "arena": 1.16,
}


def _rep_tier(points: int) -> str:
    if points < -300:
        return "Hated"
    if points < 0:
        return "Hostile"
    if points < 300:
        return "Neutral"
    if points < 900:
        return "Friendly"
    if points < 2100:
        return "Honored"
    if points < 4200:
        return "Revered"
    return "Exalted"


def _xp_for_next_level(level: int) -> int:
    return int(100 + (level - 1) * 85 + (level - 1) * (level - 1) * 15)


class RPG7DayStore:
    """Thread-safe, JSON-persisted WoW-grade 7-day RPG & MMO economy store."""

    def __init__(self, state_path: Path = Path("/var/lib/axon-forge/omniworld_rpg_7day.json")) -> None:
        self.state_path = assert_safe_path(state_path)
        self._lock = threading.RLock()
        self._state = self._load()

    def _default_state(self) -> dict[str, Any]:
        return {
            "schema": "cereworld.rpg_7day.v1",
            "next_listing_id": 1001,
            "users": {},
            "listings": [
                {
                    "listing_id": "ah_1000",
                    "seller_id": "ironhaven_broker",
                    "item_id": "aether_shard",
                    "qty": 1,
                    "price_gold": 48,
                    "status": "open",
                    "created_ts": int(time.time()),
                }
            ],
        }

    def _load(self) -> dict[str, Any]:
        if self.state_path.exists():
            try:
                data = json.loads(self.state_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("users"), dict):
                    data.setdefault("listings", [])
                    data.setdefault("next_listing_id", 1001)
                    return data
            except Exception:
                pass
        return self._default_state()

    def _save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".rpg7_", suffix=".json", dir=str(self.state_path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(self._state, fh, indent=2)
            os.replace(tmp_name, self.state_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def _ensure_user(self, user_id: str) -> dict[str, Any]:
        uid = str(user_id or "cklaus").strip()[:48] or "cklaus"
        u = self._state["users"].get(uid)
        if not isinstance(u, dict):
            u = {
                "user_id": uid,
                "class_id": "guardian",
                "level": 1,
                "xp": 0,
                "gold": 250,
                "hp": 160,
                "rested_xp_bonus": 0,
                "equipment": {
                    "weapon": "apprentice_blade",
                    "armor": "traveler_tunic",
                    "relic": "emerald_charm",
                    "mount": "crimson_gt_key",
                },
                "inventory": {
                    "iron_ore": 5,
                    "obsidian_ore": 2,
                    "wood": 5,
                    "moonleaf": 4,
                    "aether_shard": 3,
                    "health_potion": 2,
                },
                "quests": {},
                "factions": {f["faction_id"]: 150 for f in FACTIONS},
                "unlocked_lore": ["lore_01"],
                "active_enemies": {},
                "interacted_objects": {},
                "kills": 0,
            }
            self._state["users"][uid] = u
        self._recompute_stats(u)
        return u

    def _recompute_stats(self, u: dict[str, Any]) -> None:
        cls = next((c for c in CLASSES if c["class_id"] == u.get("class_id")), CLASSES[0])
        lv = max(1, min(MAX_LEVEL, int(u.get("level", 1))))
        max_hp = cls["base_hp"] + (lv - 1) * 18
        atk = cls["base_atk"] + (lv - 1) * 4
        defn = cls["base_def"] + (lv - 1) * 2
        for slot_item in (u.get("equipment") or {}).values():
            it = ITEM_CATALOG.get(str(slot_item or ""))
            if it:
                max_hp += int(it.get("hp", 0))
                atk += int(it.get("atk", 0))
                defn += int(it.get("def", 0))
        u["max_hp"] = max_hp
        u["attack"] = atk
        u["defense"] = defn
        u["hp"] = max(1, min(max_hp, int(u.get("hp", max_hp))))
        u["xp_to_next"] = _xp_for_next_level(lv)

    def _grant_xp(self, u: dict[str, Any], base_xp: int) -> tuple[int, bool]:
        bonus_pct = int(u.get("rested_xp_bonus", 0))
        total_xp = int(round(base_xp * (1.0 + bonus_pct / 100.0)))
        u["xp"] = int(u.get("xp", 0)) + total_xp
        leveled = False
        while u["level"] < MAX_LEVEL and u["xp"] >= _xp_for_next_level(u["level"]):
            u["xp"] -= _xp_for_next_level(u["level"])
            u["level"] += 1
            leveled = True
            self._recompute_stats(u)
            u["hp"] = u["max_hp"]
        self._recompute_stats(u)
        return total_xp, leveled

    def _public_char(self, u: dict[str, Any]) -> dict[str, Any]:
        return {
            "user_id": u["user_id"],
            "class_id": u["class_id"],
            "level": u["level"],
            "max_level": MAX_LEVEL,
            "xp": u["xp"],
            "xp_to_next": u["xp_to_next"],
            "gold": u["gold"],
            "hp": u["hp"],
            "max_hp": u["max_hp"],
            "attack": u["attack"],
            "defense": u["defense"],
            "rested_xp_bonus": u.get("rested_xp_bonus", 0),
            "equipment": dict(u.get("equipment") or {}),
            "inventory": dict(u.get("inventory") or {}),
            "kills": int(u.get("kills", 0)),
        }

    # --- G1: 7-Day Campaign & Quests ---

    def get_campaign(self, user_id: str) -> dict[str, Any]:
        with self._lock:
            u = self._ensure_user(user_id)
            q_state = u.get("quests") or {}
            quests_out = []
            for q in CAMPAIGN_QUESTS:
                st = q_state.get(q["quest_id"]) or {"status": "available", "step_index": 0}
                quests_out.append({**q, "status": st["status"], "step_index": st["step_index"]})
            factions_out = [
                {
                    **f,
                    "rep_points": int((u.get("factions") or {}).get(f["faction_id"], 0)),
                    "tier": _rep_tier(int((u.get("factions") or {}).get(f["faction_id"], 0))),
                }
                for f in FACTIONS
            ]
            unlocked = set(u.get("unlocked_lore") or [])
            lore_out = [{**l, "unlocked": l["lore_id"] in unlocked} for l in LORE_ENTRIES]
            self._save()
            return {
                "ok": True,
                "chapters": STORY_CHAPTERS,
                "quests": quests_out,
                "factions": factions_out,
                "lore": lore_out,
                "character": self._public_char(u),
            }

    def accept_quest(self, user_id: str, quest_id: str) -> dict[str, Any]:
        q = QUEST_BY_ID.get(str(quest_id or ""))
        if not q:
            raise ValueError(f"Unknown quest_id {quest_id!r}")
        with self._lock:
            u = self._ensure_user(user_id)
            cur = u["quests"].get(q["quest_id"])
            if not cur or cur.get("status") == "available":
                u["quests"][q["quest_id"]] = {"status": "active", "step_index": 0}
            self._save()
            return {"ok": True, "quest_id": q["quest_id"], "status": u["quests"][q["quest_id"]]["status"]}

    def progress_quest(self, user_id: str, quest_id: str, step_delta: int = 1) -> dict[str, Any]:
        q = QUEST_BY_ID.get(str(quest_id or ""))
        if not q:
            raise ValueError(f"Unknown quest_id {quest_id!r}")
        with self._lock:
            u = self._ensure_user(user_id)
            st = u["quests"].setdefault(q["quest_id"], {"status": "active", "step_index": 0})
            completed_now = False
            rewards: dict[str, Any] = {}
            if st["status"] != "completed":
                st["status"] = "active"
                st["step_index"] = min(len(q["steps"]), int(st.get("step_index", 0)) + max(1, int(step_delta)))
                if st["step_index"] >= len(q["steps"]):
                    st["status"] = "completed"
                    completed_now = True
                    xp_gained, leveled = self._grant_xp(u, int(q["reward_xp"]))
                    u["gold"] += int(q["reward_gold"])
                    it = q.get("reward_item")
                    if it:
                        u["inventory"][it] = int(u["inventory"].get(it, 0)) + 1
                    fac = q.get("faction")
                    if fac:
                        u["factions"][fac] = int(u["factions"].get(fac, 0)) + 150
                    rewards = {"xp": xp_gained, "gold": q["reward_gold"], "item": it, "leveled_up": leveled}
            self._save()
            return {
                "ok": True,
                "quest_id": q["quest_id"],
                "step_index": st["step_index"],
                "total_steps": len(q["steps"]),
                "completed": st["status"] == "completed",
                "completed_now": completed_now,
                "rewards": rewards,
                "character": self._public_char(u),
            }

    # --- G2: Character, Gear & Active Combat ---

    def get_character(self, user_id: str, zone: str = "sanctum") -> dict[str, Any]:
        with self._lock:
            u = self._ensure_user(user_id)
            zone_enemies = [e for e in ALL_ENEMIES if e["zone"] == zone] or ALL_ENEMIES[:2]
            self._save()
            return {
                "ok": True,
                "max_level": MAX_LEVEL,
                "classes": CLASSES,
                "all_skills": ALL_SKILLS,
                "all_enemies": ALL_ENEMIES,
                "zone_enemies": zone_enemies,
                "character": self._public_char(u),
            }

    def equip_item(self, user_id: str, item_id: str) -> dict[str, Any]:
        it = ITEM_CATALOG.get(str(item_id or ""))
        if not it or not it.get("slot"):
            raise ValueError(f"Item {item_id!r} is not equippable")
        with self._lock:
            u = self._ensure_user(user_id)
            if int(u["inventory"].get(item_id, 0)) <= 0 and u["equipment"].get(it["slot"]) != item_id:
                raise ValueError(f"Player does not own {item_id!r}")
            prev = u["equipment"].get(it["slot"])
            if prev != item_id:
                u["inventory"][item_id] = int(u["inventory"].get(item_id, 0)) - 1
                if u["inventory"][item_id] <= 0:
                    u["inventory"].pop(item_id, None)
                if prev:
                    u["inventory"][prev] = int(u["inventory"].get(prev, 0)) + 1
                u["equipment"][it["slot"]] = item_id
            self._recompute_stats(u)
            self._save()
            return {"ok": True, "slot": it["slot"], "equipped": item_id, "character": self._public_char(u)}

    def combat_engage(self, user_id: str, enemy_id: str, skill_id: str = "basic_strike") -> dict[str, Any]:
        enemy = ENEMY_BY_ID.get(str(enemy_id or ""))
        if not enemy:
            raise ValueError(f"Unknown enemy_id {enemy_id!r}")
        skill = SKILL_BY_ID.get(str(skill_id or "basic_strike"), SKILL_BY_ID["basic_strike"])
        with self._lock:
            u = self._ensure_user(user_id)
            cur_hp = int(u["active_enemies"].get(enemy["enemy_id"], enemy["max_hp"]))
            if cur_hp <= 0:
                cur_hp = enemy["max_hp"]

            # Player attack + skill multiplier + Melete Guardian AI companion assist!
            melete_assist = 6 + u["level"]
            dmg = max(5, int(round(u["attack"] * float(skill["dmg_mult"]) + int(skill["flat_dmg"]) + melete_assist)))
            if int(skill.get("heal", 0)) > 0:
                u["hp"] = min(u["max_hp"], u["hp"] + int(skill["heal"]))
            cur_hp = max(0, cur_hp - dmg)

            victory = cur_hp <= 0
            counter_dmg = 0
            xp_gained = 0
            leveled = False
            loot: list[str] = []
            respawned = False

            if victory:
                u["active_enemies"].pop(enemy["enemy_id"], None)
                u["kills"] = int(u.get("kills", 0)) + 1
                xp_gained, leveled = self._grant_xp(u, int(enemy["xp"]))
                u["gold"] += int(enemy["gold"])
                loot_item = str(enemy.get("loot") or "")
                if loot_item:
                    u["inventory"][loot_item] = int(u["inventory"].get(loot_item, 0)) + 1
                    loot.append(loot_item)
                # Reward faction reputation on enemy/boss defeat
                fac_map = {"sanctum": "emerald_order", "observatory": "starlight_scholars", "bazaar": "ironhaven_guild", "arena": "obsidian_vanguard"}
                fac = fac_map.get(enemy["zone"], "emerald_order")
                u["factions"][fac] = int(u["factions"].get(fac, 0)) + (180 if enemy["is_boss"] else 45)
            else:
                u["active_enemies"][enemy["enemy_id"]] = cur_hp
                counter_dmg = max(2, int(enemy["atk"]) - (u["defense"] // 2))
                u["hp"] -= counter_dmg
                if u["hp"] <= 0:
                    # Respawn cleanly at Sanctum Shrine with full HP & small repair sink
                    u["hp"] = u["max_hp"]
                    u["gold"] = max(0, u["gold"] - 5)
                    respawned = True

            self._save()
            return {
                "ok": True,
                "enemy_id": enemy["enemy_id"],
                "enemy_name": enemy["name"],
                "enemy_hp": cur_hp,
                "enemy_max_hp": enemy["max_hp"],
                "skill_used": skill["name"],
                "melete_assist_dmg": melete_assist,
                "damage_dealt": dmg,
                "counter_damage": counter_dmg,
                "victory": victory,
                "respawned_at_shrine": respawned,
                "xp_gained": xp_gained,
                "leveled_up": leveled,
                "loot": loot,
                "character": self._public_char(u),
            }

    # --- G3: 36 Stateful Interactive World Objects ---

    def list_world_objects(self, user_id: str, zone: str | None = None) -> dict[str, Any]:
        with self._lock:
            u = self._ensure_user(user_id)
            inter = u.get("interacted_objects") or {}
            out = []
            for obj in WORLD_OBJECTS:
                if zone and obj["zone"] != zone:
                    continue
                out.append({**obj, "interacted_count": int(inter.get(obj["object_id"], 0)), "ready": True})
            self._save()
            return {
                "ok": True,
                "count": len(out),
                "distinct_kinds": sorted({o["kind"] for o in out}),
                "objects": out,
            }

    def interact_world_object(self, user_id: str, object_id: str) -> dict[str, Any]:
        obj = OBJECT_BY_ID.get(str(object_id or ""))
        if not obj:
            raise ValueError(f"Unknown object_id {object_id!r}")
        with self._lock:
            u = self._ensure_user(user_id)
            u["interacted_objects"][obj["object_id"]] = int(u["interacted_objects"].get(obj["object_id"], 0)) + 1
            rewards: dict[str, Any] = {}
            xp_gained, leveled = self._grant_xp(u, int(obj.get("xp", 20)))
            kind = obj["kind"]
            if kind in ("chest", "ore_vein", "herb_node"):
                it = obj.get("reward_item")
                if it:
                    u["inventory"][it] = int(u["inventory"].get(it, 0)) + 1
                    rewards["item"] = it
                g = int(obj.get("reward_gold", 0))
                if g > 0:
                    u["gold"] += g
                    rewards["gold"] = g
            elif kind == "inn_hearth":
                u["rested_xp_bonus"] = 50
                u["hp"] = u["max_hp"]
                rewards["buff"] = "+50% Rested XP & Full HP Restored"
            elif kind == "lore_obelisk":
                lid = obj.get("lore_id")
                if lid and lid not in u["unlocked_lore"]:
                    u["unlocked_lore"].append(lid)
                rewards["lore_unlocked"] = lid
            elif kind == "door_lever":
                rewards["gate_toggled"] = True
            elif kind == "crafting_station":
                rewards["station_ready"] = obj.get("station")
            elif kind == "waystone":
                rewards["attuned_zone"] = obj["zone"]

            self._save()
            return {
                "ok": True,
                "object_id": obj["object_id"],
                "name": obj["name"],
                "kind": kind,
                "rewards": rewards,
                "xp_gained": xp_gained,
                "leveled_up": leveled,
                "rested_xp_bonus": u.get("rested_xp_bonus", 0),
                "character": self._public_char(u),
            }

    # --- G4: Living Economy, Vendors, Auction House, Zero-Dupe P2P Trade & Crafting ---

    def get_market_listings(self, user_id: str, zone: str = "sanctum") -> dict[str, Any]:
        with self._lock:
            u = self._ensure_user(user_id)
            mult = float(TOWN_MULTIPLIERS.get(zone, 1.0))
            vendor = [
                {
                    "item_id": iid,
                    "name": it["name"],
                    "rarity": it["rarity"],
                    "slot": it.get("slot"),
                    "buy_price": max(2, int(round(it["buy_price"] * mult))),
                    "sell_price": max(1, int(round(it["sell_price"] * mult))),
                }
                for iid, it in ITEM_CATALOG.items()
            ]
            open_listings = [l for l in self._state["listings"] if l.get("status") == "open"]
            spread_pct = round((max(TOWN_MULTIPLIERS.values()) - min(TOWN_MULTIPLIERS.values())) * 100.0, 1)
            self._save()
            return {
                "ok": True,
                "zone": zone,
                "town_multipliers": TOWN_MULTIPLIERS,
                "regional_price_spread_pct": spread_pct,
                "vendor_catalog": vendor,
                "listings": open_listings,
                "recipes": CRAFT_RECIPES,
                "character": self._public_char(u),
            }

    def vendor_buy(self, user_id: str, item_id: str, qty: int = 1, zone: str = "sanctum") -> dict[str, Any]:
        it = ITEM_CATALOG.get(str(item_id or ""))
        if not it:
            raise ValueError(f"Unknown item_id {item_id!r}")
        q = max(1, min(99, int(qty)))
        unit = max(2, int(round(it["buy_price"] * float(TOWN_MULTIPLIERS.get(zone, 1.0)))))
        total = unit * q
        with self._lock:
            u = self._ensure_user(user_id)
            if u["gold"] < total:
                raise ValueError(f"Insufficient gold ({u['gold']} < {total})")
            u["gold"] -= total
            u["inventory"][item_id] = int(u["inventory"].get(item_id, 0)) + q
            self._save()
            return {"ok": True, "item_id": item_id, "qty": q, "unit_price": unit, "total_gold": total, "character": self._public_char(u)}

    def vendor_sell(self, user_id: str, item_id: str, qty: int = 1, zone: str = "sanctum") -> dict[str, Any]:
        it = ITEM_CATALOG.get(str(item_id or ""))
        if not it:
            raise ValueError(f"Unknown item_id {item_id!r}")
        q = max(1, min(99, int(qty)))
        unit = max(1, int(round(it["sell_price"] * float(TOWN_MULTIPLIERS.get(zone, 1.0)))))
        total = unit * q
        with self._lock:
            u = self._ensure_user(user_id)
            have = int(u["inventory"].get(item_id, 0))
            if have < q:
                raise ValueError(f"Insufficient {item_id} ({have} < {q})")
            u["inventory"][item_id] = have - q
            if u["inventory"][item_id] <= 0:
                u["inventory"].pop(item_id, None)
            u["gold"] += total
            self._save()
            return {"ok": True, "item_id": item_id, "qty": q, "unit_price": unit, "total_gold": total, "character": self._public_char(u)}

    def market_list(self, seller_id: str, item_id: str, qty: int, price_gold: int) -> dict[str, Any]:
        if item_id not in ITEM_CATALOG:
            raise ValueError(f"Unknown item_id {item_id!r}")
        q = max(1, min(99, int(qty)))
        price = max(5, int(price_gold))
        fee = max(2, int(round(price * 0.05)))  # 5% listing-fee gold sink
        with self._lock:
            u = self._ensure_user(seller_id)
            have = int(u["inventory"].get(item_id, 0))
            if have < q:
                raise ValueError(f"Seller lacks {item_id} ({have} < {q})")
            if u["gold"] < fee:
                raise ValueError(f"Seller lacks listing fee ({u['gold']} < {fee})")
            # Atomic escrow lock + gold sink
            u["gold"] -= fee
            u["inventory"][item_id] = have - q
            if u["inventory"][item_id] <= 0:
                u["inventory"].pop(item_id, None)
            lid = f"ah_{self._state['next_listing_id']}"
            self._state["next_listing_id"] += 1
            listing = {
                "listing_id": lid,
                "seller_id": u["user_id"],
                "item_id": item_id,
                "qty": q,
                "price_gold": price,
                "listing_fee_gold": fee,
                "status": "open",
                "created_ts": int(time.time()),
            }
            self._state["listings"].append(listing)
            self._save()
            return {"ok": True, "listing_id": lid, "listing_fee_gold": fee, "listing": listing, "character": self._public_char(u)}

    def market_buyout(self, buyer_id: str, listing_id: str) -> dict[str, Any]:
        with self._lock:
            listing = next((l for l in self._state["listings"] if l["listing_id"] == listing_id and l.get("status") == "open"), None)
            if not listing:
                raise ValueError(f"Listing {listing_id!r} not found or already closed")
            buyer = self._ensure_user(buyer_id)
            seller = self._ensure_user(listing["seller_id"])
            if buyer["user_id"] == seller["user_id"]:
                raise ValueError("Cannot buy out your own listing")
            price = int(listing["price_gold"])
            if buyer["gold"] < price:
                raise ValueError(f"Buyer lacks gold ({buyer['gold']} < {price})")
            gold_sum_before = buyer["gold"] + seller["gold"]
            buyer["gold"] -= price
            seller["gold"] += price
            item_id = listing["item_id"]
            buyer["inventory"][item_id] = int(buyer["inventory"].get(item_id, 0)) + int(listing["qty"])
            listing["status"] = "sold"
            listing["buyer_id"] = buyer["user_id"]
            escrow_conserved = (buyer["gold"] + seller["gold"]) == gold_sum_before
            self._save()
            return {
                "ok": True,
                "listing_id": listing_id,
                "item_id": item_id,
                "qty": listing["qty"],
                "price_gold": price,
                "escrow_conserved": escrow_conserved,
                "buyer_gold": buyer["gold"],
                "seller_gold": seller["gold"],
            }

    def trade_execute(
        self,
        from_user: str,
        to_user: str,
        offer_gold: int,
        request_item_id: str,
        request_qty: int = 1,
    ) -> dict[str, Any]:
        if request_item_id not in ITEM_CATALOG:
            raise ValueError(f"Unknown item_id {request_item_id!r}")
        gold_amt = max(0, int(offer_gold))
        qty = max(1, min(99, int(request_qty)))
        with self._lock:
            a = self._ensure_user(from_user)
            b = self._ensure_user(to_user)
            if a["user_id"] == b["user_id"]:
                raise ValueError("Cannot P2P trade with yourself")
            if a["gold"] < gold_amt:
                raise ValueError(f"Insufficient gold ({a['gold']} < {gold_amt})")
            b_have = int(b["inventory"].get(request_item_id, 0))
            if b_have < qty:
                raise ValueError(f"Peer lacks {request_item_id} ({b_have} < {qty})")

            gold_before = a["gold"] + b["gold"]
            item_before = int(a["inventory"].get(request_item_id, 0)) + b_have

            a["gold"] -= gold_amt
            b["gold"] += gold_amt
            b["inventory"][request_item_id] = b_have - qty
            if b["inventory"][request_item_id] <= 0:
                b["inventory"].pop(request_item_id, None)
            a["inventory"][request_item_id] = int(a["inventory"].get(request_item_id, 0)) + qty

            gold_after = a["gold"] + b["gold"]
            item_after = int(a["inventory"].get(request_item_id, 0)) + int(b["inventory"].get(request_item_id, 0))
            zero_dupe = (gold_before == gold_after) and (item_before == item_after)
            self._save()
            return {
                "ok": True,
                "from_user": a["user_id"],
                "to_user": b["user_id"],
                "gold_transferred": gold_amt,
                "item_transferred": request_item_id,
                "qty": qty,
                "zero_dupe_verified": zero_dupe,
            }

    def craft_item(self, user_id: str, recipe_id: str) -> dict[str, Any]:
        rec = RECIPE_BY_ID.get(str(recipe_id or ""))
        if not rec:
            raise ValueError(f"Unknown recipe_id {recipe_id!r}")
        with self._lock:
            u = self._ensure_user(user_id)
            for mat, need in rec["inputs"].items():
                if int(u["inventory"].get(mat, 0)) < int(need):
                    raise ValueError(f"Missing material {mat} ({u['inventory'].get(mat, 0)} < {need})")
            for mat, need in rec["inputs"].items():
                u["inventory"][mat] -= int(need)
                if u["inventory"][mat] <= 0:
                    u["inventory"].pop(mat, None)
            out_item = rec["output"]
            u["inventory"][out_item] = int(u["inventory"].get(out_item, 0)) + int(rec["qty"])
            xp_gained, leveled = self._grant_xp(u, int(rec["xp"]))
            self._save()
            return {
                "ok": True,
                "recipe_id": recipe_id,
                "crafted_item": out_item,
                "qty": rec["qty"],
                "xp_gained": xp_gained,
                "leveled_up": leveled,
                "character": self._public_char(u),
            }


def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    # 1. Safety guard
    safe_ok = True
    for bad in ("/opt/cere/prod-t4/rpg.json", "/var/lib/axon-forge/telemetry/trainbench_baseline.json"):
        try:
            assert_safe_path(Path(bad))
            safe_ok = False
        except RPGEngineSafetyError:
            pass
    checks["gpu1_and_baseline_refused"] = safe_ok
    if not safe_ok:
        wrong_acc += 1

    with tempfile.TemporaryDirectory(prefix="cere_rpg7_test_") as td:
        store = RPG7DayStore(Path(td) / "rpg_test.json")

        # 2. Campaign depth: 7 days, 28 multi-step quests, 16 lore, 4 factions
        camp = store.get_campaign("hero_a")
        checks["campaign_7days_28quests_ok"] = (
            len(camp["chapters"]) == 7
            and len(camp["quests"]) == 28
            and all(len(q["steps"]) >= 2 for q in camp["quests"])
            and len(camp["lore"]) == 16
            and len(camp["factions"]) == 4
        )
        if not checks["campaign_7days_28quests_ok"]:
            wrong_acc += 1

        # 3. Quest accept + complete + XP/Gold grant
        store.accept_quest("hero_a", "d1_q2_first_harvest")
        p1 = store.progress_quest("hero_a", "d1_q2_first_harvest", 1)
        p2 = store.progress_quest("hero_a", "d1_q2_first_harvest", 1)
        checks["quest_progression_and_levelup_ok"] = (
            not p1["completed"] and p2["completed"] and p2["character"]["level"] >= 2
        )
        if not checks["quest_progression_and_levelup_ok"]:
            wrong_acc += 1

        # 4. Combat + Boss defeat + Loot
        res = {}
        for _ in range(8):
            res = store.combat_engage("hero_a", "sanctum_wraith", "aether_slash")
            if res["victory"]:
                break
        checks["combat_victory_and_loot_ok"] = bool(res.get("victory") and res.get("xp_gained", 0) > 0 and res.get("loot"))
        if not checks["combat_victory_and_loot_ok"]:
            wrong_acc += 1

        # 5. Interactive objects: 36 objects across 8 kinds + Inn rested XP
        objs = store.list_world_objects("hero_a")
        i_chest = store.interact_world_object("hero_a", "chest_sanctum_east")
        i_inn = store.interact_world_object("hero_a", "inn_sanctum")
        checks["world_36objects_8kinds_and_rested_ok"] = (
            objs["count"] == 36
            and len(objs["distinct_kinds"]) == 8
            and bool(i_chest["rewards"].get("gold"))
            and i_inn["rested_xp_bonus"] == 50
        )
        if not checks["world_36objects_8kinds_and_rested_ok"]:
            wrong_acc += 1

        # 6. Living Economy: Vendor spread + AH listing fee + atomic buyout + P2P zero-dupe + Crafting
        vb = store.vendor_buy("hero_a", "health_potion", 1)
        vs = store.vendor_sell("hero_a", "health_potion", 1)
        lst = store.market_list("hero_a", "iron_ore", 1, 40)
        bo = store.market_buyout("hero_b", lst["listing_id"])
        tr = store.trade_execute("hero_a", "hero_b", 15, "iron_ore", 1)
        cr = store.craft_item("hero_a", "aether_blade")
        checks["economy_ah_p2p_craft_zero_dupe_ok"] = (
            vb["unit_price"] > vs["unit_price"]
            and lst["listing_fee_gold"] >= 2
            and bo["escrow_conserved"]
            and tr["zero_dupe_verified"]
            and cr["crafted_item"] == "aether_blade"
        )
        if not checks["economy_ah_p2p_craft_zero_dupe_ok"]:
            wrong_acc += 1

    return {
        "schema": "cereworld.rpg_7day.selftest.v1",
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld WoW-Grade 7-Day RPG & Economy Engine")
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
