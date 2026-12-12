#!/usr/bin/env python3
"""CereWorld Theme-Gated Multi-Genre Catalog & Creator Item Workshop Engine.

Provides 4 full game themes (+ universal):
  - high_fantasy    (150 props/items, 100 outfits, 100 weapons, 100 mounts/vehicles = 450)
  - modern_racing   (150 props/items, 100 outfits, 100 tools/gear, 100 cars/bikes   = 450)
  - zen_historical  (150 props/items, 100 outfits, 100 weapons, 100 vessels/mounts  = 450)
  - cyberpunk_scifi (150 props/items, 100 outfits, 100 weapons, 100 hover/mechs     = 450)
  - universal       (24 cross-theme staples)
Total built-in catalog: 1,824 deterministic, Merkle-hashed modular archetype x variant items.

World Owners configure per-world `catalog_policy` (primary theme, allowed themes,
allowed categories, blocked item IDs, custom-item toggle). Enforced server-side and in UI
so a modern supercar cannot be spawned/equipped inside a strict high-fantasy world unless
the world owner explicitly permits it. World Owners/Admins/Contributors can also mint
custom creator items in their world's Creator Workshop.

Strictly CPU/GPU-0 only. Hard-refuses GPU-1 tokens and frozen baseline files.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import html
import json
import re
import tempfile
import time
from pathlib import Path
from typing import Any

SCHEMA = "cereworld.theme_catalog.v1"
FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", "prod-t4", ":18307", ":18308",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})

DEFAULT_STATE_DIR = Path("/var/lib/axon-forge/worlds")
VALID_CATEGORIES: tuple[str, ...] = ("prop", "outfit", "weapon", "vehicle")
VALID_RARITIES: tuple[str, ...] = ("common", "uncommon", "rare", "epic", "legendary")
OWNER_POLICY_ROLES: frozenset[str] = frozenset({"owner", "admin"})
CREATOR_ITEM_ROLES: frozenset[str] = frozenset({"owner", "admin", "contributor"})


class CatalogSafetyError(ValueError):
    """Raised when forbidden GPU-1 tokens or frozen baseline paths are passed."""


def assert_safe_text(text: str) -> str:
    low = str(text or "").lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise CatalogSafetyError(f"Refusing forbidden GPU-1 token {tok!r}")
    return str(text or "")


def assert_safe_path(p: Path) -> Path:
    s = str(p)
    assert_safe_text(s)
    if p.name in FROZEN_BASELINES:
        raise CatalogSafetyError(f"Refusing frozen baseline file {s!r}")
    return p


def _merkle_id(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Theme Definitions (Archetypes x Curated Variant Matrices = 450 Items/Theme)
# ---------------------------------------------------------------------------

THEME_META: dict[str, dict[str, Any]] = {
    "high_fantasy": {
        "theme_id": "high_fantasy",
        "label": "High Fantasy RPG",
        "tagline": "Gothic citadels, forged runeblades, enchanted armor & arcane mounts",
        "accent_hex": "#2dd4bf",
        "icon": "⚔️",
    },
    "modern_racing": {
        "theme_id": "modern_racing",
        "label": "Modern City & Street Racing",
        "tagline": "GT supercars, drift hatchbacks, pit garages, streetwear & racing gear",
        "accent_hex": "#ef4444",
        "icon": "🏎️",
    },
    "zen_historical": {
        "theme_id": "zen_historical",
        "label": "Zen Sanctuary & Historical",
        "tagline": "Torii shrines, silk kimonos, masterwork katanas & cedar river skiffs",
        "accent_hex": "#f472b6",
        "icon": "⛩️",
    },
    "cyberpunk_scifi": {
        "theme_id": "cyberpunk_scifi",
        "label": "Cyberpunk & Sci-Fi Frontier",
        "tagline": "Hoverbikes, plasma blades, neon exosuits & holographic megastructures",
        "accent_hex": "#38bdf8",
        "icon": "🚀",
    },
    "universal": {
        "theme_id": "universal",
        "label": "Universal Essentials",
        "tagline": "Timeless props, lanterns, signposts & traveler basics usable in any world",
        "accent_hex": "#eab308",
        "icon": "🌐",
    },
}

DEFAULT_WORLD_POLICIES: dict[str, dict[str, Any]] = {
    "aethergate_frontier": {
        "primary_theme": "high_fantasy",
        "allowed_themes": ["high_fantasy", "universal"],
        "allowed_categories": list(VALID_CATEGORIES),
        "blocked_item_ids": [],
        "allow_custom_creator_items": True,
    },
    "sunset_speedway": {
        "primary_theme": "modern_racing",
        "allowed_themes": ["modern_racing", "universal"],
        "allowed_categories": list(VALID_CATEGORIES),
        "blocked_item_ids": [],
        "allow_custom_creator_items": True,
    },
    "zen_sanctuary": {
        "primary_theme": "zen_historical",
        "allowed_themes": ["zen_historical", "universal"],
        "allowed_categories": list(VALID_CATEGORIES),
        "blocked_item_ids": [],
        "allow_custom_creator_items": True,
    },
}

# 10 curated palettes/materials per theme (crossed with 15 prop archetypes = 150 props,
# 10 outfit archetypes = 100 outfits, 10 weapon archetypes = 100 weapons, 10 vehicle archetypes = 100 vehicles!)
_THEME_BLUEPRINTS: dict[str, dict[str, Any]] = {
    "high_fantasy": {
        "variants": [
            ("Ironhaven",   "#64748b", "#cbd5e1", "forged_iron",    "common",    0),
            ("Verdant",     "#15803d", "#86efac", "emerald_enamel", "common",    1),
            ("Oakwood",     "#78350f", "#d97706", "carved_oak",     "uncommon",  2),
            ("Silverleaf",  "#94a3b8", "#e2e8f0", "polished_silver","uncommon",  3),
            ("Sanctum",     "#0f766e", "#5eead4", "aether_crystal", "rare",      4),
            ("Sunfire",     "#b45309", "#fde047", "gilded_brass",   "rare",      5),
            ("Obsidian",    "#1e1b2e", "#f97316", "volcanic_plate", "epic",      6),
            ("Starlight",   "#312e81", "#818cf8", "astral_weave",   "epic",      7),
            ("Dragonscale", "#7f1d1d", "#fbbf24", "crimson_scale",  "legendary", 8),
            ("Dawnbreaker", "#0d9488", "#fef08a", "radiant_mithril","legendary", 9),
        ],
        "prop": [
            ("Watchtower",       "tower",     "architecture", "Fortified stone sentinel spire."),
            ("Sanctum Arch",     "arch",      "architecture", "Carved Gothic archway with rune keystone."),
            ("Timber Lodge",     "house",     "architecture", "Half-timbered hearth cabin with leaded windows."),
            ("Stone Brazier",    "lamp",      "lighting",     "Wrought-iron fire bowl burning bright embers."),
            ("Aether Crystal",   "crystal",   "magic",        "Resonant floating crystal pillar."),
            ("Treasure Chest",   "chest",     "loot",         "Iron-bound adventurer coffer."),
            ("Alchemy Bench",    "table",     "crafting",     "Oak worktable lined with glowing vials."),
            ("Blacksmith Anvil", "anvil",     "crafting",     "Heavy horn anvil for blade forging."),
            ("Guild Banner",     "banner",    "decor",        "Embroidered heraldic war standard."),
            ("Rune Obelisk",     "obelisk",   "magic",        "Monolith inscribed with ancient glyphs."),
            ("Tavern Barrel",    "barrel",    "furniture",    "Oak cask banded with forged iron hoops."),
            ("Healing Fountain", "fountain",  "magic",        "Tiered basin of shimmering spring water."),
            ("Ancient Statue",   "statue",    "decor",        "Weathered hero monument on stone plinth."),
            ("Market Stall",     "stall",     "commerce",     "Canopied merchant booth for bazaar trade."),
            ("Hearth Cauldron",  "cauldron",  "consumable",   "Simmering stew kettle for party buffs."),
        ],
        "outfit": [
            ("Vanguard Plate",   "armor_heavy",  "armor",   "Articulated steel pauldrons and breastplate."),
            ("Ranger Cloak",     "armor_light",  "cloak",   "Weatherproof hooded traveler mantle."),
            ("Arcanist Robes",   "robe_mage",    "robe",    "Rune-stitched ceremonial spellcaster vestments."),
            ("Paladin Cuirass",  "armor_heavy",  "armor",   "Gilded knight tabard over fluted steel."),
            ("Bazaar Tunic",     "tunic_cloth",  "shirt",   "Tailored merchant coat with brass clasps."),
            ("Shadow Jerkin",    "armor_light",  "leather", "Supple stitched scout leather doublet."),
            ("Warden Mantle",    "robe_mage",    "cloak",   "Layered emerald-trimmed guardian shoulders."),
            ("Forge Apron",      "tunic_cloth",  "craft",   "Heavy riveted smithing leather apron."),
            ("Crown Regalia",    "robe_mage",    "royal",   "Sovereign velvet cloak with gold brocade."),
            ("Riftstalker Mail", "armor_medium", "armor",   "Interlocking chainmail woven with aether thread."),
        ],
        "weapon": [
            ("Longsword",        "aether_blade",          "sword",   "Balanced knightly blade with fuller groove."),
            ("Greatsword",       "legendary_spire_blade", "sword",   "Two-handed runed claymore for boss raids."),
            ("Battleaxe",        "axe_heavy",             "axe",     "Crescent-forged cleaving war axe."),
            ("Arcane Staff",     "staff_crystal",         "staff",   "Crowned spell conduit channeling ley energy."),
            ("Longbow",          "bow_recurve",           "bow",     "Laminated yew bow with taut silk string."),
            ("Twin Daggers",     "dagger_pair",           "dagger",  "Swift curved blades for critical strikes."),
            ("Warhammer",        "mace_heavy",            "mace",    "Crushing paladin maul etched with wards."),
            ("Halberd",          "polearm_halberd",       "polearm", "Reach poleaxe for citadel defenders."),
            ("Kite Shield",      "shield_kite",           "shield",  "Emblazoned steel bulwark blocking heavy blows."),
            ("Spellbook Tome",   "tome_arcane",           "focus",   "Bound grimoire radiating protective runes."),
        ],
        "vehicle": [
            ("Warhorse",         "mount_horse",     "mount",   "Armored destrier trained for swift charges."),
            ("Arcane Skiff",     "skiff_aether",    "airship", "Crystal-powered hovering guild skiff."),
            ("Royal Carriage",   "carriage_guild",  "wagon",   "Gilded four-wheel coach for party travel."),
            ("Sky Griffon",      "mount_griffon",   "flying",  "Winged mountain steed for citadel patrols."),
            ("Timber Galleon",   "boat_galleon",    "boat",    "Three-masted trading vessel for coastal seas."),
            ("Armored Chariot",  "chariot_war",     "wagon",   "Spoked bronze war chariot with banner poles."),
            ("Dire Wolf",        "mount_wolf",      "mount",   "Fleet-footed northern pack mount."),
            ("Cloud Dirigible",  "airship_dirig",   "airship", "Silk-envelope merchant airship with gondolas."),
            ("Runic Glider",     "glider_rune",     "flying",  "Lightweight arcane wings for valley leaps."),
            ("River Barge",      "boat_barge",      "boat",    "Flat-bottom cargo boat for supply runs."),
        ],
    },
    "modern_racing": {
        "variants": [
            ("Matte Carbon", "#18181b", "#52525b", "matte_carbon",   "common",    0),
            ("Arctic White", "#f1f5f9", "#0f172a", "gloss_white",    "common",    1),
            ("Racing Red",   "#dc2626", "#18181b", "ferrari_lacquer","uncommon",  2),
            ("Cobalt Blue",  "#1d4ed8", "#93c5fd", "metallic_blue",  "uncommon",  3),
            ("Sunset Orange","#ea580c", "#fde047", "pearl_orange",   "rare",      4),
            ("Emerald GT",   "#059669", "#a7f3d0", "british_green",  "rare",      5),
            ("Midnight Cyan","#0e7490", "#22d3ee", "neon_clearcoat", "epic",      6),
            ("Royal Purple", "#6d28d9", "#e879f9", "chameleon_pearl","epic",      7),
            ("24K Chrome",   "#d97706", "#fef08a", "mirror_gold",    "legendary", 8),
            ("Apex Spec",    "#b91c1c", "#f8fafc", "pro_livery",     "legendary", 9),
        ],
        "prop": [
            ("Pit Garage",       "house",     "architecture", "Roll-up motorsport service bay with lift."),
            ("Start Gantry",     "arch",      "racing",       "LED countdown bridge over starting grid."),
            ("Timing Tower",     "tower",     "racing",       "Multi-story leaderboard & race control spire."),
            ("LED Streetlamp",   "lamp",      "lighting",     "Modern cantilevered highway floodlight."),
            ("Tire Barrier",     "barrel",    "safety",       "Bolted rubber impact wall for hairpin turns."),
            ("Apex Cones",       "cone",      "racing",       "High-visibility slalom & braking markers."),
            ("Tool Chest",       "chest",     "crafting",     "Rolling mechanic cabinet with torque wrenches."),
            ("Fuel Pump",        "obelisk",   "service",      "High-octane pit lane refueling station."),
            ("Sponsor Banner",   "banner",    "decor",        "Trackside vinyl racing billboard."),
            ("Boost Pad",        "pad",       "racing",       "Illuminated tarmac speed strip."),
            ("Trophy Podium",    "statue",    "decor",        "Three-tier championship winners stage."),
            ("Dyno Stand",       "table",     "crafting",     "Chassis dynamometer for engine tuning."),
            ("Coffee Kiosk",     "stall",     "commerce",     "Modern street espresso & snack booth."),
            ("Charging Pillar",  "crystal",   "service",      "Fast-charge EV hyper-station."),
            ("Concrete Jersey",  "wall",      "safety",       "Interlocking highway divider barrier."),
        ],
        "outfit": [
            ("Pro Racing Suit",   "suit_racing",   "suit",    "Fireproof FIA-style motorsport jumpsuit."),
            ("Streetwear Hoodie", "hoodie_street", "shirt",   "Relaxed heavyweight urban fleece pullover."),
            ("Moto Leather",      "jacket_moto",   "jacket",  "Armored cafe-racer motorcycle jacket."),
            ("Pit Crew Overalls", "suit_crew",     "work",    "Utility mechanic coveralls with radio clip."),
            ("Track Bomber",      "jacket_bomber", "jacket",  "Satin varsity flight jacket with patches."),
            ("Carbon Helmet Kit", "helmet_aero",   "helmet",  "Aerodynamic visor helmet with comms mic."),
            ("Denim Drift Vest",  "vest_denim",    "shirt",   "Tailored street-drift sleeveless vest."),
            ("Tech Windbreaker",  "jacket_tech",   "jacket",  "Water-resistant reflective night shell."),
            ("Paddock Polo",      "shirt_polo",    "shirt",   "Breathable team-crested paddock jersey."),
            ("Champion Tuxedo",   "suit_gala",     "formal",  "Awards-night tailored motorsport blazer."),
        ],
        "weapon": [
            ("Impact Wrench",     "tool_wrench",   "tool",    "Pneumatic pit-stop lug-nut driver."),
            ("Signal Flare",      "tool_flare",    "gadget",  "Bright safety & stunt smoke launcher."),
            ("Carbon Crowbar",    "tool_bar",      "tool",    "Lightweight forged alloy utility prybar."),
            ("Laser Speed Gun",   "tool_radar",    "gadget",  "Handheld Doppler telemetry scanner."),
            ("Tactical Baton",    "tool_baton",    "melee",   "Collapsible track-marshal security baton."),
            ("Torque Ratchet",    "tool_ratchet",  "tool",    "Precision chrome tuning wrench."),
            ("Nitro Canister",    "tool_nitro",    "boost",   "Pressurized N2O refill cylinder."),
            ("Drone Controller",  "tool_drone",    "gadget",  "FPV chase-cam broadcast handset."),
            ("Checkered Flag",    "tool_flag",     "emblem",  "Weighted fiberglass finish-line standard."),
            ("Champion Cup",      "tool_trophy",   "emblem",  "Engraved grand-prix silver chalice."),
        ],
        "vehicle": [
            ("GT Coupe",          "crimson_coupe_hero", "coupe",    "Mid-engine V10 aerodynamic grand tourer."),
            ("Hypercar RS",       "car_hyper",          "supercar", "Carbon-tub track weapon with active wing."),
            ("Drift Hatchback",   "car_hatch",          "drift",    "Turbocharged widebody touge specialist."),
            ("V8 Muscle",         "car_muscle",         "muscle",   "Supercharged straight-line classic coupe."),
            ("Superbike 1000",    "bike_super",         "moto",     "Lean-angle track motorcycle with slicks."),
            ("Rally Trophy Truck","car_truck",          "offroad",  "Long-travel desert stadium racer."),
            ("Open-Wheel Formula","car_formula",        "formula",  "Ultra-low downforce circuit single-seater."),
            ("Electric Roadster", "car_ev",             "ev",       "Instant-torque dual-motor open top."),
            ("Sport SUV",         "car_suv",            "suv",      "All-wheel-drive luxury crew hauler."),
            ("Classic Spyder",    "car_classic",        "vintage",  "Timeless 1960s grand touring convertible."),
        ],
    },
    "zen_historical": {
        "variants": [
            ("Cedar",       "#7c2d12", "#fdba74", "natural_cedar",   "common",    0),
            ("Bamboo",      "#3f6212", "#bef264", "lacquered_reed",  "common",    1),
            ("Indigo",      "#1e3a8a", "#93c5fd", "shibori_dyed",    "uncommon",  2),
            ("Sakura",      "#be185d", "#fbcfe8", "blossom_silk",    "uncommon",  3),
            ("Celadon",     "#0f766e", "#99f6e4", "glazed_jade",     "rare",      4),
            ("Vermilion",   "#b91c1c", "#fca5a5", "shrine_lacquer",  "rare",      5),
            ("Kurogane",    "#1f2937", "#d1d5db", "folded_steel",    "epic",      6),
            ("Moonmist",    "#4c1d95", "#ddd6fe", "silver_brocade",  "epic",      7),
            ("Kintsugi",    "#1c1917", "#facc15", "gold_seam_urushi","legendary", 8),
            ("Imperial",    "#991b1b", "#fde047", "dragon_silk",     "legendary", 9),
        ],
        "prop": [
            ("Torii Gate",       "arch",      "architecture", "Sacred vermilion timber entrance arch."),
            ("Pagoda Pavilion",  "tower",     "architecture", "Curved-eave multi-tiered wooden spire."),
            ("Teahouse",         "house",     "architecture", "Shoji-screen tatami sanctuary pavilion."),
            ("Stone Lantern",    "lamp",      "lighting",     "Carved granite toro garden lamp."),
            ("Koi Pond Basin",   "fountain",  "nature",       "Tranquil stone pool with rippling water."),
            ("Bonsai Pedestal",  "statue",    "nature",       "Centuries-old sculpted pine on cedar stand."),
            ("Lacquer Chest",    "chest",     "loot",         "Gold-inlaid tansu storage cabinet."),
            ("Calligraphy Desk", "table",     "crafting",     "Low rosewood desk with inkstone & brush."),
            ("Shrine Bell",      "obelisk",   "decor",        "Resonant cast-bronze temple bell frame."),
            ("Silk Banner",      "banner",    "decor",        "Vertical calligraphy cloth scroll."),
            ("Sake Cask",        "barrel",    "furniture",    "Straw-wrapped festival komodaru barrel."),
            ("Noodle Cart",      "stall",     "commerce",     "Warm lantern-lit street ramen stall."),
            ("Bamboo Screen",    "wall",      "decor",        "Woven privacy lattice for courtyard gardens."),
            ("Incense Burner",   "cauldron",  "magic",        "Bronze censer wafting sandalwood smoke."),
            ("Zen Rock Cairn",   "crystal",   "nature",       "Balanced river stones in raked gravel."),
        ],
        "outfit": [
            ("Silk Kimono",      "robe_kimono",  "robe",   "Flowing wide-sleeved ceremonial robe."),
            ("Samurai Do-Maru",  "armor_lamel",  "armor",  "Laced lacquered-plate warrior armor."),
            ("Shinobi Garb",     "armor_light",  "stealth","Quiet dark-woven night scout attire."),
            ("Monk Kesaya",      "robe_monk",    "robe",   "Simple draped temple meditation robes."),
            ("Hakama Attire",    "tunic_hakama", "shirt",  "Pleated martial artist trousers & haori."),
            ("Ronin Haori",      "cloak_haori",  "cloak",  "Weathered wandering swordsman over-coat."),
            ("Tea Master Coat",  "tunic_cloth",  "formal", "Refined silk jacket with subtle crest."),
            ("Festival Happi",   "shirt_happi",  "shirt",  "Vibrant straight-sleeved celebration coat."),
            ("Shrine Maiden",    "robe_shrine",  "robe",   "Crisp white kosode and crimson hakama."),
            ("Shogun Regalia",   "armor_lamel",  "royal",  "Horned kabuto crest and gold-laced plates."),
        ],
        "weapon": [
            ("Katana",           "blade_katana",  "sword",   "Curved folded-steel masterwork blade."),
            ("Odachi",           "blade_odachi",  "sword",   "Grand sweeping ceremonial greatsword."),
            ("Naginata",         "polearm_nagi",  "polearm", "Graceful curved-blade polearm."),
            ("Yumi Longbow",     "bow_yumi",      "bow",     "Asymmetric laminated bamboo warbow."),
            ("Wakizashi",        "blade_waki",    "dagger",  "Companion short sword for close duels."),
            ("Bo Staff",         "staff_bo",      "staff",   "Seasoned oak quarterstaff of balance."),
            ("Iron War Fan",     "fan_tessen",    "focus",   "Folding steel-ribbed tactician fan."),
            ("Kusarigama",       "sickle_chain",  "exotic",  "Weighted chain and forged sickle."),
            ("Kanabo Club",      "mace_kanabo",   "mace",    "Iron-studded heavy hardwood war club."),
            ("Bamboo Flute",     "focus_flute",   "focus",   "Shakuhachi resonant wind-arts instrument."),
        ],
        "vehicle": [
            ("Cedar River Skiff","boat_skiff",    "boat",    "Graceful hand-polled lacquered riverboat."),
            ("Paper-Lantern Barge","boat_barge",  "boat",    "Festival pleasure boat glowing at dusk."),
            ("Silk Palanquin",   "carriage_pala", "wagon",   "Ornate curtained sanctuary sedan chair."),
            ("Bamboo Rickshaw",  "cart_rickshaw", "wagon",   "Swift two-wheeled courtyard carriage."),
            ("Mountain Horse",   "mount_horse",   "mount",   "Sure-footed highland samurai steed."),
            ("Crane Glider",     "glider_crane",  "flying",  "Silk-and-bamboo origami valley glider."),
            ("Merchant Sampan",  "boat_sampan",   "boat",    "Canopied coastal trade vessel."),
            ("White Fox Spirit", "mount_fox",     "mount",   "Swift mystical shrine guardian mount."),
            ("Teak Carriage",    "carriage_ox",   "wagon",   "Lacquered nobleman road coach."),
            ("Cloud Junk",       "boat_junk",     "boat",    "Battened-sail open-sea explorer ship."),
        ],
    },
    "cyberpunk_scifi": {
        "variants": [
            ("Chrome Grid",  "#334155", "#38bdf8", "brushed_alloy",  "common",    0),
            ("Synth Lime",   "#15803d", "#a3e635", "polymer_matte",  "common",    1),
            ("Neon Magenta", "#a21caf", "#f472b6", "holo_acrylic",   "uncommon",  2),
            ("Plasma Cyan",  "#0369a1", "#22d3ee", "fiber_carbon",   "uncommon",  3),
            ("Solar Amber",  "#b45309", "#fbbf24", "ceramic_titan",  "rare",      4),
            ("Void Stealth", "#09090b", "#6366f1", "radar_absorber", "rare",      5),
            ("Quantum Teal", "#0f766e", "#2dd4bf", "nanoweave",      "epic",      6),
            ("Crimson Core", "#991b1b", "#fb7185", "reactor_plate",  "epic",      7),
            ("Hyper Nova",   "#4338ca", "#f0abfc", "hardlight_mesh", "legendary", 8),
            ("Singularity",  "#020617", "#38f8dc", "zero_point",     "legendary", 9),
        ],
        "prop": [
            ("Holo Billboard",   "banner",    "decor",        "Floating translucent neon megacorp display."),
            ("Cyber Spire",      "tower",     "architecture", "Brutalist alloy communications tower."),
            ("Hab Pod",          "house",     "architecture", "Modular neon-trimmed micro-apartment."),
            ("Laser Archway",    "arch",      "architecture", "Security scanner gate with cyan scanbeams."),
            ("Neon Streetlight", "lamp",      "lighting",     "Holographic rain-slick boulevard lamp."),
            ("Data Terminal",    "obelisk",   "crafting",     "Netrunner deck terminal with live streams."),
            ("Loot Supply Pod",  "chest",     "loot",         "Orbital drop-crate with biometric lock."),
            ("Cyber Workbench",  "table",     "crafting",     "Augmentation lab table with robotic arms."),
            ("Power Conduit",    "crystal",   "magic",        "Pulsing fusion core energy pylon."),
            ("Vending Kiosk",    "stall",     "commerce",     "24/7 synthetic synth-noodle & stim machine."),
            ("Cryo Canister",    "barrel",    "furniture",    "Pressurized liquid-nitrogen coolant drum."),
            ("Holo Fountain",    "fountain",  "decor",        "Zero-gravity glowing plasma sculpture."),
            ("Android Statue",   "statue",    "decor",        "Chrome cybernetic guardian monument."),
            ("Energy Barrier",   "wall",      "safety",       "Hardlight tactical perimeter shield."),
            ("Med-Bay Station",  "cauldron",  "consumable",   "Automated nano-repair healing kiosk."),
        ],
        "outfit": [
            ("Netrunner Trench", "coat_cyber",   "cloak",   "High-collar circuit-lined synthetic trenchcoat."),
            ("Exo-Armor Mk.IV",  "armor_exo",    "armor",   "Servo-assisted titanium combat exosuit."),
            ("Synth Streetwear", "hoodie_neon",  "shirt",   "LED-piped reflective megacity techwear."),
            ("Holo Visor Rig",   "helmet_visor", "helmet",  "HUD-integrated augmented reality headset."),
            ("Orbital Pilot",    "suit_pilot",   "suit",    "Pressurized zero-G flight harness."),
            ("Chrome Jacket",    "jacket_chrome","jacket",  "Iridescent liquid-metal biker shell."),
            ("Stealth Bodysuit", "suit_stealth", "stealth", "Optical-camo active polymer weave."),
            ("Corp Executive",   "suit_corp",    "formal",  "Ballistic-lined sharp syndicate blazer."),
            ("Bounty Harness",   "armor_medium", "armor",   "Modular magnetic weapon-sling vest."),
            ("Starlight Synth",  "armor_exo",    "royal",   "Hardlight-winged sovereign cyber-regalia."),
        ],
        "weapon": [
            ("Plasma Katana",    "blade_plasma",  "sword",   "Superheated mono-molecular energy blade."),
            ("Rail Pistol",      "gun_rail",      "ranged",  "Electromagnetic hyper-velocity sidearm."),
            ("Pulse Rifle",      "gun_pulse",     "ranged",  "Burst-fire plasma carbine with smart optic."),
            ("Cyber Gauntlets",  "melee_fists",   "melee",   "Hydraulic shock-knuckle power fists."),
            ("EMP Staff",        "staff_emp",     "staff",   "Arc-discharge polearm disabling drones."),
            ("Hardlight Shield", "shield_holo",   "shield",  "Deployable hexagonal plasma bulwark."),
            ("Mono-Wire Whip",   "exotic_wire",   "exotic",  "Glowing thermal filament lash."),
            ("Smart Bow",        "bow_cyber",     "bow",     "Compound carbon bow with target-lock bolts."),
            ("Holo-Deck Rig",    "focus_deck",    "focus",   "Wrist-mounted quickhack breach console."),
            ("Ion Claymore",     "blade_ion",     "sword",   "Heavy twin-core reactor greatsword."),
        ],
        "vehicle": [
            ("Neon Hoverbike",   "bike_hover",    "moto",    "Repulsor-lift street interceptor bike."),
            ("Cyber Spinner",    "car_spinner",   "flying",  "VTOL megacity aerial patrol cruiser."),
            ("Maglev Coupe",     "car_maglev",    "coupe",   "Frictionless electric hyper-coupe."),
            ("Recon Mech",       "mech_walker",   "mech",    "Bipedal agile urban scout strider."),
            ("Orbital Drop-Pod", "ship_pod",      "airship", "Thruster-assisted rapid insertion shuttle."),
            ("Armored APC",      "car_apc",       "truck",   "Six-wheel riot-grade tactical transport."),
            ("Jet Skimmer",      "skiff_jet",     "boat",    "Hydrofoil neon harbor pursuit craft."),
            ("Gravity Board",    "glider_hover",  "flying",  "Magnetic street-surfing hoverboard."),
            ("Cargo Hauler",     "ship_hauler",   "airship", "Heavy twin-turbine industrial freighter."),
            ("Interceptor Jet",  "ship_jet",      "flying",  "Delta-wing stratospheric starfighter."),
        ],
    },
}

_UNIVERSAL_ITEMS: list[tuple[str, str, str, str, str, str, str, str]] = [
    ("univ_campfire",      "Traveler Campfire",     "prop",    "lighting", "fire_pit",    "#f97316", "#fde047", "Warm gathering fire usable in any biome."),
    ("univ_signpost",      "Wayfinder Signpost",    "prop",    "decor",    "signpost",    "#78350f", "#d6d3d1", "Customizable directional wood & brass post."),
    ("univ_lantern_post",  "Guiding Lantern Post",  "prop",    "lighting", "lamp",        "#334155", "#fef08a", "Reliable beacon marking player bases."),
    ("univ_supply_crate",  "Standard Supply Crate", "prop",    "loot",     "chest",       "#92400e", "#cbd5e1", "Sturdy storage crate for shared resources."),
    ("univ_stone_bench",   "Courtyard Bench",       "prop",    "furniture","bench",       "#64748b", "#94a3b8", "Restful seating for social plazas."),
    ("univ_party_banner",  "Squad Rally Flag",      "prop",    "decor",    "banner",      "#0d9488", "#fef08a", "Marks a cooperative party meeting spot."),
    ("univ_outfit_explorer","Explorer Tunic",       "outfit",  "shirt",    "tunic_cloth", "#0f766e", "#e2e8f0", "Versatile all-world traveler attire."),
    ("univ_outfit_scout",  "Wayfarer Jacket",       "outfit",  "jacket",   "jacket_tech", "#334155", "#38bdf8", "Lightweight jacket fit for any frontier."),
    ("univ_outfit_artisan","Creator Apron",         "outfit",  "craft",    "tunic_cloth", "#7c2d12", "#f59e0b", "Workshop attire for world builders."),
    ("univ_outfit_casual", "Commons Attire",        "outfit",  "shirt",    "tunic_cloth", "#475569", "#f8fafc", "Clean everyday casual outfit."),
    ("univ_outfit_festival","Starlight Cloak",      "outfit",  "cloak",    "cloak_haori", "#4338ca", "#fde047", "Celebratory mantle unlocked for community events."),
    ("univ_outfit_classic","Classic Vanguard",      "outfit",  "armor",    "armor_light", "#1e293b", "#2dd4bf", "Timeless CereWorld pioneer ensemble."),
    ("univ_weapon_torch",  "Explorer Torch",        "weapon",  "tool",     "tool_torch",  "#78350f", "#f97316", "Illuminates dark caves and night arenas."),
    ("univ_weapon_pickaxe","Surveyor Pickaxe",      "weapon",  "tool",     "tool_pick",   "#64748b", "#94a3b8", "Harvests stone, ore, and crystals anywhere."),
    ("univ_weapon_compass","Aether Compass",        "weapon",  "focus",    "focus_comp",  "#d97706", "#2dd4bf", "Points toward quests and party members."),
    ("univ_weapon_hammer", "Builder Mallet",        "weapon",  "tool",     "tool_hammer", "#475569", "#eab308", "Places and repairs structures cleanly."),
    ("univ_weapon_spyglass","Horizon Spyglass",     "weapon",  "gadget",   "tool_glass",  "#b45309", "#7dd3fc", "Brass telescope for scouting distant zones."),
    ("univ_weapon_flare",  "Party Signal Horn",     "weapon",  "gadget",   "tool_horn",   "#0f766e", "#fde047", "Calls nearby allies to your location."),
    ("univ_vehicle_glider","Pocket Paraglider",     "vehicle", "flying",   "glider_rune", "#0ea5e9", "#f8fafc", "Foldable wing for safe descents anywhere."),
    ("univ_vehicle_raft",  "Timber Raft",           "vehicle", "boat",     "boat_skiff",  "#92400e", "#d6d3d1", "Simple lashed raft for crossing water moats."),
    ("univ_vehicle_board", "Trail Longboard",       "vehicle", "skate",    "glider_hover","#ea580c", "#18181b", "Quick personal cruiser for plaza traversal."),
    ("univ_vehicle_cart",  "Hand Supply Cart",      "vehicle", "wagon",    "cart_rickshaw","#78350f","#cbd5e1", "Carries trade goods between districts."),
    ("univ_vehicle_balloon","Scout Balloon",        "vehicle", "airship",  "airship_dirig","#e11d48","#fde047", "Slow scenic observation hot-air balloon."),
    ("univ_vehicle_kayak", "Explorer Kayak",        "vehicle", "boat",     "boat_skiff",  "#14b8a6", "#f8fafc", "Agile one-person watercraft."),
]


def _build_builtin_catalog() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    items: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}

    rarity_mult = {"common": 1.0, "uncommon": 1.25, "rare": 1.55, "epic": 1.9, "legendary": 2.4}
    vfx_by_rarity = {
        "common": "none",
        "uncommon": "subtle_sheen",
        "rare": "elemental_glint",
        "epic": "radiant_aura",
        "legendary": "mythic_trail",
    }

    for theme_id, bp in _THEME_BLUEPRINTS.items():
        variants = bp["variants"]
        for cat in VALID_CATEGORIES:
            archetypes = bp[cat]
            for a_idx, (arch_name, mesh_key, sub_type, desc) in enumerate(archetypes):
                for v_idx, (v_name, p_hex, a_hex, mat_style, rarity, tier) in enumerate(variants):
                    slug_a = re.sub(r"[^a-z0-9]+", "_", arch_name.lower()).strip("_")
                    slug_v = re.sub(r"[^a-z0-9]+", "_", v_name.lower()).strip("_")
                    item_id = f"{theme_id[:3]}_{cat[:3]}_{slug_v}_{slug_a}"
                    mult = rarity_mult[rarity]
                    stats = {
                        "atk": int(round((12 + a_idx * 2 + tier * 4) * mult)) if cat == "weapon" else int(round((2 + tier) * mult)),
                        "defense": int(round((10 + a_idx * 2 + tier * 4) * mult)) if cat == "outfit" else int(round((3 + tier) * mult)),
                        "speed": int(round((45 + a_idx * 4 + tier * 6) * mult)) if cat == "vehicle" else int(round(10 + tier)),
                        "price_gold": int(round((35 + a_idx * 12 + tier * 28) * mult)),
                    }
                    rec: dict[str, Any] = {
                        "item_id": item_id,
                        "name": f"{v_name} {arch_name}",
                        "theme": theme_id,
                        "category": cat,
                        "sub_type": sub_type,
                        "archetype_mesh": mesh_key,
                        "primary_hex": p_hex,
                        "accent_hex": a_hex,
                        "material_style": mat_style,
                        "rarity": rarity,
                        "stats": stats,
                        "vfx_preset": vfx_by_rarity[rarity],
                        "lore": f"{v_name}-crafted {arch_name.lower()} ({mat_style.replace('_', ' ')}). {desc}",
                        "creator_id": "cereworld_core",
                        "is_custom": False,
                    }
                    rec["merkle_id"] = _merkle_id(rec)
                    items.append(rec)
                    by_id[item_id] = rec

    for item_id, name, cat, sub_type, mesh_key, p_hex, a_hex, desc in _UNIVERSAL_ITEMS:
        rec = {
            "item_id": item_id,
            "name": name,
            "theme": "universal",
            "category": cat,
            "sub_type": sub_type,
            "archetype_mesh": mesh_key,
            "primary_hex": p_hex,
            "accent_hex": a_hex,
            "material_style": "universal_standard",
            "rarity": "uncommon",
            "stats": {"atk": 8, "defense": 8, "speed": 20, "price_gold": 40},
            "vfx_preset": "subtle_sheen",
            "lore": desc,
            "creator_id": "cereworld_core",
            "is_custom": False,
        }
        rec["merkle_id"] = _merkle_id(rec)
        items.append(rec)
        by_id[item_id] = rec

    return items, by_id


BUILTIN_ITEMS, BUILTIN_BY_ID = _build_builtin_catalog()


# ---------------------------------------------------------------------------
# Stateful Multi-Tenant Theme Policy & Creator Custom-Item Store
# ---------------------------------------------------------------------------

class ThemeCatalogStore:
    """Manages per-world owner theme policies & custom creator-minted items."""

    def __init__(self, state_dir: Path = DEFAULT_STATE_DIR) -> None:
        self.state_dir = assert_safe_path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.policy_file = assert_safe_path(self.state_dir / "catalog_policies.json")
        self.custom_file = assert_safe_path(self.state_dir / "custom_items.json")
        self.policies: dict[str, dict[str, Any]] = self._load_policies()
        self.custom_items: dict[str, list[dict[str, Any]]] = self._load_custom_items()

    def _load_policies(self) -> dict[str, dict[str, Any]]:
        base = copy.deepcopy(DEFAULT_WORLD_POLICIES)
        if self.policy_file.exists():
            try:
                saved = json.loads(self.policy_file.read_text(encoding="utf-8"))
                if isinstance(saved, dict):
                    base.update(saved)
            except Exception:
                pass
        return base

    def _save_policies(self) -> None:
        self.policy_file.write_text(json.dumps(self.policies, indent=2, sort_keys=True), encoding="utf-8")

    def _load_custom_items(self) -> dict[str, list[dict[str, Any]]]:
        if self.custom_file.exists():
            try:
                saved = json.loads(self.custom_file.read_text(encoding="utf-8"))
                if isinstance(saved, dict):
                    return saved
            except Exception:
                pass
        return {}

    def _save_custom_items(self) -> None:
        self.custom_file.write_text(json.dumps(self.custom_items, indent=2, sort_keys=True), encoding="utf-8")

    def get_world_policy(self, world_id: str) -> dict[str, Any]:
        wid = str(world_id or "aethergate_frontier").strip() or "aethergate_frontier"
        if wid in self.policies:
            return copy.deepcopy(self.policies[wid])
        return {
            "primary_theme": "high_fantasy",
            "allowed_themes": ["high_fantasy", "universal"],
            "allowed_categories": list(VALID_CATEGORIES),
            "blocked_item_ids": [],
            "allow_custom_creator_items": True,
        }

    def update_world_policy(
        self,
        world_id: str,
        patch: dict[str, Any],
        *,
        actor_role: str = "owner",
    ) -> dict[str, Any]:
        role = str(actor_role or "member").strip().lower()
        if role not in OWNER_POLICY_ROLES:
            return {"ok": False, "status": 403, "error": "owner_or_admin_required"}
        assert_safe_text(json.dumps(patch, sort_keys=True))
        cur = self.get_world_policy(world_id)
        if "primary_theme" in patch:
            pt = str(patch["primary_theme"]).strip().lower()
            if pt not in THEME_META:
                return {"ok": False, "status": 400, "error": f"unknown_theme:{pt}"}
            cur["primary_theme"] = pt
            if "allowed_themes" not in patch:
                cur["allowed_themes"] = sorted(list({pt, "universal"}))
        if "allowed_themes" in patch:
            raw_at = patch["allowed_themes"]
            if isinstance(raw_at, list):
                if "sandbox_all" in raw_at:
                    cur["allowed_themes"] = list(THEME_META.keys())
                else:
                    clean = [str(t).strip().lower() for t in raw_at if str(t).strip().lower() in THEME_META]
                    if not clean:
                        return {"ok": False, "status": 400, "error": "empty_allowed_themes"}
                    cur["allowed_themes"] = list(dict.fromkeys(clean))
        if "allowed_categories" in patch and isinstance(patch["allowed_categories"], list):
            clean_c = [str(c).strip().lower() for c in patch["allowed_categories"] if str(c).strip().lower() in VALID_CATEGORIES]
            if clean_c:
                cur["allowed_categories"] = list(dict.fromkeys(clean_c))
        if "blocked_item_ids" in patch and isinstance(patch["blocked_item_ids"], list):
            cur["blocked_item_ids"] = [str(x).strip() for x in patch["blocked_item_ids"] if str(x).strip()][:200]
        if "allow_custom_creator_items" in patch:
            cur["allow_custom_creator_items"] = bool(patch["allow_custom_creator_items"])
        wid = str(world_id or "aethergate_frontier").strip() or "aethergate_frontier"
        self.policies[wid] = cur
        self._save_policies()
        return {"ok": True, "status": 200, "world_id": wid, "catalog_policy": cur}

    def list_themes(self) -> dict[str, Any]:
        counts: dict[str, dict[str, int]] = {t: {c: 0 for c in VALID_CATEGORIES} for t in THEME_META}
        for it in BUILTIN_ITEMS:
            counts[it["theme"]][it["category"]] += 1
        themes = []
        for tid, meta in THEME_META.items():
            cdict = counts[tid]
            themes.append({
                **meta,
                "counts": cdict,
                "total_items": sum(cdict.values()),
            })
        return {
            "schema": SCHEMA,
            "ok": True,
            "total_builtin_items": len(BUILTIN_ITEMS),
            "themes": themes,
        }

    def _all_items_for_world(self, world_id: str) -> list[dict[str, Any]]:
        pol = self.get_world_policy(world_id)
        allowed_t = set(pol.get("allowed_themes", []))
        allowed_c = set(pol.get("allowed_categories", VALID_CATEGORIES))
        blocked = set(pol.get("blocked_item_ids", []))
        out = [
            it for it in BUILTIN_ITEMS
            if it["theme"] in allowed_t and it["category"] in allowed_c and it["item_id"] not in blocked
        ]
        if pol.get("allow_custom_creator_items", True):
            for cit in self.custom_items.get(world_id, []):
                if cit["category"] in allowed_c and cit["item_id"] not in blocked:
                    out.append(cit)
        return out

    def query_items(
        self,
        *,
        world_id: str = "aethergate_frontier",
        theme: str = "",
        category: str = "",
        rarity: str = "",
        q: str = "",
        limit: int = 60,
        offset: int = 0,
    ) -> dict[str, Any]:
        pol = self.get_world_policy(world_id)
        pool = self._all_items_for_world(world_id)
        th = str(theme or "").strip().lower()
        cat = str(category or "").strip().lower()
        rar = str(rarity or "").strip().lower()
        ql = str(q or "").strip().lower()
        if th:
            pool = [it for it in pool if it["theme"] == th]
        if cat:
            pool = [it for it in pool if it["category"] == cat]
        if rar:
            pool = [it for it in pool if it["rarity"] == rar]
        if ql:
            pool = [
                it for it in pool
                if ql in it["name"].lower() or ql in it["sub_type"].lower() or ql in it["lore"].lower()
            ]
        cat_counts = {c: 0 for c in VALID_CATEGORIES}
        for it in pool:
            if it["category"] in cat_counts:
                cat_counts[it["category"]] += 1
        off = max(0, int(offset))
        lim = max(1, min(500, int(limit)))
        return {
            "schema": SCHEMA,
            "ok": True,
            "world_id": world_id,
            "catalog_policy": pol,
            "total_matching": len(pool),
            "category_counts": cat_counts,
            "offset": off,
            "limit": lim,
            "items": pool[off : off + lim],
        }

    def validate_item_for_world(self, world_id: str, item_id: str) -> dict[str, Any]:
        pol = self.get_world_policy(world_id)
        iid = str(item_id or "").strip()
        item = BUILTIN_BY_ID.get(iid)
        if item is None:
            for cit in self.custom_items.get(world_id, []):
                if cit["item_id"] == iid:
                    item = cit
                    break
        if item is None:
            return {"ok": False, "status": 404, "error": "item_not_found", "item_id": iid}
        if iid in set(pol.get("blocked_item_ids", [])):
            return {"ok": False, "status": 403, "error": "item_blocked_by_owner", "item_id": iid}
        if item["category"] not in set(pol.get("allowed_categories", VALID_CATEGORIES)):
            return {"ok": False, "status": 403, "error": "category_restricted", "item_id": iid}
        if item.get("is_custom"):
            if not pol.get("allow_custom_creator_items", True):
                return {"ok": False, "status": 403, "error": "custom_items_disabled", "item_id": iid}
        elif item["theme"] not in set(pol.get("allowed_themes", [])):
            return {
                "ok": False,
                "status": 403,
                "error": "theme_restricted",
                "reason": f"Item theme {item['theme']!r} is not allowed in world {world_id!r} (allowed: {pol['allowed_themes']})",
                "item_id": iid,
                "item_theme": item["theme"],
                "allowed_themes": pol["allowed_themes"],
            }
        return {"ok": True, "status": 200, "world_id": world_id, "item": item}

    def create_custom_item(
        self,
        world_id: str,
        spec: dict[str, Any],
        *,
        actor_id: str = "@cklaus",
        actor_role: str = "owner",
    ) -> dict[str, Any]:
        role = str(actor_role or "member").strip().lower()
        if role not in CREATOR_ITEM_ROLES:
            return {"ok": False, "status": 403, "error": "creator_role_required"}
        assert_safe_text(json.dumps(spec, sort_keys=True))
        pol = self.get_world_policy(world_id)
        if not pol.get("allow_custom_creator_items", True):
            return {"ok": False, "status": 403, "error": "custom_items_disabled_for_world"}

        raw_name = str(spec.get("name") or "").strip()[:64]
        if len(raw_name) < 2:
            return {"ok": False, "status": 400, "error": "name_too_short"}
        safe_name = html.escape(raw_name, quote=True)
        cat = str(spec.get("category") or "prop").strip().lower()
        if cat not in VALID_CATEGORIES:
            return {"ok": False, "status": 400, "error": f"invalid_category:{cat}"}
        rarity = str(spec.get("rarity") or "rare").strip().lower()
        if rarity not in VALID_RARITIES:
            rarity = "rare"
        theme = str(spec.get("theme") or pol["primary_theme"]).strip().lower()
        if theme not in THEME_META:
            theme = pol["primary_theme"]

        hex_re = re.compile(r"^#[0-9a-fA-F]{6}$")
        p_hex = str(spec.get("primary_hex") or "#2dd4bf").strip()
        a_hex = str(spec.get("accent_hex") or "#fde047").strip()
        if not hex_re.match(p_hex):
            p_hex = "#2dd4bf"
        if not hex_re.match(a_hex):
            a_hex = "#fde047"

        sub_type = re.sub(r"[^a-z0-9_]+", "_", str(spec.get("sub_type") or cat).lower()).strip("_") or cat
        archetype_mesh = re.sub(r"[^a-z0-9_]+", "_", str(spec.get("archetype_mesh") or "crystal").lower()).strip("_") or "crystal"
        lore = html.escape(str(spec.get("lore") or f"Custom {theme.replace('_', ' ')} creation.").strip()[:220], quote=True)
        safe_actor = html.escape(str(actor_id or "@creator").strip()[:40], quote=True)

        slug = re.sub(r"[^a-z0-9]+", "_", raw_name.lower()).strip("_")[:28] or "item"
        wid = str(world_id or "aethergate_frontier").strip() or "aethergate_frontier"
        wid_slug = re.sub(r"[^a-z0-9]+", "_", wid.lower()).strip("_")[:16]
        nonce = hashlib.sha256(f"{wid}:{raw_name}:{time.time_ns()}".encode("utf-8")).hexdigest()[:6]
        item_id = f"custom_{wid_slug}_{slug}_{nonce}"

        rec = {
            "item_id": item_id,
            "name": safe_name,
            "theme": theme,
            "category": cat,
            "sub_type": sub_type,
            "archetype_mesh": archetype_mesh,
            "primary_hex": p_hex,
            "accent_hex": a_hex,
            "material_style": "creator_custom",
            "rarity": rarity,
            "stats": {
                "atk": max(0, min(500, int(spec.get("atk", 25)))),
                "defense": max(0, min(500, int(spec.get("defense", 20)))),
                "speed": max(0, min(500, int(spec.get("speed", 30)))),
                "price_gold": max(1, min(100000, int(spec.get("price_gold", 150)))),
            },
            "vfx_preset": str(spec.get("vfx_preset") or "elemental_glint")[:32],
            "lore": lore,
            "creator_id": safe_actor,
            "world_id": wid,
            "is_custom": True,
        }
        rec["merkle_id"] = _merkle_id(rec)
        self.custom_items.setdefault(wid, []).append(rec)
        self._save_custom_items()
        return {"ok": True, "status": 200, "world_id": wid, "item": rec}


_SINGLETON: ThemeCatalogStore | None = None


def get_theme_catalog_store() -> ThemeCatalogStore:
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = ThemeCatalogStore()
    return _SINGLETON


# ---------------------------------------------------------------------------
# Hard Self-Test (WrongAcc == 0)
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    # 1. Safety guard: GPU-1 & frozen baseline refusal
    gpu1_ok = base_ok = False
    try:
        assert_safe_text("spawn on cuda:1 cere-t4")
    except CatalogSafetyError:
        gpu1_ok = True
    try:
        assert_safe_path(Path("/var/lib/axon-forge/telemetry/trainbench_baseline.json"))
    except CatalogSafetyError:
        base_ok = True
    checks["gpu1_and_baseline_refused"] = gpu1_ok and base_ok
    if not checks["gpu1_and_baseline_refused"]:
        wrong_acc += 1

    # 2. Catalog volume: >= 450 items per theme (150 props, 100 outfits, 100 weapons, 100 vehicles) & unique IDs
    with tempfile.TemporaryDirectory(prefix="cere_theme_cat_") as td:
        st = ThemeCatalogStore(Path(td))
        th_rep = st.list_themes()
        per_th = {t["theme_id"]: t for t in th_rep["themes"]}
        vol_ok = (
            len(BUILTIN_ITEMS) == len(BUILTIN_BY_ID)
            and len(BUILTIN_ITEMS) >= 1800
            and all(
                per_th[t]["counts"]["prop"] == 150
                and per_th[t]["counts"]["outfit"] == 100
                and per_th[t]["counts"]["weapon"] == 100
                and per_th[t]["counts"]["vehicle"] == 100
                for t in ("high_fantasy", "modern_racing", "zen_historical", "cyberpunk_scifi")
            )
        )
        checks["catalog_1800_plus_450_per_theme_unique"] = vol_ok
        if not vol_ok:
            wrong_acc += 1

        # 3. Strict theme gating: modern GT Coupe MUST be 403 in high_fantasy, 200 in modern_racing
        modern_car = next(it["item_id"] for it in BUILTIN_ITEMS if it["theme"] == "modern_racing" and it["category"] == "vehicle")
        fantasy_sword = next(it["item_id"] for it in BUILTIN_ITEMS if it["theme"] == "high_fantasy" and it["category"] == "weapon")
        r_blocked = st.validate_item_for_world("aethergate_frontier", modern_car)
        r_allowed_f = st.validate_item_for_world("aethergate_frontier", fantasy_sword)
        r_allowed_m = st.validate_item_for_world("sunset_speedway", modern_car)
        r_blocked_s = st.validate_item_for_world("sunset_speedway", fantasy_sword)
        checks["theme_gating_enforced_strictly"] = (
            (not r_blocked["ok"]) and r_blocked["status"] == 403 and r_blocked["error"] == "theme_restricted"
            and r_allowed_f["ok"] and r_allowed_m["ok"]
            and (not r_blocked_s["ok"]) and r_blocked_s["status"] == 403
        )
        if not checks["theme_gating_enforced_strictly"]:
            wrong_acc += 1

        # 4. World Owner RBAC policy toggle + reload persistence
        r_member_deny = st.update_world_policy("aethergate_frontier", {"allowed_themes": ["high_fantasy", "modern_racing"]}, actor_role="member")
        r_owner_ok = st.update_world_policy("aethergate_frontier", {"allowed_themes": ["high_fantasy", "modern_racing", "universal"]}, actor_role="owner")
        st2 = ThemeCatalogStore(Path(td))
        r_now_ok = st2.validate_item_for_world("aethergate_frontier", modern_car)
        checks["owner_policy_rbac_and_persistence_ok"] = (
            (not r_member_deny["ok"]) and r_member_deny["status"] == 403
            and r_owner_ok["ok"] and r_now_ok["ok"]
        )
        if not checks["owner_policy_rbac_and_persistence_ok"]:
            wrong_acc += 1

        # 5. Creator Custom Item Workshop (RBAC + XSS escaping + reload persistence + world scoping)
        c_deny = st2.create_custom_item("aethergate_frontier", {"name": "Hack Blade", "category": "weapon"}, actor_role="member")
        c_ok = st2.create_custom_item(
            "aethergate_frontier",
            {"name": "<script>Starforge</script> Blade", "category": "weapon", "rarity": "legendary", "primary_hex": "#2dd4bf", "atk": 95},
            actor_id="@cklaus",
            actor_role="contributor",
        )
        st3 = ThemeCatalogStore(Path(td))
        cid = c_ok["item"]["item_id"] if c_ok.get("ok") else ""
        q_hit = st3.query_items(world_id="aethergate_frontier", q="Starforge")
        q_other = st3.validate_item_for_world("zen_sanctuary", cid)
        checks["creator_workshop_rbac_xss_and_scoping_ok"] = (
            (not c_deny["ok"]) and c_deny["status"] == 403
            and c_ok["ok"]
            and "<script>" not in c_ok["item"]["name"]
            and q_hit["total_matching"] >= 1
            and (not q_other["ok"]) and q_other["status"] == 404
        )
        if not checks["creator_workshop_rbac_xss_and_scoping_ok"]:
            wrong_acc += 1

    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "total_builtin_items": len(BUILTIN_ITEMS),
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Theme-Gated Multi-Genre Catalog Engine")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.summary:
        print(json.dumps(get_theme_catalog_store().list_themes(), indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
