#!/usr/bin/env python3
"""Blockbuster Player Avatar Creator — World-Scoped Assets, World-Creator Pet Policy & SQLite Persistence."""
from __future__ import annotations

import base64
import copy
import hashlib
import json
import random
import re
import sqlite3
from pathlib import Path
from typing import Any

DEFAULT_DB = Path("/var/lib/axon-forge/telemetry/cereworld_player_avatars.sqlite3")
MAX_SLOTS = 8
_HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
VALID_PET_POLICIES = ("starter_in_creator", "earn_in_world", "hybrid", "disabled")
VALID_LIKENESS_MODES = ("world_matched", "photoreal", "stylized")
MAX_PHOTO_BYTES = 4 * 1024 * 1024  # 4 MiB hard upload limit


def _sl(key: str, label: str, lo: float, hi: float, default: float, step: float = 1.0, kind: str = "float") -> dict[str, Any]:
    return {"key": key, "label": label, "min": lo, "max": hi, "default": default, "step": step, "kind": kind}


BODY_SLIDERS = [
    _sl("body_type", "Body Type", 0, 4, 2, 1, "int"),
    _sl("height_cm", "Height (cm)", 150, 205, 175),
    _sl("muscle_mass", "Muscle Mass", 0, 100, 40),
    _sl("shoulder_width", "Shoulder Width", 0, 100, 50),
    _sl("posture", "Posture", 0, 100, 55),
    _sl("age_years", "Age (years)", 18, 75, 28, 1, "int"),
    _sl("skin_melanin", "Skin Melanin", 0, 100, 35),
    _sl("skin_undertone", "Skin Undertone", 0, 100, 50),
]

FACIAL_SLIDERS = [
    _sl("jaw_width", "Jaw Width", 0, 100, 50),
    _sl("chin_prominence", "Chin Prominence", 0, 100, 50),
    _sl("cheekbone_height", "Cheekbone Height", 0, 100, 50),
    _sl("nose_bridge", "Nose Bridge", 0, 100, 50),
    _sl("nose_width", "Nose Width", 0, 100, 50),
    _sl("brow_ridge", "Brow Ridge", 0, 100, 50),
    _sl("eye_size", "Eye Size", 0, 100, 50),
    _sl("eye_tilt", "Eye Tilt", -100, 100, 0),
    _sl("lip_fullness", "Lip Fullness", 0, 100, 50),
    _sl("freckles_density", "Freckles Density", 0, 100, 10),
    _sl("scars_tattoos", "Scars / Tattoos", 0, 100, 0),
]

EYE_COLORS = ["amber", "blue", "brown", "crimson", "emerald", "gray", "gold", "green", "heterochromia", "hazel", "violet", "silver"]
HAIRSTYLES = ["buzz_cut", "long_flow", "twin_braids", "mohawk", "afro", "ponytail", "bob_cut", "shaggy", "bald", "dreadlocks", "top_knot", "curly", "straight", "wavy", "undercut", "spiked"]
FACIAL_HAIR = ["clean_shaven", "stubble", "full_beard", "goatee", "mustache", "handlebar", "braided_beard", "sideburns"]
HAIR_COLORS = ["black", "dark_brown", "brown", "auburn", "blonde", "platinum", "ginger", "red", "silver", "white", "blue", "purple"]

# 24 Wardrobes = 16 classic genres + 8 signature CereWorld world-authentic hero wardrobes
WARDROBES = [
    "aqueduct_warden_cloak",
    "rain_detective_trench",
    "crypt_delver_coat",
    "founder_bomber_jacket",
    "racing_firesuit",
    "kyoto_kimono_hakama",
    "culinary_chef_tunic",
    "salon_silk_haori",
    "knight_plate",
    "mage_robes",
    "rogue_leather",
    "paladin_armor",
    "scout_field",
    "cyber_suit",
    "samurai",
    "viking_fur",
    "desert_robe",
    "steampunk",
    "neon_streetwear",
    "royal_gown",
    "gladiator",
    "pirate",
    "wizard_hat_robe",
    "mech_suit",
]

WEATHER_LAYERS = ["winter_cloak", "rain_gear", "festival_attire"]
HEADGEAR = ["none", "helm", "hood", "crown", "cap", "circlet", "horned_helm", "beret"]
EYEWEAR = ["none", "glasses", "sunglasses", "goggles", "monocle"]
BACKPACKS = ["none", "leather_pack", "tech_pack", "arcane_satchel", "mountain_pack"]
FOOTWEAR = [
    "leather_boots",
    "armored_greaves",
    "cyber_sneakers",
    "racing_boots",
    "geta_sandals",
    "tabi_slippers",
    "chef_clogs",
    "crypt_waders",
    "founder_loafers",
    "alpine_climbers",
]
HAND_PROPS = [
    "none",
    "forge_hammer",
    "holo_scanner",
    "crypt_lantern",
    "founder_tablet",
    "racing_helmet_carry",
    "wooden_bell_striker",
    "copper_chef_ladle",
    "go_stone_pouch",
    "katana_bokken",
]
FABRIC_FINISHES = ["matte", "gloss", "leather", "velvet", "metallic", "iridescent", "rough", "silk"]

VOICES = [
    {"id": "heroic_baron", "label": "Heroic Baron", "pitch": 0.9, "speed": 0.95, "timbre": "warm"},
    {"id": "velvet_siren", "label": "Velvet Siren", "pitch": 1.15, "speed": 1.0, "timbre": "velvet"},
    {"id": "iron_warden", "label": "Iron Warden", "pitch": 0.8, "speed": 0.9, "timbre": "gruff"},
    {"id": "starling_scout", "label": "Starling Scout", "pitch": 1.05, "speed": 1.1, "timbre": "bright"},
    {"id": "elder_sage", "label": "Elder Sage", "pitch": 0.85, "speed": 0.85, "timbre": "aged"},
    {"id": "neon_idol", "label": "Neon Idol", "pitch": 1.2, "speed": 1.05, "timbre": "synth"},
    {"id": "deep_oracle", "label": "Deep Oracle", "pitch": 0.75, "speed": 0.8, "timbre": "resonant"},
    {"id": "swift_dagger", "label": "Swift Dagger", "pitch": 1.1, "speed": 1.15, "timbre": "sharp"},
    {"id": "gentle_healer", "label": "Gentle Healer", "pitch": 1.0, "speed": 0.95, "timbre": "soft"},
    {"id": "storm_caller", "label": "Storm Caller", "pitch": 0.95, "speed": 1.1, "timbre": "electric"},
    {"id": "royal_heir", "label": "Royal Heir", "pitch": 1.0, "speed": 0.9, "timbre": "clear"},
    {"id": "shadow_whisper", "label": "Shadow Whisper", "pitch": 0.9, "speed": 0.85, "timbre": "hushed"},
]

STANCES = ["heroic", "stealth", "scholarly", "athletic", "regal", "mystic"]
ORIGINS = ["aethergate", "emberfall", "tidecaller", "stonehold", "starforge", "verdant", "frostpeak", "voidborn"]
PETS = [
    "none",
    "ironhaven_hound",
    "cyber_stray_cat",
    "lantern_moth",
    "campus_robo_corgo",
    "paddock_pit_pup",
    "shrine_koi_spirit",
    "truffle_piglet",
    "teahouse_calico_cat",
    "ember_fox",
    "tide_turtle",
    "sky_hawk",
    "shadow_wolf",
    "garden_sprite",
    "mecha_pup",
    "crystal_dragon",
]
BODY_TYPES = ["slim", "athletic", "balanced", "broad", "heavy"]
EMOTES = ["heroic_idle", "bow_salute", "wave_greeting", "battle_ready", "hearty_laugh", "inspect_relic", "hearth_sit", "victory_pose"]
SCAR_PATTERNS = ["none", "cheek_scar", "brow_slash", "runic_ink", "cyber_circuit", "clan_crest", "freckle_cluster"]

WORLD_IDS = (
    "aethergate_frontier",
    "neon_harbor",
    "sunken_catacombs",
    "founders_campus",
    "sunset_speedway",
    "zen_sanctuary",
    "taste_arena",
    "chat_sandbox",
)

# Strict per-world lore allowlists so medieval worlds never leak cyber suits/mechs and vice versa.
WORLD_ASSET_ALLOWLISTS: dict[str, dict[str, Any]] = {
    "aethergate_frontier": {
        "wardrobes": ["aqueduct_warden_cloak", "knight_plate", "paladin_armor", "rogue_leather", "scout_field", "mage_robes", "viking_fur", "royal_gown"],
        "headgear": ["none", "helm", "hood", "crown", "circlet", "horned_helm"],
        "eyewear": ["none", "monocle", "goggles"],
        "backpacks": ["none", "leather_pack", "mountain_pack", "arcane_satchel"],
        "footwear": ["leather_boots", "armored_greaves", "alpine_climbers"],
        "hand_props": ["none", "forge_hammer", "crypt_lantern"],
        "scar_patterns": ["none", "cheek_scar", "brow_slash", "runic_ink", "clan_crest", "freckle_cluster"],
        "origins": ["aethergate", "stonehold", "frostpeak", "verdant"],
        "companion_pets": ["none", "ironhaven_hound", "sky_hawk", "ember_fox", "shadow_wolf"],
        "default_wardrobe": "aqueduct_warden_cloak",
        "default_footwear": "leather_boots",
        "default_hand_prop": "forge_hammer",
        "default_origin": "aethergate",
    },
    "neon_harbor": {
        "wardrobes": ["rain_detective_trench", "cyber_suit", "neon_streetwear", "mech_suit", "scout_field", "rogue_leather"],
        "headgear": ["none", "hood", "cap", "beret"],
        "eyewear": ["none", "glasses", "sunglasses", "goggles"],
        "backpacks": ["none", "tech_pack", "leather_pack"],
        "footwear": ["cyber_sneakers", "leather_boots"],
        "hand_props": ["none", "holo_scanner", "founder_tablet"],
        "scar_patterns": ["none", "cheek_scar", "brow_slash", "cyber_circuit", "freckle_cluster"],
        "origins": ["starforge", "tidecaller", "voidborn"],
        "companion_pets": ["none", "cyber_stray_cat", "mecha_pup"],
        "default_wardrobe": "rain_detective_trench",
        "default_footwear": "cyber_sneakers",
        "default_hand_prop": "holo_scanner",
        "default_origin": "starforge",
    },
    "sunken_catacombs": {
        "wardrobes": ["crypt_delver_coat", "knight_plate", "mage_robes", "rogue_leather", "paladin_armor", "wizard_hat_robe"],
        "headgear": ["none", "hood", "helm", "circlet"],
        "eyewear": ["none", "monocle", "goggles"],
        "backpacks": ["none", "arcane_satchel", "leather_pack"],
        "footwear": ["crypt_waders", "leather_boots", "armored_greaves"],
        "hand_props": ["none", "crypt_lantern", "forge_hammer"],
        "scar_patterns": ["none", "cheek_scar", "brow_slash", "runic_ink", "clan_crest"],
        "origins": ["voidborn", "stonehold", "emberfall"],
        "companion_pets": ["none", "lantern_moth", "shadow_wolf", "crystal_dragon"],
        "default_wardrobe": "crypt_delver_coat",
        "default_footwear": "crypt_waders",
        "default_hand_prop": "crypt_lantern",
        "default_origin": "voidborn",
    },
    "founders_campus": {
        "wardrobes": ["founder_bomber_jacket", "neon_streetwear", "scout_field", "steampunk"],
        "headgear": ["none", "cap", "beret", "hood"],
        "eyewear": ["none", "glasses", "sunglasses"],
        "backpacks": ["none", "tech_pack", "leather_pack"],
        "footwear": ["founder_loafers", "cyber_sneakers"],
        "hand_props": ["none", "founder_tablet", "holo_scanner"],
        "scar_patterns": ["none", "freckle_cluster", "cyber_circuit"],
        "origins": ["starforge", "verdant", "tidecaller"],
        "companion_pets": ["none", "campus_robo_corgo", "mecha_pup"],
        "default_wardrobe": "founder_bomber_jacket",
        "default_footwear": "founder_loafers",
        "default_hand_prop": "founder_tablet",
        "default_origin": "starforge",
    },
    "sunset_speedway": {
        "wardrobes": ["racing_firesuit", "founder_bomber_jacket", "scout_field", "neon_streetwear"],
        "headgear": ["none", "cap", "helm"],
        "eyewear": ["none", "sunglasses", "goggles", "glasses"],
        "backpacks": ["none", "tech_pack", "leather_pack"],
        "footwear": ["racing_boots", "cyber_sneakers"],
        "hand_props": ["none", "racing_helmet_carry"],
        "scar_patterns": ["none", "cheek_scar", "freckle_cluster"],
        "origins": ["tidecaller", "emberfall", "starforge"],
        "companion_pets": ["none", "paddock_pit_pup", "sky_hawk"],
        "default_wardrobe": "racing_firesuit",
        "default_footwear": "racing_boots",
        "default_hand_prop": "racing_helmet_carry",
        "default_origin": "tidecaller",
    },
    "zen_sanctuary": {
        "wardrobes": ["kyoto_kimono_hakama", "samurai", "salon_silk_haori", "mage_robes"],
        "headgear": ["none", "circlet", "hood"],
        "eyewear": ["none", "glasses"],
        "backpacks": ["none", "arcane_satchel", "mountain_pack"],
        "footwear": ["geta_sandals", "tabi_slippers"],
        "hand_props": ["none", "wooden_bell_striker", "katana_bokken"],
        "scar_patterns": ["none", "cheek_scar", "clan_crest", "runic_ink", "freckle_cluster"],
        "origins": ["verdant", "frostpeak", "aethergate"],
        "companion_pets": ["none", "shrine_koi_spirit", "garden_sprite", "tide_turtle"],
        "default_wardrobe": "kyoto_kimono_hakama",
        "default_footwear": "geta_sandals",
        "default_hand_prop": "wooden_bell_striker",
        "default_origin": "verdant",
    },
    "taste_arena": {
        "wardrobes": ["culinary_chef_tunic", "desert_robe", "royal_gown", "pirate", "gladiator"],
        "headgear": ["none", "beret", "cap", "circlet"],
        "eyewear": ["none", "glasses", "monocle"],
        "backpacks": ["none", "leather_pack", "arcane_satchel"],
        "footwear": ["chef_clogs", "leather_boots"],
        "hand_props": ["none", "copper_chef_ladle"],
        "scar_patterns": ["none", "freckle_cluster", "cheek_scar", "clan_crest"],
        "origins": ["emberfall", "tidecaller", "verdant"],
        "companion_pets": ["none", "truffle_piglet", "ember_fox"],
        "default_wardrobe": "culinary_chef_tunic",
        "default_footwear": "chef_clogs",
        "default_hand_prop": "copper_chef_ladle",
        "default_origin": "emberfall",
    },
    "chat_sandbox": {
        "wardrobes": ["salon_silk_haori", "kyoto_kimono_hakama", "samurai", "royal_gown"],
        "headgear": ["none", "beret", "circlet"],
        "eyewear": ["none", "glasses", "monocle"],
        "backpacks": ["none", "arcane_satchel", "leather_pack"],
        "footwear": ["tabi_slippers", "geta_sandals"],
        "hand_props": ["none", "go_stone_pouch"],
        "scar_patterns": ["none", "freckle_cluster", "clan_crest"],
        "origins": ["verdant", "aethergate", "tidecaller"],
        "companion_pets": ["none", "teahouse_calico_cat", "garden_sprite"],
        "default_wardrobe": "salon_silk_haori",
        "default_footwear": "tabi_slippers",
        "default_hand_prop": "go_stone_pouch",
        "default_origin": "verdant",
    },
}

# World Creator configurable pet acquisition + cross-world cosmetics policies
DEFAULT_WORLD_AVATAR_POLICIES: dict[str, dict[str, Any]] = {
    "aethergate_frontier": {
        "pet_policy": "earn_in_world",
        "allow_cross_world_cosmetics": False,
        "starter_pets": [],
        "earnable_pets": {
            "ironhaven_hound": "Ring the Fifth Arch Aqueduct Watch in Act I",
            "sky_hawk": "Chart the Northern Ridge Watchtower",
            "ember_fox": "Kindle the Master Runic Forge Anvil",
            "shadow_wolf": "Seal the Night Frontier Rift in Act III",
        },
    },
    "neon_harbor": {
        "pet_policy": "hybrid",
        "allow_cross_world_cosmetics": False,
        "starter_pets": ["cyber_stray_cat"],
        "earnable_pets": {
            "mecha_pup": "Complete Act II Substation-4 Bypass Conduit",
        },
    },
    "sunken_catacombs": {
        "pet_policy": "earn_in_world",
        "allow_cross_world_cosmetics": False,
        "starter_pets": [],
        "earnable_pets": {
            "lantern_moth": "Light 3 Vault Braziers in the Flooded Nave",
            "shadow_wolf": "Pacify the Abyssal Crypt Guardian",
            "crystal_dragon": "Recover the Sunken Reliquary Crown",
        },
    },
    "founders_campus": {
        "pet_policy": "starter_in_creator",
        "allow_cross_world_cosmetics": False,
        "starter_pets": ["campus_robo_corgo"],
        "earnable_pets": {
            "mecha_pup": "Ship Cohort-06 Demo Day Benchmark Plaque",
        },
    },
    "sunset_speedway": {
        "pet_policy": "earn_in_world",
        "allow_cross_world_cosmetics": False,
        "starter_pets": [],
        "earnable_pets": {
            "paddock_pit_pup": "Beat the 1:18.40 Solaris Pacific GP Lap Record",
            "sky_hawk": "Clear Pacific Bluff S-Curves with Zero Off-Track",
        },
    },
    "zen_sanctuary": {
        "pet_policy": "starter_in_creator",
        "allow_cross_world_cosmetics": False,
        "starter_pets": ["shrine_koi_spirit", "garden_sprite"],
        "earnable_pets": {
            "tide_turtle": "Strike the Cloud Bell at Twilight Equinox",
        },
    },
    "taste_arena": {
        "pet_policy": "hybrid",
        "allow_cross_world_cosmetics": False,
        "starter_pets": ["truffle_piglet"],
        "earnable_pets": {
            "ember_fox": "Win the Golden Ladle Grand Culinary Final",
        },
    },
    "chat_sandbox": {
        "pet_policy": "starter_in_creator",
        "allow_cross_world_cosmetics": False,
        "starter_pets": ["teahouse_calico_cat", "garden_sprite"],
        "earnable_pets": {},
    },
}

AVATAR_ART_MANIFEST = Path("/var/lib/axon-forge/media/player_avatar_assets/avatar_art_manifest.json")


def _clean_world_id(world_id: Any) -> str:
    w = re.sub(r"[^a-z0-9_]+", "", str(world_id or "aethergate_frontier").lower())[:48]
    return w or "aethergate_frontier"


def _world_allowlist(world_id: str) -> dict[str, Any]:
    wid = _clean_world_id(world_id)
    if wid in WORLD_ASSET_ALLOWLISTS:
        return WORLD_ASSET_ALLOWLISTS[wid]
    # Custom creator world defaults to open allowlist unless overridden
    return {
        "wardrobes": list(WARDROBES),
        "headgear": list(HEADGEAR),
        "eyewear": list(EYEWEAR),
        "backpacks": list(BACKPACKS),
        "footwear": list(FOOTWEAR),
        "hand_props": list(HAND_PROPS),
        "scar_patterns": list(SCAR_PATTERNS),
        "origins": list(ORIGINS),
        "companion_pets": list(PETS),
        "default_wardrobe": "aqueduct_warden_cloak",
        "default_footwear": "leather_boots",
        "default_hand_prop": "none",
        "default_origin": "aethergate",
    }


def default_world_policy(world_id: str) -> dict[str, Any]:
    wid = _clean_world_id(world_id)
    base = DEFAULT_WORLD_AVATAR_POLICIES.get(
        wid,
        {
            "pet_policy": "hybrid",
            "allow_cross_world_cosmetics": False,
            "starter_pets": ["garden_sprite"],
            "earnable_pets": {},
        },
    )
    out = copy.deepcopy(base)
    out.setdefault("allow_photo_to_avatar", True)
    out.setdefault("photo_likeness_mode", "world_matched")
    out["world_id"] = wid
    out["world_locked"] = not bool(out.get("allow_cross_world_cosmetics", False))
    return out


def _normalize_policy(world_id: str, policy: dict[str, Any] | None) -> dict[str, Any]:
    base = default_world_policy(world_id)
    if not isinstance(policy, dict):
        return base
    pp = str(policy.get("pet_policy") or base["pet_policy"]).strip().lower()
    if pp in VALID_PET_POLICIES:
        base["pet_policy"] = pp
    if "allow_cross_world_cosmetics" in policy:
        base["allow_cross_world_cosmetics"] = bool(policy["allow_cross_world_cosmetics"])
    if "allow_photo_to_avatar" in policy:
        base["allow_photo_to_avatar"] = bool(policy["allow_photo_to_avatar"])
    if "photo_likeness_mode" in policy:
        lm = str(policy.get("photo_likeness_mode") or "").strip().lower()
        if lm in VALID_LIKENESS_MODES:
            base["photo_likeness_mode"] = lm
    if isinstance(policy.get("starter_pets"), list):
        base["starter_pets"] = [p for p in policy["starter_pets"] if p in PETS and p != "none"]
    if isinstance(policy.get("earnable_pets"), dict):
        base["earnable_pets"] = {
            str(k): str(v)[:180]
            for k, v in policy["earnable_pets"].items()
            if k in PETS and k != "none"
        }
    base["world_locked"] = not bool(base["allow_cross_world_cosmetics"])
    return base


def _load_avatar_art_assets() -> dict[str, Any]:
    if AVATAR_ART_MANIFEST.is_file():
        try:
            doc = json.loads(AVATAR_ART_MANIFEST.read_text(encoding="utf-8"))
            if isinstance(doc.get("assets"), dict):
                return doc["assets"]
        except Exception:
            pass
    return {}


def _defaults(world_id: str = "aethergate_frontier") -> dict[str, Any]:
    wid = _clean_world_id(world_id)
    allow = _world_allowlist(wid)
    d: dict[str, Any] = {}
    for s in BODY_SLIDERS + FACIAL_SLIDERS:
        d[s["key"]] = s["default"]
    d.update({
        "eye_color": "brown",
        "hairstyle": "long_flow",
        "facial_hair": "clean_shaven",
        "hair_color": "dark_brown",
        "wardrobe": allow["default_wardrobe"],
        "primary_dye": "#3b82f6",
        "secondary_dye": "#f59e0b",
        "accent_dye": "#ef4444",
        "fabric_finish": "matte",
        "weather_layers": [],
        "headgear": "none",
        "eyewear": "none",
        "backpack": "none",
        "footwear": allow["default_footwear"],
        "hand_prop": allow["default_hand_prop"],
        "voice_id": "heroic_baron",
        "stance": "heroic",
        "origin": allow["default_origin"],
        "companion_pet": "none",
        "scar_pattern": "none",
        "preview_emote": "heroic_idle",
        "world_id": wid,
        "name": "Hero",
        "player_id": "player_1",
    })
    return d


def _clamp(v: Any, lo: float, hi: float, kind: str) -> Any:
    try:
        n = int(v) if kind == "int" else float(v)
    except Exception:
        return None
    return max(lo, min(hi, n))


def _allowed_pets_for_selection(
    world_id: str,
    policy: dict[str, Any],
    unlocked_pets: set[str] | list[str] | tuple[str, ...] | None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Return (equippable_pets, rich_pet_catalog) respecting world scope & World Creator pet_policy."""
    allow = _world_allowlist(world_id)
    cross = bool(policy.get("allow_cross_world_cosmetics", False))
    world_pets = list(PETS) if cross else list(allow["companion_pets"])
    if "none" not in world_pets:
        world_pets.insert(0, "none")

    pp = policy.get("pet_policy", "hybrid")
    starters = set(policy.get("starter_pets") or [])
    earnables = dict(policy.get("earnable_pets") or {})
    unlocked = set(unlocked_pets or ())

    equippable = ["none"]
    catalog: list[dict[str, Any]] = []
    for pet in world_pets:
        if pet == "none":
            catalog.append({
                "id": "none",
                "available_in_creator": True,
                "unlocked": True,
                "acquisition": "none",
                "unlock_hint": "",
            })
            continue
        if pp == "disabled":
            catalog.append({
                "id": pet,
                "available_in_creator": False,
                "unlocked": False,
                "acquisition": "disabled",
                "unlock_hint": "Pets are disabled by this World Creator",
            })
            continue
        is_starter = (pp == "starter_in_creator" and (not starters or pet in starters)) or (pp == "hybrid" and pet in starters)
        is_unlocked = is_starter or (pet in unlocked)
        if is_unlocked:
            equippable.append(pet)
        hint = earnables.get(pet) or ("" if is_starter else f"Earn or befriend {pet.replace('_', ' ')} inside {world_id}")
        catalog.append({
            "id": pet,
            "available_in_creator": is_starter,
            "unlocked": is_unlocked,
            "acquisition": "starter" if is_starter else "earn_in_world",
            "unlock_hint": "" if is_unlocked else hint,
        })
    return equippable, catalog


def validate_and_normalize_avatar(
    spec: dict[str, Any] | None = None,
    *,
    enforce_world_scope: bool = True,
    policy: dict[str, Any] | None = None,
    unlocked_pets: set[str] | list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    wid = _clean_world_id(spec.get("world_id") if isinstance(spec, dict) else "aethergate_frontier")
    out = _defaults(wid)
    if isinstance(spec, dict):
        for k, v in spec.items():
            if k in out:
                out[k] = v
    out["world_id"] = wid

    for s in BODY_SLIDERS + FACIAL_SLIDERS:
        c = _clamp(out.get(s["key"]), s["min"], s["max"], s["kind"])
        out[s["key"]] = c if c is not None else s["default"]
    out["body_type_label"] = BODY_TYPES[int(out["body_type"])] if 0 <= int(out["body_type"]) < len(BODY_TYPES) else "balanced"

    # Global enum validation first
    defs = _defaults(wid)
    for key, allowed in [
        ("eye_color", EYE_COLORS),
        ("hairstyle", HAIRSTYLES),
        ("facial_hair", FACIAL_HAIR),
        ("hair_color", HAIR_COLORS),
        ("wardrobe", WARDROBES),
        ("fabric_finish", FABRIC_FINISHES),
        ("headgear", HEADGEAR),
        ("eyewear", EYEWEAR),
        ("backpack", BACKPACKS),
        ("footwear", FOOTWEAR),
        ("hand_prop", HAND_PROPS),
        ("stance", STANCES),
        ("origin", ORIGINS),
        ("companion_pet", PETS),
        ("scar_pattern", SCAR_PATTERNS),
        ("preview_emote", EMOTES),
    ]:
        if out.get(key) not in allowed:
            out[key] = defs[key]

    if out.get("voice_id") not in {v["id"] for v in VOICES}:
        out["voice_id"] = "heroic_baron"
    for k in ("primary_dye", "secondary_dye", "accent_dye"):
        if not isinstance(out.get(k), str) or not _HEX_RE.match(out[k]):
            out[k] = defs[k]
        else:
            out[k] = out[k].lower()
    wl = out.get("weather_layers")
    out["weather_layers"] = [x for x in wl if x in WEATHER_LAYERS] if isinstance(wl, list) else []

    # World-appropriate asset gating + World Creator pet_policy enforcement
    pol = _normalize_policy(wid, policy)
    if enforce_world_scope and not pol["allow_cross_world_cosmetics"]:
        allow = _world_allowlist(wid)
        for field, allow_key in [
            ("wardrobe", "wardrobes"),
            ("headgear", "headgear"),
            ("eyewear", "eyewear"),
            ("backpack", "backpacks"),
            ("footwear", "footwear"),
            ("hand_prop", "hand_props"),
            ("scar_pattern", "scar_patterns"),
            ("origin", "origins"),
            ("companion_pet", "companion_pets"),
        ]:
            allowed_vals = allow[allow_key]
            if out[field] not in allowed_vals:
                out[field] = defs[field] if defs[field] in allowed_vals else allowed_vals[0]

    if enforce_world_scope:
        equippable_pets, _ = _allowed_pets_for_selection(wid, pol, unlocked_pets)
        if out["companion_pet"] not in equippable_pets:
            out["companion_pet"] = "none"

    out["name"] = str(out.get("name") or "Hero")[:48] or "Hero"
    out["player_id"] = str(out.get("player_id") or "player_1")[:48] or "player_1"
    return out


def resolve_avatar_art_assets(spec: dict[str, Any], *, enforce_world_scope: bool = False) -> dict[str, Any]:
    """Resolve 1-to-1 physical forged art URLs for every player-configured avatar choice."""
    norm = validate_and_normalize_avatar(spec, enforce_world_scope=enforce_world_scope)
    base = "/v1/media/files/player_avatar_assets"
    w = norm["wardrobe"]
    return {
        "hair_glb": f"{base}/hair/hair_{norm['hairstyle']}.glb",
        "facial_hair_glb": f"{base}/facial_hair/facial_hair_{norm['facial_hair']}.glb",
        "wardrobe_glb": f"{base}/wardrobe/outfit_{w}.glb",
        "wardrobe_dye_mask_png": f"{base}/wardrobe/outfit_{w}_dye_mask.png",
        "wardrobe_dye_mask_ktx2": f"{base}/wardrobe/outfit_{w}_dye_mask.ktx2",
        "weather_layer_glbs": [f"{base}/wardrobe/weather_{wl}.glb" for wl in norm["weather_layers"]],
        "headgear_glb": None if norm["headgear"] == "none" else f"{base}/accessories/headgear_{norm['headgear']}.glb",
        "eyewear_glb": None if norm["eyewear"] == "none" else f"{base}/accessories/eyewear_{norm['eyewear']}.glb",
        "backpack_glb": None if norm["backpack"] == "none" else f"{base}/accessories/backpacks_{norm['backpack']}.glb",
        "footwear_glb": f"{base}/footwear/footwear_{norm['footwear']}.glb",
        "hand_prop_glb": None if norm["hand_prop"] == "none" else f"{base}/hand_props/hand_prop_{norm['hand_prop']}.glb",
        "companion_pet_glb": None if norm["companion_pet"] == "none" else f"{base}/companion_pets/pet_{norm['companion_pet']}.glb",
        "iris_png": f"{base}/face_overlays/iris_{norm['eye_color']}.png",
        "iris_ktx2": f"{base}/face_overlays/iris_{norm['eye_color']}.ktx2",
        "scar_overlay_png": None if norm["scar_pattern"] == "none" else f"{base}/face_overlays/overlay_{norm['scar_pattern']}.png",
        "skin_maps": {
            "micro_pore_normal": f"{base}/skin_maps/skin_micro_pore_normal.ktx2",
            "sss_thickness_mask": f"{base}/skin_maps/skin_sss_thickness_mask.ktx2",
            "melanin_undertone_lut": f"{base}/skin_maps/skin_melanin_undertone_lut.ktx2",
            "age_wrinkle_blend": f"{base}/skin_maps/skin_age_wrinkle_blend.ktx2",
        },
        "emote_bvh": f"{base}/emotes/emote_{norm['preview_emote']}.bvh",
    }


def get_avatar_creator_catalog(
    world_id: str | None = None,
    *,
    player_id: str = "player_1",
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Return Player Avatar Creator catalog; when world_id is given, strictly filters assets to that world."""
    if not world_id:
        return {
            "schema": "cereworld.avatar_creator/2",
            "filtered_for_world": None,
            "body_sliders": BODY_SLIDERS,
            "facial_sliders": FACIAL_SLIDERS,
            "eye_colors": EYE_COLORS,
            "hairstyles": HAIRSTYLES,
            "facial_hair": FACIAL_HAIR,
            "hair_colors": HAIR_COLORS,
            "wardrobes": WARDROBES,
            "weather_layers": WEATHER_LAYERS,
            "headgear": HEADGEAR,
            "eyewear": EYEWEAR,
            "backpacks": BACKPACKS,
            "footwear": FOOTWEAR,
            "hand_props": HAND_PROPS,
            "fabric_finishes": FABRIC_FINISHES,
            "voices": VOICES,
            "stances": STANCES,
            "origins": ORIGINS,
            "companion_pets": PETS,
            "body_types": BODY_TYPES,
            "emotes": EMOTES,
            "scar_patterns": SCAR_PATTERNS,
            "dye_wheel": {"primary": "#3b82f6", "secondary": "#f59e0b", "accent": "#ef4444"},
            "max_slots_per_player": MAX_SLOTS,
            "world_asset_allowlists": WORLD_ASSET_ALLOWLISTS,
            "world_policies": {w: default_world_policy(w) for w in WORLD_IDS},
            "art_assets": _load_avatar_art_assets(),
        }

    wid = _clean_world_id(world_id)
    allow = _world_allowlist(wid)
    unlocked_pets: list[str] = []
    policy = default_world_policy(wid)
    if db_path is not None or DEFAULT_DB.exists():
        store = PlayerAvatarStore(db_path=db_path or DEFAULT_DB)
        try:
            policy = store.get_world_policy(wid)
            unlocked_pets = store.list_unlocked_pets(player_id, wid)
        finally:
            store.close()

    cross = bool(policy.get("allow_cross_world_cosmetics", False))
    equippable_pets, pet_catalog = _allowed_pets_for_selection(wid, policy, unlocked_pets)

    return {
        "schema": "cereworld.avatar_creator/2",
        "filtered_for_world": wid,
        "world_policy": policy,
        "pet_catalog": pet_catalog,
        "unlocked_pets": unlocked_pets,
        "equippable_pets": equippable_pets,
        "body_sliders": BODY_SLIDERS,
        "facial_sliders": FACIAL_SLIDERS,
        "eye_colors": EYE_COLORS,
        "hairstyles": HAIRSTYLES,
        "facial_hair": FACIAL_HAIR,
        "hair_colors": HAIR_COLORS,
        "wardrobes": list(WARDROBES) if cross else list(allow["wardrobes"]),
        "weather_layers": WEATHER_LAYERS,
        "headgear": list(HEADGEAR) if cross else list(allow["headgear"]),
        "eyewear": list(EYEWEAR) if cross else list(allow["eyewear"]),
        "backpacks": list(BACKPACKS) if cross else list(allow["backpacks"]),
        "footwear": list(FOOTWEAR) if cross else list(allow["footwear"]),
        "hand_props": list(HAND_PROPS) if cross else list(allow["hand_props"]),
        "fabric_finishes": FABRIC_FINISHES,
        "voices": VOICES,
        "stances": STANCES,
        "origins": list(ORIGINS) if cross else list(allow["origins"]),
        "companion_pets": equippable_pets,
        "world_all_pets": list(PETS) if cross else list(allow["companion_pets"]),
        "body_types": BODY_TYPES,
        "emotes": EMOTES,
        "scar_patterns": list(SCAR_PATTERNS) if cross else list(allow["scar_patterns"]),
        "dye_wheel": {"primary": "#3b82f6", "secondary": "#f59e0b", "accent": "#ef4444"},
        "max_slots_per_player": MAX_SLOTS,
        "art_assets": _load_avatar_art_assets(),
    }


def randomize_avatar(
    world_id: str = "aethergate_frontier",
    seed: int | None = None,
    *,
    policy: dict[str, Any] | None = None,
    unlocked_pets: set[str] | list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    wid = _clean_world_id(world_id)
    pol = _normalize_policy(wid, policy)
    cross = bool(pol["allow_cross_world_cosmetics"])
    allow = _world_allowlist(wid)
    equippable_pets, _ = _allowed_pets_for_selection(wid, pol, unlocked_pets)

    rng = random.Random(seed)
    spec: dict[str, Any] = {"world_id": wid}
    for s in BODY_SLIDERS + FACIAL_SLIDERS:
        spec[s["key"]] = (
            rng.randint(int(s["min"]), int(s["max"]))
            if s["kind"] == "int"
            else round(rng.uniform(float(s["min"]), float(s["max"])), 1)
        )
    spec.update({
        "eye_color": rng.choice(EYE_COLORS),
        "hairstyle": rng.choice(HAIRSTYLES),
        "facial_hair": rng.choice(FACIAL_HAIR),
        "hair_color": rng.choice(HAIR_COLORS),
        "wardrobe": rng.choice(WARDROBES if cross else allow["wardrobes"]),
        "fabric_finish": rng.choice(FABRIC_FINISHES),
        "headgear": rng.choice(HEADGEAR if cross else allow["headgear"]),
        "eyewear": rng.choice(EYEWEAR if cross else allow["eyewear"]),
        "backpack": rng.choice(BACKPACKS if cross else allow["backpacks"]),
        "footwear": rng.choice(FOOTWEAR if cross else allow["footwear"]),
        "hand_prop": rng.choice(HAND_PROPS if cross else allow["hand_props"]),
        "scar_pattern": rng.choice(SCAR_PATTERNS if cross else allow["scar_patterns"]),
        "voice_id": rng.choice(VOICES)["id"],
        "stance": rng.choice(STANCES),
        "origin": rng.choice(ORIGINS if cross else allow["origins"]),
        "companion_pet": rng.choice(equippable_pets),
        "primary_dye": "#%02x%02x%02x" % tuple(rng.randint(0, 255) for _ in range(3)),
        "secondary_dye": "#%02x%02x%02x" % tuple(rng.randint(0, 255) for _ in range(3)),
        "accent_dye": "#%02x%02x%02x" % tuple(rng.randint(0, 255) for _ in range(3)),
        "weather_layers": rng.sample(WEATHER_LAYERS, rng.randint(0, len(WEATHER_LAYERS))),
    })
    return validate_and_normalize_avatar(spec, enforce_world_scope=True, policy=pol, unlocked_pets=unlocked_pets)


def generate_from_prompt(
    prompt_text: str,
    world_id: str = "aethergate_frontier",
    seed: int | None = None,
    *,
    policy: dict[str, Any] | None = None,
    unlocked_pets: set[str] | list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    wid = _clean_world_id(world_id)
    t = str(prompt_text or "").lower()
    spec = randomize_avatar(world_id=wid, seed=seed, policy=policy, unlocked_pets=unlocked_pets) if seed is not None else _defaults(wid)
    m = re.search(r"(\d{1,2})\s*(?:years?|yo|old)", t)
    if m:
        spec["age_years"] = int(m.group(1))
    m = re.search(r"(\d{3})\s*cm", t)
    if m:
        spec["height_cm"] = int(m.group(1))
    for key, words in [
        ("hair_color", HAIR_COLORS),
        ("eye_color", EYE_COLORS),
        ("hairstyle", HAIRSTYLES),
        ("facial_hair", FACIAL_HAIR),
        ("wardrobe", WARDROBES),
        ("footwear", FOOTWEAR),
        ("hand_prop", HAND_PROPS),
        ("stance", STANCES),
        ("origin", ORIGINS),
        ("companion_pet", PETS),
    ]:
        for w in words:
            pat = rf"\b(?:{re.escape(w.replace('_', ' '))}|{re.escape(w)})\b"
            if re.search(pat, t):
                spec[key] = w
                break
    for v in VOICES:
        if v["id"].replace("_", " ") in t or v["label"].lower() in t:
            spec["voice_id"] = v["id"]
            break
    if "scar" in t or "tattoo" in t:
        spec["scars_tattoos"] = 70
        spec["scar_pattern"] = "cheek_scar"
    if "cyber" in t:
        spec["scar_pattern"] = "cyber_circuit"
    if "rune" in t or "runic" in t:
        spec["scar_pattern"] = "runic_ink"
    if "freckle" in t:
        spec["freckles_density"] = 80
    if any(w in t for w in ("muscular", "athletic", "strong", "buff")):
        spec["muscle_mass"] = 85
        spec["body_type"] = 1
    if any(w in t for w in ("slim", "lean", "thin")):
        spec["muscle_mass"] = 25
        spec["body_type"] = 0
    if any(w in t for w in ("broad", "heavy", "stocky")):
        spec["body_type"] = 4
        spec["shoulder_width"] = 85
    if "tall" in t:
        spec["height_cm"] = max(spec.get("height_cm", 175), 190)
    if "short" in t:
        spec["height_cm"] = min(spec.get("height_cm", 175), 160)
    if "winter" in t:
        spec["weather_layers"] = ["winter_cloak"]
    if "rain" in t:
        spec["weather_layers"] = ["rain_gear"]
    if "festival" in t:
        spec["weather_layers"] = ["festival_attire"]
    return validate_and_normalize_avatar(
        {**spec, "world_id": wid},
        enforce_world_scope=True,
        policy=policy,
        unlocked_pets=unlocked_pets,
    )


def _checksum(payload: str) -> str:
    return hashlib.sha256(payload.encode()).hexdigest()[:8]


def encode_dna_code(spec: dict[str, Any]) -> str:
    norm = validate_and_normalize_avatar(spec, enforce_world_scope=False)
    payload = base64.urlsafe_b64encode(json.dumps(norm, sort_keys=True, separators=(",", ":")).encode()).decode().rstrip("=")
    return f"CERE-DNA-{payload}-{_checksum(payload)}"


def decode_dna_code(
    code: str,
    *,
    target_world_id: str | None = None,
    policy: dict[str, Any] | None = None,
    unlocked_pets: set[str] | list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    if not isinstance(code, str) or not code.startswith("CERE-DNA-"):
        raise ValueError("invalid DNA code prefix")
    parts = code[len("CERE-DNA-") :].rsplit("-", 1)
    if len(parts) != 2:
        raise ValueError("invalid DNA code format")
    payload, chk = parts
    if _checksum(payload) != chk:
        raise ValueError("DNA code checksum mismatch")
    try:
        data = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    except Exception as e:
        raise ValueError(f"invalid DNA payload: {e}") from e
    if not isinstance(data, dict):
        raise ValueError("invalid DNA payload")
    if target_world_id:
        data = {**data, "world_id": target_world_id}
    return validate_and_normalize_avatar(data, enforce_world_scope=True, policy=policy, unlocked_pets=unlocked_pets)


class PlayerAvatarStore:
    def __init__(self, db_path: str | Path = DEFAULT_DB):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS avatars("
            "player_id TEXT, slot INTEGER, name TEXT, world_id TEXT, spec TEXT, active INTEGER DEFAULT 0, "
            "PRIMARY KEY(player_id, slot))"
        )
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_avatars_player ON avatars(player_id)")
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS world_avatar_policies("
            "world_id TEXT PRIMARY KEY, policy_json TEXT NOT NULL)"
        )
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS player_pet_unlocks("
            "player_id TEXT NOT NULL, world_id TEXT NOT NULL, pet_id TEXT NOT NULL, source TEXT DEFAULT 'quest', "
            "PRIMARY KEY(player_id, world_id, pet_id))"
        )
        self.conn.commit()

    def get_world_policy(self, world_id: str) -> dict[str, Any]:
        wid = _clean_world_id(world_id)
        row = self.conn.execute("SELECT policy_json FROM world_avatar_policies WHERE world_id=?", (wid,)).fetchone()
        if row:
            try:
                return _normalize_policy(wid, json.loads(row["policy_json"]))
            except Exception:
                pass
        return default_world_policy(wid)

    def set_world_policy(self, world_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        wid = _clean_world_id(world_id)
        cur = self.get_world_policy(wid)
        if not isinstance(patch, dict):
            raise ValueError("policy patch must be an object")
        if "pet_policy" in patch and str(patch["pet_policy"]).strip().lower() not in VALID_PET_POLICIES:
            raise ValueError(f"pet_policy must be one of {', '.join(VALID_PET_POLICIES)}")
        if "photo_likeness_mode" in patch and str(patch["photo_likeness_mode"]).strip().lower() not in VALID_LIKENESS_MODES:
            raise ValueError(f"photo_likeness_mode must be one of {', '.join(VALID_LIKENESS_MODES)}")
        merged = {**cur, **patch}
        norm = _normalize_policy(wid, merged)
        self.conn.execute(
            "INSERT INTO world_avatar_policies(world_id, policy_json) VALUES(?,?) "
            "ON CONFLICT(world_id) DO UPDATE SET policy_json=excluded.policy_json",
            (wid, json.dumps(norm, sort_keys=True)),
        )
        self.conn.commit()
        return norm

    def list_unlocked_pets(self, player_id: str, world_id: str) -> list[str]:
        pid = str(player_id or "player_1")[:48]
        wid = _clean_world_id(world_id)
        rows = self.conn.execute(
            "SELECT pet_id FROM player_pet_unlocks WHERE player_id=? AND world_id=? ORDER BY pet_id",
            (pid, wid),
        ).fetchall()
        return [str(r["pet_id"]) for r in rows if str(r["pet_id"]) in PETS]

    def unlock_pet(self, player_id: str, world_id: str, pet_id: str, *, source: str = "quest") -> dict[str, Any]:
        pid = str(player_id or "player_1")[:48]
        wid = _clean_world_id(world_id)
        pet = str(pet_id or "").strip().lower()
        if pet not in PETS or pet == "none":
            raise ValueError(f"unknown companion pet: {pet_id}")
        pol = self.get_world_policy(wid)
        allow = _world_allowlist(wid)
        if not pol["allow_cross_world_cosmetics"] and pet not in allow["companion_pets"]:
            raise ValueError(f"pet '{pet}' is not lore-permitted in world '{wid}'")
        self.conn.execute(
            "INSERT OR REPLACE INTO player_pet_unlocks(player_id, world_id, pet_id, source) VALUES(?,?,?,?)",
            (pid, wid, pet, str(source or "quest")[:64]),
        )
        self.conn.commit()
        return {"player_id": pid, "world_id": wid, "pet_id": pet, "unlocked_pets": self.list_unlocked_pets(pid, wid)}

    def save(self, player_id: str, spec: dict[str, Any], slot: int | None = None, *, make_active: bool = True) -> dict[str, Any]:
        pid = str(player_id or "player_1")[:48]
        wid = _clean_world_id((spec or {}).get("world_id") if isinstance(spec, dict) else "aethergate_frontier")
        pol = self.get_world_policy(wid)
        unlocked = self.list_unlocked_pets(pid, wid)
        norm = validate_and_normalize_avatar(
            {**(spec if isinstance(spec, dict) else {}), "player_id": pid, "world_id": wid},
            enforce_world_scope=True,
            policy=pol,
            unlocked_pets=unlocked,
        )
        if slot is None:
            row = self.conn.execute("SELECT COALESCE(MAX(slot),-1) m FROM avatars WHERE player_id=?", (pid,)).fetchone()
            slot = int(row["m"]) + 1
            if slot >= MAX_SLOTS:
                raise ValueError(f"max {MAX_SLOTS} slots per player")
        if not (0 <= int(slot) < MAX_SLOTS):
            raise ValueError("slot out of range 0-7")
        if make_active:
            self.conn.execute("UPDATE avatars SET active=0 WHERE player_id=?", (pid,))
        self.conn.execute(
            "INSERT INTO avatars(player_id,slot,name,world_id,spec,active) VALUES(?,?,?,?,?,?) "
            "ON CONFLICT(player_id,slot) DO UPDATE SET name=excluded.name,world_id=excluded.world_id,spec=excluded.spec,active=excluded.active",
            (pid, int(slot), norm["name"], norm["world_id"], json.dumps(norm, sort_keys=True), 1 if make_active else 0),
        )
        self.conn.commit()
        return {"player_id": pid, "slot": int(slot), "active": make_active, "avatar": norm}

    def load(self, player_id: str, slot: int | None = None, world_id: str | None = None) -> dict[str, Any] | None:
        q, args = "SELECT * FROM avatars WHERE player_id=?", (str(player_id),)
        if slot is not None:
            q += " AND slot=?"
            args += (int(slot),)
        if world_id:
            q += " AND world_id=?"
            args += (_clean_world_id(world_id),)
        q += " ORDER BY active DESC, slot ASC LIMIT 1"
        row = self.conn.execute(q, args).fetchone()
        return json.loads(row["spec"]) if row else None

    def list_slots(self, player_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute("SELECT slot,name,world_id,active FROM avatars WHERE player_id=? ORDER BY slot", (str(player_id),)).fetchall()
        return [{"slot": r["slot"], "name": r["name"], "world_id": r["world_id"], "active": bool(r["active"])} for r in rows]

    def set_active(self, player_id: str, slot: int) -> bool:
        self.conn.execute("UPDATE avatars SET active=0 WHERE player_id=?", (str(player_id),))
        cur2 = self.conn.execute("UPDATE avatars SET active=1 WHERE player_id=? AND slot=?", (str(player_id), int(slot)))
        self.conn.commit()
        return cur2.rowcount > 0

    def active(self, player_id: str) -> dict[str, Any] | None:
        return self.load(player_id)

    def close(self) -> None:
        self.conn.close()


_HAIR_RGB_REF: dict[str, tuple[int, int, int]] = {
    "black": (24, 22, 24),
    "dark_brown": (58, 40, 28),
    "brown": (110, 74, 46),
    "auburn": (132, 60, 38),
    "blonde": (214, 186, 118),
    "platinum": (228, 224, 214),
    "ginger": (196, 108, 48),
    "red": (168, 42, 34),
    "silver": (176, 180, 188),
    "white": (240, 240, 244),
    "blue": (46, 98, 198),
    "purple": (122, 64, 178),
}

_EYE_RGB_REF: dict[str, tuple[int, int, int]] = {
    "amber": (205, 138, 42),
    "blue": (52, 132, 218),
    "brown": (98, 62, 38),
    "crimson": (196, 44, 52),
    "emerald": (40, 176, 104),
    "gray": (138, 146, 154),
    "gold": (224, 186, 56),
    "green": (64, 152, 74),
    "hazel": (134, 116, 62),
    "violet": (138, 72, 202),
    "silver": (190, 198, 210),
}


def _detect_image_format(image_bytes: bytes) -> str:
    if len(image_bytes) < 12:
        raise ValueError("image payload too small")
    if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if image_bytes.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if image_bytes[:4] == b"RIFF" and image_bytes[8:12] == b"WEBP":
        return "webp"
    raise ValueError("unsupported image format; upload PNG, JPEG, or WebP")


def _nearest_color(rgb: tuple[float, float, float], ref: dict[str, tuple[int, int, int]]) -> str:
    best_name, best_d = next(iter(ref.keys())), 1e18
    for name, (rr, gg, bb) in ref.items():
        d = (rgb[0] - rr) ** 2 + (rgb[1] - gg) ** 2 + (rgb[2] - bb) ** 2
        if d < best_d:
            best_d, best_name = d, name
    return best_name


def _decode_portrait_rgb(image_bytes: bytes) -> tuple[Any, tuple[int, int]] | tuple[None, tuple[int, int]]:
    """Decode portrait into a downsampled RGB numpy array (<=256px) without persisting raw bytes."""
    import io

    try:
        import numpy as np
        from PIL import Image

        with Image.open(io.BytesIO(image_bytes)) as im:
            im = im.convert("RGB")
            orig_size = (int(im.width), int(im.height))
            im.thumbnail((256, 256))
            return np.asarray(im, dtype=np.float32), orig_size
    except Exception:
        return None, (0, 0)


def generate_avatar_from_photo(
    image_bytes: bytes,
    world_id: str = "aethergate_frontier",
    *,
    policy: dict[str, Any] | None = None,
    unlocked_pets: set[str] | list[str] | tuple[str, ...] | None = None,
    likeness_mode: str | None = None,
    max_bytes: int = MAX_PHOTO_BYTES,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Convert an uploaded human profile photo into a world-scoped parametric avatar + Sensory v6 likeness anchor.

    Privacy invariant: raw image bytes are analyzed in memory and NEVER stored on disk or in SQLite
    (`raw_photo_retained: False`). Respects the World Creator's `allow_photo_to_avatar` policy.
    """
    wid = _clean_world_id(world_id)
    pol = _normalize_policy(wid, policy)
    if not pol.get("allow_photo_to_avatar", True):
        raise PermissionError("photo_to_avatar_disabled_by_world_creator")
    if not isinstance(image_bytes, (bytes, bytearray)) or not image_bytes:
        raise ValueError("empty image payload")
    raw = bytes(image_bytes)
    if len(raw) > int(max_bytes):
        raise ValueError(f"image exceeds max size of {int(max_bytes)} bytes")
    fmt = _detect_image_format(raw)
    digest = hashlib.sha256(raw).hexdigest()

    eff_mode = str(likeness_mode or pol.get("photo_likeness_mode") or "world_matched").strip().lower()
    if eff_mode not in VALID_LIKENESS_MODES:
        eff_mode = "world_matched"

    arr, orig_size = _decode_portrait_rgb(raw)
    spec = _defaults(wid)
    face_detected = False
    skin_rgb = (182.0, 140.0, 114.0)
    hair_rgb = (58.0, 40.0, 28.0)
    eye_rgb = (98.0, 62.0, 38.0)

    if arr is not None and getattr(arr, "ndim", 0) == 3 and arr.shape[0] >= 16 and arr.shape[1] >= 16:
        import numpy as np

        h, w, _ = arr.shape
        # Portrait regions: crown/hair (top 5..24%), forehead/cheeks (36..62%), eyes (32..46%), lower jaw (66..84%)
        crown = arr[int(h * 0.04) : int(h * 0.24), int(w * 0.24) : int(w * 0.76)]
        cheeks = arr[int(h * 0.42) : int(h * 0.64), int(w * 0.30) : int(w * 0.70)]
        eyes_roi = arr[int(h * 0.31) : int(h * 0.44), int(w * 0.28) : int(w * 0.72)]
        jaw_roi = arr[int(h * 0.66) : int(h * 0.84), int(w * 0.32) : int(w * 0.68)]

        skin_med = np.median(cheeks.reshape(-1, 3), axis=0)
        hair_med = np.median(crown.reshape(-1, 3), axis=0)
        # Pick the most saturated non-skin iris pixels inside the eye band when present
        eye_flat = eyes_roi.reshape(-1, 3)
        eye_sat = eye_flat.max(axis=1) - eye_flat.min(axis=1)
        skin_dist = np.linalg.norm(eye_flat - skin_med[None, :], axis=1)
        iris_cand = eye_flat[(skin_dist > 28.0) & (eye_flat.mean(axis=1) > 25.0) & (eye_flat.mean(axis=1) < 225.0)]
        eye_med = np.median(iris_cand, axis=0) if len(iris_cand) >= 12 else np.median(eye_flat, axis=0)

        skin_rgb = (float(skin_med[0]), float(skin_med[1]), float(skin_med[2]))
        hair_rgb = (float(hair_med[0]), float(hair_med[1]), float(hair_med[2]))
        eye_rgb = (float(eye_med[0]), float(eye_med[1]), float(eye_med[2]))
        face_detected = bool(skin_rgb[0] >= skin_rgb[2] - 12.0 and float(np.std(cheeks)) < 85.0)

        # Map physical skin luminance -> melanin (0 fair .. 100 deep) and R-B warmth -> undertone
        lum = 0.299 * skin_rgb[0] + 0.587 * skin_rgb[1] + 0.114 * skin_rgb[2]
        spec["skin_melanin"] = round(max(0.0, min(100.0, (235.0 - lum) / 1.85)), 1)
        spec["skin_undertone"] = round(max(0.0, min(100.0, 50.0 + (skin_rgb[0] - skin_rgb[2]) * 0.55)), 1)
        spec["hair_color"] = _nearest_color(hair_rgb, _HAIR_RGB_REF)
        spec["eye_color"] = _nearest_color(eye_rgb, _EYE_RGB_REF)

        # Facial geometry & facial hair heuristics from portrait ratios and jaw contrast
        jaw_lum = float(np.median(jaw_roi.mean(axis=-1)))
        cheek_lum = float(np.median(cheeks.mean(axis=-1)))
        jaw_drop = cheek_lum - jaw_lum
        if jaw_drop > 42.0:
            spec["facial_hair"] = "full_beard"
        elif jaw_drop > 20.0:
            spec["facial_hair"] = "stubble"
        else:
            spec["facial_hair"] = "clean_shaven"

        # Hair volume/coverage from side-border crown contrast
        side_hair = float(np.mean(np.linalg.norm(arr[int(h * 0.25) : int(h * 0.65), int(w * 0.08) : int(w * 0.22)] - hair_med, axis=-1)))
        spec["hairstyle"] = "long_flow" if side_hair < 42.0 else ("wavy" if float(np.std(crown)) > 26.0 else "short" if False else "undercut")

        # Deterministic portrait geometry sliders bounded cleanly in realistic human range [30..75]
        aspect = float(w) / max(float(h), 1.0)
        spec["jaw_width"] = round(max(25.0, min(80.0, 48.0 + (aspect - 0.85) * 30.0)), 1)
        spec["cheekbone_height"] = round(max(30.0, min(75.0, 42.0 + float(np.std(cheeks)) * 0.45)), 1)
        spec["eye_size"] = round(max(35.0, min(72.0, 46.0 + float(np.mean(eye_sat)) * 0.25)), 1)
        spec["freckles_density"] = round(max(0.0, min(65.0, max(0.0, float(np.std(cheeks)) - 14.0) * 1.4)), 1)
    else:
        # Pure-stdlib deterministic fallback when PIL/numpy unavailable (still rejects invalid magic/size above)
        h_int = int(digest[:8], 16)
        spec["skin_melanin"] = round((h_int % 85) + 5.0, 1)
        spec["hair_color"] = HAIR_COLORS[(h_int >> 4) % len(HAIR_COLORS)]
        spec["eye_color"] = EYE_COLORS[(h_int >> 8) % len(EYE_COLORS)]

    norm = validate_and_normalize_avatar(
        {**spec, "world_id": wid},
        enforce_world_scope=True,
        policy=pol,
        unlocked_pets=unlocked_pets,
    )
    photo_analysis = {
        "schema": "cereworld.photo_to_avatar/1",
        "raw_photo_retained": False,
        "photo_sha256": digest[:16],
        "detected_format": fmt,
        "image_size": list(orig_size),
        "face_detected": face_detected,
        "likeness_mode": eff_mode,
        "extracted": {
            "skin_rgb_median": [round(x, 1) for x in skin_rgb],
            "hair_rgb_median": [round(x, 1) for x in hair_rgb],
            "eye_rgb_median": [round(x, 1) for x in eye_rgb],
            "skin_melanin": norm["skin_melanin"],
            "skin_undertone": norm["skin_undertone"],
            "hair_color": norm["hair_color"],
            "eye_color": norm["eye_color"],
            "facial_hair": norm["facial_hair"],
        },
        "world_scoped_wardrobe": norm["wardrobe"],
    }
    return norm, photo_analysis


def compile_runtime_avatar(
    spec: dict[str, Any],
    *,
    policy: dict[str, Any] | None = None,
    unlocked_pets: set[str] | list[str] | tuple[str, ...] | None = None,
    photo_analysis: dict[str, Any] | None = None,
) -> dict[str, Any]:
    norm = validate_and_normalize_avatar(spec, enforce_world_scope=True, policy=policy, unlocked_pets=unlocked_pets)
    pol = _normalize_policy(norm["world_id"], policy)
    voice = next((v for v in VOICES if v["id"] == norm["voice_id"]), VOICES[0])
    scale = round(norm["height_cm"] / 175.0, 4)
    morphs = {
        k: round(v / 100.0, 4)
        for k, v in norm.items()
        if isinstance(v, (int, float)) and k in {s["key"] for s in BODY_SLIDERS + FACIAL_SLIDERS}
    }
    id_anchor: dict[str, Any] = {
        "avatar_id": hashlib.sha256(json.dumps(norm, sort_keys=True).encode()).hexdigest()[:16],
        "name": norm["name"],
        "world_id": norm["world_id"],
        "origin": norm["origin"],
        "voice_id": norm["voice_id"],
        "eye_color": norm["eye_color"],
        "hair_color": norm["hair_color"],
    }
    if isinstance(photo_analysis, dict):
        id_anchor["photo_likeness_anchor"] = {
            "photo_sha256": photo_analysis.get("photo_sha256", ""),
            "likeness_mode": photo_analysis.get("likeness_mode", "world_matched"),
            "raw_photo_retained": False,
        }
    return {
        "schema": "cereworld.runtime_avatar/2",
        "avatar": norm,
        "world_policy": pol,
        "art_assets": resolve_avatar_art_assets(norm, enforce_world_scope=False),
        "playerRig": {
            "scale": scale,
            "morphTargets": morphs,
            "dye": {"primary": norm["primary_dye"], "secondary": norm["secondary_dye"], "accent": norm["accent_dye"]},
            "wardrobe": norm["wardrobe"],
            "hairstyle": norm["hairstyle"],
            "hairColor": norm["hair_color"],
            "eyeColor": norm["eye_color"],
            "fabricFinish": norm["fabric_finish"],
            "weatherLayers": norm["weather_layers"],
            "headgear": norm["headgear"],
            "eyewear": norm["eyewear"],
            "backpack": norm["backpack"],
            "footwear": norm["footwear"],
            "handProp": norm["hand_prop"],
            "companionPet": norm["companion_pet"],
            "scarPattern": norm["scar_pattern"],
            "previewEmote": norm["preview_emote"],
        },
        "sensory_v6": {
            "identity_lock_anchor": id_anchor,
            "arkit52_baseline": {
                f"blendshape_{i:02d}": round(
                    norm.get(
                        [
                            "jaw_width",
                            "chin_prominence",
                            "cheekbone_height",
                            "nose_bridge",
                            "nose_width",
                            "brow_ridge",
                            "eye_size",
                            "eye_tilt",
                            "lip_fullness",
                            "freckles_density",
                        ][i % 10],
                        50,
                    )
                    / 100.0,
                    4,
                )
                for i in range(52)
            },
            "voice": voice,
        },
    }


def _self_test() -> None:
    assert len(get_avatar_creator_catalog()["hairstyles"]) >= 16
    assert len(get_avatar_creator_catalog()["wardrobes"]) >= 24
    assert len(get_avatar_creator_catalog()["footwear"]) >= 10
    assert len(get_avatar_creator_catalog()["hand_props"]) >= 10
    # World gating check: cyber_suit blocked in aethergate_frontier, allowed in neon_harbor
    ag = validate_and_normalize_avatar({"world_id": "aethergate_frontier", "wardrobe": "cyber_suit", "companion_pet": "ironhaven_hound"})
    assert ag["wardrobe"] == "aqueduct_warden_cloak"
    assert ag["companion_pet"] == "none"  # earn_in_world until unlocked
    nh = validate_and_normalize_avatar({"world_id": "neon_harbor", "wardrobe": "cyber_suit", "companion_pet": "cyber_stray_cat"})
    assert nh["wardrobe"] == "cyber_suit"
    assert nh["companion_pet"] == "cyber_stray_cat"  # hybrid starter pet
    assert validate_and_normalize_avatar({"height_cm": 999, "age_years": 5})["height_cm"] == 205
    assert decode_dna_code(encode_dna_code(randomize_avatar(seed=1)))["world_id"] == "aethergate_frontier"
    assert generate_from_prompt("red hair, blue eyes, scarred knight_plate, 30 years old")["hair_color"] == "red"
    print("cereworld_avatar_creator v2 self-test OK")


if __name__ == "__main__":
    import sys

    if "--self-test" in sys.argv:
        _self_test()
    else:
        print(json.dumps(get_avatar_creator_catalog(), indent=2))
