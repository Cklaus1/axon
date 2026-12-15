#!/usr/bin/env python3
"""CereWorld 8-World Bespoke 3D Feature Placement & Authored Content Manifests + Gate 50 Audit.

Every Layer 1-6 AAA system is physically placed at curated, non-overlapping 3D
coordinates with biome-authentic architecture, themed NPCs, quests, items, lore,
and interactive hooks across ALL 8 CereWorlds:
  1. aethergate_frontier   5. sunken_catacombs
  2. neon_harbor           6. taste_arena
  3. zen_sanctuary         7. founders_campus
  4. sunset_speedway       8. chat_sandbox
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
RENDERER_PATH = THIS_DIR / "cereworld_three_pbr_renderer.py"
MEL_COUNCIL_AUDIT_REPORT_PATH = Path(
    "/var/lib/axon-forge/benchmarks/gameworldbench/mel_8world_audit/audit_report.json"
)

ALL_8_WORLDS: tuple[str, ...] = (
    "aethergate_frontier",
    "neon_harbor",
    "zen_sanctuary",
    "sunset_speedway",
    "sunken_catacombs",
    "taste_arena",
    "founders_campus",
    "chat_sandbox",
)

REQUIRED_12_CATEGORIES: tuple[str, ...] = (
    "walkable_interiors",
    "shatterables",
    "mutation_landmark",
    "traversal_anchors",
    "minigame_station",
    "workshop_turntable",
    "dungeon_boss_portal",
    "commerce_social_kiosks",
    "ecology_herd_spawns",
    "async_signposts",
    "companion_camp",
    "cold_open_beacon",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _ring_pos(origin: list[float], dx: float, dy: float, dz: float) -> list[float]:
    return [round(origin[0] + dx, 2), round(origin[1] + dy, 2), round(origin[2] + dz, 2)]


def _build_world_manifest(
    *,
    world_id: str,
    title: str,
    arrival_origin: list[float],
    palette: dict[str, str],
    interiors: list[dict[str, Any]],
    shatter_kind: str,
    shatter_element: str,
    shatter_loot: str,
    mutation: dict[str, Any],
    traversal_mode: str,
    traversal_names: tuple[str, str, str],
    minigame: dict[str, Any],
    workshop: dict[str, Any],
    portal: dict[str, Any],
    kiosk_names: tuple[str, str, str],
    ecology_species: tuple[str, str],
    signpost_hints: tuple[str, str, str],
    companions: list[dict[str, Any]],
    cold_open_mode: str,
    sdk_template: str,
    bespoke_items: list[dict[str, Any]],
    bespoke_quests: list[dict[str, Any]],
) -> dict[str, Any]:
    o = arrival_origin
    # Carefully spaced scenic ring around arrival camera (clear center sightline, >=4.2m between major landmarks)
    interior_offsets = [(-13.5, 0.0, -10.0), (13.5, 0.0, -10.0)]
    placed_interiors = []
    for idx, spec in enumerate(interiors[:2]):
        dx, dy, dz = interior_offsets[idx]
        placed_interiors.append({
            **spec,
            "pos": _ring_pos(o, dx, dy, dz),
            "size": [7.5, 3.6, 7.5],
            "wall_hex": spec.get("wall_hex", palette["stone"]),
            "accent_hex": spec.get("accent_hex", palette["accent"]),
        })

    shatter_offsets = [
        (-5.5, 0.45, -5.5), (-4.0, 0.45, -7.2), (5.5, 0.45, -5.5),
        (4.0, 0.45, -7.2), (-6.8, 0.45, -14.5), (6.8, 0.45, -14.5),
    ]
    shatterables = [
        {
            "id": f"{world_id}_break_{i + 1}",
            "kind": shatter_kind,
            "pos": _ring_pos(o, dx, dy, dz),
            "element_tag": shatter_element,
            "loot_item": shatter_loot,
            "xp_reward": 25 + i * 5,
            "color_hex": palette["wood"] if i % 2 == 0 else palette["accent"],
        }
        for i, (dx, dy, dz) in enumerate(shatter_offsets)
    ]

    mutation_placed = {
        **mutation,
        "pos": _ring_pos(o, 0.0, 0.0, -22.0),
        "color_hex": palette["emissive"],
    }

    trav_offsets = [(-9.5, 2.4, -4.0), (9.5, 2.4, -4.0), (0.0, 3.0, -15.5)]
    traversal_anchors = [
        {
            "id": f"{world_id}_trav_{i + 1}",
            "name": traversal_names[i],
            "mode": traversal_mode,
            "pos": _ring_pos(o, dx, dy, dz),
            "color_hex": palette["emissive"],
        }
        for i, (dx, dy, dz) in enumerate(trav_offsets)
    ]

    minigame_placed = {
        **minigame,
        "pos": _ring_pos(o, -10.5, 0.0, 4.5),
        "accent_hex": palette["accent"],
    }
    workshop_placed = {
        **workshop,
        "pos": _ring_pos(o, 10.5, 0.0, 4.5),
        "accent_hex": palette["emissive"],
    }
    portal_placed = {
        **portal,
        "pos": _ring_pos(o, 0.0, 0.0, -29.5),
        "color_hex": palette["emissive"],
    }

    kiosk_specs = [
        ("escrow_auction", kiosk_names[0], (-17.5, 0.0, 1.5)),
        ("guild_hall", kiosk_names[1], (17.5, 0.0, 1.5)),
        ("player_housing", kiosk_names[2], (0.0, 0.0, 14.5)),
    ]
    commerce_social_kiosks = [
        {
            "id": f"{world_id}_kiosk_{kind}",
            "kind": kind,
            "name": kname,
            "pos": _ring_pos(o, dx, dy, dz),
            "accent_hex": palette["accent"],
        }
        for kind, kname, (dx, dy, dz) in kiosk_specs
    ]

    ecology_herd_spawns = [
        {
            "id": f"{world_id}_herd_prey",
            "species": ecology_species[0],
            "role": "prey_herd",
            "pos": _ring_pos(o, -18.5, 0.5, -18.5),
            "count": 4,
            "color_hex": palette["accent"],
        },
        {
            "id": f"{world_id}_herd_pred",
            "species": ecology_species[1],
            "role": "apex_patrol",
            "pos": _ring_pos(o, 18.5, 0.5, -18.5),
            "count": 3,
            "color_hex": palette["emissive"],
        },
    ]

    sign_offsets = [(-4.2, 0.2, 3.2), (4.2, 0.2, 3.2), (0.0, 0.2, -9.5)]
    async_signposts = [
        {
            "id": f"{world_id}_sign_{i + 1}",
            "author": f"Mel_Explorer_{i + 1}",
            "hint": signpost_hints[i],
            "pos": _ring_pos(o, dx, dy, dz),
            "color_hex": palette["emissive"],
        }
        for i, (dx, dy, dz) in enumerate(sign_offsets)
    ]

    companion_camp = {
        "id": f"{world_id}_companion_camp",
        "name": f"{title} Companion Camp",
        "pos": _ring_pos(o, -6.5, 0.0, 9.8),
        "companions": companions,
        "accent_hex": palette["accent"],
    }

    cold_open_beacon = {
        "id": f"{world_id}_cold_open_beacon",
        "name": f"{title} 60s Peak Fantasy Launch",
        "cold_open_mode": cold_open_mode,
        "pos": _ring_pos(o, 6.5, 0.0, 9.8),
        "creator_sdk_terminal": {
            "id": f"{world_id}_sdk_terminal",
            "name": f"{title} Creator SDK & World Lab",
            "template": sdk_template,
            "pos": _ring_pos(o, 14.5, 0.0, 11.2),
        },
        "color_hex": palette["emissive"],
    }

    return {
        "schema": "cereworld.world_feature_placement.v1",
        "world_id": world_id,
        "title": title,
        "arrival_origin": arrival_origin,
        "theme_palette": palette,
        "walkable_interiors": placed_interiors,
        "shatterables": shatterables,
        "mutation_landmark": mutation_placed,
        "traversal_anchors": traversal_anchors,
        "minigame_station": minigame_placed,
        "workshop_turntable": workshop_placed,
        "dungeon_boss_portal": portal_placed,
        "commerce_social_kiosks": commerce_social_kiosks,
        "ecology_herd_spawns": ecology_herd_spawns,
        "async_signposts": async_signposts,
        "companion_camp": companion_camp,
        "cold_open_beacon": cold_open_beacon,
        "bespoke_items": bespoke_items,
        "bespoke_quests": bespoke_quests,
    }


def _build_all_placements() -> dict[str, dict[str, Any]]:
    manifests = [
        _build_world_manifest(
            world_id="aethergate_frontier",
            title="Aethergate Frontier",
            arrival_origin=[0.0, 0.0, 0.0],
            palette={"primary": "#1e3a5f", "accent": "#f59e0b", "wood": "#7c4a21", "stone": "#3b4252", "emissive": "#38bdf8"},
            interiors=[
                {"id": "sable_forge", "name": "Sable's Runic Forge", "resident_npc": "Master Sable", "greeting": "Step inside the forge — the aqueduct steel sings when tempered in skyfire.", "interior_quest": "q_ag_forge_temper"},
                {"id": "tavern_hearth", "name": "Aethergate Tavern Hearth", "resident_npc": "Innkeeper Lyra", "greeting": "Warm cider by the hearth, traveler — and rumors of the Sky-Corsair raid.", "interior_quest": "q_ag_tavern_rumors"},
            ],
            shatter_kind="crate",
            shatter_element="wind_aether",
            shatter_loot="Aether Shard",
            mutation={"id": "ag_aqueduct_canal", "name": "Aethergate Aqueduct Canal", "visual_type": "aqueduct_water", "progress_default": 0.65, "description": "Restoring the aqueduct fills the dry marble canal with shimmering sky-blue water."},
            traversal_mode="glider_updraft",
            traversal_names=("West Wind Spire", "East Glider Tower", "Aqueduct Thermal Gate"),
            minigame={"id": "ag_tavern_dice", "name": "Frontier Tavern Dice & Cards", "game_type": "tavern_cards", "reward_title": "Cardsharp of the Gate"},
            workshop={"id": "ag_weapon_forge_table", "name": "Runic Blade Customization Turntable", "item_kind": "weapon"},
            portal={"id": "ag_citadel_portal", "name": "Sky-Citadel Co-Op Dungeon & Boss Rush", "boss_name": "Archon of the Rift", "cutscene_id": "aethergate_frontier_boss_intro"},
            kiosk_names=("Frontier Escrow Bazaar", "Aether Wardens Guild Banner", "Sky-Cottage Housing Portal"),
            ecology_species=("sky_stags", "rift_wolves"),
            signpost_hints=("Try [Q] near the Wind Spire to ride the glider updraft!", "Shatter the wooden crates by Sable's Forge for Aether Shards.", "Parry the Archon's overhead cleave for a 180-damage riposte!"),
            companions=[
                {"name": "Vaelen the Scout", "role": "Ranger", "banter": "Keep your eyes on the aqueduct ridges — rift wolves hunt at dusk."},
                {"name": "Talia the Arcanist", "role": "Spellblade", "banter": "If Vaelen walks into one more wind trap, I'm charging him potion rent."},
            ],
            cold_open_mode="skybridge_glider_drop",
            sdk_template="capture_the_flag",
            bespoke_items=[
                {"id": "ag_aether_blade", "name": "Skyfire Greatsword", "rarity": "epic"},
                {"id": "ag_warden_cloak", "name": "Aether Warden Cloak", "rarity": "rare"},
                {"id": "ag_glider_wings", "name": "Gilded Kite Glider", "rarity": "legendary"},
                {"id": "ag_forge_ember", "name": "Runic Temper Stone", "rarity": "uncommon"},
                {"id": "ag_hearth_cider", "name": "Spiced Hearth Cider", "rarity": "common"},
                {"id": "ag_archon_crest", "name": "Archon's Shattered Crown", "rarity": "mythic"},
            ],
            bespoke_quests=[
                {"id": "q_ag_forge_temper", "title": "Steel in the Hearth", "target_landmark": "sable_forge", "xp": 180},
                {"id": "q_ag_crate_smash", "title": "Salvage the Supply Crates", "target_landmark": "aethergate_frontier_break_1", "xp": 140},
                {"id": "q_ag_aqueduct_restore", "title": "Let the Aqueduct Flow", "target_landmark": "ag_aqueduct_canal", "xp": 320},
                {"id": "q_ag_tavern_duel", "title": "High Stakes at Tavern Dice", "target_landmark": "ag_tavern_dice", "xp": 160},
                {"id": "q_ag_archon_pantheon", "title": "Breach the Sky-Citadel Portal", "target_landmark": "ag_citadel_portal", "xp": 450},
            ],
        ),
        _build_world_manifest(
            world_id="neon_harbor",
            title="Neon Harbor",
            arrival_origin=[0.0, 0.0, 0.0],
            palette={"primary": "#0f172a", "accent": "#f43f5e", "wood": "#334155", "stone": "#1e293b", "emissive": "#06b6d4"},
            interiors=[
                {"id": "kuro_ramen", "name": "Kuro's Midnight Ramen", "resident_npc": "Chef Kuro", "greeting": "Rain's acidic tonight — grab a steaming bowl and listen to the syndicate chatter.", "interior_quest": "q_nh_kuro_broth"},
                {"id": "sera_clinic", "name": "Dr. Sera's Chrome Clinic", "resident_npc": "Dr. Sera Vance", "greeting": "Need reflex boosters calibrated? Step into the bay, keep your katana sheathed.", "interior_quest": "q_nh_chrome_sync"},
            ],
            shatter_kind="neon_barrel",
            shatter_element="emp_rain_shock",
            shatter_loot="Cyber Conduit Cell",
            mutation={"id": "nh_blackout_grid", "name": "Harbor Skyline Neon Relay", "visual_type": "neon_power_grid", "progress_default": 0.72, "description": "Restoring power relays lifts the Harbor blackout and ignites the cyan skyline."},
            traversal_mode="grapple_hook",
            traversal_names=("West Skybridge Pylon", "East Crane Grapple", "Harbor Overpass Anchor"),
            minigame={"id": "nh_synth_arcade", "name": "Retro Synthwave Arcade Cabinet", "game_type": "retro_arcade", "reward_title": "Neon High-Score Phantom"},
            workshop={"id": "nh_katana_bench", "name": "Cyber-Katana & Rig Turntable", "item_kind": "weapon"},
            portal={"id": "nh_vault_portal", "name": "Syndicate Data-Vault Raid Portal", "boss_name": "Chrome Oni MK-IV", "cutscene_id": "neon_harbor_boss_intro"},
            kiosk_names=("Undergrid Escrow Exchange", "Netrunner Guild Terminal", "Penthouse Loft Portal"),
            ecology_species=("courier_drones", "rogue_stalkers"),
            signpost_hints=("Hit [Q] toward the Cyan Skybridge Pylon to grapple across!", "Shatter Neon EMP Barrels in rain puddles for chain-shock bonus!", "Duck inside Kuro's Midnight Ramen to hear the indoor rain reverb."),
            companions=[
                {"name": "Jinx-09", "role": "Netrunner", "banter": "I just hijacked three syndicate billboards to display your score."},
                {"name": "Ren Takahashi", "role": "Street Samurai", "banter": "Less billboard graffiti, Jinx — watch the rooftop sniper angles."},
            ],
            cold_open_mode="rooftop_grapple_drop",
            sdk_template="prop_hunt",
            bespoke_items=[
                {"id": "nh_mono_katana", "name": "Monomolecular Cyber Katana", "rarity": "epic"},
                {"id": "nh_holo_jacket", "name": "Neon Harbor Holo-Jacket", "rarity": "legendary"},
                {"id": "nh_emp_cell", "name": "Overcharged EMP Cell", "rarity": "uncommon"},
                {"id": "nh_ramen_bowl", "name": "Kuro's Spicy Tonkotsu", "rarity": "common"},
                {"id": "nh_optic_visor", "name": "Kestrel Reflex Visor", "rarity": "rare"},
                {"id": "nh_oni_core", "name": "Chrome Oni Reactor Core", "rarity": "mythic"},
            ],
            bespoke_quests=[
                {"id": "q_nh_kuro_broth", "title": "Midnight Broth & Whispers", "target_landmark": "kuro_ramen", "xp": 180},
                {"id": "q_nh_emp_barrels", "title": "Short-Circuit the EMP Barrels", "target_landmark": "neon_harbor_break_1", "xp": 150},
                {"id": "q_nh_lift_blackout", "title": "Ignite the Harbor Neon Grid", "target_landmark": "nh_blackout_grid", "xp": 340},
                {"id": "q_nh_arcade_king", "title": "Beat the Retro Synth High Score", "target_landmark": "nh_synth_arcade", "xp": 170},
                {"id": "q_nh_oni_raid", "title": "Storm the Syndicate Data-Vault", "target_landmark": "nh_vault_portal", "xp": 480},
            ],
        ),
        _build_world_manifest(
            world_id="zen_sanctuary",
            title="Zen Sanctuary",
            arrival_origin=[0.0, 0.0, 0.0],
            palette={"primary": "#1f3a2e", "accent": "#f472b6", "wood": "#854d0e", "stone": "#475569", "emissive": "#fb7185"},
            interiors=[
                {"id": "koi_tea_pavilion", "name": "Koi Terrace Tea Pavilion", "resident_npc": "Master Haruto", "greeting": "Breathe with the cedar wind. Your tea is steeped while the koi circle.", "interior_quest": "q_zen_tea_ceremony"},
                {"id": "bell_shrine", "name": "Cloud Bell Meditation Shrine", "resident_npc": "Priestess Mei", "greeting": "Strike the bronze bell gently; the mountain spirits remember every kindness.", "interior_quest": "q_zen_bell_harmony"},
            ],
            shatter_kind="urn",
            shatter_element="blossom_gust",
            shatter_loot="Jade Tea Seal",
            mutation={"id": "zen_sakura_canopy", "name": "Grand Sakura Blossom Tree", "visual_type": "sakura_bloom", "progress_default": 0.78, "description": "Community harmony blooms the central sakura canopy in glowing pink petals."},
            traversal_mode="kite_glide",
            traversal_names=("Bamboo Wind Gate", "Waterfall Updraft Ring", "Shrine Cloud Perch"),
            minigame={"id": "zen_koi_fishing", "name": "Golden Koi Fishing Pier", "game_type": "koi_fishing", "reward_title": "Still-Water Angler"},
            workshop={"id": "zen_haori_loom", "name": "Silk Haori & Flute Craft Turntable", "item_kind": "cosmetic"},
            portal={"id": "zen_spirit_portal", "name": "Mist-Peak Spirit Trial Gate", "boss_name": "Kitsune of the Nine Bells", "cutscene_id": "zen_sanctuary_boss_intro"},
            kiosk_names=("Sanctuary Artisan Exchange", "Lantern Circle Guild Hall", "Hillside Tea-House Portal"),
            ecology_species=("golden_koi_deer", "mist_foxes"),
            signpost_hints=("Press [Q] at the Bamboo Wind Gate to catch the kite-gliding breeze.", "Fish at the Golden Koi Pier when the lanterns glow at dusk.", "Walk inside the Tea Pavilion for calm wooden acoustics."),
            companions=[
                {"name": "Sora the Flute-Keeper", "role": "Bard", "banter": "Listen — the bamboo stalks bend in rhythm with the waterfall."},
                {"name": "Kazuo the Stonecutter", "role": "Guardian", "banter": "A steady stance outlasts any storm, though I still admire Sora's melodies."},
            ],
            cold_open_mode="sakura_kite_glide",
            sdk_template="tower_defense",
            bespoke_items=[
                {"id": "zen_sakura_haori", "name": "Blossom Silk Haori", "rarity": "legendary"},
                {"id": "zen_jade_flute", "name": "Bamboo Wind Flute", "rarity": "epic"},
                {"id": "zen_koi_rod", "name": "Golden Lacquer Fishing Rod", "rarity": "rare"},
                {"id": "zen_tea_seal", "name": "Matcha Jade Seal", "rarity": "uncommon"},
                {"id": "zen_lantern_charm", "name": "Warm Paper Lantern", "rarity": "common"},
                {"id": "zen_kitsune_mask", "name": "Nine-Bell Kitsune Mask", "rarity": "mythic"},
            ],
            bespoke_quests=[
                {"id": "q_zen_tea_ceremony", "title": "First Steep at the Tea Pavilion", "target_landmark": "koi_tea_pavilion", "xp": 170},
                {"id": "q_zen_urn_relics", "title": "Clear the Mossy Clay Urns", "target_landmark": "zen_sanctuary_break_1", "xp": 130},
                {"id": "q_zen_sakura_bloom", "title": "Awaken the Grand Sakura Canopy", "target_landmark": "zen_sakura_canopy", "xp": 310},
                {"id": "q_zen_koi_catch", "title": "Golden Koi of the Terrace", "target_landmark": "zen_koi_fishing", "xp": 190},
                {"id": "q_zen_kitsune_trial", "title": "Ascend the Mist-Peak Spirit Gate", "target_landmark": "zen_spirit_portal", "xp": 440},
            ],
        ),
        _build_world_manifest(
            world_id="sunset_speedway",
            title="Sunset Speedway",
            arrival_origin=[4.6, 0.0, 8.2],
            palette={"primary": "#451a03", "accent": "#fb923c", "wood": "#9a3412", "stone": "#334155", "emissive": "#facc15"},
            interiors=[
                {"id": "pit_garage", "name": "Apex GT Pit Garage", "resident_npc": "Chief Mechanic Cruz", "greeting": "Pull into bay one! Tire pressure's dialed for the coastal hairpins.", "interior_quest": "q_ss_pit_tune"},
                {"id": "paddock_lounge", "name": "Sunset Paddock VIP Lounge", "resident_npc": "Race Director Elena", "greeting": "Your ghost lap is on the big board — ready to set a new track record?", "interior_quest": "q_ss_ghost_lap"},
            ],
            shatter_kind="crate",
            shatter_element="rubber_spark",
            shatter_loot="Nitro Octane Canister",
            mutation={"id": "ss_grandstand_arch", "name": "Sunset Grandstand Victory Arch", "visual_type": "speedway_arch_lights", "progress_default": 0.70, "description": "Community lap milestones ignite the golden grandstand stadium lights."},
            traversal_mode="nitro_drift_boost",
            traversal_names=("West Hairpin Apex Ring", "East Coastal Boost Chevron", "Chicane Nitro Gate"),
            minigame={"id": "ss_cone_gymkhana", "name": "Apex Cone Gymkhana Arena", "game_type": "cone_gymkhana", "reward_title": "Drift Sovereign"},
            workshop={"id": "ss_livery_turntable", "name": "3D Vehicle Livery & Aero Paint Bay", "item_kind": "vehicle"},
            portal={"id": "ss_gp_portal", "name": "Midnight Grand Prix Bracket Portal", "boss_name": "Phantom Apex GT-R", "cutscene_id": "sunset_speedway_boss_intro"},
            kiosk_names=("Paddock Parts Auction", "Drift Club Guild Garage", "Personal 6-Car Garage Portal"),
            ecology_species=("pace_drones", "intercept_racers"),
            signpost_hints=("Hit [Q] entering a turn for Nitro Drift Boost + haptic curb feedback!", "Customize metallic/pearlescent paint at the 3D Livery Paint Bay.", "Smash trackside Octane Crates to refuel boost!"),
            companions=[
                {"name": "Mateo Vega", "role": "Drift Spotter", "banter": "Late apex on turn three — trust the rear tires when the sun hits the asphalt!"},
                {"name": "Hana Sato", "role": "Aero Engineer", "banter": "Mateo calls every corner late; keep the GT3 wing angled and you'll shave two seconds."},
            ],
            cold_open_mode="cargo_airdrop_drive",
            sdk_template="capture_the_flag",
            bespoke_items=[
                {"id": "ss_pearlescent_coat", "name": "Solar-Flare Pearlescent Paint", "rarity": "legendary"},
                {"id": "ss_gt3_wing", "name": "Carbon GT3 Aero Wing", "rarity": "epic"},
                {"id": "ss_nitro_cell", "name": "High-Octane Nitro Canister", "rarity": "uncommon"},
                {"id": "ss_drift_tires", "name": "Apex Semi-Slick Tires", "rarity": "rare"},
                {"id": "ss_checkered_gloves", "name": "Paddock Racing Gloves", "rarity": "common"},
                {"id": "ss_phantom_chassis", "name": "Phantom Apex Hyper-Chassis", "rarity": "mythic"},
            ],
            bespoke_quests=[
                {"id": "q_ss_pit_tune", "title": "Dial In at Apex Pit Garage", "target_landmark": "pit_garage", "xp": 180},
                {"id": "q_ss_octane_smash", "title": "Collect Trackside Octane Crates", "target_landmark": "sunset_speedway_break_1", "xp": 140},
                {"id": "q_ss_light_grandstand", "title": "Ignite the Grandstand Arch", "target_landmark": "ss_grandstand_arch", "xp": 320},
                {"id": "q_ss_gymkhana_gold", "title": "Clear Apex Cone Gymkhana", "target_landmark": "ss_cone_gymkhana", "xp": 200},
                {"id": "q_ss_phantom_duel", "title": "Challenge the Phantom Apex Portal", "target_landmark": "ss_gp_portal", "xp": 460},
            ],
        ),
        _build_world_manifest(
            world_id="sunken_catacombs",
            title="Sunken Catacombs",
            arrival_origin=[0.0, 0.0, 0.0],
            palette={"primary": "#1c1917", "accent": "#f97316", "wood": "#57534e", "stone": "#292524", "emissive": "#a855f7"},
            interiors=[
                {"id": "torchbearer_camp", "name": "Torchbearer Base Camp", "resident_npc": "Warden Orin", "greeting": "Keep your torch high — oil slicks ignite fast down in the flooded nave.", "interior_quest": "q_sc_torch_oath"},
                {"id": "relic_vault", "name": "Obsidian Relic Vault", "resident_npc": "Archivist Nessa", "greeting": "Every urn down here hides either ancient lore or a restless guardian.", "interior_quest": "q_sc_vault_codex"},
            ],
            shatter_kind="urn",
            shatter_element="oil_fire_ignite",
            shatter_loot="Obsidian Relic Shard",
            mutation={"id": "sc_abyssal_seal", "name": "Abyssal Rift Seal Obelisk", "visual_type": "rift_seal_crystal", "progress_default": 0.60, "description": "Purifying the obelisk calms the flooded catacombs and unveils secret alcoves."},
            traversal_mode="swim_dive_dash",
            traversal_names=("West Flooded Dive Ring", "East Vault Grapple Ledge", "Abyssal Current Portal"),
            minigame={"id": "sc_runic_puzzle", "name": "Runic Crypt Seal Pedestal", "game_type": "crypt_runes", "reward_title": "Keeper of the Sunken Seal"},
            workshop={"id": "sc_relic_anvil", "name": "Obsidian Weapon & Shield Anvil", "item_kind": "weapon"},
            portal={"id": "sc_pantheon_portal", "name": "Abyssal Boss Rush Pantheon", "boss_name": "Malakor the Drowned King", "cutscene_id": "sunken_catacombs_boss_intro"},
            kiosk_names=("Crypt Relic Auction", "Delvers Guild Banner", "Sanctum Vault Housing Portal"),
            ecology_species=("glow_beetles", "crypt_wyrms"),
            signpost_hints=("Watch for wall-occluded ambushes — use Visual Sound Radar [V]!", "Shatter Crypt Urns to uncover Obsidian Relic Shards & lore.", "Parry Malakor's Phase-2 shockwave when the violet ring flashes!"),
            companions=[
                {"name": "Bram the Torchbearer", "role": "Paladin", "banter": "Stay inside my lantern radius — the cavern reverb hides footsteps."},
                {"name": "Vespera", "role": "Shadow Rogue", "banter": "Or let me scout ahead in the dark while Bram illuminates every trap."},
            ],
            cold_open_mode="crypt_descent_plunge",
            sdk_template="custom_boss",
            bespoke_items=[
                {"id": "sc_obsidian_cleaver", "name": "Obsidian Parry Cleaver", "rarity": "epic"},
                {"id": "sc_drowned_aegis", "name": "Aegis of the Flooded Nave", "rarity": "legendary"},
                {"id": "sc_relic_shard", "name": "Glowing Obsidian Shard", "rarity": "uncommon"},
                {"id": "sc_torch_oil", "name": "Alchemist Fire Flask", "rarity": "common"},
                {"id": "sc_delver_hood", "name": "Crypt Delver Mantle", "rarity": "rare"},
                {"id": "sc_malakor_signet", "name": "Drowned King's Signet", "rarity": "mythic"},
            ],
            bespoke_quests=[
                {"id": "q_sc_torch_oath", "title": "Light the Torchbearer Camp", "target_landmark": "torchbearer_camp", "xp": 190},
                {"id": "q_sc_urn_hunt", "title": "Shatter the Cursed Crypt Urns", "target_landmark": "sunken_catacombs_break_1", "xp": 160},
                {"id": "q_sc_seal_obelisk", "title": "Purify the Abyssal Seal Obelisk", "target_landmark": "sc_abyssal_seal", "xp": 350},
                {"id": "q_sc_rune_cipher", "title": "Solve the Runic Crypt Pedestal", "target_landmark": "sc_runic_puzzle", "xp": 180},
                {"id": "q_sc_malakor_boss", "title": "Defeat Malakor in the Pantheon", "target_landmark": "sc_pantheon_portal", "xp": 500},
            ],
        ),
        _build_world_manifest(
            world_id="taste_arena",
            title="Taste Arena",
            arrival_origin=[0.0, 0.0, 0.0],
            palette={"primary": "#3b1725", "accent": "#f59e0b", "wood": "#92400e", "stone": "#44403c", "emissive": "#fb7185"},
            interiors=[
                {"id": "master_pantry", "name": "Grand Master Pantry", "resident_npc": "Chef Amara", "greeting": "Fresh saffron, roasted chilies, and volcanic salt — pick your winning flavor!", "interior_quest": "q_ta_pantry_blend"},
                {"id": "tasting_gallery", "name": "Critics' Tasting Gallery", "resident_npc": "Sommelier Remy", "greeting": "Our judges score silhouette, aroma, and presentation — dazzle the arena.", "interior_quest": "q_ta_critic_plate"},
            ],
            shatter_kind="crate",
            shatter_element="spice_burst",
            shatter_loot="Golden Saffron Pod",
            mutation={"id": "ta_hearth_spire", "name": "Golden Culinary Hearth Spire", "visual_type": "hearth_flame_spire", "progress_default": 0.68, "description": "Community recipes ignite the grand culinary hearth with warm golden embers."},
            traversal_mode="spice_spring_leap",
            traversal_names=("West Spice Spring", "East Hearth Updraft", "Gallery Balcony Jump"),
            minigame={"id": "ta_wok_rhythm", "name": "Flame Wok Rhythm Bar", "game_type": "wok_rhythm", "reward_title": "Iron Wok Virtuoso"},
            workshop={"id": "ta_plating_table", "name": "3D Signature Dish & Apron Studio", "item_kind": "cosmetic"},
            portal={"id": "ta_showdown_portal", "name": "Iron Chef Boss Showdown Stage", "boss_name": "Grand Maître Ignis", "cutscene_id": "taste_arena_boss_intro"},
            kiosk_names=("Spice Market Escrow", "Culinary Guild Kitchen", "Private Bistro Housing Portal"),
            ecology_species=("forager_sprites", "spice_drakes"),
            signpost_hints=("Smash Spice Crates for rare Golden Saffron Pods!", "Test your timing at the Flame Wok Rhythm Bar!", "Visit Chef Amara inside the Grand Master Pantry for secret recipes."),
            companions=[
                {"name": "Marco the Sous-Chef", "role": "Flambé Striker", "banter": "Don't burn the garlic — high heat, fast wrist, clean finish!"},
                {"name": "Yuki the Patissier", "role": "Frost Alchemist", "banter": "Marco solves everything with fire; a balanced dish needs cool precision too."},
            ],
            cold_open_mode="hearth_colosseum_rush",
            sdk_template="tower_defense",
            bespoke_items=[
                {"id": "ta_damascus_cleaver", "name": "Damascus Chef Cleaver", "rarity": "epic"},
                {"id": "ta_gold_apron", "name": "Michelin Star Silk Apron", "rarity": "legendary"},
                {"id": "ta_saffron_pod", "name": "Golden Saffron Pod", "rarity": "uncommon"},
                {"id": "ta_truffle_oil", "name": "Black Truffle Reduction", "rarity": "rare"},
                {"id": "ta_hearth_bread", "name": "Warm Sourdough Loaf", "rarity": "common"},
                {"id": "ta_ignis_ladle", "name": "Maître Ignis Flame Ladle", "rarity": "mythic"},
            ],
            bespoke_quests=[
                {"id": "q_ta_pantry_blend", "title": "Stock the Master Pantry", "target_landmark": "master_pantry", "xp": 170},
                {"id": "q_ta_spice_crates", "title": "Crack the Imported Spice Crates", "target_landmark": "taste_arena_break_1", "xp": 140},
                {"id": "q_ta_hearth_ignite", "title": "Fuel the Golden Hearth Spire", "target_landmark": "ta_hearth_spire", "xp": 300},
                {"id": "q_ta_wok_combo", "title": "Perfect Combo at the Flame Wok", "target_landmark": "ta_wok_rhythm", "xp": 180},
                {"id": "q_ta_ignis_duel", "title": "Step onto the Iron Chef Stage", "target_landmark": "ta_showdown_portal", "xp": 430},
            ],
        ),
        _build_world_manifest(
            world_id="founders_campus",
            title="Venture City — Founders Campus",
            arrival_origin=[0.0, 0.0, 0.0],
            palette={"primary": "#0c2240", "accent": "#38bdf8", "wood": "#78350f", "stone": "#334155", "emissive": "#22d3ee"},
            interiors=[
                {"id": "demo_day_hall", "name": "Demo Day Auditorium Studio", "resident_npc": "Host Maya Chen", "greeting": "Welcome to Demo Day! Step up to the glass podium — investors are listening in 3D.", "interior_quest": "q_fc_first_pitch"},
                {"id": "mentor_pod_alpha", "name": "Soundproof Mentor Pod Alpha", "resident_npc": "Partner Marcus Sterling", "greeting": "Private acoustics engaged. Give me your 60-second thesis and moat.", "interior_quest": "q_fc_mentor_review"},
            ],
            shatter_kind="crate",
            shatter_element="prototype_spark",
            shatter_loot="Hardware DevKit Chip",
            mutation={"id": "fc_launch_tower", "name": "Venture Launch Beacon Tower", "visual_type": "venture_launch_tower", "progress_default": 0.75, "description": "Community shipped demos illuminate the waterfront Launch Beacon Tower."},
            traversal_mode="sky_zip_rail",
            traversal_names=("West Campus Zip Pylon", "Bayfront Sky-Rail", "Rooftop Helipad Jump"),
            minigame={"id": "fc_pitch_trivia", "name": "Startup Pitch Trivia Podium", "game_type": "pitch_trivia", "reward_title": "Unicorn Strategist"},
            workshop={"id": "fc_proto_fab", "name": "3D Hardware Prototype & EV Studio", "item_kind": "vehicle"},
            portal={"id": "fc_pitchoff_portal", "name": "Series-A Pitch-Off Bracket Arena", "boss_name": "The Skeptical Mega-VC", "cutscene_id": "founders_campus_boss_intro"},
            kiosk_names=("Founder Equity & Swag Exchange", "Builders Syndicate Hall", "Founder Penthouse Portal"),
            ecology_species=("delivery_bots", "pitch_sharks"),
            signpost_hints=("Walk into Soundproof Mentor Pod Alpha for private acoustic coaching!", "Hit [Q] to zip along the waterfront Campus Sky-Rail.", "Test your startup reflexes at the Pitch Trivia Podium!"),
            companions=[
                {"name": "Dev Patel", "role": "Systems Architect", "banter": "Latency is down to 12ms — let's show the live demo on the big screen!"},
                {"name": "Claire Laurent", "role": "Product Designer", "banter": "Make sure the first three seconds tell the story before we show a single chart."},
            ],
            cold_open_mode="waterfront_ev_arrival",
            sdk_template="prop_hunt",
            bespoke_items=[
                {"id": "fc_founder_hoodie", "name": "Venture City Platinum Hoodie", "rarity": "legendary"},
                {"id": "fc_devkit_chip", "name": "Quantum DevKit Chip", "rarity": "uncommon"},
                {"id": "fc_pitch_clicker", "name": "Holographic Deck Clicker", "rarity": "rare"},
                {"id": "fc_espresso_cup", "name": "Bayfront Double Espresso", "rarity": "common"},
                {"id": "fc_ev_coupe_trim", "name": "Aero-Glass EV Trim", "rarity": "epic"},
                {"id": "fc_unicorn_trophy", "name": "Demo Day Golden Trophy", "rarity": "mythic"},
            ],
            bespoke_quests=[
                {"id": "q_fc_first_pitch", "title": "Take the Demo Day Stage", "target_landmark": "demo_day_hall", "xp": 180},
                {"id": "q_fc_unbox_kits", "title": "Unpack the Hardware DevKits", "target_landmark": "founders_campus_break_1", "xp": 140},
                {"id": "q_fc_light_tower", "title": "Power the Venture Launch Tower", "target_landmark": "fc_launch_tower", "xp": 320},
                {"id": "q_fc_trivia_win", "title": "Ace Startup Pitch Trivia", "target_landmark": "fc_pitch_trivia", "xp": 170},
                {"id": "q_fc_series_a_arena", "title": "Enter the Series-A Pitch-Off", "target_landmark": "fc_pitchoff_portal", "xp": 450},
            ],
        ),
        _build_world_manifest(
            world_id="chat_sandbox",
            title="Make New Friends — Aria's Social Lounge",
            arrival_origin=[0.0, 0.0, 0.0],
            palette={"primary": "#2e1065", "accent": "#c084fc", "wood": "#7c2d12", "stone": "#312e81", "emissive": "#f472b6"},
            interiors=[
                {"id": "aria_welcome_lounge", "name": "Aria's Private Welcome Lounge", "resident_npc": "Aria", "greeting": "Hey! I'm Aria — your private friend here. Chat with me anytime, or tap Find New People whenever you want to meet someone new!", "interior_quest": "q_cs_meet_aria"},
                {"id": "polyglot_cafe", "name": "Polyglot Language Cafe", "resident_npc": "Barista Mateo", "greeting": "Hola, Konnichiwa, Bonjour! Practice any of 30 languages live with real accents.", "interior_quest": "q_cs_polyglot_hello"},
            ],
            shatter_kind="urn",
            shatter_element="confetti_spark",
            shatter_loot="Friendship Confetti Token",
            mutation={"id": "cs_lantern_tree", "name": "Global Friendship Lantern Tree", "visual_type": "friendship_lantern_tree", "progress_default": 0.80, "description": "Every new friendship and language exchange hangs another glowing lantern on the plaza tree."},
            traversal_mode="starlight_hop",
            traversal_names=("West Lounge Float Pad", "East Pier Starlight Ring", "Amphitheater Bounce Arch"),
            minigame={"id": "cs_icebreaker_wheel", "name": "Polyglot Icebreaker Wheel", "game_type": "icebreaker_wheel", "reward_title": "Global Connector"},
            workshop={"id": "cs_avatar_mirror", "name": "3D Avatar Style & Emote Turntable", "item_kind": "cosmetic"},
            portal={"id": "cs_random_match_portal", "name": "Find New People & Invite Link Portal", "boss_name": "Grand Polyglot Jam Host", "cutscene_id": "chat_sandbox_boss_intro"},
            kiosk_names=("Emote & Gift Exchange", "Social Circles Guild Board", "Personal Hangout Loft Portal"),
            ecology_species=("lantern_fireflies", "puzzle_owls"),
            signpost_hints=("Meet Aria inside her Welcome Lounge — her memories stay 100% private to you!", "Step into the Polyglot Language Cafe to practice Spanish, Japanese, Korean, or French!", "Use the Find New People Portal or share an Invite Link to bring friends right here."),
            companions=[
                {"name": "Aria", "role": "Personal Companion", "banter": "Want to practice a new language at the cafe or spin the Icebreaker Wheel?"},
                {"name": "Leo the Acoustic DJ", "role": "Lounge Host", "banter": "I queued up warm lo-fi stems — whenever a group gathers, the whole pier lights up."},
            ],
            cold_open_mode="starlight_plaza_welcome",
            sdk_template="prop_hunt",
            bespoke_items=[
                {"id": "cs_polyglot_badge", "name": "Babel-Fish Polyglot Pin", "rarity": "epic"},
                {"id": "cs_starlight_scarf", "name": "Starlight Lounge Scarf", "rarity": "legendary"},
                {"id": "cs_confetti_token", "name": "Friendship Confetti Token", "rarity": "uncommon"},
                {"id": "cs_matcha_latte", "name": "Cafe Matcha Latte", "rarity": "common"},
                {"id": "cs_acoustic_guitar", "name": "Pier Acoustic Guitar", "rarity": "rare"},
                {"id": "cs_aurora_crown", "name": "Global Connector Halo", "rarity": "mythic"},
            ],
            bespoke_quests=[
                {"id": "q_cs_meet_aria", "title": "Say Hello in Aria's Lounge", "target_landmark": "aria_welcome_lounge", "xp": 160},
                {"id": "q_cs_confetti_urns", "title": "Pop the Party Confetti Lanterns", "target_landmark": "chat_sandbox_break_1", "xp": 120},
                {"id": "q_cs_light_tree", "title": "Hang a Lantern on the Friendship Tree", "target_landmark": "cs_lantern_tree", "xp": 280},
                {"id": "q_cs_icebreaker_spin", "title": "Spin the Polyglot Icebreaker Wheel", "target_landmark": "cs_icebreaker_wheel", "xp": 150},
                {"id": "q_cs_random_match", "title": "Step Through the Find New People Portal", "target_landmark": "cs_random_match_portal", "xp": 360},
            ],
        ),
    ]
    return {m["world_id"]: m for m in manifests}


WORLD_FEATURE_PLACEMENTS: dict[str, dict[str, Any]] = _build_all_placements()


def get_world_feature_placement(world_id: str) -> dict[str, Any]:
    wid = str(world_id or "").strip()
    if wid not in WORLD_FEATURE_PLACEMENTS:
        raise KeyError(f"unknown_world_id:{wid}")
    return WORLD_FEATURE_PLACEMENTS[wid]


def list_all_world_placements() -> dict[str, Any]:
    return {
        "ok": True,
        "schema": "cereworld.world_feature_placement_list.v1",
        "worlds_count": len(WORLD_FEATURE_PLACEMENTS),
        "worlds": {
            wid: {
                "title": m["title"],
                "categories": len(REQUIRED_12_CATEGORIES),
                "walkable_interiors": len(m["walkable_interiors"]),
                "shatterables": len(m["shatterables"]),
                "traversal_anchors": len(m["traversal_anchors"]),
                "bespoke_quests": len(m["bespoke_quests"]),
                "bespoke_items": len(m["bespoke_items"]),
            }
            for wid, m in WORLD_FEATURE_PLACEMENTS.items()
        },
    }


def validate_placement_geometry(world_id: str) -> dict[str, Any]:
    """Verify all 12 categories present, bespoke content depth, and zero major-structure collisions."""
    m = get_world_feature_placement(world_id)
    missing_cats = [c for c in REQUIRED_12_CATEGORIES if not m.get(c)]

    major_points: list[tuple[str, list[float]]] = []
    for it in m.get("walkable_interiors") or []:
        major_points.append((it["id"], it["pos"]))
    major_points.append((m["mutation_landmark"]["id"], m["mutation_landmark"]["pos"]))
    major_points.append((m["minigame_station"]["id"], m["minigame_station"]["pos"]))
    major_points.append((m["workshop_turntable"]["id"], m["workshop_turntable"]["pos"]))
    major_points.append((m["dungeon_boss_portal"]["id"], m["dungeon_boss_portal"]["pos"]))
    for k in m.get("commerce_social_kiosks") or []:
        major_points.append((k["id"], k["pos"]))
    major_points.append((m["companion_camp"]["id"], m["companion_camp"]["pos"]))
    major_points.append((m["cold_open_beacon"]["id"], m["cold_open_beacon"]["pos"]))

    min_sep = 999.0
    collisions: list[str] = []
    for i in range(len(major_points)):
        id_a, pa = major_points[i]
        for j in range(i + 1, len(major_points)):
            id_b, pb = major_points[j]
            d = math.sqrt((pa[0] - pb[0]) ** 2 + (pa[2] - pb[2]) ** 2)
            if d < min_sep:
                min_sep = d
            if d < 3.5:
                collisions.append(f"{id_a}<->{id_b}:{d:.2f}m")

    quests_ok = len(m.get("bespoke_quests") or []) >= 5
    items_ok = len(m.get("bespoke_items") or []) >= 6
    interiors_ok = len(m.get("walkable_interiors") or []) >= 2
    shatter_ok = len(m.get("shatterables") or []) >= 6
    ok = (not missing_cats) and (not collisions) and quests_ok and items_ok and interiors_ok and shatter_ok
    return {
        "ok": ok,
        "world_id": world_id,
        "missing_categories": missing_cats,
        "major_landmarks": len(major_points),
        "min_pairwise_sep_m": round(min_sep, 2),
        "collisions": collisions,
        "bespoke_quests": len(m.get("bespoke_quests") or []),
        "bespoke_items": len(m.get("bespoke_items") or []),
    }


def run_gate50_audit(
    worlds: tuple[str, ...] = ALL_8_WORLDS,
    audit_report_path: Path = MEL_COUNCIL_AUDIT_REPORT_PATH,
) -> dict[str, Any]:
    """Gate 50 (Dim 67): 8-World Full In-Scene Feature Placement + Bespoke Content + Mel & Council Approval."""
    t0 = time.perf_counter()
    renderer_src = RENDERER_PATH.read_text(encoding="utf-8") if RENDERER_PATH.is_file() else ""
    hydrator_wired = (
        "__cereWorldFeatureHydrator" in renderer_src
        and "/feature-placements" in renderer_src
    )

    try:
        from cereworld_worldpack_config import DEFAULT_WORLDPACKS
    except Exception:
        DEFAULT_WORLDPACKS = {}

    mel_report: dict[str, Any] = {}
    if audit_report_path.is_file():
        try:
            mel_report = json.loads(audit_report_path.read_text(encoding="utf-8"))
        except Exception:
            mel_report = {}
    mel_per_world = mel_report.get("per_world") or {}

    per_world: dict[str, Any] = {}
    global_gaps: list[str] = []
    if not hydrator_wired:
        global_gaps.append("renderer_missing___cereWorldFeatureHydrator")

    for wid in worlds:
        wgaps: list[str] = []
        in_worldpack = wid in DEFAULT_WORLDPACKS
        if not in_worldpack:
            wgaps.append(f"world_missing_from_worldpack_config:{wid}")
        if wid in WORLD_FEATURE_PLACEMENTS:
            gv = validate_placement_geometry(wid)
        else:
            gv = {"ok": False, "missing_categories": list(REQUIRED_12_CATEGORIES), "collisions": []}
        if not gv["ok"]:
            wgaps.append(f"placement_validation_failed:{wid}")

        mr = mel_per_world.get(wid) or {}
        mel_approved = bool(mr.get("mel_approved"))
        council_approved = bool(mr.get("council_approved"))
        js_errors = int(mr.get("js_error_count", 1 if not mr else 0))
        interactive_ok = bool(mr.get("interactive_tests_ok"))

        if not mr:
            wgaps.append(f"mel_council_chrome_audit_missing:{wid}")
        else:
            if not mel_approved:
                wgaps.append(f"mel_not_approved:{wid}")
            if not council_approved:
                wgaps.append(f"council_not_approved:{wid}")
            if js_errors > 0:
                wgaps.append(f"chrome_js_errors:{wid}:{js_errors}")
            if not interactive_ok:
                wgaps.append(f"interactive_3d_tests_failed:{wid}")

        # Weighted honest score: 30% manifest/geometry/content + 20% renderer hydrator + 25% Mel Chrome approval + 25% Council Judge approval
        s_manifest = 30.0 if (in_worldpack and gv["ok"]) else 0.0
        s_hydrator = 20.0 if hydrator_wired else 0.0
        s_mel = 25.0 if (mel_approved and interactive_ok and js_errors == 0) else (10.0 if interactive_ok else 0.0)
        s_council = 25.0 if council_approved else 0.0
        score = round(s_manifest + s_hydrator + s_mel + s_council, 1)

        per_world[wid] = {
            "dim67_8world_placement_mel_council": score,
            "worldpack_registered": in_worldpack,
            "placement_geometry_ok": gv["ok"],
            "hydrator_wired": hydrator_wired,
            "mel_approved": mel_approved,
            "council_approved": council_approved,
            "interactive_tests_ok": interactive_ok,
            "js_error_count": js_errors,
            "mel_score_0_10": mr.get("mel_score_0_10"),
            "council_score_0_10": mr.get("council_score_0_10"),
            "gate_pass": score >= 90.0 and mel_approved and council_approved and js_errors == 0 and gv["ok"] and hydrator_wired,
            "honest_gaps": wgaps,
        }
        global_gaps.extend(wgaps)

    mean_score = round(
        sum(v["dim67_8world_placement_mel_council"] for v in per_world.values()) / max(1, len(per_world)), 1
    )
    return {
        "schema": "cereworld.worldbench_gate50.v43",
        "gate": 50,
        "name": "aaa_8world_feature_placement_mel_council_v43",
        "ts_utc": _utc_now(),
        "wall_s": round(time.perf_counter() - t0, 3),
        "worlds_count": len(worlds),
        "overall_dim67_8world_placement_mel_council_100": mean_score,
        "min_dim67_100": min((v["dim67_8world_placement_mel_council"] for v in per_world.values()), default=0.0),
        "gate_pass": bool(per_world) and all(v["gate_pass"] for v in per_world.values()),
        "per_world": per_world,
        "honest_gaps": global_gaps[:25],
    }


AAA_PLACED_FEATURE_DEPTH_TARGETS: dict[str, dict[str, Any]] = {
    "walkable_interiors": {
        "aaa_floor": 8,
        "blockbuster_target": 16,
        "aaa_reference": "BG3 Act / Witcher 3 town / Cyberpunk district furnished walk-in interiors",
    },
    "shatterables": {
        "aaa_floor": 30,
        "blockbuster_target": 50,
        "aaa_reference": "Forza Horizon 5 XP boards (~18/biome) + Elden Ring/BG3 crate & urn clusters",
    },
    "mutation_landmarks": {
        "aaa_floor": 3,
        "blockbuster_target": 5,
        "aaa_reference": "Fortnite/Helldivers 2/BG3: 1 central mega-landmark + 2 regional Act shifts",
    },
    "traversal_anchors": {
        "aaa_floor": 12,
        "blockbuster_target": 16,
        "aaa_reference": "Ghost of Tsushima shrines (~16) / WoW Skyriding glyphs (~12/zone) / Forza PR stunts",
    },
    "minigame_stations": {
        "aaa_floor": 3,
        "blockbuster_target": 5,
        "aaa_reference": "RDR2 Poker/Dominoes/Fillet/Fishing / Ghost of Tsushima Bamboo+Haiku+Springs / Witcher 3",
    },
    "workshop_turntables": {
        "aaa_floor": 2,
        "blockbuster_target": 4,
        "aaa_reference": "RDR2 Gunsmith+Trapper / Forza Paint+Tune / MH Wilds Smithy+Layered",
    },
    "dungeon_boss_portals": {
        "aaa_floor": 3,
        "blockbuster_target": 6,
        "aaa_reference": "Elden Ring Legacy+Mini-Dungeons / Genshin Domains+Weekly Boss / WoW zone dungeons",
    },
    "commerce_social_kiosks": {
        "aaa_floor": 4,
        "blockbuster_target": 6,
        "aaa_reference": "WoW / GTA Online / Genshin hub: Auction + Guild Hall + Housing Portal + Mail/Trade Post",
    },
    "ecology_herd_spawns": {
        "aaa_floor": 6,
        "blockbuster_target": 10,
        "aaa_reference": "MH Wilds / RDR2 multi-species prey, apex predators, endemic rare & turf squads",
    },
    "async_signposts": {
        "aaa_floor": 12,
        "blockbuster_target": 20,
        "aaa_reference": "Elden Ring floor messages/bloodstains + Forza Ghost Laps/Drivatars",
    },
    "companion_roster": {
        "aaa_floor": 4,
        "blockbuster_target": 8,
        "aaa_reference": "BG3 origin camp roster / MH Wilds support hunters with approval & banter arcs",
    },
    "cold_open_and_sdk_terminals": {
        "aaa_floor": 3,
        "blockbuster_target": 5,
        "aaa_reference": "Forza EventLab + Fortnite UEFN: 1 Peak Cold Open + >=2 Creator SDK/World Lab terminals",
    },
    "bespoke_quests": {
        "aaa_floor": 20,
        "blockbuster_target": 40,
        "aaa_reference": "Witcher 3 (~40/region) / Cyberpunk (~30/district) / Genshin (~25/nation)",
    },
    "bespoke_items": {
        "aaa_floor": 25,
        "blockbuster_target": 50,
        "aaa_reference": "Elden Ring / MH Wilds / WoW regional loot, weapons, gear & transmog pool",
    },
}


def _count_entry(val: Any) -> int:
    if val is None:
        return 0
    if isinstance(val, list):
        return len(val)
    if isinstance(val, dict):
        return 1 if val else 0
    return 0


def count_world_feature_depth(world_id: str) -> dict[str, int]:
    """Count actual placed feature & bespoke content depth across all 14 AAA dimensions."""
    m = get_world_feature_placement(world_id)
    mut_count = _count_entry(m.get("mutation_landmarks")) or _count_entry(m.get("mutation_landmark"))
    mg_count = _count_entry(m.get("minigame_stations")) or _count_entry(m.get("minigame_station"))
    ws_count = _count_entry(m.get("workshop_turntables")) or _count_entry(m.get("workshop_turntable"))
    port_count = _count_entry(m.get("dungeon_boss_portals")) or _count_entry(m.get("dungeon_boss_portal"))

    # Companions: support either single companion_camp or multiple companion_camps
    comp_total = 0
    if isinstance(m.get("companion_camps"), list):
        for c in m["companion_camps"]:
            comp_total += len((c or {}).get("companions") or [])
    elif isinstance(m.get("companion_camp"), dict):
        comp_total = len(m["companion_camp"].get("companions") or [])

    # Cold open beacon(s) + creator SDK terminal(s)
    cob_total = 0
    cob = m.get("cold_open_beacon")
    if isinstance(cob, dict) and cob:
        cob_total += 1
        if isinstance(cob.get("creator_sdk_terminals"), list):
            cob_total += len(cob["creator_sdk_terminals"])
        elif isinstance(cob.get("creator_sdk_terminal"), dict) and cob["creator_sdk_terminal"]:
            cob_total += 1
    if isinstance(m.get("creator_sdk_terminals"), list):
        cob_total += len(m["creator_sdk_terminals"])

    return {
        "walkable_interiors": _count_entry(m.get("walkable_interiors")),
        "shatterables": _count_entry(m.get("shatterables")),
        "mutation_landmarks": mut_count,
        "traversal_anchors": _count_entry(m.get("traversal_anchors")),
        "minigame_stations": mg_count,
        "workshop_turntables": ws_count,
        "dungeon_boss_portals": port_count,
        "commerce_social_kiosks": _count_entry(m.get("commerce_social_kiosks")),
        "ecology_herd_spawns": _count_entry(m.get("ecology_herd_spawns")),
        "async_signposts": _count_entry(m.get("async_signposts")),
        "companion_roster": comp_total,
        "cold_open_and_sdk_terminals": cob_total,
        "bespoke_quests": _count_entry(m.get("bespoke_quests")),
        "bespoke_items": _count_entry(m.get("bespoke_items")),
    }


def run_gate51_audit(worlds: tuple[str, ...] = ALL_8_WORLDS) -> dict[str, Any]:
    """Gate 51 (Dim 68): Honest AAA Placed-Feature Content Depth Benchmark across all 14 categories."""
    t0 = time.perf_counter()
    per_world: dict[str, Any] = {}
    global_gaps: list[str] = []

    for wid in worlds:
        counts = count_world_feature_depth(wid) if wid in WORLD_FEATURE_PLACEMENTS else {k: 0 for k in AAA_PLACED_FEATURE_DEPTH_TARGETS}
        ratios: list[float] = []
        deficits: dict[str, dict[str, int]] = {}
        wgaps: list[str] = []
        all_floor_met = True

        for k, spec in AAA_PLACED_FEATURE_DEPTH_TARGETS.items():
            actual = int(counts.get(k, 0))
            floor = int(spec["aaa_floor"])
            target = int(spec["blockbuster_target"])
            ratios.append(min(1.0, actual / max(1, floor)))
            if actual < floor:
                all_floor_met = False
                missing = floor - actual
                deficits[k] = {"actual": actual, "aaa_floor": floor, "blockbuster_target": target, "missing": missing}
                wgaps.append(f"depth_deficit:{wid}:{k}={actual}/{floor} (need +{missing})")

        score = round(100.0 * sum(ratios) / max(1, len(ratios)), 1)
        per_world[wid] = {
            "dim68_aaa_placed_feature_content_depth": score,
            "actual_counts": counts,
            "deficits": deficits,
            "categories_meeting_aaa_floor": len(AAA_PLACED_FEATURE_DEPTH_TARGETS) - len(deficits),
            "categories_total": len(AAA_PLACED_FEATURE_DEPTH_TARGETS),
            "gate_pass": bool(score >= 90.0 and all_floor_met),
            "honest_gaps": wgaps,
        }
        global_gaps.extend(wgaps[:4])

    mean_score = round(
        sum(v["dim68_aaa_placed_feature_content_depth"] for v in per_world.values()) / max(1, len(per_world)), 1
    )
    return {
        "schema": "cereworld.worldbench_gate51.v44",
        "gate": 51,
        "name": "aaa_placed_feature_content_depth_v44",
        "ts_utc": _utc_now(),
        "wall_s": round(time.perf_counter() - t0, 3),
        "worlds_count": len(worlds),
        "aaa_targets": AAA_PLACED_FEATURE_DEPTH_TARGETS,
        "overall_dim68_placed_feature_depth_100": mean_score,
        "min_dim68_100": min((v["dim68_aaa_placed_feature_content_depth"] for v in per_world.values()), default=0.0),
        "gate_pass": bool(per_world) and all(v["gate_pass"] for v in per_world.values()),
        "per_world": per_world,
        "honest_gaps": global_gaps[:25],
    }


def _run_self_test() -> int:
    results = {wid: validate_placement_geometry(wid) for wid in ALL_8_WORLDS}
    all_ok = all(r["ok"] for r in results.values()) and len(results) == 8
    print(
        json.dumps(
            {
                "schema": "cereworld.world_feature_placements.selftest.v1",
                "self_test_pass": all_ok,
                "worlds_verified": len(results),
                "WrongAcc": 0 if all_ok else 1,
                "min_pairwise_sep_m": min(r["min_pairwise_sep_m"] for r in results.values()),
                "total_bespoke_quests": sum(r["bespoke_quests"] for r in results.values()),
                "total_bespoke_items": sum(r["bespoke_items"] for r in results.values()),
                "per_world_ok": {w: r["ok"] for w, r in results.items()},
            },
            indent=2,
        )
    )
    return 0 if all_ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld 8-World Feature Placement & Content Manifests")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--audit-gate51", action="store_true")
    args = ap.parse_args()
    if args.audit_gate51:
        print(json.dumps(run_gate51_audit(), indent=2))
        return 0
    if args.audit:
        print(json.dumps(run_gate50_audit(), indent=2))
        return 0
    return _run_self_test()


if __name__ == "__main__":
    raise SystemExit(main())
