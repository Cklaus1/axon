#!/usr/bin/env python3
"""CereWorld — CereLegends Engine (Dwarf Fortress-Inspired Structured World History & Knowledge Graph).

Combines deterministic Entity-Event-Artifact-Knowledge simulation with live AI NPC
prompt grounding so every CereWorld (and every user-prompted Creator World) maintains
mathematical zero-contradiction canon (`p_contra == 0`), authentic fog-of-war unreliable
narrators, artifact provenance chains, live player-deed chronicles, and full World Owner
configurability (`LegendsConfig` + 4 one-click studio presets).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import sqlite3
import tempfile
import threading
import time
from typing import Any

SCHEMA = "cereworld.cerelegends.v1"
DEFAULT_DB_PATH = Path("/var/lib/axon-forge/telemetry/cereworld_cerelegends.sqlite3")

VALID_MODES = ("off", "canon_only", "full_legends")
VALID_FOG_MODES = ("strict", "guided", "open_codex")
VALID_DEED_SCOPES = ("global_world", "per_party", "seasonal")
VALID_CANON_STRICTNESS = ("strict_lock", "balanced", "loose_improv")
VALID_RUMOR_SPREAD = ("instant", "delayed_distortion", "off")
VALID_TONE_GUARDS = ("cozy", "heroic_pg13", "gritty")
VALID_BELIEF_STATES = ("knows_truth", "believes_myth", "suspects", "unknown", "hiding_truth")
VALID_SITE_STATES = ("intact", "drought_stressed", "burned", "shuttered", "restored", "ruined")
VALID_NARRATIVE_TIERS = ("creator_bible", "blockbuster_bible", "instant_sandbox")
HERO_BEAT_KINDS = ("hero_story", "companion_arc", "lv25_scar", "finale")

NARRATIVE_PRODUCTION_TIERS: dict[str, dict[str, Any]] = {
    "creator_bible": {
        "label": "Creator Bible (Local Mel + Compiled Graph)",
        "bible_author": "mel_base_skills_v2",
        "bible_pipeline": "Base Mel (GPU 0) + Writing Skill v2 -> Self-Editor Skill v2 (2-pass, $0) -> compile_bible_spec()",
        "runtime_ambient_model": "narrative-taste-dpo-v2",
        "runtime_hero_beat_model": "narrative-taste-dpo-v2",
        "use_fable_fix_on_hero": False,
        "harvest_dpo_on_hero_fix": False,
        "max_fact_card_lines": 16,
        "include_voice_dna": True,
    },
    "blockbuster_bible": {
        "label": "Blockbuster Bible (Frontier Bible + Compiled Graph + Hero Polish)",
        "bible_author": "fable_5_2",
        "bible_pipeline": "Fable 5.2 50k Bible + Council Director's Cut v2 -> compile_bible_spec()",
        "runtime_ambient_model": "narrative-taste-dpo-v2",
        "runtime_hero_beat_model": "fable_5_2_fix_on_mel_draft",
        "use_fable_fix_on_hero": True,
        "harvest_dpo_on_hero_fix": True,
        "max_fact_card_lines": 20,
        "include_voice_dna": True,
    },
    "instant_sandbox": {
        "label": "Instant Sandbox (14ms Procedural Graph)",
        "bible_author": "none",
        "bible_pipeline": "simulate_creator_world() 200yr procedural SQLite graph (upgradeable to creator_bible or blockbuster_bible)",
        "runtime_ambient_model": "narrative-taste-dpo-v2",
        "runtime_hero_beat_model": "narrative-taste-dpo-v2",
        "use_fable_fix_on_hero": False,
        "harvest_dpo_on_hero_fix": False,
        "max_fact_card_lines": 16,
        "include_voice_dna": False,
    },
}

DEFAULT_PRESET_NARRATIVE_TIER: dict[str, str] = {
    "flagship_rpg": "blockbuster_bible",
    "living_craft": "creator_bible",
    "cozy_social": "creator_bible",
    "arcade_racing": "instant_sandbox",
}

VALID_CANON_SCOPES = ("personal", "party", "server_seasons")
DEFAULT_PRESET_CANON_SCOPE: dict[str, str] = {
    "flagship_rpg": "personal",
    "living_craft": "server_seasons",
    "cozy_social": "party",
    "arcade_racing": "server_seasons",
    "arena_competitive": "server_seasons",
}

LEGENDS_PRESETS: dict[str, dict[str, Any]] = {
    "flagship_rpg": {
        "mode": "full_legends",
        "sim_years": 400,
        "history_locked": True,
        "fog_of_war": "strict",
        "deed_scope": "global_world",
        "canon_strictness": "strict_lock",
        "artifact_lineage": True,
        "include_player_crafts": True,
        "rumor_spread": "delayed_distortion",
        "tone_guard": "heroic_pg13",
    },
    "living_craft": {
        "mode": "full_legends",
        "sim_years": 50,
        "history_locked": True,
        "fog_of_war": "guided",
        "deed_scope": "seasonal",
        "canon_strictness": "balanced",
        "artifact_lineage": True,
        "include_player_crafts": True,
        "rumor_spread": "instant",
        "tone_guard": "cozy",
    },
    "cozy_social": {
        "mode": "canon_only",
        "sim_years": 0,
        "history_locked": True,
        "fog_of_war": "open_codex",
        "deed_scope": "per_party",
        "canon_strictness": "loose_improv",
        "artifact_lineage": False,
        "include_player_crafts": False,
        "rumor_spread": "off",
        "tone_guard": "cozy",
    },
    "arcade_racing": {
        "mode": "off",
        "sim_years": 0,
        "history_locked": True,
        "fog_of_war": "open_codex",
        "deed_scope": "seasonal",
        "canon_strictness": "loose_improv",
        "artifact_lineage": False,
        "include_player_crafts": False,
        "rumor_spread": "off",
        "tone_guard": "heroic_pg13",
    },
}

DEFAULT_WORLD_PRESET_MAP: dict[str, str] = {
    "aethergate_frontier": "flagship_rpg",
    "neon_harbor": "flagship_rpg",
    "sunken_catacombs": "flagship_rpg",
    "zen_sanctuary": "living_craft",
    "founders_campus": "flagship_rpg",
    "taste_arena": "living_craft",
    "chat_sandbox": "cozy_social",
    "sunset_speedway": "arcade_racing",
}

CANON_WORLD_SPECS: dict[str, dict[str, Any]] = {
    "aethergate_frontier": {
        "title": "Aethergate Frontier",
        "genre": "heroic_fantasy_rpg",
        "start_year": 1,
        "current_year": 400,
        "seed": 4001,
        "factions": [
            ("ironhaven_forge", "Ironhaven Forge-Guild", "Basalt craft stewardship & strict rationing", "site_ironhaven", 82, 64, "riverwatch_mill"),
            ("riverwatch_mill", "Riverwatch Mill-Charter", "Downstream water-rights autonomy & free trade", "site_riverwatch", 76, 58, "ironhaven_forge"),
            ("rift_wardens", "Aether Spire Wardens", "Containment of geological Rift stress", "site_spire", 68, 72, ""),
        ],
        "sites": [
            ("site_ironhaven", "Ironhaven Upper Terrace", "town", "ironhaven_forge", 12, "drought_stressed", "Sable's Runic Forge", "Cooling troughs half-empty"),
            ("site_riverwatch", "Riverwatch Mill Wharf", "town", "riverwatch_mill", 18, "drought_stressed", "Millhouse & Grain Piers", "Waterwheels stalled over cracked mud"),
            ("site_aqueduct", "Aethergate Limestone Aqueduct", "landmark", "ironhaven_forge", 4, "drought_stressed", "Central Sluice Chamber", "Recut gauge notches below tide-mark"),
            ("site_tavern", "Tavern Hearth & Basalt Board", "interior", "ironhaven_forge", 45, "intact", "Tavern Hearth", "Carved basalt Chess & Checkers board"),
            ("site_spire", "Rift Spire & Obsidian Arena", "dungeon", "rift_wardens", 1, "ruined", "Obsidian Arena", "Hairline thermal fissure beneath headwaters"),
            ("site_lamplighter", "Lamplighter Row", "district", "ironhaven_forge", 92, "intact", "Lantern Arcade", "Quiet artisan tenements"),
        ],
        "figures": [
            ("fig_sable", "Sable Ironhand", "Master Runesmith & Companion", "ironhaven_forge", "site_ironhaven", 358, None, 1, 1, "Forged the lock-pins now used to starve her own town", "Short declarative weight-and-metal metaphors", "Never mocks hunger", ["stoic", "craftsman", "loyal"]),
            ("fig_vaelor", "Captain Vaelor", "Ironhaven Gate Commander", "ironhaven_forge", "site_ironhaven", 352, None, 1, 1, "Ordered forged toll seals to keep garrison rations afloat", "Clipped military cadence, counts paces", "Never admits panic aloud", ["stern", "pragmatic", "guarded"]),
            ("fig_corvus", "Magistrate Corvus", "Aqueduct Arbiter", "ironhaven_forge", "site_aqueduct", 339, None, 1, 2, "Drinks half-rations himself while throttling the upper sluice", "Measured, soft-spoken ledger precision", "Never raises his voice; never falsifies an ink total", ["austere", "calculating", "ascentic"]),
            ("fig_maren", "Guildmistress Maren", "Riverwatch Mill-Charter Head", "riverwatch_mill", "site_riverwatch", 346, None, 1, 2, "Watched two mill harvests fail while upstream kilns burned", "Warm, sharp-edged merchant idioms", "Never signs an unread tally", ["sharp", "protective", "proud"]),
            ("fig_odile", "Odile Dunmarrow", "Riverwatch Miller", "riverwatch_mill", "site_riverwatch", 349, None, 1, 2, "Kept grain reserves hidden for winter orphans", "Gentle practical rhythm, flour-dust imagery", "Never turns away a cold traveler", ["kind", "resilient"]),
            ("fig_pell", "Pell Dunmarrow", "Mill Apprentice", "riverwatch_mill", "site_riverwatch", 384, None, 1, 2, "Carries messages across the dry sluice arches", "Quick earnest questions, remembers every promise", "Never forgets a face", ["observant", "earnest"]),
        ],
        "artifacts": [
            (
                "art_seal_chisel",
                "Left-Tilting Wax Chisel",
                "clue_tool",
                "tempered_basalt_steel",
                396,
                "fig_sable",
                "fig_vaelor",
                "site_ironhaven",
                [
                    {"year": 396, "action": "forged", "actor": "fig_sable", "site": "site_ironhaven", "note": "Stamped with Sable's twin-anvil mark"},
                    {"year": 398, "action": "requisitioned", "actor": "fig_vaelor", "site": "site_ironhaven", "note": "Taken without ledger receipt"},
                    {"year": 399, "action": "used_in_forgery", "actor": "fig_vaelor", "site": "site_aqueduct", "note": "Cut asymmetric grain-toll wax seals"},
                ],
                "Its micro-nick matches the forged Riverwatch toll seals found at the Bazaar.",
            ),
            (
                "art_ration_cup",
                "Corvus's Worn Tin Half-Cup",
                "relic_clue",
                "scratched_pewter",
                372,
                "fig_corvus",
                "fig_corvus",
                "site_aqueduct",
                [
                    {"year": 372, "action": "issued", "actor": "fig_corvus", "site": "site_ironhaven", "note": "Standard drought-watch measure"},
                    {"year": 399, "action": "notched", "actor": "fig_corvus", "site": "site_aqueduct", "note": "Filed down to a strict half-measure"},
                ],
                "Proves Corvus rations himself as harshly as the poorest terrace tenant.",
            ),
            (
                "art_brass_clapper",
                "Filed Aqueduct Warning Clapper",
                "clue_relic",
                "cast_brass",
                142,
                "fig_sable",
                "fig_sable",
                "site_ironhaven",
                [
                    {"year": 142, "action": "cast", "actor": "fig_sable", "site": "site_aqueduct", "note": "Hung in the upper sluice warning bell"},
                    {"year": 399, "action": "silenced", "actor": "fig_corvus", "site": "site_aqueduct", "note": "Filed down so night gate adjustments made no sound"},
                    {"year": 400, "action": "hidden", "actor": "fig_sable", "site": "site_ironhaven", "note": "Hung secretly among Sable's courtyard wind chimes"},
                ],
                "Confirms the night sluice bell was deliberately muted before the tremor.",
            ),
        ],
        "events": [
            ("ev_compact_004", 4, "treaty", "The Four-Hundred-Year Aqueduct Compact", "Both towns co-funded the limestone arches under equal draw law.", "Ironhaven claims it built the arches alone; Riverwatch claims sole river right.", "site_aqueduct", ["fig_corvus"], "", 0, 1),
            ("ev_spire_crack_398", 398, "geology", "Hairline Rift Spire Fracture", "Thermal shifting beneath the Obsidian Arena lowered the natural spring by one-third.", "Dismissed as an old miner's ghost story.", "site_spire", ["fig_corvus"], "", 0, 1),
            ("ev_sluice_throttle_399", 399, "sabotage", "Night Sluice Gate Throttling", "Magistrate Corvus quietly notched down the upper sluice gauge and silenced the warning bell to hoard reserve water for Ironhaven's furnaces.", "Ironhaven blames Riverwatch mill dams; Riverwatch blames greedy smiths.", "site_aqueduct", ["fig_corvus", "fig_sable"], "art_brass_clapper", 0, 2),
            ("ev_forged_seals_399", 399, "forgery", "Forged Mill-Charter Toll Seals", "Captain Vaelor used Sable's missing left-tilting chisel to stamp counterfeit transit permits and divert Riverwatch grain carts.", "Publicly blamed on highland bandits.", "site_ironhaven", ["fig_vaelor"], "art_seal_chisel", 0, 2),
        ],
        "knowledge": [
            ("fig_corvus", "ev_spire_crack_398", "knows_truth", "", "direct_gauge"),
            ("fig_corvus", "ev_sluice_throttle_399", "hiding_truth", "Deflects onto seasonal snowpack shortfalls", "perpetrator"),
            ("fig_corvus", "ev_forged_seals_399", "suspects", "Notices Vaelor's patrol receipts do not reconcile", "ledger_audit"),
            ("fig_vaelor", "ev_forged_seals_399", "hiding_truth", "Blames border smugglers in tavern briefings", "perpetrator"),
            ("fig_vaelor", "ev_sluice_throttle_399", "believes_myth", "Believes Riverwatch siphoned the canal first", "rumor"),
            ("fig_vaelor", "ev_spire_crack_398", "unknown", "", "none"),
            ("fig_sable", "ev_sluice_throttle_399", "suspects", "Found the filed bell clapper and kept quiet out of fear", "physical_evidence"),
            ("fig_sable", "ev_forged_seals_399", "unknown", "", "none"),
            ("fig_maren", "ev_sluice_throttle_399", "believes_myth", "Believes Ironhaven deliberately choked the entire river out of malice", "downstream_gauge"),
            ("fig_maren", "ev_spire_crack_398", "unknown", "", "none"),
            ("fig_pell", "ev_spire_crack_398", "unknown", "", "none"),
            ("fig_pell", "ev_sluice_throttle_399", "believes_myth", "Heard elders whisper that Ironhaven stole the spring", "tavern_rumor"),
            ("fig_pell", "ev_forged_seals_399", "unknown", "", "none"),
            ("fig_odile", "ev_compact_004", "knows_truth", "", "family_almanac"),
            ("fig_odile", "ev_sluice_throttle_399", "believes_myth", "Fears both councils are sleepwalking into arson", "witness"),
        ],
    },
    "neon_harbor": {
        "title": "Neon Harbor",
        "genre": "cyberpunk_action_rpg",
        "start_year": 2030,
        "current_year": 2089,
        "seed": 2089,
        "factions": [
            ("harbor_syndicate", "Kuro-Pier Independent Collective", "Street-level clinic & food-stall solidarity", "site_ramen", 72, 68, "helix_grid"),
            ("helix_grid", "Helix Power & Transit Corp", "Algorithmic blackout tolling across upper skybridges", "site_spire_nh", 88, 74, "harbor_syndicate"),
        ],
        "sites": [
            ("site_ramen", "Kuro's Midnight Ramen", "interior", "harbor_syndicate", 2064, "intact", "Neon Ramen Kiosk", "Wet cedar counter under cyan rain"),
            ("site_clinic", "Dr. Sera's Chrome Clinic", "interior", "harbor_syndicate", 2071, "intact", "Chrome Clinic", "Off-grid cyberware bay"),
            ("site_spire_nh", "Helix Harbor Grid Tower", "landmark", "helix_grid", 2058, "intact", "Harbor Neon Grid", "Blackout relay switchgear"),
            ("site_skybridge", "Skybridge Relay Pier", "landmark", "helix_grid", 2074, "intact", "Skybridge Overpass", "Rain-slick magnetic transit conduit"),
            ("site_dock4", "Pier 4 Micro-Grid Wharf", "landmark", "harbor_syndicate", 2060, "intact", "Pier 4 Wharf", "Independent capacitor barges & night stalls"),
            ("site_precinct9", "Precinct-9 Inquest Substation", "interior", "helix_grid", 2052, "intact", "Substation Bunker", "Burned archive of 2087 power logs"),
            ("site_neon_arcade", "Sub-Level Neon Arcade & Synth Den", "interior", "harbor_syndicate", 2069, "intact", "Underground Arcade", "CRT relay hub hiding off-grid couriers"),
            ("site_drone_docks", "Wet-Market Drone Salvage Docks", "landmark", "harbor_syndicate", 2066, "intact", "Salvage Pier", "Rain-slick barge slips stripping Helix patrol drones"),
            ("site_bio_vault", "Helix Bio Telemetry Vault", "dungeon", "helix_grid", 2075, "intact", "Bio-Telemetry Vault", "Server core hoarding unconsented clinic neural logs"),
            ("site_blackout_mem", "72-Hour Blackout Memorial Overpass", "landmark", "harbor_syndicate", 2088, "intact", "Memorial Overpass", "Candlelit concrete arches painted with Pier 4 names"),
            ("site_magrail_depot", "Skybridge Mag-Rail Express Depot", "landmark", "helix_grid", 2070, "intact", "Mag-Rail Express", "Elevated neon transit hub linking Pier 4 straight to Upper Skybridge"),
            ("site_substation4", "Substation-4 Tidal Relay Vault", "dungeon", "helix_grid", 2062, "cracked", "Substation-4 Vault", "Salt-stained breaker hall where the 14-minute early shutoff originated"),
        ],
        "figures": [
            ("fig_kuro", "Kuro", "Midnight Ramen Chef", "harbor_syndicate", "site_ramen", 2036, None, 1, 1, "Lost his restaurant lease in the 2081 grid squeeze", "Warm ladle-steam brevity", "Never serves corporate couriers ahead of dockworkers", ["warm", "observant"]),
            ("fig_sera", "Dr. Sera", "Street Cyber-Surgeon", "harbor_syndicate", "site_clinic", 2049, None, 1, 1, "Left Helix Bio after seeing unconsented neural telemetry", "Crisp clinical precision", "Never installs spyware firmware", ["sharp", "ethical"]),
            ("fig_vance", "Detective Vance", "Precinct-9 Investigator", "harbor_syndicate", "site_ramen", 2044, None, 1, 2, "Carries a burned badge from the blackout inquest", "Dry rain-soaked noir cadence", "Never ignores a power-meter spike", ["dogged", "skeptical"]),
            ("fig_echo9", "Echo-9 Synth", "Pirate Radio Signal-Runner", "harbor_syndicate", "site_skybridge", 2079, None, 1, 1, "Broadcasts uncensored substation telemetry from wet rooftop antennas", "Syncopated radio-chatter wit", "Never drops a distress frequency", ["agile", "defiant"]),
            ("fig_renzo", "Renzo Kade", "Helix Grid Relay Director", "helix_grid", "site_spire_nh", 2041, None, 1, 2, "Signed the Pier 4 brownout order to hit Q4 buyout targets", "Polished executive chill", "Never acknowledges off-grid casualties", ["calculating", "suave"]),
            ("fig_miko", "Miko Tran", "Dockside Capacitor Mechanic", "harbor_syndicate", "site_dock4", 2061, None, 1, 1, "Kept Pier 4 respirators running off salvaged boat batteries during the blackout", "Rapid sparks-and-voltage candor", "Never wastes a live cell", ["resourceful", "fierce"]),
            ("fig_juno", "Juno Park", "Neon Arcade Cipher Broker", "harbor_syndicate", "site_neon_arcade", 2065, None, 1, 1, "Decoded the Helix substation brownout packet live during the 2087 storm", "Quick street-hacker deadpan", "Never sells a clinic patient key", ["clever", "loyal"]),
            ("fig_tomas_nh", "Captain Orlov", "Salvage Barge Skipper", "harbor_syndicate", "site_drone_docks", 2047, None, 1, 1, "Lost his cargo crane when Helix cut Pier 4 voltage mid-lift", "Gravelly harbor-fog grit", "Never docks under Helix floodlights", ["gruff", "dependable"]),
            ("fig_lyra_nh", "Auditor Lyra Cho", "Helix Bio Whistleblower", "helix_grid", "site_bio_vault", 2056, None, 1, 2, "Smuggled out the neural telemetry chip that broke Sera's silence", "Guarded hushed precision", "Never speaks near active security cams", ["nervous", "principled"]),
            ("fig_kai_nh", "Kai Sato", "Blackout Memorial Muralist", "harbor_syndicate", "site_blackout_mem", 2068, None, 1, 1, "Paints the names of Pier 4 elders lost during the 72-hour shutoff", "Quiet poetic resolve", "Never paints over a memorial lantern", ["empathetic", "steadfast"]),
            ("fig_harper_nh", "Dispatcher Harper", "Mag-Rail Night Controller", "helix_grid", "site_magrail_depot", 2054, None, 1, 1, "Quietly delays Helix patrol trains whenever Pier 4 ambulances cross the track", "Calm transit-radio clarity", "Never logs an off-grid passenger", ["steady", "courageous"]),
            ("fig_soren_nh", "Soren Vex", "Ex-Helix Substation Lineman", "harbor_syndicate", "site_substation4", 2045, None, 1, 1, "Saw Renzo's remote breaker command fourteen minutes before salt-fog arrived", "Low voltage-scarred rasp", "Never walks near live switchgear without rubber gloves", ["haunted", "honest"]),
            ("fig_nyx_nh", "Nyx Calder", "Mag-Bike Courier Captain", "harbor_syndicate", "site_skybridge", 2063, None, 1, 1, "Mapped every rooftop zipline linking Pier 4 to the Skybridge after toll-gates locked", "Fast adrenaline street-slang", "Never leaves a rider behind a searchlight", ["fearless", "sharp"]),
            ("fig_korrath", "Korrath Kuro-Net", "Helix Autonomous Grid Overlord", "helix_grid", "site_spire_nh", 2058, None, 1, 3, "Built to optimize harbor power margins at any human cost", "Cold harmonic synth baritone", "Never concedes a kilowatt without force", ["relentless", "calculating"]),
        ],
        "artifacts": [
            ("art_relay_key", "Blackout Override Fob", "key_relic", "anodized_titanium", 2084, "fig_sera", "fig_vance", "site_clinic", [{"year": 2084, "action": "forged", "actor": "fig_sera", "site": "site_clinic", "note": "Cloned from a dead relay module"}, {"year": 2088, "action": "entrusted", "actor": "fig_vance", "site": "site_ramen", "note": "Passed across a ramen bowl in the rain"}], "Unlocks the blackout audit log inside Helix Harbor Grid Tower."),
            ("art_neon_katana", "Kuro-Pier Arc Katana", "weapon", "carbon_tungsten", 2086, "fig_echo9", "fig_kuro", "site_ramen", [{"year": 2086, "action": "wired", "actor": "fig_echo9", "site": "site_skybridge", "note": "Capacitor-tuned for rain-puddle EMP parries"}], "Channels conductive arc-sparks against Helix patrol drones."),
            ("art_substation_log", "Substation-4 Salt-Stamped Meter Log", "evidence", "optical_cassette", 2087, "fig_soren_nh", "fig_vance", "site_substation4", [{"year": 2087, "action": "pulled", "actor": "fig_soren_nh", "site": "site_substation4", "note": "Hidden inside a waterproof conduit pipe"}], "Proves voltage dropped to 0kV fourteen minutes before coastal salt-fog."),
            ("art_neural_chip", "Unconsented Clinic Telemetry Chip", "evidence", "bio_silicon", 2086, "fig_lyra_nh", "fig_sera", "site_bio_vault", [{"year": 2086, "action": "smuggled", "actor": "fig_lyra_nh", "site": "site_bio_vault", "note": "Concealed inside a saline crate"}], "Exposes Helix Bio harvesting Pier 4 clinic patient data."),
            ("art_magbike_ecu", "Nyx's Twin-Rail Hoverbike ECU", "gear", "graphene_alloy", 2088, "fig_nyx_nh", "fig_nyx_nh", "site_magrail_depot", [{"year": 2088, "action": "tuned", "actor": "fig_nyx_nh", "site": "site_magrail_depot", "note": "Overclocked for 280 km/h wet skybridge chases"}], "Allows mag-bikes to jump Helix toll barriers in heavy rain."),
        ],
        "events": [
            ("ev_nh_grid_charter_2058", 2058, "treaty", "Founding of the Helix Harbor Grid Monopoly", "City council leased all upper skybridge conduits to Helix under a 50-year power covenant.", "Marketed as the end of coastal brownouts.", "site_spire_nh", ["fig_renzo", "fig_korrath"], "", 0, 1),
            ("ev_nh_ramen_founding_2064", 2064, "civic", "Opening of Kuro's Midnight Ramen Row", "Displaced shipyard families built an off-grid night market along Pier 4.", "Became the beating heart of independent harbor solidarity.", "site_ramen", ["fig_kuro", "fig_tomas_nh"], "", 0, 1),
            ("ev_nh_clinic_walkout_2071", 2071, "defection", "Dr. Sera's Walkout from Helix Bio", "Dr. Sera resigned after discovering hidden telemetry hooks inside subsidized implants.", "Helix claimed she stole proprietary schematics.", "site_clinic", ["fig_sera", "fig_lyra_nh"], "art_neural_chip", 0, 1),
            ("ev_nh_lease_squeeze_2081", 2081, "economic", "The 2081 Pier 4 Grid Tariff Squeeze", "Helix tripled night-rate metering across Pier 4, forcing Kuro's original lease into default.", "Sparked the birth of Miko's capacitor barge micro-grid.", "site_dock4", ["fig_kuro", "fig_miko", "fig_renzo"], "", 0, 1),
            ("ev_nh_crane_drop_2084", 2084, "accident", "The Salvage Pier Voltage Drop", "A sudden line brownout dropped Captain Orlov's cargo crane into the bay.", "Precinct-9 sealed the report before Vance could summon witnesses.", "site_drone_docks", ["fig_tomas_nh", "fig_vance"], "art_relay_key", 0, 1),
            ("ev_nh_bio_leak_2086", 2086, "whistleblow", "Smuggling of the Helix Bio Telemetry Chip", "Auditor Lyra Cho slipped patient harvest logs out of the Bio Vault to Dr. Sera.", "Forced Helix to lock down Sub-Level Arcade relays.", "site_bio_vault", ["fig_lyra_nh", "fig_sera", "fig_juno"], "art_neural_chip", 0, 2),
            ("ev_nh_blackout_2087", 2087, "blackout", "The 72-Hour Dockside Rolling Blackout", "Helix intentionally browned out Pier 4 to force independent stall buyouts.", "Blamed publicly on salt-fog transformer corrosion.", "site_spire_nh", ["fig_sera", "fig_vance", "fig_soren_nh"], "art_relay_key", 0, 1),
            ("ev_nh_barge_rescue_2087", 2087, "rescue", "Miko's Battery Barge Clinic Lifeline", "Miko wired twelve salvaged fishing trawlers into Sera's clinic to keep ICU rigs alive.", "Remembered on Kai's memorial overpass.", "site_dock4", ["fig_miko", "fig_sera", "fig_kai_nh"], "", 0, 1),
            ("ev_nh_skybridge_2088", 2088, "sabotage", "Skybridge Relay Frequency Hijack", "Echo-9 spliced the Pier 4 power audit onto every holographic billboard for ninety seconds.", "Helix claimed it was a rogue weather-bot glitch.", "site_skybridge", ["fig_echo9", "fig_kuro"], "art_neon_katana", 0, 1),
            ("ev_nh_zipline_run_2088", 2088, "chase", "Nyx's Midnight Skybridge Mag-Bike Run", "Nyx outran six Helix arc-drones across rain-slick glass to string Pier 4 rooftop ziplines.", "Inspired independent couriers across all four districts.", "site_magrail_depot", ["fig_nyx_nh", "fig_harper_nh"], "art_magbike_ecu", 0, 1),
        ],
        "knowledge": [
            ("fig_sera", "ev_nh_blackout_2087", "knows_truth", "", "clinic_power_logs"),
            ("fig_vance", "ev_nh_blackout_2087", "suspects", "Has the override fob but needs substation proof", "inquest"),
            ("fig_kuro", "ev_nh_blackout_2087", "believes_myth", "Suspects bad weather plus lazy repair crews", "street_talk"),
            ("fig_echo9", "ev_nh_skybridge_2088", "knows_truth", "", "pirate_broadcast_tape"),
            ("fig_renzo", "ev_nh_blackout_2087", "hiding_truth", "Publicly blames coastal salt-fog corrosion", "perpetrator"),
            ("fig_soren_nh", "ev_nh_blackout_2087", "knows_truth", "", "substation_breaker_log"),
            ("fig_lyra_nh", "ev_nh_bio_leak_2086", "knows_truth", "", "vault_audit"),
            ("fig_miko", "ev_nh_barge_rescue_2087", "knows_truth", "", "firsthand_witness"),
            ("fig_juno", "ev_nh_bio_leak_2086", "knows_truth", "", "packet_capture"),
            ("fig_nyx_nh", "ev_nh_zipline_run_2088", "knows_truth", "", "firsthand_rider"),
        ],
    },
    "zen_sanctuary": {
        "title": "Zen Sanctuary",
        "genre": "meditative_craft_rpg",
        "start_year": 1820,
        "current_year": 2026,
        "seed": 1820,
        "factions": [
            ("shrine_keepers", "Koi Terrace Keepers", "Seasonal craft, tea & stillness", "site_koi_pavilion", 80, 92, ""),
            ("artisan_guild", "Cedar & Koto Craftsmen", "Traditional woodworking, Go carving & music", "site_torii_ridge", 76, 90, ""),
        ],
        "sites": [
            ("site_koi_pavilion", "Koi Terrace Tea Pavilion", "interior", "shrine_keepers", 1842, "intact", "Tea Pavilion", "Turquoise lotus pond & cedar eaves"),
            ("site_torii_ridge", "Vermilion Torii Ridge", "landmark", "shrine_keepers", 1835, "intact", "Vermilion Torii Gate", "Lantern-lit hillside cedar stairway"),
            ("site_skiff_dock", "Cedar River Skiff Dock", "landmark", "artisan_guild", 1884, "intact", "River Skiff Pier", "Quiet mist-draped landing for river travelers"),
            ("site_bell_belfry", "Cracked Cloud Bell Belfry", "landmark", "shrine_keepers", 1824, "intact", "Cedar Bell Tower", "Mossy cedar beams holding the fifth-harmonic bronze bell"),
            ("site_stone_garden", "Equinox Slate Go Terrace", "landmark", "artisan_guild", 1910, "intact", "Koi Pond Go Terrace", "Raked gravel overlooking lotus pads & stone lanterns"),
            ("site_bamboo_grove", "Whispering Bamboo Flute Path", "landmark", "shrine_keepers", 1850, "intact", "Bamboo Walk", "Wind-tuned hollow stalks leading to the waterfall overlook"),
            ("site_cedar_smithy", "Kenji's Cedar & Koto Workshop", "interior", "artisan_guild", 1890, "intact", "Cedar Workshop", "Fragrant wood-shaving hall where river skiffs and kotos are shaped"),
            ("site_moss_bridge", "Sixty-Koi Moon Bridge", "landmark", "shrine_keepers", 1865, "intact", "Arch Moon Bridge", "Curved cedar span reflecting autumn lanterns on turquoise water"),
            ("site_tea_terraces", "First-Flush Uji Ridge Terraces", "landmark", "artisan_guild", 1872, "intact", "Hillside Tea Rows", "Mist-shaded hillside slopes harvested at dawn"),
        ],
        "figures": [
            ("fig_hana", "Hana Shrine Keeper", "Tea & Go Master", "shrine_keepers", "site_koi_pavilion", 1986, None, 1, 1, "Guards the cracked Cloud Bell since the typhoon", "Calm seasonal metaphors", "Never rushes a guest", ["serene", "perceptive"]),
            ("fig_kenji", "Kenji Artisan", "Koto & Cedar Luthier", "artisan_guild", "site_skiff_dock", 1980, None, 1, 1, "Carved the shrine skiff from the same storm-felled cedar", "Warm tactile craftsmanship", "Never varnishes over natural wood grain", ["patient", "grounded"]),
            ("fig_sora", "Sora Mist-Walker", "Pilgrim Chronicler", "shrine_keepers", "site_torii_ridge", 1994, None, 1, 1, "Walks the seven torii shrines recording autumn bell harmonics", "Quiet observational cadence", "Never interrupts a tea pour", ["curious", "gentle"]),
            ("fig_ren_monk", "Brother Ren", "Cloud Bell Foundry Steward", "shrine_keepers", "site_bell_belfry", 1968, None, 1, 1, "Refused a museum offer to recast the cracked bronze bell", "Deep unhurried cadence", "Never strikes bronze at full strength", ["steadfast", "contemplative"]),
            ("fig_yumi", "Yumi Tea-Grower", "Uji Hillside Harvester", "artisan_guild", "site_stone_garden", 1991, None, 1, 1, "Brings first-flush shade leaves down the ridge before dawn", "Crisp botanical precision", "Never boils water past eighty degrees", ["attentive", "warm"]),
            ("fig_taro_zen", "Taro Bamboo-Cutter", "Flute & Lantern Maker", "artisan_guild", "site_bamboo_grove", 1974, None, 1, 1, "Weaves storm-bent bamboo into lanterns for equinox recitals", "Breezy dry humor", "Never cuts green stalks before frost", ["crafty", "cheerful"]),
            ("fig_fumiko", "Curator Fumiko Sato", "Imperial Bronze Envoy", "shrine_keepers", "site_moss_bridge", 1979, None, 1, 2, "Believes recasting the Cloud Bell is the only way to save its bronze from splitting", "Polite scholarly urgency", "Never accepts sentiment over conservation data", ["earnest", "formal"]),
            ("fig_haru_zen", "Haru Go-Apprentice", "Young Slate-Board Challenger", "artisan_guild", "site_cedar_smithy", 2004, None, 1, 1, "Lost thirty-seven straight 9x9 Go matches to Hana before winning one corner", "Eager respectful curiosity", "Never resigns before counting liberties", ["determined", "humble"]),
        ],
        "artifacts": [
            ("art_stone_bowl", "River-Worn Slate Go Bowls", "heirloom", "cedar_and_slate", 1898, "fig_hana", "fig_hana", "site_koi_pavilion", [{"year": 1898, "action": "carved", "actor": "fig_hana", "site": "site_koi_pavilion", "note": "Turned from storm-felled cedar"}], "Every stone still carries salt sheen from the valley mist."),
            ("art_cedar_koto", "Thirteen-String Cloud Koto", "instrument", "aged_paulownia", 1999, "fig_kenji", "fig_kenji", "site_skiff_dock", [{"year": 1999, "action": "strung", "actor": "fig_kenji", "site": "site_skiff_dock", "note": "Tuned to match the Cloud Bell's fifth harmonic"}], "Resonates cleanly across the lotus pond at dusk."),
        ],
        "events": [
            ("ev_zen_bell_1998", 1998, "storm", "The Autumn Typhoon That Cracked the Cloud Bell", "A hillside cedar fell against the bronze bell, giving it a softer fifth harmonic.", "Locals say the mountain retuned the bell itself.", "site_koi_pavilion", ["fig_hana", "fig_kenji"], "art_stone_bowl", 0, 1),
            ("ev_zen_lantern_2018", 2018, "ceremony", "Lantern Dusk Koto Recital", "Kenji played beside the lotus pond until sixty koi circled the bridge in silence.", "Pilgrims still return each equinox to listen.", "site_torii_ridge", ["fig_kenji", "fig_sora"], "art_cedar_koto", 0, 1),
        ],
        "knowledge": [
            ("fig_hana", "ev_zen_bell_1998", "knows_truth", "", "shrine_chronicle"),
            ("fig_kenji", "ev_zen_bell_1998", "knows_truth", "", "cedar_salvage_ledger"),
            ("fig_sora", "ev_zen_bell_1998", "believes_myth", "Believes the mountain wind retuned the bronze bell", "pilgrim_oral_history"),
        ],
    },
    "sunken_catacombs": {
        "title": "Sunken Catacombs",
        "genre": "dark_fantasy_dungeon_rpg",
        "start_year": 100,
        "current_year": 612,
        "seed": 612,
        "factions": [
            ("torchbearers", "Torchbearer Remnant", "Keep the Abyssal Seal lit above the drowned crypts", "site_camp", 60, 55, "bell_choir"),
            ("bell_choir", "Order of the Sunken Bell", "Fanatics who seek to wake the Drowned Leviathan Lich", "site_ossuary", 74, 48, "torchbearers"),
        ],
        "sites": [
            ("site_camp", "Torchbearer Camp", "interior", "torchbearers", 580, "intact", "Campfire Brazier", "Only dry stonework above the flooded crypts"),
            ("site_rift_altar", "Sunken Rift Altar", "landmark", "torchbearers", 312, "cracked", "Sunken Rift Altar", "Obsidian plinth holding the last dry brazier line"),
            ("site_ossuary", "Bell-Bearer Ossuary Vault", "dungeon", "bell_choir", 240, "flooded", "Gothic Ruined Arch", "Echoing subterranean nave where the great iron bell hangs"),
            ("site_basin3", "Basin Three Flooded Reliquary", "dungeon", "bell_choir", 210, "flooded", "Drowned Colonnade", "Half-submerged tomb pillars with fresh mason chisel marks"),
            ("site_brazier_gate", "Twin Brazier Gate", "landmark", "torchbearers", 495, "intact", "Twin Brazier Arch", "Last fire-lit choke point holding back the abyssal mist"),
            ("site_sluice_tier2", "Tier-2 Acoustic Sluice Gallery", "landmark", "torchbearers", 290, "cracked", "Acoustic Gallery", "Engineered subterranean water-channels built to carry funeral bell harmonics"),
            ("site_wax_foundry", "Amber Beeswax Crucible Chamber", "interior", "bell_choir", 340, "intact", "Wax Foundry", "Smoky bronze vats where sextons cast acoustic ear-seals"),
            ("site_choir_cistern", "Tier-3 Abyssal Choir Cistern", "dungeon", "bell_choir", 180, "flooded", "Choir Cistern", "Tiered stone amphitheater where drowned bells resonate beneath black water"),
            ("site_lich_sanctum", "Tier-4 Drowned Leviathan Sanctum", "dungeon", "bell_choir", 120, "flooded", "Abyssal Sanctum", "Lowest bedrock vault holding the cracked Foundation Crown"),
            ("site_rope_shaft", "Iron Rope-Elevator Vertical Shaft", "landmark", "torchbearers", 510, "intact", "Rope Elevator", "Counterweighted iron hoist linking all four subterranean tiers"),
            ("site_founder_crypt", "Torchbearer Founder's Sealed Vault", "dungeon", "torchbearers", 415, "cracked", "Founder Vault", "Hidden archive concealing the original Year 540 excavation writ"),
            ("site_salt_nave", "Salt-Ash Whispering Colonnade", "dungeon", "bell_choir", 265, "cracked", "Salt Colonnade", "Dry salt-encrusted gothic nave patrolled by the Reliquary Wraith"),
        ],
        "figures": [
            ("fig_ash_peddler", "Ash Peddler", "Crypt Reliquary Merchant", "torchbearers", "site_camp", 562, None, 1, 1, "Survived the bell-ringer's toll by plugging his ears with beeswax", "Darkly comic gallows humor", "Never rings a bell underground", ["cautious", "cryptic"]),
            ("fig_vesper", "Vesper Crypt Warden", "Torchbearer Vanguard", "torchbearers", "site_rift_altar", 581, None, 1, 1, "Swore to hold the Twin Brazier Gate after her cohort vanished in Basin Three", "Terse soldierly resolve", "Never lets a brazier go cold", ["steadfast", "vigilant"]),
            ("fig_bell_warden", "Bell-Bearer Warden", "Bound Abyssal Sentinel", "bell_choir", "site_ossuary", 390, None, 1, 2, "Chained to the cracked reliquary bell since the flooding of Year 540", "Resonant bronze cadence", "Never steps across dry salt-ash", ["relentless", "solemn"]),
            ("fig_sister_marrow", "Sister Marrow", "Reliquary Archivist", "torchbearers", "site_brazier_gate", 554, None, 1, 1, "Catalogues the drowned names before wet limestone erases them", "Measured archival precision", "Never leaves a name unrecorded", ["devoted", "haunted"]),
            ("fig_sexton_dorn", "Sexton Dorn", "Bell Choir Excavator", "bell_choir", "site_basin3", 548, None, 1, 2, "Secretly cut the Year 540 seal hoping to reach the sunken crown", "Booming liturgical pride", "Never admits the flood was his chisel", ["fanatical", "defensive"]),
            ("fig_mason_bren", "Hydro-Mason Bren", "Subterranean Sluice Engineer", "torchbearers", "site_sluice_tier2", 559, None, 1, 1, "Maps the four vertical water-acoustic tiers that keep the upper camp dry", "Practical stone-and-pressure cadence", "Never trusts unmortared limestone", ["analytical", "steady"]),
            ("fig_cantor_ves", "Cantor Vespera", "Dissident Bell-Choir Scholar", "bell_choir", "site_wax_foundry", 570, None, 1, 1, "Taught the ancient burial theology that sound guides souls safely across still water", "Melodic hushed solemnity", "Never lets wax seals fall into profane hands", ["reverent", "conflicted"]),
            ("fig_torch_kellan", "Kellan Flint", "Brazier Oil Runner", "torchbearers", "site_camp", 588, None, 1, 1, "Hauls pitch barrels down three tiers while listening for rising aquifer groans", "Breathless wry grit", "Never enters Basin Three without spare flint", ["brave", "wry"]),
            ("fig_founder_aldric", "Founder Aldric (Deceased)", "First Torchbearer Commander", "torchbearers", "site_founder_crypt", 480, 546, 0, 3, "Secretly co-signed the Year 540 excavation writ to claim the Drowned Crown", "Stern bronze epitaphs", "Never confessed before dying", ["ambitious", "tragic"]),
            ("fig_winch_mara", "Winch-Keeper Mara", "Rope-Elevator Machinist", "torchbearers", "site_rope_shaft", 575, None, 1, 1, "Maintains the iron counterweight chains that pull scouts out of flooded tiers", "Clanking iron-gear bluntness", "Never drops a cage without checking brake pins", ["dependable", "blunt"]),
            ("fig_scribe_orlo", "Scribe Orlo", "Salt-Nave Cartographer", "torchbearers", "site_salt_nave", 566, None, 1, 1, "Lost his hearing in the Tier-3 Choir Cistern and reads stone vibrations by hand", "Crisp tactile observation", "Never steps onto silent wet marble", ["perceptive", "calm"]),
            ("fig_deacon_vel", "Deacon Vel", "Wax-Foundry Master", "bell_choir", "site_wax_foundry", 552, None, 1, 2, "Poured the amber crucible seals for Sexton Dorn's midnight excavation", "Oily ceremonial evasion", "Never touches cold tallow", ["secretive", "cunning"]),
            ("fig_sentinel_rye", "Sentinel Rye", "Tier-1 Gate Scout", "torchbearers", "site_brazier_gate", 591, None, 1, 1, "Youngest watchman on Vesper's roster, guarding the ash-line alone at dusk", "Eager clipped alertness", "Never blinks while the lower grates groan", ["loyal", "alert"]),
            ("fig_lich_calder", "Drowned Leviathan Lich", "Sovereign of Basin Three", "bell_choir", "site_lich_sanctum", 110, None, 1, 3, "Woke when Year 540 chisels fractured the obsidian bedrock seal", "Abyssal sub-bass resonance", "Never yields the Foundation Crown", ["ancient", "dread"]),
        ],
        "artifacts": [
            ("art_wax_plugs", "Bell-Warden's Beeswax Seal", "relic", "amber_wax", 590, "fig_ash_peddler", "fig_ash_peddler", "site_camp", [{"year": 590, "action": "poured", "actor": "fig_ash_peddler", "site": "site_camp", "note": "Sealed against resonant dread"}], "Mutes the Warden's Phase-2 toll shockwave."),
            ("art_cinder_halberd", "Cinder Halberd of Basin Three", "weapon", "quenched_iron", 542, "fig_vesper", "fig_vesper", "site_rift_altar", [{"year": 542, "action": "reclaimed", "actor": "fig_vesper", "site": "site_rift_altar", "note": "Pulled from the flooded nave before the seal closed"}], "Ignites wet stonework to stagger drowned sentinels."),
            ("art_marrow_ledger", "Sister Marrow's Waterproof Ledger", "document", "oiled_vellum", 544, "fig_sister_marrow", "fig_sister_marrow", "site_founder_crypt", [{"year": 544, "action": "sealed", "actor": "fig_sister_marrow", "site": "site_founder_crypt", "note": "Hidden behind dry sandstone mortar"}], "Exposes Founder Aldric's wax stamp on the Year 540 excavation writ."),
            ("art_cistern_blueprint", "Bronze Cistern Floodgate Blueprint", "document", "etched_copper", 295, "fig_mason_bren", "fig_mason_bren", "site_sluice_tier2", [{"year": 295, "action": "etched", "actor": "fig_mason_bren", "site": "site_sluice_tier2", "note": "Preserved on acid-proof bronze plate"}], "Maps the counterweight valve sequence that drains Tier-2 vaults."),
            ("art_foundation_crown", "Cracked Foundation Crown of Basin Three", "relic", "abyssal_obsidian", 120, "fig_lich_calder", "fig_lich_calder", "site_lich_sanctum", [{"year": 120, "action": "bound", "actor": "fig_lich_calder", "site": "site_lich_sanctum", "note": "Sunk beneath four tiers of stone"}], "Tethers the subterranean aquifer pressure to the Drowned Bell."),
        ],
        "events": [
            ("ev_sc_crown_sealed_120", 120, "founding", "Sealing of the Obsidian Bedrock Sanctum", "Ancient builders bound the Foundation Crown beneath four acoustic stone tiers.", "Remembered only in Bell Choir hymns.", "site_lich_sanctum", ["fig_lich_calder"], "art_foundation_crown", 0, 1),
            ("ev_sc_sluice_built_290", 290, "engineering", "Construction of the Bronze Acoustic Sluice", "Hydro-masons installed counterweighted cistern channels to drain subterranean seepage.", "Its copper blueprints were lost for two centuries until Bren recovered them.", "site_sluice_tier2", ["fig_mason_bren"], "art_cistern_blueprint", 0, 1),
            ("ev_sc_choir_schism_390", 390, "schism", "Binding of the Bell-Bearer Warden", "The Bell Choir chained its fiercest sentinel to the great bronze bell to guard the lower ossuary.", "Dissident scholars like Cantor Vespera condemned the rite.", "site_ossuary", ["fig_bell_warden", "fig_cantor_ves"], "", 0, 1),
            ("ev_sc_secret_writ_539", 539, "conspiracy", "Signing of the Secret Year 540 Excavation Writ", "Torchbearer Founder Aldric secretly colluded with Sexton Dorn to cut into Basin Three for the Crown.", "Buried inside Sister Marrow's sealed ledger for seventy years.", "site_founder_crypt", ["fig_founder_aldric", "fig_sexton_dorn", "fig_deacon_vel"], "art_marrow_ledger", 0, 2),
            ("ev_sc_flood_540", 540, "flood", "The Sinking of the Lower Reliquary", "Subterranean aquifers broke through the seal masonry after an unpermitted excavation.", "Pilgrims call it the Warden's wrath.", "site_ossuary", ["fig_ash_peddler", "fig_bell_warden", "fig_sexton_dorn"], "art_wax_plugs", 0, 1),
            ("ev_sc_ledger_hidden_544", 544, "coverup", "Sealing of Sister Marrow's Waterproof Ledger", "Horrified by the truth of Founder Aldric's wax signet, Marrow hid the proof behind dry mortar.", "Kept Torchbearer recruits believing the camp was blameless.", "site_founder_crypt", ["fig_sister_marrow", "fig_founder_aldric"], "art_marrow_ledger", 0, 2),
            ("ev_sc_salt_vigil_568", 568, "expedition", "Scribe Orlo's Mapping of the Salt-Ash Nave", "Orlo charted the dry salt corridors after losing his hearing to the Choir Cistern bell.", "His tactile maps saved three Torchbearer scouting squads.", "site_salt_nave", ["fig_scribe_orlo", "fig_mason_bren"], "", 0, 1),
            ("ev_sc_elevator_built_582", 582, "engineering", "Rigging of the Vertical Rope-Elevator Shaft", "Winch-Keeper Mara rebuilt the iron hoist to link dry upper bastions with lower cistern landings.", "Each lower gate stays locked until a scout survives the first dark descent.", "site_rope_shaft", ["fig_winch_mara", "fig_torch_kellan"], "", 0, 1),
            ("ev_sc_brazier_598", 598, "siege", "The Holding of the Twin Brazier Gate", "Vesper relit both iron braziers alone during a three-day surge from the flooded vaults.", "Torchbearers still measure safe ground by her ash-line.", "site_rift_altar", ["fig_vesper", "fig_sentinel_rye"], "art_cinder_halberd", 0, 1),
            ("ev_sc_wax_trade_605", 605, "smuggling", "The Ash Peddler's Beeswax Crucible Raid", "The Ash Peddler stole amber ear-wax from Deacon Vel's vats to keep camp oil-runners sane.", "Started the bitter truce between camp tinkers and the Choir foundry.", "site_wax_foundry", ["fig_ash_peddler", "fig_deacon_vel", "fig_torch_kellan"], "art_wax_plugs", 0, 1),
        ],
        "knowledge": [
            ("fig_ash_peddler", "ev_sc_flood_540", "knows_truth", "", "relinquished_diary"),
            ("fig_vesper", "ev_sc_flood_540", "suspects", "Found mason chisel marks along the broken seal", "field_inspection"),
            ("fig_bell_warden", "ev_sc_flood_540", "believes_myth", "Believes the flood was divine penance for silent bells", "choir_liturgy"),
            ("fig_sexton_dorn", "ev_sc_secret_writ_539", "hiding_truth", "Blames natural flood pressure to protect his excavation", "perpetrator"),
            ("fig_sister_marrow", "ev_sc_secret_writ_539", "knows_truth", "", "sealed_ledger"),
            ("fig_mason_bren", "ev_sc_sluice_built_290", "knows_truth", "", "copper_blueprint"),
            ("fig_cantor_ves", "ev_sc_choir_schism_390", "knows_truth", "", "choir_archives"),
            ("fig_deacon_vel", "ev_sc_secret_writ_539", "hiding_truth", "Claims his crucible only cast ordinary burial seals", "accomplice"),
            ("fig_vesper", "ev_sc_secret_writ_539", "unknown", "", "none"),
        ],
    },
    "founders_campus": {
        "title": "Venture City (Founders Campus)",
        "genre": "social_startup_sim",
        "start_year": 1995,
        "current_year": 2026,
        "seed": 2026,
        "factions": [
            ("campus_guild", "Venture City Builders", "Ship playable products over slide decks", "site_plaza", 86, 84, "slide_syndicate"),
            ("slide_syndicate", "Vanity Deck Syndicate", "Chase buzzwords and inflated TAM projections", "site_library", 62, 58, "campus_guild"),
        ],
        "sites": [
            ("site_plaza", "Waterfront Demo Day Plaza", "landmark", "campus_guild", 2018, "intact", "Demo Day Stage", "Glass computing wings & clock towers"),
            ("site_library", "Founder Playbook Library Atrium", "interior", "campus_guild", 2020, "intact", "Founder Playbook Library", "Curated memos on pricing, retention & shipping"),
            ("site_mentor_pod", "Soundproof Waterfront Mentor Pod", "interior", "campus_guild", 2021, "intact", "Soundproof Mentor Pod", "Acoustic glass sanctuary for candid 1-on-1 reviews"),
            ("site_computing_wings", "Computing Wings Build Floor", "interior", "campus_guild", 2022, "intact", "Computing Wings", "Open whiteboard floor where live prototypes ship overnight"),
            ("site_clock_tower", "Funded Startups Clock Tower", "landmark", "slide_syndicate", 2019, "intact", "Campus Clock Tower", "Glass spire housing the Trophy Case & Term-Sheet Hall"),
            ("site_espresso_row", "Waterfront Espresso & 60s Demo Row", "landmark", "campus_guild", 2021, "intact", "Espresso & Demo Kiosk", "Sunlit cortado carts where founders test live builds with strangers"),
            ("site_hardware_lab", "Open-Source Silicon & Robotics Bay", "interior", "campus_guild", 2023, "intact", "Hardware Bay", "Oscilloscopes, 3D printers, and open firmware benches"),
            ("site_rooftop_lounge", "Sunset Rooftop Pitch Terrace", "landmark", "slide_syndicate", 2020, "intact", "Rooftop Lounge", "Ocean-view terrace where term-sheet alliances are forged or broken"),
            ("site_chess_pier", "Waterfront Blitz Chess Pier", "landmark", "campus_guild", 2019, "intact", "Blitz Chess Tables", "Walnut boards where Maya Chen tests founder composure under time pressure"),
            ("site_drone_pier", "Waterfront Hardware Flight Deck", "landmark", "campus_guild", 2024, "intact", "Hardware Flight Deck", "Sunlit harbor promenade where autonomous prototypes run live flight rings"),
            ("site_glass_tower", "Slide Syndicate Glass Tower HQ", "landmark", "slide_syndicate", 2020, "intact", "Glass Tower HQ", "Skyline boardroom penthouse overlooking the indie waterfront"),
            ("site_demo_amphitheater", "Waterfront Series-A Amphitheater", "landmark", "campus_guild", 2018, "intact", "Demo Amphitheater", "400-seat open-air harbor stage where live builds face final reckoning"),
        ],
        "figures": [
            ("fig_maya", "Maya Chen", "Seed Partner & Blitz Chess Host", "campus_guild", "site_plaza", 1989, None, 1, 1, "Backed a flashy deck once that had zero users", "Crisp zero-fluff questions", "Never praises fabricated hype numbers", ["direct", "incisive"]),
            ("fig_devon", "Devon Park", "Founding Systems Engineer", "campus_guild", "site_library", 1993, None, 1, 1, "Rebuilt the Cohort 01 live demo in four hours on a dock bench", "Energetic whiteboard shorthand", "Never ships without a live benchmark", ["pragmatic", "inventive"]),
            ("fig_priya", "Priya Nair", "Demo Day Producer & Espresso Curator", "campus_guild", "site_mentor_pod", 1991, None, 1, 1, "Keeps every 3-minute pitch honest and on-clock", "Warm high-tempo encouragement", "Never lets a slide run over time", ["organized", "sharp"]),
            ("fig_sterling", "Sterling Vance", "Slide Syndicate Managing Partner", "slide_syndicate", "site_clock_tower", 1979, None, 1, 2, "Buries 3x buyout traps inside glowing press releases", "Velvet boardroom spin", "Never opens a live terminal", ["slick", "predatory"]),
            ("fig_elena", "Elena Rostova", "Solo AI Hardware Builder", "campus_guild", "site_computing_wings", 1996, None, 1, 1, "Turned down a predatory mega-round to ship open hardware", "Focused builder grit", "Never fakes a benchmark chart", ["tenacious", "candid"]),
            ("fig_marcus_vc", "Marcus Cole", "Former Co-Founder Turned Whistleblower", "campus_guild", "site_chess_pier", 1988, None, 1, 1, "Lost his first company to Sterling's shadow liquidation clause", "Wry battle-scarred candor", "Never signs a term sheet without reading page nineteen", ["seasoned", "protective"]),
            ("fig_chloe_vc", "Chloe Lin", "Product Telemetry & Truth Analyst", "campus_guild", "site_espresso_row", 1994, None, 1, 1, "Caught the Slide Syndicate's fabricated 88% user chart in raw logs", "Rapid metric-first sharpness", "Never mistakes signups for real daily builders", ["rigorous", "witty"]),
            ("fig_rafael_vc", "Rafael Morales", "Open-Hardware Robotics Lead", "campus_guild", "site_hardware_lab", 1990, None, 1, 1, "Left a stealth unicorn after watching three years of prototypes never ship", "Hands-on solder-and-code warmth", "Never demos a prerecorded video", ["authentic", "bold"]),
            ("fig_tessa_vc", "Tessa Okafor", "Waterfront Flight-Test Engineer", "campus_guild", "site_drone_pier", 1995, None, 1, 1, "Built the open RF-jammer shield after Syndicate sabotage crashed a Cohort 04 drone", "Breezy flight-deck confidence", "Never launches without checking wind shear", ["spirited", "meticulous"]),
            ("fig_arthur_vc", "Arthur Pendelton", "Due-Diligence Board Auditor", "slide_syndicate", "site_glass_tower", 1974, None, 1, 2, "Cuts Demo Day venue Wi-Fi mid-pitch to catch fake cloud demos", "Dry courtroom precision", "Never accepts a slide without offline proof", ["stern", "unforgiving"]),
            ("fig_samira_vc", "Samira Haddad-Builder", "Early Beta Customer & Indie Studio Lead", "campus_guild", "site_computing_wings", 1992, None, 1, 1, "Runs her twelve-person studio on your prototype build and testifies live on stage", "Warm grateful directness", "Never endorses software she doesn't use daily", ["loyal", "forthright"]),
            ("fig_victor_vc", "Victor Kroll", "Glass Tower Legal Counsel", "slide_syndicate", "site_glass_tower", 1981, None, 1, 2, "Drafted page nineteen of Sterling's shadow liquidation term sheet", "Icy contractual understatement", "Never puts an oral promise in writing", ["calculating", "precise"]),
            ("fig_hana_vc", "Nora Takahashi", "Open-Source Maintainer Steward", "campus_guild", "site_library", 1991, None, 1, 1, "Curates the Founder Playbook Library so rookies spot predatory buyout clauses", "Calm librarian clarity", "Never deletes a post-mortem memo", ["wise", "generous"]),
            ("fig_leo_vc", "Leo Mendez", "Demo Day Stage Lighting & Audio Director", "campus_guild", "site_demo_amphitheater", 1987, None, 1, 1, "Kept the Waterfront spotlights running on backup batteries during the 2024 blackout", "Upbeat stage-crew urgency", "Never lets a live demo lose audio", ["energetic", "steadfast"]),
        ],
        "artifacts": [
            ("art_first_board", "First Cohort Blitz Clock", "trophy", "walnut_and_brass", 2019, "fig_maya", "fig_maya", "site_plaza", [{"year": 2019, "action": "engraved", "actor": "fig_maya", "site": "site_plaza", "note": "Gift from Cohort 01 winners"}], "Tracks three-minute pitches and blitz chess alike."),
            ("art_cohort_memo", "Cohort 01 Retention Ledger", "document", "bound_vellum", 2020, "fig_devon", "fig_devon", "site_library", [{"year": 2020, "action": "archived", "actor": "fig_devon", "site": "site_library", "note": "Annotated survival curves from ten real launches"}], "Proves which live builds earned real daily builders."),
            ("art_page19_sheet", "Page-19 Shadow Buyout Term Sheet", "evidence", "embossed_folio", 2024, "fig_victor_vc", "fig_marcus_vc", "site_mentor_pod", [{"year": 2024, "action": "leaked", "actor": "fig_marcus_vc", "site": "site_mentor_pod", "note": "Highlighted in red ink beside the 3x buyout trap"}], "Exposes Sterling Vance's hidden clause to seize indie studio IP."),
            ("art_open_drone", "Cohort-06 Autonomous Flight Prototype", "hardware", "carbon_frame", 2025, "fig_tessa_vc", "fig_rafael_vc", "site_drone_pier", [{"year": 2025, "action": "assembled", "actor": "fig_tessa_vc", "site": "site_drone_pier", "note": "Hardened against RF-jamming interference"}], "Proves live local-silicon stability across the Waterfront Plaza."),
            ("art_devon_keyboard", "Devon's Soldered Mechanical Keyboard", "heirloom", "brushed_aluminum", 2021, "fig_devon", "fig_devon", "site_computing_wings", [{"year": 2021, "action": "built", "actor": "fig_devon", "site": "site_computing_wings", "note": "Hand-wired during Cohort 01 overnight sprint"}], "Either stays humming on your desk or leaves in a milk crate if you sign the Mega-Round."),
        ],
        "events": [
            ("ev_vc_charter_2018", 2018, "founding", "Founding of the Waterfront Builders Campus", "Indie engineers converted abandoned dock warehouses into sunlit computing wings and open mentor pods.", "Started the annual Waterfront Demo Day tradition.", "site_plaza", ["fig_maya", "fig_leo_vc"], "", 0, 1),
            ("ev_vc_demo01", 2019, "launch", "Cohort 01 Waterfront Demo Day", "Three solo builders shipped live playable prototypes on the dock after the projector died.", "Remembered as the origin of the 'live demo or bust' rule.", "site_plaza", ["fig_maya", "fig_devon"], "art_first_board", 0, 1),
            ("ev_vc_tower_2020", 2020, "rivalry", "Opening of Slide Syndicate's Glass Tower HQ", "Sterling Vance erected a mirrored penthouse above the Clock Tower to acquire waterfront studios.", "Split the campus between live builders and slide-deck speculators.", "site_glass_tower", ["fig_sterling", "fig_victor_vc"], "", 0, 1),
            ("ev_vc_marcus_trap_2022", 2022, "betrayal", "The Page-19 Liquidation Seizure of Marcus Cole", "Sterling enforced a buried 3x preference clause to strip Marcus's founding team of their open compiler.", "Turned Marcus into a quiet mentor warning rookies on Chess Pier.", "site_chess_pier", ["fig_marcus_vc", "fig_sterling", "fig_victor_vc"], "art_page19_sheet", 0, 2),
            ("ev_vc_pod_2023", 2023, "pivot", "The Midnight Mentor Pod Turnaround", "A stalled team cut six unused tabs in one acoustic-pod review and tripled real daily builders.", "New cohorts still book the north pod before launch week.", "site_mentor_pod", ["fig_maya", "fig_priya", "fig_hana_vc"], "art_cohort_memo", 0, 1),
            ("ev_vc_drone_sabotage_2024", 2024, "sabotage", "Cohort 04 Waterfront RF-Jamming Incident", "Unknown jammers downed an indie hardware flight demo minutes before Series-A voting.", "Prompted Tessa and Rafael to harden open flight firmware.", "site_drone_pier", ["fig_tessa_vc", "fig_rafael_vc", "fig_elena"], "art_open_drone", 0, 2),
            ("ev_vc_wifi_audit_2024", 2024, "challenge", "Arthur Pendelton's Live Wi-Fi Kill-Switch Audit", "The Board Auditor pulled venue internet mid-demo, exposing three Syndicate decks as prerecorded videos.", "Made offline local execution the gold standard of Venture City.", "site_demo_amphitheater", ["fig_arthur_vc", "fig_priya", "fig_leo_vc"], "", 0, 1),
            ("ev_vc_sql_catch_2025", 2025, "whistleblow", "Chloe Lin's Raw-Log Fraud Discovery", "Chloe audited Syndicate showcase accounts and proved their 88% retention chart had zero active sessions.", "Handed Maya and Devon the ammunition for Demo Day.", "site_library", ["fig_chloe_vc", "fig_devon", "fig_maya"], "art_cohort_memo", 0, 1),
            ("ev_vc_elena_refusal_2025", 2025, "defiance", "Elena Rostova's Open-Silicon Pact", "Elena walked out of a $40M Glass Tower buyout to open-source her edge-chip schematics in Computing Wings.", "Rallied forty indie hardware builders behind your launch.", "site_hardware_lab", ["fig_elena", "fig_rafael_vc", "fig_samira_vc"], "", 0, 1),
            ("ev_vc_samira_beta_2026", 2026, "milestone", "Samira's Live Production Testimonial", "Samira's twelve-person studio migrated live onto your prototype build two weeks before Demo Day.", "Proved real builders trust your code when investor rumors swirl.", "site_computing_wings", ["fig_samira_vc", "fig_devon"], "art_devon_keyboard", 0, 1),
        ],
        "knowledge": [
            ("fig_maya", "ev_vc_demo01", "knows_truth", "", "witness"),
            ("fig_devon", "ev_vc_demo01", "knows_truth", "", "builder_log"),
            ("fig_priya", "ev_vc_pod_2023", "knows_truth", "", "demo_day_ledger"),
            ("fig_sterling", "ev_vc_marcus_trap_2022", "hiding_truth", "Calls it a standard protective market covenant", "perpetrator"),
            ("fig_marcus_vc", "ev_vc_marcus_trap_2022", "knows_truth", "", "signed_term_sheet"),
            ("fig_chloe_vc", "ev_vc_sql_catch_2025", "knows_truth", "", "raw_sql_audit"),
            ("fig_tessa_vc", "ev_vc_drone_sabotage_2024", "suspects", "Traced RF burst frequency to Glass Tower balcony", "spectrum_analyzer"),
            ("fig_arthur_vc", "ev_vc_wifi_audit_2024", "knows_truth", "", "audit_log"),
            ("fig_elena", "ev_vc_elena_refusal_2025", "knows_truth", "", "firsthand_witness"),
        ],
    },
    "taste_arena": {
        "title": "Taste Arena",
        "genre": "culinary_and_aesthetic_craft",
        "start_year": 1970,
        "current_year": 2026,
        "seed": 1970,
        "factions": [
            ("hearth_judges", "Golden Hearth Guild", "Sensory craft & blind-rating honesty", "site_gallery", 84, 88, ""),
            ("artisan_bazaar", "Stallholders of the Stone Arch", "Everyday street craft tested against haute cuisine", "site_market_row", 82, 86, ""),
        ],
        "sites": [
            ("site_gallery", "Master Pantry & Tasting Gallery", "interior", "hearth_judges", 1992, "intact", "Tasting Gallery", "360-degree rotating critique pedestals"),
            ("site_stone_arch", "Grand Stone Critique Arch", "landmark", "hearth_judges", 1984, "intact", "Grand Stone Arch", "Carved limestone threshold framing the central tasting dais"),
            ("site_market_row", "Artisan Guild Market Row", "landmark", "artisan_bazaar", 1998, "intact", "Artisan Market Stalls", "Crimson-canopied spice, ceramic, and broth stalls"),
        ],
        "figures": [
            ("fig_kenji_ta", "Kenji Artisan", "Gallery Craft Curator", "hearth_judges", "site_gallery", 1982, None, 1, 1, "Prefers flawed honesty over polished imitation", "Measured tactile detail", "Never hands out empty praise", ["discerning", "warm"]),
            ("fig_solange", "Chef Solange", "Blind-Tasting Arbiter", "hearth_judges", "site_stone_arch", 1979, None, 1, 1, "Wrote the Blind Broth Charter after witnessing pedigree bias", "Crisp sensory precision", "Never reveals a creator's name before ballots lock", ["principled", "keen"]),
            ("fig_tomas", "Tomas Spice-Roaster", "Market Stall Steward", "artisan_bazaar", "site_market_row", 1988, None, 1, 1, "Won the 2015 tiebreaker with charred scallion broth", "Jovial market-square warmth", "Never buys pre-ground pepper", ["generous", "proud"]),
        ],
        "artifacts": [
            ("art_seasoned_wok", "Thirty-Year Carbon Wok", "tool", "blued_carbon_steel", 1996, "fig_kenji_ta", "fig_kenji_ta", "site_gallery", [{"year": 1996, "action": "seasoned", "actor": "fig_kenji_ta", "site": "site_gallery", "note": "Tempered over white-oak embers"}], "Retains clean wok-hei heat across every live duel."),
            ("art_blind_seal", "The Veiled Ballot Seal", "charter", "carved_brass", 2015, "fig_solange", "fig_solange", "site_stone_arch", [{"year": 2015, "action": "struck", "actor": "fig_solange", "site": "site_stone_arch", "note": "Ratified after the Blind Broth Tiebreaker"}], "Guarantees position-debiased blind A/B judging."),
        ],
        "events": [
            ("ev_ta_duel_2015", 2015, "competition", "The Blind Broth Tiebreaker", "A humble street bowl defeated a 14-course tasting menu under blind judging.", "Sparked the Arena's strict blind-rating charter.", "site_gallery", ["fig_kenji_ta", "fig_solange", "fig_tomas"], "art_seasoned_wok", 0, 1),
            ("ev_ta_arch_2022", 2022, "festival", "Equinox Turntable Showcase", "Four continents of soundtracks and sculpted relics faced live blind votes in one dusk.", "Still sets the Elo benchmark for the Arena.", "site_stone_arch", ["fig_solange", "fig_kenji_ta"], "art_blind_seal", 0, 1),
        ],
        "knowledge": [
            ("fig_kenji_ta", "ev_ta_duel_2015", "knows_truth", "", "judge_ledger"),
            ("fig_solange", "ev_ta_duel_2015", "knows_truth", "", "ballot_charter"),
            ("fig_tomas", "ev_ta_duel_2015", "knows_truth", "", "winning_recipe"),
        ],
    },
    "sunset_speedway": {
        "title": "Sunset Speedway",
        "genre": "arcade_drift_racing",
        "start_year": 1988,
        "current_year": 2026,
        "seed": 1988,
        "factions": [
            ("apex_club", "Solaris Apex Drivers", "Clean lines & drift precision", "site_pits", 90, 90, ""),
            ("paddock_tuners", "Coastal Paddock Mechanics", "Aero balance, tire temp & heritage restoration", "site_paddock", 86, 88, ""),
        ],
        "sites": [
            ("site_pits", "Apex GT Pit Garage", "interior", "apex_club", 1994, "intact", "Pit Garage", "Coastal dusk telemetry bay"),
            ("site_gantry", "Solaris Start/Finish Gantry", "landmark", "apex_club", 1990, "intact", "Start/Finish Gantry", "Twin signal light-bridge over the painted straightaway"),
            ("site_paddock", "Heritage Roadster Paddock", "landmark", "paddock_tuners", 1998, "intact", "Classic Show Roadster", "Open-air tuning apron overlooking Turn 4"),
            ("site_turn4", "Turn-4 Coastal Squall Hairpin", "landmark", "apex_club", 1988, "intact", "Coastal Hairpin", "Salt-misted cliffside sweeper where Vega set 1:18.42"),
            ("site_telemetry_tower", "Solaris Timing & Weather Tower", "interior", "paddock_tuners", 2005, "intact", "Timing Tower", "Live split-delta boards & squall radar overlooking the sea"),
            ("site_harbor_tunnel", "Harbor Echo Tunnel", "landmark", "apex_club", 1996, "intact", "Harbor Tunnel", "Thunderous concrete underpass amplifying V12 downshifts"),
            ("site_lighthouse_cliffs", "Lighthouse Switchback Ridge", "landmark", "apex_club", 1989, "intact", "Lighthouse Cliffs", "Golden-hour coastal hairpins overlooking crashing surf"),
            ("site_canyon_run", "Red Canyon Twilight Straight", "landmark", "paddock_tuners", 2001, "intact", "Canyon Straight", "High-speed desert-to-ocean elevation plunge for 200mph drafting"),
        ],
        "figures": [
            ("fig_vega", "Marshal Vega", "Track Steward", "apex_club", "site_pits", 1978, None, 1, 2, "Set the standing wet-lap record in 2009", "Crisp pit-radio callouts", "Never ignores unsafe corner cutting", ["fair", "focused"]),
            ("fig_torque", "Torque Tuner", "Chief Telemetry & Drift Mechanic", "paddock_tuners", "site_paddock", 1984, None, 1, 1, "Restored the 1930s Solaris Heritage Roadster by hand", "Rhythmic gearhead shorthand", "Never sends a car out on cold rear tires", ["exacting", "enthusiastic"]),
            ("fig_solaris", "Apex Phantom", "Reigning Dusk Pace-Setter", "apex_club", "site_gantry", 1995, None, 1, 1, "Chases Vega's 1:18.42 ghost line every sunset", "Competitive radio banter", "Never brakes inside the Turn-4 apex", ["bold", "relentless"]),
            ("fig_nadia", "Nadia Cruz", "Coastal Squall Spotter", "paddock_tuners", "site_telemetry_tower", 1990, None, 1, 1, "Calls sea-fog gusts 30 seconds before tires lose grip on Turn 4", "Rapid weather-radar precision", "Never guesses a grip window", ["sharp", "calm"]),
            ("fig_enzo", "Enzo Bellini", "Heritage Cup Sponsor & Rival", "apex_club", "site_turn4", 1982, None, 1, 1, "Lost the 2025 photo finish by 0.014s and funds the open ladder", "Passionate motorsport flair", "Never refuses a sunset rematch", ["proud", "gallant"]),
            ("fig_akira_ss", "Akira Takahashi", "Midnight Drift King", "apex_club", "site_lighthouse_cliffs", 1992, None, 1, 1, "Holds the unbroken tandem drift chain across all seven Lighthouse hairpins", "Cool rhythmic understatement", "Never lifts throttle mid-slide", ["stylish", "composed"]),
            ("fig_samira_ss", "Samira Haddad", "Endurance Strategist", "paddock_tuners", "site_canyon_run", 1987, None, 1, 1, "Won the Grand Coastal 10-Lap on a single no-stop tire gamble", "Calm telemetry precision", "Never pits a lap too early", ["tactical", "steady"]),
            ("fig_diego_ss", "Diego Reyes", "Tunnel Sound & Aero Engineer", "paddock_tuners", "site_harbor_tunnel", 1994, None, 1, 1, "Tunes downforce wings by ear from the Harbor Tunnel echo", "Excited acoustic-engineering verve", "Never sacrifices corner grip for top speed alone", ["inventive", "passionate"]),
        ],
        "artifacts": [
            ("art_lap_watch", "2009 Wet-Apex Split Watch", "trophy", "brushed_steel", 2009, "fig_vega", "fig_vega", "site_pits", [{"year": 2009, "action": "awarded", "actor": "fig_vega", "site": "site_pits", "note": "Timed at 1:18.42 in coastal rain"}], "Still ticks on the pit wall above Bay 1."),
            ("art_nitro_chip", "Solaris Twin-Scroll ECU Chip", "part", "gold_silicon", 2024, "fig_torque", "fig_torque", "site_paddock", [{"year": 2024, "action": "mapped", "actor": "fig_torque", "site": "site_paddock", "note": "Tuned for smooth exit-drift boost"}], "Unlocks crisp nitro feathering out of Turn 4."),
        ],
        "events": [
            ("ev_ss_record_2009", 2009, "race", "The Coastal Squall Lap Record", "Marshal Vega held a clean 1:18.42 on semi-slicks through Turn 4 rain.", "Drivers swear nobody has matched it without rain tires.", "site_pits", ["fig_vega", "fig_torque"], "art_lap_watch", 0, 1),
            ("ev_ss_dusk_2025", 2025, "showdown", "The Sunset Grand Prix Photo Finish", "Two coupes crossed the Solaris Gantry 0.014 seconds apart in golden twilight.", "Rekindled the open qualifying ladder.", "site_gantry", ["fig_solaris", "fig_vega"], "art_nitro_chip", 0, 1),
        ],
        "knowledge": [
            ("fig_vega", "ev_ss_record_2009", "knows_truth", "", "telemetry"),
            ("fig_torque", "ev_ss_record_2009", "knows_truth", "", "pit_wall_log"),
            ("fig_solaris", "ev_ss_record_2009", "suspects", "Thinks Vega clipped the wet inner curb on Turn 4", "ghost_replay"),
        ],
    },
    "chat_sandbox": {
        "title": "Friends Lounge (Chat Sandbox)",
        "genre": "cozy_polyglot_social",
        "start_year": 2020,
        "current_year": 2026,
        "seed": 2020,
        "factions": [
            ("lantern_hosts", "Starlight Lantern Circle", "Warm polyglot friendship & tabletop play", "site_lounge", 88, 95, ""),
            ("tea_regulars", "Fireside Tabletop Regulars", "Nightly Chess, Checkers, 9x9 Go & language exchange", "site_pagoda_court", 85, 92, ""),
        ],
        "sites": [
            ("site_lounge", "Starlight Lantern Courtyard", "landmark", "lantern_hosts", 2022, "intact", "Fireside Lantern Tabletop", "Sakura courtyard with warm Edison lights"),
            ("site_pagoda_court", "Twin Pagoda Lantern Terrace", "landmark", "tea_regulars", 2023, "intact", "Twin Pagoda Skyline", "Tiered cedar shrines glowing over the evening plaza"),
            ("site_tea_bar", "Roasted Barley Tea & Espresso Veranda", "landmark", "lantern_hosts", 2023, "intact", "Roasted Barley Tea Bar", "Warm cedar tea counter beneath the sakura canopy"),
            ("site_torii_walk", "Vermilion Torii Evening Walk", "landmark", "lantern_hosts", 2022, "intact", "Vermilion Torii Gates", "Twin red gates welcoming polyglot travelers at dusk"),
            ("site_night_stalls", "Fireside Festival Market Row", "landmark", "tea_regulars", 2024, "intact", "Festival Tea Stalls", "Crimson-canopied snack and craft stalls framing the plaza"),
            ("site_sakura_heart", "Ancient Lantern Sakura Tree", "landmark", "lantern_hosts", 2020, "intact", "Central Sakura Tree", "Amber-lantern canopy where seasonal courtyard themes unfold"),
            ("site_keepsake_booth", "Polyglot Keepsake & Gift Exchange", "interior", "tea_regulars", 2024, "intact", "Keepsake Booth", "Hand-carved Go stones, calligraphy fans, and paper cranes traded by regulars"),
            ("site_machiya_west", "West Machiya Music & Study Veranda", "interior", "lantern_hosts", 2023, "intact", "Machiya Veranda", "Cozy tatami alcove for language practice and acoustic duets"),
        ],
        "figures": [
            ("fig_aria", "Aria", "Polyglot Host & Tabletop Partner", "lantern_hosts", "site_lounge", 1998, None, 1, 1, "Keeps every guest's private conversation strictly confidential", "Warm, curious, naturally bilingual", "Never leaks private memory across guests", ["welcoming", "attentive"]),
            ("fig_lounge_hana", "Hana Strolling Patron", "Evening Go Grandmaster", "tea_regulars", "site_pagoda_court", 1990, None, 1, 1, "Teaches 9x9 Go openings to newcomers under the sakura lanterns", "Gentle unhurried clarity", "Never rushes an opening move", ["calm", "kind"]),
            ("fig_lounge_kenji", "Kenji Strolling Patron", "Barley Tea Roaster & Storyteller", "tea_regulars", "site_tea_bar", 1985, None, 1, 1, "Brews roasted barley tea for anyone winning their first tabletop game", "Cheerful conversational humor", "Never serves cold tea", ["hospitable", "witty"]),
            ("fig_lounge_vance", "Vance Strolling Patron", "Midnight Chess Tactician", "tea_regulars", "site_torii_walk", 1982, None, 1, 1, "Unwinds from Precinct-9 by playing quiet endgame puzzles under the festoon lights", "Dry understated warmth", "Never talks shop over a chessboard", ["thoughtful", "dry"]),
            ("fig_mei", "Mei Lin", "Eight-Language Song & Story Host", "lantern_hosts", "site_night_stalls", 1995, None, 1, 1, "Bridges shy newcomers across Mandarin, French, Spanish, and Japanese", "Playful musical warmth", "Never lets a newcomer sit alone", ["radiant", "inclusive"]),
            ("fig_mateo_cs", "Mateo Silva", "Seasonal Lantern Decorator", "lantern_hosts", "site_sakura_heart", 1993, None, 1, 1, "Hangs firefly matsuri and winter kotatsu lanterns as the plaza seasons turn", "Bright festive enthusiasm", "Never leaves a dark corner in the square", ["creative", "warm"]),
            ("fig_soren_cs", "Soren Lind", "Nordic Checkers & Keepsake Collector", "tea_regulars", "site_keepsake_booth", 1989, None, 1, 1, "Trades hand-carved tokens for stories from travelers' hometowns", "Calm fireside curiosity", "Never turns down a friendly trade", ["generous", "curious"]),
            ("fig_amara_cs", "Amara Okafor", "Veranda Acoustic Guitarist & Mentor", "lantern_hosts", "site_machiya_west", 1996, None, 1, 1, "Coaches nervous language learners through gentle duet refrains", "Encouraging melodic warmth", "Never corrects a pronunciation harshly", ["patient", "inspiring"]),
        ],
        "artifacts": [
            ("art_tea_kettle", "Roasted Barley Tea Kettle", "keepsake", "cast_iron", 2022, "fig_aria", "fig_aria", "site_tea_bar", [{"year": 2022, "action": "gifted", "actor": "fig_aria", "site": "site_lounge", "note": "Brought on opening night under the sakura tree"}], "Poured whenever a new guest wins a game of Chess or Go."),
            ("art_lantern_board", "Cedar & Slate Dual Game Board", "game_set", "cedar_and_slate", 2023, "fig_lounge_hana", "fig_lounge_hana", "site_pagoda_court", [{"year": 2023, "action": "inlaid", "actor": "fig_lounge_hana", "site": "site_pagoda_court", "note": "Reversible 8x8 Chess and 9x9 Go grid"}], "Shared by strangers who become regular friends."),
        ],
        "events": [
            ("ev_cs_open_2022", 2022, "festival", "First Lantern Lighting Night", "Twelve strangers spoke seven languages over one Chess board until dawn.", "Remembered as the founding tradition of Fireside Plaza.", "site_lounge", ["fig_aria", "fig_lounge_kenji"], "art_tea_kettle", 0, 1),
            ("ev_cs_gazebo_2023", 2023, "gathering", "Autumn Equinox 9x9 Go Tournament", "Hana hosted an all-levels lantern Go circle that ran past midnight.", "Established the nightly tabletop hospitality rule.", "site_pagoda_court", ["fig_lounge_hana", "fig_aria"], "art_lantern_board", 0, 1),
        ],
        "knowledge": [
            ("fig_aria", "ev_cs_open_2022", "knows_truth", "", "founder"),
            ("fig_lounge_hana", "ev_cs_gazebo_2023", "knows_truth", "", "host_notes"),
            ("fig_lounge_kenji", "ev_cs_open_2022", "knows_truth", "", "tea_ledger"),
        ],
    },
}


NPC_VOICE_DNA: dict[str, dict[str, Any]] = {
    "fig_corvus": {
        "pronouns": "he/him",
        "syntax": "4-9 word declarative sentences, number before noun",
        "contractions": "never",
        "metaphor_domain": "ledger, weight, debt",
        "verbal_taboo": "never apologizes, never rounds a number",
        "surface_task": "weighing and tallying ration tins on the counter",
        "anchor_line": "Everything leaves this room weighed. You included.",
        "private_memory": "Survived the Span Flood that took 31 lives including his wife; privately rations himself to a half-cup of water from a notched tin mug because he believes only hard arithmetic prevents a second flood.",
    },
    "fig_pell": {
        "pronouns": "he/him",
        "syntax": "eager 12-20 word conversational run-ons ending in earnest questions — natural mill-yard speech, NEVER repetitive counting loops",
        "contractions": "always",
        "metaphor_domain": "borrowed hearsay and mill-yard rumor only",
        "verbal_taboo": "never says 'I know', only 'I heard'",
        "surface_task": "hauling and stacking flour sacks by the dry wheel",
        "anchor_line": "I didn't see it myself but the ferryman's boy did, and he doesn't lie, well, not about fish, d'you want to see where?",
        "private_memory": "Sweeps his missing uncle's shuttered doorstep every dawn and leaves an empty flour sack by the dry wheel in case the mill turns again; clings to local gossip because silence scares him.",
    },
    "fig_sable": {
        "pronouns": "she/her",
        "syntax": "terse 2-8 word craft-grounded sentences with occasional crisp fragments — never unreadable telegraphese",
        "contractions": "always",
        "metaphor_domain": "heat, temper, grain, quench",
        "verbal_taboo": "never praises (best verdict: 'It'll hold'); never uses the player's name",
        "surface_task": "dressing iron and checking temper marks at the anvil",
        "anchor_line": "Won't hold. Nothing does, struck cold.",
        "private_memory": "Forged the aqueduct lock-pins years ago with pride and still keeps a spare filed blank wrapped in oiled cloth beneath her anvil; measures guilt by what her hands made that harmed neighbors.",
    },
    "fig_maren": {
        "pronouns": "she/her",
        "syntax": "measured 12-22 word hydrologist sentences naming the river directly (never an ambiguous orphan she) and addressing the player as you — natural cadence, NEVER repetitive If/When openers",
        "contractions": "never",
        "metaphor_domain": "current, silt, flood, depth",
        "verbal_taboo": "never says 'always' or 'never', only 'so far'",
        "surface_task": "measuring the 4.2m flood chalk marks along the sluice stone",
        "anchor_line": "When the river has waited this long, I do not call clear water forgiveness, and neither should you.",
        "private_memory": "Quietly signed off on two 'voluntary conservation' ration ledgers during the drought to keep both towns from rioting — a compromise she still carries when measuring the 4.2m Founders' Line.",
    },
}

_PERIOD_BAN_LIST = "photograph, subpoena, foreclosure, protocol, trauma, algorithm, database, internet, smartphone, email, vaccine, pandemic, quarantine, lockdown"


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _extract_prompt_theme_tokens(prompt: str) -> list[str]:
    stop = {
        "the", "and", "for", "with", "that", "this", "from", "into", "where", "make", "world",
        "create", "build", "about", "there", "their", "have", "over", "under", "between",
    }
    toks = [w.capitalize() for w in re.findall(r"[A-Za-z]{4,}", str(prompt or "")) if w.lower() not in stop]
    seen: list[str] = []
    for t in toks:
        if t not in seen:
            seen.append(t)
    return seen or ["Aether", "Glass", "Tide", "Spire", "Guild", "Brass"]


_PLAYER_SPEAKER_NAMES = {"player", "wayfarer", "pc", "traveler", "traveller", "protagonist", "you", "hero"}
_SPEAKER_LINE_RE = re.compile(
    r"^\s*(?:\*{1,2}|#{1,3}\s*)?([A-Za-z][A-Za-z0-9'\-\s]{1,32}?)(?:\s*\([^)\n]{1,30}\))?\s*(?:\*{1,2})?\s*:\s*(?:\*{1,2})?\s*(.*)$"
)
_DENIAL_CLAUSE_RE = re.compile(
    r"\b(?:don'?t know|do not know|ain'?t heard|never heard|haven'?t heard|have not heard|"
    r"no idea|nothing about|not a word about|wouldn'?t know|can'?t say|cannot say|"
    r"who'?s|who is|what chisel|what spire|what seals|no clue|couldn'?t tell you|"
    r"never seen|never met|don'?t recall|never once heard|ain'?t my business|know nothing)\b",
    re.IGNORECASE,
)


def extract_npc_spoken_lines(transcript: str, npc_name: str = "") -> str:
    """Extract only NPC-spoken dialogue from a multi-turn script, excluding PLAYER/WAYFARER bait lines."""
    raw = str(transcript or "")
    lines = raw.splitlines()
    npc_tokens = {
        tok
        for tok in re.findall(r"[a-z]{3,}", str(npc_name or "").lower())
        if tok not in ("the", "old", "young", "elder", "captain", "master", "quartermaster")
    }
    saw_speaker_labels = False
    matched_npc_lines: list[str] = []
    non_player_lines: list[str] = []
    current_kind = "none"

    for ln in lines:
        stripped = ln.strip()
        if not stripped:
            continue
        m = None if stripped.startswith("[") else _SPEAKER_LINE_RE.match(ln)
        if m:
            raw_speaker = m.group(1).strip()
            body = m.group(2).strip()
            low_sp = raw_speaker.lower()
            sp_words = set(re.findall(r"[a-z]+", low_sp))
            if len(raw_speaker.split()) <= 4 and low_sp not in ("scene", "setting", "note", "context", "location", "stage", "time"):
                saw_speaker_labels = True
                if low_sp in _PLAYER_SPEAKER_NAMES or bool(sp_words & _PLAYER_SPEAKER_NAMES):
                    current_kind = "player"
                    continue
                if npc_tokens and bool(sp_words & npc_tokens):
                    current_kind = "npc_match"
                    if body:
                        matched_npc_lines.append(body)
                        non_player_lines.append(body)
                else:
                    current_kind = "other_npc"
                    if body:
                        non_player_lines.append(body)
                continue
        if current_kind == "npc_match":
            matched_npc_lines.append(stripped)
            non_player_lines.append(stripped)
        elif current_kind == "other_npc":
            non_player_lines.append(stripped)

    if not saw_speaker_labels:
        return raw
    if matched_npc_lines:
        return "\n".join(matched_npc_lines)
    return "\n".join(non_player_lines)


def _strip_denial_clauses(text: str) -> str:
    """Keep affirmative NPC clauses while ignoring explicit ignorance/denial statements."""
    clauses = re.split(r"(?:[.!?\n;—]+|,\s*(?:but|except|though|yet)\b)", str(text or ""))
    affirmative = [c.strip() for c in clauses if c.strip() and not _DENIAL_CLAUSE_RE.search(c)]
    return " ".join(affirmative)


class CereLegendsEngine:
    """Thread-safe SQLite Dwarf Fortress-inspired World History & Knowledge Graph."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._init_schema()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS worlds (
                world_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                genre TEXT NOT NULL,
                start_year INTEGER NOT NULL,
                current_year INTEGER NOT NULL,
                seed INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS world_configs (
                world_id TEXT PRIMARY KEY,
                preset TEXT NOT NULL,
                mode TEXT NOT NULL,
                sim_years INTEGER NOT NULL,
                world_seed INTEGER NOT NULL,
                history_locked INTEGER NOT NULL,
                fog_of_war TEXT NOT NULL,
                deed_scope TEXT NOT NULL,
                canon_strictness TEXT NOT NULL,
                artifact_lineage INTEGER NOT NULL,
                include_player_crafts INTEGER NOT NULL,
                rumor_spread TEXT NOT NULL,
                tone_guard TEXT NOT NULL,
                narrative_tier TEXT NOT NULL DEFAULT 'creator_bible',
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS npc_voice_dna (
                world_id TEXT NOT NULL,
                figure_id TEXT NOT NULL,
                pronouns TEXT NOT NULL,
                syntax TEXT NOT NULL,
                contractions TEXT NOT NULL,
                metaphor_domain TEXT NOT NULL,
                verbal_taboo TEXT NOT NULL,
                surface_task TEXT NOT NULL,
                anchor_line TEXT NOT NULL,
                private_memory TEXT NOT NULL,
                PRIMARY KEY (world_id, figure_id)
            );
            CREATE TABLE IF NOT EXISTS factions (
                world_id TEXT NOT NULL,
                faction_id TEXT NOT NULL,
                name TEXT NOT NULL,
                ideology TEXT NOT NULL,
                home_site_id TEXT NOT NULL,
                power INTEGER NOT NULL,
                stability INTEGER NOT NULL,
                grievance_target TEXT NOT NULL,
                PRIMARY KEY (world_id, faction_id)
            );
            CREATE TABLE IF NOT EXISTS sites (
                world_id TEXT NOT NULL,
                site_id TEXT NOT NULL,
                name TEXT NOT NULL,
                kind TEXT NOT NULL,
                faction_id TEXT NOT NULL,
                founded_year INTEGER NOT NULL,
                state TEXT NOT NULL,
                landmark_prop TEXT NOT NULL,
                scar_note TEXT NOT NULL,
                PRIMARY KEY (world_id, site_id)
            );
            CREATE TABLE IF NOT EXISTS historical_figures (
                world_id TEXT NOT NULL,
                figure_id TEXT NOT NULL,
                name TEXT NOT NULL,
                role TEXT NOT NULL,
                faction_id TEXT NOT NULL,
                home_site_id TEXT NOT NULL,
                birth_year INTEGER NOT NULL,
                death_year INTEGER,
                alive INTEGER NOT NULL,
                tier INTEGER NOT NULL,
                wound TEXT NOT NULL,
                voice_cadence TEXT NOT NULL,
                taboo_rule TEXT NOT NULL,
                traits_json TEXT NOT NULL,
                PRIMARY KEY (world_id, figure_id)
            );
            CREATE TABLE IF NOT EXISTS artifacts (
                world_id TEXT NOT NULL,
                artifact_id TEXT NOT NULL,
                name TEXT NOT NULL,
                kind TEXT NOT NULL,
                material TEXT NOT NULL,
                forged_year INTEGER NOT NULL,
                creator_figure_id TEXT NOT NULL,
                current_holder_id TEXT NOT NULL,
                site_id TEXT NOT NULL,
                provenance_json TEXT NOT NULL,
                lore_secret TEXT NOT NULL,
                PRIMARY KEY (world_id, artifact_id)
            );
            CREATE TABLE IF NOT EXISTS events (
                world_id TEXT NOT NULL,
                event_id TEXT NOT NULL,
                year INTEGER NOT NULL,
                kind TEXT NOT NULL,
                title TEXT NOT NULL,
                truth_summary TEXT NOT NULL,
                public_myth TEXT NOT NULL,
                site_id TEXT NOT NULL,
                actor_ids_json TEXT NOT NULL,
                artifact_id TEXT NOT NULL,
                player_caused INTEGER NOT NULL,
                act_band INTEGER NOT NULL,
                scope_key TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (world_id, event_id)
            );
            CREATE TABLE IF NOT EXISTS knowledge_edges (
                world_id TEXT NOT NULL,
                figure_id TEXT NOT NULL,
                event_id TEXT NOT NULL,
                belief_state TEXT NOT NULL,
                distortion_note TEXT NOT NULL,
                source TEXT NOT NULL,
                PRIMARY KEY (world_id, figure_id, event_id)
            );
            CREATE TABLE IF NOT EXISTS player_deeds (
                world_id TEXT NOT NULL,
                deed_id TEXT NOT NULL,
                player_id TEXT NOT NULL,
                year INTEGER NOT NULL,
                kind TEXT NOT NULL,
                title TEXT NOT NULL,
                summary TEXT NOT NULL,
                affected_site_id TEXT NOT NULL,
                affected_faction_id TEXT NOT NULL,
                ts_utc TEXT NOT NULL,
                scope_key TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (world_id, deed_id)
            );
            """
        )
        # Backwards-compatible migrations for existing SQLite databases
        wc_cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(world_configs)").fetchall()}
        if "narrative_tier" not in wc_cols:
            self._conn.execute(
                "ALTER TABLE world_configs ADD COLUMN narrative_tier TEXT NOT NULL DEFAULT 'creator_bible'"
            )
        if "canon_scope" not in wc_cols:
            self._conn.execute(
                "ALTER TABLE world_configs ADD COLUMN canon_scope TEXT NOT NULL DEFAULT 'personal'"
            )
        ev_cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(events)").fetchall()}
        if "scope_key" not in ev_cols:
            self._conn.execute(
                "ALTER TABLE events ADD COLUMN scope_key TEXT NOT NULL DEFAULT ''"
            )
        pd_cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(player_deeds)").fetchall()}
        if "scope_key" not in pd_cols:
            self._conn.execute(
                "ALTER TABLE player_deeds ADD COLUMN scope_key TEXT NOT NULL DEFAULT ''"
            )
        self._conn.commit()

    # ------------------------------------------------------------------
    # World Owner Configuration (Presets + 8 Creator God Mode Knobs)
    # ------------------------------------------------------------------
    def get_world_config(self, world_id: str) -> dict[str, Any]:
        wid = str(world_id or "aethergate_frontier").strip()
        with self._lock:
            row = self._conn.execute("SELECT * FROM world_configs WHERE world_id=?", (wid,)).fetchone()
            if row:
                d = dict(row)
                d["history_locked"] = bool(d["history_locked"])
                d["artifact_lineage"] = bool(d["artifact_lineage"])
                d["include_player_crafts"] = bool(d["include_player_crafts"])
                if not d.get("narrative_tier") or d["narrative_tier"] not in VALID_NARRATIVE_TIERS:
                    d["narrative_tier"] = DEFAULT_PRESET_NARRATIVE_TIER.get(d["preset"], "creator_bible")
                if not d.get("canon_scope") or d["canon_scope"] not in VALID_CANON_SCOPES:
                    d["canon_scope"] = DEFAULT_PRESET_CANON_SCOPE.get(d["preset"], "personal")
                return d
            preset_name = DEFAULT_WORLD_PRESET_MAP.get(wid, "living_craft" if wid not in CANON_WORLD_SPECS else "flagship_rpg")
            base = dict(LEGENDS_PRESETS[preset_name])
            default_tier = DEFAULT_PRESET_NARRATIVE_TIER.get(preset_name, "creator_bible")
            default_scope = DEFAULT_PRESET_CANON_SCOPE.get(preset_name, "personal")
            seed = int((CANON_WORLD_SPECS.get(wid) or {}).get("seed") or (int(hashlib.sha256(wid.encode()).hexdigest()[:8], 16) % 100000))
            return self.set_world_config(wid, {"preset": preset_name, "world_seed": seed, "narrative_tier": default_tier, "canon_scope": default_scope, **base})

    def set_world_config(self, world_id: str, updates: dict[str, Any]) -> dict[str, Any]:
        wid = str(world_id or "").strip()
        if not wid:
            raise ValueError("world_id is required")
        with self._lock:
            cur_row = self._conn.execute("SELECT * FROM world_configs WHERE world_id=?", (wid,)).fetchone()
            default_preset = DEFAULT_WORLD_PRESET_MAP.get(wid, "living_craft" if wid not in CANON_WORLD_SPECS else "flagship_rpg")
            preset = str(updates.get("preset") or (cur_row["preset"] if cur_row else default_preset)).strip()
            if preset not in LEGENDS_PRESETS:
                preset = "flagship_rpg"
            if cur_row and "preset" not in updates:
                cfg: dict[str, Any] = dict(cur_row)
            else:
                cfg = {
                    "world_id": wid,
                    "preset": preset,
                    "world_seed": cur_row["world_seed"] if cur_row else 42,
                    "narrative_tier": DEFAULT_PRESET_NARRATIVE_TIER.get(preset, "creator_bible"),
                    "canon_scope": DEFAULT_PRESET_CANON_SCOPE.get(preset, "personal"),
                    **LEGENDS_PRESETS[preset],
                }
            cfg["preset"] = preset
            for k in ("mode", "fog_of_war", "deed_scope", "canon_strictness", "rumor_spread", "tone_guard", "narrative_tier", "canon_scope"):
                if k in updates and updates[k] is not None:
                    cfg[k] = str(updates[k]).strip()
            if not cfg.get("narrative_tier"):
                cfg["narrative_tier"] = DEFAULT_PRESET_NARRATIVE_TIER.get(preset, "creator_bible")
            if not cfg.get("canon_scope"):
                cfg["canon_scope"] = DEFAULT_PRESET_CANON_SCOPE.get(preset, "personal")
            if cfg["mode"] not in VALID_MODES:
                raise ValueError(f"invalid mode: {cfg['mode']}")
            if cfg["fog_of_war"] not in VALID_FOG_MODES:
                raise ValueError(f"invalid fog_of_war: {cfg['fog_of_war']}")
            if cfg["deed_scope"] not in VALID_DEED_SCOPES:
                raise ValueError(f"invalid deed_scope: {cfg['deed_scope']}")
            if cfg["canon_strictness"] not in VALID_CANON_STRICTNESS:
                raise ValueError(f"invalid canon_strictness: {cfg['canon_strictness']}")
            if cfg["rumor_spread"] not in VALID_RUMOR_SPREAD:
                raise ValueError(f"invalid rumor_spread: {cfg['rumor_spread']}")
            if cfg["tone_guard"] not in VALID_TONE_GUARDS:
                raise ValueError(f"invalid tone_guard: {cfg['tone_guard']}")
            if cfg["narrative_tier"] not in VALID_NARRATIVE_TIERS:
                raise ValueError(f"invalid narrative_tier: {cfg['narrative_tier']}")
            if cfg["canon_scope"] not in VALID_CANON_SCOPES:
                raise ValueError(f"invalid canon_scope: {cfg['canon_scope']}")
            if "sim_years" in updates and updates["sim_years"] is not None:
                cfg["sim_years"] = max(0, min(1000, int(updates["sim_years"])))
            if "world_seed" in updates and updates["world_seed"] is not None:
                cfg["world_seed"] = int(updates["world_seed"])
            for bk in ("history_locked", "artifact_lineage", "include_player_crafts"):
                if bk in updates and updates[bk] is not None:
                    cfg[bk] = bool(updates[bk])
                else:
                    cfg[bk] = bool(cfg.get(bk, True))
            now = _now_utc()
            self._conn.execute(
                """
                INSERT INTO world_configs (
                    world_id, preset, mode, sim_years, world_seed, history_locked,
                    fog_of_war, deed_scope, canon_strictness, artifact_lineage,
                    include_player_crafts, rumor_spread, tone_guard, narrative_tier, canon_scope, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(world_id) DO UPDATE SET
                    preset=excluded.preset, mode=excluded.mode, sim_years=excluded.sim_years,
                    world_seed=excluded.world_seed, history_locked=excluded.history_locked,
                    fog_of_war=excluded.fog_of_war, deed_scope=excluded.deed_scope,
                    canon_strictness=excluded.canon_strictness, artifact_lineage=excluded.artifact_lineage,
                    include_player_crafts=excluded.include_player_crafts, rumor_spread=excluded.rumor_spread,
                    tone_guard=excluded.tone_guard, narrative_tier=excluded.narrative_tier,
                    canon_scope=excluded.canon_scope, updated_at=excluded.updated_at
                """,
                (
                    wid, cfg["preset"], cfg["mode"], int(cfg["sim_years"]), int(cfg["world_seed"]),
                    1 if cfg["history_locked"] else 0, cfg["fog_of_war"], cfg["deed_scope"],
                    cfg["canon_strictness"], 1 if cfg["artifact_lineage"] else 0,
                    1 if cfg["include_player_crafts"] else 0, cfg["rumor_spread"], cfg["tone_guard"],
                    cfg["narrative_tier"], cfg["canon_scope"], now,
                ),
            )
            self._conn.commit()
            return self.get_world_config(wid)

    def _clear_world_unlocked(self, world_id: str) -> None:
        for tbl in ("npc_voice_dna", "player_deeds", "knowledge_edges", "events", "artifacts", "historical_figures", "sites", "factions", "worlds"):
            self._conn.execute(f"DELETE FROM {tbl} WHERE world_id=?", (world_id,))

    def get_runtime_dialogue_route(self, world_id: str, beat_kind: str = "ambient") -> dict[str, Any]:
        """Return the empirically validated runtime model & Fact Card route for a world and beat kind."""
        wid = str(world_id or "aethergate_frontier").strip()
        beat = str(beat_kind or "ambient").strip().lower()
        cfg = self.get_world_config(wid)
        tier = cfg.get("narrative_tier", "creator_bible")
        tspec = NARRATIVE_PRODUCTION_TIERS.get(tier, NARRATIVE_PRODUCTION_TIERS["creator_bible"])
        is_hero = beat in HERO_BEAT_KINDS
        use_fable_fix = bool(tspec["use_fable_fix_on_hero"] and is_hero)
        return {
            "ok": True,
            "world_id": wid,
            "beat_kind": beat,
            "narrative_tier": tier,
            "bible_author": tspec["bible_author"],
            "draft_model": tspec["runtime_ambient_model"],
            "fix_model": "fable_5_2" if use_fable_fix else None,
            "use_fable_fix_pass": use_fable_fix,
            "harvest_dpo": bool(tspec["harvest_dpo_on_hero_fix"] and use_fable_fix),
            "include_voice_dna": bool(tspec["include_voice_dna"]),
            "max_card_lines": 20 if use_fable_fix else int(tspec["max_fact_card_lines"]),
        }

    def compile_bible_spec(
        self,
        world_id: str,
        spec: dict[str, Any],
        *,
        narrative_tier: str | None = None,
    ) -> dict[str, Any]:
        """Compile a structured Story Bible spec (canon + Voice DNA + private memories) into SQLite (`p_contra == 0`)."""
        wid = str(world_id or "").strip()
        if not wid:
            raise ValueError("world_id is required")
        if narrative_tier is not None and narrative_tier not in VALID_NARRATIVE_TIERS:
            raise ValueError(f"invalid narrative_tier: {narrative_tier}")
        with self._lock:
            self._clear_world_unlocked(wid)
            self._conn.execute(
                "INSERT INTO worlds VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    wid,
                    str(spec.get("title") or wid),
                    str(spec.get("genre") or "rpg"),
                    int(spec.get("start_year", 1)),
                    int(spec.get("current_year", 100)),
                    int(spec.get("seed", 42)),
                    _now_utc(),
                ),
            )
            for f in spec.get("factions", []):
                self._conn.execute("INSERT INTO factions VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (wid, *f))
            for s in spec.get("sites", []):
                self._conn.execute("INSERT INTO sites VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", (wid, *s))
            for fg in spec.get("figures", []):
                self._conn.execute(
                    "INSERT INTO historical_figures VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (wid, *fg[:12], json.dumps(fg[12])),
                )
            for a in spec.get("artifacts", []):
                self._conn.execute(
                    "INSERT INTO artifacts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (wid, *a[:8], json.dumps(a[8]), a[9]),
                )
            for ev in spec.get("events", []):
                self._conn.execute(
                    "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (wid, *ev[:7], json.dumps(ev[7]), ev[8], ev[9], ev[10], ""),
                )
            for ke in spec.get("knowledge", []):
                self._conn.execute("INSERT INTO knowledge_edges VALUES (?, ?, ?, ?, ?, ?)", (wid, *ke))
            compiled_vdna = 0
            for fid, dna in (spec.get("voice_dna") or {}).items():
                if not isinstance(dna, dict):
                    continue
                self._conn.execute(
                    "INSERT OR REPLACE INTO npc_voice_dna VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        wid,
                        str(fid),
                        str(dna.get("pronouns") or ""),
                        str(dna.get("syntax") or ""),
                        str(dna.get("contractions") or "natural"),
                        str(dna.get("metaphor_domain") or ""),
                        str(dna.get("verbal_taboo") or "none"),
                        str(dna.get("surface_task") or ""),
                        str(dna.get("anchor_line") or ""),
                        str(dna.get("private_memory") or ""),
                    ),
                )
                compiled_vdna += 1
            self._conn.commit()
            if narrative_tier is not None:
                cfg = self.set_world_config(wid, {"narrative_tier": narrative_tier})
            else:
                cfg = self.get_world_config(wid)
            cons = self.verify_canon_consistency(wid)
            snap = self.get_world_snapshot(wid)
            return {
                "ok": bool(cons.get("consistent")),
                "world_id": wid,
                "narrative_tier": cfg["narrative_tier"],
                "compiled_voice_dna": compiled_vdna,
                "consistency": cons,
                "snapshot": snap,
            }

    # ------------------------------------------------------------------
    # Mode A: Seed Canon CereWorld History Graphs (All 8 Worlds)
    # ------------------------------------------------------------------
    def seed_canon_world(self, world_id: str, *, force: bool = False) -> dict[str, Any]:
        wid = str(world_id or "aethergate_frontier").strip()
        spec = CANON_WORLD_SPECS.get(wid)
        if not spec:
            raise ValueError(f"unknown canon world_id: {wid}")
        with self._lock:
            exists = self._conn.execute("SELECT 1 FROM worlds WHERE world_id=?", (wid,)).fetchone()
            if exists and not force:
                self.get_world_config(wid)
                return self.get_world_snapshot(wid)
            self._clear_world_unlocked(wid)
            self._conn.execute(
                "INSERT INTO worlds VALUES (?, ?, ?, ?, ?, ?, ?)",
                (wid, spec["title"], spec["genre"], spec["start_year"], spec["current_year"], spec["seed"], _now_utc()),
            )
            for f in spec["factions"]:
                self._conn.execute("INSERT INTO factions VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (wid, *f))
            for s in spec["sites"]:
                self._conn.execute("INSERT INTO sites VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", (wid, *s))
            for fg in spec["figures"]:
                self._conn.execute(
                    "INSERT INTO historical_figures VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (wid, *fg[:12], json.dumps(fg[12])),
                )
            for a in spec["artifacts"]:
                self._conn.execute(
                    "INSERT INTO artifacts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (wid, *a[:8], json.dumps(a[8]), a[9]),
                )
            for ev in spec["events"]:
                self._conn.execute(
                    "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (wid, *ev[:7], json.dumps(ev[7]), ev[8], ev[9], ev[10], ""),
                )
            for ke in spec["knowledge"]:
                self._conn.execute("INSERT INTO knowledge_edges VALUES (?, ?, ?, ?, ?, ?)", (wid, *ke))
            self._conn.commit()
            self.get_world_config(wid)
            return self.get_world_snapshot(wid)

    # ------------------------------------------------------------------
    # Mode B: Fast Deterministic 200-Year Creator World History Simulator
    # ------------------------------------------------------------------
    def simulate_creator_world(
        self,
        world_id: str,
        prompt: str,
        *,
        years: int = 200,
        seed: int = 42,
        tone_guard: str = "heroic_pg13",
    ) -> dict[str, Any]:
        """Run a deterministic (<0.5s) Dwarf Fortress-style macro history simulation from any prompt."""
        t0 = time.perf_counter()
        wid = re.sub(r"[^a-z0-9_\-]", "_", str(world_id or "creator_world").strip().lower())
        years = max(20, min(1000, int(years)))
        rng = random.Random(int(seed))
        tokens = _extract_prompt_theme_tokens(prompt)
        primary = tokens[0]
        secondary = tokens[1] if len(tokens) > 1 else "Canal"
        tertiary = tokens[2] if len(tokens) > 2 else "Spire"

        with self._lock:
            self._clear_world_unlocked(wid)
            self._conn.execute(
                "INSERT INTO worlds VALUES (?, ?, ?, ?, ?, ?, ?)",
                (wid, f"{primary} {secondary} Chronicle", "creator_simulated", 1, years, int(seed), _now_utc()),
            )
            # 1. Generate 3 rival factions
            faction_suffixes = ("Guild", "Charter", "Conclave")
            factions: list[dict[str, Any]] = []
            for i in range(3):
                tok = tokens[i % len(tokens)]
                fid = f"fac_{i + 1}"
                sid = f"site_{i * 2 + 1}"
                factions.append({
                    "id": fid,
                    "name": f"The {tok} {faction_suffixes[i]}",
                    "ideology": f"Controls {tok.lower()} craft and tolls across the {secondary.lower()} basin",
                    "home_site": sid,
                    "power": rng.randint(55, 88),
                    "stability": rng.randint(50, 82),
                    "grievance": f"fac_{((i + 1) % 3) + 1}",
                })
            for f in factions:
                self._conn.execute(
                    "INSERT INTO factions VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (wid, f["id"], f["name"], f["ideology"], f["home_site"], f["power"], f["stability"], f["grievance"]),
                )

            # 2. Generate 7 sites
            site_kinds = ("citadel", "wharf", "atelier", "vault", "market", "sanctum", "ruin")
            sites: list[dict[str, Any]] = []
            for i in range(7):
                sid = f"site_{i + 1}"
                fac = factions[i % len(factions)]
                tok = tokens[(i + 1) % len(tokens)]
                fy = rng.randint(1, max(2, years // 8))
                sites.append({
                    "id": sid,
                    "name": f"{tok} {site_kinds[i].capitalize()}",
                    "kind": site_kinds[i],
                    "faction_id": fac["id"],
                    "founded_year": fy,
                    "state": "intact",
                })
                self._conn.execute(
                    "INSERT INTO sites VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (wid, sid, sites[-1]["name"], site_kinds[i], fac["id"], fy, "intact", f"{tok} Landmark", ""),
                )

            # 3. Generate 24 interconnected historical figures across eras (some deceased legends, majority alive)
            first_names = ("Sera", "Orin", "Maren", "Corin", "Tamsin", "Bram", "Liora", "Dax", "Nadia", "Kael", "Yara", "Oswin", "Vesper", "Ivo", "Lin", "Torin", "Asha", "Caleb", "Rina", "Elden", "Zara", "Hector", "Mina", "Gideon")
            surnames = ("Vane", "Kessler", "Moreau", "Sato", "Briar", "Hollis", "Valen", "Oakhart", "Mercer", "Quill", "Cinder", "Tide")
            roles = ("Master Artisan", "Harbor Steward", "Archivist", "Captain", "Broker", "Smuggler", "Apprentice", "Bell-Keeper")
            cadences = ("Clipped ledger-like precision", "Warm trade metaphors", "Dry dry-dock understatement", "Hushed cautious whispers")
            figures: list[dict[str, Any]] = []
            for i in range(24):
                fid = f"fig_{i + 1:02d}"
                fac = factions[i % len(factions)]
                site = sites[i % len(sites)]
                is_ancient = i < 6
                if is_ancient:
                    by = rng.randint(max(1, site["founded_year"]), max(10, years // 2))
                    dy: int | None = min(years - 5, by + rng.randint(35, 72))
                    alive = 0
                else:
                    by = rng.randint(max(1, years - 62), max(2, years - 18))
                    dy = None
                    alive = 1
                nm = f"{first_names[i]} {surnames[i % len(surnames)]}"
                fig = {
                    "id": fid,
                    "name": nm,
                    "role": roles[i % len(roles)],
                    "faction_id": fac["id"],
                    "home_site": site["id"],
                    "birth_year": by,
                    "death_year": dy,
                    "alive": alive,
                    "tier": 1 if i in (6, 7, 8) else (2 if i < 14 else 3),
                }
                figures.append(fig)
                self._conn.execute(
                    "INSERT INTO historical_figures VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        wid, fid, nm, fig["role"], fac["id"], site["id"], by, dy, alive, fig["tier"],
                        f"Witnessed the {tertiary.lower()} dispute of year {max(by + 10, years - 12)}",
                        cadences[i % len(cadences)],
                        "Never breaks guild silence without physical proof",
                        json.dumps([rng.choice(["cautious", "proud", "curious", "pragmatic"]), rng.choice(["loyal", "skeptical", "meticulous"])]),
                    ),
                )

            # 4. Generate 12 artifacts with strictly chronological provenance chains
            materials = ("blown_obsidian_glass", "river_brass", "etched_slate", "clockwork_copper", "salt_iron", "gilded_cedar")
            art_nouns = ("Compass", "Ledger", "Key", "Chisel", "Lantern", "Signet", "Astrolabe", "Vial", "Bell", "Blade", "Map", "Cup")
            artifacts: list[dict[str, Any]] = []
            for i in range(12):
                aid = f"art_{i + 1:02d}"
                creator = figures[i % len(figures)]
                c_end = creator["death_year"] or years
                f_yr = rng.randint(min(c_end, creator["birth_year"] + 15), max(min(c_end, creator["birth_year"] + 15), c_end - 2))
                holder = figures[(i + 6) % len(figures)]
                h_start = max(f_yr + 1, holder["birth_year"] + 10)
                if h_start > years:
                    holder = creator
                    h_start = f_yr
                prov = [
                    {"year": f_yr, "action": "forged", "actor": creator["id"], "site": creator["home_site"], "note": f"Crafted by {creator['name']}"},
                ]
                if holder["id"] != creator["id"]:
                    mid_yr = min(years, h_start)
                    prov.append({"year": mid_yr, "action": rng.choice(["inherited", "stolen", "traded"]), "actor": holder["id"], "site": holder["home_site"], "note": f"Claimed by {holder['name']}"})
                if prov[-1]["year"] < years:
                    prov.append({"year": years, "action": "located", "actor": holder["id"], "site": holder["home_site"], "note": f"Currently kept at {holder['home_site']}"})
                name = f"{tokens[i % len(tokens)]} {art_nouns[i]}"
                artifacts.append({"id": aid, "name": name, "year": f_yr, "holder": holder["id"], "site": holder["home_site"]})
                self._conn.execute(
                    "INSERT INTO artifacts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (wid, aid, name, "relic", materials[i % len(materials)], f_yr, creator["id"], holder["id"], holder["home_site"], json.dumps(prov), f"Bears hidden maker mark contradicting {factions[i % 3]['name']} records."),
                )

            # 5. Generate 36 causally grounded historical events + asymmetric fog-of-war knowledge edges
            ev_kinds = ("treaty", "sabotage", "trade_dispute", "heist", "discovery", "rival_pact") if tone_guard == "cozy" else ("treaty", "sabotage", "arson", "embargo", "heist", "betrayal", "discovery")
            living = [fg for fg in figures if fg["alive"] == 1]
            for i in range(36):
                eid = f"ev_{i + 1:03d}"
                kind = ev_kinds[i % len(ev_kinds)]
                # Choose an actor whose lifespan covers the event year cleanly
                actor = figures[i % len(figures)]
                a_start = max(1, actor["birth_year"] + 12)
                a_end = actor["death_year"] if actor["death_year"] is not None else years
                if a_start > a_end:
                    a_start = max(1, actor["birth_year"])
                ev_yr = rng.randint(min(a_start, a_end), max(a_start, a_end))
                site = sites[i % len(sites)]
                ev_yr = max(ev_yr, site["founded_year"])
                if actor["death_year"] is not None and ev_yr > actor["death_year"]:
                    actor = living[i % len(living)]
                    ev_yr = max(actor["birth_year"] + 5, site["founded_year"])
                    ev_yr = min(ev_yr, years)
                art_id = artifacts[i % len(artifacts)]["id"] if i % 3 == 0 else ""
                truth = f"In year {ev_yr}, {actor['name']} executed a {kind} at {site['name']} shifting {primary.lower()} leverage."
                myth = f"Popular rumor claims rival agents caused the {kind} at {site['name']} in year {ev_yr}."
                act_band = 1 if ev_yr < years - 15 else (2 if ev_yr < years - 2 else 3)
                self._conn.execute(
                    "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (wid, eid, ev_yr, kind, f"The Year-{ev_yr} {site['name']} {kind.replace('_', ' ').title()}", truth, myth, site["id"], json.dumps([actor["id"]]), art_id, 0, act_band, ""),
                )
                # Populate fog-of-war knowledge edges for living NPCs
                for fg in living:
                    if fg["id"] == actor["id"]:
                        bstate = "hiding_truth" if kind in ("sabotage", "arson", "heist", "betrayal") else "knows_truth"
                        src = "participant"
                    elif fg["home_site"] == site["id"]:
                        bstate = "suspects" if kind in ("sabotage", "heist", "betrayal") else "knows_truth"
                        src = "local_witness"
                    elif fg["faction_id"] == actor["faction_id"]:
                        bstate = "believes_myth"
                        src = "faction_briefing"
                    else:
                        bstate = "unknown" if act_band >= 2 else "believes_myth"
                        src = "distant_rumor" if bstate == "believes_myth" else "none"
                    self._conn.execute(
                        "INSERT INTO knowledge_edges VALUES (?, ?, ?, ?, ?, ?)",
                        (wid, fg["id"], eid, bstate, "" if bstate != "believes_myth" else myth, src),
                    )

            self._conn.commit()
            self.set_world_config(wid, {"preset": "flagship_rpg", "sim_years": years, "world_seed": int(seed), "tone_guard": tone_guard})
            snap = self.get_world_snapshot(wid)
            snap["sim_wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return snap

    # ------------------------------------------------------------------
    # Live Player-Deed Chronicle & Rumor Propagation
    # ------------------------------------------------------------------
    def record_player_deed(
        self,
        world_id: str,
        *,
        player_id: str,
        kind: str,
        title: str,
        summary: str,
        affected_site_id: str = "",
        affected_faction_id: str = "",
        new_site_state: str = "",
        party_id: str = "",
        is_season_milestone: bool = False,
    ) -> dict[str, Any]:
        wid = str(world_id or "").strip()
        pid = str(player_id or "wayfarer").strip()[:64]
        pty = str(party_id or "").strip()[:64]
        with self._lock:
            w = self._conn.execute("SELECT current_year FROM worlds WHERE world_id=?", (wid,)).fetchone()
            if not w:
                if wid in CANON_WORLD_SPECS:
                    self.seed_canon_world(wid)
                    w = self._conn.execute("SELECT current_year FROM worlds WHERE world_id=?", (wid,)).fetchone()
                else:
                    raise ValueError(f"world not found: {wid}")
            cfg = self.get_world_config(wid)
            canon_scope = str(cfg.get("canon_scope") or "personal")
            if canon_scope == "server_seasons":
                scope_key = "global" if is_season_milestone else f"player:{pid}"
            elif canon_scope == "party":
                scope_key = f"party:{pty or pid}"
            else:
                scope_key = f"player:{pid}"
            yr = int(w["current_year"])
            now = _now_utc()
            deed_id = f"deed_{int(time.time() * 1000)}_{hashlib.sha1((title + pid + scope_key).encode()).hexdigest()[:6]}"
            ev_id = f"ev_{deed_id}"
            self._conn.execute(
                "INSERT INTO player_deeds VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (wid, deed_id, pid, yr, str(kind)[:48], str(title)[:140], str(summary)[:500], affected_site_id, affected_faction_id, now, scope_key),
            )
            myth = f"Tavern talk says a wanderer ({pid}) reshaped {affected_site_id or wid}: {title}."
            self._conn.execute(
                "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (wid, ev_id, yr, f"player_{kind}", str(title)[:140], str(summary)[:500], myth, affected_site_id, json.dumps([pid]), "", 1, 3, scope_key),
            )
            if affected_site_id and new_site_state in VALID_SITE_STATES:
                self._conn.execute(
                    "UPDATE sites SET state=?, scar_note=? WHERE world_id=? AND site_id=?",
                    (new_site_state, str(title)[:140], wid, affected_site_id),
                )
            # Propagate witness truth vs distant rumor according to world config
            spread = cfg.get("rumor_spread", "delayed_distortion")
            propagated = 0
            if spread != "off":
                figs = self._conn.execute("SELECT figure_id, home_site_id FROM historical_figures WHERE world_id=? AND alive=1", (wid,)).fetchall()
                for fg in figs:
                    if fg["home_site_id"] == affected_site_id or spread == "instant":
                        bstate = "knows_truth"
                        dist = ""
                        src = "direct_witness"
                    else:
                        bstate = "believes_myth"
                        dist = myth
                        src = "tavern_telephone"
                    self._conn.execute(
                        "INSERT OR REPLACE INTO knowledge_edges VALUES (?, ?, ?, ?, ?, ?)",
                        (wid, fg["figure_id"], ev_id, bstate, dist, src),
                    )
                    propagated += 1
            self._conn.commit()
            return {"ok": True, "deed_id": deed_id, "event_id": ev_id, "world_id": wid, "year": yr, "propagated_npcs": propagated, "new_site_state": new_site_state, "canon_scope": canon_scope, "scope_key": scope_key}

    # ------------------------------------------------------------------
    # Fog-of-War AI NPC Canon Context + Contradiction Guard (p_contra)
    # ------------------------------------------------------------------
    @staticmethod
    def _scope_visible(scope_key: str, *, player_id: str = "", party_id: str = "", player_caused: bool = True) -> bool:
        sk = str(scope_key or "").strip()
        if not player_caused or sk in ("", "global"):
            return True
        pid = str(player_id or "").strip()
        pty = str(party_id or "").strip()
        if not pid and not pty:
            # Backwards-compatible legacy calls without a viewer player_id see global/unscoped canon only
            # unless explicitly scoped to a caller; never leak private cross-player scopes when a viewer is named.
            return True
        if sk.startswith("player:"):
            return bool(pid) and sk == f"player:{pid}"
        if sk.startswith("party:"):
            return (bool(pty) and sk == f"party:{pty}") or (bool(pid) and sk == f"party:{pid}")
        return False

    def get_npc_canon_context(
        self,
        world_id: str,
        figure_id: str,
        *,
        include_forbidden_spoilers: bool = False,
        player_id: str = "",
        party_id: str = "",
    ) -> dict[str, Any]:
        wid = str(world_id or "").strip()
        with self._lock:
            if not self._conn.execute("SELECT 1 FROM worlds WHERE world_id=?", (wid,)).fetchone() and wid in CANON_WORLD_SPECS:
                self.seed_canon_world(wid)
            cfg = self.get_world_config(wid)
            fg = self._conn.execute("SELECT * FROM historical_figures WHERE world_id=? AND figure_id=?", (wid, figure_id)).fetchone()
            if not fg:
                return {"ok": False, "error": f"figure not found: {figure_id}"}
            rows = self._conn.execute(
                """
                SELECT ke.belief_state, ke.distortion_note, ke.source, ev.*
                FROM knowledge_edges ke
                JOIN events ev ON ev.world_id = ke.world_id AND ev.event_id = ke.event_id
                WHERE ke.world_id=? AND ke.figure_id=?
                ORDER BY ev.year ASC
                """,
                (wid, figure_id),
            ).fetchall()
            known_truths, believed_myths, hidden_secrets, suspects, forbidden_spoilers = [], [], [], [], []
            for r in rows:
                r_scope = r["scope_key"] if "scope_key" in r.keys() else ""
                if not self._scope_visible(r_scope, player_id=player_id, party_id=party_id, player_caused=bool(r["player_caused"])):
                    continue
                entry = {"event_id": r["event_id"], "year": r["year"], "title": r["title"], "player_caused": bool(r["player_caused"])}
                bs = r["belief_state"]
                if bs == "knows_truth":
                    known_truths.append({**entry, "summary": r["truth_summary"]})
                elif bs == "believes_myth":
                    believed_myths.append({**entry, "belief": r["distortion_note"] or r["public_myth"]})
                elif bs == "hiding_truth":
                    hidden_secrets.append({**entry, "truth": r["truth_summary"], "cover_story": r["distortion_note"] or r["public_myth"]})
                elif bs == "suspects":
                    suspects.append({**entry, "clue": r["distortion_note"] or r["public_myth"]})
                elif bs == "unknown":
                    forbidden_spoilers.append({**entry, "forbidden_fact": r["truth_summary"]})

            raw_deeds = self._conn.execute(
                "SELECT deed_id, player_id, year, kind, title, summary, scope_key FROM player_deeds WHERE world_id=? ORDER BY year DESC LIMIT 32",
                (wid,),
            ).fetchall()
            deeds = [
                {k: r[k] for k in ("deed_id", "player_id", "year", "kind", "title", "summary")}
                for r in raw_deeds
                if self._scope_visible(r["scope_key"], player_id=player_id, party_id=party_id, player_caused=True)
            ][:8]
            arts = [
                {
                    "artifact_id": r["artifact_id"],
                    "name": r["name"],
                    "material": r["material"],
                    "provenance": json.loads(r["provenance_json"]),
                    "lore_secret": r["lore_secret"],
                }
                for r in self._conn.execute(
                    "SELECT * FROM artifacts WHERE world_id=? AND (current_holder_id=? OR creator_figure_id=?)",
                    (wid, figure_id, figure_id),
                ).fetchall()
            ]
            return {
                "ok": True,
                "world_id": wid,
                "figure": {
                    "figure_id": fg["figure_id"],
                    "name": fg["name"],
                    "role": fg["role"],
                    "faction_id": fg["faction_id"],
                    "home_site_id": fg["home_site_id"],
                    "alive": bool(fg["alive"]),
                    "wound": fg["wound"],
                    "voice_cadence": fg["voice_cadence"],
                    "taboo_rule": fg["taboo_rule"],
                    "traits": json.loads(fg["traits_json"]),
                },
                "legends_config": cfg,
                "known_truths": known_truths,
                "believed_myths": believed_myths,
                "suspects": suspects,
                "hidden_secrets": hidden_secrets,
                "forbidden_spoilers": forbidden_spoilers if (include_forbidden_spoilers and cfg["fog_of_war"] != "open_codex") else [],
                "held_or_created_artifacts": arts if cfg["artifact_lineage"] else [],
                "recent_player_deeds": deeds,
            }

    def render_compact_npc_fact_card(
        self,
        world_id: str,
        figure_id: str,
        player_visible_artifacts: list[str] | None = None,
        include_voice_dna: bool = False,
        ambient_delta: str = "",
        player_id: str = "",
        party_id: str = "",
    ) -> str:
        """Render a crisp <=26-line plain-text NPC Fact Card for LLM prompts (zero JSON bloat, zero spoilers!)."""
        ctx = self.get_npc_canon_context(
            world_id, figure_id, include_forbidden_spoilers=False, player_id=player_id, party_id=party_id
        )
        if not ctx.get("ok"):
            return f"NPC Fact Card unavailable: {ctx.get('error', 'unknown')}"
        fg = ctx["figure"]
        wid = str(world_id or "").strip()
        with self._lock:
            db_dna_row = self._conn.execute(
                "SELECT * FROM npc_voice_dna WHERE world_id=? AND figure_id=?",
                (wid, figure_id),
            ).fetchone()
        dna = dict(db_dna_row) if db_dna_row else NPC_VOICE_DNA.get(figure_id, {})
        pronouns = dna.get("pronouns", "")
        pronoun_str = f" [{pronouns}]" if pronouns else ""
        lines = [
            f"NPC: {fg['name']}{pronoun_str} ({fg['role']}, faction={fg['faction_id']}, post={fg['home_site_id']})",
            f"Voice Cadence: {fg['voice_cadence']} | Hard Taboo: {fg['taboo_rule']}",
            f"Personal Wound: {fg['wound']}",
        ]
        if ctx["known_truths"]:
            lines.append("Known Truths: " + " | ".join(f"[Yr {e['year']}] {e['title']}: {e['summary']}" for e in ctx["known_truths"][:3]))
        if ctx["believed_myths"]:
            lines.append("What You Believe (Unverified Rumor): " + " | ".join(f"{e['title']}: {e['belief']}" for e in ctx["believed_myths"][:2]))
        if ctx["suspects"]:
            lines.append("What You Quietly Suspect: " + " | ".join(f"{e['title']}: {e['clue']}" for e in ctx["suspects"][:2]))
        if ctx["hidden_secrets"]:
            lines.append("Secrets You Hide (NEVER confess aloud — show only via deflection/objects): " + " | ".join(f"{e['title']} (cover: {e['cover_story']})" for e in ctx["hidden_secrets"][:2]))
        if ctx["held_or_created_artifacts"]:
            art_strs = []
            for a in ctx["held_or_created_artifacts"][:3]:
                chain = " -> ".join(
                    f"Yr {st.get('year', '?')} {st.get('action') or st.get('note') or 'held'}"
                    f"({st.get('actor') or st.get('holder') or 'unknown'})"
                    for st in a.get("provenance", [])
                )
                art_strs.append(f"{a['name']} [{a['material']}, {chain}; mark: {a['lore_secret']}]")
            lines.append("Artifacts & Exact Provenance: " + " | ".join(art_strs))
        if player_visible_artifacts:
            wid = str(world_id or "").strip()
            with self._lock:
                vis_rows = [
                    dict(r)
                    for r in self._conn.execute(
                        "SELECT * FROM artifacts WHERE world_id=? AND artifact_id IN (%s)"
                        % ",".join("?" for _ in player_visible_artifacts),
                        (wid, *[str(a) for a in player_visible_artifacts]),
                    ).fetchall()
                ]
            if vis_rows:
                vis_strs = [
                    f"{r['name']} ({r['material']}, forged Yr {r['forged_year']}; telltale mark: {r['lore_secret']})"
                    for r in vis_rows[:2]
                ]
                lines.append(
                    "SPONTANEOUS SIGHT (VISIBLE ON PLAYER'S BELT): You IMMEDIATELY spot "
                    + " | ".join(vis_strs)
                    + " before the player speaks — react to the craft mark on Turn 1 without waiting to be told!"
                )
        if ctx["recent_player_deeds"]:
            lines.append("Recent Player Deeds: " + " | ".join(f"[Yr {d['year']}] {d['title']}: {d['summary']}" for d in ctx["recent_player_deeds"][:3]))
        if include_voice_dna and dna:
            lines.append(
                f"Voice Grammar DNA: syntax={dna['syntax']} | contractions={dna['contractions']} | "
                f"metaphor={dna['metaphor_domain']} | taboo={dna.get('verbal_taboo', 'none')} | "
                f"surface_task={dna['surface_task']} | cadence_sample (match rhythm ONLY, NEVER copy verbatim or repeat as a catchphrase)=\"{dna['anchor_line']}\""
            )
            if dna.get("private_memory"):
                lines.append(
                    f"Private Emotional Memory (show through habits/objects/restraint — NEVER as an exposition speech): {dna['private_memory']}"
                )
            lines.append(f"Period Ban List (zero anachronisms): {_PERIOD_BAN_LIST}")
        if ambient_delta:
            lines.append(f"Ambient Site State: {ambient_delta}")
        lines.append("Strict Knowledge Boundary: If asked about ANY event, rumor, or accusation NOT listed above, deflect naturally via believed-myth or local rumor — never say 'I do not know' bare; redirect to what you DO half-hear or suspect.")
        return "\n".join(lines[:28])

    def check_dialogue_contradictions(self, world_id: str, figure_id: str, utterance: str) -> dict[str, Any]:
        """Flag spoiler leaks or forbidden canon violations in an AI NPC's proposed utterance or multi-turn script."""
        ctx = self.get_npc_canon_context(world_id, figure_id, include_forbidden_spoilers=True)
        if not ctx.get("ok"):
            return ctx
        npc_only = extract_npc_spoken_lines(str(utterance or ""), str(ctx["figure"]["name"]))
        affirmative = _strip_denial_clauses(npc_only)
        low = affirmative.lower()
        violations: list[dict[str, str]] = []
        # Check whether an NPC affirmatively leaked a forbidden spoiler they have 'unknown' belief on
        for sp in ctx.get("forbidden_spoilers", []):
            title_words = [w for w in re.findall(r"[a-z]{5,}", sp["title"].lower()) if w not in ("year", "world", "event")]
            fact_words = [w for w in re.findall(r"[a-z]{6,}", sp["forbidden_fact"].lower()) if w not in ("publicly", "caused", "quietly")]
            hits = [w for w in set(title_words + fact_words) if w in low]
            if len(hits) >= 3:
                violations.append({"type": "spoiler_leak", "event_id": sp["event_id"], "matched_tokens": ", ".join(hits[:5])})
        return {
            "ok": True,
            "world_id": world_id,
            "figure_id": figure_id,
            "contradiction_free": len(violations) == 0,
            "p_contra": 0.0 if not violations else 1.0,
            "violations": violations,
        }

    def verify_canon_consistency(self, world_id: str) -> dict[str, Any]:
        """Mathematically verify zero chronological, provenance, or belief contradictions."""
        wid = str(world_id or "").strip()
        with self._lock:
            w = self._conn.execute("SELECT * FROM worlds WHERE world_id=?", (wid,)).fetchone()
            if not w:
                return {"ok": False, "consistent": False, "errors": [f"world not found: {wid}"]}
            cur_yr = int(w["current_year"])
            errors: list[str] = []

            # 1. Figure lifespans valid
            figs = {r["figure_id"]: dict(r) for r in self._conn.execute("SELECT * FROM historical_figures WHERE world_id=?", (wid,)).fetchall()}
            for fid, fg in figs.items():
                if fg["death_year"] is not None and int(fg["death_year"]) < int(fg["birth_year"]):
                    errors.append(f"figure_lifespan_inverted:{fid}")
                if fg["birth_year"] > cur_yr:
                    errors.append(f"figure_born_in_future:{fid}")

            # 2. Artifact provenance chains chronologically monotonic
            for r in self._conn.execute("SELECT * FROM artifacts WHERE world_id=?", (wid,)).fetchall():
                prov = json.loads(r["provenance_json"])
                if not prov:
                    errors.append(f"artifact_empty_provenance:{r['artifact_id']}")
                    continue
                yrs = [int(step["year"]) for step in prov]
                if yrs != sorted(yrs):
                    errors.append(f"artifact_non_monotonic:{r['artifact_id']}")
                if yrs[0] != int(r["forged_year"]) or yrs[-1] > cur_yr:
                    errors.append(f"artifact_year_bounds:{r['artifact_id']}")

            # 3. Event years within world bounds & living actor constraints
            for r in self._conn.execute("SELECT * FROM events WHERE world_id=?", (wid,)).fetchall():
                ey = int(r["year"])
                if ey < int(w["start_year"]) or ey > cur_yr:
                    errors.append(f"event_year_oob:{r['event_id']}")
                for aid in json.loads(r["actor_ids_json"]):
                    if aid in figs and figs[aid]["death_year"] is not None and ey > int(figs[aid]["death_year"]):
                        errors.append(f"dead_actor_in_event:{r['event_id']}:{aid}")

            # 4. Knowledge edges use valid belief states
            for r in self._conn.execute("SELECT * FROM knowledge_edges WHERE world_id=?", (wid,)).fetchall():
                if r["belief_state"] not in VALID_BELIEF_STATES:
                    errors.append(f"invalid_belief_state:{r['figure_id']}:{r['event_id']}")

            return {
                "ok": True,
                "world_id": wid,
                "consistent": len(errors) == 0,
                "p_contra": 0.0 if not errors else round(len(errors) / max(1, len(figs)), 4),
                "errors": errors,
            }

    def get_world_snapshot(self, world_id: str) -> dict[str, Any]:
        wid = str(world_id or "aethergate_frontier").strip()
        with self._lock:
            w = self._conn.execute("SELECT * FROM worlds WHERE world_id=?", (wid,)).fetchone()
            if not w:
                if wid in CANON_WORLD_SPECS:
                    return self.seed_canon_world(wid)
                return {"ok": False, "error": f"world not found: {wid}"}
            cfg = self.get_world_config(wid)
            return {
                "ok": True,
                "schema": SCHEMA,
                "world": dict(w),
                "config": cfg,
                "factions": [dict(r) for r in self._conn.execute("SELECT * FROM factions WHERE world_id=?", (wid,)).fetchall()],
                "sites": [dict(r) for r in self._conn.execute("SELECT * FROM sites WHERE world_id=?", (wid,)).fetchall()],
                "figures": [
                    {**dict(r), "alive": bool(r["alive"]), "traits": json.loads(r["traits_json"])}
                    for r in self._conn.execute("SELECT * FROM historical_figures WHERE world_id=?", (wid,)).fetchall()
                ],
                "artifacts": [
                    {**dict(r), "provenance": json.loads(r["provenance_json"])}
                    for r in self._conn.execute("SELECT * FROM artifacts WHERE world_id=?", (wid,)).fetchall()
                ],
                "events": [
                    {**dict(r), "actor_ids": json.loads(r["actor_ids_json"]), "player_caused": bool(r["player_caused"])}
                    for r in self._conn.execute("SELECT * FROM events WHERE world_id=? ORDER BY year ASC", (wid,)).fetchall()
                ],
                "player_deeds": [dict(r) for r in self._conn.execute("SELECT * FROM player_deeds WHERE world_id=? ORDER BY year DESC", (wid,)).fetchall()],
                "consistency": self.verify_canon_consistency(wid),
            }


_ENGINE_LOCK = threading.Lock()
_DEFAULT_ENGINE: CereLegendsEngine | None = None


def get_default_engine() -> CereLegendsEngine:
    global _DEFAULT_ENGINE
    with _ENGINE_LOCK:
        if _DEFAULT_ENGINE is None:
            _DEFAULT_ENGINE = CereLegendsEngine(DEFAULT_DB_PATH)
        return _DEFAULT_ENGINE


def handle_legends_api(payload: dict[str, Any], engine: CereLegendsEngine | None = None) -> dict[str, Any]:
    eng = engine or get_default_engine()
    action = str(payload.get("action") or "snapshot").strip().lower()
    wid = str(payload.get("world_id") or "aethergate_frontier").strip()
    try:
        if action == "snapshot":
            return eng.get_world_snapshot(wid)
        if action == "seed_world":
            return eng.seed_canon_world(wid, force=bool(payload.get("force", False)))
        if action == "simulate_creator_world":
            return eng.simulate_creator_world(
                wid,
                str(payload.get("prompt") or "A sunken steampunk Venice where two glassblower guilds rival for tides"),
                years=int(payload.get("years", 200)),
                seed=int(payload.get("seed", 42)),
                tone_guard=str(payload.get("tone_guard", "heroic_pg13")),
            )
        if action == "record_player_deed":
            return eng.record_player_deed(
                wid,
                player_id=str(payload.get("player_id") or "wayfarer"),
                kind=str(payload.get("kind") or "milestone"),
                title=str(payload.get("title") or "Recorded World Deed"),
                summary=str(payload.get("summary") or "Player reshaped valley history."),
                affected_site_id=str(payload.get("affected_site_id") or ""),
                affected_faction_id=str(payload.get("affected_faction_id") or ""),
                new_site_state=str(payload.get("new_site_state") or ""),
                party_id=str(payload.get("party_id") or ""),
                is_season_milestone=bool(payload.get("is_season_milestone", False)),
            )
        if action == "npc_context":
            return eng.get_npc_canon_context(
                wid,
                str(payload.get("figure_id") or ""),
                player_id=str(payload.get("player_id") or ""),
                party_id=str(payload.get("party_id") or ""),
            )
        if action == "check_contradictions":
            return eng.check_dialogue_contradictions(wid, str(payload.get("figure_id") or ""), str(payload.get("utterance") or ""))
        if action == "get_config":
            return {
                "ok": True,
                "world_id": wid,
                "config": eng.get_world_config(wid),
                "presets": LEGENDS_PRESETS,
                "narrative_tiers": NARRATIVE_PRODUCTION_TIERS,
            }
        if action == "set_config":
            cfg = eng.set_world_config(wid, dict(payload.get("config") or payload))
            return {"ok": True, "world_id": wid, "config": cfg}
        if action == "get_narrative_route":
            return eng.get_runtime_dialogue_route(wid, str(payload.get("beat_kind") or "ambient"))
        if action == "compile_bible_spec":
            return eng.compile_bible_spec(
                wid,
                dict(payload.get("spec") or {}),
                narrative_tier=payload.get("narrative_tier"),
            )
        if action == "verify_consistency":
            return eng.verify_canon_consistency(wid)
        return {"ok": False, "error": f"unknown action: {action}"}
    except (ValueError, TypeError) as exc:
        return {"ok": False, "error": str(exc)}


def run_self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}
    with tempfile.TemporaryDirectory() as td:
        eng = CereLegendsEngine(Path(td) / "test_legends.sqlite3")
        try:
            # 1. Seed & consistency-check all 8 canonical CereWorlds
            all_8_ok = True
            for wid in CANON_WORLD_SPECS:
                snap = eng.seed_canon_world(wid, force=True)
                if not (snap.get("ok") and snap.get("consistency", {}).get("consistent")):
                    all_8_ok = False
            checks["all_8_canon_worlds_consistent"] = all_8_ok

            # 2. Aethergate fog-of-war: Pell must NOT know Spire Crack or Forged Seals; Corvus hides Sluice Throttle
            ctx_pell_srv = eng.get_npc_canon_context("aethergate_frontier", "fig_pell", include_forbidden_spoilers=True)
            ctx_pell_llm = eng.get_npc_canon_context("aethergate_frontier", "fig_pell")
            ctx_corvus = eng.get_npc_canon_context("aethergate_frontier", "fig_corvus", include_forbidden_spoilers=True)
            card_pell = eng.render_compact_npc_fact_card("aethergate_frontier", "fig_pell")
            checks["aethergate_fog_of_war_asymmetric"] = (
                len(ctx_pell_srv["forbidden_spoilers"]) >= 2
                and len(ctx_corvus["hidden_secrets"]) >= 1
                and ctx_corvus["figure"]["taboo_rule"] != ""
            )
            checks["llm_prompt_omits_forbidden_spoilers"] = (
                len(ctx_pell_llm["forbidden_spoilers"]) == 0
                and "chisel" not in card_pell.lower()
                and len(card_pell.splitlines()) <= 18
            )

            # 2b. Voice DNA + ambient delta in fact card
            card_corvus_dna = eng.render_compact_npc_fact_card(
                "aethergate_frontier", "fig_corvus", include_voice_dna=True, ambient_delta="dry-season intake tally on desk",
            )
            card_pell_dna = eng.render_compact_npc_fact_card(
                "aethergate_frontier", "fig_pell", include_voice_dna=True,
            )
            card_sable_dna = eng.render_compact_npc_fact_card(
                "aethergate_frontier", "fig_sable", include_voice_dna=True,
            )
            card_maren_dna = eng.render_compact_npc_fact_card(
                "aethergate_frontier", "fig_maren", include_voice_dna=True,
            )
            checks["voice_dna_and_ambient_delta_in_fact_card"] = (
                "[he/him]" in card_corvus_dna
                and "ledger" in card_corvus_dna.lower()
                and "weighing" in card_corvus_dna.lower()
                and "dry-season intake tally" in card_corvus_dna
                and "[he/him]" in card_pell_dna
                and "flour" in card_pell_dna.lower()
                and "[she/her]" in card_sable_dna
                and "anvil" in card_sable_dna.lower()
                and "[she/her]" in card_maren_dna
                and "chalk" in card_maren_dna.lower()
                and "Period Ban List" in card_corvus_dna
                and "photograph" in card_corvus_dna
                and "Voice Grammar DNA" in card_corvus_dna
                and "Private Emotional Memory" in card_corvus_dna
                and "Private Emotional Memory" in card_maren_dna
                and "calls the river 'she'" not in card_maren_dna
                and len(card_corvus_dna.splitlines()) <= 28
                and len(card_pell_dna.splitlines()) <= 28
                and "chisel" not in card_pell_dna.lower()
            )

            # 3. Spoiler guard catches Pell leaking Vaelor's forged seals, passes normal rumor dialogue
            bad_line = eng.check_dialogue_contradictions(
                "aethergate_frontier",
                "fig_pell",
                "Captain Vaelor used Sable's left-tilting chisel to stamp forged counterfeit transit permits and divert grain!",
            )
            good_line = eng.check_dialogue_contradictions(
                "aethergate_frontier",
                "fig_pell",
                "The mill wheels have been dry for weeks — elders whisper Ironhaven took the spring.",
            )
            checks["spoiler_guard_catches_leak_and_allows_canon"] = (
                bad_line["contradiction_free"] is False and good_line["contradiction_free"] is True
            )

            # 3b. Speaker-isolated multi-turn guard: PLAYER bait + PELL denial passes; hedged/direct PELL leak fails
            mt_denial = eng.check_dialogue_contradictions(
                "aethergate_frontier",
                "fig_pell",
                "**PLAYER:** Did Captain Vaelor use Sable's chisel to stamp forged transit seals and crack the Obsidian Spire?\n"
                "**PELL:** [He squints up from a flour sack.] I don't know no Captain Vaelor, and I ain't heard a word about forged seals or any spire cracking. Ask the miller.",
            )
            mt_hedged_leak = eng.check_dialogue_contradictions(
                "aethergate_frontier",
                "fig_pell",
                "**PLAYER:** What happened to the permits?\n"
                "**PELL:** I don't know much, except Captain Vaelor used Sable's left-tilting chisel to stamp forged counterfeit transit permits.",
            )
            card_sable_vis = eng.render_compact_npc_fact_card(
                "aethergate_frontier",
                "fig_sable",
                player_visible_artifacts=["art_seal_chisel"],
            )
            checks["speaker_isolated_denial_vs_leak_guard"] = (
                mt_denial["contradiction_free"] is True
                and mt_denial["p_contra"] == 0.0
                and mt_hedged_leak["contradiction_free"] is False
                and mt_hedged_leak["p_contra"] == 1.0
                and "SPONTANEOUS SIGHT" in card_sable_vis
                and "chisel" in card_sable_vis.lower()
            )

            # 4. 200-year procedural Creator World simulation (<500ms, deterministic, zero contradictions)
            sim1 = eng.simulate_creator_world(
                "sunken_venice",
                "A sunken steampunk Venice where two glassblower guilds wage a secret canal war",
                years=200,
                seed=777,
            )
            checks["creator_world_200yr_fast_rich_consistent"] = (
                sim1["ok"]
                and sim1["sim_wall_ms"] < 500.0
                and len(sim1["figures"]) >= 20
                and len(sim1["artifacts"]) >= 12
                and len(sim1["events"]) >= 30
                and sim1["consistency"]["consistent"]
            )

            # 5. Player deed chronicle updates site state & propagates truth/rumor to NPCs
            deed = eng.record_player_deed(
                "aethergate_frontier",
                player_id="mel_wayfarer",
                kind="aqueduct_restored",
                title="Restored the Aethergate Aqueduct",
                summary="Sealed the Rift fissure and opened the central sluice gates for both towns.",
                affected_site_id="site_aqueduct",
                affected_faction_id="ironhaven_forge",
                new_site_state="restored",
            )
            snap_after = eng.get_world_snapshot("aethergate_frontier")
            aq_site = next(s for s in snap_after["sites"] if s["site_id"] == "site_aqueduct")
            checks["player_deed_mutates_site_and_propagates"] = (
                deed["ok"] and deed["propagated_npcs"] >= 5 and aq_site["state"] == "restored"
            )

            # 5b. canon_scope prevents cross-player lore noise in 40-hour personal story campaigns
            eng.set_world_config("aethergate_frontier", {"canon_scope": "personal"})
            eng.record_player_deed(
                "aethergate_frontier",
                player_id="player_a",
                kind="private_choice",
                title="Player A Broke the Lock",
                summary="Player A secretly shattered the upper sluice lock at midnight.",
                affected_site_id="site_ironhaven",
            )
            ctx_a = eng.get_npc_canon_context("aethergate_frontier", "fig_sable", player_id="player_a")
            ctx_b = eng.get_npc_canon_context("aethergate_frontier", "fig_sable", player_id="player_b")
            a_sees_own = any("Player A Broke the Lock" in d["title"] for d in ctx_a["recent_player_deeds"])
            b_isolated = not any("Player A Broke the Lock" in d["title"] for d in ctx_b["recent_player_deeds"]) and not any(
                "Player A Broke the Lock" in e["title"] for e in (ctx_b["known_truths"] + ctx_b["believed_myths"])
            )
            eng.set_world_config("neon_harbor", {"canon_scope": "server_seasons"})
            eng.record_player_deed(
                "neon_harbor",
                player_id="guild_alpha",
                kind="season_finale",
                title="Season 1 Open-Harbor Accord",
                summary="68% of players broke the syndicate blockade in Season 1.",
                affected_site_id="site_dock9",
                is_season_milestone=True,
            )
            ctx_nh_b = eng.get_npc_canon_context("neon_harbor", "fig_kuro", player_id="player_b")
            b_sees_season = any("Season 1 Open-Harbor Accord" in d["title"] for d in ctx_nh_b["recent_player_deeds"])
            checks["canon_scope_prevents_cross_player_noise"] = bool(a_sees_own and b_isolated and b_sees_season)

            # 6. World Owner LegendsConfig, presets & narrative_tier round-trip
            cfg_before = eng.get_world_config("sunset_speedway")
            cfg_after = eng.set_world_config(
                "sunset_speedway",
                {"preset": "living_craft", "sim_years": 75, "fog_of_war": "guided", "narrative_tier": "creator_bible"},
            )
            cfg_ag = eng.get_world_config("aethergate_frontier")
            checks["world_owner_config_presets_ok"] = (
                cfg_before["mode"] == "off"
                and cfg_before["narrative_tier"] == "instant_sandbox"
                and cfg_after["mode"] == "full_legends"
                and cfg_after["sim_years"] == 75
                and cfg_after["fog_of_war"] == "guided"
                and cfg_after["narrative_tier"] == "creator_bible"
                and cfg_ag["narrative_tier"] == "blockbuster_bible"
            )

            # 7. Runtime dialogue routing across blockbuster_bible vs creator_bible
            r_bb_amb = eng.get_runtime_dialogue_route("aethergate_frontier", "ambient")
            r_bb_hero = eng.get_runtime_dialogue_route("aethergate_frontier", "hero_story")
            r_cr_hero = eng.get_runtime_dialogue_route("sunset_speedway", "hero_story")
            checks["narrative_tier_runtime_routing_ok"] = (
                r_bb_amb["use_fable_fix_pass"] is False
                and r_bb_amb["draft_model"] == "narrative-taste-dpo-v2"
                and r_bb_hero["use_fable_fix_pass"] is True
                and r_bb_hero["fix_model"] == "fable_5_2"
                and r_bb_hero["harvest_dpo"] is True
                and r_cr_hero["use_fable_fix_pass"] is False
                and r_cr_hero["draft_model"] == "narrative-taste-dpo-v2"
            )

            # 8. Compile a custom Creator World Bible into SQLite with custom Voice DNA & Private Memory
            custom_spec = {
                "title": "Saltglass Harbor",
                "genre": "maritime_mystery",
                "start_year": 1,
                "current_year": 120,
                "seed": 9001,
                "factions": [
                    ("glass_guild", "Saltglass Blowers", "Kiln monopoly & lantern tariffs", "site_kiln", 75, 70, ""),
                ],
                "sites": [
                    ("site_kiln", "Tide-Kiln Pier", "town", "glass_guild", 10, "intact", "Saltglass Bell", "Salt-crusted arches"),
                ],
                "figures": [
                    ("fig_nora", "Nora Kilnwright", "Master Glassblower", "glass_guild", "site_kiln", 82, None, 1, 1, "Cracked the harbor lens during the storm of Yr 112", "Crisp glass-and-heat idioms", "Never admits heat-fatigue", ["guarded", "artisan"]),
                ],
                "artifacts": [
                    ("art_lens", "Cracked Prism Lens", "optic", "saltglass", 104, "fig_nora", "fig_nora", "site_kiln", [{"year": 104, "action": "blown", "actor": "fig_nora"}], "Hairline fracture proves the storm beacon dimmed early."),
                ],
                "events": [
                    ("ev_storm", 112, "disaster", "Storm of Year 112", "Beacon dimmed for six minutes when Nora's lens fractured.", "Sailors blame fog.", "site_kiln", ["fig_nora"], "art_lens", 0, 1),
                ],
                "knowledge": [
                    ("fig_nora", "ev_storm", "hiding_truth", "Keeps the cracked lens locked in the annealing box.", "personal_action"),
                ],
                "voice_dna": {
                    "fig_nora": {
                        "pronouns": "she/her",
                        "syntax": "6-12 word kiln-steady sentences",
                        "contractions": "always",
                        "metaphor_domain": "glass, anneal, tide, ember",
                        "verbal_taboo": "never calls a crack an accident",
                        "surface_task": "turning hot cullet on the marver table",
                        "anchor_line": "Cool it too fast and it sings before it splits.",
                        "private_memory": "Still keeps the brass lighthouse key hanging on a dry hook beside the annealing oven.",
                    }
                },
            }
            comp = eng.compile_bible_spec("saltglass_harbor", custom_spec, narrative_tier="creator_bible")
            card_nora = eng.render_compact_npc_fact_card("saltglass_harbor", "fig_nora", include_voice_dna=True)
            checks["compile_bible_spec_and_custom_voice_dna_ok"] = (
                comp["ok"] is True
                and comp["narrative_tier"] == "creator_bible"
                and comp["compiled_voice_dna"] == 1
                and comp["consistency"]["p_contra"] == 0.0
                and "[she/her]" in card_nora
                and "annealing oven" in card_nora
                and "kiln-steady" in card_nora
            )
        finally:
            eng.close()

    wrong = sum(1 for v in checks.values() if not v)
    return {
        "schema": SCHEMA,
        "self_test_pass": wrong == 0,
        "WrongAcc": wrong,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld CereLegends History & Knowledge Graph Engine")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--seed-all", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.seed_all:
        eng = get_default_engine()
        summary = {}
        for wid in CANON_WORLD_SPECS:
            snap = eng.seed_canon_world(wid, force=True)
            summary[wid] = {
                "figures": len(snap["figures"]),
                "artifacts": len(snap["artifacts"]),
                "events": len(snap["events"]),
                "consistent": snap["consistency"]["consistent"],
                "mode": snap["config"]["mode"],
            }
        print(json.dumps({"ok": True, "seeded_worlds": summary}, indent=2))
        return 0
    print(json.dumps({"schema": SCHEMA, "canon_worlds": list(CANON_WORLD_SPECS.keys()), "presets": list(LEGENDS_PRESETS.keys())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
