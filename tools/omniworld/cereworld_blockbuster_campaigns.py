#!/usr/bin/env python3
"""CereWorld Multi-World Blockbuster Campaign & Signature Activity Engine.

Provides full BG3 / Witcher 3 / Forza / Ghost-of-Tsushima runtime gameplay loops across
all 6 non-Aethergate featured CereWorlds (personal canon_scope isolation per (world_id, player_id)):
  - Story RPGs (`neon_harbor`, `sunken_catacombs`, `founders_campus`):
      * Discoverable Physical Clues + Live Present-Evidence Interrogation (alibi cracks &
        wrong-accusation -1 Leverage deduction pushback).
      * Irreversible Mid-Campaign Moral Split (undo strictly refused; persistent world scar
        preserved intact at Endgame climax).
      * 3 Multi-Phase Tactical Bosses per world with distinct escalating `counter_mult`,
        `counter_hit_stop_ms`, `counter_effect`, `telegraph_tell`, `counter_move`, `resist_move`.
  - Signature Worlds (`sunset_speedway`, `zen_sanctuary`, `chat_sandbox`):
      * `sunset_speedway`: Wet-Apex Turn-4 Rivalry Ladder (Vega 1:18.42 -> Apex Phantom 1:17.90 ->
        Solaris Champion 1:17.20), Nitro Twin-Scroll ECU upgrades, Coastal Squall weather toggle.
      * `zen_sanctuary`: Cloud Bell 5th-Harmonic seasonal ritual, Uji matcha tea ceremony,
        Hana/Kenji/Sora narrative Go & Koto mastery with persistent shrine harmony.
      * `chat_sandbox`: 8-language Polyglot Hospitality challenges, Aria private memory milestone,
        Fireside Lantern Tabletop tournament progression.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
from typing import Any

SCHEMA = "cereworld.blockbuster_campaigns.v1"
DEFAULT_DB_PATH = Path("/var/lib/axon-forge/telemetry/cereworld_campaigns.sqlite3")

CAMPAIGN_WORLD_SPECS: dict[str, dict[str, Any]] = {
    "neon_harbor": {
        "title": "Neon Harbor: The Pier 4 Blackout",
        "genre": "cyberpunk_action_rpg",
        "clues": [
            {"clue_id": "substation_meter_log", "name": "Substation-4 Meter Log", "district": "Skybridge Relay Pier", "summary": "Proves Helix manually dropped voltage to 0kV 14 minutes before salt-fog arrived."},
            {"clue_id": "cloned_blackout_fob", "name": "Cloned Blackout Override Fob", "district": "Dr. Sera's Chrome Clinic", "summary": "Carry-code matches Helix Executive Relay #09."},
            {"clue_id": "neural_telemetry_chip", "name": "Unconsented Neural Telemetry Chip", "district": "Kuro's Midnight Ramen", "summary": "Harvested clinic patient bio-logs routed directly to Helix Transit servers."},
        ],
        "evidence_rules": {
            ("fig_vance", "substation_meter_log"): {
                "alibi_cracked": True,
                "leverage_delta": 2,
                "posture_shift": "burnt_badge_awakening",
                "confrontation_note": "Vance stares at the 14-minute timestamp gap and slams his rain-soaked badge on the ramen counter: 'Helix didn't lose Pier 4 to fog — they strangled it.' (+2 Leverage)",
            },
            ("fig_kuro", "neural_telemetry_chip"): {
                "alibi_cracked": True,
                "leverage_delta": 2,
                "posture_shift": "syndicate_solidarity",
                "confrontation_note": "Kuro sets down his ladle and unlocks the back-alley EMP capacitor cache: 'If Helix wired my regulars, Pier 4 stops paying their toll tonight.' (+2 Leverage)",
            },
        },
        "splits": {
            "path_a_power_pier4": {
                "label": "Reroute Pier 4 Power to Sera's Clinic & Kuro's Row",
                "scar_summary": "Helix Skybridge tolls stay permanently dark while Pier 4 docks glow with independent micro-grid power.",
                "world_delta": {"pier4_prices_mult": 0.78, "skybridge_lights": "dark_scarred", "faction_favor": "harbor_syndicate"},
            },
            "path_b_helix_truce": {
                "label": "Strike the Helix Grid Truce",
                "scar_summary": "Upper skybridge towers blaze in neon perfection, but Pier 4 stalls pay permanent metered surcharges.",
                "world_delta": {"pier4_prices_mult": 1.38, "skybridge_lights": "corporate_blazing", "faction_favor": "helix_grid"},
            },
        },
        "endgame_title": "Helix Harbor Grid Tower Climax",
        "bosses": [
            {
                "boss_id": "boss_nh_drone_captain", "name": "Helix Arc-Drone Captain", "level": 18, "max_hp": 520, "stagger_max": 100, "phases": 2,
                "telegraph_tell": "Capacitor wings flare cyan 0.45s before rain-puddle EMP sweep",
                "phase2_tell": "Overclocked twin-rotor barrage across wet pier planks",
                "phase_transition_callout": "Drone Captain sheds armor plating and locks twin shock-rotors — switch to dodge!",
                "counter_move": "parry", "phase2_counter_move": "dodge", "resist_move": "light_combo",
                "counter_mult": 1.55, "counter_hit_stop_ms": 55, "counter_effect": "EMP_OVERLOAD",
                "callout": "Reflect the arc-pulse in Phase 1, then dodge the Phase 2 rotor barrage!",
            },
            {
                "boss_id": "boss_nh_skybridge_enforcer", "name": "Skybridge Relay Enforcer", "level": 48, "max_hp": 1180, "stagger_max": 145, "phases": 2,
                "telegraph_tell": "Magnetic grapple winch locks onto skybridge rail 0.5s before kinetic lunge",
                "phase2_tell": "Electrified rail tether narrows the overpass lane",
                "phase_transition_callout": "Enforcer anchors the magnetic rail tether — switch from dodge to parry to sever the cable!",
                "counter_move": "dodge", "phase2_counter_move": "parry", "resist_move": "heavy_strike",
                "counter_mult": 1.80, "counter_hit_stop_ms": 75, "counter_effect": "RELAY_SEVER",
                "callout": "Slip under the Phase 1 winch lunge, then parry the Phase 2 tether sweep!",
            },
            {
                "boss_id": "boss_nh_korrath_overlord", "name": "Korrath Kuro-Net Overlord", "level": 90, "max_hp": 2650, "stagger_max": 220, "phases": 3,
                "telegraph_tell": "Reactor chest vents violet plasma before blackout shock-slam",
                "phase2_tell": "Holographic decoy clones flank from upper neon gantries",
                "phase_transition_callout": "Korrath shifts through 3 combat doctrines: heavy_strike the reactor (P1) -> dodge holo-clones (P2) -> parry the Overlord blade (P3)!",
                "counter_move": "heavy_strike", "phase2_counter_move": "dodge", "phase3_counter_move": "parry", "resist_move": "light_combo",
                "counter_mult": 2.15, "counter_hit_stop_ms": 95, "counter_effect": "CORE_MELTDOWN",
                "callout": "Adapt across all 3 phases: heavy_strike (P1), dodge (P2), parry (P3)!",
            },
        ],
    },
    "sunken_catacombs": {
        "title": "Sunken Rift Catacombs: The Drowned Bell",
        "genre": "dark_fantasy_dungeon_rpg",
        "clues": [
            {"clue_id": "mason_chisel_marks", "name": "Fresh Mason Chisel Marks", "district": "Sunken Rift Altar", "summary": "Proves the Year 540 seal fracture was cut from inside, not by flood pressure."},
            {"clue_id": "beeswax_bell_seal", "name": "Bell-Warden's Beeswax Seal", "district": "Torchbearer Camp", "summary": "Amber wax cast from the same crucible used by the Bell Choir's inner sexton."},
            {"clue_id": "excavation_writ", "name": "Unpermitted Excavation Writ", "district": "Bell-Bearer Ossuary Vault", "summary": "Signed by a High Reliquary patron seeking the drowned crown beneath Basin Three."},
        ],
        "evidence_rules": {
            ("fig_vesper", "mason_chisel_marks"): {
                "alibi_cracked": True,
                "leverage_delta": 2,
                "posture_shift": "oath_rekindled",
                "confrontation_note": "Vesper traces the fresh chisel groove by torchlight: 'No river cut this angle. Someone opened Basin Three from our side.' (+2 Leverage)",
            },
            ("fig_ash_peddler", "excavation_writ"): {
                "alibi_cracked": True,
                "leverage_delta": 2,
                "posture_shift": "wax_confession",
                "confrontation_note": "The Ash Peddler's whisper cracks as he hands over the reliquary key: 'I poured wax for their ears — I never knew they'd drown the nave.' (+2 Leverage)",
            },
            ("fig_sexton_dorn", "beeswax_bell_seal"): {
                "alibi_cracked": True,
                "leverage_delta": 3,
                "requires_clues": ["mason_chisel_marks", "beeswax_bell_seal"],
                "posture_shift": "fanatic_unmasked",
                "confrontation_note": "Sexton Dorn's Year 540 alibi shatters: the beeswax cast and fresh chisel marks prove he cut the seal himself to let the leviathan in! (+3 Leverage)",
            },
        },
        "splits": {
            "path_a_quench_bell": {
                "label": "Quench the Sunken Bell in Molten Wax",
                "scar_summary": "The Bell Choir's dread resonance dies forever, but the East Nave remains permanently flooded to the knees.",
                "world_delta": {"brazier_heat": "dim_ember", "east_nave_state": "permanently_flooded", "faction_favor": "ash_remnant"},
            },
            "path_b_reignite_braziers": {
                "label": "Re-Ignite the Twin Brazier Seal",
                "scar_summary": "The East Reliquary drains dry beneath golden torchlight, but Vesper's vanguard watch is permanently bound to tend the flame.",
                "world_delta": {"brazier_heat": "blazing_gold", "east_nave_state": "drained_sanctuary", "faction_favor": "torchbearers"},
            },
        },
        "endgame_title": "Abyssal Seal & Drowned Leviathan Climax",
        "bosses": [
            {
                "boss_id": "boss_sc_crypt_warden", "name": "Abyssal Crypt Warden", "level": 22, "max_hp": 640, "stagger_max": 110, "phases": 2,
                "telegraph_tell": "Tower shield slams flagstones 0.4s before halberd thrust",
                "phase2_tell": "Brazier-snuffing sweep plunges the crypt into ember shadow",
                "phase_transition_callout": "Crypt Warden shatters his own shield and sweeps the braziers — switch to parry!",
                "counter_move": "heavy_strike", "phase2_counter_move": "parry", "resist_move": "light_combo",
                "counter_mult": 1.55, "counter_hit_stop_ms": 60, "counter_effect": "SHIELD_CRACK",
                "callout": "Break the shield with heavy_strike (P1), then parry the ember halberd sweep (P2)!",
            },
            {
                "boss_id": "boss_sc_bell_bearer", "name": "Bell-Bearer Warden", "level": 56, "max_hp": 1480, "stagger_max": 160, "phases": 2,
                "telegraph_tell": "Iron clapper draws back with a low bronze hum 0.55s before shockwave toll",
                "phase2_tell": "Double-toll resonance cracks wet stonework around the altar",
                "phase_transition_callout": "Cracked bronze bell tolls twice in flooded acoustics — dodge through the standing wave!",
                "counter_move": "parry", "phase2_counter_move": "dodge", "resist_move": "light_combo",
                "counter_mult": 1.85, "counter_hit_stop_ms": 80, "counter_effect": "RESONANCE_MUTE",
                "callout": "Parry the bronze strike (P1), then dodge the flooded double-toll wave (P2)!",
            },
            {
                "boss_id": "boss_sc_drowned_lich", "name": "Drowned Leviathan Lich", "level": 94, "max_hp": 2900, "stagger_max": 230, "phases": 3,
                "telegraph_tell": "Floodwater spirals upward around the reliquary crown before abyssal deluge",
                "phase2_tell": "Sunken phylactery rings pulse across all four gothic pillars",
                "phase_transition_callout": "Drowned Lich rises across 3 flooded tiers: dodge the spiral tide (P1) -> parry the phylactery pulse (P2) -> heavy_strike the exposed crown (P3)!",
                "counter_move": "dodge", "phase2_counter_move": "parry", "phase3_counter_move": "heavy_strike", "resist_move": "light_combo",
                "counter_mult": 2.15, "counter_hit_stop_ms": 95, "counter_effect": "ABYSSAL_SEAL_BREAK",
                "callout": "Adapt across all 3 phases: dodge (P1), parry (P2), heavy_strike (P3)!",
            },
        ],
    },
    "founders_campus": {
        "title": "Venture City: Demo Day Reckoning",
        "genre": "social_startup_sim",
        "clues": [
            {"clue_id": "cohort01_retention_ledger", "name": "Cohort 01 Retention Ledger", "district": "Founder Playbook Library Atrium", "summary": "Raw SQL telemetry showing real D7 retention at 41% vs Slide Syndicate's fabricated 88%."},
            {"clue_id": "vanity_term_sheet", "name": "Shadow Liquidation Term Sheet", "district": "Soundproof Waterfront Mentor Pod", "summary": "3x participating preference clause buried on page 19 to seize indie IP."},
            {"clue_id": "burn_rate_audit", "name": "Waterfront Burn-Rate Audit", "district": "Waterfront Demo Day Plaza", "summary": "Confirms zero active user sessions behind the Slide Syndicate's stage video."},
        ],
        "evidence_rules": {
            ("fig_maya", "cohort01_retention_ledger"): {
                "alibi_cracked": True,
                "leverage_delta": 2,
                "posture_shift": "partner_conviction",
                "confrontation_note": "Maya taps the real D7 cohort curve on the glass whiteboard: 'Numbers don't blink. Bring this live build onto the Waterfront stage.' (+2 Leverage)",
            },
            ("fig_priya", "vanity_term_sheet"): {
                "alibi_cracked": True,
                "leverage_delta": 2,
                "posture_shift": "stage_spotlight_reclaimed",
                "confrontation_note": "Priya freezes the Slide Syndicate's timer slot and hands you the wireless mic: 'Three minutes, live code, zero prerecorded slides.' (+2 Leverage)",
            },
        },
        "splits": {
            "path_a_open_source_launch": {
                "label": "Ship Open-Source Live Build on Demo Day",
                "scar_summary": "Venture City's Waterfront Plaza rallies behind open builders, permanently burning Slide Syndicate capital access.",
                "world_delta": {"demo_crowd_trust": 1.45, "vc_capital_mult": 0.72, "faction_favor": "campus_guild"},
            },
            "path_b_mega_round_tower": {
                "label": "Sign the Term-Sheet Mega-Round",
                "scar_summary": "Glass Tower HQ opens on the skyline, but founding indie engineers leave your studio for rival Mentor Pods.",
                "world_delta": {"demo_crowd_trust": 0.75, "vc_capital_mult": 1.65, "faction_favor": "slide_syndicate"},
            },
        },
        "endgame_title": "Waterfront Demo Day Series-A Showdown",
        "bosses": [
            {
                "boss_id": "boss_fc_pitch_skeptic", "name": "Pitch Skeptic Bot", "level": 15, "max_hp": 480, "stagger_max": 95, "phases": 2,
                "telegraph_tell": "Laser pointer locks onto TAM slide 0.4s before vanity-metric cross-exam",
                "phase2_tell": "Rapid-fire unit-economics audit sweeps the amphitheater",
                "phase_transition_callout": "Skeptic Bot switches to rapid-fire unit-economics Q&A — dodge the trap framing!",
                "counter_move": "parry", "phase2_counter_move": "dodge", "resist_move": "light_combo",
                "counter_mult": 1.55, "counter_hit_stop_ms": 55, "counter_effect": "METRICS_EXPOSED",
                "callout": "Counter the gotcha question (P1), then sidestep the trap framing (P2)!",
            },
            {
                "boss_id": "boss_fc_vanity_vc", "name": "Slide Syndicate Partner", "level": 45, "max_hp": 1120, "stagger_max": 140, "phases": 2,
                "telegraph_tell": "Buzzword deck expands across the 12m pitch screen before hype wave",
                "phase2_tell": "Exclusive lock-up clause traps your runway counter",
                "phase_transition_callout": "Syndicate Partner drops the hype slides and pulls a lock-up clause — parry with live retention!",
                "counter_move": "dodge", "phase2_counter_move": "parry", "resist_move": "light_combo",
                "counter_mult": 1.80, "counter_hit_stop_ms": 75, "counter_effect": "MOAT_BREAK",
                "callout": "Sidestep the hype wave (P1), then parry the lock-up clause (P2)!",
            },
            {
                "boss_id": "boss_fc_term_sheet_titan", "name": "Series-A Term-Sheet Titan", "level": 85, "max_hp": 2300, "stagger_max": 200, "phases": 3,
                "telegraph_tell": "Gilded preference gavel rises above the Demo Day podium",
                "phase2_tell": "Dilution storm drains unguarded founder equity",
                "phase_transition_callout": "Term-Sheet Titan escalates across 3 rounds: heavy_strike the preference clause (P1) -> dodge the dilution storm (P2) -> parry the final board veto (P3)!",
                "counter_move": "heavy_strike", "phase2_counter_move": "dodge", "phase3_counter_move": "parry", "resist_move": "light_combo",
                "counter_mult": 2.10, "counter_hit_stop_ms": 90, "counter_effect": "TERM_SHEET_SHRED",
                "callout": "Adapt across all 3 rounds: heavy_strike (P1), dodge (P2), parry (P3)!",
            },
        ],
    },
    "sunset_speedway": {
        "title": "Sunset Speedway: The 1:18.42 Coastal Championship",
        "genre": "arcade_drift_racing",
        "vehicles": {
            "apex_gt_coupe": {"name": "Apex GT Coupe", "handling_feel": "Balanced high-downforce cornering, razor turn-in", "base_lap_s": 78.90, "drift_mult": 1.15},
            "solaris_heritage_roadster": {"name": "1930s Solaris Heritage Roadster", "handling_feel": "Tail-happy classic oversteer built for huge coastal drift chains", "base_lap_s": 79.20, "drift_mult": 1.45},
            "wet_spec_proto": {"name": "Turn-4 Wet-Spec Prototype", "handling_feel": "Rain-tuned AWD torque vectoring that ignores coastal squall hydroplaning", "base_lap_s": 78.40, "drift_mult": 1.25},
            "midnight_gtr_drift": {"name": "Midnight GT-R Drift Spec", "handling_feel": "High-angle twin-turbo slip stability through cliffside hairpins", "base_lap_s": 78.55, "drift_mult": 1.55},
            "coastal_rally_turbo": {"name": "Coastal Rally Turbo", "handling_feel": "Short-gear gravel & wet-asphalt rocket with instant boost recovery", "base_lap_s": 78.65, "drift_mult": 1.30},
            "open_wheel_track": {"name": "Solaris Open-Wheel Formula", "handling_feel": "Extreme aero grip demanding millimeter-accurate apex lines", "base_lap_s": 77.95, "drift_mult": 1.05},
            "twin_scroll_time_attack": {"name": "Twin-Scroll Time-Attack Coupe", "handling_feel": "Carbon-splitter lap-record machine built to break Vega's 1:18.42", "base_lap_s": 78.10, "drift_mult": 1.20},
            "solaris_v12_hypercar": {"name": "Solaris V12 Sunset Hypercar", "handling_feel": "Screaming coastal straightaway velocity with active dusk airbrakes", "base_lap_s": 77.75, "drift_mult": 1.28},
        },
        "circuits": [
            {"circuit_id": "golden_dusk_gp", "name": "Golden Dusk Grand Prix", "ai_aggression_tier": "clean_pack_drafting"},
            {"circuit_id": "turn4_squall_sprint", "name": "Turn-4 Coastal Squall Sprint", "ai_aggression_tier": "wet_apex_late_brakers"},
            {"circuit_id": "cliffside_midnight_drift", "name": "Cliffside Midnight Drift", "ai_aggression_tier": "tandem_drift_hunters"},
            {"circuit_id": "solaris_championship_finale", "name": "Solaris Championship Finale", "ai_aggression_tier": "adaptive_championship_duel"},
            {"circuit_id": "harbor_tunnel_dash", "name": "Harbor Tunnel Echo Dash", "ai_aggression_tier": "high_speed_slipstream"},
            {"circuit_id": "lighthouse_switchbacks", "name": "Lighthouse Cliff Switchbacks", "ai_aggression_tier": "technical_apex_rivals"},
            {"circuit_id": "canyon_twilight_run", "name": "Red Canyon Twilight Run", "ai_aggression_tier": "sunset_endurance_pack"},
            {"circuit_id": "grand_coastal_endurance", "name": "Grand Coastal 10-Lap Endurance", "ai_aggression_tier": "tire_wear_strategy_ai"},
        ],
        "rivals": [
            {"rival_id": "marshal_vega_ghost", "name": "Marshal Vega (2009 Wet-Apex Ghost)", "target_lap_s": 78.42, "reward": "wet_apex_split_watch_badge"},
            {"rival_id": "apex_phantom_duel", "name": "Apex Phantom (Dusk Pace-Setter)", "target_lap_s": 77.90, "reward": "coastal_drift_livery"},
            {"rival_id": "solaris_champion", "name": "Solaris Grand Champion", "target_lap_s": 77.20, "reward": "solaris_laurel_trophy"},
        ],
        "upgrades": [
            {"upgrade_id": "ecu_twin_scroll", "name": "Solaris Twin-Scroll ECU Chip", "lap_gain_s": 0.85, "drift_bonus": 1.25},
            {"upgrade_id": "semi_slick_wet", "name": "Turn-4 Rain-Groove Semi-Slicks", "lap_gain_s": 0.95, "drift_bonus": 1.35},
        ],
        "liveries": [
            {"livery_id": "solaris_gold_carbon", "name": "Solaris Gold Carbon", "description": "Gold-leaf carbon hood with brushed copper pins"},
            {"livery_id": "dusk_hunter_wrap", "name": "Dusk Hunter Wrap", "description": "Matte dusk-hunter wrap with sunset gradient stripes"},
            {"livery_id": "midnight_sakura", "name": "Midnight Sakura", "description": "Midnight black with subtle sakura petal decals"},
            {"livery_id": "arctic_ghost", "name": "Arctic Ghost", "description": "Pearl white with ice-crystal lacquer finish"},
        ],
        "coastal_landmarks": [
            {"landmark_id": "turn4_cliff_overlook", "name": "Turn-4 Cliff Overlook"},
            {"landmark_id": "harbor_echo_tunnel", "name": "Harbor Echo Tunnel"},
            {"landmark_id": "lighthouse_switchbacks", "name": "Lighthouse Switchbacks"},
        ],
    },
    "zen_sanctuary": {
        "title": "Zen Sanctuary: Harmonics of the Cloud Bell",
        "genre": "meditative_craft_rpg",
        "splits": {
            "path_a_preserve_crack": {
                "label": "Preserve the Cracked Cloud Bell's Wild 5th Harmonic",
                "scar_summary": "The typhoon-cracked bronze bell remains untouched; pilgrims hear its haunting fifth overtone across the valley while the Imperial Museum withdraws patronage.",
                "world_delta": {"bell_harmonic": "wild_fifth_overtone", "shrine_patronage": "independent_pilgrims"},
            },
            "path_b_recast_bronze": {
                "label": "Recast the Cloud Bell in Pure Imperial Bronze",
                "scar_summary": "The restored bell rings with crisp classical perfection and funds new pagoda cedar roofs, but Brother Ren retires in quiet grief for the lost storm harmonic.",
                "world_delta": {"bell_harmonic": "pure_classical_bronze", "shrine_patronage": "imperial_grant"},
            },
        },
        "endgame_title": "Autumn Equinox Cloud Bell Reflection",
        "ladder_tiers": [
            {"elo": 1000, "title": "Lantern Novice", "opponent": "Sora Mist-Walker"},
            {"elo": 1400, "title": "Koi Terrace Club Player", "opponent": "Kenji Artisan"},
            {"elo": 1800, "title": "Cloud Bell Dan", "opponent": "Brother Ren"},
            {"elo": 2100, "title": "Shrine Grandmaster", "opponent": "Hana Shrine Keeper"},
        ],
        "rituals": [
            {"ritual_id": "cloud_bell_fifth_harmonic", "name": "Cloud Bell 5th-Harmonic Listening", "harmony_gain": 35, "host": "Hana Shrine Keeper", "note": "Strike softly with cedar mallet; the typhoon crack yields a warm fifth overtone across the lotus pond."},
            {"ritual_id": "uji_matcha_ceremony", "name": "Uji Matcha Dusk Tea Ceremony", "harmony_gain": 30, "host": "Hana Shrine Keeper", "note": "Whisk ceremonial matcha beside the koi lantern terrace while autumn mist settles."},
            {"ritual_id": "cedar_koto_duet", "name": "Thirteen-String Cloud Koto Recital", "harmony_gain": 35, "host": "Kenji Artisan", "note": "Resonate with the cedar skiff dock as sixty golden koi gather beneath the bridge."},
        ],
    },
    "chat_sandbox": {
        "title": "Friends Lounge: Starlight Lantern Circle",
        "genre": "cozy_polyglot_social",
        "splits": {
            "path_a_open_night_market": {
                "label": "Open Starlight Courtyard to the Public Night Market",
                "scar_summary": "Bustling lanterns and 8-language trade stalls fill the courtyard forever; intimate fireside conversations are replaced by the roar of the crowd.",
                "world_delta": {"courtyard_mood": "public_market", "language_buzz": 8, "acoustic_nights": 0},
            },
            "path_b_intimate_sanctuary": {
                "label": "Keep Starlight Circle an Intimate Fireside Sanctuary",
                "scar_summary": "Quiet deep-bond conversations and private acoustic nights under the lantern archway are preserved forever; the market stalls never come.",
                "world_delta": {"courtyard_mood": "fireside_sanctuary", "language_buzz": 0, "acoustic_nights": 365},
            },
        },
        "ladder_tiers": [
            {"elo": 1000, "title": "Fireside Newcomer", "opponent": "Aria"},
            {"elo": 1400, "title": "Lantern Regular", "opponent": "Kenji Strolling Patron"},
            {"elo": 1800, "title": "Sakura Strategist", "opponent": "Vance Strolling Patron"},
            {"elo": 2100, "title": "Starlight Grandmaster", "opponent": "Hana Strolling Patron"},
        ],
        "courtyard_themes": ["autumn_sakura_lanterns", "winter_snow_kotatsu", "summer_firefly_matsuri", "spring_blossom_tea"],
        "keepsake_gifts": ["roasted_barley_tin", "hand_carved_go_stone", "calligraphy_fan", "paper_crane_lantern"],
        "daily_quests": [
            {"quest_id": "daily_polyglot_greeting", "name": "Greet a Traveler in 2 Languages", "cosmetic_reward": "paper_lantern_aura"},
            {"quest_id": "daily_tabletop_match", "name": "Play Ranked Chess or 9x9 Go Under the Sakura", "cosmetic_reward": "roasted_barley_teacup_emote"},
            {"quest_id": "daily_aria_memory", "name": "Share a Personal Story with Aria", "cosmetic_reward": "golden_sakura_petal_trail"},
        ],
        "challenges": [
            {"challenge_id": "polyglot_8lang_toast", "name": "Eight-Language Lantern Welcome", "languages": ["en", "es", "fr", "ja", "ko", "de", "pt", "zh"], "host": "Aria", "note": "Share a warm greeting across eight languages under the Edison festoon archway."},
            {"challenge_id": "fireside_tabletop_circle", "name": "Fireside Chess & 9x9 Go Circle", "host": "Hana Strolling Patron", "note": "Complete a friendly Chess or 9x9 Go opening with roasted barley tea served warm."},
            {"challenge_id": "private_memory_oath", "name": "Aria Private Memory Keepsake", "host": "Aria", "note": "Store a strictly personal conversation keepsake isolated from every other player."},
        ],
    },
}


class CampaignRuntimeStore:
    """Thread-safe SQLite runtime store with strict (world_id, player_id) personal scope isolation."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS campaign_state (
                world_id TEXT NOT NULL,
                player_id TEXT NOT NULL,
                state_json TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (world_id, player_id)
            )
            """
        )
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _default_state(self, world_id: str, player_id: str) -> dict[str, Any]:
        return {
            "world_id": world_id,
            "player_id": player_id,
            "canon_scope": "personal",
            "discovered_clues": [],
            "cracked_alibis": [],
            "leverage": 0,
            "committed_split": "",
            "world_scar": "",
            "endgame_completed": False,
            "preserved_split": "",
            "active_boss_combat": {},
            "defeated_bosses": [],
            "best_lap_s": 79.80,
            "vehicle_id": "apex_gt_coupe",
            "circuits_cleared": [],
            "weather": "golden_dusk",
            "upgrades": [],
            "rivals_beaten": [],
            "custom_livery": "",
            "coastal_landmarks_discovered": [],
            "drift_bank_xp": 0,
            "harmony_score": 0,
            "tabletop_elo": 1000,
            "shrine_rank": "Lantern Novice",
            "completed_rituals": [],
            "completed_challenges": [],
            "daily_quests_done": [],
            "unlocked_cosmetics": [],
            "courtyard_theme": "autumn_sakura_lanterns",
            "keepsake_collection": [],
            "friendship_bonds": {},
            "streak_days": 1,
        }

    def _get(self, world_id: str, player_id: str) -> dict[str, Any]:
        row = self._conn.execute(
            "SELECT state_json FROM campaign_state WHERE world_id=? AND player_id=?",
            (world_id, player_id),
        ).fetchone()
        if row:
            return json.loads(row[0])
        st = self._default_state(world_id, player_id)
        self._save(st)
        return st

    def _save(self, st: dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            "INSERT OR REPLACE INTO campaign_state (world_id, player_id, state_json, updated_at) VALUES (?, ?, ?, ?)",
            (st["world_id"], st["player_id"], json.dumps(st), now),
        )
        self._conn.commit()

    def get_state(self, world_id: str, player_id: str) -> dict[str, Any]:
        spec = CAMPAIGN_WORLD_SPECS.get(world_id)
        if not spec:
            return {"ok": False, "error": f"unknown world_id: {world_id}"}
        with self._lock:
            st = self._get(world_id, player_id)
        return {"ok": True, "world_id": world_id, "title": spec["title"], "genre": spec["genre"], "state": st, "spec_summary": {
            "clues": len(spec.get("clues", [])),
            "bosses": len(spec.get("bosses", [])),
            "splits": list((spec.get("splits") or {}).keys()),
            "rivals": len(spec.get("rivals", [])),
            "rituals": len(spec.get("rituals", [])),
            "challenges": len(spec.get("challenges", [])),
        }}

    def discover_clue(self, world_id: str, player_id: str, clue_id: str) -> dict[str, Any]:
        spec = CAMPAIGN_WORLD_SPECS.get(world_id)
        if not spec:
            return {"ok": False, "error": f"unknown world_id: {world_id}"}
        clue = next((c for c in spec.get("clues", []) if c["clue_id"] == clue_id), None)
        if not clue:
            return {"ok": False, "error": f"unknown clue_id: {clue_id}"}
        with self._lock:
            st = self._get(world_id, player_id)
            if clue_id not in st["discovered_clues"]:
                st["discovered_clues"].append(clue_id)
                self._save(st)
        return {"ok": True, "clue": clue, "discovered_count": len(st["discovered_clues"])}

    def present_evidence(self, world_id: str, player_id: str, figure_id: str, clue_id: str) -> dict[str, Any]:
        spec = CAMPAIGN_WORLD_SPECS.get(world_id)
        if not spec:
            return {"ok": False, "error": f"unknown world_id: {world_id}"}
        with self._lock:
            st = self._get(world_id, player_id)
            if clue_id not in st["discovered_clues"]:
                return {"ok": False, "error": f"clue_id '{clue_id}' not discovered yet"}
            discovered = set(st["discovered_clues"])
            rules = spec.get("evidence_rules") or {}
            rule = rules.get((figure_id, clue_id))
            if rule is not None and "requires_clues" in rule:
                if not set(rule["requires_clues"]).issubset(discovered):
                    return {"ok": False, "error": f"insufficient evidence for {figure_id}: missing prerequisite clues"}
            if rule is None:
                st["leverage"] = max(0, int(st["leverage"]) - 1)
                self._save(st)
                return {
                    "ok": True,
                    "alibi_cracked": False,
                    "wrong_accusation": True,
                    "leverage_delta": -1,
                    "leverage": st["leverage"],
                    "posture_shift": "dismissive_pushback",
                    "confrontation_note": f"{figure_id} waves {clue_id} aside: 'That proves nothing against me — check your notes before accusing.' (-1 Leverage)",
                }
            key = f"{figure_id}:{clue_id}"
            if key not in st["cracked_alibis"]:
                st["cracked_alibis"].append(key)
                st["leverage"] = int(st["leverage"]) + int(rule["leverage_delta"])
                self._save(st)
            return {
                "ok": True,
                "alibi_cracked": True,
                "wrong_accusation": False,
                "leverage_delta": int(rule["leverage_delta"]),
                "leverage": st["leverage"],
                "posture_shift": rule["posture_shift"],
                "confrontation_note": rule["confrontation_note"],
            }

    def preview_split(self, world_id: str, player_id: str) -> dict[str, Any]:
        spec = CAMPAIGN_WORLD_SPECS.get(world_id)
        if not spec or not spec.get("splits"):
            return {"ok": False, "error": f"no split configured for {world_id}"}
        with self._lock:
            st = self._get(world_id, player_id)
        return {
            "ok": True,
            "world_id": world_id,
            "irreversible_warning": "PERMANENT WORLD CHOICE: Once committed, this decision cannot be undone and its scar persists through Endgame.",
            "already_committed": st.get("committed_split", ""),
            "choices": {
                k: {"label": v["label"], "permanent_consequence": v["scar_summary"]}
                for k, v in spec["splits"].items()
            },
        }

    def commit_split(self, world_id: str, player_id: str, path: str) -> dict[str, Any]:
        spec = CAMPAIGN_WORLD_SPECS.get(world_id)
        if not spec or not spec.get("splits"):
            return {"ok": False, "error": f"no split configured for {world_id}"}
        sp = spec["splits"].get(path)
        if not sp:
            return {"ok": False, "error": f"unknown split path: {path}"}
        with self._lock:
            st = self._get(world_id, player_id)
            if st["committed_split"]:
                return {
                    "ok": False,
                    "irreversible_refused": True,
                    "committed_split": st["committed_split"],
                    "error": f"Irreversible choice already locked ({st['committed_split']}); undo refused.",
                }
            st["committed_split"] = path
            st["world_scar"] = sp["scar_summary"]
            self._save(st)
        cinematics = {
            "neon_harbor": {
                "visual_mutation": "Pier 4 micro-grid lanterns blaze turquoise while Helix Skybridge billboards flicker dark across the rain." if "power_pier4" in path else "Helix Skybridge towers flare blinding magenta while metered toll-gates lock across Pier 4 docks.",
                "audio_shift": "Harbor synthwave drops into warm dockside bassline" if "power_pier4" in path else "Corporate drone hum overtakes Pier 4 rain ambience",
                "live_scene_beat": "Real-time harbor skyline light-switch visible from Kuro's Ramen counter.",
            },
            "sunken_catacombs": {
                "visual_mutation": "Molten amber wax seals the great iron bell as black groundwater rises knee-deep around the East Nave gothic pillars." if "quench_bell" in path else "Twin golden braziers roar to life as floodwaters drain down Basin Three sluices.",
                "audio_shift": "Dread bronze resonance falls permanently silent; slow water lap echoes" if "quench_bell" in path else "Crackling golden torchfire echoes cleanly across dry flagstones",
                "live_scene_beat": "Real-time East Nave water-level and brazier illumination shift.",
            },
            "founders_campus": {
                "visual_mutation": "Open-source live demo banners unfurl across Waterfront Plaza while Slide Syndicate billboards go blank." if "open_source" in path else "Glass Tower HQ illuminates above the Clock Tower while indie studio lights dim along the pier.",
                "audio_shift": "Demo Day crowd cheers swell over acoustic waterfront chill" if "open_source" in path else "Sleek boardroom ambient score replaces dockside energy",
                "live_scene_beat": "Real-time Demo Day Plaza screen & campus lighting shift.",
            },
            "zen_sanctuary": {
                "visual_mutation": "Mossy cedar belfry keeps its storm-cracked bronze bell glowing in autumn twilight." if "preserve_crack" in path else "Freshly recast gilded bronze bell gleams beneath newly shingled pagoda eaves.",
                "audio_shift": "Haunting wild fifth-harmonic overtone drifts across the lotus pond" if "preserve_crack" in path else "Pure classical bronze chime resonates cleanly across the valley",
                "live_scene_beat": "Real-time Cloud Bell visual & harmonic transformation.",
            },
            "chat_sandbox": {
                "visual_mutation": "Festival lanterns multiply across all 8 language market stalls under the Ancient Sakura Tree." if "open_night_market" in path else "Soft amber paper lanterns dim into an intimate fireside circle around the acoustic veranda.",
                "audio_shift": "Lively polyglot night-market murmur and acoustic guitar" if "open_night_market" in path else "Quiet fireside acoustic strings and warm tea kettle steam",
                "live_scene_beat": "Real-time courtyard lantern density & festival mood shift.",
            },
        }
        return {
            "ok": True, "committed_split": path, "label": sp["label"],
            "world_scar": sp["scar_summary"], "world_delta": sp["world_delta"],
            "world_scar_cinematic": cinematics.get(world_id, {"visual_mutation": sp["scar_summary"], "audio_shift": "ambient_layer_shifted", "live_scene_beat": "Real-time scene scar applied."}),
        }

    def trigger_endgame(self, world_id: str, player_id: str) -> dict[str, Any]:
        spec = CAMPAIGN_WORLD_SPECS.get(world_id)
        if not spec:
            return {"ok": False, "error": f"unknown world_id: {world_id}"}
        with self._lock:
            st = self._get(world_id, player_id)
            st["endgame_completed"] = True
            st["preserved_split"] = st["committed_split"]
            self._save(st)
        return {
            "ok": True,
            "endgame_title": spec.get("endgame_title", spec["title"]),
            "preserved_split": st["preserved_split"],
            "world_scar_preserved": st["world_scar"],
            "defeated_bosses": len(st["defeated_bosses"]),
        }

    def boss_combat_step(self, world_id: str, player_id: str, boss_id: str, move: str = "light_combo") -> dict[str, Any]:
        spec = CAMPAIGN_WORLD_SPECS.get(world_id)
        if not spec:
            return {"ok": False, "error": f"unknown world_id: {world_id}"}
        boss = next((b for b in spec.get("bosses", []) if b["boss_id"] == boss_id), None)
        if not boss:
            return {"ok": False, "error": f"unknown boss_id: {boss_id}"}
        raw_mv = str(move or "light_combo").strip().lower()
        diegetic_aliases = {
            "rebuttal_metrics": "parry",
            "pivot_reframe": "dodge",
            "live_demo_drop": "heavy_strike",
        }
        mv = diegetic_aliases.get(raw_mv, raw_mv)
        move_stats = {
            "light_combo": (0.14, 16, 0),
            "heavy_strike": (0.22, 24, 50),
            "parry": (0.10, 34, 50),
            "dodge": (0.08, 22, 0),
            "finisher": (0.38, 0, 65),
        }
        if mv not in move_stats:
            return {"ok": False, "error": f"unknown move: {raw_mv}"}
        dmg_frac, stag_add, hit_stop_ms = move_stats[mv]
        with self._lock:
            st = self._get(world_id, player_id)
            cur = st["active_boss_combat"].get(boss_id)
            if not cur or cur.get("defeated"):
                cur = {
                    "boss_id": boss_id, "name": boss["name"], "hp": boss["max_hp"], "max_hp": boss["max_hp"],
                    "stagger": 0, "stagger_max": boss["stagger_max"], "phase": 1, "max_phases": boss["phases"],
                    "staggered_window": False, "turns": 0, "defeated": False,
                }
            if cur["phase"] >= 3 and boss.get("phase3_counter_move"):
                active_counter = str(boss["phase3_counter_move"])
            elif cur["phase"] >= 2 and boss.get("phase2_counter_move"):
                active_counter = str(boss["phase2_counter_move"])
            else:
                active_counter = str(boss["counter_move"])
            prev_phase = int(cur["phase"])
            counter_bonus = (mv == active_counter)
            resisted = (mv == boss["resist_move"]) and (not counter_bonus)
            mult = 2.0 if (cur["staggered_window"] and mv in ("finisher", "heavy_strike")) else 1.0
            if counter_bonus:
                mult *= float(boss["counter_mult"])
                hit_stop_ms = int(boss["counter_hit_stop_ms"])
            elif resisted:
                mult *= 0.55
            dmg = max(14, int(round(cur["max_hp"] * dmg_frac * mult)))
            cur["hp"] = max(0, cur["hp"] - dmg)
            cur["turns"] += 1
            if cur["staggered_window"] and mv in ("finisher", "heavy_strike"):
                cur["stagger"] = 0
                cur["staggered_window"] = False
            else:
                add_s = int(round(cur["stagger_max"] * (stag_add / 100.0) * (1.5 if counter_bonus else 1.0)))
                cur["stagger"] = min(cur["stagger_max"], cur["stagger"] + max(stag_add, add_s))
                if cur["stagger"] >= cur["stagger_max"]:
                    cur["staggered_window"] = True
            ratio = cur["hp"] / max(1, cur["max_hp"])
            if cur["max_phases"] >= 3 and ratio <= 0.30:
                cur["phase"] = 3
            elif cur["max_phases"] >= 2 and ratio <= 0.55:
                cur["phase"] = 2
            if cur["hp"] <= 0:
                cur["defeated"] = True
                if boss_id not in st["defeated_bosses"]:
                    st["defeated_bosses"].append(boss_id)
            st["active_boss_combat"][boss_id] = cur
            self._save(st)
        tell = boss["phase2_tell"] if cur["phase"] >= 2 else boss["telegraph_tell"]
        feedback = (
            f"COUNTER {boss['counter_effect']} ({boss['counter_mult']}x dmg, {hit_stop_ms}ms hit-stop)!"
            if counter_bonus else (f"RESISTED ({mv} glanced off) — read: {boss['callout']}" if resisted else tell)
        )
        return {
            "ok": True,
            "boss_id": boss_id,
            "move": mv,
            "diegetic_move_used": raw_mv,
            "damage_dealt": dmg,
            "hit_stop_ms": hit_stop_ms,
            "active_tell": tell,
            "counter_move": active_counter,
            "active_counter_move": active_counter,
            "phase_transition_callout": boss.get("phase_transition_callout", "") if (cur["phase"] > prev_phase or cur["phase"] >= 2) else "",
            "counter_mult": boss["counter_mult"],
            "counter_effect": boss["counter_effect"],
            "counter_bonus_triggered": counter_bonus,
            "resisted": resisted,
            "tactical_feedback": feedback,
            "combat": cur,
        }

    def signature_activity(self, world_id: str, player_id: str, op: str, target_id: str = "", weather: str = "") -> dict[str, Any]:
        spec = CAMPAIGN_WORLD_SPECS.get(world_id)
        if not spec:
            return {"ok": False, "error": f"unknown world_id: {world_id}"}
        with self._lock:
            st = self._get(world_id, player_id)
            if world_id == "sunset_speedway":
                if op == "select_vehicle":
                    veh = (spec.get("vehicles") or {}).get(target_id)
                    if not veh:
                        return {"ok": False, "error": f"unknown vehicle: {target_id}"}
                    st["vehicle_id"] = target_id
                    self._save(st)
                    return {"ok": True, "vehicle_id": target_id, "vehicle": veh}
                if op == "install_upgrade":
                    upg = next((u for u in spec["upgrades"] if u["upgrade_id"] == target_id), None)
                    if not upg:
                        return {"ok": False, "error": f"unknown upgrade: {target_id}"}
                    if target_id not in st["upgrades"]:
                        st["upgrades"].append(target_id)
                        self._save(st)
                    return {"ok": True, "upgrade": upg, "installed_upgrades": st["upgrades"]}
                if op == "set_weather":
                    st["weather"] = weather or "coastal_squall"
                    self._save(st)
                    return {"ok": True, "weather": st["weather"]}
                if op == "customize_livery":
                    liv = next((l for l in spec.get("liveries", []) if l["livery_id"] == target_id), None)
                    if not liv:
                        return {"ok": False, "error": f"unknown livery: {target_id}"}
                    st["custom_livery"] = target_id
                    self._save(st)
                    return {"ok": True, "livery": liv, "custom_livery": target_id}
                if op == "coastal_freeroam_cruise":
                    landmarks = spec.get("coastal_landmarks", [])
                    discovered = st.setdefault("coastal_landmarks_discovered", [])
                    for lm in landmarks:
                        if lm["landmark_id"] not in discovered:
                            discovered.append(lm["landmark_id"])
                    st["drift_bank_xp"] = int(st.get("drift_bank_xp", 0)) + len(landmarks) * 120
                    self._save(st)
                    return {"ok": True, "landmarks_discovered": discovered, "drift_bank_xp": st["drift_bank_xp"],
                            "callout": "Open coastal free-roam! Discover scenic landmarks and earn drift bank XP."}
                if op == "record_lap":
                    veh_id = st.get("vehicle_id", "apex_gt_coupe")
                    veh = (spec.get("vehicles") or {}).get(veh_id, {"name": veh_id, "base_lap_s": 78.90, "drift_mult": 1.15, "handling_feel": "Balanced"})
                    circ = next((c for c in spec.get("circuits", []) if c["circuit_id"] == target_id), spec["circuits"][0])
                    gain = sum(u["lap_gain_s"] for u in spec["upgrades"] if u["upgrade_id"] in st["upgrades"])
                    has_wet_tires = "semi_slick_wet" in st.get("upgrades", [])
                    is_squall = st["weather"] == "coastal_squall"
                    sq_pen = 0.0 if (veh_id == "wet_spec_proto" or has_wet_tires) else (2.45 if is_squall else 0.0)
                    lap_s = round(max(75.2, float(veh["base_lap_s"]) - gain + sq_pen), 2)
                    st["best_lap_s"] = round(min(float(st["best_lap_s"]), lap_s), 2)
                    if circ["circuit_id"] not in st.setdefault("circuits_cleared", []):
                        st["circuits_cleared"].append(circ["circuit_id"])
                    beaten = [r["rival_id"] for r in spec["rivals"] if st["best_lap_s"] <= r["target_lap_s"]]
                    st["rivals_beaten"] = beaten
                    drift_score = int((12400 + gain * 2500) * float(veh["drift_mult"]))
                    if drift_score >= 21000:
                        drift_tier, next_thr = "APEX_PLATINUM", None
                    elif drift_score >= 16000:
                        drift_tier, next_thr = "GOLD", 21000
                    elif drift_score >= 12000:
                        drift_tier, next_thr = "SILVER", 16000
                    else:
                        drift_tier, next_thr = "BRONZE", 12000
                    lb_rank = "#1 Coastal Dusk" if st["best_lap_s"] <= 77.20 else ("#2 Podium" if st["best_lap_s"] <= 78.42 else "#4 Qualifier")
                    self._save(st)
                    return {
                        "ok": True, "lap_s": lap_s, "best_lap_s": st["best_lap_s"], "weather": st["weather"],
                        "optimal_line_shift": "outer_wet_groove_turn4" if is_squall else "inner_dry_apex",
                        "pit_strategy_note": "Rain-groove semi-slicks or AWD wet-spec eliminate the +2.45s coastal squall hydroplaning penalty.",
                        "vehicle_id": veh_id, "vehicle_handling_feel": veh["handling_feel"],
                        "circuit": circ["name"], "ai_aggression_tier": circ["ai_aggression_tier"],
                        "circuits_cleared": st["circuits_cleared"],
                        "rivals_beaten": beaten, "drift_score": drift_score,
                        "drift_tier": drift_tier, "next_tier_threshold": next_thr,
                        "multiplier_breakdown": f"base_drift(12400) + upgrades({int(gain*2500)}) x chassis({veh['drift_mult']}x)",
                        "leaderboard_rank": lb_rank,
                        "callout": f"Marshal Vega (Pit Radio): Clean {lap_s}s split ({lb_rank}, {drift_tier} drift) on {circ['name']} in {veh['name']}!",
                    }
            elif world_id == "neon_harbor":
                if op == "skybridge_hijack_heist":
                    st.setdefault("completed_challenges", [])
                    if "skybridge_hijack_heist" not in st["completed_challenges"]:
                        st["completed_challenges"].append("skybridge_hijack_heist")
                        self._save(st)
                    return {
                        "ok": True, "heist_ok": True, "broadcast_reach": "all_12_harbor_districts",
                        "syndicate_morale_delta": 25,
                        "setpiece_beat": "Echo-9 splices the 2087 Pier 4 brownout audit live onto every Helix skybridge billboard for 90 seconds while dodging patrol searchlights!",
                    }
            elif world_id == "founders_campus":
                if op == "companion_quest":
                    cquests = {
                        "maya_chess_mentorship": {"npc": "Maya Chen", "assist": "blitz_composure_buff", "beat": "Beat Maya's 3-minute Waterfront Chess endgame to earn her Demo Day keynote endorsement."},
                        "devon_overnight_ship": {"npc": "Devon Park", "assist": "zero_latency_live_demo", "beat": "Pair-program a zero-crash live WebGL build on the Computing Wings floor before sunrise."},
                        "elena_open_hardware_pact": {"npc": "Elena Rostova", "assist": "open_silicon_crowd_rally", "beat": "Audit Sterling's liquidation clause with Elena and rally indie hardware builders to your stage."},
                    }
                    qid = target_id if target_id in cquests else "maya_chess_mentorship"
                    cq = cquests[qid]
                    bonds = st.setdefault("friendship_bonds", {})
                    if qid not in st.setdefault("completed_challenges", []):
                        st["completed_challenges"].append(qid)
                        bonds[cq["npc"]] = int(bonds.get(cq["npc"], 0)) + 2
                    self._save(st)
                    return {"ok": True, "companion_quest": qid, "npc": cq["npc"], "unlocked_assist": cq["assist"], "bond_level": bonds.get(cq["npc"], 2), "story_beat": cq["beat"]}
            elif world_id == "zen_sanctuary":
                if op == "tabletop_ladder_match":
                    tiers = spec.get("ladder_tiers") or []
                    cur_elo = int(st.get("tabletop_elo", 1000))
                    next_tier = next((t for t in tiers if t["elo"] > cur_elo), tiers[-1])
                    st["tabletop_elo"] = int(next_tier["elo"])
                    st["shrine_rank"] = str(next_tier["title"])
                    self._save(st)
                    return {"ok": True, "tabletop_elo": st["tabletop_elo"], "shrine_rank": st["shrine_rank"], "defeated_opponent": next_tier["opponent"]}
                if op == "brew_matcha":
                    try:
                        temp_c = int(target_id) if target_id.isdigit() else 78
                    except ValueError:
                        temp_c = 78
                    whisk_style = weather or "slow_circle"
                    if temp_c > 80:
                        harmony_gain = 5
                        perfect = False
                        feedback = "Water boiled past 80C — Yumi winces as the first-flush Uji leaves scorch!"
                    elif 72 <= temp_c <= 80 and whisk_style == "slow_circle":
                        harmony_gain = 35
                        perfect = True
                        feedback = "Perfect whisk! Ceremonial matcha blooms jade-green with a crisp umami finish."
                    else:
                        harmony_gain = 15
                        perfect = False
                        feedback = "The matcha is drinkable but the whisk strokes are uneven."
                    st["harmony_score"] = int(st["harmony_score"]) + harmony_gain
                    self._save(st)
                    return {"ok": True, "perfect": perfect, "harmony_gain": harmony_gain, "feedback": feedback, "harmony_score": st["harmony_score"]}
                if op == "strike_cloud_bell":
                    strike_force = target_id or "soft_cedar"
                    if strike_force == "full_force":
                        perfect = False
                        harmony_gain = 5
                        feedback = "Struck too hard — harsh bronze clang risks widening the typhoon crack!"
                    elif strike_force == "soft_cedar":
                        perfect = True
                        harmony_gain = 40
                        feedback = "The fifth harmonic resonates across the lotus pond — a warm, haunting overtone!"
                        if "fifth_harmonic_resonance" not in st.setdefault("unlocked_cosmetics", []):
                            st["unlocked_cosmetics"].append("fifth_harmonic_resonance")
                    else:
                        perfect = False
                        harmony_gain = 10
                        feedback = "A modest toll echoes softly over the valley."
                    st["harmony_score"] = int(st["harmony_score"]) + harmony_gain
                    self._save(st)
                    return {"ok": True, "perfect": perfect, "harmony_gain": harmony_gain, "feedback": feedback, "harmony_score": st["harmony_score"]}
                rit = next((r for r in spec["rituals"] if r["ritual_id"] == target_id), spec["rituals"][0])
                if rit["ritual_id"] not in st["completed_rituals"]:
                    st["completed_rituals"].append(rit["ritual_id"])
                    st["harmony_score"] = int(st["harmony_score"]) + int(rit["harmony_gain"])
                    self._save(st)
                return {"ok": True, "ritual": rit, "harmony_score": st["harmony_score"], "completed_rituals": st["completed_rituals"]}
            elif world_id == "chat_sandbox":
                if op == "tea_rest":
                    st["social_energy"] = 100
                    self._save(st)
                    return {"ok": True, "social_energy": 100, "note": "Shared a warm pot of roasted barley tea with Kenji — social energy fully restored."}
                if op == "polyglot_clue_translate":
                    riddles = {
                        "sakura_lantern_riddle": ("JA", "Sakura lanterns bloom where twelve strangers first shared tea under rain.", "founders_teahouse_poem"),
                        "torii_dusk_riddle": ("ES", "Between twin vermilion gates, no guest leaves carrying another's secret.", "vermilion_oath_charm"),
                        "barley_tea_riddle": ("FR", "When the last chess clock stops at dawn, the kettle still remembers every voice.", "first_night_founder_chronicle"),
                    }
                    if target_id not in riddles:
                        return {"ok": False, "error": f"unknown riddle: {target_id}"}
                    lang, trans, keepsake = riddles[target_id]
                    kc = st.setdefault("keepsake_collection", [])
                    if keepsake not in kc:
                        kc.append(keepsake)
                    done_r = st.setdefault("translated_riddles", [])
                    bonds = st.setdefault("friendship_bonds", {})
                    if target_id not in done_r:
                        done_r.append(target_id)
                        bonds["Aria"] = int(bonds.get("Aria", 0)) + 2
                        st["social_energy"] = max(0, int(st.get("social_energy", 100)) - 15)
                    self._save(st)
                    return {
                        "ok": True, "riddle_id": target_id, "language": lang, "translation": trans,
                        "keepsake_unlocked": keepsake, "mystery_stage": len(done_r), "mystery_complete": len(done_r) >= 3,
                        "aria_bond": bonds.get("Aria", 2), "social_energy": int(st.get("social_energy", 100)),
                        "bond_tier": "Confidant" if bonds.get("Aria", 0) >= 4 else "Kindred Guest",
                    }
                if op == "festival_split":
                    if st.get("committed_split"):
                        return {"ok": False, "irreversible_refused": True, "committed_split": st["committed_split"],
                                "error": "Festival choice already locked; undo refused."}
                    sp = (spec.get("splits") or {}).get(target_id)
                    if not sp:
                        return {"ok": False, "error": f"unknown festival path: {target_id}"}
                    st["committed_split"] = target_id
                    st["world_scar"] = sp["scar_summary"]
                    self._save(st)
                    return {"ok": True, "committed_split": target_id, "world_scar": sp["scar_summary"], "world_delta": sp["world_delta"]}
                if op == "decorate_courtyard":
                    themes = spec.get("courtyard_themes") or ["autumn_sakura_lanterns"]
                    chosen = target_id if target_id in themes else themes[0]
                    st["courtyard_theme"] = chosen
                    if f"theme:{chosen}" not in st.setdefault("unlocked_cosmetics", []):
                        st["unlocked_cosmetics"].append(f"theme:{chosen}")
                    self._save(st)
                    return {"ok": True, "courtyard_theme": chosen, "unlocked_cosmetics": st["unlocked_cosmetics"]}
                if op == "trade_gift":
                    gifts = spec.get("keepsake_gifts") or ["roasted_barley_tin"]
                    gift = target_id if target_id in gifts else gifts[0]
                    if gift not in st.setdefault("keepsake_collection", []):
                        st["keepsake_collection"].append(gift)
                    partner = weather or "Aria"
                    bonds = st.setdefault("friendship_bonds", {})
                    bonds[partner] = int(bonds.get(partner, 0)) + 1
                    self._save(st)
                    return {"ok": True, "gift": gift, "partner": partner, "bond_level": bonds[partner], "keepsake_collection": st["keepsake_collection"]}
                if op == "tabletop_ladder_match":
                    tiers = spec.get("ladder_tiers") or []
                    cur_elo = int(st.get("tabletop_elo", 1000))
                    next_tier = next((t for t in tiers if t["elo"] > cur_elo), tiers[-1])
                    st["tabletop_elo"] = int(next_tier["elo"])
                    st["shrine_rank"] = str(next_tier["title"])
                    self._save(st)
                    return {"ok": True, "tabletop_elo": st["tabletop_elo"], "lounge_rank": st["shrine_rank"], "defeated_opponent": next_tier["opponent"]}
                if op == "daily_quest":
                    dq = next((q for q in spec.get("daily_quests", []) if q["quest_id"] == target_id), spec["daily_quests"][0])
                    if dq["quest_id"] not in st.setdefault("daily_quests_done", []):
                        st["daily_quests_done"].append(dq["quest_id"])
                        st["streak_days"] = int(st.get("streak_days", 1)) + 1
                    if dq["cosmetic_reward"] not in st.setdefault("unlocked_cosmetics", []):
                        st["unlocked_cosmetics"].append(dq["cosmetic_reward"])
                    self._save(st)
                    return {"ok": True, "daily_quest": dq, "unlocked_cosmetics": st["unlocked_cosmetics"], "streak_days": st["streak_days"]}
                ch = next((c for c in spec["challenges"] if c["challenge_id"] == target_id), spec["challenges"][0])
                if ch["challenge_id"] not in st["completed_challenges"]:
                    st["completed_challenges"].append(ch["challenge_id"])
                    self._save(st)
                return {"ok": True, "challenge": ch, "completed_challenges": st["completed_challenges"]}
        return {"ok": False, "error": f"unsupported activity op '{op}' for {world_id}"}


_DEFAULT_STORE: CampaignRuntimeStore | None = None
_DEFAULT_STORE_LOCK = threading.Lock()


def get_default_campaign_store() -> CampaignRuntimeStore:
    global _DEFAULT_STORE
    if _DEFAULT_STORE is None:
        with _DEFAULT_STORE_LOCK:
            if _DEFAULT_STORE is None:
                _DEFAULT_STORE = CampaignRuntimeStore()
    return _DEFAULT_STORE


def handle_campaign_api(payload: dict[str, Any], store: CampaignRuntimeStore | None = None) -> dict[str, Any]:
    st = store or get_default_campaign_store()
    wid = str(payload.get("world_id") or payload.get("world") or "").strip()
    pid = str(payload.get("player_id") or "wayfarer").strip()
    act = str(payload.get("action") or "state").strip().lower()
    if act == "state":
        return st.get_state(wid, pid)
    if act == "discover_clue":
        return st.discover_clue(wid, pid, str(payload.get("clue_id") or ""))
    if act == "present_evidence":
        return st.present_evidence(wid, pid, str(payload.get("figure_id") or ""), str(payload.get("clue_id") or ""))
    if act == "preview_split":
        return st.preview_split(wid, pid)
    if act == "commit_split":
        return st.commit_split(wid, pid, str(payload.get("path") or ""))
    if act == "trigger_endgame":
        return st.trigger_endgame(wid, pid)
    if act == "boss_combat_step":
        return st.boss_combat_step(wid, pid, str(payload.get("boss_id") or ""), str(payload.get("move") or "light_combo"))
    if act == "signature_activity":
        return st.signature_activity(wid, pid, str(payload.get("op") or ""), str(payload.get("target_id") or ""), str(payload.get("weather") or ""))
    return {"ok": False, "error": f"unknown action: {act}"}


def run_self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}
    with tempfile.TemporaryDirectory() as td:
        st = CampaignRuntimeStore(Path(td) / "campaigns.sqlite3")
        try:
            # 1. Story RPGs: evidence alibi crack + wrong accusation -1 + irreversible split + endgame scar + escalating bosses
            for wid, clue_ok, fig_ok, fig_bad, sp_a, sp_b, boss_spec in (
                ("neon_harbor", "substation_meter_log", "fig_vance", "fig_kuro", "path_a_power_pier4", "path_b_helix_truce", ("boss_nh_korrath_overlord", "heavy_strike", "light_combo", 2.15)),
                ("sunken_catacombs", "mason_chisel_marks", "fig_vesper", "fig_ash_peddler", "path_a_quench_bell", "path_b_reignite_braziers", ("boss_sc_drowned_lich", "dodge", "light_combo", 2.15)),
                ("founders_campus", "cohort01_retention_ledger", "fig_maya", "fig_priya", "path_a_open_source_launch", "path_b_mega_round_tower", ("boss_fc_term_sheet_titan", "heavy_strike", "light_combo", 2.10)),
            ):
                d1 = handle_campaign_api({"world_id": wid, "player_id": "p1", "action": "discover_clue", "clue_id": clue_ok}, st)
                e1 = handle_campaign_api({"world_id": wid, "player_id": "p1", "action": "present_evidence", "figure_id": fig_ok, "clue_id": clue_ok}, st)
                eb = handle_campaign_api({"world_id": wid, "player_id": "p1", "action": "present_evidence", "figure_id": fig_bad, "clue_id": clue_ok}, st)
                s1 = handle_campaign_api({"world_id": wid, "player_id": "p1", "action": "commit_split", "path": sp_a}, st)
                s2 = handle_campaign_api({"world_id": wid, "player_id": "p1", "action": "commit_split", "path": sp_b}, st)
                eg = handle_campaign_api({"world_id": wid, "player_id": "p1", "action": "trigger_endgame"}, st)
                bid, cmv, rmv, cmult = boss_spec
                cb_c = handle_campaign_api({"world_id": wid, "player_id": "p1", "action": "boss_combat_step", "boss_id": bid, "move": cmv}, st)
                cb_r = handle_campaign_api({"world_id": wid, "player_id": "p1", "action": "boss_combat_step", "boss_id": bid, "move": rmv}, st)
                p2_state = handle_campaign_api({"world_id": wid, "player_id": "p2", "action": "state"}, st)
                checks[f"{wid}_full_rpg_loop_ok"] = bool(
                    d1["ok"] and e1["alibi_cracked"] and eb["wrong_accusation"] and eb["leverage_delta"] == -1
                    and s1["ok"] and (not s2["ok"]) and eg["preserved_split"] == sp_a
                    and cb_c["counter_bonus_triggered"] and cb_c["counter_mult"] == cmult and cb_r["resisted"]
                    and p2_state["state"]["committed_split"] == ""
                )

            # 2. Sunken Catacombs 3-step Dorn alibi crack
            d1 = handle_campaign_api({"world_id": "sunken_catacombs", "player_id": "px", "action": "discover_clue", "clue_id": "mason_chisel_marks"}, st)
            d2 = handle_campaign_api({"world_id": "sunken_catacombs", "player_id": "px", "action": "discover_clue", "clue_id": "beeswax_bell_seal"}, st)
            p1 = handle_campaign_api({"world_id": "sunken_catacombs", "player_id": "px", "action": "present_evidence", "figure_id": "fig_sexton_dorn", "clue_id": "beeswax_bell_seal"}, st)
            checks["sunken_catacombs_dorn_alibi_crack_ok"] = bool(d1["ok"] and d2["ok"] and p1.get("alibi_cracked") and p1["leverage_delta"] == 3 and p1["posture_shift"] == "fanatic_unmasked")

            # 3. Zen Sanctuary tactile craft (matcha + bell)
            m_ok = handle_campaign_api({"world_id": "zen_sanctuary", "player_id": "px2", "action": "signature_activity", "op": "brew_matcha", "target_id": "78", "weather": "slow_circle"}, st)
            m_bad = handle_campaign_api({"world_id": "zen_sanctuary", "player_id": "pz", "action": "signature_activity", "op": "brew_matcha", "target_id": "90", "weather": "slow_circle"}, st)
            b_ok = handle_campaign_api({"world_id": "zen_sanctuary", "player_id": "px3", "action": "signature_activity", "op": "strike_cloud_bell", "target_id": "soft_cedar"}, st)
            b_bad = handle_campaign_api({"world_id": "zen_sanctuary", "player_id": "pz2", "action": "signature_activity", "op": "strike_cloud_bell", "target_id": "full_force"}, st)
            checks["zen_sanctuary_tactile_craft_ok"] = bool(
                m_ok.get("perfect") and m_ok["harmony_gain"] == 35
                and (not m_bad.get("perfect")) and m_bad["harmony_gain"] == 5
                and b_ok.get("perfect") and b_ok["harmony_gain"] == 40
                and (not b_bad.get("perfect")) and b_bad["harmony_gain"] == 5
            )

            # 4. Sunset Speedway livery + freeroam + wet physics
            livery = handle_campaign_api({"world_id": "sunset_speedway", "player_id": "px4", "action": "signature_activity", "op": "customize_livery", "target_id": "solaris_gold_carbon"}, st)
            freeroam = handle_campaign_api({"world_id": "sunset_speedway", "player_id": "px4", "action": "signature_activity", "op": "coastal_freeroam_cruise"}, st)
            select_v = handle_campaign_api({"world_id": "sunset_speedway", "player_id": "px4", "action": "signature_activity", "op": "select_vehicle", "target_id": "apex_gt_coupe"}, st)
            set_w = handle_campaign_api({"world_id": "sunset_speedway", "player_id": "px4", "action": "signature_activity", "op": "set_weather", "weather": "coastal_squall"}, st)
            lap = handle_campaign_api({"world_id": "sunset_speedway", "player_id": "px4", "action": "signature_activity", "op": "record_lap", "target_id": "golden_dusk_gp"}, st)
            checks["sunset_speedway_freeroam_wet_physics_ok"] = bool(
                livery.get("ok") and freeroam.get("ok") and len(freeroam.get("landmarks_discovered", [])) == 3
                and select_v.get("ok") and set_w.get("ok") and lap.get("ok") and lap.get("lap_s", 0) >= 78.90
            )

            # 5. Chat Sandbox festival split + polyglot riddle
            pv = handle_campaign_api({"world_id": "chat_sandbox", "player_id": "px5", "action": "signature_activity", "op": "polyglot_clue_translate", "target_id": "sakura_lantern_riddle"}, st)
            split = handle_campaign_api({"world_id": "chat_sandbox", "player_id": "px5", "action": "signature_activity", "op": "festival_split", "target_id": "path_a_open_night_market"}, st)
            split2 = handle_campaign_api({"world_id": "chat_sandbox", "player_id": "px5", "action": "signature_activity", "op": "festival_split", "target_id": "path_b_intimate_sanctuary"}, st)
            checks["chat_sandbox_festival_split_polyglot_ok"] = bool(
                pv.get("ok") and "founders_teahouse_poem" in pv.get("keepsake_unlocked", "")
                and split.get("ok") and (not split2.get("ok")) and split2.get("irreversible_refused")
            )

            # 6. Original checks: Speedway rivalry
            sv = handle_campaign_api({"world_id": "sunset_speedway", "player_id": "p1", "action": "signature_activity", "op": "select_vehicle", "target_id": "wet_spec_proto"}, st)
            handle_campaign_api({"world_id": "sunset_speedway", "player_id": "p1", "action": "signature_activity", "op": "install_upgrade", "target_id": "ecu_twin_scroll"}, st)
            handle_campaign_api({"world_id": "sunset_speedway", "player_id": "p1", "action": "signature_activity", "op": "install_upgrade", "target_id": "semi_slick_wet"}, st)
            lap = handle_campaign_api({"world_id": "sunset_speedway", "player_id": "p1", "action": "signature_activity", "op": "record_lap", "target_id": "solaris_championship_finale"}, st)
            checks["sunset_speedway_rivalry_ok"] = bool(sv["ok"] and lap["ok"] and len(lap["rivals_beaten"]) == 3 and lap["best_lap_s"] <= 77.20 and lap["ai_aggression_tier"] == "adaptive_championship_duel")
            # 7. Zen Sanctuary rituals + Elo-scaled tabletop ladder + irreversible Cloud Bell split
            r1 = handle_campaign_api({"world_id": "zen_sanctuary", "player_id": "p1", "action": "signature_activity", "op": "ritual", "target_id": "cloud_bell_fifth_harmonic"}, st)
            r2 = handle_campaign_api({"world_id": "zen_sanctuary", "player_id": "p1", "action": "signature_activity", "op": "ritual", "target_id": "uji_matcha_ceremony"}, st)
            lad = handle_campaign_api({"world_id": "zen_sanctuary", "player_id": "p1", "action": "signature_activity", "op": "tabletop_ladder_match"}, st)
            zprev = handle_campaign_api({"world_id": "zen_sanctuary", "player_id": "p1", "action": "preview_split"}, st)
            zsp = handle_campaign_api({"world_id": "zen_sanctuary", "player_id": "p1", "action": "commit_split", "path": "path_a_preserve_crack"}, st)
            checks["zen_sanctuary_rituals_ok"] = bool(r1["ok"] and r2["ok"] and r2["harmony_score"] == 65 and lad["ok"] and lad["tabletop_elo"] == 1400 and zprev["ok"] and zsp["ok"])
            # 8. Chat Sandbox hospitality + daily quests + decorating + gifting + Elo tabletop ladder
            c1 = handle_campaign_api({"world_id": "chat_sandbox", "player_id": "p1", "action": "signature_activity", "op": "challenge", "target_id": "polyglot_8lang_toast"}, st)
            dq = handle_campaign_api({"world_id": "chat_sandbox", "player_id": "p1", "action": "signature_activity", "op": "daily_quest", "target_id": "daily_polyglot_greeting"}, st)
            dec = handle_campaign_api({"world_id": "chat_sandbox", "player_id": "p1", "action": "signature_activity", "op": "decorate_courtyard", "target_id": "summer_firefly_matsuri"}, st)
            gft = handle_campaign_api({"world_id": "chat_sandbox", "player_id": "p1", "action": "signature_activity", "op": "trade_gift", "target_id": "calligraphy_fan", "weather": "Aria"}, st)
            clad = handle_campaign_api({"world_id": "chat_sandbox", "player_id": "p1", "action": "signature_activity", "op": "tabletop_ladder_match"}, st)
            checks["chat_sandbox_hospitality_ok"] = bool(c1["ok"] and dq["ok"] and dec["ok"] and gft["ok"] and clad["ok"] and clad["tabletop_elo"] == 1400)
            # 9. Wave 6 checks: Speedway 2.45s squall + Drift Tiers, Neon Heist, Venture Diegetic Debate & Companion Quests, Chat 3-Riddle Mystery & Energy
            nh_h = handle_campaign_api({"world_id": "neon_harbor", "player_id": "p6", "action": "signature_activity", "op": "skybridge_hijack_heist"}, st)
            fc_cq = handle_campaign_api({"world_id": "founders_campus", "player_id": "p6", "action": "signature_activity", "op": "companion_quest", "target_id": "maya_chess_mentorship"}, st)
            fc_db = handle_campaign_api({"world_id": "founders_campus", "player_id": "p6", "action": "boss_combat_step", "boss_id": "boss_fc_pitch_skeptic", "move": "rebuttal_metrics"}, st)
            cs_r1 = handle_campaign_api({"world_id": "chat_sandbox", "player_id": "p6", "action": "signature_activity", "op": "polyglot_clue_translate", "target_id": "sakura_lantern_riddle"}, st)
            cs_r2 = handle_campaign_api({"world_id": "chat_sandbox", "player_id": "p6", "action": "signature_activity", "op": "polyglot_clue_translate", "target_id": "torii_dusk_riddle"}, st)
            cs_r3 = handle_campaign_api({"world_id": "chat_sandbox", "player_id": "p6", "action": "signature_activity", "op": "polyglot_clue_translate", "target_id": "barley_tea_riddle"}, st)
            cs_rest = handle_campaign_api({"world_id": "chat_sandbox", "player_id": "p6", "action": "signature_activity", "op": "tea_rest"}, st)
            checks["wave6_graduation_systems_ok"] = bool(
                nh_h.get("heist_ok") and fc_cq.get("unlocked_assist") == "blitz_composure_buff"
                and fc_db.get("diegetic_move_used") == "rebuttal_metrics" and fc_db.get("counter_bonus_triggered")
                and cs_r1.get("ok") and cs_r2.get("ok") and cs_r3.get("mystery_complete") and cs_rest.get("social_energy") == 100
                and lap.get("drift_tier") in ("SILVER", "GOLD", "APEX_PLATINUM") and s1.get("world_scar_cinematic")
            )
        finally:
            st.close()
    ok = all(checks.values())
    return {"schema": SCHEMA, "self_test_pass": ok, "WrongAcc": 0 if ok else 1, "checks": checks}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    print(json.dumps({"schema": SCHEMA, "worlds": list(CAMPAIGN_WORLD_SPECS.keys())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
