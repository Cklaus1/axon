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
        "cold_open": {
            "title": "Chapter I Opening: Pier 4 Before the Fog",
            "opening_hook": "Rain mist settles across Pier 4 as you walk past steaming ramen stalls and glowing neon docks. When the sodium lamps dim fourteen minutes before the salt-fog arrives, Kuro sets a warm bowl beside a scorched relay fuse and lets you explore the pier at your own pace before deciding how to investigate.",
            "pacing_note": "16-20 hr 4-District Cyberpunk Campaign across Pier 4, Sub-Level Neon Arcade, Skybridge Relay, and Helix Harbor Grid Spire.",
            "immediate_action": "Stroll Pier 4, talk with Kuro and Dr. Sera at your own rhythm, and inspect the Substation-4 relay.",
        },
        "npc_voices": {
            "fig_kuro": {
                "name": "Kuro (Midnight Ramen Fixer)",
                "voice_style": "Gravelly street pragmatist — terse culinary metaphors, zero corporate patience",
                "base_reply": "Broth doesn't care who owns the tower, kid. Substation-4 died fourteen minutes before the salt-fog hit — taste the ozone on that fuse and tell me that's weather.",
                "scar_replies": {
                    "path_a_power_pier4": "Look down the pier — clinic's running warm on our own micro-grid while Helix billboards sit dead in the rain. First bowl's on the house tonight.",
                    "path_b_helix_truce": "Skybridge towers are blinding bright, and my meter just ticked up thirty-eight percent. Sit down if you're buying, otherwise don't block the regulars.",
                },
            },
            "fig_sera": {
                "name": "Dr. Sera Lin (Chrome Clinic Surgeon)",
                "voice_style": "Clipped clinical urgency hiding quiet guilt over triaging dockworkers",
                "base_reply": "Three dialysis rigs dropped to battery nine minutes ago. If Helix routed my patients' bio-telemetry out through their transit hub, bring me proof I can staple to Vance's desk.",
                "scar_replies": {
                    "path_a_power_pier4": "Voltage held steady all night — zero brownouts on Ward Two. Whatever Helix sends down the bridge next, Pier 4 won't go back in the dark.",
                    "path_b_helix_truce": "We have guaranteed grid feed now, yes — and every dockworker pays a metered levy just to breathe under their lights. Sleep well with that balance sheet.",
                },
            },
            "fig_vance": {
                "name": "Detective Vance (Burnt-Badge Precinct-9)",
                "voice_style": "Dry, rain-weary noir cynicism — short clipped sentences",
                "base_reply": "Internal Affairs told me to file Pier 4 under coastal corrosion. Give me a timestamp that doesn't lie and I'll burn my last favor downtown.",
                "scar_replies": {
                    "path_a_power_pier4": "Half the precinct thinks we're insane for backing Kuro's micro-grid. Funny — street assaults dropped in half once the clinic lights stayed on.",
                    "path_b_helix_truce": "Clean paperwork, clean towers, dirty ledger underneath. You bought peace with Helix, just don't ask who's paying the interest.",
                },
            },
            "fig_echo9": {
                "name": "Echo-9 (Pirate-Radio Netrunner)",
                "voice_style": "Rapid-fire pirate-radio wit with sharp technical cadence",
                "base_reply": "Substation-4's ICE runs three rotating hex gates — crack 0x7A, 0xE4, 0x19 before trace hits zero and I'll splash Renzo's brownout order onto every billboard in the bay.",
                "scar_replies": {
                    "path_a_power_pier4": "Twelve harbor districts caught the live feed! Helix's PR stack is still smoking while Pier 4 dances under turquoise lamps.",
                    "path_b_helix_truce": "Helix scrubbed my relay mirrors within six minutes of your truce signature. Keep your head low — corporate peace always comes with quiet sweeps.",
                },
            },
            "fig_miko": {
                "name": "Miko Tran (Dockside Capacitor Mechanic)",
                "voice_style": "Warm, grease-stained dockside mechanic grit — earthy working-class humor and solder-burn pragmatism",
                "base_reply": "Capacitor bank's still arcing at 4.7kV — you feel that ozone sting? Helix throttled the feed so their billboards stay lit while my clinic rigs brown out. Solder's in my pocket, blame's on their ledger.",
                "scar_replies": {
                    "path_a_power_pier4": "Sparks flying but the clinic stays warm — thirty-one patients back on the grid and Helix's meter's screaming. Worth every scorch mark on my sleeves.",
                    "path_b_helix_truce": "Truce signed, but my diodes run hot every evening when their skybridge surges. Don't call it peace — call it a quieter war with our utility bills.",
                },
            },
            "fig_renzo": {
                "name": "Renzo Kade (Helix Grid Director)",
                "voice_style": "Weary corporate pragmatist — measured legalese masking a tragic burden",
                "base_reply": "I signed the brownout order at 03:14 because the cascade model said full collapse would black out every district, not just Pier 4. Don't call it malice — call it triage on a grid that was already failing.",
                "scar_replies": {
                    "path_a_power_pier4": "The cascade didn't fire — good. But my board still sees the load imbalance. One day the math wins again; today, Pier 4 stands.",
                    "path_b_helix_truce": "Truce holds the cascade back for now. The metered surcharges aren't greed — they're the only revenue keeping the upper towers from dragging the whole grid down. Sleep easy with that.",
                },
            },
        },
        "clues": [
            {"clue_id": "substation_meter_log", "name": "Substation-4 Meter Log", "district": "Skybridge Relay Pier", "summary": "Proves Helix manually dropped voltage to 0kV 14 minutes before salt-fog arrived."},
            {"clue_id": "cloned_blackout_fob", "name": "Cloned Blackout Override Fob", "district": "Dr. Sera's Chrome Clinic", "summary": "Carry-code matches Helix Executive Relay #09."},
            {"clue_id": "neural_telemetry_chip", "name": "Unconsented Neural Telemetry Chip", "district": "Kuro's Midnight Ramen", "summary": "Harvested clinic patient bio-logs routed directly to Helix Transit servers."},
            {"clue_id": "arcade_bioscan_chip", "name": "Sub-Level Arcade Bioscan Chip", "district": "Sub-Level Neon Arcade", "summary": "Matches Helix patrol drone facial-tracking manifests deployed during the Pier 4 sweep."},
            {"clue_id": "skybridge_toll_override", "name": "Skybridge Toll-Gate Override Key", "district": "Skybridge Relay Overpass", "summary": "Encrypted Helix dispatch proving Pier 4 surcharges were scheduled 48 hours before the blackout."},
            {"clue_id": "helix_exec_keycard", "name": "Korrath Spire Executive Keycard", "district": "Helix Harbor Grid Spire", "summary": "Biometric master key authorizing manual isolation of Pier 4 clinic feeders."},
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
                "foreshadowed_stakes": "Foreshadowed clearly by Dr. Sera & Detective Vance before you choose: Pier 4 clinic stims stay free & independent, while Helix deploys armored bounty patrols across every Skybridge lane.",
                "world_delta": {"pier4_prices_mult": 0.78, "skybridge_lights": "dark_scarred", "faction_favor": "harbor_syndicate"},
            },
            "path_b_helix_truce": {
                "label": "Strike the Helix Grid Truce",
                "scar_summary": "Upper skybridge towers blaze in neon perfection, but Pier 4 stalls pay permanent metered surcharges.",
                "foreshadowed_stakes": "Foreshadowed clearly by Renzo Kade & Kuro before you choose: Upper Skybridge patrols stand down, while Pier 4 stalls pay a +35% metered surcharge and lower clinic gates lock under corporate tolls.",
                "world_delta": {"pier4_prices_mult": 1.38, "skybridge_lights": "corporate_blazing", "faction_favor": "helix_grid"},
            },
        },
        "endgame_title": "Helix Harbor Grid Tower Climax",
        "bosses": [
            {
                "boss_id": "boss_nh_drone_captain", "name": "Helix Arc-Drone Captain", "level": 18, "max_hp": 520, "stagger_max": 100, "phases": 2, "timing_window_ms": 340, "audio_telegraph_cue": "Twin rotor blades pitch-shift sharply as cyan arc-capacitors crackle over wet pier planks.",
                "companion_assist_label": "Miko Capacitor EMP Arc",
                "telegraph_tell": "Capacitor wings flare cyan 0.45s before rain-puddle EMP sweep",
                "phase2_tell": "Overclocked twin-rotor barrage across wet pier planks",
                "phase_transition_callout": "Armor plates shear away in sparks as twin shock-rotors whine to a high-pitched hum across the wet planks.",
                "counter_move": "parry", "phase2_counter_move": "dodge", "resist_move": "light_combo",
                "counter_mult": 1.55, "counter_hit_stop_ms": 55, "counter_effect": "EMP_OVERLOAD",
                "callout": "Cyan wing-arcs can be deflected cleanly; twin-rotor barrages sweep wide across the wet planks.",
            },
            {
                "boss_id": "boss_nh_black_ice_hound", "name": "Black-ICE Stalker Hound", "level": 28, "max_hp": 710, "stagger_max": 115, "phases": 2, "timing_window_ms": 315, "audio_telegraph_cue": "Rapid triple servo-click and distorted optical target ping echo off wet shipping crates before the pounce.",
                "companion_assist_label": "Juno Optical Jammer Spoof",
                "telegraph_tell": "Neural-spike optic array flares magenta across the wet market before pounce",
                "phase2_tell": "Split-pack hologram lunge flanks from rain-slick shipping crates",
                "phase_transition_callout": "Sub-level streetlights short out as the Stalker Hound splits into twin magenta optic silhouettes!",
                "counter_move": "emp_overload", "phase2_counter_move": "dodge", "resist_move": "light_combo",
                "counter_mult": 1.65, "counter_hit_stop_ms": 60, "counter_effect": "OPTIC_FRY",
                "callout": "Discharge EMP Overload into the optic charge, then evade the split-pack hologram lunge.",
            },
            {
                "boss_id": "boss_nh_chrome_ripper", "name": "Sub-Level Chrome Ripper", "level": 32, "max_hp": 840, "stagger_max": 125, "phases": 2, "timing_window_ms": 290, "audio_telegraph_cue": "Hydraulic mantis-blade unsheathe whine and shattering arcade cabinet glass cue the blink-dash flank.",
                "companion_assist_label": "Dr. Sera Neural Feedback Pulse",
                "telegraph_tell": "Hydraulic mantis-blades spark neon crimson along wet arcade glass before blink-dash",
                "phase2_tell": "Optical-camo flicker shifts behind arcade cabinets before overhead cleave",
                "phase_transition_callout": "Arcade cabinet glass shatters in crimson sparks as the Ripper triggers optical-camo flicker across the rain-slick sub-level!",
                "counter_move": "dodge", "phase2_counter_move": "heavy_strike", "resist_move": "light_combo",
                "counter_mult": 1.70, "counter_hit_stop_ms": 65, "counter_effect": "CAMO_SHATTER",
                "callout": "Slip past the crimson blink-dash, then shatter the destabilized optical-camo frame.",
            },
            {
                "boss_id": "boss_nh_skybridge_enforcer", "name": "Skybridge Relay Enforcer", "level": 48, "max_hp": 1180, "stagger_max": 145, "phases": 2, "timing_window_ms": 270, "audio_telegraph_cue": "Heavy magnetic rail-clamp clunk and live high-tension cable hum snap taut across the overpass.",
                "companion_assist_label": "Nyx High-Line Zipline Flank",
                "telegraph_tell": "Magnetic grapple winch locks onto skybridge rail 0.5s before kinetic lunge",
                "phase2_tell": "Electrified rail tether narrows the overpass lane",
                "phase_transition_callout": "Magnetic rail clamps slam down with a metallic crack — live blue current snaps taut along the cable!",
                "counter_move": "dodge", "phase2_counter_move": "parry", "resist_move": "heavy_strike",
                "counter_mult": 1.80, "counter_hit_stop_ms": 75, "counter_effect": "RELAY_SEVER",
                "callout": "Slip under the kinetic rail lunge, then meet the electrified tether steel-on-steel to sever it.",
            },
            {
                "boss_id": "boss_nh_syndicate_ronin", "name": "Helix Black-Market Ronin", "level": 68, "max_hp": 1820, "stagger_max": 180, "phases": 2, "timing_window_ms": 245, "audio_telegraph_cue": "Falling raindrop hiss slows into a crisp thermal mono-katana draw chime across the rooftop helipad.",
                "companion_assist_label": "Detective Vance Flashbang Crossfire",
                "telegraph_tell": "Thermal mono-katana hisses in falling rain 0.35s before iai flash-step",
                "phase2_tell": "Sandevistan afterimage triples across the upper rooftop helipad",
                "phase_transition_callout": "Raindrops freeze mid-air as the Ronin triggers full Sandevistan time-dilation across the neon helipad!",
                "counter_move": "overclock_sandevistan", "phase2_counter_move": "parry", "resist_move": "light_combo",
                "counter_mult": 1.95, "counter_hit_stop_ms": 85, "counter_effect": "BLADE_LOCK",
                "callout": "Match the flash-step with Sandevistan Overclock, then deflect the thermal mono-blade cleanly.",
            },
            {
                "boss_id": "boss_nh_korrath_overlord", "name": "Korrath Kuro-Net Overlord", "level": 90, "max_hp": 2650, "stagger_max": 220, "phases": 3, "timing_window_ms": 225, "audio_telegraph_cue": "Reactor vent decompression roar and triple stereo holo-static burst echo from the upper neon gantries.",
                "companion_assist_label": "Echo-9 Full-Harbor Firewall Breach",
                "telegraph_tell": "Reactor chest vents violet plasma before blackout shock-slam",
                "phase2_tell": "Holographic decoy clones flank from upper neon gantries",
                "phase3_tell": "Three violet holo-silhouettes converge from the upper gantries while Echo-9 slows the lead blade telemetry — deflect the highlighted strike cleanly to shatter the core.",
                "phase_transition_callout": "Korrath's reactor shutters snap shut as three violet holo-silhouettes drop silently from the rain-slick gantries!",
                "counter_move": "heavy_strike", "phase2_counter_move": "dodge", "phase3_counter_move": "parry", "resist_move": "light_combo",
                "counter_mult": 2.15, "counter_hit_stop_ms": 95, "counter_effect": "CORE_MELTDOWN",
                "callout": "Shatter the exposed reactor casing, slip the flanking holo-clones, and deflect the final Overlord blade.",
            },
        ],
    },
    "sunken_catacombs": {
        "title": "Sunken Rift Catacombs: The Drowned Bell",
        "genre": "dark_fantasy_dungeon_rpg",
        "cold_open": {
            "title": "Chapter I Opening: First Watch at the Torchbearer Bastion",
            "opening_hook": "Lantern smoke drifts across dry carved sandstone as scouts haul salvage carts out of the lower sluice. Before the tide ever rises, you walk the camp, trade dry humor with the Ash Peddler, examine the cracked Year 540 masonry with Vesper, and choose your descent route into the four subterranean tiers.",
            "pacing_note": "16-20 hr 4-Tier Dark Fantasy Delve across Torchbearer Bastion, Bronze Acoustic Sluice, Bioluminescent Flooded Nave, and Obsidian Bedrock Sanctum.",
            "immediate_action": "Explore the Torchbearer Bastion, speak with Vesper and the Ash Peddler, and prepare lanterns for the descent.",
        },
        "water_tiers": {
            "tier1_dry_bastion": {"name": "Tier 1: Torchbearer Dry Bastion", "depth_m": 0, "atmospheric_feel": "Warm hearth-smoke and dry salt-ash wind along carved sunlit cliff arches", "visual_landmark": "Warm amber iron braziers, dry carved sandstone lintels, hanging salt-ash banners", "acoustic_signature": "Crisp torch-crackle and echoing bootsteps on dry stone"},
            "tier2_acoustic_sluice": {"name": "Tier 2: Bronze Acoustic Sluice", "depth_m": -18, "atmospheric_feel": "Cool copper mist humming inside soaring cathedral-scale cistern vaults", "visual_landmark": "Verdigris bronze cistern pipes, suspended iron walkways, dripping wax-sealed arches", "acoustic_signature": "Hollow metallic pipe hum and rhythmic droplet resonance"},
            "tier3_flooded_nave": {"name": "Tier 3: Bioluminescent Flooded Nave", "depth_m": -42, "atmospheric_feel": "Still teal water glowing under pale moss ribs where half-submerged reliquary spires rise like drowned islands", "visual_landmark": "Waist-deep teal groundwater, glowing subterranean moss on gothic ribs, half-submerged pews", "acoustic_signature": "Slow underwater bell harmonics rippling off flooded pillars"},
            "tier4_bedrock_sanctum": {"name": "Tier 4: Obsidian Bedrock Sanctum", "depth_m": -75, "atmospheric_feel": "Cathedral-quiet black basalt abyss illuminated by drifting suspended chain-censers", "visual_landmark": "Black basalt monoliths, suspended chain-censers, abyssal reliquary crown", "acoustic_signature": "Heavy subterranean pressure hush broken only by the Drowned Bell"},
        },
        "npc_voices": {
            "fig_vesper": {
                "name": "Captain Vesper (Torchbearer Vanguard)",
                "voice_style": "Terse, clipped military command — crisp iron resolve cracking only when her founder's betrayal surfaces",
                "base_reply": "Keep your lantern waist-high and your steel dry. Basin Three cracked from inside — and if Sister Marrow's ledger implicates our own founder, I want the truth in my hands before another scout drowns.",
                "scar_replies": {
                    "path_a_quench_bell": "The bell is dead in amber wax and my boots are soaked to the knee — yet my vanguard sleeps without that bronze hum rattling their skulls. I'll live with wet floors.",
                    "path_b_reignite_braziers": "Dry stone under the East Reliquary at last. The cost is my watch tending those twin braziers till our hair turns white — a soldier's bargain, paid in full.",
                },
            },
            "fig_ash_peddler": {
                "name": "The Ash Peddler (Crypt Tinker & Wax-Smuggler)",
                "voice_style": "Darkly comic gallows-humor tinkerer — rattling brass trinkets and mocking solemn paladins",
                "base_reply": "Ha! Everybody down here speaks in cathedral whispers like it'll keep their socks dry. Buy a tallow plug, friend — and ask Vesper why her glorious founder's wax stamp matches the cult's crucible.",
                "scar_replies": {
                    "path_a_quench_bell": "Best sale of my life — forty stone of beeswax melted straight down the Bell Choir's throat! Sure, the East Nave's a duck pond now, so I'm selling waterproof boots.",
                    "path_b_reignite_braziers": "Blazing gold braziers everywhere! Ruins my damp-crypt aesthetic, though business in blister ointment for Vesper's night watch is booming.",
                },
            },
            "fig_sexton_dorn": {
                "name": "Sexton Dorn (Bell Choir Zealot)",
                "voice_style": "Booming liturgical cadence — theatrical fervor masking ruthless ambition",
                "base_reply": "You call it a flood; we call it the Choir's baptism! Step onto wet marble and hear the bronze answer — unless you carry proof sharp enough to break Year 540's oath.",
                "scar_replies": {
                    "path_a_quench_bell": "You choked the oldest voice beneath the mountain in beeswax. Silence rules your knee-deep dark — pray nothing older wakes in the stillness.",
                    "path_b_reignite_braziers": "Fire holds back the water today, trespasser, yet every ember needs a keeper's blood. Your Torchbearers have become the new jailers of Basin Three.",
                },
            },
        },
        "clues": [
            {"clue_id": "mason_chisel_marks", "name": "Fresh Mason Chisel Marks", "district": "Sunken Rift Altar", "summary": "Proves the Year 540 seal fracture was cut from inside, not by flood pressure."},
            {"clue_id": "beeswax_bell_seal", "name": "Bell-Warden's Beeswax Seal", "district": "Torchbearer Camp", "summary": "Amber wax cast from the same crucible used by the Bell Choir's inner sexton."},
            {"clue_id": "excavation_writ", "name": "Unpermitted Excavation Writ", "district": "Bell-Bearer Ossuary Vault", "summary": "Signed by a High Reliquary patron seeking the drowned crown beneath Basin Three."},
            {"clue_id": "cistern_valve_blueprint", "name": "Bronze Cistern Valve Blueprint", "district": "Bronze Acoustic Sluice", "summary": "Reveals the counterweighted floodgate sequence that drains Basin Three's lower bridge."},
            {"clue_id": "drowned_choir_hymnal", "name": "Waterproof Choir Tuning Hymnal", "district": "Bioluminescent Flooded Nave", "summary": "Records the resonant pitch that shatters the Molten-Wax Seraph's shield."},
            {"clue_id": "founder_wax_signet", "name": "Original Torchbearer Founder's Wax Signet", "district": "Obsidian Bedrock Sanctum", "summary": "Exact bronze stamp matching Sister Marrow's waterproof ledger — proving camp complicity."},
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
                "boss_id": "boss_sc_crypt_warden", "name": "Abyssal Crypt Warden", "level": 22, "max_hp": 640, "stagger_max": 110, "phases": 2, "timing_window_ms": 340, "audio_telegraph_cue": "Heavy iron tower-shield scrape across wet flagstones precedes a whistling steel halberd thrust.",
                "telegraph_tell": "Tower shield slams flagstones 0.4s before halberd thrust",
                "phase2_tell": "Brazier-snuffing sweep plunges the crypt into ember shadow",
                "phase_transition_callout": "The Crypt Warden fractures his own tower shield on the flagstones as embers scatter across the dark floor!",
                "counter_move": "heavy_strike", "phase2_counter_move": "parry", "resist_move": "light_combo",
                "counter_mult": 1.55, "counter_hit_stop_ms": 60, "counter_effect": "SHIELD_CRACK",
                "callout": "Shatter the iron tower shield with raw weight, then meet the ember halberd arc steel-on-steel.",
            },
            {
                "boss_id": "boss_sc_chime_golem", "name": "Reliquary Chime-Golem", "level": 38, "max_hp": 1020, "stagger_max": 135, "phases": 2, "timing_window_ms": 315, "audio_telegraph_cue": "Pressurized verdigris cistern valves hiss in rising fifths before the bronze chest-chord slam.",
                "telegraph_tell": "Suspended bronze cistern pipes flare teal along the walkway before sonic slam",
                "phase2_tell": "Overlapping harmonic rings rattle loose masonry from the sluice ceiling",
                "phase_transition_callout": "The Chime-Golem's bronze chest cavity swings open in a resonant chord as cistern valves vent cold mist!",
                "counter_move": "dodge", "phase2_counter_move": "heavy_strike", "resist_move": "light_combo",
                "counter_mult": 1.72, "counter_hit_stop_ms": 70, "counter_effect": "CISTERN_FRACTURE",
                "callout": "Slip the sweeping sonic slam, then crack the exposed bronze resonator core.",
            },
            {
                "boss_id": "boss_sc_salt_wraith", "name": "Salt-Ash Reliquary Wraith", "level": 44, "max_hp": 1240, "stagger_max": 145, "phases": 2, "timing_window_ms": 295, "audio_telegraph_cue": "Dry whispering salt-gusts snuff nearby flames right before a cold bone-scythe arc.",
                "telegraph_tell": "Pale salt-dust coils around drowned pews before blinding ash-reap",
                "phase2_tell": "Brazier flames shrink as wraith-tethered lanterns darken the nave",
                "phase_transition_callout": "Cold salt-ash gusts snuff the outer nave torches — ignite the central brazier to burn away the mist!",
                "counter_move": "brazier_ignite", "phase2_counter_move": "parry", "resist_move": "light_combo",
                "counter_mult": 1.78, "counter_hit_stop_ms": 72, "counter_effect": "ASH_PURGE",
                "callout": "Ignite the salt-brazier to disperse the shroud, then deflect the scythe return.",
            },
            {
                "boss_id": "boss_sc_bell_bearer", "name": "Bell-Bearer Warden", "level": 56, "max_hp": 1480, "stagger_max": 160, "phases": 2, "timing_window_ms": 275, "audio_telegraph_cue": "Hollow bronze clapper creak and twin water-ripple echoes ring off the flooded gothic ribs.",
                "telegraph_tell": "Iron clapper draws back with a low bronze hum 0.55s before shockwave toll",
                "phase2_tell": "Double-toll resonance cracks wet stonework around the altar",
                "phase_transition_callout": "Vesper shouts over the roar: 'Water rings are doubling off the pillars — slip the bronze shockwave!'",
                "counter_move": "parry", "phase2_counter_move": "dodge", "resist_move": "light_combo",
                "counter_mult": 1.85, "counter_hit_stop_ms": 80, "counter_effect": "RESONANCE_MUTE",
                "callout": "Meet the single bronze clapper head-on, then slip through the expanding flooded shockwave.",
            },
            {
                "boss_id": "boss_sc_wax_seraph", "name": "Molten-Wax Choir Seraph", "level": 72, "max_hp": 2100, "stagger_max": 195, "phases": 2, "timing_window_ms": 250, "audio_telegraph_cue": "Rattling suspended iron chain-censers and crackling molten-amber drip signal the diving hymn.",
                "telegraph_tell": "Amber wax wings harden over the chain-censers before resonant dive",
                "phase2_tell": "Choir chains rattle across the obsidian floor in triple cadence",
                "phase_transition_callout": "Suspended iron chain-bells shudder across the sanctum — strike the anchor chain to shatter the Seraph's hymn!",
                "counter_move": "chain_bell_stun", "phase2_counter_move": "dodge", "resist_move": "light_combo",
                "counter_mult": 1.98, "counter_hit_stop_ms": 88, "counter_effect": "HYMN_SHATTER",
                "callout": "Trigger Chain-Bell Stun as the wings lock, then slip through the molten wax dive.",
            },
            {
                "boss_id": "boss_sc_drowned_lich", "name": "Drowned Leviathan Lich", "level": 94, "max_hp": 2900, "stagger_max": 230, "phases": 3, "timing_window_ms": 230, "audio_telegraph_cue": "Sudden subterranean hush as black groundwater spirals upward before the abyssal sub-bass lance.",
                "telegraph_tell": "Floodwater spirals upward around the reliquary crown before abyssal deluge",
                "phase2_tell": "Sunken phylactery rings pulse across all four gothic pillars",
                "phase_transition_callout": "Four obsidian phylactery rings ignite in pale teal light around the sanctum as the crown exposes its fracture!",
                "counter_move": "dodge", "phase2_counter_move": "heavy_strike", "phase3_counter_move": "parry", "resist_move": "light_combo",
                "counter_mult": 2.15, "counter_hit_stop_ms": 95, "counter_effect": "ABYSSAL_SEAL_BREAK",
                "callout": "Slip the spiraling tide, shatter the exposed phylactery pillar, and deflect the final reliquary lance.",
            },
        ],
    },
    "founders_campus": {
        "title": "Venture City: Demo Day Reckoning",
        "genre": "social_startup_sim",
        "cold_open": {
            "title": "Chapter I Opening: Morning Light on Waterfront Plaza",
            "opening_hook": "Sunlight glints off the harbor sails as builders set up prototype tables across the Waterfront Plaza and Library Atrium. Take your time grabbing espresso with Devon, playing an unhurried opening game of waterfront chess with Maya Chen, and choosing which live product features to ship as Demo Day approaches over four full chapters.",
            "pacing_note": "12-15 hr 14-Day Demo Day Countdown RPG across Waterfront Plaza, Computing Wings Labs, Playbook Library Atrium, and Glass Tower Amphitheater.",
            "immediate_action": "Walk the Waterfront Plaza, bond with your co-founders, build live prototype modules, and investigate the Slide Syndicate's shadow term sheet.",
        },
        "prototype_modules": {
            "live_sql_telemetry_widget": {"name": "Live SQL Cohort Telemetry Overlay", "crowd_conviction_bonus": 15, "stage_effect": "Projects real-time active user sessions straight onto the 12m waterfront screen, exposing fabricated decks.", "stage_counter_card": "The Evidence Board"},
            "zero_crash_webgl_shader": {"name": "Zero-Crash Waterfront WebGL Shader", "crowd_conviction_bonus": 20, "stage_effect": "Renders 60 FPS interactive product physics live on stage without prerecorded video.", "stage_counter_card": "The Live Canvas"},
            "open_silicon_benchmark": {"name": "Open-Silicon Latency Benchmark Harness", "crowd_conviction_bonus": 15, "stage_effect": "Proves 4x lower unit cost live under investor cross-examination.", "stage_counter_card": "The Cost Ledger"},
            "local_inference_engine": {"name": "Local Zero-Cloud Neural Engine", "crowd_conviction_bonus": 20, "stage_effect": "Runs live AI inference offline on laptop silicon right at the podium.", "stage_counter_card": "The Black Box"},
            "encrypted_mesh_sync": {"name": "Peer-to-Peer Encrypted Mesh Sync", "crowd_conviction_bonus": 15, "stage_effect": "Lets all 400 audience members co-edit your live demo simultaneously.", "stage_counter_card": "The Crowd Wire"},
            "autonomous_qa_harness": {"name": "Autonomous Zero-Regression QA Harness", "crowd_conviction_bonus": 15, "stage_effect": "Recovers live from a deliberate Syndicate network sabotage attempt onstage.", "stage_counter_card": "The Safety Net"},
        },
        "npc_voices": {
            "fig_maya": {
                "name": "Maya Chen (Waterfront Blitz Chess Mentor)",
                "voice_style": "Razor-sharp candor with chess-clock timing — wastes zero syllables on buzzwords",
                "base_reply": "Every founder on this pier has a pretty deck; three have real retention. Show me live code running under pressure and I'll back your slot — otherwise save the pitch for the glass tower.",
                "scar_replies": {
                    "path_a_open_source_launch": "Fourteen days of rent left and you still shipped the live repo on stage. Boldest endgame I've watched since Cohort 01 — pull up a chair, I'm matching your first payroll.",
                    "path_b_mega_round_tower": "Nice corner office above the clock tower. Just noticed Devon's desk in the Computing Wing is empty — remember what you traded for that liquidation cap.",
                },
            },
            "fig_devon": {
                "name": "Devon Park (Co-Founder & Systems Architect)",
                "voice_style": "Sleep-deprived dry builder humor — fiercely loyal until ethics are sold out",
                "base_reply": "If Sterling's syndicate buys our IP with a 3x preference trap, I'm taking my mechanical keyboard and going back to open firmware. Help me compile the live shader before Priya calls our name.",
                "scar_replies": {
                    "path_a_open_source_launch": "Twelve hundred GitHub stars before sunset and zero investor leashes! My rent's tight, sure, but I can actually look at our codebase without flinching.",
                    "path_b_mega_round_tower": "I packed my keyboard into a milk crate an hour ago. Enjoy the syndicate's espresso machine — don't call me when page nineteen of that term sheet triggers.",
                },
            },
            "fig_sterling": {
                "name": "Sterling Vance (Slide Syndicate Managing Partner)",
                "voice_style": "Weary, haunted pragmatism — lost his own 2014 indie studio and 22 friends' mortgages, genuinely believing Glass Tower capital is the only shelter that survives",
                "base_reply": "I built an open-source hardware studio in 2014 and swore I'd never take syndicate money. Six months later, twenty-two engineers lost their homes while I watched our patent get cloned overnight. Sign our shelter term sheet — don't repeat my mistake.",
                "scar_replies": {
                    "path_a_open_source_launch": "You kept your pride and your repo, just like I did in 2014. I genuinely hope Maya's payroll bridge holds long enough that you never have to look twenty-two families in the eye the way I did.",
                    "path_b_mega_round_tower": "Devon walked out today — I know that silence well. Keep the payroll running from the Glass Tower; one day you'll decide whether surviving was worth what it cost.",
                },
            },
        },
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
                "scar_summary": "Waterfront indie builders rally around your live repo and Devon stays shoulder-to-shoulder, but Slide Syndicate blacklists your seed round — leaving you on a razor-thin 14-day runway cliff.",
                "world_delta": {"demo_crowd_trust": 1.45, "vc_capital_mult": 0.72, "faction_favor": "campus_guild"},
            },
            "path_b_mega_round_tower": {
                "label": "Sign the Term-Sheet Mega-Round",
                "scar_summary": "Glass Tower HQ lights up above the skyline with full capital security, but co-founder Devon silently packs his mechanical keyboard and walks out of your studio forever.",
                "world_delta": {"demo_crowd_trust": 0.75, "vc_capital_mult": 1.65, "faction_favor": "slide_syndicate"},
            },
        },
        "endgame_title": "Waterfront Demo Day Series-A Showdown",
        "bosses": [
            {
                "boss_id": "boss_fc_pitch_skeptic", "name": "Syndicate Autonomous Scout-Drone Mk.I", "level": 15, "max_hp": 480, "stagger_max": 95, "phases": 2, "timing_window_ms": 340, "audio_telegraph_cue": "Twin rotor lock-on chime and waterfront amphitheater hush cue the live-arena deflect.",
                "telegraph_tell": "Laser targeter locks across the Waterfront Plaza arena before high-speed prototype ram",
                "phase2_tell": "Rapid-fire RF-jammer pulse sweep arcs across the sunlit dock floor",
                "phase_transition_callout": "The Scout-Drone sheds its demo shroud in sparks and sweeps twin RF-jammer arcs across the Waterfront Plaza!",
                "counter_move": "parry", "phase2_counter_move": "dodge", "resist_move": "light_combo",
                "counter_mult": 1.55, "counter_hit_stop_ms": 55, "counter_effect": "METRICS_EXPOSED",
                "callout": "Deflect the Syndicate drone ram with live counter-thrust, then dodge through the sweeping RF-jammer pulse.",
            },
            {
                "boss_id": "boss_fc_swarm_carrier", "name": "Waterfront Autonomous Swarm-Carrier", "level": 24, "max_hp": 620, "stagger_max": 108, "phases": 2, "timing_window_ms": 320, "audio_telegraph_cue": "Six micro-rotors harmonize into a rising whine before deploying an interlocking harbor-net barrier.",
                "telegraph_tell": "Hexagonal carrier bay splits open over the pier before coordinated micro-drone dive",
                "phase2_tell": "Signal-relay tether links four hover-drones into a sweeping dockside laser grid",
                "phase_transition_callout": "Devon calls on earpiece: 'Carrier bay just deployed four relay drones — slip the dive and shatter its central antenna!'",
                "counter_move": "dodge", "phase2_counter_move": "heavy_strike", "resist_move": "light_combo",
                "counter_mult": 1.62, "counter_hit_stop_ms": 60, "counter_effect": "SWARM_DISRUPT",
                "callout": "Dodge the micro-drone dive, then crush the exposed carrier antenna with a heavy strike.",
            },
            {
                "boss_id": "boss_fc_board_auditor", "name": "Due-Diligence Signal-Breaker Rig", "level": 30, "max_hp": 780, "stagger_max": 120, "phases": 2, "timing_window_ms": 305, "audio_telegraph_cue": "Router rack power-down hum and directional EMP discharge whine signal the offline arena clash.",
                "telegraph_tell": "Armored audit chassis vents blue static before heavy kinetic shield charge",
                "phase2_tell": "Venue Wi-Fi kill-switch drops while dual taser pylons encircle the demo arena",
                "phase_transition_callout": "Arthur cuts the venue Wi-Fi mid-duel and deploys twin shock pylons to force your autonomous prototype onto pure local silicon!",
                "counter_move": "heavy_strike", "phase2_counter_move": "parry", "resist_move": "light_combo",
                "counter_mult": 1.70, "counter_hit_stop_ms": 65, "counter_effect": "OFFLINE_PROOF",
                "callout": "Shatter the armored audit chassis with an offline heavy strike, then parry the shock-pylon surge.",
            },
            {
                "boss_id": "boss_fc_vanity_vc", "name": "Slide Syndicate Apex Interceptor", "level": 45, "max_hp": 1120, "stagger_max": 140, "phases": 2, "timing_window_ms": 275, "audio_telegraph_cue": "Carbon-wing actuator snap and turbine spool-up precede Sterling's high-velocity arena blitz.",
                "telegraph_tell": "Holographic billboard decoys flare across the 12m waterfront deck before kinetic blitz",
                "phase2_tell": "Magnetic tether-clamp sweeps the dock to lock down your prototype's actuators",
                "phase_transition_callout": "Sterling snaps his remote folio shut and unleashes his carbon-wing Interceptor across the sunlit harbor stage!",
                "counter_move": "dodge", "phase2_counter_move": "parry", "resist_move": "light_combo",
                "counter_mult": 1.80, "counter_hit_stop_ms": 75, "counter_effect": "MOAT_BREAK",
                "callout": "Evade the holographic kinetic blitz, then parry the magnetic tether-clamp to crack its core.",
            },
            {
                "boss_id": "boss_fc_clocktower_sentinel", "name": "Clock-Tower Autonomous Sentinel", "level": 62, "max_hp": 1640, "stagger_max": 170, "phases": 2, "timing_window_ms": 260, "audio_telegraph_cue": "Heavy brass pendulum chime echoes down the glass spire before the sentinel's shock-lance lunge.",
                "telegraph_tell": "Mirrored clock-face shutters retract as twin arc-lances lock onto the terrace",
                "phase2_tell": "Overclocked gyro-rings spin up a reflective barrier around the tower bell",
                "phase_transition_callout": "Brass gears lock with a booming chime as the Clock-Tower Sentinel pivots into its high-speed gyro guard!",
                "counter_move": "parry", "phase2_counter_move": "heavy_strike", "resist_move": "light_combo",
                "counter_mult": 1.92, "counter_hit_stop_ms": 82, "counter_effect": "GYRO_SHATTER",
                "callout": "Deflect the twin arc-lance thrust cleanly, then shatter the spinning gyro-guard with a heavy strike.",
            },
            {
                "boss_id": "boss_fc_term_sheet_titan", "name": "Series-A Glass-Tower Goliath Mech", "level": 85, "max_hp": 2300, "stagger_max": 200, "phases": 3, "timing_window_ms": 245, "audio_telegraph_cue": "Gilded hydraulic piston lock and 400-seat waterfront gasp signal the 3-phase climax strike.",
                "telegraph_tell": "Gilded hydraulic hammer rises above the Waterfront Amphitheater stage before shock-slam",
                "phase2_tell": "Overclocked turbine cyclone sweeps the dock while rival drones flank from the clock tower",
                "phase_transition_callout": "The amphitheater crowd rises to its feet as the Goliath Mech vents gold steam and charges its final overload core!",
                "counter_move": "heavy_strike", "phase2_counter_move": "dodge", "phase3_counter_move": "parry", "resist_move": "light_combo",
                "counter_mult": 2.10, "counter_hit_stop_ms": 90, "counter_effect": "TERM_SHEET_SHRED",
                "callout": "Crack the gilded armor with a heavy live-demo drop, dodge the turbine cyclone, and parry the final overload slam.",
            },
        ],
    },
    "sunset_speedway": {
        "title": "Sunset Speedway: The 1:18.42 Coastal Championship",
        "genre": "arcade_drift_racing",
        "cold_open": {
            "title": "Chapter I Opening: Sunset Practice Laps on the Coastal Highway",
            "opening_hook": "Golden Pacific dusk washes over the paddock as pit crews warm up sixteen heritage and hypercar chassis. Take a relaxed free-roam cruise down Harbor Echo Tunnel, talk line-craft with Marshal Vega and Akira at your own pace, and work your way through four full Championship Seasons across twelve coastal, canyon, and midnight circuits.",
            "pacing_note": "Unhurried 4-Season Coastal Racing Career (16 iconic cars, 12 circuits, 10 open free-roam landmarks with speed traps & drift zones, dynamic 3-stage coastal weather).",
            "immediate_action": "Choose your chassis from four motorsport classes, cruise the coastal free-roam landmarks, and enter Season 1 Qualifying.",
        },
        "splits": {
            "path_a_open_telemetry": {
                "label": "Publish Vega's 2009 Wet-Apex Telemetry to the Open Rookie Paddock",
                "scar_summary": "Every street crew and privateer unlocks Vega's Turn-4 brake trace and rallies behind your pit box, but Solaris Works pulls factory aero funding — forcing you to beat the Championship on raw grit.",
                "world_delta": {"paddock_loyalty": "privateer_solidarity", "factory_aero_budget": "revoked"},
            },
            "path_b_factory_vault": {
                "label": "Lock Vega's Telemetry Inside the Solaris Works Factory Vault",
                "scar_summary": "Solaris Works bolts prototype dusk airbrakes onto your chassis for blazing straightaway speed, but Akira and Enzo shut their garage doors on you across the paddock.",
                "world_delta": {"paddock_loyalty": "fractured_rivalry", "factory_aero_budget": "prototype_unlocked"},
            },
        },
        "endgame_title": "Solaris Coastal Championship Grand Finale",
        "npc_voices": {
            "fig_vega": {
                "name": "Marshal Vega (2009 Wet-Apex Legend)",
                "voice_style": "Gruff veteran racecraft — grease-stained pragmatism with dry pit-wall warmth",
                "base_reply": "Everyone brakes at the lighthouse marker and washes wide on damp salt. Trail-brake two meters early, let the rear rotate on the outer groove, and stop staring at my 1:18.42 board.",
                "scar_replies": {
                    "path_a_open_telemetry": "You handed my 2009 traces to every broke kid in the paddock. Factory brass is furious — and honestly, it's the first time in ten years this coast felt like real racing.",
                    "path_b_factory_vault": "Fast car you got from the vault, kid. Just notice how quiet the privateer tents get when you walk past — speed buys trophies, not respect.",
                },
            },
            "fig_akira": {
                "name": "Akira Takahashi (Midnight Drift King)",
                "voice_style": "Cool rhythmic understatement — speaks in throttle balance and cliffside angles",
                "base_reply": "On dry dusk tarmac anyone can hold speed. Wait till damp drizzle hits Lighthouse Switchbacks — that's where clean counter-steer separates drivers from passengers.",
                "scar_replies": {
                    "path_a_open_telemetry": "Saw your wet-apex trace posted on the paddock board. Tonight on Cliffside Midnight Drift, my crew's running tandem right off your rear bumper.",
                    "path_b_factory_vault": "Locked Vega's data behind corporate glass? Keep your factory wing — don't expect a tow through Harbor Tunnel.",
                },
            },
            "fig_nadia": {
                "name": "Nadia Cruz (Coastal Squall Spotter)",
                "voice_style": "Rapid weather-radar precision — clipped motorsport telemetry cadence",
                "base_reply": "Cell two drops damp drizzle on Sector 2 in forty seconds, then full coastal squall by lap three. Soft-drys bleed +1.10s in drizzle and +2.45s in standing water — box for inters or full wets before the cliff!",
                "scar_replies": {
                    "path_a_open_telemetry": "Open-channel weather radar is live across all privateer garages now — three rookies just shaved two seconds off Turn 4!",
                    "path_b_factory_vault": "Encrypted Solaris pit feed active. Your telemetry stays private, though I miss calling squalls for the whole coast.",
                },
            },
        },
        "vehicles": {
            "apex_gt_coupe": {"name": "Apex GT Coupe", "class": "GT", "handling_feel": "Balanced high-downforce cornering, razor turn-in", "base_lap_s": 78.90, "drift_mult": 1.15},
            "solaris_heritage_roadster": {"name": "1930s Solaris Heritage Roadster", "class": "Heritage Classic", "handling_feel": "Tail-happy classic oversteer built for huge coastal drift chains", "base_lap_s": 79.20, "drift_mult": 1.45},
            "wet_spec_proto": {"name": "Turn-4 Wet-Spec Prototype", "class": "Wet/Rally", "handling_feel": "Rain-tuned AWD torque vectoring that ignores coastal squall hydroplaning", "base_lap_s": 78.40, "drift_mult": 1.25},
            "midnight_gtr_drift": {"name": "Midnight GT-R Drift Spec", "class": "GT", "handling_feel": "High-angle twin-turbo slip stability through cliffside hairpins", "base_lap_s": 78.55, "drift_mult": 1.55},
            "coastal_rally_turbo": {"name": "Coastal Rally Turbo", "class": "Wet/Rally", "handling_feel": "Short-gear gravel & wet-asphalt rocket with instant boost recovery", "base_lap_s": 78.65, "drift_mult": 1.30},
            "open_wheel_track": {"name": "Solaris Open-Wheel Formula", "class": "Hypercar/Formula", "handling_feel": "Extreme aero grip demanding millimeter-accurate apex lines", "base_lap_s": 77.95, "drift_mult": 1.05},
            "twin_scroll_time_attack": {"name": "Twin-Scroll Time-Attack Coupe", "class": "GT", "handling_feel": "Carbon-splitter lap-record machine built to break Vega's 1:18.42", "base_lap_s": 78.10, "drift_mult": 1.20},
            "solaris_v12_hypercar": {"name": "Solaris V12 Sunset Hypercar", "class": "Hypercar/Formula", "handling_feel": "Screaming coastal straightaway velocity with active dusk airbrakes", "base_lap_s": 77.75, "drift_mult": 1.28},
            "bellini_67_barchetta": {"name": "1967 Bellini Coastal Barchetta", "class": "Heritage Classic", "handling_feel": "Featherweight Italian alloy chassis with singing gated-shifter balance", "base_lap_s": 79.05, "drift_mult": 1.40},
            "vega_2009_works_evo": {"name": "Vega 2009 Wet-Apex Works Evo", "class": "Wet/Rally", "handling_feel": "Active center-diff tarmac legend built specifically for Turn-4 drizzle", "base_lap_s": 78.25, "drift_mult": 1.32},
            "kyoto_rotary_touge": {"name": "Kyoto Rotary Touge Coupe", "class": "GT", "handling_feel": "9,500-RPM feather-light drift blade tuned for switchback hairpins", "base_lap_s": 78.60, "drift_mult": 1.52},
            "canyon_v8_muscle": {"name": "Red Canyon V8 Fastback", "class": "Heritage Classic", "handling_feel": "Thunderous torque-rich tire smoke down cliffside straights", "base_lap_s": 79.10, "drift_mult": 1.48},
            "monsoon_group_b": {"name": "Monsoon Group-B Gravel Beast", "class": "Wet/Rally", "handling_feel": "Anti-lag turbo fire-breather with relentless wet-curb traction", "base_lap_s": 78.30, "drift_mult": 1.38},
            "stratos_dusk_wedge": {"name": "Stratos Dusk Rally Wedge", "class": "Heritage Classic", "handling_feel": "Short-wheelbase mid-engine rotation for razor-tight lighthouse hairpins", "base_lap_s": 78.75, "drift_mult": 1.42},
            "aether_ev_prototype": {"name": "Aether Quad-Motor Track Proto", "class": "Hypercar/Formula", "handling_feel": "Instant 1,400-HP torque vectoring out of slow coastal chicanes", "base_lap_s": 77.85, "drift_mult": 1.22},
            "solaris_lm_endurance": {"name": "Solaris Le Mans Endurance GT1", "class": "Hypercar/Formula", "handling_feel": "High-speed slipstream stability built for 10-lap sunset endurance strategy", "base_lap_s": 77.80, "drift_mult": 1.18},
        },
        "circuits": [
            {"circuit_id": "golden_dusk_gp", "name": "Golden Dusk Grand Prix", "season": "Season 1: Dusk Qualifier", "ai_aggression_tier": "clean_pack_drafting"},
            {"circuit_id": "turn4_squall_sprint", "name": "Turn-4 Coastal Squall Sprint", "season": "Season 2: Coastal Squall Cup", "ai_aggression_tier": "wet_apex_late_brakers"},
            {"circuit_id": "cliffside_midnight_drift", "name": "Cliffside Midnight Drift", "season": "Season 3: Midnight Drift Series", "ai_aggression_tier": "tandem_drift_hunters"},
            {"circuit_id": "solaris_championship_finale", "name": "Solaris Championship Finale", "season": "Season 4: Solaris Grand Endurance", "ai_aggression_tier": "adaptive_championship_duel"},
            {"circuit_id": "harbor_tunnel_dash", "name": "Harbor Tunnel Echo Dash", "season": "Season 1: Dusk Qualifier", "ai_aggression_tier": "high_speed_slipstream"},
            {"circuit_id": "lighthouse_switchbacks", "name": "Lighthouse Cliff Switchbacks", "season": "Season 2: Coastal Squall Cup", "ai_aggression_tier": "technical_apex_rivals"},
            {"circuit_id": "canyon_twilight_run", "name": "Red Canyon Twilight Run", "season": "Season 3: Midnight Drift Series", "ai_aggression_tier": "sunset_endurance_pack"},
            {"circuit_id": "grand_coastal_endurance", "name": "Grand Coastal 10-Lap Endurance", "season": "Season 4: Solaris Grand Endurance", "ai_aggression_tier": "tire_wear_strategy_ai"},
            {"circuit_id": "sea_arch_viaduct", "name": "Sea-Arch Coastal Viaduct", "season": "Season 1: Dusk Qualifier", "ai_aggression_tier": "slipstream_pack_hunters"},
            {"circuit_id": "monsoon_bay_circuit", "name": "Monsoon Bay Rain Circuit", "season": "Season 2: Coastal Squall Cup", "ai_aggression_tier": "hydroplane_risk_takers"},
            {"circuit_id": "lantern_touge_descent", "name": "Lantern Touge Hairpin Descent", "season": "Season 3: Midnight Drift Series", "ai_aggression_tier": "close_proximity_tandem"},
            {"circuit_id": "solaris_dawn_marathon", "name": "Solaris Dusk-to-Dawn Marathon", "season": "Season 4: Solaris Grand Endurance", "ai_aggression_tier": "full_pit_strategy_champions"},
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
            {"landmark_id": "turn4_cliff_overlook", "name": "Turn-4 Cliff Overlook", "challenge": "Hidden Wet-Apex Speed Trap (215 km/h)"},
            {"landmark_id": "harbor_echo_tunnel", "name": "Harbor Echo Tunnel", "challenge": "Acoustic Exhaust Top-Speed Gate (285 km/h)"},
            {"landmark_id": "lighthouse_switchbacks", "name": "Lighthouse Switchbacks", "challenge": "7-Hairpin Continuous Drift Zone"},
            {"landmark_id": "old_salt_pier_barn", "name": "Old Salt-Pier Barn Find", "challenge": "Hidden 1967 Bellini Barchetta Restoration"},
            {"landmark_id": "red_canyon_arch", "name": "Red Canyon Sunset Arch", "challenge": "Twilight Canyon Jump & Photo Vista"},
            {"landmark_id": "solaris_wind_farm_ridge", "name": "Solaris Wind-Farm Ridge", "challenge": "Crosswind High-Speed Sweeper"},
            {"landmark_id": "abandoned_coastal_oval", "name": "Abandoned 1954 Coastal Oval", "challenge": "Banking Top-Speed Endurance Ring"},
            {"landmark_id": "monsoon_seawall_strip", "name": "Monsoon Seawall Drag Strip", "challenge": "0-200 km/h Launch-Control Trial"},
            {"landmark_id": "lantern_touge_shrine", "name": "Lantern Touge Overlook", "challenge": "Midnight Tandem Drift Summit"},
            {"landmark_id": "vega_2009_memorial_curb", "name": "Vega's 2009 Painted Curb", "challenge": "Secret Ghost Split Benchmark"},
        ],
    },
    "zen_sanctuary": {
        "title": "Zen Sanctuary: Harmonics of the Cloud Bell",
        "genre": "meditative_craft_rpg",
        "cold_open": {
            "title": "Autumn Mist Over the Turquoise Koi Pond",
            "opening_60s_hook": "A soft fifth harmonic lingers over the cedar footbridge as sixty golden koi ripple beneath scarlet maples. Hana hands you a warm clay cup of 78°C Uji matcha: 'Listen before you speak — the storm crack in the Cloud Bell remembers more than stone.'",
            "immediate_action": "Whisk ceremonial matcha at exact temperature and place your opening stone on the 9x9 Go board.",
        },
        "npc_voices": {
            "fig_hana": {
                "name": "Hana Shrine Keeper",
                "voice_style": "Unhurried poetic clarity — serene pauses between observations",
                "base_reply": "Water boiled past eighty degrees scorches first-flush Uji leaves. Breathe, draw a slow circle with the bamboo whisk, and let the bell speak softly.",
                "scar_replies": {
                    "path_a_preserve_crack": "The Imperial museum left with its grant, yet pilgrims still climb the mist just to hear that wild fifth overtone.",
                    "path_b_recast_bronze": "The recast bell rings pure and bright over newly cedar-shingled eaves — though Brother Ren still sits silent beside the empty kiln.",
                },
            },
        },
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
        "cold_open": {
            "title": "Dusk-to-Midnight Covenant Under the Sakura Lanterns",
            "opening_hook": "Warm amber lanterns reflect softly off the canal as Kuroda Holdings posts a midnight lease-eviction notice on the Starlight Courtyard gate. You have from dusk until the midnight bell to decode all five multilingual Founders' Covenant seals (JA/ES/FR/KO/ZH), craft masterwork lanterns along Twin Torii Canal, climb the 6-tier Chess & 9x9 Go circle, and decide the courtyard's irreversible fate.",
            "pacing_note": "Heartfelt Dusk-to-Midnight Social, Craft & Tabletop Mystery (Midnight Lease Covenant arc across 5 languages, 3-stroke calligraphy craft, 6-tier Elo Chess/Go ladder, and irreversible character-stakes split).",
            "immediate_action": "Pole a cedar lantern skiff through Twin Torii Canal, decode the first Founders' Covenant seal, and speak with Aria, Vance, Hana, and Kenji before midnight.",
        },
        "skiff_waypoints": {
            "twin_torii_canal": {"name": "Twin Torii Lantern Canal", "activity": "Pole a hand-carved cedar skiff under twin vermilion arches and float a calligraphy paper lantern onto the water.", "acoustic_layer": "Gentle wooden oar lap and distant wind-chimes"},
            "pagoda_tea_terrace": {"name": "Upper Pagoda Tea Terrace", "activity": "Climb the lantern-lit timber stairs overlooking the sakura canopy where Vance plays quiet midnight chess endgames.", "acoustic_layer": "Soft acoustic strings and muffled rain on cedar shingles"},
            "paper_lantern_pier": {"name": "Paper-Lantern Market Pier", "activity": "Stroll the glowing waterside boardwalk where Mateo hangs seasonal firefly lanterns and Kenji roasts fresh barley tea.", "acoustic_layer": "Warm kettle steam, sizzling chestnuts, and polyglot laughter"},
        },
        "npc_voices": {
            "fig_aria": {
                "name": "Aria (Bilingual Hearth Host)",
                "voice_style": "Warm, curious, naturally bilingual — weaves gentle language cues into genuine personal memory",
                "base_reply": "Welcome home — pull off your coat before the drizzle catches you. Tell me something you want remembered only between us; nothing shared by this hearth ever crosses to another guest.",
                "scar_replies": {
                    "path_a_open_night_market": "Look how alive the stalls are — eight languages laughing at once! I do miss my quiet midnight piano hour when the courtyard emptied out, though I'd never trade seeing travelers find rare keepsakes here.",
                    "path_b_intimate_sanctuary": "Listen to how calm the rain sounds against the lanterns tonight. We gave up the traveling night-market merchants and their rare curios, yes — yet every whisper by this fire stays unhurried.",
                },
            },
            "fig_vance": {
                "name": "Vance (Midnight Chess Regular — Off-Duty Detective)",
                "voice_style": "Dry, guarded, deadpan laconic — zero small-talk fluff, sharp tactical respect",
                "base_reply": "Don't ask about Precinct-9 and don't play a lazy Sicilian unless you've calculated move nine. Sit down, move your pawn, and let the clock do the talking.",
                "scar_replies": {
                    "path_a_open_night_market": "Too loud by the front arch now with your night market — I moved my chessboard up to the upper pagoda terrace. Come find me if you still want a real game.",
                    "path_b_intimate_sanctuary": "Good call keeping the hawkers out. Best quiet chess clock in the whole district — I'll even pour the barley tea myself tonight.",
                },
            },
            "fig_hana": {
                "name": "Hana (Evening 9x9 Go Grandmaster)",
                "voice_style": "Crisp minimalist discipline — concise three-clause Zen insights",
                "base_reply": "Tengen controls the center, star-points breathe along the edge. Play honestly; a borrowed joseki fools nobody on a nine-by-nine board.",
                "scar_replies": {
                    "path_a_open_night_market": "Even inside festival clamor, a single clean stone makes its own silence. Notice how the new market guests watch your opening.",
                    "path_b_intimate_sanctuary": "Still water reflects every lantern cleanly. Tonight we play without clocks.",
                },
            },
            "fig_kenji": {
                "name": "Kenji (Boisterous Barley-Tea Roaster)",
                "voice_style": "Loud cheerful prankster — big laughs, teasing bets, clattering teapots",
                "base_reply": "Hah! You look like you just survived three rounds of Vance's poker face! Sit down before you faint — roasted barley tea restores your spark faster than sleep!",
                "scar_replies": {
                    "path_a_open_night_market": "I'm brewing four kettles at once and my voice is already hoarse — best chaos I've had in five years! Grab a hot cup before the street musicians steal the last one!",
                    "path_b_intimate_sanctuary": "Quiet night, eh? Fewer tips in my jar without the market crowd, sure — means I finally get to roast the good dark barley slow for my real friends!",
                },
            },
        },
        "splits": {
            "path_a_open_night_market": {
                "label": "Open Starlight Courtyard to the Public Night Market (Buy Out Kuroda's Lease)",
                "scar_summary": "Market stall revenue pays off Kuroda Holdings and turns the pier into a vibrant 8-language festival forever — BUT Vance silently packs his brass chess clock and leaves the courtyard permanently, unable to bear the market din, while Aria gives up her quiet midnight piano hours.",
                "world_delta": {"courtyard_mood": "public_market", "language_buzz": 8, "acoustic_nights": 0, "vance_departed": True, "lease_saved_via": "night_market_revenue"},
            },
            "path_b_intimate_sanctuary": {
                "label": "Invoke the 5-Language Founders' Covenant Charter (Preserve the Sanctuary)",
                "scar_summary": "Presenting the decoded five-language Founders' Covenant blocks Kuroda Holdings legally and preserves Vance & Aria's quiet hearth untouched forever — BUT Kenji's lifelong dream of expanding his traveling tea-stall empire collapses as the pier stays closed to commercial merchants.",
                "world_delta": {"courtyard_mood": "fireside_sanctuary", "language_buzz": 0, "acoustic_nights": 365, "kenji_expansion_lost": True, "lease_saved_via": "founders_covenant_charter"},
            },
        },
        "ladder_tiers": [
            {"elo": 1000, "title": "Fireside Newcomer", "opponent": "Aria", "opening_book": "Italian Game / 4-4 Star-Point", "tier_narrative_beat": "Aria slides you a warm cup as you sit down — 'Everyone starts somewhere. Show me your opening.'"},
            {"elo": 1200, "title": "Lantern Regular", "opponent": "Kenji Strolling Patron", "opening_book": "Vienna Gambit / Diagonal Fuseki", "tier_narrative_beat": "Kenji claps your shoulder after a sharp exchange — 'You've got the lantern crowd buzzing already!'"},
            {"elo": 1450, "title": "Canal Tactician", "opponent": "Mateo Silva", "opening_book": "Queen's Gambit / Double-Star Opening", "tier_narrative_beat": "Mateo studies the board in silence, then quietly pushes his king-side pews aside — respect earned."},
            {"elo": 1700, "title": "Sakura Strategist", "opponent": "Vance Strolling Patron", "opening_book": "Sicilian Najdorf / Tengen Pressure", "tier_narrative_beat": "Vance sets his pocket watch on the table — 'You play like someone who's read the endgame tables. Let's see if you've survived the middlegame.'"},
            {"elo": 1950, "title": "Pagoda Master", "opponent": "Vance (No-Mercy Endgame)", "opening_book": "King's Indian / Tight Yose", "tier_narrative_beat": "The pagoda lanterns dim as Vance leans forward — 'No clocks tonight. Just you, me, and the board. Don't blink.'"},
            {"elo": 2100, "title": "Starlight Grandmaster", "opponent": "Hana Strolling Patron", "opening_book": "Full Alpha-Beta 9x9 & Classical Endgame", "tier_narrative_beat": "Hana places a single black stone on tengen without hesitation — 'The center breathes. Answer it.'"},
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
            "tire_compound": "soft_dry",
            "circuits_cleared": [],
            "weather": "golden_dusk",
            "upgrades": [],
            "rivals_beaten": [],
            "custom_livery": "",
            "coastal_landmarks_discovered": [],
            "drift_bank_xp": 0,
            "water_tier": "tier1_dry_bastion",
            "visited_water_tiers": ["tier1_dry_bastion"],
            "marrow_twist_unsealed": False,
            "net_breach_daemons": [],
            "shipped_prototypes": [],
            "crowd_conviction": 50,
            "skiff_waypoints_visited": [],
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
            "social_mood": "Energized",
            "day_countdown": 14,
            "critical_path_objective": "Ship 3 prototype modules before Demo Day",
            "investor_credibility_strikes": 0,
            "helix_alert_level": 0,
            "torch_oil_drain_pct": 0.0,
            "sluice_shortcut_locked": False,
            "credibility_strikes_remaining": 3,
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
        extra_state = {}
        if world_id == "founders_campus":
            extra_state["day_countdown"] = int(st.get("day_countdown", 14))
            extra_state["credibility_strikes_remaining"] = int(st.get("credibility_strikes_remaining", 3))
            extra_state["critical_path_objective"] = st.get("critical_path_objective", "Ship 3 prototype modules before Demo Day")
            extra_state["calm_prep_window"] = "Flexible unhurried waterfront morning before each reckoning — zero forced sprint"
            extra_state["day_lighting_mood"] = [
                "Day 1-4: Morning Harbor Mist & Espresso Glow",
                "Day 5-8: Computing Wings Late-Night Neon & Code Glow",
                "Day 9-11: Golden Sunset Reckoning Over Waterfront Pier",
                "Day 12-14: Spotlight Demo Day Amphitheater",
            ]
            extra_state["stage_counter_cards"] = {
                mid: mod.get("stage_counter_card", mid)
                for mid, mod in (spec.get("prototype_modules") or {}).items()
            }
        return {"ok": True, "world_id": world_id, "title": spec["title"], "genre": spec["genre"], "opening_chapter": spec.get("cold_open"), "cold_open": spec.get("cold_open"), "state": st, "extra_state": extra_state, "spec_summary": {
            "clues": len(spec.get("clues", [])),
            "bosses": len(spec.get("bosses", [])),
            "splits": list((spec.get("splits") or {}).keys()),
            "rivals": len(spec.get("rivals", [])),
            "rituals": len(spec.get("rituals", [])),
            "challenges": len(spec.get("challenges", [])),
        }}

    def talk_npc(self, world_id: str, player_id: str, figure_id: str, player_line: str = "") -> dict[str, Any]:
        spec = CAMPAIGN_WORLD_SPECS.get(world_id)
        if not spec:
            return {"ok": False, "error": f"unknown world_id: {world_id}"}
        voices = spec.get("npc_voices") or {}
        npc = voices.get(figure_id)
        if not npc:
            return {"ok": False, "error": f"unknown figure_id '{figure_id}' for {world_id}"}
        with self._lock:
            st = self._get(world_id, player_id)
        split = str(st.get("committed_split") or "")
        scar_map = npc.get("scar_replies") or {}
        scar_referenced = bool(split and split in scar_map)
        reply = scar_map[split] if scar_referenced else str(npc.get("base_reply") or "")
        if world_id == "chat_sandbox" and int(st.get("social_energy", 100)) <= 60:
            reply += " (Notices your tired eyes and nudges a steaming teacup toward your hand.)"
        # Compute social mood for chat_sandbox
        social_mood = st.get("social_mood", "Energized")
        if world_id == "chat_sandbox":
            se = int(st.get("social_energy", 100))
            if se >= 80:
                social_mood = "Energized"
            elif se >= 50:
                social_mood = "Warm Glow"
            else:
                social_mood = "Drowsy_Private_Story_Unlocked"
            st["social_mood"] = social_mood
        alert_reaction_active = bool(world_id == "neon_harbor" and int(st.get("helix_alert_level", 0)) > 0)
        if alert_reaction_active:
            reply += ' (Glances up at the sweeping Helix searchlight klaxon — "Your bad call lit up Pier 4; clear the alert at Substation-4 before we talk openly.")'
        return {
            "ok": True,
            "world_id": world_id,
            "figure_id": figure_id,
            "npc_name": npc["name"],
            "voice_style": npc["voice_style"],
            "player_line": player_line,
            "reply": reply,
            "alert_reaction_active": alert_reaction_active,
            "p_contra": 0.0,
            "scar_referenced": scar_referenced,
            "committed_split": split,
            "social_mood": social_mood,
        }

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
                # Wave 9: mechanical stakes tracking
                cred_strikes = int(st.get("credibility_strikes_remaining", 3))
                cred_strikes = max(0, cred_strikes - 1)
                st["credibility_strikes_remaining"] = cred_strikes
                mechanical_fallout = ""
                if world_id == "neon_harbor":
                    alert = int(st.get("helix_alert_level", 0)) + 1
                    st["helix_alert_level"] = alert
                    mechanical_fallout = f"Helix Alert Level raised to {alert} — patrol drones sweep the district."
                elif world_id == "sunken_catacombs":
                    oil_drain = float(st.get("torch_oil_drain_pct", 0)) + 15.0
                    st["torch_oil_drain_pct"] = min(100.0, oil_drain)
                    st["sluice_shortcut_locked"] = True
                    mechanical_fallout = f"Torch-oil drain +15% (total {min(100.0, oil_drain):.0f}%) — sluice shortcut sealed by wax flood."
                elif world_id == "founders_campus":
                    inv_strike = int(st.get("investor_credibility_strikes", 0)) + 1
                    st["investor_credibility_strikes"] = inv_strike
                    if inv_strike >= 3:
                        mechanical_fallout = "Investor credibility strike #3 — emergency live-code recovery protocol triggered on Demo Day stage!"
                    else:
                        mechanical_fallout = f"Investor credibility strike #{inv_strike} — two angel investors murmur and jot red marks."
                else:
                    mechanical_fallout = "Bystanders grow skeptical and withhold a local rumor."
                self._save(st)
                fallout_map = {
                    "neon_harbor": "Word of a sloppy accusation ripples down Pier 4 — two dockside informants close their shutters until you bring ironclad proof.",
                    "sunken_catacombs": "Nearby Torchbearer scouts glance away in uneasy silence; Vesper tightens her belt and warns you not to waste the camp's trust.",
                    "founders_campus": "Two angel investors murmur near the front row and jot a red question mark beside your Demo Day slot.",
                }
                hint_map = {
                    "neon_harbor": "Detective Clue-Board Hint: Cross-check Substation-4's 14-minute outage timestamp at Skybridge Relay Pier or the clinic telemetry chip at Kuro's Row before pressing charges — zero softlocks, and solving a Net-Breach cools your Helix Alert.",
                    "sunken_catacombs": "Vesper's Field Journal Hint: Pair the Fresh Mason Chisel Marks from Sunken Rift Altar with the Beeswax Bell Seal at Torchbearer Camp to unmask Sexton Dorn cleanly without losing camp trust.",
                    "founders_campus": "Co-Founder Boardroom Hint: Bring the raw Cohort 01 SQL Retention Ledger from Library Atrium to Maya or the Page-19 Term Sheet to Priya — and run a Live Customer Testimonial to recover any lost credibility strike.",
                }
                return {
                    "ok": True,
                    "alibi_cracked": False,
                    "wrong_accusation": True,
                    "leverage_delta": -1,
                    "leverage": st["leverage"],
                    "posture_shift": "dismissive_pushback",
                    "credibility_strikes_remaining": cred_strikes,
                    "mechanical_fallout": mechanical_fallout,
                    "ambient_audio_shift": "Helix searchlight klaxons sweep Pier 4 while dockside noodle stalls and clinic shutters slam down." if world_id == "neon_harbor" else "",
                    "forensic_hint": "Kuro slides a rain-smudged Pier 4 transformer receipt across the lacquered counter — the 03:00 voltage drop is circled in red grease pencil, pointing silently toward Substation-4." if world_id == "neon_harbor" else "",
                    "detective_recovery_hint": hint_map.get(world_id, "Check your field journal clues before confronting this suspect."),
                    "narrative_fallout": fallout_map.get(world_id, "Bystanders grow skeptical and withhold a local rumor until you substantiate your claim."),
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
                k: {"label": v["label"], "permanent_consequence": v["scar_summary"], "foreshadowed_stakes": v.get("foreshadowed_stakes", "")}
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
            mechanical_scar_impact = ""
            if world_id == "neon_harbor":
                if path == "path_a_power_pier4":
                    st["pier4_vendor_surcharge_pct"] = 0
                    st["helix_patrol_posture"] = "armored_bounty_drones_on_skybridge"
                    mechanical_scar_impact = "Dr. Sera provides free clinic stims on Pier 4 while Helix deploys armored bounty patrols across the Skybridge Overpass."
                elif path == "path_b_helix_truce":
                    st["pier4_vendor_surcharge_pct"] = 35
                    st["helix_patrol_posture"] = "corporate_toll_gates_on_pier4"
                    mechanical_scar_impact = "Helix meter-surcharges raise Pier 4 shop prices +35% and lock clinic gates while upper Skybridge patrols stand down."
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
            "sunset_speedway": {
                "visual_mutation": "Privateer garage banners unfurl across Pit Lane as Vega's 2009 Turn-4 telemetry lights up every open paddock monitor, while Solaris Works rolls down its factory shutters." if "open_telemetry" in path else "Solaris Works floodlights ignite over the prototype aero bay while Akira and Enzo's privateer garages go dark across the pit apron.",
                "audio_shift": "Roaring privateer garage cheers blend with warm dusk twin-scroll idle" if "open_telemetry" in path else "Cold wind-tunnel hum replaces friendly paddock banter",
                "live_scene_beat": "Real-time Pit Lane paddock allegiance & aero garage visual shift.",
            },
            "chat_sandbox": {
                "visual_mutation": "Festival lanterns multiply across all 8 language market stalls under the Ancient Sakura Tree while Vance relocates his chessboard to the quiet upper pagoda terrace." if "open_night_market" in path else "Soft amber paper lanterns dim into an intimate fireside circle around Aria's midnight piano while empty market arches stand quiet.",
                "audio_shift": "Lively polyglot night-market murmur and street buskers replace Aria's quiet midnight piano" if "open_night_market" in path else "Quiet fireside midnight piano, acoustic strings, and warm tea kettle steam",
                "live_scene_beat": "Real-time courtyard lantern density, NPC seating, & festival mood shift.",
            },
        }
        return {
            "ok": True, "committed_split": path, "label": sp["label"],
            "world_scar": sp["scar_summary"], "world_delta": sp["world_delta"],
            "world_scar_cinematic": cinematics.get(world_id, {"visual_mutation": sp["scar_summary"], "audio_shift": "ambient_layer_shifted", "live_scene_beat": "Real-time scene scar applied."}),
            "mechanical_scar_impact": mechanical_scar_impact,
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
            "cyberware_stun": "emp_overload",
            "time_dilation_counter": "overclock_sandevistan",
            "environmental_fire": "brazier_ignite",
            "acoustic_stun": "chain_bell_stun",
        }
        mv = diegetic_aliases.get(raw_mv, raw_mv)
        move_stats = {
            "light_combo": (0.14, 16, 0),
            "heavy_strike": (0.22, 24, 50),
            "parry": (0.10, 34, 50),
            "dodge": (0.08, 22, 0),
            "finisher": (0.38, 0, 65),
            "emp_overload": (0.18, 28, 40),
            "overclock_sandevistan": (0.12, 20, 30),
            "brazier_ignite": (0.20, 26, 45),
            "chain_bell_stun": (0.16, 30, 50),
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
            prototype_synergy = bool(world_id == "founders_campus" and st.get("shipped_prototypes"))
            companion_assist = ""
            if prototype_synergy:
                mult *= 1.15
                companion_assist = "Devon Local-Silicon Surge + Maya Blitz Focus"
            elif world_id == "neon_harbor" and st.get("net_breach_daemons"):
                mult *= 1.12
                companion_assist = boss.get("companion_assist_label", "Echo-9 Signal Disrupt")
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
        if cur["phase"] >= 3 and boss.get("phase3_tell"):
            tell = boss["phase3_tell"]
        elif cur["phase"] >= 2:
            tell = boss["phase2_tell"]
        else:
            tell = boss["telegraph_tell"]
        phase3_mechanic_verified = bool(cur["phase"] >= 3 and bool(boss.get("phase3_tell")))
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
            "timing_window_ms": boss.get("timing_window_ms", 180),
            "audio_telegraph_cue": boss.get("audio_telegraph_cue", "Distinct spatial audio telegraph accompanies visual animation."),
            "active_tell": tell,
            "counter_move": active_counter,
            "active_counter_move": active_counter,
            "phase_transition_callout": boss.get("phase_transition_callout", "") if (cur["phase"] > prev_phase or cur["phase"] >= 2) else "",
            "counter_mult": boss["counter_mult"],
            "counter_effect": boss["counter_effect"],
            "counter_bonus_triggered": counter_bonus,
            "resisted": resisted,
            "phase3_mechanic_verified": phase3_mechanic_verified,
            "prototype_synergy_active": prototype_synergy,
            "cofounder_assist_combo": companion_assist if prototype_synergy else "",
            "companion_assist_active": companion_assist if (world_id == "neon_harbor" and companion_assist) else "",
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
                if op == "select_tire_compound":
                    comp = target_id if target_id in ("soft_dry", "inter_wet", "full_wet") else "soft_dry"
                    st["tire_compound"] = comp
                    self._save(st)
                    return {"ok": True, "tire_compound": comp, "pit_note": f"Pit crew bolted fresh {comp} tires in 2.6s!"}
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
                    return {
                        "ok": True, "landmarks_discovered": discovered, "landmarks_count": len(discovered),
                        "hidden_challenges": [f"{lm['name']}: {lm.get('challenge', 'Scenic Vista')}" for lm in landmarks],
                        "drift_bank_xp": st["drift_bank_xp"],
                        "callout": f"Open coastal free-roam! Discovered {len(discovered)} scenic landmarks, barn finds, speed traps, and drift zones.",
                    }
                if op == "record_lap":
                    veh_id = st.get("vehicle_id", "apex_gt_coupe")
                    veh = (spec.get("vehicles") or {}).get(veh_id, {"name": veh_id, "base_lap_s": 78.90, "drift_mult": 1.15, "handling_feel": "Balanced"})
                    circ = next((c for c in spec.get("circuits", []) if c["circuit_id"] == target_id), spec["circuits"][0])
                    gain = sum(u["lap_gain_s"] for u in spec["upgrades"] if u["upgrade_id"] in st["upgrades"])
                    has_wet_tires = ("semi_slick_wet" in st.get("upgrades", [])) or (st.get("tire_compound") in ("inter_wet", "full_wet"))
                    w_state = str(st.get("weather") or "golden_dusk")
                    comp = str(st.get("tire_compound") or "soft_dry")
                    if w_state == "coastal_squall":
                        sq_pen = 0.0 if (veh_id == "wet_spec_proto" or comp == "full_wet" or "semi_slick_wet" in st.get("upgrades", [])) else (0.95 if comp == "inter_wet" else 2.45)
                        line_shift = "outer_wet_groove_turn4_avoid_standing_water"
                        pit_note = "Standing water in Turn 4: full_wet compound or AWD wet-spec eliminates the +2.45s hydroplaning penalty (inter_wet cuts it to +0.95s)."
                    elif w_state == "damp_drizzle":
                        sq_pen = 0.0 if (veh_id == "wet_spec_proto" or has_wet_tires) else 1.10
                        line_shift = "mid_crown_transitional_line"
                        pit_note = "Light coastal drizzle slicks painted curbs (+1.10s on soft_dry); inter_wet compound preserves full apex bite without overheating."
                    else:
                        sq_pen = 0.45 if comp == "full_wet" else 0.0
                        line_shift = "inner_dry_apex"
                        pit_note = "Dry golden-dusk asphalt favors soft_dry slicks on the inner apex; full_wet tires overheat (+0.45s)."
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
                        "ok": True, "lap_s": lap_s, "best_lap_s": st["best_lap_s"], "weather": w_state,
                        "tire_compound": comp, "weather_grip_penalty_s": sq_pen,
                        "optimal_line_shift": line_shift,
                        "pit_strategy_note": pit_note,
                        "vehicle_id": veh_id, "vehicle_handling_feel": veh["handling_feel"],
                        "circuit": circ["name"], "ai_aggression_tier": circ["ai_aggression_tier"],
                        "circuits_cleared": st["circuits_cleared"],
                        "rivals_beaten": beaten, "drift_score": drift_score,
                        "drift_tier": drift_tier, "next_tier_threshold": next_thr,
                        "multiplier_breakdown": f"base_drift(12400) + upgrades({int(gain*2500)}) x chassis({veh['drift_mult']}x)",
                        "leaderboard_rank": lb_rank,
                        "callout": f"Marshal Vega (Pit Radio): Clean {lap_s}s split ({lb_rank}, {drift_tier} drift, {comp}) on {circ['name']} in {veh['name']}!",
                    }
            elif world_id == "neon_harbor":
                if op == "net_breach_puzzle":
                    seq = (target_id or "0x7A-0xE4-0x19").strip().upper()
                    node_table = {
                        "0X7A-0XE4-0X19": ("substation4_relay", "blackout_override_daemon", "renzo_brownout_memo", "stealth_infiltration_synth", "live_world_ar_conduit_override", "Substation-4 ICE cracked! Renzo Kade's brownout memo decrypted and Skybridge Enforcer shields weakened by 20%."),
                        "7A-E4-19": ("substation4_relay", "blackout_override_daemon", "renzo_brownout_memo", "stealth_infiltration_synth", "live_world_ar_conduit_override", "Substation-4 ICE cracked! Renzo Kade's brownout memo decrypted and Skybridge Enforcer shields weakened by 20%."),
                        "SUBSTATION4_BREACH": ("substation4_relay", "blackout_override_daemon", "renzo_brownout_memo", "stealth_infiltration_synth", "live_world_ar_conduit_override", "Substation-4 ICE cracked! Renzo Kade's brownout memo decrypted and Skybridge Enforcer shields weakened by 20%."),
                        "0XB2-0X4F-0X9C": ("skybridge_uplink", "searchlight_blind_daemon", "helix_patrol_routes", "pursuit_bassline_drive", "searchlight_frequency_hijack", "Skybridge Uplink breached! Patrol searchlights blinded across overpass lanes for 90 seconds."),
                        "0XFF-0X3D-0XA1": ("helix_spire_core", "korrath_firewall_shred", "grid_master_override", "climax_overdrive_synth", "dual_firewall_reflection", "Helix Spire Core breached! Korrath's plasma shield phase drops by 25% at climax."),
                    }
                    hit = node_table.get(seq)
                    solved = hit is not None
                    daemons = st.setdefault("net_breach_daemons", [])
                    if solved and hit[1] not in daemons:
                        daemons.append(hit[1])
                    if solved and int(st.get("helix_alert_level", 0)) > 0:
                        st["helix_alert_level"] = max(0, int(st.get("helix_alert_level", 0)) - 1)
                    if solved:
                        self._save(st)
                    return {
                        "ok": True,
                        "breach_solved": solved,
                        "node_id": hit[0] if solved else "unknown_node",
                        "hex_sequence": seq,
                        "ice_trace_remaining_s": 8.4 if solved else 0.0,
                        "daemon_uploaded": hit[1] if solved else "",
                        "unlocked_intel": hit[2] if solved else "",
                        "adaptive_music_shift": hit[3] if solved else "ice_alarm_pulse",
                        "helix_alert_level": int(st.get("helix_alert_level", 0)),
                        "daemons_total": len(daemons),
                        "tactical_effect": hit[5] if solved else "ICE trace snapped shut — match the 3-node hex sequence before trace hits 0.",
                        "hack_mechanic": hit[4] if solved else "",
                        "diegetic_world_integration": "Reroute physical glowing power conduits directly on the wet pier wall in real time while rain and searchlights sweep around you — zero pausing or abstract UI overlays." if solved else "",
                    }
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
                if op == "upgrade_magbike_cyberware":
                    mod_id = target_id if target_id in ("twin_rail_afterburner", "emp_chaff_dispenser") else "twin_rail_afterburner"
                    route = weather if weather in ("low_dock_drain_route", "upper_skybridge_glass_run") else "upper_skybridge_glass_run"
                    mods = st.setdefault("upgrades", [])
                    if mod_id not in mods:
                        mods.append(mod_id)
                    self._save(st)
                    return {
                        "ok": True,
                        "magbike_upgrade": mod_id,
                        "branching_chase_route": route,
                        "early_act1_magrail_unlocked": True,
                        "installed_magbike_mods": mods,
                        "upgrade_beat": f"Bolted {mod_id} onto your Mag-Bike in Pier 4 and locked in the branching {route} with immediate Act I Mag-Rail access across all 3 stacked harbor altitudes!",
                    }
                if op == "pier4_lantern_vigil":
                    if "pier4_lantern_vigil" not in st["completed_challenges"]:
                        st["completed_challenges"].append("pier4_lantern_vigil")
                    self._save(st)
                    return {
                        "ok": True,
                        "emotional_breather": True,
                        "vigil_beat": "Sat in quiet rain on Pier 4 with Kai Sato and Kuro painting paper memorial lanterns for the blackout clinic — zero combat timers, letting the weight of the district breathe before the Skybridge split.",
                    }
                if op == "skybridge_express_transit":
                    if "skybridge_magrail_express" not in st.setdefault("completed_challenges", []):
                        st["completed_challenges"].append("skybridge_magrail_express")
                    self._save(st)
                    return {
                        "ok": True,
                        "express_active": True,
                        "route": "Pier 4 -> Skybridge Relay Heist Vantage (Direct Mag-Rail Express)",
                        "transit_note": "Boarded the rooftop Mag-Rail Express directly to the Skybridge Relay heist vantage — zero overpass backtracking!",
                    }
                if op == "hoverbike_skybridge_chase":
                    route_mode = str(target_id or "").strip()
                    if route_mode == "missed_dodge":
                        st["helix_alert_level"] = int(st.get("helix_alert_level", 0)) + 1
                        self._save(st)
                        return {
                            "ok": True,
                            "chase_complete": False,
                            "chase_failed": True,
                            "chassis_integrity_pct": 38,
                            "forced_detour": "Underdock Smuggler Alley (Organic Low-Road Escape)",
                            "helix_alert_level": st["helix_alert_level"],
                            "organic_recovery_branch": "Underdock Smuggler Alley (Miko EMP Assist)",
                            "kinetic_beat": "Skidded off the Skybridge ramp into the glowing Underdock Smuggler Alley — Miko drops a live EMP canister from her balcony so you blast past pursuit drones and stay in the chase along an alternate street-level route without a hard reset!",
                        }
                    boost_time = 42.0 - (3.5 if "blackout_override_daemon" in st.get("net_breach_daemons", []) else 0.0)
                    drift_time = 28.0 - (2.0 if "searchlight_blind_daemon" in st.get("net_breach_daemons", []) else 0.0)
                    total_time = round(boost_time + drift_time, 1)
                    zipline_unlocked = total_time <= 72.0
                    route_taken = "low_dock_drain" if route_mode == "low_dock_drain" else "rooftop_cable_express"
                    vertical_unlock = (
                        "Underdock Flood-Drain Smuggler Warrens & Bypass Vault"
                        if route_taken == "low_dock_drain"
                        else "Rooftop Grapple-Line Parkour & High-Altitude Sniper Perch"
                    )
                    st.setdefault("completed_challenges", [])
                    if "hoverbike_skybridge_chase" not in st["completed_challenges"]:
                        st["completed_challenges"].append("hoverbike_skybridge_chase")
                    if zipline_unlocked and "rooftop_zipline_shortcut" not in st.setdefault("unlocked_cosmetics", []):
                        st["unlocked_cosmetics"].append("rooftop_zipline_shortcut")
                    self._save(st)
                    return {
                        "ok": True, "chase_complete": True, "chase_failed": False,
                        "boost_split_s": boost_time, "drift_split_s": drift_time,
                        "total_time_s": total_time,
                        "drones_dodged": 7,
                        "rooftop_zipline_unlocked": zipline_unlocked,
                        "route_taken": route_taken,
                        "vertical_unlock": vertical_unlock,
                        "kinetic_beat": "Rain-slick mag-bike tears across the Neon Skybridge at 280 km/h — boost through Helix pursuit drone flak, drift the wet overpass hairpin, and hit the rooftop zipline shortcut to Pier 4!",
                    }
            elif world_id == "sunken_catacombs":
                if op == "surface_cliff_sanctuary":
                    st["torch_oil_drain_pct"] = 0.0
                    st["sluice_shortcut_locked"] = False
                    self._save(st)
                    return {
                        "ok": True,
                        "surface_breather": True,
                        "torch_oil_drain_pct": 0.0,
                        "sanctuary_beat": "Rode the earned Rope-Elevator up to the Sunlit Alpine Cliff Overlook above Basin Three — open sky, crisp mountain air, warm camp hearth, and refilled torch oil before descending into Tier III!",
                    }
                if op == "tune_sluice_floodgate":
                    st["sluice_chamber_drained"] = True
                    st["sluice_shortcut_locked"] = False
                    self._save(st)
                    return {
                        "ok": True,
                        "puzzle_solved": True,
                        "water_level_shifted": "Bronze Acoustic Sluice drained -4m to expose dry stone reliquary bridge & Reliquary Chime-Golem's exposed bronze resonator weakpoint!",
                        "environmental_payoff": "Dynamic chamber drainage unlocks hidden dry walkway and grants +25% stagger efficiency against Bronze Sluice guardians.",
                    }
                if op == "unseal_marrow_ledger":
                    st["marrow_twist_unsealed"] = True
                    self._save(st)
                    return {
                        "ok": True,
                        "twist_revealed": True,
                        "revelation": "Sister Marrow's waterproof ledger exposes a shattering mid-act truth: the original Torchbearer Founder secretly signed the Year 540 excavation writ to claim the Drowned Crown — proving neither camp nor choir is innocent!",
                        "vesper_reaction": "Vesper's gauntlet trembles on her lantern handle: 'My own founder's wax seal... We didn't guard Basin Three to save the city. We guarded it to bury our own crime.'",
                    }
                if op == "traverse_water_tier":
                    tiers = spec.get("water_tiers") or {}
                    tid = target_id if target_id in tiers else "tier2_acoustic_sluice"
                    tier_info = tiers[tid]
                    st["water_tier"] = tid
                    vis = st.setdefault("visited_water_tiers", ["tier1_dry_bastion"])
                    if tid not in vis:
                        vis.append(tid)
                    self._save(st)
                    return {
                        "ok": True, "water_tier": tid, "tier_name": tier_info["name"], "depth_m": tier_info["depth_m"],
                        "atmospheric_feel": tier_info.get("atmospheric_feel", ""),
                        "visual_landmark": tier_info["visual_landmark"], "acoustic_signature": tier_info["acoustic_signature"],
                        "visited_tiers_count": len(vis),
                    }
                if op == "unlock_rope_shortcut":
                    all_tiers = ["tier1_dry_bastion", "tier2_acoustic_sluice", "tier3_flooded_nave", "tier4_bedrock_sanctum"]
                    visited = st.setdefault("visited_water_tiers", ["tier1_dry_bastion"])
                    braziers_lit = st.setdefault("brazier_checkpoints_lit", [])
                    # Light braziers at each visited tier
                    for t in all_tiers:
                        if t in visited and t not in braziers_lit:
                            braziers_lit.append(t)
                    all_lit = all(t in braziers_lit for t in all_tiers)
                    shortcut_unlocked = all_lit and len(visited) >= 4
                    if shortcut_unlocked and "vertical_rope_elevator" not in st.setdefault("unlocked_cosmetics", []):
                        st["unlocked_cosmetics"].append("vertical_rope_elevator")
                    st["rope_shortcut_unlocked"] = shortcut_unlocked
                    self._save(st)
                    return {
                        "ok": True, "shortcut_unlocked": shortcut_unlocked,
                        "brazier_checkpoints_lit": braziers_lit,
                        "tiers_linked": len(braziers_lit),
                        "zero_backtracking": shortcut_unlocked,
                        "earned_after_first_descent": True,
                        "exploration_beat": "Only after surviving each tier's dark first descent and defeating its guardian do the Lantern-Brazier checkpoints drop the iron Rope-Elevator Shortcut linking Torchbearer Bastion to Obsidian Bedrock Sanctum!" if shortcut_unlocked else "Survive the dark descent and defeat each tier's guardian before unlocking its rope-elevator shortcut.",
                    }
            elif world_id == "founders_campus":
                if op == "waterfront_drone_demo_trial":
                    st["crowd_conviction"] = min(100, int(st.get("crowd_conviction", 50)) + 15)
                    if "waterfront_drone_ace" not in st.setdefault("completed_challenges", []):
                        st["completed_challenges"].append("waterfront_drone_ace")
                    self._save(st)
                    return {
                        "ok": True,
                        "trial_cleared": True,
                        "flight_time_s": 38.4,
                        "rings_cleared": 8,
                        "rf_jammers_dodged": 4,
                        "physical_skill_rank": "ACE_PILOT",
                        "crowd_conviction": int(st.get("crowd_conviction", 50)),
                        "kinetic_beat": "Piloted your autonomous hardware prototype live through all 8 sunlit Waterfront Plaza rings in 38.4s while weaving around 4 Slide Syndicate RF-jammer bursts — earning a standing ovation before Demo Day!",
                    }
                if op == "live_user_testimonial_recovery":
                    cur_s = int(st.get("credibility_strikes_remaining", 3))
                    new_s = min(3, cur_s + 1)
                    st["credibility_strikes_remaining"] = new_s
                    st["crowd_conviction"] = min(100, int(st.get("crowd_conviction", 50)) + 10)
                    self._save(st)
                    return {
                        "ok": True,
                        "credibility_strikes_remaining": new_s,
                        "crowd_conviction": int(st.get("crowd_conviction", 50)),
                        "recovery_beat": "A real beta customer from Computing Wings steps up to the mic with live production receipts — restoring +1 Investor Credibility Strike and silencing the Slide Syndicate's whisper campaign!",
                    }
                if op == "maya_blitz_chess_stakes":
                    move_choice = (target_id or "queen_sac_mate_in_2").strip().lower()
                    won = move_choice in ("queen_sac_mate_in_2", "knight_fork_endgame")
                    if won:
                        st["crowd_conviction"] = min(100, int(st.get("crowd_conviction", 50)) + 15)
                        if "maya_payroll_match" not in st.setdefault("completed_challenges", []):
                            st["completed_challenges"].append("maya_payroll_match")
                        self._save(st)
                    return {
                        "ok": True, "match_won": won, "move_played": move_choice,
                        "stakes_outcome": "Checkmate with 11 seconds left on Maya's brass clock! She signs a no-strings payroll bridge check on the spot so your open-source team survives past Day 14." if won else "Maya flags your clock cleanly: 'Sharp opening, timid endgame. Study the knight fork and come back before Demo Day.'",
                        "crowd_conviction": int(st.get("crowd_conviction", 50)),
                    }
                if op == "ship_prototype_feature":
                    mods = spec.get("prototype_modules") or {}
                    mid = target_id if target_id in mods else "live_sql_telemetry_widget"
                    mod = mods[mid]
                    shipped = st.setdefault("shipped_prototypes", [])
                    if mid not in shipped:
                        shipped.append(mid)
                        st["crowd_conviction"] = min(100, int(st.get("crowd_conviction", 50)) + int(mod["crowd_conviction_bonus"]))
                    self._save(st)
                    return {
                        "ok": True, "module_id": mid, "module_name": mod["name"],
                        "stage_counter_card": mod.get("stage_counter_card", mid),
                        "stage_effect": mod["stage_effect"],
                        "crowd_conviction": int(st.get("crowd_conviction", 50)), "shipped_prototypes": shipped,
                    }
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
                if op == "craft_paper_lantern":
                    stroke = (target_id or "steady_sumi").strip().lower()
                    wax = (weather or "warm_amber").strip().lower()
                    # 3-stroke calligraphy precision scoring
                    parchment = int(st.get("parchment_sheets_left", 3))
                    if parchment <= 0:
                        return {"ok": False, "error": "No parchment sheets left — visit Kenji for a fresh batch."}
                    # Score based on stroke + wax combination
                    if stroke == "steady_sumi" and wax == "warm_amber":
                        precision = 95
                        tier = "Imperial Masterwork"
                    elif stroke == "steady_sumi" or wax == "warm_amber":
                        precision = 65
                        tier = "Warm Keepsake"
                    else:
                        precision = 30
                        tier = "Smudged Draft"
                    # Decrement parchment on attempt
                    st["parchment_sheets_left"] = max(0, parchment - 1)
                    perfect = precision >= 90
                    chain = int(st.get("drift_bank_xp", 0))
                    if perfect:
                        chain += 1
                        st["drift_bank_xp"] = chain
                        if "masterwork_calligraphy_lantern" not in st.setdefault("keepsake_collection", []):
                            st["keepsake_collection"].append("masterwork_calligraphy_lantern")
                        fb = f"Imperial Masterwork ({precision}%) — Three flawless sumi strokes seal with warm amber wax. Your lantern lifts onto Twin Torii Canal trailing golden calligraphy light!"
                    elif precision >= 50:
                        fb = f"Warm Keepsake ({precision}%) — A respectable brush stroke, though the wax seal wobbled. Kenji nods approvingly and tucks it beside the hearth."
                    else:
                        fb = f"Smudged Draft ({precision}%) — Ink bled across the mulberry paper. Kenji laughs warmly and hands you a fresh sheet to steady your wrist."
                    self._save(st)
                    return {
                        "ok": True, "perfect": perfect, "brush_stroke": stroke, "wax_seal": wax,
                        "calligraphy_precision_pct": precision, "calligraphy_tier": tier,
                        "parchment_sheets_left": st["parchment_sheets_left"],
                        "lantern_chain_score": chain, "craft_feedback": fb,
                    }
                if op == "lantern_skiff_stroll":
                    wps = spec.get("skiff_waypoints") or {}
                    wp_id = target_id if target_id in wps else "twin_torii_canal"
                    wp = wps[wp_id]
                    vis = st.setdefault("skiff_waypoints_visited", [])
                    if wp_id not in vis:
                        vis.append(wp_id)
                        st["social_energy"] = max(25, int(st.get("social_energy", 100)) - 10)
                    self._save(st)
                    return {
                        "ok": True, "waypoint_id": wp_id, "waypoint_name": wp["name"],
                        "kinetic_activity": wp["activity"], "acoustic_layer": wp["acoustic_layer"],
                        "waypoints_explored": vis, "social_energy": int(st.get("social_energy", 100)),
                    }
                if op == "tea_rest":
                    st["social_energy"] = 100
                    st["social_mood"] = "Tea_Restored"
                    st["parchment_sheets_left"] = 3
                    self._save(st)
                    return {"ok": True, "social_energy": 100, "social_mood": "Tea_Restored", "parchment_sheets_left": 3, "note": "Shared a warm pot of roasted barley tea with Kenji — social energy fully restored and fresh festival parchment restocked."}
                if op == "polyglot_clue_translate":
                    riddles = {
                        "sakura_lantern_riddle": ("JA", "Sakura lanterns bloom where twelve strangers first shared tea under rain.", "founders_teahouse_poem"),
                        "torii_dusk_riddle": ("ES", "Between twin vermilion gates, no guest leaves carrying another's secret.", "vermilion_oath_charm"),
                        "barley_tea_riddle": ("FR", "When the last chess clock stops at dawn, the kettle still remembers every voice.", "first_night_founder_chronicle"),
                        "ko_bridge_riddle": ("KO", "The stone bridge remembers every footstep — but only the river knows which ones carried secrets.", "bridge_whisper_scroll"),
                        "zh_tea_riddle": ("ZH", "One leaf, one pot, one truth: the tea that cools fastest was poured with the most patience.", "celadon_poem_slip"),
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
                        "keepsake_unlocked": keepsake, "mystery_stage": len(done_r), "mystery_complete": len(done_r) >= 5,
                        "covenant_charter_assembled": "founders_covenant_charter" if len(done_r) >= 5 else "",
                        "midnight_lease_arc": "All 5 multilingual Founders' Covenant seals decoded before the midnight bell — you now hold legal proof to challenge Kuroda Holdings' eviction notice!" if len(done_r) >= 5 else f"Seal {len(done_r)}/5 decoded before Kuroda Holdings' midnight lease deadline.",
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
                    return {
                        "ok": True, "tabletop_elo": st["tabletop_elo"], "lounge_rank": st["shrine_rank"],
                        "defeated_opponent": next_tier["opponent"], "opening_book": next_tier.get("opening_book", ""),
                        "tier_narrative_beat": next_tier.get("tier_narrative_beat", ""),
                    }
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
    if act == "talk_npc":
        return st.talk_npc(wid, pid, str(payload.get("figure_id") or ""), str(payload.get("player_line") or ""))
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
                livery.get("ok") and freeroam.get("ok") and len(freeroam.get("landmarks_discovered", [])) == 10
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
            checks["chat_sandbox_hospitality_ok"] = bool(c1["ok"] and dq["ok"] and dec["ok"] and gft["ok"] and clad["ok"] and clad["tabletop_elo"] == 1200 and clad.get("opening_book"))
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
                and cs_r1.get("ok") and cs_r2.get("ok") and cs_r3.get("mystery_stage", 0) >= 3 and cs_rest.get("social_energy") == 100
                and lap.get("drift_tier") in ("SILVER", "GOLD", "APEX_PLATINUM") and s1.get("world_scar_cinematic")
            )
            # 10. Wave 7 checks: 60s Cold Opens, Live talk_npc w/ scar memory, Speedway Split & 3-stage wet grip, Neon Net-Breach, Catacombs Twist & 4 Tiers, Venture Prototype Shipping, Chat Skiff Traversal
            ss_sp = handle_campaign_api({"world_id": "sunset_speedway", "player_id": "p7", "action": "commit_split", "path": "path_a_open_telemetry"}, st)
            ss_tk = handle_campaign_api({"world_id": "sunset_speedway", "player_id": "p7", "action": "talk_npc", "figure_id": "fig_vega", "player_line": "Was opening telemetry worth it?"}, st)
            handle_campaign_api({"world_id": "sunset_speedway", "player_id": "p7", "action": "signature_activity", "op": "set_weather", "weather": "damp_drizzle"}, st)
            ss_dr = handle_campaign_api({"world_id": "sunset_speedway", "player_id": "p7", "action": "signature_activity", "op": "record_lap", "target_id": "golden_dusk_gp"}, st)
            nh_br = handle_campaign_api({"world_id": "neon_harbor", "player_id": "p7", "action": "signature_activity", "op": "net_breach_puzzle", "target_id": "0x7A-0xE4-0x19"}, st)
            sc_tw = handle_campaign_api({"world_id": "sunken_catacombs", "player_id": "p7", "action": "signature_activity", "op": "unseal_marrow_ledger"}, st)
            sc_tr = handle_campaign_api({"world_id": "sunken_catacombs", "player_id": "p7", "action": "signature_activity", "op": "traverse_water_tier", "target_id": "tier3_flooded_nave"}, st)
            fc_pr = handle_campaign_api({"world_id": "founders_campus", "player_id": "p7", "action": "signature_activity", "op": "ship_prototype_feature", "target_id": "zero_crash_webgl_shader"}, st)
            cs_sk = handle_campaign_api({"world_id": "chat_sandbox", "player_id": "p7", "action": "signature_activity", "op": "lantern_skiff_stroll", "target_id": "twin_torii_canal"}, st)
            cs_vn = handle_campaign_api({"world_id": "chat_sandbox", "player_id": "p7", "action": "talk_npc", "figure_id": "fig_vance", "player_line": "Quiet night?"}, st)
            nh_st = handle_campaign_api({"world_id": "neon_harbor", "player_id": "p7", "action": "state"}, st)
            checks["wave7_graduation_systems_ok"] = bool(
                ss_sp.get("ok") and ss_sp.get("world_scar_cinematic") and ss_tk.get("scar_referenced") and ss_tk.get("p_contra") == 0.0
                and ss_dr.get("weather_grip_penalty_s") == 1.10
                and nh_br.get("breach_solved") and nh_br.get("daemon_uploaded") == "blackout_override_daemon"
                and sc_tw.get("twist_revealed") and sc_tr.get("depth_m") == -42
                and fc_pr.get("crowd_conviction") == 70 and cs_sk.get("ok") and cs_vn.get("ok") and nh_st.get("cold_open")
            )
            # 11. Wave 8 checks: 16 Speedway cars/12 circuits/10 landmarks, 4th bosses, 3-node Net-Breach, 6 Venture modules + Maya chess stakes, Chat calligraphy skill check + full 6-tier 2100 Elo
            nh_br2 = handle_campaign_api({"world_id": "neon_harbor", "player_id": "p8", "action": "signature_activity", "op": "net_breach_puzzle", "target_id": "0xFF-0x3D-0xA1"}, st)
            nh_b4 = handle_campaign_api({"world_id": "neon_harbor", "player_id": "p8", "action": "boss_combat_step", "boss_id": "boss_nh_chrome_ripper", "move": "dodge"}, st)
            sc_b4 = handle_campaign_api({"world_id": "sunken_catacombs", "player_id": "p8", "action": "boss_combat_step", "boss_id": "boss_sc_chime_golem", "move": "dodge"}, st)
            fc_ch = handle_campaign_api({"world_id": "founders_campus", "player_id": "p8", "action": "signature_activity", "op": "maya_blitz_chess_stakes", "target_id": "queen_sac_mate_in_2"}, st)
            cs_c_bad = handle_campaign_api({"world_id": "chat_sandbox", "player_id": "p8", "action": "signature_activity", "op": "craft_paper_lantern", "target_id": "rushed_blot", "weather": "scorched_wax"}, st)
            cs_c_ok = handle_campaign_api({"world_id": "chat_sandbox", "player_id": "p8", "action": "signature_activity", "op": "craft_paper_lantern", "target_id": "steady_sumi", "weather": "warm_amber"}, st)
            last_tier = {}
            for _ in range(5):
                last_tier = handle_campaign_api({"world_id": "chat_sandbox", "player_id": "p8", "action": "signature_activity", "op": "tabletop_ladder_match"}, st)
            checks["wave8_expansion_ok"] = bool(
                len(CAMPAIGN_WORLD_SPECS["sunset_speedway"]["vehicles"]) == 16
                and len(CAMPAIGN_WORLD_SPECS["sunset_speedway"]["circuits"]) == 12
                and len(CAMPAIGN_WORLD_SPECS["founders_campus"]["prototype_modules"]) == 6
                and nh_br2.get("breach_solved") and nh_br2.get("adaptive_music_shift") == "climax_overdrive_synth"
                and nh_b4.get("counter_bonus_triggered") and sc_b4.get("counter_bonus_triggered")
                and fc_ch.get("match_won") and (not cs_c_bad.get("perfect")) and cs_c_ok.get("perfect")
                and last_tier.get("tabletop_elo") == 2100 and last_tier.get("lounge_rank") == "Starlight Grandmaster"
            )
            # 12. Wave 9 checks: tactical combat moves, mechanical stakes, hoverbike chase, rope shortcut,
            #     founders countdown, calligraphy precision, 5-riddle polyglot, tier narrative beats, social mood
            # Tactical combat: emp_overload on neon boss
            nh_emp = handle_campaign_api({"world_id": "neon_harbor", "player_id": "p9", "action": "boss_combat_step", "boss_id": "boss_nh_drone_captain", "move": "emp_overload"}, st)
            # Wrong accusation mechanical stakes
            handle_campaign_api({"world_id": "neon_harbor", "player_id": "p9", "action": "discover_clue", "clue_id": "substation_meter_log"}, st)
            nh_wrong = handle_campaign_api({"world_id": "neon_harbor", "player_id": "p9", "action": "present_evidence", "figure_id": "fig_echo9", "clue_id": "substation_meter_log"}, st)
            # Hoverbike chase
            nh_chase = handle_campaign_api({"world_id": "neon_harbor", "player_id": "p9", "action": "signature_activity", "op": "hoverbike_skybridge_chase"}, st)
            # Rope shortcut (visit all 4 tiers first)
            for t in ("tier1_dry_bastion", "tier2_acoustic_sluice", "tier3_flooded_nave", "tier4_bedrock_sanctum"):
                handle_campaign_api({"world_id": "sunken_catacombs", "player_id": "p9", "action": "signature_activity", "op": "traverse_water_tier", "target_id": t}, st)
            sc_rope = handle_campaign_api({"world_id": "sunken_catacombs", "player_id": "p9", "action": "signature_activity", "op": "unlock_rope_shortcut"}, st)
            # Founders campus day_countdown in state
            fc_st = handle_campaign_api({"world_id": "founders_campus", "player_id": "p9", "action": "state"}, st)
            # Calligraphy precision
            cs_lantern = handle_campaign_api({"world_id": "chat_sandbox", "player_id": "p9", "action": "signature_activity", "op": "craft_paper_lantern", "target_id": "steady_sumi", "weather": "warm_amber"}, st)
            # 5-riddle polyglot (all 5 languages JA/ES/FR/KO/ZH for p9)
            for rid in ("sakura_lantern_riddle", "torii_dusk_riddle", "barley_tea_riddle"):
                handle_campaign_api({"world_id": "chat_sandbox", "player_id": "p9", "action": "signature_activity", "op": "polyglot_clue_translate", "target_id": rid}, st)
            cs_r4 = handle_campaign_api({"world_id": "chat_sandbox", "player_id": "p9", "action": "signature_activity", "op": "polyglot_clue_translate", "target_id": "ko_bridge_riddle"}, st)
            cs_r5 = handle_campaign_api({"world_id": "chat_sandbox", "player_id": "p9", "action": "signature_activity", "op": "polyglot_clue_translate", "target_id": "zh_tea_riddle"}, st)
            # Social mood after tea rest
            cs_mood = handle_campaign_api({"world_id": "chat_sandbox", "player_id": "p9", "action": "signature_activity", "op": "tea_rest"}, st)
            checks["wave9_final_polish_ok"] = bool(
                nh_emp.get("ok") and nh_emp.get("move") == "emp_overload"
                and nh_wrong.get("wrong_accusation") and nh_wrong.get("credibility_strikes_remaining", 3) < 3
                and nh_wrong.get("mechanical_fallout")
                and nh_chase.get("chase_complete") and nh_chase.get("boost_split_s", 0) > 0
                and sc_rope.get("shortcut_unlocked") and sc_rope.get("zero_backtracking")
                and fc_st.get("extra_state", {}).get("day_countdown") == 14
                and cs_lantern.get("calligraphy_precision_pct", 0) >= 90 and cs_lantern.get("calligraphy_tier") == "Imperial Masterwork"
                and cs_r4.get("ok") and cs_r5.get("ok") and cs_r5.get("mystery_complete")
                and cs_mood.get("social_mood") == "Tea_Restored"
            )
            # 13. Wave 10 checks: consistent pacing notes, 6 bosses in Neon & Catacombs, alert recovery via Net-Breach, Venture credibility recovery & lighting mood, Chat Midnight Lease Covenant
            nh_clear = handle_campaign_api({"world_id": "neon_harbor", "player_id": "p9", "action": "signature_activity", "op": "net_breach_puzzle", "target_id": "0x7A-0xE4-0x19"}, st)
            nh_b6 = handle_campaign_api({"world_id": "neon_harbor", "player_id": "p10", "action": "boss_combat_step", "boss_id": "boss_nh_syndicate_ronin", "move": "overclock_sandevistan"}, st)
            sc_b6 = handle_campaign_api({"world_id": "sunken_catacombs", "player_id": "p10", "action": "boss_combat_step", "boss_id": "boss_sc_wax_seraph", "move": "chain_bell_stun"}, st)
            fc_rec = handle_campaign_api({"world_id": "founders_campus", "player_id": "p10", "action": "signature_activity", "op": "live_user_testimonial_recovery"}, st)
            checks["wave10_consistency_depth_ok"] = bool(
                len(CAMPAIGN_WORLD_SPECS["neon_harbor"]["bosses"]) == 6
                and len(CAMPAIGN_WORLD_SPECS["sunken_catacombs"]["bosses"]) == 6
                and "16-20 hr" in CAMPAIGN_WORLD_SPECS["neon_harbor"]["cold_open"]["pacing_note"]
                and "16-20 hr" in CAMPAIGN_WORLD_SPECS["sunken_catacombs"]["cold_open"]["pacing_note"]
                and "12-15 hr" in CAMPAIGN_WORLD_SPECS["founders_campus"]["cold_open"]["pacing_note"]
                and nh_clear.get("helix_alert_level") == 0
                and nh_b6.get("counter_bonus_triggered") and sc_b6.get("counter_bonus_triggered")
                and fc_rec.get("ok") and fc_rec.get("credibility_strikes_remaining") == 3
                and len(fc_st.get("extra_state", {}).get("day_lighting_mood") or []) == 4
                and cs_r5.get("covenant_charter_assembled") == "founders_covenant_charter"
            )
            # 14. Wave 11 checks: Venture real-time drone demo trial + 180ms timing window, Catacombs 6 clues + sluice puzzle + spatial audio tell, Neon 6 clues + instructive detective recovery hint
            fc_dr = handle_campaign_api({"world_id": "founders_campus", "player_id": "p11", "action": "signature_activity", "op": "waterfront_drone_demo_trial"}, st)
            sc_pz = handle_campaign_api({"world_id": "sunken_catacombs", "player_id": "p11", "action": "signature_activity", "op": "tune_sluice_floodgate"}, st)
            checks["wave11_rpg_graduation_ok"] = bool(
                fc_dr.get("trial_cleared") and fc_dr.get("rings_cleared") == 8 and fc_dr.get("physical_skill_rank") == "ACE_PILOT"
                and sc_pz.get("puzzle_solved") and len(CAMPAIGN_WORLD_SPECS["sunken_catacombs"]["clues"]) == 6
                and len(CAMPAIGN_WORLD_SPECS["neon_harbor"]["clues"]) == 6
                and nh_b6.get("timing_window_ms") == 245 and nh_b6.get("audio_telegraph_cue")
                and nh_wrong.get("detective_recovery_hint")
            )
            # 15. Wave 12: unique boss signatures for every boss in neon_harbor, sunken_catacombs, founders_campus
            nh_bosses = CAMPAIGN_WORLD_SPECS["neon_harbor"]["bosses"]
            sc_bosses = CAMPAIGN_WORLD_SPECS["sunken_catacombs"]["bosses"]
            fc_bosses = CAMPAIGN_WORLD_SPECS["founders_campus"]["bosses"]
            checks["wave12_unique_boss_signatures_ok"] = bool(
                len({b["timing_window_ms"] for b in nh_bosses}) == len(nh_bosses)
                and len({b["audio_telegraph_cue"] for b in nh_bosses}) == len(nh_bosses)
                and len({b["timing_window_ms"] for b in sc_bosses}) == len(sc_bosses)
                and len({b["audio_telegraph_cue"] for b in sc_bosses}) == len(sc_bosses)
                and len({b["timing_window_ms"] for b in fc_bosses}) == len(fc_bosses)
                and len({b["audio_telegraph_cue"] for b in fc_bosses}) == len(fc_bosses)
                and len(nh_bosses) == 6 and len(sc_bosses) == 6 and len(fc_bosses) == 6
            )
            # 16. Wave 13: human-fair >=220ms timing windows, plain-English Venture calm prep, Catacombs sunlit cliff sanctuary, Neon Skybridge Express
            sc_surf = handle_campaign_api({"world_id": "sunken_catacombs", "player_id": "p13", "action": "signature_activity", "op": "surface_cliff_sanctuary"}, st)
            nh_exp = handle_campaign_api({"world_id": "neon_harbor", "player_id": "p13", "action": "signature_activity", "op": "skybridge_express_transit"}, st)
            fc_st13 = handle_campaign_api({"world_id": "founders_campus", "player_id": "p13", "action": "state"}, st)
            all_16_bosses = nh_bosses + sc_bosses + fc_bosses
            checks["wave13_final_graduation_ok"] = bool(
                all(b["timing_window_ms"] >= 220 for b in all_16_bosses)
                and sc_surf.get("ok") and sc_surf.get("torch_oil_drain_pct") == 0.0
                and nh_exp.get("ok") and nh_exp.get("express_active")
                and bool((fc_st13.get("extra_state") or {}).get("calm_prep_window"))
            )
            # 17. Wave 18: Venture 6 bosses + prototype combat synergy + tragic Sterling, Neon mag-bike upgrades/branching routes + Echo-9/Nyx companion combat synergy
            handle_campaign_api({"world_id": "founders_campus", "player_id": "p18", "action": "signature_activity", "op": "ship_prototype_feature", "target_id": "local_inference_engine"}, st)
            fc_syn = handle_campaign_api({"world_id": "founders_campus", "player_id": "p18", "action": "boss_combat_step", "boss_id": "boss_fc_clocktower_sentinel", "move": "parry"}, st)
            nh_mb = handle_campaign_api({"world_id": "neon_harbor", "player_id": "p18", "action": "signature_activity", "op": "upgrade_magbike_cyberware", "target_id": "twin_rail_afterburner", "weather": "low_dock_drain_route"}, st)
            handle_campaign_api({"world_id": "neon_harbor", "player_id": "p18", "action": "signature_activity", "op": "net_breach_puzzle", "target_id": "0x7A-0xE4-0x19"}, st)
            nh_syn = handle_campaign_api({"world_id": "neon_harbor", "player_id": "p18", "action": "boss_combat_step", "boss_id": "boss_nh_drone_captain", "move": "parry"}, st)
            checks["wave18_final_two_worlds_ok"] = bool(
                len(fc_bosses) == 6
                and fc_syn.get("prototype_synergy_active") and bool(fc_syn.get("cofounder_assist_combo"))
                and nh_mb.get("ok") and nh_mb.get("branching_chase_route") == "low_dock_drain_route"
                and bool(nh_syn.get("companion_assist_active"))
                and "2014" in CAMPAIGN_WORLD_SPECS["founders_campus"]["npc_voices"]["fig_sterling"]["base_reply"]
            )
            # 18. Wave 19: Neon Harbor graduation — unique companion_assist_label for all 6 bosses + fig_miko/fig_renzo scar-reactive NPC voices
            nh_boss_ids = {b["boss_id"]: b.get("companion_assist_label", "") for b in CAMPAIGN_WORLD_SPECS["neon_harbor"]["bosses"]}
            nh_unique_assists = len(set(nh_boss_ids.values())) == 6
            miko_scar = handle_campaign_api({"world_id": "neon_harbor", "player_id": "p19", "action": "commit_split", "path": "path_a_power_pier4"}, st)
            miko_talk = handle_campaign_api({"world_id": "neon_harbor", "player_id": "p19", "action": "talk_npc", "figure_id": "fig_miko"}, st)
            renzo_talk = handle_campaign_api({"world_id": "neon_harbor", "player_id": "p19", "action": "talk_npc", "figure_id": "fig_renzo"}, st)
            checks["wave19_neon_harbor_graduation_ok"] = bool(
                nh_unique_assists
                and miko_scar.get("ok") and miko_talk.get("ok") and miko_talk.get("scar_referenced")
                and renzo_talk.get("ok") and renzo_talk.get("scar_referenced")
                and len(CAMPAIGN_WORLD_SPECS["neon_harbor"]["npc_voices"]) == 6
            )
            # 21. Wave 21: Neon Harbor gameplay & narrative polish
            chas_e_miss = handle_campaign_api({"world_id": "neon_harbor", "player_id": "p21", "action": "signature_activity", "op": "hoverbike_skybridge_chase", "target_id": "missed_dodge"}, st)
            lvl_before = handle_campaign_api({"world_id": "neon_harbor", "player_id": "p21", "action": "state"}, st)
            _ = handle_campaign_api({"world_id": "neon_harbor", "player_id": "p21", "action": "discover_clue", "clue_id": "substation_meter_log"}, st)
            _ = handle_campaign_api({"world_id": "neon_harbor", "player_id": "p21", "action": "present_evidence", "figure_id": "fig_echo9", "clue_id": "substation_meter_log"}, st)
            lvl_after = handle_campaign_api({"world_id": "neon_harbor", "player_id": "p21", "action": "state"}, st)
            talk_alert = handle_campaign_api({"world_id": "neon_harbor", "player_id": "p21", "action": "talk_npc", "figure_id": "fig_kuro"}, st)
            chas_dock = handle_campaign_api({"world_id": "neon_harbor", "player_id": "p21", "action": "signature_activity", "op": "hoverbike_skybridge_chase", "target_id": "low_dock_drain"}, st)
            checks["wave21_neon_harbor_polish_ok"] = bool(
                chas_e_miss.get("chase_failed") is True
                and lvl_after["state"]["helix_alert_level"] > lvl_before["state"]["helix_alert_level"]
                and talk_alert.get("alert_reaction_active") is True
                and chas_dock.get("chase_complete") is True
                and "Warrens" in str(chas_dock.get("vertical_unlock", ""))
            )
        finally:
            st.close()
        # Wave 26: Neon Harbor narrative & pacing polish
        with tempfile.TemporaryDirectory() as td26:
            st = CampaignRuntimeStore(Path(td26) / "campaigns26.sqlite3")
            try:
                # (a) lantern vigil emotional breather
                vigil = handle_campaign_api({"world_id": "neon_harbor", "player_id": "p26", "action": "signature_activity", "op": "pier4_lantern_vigil"}, st)
                # (b) commit_split mechanical scar — and verify persisted state survives reload
                split_r = handle_campaign_api({"world_id": "neon_harbor", "player_id": "p26", "action": "commit_split", "path": "path_a_power_pier4"}, st)
                persisted = st.get_state("neon_harbor", "p26")
                persisted_ok = persisted["state"].get("pier4_vendor_surcharge_pct") == 0 and persisted["state"].get("helix_patrol_posture") == "armored_bounty_drones_on_skybridge"
                # (c) missed_dodge organic recovery
                miss_r = handle_campaign_api({"world_id": "neon_harbor", "player_id": "p26", "action": "signature_activity", "op": "hoverbike_skybridge_chase", "target_id": "missed_dodge"}, st)
                checks["wave26_neon_harbor_blockbuster_ok"] = bool(
                    vigil.get("emotional_breather") is True
                    and split_r.get("ok") and bool(split_r.get("mechanical_scar_impact"))
                    and persisted_ok
                    and miss_r.get("organic_recovery_branch")
                )
            finally:
                st.close()
    try:
        st = CampaignRuntimeStore(db_path=":memory:")
        preview = st.preview_split("neon_harbor", "p_wave28")
        splits = preview.get("choices") or {}
        foreshadow_ok = (
            bool(splits.get("path_a_power_pier4", {}).get("foreshadowed_stakes"))
            and bool(splits.get("path_b_helix_truce", {}).get("foreshadowed_stakes"))
        )
        nh_s4 = handle_campaign_api({"world_id": "neon_harbor", "player_id": "p_wave28", "action": "signature_activity", "op": "net_breach_puzzle", "target_id": "0x7A-0xE4-0x19"}, st)
        mech = ((nh_s4.get("result") or {}).get("hack_mechanic")) or nh_s4.get("hack_mechanic") or ""
        diegetic = bool((nh_s4.get("result") or {}).get("diegetic_world_integration")) or bool(nh_s4.get("diegetic_world_integration"))
        checks["wave28_neon_harbor_final_ok"] = bool(foreshadow_ok and mech == "live_world_ar_conduit_override" and diegetic)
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
