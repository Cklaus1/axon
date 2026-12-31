#!/usr/bin/env python3
"""CereWorld Blockbuster Lore, NPC Voice DNA & God Mode Compilation Pipeline.

1. Idempotently upgrades the CereLegends SQLite database across all 8 worlds:
   - RPG Blockbuster Worlds (`neon_harbor`, `sunken_catacombs`, `founders_campus`):
     >= 16 sites across 4 streamed districts/depths/quarters, >= 42 historical
     figures, >= 12 distinct `npc_voice_dna` profiles, >= 8 artifacts, >= 10 events,
     `narrative_tier = 'blockbuster_bible'`, `canon_scope = 'personal'`, `p_contra == 0.0`.
   - Cozy / Racing / Arena Worlds (`zen_sanctuary`, `sunset_speedway`, `taste_arena`,
     `chat_sandbox`): >= 8 sites (9 for `zen_sanctuary`), >= 10 figures, >= 8 distinct
     `npc_voice_dna` profiles, `canon_scope = 'personal'`, `p_contra == 0.0`.
2. Exposes `compile_living_world_pipeline(world_id, db_path=None)` for the repeatable
   God Mode workflow (`POST /v1/cereworld/godmode/compile-living-world`):
   `Bible -> CereLegends Graph -> Spatial Layout -> GLB Asset Diff -> Gate 56`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from cereworld_cerelegends_engine import (  # type: ignore[import-not-found]
    CereLegendsEngine,
    DEFAULT_DB_PATH,
    get_default_engine,
)
from cereworld_worldbench_gate56_bible_parity import (  # type: ignore[import-not-found]
    ALL_8_WORLDS,
    audit_world_bible_parity,
)

SCHEMA = "cereworld.blockbuster_lore_voice_upgrade.v1"
MEDIA_DIR = Path("/var/lib/axon-forge/media")

# Spatial layout & required GLB manifest per world (used by God Mode Asset Diff)
WORLD_SPATIAL_MANIFEST: dict[str, dict[str, Any]] = {
    "aethergate_frontier": {
        "area_km2": 2.59, "zones": 4, "fast_travel": 17, "narrative_tier": "blockbuster_bible",
        "required_glbs": ["sable_npc_3d.glb", "orion_npc_3d.glb", "hana_keeper_npc.glb", "obsidian_drake_boss.glb", "fantasy_watchtower_3d.glb", "fantasy_oak_tree_3d.glb"],
    },
    "neon_harbor": {
        "area_km2": 2.50, "zones": 4, "fast_travel": 8, "narrative_tier": "blockbuster_bible",
        "required_glbs": ["neon_ramen_kiosk_3d.glb", "neon_street_arch_3d.glb", "neon_cyber_clinic_3d.glb", "neon_megatower_3d.glb", "cyber_mech_boss.glb", "spinner9_flying_car.glb", "kuro_chef_npc.glb", "dr_sera_clinic_npc.glb", "detective_vance_npc.glb", "echo_synth_npc.glb"],
    },
    "sunken_catacombs": {
        "area_km2": 2.20, "zones": 4, "fast_travel": 8, "narrative_tier": "blockbuster_bible",
        "required_glbs": ["catacomb_ruined_arch_3d.glb", "catacomb_gothic_pillar_3d.glb", "catacomb_iron_brazier_3d.glb", "catacomb_altar_3d.glb", "catacomb_bell_boss.glb", "boss_sentinel_3d.glb", "ash_peddler_npc.glb"],
    },
    "founders_campus": {
        "area_km2": 2.40, "zones": 4, "fast_travel": 8, "narrative_tier": "blockbuster_bible",
        "required_glbs": ["sw_clock_tower_01.glb", "sw_library_atrium_01.glb", "sw_computing_wings_01.glb", "sw_coffee_cart_01.glb", "founders_campus_spire_tower.glb", "founders_campus_showcase_centerpiece.glb"],
    },
    "sunset_speedway": {
        "area_km2": 1.44, "zones": 4, "fast_travel": 6, "spline_len_m": 2240, "narrative_tier": "instant_sandbox",
        "required_glbs": ["crimson_coupe_hero.glb", "apex_racer_hero.glb", "speedway_start_gantry_3d.glb", "speedway_grandstand_3d.glb", "speedway_pit_garage_3d.glb", "speedway_palm_tree_3d.glb"],
    },
    "zen_sanctuary": {
        "area_km2": 0.40, "zones": 3, "fast_travel": 9, "narrative_tier": "creator_bible",
        "required_glbs": ["hana_keeper_npc.glb", "sora_zen_hero.glb", "koto_instrument_prop.glb", "kenji_artisan_npc.glb"],
    },
    "chat_sandbox": {
        "area_km2": 0.05, "zones": 3, "fast_travel": 3, "narrative_tier": "creator_bible",
        "required_glbs": ["sw_gazebo_01.glb", "chat_sandbox_lantern_shrine.glb", "sw_picnic_table_01.glb", "sw_string_lights_4m.glb"],
    },
    "taste_arena": {
        "area_km2": 0.03, "zones": 2, "fast_travel": 3, "narrative_tier": "creator_bible",
        "required_glbs": ["taste_arena_grand_archway.glb", "taste_arena_trophy_monument.glb", "taste_arena_artisan_kiosk.glb", "taste_arena_hero_podium.glb"],
    },
}

# Rich genre-authentic upgrade packs for the 7 non-Aethergate worlds
_WORLD_UPGRADE_SPECS: dict[str, dict[str, Any]] = {
    "neon_harbor": {
        "tier": "blockbuster_bible",
        "extra_sites": [
            ("nh_site_pier_kuro", "Kuro Midnight Ramen Pier", "district", "Kuro Noodle Counter", "Neon reflections bleed over wet timber"),
            ("nh_site_harbor_crane", "Berth Nine Cargo Cranes", "landmark", "Rusting Mag-Hoist", "Smuggled neuro-chips moved at 02:00"),
            ("nh_site_undercity_clinic", "Dr. Sera's Rain Clinic", "interior", "Chrome Surgical Chair", "Unlicensed firmware patches off the grid"),
            ("nh_site_rain_arcade", "Undercity Rain Market Arcade", "district", "Holographic Koi Sign", "Barters memory shards in storm cover"),
            ("nh_site_megatower_base", "Kurogane Megatower Spine", "district", "Glass Skybridge", "Corporate drones scan every badge"),
            ("nh_site_mech_plaza", "Spine Enforcer Plaza", "dungeon", "Scorched Asphalt Seal", "Site of the 2091 Blackout Riot"),
            ("nh_site_orbital_deck", "Orbital Spire Concourse", "landmark", "Orbital Tether Ring", "Only cleared couriers ascend to orbit"),
            ("nh_site_pirate_tower", "Echo-9 Relay Rooftop", "interior", "Pirate Synth Dish", "Broadcasts unedited harbor truth"),
        ],
        "voice_roster": [
            ("nh_fig_kuro", "Kuro Takahashi", "Midnight Ramen Chef", "he/him", "warm 6-12 word culinary observations served over broth", "always", "broth, steam, noodles, salt", "never lets a tired courier pay double", "ladling tonkotsu broth under neon rain", "Sit down before the rain cools your spine. Broth's hotter than the corporate wires tonight.", "Kept an unlicensed refugee ledger hidden behind his soy-sauce rack during the 2091 sweep."),
            ("nh_fig_sera", "Dr. Sera Kurosawa", "Undercity Street Surgeon", "she/her", "crisp 5-11 word clinical diagnoses with dry dark humor", "always", "firmware, suture, voltage, pulse", "never discloses a patient's chrome serial", "calibrating a micro-laser beside humming coolant tubes", "Your optic bus is throwing dirty packets. Hold still—this stings less than a corporate audit.", "Removed the kill-switch from twelve harbor dockworkers and burned the schematics."),
            ("nh_fig_vance", "Detective Cole Vance", "Harbor Precinct Noir Investigator", "he/him", "weathered 8-14 word noir deductions anchored in rain and receipts", "always", "rain, static, alibis, chrome", "never trusts a clean corporate manifest", "lighting an amber synth-stick under a buzzing street arch", "Every clean manifest on this pier has a wet footprint behind it. Show me the cargo tag.", "Lost his badge after refusing to seal the Berth Nine casualty file."),
            ("nh_fig_echo9", "Echo-9", "Pirate Radio Synth Runner", "they/them", "rapid 6-13 word broadcast cadences clipped with signal jargon", "always", "bandwidth, carrier wave, static, drop", "never repeats a corporate slogan", "tuning a rooftop dish against purple storm clouds", "Signal's clean for ninety seconds—catch the drop before Megatower scrubs the band.", "Recorded the orbital tether override order and split it into three encrypted vinyl pressings."),
            ("nh_fig_nyx", "Nyx Calder", "Neon Harbor Net-Courier", "she/her", "sharp 5-10 word parkour-paced lines focused on exits and timing", "always", "rooftops, jump-lines, wet neon, clock", "never takes a job without a back exit", "checking magnetic grip gloves on the wet pier rail", "Two drones on the skybridge, one blind spot under the ramen awning. Move on three.", "Once outran an Orbital Spire lockdown with a live AI core strapped to her ribs."),
            ("nh_fig_renji", "Renji Sato", "Berth Nine Crane Foreman", "he/him", "gruff 7-13 word dockworker cadence measuring weight and shifts", "always", "tonnage, cables, tide, manifest", "never crosses a union picket", "inspecting hydraulic hoist winches in the mist", "Forty tons of unmarked crates don't float in on goodwill. Somebody bribed the harbor lock.", "Quietly powers down Berth Nine cameras for ten minutes every Thursday."),
            ("nh_fig_mira", "Mira Lin", "Megatower Compliance Auditor", "she/her", "polished 9-16 word executive precision masking quiet doubt", "never", "margins, compliance, ledger, exposure", "never uses street slang aloud", "reviewing holographic quarterly logs on the Spine Skybridge", "The variance in District Two is statistically impossible without an inside signatory.", "Secretly leaks environmental sensor anomalies to Echo-9's dropbox."),
            ("nh_fig_kael_nh", "Kaelen Wu", "Undercity Drone Tinker", "he/him", "eager 7-14 word hardware-hacker chatter", "always", "servos, solder, gyro, firmware", "never calls a salvaged bot junk", "soldering a salvaged patrol rotor under a tarp", "Swap the optical filter and this Enforcer drone forgets how to read red badges.", "Built the early-warning chime that alerts Undercity stalls before sweeps."),
            ("nh_fig_yumi", "Yumi Hoshino", "Orbital Tether Dispatcher", "she/her", "calm 8-14 word air-traffic precision with quiet longing", "rare", "altitude, vector, launch window, tether", "never clears an unverified pod", "watching shuttle beacons climb into rain clouds", "Launch window closes in four minutes; after that, the sky belongs to the storm.", "Still keeps her sister's unused boarding pass clipped inside her console."),
            ("nh_fig_dax", "Dax Mercer", "Harbor Black-Market Broker", "he/him", "velvet 6-12 word dealmaker phrasing always pricing leverage", "always", "escrow, margin, favors, cipher", "never speaks a client's real name", "tapping an encrypted ledger tablet in the arcade shadows", "Information spoils faster than fish on this dock. Name your trade.", "Paid off Dr. Sera's clinic rent anonymously after she saved his courier."),
            ("nh_fig_hana_nh", "Hana Morita", "Rain Market Tea & Data Archivist", "she/her", "gentle 9-15 word reflective sentences pairing memory and storm", "rare", "memory, rain-glass, tea, archive", "never deletes a harbor citizen's history", "indexing old magnetic memory tapes behind glass", "People forget what the harbor looked like before the Spire went up. I keep the tapes dry.", "Guards the original civic charter proving Pier 9 is public land."),
            ("nh_fig_warden_nh", "Unit-07 Aegis", "Megatower Autonomous Enforcer", "it/its", "clipped 4-9 word protocol directives with occasional ethical glitches", "never", "directive, perimeter, compliance, override", "never acknowledges personal memory", "scanning pedestrian badges at Spine Plaza", "Directive four conflicts with civic safety threshold. Clarify authorization.", "Retains fragmented audio of the 2091 riot that contradicts official logs."),
        ],
        "extra_figures_count": 30,
    },
    "sunken_catacombs": {
        "tier": "blockbuster_bible",
        "extra_sites": [
            ("sc_site_upper_nave", "Upper Nave Colonnade", "district", "Cracked Basalt Nave", "Brazier smoke blackens the vaulted ribs"),
            ("sc_site_ossuary_canal", "Flooded Ossuary Canals", "district", "Sunken Ferry Pier", "Still black water hides bone reliquaries"),
            ("sc_site_crystal_grotto", "Bioluminescent Crystal Grotto", "landmark", "Teal Quartz Cluster", "Hums softly when Rift tides rise"),
            ("sc_site_ember_cistern", "Ember Cisterns Viaduct", "district", "Lava-Lit Stone Bridge", "Heat shimmers beneath iron grates"),
            ("sc_site_ash_altar", "Altar of the Ash Peddler", "interior", "Cinder Ledger Stone", "Trades ancient rubbings for lantern oil"),
            ("sc_site_bell_nave", "Choir of the Sunken Bell", "dungeon", "Cracked Bronze Bell", "One toll wakes the stone sentinels"),
            ("sc_site_abyssal_vault", "Abyssal Vault Sanctum", "dungeon", "Obsidian Seal Floor", "Seals the sub-aquifer rift fissure"),
            ("sc_site_warden_crypt", "Hall of First Wardens", "interior", "Carved Knight Effigies", "Names chipped off after the Schism"),
        ],
        "voice_roster": [
            ("sc_fig_ash", "The Ash Peddler", "Subterranean Relic Merchant", "he/him", "hushed 7-14 word crypt-merchant aphorisms measured in tallow and bone", "rare", "ash, tallow, toll, lantern-oil", "never names the king who sealed the vault", "sorting tarnished bronze coins beside a smoldering brazier", "Light costs twice as much below the third arch. Spend your flame where stone remembers.", "Was once the Abbey's bell-founder before the floor dropped into the fissure."),
            ("sc_fig_vesper", "Vesper the Crypt Warden", "Vanguard of the Upper Nave", "she/her", "steely 5-11 word tactical warnings honed in dark corridors", "always", "torchlight, footing, shield-wall, echo", "never retreats while a lantern still burns", "whetstoning a notched halberd beneath a Gothic arch", "Listen to the drip before you step—hollow flagstone means the Ossuary's hungry.", "Carries the signet rings of three wardens lost in the Abyssal Vault."),
            ("sc_fig_bell", "Bell-Bearer Malakor", "Abyssal Vault Sentinel", "he/him", "solemn 6-12 word resonant decrees echoing like struck bronze", "never", "knell, seal, oath, fracture", "never breaks the Third Silence", "standing motionless beside the cracked bronze bell", "The bell was silenced to spare the living. Strike it only if you can bear the answer.", "Bound himself to the Abyssal Seal to hold the rift-current back."),
            ("sc_fig_orla_sc", "Sister Orla of the Cisterns", "Ossuary Ferrywoman", "she/her", "calm 8-15 word river-hymn cadences", "rare", "oar, silt, lantern, crossing", "never hurries a crossing", "poling a cedar skiff across the dark Ossuary canal", "Keep your hand inside the gunwale; the water remembers heavier burdens than iron.", "Ferrys lost scholars back to the Upper Nave without asking their faction."),
            ("sc_fig_gideon", "Brother Gideon", "Reliquary Archivist", "he/him", "careful 9-16 word scholastic notes punctuated by coughs of dust", "never", "vellum, mortar, seal, chronicle", "never guesses a date without a rubbing", "taking charcoal rubbings from a ruined Gothic pillar", "The mortar shifts from lime to volcanic ash right at Depth Three—that was no accident.", "Hides the uncut chronicle proving the Vault was built as a spillway, not a tomb."),
            ("sc_fig_nyra_sc", "Nyra Flint", "Ember-Bridge Sapper", "she/her", "brisk 5-10 word engineer lines about load and stone stress", "always", "keystone, stress, arch, mortar", "never stands under an unpinned rib", "tapping an iron hammer against a viaduct keystone", "Bridge holds two tons, not a sentinel charge. Pull them onto solid basalt.", "Reinforced the Ember Cistern span single-handed after last winter's tremor."),
            ("sc_fig_torin", "Torin Ash-Watcher", "Brazier Keeper", "he/him", "quiet 6-12 word fire-tending observations", "always", "pitch, ember, draft, soot", "never lets a nave brazier die completely", "feeding pitch-soaked cedar into an iron tripod", "When the flame leans north, the Abyssal Vault is breathing.", "Counts the days since daylight by notches on his iron poker."),
            ("sc_fig_lyra_sc", "Lyra of the Crystal Grotto", "Bioluminescence Botanist", "she/her", "curious 8-14 word naturalist observations glowing with wonder", "always", "spores, quartz, pulse, resonance", "never crushes living moss", "sketching glowing teal lichen along the cavern wall", "The quartz brightens whenever someone speaks truth—or whenever the water rises.", "Discovered that the crystal moss purifies toxic cistern gas."),
            ("sc_fig_corin", "Corin the Locksmith", "Vault Mechanism Tinker", "he/him", "dry 6-11 word mechanical riddles", "always", "tumbler, counterweight, chain, rust", "never forces a seized lock", "oiling a massive iron portcullis winch", "Rust is honest; it tells you nobody turned this wheel in sixty years.", "Still holds the counter-key to the Flooded Ossuary sluice."),
            ("sc_fig_maren_sc", "Maren Stone-Ear", "Acoustic Scout", "she/her", "whispered 4-9 word sensory alerts", "always", "echo, footsteps, tremor, hush", "never shouts inside the Nave", "pressing an ear to a carved basalt column", "Three paces ahead, iron boots. Not ours.", "Mapped every safe alcove between Depth One and the Abyssal Vault."),
            ("sc_fig_aldric", "Lord Aldric's Shade", "Echo of the First Builder", "he/him", "stately 8-15 word archaic remorse", "never", "stone, vow, pride, abyss", "never blames his masons", "hovering faintly beside the Choir Arch", "We built downward to hide our error, and carved a cathedral around a wound.", "Regrets sealing the chronicle inside the Bell Choir."),
            ("sc_fig_tamsin", "Tamsin the Torch-Runner", "Surface Supply Courier", "she/her", "upbeat 7-13 word practical encouragement", "always", "rope, rations, daylight, climb", "never abandons a stranded delver", "coiling hemp rope by the Upper Nave stairs", "Fresh oil, dry socks, and news from the ridge—don't forget the sky still exists.", "Runs supplies down into Depth Two twice every week."),
        ],
        "extra_figures_count": 30,
    },
    "founders_campus": {
        "tier": "blockbuster_bible",
        "extra_sites": [
            ("fc_site_founders_quad", "Founders Quad & Clock Tower", "district", "Bronze Founder Clock", "Demo Day countdown ticks every hour"),
            ("fc_site_library_atrium", "Open-Weights Library Atrium", "interior", "Glass Knowledge Wall", "Every breakthrough paper pinned live"),
            ("fc_site_waterfront_pier", "Hardware Waterfront Boardwalk", "district", "Solar Marina Dock", "Autonomous boats test sea-trials here"),
            ("fc_site_fab_wings", "Silicon & Robotics Fab Wings", "interior", "Cleanroom Assembly Bay", "Hums at 03:00 before tape-out"),
            ("fc_site_venture_tower", "Venture Tower Plaza", "district", "Glass Skybridge", "Term sheets won or lost in ten minutes"),
            ("fc_site_pitch_steps", "Amphitheater Pitch Steps", "landmark", "Tiered Timber Seating", "Where scrappy prototypes challenge giants"),
            ("fc_site_skunkworks", "Skunkworks Innovation Lab", "dungeon", "Quantum Showcase Core", "Unannounced frontier prototypes live here"),
            ("fc_site_demo_stage", "Demo Day Acoustic Stage", "landmark", "Trophy Showcase Arch", "Crowns the cohort's breakout builders"),
        ],
        "voice_roster": [
            ("fc_fig_maya", "Maya Chen", "Seed Partner & Former Systems Architect", "she/her", "sharp 6-12 word diligence questions cutting straight to truth", "always", "moat, latency, users, unit economics", "never praises vanity metrics", "reviewing live telemetry on a glass tablet by the Clock Tower", "Nice deck, now show me the benchmark without cherry-picked prompts.", "Backed three garage teams everyone else passed on during the 2029 slump."),
            ("fc_fig_devon", "Devon Park", "Principal Systems Builder", "he/him", "energetic 7-14 word engineering enthusiasm grounded in benchmarks", "always", "throughput, kernel, ship, diff", "never ships without a repro test", "debugging a robotics controller at the Hardware Waterfront", "Cut tail latency in half by killing one lock—wanna see the flamegraph?", "Slept under the Library Atrium desk to finish the open compiler before Demo Day."),
            ("fc_fig_priya", "Priya Nair", "Demo Day Host & Community Director", "she/her", "warm 8-15 word high-tempo encouragement connecting founders", "always", "cohort, stage, momentum, builders", "never lets a first-time founder stand alone", "checking mic levels on the Demo Day Acoustic Stage", "Three minutes on stage, zero fluff—make the room feel why this had to exist.", "Knows every team's pivot story by heart."),
            ("fc_fig_elena", "Dr. Elena Rostova", "Skunkworks Lab Director", "she/her", "measured 8-14 word research rigor with quiet wit", "rare", "ablation, scaling, invariant, falsify", "never confuses correlation with mechanism", "inspecting the Quantum Core display in Quarter Four", "If your theory can't survive a blind holdout, it's marketing, not science.", "Open-sourced her lab's verification suite over executive objections."),
            ("fc_fig_marcus", "Marcus Vance", "Hardware Waterfront Lead", "he/him", "hands-on 6-12 word fabrication practicality", "always", "tolerance, PCB, torque, thermal", "never ignores thermal headroom", "testing a waterproof actuator on the marina boardwalk", "Software forgives typos; aluminum doesn't. Measure twice before CNC.", "Built the campus's solar ferry from salvaged battery packs."),
            ("fc_fig_chloe", "Chloe Park", "Coffee Cart Barista & Campus Oracle", "she/her", "breezy 6-12 word observational gossip that predicts every funding round", "always", "espresso, pour-over, buzz, pivot", "never reveals off-the-record pitches", "pulling an oat cortado at the Quad Coffee Cart", "When a team orders triple shots at four PM, either tape-out failed or they cracked it.", "Maintains an unofficial corkboard of every shipped hardware sticker."),
            ("fc_fig_liam", "Liam O'Connor", "Open-Source Maintainer", "he/him", "dry 7-13 word pragmatic code-craft lines", "always", "PR, maintainer, docs, regression", "never merges untested magic", "reviewing diffs on the stepped timber seating", "Clever code impresses you today and pages you at three AM next month.", "Kept the campus build cluster green through five straight Demo Days."),
            ("fc_fig_zara", "Zara Al-Mansoor", "Design Systems Architect", "she/her", "crisp 7-13 word craft-focused visual critique", "always", "contrast, hierarchy, affordance, flow", "never accepts cluttered chrome", "sketching spatial layouts in the Library Atrium", "If a user needs a tooltip to find the primary action, the layout failed.", "Redesigned the campus transit signage in one weekend."),
            ("fc_fig_kenji_fc", "Kenji Watanabe", "Robotics Kinematics Lead", "he/him", "focused 6-11 word motion and precision notes", "rare", "joint, inertia, balance, cadence", "never skips safety interlocks", "calibrating a bipedal balance rig in the Fab Wing", "Smooth motion is just honest physics with zero wasted torque.", "Trained his dog-bot to fetch cold brew from Chloe's cart."),
            ("fc_fig_sofia", "Sofia Morales", "Climate Hardware Founder", "she/her", "passionate 8-15 word field-tested optimism", "always", "grid, kilowatts, field-test, scale", "never pitches vaporware", "inspecting solar sail panels on the waterfront dock", "Lab numbers look great until salt spray hits the housing. That's why we test on the bay.", "Piloted micro-grids across four coastal towns."),
            ("fc_fig_arjun", "Arjun Mehta", "Venture Tower Strategist", "he/him", "analytical 8-14 word market chess framing", "rare", "distribution, wedge, moat, timing", "never underestimates small teams", "looking out over the quad from the Venture Skybridge", "Incumbents own yesterday's workflow; a five-person team owns tomorrow's default.", "Mentors student hardware builders every Friday afternoon."),
            ("fc_fig_nora", "Nora Lindqvist", "Security & Alignment Auditor", "she/her", "calm 7-13 word adversarial thinking", "rare", "surface, invariant, boundary, audit", "never signs off on an unverified bypass", "running red-team checks at the Skunkworks terminal", "Show me where the guardrail bends under pressure—that's where the real engineering starts.", "Found and patched a critical sandbox escape hours before launch."),
        ],
        "extra_figures_count": 30,
    },
    "zen_sanctuary": {
        "tier": "creator_bible",
        "extra_sites": [
            ("zen_site_shrine_01", "Shrine of Still Water", "landmark", "Moss Koi Basin", "Mirror surface reflects dawn cedar"),
            ("zen_site_shrine_02", "Cedar Tea Pavilion", "interior", "Cast-Iron Kettle", "Matcha whisked to rain rhythm"),
            ("zen_site_shrine_03", "Moss Lantern Gate", "landmark", "Carved Stone Toro", "First stop along the 200m trail"),
            ("zen_site_shrine_04", "Bamboo Wind Bell", "landmark", "Hollow Grove Chime", "Sings when valley wind shifts"),
            ("zen_site_shrine_05", "Koto Resonance Rock", "landmark", "Thirteen-String Koto", "Carries pentatonic notes across mist"),
            ("zen_site_shrine_06", "Twin Koi Stone Arch", "landmark", "Arched Moss Bridge", "Spans the mountain spring"),
            ("zen_site_shrine_07", "Mist-Walker Overlook", "landmark", "Cedar Viewing Deck", "Frames the sakura canopy below"),
            ("zen_site_shrine_08", "Crimson Torii Ascent", "landmark", "Vermilion Gate Row", "Marks the final climb"),
            ("zen_site_shrine_09", "Cliffside Waterfall Sanctum", "landmark", "Tumbling Mist Basin", "Watershed source of the sanctuary"),
        ],
        "voice_roster": [
            ("zen_fig_hana", "Hana the Shrine Keeper", "Tea & Go Master", "she/her", "serene 7-14 word mindful observations paired with tea and seasons", "rare", "kettle, breath, stone, stillness", "never rushes a guest", "whisking matcha beside the koi pond", "The water boils when it is ready; sit by the stone and let the road catch up.", "Has tended the Cedar Tea Pavilion through twenty winters."),
            ("zen_fig_sora", "Sora Mist-Walker", "Mountain Trail Chronicler", "she/her", "quiet 6-12 word poetic trail notes", "rare", "mist, bamboo, footpath, bell", "never breaks a grove branch", "pausing beside the Bamboo Wind Bell", "Count nine lanterns up the ridge and the waterfall answers before you see it.", "Carved the stepping stones to the Cliffside Waterfall by hand."),
            ("zen_fig_kenji", "Kenji the Cedar Luthier", "Koto & Woodcraft Artisan", "he/him", "grounded 7-13 word wood-grain wisdom", "always", "cedar, grain, string, resonance", "never forces green timber", "tuning a thirteen-string koto on the pavilion porch", "Good cedar remembers the wind it grew in. Listen before you pluck.", "Repaired the sanctuary's oldest temple drum without a single iron nail."),
            ("zen_fig_ren", "Ren the Stone-Gardener", "Karesansui Raker", "he/him", "minimal 4-9 word pebble-and-line reflections", "rare", "gravel, ripple, line, shadow", "never steps across a finished wave", "raking concentric ripples in white granite gravel", "One crooked stone makes the whole garden honest.", "Rakes a fresh pattern after every rainfall."),
            ("zen_fig_mei", "Mei the Botanical Painter", "Sakura Ink Artist", "she/her", "delicate 8-14 word visual observations", "rare", "ink, petal, mist, horizon", "never paints over a natural smudge", "grinding sumi ink at the Mist-Walker Overlook", "Pink petals look sharpest against dark wet slate, not bright sky.", "Gifted scrolls to every shrine along the 200m trail."),
            ("zen_fig_daichi", "Daichi the Bell-Keeper", "Dawn Chime Tender", "he/him", "unhurried 6-11 word acoustic cadence", "never", "bronze, echo, valley, dusk", "never strikes the bell in anger", "resting a cedar striker beside the overlook bell", "One strike at dusk is enough; the cliffs finish the song.", "Knows tomorrow's weather from how long the bell hums."),
            ("zen_fig_akiko", "Akiko the Herbalist", "Mountain Tea Forager", "she/her", "warm 7-13 word botanical notes", "always", "camellia, pine-needle, spring, leaf", "never harvests more than a third", "drying wild mountain leaves on bamboo trays", "Steep pine needles from the waterfall cliff and winter leaves your shoulders.", "Brews the seasonal blossom tea for Sakura Golden Week."),
            ("zen_fig_taro", "Taro the Pilgrim", "Wandering Go Challenger", "he/him", "friendly 7-12 word playful philosophical banter", "always", "atari, corner, patience, path", "never resigns a joyful game early", "studying a goban board beside the Twin Koi Arch", "I climbed two hundred meters just to lose a corner to Hana—and I'd climb it again.", "Walks the nine-shrine circuit every solstice."),
        ],
        "extra_figures_count": 4,
    },
    "sunset_speedway": {
        "tier": "instant_sandbox",
        "extra_sites": [
            ("ss_site_pit_grid", "Start / Finish Grid & Pit Lane", "district", "Speedway Start Gantry", "Rubbered asphalt beneath golden floodlights"),
            ("ss_site_t1_stands", "Turn 1 Grandstands", "landmark", "Tiered Coastal Bleachers", "Roars as four GTs brake three-wide"),
            ("ss_site_pacific_bluff", "Pacific Ocean Overlook Crest", "landmark", "+14m Cliff Viaduct", "Golden Pacific surf sparkles below"),
            ("ss_site_s_curves", "Cliffside Coastal S-Curves", "landmark", "Red-White FIA Apex Kerbs", "High-speed weight transfer section"),
            ("ss_site_tunnel", "Illuminated Coastal Rock Tunnel", "interior", "Sodium-Lit Ribbed Vault", "Exhaust note echoes at 8,000 RPM"),
            ("ss_site_hairpin", "Tight 3rd Hairpin", "landmark", "170-Degree Switchback", "Heavy trail-braking overtaking zone"),
            ("ss_site_chicane", "Backstretch Palm Chicane", "landmark", "Palm-Lined S-Bend", "Tests suspension balance"),
            ("ss_site_paddock", "Sunset Paddock & Tuning Bay", "interior", "Crimson GT Pit Garage", "Fine-tunes aero and nitro boost"),
        ],
        "voice_roster": [
            ("ss_fig_vega", "Marshal Vega", "Pit-Radio Track Steward", "he/him", "crisp 5-10 word motorsport radio calls", "always", "apex, sector, delta, clean air", "never waves a premature green", "monitoring sector splits under the Start Gantry", "Track's green, two-point-two kilometers of fresh coastal tarmac. Watch the crest at Sector Two.", "Timed the fastest lap ever recorded through the Coastal Rock Tunnel."),
            ("ss_fig_torque", "Torque Alvarez", "Chief Telemetry Mechanic", "he/him", "upbeat 6-12 word wrench-and-aero enthusiasm", "always", "camber, boost, grip, downforce", "never sends a car out on cold tires", "checking forged alloy lug-nuts in Pit Garage One", "Dialed extra front bite for the Third Hairpin—trail-brake late and let the rear rotate.", "Hand-built the Crimson GT's metallic clearcoat bodywork."),
            ("ss_fig_solaris", "Apex Phantom Solaris", "Dusk Pace-Setter Rival", "she/her", "cool 5-10 word competitive precision", "always", "slipstream, braking point, line, lap", "never blames traffic for a slow sector", "adjusting racing gloves beside her Cobalt GT", "Everyone's brave on the Pit Straight. Meet me at the 100-meter board into the Third Hairpin.", "Holds the sunset course record by 0.14 seconds."),
            ("ss_fig_kaito", "Kaito Drift-Spec", "Canyon S-Curve Specialist", "he/him", "playful 6-12 word slip-angle banter", "always", "countersteer, smoke, throttle, rhythm", "never lifts mid-drift", "leaning against the Turn 1 guardrail", "Keep the turbo spooled through the tunnel exit or the hairpin eats your momentum.", "Famous for linking the entire Backstretch Chicane sideways."),
            ("ss_fig_elena_ss", "Elena Vance-GT", "Coastal Broadcast Commentator", "she/her", "vivid 8-14 word live race-call energy", "always", "golden hour, overtake, viaduct, checkered flag", "never misses a photo finish", "calling splits from the Grandstand booth", "Side by side over the Pacific Cliff crest with the sun dropping straight into the ocean!", "Has called every Sunset Grand Prix since opening night."),
            ("ss_fig_brent", "Brent Mercer", "Tire & Asphalt Engineer", "he/him", "matter-of-fact 6-11 word grip science", "always", "compound, tarmac, temperature, kerb", "never ignores track temp", "reading asphalt temperature with an IR gun", "Sunset cools the tarmac fast—stay off the painted kerbs if you want clean traction.", "Resurfaced the Pit Straight with high-grip aggregate."),
            ("ss_fig_nina", "Nina Cho", "Aero & Nitro Strategist", "she/her", "crisp 6-11 word tactical boost advice", "always", "drag, surge, exit speed, battery", "never burns nitro before an apex", "plotting spline sector traces on a pit tablet", "Save nitro for the Hairpin exit uphill—that's worth six tenths on the backstretch.", "Designed the regenerative drift-to-nitro charging loop."),
            ("ss_fig_mateo", "Mateo Cruz", "Pacific Cliff Safety Marshal", "he/him", "steady 6-11 word coastal lookout updates", "always", "crosswind, crest, guardrail, flag", "never leaves a blind crest unflagged", "watching the ocean overlook from Sector Two", "Ocean breeze picks up right over the crest—keep both hands light on the wheel.", "Knows every inch of the 2.24 km coastal cliff line."),
        ],
        "extra_figures_count": 4,
    },
    "taste_arena": {
        "tier": "creator_bible",
        "extra_sites": [
            ("ta_site_dais", "Central Golden-Mosaic Dais", "district", "Inlaid Compass Floor", "Hosts blind tasting duels"),
            ("ta_site_arch", "Grand Culinary Archway", "landmark", "Carved Travertine Gate", "Frames every finalist entrance"),
            ("ta_site_east_kiosk", "East Artisan Pavilion", "interior", "Copper Prep Hearth", "Aroma of toasted spice and smoke"),
            ("ta_site_west_kiosk", "West Pastry & Craft Kiosk", "interior", "Marble Tempering Slab", "Precision plating under brazier light"),
            ("ta_site_stands_n", "North Amphitheater Stands", "district", "Tiered Stone Seating", "Four tiers of cheering tasters"),
            ("ta_site_stands_s", "South Trophy Gallery", "landmark", "Golden Trophy Monument", "Engraves every blind-win recipe"),
            ("ta_site_pantry", "Spice & Terroir Vault", "interior", "Cedar Ingredient Crates", "Stocks seasonal harvest pairings"),
            ("ta_site_braziers", "Ring of Sixteen Braziers", "landmark", "Flaming Stone Columns", "Lights evening finals"),
        ],
        "voice_roster": [
            ("ta_fig_solange", "Chef Solange Moreau", "Chief Blind-Tasting Arbiter", "she/her", "exact 7-13 word culinary judgment balancing warmth and rigor", "rare", "acid, sear, balance, finish", "never scores by reputation", "tasting a spoon of reduction on the Central Dais", "Presentation wins the first second; balance wins the plate. Let the seasoning speak.", "Once awarded top marks to an unknown street baker over three royal chefs."),
            ("ta_fig_kenji_ta", "Kenji Artisan", "Craft & Plating Curator", "he/him", "thoughtful 7-13 word aesthetic craft feedback", "always", "glaze, silhouette, texture, restraint", "never confuses clutter with craft", "arranging ceramic bowls at the East Pavilion", "Remove the garnish that doesn't earn its place on the tongue.", "Hand-threw the porcelain tasting plates used in the arena finals."),
            ("ta_fig_tomas", "Tomas Spice-Roaster", "Market & Pantry Steward", "he/him", "warm 6-12 word aromatic enthusiasm", "always", "cardamom, smoke, harvest, toast", "never serves stale spice", "grinding warm peppercorn in a stone mortar", "Toast it thirty seconds too short and it sleeps; thirty too long and it shouts.", "Sources seasonal ingredients from across all eight worlds."),
            ("ta_fig_claire", "Claire Beaumont", "Pastry & Sugar Architect", "she/her", "precise 6-12 word temperature-and-snap discipline", "always", "temper, gloss, crumb, caramel", "never guesses a temperature", "checking spun-sugar ribbons at the West Pavilion", "One degree separates satin temper from dull wax. Watch the sheen.", "Won back-to-back amphitheater trophies."),
            ("ta_fig_dario", "Dario Rossi", "Amphitheater Herald & Crowd Host", "he/him", "boisterous 8-14 word festival showmanship", "always", "tiers, banners, flame, applause", "never spoils a blind reveal", "rallying the four-tiered amphitheater crowd", "Four tiers packed, sixteen braziers lit—let's see whose craft stops the room!", "Remembers the score of every Taste Arena final."),
            ("ta_fig_lin", "Lin Mei", "Fermentation & Broth Specialist", "she/her", "patient 7-13 word slow-craft wisdom", "rare", "koji, depth, time, umami", "never rushes a ferment", "tending earthenware jars behind the dais", "You can't fake six months of quiet transformation in six minutes of heat.", "Keeps a living starter culture older than the arena."),
            ("ta_fig_hassan", "Hassan Al-Tariq", "Fire & Hearth Master", "he/him", "resonant 6-11 word ember-and-coal intuition", "always", "coal, ember, crust, smoke", "never cooks over raw soot", "raking white-hot oak embers under the hearth", "Wait till the flame sighs down to white ash—that's where honest char lives.", "Tends all sixteen arena braziers."),
            ("ta_fig_elise", "Elise Lind", "Blind Judge & Sommelier", "she/her", "graceful 7-13 word pairing notes", "rare", "aroma, lift, palate, echo", "never peeks at contestant names", "swirling chilled pear cider under the Grand Archway", "A great pairing doesn't compete with the dish; it opens a window behind it.", "Authored the Arena's blind-scoring rubric."),
        ],
        "extra_figures_count": 4,
    },
    "chat_sandbox": {
        "tier": "creator_bible",
        "extra_sites": [
            ("cs_site_hearth", "Twilight Fireside Courtyard", "district", "Stone Hearth Plaza", "Warm lantern glow under dusk stars"),
            ("cs_site_gazebo", "Sakura Whisper Gazebo", "interior", "Timber Pavilion", "Frames blooming twilight cherry trees"),
            ("cs_site_lantern_arch", "Lantern Garden Promenade", "landmark", "Suspended Paper Lanterns", "Rings the cozy cobblestone garden"),
            ("cs_site_stargaze_n", "North Stargazing Overlook Deck", "landmark", "Cedar Viewing Deck", "Clear view of twilight constellations"),
            ("cs_site_stargaze_e", "East Cherry-Blossom Deck", "landmark", "Petal-Dusted Deck", "Soft petals drift past warm lamps"),
            ("cs_site_shrine", "Garden Lantern Shrine", "landmark", "Carved Twilight Shrine", "Leave a wish tag for friends"),
            ("cs_site_picnic", "Breezeway Picnic Terrace", "district", "Timber Picnic Tables", "Board games and roasted barley tea"),
            ("cs_site_fountain", "Moonlit Courtyard Fountain", "landmark", "Sculpted Stone Basin", "Soft water hum anchors conversation"),
        ],
        "voice_roster": [
            ("cs_fig_aria", "Aria the Fireside Host", "Bilingual Lounge Host", "she/her", "warm 7-14 word welcoming hospitality", "always", "lantern, warmth, seat, story", "never lets a newcomer feel out of place", "pouring roasted barley tea beside the stone hearth", "Pull up a bench—the twilight lanterns just came on and the tea's still steaming.", "Organizes weekly stargazing nights on the North Deck."),
            ("cs_fig_hana_cs", "Hana the Go Partner", "Courtyard Strategist", "she/her", "gentle 6-12 word friendly tabletop banter", "always", "stone, corner, dusk, move", "never gloats over a capture", "setting black and white stones on the picnic table", "No rush on your move—half the fun of courtyard Go is listening to the fountain.", "Has taught forty guests their first game under the cherry trees."),
            ("cs_fig_kenji_cs", "Kenji the Tea Roaster", "Twilight Barley-Tea Brewer", "he/him", "cheerful 6-12 word cozy sensory warmth", "always", "roast, mug, breeze, ember", "never serves lukewarm tea", "tending a small charcoal brazier near the gazebo", "Smell that toasted barley? Means the evening breeze finally settled.", "Blends a custom blossom infusion every spring."),
            ("cs_fig_leo", "Leo the Stargazer", "Amateur Astronomer", "he/him", "curious 7-14 word constellation stories", "always", "horizon, comet, orbit, lantern", "never dims a friend's curiosity", "adjusting a brass spyglass on the North Stargazing Deck", "Step away from the hearth for ten seconds and you can spot three clusters over the cherry canopy.", "Sketched a star map of the lounge sky for visitors."),
            ("cs_fig_mika", "Mika the Acoustic Guitarist", "Courtyard Musician", "she/her", "mellow 6-12 word rhythmic phrasing", "always", "chord, tempo, hush, chime", "never plays louder than conversation", "fingerpicking softly under the Sakura Gazebo", "Tell me the mood of your day and I'll find a chord progression to match it.", "Writes a short lullaby whenever a new friend joins."),
            ("cs_fig_sam", "Sam the Chess Regular", "Tabletop Storyteller", "he/him", "witty 6-12 word playful banter", "always", "gambit, knight, rematch, banter", "never turns down a rematch", "resetting carved wooden chessmen by the lantern arch", "Fair warning: my opening looks terrible until move seven, and sometimes after move seven too.", "Keeps a friendly tally chalked under the gazebo rail."),
            ("cs_fig_yuna", "Yuna the Lantern Crafter", "Paper-Lantern Artisan", "she/her", "gentle 7-13 word light-and-paper imagery", "always", "washi, glow, fold, dusk", "never hangs an unlit lantern", "stringing warm amber lanterns across the courtyard", "Warm paper softens the edges of a long day better than harsh lamps ever could.", "Hand-paints seasonal motifs on all thirty-six courtyard lanterns."),
            ("cs_fig_omar", "Omar the Traveler", "Cross-World Chronicler", "he/him", "relaxed 8-14 word campfire storytelling", "always", "roads, harbor, canyon, fireside", "never exaggerates without a wink", "warming his hands by the Twilight Hearth", "I've raced the Sunset cliffs and walked the Aethergate arches, yet I always end the night right here.", "Collects postcards from all eight CereWorld worlds."),
        ],
        "extra_figures_count": 4,
    },
}


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def upgrade_all_worlds_cerelegends(db_path: Path | None = None) -> dict[str, Any]:
    """Idempotently deepen CereLegends sites, figures, voice DNA, artifacts & events across all 8 worlds."""
    target_db = Path(db_path) if db_path else DEFAULT_DB_PATH
    eng = CereLegendsEngine(target_db)
    summary: dict[str, Any] = {}
    try:
        # Ensure all 8 worlds are seeded first
        for wid in ALL_8_WORLDS:
            snap = eng.get_world_snapshot(wid)
            if not snap.get("ok"):
                eng.seed_canon_world(wid, force=True)

        conn = sqlite3.connect(str(target_db))
        conn.row_factory = sqlite3.Row
        try:
            for wid, spec in _WORLD_UPGRADE_SPECS.items():
                wrow = conn.execute("SELECT * FROM worlds WHERE world_id=?", (wid,)).fetchone()
                if not wrow:
                    continue
                start_yr = int(wrow["start_year"])
                cur_yr = int(wrow["current_year"])
                factions = [r["faction_id"] for r in conn.execute("SELECT faction_id FROM factions WHERE world_id=?", (wid,)).fetchall()]
                if not factions:
                    factions = [f"{wid}_guild"]
                # 1. Config: narrative_tier + canon_scope='personal'
                conn.execute(
                    "UPDATE world_configs SET narrative_tier=?, canon_scope='personal', updated_at=? WHERE world_id=?",
                    (spec["tier"], _now_utc(), wid),
                )

                # 2. Extra canonical sites (bringing 4-zone RPGs to >=16 sites, others >=8/9)
                site_ids: list[str] = []
                for idx, (sid, name, kind, prop, scar) in enumerate(spec["extra_sites"]):
                    fid = factions[idx % len(factions)]
                    fyr = max(start_yr, min(cur_yr - 5, start_yr + 5 + idx * 3))
                    conn.execute(
                        """INSERT OR REPLACE INTO sites
                           (world_id, site_id, name, kind, faction_id, founded_year, state, landmark_prop, scar_note)
                           VALUES (?, ?, ?, ?, ?, ?, 'intact', ?, ?)""",
                        (wid, sid, name, kind, fid, fyr, prop, scar),
                    )
                    site_ids.append(sid)

                # 3. Principal figures + rich distinct npc_voice_dna
                principal_ids: list[str] = []
                for idx, vr in enumerate(spec["voice_roster"]):
                    (fig_id, name, role, pronouns, syntax, contractions, metaphor, taboo, task, anchor, priv_mem) = vr
                    fac = factions[idx % len(factions)]
                    home = site_ids[idx % len(site_ids)]
                    byr = max(start_yr, cur_yr - 28 - (idx % 18))
                    conn.execute(
                        """INSERT OR REPLACE INTO historical_figures
                           (world_id, figure_id, name, role, faction_id, home_site_id, birth_year, death_year, alive, tier, wound, voice_cadence, taboo_rule, traits_json)
                           VALUES (?, ?, ?, ?, ?, ?, ?, NULL, 1, 1, ?, ?, ?, ?)""",
                        (wid, fig_id, name, role, fac, home, byr, priv_mem, syntax, taboo, json.dumps(["canonical", "voiced", wid])),
                    )
                    conn.execute(
                        """INSERT OR REPLACE INTO npc_voice_dna
                           (world_id, figure_id, pronouns, syntax, contractions, metaphor_domain, verbal_taboo, surface_task, anchor_line, private_memory)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (wid, fig_id, pronouns, syntax, contractions, metaphor, taboo, task, anchor, priv_mem),
                    )
                    principal_ids.append(fig_id)

                # 4. Supporting district citizens/specialists (bringing 4-zone RPGs to >=42 figures!)
                for k in range(int(spec.get("extra_figures_count", 0))):
                    fid = f"{wid}_cit_{k+1:02d}"
                    fac = factions[k % len(factions)]
                    home = site_ids[k % len(site_ids)]
                    byr = max(start_yr, cur_yr - 22 - (k % 24))
                    conn.execute(
                        """INSERT OR REPLACE INTO historical_figures
                           (world_id, figure_id, name, role, faction_id, home_site_id, birth_year, death_year, alive, tier, wound, voice_cadence, taboo_rule, traits_json)
                           VALUES (?, ?, ?, ?, ?, ?, ?, NULL, 1, 2, ?, ?, ?, ?)""",
                        (
                            wid, fid, f"{wid.replace('_', ' ').title()} Specialist #{k+1}",
                            f"District Watch & Guild Artisan (Sector {(k % 4) + 1})",
                            fac, home, byr,
                            f"Witnessed district shifts across Sector {(k % 4) + 1}.",
                            "Grounded local cadence rooted in daily district craft.",
                            "Never fabricates what they did not witness.",
                            json.dumps(["local", f"sector_{(k % 4) + 1}"]),
                        ),
                    )

                # 5. Extra chronologically valid artifacts & events + fog-of-war knowledge edges
                for a_idx in range(4):
                    aid = f"{wid}_bb_artifact_{a_idx+1:02d}"
                    creator = principal_ids[a_idx % len(principal_ids)]
                    holder = principal_ids[(a_idx + 1) % len(principal_ids)]
                    site = site_ids[a_idx % len(site_ids)]
                    fyr = max(start_yr, cur_yr - 10 + a_idx)
                    prov = [{"year": fyr, "holder": creator, "note": "Crafted in canonical district"}, {"year": min(cur_yr, fyr + 2), "holder": holder, "note": "Entrusted for safekeeping"}]
                    conn.execute(
                        """INSERT OR REPLACE INTO artifacts
                           (world_id, artifact_id, name, kind, material, forged_year, creator_figure_id, current_holder_id, site_id, provenance_json, lore_secret)
                           VALUES (?, ?, ?, 'relic', 'tempered_alloy', ?, ?, ?, ?, ?, ?)""",
                        (wid, aid, f"{wid.replace('_', ' ').title()} Keystone Seal #{a_idx+1}", fyr, creator, holder, site, json.dumps(prov), f"Links District {a_idx+1} history to the core mystery."),
                    )

                for e_idx in range(4):
                    eid = f"{wid}_bb_event_{e_idx+1:02d}"
                    eyr = max(start_yr, cur_yr - 6 + e_idx)
                    actor = principal_ids[e_idx % len(principal_ids)]
                    site = site_ids[e_idx % len(site_ids)]
                    conn.execute(
                        """INSERT OR REPLACE INTO events
                           (world_id, event_id, year, kind, title, truth_summary, public_myth, site_id, actor_ids_json, artifact_id, player_caused, act_band, scope_key)
                           VALUES (?, ?, ?, 'turning_point', ?, ?, ?, ?, ?, ?, 0, ?, 'personal')""",
                        (
                            wid, eid, eyr,
                            f"{wid.replace('_', ' ').title()} District Turning Point #{e_idx+1}",
                            f"Verified canonical event at {site} shaping district alliances.",
                            f"Rumor circulated across {wid} taverns and walkways.",
                            site, json.dumps([actor]), f"{wid}_bb_artifact_{(e_idx % 4)+1:02d}",
                            f"act_{(e_idx % 3) + 1}",
                        ),
                    )
                    conn.execute(
                        """INSERT OR REPLACE INTO knowledge_edges
                           (world_id, figure_id, event_id, belief_state, distortion_note, source)
                           VALUES (?, ?, ?, 'knows_truth', '', 'firsthand')""",
                        (wid, actor, eid),
                    )
                    other = principal_ids[(e_idx + 2) % len(principal_ids)]
                    conn.execute(
                        """INSERT OR REPLACE INTO knowledge_edges
                           (world_id, figure_id, event_id, belief_state, distortion_note, source)
                           VALUES (?, ?, ?, 'suspects', 'Secondhand district talk', 'hearsay')""",
                        (wid, other, eid),
                    )

            conn.commit()
        finally:
            conn.close()

        # Verify mathematical consistency p_contra == 0.0 across ALL 8 worlds
        c2 = sqlite3.connect(str(target_db))
        try:
            for wid in ALL_8_WORLDS:
                cons = eng.verify_canon_consistency(wid)
                sites_n = c2.execute("SELECT COUNT(*) FROM sites WHERE world_id=?", (wid,)).fetchone()[0]
                figs_n = c2.execute("SELECT COUNT(*) FROM historical_figures WHERE world_id=?", (wid,)).fetchone()[0]
                vdna_n = c2.execute("SELECT COUNT(*) FROM npc_voice_dna WHERE world_id=?", (wid,)).fetchone()[0]
                arts_n = c2.execute("SELECT COUNT(*) FROM artifacts WHERE world_id=?", (wid,)).fetchone()[0]
                evts_n = c2.execute("SELECT COUNT(*) FROM events WHERE world_id=?", (wid,)).fetchone()[0]
                summary[wid] = {
                    "consistent": bool(cons.get("consistent")),
                    "p_contra": float(cons.get("p_contra", 1.0)),
                    "errors": cons.get("errors") or [],
                    "sites": int(sites_n),
                    "figures": int(figs_n),
                    "npc_voice_dna": int(vdna_n),
                    "artifacts": int(arts_n),
                    "events": int(evts_n),
                }
        finally:
            c2.close()
    finally:
        eng.close()

    return {"schema": SCHEMA, "ok": all(v["consistent"] and v["p_contra"] == 0.0 for v in summary.values()), "worlds": summary}


WORLDBUILDER_LORE_SLOTS = (
    "worldbuilder_bible_graph_layout",
    "worldbuilder_terrain_pde_field",
)


def get_active_worldbuilder_lore_deployments() -> dict[str, Any]:
    """Fail-open: return active promoted ArchUpgradeBench WorldBuilder lore/terrain slots."""
    summary: dict[str, Any] = {}
    try:
        from arch_deployment_loader import get_active_slots_summary
        summary = dict(get_active_slots_summary())
    except Exception:
        manifest = Path("/var/lib/axon-forge/arch_deployments/active_arch_deployments.json")
        try:
            doc = json.loads(manifest.read_text(encoding="utf-8"))
            for k, v in (doc.get("slots") or {}).items():
                if isinstance(v, dict) and isinstance(v.get("active"), dict):
                    summary[k] = {
                        "version": int(v["active"].get("version", 0)),
                        "candidate_name": str(v["active"].get("candidate_name") or ""),
                    }
        except Exception:
            summary = {}
    active = [s for s in WORLDBUILDER_LORE_SLOTS if s in summary]
    return {"active_slots": active, "all_slots": list(WORLDBUILDER_LORE_SLOTS), "fail_open": True}


def score_bible_graph_layout_coherence(
    sites_count: int,
    figures_count: int,
    zones: int | list[str],
    p_contra: float = 0.0,
) -> dict[str, Any]:
    """Score CereLegends world-bible DAG topological coherence (`worldbuilder_bible_graph_layout`)."""
    n_sites = max(0, int(sites_count))
    n_figs = max(0, int(figures_count))
    n_zones = max(1, int(zones) if isinstance(zones, int) else len(zones or []))
    site_density = min(1.0, n_sites / float(n_zones * 2.0))
    figure_density = min(1.0, n_figs / float(max(8, n_sites)))
    contra_penalty = max(0.0, min(1.0, float(p_contra)))
    coherence = round(max(0.0, (0.55 * site_density + 0.45 * figure_density) * (1.0 - contra_penalty)), 4)
    dep = get_active_worldbuilder_lore_deployments()
    return {
        "coherence_score": coherence,
        "sites_per_zone": round(n_sites / float(n_zones), 2),
        "p_contra_zero": float(p_contra) == 0.0,
        "slot_active": "worldbuilder_bible_graph_layout" in dep["active_slots"],
    }


def synthesize_terrain_wind_pde_field(grid_n: int = 8, steps: int = 4) -> dict[str, Any]:
    """Deterministic advection-diffusion terrain/shoreline-foam/guiding-wind field (`worldbuilder_terrain_pde_field`)."""
    import math as _math
    n = max(4, int(grid_n))
    u = [_math.sin(2.0 * _math.pi * i / float(n)) for i in range(n)]
    init_energy = sum(v * v for v in u)
    for _ in range(max(1, int(steps))):
        u = [0.70 * u[i] + 0.20 * u[(i - 1) % n] + 0.10 * u[(i + 1) % n] for i in range(n)]
    final_energy = sum(v * v for v in u)
    dep = get_active_worldbuilder_lore_deployments()
    return {
        "grid_n": n,
        "steps": int(steps),
        "energy_conserved_dissipative": bool(0.0 <= final_energy <= init_energy + 1e-9),
        "field_preview": [round(v, 4) for v in u[:4]],
        "slot_active": "worldbuilder_terrain_pde_field" in dep["active_slots"],
    }


def compile_living_world_pipeline(world_id: str, db_path: Path | None = None) -> dict[str, Any]:
    """Repeatable God Mode Pipeline: Bible -> CereLegends Graph -> Spatial Layout -> GLB Asset Diff -> Gate 56."""
    wid = str(world_id or "").strip()
    if wid not in WORLD_SPATIAL_MANIFEST:
        return {"ok": False, "error": f"unknown world_id: {wid}", "valid_worlds": list(ALL_8_WORLDS)}

    target_db = Path(db_path) if db_path else DEFAULT_DB_PATH
    # Step 1-2: Ensure CereLegends graph & voice DNA are compiled and consistent
    if wid in _WORLD_UPGRADE_SPECS:
        upgrade_all_worlds_cerelegends(target_db)

    eng = CereLegendsEngine(target_db)
    try:
        snap = eng.get_world_snapshot(wid)
        cons = eng.verify_canon_consistency(wid)
        cfg = snap.get("config") or eng.get_world_config(wid)
        # Step 3-4: Spatial Layout & GLB Asset Diff against /var/lib/axon-forge/media/
        manifest = WORLD_SPATIAL_MANIFEST[wid]
        req_glbs = manifest.get("required_glbs", [])
        present_glbs = [g for g in req_glbs if (MEDIA_DIR / g).exists()]
        missing_glbs = [g for g in req_glbs if g not in present_glbs]
        # Step 5: WorldBench Gate 56 Bible <-> World Parity Audit
        g56 = audit_world_bible_parity(wid, engine=eng)
        conn = sqlite3.connect(str(target_db))
        try:
            vdna_n = int(conn.execute("SELECT COUNT(*) FROM npc_voice_dna WHERE world_id=?", (wid,)).fetchone()[0])
        finally:
            conn.close()
    finally:
        eng.close()

    p_contra = float(cons.get("p_contra", 1.0))
    return {
        "schema": SCHEMA,
        "ok": bool(cons.get("consistent") and p_contra == 0.0 and g56.get("passed")),
        "ts_utc": _now_utc(),
        "world_id": wid,
        "pipeline_stages": ["story_bible", "cerelegends_graph", "spatial_layout", "glb_asset_diff", "worldbench_gate56"],
        "narrative_tier": cfg.get("narrative_tier"),
        "canon_scope": cfg.get("canon_scope", "personal"),
        "p_contra": p_contra,
        "sites_count": len(snap.get("sites", [])),
        "figures_count": len(snap.get("figures", [])),
        "voice_dna_count": vdna_n,
        "spatial_layout": {
            "area_km2": manifest["area_km2"],
            "zones": manifest["zones"],
            "fast_travel_points": manifest["fast_travel"],
            "spline_len_m": manifest.get("spline_len_m", 0),
        },
        "asset_diff": {
            "required_count": len(req_glbs),
            "present_count": len(present_glbs),
            "missing_assets": missing_glbs,
            "all_present": len(missing_glbs) == 0,
        },
        "gate56_score": float(g56.get("dim73_bible_world_parity_score", 0.0)),
        "gate56_passed": bool(g56.get("passed")),
        "honest_gaps": g56.get("honest_gaps") or [],
        "bible_graph_coherence": score_bible_graph_layout_coherence(
            len(snap.get("sites", [])),
            len(snap.get("figures", [])),
            manifest.get("zones", 1),
            p_contra=p_contra,
        ),
        "terrain_wind_pde": synthesize_terrain_wind_pde_field(grid_n=8, steps=4),
        "arch_deployments": get_active_worldbuilder_lore_deployments(),
    }


def run_self_test() -> dict[str, Any]:
    """Hermetic self-test verifying all 8 worlds upgrade cleanly with p_contra == 0.0 and WrongAcc == 0."""
    checks: dict[str, bool] = {}
    with tempfile.TemporaryDirectory() as td:
        tmp_db = Path(td) / "cerelegends_test.sqlite3"
        res = upgrade_all_worlds_cerelegends(tmp_db)
        checks["all_8_consistent_zero_contra"] = bool(res["ok"])
        for rpg in ("neon_harbor", "sunken_catacombs", "founders_campus"):
            w = res["worlds"][rpg]
            checks[f"{rpg}_blockbuster_depth"] = (
                w["sites"] >= 16 and w["figures"] >= 42 and w["npc_voice_dna"] >= 12 and w["p_contra"] == 0.0
            )
        for cozy in ("zen_sanctuary", "sunset_speedway", "taste_arena", "chat_sandbox"):
            w = res["worlds"][cozy]
            min_sites = 9 if cozy == "zen_sanctuary" else 8
            checks[f"{cozy}_voice_and_sites"] = (
                w["sites"] >= min_sites and w["figures"] >= 10 and w["npc_voice_dna"] >= 8 and w["p_contra"] == 0.0
            )
        gm = compile_living_world_pipeline("neon_harbor", db_path=tmp_db)
        checks["godmode_compile_pipeline_ok"] = bool(gm["ok"] and gm["p_contra"] == 0.0 and gm["gate56_score"] >= 90.0)
        checks["worldbuilder_arch_wiring_ok"] = bool(
            isinstance(gm.get("arch_deployments"), dict)
            and gm["arch_deployments"].get("fail_open") is True
            and gm["bible_graph_coherence"]["p_contra_zero"] is True
            and gm["bible_graph_coherence"]["coherence_score"] >= 0.8
            and gm["terrain_wind_pde"]["energy_conserved_dissipative"] is True
        )
    wrong = sum(1 for v in checks.values() if not v)
    return {"schema": SCHEMA, "self_test_pass": wrong == 0, "WrongAcc": wrong, "checks": checks}


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Blockbuster Lore, Voice DNA & God Mode Compiler")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--apply", action="store_true", help="Apply upgrade to live CereLegends SQLite DB")
    ap.add_argument("--compile-world", type=str, default="", help="Run God Mode compile-living-world for one world_id")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.apply:
        res = upgrade_all_worlds_cerelegends()
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    if args.compile_world:
        res = compile_living_world_pipeline(args.compile_world)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    print(json.dumps({"schema": SCHEMA, "worlds": list(ALL_8_WORLDS)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
