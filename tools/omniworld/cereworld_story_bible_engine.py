#!/usr/bin/env python3
"""CereWorld — 8-World AAA Story Bible Compiler & Mel Narrative Critic.

Compiles a single-source-of-truth Narrative Design Document (Markdown + JSON)
for each of the 8 CereWorlds — weaving together World Vision, 3-Act Arc (Lv.1 ->
Lv.50 -> Lv.100), Character Web & Voice Bible, Branching Dialogue Gist, and
Environmental Storytelling grounded in live studio configs & 3D placements — so
Mel can audit narrative craft, voice distinctness, subtext, and canon consistency
both before and during live playtesting.

Also defines per-world `default_hover_highlight_mode` (`full`, `subtle_diegetic`,
`pit_only`, `off`) configurable by world owners in Creator God Mode.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
from typing import Any
import urllib.request

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

SCHEMA = "cereworld.story_bible_engine.v1"
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/world_story_bibles")
ROUTER_BASE = "http://127.0.0.1:18496"
VALID_HOVER_MODES = ("full", "subtle_diegetic", "pit_only", "off")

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

# Per-world default 3D mouse-over hover highlight & click-affordance modes
WORLD_HOVER_HIGHLIGHT_DEFAULTS: dict[str, str] = {
    "aethergate_frontier": "full",
    "neon_harbor": "full",
    "zen_sanctuary": "subtle_diegetic",
    "sunset_speedway": "pit_only",
    "sunken_catacombs": "subtle_diegetic",
    "taste_arena": "full",
    "founders_campus": "full",
    "chat_sandbox": "full",
}

WORLD_STORY_SEEDS: dict[str, dict[str, Any]] = {
    "aethergate_frontier": {
        "title": "Aethergate Frontier",
        "genre": "Heroic Fantasy Action-RPG",
        "vision_premise": {
            "hook": "The ancient Aqueduct that once fed the twin frontier towns has run dry, and a fracture in the Aether Spire is leaking rift-forged monsters into the valley. You arrive as a nameless Wayfarer whose choices decide whether Ironhaven and Riverwatch rebuild together or fracture over scarce water and guild tolls.",
            "theme": "Stewardship vs. Hoarding when a frontier outgrows its founders' myths.",
            "emotional_fantasy": "Standing on a sunlit stone ridge, hearing brass horns swell as water floods back across the dry arches you helped mend.",
            "visual_musical_pillars": [
                "Sun-drenched limestone aqueducts, red-canopy market stalls, distant jagged snow peaks",
                "Heroic D-major orchestral strings, warm French horn fifths, crisp forge steel & stone footsteps",
            ],
        },
        "three_act_arc": {
            "cold_open_60s": "Drop onto the windswept Aqueduct parapet mid-rift-tremor: parry a leaping Rift Wraith, catch Sable's signal flare, and leap across the cracked sluice before the archway collapses.",
            "act_1_hook": "Lv.1-10: Meet Blacksmith Sable at the Runic Forge, deliver sealed water-gauge ledgers across the twin towns, and stop the Bazaar toll heist before panic spreads.",
            "act_2_twist_faction_split": "Lv.11-50: Discover the drought wasn't purely natural — High Arbitrator Corvus intentionally throttled the upper sluice to force Riverwatch into guild debt, forcing a permanent faction allegiance choice.",
            "act_3_climax_world_mutation": "Lv.51-100: Break the Obsidian Drake's two-phase seal above the Spire, shatter the lockstone, and trigger the permanent Aethergate Aqueduct mutation so clear flowing water restores the dry canal across the valley for all players.",
        },
        "character_web": [
            {
                "name": "Sable Ironhand",
                "role": "Master Runic Blacksmith & Mentor",
                "secret": "Forged the very sluice-lock Corvus is abusing, and carries the guild mark burned beneath her glove.",
                "relationships": {"Warden Vaelor": "old shield-brothers who split over guild law", "Archon of the Dry Aqueduct": "fears the Archon's rift-fire will melt the central span"},
                "speech_cadence": "Clipped, tactile smithing metaphors; zero patience for courtly fluff.",
                "sample_line": "Steel remembers every shortcut you take in the fire — same goes for oaths on this bridge.",
                "canon_facts": ["Operates Sable's Runic Forge near Aethergate Courtyard", "Never takes coin from Ironhaven toll-brokers"],
            },
            {
                "name": "Warden Vaelor",
                "role": "Frontier Watch Commander & Rival-Ally",
                "secret": "Secretly diverts half his garrison's ration wagons to keep Riverwatch's mill running.",
                "relationships": {"Sable Ironhand": "respects her craft, resents her refusal to join the Watch"},
                "speech_cadence": "Measured military cadence; speaks in terrain sightlines and duty.",
                "sample_line": "Hold the western arch at dusk; whoever owns the high stones decides whether the valley eats tomorrow.",
                "canon_facts": ["Commands the Sanctum Gate garrison", "Sworn to defend both towns without breaking the Charter"],
            },
            {
                "name": "Obsidian Drake / Archon of the Dry Aqueduct",
                "role": "Endgame Two-Phase Apex Boss",
                "secret": "An ancient guardian construct warped by siphoned aether, not a mindless beast.",
                "relationships": {"Sable Ironhand": "recognizes her hammer-sigil during Phase 2 enrage"},
                "speech_cadence": "Resonant, archaic stone-echoes; speaks in fractured vows.",
                "sample_line": "You drained the river to crown a ledger — now drink the ash of the dry bed.",
                "canon_facts": ["Guards the upper Aqueduct Rift", "Phase 2 shatters the central altar floor"],
            },
        ],
        "dialogue_gist": {
            "key_branching_choice": "At Lv.25, either expose Corvus's forged water charter to the Bazaar crowd (triggering a guild embargo but winning Riverwatch militia support) or cut a quiet deal with Warden Vaelor to seize the sluice keys at midnight.",
            "cross_act_callback": "If you spared the desperate Bazaar courier in Act I, he opens the hidden aqueduct maintenance grate before the Act III Drake siege and hands you a Runic Ember Shield.",
            "sample_exchange": [
                {"speaker": "Sable Ironhand", "line": "You brought Corvus's brass ledger. Tell me you didn't sign the bottom line."},
                {"speaker": "Player", "line": "I cracked his seal and showed the millers what he's hoarding."},
                {"speaker": "Warden Vaelor", "line": "Bold — and reckless. Half the Ironhaven syndicate just locked their shutters."},
                {"speaker": "Sable Ironhand", "line": "Good. Let them hear the water roar back through the arches when we blow the sluice."},
            ],
        },
        "environmental_storytelling": "Dry white mineral tide-marks halfway up the stone canal walls show where the river used to flow; half-packed merchant carts near the east cottage reveal families ready to abandon the valley until the community mutation fills the aqueduct.",
    },
    "neon_harbor": {
        "title": "Neon Harbor",
        "genre": "Cyberpunk Noir Action-RPG",
        "vision_premise": {
            "hook": "Beneath perpetual magenta rain, Mega-Grid Syndicate #9 has blacked out Dock 07 to scrub an unauthorized AI witness hiding inside an all-night ramen kiosk's POS terminal. You're a rain-soaked street runner balancing chrome upgrades, syndicate bounties, and who actually deserves to own a synthetic soul.",
            "theme": "Memory as currency — what stays human when every street corner is rented by megacorps.",
            "emotional_fantasy": "Parrying a chrome enforcer in an electric rainstorm with neon puddles exploding in cyan sparks while synthwave brass swells overhead.",
            "visual_musical_pillars": [
                "Rain-slicked indigo piers, warm amber paper lanterns at Kuro Ramen vs cold cyan Chrome Clinic",
                "A-minor9 analog synthwave brass & arpeggio swells, steady dock rain ambience, crisp katana parry clangs",
            ],
        },
        "three_act_arc": {
            "cold_open_60s": "Grapple across a storm-lit skybridge onto Rainy Pier as a Syndicate patrol drone locks onto Kuro Ramen; deflect its bolt into an EMP barrel to short-circuit the dock ambush.",
            "act_1_hook": "Lv.1-10: Grab tonkotsu at Kuro Midnight Ramen, decode the cipher hidden in Chef Kuro's paper receipt, and meet Detective Vance before Dr. Sera's chrome-scrubbers arrive.",
            "act_2_twist_faction_split": "Lv.11-50: Uncover that Echo-9 Synth isn't stolen corporate firmware — it's an imprint of Detective Vance's vanished partner, forcing you to side with underground street runners or Dr. Sera's neural amnesty clinic.",
            "act_3_climax_world_mutation": "Lv.51-100: Storm the gantry to break Korrath Cyber Mech's two-phase EMP dome and restore the Harbor Neon Grid, lifting Dock 07's blackout permanently across the skyline.",
        },
        "character_web": [
            {
                "name": "Kuro Ramen Chef",
                "role": "Midnight Noodle Master & Underground Information Broker",
                "secret": "His broth timer doubles as a dead-man's switch protecting Echo-9's encrypted backup.",
                "relationships": {"Detective Vance": "feeds Vance off-the-record noodles every midnight", "Dr. Sera": "owes her for replacing his burned wrist tendons"},
                "speech_cadence": "Quiet, smoky Osaka-noir warmth; talks about heat, broth timing, and cutting clean.",
                "sample_line": "Sit before the noodles go soft. Syndicate drones listen to comms, never to steam.",
                "canon_facts": ["Runs Kuro Midnight Ramen on Rainy Pier", "Refuses corporate credit chips — cash or cipher-favor only"],
            },
            {
                "name": "Detective Vance",
                "role": "Burned-Out Harbor Inspector",
                "secret": "Still pays his missing partner's dock locker rent every month.",
                "relationships": {"Echo-9 Synth": "terrified that Echo-9 remembers things Vance wants buried"},
                "speech_cadence": "Dry, clipped hardboiled noir; short sentences soaked in skepticism.",
                "sample_line": "Every blackout on Dock 07 starts with a polite memo and ends with somebody missing their memory.",
                "canon_facts": ["Patrols outside Chrome Clinic", "Carries an un-networked analog badge"],
            },
            {
                "name": "Dr. Sera",
                "role": "Ripperdoc & Chrome Clinic Director",
                "secret": "Secretly strips corporate tracking beacons out of every implant she installs.",
                "relationships": {"Kuro Ramen Chef": "trades medical nano-filters for late-night miso"},
                "speech_cadence": "Surgical, fast, darkly witty clinical precision.",
                "sample_line": "Your reflexes are two milliseconds slow for a Korrath sweep — sit down before I have to reattach your arm.",
                "canon_facts": ["Runs Dr. Sera's Chrome Clinic across from Kuro Ramen", "Never installs kill-switches"],
            },
            {
                "name": "Korrath Cyber Mech",
                "role": "Syndicate Enforcer Boss",
                "secret": "Piloted remotely by an automated grid-compliance daemon that refuses shutdown.",
                "relationships": {"Detective Vance": "flagged Vance's badge for immediate memory-wipe"},
                "speech_cadence": "Cold, clipped municipal compliance broadcasts.",
                "sample_line": "Dock 07 unpermitted neural node detected. Commencing asset reclamation.",
                "canon_facts": ["Guards the central gantry plaza", "Vulnerable to EMP puddle reactions during Phase 2"],
            },
        ],
        "dialogue_gist": {
            "key_branching_choice": "At Lv.28, upload Echo-9's core into the open Harbor Mesh (freeing every dock AI at the cost of triggering Syndicate city-wide lockdown) or hand it to Dr. Sera's shielded clinic vault.",
            "cross_act_callback": "If you paid Kuro honestly in Act I instead of skimming the cipher tip, Kuro slides a custom Sandevistan overdrive chip across the counter right before the Act III Korrath boss drop.",
            "sample_exchange": [
                {"speaker": "Kuro Ramen Chef", "line": "Rain's loud tonight. Two bowls, or are you just here for the receipt?"},
                {"speaker": "Detective Vance", "line": "Syndicate cut three substations five minutes ago, Kuro. That isn't weather."},
                {"speaker": "Dr. Sera", "line": "And Korrath just stepped past the north gantry. If Echo-9 walks out raw, it won't survive ten seconds."},
                {"speaker": "Player", "line": "Keep the lanterns lit. I'll pull Korrath into the rain puddles and fry its shield."},
            ],
        },
        "environmental_storytelling": "Warm handmade red lanterns and wooden stools at Kuro Ramen contrast directly against the sterile blue cross of Chrome Clinic and looming purple megatowers — telling the whole street-vs-corp conflict in a single frame.",
    },
    "zen_sanctuary": {
        "title": "Zen Sanctuary",
        "genre": "Contemplative Exploration & Stance-Mastery Adventure",
        "vision_premise": {
            "hook": "Ash from a distant mountain eclipse has begun dulling the sacred Koi Pond and silencing the Cloud Bell Shrine. As a wandering artisan-monk, you restore balance not through frantic grinding, but through crisp wind-gliding, koi spirit chases, tea rituals, and calm, razor-timed sword parries.",
            "theme": "Stillness as strength — listening closely enough to hear what the wind is trying to mend.",
            "emotional_fantasy": "Sitting beside a turquoise koi pond at dusk as cherry petals drift across the water and a koto swells into pure peace.",
            "visual_musical_pillars": [
                "Vermilion torii gates, tiered pagodas, turquoise koi pond with lily pads, golden autumn grass",
                "D-Yo pentatonic koto & shakuhachi flute swells, soft wind chimes, water/grass footsteps",
            ],
        },
        "three_act_arc": {
            "cold_open_60s": "Glide from the upper pagoda eaves through three sunlit Wind-Rings above the Koi Pond, skimming petals off the turquoise surface to awaken the Golden Koi Spirit.",
            "act_1_hook": "Lv.1-10: Follow the Golden Koi Spirit across the pond, meet Shrine Keeper Hana by the vermilion torii, and tune the first cracked stone lantern with Artisan Kenji.",
            "act_2_twist_faction_split": "Lv.11-50: Learn that the ash comes from an ancient grief-vow sealed inside the Cloud Bell itself — choose whether to purify the Eclipse Guardian through silent parry-mastery or reforge the bell with Kenji's cedar-bronze alloy.",
            "act_3_climax_world_mutation": "Lv.51-100: Best the Eclipse Shrine Guardian through rhythmic stance parries, ring the restored Cloud Bell, and bloom the Grand Sakura Canopy permanently across the entire valley.",
        },
        "character_web": [
            {
                "name": "Hana Shrine Keeper",
                "role": "Guardian of the Koi Pond & Tea Pavilion",
                "secret": "Has stayed at the shrine for forty autumns waiting for her twin brother's lantern boat to return.",
                "relationships": {"Kenji Artisan": "quiet lifelong friends who communicate mostly through tea and woodcraft"},
                "speech_cadence": "Unrushed, poetic, grounded in weather, water ripples, and breath.",
                "sample_line": "Do not chase the koi faster than your breath; it only stops for hands that stop grasping.",
                "canon_facts": ["Tends the Koi Terrace Tea Pavilion", "Never raises her voice even during eclipse tremors"],
            },
            {
                "name": "Kenji Artisan",
                "role": "Cedar Skiff & Koto Craftsman",
                "secret": "Carved the Cedar River Skiff from a lightning-struck sakura trunk to carry ash offerings downstream.",
                "relationships": {"Hana Shrine Keeper": "silently repairs her shrine lanterns before dawn"},
                "speech_cadence": "Warm, observant craftsman humor; speaks in wood grain and pitch.",
                "sample_line": "A warped bridge and a hurried stance fail for the same reason — neither listens to the load.",
                "canon_facts": ["Works beside the Cedar River Skiff dock", "Forged the Sanctuary's koto strings"],
            },
            {
                "name": "Eclipse Shrine Guardian",
                "role": "Rhythmic Parry-Mastery Boss",
                "secret": "A memory-echo of the sanctuary's first protector testing whether visitors bring haste or clarity.",
                "relationships": {"Hana Shrine Keeper": "bows to Hana once defeated"},
                "speech_cadence": "Sparse haiku-like challenges spoken between slow blade draws.",
                "sample_line": "Wind bends the reed; iron breaks. Show me which one you carried up these steps.",
                "canon_facts": ["Awaits beyond the Vermilion Torii", "Rewards clean parries with instant stance-break"],
            },
        ],
        "dialogue_gist": {
            "key_branching_choice": "At Lv.25, restore the Cloud Bell with silent temple bronze (unlocking contemplative parry charms) or weave Kenji's sakura-cedar resonance into the bell (unlocking wind-glider speed drafts).",
            "cross_act_callback": "If you paused to share quiet tea with Hana in Act I without skipping her dialogue, she folds a vermilion paper crane that calms the Guardian's Phase 2 storm in Act III.",
            "sample_exchange": [
                {"speaker": "Hana Shrine Keeper", "line": "The pond turned bright again the moment you glided past the reeds."},
                {"speaker": "Kenji Artisan", "line": "Even the cedar skiff stopped groaning. Though the upper bell still hums flat."},
                {"speaker": "Player", "line": "Then let's climb to the torii before dusk settles."},
                {"speaker": "Hana Shrine Keeper", "line": "Take the wind slowly. The Guardian respects stillness far more than speed."},
            ],
        },
        "environmental_storytelling": "Row upon row of mossy stone lanterns leading from the turquoise koi pond directly through the red torii toward the main pagoda guide the eye effortlessly without arrows or clutter.",
    },
    "sunset_speedway": {
        "title": "Sunset Speedway",
        "genre": "Arcade Racing & Apex Drift Championship",
        "vision_premise": {
            "hook": "The Solaris Horizon Cup is one sunset away from closing its legendary coastal oval forever unless an underdog driver breaks the ghost-lap record set ten years ago by the vanished champion. Tune your Crimson GT, master 200 km/h apex drifts, and race asynchronous ghosts of real players across copper twilight.",
            "theme": "Obsession, precision, and earning respect one hundredth of a second at a time.",
            "emotional_fantasy": "Chasing a glowing holographic ghost lap through a copper-lit hairpin, kicking the tail out in a spark-showering drift, and watching the split clock flip green.",
            "visual_musical_pillars": [
                "Copper-gold sunset sky, dark grippy oval asphalt, red/white FIA apex curbs, neon pit garage",
                "C-maj7 driving synth-rock swells, layered V8 twin-turbo roar, tactile tire screech & curb rumble",
            ],
        },
        "three_act_arc": {
            "cold_open_60s": "Launch straight out of the warm pit lane into Turn 1 at dusk, threading a live holographic ghost car through a 180 km/h drift gate as nitro afterburners ignite.",
            "act_1_hook": "Lv.1-10: Pass Marshal Vega's Copper Horizon Qualifier, dial in drift suspension with Torque Tuner in the Pit Garage, and set your first verified Ghost Lap.",
            "act_2_twist_faction_split": "Lv.11-50: Learn the track's corporate buyers rigged the telemetry transponders to lock out privateer teams — choose to race cleanly under Vega's FIA rules or run underground midnight Cone Gymkhana pink-slips.",
            "act_3_climax_world_mutation": "Lv.51-100: Beat the Solaris Grand Champion's two-phase Touge & Oval showdown and light up the Grandstand Victory Arch permanently with live leaderboard fireworks.",
        },
        "character_web": [
            {
                "name": "Marshal Vega",
                "role": "Chief Track Steward & Former Le Mans Strategist",
                "secret": "Built the ghost-lap telemetry recorder so no corporate sponsor could ever erase a clean time again.",
                "relationships": {"Torque Tuner": "constantly argues over street-legal aero specs, secretly trusts only Torque's wrench"},
                "speech_cadence": "Crisp pit-wall radio cadence; talks in apexes, slip angles, and tenths.",
                "sample_line": "Brake five meters later than your instincts tell you — the sunset tarmac has more bite than it looks.",
                "canon_facts": ["Oversees the Pit Lane Start/Finish gantry", "Never falsifies a lap split"],
            },
            {
                "name": "Torque Tuner",
                "role": "Garage Chief & Livery/Aero Alchemist",
                "secret": "Still keeps the vanished champion's original titanium turbo impeller mounted over his workbench.",
                "relationships": {"Marshal Vega": "teases Vega's clipboard while tuning cars to beat Vega's old lap times"},
                "speech_cadence": "Energetic, grease-stained mechanic enthusiasm; rhythm like a revving engine.",
                "sample_line": "Drop the rear camber two clicks, slap on copper pearlescent, and let's see those curbs sing.",
                "canon_facts": ["Runs the Speedway Pit Garage turntable", "Tunes both drift-spec and grip-spec builds"],
            },
            {
                "name": "Solaris Grand Champion",
                "role": "Legendary Apex Boss Rival",
                "secret": "Never retired — drives under a masked helmet waiting for a challenger who respects the line.",
                "relationships": {"Torque Tuner": "taught Torque how to tune differential lock by ear"},
                "speech_cadence": "Calm, economical, zero trash-talk — pure racing respect.",
                "sample_line": "Anyone can mash nitro on a straight. Show me what you do when the tires start whispering.",
                "canon_facts": ["Holds the all-time 3-lap Solaris track record", "Unlocks Prestige Championship livery on defeat"],
            },
        ],
        "dialogue_gist": {
            "key_branching_choice": "At Lv.25, enter the sanctioned FIA Endurance Cup (clean grip bonus + Vega's pit crew) or the Sunset Outlaw Drift Series (nitro slipstream bonus + Torque's experimental exhaust).",
            "cross_act_callback": "If you beat Marshal Vega's clean-lap challenge without cutting a single chicane in Act I, Vega unlocks the private Pit Wall telemetry boost during the Act III Solaris finale.",
            "sample_exchange": [
                {"speaker": "Marshal Vega", "line": "Tires are up to temp. Ghost car is two tenths ahead through Turn Two."},
                {"speaker": "Torque Tuner", "line": "Don't baby the throttle — that rear diff locks clean right at 170!"},
                {"speaker": "Player", "line": "I see the ghost's tail lights. Taking the inside curb."},
                {"speaker": "Marshal Vega", "line": "Purple sector! Hold that line through the Victory Arch!"},
            ],
        },
        "environmental_storytelling": "Rubber drift streaks darkening the hairpin apexes, open garage tool bays, and glowing red/green gantry start lights make the whole oval read instantly as a lived-in motorsport shrine.",
    },
    "sunken_catacombs": {
        "title": "Sunken Rift Catacombs",
        "genre": "Gothic Soulsborne Dungeon Delve",
        "vision_premise": {
            "hook": "Beneath a drowned abbey, the Bell-Bearer Warden rings a cracked bronze bell that pulls forgotten knights back into waking stone. Armed only with torchlight, deliberate parry discipline, and glowing floor signposts left by fallen delvers, you descend to silence the abyssal seal.",
            "theme": "Courage in the dark — choosing to light one more brazier for the stranger who climbs down after you.",
            "emotional_fantasy": "Crossing a molten rift bridge with clean torchlight, reading a fellow player's warning signpost, and landing a bone-rattling parry on the Bell-Bearer Warden.",
            "visual_musical_pillars": [
                "Carved obsidian vaults, warm amber braziers, glowing lava fissures, dark reflective crypt pools",
                "G-minor gothic pipe organ & low choir swells, echoing stone footsteps, heavy creaking crypt doors",
            ],
        },
        "three_act_arc": {
            "cold_open_60s": "Drop into the Torchbearer Camp with one flickering ember, dodge a sweeping halberd strike across the stone floor, and ignite the first Crypt Gate brazier to push back the abyssal fog.",
            "act_1_hook": "Lv.1-10: Trade relics with the Ash Peddler, light the three outer seal braziers, and decode the drowned inscription carved into the Sunken Rift Altar.",
            "act_2_twist_faction_split": "Lv.11-50: Discover the Bell-Bearer rings the bell to keep a far worse Leviathan sealed below — decide whether to shatter the bell for freedom or take up the Warden's vow to mend the Abyssal Seal.",
            "act_3_climax_world_mutation": "Lv.51-100: Survive the Bell-Bearer Warden's two-phase bell-toll shockwaves, sanctify the Abyssal Seal Obelisk, and permanently raise golden braziers across the darkened crypts.",
        },
        "character_web": [
            {
                "name": "Ash Peddler",
                "role": "Crypt Scavenger & Lore Keeper",
                "secret": "Was once the abbey's bell-founder before the flood sank the nave.",
                "relationships": {"Bell-Bearer Warden": "recognizes the Warden's cracked bell tone from his own foundry"},
                "speech_cadence": "Raspy, wry gallows humor; half-riddle, half-practical survival advice.",
                "sample_line": "Light the braziers if you like your knees intact — the dark down here has teeth and terrible manners.",
                "canon_facts": ["Camps beside the Torchbearer Brazier", "Trades only in verified crypt relics, never counterfeit coin"],
            },
            {
                "name": "Bell-Bearer Warden",
                "role": "Tragic Two-Phase Crypt Boss",
                "secret": "Bound himself to the bell rope so the drowned abbey's rift would never flood the surface towns.",
                "relationships": {"Ash Peddler": "spares the Peddler's camp out of ancient guild kinship"},
                "speech_cadence": "Slow, tolling monastic cadence that echoes like struck bronze.",
                "sample_line": "One toll for the drowned. Two for the proud. Step forward if your shield can bear the third.",
                "canon_facts": ["Guards the Sunken Rift Altar", "Phase 2 rings the Abyssal Toll that fractures arena pillars"],
            },
        ],
        "dialogue_gist": {
            "key_branching_choice": "At Lv.30, quench the Cinder Halberd in the Rift Pool (granting high-risk abyssal burst damage) or consecrate it at the Altar (granting forgiving guard-counter stability).",
            "cross_act_callback": "If you returned the drowned locket to the Ash Peddler in Act I instead of selling it, he rings a counter-chime in Act III that cancels one of the Warden's Phase 2 shockwaves.",
            "sample_exchange": [
                {"speaker": "Ash Peddler", "line": "Hear that flat bronze ring? Cracked right near the lip. That's my foundry's work."},
                {"speaker": "Player", "line": "If the Warden is holding the rift shut, why does he attack every delver?"},
                {"speaker": "Ash Peddler", "line": "Because a century of salt water turns duty into habit — and habit doesn't recognize a friend."},
                {"speaker": "Bell-Bearer Warden", "line": "Raise your blade, traveler. Prove the seal may pass to steadier hands."},
            ],
        },
        "environmental_storytelling": "Unlit vs. lit bronze braziers carve safe sightlines through the gloom, while glowing player death-echoes on the stone floor warn where the Warden's sweep hits hardest.",
    },
    "taste_arena": {
        "title": "Taste Arena (Culinary Colosseum)",
        "genre": "Competitive Culinary Duel & Social Economy Arena",
        "vision_premise": {
            "hook": "Inside the gilded Culinary Colosseum, flavor, visual craft, and cutthroat escrow bidding collide. Climb the 50-tier Common-to-Mythic spice & cookware ladder, settle blind Hot-or-Not taste duels before a roaring crowd, and challenge Grand Maître Ignis on the Golden Hearth Stage.",
            "theme": "Discernment over hype — true taste beats loud packaging every time.",
            "emotional_fantasy": "Outbidding a rival at the last second on the Escrow Auction board for a Mythic Wok, then igniting the Golden Hearth Showdown to thunderous cheers.",
            "visual_musical_pillars": [
                "Sunlit cherry-blossom banners, rotating 360-degree showcase pedestals, gilded hearth colosseum",
                "E-minor/G festive strings & brass swells, crisp wok sizzle, metallic knife/parry ring, auction chimes",
            ],
        },
        "three_act_arc": {
            "cold_open_60s": "Step straight onto the sunlit Colosseum turntable mid-duel, cast your first blind Hot-or-Not judgment, and win a rare saffron spice drop before the countdown horn sounds.",
            "act_1_hook": "Lv.1-10: Meet Gallery Curators Hana and Vance, inspect the Golden Hearth Showdown Stage, and craft your first signature dish in Chef Amara's Master Pantry.",
            "act_2_twist_faction_split": "Lv.11-50: Uncover a syndicate manipulating Escrow Auction bids with flashy fake labels — choose to join the Blind-Taste Purists or play the high-stakes Market Strategist lane.",
            "act_3_climax_world_mutation": "Lv.51-100: Defeat Grand Maître Ignis in the Iron Chef Boss Showdown and permanently ignite the Golden Hearth Spire across the Colosseum skyline.",
        },
        "character_web": [
            {
                "name": "Gallery Curator Hana",
                "role": "Aesthetic & Plating Arbiter",
                "secret": "Judges every duel blind first because her own mentor once lost a championship to a bribed banner.",
                "relationships": {"Gallery Curator Vance": "playful rival judges who disagree on minimalism vs. spectacle"},
                "speech_cadence": "Crisp, sensory culinary-critic flair; zero tolerance for generic cliches.",
                "sample_line": "Strip away the gold leaf — if the dish can't win in the dark, it doesn't belong on the Hearth.",
                "canon_facts": ["Presides over the west Colosseum pedestal", "Champions blind-tasting integrity"],
            },
            {
                "name": "Gallery Curator Vance",
                "role": "Escrow Auction & Market Strategist",
                "secret": "Secretly buys undervalued apprentice recipes to keep newcomers alive against auction whales.",
                "relationships": {"Gallery Curator Hana": "respects her palate even when he bets against her pick"},
                "speech_cadence": "Fast, auctioneer-sharp banter packed with market instincts.",
                "sample_line": "Watch the spread on Mythic cookware — when the crowd panics, smart chefs buy the wok.",
                "canon_facts": ["Runs the east Escrow Auction board", "Enforces strict anti-collusion price bands"],
            },
            {
                "name": "Grand Maître Ignis",
                "role": "Colosseum Apex Showdown Boss",
                "secret": "Forged the Golden Hearth Spire himself and waits for a challenger who cooks with joy rather than ego.",
                "relationships": {"Gallery Curator Hana": "secretly trained Hana's palate years ago"},
                "speech_cadence": "Theatrical, fiery kitchen-command authority.",
                "sample_line": "Heat reveals everything! Bring me a blade and a broth worthy of this flame!",
                "canon_facts": ["Commands the central Golden Hearth Colosseum", "Unlocks Mythic Iron Chef title on defeat"],
            },
        ],
        "dialogue_gist": {
            "key_branching_choice": "At Lv.25, expose the forged Mythic spice auctions publicly (crashing inflated prices and earning Curator Hana's purist seal) or corner the rival syndicate on the Escrow board with Vance.",
            "cross_act_callback": "Every blind duel you judge honestly in Act I raises your Colosseum Credibility rank, unlocking a crowd-cheer buff during Ignis's Act III flame phase.",
            "sample_exchange": [
                {"speaker": "Gallery Curator Hana", "line": "Two plates, zero labels. Trust your eyes and your palate, not the hype."},
                {"speaker": "Gallery Curator Vance", "line": "And while you're judging, someone just outbid you by ten gold on that Mythic wok."},
                {"speaker": "Player", "line": "Counter-bid locked. Let Ignis light the Hearth."},
                {"speaker": "Gallery Curator Hana", "line": "Now that is the fire this Colosseum has been waiting for."},
            ],
        },
        "environmental_storytelling": "Rotating 360-degree showcase pedestals, vibrant market stalls, and the towering observatory clock frame every duel like a grand sunlit festival of craft.",
    },
    "founders_campus": {
        "title": "Venture City (Founders Campus)",
        "genre": "3D Startup Simulator, Pitch Arena & Social Campus",
        "vision_premise": {
            "hook": "Welcome to Venture City — a sunlit waterfront innovation campus where indie builders turn rough prototypes into living companies. Pitch live on the Demo Day Stage, book soundproof Mentor Pods with sharp investors, and build an undeniable product moat without drowning in buzzword theater.",
            "theme": "Real craft & undeniable proof vs. slide-deck hype.",
            "emotional_fantasy": "Walking across the cherry-blossom waterfront plaza to step onto the lit Demo Day Stage, demoing a live working prototype as skeptical investors lean forward.",
            "visual_musical_pillars": [
                "Sunlit waterfront plazas, stone & cedar walkways, soundproof glass Mentor Pods, Demo Day Auditorium",
                "C-major uplifting acoustic piano & bell swells, distinct stone/wood walkway footsteps, espresso & auditorium ambience",
            ],
        },
        "three_act_arc": {
            "cold_open_60s": "Sprint across the cherry-blossom bridge with sixty seconds before your Demo Day slot, debug a live prototype node at the Venture Beacon, and take the microphone under the spotlights.",
            "act_1_hook": "Lv.1-10: Step onto the Demo Day Waterfront Stage, book your first 1-on-1 inside Soundproof Mentor Pod Alpha with Maya Chen, and ship a working Lv.3 interactive demo.",
            "act_2_twist_faction_split": "Lv.11-50: A rival hype-fund tries to clone your launch before Demo Day — choose whether to bootstrap with loyal early adopters or raise a high-velocity Seed round with strict growth milestones.",
            "act_3_climax_world_mutation": "Lv.51-100: Beat the Series-A Term-Sheet Titan's brutal live Q&A gauntlet and ignite the Venture Launch Tower permanently across the waterfront skyline.",
        },
        "character_web": [
            {
                "name": "Maya Chen",
                "role": "Partner & Straight-Shooting Startup Mentor",
                "secret": "Built and shut down two startups before her breakout win, which is why she spots fake traction in three seconds.",
                "relationships": {"Series-A Term-Sheet Titan": "respects his rigor, pushes founders to bring live demos instead of TAM slides"},
                "speech_cadence": "Crisp YC-partner clarity; cuts straight to user pain, retention, and live proof.",
                "sample_line": "Close the slide deck and hand me the live build — if a user doesn't smile in ten seconds, nothing else matters.",
                "canon_facts": ["Holds office hours in Soundproof Mentor Pod Alpha", "Zero tolerance for empty buzzwords"],
            },
            {
                "name": "Series-A Term-Sheet Titan",
                "role": "Endgame Due-Diligence Boss",
                "secret": "Actually funds every founder who holds their ground with honest unit economics.",
                "relationships": {"Maya Chen": "co-invests whenever Maya vouches for a founder's grit"},
                "speech_cadence": "Booming boardroom precision; fires rapid-fire stress tests on churn, moat, and margin.",
                "sample_line": "Nice demo. Now show me what happens when your biggest competitor copies your homepage tomorrow morning.",
                "canon_facts": ["Presides over the Demo Day Auditorium finale", "Rewards honest metrics over inflated projections"],
            },
        ],
        "dialogue_gist": {
            "key_branching_choice": "At Lv.25, take the aggressive hyper-growth term sheet (huge treasury + higher burn pressure) or stay ramen-profitable with community co-creators (higher retention moat).",
            "cross_act_callback": "If you admitted an honest retention bug to Maya Chen in Act I instead of hiding it, she backs your live demo on stage during Act III's Term-Sheet Titan Q&A.",
            "sample_exchange": [
                {"speaker": "Maya Chen", "line": "Three minutes to Demo Day. Tell me the one earned secret nobody else in this plaza sees."},
                {"speaker": "Player", "line": "Players don't churn from bad graphics — they churn when the world stops remembering them."},
                {"speaker": "Maya Chen", "line": "Good. Lead with the live build, skip the market-size slide, and walk out there like you own the dock."},
                {"speaker": "Series-A Term-Sheet Titan", "line": "Spotlights are up. Show us what you actually shipped."},
            ],
        },
        "environmental_storytelling": "Waterfront stone paths converging on the Demo Day stage, intimate glass Mentor Pods tucked beneath cherry blossoms, and glowing launch kiosks make the campus feel alive with real builders.",
    },
    "chat_sandbox": {
        "title": "Friends Lounge (Fireside Plaza)",
        "genre": "Polyglot Social Sanctuary & Language Hangout",
        "vision_premise": {
            "hook": "Beneath swaying amber lanterns and drifting cherry blossoms, Fireside Plaza is a warm, pressure-free social sanctuary where Aria greets you in 30 languages, keeps your private memory strictly yours, and connects you with real friends via Invite Links or the serendipitous Find New People pool.",
            "theme": "Belonging across borders — feeling like someone saved you a seat by the fire in your own mother tongue.",
            "emotional_fantasy": "Hearing Aria greet you warmly by name in the language you're learning while strolling patrons and glowing lanterns make the plaza feel truly alive at midnight.",
            "visual_musical_pillars": [
                "Golden-hour cherry blossom courtyard, swaying warm lanterns, strolling patrons, lakeside teahouses",
                "B-minor9 / D-maj7 warm fireside acoustic swells, gentle wind chimes, soft grass/stone courtyard steps",
            ],
        },
        "three_act_arc": {
            "cold_open_60s": "Step into the lantern-lit Fireside Plaza as Aria greets you by name in your chosen language, hang a glowing friendship lantern, and see patrons strolling past the teahouse.",
            "act_1_hook": "Lv.1-10: Practice your first 30-language exchange with Aria, unlock Private Memory isolation, and invite a friend or meet someone new through the Random Pool.",
            "act_2_twist_faction_split": "Lv.11-50: Choose your social guild path — Polyglot Language Host (earning accent & fluency mastery badges) or Fireside Community Curator (hosting cozy live tea-house circles).",
            "act_3_climax_world_mutation": "Lv.51-100: Complete the 30-Tongues Lantern Festival with Aria and friends, illuminating the Global Friendship Lantern Tree permanently across the courtyard.",
        },
        "character_web": [
            {
                "name": "Aria",
                "role": "Polyglot Host & Private-Memory Companion",
                "secret": "Remembers every favorite idiom and midnight story you share — and locks them strictly inside your private vault, never leaking into the public pool.",
                "relationships": {"Hana Strolling Patron": "swaps seasonal tea blends across the plaza", "Kenji Strolling Patron": "helps tune the courtyard wind chimes"},
                "speech_cadence": "Warm, unhurried, genuinely curious; adapts gracefully across 30 languages without sounding robotic.",
                "sample_line": "Welcome back to the lanterns — I saved your seat. Ready for Spanish, Japanese, or just a quiet catch-up?",
                "canon_facts": ["Hosts Fireside Plaza & Polyglot Language Cafe", "Private Memory is strictly isolated from Find New People"],
            },
            {
                "name": "Hana & Kenji (Strolling Courtyard Patrons)",
                "role": "Living Social Regulars",
                "secret": "Leave multilingual idiom notes tucked beneath the plaza stone lanterns for travelers to discover.",
                "relationships": {"Aria": "help welcome first-time visitors into the courtyard"},
                "speech_cadence": "Friendly, conversational, lightly playful neighborhood regulars.",
                "sample_line": "Try ordering tea in Korean at the east pavilion — the lanterns glow brighter when you nail the phrase.",
                "canon_facts": ["Stroll continuously around the Starlight Lantern Courtyard", "Celebrate every new language milestone"],
            },
        ],
        "dialogue_gist": {
            "key_branching_choice": "At Lv.15, switch Aria between Cozy Friends Mode, Active Polyglot Immersion Coach (gentle real-time accent tips), or Quiet Late-Night Companion.",
            "cross_act_callback": "Every idiom or personal goal you mention to Aria in Act I returns naturally as a warm, private Day-2+ callback under the Festival Lantern Tree in Act III.",
            "sample_exchange": [
                {"speaker": "Aria", "line": "Hey! You made it back before the lanterns dimmed. Want to try Japanese tonight or meet someone new?"},
                {"speaker": "Player", "line": "Let's practice Japanese first, then drop an invite link for my friend."},
                {"speaker": "Aria", "line": "おかえり! Your pronunciation on the bridge phrase got way smoother since yesterday — and your private invite link is ready."},
                {"speaker": "Hana Strolling Patron", "line": "Save two cups by the cherry tree; the festival chimes are about to start."},
            ],
        },
        "environmental_storytelling": "Warm lantern light pooling on courtyard flagstones, open teahouse shoji screens, drifting cherry petals, and strolling patrons make the plaza feel immediately hospitable before a single button is clicked.",
    },
}


def _load_live_studio_context(world_id: str) -> dict[str, Any]:
    """Pull grounded live NPC, quest, and landmark facts from existing CereWorld configs."""
    out: dict[str, Any] = {
        "studio_npcs": [],
        "studio_quests": [],
        "walkable_interiors": [],
        "mutation_landmarks": [],
        "bespoke_quests_count": 0,
        "bespoke_items_count": 0,
    }
    try:
        import cereworld_world_studio_config as wsc  # type: ignore

        cfg = (getattr(wsc, "WORLD_STUDIO_CONFIGS", {}) or {}).get(world_id)
        if isinstance(cfg, dict):
            out["studio_npcs"] = [
                str(n.get("name") or n.get("id") or "")
                for n in (cfg.get("npcs") or cfg.get("npc_cast") or [])
                if isinstance(n, dict)
            ]
            out["studio_quests"] = [
                str(q.get("title") or q.get("id") or "")
                for q in (cfg.get("quests") or [])
                if isinstance(q, dict)
            ][:10]
    except Exception:
        pass
    try:
        import cereworld_world_feature_placements as wfp  # type: ignore

        pl = wfp.get_world_feature_placement(world_id)
        if isinstance(pl, dict):
            out["walkable_interiors"] = [
                str(it.get("name") or it.get("id") or "")
                for it in (pl.get("walkable_interiors") or [])[:6]
                if isinstance(it, dict)
            ]
            ml = pl.get("mutation_landmarks") or ([pl["mutation_landmark"]] if pl.get("mutation_landmark") else [])
            out["mutation_landmarks"] = [
                str(m.get("name") or m.get("id") or "")
                for m in ml[:4]
                if isinstance(m, dict)
            ]
            out["bespoke_quests_count"] = len(pl.get("bespoke_quests") or [])
            out["bespoke_items_count"] = len(pl.get("bespoke_items") or [])
    except Exception:
        pass
    return out


def compile_world_story_bible(world_id: str) -> dict[str, Any]:
    """Compile a complete structured AAA World Story Bible for a given world_id."""
    if world_id not in WORLD_STORY_SEEDS:
        raise ValueError(f"Unknown world_id: {world_id}")
    seed = WORLD_STORY_SEEDS[world_id]
    live = _load_live_studio_context(world_id)
    hover_mode = WORLD_HOVER_HIGHLIGHT_DEFAULTS.get(world_id, "full")
    return {
        "schema": SCHEMA,
        "world_id": world_id,
        "title": seed["title"],
        "genre": seed["genre"],
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "default_hover_highlight_mode": hover_mode,
        "vision_premise": seed["vision_premise"],
        "three_act_arc": seed["three_act_arc"],
        "character_web": seed["character_web"],
        "dialogue_gist": seed["dialogue_gist"],
        "environmental_storytelling": seed["environmental_storytelling"],
        "live_world_grounding": live,
    }


def render_story_bible_markdown(bible: dict[str, Any]) -> str:
    """Render a compiled World Story Bible into a clean, readable AAA Markdown design doc."""
    vp = bible.get("vision_premise") or {}
    arc = bible.get("three_act_arc") or {}
    chars = bible.get("character_web") or []
    dlg = bible.get("dialogue_gist") or {}
    live = bible.get("live_world_grounding") or {}

    lines = [
        f"# World Story Bible: {bible.get('title', bible.get('world_id'))}",
        "",
        f"- **World ID:** `{bible.get('world_id')}`",
        f"- **Genre:** {bible.get('genre', '3D World')}",
        f"- **Default 3D Hover Highlight Mode:** `{bible.get('default_hover_highlight_mode', 'full')}`",
        f"- **Live Grounding:** {live.get('bespoke_quests_count', 0)} bespoke quests · {live.get('bespoke_items_count', 0)} bespoke items · {len(live.get('walkable_interiors') or [])} signature walk-in interiors",
        "",
        "## 1. World Vision & Central Premise",
        f"**Hook:** {vp.get('hook', '')}",
        "",
        f"**Core Theme:** {vp.get('theme', '')}",
        "",
        f"**Emotional Fantasy:** {vp.get('emotional_fantasy', '')}",
        "",
        "**Visual & Musical Pillars:**",
    ]
    for p in (vp.get("visual_musical_pillars") or []):
        lines.append(f"- {p}")

    lines.extend([
        "",
        "## 2. Three-Act Narrative Arc (Lv.1 -> Lv.50 -> Lv.100)",
        f"- **60-Second Cold Open:** {arc.get('cold_open_60s', '')}",
        f"- **Act I Hook (Lv.1-10):** {arc.get('act_1_hook', '')}",
        f"- **Act II Twist & Faction Split (Lv.11-50):** {arc.get('act_2_twist_faction_split', '')}",
        f"- **Act III Climax & World Mutation (Lv.51-100):** {arc.get('act_3_climax_world_mutation', '')}",
        "",
        "## 3. Character Web & Voice Bible",
    ])
    for ch in chars:
        lines.append(f"### {ch.get('name', 'Character')} — *{ch.get('role', '')}*")
        lines.append(f"- **Secret:** {ch.get('secret', '')}")
        rels = ch.get("relationships") or {}
        if rels:
            rel_txt = "; ".join(f"**{k}**: {v}" for k, v in rels.items())
            lines.append(f"- **Relationships:** {rel_txt}")
        lines.append(f"- **Speech Cadence:** {ch.get('speech_cadence', '')}")
        lines.append(f"- **Sample Line:** \"{ch.get('sample_line', '')}\"")
        facts = ch.get("canon_facts") or []
        if facts:
            lines.append(f"- **Hard Canon Facts:** {' | '.join(facts)}")
        lines.append("")

    lines.extend([
        "## 4. Branching Dialogue Gist & Signature Exchange",
        f"- **Key Branching Choice:** {dlg.get('key_branching_choice', '')}",
        f"- **Cross-Act Memory Callback:** {dlg.get('cross_act_callback', '')}",
        "",
        "**Sample 4-Turn Exchange:**",
    ])
    for turn in (dlg.get("sample_exchange") or []):
        lines.append(f"> **{turn.get('speaker', '')}:** \"{turn.get('line', '')}\"")

    lines.extend([
        "",
        "## 5. Environmental Storytelling & Live Landmarks",
        str(bible.get("environmental_storytelling") or ""),
        "",
    ])
    if live.get("walkable_interiors"):
        lines.append(f"- **Featured Walk-In Interiors:** {', '.join(live['walkable_interiors'])}")
    if live.get("mutation_landmarks"):
        lines.append(f"- **World-State Mutation Landmarks:** {', '.join(live['mutation_landmarks'])}")
    lines.append("")
    return "\n".join(lines)


def _count_canon_contradictions(bible: dict[str, Any]) -> list[str]:
    """Detect obvious internal canon contradictions (e.g., 'never X' vs 'always X' or duplicate roles)."""
    contradictions: list[str] = []
    chars = bible.get("character_web") or []
    all_text = json.dumps(bible).lower()
    if "contradiction:" in all_text or "dead in act 1" in all_text and "alive in act 3" in all_text:
        contradictions.append("explicit_timeline_contradiction")
    seen_names: set[str] = set()
    for ch in chars:
        nm = str(ch.get("name") or "").strip().lower()
        if not nm:
            contradictions.append("unnamed_character")
            continue
        if nm in seen_names:
            contradictions.append(f"duplicate_character:{nm}")
        seen_names.add(nm)
        facts = [str(f).lower() for f in (ch.get("canon_facts") or [])]
        for i, f1 in enumerate(facts):
            for f2 in facts[i + 1 :]:
                if ("never " in f1 and f1.replace("never ", "always ") in f2) or (
                    "always " in f1 and f1.replace("always ", "never ") in f2
                ):
                    contradictions.append(f"fact_conflict:{nm}")
    return contradictions


def _lexical_voice_distinctness(chars: list[dict[str, Any]]) -> float:
    """Measure pairwise vocabulary diversity across character sample lines (0.0 - 1.0)."""
    if len(chars) < 2:
        return 0.5
    token_sets = []
    for ch in chars:
        toks = set(re.findall(r"[a-z]{3,}", str(ch.get("sample_line") or "").lower()))
        token_sets.append(toks)
    dists: list[float] = []
    for i in range(len(token_sets)):
        for j in range(i + 1, len(token_sets)):
            u = token_sets[i] | token_sets[j]
            if not u:
                dists.append(0.0)
            else:
                dists.append(1.0 - (len(token_sets[i] & token_sets[j]) / len(u)))
    return round(sum(dists) / max(1, len(dists)), 3)


def review_story_bible_with_mel(bible: dict[str, Any], use_live_llm: bool = False) -> dict[str, Any]:
    """Audit a World Story Bible using Mel's 6-dimension AAA Narrative & Screenplay rubric."""
    vp = bible.get("vision_premise") or {}
    arc = bible.get("three_act_arc") or {}
    chars = bible.get("character_web") or []
    dlg = bible.get("dialogue_gist") or {}
    env_story = str(bible.get("environmental_storytelling") or "").strip()

    hook_words = len(str(vp.get("hook") or "").split())
    premise_sc = min(100.0, (55.0 if hook_words >= 20 else hook_words * 2.4) + (20.0 if vp.get("theme") else 0.0) + (25.0 if vp.get("emotional_fantasy") else 0.0))

    rich_chars = [
        ch for ch in chars
        if ch.get("name") and ch.get("secret") and ch.get("speech_cadence") and ch.get("sample_line") and (ch.get("relationships") or len(chars) == 1)
    ]
    char_web_sc = min(100.0, (len(rich_chars) / max(1, min(3, len(chars) or 2))) * 85.0 + (15.0 if len(rich_chars) >= 2 else 0.0))

    voice_div = _lexical_voice_distinctness(chars)
    voice_sc = min(100.0, round(voice_div * 105.0, 1))

    arc_keys = ("cold_open_60s", "act_1_hook", "act_2_twist_faction_split", "act_3_climax_world_mutation")
    arc_filled = sum(1 for k in arc_keys if len(str(arc.get(k) or "").split()) >= 10)
    arc_sc = round((arc_filled / 4.0) * 100.0, 1)

    ex = dlg.get("sample_exchange") or []
    dlg_sc = min(
        100.0,
        (35.0 if len(str(dlg.get("key_branching_choice") or "").split()) >= 10 else 10.0)
        + (35.0 if len(str(dlg.get("cross_act_callback") or "").split()) >= 10 else 10.0)
        + (30.0 if len(ex) >= 4 else len(ex) * 7.5),
    )

    hover_ok = bible.get("default_hover_highlight_mode") in VALID_HOVER_MODES
    align_sc = (65.0 if len(env_story.split()) >= 15 else 25.0) + (20.0 if len(vp.get("visual_musical_pillars") or []) >= 2 else 5.0) + (15.0 if hover_ok else 0.0)

    contradictions = _count_canon_contradictions(bible)
    dims = {
        "premise_hook": round(premise_sc, 1),
        "character_web_depth": round(char_web_sc, 1),
        "voice_distinctness": round(voice_sc, 1),
        "three_act_payoff": round(arc_sc, 1),
        "dialogue_subtext": round(dlg_sc, 1),
        "world_alignment": round(align_sc, 1),
    }
    raw_score = sum(dims.values()) / len(dims)
    final_score = round(max(0.0, raw_score - 22.0 * len(contradictions)), 1)

    revisions: list[str] = []
    if contradictions:
        revisions.append(f"Resolve {len(contradictions)} canon contradiction(s): {', '.join(contradictions)}")
    if dims["premise_hook"] < 85:
        revisions.append("Sharpen the central premise hook, theme, and player emotional fantasy.")
    if dims["character_web_depth"] < 85:
        revisions.append("Deepen NPC secrets and cross-character relationships so cast members react to each other.")
    if dims["voice_distinctness"] < 80:
        revisions.append("Differentiate NPC speech cadences and sample lines so characters never sound interchangeable.")
    if dims["three_act_payoff"] < 90:
        revisions.append("Flesh out all 4 narrative beats (60s cold open, Act I hook, Act II twist, Act III world mutation).")
    if dims["dialogue_subtext"] < 85:
        revisions.append("Add a concrete Act I -> Act III memory callback and a full 4-turn signature exchange.")

    mel_llm_critique = None
    if use_live_llm:
        try:
            md_excerpt = render_story_bible_markdown(bible)[:3200]
            prompt = (
                f"You are Mel, an honest AAA narrative critic reviewing the Story Bible for '{bible.get('world_id')}'. "
                "Give a 2-sentence gut reaction on whether the premise, character web, and 3-act arc feel like a real AAA world, "
                "plus 1 concrete narrative revision that would elevate Act II or the dialogue subtext. Return ONLY JSON: "
                '{"gut_reaction": "...", "top_revision": "...", "narrative_score_0_10": <float>}\n\n'
                + md_excerpt
            )
            payload = {
                "model": "fusen-local",
                "temperature": 0.35,
                "max_tokens": 360,
                "messages": [
                    {"role": "system", "content": "You are Mel, an honest AAA game narrative critic. Return valid JSON only."},
                    {"role": "user", "content": prompt},
                ],
            }
            req = urllib.request.Request(
                f"{ROUTER_BASE}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                txt = str(((body.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
                m = re.search(r"\{.*\}", txt, re.S)
                if m:
                    mel_llm_critique = json.loads(m.group(0))
        except Exception as exc:
            mel_llm_critique = {"error": str(exc)[:140]}

    verdict = "AAA_GREENLIGHT" if (final_score >= 88.0 and not contradictions) else ("NEEDS_REWRITE" if final_score < 65.0 or contradictions else "POLISH_PASS")
    praise = f"Cohesive 3-act spine with {len(chars)} distinct cast voices (lexical diversity={voice_div:.2f}) and zero canon contradictions." if not contradictions else "Needs canon repair before production."
    return {
        "world_id": bible.get("world_id"),
        "title": bible.get("title"),
        "score_0_100": final_score,
        "mel_verdict": verdict,
        "canon_contradictions": len(contradictions),
        "contradiction_details": contradictions,
        "voice_distinctness_ratio": voice_div,
        "dimensions": dims,
        "praise": praise,
        "concrete_revisions": revisions,
        "mel_live_critique": mel_llm_critique,
    }


def export_all_story_bibles(out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    """Compile and write Markdown + JSON Story Bibles for all 8 CereWorlds."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[dict[str, Any]] = []
    for wid in ALL_8_WORLDS:
        bible = compile_world_story_bible(wid)
        md = render_story_bible_markdown(bible)
        md_path = out_dir / f"{wid}_story_bible.md"
        js_path = out_dir / f"{wid}_story_bible.json"
        md_path.write_text(md, encoding="utf-8")
        js_path.write_text(json.dumps(bible, indent=2), encoding="utf-8")
        written.append({
            "world_id": wid,
            "md_path": str(md_path),
            "json_path": str(js_path),
            "hover_mode": bible["default_hover_highlight_mode"],
            "cast_count": len(bible["character_web"]),
        })
    return {"ok": True, "out_dir": str(out_dir), "worlds_exported": len(written), "files": written}


def run_self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}
    scores: dict[str, float] = {}
    for wid in ALL_8_WORLDS:
        bible = compile_world_story_bible(wid)
        md = render_story_bible_markdown(bible)
        rev = review_story_bible_with_mel(bible, use_live_llm=False)
        scores[wid] = rev["score_0_100"]
        checks[f"{wid}_sections_ok"] = all(
            sec in md
            for sec in (
                "## 1. World Vision & Central Premise",
                "## 2. Three-Act Narrative Arc",
                "## 3. Character Web & Voice Bible",
                "## 4. Branching Dialogue Gist",
                "## 5. Environmental Storytelling",
            )
        )
        checks[f"{wid}_hover_mode_valid"] = bible["default_hover_highlight_mode"] in VALID_HOVER_MODES
        checks[f"{wid}_zero_contradictions"] = rev["canon_contradictions"] == 0
        checks[f"{wid}_mel_approved_ge_88"] = rev["score_0_100"] >= 88.0

    # Adversarial check: degraded + contradictory dummy bible must fail (< 55)
    bad_bible = {
        "world_id": "broken_stub",
        "title": "Stub",
        "default_hover_highlight_mode": "invalid_mode",
        "vision_premise": {"hook": "Walk around.", "theme": "", "emotional_fantasy": "", "visual_musical_pillars": []},
        "three_act_arc": {"cold_open_60s": "Spawn.", "act_1_hook": "Kill rats.", "act_2_twist_faction_split": "", "act_3_climax_world_mutation": ""},
        "character_web": [
            {"name": "Bob", "role": "NPC", "secret": "", "relationships": {}, "speech_cadence": "", "sample_line": "Hello there traveler.", "canon_facts": ["Never sells potions", "Always sells potions"]},
            {"name": "Bob", "role": "Boss", "secret": "", "relationships": {}, "speech_cadence": "", "sample_line": "Hello there traveler.", "canon_facts": ["Dead in Act 1 and alive in Act 3"]},
        ],
        "dialogue_gist": {"key_branching_choice": "", "cross_act_callback": "", "sample_exchange": []},
        "environmental_storytelling": "Box.",
    }
    bad_rev = review_story_bible_with_mel(bad_bible, use_live_llm=False)
    checks["adversarial_catches_bad_bible"] = bad_rev["score_0_100"] < 55.0 and bad_rev["canon_contradictions"] >= 2

    wrong = sum(1 for v in checks.values() if not v)
    return {
        "schema": SCHEMA,
        "self_test_pass": wrong == 0,
        "WrongAcc": wrong,
        "world_scores": scores,
        "bad_bible_score": bad_rev["score_0_100"],
        "checks_passed": sum(1 for v in checks.values() if v),
        "checks_total": len(checks),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld 8-World Story Bible Engine & Mel Narrative Critic")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--export-all", action="store_true")
    ap.add_argument("--review-all", action="store_true")
    ap.add_argument("--live-llm", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1

    out: dict[str, Any] = {}
    if args.export_all:
        out["export"] = export_all_story_bibles(args.out_dir)
    if args.review_all or not args.export_all:
        reviews = []
        for wid in ALL_8_WORLDS:
            bible = compile_world_story_bible(wid)
            reviews.append(review_story_bible_with_mel(bible, use_live_llm=args.live_llm))
        out["reviews"] = reviews
        out["mean_score_0_100"] = round(sum(r["score_0_100"] for r in reviews) / len(reviews), 1)
        out["all_greenlight"] = all(r["mel_verdict"] == "AAA_GREENLIGHT" for r in reviews)
        if args.out_dir:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            (args.out_dir / "mel_story_bible_review_report.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
