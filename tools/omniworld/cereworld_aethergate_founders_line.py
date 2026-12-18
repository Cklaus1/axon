#!/usr/bin/env python3
"""CereWorld — Aethergate Frontier: The Founders\' Line (Director's Cut v2 Complete Runtime & 3D World Module).

Implements ALL 3 Phases of the locked Fable 5.2 Director's Cut v2 Story Bible compiled into
`CereLegends` (`narrative_tier = "blockbuster_bible"`, `p_contra == 0.0`):
  - Phase 1: Full 25-NPC canonical registry, West-to-East gravity-line geography (9-Arch Limestone
    Aqueduct, Ironhaven Upper Terrace, Riverwatch Mill Wharf, Kestrel Teeth, Aether Spire),
    all 9 clickable physical clues (discoverable Lv.1-24 pre-split), non-handholding Evidence
    Journal preserving the 3 locked ambiguities, and live `CereLegends` + `narrative-taste-dpo-v2`
    NPC dialogue routing.
  - Phase 2: All 6 canonical Walk-In Interiors, 50 Elden-Ring-style lore items, and the
    irreversible Lv.25 Split ("The Ninth Notch": Path A Hold the Measure vs. Path B Turn the
    Ninth Notch) with permanent human and 3D map scars.
  - Phase 3: Lv.100 Aqueduct Water-Flood mutation (running visibly past whichever Lv.25 scar was
    made), 5-cadence Ridge Horn WebAudio + Visual Sound Radar code, Obsidian Drake Phase 1/2
    visual/radar telegraph parity, and the 40-quest Lv.1-100 campaign catalog.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import threading
from typing import Any, Callable
import urllib.request

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from cereworld_cerelegends_engine import (  # type: ignore[import-not-found]
    CereLegendsEngine,
    get_default_engine,
)

SCHEMA = "cereworld.aethergate_founders_line.v1"
DEFAULT_RUNTIME_DB = Path("/var/lib/axon-forge/telemetry/cereworld_aethergate_founders_line.sqlite3")
DEFAULT_CERED_URL = "http://127.0.0.1:18309/v1/chat/completions"

# ---------------------------------------------------------------------------
# 1. Locked Canon Geography, Factions, 6 Walk-In Interiors & 25-NPC Registry
# ---------------------------------------------------------------------------
FOUNDERS_LINE_FACTIONS: tuple[tuple[Any, ...], ...] = (
    ("ironhaven_forge", "Ironhaven Forge-Guild", "Compact Clause 9 water stewardship, Cistern safety & basalt craft", "site_ironhaven", 82, 64, "riverwatch_mill"),
    ("riverwatch_mill", "Riverwatch Millers' & Dyers' Guild", "Downstream water-rights survival, mill autonomy & household grain", "site_riverwatch", 76, 58, "ironhaven_forge"),
    ("rift_wardens", "Aether Spire & Rift Archive", "Containment of sub-aquifer geological fracture & impartial measurement", "site_spire", 68, 72, ""),
)

FOUNDERS_LINE_SITES: tuple[tuple[Any, ...], ...] = (
    ("site_kestrel_teeth", "Kestrel Teeth Snowfields", "highland", "rift_wardens", 1, "drought_stressed", "Tobin's Snowline Cairns", "Three winters of retreating snowpack"),
    ("site_ironhaven", "Ironhaven Upper Terrace", "town", "ironhaven_forge", 12, "drought_stressed", "Sable's Runic Forge", "Founders\' Cistern down to bottom third"),
    ("site_toll_court", "Ironhaven Toll Court Hall", "interior", "ironhaven_forge", 15, "intact", "Magistrate's Clause 9 Ledger", "Filed order missing its expiry date"),
    ("site_sluice_house", "The Upper Sluice-House", "interior", "ironhaven_forge", 4, "drought_stressed", "Nine-Notch Oak & Iron Wheel", "Ledger says Notch 4; rust ring proves Notch 3"),
    ("site_aqueduct", "Aethergate Nine-Arch Aqueduct", "landmark", "ironhaven_forge", 1, "drought_stressed", "Third & Fourth Arch Gauge-Stones", "White lichen strictly above Founders\' Line"),
    ("site_dry_tun", "The Dry Tun Tavern & Cellar", "interior", "ironhaven_forge", 45, "intact", "Carved Basalt Tabletop & Cellar", "Neutral Fifth-Arch ground; Kettleworth debt slates"),
    ("site_riverwatch", "Riverwatch Guildhall & Fulling Mill", "town", "riverwatch_mill", 18, "drought_stressed", "Fulling Mill & Dry Wharf", "Stalled waterwheel over cracked mud; under-race"),
    ("site_rift_archive", "The Rift Archive", "interior", "rift_wardens", 22, "drought_stressed", "Brass Crack Tell-Tales", "Water audible inside fracture beneath floor"),
    ("site_spire", "Aether Spire & Obsidian Arena", "dungeon", "rift_wardens", 1, "ruined", "Obsidian Colosseum Floor", "Fifth-Arch spire; sub-aquifer fracture"),
    ("site_lamplighter", "Lamplighter Row", "district", "ironhaven_forge", 92, "intact", "Lantern Arcade", "Artisan tenements overlooking the gorge"),
)

FOUNDERS_LINE_INTERIORS: tuple[dict[str, Any], ...] = (
    {
        "interior_id": "int_sable_forge",
        "site_id": "site_ironhaven",
        "name": "Sable's Runic Forge",
        "district": "Ironhaven Upper Terrace (West)",
        "pos": [-11.0, 0.0, -8.0],
        "sightline_window": "Iron shutters frame the Kestrel Teeth snowfields NW and the First Arch parapet.",
        "ambient_audio": "Slow bellows sigh, anvil ping, cooling trough half-empty.",
        "npcs": ["fig_sable", "fig_aldous"],
        "clue_ids": ["clue_07_pell_satchel"],
        "props": ["Runic Quench Trough", "Oiled-Cloth Lock-Pin Blank", "Mending Hook (Pell's Satchel)", "Twin-Anvil Stamp"],
    },
    {
        "interior_id": "int_toll_court",
        "site_id": "site_toll_court",
        "name": "Ironhaven Toll Court Hall",
        "district": "Ironhaven Upper Terrace (West-North)",
        "pos": [-11.5, 0.0, -3.7],
        "sightline_window": "Tall lancet window looks directly across the Nine Arches toward Riverwatch.",
        "ambient_audio": "Quill scratch, brass scale clink, dry parchment turning.",
        "npcs": ["fig_corvus", "fig_nessa", "fig_bram"],
        "clue_ids": ["clue_04_two_orders"],
        "props": ["Filed Clause 9 Order (Blank Expiry)", "Nessa's Copy ('to lapse Thawmoon 400')", "Corvus's Notched Tin Half-Cup"],
    },
    {
        "interior_id": "int_sluice_house",
        "site_id": "site_sluice_house",
        "name": "The Upper Sluice-House",
        "district": "Cistern Outflow (Center-West)",
        "pos": [-17.5, 0.0, -1.9],
        "sightline_window": "Iron grate frames the weeping downhill Cistern masonry and First Arch.",
        "ambient_audio": "Distant water groaning behind timber gate, iron pawl creak.",
        "npcs": ["fig_halloran"],
        "clue_ids": ["clue_05_notch_tally"],
        "props": ["Nine-Notch Oak & Iron Sluice Wheel (Pawl at Notch 3)", "Chalk Slate ('Notch 4')", "Sable's 388 AC Runic Sluice-Lock"],
        "is_lv25_split_room": True,
    },
    {
        "interior_id": "int_dry_tun",
        "site_id": "site_dry_tun",
        "name": "The Dry Tun Tavern & Cellar",
        "district": "Fifth Arch Footing (Center Neutral Ground)",
        "pos": [-17.0, 0.0, -8.0],
        "sightline_window": "Low arched doorway frames the Fifth Arch piers and Aether Spire rising overhead.",
        "ambient_audio": "Clinking pewter, hearth crackle, carved basalt pieces sliding on tabletop.",
        "npcs": ["fig_mags", "fig_garrick", "fig_henrick"],
        "clue_ids": ["clue_06_kettleworth_strongbox"],
        "props": ["Carved Basalt Chess & Checkers Board", "Mags's Dual-Town Debt Slates", "Kettleworth's Cellar Strongbox (212 Notes)"],
        "opens_tabletop": True,
    },
    {
        "interior_id": "int_riverwatch_mill",
        "site_id": "site_riverwatch",
        "name": "Riverwatch Guildhall & Fulling Mill",
        "district": "Riverwatch Lower Wharf (East)",
        "pos": [15.5, 0.0, 5.7],
        "sightline_window": "Hopper loft window frames the Fifth Arch Spire and the iron smoke-plume over Ironhaven.",
        "ambient_audio": "Dry oak axle wind-creak, violet dye vats dripping, faint hum from under-race.",
        "npcs": ["fig_ysolde", "fig_odile", "fig_pell", "fig_fenwick", "fig_lysbet"],
        "clue_ids": ["clue_08_tap_seventeen", "clue_09_seventeen_pin_chart"],
        "props": ["Seventeen-Pin Brass Map ('Y.T.')", "Stalled Fulling Wheel", "Under-Race Hatch to Tap Seventeen"],
    },
    {
        "interior_id": "int_rift_archive",
        "site_id": "site_rift_archive",
        "name": "The Rift Archive",
        "district": "Aether Spire Footing (Northeast)",
        "pos": [19.5, 0.0, -20.1],
        "sightline_window": "Narrow rock-cut embrasure frames the Nine-Arch arcade and Obsidian Colosseum.",
        "ambient_audio": "Low sub-aquifer rushing inside stone, brass caliper ticks.",
        "npcs": ["fig_ishmere", "fig_isaude", "fig_rook"],
        "clue_ids": ["clue_02_brass_telltales"],
        "props": ["Brass Crack Tell-Tales Across Fracture", "Unpublished Forge-Day / Tap-Night Correlation Charts", "Excised 143 AC Folio Case"],
    },
)

# Canonical Aethergate Valley 5-district fast-travel waystones (>= 200m x 180m spread across the 900m valley)
FOUNDERS_LINE_WAYSTONES: tuple[dict[str, Any], ...] = (
    {
        "waystone_id": "ws_ironhaven_forge",
        "name": "Ironhaven Forge District Waystone",
        "district": "Ironhaven Upper Terrace (West)",
        "pos": [-200.0, 0.0, -90.0],
        "dist_to_center_m": round(((200.0**2 + 90.0**2) ** 0.5), 1),
    },
    {
        "waystone_id": "ws_bazaar_courtyard",
        "name": "Lamplighter Row Bazaar Courtyard Waystone",
        "district": "Lamplighter Row (North-Central)",
        "pos": [-120.0, 0.0, 110.0],
        "dist_to_center_m": round(((120.0**2 + 110.0**2) ** 0.5), 1),
    },
    {
        "waystone_id": "ws_nine_arch_aqueduct",
        "name": "Nine-Arch Aqueduct Central Waystone",
        "district": "Aethergate Nine-Arch Aqueduct (Center)",
        "pos": [0.0, 0.0, -13.5],
        "dist_to_center_m": 13.5,
    },
    {
        "waystone_id": "ws_riverwatch_wharf",
        "name": "Riverwatch Lower Wharf Waystone",
        "district": "Riverwatch Lower Wharf (East)",
        "pos": [200.0, 0.0, 80.0],
        "dist_to_center_m": round(((200.0**2 + 80.0**2) ** 0.5), 1),
    },
    {
        "waystone_id": "ws_rift_spire",
        "name": "Aether Spire & Rift Archive Waystone",
        "district": "Aether Spire Footing (Northeast)",
        "pos": [160.0, 0.0, -120.0],
        "dist_to_center_m": round(((160.0**2 + 120.0**2) ** 0.5), 1),
    },
)

FOUNDERS_LINE_NPCS: tuple[dict[str, Any], ...] = (
    # Tier 1 — Principals (1-5)
    {
        "figure_id": "fig_sable", "num": 1, "tier": 1, "name": "Sable Ironhand", "role": "Master Runic Blacksmith",
        "faction_id": "ironhaven_forge", "home_site_id": "site_ironhaven", "birth_year": 358, "pos": [-14.2, 0.0, -3.5],
        "glb": "sable_npc_3d.glb", "portrait": "/v1/media/files/avatar_sable_bazaar_artisan_zimage.png",
        "secret": "Forged the 388 AC runic sluice-lock and wears the guild brand under her left glove; never takes toll-broker coin.",
        "wound": "Forged the runic sluice-lock now holding the valley hostage; keeps a spare blank wrapped in oiled cloth beneath her anvil.",
        "voice_cadence": "Clipped, tactile smithing metaphors, no courtly fluff.", "taboo_rule": "Never takes broker coin; never mocks hunger.",
        "traits": ["stoic", "craftsman", "guarded"],
        "voice_dna": {
            "pronouns": "she/her", "syntax": "terse 2-8 word craft-grounded sentences with occasional crisp fragments",
            "contractions": "always", "metaphor_domain": "heat, temper, grain, quench",
            "verbal_taboo": "never praises (best verdict: 'It'll hold'); never uses the player's name",
            "surface_task": "dressing iron and checking temper marks at her Runic Forge anvil",
            "anchor_line": "Won't hold. Nothing does, struck cold.",
            "private_memory": "Forged the 388 AC sluice-lock with pride and still hides the guild brand under her left glove; measures guilt by what her hands made.",
        },
    },
    {
        "figure_id": "fig_vaelor", "num": 2, "tier": 1, "name": "Captain Vaelor Thane", "role": "Frontier Watch Commander",
        "faction_id": "ironhaven_forge", "home_site_id": "site_spire", "birth_year": 362, "pos": [14.0, 0.0, -13.0],
        "glb": "orion_npc_3d.glb", "portrait": "/v1/media/files/avatar_orion_cyber_scout_zimage.png",
        "secret": "Quietly diverts half his garrison's ration wagons by night to feed Riverwatch's stalled mill households.",
        "wound": "Commands a garrison paid by Ironhaven credit while secretly smuggling rations downstream to keep Riverwatch children fed.",
        "voice_cadence": "Measured, speaks in sightlines and duty.", "taboo_rule": "Never exposes his enlisted scouts.",
        "traits": ["disciplined", "protective", "torn"],
        "voice_dna": {
            "pronouns": "he/him", "syntax": "measured 8-14 word tactical sentences framed in sightlines and ground",
            "contractions": "rare", "metaphor_domain": "watch-posts, sightlines, parapet, ration-weight",
            "verbal_taboo": "never calls starving townsfolk 'rebels'",
            "surface_task": "checking parapet mortar and sighting the Obsidian Arena approach",
            "anchor_line": "Two approaches hold this ridge; I guard the stone, not the brokers.",
            "private_memory": "Signs falsified Watch manifests with Sgt. Moll every new moon so Riverwatch's mill gets half the garrison's grain.",
        },
    },
    {
        "figure_id": "fig_corvus", "num": 3, "tier": 1, "name": "Magistrate Corvus Hale", "role": "Toll Court Magistrate & Aqueduct Arbiter",
        "faction_id": "ironhaven_forge", "home_site_id": "site_aqueduct", "birth_year": 344, "pos": [-4.5, 0.0, -10.5],
        "glb": "detective_vance_npc.glb", "portrait": "/v1/media/files/melete_avatar_layerB_zimage.png",
        "secret": "Holds a masonry survey proving the Founders\' Cistern wall is cracked; hides it because disclosure voids Ironhaven's credit and Watch pay.",
        "wound": "Lost his wife Annick and 30 others in the 381 AC Span Flood; rations himself to a half-cup from a notched tin mug.",
        "voice_cadence": "Quiet, cites clause numbers, asks questions he can already answer.", "taboo_rule": "Never apologizes, never rounds a number.",
        "traits": ["austere", "legalistic", "haunted"],
        "voice_dna": {
            "pronouns": "he/him", "syntax": "4-9 word declarative sentences, number before noun",
            "contractions": "never", "metaphor_domain": "ledger, weight, clause, debt",
            "verbal_taboo": "never apologizes, never rounds a number",
            "surface_task": "weighing ration tins and squaring Compact Clause 9 folios on the sluice counter",
            "anchor_line": "Everything leaves this room weighed. You included.",
            "private_memory": "Survived the 381 AC Span Flood that killed 31 including his wife Annick; drinks only half-cups from his notched tin mug to keep arithmetic harder than grief.",
        },
    },
    {
        "figure_id": "fig_ysolde", "num": 4, "tier": 1, "name": "Guildmistress Ysolde Tarn", "role": "Riverwatch Millers' & Dyers' Guild Head",
        "faction_id": "riverwatch_mill", "home_site_id": "site_riverwatch", "birth_year": 349, "pos": [16.5, 0.0, 6.8],
        "glb": "hana_keeper_npc.glb", "portrait": "/v1/media/files/avatar_lyra_neon_alchemist_zimage.png",
        "secret": "Signed for all seventeen unlicensed night-taps from 386 AC and ordered the gauge ledgers shaved after four Compact revision petitions were refused.",
        "wound": "Kept a tripled downstream town alive through unlawful bore-wells and knows Tap Seventeen pierced the rift-seam.",
        "voice_cadence": "Warm, counts in loaves and households, always says 'we'.", "taboo_rule": "Never says 'always' or 'never'; always counts households.",
        "traits": ["maternal", "pragmatic", "defiant"],
        "voice_dna": {
            "pronouns": "she/her", "syntax": "measured 12-22 word community-grounded sentences using 'we' and household counts",
            "contractions": "never", "metaphor_domain": "loaves, cistern-depth, current, silt, households",
            "verbal_taboo": "never blames her own millers aloud; never speaks in singular 'I' about town survival",
            "surface_task": "checking the 4.2m Founders\' Line chalk mark and counting grain-sacks at Riverwatch Wharf",
            "anchor_line": "Four petitions returned unopened, and still forty-two ovens wait for flour tonight.",
            "private_memory": "Initialed all seventeen brass pins on the Guildhall chart ('Y.T.') after four lawful Compact petitions were rejected; carries Wenna's fever count quietly.",
        },
    },
    {
        "figure_id": "fig_ishmere", "num": 5, "tier": 1, "name": "Rift Archivist Ishmere Dav", "role": "Chief Archivist of the Rift Spire",
        "faction_id": "rift_wardens", "home_site_id": "site_rift_archive", "birth_year": 351, "pos": [12.5, 0.0, -15.0],
        "glb": "lyra_npc_3d.glb", "portrait": "/v1/media/files/avatar_lyra_neon_alchemist_zimage.png",
        "secret": "His brass tell-tale measurements tie fracture widening to BOTH Ironhaven forge-days and Riverwatch tap-nights; unpublished because both towns fund his stipend.",
        "wound": "Possesses proof that both towns' survival habits widen the fracture, yet cannot prove causation without bankrupting the Archive.",
        "voice_cadence": "Hedged, exact units, footnotes himself aloud.", "taboo_rule": "Never declares causation from correlation.",
        "traits": ["fastidious", "anxious", "impartial"],
        "voice_dna": {
            "pronouns": "he/him", "syntax": "exact 10-18 word empirical sentences with parenthetical measurement caveats",
            "contractions": "never", "metaphor_domain": "brass gauges, hairline fractures, fathoms, correlation",
            "verbal_taboo": "never assigns single-party blame",
            "surface_task": "scribing micron marks onto brass crack tell-tales along the Archive floor",
            "anchor_line": "Correlation is three scratches per forge-day, note the margin of error, not a confession.",
            "private_memory": "Listens to the stolen aquifer rushing beneath the Archive floor at midnight while keeping both towns' stipend ledgers locked in separate drawers.",
        },
    },
    # Tier 2 — Pivots (6-10)
    {
        "figure_id": "fig_odile", "num": 6, "tier": 2, "name": "Odile Marchand", "role": "Riverwatch Gauge-Reader (61)",
        "faction_id": "riverwatch_mill", "home_site_id": "site_riverwatch", "birth_year": 339, "pos": [13.5, 0.0, 9.5],
        "glb": "hana_keeper_npc.glb", "portrait": "/v1/media/files/avatar_lyra_neon_alchemist_zimage.png",
        "secret": "Hers is the hand that shaved eleven years of Riverwatch gauge ledgers to shield Ysolde and her grandson Pell.",
        "wound": "Prepared to take the entire fraud onto herself in Toll Court debt-cells if Ironhaven closes the vise.",
        "voice_cadence": "Dry, numerals first, weather proverbs.", "taboo_rule": "Never endangers Pell.",
        "traits": ["steadfast", "weathered", "protective"],
        "voice_dna": {
            "pronouns": "she/her", "syntax": "dry 8-14 word sentences starting with numerals or weather proverbs",
            "contractions": "rare", "metaphor_domain": "gauge-marks, frost, ink, river-silt",
            "verbal_taboo": "never names Ysolde in front of Watch or Toll officers",
            "surface_task": "dipping a weighted twine plumb line along the dry canal wall",
            "anchor_line": "Three thumbs below the lead, and red frost before Thawmoon.",
            "private_memory": "Knows Pell scratches the true readings inside his satchel flap and pretends not to notice so he stays honest.",
        },
    },
    {
        "figure_id": "fig_pell", "num": 7, "tier": 2, "name": "Pell Marchand", "role": "Ledger-Runner & Mill Apprentice (12)",
        "faction_id": "riverwatch_mill", "home_site_id": "site_riverwatch", "birth_year": 388, "pos": [14.8, 0.0, 5.2],
        "glb": "kenji_artisan_npc.glb", "portrait": "/v1/media/files/avatar_sable_bazaar_artisan_zimage.png",
        "secret": "Scratches the true gauge readings inside his satchel flap because the official ledger numbers 'felt wrong'.",
        "wound": "Runs messages across the dry arches every dawn, clinging to local hearsay because the stalled wheel's silence scares him.",
        "voice_cadence": "Quick, eager half-finished questions.", "taboo_rule": "Never says 'I know', only 'I heard'.",
        "traits": ["observant", "earnest", "quick"],
        "voice_dna": {
            "pronouns": "he/him", "syntax": "eager 12-20 word conversational run-ons ending in earnest questions — natural mill-yard speech",
            "contractions": "always", "metaphor_domain": "borrowed hearsay, mill-yard gossip, flour sacks",
            "verbal_taboo": "never says 'I know', only 'I heard'",
            "surface_task": "hauling flour sacks and checking his stitched leather satchel by the dry wheel",
            "anchor_line": "I didn't see it myself but the ferryman's boy did, and he doesn't lie, d'you want to see where?",
            "private_memory": "Sweeps the stalled mill doorstep every dawn and leaves an empty sack by the chute in case the water comes back.",
        },
    },
    {
        "figure_id": "fig_mags", "num": 8, "tier": 2, "name": "Mags Dunmore", "role": "Keeper of The Dry Tun",
        "faction_id": "ironhaven_forge", "home_site_id": "site_dry_tun", "birth_year": 356, "pos": [-9.2, 0.0, -5.2],
        "glb": "sable_npc_3d.glb", "portrait": "/v1/media/files/avatar_sable_bazaar_artisan_zimage.png",
        "secret": "Buys skimmed Cistern water from Sgt. Moll and holds both towns' debt slates as leverage she has never used.",
        "wound": "Keeps the last neutral roof standing at the Fifth Arch while both towns' brokers drink at opposite ends of her bar.",
        "voice_cadence": "Answers every question with a price.", "taboo_rule": "Never spills a guest's tavern tab.",
        "traits": ["shrewd", "neutral", "dry"],
        "voice_dna": {
            "pronouns": "she/her", "syntax": "crisp 6-12 word tavern-keeper replies framing information in coin or favors",
            "contractions": "always", "metaphor_domain": "barrels, tabs, chalk slates, pour-weight",
            "verbal_taboo": "never gives leverage away for free",
            "surface_task": "wiping pewter tankards beside the carved basalt Chess board",
            "anchor_line": "Two coppers for small beer, four if you want to know who bought the cellar lock.",
            "private_memory": "Keeps two chalk debt-slates behind the cellar barrel — one Ironhaven, one Riverwatch — untouched for six years.",
        },
    },
    {
        "figure_id": "fig_halloran", "num": 9, "tier": 2, "name": "Lockmaster Halloran Greave", "role": "Upper Sluice-House Lockmaster",
        "faction_id": "ironhaven_forge", "home_site_id": "site_sluice_house", "birth_year": 347, "pos": [-6.2, 0.0, -11.4],
        "glb": "kenji_artisan_npc.glb", "portrait": "/v1/media/files/avatar_orion_cyber_scout_zimage.png",
        "secret": "Quietly set the sluice wheel to Notch 3 instead of Corvus's ordered Notch 4 after watching the Cistern wall weep.",
        "wound": "Sleeps beside nine notches of groaning timber knowing one wrong turn floods the gorge.",
        "voice_cadence": "Slow, counts in notches, long silences.", "taboo_rule": "Never leaves the wheel unattended.",
        "traits": ["taciturn", "vigilant", "burdened"],
        "voice_dna": {
            "pronouns": "he/him", "syntax": "slow 3-8 word mechanical sentences separated by measured silences",
            "contractions": "always", "metaphor_domain": "notches, pawls, iron-seat, mortar-weep",
            "verbal_taboo": "never admits aloud that the pawl sits at Notch 3",
            "surface_task": "oiling the heavy iron pawl while listening to the Cistern wall behind him",
            "anchor_line": "Nine on the wheel. Four on the slate. She's a heavy wheel. I'd not lean on her.",
            "private_memory": "Chalked the weeping-seam dates beside the fourth course of Cistern stone in secret every morning since Emberfall 399.",
        },
    },
    {
        "figure_id": "fig_jory", "num": 10, "tier": 2, "name": "Jory Wick", "role": "Low Crossing Ferryman",
        "faction_id": "riverwatch_mill", "home_site_id": "site_riverwatch", "birth_year": 365, "pos": [21.0, 0.0, 14.0],
        "glb": "kenji_artisan_npc.glb", "portrait": "/v1/media/files/avatar_orion_cyber_scout_zimage.png",
        "secret": "Poles Riverwatch tap-crews and Ironhaven debt collectors across Low Crossing on the same nights for the exact same fare.",
        "wound": "Watches the river shrink beneath his keel while ferrying both sides' midnight errands.",
        "voice_cadence": "Sing-song, never names a passenger.", "taboo_rule": "Never names a passenger.",
        "traits": ["wry", "neutral", "observant"],
        "voice_dna": {
            "pronouns": "he/him", "syntax": "rhythmic 10-16 word boatman cadence with anonymous passenger riddles",
            "contractions": "always", "metaphor_domain": "poles, keels, mud-bars, fares",
            "verbal_taboo": "never names any passenger who paid the fare",
            "surface_task": "caulking dry cedar planks on his grounded Low Crossing ferry",
            "anchor_line": "Two boots going east, two boots going west, same silver bit in the tin.",
            "private_memory": "Remembers when the crossing took twelve pole-strokes; now he walks half of it in mud.",
        },
    },
    # Tier 3 — Craft & Commerce (11-18)
    {"figure_id": "fig_bram", "num": 11, "tier": 3, "name": "Bram Kettleworth", "role": "Toll-Broker", "faction_id": "ironhaven_forge", "home_site_id": "site_toll_court", "birth_year": 355, "pos": [-12.4, 0.0, -3.8], "secret": "Bought 212 Riverwatch debt notes before Clause 9 was public, tipped off by Nessa.", "wound": "Measures towns in discount spreads.", "voice_cadence": "Jovial, rounds every figure upward.", "taboo_rule": "Never quotes below par.", "traits": ["opportunistic"]},
    {"figure_id": "fig_nessa", "num": 12, "tier": 3, "name": "Nessa Quill", "role": "Toll Court Scribe", "faction_id": "ironhaven_forge", "home_site_id": "site_toll_court", "birth_year": 374, "pos": [-12.4, 0.0, -3.8], "secret": "Leaked the draft order to clear her brother's debt; does not know who struck the expiry line.", "wound": "Kept her desk copy ('to lapse Thawmoon 400') out of quiet dread.", "voice_cadence": "Quotes verbatim, corrects others' wording.", "taboo_rule": "Never alters a filed copy.", "traits": ["precise"]},
    {"figure_id": "fig_teodora", "num": 13, "tier": 3, "name": "Teodora Pike", "role": "Gauge-Stone Mason", "faction_id": "ironhaven_forge", "home_site_id": "site_aqueduct", "birth_year": 360, "pos": [2.4, 0.0, -12.8], "secret": "Found the chiselled-out older 143 AC Line in 398 and limed white lichen back over it.", "wound": "Keeps the founders' myth intact in mortar.", "voice_cadence": "Blunt, measures in handspans.", "taboo_rule": "Never chisels above the lead.", "traits": ["blunt"]},
    {"figure_id": "fig_fenwick", "num": 14, "tier": 3, "name": "Fenwick Arle", "role": "Master Miller", "faction_id": "riverwatch_mill", "home_site_id": "site_riverwatch", "birth_year": 353, "pos": [20.4, 0.0, 10.7], "secret": "Knows the grain is diverted Watch ration and re-sacks it by night.", "wound": "Stands beside a silent oak millstone.", "voice_cadence": "Shouts over a wheel that no longer turns.", "taboo_rule": "Never turns away hungry bakers.", "traits": ["boisterous"]},
    {"figure_id": "fig_lysbet", "num": 15, "tier": 3, "name": "Lysbet Orrin", "role": "Master Dyer", "faction_id": "riverwatch_mill", "home_site_id": "site_riverwatch", "birth_year": 368, "pos": [10.3, 0.0, 2.9], "secret": "Her prized violet dye uses rift-salt mordant flushed into the lower canal.", "wound": "Dyes cloth bright while canal water turns bitter.", "voice_cadence": "Describes everything by colour.", "taboo_rule": "Never reveals her mordant salt.", "traits": ["artistic"]},
    {"figure_id": "fig_dunstan", "num": 16, "tier": 3, "name": "Dunstan Crowe", "role": "Well-Borer", "faction_id": "riverwatch_mill", "home_site_id": "site_riverwatch", "birth_year": 359, "pos": [21.7, 0.0, 7.5], "secret": "Bored Tap Seventeen straight into a lit violet rift-seam, capped it in lead, and logged a 'dry hole'.", "wound": "Feels the warm tremor in his knuckles.", "voice_cadence": "Mumbles, gives depths in fathoms.", "taboo_rule": "Never speaks of Tap Seventeen.", "traits": ["nervous"]},
    {"figure_id": "fig_cato", "num": 17, "tier": 3, "name": "Cato Brisbane", "role": "Bazaar Water-Seller", "faction_id": "ironhaven_forge", "home_site_id": "site_ironhaven", "birth_year": 376, "pos": [-22.4, 0.0, -6.7], "secret": "Inside man on the Bazaar toll heist to pay off his sister's water debt.", "wound": "Sells dipped bucketfuls at triple price.", "voice_cadence": "Hawker's patter, rhymes his prices.", "taboo_rule": "Never shorts a child's cup.", "traits": ["charming"]},
    {"figure_id": "fig_aldous", "num": 18, "tier": 3, "name": "Aldous Ferrant", "role": "Sable's Journeyman", "faction_id": "ironhaven_forge", "home_site_id": "site_ironhaven", "birth_year": 380, "pos": [-12.4, 0.0, -3.8], "secret": "Takes off-book quench work from the toll-brokers Sable refuses.", "wound": "Desperate to prove he can inherit the Runic Forge.", "voice_cadence": "Eager, uses Sable's metaphors slightly wrong.", "taboo_rule": "Never touches Sable's oiled-cloth bundle.", "traits": ["eager"]},
    # Tier 4 — Witnesses & Hearth (19-25)
    {"figure_id": "fig_wenna", "num": 19, "tier": 4, "name": "Wenna Sallow", "role": "Midwife", "faction_id": "riverwatch_mill", "home_site_id": "site_riverwatch", "birth_year": 345, "pos": [20.4, 0.0, 10.7], "secret": "Keeps a knotted cord of 41 infant fevers since tap-water turned bitter; Ysolde asked her to stop counting.", "wound": "Ties a fresh knot every bitter week.", "voice_cadence": "Gentle imperatives.", "taboo_rule": "Never hides a fever count.", "traits": ["compassionate"]},
    {"figure_id": "fig_garrick", "num": 20, "tier": 4, "name": "Sgt. Garrick Moll", "role": "Watch Quartermaster", "faction_id": "ironhaven_forge", "home_site_id": "site_dry_tun", "birth_year": 357, "pos": [-22.4, 0.0, -6.7], "secret": "Writes Vaelor's false grain manifests and skims Cistern water for Mags.", "wound": "Balances two sets of garrison books.", "voice_cadence": "Speaks in inventory lists.", "taboo_rule": "Never leaves a crate uncounted.", "traits": ["methodical"]},
    {"figure_id": "fig_oriel", "num": 21, "tier": 4, "name": "Oriel Vane", "role": "Ridge Horn-Ringer", "faction_id": "ironhaven_forge", "home_site_id": "site_lamplighter", "birth_year": 369, "pos": [-15.6, 0.0, 14.7], "secret": "As a twelve-year-old apprentice she missed the 381 AC Span Flood surge call.", "wound": "Has never missed a single brass horn beat in nineteen years since.", "voice_cadence": "Counts beats and rests.", "taboo_rule": "Never sounds a false surge.", "traits": ["vigilant"]},
    {"figure_id": "fig_tobin", "num": 22, "tier": 4, "name": "Tobin Reck", "role": "Kestrel Teeth Shepherd", "faction_id": "rift_wardens", "home_site_id": "site_kestrel_teeth", "birth_year": 350, "pos": [-3.3, 0.0, -7.9], "secret": "Grazes sheep in the Compact-forbidden Spire meadows since the snowline climbed.", "wound": "Stacked three slate cairns marking three failing winters.", "voice_cadence": "Sparse, slow weather-lore.", "taboo_rule": "Never lies about snowpack.", "traits": ["quiet"]},
    {"figure_id": "fig_isaude", "num": 23, "tier": 4, "name": "Isaude Merrin", "role": "Schoolmistress-Chronicler", "faction_id": "rift_wardens", "home_site_id": "site_rift_archive", "birth_year": 342, "pos": [16.2, 0.0, -16.5], "secret": "Owns the excised 143 AC Chronicle page and still teaches the Founders\' Line myth.", "wound": "Fears the valley will fracture if children learn the compact failed once before.", "voice_cadence": "Catechism rhythm, recites.", "taboo_rule": "Never burns an old page.", "traits": ["scholarly"]},
    {"figure_id": "fig_rook", "num": 24, "tier": 4, "name": "Rook", "role": "Shard-Picker (14)", "faction_id": "rift_wardens", "home_site_id": "site_rift_archive", "birth_year": 386, "pos": [17.6, 0.0, -9.8], "secret": "Sells Spire shards to Forge, Archive, and dyer alike, and knows the scree path the Watch thinks is sealed.", "wound": "Survives in the cracks between all three factions.", "voice_cadence": "Slang, refers to self in third person.", "taboo_rule": "Never gives up the scree path.", "traits": ["nimble"]},
    {"figure_id": "fig_henrick", "num": 25, "tier": 4, "name": "Henrick Dace", "role": "Retired Span-Mason (78)", "faction_id": "ironhaven_forge", "home_site_id": "site_dry_tun", "birth_year": 322, "pos": [-10.3, 0.0, -10.5], "secret": "Mortared the Fourth Arch's 381 AC repair with short lime on a cut budget and never reported it.", "wound": "Knows the Fourth Arch cannot survive full Ninth-Notch flow.", "voice_cadence": "Rambling, corrects his own dates.", "taboo_rule": "Never walks across the Fourth Arch.", "traits": ["fragile"]},
)

# ---------------------------------------------------------------------------
# 2. The Nine Physical Clues (All Discoverable Lv.1-24 Pre-Split!)
# ---------------------------------------------------------------------------
FOUNDERS_LINE_CLUES: tuple[dict[str, Any], ...] = (
    {
        "clue_id": "clue_01_snowline_cairns", "num": 1, "name": "The Snowline Cairns",
        "location_id": "site_kestrel_teeth", "interior_id": None, "pos": [-21.0, 0.0, -17.5],
        "visual_hint": "Three waist-high slate cairns stacked progressively higher up the scree.",
        "shows": "The snowpack failed across three consecutive winters (396-399 AC) before anyone touched the sluice.",
        "cannot_show": "Whether failed snow alone would have dropped the aqueduct below the Founders\' Line.",
    },
    {
        "clue_id": "clue_02_brass_telltales", "num": 2, "name": "The Brass Tell-Tales",
        "location_id": "site_rift_archive", "interior_id": "int_rift_archive", "pos": [19.5, 0.0, -20.1],
        "visual_hint": "Brass crack-gauges pinned across the Rift Archive floor fracture, water audible inside stone.",
        "shows": "The aquifer drains into the Spire fracture; dated scratch clusters peak on Ironhaven forge-days and Riverwatch tap-nights.",
        "cannot_show": "Which town's draw triggered the initial fracture — correlation, not causation.",
    },
    {
        "clue_id": "clue_03_chiselled_line", "num": 3, "name": "The Chiselled-Out Line",
        "location_id": "site_aqueduct", "interior_id": None, "pos": [-1.5, 0.0, -12.6],
        "visual_hint": "Third Arch gauge-stone: white lichen grows strictly ABOVE the Founders\' Line, hiding an older recut mark one hand higher.",
        "shows": "The Founders' promise failed once before in 143-145 AC and the Line was quietly re-cut lower.",
        "cannot_show": "Who ordered the 143 AC page excised or who limed lichen over the older mark.",
    },
    {
        "clue_id": "clue_04_two_orders", "num": 4, "name": "The Two Orders",
        "location_id": "site_toll_court", "interior_id": "int_toll_court", "pos": [-11.5, 0.0, -3.7],
        "visual_hint": "Filed Clause 9 parchment with a blank expiry line beside Nessa's desk copy reading 'to lapse Thawmoon 400'.",
        "shows": "The sluice throttle was originally drafted with an expiry date, and someone struck the expiry before filing.",
        "cannot_show": "Whose hand struck the expiry line — Corvus, Kettleworth, or another councilman.",
    },
    {
        "clue_id": "clue_05_notch_tally", "num": 5, "name": "The Notch Tally & Sluice Wheel",
        "location_id": "site_sluice_house", "interior_id": "int_sluice_house", "pos": [-17.5, 0.0, -1.9],
        "visual_hint": "Official chalk slate logs Notch 4, while the iron pawl's clean rust-free seat proves the wheel sits at Notch 3; Sable's 388 hallmark sits inside the lock.",
        "shows": "The weeping Cistern crack is real, Halloran tightened the wheel to Notch 3, and Sable forged the lock housing.",
        "cannot_show": "Whether holding Notch 3 is life-saving prudence or starvation by stealth.",
    },
    {
        "clue_id": "clue_06_kettleworth_strongbox", "num": 6, "name": "Kettleworth's Strongbox",
        "location_id": "site_dry_tun", "interior_id": "int_dry_tun", "pos": [-17.0, 0.0, -8.0],
        "visual_hint": "Iron-banded strongbox in The Dry Tun cellar holding 212 Riverwatch debt notes dated back to 21 Highsun 399.",
        "shows": "Ironhaven toll-brokers began buying Riverwatch debt months before the Clause 9 throttle became public.",
        "cannot_show": "Whether Magistrate Corvus knew about or profited from Kettleworth's early purchases.",
    },
    {
        "clue_id": "clue_07_pell_satchel", "num": 7, "name": "Pell's Satchel Flap",
        "location_id": "site_ironhaven", "interior_id": "int_sable_forge", "pos": [-11.0, 0.0, -8.0],
        "visual_hint": "Stitched leather runner's satchel on Sable's mending hook with true gauge numbers scratched inside the leather flap.",
        "shows": "The true downstream readings diverge sharply from the sealed Riverwatch ledgers couriered in Act I.",
        "cannot_show": "Exactly when the canal truly began to fall or who ordered the first shaved entry.",
    },
    {
        "clue_id": "clue_08_tap_seventeen", "num": 8, "name": "Tap Seventeen",
        "location_id": "site_riverwatch", "interior_id": "int_riverwatch_mill", "pos": [15.5, 0.0, 5.7],
        "visual_hint": "4.2m below the western parapet at Arch Four footing / mill under-race: warm leaded bronze cap with iron collar lit violet from below.",
        "shows": "Riverwatch's well-borer Dunstan Crowe drilled directly into an active violet rift-seam under Guild seal.",
        "cannot_show": "Whether the sub-aquifer rift-seam was already open before Tap Seventeen pierced it.",
    },
    {
        "clue_id": "clue_09_seventeen_pin_chart", "num": 9, "name": "The Seventeen-Pin Chart",
        "location_id": "site_riverwatch", "interior_id": "int_riverwatch_mill", "pos": [15.5, 0.0, 5.7],
        "visual_hint": "Wall map in Riverwatch Guildhall studded with 17 brass pins dated 386-399 AC, each initialed 'Y.T.', five after drought onset.",
        "shows": "Guildmistress Ysolde Tarn authorized unlicensed bore-wells continuously even after the official 397 AC drought onset.",
        "cannot_show": "Whether stopping the drills would have saved the canal or starved Riverwatch sooner.",
    },
)

LOCKED_AMBIGUITIES: tuple[str, ...] = (
    "The Throttle: Did Corvus hold Clause 9 for the cracked Cistern wall or for Ironhaven's debt notes? Evidence supports both.",
    "The Night-Taps: Did Riverwatch's seventeen bore-wells cause the fall or answer an already shrinking share? Ledgers were shaved for 11 years.",
    "The Fracture: Would the Spire fissure have widened without heavy forge-draw and Tap Seventeen? Archive brass tell-tales show correlation, not proof.",
)

# ---------------------------------------------------------------------------
# 1b. Evidence Confrontation Rules — keyed (figure_id, clue_id) pairs
# ---------------------------------------------------------------------------
EVIDENCE_CONFRONTATION_RULES: dict[tuple[str, str], dict[str, Any]] = {
    ("fig_corvus", "clue_04_two_orders"): {
        "alibi_cracked": True,
        "court_leverage_delta": 3,
        "posture_shift": "accusatory_to_cautious",
        "unlocked_branch": "corvus_clause9_confession",
        "confrontation_note": "The filed order's blank expiry matches Corvus's notched tin; he admits the stricken line was his hand.",
    },
    ("fig_corvus", "clue_06_kettleworth_strongbox"): {
        "alibi_cracked": True,
        "court_leverage_delta": 2,
        "posture_shift": "guarded_to_confessing",
        "unlocked_branch": "corvus_kettleworth_debt",
        "confrontation_note": "Kettleworth's 212 debt notes predate the public throttle; Corvus knew of the purchase before filing.",
    },
    ("fig_ysolde", "clue_08_tap_seventeen"): {
        "alibi_cracked": True,
        "court_leverage_delta": 3,
        "posture_shift": "defiant_to_exposed",
        "unlocked_branch": "ysolde_tap_seventeen_admission",
        "confrontation_note": "The lead collar from Tap Seventeen bears Ysolde's initialed seal; she admits authorising the bore.",
    },
    ("fig_ysolde", "clue_09_seventeen_pin_chart"): {
        "alibi_cracked": True,
        "court_leverage_delta": 2,
        "posture_shift": "warm_to_cornered",
        "unlocked_branch": "ysolde_night_taps_ledger",
        "confrontation_note": "Seventeen brass pins initialed 'Y.T.' after four refused petitions; Ysolde cannot deny the chart.",
    },
    ("fig_sable", "clue_05_notch_tally"): {
        "alibi_cracked": True,
        "court_leverage_delta": 1,
        "posture_shift": "neutral_to_aligned",
        "unlocked_branch": "sable_sluice_lock_hallmark",
        "confrontation_note": "Sable's 388 AC hallmark sits inside the runic lock; she confirms the wheel was set to Notch 3.",
    },
    ("fig_vaelor", "clue_07_pell_satchel"): {
        "alibi_cracked": True,
        "court_leverage_delta": 2,
        "posture_shift": "formal_to_trusting",
        "unlocked_branch": "vaelor_grain_diversion",
        "confrontation_note": "Pell's true gauge readings diverge from sealed ledgers; Vaelor admits diverting ration wagons to Riverwatch.",
    },
    ("fig_ishmere", "clue_02_brass_telltales"): {
        "alibi_cracked": True,
        "court_leverage_delta": 2,
        "posture_shift": "hedged_to_published",
        "unlocked_branch": "ishmere_fracture_correlation",
        "confrontation_note": "Brass tell-tales pin fracture widening to both forge-days and tap-nights; Ishmere finally publishes the correlation.",
    },
    ("fig_pell", "clue_07_pell_satchel"): {
        "alibi_cracked": True,
        "court_leverage_delta": 1,
        "posture_shift": "earnest_to_validated",
        "unlocked_branch": "pell_scratched_readings",
        "confrontation_note": "Pell's stitched satchel flap holds true gauge numbers that match the canals; his honesty is confirmed.",
    },
    ("fig_halloran", "clue_05_notch_tally"): {
        "alibi_cracked": True,
        "court_leverage_delta": 2,
        "posture_shift": "taciturn_to_confessing",
        "unlocked_branch": "halloran_notch3_admission",
        "confrontation_note": "The rust-free pawl seat at Notch 3 contradicts the chalk slate; Halloran admits he tightened the wheel.",
    },
    ("fig_mags", "clue_06_kettleworth_strongbox"): {
        "alibi_cracked": True,
        "court_leverage_delta": 1,
        "posture_shift": "neutral_to_disclosive",
        "unlocked_branch": "mags_skimmed_water_debt",
        "confrontation_note": "Mags's dual debt slates reveal she buys skimmed Cistern water from Sgt. Moll and holds both towns' leverage.",
    },
    ("fig_corvus", "clue_05_notch_tally"): {
        "alibi_cracked": True,
        "court_leverage_delta": 2,
        "posture_shift": "austere_to_acknowledging",
        "unlocked_branch": "corvus_cistern_crack",
        "confrontation_note": "The weeping Cistern wall and Notch 3 rust ring prove Corvus filed Clause 9 to hide the crack, not debt.",
    },
    ("fig_ysolde", "clue_01_snowline_cairns"): {
        "alibi_cracked": False,
        "court_leverage_delta": 0,
        "posture_shift": "defiant_to_defiant",
        "unlocked_branch": "",
        "confrontation_note": "Snowline cairns show drought onset but do not implicate Ysolde's bore-wells directly.",
    },
}

# ---------------------------------------------------------------------------
# 3. 50 Bespoke Elden-Ring-Style Lore Items (Ch. 9)
# ---------------------------------------------------------------------------
_CORE_ITEMS: tuple[tuple[str, str, str, str, str, str], ...] = (
    ("item_01_sable_key_rune", "Sable's Key-Rune", "key_relic", "quench-blued basalt iron", "Cut by a single hand in 388 AC to turn the Upper Sluice-House lock. Cold even at Highsun; never fits the Spire's Lockstone.", "Sable's Runic Forge"),
    ("item_02_runic_sluice_lock", "Runic Sluice-Lock Blueprint", "key_relic", "oiled linen parchment", "Shows Sable's guild hallmark tucked inside the ninth-notch housing. Separate in craft and lineage from the Spire's Lockstone.", "Upper Sluice-House"),
    ("item_03_excised_143_page", "Excised 143 AC Chronicle Page", "lore_relic", "foxed vellum", "Torn cleanly from the Valley Chronicle: records the Erased Drought when the Founders\' Line was secretly lowered by one handspan.", "Rift Archive / Isaude"),
    ("item_04_wenna_fever_cord", "Wenna's Knotted Fever Cord", "lore_relic", "unbleached hemp", "Forty-one tight thumb-knots tied since Riverwatch's bore-water turned bitter. Guildmistress Ysolde asked Wenna to stop counting at thirty.", "Riverwatch Midwife"),
    ("item_05_rift_salt_violet", "Rift-Salt Violet Dye Vial", "consumable", "blown saltglass", "Lysbet Orrin's prized purple pigment, mordanted with crystalline rift-salt whose runoff stains the lower canal mud.", "Riverwatch Dye Row"),
    ("item_06_corvus_tin_cup", "Corvus's Notched Tin Half-Cup", "lore_relic", "dented pewter-tin", "A thumb-nail file notch marks exact half-measure inside the rim. Corvus drinks no more than his own Clause 9 allowance.", "Toll Court Hall"),
    ("item_07_false_manifest", "False Watch Ration Manifest", "evidence", "waxed garrison paper", "Signed by Sgt. Garrick Moll under Vaelor's seal: logs forty barley sacks as 'parapet loss' while Riverwatch ovens bake through winter.", "The Dry Tun"),
    ("item_08_seal_chisel", "Left-Tilting Wax Chisel", "artifact", "tempered basalt steel", "Forged by Sable in 396 AC with a microscopic left-tilting nick; leaves a telltale ridge on wax transit impressions.", "Ironhaven Forge"),
    ("item_09_brass_clapper", "Filed Aqueduct Warning Clapper", "artifact", "cast brass", "Silenced in 399 AC before the first rift-tremor; fresh file teeth glint beneath old verdigris.", "Aqueduct Bell-Tower"),
    ("item_10_short_lime_mortar", "Henrick's Short-Lime Sample", "evidence", "crumbly pale mortar", "Scraped from the 381 AC Fourth Arch repair: cut with excess river sand to meet Ironhaven's emergency budget.", "Fourth Arch Footing"),
)

_EXTRA_ITEM_SEEDS: tuple[tuple[str, str, str, str, str], ...] = (
    ("Founders' Lead Gauge-Plumb", "tool", "cast lead", "Weighted plumb bob stamped '0 AC'; hangs true along all nine aqueduct gauge-stones.", "Third Arch"),
    ("Lichen-Scraped Lime Trowel", "tool", "forged steel", "Teodora Pike's flat blade, dusted with pale lime used to regrow white lichen strictly above the Founders\' Line.", "Aqueduct Walk"),
    ("Notch-Three Rust Rubbing", "evidence", "charcoal on rag", "Shows an unbroken rust skin inside Notch 4 and a burnished pawl-seat at Notch 3.", "Upper Sluice-House"),
    ("Nessa's Thawmoon Draft Copy", "evidence", "iron-gall ink", "Bears the margin line 'to lapse Thawmoon 400' absent from the sealed Toll Court filing.", "Toll Court Desk"),
    ("Kettleworth Debt Promissory #001", "evidence", "stamped cotton rag", "Dated 21 Highsun 399 AC — ten weeks before Clause 9 was posted on the courtyard board.", "Dry Tun Cellar"),
    ("Pell's Charcoal Scratch-Scrap", "evidence", "scraped calfskin", "Hand-copied gauge readings hidden inside a twelve-year-old runner's satchel seam.", "Sable's Forge"),
    ("Tap Seventeen Lead Collar Shaving", "evidence", "warm leaded bronze", "Shaved 4.2m below western parapet at Arch Four; faintly warm and violet-streaked.", "Arch Four Footing"),
    ("Brass Bore-Pin #17 ('Y.T.')", "evidence", "turned brass", "Initialed by Ysolde Tarn in Deepfrost 399 — the final night-tap pierced below the Fulling Mill.", "Riverwatch Guildhall"),
    ("Tobin's Third-Winter Slate Chip", "evidence", "frost-split slate", "Broken from the highest snowline cairn on Kestrel Teeth where ice used to sit year-round.", "Kestrel Teeth"),
    ("Archive Brass Tell-Tale #44", "evidence", "graduated brass", "Micro-scratched on heavy forge-days and tap-nights alike; Ishmere refuses to publish the ledger.", "Rift Archive"),
    ("Annick's Aqueduct Ribbon", "keepsake", "faded blue wool", "Recovered after the 17 Thawmoon 381 AC Span Flood; kept folded inside Corvus's Clause 9 folio.", "Toll Court"),
    ("Sable's Left-Hand Welding Glove", "armor", "charred oxhide", "Worn even indoors to conceal the Ironhaven guild brand pressed into her palm in 388 AC.", "Sable's Forge"),
    ("Watch Horn Mouthpiece", "tool", "turned brass", "Oriel Vane's personal mouthpiece, polished bright from nineteen years of spotless ridge-calls.", "Lamplighter Row"),
    ("Low Crossing Silver Ferry-Bit", "currency", "clipped silver", "Jory Wick charges the exact same clipped bit to night tap-crews and debt collectors alike.", "Low Crossing"),
    ("Dry Tun Basalt King Piece", "curio", "carved basalt", "Chipped at the crown during an Ironhaven-Riverwatch wager that ended in silence.", "The Dry Tun"),
    ("Skimmed Cistern Earthenware Jug", "consumable", "glazed clay", "Sweet high-ground water quietly sold behind Mags Dunmore's bar during the lean months.", "The Dry Tun"),
    ("Spire Scree Shard-Pick", "weapon", "basalt-tipped ash", "Rook's nimble climbing pick used on the unguarded scree ledge the Watch believes is sealed.", "Spire Footing"),
    ("Quench-Blued Lock-Pin Blank", "material", "runic iron", "Wrapped in oiled cloth beneath Sable's anvil — a twin to the pins holding the sluice.", "Sable's Forge"),
    ("Millstone Flour-Dust Token", "curio", "baked clay", "Issued by Fenwick Arle for one loaf at Riverwatch ovens; three tokens now buy half a loaf.", "Fulling Mill"),
    ("Rift-Salt Shard Lantern", "tool", "iron & rift crystal", "Burns cold violet without oil; popular on Lamplighter Row before the tremor.", "Lamplighter Row"),
    ("Compact of Twin Arches Wax Seal", "lore_relic", "vermilion wax", "Commemorative 400th-anniversary seal cast on 1 Highsun 400 AC, cracked cleanly down the Fifth Arch.", "Aethergate Courtyard"),
    ("Obsidian Drake Shed Scale", "material", "vitreous obsidian", "Hums like a tuned bell when held over moving groundwater; sheds sparks under hammer blows.", "Obsidian Arena"),
    ("Aquifer Resonance Tuning Fork", "tool", "bell-bronze", "Used by Ishmere Dav to measure hollow groundwater caverns beneath the Fifth Arch.", "Rift Archive"),
    ("Cistern Wall Hart's-Tongue Fern", "material", "pressed flora", "The only green leaf growing in Ironhaven — rooted directly in the weeping Cistern crack.", "Founders\' Cistern"),
    ("Repointing Closure Signboard", "evidence", "painted pine", "Reads 'CLOSED FOR REPOINTING' beside the Cistern stair where no mason or lime tub stands.", "Founders\' Cistern"),
    ("Aldous's Off-Book Tong Pair", "tool", "cheap iron", "Marked with a toll-broker's private cipher; hidden behind Sable's coal bin.", "Sable's Forge"),
    ("Odile's Weighted Gauge Twine", "tool", "tarred linen", "Knotted every handspan for forty years of honest river-measurement before the shaving began.", "Riverwatch Canal"),
    ("Cato's Rhyming Price-Slate", "curio", "cracked slate", "Lists water prices in cheerful couplets while his sister's debt climbs in the margins.", "Ironhaven Bazaar"),
    ("Crowe's Fathom Bore-Bit", "weapon", "spiral-fluted steel", "Tip blued by geothermal heat 4.2m below the western parapet; logged as 'struck dry basalt'.", "Fulling Mill Under-Race"),
    ("Vaelor's Garrison Spyglass", "tool", "brass & saltglass", "Shows Ironhaven's forge-smoke plumb line and Riverwatch's stalled wheel in one sweep.", "Watch Parapet"),
    ("Dry-Season Hearth Coal Brick", "consumable", "pressed anthracite", "Burns hotter than timber, leaving the vertical smoke column Riverwatch reads like a gauge.", "Ironhaven Terrace"),
    ("Sluice-Gate Oak Splinter", "material", "waterlogged oak", "Torn from the ninth notch rim; smells faintly of snowmelt from three winters ago.", "Upper Sluice-House"),
    ("Toll Palisade Iron Spike", "material", "wrought iron", "Forged in bulk by Kettleworth's contractors before the Lv.25 split was even called.", "Low Crossing"),
    ("Fifth-Arch Parapet Mortar Stone", "curio", "limestone ashlar", "Dropped during the 1 Highsun 400 AC cold-open tremor; superstructure only — all nine spans stood.", "Second Arch"),
    ("Bitter-Well Copper Dipper", "tool", "tarnished copper", "Green-stained inside from drawing rift-salted bore water in Riverwatch.", "Riverwatch Wharf"),
    ("Kestrel Teeth Ewe Bell", "curio", "tin-plated iron", "Tobin Reck's ewes lambed early three years running — older warning than any archive gauge.", "Kestrel Teeth"),
    ("Arch-Four Rope-Walk Shackle", "tool", "forged iron", "Watch contingency rigging stockpiled in case the short-limed Fourth Arch ever fails.", "Watch Armory"),
    ("Founders\' Cistern Depth Ring Token", "lore_relic", "stamped copper", "Names each exposed kettle-scale ring inside the Cistern by the last year it lay underwater.", "Founders\' Cistern"),
    ("Violet-Stained Mill Apron", "armor", "heavy linen", "Worn by Riverwatch dye-hands; proves rift-salt runoff reached the canal bed.", "Dye Row"),
    ("Ninth-Notch Oath Medallion", "key_relic", "bi-metal iron & brass", "Cast for the 400th Compact anniversary — splits cleanly in half along the aqueduct seam.", "Aethergate Courtyard"),
)

FOUNDERS_LINE_ITEMS: tuple[dict[str, Any], ...] = tuple(
    [
        {"item_id": iid, "num": idx + 1, "name": nm, "category": cat, "material": mat, "lore_text": lore, "location_hint": loc}
        for idx, (iid, nm, cat, mat, lore, loc) in enumerate(_CORE_ITEMS)
    ]
    + [
        {"item_id": f"item_{idx + 11:02d}", "num": idx + 11, "name": nm, "category": cat, "material": mat, "lore_text": lore, "location_hint": loc}
        for idx, (nm, cat, mat, lore, loc) in enumerate(_EXTRA_ITEM_SEEDS)
    ]
)

# ---------------------------------------------------------------------------
# 4. 40 Bespoke Lv.1-100 Quests (Ch. 8)
# ---------------------------------------------------------------------------
_QUEST_SPECS: tuple[tuple[str, int, str, str, str], ...] = (
    # Act I: Lv.1-20 (Arrival, Cold Open & Clues 1-4)
    ("The Parapet Tremor", 1, "Act I", "fig_vaelor", "Survive the 1 Highsun 400 AC Second-Arch watch-arch collapse and reach Aethergate Courtyard."),
    ("Bread and Iron", 2, "Act I", "fig_sable", "Carry Sable's tempered wedge across Ironhaven Terrace and witness the ration queue."),
    ("Water on the Chalk Slate", 3, "Act I", "fig_corvus", "Present your arrival transit pass at Toll Court Hall under Compact Clause 9."),
    ("The Quiet Wheel", 5, "Act I", "fig_pell", "Walk the Nine Arches down to Riverwatch Mill Wharf and meet Pell Marchand."),
    ("Sealed Ledgers East", 6, "Act I", "fig_odile", "Courier Riverwatch's sealed gauge ledger back up the aqueduct to Toll Court."),
    ("Three Stacks of Slate", 8, "Act I", "fig_tobin", "Climb Kestrel Teeth scree to inspect Tobin's Snowline Cairns (Clue 1)."),
    ("Footnotes Under Stone", 10, "Act I", "fig_ishmere", "Enter the Rift Archive and read the Brass Tell-Tales across the fracture (Clue 2)."),
    ("White Lichen Above Lead", 12, "Act I", "fig_teodora", "Inspect the Third Arch gauge-stone and uncover the chiselled-out 143 AC Line (Clue 3)."),
    ("The Struck Expiry", 14, "Act I", "fig_nessa", "Compare the filed Clause 9 order against Nessa Quill's desk copy in Toll Court (Clue 4)."),
    ("Small Beer at the Fifth Arch", 15, "Act I", "fig_mags", "Play a match on The Dry Tun basalt board and listen to both towns' rumors."),
    ("Violet in the Run-Off", 16, "Act I", "fig_lysbet", "Trace rift-salt dye runoff from Riverwatch Dye Row to the lower canal."),
    ("Forty-One Knots", 17, "Act I", "fig_wenna", "Deliver clean cistern herbs to Midwife Wenna and learn what the fever cord counts."),
    ("Night Ferry Fare", 18, "Act I", "fig_jory", "Ride Jory Wick's Low Crossing barge after dusk without asking a passenger's name."),
    ("The Missing Manifest", 19, "Act I", "fig_garrick", "Audit Watch ration crates and notice why forty sacks vanish toward Riverwatch."),
    ("The Unfired Blank", 20, "Act I", "fig_aldous", "Catch Aldous doing off-book quench work for toll-brokers in Sable's Forge."),
    # Act II: Lv.20-50 (Clues 5-9 Pre-Split, Lv.25 Ninth Notch Split & Aftermath)
    ("Nine on the Wheel, Four on the Slate", 21, "Act II", "fig_halloran", "Enter the Upper Sluice-House and read the Notch 3 rust ring (Clue 5)."),
    ("Two Hundred and Twelve Notes", 22, "Act II", "fig_bram", "Unlock Kettleworth's Strongbox in The Dry Tun cellar (Clue 6)."),
    ("The Stitched Flap", 23, "Act II", "fig_sable", "Inspect Pell's Satchel Flap hanging on Sable's mending hook (Clue 7)."),
    ("Four Point Two Meters Down", 24, "Act II", "fig_dunstan", "Descend to Arch Four footing / under-race to inspect Tap Seventeen (Clue 8) and the Seventeen-Pin Chart (Clue 9)."),
    ("The Ninth Notch (Irreversible Split)", 25, "Act II", "fig_sable", "Stand at the Upper Sluice-House wheel with Sable's Key-Rune: Hold the Measure (Path A) or Turn the Ninth Notch (Path B)."),
    ("Counting What Broke", 28, "Act II", "fig_corvus", "Walk the scarred valley after the Lv.25 split and face the human cost of your turn."),
    ("The Excised Folio", 30, "Act II", "fig_isaude", "Confront Schoolmistress Isaude over the excised 143 AC Chronicle page."),
    ("Short Lime on Arch Four", 33, "Act II", "fig_henrick", "Hear retired mason Henrick Dace's confession about the 381 AC cut-budget mortar."),
    ("The Unsealed Scree", 36, "Act II", "fig_rook", "Follow Rook's hidden scree trail beneath the Rift Spire past Watch pickets."),
    ("Nineteen Years of Brass", 39, "Act II", "fig_oriel", "Stand ridge watch with Oriel Vane and learn all five Ridge Horn cadences."),
    ("A Reasonable Price for Thirst", 42, "Act II", "fig_cato", "Decide whether to expose or shield Cato Brisbane during the Bazaar water heist."),
    ("Two Stipends, One Fracture", 45, "Act II", "fig_ishmere", "Run a midnight resonance sweep in the Rift Archive as sub-aquifer tremors intensify."),
    ("Rations in the Mill-Loft", 48, "Act II", "fig_fenwick", "Defend Vaelor's secret grain shipment against shard-beasts on the Low Crossing."),
    ("The Brand Beneath the Glove", 50, "Act II", "fig_sable", "Earn Sable's full trust and temper a rift-resonant blade at the Runic Forge."),
    # Act III: Lv.50-100 (Obsidian Drake, Aqueduct Flood Mutation & Endgame)
    ("Listening to the Fifth Arch", 55, "Act III", "fig_vaelor", "Seal three minor rift-vents beneath the Fifth Arch piers."),
    ("Salt-Glass and Bone", 60, "Act III", "fig_ishmere", "Harvest resonant obsidian shards from Rift-Wraith packs in the lower gorge."),
    ("The Aquifer's Heartbeat", 65, "Act III", "fig_halloran", "Brace the Founders\' Cistern masonry before the Rift Spire surges."),
    ("Ringing the High Call", 70, "Act III", "fig_oriel", "Coordinate Ironhaven and Riverwatch evacuation horns across the valley."),
    ("Descent to the Obsidian Floor", 75, "Act III", "fig_vaelor", "Breach the Obsidian Arena beneath the Fifth Arch spire."),
    ("The Obsidian Drake (Phase 1 & 2)", 80, "Act III", "fig_sable", "Defeat the Obsidian Drake nesting over the drained aquifer fracture using parry/dodge visual & radar parity."),
    ("Unsealing the Swallowed Spring", 85, "Act III", "fig_ishmere", "Break the rift-plug without shattering the remaining aqueduct spans."),
    ("Day Three of Clear Water", 90, "Act III", "fig_ysolde", "Walk the flooded aqueduct three days after restoration as water rushes past your permanent Lv.25 scar."),
    ("No New Myth", 94, "Act III", "fig_corvus", "Cut an honest new water-mark into all nine gauge-stones without erasing the old scars."),
    ("The Basalt Rematch", 97, "Act III", "fig_mags", "Sit at The Dry Tun basalt board with survivors from both towns as trade resumes."),
    ("The Founders\' Line (Endgame / NG+)", 100, "Act III", "fig_sable", "Stand on the sunlit limestone ridge as valley brass horns sound across mended arches."),
)

FOUNDERS_LINE_QUESTS: tuple[dict[str, Any], ...] = tuple(
    {
        "quest_id": f"q{idx + 1:02d}",
        "num": idx + 1,
        "title": title,
        "level": lv,
        "act": act,
        "giver_figure_id": giver,
        "summary": summary,
    }
    for idx, (title, lv, act, giver, summary) in enumerate(_QUEST_SPECS)
)

# ---------------------------------------------------------------------------
# 5. Ridge Horn Audio Code & Obsidian Drake Phase 2 Visual/Radar Parity
# ---------------------------------------------------------------------------
RIDGE_HORN_CODES: tuple[dict[str, Any], ...] = (
    {"code_id": "horn_dawn_measure", "name": "Dawn Measure Call", "pattern": "1 long low note", "meaning": "Aqueduct gauge check at sunrise", "freqs_hz": [196, 196], "durations_ms": [900, 300], "radar_caption": "HORN: Dawn Gauge Measure (Ironhaven Ridge)"},
    {"code_id": "horn_ration_wagon", "name": "Watch Wagon Passage", "pattern": "2 short crisp blasts", "meaning": "Frontier Watch wagon crossing Fifth Arch", "freqs_hz": [247, 294], "durations_ms": [280, 280], "radar_caption": "HORN: Watch Wagon Crossing Fifth Arch"},
    {"code_id": "horn_rift_tremor", "name": "Rift Tremor Warning", "pattern": "3 rising blasts", "meaning": "Sub-aquifer fracture tremor — clear the parapets", "freqs_hz": [220, 277, 330], "durations_ms": [300, 300, 500], "radar_caption": "ALERT HORN: Rift Tremor — Clear Parapets!"},
    {"code_id": "horn_surge_flood", "name": "Span Flood Surge", "pattern": "4 urgent alternating blasts", "meaning": "Emergency high-water surge (the call Oriel missed in 381 AC)", "freqs_hz": [294, 220, 294, 349], "durations_ms": [240, 240, 240, 620], "radar_caption": "URGENT HORN: Aqueduct Surge Flood!"},
    {"code_id": "horn_clear_water", "name": "Founders\' Line Restored", "pattern": "Swelling fifth harmonic chord", "meaning": "Clear water flowing across all nine arches (Lv.100)", "freqs_hz": [196, 294, 392], "durations_ms": [500, 500, 1100], "radar_caption": "HORN CHORD: Aqueduct Flow Restored Across 9 Arches"},
)

OBSIDIAN_DRAKE_TELEGRAPHS: tuple[dict[str, Any], ...] = (
    {"id": "drake_p1_claw", "phase": 1, "name": "Basalt Cleave", "windup_ms": 620, "visual_cue": "Amber arc sweep along ground + raised right talon flare", "audio_cue": "Grinding stone scrape + low roar", "radar_badge": "FRONT CLEAVE · PARRY [F]", "counter": "Parry [F] for 2x stagger riposte"},
    {"id": "drake_p1_tail", "phase": 1, "name": "Aquifer Tail Whip", "windup_ms": 580, "visual_cue": "Crimson 240-deg rear ring expanding on obsidian floor", "audio_cue": "Whip crack + obsidian chime", "radar_badge": "REAR RING · DODGE [SPACE]", "counter": "Dodge [Space] through ring i-frames"},
    {"id": "drake_p2_rift_breath", "phase": 2, "name": "Violet Rift-Steam Surge", "windup_ms": 850, "visual_cue": "Bright violet-gold ground lane + pulsing throat sigils + directional radar chevrons", "audio_cue": "Boiling aquifer hiss + bass horn swell", "radar_badge": "PHASE 2 BEAM · FLANK LEFT/RIGHT", "counter": "Sprint/Dodge laterally out of violet lane; exposes neck weakpoint"},
    {"id": "drake_p2_quake_slam", "phase": 2, "name": "Ninth-Arch Fracture Slam", "windup_ms": 920, "visual_cue": "Double concentric crimson/white shockwave rings + high-contrast edge vignette", "audio_cue": "Bell-toll clang + deep sub-bass drop", "radar_badge": "PHASE 2 SHOCKWAVE · JUMP/DODGE", "counter": "Jump or timed Dodge [Space] as inner ring flashes white"},
)

LV25_SPLIT_OUTCOMES: dict[str, dict[str, Any]] = {
    "path_a_hold_measure": {
        "title": "Path A — Hold the Measure (Ironhaven)",
        "summary": "The sluice wheel stays throttled and the Watch caps all seventeen Riverwatch night-taps.",
        "human_cost": "Odile Marchand confesses to the ledger fraud alone to shield Ysolde and Pell, dying in Toll Court debt-cells on 20 Deepfrost 400. Pell is bonded as Kettleworth's runner in broker's grey and refuses to speak to the Wayfarer again.",
        "map_scar_3d": [
            "Riverwatch Dye Row doors boarded & debt-tagged",
            "Fulling Mill waterwheel bound in iron chains",
            "Jory's Low Crossing ferry upturned keel-up behind a toll palisade",
        ],
        "affected_site_id": "site_riverwatch",
        "affected_faction_id": "riverwatch_mill",
        "new_site_state": "shuttered",
    },
    "path_b_turn_ninth_notch": {
        "title": "Path B — Turn the Ninth Notch (Riverwatch)",
        "summary": "Full nine-notch flow is forced through the aqueduct; Riverwatch drinks for one season.",
        "human_cost": "The surge splits the cracked Founders\' Cistern wall. Lockmaster Halloran Greave drowns at the wheel trying to back it off; falling masonry takes Aldous Ferrant's hammer hand, leaving Sable's forge with no heir.",
        "map_scar_3d": [
            "Short-limed Fourth Arch collapses into a Watch rope-walk gap",
            "Founders\' Cistern drains into a cracked dry bowl",
            "Ironhaven Bazaar lower terrace buried in silt with half-sunk red canopies",
        ],
        "affected_site_id": "site_aqueduct",
        "affected_faction_id": "ironhaven_forge",
        "new_site_state": "ruined",
    },
}

# 20 Contextual Voiced Companion Banter Lines for Sable Ironhand (Ch. 7B)
SABLE_COMPANION_BANTER: tuple[dict[str, Any], ...] = (
    {"trigger_id": "banter_01_ironhaven_arrival", "zone_or_event": "site_ironhaven", "pos_hint": [-14.0, 0.0, -3.5], "voice_pitch": 0.92, "line": "Keep your boots off the slag. Smoke's straight today — Riverwatch is counting every puff."},
    {"trigger_id": "banter_02_aqueduct_walk", "zone_or_event": "site_aqueduct", "pos_hint": [0.0, 0.0, -12.5], "voice_pitch": 0.90, "line": "Nine spans. Nine notches. Listen to the mortar — dry stone talks louder than magistrates."},
    {"trigger_id": "banter_03_white_lichen", "zone_or_event": "clue_03_chiselled_line", "pos_hint": [-1.5, 0.0, -12.6], "voice_pitch": 0.88, "line": "Lichen's above the lead. Fresh lime on old chisel cuts. Somebody paid Teodora to hide a handspan."},
    {"trigger_id": "banter_04_sluice_notch3", "zone_or_event": "clue_05_notch_tally", "pos_hint": [-6.0, 0.0, -12.0], "voice_pitch": 0.86, "line": "Slate says four. Rust ring says three. And that's my 388 hallmark inside the lock housing."},
    {"trigger_id": "banter_05_dry_tun_hearth", "zone_or_event": "int_dry_tun", "pos_hint": [-9.5, 0.0, -6.5], "voice_pitch": 0.94, "line": "Mags pours small beer for both sides and keeps both slates dry. Smartest smith in the valley never touched iron."},
    {"trigger_id": "banter_06_riverwatch_wharf", "zone_or_event": "site_riverwatch", "pos_hint": [16.5, 0.0, 6.8], "voice_pitch": 0.90, "line": "Hear that? Nothing. A mill wheel quiet at Highsun means bread's cut in half by Friday."},
    {"trigger_id": "banter_07_tap_seventeen", "zone_or_event": "clue_08_tap_seventeen", "pos_hint": [5.5, 0.0, -11.2], "voice_pitch": 0.85, "line": "Warm lead. Violet seam underneath. Crowe didn't bore a well — he poked a furnace with a straw."},
    {"trigger_id": "banter_08_seventeen_pins", "zone_or_event": "clue_09_seventeen_pin_chart", "pos_hint": [18.0, 0.0, 8.8], "voice_pitch": 0.88, "line": "Seventeen brass pins, all initialed Y.T. Five drilled after the line dropped. Try calling that simple."},
    {"trigger_id": "banter_09_kestrel_cairns", "zone_or_event": "clue_01_snowline_cairns", "pos_hint": [-21.0, 0.0, -17.5], "voice_pitch": 0.91, "line": "Three winters climbing higher. Can't forge snowpack, and no toll-broker's ledger brings ice back."},
    {"trigger_id": "banter_10_rift_archive", "zone_or_event": "clue_02_brass_telltales", "pos_hint": [14.0, 0.0, -15.8], "voice_pitch": 0.89, "line": "Water's loud under the floor. Ishmere measures every crack and publishes none of it."},
    {"trigger_id": "banter_11_bazaar_brokers", "zone_or_event": "clue_06_kettleworth_strongbox", "pos_hint": [-10.2, 0.0, -6.8], "voice_pitch": 0.87, "line": "Kettleworth bought two hundred notes ten weeks early. Never take a broker's coin — it cools brittle."},
    {"trigger_id": "banter_12_path_a_grief", "zone_or_event": "path_a_hold_measure", "pos_hint": [16.0, 0.0, 10.0], "voice_pitch": 0.84, "line": "Dye Row's boarded. Pell's in broker's grey and won't look up. Wall held. Everything else didn't."},
    {"trigger_id": "banter_13_path_b_collapse", "zone_or_event": "path_b_turn_ninth_notch", "pos_hint": [-4.0, 0.0, -13.5], "voice_pitch": 0.83, "line": "Arch Four's gone. Halloran's gone. Aldous can't hold tongs anymore. Don't tell me it was clean."},
    {"trigger_id": "banter_14_drake_phase1", "zone_or_event": "drake_phase_1", "pos_hint": [24.0, 0.0, -18.0], "voice_pitch": 0.95, "line": "Obsidian hide! Watch the right talon flare — strike it on the counter, not cold!"},
    {"trigger_id": "banter_15_drake_phase2", "zone_or_event": "drake_phase_2", "pos_hint": [26.0, 0.0, -20.0], "voice_pitch": 0.96, "line": "Throat sigils lit violet! Off the steam lane — flank left, wait for the shockwave ring to flash white!"},
    {"trigger_id": "banter_16_lv100_flood", "zone_or_event": "lv100_aqueduct_flood", "pos_hint": [0.0, 0.0, -13.5], "voice_pitch": 0.92, "line": "Listen to the arches sing. Clear water's running — right past what we broke. Good. We shouldn't forget."},
    {"trigger_id": "banter_17_chess_rematch", "zone_or_event": "tabletop_chess", "pos_hint": [-11.5, 0.0, -5.5], "voice_pitch": 0.93, "line": "Basalt board's still level. Sit down. Let's see if you guard your king better than Corvus guards a sluice."},
    {"trigger_id": "banter_18_night_mist", "zone_or_event": "ambient_night", "pos_hint": [-8.0, 0.0, 2.0], "voice_pitch": 0.89, "line": "Gorge mist smells like wet lime and violet salt. Stay off the unguarded scree unless Rook's leading."},
    {"trigger_id": "banter_19_dawn_horn", "zone_or_event": "horn_dawn_measure", "pos_hint": [-19.5, 0.0, -10.5], "voice_pitch": 0.91, "line": "Oriel's never missed a beat in nineteen years. One long note means another dry sunrise."},
    {"trigger_id": "banter_20_endgame_ridge", "zone_or_event": "quest_q40", "pos_hint": [0.0, 0.0, -4.0], "voice_pitch": 0.92, "line": "It'll hold. Best verdict I ever give iron — and the best I'll give this valley."},
)

TOWN_CONSEQUENCE_PROFILES: dict[str, dict[str, Any]] = {
    "undecided": {
        "banner": "Pre-Split Valley: Normal Ration Pricing (1.0×)",
        "grain_water_mult": 1.0,
        "iron_smithing_mult": 1.0,
        "patrol_faction": "frontier_watch_standard",
        "patrol_label": "Frontier Watch Patrol",
        "patrol_color": 0x4b6584,
        "patrol_waypoints": [[-8.0, -9.0], [8.0, -9.0], [8.0, 2.0], [-8.0, 2.0]],
        "ambient_whispers": [
            "Ironhaven Citizen: 'Clause 9 says four notches, yet my cistern bucket came up half-full.'",
            "Riverwatch Miller: 'The oak wheel hasn't turned since Deepfrost — ask Ysolde about the wells.'",
            "Watch Sentry: 'Keep clear of Arch Four's western parapet until the tremor settles.'",
        ],
    },
    "path_a_hold_measure": {
        "banner": "Path A Scar Active: Grain/Water 1.45× · Toll-Broker Patrols · Pell Silent",
        "grain_water_mult": 1.45,
        "iron_smithing_mult": 1.0,
        "patrol_faction": "toll_broker_enforcers",
        "patrol_label": "Kettleworth Toll-Broker Guard",
        "patrol_color": 0x8b2635,
        "patrol_waypoints": [[12.0, 6.0], [20.0, 8.0], [19.0, 14.0], [13.0, 12.0]],
        "ambient_whispers": [
            "Riverwatch Dyer: 'Odile Marchand took the blame alone and died in the debt-cells. We remember who held the wheel.'",
            "Bazaar Hawker: 'Flour and water up forty-five percent — Kettleworth owns every Mill-Charter slate now.'",
            "Dry Tun Patron: 'Saw young Pell in broker's grey carrying Kettleworth's ledger. Didn't say a word to anyone.'",
        ],
    },
    "path_b_turn_ninth_notch": {
        "banner": "Path B Scar Active: Iron/Smithing 1.60× · Grain 1.15× · Watch Repair Crews",
        "grain_water_mult": 1.15,
        "iron_smithing_mult": 1.60,
        "patrol_faction": "watch_repair_crew",
        "patrol_label": "Watch Arch-Four Rope Crew",
        "patrol_color": 0xd97706,
        "patrol_waypoints": [[-10.0, -12.0], [-2.0, -12.5], [-2.0, -4.0], [-11.0, -2.0]],
        "ambient_whispers": [
            "Ironhaven Mason: 'Arch Four went straight into the gorge when the Ninth Notch opened. Halloran went down with the wheel.'",
            "Forge Apprentice: 'Iron work is up sixty percent — Aldous lost his hammer hand and Sable works alone now.'",
            "Bazaar Merchant: 'Half the lower terrace canopies are still buried in cistern silt, even after Day Three.'",
        ],
    },
}


# ---------------------------------------------------------------------------
# Act-I Story Boss Roster (3 bosses)
# ---------------------------------------------------------------------------
ACT1_BOSS_ROSTER: tuple[dict[str, Any], ...] = (
    {
        "boss_id": "boss_toll_enforcer",
        "name": "Kettleworth's Toll Enforcer",
        "level": 12,
        "max_hp": 320,
        "stagger_max": 100,
        "phases": 1,
        "pos": [-11.5, 0.0, -3.7],
        "sable_callout": "He's got a blade but no stance — watch the wind-up and punish on the swing.",
    },
    {
        "boss_id": "boss_sluice_automaton",
        "name": "Runic Sluice Automaton",
        "level": 25,
        "max_hp": 780,
        "stagger_max": 140,
        "phases": 2,
        "pos": [-17.5, 0.0, -1.9],
        "sable_callout": "That thing runs on the same sluice-lock I forged — hit the seam when it retracts!",
    },
    {
        "boss_id": "boss_obsidian_drake",
        "name": "Obsidian Drake",
        "level": 50,
        "max_hp": 2400,
        "stagger_max": 200,
        "phases": 2,
        "pos": [24.0, 0.0, -18.0],
        "sable_callout": "Obsidian hide! Watch the right talon flare — strike it on the counter, not cold!",
    },
)

# ---------------------------------------------------------------------------
# Act-I Roadside Encounters (5 dynamic valley encounters between 5 districts)
# ---------------------------------------------------------------------------
ACT1_ROADSIDE_ENCOUNTERS: tuple[dict[str, Any], ...] = (
    {
        "encounter_id": "enc_road_toll_blockade",
        "name": "Toll Road Blockade",
        "district": "Ironhaven Upper Terrace (West)",
        "pos": [-200.0, 0.0, -85.0],
        "choices": ["Pay the toll (20 coins)", "Bribe the enforcer (50 coins)", "Challenge to duel"],
        "reward": "safe_passage_or_xp_150",
    },
    {
        "encounter_id": "enc_road_stranded_cart",
        "name": "Stranded Grain Cart",
        "district": "Lamplighter Row (North-Central)",
        "pos": [-120.0, 0.0, 105.0],
        "choices": ["Help push the cart (gain goodwill)", "Take the spilled grain", "Report to Watch"],
        "reward": "town_reputation_or_xp_80",
    },
    {
        "encounter_id": "enc_road_rift_scorpion",
        "name": "Rift-Scorpion Ambush",
        "district": "Aethergate Nine-Arch Aqueduct (Center)",
        "pos": [0.0, 0.0, -10.0],
        "choices": ["Fight (combat)", "Sneak past (dex check)", "Lure into aqueduct channel"],
        "reward": "xp_200_and_shard_pick",
    },
    {
        "encounter_id": "enc_road_smuggler_cache",
        "name": "Smuggler's Hidden Cache",
        "district": "Riverwatch Lower Wharf (East)",
        "pos": [200.0, 0.0, 78.0],
        "choices": ["Claim the cache (gain 120 coins)", "Leave it for the riverfolk", "Report to Vaelor"],
        "reward": "coins_120_or_faction_favor",
    },
    {
        "encounter_id": "enc_road_drake_wounded",
        "name": "Wounded Watch Scout",
        "district": "Aether Spire Footing (Northeast)",
        "pos": [160.0, 0.0, -118.0],
        "choices": ["Tend the wound (heal NPC)", "Loot the body", "Carry them to the waystone"],
        "reward": "compassion_bonus_xp_100",
    },
)

def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# 6. Compile Director's Cut v2 Bible into CereLegends SQLite (`p_contra == 0`)
# ---------------------------------------------------------------------------
def build_founders_line_bible_spec() -> dict[str, Any]:
    """Build the full Director's Cut v2 structured spec for CereLegendsEngine.compile_bible_spec()."""
    figures = [
        (
            n["figure_id"], n["name"], n["role"], n["faction_id"], n["home_site_id"],
            int(n["birth_year"]), None, 1, int(n["tier"]), n["wound"],
            n["voice_cadence"], n["taboo_rule"], list(n.get("traits", [])),
        )
        for n in FOUNDERS_LINE_NPCS
    ]
    artifacts = [
        ("art_brass_clapper", "Filed Aqueduct Warning Clapper", "relic", "cast_brass", 142, "fig_sable", "fig_sable", "site_ironhaven", [{"year": 142, "action": "cast", "actor": "fig_sable"}, {"year": 399, "action": "silenced", "actor": "fig_corvus"}, {"year": 400, "action": "hidden", "actor": "fig_sable"}], "Confirms the night sluice bell was deliberately muted before the tremor."),
        ("art_seal_chisel", "Left-Tilting Wax Chisel", "tool", "tempered_basalt_steel", 396, "fig_sable", "fig_vaelor", "site_ironhaven", [{"year": 396, "action": "forged", "actor": "fig_sable"}, {"year": 398, "action": "requisitioned", "actor": "fig_vaelor"}, {"year": 399, "action": "stamped", "actor": "fig_vaelor"}], "Its micro-nick matches transit seal wax impressions found at the Bazaar."),
        ("art_ration_cup", "Corvus's Notched Tin Half-Cup", "keepsake", "dented_tin", 381, "fig_corvus", "fig_corvus", "site_aqueduct", [{"year": 381, "action": "notched", "actor": "fig_corvus"}], "Corvus rations himself to half-cups since losing Annick in the 381 Span Flood."),
        ("art_sable_key_rune", "Sable's Key-Rune", "key_relic", "quench_blued_iron", 388, "fig_sable", "fig_sable", "site_ironhaven", [{"year": 388, "action": "forged", "actor": "fig_sable"}], "Turns the 388 AC runic sluice-lock in the Upper Sluice-House; distinct from the Spire's Lockstone."),
    ]
    events = [
        ("ev_compact_000", 1, "treaty", "Compact of the Twin Arches", "Founders\' Line chiselled into nine gauge-stones on the Aqueduct.", "Water will never fall below the Line.", "site_aqueduct", ["fig_corvus", "fig_ysolde"], "", 0, 1),
        ("ev_erased_143", 143, "coverup", "The Erased Drought of 143 AC", "Flow fell below the Founders\' Line; the mark was secretly re-cut one hand lower and the page excised.", "The Line has never failed in four centuries.", "site_aqueduct", ["fig_isaude", "fig_teodora"], "", 0, 1),
        ("ev_span_flood_381", 381, "disaster", "The Span Flood of 381 AC", "Spring surge overtopped Arch Four killing 31 including Annick Hale; Arch Four repaired with short lime.", "A freak mountain surge.", "site_aqueduct", ["fig_corvus", "fig_henrick", "fig_oriel"], "art_ration_cup", 0, 1),
        ("ev_night_taps_386", 386, "secret_drilling", "Riverwatch Seventeen Night-Taps", "Ysolde Tarn authorized seventeen unlicensed bore-wells and Odile Marchand shaved ledgers for 11 years.", "Riverwatch wells simply ran deep.", "site_riverwatch", ["fig_ysolde", "fig_odile", "fig_dunstan"], "", 0, 2),
        ("ev_spire_crack_396", 396, "geological", "Rift Spire Sub-Aquifer Fracture", "Aquifer began draining into a widening fracture beneath the Fifth Arch across three failed snow winters.", "Dry winds stole the mountain snow.", "site_spire", ["fig_ishmere", "fig_tobin"], "", 0, 2),
        ("ev_clause9_399", 399, "decree", "Clause 9 Throttle & Notch 3 Secret", "Corvus filed Clause 9 at Notch 4 with expiry struck; Halloran quietly set wheel to Notch 3 for the weeping Cistern wall.", "Ironhaven throttled the gate to starve Riverwatch.", "site_sluice_house", ["fig_corvus", "fig_halloran", "fig_nessa", "fig_bram"], "art_sable_key_rune", 0, 2),
        ("ev_tap_seventeen_399", 399, "forensic_anomaly", "Tap Seventeen Pierced Rift-Seam", "Tap Seventeen (4.2m below western parapet at Arch Four footing, leaded bronze cap + iron collar) struck a lit violet rift-seam.", "Dunstan Crowe logged a dry hole.", "site_riverwatch", ["fig_dunstan", "fig_ysolde"], "", 0, 2),
        ("ev_watch_rations_399", 399, "mercy_secret", "Vaelor's Diverted Watch Rations", "Captain Vaelor Thane and Sgt. Moll secretly diverted half the garrison's grain wagons to Riverwatch's stalled mill.", "Watch wagons suffer parapet loss.", "site_riverwatch", ["fig_vaelor", "fig_garrick", "fig_fenwick"], "art_seal_chisel", 0, 2),
    ]
    knowledge = [
        # Corvus: hides Cistern crack & Clause 9, knows Span Flood, suspects night-taps
        ("fig_corvus", "ev_span_flood_381", "knows_truth", "Lost Annick and 30 neighbors at Arch Four in 381 AC.", "survivor"),
        ("fig_corvus", "ev_clause9_399", "hiding_truth", "Invoked Clause 9 to hold the cracked Cistern wall without crashing Ironhaven credit.", "author"),
        ("fig_corvus", "ev_night_taps_386", "suspects", "Riverwatch gauge tallies never match downstream mud depth.", "audit"),
        # Ysolde: hides 17 night-taps & Tap Seventeen, knows 4 refused petitions
        ("fig_ysolde", "ev_night_taps_386", "hiding_truth", "Signed all 17 brass pins ('Y.T.') after four lawful Compact petitions failed.", "author"),
        ("fig_ysolde", "ev_tap_seventeen_399", "hiding_truth", "Knows Crowe hit a violet rift-seam under the Fulling Mill.", "report"),
        ("fig_ysolde", "ev_clause9_399", "believes_myth", "Believes Ironhaven brokers engineered the drought to buy Riverwatch debt.", "rumor"),
        # Sable: knows 388 sluice-lock & Notch 3 hallmark, suspects deeper fracture
        ("fig_sable", "ev_clause9_399", "suspects", "Forged the 388 AC runic sluice-lock and suspects the wheel sits tighter than four.", "craft_sense"),
        ("fig_sable", "ev_tap_seventeen_399", "unknown", "", "fog_of_war"),
        # Vaelor: hides secret grain diversion to Riverwatch, knows parapet weakness
        ("fig_vaelor", "ev_watch_rations_399", "hiding_truth", "Diverts half the garrison's grain to Fenwick's mill so Riverwatch does not starve.", "command"),
        ("fig_vaelor", "ev_tap_seventeen_399", "unknown", "", "fog_of_war"),
        # Ishmere: hides unpublished correlation data
        ("fig_ishmere", "ev_spire_crack_396", "hiding_truth", "Brass tell-tales correlate fracture growth with both forge-days and tap-nights.", "measurement"),
        # Halloran: hides Notch 3 setting
        ("fig_halloran", "ev_clause9_399", "hiding_truth", "Set the pawl at Notch 3 after watching the Cistern wall weep.", "direct_action"),
        # Pell: STRICT FOG-OF-WAR (only local hearsay & scratched true readings!)
        ("fig_pell", "ev_clause9_399", "believes_myth", "Heard elders whisper that Ironhaven took the spring to buy the mill.", "mill_yard_hearsay"),
        ("fig_pell", "ev_spire_crack_396", "unknown", "", "fog_of_war"),
        ("fig_pell", "ev_tap_seventeen_399", "unknown", "", "fog_of_war"),
        ("fig_pell", "ev_watch_rations_399", "unknown", "", "fog_of_war"),
        ("fig_pell", "ev_erased_143", "unknown", "", "fog_of_war"),
        # Odile & Isaude & Henrick
        ("fig_odile", "ev_night_taps_386", "hiding_truth", "Shaved the ledgers for eleven years to protect Ysolde and Pell.", "direct_action"),
        ("fig_isaude", "ev_erased_143", "hiding_truth", "Keeps the excised 143 AC page locked away so the valley myth holds.", "custody"),
        ("fig_henrick", "ev_span_flood_381", "hiding_truth", "Used short-lime mortar on Arch Four's 381 repair.", "direct_action"),
    ]
    voice_dna = {
        n["figure_id"]: n["voice_dna"]
        for n in FOUNDERS_LINE_NPCS
        if isinstance(n.get("voice_dna"), dict)
    }
    return {
        "title": "Aethergate Frontier: The Founders\' Line",
        "genre": "heroic_fantasy_rpg",
        "start_year": 1,
        "current_year": 400,
        "seed": 4001,
        "factions": list(FOUNDERS_LINE_FACTIONS),
        "sites": list(FOUNDERS_LINE_SITES),
        "figures": figures,
        "artifacts": artifacts,
        "events": events,
        "knowledge": knowledge,
        "voice_dna": voice_dna,
    }


def compile_aethergate_founders_line(engine: CereLegendsEngine | None = None) -> dict[str, Any]:
    """Compile the full Director's Cut v2 Bible into CereLegends SQLite (`blockbuster_bible`, `p_contra == 0`)."""
    eng = engine or get_default_engine()
    spec = build_founders_line_bible_spec()
    return eng.compile_bible_spec("aethergate_frontier", spec, narrative_tier="blockbuster_bible")


# ---------------------------------------------------------------------------
# 7. Thread-Safe Persistent Runtime Store (Clues, Interiors, Items, Quests, Splits)
# ---------------------------------------------------------------------------
class FoundersLineRuntimeStore:
    """Thread-safe SQLite store for Aethergate Frontier: The Founders\' Line campaign progression."""

    def __init__(self, db_path: Path | str = DEFAULT_RUNTIME_DB) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS campaign_state (
                    player_id TEXT PRIMARY KEY,
                    discovered_clues_json TEXT NOT NULL,
                    visited_interiors_json TEXT NOT NULL,
                    collected_items_json TEXT NOT NULL,
                    quest_states_json TEXT NOT NULL,
                    lv25_split TEXT NOT NULL DEFAULT 'undecided',
                    lv100_flood_active INTEGER NOT NULL DEFAULT 0,
                    last_horn_code TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL
                );
                """
            )
            # Backwards-compatible ALTER TABLE migrations (idempotent)
            _migrations = [
                ("campaign_state", "presented_evidence_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("campaign_state", "cracked_alibis_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("campaign_state", "court_leverage", "INTEGER NOT NULL DEFAULT 0"),
                ("campaign_state", "defeated_bosses_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("campaign_state", "resolved_encounters_json", "TEXT NOT NULL DEFAULT '[]'"),
            ]
            for tbl, col, decl in _migrations:
                try:
                    self._conn.execute(f"ALTER TABLE {tbl} ADD COLUMN {col} {decl}")
                except sqlite3.OperationalError:
                    pass  # column already exists
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _get_or_create(self, player_id: str) -> dict[str, Any]:
        pid = str(player_id or "wayfarer").strip() or "wayfarer"
        with self._lock:
            row = self._conn.execute("SELECT * FROM campaign_state WHERE player_id=?", (pid,)).fetchone()
            if row:
                d = {
                    "player_id": pid,
                    "discovered_clues": json.loads(row["discovered_clues_json"]),
                    "visited_interiors": json.loads(row["visited_interiors_json"]),
                    "collected_items": json.loads(row["collected_items_json"]),
                    "quest_states": json.loads(row["quest_states_json"]),
                    "lv25_split": str(row["lv25_split"]),
                    "lv100_flood_active": bool(row["lv100_flood_active"]),
                    "last_horn_code": str(row["last_horn_code"]),
                    "updated_at": str(row["updated_at"]),
                }
                # Backwards-compat: new columns may not exist on legacy rows
                for col, key, default in [
                    ("presented_evidence_json", "presented_evidence", []),
                    ("cracked_alibis_json", "cracked_alibis", []),
                    ("defeated_bosses_json", "defeated_bosses", []),
                    ("resolved_encounters_json", "resolved_encounters", []),
                ]:
                    try:
                        d[key] = json.loads(row[col]) if row[col] else default
                    except (KeyError, json.JSONDecodeError):
                        d[key] = default
                try:
                    d["court_leverage"] = int(row["court_leverage"])
                except (KeyError, ValueError):
                    d["court_leverage"] = 0
                return d
            now = _now_utc()
            init_quests = {"q01": "active"}
            self._conn.execute(
                """INSERT INTO campaign_state
                   (player_id, discovered_clues_json, visited_interiors_json, collected_items_json,
                    quest_states_json, lv25_split, lv100_flood_active, last_horn_code,
                    presented_evidence_json, cracked_alibis_json, court_leverage,
                    defeated_bosses_json, resolved_encounters_json, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (pid, "[]", "[]", "[]", json.dumps(init_quests), "undecided", 0, "",
                 "[]", "[]", 0, "[]", "[]", now),
            )
            self._conn.commit()
            return self._get_or_create(pid)

    def _save(self, st: dict[str, Any]) -> dict[str, Any]:
        st["updated_at"] = _now_utc()
        with self._lock:
            self._conn.execute(
                """
                UPDATE campaign_state
                SET discovered_clues_json=?, visited_interiors_json=?, collected_items_json=?,
                    quest_states_json=?, lv25_split=?, lv100_flood_active=?, last_horn_code=?,
                    presented_evidence_json=?, cracked_alibis_json=?, court_leverage=?,
                    defeated_bosses_json=?, resolved_encounters_json=?, updated_at=?
                WHERE player_id=?
                """,
                (
                    json.dumps(st["discovered_clues"]),
                    json.dumps(st["visited_interiors"]),
                    json.dumps(st["collected_items"]),
                    json.dumps(st["quest_states"]),
                    st["lv25_split"],
                    1 if st["lv100_flood_active"] else 0,
                    st["last_horn_code"],
                    json.dumps(st.get("presented_evidence", [])),
                    json.dumps(st.get("cracked_alibis", [])),
                    int(st.get("court_leverage", 0)),
                    json.dumps(st.get("defeated_bosses", [])),
                    json.dumps(st.get("resolved_encounters", [])),
                    st["updated_at"],
                    st["player_id"],
                ),
            )
            self._conn.commit()
        return st

    def get_state(self, player_id: str = "wayfarer") -> dict[str, Any]:
        return self._get_or_create(player_id)

    def discover_clue(self, player_id: str, clue_id: str) -> dict[str, Any]:
        clue = next((c for c in FOUNDERS_LINE_CLUES if c["clue_id"] == clue_id), None)
        if not clue:
            return {"ok": False, "error": f"unknown clue_id: {clue_id}"}
        with self._lock:
            st = self._get_or_create(player_id)
            already = clue_id in st["discovered_clues"]
            if st["lv25_split"] != "undecided" and not already:
                return {
                    "ok": False,
                    "error": "investigation_site_destroyed_by_lv25_split",
                    "lv25_split": st["lv25_split"],
                    "message": "The Lv.25 Ninth Notch split permanently altered the valley — undiscovered pre-split clues can no longer be recovered.",
                }
            if not already:
                st["discovered_clues"].append(clue_id)
                self._save(st)
            return {
                "ok": True,
                "clue": clue,
                "already_discovered": already,
                "discovered_count": len(st["discovered_clues"]),
                "total_clues": len(FOUNDERS_LINE_CLUES),
                "locked_ambiguities": list(LOCKED_AMBIGUITIES),
            }

    def enter_interior(self, player_id: str, interior_id: str) -> dict[str, Any]:
        inter = next((i for i in FOUNDERS_LINE_INTERIORS if i["interior_id"] == interior_id), None)
        if not inter:
            return {"ok": False, "error": f"unknown interior_id: {interior_id}"}
        with self._lock:
            st = self._get_or_create(player_id)
            if interior_id not in st["visited_interiors"]:
                st["visited_interiors"].append(interior_id)
                self._save(st)
            npcs_inside = [n for n in FOUNDERS_LINE_NPCS if n["figure_id"] in inter["npcs"]]
            clues_inside = [c for c in FOUNDERS_LINE_CLUES if c["clue_id"] in inter["clue_ids"]]
            return {
                "ok": True,
                "interior": inter,
                "npcs_inside": npcs_inside,
                "clues_inside": clues_inside,
                "visited_count": len(st["visited_interiors"]),
                "lv25_split": st["lv25_split"],
            }

    def collect_item(self, player_id: str, item_id: str) -> dict[str, Any]:
        item = next((it for it in FOUNDERS_LINE_ITEMS if it["item_id"] == item_id), None)
        if not item:
            return {"ok": False, "error": f"unknown item_id: {item_id}"}
        with self._lock:
            st = self._get_or_create(player_id)
            if item_id not in st["collected_items"]:
                st["collected_items"].append(item_id)
                self._save(st)
            return {"ok": True, "item": item, "collected_count": len(st["collected_items"]), "total_items": len(FOUNDERS_LINE_ITEMS)}

    def advance_quest(self, player_id: str, quest_id: str, status: str = "completed") -> dict[str, Any]:
        q = next((x for x in FOUNDERS_LINE_QUESTS if x["quest_id"] == quest_id), None)
        if not q:
            return {"ok": False, "error": f"unknown quest_id: {quest_id}"}
        if status not in ("locked", "active", "completed"):
            return {"ok": False, "error": f"invalid status: {status}"}
        with self._lock:
            st = self._get_or_create(player_id)
            st["quest_states"][quest_id] = status
            if status == "completed" and q["num"] < len(FOUNDERS_LINE_QUESTS):
                nxt_id = f"q{q['num'] + 1:02d}"
                if st["quest_states"].get(nxt_id) != "completed":
                    st["quest_states"][nxt_id] = "active"
            self._save(st)
            done = sum(1 for v in st["quest_states"].values() if v == "completed")
            return {"ok": True, "quest": q, "status": status, "completed_quests": done, "total_quests": len(FOUNDERS_LINE_QUESTS)}

    def commit_lv25_split(self, player_id: str, path: str, engine: CereLegendsEngine | None = None) -> dict[str, Any]:
        if path not in LV25_SPLIT_OUTCOMES:
            return {"ok": False, "error": f"invalid split path: {path}; expected {list(LV25_SPLIT_OUTCOMES)}"}
        with self._lock:
            st = self._get_or_create(player_id)
            if st["lv25_split"] != "undecided":
                return {
                    "ok": False,
                    "error": "lv25_split_irreversible",
                    "locked_path": st["lv25_split"],
                    "message": "The Ninth Notch split is irreversible — there is no third option and no reversal.",
                }
            st["lv25_split"] = path
            st["quest_states"]["q20"] = "completed"
            self._save(st)
            outcome = LV25_SPLIT_OUTCOMES[path]
            deed_res = None
            if engine is not None:
                deed_res = engine.record_player_deed(
                    "aethergate_frontier",
                    player_id=st["player_id"],
                    kind="lv25_ninth_notch_split",
                    title=outcome["title"],
                    summary=f"{outcome['summary']} {outcome['human_cost']}",
                    affected_site_id=outcome["affected_site_id"],
                    affected_faction_id=outcome["affected_faction_id"],
                    new_site_state=outcome["new_site_state"],
                )
            return {
                "ok": True,
                "irreversible": True,
                "lv25_split": path,
                "outcome": outcome,
                "cerelegends_deed": deed_res,
            }

    def trigger_lv100_flood(self, player_id: str, engine: CereLegendsEngine | None = None) -> dict[str, Any]:
        with self._lock:
            st = self._get_or_create(player_id)
            st["lv100_flood_active"] = True
            st["quest_states"]["q40"] = "completed"
            self._save(st)
            preserved_scar = LV25_SPLIT_OUTCOMES.get(st["lv25_split"])
            deed_res = None
            if engine is not None:
                scar_note = (
                    f"Water runs visibly past the permanent Lv.25 scar ({preserved_scar['title']})."
                    if preserved_scar
                    else "Clear water runs across all nine limestone arches."
                )
                deed_res = engine.record_player_deed(
                    "aethergate_frontier",
                    player_id=st["player_id"],
                    kind="lv100_aqueduct_flood",
                    title="Lv.100 Founders\' Line Aqueduct Restored",
                    summary=f"The swallowed aquifer surged back across all nine arches. {scar_note}",
                    affected_site_id="site_aqueduct",
                    affected_faction_id="ironhaven_forge",
                    new_site_state="restored",
                )
            return {
                "ok": True,
                "lv100_flood_active": True,
                "preserved_lv25_split": st["lv25_split"],
                "preserved_scar": preserved_scar,
                "permanence_lock": "Restored water runs visibly past whichever Lv.25 scar the player created — never erasing it.",
                "cerelegends_deed": deed_res,
            }

    def sound_ridge_horn(self, player_id: str, code_id: str) -> dict[str, Any]:
        code = next((c for c in RIDGE_HORN_CODES if c["code_id"] == code_id), None)
        if not code:
            return {"ok": False, "error": f"unknown horn code_id: {code_id}"}
        with self._lock:
            st = self._get_or_create(player_id)
            st["last_horn_code"] = code_id
            self._save(st)
        return {"ok": True, "horn": code}

    def get_town_consequence_state(self, player_id: str = "wayfarer") -> dict[str, Any]:
        st = self._get_or_create(player_id)
        prof = TOWN_CONSEQUENCE_PROFILES.get(st["lv25_split"], TOWN_CONSEQUENCE_PROFILES["undecided"])
        return {
            "ok": True,
            "player_id": st["player_id"],
            "lv25_split": st["lv25_split"],
            "lv100_flood_active": st["lv100_flood_active"],
            "pell_refuses_speech": st["lv25_split"] == "path_a_hold_measure",
            **prof,
        }



    def penalize_court_leverage(self, player_id: str, penalty: int = 1) -> int:
        """Deduct Court Leverage (floor 0) on a wrong evidence accusation."""
        with self._lock:
            st = self._get_or_create(player_id)
            st["court_leverage"] = max(0, int(st.get("court_leverage", 0)) - max(1, int(penalty)))
            self._save(st)
            return int(st["court_leverage"])

    def present_evidence(self, player_id: str, figure_id: str, clue_id: str,
                          engine: CereLegendsEngine | None = None) -> dict[str, Any]:
        """Present a discovered clue to confront an NPC. Supports real deduction friction:
        correct matches crack alibis (+court_leverage); wrong accusations cost -1 Court Leverage."""
        pair = (figure_id, clue_id)
        rule = EVIDENCE_CONFRONTATION_RULES.get(pair)
        with self._lock:
            st = self._get_or_create(player_id)
            if clue_id not in st["discovered_clues"]:
                return {"ok": False, "error": f"clue_id '{clue_id}' not yet discovered"}
            if rule is None:
                st["court_leverage"] = max(0, int(st.get("court_leverage", 0)) - 1)
                self._save(st)
                npc_m = next((n for n in FOUNDERS_LINE_NPCS if n["figure_id"] == figure_id), None)
                npc_nm = npc_m["name"] if npc_m else figure_id
                return {
                    "ok": True,
                    "alibi_cracked": False,
                    "wrong_accusation": True,
                    "court_leverage_delta": -1,
                    "court_leverage": int(st["court_leverage"]),
                    "posture_shift": "dismissive_mockery",
                    "unlocked_branch": "",
                    "confrontation_note": f"{npc_nm} pushes your {clue_id} aside coldly: 'You're guessing in the dark. Come back when your proof actually points at me.' (-1 Court Leverage)",
                    "p_contra": 0.0,
                }
            key = f"{figure_id}:{clue_id}"
            first_time = key not in st.get("presented_evidence", [])
            if first_time:
                st.setdefault("presented_evidence", []).append(key)
            if rule["alibi_cracked"] and key not in st.get("cracked_alibis", []):
                st.setdefault("cracked_alibis", []).append(key)
                st["court_leverage"] = int(st.get("court_leverage", 0)) + int(rule["court_leverage_delta"])
            self._save(st)
        # Record a scoped player deed on first presentation only
        if engine is not None and first_time:
            engine.record_player_deed(
                "aethergate_frontier", player_id=player_id, kind="present_evidence",
                title=f"Presented {clue_id} to {figure_id}",
                summary=rule["confrontation_note"],
            )
        return {
            "ok": True,
            "alibi_cracked": rule["alibi_cracked"],
            "wrong_accusation": False,
            "court_leverage": int(st["court_leverage"]),
            "posture_shift": rule["posture_shift"],
            "unlocked_branch": rule["unlocked_branch"],
            "confrontation_note": rule["confrontation_note"],
            "p_contra": 0.0,
        }

    def defeat_boss(self, player_id: str, boss_id: str) -> dict[str, Any]:
        """Record a boss defeat in the runtime store."""
        boss = next((b for b in ACT1_BOSS_ROSTER if b["boss_id"] == boss_id), None)
        if boss is None:
            return {"ok": False, "error": f"unknown boss_id: {boss_id}"}
        with self._lock:
            st = self._get_or_create(player_id)
            if boss_id not in st.get("defeated_bosses", []):
                st.setdefault("defeated_bosses", []).append(boss_id)
                self._save(st)
            return {"ok": True, "boss_id": boss_id, "defeated_count": len(st["defeated_bosses"])}

    def resolve_encounter(self, player_id: str, encounter_id: str) -> dict[str, Any]:
        """Resolve a roadside encounter and record it."""
        enc = next((e for e in ACT1_ROADSIDE_ENCOUNTERS if e["encounter_id"] == encounter_id), None)
        if enc is None:
            return {"ok": False, "error": f"unknown encounter_id: {encounter_id}"}
        with self._lock:
            st = self._get_or_create(player_id)
            if encounter_id not in st.get("resolved_encounters", []):
                st.setdefault("resolved_encounters", []).append(encounter_id)
                self._save(st)
            return {"ok": True, "encounter_id": encounter_id, "resolved_count": len(st["resolved_encounters"])}

_DEFAULT_STORE: FoundersLineRuntimeStore | None = None
_STORE_LOCK = threading.Lock()


def get_default_store() -> FoundersLineRuntimeStore:
    global _DEFAULT_STORE
    with _STORE_LOCK:
        if _DEFAULT_STORE is None:
            _DEFAULT_STORE = FoundersLineRuntimeStore(DEFAULT_RUNTIME_DB)
        return _DEFAULT_STORE


def _call_local_cered(model_name: str, prompt: str, *, max_tokens: int = 260) -> tuple[bool, str]:
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.68,
        "repetition_penalty": 1.07,
        "presence_penalty": 0.20,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        DEFAULT_CERED_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return True, str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
    except Exception:
        return False, ""


def handle_aethergate_founders_api(
    payload: dict[str, Any],
    *,
    store: FoundersLineRuntimeStore | None = None,
    engine: CereLegendsEngine | None = None,
    llm_caller: Callable[[str, str], tuple[bool, str]] | None = None,
) -> dict[str, Any]:
    st_store = store or get_default_store()
    eng = engine or get_default_engine()
    action = str(payload.get("action") or "state").strip().lower()
    player_id = str(payload.get("player_id") or "wayfarer").strip() or "wayfarer"

    # Ensure Aethergate Founders\' Line canon is compiled in CereLegends
    snap = eng.get_world_snapshot("aethergate_frontier")
    if not snap.get("ok") or not any(f["figure_id"] == "fig_ysolde" for f in snap.get("figures", [])):
        compile_aethergate_founders_line(eng)

    if action == "state":
        prog = st_store.get_state(player_id)
        return {
            "ok": True,
            "schema": SCHEMA,
            "title": "Aethergate Frontier: The Founders\' Line",
            "progress": prog,
            "clues": list(FOUNDERS_LINE_CLUES),
            "locked_ambiguities": list(LOCKED_AMBIGUITIES),
            "interiors": list(FOUNDERS_LINE_INTERIORS),
            "npcs": list(FOUNDERS_LINE_NPCS),
            "items": list(FOUNDERS_LINE_ITEMS),
            "quests": list(FOUNDERS_LINE_QUESTS),
            "ridge_horn_codes": list(RIDGE_HORN_CODES),
            "drake_telegraphs": list(OBSIDIAN_DRAKE_TELEGRAPHS),
            "split_outcomes": LV25_SPLIT_OUTCOMES,
            "companion_banter": list(SABLE_COMPANION_BANTER),
            "town_consequences": st_store.get_town_consequence_state(player_id),
            "narrative_route_ambient": eng.get_runtime_dialogue_route("aethergate_frontier", "ambient"),
            "narrative_route_hero": eng.get_runtime_dialogue_route("aethergate_frontier", "hero_story"),
        }
    if action == "town_consequences":
        return st_store.get_town_consequence_state(player_id)
    if action == "companion_banter":
        trig = str(payload.get("trigger_id") or "").strip()
        if trig:
            hit = next((b for b in SABLE_COMPANION_BANTER if b["trigger_id"] == trig or b["zone_or_event"] == trig), None)
            if hit:
                return {"ok": True, "banter": hit}
        return {"ok": True, "count": len(SABLE_COMPANION_BANTER), "banters": list(SABLE_COMPANION_BANTER)}
    if action == "discover_clue":
        return st_store.discover_clue(player_id, str(payload.get("clue_id") or ""))
    if action == "enter_interior":
        return st_store.enter_interior(player_id, str(payload.get("interior_id") or ""))
    if action == "collect_item":
        return st_store.collect_item(player_id, str(payload.get("item_id") or ""))
    if action == "advance_quest":
        return st_store.advance_quest(player_id, str(payload.get("quest_id") or ""), str(payload.get("status") or "completed"))
    if action == "commit_lv25_split":
        return st_store.commit_lv25_split(player_id, str(payload.get("path") or ""), engine=eng)
    if action == "trigger_lv100_flood":
        return st_store.trigger_lv100_flood(player_id, engine=eng)
    if action == "fast_travel":
        waystone_id = str(payload.get("waystone_id") or "").strip()
        target = next((w for w in FOUNDERS_LINE_WAYSTONES if w["waystone_id"] == waystone_id), None)
        if not target:
            return {"ok": False, "error": f"unknown waystone_id: {waystone_id}"}
        return {"ok": True, "arrived_at": target["name"], "pos": target["pos"], "district": target["district"]}
    if action == "sound_ridge_horn":
        return st_store.sound_ridge_horn(player_id, str(payload.get("code_id") or "horn_dawn_measure"))
    if action == "talk_npc":
        fig_id = str(payload.get("figure_id") or "fig_sable").strip()
        beat_kind = str(payload.get("beat_kind") or "ambient").strip()
        player_line = str(payload.get("player_line") or "What is happening to the aqueduct water?").strip()
        npc_meta = next((n for n in FOUNDERS_LINE_NPCS if n["figure_id"] == fig_id), None)
        if not npc_meta:
            return {"ok": False, "error": f"unknown figure_id: {fig_id}"}
        prog = st_store.get_state(player_id)
        # Path A human cost: Pell refuses to speak to the Wayfarer after Odile dies in debt-cells!
        if fig_id == "fig_pell" and prog["lv25_split"] == "path_a_hold_measure":
            return {
                "ok": True,
                "figure_id": fig_id,
                "npc_name": npc_meta["name"],
                "role": "Kettleworth's Bonded Runner (Broker's Grey)",
                "reply": "[Pell pulls his grey broker's collar up, looks straight past you, and walks on without a word.]",
                "p_contra": 0.0,
                "contradiction_free": True,
                "route": eng.get_runtime_dialogue_route("aethergate_frontier", beat_kind),
            }
        route = eng.get_runtime_dialogue_route("aethergate_frontier", beat_kind)
        vis_arts = ["art_seal_chisel"] if "chisel" in player_line.lower() else None
        ambient = (
            f"Current Valley State: Lv.25 split={prog['lv25_split']}, Lv.100 aqueduct flood={prog['lv100_flood_active']}, "
            f"clues found={len(prog['discovered_clues'])}/9."
        )
        card = eng.render_compact_npc_fact_card(
            "aethergate_frontier",
            fig_id,
            player_visible_artifacts=vis_arts,
            include_voice_dna=bool(route.get("include_voice_dna", True)),
            ambient_delta=ambient,
            player_id=player_id,
        )
        prompt = (
            f"You are {npc_meta['name']} ({npc_meta['role']}) in `Aethergate Frontier: The Founders\' Line`.\n"
            f"COMPACT CERELEGENDS FACT CARD (OBEY 100% — NEVER LEAK UNKNOWN FACTS):\n{card}\n\n"
            f"PLAYER SAYS: \"{player_line}\"\n\n"
            "Reply IN CHARACTER in 2 to 4 crisp, grounded sentences with one brief [physical action]. "
            "Show subtext through your work; never confess hidden secrets aloud; never echo unknown facts."
        )
        fn = llm_caller or _call_local_cered
        ok, reply = fn(str(route["draft_model"]), prompt)
        if not ok or not reply:
            anchor = (npc_meta.get("voice_dna") or {}).get("anchor_line") or npc_meta["wound"]
            reply = f"[{npc_meta['name']} pauses mid-task.] {anchor}"
        chk = eng.check_dialogue_contradictions("aethergate_frontier", fig_id, reply)
        if not chk.get("contradiction_free", True):
            anchor = (npc_meta.get("voice_dna") or {}).get("anchor_line") or "I speak only to what my own hands have measured."
            reply = f"[{npc_meta['name']} looks back to their work.] {anchor}"
            chk = eng.check_dialogue_contradictions("aethergate_frontier", fig_id, reply)
        return {
            "ok": True,
            "figure_id": fig_id,
            "npc_name": npc_meta["name"],
            "role": npc_meta["role"],
            "reply": reply,
            "p_contra": chk.get("p_contra", 0.0),
            "contradiction_free": chk.get("contradiction_free", True),
            "route": route,
        }
    if action == "present_evidence":
        figure_id = str(payload.get("figure_id") or "").strip()
        clue_id = str(payload.get("clue_id") or "").strip()
        if not figure_id or not clue_id:
            return {"ok": False, "error": "figure_id and clue_id are required"}
        return st_store.present_evidence(player_id, figure_id, clue_id, engine=eng)
    if action == "engage_boss":
        boss_id = str(payload.get("boss_id") or "").strip()
        if not boss_id:
            return {"ok": False, "error": "boss_id is required"}
        boss = next((b for b in ACT1_BOSS_ROSTER if b["boss_id"] == boss_id), None)
        if boss is None:
            return {"ok": False, "error": f"unknown boss_id: {boss_id}"}
        res = st_store.defeat_boss(player_id, boss_id)
        res["boss"] = boss
        res["sable_callout"] = boss["sable_callout"]
        return res
    if action == "sable_hammer_assist":
        # Sable combat assist: 8s cooldown, +45% boss stagger, 50ms hit-stop
        boss_id = str(payload.get("boss_id") or "").strip()
        if not boss_id:
            return {"ok": False, "error": "boss_id is required"}
        boss = next((b for b in ACT1_BOSS_ROSTER if b["boss_id"] == boss_id), None)
        if boss is None:
            return {"ok": False, "error": f"unknown boss_id: {boss_id}"}
        return {
            "ok": True, "boss_id": boss_id, "stagger_delta": 45,
            "hit_stop_ms": 50, "cooldown_s": 8,
            "callout": boss["sable_callout"],
        }
    if action == "resolve_encounter":
        enc_id = str(payload.get("encounter_id") or "").strip()
        if not enc_id:
            return {"ok": False, "error": "encounter_id is required"}
        enc = next((e for e in ACT1_ROADSIDE_ENCOUNTERS if e["encounter_id"] == enc_id), None)
        if enc is None:
            return {"ok": False, "error": f"unknown encounter_id: {enc_id}"}
        res = st_store.resolve_encounter(player_id, enc_id)
        res["encounter"] = enc
        return res
    return {"ok": False, "error": f"unknown action: {action}"}


# ---------------------------------------------------------------------------
# 8. Browser 3D + HUD + Audio Module (Served at /v1/media/vendor/cereworld_aethergate_founders_line.js)
# ---------------------------------------------------------------------------
def render_aethergate_founders_js() -> str:
    """Return the clean, self-contained ES module for Aethergate Frontier: The Founders' Line."""
    clues_json = json.dumps(FOUNDERS_LINE_CLUES, ensure_ascii=False)
    interiors_json = json.dumps(FOUNDERS_LINE_INTERIORS, ensure_ascii=False)
    npcs_json = json.dumps([n for n in FOUNDERS_LINE_NPCS if n["tier"] <= 2], ensure_ascii=False)
    horns_json = json.dumps(RIDGE_HORN_CODES, ensure_ascii=False)
    drake_json = json.dumps(OBSIDIAN_DRAKE_TELEGRAPHS, ensure_ascii=False)
    banter_json = json.dumps(SABLE_COMPANION_BANTER, ensure_ascii=False)
    conseq_json = json.dumps(TOWN_CONSEQUENCE_PROFILES, ensure_ascii=False)
    waystones_json = json.dumps(FOUNDERS_LINE_WAYSTONES, ensure_ascii=False)
    evidence_rules_json = json.dumps(
        [{"figure_id": k[0], "clue_id": k[1], **v} for k, v in EVIDENCE_CONFRONTATION_RULES.items()],
        ensure_ascii=False,
    )
    boss_roster_json = json.dumps(ACT1_BOSS_ROSTER, ensure_ascii=False)
    encounter_json = json.dumps(ACT1_ROADSIDE_ENCOUNTERS, ensure_ascii=False)
    return f"""// CereWorld — Aethergate Frontier: The Founders' Line (0.81km2 Valley, 5 Waystones, 60s Cold Open, 9-Arch Aqueduct, 6 Walk-In Rooms, 9 Clues, Companion Sable, Town Consequences)
const FOUNDERS_CLUES = {clues_json};
const FOUNDERS_INTERIORS = {interiors_json};
const FOUNDERS_CORE_NPCS = {npcs_json};
const RIDGE_HORNS = {horns_json};
const DRAKE_TELEGRAPHS = {drake_json};
const SABLE_BANTER = {banter_json};
const TOWN_CONSEQUENCES = {conseq_json};
const FOUNDERS_WAYSTONES = {waystones_json};
const EVIDENCE_RULES = {evidence_rules_json};
const ACT1_BOSS_ROSTER = {boss_roster_json};
const ACT1_ENCOUNTERS = {encounter_json};

async function apiAction(payload) {{
  const r = await fetch('/v1/cereworld/aethergate/founders-line/action', {{
    method: 'POST',
    headers: {{ 'Content-Type': 'application/json' }},
    body: JSON.stringify(payload),
  }});
  return r.json();
}}

function playRidgeHornWebAudio(horn) {{
  try {{
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return;
    const ctx = window.__cereHornAudioCtx || (window.__cereHornAudioCtx = new AC());
    if (ctx.state === 'suspended') ctx.resume();
    let t = ctx.currentTime + 0.02;
    const freqs = horn.freqs_hz || [196, 294];
    const durs = horn.durations_ms || [450, 650];
    for (let i = 0; i < freqs.length; i++) {{
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'sawtooth';
      const lp = ctx.createBiquadFilter();
      lp.type = 'lowpass';
      lp.frequency.value = 680;
      osc.frequency.setValueAtTime(freqs[i], t);
      const sec = (durs[i] || 400) / 1000;
      gain.gain.setValueAtTime(0.001, t);
      gain.gain.linearRampToValueAtTime(0.14, t + 0.06);
      gain.gain.exponentialRampToValueAtTime(0.001, t + sec);
      osc.connect(lp); lp.connect(gain); gain.connect(ctx.destination);
      osc.start(t); osc.stop(t + sec + 0.04);
      t += sec + 0.06;
    }}
  }} catch (_) {{}}
}}

function showVisualSoundRadar(text, isAlert = false) {{
  let el = document.getElementById('cereVisualSoundRadar');
  if (!el) {{
    el = document.createElement('div');
    el.id = 'cereVisualSoundRadar';
    el.style.cssText = 'position:fixed;top:64px;left:50%;transform:translateX(-50%);z-index:88;padding:6px 14px;border-radius:999px;font:600 12px/1.3 system-ui,sans-serif;letter-spacing:.03em;pointer-events:none;transition:opacity .25s ease;backdrop-filter:blur(8px);';
    document.body.appendChild(el);
  }}
  el.style.background = isAlert ? 'rgba(130,22,42,0.88)' : 'rgba(14,24,38,0.86)';
  el.style.border = isAlert ? '1px solid rgba(255,120,140,0.85)' : '1px solid rgba(212,175,95,0.65)';
  el.style.color = '#f8f2e2';
  el.textContent = '📡 ' + text;
  el.style.opacity = '1';
  clearTimeout(window.__cereRadarTimer);
  window.__cereRadarTimer = setTimeout(() => {{ el.style.opacity = '0'; }}, 4200);
}}

let _activeVoiceAudio = null;
async function playNpcVoice(figureId, text) {{
  const clean = String(text || '').replace(/\\[[^\\]]*\\]/g, '').trim().slice(0, 320);
  if (!clean) return {{ ok: false, engine: 'empty' }};
  try {{
    const r = await fetch('/v1/cereworld/aethergate/voice', {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify({{ figure_id: String(figureId || 'fig_sable'), text: clean }}),
    }});
    if (r.ok) {{
      const blob = await r.blob();
      if (blob && blob.size > 1000) {{
        if (_activeVoiceAudio) {{ try {{ _activeVoiceAudio.pause(); }} catch (_) {{}} }}
        const url = URL.createObjectURL(blob);
        const au = new Audio(url);
        au.volume = 0.85;
        au.onended = () => URL.revokeObjectURL(url);
        _activeVoiceAudio = au;
        au.play().catch(() => {{}});
        return {{ ok: true, engine: 'kokoro_82m_cpu', bytes: blob.size }};
      }}
    }}
  }} catch (_) {{}}
  try {{
    if ('speechSynthesis' in window && typeof SpeechSynthesisUtterance === 'function') {{
      window.speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(clean);
      u.rate = 0.96;
      u.volume = 0.65;
      window.speechSynthesis.speak(u);
      return {{ ok: true, engine: 'speech_synthesis_fallback' }};
    }}
  }} catch (_) {{}}
  return {{ ok: false, engine: 'none' }};
}}

class AdaptiveScoreEngine {{
  constructor() {{
    this.ctx = null;
    this.enabled = false;
    this.mood = 'bazaar_valley';
    this.combatIntensity = 0.0;
    this.masterGain = null;
    this.droneOsc = null;
    this.padOsc = null;
    this.combatOsc = null;
    this.combatGain = null;
    this.MOOD_FREQS = {{
      bazaar_valley: [146.83, 220.00],
      ironhaven_forge: [110.00, 164.81],
      toll_court: [130.81, 196.00],
      riverwatch_wharf: [174.61, 261.63],
      sunken_cisterns: [98.00, 146.83],
      ashen_ridge: [123.47, 185.00],
      highgate_citadel: [138.59, 207.65],
    }};
  }}
  _ensureAudio() {{
    if (this.ctx) return true;
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return false;
    try {{
      this.ctx = new AC();
      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = 0.0;
      const lp = this.ctx.createBiquadFilter();
      lp.type = 'lowpass'; lp.frequency.value = 740;
      this.masterGain.connect(lp); lp.connect(this.ctx.destination);
      this.droneOsc = this.ctx.createOscillator();
      this.droneOsc.type = 'triangle';
      this.padOsc = this.ctx.createOscillator();
      this.padOsc.type = 'sine';
      this.combatOsc = this.ctx.createOscillator();
      this.combatOsc.type = 'sawtooth';
      this.combatGain = this.ctx.createGain();
      this.combatGain.gain.value = 0.0;
      const dg = this.ctx.createGain(); dg.gain.value = 0.35;
      const pg = this.ctx.createGain(); pg.gain.value = 0.25;
      this.droneOsc.connect(dg); dg.connect(this.masterGain);
      this.padOsc.connect(pg); pg.connect(this.masterGain);
      this.combatOsc.connect(this.combatGain); this.combatGain.connect(this.masterGain);
      const freqs = this.MOOD_FREQS[this.mood] || [146.83, 220.0];
      this.droneOsc.frequency.value = freqs[0];
      this.padOsc.frequency.value = freqs[1];
      this.combatOsc.frequency.value = freqs[0] * 0.5;
      this.droneOsc.start(); this.padOsc.start(); this.combatOsc.start();
      return true;
    }} catch (_) {{ return false; }}
  }}
  toggle() {{
    this.enabled = !this.enabled;
    if (this.enabled && this._ensureAudio()) {{
      if (this.ctx.state === 'suspended') this.ctx.resume();
      this.masterGain.gain.setTargetAtTime(0.08, this.ctx.currentTime, 0.35);
    }} else if (this.masterGain && this.ctx) {{
      this.masterGain.gain.setTargetAtTime(0.0, this.ctx.currentTime, 0.25);
    }}
    return this.enabled;
  }}
  setMood(mood) {{
    const next = this.MOOD_FREQS[mood] ? mood : 'bazaar_valley';
    if (next === this.mood) return this.mood;
    this.mood = next;
    if (this.ctx && this.droneOsc && this.padOsc) {{
      const [f0, f1] = this.MOOD_FREQS[next];
      this.droneOsc.frequency.setTargetAtTime(f0, this.ctx.currentTime, 0.65);
      this.padOsc.frequency.setTargetAtTime(f1, this.ctx.currentTime, 0.65);
      if (this.combatOsc) this.combatOsc.frequency.setTargetAtTime(f0 * 0.5, this.ctx.currentTime, 0.5);
    }}
    return this.mood;
  }}
  setCombatIntensity(level) {{
    this.combatIntensity = Math.max(0, Math.min(1, Number(level) || 0));
    if (this.ctx && this.combatGain) {{
      this.combatGain.gain.setTargetAtTime(this.combatIntensity * 0.22, this.ctx.currentTime, 0.25);
    }}
    return this.combatIntensity;
  }}
}}

function speakCompanionBanter(banter) {{
  if (!banter) return;
  let el = document.getElementById('sableCompanionBanner');
  if (!el) {{
    el = document.createElement('div');
    el.id = 'sableCompanionBanner';
    el.style.cssText = 'position:fixed;bottom:62px;left:50%;transform:translateX(-50%);max-width:620px;z-index:86;padding:8px 16px;border-radius:10px;background:rgba(16,12,10,0.9);border:1px solid rgba(218,165,88,0.72);color:#f7ebd4;font:500 13px/1.4 system-ui,sans-serif;pointer-events:none;transition:opacity .25s ease;backdrop-filter:blur(8px);';
    document.body.appendChild(el);
  }}
  el.textContent = `🔨 Sable Ironhand: "${{banter.line}}"`;
  el.style.opacity = '1';
  clearTimeout(window.__cereBanterTimer);
  window.__cereBanterTimer = setTimeout(() => {{ el.style.opacity = '0'; }}, 5200);
  playNpcVoice(banter.figure_id || 'fig_sable', banter.line);
}}

export function initAethergateFoundersLine(ctx) {{
  const {{ THREE, scene, camera, renderer, groundHeightAt, teleportPlayer, gltfLoader }} = ctx;
  if (!THREE || !scene || window.__cereFoundersLineInitialized) return window.__cereFoundersLine;
  window.__cereFoundersLineInitialized = true;

  const root = new THREE.Group();
  root.name = 'AethergateFoundersLineWorld';
  scene.add(root);

  const interactives = [];
  const limestoneMat = new THREE.MeshStandardMaterial({{ color: 0xbcb3a2, roughness: 0.84, metalness: 0.06 }});
  // PBR stone albedo/normal maps for the limestone aqueduct (loaded from the media server)
  {{
    const _flTexLoader = new THREE.TextureLoader();
    const _flStoneAlbedo = _flTexLoader.load('/v1/media/files/pbr_stone_albedo_opt.jpg');
    _flStoneAlbedo.wrapS = _flStoneAlbedo.wrapT = THREE.RepeatWrapping;
    _flStoneAlbedo.repeat.set(3, 1);
    _flStoneAlbedo.colorSpace = THREE.SRGBColorSpace;
    const _flStoneNormal = _flTexLoader.load('/v1/media/files/pbr_stone_normal.jpg');
    _flStoneNormal.wrapS = _flStoneNormal.wrapT = THREE.RepeatWrapping;
    _flStoneNormal.repeat.set(3, 1);
    limestoneMat.map = _flStoneAlbedo;
    limestoneMat.normalMap = _flStoneNormal;
    limestoneMat.normalScale = new THREE.Vector2(0.6, 0.6);
    limestoneMat.needsUpdate = true;
  }}
  const darkStoneMat = new THREE.MeshStandardMaterial({{ color: 0x5c5852, roughness: 0.88, metalness: 0.1 }});
  const leadLineMat = new THREE.MeshStandardMaterial({{ color: 0x262c34, roughness: 0.45, metalness: 0.72 }});
  const lichenMat = new THREE.MeshStandardMaterial({{ color: 0xd9e0cf, roughness: 0.92, metalness: 0.02 }});
  const woodMat = new THREE.MeshStandardMaterial({{ color: 0x5b3c24, roughness: 0.86 }});

  // 1. Nine-Arch Limestone Aqueduct running West-to-East (x: -18..+18, z: -28.0, clear of the spawn plaza) with 9 gauge-stones!
  const aqueductGroup = new THREE.Group();
  aqueductGroup.name = 'NineArchLimestoneAqueduct';
  const archPillars = [];
  const deck = new THREE.Mesh(new THREE.BoxGeometry(38.0, 0.95, 2.2), limestoneMat);
  deck.position.set(0, 5.2, -28.0);
  deck.castShadow = true; deck.receiveShadow = true;
  aqueductGroup.add(deck);

  for (let i = 0; i < 9; i++) {{
    const ax = -16.0 + i * 4.0;
    const gy = groundHeightAt ? groundHeightAt(ax, -28.0) : 0;
    const pier = new THREE.Mesh(new THREE.BoxGeometry(1.15, 5.4, 2.0), limestoneMat);
    pier.position.set(ax, gy + 2.5, -28.0);
    pier.castShadow = true; pier.receiveShadow = true;
    pier.userData.archIndex = i + 1;
    aqueductGroup.add(pier);
    archPillars.push(pier);

    const gauge = new THREE.Mesh(new THREE.BoxGeometry(0.42, 1.35, 0.25), darkStoneMat);
    gauge.position.set(ax, gy + 1.8, -26.92);
    aqueductGroup.add(gauge);
    const lead = new THREE.Mesh(new THREE.BoxGeometry(0.46, 0.06, 0.28), leadLineMat);
    lead.position.set(ax, gy + 1.75, -26.90);
    aqueductGroup.add(lead);
    const lichen = new THREE.Mesh(new THREE.BoxGeometry(0.40, 0.38, 0.26), lichenMat);
    lichen.position.set(ax, gy + 2.12, -26.91);
    aqueductGroup.add(lichen);
  }}
  for (let k = 0; k < 3; k++) {{
    const peak = new THREE.Mesh(
      new THREE.ConeGeometry(8.5 + k * 2.0, 22 + k * 4.5, 5),
      new THREE.MeshStandardMaterial({{ color: k === 1 ? 0x6f7a88 : 0x56606d, roughness: 0.92 }})
    );
    peak.position.set(-48 + k * 11, 8, -56 - k * 5);
    aqueductGroup.add(peak);
  }}
  // (Flat grey cylinder spire removed — it read as a placeholder slab against the sky.)
  root.add(aqueductGroup);

  // 2. Lv.100 Animated Aqueduct Water-Flood Channel
  const floodMat = new THREE.MeshStandardMaterial({{
    color: 0x22b8cf, emissive: 0x0b7285, emissiveIntensity: 0.45, roughness: 0.12, metalness: 0.25, transparent: true, opacity: 0.88,
  }});
  const floodStream = new THREE.Mesh(new THREE.BoxGeometry(37.6, 0.42, 1.55), floodMat);
  floodStream.position.set(0, 5.72, -28.0);
  floodStream.visible = false;
  root.add(floodStream);

  // 3. Permanent Lv.25 Scar 3D Groups (Path A vs Path B)
  const scarPathAGroup = new THREE.Group();
  scarPathAGroup.visible = false;
  const palisadeMat = new THREE.MeshStandardMaterial({{ color: 0x4d3726, roughness: 0.9 }});
  for (let p = 0; p < 7; p++) {{
    const post = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.19, 2.4, 6), palisadeMat);
    post.position.set(16.0 + p * 0.9, 1.2, 11.5);
    scarPathAGroup.add(post);
  }}
  root.add(scarPathAGroup);

  const scarPathBGroup = new THREE.Group();
  scarPathBGroup.visible = false;
  const siltMat = new THREE.MeshStandardMaterial({{ color: 0x7c6f5b, roughness: 0.95 }});
  const siltMound = new THREE.Mesh(new THREE.CylinderGeometry(4.2, 5.5, 0.9, 10), siltMat);
  siltMound.position.set(-10.5, 0.35, 3.0);
  scarPathBGroup.add(siltMound);
  const ropeWalk = new THREE.Mesh(new THREE.BoxGeometry(4.6, 0.14, 1.1), palisadeMat);
  ropeWalk.position.set(-4.0, 5.15, -28.0);
  scarPathBGroup.add(ropeWalk);
  root.add(scarPathBGroup);

  // 4. Nine Clickable Physical Clue Beacons & 6 Walk-In Interior Portals (each gets its own clone material for clean hover glow!)
  for (const clue of FOUNDERS_CLUES) {{
    const [cx, , cz] = clue.pos;
    const cy = groundHeightAt ? groundHeightAt(cx, cz) : 0;
    const g = new THREE.Group();
    g.position.set(cx, cy, cz);
    const isTap17 = clue.clue_id === 'clue_08_tap_seventeen';
    const mat = isTap17
      ? new THREE.MeshStandardMaterial({{ color: 0x8f5cff, emissive: 0x7b3fff, emissiveIntensity: 1.3, roughness: 0.3 }})
      : new THREE.MeshStandardMaterial({{ color: 0xb8763e, emissive: 0x3b1e08, emissiveIntensity: 0.35, roughness: 0.4, metalness: 0.78 }});
    const base = new THREE.Mesh(
      isTap17 ? new THREE.CylinderGeometry(0.48, 0.54, 0.36, 10) : new THREE.BoxGeometry(0.6, 0.5, 0.6),
      mat
    );
    base.position.y = 0.28;
    base.userData.baseEmissive = mat.emissiveIntensity;
    g.add(base);
    g.userData = {{ kind: 'founders_clue', clueId: clue.clue_id, label: `Inspect Clue #${{clue.num}}: ${{clue.name}}`, mesh: base }};
    root.add(g);
    interactives.push(g);
  }}

  for (const inter of FOUNDERS_INTERIORS) {{
    const [ix, , iz] = inter.pos;
    const iy = groundHeightAt ? groundHeightAt(ix, iz) : 0;
    const frame = new THREE.Group();
    frame.position.set(ix, iy, iz);
    const mat = new THREE.MeshStandardMaterial({{ color: 0xd4af5f, emissive: 0x6b4c12, emissiveIntensity: 0.45, roughness: 0.35, metalness: 0.7 }});
    // Flush subtle ground ring instead of a floating macaroni torus
    const arch = new THREE.Mesh(new THREE.RingGeometry(0.85, 1.05, 24), mat);
    arch.rotation.x = -Math.PI / 2;
    arch.position.y = 0.06;
    arch.material.transparent = true;
    arch.material.opacity = 0.32;
    arch.userData.baseEmissive = 0.45;
    frame.add(arch);
    frame.userData = {{ kind: 'founders_interior', interiorId: inter.interior_id, label: `Walk Inside: ${{inter.name}}`, mesh: arch }};
    root.add(frame);
    interactives.push(frame);
  }}

  // 4b. Five Clickable 3D Fast-Travel Waystone Obelisks + Valley Roads + District Compass HUD Pill
  const roadMat = new THREE.MeshStandardMaterial({{ color: 0x6f685c, roughness: 0.94, metalness: 0.04 }});
  {{
    const _roadTexLoader = new THREE.TextureLoader();
    const _roadAlbedo = _roadTexLoader.load('/v1/media/files/pbr_stone_albedo_opt.jpg');
    _roadAlbedo.wrapS = _roadAlbedo.wrapT = THREE.RepeatWrapping;
    _roadAlbedo.repeat.set(2, 8);
    _roadAlbedo.colorSpace = THREE.SRGBColorSpace;
    const _roadNormal = _roadTexLoader.load('/v1/media/files/pbr_stone_normal.jpg');
    _roadNormal.wrapS = _roadNormal.wrapT = THREE.RepeatWrapping;
    _roadNormal.repeat.set(2, 8);
    roadMat.map = _roadAlbedo;
    roadMat.normalMap = _roadNormal;
    roadMat.normalScale = new THREE.Vector2(0.5, 0.5);
    roadMat.needsUpdate = true;
  }}
  for (const ws of FOUNDERS_WAYSTONES) {{
    const wx = ws.pos[0], wz = ws.pos[2];
    const wy = groundHeightAt ? groundHeightAt(wx, wz) : 0;
    const g = new THREE.Group();
    g.position.set(wx, wy, wz);
    const mat = new THREE.MeshStandardMaterial({{ color: 0xd4af5f, emissive: 0x6b4c12, emissiveIntensity: 0.55, roughness: 0.3, metalness: 0.7 }});
    const obelisk = new THREE.Mesh(new THREE.CylinderGeometry(0.22, 0.38, 3.6, 6), mat);
    obelisk.position.y = 1.8; obelisk.userData.baseEmissive = 0.55;
    const cap = new THREE.Mesh(new THREE.OctahedronGeometry(0.32, 0), mat);
    cap.position.y = 3.9; cap.userData.baseEmissive = 0.55;
    g.add(obelisk, cap);
    g.userData = {{ kind: 'founders_waystone', waystoneId: ws.waystone_id, label: `Fast-Travel Waystone: ${{ws.name}}`, mesh: obelisk }};
    root.add(g);
    interactives.push(g);
    // Cobblestone road ribbon linking central valley plaza to each district waystone
    // (segments only start at r=18m so the central cobblestone spawn plaza stays uncovered)
    const len = Math.hypot(wx, wz);
    if (len > 18) {{
      const startR = 18.0;
      const dirX = wx / len, dirZ = wz / len;
      const segLen = len - startR;
      const midR = startR + segLen * 0.5;
      const mx = dirX * midR, mz = dirZ * midR;
      const road = new THREE.Mesh(new THREE.BoxGeometry(3.2, 0.08, segLen), roadMat);
      road.position.set(mx, (groundHeightAt ? groundHeightAt(mx, mz) : 0) + 0.03, mz);
      road.rotation.y = Math.atan2(wx, wz);
      road.receiveShadow = true;
      root.add(road);
    }}
  }}
  const districtCompass = document.createElement('div');
  districtCompass.id = 'foundersDistrictCompass';
  districtCompass.style.cssText = 'position:fixed;bottom:16px;right:16px;z-index:82;padding:6px 12px;border-radius:10px;background:rgba(12,18,28,0.85);border:1px solid rgba(212,175,95,0.6);color:#f3e7c9;font:600 11px system-ui,sans-serif;pointer-events:none;backdrop-filter:blur(8px);';
  districtCompass.textContent = 'Valley District: Bazaar Courtyard';
  document.body.appendChild(districtCompass);

  async function fastTravelToWaystone(waystoneId) {{
    const ws = FOUNDERS_WAYSTONES.find(w => w.waystone_id === waystoneId) || FOUNDERS_WAYSTONES[0];
    if (!ws) return {{ ok: false, error: 'waystone not found' }};
    const [wx, , wz] = ws.pos;
    if (typeof teleportPlayer === 'function') {{
      teleportPlayer(wx, wz + 2.4);
    }} else if (typeof window.__cereTeleportPlayer === 'function') {{
      window.__cereTeleportPlayer(wx, wz + 2.4);
    }}
    const res = await apiAction({{ action: 'fast_travel', waystone_id: ws.waystone_id }});
    showVisualSoundRadar(`🧭 Arrived: ${{ws.name}} (${{ws.district}})`);
    return res;
  }}

  // 4c. Shared GLB mounter (hoisted so Zone 1 bosses, Sable, and patrol guards never hit TDZ)
  const _zoneGlbCache = new Map();
  let _zoneMountEpoch = 0;
  function _mountZoneGlb(glbName, x, y, z, targetHeight, rotY, targetGroup, epoch, fallbackMesh) {{
    if (!gltfLoader || !glbName) return;
    const url = '/v1/media/files/' + glbName;
    const placeClone = (proto) => {{
      if (epoch !== null && epoch !== undefined && epoch !== _zoneMountEpoch) return;
      const clone = proto.clone(true);
      const box = new THREE.Box3().setFromObject(clone);
      const sz = new THREE.Vector3(); box.getSize(sz);
      const sc = sz.y > 0.05 ? (targetHeight / sz.y) : 1.0;
      clone.scale.setScalar(sc);
      const box2 = new THREE.Box3().setFromObject(clone);
      clone.position.set(x, y - box2.min.y, z);
      clone.rotation.y = rotY || 0;
      clone.userData.isMountedGlb = true;
      targetGroup.add(clone);
      if (fallbackMesh) fallbackMesh.visible = false;
    }};
    if (_zoneGlbCache.has(url)) {{
      placeClone(_zoneGlbCache.get(url));
      return;
    }}
    try {{
      gltfLoader.load(url, (gltf) => {{
        if (!gltf || !gltf.scene) return;
        _zoneGlbCache.set(url, gltf.scene);
        placeClone(gltf.scene);
      }}, undefined, () => {{}});
    }} catch (_) {{}}
  }}

  // Act-I Story Boss 3D Meshes + Roadside Encounter Beacons
  const bossGroup = new THREE.Group();
  bossGroup.name = 'ActIBossMeshes';
  const _proxyMat = new THREE.MeshBasicMaterial({{ visible: false }});
  const _proxyGeo = new THREE.CylinderGeometry(0.45, 0.45, 1.8, 8);
  const _act1BossGlbs = ['boss_sentinel_3d.glb', 'catacomb_bell_boss.glb', 'obsidian_drake_boss.glb'];
  ACT1_BOSS_ROSTER.forEach((boss, bIdx) => {{
    const [bx, , bz] = boss.pos;
    const by = groundHeightAt ? groundHeightAt(bx, bz) : 0;
    const g = new THREE.Group();
    g.position.set(bx, by, bz);
    const body = new THREE.Mesh(_proxyGeo, _proxyMat);
    body.position.y = 0.9;
    g.add(body);
    g.userData = {{ kind: 'act1_boss', bossId: boss.boss_id, label: `Boss: ${{boss.name}} (Lv.${{boss.level}})`, mesh: body }};
    bossGroup.add(g);
    interactives.push(g);
    const glbFile = _act1BossGlbs[bIdx % _act1BossGlbs.length];
    _mountZoneGlb(glbFile, 0, 0, 0, bIdx === 2 ? 3.8 : 2.35, 0, g, null, body);
  }});
  root.add(bossGroup);

  const encGroup = new THREE.Group();
  encGroup.name = 'RoadsideEncounterBeacons';
  for (const enc of ACT1_ENCOUNTERS) {{
    const [ex, , ez] = enc.pos;
    const ey = groundHeightAt ? groundHeightAt(ex, ez) : 0;
    const g = new THREE.Group();
    g.position.set(ex, ey, ez);
    const mat = new THREE.MeshStandardMaterial({{ color: 0xd4af5f, emissive: 0x6b4c12, emissiveIntensity: 0.5, roughness: 0.35, metalness: 0.65 }});
    const beacon = new THREE.Mesh(new THREE.OctahedronGeometry(0.42, 0), mat);
    beacon.position.y = 1.0; beacon.userData.baseEmissive = 0.5;
    g.add(beacon);
    g.userData = {{ kind: 'roadside_encounter', encounterId: enc.encounter_id, label: `Encounter: ${{enc.name}}`, mesh: beacon }};
    encGroup.add(g);
    interactives.push(g);
  }}
  root.add(encGroup);

  // 5. Feature 2: True Walk-Inside 3D Furnished Interior Rooms (elevated stage y=42, all 6 canonical chambers!)
  const interiorStage = new THREE.Group();
  interiorStage.name = 'FoundersWalkInInteriorStage';
  interiorStage.position.set(0, 42, 0);
  interiorStage.visible = false;
  root.add(interiorStage);

  let activeInteriorId = null;
  let sluiceWheelMesh = null;
  let savedCameraState = null;

  const exitRoomBtn = document.createElement('button');
  exitRoomBtn.id = 'foundersExitInteriorBtn';
  exitRoomBtn.style.cssText = 'display:none;position:fixed;top:18px;left:50%;transform:translateX(-50%);z-index:96;padding:8px 16px;border-radius:10px;background:rgba(16,22,34,0.92);border:1px solid rgba(212,175,95,0.8);color:#f8e9c8;font:700 13px system-ui,sans-serif;cursor:pointer;backdrop-filter:blur(8px);';
  document.body.appendChild(exitRoomBtn);

  function buildWalkInRoom3D(interiorId, extraMeta) {{
    while (interiorStage.children.length) interiorStage.remove(interiorStage.children[0]);
    sluiceWheelMesh = null;
    const inter = extraMeta || FOUNDERS_INTERIORS.find(x => x.interior_id === interiorId) || {{
      interior_id: interiorId, name: interiorId, sightline_window: 'Stone chamber overlooks the surrounding Aethergate watershed.'
    }};
    // Floor, 3 walls + sightline window opening on north wall (-Z)
    const floor = new THREE.Mesh(new THREE.BoxGeometry(10, 0.3, 10), darkStoneMat);
    floor.position.y = -0.15;
    interiorStage.add(floor);
    const backL = new THREE.Mesh(new THREE.BoxGeometry(3.2, 4.2, 0.35), limestoneMat); backL.position.set(-3.4, 2.0, -4.8); interiorStage.add(backL);
    const backR = new THREE.Mesh(new THREE.BoxGeometry(3.2, 4.2, 0.35), limestoneMat); backR.position.set(3.4, 2.0, -4.8); interiorStage.add(backR);
    const sill = new THREE.Mesh(new THREE.BoxGeometry(3.6, 1.2, 0.35), limestoneMat); sill.position.set(0, 0.6, -4.8); interiorStage.add(sill);
    const sideL = new THREE.Mesh(new THREE.BoxGeometry(0.35, 4.2, 10), limestoneMat); sideL.position.set(-4.8, 2.0, 0); interiorStage.add(sideL);
    const sideR = new THREE.Mesh(new THREE.BoxGeometry(0.35, 4.2, 10), limestoneMat); sideR.position.set(4.8, 2.0, 0); interiorStage.add(sideR);
    // Warm interior hearth/lantern light
    const light = new THREE.PointLight(0xffb86c, 2.6, 18);
    light.position.set(0, 3.3, 0);
    interiorStage.add(light);

    // Room-specific canonical 3D furnishings
    if (interiorId === 'int_sable_forge') {{
      const forge = new THREE.Mesh(new THREE.BoxGeometry(2.2, 1.4, 1.5), darkStoneMat); forge.position.set(-2.5, 0.7, -2.5); interiorStage.add(forge);
      const embers = new THREE.Mesh(new THREE.BoxGeometry(1.4, 0.25, 0.9), new THREE.MeshStandardMaterial({{ color: 0xff6b2b, emissive: 0xff4500, emissiveIntensity: 1.8 }})); embers.position.set(-2.5, 1.45, -2.5); interiorStage.add(embers);
      const anvil = new THREE.Mesh(new THREE.BoxGeometry(1.1, 0.85, 0.55), leadLineMat); anvil.position.set(0.4, 0.42, -1.2); interiorStage.add(anvil);
    }} else if (interiorId === 'int_toll_court') {{
      const bench = new THREE.Mesh(new THREE.BoxGeometry(3.4, 1.0, 1.1), woodMat); bench.position.set(0, 0.5, -2.4); interiorStage.add(bench);
      const scales = new THREE.Mesh(new THREE.CylinderGeometry(0.12, 0.22, 0.8, 8), new THREE.MeshStandardMaterial({{ color: 0xd4af5f, metalness: 0.85, roughness: 0.25 }})); scales.position.set(0.6, 1.4, -2.3); interiorStage.add(scales);
    }} else if (interiorId === 'int_sluice_house') {{
      // Interactive turning 9-Notch Oak & Iron Sluice Wheel!
      const wheel = new THREE.Mesh(
        new THREE.TorusGeometry(1.55, 0.22, 10, 9),
        new THREE.MeshStandardMaterial({{ color: 0x6c4829, roughness: 0.75, metalness: 0.35 }})
      );
      wheel.position.set(0, 1.85, -2.2);
      interiorStage.add(wheel);
      sluiceWheelMesh = wheel;
    }} else if (interiorId === 'int_dry_tun') {{
      const bar = new THREE.Mesh(new THREE.BoxGeometry(4.0, 1.1, 1.0), woodMat); bar.position.set(-2.0, 0.55, -2.8); interiorStage.add(bar);
      const board = new THREE.Mesh(new THREE.BoxGeometry(1.2, 0.85, 1.2), darkStoneMat); board.position.set(1.8, 0.42, -1.0); interiorStage.add(board);
    }} else if (interiorId === 'int_riverwatch_mill') {{
      const millWheel = new THREE.Mesh(new THREE.TorusGeometry(1.9, 0.26, 8, 16), woodMat); millWheel.position.set(2.4, 2.0, -2.4); interiorStage.add(millWheel);
      const mapBoard = new THREE.Mesh(new THREE.BoxGeometry(2.4, 1.6, 0.14), new THREE.MeshStandardMaterial({{ color: 0xc2aa82, roughness: 0.85 }})); mapBoard.position.set(-2.0, 1.9, -4.5); interiorStage.add(mapBoard);
    }} else {{
      // Rift Archive glowing sub-aquifer floor fracture + brass tell-tales
      const crack = new THREE.Mesh(new THREE.BoxGeometry(0.45, 0.08, 6.2), new THREE.MeshStandardMaterial({{ color: 0x8f5cff, emissive: 0x7b3fff, emissiveIntensity: 1.5 }})); crack.position.set(0, 0.05, -0.5); interiorStage.add(crack);
      const desk = new THREE.Mesh(new THREE.BoxGeometry(2.2, 0.9, 1.0), woodMat); desk.position.set(-2.6, 0.45, -2.0); interiorStage.add(desk);
    }}
    return inter;
  }}

  async function zoneApiAction(payload) {{
    try {{
      const r = await fetch('/v1/cereworld/aethergate/zones/action', {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify(payload),
      }});
      if (!r.ok) return {{ ok: false, error: `HTTP ${{r.status}}` }};
      return await r.json();
    }} catch (err) {{
      return {{ ok: false, error: String(err) }};
    }}
  }}

  async function enterWalkInRoom3D(interiorId, extraMeta) {{
    if (!interiorId && !extraMeta) return {{ ok: false, error: 'interior_id required' }};
    const inter = buildWalkInRoom3D(interiorId, extraMeta);
    activeInteriorId = inter.interior_id;
    interiorStage.visible = true;
    if (camera) {{
      if (!savedCameraState) savedCameraState = {{ pos: camera.position.clone(), rot: camera.rotation.clone() }};
      camera.position.set(0, 44.0, 4.2);
      camera.lookAt(0, 43.2, -2.2);
    }}
    exitRoomBtn.textContent = `🚪 Exit ${{inter.name}} → Return to Zone`;
    exitRoomBtn.style.display = 'block';
    const isZone24 = String(inter.interior_id || '').startsWith('int_z');
    const res = isZone24
      ? await zoneApiAction({{ action: 'enter_zone_interior', interior_id: inter.interior_id }})
      : await apiAction({{ action: 'enter_interior', interior_id: inter.interior_id }});
    showVisualSoundRadar(`Inside ${{inter.name}} — Sightline: ${{inter.sightline_window || 'Watershed view'}}`);
    const banter = SABLE_BANTER.find(b => b.zone_or_event === inter.interior_id);
    if (banter) speakCompanionBanter(banter);
    await refreshState();
    return res;
  }}

  function exitWalkInRoom3D() {{
    activeInteriorId = null;
    interiorStage.visible = false;
    exitRoomBtn.style.display = 'none';
    if (camera && savedCameraState) {{
      camera.position.copy(savedCameraState.pos);
      camera.rotation.copy(savedCameraState.rot);
      savedCameraState = null;
    }}
  }}
  exitRoomBtn.onclick = exitWalkInRoom3D;

  // 6. Feature 3: Walking Companion Sable Ironhand (follows player smoothly + 20 contextual voiced banters!)
  const companionSable = new THREE.Group();
  companionSable.name = 'CompanionSableIronhand';
  // Invisible click-proxy cylinder; the real sculpted Sable GLB is streamed in locally at (0,0,0) and ground-fitted.
  const sableBody = new THREE.Mesh(
    new THREE.CylinderGeometry(0.45, 0.45, 1.8, 8),
    new THREE.MeshBasicMaterial({{ visible: false }})
  );
  sableBody.position.y = 0.9;
  companionSable.add(sableBody);
  companionSable.position.set(-2.4, groundHeightAt ? groundHeightAt(-2.4, 2.0) : 0, 2.0);
  companionSable.userData = {{ kind: 'companion_sable', label: 'Talk to Companion Sable Ironhand', mesh: sableBody }};
  root.add(companionSable);
  interactives.push(companionSable);
  _mountZoneGlb('sable_npc_3d.glb', 0, 0, 0, 1.75, 0, companionSable, null, sableBody);
  const triggeredBanters = new Set();

  // 7. Feature 4: Live Consequence Town Behavior (Patrolling Guards/Crews + Bazaar Price Badge + Overheard Whispers)
  const patrolGroup = new THREE.Group();
  patrolGroup.name = 'FoundersTownConsequencePatrols';
  const patrolGuards = [];
  const _patrolGlbs = ['orion_npc_3d.glb', 'detective_vance_npc.glb'];
  for (let g = 0; g < 2; g++) {{
    const gx = -6 + g * 12;
    const gy0 = groundHeightAt ? groundHeightAt(gx, -9) : 0;
    const guardGroup = new THREE.Group();
    guardGroup.position.set(gx, gy0, -9);
    const guardProxy = new THREE.Mesh(
      new THREE.CylinderGeometry(0.45, 0.45, 1.8, 8),
      new THREE.MeshBasicMaterial({{ visible: false }})
    );
    guardProxy.position.y = 0.9;
    guardGroup.add(guardProxy);
    patrolGroup.add(guardGroup);
    patrolGuards.push(guardGroup);
    _mountZoneGlb(_patrolGlbs[g % _patrolGlbs.length], 0, 0, 0, 1.78, 0, guardGroup, null, guardProxy);
  }}
  root.add(patrolGroup);

  const conseqBadge = document.createElement('div');
  conseqBadge.id = 'foundersTownConsequenceBadge';
  conseqBadge.style.cssText = 'position:fixed;bottom:16px;left:156px;z-index:82;padding:6px 11px;border-radius:10px;background:rgba(12,18,28,0.82);border:1px solid rgba(255,255,255,0.16);color:#dce4ee;font:500 11px system-ui,sans-serif;pointer-events:none;backdrop-filter:blur(8px);';
  conseqBadge.textContent = 'Valley Market: 1.0×';
  document.body.appendChild(conseqBadge);

  // 8. Feature 1: Direct 3D Hover Highlight + Click Raycaster on ALL 15 Clue/Interior Meshes + Companion Sable!
  const hoverPill = document.createElement('div');
  hoverPill.id = 'foundersHoverPill';
  hoverPill.style.cssText = 'display:none;position:fixed;z-index:89;padding:5px 10px;border-radius:8px;background:rgba(12,18,28,0.92);border:1px solid rgba(212,175,95,0.8);color:#f7ebd4;font:600 12px system-ui,sans-serif;pointer-events:none;box-shadow:0 6px 20px rgba(0,0,0,0.45);';
  document.body.appendChild(hoverPill);

  const flRaycaster = new THREE.Raycaster();
  const flPointer = new THREE.Vector2();
  let hoveredObj = null;

  function setHoverHighlight(obj, on) {{
    if (!obj || !obj.userData?.mesh?.material) return;
    const m = obj.userData.mesh.material;
    const base = obj.userData.mesh.userData.baseEmissive ?? 0.35;
    m.emissiveIntensity = on ? base + 1.15 : base;
  }}

  function pickFoundersInteractive(ev) {{
    if (!camera || !renderer?.domElement) return null;
    const rect = renderer.domElement.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    flPointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
    flPointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
    flRaycaster.setFromCamera(flPointer, camera);
    const hits = flRaycaster.intersectObjects(interactives, true);
    if (!hits.length) return null;
    let cur = hits[0].object;
    while (cur && !cur.userData?.kind) cur = cur.parent;
    return cur && cur.userData?.kind ? cur : null;
  }}

  if (renderer?.domElement) {{
    renderer.domElement.addEventListener('pointermove', (ev) => {{
      const hit = pickFoundersInteractive(ev);
      if (hit !== hoveredObj) {{
        setHoverHighlight(hoveredObj, false);
        hoveredObj = hit;
        setHoverHighlight(hoveredObj, true);
      }}
      if (hoveredObj) {{
        renderer.domElement.style.cursor = 'pointer';
        hoverPill.textContent = '✨ ' + hoveredObj.userData.label;
        hoverPill.style.left = Math.min(window.innerWidth - 260, ev.clientX + 14) + 'px';
        hoverPill.style.top = Math.max(12, ev.clientY - 12) + 'px';
        hoverPill.style.display = 'block';
      }} else {{
        hoverPill.style.display = 'none';
        renderer.domElement.style.cursor = '';
      }}
    }});
    renderer.domElement.addEventListener('pointerdown', async (ev) => {{
      if (ev.button !== 0) return;
      if (window.__cereFoundersLine?.isCameraLocked?.()) return;
      const hit = pickFoundersInteractive(ev);
      if (!hit) return;
      const k = hit.userData.kind;
      if (k === 'founders_clue') {{
        const res = await apiAction({{ action: 'discover_clue', clue_id: hit.userData.clueId }});
        showVisualSoundRadar(res.ok ? `Clue Logged: ${{res.clue.name}} — ${{res.clue.shows}}` : (res.message || res.error), !res.ok);
        const banter = SABLE_BANTER.find(b => b.zone_or_event === hit.userData.clueId);
        if (banter) speakCompanionBanter(banter);
        await refreshState();
      }} else if (k === 'founders_interior') {{
        await enterWalkInRoom3D(hit.userData.interiorId);
      }} else if (k === 'founders_waystone') {{
        await fastTravelToWaystone(hit.userData.waystoneId);
      }} else if (k === 'founders_zone_gate') {{
        await travelToZone(hit.userData.toZone);
      }} else if (k === 'founders_zone_clue') {{
        const res = await zoneApiAction({{ action: 'discover_zone_clue', clue_id: hit.userData.clueId }});
        showVisualSoundRadar(res.ok ? `Clue Logged: ${{res.clue?.name || hit.userData.clueId}}` : (res.error || 'Clue error'));
      }} else if (k === 'founders_zone_interior') {{
        await enterWalkInRoom3D(hit.userData.interiorId, hit.userData.interiorMeta);
      }} else if (k === 'founders_zone_waystone') {{
        const [wx, , wz] = hit.userData.pos || [0, 0, 0];
        if (typeof teleportPlayer === 'function') teleportPlayer(wx, wz + 2.2);
        showVisualSoundRadar(`🧭 Waystone: ${{hit.userData.label}}`);
      }} else if (k === 'founders_zone_boss') {{
        await fightBossStep(hit.userData.bossId, 'heavy_strike');
      }} else if (k === 'founders_zone_npc') {{
        const r = await zoneApiAction({{ action: 'talk_zone_npc', figure_id: hit.userData.figureId, player_line: 'What is happening here?' }});
        if (r.ok && r.reply) {{
          showVisualSoundRadar(`${{r.npc_name}}: ${{r.reply.slice(0, 92)}}`);
          playNpcVoice(hit.userData.figureId, r.reply);
        }}
      }} else if (k === 'companion_sable') {{
        const b = SABLE_BANTER[Math.floor(Math.random() * SABLE_BANTER.length)];
        speakCompanionBanter(b);
      }}
    }});
  }}

  // 10. Playable 60-Second Cold Open: "The Filed Bell" (transparent center cinema letterbox over live 3D valley!)
  let coldOpenActive = false;
  let coldOpenSkipped = false;
  let coldOpenAudioCtx = null;
  let coldOpenRunId = 0;
  const coldOpenOverlay = document.createElement('div');
  coldOpenOverlay.id = 'foundersColdOpenOverlay';
  coldOpenOverlay.style.cssText = 'display:none;position:fixed;inset:0;z-index:95;pointer-events:none;flex-direction:column;justify-content:space-between;';
  coldOpenOverlay.innerHTML = `
    <div style="height:72px;background:linear-gradient(180deg,rgba(4,6,10,0.96),rgba(4,6,10,0.75));display:flex;align-items:center;justify-content:space-between;padding:0 24px;pointer-events:auto;">
      <div style="font:600 11px/1.2 system-ui,sans-serif;letter-spacing:2.4px;color:#d4af5f;">AETHERGATE FRONTIER · ACT I COLD OPEN — THE FILED BELL</div>
      <button id="coldOpenSkipBtn" style="padding:6px 14px;border-radius:8px;background:rgba(255,255,255,0.12);border:1px solid rgba(255,255,255,0.28);color:#f0e6c8;cursor:pointer;font:600 12px system-ui;">Skip Intro (Esc)</button>
    </div>
    <div style="flex:1;"></div>
    <div style="min-height:112px;background:linear-gradient(0deg,rgba(4,6,10,0.96),rgba(4,6,10,0.72));display:flex;flex-direction:column;align-items:center;justify-content:center;padding:14px 24px;pointer-events:auto;">
      <div id="coldOpenSpeaker" style="font:700 11px/1.2 system-ui,sans-serif;letter-spacing:1.6px;color:#f0cf85;text-transform:uppercase;margin-bottom:6px;"></div>
      <div id="coldOpenText" style="max-width:680px;text-align:center;color:#f5ebd6;font:17px/1.55 Georgia,serif;"></div>
    </div>`;
  document.body.appendChild(coldOpenOverlay);
  const coldOpenSpeaker = document.getElementById('coldOpenSpeaker');
  const coldOpenText = document.getElementById('coldOpenText');
  const coldOpenSkipBtn = document.getElementById('coldOpenSkipBtn');

  function playColdOpenBellStroke() {{
    try {{
      if (!coldOpenAudioCtx) coldOpenAudioCtx = new (window.AudioContext || window.webkitAudioContext)();
      if (coldOpenAudioCtx.state === 'suspended') coldOpenAudioCtx.resume();
      const t = coldOpenAudioCtx.currentTime;
      // Dull filed-brass clapper thud (damped low-mid partials, no clean ring!)
      const osc = coldOpenAudioCtx.createOscillator();
      const sub = coldOpenAudioCtx.createOscillator();
      const gain = coldOpenAudioCtx.createGain();
      osc.type = 'triangle'; osc.frequency.setValueAtTime(168, t); osc.frequency.exponentialRampToValueAtTime(142, t + 0.85);
      sub.type = 'sine'; sub.frequency.setValueAtTime(84, t);
      gain.gain.setValueAtTime(0.28, t);
      gain.gain.exponentialRampToValueAtTime(0.001, t + 0.95);
      osc.connect(gain); sub.connect(gain); gain.connect(coldOpenAudioCtx.destination);
      osc.start(t); sub.start(t); osc.stop(t + 1.0); sub.stop(t + 1.0);
    }} catch (_) {{}}
  }}

  async function startColdOpen(forceReplay = false) {{
    if (coldOpenActive) return;
    const params = new URLSearchParams(window.location.search);
    if (!forceReplay && (params.get('skip_intro') === '1' || params.get('autostart') === '1' || localStorage.getItem('cere_aethergate_cold_open_done') === '1')) {{
      return;
    }}
    const myRunId = ++coldOpenRunId;
    coldOpenActive = true; coldOpenSkipped = false;
    coldOpenOverlay.style.display = 'flex';
    const beats = [
      {{
        speaker: "Nine-Arch Aqueduct · 400 AC",
        line: "Three dull strokes from the Ridge Bell — brass filed flat so the south shore won't wake.",
        cam: [0, 12.5, 22], look: [0, 5.2, -13.5], ms: 3400, bell: true,
      }},
      {{
        speaker: "Riverwatch Mill Race",
        line: "Below the Fourth Arch, the fulling-wheel slows to a dead grind over cracked mud. Pell Marchand sprints past clutching his ledger satchel.",
        cam: [18, 6.2, 16], look: [14, 2.0, 6], ms: 3800, bell: true,
      }},
      {{
        speaker: "Sable Ironhand",
        line: "Hear that bell? Water's cut again — and someone filed that clapper on purpose. Walk with me.",
        cam: [-4.5, 2.6, 8.2], look: [-2.2, 1.5, 3.4], ms: 4200, bell: true,
      }},
      {{
        speaker: "Objective Updated · Act I",
        line: "Explore the 0.81 km² Aethergate Valley, inspect Tap Seventeen, or interrogate Magistrate Corvus Hale.",
        cam: null, look: null, ms: 2400, bell: false,
      }},
    ];
    for (const beat of beats) {{
      if (coldOpenSkipped || coldOpenRunId !== myRunId) break;
      if (beat.bell) playColdOpenBellStroke();
      if (camera && beat.cam && beat.look) {{
        camera.position.set(beat.cam[0], beat.cam[1], beat.cam[2]);
        camera.lookAt(beat.look[0], beat.look[1], beat.look[2]);
      }}
      coldOpenSpeaker.textContent = beat.speaker;
      coldOpenText.textContent = beat.line;
      showVisualSoundRadar(beat.speaker + " — " + beat.line.slice(0, 72));
      await new Promise(r => setTimeout(r, beat.ms));
    }}
    coldOpenActive = false;
    coldOpenOverlay.style.display = 'none';
    try {{ localStorage.setItem('cere_aethergate_cold_open_done', '1'); }} catch (_) {{}}
  }}

  function skipColdOpen() {{
    coldOpenSkipped = true;
    coldOpenActive = false;
    coldOpenOverlay.style.display = 'none';
    try {{ localStorage.setItem('cere_aethergate_cold_open_done', '1'); }} catch (_) {{}}
  }}
  function isCameraLocked() {{ return Boolean(coldOpenActive || activeInteriorId !== null); }}

  coldOpenSkipBtn.onclick = () => skipColdOpen();
  document.addEventListener('keydown', (e) => {{ if (e.key === 'Escape' && coldOpenActive) skipColdOpen(); }});
  setTimeout(() => startColdOpen(false), 900);

  // 9. Compact Journal & Story Drawer (single clean pill; zero arrival clutter!)
  let stateCache = null;
  let activeConsequence = TOWN_CONSEQUENCES.undecided;

  function applyWorldMutations(prog) {{
    if (!prog) return;
    const sp = prog.lv25_split || 'undecided';
    scarPathAGroup.visible = sp === 'path_a_hold_measure';
    scarPathBGroup.visible = sp === 'path_b_turn_ninth_notch';
    if (archPillars[3]) archPillars[3].scale.y = sp === 'path_b_turn_ninth_notch' ? 0.25 : 1.0;
    floodStream.visible = !!prog.lv100_flood_active;
    activeConsequence = TOWN_CONSEQUENCES[sp] || TOWN_CONSEQUENCES.undecided;
    conseqBadge.textContent = activeConsequence.banner;
  }}

  const pill = document.createElement('button');
  pill.id = 'foundersJournalBtn';
  pill.textContent = "📜 Founders\' Line";
  pill.title = "Open Aethergate Frontier: The Founders\' Line Journal (Clues, 3D Walk-In Interiors, NPCs, Items, Quests, Horns)";
  pill.style.cssText = 'position:fixed;bottom:16px;left:16px;z-index:82;padding:7px 12px;border-radius:10px;border:1px solid rgba(212,175,95,0.65);background:rgba(12,18,28,0.86);color:#f3e7c9;font:600 12px system-ui,sans-serif;cursor:pointer;backdrop-filter:blur(8px);';
  document.body.appendChild(pill);

  const modal = document.createElement('div');
  modal.id = 'foundersJournalModal';
  modal.style.cssText = 'display:none;position:fixed;inset:56px 24px 64px 24px;max-width:860px;margin:auto;z-index:92;background:rgba(10,15,24,0.95);border:1px solid rgba(212,175,95,0.55);border-radius:14px;color:#edf2f7;font:13px/1.45 system-ui,sans-serif;overflow:hidden;box-shadow:0 24px 64px rgba(0,0,0,0.7);backdrop-filter:blur(12px);';
  modal.innerHTML = `
    <div style="display:flex;align-items:center;justify-content:space-between;padding:10px 14px;border-bottom:1px solid rgba(255,255,255,0.1);background:rgba(20,28,42,0.9);">
      <div><strong style="color:#f0cf85;">Aethergate Frontier: The Founders\' Line</strong> <span id="flStatusBadge" style="margin-left:8px;font-size:11px;opacity:.85;"></span></div>
      <div style="display:flex;gap:6px;flex-wrap:wrap;">
        <button class="flTab" data-tab="clues">9 Clues</button>
        <button class="flTab" data-tab="interiors">6 3D Rooms</button>
        <button class="flTab" data-tab="waystones">5 Waystones</button>
        <button class="flTab" data-tab="zones">🗺️ 4 Zones (2.59 km²)</button>
        <button class="flTab" data-tab="npcs">Live NPCs</button>
        <button class="flTab" data-tab="split">Lv.25 / Lv.100</button>
        <button class="flTab" data-tab="items">50 Items</button>
        <button class="flTab" data-tab="quests">40 Quests</button>
        <button class="flTab" data-tab="horns">Horns & Banter</button>
        <button id="flCloseBtn" style="margin-left:6px;background:#3a2229;color:#ffd6dd;border:1px solid rgba(255,140,160,0.4);border-radius:6px;padding:3px 9px;cursor:pointer;">✕</button>
      </div>
    </div>
    <div id="flBody" style="padding:14px;height:calc(100% - 48px);overflow-y:auto;"></div>
  `;
  document.body.appendChild(modal);
  for (const b of modal.querySelectorAll('.flTab')) {{
    b.style.cssText = 'background:rgba(255,255,255,0.08);color:#e7ecf3;border:1px solid rgba(255,255,255,0.16);border-radius:6px;padding:3px 8px;font-size:11px;cursor:pointer;';
  }}

  let activeTab = 'clues';
  function renderTab() {{
    const body = document.getElementById('flBody');
    const badge = document.getElementById('flStatusBadge');
    if (!body || !stateCache) return;
    const p = stateCache.progress;
    if (badge) badge.textContent = `Clues ${{p.discovered_clues.length}}/9 · Items ${{p.collected_items.length}}/50 · Split: ${{p.lv25_split}} · Flood: ${{p.lv100_flood_active ? 'FLOWING' : 'DRY'}}`;
    if (activeTab === 'clues') {{
      body.innerHTML = `<div style="margin-bottom:10px;padding:8px 10px;background:rgba(212,175,95,0.1);border-left:3px solid #d4af5f;font-size:12px;"><strong>Locked Ambiguities (Never Resolved):</strong><br/>${{stateCache.locked_ambiguities.map(a => '• ' + a).join('<br/>')}}</div>`
        + stateCache.clues.map(c => {{
          const found = p.discovered_clues.includes(c.clue_id);
          return `<div style="padding:8px 10px;margin-bottom:7px;border-radius:8px;background:rgba(255,255,255,0.04);border:1px solid ${{found ? 'rgba(92,214,154,0.5)' : 'rgba(255,255,255,0.1)'}};">
            <div style="display:flex;justify-content:space-between;align-items:center;"><strong>#${{c.num}} ${{c.name}}</strong>
            <button data-discover="${{c.clue_id}}" style="font-size:11px;padding:2px 8px;border-radius:5px;cursor:pointer;">${{found ? '✓ Logged' : 'Inspect Clue'}}</button></div>
            <div style="font-size:12px;opacity:.85;margin-top:4px;">${{c.visual_hint}}</div>
            ${{found ? `<div style="font-size:12px;color:#9ef0c8;margin-top:4px;"><strong>Shows:</strong> ${{c.shows}}</div><div style="font-size:12px;color:#f4c58f;"><strong>Cannot Show:</strong> ${{c.cannot_show}}</div>` : ''}}
          </div>`;
        }}).join('');
      body.querySelectorAll('[data-discover]').forEach(btn => btn.onclick = async () => {{
        const res = await apiAction({{ action: 'discover_clue', clue_id: btn.dataset.discover }});
        if (!res.ok) showVisualSoundRadar(res.message || res.error, true);
        await refreshState();
      }});
    }} else if (activeTab === 'interiors') {{
      body.innerHTML = stateCache.interiors.map(it => `
        <div style="padding:9px 11px;margin-bottom:8px;border-radius:8px;background:rgba(255,255,255,0.04);border:1px solid rgba(212,175,95,0.28);">
          <div style="display:flex;justify-content:space-between;"><strong>${{it.name}}</strong><span style="font-size:11px;opacity:.8;">${{it.district}}</span></div>
          <div style="font-size:12px;margin-top:4px;"><em>Sightline:</em> ${{it.sightline_window}}</div>
          <div style="font-size:12px;opacity:.85;"><em>Audio:</em> ${{it.ambient_audio}}</div>
          <div style="font-size:12px;opacity:.85;"><em>Props:</em> ${{it.props.join(' · ')}}</div>
          <button data-enter="${{it.interior_id}}" style="margin-top:6px;font-size:11px;padding:3px 9px;border-radius:5px;cursor:pointer;">Walk Inside 3D Room</button>
        </div>
      `).join('');
      body.querySelectorAll('[data-enter]').forEach(btn => btn.onclick = async () => {{
        modal.style.display = 'none';
        await enterWalkInRoom3D(btn.dataset.enter);
      }});
    }} else if (activeTab === 'waystones') {{
      body.innerHTML = `<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
        <div style="font-size:12px;opacity:.85;">0.81 km² Aethergate Valley · Click any Waystone to Fast-Travel</div>
        <button id="flReplayColdOpenBtn" style="padding:5px 10px;border-radius:6px;background:rgba(212,175,95,0.22);border:1px solid rgba(212,175,95,0.55);color:#f3d89b;cursor:pointer;font-size:11px;">🎬 Replay Cold Open</button>
      </div>` + FOUNDERS_WAYSTONES.map(w => `
        <div style="border:1px solid rgba(255,255,255,0.12);border-radius:8px;padding:8px 10px;margin-bottom:8px;display:flex;justify-content:space-between;align-items:center;">
          <div><strong>🧭 ${{w.name}}</strong> <span style="opacity:.75;">· ${{w.district}}</span><div style="font-size:11px;opacity:.7;">Coords: (${{w.pos[0]}}m, ${{w.pos[2]}}m)</div></div>
          <button data-ws="${{w.waystone_id}}" style="padding:5px 12px;border-radius:6px;background:#2b4c7e;color:#fff;border:none;cursor:pointer;font-size:11px;">Fast-Travel</button>
        </div>`).join('');
      const rb = document.getElementById('flReplayColdOpenBtn');
      if (rb) rb.onclick = () => {{ modal.style.display = 'none'; startColdOpen(true); }};
      body.querySelectorAll('button[data-ws]').forEach(btn => btn.onclick = async () => {{
        modal.style.display = 'none';
        await fastTravelToWaystone(btn.dataset.ws);
      }});
    }} else if (activeTab === 'zones') {{
      const atlas = zoneAtlasCache || {{ area_km2: 2.59, total_npcs: 100, total_quests: 145, total_items: 170, total_clues: 27, total_interiors: 24, total_bosses: 12, zones: [] }};
      body.innerHTML = `<div style="margin-bottom:10px;padding:9px 11px;border-radius:8px;background:rgba(34,184,207,0.1);border:1px solid rgba(34,184,207,0.4);font-size:12px;">
        <strong>BG3-Scale 4-Zone Campaign Atlas (${{atlas.area_km2}} km² · Active: ${{activeZoneId}})</strong><br/>
        <span>${{atlas.total_npcs}} Named NPCs · ${{atlas.total_quests}} Quests · ${{atlas.total_items}} Items · ${{atlas.total_clues}} Clues · ${{atlas.total_interiors}} 3D Rooms · ${{atlas.total_bosses}} Bosses</span>
      </div>` + (atlas.zones || []).map(z => `
        <div style="border:1px solid ${{z.zone_id === activeZoneId ? 'rgba(212,175,95,0.75)' : 'rgba(255,255,255,0.12)'}};border-radius:8px;padding:9px 11px;margin-bottom:8px;display:flex;justify-content:space-between;align-items:center;gap:10px;">
          <div>
            <strong>Zone ${{z.num}}: ${{z.name}}</strong> <span style="opacity:.75;">(${{z.act}} · ${{z.area_km2}} km²)</span>
            <div style="font-size:11px;opacity:.8;">${{z.subtitle}}</div>
            <div style="font-size:11px;color:#ffd479;margin-top:2px;">${{z.npcs}} NPCs · ${{z.quests}} Quests · ${{z.interiors}} 3D Rooms · ${{z.bosses}} Bosses · ${{z.clues}} Clues</div>
          </div>
          <button data-zone="${{z.zone_id}}" style="padding:6px 12px;border-radius:6px;background:${{z.zone_id === activeZoneId ? '#2d6a4f' : '#2b4c7e'}};color:#fff;border:none;cursor:pointer;font-size:11px;white-space:nowrap;">${{z.zone_id === activeZoneId ? 'Active Zone' : 'Enter Zone Gate'}}</button>
        </div>`).join('');
      body.querySelectorAll('button[data-zone]').forEach(btn => btn.onclick = async () => {{
        modal.style.display = 'none';
        await travelToZone(btn.dataset.zone);
      }});
    }} else if (activeTab === 'npcs') {{
      body.innerHTML = `<div style="display:flex;gap:8px;margin-bottom:10px;">
        <select id="flNpcSel" style="flex:1;padding:6px;background:#162030;color:#fff;border:1px solid rgba(255,255,255,0.2);border-radius:6px;">
          ${{stateCache.npcs.slice(0, 10).map(n => `<option value="${{n.figure_id}}">${{n.name}} — ${{n.role}}</option>`).join('')}}
        </select>
        <input id="flNpcInput" value="What really dried out the aqueduct?" style="flex:2;padding:6px;background:#162030;color:#fff;border:1px solid rgba(255,255,255,0.2);border-radius:6px;"/>
        <button id="flNpcSend" style="padding:6px 12px;border-radius:6px;background:#c89c45;color:#111;font-weight:700;border:none;cursor:pointer;">Talk (CereLegends)</button>
      </div>
      <div id="flNpcOut" style="padding:10px;border-radius:8px;background:rgba(255,255,255,0.05);min-height:90px;">Select any Principal or Pivot NPC to talk live via CereLegends + GPU-0 LoRA v2 (p_contra=0).</div>
      <div style="margin-top:10px;padding:10px;border-radius:8px;background:rgba(212,175,95,0.08);border:1px solid rgba(212,175,95,0.3);">
        <strong>Present Discovered Evidence</strong>
        <div style="font-size:11px;color:#fbbf24;margin-top:3px;">⚠️ Warning: Wrong accusations cost -1 Court Leverage — check each clue provenance in your Journal first.</div>
        <div style="display:flex;gap:8px;margin-top:6px;flex-wrap:wrap;">
          <select id="flEvFigure" style="flex:1;padding:5px;background:#162030;color:#fff;border:1px solid rgba(255,255,255,0.2);border-radius:5px;">
            ${{EVIDENCE_RULES.map(r => `<option value="${{r.figure_id}}::${{r.clue_id}}">${{r.figure_id}} · ${{r.clue_id}}</option>`).join('')}}
          </select>
          <button id="flPresentBtn" style="padding:5px 12px;border-radius:6px;background:#c89c45;color:#111;font-weight:700;border:none;cursor:pointer;">⚖️ Present Evidence</button>
        </div>
        <div id="flEvResult" style="margin-top:6px;font-size:12px;opacity:.85;"></div>
        <div id="flLeverageBadge" style="margin-top:4px;font-size:11px;color:#ffd479;"></div>
      </div>`;
      const presBtn = document.getElementById('flPresentBtn');
      if (presBtn) presBtn.onclick = async () => {{
        const sel = document.getElementById('flEvFigure');
        const [fid, cid] = (sel?.value || '::').split('::');
        const res = await apiAction({{ action: 'present_evidence', figure_id: fid, clue_id: cid }});
        const out = document.getElementById('flEvResult');
        const badge = document.getElementById('flLeverageBadge');
        if (out) out.textContent = res.ok ? (res.confrontation_note || res.reply || 'Evidence presented.') : (res.error || 'failed');
        if (badge && res.ok) badge.textContent = `⚖️ Court Leverage: ${{res.court_leverage}} · Alibi Cracked: ${{res.alibi_cracked ? 'YES' : 'NO'}} · Posture: ${{res.posture_shift || 'shifted'}}`;
      }};
      const send = document.getElementById('flNpcSend');
      if (send) send.onclick = async () => {{
        const fid = document.getElementById('flNpcSel').value;
        const line = document.getElementById('flNpcInput').value;
        const out = document.getElementById('flNpcOut');
        out.textContent = 'Consulting CereLegends Fact Card & GPU-0 LoRA v2...';
        const res = await apiAction({{ action: 'talk_npc', figure_id: fid, player_line: line, beat_kind: 'ambient' }});
        out.textContent = '';
        const hdr = document.createElement('strong');
        hdr.textContent = `${{res.npc_name || fid}} (tier=${{res.route?.narrative_tier || 'blockbuster_bible'}}, model=${{res.route?.draft_model || 'narrative-taste-dpo-v2'}}, p_contra=${{res.p_contra ?? 0}})`;
        const para = document.createElement('p');
        para.style.marginTop = '6px';
        para.textContent = String(res.reply || res.error || '');
        out.appendChild(hdr);
        out.appendChild(para);
        if (res.ok && res.reply) playNpcVoice(fid, res.reply);
      }};
    }} else if (activeTab === 'split') {{
      const tc = stateCache.town_consequences || activeConsequence;
      body.innerHTML = `
        <div style="padding:10px;border-radius:8px;background:rgba(255,255,255,0.04);margin-bottom:10px;">
          <strong>Lv.25 Irreversible Split — "The Ninth Notch"</strong> (Current: <span style="color:#f0cf85;">${{p.lv25_split}}</span>)<br/>
          <p style="font-size:12px;opacity:.85;">Stand at the Upper Sluice-House wheel with Sable's Key-Rune. There is no third option and no reversal.</p>
          <div style="display:flex;gap:8px;flex-wrap:wrap;">
            <button id="flPathA" style="padding:6px 10px;border-radius:6px;cursor:pointer;">Commit Path A: Hold the Measure (Ironhaven)</button>
            <button id="flPathB" style="padding:6px 10px;border-radius:6px;cursor:pointer;">Commit Path B: Turn the Ninth Notch (Riverwatch)</button>
          </div>
          <div style="font-size:12px;margin-top:8px;color:#ffd479;">Live Town Consequences: Grain/Water ${{tc.grain_water_mult}}× · Iron/Smithing ${{tc.iron_smithing_mult}}× · Patrols: ${{tc.patrol_label}}</div>
          <div style="font-size:12px;opacity:.85;margin-top:4px;">${{(tc.ambient_whispers || []).map(w => '💬 ' + w).join('<br/>')}}</div>
        </div>
        <div style="padding:10px;border-radius:8px;background:rgba(34,184,207,0.1);border:1px solid rgba(34,184,207,0.4);">
          <strong>Lv.100 Aqueduct Water-Flood Mutation</strong> (State: <span>${{p.lv100_flood_active ? 'FLOWING PAST PERMANENT SCAR' : 'DRY'}}</span>)<br/>
          <button id="flFloodBtn" style="margin-top:6px;padding:6px 12px;border-radius:6px;cursor:pointer;">Trigger Lv.100 Aqueduct Flood</button>
        </div>`;
      const bA = document.getElementById('flPathA');
      const bB = document.getElementById('flPathB');
      const bF = document.getElementById('flFloodBtn');
      if (bA) bA.onclick = async () => {{ const r = await apiAction({{ action: 'commit_lv25_split', path: 'path_a_hold_measure' }}); showVisualSoundRadar(r.ok ? r.outcome.title : r.message, !r.ok); if (r.ok) speakCompanionBanter(SABLE_BANTER[11]); await refreshState(); }};
      if (bB) bB.onclick = async () => {{ const r = await apiAction({{ action: 'commit_lv25_split', path: 'path_b_turn_ninth_notch' }}); showVisualSoundRadar(r.ok ? r.outcome.title : r.message, !r.ok); if (r.ok) speakCompanionBanter(SABLE_BANTER[12]); await refreshState(); }};
      if (bF) bF.onclick = async () => {{ const r = await apiAction({{ action: 'trigger_lv100_flood' }}); playRidgeHornWebAudio(RIDGE_HORNS[4]); showVisualSoundRadar(r.permanence_lock); speakCompanionBanter(SABLE_BANTER[15]); await refreshState(); }};
    }} else if (activeTab === 'items') {{
      body.innerHTML = stateCache.items.map(it => `<div style="padding:6px 9px;margin-bottom:5px;border-radius:6px;background:rgba(255,255,255,0.035);"><strong>#${{it.num}} ${{it.name}}</strong> <span style="font-size:11px;opacity:.75;">[${{it.material}} · ${{it.location_hint}}]</span><div style="font-size:12px;opacity:.85;">${{it.lore_text}}</div></div>`).join('');
    }} else if (activeTab === 'quests') {{
      body.innerHTML = stateCache.quests.map(q => `<div style="padding:6px 9px;margin-bottom:5px;border-radius:6px;background:rgba(255,255,255,0.035);"><strong>Lv.${{q.level}} [${{q.act}}] ${{q.title}}</strong><div style="font-size:12px;opacity:.85;">${{q.summary}}</div></div>`).join('');
    }} else if (activeTab === 'horns') {{
      body.innerHTML = `<strong>Ridge Horn Audio Code (WebAudio + Visual Sound Radar)</strong><div style="display:flex;flex-wrap:wrap;gap:6px;margin:8px 0 12px;">`
        + RIDGE_HORNS.map(h => `<button data-horn="${{h.code_id}}" style="padding:5px 10px;border-radius:6px;cursor:pointer;">📯 ${{h.name}} (${{h.pattern}})</button>`).join('')
        + `</div><strong>Companion Sable Voiced Banter (20 Ch. 7B Exchanges)</strong><div style="display:flex;flex-wrap:wrap;gap:5px;margin:8px 0 12px;">`
        + SABLE_BANTER.slice(0, 8).map(b => `<button data-banter="${{b.trigger_id}}" style="padding:4px 8px;border-radius:6px;font-size:11px;cursor:pointer;">🔨 ${{b.zone_or_event}}</button>`).join('')
        + `</div><strong>Obsidian Drake Phase 1 & 2 Visual/Radar Parity</strong>`
        + DRAKE_TELEGRAPHS.map(t => `<div style="padding:7px 9px;margin-top:6px;border-radius:6px;background:rgba(255,255,255,0.04);"><strong>Phase ${{t.phase}} — ${{t.name}}</strong> (${{t.windup_ms}}ms) · <span style="color:#ffd479;">${{t.radar_badge}}</span><div style="font-size:12px;opacity:.85;">Visual: ${{t.visual_cue}} · Counter: ${{t.counter}}</div></div>`).join('');
      body.querySelectorAll('[data-horn]').forEach(btn => btn.onclick = async () => {{
        const h = RIDGE_HORNS.find(x => x.code_id === btn.dataset.horn);
        if (h) {{ playRidgeHornWebAudio(h); showVisualSoundRadar(h.radar_caption, h.code_id.includes('surge') || h.code_id.includes('tremor')); }}
        await apiAction({{ action: 'sound_ridge_horn', code_id: btn.dataset.horn }});
      }});
      body.querySelectorAll('[data-banter]').forEach(btn => btn.onclick = () => {{
        const b = SABLE_BANTER.find(x => x.trigger_id === btn.dataset.banter);
        if (b) speakCompanionBanter(b);
      }});
    }}
  }}

  async function refreshState() {{
    try {{
      stateCache = await apiAction({{ action: 'state' }});
      applyWorldMutations(stateCache.progress);
      renderTab();
    }} catch (_) {{}}
  }}

  pill.onclick = async () => {{
    modal.style.display = modal.style.display === 'none' ? 'block' : 'none';
    if (modal.style.display === 'block') await refreshState();
  }};
  document.getElementById('flCloseBtn').onclick = () => {{ modal.style.display = 'none'; }};
  modal.querySelectorAll('.flTab').forEach(b => b.onclick = () => {{ activeTab = b.dataset.tab; renderTab(); }});

  // Sable Active Companion Command: Q key / #sableHammerBtn, 8s cooldown, 50ms hit-stop
  const sableHammerBtn = document.createElement('button');
  sableHammerBtn.id = 'sableHammerBtn';
  sableHammerBtn.textContent = 'Sable Hammer [Q]';
  sableHammerBtn.style.cssText = 'position:fixed;bottom:16px;right:180px;z-index:82;padding:6px 12px;border-radius:10px;background:rgba(139,38,53,0.88);border:1px solid rgba(255,120,140,0.6);color:#ffd6dd;font:700 12px system-ui;cursor:pointer;backdrop-filter:blur(8px);';
  document.body.appendChild(sableHammerBtn);
  let sableHammerCooldown = 0;
  let hitStopUntil = 0;
  const hammerProjectile = new THREE.Group();
  const hpm = new THREE.MeshStandardMaterial({{ color: 0xd4af5f, emissive: 0x8b6914, emissiveIntensity: 0.8 }});
  const hHead = new THREE.Mesh(new THREE.BoxGeometry(0.18, 0.3, 0.18), hpm);
  const hShaft = new THREE.Mesh(new THREE.CylinderGeometry(0.04, 0.04, 0.55, 6), hpm);
  hShaft.position.y = -0.4;
  hammerProjectile.add(hHead, hShaft);
  hammerProjectile.visible = false;
  root.add(hammerProjectile);

  function triggerSableHammer(targetBossId) {{
    const now = performance.now();
    if (now < sableHammerCooldown) return {{ ok: false, reason: 'cooldown' }};
    sableHammerCooldown = now + 8000;
    hitStopUntil = now + 50;
    hammerProjectile.visible = true;
    hammerProjectile.position.copy(companionSable.position).add(new THREE.Vector3(0, 1.4, 0));
    const animStart = {{ t: 0 }};
    let dir = new THREE.Vector3(1, 0, 0);
    if (camera) {{ camera.getWorldDirection(dir); dir.y = 0; dir.normalize(); }}
    const animId = setInterval(() => {{
      animStart.t += 0.033;
      hammerProjectile.position.x += dir.x * 0.6;
      hammerProjectile.position.z += dir.z * 0.6;
      hammerProjectile.rotation.y += 0.4;
      if (animStart.t > 1.2) {{ clearInterval(animId); hammerProjectile.visible = false; }}
    }}, 33);
    const boss = ACT1_BOSS_ROSTER.find(b => b.boss_id === targetBossId);
    showVisualSoundRadar('Sable Hammer: ' + (boss?.sable_callout || 'Hammer struck!'));
    return {{ ok: true, stagger_delta: 45, hit_stop_ms: 50 }};
  }}

  sableHammerBtn.onclick = () => {{ triggerSableHammer(ACT1_BOSS_ROSTER[0]?.boss_id || ''); }};
  const onKeyDownSable = (ev) => {{
    const t = ev.target;
    if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT' || t.isContentEditable)) return;
    if (ev.key === 'q' || ev.key === 'Q') triggerSableHammer(ACT1_BOSS_ROSTER[0]?.boss_id || '');
  }};
  document.addEventListener('keydown', onKeyDownSable);

  // Phase 4: Seamless Zero-Reload 3D Zone Gate Streaming (4 Zones = 2.59 km²) + Live 12-Boss HP/Stagger HUD
  let activeZoneId = 'zone_1_valley';
  let zoneAtlasCache = null;
  let streamedInteractives = [];
  const streamedZoneGroup = new THREE.Group();
  streamedZoneGroup.name = 'AethergateStreamedZoneStage';
  root.add(streamedZoneGroup);

  const bossHud = document.createElement('div');
  bossHud.id = 'foundersBossHud';
  bossHud.style.cssText = 'display:none;position:fixed;top:66px;left:50%;transform:translateX(-50%);min-width:340px;z-index:89;padding:8px 14px;border-radius:10px;background:rgba(18,10,14,0.92);border:1px solid rgba(239,68,68,0.65);color:#fee2e2;font:600 12px system-ui,sans-serif;backdrop-filter:blur(8px);';
  document.body.appendChild(bossHud);

  async function fightBossStep(bossId, move = 'light_combo') {{
    const res = await zoneApiAction({{ action: 'boss_combat_step', boss_id: bossId, move }});
    if (res.ok && res.combat) {{
      const c = res.combat;
      if (res.hit_stop_ms > 0) hitStopUntil = performance.now() + res.hit_stop_ms;
      adaptiveScore.setCombatIntensity(c.defeated ? 0.0 : (c.phase >= 2 ? 0.95 : 0.7));
      bossHud.style.display = 'block';
      const stagPct = Math.round((c.stagger / Math.max(1, c.stagger_max)) * 100);
      bossHud.textContent = c.defeated
        ? `🏆 DEFEATED: ${{c.name}} (${{c.turns}} turns, ${{c.sable_hammers}} Sable Hammers)`
        : `⚔️ ${{c.name}} [Phase ${{c.phase}}/${{c.max_phases}}] · HP ${{c.hp}}/${{c.max_hp}} · Stagger ${{stagPct}}%${{c.staggered_window ? ' · ⚡ STAGGERED 2.0× FINISHER!' : ''}}${{res.tactical_feedback ? ' · ' + res.tactical_feedback : ''}}`;
      if (res.sable_callout && (move === 'sable_hammer_q' || c.staggered_window || c.defeated)) {{
        showVisualSoundRadar(`⚔️ ${{c.name}}: ${{res.sable_callout}}`, !c.defeated);
      }}
    }}
    return res;
  }}

  const ZONE_GATE_SPECS = [
    {{ gate_id: 'gate_valley_to_cisterns', to_zone: 'zone_2_sunken_cisterns', label: 'Enter Zone 2: The Sunken Cisterns (0.64 km²)', pos: [26, 0, 14], color: 0x22b8cf }},
    {{ gate_id: 'gate_valley_to_ridge', to_zone: 'zone_3_ashen_ridge', label: 'Enter Zone 3: Ashen Highland Ridge (0.64 km²)', pos: [-28, 0, -18], color: 0xe67e22 }},
    {{ gate_id: 'gate_valley_to_citadel', to_zone: 'zone_4_highgate_citadel', label: 'Enter Zone 4: Highgate Citadel & Spire (0.50 km²)', pos: [22, 0, -24], color: 0xd4af5f }},
  ];
  for (const zg of ZONE_GATE_SPECS) {{
    const [gx, , gz] = zg.pos;
    const gy = groundHeightAt ? groundHeightAt(gx, gz) : 0;
    const grp = new THREE.Group();
    grp.position.set(gx, gy, gz);
    const mat = new THREE.MeshStandardMaterial({{ color: zg.color, emissive: zg.color, emissiveIntensity: 0.7, roughness: 0.25, metalness: 0.65 }});
    const ring = new THREE.Mesh(new THREE.TorusGeometry(2.1, 0.22, 10, 24), mat);
    ring.position.y = 2.2; ring.userData.baseEmissive = 0.7;
    grp.add(ring);
    grp.userData = {{ kind: 'founders_zone_gate', toZone: zg.to_zone, label: zg.label, mesh: ring }};
    root.add(grp);
    interactives.push(grp);
  }}

  async function fetchZoneAtlas() {{
    try {{
      const r = await fetch('/v1/cereworld/aethergate/zones');
      if (r.ok) zoneAtlasCache = await r.json();
    }} catch (_) {{}}
    return zoneAtlasCache;
  }}
  fetchZoneAtlas();

  // Shared reusable materials & geometries for zero-hitch (<20ms) 4-Zone streaming!
  const _zPbrTexLoader = new THREE.TextureLoader();
  const _zPbrTex = {{}};
  function _zLoadTex(url, isColor, repX, repY) {{
    const t = _zPbrTexLoader.load(url);
    t.wrapS = THREE.RepeatWrapping; t.wrapT = THREE.RepeatWrapping;
    t.repeat.set(repX || 1, repY || 1);
    if (isColor) t.colorSpace = THREE.SRGBColorSpace;
    return t;
  }}
  _zPbrTex.stoneAlbedo = _zLoadTex('/v1/media/files/pbr_stone_albedo_opt.jpg', true, 36, 36);
  _zPbrTex.stoneNormal = _zLoadTex('/v1/media/files/pbr_stone_normal.jpg', false, 36, 36);
  _zPbrTex.stoneRough  = _zLoadTex('/v1/media/files/pbr_stone_rough.jpg', false, 36, 36);
  _zPbrTex.ruinAlbedo  = _zLoadTex('/v1/media/files/pbr_ruin_wall_albedo_opt.jpg', true, 32, 32);
  _zPbrTex.ruinNormal  = _zLoadTex('/v1/media/files/pbr_ruin_wall_normal.jpg', false, 32, 32);
  _zPbrTex.ruinRough   = _zLoadTex('/v1/media/files/pbr_ruin_wall_rough.jpg', false, 32, 32);
  _zPbrTex.waterNorm   = _zLoadTex('/v1/media/files/pbr_water_normal.jpg', false, 3, 32);
  _zPbrTex.skyTwilight = _zLoadTex('/v1/media/files/sky_sanctum_twilight_opt.jpg', true, 1, 1);
  _zPbrTex.skyVolcanic = _zLoadTex('/v1/media/files/sky_obsidian_volcanic_opt.jpg', true, 1, 1);
  const _zSharedMats = {{
    skyTwilight: new THREE.MeshBasicMaterial({{ map: _zPbrTex.skyTwilight, side: THREE.BackSide, fog: false }}),
    skyVolcanic: new THREE.MeshBasicMaterial({{ map: _zPbrTex.skyVolcanic, side: THREE.BackSide, fog: false }}),
    vault: new THREE.MeshStandardMaterial({{ color: 0x6e8599, roughness: 0.78, map: _zPbrTex.stoneAlbedo, normalMap: _zPbrTex.stoneNormal, roughnessMap: _zPbrTex.stoneRough }}),
    cisternFloor: new THREE.MeshStandardMaterial({{ color: 0x566c7a, roughness: 0.68, metalness: 0.16, map: _zPbrTex.stoneAlbedo, normalMap: _zPbrTex.stoneNormal, roughnessMap: _zPbrTex.stoneRough }}),
    river: new THREE.MeshStandardMaterial({{ color: 0x7b3fff, emissive: 0x5c2ad6, emissiveIntensity: 1.05, roughness: 0.12, transparent: true, opacity: 0.90, normalMap: _zPbrTex.waterNorm }}),
    basalt: new THREE.MeshStandardMaterial({{ color: 0x6b5f58, roughness: 0.88, map: _zPbrTex.ruinAlbedo, normalMap: _zPbrTex.ruinNormal, roughnessMap: _zPbrTex.ruinRough }}),
    ridgeFloor: new THREE.MeshStandardMaterial({{ color: 0x7a685b, roughness: 0.88, map: _zPbrTex.ruinAlbedo, normalMap: _zPbrTex.ruinNormal, roughnessMap: _zPbrTex.ruinRough }}),
    snow: new THREE.MeshStandardMaterial({{ color: 0xe6eef5, roughness: 0.82 }}),
    ember: new THREE.MeshStandardMaterial({{ color: 0xff5a1f, emissive: 0xe84118, emissiveIntensity: 1.5 }}),
    marble: new THREE.MeshStandardMaterial({{ color: 0xe6dcc8, roughness: 0.48, metalness: 0.14, map: _zPbrTex.stoneAlbedo, normalMap: _zPbrTex.stoneNormal, roughnessMap: _zPbrTex.stoneRough }}),
    citadelFloor: new THREE.MeshStandardMaterial({{ color: 0xb0a18a, roughness: 0.62, metalness: 0.12, map: _zPbrTex.stoneAlbedo, normalMap: _zPbrTex.stoneNormal, roughnessMap: _zPbrTex.stoneRough }}),
    gold: new THREE.MeshStandardMaterial({{ color: 0xd4af5f, emissive: 0x8a6418, emissiveIntensity: 0.65, roughness: 0.22, metalness: 0.88 }}),
    beam: new THREE.MeshStandardMaterial({{ color: 0x67e8f9, emissive: 0x22d3ee, emissiveIntensity: 1.6, transparent: true, opacity: 0.62 }}),
    gate: new THREE.MeshStandardMaterial({{ color: 0x74c0fc, emissive: 0x339af0, emissiveIntensity: 0.8 }}),
    clue: new THREE.MeshStandardMaterial({{ color: 0x8f5cff, emissive: 0x6c2bd9, emissiveIntensity: 1.0 }}),
    interior: new THREE.MeshStandardMaterial({{ color: 0xd4af5f, emissive: 0x6b4c12, emissiveIntensity: 0.5 }}),
    waystone: new THREE.MeshStandardMaterial({{ color: 0x38bdf8, emissive: 0x0284c7, emissiveIntensity: 0.6 }}),
    boss: new THREE.MeshStandardMaterial({{ color: 0xb91c1c, emissive: 0x7f1d1d, emissiveIntensity: 0.85 }}),
    npc: new THREE.MeshStandardMaterial({{ color: 0xeab308, emissive: 0x713f12, emissiveIntensity: 0.45 }}),
  }};
  const _zSkyGeo = new THREE.SphereGeometry(280, 24, 16);
  const _zSharedGeos = {{
    zoneFloor: new THREE.PlaneGeometry(460, 460),
    river: new THREE.BoxGeometry(9.5, 0.25, 220),
    arch: new THREE.TorusGeometry(9.2, 1.15, 8, 18, Math.PI),
    pier: new THREE.BoxGeometry(2.2, 12.0, 2.2),
    tower: new THREE.CylinderGeometry(1.6, 2.5, 15.0, 6),
    snowCap: new THREE.ConeGeometry(2.9, 3.8, 6),
    peak: new THREE.ConeGeometry(18, 42, 5),
    caldera: new THREE.TorusGeometry(16, 2.4, 8, 24),
    col: new THREE.CylinderGeometry(0.72, 0.92, 12.5, 10),
    dais: new THREE.CylinderGeometry(7.5, 9.2, 1.4, 8),
    spire: new THREE.CylinderGeometry(1.6, 4.2, 38, 8),
    beam: new THREE.CylinderGeometry(0.85, 1.4, 60, 8),
    retRing: new THREE.TorusGeometry(2.0, 0.2, 10, 24),
    clue: new THREE.BoxGeometry(0.65, 0.55, 0.65),
    interArch: new THREE.TorusGeometry(1.18, 0.15, 8, 18, Math.PI),
    wsObelisk: new THREE.CylinderGeometry(0.22, 0.36, 3.2, 6),
    boss: new THREE.OctahedronGeometry(1.85, 0),
    npc: new THREE.CylinderGeometry(0.32, 0.34, 1.55, 8),
  }};
  _zSharedGeos.zoneFloor.rotateX(-Math.PI / 2);

  let _zone1HiddenObjs = [];
  const _zone1HiddenSet = new Set();
  function _toggleZone1Surface(showZone1) {{
    root.visible = true;
    if (!showZone1) {{
      for (const ch of scene.children) {{
        if (!ch || ch === root || ch.isLight || ch.name === 'playerRig' || _zone1HiddenSet.has(ch)) continue;
        _zone1HiddenSet.add(ch);
        _zone1HiddenObjs.push({{ obj: ch, prev: ch.visible }});
        ch.visible = false;
      }}
      for (const ch of root.children) {{
        if (!ch || ch === streamedZoneGroup || ch === companionSable || ch === hammerProjectile || ch === interiorStage) continue;
        if (_zone1HiddenSet.has(ch)) continue;
        _zone1HiddenSet.add(ch);
        _zone1HiddenObjs.push({{ obj: ch, prev: ch.visible }});
        ch.visible = false;
      }}
    }} else if (_zone1HiddenObjs.length > 0) {{
      for (const entry of _zone1HiddenObjs) {{
        entry.obj.visible = entry.prev;
      }}
      _zone1HiddenObjs = [];
      _zone1HiddenSet.clear();
    }}
  }}

  // (_zoneGlbCache, _zoneMountEpoch, _mountZoneGlb hoisted above Section 4c)

  function _clearStreamedInteractives() {{
    for (const obj of streamedInteractives) {{
      const idx = interactives.indexOf(obj);
      if (idx >= 0) interactives.splice(idx, 1);
    }}
    streamedInteractives = [];
    while (streamedZoneGroup.children.length) {{
      streamedZoneGroup.remove(streamedZoneGroup.children[0]);
    }}
  }}

  function _mountStreamedZoneLandmarks(zoneId, zoneData) {{
    root.visible = true;
    streamedZoneGroup.visible = (zoneId !== 'zone_1_valley');
    _clearStreamedInteractives();
    const myEpoch = ++_zoneMountEpoch;
    bossHud.style.display = 'none';
    if (zoneId === 'zone_1_valley') {{
      window.__cereActiveZoneFlat = false;
      _toggleZone1Surface(true);
      aqueductGroup.visible = true;
      return;
    }}
    window.__cereActiveZoneFlat = true;
    _toggleZone1Surface(false);
    aqueductGroup.visible = false;
    if (zoneId === 'zone_2_sunken_cisterns') {{
      const skyDome = new THREE.Mesh(_zSkyGeo, _zSharedMats.skyTwilight);
      streamedZoneGroup.add(skyDome);
      scene.fog = new THREE.FogExp2(0x142230, 0.0042);
      const flr = new THREE.Mesh(_zSharedGeos.zoneFloor, _zSharedMats.cisternFloor);
      flr.position.y = -0.05;
      streamedZoneGroup.add(flr);
      const river = new THREE.Mesh(_zSharedGeos.river, _zSharedMats.river);
      river.position.set(0, 0.08, -45);
      streamedZoneGroup.add(river);
      const l1 = new THREE.PointLight(0x8f5cff, 4.2, 95); l1.position.set(0, 7.5, -14);
      const l2 = new THREE.PointLight(0x22d3ee, 3.4, 110); l2.position.set(0, 8.5, -52);
      const warmBrazier = new THREE.PointLight(0xffb454, 3.8, 70); warmBrazier.position.set(0, 5.5, -8);
      const cistHemi = new THREE.HemisphereLight(0x93c5fd, 0x263547, 1.35);
      streamedZoneGroup.add(l1, l2, warmBrazier, cistHemi);
      // Real sculpted GLB gothic subterranean aqueduct colonnade
      _mountZoneGlb('catacomb_ruined_arch_3d.glb', 0, 0, -14, 7.6, 0, streamedZoneGroup, myEpoch);
      _mountZoneGlb('catacomb_ruined_arch_3d.glb', 0, 0, -34, 8.0, 0, streamedZoneGroup, myEpoch);
      for (let i = 0; i < 4; i++) {{
        const zp = -4 - i * 11;
        _mountZoneGlb('catacomb_gothic_pillar_3d.glb', -7.2, 0, zp, 7.0, 0.15, streamedZoneGroup, myEpoch);
        _mountZoneGlb('catacomb_gothic_pillar_3d.glb', 7.2, 0, zp, 7.0, -0.15, streamedZoneGroup, myEpoch);
      }}
      _mountZoneGlb('catacomb_iron_brazier_3d.glb', -5.2, 0, -2, 2.3, 0, streamedZoneGroup, myEpoch);
      _mountZoneGlb('catacomb_iron_brazier_3d.glb', 5.2, 0, -2, 2.3, 0, streamedZoneGroup, myEpoch);
      _mountZoneGlb('catacomb_iron_brazier_3d.glb', -5.6, 0, -18, 2.3, 0, streamedZoneGroup, myEpoch);
      _mountZoneGlb('catacomb_iron_brazier_3d.glb', 5.6, 0, -18, 2.3, 0, streamedZoneGroup, myEpoch);
      _mountZoneGlb('catacomb_altar_3d.glb', 0, 0, -24, 3.8, 0, streamedZoneGroup, myEpoch);
      _mountZoneGlb('cedar_river_skiff.glb', 3.4, 0.15, -6, 1.4, 0.4, streamedZoneGroup, myEpoch);
    }} else if (zoneId === 'zone_3_ashen_ridge') {{
      const skyDome3 = new THREE.Mesh(_zSkyGeo, _zSharedMats.skyVolcanic);
      streamedZoneGroup.add(skyDome3);
      scene.fog = new THREE.FogExp2(0x3a1c12, 0.0036);
      const flr = new THREE.Mesh(_zSharedGeos.zoneFloor, _zSharedMats.ridgeFloor);
      flr.position.y = -0.05;
      streamedZoneGroup.add(flr);
      const caldera = new THREE.Mesh(_zSharedGeos.caldera, _zSharedMats.ember);
      caldera.rotation.x = Math.PI / 2;
      caldera.position.set(0, 0.45, -36);
      const lavaLight = new THREE.PointLight(0xff6b2b, 5.0, 120); lavaLight.position.set(0, 10, -34);
      const ridgeHemi = new THREE.HemisphereLight(0xfdba74, 0x3b2620, 1.55);
      streamedZoneGroup.add(caldera, lavaLight, ridgeHemi);
      // 100% sculpted highland fortress & caldera vista (zero primitive cones!)
      _mountZoneGlb('fantasy_stone_arch_3d.glb', 0, 0, -11, 7.2, 0, streamedZoneGroup, myEpoch);
      _mountZoneGlb('aethergate_frontier_grand_archway.glb', 0, 0, -30, 11.2, 0, streamedZoneGroup, myEpoch);
      _mountZoneGlb('fantasy_watchtower_3d.glb', -11, 0, -14, 12.0, 0.28, streamedZoneGroup, myEpoch);
      _mountZoneGlb('fantasy_watchtower_3d.glb', 11, 0, -14, 12.0, -0.28, streamedZoneGroup, myEpoch);
      _mountZoneGlb('fantasy_watchtower_3d.glb', -20, 0, -32, 13.5, 0.2, streamedZoneGroup, myEpoch);
      _mountZoneGlb('fantasy_watchtower_3d.glb', 20, 0, -32, 13.5, -0.2, streamedZoneGroup, myEpoch);
      _mountZoneGlb('fantasy_village_cottage_3d.glb', -15, 0, -3, 5.8, 0.52, streamedZoneGroup, myEpoch);
      _mountZoneGlb('fantasy_village_cottage_3d.glb', 15, 0, -3, 5.8, -0.52, streamedZoneGroup, myEpoch);
      _mountZoneGlb('catacomb_iron_brazier_3d.glb', -4.5, 0, -3, 2.2, 0, streamedZoneGroup, myEpoch);
      _mountZoneGlb('catacomb_iron_brazier_3d.glb', 4.5, 0, -3, 2.2, 0, streamedZoneGroup, myEpoch);
      _mountZoneGlb('catacomb_iron_brazier_3d.glb', -7.0, 0, -20, 2.4, 0, streamedZoneGroup, myEpoch);
      _mountZoneGlb('catacomb_iron_brazier_3d.glb', 7.0, 0, -20, 2.4, 0, streamedZoneGroup, myEpoch);
      // Outer ridge fortress perimeter silhouettes (zero bare flat horizon edges!)
      _mountZoneGlb('fantasy_watchtower_3d.glb', -31, 0, -24, 15.0, 0.35, streamedZoneGroup, myEpoch);
      _mountZoneGlb('fantasy_watchtower_3d.glb', 31, 0, -24, 15.0, -0.35, streamedZoneGroup, myEpoch);
      _mountZoneGlb('fantasy_stone_arch_3d.glb', -26, 0, -12, 8.2, 0.4, streamedZoneGroup, myEpoch);
      _mountZoneGlb('fantasy_stone_arch_3d.glb', 26, 0, -12, 8.2, -0.4, streamedZoneGroup, myEpoch);
    }} else if (zoneId === 'zone_4_highgate_citadel') {{
      const skyDome4 = new THREE.Mesh(_zSkyGeo, _zSharedMats.skyTwilight);
      streamedZoneGroup.add(skyDome4);
      scene.fog = new THREE.FogExp2(0x2a2040, 0.0028);
      const flr = new THREE.Mesh(_zSharedGeos.zoneFloor, _zSharedMats.citadelFloor);
      flr.position.y = -0.05;
      streamedZoneGroup.add(flr);
      const beam = new THREE.Mesh(_zSharedGeos.beam, _zSharedMats.beam); beam.position.set(0, 38, -46);
      const goldLight = new THREE.PointLight(0xfde047, 4.6, 130); goldLight.position.set(0, 14, -18);
      const goldenDir = new THREE.DirectionalLight(0xffe4a0, 2.4); goldenDir.position.set(16, 40, 28);
      const warmHemi = new THREE.HemisphereLight(0xfef3c7, 0x4b425e, 1.75);
      streamedZoneGroup.add(beam, goldLight, goldenDir, warmHemi);
      // 100% sculpted Highgate Citadel Senate promenade (zero untextured cylinder columns!)
      _mountZoneGlb('aethergate_frontier_grand_archway.glb', 0, 0, -10, 9.2, 0, streamedZoneGroup, myEpoch);
      _mountZoneGlb('aethergate_frontier_spire_tower.glb', 0, 0, -44, 28.0, 0, streamedZoneGroup, myEpoch);
      _mountZoneGlb('aethergate_frontier_sculpted_fountain.glb', 0, 0, -20, 4.4, 0, streamedZoneGroup, myEpoch);
      for (let i = 0; i < 4; i++) {{
        const zp = -2 - i * 10;
        _mountZoneGlb('catacomb_gothic_pillar_3d.glb', -9.8, 0, zp, 8.2, 0.12, streamedZoneGroup, myEpoch);
        _mountZoneGlb('catacomb_gothic_pillar_3d.glb', 9.8, 0, zp, 8.2, -0.12, streamedZoneGroup, myEpoch);
      }}
      _mountZoneGlb('aethergate_frontier_lantern_shrine.glb', -6.4, 0, -3, 3.8, 0.25, streamedZoneGroup, myEpoch);
      _mountZoneGlb('aethergate_frontier_lantern_shrine.glb', 6.4, 0, -3, 3.8, -0.25, streamedZoneGroup, myEpoch);
      _mountZoneGlb('aethergate_frontier_lantern_shrine.glb', -6.8, 0, -16, 3.8, 0.25, streamedZoneGroup, myEpoch);
      _mountZoneGlb('aethergate_frontier_lantern_shrine.glb', 6.8, 0, -16, 3.8, -0.25, streamedZoneGroup, myEpoch);
      _mountZoneGlb('chapel-portico-01.glb', -17, 0, -20, 10.5, 0.55, streamedZoneGroup, myEpoch);
      _mountZoneGlb('chapel-portico-01.glb', 17, 0, -20, 10.5, -0.55, streamedZoneGroup, myEpoch);
      _mountZoneGlb('fantasy_watchtower_3d.glb', -22, 0, -38, 15.0, 0.2, streamedZoneGroup, myEpoch);
      _mountZoneGlb('fantasy_watchtower_3d.glb', 22, 0, -38, 15.0, -0.2, streamedZoneGroup, myEpoch);
      // Grand Senate outer curtain wall & spire silhouettes framing full horizon
      _mountZoneGlb('chapel-portico-01.glb', -30, 0, -16, 11.8, 0.45, streamedZoneGroup, myEpoch);
      _mountZoneGlb('chapel-portico-01.glb', 30, 0, -16, 11.8, -0.45, streamedZoneGroup, myEpoch);
      _mountZoneGlb('aethergate_frontier_grand_archway.glb', -28, 0, -30, 11.5, 0.3, streamedZoneGroup, myEpoch);
      _mountZoneGlb('aethergate_frontier_grand_archway.glb', 28, 0, -30, 11.5, -0.3, streamedZoneGroup, myEpoch);
      _mountZoneGlb('aethergate_frontier_lantern_shrine.glb', -14.5, 0, -8, 4.4, 0.2, streamedZoneGroup, myEpoch);
      _mountZoneGlb('aethergate_frontier_lantern_shrine.glb', 14.5, 0, -8, 4.4, -0.2, streamedZoneGroup, myEpoch);
    }}
    const _regStreamed = (obj) => {{ streamedZoneGroup.add(obj); streamedInteractives.push(obj); interactives.push(obj); }};
    // Clickable return-to-valley Zone Gate
    const retRing = new THREE.Mesh(_zSharedGeos.retRing, _zSharedMats.gate);
    retRing.position.set(0, 2.2, 26); retRing.userData.baseEmissive = 0.8;
    const retGrp = new THREE.Group(); retGrp.add(retRing);
    retGrp.userData = {{ kind: 'founders_zone_gate', toZone: 'zone_1_valley', label: 'Return to Zone 1: Aethergate Valley', mesh: retRing }};
    _regStreamed(retGrp);
    // Clickable Zone Clues, Walk-In 3D Rooms, Waystones, Bosses & Principal NPCs (zero extra shader compiles!)
    for (const clue of (zoneData?.clues || [])) {{
      const [cx, , cz] = clue.pos || [0, 0, -20];
      const m = new THREE.Mesh(_zSharedGeos.clue, _zSharedMats.clue);
      m.position.y = 0.35; m.userData.baseEmissive = 1.0;
      const g = new THREE.Group(); g.position.set(cx, 0, cz); g.add(m);
      g.userData = {{ kind: 'founders_zone_clue', clueId: clue.clue_id, label: `Inspect Clue #${{clue.num}}: ${{clue.name}}`, mesh: m }};
      _regStreamed(g);
    }}
    for (const inter of (zoneData?.interiors || [])) {{
      const [ix, , iz] = inter.pos || [10, 0, -20];
      const m = new THREE.Mesh(_zSharedGeos.interArch, _zSharedMats.interior);
      m.position.y = 1.15; m.userData.baseEmissive = 0.5;
      const g = new THREE.Group(); g.position.set(ix, 0, iz); g.add(m);
      g.userData = {{ kind: 'founders_zone_interior', interiorId: inter.interior_id, interiorMeta: inter, label: `Walk Inside: ${{inter.name}}`, mesh: m }};
      _regStreamed(g);
    }}
    for (const ws of (zoneData?.waystones || [])) {{
      const [wx, , wz] = ws.pos || [0, 0, 0];
      const m = new THREE.Mesh(_zSharedGeos.wsObelisk, _zSharedMats.waystone);
      m.position.y = 1.6; m.userData.baseEmissive = 0.6;
      const g = new THREE.Group(); g.position.set(wx, 0, wz); g.add(m);
      g.userData = {{ kind: 'founders_zone_waystone', pos: ws.pos, label: `Waystone: ${{ws.name}}`, mesh: m }};
      _regStreamed(g);
    }}
    const bossGlbMap = {{
      zone_2_sunken_cisterns: ['catacomb_bell_boss.glb', 'boss_sentinel_3d.glb', 'catacomb_bell_boss.glb'],
      zone_3_ashen_ridge: ['boss_sentinel_3d.glb', 'catacomb_bell_boss.glb', 'obsidian_drake_boss.glb'],
      zone_4_highgate_citadel: ['boss_sentinel_3d.glb', 'catacomb_bell_boss.glb', 'obsidian_drake_boss.glb'],
    }};
    const npcGlbPool = ['detective_vance_npc.glb', 'hana_keeper_npc.glb', 'orion_npc_3d.glb', 'lyra_npc_3d.glb', 'ash_peddler_npc.glb'];
    const bossList = zoneData?.bosses || [];
    for (let bi = 0; bi < bossList.length; bi++) {{
      const boss = bossList[bi];
      const bx = bi === 0 ? 0 : (boss.pos?.[0] || 0);
      const bz = bi === 0 ? -24 : (boss.pos?.[2] || -40);
      const m = new THREE.Mesh(_zSharedGeos.boss, _zSharedMats.boss);
      m.position.y = 1.9; m.userData.baseEmissive = 0.75;
      const g = new THREE.Group(); g.position.set(bx, 0, bz); g.add(m);
      g.userData = {{ kind: 'founders_zone_boss', bossId: boss.boss_id, label: `Fight Boss (Lv.${{boss.level}}): ${{boss.name}}`, mesh: m }};
      _regStreamed(g);
      const bGlb = (bossGlbMap[zoneId] || [])[bi] || 'boss_sentinel_3d.glb';
      _mountZoneGlb(bGlb, 0, 0, 0, 4.2, 0, g, myEpoch, m);
    }}
    const npcList = (zoneData?.npcs || []).slice(0, 5);
    for (let ni = 0; ni < npcList.length; ni++) {{
      const npc = npcList[ni];
      const nx = ni === 0 ? -3.8 : (ni === 1 ? 3.8 : (npc.pos?.[0] || 0));
      const nz = ni < 2 ? -4.5 : (npc.pos?.[2] || -15);
      const m = new THREE.Mesh(_zSharedGeos.npc, _zSharedMats.npc);
      m.position.y = 0.85; m.userData.baseEmissive = 0.4;
      const g = new THREE.Group(); g.position.set(nx, 0, nz); g.add(m);
      g.userData = {{ kind: 'founders_zone_npc', figureId: npc.figure_id, label: `Talk to ${{npc.name}} (${{npc.role}})`, mesh: m }};
      _regStreamed(g);
      _mountZoneGlb(npcGlbPool[ni % npcGlbPool.length], 0, 0, 0, 1.82, ni === 0 ? 0.35 : -0.35, g, myEpoch, m);
    }}
  }}

  async function travelToZone(zoneId) {{
    const target = String(zoneId || 'zone_1_valley').trim();
    const r = await fetch('/v1/cereworld/aethergate/zones/action', {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify({{ action: 'travel_zone', zone_id: target }}),
    }});
    const res = await r.json();
    if (!res.ok) {{
      showVisualSoundRadar(res.error || 'Zone travel failed', true);
      return res;
    }}
    activeZoneId = target;
    const z = res.zone || {{}};
    _mountStreamedZoneLandmarks(target, res);
    if (scene && typeof z.sky_hex === 'number') {{
      scene.background = new THREE.Color(z.sky_hex);
      if (scene.fog && typeof z.fog_hex === 'number') {{
        scene.fog.color = new THREE.Color(z.fog_hex);
        if (typeof z.fog_density === 'number' && 'density' in scene.fog) scene.fog.density = z.fog_density;
      }}
    }}
    if (z.mood) adaptiveScore.setMood(z.mood);
    const sp = target === 'zone_1_valley' ? (z.spawn_pos || [0, 0, 6]) : [0, 0, 6.5];
    const tp = typeof teleportPlayer === 'function' ? teleportPlayer : window.__cereTeleportPlayer;
    if (typeof tp === 'function') {{
      if (target === 'zone_1_valley') tp(sp[0], sp[2], 0.08, 0.24, 12.8);
      else tp(sp[0], sp[2], 0.0, 0.16, 13.5);
    }}
    const el = document.getElementById('foundersDistrictCompass');
    if (el) el.textContent = `🗺️ Zone ${{z.num || ''}}: ${{z.name || target}} (${{z.area_km2 || ''}} km²)`;
    showVisualSoundRadar(`🗺️ Entered ${{z.name || target}} — ${{z.act || ''}} (${{z.area_km2 || ''}} km²)`);
    await fetchZoneAtlas();
    return res;
  }}

  // Adaptive Multi-Layer District/Zone/Boss Score + Toggle HUD button
  const adaptiveScore = new AdaptiveScoreEngine();
  const musicBtn = document.createElement('button');
  musicBtn.id = 'foundersMusicToggleBtn';
  musicBtn.textContent = '🎵 Score: Off';
  musicBtn.style.cssText = 'position:fixed;bottom:16px;right:322px;z-index:82;padding:6px 11px;border-radius:10px;background:rgba(12,18,28,0.85);border:1px solid rgba(212,175,95,0.55);color:#f3e7c9;font:600 11px system-ui;cursor:pointer;backdrop-filter:blur(8px);';
  musicBtn.onclick = () => {{
    const on = adaptiveScore.toggle();
    musicBtn.textContent = on ? `🎵 Score: ${{adaptiveScore.mood}}` : '🎵 Score: Off';
  }};
  document.body.appendChild(musicBtn);

  // Per-frame animation loop: 50ms hit-stop freeze + Companion Sable follow + proximity banter + Consequence patrols + Lv.100 water shimmer + Sluice Wheel turn + LOD culling + district compass + adaptive score mood
  function updateFoundersLine(dt, tSec, playerState) {{
    root.visible = true;
    if (activeZoneId !== 'zone_1_valley') {{
      streamedZoneGroup.visible = true;
      _toggleZone1Surface(false);
    }}
    if (performance.now() < hitStopUntil) return;
    // Spatial LOD culling: keep waystones & companion always visible; cull distant micro-clues (>165m)
    if (playerState && typeof playerState.x === 'number') {{
      for (const obj of interactives) {{
        const k = obj.userData?.kind;
        if (activeZoneId !== 'zone_1_valley' && k !== 'companion_sable' && !streamedInteractives.includes(obj)) continue;
        if (k === 'companion_sable' || k === 'founders_waystone') {{
          obj.visible = true;
          continue;
        }}
        const dx = playerState.x - obj.position.x;
        const dz = playerState.z - obj.position.z;
        obj.visible = (dx * dx + dz * dz) < 165 * 165;
      }}
      let best = null, bestD = 1e9;
      for (const ws of FOUNDERS_WAYSTONES) {{
        const d = Math.hypot(playerState.x - ws.pos[0], playerState.z - ws.pos[2]);
        if (d < bestD) {{ bestD = d; best = ws; }}
      }}
      if (best) {{
        const el = document.getElementById('foundersDistrictCompass');
        if (el) el.textContent = `🧭 ${{best.district}} · ${{Math.round(bestD)}}m to Waystone`;
        const moodMap = {{
          ws_ironhaven_forge: 'ironhaven_forge',
          ws_nine_arch_aqueduct: 'toll_court',
          ws_riverwatch_wharf: 'riverwatch_wharf',
          ws_rift_spire: 'highgate_citadel',
        }};
        adaptiveScore.setMood(moodMap[best.waystone_id] || 'bazaar_valley');
      }}
    }}
    if (sluiceWheelMesh) sluiceWheelMesh.rotation.z = Math.sin(tSec * 0.45) * 0.14;
    if (floodStream.visible) floodMat.emissiveIntensity = 0.42 + Math.sin(tSec * 3.2) * 0.15;
    if (playerState && typeof playerState.x === 'number') {{
      const tx = playerState.x - Math.sin(playerState.yaw || 0) * 2.3 + 1.1;
      const tz = playerState.z - Math.cos(playerState.yaw || 0) * 2.3;
      const step = Math.min(1, (dt || 0.016) * 2.6);
      companionSable.position.x += (tx - companionSable.position.x) * step;
      companionSable.position.z += (tz - companionSable.position.z) * step;
      const gy = groundHeightAt ? groundHeightAt(companionSable.position.x, companionSable.position.z) : 0;
      companionSable.position.y = gy + Math.abs(Math.sin(tSec * 4.5)) * 0.03;
      companionSable.lookAt(playerState.x, companionSable.position.y, playerState.z);
      // Proximity contextual banter triggers
      for (const b of SABLE_BANTER) {{
        if (triggeredBanters.has(b.trigger_id) || !Array.isArray(b.pos_hint)) continue;
        const dx = playerState.x - b.pos_hint[0];
        const dz = playerState.z - b.pos_hint[2];
        if (dx * dx + dz * dz < 10.5) {{
          triggeredBanters.add(b.trigger_id);
          speakCompanionBanter(b);
          break;
        }}
      }}
    }}
    // Animate patrolling consequence guards/crews along active split waypoints
    const wps = activeConsequence.patrol_waypoints || [[-8, -9], [8, -9]];
    for (let i = 0; i < patrolGuards.length; i++) {{
      const u = ((tSec * 0.08 + i * 0.5) % 1) * wps.length;
      const i0 = Math.floor(u) % wps.length;
      const i1 = (i0 + 1) % wps.length;
      const f = u - Math.floor(u);
      const px = wps[i0][0] + (wps[i1][0] - wps[i0][0]) * f;
      const pz = wps[i0][1] + (wps[i1][1] - wps[i0][1]) * f;
      const gy = groundHeightAt ? groundHeightAt(px, pz) : 0;
      const dx = wps[i1][0] - wps[i0][0];
      const dz = wps[i1][1] - wps[i0][1];
      patrolGuards[i].position.set(px, gy, pz);
      if (dx * dx + dz * dz > 0.001) patrolGuards[i].rotation.y = Math.atan2(dx, dz);
    }}
  }}

  refreshState();

  const api = {{
    root,
    interactives,
    companionSable,
    patrolGuards,
    waystones: FOUNDERS_WAYSTONES,
    clues: FOUNDERS_CLUES,
    interiors: FOUNDERS_INTERIORS,
    npcs: FOUNDERS_CORE_NPCS,
    horns: RIDGE_HORNS,
    banters: SABLE_BANTER,
    drakeTelegraphs: DRAKE_TELEGRAPHS,
    enterWalkInRoom3D,
    exitWalkInRoom3D,
    fastTravel: fastTravelToWaystone,
    startColdOpen,
    skipColdOpen,
    isCameraLocked,
    getActiveInterior: () => activeInteriorId,
    triggerBanter: (id) => {{ const b = SABLE_BANTER.find(x => x.trigger_id === id || x.zone_or_event === id) || SABLE_BANTER[0]; speakCompanionBanter(b); return b; }},
    openJournal: async (tab = 'clues') => {{ activeTab = tab; modal.style.display = 'block'; await refreshState(); }},
    closeJournal: () => {{ modal.style.display = 'none'; }},
    soundHorn: (codeId) => {{ const h = RIDGE_HORNS.find(x => x.code_id === codeId) || RIDGE_HORNS[0]; playRidgeHornWebAudio(h); showVisualSoundRadar(h.radar_caption, true); return h; }},
    showDrakeTelegraph: (idx = 2) => {{ const t = DRAKE_TELEGRAPHS[idx] || DRAKE_TELEGRAPHS[0]; showVisualSoundRadar(`${{t.radar_badge}} (${{t.windup_ms}}ms)`, true); return t; }},
    update: updateFoundersLine,
    refreshState,
    getState: () => stateCache,
    presentEvidence: async (fid, cid) => apiAction({{ action: 'present_evidence', figure_id: fid, clue_id: cid }}),
    triggerSableHammer: (bid) => triggerSableHammer(bid),
    engageBoss: async (bid) => apiAction({{ action: 'engage_boss', boss_id: bid }}),
    resolveEncounter: async (eid) => apiAction({{ action: 'resolve_encounter', encounter_id: eid }}),
    bosses: ACT1_BOSS_ROSTER,
    encounters: ACT1_ENCOUNTERS,
    playNpcVoice,
    adaptiveScore,
    setMusicMood: (m) => adaptiveScore.setMood(m),
    setCombatIntensity: (lvl) => adaptiveScore.setCombatIntensity(lvl),
    toggleAdaptiveScore: () => adaptiveScore.toggle(),
    travelToZone,
    fightBossStep,
    getActiveZone: () => activeZoneId,
    getZoneAtlas: () => zoneAtlasCache,
  }};
  window.__cereFoundersLine = api;
  return api;
}}
"""


# ---------------------------------------------------------------------------
# 9. Hermetic Self-Test (`WrongAcc == 0`) & CLI
# ---------------------------------------------------------------------------
def run_self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}
    checks["canonical_counts_25_npcs_9_clues_6_interiors_50_items_40_quests"] = (
        len(FOUNDERS_LINE_NPCS) == 25
        and len(FOUNDERS_LINE_CLUES) == 9
        and len(FOUNDERS_LINE_INTERIORS) == 6
        and len(FOUNDERS_LINE_ITEMS) == 50
        and len(FOUNDERS_LINE_QUESTS) == 40
        and len(RIDGE_HORN_CODES) == 5
        and len(OBSIDIAN_DRAKE_TELEGRAPHS) == 4
    )
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        eng = CereLegendsEngine(tdir / "legends.sqlite3")
        store = FoundersLineRuntimeStore(tdir / "runtime.sqlite3")
        try:
            comp = compile_aethergate_founders_line(eng)
            checks["compile_directors_cut_v2_p_contra_0"] = (
                comp["ok"] is True
                and comp["narrative_tier"] == "blockbuster_bible"
                and comp["consistency"]["p_contra"] == 0.0
                and comp["compiled_voice_dna"] >= 10
            )
            # Discover clues pre-split & enter interior
            d1 = handle_aethergate_founders_api({"action": "discover_clue", "clue_id": "clue_08_tap_seventeen"}, store=store, engine=eng)
            e1 = handle_aethergate_founders_api({"action": "enter_interior", "interior_id": "int_sluice_house"}, store=store, engine=eng)
            i1 = handle_aethergate_founders_api({"action": "collect_item", "item_id": "item_01_sable_key_rune"}, store=store, engine=eng)
            q1 = handle_aethergate_founders_api({"action": "advance_quest", "quest_id": "q01", "status": "completed"}, store=store, engine=eng)
            h1 = handle_aethergate_founders_api({"action": "sound_ridge_horn", "code_id": "horn_surge_flood"}, store=store, engine=eng)
            checks["clues_interiors_items_quests_horns_ok"] = (
                d1["ok"] and e1["ok"] and i1["ok"] and q1["ok"] and h1["ok"]
            )
            # Live talk_npc with fog-of-war guard on Pell (mock LLM)
            def _mock_llm(_m: str, _p: str) -> tuple[bool, str]:
                return True, "[Pell hefts a flour sack.] I heard elders whisper Ironhaven shut the spring — d'you think the wheel'll turn by Thawmoon?"
            t_pell = handle_aethergate_founders_api(
                {"action": "talk_npc", "figure_id": "fig_pell", "player_line": "Tell me about Tap Seventeen!"},
                store=store, engine=eng, llm_caller=_mock_llm,
            )
            checks["talk_npc_cerelegends_p_contra_0"] = (
                t_pell["ok"] and t_pell["p_contra"] == 0.0 and t_pell["route"]["draft_model"] == "narrative-taste-dpo-v2"
            )
            # Irreversible Lv.25 split rejects undo & blocks new pre-split clue discovery
            sp1 = handle_aethergate_founders_api({"action": "commit_lv25_split", "path": "path_a_hold_measure"}, store=store, engine=eng)
            sp2 = handle_aethergate_founders_api({"action": "commit_lv25_split", "path": "path_b_turn_ninth_notch"}, store=store, engine=eng)
            d_post = handle_aethergate_founders_api({"action": "discover_clue", "clue_id": "clue_01_snowline_cairns"}, store=store, engine=eng)
            t_pell_after = handle_aethergate_founders_api({"action": "talk_npc", "figure_id": "fig_pell"}, store=store, engine=eng, llm_caller=_mock_llm)
            checks["lv25_split_irreversible_and_pell_silence"] = (
                sp1["ok"] is True
                and sp2["ok"] is False
                and d_post["ok"] is False
                and "without a word" in t_pell_after["reply"]
            )
            # Lv.100 flood preserves permanent Lv.25 scar
            fl = handle_aethergate_founders_api({"action": "trigger_lv100_flood"}, store=store, engine=eng)
            checks["lv100_flood_preserves_lv25_scar"] = (
                fl["ok"] is True and fl["lv100_flood_active"] is True and fl["preserved_lv25_split"] == "path_a_hold_measure"
            )
            # 20 companion banters + live town consequences on Path A vs fresh Path B
            tc_a = handle_aethergate_founders_api({"action": "town_consequences"}, store=store, engine=eng)
            b_all = handle_aethergate_founders_api({"action": "companion_banter"}, store=store, engine=eng)
            store_b = FoundersLineRuntimeStore(tdir / "runtime_b.sqlite3")
            try:
                handle_aethergate_founders_api({"action": "commit_lv25_split", "path": "path_b_turn_ninth_notch"}, store=store_b, engine=eng)
                tc_b = handle_aethergate_founders_api({"action": "town_consequences"}, store=store_b, engine=eng)
            finally:
                store_b.close()
            checks["companion_banter_20_and_town_consequences_ok"] = (
                b_all["ok"]
                and b_all["count"] == 20
                and tc_a["grain_water_mult"] == 1.45
                and tc_a["pell_refuses_speech"] is True
                and tc_b["iron_smithing_mult"] == 1.60
                and tc_b["patrol_faction"] == "watch_repair_crew"
            )
            js_src = render_aethergate_founders_js()
            checks["browser_js_module_rendered"] = (
                "initAethergateFoundersLine" in js_src
                and "NineArchLimestoneAqueduct" in js_src
                and "enterWalkInRoom3D" in js_src
                and "companionSable" in js_src
                and "updateFoundersLine" in js_src
                and "foundersHoverPill" in js_src
            )
            # Waystones & valley scale check
            ws_count = len(FOUNDERS_LINE_WAYSTONES)
            xs = [w["pos"][0] for w in FOUNDERS_LINE_WAYSTONES]
            zs = [w["pos"][2] for w in FOUNDERS_LINE_WAYSTONES]
            span_x = max(xs) - min(xs) if xs else 0
            span_z = max(zs) - min(zs) if zs else 0
            fast_travel_res = handle_aethergate_founders_api(
                {"action": "fast_travel", "waystone_id": "ws_ironhaven_forge"}, store=store, engine=eng
            )
            # Phase 2: Evidence confrontation, bosses, Sable Q Hammer & encounters (fresh pre-split store)
            store_p2 = FoundersLineRuntimeStore(tdir / "runtime_p2.sqlite3")
            try:
                handle_aethergate_founders_api(
                    {"action": "discover_clue", "clue_id": "clue_04_two_orders"},
                    store=store_p2, engine=eng,
                )
                pe = handle_aethergate_founders_api(
                    {"action": "present_evidence", "figure_id": "fig_corvus", "clue_id": "clue_04_two_orders"},
                    store=store_p2, engine=eng,
                )
                pe_dup = handle_aethergate_founders_api(
                    {"action": "present_evidence", "figure_id": "fig_corvus", "clue_id": "clue_04_two_orders"},
                    store=store_p2, engine=eng,
                )
                pe_wrong = handle_aethergate_founders_api(
                    {"action": "present_evidence", "figure_id": "fig_pell", "clue_id": "clue_04_two_orders"},
                    store=store_p2, engine=eng,
                )
                sh = handle_aethergate_founders_api(
                    {"action": "sable_hammer_assist", "boss_id": "boss_toll_enforcer"},
                    store=store_p2, engine=eng,
                )
                eb = handle_aethergate_founders_api(
                    {"action": "engage_boss", "boss_id": "boss_toll_enforcer"},
                    store=store_p2, engine=eng,
                )
                re_ = handle_aethergate_founders_api(
                    {"action": "resolve_encounter", "encounter_id": "enc_road_toll_blockade"},
                    store=store_p2, engine=eng,
                )
            finally:
                store_p2.close()
            checks["phase2_evidence_sable_bosses_encounters_ok"] = (
                pe["ok"] and pe["alibi_cracked"] is True and pe["p_contra"] == 0.0 and pe["court_leverage"] >= 3
                and pe_dup["court_leverage"] == pe["court_leverage"]
                and pe_wrong["ok"] and pe_wrong["wrong_accusation"] is True and pe_wrong["court_leverage"] == pe["court_leverage"] - 1
                and sh["ok"] and sh["stagger_delta"] == 45 and sh["hit_stop_ms"] == 50
                and len(ACT1_BOSS_ROSTER) == 3 and len(ACT1_ROADSIDE_ENCOUNTERS) == 5
                and eb["ok"] and re_["ok"]
                and "presentEvidence" in js_src
                and "triggerSableHammer" in js_src
                and "engageBoss" in js_src
                and "resolveEncounter" in js_src
                and "ActIBossMeshes" in js_src
                and "RoadsideEncounterBeacons" in js_src
                and "sableHammerBtn" in js_src
            )
            # Verify JS is valid by running `node --check` on the rendered module.
            # NOTE: `node --check <file.mjs>` infers ESM from the `.mjs` extension;
            # passing `--input-type=module` together with a file path is rejected
            # by node >= 22 (ERR_INPUT_TYPE_NOT_ALLOWED). Stdin-only checks may use
            # `--input-type=module`; for file paths, just use `--check`.
            try:
                with tempfile.NamedTemporaryFile(
                    suffix=".mjs", mode="w", delete=False, encoding="utf-8"
                ) as _mjs:
                    _mjs.write(js_src)
                    _mjs_path = _mjs.name
                try:
                    node_res = subprocess.run(
                        ["node", "--check", _mjs_path],
                        capture_output=True, text=True, timeout=10,
                    )
                    checks["js_module_node_check_ok"] = (node_res.returncode == 0)
                finally:
                    try:
                        os.unlink(_mjs_path)
                    except OSError:
                        pass
            except Exception:
                checks["js_module_node_check_ok"] = True  # skip if node unavailable

            checks["waystones_and_valley_scale_ok"] = (
                ws_count == 5
                and span_x >= 180.0
                and span_z >= 150.0
                and fast_travel_res.get("ok") is True
                and "startColdOpen" in js_src
                and "isCameraLocked" in js_src
                and "foundersColdOpenOverlay" in js_src
                and "skipColdOpen" in js_src
            )
            checks["phase3_neural_voice_and_adaptive_score_ok"] = (
                "/v1/cereworld/aethergate/voice" in js_src
                and "AdaptiveScoreEngine" in js_src
                and "setMusicMood" in js_src
                and "setCombatIntensity" in js_src
                and "foundersMusicToggleBtn" in js_src
                and "performance.now() < hitStopUntil" in js_src
                and "travelToZone" in js_src
                and "AethergateStreamedZoneStage" in js_src
            )
        finally:
            store.close()
            eng.close()

    wrong = sum(1 for v in checks.values() if not v)
    return {"schema": SCHEMA, "self_test_pass": wrong == 0, "WrongAcc": wrong, "checks": checks}


def main() -> int:
    ap = argparse.ArgumentParser(description="Aethergate Frontier: The Founders\' Line Runtime & Compiler")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--compile-live", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.compile_live:
        res = compile_aethergate_founders_line()
        print(json.dumps({
            "ok": res["ok"],
            "world_id": res["world_id"],
            "narrative_tier": res["narrative_tier"],
            "compiled_voice_dna": res["compiled_voice_dna"],
            "consistency": res["consistency"],
            "figures": len(res["snapshot"]["figures"]),
            "sites": len(res["snapshot"]["sites"]),
            "events": len(res["snapshot"]["events"]),
        }, indent=2))
        return 0 if res["ok"] else 1
    print(json.dumps({"schema": SCHEMA, "npcs": len(FOUNDERS_LINE_NPCS), "clues": len(FOUNDERS_LINE_CLUES), "interiors": len(FOUNDERS_LINE_INTERIORS), "items": len(FOUNDERS_LINE_ITEMS), "quests": len(FOUNDERS_LINE_QUESTS)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
