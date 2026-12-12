#!/usr/bin/env python3
"""CereWorld Theme-Matched 32-NPC Starter Cast & Creator NPC Forge.

Provides 32 curated built-in starter NPCs (8 per theme across all 4 game themes):
  - high_fantasy    (8 NPCs: Oracle, Forge Master, Archivist, Ranger, Shadow Broker, Paladin, Herbalist, World Boss)
  - modern_racing   (8 NPCs: Crew Chief, Tuning Mechanic, Drift Queen, Broadcaster, Pit Broker, Patrol AI, Aero Engineer, Boss Rival)
  - zen_historical  (8 NPCs: Shrine Abbot, Tea Sage, Bladesmith, Archivist, Ferryman, Silk Weaver, Ronin Rival, Shrine Guardian Boss)
  - cyberpunk_scifi (8 NPCs: Holo Guide, Ripperdoc, Runner Captain, Synth Engineer, Data Broker, Orbital Security, Synth Musician, Core Boss)

Plus Creator NPC Forge (`POST /v1/worlds/{wid}/npcs`, `DELETE /v1/worlds/{wid}/npcs/{npc_id}`):
  - RBAC-gated (`owner`, `admin`, `contributor` -> 200; `member`/`moderator` -> 403).
  - HTML/XSS sanitization, hex/voice/role validation, theme filtering integrated with `ThemeCatalogStore`,
    and atomic JSON persistence in `/var/lib/axon-forge/worlds/world_custom_npcs.json`.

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

SCHEMA = "cereworld.npc_cast_forge.v1"

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1",
    "gpu1",
    "gpu-1",
    "cere-t4",
    "prod-t4",
    ":18307",
    ":18308",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})

DEFAULT_STATE_DIR = Path("/var/lib/axon-forge/worlds")
VALID_THEMES: tuple[str, ...] = (
    "high_fantasy",
    "modern_racing",
    "zen_historical",
    "cyberpunk_scifi",
)
VALID_ROLES: tuple[str, ...] = (
    "quest_giver",
    "merchant",
    "boss",
    "companion",
    "trainer",
    "rival",
    "lorekeeper",
    "crafter",
)
VALID_RIGS: tuple[str, ...] = (
    "melete",
    "kael",
    "lyra",
    "orion",
    "sable",
    "boss_sentinel",
)
VALID_VOICES: tuple[str, ...] = (
    "af_heart",
    "af_bella",
    "af_nicole",
    "af_sarah",
    "am_adam",
    "am_michael",
    "bf_emma",
    "bm_george",
)
CREATOR_NPC_ROLES: frozenset[str] = frozenset({"owner", "admin", "contributor"})
HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")


class NpcCastSafetyError(ValueError):
    """Raised when forbidden GPU-1 tokens or frozen baseline paths are passed."""


def assert_safe_text(text: str) -> str:
    low = str(text or "").lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise NpcCastSafetyError(f"Refusing forbidden GPU-1 token {tok!r}")
    return str(text or "")


def assert_safe_path(p: Path) -> Path:
    s = str(p)
    assert_safe_text(s)
    if p.name in FROZEN_BASELINES:
        raise NpcCastSafetyError(f"Refusing frozen baseline file {s!r}")
    return p


def _merkle_id(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _validate_hex(h: str, fallback: str = "#2dd4bf") -> str:
    val = str(h or "").strip()
    return val if HEX_RE.match(val) else fallback


def _default_allowed_themes(world_id: str) -> list[str]:
    try:
        from cereworld_theme_catalog import get_theme_catalog_store
        pol = get_theme_catalog_store().get_world_policy(world_id)
        return list(pol.get("allowed_themes", ["high_fantasy", "universal"]))
    except Exception:
        try:
            from tools.omniworld.cereworld_theme_catalog import get_theme_catalog_store
            pol = get_theme_catalog_store().get_world_policy(world_id)
            return list(pol.get("allowed_themes", ["high_fantasy", "universal"]))
        except Exception:
            fallback = {
                "aethergate_frontier": ["high_fantasy", "universal"],
                "sunset_speedway": ["modern_racing", "universal"],
                "zen_sanctuary": ["zen_historical", "universal"],
            }
            return list(fallback.get(world_id, ["high_fantasy", "universal"]))


# ---------------------------------------------------------------------------
# 32 Curated Theme-Matched Starter NPCs (8 per theme x 4 themes)
# ---------------------------------------------------------------------------

_RAW_STARTER_SPECS: list[tuple[Any, ...]] = [
    # --- HIGH FANTASY (8) ---
    ("npc_hf_melete", "Aurelia", "Sanctum Oracle", "high_fantasy", "companion", "melete", "#0f766e", "#5eead4", "af_heart", 25, 650, "sanctum", [2.4, -3.2], "robe", "staff",
     "Warm, perceptive ancient-realm oracle guiding travelers through Aethergate's rifts and rumors.",
     "Welcome back to the Sanctum, traveler. The crystal spire hums brighter when you arrive.",
     "Investigate the whispering shards near the Observatory bridge.",
     "Word in the Bazaar is that Obsidian Crater woke before dawn."),
    ("npc_hf_kaelen", "Kaelen Ironbark", "Master Blacksmith", "high_fantasy", "crafter", "kael", "#78350f", "#f97316", "am_adam", 30, 820, "bazaar", [21.5, 4.8], "plate", "greatsword",
     "Gruff but generous master armorer who respects well-tempered steel and honest craft.",
     "Bring me aether ore and I will fold you a blade worthy of the Citadel.",
     "Temper three Aether Ingots at the forge before nightfall.",
     "The caravan from Silverleaf brought star-iron ingots this morning."),
    ("npc_hf_lyra", "Lyra Starweaver", "Arcane Archivist", "high_fantasy", "lorekeeper", "lyra", "#312e81", "#818cf8", "bf_emma", 28, 540, "observatory", [19.0, 17.5], "robe", "staff",
     "Scholarly astromancer cataloging every planar rift and forgotten star chart.",
     "The constellations shifted two degrees east — someone opened an old seal.",
     "Align the three celestial lenses atop the Observatory terrace.",
     "A forgotten codex page floated down from the upper spire."),
    ("npc_hf_orion", "Orion Vale", "Rift Ranger", "high_fantasy", "quest_giver", "orion", "#15803d", "#86efac", "am_michael", 22, 610, "sanctum", [-11.5, 7.0], "ranger", "bow",
     "Sharp-eyed wilderness scout tracking wraith patrols along the ridge.",
     "Keep your footing near the cliff edge — shadow wraiths hunt in pairs now.",
     "Clear the three wraith beacons guarding the northern ridge.",
     "I spotted fresh wyvern tracks outside the western watchtower."),
    ("npc_hf_sable", "Sable Dusk", "Shadow Broker", "high_fantasy", "merchant", "sable", "#1e1b2e", "#fbbf24", "af_bella", 35, 700, "bazaar", [-14.2, -9.4], "cloak", "dagger",
     "Witty rare-goods dealer trading relic maps, exotic dyes, and whispered intelligence.",
     "Coins talk, traveler, but rare rumors buy my finest relics.",
     "Deliver a sealed courier ledger to the Observatory without breaking its wax.",
     "Someone bid five thousand gold on a Dragonscale hilt last night."),
    ("npc_hf_alaric", "Ser Alaric", "Citadel Paladin", "high_fantasy", "trainer", "kael", "#b45309", "#fde047", "bm_george", 45, 1100, "arena", [5.0, -18.5], "plate", "greatsword",
     "Honorable vanguard captain drilling new adventurers in parry timing and combat stances.",
     "Raise your guard! A clean parry turns a boss telegraph into your best opening.",
     "Complete three timed parry drills inside the Sanctum Arena.",
     "Recruits who master the Vanguard branch survive twice as long in the Crater."),
    ("npc_hf_veyra", "Elder Veyra", "Verdant Herbalist", "high_fantasy", "merchant", "lyra", "#0d9488", "#fef08a", "af_sarah", 20, 480, "sanctum", [9.2, 11.4], "tunic", "wand",
     "Gentle botanist brewing healing elixirs and meadow tonics from wild alpine herbs.",
     "Smell that wild sage? Freshly brewed emerald mend potions are half price today.",
     "Gather five Moonpetal blossoms around the Sanctum courtyard.",
     "The courtyard lanterns draw fireflies whenever the sky turns twilight."),
    ("npc_hf_warden", "Obsidian Warden", "Crater World Boss", "high_fantasy", "boss", "boss_sentinel", "#7f1d1d", "#f97316", "bm_george", 60, 4800, "arena", [0.0, -29.0], "plate", "axe",
     "Ancient volcanic colossus guarding the molten heart of Obsidian Crater.",
     "MORTAL. YOUR BLADE SHALL SHATTER AGAINST THE VOLCANIC CROWN.",
     "Defeat the Obsidian Warden in a party or solo duel to claim the Dawnbreaker Crest.",
     "Ash lightning crackles over the Crater whenever the Warden awakens."),

    # --- MODERN RACING (8) ---
    ("npc_mr_vega", "Vega Morales", "Street Crew Chief", "modern_racing", "quest_giver", "kael", "#dc2626", "#facc15", "am_adam", 25, 500, "sanctum", [4.0, -4.5], "jacket", "wrench",
     "Charismatic midnight-circuit organizer who lives for clean apexes and photo finishes.",
     "Engines warm, tires scrubbed? The coastal loop goes live in sixty seconds.",
     "Post a sub-55 second lap around Sunset Speedway without wall contact.",
     "Word is Akira shaved half a second off the hairpin record last night."),
    ("npc_mr_marco", "Marco Bellini", "Apex Tuning Mechanic", "modern_racing", "crafter", "orion", "#1d4ed8", "#38bdf8", "am_michael", 30, 520, "bazaar", [18.0, 6.0], "jumpsuit", "wrench",
     "Obsessive motorsport engineer tuning turbo boost curves, aero downforce, and carbon brakes.",
     "Pop the hood — I can dial another 40 horsepower out of that twin-turbo block.",
     "Install Stage-2 carbon brakes and test your 0-160 km/h sprint.",
     "Fresh slick compounds just arrived from the trackside paddock."),
    ("npc_mr_akira", "Akira Sato", "Drift Queen Rival", "modern_racing", "rival", "melete", "#db2777", "#f472b6", "af_bella", 42, 600, "arena", [-8.0, -16.0], "jacket", "flare",
     "Fearless Touge drift specialist who communicates through tire smoke and razor-thin tandems.",
     "Straight-line speed is easy. Show me how you hold angle through Turn 4.",
     "Beat Akira's 18,000-point drift chain through the coastal switchbacks.",
     "Everyone watches the sunset hairpin when Akira pulls out of the pit lane."),
    ("npc_mr_maya", "Maya Lin", "Circuit Broadcaster", "modern_racing", "lorekeeper", "lyra", "#0891b2", "#67e8f9", "af_heart", 18, 420, "observatory", [15.5, 14.0], "streetwear", "scanner",
     "High-energy paddock journalist tracking Elo rivalries, split times, and crew drama.",
     "Live from Sunset Speedway! Fans want to know if you're challenging the Mythic ladder tonight.",
     "Interview three pit crews and log telemetry at the Start Gantry.",
     "Three new private racing shards opened for tonight's grand prix."),
    ("npc_mr_dante", "Dante Cruz", "Underground Pit Broker", "modern_racing", "merchant", "sable", "#18181b", "#ef4444", "bm_george", 34, 580, "bazaar", [-13.0, -7.5], "hoodie", "scanner",
     "Smooth custom-livery broker selling matte wraps, forged alloy wheels, and neon underglow.",
     "Looking for pearl crimson or satin stealth? I've got paint coats nobody else touches.",
     "Deliver a custom carbon wing kit across the Marina district.",
     "A rare Midnight Cyan Superbike just hit the auction lot."),
    ("npc_mr_cole", "Sgt. Cole", "Highway Patrol AI", "modern_racing", "trainer", "kael", "#0f172a", "#3b82f6", "am_adam", 40, 750, "sanctum", [-10.0, 9.0], "tactical", "baton",
     "Disciplined high-speed pursuit instructor teaching defensive braking and slipstream control.",
     "Keep the racing inside the sanctioned circuit — or beat my pursuit time trial.",
     "Complete the Precision Slalom and Emergency Brake drill with zero cones hit.",
     "Speed traps near the coastal bridge clocked 312 km/h at dusk."),
    ("npc_mr_elena", "Elena Novak", "Aero Telemetry Lead", "modern_racing", "companion", "lyra", "#047857", "#34d399", "bf_emma", 26, 460, "observatory", [20.5, 16.0], "jumpsuit", "scanner",
     "Data-driven race strategist calling live split deltas and optimal pit windows on comms.",
     "Telemetry is green — your exit traction improved 6% after that suspension tweak.",
     "Calibrate four sector speed gates around the Speedway loop.",
     "Wind gusts on the back straight favor low-drag rear diffusers today."),
    ("npc_mr_phantom", "Apex Phantom", "Midnight Boss Rival", "modern_racing", "boss", "boss_sentinel", "#111827", "#f59e0b", "bm_george", 65, 2200, "arena", [2.0, -27.5], "racing_suit", "flare",
     "Undefeated masked champion of the Midnight Elo Ladder driving a prototype hypercar.",
     "No telemetry assists. Three laps. Winner takes the Mythic Crown.",
     "Defeat Apex Phantom in a 1v1 ranked head-to-head race.",
     "Nobody has seen Apex Phantom's face — only twin amber tail-lights disappearing into the fog."),

    # --- ZEN HISTORICAL (8) ---
    ("npc_zh_haruto", "Master Haruto", "Shrine Abbot", "zen_historical", "quest_giver", "kael", "#9f1239", "#fda4af", "bm_george", 35, 680, "sanctum", [2.5, -4.0], "kimono", "staff",
     "Serene temple keeper preserving ancient cedar shrines, lantern rituals, and mountain harmony.",
     "Breathe with the cedar wind, traveler. The shrine bells ring only for calm hearts.",
     "Light the five Kintsugi stone lanterns along the cherry blossom path.",
     "Petals drift strongest when the twilight mist rises from the koi pond."),
    ("npc_zh_hana", "Hana Mori", "Tea House Sage", "zen_historical", "companion", "melete", "#be185d", "#fbcfe8", "af_heart", 22, 500, "sanctum", [8.5, 6.5], "kimono", "fan",
     "Graceful tea master whose matcha ceremonies restore focus, stamina, and hidden memories.",
     "Sit a moment by the warm hearth. A single bowl of matcha steadies the sharpest blade.",
     "Harvest spring mountain tea leaves from the upper bamboo terrace.",
     "Travelers from every realm stop here to trade poems and quiet rumors."),
    ("npc_zh_kenji", "Kenji Takahashi", "Master Bladesmith", "zen_historical", "crafter", "orion", "#475569", "#fbbf24", "am_adam", 40, 800, "bazaar", [20.0, 5.5], "hakama", "katana",
     "Patient swordsmith folding tamahagane steel under water-wheel hammers.",
     "A true katana is folded a thousand times — rush the quench and the spirit cracks.",
     "Gather river iron sand and witness the tempering of a Sakura Katana.",
     "His finest folded blade still rests beside the vermilion Torii gate."),
    ("npc_zh_aoi", "Aoi Fujimoto", "Calligraphy Archivist", "zen_historical", "lorekeeper", "lyra", "#1e3a8a", "#93c5fd", "bf_emma", 24, 460, "observatory", [17.5, 16.5], "kimono", "scroll",
     "Poetic historian painting woodblock scrolls of every visitor's journey across the sanctuary.",
     "Every brushstroke records a choice. Shall I chronicle your arrival in vermilion ink?",
     "Recover three wind-blown haiku scrolls from the pagoda eaves.",
     "An ancient scroll mentions a hidden pavilion beyond the mist waterfall."),
    ("npc_zh_taro", "Taro Mizuno", "River Ferryman", "zen_historical", "merchant", "sable", "#0f766e", "#5eead4", "am_michael", 26, 540, "bazaar", [-12.0, -8.5], "cloak", "oar",
     "Cheerful boatman poling cedar skiffs and trading river pearls, lanterns, and silk sails.",
     "Climb aboard! My cedar skiff glides smoother than moonlight on calm water.",
     "Escort a lantern-lit river barge safely past the misty rapids.",
     "Golden koi surfaced near the lower stone bridge at sunrise."),
    ("npc_zh_yuki", "Lady Yuki", "Silk Weaver", "zen_historical", "merchant", "melete", "#7c2d12", "#fdba74", "af_sarah", 28, 490, "bazaar", [-7.5, 11.0], "kimono", "fan",
     "Refined artisan weaving brocade haori coats dyed with indigo, sakura, and gold leaf.",
     "Finest Kyoto-inspired brocade — light as mist, resilient as mountain pine.",
     "Bring three blossoms of twilight indigo to complete the festival haori.",
     "Festival lanterns are being hung across the courtyard tonight."),
    ("npc_zh_kuro", "Ronin Kuro", "Duelist Rival", "zen_historical", "rival", "sable", "#1e293b", "#f87171", "am_adam", 44, 980, "arena", [-5.0, -17.5], "ronin", "katana",
     "Stoic wandering swordsman seeking an opponent worthy of a single-stroke iaido duel.",
     "Draw only when your mind is still. Hesitate a heartbeat and the duel is over.",
     "Best Ronin Kuro in an honorable three-round bamboo-courtyard duel.",
     "He stands motionless beneath the maple tree until a challenger bows."),
    ("npc_zh_kitsune", "Spirit Kitsune", "Shrine Guardian Boss", "zen_historical", "boss", "boss_sentinel", "#9d174d", "#fde047", "af_bella", 58, 3900, "arena", [0.5, -28.0], "spirit_robe", "orb",
     "Nine-tailed celestial fox spirit testing mortals with illusions, foxfire rings, and riddles.",
     "Clever footsteps, little traveler — let us see if you pierce my foxfire illusions!",
     "Calm the Spirit Kitsune's celestial trial inside the Sacred Moon Ring.",
     "Blue foxfire orbs dance above the Torii gate whenever the full moon rises."),

    # --- CYBERPUNK SCI-FI (8) ---
    ("npc_cs_nova9", "Nova-9", "Holo-Net AI Guide", "cyberpunk_scifi", "companion", "melete", "#0284c7", "#38bdf8", "af_heart", 25, 600, "sanctum", [2.8, -3.5], "exosuit", "holo_pad",
     "Hyper-articulate holographic AI navigator mapping orbital relays and neon megastructure routes.",
     "Neural link synced! All hover-lanes and quantum beacons are streaming green.",
     "Upload three encrypted relay packets to the Orbital Spire.",
     "Grid telemetry picked up a rogue synth signal beneath Sector 7."),
    ("npc_cs_jax", "Jax Chrome", "Cybernetics Ripperdoc", "cyberpunk_scifi", "crafter", "kael", "#4c1d95", "#c084fc", "am_adam", 34, 780, "bazaar", [19.5, 5.0], "cyber_coat", "plasma_torch",
     "Streetwise cyber-surgeon installing reflex boosters, optic HUDs, and exosuit thrusters.",
     "Need sharper reflexes or titanium servos? Sit in the chair — zero latency guaranteed.",
     "Salvage four Quantum Cores to assemble an Overclocked Exosuit Mod.",
     "High-grade neon alloy just dropped in price on the orbital exchange."),
    ("npc_cs_zara", "Zara Vex", "Neon Runner Captain", "cyberpunk_scifi", "quest_giver", "lyra", "#be185d", "#f472b6", "af_bella", 32, 720, "sanctum", [-10.5, 8.0], "exosuit", "plasma_katana",
     "Bold rooftop courier leading a crew of hoverbike runners against corporate monopolies.",
     "Corp drones locked the skybridge — hop on a hoverbike and run the blockade with us.",
     "Race three neon checkpoints across the Skyline Spire in under 60 seconds.",
     "Zara's crew hacked every holo-billboard downtown at midnight."),
    ("npc_cs_vance", "Dr. Vance", "Quantum Synth Engineer", "cyberpunk_scifi", "lorekeeper", "orion", "#0f766e", "#2dd4bf", "bm_george", 38, 640, "observatory", [20.0, 17.0], "lab_exosuit", "rail_rifle",
     "Eccentric physicist building zero-point reactors and sub-millisecond warp anchors.",
     "Fascinating! Your suit's harmonic field resonates with the Observatory quantum ring.",
     "Stabilize three phase-drift pylons around the Reactor Core.",
     "The deep-space array decoded a harmonic pulse from outside the sector."),
    ("npc_cs_glitch", "Glitch", "Black-Market Broker", "cyberpunk_scifi", "merchant", "sable", "#1e1b4b", "#22d3ee", "am_michael", 30, 580, "bazaar", [-13.5, -8.0], "hoodie", "data_blade",
     "Fast-talking encrypted-goods dealer selling plasma katanas, hover-tuners, and rare skins.",
     "Untraceable blueprints, mint-condition hoverbikes — pay in credits or rare shards.",
     "Smuggle a cold-storage shard past the Sector 4 drone scanners.",
     "Someone spotted a prototype Recon Mech parked behind the neon hangar."),
    ("npc_cs_krix", "Commander Krix", "Orbital Security", "cyberpunk_scifi", "trainer", "kael", "#0f172a", "#38bdf8", "bm_george", 46, 1150, "arena", [5.5, -18.0], "mech_armor", "rail_rifle",
     "Tactical zero-G combat veteran running live plasma-shield and mech-evasion simulations.",
     "Shields up! Read the laser sweep pattern before you burn your thruster dash.",
     "Clear the Orbital Tactical Sim with 90%+ shield integrity.",
     "Pilot certification unlocks heavy Recon Mech deployment in the Arena."),
    ("npc_cs_echo7", "Echo-7", "Synthwave Musician", "cyberpunk_scifi", "merchant", "melete", "#7e22ce", "#e879f9", "af_sarah", 22, 500, "sanctum", [9.0, 10.5], "streetwear", "keytar",
     "Dreamy cyber-musician mixing live spatial audio tracks and selling custom sound-pack emotes.",
     "Hear that bassline pulsing through the plaza? Every zone has its own harmonic signature.",
     "Sync three holographic audio beacons around the Neon Plaza.",
     "Tonight's rooftop synth set broadcasts live to every shard."),
    ("npc_cs_leviathan", "Chrome Leviathan", "Core Defense Boss", "cyberpunk_scifi", "boss", "boss_sentinel", "#0e7490", "#f43f5e", "bm_george", 70, 5200, "arena", [0.0, -29.5], "mech_armor", "plasma_cannon",
     "Autonomous titanium siege mech defending the Orbital Core with sweep lasers and EMP rings.",
     "UNAUTHORIZED INTRUSION DETECTED. DEPLOYING PLASMA CONTAINMENT GRID.",
     "Disable Chrome Leviathan's four power relays and defeat the siege core.",
     "EMP arcs illuminate the entire megacity skyline when Leviathan powers up."),
]


def _build_starter_npcs() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    items: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    for row in _RAW_STARTER_SPECS:
        (
            npc_id, name, title, theme, role, rig_preset, primary_hex, accent_hex,
            kokoro_voice, level, hp, zone, pos, outfit_arch, weapon_arch,
            prompt, greeting, quest_hook, rumor,
        ) = row
        rec: dict[str, Any] = {
            "npc_id": npc_id,
            "name": name,
            "title": title,
            "theme": theme,
            "role": role,
            "rig_preset": rig_preset,
            "primary_hex": primary_hex,
            "accent_hex": accent_hex,
            "kokoro_voice": kokoro_voice,
            "level": int(level),
            "hp": int(hp),
            "zone": zone,
            "pos": [float(pos[0]), float(pos[1])],
            "outfit_archetype": outfit_arch,
            "weapon_archetype": weapon_arch,
            "ai_personality_prompt": prompt,
            "greeting": greeting,
            "quest_hook": quest_hook,
            "ambient_rumor": rumor,
            "is_custom": False,
        }
        rec["merkle_id"] = _merkle_id(rec)
        items.append(rec)
        by_id[npc_id] = rec
    return items, by_id


STARTER_NPCS, STARTER_NPC_BY_ID = _build_starter_npcs()


# ---------------------------------------------------------------------------
# Persistent Store (Theme-Filtered Starter Cast + Creator NPC Forge)
# ---------------------------------------------------------------------------

class NpcCastStore:
    def __init__(self, state_dir: Path | None = None) -> None:
        self.state_dir = assert_safe_path(Path(state_dir or DEFAULT_STATE_DIR))
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.custom_path = assert_safe_path(self.state_dir / "world_custom_npcs.json")
        self.custom_npcs: dict[str, list[dict[str, Any]]] = self._load_custom()

    def _load_custom(self) -> dict[str, list[dict[str, Any]]]:
        if self.custom_path.exists():
            try:
                raw = json.loads(self.custom_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    return {str(k): list(v) for k, v in raw.items() if isinstance(v, list)}
            except (OSError, ValueError):
                pass
        return {}

    def _save_custom(self) -> None:
        assert_safe_path(self.custom_path)
        tmp = self.custom_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.custom_npcs, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self.custom_path)

    def summary(self) -> dict[str, Any]:
        by_theme: dict[str, int] = {t: 0 for t in VALID_THEMES}
        by_role: dict[str, int] = {r: 0 for r in VALID_ROLES}
        for npc in STARTER_NPCS:
            by_theme[npc["theme"]] = by_theme.get(npc["theme"], 0) + 1
            by_role[npc["role"]] = by_role.get(npc["role"], 0) + 1
        custom_total = sum(len(v) for v in self.custom_npcs.values())
        return {
            "schema": SCHEMA,
            "starter_total": len(STARTER_NPCS),
            "custom_total": custom_total,
            "by_theme": by_theme,
            "by_role": by_role,
            "valid_roles": list(VALID_ROLES),
            "valid_rigs": list(VALID_RIGS),
            "valid_voices": list(VALID_VOICES),
        }

    def list_world_npcs(
        self,
        world_id: str = "aethergate_frontier",
        *,
        allowed_themes: list[str] | None = None,
        theme: str = "",
        role: str = "",
        q: str = "",
    ) -> dict[str, Any]:
        wid = str(world_id or "aethergate_frontier").strip() or "aethergate_frontier"
        assert_safe_text(wid)
        themes = list(allowed_themes) if allowed_themes is not None else _default_allowed_themes(wid)
        theme_set = {str(t).strip().lower() for t in themes if str(t).strip()}

        # Filter starter NPCs to world's allowed themes (unless an explicit theme override is requested)
        tf = str(theme or "").strip().lower()
        rf = str(role or "").strip().lower()
        qf = str(q or "").strip().lower()

        pool: list[dict[str, Any]] = []
        for npc in STARTER_NPCS:
            if tf:
                if npc["theme"] != tf:
                    continue
            else:
                if npc["theme"] not in theme_set:
                    continue
            pool.append(copy.deepcopy(npc))

        for cnpc in self.custom_npcs.get(wid, []):
            if tf and cnpc.get("theme") != tf:
                continue
            pool.append(copy.deepcopy(cnpc))

        if rf:
            pool = [n for n in pool if n.get("role") == rf]
        if qf:
            pool = [
                n for n in pool
                if qf in str(n.get("name", "")).lower()
                or qf in str(n.get("title", "")).lower()
                or qf in str(n.get("role", "")).lower()
                or qf in str(n.get("zone", "")).lower()
            ]

        return {
            "schema": SCHEMA,
            "world_id": wid,
            "allowed_themes": sorted(theme_set),
            "total": len(pool),
            "starter_count": sum(1 for n in pool if not n.get("is_custom")),
            "custom_count": sum(1 for n in pool if n.get("is_custom")),
            "npcs": pool,
            "valid_roles": list(VALID_ROLES),
            "valid_rigs": list(VALID_RIGS),
            "valid_voices": list(VALID_VOICES),
        }

    def create_custom_npc(
        self,
        world_id: str,
        spec: dict[str, Any],
        *,
        actor_id: str = "@cklaus",
        actor_role: str = "owner",
    ) -> dict[str, Any]:
        role_actor = str(actor_role or "member").strip().lower()
        if role_actor not in CREATOR_NPC_ROLES:
            return {"ok": False, "status": 403, "error": "creator_role_required"}
        assert_safe_text(json.dumps(spec, sort_keys=True))

        wid = str(world_id or "aethergate_frontier").strip() or "aethergate_frontier"
        assert_safe_text(wid)

        raw_name = str(spec.get("name") or "").strip()[:48]
        if len(raw_name) < 2:
            return {"ok": False, "status": 400, "error": "name_too_short"}
        safe_name = html.escape(raw_name, quote=True)
        safe_title = html.escape(str(spec.get("title") or "World Character").strip()[:56], quote=True)

        allowed = _default_allowed_themes(wid)
        default_theme = next((t for t in allowed if t in VALID_THEMES), "high_fantasy")
        theme = str(spec.get("theme") or default_theme).strip().lower()
        if theme not in VALID_THEMES:
            theme = default_theme

        npc_role = str(spec.get("role") or "quest_giver").strip().lower()
        if npc_role not in VALID_ROLES:
            return {"ok": False, "status": 400, "error": f"invalid_role:{npc_role}"}

        rig = str(spec.get("rig_preset") or "melete").strip().lower()
        if rig not in VALID_RIGS:
            rig = "melete"

        voice = str(spec.get("kokoro_voice") or "af_heart").strip().lower()
        if voice not in VALID_VOICES:
            voice = "af_heart"

        p_hex = _validate_hex(str(spec.get("primary_hex") or "#2dd4bf"), "#2dd4bf")
        a_hex = _validate_hex(str(spec.get("accent_hex") or "#fde047"), "#fde047")

        try:
            lvl = max(1, min(100, int(spec.get("level", 15))))
        except (TypeError, ValueError):
            lvl = 15
        try:
            hp = max(50, min(100000, int(spec.get("hp", 500 + lvl * 25))))
        except (TypeError, ValueError):
            hp = 500 + lvl * 25

        zone = re.sub(r"[^a-z0-9_]+", "_", str(spec.get("zone") or "sanctum").strip().lower()).strip("_") or "sanctum"
        raw_pos = spec.get("pos") if isinstance(spec.get("pos"), list) and len(spec.get("pos")) >= 2 else [4.0, 4.0]
        try:
            px = max(-120.0, min(120.0, float(raw_pos[0])))
            pz = max(-120.0, min(120.0, float(raw_pos[1])))
        except (TypeError, ValueError):
            px, pz = 4.0, 4.0

        outfit_arch = re.sub(r"[^a-z0-9_]+", "_", str(spec.get("outfit_archetype") or "cloak").lower()).strip("_") or "cloak"
        weapon_arch = re.sub(r"[^a-z0-9_]+", "_", str(spec.get("weapon_archetype") or "sword").lower()).strip("_") or "sword"
        prompt = html.escape(str(spec.get("ai_personality_prompt") or f"Helpful {theme.replace('_', ' ')} {npc_role}.").strip()[:280], quote=True)
        greeting = html.escape(str(spec.get("greeting") or f"Greetings! I am {raw_name}.").strip()[:200], quote=True)
        quest_hook = html.escape(str(spec.get("quest_hook") or "Explore the world and return with news.").strip()[:200], quote=True)
        rumor = html.escape(str(spec.get("ambient_rumor") or "Something exciting is stirring nearby.").strip()[:200], quote=True)
        safe_actor = html.escape(str(actor_id or "@creator").strip()[:40], quote=True)

        slug = re.sub(r"[^a-z0-9]+", "_", raw_name.lower()).strip("_")[:24] or "npc"
        wid_slug = re.sub(r"[^a-z0-9]+", "_", wid.lower()).strip("_")[:14] or "world"
        nonce = hashlib.sha256(f"{wid}:{raw_name}:{time.time_ns()}".encode("utf-8")).hexdigest()[:6]
        npc_id = f"cnpc_{wid_slug}_{slug}_{nonce}"

        rec: dict[str, Any] = {
            "npc_id": npc_id,
            "name": safe_name,
            "title": safe_title,
            "theme": theme,
            "role": npc_role,
            "rig_preset": rig,
            "primary_hex": p_hex,
            "accent_hex": a_hex,
            "kokoro_voice": voice,
            "level": lvl,
            "hp": hp,
            "zone": zone,
            "pos": [round(px, 2), round(pz, 2)],
            "outfit_archetype": outfit_arch,
            "weapon_archetype": weapon_arch,
            "ai_personality_prompt": prompt,
            "greeting": greeting,
            "quest_hook": quest_hook,
            "ambient_rumor": rumor,
            "creator_id": safe_actor,
            "world_id": wid,
            "is_custom": True,
        }
        rec["merkle_id"] = _merkle_id(rec)
        self.custom_npcs.setdefault(wid, []).append(rec)
        self._save_custom()
        return {"ok": True, "status": 200, "world_id": wid, "npc": rec}

    def delete_custom_npc(
        self,
        world_id: str,
        npc_id: str,
        *,
        actor_role: str = "owner",
    ) -> dict[str, Any]:
        role_actor = str(actor_role or "member").strip().lower()
        if role_actor not in CREATOR_NPC_ROLES:
            return {"ok": False, "status": 403, "error": "creator_role_required"}
        wid = str(world_id or "aethergate_frontier").strip() or "aethergate_frontier"
        cur = self.custom_npcs.get(wid, [])
        kept = [n for n in cur if n.get("npc_id") != npc_id]
        if len(kept) == len(cur):
            return {"ok": False, "status": 404, "error": "custom_npc_not_found"}
        self.custom_npcs[wid] = kept
        self._save_custom()
        return {"ok": True, "status": 200, "world_id": wid, "deleted_npc_id": npc_id}


_SINGLETON: NpcCastStore | None = None


def get_npc_cast_store() -> NpcCastStore:
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = NpcCastStore()
    return _SINGLETON


# ---------------------------------------------------------------------------
# Hard Self-Test (WrongAcc == 0)
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    # 1. GPU-1 and frozen baseline refusal
    gpu1_ok = base_ok = False
    try:
        assert_safe_text("deploy on cuda:1 cere-t4")
    except NpcCastSafetyError:
        gpu1_ok = True
    try:
        assert_safe_path(Path("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json"))
    except NpcCastSafetyError:
        base_ok = True
    checks["gpu1_and_baseline_refused"] = gpu1_ok and base_ok
    if not checks["gpu1_and_baseline_refused"]:
        wrong_acc += 1

    with tempfile.TemporaryDirectory(prefix="cere_npc_cast_") as td:
        st = NpcCastStore(Path(td))
        sm = st.summary()

        # 2. 32 unique starter NPCs (8 per theme x 4 themes) with valid voices & roles
        vol_ok = (
            len(STARTER_NPCS) == 32
            and len(STARTER_NPC_BY_ID) == 32
            and all(sm["by_theme"][t] == 8 for t in VALID_THEMES)
            and all(n["kokoro_voice"] in VALID_VOICES and n["role"] in VALID_ROLES and n["rig_preset"] in VALID_RIGS for n in STARTER_NPCS)
        )
        checks["starter_32_npcs_8_per_theme_valid"] = vol_ok
        if not vol_ok:
            wrong_acc += 1

        # 3. World theme filtering (Fantasy world gets 8 Fantasy NPCs; Racing world gets 8 Racing NPCs)
        f_list = st.list_world_npcs("aethergate_frontier", allowed_themes=["high_fantasy", "universal"])
        r_list = st.list_world_npcs("sunset_speedway", allowed_themes=["modern_racing", "universal"])
        z_list = st.list_world_npcs("zen_sanctuary", allowed_themes=["zen_historical", "universal"])
        checks["world_theme_filtering_accurate"] = (
            f_list["starter_count"] == 8 and all(n["theme"] == "high_fantasy" for n in f_list["npcs"])
            and r_list["starter_count"] == 8 and all(n["theme"] == "modern_racing" for n in r_list["npcs"])
            and z_list["starter_count"] == 8 and all(n["theme"] == "zen_historical" for n in z_list["npcs"])
        )
        if not checks["world_theme_filtering_accurate"]:
            wrong_acc += 1

        # 4. Creator NPC Forge RBAC + XSS escaping + reload persistence + deletion
        c_deny = st.create_custom_npc("aethergate_frontier", {"name": "Rogue", "role": "merchant"}, actor_role="member")
        c_ok = st.create_custom_npc(
            "aethergate_frontier",
            {
                "name": "<script>Elara</script> Moonblade",
                "title": "Rift Guide",
                "role": "quest_giver",
                "rig_preset": "lyra",
                "kokoro_voice": "af_heart",
                "primary_hex": "#38bdf8",
                "accent_hex": "#fde047",
                "ai_personality_prompt": "Warm tactical guide.",
            },
            actor_id="@cklaus",
            actor_role="contributor",
        )
        st2 = NpcCastStore(Path(td))
        cid = c_ok["npc"]["npc_id"] if c_ok.get("ok") else ""
        listed = st2.list_world_npcs("aethergate_frontier", allowed_themes=["high_fantasy", "universal"], q="Elara")
        d_deny = st2.delete_custom_npc("aethergate_frontier", cid, actor_role="member")
        d_ok = st2.delete_custom_npc("aethergate_frontier", cid, actor_role="owner")
        st3 = NpcCastStore(Path(td))
        after_del = st3.list_world_npcs("aethergate_frontier", allowed_themes=["high_fantasy", "universal"], q="Elara")
        checks["creator_npc_forge_rbac_xss_persist_delete"] = (
            (not c_deny["ok"]) and c_deny["status"] == 403
            and c_ok["ok"] and "<script>" not in c_ok["npc"]["name"]
            and listed["custom_count"] == 1
            and (not d_deny["ok"]) and d_deny["status"] == 403
            and d_ok["ok"]
            and after_del["custom_count"] == 0
        )
        if not checks["creator_npc_forge_rbac_xss_persist_delete"]:
            wrong_acc += 1

    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "starter_total": len(STARTER_NPCS),
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld 32-NPC Theme Cast & Creator NPC Forge")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.summary:
        print(json.dumps(get_npc_cast_store().summary(), indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
