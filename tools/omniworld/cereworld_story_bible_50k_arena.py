#!/usr/bin/env python3
"""CereWorld — 50,000-Word Modular AAA Story Bible Arena & 4-Way Blind Jury.

Enables Mel (fusen-local, Qwen4-35B-A3B 262K ctx) and the 3 frontier Council
models (Neon, Fable 5.2, Astra 6.3) to independently author full ~50,000-word
Tier-2 AAA Story Bibles for `aethergate_frontier` (zero mid-sentence truncation,
canon-locked across 10 chapters / 21 modular sections, checkpointed to disk),
then blindly critique and rank all 4 Bibles across 10 randomized chapter jury
rounds and harvest Narrative Taste DPO pairs.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable
import urllib.request

SCHEMA = "cereworld.story_bible_50k_arena.v1"
ROUTER_BASE = "http://127.0.0.1:18496"
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/world_story_bibles/duel_aethergate_50k")
DEFAULT_DPO_PATH = Path("/var/lib/axon-forge/trainloop-intake/cereworld_story_bible_50k_dpo.jsonl")
DEFAULT_ORIG_BIBLE = Path("/var/lib/axon-forge/world_story_bibles/aethergate_frontier_story_bible.md")

AUTHORS: tuple[str, ...] = ("mel", "neon", "fable_5_2", "astra_6_3")

# 21 modular parts: Stage 0 Canon Lock (~2,000w) + 10 Chapters x 2 parts (~2,450w each) = ~51,000w
BIBLE_50K_PARTS: list[dict[str, Any]] = [
    {
        "part_id": "00_canon_lock",
        "chapter": 0,
        "chapter_title": "Master Canon Lock & Architecture",
        "section_title": "Master Canon Lock: Title, Ambiguity Blueprint, Dates, 25-NPC Registry & 9 Clues",
        "target_words": 2000,
        "min_words": 1650,
        "brief": (
            "Establish your unbreakable Master Canon Lock for `aethergate_frontier`: "
            "(1) Your proposed blockbuster title, core theme, and emotional fantasy; "
            "(2) The exact three-way ambiguous drought mystery (natural/rift stress + Ironhaven's culpability + Riverwatch's culpability, zero cartoon villain); "
            "(3) Exact 400-year anchor dates for the Aqueduct treaty and recent drought onset; "
            "(4) Master Registry of 25 named NPCs across Tiers 1-4 (must include Sable Ironhand, Captain Vaelor, Magistrate Corvus, a Riverwatch Guildmistress, Odile & Pell, Rift Archivist, Tavern Keeper, Lockmaster, Ferryman, plus 15 named citizens/craftspeople) with 1-line secret & voice cadence each; "
            "(5) Exact list of 9 discoverable physical world clues (zero villain monologues); "
            "(6) The irreversible Lv.25 faction split (two equally agonizing human + map scars) and 6 canon walk-in interiors."
        ),
    },
    # Chapter 1 (~5,000w)
    {
        "part_id": "01a_world_geography",
        "chapter": 1,
        "chapter_title": "World Vision, Geography & The Twin Towns",
        "section_title": "1A. Valley Topology, Aqueduct Engineering & Micro-Climates",
        "target_words": 2500,
        "min_words": 2150,
        "brief": (
            "Write the complete geographical, hydrological, and architectural atlas of the Aethergate valley: "
            "the glacial headwaters and Spire fracture, the 400-year limestone aqueduct arches, sluice houses, weir gates, "
            "cistern rings, cracked canal beds with mineral tide-marks, surrounding uplands, visual lighting/color pillars, "
            "and adaptive orchestral/foley musical pillars across drought vs. restored states."
        ),
    },
    {
        "part_id": "01b_twin_towns_life",
        "chapter": 1,
        "chapter_title": "World Vision, Geography & The Twin Towns",
        "section_title": "1B. Ironhaven vs. Riverwatch: Districts, Economy & Daily Sensory Life",
        "target_words": 2500,
        "min_words": 2150,
        "brief": (
            "Contrast Ironhaven (basalt forge-guild terraces, cooling troughs, ration bells, Lamplighter Row) and "
            "Riverwatch (timber mill-charter piers, dry waterwheels, grain barges, dockside taverns) street by street. "
            "Detail 24-hour citizen routines, water-rationing politics, smells/sounds, food, clothing silhouettes, "
            "and 4 overheard street vignettes showing quiet resentment simmering before violence."
        ),
    },
    # Chapter 2 (~5,000w)
    {
        "part_id": "02a_timeline_history",
        "chapter": 2,
        "chapter_title": "400-Year Master Timeline, Secret History & World Rules",
        "section_title": "2A. Four Centuries of Water, Treaties & Public Myth vs. Secret History",
        "target_words": 2500,
        "min_words": 2150,
        "brief": (
            "Chronicle the exact 400-year Master Timeline separating Public Myth (what schoolbooks and guild heralds teach) "
            "from Secret History (what actually happened in the masonry, ledgers, and treaties): the founding Compact, "
            "the First Dry Winter, the Rift Spire hairline crack, the last 18 months of quiet gauge tampering, "
            "and why both towns carry genuine historical grievances."
        ),
    },
    {
        "part_id": "02b_rules_slang_laws",
        "chapter": 2,
        "chapter_title": "400-Year Master Timeline, Secret History & World Rules",
        "section_title": "2B. Hard Laws of Aether, Guild Charters, Economics & Valley Lexicon",
        "target_words": 2500,
        "min_words": 2150,
        "brief": (
            "Codify the unbreakable world rules so writers and AI NPCs never break canon: "
            "(1) Exact physics, sensory tells, and physical costs of Aether / Rift magic (what it CANNOT do); "
            "(2) Water-rights jurisprudence, forge-guild vs. mill-charter seals, contraband trade & debt; "
            "(3) A 40-entry Valley Lexicon of authentic idioms, insults, measurements, tavern toasts, and naming conventions."
        ),
    },
    # Chapter 3 (~5,000w)
    {
        "part_id": "03a_act1_cold_open",
        "chapter": 3,
        "chapter_title": "Act I (Lv.1-20): Cold Open, Arrival & First Clues",
        "section_title": "3A. The 60-Second Peak-Fantasy Cold Open & Arrival in Ironhaven",
        "target_words": 2500,
        "min_words": 2150,
        "brief": (
            "Choreograph the playable 60-second Cold Open beat by beat (camera, sound, combat parry against a Rift Wraith, "
            "Sable Ironhand's flare, collapsing parapet, a single subliminal visual clue in the water below), followed by "
            "Lv.1-10 arrival flow through Sable's Runic Forge, the Tavern Hearth, and the Bazaar toll heist."
        ),
    },
    {
        "part_id": "03b_act1_first_clues",
        "chapter": 3,
        "chapter_title": "Act I (Lv.1-20): Cold Open, Arrival & First Clues",
        "section_title": "3B. Act I Investigation Arc (Lv.10-20): Physical Clues 1-4 & Early Mercy Choices",
        "target_words": 2500,
        "min_words": 2150,
        "brief": (
            "Design the Lv.10-20 Act I investigation where the player discovers the first 4 physical world clues in any order "
            "(with zero hand-holding popups), meets Pell/Odile and Magistrate Corvus under ordinary everyday pressure, "
            "and makes a seemingly small Act I mercy or enforcement choice that will echo brutally in Act III."
        ),
    },
    # Chapter 4 (~5,000w)
    {
        "part_id": "04a_act2_deep_mystery",
        "chapter": 4,
        "chapter_title": "Act II (Lv.20-50): The 9-Clue Mystery & Irreversible Split",
        "section_title": "4A. Clues 5-9, Epistemic Ambiguity & Non-Handholding Journal Design",
        "target_words": 2500,
        "min_words": 2150,
        "brief": (
            "Detail physical clues 5 through 9 across sluice tunnels, forge ledgers, mill docks, and rift vents. "
            "Show exactly how the player's evidence board records raw contradictions without ever stating a neat conclusion, "
            "and script how Corvus, Vaelor, and the Riverwatch Guildmistress each react differently depending on which clues "
            "you present (zero villain confession monologues)."
        ),
    },
    {
        "part_id": "04b_act2_faction_split",
        "chapter": 4,
        "chapter_title": "Act II (Lv.20-50): The 9-Clue Mystery & Irreversible Split",
        "section_title": "4B. The Irreversible Lv.25 Faction Split & Balanced Human/Map Scars",
        "target_words": 2500,
        "min_words": 2150,
        "brief": (
            "Architect the irreversible Lv.25 choice and Lv.26-50 fallout. Make BOTH paths emotionally balanced and agonizing "
            "(no obvious 'good' vs 'bad' option): on each branch, specify the exact named personal loss, permanent 3D world-map "
            "scar, shifted NPC alliances, altered companion loyalty, and how Lv.26-50 escalates political pressure toward the Spire."
        ),
    },
    # Chapter 5 (~5,000w)
    {
        "part_id": "05a_act3_drake_reckoning",
        "chapter": 5,
        "chapter_title": "Act III (Lv.50-100): Obsidian Drake, Aqueduct Reckoning & Endgame",
        "section_title": "5A. Act III Climax: The Obsidian Drake Choreography & Aqueduct Mutation",
        "target_words": 2500,
        "min_words": 2150,
        "brief": (
            "Detail the Lv.50-75 climax at the Rift Spire & Obsidian Arena: why the Obsidian Drake is bound to the aqueduct's "
            "fracture (ecological/mythic truth, not random monster), its 3-phase boss choreography, arena transitions, parry/riposte "
            "narrative tells, and the exact playable spectacle when community/player action restores water across the scarred canal."
        ),
    },
    {
        "part_id": "05b_endgame_ng_plus",
        "chapter": 5,
        "chapter_title": "Act III (Lv.50-100): Obsidian Drake, Aqueduct Reckoning & Endgame",
        "section_title": "5B. Act I->III Callbacks, Post-Water Politics & Lv.50-100 Endgame / NG+",
        "target_words": 2500,
        "min_words": 2150,
        "brief": (
            "Write the bittersweet, unvarnished aftermath once water returns (the valley still remembers what you cost it): "
            "specific Act I -> Act III character callbacks for both Lv.25 branches, Lv.75-100 Pantheon/Boss-Rush lore justification, "
            "new water-treaty tensions, and what changes on NG+ when the player already knows the secret history."
        ),
    },
    # Chapter 6 (~5,000w)
    {
        "part_id": "06a_tier1_cast_dossiers",
        "chapter": 6,
        "chapter_title": "Deep Character Dossiers & Voice DNA",
        "section_title": "6A. Tier-1 Co-Leads & Companions (5 Deep Dossiers + Voice Sheets)",
        "target_words": 2500,
        "min_words": 2150,
        "brief": (
            "Write full AAA character dossiers for 5 Tier-1 characters (Sable Ironhand, Captain Vaelor, Magistrate Corvus, "
            "the Riverwatch Guildmistress, and your second Recruitable Companion). For each include: physical tells, "
            "core psychological wound, moral code & blind spot, secret they hide from the player, relationship web, "
            "Voice DNA (sentence rhythm, favorite metaphors, taboo words they NEVER say), and 6 bespoke in-character sample lines."
        ),
    },
    {
        "part_id": "06b_tier2_cast_dossiers",
        "chapter": 6,
        "chapter_title": "Deep Character Dossiers & Voice DNA",
        "section_title": "6B. Tier-2/3 Pivotal Cast & Hub Hosts (10 Character Dossiers + Voice Sheets)",
        "target_words": 2500,
        "min_words": 2150,
        "brief": (
            "Write vivid dossiers for 10 key valley figures (Odile, Pell, the Rift Archivist, Tavern Hearth Keeper, "
            "Aqueduct Lockmaster, Riverwatch Ferryman, Forge Apprentice, Apothecary, Bazaar Toll Clerk, and Caravan Cartographer). "
            "Include what each character sees from their post, how their dialogue shifts across Act I -> Act II Scar -> Act III, "
            "and 3 sharp Voice DNA lines each."
        ),
    },
    # Chapter 7 (~5,000w)
    {
        "part_id": "07a_signature_scenes",
        "chapter": 7,
        "chapter_title": "Signature Dramatic Scenes & Companion Banter",
        "section_title": "7A. Eight Full Playable Dramatic Scenes (Pure Subtext, Zero Monologues)",
        "target_words": 2500,
        "min_words": 2150,
        "brief": (
            "Script 8 full multi-turn playable dramatic scenes across Acts I-III (with camera framing, physical blocking, "
            "silences, and player dialogue options): including the forge introduction, Corvus's half-ration tea meeting, "
            "the Lv.25 confrontation, both branch aftermath scenes, and the Act III callback with Pell. "
            "Enforce strict subtext — characters dodge, deflect, and reveal truth through objects rather than exposition."
        ),
    },
    {
        "part_id": "07b_companion_banter",
        "chapter": 7,
        "chapter_title": "Signature Dramatic Scenes & Companion Banter",
        "section_title": "7B. Twenty Multi-Biome Companion Banter Exchanges & Combat/Campfire Barks",
        "target_words": 2500,
        "min_words": 2150,
        "brief": (
            "Write 20 distinct, witty, emotionally layered companion banter exchanges (3-6 turns each) triggered while exploring "
            "the aqueduct, bazaar, catacomb overlook, burned wharf / shuttered row, tavern hearth, and campfire — plus "
            "reactive combat parry, player-death/revive, weather, and Day-2 memory callback barks that avoid forced quips."
        ),
    },
    # Chapter 8 (~5,000w)
    {
        "part_id": "08a_quests_lv1_to_50",
        "chapter": 8,
        "chapter_title": "Complete 40-Quest Catalog (Lv.1-100)",
        "section_title": "8A. Bespoke Quests 1-20 (Lv.1-50: Arrival, Clues, Faction Friction & Split)",
        "target_words": 2500,
        "min_words": 2150,
        "brief": (
            "Author full quest design sheets for Bespoke Quests 01 through 20 (Lv.1-50). Every quest must specify: "
            "Title, Level Band, Quest Giver & Physical Trigger Prop, Core Objective (no lazy fetch loops), "
            "Clue/Theme tie-in, Branching Choice & Failure State (what happens if you walk away or lie), and World-State/Reward impact."
        ),
    },
    {
        "part_id": "08b_quests_lv51_to_100",
        "chapter": 8,
        "chapter_title": "Complete 40-Quest Catalog (Lv.1-100)",
        "section_title": "8B. Bespoke Quests 21-40 (Lv.51-100: Aftermath, Rift Mastery & Prestige)",
        "target_words": 2500,
        "min_words": 2150,
        "brief": (
            "Author full quest design sheets for Bespoke Quests 21 through 40 (Lv.51-100): post-split reconciliation or reprisal, "
            "companion personal reckonings, deep aqueduct restoration engineering, Obsidian Drake prelude, and Lv.80-100 "
            "endgame hunts with zero grind filler, concrete failure states, and lasting town reactions."
        ),
    },
    # Chapter 9 (~5,000w)
    {
        "part_id": "09a_items_lore_50",
        "chapter": 9,
        "chapter_title": "50 Elden-Ring Item Lores, Walk-In Interiors & Landmark Atlas",
        "section_title": "9A. All 50 Bespoke Items: Material Craft & Contradictory Lore Descriptions",
        "target_words": 2500,
        "min_words": 2150,
        "brief": (
            "Write all 50 bespoke Aethergate items (weapons, armor, relics, keys, ration tokens, forged seals, craft charms) "
            "in crisp Elden-Ring style: 1-line tactile visual/mechanical identity + 35-55 words of literary item lore that "
            "quietly reveals pieces of secret history and contradicts official Ironhaven/Riverwatch propaganda."
        ),
    },
    {
        "part_id": "09b_interiors_landmarks",
        "chapter": 9,
        "chapter_title": "50 Elden-Ring Item Lores, Walk-In Interiors & Landmark Atlas",
        "section_title": "9B. Six Walk-In Furnished Interiors & Environmental Storytelling Prop Atlas",
        "target_words": 2500,
        "min_words": 2150,
        "brief": (
            "Design all 6 walk-in 3D interiors (Sable's Runic Forge, Tavern Hearth, Magistrate's Vault/Office, Riverwatch Millhouse, "
            "Aqueduct Sluice Chamber, Rift Observatory) plus 8 major exterior landmarks: exact architectural mood, lighting, "
            "indoor reverb/acoustics, 5 environmental storytelling props per room, and how each room mutates across Acts I-III."
        ),
    },
    # Chapter 10 (~5,000w)
    {
        "part_id": "10a_bestiary_ecology",
        "chapter": 10,
        "chapter_title": "Bestiary Ecology, Tabletop Culture & AI NPC Canon Guard",
        "section_title": "10A. Illustrated Bestiary, Food-Chain Ecology & Boss Mythos",
        "target_words": 2500,
        "min_words": 2150,
        "brief": (
            "Build the complete valley Bestiary (12 creatures/factions + 3 elite minibosses + Obsidian Drake): "
            "ecological niche, how the drought displaced their migration/hunting patterns, combat telegraph & parry rhythm, "
            "elemental vulnerabilities, loot drop logic, and folkloric names Ironhaven vs. Riverwatch locals use for them."
        ),
    },
    {
        "part_id": "10b_tabletop_ai_canon_guard",
        "chapter": 10,
        "chapter_title": "Bestiary Ecology, Tabletop Culture & AI NPC Canon Guard",
        "section_title": "10B. Tavern Tabletop Culture, Live AI NPC Canon-Guard Rules & RAG Index",
        "target_words": 2500,
        "min_words": 2150,
        "brief": (
            "Detail (1) Aethergate's cozy social loops (carved basalt Chess & Checkers at the Tavern Hearth, dice traditions, "
            "water-bell vigils, local festivals); (2) Strict Anti-Contradiction Canon Guard (`p_contra == 0`) — 25 inviolable "
            "truth assertions, per-NPC knowledge boundaries (who knows what in Act I vs. Act III), and prompt-injection/anachronism "
            "refusal rules so live AI NPCs never break immersion."
        ),
    },
]


def count_words(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9']+", str(text or "")))


def ends_cleanly(text: str) -> bool:
    s = (text or "").rstrip()
    if not s:
        return False
    # Strip trailing markdown emphasis/brackets/quotes to inspect terminal punctuation
    stripped = s.rstrip("*_`])}\"'\u201d\u2019")
    if not stripped:
        return False
    return stripped[-1] in ".!?:;" or s.endswith("---")


_REPETITION_LOOP_RE = re.compile(r"\b([A-Za-z]{3,})(?:\s+\1){5,}\b", re.I)


def has_repetition_loop(text: str) -> bool:
    return bool(_REPETITION_LOOP_RE.search(str(text or "")))


def clean_model_prose(text: str) -> str:
    s = str(text or "")
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S | re.I)
    s = re.sub(r"^\s*FINAL_ANSWER:\s*", "", s, flags=re.I)
    m = _REPETITION_LOOP_RE.search(s)
    if m:
        s = s[: m.start()].rstrip()
    # Remove any stray CLI spinner artifacts
    lines = [ln for ln in s.splitlines() if ln.strip() not in ("Working...", "Thinking...")]
    return "\n".join(lines).strip()


def extract_json_object(text: str) -> dict[str, Any]:
    s = clean_model_prose(text)
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    m = re.search(r"\{.*\}", s, re.S)
    if not m:
        return {}
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def build_mel_request_spec(
    prompt: str,
    *,
    system_prompt: str,
    max_tokens: int = 6144,
    temperature: float = 0.72,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Build Mel's zero-truncation fusen-local payload & strict headers."""
    payload: dict[str, Any] = {
        "model": "fusen-local",
        "temperature": temperature,
        "max_tokens": int(max_tokens),
        "repetition_penalty": 1.07,
        "presence_penalty": 0.20,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
    }
    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "X-Fusen-Strict-Max-Tokens": "1",
        "X-Fusen-Adaptive-Budget": "0",
    }
    return payload, headers


def call_mel(
    prompt: str,
    *,
    system_prompt: str = "You are a master AAA RPG narrative director and story bible author. Write rich, specific, cliché-free prose with zero meta-commentary.",
    max_tokens: int = 6144,
    temperature: float = 0.72,
    timeout_s: int = 240,
) -> tuple[bool, str, str, float]:
    t0 = time.perf_counter()
    payload, headers = build_mel_request_spec(
        prompt, system_prompt=system_prompt, max_tokens=max_tokens, temperature=temperature
    )
    try:
        req = urllib.request.Request(
            f"{ROUTER_BASE}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            body = json.loads(r.read().decode("utf-8"))
        ch = (body.get("choices") or [{}])[0]
        raw = str((ch.get("message") or {}).get("content") or "")
        finish = str(ch.get("finish_reason") or "stop")
        txt = clean_model_prose(raw)
        return bool(txt), txt, finish, round(time.perf_counter() - t0, 2)
    except Exception as exc:
        return False, f"ERROR: {exc}", "error", round(time.perf_counter() - t0, 2)


def call_neon(
    prompt: str,
    *,
    effort: str = "medium",
    timeout_s: int = 240,
) -> tuple[bool, str, str, float]:
    t0 = time.perf_counter()
    payload = {
        "prompt": prompt,
        "effort": effort,
        "reason": "cereworld_story_bible_50k_arena",
        "timeout_s": timeout_s,
    }
    try:
        req = urllib.request.Request(
            f"{ROUTER_BASE}/v1/fusen/escalate_agy",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout_s + 20) as r:
            body = json.loads(r.read().decode("utf-8"))
        txt = clean_model_prose(str(body.get("response") or body.get("text") or body.get("content") or ""))
        return bool(txt), txt, "stop", round(time.perf_counter() - t0, 2)
    except Exception as exc:
        return False, f"ERROR: {exc}", "error", round(time.perf_counter() - t0, 2)


def call_omp(model_id: str, prompt: str, *, timeout_s: int = 480) -> tuple[bool, str, str, float]:
    t0 = time.perf_counter()
    try:
        res = subprocess.run(
            ["omp", "-p", "--no-session", "--no-tools", "--model", model_id, prompt],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        txt = clean_model_prose(res.stdout or "")
        if res.returncode != 0 and not txt:
            return False, f"ERROR rc={res.returncode}: {(res.stderr or '')[:300]}", "error", round(time.perf_counter() - t0, 2)
        return bool(txt), txt, "stop", round(time.perf_counter() - t0, 2)
    except Exception as exc:
        return False, f"ERROR: {exc}", "error", round(time.perf_counter() - t0, 2)


def call_author(author: str, prompt: str, *, for_judging: bool = False) -> tuple[bool, str, str, float]:
    if author == "mel":
        return call_mel(
            prompt,
            max_tokens=2048 if for_judging else 6144,
            temperature=0.22 if for_judging else 0.72,
        )
    if author == "neon":
        return call_neon(prompt, effort="medium")
    if author == "fable_5_2":
        return call_omp("claude-fable-5-2", prompt)
    if author == "astra_6_3":
        return call_omp("gpt-6.3-astra", prompt)
    raise ValueError(f"Unknown author: {author}")


def stitch_continuation(base: str, cont: str) -> str:
    """Append continuation cleanly without duplicating overlapping boundary text."""
    b = (base or "").rstrip()
    c = (cont or "").lstrip()
    if not b:
        return c
    if not c:
        return b
    # Check up to 160 chars of boundary overlap
    max_ov = min(160, len(b), len(c))
    for k in range(max_ov, 18, -1):
        if b[-k:] == c[:k]:
            return b + c[k:]
    if ends_cleanly(b):
        return b + "\n\n" + c
    # Mid-sentence stitch: add space if neither side has whitespace
    sep = "" if (b.endswith("-") or c.startswith((",", ".", ";", ":", "!", "?"))) else " "
    return b + sep + c


def write_section_with_continuation(
    author: str,
    prompt: str,
    *,
    min_words: int = 2100,
    target_words: int = 2500,
    max_continuations: int = 3,
    caller: Callable[[str, str], tuple[bool, str, str, float]] | None = None,
) -> dict[str, Any]:
    """Generate a single long-form section and seamlessly continue on truncation or under-length."""
    fn = caller or (lambda a, p: call_author(a, p, for_judging=False))
    total_wall = 0.0
    text = ""
    continuations_used = 0
    last_finish = "stop"

    # Initial attempt with 1 retry on transport error
    for attempt in range(2):
        ok, chunk, finish, dt = fn(author, prompt)
        total_wall += dt
        last_finish = finish
        if ok and not chunk.startswith("ERROR:"):
            text = chunk
            break
        time.sleep(2.0)

    if not text:
        return {
            "ok": False,
            "text": "",
            "words": 0,
            "ends_clean": False,
            "continuations": 0,
            "wall_s": round(total_wall, 2),
            "finish_reason": last_finish,
        }

    while continuations_used < max_continuations:
        wc = count_words(text)
        clean_end = ends_cleanly(text)
        if wc >= min_words and clean_end and last_finish != "length":
            break
        remaining = max(550, target_words - wc)
        tail = text[-1200:]
        if not clean_end or last_finish == "length":
            cont_prompt = (
                f"You were writing a section of a 50,000-word AAA Story Bible and stopped mid-passage.\n"
                f"Continue IMMEDIATELY from the exact final words below — do NOT repeat prior paragraphs, "
                f"do NOT add meta-commentary. Finish the interrupted thought and expand with ~{remaining} more words "
                f"of concrete, vivid, playable detail until the section concludes cleanly.\n\n"
                f"EXACT TAIL TO CONTINUE FROM:\n\"\"\"\n{tail}\n\"\"\""
            )
        else:
            cont_prompt = (
                f"The Story Bible section below is currently {wc} words, short of the {target_words}-word AAA depth target.\n"
                f"Do NOT repeat or rewrite what is already written. Seamlessly add ~{remaining} MORE words of concrete "
                f"environmental details, named local voices, mechanical tie-ins, and subtext-rich micro-scenes continuing "
                f"directly after the final paragraph below, ending on a clean concluding sentence.\n\n"
                f"ORIGINAL SECTION BRIEF:\n{prompt[:900]}\n\n"
                f"FINAL PARAGRAPH ALREADY WRITTEN:\n\"\"\"\n{tail}\n\"\"\""
            )
        ok_c, chunk_c, finish_c, dt_c = fn(author, cont_prompt)
        total_wall += dt_c
        continuations_used += 1
        last_finish = finish_c
        if ok_c and chunk_c and not chunk_c.startswith("ERROR:"):
            text = stitch_continuation(text, chunk_c)
        else:
            break

    return {
        "ok": bool(text),
        "text": text,
        "words": count_words(text),
        "ends_clean": ends_cleanly(text),
        "continuations": continuations_used,
        "wall_s": round(total_wall, 2),
        "finish_reason": last_finish,
    }


def _build_part_prompt(part: dict[str, Any], orig_bible_excerpt: str, canon_lock_text: str) -> str:
    if part["part_id"] == "00_canon_lock":
        return (
            f"You are authoring a full **50,000-word Tier-2 AAA Story Bible** for CereWorld's heroic fantasy RPG "
            f"`aethergate_frontier` (40 bespoke quests, 50 bespoke items, 6 walk-in interiors, Lv.1->100).\n"
            f"This is **Stage 0: {part['section_title']}** (~{part['target_words']} words).\n\n"
            f"HARD CRAFT STANDARDS:\n"
            f"- Zero villain confession monologues; the drought must be genuinely multi-causal and evidence-driven.\n"
            f"- Zero cliché RPG brochure-speak ('embark on an epic journey', 'ancient evil awakens').\n"
            f"- Both sides of the Lv.25 irreversible split must carry equally painful named human + 3D map costs.\n"
            f"- Every fact you establish here becomes your UNBREAKABLE CANON across all 10 chapters.\n\n"
            f"EXISTING WORLD SCAFFOLDING TO ELEVATE:\n{orig_bible_excerpt[:3200]}\n\n"
            f"SECTION BRIEF:\n{part['brief']}\n\n"
            f"Write roughly {part['target_words']} words in clean Markdown. No preamble, no meta-commentary."
        )
    return (
        f"You are authoring **Chapter {part['chapter']}: {part['chapter_title']} — {part['section_title']}** "
        f"of your 50,000-word Tier-2 AAA Story Bible for `aethergate_frontier`.\n"
        f"Target length for THIS section: **~{part['target_words']} words** (minimum {part['min_words']} words).\n\n"
        f"YOUR UNBREAKABLE MASTER CANON LOCK (stay 100% consistent with every name, date, rule, and clue below):\n"
        f"```markdown\n{canon_lock_text[:9500]}\n```\n\n"
        f"SECTION BRIEF:\n{part['brief']}\n\n"
        f"HARD CRAFT RULES:\n"
        f"- Write full, vivid, playable AAA design prose and concrete dialogue/clue/quest specifics — NEVER bullet-point stubs or placeholders.\n"
        f"- Show truth through physical objects, ledgers, wounds, and subtext rather than exposition dumps.\n"
        f"- Start directly with `### {part['section_title']}` and write ~{part['target_words']} words ending cleanly."
    )


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def generate_author_bible_50k(
    author: str,
    *,
    out_dir: Path,
    orig_bible_excerpt: str,
    chapters_filter: set[int] | None = None,
    workers: int | None = None,
    caller: Callable[[str, str], tuple[bool, str, str, float]] | None = None,
) -> dict[str, Any]:
    """Generate (or resume) all sections of one author's 50,000-word Story Bible."""
    author_dir = out_dir / author
    author_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stage 0: Canon Lock (must complete first so all 10 chapters stay 100% consistent)
    canon_part = BIBLE_50K_PARTS[0]
    canon_path = author_dir / f"{canon_part['part_id']}.md"
    part_meta: dict[str, Any] = {}
    if canon_path.exists() and count_words(canon_path.read_text(encoding="utf-8")) >= canon_part["min_words"]:
        canon_text = canon_path.read_text(encoding="utf-8")
        part_meta[canon_part["part_id"]] = {"cached": True, "words": count_words(canon_text), "ends_clean": ends_cleanly(canon_text)}
        print(f"  [CACHED] {author:10s} | {canon_part['part_id']:28s} | {count_words(canon_text):5d}w", flush=True)
    else:
        p0 = _build_part_prompt(canon_part, orig_bible_excerpt, "")
        res0 = write_section_with_continuation(
            author, p0, min_words=canon_part["min_words"], target_words=canon_part["target_words"], caller=caller
        )
        canon_text = res0["text"]
        if canon_text:
            _atomic_write(canon_path, canon_text)
        part_meta[canon_part["part_id"]] = {k: v for k, v in res0.items() if k != "text"}
        print(
            f"  [WRITE ] {author:10s} | {canon_part['part_id']:28s} | {res0['words']:5d}w | "
            f"cont={res0['continuations']} | clean={res0['ends_clean']} | {res0['wall_s']}s",
            flush=True,
        )

    # 2. Remaining parts (Chapters 1..10) in parallel per author
    target_parts = [
        p for p in BIBLE_50K_PARTS[1:]
        if chapters_filter is None or int(p["chapter"]) in chapters_filter
    ]
    n_workers = workers if workers is not None else (2 if author == "mel" else 3)

    def _run_part(part: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        ppath = author_dir / f"{part['part_id']}.md"
        if ppath.exists():
            existing = ppath.read_text(encoding="utf-8")
            ew = count_words(existing)
            if ew >= part["min_words"] and ends_cleanly(existing):
                print(f"  [CACHED] {author:10s} | {part['part_id']:28s} | {ew:5d}w", flush=True)
                return part["part_id"], {"cached": True, "words": ew, "ends_clean": True}
        prompt = _build_part_prompt(part, orig_bible_excerpt, canon_text)
        res = write_section_with_continuation(
            author, prompt, min_words=part["min_words"], target_words=part["target_words"], caller=caller
        )
        if res["text"]:
            _atomic_write(ppath, res["text"])
        print(
            f"  [WRITE ] {author:10s} | {part['part_id']:28s} | {res['words']:5d}w | "
            f"cont={res['continuations']} | clean={res['ends_clean']} | {res['wall_s']}s",
            flush=True,
        )
        return part["part_id"], {k: v for k, v in res.items() if k != "text"}

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(_run_part, part) for part in target_parts]
        for fut in as_completed(futs):
            pid, meta = fut.result()
            part_meta[pid] = meta

    # 3. Assemble full Bible markdown + chapter files
    assembled_chunks = [f"# AETHERGATE FRONTIER — 50,000-WORD AAA STORY BIBLE (Author: {author})\n"]
    chapters_out: dict[int, str] = {}
    if canon_path.exists():
        assembled_chunks.append(f"\n## Chapter 0: Master Canon Lock\n\n{canon_path.read_text(encoding='utf-8').strip()}\n")

    chapter_nums = sorted({int(p["chapter"]) for p in target_parts})
    truncated_parts: list[str] = []
    for ch_num in chapter_nums:
        ch_parts = [p for p in target_parts if int(p["chapter"]) == ch_num]
        ch_title = ch_parts[0]["chapter_title"]
        ch_buf = [f"## Chapter {ch_num}: {ch_title}\n"]
        for p in ch_parts:
            pp = author_dir / f"{p['part_id']}.md"
            txt = pp.read_text(encoding="utf-8").strip() if pp.exists() else ""
            if not ends_cleanly(txt):
                truncated_parts.append(p["part_id"])
            ch_buf.append(txt)
        ch_md = "\n\n".join(ch_buf).strip() + "\n"
        chapters_out[ch_num] = ch_md
        _atomic_write(author_dir / f"chapter_{ch_num:02d}.md", ch_md)
        assembled_chunks.append("\n" + ch_md)

    full_md = "\n".join(assembled_chunks).strip() + "\n"
    full_path = out_dir / f"bible_{author}_50k.md"
    _atomic_write(full_path, full_md)
    total_words = count_words(full_md)
    return {
        "author": author,
        "bible_path": str(full_path),
        "total_words": total_words,
        "chapters_count": len(chapters_out),
        "truncated_parts": truncated_parts,
        "zero_truncation": len(truncated_parts) == 0,
        "parts": part_meta,
    }


def make_blind_shuffle(authors: list[str], seed: int) -> tuple[dict[str, str], dict[str, str]]:
    """Deterministically shuffle authors into anonymous Draft A..D labels."""
    labels = [f"Draft {chr(65 + i)}" for i in range(len(authors))]
    shuffled = list(authors)
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    label_to_author = dict(zip(labels, shuffled))
    author_to_label = {a: l for l, a in label_to_author.items()}
    return label_to_author, author_to_label


def judge_chapter_blind(
    chapter_num: int,
    chapter_title: str,
    chapter_drafts: dict[str, str],
    judges: list[str],
    *,
    seed_base: int = 20261216,
    caller: Callable[[str, str], tuple[bool, str, str, float]] | None = None,
) -> dict[str, Any]:
    """Run one randomized blind 4-way chapter jury round across all judges."""
    authors = list(chapter_drafts.keys())
    fn = caller or (lambda j, p: call_author(j, p, for_judging=True))
    results_by_judge: dict[str, Any] = {}

    def _run_judge(j_idx: int, judge: str) -> tuple[str, dict[str, Any]]:
        l2a, _ = make_blind_shuffle(authors, seed=seed_base + chapter_num * 97 + j_idx * 31)
        draft_blocks = []
        for lbl, auth in l2a.items():
            # Cap per-draft text cleanly at 32k chars (~5,500w) so all 4 full chapters fit every judge
            draft_blocks.append(f"=== {lbl} ({count_words(chapter_drafts[auth])} words) ===\n{chapter_drafts[auth][:32000]}")
        prompt = (
            f"You are an uncompromising AAA Game Narrative Jury member blindly evaluating 4 competing drafts of "
            f"**Chapter {chapter_num}: {chapter_title}** for a 50,000-word Story Bible (`aethergate_frontier`).\n"
            f"The 4 drafts below are independently shuffled and anonymized as {', '.join(l2a.keys())}.\n"
            f"Penalize clichés, villain monologues, truncation, vague filler, or canon contradictions ruthlessly.\n"
            f"Reward sharp subtext, tangible playable world clues, balanced moral tragedy, and unforgettable human specificity.\n\n"
            + "\n\n".join(draft_blocks)
            + "\n\nReturn ONLY valid JSON (no markdown fences) with this exact schema:\n"
            "{\n"
            '  "ranking": ["Draft X", "Draft Y", "Draft Z", "Draft W"],\n'
            '  "why_winner_won": "2-3 crisp sentences explaining why #1 beat #2",\n'
            '  "critiques": {\n'
            '    "Draft A": {"prose": 0.0, "worldbuilding": 0.0, "playability": 0.0, "overall": 0.0, "strength": "...", "weakness": "..."},\n'
            '    "Draft B": {"prose": 0.0, "worldbuilding": 0.0, "playability": 0.0, "overall": 0.0, "strength": "...", "weakness": "..."},\n'
            '    "Draft C": {"prose": 0.0, "worldbuilding": 0.0, "playability": 0.0, "overall": 0.0, "strength": "...", "weakness": "..."},\n'
            '    "Draft D": {"prose": 0.0, "worldbuilding": 0.0, "playability": 0.0, "overall": 0.0, "strength": "...", "weakness": "..."}\n'
            "  }\n"
            "}\n"
        )
        parsed: dict[str, Any] = {}
        wall = 0.0
        for _ in range(2):
            ok, raw, _, dt = fn(judge, prompt)
            wall += dt
            if ok:
                parsed = extract_json_object(raw)
                if isinstance(parsed.get("ranking"), list) and len(parsed["ranking"]) == len(l2a):
                    break
        raw_rank = parsed.get("ranking") if isinstance(parsed.get("ranking"), list) else []
        rank_authors = [l2a[lbl] for lbl in raw_rank if lbl in l2a]
        # Fill any missing authors deterministically so Borda stays well-formed
        for a in authors:
            if a not in rank_authors:
                rank_authors.append(a)
        critiques_by_author: dict[str, Any] = {}
        raw_cr = parsed.get("critiques") if isinstance(parsed.get("critiques"), dict) else {}
        for lbl, auth in l2a.items():
            c = raw_cr.get(lbl) if isinstance(raw_cr.get(lbl), dict) else {}
            critiques_by_author[auth] = {
                "blind_label": lbl,
                "prose": float(c.get("prose") or c.get("overall") or 0.0),
                "worldbuilding": float(c.get("worldbuilding") or c.get("overall") or 0.0),
                "playability": float(c.get("playability") or c.get("overall") or 0.0),
                "overall": float(c.get("overall") or 0.0),
                "strength": str(c.get("strength") or ""),
                "weakness": str(c.get("weakness") or ""),
            }
        return judge, {
            "ok": bool(raw_rank),
            "wall_s": round(wall, 2),
            "blind_map": l2a,
            "ranking_authors": rank_authors,
            "why_winner_won": str(parsed.get("why_winner_won") or ""),
            "critiques_by_author": critiques_by_author,
            "self_voted_first": bool(rank_authors and rank_authors[0] == judge),
        }

    with ThreadPoolExecutor(max_workers=len(judges)) as pool:
        futs = [pool.submit(_run_judge, i, j) for i, j in enumerate(judges)]
        for fut in as_completed(futs):
            j, jres = fut.result()
            results_by_judge[j] = jres

    # Chapter Borda tally
    n = len(authors)
    borda = {a: 0 for a in authors}
    firsts = {a: 0 for a in authors}
    for jres in results_by_judge.values():
        if not jres.get("ok"):
            continue
        rk = jres["ranking_authors"]
        for pos, a in enumerate(rk):
            if a in borda:
                borda[a] += (n - pos)
        if rk and rk[0] in firsts:
            firsts[rk[0]] += 1
    winner = max(authors, key=lambda a: (borda[a], firsts[a]))
    return {
        "chapter": chapter_num,
        "chapter_title": chapter_title,
        "winner": winner,
        "borda": borda,
        "first_place_votes": firsts,
        "judges": results_by_judge,
    }


def aggregate_50k_leaderboard(
    authors: list[str],
    chapter_judgments: list[dict[str, Any]],
    bible_meta: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]]]:
    """Aggregate Borda points, 1st-place votes, sub-scores, and self-vote audit across all chapters."""
    borda_tot = {a: 0 for a in authors}
    firsts_tot = {a: 0 for a in authors}
    ch_wins = {a: 0 for a in authors}
    scores_acc = {a: {"prose": [], "worldbuilding": [], "playability": [], "overall": []} for a in authors}
    self_votes = {a: {"self_first": 0, "total_ballots": 0} for a in authors}

    for cj in chapter_judgments:
        w = cj.get("winner")
        if w in ch_wins:
            ch_wins[w] += 1
        for a, pts in (cj.get("borda") or {}).items():
            if a in borda_tot:
                borda_tot[a] += int(pts)
        for a, fv in (cj.get("first_place_votes") or {}).items():
            if a in firsts_tot:
                firsts_tot[a] += int(fv)
        for judge, jres in (cj.get("judges") or {}).items():
            if judge in self_votes:
                self_votes[judge]["total_ballots"] += 1
                if jres.get("self_voted_first"):
                    self_votes[judge]["self_first"] += 1
            for a, cr in (jres.get("critiques_by_author") or {}).items():
                if a in scores_acc and float(cr.get("overall") or 0.0) > 0:
                    for k in ("prose", "worldbuilding", "playability", "overall"):
                        v = float(cr.get(k) or 0.0)
                        if v > 0:
                            scores_acc[a][k].append(v)

    def _mean(xs: list[float]) -> float:
        return round(sum(xs) / len(xs), 2) if xs else 0.0

    board = []
    for a in authors:
        meta = bible_meta.get(a) or {}
        board.append({
            "author": a,
            "borda_pts": borda_tot[a],
            "first_place_votes": firsts_tot[a],
            "chapter_wins": ch_wins[a],
            "mean_overall_0_10": _mean(scores_acc[a]["overall"]),
            "mean_prose_0_10": _mean(scores_acc[a]["prose"]),
            "mean_worldbuilding_0_10": _mean(scores_acc[a]["worldbuilding"]),
            "mean_playability_0_10": _mean(scores_acc[a]["playability"]),
            "total_words": int(meta.get("total_words") or 0),
            "zero_truncation": bool(meta.get("zero_truncation")),
        })
    board.sort(key=lambda r: (-r["borda_pts"], -r["mean_overall_0_10"], -r["first_place_votes"]))
    return board, self_votes


def harvest_chapter_dpo_pairs(
    chapter_judgments: list[dict[str, Any]],
    chapters_by_author: dict[str, dict[int, str]],
    dpo_path: Path,
) -> int:
    """Append high-signal Narrative Taste DPO pairs (chapter winner vs. lower-ranked drafts)."""
    dpo_path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    written = 0
    with dpo_path.open("a", encoding="utf-8") as fh:
        for cj in chapter_judgments:
            ch = int(cj["chapter"])
            borda = cj.get("borda") or {}
            ranked = sorted(borda.keys(), key=lambda a: -borda[a])
            if len(ranked) < 2:
                continue
            winner = ranked[0]
            chosen_txt = (chapters_by_author.get(winner) or {}).get(ch, "")
            if not chosen_txt:
                continue
            for loser in ranked[1:]:
                if borda[winner] <= borda[loser]:
                    continue
                rej_txt = (chapters_by_author.get(loser) or {}).get(ch, "")
                if not rej_txt:
                    continue
                row = {
                    "schema": "cereworld.narrative_taste_dpo.v1",
                    "ts_utc": ts,
                    "world_id": "aethergate_frontier",
                    "chapter": ch,
                    "chapter_title": cj.get("chapter_title", ""),
                    "prompt": f"Write Chapter {ch} ({cj.get('chapter_title', '')}) of the 50,000-word AAA Story Bible for aethergate_frontier.",
                    "chosen_author": winner,
                    "rejected_author": loser,
                    "borda_margin": int(borda[winner] - borda[loser]),
                    "chosen": chosen_txt[:16000],
                    "rejected": rej_txt[:16000],
                }
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                written += 1
    return written


def run_arena(
    *,
    authors: list[str],
    chapters: list[int],
    out_dir: Path,
    dpo_path: Path,
    orig_bible_path: Path = DEFAULT_ORIG_BIBLE,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    orig_excerpt = orig_bible_path.read_text(encoding="utf-8") if orig_bible_path.exists() else ""
    ch_set = set(chapters)

    print(f"=== STAGE 1: GENERATING {len(authors)}x 50,000-WORD AETHERGATE BIBLES IN PARALLEL ===", flush=True)
    bible_meta: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=len(authors)) as pool:
        futs = {
            pool.submit(
                generate_author_bible_50k,
                a,
                out_dir=out_dir,
                orig_bible_excerpt=orig_excerpt,
                chapters_filter=ch_set,
            ): a
            for a in authors
        }
        for fut in as_completed(futs):
            a = futs[fut]
            bible_meta[a] = fut.result()
            print(
                f"  [BIBLE DONE] {a:10s} | words={bible_meta[a]['total_words']:,} | "
                f"zero_truncation={bible_meta[a]['zero_truncation']}",
                flush=True,
            )

    # Load per-chapter texts for blind judging
    chapters_by_author: dict[str, dict[int, str]] = {a: {} for a in authors}
    for a in authors:
        for ch in chapters:
            cp = out_dir / a / f"chapter_{ch:02d}.md"
            chapters_by_author[a][ch] = cp.read_text(encoding="utf-8") if cp.exists() else ""

    print(f"\n=== STAGE 2: {len(chapters)}-CHAPTER RANDOMIZED BLIND 4-WAY JURY ===", flush=True)
    chapter_judgments: list[dict[str, Any]] = []
    ch_title_map = {int(p["chapter"]): p["chapter_title"] for p in BIBLE_50K_PARTS if int(p["chapter"]) > 0}
    for ch in chapters:
        drafts = {a: chapters_by_author[a][ch] for a in authors}
        cj = judge_chapter_blind(ch, ch_title_map.get(ch, f"Chapter {ch}"), drafts, authors)
        chapter_judgments.append(cj)
        print(
            f"  [JURY CH {ch:02d}] winner={cj['winner']:10s} | borda={cj['borda']} | firsts={cj['first_place_votes']}",
            flush=True,
        )
        # Incremental checkpoint after every chapter judged
        _atomic_write(out_dir / f"jury_ch_{ch:02d}.json", json.dumps(cj, indent=2, ensure_ascii=False))

    leaderboard, self_votes = aggregate_50k_leaderboard(authors, chapter_judgments, bible_meta)
    dpo_written = harvest_chapter_dpo_pairs(chapter_judgments, chapters_by_author, dpo_path)
    report = {
        "schema": SCHEMA,
        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "world_id": "aethergate_frontier",
        "authors": authors,
        "chapters": chapters,
        "out_dir": str(out_dir),
        "dpo_path": str(dpo_path),
        "dpo_pairs_harvested": dpo_written,
        "bible_meta": bible_meta,
        "leaderboard": leaderboard,
        "self_votes": self_votes,
        "chapter_judgments": chapter_judgments,
    }
    report_path = out_dir / "duel_50k_report.json"
    _atomic_write(report_path, json.dumps(report, indent=2, ensure_ascii=False))
    print("\n=== FINAL 50,000-WORD 4-WAY BLIND LEADERBOARD ===", flush=True)
    print(json.dumps(leaderboard, indent=2), flush=True)
    print(f"Self-votes: {self_votes} | DPO pairs harvested: {dpo_written} | Report: {report_path}", flush=True)
    return report


def run_self_test() -> dict[str, Any]:
    """Deterministic offline self-test verifying 50k blueprint, Mel strict headers, continuation, jury & DPO."""
    checks: dict[str, bool] = {}

    # 1. Blueprint word budget >= 50,000 words across 10 chapters + Canon Lock
    total_target = sum(int(p["target_words"]) for p in BIBLE_50K_PARTS)
    ch_set = {int(p["chapter"]) for p in BIBLE_50K_PARTS if int(p["chapter"]) > 0}
    checks["blueprint_target_ge_50k"] = total_target >= 50000
    checks["blueprint_10_chapters_21_parts"] = len(ch_set) == 10 and len(BIBLE_50K_PARTS) == 21

    # 2. Mel request spec disables thinking & passes strict max_tokens bypass headers
    mel_payload, mel_hdrs = build_mel_request_spec("Write chapter 1", system_prompt="sys", max_tokens=6144)
    checks["mel_no_think_enabled"] = mel_payload.get("chat_template_kwargs", {}).get("enable_thinking") is False
    checks["mel_strict_max_tokens_headers"] = (
        mel_hdrs.get("X-Fusen-Strict-Max-Tokens") == "1"
        and mel_hdrs.get("X-Fusen-Adaptive-Budget") == "0"
        and mel_payload.get("max_tokens") == 6144
        and float(mel_payload.get("repetition_penalty") or 0.0) >= 1.05
    )
    checks["repetition_loop_guard_ok"] = (
        has_repetition_loop("hello dioramic dioramic dioramic dioramic dioramic dioramic")
        and not has_repetition_loop("The limestone aqueduct spans the dry river canyon.")
        and not has_repetition_loop(clean_model_prose("Clean prose. dioramic dioramic dioramic dioramic dioramic dioramic"))
    )

    # 3. Continuation guard recovers mid-sentence truncation and hits min_words cleanly
    mock_calls = {"n": 0}
    def _mock_trunc_caller(_a: str, _p: str) -> tuple[bool, str, str, float]:
        mock_calls["n"] += 1
        if mock_calls["n"] == 1:
            return True, "Ironhaven stands on basalt cliffs where every sluice " + ("stone " * 60) + "and the gate was quietly", "length", 0.1
        return True, "shifted three notches below the limestone tide mark. " + ("Water politics shaped the guild. " * 40), "stop", 0.1

    sec = write_section_with_continuation("mel", "Write section", min_words=200, target_words=250, caller=_mock_trunc_caller)
    checks["continuation_recovers_truncation"] = bool(
        sec["ok"] and sec["ends_clean"] and sec["words"] >= 200 and sec["continuations"] == 1
    )

    # 4. Blind shuffle varies across judges and maps 1-to-1
    m1, _ = make_blind_shuffle(list(AUTHORS), seed=101)
    m2, _ = make_blind_shuffle(list(AUTHORS), seed=202)
    checks["blind_shuffle_bijective_and_varied"] = (
        set(m1.values()) == set(AUTHORS) and set(m2.values()) == set(AUTHORS) and m1 != m2
    )

    # 5. Offline chapter jury + Borda leaderboard + DPO harvesting
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        dpo_file = tdir / "test_dpo.jsonl"
        drafts = {a: f"Chapter text authored with distinct voice for {a}. " * 40 for a in AUTHORS}

        def _mock_judge(_j: str, prompt: str) -> tuple[bool, str, str, float]:
            # Deterministically rank Draft B > Draft A > Draft C > Draft D in blind labels
            obj = {
                "ranking": ["Draft B", "Draft A", "Draft C", "Draft D"],
                "why_winner_won": "Draft B had sharper subtext and grounded clues.",
                "critiques": {
                    "Draft B": {"prose": 9.1, "worldbuilding": 9.0, "playability": 8.9, "overall": 9.0, "strength": "Vivid", "weakness": "Dense"},
                    "Draft A": {"prose": 8.4, "worldbuilding": 8.5, "playability": 8.2, "overall": 8.4, "strength": "Clear", "weakness": "Safe"},
                    "Draft C": {"prose": 7.6, "worldbuilding": 7.5, "playability": 7.4, "overall": 7.5, "strength": "Solid", "weakness": "Even"},
                    "Draft D": {"prose": 6.8, "worldbuilding": 6.7, "playability": 6.6, "overall": 6.7, "strength": "Brief", "weakness": "Thin"},
                },
            }
            return True, json.dumps(obj), "stop", 0.05

        cj = judge_chapter_blind(1, "World Vision", drafts, list(AUTHORS), caller=_mock_judge)
        board, sv = aggregate_50k_leaderboard(
            list(AUTHORS),
            [cj],
            {a: {"total_words": 50500, "zero_truncation": True} for a in AUTHORS},
        )
        n_dpo = harvest_chapter_dpo_pairs([cj], {a: {1: drafts[a]} for a in AUTHORS}, dpo_file)
        checks["jury_borda_sum_valid"] = sum(r["borda_pts"] for r in board) == 40
        checks["dpo_pairs_written"] = n_dpo >= 1 and dpo_file.exists() and len(dpo_file.read_text().splitlines()) == n_dpo
        checks["self_vote_tracker_valid"] = all(sv[a]["total_ballots"] == 1 for a in AUTHORS)

    wrong = sum(1 for v in checks.values() if not v)
    return {
        "schema": SCHEMA,
        "self_test_pass": wrong == 0,
        "WrongAcc": wrong,
        "total_target_words": total_target,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld 50,000-Word AAA Story Bible Arena & 4-Way Blind Jury")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--authors", default=",".join(AUTHORS))
    ap.add_argument("--chapters", default="1,2,3,4,5,6,7,8,9,10")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--dpo-path", default=str(DEFAULT_DPO_PATH))
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1

    if args.run:
        authors = [a.strip() for a in args.authors.split(",") if a.strip()]
        chapters = [int(c.strip()) for c in args.chapters.split(",") if c.strip()]
        run_arena(
            authors=authors,
            chapters=chapters,
            out_dir=Path(args.out_dir),
            dpo_path=Path(args.dpo_path),
        )
        return 0

    print(json.dumps({
        "schema": SCHEMA,
        "parts": len(BIBLE_50K_PARTS),
        "total_target_words": sum(int(p["target_words"]) for p in BIBLE_50K_PARTS),
        "authors": list(AUTHORS),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
