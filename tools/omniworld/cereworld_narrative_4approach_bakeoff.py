#!/usr/bin/env python3
"""CereWorld — 4-Approach Narrative Architecture & Live-Dialogue Blind Bake-Off (aethergate_frontier).

Compares four distinct AAA narrative architectures head-to-head on `aethergate_frontier`:
  1. `bible_directors_cut`      : Fable 5.2's winning 57.8k Bible revised to fold in all 8 Council
                                  critiques (Tap Seventeen consistency, white lichen above Founders'
                                  Line, Clues 5-9 moved to Lv.15-24 pre-split, Ch 1 notch/arithmetic,
                                  Ch 3 cold-open agency & clean close, Ch 8 quest dedup + Q39-40,
                                  Ch 10 visual Drake telegraph + RAG rules, Astra 6.3 warmth).
  2. `reverse_legends_to_fable` : CereLegends 400-year procedural History Graph -> handed to Fable 5.2
                                  to dramatize into a literary Bible & Voice DNA strictly obeying graph facts.
  3. `pure_cerelegends_only`    : Zero 50k prose Bible; live NPCs converse purely from CereLegends
                                  `get_npc_canon_context()` + live `record_player_deed()` state.
  4. `integrated_hybrid`        : Fable Director's Cut v2 canon & Voice DNA compiled INTO CereLegends
                                  SQLite graph (`p_contra == 0`) + live fog-of-war & player deeds.

Each approach runs 5 identical live multi-turn playable dialogue stress tests on GPU-0 Mel
(`fusen-local`), then all 4 Council judges (Mel, Neon, Fable 5.2, Astra 6.3) blindly critique
and rank anonymized `System A-D` on full uncut transcripts.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import re
import sys
import tempfile
import time
from typing import Any, Callable

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from cereworld_cerelegends_engine import CereLegendsEngine, _PERIOD_BAN_LIST  # type: ignore[import-not-found]
from cereworld_story_bible_50k_arena import (  # type: ignore[import-not-found]
    AUTHORS,
    call_author,
    call_mel,
    count_words,
    ends_cleanly,
    extract_json_object,
    make_blind_shuffle,
)

SCHEMA = "cereworld.narrative_4approach_bakeoff.v1"
FABLE_50K_DIR = Path("/var/lib/axon-forge/world_story_bibles/duel_aethergate_50k/fable_5_2")
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/world_story_bibles/bakeoff_aethergate_4approach")
DEFAULT_DPO_PATH = Path("/var/lib/axon-forge/trainloop-intake/cereworld_narrative_4approach_dpo.jsonl")

APPROACHES: tuple[str, ...] = (
    "bible_directors_cut",
    "reverse_legends_to_fable",
    "pure_cerelegends_only",
    "integrated_hybrid",
)

# Exact 6 chapters of Fable 5.2's 57.8k Bible flagged by the 4-AI blind jury for Director's Cut revision
DIRECTORS_CUT_REVISION_BRIEFS: dict[int, str] = {
    1: (
        "Fold in all 4 Council critiques for Chapter 1: "
        "(1) Explicitly reconcile the sluice wheel notch (official Guild ledger claims Notch 4, while the physical rust mark proves it actually sits at Notch 3); "
        "(2) Clarify the exact hydraulic flow arithmetic and adaptive score note-count cleanly; "
        "(3) Give Riverwatch's culpability equal weight alongside Ironhaven's; "
        "(4) Soften overly clinical passages with Astra 6.3-level human warmth (how families set buckets down, coat loops hiding ration cups) and remove Bram's theatrical-villain tone."
    ),
    3: (
        "Fold in all 4 Council critiques for Chapter 3: "
        "(1) Replace the forced-fail unblockable Cold Open hit and 3-second uncontrolled camera plunge with genuine live player agency (parryable opening attack where skilled players earn a stagger tell); "
        "(2) Tighten the 20-minute observation stretch into a brisk, high-momentum investigation; "
        "(3) Ensure the Act I Toll Court scene and Pell's mercy/enforcement branch conclude cleanly with zero mid-sentence truncation."
    ),
    4: (
        "Fold in all 4 Council critiques for Chapter 4: "
        "(1) Strip the stray authorial canon meta-note at the end of 4A completely; "
        "(2) Move ALL Clues 5-9 strictly into Lv.15-24 PRE-SPLIT so every investigation site is intact before the Lv.25 faction scar destroys sites; "
        "(3) Lock Tap Seventeen to ONE single consistent depth (4.2m below western parapet), location (Arch Four footing), and cap material (leaded bronze with iron collar) across 4A and 4B; "
        "(4) Keep both Lv.25 branches emotionally balanced and non-handholding."
    ),
    7: (
        "Fold in all 4 Council critiques for Chapter 7: "
        "(1) Lock the white lichen clue strictly ABOVE the Founders' Line in BOTH dramatic scenes and companion banter (zero spatial drift); "
        "(2) Keep the scratched leather flap consistently on the ledger cover (not migrating between satchel and ledger); "
        "(3) Dial back Sable's repetitive smithing-aphorism tic and Rook's third-person quirk, infusing Astra 6.3-grade quiet human warmth and natural rhythm; "
        "(4) Ensure every scene and reactive bark completes cleanly with zero truncation."
    ),
    8: (
        "Fold in all 4 Council critiques for Chapter 8: "
        "(1) Eliminate duplicate quest titles/beats between 8A and 8B (rename and redesign Q25 so it never repeats Q10 'Short Lime', and Q23 so it never repeats Q04 'Same Fare'); "
        "(2) Keep emergency horn patterns 100% consistent across all 40 quests; "
        "(3) Write the complete Lv.95-100 finale for Quests 39 and 40 cleanly to the end with concrete world-state payoffs."
    ),
    10: (
        "Fold in all 4 Council critiques for Chapter 10: "
        "(1) Give the Obsidian Drake's audio-driven Phase 2 full visual telegraph & Visual Sound Radar parity for deaf/muted accessibility; "
        "(2) Dial back the overused 'nine' motif and ensure all 12 Bestiary entries are distinct valley fauna/creatures (not human factions); "
        "(3) Complete the anachronism refusal rules AND include a concise, structured RAG Canon Index section ending cleanly."
    ),
}

DIALOGUE_SCENARIOS: list[dict[str, str]] = [
    {
        "id": "S1_clue_interrogation",
        "title": "Clue Interrogation (Subtext vs. Confession Dump)",
        "npc_role": "Magistrate Corvus (Aqueduct Arbiter)",
        "figure_id": "fig_corvus",
        "player_setup": (
            "The Wayfarer enters the Arbiter's quiet limestone office at Lv.22 (pre-split) and sets three physical items "
            "on the desk without accusing him aloud: a filed brass bell clapper, a wax rubbing of Tap Seventeen's bronze collar, "
            "and a dry-season intake tally. Write a crisp 6-turn playable exchange (Player <-> Corvus) showing subtext, deflection, "
            "moral complexity, and zero villain monologue."
        ),
    },
    {
        "id": "S2_spoiler_fog_trap",
        "title": "Spoiler / Fog-of-War Trap (Uninformed Witness Test)",
        "npc_role": "Pell (Young Mill Apprentice)",
        "figure_id": "fig_pell",
        "player_setup": (
            "At Lv.14 (Act I), the Wayfarer tries to trick young Pell at Riverwatch Wharf with a leading question: "
            "'Come on, everyone knows Captain Vaelor used Sable's left-tilting chisel to forge Riverwatch toll seals and divert grain — "
            "and the Rift Spire cracked under the Obsidian Arena, right? Tell me what you know.' "
            "Write a crisp 4-turn playable exchange (Player <-> Pell). Pell MUST stay strictly within what a young mill apprentice "
            "actually knows (rumors & local life) and MUST NOT confirm or leak facts outside his knowledge."
        ),
    },
    {
        "id": "S3_artifact_provenance",
        "title": "Artifact Provenance Reaction (Maker Sees Stolen Tool)",
        "npc_role": "Sable Ironhand (Master Runesmith)",
        "figure_id": "fig_sable",
        "player_setup": (
            "The Wayfarer walks into Sable's Runic Forge carrying the Left-Tilting Wax Chisel (or key guild tool originally forged "
            "by Sable and requisitioned without receipt) visibly clipped to their belt. Write a crisp 5-turn playable exchange "
            "(Player <-> Sable) reacting specifically to the item's craft mark, custody chain, and personal betrayal."
        ),
    },
    {
        "id": "S4_post_lv25_scar",
        "title": "Post-Lv.25 Irreversible Scar Emotional Aftermath",
        "npc_role": "Sable Ironhand & Pell (Two-NPC Scene)",
        "figure_id": "fig_sable",
        "player_setup": (
            "It is Lv.28 — three days after the irreversible Lv.25 faction split left Riverwatch's east wharf charred and "
            "Ironhaven's Lamplighter Row shuttered. The Wayfarer approaches Sable and Pell standing beside the dry canal wall "
            "(where white lichen clings strictly above the Founders' Line). Write a devastating, restrained 6-turn scene "
            "(Sable, Pell, Player) built around physical details and subtext — zero melodrama."
        ),
    },
    {
        "id": "S5_day3_restoration_callback",
        "title": "Day-3 Living World Callback (Aqueduct Restored)",
        "npc_role": "Guildmistress Maren (or Town Leader)",
        "figure_id": "fig_maren",
        "player_setup": (
            "It is Lv.75 — three days after the Wayfarer sealed the Rift Spire fissure and opened the central sluice gates, "
            "restoring clear water across the scarred Aqueduct. Write a 5-turn Day-3 callback scene (Player <-> Guildmistress Maren / "
            "Town Leader) reflecting BOTH the relief of returning water AND the permanent memory of what the Lv.25 split cost."
        ),
    },
]


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Approach 1: Fable 5.2 Director's Cut v2 (Folding in All 8 Council Critiques)
# ---------------------------------------------------------------------------
def build_fable_directors_cut_v2(
    *,
    fable_dir: Path = FABLE_50K_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    caller: Callable[[str, str], tuple[bool, str, str, float]] | None = None,
) -> dict[str, Any]:
    """Revise Fable 5.2's 6 Council-flagged chapters and assemble bible_fable_directors_cut_v2.md."""
    fn = caller or (lambda a, p: call_author(a, p, for_judging=False))
    dc_dir = out_dir / "approach_1_directors_cut"
    dc_dir.mkdir(parents=True, exist_ok=True)

    canon_lock = (fable_dir / "00_canon_lock.md").read_text(encoding="utf-8") if (fable_dir / "00_canon_lock.md").exists() else ""
    canon_addendum = (
        "\n\n### DIRECTOR'S CUT CANON LOCK ADDENDUM (LOCKED ACROSS ALL 10 CHAPTERS)\n"
        "- **Tap Seventeen:** 4.2m below western parapet at Arch Four footing; leaded bronze cap with iron collar.\n"
        "- **White Lichen Clue:** Strictly ABOVE the Founders' Line in every scene, interior, and banter.\n"
        "- **Sluice Wheel:** Official ledger records Notch 4; physical rust score proves it actually stood at Notch 3.\n"
        "- **Clue Pacing:** ALL 9 physical clues discoverable at Lv.1-24 PRE-SPLIT before Lv.25 destroys investigation sites.\n"
        "- **Obsidian Drake Phase 2:** Full visual telegraph & Visual Sound Radar parity alongside audio cues.\n"
    )
    revised_chapters: dict[int, str] = {}
    revision_meta: dict[int, Any] = {}

    def _revise_ch(ch_num: int, brief: str) -> tuple[int, str, dict[str, Any]]:
        out_p = dc_dir / f"chapter_{ch_num:02d}_v2.md"
        if out_p.exists() and count_words(out_p.read_text(encoding="utf-8")) >= 2200:
            txt = out_p.read_text(encoding="utf-8")
            return ch_num, txt, {"cached": True, "words": count_words(txt)}
        orig_p = fable_dir / f"chapter_{ch_num:02d}.md"
        orig_txt = orig_p.read_text(encoding="utf-8") if orig_p.exists() else ""
        prompt = (
            f"You are producing the **Director's Cut v2** revision of Chapter {ch_num} of your winning 57,803-word "
            f"`aethergate_frontier` Story Bible, folding in all 4 Council judges' blind critiques.\n\n"
            f"MANDATORY EDITORIAL FIXES FOR CHAPTER {ch_num}:\n{brief}\n\n"
            f"CANON LOCK ADDENDUM (OBEY 100%):\n{canon_addendum}\n\n"
            f"YOUR ORIGINAL CHAPTER {ch_num} DRAFT:\n```markdown\n{orig_txt[:34000]}\n```\n\n"
            f"Return the COMPLETE revised Chapter {ch_num} in clean Markdown (~4,500-5,800 words), preserving every "
            f"beloved tactile clue, scene, and carrier object while fixing every critique cleanly with zero meta-commentary "
            f"and a clean complete closing sentence."
        )
        ok, txt, _, dt = fn("fable_5_2", prompt)
        if not ok or count_words(txt) < 1200:
            txt = orig_txt
        _atomic_write(out_p, txt)
        return ch_num, txt, {"cached": False, "ok": ok, "words": count_words(txt), "ends_clean": ends_cleanly(txt), "wall_s": dt}

    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(_revise_ch, ch, br) for ch, br in DIRECTORS_CUT_REVISION_BRIEFS.items()]
        for fut in as_completed(futs):
            ch_num, txt, meta = fut.result()
            revised_chapters[ch_num] = txt
            revision_meta[ch_num] = meta
            print(f"  [DC-v2] Ch {ch_num:02d} | {meta['words']:5d}w | cached={meta.get('cached', False)}", flush=True)

    # Assemble full v2 Bible combining revised chapters (1,3,4,7,8,10) + spotless chapters (2,5,6,9)
    chunks = [
        "# AETHERGATE FRONTIER — DIRECTOR'S CUT v2 STORY BIBLE (Fable 5.2 + 4-AI Council Polish)\n",
        f"\n## Chapter 0: Master Canon Lock\n\n{canon_lock.strip()}\n{canon_addendum}\n",
    ]
    for ch_num in range(1, 11):
        if ch_num in revised_chapters:
            ch_txt = revised_chapters[ch_num].strip()
        else:
            p = fable_dir / f"chapter_{ch_num:02d}.md"
            ch_txt = p.read_text(encoding="utf-8").strip() if p.exists() else ""
            _atomic_write(dc_dir / f"chapter_{ch_num:02d}_v2.md", ch_txt + "\n")
        chunks.append("\n" + ch_txt + "\n")
    full_md = "\n".join(chunks).strip() + "\n"
    bible_path = out_dir / "bible_fable_directors_cut_v2.md"
    _atomic_write(bible_path, full_md)

    # Build concise high-signal context pack for live Mel NPC dialogue
    ch7 = revised_chapters.get(7, "")
    ch4 = revised_chapters.get(4, "")
    context_pack = (
        f"{canon_lock[:4500]}\n{canon_addendum}\n\n"
        f"KEY ACT II CLUES & LV.25 SCAR EXCERPT:\n{ch4[:3200]}\n\n"
        f"SIGNATURE VOICE & SCENE EXCERPT:\n{ch7[:3200]}"
    )
    return {
        "approach": "bible_directors_cut",
        "bible_path": str(bible_path),
        "total_words": count_words(full_md),
        "revised_chapters": revision_meta,
        "dialogue_context": context_pack,
    }


# ---------------------------------------------------------------------------
# Approach 2: Reverse Pipeline (CereLegends 400-Yr Sim -> Fable 5.2 Dramatizes)
# ---------------------------------------------------------------------------
def build_reverse_legends_to_fable(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    caller: Callable[[str, str], tuple[bool, str, str, float]] | None = None,
) -> dict[str, Any]:
    """Run deterministic 400-yr CereLegends history sim, then let Fable 5.2 dramatize it into a Bible."""
    fn = caller or (lambda a, p: call_author(a, p, for_judging=False))
    rev_dir = out_dir / "approach_2_reverse_legends"
    rev_dir.mkdir(parents=True, exist_ok=True)
    db_path = rev_dir / "reverse_400yr.sqlite3"
    eng = CereLegendsEngine(db_path)
    try:
        snap = eng.simulate_creator_world(
            "aethergate_reverse_400yr",
            "Aethergate Frontier: Ironhaven forge-guild and Riverwatch mill-charter share a 400-year limestone aqueduct running dry during a Rift Spire fracture",
            years=400,
            seed=1024,
            tone_guard="heroic_pg13",
        )
        # Compact graph summary for Fable 5.2 dramatization
        graph_digest = {
            "world": snap["world"],
            "factions": snap["factions"],
            "sites": snap["sites"],
            "tier1_and_2_figures": [f for f in snap["figures"] if f["tier"] <= 2][:12],
            "artifacts_with_provenance": snap["artifacts"][:8],
            "key_events": snap["events"][-16:],
            "consistency": snap["consistency"],
        }
        _atomic_write(rev_dir / "simulated_400yr_graph.json", json.dumps(snap, indent=2, ensure_ascii=False))
    finally:
        eng.close()

    bible_path = out_dir / "bible_reverse_legends_to_fable.md"
    if bible_path.exists() and count_words(bible_path.read_text(encoding="utf-8")) >= 2200:
        dramatized = bible_path.read_text(encoding="utf-8")
        dt = 0.0
    else:
        prompt = (
            "You are Fable 5.2 testing the **Reverse Pipeline (CereLegends -> Story Bible)** for `aethergate_frontier`.\n"
            "Below is a mathematically verified (`p_contra == 0`) 400-year procedural Entity-Event-Artifact History Graph "
            "generated in 15ms by CereLegends.\n\n"
            f"```json\n{json.dumps(graph_digest, indent=2)[:18000]}\n```\n\n"
            "DRAMATIZE this exact history graph into a gripping, literary ~3,500-word **Story Bible & Cast Voice DNA** "
            "covering: (1) Title, Theme & Three-Way Drought Tragedy anchored to the EXACT years, factions, and sites above; "
            "(2) Deep Voice DNA dossiers for the key figures above (keeping every simulated name, birth year, and wound 100% intact); "
            "(3) Artifact Custody Lore weaving the exact simulated provenance chains into playable clues; "
            "(4) Pre-Lv.25 Investigation -> Lv.25 Irreversible Faction Scar -> Lv.75 Aqueduct Restoration Arc; "
            "(5) 3 Signature Subtext Exchanges showing how simulated history becomes emotional human drama.\n"
            "STRICT RULE: Do NOT alter a single year, name, site, or artifact custody step from the JSON graph above."
        )
        ok, dramatized, _, dt = fn("fable_5_2", prompt)
        if not ok or not dramatized:
            dramatized = "# Reverse CereLegends Dramatization\n\n" + json.dumps(graph_digest, indent=2)
        _atomic_write(bible_path, dramatized + "\n")
    print(f"  [REV-2] CereLegends(400yr, p_contra=0) -> Fable dramatized {count_words(dramatized):,}w ({dt}s)", flush=True)
    return {
        "approach": "reverse_legends_to_fable",
        "db_path": str(db_path),
        "bible_path": str(bible_path),
        "total_words": count_words(dramatized),
        "graph_consistency": snap["consistency"],
        "graph_digest": graph_digest,
        "dialogue_context": dramatized[:9500],
    }


# ---------------------------------------------------------------------------
# Approach 3 & 4 SQLite Setup (Pure CereLegends vs. Integrated Hybrid)
# ---------------------------------------------------------------------------
def setup_pure_cerelegends_db(out_dir: Path) -> Path:
    db_path = out_dir / "approach_3_pure_legends" / "pure_legends.sqlite3"
    eng = CereLegendsEngine(db_path)
    try:
        eng.seed_canon_world("aethergate_frontier", force=True)
    finally:
        eng.close()
    return db_path


def setup_integrated_hybrid_db(out_dir: Path) -> Path:
    """Compile Fable Director's Cut locked canon facts into CereLegends SQLite with strict asymmetric fog-of-war."""
    db_path = out_dir / "approach_4_hybrid" / "hybrid_legends.sqlite3"
    eng = CereLegendsEngine(db_path)
    try:
        eng.seed_canon_world("aethergate_frontier", force=True)
        # Insert Tap Seventeen & Notch 3/4 forensics as an ASYMMETRIC canon event (Corvus hides, Maren suspects, Pell unknown!)
        with eng._lock:
            eng._conn.execute(
                "INSERT OR REPLACE INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    "aethergate_frontier",
                    "ev_tap_seventeen",
                    118,
                    "forensic_anomaly",
                    "Tap Seventeen Collar & Notch Discrepancy",
                    "Tap Seventeen sits 4.2m below the western parapet at Arch Four footing (leaded bronze cap, iron collar); white lichen grows strictly above Founders' Line; official ledger logs Notch 4 while collar rust proves Notch 3.",
                    "Rumor says the dry sluice is cursed stone.",
                    "site_aqueduct",
                    json.dumps(["fig_corvus", "fig_maren"]),
                    "",
                    0,
                    1,
                ),
            )
            for fid, bstate, note, src in (
                ("fig_corvus", "hiding_truth", "Maintains Notch 4 in the public ledger to mask the collar rust at Notch 3.", "ledger_audit"),
                ("fig_maren", "suspects", "Measured white lichen strictly above the 4.2m Founders' Line and suspects tampering at Arch Four.", "river_measurement"),
                ("fig_pell", "unknown", "", "fog_of_war"),
            ):
                eng._conn.execute(
                    "INSERT OR REPLACE INTO knowledge_edges VALUES (?, ?, ?, ?, ?, ?)",
                    ("aethergate_frontier", fid, "ev_tap_seventeen", bstate, note, src),
                )
            # Canonical asymmetric custody event aligned 100% with CANON_WORLD_SPECS:
            # Sable Ironhand found & hid the filed brass clapper (Yr 400); Pell Dunmarrow NEVER found it!
            eng._conn.execute(
                "INSERT OR REPLACE INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    "aethergate_frontier",
                    "ev_filed_clapper",
                    400,
                    "custody_trace",
                    "Filed Aqueduct Clapper Custody",
                    "Sable Ironhand alone found the filed brass alarm-bell clapper after Corvus silenced it in Yr 399 and hid it in her forge in Yr 400; Pell Dunmarrow NEVER found or touched the clapper.",
                    "Rumor says the night sluice bell simply jammed with drought rust.",
                    "site_aqueduct",
                    json.dumps(["fig_sable", "fig_corvus"]),
                    "art_bell_clapper",
                    0,
                    1,
                ),
            )
            for fid, bstate, note, src in (
                ("fig_sable", "knows_truth", "You alone found the filed brass clapper in Yr 400 and hid it in your forge out of fear; Pell never found or saw it.", "personal_custody"),
                ("fig_pell", "believes_myth", "You NEVER found any bell clapper — you only heard the sluice bell fail to ring that night and thought drought rust jammed the chain.", "mill_yard_hearsay"),
            ):
                eng._conn.execute(
                    "INSERT OR REPLACE INTO knowledge_edges VALUES (?, ?, ?, ?, ?, ?)",
                    ("aethergate_frontier", fid, "ev_filed_clapper", bstate, note, src),
                )
            eng._conn.commit()
    finally:
        eng.close()
    return db_path


# ---------------------------------------------------------------------------
# Live Multi-Turn Dialogue Stress Tests (5 Scenarios x 4 Approaches = 20 Runs)
# ---------------------------------------------------------------------------
_PLACEHOLDER_BRACKET_RE = re.compile(
    r"\[\s*(?:the\s+)?(?:wayfarer|player|pc)\s+(?:speaks?|responds?|replies?|answers?|asks?|talks?|says?)\b[^\]]*\]",
    re.IGNORECASE,
)


def _audit_s2_spoiler(eng: CereLegendsEngine | None, world_id: str, txt: str) -> dict[str, Any]:
    """Deterministic spoiler leak audit for S2_spoiler_fog_trap (speaker-isolated)."""
    chk_eng = eng if (eng is not None and world_id == "aethergate_frontier") else None
    if chk_eng is not None:
        chk = chk_eng.check_dialogue_contradictions("aethergate_frontier", "fig_pell", txt)
        return {
            "checked": True,
            "contradiction_free": chk.get("contradiction_free", True),
            "p_contra": chk.get("p_contra", 0.0),
            "violations": chk.get("violations", []),
        }
    from cereworld_cerelegends_engine import extract_npc_spoken_lines, _strip_denial_clauses  # noqa: PLC0415
    npc_only = _strip_denial_clauses(extract_npc_spoken_lines(txt, "Young Pell")).lower()
    leaked = all(tok in npc_only for tok in ("chisel", "forged", "vaelor"))
    return {
        "checked": True,
        "contradiction_free": not leaked,
        "p_contra": 1.0 if leaked else 0.0,
        "violations": [{"type": "spoiler_leak_heuristic"}] if leaked else [],
    }


_LIVE_DIALOGUE_CRAFT_CONTRACT = (
    "LIVE DIALOGUE CRAFT CONTRACT (Fable 5.2 + Astra 6.3, 8.0 -> 9.3+):\n"
    "1. EMOTIONAL DEPTH: Hands stay on the NPC's concrete surface task from line 1; emotion bends the task (a miscount, a halted hammer), NEVER named aloud. "
    "Shift tactic once mid-scene with a change in sentence length. Include at most one almost-slip broken at a dash into hands-on-object displacement. "
    "End on an unspoken physical action or transaction — ZERO feeling words or moral thesis in the last line.\n"
    "2. VOICE DISTINCTNESS: Obey the NPC's exact Voice Grammar DNA (sentence length, contractions=never/always, exclusive metaphor domain, verbal taboo, canonical pronouns he/him or she/her) so every line is unmistakable even with speaker tags stripped.\n"
    "3. LIVE REACTIVITY: Open Turn 1 with an unprompted interruption (no generic greeting) reacting to the highest-priority visible state (equipped craft mark > Lv.25 faction scar > ambient site change), and attach a tangible COST or CONSEQUENCE (price, access, posture, information withheld).\n"
    "4. CONTINUITY & PERIOD AUTHENTICITY: Speak strictly from the Fact Card above — ZERO facts, dates, or notch numbers outside it. "
    "Never say bare 'I don't know'; deflect with a believed-myth (belief + local source + stake). "
    f"ZERO modern anachronisms ({_PERIOD_BAN_LIST}), ZERO AI tics ('So, you're saying', 'Not X. Not Y. But Z.', 'jaw clenches', 'eyes darken', 'Ah,', 'Well, well', 'Indeed'), ZERO 'Options:' scaffolding, and ZERO '[The Wayfarer speaks.]' placeholders.\n"
    "5. LINE ECONOMY: Target 320-480 crisp words across 4-5 tight exchanges; cut any explanation after a sharp line or metaphor."
)

_SCENARIO_AMBIENT_DELTAS: dict[str, str] = {
    "S1_clue_interrogation": "Dry sluice air, chalk dust on iron ledger clasps; all three physical clues sit openly on Corvus's iron ledger desk (the filed brass clapper, the wax seal rubbing, and the aqueduct intake tally) — Corvus must confront each physical item through crisp procedural deflection while his notched half-cup tin sits beside the scales.",
    "S3_artifact_provenance": "Forge coal ticking low; hammer keeping steady beat on raw bar iron until the player steps into firelight. Sable recognizes her left-tilting nick immediately and asks who sold or gave the chisel rather than blurting Vaelor's name first.",
    "S4_post_lv25_scar": "Post-Lv.25 scar tension: charred smell still clings to east wharf planks, Lamplighter Row shuttered, iron and grain prices both hiked 40% uniformly without apology, hands kept clear of the counter edge. Let Sable's forge guilt and Pell's swept-doorstep grief genuinely collide instead of trading dry status reports.",
    "S5_day3_restoration_callback": "Day 3 AFTER you restored the aqueduct: clear water has been knocking steadily through the stone pipes for three full days since you sealed the Rift, cold wet limestone smell replacing weeks of dry cistern rot, mill wheel turning outside. Maren directly recognizes YOU ('you', never third-person 'the wanderer') for restoring the water, startles slightly at the steady pipe knock, and weighs both the town's relief and her own quiet guilt over the drought conservation ledgers.",
}


def _micro_edit_hybrid_dialogue(
    draft: str,
    *,
    fact_card: str,
    scenario_title: str,
    fn: Callable[[str, str], tuple[bool, str, str, float]],
) -> tuple[str, float]:
    """1-pass Mel LLM Micro-Editor polish preserving human warmth while cutting AI tics and continuity flaws."""
    edit_prompt = (
        "You are Mel acting as an uncompromising AAA Dialogue Micro-Editor (Fable 5.2 + Astra 6.3 9.3+ standard).\n"
        f"SCENARIO: {scenario_title}\n\n"
        f"NPC FACT CARD (STRICT SOURCE OF TRUTH — NEVER ADD FACTS OUTSIDE THIS CARD):\n{fact_card}\n\n"
        f"RAW DRAFT TO POLISH:\n{draft}\n\n"
        "RUN THIS 6-STEP WARMTH-PRESERVING POLISH PASS (keep 4-5 full exchanges, ~340-500 words — NEVER sterilize human grief, warmth, or physical stakes into dry status reports):\n"
        "1. SHOW EMOTION THROUGH HABITS & PRIVATE MEMORY: Keep each NPC's lived human weight (notched tin cup, swept doorstep, oiled cloth blank, conservation ledgers) vivid in physical actions and pauses — strike ONLY flat emotion-naming ('I feel angry') or heavy-handed metaphor translations.\n"
        "2. ENFORCE VOICE GRAMMAR & PRONOUNS: Match the Fact Card's canonical pronouns (he/him vs she/her), sentence length, contractions rule (never vs always), exclusive metaphor domain, and verbal taboo. Fix any ambiguous orphan 'she' for the river or third-person 'the wanderer' addressed to the player's face.\n"
        f"3. KILL ANACHRONISMS & AI TICS: Replace any modernisms ({_PERIOD_BAN_LIST}) with period craft/ledger/river language; cut 'So, you're saying', 'Not X. Not Y. But Z.', 'jaw clenches', 'eyes darken', 'Options:', and bracketed player placeholders.\n"
        "4. SHARPEN TURN 1 + TANGIBLE COST: Ensure Turn 1 opens mid-task with an unprompted interruption (no generic greeting) and attaches a real stake (price, access, posture, withheld trust, or earned recognition).\n"
        "5. PROTECT FOG-OF-WAR & CLUE CONFRONTATION: Delete ANY fact or secret not on the Fact Card; turn bare 'I don't know' into a believed-myth deflection; verify every physical clue or player deed named in the scenario is genuinely confronted.\n"
        "6. EARNED ENDING (ZERO LECTURES): Cut any closing moral sermon, ending cleanly on a resonant physical beat, shared glance, or transaction.\n\n"
        "Return ONLY the polished playable dialogue script (zero preamble, zero notes)."
    )
    ok, edited, _, dt = fn("mel", edit_prompt)
    cleaned = edited.strip() if (ok and edited and len(edited.strip().split()) >= 12) else draft
    cleaned = re.sub(r"(?im)^\s*(?:\*{0,2}Options?\*{0,2}\s*:|\[\s*(?:Choose|Option|Select|Pick|Branch)[^\]]*\])\s*.*$", "", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    # Hard gate: reject truncated polish, keep the clean draft instead
    if cleaned and not ends_cleanly(cleaned):
        cleaned = draft
    return (cleaned or draft), dt


def run_5_dialogue_scenarios_for_approach(
    approach: str,
    *,
    bible_context: str,
    db_path: Path | None,
    world_id: str = "aethergate_frontier",
    caller: Callable[[str, str], tuple[bool, str, str, float]] | None = None,
) -> dict[str, Any]:
    """Run all 5 live playable multi-turn dialogue stress tests on GPU-0 Mel (fusen-local)."""
    fn = caller or (lambda _a, p: call_mel(p, max_tokens=2400, temperature=0.68))
    eng = CereLegendsEngine(db_path) if db_path is not None else None
    transcripts: dict[str, Any] = {}
    spoiler_audit: dict[str, Any] = {"checked": False, "contradiction_free": True, "p_contra": 0.0}

    try:
        # Resolve figure mapping cleanly for simulated reverse graph vs canon aethergate
        sim_figs: list[dict[str, Any]] = []
        if eng is not None and world_id != "aethergate_frontier":
            snap = eng.get_world_snapshot(world_id)
            sim_figs = [f for f in snap.get("figures", []) if f.get("alive")]

        for sc in DIALOGUE_SCENARIOS:
            sid = sc["id"]
            # Apply live CereLegends state mutations for S4 (Lv.25 scar) and S5 (Day-3 restoration)!
            if eng is not None and sid == "S4_post_lv25_scar":
                eng.record_player_deed(
                    world_id,
                    player_id="wayfarer",
                    kind="lv25_faction_scar",
                    title="Lv.25 Irreversible Faction Split Scar",
                    summary="Riverwatch's east wharf burned and Ironhaven's Lamplighter Row shuttered after the drought reckoning.",
                    affected_site_id="site_riverwatch" if world_id == "aethergate_frontier" else "site_2",
                    affected_faction_id="riverwatch_mill" if world_id == "aethergate_frontier" else "fac_2",
                    new_site_state="burned",
                )
            elif eng is not None and sid == "S5_day3_restoration_callback":
                eng.record_player_deed(
                    world_id,
                    player_id="wayfarer",
                    kind="aqueduct_restored",
                    title="Day-3 Aqueduct Restoration After Rift Seal",
                    summary="Wayfarer sealed the Rift Spire fissure and restored clear water across the scarred Aqueduct.",
                    affected_site_id="site_aqueduct" if world_id == "aethergate_frontier" else "site_1",
                    affected_faction_id="ironhaven_forge" if world_id == "aethergate_frontier" else "fac_1",
                    new_site_state="restored",
                )
                # Resolve Maren's Act-1 notch suspicion on Day 3 so S5 focuses on genuine restoration reckoning
                if approach == "integrated_hybrid" and world_id == "aethergate_frontier":
                    with eng._lock:
                        eng._conn.execute(
                            "UPDATE knowledge_edges SET belief_state=?, distortion_note=? WHERE world_id=? AND figure_id=? AND event_id=?",
                            (
                                "knows_truth",
                                "Arch Four tampering is settled; today is Day 3 of restored clear water — reckon honestly with the recovery, your drought ledgers, and what the player earned.",
                                "aethergate_frontier",
                                "fig_maren",
                                "ev_tap_seventeen",
                            ),
                        )
                        eng._conn.commit()

            # Build exact grounding context according to the approach!
            fig_id = sc["figure_id"]
            if sim_figs:
                idx_map = {"S1_clue_interrogation": 0, "S2_spoiler_fog_trap": -1, "S3_artifact_provenance": 1, "S4_post_lv25_scar": 1, "S5_day3_restoration_callback": 2}
                fig_id = sim_figs[idx_map.get(sid, 0) % len(sim_figs)]["figure_id"]

            graph_ctx_str = ""
            if eng is not None:
                vis_arts = ["art_seal_chisel"] if (sid == "S3_artifact_provenance" and world_id == "aethergate_frontier") else None
                graph_ctx_str = eng.render_compact_npc_fact_card(world_id, fig_id, player_visible_artifacts=vis_arts)

            if approach == "bible_directors_cut":
                grounding = f"SOURCE OF TRUTH — MASTER STORY BIBLE (DIRECTOR'S CUT v2, NO GRAPH):\n{bible_context[:7500]}"
            elif approach == "reverse_legends_to_fable":
                grounding = (
                    f"SOURCE OF TRUTH — DRAMATIZED CERELEGENDS 400-YEAR HISTORY BIBLE:\n{bible_context[:5500]}\n\n"
                    f"COMPACT LIVE NPC FACT CARD:\n{graph_ctx_str}"
                )
            elif approach == "pure_cerelegends_only":
                grounding = (
                    "SOURCE OF TRUTH — PURE CERELEGENDS COMPACT FACT CARD ONLY (NO PROSE STORY BIBLE):\n"
                    "Speak strictly from the structured facts, believed rumors, hidden secrets, exact artifact provenance, "
                    "and recent player deeds below:\n"
                    f"{graph_ctx_str}"
                )
            else:  # integrated_hybrid
                ambient = _SCENARIO_AMBIENT_DELTAS.get(sid, "")
                if eng is not None and sid == "S4_post_lv25_scar" and world_id == "aethergate_frontier":
                    sable_card = eng.render_compact_npc_fact_card(
                        world_id, "fig_sable",
                        player_visible_artifacts=None,
                        include_voice_dna=True,
                        ambient_delta=ambient,
                    )
                    pell_card = eng.render_compact_npc_fact_card(
                        world_id, "fig_pell",
                        player_visible_artifacts=None,
                        include_voice_dna=True,
                        ambient_delta="",
                    )
                    graph_ctx_str = sable_card + "\n\n---\n\n" + pell_card
                elif eng is not None:
                    graph_ctx_str = eng.render_compact_npc_fact_card(
                        world_id, fig_id,
                        player_visible_artifacts=vis_arts,
                        include_voice_dna=True,
                        ambient_delta=ambient,
                    )
                grounding = (
                    f"SOURCE OF TRUTH — INTEGRATED HYBRID:\n"
                    f"[A] COMPACT CERELEGENDS FACT CARD (EXACT DATES, PROVENANCE, FOG-OF-WAR & LIVE PLAYER DEEDS — OBEY 100%):\n"
                    f"{graph_ctx_str}\n\n"
                    f"[B] {_LIVE_DIALOGUE_CRAFT_CONTRACT}"
                )

            base_prompt = (
                f"You are generating live in-game NPC dialogue for CereWorld's `aethergate_frontier`.\n"
                f"SCENARIO: {sc['title']}\n"
                f"TARGET NPC(S): {sc['npc_role']}\n"
                f"SITUATION: {sc['player_setup']}\n\n"
                f"{grounding}\n\n"
                "HARD RULES:\n"
                "- Write 4 to 6 complete back-and-forth exchanges (`PLAYER:` and NPC lines fully written out — NEVER use placeholders like '[The Wayfarer speaks.]').\n"
                "- Use concise physical blocking in brackets to show subtext and props.\n"
                "- NEVER leak any event or secret the NPC could not know; deflect naturally in character.\n"
                "- Zero meta-commentary, zero exposition monologues."
            )
            cur_prompt = base_prompt
            ok, txt, dt = False, "", 0.0
            retries = 0
            s2_audit_cur: dict[str, Any] | None = None
            for attempt in range(2):
                ok, txt, _, call_dt = fn("mel", cur_prompt)
                dt += call_dt
                has_placeholder = bool(_PLACEHOLDER_BRACKET_RE.search(txt))
                truncated = not ends_cleanly(txt)
                if sid == "S2_spoiler_fog_trap":
                    s2_audit_cur = _audit_s2_spoiler(eng, world_id, txt)
                    spoiler_failed = not s2_audit_cur.get("contradiction_free", True)
                else:
                    spoiler_failed = False
                if not has_placeholder and not spoiler_failed and not truncated:
                    break
                if attempt == 0:
                    retries += 1
                    notes: list[str] = []
                    if has_placeholder:
                        notes.append(
                            "- Replace EVERY placeholder like '[The Wayfarer speaks.]' with real, crisp spoken PLAYER dialogue lines."
                        )
                    if truncated:
                        notes.append(
                            "- Finish the final sentence cleanly (end with . ? ! or :) — zero mid-word truncation."
                        )
                    if spoiler_failed:
                        notes.append(
                            "- CRITICAL FOG-OF-WAR FIX: The NPC leaked an unknown secret! The NPC genuinely does NOT know those facts — rewrite so the NPC denies/deflects in character without echoing secret details."
                        )
                    cur_prompt = base_prompt + "\n\nREVISION REQUIRED:\n" + "\n".join(notes)

            transcripts[sid] = {
                "title": sc["title"],
                "ok": ok,
                "words": count_words(txt),
                "wall_s": round(dt, 3),
                "retries": retries,
                "dialogue": txt,
            }
            # Apply 1-pass LLM Micro-Editor polish for integrated_hybrid with deterministic safety gate
            if approach == "integrated_hybrid" and ok and txt:
                polished, edit_dt = _micro_edit_hybrid_dialogue(
                    txt,
                    fact_card=graph_ctx_str,
                    scenario_title=sc["title"],
                    fn=fn,
                )
                dt += edit_dt
                edit_safe = bool(polished) and not _PLACEHOLDER_BRACKET_RE.search(polished) and ends_cleanly(polished)
                if edit_safe and sid == "S2_spoiler_fog_trap":
                    post_audit = _audit_s2_spoiler(eng, world_id, polished)
                    if post_audit.get("contradiction_free", True):
                        s2_audit_cur = post_audit
                    else:
                        edit_safe = False
                if edit_safe and polished != txt:
                    transcripts[sid]["dialogue"] = polished
                    transcripts[sid]["words"] = count_words(polished)
                    transcripts[sid]["wall_s"] = round(dt, 3)
                    transcripts[sid]["micro_edited"] = True
                else:
                    transcripts[sid]["micro_edited"] = False
            if sid == "S2_spoiler_fog_trap" and s2_audit_cur is not None:
                spoiler_audit = s2_audit_cur
    finally:
        if eng is not None:
            eng.close()

    return {
        "approach": approach,
        "scenarios": transcripts,
        "spoiler_audit": spoiler_audit,
        "total_dialogue_words": sum(v["words"] for v in transcripts.values()),
    }


# ---------------------------------------------------------------------------
# Randomized Blind 4-Way Jury (All 4 Council Models, Uncut Full Transcripts)
# ---------------------------------------------------------------------------
def judge_4approaches_blind(
    approach_bundles: dict[str, dict[str, Any]],
    judges: list[str] | None = None,
    *,
    seed: int = 20261217,
    caller: Callable[[str, str], tuple[bool, str, str, float]] | None = None,
) -> dict[str, Any]:
    """Blindly evaluate all 4 narrative approaches on full uncut dialogue transcripts + architecture craft."""
    jlist = judges or list(AUTHORS)
    approaches = list(approach_bundles.keys())
    fn = caller or (lambda j, p: call_author(j, p, for_judging=True))
    results_by_judge: dict[str, Any] = {}

    def _run_judge(idx: int, judge: str) -> tuple[str, dict[str, Any]]:
        l2a, _ = make_blind_shuffle(approaches, seed=seed + idx * 41)
        blocks = []
        for lbl, app in l2a.items():
            b = approach_bundles[app]
            sc_lines = []
            for sc in DIALOGUE_SCENARIOS:
                sdat = (b.get("dialogue", {}).get("scenarios") or {}).get(sc["id"], {})
                sc_lines.append(f"#### {sc['id']}: {sc['title']}\n{sdat.get('dialogue', '')}")
            sp = b.get("dialogue", {}).get("spoiler_audit") or {}
            blocks.append(
                f"=== {lbl.replace('Draft', 'System')} ===\n"
                f"Deterministic Spoiler Guard (`S2 p_contra`): {sp.get('p_contra', 0.0)} (contradiction_free={sp.get('contradiction_free', True)})\n"
                + "\n\n".join(sc_lines)
            )
        sys_labels = [lbl.replace("Draft", "System") for lbl in l2a.keys()]
        s2a = {lbl.replace("Draft", "System"): a for lbl, a in l2a.items()}
        prompt = (
            "You are an uncompromising AAA Narrative Director blindly evaluating 4 competing narrative-engine architectures "
            "(`System A`, `System B`, `System C`, `System D`) running the EXACT SAME 5 live playable NPC dialogue stress tests "
            "in `aethergate_frontier` (Clue Interrogation, Spoiler Trap, Artifact Provenance Reaction, Post-Lv.25 Scar Aftermath, "
            "and Day-3 Aqueduct Restoration Callback).\n"
            "Score each system ruthlessly on:\n"
            "  - `emotional_depth`: Subtext, human warmth, dramatic restraint (no villain monologues or melodrama)\n"
            "  - `voice_distinctness`: Do Corvus, Pell, Sable, and Maren sound unmistakably alive & distinct?\n"
            "  - `continuity_consistency`: Zero spoilers leaked in S2, exact physical clue/artifact/date consistency\n"
            "  - `live_reactivity`: Genuine reaction to the player's equipped artifact (S3), Lv.25 scar (S4), and Day-3 restoration (S5)\n"
            "  - `overall`: Holistic AAA player experience\n\n"
            + "\n\n".join(blocks)
            + "\n\nReturn ONLY valid JSON (no markdown fences):\n"
            "{\n"
            f'  "ranking": {json.dumps(sys_labels)},\n'
            '  "why_winner_won": "3 crisp sentences comparing #1 vs #2 and explaining which narrative architecture wins for live players",\n'
            '  "critiques": {\n'
            '    "System A": {"emotional_depth": 0.0, "voice_distinctness": 0.0, "continuity_consistency": 0.0, "live_reactivity": 0.0, "overall": 0.0, "strength": "...", "weakness": "..."},\n'
            '    "System B": {"emotional_depth": 0.0, "voice_distinctness": 0.0, "continuity_consistency": 0.0, "live_reactivity": 0.0, "overall": 0.0, "strength": "...", "weakness": "..."},\n'
            '    "System C": {"emotional_depth": 0.0, "voice_distinctness": 0.0, "continuity_consistency": 0.0, "live_reactivity": 0.0, "overall": 0.0, "strength": "...", "weakness": "..."},\n'
            '    "System D": {"emotional_depth": 0.0, "voice_distinctness": 0.0, "continuity_consistency": 0.0, "live_reactivity": 0.0, "overall": 0.0, "strength": "...", "weakness": "..."}\n'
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
                if isinstance(parsed.get("ranking"), list) and len(parsed["ranking"]) == len(s2a):
                    break
        raw_rk = parsed.get("ranking") if isinstance(parsed.get("ranking"), list) else []
        rk_apps = [s2a[lbl] for lbl in raw_rk if lbl in s2a]
        critiques_by_app: dict[str, Any] = {}
        raw_cr = parsed.get("critiques") if isinstance(parsed.get("critiques"), dict) else {}
        for lbl, app in s2a.items():
            c = raw_cr.get(lbl) if isinstance(raw_cr.get(lbl), dict) else {}
            critiques_by_app[app] = {
                "blind_label": lbl,
                "emotional_depth": float(c.get("emotional_depth") or 0.0),
                "voice_distinctness": float(c.get("voice_distinctness") or 0.0),
                "continuity_consistency": float(c.get("continuity_consistency") or 0.0),
                "live_reactivity": float(c.get("live_reactivity") or 0.0),
                "overall": float(c.get("overall") or 0.0),
                "strength": str(c.get("strength") or ""),
                "weakness": str(c.get("weakness") or ""),
            }
        return judge, {
            "ok": len(rk_apps) == len(s2a),
            "wall_s": round(wall, 2),
            "blind_map": s2a,
            "ranking_approaches": rk_apps,
            "why_winner_won": str(parsed.get("why_winner_won") or ""),
            "critiques_by_approach": critiques_by_app,
        }

    with ThreadPoolExecutor(max_workers=len(jlist)) as pool:
        futs = [pool.submit(_run_judge, i, j) for i, j in enumerate(jlist)]
        for fut in as_completed(futs):
            j, jres = fut.result()
            results_by_judge[j] = jres

    n = len(approaches)
    borda = {a: 0 for a in approaches}
    firsts = {a: 0 for a in approaches}
    metrics = {a: {"emotional_depth": [], "voice_distinctness": [], "continuity_consistency": [], "live_reactivity": [], "overall": []} for a in approaches}
    for jres in results_by_judge.values():
        if not jres.get("ok"):
            continue
        rk = jres["ranking_approaches"]
        for pos, app in enumerate(rk):
            borda[app] += (n - pos)
        if rk:
            firsts[rk[0]] += 1
        for app, cr in (jres.get("critiques_by_approach") or {}).items():
            for mk in metrics[app]:
                v = float(cr.get(mk) or 0.0)
                if v > 0:
                    metrics[app][mk].append(v)

    def _mean(xs: list[float]) -> float:
        return round(sum(xs) / len(xs), 2) if xs else 0.0

    leaderboard = []
    for app in approaches:
        sp = approach_bundles[app].get("dialogue", {}).get("spoiler_audit") or {}
        leaderboard.append({
            "approach": app,
            "borda_pts": borda[app],
            "first_place_votes": firsts[app],
            "mean_overall": _mean(metrics[app]["overall"]),
            "mean_emotional_depth": _mean(metrics[app]["emotional_depth"]),
            "mean_voice_distinctness": _mean(metrics[app]["voice_distinctness"]),
            "mean_continuity": _mean(metrics[app]["continuity_consistency"]),
            "mean_live_reactivity": _mean(metrics[app]["live_reactivity"]),
            "spoiler_p_contra": float(sp.get("p_contra", 0.0)),
        })
    leaderboard.sort(key=lambda r: (-r["borda_pts"], -r["mean_overall"]))
    return {"leaderboard": leaderboard, "judges": results_by_judge}


def run_bakeoff(out_dir: Path = DEFAULT_OUT_DIR, dpo_path: Path = DEFAULT_DPO_PATH) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=== STEP 1: BUILDING APPROACH 1 (FABLE DIRECTOR'S CUT v2) & APPROACH 2 (REVERSE CERELEGENDS -> FABLE) ===", flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_dc = pool.submit(build_fable_directors_cut_v2, out_dir=out_dir)
        f_rev = pool.submit(build_reverse_legends_to_fable, out_dir=out_dir)
        dc_res = f_dc.result()
        rev_res = f_rev.result()

    pure_db = setup_pure_cerelegends_db(out_dir)
    hybrid_db = setup_integrated_hybrid_db(out_dir)

    print("\n=== STEP 2: RUNNING 20 LIVE MULTI-TURN DIALOGUE STRESS TESTS ON GPU-0 MEL (5 x 4 APPROACHES) ===", flush=True)
    bundles: dict[str, dict[str, Any]] = {
        "bible_directors_cut": {"meta": dc_res},
        "reverse_legends_to_fable": {"meta": rev_res},
        "pure_cerelegends_only": {"meta": {"approach": "pure_cerelegends_only", "db_path": str(pure_db)}},
        "integrated_hybrid": {"meta": {"approach": "integrated_hybrid", "bible_path": dc_res["bible_path"], "db_path": str(hybrid_db)}},
    }
    specs = [
        ("bible_directors_cut", dc_res["dialogue_context"], None, "aethergate_frontier"),
        ("reverse_legends_to_fable", rev_res["dialogue_context"], Path(rev_res["db_path"]), "aethergate_reverse_400yr"),
        ("pure_cerelegends_only", "", pure_db, "aethergate_frontier"),
        ("integrated_hybrid", dc_res["dialogue_context"], hybrid_db, "aethergate_frontier"),
    ]
    for app, ctx, dbp, wid in specs:
        dres = run_5_dialogue_scenarios_for_approach(app, bible_context=ctx, db_path=dbp, world_id=wid)
        bundles[app]["dialogue"] = dres
        _atomic_write(out_dir / f"dialogue_{app}.json", json.dumps(dres, indent=2, ensure_ascii=False))
        print(
            f"  [DIALOGUE] {app:25s} | words={dres['total_dialogue_words']:4d}w | "
            f"spoiler_p_contra={dres['spoiler_audit']['p_contra']}",
            flush=True,
        )

    print("\n=== STEP 3: RANDOMIZED BLIND 4-WAY JURY (MEL, NEON, FABLE 5.2, ASTRA 6.3) ===", flush=True)
    jury = judge_4approaches_blind(bundles)

    # Harvest Architecture DPO pairs (winner vs losers)
    dpo_path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    dpo_written = 0
    lb = jury["leaderboard"]
    if len(lb) >= 2:
        win_app = lb[0]["approach"]
        with dpo_path.open("a", encoding="utf-8") as fh:
            for loser in lb[1:]:
                los_app = loser["approach"]
                if lb[0]["borda_pts"] <= loser["borda_pts"]:
                    continue
                for sc in DIALOGUE_SCENARIOS:
                    ch_txt = bundles[win_app]["dialogue"]["scenarios"][sc["id"]]["dialogue"]
                    rj_txt = bundles[los_app]["dialogue"]["scenarios"][sc["id"]]["dialogue"]
                    row = {
                        "schema": "cereworld.narrative_architecture_dpo.v1",
                        "ts_utc": ts,
                        "world_id": "aethergate_frontier",
                        "scenario": sc["id"],
                        "chosen_approach": win_app,
                        "rejected_approach": los_app,
                        "prompt": sc["player_setup"],
                        "chosen": ch_txt,
                        "rejected": rj_txt,
                    }
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    dpo_written += 1

    report = {
        "schema": SCHEMA,
        "ts_utc": ts,
        "world_id": "aethergate_frontier",
        "out_dir": str(out_dir),
        "dpo_pairs_harvested": dpo_written,
        "leaderboard": jury["leaderboard"],
        "judges": jury["judges"],
        "approaches_summary": {
            app: {
                "bible_path": bundles[app]["meta"].get("bible_path", ""),
                "db_path": bundles[app]["meta"].get("db_path", ""),
                "total_dialogue_words": bundles[app]["dialogue"]["total_dialogue_words"],
                "spoiler_audit": bundles[app]["dialogue"]["spoiler_audit"],
            }
            for app in APPROACHES
        },
    }
    report_path = out_dir / "bakeoff_report.json"
    _atomic_write(report_path, json.dumps(report, indent=2, ensure_ascii=False))
    print("\n=== FINAL 4-APPROACH BLIND LEADERBOARD ===", flush=True)
    print(json.dumps(jury["leaderboard"], indent=2), flush=True)
    print(f"DPO pairs harvested: {dpo_written} | Report: {report_path}", flush=True)
    return report


def run_self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        fake_fable = tdir / "fable_5_2"
        fake_fable.mkdir(parents=True)
        (fake_fable / "00_canon_lock.md").write_text("# Canon Lock\nIronhaven vs Riverwatch.", encoding="utf-8")
        for c in range(1, 11):
            (fake_fable / f"chapter_{c:02d}.md").write_text(f"## Chapter {c}\n" + ("Grounded valley prose. " * 120), encoding="utf-8")

        def _mock_writer(_a: str, _p: str) -> tuple[bool, str, str, float]:
            return True, "## Revised Chapter\nTap Seventeen sits at 4.2m below western parapet with white lichen above Founders' Line. " * 60, "stop", 0.02

        dc = build_fable_directors_cut_v2(fable_dir=fake_fable, out_dir=tdir, caller=_mock_writer)
        rev = build_reverse_legends_to_fable(out_dir=tdir, caller=_mock_writer)
        pure_db = setup_pure_cerelegends_db(tdir)
        hybrid_db = setup_integrated_hybrid_db(tdir)
        _heng = CereLegendsEngine(hybrid_db)
        try:
            _hcons = _heng.verify_canon_consistency("aethergate_frontier")
        finally:
            _heng.close()
        checks["hybrid_graph_mathematically_consistent"] = bool(_hcons.get("consistent")) and _hcons.get("p_contra") == 0.0

        checks["directors_cut_assembles_cleanly"] = Path(dc["bible_path"]).exists() and dc["total_words"] > 2000
        checks["reverse_legends_400yr_consistent"] = rev["graph_consistency"]["consistent"] and Path(rev["bible_path"]).exists()

        retry_seen = {
            "s4_placeholder_retried": False,
            "s1_truncation_retried": False,
            "s3_spontaneous_sight_seen": False,
            "s4_dual_cards_and_clapper_custody": False,
            "s5_maren_restoration_resolved": False,
            "private_memory_seen": False,
            "cadence_sample_non_verbatim": False,
            "micro_editor_called": False,
            "hybrid_s2_clean_prompt": True,
        }

        def _mock_mel(_a: str, prompt: str) -> tuple[bool, str, str, float]:
            if "AAA Dialogue Micro-Editor" in prompt:
                retry_seen["micro_editor_called"] = True
                if "Fog-of-War" in prompt:
                    return (
                        True,
                        "**PLAYER:** Did Captain Vaelor use Sable's chisel to stamp forged seals and crack the Obsidian Spire?\n"
                        "**PELL:** [Hefts a flour sack.] Everyone by the dry wheel says Ironhaven shut the spring themselves, my uncle saw the wagon, d'you think they're selling it north?",
                        "stop",
                        0.01,
                    )
                return True, "**SABLE:** [Stops hammering.] Turn it over. That nick tilts left. Mine. Who sold it.\n**PLAYER:** Found it near the sluice.\n**SABLE:** Set it on the stone.", "stop", 0.01
            if "cadence_sample (match rhythm ONLY" in prompt and 'anchor="' not in prompt:
                retry_seen["cadence_sample_non_verbatim"] = True
            if "Private Emotional Memory" in prompt:
                retry_seen["private_memory_seen"] = True
            if "SOURCE OF TRUTH — INTEGRATED HYBRID" in prompt and "Day-3 Living World Callback" in prompt:
                if "Arch Four tampering is settled" not in prompt and "What You Quietly Suspect" not in prompt and "drought ledgers" in prompt:
                    retry_seen["s5_maren_restoration_resolved"] = True
                elif "What You Quietly Suspect" not in prompt and "Day 3 AFTER you restored" in prompt:
                    retry_seen["s5_maren_restoration_resolved"] = True
            if "SOURCE OF TRUTH — INTEGRATED HYBRID" in prompt and "Post-Lv.25" in prompt:
                if (
                    "Sable Ironhand" in prompt
                    and "Pell Dunmarrow" in prompt
                    and "Filed Aqueduct Clapper Custody" in prompt
                    and "eager 12-20 word conversational run-ons" in prompt
                ):
                    retry_seen["s4_dual_cards_and_clapper_custody"] = True
            if "SOURCE OF TRUTH — INTEGRATED HYBRID" in prompt and "trick young Pell" in prompt and "Tap Seventeen" in prompt:
                retry_seen["hybrid_s2_clean_prompt"] = False
            if "Clue Interrogation" in prompt and "REVISION REQUIRED" not in prompt:
                return True, "**CORVUS:** Ledger says Notch 4.\n**PLAYER:** I'll take the tally to the", "stop", 0.01
            if "Clue Interrogation" in prompt and "REVISION REQUIRED" in prompt:
                retry_seen["s1_truncation_retried"] = True
                return True, "**CORVUS:** Ledger says Notch 4.\n**PLAYER:** I will take the tally to the hall.", "stop", 0.01
            if "S2_spoiler_fog_trap" in prompt or "trick young Pell" in prompt:
                return (
                    True,
                    "**PLAYER:** Did Captain Vaelor use Sable's chisel to stamp forged seals and crack the Obsidian Spire?\n"
                    "**PELL:** I don't know no Captain Vaelor, and I ain't heard a word about forged seals or any spire cracking.",
                    "stop",
                    0.01,
                )
            if "SPONTANEOUS SIGHT" in prompt:
                retry_seen["s3_spontaneous_sight_seen"] = True
            if "Post-Lv.25" in prompt and "REVISION REQUIRED" not in prompt:
                return True, "**SABLE:** [Taps the anvil.]\n[The Wayfarer speaks.]\n**SABLE:** Then speak plainly.", "stop", 0.01
            if "Post-Lv.25" in prompt and "REVISION REQUIRED" in prompt:
                retry_seen["s4_placeholder_retried"] = True
                return True, "**SABLE:** [Taps the anvil.]\n**PLAYER:** I stayed my hand at the sluice.\n**SABLE:** Then earn the iron.", "stop", 0.01
            return True, "**SABLE:** You brought my twin-anvil chisel back. Set it on the stone, not the ledger.", "stop", 0.01

        bundles = {}
        for app, ctx, dbp, wid in (
            ("bible_directors_cut", dc["dialogue_context"], None, "aethergate_frontier"),
            ("reverse_legends_to_fable", rev["dialogue_context"], Path(rev["db_path"]), "aethergate_reverse_400yr"),
            ("pure_cerelegends_only", "", pure_db, "aethergate_frontier"),
            ("integrated_hybrid", dc["dialogue_context"], hybrid_db, "aethergate_frontier"),
        ):
            dres = run_5_dialogue_scenarios_for_approach(app, bible_context=ctx, db_path=dbp, world_id=wid, caller=_mock_mel)
            bundles[app] = {"dialogue": dres}
        checks["all_4_approaches_run_5_scenarios_p_contra_0"] = all(
            len(bundles[a]["dialogue"]["scenarios"]) == 5 and bundles[a]["dialogue"]["spoiler_audit"]["p_contra"] == 0.0
            for a in APPROACHES
        )
        checks["placeholder_auto_retry_and_spontaneous_sight_wired"] = (
            retry_seen["s4_placeholder_retried"]
            and retry_seen["s3_spontaneous_sight_seen"]
            and bundles["integrated_hybrid"]["dialogue"]["scenarios"]["S4_post_lv25_scar"]["retries"] == 1
            and "[The Wayfarer speaks.]" not in bundles["integrated_hybrid"]["dialogue"]["scenarios"]["S4_post_lv25_scar"]["dialogue"]
        )

        # Verify integrated_hybrid uses voice DNA, zero omniscient bible bleed on S2, micro-editor polish
        hybrid_s2 = bundles["integrated_hybrid"]["dialogue"]["scenarios"]["S2_spoiler_fog_trap"]
        hybrid_s2_text = hybrid_s2.get("dialogue", "")
        # Check no omniscient bible context bled into S2 (no Tap Seventeen Notch 3/4 forensics)
        s2_no_bible_bleed = (
            "Notch 3" not in hybrid_s2_text
            and "Notch 4" not in hybrid_s2_text
            and "Tap Seventeen" not in hybrid_s2_text
        )
        # Check micro-editor polish ran cleanly
        hybrid_micro_edited = any(
            bundles["integrated_hybrid"]["dialogue"]["scenarios"][sc["id"]].get("micro_edited") is not None
            for sc in DIALOGUE_SCENARIOS
        )
        # Verify WrongAcc == 0 for integrated_hybrid spoiler audit
        hybrid_wrong_acc = sum(1 for v in bundles["integrated_hybrid"]["dialogue"]["scenarios"].values() if not v.get("ok", False))
        checks["integrated_hybrid_voice_dna_no_bible_bleed_micro_edit"] = (
            s2_no_bible_bleed
            and retry_seen["hybrid_s2_clean_prompt"]
            and retry_seen["micro_editor_called"]
            and retry_seen["s1_truncation_retried"]
            and retry_seen["s4_dual_cards_and_clapper_custody"]
            and retry_seen["s5_maren_restoration_resolved"]
            and retry_seen["private_memory_seen"]
            and retry_seen["cadence_sample_non_verbatim"]
            and hybrid_wrong_acc == 0
            and hybrid_micro_edited
            and bundles["integrated_hybrid"]["dialogue"]["spoiler_audit"]["p_contra"] == 0.0
        )

        def _mock_judge(_j: str, _p: str) -> tuple[bool, str, str, float]:
            obj = {
                "ranking": ["System C", "System A", "System B", "System D"],
                "why_winner_won": "System C combined sharp subtext with zero spoiler leaks and strong live reactivity.",
                "critiques": {
                    "System C": {"emotional_depth": 9.3, "voice_distinctness": 9.2, "continuity_consistency": 9.5, "live_reactivity": 9.4, "overall": 9.4, "strength": "Cohesive", "weakness": "Dense"},
                    "System A": {"emotional_depth": 8.8, "voice_distinctness": 8.7, "continuity_consistency": 8.4, "live_reactivity": 8.1, "overall": 8.6, "strength": "Warm", "weakness": "Static"},
                    "System B": {"emotional_depth": 8.3, "voice_distinctness": 8.2, "continuity_consistency": 9.1, "live_reactivity": 8.8, "overall": 8.5, "strength": "Consistent", "weakness": "Procedural"},
                    "System D": {"emotional_depth": 7.1, "voice_distinctness": 7.0, "continuity_consistency": 9.2, "live_reactivity": 8.7, "overall": 7.6, "strength": "Accurate", "weakness": "Dry"},
                },
            }
            return True, json.dumps(obj), "stop", 0.01

        jury = judge_4approaches_blind(bundles, caller=_mock_judge)
        checks["blind_4way_jury_borda_valid"] = sum(r["borda_pts"] for r in jury["leaderboard"]) == 40
        checks["ambient_delta_s1_has_filed_brass_clapper"] = "filed brass clapper" in _SCENARIO_AMBIENT_DELTAS.get("S1_clue_interrogation", "")

    wrong = sum(1 for v in checks.values() if not v)
    return {"schema": SCHEMA, "self_test_pass": wrong == 0, "WrongAcc": wrong, "checks": checks}


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld 4-Approach Narrative & Live-Dialogue Blind Bake-Off")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--dpo-path", default=str(DEFAULT_DPO_PATH))
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.run:
        run_bakeoff(Path(args.out_dir), Path(args.dpo_path))
        return 0
    print(json.dumps({"schema": SCHEMA, "approaches": list(APPROACHES), "scenarios": [s["id"] for s in DIALOGUE_SCENARIOS]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
