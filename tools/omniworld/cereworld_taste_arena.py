#!/usr/bin/env python3
"""CereWorld Playable 3D Taste Arena (`taste_arena`) Backend.

Powers the playable 4th CereWorld biome where players walk into a 3D Taste Gallery
and play Hot-or-Not, Compare 2 Options (A vs B), and 2-4 Character Turntable Showdowns
across real generated Soundtracks, 22k-tri Characters, Sculpted Landmarks/Vehicles,
and VFX/Material styles.

Every player vote:
  1. Updates Bradley-Terry Elo & Contextual World-Fit edges in `cereworld_taste_tkg`.
  2. Appends a weight=2.0 Human-Preference DPO pair to `cereworld_taste_arena_dpo.jsonl`.
  3. Awards Gold (+25g), XP (+40 XP), Vote Streak, and Taste Critic Rank.

Strictly CPU / GPU-0 safe; hard-refuses GPU-1 tokens and frozen baselines.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

_OMNI_DIR = str(Path(__file__).resolve().parent)
if _OMNI_DIR not in sys.path:
    sys.path.insert(0, _OMNI_DIR)

from cereworld_taste_tkg import (  # noqa: E402
    ART_DIRECTION_PROFILES,
    DEFAULT_TKG_PATH,
    add_human_director_rule,
    add_world_fit_edge,
    query_world_fit,
    resolve_art_profile,
)

SCHEMA = "cereworld.taste_arena.v1"

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", "prod-t4", ":18307", ":18308",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})

DEFAULT_ARENA_STATE_PATH = Path("/var/lib/axon-forge/telemetry/taste_arena_state.json")
DEFAULT_ARENA_DPO_PATH = Path("/var/lib/axon-forge/trainloop-intake/cereworld_taste_arena_dpo.jsonl")

TARGET_BIOMES: tuple[dict[str, str], ...] = (
    {"id": "aethergate_frontier", "label": "Aethergate Frontier (High-Fantasy RPG)", "profile": "high_fantasy_rpg"},
    {"id": "sunset_speedway", "label": "Sunset Speedway (Arcade Motorsport)", "profile": "arcade_motorsport"},
    {"id": "zen_sanctuary", "label": "Zen Sanctuary (Cozy Ghibli Zen)", "profile": "cozy_ghibli_zen"},
    {"id": "obsidian_arena", "label": "Obsidian Arena (Grimdark Boss)", "profile": "grimdark_souls"},
)

TASTE_CATALOG: dict[str, list[dict[str, Any]]] = {
    "soundtrack": [
        {
            "id": "bgm_sanctum.ogg",
            "label": "Aethergate Sanctum Theme",
            "media_url": "/v1/media/files/bgm_sanctum.ogg",
            "media_type": "audio",
            "genre_archetype": "high_fantasy_rpg",
            "bpm_band": "84-104 BPM",
            "instruments": "Orchestral strings, harp, French horn, heroic brass",
            "recommended_biomes": ["aethergate_frontier"],
            "accent_hex": "#38bdf8",
        },
        {
            "id": "bgm_arena.ogg",
            "label": "Obsidian Boss Crucible",
            "media_url": "/v1/media/files/bgm_arena.ogg",
            "media_type": "audio",
            "genre_archetype": "boss_dark_rpg",
            "bpm_band": "132-148 BPM",
            "instruments": "Driving low strings, taiko drums, dark choir, brass",
            "recommended_biomes": ["obsidian_arena", "aethergate_frontier"],
            "accent_hex": "#f97316",
        },
        {
            "id": "bgm_bazaar.ogg",
            "label": "Starlight Bazaar Folk",
            "media_url": "/v1/media/files/bgm_bazaar.ogg",
            "media_type": "audio",
            "genre_archetype": "town_bazaar_tavern",
            "bpm_band": "102-116 BPM",
            "instruments": "Acoustic lute, warm woodwinds, light hand percussion",
            "recommended_biomes": ["aethergate_frontier"],
            "accent_hex": "#fbbf24",
        },
        {
            "id": "bgm_observatory.ogg",
            "label": "Astral Observatory Nocturne",
            "media_url": "/v1/media/files/bgm_observatory.ogg",
            "media_type": "audio",
            "genre_archetype": "scifi_cyberpunk",
            "bpm_band": "76-94 BPM",
            "instruments": "Shimmering celesta, ethereal pads, solo cello",
            "recommended_biomes": ["aethergate_frontier", "zen_sanctuary"],
            "accent_hex": "#a855f7",
        },
        {
            "id": "bgm_speedway.ogg",
            "label": "Sunset Speedway Overdrive",
            "media_url": "/v1/media/files/bgm_speedway.ogg",
            "media_type": "audio",
            "genre_archetype": "arcade_motorsport",
            "bpm_band": "128-144 BPM",
            "instruments": "Punchy drums, synthwave leads, sidechained bass",
            "recommended_biomes": ["sunset_speedway"],
            "accent_hex": "#fb7185",
        },
        {
            "id": "bgm_zen.ogg",
            "label": "Mist Lotus Zen Sanctuary",
            "media_url": "/v1/media/files/bgm_zen.ogg",
            "media_type": "audio",
            "genre_archetype": "cozy_ghibli_zen",
            "bpm_band": "62-80 BPM",
            "instruments": "Shakuhachi flute, koto, warm felt piano, serene pads",
            "recommended_biomes": ["zen_sanctuary"],
            "accent_hex": "#34d399",
        },
    ],
    "character": [
        {
            "id": "kael_hero_3d.glb",
            "label": "Kael — Aether Blade Hero",
            "media_url": "/v1/media/files/kael_hero_3d.glb",
            "media_type": "glb",
            "role": "Playable Hero (22k tris, 2K multi-view UV)",
            "style_tags": ["fantasy_knight", "cobalt_gold", "anime_hero"],
            "recommended_biomes": ["aethergate_frontier", "obsidian_arena"],
            "accent_hex": "#38bdf8",
        },
        {
            "id": "melete_guardian_hero.glb",
            "label": "Aurelia — Sanctum Guardian",
            "media_url": "/v1/media/files/melete_guardian_hero.glb",
            "media_type": "glb",
            "role": "Arcane Mentor (22k tris, 2K multi-view UV)",
            "style_tags": ["celestial_mage", "ivory_gold", "mystic"],
            "recommended_biomes": ["aethergate_frontier", "zen_sanctuary"],
            "accent_hex": "#fbbf24",
        },
        {
            "id": "lyra_npc_3d.glb",
            "label": "Lyra — Starlight Bard",
            "media_url": "/v1/media/files/lyra_npc_3d.glb",
            "media_type": "glb",
            "role": "Tavern & Bazaar Guide (22k tris, 2K UV)",
            "style_tags": ["warm_crimson", "bard", "social_npc"],
            "recommended_biomes": ["aethergate_frontier", "zen_sanctuary"],
            "accent_hex": "#f472b6",
        },
        {
            "id": "sable_npc_3d.glb",
            "label": "Sable — Shadow Scout",
            "media_url": "/v1/media/files/sable_npc_3d.glb",
            "media_type": "glb",
            "role": "Rift Ranger (22k tris, 2K UV)",
            "style_tags": ["obsidian_teal", "rogue", "stealth"],
            "recommended_biomes": ["obsidian_arena", "sunset_speedway"],
            "accent_hex": "#2dd4bf",
        },
        {
            "id": "orion_npc_3d.glb",
            "label": "Orion — Emerald Alchemist",
            "media_url": "/v1/media/files/orion_npc_3d.glb",
            "media_type": "glb",
            "role": "Herbalist & Crafter (22k tris, 2K UV)",
            "style_tags": ["emerald_robe", "alchemist", "cozy"],
            "recommended_biomes": ["zen_sanctuary", "aethergate_frontier"],
            "accent_hex": "#4ade80",
        },
        {
            "id": "boss_sentinel_3d.glb",
            "label": "Korrath — Obsidian Sentinel",
            "media_url": "/v1/media/files/boss_sentinel_3d.glb",
            "media_type": "glb",
            "role": "Raid Boss (22k tris, 2K UV)",
            "style_tags": ["volcanic_armor", "grimdark", "boss"],
            "recommended_biomes": ["obsidian_arena"],
            "accent_hex": "#f97316",
        },
    ],
    "prop_landmark": [
        {
            "id": "zen_pagoda_shrine_3d.glb",
            "label": "3-Tier Vermilion Pagoda",
            "media_url": "/v1/media/files/zen_pagoda_shrine_3d.glb",
            "media_type": "glb",
            "role": "Zen Hero Landmark",
            "style_tags": ["vermilion_cedar", "zen", "architecture"],
            "recommended_biomes": ["zen_sanctuary"],
            "accent_hex": "#f43f5e",
        },
        {
            "id": "zen_torii_gate_3d.glb",
            "label": "Sacred Torii Gate",
            "media_url": "/v1/media/files/zen_torii_gate_3d.glb",
            "media_type": "glb",
            "role": "Zen Entrance Gate",
            "style_tags": ["torii", "vermilion", "framing"],
            "recommended_biomes": ["zen_sanctuary"],
            "accent_hex": "#fb7185",
        },
        {
            "id": "observatory_tower_3d.glb",
            "label": "Astral Observatory Tower",
            "media_url": "/v1/media/files/observatory_tower_3d.glb",
            "media_type": "glb",
            "role": "Fantasy Spire Landmark",
            "style_tags": ["brass_dome", "stone_tower", "fantasy"],
            "recommended_biomes": ["aethergate_frontier"],
            "accent_hex": "#60a5fa",
        },
        {
            "id": "bazaar_stall_3d.glb",
            "label": "Starlight Bazaar Stall",
            "media_url": "/v1/media/files/bazaar_stall_3d.glb",
            "media_type": "glb",
            "role": "Commerce Hub Prop",
            "style_tags": ["warm_canopy", "timber", "market"],
            "recommended_biomes": ["aethergate_frontier"],
            "accent_hex": "#fbbf24",
        },
        {
            "id": "crimson_coupe_hero.glb",
            "label": "Crimson Clearcoat Supercar",
            "media_url": "/v1/media/files/crimson_coupe_hero.glb",
            "media_type": "glb",
            "role": "Speedway Hero Vehicle",
            "style_tags": ["clearcoat_1.0", "chrome_rims", "motorsport"],
            "recommended_biomes": ["sunset_speedway"],
            "accent_hex": "#ef4444",
        },
        {
            "id": "ornate_chest_3d.glb",
            "label": "Gilded Aether Loot Chest",
            "media_url": "/v1/media/files/ornate_chest_3d.glb",
            "media_type": "glb",
            "role": "Interactive Treasure Prop",
            "style_tags": ["gilded_iron", "reward", "rpg"],
            "recommended_biomes": ["aethergate_frontier", "obsidian_arena"],
            "accent_hex": "#eab308",
        },
    ],
    "vfx_style": [
        {
            "id": "crescent_plasma_slash",
            "label": "Crescent Plasma Blade Ribbon",
            "media_url": "",
            "media_type": "vfx",
            "vfx_preset": "slash",
            "color_hex": "#38bdf8",
            "role": "Combat Impact VFX",
            "style_tags": ["hdr_emissive", "tapered_ribbon", "sparks"],
            "recommended_biomes": ["aethergate_frontier", "obsidian_arena"],
            "accent_hex": "#38bdf8",
        },
        {
            "id": "emerald_mend_aura",
            "label": "Feathered Emerald Mend Aura",
            "media_url": "",
            "media_type": "vfx",
            "vfx_preset": "mend",
            "color_hex": "#34d399",
            "role": "Healing Spell VFX",
            "style_tags": ["soft_additive", "vertical_fade", "motes"],
            "recommended_biomes": ["aethergate_frontier", "zen_sanctuary"],
            "accent_hex": "#34d399",
        },
        {
            "id": "crimson_clearcoat_car",
            "label": "Crimson Clearcoat + Drift Sparks",
            "media_url": "",
            "media_type": "vfx",
            "vfx_preset": "boost",
            "color_hex": "#f97316",
            "role": "Motorsport Material & Exhaust",
            "style_tags": ["clearcoat", "feathered_plume", "tire_sparks"],
            "recommended_biomes": ["sunset_speedway"],
            "accent_hex": "#f97316",
        },
        {
            "id": "golden_zen_lantern",
            "label": "Mossy Granite Warm Lantern Glow",
            "media_url": "",
            "media_type": "vfx",
            "vfx_preset": "lantern",
            "color_hex": "#fbbf24",
            "role": "Atmospheric Sanctuary Accent",
            "style_tags": ["warm_amber", "soft_halo", "zen"],
            "recommended_biomes": ["zen_sanctuary"],
            "accent_hex": "#fbbf24",
        },
    ],
}


class TasteArenaPolicyError(PermissionError):
    """Raised on any GPU-1 or frozen-baseline policy violation."""


def assert_safe_target(target: Any, ctx: str = "target") -> str:
    text = str(target or "")
    low = text.lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise TasteArenaPolicyError(f"Denied GPU-1 token {tok!r} in {ctx}: {text!r}")
    if Path(text).name in FROZEN_BASELINES:
        raise TasteArenaPolicyError(f"Denied frozen baseline {text!r}")
    return text


def _critic_rank(votes: int) -> str:
    if votes >= 50:
        return "Grandmaster Critic"
    if votes >= 20:
        return "Art Director"
    if votes >= 8:
        return "Gallery Curator"
    return "Apprentice Taster"


def _load_state(state_path: Path) -> dict[str, Any]:
    assert_safe_target(state_path, "state_path")
    if state_path.is_file():
        try:
            d = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                return d
        except Exception:
            pass
    return {"schema": SCHEMA, "players": {}, "total_votes": 0}


def _save_state(state_path: Path, data: dict[str, Any]) -> None:
    assert_safe_target(state_path, "state_path")
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(state_path)


def _player_stats_view(state: dict[str, Any], voter: str) -> dict[str, Any]:
    p = (state.get("players") or {}).get(voter) or {}
    votes = int(p.get("votes", 0))
    return {
        "voter": voter,
        "votes": votes,
        "gold_earned": int(p.get("gold_earned", 0)),
        "xp_earned": int(p.get("xp_earned", 0)),
        "streak": int(p.get("streak", 0)),
        "critic_rank": _critic_rank(votes),
    }


def get_duel_batch(
    *,
    category: str = "",
    target_biome: str = "",
    mode: str = "ab",
    count: int = 2,
    seed: Optional[int] = None,
    tkg_path: Path = DEFAULT_TKG_PATH,
) -> dict[str, Any]:
    """Build a live Taste Arena duel (Hot-or-Not, Compare 2 Options, or 2-4 Character Showdown)."""
    assert_safe_target(tkg_path, "tkg_path")
    rng = random.Random(seed if seed is not None else int(time.time() * 1000) % 1000000)

    cat = str(category or "").strip().lower()
    if cat not in TASTE_CATALOG:
        cat = rng.choice(list(TASTE_CATALOG.keys()))
    bio = str(target_biome or "").strip().lower()
    valid_biomes = [b["id"] for b in TARGET_BIOMES]
    if bio not in valid_biomes:
        bio = rng.choice(valid_biomes)

    m = str(mode or "ab").strip().lower()
    if m not in ("hot_or_not", "ab", "showdown4"):
        m = "ab"
    want = 1 if m == "hot_or_not" else (4 if m == "showdown4" else max(2, min(4, int(count))))

    pool = list(TASTE_CATALOG[cat])
    want = min(want, len(pool))
    # Prefer including at least 1 biome-recommended candidate + contrast candidates so votes are meaningful
    rec_items = [x for x in pool if bio in (x.get("recommended_biomes") or [])]
    other_items = [x for x in pool if x not in rec_items]
    rng.shuffle(rec_items)
    rng.shuffle(other_items)
    chosen: list[dict[str, Any]] = []
    if rec_items and want >= 2:
        chosen.append(rec_items[0])
        rest = rec_items[1:] + other_items
        rng.shuffle(rest)
        chosen.extend(rest[: want - 1])
    else:
        rng.shuffle(pool)
        chosen = pool[:want]
    rng.shuffle(chosen)

    wf = query_world_fit(target_biome=bio, category=cat, limit=20, tkg_path=tkg_path)
    elo_map = {str(r["asset"]): r for r in (wf.get("leaderboard") or [])}
    prof_key, prof_cfg = resolve_art_profile(biome=bio)

    slot_labels = ["A", "B", "C", "D"]
    enriched: list[dict[str, Any]] = []
    for idx, item in enumerate(chosen):
        e_rec = elo_map.get(item["id"]) or {}
        enriched.append({
            **item,
            "slot": slot_labels[idx] if idx < len(slot_labels) else str(idx + 1),
            "elo": float(e_rec.get("elo", 1500.0)),
            "wins": int(e_rec.get("wins", 0)),
            "losses": int(e_rec.get("losses", 0)),
        })

    bio_label = next((b["label"] for b in TARGET_BIOMES if b["id"] == bio), bio)
    if m == "hot_or_not":
        q = f"HOT or NOT for {bio_label}? Rate how well '{enriched[0]['label']}' belongs in this world."
    elif m == "showdown4":
        q = f"4-Way Showdown for {bio_label}: Pick the #1 best fit across all {len(enriched)} pedestals!"
    else:
        q = f"Compare A vs B for {bio_label}: Which {cat.replace('_', ' ')} fits this world best?"

    return {
        "ok": True,
        "schema": SCHEMA,
        "category": cat,
        "target_biome": bio,
        "target_biome_label": bio_label,
        "art_profile": prof_key,
        "art_profile_name": prof_cfg["name"],
        "mode": m,
        "prompt_question": q,
        "options": enriched,
        "categories": list(TASTE_CATALOG.keys()),
        "target_biomes": list(TARGET_BIOMES),
    }


def submit_taste_vote(
    *,
    category: str,
    target_biome: str,
    option_ids: list[str],
    winner_id: str,
    mode: str = "ab",
    hot_verdict: str = "",
    reason: str = "",
    voter: str = "cklaus",
    tkg_path: Path = DEFAULT_TKG_PATH,
    out_dpo_jsonl: Path = DEFAULT_ARENA_DPO_PATH,
    state_path: Path = DEFAULT_ARENA_STATE_PATH,
) -> dict[str, Any]:
    """Record a player vote into Taste TKG World-Fit Graph, DPO training intake, and player critic rewards."""
    assert_safe_target(tkg_path, "tkg_path")
    assert_safe_target(out_dpo_jsonl, "out_dpo_jsonl")
    assert_safe_target(state_path, "state_path")

    cat = str(category or "soundtrack").strip().lower()
    bio = str(target_biome or "aethergate_frontier").strip().lower()
    m = str(mode or "ab").strip().lower()
    clean_opts = [str(x).strip() for x in (option_ids or []) if str(x).strip()]
    win = str(winner_id or "").strip()
    if not clean_opts and win:
        clean_opts = [win]
    if not clean_opts:
        raise ValueError("option_ids cannot be empty")

    elo_updates: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    total_edges = 0

    if m == "hot_or_not":
        target_asset = win or clean_opts[0]
        is_hot = str(hot_verdict or "hot").strip().lower() in ("hot", "yes", "up", "like", "1", "true")
        bar_id = f"hot_or_not_bar_{cat}"
        edge_res = add_world_fit_edge(
            target_asset, bar_id,
            category=cat, target_biome=bio,
            winner=target_asset if is_hot else bar_id,
            reason=reason or (f"Player rated {target_asset} HOT for {bio}" if is_hot else f"Player rated {target_asset} NOT a fit for {bio}"),
            voter=voter, weight=2.0, tkg_path=tkg_path,
        )
        elo_updates.append(edge_res)
        total_edges = int(edge_res.get("total_edges", 0))
        add_human_director_rule(
            f"[Taste Arena Hot-or-Not] {target_asset} is {'HOT (fits well)' if is_hot else 'NOT a fit'} for {bio} ({cat}). {reason}".strip(),
            pillar="music" if cat == "soundtrack" else ("avatar_faces" if cat == "character" else cat),
            biome=bio, url=f"/v1/media/omni-viewer?world=taste_arena&cat={cat}", tkg_path=tkg_path,
        )
        dpo_rows.append({
            "schema": "cereworld.taste_arena_dpo.v1",
            "mode": "hot_or_not",
            "category": cat,
            "target_biome": bio,
            "voter": voter,
            "weight": 2.0,
            "prompt": f"Taste Arena World-Fit Audit: Does {target_asset} ({cat}) fit {bio}?",
            "chosen": json.dumps({"verdict": "HOT" if is_hot else "NOT", "asset": target_asset, "target_biome": bio, "reason": reason or "Verified by human player"}),
            "rejected": json.dumps({"verdict": "NOT" if is_hot else "HOT", "asset": target_asset, "target_biome": bio, "reason": "Opposite of human player taste"}),
        })
    else:
        if win not in clean_opts:
            raise ValueError(f"winner_id {win!r} must be one of option_ids {clean_opts!r}")
        losers = [x for x in clean_opts if x != win]
        if not losers:
            raise ValueError("Compare mode requires at least 2 distinct options")
        for loser in losers:
            edge_res = add_world_fit_edge(
                win, loser,
                category=cat, target_biome=bio,
                winner=win,
                reason=reason or f"Player preferred {win} over {loser} for {bio} ({cat})",
                voter=voter, weight=2.0, tkg_path=tkg_path,
            )
            elo_updates.append(edge_res)
            total_edges = int(edge_res.get("total_edges", 0))
            dpo_rows.append({
                "schema": "cereworld.taste_arena_dpo.v1",
                "mode": m,
                "category": cat,
                "target_biome": bio,
                "voter": voter,
                "weight": 2.0,
                "prompt": f"Taste Arena Contextual Fit ({cat} for {bio}): Compare {win} vs {loser}. Which fits {bio} better?",
                "chosen": json.dumps({"winner": win, "loser": loser, "target_biome": bio, "category": cat, "reason": reason or f"{win} matches {bio} mood & style better"}),
                "rejected": json.dumps({"winner": loser, "loser": win, "target_biome": bio, "category": cat, "reason": "Misaligned with player world-fit preference"}),
            })

    if dpo_rows:
        out_dpo_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with out_dpo_jsonl.open("a", encoding="utf-8") as fh:
            for row in dpo_rows:
                fh.write(json.dumps(row) + "\n")

    # Award player Gold (+25g), XP (+40 XP), streak, and Critic Rank
    state = _load_state(state_path)
    players = state.setdefault("players", {})
    p = players.setdefault(voter, {"votes": 0, "gold_earned": 0, "xp_earned": 0, "streak": 0})
    p["votes"] = int(p.get("votes", 0)) + 1
    p["streak"] = int(p.get("streak", 0)) + 1
    gold_gain = 25 + min(25, (p["streak"] // 5) * 5)
    xp_gain = 40 + (10 if reason else 0)
    p["gold_earned"] = int(p.get("gold_earned", 0)) + gold_gain
    p["xp_earned"] = int(p.get("xp_earned", 0)) + xp_gain
    state["total_votes"] = int(state.get("total_votes", 0)) + 1
    _save_state(state_path, state)

    return {
        "ok": True,
        "schema": SCHEMA,
        "mode": m,
        "category": cat,
        "target_biome": bio,
        "winner_id": win,
        "reward": {"gold": gold_gain, "xp": xp_gain},
        "player_stats": _player_stats_view(state, voter),
        "elo_updates": elo_updates,
        "world_fit_total_edges": total_edges,
        "dpo_pairs_appended": len(dpo_rows),
    }


def get_arena_leaderboard(
    *,
    target_biome: str = "",
    category: str = "",
    voter: str = "cklaus",
    tkg_path: Path = DEFAULT_TKG_PATH,
    state_path: Path = DEFAULT_ARENA_STATE_PATH,
) -> dict[str, Any]:
    """Return live Bradley-Terry Elo rankings, top Contextual World-Fit edges, and player critic stats."""
    assert_safe_target(tkg_path, "tkg_path")
    assert_safe_target(state_path, "state_path")
    wf = query_world_fit(target_biome=target_biome, category=category, limit=12, tkg_path=tkg_path)
    state = _load_state(state_path)
    return {
        "ok": True,
        "schema": SCHEMA,
        "target_biome": target_biome or "all",
        "category": category or "all",
        "leaderboard": wf.get("leaderboard") or [],
        "world_fit_edges": wf.get("edges") or [],
        "total_world_fit_edges": int(wf.get("total_edges", 0)),
        "total_arena_votes": int(state.get("total_votes", 0)),
        "player_stats": _player_stats_view(state, voter),
        "categories": list(TASTE_CATALOG.keys()),
        "target_biomes": list(TARGET_BIOMES),
        "art_profiles": {k: v["name"] for k, v in ART_DIRECTION_PROFILES.items()},
    }


def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    # 1. GPU-1 and frozen baseline refusal
    refused = True
    for bad in ("cuda:1", "/opt/cere/cere-t4/x.json", "trainbench_baseline.json"):
        try:
            assert_safe_target(bad)
            refused = False
        except TasteArenaPolicyError:
            pass
    checks["gpu1_and_baseline_refused"] = refused
    if not refused:
        wrong_acc += 1

    with tempfile.TemporaryDirectory(prefix="cw_taste_arena_test_") as td:
        tdir = Path(td)
        tkg_p = tdir / "tkg.json"
        dpo_p = tdir / "arena_dpo.jsonl"
        st_p = tdir / "arena_state.json"

        # 2. Duel batch generation across all 3 modes (ab, showdown4, hot_or_not)
        b_ab = get_duel_batch(category="soundtrack", target_biome="zen_sanctuary", mode="ab", seed=7, tkg_path=tkg_p)
        b_4 = get_duel_batch(category="character", target_biome="aethergate_frontier", mode="showdown4", seed=11, tkg_path=tkg_p)
        b_hon = get_duel_batch(category="prop_landmark", target_biome="zen_sanctuary", mode="hot_or_not", seed=13, tkg_path=tkg_p)
        checks["duel_modes_ok"] = (
            len(b_ab["options"]) == 2
            and len(b_4["options"]) == 4
            and len(b_hon["options"]) == 1
            and b_ab["art_profile"] == "cozy_ghibli_zen"
        )
        if not checks["duel_modes_ok"]:
            wrong_acc += 1

        # 3. Vote submission updates TKG Elo, appends DPO, and awards Gold/XP
        v1 = submit_taste_vote(
            category="soundtrack", target_biome="zen_sanctuary",
            option_ids=["bgm_zen.ogg", "bgm_speedway.ogg"], winner_id="bgm_zen.ogg",
            mode="ab", reason="Tranquil shakuhachi & koto match Zen temple",
            voter="tester", tkg_path=tkg_p, out_dpo_jsonl=dpo_p, state_path=st_p,
        )
        v2 = submit_taste_vote(
            category="character", target_biome="aethergate_frontier",
            option_ids=["kael_hero_3d.glb", "melete_guardian_hero.glb", "lyra_npc_3d.glb", "orion_npc_3d.glb"],
            winner_id="kael_hero_3d.glb", mode="showdown4",
            voter="tester", tkg_path=tkg_p, out_dpo_jsonl=dpo_p, state_path=st_p,
        )
        v3 = submit_taste_vote(
            category="prop_landmark", target_biome="zen_sanctuary",
            option_ids=["zen_pagoda_shrine_3d.glb"], winner_id="zen_pagoda_shrine_3d.glb",
            mode="hot_or_not", hot_verdict="hot",
            voter="tester", tkg_path=tkg_p, out_dpo_jsonl=dpo_p, state_path=st_p,
        )
        lb = get_arena_leaderboard(target_biome="zen_sanctuary", category="soundtrack", voter="tester", tkg_path=tkg_p, state_path=st_p)
        checks["votes_elo_dpo_and_rewards_ok"] = (
            bool(v1["ok"]) and bool(v2["ok"]) and bool(v3["ok"])
            and v2["dpo_pairs_appended"] == 3
            and v3["player_stats"]["votes"] == 3
            and v3["player_stats"]["gold_earned"] >= 75
            and len(lb["leaderboard"]) >= 2
            and lb["leaderboard"][0]["asset"] == "bgm_zen.ogg"
            and dpo_p.is_file()
        )
        if not checks["votes_elo_dpo_and_rewards_ok"]:
            wrong_acc += 1

    return {
        "schema": f"{SCHEMA}.selftest",
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld 3D Taste Arena Backend")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--duel", action="store_true")
    ap.add_argument("--leaderboard", action="store_true")
    ap.add_argument("--category", default="")
    ap.add_argument("--biome", default="")
    ap.add_argument("--mode", default="ab")
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.duel:
        print(json.dumps(get_duel_batch(category=args.category, target_biome=args.biome, mode=args.mode), indent=2))
        return 0
    if args.leaderboard:
        print(json.dumps(get_arena_leaderboard(target_biome=args.biome, category=args.category), indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
