#!/usr/bin/env python3
"""CereWorld Honest Gameplay & 7-Day Content Depth Benchmark (GameplayDepthBench v1).

Benchmarks CereWorld honestly against real reference games across 5 un-gameable pillars:
  - World of Warcraft (Lv 1-20 leveling, talents, gear tiers, 7 days of unique quests/story,
    factions, combat/bosses, NPC vendors, P2P trade escrow, Auction House)
  - Valheim (survival gathering, multi-tier crafting stations, base building)
  - GTA V / Tears of the Kingdom (vehicle driving, emergent rumor/world sandbox)
  - Roblox (multi-tenant worlds, live presence, chat, huddles, engagement)

Strictly CPU / GPU 0 only. Hard-refuses GPU 1 (cere-t4, :18307, :18308, /opt/cere/prod-t4/)
and frozen baseline files.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1",
    "gpu1",
    "gpu-1",
    "cere-t4",
    "prod-t4",
    ":18307",
    ":18308",
)
FROZEN_BASELINES: frozenset[str] = frozenset(
    {
        "axon_tools_perf_baseline.json",
        "trainbench_baseline.json",
        "trainbench_track_b_baseline.json",
    }
)


class GameplayBenchSafetyError(ValueError):
    """Raised when a forbidden GPU-1 URL, device, or frozen baseline path is passed."""


def assert_safe_device(device: str) -> str:
    low = str(device).strip().lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise GameplayBenchSafetyError(f"Refusing forbidden GPU-1 device {device!r} ({tok!r})")
    if low.startswith("cuda:") and low != "cuda:0":
        raise GameplayBenchSafetyError(f"Only cpu or cuda:0 permitted, got {device!r}")
    return device


def assert_safe_url(url: str) -> str:
    low = str(url).strip().lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise GameplayBenchSafetyError(f"Refusing forbidden GPU-1 URL {url!r} ({tok!r})")
    return url


def assert_safe_path(path: Path) -> Path:
    p = Path(path)
    low = str(p).lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise GameplayBenchSafetyError(f"Refusing forbidden GPU-1 path {str(p)!r}")
    if p.name in FROZEN_BASELINES:
        raise GameplayBenchSafetyError(f"Refusing frozen baseline {p.name!r}")
    return p


def classify_gameplay_tier(score: float) -> str:
    s = float(score)
    if s >= 88.0:
        return "Tier 4 · AAA Living World Benchmark (WoW / GTA Online / Elden Ring)"
    if s >= 73.0:
        return "Tier 3 · Full Live-Service RPG (7+ days play · Valheim / Classic MMO)"
    if s >= 55.0:
        return "Tier 2 · Early Access Indie RPG (1-3 days play)"
    if s >= 36.0:
        return "Tier 1 · Sandbox Toy (1-2 hr play)"
    return "Tier 0 · Tech Demo (< 15 min play)"


def _http_json(
    url: str,
    method: str = "GET",
    body: dict[str, Any] | None = None,
    timeout_s: float = 6.0,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw)
                return int(resp.status), parsed if isinstance(parsed, dict) else {"data": parsed}
            except Exception:
                return int(resp.status), {"raw": raw[:200]}
    except urllib.error.HTTPError as exc:
        try:
            raw = exc.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw)
            return int(exc.code), parsed if isinstance(parsed, dict) else {"error": raw[:200]}
        except Exception:
            return int(exc.code), {"error": str(exc)}
    except Exception as exc:
        return 0, {"error": str(exc)}


# ---------------------------------------------------------------------------
# Pure Scoring Engine (Used by Both Live Probe and Deterministic Self-Test)
# ---------------------------------------------------------------------------

def score_gameplay_observations(obs: dict[str, Any]) -> dict[str, Any]:
    """Compute honest 5-pillar Gameplay & 7-Day Content Depth score with anti-shallow caps."""
    camp = obs.get("campaign") or {}
    rpg = obs.get("rpg_combat") or {}
    world = obs.get("interactive_world") or {}
    econ = obs.get("economy") or {}
    soc = obs.get("social_sandbox") or {}

    caps_triggered: list[str] = []
    cap_max = 100.0
    deficits: list[str] = []

    # P1: 7-Day Content Longevity & Story Depth (25 pts — WoW 1-20 Campaign Benchmark)
    unique_quests = int(camp.get("unique_quests", 0))
    story_days = int(camp.get("story_days", 0))
    multi_step_quests = int(camp.get("multi_step_quests", 0))
    lore_entries = int(camp.get("lore_entries", 0))
    factions = int(camp.get("faction_count", 0))
    quest_accept_ok = bool(camp.get("quest_flow_verified", False))
    p1 = (
        min(9.0, (unique_quests / 28.0) * 9.0)
        + min(6.0, (story_days / 7.0) * 6.0)
        + min(4.0, (multi_step_quests / 14.0) * 4.0)
        + min(3.0, (lore_entries / 12.0) * 3.0)
        + min(2.0, (factions / 4.0) * 2.0)
        + (1.0 if quest_accept_ok else 0.0)
    )
    if unique_quests < 14 or story_days < 7:
        cap_max = min(cap_max, 42.0)
        caps_triggered.append(
            f"CAP<=42: Insufficient 7-day unique content (quests={unique_quests}/28, story_days={story_days}/7)"
        )
        deficits.append("Build 7-day branching campaign (7 daily story chapters, 28+ unique multi-step quests, 4 faction rep ladders)")

    # P2: Leveling, Talents, Gear & Active Combat Loop (20 pts — WoW / Action RPG)
    max_level = int(rpg.get("max_level", 0))
    classes_count = int(rpg.get("classes_count", 0))
    skills_count = int(rpg.get("skills_count", 0))
    gear_slots = int(rpg.get("gear_slots", 0))
    combat_ok = bool(rpg.get("combat_verified", False))
    bosses_count = int(rpg.get("bosses_count", 0))
    xp_levelup_ok = bool(rpg.get("xp_gain_verified", False))
    p2 = (
        min(4.0, (max_level / 20.0) * 4.0)
        + min(3.0, (classes_count / 4.0) * 3.0)
        + min(3.0, (skills_count / 12.0) * 3.0)
        + min(3.0, (gear_slots / 4.0) * 3.0)
        + (3.5 if combat_ok else 0.0)
        + min(2.0, (bosses_count / 4.0) * 2.0)
        + (1.5 if xp_levelup_ok else 0.0)
    )
    if not (combat_ok and xp_levelup_ok and max_level >= 10):
        cap_max = min(cap_max, 45.0)
        caps_triggered.append(
            f"CAP<=45: Missing real leveling & active combat loop (max_lv={max_level}, combat={combat_ok}, xp={xp_levelup_ok})"
        )
        deficits.append("Implement Lv 1-20 XP/talent/gear progression + live enemy/boss combat with skills, cooldowns & loot drops")

    # P3: Interactive World Objects & Survival Gathering (20 pts — WoW / Valheim)
    obj_count = int(world.get("interactive_object_count", 0))
    obj_kinds = int(world.get("distinct_object_kinds", 0))
    interact_ok = bool(world.get("stateful_interact_verified", False))
    survival_ok = bool(world.get("survival_building_verified", False))
    rested_inn_ok = bool(world.get("rested_inn_verified", False))
    p3 = (
        min(7.0, (obj_count / 32.0) * 7.0)
        + min(5.0, (obj_kinds / 7.0) * 5.0)
        + (4.0 if interact_ok else 0.0)
        + (2.5 if survival_ok else 0.0)
        + (1.5 if rested_inn_ok else 0.0)
    )
    if obj_count < 16 or not interact_ok:
        cap_max = min(cap_max, 55.0)
        caps_triggered.append(
            f"CAP<=55: Sparse interactive world (objects={obj_count}/32, kinds={obj_kinds}/7, interact={interact_ok})"
        )
        deficits.append("Populate 32+ stateful interactive world objects across 4 zones (chests, ore veins, herbs, doors, forges, inns, obelisks)")

    # P4: Living Economy, Vendors, P2P Trade & Auction House (20 pts — WoW Economy)
    vendor_ok = bool(econ.get("vendor_buy_sell_verified", False))
    ah_ok = bool(econ.get("auction_house_verified", False))
    p2p_ok = bool(econ.get("p2p_trade_verified", False))
    craft_ok = bool(econ.get("multi_step_craft_verified", False))
    gold_sink_ok = bool(econ.get("gold_sink_verified", False))
    regional_price_ok = bool(econ.get("regional_price_variance_ok", False))
    p4 = (
        (4.0 if vendor_ok else 0.0)
        + (5.0 if ah_ok else 0.0)
        + (4.0 if p2p_ok else 0.0)
        + (3.5 if craft_ok else 0.0)
        + (2.0 if gold_sink_ok else 0.0)
        + (1.5 if regional_price_ok else 0.0)
    )
    if not (vendor_ok and ah_ok and p2p_ok):
        cap_max = min(cap_max, 52.0)
        caps_triggered.append(
            f"CAP<=52: Missing full MMO economy (vendor={vendor_ok}, auction_house={ah_ok}, p2p_trade={p2p_ok})"
        )
        deficits.append("Build NPC vendors, Auction House order book with listing-fee gold sinks, atomic zero-dupe P2P trade, and multi-tier crafting")

    # P5: Social, Co-Op, Sandbox Vehicles & Living AI World (15 pts — Roblox / GTA / CereWorld AI)
    players_ok = bool(soc.get("multiplayer_roster_ok", False))
    chat_ok = bool(soc.get("spatial_chat_ai_ok", False))
    rumor_ok = bool(soc.get("epistemic_rumor_ok", False))
    dungeon_ok = bool(soc.get("wfc_dungeon_ok", False))
    ghost_ok = bool(soc.get("ghost_future_ok", False))
    engage_ok = bool(soc.get("streak_achievements_ok", False))
    p5 = (
        (2.5 if players_ok else 0.0)
        + (2.5 if chat_ok else 0.0)
        + (2.5 if rumor_ok else 0.0)
        + (2.5 if dungeon_ok else 0.0)
        + (2.5 if ghost_ok else 0.0)
        + (2.5 if engage_ok else 0.0)
    )

    # Optional Platform World-Systems Gate (Levels 1->100 + 32-NPC Theme Cast + Theme Gating + Anti-Inflation)
    wsys = obs.get("world_systems")
    world_systems_ok: bool | None = None
    if isinstance(wsys, dict) and wsys:
        prog_ok = bool(wsys.get("progression_1_to_100_ok", False))
        rbac_ok = bool(wsys.get("owner_toggle_rbac_403_ok", False))
        npc_ok = bool(wsys.get("theme_npc_cast_8plus_ok", False))
        gate_ok = bool(wsys.get("theme_gating_403_ok", False))
        anti_ok = bool(wsys.get("anti_inflation_ok", False))
        world_systems_ok = bool(prog_ok and rbac_ok and npc_ok and gate_ok and anti_ok)
        if not world_systems_ok:
            cap_max = min(cap_max, 70.0)
            caps_triggered.append(
                f"CAP<=70: Platform world-systems gate failed (prog100={prog_ok}, rbac403={rbac_ok}, npcs8+={npc_ok}, theme403={gate_ok}, anti_infl={anti_ok})"
            )
            deficits.append("Ensure all worlds pass Level 1-100 progression curve, Owner RBAC 403, 8+ theme NPCs, 450+ theme-gated catalog items, and anti-inflation playtime audit")

    raw_total = round(p1 + p2 + p3 + p4 + p5, 1)
    honest_total = round(min(cap_max, raw_total), 1)

    pillars = [
        {"id": "G1", "name": "7-Day Content Longevity & Story (WoW Campaign)", "score": round(p1, 1), "max_pts": 25.0},
        {"id": "G2", "name": "Leveling, Talents, Gear & Active Combat", "score": round(p2, 1), "max_pts": 20.0},
        {"id": "G3", "name": "Interactive World Objects & Gathering (Valheim)", "score": round(p3, 1), "max_pts": 20.0},
        {"id": "G4", "name": "Living Economy, Vendors, P2P Trade & Auction House", "score": round(p4, 1), "max_pts": 20.0},
        {"id": "G5", "name": "Social, Sandbox, Rumors & AI Living World", "score": round(p5, 1), "max_pts": 15.0},
    ]

    return {
        "schema": "cereworld.gameplay_depth_bench.v1",
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "honest_gameplay_score_100": honest_total,
        "uncapped_raw_score_100": raw_total,
        "anti_shallow_cap_max": cap_max,
        "gameplay_tier": classify_gameplay_tier(honest_total),
        "caps_triggered": caps_triggered,
        "pillars": pillars,
        "world_systems_gates_passed": world_systems_ok,
        "top_gameplay_deficits": deficits,
        "observations": obs,
    }


def run_live_gameplay_bench(
    *,
    router_url: str = "http://127.0.0.1:18496",
    out_dir: Path = Path("/var/lib/axon-forge/benchmarks/gameworldbench/gameplay_depth"),
    device: str = "cpu",
) -> dict[str, Any]:
    assert_safe_device(device)
    base = assert_safe_url(router_url).rstrip("/")
    d = assert_safe_path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    test_uid = f"gdepth_tester_{int(time.time()) % 100000}"

    # --- Probe P1: 7-Day Campaign & Quests ---
    c_camp, camp_doc = _http_json(f"{base}/v1/rpg/campaign?user={test_uid}")
    quest_flow_ok = False
    if c_camp == 200 and camp_doc.get("quests"):
        first_qid = str(camp_doc["quests"][0].get("quest_id") or "")
        if first_qid:
            ca, da = _http_json(f"{base}/v1/rpg/quest/accept", "POST", {"user_id": test_uid, "quest_id": first_qid})
            cp, dp = _http_json(f"{base}/v1/rpg/quest/progress", "POST", {"user_id": test_uid, "quest_id": first_qid, "step_delta": 1})
            quest_flow_ok = bool(ca == 200 and da.get("ok") and cp == 200 and dp.get("ok"))
    camp_obs = {
        "endpoint_code": c_camp,
        "unique_quests": len(camp_doc.get("quests") or []) if c_camp == 200 else 0,
        "story_days": len(camp_doc.get("chapters") or []) if c_camp == 200 else 0,
        "multi_step_quests": sum(1 for q in (camp_doc.get("quests") or []) if len(q.get("steps") or []) >= 2) if c_camp == 200 else 0,
        "lore_entries": len(camp_doc.get("lore") or []) if c_camp == 200 else 0,
        "faction_count": len(camp_doc.get("factions") or []) if c_camp == 200 else 0,
        "quest_flow_verified": quest_flow_ok,
    }

    # --- Probe P2: Leveling, Talents, Gear & Active Combat ---
    c_char, char_doc = _http_json(f"{base}/v1/rpg/character?user={test_uid}")
    combat_ok = False
    xp_ok = False
    if c_char == 200:
        xp_before = int((char_doc.get("character") or {}).get("xp", 0))
        enemies = char_doc.get("zone_enemies") or []
        eid = str(enemies[0].get("enemy_id") or "sanctum_wraith") if enemies else "sanctum_wraith"
        ce, de = _http_json(f"{base}/v1/rpg/combat/engage", "POST", {"user_id": test_uid, "enemy_id": eid, "skill_id": "basic_strike"})
        if ce == 200 and de.get("ok"):
            # Finish encounter in up to 8 turns to verify real kill + XP + loot
            for _ in range(8):
                if de.get("victory"):
                    break
                ce, de = _http_json(f"{base}/v1/rpg/combat/engage", "POST", {"user_id": test_uid, "enemy_id": eid, "skill_id": "aether_slash"})
            combat_ok = bool(de.get("damage_dealt", 0) > 0 and de.get("victory"))
            xp_after = int((de.get("character") or {}).get("xp", 0))
            xp_ok = xp_after > xp_before
    rpg_obs = {
        "endpoint_code": c_char,
        "max_level": int(char_doc.get("max_level", 0)) if c_char == 200 else 0,
        "classes_count": len(char_doc.get("classes") or []) if c_char == 200 else 0,
        "skills_count": len(char_doc.get("all_skills") or []) if c_char == 200 else 0,
        "gear_slots": len((char_doc.get("character") or {}).get("equipment") or {}) if c_char == 200 else 0,
        "bosses_count": sum(1 for e in (char_doc.get("all_enemies") or []) if e.get("is_boss")) if c_char == 200 else 0,
        "combat_verified": combat_ok,
        "xp_gain_verified": xp_ok,
    }

    # --- Probe P3: Interactive World Objects & Survival Gathering ---
    c_obj, obj_doc = _http_json(f"{base}/v1/rpg/world/objects?user={test_uid}")
    interact_ok = False
    rested_ok = False
    objs = (obj_doc.get("objects") or []) if c_obj == 200 else []
    if objs:
        harvestable = next((o for o in objs if o.get("kind") in ("chest", "ore_vein", "herb_node")), objs[0])
        ci, di = _http_json(f"{base}/v1/rpg/world/interact", "POST", {"user_id": test_uid, "object_id": harvestable["object_id"]})
        interact_ok = bool(ci == 200 and di.get("ok") and (di.get("rewards") or di.get("xp_gained", 0) > 0))
        inn = next((o for o in objs if o.get("kind") == "inn_hearth"), None)
        if inn:
            cr, dr = _http_json(f"{base}/v1/rpg/world/interact", "POST", {"user_id": test_uid, "object_id": inn["object_id"]})
            rested_ok = bool(cr == 200 and dr.get("ok") and dr.get("rested_xp_bonus", 0) > 0)
    c_surv, d_surv = _http_json(f"{base}/v1/omniworld/survival/build", "POST", {"piece_id": "lantern_post", "x": 14, "z": 14})
    world_obs = {
        "endpoint_code": c_obj,
        "interactive_object_count": len(objs),
        "distinct_object_kinds": len({o.get("kind") for o in objs if o.get("kind")}),
        "stateful_interact_verified": interact_ok,
        "rested_inn_verified": rested_ok,
        "survival_building_verified": bool(c_surv == 200 and d_surv.get("ok") is not None),
    }

    # --- Probe P4: Living Economy, Vendors, P2P Trade & Auction House ---
    c_mkt, mkt_doc = _http_json(f"{base}/v1/rpg/market/listings?user={test_uid}")
    vendor_ok = False
    ah_ok = False
    p2p_ok = False
    craft_ok = False
    gold_sink_ok = False
    regional_ok = False
    if c_mkt == 200:
        regional_ok = bool(mkt_doc.get("regional_price_spread_pct", 0) > 0)
        cb, db = _http_json(f"{base}/v1/rpg/vendor/buy", "POST", {"user_id": test_uid, "item_id": "health_potion", "qty": 1})
        cs, ds = _http_json(f"{base}/v1/rpg/vendor/sell", "POST", {"user_id": test_uid, "item_id": "health_potion", "qty": 1})
        vendor_ok = bool(cb == 200 and db.get("ok") and cs == 200 and ds.get("ok") and db.get("unit_price", 0) > ds.get("unit_price", 0))
        cl, dl = _http_json(f"{base}/v1/rpg/market/list", "POST", {"seller_id": test_uid, "item_id": "iron_ore", "qty": 1, "price_gold": 35})
        if cl == 200 and dl.get("listing_id"):
            gold_sink_ok = bool(dl.get("listing_fee_gold", 0) > 0)
            cbo, dbo = _http_json(f"{base}/v1/rpg/market/buyout", "POST", {"buyer_id": f"{test_uid}_buyer", "listing_id": dl["listing_id"]})
            ah_ok = bool(cbo == 200 and dbo.get("ok") and dbo.get("escrow_conserved"))
        ct, dt = _http_json(
            f"{base}/v1/rpg/trade/execute",
            "POST",
            {"from_user": test_uid, "to_user": f"{test_uid}_peer", "offer_gold": 10, "request_item_id": "iron_ore", "request_qty": 1},
        )
        p2p_ok = bool(ct == 200 and dt.get("ok") and dt.get("zero_dupe_verified"))
        cc, dc = _http_json(f"{base}/v1/rpg/craft", "POST", {"user_id": test_uid, "recipe_id": "aether_blade"})
        craft_ok = bool(cc == 200 and dc.get("ok"))
    econ_obs = {
        "endpoint_code": c_mkt,
        "vendor_buy_sell_verified": vendor_ok,
        "auction_house_verified": ah_ok,
        "p2p_trade_verified": p2p_ok,
        "multi_step_craft_verified": craft_ok,
        "gold_sink_verified": gold_sink_ok,
        "regional_price_variance_ok": regional_ok,
    }

    # --- Probe P5: Social, Sandbox, Rumors & AI Living World ---
    c_pl, d_pl = _http_json(f"{base}/v1/worlds/aethergate_frontier/players?shard=shard_1")
    c_ch, d_ch = _http_json(
        f"{base}/v1/worlds/aethergate_frontier/chat",
        "POST",
        {"sender_id": test_uid, "text": "Hello Melete!", "channel": "local", "pos": [0, 0, 0]},
    )
    c_rm, d_rm = _http_json(f"{base}/v1/omniworld/rumor/action", "POST", {"action": "heist"})
    c_dn, d_dn = _http_json(f"{base}/v1/omniworld/dungeon/enter", "POST", {"seed": 777})
    c_gh, d_gh = _http_json(f"{base}/v1/omniworld/ghost-future", "POST", {})
    c_eg, d_eg = _http_json(f"{base}/v1/engagement/dashboard?user={test_uid}&world=aethergate_frontier")
    soc_obs = {
        "multiplayer_roster_ok": bool(c_pl == 200 and len(d_pl.get("ai_citizens") or []) >= 2),
        "spatial_chat_ai_ok": bool(c_ch == 200 and d_ch.get("ai_reply")),
        "epistemic_rumor_ok": bool(c_rm == 200 and d_rm.get("ok")),
        "wfc_dungeon_ok": bool(c_dn == 200 and d_dn.get("ok")),
        "ghost_future_ok": bool(c_gh == 200 and d_gh.get("ok")),
        "streak_achievements_ok": bool(c_eg == 200 and len(d_eg.get("achievements") or []) >= 6),
    }

    # --- Probe P6 (WorldDesignBench v1): Multi-World Quality, Honest Playtime, 1->100 Progression, 32-NPC Cast & Theme Gating ---
    wd_report: dict[str, Any] | None = None
    world_systems_obs: dict[str, Any] = {}
    try:
        from cereworld_world_design_bench import probe_all_live_worlds  # type: ignore[import-not-found]
        wd_report = probe_all_live_worlds(router_url=base)
        worlds_list = wd_report.get("worlds") or []
        world_systems_obs = {
            "avg_world_quality_score": wd_report.get("avg_world_quality_score", 0.0),
            "all_worlds_gates_pass": bool(wd_report.get("all_worlds_gates_pass", False)),
            "progression_1_to_100_ok": all(bool(w.get("live_gates", {}).get("progression_1_to_100_ok")) for w in worlds_list) and bool(worlds_list),
            "owner_toggle_rbac_403_ok": all(bool(w.get("live_gates", {}).get("owner_toggle_rbac_403_ok")) for w in worlds_list) and bool(worlds_list),
            "theme_npc_cast_8plus_ok": all(bool(w.get("live_gates", {}).get("theme_npc_cast_8plus_ok")) for w in worlds_list) and bool(worlds_list),
            "theme_gating_403_ok": all(bool(w.get("live_gates", {}).get("theme_gating_403_ok")) for w in worlds_list) and bool(worlds_list),
            "anti_inflation_ok": all(bool(w.get("live_gates", {}).get("anti_inflation_ok")) for w in worlds_list) and bool(worlds_list),
        }
    except Exception as exc:
        world_systems_obs = {"error": str(exc)}

    rep = score_gameplay_observations(
        {
            "campaign": camp_obs,
            "rpg_combat": rpg_obs,
            "interactive_world": world_obs,
            "economy": econ_obs,
            "social_sandbox": soc_obs,
            "world_systems": world_systems_obs,
        }
    )
    rep["world_design_bench"] = wd_report
    rep["router_url"] = base
    rep["wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

    (d / "gameplay_depth_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    md_lines = [
        "# CereWorld Honest Gameplay & 7-Day Content Depth Audit",
        "",
        f"- **Honest Gameplay Score:** **{rep['honest_gameplay_score_100']} / 100** — `{rep['gameplay_tier']}`",
        f"- **Uncapped Raw Score:** {rep['uncapped_raw_score_100']} / 100 (Anti-Shallow Cap: `<= {rep['anti_shallow_cap_max']}`)",
        "",
        "## 5-Pillar Breakdown",
    ]
    for p in rep["pillars"]:
        md_lines.append(f"- **{p['id']} {p['name']}:** `{p['score']} / {p['max_pts']}`")
    if wd_report and wd_report.get("worlds"):
        md_lines += [
            "",
            f"## Multi-World Quality, Honest Playtime & Platform Systems (Avg: `{wd_report['avg_world_quality_score']} / 100`)",
            "",
            "| World | Theme | Quality | Honest Playtime | Lv 1-100 | NPCs | Items | Live Gates |",
            "|---|---|---:|---|---|---:|---:|---|",
        ]
        for w in wd_report["worlds"]:
            ctx = w.get("context") or {}
            badge = ((w.get("playtime") or {}).get("anti_inflation_audit") or {}).get("honest_badge_text", "—")
            lv_s = f"ON ({ctx.get('progression_preset', 'mmo')})" if ctx.get("levels_enabled") else "OFF"
            g_s = "PASS (7/7)" if (w.get("live_gates") or {}).get("all_live_gates_pass") else "FAIL"
            md_lines.append(
                f"| `{w['world_id']}` | `{ctx.get('primary_theme','')}` | **{w['world_quality_score']}** | {badge} | {lv_s} | {ctx.get('npc_cast_count',0)} | {ctx.get('catalog_items_matching',0)} | {g_s} |"
            )
    md_lines += ["", "## Active Anti-Shallow Caps"]
    for c in rep["caps_triggered"] or ["None"]:
        md_lines.append(f"- {c}")
    md_lines += ["", "## Top Gameplay Deficits"]
    for df in rep["top_gameplay_deficits"] or ["None"]:
        md_lines.append(f"- {df}")
    (d / "gameplay_depth_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return rep


def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    # 1. Safety guards
    safe_ok = True
    for bad in ("cuda:1", "cere-t4", "http://127.0.0.1:18307"):
        try:
            assert_safe_device(bad)
            safe_ok = False
        except GameplayBenchSafetyError:
            pass
    try:
        assert_safe_url("http://127.0.0.1:18308/v1/test")
        safe_ok = False
    except GameplayBenchSafetyError:
        pass
    try:
        assert_safe_path(Path("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json"))
        safe_ok = False
    except GameplayBenchSafetyError:
        pass
    checks["gpu1_and_baseline_refused"] = safe_ok
    if not safe_ok:
        wrong_acc += 1

    # 2. Shallow world (social/sandbox works, zero 7-day RPG/economy) MUST score honestly < 45 with caps!
    shallow = score_gameplay_observations(
        {
            "campaign": {},
            "rpg_combat": {},
            "interactive_world": {"survival_building_verified": True},
            "economy": {},
            "social_sandbox": {
                "multiplayer_roster_ok": True,
                "spatial_chat_ai_ok": True,
                "epistemic_rumor_ok": True,
                "wfc_dungeon_ok": True,
                "ghost_future_ok": True,
                "streak_achievements_ok": True,
            },
        }
    )
    checks["shallow_world_honestly_low"] = (
        shallow["honest_gameplay_score_100"] < 30.0 and len(shallow["caps_triggered"]) >= 4
    )
    if not checks["shallow_world_honestly_low"]:
        wrong_acc += 1

    # 3. Full 7-day WoW+Valheim+GTA+Roblox world MUST score >= 95 with 0 caps!
    rich = score_gameplay_observations(
        {
            "campaign": {
                "unique_quests": 28,
                "story_days": 7,
                "multi_step_quests": 21,
                "lore_entries": 16,
                "faction_count": 4,
                "quest_flow_verified": True,
            },
            "rpg_combat": {
                "max_level": 20,
                "classes_count": 4,
                "skills_count": 16,
                "gear_slots": 4,
                "bosses_count": 4,
                "combat_verified": True,
                "xp_gain_verified": True,
            },
            "interactive_world": {
                "interactive_object_count": 36,
                "distinct_object_kinds": 8,
                "stateful_interact_verified": True,
                "rested_inn_verified": True,
                "survival_building_verified": True,
            },
            "economy": {
                "vendor_buy_sell_verified": True,
                "auction_house_verified": True,
                "p2p_trade_verified": True,
                "multi_step_craft_verified": True,
                "gold_sink_verified": True,
                "regional_price_variance_ok": True,
            },
            "social_sandbox": {
                "multiplayer_roster_ok": True,
                "spatial_chat_ai_ok": True,
                "epistemic_rumor_ok": True,
                "wfc_dungeon_ok": True,
                "ghost_future_ok": True,
                "streak_achievements_ok": True,
            },
        }
    )
    checks["full_7day_world_scores_aaa"] = (
        rich["honest_gameplay_score_100"] >= 95.0 and len(rich["caps_triggered"]) == 0
    )
    if not checks["full_7day_world_scores_aaa"]:
        wrong_acc += 1

    # 4. World-Systems gate enforcement (broken progression/NPC/theme-gating caps at <=70; valid passes cleanly)
    rich_broken_ws = score_gameplay_observations(
        {
            **rich["observations"],
            "world_systems": {
                "progression_1_to_100_ok": False,
                "owner_toggle_rbac_403_ok": True,
                "theme_npc_cast_8plus_ok": False,
                "theme_gating_403_ok": True,
                "anti_inflation_ok": True,
            },
        }
    )
    rich_valid_ws = score_gameplay_observations(
        {
            **rich["observations"],
            "world_systems": {
                "progression_1_to_100_ok": True,
                "owner_toggle_rbac_403_ok": True,
                "theme_npc_cast_8plus_ok": True,
                "theme_gating_403_ok": True,
                "anti_inflation_ok": True,
            },
        }
    )
    checks["world_systems_gate_enforced"] = (
        rich_broken_ws["honest_gameplay_score_100"] <= 70.0
        and rich_broken_ws["world_systems_gates_passed"] is False
        and rich_valid_ws["honest_gameplay_score_100"] >= 95.0
        and rich_valid_ws["world_systems_gates_passed"] is True
    )
    if not checks["world_systems_gate_enforced"]:
        wrong_acc += 1

    return {
        "schema": "cereworld.gameplay_depth_bench.selftest.v1",
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "checks": checks,
        "calibration": {
            "shallow_world_score": shallow["honest_gameplay_score_100"],
            "full_7day_world_score": rich["honest_gameplay_score_100"],
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Honest Gameplay & 7-Day Content Depth Benchmark")
    ap.add_argument("--self-test", action="store_true", help="Run calibration and safety self-tests")
    ap.add_argument("--run", action="store_true", help="Run live gameplay depth probe against router")
    ap.add_argument("--router-url", type=str, default="http://127.0.0.1:18496")
    ap.add_argument("--out-dir", type=str, default="/var/lib/axon-forge/benchmarks/gameworldbench/gameplay_depth")
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1

    if args.run:
        rep = run_live_gameplay_bench(router_url=args.router_url, out_dir=Path(args.out_dir), device=args.device)
        summary = {
            "ok": True,
            "wall_ms": rep["wall_ms"],
            "honest_gameplay_score_100": rep["honest_gameplay_score_100"],
            "gameplay_tier": rep["gameplay_tier"],
            "anti_shallow_cap_max": rep["anti_shallow_cap_max"],
            "world_systems_gates_passed": rep.get("world_systems_gates_passed"),
            "world_design_avg_score": (rep.get("world_design_bench") or {}).get("avg_world_quality_score"),
            "pillars": rep["pillars"],
            "caps_triggered": rep["caps_triggered"],
            "report_md": str(Path(args.out_dir) / "gameplay_depth_report.md"),
        }
        print(json.dumps(summary, indent=2))
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
