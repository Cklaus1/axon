#!/usr/bin/env python3
"""CereWorld Player Engagement Engine (Wave 7) — All 6 Steam × Roblox Retention Loops.

Pure stdlib, zero external dependencies, atomic persistence, strict GPU-1 & frozen-baseline guards:
  1. 30-Second Guided First-Win Starter Quest (FTUE)
  2. Achievements & Badges with Real Global Rarity %
  3. Server-Authoritative 7-Day Escalating Login Streak Calendar + 3 Rotating Daily Quests (UTC)
  4. Friends Social Graph + 1-Click "Join Friend" Presence + +15% Squad Party Buff
  5. World Community Hub (Player Screenshots & Importable 3D Blueprints Gallery + Dedup Likes)
  6. Per-World Leaderboards & Owner-Scheduled LiveOps Events + Melete Welcome-Back Recap
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import secrets
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

try:
    from cereworld_worldpack_config import _is_forbidden_text, sanitize_world_id  # type: ignore[import-not-found]
    from cereworld_world_lobby_and_tenants import WorldTenantStore, sanitize_user_id  # type: ignore[import-not-found]
except ImportError:
    import sys as _sys

    _sys.path.insert(0, str(Path(__file__).resolve().parent))
    from cereworld_worldpack_config import _is_forbidden_text, sanitize_world_id  # type: ignore[import-not-found]
    from cereworld_world_lobby_and_tenants import WorldTenantStore, sanitize_user_id  # type: ignore[import-not-found]

SCHEMA = "cereworld.engagement.v1"

STARTER_STEPS: list[dict[str, Any]] = [
    {"id": "greet_mel", "title": "Greet Melete in Proximity Chat", "reward_gold": 50, "reward_xp": 40},
    {"id": "drive_vehicle", "title": "Click & Drive the Crimson GT Coupe", "reward_gold": 75, "reward_xp": 60},
    {"id": "build_or_explore", "title": "Place 1 Survival Piece or Enter a Dungeon", "reward_gold": 100, "reward_xp": 80},
]

ACHIEVEMENTS: list[dict[str, Any]] = [
    {"id": "pioneer_30s", "name": "30-Second Pioneer", "icon": "⚡", "desc": "Completed all 3 starter milestones on arrival.", "points": 25},
    {"id": "speedway_drifter", "name": "Speedway Drifter", "icon": "🏎️", "desc": "Drove a 3D vehicle in Aethergate or Sunset Speedway.", "points": 20},
    {"id": "courier_interceptor", "name": "Courier Interceptor", "icon": "🗡️", "desc": "Intercepted a fleeing rumor courier before town arrival.", "points": 35},
    {"id": "master_architect", "name": "Master Architect", "icon": "🏛️", "desc": "Placed a survival base structure or published a 3D blueprint.", "points": 30},
    {"id": "rift_conqueror", "name": "Rift Conqueror", "icon": "🌀", "desc": "Cleared a procedural NavMesh-solvable WFC dungeon.", "points": 40},
    {"id": "social_butterfly", "name": "Social Butterfly", "icon": "💬", "desc": "Chatted nearby, joined a Huddle, or added a friend.", "points": 15},
    {"id": "world_creator", "name": "World Creator", "icon": "🌍", "desc": "Created or forked your own multi-tenant CereWorld.", "points": 50},
    {"id": "streak_legend_7d", "name": "7-Day Legend", "icon": "🔥", "desc": "Reached Day 7 on the server-authoritative login streak.", "points": 75},
]
ACHIEVEMENT_MAP: dict[str, dict[str, Any]] = {a["id"]: a for a in ACHIEVEMENTS}

STREAK_CALENDAR: list[dict[str, Any]] = [
    {"day": 1, "reward_gold": 50, "bonus_item": "Starter Torch Blueprint"},
    {"day": 2, "reward_gold": 75, "bonus_item": "+10 Stone & Wood Pack"},
    {"day": 3, "reward_gold": 100, "bonus_item": "+10 Obsidian Blocks"},
    {"day": 4, "reward_gold": 125, "bonus_item": "Neon Rim Paint Kit"},
    {"day": 5, "reward_gold": 150, "bonus_item": "+2 Emerald Crystal Shards"},
    {"day": 6, "reward_gold": 200, "bonus_item": "Starlight Lantern Blueprint"},
    {"day": 7, "reward_gold": 500, "bonus_item": "Exclusive Emerald Crown Aura + VIP Blueprint Pack"},
]

DAILY_QUEST_POOL: list[dict[str, Any]] = [
    {"id": "dq_chat", "title": "Say hello in Proximity Chat or /shout", "event": "chat_sent", "target": 1, "reward_gold": 40, "reward_xp": 35},
    {"id": "dq_drive", "title": "Take a 3D vehicle for a spin", "event": "drive_vehicle", "target": 1, "reward_gold": 50, "reward_xp": 45},
    {"id": "dq_build", "title": "Build a 3D prop or survival piece", "event": "build_or_explore", "target": 1, "reward_gold": 60, "reward_xp": 50},
    {"id": "dq_dungeon", "title": "Explore a procedural WFC Dungeon", "event": "dungeon_clear", "target": 1, "reward_gold": 80, "reward_xp": 70},
    {"id": "dq_social", "title": "Like a Community Blueprint or add a friend", "event": "social_action", "target": 1, "reward_gold": 45, "reward_xp": 40},
]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_day(now: datetime | None = None) -> str:
    return (_utc_now() if now is None else now).strftime("%Y-%m-%d")


def _daily_quests_for_date(utc_day: str) -> list[dict[str, Any]]:
    h = int(hashlib.sha256(f"daily:{utc_day}".encode("utf-8")).hexdigest()[:8], 16)
    picks: list[dict[str, Any]] = []
    n = len(DAILY_QUEST_POOL)
    for i in range(3):
        picks.append(copy.deepcopy(DAILY_QUEST_POOL[(h + i * 2) % n]))
    return picks


def _seed_state() -> dict[str, Any]:
    now = _utc_now()
    end_ev = (now + timedelta(hours=48)).isoformat()
    return {
        "schema": SCHEMA,
        "players": {
            "cklaus": {
                "user_id": "cklaus",
                "gold": 450,
                "xp": 320,
                "starter_done": ["greet_mel", "drive_vehicle"],
                "achievements": ["speedway_drifter", "world_creator", "master_architect"],
                "streak_day": 3,
                "last_claim_utc_day": "",
                "daily_progress": {},
                "daily_claimed": {},
                "friends": ["kael_builder", "lyra_mod", "orion_scout"],
            },
            "kael_builder": {
                "user_id": "kael_builder",
                "gold": 380,
                "xp": 290,
                "starter_done": ["greet_mel", "drive_vehicle", "build_or_explore"],
                "achievements": ["pioneer_30s", "courier_interceptor", "master_architect"],
                "streak_day": 5,
                "last_claim_utc_day": "",
                "daily_progress": {},
                "daily_claimed": {},
                "friends": ["cklaus", "lyra_mod"],
            },
            "orion_scout": {
                "user_id": "orion_scout",
                "gold": 260,
                "xp": 180,
                "starter_done": ["greet_mel", "drive_vehicle", "build_or_explore"],
                "achievements": ["pioneer_30s", "rift_conqueror"],
                "streak_day": 2,
                "last_claim_utc_day": "",
                "daily_progress": {},
                "daily_claimed": {},
                "friends": ["cklaus"],
            },
        },
        "community": {
            "aethergate_frontier": [
                {
                    "item_id": "comm_bp_sanctum_outpost",
                    "world_id": "aethergate_frontier",
                    "author_id": "kael_builder",
                    "kind": "blueprint",
                    "title": "Obsidian Bridge Watchtower Blueprint",
                    "description": "4-piece fortified Sanctum entrance with twin emerald lanterns and glass lookout roof. 1-click importable!",
                    "image_url": "/v1/media/files/world_aethergate_cover.png",
                    "blueprint_entities": [
                        {"kind": "tower", "label": "Watchtower North", "x": -6.0, "z": 10.5, "scale": 1.0},
                        {"kind": "crystal", "label": "Beacon Crystal", "x": -6.0, "z": 13.0, "scale": 0.9},
                    ],
                    "likes": 19,
                    "likers": [],
                    "created_at": now.isoformat(),
                },
                {
                    "item_id": "comm_shot_mel_dusk",
                    "world_id": "aethergate_frontier",
                    "author_id": "orion_scout",
                    "kind": "screenshot",
                    "title": "Melete under the Aurora Starfield",
                    "description": "Captured right after clearing the Observatory WFC Dungeon!",
                    "image_url": "/v1/media/files/melete_avatar_layerB_zimage.png",
                    "blueprint_entities": [],
                    "likes": 14,
                    "likers": [],
                    "created_at": now.isoformat(),
                },
            ],
            "sunset_speedway": [
                {
                    "item_id": "comm_bp_pit_arch",
                    "world_id": "sunset_speedway",
                    "author_id": "vega_driver",
                    "kind": "blueprint",
                    "title": "Golden Sunset Pit-Lane Arch",
                    "description": "Dual illuminated start/finish towers for drift time trials.",
                    "image_url": "/v1/media/files/world_sunset_speedway_cover.png",
                    "blueprint_entities": [
                        {"kind": "bridge", "label": "Start Gantry", "x": 4.6, "z": 14.0, "scale": 1.1},
                    ],
                    "likes": 11,
                    "likers": [],
                    "created_at": now.isoformat(),
                },
            ],
        },
        "leaderboards": {
            "aethergate_frontier": {
                "architect_score": {"kael_builder": 940, "cklaus": 820, "orion_scout": 510, "lyra_mod": 460},
                "dungeon_depth": {"orion_scout": 7, "kael_builder": 5, "cklaus": 4},
            },
            "sunset_speedway": {
                "best_drift_score": {"vega_driver": 4850, "cklaus": 4210, "kael_builder": 3690},
            },
            "zen_sanctuary": {
                "architect_score": {"lyra_mod": 1120, "cklaus": 780},
            },
        },
        "events": {
            "aethergate_frontier": [
                {
                    "event_id": "ev_double_gold_weekend",
                    "world_id": "aethergate_frontier",
                    "title": "Emerald Sanctum Double-Gold & Courier Event",
                    "description": "All WFC dungeon clears, survival builds, and courier intercepts grant 2x Gold & +15% Squad Party XP!",
                    "bonus_label": "2x Gold · Live Now",
                    "created_by": "cklaus",
                    "starts_at": now.isoformat(),
                    "ends_at": end_ev,
                },
            ],
            "sunset_speedway": [
                {
                    "event_id": "ev_sunset_time_trial",
                    "world_id": "sunset_speedway",
                    "title": "Golden-Hour Drift Time Trial",
                    "description": "Beat 4,500 drift points in the Crimson GT Coupe to unlock the Speedway Drifter badge!",
                    "bonus_label": "Time Trial · Live Now",
                    "created_by": "cklaus",
                    "starts_at": now.isoformat(),
                    "ends_at": end_ev,
                },
            ],
        },
    }


class EngagementEngineStore:
    """Server-authoritative engagement, streak, badges, friends, community & leaderboard store."""

    def __init__(self, state_path: Path = Path("/var/lib/axon-forge/engagement/engagement_state.json")) -> None:
        self.state_path = Path(state_path)
        if _is_forbidden_text(str(self.state_path)):
            raise ValueError("forbidden state_path")

    def _load(self) -> dict[str, Any]:
        if self.state_path.exists():
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        return _seed_state()

    def _save(self, st: dict[str, Any]) -> None:
        if _is_forbidden_text(json.dumps(st, sort_keys=True)):
            raise ValueError("forbidden GPU-1 or frozen-baseline reference detected")
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(self.state_path.parent), prefix=self.state_path.name + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(st, f, indent=2, sort_keys=True)
            os.replace(tmp, self.state_path)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def _ensure_player(self, st: dict[str, Any], user_id: str) -> dict[str, Any]:
        uid = sanitize_user_id(user_id)
        players = st.setdefault("players", {})
        if uid not in players:
            players[uid] = {
                "user_id": uid,
                "gold": 250,
                "xp": 0,
                "starter_done": [],
                "achievements": [],
                "streak_day": 0,
                "last_claim_utc_day": "",
                "daily_progress": {},
                "daily_claimed": {},
                "friends": [],
            }
        return players[uid]

    def _grant_achievement(self, player: dict[str, Any], badge_id: str) -> bool:
        if badge_id not in ACHIEVEMENT_MAP:
            return False
        ach = player.setdefault("achievements", [])
        if badge_id not in ach:
            ach.append(badge_id)
            player["xp"] = int(player.get("xp", 0)) + int(ACHIEVEMENT_MAP[badge_id]["points"])
            return True
        return False

    def _achievement_catalog_with_rarity(self, st: dict[str, Any], user_id: str) -> list[dict[str, Any]]:
        players = st.get("players", {})
        total_p = max(1, len(players))
        p_ach = set((players.get(user_id) or {}).get("achievements", []))
        out: list[dict[str, Any]] = []
        for a in ACHIEVEMENTS:
            cnt = sum(1 for pl in players.values() if a["id"] in (pl.get("achievements") or []))
            rarity = round(100.0 * cnt / total_p, 1)
            out.append({
                **a,
                "unlocked": a["id"] in p_ach,
                "unlocked_count": cnt,
                "rarity_pct": rarity,
            })
        return out

    # 1 & 2. Gameplay Events -> Starter 30s Quest + Achievements + Daily Quest Progress
    def record_event(
        self,
        user_id: str,
        event: str,
        world_id: str = "aethergate_frontier",
        party_bonus: bool = False,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        uid = sanitize_user_id(user_id)
        wid = sanitize_world_id(world_id)
        st = self._load()
        p = self._ensure_player(st, uid)
        today = _utc_day(now)
        mult = 1.15 if party_bonus else 1.0

        newly_unlocked: list[str] = []
        gold_gained = 0
        xp_gained = 0

        # Starter 30s FTUE mapping
        starter_step_id = event if event in {s["id"] for s in STARTER_STEPS} else ""
        if event == "chat_sent":
            starter_step_id = "greet_mel"
        elif event == "dungeon_clear":
            starter_step_id = "build_or_explore"

        if starter_step_id and starter_step_id not in p.setdefault("starter_done", []):
            p["starter_done"].append(starter_step_id)
            step = next(s for s in STARTER_STEPS if s["id"] == starter_step_id)
            gold_gained += int(round(step["reward_gold"] * mult))
            xp_gained += int(round(step["reward_xp"] * mult))
            if len(p["starter_done"]) >= len(STARTER_STEPS):
                if self._grant_achievement(p, "pioneer_30s"):
                    newly_unlocked.append("pioneer_30s")

        # Event -> Achievements
        ev_badge_map = {
            "drive_vehicle": "speedway_drifter",
            "courier_intercept": "courier_interceptor",
            "build_or_explore": "master_architect",
            "blueprint_published": "master_architect",
            "dungeon_clear": "rift_conqueror",
            "chat_sent": "social_butterfly",
            "huddle_join": "social_butterfly",
            "social_action": "social_butterfly",
            "world_created": "world_creator",
        }
        b_id = ev_badge_map.get(event)
        if b_id and self._grant_achievement(p, b_id):
            newly_unlocked.append(b_id)

        # Update Daily Quest progress for today
        dp_day = p.setdefault("daily_progress", {}).setdefault(today, {})
        for dq in _daily_quests_for_date(today):
            if dq["event"] == event or (dq["event"] == "chat_sent" and event == "greet_mel"):
                dp_day[dq["id"]] = int(dp_day.get(dq["id"], 0)) + 1

        p["gold"] = int(p.get("gold", 0)) + gold_gained
        p["xp"] = int(p.get("xp", 0)) + xp_gained
        self._save(st)
        return {
            "ok": True,
            "user_id": uid,
            "world_id": wid,
            "event": event,
            "gold_gained": gold_gained,
            "xp_gained": xp_gained,
            "party_bonus_applied": party_bonus,
            "newly_unlocked_badges": newly_unlocked,
            "starter_done": list(p["starter_done"]),
        }

    # 3. Server-Authoritative 7-Day Streak Calendar + Daily Quest Claim
    def claim_daily_streak(self, user_id: str, now: datetime | None = None) -> dict[str, Any]:
        uid = sanitize_user_id(user_id)
        st = self._load()
        p = self._ensure_player(st, uid)
        cur_dt = _utc_now() if now is None else now
        today = _utc_day(cur_dt)
        yesterday = _utc_day(cur_dt - timedelta(days=1))
        last_day = str(p.get("last_claim_utc_day") or "")

        if last_day == today:
            return {
                "ok": True,
                "already_claimed": True,
                "streak_day": int(p.get("streak_day", 1)),
                "utc_day": today,
                "gold": int(p.get("gold", 0)),
            }

        if last_day == yesterday:
            next_day = (int(p.get("streak_day", 0)) % 7) + 1
        else:
            next_day = 1
        p["streak_day"] = next_day
        p["last_claim_utc_day"] = today
        cal = STREAK_CALENDAR[next_day - 1]
        p["gold"] = int(p.get("gold", 0)) + int(cal["reward_gold"])
        p["xp"] = int(p.get("xp", 0)) + 50
        unlocked: list[str] = []
        if next_day == 7 and self._grant_achievement(p, "streak_legend_7d"):
            unlocked.append("streak_legend_7d")
        self._save(st)
        return {
            "ok": True,
            "already_claimed": False,
            "streak_day": next_day,
            "utc_day": today,
            "reward": cal,
            "gold": p["gold"],
            "newly_unlocked_badges": unlocked,
        }

    def claim_daily_quest(self, user_id: str, quest_id: str, now: datetime | None = None) -> dict[str, Any]:
        uid = sanitize_user_id(user_id)
        st = self._load()
        p = self._ensure_player(st, uid)
        today = _utc_day(now)
        quests = {q["id"]: q for q in _daily_quests_for_date(today)}
        if quest_id not in quests:
            raise ValueError(f"quest {quest_id!r} not active today ({today})")
        q = quests[quest_id]
        claimed_today = p.setdefault("daily_claimed", {}).setdefault(today, [])
        if quest_id in claimed_today:
            return {"ok": True, "already_claimed": True, "quest_id": quest_id, "gold": p["gold"]}
        prog = int(p.get("daily_progress", {}).get(today, {}).get(quest_id, 0))
        if prog < int(q["target"]):
            raise ValueError(f"quest not complete yet ({prog}/{q['target']})")
        claimed_today.append(quest_id)
        p["gold"] = int(p.get("gold", 0)) + int(q["reward_gold"])
        p["xp"] = int(p.get("xp", 0)) + int(q["reward_xp"])
        self._save(st)
        return {"ok": True, "already_claimed": False, "quest_id": quest_id, "reward_gold": q["reward_gold"], "gold": p["gold"]}

    # 4. Friends Social Graph + Join-Friend Presence + Party Buff
    def add_friend(self, user_id: str, friend_id: str) -> dict[str, Any]:
        uid = sanitize_user_id(user_id)
        fid = sanitize_user_id(friend_id)
        if uid == fid:
            raise ValueError("cannot add self as friend")
        st = self._load()
        p = self._ensure_player(st, uid)
        f = self._ensure_player(st, fid)
        if fid not in p["friends"]:
            p["friends"].append(fid)
        if uid not in f["friends"]:
            f["friends"].append(uid)
        self._grant_achievement(p, "social_butterfly")
        self._save(st)
        return {"ok": True, "user_id": uid, "friends": list(p["friends"])}

    def remove_friend(self, user_id: str, friend_id: str) -> dict[str, Any]:
        uid = sanitize_user_id(user_id)
        fid = sanitize_user_id(friend_id)
        st = self._load()
        p = self._ensure_player(st, uid)
        p["friends"] = [x for x in p["friends"] if x != fid]
        self._save(st)
        return {"ok": True, "user_id": uid, "friends": list(p["friends"])}

    def get_friends_status(
        self,
        user_id: str,
        current_world_id: str = "aethergate_frontier",
        current_shard_id: str = "shard_1",
        tenant_store: WorldTenantStore | None = None,
    ) -> dict[str, Any]:
        uid = sanitize_user_id(user_id)
        st = self._load()
        p = self._ensure_player(st, uid)
        friends_out: list[dict[str, Any]] = []
        party_with_friend = False

        online_lookup: dict[str, dict[str, str]] = {}
        if tenant_store is not None:
            for w in tenant_store.list_lobby_worlds():
                wid = w["world_id"]
                for sh in (w.get("presence") or {}).get("shards", []):
                    pl = tenant_store.list_world_players(wid, shard_id=sh["shard_id"])
                    for h in pl.get("humans", []):
                        online_lookup[h["user_id"]] = {
                            "world_id": wid,
                            "world_title": w["title"],
                            "shard_id": sh["shard_id"],
                            "join_url": f"/v1/media/omni-viewer?world={wid}&shard={sh['shard_id']}",
                        }

        for fid in p.get("friends", []):
            loc = online_lookup.get(fid)
            if loc and loc["world_id"] == current_world_id and loc["shard_id"] == current_shard_id:
                party_with_friend = True
            friends_out.append({
                "user_id": fid,
                "online": bool(loc),
                "world_id": loc["world_id"] if loc else "",
                "world_title": loc["world_title"] if loc else "",
                "shard_id": loc["shard_id"] if loc else "",
                "join_url": loc["join_url"] if loc else "",
            })
        return {
            "friends": friends_out,
            "party_bonus_pct": 15 if party_with_friend else 0,
            "party_active": party_with_friend,
        }

    # 5. World Community Hub (Screenshots & Importable 3D Blueprints Workshop)
    def post_community_item(
        self,
        world_id: str,
        author_id: str,
        kind: str = "blueprint",
        title: str = "",
        image_url: str = "",
        blueprint_entities: list[dict[str, Any]] | None = None,
        description: str = "",
    ) -> dict[str, Any]:
        wid = sanitize_world_id(world_id)
        aid = sanitize_user_id(author_id)
        k = "screenshot" if str(kind).strip().lower() == "screenshot" else "blueprint"
        ttl = str(title or "").strip()[:80]
        if len(ttl) < 3:
            raise ValueError("title must be at least 3 characters")
        img = str(image_url or "/v1/media/files/world_aethergate_cover.png").strip()
        if _is_forbidden_text(img) or _is_forbidden_text(ttl) or _is_forbidden_text(description):
            raise ValueError("forbidden content in community item")
        ents = list(blueprint_entities or [])[:32]
        st = self._load()
        p = self._ensure_player(st, aid)
        item = {
            "item_id": f"comm_{secrets.token_hex(4)}",
            "world_id": wid,
            "author_id": aid,
            "kind": k,
            "title": ttl,
            "description": str(description or "").strip()[:400],
            "image_url": img,
            "blueprint_entities": ents,
            "likes": 0,
            "likers": [],
            "created_at": _utc_now().isoformat(),
        }
        st.setdefault("community", {}).setdefault(wid, []).insert(0, item)
        st["community"][wid] = st["community"][wid][:60]
        self._grant_achievement(p, "master_architect")
        self._save(st)
        out = copy.deepcopy(item)
        out.pop("likers", None)
        return out

    def like_community_item(self, world_id: str, item_id: str, voter_id: str) -> dict[str, Any]:
        wid = sanitize_world_id(world_id)
        vid = sanitize_user_id(voter_id)
        st = self._load()
        for item in st.get("community", {}).get(wid, []):
            if item.get("item_id") == item_id:
                likers = item.setdefault("likers", [])
                if vid in likers:
                    likers.remove(vid)
                    item["likes"] = max(0, int(item.get("likes", 0)) - 1)
                    liked = False
                else:
                    likers.append(vid)
                    item["likes"] = int(item.get("likes", 0)) + 1
                    liked = True
                self._save(st)
                return {"ok": True, "item_id": item_id, "liked": liked, "likes": item["likes"]}
        raise KeyError(f"community item not found: {item_id!r}")

    def list_community_items(self, world_id: str) -> list[dict[str, Any]]:
        wid = sanitize_world_id(world_id)
        st = self._load()
        items = [copy.deepcopy(x) for x in st.get("community", {}).get(wid, [])]
        for x in items:
            x.pop("likers", None)
        items.sort(key=lambda x: (int(x.get("likes", 0)), x.get("created_at", "")), reverse=True)
        return items

    # 6. Leaderboards & Scheduled LiveOps Events
    def record_score(self, world_id: str, board: str, user_id: str, score: float) -> dict[str, Any]:
        wid = sanitize_world_id(world_id)
        b = sanitize_world_id(board)
        uid = sanitize_user_id(user_id)
        val = round(float(score), 2)
        st = self._load()
        scores = st.setdefault("leaderboards", {}).setdefault(wid, {}).setdefault(b, {})
        scores[uid] = max(float(scores.get(uid, 0.0)), val)
        self._save(st)
        return {"ok": True, "world_id": wid, "board": b, "user_id": uid, "best_score": scores[uid]}

    def get_leaderboards(self, world_id: str) -> dict[str, list[dict[str, Any]]]:
        wid = sanitize_world_id(world_id)
        st = self._load()
        boards = st.get("leaderboards", {}).get(wid, {})
        out: dict[str, list[dict[str, Any]]] = {}
        for bname, smap in boards.items():
            ranked = sorted(smap.items(), key=lambda kv: (-float(kv[1]), kv[0]))[:10]
            out[bname] = [{"rank": idx + 1, "user_id": u, "score": sc} for idx, (u, sc) in enumerate(ranked)]
        return out

    def schedule_event(
        self,
        world_id: str,
        actor_id: str,
        title: str,
        description: str,
        bonus_label: str = "Live Event",
        hours_duration: int = 48,
    ) -> dict[str, Any]:
        wid = sanitize_world_id(world_id)
        aid = sanitize_user_id(actor_id)
        ttl = str(title or "").strip()[:80]
        if len(ttl) < 3:
            raise ValueError("event title must be at least 3 chars")
        now = _utc_now()
        ev = {
            "event_id": f"ev_{secrets.token_hex(4)}",
            "world_id": wid,
            "title": ttl,
            "description": str(description or "").strip()[:300],
            "bonus_label": str(bonus_label or "Live Event").strip()[:40],
            "created_by": aid,
            "starts_at": now.isoformat(),
            "ends_at": (now + timedelta(hours=max(1, min(336, int(hours_duration))))).isoformat(),
        }
        st = self._load()
        st.setdefault("events", {}).setdefault(wid, []).insert(0, ev)
        st["events"][wid] = st["events"][wid][:12]
        self._save(st)
        return copy.deepcopy(ev)

    def list_events(self, world_id: str) -> list[dict[str, Any]]:
        wid = sanitize_world_id(world_id)
        st = self._load()
        return list(st.get("events", {}).get(wid, []))

    # Unified Dashboard + Melete Personalized "Welcome Back" Recap
    def get_player_dashboard(
        self,
        user_id: str,
        world_id: str = "aethergate_frontier",
        shard_id: str = "shard_1",
        tenant_store: WorldTenantStore | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        uid = sanitize_user_id(user_id)
        wid = sanitize_world_id(world_id)
        st = self._load()
        p = self._ensure_player(st, uid)
        today = _utc_day(now)

        starter = [
            {**s, "done": s["id"] in (p.get("starter_done") or [])}
            for s in STARTER_STEPS
        ]
        dp_today = p.get("daily_progress", {}).get(today, {})
        dc_today = set(p.get("daily_claimed", {}).get(today, []))
        daily_quests = [
            {
                **q,
                "progress": int(dp_today.get(q["id"], 0)),
                "completed": int(dp_today.get(q["id"], 0)) >= int(q["target"]),
                "claimed": q["id"] in dc_today,
            }
            for q in _daily_quests_for_date(today)
        ]
        friends_info = self.get_friends_status(uid, current_world_id=wid, current_shard_id=shard_id, tenant_store=tenant_store)
        achievements = self._achievement_catalog_with_rarity(st, uid)
        events = self.list_events(wid)
        online_friends = [f["user_id"] for f in friends_info["friends"] if f["online"]]
        streak_day = int(p.get("streak_day", 0))
        claimed_today = str(p.get("last_claim_utc_day") or "") == today
        recap_parts = [f"Welcome back, {uid}!"]
        if not claimed_today:
            next_d = (streak_day % 7) + 1
            recap_parts.append(f"Day {next_d} login reward ({STREAK_CALENDAR[next_d - 1]['reward_gold']}g + {STREAK_CALENDAR[next_d - 1]['bonus_item']}) is ready to claim.")
        if online_friends:
            recap_parts.append(f"Friends online now: {', '.join(online_friends[:3])} (+15% Party Gold/XP!).")
        if events:
            recap_parts.append(f"Active event: {events[0]['title']} ({events[0]['bonus_label']}).")

        return {
            "schema": SCHEMA,
            "user_id": uid,
            "world_id": wid,
            "gold": int(p.get("gold", 250)),
            "xp": int(p.get("xp", 0)),
            "level": 1 + int(p.get("xp", 0)) // 150,
            "starter_quest": starter,
            "starter_all_done": all(x["done"] for x in starter),
            "streak": {
                "current_day": streak_day,
                "claimed_today": claimed_today,
                "utc_day": today,
                "calendar": STREAK_CALENDAR,
            },
            "daily_quests": daily_quests,
            "achievements": achievements,
            "friends": friends_info["friends"],
            "party_bonus_pct": friends_info["party_bonus_pct"],
            "party_active": friends_info["party_active"],
            "community_items": self.list_community_items(wid),
            "leaderboards": self.get_leaderboards(wid),
            "events": events,
            "mel_welcome_recap": " ".join(recap_parts),
        }


def run_self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}

    with tempfile.TemporaryDirectory(prefix="cere_eng_test_") as td:
        eng = EngagementEngineStore(state_path=Path(td) / "eng.json")
        tstore = WorldTenantStore(state_dir=Path(td) / "tenants")

        # 1 & 2. 30-second Starter Quest completion + global rarity % achievement
        e1 = eng.record_event("nova", "greet_mel", "aethergate_frontier")
        e2 = eng.record_event("nova", "drive_vehicle", "aethergate_frontier")
        e3 = eng.record_event("nova", "build_or_explore", "aethergate_frontier")
        dash = eng.get_player_dashboard("nova", "aethergate_frontier", tenant_store=tstore)
        pioneer = next(a for a in dash["achievements"] if a["id"] == "pioneer_30s")
        checks["starter_quest_and_rarity_badges_ok"] = bool(
            dash["starter_all_done"] is True
            and "pioneer_30s" in e3["newly_unlocked_badges"]
            and pioneer["unlocked"] is True
            and 0.0 < pioneer["rarity_pct"] <= 100.0
            and e1["gold_gained"] == 50 and e2["gold_gained"] == 75
        )

        # 3. Server-authoritative 7-day UTC streak (double-claim blocked, next UTC day advances, Day 7 unlocks legend)
        day1_dt = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
        s1 = eng.claim_daily_streak("nova", now=day1_dt)
        s1_dup = eng.claim_daily_streak("nova", now=day1_dt)
        s2 = eng.claim_daily_streak("nova", now=day1_dt + timedelta(days=1))
        for d in range(2, 7):
            s_last = eng.claim_daily_streak("nova", now=day1_dt + timedelta(days=d))
        checks["utc_streak_anti_cheat_and_day7_ok"] = bool(
            s1["streak_day"] == 1 and not s1["already_claimed"]
            and s1_dup["already_claimed"] is True and s1_dup["streak_day"] == 1
            and s2["streak_day"] == 2
            and s_last["streak_day"] == 7 and "streak_legend_7d" in s_last["newly_unlocked_badges"]
        )

        # 3b. Daily quest claim
        today_qs = _daily_quests_for_date(_utc_day(day1_dt))
        q0 = today_qs[0]
        eng.record_event("nova", q0["event"], "aethergate_frontier", now=day1_dt)
        qc = eng.claim_daily_quest("nova", q0["id"], now=day1_dt)
        qc_dup = eng.claim_daily_quest("nova", q0["id"], now=day1_dt)
        checks["daily_quest_claim_ok"] = bool(qc["ok"] and not qc["already_claimed"] and qc_dup["already_claimed"])

        # 4. Friends graph + Join-Friend live presence + +15% Party Buff
        eng.add_friend("nova", "kael_builder")
        tstore.record_presence("aethergate_frontier", "kael_builder", shard_id="shard_1")
        f_stat = eng.get_friends_status("nova", "aethergate_frontier", "shard_1", tenant_store=tstore)
        checks["friends_presence_and_party_buff_ok"] = bool(
            f_stat["party_active"] is True
            and f_stat["party_bonus_pct"] == 15
            and any(f["user_id"] == "kael_builder" and f["online"] for f in f_stat["friends"])
        )

        # 5. Community Hub blueprint publish + deduplicated likes
        bp = eng.post_community_item(
            "aethergate_frontier", "nova", kind="blueprint", title="Nova Sky Tower",
            blueprint_entities=[{"kind": "tower", "label": "Sky Tower", "x": 5.0, "z": 6.0, "scale": 1.2}],
        )
        lk1 = eng.like_community_item("aethergate_frontier", bp["item_id"], "kael_builder")
        lk2 = eng.like_community_item("aethergate_frontier", bp["item_id"], "kael_builder")  # toggle off
        lk3 = eng.like_community_item("aethergate_frontier", bp["item_id"], "orion_scout")
        checks["community_workshop_and_likes_ok"] = bool(
            lk1["liked"] is True and lk1["likes"] == 1
            and lk2["liked"] is False and lk2["likes"] == 0
            and lk3["liked"] is True and lk3["likes"] == 1
        )

        # 6. Leaderboards + LiveOps Scheduled Events + Melete Recap
        eng.record_score("aethergate_frontier", "architect_score", "nova", 1500)
        lbs = eng.get_leaderboards("aethergate_frontier")
        ev = eng.schedule_event("aethergate_frontier", "cklaus", "Starlight Boss Raid", "Defeat the Void Titan!", "3x XP")
        dash2 = eng.get_player_dashboard("nova", "aethergate_frontier", tenant_store=tstore)
        checks["leaderboards_liveops_and_recap_ok"] = bool(
            lbs["architect_score"][0]["user_id"] == "nova"
            and any(e["event_id"] == ev["event_id"] for e in dash2["events"])
            and "Welcome back, nova!" in dash2["mel_welcome_recap"]
        )

    wrong_acc = sum(1 for ok in checks.values() if not ok)
    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Engagement Engine (Wave 7)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    print(json.dumps({"schema": SCHEMA, "achievements": len(ACHIEVEMENTS), "streak_days": len(STREAK_CALENDAR)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
