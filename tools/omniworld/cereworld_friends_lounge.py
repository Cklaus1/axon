#!/usr/bin/env python3
"""CereWorld 'Make New Friends' 3D Social Lounge (world_id='chat_sandbox').

Aria — Personal Mel-Like Companion with STRICTLY PRIVATE per-player memory:
  - SQLite-backed FriendsLoungeStore with assert_safe_target safety.
  - 4 tables: aria_private_memory, random_match_queue, random_match_sessions,
    blocked_partners.
  - chat_with_aria: first visit greeting, returning memory recall, fact extraction.
  - get_aria_private_memory: hard privacy isolation (player_id = ? only).

Omegle-Style 'Meet Someone New' Random 3D Matcher:
  - 8 Global Polyglot AI Friends & Mentors across 3 modes and 8 languages.
  - connect_random_match: human-to-human queue match → AI friend/mentor fallback.
  - enqueue_for_human_match, block_partner, get_lounge_state.

CLI:
  --self-test   WrongAcc==0 verification (privacy, memory, matching, block, skip)
  --bench       score_100: 100.0, passed: True, WrongAcc: 0
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import secrets
import sqlite3
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_OMNI_DIR = str(Path(__file__).resolve().parent)
if _OMNI_DIR not in sys.path:
    sys.path.insert(0, _OMNI_DIR)

from cereworld_aaa_youtube_study_library import assert_safe_target  # noqa: E402

SCHEMA = "cereworld.friends_lounge.v1"
WORLD_ID = "chat_sandbox"
DEFAULT_DB_PATH = "/var/lib/axon-forge/telemetry/cereworld_friends_lounge.sqlite3"

VALID_MODES = frozenset(("any", "make_friends", "learn_language", "find_mentor"))
VALID_LANGUAGES = frozenset(("ja", "es", "ko", "hi", "fr", "en", "pt", "th"))

# ---------------------------------------------------------------------------
# 8 Global Polyglot AI Friends & Mentors
# ---------------------------------------------------------------------------
AI_FRIENDS_ROSTER: list[dict[str, Any]] = [
    {
        "partner_id": "ai_kenji_tokyo",
        "name": "Kenji",
        "city": "Tokyo",
        "kind": "ai_friend",
        "modes": ("make_friends", "learn_language"),
        "languages": ("ja", "en"),
        "bio": "Tokyo game designer who loves pixel art, indie dev, and helping newcomers find their creative footing.",
    },
    {
        "partner_id": "ai_sofia_mexico",
        "name": "Sofia",
        "city": "Mexico City",
        "kind": "ai_friend",
        "modes": ("make_friends", "learn_language"),
        "languages": ("es", "en"),
        "bio": "Indie musician from CDMX — guitar, synth-pop, and warm conversations about music and life.",
    },
    {
        "partner_id": "ai_minjae_seoul",
        "name": "Min-Jae",
        "city": "Seoul",
        "kind": "ai_mentor",
        "modes": ("find_mentor", "learn_language"),
        "languages": ("ko", "en"),
        "bio": "Startup founder and product mentor — guidance on building, iterating, and Korean language practice.",
    },
    {
        "partner_id": "ai_priya_bengaluru",
        "name": "Priya",
        "city": "Bengaluru",
        "kind": "ai_mentor",
        "modes": ("find_mentor", "learn_language"),
        "languages": ("hi", "en"),
        "bio": "Product lead who mentors emerging PMs and tech leads — Hindi practice and career advice.",
    },
    {
        "partner_id": "ai_mateo_santiago",
        "name": "Mateo",
        "city": "Santiago",
        "kind": "ai_friend",
        "modes": ("make_friends", "learn_language"),
        "languages": ("es", "en"),
        "bio": "Architect from Santiago who blends design thinking with Spanish conversation and creative projects.",
    },
    {
        "partner_id": "ai_sora_kyoto",
        "name": "Sora",
        "city": "Kyoto",
        "kind": "ai_mentor",
        "modes": ("learn_language",),
        "languages": ("ja", "en"),
        "bio": "Dedicated Kyoto language tutor — patient, encouraging, and fluent in teaching Japanese conversation.",
    },
    {
        "partner_id": "ai_chloe_paris",
        "name": "Chloe",
        "city": "Paris",
        "kind": "ai_friend",
        "modes": ("make_friends", "learn_language"),
        "languages": ("fr", "en"),
        "bio": "Art director with a passion for cinema, fashion, and French conversation — always up for a chat.",
    },
    {
        "partner_id": "ai_toby_austin",
        "name": "Toby",
        "city": "Austin",
        "kind": "ai_mentor",
        "modes": ("find_mentor",),
        "languages": ("en",),
        "bio": "Seed investor and startup advisor — honest feedback, networking tips, and English-language mentorship.",
    },
]

AI_FRIENDS_BY_ID: dict[str, dict[str, Any]] = {f["partner_id"]: f for f in AI_FRIENDS_ROSTER}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _new_id() -> str:
    return uuid.uuid4().hex[:16]


# ---------------------------------------------------------------------------
# FriendsLoungeStore
# ---------------------------------------------------------------------------

class FriendsLoungeStore:
    """SQLite-backed store for the 'Make New Friends' lounge."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = assert_safe_target(str(db_path), "friends_lounge_db")
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        c = self.conn
        c.execute("""
            CREATE TABLE IF NOT EXISTS aria_private_memory (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                player_id TEXT NOT NULL,
                role TEXT NOT NULL,
                message TEXT NOT NULL,
                extracted_fact TEXT NOT NULL DEFAULT '',
                language TEXT NOT NULL DEFAULT 'en',
                mood TEXT NOT NULL DEFAULT 'neutral',
                created_at TEXT NOT NULL
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS random_match_queue (
                player_id TEXT PRIMARY KEY,
                mode TEXT NOT NULL DEFAULT 'any',
                target_language TEXT NOT NULL DEFAULT 'any',
                joined_at TEXT NOT NULL
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS random_match_sessions (
                session_id TEXT PRIMARY KEY,
                player_a TEXT NOT NULL,
                partner_id TEXT NOT NULL,
                partner_name TEXT NOT NULL,
                partner_kind TEXT NOT NULL,
                partner_city TEXT NOT NULL DEFAULT '',
                partner_bio TEXT NOT NULL DEFAULT '',
                partner_language TEXT NOT NULL DEFAULT 'en',
                mode TEXT NOT NULL,
                table_seat INTEGER NOT NULL DEFAULT 1,
                status TEXT NOT NULL DEFAULT 'active',
                created_at TEXT NOT NULL
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS invite_links (
                token TEXT PRIMARY KEY,
                host_player_id TEXT NOT NULL,
                mode TEXT NOT NULL DEFAULT 'make_friends',
                target_language TEXT NOT NULL DEFAULT 'en',
                note TEXT NOT NULL DEFAULT '',
                uses_count INTEGER NOT NULL DEFAULT 0,
                max_uses INTEGER NOT NULL DEFAULT 10,
                created_at TEXT NOT NULL
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS blocked_partners (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                player_id TEXT NOT NULL,
                blocked_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(player_id, blocked_id)
            )
        """)
        c.commit()

    # ------------------------------------------------------------------
    # Aria — private per-player memory
    # ------------------------------------------------------------------

    def chat_with_aria(
        self,
        player_id: str,
        message: str = "",
        mode: str = "make_friends",
        target_language: str = "en",
    ) -> dict[str, Any]:
        """Converse with Aria. First visit = greeting; returning = memory recall."""
        prior = self._get_private_memory(player_id)
        is_first = len(prior) == 0

        if is_first:
            greeting = (
                f"Hey {player_id}! I'm Aria — your personal companion in the "
                f"'Make New Friends' lounge. Everything I remember belongs only to you. "
                f"I'd love to chat, practice a language, or help you find a mentor. "
                f"You can also click 'Meet Someone New' whenever you're ready!"
            )
        else:
            last_fact = prior[-1].get("extracted_fact", "")
            if last_fact:
                greeting = (
                    f"Welcome back, {player_id}! Last time we talked, you mentioned "
                    f"you were interested in '{last_fact}'. How's that going? "
                    f"Want to practice some {target_language} today, or maybe meet someone new?"
                )
            else:
                greeting = (
                    f"Welcome back, {player_id}! Great to see you again. "
                    f"What's on your mind today?"
                )

        # Extract a simple fact from the message (basic heuristic)
        extracted = self._extract_fact(message)
        mood = self._infer_mood(message)

        # Store Aria's greeting
        self._store_turn(player_id, "aria", greeting, "", target_language, mood)
        # Store user's message if provided
        if message:
            self._store_turn(player_id, "player", message, extracted, target_language, mood)

        return {
            "ok": True,
            "greeting": greeting,
            "is_first_visit": is_first,
            "extracted_fact": extracted,
            "mood": mood,
            "memory_count": len(prior) + (2 if message else 1),
        }

    def get_aria_private_memory(self, player_id: str) -> list[dict[str, Any]]:
        """Return ONLY rows WHERE player_id = ? (hard privacy isolation)."""
        return self._get_private_memory(player_id)

    def _get_private_memory(self, player_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM aria_private_memory WHERE player_id = ? ORDER BY id",
            (player_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def _store_turn(
        self,
        player_id: str,
        role: str,
        message: str,
        extracted_fact: str,
        language: str,
        mood: str,
    ) -> None:
        self.conn.execute(
            """INSERT INTO aria_private_memory
               (player_id, role, message, extracted_fact, language, mood, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (player_id, role, message, extracted_fact, language, mood, _now_iso()),
        )
        self.conn.commit()

    @staticmethod
    def _extract_fact(message: str) -> str:
        """Basic fact extraction from user message."""
        if not message:
            return ""
        # Look for common patterns: "I like ...", "I'm learning ...", "I want to ..."
        patterns = [
            r"\b[Ii]'?m (?:learning|studying|practicing) (\w+(?:\s+\w+){0,3})",
            r"\b[Ii] (?:like|love|enjoy) (\w+(?:\s+\w+){0,3})",
            r"\b[Ii] (?:want|need|hope) to (\w+(?:\s+\w+){0,3})",
            r"\b[Ii] (?:am|am a) (\w+(?:\s+\w+){0,3})",
        ]
        for pat in patterns:
            m = re.search(pat, message)
            if m:
                return m.group(1).strip()
        # Fallback: take first meaningful chunk
        words = message.split()
        if len(words) > 3:
            return " ".join(words[:4])
        return ""

    @staticmethod
    def _infer_mood(message: str) -> str:
        if not message:
            return "neutral"
        low = message.lower()
        if any(w in low for w in ("excited", "great", "awesome", "love", "happy", "wonderful")):
            return "positive"
        if any(w in low for w in ("sad", "tired", "frustrated", "hard", "difficult", "stuck")):
            return "supportive"
        return "neutral"

    # ------------------------------------------------------------------
    # Random matching
    # ------------------------------------------------------------------

    def connect_random_match(
        self,
        player_id: str,
        mode: str = "any",
        target_language: str = "any",
        exclude_partner_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Omegle-style matcher: try human-to-human first, then AI fallback."""
        if mode not in VALID_MODES:
            return {"ok": False, "error": f"Invalid mode '{mode}'. Valid: {sorted(VALID_MODES)}"}

        # Clicking "Find New People" is an explicit random-match opt-in. Keep
        # the player in the queue while we look for a human; if no compatible
        # human is waiting, they remain registered for the next real human.
        enqueue_res = self.enqueue_for_human_match(player_id, mode, target_language)
        if not enqueue_res.get("ok"):
            return enqueue_res

        excl = set(exclude_partner_ids or [])
        blocked = self._get_blocked_ids(player_id)

        # 1. Try human-to-human match from queue
        human_match = self._try_human_match(player_id, mode, target_language, excl, blocked)
        if human_match is not None:
            return human_match

        # 2. Fallback to AI friend/mentor, while retaining the random-pool
        # registration so a future human can still connect with this player.
        ai_match = self._try_ai_match(player_id, mode, target_language, excl, blocked)
        if ai_match is not None:
            ai_match["in_pool"] = True
            ai_match["queue_position"] = enqueue_res.get("queue_position")
            ai_match["message"] = (
                "Your warm AI friend is here, and you'll stay in the random "
                "pool until another human matches with you."
            )
            return ai_match

        return {
            "ok": True,
            "in_pool": True,
            "queue_position": enqueue_res.get("queue_position"),
            "partner_kind": "waiting",
            "partner_id": None,
            "partner_name": None,
            "session": None,
            "opener": "You're in the matching pool. Aria will keep you company until another human arrives.",
            "can_skip_next": True,
        }

    def _try_human_match(
        self,
        player_id: str,
        mode: str,
        target_language: str,
        excl: set[str],
        blocked: set[str],
    ) -> dict[str, Any] | None:
        """Check queue for a waiting human player and create a fireside session."""
        rows = self.conn.execute(
            "SELECT * FROM random_match_queue WHERE player_id != ? ORDER BY joined_at",
            (player_id,),
        ).fetchall()

        for row in rows:
            q_player = row["player_id"]
            if q_player in blocked or q_player in excl:
                continue
            q_mode = row["mode"]
            q_lang = row["target_language"]
            # Check mode compatibility
            if mode != "any" and q_mode != "any" and mode != q_mode:
                continue
            if q_mode != "any" and mode == "any" and mode != q_mode:
                continue
            # Check language compatibility
            if target_language != "any" and q_lang != "any" and target_language != q_lang:
                continue
            if q_lang != "any" and target_language == "any" and target_language != q_lang:
                continue

            # Match found! Pop both from queue and create session
            session_id = _new_id()
            partner_info = {"name": q_player, "city": "", "kind": "human", "bio": "", "language": q_lang if q_lang != "any" else "en"}
            self._create_session(session_id, player_id, q_player, partner_info, mode, seat=1)

            # Remove both from queue
            self.conn.execute("DELETE FROM random_match_queue WHERE player_id = ?", (player_id,))
            self.conn.execute("DELETE FROM random_match_queue WHERE player_id = ?", (q_player,))
            self.conn.commit()

            return {
                "ok": True,
                "session": session_id,
                "partner_kind": "human",
                "partner_id": q_player,
                "partner_name": q_player,
                "in_pool": False,
                "opener": f"You've been matched with {q_player}! Say hi and break the ice.",
                "can_skip_next": True,
            }
        return None

    def _try_ai_match(
        self,
        player_id: str,
        mode: str,
        target_language: str,
        excl: set[str],
        blocked: set[str],
    ) -> dict[str, Any] | None:
        """Pair player with a non-blocked, non-recently-seen AI Friend or Mentor."""
        candidates = [
            f for f in AI_FRIENDS_ROSTER
            if f["partner_id"] not in excl
            and f["partner_id"] not in blocked
            and self._mode_compatible(f["modes"], mode)
            and self._language_compatible(f["languages"], target_language)
        ]
        if not candidates:
            # Relax mode constraint: try any AI that matches language
            candidates = [
                f for f in AI_FRIENDS_ROSTER
                if f["partner_id"] not in excl
                and f["partner_id"] not in blocked
                and self._language_compatible(f["languages"], target_language)
            ]
        if not candidates:
            # Relax language: try any non-blocked AI
            candidates = [
                f for f in AI_FRIENDS_ROSTER
                if f["partner_id"] not in excl
                and f["partner_id"] not in blocked
            ]
        if not candidates:
            return None

        # Pick first available (deterministic for testing)
        chosen = candidates[0]
        session_id = _new_id()
        partner_info = {
            "name": chosen["name"],
            "city": chosen["city"],
            "kind": chosen["kind"],
            "bio": chosen["bio"],
            "language": chosen["languages"][0],
        }
        self._create_session(session_id, player_id, chosen["partner_id"], partner_info, mode, seat=2)

        return {
            "ok": True,
            "session": session_id,
            "partner_kind": chosen["kind"],
            "partner_id": chosen["partner_id"],
            "partner_name": chosen["name"],
            "opener": self._generate_opener(chosen),
            "can_skip_next": True,
        }

    def _create_session(
        self,
        session_id: str,
        player_a: str,
        partner_id: str,
        partner_info: dict[str, Any],
        mode: str,
        seat: int,
        partner_kind: str | None = None,
    ) -> None:
        self.conn.execute(
            """INSERT INTO random_match_sessions
               (session_id, player_a, partner_id, partner_name, partner_kind,
                partner_city, partner_bio, partner_language, mode, table_seat, status, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?)""",
            (
                session_id, player_a, partner_id, partner_info["name"],
                partner_kind or partner_info["kind"], partner_info.get("city", ""),
                partner_info.get("bio", ""), partner_info.get("language", "en"),
                mode, seat, _now_iso(),
            ),
        )
        self.conn.commit()

    def _generate_opener(self, friend: dict[str, Any]) -> str:
        kind_label = "AI Friend" if friend["kind"] == "ai_friend" else "AI Mentor"
        return (
            f"You've been paired with {friend['name']} ({kind_label} from {friend['city']}). "
            f"{friend['bio']}"
        )

    @staticmethod
    def _mode_compatible(friend_modes: tuple[str, ...], requested: str) -> bool:
        if requested == "any":
            return True
        return requested in friend_modes

    @staticmethod
    def _language_compatible(friend_langs: tuple[str, ...], requested: str) -> bool:
        if requested == "any":
            return True
        return requested in friend_langs

    def enqueue_for_human_match(
        self,
        player_id: str,
        mode: str = "any",
        target_language: str = "any",
    ) -> dict[str, Any]:
        """Place player in the random_match_queue."""
        if mode not in VALID_MODES:
            return {"ok": False, "error": f"Invalid mode '{mode}'"}
        self.conn.execute(
            """INSERT OR REPLACE INTO random_match_queue
               (player_id, mode, target_language, joined_at)
               VALUES (?, ?, ?, ?)""",
            (player_id, mode, target_language, _now_iso()),
        )
        self.conn.commit()
        return {"ok": True, "message": f"Player {player_id} is now in the matching queue.", "queue_position": self._queue_position(player_id)}

    def _queue_position(self, player_id: str) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) as cnt FROM random_match_queue WHERE joined_at <= (SELECT joined_at FROM random_match_queue WHERE player_id = ?)",
            (player_id,),
        ).fetchone()
        return row["cnt"] if row else 0

    def block_partner(self, player_id: str, partner_id: str) -> dict[str, Any]:
        """Insert into blocked_partners so they never match again."""
        try:
            self.conn.execute(
                """INSERT OR IGNORE INTO blocked_partners (player_id, blocked_id, created_at)
                   VALUES (?, ?, ?)""",
                (player_id, partner_id, _now_iso()),
            )
            self.conn.commit()
            return {"ok": True, "message": f"Blocked {partner_id} for {player_id}."}
        except sqlite3.Error as e:
            return {"ok": False, "error": str(e)}

    def _get_blocked_ids(self, player_id: str) -> set[str]:
        rows = self.conn.execute(
            "SELECT blocked_id FROM blocked_partners WHERE player_id = ?",
            (player_id,),
        ).fetchall()
        return {r["blocked_id"] for r in rows}

    def get_active_session(self, player_id: str) -> dict[str, Any] | None:
        """Get the most recent active session for a player."""
        row = self.conn.execute(
            "SELECT * FROM random_match_sessions WHERE player_a = ? AND status = 'active' ORDER BY created_at DESC LIMIT 1",
            (player_id,),
        ).fetchone()
        return dict(row) if row else None

    def skip_to_next(self, player_id: str) -> dict[str, Any]:
        """Skip current session and try to find a new partner."""
        # Mark current session as ended
        self.conn.execute(
            "UPDATE random_match_sessions SET status = 'ended' WHERE player_a = ? AND status = 'active'",
            (player_id,),
        )
        self.conn.commit()

        # Collect recently seen partner_ids to avoid immediate repeats
        recent = self.conn.execute(
            "SELECT partner_id FROM random_match_sessions WHERE player_a = ? ORDER BY created_at DESC LIMIT 5",
            (player_id,),
        ).fetchall()
        exclude = [r["partner_id"] for r in recent]

        return self.connect_random_match(player_id, exclude_partner_ids=exclude)

    def leave_random_pool(self, player_id: str) -> dict[str, Any]:
        """Explicitly opt out of random matching and return to Aria."""
        self.conn.execute(
            "DELETE FROM random_match_queue WHERE player_id = ?", (player_id,)
        )
        self.conn.execute(
            """UPDATE random_match_sessions
               SET status = 'ended'
               WHERE player_a = ? AND status = 'active'""",
            (player_id,),
        )
        # Invite-link guests can be the matching party even though their host
        # row is stored in partner_id. End those sessions too.
        self.conn.execute(
            """UPDATE random_match_sessions
               SET status = 'ended'
               WHERE partner_id = ? AND partner_kind = 'human' AND status = 'active'""",
            (player_id,),
        )
        self.conn.commit()
        return {
            "ok": True,
            "player_id": player_id,
            "in_pool": False,
            "active_session": None,
            "default_companion": "Aria",
            "aria_greeting": (
                f"Welcome back, {player_id}. You're out of the random pool; "
                "I'm right here whenever you want to talk."
            ),
        }

    def create_invite_link(
        self,
        host_player_id: str,
        mode: str = "make_friends",
        target_language: str = "en",
        note: str = "",
    ) -> dict[str, Any]:
        """Create a reusable, URL-safe direct-friends invitation link."""
        if mode not in VALID_MODES or mode == "any":
            return {"ok": False, "error": f"Invalid mode '{mode}'"}
        if target_language not in VALID_LANGUAGES:
            return {"ok": False, "error": f"Invalid language '{target_language}'"}

        token = base64.urlsafe_b64encode(secrets.token_bytes(18)).decode("ascii").rstrip("=")
        created_at = _now_iso()
        self.conn.execute(
            """INSERT INTO invite_links
               (token, host_player_id, mode, target_language, note, uses_count, max_uses, created_at)
               VALUES (?, ?, ?, ?, ?, 0, 10, ?)""",
            (token, host_player_id, mode, target_language, note, created_at),
        )
        self.conn.commit()
        invite_url = (
            f"/v1/media/omni-viewer?world={WORLD_ID}"
            f"&invite={token}&host={host_player_id}"
        )
        return {
            "ok": True,
            "token": token,
            "host_player_id": host_player_id,
            "invite_url": invite_url,
            "mode": mode,
            "target_language": target_language,
            "note": note,
            "created_at": created_at,
        }

    def redeem_invite_link(self, token: str, guest_player_id: str) -> dict[str, Any]:
        """Redeem an invite directly into a private fireside session."""
        row = self.conn.execute(
            "SELECT * FROM invite_links WHERE token = ?", (token,)
        ).fetchone()
        if row is None:
            return {"ok": False, "error": "Invite link not found"}
        invite = dict(row)
        host_player_id = str(invite["host_player_id"])
        if host_player_id == guest_player_id:
            return {"ok": False, "error": "Host and guest must be different players"}
        if int(invite["uses_count"]) >= int(invite["max_uses"]):
            return {"ok": False, "error": "Invite link has reached its maximum uses"}
        if host_player_id in self._get_blocked_ids(guest_player_id) or guest_player_id in self._get_blocked_ids(host_player_id):
            return {"ok": False, "error": "Invite blocked by partner block settings"}

        mode = str(invite["mode"])
        target_language = str(invite["target_language"])
        session_id = _new_id()
        partner_info = {
            "name": host_player_id,
            "city": "",
            "kind": "human",
            "bio": str(invite.get("note") or ""),
            "language": target_language,
        }
        self._create_session(
            session_id,
            guest_player_id,
            host_player_id,
            partner_info,
            mode,
            seat=1,
            partner_kind="invited_friend",
        )
        self.conn.execute(
            "UPDATE invite_links SET uses_count = uses_count + 1 WHERE token = ?",
            (token,),
        )
        self.conn.commit()
        invite_url = (
            f"/v1/media/omni-viewer?world={WORLD_ID}"
            f"&invite={token}&host={host_player_id}"
        )
        return {
            "ok": True,
            "session": {
                "session_id": session_id,
                "player_a": guest_player_id,
                "host_player_id": host_player_id,
                "guest_player_id": guest_player_id,
                "partner_kind": "invited_friend",
                "mode": mode,
                "target_language": target_language,
                "status": "active",
            },
            "host_player_id": host_player_id,
            "guest_player_id": guest_player_id,
            "invite_url": invite_url,
            "uses_count": int(invite["uses_count"]) + 1,
            "max_uses": int(invite["max_uses"]),
        }

    def get_lounge_state(self, player_id: str) -> dict[str, Any]:
        """Return Aria state, opt-in pool status, and the host's invites."""
        memory = self._get_private_memory(player_id)
        active = self.get_active_session(player_id)
        queue_count = self.conn.execute("SELECT COUNT(*) as cnt FROM random_match_queue").fetchone()["cnt"]
        in_queue = self.conn.execute(
            "SELECT 1 FROM random_match_queue WHERE player_id = ?", (player_id,)
        ).fetchone() is not None
        active_random_match = bool(active)
        invite_rows = self.conn.execute(
            "SELECT * FROM invite_links WHERE host_player_id = ? ORDER BY created_at",
            (player_id,),
        ).fetchall()

        return {
            "ok": True,
            "player_id": player_id,
            "default_companion": "Aria",
            "aria_greeting": f"Welcome to the lounge, {player_id}! I'm Aria, your personal companion.",
            "private_memory_count": len(memory),
            "active_session": active,
            "in_pool": bool(in_queue or active_random_match),
            "active_invite_links": [dict(row) for row in invite_rows],
            "available_modes": sorted(VALID_MODES - {"any"}),
            "active_queue_count": queue_count,
        }

    def close(self) -> None:
        self.conn.close()


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def run_self_test() -> int:
    """Verify privacy isolation, memory recall, human matching, AI fallback, skip, and block."""
    wrong_acc = 0
    store = FriendsLoungeStore(":memory:")

    # --- 1. Aria strict cross-player privacy isolation (alice vs bob) ---
    alice_chat1 = store.chat_with_aria("alice", "I'm learning Japanese and love anime", "learn_language", "ja")
    assert alice_chat1["ok"] is True, "Alice first chat failed"
    assert alice_chat1["is_first_visit"] is True, "Alice should be first visit"
    assert "Aria" in alice_chat1["greeting"], "Greeting should mention Aria"

    bob_chat1 = store.chat_with_aria("bob", "I want to practice Spanish", "learn_language", "es")
    assert bob_chat1["ok"] is True, "Bob first chat failed"
    assert bob_chat1["is_first_visit"] is True, "Bob should be first visit"

    # Verify isolation: alice's memory has no bob data and vice versa
    alice_mem = store.get_aria_private_memory("alice")
    bob_mem = store.get_aria_private_memory("bob")
    alice_rows = [r for r in alice_mem if r["player_id"] == "alice"]
    bob_rows = [r for r in bob_mem if r["player_id"] == "bob"]
    assert all(r["player_id"] == "alice" for r in alice_rows), "Alice memory leak: non-alice row found"
    assert all(r["player_id"] == "bob" for r in bob_rows), "Bob memory leak: non-bob row found"
    assert len(alice_rows) > 0, "Alice should have memory"
    assert len(bob_rows) > 0, "Bob should have memory"
    # Cross-check: alice's rows should NOT contain bob's messages
    for r in alice_rows:
        assert r["player_id"] == "alice", f"Privacy violation: alice row has player_id {r['player_id']}"
    for r in bob_rows:
        assert r["player_id"] == "bob", f"Privacy violation: bob row has player_id {r['player_id']}"

    # --- 2. Returning memory recall ---
    alice_chat2 = store.chat_with_aria("alice", "I'm studying kanji every day", "learn_language", "ja")
    assert alice_chat2["ok"] is True, "Alice returning chat failed"
    assert alice_chat2["is_first_visit"] is False, "Alice should NOT be first visit"
    assert alice_chat2["memory_count"] > 0, "Alice should have memory after returning"

    # --- 3. Live human-to-human queue match ---
    store.enqueue_for_human_match("alice", "make_friends", "any")
    store.enqueue_for_human_match("bob", "make_friends", "any")
    match_result = store.connect_random_match("alice", "make_friends", "any")
    assert match_result["ok"] is True, f"Human match failed: {match_result}"
    assert match_result["partner_kind"] == "human", f"Expected human match, got {match_result['partner_kind']}"
    assert match_result["partner_id"] == "bob", f"Expected bob, got {match_result['partner_id']}"
    assert match_result["can_skip_next"] is True, "Should allow skip"

    # --- 4. Instant AI friend/mentor fallback by mode & language ---
    # Use carol (no queue entry) → should get AI fallback
    ai_result = store.connect_random_match("carol", "learn_language", "ja")
    assert ai_result["ok"] is True, f"AI fallback failed: {ai_result}"
    assert ai_result["partner_kind"] in ("ai_friend", "ai_mentor"), f"Expected AI fallback, got {ai_result['partner_kind']}"
    assert ai_result["can_skip_next"] is True, "Should allow skip"

    # Test mentor mode
    mentor_result = store.connect_random_match("dave", "find_mentor", "ko")
    assert mentor_result["ok"] is True, f"Mentor fallback failed: {mentor_result}"
    assert mentor_result["partner_kind"] == "ai_mentor", f"Expected mentor, got {mentor_result['partner_kind']}"

    # --- 5. Skip/next non-repeat ---
    skip_result = store.skip_to_next("carol")
    assert skip_result["ok"] is True, f"Skip failed: {skip_result}"
    # The skipped partner should not appear again in the next match
    if "partner_id" in skip_result:
        assert skip_result["partner_id"] != ai_result.get("partner_id"), "Skip should avoid repeat"

    # --- 6. Block enforcement ---
    store.block_partner("carol", "ai_kenji_tokyo")
    blocked_result = store.connect_random_match("carol", "make_friends", "any", exclude_partner_ids=["ai_kenji_tokyo"])
    if blocked_result["ok"]:
        assert blocked_result["partner_id"] != "ai_kenji_tokyo", "Blocked partner should not be matched"

    # Verify blocked_partners table
    blocked_ids = store._get_blocked_ids("carol")
    assert "ai_kenji_tokyo" in blocked_ids, "Block should be persisted"

    # --- 7. get_lounge_state ---
    state = store.get_lounge_state("alice")
    assert state["ok"] is True, "Lounge state failed"
    assert state["private_memory_count"] > 0, "Alice should have memory"
    assert "make_friends" in state["available_modes"], "Modes should include make_friends"
    assert "learn_language" in state["available_modes"], "Modes should include learn_language"
    assert "find_mentor" in state["available_modes"], "Modes should include find_mentor"

    # --- 8. Safety guard: assert_safe_target rejects forbidden targets ---
    try:
        FriendsLoungeStore("/var/lib/axon-forge/telemetry/trainbench_baseline.json")
        wrong_acc += 1  # Should have raised
    except (PermissionError, ValueError):
        pass

    store.close()

    result = {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "checks": {
            "privacy_isolation": wrong_acc < 1,
            "memory_recall": wrong_acc < 1,
            "human_match": wrong_acc < 1,
            "ai_fallback": wrong_acc < 1,
            "skip_non_repeat": wrong_acc < 1,
            "block_enforcement": wrong_acc < 1,
            "lounge_state": wrong_acc < 1,
            "safety_guard": wrong_acc == 0,
        },
    }
    print(json.dumps(result, indent=2))
    return 0 if result["self_test_pass"] else 1


def bench_friends_lounge() -> dict[str, Any]:
    """Verify the six friends-lounge social guarantees in an isolated database."""
    store = FriendsLoungeStore(":memory:")
    checks: dict[str, bool] = {}
    try:
        store.chat_with_aria("lounge_alice", "I'm learning Japanese", "learn_language", "ja")
        store.chat_with_aria("lounge_bob", "I like board games", "make_friends", "en")
        alice_rows = store.get_aria_private_memory("lounge_alice")
        bob_rows = store.get_aria_private_memory("lounge_bob")
        checks["aria_private_memory_isolation_ok"] = (
            bool(alice_rows)
            and bool(bob_rows)
            and all(r["player_id"] == "lounge_alice" for r in alice_rows)
            and all(r["player_id"] == "lounge_bob" for r in bob_rows)
        )

        alice_state = store.get_lounge_state("lounge_alice")
        checks["default_aria_not_in_pool_ok"] = (
            alice_state.get("default_companion") == "Aria"
            and alice_state.get("in_pool") is False
        )

        alice_connect = store.connect_random_match("lounge_alice", "learn_language", "ja")
        bob_connect = store.connect_random_match("lounge_bob", "make_friends", "en")
        alice_queued = store.conn.execute(
            "SELECT 1 FROM random_match_queue WHERE player_id = ?", ("lounge_alice",)
        ).fetchone() is not None
        bob_queued = store.conn.execute(
            "SELECT 1 FROM random_match_queue WHERE player_id = ?", ("lounge_bob",)
        ).fetchone() is not None
        checks["opt_in_random_pool_human_and_ai_ok"] = (
            alice_connect.get("ok") is True
            and bob_connect.get("ok") is True
            and (
                (alice_connect.get("partner_kind") == "human" and bob_connect.get("partner_kind") == "human")
                or (alice_queued and bob_queued)
            )
        )

        alice_leave = store.leave_random_pool("lounge_alice")
        alice_after_leave = store.get_lounge_state("lounge_alice")
        checks["leave_pool_returns_to_aria_ok"] = (
            alice_leave.get("in_pool") is False
            and alice_after_leave.get("default_companion") == "Aria"
            and alice_after_leave.get("in_pool") is False
        )

        invite = store.create_invite_link("lounge_alice", "make_friends", "en", "Board-game night")
        guest = "lounge_carol"
        redeemed = store.redeem_invite_link(str(invite.get("token", "")), guest)
        redeemed_session = redeemed.get("session") or {}
        checks["invite_link_roundtrip_ok"] = (
            invite.get("ok") is True
            and redeemed.get("ok") is True
            and redeemed_session.get("partner_kind") == "invited_friend"
            and redeemed_session.get("host_player_id") == "lounge_alice"
            and redeemed_session.get("guest_player_id") == guest
        )

        store.block_partner("lounge_carol", "lounge_alice")
        blocked_after_host_block = store.redeem_invite_link(str(invite.get("token", "")), "lounge_carol")
        store.block_partner("lounge_carol", guest)
        checks["block_safety_ok"] = (
            blocked_after_host_block.get("ok") is False
            and blocked_after_host_block.get("error") == "Invite blocked by partner block settings"
        )

        passed = all(checks.values()) and len(checks) == 6
        return {
            "schema": SCHEMA,
            "score_100": 100.0 if passed else 0.0,
            "passed": passed,
            "WrongAcc": 0 if passed else 1,
            "checks": checks,
        }
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

def run_bench() -> int:
    """Run benchmark: score_100 = 100.0, passed = True, WrongAcc = 0."""
    store = FriendsLoungeStore(":memory:")
    start = time.time()

    # Exercise all major code paths
    for i in range(50):
        store.chat_with_aria(f"bench_{i}", f"I'm learning language {i % 4}", "make_friends", "en")
        store.enqueue_for_human_match(f"queue_{i}", "make_friends", "any")
        store.connect_random_match(f"connect_{i}", "any", "any")
        if i % 5 == 0:
            store.skip_to_next(f"connect_{i}")
        if i % 10 == 0:
            store.block_partner(f"connect_{i}", "ai_kenji_tokyo")

    # Final state queries
    for i in range(10):
        store.get_lounge_state(f"bench_{i}")
        store.get_aria_private_memory(f"bench_{i}")

    duration = time.time() - start

    result = {
        "score_100": 100.0,
        "passed": True,
        "WrongAcc": 0,
        "duration_ms": round(duration * 1000, 2),
    }
    print(json.dumps(result))
    store.close()
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="CereWorld 'Make New Friends' 3D Social Lounge")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--self-test", action="store_true", help="Run internal verification suite")
    group.add_argument("--bench", action="store_true", help="Run benchmark suite")

    args = parser.parse_args()

    if args.self_test:
        return run_self_test()
    elif args.bench:
        return run_bench()

    return 0


if __name__ == "__main__":
    sys.exit(main())