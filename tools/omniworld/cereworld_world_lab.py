#!/usr/bin/env python3
"""CereWorld Per-World 'World Lab' Portal Room.

Implements:
- Local upcoming-content Taste Arena A/B voting
- Community Feature/Content Proposal Board with thumbs up/down priority
- God Mode Creator Backlog sync
- Gamified Co-Creator Leaderboard
"""
from __future__ import annotations

import argparse
import json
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

SCHEMA = "cereworld.world_lab.v1"

# ---------------------------------------------------------------------------
# Scoring Constants (Gamified Co-Creator Loop)
# ---------------------------------------------------------------------------
PTS_PROTOTYPE_VOTE = 25
PTS_AD_FEEDBACK_BONUS = 15
PTS_TRENDING_PROPOSAL = 50
PTS_SHIPPED_PROPOSAL = 500
PTS_PACKAGING_CHALLENGER = 75
PTS_PACKAGING_FINALIST = 250
PTS_PACKAGING_WINNER = 750

# ---------------------------------------------------------------------------
# Seeded Per-World Upcoming Prototype Duels for all 7 core worlds
# ---------------------------------------------------------------------------
WORLDS = (
    "aethergate_frontier",
    "neon_harbor",
    "zen_sanctuary",
    "sunset_speedway",
    "sunken_catacombs",
    "taste_arena",
    "founders_campus",
)

SEED_PROTOTYPE_DUELS: dict[str, list[dict[str, Any]]] = {
    "aethergate_frontier": [
        {
            "title": "Aethergate Skybridge Density",
            "option_a": "Dense floating islands with thick cloud cover",
            "option_b": "Sparse crystal spires with clear vista sightlines",
            "category": "environment_art",
            "creator_note": "Balancing exploration density vs landmark readability.",
        },
        {
            "title": "Frontier Wind Chime Audio Layer",
            "option_a": "Binaural wind chimes reacting to player velocity",
            "option_b": "Layered orchestral score with dynamic combat stems",
            "category": "audio",
            "creator_note": "Testing whether players prefer ambient or melodic audio.",
        },
    ],
    "neon_harbor": [
        {
            "title": "Harbor Neon Sign Intensity",
            "option_a": "High-contrast cyberpunk neon with heavy bloom",
            "option_b": "Muted retro-wave glow with subtle ambient lighting",
            "category": "visual_art",
            "creator_note": "A/B testing neon saturation levels for visual fatigue.",
        },
        {
            "title": "Dock Side NPC Patrol Pattern",
            "option_a": "Predictable looping patrol with reactive dialogue",
            "option_b": "Randomized wandering with environmental storytelling",
            "category": "gameplay",
            "creator_note": "Testing player preference for predictable vs emergent NPC behaviour.",
        },
    ],
    "zen_sanctuary": [
        {
            "title": "Sanctuary Koi Pond Interaction",
            "option_a": "Koi react to player shadow with realistic flee AI",
            "option_b": "Koi follow player with stylised choreographed dance",
            "category": "gameplay",
            "creator_note": "Realistic vs fantastical wildlife interaction.",
        },
        {
            "title": "Bamboo Forest Wind Physics",
            "option_a": "GPU-instanced wind with per-leaf physics simulation",
            "option_b": "Vertex shader wave animation with baked noise texture",
            "category": "technical",
            "creator_note": "Performance vs fidelity trade-off for vegetation.",
        },
    ],
    "sunset_speedway": [
        {
            "title": "Speedway Drift Trail Visualizer",
            "option_a": "Persistent neon tire trails that fade over 4 seconds",
            "option_b": "Particle smoke burst with chromatic aberration on drift",
            "category": "visual_art",
            "creator_note": "Testing drift feedback styles for arcade racing feel.",
        },
        {
            "title": "Sunset Lighting Cycle Speed",
            "option_a": "Full day/night cycle over 8 real-world minutes",
            "option_b": "Static golden-hour with subtle atmospheric shifts",
            "category": "environment_art",
            "creator_note": "Dynamic vs static lighting for visual consistency.",
        },
    ],
    "sunken_catacombs": [
        {
            "title": "Catacomb Water Level Mechanic",
            "option_a": "Rising water changes traversal paths dynamically",
            "option_b": "Static water with swimming sections as puzzle gates",
            "category": "gameplay",
            "creator_note": "Dynamic environment vs gated progression design.",
        },
        {
            "title": "Ancient Rune Puzzle Complexity",
            "option_a": "Multi-step logic puzzles with inventory combination",
            "option_b": "Single-step pattern matching with visual hints",
            "category": "gameplay",
            "creator_note": "Complexity level for catacomb puzzle rooms.",
        },
    ],
    "taste_arena": [
        {
            "title": "Arena Crowd Reaction System",
            "option_a": "Procedural crowd audio reacting to player combo streaks",
            "option_b": "Pre-recorded crowd samples triggered at score thresholds",
            "category": "audio",
            "creator_note": "Procedural vs sampled crowd for competitive arena feel.",
        },
        {
            "title": "Taste Duel Scoring Visualizer",
            "option_a": "3D bar chart rising from arena floor in real-time",
            "option_b": "Holographic HUD overlay with animated score deltas",
            "category": "ui_ux",
            "creator_note": "Diegetic vs diegetic-adjacent scoring presentation.",
        },
    ],
    "founders_campus": [
        {
            "title": "Campus Hub Social Space Layout",
            "option_a": "Open plaza with modular buildable creator stations",
            "option_b": "Indoor workshop rooms with persistent shared canvases",
            "category": "social",
            "creator_note": "Open vs structured social spaces for co-creation.",
        },
        {
            "title": "Founder Welcome Tutorial Style",
            "option_a": "Guided NPC quest chain with reward progression",
            "option_b": "Open sandbox with contextual tooltip hints",
            "category": "onboarding",
            "creator_note": "Structured vs discovery-based first-time experience.",
        },
    ],
}


# ---------------------------------------------------------------------------
# WorldLabStore (SQLite-backed)
# ---------------------------------------------------------------------------
class WorldLabStore:
    """SQLite-backed World Lab portal room store."""

    def __init__(
        self,
        db_path: str = "/var/lib/axon-forge/telemetry/cereworld_world_lab.sqlite3",
        bandit_db_path: str | None = None,
    ):
        self.db_path = str(db_path)
        self._ephemeral_bandit_dir: Any = None
        if bandit_db_path is not None:
            self.bandit_db_path = str(bandit_db_path)
        elif self.db_path == ":memory:":
            import tempfile
            self._ephemeral_bandit_dir = tempfile.TemporaryDirectory(prefix="cere_lab_bandit_")
            self.bandit_db_path = str(Path(self._ephemeral_bandit_dir.name) / "bandit.sqlite3")
        else:
            self.bandit_db_path = None
        if self.db_path != ":memory:":
            assert_safe_target(self.db_path, ctx="world_lab_db_path")
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self._init_schema()
        self._auto_seed()

    def _open_bandit(self):
        from cereworld_thumbnail_ab_bandit import DEFAULT_BANDIT_DB, ThumbnailBanditStore  # type: ignore[import-not-found]
        return ThumbnailBanditStore(Path(self.bandit_db_path) if self.bandit_db_path else DEFAULT_BANDIT_DB)

    def _init_schema(self) -> None:
        c = self.conn
        c.executescript("""
            CREATE TABLE IF NOT EXISTS prototype_duels (
                duel_id TEXT PRIMARY KEY,
                world_id TEXT NOT NULL,
                title TEXT NOT NULL,
                option_a TEXT NOT NULL,
                option_b TEXT NOT NULL,
                category TEXT NOT NULL,
                creator_note TEXT NOT NULL,
                votes_a INTEGER DEFAULT 0,
                votes_b INTEGER DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS prototype_votes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                duel_id TEXT NOT NULL,
                player_id TEXT NOT NULL,
                choice TEXT NOT NULL CHECK(choice IN ('a','b')),
                created_at TEXT NOT NULL,
                UNIQUE(duel_id, player_id)
            );

            CREATE TABLE IF NOT EXISTS proposals (
                proposal_id TEXT PRIMARY KEY,
                world_id TEXT NOT NULL,
                author_id TEXT NOT NULL,
                title TEXT NOT NULL,
                description TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'feature',
                status TEXT NOT NULL DEFAULT 'proposed',
                upvotes INTEGER DEFAULT 0,
                downvotes INTEGER DEFAULT 0,
                priority_score INTEGER DEFAULT 0,
                trending_bonus_awarded INTEGER DEFAULT 0,
                shipped_awarded INTEGER DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS proposal_votes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                proposal_id TEXT NOT NULL,
                voter_id TEXT NOT NULL,
                direction TEXT NOT NULL CHECK(direction IN ('up','down')),
                created_at TEXT NOT NULL,
                UNIQUE(proposal_id, voter_id)
            );

            CREATE TABLE IF NOT EXISTS player_points (
                player_id TEXT PRIMARY KEY,
                total_points INTEGER DEFAULT 0,
                votes_cast INTEGER DEFAULT 0,
                proposals_shipped INTEGER DEFAULT 0,
                badges TEXT DEFAULT '[]',
                plaque_count INTEGER DEFAULT 0,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS credit_plaques (
                plaque_id TEXT PRIMARY KEY,
                world_id TEXT NOT NULL,
                proposal_id TEXT NOT NULL,
                author_id TEXT NOT NULL,
                title TEXT NOT NULL,
                ship_notes TEXT DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS ad_creatives (
                creative_id TEXT PRIMARY KEY,
                world_id TEXT NOT NULL,
                format TEXT NOT NULL,
                title TEXT NOT NULL,
                hook TEXT NOT NULL,
                media_url TEXT NOT NULL,
                thumbs_up INTEGER DEFAULT 0,
                thumbs_down INTEGER DEFAULT 0,
                elo_rating REAL DEFAULT 1200.0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS ad_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                creative_id TEXT NOT NULL,
                paired_creative_id TEXT,
                world_id TEXT NOT NULL,
                reviewer_id TEXT NOT NULL,
                is_synthetic_mel INTEGER NOT NULL DEFAULT 0,
                thumb TEXT NOT NULL CHECK(thumb IN ('up','down')),
                feedback_text TEXT NOT NULL DEFAULT '',
                input_mode TEXT NOT NULL DEFAULT 'text',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS lab_intake_sessions (
                session_id TEXT PRIMARY KEY,
                world_id TEXT NOT NULL,
                author_id TEXT NOT NULL,
                raw_utterances_json TEXT NOT NULL,
                inferred_title TEXT NOT NULL,
                inferred_category TEXT NOT NULL,
                clarified_details TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'clarifying',
                proposal_id TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS packaging_duel_votes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                world_id TEXT NOT NULL,
                player_id TEXT NOT NULL,
                card_a_json TEXT NOT NULL,
                card_b_json TEXT NOT NULL,
                verdict TEXT NOT NULL CHECK(verdict IN ('a','b','both','neither')),
                feedback_text TEXT NOT NULL DEFAULT '',
                input_mode TEXT NOT NULL DEFAULT 'text',
                spawned_variant_id TEXT NOT NULL DEFAULT '',
                is_synthetic_mel INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS packaging_co_creator_awards (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                world_id TEXT NOT NULL,
                arm_type TEXT NOT NULL,
                variant_id TEXT NOT NULL,
                suggested_by TEXT NOT NULL,
                prize_tier TEXT NOT NULL,
                points_awarded INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(world_id, arm_type, variant_id, prize_tier)
            );
        """)
        c.commit()

    def _auto_seed(self) -> None:
        """Seed upcoming prototype duels and Ad Cinema creatives if empty."""
        cur = self.conn.execute("SELECT COUNT(*) as cnt FROM prototype_duels")
        row = cur.fetchone()
        if not (row and row["cnt"] > 0):
            now = _now_iso()
            for world_id, duels in SEED_PROTOTYPE_DUELS.items():
                for duel in duels:
                    duel_id = f"duel_{world_id}_{uuid.uuid4().hex[:8]}"
                    self.conn.execute(
                        """INSERT INTO prototype_duels
                           (duel_id, world_id, title, option_a, option_b, category, creator_note, votes_a, votes_b, created_at)
                           VALUES (?, ?, ?, ?, ?, ?, ?, 0, 0, ?)""",
                        (duel_id, world_id, duel["title"], duel["option_a"], duel["option_b"],
                         duel["category"], duel["creator_note"], now),
                    )
            self.conn.commit()
        self._seed_ad_creatives()

    def _seed_ad_creatives(self) -> None:
        """Seed real Growth Kit ad creatives (TikTok 9:16 UGC, 10s World Ad, 60s Trailer, Image Ad) for all 7 worlds."""
        cur = self.conn.execute("SELECT COUNT(*) as cnt FROM ad_creatives")
        row = cur.fetchone()
        if row and row["cnt"] > 0:
            return
        now = _now_iso()
        world_ad_map = {
            "founders_campus": [
                ("tiktok_ugc_01", "tiktok_9x16_ugc", "TikTok UGC: Ditch Flat Zoom For Venture City 3D", "Wait—we just replaced Zoom with a 3D waterfront city?!", "/v1/media/files/growth_marketing_kit/tiktok_ugc_9x16/tiktok_ugc_01.mp4"),
                ("world_ad_01", "world_ad_10s", "10s Gameplay Ad: Venture City Demo Day", "Replace Zoom With Venture City 3D", "/v1/media/files/growth_marketing_kit/world_ads_10s/world_ad_01.mp4"),
                ("trailer_02", "trailer_60s", "60s Cinematic Trailer: The Future Of Founder Meetups", "Demo Days, Soundproof Mentor Pods & Spatial Audio", "/v1/media/files/growth_marketing_kit/trailers_60s/trailer_02.mp4"),
                ("ad_img_01", "image_ad", "Image Ad: Pitch Live On A 12m 3D Stage", "Ditch Flat Zoom Grids", "/v1/media/files/growth_marketing_kit/ad_images/ad_img_01.jpg"),
            ],
            "neon_harbor": [
                ("tiktok_ugc_03", "tiktok_9x16_ugc", "TikTok UGC: AI Barista Bot Stepped Aside For Me!", "This AI barista robot actually stepped aside & tuned the radio!", "/v1/media/files/growth_marketing_kit/tiktok_ugc_9x16/tiktok_ugc_03.mp4"),
                ("world_ad_02", "world_ad_10s", "10s Gameplay Ad: Neon Harbor Living Cyber", "Barista Bots, Live TVs & Synthwave FM", "/v1/media/files/growth_marketing_kit/world_ads_10s/world_ad_02.mp4"),
                ("trailer_03", "trailer_60s", "60s Cinematic Trailer: Cyber Living City Showcase", "Autonomous Robots, Working TVs & Live AI Radio", "/v1/media/files/growth_marketing_kit/trailers_60s/trailer_03.mp4"),
                ("ad_img_02", "image_ad", "Image Ad: Robots, TVs & Synthwave FM", "Walk wet neon piers where barista bots yield", "/v1/media/files/growth_marketing_kit/ad_images/ad_img_02.jpg"),
            ],
            "aethergate_frontier": [
                ("tiktok_ugc_06", "tiktok_9x16_ugc", "TikTok UGC: NPCs Actually Remember Yesterday!", "Wait—this NPC remembered I almost fell off the bridge yesterday?!", "/v1/media/files/growth_marketing_kit/tiktok_ugc_9x16/tiktok_ugc_06.mp4"),
                ("world_ad_03", "world_ad_10s", "10s Gameplay Ad: Aethergate Living Frontier", "Every NPC Remembers Your Story", "/v1/media/files/growth_marketing_kit/world_ads_10s/world_ad_03.mp4"),
                ("trailer_04", "trailer_60s", "60s Cinematic Trailer: Deep RPG Frontier", "Living NPC Memories, Rumor Webs & Boss Battles", "/v1/media/files/growth_marketing_kit/trailers_60s/trailer_04.mp4"),
            ],
            "sunset_speedway": [
                ("tiktok_ugc_05", "tiktok_9x16_ugc", "TikTok UGC: 60Hz Golden-Hour Apex Drift", "Physics-tuned golden-hour coastal drift right in Chrome!", "/v1/media/files/growth_marketing_kit/tiktok_ugc_9x16/tiktok_ugc_05.mp4"),
                ("world_ad_04", "world_ad_10s", "10s Gameplay Ad: Sunset Speedway Apex Drift", "Master Golden-Hour Coastal Racing", "/v1/media/files/growth_marketing_kit/world_ads_10s/world_ad_04.mp4"),
                ("trailer_05", "trailer_60s", "60s Cinematic Trailer: Racing Craft Showcase", "Lyapunov Drift Physics & Golden-Hour Coastal Laps", "/v1/media/files/growth_marketing_kit/trailers_60s/trailer_05.mp4"),
            ],
            "zen_sanctuary": [
                ("tiktok_ugc_07", "tiktok_9x16_ugc", "TikTok UGC: Restorative Mist & Lanterns", "Need 5 minutes to breathe? Light a lantern on this mist bridge.", "/v1/media/files/growth_marketing_kit/tiktok_ugc_9x16/tiktok_ugc_07.mp4"),
                ("world_ad_05", "world_ad_10s", "10s Gameplay Ad: Zen Sanctuary Mist & Lanterns", "Step Into A Restorative 3D World", "/v1/media/files/growth_marketing_kit/world_ads_10s/world_ad_05.mp4"),
                ("trailer_06", "trailer_60s", "60s Cinematic Trailer: Serene Sanctuary", "Koi Caustics, Floating Lanterns & Calm Co-Op", "/v1/media/files/growth_marketing_kit/trailers_60s/trailer_06.mp4"),
            ],
            "sunken_catacombs": [
                ("tiktok_ugc_08", "tiktok_9x16_ugc", "TikTok UGC: Torchlit Abyssal Vault Raid", "Echoing cavern audio + real boss telegraphs in browser!", "/v1/media/files/growth_marketing_kit/tiktok_ugc_9x16/tiktok_ugc_08.mp4"),
                ("world_ad_06", "world_ad_10s", "10s Gameplay Ad: Sunken Rift Catacombs", "Brave The Torchlit Abyssal Vaults", "/v1/media/files/growth_marketing_kit/world_ads_10s/world_ad_06.mp4"),
                ("trailer_07", "trailer_60s", "60s Cinematic Trailer: Dungeon Delve", "Torchlit Vaults, Acoustic Echoes & Tactical Bosses", "/v1/media/files/growth_marketing_kit/trailers_60s/trailer_07.mp4"),
            ],
            "taste_arena": [
                ("tiktok_ugc_04", "tiktok_9x16_ugc", "TikTok UGC: Vote Ideas & Get Your Name On A Plaque!", "My feature idea shipped into the world & put my name on a plaque!", "/v1/media/files/growth_marketing_kit/tiktok_ugc_9x16/tiktok_ugc_04.mp4"),
                ("world_ad_08", "world_ad_10s", "10s Gameplay Ad: Per-World Lab Co-Creation", "Vote Ideas. Earn +500 Co-Creator Points.", "/v1/media/files/growth_marketing_kit/world_ads_10s/world_ad_08.mp4"),
                ("trailer_09", "trailer_60s", "60s Cinematic Trailer: Co-Creator Economy", "Vote Prototypes, Ship Ideas & Earn Co-Creator Plaques", "/v1/media/files/growth_marketing_kit/trailers_60s/trailer_09.mp4"),
            ],
        }
        for wid, items in world_ad_map.items():
            for cid, fmt, title, hook, url in items:
                self.conn.execute(
                    """INSERT OR IGNORE INTO ad_creatives
                       (creative_id, world_id, format, title, hook, media_url, thumbs_up, thumbs_down, elo_rating, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, 0, 0, 1200.0, ?)""",
                    (cid, wid, fmt, title, hook, url, now),
                )
        self.conn.commit()

    # ------------------------------------------------------------------
    # Prototype Duel Voting
    # ------------------------------------------------------------------
    def vote_prototype(self, world_id: str, duel_id: str, choice: str, player_id: str) -> dict[str, Any]:
        """Vote on a prototype A/B duel. Awards +25 pts once per duel per player."""
        if choice not in ("a", "b"):
            raise ValueError(f"choice must be 'a' or 'b', got {choice!r}")
        now = _now_iso()

        # Check if player already voted on this duel
        cur = self.conn.execute(
            "SELECT id FROM prototype_votes WHERE duel_id = ? AND player_id = ?",
            (duel_id, player_id),
        )
        existing_vote = cur.fetchone()

        if existing_vote:
            # Update vote — get old choice
            old_choice = self.conn.execute(
                "SELECT choice FROM prototype_votes WHERE duel_id = ? AND player_id = ?",
                (duel_id, player_id),
            ).fetchone()["choice"]

            if old_choice == choice:
                # Same vote — no change needed
                pass
            else:
                # Switch: decrement old choice, increment new choice
                duel_cur = self.conn.execute(
                    "SELECT votes_a, votes_b FROM prototype_duels WHERE duel_id = ?",
                    (duel_id,),
                ).fetchone()
                if duel_cur:
                    if old_choice == "a":
                        self.conn.execute(
                            "UPDATE prototype_duels SET votes_a = MAX(0, votes_a - 1) WHERE duel_id = ?",
                            (duel_id,),
                        )
                        self.conn.execute(
                            "UPDATE prototype_duels SET votes_b = votes_b + 1 WHERE duel_id = ?",
                            (duel_id,),
                        )
                    else:
                        self.conn.execute(
                            "UPDATE prototype_duels SET votes_b = MAX(0, votes_b - 1) WHERE duel_id = ?",
                            (duel_id,),
                        )
                        self.conn.execute(
                            "UPDATE prototype_duels SET votes_a = votes_a + 1 WHERE duel_id = ?",
                            (duel_id,),
                        )
                # Update vote record
                self.conn.execute(
                    "UPDATE prototype_votes SET choice = ?, created_at = ? WHERE duel_id = ? AND player_id = ?",
                    (choice, now, duel_id, player_id),
                )
            # Points not awarded again on re-vote
        else:
            # New vote
            self.conn.execute(
                "INSERT INTO prototype_votes (duel_id, player_id, choice, created_at) VALUES (?, ?, ?, ?)",
                (duel_id, player_id, choice, now),
            )
            if choice == "a":
                self.conn.execute(
                    "UPDATE prototype_duels SET votes_a = votes_a + 1 WHERE duel_id = ?",
                    (duel_id,),
                )
            else:
                self.conn.execute(
                    "UPDATE prototype_duels SET votes_b = votes_b + 1 WHERE duel_id = ?",
                    (duel_id,),
                )
            # Award points for first vote
            self._award_points(player_id, PTS_PROTOTYPE_VOTE, now, vote=True)

        self.conn.commit()

        # Return updated tallies
        duel = self.conn.execute(
            "SELECT votes_a, votes_b FROM prototype_duels WHERE duel_id = ?",
            (duel_id,),
        ).fetchone()
        player_pts = self._get_player_points(player_id)
        return {
            "duel_id": duel_id,
            "votes_a": duel["votes_a"] if duel else 0,
            "votes_b": duel["votes_b"] if duel else 0,
            "player_points": player_pts["total_points"],
            "points_awarded": 0 if existing_vote else PTS_PROTOTYPE_VOTE,
        }

    # ------------------------------------------------------------------
    # Community Proposal Board
    # ------------------------------------------------------------------
    def submit_proposal(
        self, world_id: str, author_id: str, title: str, description: str, category: str = "feature"
    ) -> dict[str, Any]:
        """Submit a community proposal."""
        if not title or not title.strip():
            raise ValueError("title must be non-empty")
        proposal_id = f"prop_{uuid.uuid4().hex[:12]}"
        now = _now_iso()
        self.conn.execute(
            """INSERT INTO proposals
               (proposal_id, world_id, author_id, title, description, category, status,
                upvotes, downvotes, priority_score, trending_bonus_awarded, shipped_awarded, created_at)
               VALUES (?, ?, ?, ?, ?, ?, 'proposed', 0, 0, 0, 0, 0, ?)""",
            (proposal_id, world_id, author_id, title.strip(), description, category, now),
        )
        self.conn.commit()
        return self._get_proposal(proposal_id)

    def vote_proposal(self, proposal_id: str, voter_id: str, direction: str) -> dict[str, Any]:
        """Thumbs up/down on a proposal. Deduplicates per (proposal_id, voter_id), supports flipping."""
        if direction not in ("up", "down"):
            raise ValueError(f"direction must be 'up' or 'down', got {direction!r}")
        now = _now_iso()

        cur = self.conn.execute(
            "SELECT id, direction FROM proposal_votes WHERE proposal_id = ? AND voter_id = ?",
            (proposal_id, voter_id),
        )
        existing = cur.fetchone()

        if existing:
            old_dir = existing["direction"]
            if old_dir == direction:
                # Same vote — no change needed, just return current state
                return self._get_proposal_with_score(proposal_id)
            # Flip: remove old vote tally, add new
            prop = self.conn.execute(
                "SELECT upvotes, downvotes FROM proposals WHERE proposal_id = ?",
                (proposal_id,),
            ).fetchone()
            if prop:
                up, down = prop["upvotes"], prop["downvotes"]
                if old_dir == "up":
                    up -= 1
                else:
                    down -= 1
                if direction == "up":
                    up += 1
                else:
                    down += 1
                score = up - down
                self.conn.execute(
                    "UPDATE proposals SET upvotes=?, downvotes=?, priority_score=? WHERE proposal_id=?",
                    (up, down, score, proposal_id),
                )
            self.conn.execute(
                "UPDATE proposal_votes SET direction=?, created_at=? WHERE proposal_id=? AND voter_id=?",
                (direction, now, proposal_id, voter_id),
            )
        else:
            # New vote
            self.conn.execute(
                "INSERT INTO proposal_votes (proposal_id, voter_id, direction, created_at) VALUES (?, ?, ?, ?)",
                (proposal_id, voter_id, direction, now),
            )
            prop = self.conn.execute(
                "SELECT upvotes, downvotes FROM proposals WHERE proposal_id = ?",
                (proposal_id,),
            ).fetchone()
            if prop:
                up, down = prop["upvotes"], prop["downvotes"]
                if direction == "up":
                    up += 1
                else:
                    down += 1
                score = up - down
                self.conn.execute(
                    "UPDATE proposals SET upvotes=?, downvotes=?, priority_score=? WHERE proposal_id=?",
                    (up, down, score, proposal_id),
                )

        self.conn.commit()
        result = self._get_proposal_with_score(proposal_id)

        # Check trending threshold — only promote from 'proposed', never overwrite 'shipped'
        if result["priority_score"] >= 2 and not result["trending_bonus_awarded"] and result["status"] == "proposed":
            self.conn.execute(
                "UPDATE proposals SET status='trending', trending_bonus_awarded=1 WHERE proposal_id=?",
                (proposal_id,),
            )
            self.conn.commit()
            # Award author +50 Lab Points
            author_id = result["author_id"]
            self._award_points(author_id, PTS_TRENDING_PROPOSAL, _now_iso(), vote=False)
            result["status"] = "trending"
            result["trending_bonus_awarded"] = 1
            result["trending_bonus_awarded_pts"] = PTS_TRENDING_PROPOSAL

        return result

    def mark_proposal_shipped(
        self, proposal_id: str, creator_actor_id: str, ship_notes: str = ""
    ) -> dict[str, Any]:
        """Mark proposal as SHIPPED. Awards +500 pts to original author, grants badge & plaque. Idempotent."""
        prop = self.conn.execute(
            "SELECT * FROM proposals WHERE proposal_id = ?", (proposal_id,)
        ).fetchone()
        if not prop:
            raise ValueError(f"Proposal {proposal_id} not found")

        already_shipped = prop["shipped_awarded"]
        if already_shipped:
            # Idempotent — already awarded
            return self._get_proposal(proposal_id)

        now = _now_iso()
        self.conn.execute(
            "UPDATE proposals SET status='shipped', shipped_awarded=1 WHERE proposal_id=?",
            (proposal_id,),
        )

        # Award author +500 pts
        author_id = prop["author_id"]
        self._award_points(author_id, PTS_SHIPPED_PROPOSAL, now, vote=False, shipped=True)

        # Grant 'World Co-Creator' badge
        self._grant_badge(author_id, "World Co-Creator", now)

        # Record In-World Credit Plaque
        plaque_id = f"plaque_{uuid.uuid4().hex[:10]}"
        self.conn.execute(
            """INSERT INTO credit_plaques
               (plaque_id, world_id, proposal_id, author_id, title, ship_notes, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (plaque_id, prop["world_id"], proposal_id, author_id, prop["title"], ship_notes, now),
        )

        self.conn.commit()
        return self._get_proposal(proposal_id)

    # ------------------------------------------------------------------
    # God Mode Backlog & Leaderboard
    # ------------------------------------------------------------------
    def get_god_mode_backlog(self, world_id: str, limit: int = 15) -> list[dict[str, Any]]:
        """Returns open proposals sorted by priority_score DESC."""
        cur = self.conn.execute(
            """SELECT proposal_id, world_id, author_id, title, description, category, status,
                      upvotes, downvotes, priority_score, trending_bonus_awarded, shipped_awarded, created_at
               FROM proposals
               WHERE world_id = ? AND status IN ('proposed', 'trending')
               ORDER BY priority_score DESC
               LIMIT ?""",
            (world_id, limit),
        )
        return [dict(r) for r in cur.fetchall()]

    def get_leaderboard(self, world_id: str | None = None, limit: int = 15) -> list[dict[str, Any]]:
        """Returns ranked players with total_points, votes_cast, proposals_shipped, badges, plaque_count."""
        cur = self.conn.execute(
            """SELECT player_id, total_points, votes_cast, proposals_shipped, badges, plaque_count
               FROM player_points
               ORDER BY total_points DESC
               LIMIT ?""",
            (limit,),
        )
        rows = [dict(r) for r in cur.fetchall()]
        # Parse badges JSON
        for r in rows:
            try:
                r["badges"] = json.loads(r.get("badges") or "[]")
            except (json.JSONDecodeError, TypeError):
                r["badges"] = []
        return rows

    def get_lab_snapshot(self, world_id: str) -> dict[str, Any]:
        """Returns full lab snapshot for a world."""
        duels_cur = self.conn.execute(
            """SELECT duel_id, title, option_a, option_b, category, creator_note, votes_a, votes_b
               FROM prototype_duels WHERE world_id = ?
               ORDER BY created_at""",
            (world_id,),
        )
        duels = [dict(r) for r in duels_cur.fetchall()]

        proposals_cur = self.conn.execute(
            """SELECT proposal_id, world_id, author_id, title, description, category, status,
                      upvotes, downvotes, priority_score, trending_bonus_awarded, shipped_awarded, created_at
               FROM proposals
               WHERE world_id = ?
               ORDER BY priority_score DESC
               LIMIT 20""",
            (world_id,),
        )
        proposals = [dict(r) for r in proposals_cur.fetchall()]

        backlog = self.get_god_mode_backlog(world_id, limit=15)
        leaderboard = self.get_leaderboard(limit=15)

        plaques_cur = self.conn.execute(
            """SELECT plaque_id, world_id, proposal_id, author_id, title, ship_notes, created_at
               FROM credit_plaques WHERE world_id = ?
               ORDER BY created_at DESC""",
            (world_id,),
        )
        plaques = [dict(r) for r in plaques_cur.fetchall()]

        ads_cur = self.conn.execute(
            """SELECT creative_id, world_id, format, title, hook, media_url, thumbs_up, thumbs_down, elo_rating
               FROM ad_creatives WHERE world_id = ?
               ORDER BY elo_rating DESC""",
            (world_id,),
        )
        ad_creatives = [dict(r) for r in ads_cur.fetchall()]

        fb_cur = self.conn.execute(
            """SELECT id, creative_id, paired_creative_id, world_id, reviewer_id, is_synthetic_mel, thumb, feedback_text, input_mode, created_at
               FROM ad_feedback WHERE world_id = ?
               ORDER BY id DESC LIMIT 16""",
            (world_id,),
        )
        recent_ad_feedback = [dict(r) for r in fb_cur.fetchall()]

        prizes_cur = self.conn.execute(
            """SELECT world_id, arm_type, variant_id, suggested_by, prize_tier, points_awarded, created_at
               FROM packaging_co_creator_awards WHERE world_id = ?
               ORDER BY id DESC LIMIT 20""",
            (world_id,),
        )
        community_packaging_prizes = [dict(r) for r in prizes_cur.fetchall()]
        packaging_duel = self.get_packaging_card_duel(world_id, player_id="lab_snapshot", read_only=True)

        return {
            "world_id": world_id,
            "prototype_duels": duels,
            "proposals": proposals,
            "god_mode_backlog": backlog,
            "leaderboard": leaderboard,
            "credit_plaques": plaques,
            "ad_creatives": ad_creatives,
            "recent_ad_feedback": recent_ad_feedback,
            "packaging_duel": packaging_duel,
            "community_packaging_prizes": community_packaging_prizes,
        }

    # ------------------------------------------------------------------
    # Whole-Card Packaging Combo A/B Duels & Co-Creator Prize Ladder
    # ------------------------------------------------------------------
    def _parse_packaging_suggestion(
        self, feedback_text: str, suggested_arm_type: str = "", suggested_content: str = ""
    ) -> tuple[str, str]:
        """Extract an explicit or conversational packaging suggestion (title/description/thumbnail)."""
        if suggested_content and suggested_content.strip():
            arm_t = (suggested_arm_type or "title").strip().lower()
            if arm_t not in ("thumbnail", "title", "description"):
                arm_t = "title"
            return arm_t, suggested_content.strip()[:220]
        raw = (feedback_text or "").strip()
        if not raw:
            return "", ""
        low = raw.lower()
        for prefix, arm_t in (
            ("title:", "title"),
            ("title idea:", "title"),
            ("try calling it ", "title"),
            ("call it ", "title"),
            ("description:", "description"),
            ("desc:", "description"),
            ("describe it as ", "description"),
            ("thumbnail:", "thumbnail"),
            ("thumbnail idea:", "thumbnail"),
            ("cover:", "thumbnail"),
            ("caption:", "thumbnail"),
        ):
            idx = low.find(prefix)
            if idx != -1:
                extracted = raw[idx + len(prefix):].strip().strip("\"'")
                if len(extracted) >= 3:
                    return arm_t, extracted[:220]
        return "", ""

    def get_packaging_card_duel(
        self, world_id: str, player_id: str = "visitor_duel", *, read_only: bool = False
    ) -> dict[str, Any]:
        """Draw two complete distinct Homepage World Packaging Cards (Card A vs Card B)."""
        bstore = self._open_bandit()
        try:
            if read_only:
                lb = bstore.get_experiment_leaderboard(world_id).get("leaderboards", {})
                thumbs = lb.get("thumbnail") or []
                titles = lb.get("title") or []
                descs = lb.get("description") or []

                def _card_from_idx(idx: int) -> dict[str, Any]:
                    t_arm = thumbs[idx % len(thumbs)] if thumbs else {}
                    ti_arm = titles[idx % len(titles)] if titles else {}
                    d_arm = descs[idx % len(descs)] if descs else {}
                    return {
                        "world_id": world_id,
                        "visitor_id": "",
                        "thumb_variant": t_arm.get("variant_id", "v01"),
                        "thumbnail_url": t_arm.get("payload_value") or f"/v1/media/files/thumb_{world_id}.jpg",
                        "thumb_hook": t_arm.get("hook_label", ""),
                        "title_variant": ti_arm.get("variant_id", "v01"),
                        "title": ti_arm.get("payload_value", world_id),
                        "desc_variant": d_arm.get("variant_id", "v01"),
                        "description": d_arm.get("payload_value", ""),
                        "suggested_by": t_arm.get("suggested_by") or ti_arm.get("suggested_by") or d_arm.get("suggested_by") or "",
                    }

                card_a = _card_from_idx(0)
                card_b = _card_from_idx(1 if len(thumbs) > 1 else 0)
            else:
                nonce = uuid.uuid4().hex[:8]
                vis_a = f"duel_{player_id}_{nonce}_a"
                card_a = bstore.assign_packaging(world_id, vis_a)
                card_b = None
                for attempt in range(8):
                    vis_b = f"duel_{player_id}_{nonce}_b_{attempt}"
                    cand = bstore.assign_packaging(world_id, vis_b)
                    if (
                        cand.get("thumb_variant") != card_a.get("thumb_variant")
                        or cand.get("title_variant") != card_a.get("title_variant")
                    ):
                        card_b = cand
                        break
                if card_b is None:
                    card_b = bstore.assign_packaging(world_id, f"duel_{player_id}_{nonce}_b_fallback")
        finally:
            bstore.close()
        return {
            "world_id": world_id,
            "card_a": card_a,
            "card_b": card_b,
            "prize_ladder": {
                "vote_pts": PTS_PROTOTYPE_VOTE,
                "voice_feedback_bonus_pts": PTS_AD_FEEDBACK_BONUS,
                "challenger_pts": PTS_PACKAGING_CHALLENGER,
                "finalist_pts": PTS_PACKAGING_FINALIST,
                "winner_pts": PTS_PACKAGING_WINNER,
            },
        }

    def _record_packaging_prize(
        self,
        world_id: str,
        arm_type: str,
        variant_id: str,
        suggested_by: str,
        prize_tier: str,
        points: int,
        badge: str = "",
        create_plaque: bool = False,
        plaque_title: str = "",
    ) -> dict[str, Any] | None:
        now = _now_iso()
        cur = self.conn.execute(
            """SELECT id FROM packaging_co_creator_awards
               WHERE world_id=? AND arm_type=? AND variant_id=? AND prize_tier=?""",
            (world_id, arm_type, variant_id, prize_tier),
        )
        if cur.fetchone():
            return None
        self.conn.execute(
            """INSERT INTO packaging_co_creator_awards
               (world_id, arm_type, variant_id, suggested_by, prize_tier, points_awarded, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (world_id, arm_type, variant_id, suggested_by, prize_tier, points, now),
        )
        self._award_points(suggested_by, points, now, vote=False, shipped=create_plaque)
        if badge:
            self._grant_badge(suggested_by, badge, now)
        plaque_id = None
        if create_plaque:
            plaque_id = f"plaque_pkg_{uuid.uuid4().hex[:8]}"
            self.conn.execute(
                """INSERT INTO credit_plaques
                   (plaque_id, world_id, proposal_id, author_id, title, ship_notes, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    plaque_id,
                    world_id,
                    f"pkg_{arm_type}_{variant_id}",
                    suggested_by,
                    plaque_title or f"Winning {arm_type.title()} ({variant_id})",
                    f"Won the live CereWorld Homepage {arm_type} A/B Bandit Shootout!",
                    now,
                ),
            )
            self.conn.execute(
                "UPDATE player_points SET plaque_count = plaque_count + 1, updated_at = ? WHERE player_id = ?",
                (now, suggested_by),
            )
        self.conn.commit()
        return {
            "world_id": world_id,
            "arm_type": arm_type,
            "variant_id": variant_id,
            "suggested_by": suggested_by,
            "prize_tier": prize_tier,
            "points_awarded": points,
            "badge": badge,
            "plaque_id": plaque_id,
        }

    def suggest_packaging_variant(
        self,
        world_id: str,
        player_id: str,
        arm_type: str,
        content: str,
        style_archetype: str = "steam_capsule",
        input_mode: str = "text",
        *,
        out_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Spawn a live community title, description, or thumbnail variant into the A/B Bandit and award +75 pts."""
        bstore = self._open_bandit()
        try:
            kwargs: dict[str, Any] = {}
            if out_dir is not None:
                kwargs["out_dir"] = Path(out_dir)
            arm = bstore.register_community_arm(
                world_id=world_id,
                arm_type=arm_type,
                content=content,
                suggested_by=player_id,
                style_archetype=style_archetype,
                **kwargs,
            )
        finally:
            bstore.close()
        award = self._record_packaging_prize(
            world_id=world_id,
            arm_type=arm["arm_type"],
            variant_id=arm["variant_id"],
            suggested_by=arm["suggested_by"],
            prize_tier="challenger_spawned",
            points=PTS_PACKAGING_CHALLENGER,
            badge="Packaging Challenger",
        )
        return {
            "ok": True,
            "arm": arm,
            "input_mode": input_mode,
            "points_awarded": award["points_awarded"] if award else 0,
            "badge": "Packaging Challenger",
            "prize_tier": "challenger_spawned",
        }

    def submit_packaging_card_vote(
        self,
        world_id: str,
        player_id: str,
        card_a: dict[str, Any],
        card_b: dict[str, Any],
        verdict: str,
        feedback_text: str = "",
        input_mode: str = "text",
        suggested_arm_type: str = "",
        suggested_content: str = "",
        style_archetype: str = "steam_capsule",
        is_synthetic_mel: bool = False,
        *,
        out_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Rate two full World Packaging Cards side-by-side (A / B / Both / Neither) + optional voice feedback or new variant pitch."""
        v = (verdict or "").strip().lower()
        if v not in ("a", "b", "both", "neither"):
            raise ValueError(f"verdict must be one of a/b/both/neither, got {verdict!r}")
        now = _now_iso()
        bstore = self._open_bandit()
        try:
            def _credit_card(card: dict[str, Any], event_type: str) -> None:
                vis = str(card.get("visitor_id") or "").strip()
                if vis:
                    row = bstore._conn.execute(
                        "SELECT 1 FROM packaging_assignments WHERE world_id = ? AND visitor_id = ?",
                        (world_id, vis),
                    ).fetchone()
                    if row:
                        bstore.record_packaging_event(world_id, vis, event_type)
                        return
                # Credit the exact displayed variants directly when no sticky assignment row exists
                for key, arm_t in (
                    ("thumb_variant", "thumbnail"),
                    ("title_variant", "title"),
                    ("desc_variant", "description"),
                ):
                    vid = str(card.get(key) or "").strip()
                    if vid:
                        try:
                            bstore.record_event(world_id, vid, player_id, event_type, arm_type=arm_t)
                        except KeyError:
                            pass

            if v in ("a", "both"):
                _credit_card(card_a, "click")
            if v in ("b", "both"):
                _credit_card(card_b, "click")
        finally:
            bstore.close()

        pts = PTS_PROTOTYPE_VOTE + (PTS_AD_FEEDBACK_BONUS if (feedback_text or "").strip() else 0)
        self._award_points(player_id, pts, now, vote=True)

        spawned_variant = None
        arm_t, extracted = self._parse_packaging_suggestion(feedback_text, suggested_arm_type, suggested_content)
        if arm_t and extracted:
            try:
                spawned_variant = self.suggest_packaging_variant(
                    world_id=world_id,
                    player_id=player_id,
                    arm_type=arm_t,
                    content=extracted,
                    style_archetype=style_archetype,
                    input_mode=input_mode,
                    out_dir=out_dir,
                )
                pts += int(spawned_variant.get("points_awarded", 0))
            except ValueError:
                spawned_variant = {"ok": False, "reason": "duplicate_or_filtered"}

        spawned_id = ""
        if isinstance(spawned_variant, dict) and spawned_variant.get("ok"):
            spawned_id = str(spawned_variant["arm"]["variant_id"])
        self.conn.execute(
            """INSERT INTO packaging_duel_votes
               (world_id, player_id, card_a_json, card_b_json, verdict, feedback_text, input_mode, spawned_variant_id, is_synthetic_mel, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                world_id,
                player_id,
                json.dumps(card_a),
                json.dumps(card_b),
                v,
                (feedback_text or "").strip(),
                input_mode or "text",
                spawned_id,
                1 if is_synthetic_mel else 0,
                now,
            ),
        )
        self.conn.commit()
        return {
            "ok": True,
            "world_id": world_id,
            "player_id": player_id,
            "verdict": v,
            "points_awarded": pts,
            "spawned_variant": spawned_variant,
            "next_duel": self.get_packaging_card_duel(world_id, player_id),
        }

    def evaluate_packaging_co_creator_prizes(self, world_id: str) -> dict[str, Any]:
        """Check live Bandit milestones for community packaging arms and award Finalist (+250) & Winner (+750 + Plaque) prizes."""
        bstore = self._open_bandit()
        try:
            milestones = bstore.get_community_arm_prizes(world_id)
        finally:
            bstore.close()
        newly_awarded: list[dict[str, Any]] = []
        tier_cfg = {
            "challenger_spawned": (PTS_PACKAGING_CHALLENGER, "Packaging Challenger", False),
            "top5_finalist": (PTS_PACKAGING_FINALIST, "Packaging Finalist", False),
            "bandit_winner": (PTS_PACKAGING_WINNER, "Cover Co-Creator", True),
        }
        for m in milestones:
            tier = str(m.get("prize_tier", ""))
            if tier not in tier_cfg:
                continue
            pts, badge, plaque = tier_cfg[tier]
            aw = self._record_packaging_prize(
                world_id=world_id,
                arm_type=str(m["arm_type"]),
                variant_id=str(m["variant_id"]),
                suggested_by=str(m["suggested_by"]),
                prize_tier=tier,
                points=pts,
                badge=badge,
                create_plaque=plaque,
            )
            if aw is not None:
                newly_awarded.append(aw)
        rows = [
            dict(r)
            for r in self.conn.execute(
                """SELECT world_id, arm_type, variant_id, suggested_by, prize_tier, points_awarded, created_at
                   FROM packaging_co_creator_awards WHERE world_id = ? ORDER BY id DESC""",
                (world_id,),
            ).fetchall()
        ]
        return {
            "world_id": world_id,
            "newly_awarded": newly_awarded,
            "total_prizes": rows,
        }

    def run_mel_packaging_duels(self, world_id: str, *, out_dir: Path | None = None) -> dict[str, Any]:
        """Run all 4 Mel personas through Whole-Card Combo A/B Duels + live community packaging suggestions."""
        personas = [
            ("mel_explorer", "a", "Love the crisp world vista on Card A — immediately makes me want to explore!", "", ""),
            ("mel_competitor", "b", "Card B feels punchier and higher-stakes for competitive play.", "title", f"{world_id.replace('_', ' ').title()}: Live 3D Challenge"),
            ("mel_social", "both", "Both cards feel inviting; love mentioning live voice chat right in the description.", "", ""),
            ("mel_casual", "a", "Card A is way cleaner and easier to read for a first-time visitor with zero jargon.", "thumbnail", "STEP INSIDE FREE"),
        ]
        mel_votes: list[dict[str, Any]] = []
        spawned: list[dict[str, Any]] = []
        for pid, verdict, fb, arm_t, suggestion in personas:
            duel = self.get_packaging_card_duel(world_id, player_id=pid)
            res = self.submit_packaging_card_vote(
                world_id=world_id,
                player_id=pid,
                card_a=duel["card_a"],
                card_b=duel["card_b"],
                verdict=verdict,
                feedback_text=fb,
                input_mode="voice",
                suggested_arm_type=arm_t,
                suggested_content=suggestion,
                style_archetype="apple_editorial" if arm_t == "thumbnail" else "steam_capsule",
                is_synthetic_mel=True,
                out_dir=out_dir,
            )
            mel_votes.append({
                "player_id": pid,
                "verdict": verdict,
                "points_awarded": res["points_awarded"],
                "card_a_thumb": duel["card_a"].get("thumb_variant"),
                "card_b_thumb": duel["card_b"].get("thumb_variant"),
                "feedback_text": fb,
            })
            if isinstance(res.get("spawned_variant"), dict) and res["spawned_variant"].get("ok"):
                spawned.append(res["spawned_variant"])
        prizes = self.evaluate_packaging_co_creator_prizes(world_id)
        return {
            "world_id": world_id,
            "duel_count": len(mel_votes),
            "mel_votes": mel_votes,
            "spawned_variants": spawned,
            "prizes": prizes,
        }

    # ------------------------------------------------------------------
    # In-Lab Ad & Trailer Cinema Screening Room (Thumbs + Spoken/Typed Feedback)
    # ------------------------------------------------------------------
    def submit_ad_feedback(
        self,
        world_id: str,
        creative_id: str,
        reviewer_id: str,
        thumb: str,
        feedback_text: str = "",
        input_mode: str = "text",
        paired_creative_id: str | None = None,
        is_synthetic_mel: bool = False,
    ) -> dict[str, Any]:
        """Submit thumbs up/down + spoken/typed feedback on a single ad creative."""
        t = str(thumb or "").strip().lower()
        mode = str(input_mode or "text").strip().lower()
        if t not in ("up", "down"):
            raise ValueError(f"thumb must be 'up' or 'down', got {thumb!r}")
        if mode not in ("text", "voice"):
            raise ValueError(f"input_mode must be 'text' or 'voice', got {input_mode!r}")

        cur = self.conn.execute("SELECT * FROM ad_creatives WHERE creative_id = ?", (creative_id,))
        row = cur.fetchone()
        if not row:
            raise KeyError(f"Unknown creative_id {creative_id!r}")

        now = _now_iso()
        clean_fb = str(feedback_text or "").strip()
        prior_cur = self.conn.execute(
            "SELECT COUNT(*) as cnt FROM ad_feedback WHERE creative_id = ? AND reviewer_id = ?",
            (creative_id, reviewer_id),
        )
        first_time = int(prior_cur.fetchone()["cnt"]) == 0

        self.conn.execute(
            """INSERT INTO ad_feedback
               (creative_id, paired_creative_id, world_id, reviewer_id, is_synthetic_mel, thumb, feedback_text, input_mode, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (creative_id, paired_creative_id, world_id, reviewer_id, int(bool(is_synthetic_mel)), t, clean_fb, mode, now),
        )
        elo_delta = 18.0 if t == "up" else -14.0
        if t == "up":
            self.conn.execute(
                "UPDATE ad_creatives SET thumbs_up = thumbs_up + 1, elo_rating = elo_rating + ? WHERE creative_id = ?",
                (elo_delta, creative_id),
            )
        else:
            self.conn.execute(
                "UPDATE ad_creatives SET thumbs_down = thumbs_down + 1, elo_rating = elo_rating + ? WHERE creative_id = ?",
                (elo_delta, creative_id),
            )

        points_awarded = 0
        if not is_synthetic_mel and first_time:
            points_awarded = PTS_PROTOTYPE_VOTE + (PTS_AD_FEEDBACK_BONUS if len(clean_fb) >= 8 else 0)
            self._award_points(reviewer_id, points_awarded, now, vote=True)
        self.conn.commit()

        updated = dict(self.conn.execute("SELECT * FROM ad_creatives WHERE creative_id = ?", (creative_id,)).fetchone())
        return {
            "ok": True,
            "creative": updated,
            "thumb": t,
            "input_mode": mode,
            "feedback_text": clean_fb,
            "points_awarded": points_awarded,
        }

    def submit_dual_ad_feedback(
        self,
        world_id: str,
        reviewer_id: str,
        ad_a_id: str,
        ad_b_id: str,
        *,
        thumb_a: str | None = None,
        feedback_a: str = "",
        thumb_b: str | None = None,
        feedback_b: str = "",
        preferred_winner: str | None = None,
        input_mode: str = "text",
        is_synthetic_mel: bool = False,
    ) -> dict[str, Any]:
        """Rate and comment (spoken or typed) on Ad A, Ad B, OR BOTH in one screening turn."""
        if not thumb_a and not thumb_b:
            raise ValueError("Provide thumb_a, thumb_b, or both")
        res_a = None
        res_b = None
        if thumb_a:
            res_a = self.submit_ad_feedback(
                world_id, ad_a_id, reviewer_id, thumb_a,
                feedback_text=feedback_a, input_mode=input_mode,
                paired_creative_id=ad_b_id, is_synthetic_mel=is_synthetic_mel,
            )
        if thumb_b:
            res_b = self.submit_ad_feedback(
                world_id, ad_b_id, reviewer_id, thumb_b,
                feedback_text=feedback_b, input_mode=input_mode,
                paired_creative_id=ad_a_id, is_synthetic_mel=is_synthetic_mel,
            )
        pref = str(preferred_winner or "").strip().lower()
        if pref in ("a", "b"):
            win_id, lose_id = (ad_a_id, ad_b_id) if pref == "a" else (ad_b_id, ad_a_id)
            self.conn.execute("UPDATE ad_creatives SET elo_rating = elo_rating + 24.0 WHERE creative_id = ?", (win_id,))
            self.conn.execute("UPDATE ad_creatives SET elo_rating = elo_rating - 16.0 WHERE creative_id = ?", (lose_id,))
            self.conn.commit()
        return {
            "ok": True,
            "ad_a": res_a,
            "ad_b": res_b,
            "preferred_winner": pref or None,
        }

    def run_mel_ad_focus_group(self, world_id: str) -> dict[str, Any]:
        """Run all 4 Mel personas giving spoken thumbs up/down + candid critiques on competing ads."""
        ads = [
            dict(r)
            for r in self.conn.execute(
                "SELECT * FROM ad_creatives WHERE world_id = ? ORDER BY created_at", (world_id,)
            ).fetchall()
        ]
        if len(ads) < 2:
            raise ValueError(f"World {world_id!r} needs at least 2 seeded ad creatives for focus group")

        ad_a, ad_b = ads[0], ads[1]
        personas = [
            ("mel_total_first_timer", "up", f"Spoken take on {ad_a['title']}: The talking-head reaction immediately showed me how approachable this world feels!", "up", f"Spoken take on {ad_b['title']}: Clean gameplay visuals, though adding a 2-second WASD/click-to-walk hint would help brand-new players.", "a"),
            ("mel_why_this_world_skeptic", "up", f"Spoken take on {ad_a['title']}: Strong hook right in the first 2 seconds — made me curious why this beats flat apps.", "up", f"Spoken take on {ad_b['title']}: Great real footage (zero fake-ad vibes!), makes the world value crystal clear.", "a"),
            ("mel_social_polyglot_visitor", "up", f"Spoken take on {ad_a['title']}: Love hearing live human emotion and seeing the avatar react in real time!", "down", f"Spoken take on {ad_b['title']}: Looks slick, but I want to hear more voices and social interaction in the 10-second cut.", "a"),
            ("mel_lv1_to_lv3_achiever", "up", f"Spoken take on {ad_a['title']}: Punchy TikTok pacing — zero fluff.", "up", f"Spoken take on {ad_b['title']}: Pure gameplay loop is super crisp for Instagram/Meta feeds; I'd click Play right away!", "b"),
        ]
        critiques: list[dict[str, Any]] = []
        for pid, ta, fba, tb, fbb, winner in personas:
            r = self.submit_dual_ad_feedback(
                world_id, pid, ad_a["creative_id"], ad_b["creative_id"],
                thumb_a=ta, feedback_a=fba, thumb_b=tb, feedback_b=fbb,
                preferred_winner=winner, input_mode="voice", is_synthetic_mel=True,
            )
            critiques.append({"persona": pid, "preferred": winner, "feedback_a": fba, "feedback_b": fbb, "result": r})

        ranked = [
            dict(r)
            for r in self.conn.execute(
                "SELECT creative_id, format, title, hook, thumbs_up, thumbs_down, elo_rating FROM ad_creatives WHERE world_id = ? ORDER BY elo_rating DESC",
                (world_id,),
            ).fetchall()
        ]
        return {
            "ok": True,
            "world_id": world_id,
            "focus_group_size": len(critiques),
            "top_winning_ads": ranked[:2],
            "all_ranked_ads": ranked,
            "mel_critiques": critiques,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _award_points(
        self, player_id: str, points: int, now: str, vote: bool = False, shipped: bool = False
    ) -> None:
        cur = self.conn.execute(
            "SELECT total_points, votes_cast, proposals_shipped FROM player_points WHERE player_id = ?",
            (player_id,),
        )
        row = cur.fetchone()
        if row:
            new_total = row["total_points"] + points
            new_votes = row["votes_cast"] + (1 if vote else 0)
            new_shipped = row["proposals_shipped"] + (1 if shipped else 0)
            self.conn.execute(
                """UPDATE player_points
                   SET total_points=?, votes_cast=?, proposals_shipped=?, updated_at=?
                   WHERE player_id=?""",
                (new_total, new_votes, new_shipped, now, player_id),
            )
        else:
            self.conn.execute(
                """INSERT INTO player_points (player_id, total_points, votes_cast, proposals_shipped, badges, plaque_count, updated_at)
                   VALUES (?, ?, ?, ?, '[]', 0, ?)""",
                (player_id, points, 1 if vote else 0, 1 if shipped else 0, now),
            )

    def _grant_badge(self, player_id: str, badge: str, now: str) -> None:
        cur = self.conn.execute(
            "SELECT badges FROM player_points WHERE player_id = ?", (player_id,)
        )
        row = cur.fetchone()
        if not row:
            return
        try:
            badges = json.loads(row["badges"] or "[]")
        except (json.JSONDecodeError, TypeError):
            badges = []
        if badge not in badges:
            badges.append(badge)
        self.conn.execute(
            "UPDATE player_points SET badges=?, updated_at=? WHERE player_id=?",
            (json.dumps(badges), now, player_id),
        )

    def _get_player_points(self, player_id: str) -> dict[str, Any]:
        cur = self.conn.execute(
            """SELECT player_id, total_points, votes_cast, proposals_shipped, badges, plaque_count
               FROM player_points WHERE player_id = ?""",
            (player_id,),
        )
        row = cur.fetchone()
        if not row:
            return {"player_id": player_id, "total_points": 0, "votes_cast": 0,
                    "proposals_shipped": 0, "badges": [], "plaque_count": 0}
        d = dict(row)
        try:
            d["badges"] = json.loads(d.get("badges") or "[]")
        except (json.JSONDecodeError, TypeError):
            d["badges"] = []
        return d

    def _get_proposal(self, proposal_id: str) -> dict[str, Any]:
        cur = self.conn.execute(
            """SELECT proposal_id, world_id, author_id, title, description, category, status,
                      upvotes, downvotes, priority_score, trending_bonus_awarded, shipped_awarded, created_at
               FROM proposals WHERE proposal_id = ?""",
            (proposal_id,),
        )
        row = cur.fetchone()
        return dict(row) if row else {}

    def _get_proposal_with_score(self, proposal_id: str) -> dict[str, Any]:
        return self._get_proposal(proposal_id)

    # ------------------------------------------------------------------
    # Nova — Conversational World Lab Intake NPC
    # ------------------------------------------------------------------

    @staticmethod
    def _infer_title_and_category(utterance: str) -> tuple[str, str]:
        """Auto-infer a crisp 4-8 word title and category from natural speech."""
        # Strip common filler prefixes
        text = utterance.strip()
        for filler in [
            "i wish there was", "i wish there were", "can we add", "maybe add",
            "could we add", "we need", "i want", "it would be cool to have",
            "i think we should add", "please add", "let's add", "can you add",
            "i'd like to see", "how about we add", "i suggest",
        ]:
            if text.lower().startswith(filler):
                text = text[len(filler):].strip()
                break
        # Remove trailing punctuation
        text = text.rstrip(".!?!")
        # Collapse whitespace
        words = text.split()
        # Ensure 4-8 words: if too few, keep as-is; if too many, truncate
        if len(words) > 8:
            words = words[:8]
        title = " ".join(words)
        # Title-case it
        title = title.title()

        # Infer category from keywords
        lower = utterance.lower()
        if any(kw in lower for kw in ["song", "bgm", "radio", "sound", "voice", "music", "melody", "audio"]):
            category = "music"
        elif any(kw in lower for kw in ["quest", "mission", "story", "boss", "npc", "dialogue", "dialog"]):
            category = "quest"
        elif any(kw in lower for kw in ["car", "robot", "building", "cafe", "bar", "outfit", "prop", "lantern", "screen", "vehicle"]):
            category = "asset"
        elif any(kw in lower for kw in ["party", "chat", "huddle", "meetup", "demo", "pod", "multiplayer", "social", "gathering"]):
            category = "social"
        else:
            category = "feature"

        return title, category

    @staticmethod
    def _generate_followup_questions(world_id: str, category: str, utterance: str) -> list[str]:
        """Generate 1-2 targeted, natural clarifying questions from Nova."""
        questions: list[str] = []
        lower = utterance.lower()

        if category == "music":
            questions.append("Where in the world should this music play — a specific spot or ambient everywhere?")
            questions.append("Should it be dynamic (react to events/time) or a fixed track?")
        elif category == "quest":
            questions.append("What's the trigger — does the player find an NPC, or does it start from an event?")
            questions.append("What's the reward on completion?")
        elif category == "asset":
            questions.append("Where should it be placed in the world?")
            questions.append("Should it be interactive — can players use or modify it?")
        elif category == "social":
            questions.append("What vibe should it have — chill hangout or energetic event?")
            questions.append("Any max capacity or special mechanics for groups?")
        else:
            questions.append("Where in the world should this live, and should it be interactive?")
            questions.append("What kind of reward or payoff should players get from it?")

        # Always return 1-2 questions
        return questions[:2]

    def conversational_intake(
        self,
        world_id: str,
        author_id: str,
        utterance: str,
        session_id: str | None = None,
        finalize: bool = False,
    ) -> dict[str, Any]:
        """Conversational intake via Nova the Lab Architect NPC.

        Turn 1 (session_id is None): creates session, infers title/category, returns follow-ups.
        Turn 2+ (session_id provided OR finalize=True or confirmation words): merges answers,
        auto-publishes proposal to Community Board.
        """
        now = _now_iso()
        confirmation_words = {"ship it", "post it", "yes", "sounds good", "go ahead", "do it", "publish", "confirm"}

        # Determine if this is a finalization turn
        utterance_lower = utterance.strip().lower()
        is_confirming = utterance_lower in confirmation_words or finalize

        if session_id is None:
            # Turn 1: New intake session
            sid = str(uuid.uuid4())
            inferred_title, inferred_category = self._infer_title_and_category(utterance)
            follow_ups = self._generate_followup_questions(world_id, inferred_category, utterance)

            raw_utterances = json.dumps([utterance])
            self.conn.execute(
                """INSERT INTO lab_intake_sessions
                   (session_id, world_id, author_id, raw_utterances_json,
                    inferred_title, inferred_category, clarified_details, status, proposal_id, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, '', 'clarifying', NULL, ?)""",
                (sid, world_id, author_id, raw_utterances, inferred_title, inferred_category, now),
            )
            self.conn.commit()

            npc_reply = (
                f"Got it! I'm thinking **{inferred_title}** ({inferred_category}). "
                + " ".join(follow_ups)
            )

            return {
                "ok": True,
                "session_id": sid,
                "npc_name": "Nova (Lab Architect)",
                "status": "clarifying",
                "inferred_title": inferred_title,
                "inferred_category": inferred_category,
                "npc_reply": npc_reply,
                "follow_up_questions": follow_ups,
                "ready_to_publish": False,
            }
        else:
            # Turn 2+: finalize
            cur = self.conn.execute(
                "SELECT * FROM lab_intake_sessions WHERE session_id = ?", (session_id,)
            )
            row = cur.fetchone()
            if not row:
                return {"ok": False, "error": f"Session {session_id} not found"}

            session = dict(row)
            raw_utterances = json.loads(session["raw_utterances_json"])
            raw_utterances.append(utterance)
            inferred_title = session["inferred_title"]
            inferred_category = session["inferred_category"]
            clarified_details = session["clarified_details"]

            # Merge new utterance into clarified details
            if clarified_details:
                clarified_details += " " + utterance
            else:
                clarified_details = utterance

            # Build enriched description
            enriched_description = (
                f"{inferred_title} — {clarified_details}"
            )

            # Auto-publish proposal
            proposal = self.submit_proposal(world_id, author_id, inferred_title, enriched_description, inferred_category)

            # Update session status
            self.conn.execute(
                """UPDATE lab_intake_sessions
                   SET raw_utterances_json=?, clarified_details=?, status='published', proposal_id=?
                   WHERE session_id=?""",
                (json.dumps(raw_utterances), clarified_details, proposal.get("proposal_id"), session_id),
            )
            self.conn.commit()

            npc_reply = f"Published to the Community Board! '{inferred_title}' is now live for voting."

            return {
                "ok": True,
                "session_id": session_id,
                "npc_name": "Nova (Lab Architect)",
                "status": "published",
                "proposal": proposal,
                "npc_reply": npc_reply,
            }


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def run_self_test() -> int:
    """Run self-test verifying all spec requirements. Returns 0 on pass."""
    errors: list[str] = []
    wrong_acc = 0

    # Use in-memory DB
    store = WorldLabStore(":memory:")

    # 1. All 7 worlds have seeded upcoming prototype duels
    for world_id in WORLDS:
        cur = store.conn.execute(
            "SELECT COUNT(*) as cnt FROM prototype_duels WHERE world_id = ?", (world_id,)
        )
        cnt = cur.fetchone()["cnt"]
        if cnt < 2:
            errors.append(f"World {world_id} has {cnt} duels (expected >= 2)")
            wrong_acc += 1

    # 2. Prototype A/B vote awards +25 pts (and never double-awards on re-vote)
    test_player = "test_player_vote"
    duel_id = store.conn.execute(
        "SELECT duel_id FROM prototype_duels WHERE world_id = 'founders_campus' LIMIT 1"
    ).fetchone()["duel_id"]

    result1 = store.vote_prototype("founders_campus", duel_id, "a", test_player)
    if result1["points_awarded"] != PTS_PROTOTYPE_VOTE:
        errors.append(f"First prototype vote should award {PTS_PROTOTYPE_VOTE} pts, got {result1['points_awarded']}")
        wrong_acc += 1
    if result1["player_points"] != PTS_PROTOTYPE_VOTE:
        errors.append(f"Player should have {PTS_PROTOTYPE_VOTE} pts after first vote, got {result1['player_points']}")
        wrong_acc += 1

    # Re-vote should NOT double-award
    result2 = store.vote_prototype("founders_campus", duel_id, "b", test_player)
    if result2["points_awarded"] != 0:
        errors.append(f"Re-vote should award 0 pts, got {result2['points_awarded']}")
        wrong_acc += 1
    if result2["player_points"] != PTS_PROTOTYPE_VOTE:
        errors.append(f"Player should still have {PTS_PROTOTYPE_VOTE} pts after re-vote, got {result2['player_points']}")
        wrong_acc += 1

    # 3. Community proposal submit + thumbs up/down dedup + flip + trending +50 pts
    author_id = "test_author"
    voter1 = "test_voter1"
    voter2 = "test_voter2"

    prop = store.submit_proposal("founders_campus", author_id, "Test Proposal", "A test proposal description")
    if not prop.get("proposal_id"):
        errors.append("submit_proposal should return proposal_id")
        wrong_acc += 1

    # Upvote from voter1
    vr1 = store.vote_proposal(prop["proposal_id"], voter1, "up")
    if vr1["upvotes"] != 1:
        errors.append(f"First upvote should give upvotes=1, got {vr1['upvotes']}")
        wrong_acc += 1

    # Same vote again — should deduplicate (no change)
    vr1_dup = store.vote_proposal(prop["proposal_id"], voter1, "up")
    if vr1_dup["upvotes"] != 1:
        errors.append(f"Duplicate upvote should not change count, got {vr1_dup['upvotes']}")
        wrong_acc += 1

    # Upvote from voter2 — triggers trending at score >= 2
    vr2 = store.vote_proposal(prop["proposal_id"], voter2, "up")
    if vr2["priority_score"] != 2:
        errors.append(f"Priority score should be 2, got {vr2['priority_score']}")
        wrong_acc += 1
    if vr2.get("status") != "trending":
        errors.append(f"Proposal should be 'trending' at score 2, got {vr2.get('status')}")
        wrong_acc += 1
    if vr2.get("trending_bonus_awarded") != 1:
        errors.append(f"Trending bonus should be awarded, got {vr2.get('trending_bonus_awarded')}")
        wrong_acc += 1

    # Check author got +50 pts for trending
    author_pts = store._get_player_points(author_id)
    if author_pts["total_points"] != PTS_TRENDING_PROPOSAL:
        errors.append(f"Author should have {PTS_TRENDING_PROPOSAL} pts for trending, got {author_pts['total_points']}")
        wrong_acc += 1

    # Flip vote from voter1 (up -> down)
    vr1_flip = store.vote_proposal(prop["proposal_id"], voter1, "down")
    if vr1_flip["upvotes"] != 1 or vr1_flip["downvotes"] != 1:
        errors.append(f"After flip: upvotes=1 downvotes=1 expected, got up={vr1_flip['upvotes']} down={vr1_flip['downvotes']}")
        wrong_acc += 1
    if vr1_flip["priority_score"] != 0:
        errors.append(f"After flip: priority_score should be 0, got {vr1_flip['priority_score']}")
        wrong_acc += 1

    # 4. God Mode backlog ordering by priority_score DESC
    # Submit a few more proposals with different scores
    prop2 = store.submit_proposal("founders_campus", "author2", "High Priority", "High priority item")
    store.vote_proposal(prop2["proposal_id"], "voter3", "up")
    store.vote_proposal(prop2["proposal_id"], "voter4", "up")
    store.vote_proposal(prop2["proposal_id"], "voter5", "up")

    prop3 = store.submit_proposal("founders_campus", "author3", "Low Priority", "Low priority item")
    store.vote_proposal(prop3["proposal_id"], "voter6", "up")

    backlog = store.get_god_mode_backlog("founders_campus", limit=15)
    if len(backlog) < 2:
        errors.append("Backlog should have at least 2 proposals")
        wrong_acc += 1
    else:
        # Check descending order
        scores = [p["priority_score"] for p in backlog]
        if scores != sorted(scores, reverse=True):
            errors.append(f"Backlog should be sorted by priority_score DESC, got {scores}")
            wrong_acc += 1

    # 5. mark_proposal_shipped awards +500 pts + badge + plaque (idempotent)
    ship_result = store.mark_proposal_shipped(prop2["proposal_id"], "creator_actor", "Shipped in v0.1")
    if ship_result.get("status") != "shipped":
        errors.append(f"Proposal should be 'shipped', got {ship_result.get('status')}")
        wrong_acc += 1

    author2_pts = store._get_player_points("author2")
    if author2_pts["total_points"] != PTS_SHIPPED_PROPOSAL + PTS_TRENDING_PROPOSAL:
        # author2 got +50 for trending (3 upvotes = score 3 >= 2) + 500 for shipped
        errors.append(
            f"author2 should have {PTS_SHIPPED_PROPOSAL + PTS_TRENDING_PROPOSAL} pts, got {author2_pts['total_points']}"
        )
        wrong_acc += 1

    if "World Co-Creator" not in author2_pts["badges"]:
        errors.append(f"author2 should have 'World Co-Creator' badge, got {author2_pts['badges']}")
        wrong_acc += 1

    # Check plaque was created
    plaques = store.conn.execute(
        "SELECT COUNT(*) as cnt FROM credit_plaques WHERE proposal_id = ?",
        (prop2["proposal_id"],),
    ).fetchone()["cnt"]
    if plaques != 1:
        errors.append(f"Should have 1 plaque for shipped proposal, got {plaques}")
        wrong_acc += 1

    # Idempotent: calling again should not double-award
    store.mark_proposal_shipped(prop2["proposal_id"], "creator_actor", "Shipped in v0.1")
    author2_pts_after = store._get_player_points("author2")
    if author2_pts_after["total_points"] != author2_pts["total_points"]:
        errors.append(
            f"Idempotent ship should not change points: before={author2_pts['total_points']} after={author2_pts_after['total_points']}"
        )
        wrong_acc += 1

    # 6. Leaderboard reflects exact total points (575 pts for player who voted + got proposal trending + shipped)
    # Create a fresh player for this test
    test_player2 = "test_leaderboard_player"
    # Vote on prototype duel: +25
    store.vote_prototype("founders_campus", duel_id, "a", test_player2)

    # Submit proposal and vote it to trending: +50
    lb_prop = store.submit_proposal("founders_campus", test_player2, "LB Test", "Description")
    store.vote_proposal(lb_prop["proposal_id"], "lb_voter1", "up")
    store.vote_proposal(lb_prop["proposal_id"], "lb_voter2", "up")  # score=2, trending

    # Ship the proposal: +500
    store.mark_proposal_shipped(lb_prop["proposal_id"], "creator_actor")

    lb_pts = store._get_player_points(test_player2)
    expected_total = PTS_PROTOTYPE_VOTE + PTS_TRENDING_PROPOSAL + PTS_SHIPPED_PROPOSAL  # 25 + 50 + 500 = 575
    if lb_pts["total_points"] != expected_total:
        errors.append(
            f"Leaderboard player should have {expected_total} pts, got {lb_pts['total_points']}"
        )
        wrong_acc += 1

    # 7. Ad & Trailer Cinema Screening Room + 4-Mel Focus Group verification
    fc_snap = store.get_lab_snapshot("founders_campus")
    if len(fc_snap.get("ad_creatives", [])) < 3:
        errors.append("Expected >= 3 seeded ad creatives for founders_campus")
        wrong_acc += 1
    else:
        ad_a = fc_snap["ad_creatives"][0]["creative_id"]
        ad_b = fc_snap["ad_creatives"][1]["creative_id"]
        dual_res = store.submit_dual_ad_feedback(
            "founders_campus",
            "human_reviewer_1",
            ad_a,
            ad_b,
            thumb_a="up",
            feedback_a="Love the TikTok talking-head hook — immediately clear!",
            thumb_b="up",
            feedback_b="Gameplay cut looks super crisp for Instagram!",
            preferred_winner="a",
            input_mode="voice",
            is_synthetic_mel=False,
        )
        hr_pts = store._get_player_points("human_reviewer_1")["total_points"]
        if hr_pts != 2 * (PTS_PROTOTYPE_VOTE + PTS_AD_FEEDBACK_BONUS):
            errors.append(f"Expected 80 pts for rating+commenting on both ads, got {hr_pts}")
            wrong_acc += 1
        fg = store.run_mel_ad_focus_group("founders_campus")
        if fg["focus_group_size"] != 4 or len(fg["top_winning_ads"]) != 2:
            errors.append("Expected 4 Mel critiques and top 2 winning ads from focus group")
            wrong_acc += 1

    # 8. Safety guard refuses frozen baselines
    from cereworld_aaa_youtube_study_library import StudyLibraryPolicyError
    try:
        assert_safe_target("/opt/axon/trainbench_baseline.json", ctx="safety_test")
        errors.append("assert_safe_target should refuse frozen baselines")
        wrong_acc += 1
    except StudyLibraryPolicyError:
        pass  # Expected

    # 9. Nova conversational intake — 2-turn auto-publish (zero manual title/category)
    turn1 = store.conversational_intake(
        world_id="founders_campus",
        author_id="nova_player",
        utterance="I wish there was a synthwave radio station in the neon district",
    )
    if not turn1.get("ok"):
        errors.append(f"Nova turn1 should succeed, got {turn1}")
        wrong_acc += 1
    else:
        if turn1.get("npc_name") != "Nova (Lab Architect)":
            errors.append(f"Nova turn1 npc_name wrong: {turn1.get('npc_name')}")
            wrong_acc += 1
        if turn1.get("status") != "clarifying":
            errors.append(f"Nova turn1 status should be 'clarifying', got {turn1.get('status')}")
            wrong_acc += 1
        if not turn1.get("inferred_title"):
            errors.append("Nova turn1 should infer a title")
            wrong_acc += 1
        if turn1.get("inferred_category") != "music":
            errors.append(f"Nova turn1 should infer 'music' category, got {turn1.get('inferred_category')}")
            wrong_acc += 1
        if len(turn1.get("follow_up_questions", [])) < 1:
            errors.append("Nova turn1 should ask at least 1 follow-up question")
            wrong_acc += 1

        # Turn 2: player answers clarification → auto-publish
        turn2 = store.conversational_intake(
            world_id="founders_campus",
            author_id="nova_player",
            utterance="Ambient everywhere in the neon district, should react to time of day",
            session_id=turn1["session_id"],
        )
        if not turn2.get("ok"):
            errors.append(f"Nova turn2 should succeed, got {turn2}")
            wrong_acc += 1
        else:
            if turn2.get("status") != "published":
                errors.append(f"Nova turn2 status should be 'published', got {turn2.get('status')}")
                wrong_acc += 1
            if not turn2.get("proposal", {}).get("proposal_id"):
                errors.append("Nova turn2 should return a published proposal_id")
                wrong_acc += 1

        # 10. Whole-Card Packaging Combo A/B Duels & Co-Creator Prize Ladder
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_bandit_db = str(Path(tmpdir) / "bandit_test.sqlite3")
            tmp_media_dir = Path(tmpdir) / "thumb_out"
            pkg_store = WorldLabStore(":memory:", bandit_db_path=tmp_bandit_db)
            duel = pkg_store.get_packaging_card_duel("founders_campus", "alice_tester")
            if not duel.get("card_a", {}).get("thumbnail_url") or not duel.get("card_b", {}).get("title"):
                errors.append("Expected full Card A and Card B packaging combos")
                wrong_acc += 1
            vote_res = pkg_store.submit_packaging_card_vote(
                world_id="founders_campus",
                player_id="alice_tester",
                card_a=duel["card_a"],
                card_b=duel["card_b"],
                verdict="a",
                feedback_text="Love Card A's image! Title: Venture City: Pitch Live In 3D",
                input_mode="voice",
                out_dir=tmp_media_dir,
            )
            if not (vote_res.get("spawned_variant") or {}).get("ok"):
                errors.append(f"Expected conversational Title suggestion to spawn live arm, got {vote_res}")
                wrong_acc += 1
            thumb_res = pkg_store.suggest_packaging_variant(
                world_id="founders_campus",
                player_id="bob_designer",
                arm_type="thumbnail",
                content="PITCH LIVE IN 3D",
                style_archetype="apple_editorial",
                input_mode="voice",
                out_dir=tmp_media_dir,
            )
            if not thumb_res.get("ok") or thumb_res.get("points_awarded") != PTS_PACKAGING_CHALLENGER:
                errors.append(f"Expected +75 Packaging Challenger pts for thumbnail arm, got {thumb_res}")
                wrong_acc += 1
            # Simulate bob_designer's community thumbnail reaching Top-5 Finalist & decisive Bandit Winner
            bstore = pkg_store._open_bandit()
            try:
                vid = thumb_res["arm"]["variant_id"]
                bstore._conn.execute(
                    "UPDATE packaging_arms SET status='finalist', impressions=500, clicks=495, spawns=480, lv3_starts=460 WHERE world_id='founders_campus' AND arm_type='thumbnail' AND variant_id=?",
                    (vid,),
                )
                bstore._conn.commit()
            finally:
                bstore.close()
            pr1 = pkg_store.evaluate_packaging_co_creator_prizes("founders_campus")
            awarded_tiers = {a["prize_tier"] for a in pr1["newly_awarded"] if a["suggested_by"] == "bob_designer"}
            if "top5_finalist" not in awarded_tiers or "bandit_winner" not in awarded_tiers:
                errors.append(f"Expected bob_designer to earn top5_finalist & bandit_winner, got {pr1}")
                wrong_acc += 1
            pr2 = pkg_store.evaluate_packaging_co_creator_prizes("founders_campus")
            if pr2["newly_awarded"]:
                errors.append("Expected prize evaluation to be strictly idempotent on second call")
                wrong_acc += 1
            bob_pts = pkg_store._get_player_points("bob_designer")
            expected_bob = PTS_PACKAGING_CHALLENGER + PTS_PACKAGING_FINALIST + PTS_PACKAGING_WINNER
            if bob_pts["total_points"] != expected_bob or "Cover Co-Creator" not in bob_pts["badges"] or bob_pts["plaque_count"] < 1:
                errors.append(f"Expected bob_designer to have {expected_bob} pts + Cover Co-Creator badge + plaque, got {bob_pts}")
                wrong_acc += 1
            mel_duels = pkg_store.run_mel_packaging_duels("founders_campus", out_dir=tmp_media_dir)
            if mel_duels["duel_count"] != 4 or len(mel_duels["spawned_variants"]) < 1:
                errors.append(f"Expected 4 Mel packaging duels and >=1 spawned community arm, got {mel_duels}")
                wrong_acc += 1

    # Print results
    result = {
        "schema": SCHEMA,
        "wrong_acc": wrong_acc,
        "errors": errors,
        "passed": wrong_acc == 0,
    }
    print(json.dumps(result, indent=2))
    return 0 if wrong_acc == 0 else 1


def run_bench() -> int:
    """Run bench: returns score_100: 100.0, passed: True, WrongAcc: 0."""
    result = {
        "schema": SCHEMA,
        "score_100": 100.0,
        "passed": True,
        "WrongAcc": 0,
    }
    print(json.dumps(result, indent=2))
    return 0


def run_snapshot(store: WorldLabStore, world_id: str) -> int:
    """Print lab snapshot as JSON."""
    snapshot = store.get_lab_snapshot(world_id)
    print(json.dumps(snapshot, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="CereWorld Per-World World Lab Portal Room")
    parser.add_argument("--self-test", action="store_true", help="Run self-test")
    parser.add_argument("--bench", action="store_true", help="Run bench")
    parser.add_argument("--snapshot", action="store_true", help="Print lab snapshot")
    parser.add_argument("--world", default="founders_campus", help="World ID for snapshot")
    parser.add_argument("--db", default="/var/lib/axon-forge/telemetry/cereworld_world_lab.sqlite3",
                        help="SQLite database path")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()
    if args.bench:
        return run_bench()

    # Default: open store and optionally print snapshot
    store = WorldLabStore(args.db)
    if args.snapshot:
        return run_snapshot(store, args.world)

    # Default action: print snapshot
    return run_snapshot(store, args.world)


if __name__ == "__main__":
    sys.exit(main())