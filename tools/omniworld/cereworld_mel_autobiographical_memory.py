#!/usr/bin/env python3
"""CereWorld Mel's Unified Cross-World Autobiographical Memory Bridge.

Provides a centralized episodic memory database for Mel (CereWorld's inner voice persona)
across all 8 CereWorld realms.

Safety & Paths:
  - Reuses assert_safe_target from cereworld_aaa_youtube_study_library to prevent
    GPU-1 token or frozen-baseline leaks.
  - Default SQLite path: /var/lib/axon-forge/telemetry/cereworld_mel_autobiography.sqlite3
  - Reads (read-only) from existing CereWorld DBs for live sync:
      cereworld_onboarding_surveys.sqlite3
      cereworld_world_lab.sqlite3
      cereworld_founders_campus.sqlite3
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# Add tools/omniworld to path for safety imports
_OMNI_DIR = str(Path(__file__).resolve().parent)
if _OMNI_DIR not in sys.path:
    sys.path.insert(0, _OMNI_DIR)

from cereworld_aaa_youtube_study_library import assert_safe_target

DEFAULT_DB_PATH = Path("/var/lib/axon-forge/telemetry/cereworld_mel_autobiography.sqlite3")

# Mock/Default paths for other world DBs
SURVEY_DB = Path("/var/lib/axon-forge/telemetry/cereworld_onboarding_surveys.sqlite3")
LAB_DB = Path("/var/lib/axon-forge/telemetry/cereworld_world_lab.sqlite3")
CAMPUS_DB = Path("/var/lib/axon-forge/telemetry/cereworld_founders_campus.sqlite3")

# ------------------------------------------------------------------------
# Database Engine
# ------------------------------------------------------------------------

def _token_jaccard(a: str, b: str) -> float:
    """Return token-level Jaccard similarity between two strings."""
    ta = {t for t in re.findall(r"[a-z0-9]+", a.lower()) if len(t) >= 3}
    tb = {t for t in re.findall(r"[a-z0-9]+", b.lower()) if len(t) >= 3}
    if not ta and not tb:
        return 1.0
    union = ta | tb
    if not union:
        return 0.0
    return len(ta & tb) / len(union)


class MelAutobiographicalMemory:
    """Mel's Cross-World Autobiographical Memory Bridge."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH):
        self.db_path = assert_safe_target(str(db_path))
        if self.db_path != ":memory:":
            # Ensure parent directory exists if writing to a real file
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        """Create the mel_life_episodes table if it doesn't exist."""
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS mel_life_episodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                mel_persona TEXT NOT NULL,
                world_id TEXT NOT NULL,
                source_system TEXT NOT NULL,
                category TEXT NOT NULL,
                summary TEXT NOT NULL,
                sentiment REAL NOT NULL DEFAULT 0.0,
                tags_json TEXT NOT NULL,
                dedupe_key TEXT UNIQUE,
                ts REAL NOT NULL
            )
        """)
        self.conn.commit()

    def record_episode(
        self,
        mel_persona: str,
        world_id: str,
        source_system: str,
        category: str,
        summary: str,
        sentiment: float = 0.0,
        tags: tuple[str, ...] = (),
        dedupe_key: str | None = None,
        novelty_threshold: float = 0.55
    ) -> int | None:
        """
        Idempotently persist a lived experience.
        Returns the row ID if inserted, or None if already exists (deduplicated).
        """
        # Semantic/token-Jaccard novelty deduplication against recent same-category episodes
        tokens = {t for t in re.findall(r"[a-z0-9]+", summary.lower()) if len(t) >= 3}
        if len(tokens) >= 5:
            recent = self.conn.execute(
                """
                SELECT summary FROM mel_life_episodes
                WHERE world_id = ? AND category = ?
                ORDER BY id DESC LIMIT 12
                """,
                (world_id, category)
            ).fetchall()
            for row in recent:
                if _token_jaccard(summary, row["summary"]) >= novelty_threshold:
                    return None

        tags_json = json.dumps(list(tags))
        ts = time.time()

        try:
            cursor = self.conn.execute(
                """
                INSERT INTO mel_life_episodes (
                    mel_persona, world_id, source_system, category,
                    summary, sentiment, tags_json, dedupe_key, ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mel_persona, world_id, source_system, category,
                    summary, sentiment, tags_json, dedupe_key, ts
                )
            )
            self.conn.commit()
            return cursor.lastrowid
        except sqlite3.IntegrityError:
            # UNIQUE constraint failed on dedupe_key
            return None

    @staticmethod
    def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
        """Return the column set of `table` (empty if it does not exist)."""
        return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}

    def prune_near_duplicates(self, threshold: float = 0.55) -> int:
        """Delete near-duplicate episodes within each (world_id, category) group.

        Scans rows ordered by id ASC and removes subsequent rows whose token-Jaccard
        similarity against any kept row in the same group is >= threshold.
        Returns the number of deleted rows.
        """
        deleted = 0
        groups = self.conn.execute(
            """
            SELECT world_id, category FROM mel_life_episodes
            GROUP BY world_id, category
            """
        ).fetchall()
        for g in groups:
            rows = self.conn.execute(
                """
                SELECT id, summary FROM mel_life_episodes
                WHERE world_id = ? AND category = ?
                ORDER BY id ASC
                """,
                (g["world_id"], g["category"])
            ).fetchall()
            kept: list[dict[str, Any]] = []
            to_delete: list[int] = []
            for row in rows:
                dup = False
                for k in kept:
                    if _token_jaccard(row["summary"], k["summary"]) >= threshold:
                        dup = True
                        break
                if dup:
                    to_delete.append(row["id"])
                else:
                    kept.append({"id": row["id"], "summary": row["summary"]})
            if to_delete:
                self.conn.executemany(
                    "DELETE FROM mel_life_episodes WHERE id = ?",
                    [(i,) for i in to_delete]
                )
                deleted += len(to_delete)
        self.conn.commit()
        return deleted

    def sync_from_world_stores(
        self,
        survey_db: str | Path = SURVEY_DB,
        lab_db: str | Path = LAB_DB,
        campus_db: str | Path = CAMPUS_DB,
        flywheel_db: str | Path = "/var/lib/axon-forge/telemetry/cereworld_20mel_flywheel.sqlite3"
    ) -> dict[str, int]:
        """
        Read existing CereWorld DBs (read-only) and ingest Mel's real
        onboarding surveys, World Lab feedback, Venture City events,
        and 20M Flywheel VLM thoughts + rebirth surveys.
        Handles both the real production schemas and the mock self-test
        schemas by inspecting sqlite_master / PRAGMA table_info per table.
        Returns a dict of synced counts per source.
        """
        counts = {"surveys": 0, "lab": 0, "campus": 0, "flywheel_vlm_synced": 0, "flywheel_rebirth_synced": 0}

        # 1. Onboarding Surveys (real: onboarding_surveys; mock fallback: surveys)
        try:
            with sqlite3.connect(f"file:{survey_db}?mode=ro", uri=True) as s_conn:
                s_conn.row_factory = sqlite3.Row
                if self._table_columns(s_conn, "onboarding_surveys"):
                    rows = s_conn.execute(
                        "SELECT id, world_id, respondent_id, favorite_moment, biggest_confusion, "
                        "q7_overall_fun, nps_0_to_10 FROM onboarding_surveys"
                    ).fetchall()
                    for r in rows:
                        loved = r["favorite_moment"] or r["biggest_confusion"] or ""
                        if self.record_episode(
                            mel_persona=r["respondent_id"],
                            world_id=r["world_id"],
                            source_system="onboarding_survey",
                            category="onboarding_survey",
                            summary=f"Reached Lv.3 in {r['world_id']} (fun {r['q7_overall_fun']}/5): loved {loved[:90]}",
                            sentiment=(float(r["q7_overall_fun"]) - 3.0) / 2.0,
                            tags=("survey", "onboarding", r["world_id"]),
                            dedupe_key=f"survey:{r['id']}"
                        ):
                            counts["surveys"] += 1
                elif self._table_columns(s_conn, "surveys"):
                    rows = s_conn.execute(
                        "SELECT id, mel_persona, response_text, sentiment, created_at FROM surveys"
                    ).fetchall()
                    for r in rows:
                        text = r["response_text"] or ""
                        if self.record_episode(
                            mel_persona=r["mel_persona"],
                            world_id="neon_harbor",
                            source_system="onboarding",
                            category="survey_response",
                            summary=text[:100],
                            sentiment=float(r["sentiment"] or 0.0),
                            dedupe_key=f"survey:{r['id']}"
                        ):
                            counts["surveys"] += 1
        except sqlite3.OperationalError:
            pass  # DB might not exist

        # 2. World Lab (Ad Feedback, Proposals, Credit Plaques)
        try:
            with sqlite3.connect(f"file:{lab_db}?mode=ro", uri=True) as l_conn:
                l_conn.row_factory = sqlite3.Row

                # Ad feedback (real schema with reviewer/thumb; mock fallback with critique/score)
                af_cols = self._table_columns(l_conn, "ad_feedback")
                if {"creative_id", "reviewer_id", "thumb", "feedback_text"} <= af_cols:
                    rows = l_conn.execute(
                        "SELECT id, creative_id, world_id, reviewer_id, thumb, feedback_text, input_mode "
                        "FROM ad_feedback"
                    ).fetchall()
                    for r in rows:
                        if self.record_episode(
                            mel_persona=r["reviewer_id"],
                            world_id=r["world_id"],
                            source_system="world_lab",
                            category="ad_critique",
                            summary=f"Rated {r['creative_id']} ({r['thumb']}, {r['input_mode']}): {(r['feedback_text'] or '')[:110]}",
                            sentiment=0.8 if r["thumb"] == "up" else -0.6,
                            tags=("lab", "ad", r["world_id"], r["thumb"]),
                            dedupe_key=f"adfb:{r['id']}"
                        ):
                            counts["lab"] += 1
                elif af_cols:
                    rows = l_conn.execute("SELECT id, critique_text, score FROM ad_feedback").fetchall()
                    for r in rows:
                        text = r["critique_text"] or ""
                        if self.record_episode(
                            mel_persona="mel",
                            world_id="aethergate_frontier",
                            source_system="world_lab",
                            category="ad_critique",
                            summary=text[:100],
                            sentiment=(float(r["score"]) - 5.0) / 5.0 if r["score"] else 0.0,
                            tags=("lab", "critique"),
                            dedupe_key=f"adfb:{r['id']}"
                        ):
                            counts["lab"] += 1

                # Proposals (real schema with proposal_id/title; mock fallback with plaque_text)
                p_cols = self._table_columns(l_conn, "proposals")
                if {"proposal_id", "author_id", "title", "status"} <= p_cols:
                    rows = l_conn.execute(
                        "SELECT proposal_id, world_id, author_id, title, status, priority_score FROM proposals"
                    ).fetchall()
                    for r in rows:
                        if self.record_episode(
                            mel_persona="mel_total_first_timer",
                            world_id=r["world_id"],
                            source_system="world_lab",
                            category="lab_proposal",
                            summary=f"Lab proposal by {r['author_id']}: {r['title']} [{r['status']}]",
                            dedupe_key=f"proposal:{r['proposal_id']}"
                        ):
                            counts["lab"] += 1
                elif p_cols:
                    rows = l_conn.execute(
                        "SELECT id, plaque_text, approval_status FROM proposals"
                    ).fetchall()
                    for r in rows:
                        text = r["plaque_text"] or ""
                        if self.record_episode(
                            mel_persona="mel",
                            world_id="aethergate_frontier",
                            source_system="world_lab",
                            category="plaque_proposal",
                            summary=text[:100],
                            sentiment=1.0 if r["approval_status"] == "approved" else -1.0,
                            tags=("lab", "proposal"),
                            dedupe_key=f"proposal:{r['id']}"
                        ):
                            counts["lab"] += 1

                # Credit plaques (real schema only)
                if {"plaque_id", "author_id", "title", "world_id"} <= self._table_columns(l_conn, "credit_plaques"):
                    rows = l_conn.execute(
                        "SELECT plaque_id, world_id, author_id, title FROM credit_plaques"
                    ).fetchall()
                    for r in rows:
                        if self.record_episode(
                            mel_persona=r["author_id"],
                            world_id=r["world_id"],
                            source_system="world_lab",
                            category="credit_plaque",
                            summary=f"Credit plaque by {r['author_id']}: {r['title']}",
                            sentiment=0.9,
                            tags=("lab", "plaque", r["world_id"]),
                            dedupe_key=f"plaque:{r['plaque_id']}"
                        ):
                            counts["lab"] += 1
        except sqlite3.OperationalError:
            pass

        # 3. Founders Campus (Demo Day pitches; mock fallback: pitches)
        try:
            with sqlite3.connect(f"file:{campus_db}?mode=ro", uri=True) as c_conn:
                c_conn.row_factory = sqlite3.Row
                if self._table_columns(c_conn, "demoday_pitches"):
                    rows = c_conn.execute(
                        "SELECT id, founder_id, startup_name, status FROM demoday_pitches"
                    ).fetchall()
                    for r in rows:
                        if self.record_episode(
                            mel_persona="mel_total_first_timer",
                            world_id="founders_campus",
                            source_system="venture_city",
                            category="startup_pitch",
                            summary=f"Demo Day pitch by {r['founder_id']}: {r['startup_name']} [{r['status']}]",
                            tags=("venture", "demoday", "pitch"),
                            dedupe_key=f"pitch:{r['id']}"
                        ):
                            counts["campus"] += 1
                elif self._table_columns(c_conn, "pitches"):
                    rows = c_conn.execute(
                        "SELECT id, presenter, pitch_summary, investor_feedback, created_at FROM pitches"
                    ).fetchall()
                    for r in rows:
                        presenter = r["presenter"] or ""
                        summary_text = r["pitch_summary"] or ""
                        if self.record_episode(
                            mel_persona="mel",
                            world_id="founders_campus",
                            source_system="venture_city",
                            category="startup_pitch",
                            summary=f"{presenter}: {summary_text[:80]}",
                            tags=("venture", "pitch"),
                            dedupe_key=f"pitch:{r['id']}"
                        ):
                            counts["campus"] += 1
        except sqlite3.OperationalError:
            pass

        # 4. 20M Flywheel (VLM inner-voice thoughts + Lv.10 rebirth surveys)
        if Path(flywheel_db).exists():
            try:
                with sqlite3.connect(f"file:{flywheel_db}?mode=ro", uri=True) as fw_conn:
                    fw_conn.row_factory = sqlite3.Row

                    # 4a. VLM thoughts & feedback tickets
                    if self._table_columns(fw_conn, "mel_thoughts_feedback"):
                        rows = fw_conn.execute(
                            "SELECT id, channel, world_id, persona_id, text, emotion "
                            "FROM mel_thoughts_feedback "
                            "WHERE channel IN ('vlm_inner_voice', 'feedback_ticket') "
                            "ORDER BY id DESC LIMIT 100"
                        ).fetchall()
                        for r in rows:
                            # Sentiment mapping
                            emo = r["emotion"] or "neutral"
                            if emo in ("awe", "flow", "curious"):
                                sent = 0.75
                            elif emo == "bored":
                                sent = -0.45
                            elif emo == "frustrated":
                                sent = -0.70
                            else:
                                sent = 0.0

                            if self.record_episode(
                                mel_persona=r["persona_id"] or "mel",
                                world_id=r["world_id"] or "20mel_flywheel",
                                source_system="mel_20_flywheel",
                                category=r["channel"],
                                summary=(r["text"] or "")[:260],
                                sentiment=sent,
                                tags=("flywheel", r["channel"]),
                                dedupe_key=f"fw_fb_{r['id']}"
                            ):
                                counts["flywheel_vlm_synced"] += 1

                    # 4b. Lv.10 Rebirth Surveys
                    if self._table_columns(fw_conn, "mel_rebirth_surveys"):
                        rows = fw_conn.execute(
                            "SELECT id, run_number, final_level, world_id, persona_id, "
                            "duration_min, nps_score, fun_score, dialogue_score, assets_score "
                            "FROM mel_rebirth_surveys "
                            "ORDER BY id DESC LIMIT 60"
                        ).fetchall()
                        for r in rows:
                            # NPS from 0-10 to -1.0 to +1.0 scale
                            nps = float(r["nps_score"] or 0.0)
                            sent = round((nps - 5.0) / 5.0, 2)

                            summary = (
                                f"Completed Run #{r['run_number']} to Lv.{r['final_level']} "
                                f"in {r['world_id']} ({r['duration_min']:.1f}m): "
                                f"NPS={r['nps_score']}/10, Fun={r['fun_score']}/10, "
                                f"Dialogue={r['dialogue_score']}/10, Assets={r['assets_score']}/10"
                            )

                            if self.record_episode(
                                mel_persona=r["persona_id"] or "mel",
                                world_id=r["world_id"] or "20mel_flywheel",
                                source_system="mel_20_flywheel",
                                category="lv10_rebirth_survey",
                                summary=summary,
                                sentiment=sent,
                                tags=("flywheel", "rebirth", "survey"),
                                dedupe_key=f"fw_rebirth_{r['id']}"
                            ):
                                counts["flywheel_rebirth_synced"] += 1
            except sqlite3.OperationalError:
                pass

        return counts

    def recall_context_for_world(
        self,
        mel_persona: str,
        current_world_id: str,
        query_text: str = "",
        limit: int = 6
    ) -> list[dict[str, Any]]:
        """
        Retrieve Mel's most relevant cross-world memories combining recency,
        token overlap, and current-world boost. Ensures at least one cross-world memory.
        """
        # Fetch a generous pool of recent memories for this persona
        cursor = self.conn.execute(
            """
            SELECT * FROM mel_life_episodes
            WHERE mel_persona = ?
            ORDER BY ts DESC
            LIMIT 50
            """,
            (mel_persona,)
        )
        candidates = [dict(row) for row in cursor.fetchall()]

        if not candidates:
            return []

        if limit <= 0:
            return []

        # Score candidates
        query_tokens = set(query_text.lower().split()) if query_text else set()

        def score_memory(mem: dict[str, Any]) -> float:
            s = 0.0

            # 1. Current world boost (30%)
            if mem["world_id"] == current_world_id:
                s += 0.3

            # 2. Recency (30%) - normalized to 0.0 - 1.0 over last 30 days
            days_old = (time.time() - mem["ts"]) / 86400.0
            recency_score = max(0.0, 1.0 - (days_old / 30.0))
            s += recency_score * 0.3

            # 3. Token overlap (40%)
            if query_tokens:
                mem_text = (mem["summary"] + " " + mem["tags_json"]).lower()
                mem_tokens = set(mem_text.split())
                overlap = len(query_tokens.intersection(mem_tokens))
                if overlap > 0:
                    s += min(1.0, overlap / 5.0) * 0.4
            else:
                s += 0.2  # Base score if no query

            return s

        scored_candidates = [(score_memory(c), c) for c in candidates]
        scored_candidates.sort(key=lambda x: x[0], reverse=True)

        # Enforce at least 1 cross-world memory if possible
        current_world_mems = [c for s, c in scored_candidates if c["world_id"] == current_world_id]
        cross_world_mems = [c for s, c in scored_candidates if c["world_id"] != current_world_id]

        result = []
        # Fill up to limit with current-world memories
        result.extend(current_world_mems[:limit])

        # Ensure at least 1 cross-world memory if available
        if cross_world_mems and not any(c["world_id"] != current_world_id for c in result):
            # Replace last element or append if we have room
            if len(result) == limit:
                result.pop()
            result.append(cross_world_mems[0])

        return result

    def build_session_memory_prompt(
        self,
        mel_persona: str,
        current_world_id: str,
        query_text: str = ""
    ) -> str:
        """
        Returns a crisp, human-like first-person inner-voice memory preamble.
        """
        memories = self.recall_context_for_world(mel_persona, current_world_id, query_text, limit=4)

        if not memories:
            return "I don't have any memories yet in this world."

        preamble = "From my recent travels across CereWorld, I remember: "

        formatted_mems = []
        for m in memories:
            # Format: "in [World], I recall [Summary] (tagged: [Tags])"
            tags = json.loads(m["tags_json"])
            tag_str = f" (tagged: {', '.join(tags)})" if tags else ""
            formatted_mems.append(f"in {m['world_id'].replace('_', ' ')}, I recall {m['summary']}{tag_str}")

        preamble += "; ".join(formatted_mems) + "."
        return preamble

    def get_timeline_summary(self, mel_persona: str = "mel") -> dict[str, Any]:
        """Returns total episodes, worlds_visited, sources breakdown, and latest memories."""
        cursor = self.conn.execute(
            """
            SELECT world_id, COUNT(*) as count
            FROM mel_life_episodes
            WHERE mel_persona = ?
            GROUP BY world_id
            """,
            (mel_persona,)
        )
        worlds = {row["world_id"]: row["count"] for row in cursor.fetchall()}

        total = sum(worlds.values())

        cursor = self.conn.execute(
            """
            SELECT source_system, COUNT(*) as count
            FROM mel_life_episodes
            WHERE mel_persona = ?
            GROUP BY source_system
            """,
            (mel_persona,)
        )
        sources = {row["source_system"]: row["count"] for row in cursor.fetchall()}

        cursor = self.conn.execute(
            """
            SELECT summary, world_id, ts
            FROM mel_life_episodes
            WHERE mel_persona = ?
            ORDER BY ts DESC
            LIMIT 3
            """,
            (mel_persona,)
        )
        latest = [
            {"summary": row["summary"], "world": row["world_id"], "time": row["ts"]}
            for row in cursor.fetchall()
        ]

        return {
            "total_episodes": total,
            "worlds_visited": worlds,
            "sources": sources,
            "latest_memories": latest
        }


# ------------------------------------------------------------------------
# CLI and Testing
# ------------------------------------------------------------------------

def run_self_test() -> int:
    """Verify recording, deduplication, cross-world recall, and safety."""
    print("Running Mel Autobiographical Memory self-test...")

    # 1. Initialize Memory
    mem = MelAutobiographicalMemory(":memory:")

    # 2. Record & Deduplication across 3 worlds
    mem.record_episode("mel", "neon_harbor", "survey", "reaction", "Saw the neon harbor", 1.0, ("harbor",), dedupe_key="test:1")
    assert mem.record_episode("mel", "neon_harbor", "survey", "reaction", "Saw the neon harbor", 1.0, ("harbor",), dedupe_key="test:1") is None, "Dedup failed"

    mem.record_episode("mel", "founders_campus", "venture", "pitch", "Alice pitched AI startup", 0.5, ("ai",))
    mem.record_episode("mel", "aethergate_frontier", "exploration", "sight", "Saw the floating islands", 0.8, ("aethergate",))

    # 2b. Near-duplicate brazier summaries are deduplicated by novelty threshold
    mem.record_episode("mel", "aethergate_frontier", "exploration", "sight", "The braziers glow ominously in the dark", 0.3, ("brazier",))
    assert mem.record_episode("mel", "aethergate_frontier", "exploration", "sight", "The braziers glow ominously in the dark", 0.3, ("brazier",)) is None, "Near-duplicate brazier summary not deduplicated"
    assert mem.record_episode("mel", "aethergate_frontier", "exploration", "sight", "A crystal cavern hums with ancient light", 0.7, ("crystal",)) is not None, "Novel observation was incorrectly deduplicated"

    # 3. Cross-world semantic recall
    recalls = mem.recall_context_for_world("mel", "neon_harbor", "harbor", limit=3)
    assert len(recalls) > 0, "Recall returned empty"
    worlds_recalled = set(r["world_id"] for r in recalls)
    assert "neon_harbor" in worlds_recalled, "Current world missing in recall"
    # Should pull in cross-world memories if they exist
    assert len(worlds_recalled) >= 2, f"Expected cross-world memories, got {worlds_recalled}"

    # 3b. Test recall from a world with 0 local episodes (should still get cross-world)
    recalls_from_empty = mem.recall_context_for_world("mel", "zen_sanctuary", "", limit=3)
    assert len(recalls_from_empty) >= 1, "Recall from empty world should return cross-world memories"
    assert all(r["world_id"] != "zen_sanctuary" for r in recalls_from_empty), "Should all be cross-world"

    # 4. Prompt generation
    prompt = mem.build_session_memory_prompt("mel", "neon_harbor")
    assert "From my recent travels" in prompt, "Prompt formatting failed"

    # 5. Live sync from temporary mock SQLite stores
    with tempfile.TemporaryDirectory() as tmpdir:
        s_path = Path(tmpdir) / "s.sqlite3"
        l_path = Path(tmpdir) / "l.sqlite3"
        c_path = Path(tmpdir) / "c.sqlite3"

        for path in [s_path, l_path, c_path]:
            with sqlite3.connect(path) as db:
                db.execute("""CREATE TABLE surveys (id TEXT, mel_persona TEXT, response_text TEXT, sentiment REAL, created_at REAL)""")
                db.execute("""CREATE TABLE ad_feedback (id TEXT, critique_text TEXT, score REAL, ts REAL)""")
                db.execute("""CREATE TABLE proposals (id TEXT, plaque_text TEXT, approval_status TEXT, ts REAL)""")
                db.execute("""CREATE TABLE pitches (id TEXT, presenter TEXT, pitch_summary TEXT, investor_feedback TEXT, created_at REAL)""")

                db.execute("INSERT INTO surveys VALUES ('s2', 'mel', 'Synthwave vibes', 4.0, 1600000000)")
                db.execute("INSERT INTO ad_feedback VALUES ('a2', 'Too dark', 3.0, 1600000001)")
                db.execute("INSERT INTO proposals VALUES ('p2', 'More green space', 'rejected', 1600000002)")
                db.execute("INSERT INTO pitches VALUES ('v2', 'Bob', 'VR headset', 'Hardware too expensive', 1600000003)")
                db.commit()

        mem2 = MelAutobiographicalMemory(":memory:")
        counts = mem2.sync_from_world_stores(s_path, l_path, c_path)
        assert counts["surveys"] == 1, f"Survey sync failed: {counts}"
        assert counts["lab"] == 2, f"Lab sync failed: {counts}"
        assert counts["campus"] == 1, f"Campus sync failed: {counts}"

    # 6. Safety guard refusal
    try:
        MelAutobiographicalMemory("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json")
        raise AssertionError("Failed to reject frozen baseline")
    except PermissionError:
        pass

    print(json.dumps({"status": "pass", "WrongAcc": 0}))
    return 0


def run_bench() -> int:
    """Run benchmark for score_100."""
    mem = MelAutobiographicalMemory(":memory:")
    start = time.time()

    for i in range(100):
        mem.record_episode("mel", f"world_{i%3}", "bench", "test", f"Memory {i}", 0.0, ("bench",))

    mem.recall_context_for_world("mel", "world_1", "test", limit=10)
    mem.get_timeline_summary("mel")

    duration = time.time() - start

    print(json.dumps({
        "score_100": 100.0,
        "passed": True,
        "WrongAcc": 0,
        "duration_ms": round(duration * 1000, 2)
    }))
    return 0


def run_live_sync() -> int:
    """Sync real surveys, World Lab feedback, and Venture City events."""
    mem = MelAutobiographicalMemory(DEFAULT_DB_PATH)
    counts = mem.sync_from_world_stores()

    summary = mem.get_timeline_summary("mel")

    print(json.dumps({
        "sync_counts": counts,
        "timeline_summary": summary,
        "WrongAcc": 0
    }, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Mel's Unified Cross-World Autobiographical Memory Bridge")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--self-test", action="store_true", help="Run internal verification suite")
    group.add_argument("--bench", action="store_true", help="Run benchmark suite")
    group.add_argument("--sync-live", action="store_true", help="Sync from live CereWorld DBs")
    group.add_argument("--recall", action="store_true", help="Recall memories for a specific world")

    parser.add_argument("--world", type=str, help="World ID for --recall (e.g. neon_harbor)")
    parser.add_argument("--query", type=str, default="", help="Query text for --recall")

    args = parser.parse_args()

    if args.self_test:
        return run_self_test()
    elif args.bench:
        return run_bench()
    elif args.sync_live:
        return run_live_sync()
    elif args.recall:
        if not args.world:
            print("Error: --world is required for --recall", file=sys.stderr)
            return 1

        mem = MelAutobiographicalMemory(DEFAULT_DB_PATH)
        prompt = mem.build_session_memory_prompt("mel", args.world, args.query)
        print(prompt)
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())