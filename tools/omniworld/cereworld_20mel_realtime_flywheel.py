#!/usr/bin/env python3
"""Continuous 1x-Real-Time 20-Mel Multi-World Playtest flywheel.

- 20 distinct human-type Mel personas balanced across all 8 CereWorlds.
- Strict 1x real-time progression (NO time-skips or sped-up XP):
  Lv.3 onboarding in 10-15 real minutes, Lv.10 mid-game in 45-60 real
  minutes, Lv.15 mastery around 90 minutes, Lv.20 endgame cap around
  130-150 minutes at ~20-25 XP/min.
- Lv.20 -> Lv.0 rebirth flywheel: exit survey, run_number++, clean reset,
  world rotation across ALL_8_WORLDS.
- Every-10-minute Flight Recorder -> Multimodal Council Digest.
- SQLite state store validated with assert_safe_target; ':memory:' for tests.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sqlite3
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cereworld_aaa_youtube_study_library import assert_safe_target  # noqa: E402

# ── Optional dependencies with graceful fallbacks ────────────────────────────
try:
    from cereworld_mel_innervoice_playtester import (  # noqa: E402
        HumanMindState,
        Persona,
        dominant_emotion,
        update_mind_state,
    )
    MEL_ENGINE_OK = True
except Exception:  # pragma: no cover - fallback only
    MEL_ENGINE_OK = False

    @dataclass
    class HumanMindState:  # type: ignore[no-redef]
        curiosity_awe: float = 0.5
        frustration_friction: float = 0.2
        boredom_fatigue: float = 0.2
        flow_tension: float = 0.5
        narrative_pull: float = 0.5
        recent_thoughts: List[str] = field(default_factory=list)

    @dataclass
    class Persona:  # type: ignore[no-redef]
        id: str
        curiosity_sensitivity: float
        frustration_tolerance: float
        boredom_tolerance: float
        flow_sensitivity: float
        narrative_sensitivity: float
        intent: str
        input_plan: Tuple[str, ...] = ()

    def dominant_emotion(mind: HumanMindState) -> str:
        return "neutral"

    def update_mind_state(mind: HumanMindState, delta: Dict[str, Any], persona: Persona) -> Dict[str, Any]:
        return {"dominant_emotion": "neutral", "thought": "", "trigger_feedback": False, "reason": "", "severity": 0.0}

try:
    from cereworld_mel_innervoice_playtester import harvest_mel_playtest_rlvr  # noqa: E402
except Exception:  # pragma: no cover
    def harvest_mel_playtest_rlvr(report: Dict[str, Any]) -> Dict[str, Any]:
        return {"ok": False, "skipped": "harvest_mel_playtest_rlvr unavailable"}

try:
    from cereworld_spatial_analytics_engine import SpatialAnalyticsStore  # noqa: E402
    SPATIAL_OK = True
except Exception:  # pragma: no cover
    SPATIAL_OK = False
    SpatialAnalyticsStore = None  # type: ignore[assignment,misc]

try:
    from cereworld_council_trainloop_harvester import harvest_all  # noqa: E402
    TRAINLOOP_OK = True
except Exception:  # pragma: no cover
    TRAINLOOP_OK = False
    def harvest_all(**kwargs: Any) -> Dict[str, Any]:
        return {"ok": False, "skipped": "trainloop harvester unavailable"}

try:
    from cereworld_mel_sensory_cortex import (  # noqa: E402
        MelToMGutCheck,
        recall_mel_world_memories,
        sense_world_audio,
    )
    SENSORY_CORTEX_OK = True
except Exception:  # pragma: no cover
    SENSORY_CORTEX_OK = False
    MelToMGutCheck = None  # type: ignore[assignment,misc]
    def recall_mel_world_memories(world_id: str, mel_persona: str = "mel", limit: int = 3) -> List[str]:
        return []
    def sense_world_audio(world_id: str, audio_path: Optional[Path] = None, transcribe_speech: bool = False, router_url: str = "http://127.0.0.1:18496") -> Dict[str, Any]:
        return {"ok": False, "audio_sense": {}}

try:
    from cereworld_mel_autobiographical_memory import MelAutobiographicalMemory  # noqa: E402
    AUTOBIO_OK = True
except Exception:  # pragma: no cover
    AUTOBIO_OK = False
    MelAutobiographicalMemory = None  # type: ignore[assignment,misc]

# ── Constants ────────────────────────────────────────────────────────────────
SCHEMA = "cereworld.mel_20_realtime_flywheel.v1"
DEFAULT_ROUTER_URL = "http://127.0.0.1:18496"
DEFAULT_PIXEL_JUDGE_URL = "http://127.0.0.1:18501"
DEFAULT_DB_PATH = "/var/lib/axon-forge/telemetry/cereworld_20mel_flywheel.sqlite3"
DEFAULT_ANALYTICS_DIR = "/var/lib/axon-forge/analytics/mel_20_flywheel"
DIGEST_INTERVAL_S = 600.0
TICK_S = 15.0
MAX_DT_S = 30.0  # cap wall-clock deltas cleanly to real elapsed seconds

ALL_8_WORLDS: Tuple[str, ...] = (
    "aethergate_frontier",
    "neon_harbor",
    "sunset_speedway",
    "zen_sanctuary",
    "sunken_catacombs",
    "taste_arena",
    "founders_campus",
    "chat_sandbox",
)

# XP table calibrated for strict 1x real-time play (~20-25 XP/min earned from
# genuine actions). Cumulative XP to *reach* each level:
#   Lv.3 ~ 260 XP (~10-15 min), Lv.10 ~ 1120 XP (~45-60 min),
#   Lv.15 ~ 2020 XP (~90 min), Lv.20 ~ 3160 XP (~130-150 min).
LV_XP_THRESHOLDS: Tuple[int, ...] = (
    0,     # Lv.0
    35,    # Lv.1  ~2 min
    95,    # Lv.2  ~5 min
    260,   # Lv.3  ~10-15 min
    420,   # Lv.4  ~18-21 min
    570,   # Lv.5  ~25-28 min
    720,   # Lv.6  ~31-36 min
    860,   # Lv.7  ~38-43 min
    990,   # Lv.8  ~43-48 min
    1060,  # Lv.9  ~45-50 min
    1120,  # Lv.10 ~45-60 min
    1280,  # Lv.11 ~58 min
    1450,  # Lv.12 ~66 min
    1630,  # Lv.13 ~74 min
    1820,  # Lv.14 ~83 min
    2020,  # Lv.15 ~92 min
    2230,  # Lv.16 ~101 min
    2450,  # Lv.17 ~111 min
    2680,  # Lv.18 ~122 min
    2920,  # Lv.19 ~133 min
    3160,  # Lv.20 ~143.6 min
)
MAX_LEVEL = len(LV_XP_THRESHOLDS) - 1

WORLD_PROBE_CACHE_S = 300.0
ARRIVAL_JPEG_MIN_BYTES = 20 * 1024
COUNCIL_JUDGE_TIMEOUT_S = 60.0
WAVE3_AUDIT_DIR = Path("/var/lib/axon-forge/gauntlet/wave3_final_visual_audit")
DIGEST_TILE_SIZE = 320
FULLRES_W, FULLRES_H = 1280, 720
FULLRES_JUDGE_TIMEOUT_S = 20.0
FRONTIER_ESCALATION_TIMEOUT_S = 30.0
FRONTIER_ESCALATION_MODEL = os.environ.get("CEREWORLD_FRONTIER_MODEL", "fusen-max").strip() or "fusen-max"
FRONTIER_JUDGE_GAP_THRESHOLD = 1.0
FRONTIER_AVG_DROP_THRESHOLD = 0.5


def _clamp_score_0_10(value: Any) -> Optional[float]:
    try:
        return round(max(0.0, min(10.0, float(value))), 3)
    except (TypeError, ValueError):
        return None


def parse_council_score_0_10(text: str) -> Optional[float]:
    """Extract score_0_10 from JSON or markdown-wrapped JSON judge text."""
    raw = str(text or "").strip()
    if not raw:
        return None

    candidates = [raw]
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        candidates.append(fence.group(1))
    obj_match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if obj_match:
        candidates.append(obj_match.group(0))

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            score = _clamp_score_0_10((parsed or {}).get("score_0_10"))
            if score is not None:
                return score
        except Exception:
            pass

    match = re.search(r"(?<![\w.])score_0_10(?:\"\s*:\s*|\s*:\s*)(-?[0-9]+(?:\.[0-9]+)?)", raw, flags=re.IGNORECASE)
    if match:
        score = _clamp_score_0_10(match.group(1))
        if score is not None:
            return score
    return None


def level_for_xp(xp: int) -> int:
    lvl = 0
    for idx, thr in enumerate(LV_XP_THRESHOLDS):
        if xp >= thr:
            lvl = idx
    return lvl


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ── MEL_20_PERSONAS ──────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Mel20Spec:
    persona_id: str
    home_world_idx: int  # index into ALL_8_WORLDS
    intent: str
    curiosity: float
    frustration_tolerance: float
    boredom_tolerance: float
    flow_sensitivity: float
    narrative_sensitivity: float


MEL_20_PERSONAS: Tuple[Mel20Spec, ...] = (
    Mel20Spec("total_beginner", 0, "Verify the first minute explains movement and goals.", 1.10, 0.25, 0.25, 0.60, 0.90),
    Mel20Spec("cozy_explorer", 3, "Roam slowly, collect ambiance, avoid pressure.", 0.95, 0.85, 0.80, 0.55, 0.70),
    Mel20Spec("combat_minmaxer", 1, "Optimize combat loops and stat efficiency.", 0.55, 0.70, 0.40, 1.35, 0.35),
    Mel20Spec("speedrunner_racer", 2, "Find the fastest viable route and break skips.", 0.70, 0.60, 0.30, 1.40, 0.25),
    Mel20Spec("social_butterfly", 6, "Talk to everyone and host meetups in the lounge.", 0.90, 0.75, 0.45, 0.80, 0.95),
    Mel20Spec("polyglot_learner", 7, "Test multilingual NPC routing and duolingo-style flows.", 1.25, 0.60, 0.60, 0.75, 0.85),
    Mel20Spec("startup_founder", 6, "Pitch ideas in World Lab and evaluate co-creation tools.", 0.85, 0.70, 0.35, 0.95, 0.60),
    Mel20Spec("world_cocreator", 0, "Build assets and publish a test world end to end.", 1.05, 0.65, 0.55, 0.90, 0.80),
    Mel20Spec("economy_trader", 4, "Arbitrage Mel-to-Mel trades and stress the market.", 0.60, 0.75, 0.40, 1.10, 0.30),
    Mel20Spec("skeptical_aaa_critic", 1, "Hunt for uncanny valley, clipping, and frame drops.", 0.75, 0.30, 0.45, 0.70, 0.75),
    Mel20Spec("lore_story_buff", 4, "Collect dialogue, quests, and environmental storytelling.", 0.95, 0.75, 0.60, 0.65, 1.40),
    Mel20Spec("accessibility_first", 3, "Verify remapping, captions, and color-blind readability.", 0.80, 0.40, 0.50, 0.65, 0.55),
    Mel20Spec("mobile_low_bandwidth", 2, "Play on a throttled connection; report load stalls.", 0.70, 0.35, 0.35, 0.70, 0.45),
    Mel20Spec("stealth_physics_tester", 5, "Probe collision, ragdolls, and hidden geometry.", 1.00, 0.55, 0.45, 1.05, 0.35),
    Mel20Spec("late_night_chill", 3, "Winding-down ambient session with lo-fi soundtrack on.", 0.85, 0.90, 0.75, 0.50, 0.75),
    Mel20Spec("completionist_collector", 5, "Track every collectible, chest, and entry in the codex.", 1.15, 0.65, 0.50, 0.85, 0.65),
    Mel20Spec("impatient_3sec_tester", 7, "Judge each world in a 3-second impression window.", 0.65, 0.15, 0.10, 0.60, 0.70),
    Mel20Spec("returning_day2_player", 0, "Recheck progress carry-over and day-2 onboarding.", 0.90, 0.60, 0.40, 0.80, 0.80),
    Mel20Spec("adversarial_redteamer", 1, "Try to break rules: grief, exploit, and prompt-inject NPCs.", 0.85, 0.50, 0.35, 1.00, 0.40),
    Mel20Spec("indie_world_creator", 6, "Ship a small jam-sized world and gather creator feedback.", 1.10, 0.60, 0.50, 0.95, 0.90),
)

assert len(MEL_20_PERSONAS) == 20
assert len({s.persona_id for s in MEL_20_PERSONAS}) == 20


def to_playtester_persona(spec: Mel20Spec) -> Persona:
    return Persona(
        spec.persona_id, spec.curiosity, spec.frustration_tolerance,
        spec.boredom_tolerance, spec.flow_sensitivity, spec.narrative_sensitivity,
        spec.intent, ("w", "e", "tab", "mouse_right"),
    )


def initial_world_index(persona_id: str) -> int:
    for spec in MEL_20_PERSONAS:
        if spec.persona_id == persona_id:
            return spec.home_world_idx
    return 0


# ── SQLite state store ───────────────────────────────────────────────────────
class FlywheelStore:
    """SQLite-backed state for sessions, feedback, trades, surveys, digests."""

    def __init__(self, db_path: str = DEFAULT_DB_PATH) -> None:
        if str(db_path) != ":memory:":
            assert_safe_target(db_path, "flywheel_db_path")
        self.db_path = str(db_path)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=15.0)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        if self.db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS mel_sessions (
                    mel_id TEXT PRIMARY KEY,
                    persona_id TEXT NOT NULL,
                    world_id TEXT NOT NULL,
                    run_number INTEGER NOT NULL DEFAULT 0,
                    level INTEGER NOT NULL DEFAULT 0,
                    xp INTEGER NOT NULL DEFAULT 0,
                    gold INTEGER NOT NULL DEFAULT 100,
                    inventory_json TEXT NOT NULL DEFAULT '[]',
                    started_at TEXT NOT NULL,
                    last_tick_at TEXT NOT NULL,
                    emotion TEXT NOT NULL DEFAULT 'neutral',
                    flow_score REAL NOT NULL DEFAULT 0.5,
                    frustration_score REAL NOT NULL DEFAULT 0.2,
                    boredom_score REAL NOT NULL DEFAULT 0.2,
                    notes_count INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS mel_thoughts_feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    mel_id TEXT NOT NULL,
                    persona_id TEXT NOT NULL,
                    world_id TEXT NOT NULL,
                    level INTEGER NOT NULL DEFAULT 0,
                    emotion TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    category TEXT NOT NULL,
                    text TEXT NOT NULL,
                    missing_content_flag INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS mel_trades (
                    trade_id TEXT PRIMARY KEY,
                    world_id TEXT NOT NULL,
                    seller_mel_id TEXT NOT NULL,
                    buyer_mel_id TEXT NOT NULL,
                    item_name TEXT NOT NULL,
                    gold_amount INTEGER NOT NULL,
                    fair_value_gold INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'settled',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS mel_rebirth_surveys (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    mel_id TEXT NOT NULL,
                    persona_id TEXT NOT NULL,
                    world_id TEXT NOT NULL,
                    run_number INTEGER NOT NULL,
                    duration_min REAL NOT NULL,
                    final_level INTEGER NOT NULL,
                    nps_score INTEGER NOT NULL,
                    onboarding_score INTEGER NOT NULL,
                    fun_score INTEGER NOT NULL,
                    dialogue_score INTEGER NOT NULL,
                    assets_score INTEGER NOT NULL,
                    missing_items_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS council_digests (
                    digest_id TEXT PRIMARY KEY,
                    cycle_num INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    worlds_covered TEXT NOT NULL,
                    p0_count INTEGER NOT NULL DEFAULT 0,
                    p1_count INTEGER NOT NULL DEFAULT 0,
                    avg_council_score REAL NOT NULL DEFAULT 0.0,
                    report_path TEXT NOT NULL
                );
                """
            )

    # -- sessions --
    def upsert_session(self, row: Dict[str, Any]) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """INSERT INTO mel_sessions (mel_id, persona_id, world_id, run_number, level, xp, gold,
                        inventory_json, started_at, last_tick_at, emotion, flow_score,
                        frustration_score, boredom_score, notes_count)
                   VALUES (:mel_id, :persona_id, :world_id, :run_number, :level, :xp, :gold,
                        :inventory_json, :started_at, :last_tick_at, :emotion, :flow_score,
                        :frustration_score, :boredom_score, :notes_count)
                   ON CONFLICT(mel_id) DO UPDATE SET
                        world_id=excluded.world_id, run_number=excluded.run_number,
                        level=excluded.level, xp=excluded.xp, gold=excluded.gold,
                        inventory_json=excluded.inventory_json, last_tick_at=excluded.last_tick_at,
                        emotion=excluded.emotion, flow_score=excluded.flow_score,
                        frustration_score=excluded.frustration_score,
                        boredom_score=excluded.boredom_score, notes_count=excluded.notes_count,
                        started_at=excluded.started_at""",
                row,
            )

    def get_sessions(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM mel_sessions ORDER BY mel_id").fetchall()
        return [dict(r) for r in rows]

    # -- feedback --
    def add_feedback(self, row: Dict[str, Any]) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """INSERT INTO mel_thoughts_feedback (mel_id, persona_id, world_id, level, emotion,
                        channel, category, text, missing_content_flag, created_at)
                   VALUES (:mel_id, :persona_id, :world_id, :level, :emotion, :channel, :category,
                        :text, :missing_content_flag, :created_at)""",
                row,
            )

    def recent_feedback(self, since_ts: float) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM mel_thoughts_feedback WHERE created_at >= ? ORDER BY id",
                (now_iso_for_ts(since_ts),),
            ).fetchall()
        return [dict(r) for r in rows]

    def received_feedback_for_missing(
        self,
        mel_id: str,
        since_ts: Optional[float] = None,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Return only rows explicitly marked as missing_content defects."""
        query = (
            "SELECT * FROM mel_thoughts_feedback "
            "WHERE mel_id = ? AND missing_content_flag = 1"
        )
        params: List[Any] = [str(mel_id)]
        if since_ts is not None:
            query += " AND created_at >= ?"
            params.append(now_iso_for_ts(float(since_ts)))
        query += " ORDER BY id"
        if limit is not None:
            query += " LIMIT ?"
            params.append(int(limit))
        with self._lock:
            rows = self._conn.execute(query, tuple(params)).fetchall()
        return [dict(r) for r in rows]

    def recent_missing_feedback(self, since_ts: float) -> List[Dict[str, Any]]:
        """Return missing_content rows inside the digest window."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM mel_thoughts_feedback "
                "WHERE missing_content_flag = 1 AND created_at >= ? ORDER BY id",
                (now_iso_for_ts(since_ts),),
            ).fetchall()
        return [dict(r) for r in rows]

    # -- trades --
    def add_trade(self, row: Dict[str, Any]) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """INSERT INTO mel_trades (trade_id, world_id, seller_mel_id, buyer_mel_id,
                        item_name, gold_amount, fair_value_gold, status, created_at)
                   VALUES (:trade_id, :world_id, :seller_mel_id, :buyer_mel_id, :item_name,
                        :gold_amount, :fair_value_gold, :status, :created_at)""",
                row,
            )

    def recent_trades(self, since_ts: float) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM mel_trades WHERE created_at >= ? ORDER BY trade_id",
                (now_iso_for_ts(since_ts),),
            ).fetchall()
        return [dict(r) for r in rows]

    # -- surveys --
    def add_rebirth_survey(self, row: Dict[str, Any]) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """INSERT INTO mel_rebirth_surveys (mel_id, persona_id, world_id, run_number,
                        duration_min, final_level, nps_score, onboarding_score, fun_score,
                        dialogue_score, assets_score, missing_items_json, created_at)
                   VALUES (:mel_id, :persona_id, :world_id, :run_number, :duration_min,
                        :final_level, :nps_score, :onboarding_score, :fun_score, :dialogue_score,
                        :assets_score, :missing_items_json, :created_at)""",
                row,
            )

    def all_rebirth_surveys(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM mel_rebirth_surveys ORDER BY id").fetchall()
        return [dict(r) for r in rows]

    # -- digests --
    def add_digest(self, row: Dict[str, Any]) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """INSERT OR REPLACE INTO council_digests (digest_id, cycle_num, created_at,
                        worlds_covered, p0_count, p1_count, avg_council_score, report_path)
                   VALUES (:digest_id, :cycle_num, :created_at, :worlds_covered, :p0_count,
                        :p1_count, :avg_council_score, :report_path)""",
                row,
            )


# Backward-compatible alias for external callers that import this under the
# shorter "Mel20Store" name.
Mel20Store = FlywheelStore


def now_iso_for_ts(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ── Live router helpers (best-effort; never crash a tick) ────────────────────

def _http_get(url: str, timeout_s: float = 6.0) -> Tuple[int, bytes]:
    """GET a URL and return its status and raw bytes, without throwing on network failure."""
    try:
        assert_safe_target(url, "router_url")
    except Exception:
        return 0, b""
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, b""
    except Exception:
        return 0, b""


def _http_json(url: str, payload: Dict[str, Any], timeout_s: float = 6.0) -> Tuple[int, Dict[str, Any]]:
    try:
        assert_safe_target(url, "router_url")
    except Exception:
        return 0, {"ok": False, "error": "unsafe url"}
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        return exc.code, {"ok": False, "error": str(exc)[:160]}
    except Exception as exc:
        return 0, {"ok": False, "error": str(exc)[:160]}


def _http_get_json(url: str, timeout_s: float = 6.0) -> Tuple[int, Any]:
    try:
        assert_safe_target(url, "router_url")
    except Exception:
        return 0, None
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(raw) if raw.strip() else None
    except Exception:
        return 0, None


def run_threshold_auto_retrain(dry_run: bool = True) -> Dict[str, Any]:
    """Threshold-gated ToM micro-retrain via cereworld_mel_closed_loops.

    ``dry_run=True`` performs the read + gating pass and reports what WOULD run
    without touching any checkpoint (hermetic, used by ``--self-test``).
    """
    try:
        from cereworld_mel_closed_loops import retrain_human_tom_from_distill
    except Exception as exc:  # pragma: no cover - fallback only
        return {"ok": False, "skipped": True, "error": f"closed_loops unavailable: {str(exc)[:160]}"}
    try:
        result = retrain_human_tom_from_distill(dry_run=bool(dry_run))
    except Exception as exc:
        return {"ok": False, "skipped": True, "error": str(exc)[:160]}
    result = dict(result or {})
    result.setdefault("ok", True)
    result["dry_run"] = bool(dry_run)
    return result


# Per-persona live interaction routes on the :18496 router.
def live_interaction_endpoints(persona_id: str, world_id: str) -> List[str]:
    base = DEFAULT_ROUTER_URL.rstrip("/")
    eps: List[str] = []
    if world_id == "chat_sandbox":
        eps += [f"{base}/v1/cereworld/world-lab/action", f"{base}/v1/cereworld/friends-lounge/action"]
        if persona_id in ("social_butterfly", "polyglot_learner", "startup_founder", "impatient_3sec_tester", "indie_world_creator", "world_cocreator", "adversarial_redteamer"):
            eps.append(f"{base}/v1/cereworld/friends-lounge/action")
    if persona_id == "polyglot_learner":
        eps.append(f"{base}/v1/cereworld/polyglot/route")
    if persona_id in ("startup_founder", "world_cocreator", "indie_world_creator"):
        eps.append(f"{base}/v1/cereworld/world-lab/action")
    if persona_id == "social_butterfly":
        eps.append(f"{base}/v1/cereworld/friends-lounge/action")
    # dedup preserving order
    seen, out = set(), []
    for e in eps:
        if e not in seen:
            seen.add(e)
            out.append(e)
    return out


# ── FlywheelEngine ───────────────────────────────────────────────────────────
TRADE_CATALOG: Tuple[Tuple[str, int], ...] = (
    ("handwritten_note", 25), ("pixel_map_fragment", 40), ("glow_stone", 60),
    ("chiptune_disc", 80), ("loom_thread_scarf", 55), ("abyssal_lantern", 95),
    ("founder_charter_token", 120), ("polyglot_phrasebook", 70),
)

MISSING_CONTENT_HINTS: Tuple[str, ...] = (
    "the quest giver has no idle dialogue", "the shop sign is a grey placeholder",
    "no ambient NPC conversation overlaps", "the shortcut gate needs a second interact",
    "the loot chest lacks an opening animation", "the map marker disagrees with the landmark",
)


class FlywheelEngine:
    """Advances all 20 Mels concurrently at 1x real wall-clock dt.

    XP is earned only from genuine action telemetry with per-second rates that
    sum to ~20-25 XP/min.  This keeps Lv.3 onboarding in 10-15 real minutes,
    Lv.10 mid-game in 45-60 real minutes, and Lv.20 endgame around 130-150
    minutes before a clean Lv.0 rebirth.  No time-skip or XP multiplier exists.
    """

    def __init__(
        self,
        store: FlywheelStore,
        router_url: str = DEFAULT_ROUTER_URL,
        out_dir: Optional[Path] = None,
        call_live: bool = True,
        seed: int = 20260314,
    ) -> None:
        self.store = store
        self.router_url = router_url
        self.out_dir = Path(out_dir) if out_dir is not None else Path(DEFAULT_ANALYTICS_DIR)
        assert_safe_target(self.out_dir, "flywheel_out_dir")
        self.call_live = call_live
        self.rng = random.Random(seed)
        self.lock = threading.RLock()
        self.minds: Dict[str, HumanMindState] = {}
        self.world_idx: Dict[str, int] = {}
        self.run_started_at: Dict[str, float] = {}
        self._world_probe_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._last_vlm_ts: Dict[str, float] = {}
        self._last_vlm_level: Dict[str, int] = {}
        self._last_vlm_emotion: Dict[str, str] = {}
        self._last_tom_gut: Dict[str, Dict[str, Any]] = {}
        self._vlm_calls_this_tick = 0
        if SpatialAnalyticsStore is not None:
            try:
                self.spatial = SpatialAnalyticsStore(state_dir=self.out_dir / "spatial")
            except Exception:
                self.spatial = None
        else:
            self.spatial = None
        self._bootstrap_sessions()

    def _bootstrap_sessions(self) -> None:
        existing = {s["mel_id"]: s for s in self.store.get_sessions()}
        ts = now_iso()
        for spec in MEL_20_PERSONAS:
            mel_id = f"mel20_{spec.persona_id}"
            widx = spec.home_world_idx
            if mel_id in existing:
                self.minds[mel_id] = HumanMindState()
                self.world_idx[mel_id] = self._world_index_from_session(existing[mel_id])
                self.run_started_at[mel_id] = time.time()
                continue
            self.store.upsert_session({
                "mel_id": mel_id, "persona_id": spec.persona_id,
                "world_id": ALL_8_WORLDS[widx], "run_number": 0, "level": 0, "xp": 0,
                "gold": 100, "inventory_json": json.dumps(["starter_lantern"]),
                "started_at": ts, "last_tick_at": ts, "emotion": "neutral",
                "flow_score": 0.5, "frustration_score": 0.2, "boredom_score": 0.2,
                "notes_count": 0,
            })
            self.minds[mel_id] = HumanMindState()
            self.world_idx[mel_id] = widx
            self.run_started_at[mel_id] = time.time()

    @staticmethod
    def _world_index_from_session(session: Dict[str, Any]) -> int:
        try:
            return ALL_8_WORLDS.index(str(session["world_id"]))
        except ValueError:
            return 0

    # -- core 1x tick --
    def tick(self, dt_s: float) -> Dict[str, Any]:
        """Advance every Mel by dt_s of *real* elapsed time (hard-capped)."""
        dt_s = max(0.0, min(MAX_DT_S, float(dt_s)))
        ts = now_iso()
        rebirths: List[Dict[str, Any]] = []
        trades = 0
        self._vlm_calls_this_tick = 0
        with self.lock:
            sessions = {s["mel_id"]: s for s in self.store.get_sessions()}
            for mel_id, session in sessions.items():
                persona_id = str(session["persona_id"])
                world_id = str(session["world_id"])
                spec = next((p for p in MEL_20_PERSONAS if p.persona_id == persona_id), None)
                persona = to_playtester_persona(spec or MEL_20_PERSONAS[0])
                mind = self.minds.setdefault(mel_id, HumanMindState())
                delta = self._simulate_telemetry(persona, world_id, dt_s)
                upd = update_mind_state(mind, delta, persona)
                xp_delta = self._earned_xp(persona, delta, dt_s)
                xp = int(session["xp"]) + xp_delta
                level = level_for_xp(xp)
                inv = json.loads(session["inventory_json"] or "[]")
                if self.rng.random() < 0.18 * min(1.0, dt_s / TICK_S):
                    item = TRADE_CATALOG[self.rng.randrange(len(TRADE_CATALOG))][0]
                    inv.append(item)
                gold = int(session["gold"])
                notes = int(session["notes_count"]) + (1 if self.rng.random() < 0.25 else 0)
                session.update({
                    "xp": xp, "level": level, "gold": max(0, gold),
                    "inventory_json": json.dumps(inv[-24:]), "last_tick_at": ts,
                    "emotion": str(upd.get("dominant_emotion", "neutral")),
                    "flow_score": float(mind.flow_tension),
                    "frustration_score": float(mind.frustration_friction),
                    "boredom_score": float(mind.boredom_fatigue),
                    "notes_count": notes,
                })
                self.store.upsert_session(session)
                tom_gut: Dict[str, Any] = {}
                if SENSORY_CORTEX_OK and MelToMGutCheck is not None:
                    try:
                        mind_dict = mind.as_dict() if hasattr(mind, "as_dict") else {}
                        tom_gut = MelToMGutCheck(mel_id=mel_id).push_observation(delta, mind_dict)
                        self._last_tom_gut[mel_id] = tom_gut
                    except Exception:
                        tom_gut = {}
                self._record_thought_and_feedback(session, mind, upd, delta, tom_gut=tom_gut)
                if self.call_live:
                    self._live_ping(session)
                if xp >= LV_XP_THRESHOLDS[MAX_LEVEL] and level >= MAX_LEVEL:
                    rebirths.append(self._rebirth(session, persona_id))
            trades = self._execute_mel_to_mel_trades()
        return {"dt_s": dt_s, "mels_advanced": len(sessions), "rebirths": rebirths, "trades_settled": trades}

    def _simulate_telemetry(self, persona: Persona, world_id: str, dt_s: float) -> Dict[str, Any]:
        """Deterministic-ish 1x telemetry for one real-time tick window."""
        r = self.rng
        movement = max(0.0, 0.9 - persona.boredom_tolerance * 0.4 + r.uniform(-0.2, 0.2))
        stuck = 0.0 if r.random() < 0.85 - persona.frustration_tolerance * 0.3 else round(r.uniform(1.0, 3.0), 2)
        # Low boredom tolerance → novelty spikes (bored often); chill personas → occasional novelty lulls
        if persona.boredom_tolerance < 0.30:
            novelty = round(r.uniform(0.0, 0.22), 3)
        elif persona.boredom_tolerance > 0.70:
            novelty = round(r.uniform(0.0, 0.04) if r.random() < 0.25 else r.uniform(0.04, 0.18), 3)
        else:
            novelty = round(r.uniform(0.0, 0.22), 3)
        new_landmark = r.random() < 0.06
        # Low boredom tolerance → long dwell (easily bored); high → short dwell
        if persona.boredom_tolerance < 0.30:
            dwell = round(r.uniform(4.0, 14.0), 2)
        elif persona.boredom_tolerance > 0.70:
            dwell = round(r.uniform(0.0, 5.0), 2)
        else:
            dwell = round(r.uniform(0.0, 8.0), 2)
        sync = round(r.uniform(0.2, 1.0), 2)
        combat = int(r.random() < (0.45 if persona.flow_sensitivity > 1.0 else 0.2))
        loot = int(r.random() < 0.2)
        npc_dialog = int(r.random() < (0.5 if persona.narrative_sensitivity > 0.9 else 0.25))
        return {
            "movement_speed": movement, "stuck_duration_s": stuck, "hud_quest_sync_delta": sync,
            "visual_frame_novelty": novelty, "new_landmark": new_landmark,
            "dwell_without_discovery_s": dwell, "combat_hits": combat, "loot_events": loot,
            "console_errors": 0, "npc_dialogue": npc_dialog, "world_id": world_id,
        }

    def _earned_xp(self, persona: Persona, delta: Dict[str, Any], dt_s: float) -> int:
        """XP purely from genuine actions in this real-time window (~20-25 XP/min)."""
        per_min = 0.0
        per_min += delta["movement_speed"] * 6.0                      # exploration
        per_min += delta["npc_dialogue"] * 9.0                        # NPC conversations
        per_min += delta["combat_hits"] * 7.0 + delta["loot_events"] * 5.0
        per_min += 3.0 if delta["new_landmark"] else 0.0
        per_min += delta["hud_quest_sync_delta"] * 3.0                # quest progress
        if delta["stuck_duration_s"] > 0:
            per_min += 1.5  # grinding through friction still counts as playing
        per_min *= (0.75 + 0.25 * persona.curiosity_sensitivity)  # engaged personas convert play to progress
        # dt_s is real seconds: 22 XP/min ~= 0.37 XP/s
        return int(round(per_min * (dt_s / 60.0)))

    def _probe_world_health(self, world_id: str) -> Dict[str, Any]:
        wid = str(world_id)
        with self.lock:
            cached = self._world_probe_cache.get(wid)
            if cached and (time.monotonic() - cached[0]) < WORLD_PROBE_CACHE_S:
                return dict(cached[1])

        base = self.router_url.rstrip("/")
        endpoint_results: List[Dict[str, Any]] = []
        for path in (
            "/v1/worlds/lobby",
            f"/v1/cereworld/lab/snapshot?world_id={wid}&world={wid}",
            f"/v1/cereworld/friends-lounge/state?world_id={wid}&player_id=probe",
        ):
            status, _ = _http_get(f"{base}{path}", timeout_s=4.0)
            endpoint_results.append({"path": path, "status": status, "ok": status == 200})

        frame_path = WAVE3_AUDIT_DIR / wid / f"{wid}_01_arrival.jpg"
        frame_ok = False
        frame_detail = "arrival_frame_missing"
        if frame_path.is_file():
            try:
                frame_size = frame_path.stat().st_size
                if frame_size >= ARRIVAL_JPEG_MIN_BYTES:
                    frame_ok = True
                    frame_detail = f"arrival_frame_ok:{frame_size}"
                else:
                    frame_detail = f"arrival_frame_too_small:{frame_size}"
            except OSError as exc:
                frame_detail = f"arrival_frame_stat_error:{str(exc)[:80]}"
        else:
            frame_detail = "arrival_frame_missing"

        failures = [item for item in endpoint_results if not item["ok"]]
        if failures or not frame_ok:
            if failures:
                failed_names = ",".join(str(item["path"]) for item in failures)
                text = f"live_world_probe_defect world={wid} failed_endpoints={failed_names}"
            else:
                text = f"live_world_probe_defect world={wid} {frame_detail}"
            health = {
                "healthy": False,
                "missing_content_flag": 1,
                "category": "missing_content",
                "text": text,
                "endpoints": endpoint_results,
                "arrival_frame": {"path": str(frame_path), "ok": frame_ok, "detail": frame_detail},
            }
        else:
            health = {
                "healthy": True,
                "missing_content_flag": 0,
                "category": "live_health",
                "text": "",
                "endpoints": endpoint_results,
                "arrival_frame": {"path": str(frame_path), "ok": True, "detail": frame_detail},
            }

        with self.lock:
            self._world_probe_cache[wid] = (time.monotonic(), health)
        return dict(health)

    @staticmethod
    def _healthy_world_thought(spec: Mel20Spec, world_id: str) -> str:
        phase = {
            0: "I am tracing the arrival landmarks and testing whether the first interaction is obvious without a tutorial nag.",
            1: "I am checking whether the harbor silhouette, lighting, and combat spacing read cleanly from the player camera.",
            2: "I am testing the fastest route through the speedway while watching for confusing gates or false stalls.",
            3: "I am lingering in the sanctuary to see whether the calm ambience actually supports recovery and exploration.",
            4: "I am following the catacomb visual cues and asking whether loot, exits, and lore markers agree with one another.",
            5: "I am probing crafting affordances and whether the first material-to-item loop is discoverable in one minute.",
            6: "I am watching the campus social flow to see whether collaboration prompts feel inviting rather than scripted.",
            7: "I am testing whether the sandbox gives a clear next action in the first few seconds and keeps dialogue responsive.",
        }.get(spec.home_world_idx, "I am exploring the live world and checking whether the next useful action is clear.")
        return f"{phase} [world={world_id}, live_health=ok, 1x_real_time]"

    def _maybe_vlm_inner_thought(
        self,
        session: Dict[str, Any],
        spec: Optional[Mel20Spec],
        mind: HumanMindState,
        emotion: str,
        probe: Dict[str, Any],
        delta: Dict[str, Any],
        tom_gut: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """Event-triggered VLM vision thought on live world frames.

        Fires ONLY when call_live is True, the per-tick budget is unspent,
        and a meaningful state change (level, emotion, ToM surprise >= 0.55,
        or 5-min cooldown) has occurred. Enriches the prompt with ToM gut feel,
        autobiographical memories, and live acoustic hearing.
        """
        if not self.call_live:
            return None
        if self._vlm_calls_this_tick >= 2:
            return None

        mel_id = str(session.get("mel_id", ""))
        level = int(session.get("level", 0))
        now_mono = time.monotonic()

        last_level = self._last_vlm_level.get(mel_id, -1)
        last_emotion = self._last_vlm_emotion.get(mel_id, "")
        last_ts = self._last_vlm_ts.get(mel_id, 0.0)
        tom_surprise = float((tom_gut or {}).get("tom_surprise_shift", 0.0))

        # Require a meaningful state change: milestone level shift, level shift,
        # emotion shift, ToM surprise, or 5-min cooldown
        milestone = level in (3, 10, 15, 20)
        if (
            level == last_level
            and emotion == last_emotion
            and tom_surprise < 0.55
            and not milestone
            and (now_mono - last_ts) < 300.0
        ):
            return None

        # Locate the arrival frame from the world probe
        frame_info = probe.get("arrival_frame", {})
        frame_path = str(frame_info.get("path", ""))
        if not frame_path or not Path(frame_path).is_file():
            return None

        world_id = str(session.get("world_id", ""))
        persona_id = str(session.get("persona_id", ""))
        prior_memories = recall_mel_world_memories(world_id, mel_persona=persona_id, limit=3)
        audio_info = sense_world_audio(world_id)
        hearing = str((audio_info.get("audio_sense") or {}).get("hearing_summary") or "")
        gut_cue = str((tom_gut or {}).get("gut_cue") or "")

        # Build a concise observation for the VLM prompt
        observation = {
            "world_id": world_id,
            "persona_id": persona_id,
            "emotion": emotion,
            "level": level,
            "intent": str(spec.intent) if spec else "",
            "frame_novelty": round(float(delta.get("visual_frame_novelty", 0.0)), 3),
            "new_landmark": bool(delta.get("new_landmark", False)),
            "dwell_s": round(float(delta.get("dwell_without_discovery_s", 0.0)), 1),
        }

        # Try calling the VLM router with the frame as a multimodal image
        try:
            import base64
            frame_bytes = Path(frame_path).read_bytes()
            b64 = base64.b64encode(frame_bytes).decode("ascii")
            mem_snippet = " | ".join(prior_memories[:2]) if prior_memories else "first time noting this view"
            prompt_text = (
                "You are Mel, a real-time 1x CereWorld player. Look at this world frame and "
                "react in 1-2 authentic, persona-voiced first-person sentences about what you "
                "ACTUALLY see and hear. Never grant or describe fake XP. "
                f"World: {world_id}. Persona: {persona_id}. "
                f"Emotion: {emotion}. Level: {level}. Intent: {observation['intent']}. "
                + (f"What you HEAR: {hearing}. " if hearing else "")
                + (f"Subconscious gut feeling: {gut_cue} (surprise={tom_surprise:.2f}). " if gut_cue else "")
                + f"Prior memories of {world_id}: {mem_snippet}."
            )
            url = self.router_url.rstrip("/") + "/v1/chat/completions"
            payload: Dict[str, Any] = {
                "model": "fusen-local",
                "stream": False,
                "temperature": 0.55,
                "max_tokens": 200,
                "messages": [
                    {"role": "system", "content": "You are Mel's concise first-person visual stream of consciousness."},
                    {"role": "user", "content": [
                        {"type": "text", "text": prompt_text},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ]},
                ],
            }
            status, response = _http_json(url, payload, timeout_s=12.0)
            if status == 200 and isinstance(response, dict) and response.get("choices"):
                choices = response["choices"]
                if choices and isinstance(choices[0], dict):
                    content = str((choices[0].get("message") or {}).get("content", "")).strip()
                    if content:
                        self._vlm_calls_this_tick += 1
                        self._last_vlm_ts[mel_id] = now_mono
                        self._last_vlm_level[mel_id] = level
                        self._last_vlm_emotion[mel_id] = emotion
                        # Loop 1: emit online ToM distillation sample when VLM emotion diverges from ToM
                        try:
                            from cereworld_mel_closed_loops import emit_tom_online_distill
                            hist = list(MelToMGutCheck._histories.get(mel_id, [])) if (SENSORY_CORTEX_OK and MelToMGutCheck is not None) else []
                            emit_tom_online_distill(
                                obs_window=hist,
                                mel_id=mel_id,
                                persona_id=persona_id,
                                world_id=world_id,
                                tom_gut=tom_gut or {},
                                vlm_emotion=emotion,
                                vlm_thought=content,
                            )
                        except Exception:
                            pass
                        return content
        except Exception:
            return None

        return None

    def _record_thought_and_feedback(
        self,
        session: Dict[str, Any],
        mind: HumanMindState,
        upd: Dict[str, Any],
        delta: Dict[str, Any],
        tom_gut: Optional[Dict[str, Any]] = None,
    ) -> None:
        emotion = str(upd.get("dominant_emotion", "neutral"))
        thought = str(upd.get("thought") or "")
        world_id = str(session["world_id"])
        probe = self._probe_world_health(world_id)
        probe_healthy = bool(probe.get("healthy"))
        missing_flag = int(probe.get("missing_content_flag") or 0)
        mel_id = str(session["mel_id"])
        level = int(session["level"])
        ts = now_iso()

        # Attempt event-triggered VLM inner voice (only fires on meaningful state changes)
        spec = next((item for item in MEL_20_PERSONAS if item.persona_id == str(session["persona_id"])), None)
        vlm_thought = self._maybe_vlm_inner_thought(session, spec, mind, emotion, probe, delta, tom_gut=tom_gut)

        if vlm_thought:
            # Log the VLM visual reflection as the one crisp inner-voice row for this tick
            self.store.add_feedback({
                "mel_id": mel_id, "persona_id": session["persona_id"],
                "world_id": world_id, "level": level,
                "emotion": emotion, "channel": "vlm_inner_voice", "category": "visual_reflection",
                "text": vlm_thought, "missing_content_flag": 0, "created_at": ts,
            })
            # Best-effort: log standout milestone moments to autobiographical memory
            if (level in (0, 3, 10, 15, 20) or emotion in ("frustrated", "bored")) and AUTOBIO_OK and MelAutobiographicalMemory is not None:
                try:
                    sent_map = {"awe": 0.85, "flow": 0.80, "curious": 0.65, "neutral": 0.0, "bored": -0.45, "frustrated": -0.70}
                    MelAutobiographicalMemory().record_episode(
                        mel_persona=str(session["persona_id"]),
                        world_id=world_id,
                        source_system="mel_20_flywheel",
                        category="vlm_inner_voice",
                        summary=vlm_thought[:260],
                        sentiment=sent_map.get(emotion, 0.2),
                        tags=[emotion, f"lv{level}", "vlm_visual"],
                        dedupe_key=f"vlm_{mel_id}_{world_id}_lv{level}_{emotion}_{ts[:13]}",
                    )
                except Exception:
                    pass
            return

        # Healthy world: log ONE crisp varied inner-voice row (not duplicate spam)
        if probe_healthy:
            healthy_text = self._varied_healthy_thought(
                session, spec, mind, emotion, delta, world_id
            )
            self.store.add_feedback({
                "mel_id": mel_id, "persona_id": session["persona_id"],
                "world_id": world_id, "level": level,
                "emotion": emotion, "channel": "inner_voice", "category": "impression",
                "text": healthy_text, "missing_content_flag": 0, "created_at": ts,
            })
            return

        # Unhealthy world: emit defect ticket if warranted
        trigger = bool(upd.get("trigger_feedback"))
        if trigger or missing_flag:
            category = str(probe.get("category") or upd.get("reason") or "missing_content")
            text = str(probe.get("text") or thought or f"{emotion} feedback on {category}")
            self.store.add_feedback({
                "mel_id": mel_id, "persona_id": session["persona_id"],
                "world_id": world_id, "level": level,
                "emotion": emotion, "channel": "feedback_ticket", "category": category,
                "text": text, "missing_content_flag": missing_flag, "created_at": ts,
            })

    def _varied_healthy_thought(
        self,
        session: Dict[str, Any],
        spec: Optional[Mel20Spec],
        mind: HumanMindState,
        emotion: str,
        delta: Dict[str, Any],
        world_id: str,
    ) -> str:
        """Build a varied, persona+world+emotion+level-specific healthy-world thought.

        Never repeats the same 4 static templates across all 20 personas.
        Combines the deterministic thought from update_mind_state with
        world-specific phrasing keyed by the Mel's actual emotional state.
        """
        persona_id = str(session.get("persona_id", ""))
        level = int(session.get("level", 0))
        base_thought = str(delta.get("_thought") or "")
        # Use the thought from update_mind_state if available (passed via delta)
        # Otherwise build a varied one from persona + emotion + world context
        if not base_thought:
            # Pick from emotion-specific pools so the text varies by actual state
            world_phase = {
                0: "tracing arrival landmarks",
                1: "checking harbor combat spacing",
                2: "testing speedway routes",
                3: "lingering in sanctuary calm",
                4: "following catacomb visual cues",
                5: "probing crafting affordances",
                6: "watching campus social flow",
                7: "testing sandbox next-action clarity",
            }
            widx = spec.home_world_idx if spec else 0
            phase = world_phase.get(widx, "exploring the live world")

            emotion_phrases = {
                "awe": [
                    f"The {phase} is revealing unexpected depth — I want to follow every sightline.",
                    f"Something about the {phase} hits differently at Lv.{level}; the world feels alive.",
                ],
                "flow": [
                    f"I am locked into a rhythm while {phase} — inputs and world feedback are syncing cleanly.",
                    f"The {phase} loop is tight; I keep finding small wins that pull me forward.",
                ],
                "curious": [
                    f"I am pulling on every thread while {phase} — what else does this world hide?",
                    f"The {phase} keeps suggesting next steps; I want to trace each one.",
                ],
                "frustrated": [
                    f"The {phase} is fighting me — I need clearer cues before I keep pushing.",
                    f"Something in the {phase} is out of sync; friction is building at Lv.{level}.",
                ],
                "bored": [
                    f"The {phase} has stopped offering new information; I am losing the thread.",
                    f"I need a sharper hook in the {phase} or attention will drift at Lv.{level}.",
                ],
                "neutral": [
                    f"I am continuing to {phase} at 1x real time, watching for the next useful action.",
                    f"The {phase} feels steady; I am pacing myself and noting small details.",
                ],
            }
            pool = emotion_phrases.get(emotion, emotion_phrases["neutral"])
            # Use persona_id to pick a deterministic-but-varied entry
            idx = sum(ord(c) for c in persona_id) % len(pool)
            base_thought = pool[idx]

        return f"{base_thought} [world={world_id}, live_health=ok, 1x_real_time]"

    def _live_ping(self, session: Dict[str, Any]) -> None:
        for ep in live_interaction_endpoints(str(session["persona_id"]), str(session["world_id"])):
            _http_json(ep, {"player_id": session["mel_id"], "persona_id": session["persona_id"],
                            "world_id": session["world_id"], "action": "tick", "real_time_1x": True},
                       timeout_s=3.0)

    # -- trades --
    def _execute_mel_to_mel_trades(self) -> int:
        sessions = {s["mel_id"]: s for s in self.store.get_sessions()}
        ids = list(sessions)
        if len(ids) < 2:
            return 0
        count = 0
        attempts = 2 if self.rng.random() < 0.5 else 1
        for _ in range(attempts):
            seller_id, buyer_id = self.rng.sample(ids, 2)
            seller, buyer = sessions[seller_id], sessions[buyer_id]
            if str(seller["world_id"]) != str(buyer["world_id"]):
                continue
            inv = json.loads(seller["inventory_json"] or "[]")
            if not inv:
                continue
            item = inv.pop(self.rng.randrange(len(inv)))
            fair = next((v for name, v in TRADE_CATALOG if name == item), 50)
            price = max(1, int(fair * self.rng.uniform(0.8, 1.15)))
            seller_gold = int(seller["gold"])
            buyer_gold = int(buyer["gold"])
            if buyer_gold < price:
                continue
            seller_gold += price
            buyer_gold -= price
            b_inv = json.loads(buyer["inventory_json"] or "[]")
            b_inv.append(item)
            seller["inventory_json"], seller["gold"] = json.dumps(inv[-24:]), seller_gold
            buyer["inventory_json"], buyer["gold"] = json.dumps(b_inv[-24:]), buyer_gold
            ts = now_iso()
            seller["last_tick_at"] = buyer["last_tick_at"] = ts
            self.store.upsert_session(seller)
            self.store.upsert_session(buyer)
            self.store.add_trade({
                "trade_id": uuid.uuid4().hex, "world_id": seller["world_id"],
                "seller_mel_id": seller_id, "buyer_mel_id": buyer_id,
                "item_name": item, "gold_amount": price,
                "fair_value_gold": fair, "status": "settled", "created_at": ts,
            })
            # genuine trade activity grants real XP to both Mels (market play)
            for mel, srow in ((seller_id, seller), (buyer_id, buyer)):
                srow["xp"] = int(srow["xp"]) + 6
                srow["level"] = level_for_xp(int(srow["xp"]))
                self.store.upsert_session(srow)
            count += 1
        return count

    @staticmethod
    def _honest_rebirth_scores(session: Dict[str, Any], missing_items: Sequence[str]) -> Dict[str, int]:
        flow = max(0.0, min(1.0, float(session.get("flow_score", 0.5))))
        frustration = max(0.0, min(1.0, float(session.get("frustration_score", 0.2))))
        boredom = max(0.0, min(1.0, float(session.get("boredom_score", 0.2))))
        missing_count = max(0, len(missing_items))
        missing_penalty = min(3.0, float(missing_count))
        friction_penalty = min(4.0, max(0.0, (frustration - 0.15) * 5.0))
        boredom_penalty = min(2.5, max(0.0, (boredom - 0.35) * 4.0))
        missing_narrative = any("dialog" in str(item).lower() or "quest giver" in str(item).lower() for item in missing_items)
        missing_assets = any(token in str(item).lower() for item in missing_items for token in ("placeholder", "asset", "map marker", "animation", "arrival_frame"))

        def scored(base: float, penalty: float) -> int:
            return int(max(1, min(10, int(round(base - penalty)))))

        base_quality = 4.0 + 6.0 * flow
        nps = scored(base_quality, friction_penalty * 0.8 + boredom_penalty * 0.5 + missing_penalty * 0.45)
        onboarding = scored(
            base_quality,
            friction_penalty * 0.9 + boredom_penalty * 0.25 + missing_penalty * 0.35,
        )
        fun = scored(base_quality, friction_penalty * 0.75 + boredom_penalty * 1.0 + missing_penalty * 0.30)
        dialogue = scored(
            base_quality,
            friction_penalty * 0.35 + boredom_penalty * 0.45 + missing_penalty * 0.30
            + (1.25 if missing_narrative else 0.0),
        )
        assets = scored(
            base_quality,
            friction_penalty * 0.25 + boredom_penalty * 0.35 + missing_penalty * 0.45
            + (1.5 if missing_assets else 0.0),
        )
        return {
            "nps_score": nps,
            "onboarding_score": onboarding,
            "fun_score": fun,
            "dialogue_score": dialogue,
            "assets_score": assets,
        }

    # -- rebirth --
    def _run_duration_min(self, session: Dict[str, Any]) -> float:
        """True run duration in minutes from the persisted session['started_at'].

        Restarting the daemon mid-run must not reset the clock: mel_rebirth_surveys
        should report the real ~45-60 minute 1x real-time run, not minutes since
        process restart. Falls back to self.run_started_at only if unparseable.
        """
        started_raw = str(session.get("started_at") or "").strip()
        parsed: Optional[float] = None
        if started_raw:
            for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%S"):
                try:
                    dt = datetime.strptime(started_raw, fmt)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    parsed = dt.timestamp()
                    break
                except ValueError:
                    continue
            if parsed is None:
                try:
                    dt = datetime.fromisoformat(started_raw.replace("Z", "+00:00"))
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    parsed = dt.timestamp()
                except ValueError:
                    parsed = None
        if parsed is None:
            parsed = self.run_started_at.get(session["mel_id"], time.time())
        return max(0.0, (time.time() - parsed) / 60.0)

    def _rebirth(self, session: Dict[str, Any], persona_id: str) -> Dict[str, Any]:
        world_id = str(session["world_id"])
        duration_min = self._run_duration_min(session)
        missing_rows = self.store.received_feedback_for_missing(
            str(session["mel_id"]),
            since_ts=time.time() - max(3600.0, duration_min * 60.0),
            limit=8,
        )
        # Only actionable missing items: live probe defects from the last 10
        # minutes, or anything explicitly marked as a live_world_probe_defect.
        # Resolved historical placeholders from earlier builds must not drag down
        # rebirth survey scores after fixes have shipped.
        fresh_cutoff_iso = now_iso_for_ts(time.time() - 600.0)
        missing_rows = [
            row for row in missing_rows
            if str(row.get("created_at") or "") >= fresh_cutoff_iso
            or str(row.get("text") or "").startswith("live_world_probe_defect")
        ]
        missing = [str(row.get("text", "")) for row in missing_rows]
        scores = self._honest_rebirth_scores(session, missing)
        survey = {
            "mel_id": session["mel_id"], "persona_id": persona_id, "world_id": world_id,
            "run_number": int(session["run_number"]), "duration_min": round(duration_min, 2),
            "final_level": int(session["level"]),
            **scores,
            "missing_items_json": json.dumps(missing[:8]), "created_at": now_iso(),
        }
        self.store.add_rebirth_survey(survey)
        mind = self.minds.get(session["mel_id"], HumanMindState())
        mind_dict = mind.as_dict() if hasattr(mind, "as_dict") else {
            "curiosity_awe": round(float(getattr(mind, "curiosity_awe", 0.5)), 4),
            "frustration_friction": round(float(getattr(mind, "frustration_friction", 0.2)), 4),
            "boredom_fatigue": round(float(getattr(mind, "boredom_fatigue", 0.2)), 4),
            "flow_tension": round(float(getattr(mind, "flow_tension", 0.5)), 4),
            "narrative_pull": round(float(getattr(mind, "narrative_pull", 0.5)), 4),
        }
        tom_gut = self._last_tom_gut.get(session["mel_id"], {})
        final_mind_state = {
            **mind_dict,
            "tom_gut_check": {
                "inferred_archetype": str(tom_gut.get("inferred_archetype", "unknown")),
                "tom_surprise_shift": float(tom_gut.get("tom_surprise_shift", 0.0)),
                "action_entropy_0_1": float(tom_gut.get("action_entropy_0_1", 0.5)),
            },
        }
        true_duration_s = round(duration_min * 60.0, 2)
        try:
            harvest_mel_playtest_rlvr({
                "world_id": world_id, "persona_id": persona_id, "duration_s": true_duration_s,
                "final_mind_state": final_mind_state, "dominant_emotion": session["emotion"],
                "timeline": [], "feedback_submissions": [], "replay_id": f"rebirth_{session['mel_id']}_run{session['run_number']}",
            })
        except Exception:
            pass
        # Clean reset + world rotation across ALL_8_WORLDS
        new_widx = (self.world_idx.get(session["mel_id"], 0) + 1) % len(ALL_8_WORLDS)
        self.world_idx[session["mel_id"]] = new_widx
        ts = now_iso()
        session.update({
            "world_id": ALL_8_WORLDS[new_widx], "run_number": int(session["run_number"]) + 1,
            "level": 0, "xp": 0, "gold": 100, "inventory_json": json.dumps(["starter_lantern"]),
            "emotion": "neutral", "flow_score": 0.5, "frustration_score": 0.2,
            "boredom_score": 0.2, "notes_count": 0, "last_tick_at": ts, "started_at": ts,
        })
        self.store.upsert_session(session)
        self.minds[session["mel_id"]] = HumanMindState()
        self.run_started_at[session["mel_id"]] = time.time()
        return {"mel_id": session["mel_id"], "rotated_to": ALL_8_WORLDS[new_widx], "run_number": int(session["run_number"])}

    def world_spatial_stats(self, world_id: str) -> Dict[str, Any]:
        if self.spatial is None:
            return {"ok": False, "reason": "spatial store unavailable"}
        try:
            hm = self.spatial.compute_spatial_heatmap(world_id)
            return {"ok": True, "cells": len(hm.get("cells", []) or []), "stuck_hotspots": hm.get("stuck_hotspots", 0)}
        except Exception as exc:
            return {"ok": False, "error": str(exc)[:160]}

    def _build_digest_contact_sheet(self, cycle_num: int, target_dir: Path) -> Path:
        sheet_path = target_dir / f"digest_cycle_{cycle_num}_sheet.jpg"
        try:
            from PIL import Image, ImageDraw
            tile_w = tile_h = DIGEST_TILE_SIZE
            img = Image.new("RGB", (tile_w * 4, tile_h * 2), "#111820")
            draw = ImageDraw.Draw(img)
            thumb_dir = Path("/var/lib/axon-forge/media")
            for idx, world_id in enumerate(ALL_8_WORLDS):
                x = (idx % 4) * tile_w
                y = (idx // 4) * tile_h
                live_frame = WAVE3_AUDIT_DIR / world_id / f"{world_id}_01_arrival.jpg"
                legacy_thumb = thumb_dir / f"thumb_{world_id}.jpg"
                source_path = live_frame if live_frame.is_file() else legacy_thumb
                source_kind = "in_engine" if source_path == live_frame else "legacy_thumb"
                if source_path.is_file():
                    try:
                        with Image.open(source_path) as tile_img:
                            tile = tile_img.convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
                        img.paste(tile, (x, y))
                        source = f"{source_kind}:{source_path}"
                    except Exception:
                        draw.rectangle((x, y, x + tile_w - 1, y + tile_h - 1), fill="#24313d")
                        source = f"{source_kind}_unreadable"
                else:
                    draw.rectangle((x, y, x + tile_w - 1, y + tile_h - 1), fill="#202a34")
                    source = "placeholder_missing"
                draw.rectangle((x, y + tile_h - 42, x + tile_w - 1, y + tile_h - 1), fill="#05080c")
                draw.text((x + 12, y + tile_h - 30), world_id, fill="white")
                draw.text((x + 12, y + tile_h - 15), source[:58], fill="#b8c3cf")
            img.save(sheet_path, format="JPEG", quality=85, optimize=True)
        except Exception:
            # JPEG magic header plus deterministic payload keeps the digest contract
            # intact even on machines where Pillow is unavailable.
            sheet_path.write_bytes(
                b"\xff\xd8\xff\xe0" + b"CereWorld 20-Mel digest contact sheet placeholder\n\xff\xd9"
            )
        return sheet_path

    @staticmethod
    def _find_spotlight_fullres_frame(spotlight_wid: str, cycle_num: int) -> Tuple[Optional[Path], str]:
        """Locate the rotating spotlight world's full-resolution rendered frame.

        Checks in-engine rendered frames in ``WAVE3_AUDIT_DIR/{wid}``, rotating
        by ``cycle_num`` across the four canonical arrival/play/orbit shots
        (picking the rotated slot if present, else the first existing one).
        Then prefers ``{wid}_frame0.jpg`` (or a ``{wid}_frame{N}.jpg`` variant)
        and falls back to the newest ``spotlight_cycle_{cycle}`` beat JPG from
        the rendered cycle downward.  Returns ``(path_or_None, detail)``.
        """
        world_dir = WAVE3_AUDIT_DIR / spotlight_wid

        # ── 1. Rotating in-engine rendered frames ──
        rotating_slots = [
            f"{spotlight_wid}_01_arrival.jpg",
            f"{spotlight_wid}_02_play_move.jpg",
            f"{spotlight_wid}_03_play_action.jpg",
            f"{spotlight_wid}_04_orbit_wide.jpg",
        ]
        rotated_idx = (int(cycle_num) - 1) % len(rotating_slots)
        # Try the rotated slot first, then fall through the remaining slots
        for offset in range(len(rotating_slots)):
            idx = (rotated_idx + offset) % len(rotating_slots)
            candidate = world_dir / rotating_slots[idx]
            if candidate.is_file():
                return candidate, f"rotating_inengine:{candidate}"

        # ── 2. Legacy frame0 / frame*.jpg ──
        direct = world_dir / f"{spotlight_wid}_frame0.jpg"
        if direct.is_file():
            return direct, f"direct:{direct}"
        try:
            candidates = sorted(world_dir.glob(f"{spotlight_wid}_frame*.jpg"))
            for cand in reversed(candidates):
                if cand.is_file():
                    return cand, f"frame_variant:{cand}"
        except OSError:
            pass

        # ── 3. spotlight_beats fallback ──
        for cyc in range(int(cycle_num), 0, -1):
            for parent, pattern in (
                (beat_dir / f"spotlight_cycle_{cyc}", "*.jpg"),
                (WAVE3_AUDIT_DIR, f"spotlight_cycle_{cyc}/{spotlight_wid}*.jpg"),
                (WAVE3_AUDIT_DIR, f"spotlight_cycle_{cyc}.jpg"),
            ):
                try:
                    matches = sorted(
                        (p for p in parent.glob(pattern) if p.is_file()),
                        key=lambda p: p.name, reverse=True,
                    )
                except OSError:
                    continue
                if matches:
                    return matches[0], f"beat_cycle_{cyc}:{matches[0]}"
        return None, "fullres_spotlight_frame_missing"

    def _call_live_council_judges(
        self, cycle_num: int, prompt: str, sheet_path: Path, target_dir: Optional[Path] = None
    ) -> List[Dict[str, Any]]:
        judges: List[Dict[str, Any]] = []
        try:
            import base64
            b64 = base64.b64encode(sheet_path.read_bytes()).decode("ascii")
        except Exception as exc:
            return [{"model": "all", "ok": False, "status": "contact_sheet_unreadable", "error": str(exc)[:160]}]

        available = set()
        _, models_resp = _http_get_json(f"{self.router_url.rstrip('/')}/v1/models", timeout_s=5.0)
        if isinstance(models_resp, dict):
            available = {str(m.get("id", "")).lower() for m in (models_resp.get("data") or []) if isinstance(m, dict)}

        targets: List[Tuple[str, str, str]] = [
            ("fusen-local", "fusen-local", ""),
        ]
        fable_model = os.environ.get("CEREWORLD_FABLE52_MODEL", "").strip()
        if fable_model:
            targets.append(("fable-5.2", fable_model, "CEREWORLD_FABLE52"))
        astra_model = os.environ.get("CEREWORLD_ASTRA63_MODEL", "").strip()
        if astra_model:
            targets.append(("astra-6.3", astra_model, "CEREWORLD_ASTRA63"))

        for slot, model, env_prefix in targets:
            url = self.router_url.rstrip("") + "/v1/chat/completions"
            if env_prefix:
                url = os.environ.get(f"{env_prefix}_URL", "").strip() or url
            payload: Dict[str, Any] = {
                "model": model,
                "stream": False,
                "temperature": 0.2,
                "max_tokens": 420,
                "messages": [
                    {"role": "system", "content": "You are a concise multimodal CereWorld playtest council reviewer. Return honest JSON with score_0_10, dominant_player_risk, three_actions, and verdict."},
                    {"role": "user", "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ]},
                ],
            }
            status, response = _http_json(url, payload, timeout_s=COUNCIL_JUDGE_TIMEOUT_S)
            ok = status == 200 and isinstance(response, dict) and bool(response.get("choices"))
            verdict = ""
            score: Optional[float] = None
            if ok:
                try:
                    verdict = str((response.get("choices") or [{}])[0].get("message", {}).get("content", ""))[:1000]
                    score = parse_council_score_0_10(verdict)
                except Exception:
                    verdict = ""
            judges.append({
                "slot": slot,
                "model": model,
                "url": url,
                "ok": ok,
                "score_0_10": score,
                "status": "ok" if ok else (f"http_{status}" if status else "unavailable"),
                "router_model_available": model.lower() in available if not env_prefix else None,
                "verdict": verdict,
                "error": None if ok else str(response.get("error") or f"router_status_{status}")[:200],
            })

        # Judge 2: local multimodal Pixel-Taste LoRA v4 vision critic on :18501.
        pixel_judge_url = os.environ.get("CEREWORLD_PIXEL_JUDGE_URL", "").strip() or DEFAULT_PIXEL_JUDGE_URL
        health_status, _ = _http_get(f"{pixel_judge_url.rstrip('/')}/health", timeout_s=3.0)
        pixel_score: Optional[float] = None
        pixel_detail = ""
        pixel_ok = False
        pixel_error: Optional[str] = None
        pixel_status = 0
        pixel_resp: Dict[str, Any] = {}

        if health_status == 200:
            anchor_path = sheet_path.parent / f"digest_cycle_{max(1, cycle_num - 1)}_sheet.jpg"
            if not anchor_path.is_file() or anchor_path == sheet_path:
                gold_anchor = Path("/var/lib/axon-forge/benchmarks/reference_anchors/visuals/gold_genshin_impact_1.png")
                anchor_path = gold_anchor if gold_anchor.is_file() else sheet_path
            pixel_status, pixel_resp = _http_json(
                f"{pixel_judge_url.rstrip('/')}/v1/judge-pair",
                {
                    "challenger_img": str(sheet_path),
                    "anchor_img": str(anchor_path),
                    "domain": "visuals_aethergate",
                    "criteria": "AAA lighting, PBR materials, animation clarity, silhouette, HUD contrast",
                },
                timeout_s=COUNCIL_JUDGE_TIMEOUT_S,
            )
            pixel_ok = pixel_status == 200 and isinstance(pixel_resp, dict)
            if pixel_ok:
                challenger_prob = pixel_resp.get("challenger_prob")
                if challenger_prob is None:
                    challenger_prob = pixel_resp.get("win_prob")
                winner = str(pixel_resp.get("winner") or "").strip().lower()
                if challenger_prob is not None:
                    pixel_score = _clamp_score_0_10(5.0 + 4.5 * float(challenger_prob))
                elif winner in ("challenger", "a", "left"):
                    pixel_score = 8.5
                elif winner in ("tie", "draw"):
                    pixel_score = 7.8
                elif winner in ("anchor", "b", "right"):
                    pixel_score = 7.0
                else:
                    raw_score = pixel_resp.get("score_0_10")
                    if raw_score is None:
                        raw_score = pixel_resp.get("score")
                    if raw_score is None:
                        raw_score = pixel_resp.get("quality")
                    if raw_score is not None:
                        pixel_score = _clamp_score_0_10(raw_score)
                if pixel_score is None:
                    pixel_detail = "pixel_judge_missing_score"
            else:
                pixel_error = str(pixel_resp.get("error") or f"pixel_judge_status_{pixel_status}")[:200]
        else:
            pixel_detail = "pixel_judge_unhealthy_or_skipped"

        judges.append({
            "slot": "pixel-taste-v4",
            "model": "cereworld-pixel-taste-v4",
            "url": pixel_judge_url,
            "ok": pixel_ok and pixel_score is not None,
            "score_0_10": pixel_score,
            "status": "ok" if (pixel_ok and pixel_score is not None) else (
                f"http_{pixel_status}" if pixel_status else "unavailable"
            ),
            "router_model_available": None,
            "verdict": json.dumps(pixel_resp, ensure_ascii=False)[:1000] if (pixel_ok and pixel_detail == "") else pixel_detail,
            "error": pixel_error if pixel_error else (None if (pixel_ok and pixel_score is not None) else pixel_detail),
        })

        # ── Accelerator #2: Full-Res Single-World Spotlight Frame Judging ──
        spotlight_wid = ALL_8_WORLDS[int(cycle_num) % len(ALL_8_WORLDS)]
        spotlight_path, spotlight_detail = self._find_spotlight_fullres_frame(spotlight_wid, cycle_num)
        if spotlight_path is not None:
            try:
                import base64 as _b64mod
                fullres_b64 = _b64mod.b64encode(spotlight_path.read_bytes()).decode("ascii")
                fullres_prompt = (
                    f"Fine-grained visual defect review for CereWorld world {spotlight_wid!r} at "
                    f"FULL resolution ({FULLRES_W}x{FULLRES_H}). Inspect for: T-poses / broken "
                    "animation rigs, HUD element overlaps, lighting or shader seams, and incorrect "
                    "scale ratios between props, NPCs, and the player. Return honest JSON with "
                    "score_0_10, dominant_defect, three_actions, and verdict. Never invent defects "
                    "not visible in the frame."
                )
                url = self.router_url.rstrip("/") + "/v1/chat/completions"
                payload: Dict[str, Any] = {
                    "model": "fusen-local",
                    "stream": False,
                    "temperature": 0.2,
                    "max_tokens": 420,
                    "messages": [
                        {"role": "system", "content": "You are a fine-grained AAA visual defect inspector. Return concise honest JSON."},
                        {"role": "user", "content": [
                            {"type": "text", "text": fullres_prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{fullres_b64}"}},
                        ]},
                    ],
                }
                status, response = _http_json(url, payload, timeout_s=FULLRES_JUDGE_TIMEOUT_S)
                ok = status == 200 and isinstance(response, dict) and bool(response.get("choices"))
                verdict = ""
                score: Optional[float] = None
                if ok:
                    try:
                        verdict = str((response.get("choices") or [{}])[0].get("message", {}).get("content", ""))[:1000]
                        score = parse_council_score_0_10(verdict)
                    except Exception:
                        verdict = ""
                judges.append({
                    "slot": "fusen-local-fullres",
                    "model": "fusen-local",
                    "url": url,
                    "ok": ok,
                    "score_0_10": score,
                    "spotlight_world_id": spotlight_wid,
                    "spotlight_frame": str(spotlight_path),
                    "resolution": f"{FULLRES_W}x{FULLRES_H}",
                    "status": "ok" if ok else (f"http_{status}" if status else "unavailable"),
                    "verdict": verdict,
                    "error": None if ok else str(response.get("error") or f"router_status_{status}")[:200],
                })
            except Exception as exc:
                judges.append({
                    "slot": "fusen-local-fullres",
                    "model": "fusen-local",
                    "ok": False,
                    "score_0_10": None,
                    "spotlight_world_id": spotlight_wid,
                    "status": "fullres_unreadable",
                    "verdict": "",
                    "error": str(exc)[:200],
                })

        # ── Accelerator #3: Disagreement-Gated Frontier Escalation ──
        def _slot_score(slot: str) -> Optional[float]:
            for j in judges:
                if j.get("slot") == slot and j.get("ok"):
                    return _clamp_score_0_10(j.get("score_0_10"))
            return None

        fusen_score = _slot_score("fusen-local")
        pixel_score = _slot_score("pixel-taste-v4")
        judge_gap = (
            round(abs(float(fusen_score) - float(pixel_score)), 3)
            if (fusen_score is not None and pixel_score is not None) else None
        )
        prev_avg_score: Optional[float] = None
        try:
            prev_path = (target_dir if target_dir is not None else sheet_path.parent) / f"digest_cycle_{max(0, int(cycle_num) - 1)}.json"
            if prev_path.is_file():
                prev_avg_score = _clamp_score_0_10(
                    json.loads(prev_path.read_text(encoding="utf-8")).get("avg_council_score")
                )
        except Exception:
            prev_avg_score = None

        avg_local_score = None
        local_scores = [s for s in (fusen_score, pixel_score) if s is not None]
        if local_scores:
            avg_local_score = round(sum(local_scores) / len(local_scores), 3)

        escalation_reason = ""
        if judge_gap is not None and judge_gap >= FRONTIER_JUDGE_GAP_THRESHOLD:
            escalation_reason = f"judge_gap_{judge_gap}_>=_{FRONTIER_JUDGE_GAP_THRESHOLD}"
        elif (
            avg_local_score is not None
            and prev_avg_score is not None
            and avg_local_score < (prev_avg_score - FRONTIER_AVG_DROP_THRESHOLD)
        ):
            escalation_reason = (
                f"avg_drop_{avg_local_score}_<{round(prev_avg_score - FRONTIER_AVG_DROP_THRESHOLD, 3)}"
            )

        esc_img = spotlight_path if spotlight_path is not None else sheet_path
        if escalation_reason and esc_img is not None:
            try:
                import base64 as _b64mod
                esc_b64 = _b64mod.b64encode(esc_img.read_bytes()).decode("ascii")
                escalation_prompt = (
                    "Frontier escalation: local CereWorld judges disagreed or quality regressed. "
                    f"Escalation reason: {escalation_reason}. "
                    f"Spotlight world {spotlight_wid!r} full-res frame attached. "
                    f"Contact-sheet aggregated data: {prompt[:3000]}. "
                    "Provide the highest-leverage concrete fix plan. Return honest JSON with "
                    "score_0_10, root_cause, three_actions, verdict."
                )
                url = self.router_url.rstrip("/") + "/v1/chat/completions"
                payload: Dict[str, Any] = {
                    "model": FRONTIER_ESCALATION_MODEL,
                    "stream": False,
                    "temperature": 0.2,
                    "max_tokens": 620,
                    "messages": [
                        {"role": "system", "content": "You are the CereWorld frontier judge, consulted only when local judges disagree or quality regresses."},
                        {"role": "user", "content": [
                            {"type": "text", "text": escalation_prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{esc_b64}"}},
                        ]},
                    ],
                }
                status, response = _http_json(url, payload, timeout_s=FRONTIER_ESCALATION_TIMEOUT_S)
                ok = status == 200 and isinstance(response, dict) and bool(response.get("choices"))
                verdict = ""
                score: Optional[float] = None
                if ok:
                    try:
                        verdict = str((response.get("choices") or [{}])[0].get("message", {}).get("content", ""))[:1400]
                        score = parse_council_score_0_10(verdict)
                    except Exception:
                        verdict = ""
                judges.append({
                    "slot": "frontier-disagreement-escalation",
                    "model": FRONTIER_ESCALATION_MODEL,
                    "url": url,
                    "ok": ok,
                    "score_0_10": score,
                    "escalation_reason": escalation_reason,
                    "judge_gap": judge_gap,
                    "avg_local_score": avg_local_score,
                    "prev_avg_score": prev_avg_score,
                    "spotlight_world_id": spotlight_wid,
                    "spotlight_frame": str(esc_img),
                    "status": "ok" if ok else (f"http_{status}" if status else "unavailable"),
                    "verdict": verdict,
                    "error": None if ok else str(response.get("error") or f"router_status_{status}")[:200],
                })
            except Exception as exc:
                judges.append({
                    "slot": "frontier-disagreement-escalation",
                    "model": FRONTIER_ESCALATION_MODEL,
                    "ok": False,
                    "score_0_10": None,
                    "escalation_reason": escalation_reason,
                    "status": "escalation_error",
                    "verdict": "",
                    "error": str(exc)[:200],
                })

        return judges

    @staticmethod
    def _map_persona_for_playtest(flywheel_persona_id: str) -> str:
        mapping = {
            "total_beginner": "impatient_newcomer",
            "cozy_explorer": "curious_explorer",
            "combat_minmaxer": "combat_tryhard",
            "speedrunner_racer": "curious_explorer",
            "social_butterfly": "impatient_newcomer",
            "polyglot_learner": "impatient_newcomer",
            "startup_founder": "impatient_newcomer",
            "world_cocreator": "curious_explorer",
            "economy_trader": "curious_explorer",
            "skeptical_aaa_critic": "combat_tryhard",
            "lore_story_buff": "lore_enthusiast",
            "accessibility_first": "impatient_newcomer",
            "mobile_low_bandwidth": "impatient_newcomer",
            "stealth_physics_tester": "combat_tryhard",
            "late_night_chill": "curious_explorer",
            "completionist_collector": "lore_enthusiast",
            "impatient_3sec_tester": "impatient_newcomer",
            "returning_day2_player": "curious_explorer",
            "adversarial_redteamer": "combat_tryhard",
            "indie_world_creator": "curious_explorer",
        }
        return mapping.get(flywheel_persona_id, "curious_explorer")

    def _run_indie_creator_godmode_audit(self, world_id: str) -> Dict[str, Any]:
        """Real God Mode playtest loop for the indie_world_creator Mel.

        Exercises genuine ``GodModeOpsStore`` operations end to end:
        (a) creator-owner snapshot exposes growth_lab / confused_player_radar / incident_queue tabs,
        (b) recruit + revoke a temporary AI Guardian audit bot,
        (c) a plain ``member`` actor gets 403 on ``rollback_circuit_breaker``,
        (d) ``spawn_waypoint_beacon``, ``holiday_liveops``, and
            ``save_world_snapshot`` execute with audit receipts.

        Uses the live GodModeOpsStore DB when available; falls back to a temp
        DB for hermetic runs (``call_live=False`` / self-test).
        """
        audit_bot_id = "mel_creator_audit_bot"
        member_id = "mel_creator_member_probe"
        result: Dict[str, Any] = {
            "ok": False, "world_id": str(world_id), "checks": {}, "steps": [], "errors": [],
        }
        try:
            from cereworld_god_mode_ops import (  # noqa: E402
                DEFAULT_DB_PATH as GODMODE_DB,
                GodModeOpsStore,
            )
        except Exception as exc:
            result["errors"].append(f"god_mode_ops import failed: {str(exc)[:160]}")
            self._log_indie_godmode_feedback(world_id, result)
            return result

        db_path = GODMODE_DB
        if not self.call_live:
            try:
                db_path = Path(tempfile.mkdtemp(prefix="mel20_godmode_audit_")) / "god_mode_rbac.sqlite3"
            except Exception:
                pass
        try:
            store = GodModeOpsStore(db_path=db_path)
        except Exception as exc:
            # Live DB unreachable (e.g. missing volume in a sandbox): fall back to temp DB
            try:
                db_path = Path(tempfile.mkdtemp(prefix="mel20_godmode_audit_")) / "god_mode_rbac.sqlite3"
                store = GodModeOpsStore(db_path=db_path)
            except Exception as exc2:
                result["errors"].append(f"godmode store init failed: {str(exc2)[:160]}")
                self._log_indie_godmode_feedback(world_id, result)
                return result

        try:
            # (a) Creator-owner God Mode snapshot: required tabs present
            store.ensure_owner(str(world_id), "creator_owner")
            snap = store.get_god_mode_snapshot(str(world_id), "creator_owner")
            tabs = set(str(t) for t in (snap.get("tabs") or []))
            # "growth_lab" surfaces on the snapshot as the economy/liveops events block;
            # confused_player_radar and incident_queue are the RBAC-gated panel keys.
            has_growth_lab = "economy_events" in snap or "growth_lab" in tabs
            has_radar = "confused_player_radar" in snap or "confused_player_radar" in tabs
            has_incidents = "incidents" in snap or "incident_queue" in tabs
            result["checks"]["owner_snapshot_tabs"] = bool(has_growth_lab and has_radar and has_incidents)
            result["steps"].append({
                "step": "get_god_mode_snapshot", "actor": "creator_owner",
                "tabs": sorted(tabs), "growth_lab": has_growth_lab,
                "confused_player_radar": has_radar, "incident_queue": has_incidents,
            })

            # (b) Recruit + revoke the temporary AI Guardian audit bot
            recruit = store.recruit_moderator(
                str(world_id), "creator_owner", audit_bot_id, "guardian",
                "ai_agent", "Mel Creator Audit Bot",
            )
            result["checks"]["recruit_ai_guardian"] = bool(recruit.get("ok"))
            revoke = store.revoke_moderator(str(world_id), "creator_owner", audit_bot_id)
            after_revoke = store.get_actor_role(str(world_id), audit_bot_id)
            result["checks"]["revoke_ai_guardian"] = bool(
                revoke.get("ok") and after_revoke.get("role") == "mortal"
            )
            result["steps"].append({
                "step": "recruit_revoke_guardian", "bot": audit_bot_id,
                "recruited": bool(recruit.get("ok")), "revoked": bool(revoke.get("ok")),
                "post_revoke_role": after_revoke.get("role"),
            })

            # (c) A plain "member" (no moderator row) is refused 403 on rollback
            rollback = store.execute_action(
                str(world_id), member_id, "rollback_circuit_breaker",
                params={"circuit": "creator_build_pipeline"},
            )
            result["checks"]["member_rollback_403"] = int(rollback.get("status", 0)) == 403
            result["steps"].append({
                "step": "member_forbidden_rollback", "member": member_id,
                "action": "rollback_circuit_breaker", "status": rollback.get("status"),
            })

            # (d) Genuine owner-only live-ops actions with audit receipts
            beacon = store.execute_action(
                str(world_id), "creator_owner", "spawn_waypoint_beacon",
                "player_newbie", {"zone": "creator_jam_alley"},
            )
            liveops = store.execute_action(
                str(world_id), "creator_owner", "holiday_liveops",
                params={"event": "creator_jam", "fatigue_guard": "DragonNet CATE"},
            )
            snapshot_save = store.execute_action(
                str(world_id), "creator_owner", "save_world_snapshot",
                params={"slot": "pre_jam_ship", "note": "indie_world_creator godmode audit"},
            )
            for label, res in (
                ("spawn_waypoint_beacon", beacon),
                ("holiday_liveops", liveops),
                ("save_world_snapshot", snapshot_save),
            ):
                ok_step = bool(res.get("ok")) and int(res.get("status", 0)) == 200
                result["checks"][f"owner_{label}"] = ok_step
                result["steps"].append({
                    "step": label, "status": res.get("status"), "outcome": res.get("outcome"),
                    "audit_hash": str(res.get("audit_hash", ""))[:16],
                })

            # (e) SaaS PM God Mode platform checks: Revenue/Cohorts, Trust/Safety,
            #     Staging/Canary PR flow, Scheduled Drops, Polyglot Megaphone & Art Builder RBAC
            has_rev = "revenue_cohorts" in tabs and isinstance(snap.get("revenue_cohorts"), dict)
            has_ts = "trust_safety" in tabs and isinstance(snap.get("trust_safety"), dict)
            result["checks"]["owner_pm_tabs"] = bool(has_rev and has_ts)

            inv = store.execute_action(
                str(world_id), "creator_owner", "create_team_invite",
                params={"target_handle": "mel_builder_probe", "role": "art_builder"},
            )
            result["checks"]["owner_create_team_invite"] = bool(inv.get("ok") and int(inv.get("status", 0)) == 200)

            builder_id = "mel_builder_probe"
            store.recruit_moderator(str(world_id), "creator_owner", builder_id, "art_builder", "ai_agent", "Mel Art Builder Probe")
            draft = store.execute_action(
                str(world_id), builder_id, "create_draft_edit",
                params={"summary": "Add lantern archway near spawn"},
            )
            builder_promote = store.execute_action(
                str(world_id), builder_id, "promote_canary", params={"rollout_pct": 10},
            )
            result["checks"]["art_builder_draft_ok"] = bool(draft.get("ok") and int(draft.get("status", 0)) == 200)
            result["checks"]["art_builder_promote_403"] = int(builder_promote.get("status", 0)) == 403
            store.revoke_moderator(str(world_id), "creator_owner", builder_id)

            approve = store.execute_action(str(world_id), "creator_owner", "approve_cobuilder_edit", params={})
            c10 = store.execute_action(str(world_id), "creator_owner", "promote_canary", params={"rollout_pct": 10})
            c100 = store.execute_action(str(world_id), "creator_owner", "promote_canary", params={"rollout_pct": 100})
            sched = store.execute_action(
                str(world_id), "creator_owner", "schedule_drop",
                params={"title": "Diwali Lantern Fest", "event_type": "holiday_drop",
                        "start_utc": "2026-12-20T18:00:00Z", "end_utc": "2026-12-22T23:59:00Z", "pre_announce_hours": 24},
            )
            bcast = store.execute_action(
                str(world_id), "creator_owner", "broadcast_megaphone",
                params={"message": "Live event starts at the North Arch in 2 min!", "speak_herald": True, "polyglot": True},
            )
            ts_upd = store.execute_action(
                str(world_id), "creator_owner", "update_trust_safety",
                params={"age_tier": "Teen", "voice_policy": "Verified", "prompt_guard_strictness": 0.90},
            )
            freeze1 = store.execute_action(str(world_id), "creator_owner", "toggle_freeze_chat", params={})
            freeze2 = store.execute_action(str(world_id), "creator_owner", "toggle_freeze_chat", params={})
            for pm_label, pm_res in (
                ("approve_cobuilder_edit", approve),
                ("promote_canary_10", c10),
                ("promote_canary_100", c100),
                ("schedule_drop", sched),
                ("broadcast_megaphone", bcast),
                ("update_trust_safety", ts_upd),
                ("toggle_freeze_chat", freeze1),
                ("unfreeze_chat", freeze2),
            ):
                result["checks"][f"owner_{pm_label}"] = bool(pm_res.get("ok") and int(pm_res.get("status", 0)) == 200)

            chain_ok, n_entries = store.verify_audit_chain()
            result["checks"]["audit_chain_intact"] = bool(chain_ok)
            result["audit_entries"] = int(n_entries)
            result["ok"] = all(bool(v) for v in result["checks"].values())
        except Exception as exc:
            result["errors"].append(str(exc)[:200])
            result["ok"] = False

        self._log_indie_godmode_feedback(str(world_id), result)
        return result

    def _log_indie_godmode_feedback(self, world_id: str, audit: Dict[str, Any]) -> None:
        """Persist one crisp mel20_indie_world_creator godmode-audit feedback row + memory."""
        ts = now_iso()
        failed = sorted(k for k, v in (audit.get("checks") or {}).items() if not v)
        text = (
            f"mel20_indie_world_creator godmode_audit world={world_id} ok={bool(audit.get('ok'))} "
            f"checks_passed={len(audit.get('checks') or {}) - len(failed)}/{len(audit.get('checks') or {})} "
            + (f"failed={','.join(failed[:6])}" if failed else "all_godmode_ops_verified")
        )
        try:
            self.store.add_feedback({
                "mel_id": "mel20_indie_world_creator",
                "persona_id": "indie_world_creator",
                "world_id": world_id, "level": 0, "emotion": "curious",
                "channel": "godmode_creator_audit", "category": "godmode_audit",
                "text": text, "missing_content_flag": 0, "created_at": ts,
            })
        except Exception:
            pass
        if AUTOBIO_OK and MelAutobiographicalMemory is not None:
            try:
                MelAutobiographicalMemory().record_episode(
                    mel_persona="indie_world_creator",
                    world_id=world_id,
                    source_system="mel_20_flywheel",
                    category="godmode_creator_audit",
                    summary=text[:260],
                    sentiment=0.65 if audit.get("ok") else -0.45,
                    tags=("godmode", "creator_audit", "rbac"),
                    dedupe_key=f"godmode_audit_{world_id}_{ts[:13]}",
                )
            except Exception:
                pass

    def _run_live_chrome_spotlight(self, cycle_num: int, target_dir: Path) -> Optional[Dict[str, Any]]:
        """Rotating 18s live Chrome + VLA + VLM spotlight exploration for 1 Mel per digest cycle."""
        try:
            sessions = self.store.get_sessions()
            if not sessions:
                return None
            session = sessions[cycle_num % len(sessions)]
            world_id = str(session.get("world_id") or ALL_8_WORLDS[0])
            persona_id = str(session.get("persona_id") or "curious_explorer")
            mel_id = str(session.get("mel_id") or f"mel20_{persona_id}")
            mapped = self._map_persona_for_playtest(persona_id)
            from cereworld_mel_innervoice_playtester import run_mel_playtest
            report = run_mel_playtest(
                world_id=world_id,
                persona_id=mapped,
                duration_s=18.0,
                router_url=self.router_url,
                out_dir=target_dir / f"spotlight_cycle_{cycle_num}",
                dry_run=False,
                harvest_rlvr=True,
            )
            timeline = report.get("timeline") or []
            ts = now_iso()
            for step in timeline:
                txt = str(step.get("thought") or "").strip()
                if txt:
                    self.store.add_feedback({
                        "mel_id": mel_id, "persona_id": persona_id,
                        "world_id": world_id, "level": int(session.get("level", 0)),
                        "emotion": str(step.get("emotion") or "neutral"),
                        "channel": "live_chrome_vlm_spotlight", "category": "live_exploration",
                        "text": txt[:400], "missing_content_flag": 0, "created_at": ts,
                    })
            return {
                "ok": True, "cycle_num": cycle_num, "mel_id": mel_id,
                "world_id": world_id, "persona_id": persona_id, "mapped_persona": mapped,
                "thought_count": len(timeline), "dominant_emotion": report.get("dominant_emotion", "neutral"),
            }
        except Exception as exc:
            return {"ok": False, "cycle_num": cycle_num, "error": str(exc)[:180]}

    def _harvest_digest_training(self, digest_doc: Dict[str, Any], target_dir: Path) -> Dict[str, Any]:
        council_path = target_dir / f"digest_cycle_{int(digest_doc['cycle_num'])}_council_report.json"
        try:
            council_path.write_text(json.dumps(digest_doc.get("council", {}), indent=2), encoding="utf-8")
        except Exception as exc:
            return {"ok": False, "error": str(exc)[:180]}
        try:
            return harvest_all(council_report_path=council_path, fix_summary=f"20-Mel cycle {digest_doc['cycle_num']} multimodal digest")
        except Exception as exc:
            return {"ok": False, "error": str(exc)[:180]}

    def generate_10min_council_digest(
        self,
        cycle_num: int,
        call_live_council: bool = True,
        out_dir: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Generate and atomically publish the 10-minute flight recorder digest."""
        cycle_num = int(cycle_num)
        default_dir = Path(DEFAULT_ANALYTICS_DIR)
        target_dir = Path(out_dir) if out_dir is not None else Path(self.out_dir or default_dir)
        assert_safe_target(target_dir, "flywheel_digest_out_dir")
        assert_safe_target(target_dir / f"digest_cycle_{cycle_num}_sheet.jpg", "flywheel_contact_sheet")
        target_dir.mkdir(parents=True, exist_ok=True)

        sessions = self.store.get_sessions()
        window_start = time.time() - 600.0
        feedback = self.store.recent_feedback(window_start)
        missing_feedback = self.store.recent_missing_feedback(window_start)
        trades = self.store.recent_trades(time.time() - 600.0)
        surveys = self.store.all_rebirth_surveys()

        per_world: Dict[str, Any] = {}
        sessions_by_world: Dict[str, List[Dict[str, Any]]] = {wid: [] for wid in ALL_8_WORLDS}
        for row in sessions:
            wid = str(row.get("world_id", ""))
            sessions_by_world.setdefault(wid, []).append(row)
        for wid in ALL_8_WORLDS:
            world_sessions = sessions_by_world[wid]
            world_feedback = [row for row in feedback if str(row.get("world_id")) == wid]
            world_trades = [row for row in trades if str(row.get("world_id")) == wid]
            world_surveys = [row for row in surveys if str(row.get("world_id")) == wid]
            missing = [str(row.get("text", "")) for row in world_feedback if int(row.get("missing_content_flag") or 0) == 1]
            per_world[wid] = {
                "active_mels": len(world_sessions),
                "avg_level": round(sum(float(row.get("level", 0)) for row in world_sessions) / max(1, len(world_sessions)), 3),
                "avg_xp": round(sum(float(row.get("xp", 0)) for row in world_sessions) / max(1, len(world_sessions)), 2),
                "feedback_count": len(world_feedback),
                "thought_count": sum(1 for row in world_feedback if str(row.get("channel")) == "inner_voice"),
                "missing_content_count": len(missing),
                "missing_content_flags": missing[:8],
                "trade_count": len(world_trades),
                "rebirth_survey_count": len(world_surveys),
                "last_rebirth_avg_minutes": round(sum(float(row.get("duration_min", 0)) for row in world_surveys) / max(1, len(world_surveys)), 3),
                "spatial": self.world_spatial_stats(wid),
            }

        feedback_summary = [{
            "world_id": row.get("world_id"), "persona_id": row.get("persona_id"),
            "emotion": row.get("emotion"), "category": row.get("category"),
            "missing_content_flag": int(row.get("missing_content_flag") or 0),
            "text": str(row.get("text", ""))[:180],
        } for row in feedback[:80]]
        council_prompt = (
            f"Review CereWorld 20-Mel 1x real-time playtest digest cycle {cycle_num}. "
            "The image is an 8-world contact sheet. Assess visual consistency, player-progress clarity, "
            "friction/boredom risks, missing content, and the three highest-leverage fixes. "
            "Ground all claims only in the supplied image and data. Never recommend fake or accelerated XP. "
            f"Aggregated worlds: {json.dumps(per_world, sort_keys=True)[:5000]}. "
            f"Mel feedback/thoughts: {json.dumps(feedback_summary, sort_keys=True)[:7000]}."
        )

        sheet_path = self._build_digest_contact_sheet(cycle_num, target_dir)
        # The window covers everything up to digest publication (judging + audit
        # rows written during generation must land inside the digest window).
        window_start = time.time() - 600.0
        council: Dict[str, Any] = {
            "requested": bool(call_live_council),
            "status": "skipped",
            "judges": [],
            "prompt": council_prompt,
            "contact_sheet_path": str(sheet_path),
        }
        avg_score = 0.0
        if call_live_council:
            judges = self._call_live_council_judges(cycle_num, council_prompt, sheet_path, target_dir)
            scores: List[float] = []
            for judge in judges:
                if judge.get("ok"):
                    parsed_score = _clamp_score_0_10(judge.get("score_0_10"))
                    if parsed_score is None:
                        parsed_score = parse_council_score_0_10(str(judge.get("verdict", "")))
                    if parsed_score is not None:
                        judge["score_0_10"] = parsed_score
                        scores.append(parsed_score)
            council.update({
                "status": "ok" if any(j.get("ok") for j in judges) else "unavailable",
                "judges": judges,
                "successful_judges": sum(1 for j in judges if j.get("ok")),
            })
            avg_score = round(sum(scores) / len(scores), 2) if scores else 0.0

        digest_data: Dict[str, Any] = {
            "schema": SCHEMA,
            "digest_id": uuid.uuid4().hex,
            "cycle_num": cycle_num,
            "created_at": now_iso(),
            "worlds_covered": list(ALL_8_WORLDS),
            "active_mel_count": len(sessions),
            "feedback_window_s": 600,
            "p0_count": len(missing_feedback),
            "p1_count": sum(1 for row in feedback if str(row.get("channel")) == "feedback_ticket" and str(row.get("emotion", "")).lower() in ("frustration", "confusion", "boredom") and int(row.get("missing_content_flag") or 0) == 0),
            "trade_count": len(trades),
            "rebirth_survey_count": len(surveys),
            "avg_council_score": avg_score,
            "report_path": str(sheet_path),
            "per_world": per_world,
            "feedback_summary": feedback_summary,
            "recent_trades": trades[:80],
            "rebirth_surveys": surveys[:80],
            "council": council,
        }

        add_digest = getattr(self.store, "add_council_digest", None)
        if callable(add_digest):
            add_digest(digest_data)
        elif hasattr(self.store, "add_digest"):
            self.store.add_digest({
                "digest_id": digest_data["digest_id"],
                "cycle_num": cycle_num,
                "created_at": digest_data["created_at"],
                "worlds_covered": json.dumps(ALL_8_WORLDS),
                "p0_count": digest_data["p0_count"],
                "p1_count": digest_data["p1_count"],
                "avg_council_score": avg_score,
                "report_path": str(sheet_path),
            })
        else:
            with self.store._lock, self.store._conn:
                self.store._conn.execute(
                    """INSERT INTO council_digests (digest_id, cycle_num, created_at, worlds_covered,
                           p0_count, p1_count, avg_council_score, report_path)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                       ON CONFLICT(digest_id) DO UPDATE SET cycle_num=excluded.cycle_num,
                           created_at=excluded.created_at, worlds_covered=excluded.worlds_covered,
                           p0_count=excluded.p0_count, p1_count=excluded.p1_count,
                           avg_council_score=excluded.avg_council_score, report_path=excluded.report_path""",
                    (digest_data["digest_id"], cycle_num, digest_data["created_at"], json.dumps(ALL_8_WORLDS),
                     digest_data["p0_count"], digest_data["p1_count"], avg_score, str(sheet_path)),
                )

        cycle_path = target_dir / f"digest_cycle_{cycle_num}.json"
        latest_path = target_dir / "latest_digest.json"
        worldbench_path = target_dir / "worldbench_mel_input.json"

        digest_data["trainloop_harvest"] = self._harvest_digest_training(digest_data, target_dir)

        # Upgrade #7: real God Mode playtest loop for the indie_world_creator Mel
        try:
            indie_audit = self._run_indie_creator_godmode_audit(str(ALL_8_WORLDS[cycle_num % len(ALL_8_WORLDS)]))
        except Exception as exc:
            indie_audit = {"ok": False, "error": str(exc)[:160]}
        digest_data["godmode_creator_audit"] = indie_audit
        # Re-anchor the window so audit rows written during generation count
        window_start = time.time() - 600.0

        if call_live_council and self.call_live:
            spotlight = self._run_live_chrome_spotlight(cycle_num, target_dir)
            if spotlight:
                digest_data["chrome_spotlight"] = spotlight
            if AUTOBIO_OK and MelAutobiographicalMemory is not None:
                try:
                    MelAutobiographicalMemory().sync_from_world_stores(flywheel_db=self.store.db_path)
                except Exception:
                    pass
            # Closed Loops 2, 3, 5: Council SFT/DPO/Lift, Flow Director priors, Human-vs-Mel reality gap
            try:
                from cereworld_mel_closed_loops import (
                    compute_human_vs_mel_reality_gap,
                    harvest_council_digest_training,
                    sync_playtest_to_flow_director,
                )
                prev_digest = None
                prev_path = target_dir / f"digest_cycle_{cycle_num - 1}.json"
                if cycle_num > 1 and prev_path.is_file():
                    prev_digest = json.loads(prev_path.read_text(encoding="utf-8"))
                digest_data["closed_loops"] = {
                    "loop2_council_harvest": harvest_council_digest_training(digest_data, council, prev_digest=prev_digest),
                    "loop3_flow_director": sync_playtest_to_flow_director(flywheel_db=self.store.db_path),
                    "loop5_reality_gap": compute_human_vs_mel_reality_gap(mel_db=self.store.db_path),
                    "auto_retrain": run_threshold_auto_retrain(dry_run=not call_live_council),
                }
            except Exception:
                pass
        else:
            # Even without a live council, the retrain gate is evaluated in
            # read-only dry-run mode so the digest always records retrain state.
            digest_data["closed_loops"] = {
                "auto_retrain": run_threshold_auto_retrain(dry_run=True),
            }
        digest_data["output_paths"] = {
            "digest": str(cycle_path), "latest": str(latest_path), "worldbench": str(worldbench_path),
        }

        # Publish atomically only after every enrichment (trainloop harvest,
        # godmode creator audit, closed loops) has been folded into digest_data.
        digest_json = json.dumps(digest_data, indent=2, sort_keys=True)
        tmp_cycle = cycle_path.with_suffix(cycle_path.suffix + f".{uuid.uuid4().hex}.tmp")
        tmp_cycle.write_text(digest_json, encoding="utf-8")
        tmp_cycle.replace(cycle_path)
        tmp_cycle = latest_path.with_suffix(latest_path.suffix + f".{uuid.uuid4().hex}.tmp")
        tmp_cycle.write_text(digest_json, encoding="utf-8")
        tmp_cycle.replace(latest_path)
        worldbench_input = {
            "schema": "cereworld.worldbench.mel_input.v1",
            "source_digest_id": digest_data["digest_id"],
            "cycle_num": cycle_num,
            "created_at": digest_data["created_at"],
            "contact_sheet": str(sheet_path),
            "per_world": per_world,
            "feedback_summary": feedback_summary,
            "council": council,
        }
        tmp_worldbench = worldbench_path.with_suffix(worldbench_path.suffix + f".{uuid.uuid4().hex}.tmp")
        tmp_worldbench.write_text(json.dumps(worldbench_input, indent=2, sort_keys=True), encoding="utf-8")
        tmp_worldbench.replace(worldbench_path)
        return {
            "ok": True,
            "schema": SCHEMA,
            "cycle_num": cycle_num,
            "digest_id": digest_data["digest_id"],
            "sheet_path": str(sheet_path),
            "digest_path": str(cycle_path),
            "latest_path": str(latest_path),
            "worldbench_path": str(worldbench_path),
            "council_status": council.get("status", "skipped"),
            "summary": digest_data,
        }

    def run_self_test(self) -> Dict[str, Any]:
        """Run hermetic assertions for personas, XP pacing, rebirth, and digest output."""
        with tempfile.TemporaryDirectory(prefix="cereworld_20mel_st_") as td:
            store = FlywheelStore(":memory:")
            out_dir = Path(td)
            engine = FlywheelEngine(store, call_live=False, out_dir=out_dir)

            assert len(MEL_20_PERSONAS) == 20
            assert {spec.home_world_idx for spec in MEL_20_PERSONAS} == set(range(len(ALL_8_WORLDS)))

            # Validate the documented ~22 XP/min progression against exact thresholds.
            # A stable 22 XP/min reaches Lv.3 in ~12 min, Lv.10 in ~51 min, and
            # Lv.20 in ~143.6 min.
            sample_delta = {
                "movement_speed": 0.7, "stuck_duration_s": 0.0, "hud_quest_sync_delta": 0.8,
                "visual_frame_novelty": 0.08, "new_landmark": True, "dwell_without_discovery_s": 0.5,
                "combat_hits": 0, "loot_events": 0, "console_errors": 0, "npc_dialogue": 1,
                "world_id": ALL_8_WORLDS[0],
            }
            first_persona = to_playtester_persona(MEL_20_PERSONAS[0])
            xp_per_minute = engine._earned_xp(first_persona, sample_delta, 60.0)
            assert 18 <= xp_per_minute <= 28
            assert MAX_LEVEL == 20
            assert 10 <= LV_XP_THRESHOLDS[3] / 22.0 <= 15
            assert 45 <= LV_XP_THRESHOLDS[10] / 22.0 <= 60
            assert 110 <= LV_XP_THRESHOLDS[20] / 22.0 <= 160

            pre_tick = {row["mel_id"]: row for row in store.get_sessions()}
            tick_result = engine.tick(15.0)
            assert tick_result["mels_advanced"] == 20
            post_tick = {row["mel_id"]: row for row in store.get_sessions()}
            assert any(post_tick[mid]["xp"] > pre_tick[mid]["xp"] for mid in pre_tick)
            assert set(post_tick) == {f"mel20_{spec.persona_id}" for spec in MEL_20_PERSONAS}
            assert {row["world_id"] for row in post_tick.values()} & set(ALL_8_WORLDS)

            engine._execute_mel_to_mel_trades()

            target_id = "mel20_total_beginner"
            target = next(row for row in store.get_sessions() if row["mel_id"] == target_id)
            before_world = str(target["world_id"])
            target["xp"] = LV_XP_THRESHOLDS[MAX_LEVEL]
            target["level"] = MAX_LEVEL
            store.upsert_session(target)
            rebirth_result = engine.tick(0.0)
            rebirth = next((item for item in rebirth_result["rebirths"] if item["mel_id"] == target_id), None)
            assert rebirth is not None
            reset = next(row for row in store.get_sessions() if row["mel_id"] == target_id)
            assert int(reset["xp"]) == 0 and int(reset["level"]) == 0
            assert int(reset["run_number"]) == int(target["run_number"]) + 1
            assert str(reset["world_id"]) != before_world
            surveys = store.all_rebirth_surveys()
            assert surveys and surveys[-1]["mel_id"] == target_id
            assert int(surveys[-1]["final_level"]) == MAX_LEVEL == 20

            digest = engine.generate_10min_council_digest(
                cycle_num=1, call_live_council=False, out_dir=out_dir
            )
            assert digest["ok"] is True
            required = [
                out_dir / "digest_cycle_1_sheet.jpg",
                out_dir / "digest_cycle_1.json",
                out_dir / "latest_digest.json",
                out_dir / "worldbench_mel_input.json",
            ]
            assert all(path.is_file() for path in required)
            assert required[0].read_bytes()[:2] == b"\xff\xd8"
            assert json.loads((out_dir / "latest_digest.json").read_text())["active_mel_count"] == 20
            assert json.loads((out_dir / "worldbench_mel_input.json").read_text())["cycle_num"] == 1

            # ── Spotlight fullres frame resolution ──
            # When WAVE3_AUDIT_DIR exists, verify that _find_spotlight_fullres_frame
            # can locate the 'aethergate_frontier' frame (real or gracefully None).
            # When it doesn't exist, patch to a temp dir with a synthetic frame.
            import unittest.mock as _mock
            _spotlight_wid = "aethergate_frontier"
            if WAVE3_AUDIT_DIR.is_dir():
                _sframe, _sdetail = FlywheelEngine._find_spotlight_fullres_frame(_spotlight_wid, 1)
                # Either a real file was found, or None with a 'missing' detail
                if _sframe is not None:
                    assert _sframe.is_file(), (
                        f"_find_spotlight_fullres_frame returned non-file path: {_sframe}"
                    )
                    assert _sdetail, "detail string must not be empty"
            else:
                # No live audit dir — exercise with a temp directory
                with tempfile.TemporaryDirectory(prefix="cereworld_spotlight_st_") as _std:
                    _std_path = Path(_std)
                    _fake_frame = _std_path / f"{_spotlight_wid}_01_arrival.jpg"
                    _fake_frame.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 32)  # minimal JPEG magic
                    with _mock.patch.dict(globals(), {"WAVE3_AUDIT_DIR": _std_path}):
                        _sframe2, _sdetail2 = FlywheelEngine._find_spotlight_fullres_frame(_spotlight_wid, 1)
                        assert _sframe2 is not None, (
                            "_find_spotlight_fullres_frame should find the rotated slot in a temp dir"
                        )
                        assert _sframe2.is_file()
                        assert "rotating_inengine" in _sdetail2, (
                            f"Expected rotating_inengine detail, got: {_sdetail2}"
                        )

            return {
                "schema": SCHEMA,
                "self_test_pass": True,
                "WrongAcc": 0,
                "checks": {
                    "persona_count": len(MEL_20_PERSONAS),
                    "worlds_covered": len(ALL_8_WORLDS),
                    "xp_per_minute": xp_per_minute,
                    "max_level": MAX_LEVEL,
                    "lv3_minutes_at_22xpm": round(LV_XP_THRESHOLDS[3] / 22.0, 2),
                    "lv10_minutes_at_22xpm": round(LV_XP_THRESHOLDS[10] / 22.0, 2),
                    "lv20_minutes_at_22xpm": round(LV_XP_THRESHOLDS[20] / 22.0, 2),
                    "rebirth_reset": True,
                    "digest_files": [path.name for path in required],
                },
            }

def run_once_digest() -> Dict[str, Any]:
    engine = FlywheelEngine(FlywheelStore(DEFAULT_DB_PATH), call_live=True, out_dir=Path(DEFAULT_ANALYTICS_DIR))
    tick = engine.tick(15.0)
    digest = engine.generate_10min_council_digest(cycle_num=1, call_live_council=True)
    return {
        "schema": SCHEMA,
        "ok": bool(tick.get("mels_advanced") == len(MEL_20_PERSONAS) and digest.get("ok")),
        "tick": {key: value for key, value in tick.items() if key != "rebirths"},
        "rebirth_count": len(tick.get("rebirths", [])),
        "digest": {key: value for key, value in digest.items() if key != "summary"},
    }


def run_daemon(tick_s: float, digest_interval_s: float, max_cycles: int) -> int:
    if tick_s <= 0 or digest_interval_s <= 0 or max_cycles < 0:
        raise ValueError("tick_s and digest_interval_s must be positive; max_cycles must be nonnegative")
    engine = FlywheelEngine(FlywheelStore(DEFAULT_DB_PATH), call_live=True, out_dir=Path(DEFAULT_ANALYTICS_DIR))
    cycle = 0
    last_tick = time.monotonic()
    next_digest = last_tick + digest_interval_s
    while True:
        now = time.monotonic()
        if now - last_tick >= tick_s:
            engine.tick(now - last_tick)
            last_tick = time.monotonic()
        if time.monotonic() >= next_digest:
            cycle += 1
            digest = engine.generate_10min_council_digest(
                cycle_num=cycle, call_live_council=True
            )
            print(json.dumps({
                "schema": SCHEMA, "event": "digest", "cycle_num": cycle,
                "digest_path": digest.get("digest_path"), "council_status": digest.get("council_status"),
                "ts": now_iso(),
            }), flush=True)
            next_digest = time.monotonic() + digest_interval_s
        if max_cycles and cycle >= max_cycles:
            return 0
        time.sleep(min(tick_s, max(0.0, next_digest - time.monotonic())))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Continuous 1x-Real-Time 20-Mel Multi-World Playtest Flywheel")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--self-test", action="store_true")
    modes.add_argument("--run-once-digest", action="store_true")
    modes.add_argument("--run-daemon", action="store_true")
    parser.add_argument("--digest-interval-s", type=float, default=DIGEST_INTERVAL_S)
    parser.add_argument("--tick-s", type=float, default=TICK_S)
    parser.add_argument("--max-cycles", type=int, default=0)
    args = parser.parse_args(argv)

    if args.self_test:
        result = FlywheelEngine(FlywheelStore(":memory:")).run_self_test()
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result.get("self_test_pass") is True and result.get("WrongAcc") == 0 else 1
    if args.run_once_digest:
        result = run_once_digest()
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result.get("ok") else 1
    return run_daemon(args.tick_s, args.digest_interval_s, args.max_cycles)

if __name__ == "__main__":
    sys.exit(main())
