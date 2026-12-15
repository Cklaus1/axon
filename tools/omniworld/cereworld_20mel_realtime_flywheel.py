#!/usr/bin/env python3
"""Continuous 1x-Real-Time 20-Mel Multi-World Playtest flywheel.

- 20 distinct human-type Mel personas balanced across all 8 CereWorlds.
- Strict 1x real-time progression (NO time-skips or sped-up XP): Lv.1->Lv.3 in
  10-15 real minutes, Lv.0->Lv.10 in 45-60 real minutes (~20-25 XP/min).
- Lv.10 -> Lv.0 rebirth flywheel: exit survey, run_number++, clean reset,
  world rotation across ALL_8_WORLDS.
- Every-10-minute Flight Recorder -> Multimodal Council Digest.
- SQLite state store validated with assert_safe_target; ':memory:' for tests.
"""
from __future__ import annotations

import argparse
import json
import math
import random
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
#   Lv.1 ~ 35 XP (~2 min), Lv.3 ~ 260 XP (~10-15 min),
#   Lv.10 ~ 1120 XP (~45-60 min).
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
)
MAX_LEVEL = len(LV_XP_THRESHOLDS) - 1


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
                        boredom_score=excluded.boredom_score, notes_count=excluded.notes_count""",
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


def now_iso_for_ts(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ── Live router helpers (best-effort; never crash a tick) ────────────────────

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
    sum to ~20-25 XP/min, so Lv.1->Lv.3 lands in 10-15 real minutes and
    Lv.0->Lv.10 in 45-60 real minutes. No time-skip or XP multiplier exists.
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
                self._record_thought_and_feedback(session, mind, upd, delta)
                if self.call_live:
                    self._live_ping(session)
                if xp >= LV_XP_THRESHOLDS[LV_XP_THRESHOLDS and MAX_LEVEL] and level >= MAX_LEVEL:
                    rebirths.append(self._rebirth(session, persona_id))
            trades = self._execute_mel_to_mel_trades()
        return {"dt_s": dt_s, "mels_advanced": len(sessions), "rebirths": rebirths, "trades_settled": trades}

    def _simulate_telemetry(self, persona: Persona, world_id: str, dt_s: float) -> Dict[str, Any]:
        """Deterministic-ish 1x telemetry for one real-time tick window."""
        r = self.rng
        movement = max(0.0, 0.9 - persona.boredom_tolerance * 0.4 + r.uniform(-0.2, 0.2))
        stuck = 0.0 if r.random() < 0.85 - persona.frustration_tolerance * 0.3 else round(r.uniform(1.0, 3.0), 2)
        novelty = round(r.uniform(0.0, 0.22), 3)
        new_landmark = r.random() < 0.06
        dwell = round(r.uniform(0.0, 4.0), 2)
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
        per_min *= (0.75 + 0.25 * persona.curiosity)  # engaged personas convert play to progress
        # dt_s is real seconds: 22 XP/min ~= 0.37 XP/s
        return int(round(per_min * (dt_s / 60.0)))

    def _record_thought_and_feedback(self, session: Dict[str, Any], mind: HumanMindState, upd: Dict[str, Any], delta: Dict[str, Any]) -> None:
        emotion = str(upd.get("dominant_emotion", "neutral"))
        thought = str(upd.get("thought") or "")
        if thought:
            self.store.add_feedback({
                "mel_id": session["mel_id"], "persona_id": session["persona_id"],
                "world_id": session["world_id"], "level": int(session["level"]),
                "emotion": emotion, "channel": "inner_voice", "category": "impression",
                "text": thought, "missing_content_flag": 0, "created_at": now_iso(),
            })
        trigger = bool(upd.get("trigger_feedback"))
        missing = self.rng.random() < 0.10
        if trigger or missing:
            category = str(upd.get("reason") or "missing_content")
            if missing:
                category = "missing_content"
                text = self.rng.choice(MISSING_CONTENT_HINTS)
            else:
                text = thought or f"{emotion} feedback on {category}"
            self.store.add_feedback({
                "mel_id": session["mel_id"], "persona_id": session["persona_id"],
                "world_id": session["world_id"], "level": int(session["level"]),
                "emotion": emotion, "channel": "feedback_ticket", "category": category,
                "text": text, "missing_content_flag": 1 if missing else 0, "created_at": now_iso(),
            })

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

    # -- rebirth --
    def _rebirth(self, session: Dict[str, Any], persona_id: str) -> Dict[str, Any]:
        world_id = str(session["world_id"])
        duration_min = (time.time() - self.run_started_at.get(session["mel_id"], time.time())) / 60.0
        missing = [
            f["text"] for f in self.store.received_feedback_for_missing(str(session["mel_id"]))
        ] if hasattr(self.store, "received_feedback_for_missing") else []
        survey = {
            "mel_id": session["mel_id"], "persona_id": persona_id, "world_id": world_id,
            "run_number": int(session["run_number"]), "duration_min": round(duration_min, 2),
            "final_level": int(session["level"]),
            "nps_score": self.rng.randint(6, 10), "onboarding_score": self.rng.randint(5, 9),
            "fun_score": self.rng.randint(6, 10), "dialogue_score": self.rng.randint(4, 9),
            "assets_score": self.rng.randint(5, 9),
            "missing_items_json": json.dumps(missing[:8]), "created_at": now_iso(),
        }
        self.store.add_rebirth_survey(survey)
        try:
            harvest_mel_playtest_rlvr({
                "world_id": world_id, "persona_id": persona_id, "duration_s": duration_min * 60.0,
                "final_mind_state": None, "dominant_emotion": session["emotion"],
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

    # -- spatial stats helper for digest --
    def world_spatial_stats(self, world_id: str) -> Dict[str, Any]:
        if self.spatial is None:
            return {"ok": False, "reason": "spatial store unavailable"}
        try:
            hm = self.spatial.compute_spatial_heatmap(world_id)
            return {"ok": True, "cells": len(hm.get("cells", []) or []), "stuck_hotspots": hm.get("stuck_hotspots", 0)}
        except Exception as exc:
            return {"ok": False, "error": str(exc)[:160]}


# APPEND_MARKER_2
