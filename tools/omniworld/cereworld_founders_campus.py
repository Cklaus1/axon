#!/usr/bin/env python3
"""World #7: `founders_campus` (Venture City) + Inverted Zoom/Teams 3D Spatial Conference Engine.

Sunlit SF-meets-Miami waterfront modern campus where startup founders, investors,
and mentors meet in 3D space:
  - Demo Day Auditorium: giant 12m x 6.5m 3D pitch screen (live WebRTC VideoTexture
    screen-share), stage podium, 60-seat amphitheater, pitch timer, live reactions
    (clap/raise_hand/fire/invest_interest), and investor intro cards.
  - Customizable Founder Studios (studio_alpha..delta): glass offices editable via
    God Mode with natural walk-up spatial proximity audio.
  - Soundproof Glass Mentor Pods (pod_north, pod_south, pod_waterfront): strict
    acoustic isolation (1.0 inside same pod, 0.0 across pod walls) + shared
    whiteboards + persistent SQLite meeting notes & action items.
  - Waterfront Boulevard & Rooftop Lounge: sunlit promenade, spatial radio, and
    drivable EV/coupe spawns for after-hours cruising.
  - Matrix Construct Lobby: instant teleport portals to all 6 other CereWorld biomes.
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cereworld_aaa_youtube_study_library import assert_safe_target  # noqa: E402

SCHEMA = "cereworld.founders_campus.v1"
DEFAULT_CAMPUS_DB = Path("/var/lib/axon-forge/telemetry/cereworld_founders_campus.sqlite3")

CAMPUS_BLUEPRINT: Dict[str, Any] = {
    "world_id": "founders_campus",
    "display_name": "Venture City — Founders Campus",
    "atmosphere": "sunlit_waterfront_modern",
    "districts": {
        "demo_day_auditorium": {
            "zone_id": "demo_day_auditorium",
            "center": (0.0, 0.0, -24.0),
            "screen_size_m": (12.0, 6.5),
            "screen_pos": (0.0, 4.2, -32.0),
            "podium_pos": (0.0, 0.8, -28.0),
            "seat_capacity": 60,
            "webrtc_video_texture_supported": True,
            "polyglot_babel_enabled": True,
        },
        "founder_studios": [
            {"zone_id": "studio_alpha", "label": "Studio Alpha (AI Infra)", "center": (-18.0, 0.0, -6.0), "editable_god_mode": True},
            {"zone_id": "studio_beta", "label": "Studio Beta (Robotics)", "center": (-18.0, 0.0, 8.0), "editable_god_mode": True},
            {"zone_id": "studio_gamma", "label": "Studio Gamma (Bio/Climate)", "center": (18.0, 0.0, -6.0), "editable_god_mode": True},
            {"zone_id": "studio_delta", "label": "Studio Delta (Consumer 3D)", "center": (18.0, 0.0, 8.0), "editable_god_mode": True},
        ],
        "mentor_pods": [
            {"zone_id": "pod_north", "label": "Mentor Pod North", "center": (-8.0, 0.0, 14.0), "soundproof": True, "whiteboard": True},
            {"zone_id": "pod_south", "label": "Mentor Pod South", "center": (0.0, 0.0, 14.0), "soundproof": True, "whiteboard": True},
            {"zone_id": "pod_waterfront", "label": "Mentor Pod Waterfront", "center": (8.0, 0.0, 14.0), "soundproof": True, "whiteboard": True},
        ],
        "waterfront_boulevard": {
            "zone_id": "waterfront_boulevard",
            "center": (0.0, 0.0, 32.0),
            "rooftop_lounge_pos": (0.0, 8.5, 22.0),
            "spatial_radio_station": "harbor_lofi_88",
            "ev_spawns": [(-10.0, 0.0, 30.0), (10.0, 0.0, 30.0)],
        },
        "matrix_construct_lobby": {
            "zone_id": "matrix_construct_lobby",
            "center": (0.0, 0.0, 0.0),
            "portals": [
                {"id": "mx_aethergate", "target": "aethergate_frontier", "label": "Aethergate Frontier", "pos": (-6.0, 0.0, -2.0)},
                {"id": "mx_neon", "target": "neon_harbor", "label": "Neon Harbor (Cyber)", "pos": (-3.6, 0.0, -3.5)},
                {"id": "mx_speedway", "target": "sunset_speedway", "label": "Sunset Speedway", "pos": (-1.2, 0.0, -4.2)},
                {"id": "mx_zen", "target": "zen_sanctuary", "label": "Zen Sanctuary", "pos": (1.2, 0.0, -4.2)},
                {"id": "mx_catacombs", "target": "sunken_catacombs", "label": "Sunken Catacombs", "pos": (3.6, 0.0, -3.5)},
                {"id": "mx_taste", "target": "taste_arena", "label": "Taste Arena", "pos": (6.0, 0.0, -2.0)},
            ],
        },
    },
}

VALID_REACTIONS = frozenset({"clap", "raise_hand", "fire", "invest_interest"})


def _is_soundproof_pod(zone_id: str) -> bool:
    return str(zone_id or "").strip().lower().startswith("pod_")


def compute_conference_audio_matrix(
    participants: Sequence[Dict[str, Any]],
    *,
    full_clarity_m: float = 2.5,
    max_audible_m: float = 10.0,
) -> Dict[str, Dict[str, float]]:
    """Compute N x N spatial audio gain matrix enforcing soundproof pods, stage broadcast, and open proximity fade."""
    matrix: Dict[str, Dict[str, float]] = {}
    for listener in participants:
        lid = str(listener["id"])
        l_pos = listener.get("pos") or (0.0, 0.0, 0.0)
        l_zone = str(listener.get("zone_id", "matrix_construct_lobby"))
        l_in_pod = _is_soundproof_pod(l_zone)
        row: Dict[str, float] = {}

        for speaker in participants:
            sid = str(speaker["id"])
            if sid == lid:
                continue
            if speaker.get("muted"):
                row[sid] = 0.0
                continue

            s_pos = speaker.get("pos") or (0.0, 0.0, 0.0)
            s_zone = str(speaker.get("zone_id", "matrix_construct_lobby"))
            s_in_pod = _is_soundproof_pod(s_zone)

            # 1. Strict Soundproof Pod Isolation Rule
            if l_in_pod or s_in_pod:
                row[sid] = 1.0 if (l_in_pod and s_in_pod and l_zone == s_zone) else 0.0
                continue

            # 2. Demo Day Auditorium Stage Broadcast Rule
            if speaker.get("is_on_stage") and s_zone == "demo_day_auditorium" and l_zone == "demo_day_auditorium":
                row[sid] = 1.0
                continue

            # 3. Open Space Spatial Proximity Fade (<=2.5m full clarity, 2.5..10m smooth fade, >10m silent)
            dist = math.sqrt(
                (float(l_pos[0]) - float(s_pos[0])) ** 2
                + (float(l_pos[1]) - float(s_pos[1])) ** 2
                + (float(l_pos[2]) - float(s_pos[2])) ** 2
            )
            if dist <= full_clarity_m:
                gain = 1.0
            elif dist >= max_audible_m:
                gain = 0.0
            else:
                t = (dist - full_clarity_m) / max(1.0e-5, max_audible_m - full_clarity_m)
                gain = (1.0 - t) ** 1.6
            row[sid] = round(gain, 4)

        matrix[lid] = row
    return matrix


class FoundersCampusStore:
    """SQLite-backed live 3D Conference, Demo Day, Investor Card & Mentor Notes engine."""

    def __init__(self, db_path: str | Path = DEFAULT_CAMPUS_DB) -> None:
        if str(db_path) != ":memory:":
            assert_safe_target(str(db_path), "founders_campus_db")
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db_path = str(db_path)
        self._conn = sqlite3.connect(self.db_path)
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS campus_participants (
                participant_id TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                role TEXT NOT NULL,
                preferred_lang TEXT NOT NULL,
                pos_json TEXT NOT NULL,
                zone_id TEXT NOT NULL,
                is_on_stage INTEGER NOT NULL DEFAULT 0,
                has_video INTEGER NOT NULL DEFAULT 0,
                has_screen_share INTEGER NOT NULL DEFAULT 0,
                muted INTEGER NOT NULL DEFAULT 0,
                updated_ts REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS demoday_pitches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                founder_id TEXT NOT NULL,
                startup_name TEXT NOT NULL,
                pitch_duration_s INTEGER NOT NULL,
                screen_share_active INTEGER NOT NULL,
                started_ts REAL NOT NULL,
                status TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS conference_reactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                participant_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                ts REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS conference_chat (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                participant_id TEXT NOT NULL,
                zone_id TEXT NOT NULL,
                message TEXT NOT NULL,
                source_lang TEXT NOT NULL,
                ts REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS investor_cards (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                investor_id TEXT NOT NULL,
                founder_id TEXT NOT NULL,
                note TEXT NOT NULL,
                check_size_tier TEXT NOT NULL,
                ts REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS mentor_notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                pod_id TEXT NOT NULL,
                mentor_id TEXT NOT NULL,
                founder_id TEXT NOT NULL,
                summary TEXT NOT NULL,
                action_items_json TEXT NOT NULL,
                ts REAL NOT NULL
            );
            """
        )
        self._conn.commit()

    def join_participant(
        self,
        participant_id: str,
        display_name: str,
        *,
        role: str = "founder",
        preferred_lang: str = "en",
        pos: Sequence[float] = (0.0, 0.0, 0.0),
        zone_id: str = "matrix_construct_lobby",
        is_on_stage: bool = False,
        has_video: bool = True,
        has_screen_share: bool = False,
        muted: bool = False,
    ) -> Dict[str, Any]:
        now = time.time()
        pos_tuple = [float(pos[0]), float(pos[1]), float(pos[2])]
        cur = self._conn.cursor()
        cur.execute(
            """
            INSERT INTO campus_participants
                (participant_id, display_name, role, preferred_lang, pos_json, zone_id, is_on_stage, has_video, has_screen_share, muted, updated_ts)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(participant_id) DO UPDATE SET
                display_name=excluded.display_name,
                role=excluded.role,
                preferred_lang=excluded.preferred_lang,
                pos_json=excluded.pos_json,
                zone_id=excluded.zone_id,
                is_on_stage=excluded.is_on_stage,
                has_video=excluded.has_video,
                has_screen_share=excluded.has_screen_share,
                muted=excluded.muted,
                updated_ts=excluded.updated_ts
            """,
            (
                participant_id, display_name, role, preferred_lang,
                json.dumps(pos_tuple), zone_id, int(is_on_stage),
                int(has_video), int(has_screen_share), int(muted), now,
            ),
        )
        self._conn.commit()
        return {"ok": True, "participant_id": participant_id, "zone_id": zone_id, "role": role}

    def start_demo_day_pitch(
        self,
        founder_id: str,
        startup_name: str,
        *,
        pitch_duration_s: int = 180,
        screen_share_active: bool = True,
    ) -> Dict[str, Any]:
        now = time.time()
        cur = self._conn.cursor()
        cur.execute("UPDATE demoday_pitches SET status='completed' WHERE status='live'")
        cur.execute(
            """
            INSERT INTO demoday_pitches (founder_id, startup_name, pitch_duration_s, screen_share_active, started_ts, status)
            VALUES (?, ?, ?, ?, ?, 'live')
            """,
            (founder_id, startup_name, int(pitch_duration_s), int(screen_share_active), now),
        )
        cur.execute(
            "UPDATE campus_participants SET is_on_stage=1, zone_id='demo_day_auditorium', has_screen_share=? WHERE participant_id=?",
            (int(screen_share_active), founder_id),
        )
        self._conn.commit()
        return {
            "ok": True,
            "founder_id": founder_id,
            "startup_name": startup_name,
            "pitch_duration_s": int(pitch_duration_s),
            "screen_share_active": bool(screen_share_active),
            "status": "live",
        }

    def post_reaction(self, participant_id: str, kind: str) -> Dict[str, Any]:
        k = (kind or "clap").strip().lower()
        if k not in VALID_REACTIONS:
            raise ValueError(f"Unsupported reaction {kind!r}; expected one of {sorted(VALID_REACTIONS)}")
        cur = self._conn.cursor()
        cur.execute(
            "INSERT INTO conference_reactions (participant_id, kind, ts) VALUES (?, ?, ?)",
            (participant_id, k, time.time()),
        )
        self._conn.commit()
        return {"ok": True, "participant_id": participant_id, "kind": k}

    def send_room_chat(
        self,
        participant_id: str,
        zone_id: str,
        message: str,
        *,
        source_lang: str = "en",
    ) -> Dict[str, Any]:
        cur = self._conn.cursor()
        cur.execute(
            "INSERT INTO conference_chat (participant_id, zone_id, message, source_lang, ts) VALUES (?, ?, ?, ?, ?)",
            (participant_id, zone_id, message.strip(), source_lang, time.time()),
        )
        self._conn.commit()
        return {"ok": True, "participant_id": participant_id, "zone_id": zone_id, "source_lang": source_lang}

    def drop_investor_card(
        self,
        investor_id: str,
        founder_id: str,
        note: str,
        *,
        check_size_tier: str = "seed_500k_2m",
    ) -> Dict[str, Any]:
        cur = self._conn.cursor()
        cur.execute(
            "INSERT INTO investor_cards (investor_id, founder_id, note, check_size_tier, ts) VALUES (?, ?, ?, ?, ?)",
            (investor_id, founder_id, note.strip(), check_size_tier, time.time()),
        )
        self._conn.commit()
        return {"ok": True, "investor_id": investor_id, "founder_id": founder_id, "check_size_tier": check_size_tier}

    def save_mentor_notes(
        self,
        pod_id: str,
        mentor_id: str,
        founder_id: str,
        summary: str,
        action_items: Sequence[str],
    ) -> Dict[str, Any]:
        items = [str(x).strip() for x in action_items if str(x).strip()]
        cur = self._conn.cursor()
        cur.execute(
            "INSERT INTO mentor_notes (pod_id, mentor_id, founder_id, summary, action_items_json, ts) VALUES (?, ?, ?, ?, ?, ?)",
            (pod_id, mentor_id, founder_id, summary.strip(), json.dumps(items), time.time()),
        )
        self._conn.commit()
        return {"ok": True, "pod_id": pod_id, "mentor_id": mentor_id, "founder_id": founder_id, "action_item_count": len(items)}

    def get_campus_snapshot(self) -> Dict[str, Any]:
        cur = self._conn.cursor()
        cur.execute(
            "SELECT participant_id, display_name, role, preferred_lang, pos_json, zone_id, is_on_stage, has_video, has_screen_share, muted FROM campus_participants"
        )
        participants: List[Dict[str, Any]] = []
        for r in cur.fetchall():
            participants.append({
                "id": r[0],
                "display_name": r[1],
                "role": r[2],
                "preferred_lang": r[3],
                "pos": json.loads(r[4]),
                "zone_id": r[5],
                "is_on_stage": bool(r[6]),
                "has_video": bool(r[7]),
                "has_screen_share": bool(r[8]),
                "muted": bool(r[9]),
            })

        cur.execute(
            "SELECT founder_id, startup_name, pitch_duration_s, screen_share_active, started_ts, status FROM demoday_pitches ORDER BY id DESC LIMIT 1"
        )
        prow = cur.fetchone()
        active_pitch = (
            {
                "founder_id": prow[0],
                "startup_name": prow[1],
                "pitch_duration_s": int(prow[2]),
                "screen_share_active": bool(prow[3]),
                "started_ts": float(prow[4]),
                "status": prow[5],
            }
            if prow
            else None
        )

        cur.execute("SELECT kind, COUNT(*) FROM conference_reactions GROUP BY kind")
        reaction_counts = {r[0]: int(r[1]) for r in cur.fetchall()}

        cur.execute("SELECT participant_id, zone_id, message, source_lang, ts FROM conference_chat ORDER BY id DESC LIMIT 12")
        recent_chat = [
            {"participant_id": r[0], "zone_id": r[1], "message": r[2], "source_lang": r[3], "ts": float(r[4])}
            for r in cur.fetchall()
        ]

        cur.execute("SELECT investor_id, founder_id, note, check_size_tier, ts FROM investor_cards ORDER BY id DESC LIMIT 12")
        cards = [
            {"investor_id": r[0], "founder_id": r[1], "note": r[2], "check_size_tier": r[3], "ts": float(r[4])}
            for r in cur.fetchall()
        ]

        cur.execute("SELECT pod_id, mentor_id, founder_id, summary, action_items_json, ts FROM mentor_notes ORDER BY id DESC LIMIT 12")
        notes = [
            {
                "pod_id": r[0], "mentor_id": r[1], "founder_id": r[2],
                "summary": r[3], "action_items": json.loads(r[4]), "ts": float(r[5]),
            }
            for r in cur.fetchall()
        ]

        audio_matrix = compute_conference_audio_matrix(participants)
        return {
            "schema": SCHEMA,
            "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "blueprint": CAMPUS_BLUEPRINT,
            "participant_count": len(participants),
            "participants": participants,
            "active_pitch": active_pitch,
            "reaction_counts": reaction_counts,
            "recent_chat": recent_chat,
            "investor_cards": cards,
            "mentor_notes": notes,
            "spatial_audio_matrix": audio_matrix,
        }

    def close(self) -> None:
        self._conn.close()


def run_self_test() -> Dict[str, Any]:
    """Verify Venture City layout, soundproof pod isolation, stage broadcast, proximity fade, Demo Day SQLite flow, and safety guards."""
    store = FoundersCampusStore(":memory:")
    store.join_participant("founder_a", "Alice (CereAI)", role="founder", preferred_lang="en", pos=(0.0, 0.8, -28.0), zone_id="demo_day_auditorium", is_on_stage=True, has_video=True, has_screen_share=True)
    store.join_participant("vc_tokyo", "Kenji (Tokyo VC)", role="investor", preferred_lang="ja", pos=(4.0, 0.0, -14.0), zone_id="demo_day_auditorium", has_video=True)
    store.join_participant("mentor_1", "Elena (Mentor)", role="mentor", preferred_lang="es", pos=(-8.0, 0.0, 14.0), zone_id="pod_north", has_video=True)
    store.join_participant("founder_b", "Raj (Builder)", role="founder", preferred_lang="hi", pos=(-7.5, 0.0, 14.2), zone_id="pod_north", has_video=True)
    store.join_participant("outsider", "Sam (Hallway)", role="founder", preferred_lang="en", pos=(-7.2, 0.0, 15.0), zone_id="waterfront_boulevard", has_video=True)
    store.join_participant("hall_near", "Mia (Lounge)", role="founder", preferred_lang="en", pos=(-5.8, 0.0, 15.0), zone_id="waterfront_boulevard", has_video=True)
    store.join_participant("hall_mid", "Leo (Boardwalk)", role="founder", preferred_lang="en", pos=(-1.2, 0.0, 15.0), zone_id="waterfront_boulevard", has_video=True)
    store.join_participant("hall_far", "Zoe (Pier)", role="founder", preferred_lang="en", pos=(22.0, 0.0, 30.0), zone_id="waterfront_boulevard", has_video=True)

    store.start_demo_day_pitch("founder_a", "CereWorld OS", pitch_duration_s=180, screen_share_active=True)
    store.post_reaction("vc_tokyo", "clap")
    store.post_reaction("vc_tokyo", "invest_interest")
    store.send_room_chat("vc_tokyo", "demo_day_auditorium", "Incredible live 3D demo!", source_lang="ja")
    store.drop_investor_card("vc_tokyo", "founder_a", "Let's meet in Pod North after Demo Day!", check_size_tier="seed_2m")
    store.save_mentor_notes("pod_north", "mentor_1", "founder_b", "Tighten enterprise onboarding pitch", ["Cut slide 4", "Run 3 customer pilots"])

    snap = store.get_campus_snapshot()
    store.close()

    mat = snap["spatial_audio_matrix"]
    districts = snap["blueprint"]["districts"]
    portals = districts["matrix_construct_lobby"]["portals"]

    baseline_refused = False
    try:
        assert_safe_target("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json", "db")
    except PermissionError:
        baseline_refused = True

    checks = {
        "five_districts_and_six_matrix_portals": len(districts) == 5 and len(portals) == 6,
        "soundproof_pod_same_pod_clear": mat["mentor_1"]["founder_b"] == 1.0 and mat["founder_b"]["mentor_1"] == 1.0,
        "soundproof_pod_wall_isolation": mat["outsider"]["mentor_1"] == 0.0 and mat["mentor_1"]["outsider"] == 0.0,
        "auditorium_stage_broadcast": mat["vc_tokyo"]["founder_a"] == 1.0,
        "open_lounge_proximity_fade": (
            mat["outsider"]["hall_near"] == 1.0
            and 0.0 < mat["outsider"]["hall_mid"] < 1.0
            and mat["outsider"]["hall_far"] == 0.0
        ),
        "demoday_pitch_and_screenshare": (
            snap["active_pitch"] is not None
            and snap["active_pitch"]["screen_share_active"] is True
            and snap["reaction_counts"].get("clap", 0) == 1
        ),
        "chat_investor_cards_and_mentor_notes": (
            len(snap["recent_chat"]) == 1
            and len(snap["investor_cards"]) == 1
            and len(snap["mentor_notes"]) == 1
            and len(snap["mentor_notes"][0]["action_items"]) == 2
        ),
        "safety_guard_refusal": baseline_refused,
    }
    wrong_acc = sum(1 for ok in checks.values() if not ok)
    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "checks": checks,
        "metrics": {
            "districts": len(districts),
            "matrix_portals": len(portals),
            "participants_tested": snap["participant_count"],
            "open_mid_gain": mat["outsider"]["hall_mid"],
        },
    }


def bench_founders_campus() -> Dict[str, Any]:
    st = run_self_test()
    passed = st["WrongAcc"] == 0
    return {
        "schema": SCHEMA,
        "pass": passed,
        "passed": passed,
        "score_100": 100.0 if passed else 0.0,
        "WrongAcc": st["WrongAcc"],
        "checks": st["checks"],
        "metrics": st["metrics"],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--self-test", action="store_true")
    group.add_argument("--bench", action="store_true")
    group.add_argument("--snapshot", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        res = run_self_test()
    elif args.bench:
        res = bench_founders_campus()
    else:
        store = FoundersCampusStore(DEFAULT_CAMPUS_DB)
        res = store.get_campus_snapshot()
        store.close()
        res["WrongAcc"] = 0
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0 if res.get("WrongAcc", 1) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
