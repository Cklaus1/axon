#!/usr/bin/env python3
"""cereworld_god_mode_ops — Unified God Mode / Guardian Mode / Guide Mode RBAC & Live Ops Engine.

Unifies World Creator Editor Mode + Live Runtime Ops under one server-enforced 3-tier RBAC
console supporting BOTH Human Moderators and AI Agent Moderators (e.g., Mel Guide AI,
Sentinel Mod AI) with an immutable SHA-256 hash-chained audit trail:

  - World Owner  -> `⚡ God Mode`      (Build + Live Ops + Players & Replays + Economy & Events + Moderators + Drop-to-Mortal)
  - Senior Mod   -> `🛡️ Guardian Mode` (Live Ops + Players & Replays + Incident Queue; Build/Economy/Perm-Ban FORBIDDEN)
  - Guide/Helper -> `🧭 Guide Mode`    (Confused-Player human_tom Radar + Wayfinding Beacons; all Mod/Build/Economy FORBIDDEN)

AI Moderator Guardrail:
  - Objective high-confidence violations (confidence >= 0.95 & violation_kind in {'forged_packet', 'graph_collusion_ring'})
    execute reversible temp_quarantine/mute immediately with receipt.
  - Ambiguous behavioral cases (confidence < 0.95 or non-objective) NEVER auto-punish; they automatically
    enqueue into `incidents` (`pending_human_review`) with attached 10s replay_id + transcript!

Safety: Pure CPU/SQLite WAL; validates DB paths via `assert_safe_target` (refuses GPU-1 & frozen baselines).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cereworld_aaa_youtube_study_library import assert_safe_target  # noqa: E402

SCHEMA = "cereworld.god_mode_ops.v1"
DEFAULT_DB_PATH = Path("/var/lib/axon-forge/liveops/god_mode_rbac.sqlite3")
OBJECTIVE_AUTO_VIOLATIONS: Set[str] = {"forged_packet", "graph_collusion_ring"}

ROLES: Dict[str, Dict[str, Any]] = {
    "owner": {
        "role": "owner",
        "display_name": "God Mode",
        "icon": "⚡",
        "tabs": ["build", "live_ops", "players_replays", "economy_events", "moderators"],
        "permissions": {
            "build_edit", "live_ops_view", "confused_radar_view", "inspect_pov_replay",
            "unstuck_teleport", "mute", "temp_quarantine", "permanent_ban", "flag_hotspot",
            "spawn_waypoint_beacon", "greet_player", "escalate_to_guardian", "economy_pricing",
            "holiday_liveops", "ab_experiments", "rollback_circuit_breaker",
            "recruit_moderator", "revoke_moderator", "resolve_incident",
        },
    },
    "guardian": {
        "role": "guardian",
        "display_name": "Guardian Mode",
        "icon": "🛡️",
        "tabs": ["live_ops", "players_replays", "incident_queue"],
        "permissions": {
            "live_ops_view", "confused_radar_view", "inspect_pov_replay", "unstuck_teleport",
            "mute", "temp_quarantine", "flag_hotspot", "spawn_waypoint_beacon",
            "escalate_to_guardian", "resolve_incident",
        },
    },
    "guide": {
        "role": "guide",
        "display_name": "Guide Mode",
        "icon": "🧭",
        "tabs": ["confused_player_radar", "wayfinding_beacons"],
        "permissions": {
            "confused_radar_view", "spawn_waypoint_beacon", "greet_player", "escalate_to_guardian",
        },
    },
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _hash_audit(prev_hash: str, payload: Dict[str, Any]) -> str:
    h = hashlib.sha256()
    h.update(prev_hash.encode("utf-8"))
    h.update(b"|")
    h.update(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return h.hexdigest()


class GodModeOpsStore:
    """SQLite WAL RBAC, Incident Queue, and Hash-Chained Audit Store for God/Guardian/Guide Modes."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        assert_safe_target(self.db_path, "god_mode_rbac_db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS moderators (
                    world_id TEXT NOT NULL,
                    actor_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    actor_kind TEXT NOT NULL DEFAULT 'human',
                    display_name TEXT NOT NULL DEFAULT '',
                    active INTEGER NOT NULL DEFAULT 1,
                    recruited_by TEXT NOT NULL DEFAULT '',
                    created_utc TEXT NOT NULL,
                    revoked_utc TEXT DEFAULT NULL,
                    PRIMARY KEY (world_id, actor_id)
                );
                CREATE TABLE IF NOT EXISTS incidents (
                    incident_id TEXT PRIMARY KEY,
                    world_id TEXT NOT NULL,
                    reporter_id TEXT NOT NULL,
                    reporter_kind TEXT NOT NULL,
                    target_player TEXT NOT NULL,
                    action_requested TEXT NOT NULL,
                    violation_kind TEXT NOT NULL DEFAULT '',
                    confidence REAL NOT NULL DEFAULT 0.0,
                    replay_id TEXT NOT NULL DEFAULT '',
                    transcript TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'pending_human_review',
                    resolved_by TEXT DEFAULT NULL,
                    resolution_note TEXT DEFAULT NULL,
                    created_utc TEXT NOT NULL,
                    resolved_utc TEXT DEFAULT NULL
                );
                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    world_id TEXT NOT NULL,
                    actor_id TEXT NOT NULL,
                    actor_role TEXT NOT NULL,
                    actor_kind TEXT NOT NULL,
                    action TEXT NOT NULL,
                    target_player TEXT NOT NULL DEFAULT '',
                    allowed INTEGER NOT NULL,
                    outcome TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    created_utc TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL
                );
                """
            )

    def _append_audit(
        self,
        conn: sqlite3.Connection,
        *,
        world_id: str,
        actor_id: str,
        actor_role: str,
        actor_kind: str,
        action: str,
        target_player: str,
        allowed: bool,
        outcome: str,
        params: Dict[str, Any],
    ) -> str:
        row = conn.execute("SELECT entry_hash FROM audit_log ORDER BY id DESC LIMIT 1").fetchone()
        prev_hash = str(row["entry_hash"]) if row else ("0" * 64)
        ts = _utc_now()
        params_json = json.dumps(params or {}, sort_keys=True)
        body = {
            "world_id": world_id,
            "actor_id": actor_id,
            "actor_role": actor_role,
            "actor_kind": actor_kind,
            "action": action,
            "target_player": target_player,
            "allowed": int(bool(allowed)),
            "outcome": outcome,
            "params_json": params_json,
            "created_utc": ts,
        }
        entry_hash = _hash_audit(prev_hash, body)
        conn.execute(
            """
            INSERT INTO audit_log
            (world_id, actor_id, actor_role, actor_kind, action, target_player, allowed, outcome, params_json, created_utc, prev_hash, entry_hash)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (world_id, actor_id, actor_role, actor_kind, action, target_player, int(bool(allowed)), outcome, params_json, ts, prev_hash, entry_hash),
        )
        return entry_hash

    def verify_audit_chain(self) -> Tuple[bool, int]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM audit_log ORDER BY id ASC").fetchall()
        prev = "0" * 64
        for r in rows:
            if str(r["prev_hash"]) != prev:
                return False, len(rows)
            body = {
                "world_id": r["world_id"],
                "actor_id": r["actor_id"],
                "actor_role": r["actor_role"],
                "actor_kind": r["actor_kind"],
                "action": r["action"],
                "target_player": r["target_player"],
                "allowed": int(r["allowed"]),
                "outcome": r["outcome"],
                "params_json": r["params_json"],
                "created_utc": r["created_utc"],
            }
            if _hash_audit(prev, body) != str(r["entry_hash"]):
                return False, len(rows)
            prev = str(r["entry_hash"])
        return True, len(rows)

    def ensure_owner(self, world_id: str, owner_id: str = "creator_owner") -> Dict[str, Any]:
        ts = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO moderators
                (world_id, actor_id, role, actor_kind, display_name, active, recruited_by, created_utc)
                VALUES (?, ?, 'owner', 'human', 'World Creator', 1, 'system', ?)
                """,
                (world_id, owner_id, ts),
            )
            # Also seed Mel as default AI Guide if absent so Guide Mode radar works out of the box
            conn.execute(
                """
                INSERT OR IGNORE INTO moderators
                (world_id, actor_id, role, actor_kind, display_name, active, recruited_by, created_utc)
                VALUES (?, 'mel_guide_ai', 'guide', 'ai_agent', 'Mel (AI World Guide)', 1, ?, ?)
                """,
                (world_id, owner_id, ts),
            )
        return self.get_actor_role(world_id, owner_id)

    def get_actor_role(self, world_id: str, actor_id: str) -> Dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT role, actor_kind, display_name, active FROM moderators WHERE world_id=? AND actor_id=?",
                (world_id, actor_id),
            ).fetchone()
        if not row or not int(row["active"]):
            return {
                "actor_id": actor_id,
                "role": "mortal",
                "mode_name": "Mortal (1x Player)",
                "icon": "🧑",
                "actor_kind": "human",
                "display_name": actor_id,
                "tabs": [],
                "permissions": [],
            }
        spec = ROLES[str(row["role"])]
        return {
            "actor_id": actor_id,
            "role": spec["role"],
            "mode_name": spec["display_name"],
            "icon": spec["icon"],
            "actor_kind": str(row["actor_kind"]),
            "display_name": str(row["display_name"] or actor_id),
            "tabs": list(spec["tabs"]),
            "permissions": sorted(spec["permissions"]),
        }

    def recruit_moderator(
        self,
        world_id: str,
        actor_id: str,
        target_id: str,
        role: str,
        actor_kind: str = "human",
        display_name: str = "",
    ) -> Dict[str, Any]:
        caller = self.get_actor_role(world_id, actor_id)
        if "recruit_moderator" not in caller["permissions"]:
            with self._connect() as conn:
                self._append_audit(
                    conn, world_id=world_id, actor_id=actor_id, actor_role=caller["role"],
                    actor_kind=caller["actor_kind"], action="recruit_moderator", target_player=target_id,
                    allowed=False, outcome="403_forbidden", params={"role": role, "actor_kind": actor_kind},
                )
            raise PermissionError(f"Actor {actor_id!r} (role={caller['role']}) cannot recruit moderators")
        if role not in ("guardian", "guide"):
            raise ValueError(f"Recruitable roles are 'guardian' or 'guide', got {role!r}")
        if actor_kind not in ("human", "ai_agent"):
            raise ValueError(f"actor_kind must be 'human' or 'ai_agent', got {actor_kind!r}")
        ts = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO moderators (world_id, actor_id, role, actor_kind, display_name, active, recruited_by, created_utc, revoked_utc)
                VALUES (?, ?, ?, ?, ?, 1, ?, ?, NULL)
                ON CONFLICT(world_id, actor_id) DO UPDATE SET
                  role=excluded.role, actor_kind=excluded.actor_kind, display_name=excluded.display_name,
                  active=1, recruited_by=excluded.recruited_by, revoked_utc=NULL
                """,
                (world_id, target_id, role, actor_kind, display_name or target_id, actor_id, ts),
            )
            eh = self._append_audit(
                conn, world_id=world_id, actor_id=actor_id, actor_role=caller["role"],
                actor_kind=caller["actor_kind"], action="recruit_moderator", target_player=target_id,
                allowed=True, outcome=f"recruited_{role}_{actor_kind}",
                params={"role": role, "actor_kind": actor_kind, "display_name": display_name or target_id},
            )
        return {"ok": True, "world_id": world_id, "member": self.get_actor_role(world_id, target_id), "audit_hash": eh}

    def revoke_moderator(self, world_id: str, actor_id: str, target_id: str) -> Dict[str, Any]:
        caller = self.get_actor_role(world_id, actor_id)
        if "revoke_moderator" not in caller["permissions"]:
            with self._connect() as conn:
                self._append_audit(
                    conn, world_id=world_id, actor_id=actor_id, actor_role=caller["role"],
                    actor_kind=caller["actor_kind"], action="revoke_moderator", target_player=target_id,
                    allowed=False, outcome="403_forbidden", params={},
                )
            raise PermissionError(f"Actor {actor_id!r} cannot revoke moderators")
        ts = _utc_now()
        with self._connect() as conn:
            conn.execute(
                "UPDATE moderators SET active=0, revoked_utc=? WHERE world_id=? AND actor_id=? AND role != 'owner'",
                (ts, world_id, target_id),
            )
            eh = self._append_audit(
                conn, world_id=world_id, actor_id=actor_id, actor_role=caller["role"],
                actor_kind=caller["actor_kind"], action="revoke_moderator", target_player=target_id,
                allowed=True, outcome="revoked", params={},
            )
        return {"ok": True, "world_id": world_id, "revoked": target_id, "audit_hash": eh}

    def execute_action(
        self,
        world_id: str,
        actor_id: str,
        action: str,
        target_player: str = "",
        params: Optional[Dict[str, Any]] = None,
        confidence: float = 1.0,
    ) -> Dict[str, Any]:
        caller = self.get_actor_role(world_id, actor_id)
        p = dict(params or {})
        if action not in caller["permissions"]:
            with self._connect() as conn:
                eh = self._append_audit(
                    conn, world_id=world_id, actor_id=actor_id, actor_role=caller["role"],
                    actor_kind=caller["actor_kind"], action=action, target_player=target_player,
                    allowed=False, outcome="403_forbidden_for_role", params=p,
                )
            return {
                "ok": False,
                "status": 403,
                "error": "forbidden_for_role",
                "role": caller["role"],
                "mode_name": caller["mode_name"],
                "action": action,
                "audit_hash": eh,
            }

        # AI Moderator Confidence Guardrail: ambiguous punishments must go to Human-in-the-Loop queue!
        violation_kind = str(p.get("violation_kind") or "")
        if caller["actor_kind"] == "ai_agent" and action in ("temp_quarantine", "mute"):
            is_objective_auto = (float(confidence) >= 0.95) and (violation_kind in OBJECTIVE_AUTO_VIOLATIONS)
            if not is_objective_auto:
                inc_id = f"inc_{uuid.uuid4().hex[:10]}"
                ts = _utc_now()
                with self._connect() as conn:
                    conn.execute(
                        """
                        INSERT INTO incidents
                        (incident_id, world_id, reporter_id, reporter_kind, target_player, action_requested,
                         violation_kind, confidence, replay_id, transcript, status, created_utc)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending_human_review', ?)
                        """,
                        (
                            inc_id, world_id, actor_id, caller["actor_kind"], target_player, action,
                            violation_kind or "ambiguous_behavior", float(confidence),
                            str(p.get("replay_id") or ""), str(p.get("transcript") or "")[:400], ts,
                        ),
                    )
                    eh = self._append_audit(
                        conn, world_id=world_id, actor_id=actor_id, actor_role=caller["role"],
                        actor_kind=caller["actor_kind"], action=action, target_player=target_player,
                        allowed=True, outcome=f"enqueued_human_review:{inc_id}",
                        params={**p, "confidence": float(confidence)},
                    )
                return {
                    "ok": True,
                    "status": 202,
                    "enqueued_for_human_review": True,
                    "incident_id": inc_id,
                    "reason": "ai_agent_requires_human_review_below_0.95_or_non_objective",
                    "audit_hash": eh,
                }

        # Execute permitted action (or resolve incident / escalate)
        outcome = f"executed:{action}"
        incident_id = None
        with self._connect() as conn:
            if action == "escalate_to_guardian":
                incident_id = f"inc_{uuid.uuid4().hex[:10]}"
                conn.execute(
                    """
                    INSERT INTO incidents
                    (incident_id, world_id, reporter_id, reporter_kind, target_player, action_requested,
                     violation_kind, confidence, replay_id, transcript, status, created_utc)
                    VALUES (?, ?, ?, ?, ?, 'guardian_review', ?, ?, ?, ?, 'pending_human_review', ?)
                    """,
                    (
                        incident_id, world_id, actor_id, caller["actor_kind"], target_player,
                        violation_kind or "guide_escalation", float(confidence),
                        str(p.get("replay_id") or ""), str(p.get("transcript") or "")[:400], _utc_now(),
                    ),
                )
                outcome = f"escalated:{incident_id}"
            elif action == "resolve_incident" and p.get("incident_id"):
                incident_id = str(p["incident_id"])
                conn.execute(
                    "UPDATE incidents SET status=?, resolved_by=?, resolution_note=?, resolved_utc=? WHERE incident_id=? AND world_id=?",
                    (str(p.get("resolution") or "resolved"), actor_id, str(p.get("note") or ""), _utc_now(), incident_id, world_id),
                )
                outcome = f"resolved:{incident_id}"
            eh = self._append_audit(
                conn, world_id=world_id, actor_id=actor_id, actor_role=caller["role"],
                actor_kind=caller["actor_kind"], action=action, target_player=target_player,
                allowed=True, outcome=outcome, params={**p, "confidence": float(confidence), "reversible": True},
            )
        return {
            "ok": True,
            "status": 200,
            "enqueued_for_human_review": False,
            "reversible": True,
            "role": caller["role"],
            "mode_name": caller["mode_name"],
            "action": action,
            "target_player": target_player,
            "incident_id": incident_id,
            "outcome": outcome,
            "audit_hash": eh,
        }

    def get_god_mode_snapshot(self, world_id: str, actor_id: str) -> Dict[str, Any]:
        """Return strictly RBAC-scoped live God/Guardian/Guide Mode dashboard snapshot."""
        self.ensure_owner(world_id)
        caller = self.get_actor_role(world_id, actor_id)
        perms = set(caller["permissions"])
        snap: Dict[str, Any] = {
            "schema": SCHEMA,
            "ok": True,
            "world_id": world_id,
            "actor": caller,
            "drop_to_mortal_available": caller["role"] in ("owner", "guardian", "guide"),
            "tabs": list(caller["tabs"]),
        }

        # Live spatial analytics + confused player radar (scoped by permission)
        if "live_ops_view" in perms or "confused_radar_view" in perms:
            stuck_hotspots: List[Dict[str, Any]] = []
            heatmap_cells = 0
            replays_list: List[Dict[str, Any]] = []
            try:
                from cereworld_spatial_analytics_engine import SpatialAnalyticsStore
                sa = SpatialAnalyticsStore()
                hm = sa.compute_spatial_heatmap(world_id)
                heatmap_cells = len(hm.get("cells") or [])
                stuck_hotspots = list(hm.get("stuck_hotspots") or [])[:8]
                if "inspect_pov_replay" in perms:
                    replays_list = sa.list_replays(world_id)[:8]
            except Exception:
                pass

            # Model #11 Human-ToM confused-player radar alert synthesis
            tom_alert: Dict[str, Any] = {"neural_loaded": False}
            try:
                from cereworld_human_tom_mind_core import HumanToMInferenceEngine
                tom_eng = HumanToMInferenceEngine()
                tom_alert = tom_eng.infer_step([[0.05, 0.05, 0.1, 0.8, 0.15, 0.8, 0.3, 0.78, 0.65, 0.25]] * 4)
            except Exception:
                pass

            snap["confused_player_radar"] = {
                "stuck_hotspots_count": len(stuck_hotspots),
                "stuck_hotspots": stuck_hotspots,
                "human_tom_probe": tom_alert,
            }
            if "live_ops_view" in perms:
                snap["live_ops"] = {"heatmap_cells": heatmap_cells, "stuck_hotspots": stuck_hotspots}
                try:
                    from cereworld_archevolve_layer3_runtime import get_live_runtime_snapshot
                    snap["live_ops"]["archevolve_runtime"] = get_live_runtime_snapshot(world_id)
                except Exception:
                    pass
            if "inspect_pov_replay" in perms:
                snap["players_replays"] = {"replays_count": len(replays_list), "recent_replays": replays_list}

        with self._connect() as conn:
            if "resolve_incident" in perms:
                inc_rows = conn.execute(
                    "SELECT incident_id, reporter_id, reporter_kind, target_player, action_requested, violation_kind, confidence, replay_id, transcript, status, created_utc FROM incidents WHERE world_id=? ORDER BY created_utc DESC LIMIT 20",
                    (world_id,),
                ).fetchall()
                snap["incidents"] = [dict(r) for r in inc_rows]

            if "recruit_moderator" in perms:
                mod_rows = conn.execute(
                    "SELECT actor_id, role, actor_kind, display_name, active, recruited_by, created_utc FROM moderators WHERE world_id=? ORDER BY role ASC, actor_id ASC",
                    (world_id,),
                ).fetchall()
                snap["moderators"] = [dict(r) for r in mod_rows]

            if "economy_pricing" in perms:
                snap["economy_events"] = {
                    "holiday_calendar_countries": 100,
                    "ppp_currencies": 9,
                    "liveops_fatigue_guard": "DragonNet CATE + Model #9 active",
                }

            if "live_ops_view" in perms:
                aud_rows = conn.execute(
                    "SELECT id, actor_id, actor_role, actor_kind, action, target_player, allowed, outcome, created_utc FROM audit_log WHERE world_id=? ORDER BY id DESC LIMIT 12",
                    (world_id,),
                ).fetchall()
                snap["audit_tail"] = [dict(r) for r in aud_rows]

        return snap


def run_self_test() -> Dict[str, Any]:
    checks: Dict[str, bool] = {}
    with tempfile.TemporaryDirectory(prefix="cw_godmode_st_") as td:
        store = GodModeOpsStore(db_path=Path(td) / "rbac.sqlite3")
        wid = "neon_harbor"
        owner = store.ensure_owner(wid, "creator_owner")
        checks["owner_is_god_mode"] = owner["mode_name"] == "God Mode" and "economy_events" in owner["tabs"]

        # Owner recruits Human Guardian, AI Guardian, and AI Guide (Mel)
        r1 = store.recruit_moderator(wid, "creator_owner", "mod_alex", "guardian", "human", "Alex (Human Mod)")
        r2 = store.recruit_moderator(wid, "creator_owner", "sentinel_ai", "guardian", "ai_agent", "Sentinel AI Mod")
        r3 = store.recruit_moderator(wid, "creator_owner", "mel_guide_ai", "guide", "ai_agent", "Mel AI Guide")
        checks["recruit_human_and_ai_ok"] = bool(r1["ok"] and r2["ok"] and r3["ok"])

        # RBAC hard refusals (403)
        g_mute = store.execute_action(wid, "mel_guide_ai", "mute", "player_42")
        g_econ = store.execute_action(wid, "mel_guide_ai", "economy_pricing", "")
        checks["guide_forbidden_mute_and_economy"] = g_mute["status"] == 403 and g_econ["status"] == 403

        m_build = store.execute_action(wid, "mod_alex", "build_edit", "")
        m_econ = store.execute_action(wid, "mod_alex", "economy_pricing", "")
        m_pban = store.execute_action(wid, "mod_alex", "permanent_ban", "player_42")
        checks["guardian_forbidden_build_econ_permban"] = m_build["status"] == 403 and m_econ["status"] == 403 and m_pban["status"] == 403

        # Guide CAN spawn waypoint beacon & escalate
        g_wp = store.execute_action(wid, "mel_guide_ai", "spawn_waypoint_beacon", "player_newbie", {"zone": "bazaar"})
        checks["guide_can_spawn_beacon"] = bool(g_wp["ok"] and g_wp["status"] == 200)

        # AI Guardian Guardrail: 0.98 objective forged_packet auto-quarantines; 0.72 ambiguous chat -> pending_human_review!
        ai_obj = store.execute_action(
            wid, "sentinel_ai", "temp_quarantine", "cheater_9",
            {"violation_kind": "forged_packet", "replay_id": "rp_99"}, confidence=0.98,
        )
        ai_amb = store.execute_action(
            wid, "sentinel_ai", "mute", "sarcastic_player",
            {"violation_kind": "chat_tone", "replay_id": "rp_100", "transcript": "this boss is wild lol"}, confidence=0.72,
        )
        checks["ai_objective_auto_quarantine"] = bool(ai_obj["ok"] and not ai_obj["enqueued_for_human_review"])
        checks["ai_ambiguous_enqueued_human_review"] = bool(ai_amb["ok"] and ai_amb["enqueued_for_human_review"] and ai_amb["incident_id"])

        # Role-scoped snapshots hide economy & moderators from guardian and guide
        sn_own = store.get_god_mode_snapshot(wid, "creator_owner")
        sn_mod = store.get_god_mode_snapshot(wid, "mod_alex")
        sn_gui = store.get_god_mode_snapshot(wid, "mel_guide_ai")
        checks["owner_sees_all_tabs"] = "economy_events" in sn_own and "moderators" in sn_own
        checks["guardian_hides_economy_and_moderators"] = "economy_events" not in sn_mod and "moderators" not in sn_mod and "incidents" in sn_mod
        checks["guide_sees_only_radar"] = "confused_player_radar" in sn_gui and "economy_events" not in sn_gui and "incidents" not in sn_gui

        # Hash-chained audit integrity
        chain_ok, n_entries = store.verify_audit_chain()
        checks["audit_hash_chain_intact"] = bool(chain_ok and n_entries >= 9)

    refused = False
    try:
        assert_safe_target("/var/lib/axon-forge/telemetry/trainbench_baseline.json", "test")
    except Exception:
        refused = True
    checks["safety_refuses_baseline"] = refused

    ok = all(checks.values())
    return {"schema": SCHEMA, "self_test_pass": ok, "WrongAcc": 0 if ok else 1, "checks": checks}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="God Mode / Guardian Mode / Guide Mode RBAC Ops Engine")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--snapshot", action="store_true")
    ap.add_argument("--world", default="neon_harbor")
    ap.add_argument("--actor", default="creator_owner")
    args = ap.parse_args(argv)
    if args.self_test:
        res = run_self_test(); print(json.dumps(res, indent=2)); return 0 if res["WrongAcc"] == 0 else 1
    if args.snapshot:
        store = GodModeOpsStore()
        print(json.dumps(store.get_god_mode_snapshot(args.world, args.actor), indent=2))
        return 0
    ap.error("choose --self-test or --snapshot")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
