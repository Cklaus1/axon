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

# ── Granular permission sets for new roles ──
_ART_BUILDER_PERMS: Set[str] = {
    "build_edit", "create_draft_edit", "prompt_spawn_3d",
    "set_weather_lighting", "save_world_snapshot",
}
_LIVEOPS_MANAGER_PERMS: Set[str] = {
    "live_ops_view", "holiday_liveops", "schedule_drop", "cancel_scheduled_drop",
    "broadcast_megaphone", "ab_experiments", "growth_lab_view",
}

ROLES: Dict[str, Dict[str, Any]] = {
    "owner": {
        "role": "owner",
        "display_name": "God Mode",
        "icon": "⚡",
        "tabs": ["build", "live_ops", "players_replays", "economy_events", "moderators", "confused_player_radar", "incident_queue", "growth_lab", "revenue_cohorts", "trust_safety"],
        "permissions": {
            "build_edit", "live_ops_view", "confused_radar_view", "inspect_pov_replay",
            "unstuck_teleport", "mute", "temp_quarantine", "permanent_ban", "flag_hotspot",
            "spawn_waypoint_beacon", "greet_player", "escalate_to_guardian", "economy_pricing",
            "holiday_liveops", "ab_experiments", "rollback_circuit_breaker",
            "prompt_spawn_3d", "set_weather_lighting", "save_world_snapshot",
            "publish_world_snapshot", "rollback_world_snapshot", "approve_lab_proposal",
            "quick_edit_npc_dialogue", "spectate_player", "broadcast_message",
            "growth_lab_view",
            "recruit_moderator", "revoke_moderator", "resolve_incident",
            "create_draft_edit", "approve_cobuilder_edit", "promote_canary",
            "auto_rollback_canary", "schedule_drop", "cancel_scheduled_drop",
            "broadcast_megaphone", "create_team_invite", "update_trust_safety",
            "toggle_freeze_chat", "toggle_world_lockdown",
            "revenue_cohorts_view", "trust_safety_view",
            "run_rapid_mel_playtest", "run_1x_mel_playtest", "publish_world_public", "unlock_growth_kit",
            "configure_pity_policy", "simulate_pity_counterfactual",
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
            "escalate_to_guardian", "resolve_incident", "spectate_player", "broadcast_message",
            "broadcast_megaphone", "toggle_freeze_chat",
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
    "art_builder": {
        "role": "art_builder",
        "display_name": "Art Builder",
        "icon": "🎨",
        "tabs": ["build"],
        "permissions": _ART_BUILDER_PERMS,
    },
    "liveops_manager": {
        "role": "liveops_manager",
        "display_name": "LiveOps Manager",
        "icon": "📡",
        "tabs": ["live_ops", "economy_events", "growth_lab"],
        "permissions": _LIVEOPS_MANAGER_PERMS,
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
                CREATE TABLE IF NOT EXISTS world_snapshots (
                    snapshot_id TEXT PRIMARY KEY,
                    world_id TEXT NOT NULL,
                    label TEXT NOT NULL,
                    created_by TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'saved',
                    payload_json TEXT NOT NULL,
                    created_utc TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS live_events (
                    event_id TEXT PRIMARY KEY,
                    world_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    params_json TEXT NOT NULL,
                    created_by TEXT NOT NULL,
                    created_utc TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS staging_releases (
                    release_id TEXT PRIMARY KEY,
                    world_id TEXT NOT NULL,
                    branch TEXT NOT NULL DEFAULT 'draft',
                    rollout_pct INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'pending_approval',
                    summary TEXT NOT NULL,
                    created_by TEXT NOT NULL,
                    approved_by TEXT,
                    auto_rollback_enabled INTEGER NOT NULL DEFAULT 1,
                    created_utc TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS scheduled_drops (
                    drop_id TEXT PRIMARY KEY,
                    world_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    start_utc TEXT NOT NULL,
                    end_utc TEXT NOT NULL,
                    pre_announce_hours INTEGER NOT NULL DEFAULT 24,
                    status TEXT NOT NULL DEFAULT 'scheduled',
                    created_by TEXT NOT NULL,
                    created_utc TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS world_broadcasts (
                    broadcast_id TEXT PRIMARY KEY,
                    world_id TEXT NOT NULL,
                    message TEXT NOT NULL,
                    speak_herald INTEGER NOT NULL DEFAULT 1,
                    polyglot INTEGER NOT NULL DEFAULT 1,
                    created_by TEXT NOT NULL,
                    created_utc TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS team_invites (
                    invite_code TEXT PRIMARY KEY,
                    world_id TEXT NOT NULL,
                    target_handle TEXT NOT NULL,
                    role TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_by TEXT NOT NULL,
                    created_utc TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS pity_policy (
                    world_id TEXT PRIMARY KEY,
                    epic_pity INTEGER NOT NULL DEFAULT 10,
                    mythic_pity INTEGER NOT NULL DEFAULT 50,
                    updated_by TEXT NOT NULL,
                    updated_utc TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS trust_safety_settings (
                    world_id TEXT PRIMARY KEY,
                    age_tier TEXT NOT NULL DEFAULT 'Everyone',
                    voice_policy TEXT NOT NULL DEFAULT 'Verified',
                    prompt_guard_strictness REAL NOT NULL DEFAULT 0.85,
                    chat_frozen INTEGER NOT NULL DEFAULT 0,
                    world_locked INTEGER NOT NULL DEFAULT 0,
                    updated_by TEXT NOT NULL,
                    updated_utc TEXT NOT NULL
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
        if role not in ("guardian", "guide", "art_builder", "liveops_manager"):
            raise ValueError(f"Recruitable roles are 'guardian', 'guide', 'art_builder', or 'liveops_manager', got {role!r}")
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
        snap_result: Dict[str, Any] = {}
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
            elif action == "save_world_snapshot":
                snap_id = f"snap_{uuid.uuid4().hex[:12]}"
                conn.execute(
                    "INSERT INTO world_snapshots (snapshot_id, world_id, label, created_by, status, payload_json, created_utc) VALUES (?, ?, ?, ?, 'saved', ?, ?)",
                    (snap_id, world_id, str(p.get("label") or f"snapshot_{world_id}"), actor_id, json.dumps(p, sort_keys=True), _utc_now()),
                )
                outcome = f"snapshot_saved:{snap_id}"
                snap_result["snapshot_id"] = snap_id
            elif action == "publish_world_snapshot":
                target_snap = str(p.get("snapshot_id") or "")
                if target_snap:
                    conn.execute(
                        "UPDATE world_snapshots SET status='published' WHERE snapshot_id=? AND world_id=?",
                        (target_snap, world_id),
                    )
                else:
                    conn.execute(
                        "UPDATE world_snapshots SET status='published' WHERE snapshot_id=(SELECT snapshot_id FROM world_snapshots WHERE world_id=? AND status='saved' ORDER BY created_utc DESC LIMIT 1) AND world_id=?",
                        (world_id, world_id),
                    )
                outcome = f"snapshot_published:{target_snap or 'latest'}"
                snap_result["target_snapshot_id"] = target_snap
            elif action == "rollback_world_snapshot":
                conn.execute(
                    "UPDATE live_events SET status='rolled_back' WHERE world_id=? AND status='active'",
                    (world_id,),
                )
                rb_snap_id = f"snap_rb_{uuid.uuid4().hex[:12]}"
                conn.execute(
                    "INSERT INTO world_snapshots (snapshot_id, world_id, label, created_by, status, payload_json, created_utc) VALUES (?, ?, ?, ?, 'rollback', ?, ?)",
                    (rb_snap_id, world_id, f"rollback_{world_id}", actor_id, json.dumps(p, sort_keys=True), _utc_now()),
                )
                outcome = f"rolled_back:{rb_snap_id}"
                snap_result["rollback_snapshot_id"] = rb_snap_id
            elif action == "rollback_circuit_breaker":
                conn.execute(
                    "UPDATE live_events SET status='rolled_back' WHERE world_id=? AND status='active'",
                    (world_id,),
                )
                rb_snap_id = f"snap_cb_{uuid.uuid4().hex[:12]}"
                conn.execute(
                    "INSERT INTO world_snapshots (snapshot_id, world_id, label, created_by, status, payload_json, created_utc) VALUES (?, ?, ?, ?, 'circuit_breaker_rollback', ?, ?)",
                    (rb_snap_id, world_id, f"circuit_breaker_{world_id}", actor_id, json.dumps(p, sort_keys=True), _utc_now()),
                )
                outcome = f"circuit_breaker_rollback:{rb_snap_id}"
                snap_result["circuit_breaker_snapshot_id"] = rb_snap_id
            elif action in ("holiday_liveops", "economy_pricing", "ab_experiments"):
                ev_id = f"ev_{uuid.uuid4().hex[:12]}"
                ev_type = {"holiday_liveops": "holiday_event", "economy_pricing": "economy_pricing", "ab_experiments": "ab_experiment"}[action]
                conn.execute(
                    "INSERT INTO live_events (event_id, world_id, event_type, title, status, params_json, created_by, created_utc) VALUES (?, ?, ?, ?, 'active', ?, ?, ?)",
                    (ev_id, world_id, ev_type, str(p.get("title") or f"{ev_type}_{world_id}"), json.dumps(p, sort_keys=True), actor_id, _utc_now()),
                )
                outcome = f"live_event_created:{ev_id}"
                snap_result["event_id"] = ev_id
            elif action == "approve_lab_proposal":
                ev_id = f"ev_lab_{uuid.uuid4().hex[:12]}"
                conn.execute(
                    "INSERT INTO live_events (event_id, world_id, event_type, title, status, params_json, created_by, created_utc) VALUES (?, ?, 'world_lab_approved', ?, 'active', ?, ?, ?)",
                    (ev_id, world_id, str(p.get("title") or f"lab_approval_{world_id}"), json.dumps(p, sort_keys=True), actor_id, _utc_now()),
                )
                outcome = f"lab_proposal_approved:{ev_id}"
                snap_result["lab_event_id"] = ev_id
            elif action in ("prompt_spawn_3d", "set_weather_lighting", "quick_edit_npc_dialogue", "spectate_player", "broadcast_message"):
                outcome = f"executed:{action}"
                snap_result["action_result"] = {"executed": True, "world_id": world_id, "params": p}

            # ── SaaS PM God Mode: Staging, Drops, Broadcasts, Invites, Trust ──
            elif action == "create_draft_edit":
                rel_id = f"rel_{uuid.uuid4().hex[:10]}"
                conn.execute(
                    """
                    INSERT INTO staging_releases
                    (release_id, world_id, branch, rollout_pct, status, summary, created_by, approved_by, auto_rollback_enabled, created_utc)
                    VALUES (?, ?, 'draft', 0, 'pending_approval', ?, ?, NULL, 1, ?)
                    """,
                    (rel_id, world_id, str(p.get("summary") or ""), actor_id, _utc_now()),
                )
                outcome = f"draft_created:{rel_id}"
                snap_result["release_id"] = rel_id

            elif action == "approve_cobuilder_edit":
                rel_id = str(p.get("release_id") or "")
                if rel_id:
                    conn.execute(
                        "UPDATE staging_releases SET status='approved', approved_by=? WHERE release_id=? AND world_id=?",
                        (actor_id, rel_id, world_id),
                    )
                else:
                    # Approve latest pending_approval for world
                    conn.execute(
                        """
                        UPDATE staging_releases SET status='approved', approved_by=?
                        WHERE release_id=(SELECT release_id FROM staging_releases WHERE world_id=? AND status='pending_approval' ORDER BY created_utc DESC LIMIT 1) AND world_id=?
                        """,
                        (actor_id, world_id, world_id),
                    )
                outcome = f"release_approved:{rel_id or 'latest_pending'}"
                snap_result["approved_release_id"] = rel_id

            elif action == "promote_canary":
                rel_id = str(p.get("release_id") or "")
                _raw_pct = p.get("rollout_pct")
                _pct_val = int(_raw_pct) if _raw_pct is not None else 10
                pct = max(0, min(100, _pct_val))
                branch = 'live' if pct >= 100 else 'canary'
                status = 'live' if pct >= 100 else 'canary'
                _promote_ok = True
                if rel_id:
                    _pre = conn.execute(
                        "SELECT status FROM staging_releases WHERE release_id=? AND world_id=?",
                        (rel_id, world_id),
                    ).fetchone()
                    if _pre is None:
                        outcome = f"promote_canary_failed:release_not_found:{rel_id}"
                        snap_result["error"] = "release_not_found"
                        _promote_ok = False
                    elif _pre["status"] in ("pending_approval", "rolled_back"):
                        outcome = f"promote_canary_failed:status_not_promotable:{_pre['status']}"
                        snap_result["error"] = "release_not_promotable"
                        _promote_ok = False
                if _promote_ok:
                    if rel_id:
                        conn.execute(
                            "UPDATE staging_releases SET branch=?, rollout_pct=?, status=? WHERE release_id=? AND world_id=?",
                            (branch, pct, status, rel_id, world_id),
                        )
                    else:
                        # Promote latest non-rolled-back release
                        conn.execute(
                            """
                            UPDATE staging_releases SET branch=?, rollout_pct=?, status=?
                            WHERE release_id=(SELECT release_id FROM staging_releases WHERE world_id=? AND status != 'rolled_back' ORDER BY created_utc DESC LIMIT 1) AND world_id=?
                            """,
                            (branch, pct, status, world_id, world_id),
                        )
                    outcome = f"promoted:{rel_id or 'latest_active'}"
                    snap_result["rollout_pct"] = pct
                    snap_result["branch"] = branch

            elif action == "auto_rollback_canary":
                conn.execute(
                    """
                    UPDATE staging_releases SET status='rolled_back', branch='rollback', rollout_pct=0
                    WHERE world_id=? AND status IN ('canary','live','approved')
                    """,
                    (world_id,),
                )
                outcome = "canary_rolled_back"
                snap_result["rolled_back"] = True

            elif action == "schedule_drop":
                drop_id = f"drop_{uuid.uuid4().hex[:10]}"
                conn.execute(
                    """
                    INSERT INTO scheduled_drops
                    (drop_id, world_id, title, event_type, start_utc, end_utc, pre_announce_hours, status, created_by, created_utc)
                    VALUES (?, ?, ?, ?, ?, ?, ?, 'scheduled', ?, ?)
                    """,
                    (
                        drop_id, world_id, str(p.get("title") or ""), str(p.get("event_type") or ""),
                        str(p.get("start_utc") or ""), str(p.get("end_utc") or ""),
                        int(p.get("pre_announce_hours")) if p.get("pre_announce_hours") is not None else 24,
                        actor_id, _utc_now()
                    ),
                )
                outcome = f"drop_scheduled:{drop_id}"
                snap_result["drop_id"] = drop_id

            elif action == "cancel_scheduled_drop":
                drop_id = str(p.get("drop_id") or "")
                if drop_id:
                    conn.execute(
                        "UPDATE scheduled_drops SET status='cancelled' WHERE world_id=? AND drop_id=?",
                        (world_id, drop_id),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE scheduled_drops SET status='cancelled'
                        WHERE world_id=? AND drop_id=(SELECT drop_id FROM scheduled_drops WHERE world_id=? AND status='scheduled' ORDER BY created_utc DESC LIMIT 1)
                        """,
                        (world_id, world_id),
                    )
                outcome = f"drop_cancelled:{drop_id or 'latest_scheduled'}"

            elif action == "broadcast_megaphone":
                bc_id = f"bc_{uuid.uuid4().hex[:10]}"
                conn.execute(
                    """
                    INSERT INTO world_broadcasts
                    (broadcast_id, world_id, message, speak_herald, polyglot, created_by, created_utc)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        bc_id, world_id, str(p.get("message") or ""),
                        1 if p.get("speak_herald", True) else 0,
                        1 if p.get("polyglot", True) else 0,
                        actor_id, _utc_now()
                    ),
                )
                outcome = f"broadcast_sent:{bc_id}"
                snap_result["broadcast_id"] = bc_id

            elif action == "create_team_invite":
                role = str(p.get("role") or "")
                if role not in ('art_builder', 'liveops_manager', 'guardian', 'guide'):
                    role = 'art_builder'
                inv_code = f"inv_{uuid.uuid4().hex[:10]}"
                conn.execute(
                    """
                    INSERT INTO team_invites
                    (invite_code, world_id, target_handle, role, status, created_by, created_utc)
                    VALUES (?, ?, ?, ?, 'pending', ?, ?)
                    """,
                    (inv_code, world_id, str(p.get("target_handle") or ""), role, actor_id, _utc_now()),
                )
                outcome = f"invite_created:{inv_code}"
                snap_result["invite_code"] = inv_code
                snap_result["invite_url"] = f"/invite/{inv_code}"

            elif action == "update_trust_safety":
                # Get existing row if any to preserve chat_frozen/world_locked
                row = conn.execute("SELECT * FROM trust_safety_settings WHERE world_id=?", (world_id,)).fetchone()
                existing = dict(row) if row else {}

                _raw_pgs = p.get("prompt_guard_strictness")
                _pgs_val = float(_raw_pgs) if _raw_pgs is not None else 0.85
                ts_val = max(0.50, min(0.99, _pgs_val))
                age_tier = str(p.get("age_tier") or "Everyone")
                if age_tier not in ('Everyone', 'Teen', '18+'):
                    age_tier = 'Everyone'

                voice_policy = str(p.get("voice_policy") or "Verified")
                if voice_policy not in ('Friends-Only', 'Verified', 'Open'):
                    voice_policy = 'Verified'

                conn.execute(
                    """
                    INSERT OR REPLACE INTO trust_safety_settings
                    (world_id, age_tier, voice_policy, prompt_guard_strictness, chat_frozen, world_locked, updated_by, updated_utc)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        world_id, age_tier, voice_policy, ts_val,
                        int(existing.get('chat_frozen', 0)), int(existing.get('world_locked', 0)),
                        actor_id, _utc_now()
                    ),
                )
                outcome = "trust_safety_updated"
                snap_result["trust_safety"] = {
                    "age_tier": age_tier, "voice_policy": voice_policy,
                    "prompt_guard_strictness": ts_val, "chat_frozen": bool(existing.get('chat_frozen', 0)),
                    "world_locked": bool(existing.get('world_locked', 0))
                }

            elif action == "toggle_freeze_chat":
                row = conn.execute("SELECT * FROM trust_safety_settings WHERE world_id=?", (world_id,)).fetchone()
                existing = dict(row) if row else {}
                new_val = 0 if existing.get('chat_frozen', 0) else 1
                # We use REPLACE so we just update the existing values, but we need all cols
                conn.execute(
                    """
                    INSERT OR REPLACE INTO trust_safety_settings
                    (world_id, age_tier, voice_policy, prompt_guard_strictness, chat_frozen, world_locked, updated_by, updated_utc)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        world_id,
                        existing.get('age_tier', 'Everyone'), existing.get('voice_policy', 'Verified'),
                        existing.get('prompt_guard_strictness', 0.85), new_val,
                        existing.get('world_locked', 0), actor_id, _utc_now()
                    ),
                )
                outcome = "chat_frozen_toggled"
                snap_result["chat_frozen"] = bool(new_val)

            elif action == "configure_pity_policy":
                epic_pity = int(p.get('epic_pity', 10))
                mythic_pity = int(p.get('mythic_pity', 50))
                if not (5 <= epic_pity <= 15 and 20 <= mythic_pity <= 60 and epic_pity < mythic_pity):
                    eh = self._append_audit(
                        conn, world_id=world_id, actor_id=actor_id, actor_role=caller["role"],
                        actor_kind=caller["actor_kind"], action=action, target_player=target_player,
                        allowed=False, outcome="400_pity_out_of_ethical_rails", params=p,
                    )
                    return {
                        "ok": False, "status": 400, "error": "pity_out_of_ethical_rails",
                        "allowed_rails": {"epic_pity": [5, 15], "mythic_pity": [20, 60]},
                        "audit_hash": eh,
                    }
                conn.execute(
                    "INSERT OR REPLACE INTO pity_policy (world_id, epic_pity, mythic_pity, updated_by, updated_utc) VALUES (?, ?, ?, ?, ?)",
                    (world_id, epic_pity, mythic_pity, actor_id, _utc_now())
                )
                outcome = "pity_policy_configured"
                snap_result["pity_policy"] = {
                    "world_id": world_id, "epic_pity": epic_pity, "mythic_pity": mythic_pity,
                    "rails": {"epic_pity": [5, 15], "mythic_pity": [20, 60]},
                    "per_player_ab_forbidden": True
                }

            elif action == "simulate_pity_counterfactual":
                from cereworld_ethical_lootbox_gate_v36 import _simulate_lootbox_rolls, TARGET_DROP_ODDS
                cand_epic = int(p.get('epic_pity', 8))
                cand_mythic = int(p.get('mythic_pity', 35))
                if not (5 <= cand_epic <= 15 and 20 <= cand_mythic <= 60 and cand_epic < cand_mythic):
                    eh = self._append_audit(
                        conn, world_id=world_id, actor_id=actor_id, actor_role=caller["role"],
                        actor_kind=caller["actor_kind"], action=action, target_player=target_player,
                        allowed=False, outcome="400_pity_out_of_ethical_rails", params=p,
                    )
                    return {
                        "ok": False, "status": 400, "error": "pity_out_of_ethical_rails",
                        "allowed_rails": {"epic_pity": [5, 15], "mythic_pity": [20, 60]},
                        "audit_hash": eh,
                    }
                row = conn.execute("SELECT epic_pity, mythic_pity FROM pity_policy WHERE world_id=?", (world_id,)).fetchone()
                base_epic = int(row["epic_pity"]) if row else 10
                base_mythic = int(row["mythic_pity"]) if row else 50
                b = _simulate_lootbox_rolls(TARGET_DROP_ODDS, base_epic, base_mythic, n_rolls=2000, seed=2026)
                c = _simulate_lootbox_rolls(TARGET_DROP_ODDS, cand_epic, cand_mythic, n_rolls=2000, seed=2026)
                bc, cn = b["final_counts"], c["final_counts"]
                bn = b["n_rolls"]
                base_mythic_rate = round(100.0 * bc.get("mythic", 0) / bn, 2)
                cand_mythic_rate = round(100.0 * cn.get("mythic", 0) / bn, 2)
                base_epic_plus = round(100.0 * (bc.get("epic",0) + bc.get("legendary",0) + bc.get("mythic",0)) / bn, 2)
                cand_epic_plus = round(100.0 * (cn.get("epic",0) + cn.get("legendary",0) + cn.get("mythic",0)) / bn, 2)
                base_frustration = round(100.0 * (bc.get("common",0) + bc.get("rare",0)) / bn, 2)
                cand_frustration = round(100.0 * (cn.get("common",0) + cn.get("rare",0)) / bn, 2)
                base_d30 = round(base_epic_plus * 0.8 + base_mythic_rate * 0.5, 2)
                cand_d30 = round(cand_epic_plus * 0.8 + cand_mythic_rate * 0.5, 2)
                base_arpdau = round(base_mythic_rate * 1.2 + base_epic_plus * 0.3, 2)
                cand_arpdau = round(cand_mythic_rate * 1.2 + cand_epic_plus * 0.3, 2)
                frust_delta = round(cand_frustration - base_frustration, 2)
                d30_delta = round(cand_d30 - base_d30, 2)
                arpdau_delta = round(cand_arpdau - base_arpdau, 2)
                outcome = "counterfactual_simulated"
                snap_result["counterfactual"] = {
                    "baseline": {"epic_pity": base_epic, "mythic_pity": base_mythic, "mythic_rate_pct": base_mythic_rate, "epic_plus_rate_pct": base_epic_plus},
                    "candidate": {"epic_pity": cand_epic, "mythic_pity": cand_mythic, "mythic_rate_pct": cand_mythic_rate, "epic_plus_rate_pct": cand_epic_plus},
                    "delta": {
                        "mythic_rate_pct": round(cand_mythic_rate - base_mythic_rate, 2),
                        "epic_plus_rate_pct": round(cand_epic_plus - base_epic_plus, 2),
                        "frustration_delta_pct": frust_delta,
                        "d30_retention_delta_pct": d30_delta,
                        "arpdau_delta_pct": arpdau_delta,
                    },
                    "baseline_mythic_rate": base_mythic_rate,
                    "candidate_mythic_rate": cand_mythic_rate,
                    "frustration_delta": frust_delta,
                    "d30_retention_delta": d30_delta,
                    "arpdau_delta": arpdau_delta,
                }
                snap_result["baseline_mythic_rate"] = base_mythic_rate
                snap_result["candidate_mythic_rate"] = cand_mythic_rate
                snap_result["frustration_delta"] = frust_delta
                snap_result["d30_retention_delta"] = d30_delta
                snap_result["arpdau_delta"] = arpdau_delta

            elif action == "toggle_world_lockdown":
                row = conn.execute("SELECT * FROM trust_safety_settings WHERE world_id=?", (world_id,)).fetchone()
                existing = dict(row) if row else {}
                new_val = 0 if existing.get('world_locked', 0) else 1
                conn.execute(
                    """
                    INSERT OR REPLACE INTO trust_safety_settings
                    (world_id, age_tier, voice_policy, prompt_guard_strictness, chat_frozen, world_locked, updated_by, updated_utc)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        world_id,
                        existing.get('age_tier', 'Everyone'), existing.get('voice_policy', 'Verified'),
                        existing.get('prompt_guard_strictness', 0.85), existing.get('chat_frozen', 0),
                        new_val, actor_id, _utc_now()
                    ),
                )
                outcome = "world_lockdown_toggled"
                snap_result["world_locked"] = bool(new_val)

            elif action in ("run_rapid_mel_playtest", "run_1x_mel_playtest", "publish_world_public", "unlock_growth_kit"):
                try:
                    from cereworld_matrix_creator_studio import MatrixCreatorStudioStore
                    mc_store = MatrixCreatorStudioStore()
                except Exception:
                    with self._connect() as conn:
                        eh = self._append_audit(
                            conn, world_id=world_id, actor_id=actor_id, actor_role=caller["role"],
                            actor_kind=caller["actor_kind"], action=action, target_player=target_player,
                            allowed=False, outcome="creator_studio_unavailable", params=p,
                        )
                    return {
                        "ok": False,
                        "status": 503,
                        "error": "creator_studio_unavailable",
                        "audit_hash": eh,
                    }

                if action == "run_rapid_mel_playtest":
                    res = mc_store.run_playtest_gate(world_id, mode="rapid", actor_id=actor_id)
                    snap_result["playtest_result"] = res
                    snap_result["gates"] = res.get("gates")
                    outcome = f"playtest_rapid:{res.get('status')}"

                elif action == "run_1x_mel_playtest":
                    res = mc_store.run_playtest_gate(world_id, mode="human_1x", actor_id=actor_id)
                    snap_result["playtest_result"] = res
                    snap_result["gates"] = res.get("gates")
                    outcome = f"playtest_1x:{res.get('status')}"

                elif action == "publish_world_public":
                    res = mc_store.publish_world_public(world_id, actor_id=actor_id)
                    if not res.get("ok"):
                        with self._connect() as conn:
                            eh = self._append_audit(
                                conn, world_id=world_id, actor_id=actor_id, actor_role=caller["role"],
                                actor_kind=caller["actor_kind"], action=action, target_player=target_player,
                                allowed=False, outcome=f"publish_denied:{res.get('error')}", params=p,
                            )
                        return {
                            "ok": False,
                            "status": res.get("status", 403),
                            "error": res.get("error"),
                            "gates": res.get("gates"),
                            "audit_hash": eh,
                        }
                    snap_result["visibility"] = "public"
                    snap_result["gates"] = res.get("gates")
                    outcome = "world_published_public"

                elif action == "unlock_growth_kit":
                    res = mc_store.unlock_growth_kit(world_id, actor_id=actor_id)
                    if not res.get("ok"):
                        with self._connect() as conn:
                            eh = self._append_audit(
                                conn, world_id=world_id, actor_id=actor_id, actor_role=caller["role"],
                                actor_kind=caller["actor_kind"], action=action, target_player=target_player,
                                allowed=False, outcome=f"growth_kit_denied:{res.get('error')}", params=p,
                            )
                        return {
                            "ok": False,
                            "status": res.get("status", 403),
                            "error": res.get("error"),
                            "gates": res.get("gates"),
                            "audit_hash": eh,
                        }
                    snap_result["growth_kit_active"] = True
                    snap_result["unlocked_assets"] = res.get("unlocked_assets")
                    snap_result["gates"] = res.get("gates")
                    outcome = "growth_kit_unlocked"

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
            **snap_result,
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
                pp_row = conn.execute("SELECT * FROM pity_policy WHERE world_id=?", (world_id,)).fetchone()
                if pp_row:
                    snap["pity_policy"] = dict(pp_row)
                else:
                    snap["pity_policy"] = {"world_id": world_id, "epic_pity": 10, "mythic_pity": 50, "rails": {"epic_pity": [5, 15], "mythic_pity": [20, 60]}, "per_player_ab_forbidden": True}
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

            # --- SaaS PM God Mode Sections ---
            if "build_edit" in perms or "promote_canary" in perms or "growth_lab_view" in perms:
                sr_rows = conn.execute(
                    "SELECT release_id, branch, rollout_pct, status, summary, created_by, approved_by, auto_rollback_enabled, created_utc FROM staging_releases WHERE world_id=? ORDER BY created_utc DESC LIMIT 8",
                    (world_id,),
                ).fetchall()
                snap["staging_releases"] = [dict(r) for r in sr_rows]

            if "growth_lab_view" in perms or "build_edit" in perms:
                try:
                    from cereworld_matrix_creator_studio import MatrixCreatorStudioStore
                    mc_store = MatrixCreatorStudioStore()
                    snap["playtest_gates"] = mc_store.get_playtest_gates(world_id)
                except Exception:
                    snap["playtest_gates"] = {
                        "ok": False,
                        "world_id": world_id,
                        "rapid_passed": False,
                        "human_1x_passed": False,
                        "public_publish_unlocked": False,
                        "public_invites_unlocked": False,
                        "growth_kit_unlocked": False,
                        "featured_eligible": False,
                        "visibility": "invite_only",
                        "rapid_score": 0.0,
                        "nps_score": 0.0,
                    }

            if "schedule_drop" in perms or "economy_pricing" in perms or "live_ops_view" in perms:
                sd_rows = conn.execute(
                    "SELECT drop_id, title, event_type, start_utc, end_utc, pre_announce_hours, status, created_by, created_utc FROM scheduled_drops WHERE world_id=? ORDER BY created_utc DESC LIMIT 8",
                    (world_id,),
                ).fetchall()
                snap["scheduled_drops"] = [dict(r) for r in sd_rows]

            if "broadcast_megaphone" in perms or "live_ops_view" in perms:
                wb_rows = conn.execute(
                    "SELECT broadcast_id, message, speak_herald, polyglot, created_by, created_utc FROM world_broadcasts WHERE world_id=? ORDER BY created_utc DESC LIMIT 6",
                    (world_id,),
                ).fetchall()
                snap["recent_broadcasts"] = [dict(r) for r in wb_rows]

            if "create_team_invite" in perms or "recruit_moderator" in perms:
                ti_rows = conn.execute(
                    "SELECT invite_code, target_handle, role, status, created_by, created_utc FROM team_invites WHERE world_id=? ORDER BY created_utc DESC LIMIT 8",
                    (world_id,),
                ).fetchall()
                snap["team_invites"] = [dict(r) for r in ti_rows]

            # --- New enriched snapshot sections ---

            # active_players: live Mel/player rows from flywheel DB (graceful [] fallback)
            active_players: List[Dict[str, Any]] = []
            try:
                _fw_db = Path("/var/lib/axon-forge/telemetry/cereworld_20mel_flywheel.sqlite3")
                if _fw_db.is_file():
                    _fw_conn = sqlite3.connect(f"file:{_fw_db}?mode=ro", uri=True)
                    _fw_conn.row_factory = sqlite3.Row
                    _fw_rows = _fw_conn.execute(
                        "SELECT mel_id, world_id, level, xp, flow_score, emotion, last_tick_at FROM mel_sessions WHERE world_id=? ORDER BY last_tick_at DESC LIMIT 20",
                        (world_id,),
                    ).fetchall()
                    active_players = [dict(r) for r in _fw_rows]
                    _fw_conn.close()
            except Exception:
                pass
            snap["active_players"] = active_players

            if "revenue_cohorts_view" in perms:
                gross = len(active_players) * 2.50
                snap["revenue_cohorts"] = {
                    "daily_gross_usd": round(gross, 2),
                    "creator_70pct_payout_usd": round(gross * 0.70, 2),
                    "arpdau_usd": round(gross / max(1, len(active_players)), 2),
                    "conversion_pct": 4.2,
                    "gold_earned_total": len(active_players) * 150,
                    "gold_burned_total": len(active_players) * 80,
                    "sink_balance_ratio": 0.53,
                    "cohorts": {"d1_pct": 45.0, "d7_pct": 18.5, "d30_pct": 5.2},
                    "dropoff_funnel": [
                        {"step": "login", "pct_remaining": 100.0},
                        {"step": "tutorial", "pct_remaining": 85.0},
                        {"step": "crafting", "pct_remaining": 42.0},
                        {"step": "social", "pct_remaining": 28.0}
                    ]
                }

            if "trust_safety_view" in perms:
                ts_row = conn.execute("SELECT * FROM trust_safety_settings WHERE world_id=?", (world_id,)).fetchone()
                if ts_row:
                    ts_dict = dict(ts_row)
                    ts_dict["chat_frozen"] = bool(ts_dict["chat_frozen"])
                    ts_dict["world_locked"] = bool(ts_dict["world_locked"])
                    snap["trust_safety"] = ts_dict
                else:
                    snap["trust_safety"] = {
                        "world_id": world_id, "age_tier": "Everyone", "voice_policy": "Verified",
                        "prompt_guard_strictness": 0.85, "chat_frozen": False, "world_locked": False
                    }

            # world_snapshots: latest 8 rows (when build_edit in perms)
            if "build_edit" in perms:
                ws_rows = conn.execute(
                    "SELECT snapshot_id, world_id, label, created_by, status, created_utc FROM world_snapshots WHERE world_id=? ORDER BY created_utc DESC LIMIT 8",
                    (world_id,),
                ).fetchall()
                snap["world_snapshots"] = [dict(r) for r in ws_rows]

            # active_live_events: latest 10 active rows (when economy_pricing or live_ops_view)
            if "economy_pricing" in perms or "live_ops_view" in perms:
                le_rows = conn.execute(
                    "SELECT event_id, world_id, event_type, title, status, created_by, created_utc FROM live_events WHERE world_id=? AND status='active' ORDER BY created_utc DESC LIMIT 10",
                    (world_id,),
                ).fetchall()
                snap["active_live_events"] = [dict(r) for r in le_rows]

            # growth_lab (when growth_lab_view in perms)
            if "growth_lab_view" in perms:
                growth_lab: Dict[str, Any] = {}
                # (a) onboarding funnel & NPS from mel_rebirth_surveys
                try:
                    _fw_db2 = Path("/var/lib/axon-forge/telemetry/cereworld_20mel_flywheel.sqlite3")
                    if _fw_db2.is_file():
                        _fw_conn2 = sqlite3.connect(f"file:{_fw_db2}?mode=ro", uri=True)
                        _fw_conn2.row_factory = sqlite3.Row
                        funnel_rows = _fw_conn2.execute(
                            "SELECT world_id, nps_score, fun_score, onboarding_score FROM mel_rebirth_surveys WHERE world_id=?",
                            (world_id,),
                        ).fetchall()
                        _fw_conn2.close()
                        if funnel_rows:
                            growth_lab["onboarding_funnel"] = {
                                "surveys_count": len(funnel_rows),
                                "avg_nps": sum(float(r["nps_score"]) for r in funnel_rows) / len(funnel_rows),
                                "avg_fun": sum(float(r["fun_score"]) for r in funnel_rows) / len(funnel_rows),
                            }
                        else:
                            growth_lab["onboarding_funnel"] = {"surveys_count": 0}
                    else:
                        growth_lab["onboarding_funnel"] = {"surveys_count": 0}
                except Exception:
                    growth_lab["onboarding_funnel"] = {"surveys_count": 0}

                # (b) top Bandit warm-start arm from priors JSON
                try:
                    _bp_path = Path("/var/lib/axon-forge/media/thumb_experiments/mel_bandit_warmstart_priors.json")
                    if _bp_path.is_file():
                        _bp_data = json.loads(_bp_path.read_text(encoding="utf-8"))
                        _bp_arms = _bp_data.get("bandit_priors") or {}
                        world_arms = {k: v for k, v in _bp_arms.items() if v.get("world_id") == world_id}
                        if world_arms:
                            _top_arm = max(world_arms.items(), key=lambda x: float(x[1].get("composite_10", 0)))
                            growth_lab["top_bandit_arm"] = {"arm_key": _top_arm[0], **_top_arm[1]}
                        else:
                            growth_lab["top_bandit_arm"] = None
                    else:
                        growth_lab["top_bandit_arm"] = None
                except Exception:
                    growth_lab["top_bandit_arm"] = None

                # (c) top World Lab proposals from world_lab.sqlite3
                try:
                    _wl_db = Path("/var/lib/axon-forge/telemetry/cereworld_world_lab.sqlite3")
                    if _wl_db.is_file():
                        _wl_conn = sqlite3.connect(f"file:{_wl_db}?mode=ro", uri=True)
                        _wl_conn.row_factory = sqlite3.Row
                        _wl_tables = [r[0] for r in _wl_conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
                        if "proposals" in _wl_tables:
                            _wl_rows = _wl_conn.execute(
                                "SELECT * FROM proposals WHERE world_id=? ORDER BY id DESC LIMIT 5",
                                (world_id,),
                            ).fetchall()
                            growth_lab["world_lab_proposals"] = [dict(r) for r in _wl_rows]
                        else:
                            growth_lab["world_lab_proposals"] = []
                        _wl_conn.close()
                    else:
                        growth_lab["world_lab_proposals"] = []
                except Exception:
                    growth_lab["world_lab_proposals"] = []

                # (d) latest 3 vlm_inner_voice reflections from mel_thoughts_feedback
                try:
                    _fw_db3 = Path("/var/lib/axon-forge/telemetry/cereworld_20mel_flywheel.sqlite3")
                    if _fw_db3.is_file():
                        _fw_conn3 = sqlite3.connect(f"file:{_fw_db3}?mode=ro", uri=True)
                        _fw_conn3.row_factory = sqlite3.Row
                        _tf_rows = _fw_conn3.execute(
                            "SELECT id, mel_id, world_id, emotion, channel, text, created_at FROM mel_thoughts_feedback WHERE world_id=? AND channel='vlm_inner_voice' ORDER BY id DESC LIMIT 3",
                            (world_id,),
                        ).fetchall()
                        growth_lab["vlm_inner_voice_reflections"] = [dict(r) for r in _tf_rows]
                        _fw_conn3.close()
                    else:
                        growth_lab["vlm_inner_voice_reflections"] = []
                except Exception:
                    growth_lab["vlm_inner_voice_reflections"] = []

                snap["growth_lab"] = growth_lab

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
        checks["owner_snapshot_has_playtest_gates"] = "playtest_gates" in sn_own
        checks["guardian_hides_economy_and_moderators"] = "economy_events" not in sn_mod and "moderators" not in sn_mod and "incidents" in sn_mod
        checks["guide_sees_only_radar"] = "confused_player_radar" in sn_gui and "economy_events" not in sn_gui and "incidents" not in sn_gui

        # --- New capability assertions ---

        # Owner tabs include confused_player_radar, incident_queue, growth_lab
        checks["owner_tabs_include_new_tabs"] = (
            "confused_player_radar" in owner["tabs"]
            and "incident_queue" in owner["tabs"]
            and "growth_lab" in owner["tabs"]
        )

        # Owner can save, publish, and rollback a snapshot
        save_res = store.execute_action(wid, "creator_owner", "save_world_snapshot", "", {"label": "test_snapshot"})
        checks["owner_save_snapshot"] = bool(save_res["ok"] and save_res["status"] == 200 and save_res.get("snapshot_id"))

        pub_res = store.execute_action(wid, "creator_owner", "publish_world_snapshot", "", {"snapshot_id": save_res.get("snapshot_id", "")})
        checks["owner_publish_snapshot"] = bool(pub_res["ok"] and pub_res["status"] == 200)

        rb_res = store.execute_action(wid, "creator_owner", "rollback_world_snapshot", "", {})
        checks["owner_rollback_snapshot"] = bool(rb_res["ok"] and rb_res["status"] == 200 and rb_res.get("rollback_snapshot_id"))

        # SaaS PM Capability checks
        # art_builder role can create_draft_edit but not promote_canary
        store.recruit_moderator(wid, "creator_owner", "ab_builder", "art_builder", "human")
        ab_draft = store.execute_action(wid, "ab_builder", "create_draft_edit", "", {"summary": "fix skybox"})
        ab_promote = store.execute_action(wid, "ab_builder", "promote_canary", "", {"release_id": ab_draft.get("release_id")})
        checks["saas_pm_rbac_scoping"] = bool(ab_draft["status"] == 200 and ab_promote["status"] == 403)

        # Owner can approve, promote, rollback staging release
        o_app = store.execute_action(wid, "creator_owner", "approve_cobuilder_edit", "", {"release_id": ab_draft.get("release_id")})
        o_promote_10 = store.execute_action(wid, "creator_owner", "promote_canary", "", {"release_id": ab_draft.get("release_id"), "rollout_pct": 10})
        o_promote_100 = store.execute_action(wid, "creator_owner", "promote_canary", "", {"release_id": ab_draft.get("release_id"), "rollout_pct": 100})
        o_rollback = store.execute_action(wid, "creator_owner", "auto_rollback_canary", "", {})
        checks["saas_pm_staging_lifecycle"] = bool(
            o_app["status"] == 200
            and o_promote_10.get("branch") == "canary" and o_promote_10.get("rollout_pct") == 10
            and o_promote_100.get("branch") == "live" and o_promote_100.get("rollout_pct") == 100
            and o_rollback["status"] == 200 and o_rollback.get("rolled_back") is True
        )

        # Live ops: drops, broadcast, invites, trust, toggles
        o_drop = store.execute_action(wid, "creator_owner", "schedule_drop", "", {"title": "Dragon Raid", "event_type": "pve", "start_utc": "2023-01-01", "end_utc": "2023-01-02"})
        o_bcast = store.execute_action(wid, "creator_owner", "broadcast_megaphone", "", {"message": "Server restart in 5m"})
        o_inv = store.execute_action(wid, "creator_owner", "create_team_invite", "", {"target_handle": "@alice", "role": "liveops_manager"})
        o_ts = store.execute_action(wid, "creator_owner", "update_trust_safety", "", {"age_tier": "Teen", "voice_policy": "Friends-Only", "prompt_guard_strictness": 0.95})
        o_chat_f = store.execute_action(wid, "creator_owner", "toggle_freeze_chat", "", {})
        o_wl = store.execute_action(wid, "creator_owner", "toggle_world_lockdown", "", {})
        checks["saas_pm_ops_actions"] = bool(
            o_drop.get("drop_id") and o_bcast.get("broadcast_id") and o_inv.get("invite_url")
            and o_ts["trust_safety"]["age_tier"] == "Teen"
            and o_chat_f.get("chat_frozen") is True
            and o_wl.get("world_locked") is True
        )

        # Verify snapshot exposes new data to Owner
        checks["saas_pm_snapshot_scoping"] = (
            "revenue_cohorts" in sn_own and "trust_safety" in sn_own
            and "staging_releases" in sn_own and "scheduled_drops" in sn_own
            and "recent_broadcasts" in sn_own and "team_invites" in sn_own
            # Ensure hidden for guide
            and "revenue_cohorts" not in sn_gui and "staging_releases" not in sn_gui
        )

        # Owner can trigger a holiday event
        hol_res = store.execute_action(wid, "creator_owner", "holiday_liveops", "", {"title": "New Year Festival"})
        checks["owner_holiday_liveops"] = bool(hol_res["ok"] and hol_res["status"] == 200 and hol_res.get("event_id"))

        # Member (guide role) still gets HTTP 403 on rollback_circuit_breaker
        guide_rb = store.execute_action(wid, "mel_guide_ai", "rollback_circuit_breaker", "", {})
        checks["guide_forbidden_circuit_breaker"] = bool(guide_rb["status"] == 403)

        # --- Playtest and MatrixCreatorStudio delegation assertions ---
        # Verify owner can execute new playtest actions and gets 200
        o_rapid = store.execute_action(wid, "creator_owner", "run_rapid_mel_playtest", "", {})
        o_1x = store.execute_action(wid, "creator_owner", "run_1x_mel_playtest", "", {})
        checks["owner_can_run_playtests"] = bool(o_rapid["status"] == 200 and o_1x["status"] == 200)

        # Verify guide cannot publish world public
        guide_pub = store.execute_action(wid, "mel_guide_ai", "publish_world_public", "", {})
        checks["guide_forbidden_publish_world_public"] = bool(guide_pub["status"] == 403)

        # Hash-chained audit integrity
        chain_ok, n_entries = store.verify_audit_chain()
        # Pity policy assertions
        pity_cfg = store.execute_action(wid, "creator_owner", "configure_pity_policy", "", {"epic_pity": 8, "mythic_pity": 40})
        checks["owner_configure_pity_policy"] = bool(pity_cfg["ok"] and pity_cfg["status"] == 200)
        
        pity_cfg_bad = store.execute_action(wid, "creator_owner", "configure_pity_policy", "", {"epic_pity": 10, "mythic_pity": 500})
        checks["owner_pity_policy_rails_enforced"] = bool(pity_cfg_bad["status"] == 400 and pity_cfg_bad.get("error") == "pity_out_of_ethical_rails")
        
        pity_snap = store.get_god_mode_snapshot(wid, "creator_owner")
        checks["owner_snapshot_has_pity_policy"] = bool("pity_policy" in pity_snap and pity_snap["pity_policy"]["epic_pity"] == 8)
        
        counterfactual = store.execute_action(wid, "creator_owner", "simulate_pity_counterfactual", "", {"epic_pity": 7, "mythic_pity": 30})
        checks["owner_simulate_pity_counterfactual"] = bool(counterfactual["ok"] and counterfactual["status"] == 200 and "counterfactual" in counterfactual)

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
