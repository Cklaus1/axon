#!/usr/bin/env python3
"""CereWorld Universal AAA Gameplay Systems — 12 Cross-Genre Backend + ES Module.

Served at `/v1/media/vendor/cereworld_aaa_gameplay_systems.js`.

Backend (4 resources under `/var/lib/axon-forge`):
  - saves:  autosave + slot_1..slot_3 per player/world (pos, level, xp, gold, skills,
            quests, reputation, waypoints, codex, settings)
  - ghosts: Speedway Ghost Replay splines (<= 240 samples, sorted by best lap_sec)
  - party:  Co-op Party create/join/leave + shared world-boss HP/phase/contributions
  - photos: Photo Mode snapshots (base64 JPEG -> photo_gallery) + gallery listing

12 AAA systems (ES module, `initAaaGameplaySystems` / `updateAaaGameplaySystems`):
  (1) Target Lock-On + 3-Hit Combo + Timed Parry (F) + 4 Status Effects
  (2) Interactive Branching Dialogue UI + Live Speaker Subtitles
  (3) Pinned Quest Tracker + Multi-Stage Journal (L) + 3D Diegetic Wayfinding
  (4) Multi-Phase Boss State Machine + Telegraph Rings + Posture/Stagger + BGM Escalation
  (5) Biome 3-Branch Skill Tree / Cyberware / Tuning Loadout (K) w/ stat multipliers
  (6) Zoomable World Map (M) + Fog-of-War + 1-Click Fast-Travel Waypoints
  (7) Double-Jump / Ledge Mantle / Glider-Hover Wings / Water Swimming Buoyancy
  (8) Dynamic Day/Night Cycle + Live Weather Transitions + NPC Weather Reaction
  (9) Emergent World Events + Lore Codex / Bestiary (C)
  (10) Cloud Save Slots (autosave + 3) with localStorage fallback
  (11) Co-op Party Sync + 3D Speedway Ghost Replay Car
  (12) Free-Cam Photo Mode (P) + Accessibility & Remappable Keybinds (O)

Safety Invariant:
  - Reuses `assert_safe_target()` from `cereworld_aaa_youtube_study_library.py` to block
    GPU-1 targets and frozen baselines, plus strict path-traversal rejection.
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import subprocess
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

SCHEMA = "cereworld.aaa_gameplay_systems.v1"
JS_VENDOR_PATH = "/v1/media/vendor/cereworld_aaa_gameplay_systems.js"

DEFAULT_BASE_DIR = Path("/var/lib/axon-forge")
SAVE_SLOTS: tuple[str, ...] = ("autosave", "slot_1", "slot_2", "slot_3")
GHOST_MAX_SAMPLES = 240
RESOURCES: tuple[str, ...] = ("saves", "ghosts", "party", "photos")
_WORLD_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_\-]{0,63}$")

# ---------------------------------------------------------------------------
# Safety: GPU-1 / frozen baseline refusal + path traversal rejection
# ---------------------------------------------------------------------------
from cereworld_aaa_youtube_study_library import (  # noqa: E402
    FORBIDDEN_GPU1_TOKENS,
    FROZEN_BASELINES,
    StudyLibraryPolicyError,
    assert_safe_target,
)


class AaaGameplaySafetyError(ValueError):
    """Raised on path-traversal or malformed-identifier violations."""


def _check_text_safety(value: Any, ctx: str) -> str:
    """GPU-1 token + frozen baseline refusal (shared policy with study library)."""
    return assert_safe_target(value, ctx)


def _check_world_id(world_id: Any) -> str:
    wid = str(world_id or "")
    _check_text_safety(wid, "world_id")
    if not _WORLD_ID_RE.match(wid):
        raise AaaGameplaySafetyError(f"Invalid world_id {wid!r}")
    return wid


def _safe_segment(seg: Any, ctx: str) -> str:
    """Reject path traversal: single clean segment, no separators, no dot-dots."""
    s = str(seg or "")
    _check_text_safety(s, ctx)
    if not s or s in {".", ".."} or "/" in s or "\\" in s or s != PurePosixPath(s).name:
        raise AaaGameplaySafetyError(f"Refusing unsafe path segment {s!r} in {ctx}")
    if s.lower().endswith((".json", ".jpg", ".jpeg")) and Path(s).name in FROZEN_BASELINES:
        raise AaaGameplaySafetyError(f"Refusing frozen baseline {s!r}")
    return s


def _check_player_id(player_id: Any) -> str:
    pid = str(player_id or "")
    _check_text_safety(pid, "player_id")
    if not pid or len(pid) > 64 or any(c in pid for c in "/\\.") or pid != PurePosixPath(pid).name:
        raise AaaGameplaySafetyError(f"Refusing unsafe player_id {pid!r}")
    return pid


def _root(base_dir: Path | None) -> Path:
    return Path(assert_safe_target(base_dir if base_dir is not None else DEFAULT_BASE_DIR, "base_dir"))


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{threading.get_ident()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def _read_json(path: Path) -> dict[str, Any]:
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (json.JSONDecodeError, OSError):
            pass
    return {}


# ---------------------------------------------------------------------------
# Resource: saves (autosave + 3 slots)
# ---------------------------------------------------------------------------
def _default_save_payload() -> dict[str, Any]:
    return {
        "pos": [0.0, 0.0, 0.0],
        "level": 1,
        "xp": 0,
        "gold": 0,
        "skills": [],
        "quests": {"pinned": None, "journal": []},
        "reputation": {},
        "waypoints": [],
        "codex": [],
        "settings": {},
        "updated_at": _utc_now(),
    }


def _validate_save_payload(body: dict[str, Any]) -> dict[str, Any]:
    base = _default_save_payload()
    if not isinstance(body, dict):
        raise AaaGameplaySafetyError("saves body must be an object")
    for key in ("pos", "level", "xp", "gold", "skills", "quests", "reputation",
                "waypoints", "codex", "settings"):
        if key in body:
            base[key] = body[key]
    try:
        pos = [float(x) for x in base["pos"]]
        if len(pos) != 3:
            raise ValueError
        base["pos"] = pos
        base["level"] = max(1, int(base["level"]))
        base["xp"] = max(0, int(base["xp"]))
        base["gold"] = max(0, int(base["gold"]))
    except (TypeError, ValueError) as exc:
        raise AaaGameplaySafetyError(f"Invalid save payload fields: {exc}") from exc
    base["updated_at"] = _utc_now()
    return base


def _saves_path(base_dir: Path, world_id: str, player_id: str, slot: str) -> Path:
    return _root(base_dir) / "world_saves" / world_id / _safe_segment(player_id, "player_id") / f"{slot}.json"


def _handle_saves_get(world_id: str, player_id: str, slot: str | None, base_dir: Path | None) -> dict[str, Any]:
    wid = _check_world_id(world_id)
    pid = _check_player_id(player_id)
    slots = [slot] if slot else list(SAVE_SLOTS)
    for s in slots:
        _safe_segment(s, "slot")
        if s not in SAVE_SLOTS:
            raise AaaGameplaySafetyError(f"Unknown save slot {s!r}")
    out: dict[str, dict[str, Any]] = {}
    for s in slots:
        data = _read_json(_saves_path(base_dir, wid, pid, s))
        out[s] = data if data else {"empty": True}
    return {"ok": True, "schema": SCHEMA, "world_id": wid, "player_id": pid, "saves": out}


def _handle_saves_post(world_id: str, body: dict[str, Any], base_dir: Path | None) -> dict[str, Any]:
    wid = _check_world_id(world_id)
    pid = _check_player_id(body.get("player_id"))
    slot = str(body.get("slot") or "autosave")
    _safe_segment(slot, "slot")
    if slot not in SAVE_SLOTS:
        raise AaaGameplaySafetyError(f"Unknown save slot {slot!r}")
    payload = _validate_save_payload(body.get("payload") or {})
    path = _saves_path(base_dir, wid, pid, slot)
    _atomic_write_json(path, payload)
    return {"ok": True, "schema": SCHEMA, "world_id": wid, "player_id": pid,
            "slot": slot, "saved": True, "path": str(path.relative_to(_root(base_dir)))}


# ---------------------------------------------------------------------------
# Resource: ghosts (Speedway Ghost Replay splines)
# ---------------------------------------------------------------------------
def _validate_ghost(body: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise AaaGameplaySafetyError("ghost body must be an object")
    ghost_id = _safe_segment(body.get("ghost_id") or body.get("id") or "ghost", "ghost_id")
    driver = _check_player_id(body.get("player_id") or "unknown")
    samples = body.get("samples") or []
    if not isinstance(samples, list) or not samples:
        raise AaaGameplaySafetyError("ghost samples must be a non-empty list")
    if len(samples) > GHOST_MAX_SAMPLES:
        raise AaaGameplaySafetyError(f"ghost capped at {GHOST_MAX_SAMPLES} samples (got {len(samples)})")
    cleaned: list[list[float]] = []
    for smp in samples:
        try:
            vals = [float(v) for v in smp]
            if len(vals) < 3 or len(vals) > 5:
                raise ValueError("sample must have 3..5 floats")
        except (TypeError, ValueError) as exc:
            raise AaaGameplaySafetyError(f"Invalid ghost sample {smp!r}: {exc}") from exc
        cleaned.append(vals)
    try:
        lap_sec = float(body.get("lap_sec") or body.get("lapSec") or 0.0)
        if lap_sec <= 0.0:
            raise ValueError("lap_sec must be > 0")
    except (TypeError, ValueError) as exc:
        raise AaaGameplaySafetyError(f"Invalid ghost lap_sec: {exc}") from exc
    return {
        "ghost_id": ghost_id,
        "player_id": driver,
        "samples": cleaned,
        "lap_sec": round(lap_sec, 3),
        "created_at": _utc_now(),
    }


def _ghosts_path(base_dir: Path, world_id: str) -> Path:
    return _root(base_dir) / "world_saves" / world_id / "ghosts.json"


def _handle_ghosts_get(world_id: str, base_dir: Path | None) -> dict[str, Any]:
    wid = _check_world_id(world_id)
    data = _read_json(_ghosts_path(base_dir, wid))
    ghosts = sorted(data.get("ghosts", []), key=lambda g: g.get("lap_sec", 1e9))
    return {"ok": True, "schema": SCHEMA, "world_id": wid, "ghosts": ghosts,
            "leader": ghosts[0]["player_id"] if ghosts else None}


def _handle_ghosts_post(world_id: str, body: dict[str, Any], base_dir: Path | None) -> dict[str, Any]:
    wid = _check_world_id(world_id)
    ghost = _validate_ghost(body)
    path = _ghosts_path(base_dir, wid)
    data = _read_json(path)
    ghosts = [g for g in data.get("ghosts", []) if g.get("ghost_id") != ghost["ghost_id"]]
    ghosts.append(ghost)
    ghosts.sort(key=lambda g: g.get("lap_sec", 1e9))
    _atomic_write_json(path, {"ghosts": ghosts, "updated_at": _utc_now()})
    return {"ok": True, "schema": SCHEMA, "world_id": wid, "ghost": ghost,
            "rank": next(i + 1 for i, g in enumerate(ghosts) if g["ghost_id"] == ghost["ghost_id"]),
            "total": len(ghosts)}


# ---------------------------------------------------------------------------
# Resource: party (Co-op Party + shared world boss)
# ---------------------------------------------------------------------------
def _party_path(base_dir: Path, world_id: str) -> Path:
    return _root(base_dir) / "world_saves" / world_id / "party.json"


def _handle_party_get(world_id: str, base_dir: Path | None) -> dict[str, Any]:
    wid = _check_world_id(world_id)
    data = _read_json(_party_path(base_dir, wid))
    if not data:
        data = {"parties": {}, "world_boss": {"hp": 100.0, "max_hp": 100.0, "phase": 1, "contributions": {}}}
    return {"ok": True, "schema": SCHEMA, "world_id": wid, **data}


def _handle_party_post(world_id: str, body: dict[str, Any], base_dir: Path | None) -> dict[str, Any]:
    wid = _check_world_id(world_id)
    if not isinstance(body, dict):
        raise AaaGameplaySafetyError("party body must be an object")
    action = str(body.get("action") or "")
    path = _party_path(base_dir, wid)
    data = _read_json(path)
    if not data:
        data = {"parties": {}, "world_boss": {"hp": 100.0, "max_hp": 100.0, "phase": 1, "contributions": {}}}
    parties: dict[str, Any] = data.setdefault("parties", {})
    boss: dict[str, Any] = data.setdefault("world_boss", {"hp": 100.0, "max_hp": 100.0, "phase": 1, "contributions": {}})

    if action == "create":
        party_id = _safe_segment(body.get("party_id") or body.get("player_id") or "party", "party_id")
        leader = _check_player_id(body.get("player_id") or "unknown")
        parties[party_id] = {"leader": leader, "members": [leader], "created_at": _utc_now()}
    elif action == "join":
        party_id = _safe_segment(body.get("party_id"), "party_id")
        member = _check_player_id(body.get("player_id") or "unknown")
        if party_id not in parties:
            raise AaaGameplaySafetyError(f"Unknown party {party_id!r}")
        if member not in parties[party_id]["members"]:
            parties[party_id]["members"].append(member)
    elif action == "leave":
        party_id = _safe_segment(body.get("party_id"), "party_id")
        member = _check_player_id(body.get("player_id") or "unknown")
        if party_id in parties and member in parties[party_id]["members"]:
            parties[party_id]["members"].remove(member)
            if not parties[party_id]["members"]:
                parties.pop(party_id)
    elif action == "boss_damage":
        member = _check_player_id(body.get("player_id") or "unknown")
        try:
            dmg = float(body.get("damage") or 0.0)
            if not 0.0 < dmg <= 100.0:
                raise ValueError
        except (TypeError, ValueError) as exc:
            raise AaaGameplaySafetyError(f"Invalid boss damage: {exc}") from exc
        boss["hp"] = round(max(0.0, float(boss.get("hp", 100.0)) - dmg), 3)
        contribs: dict[str, float] = boss.setdefault("contributions", {})
        contribs[member] = round(contribs.get(member, 0.0) + dmg, 3)
        if boss["hp"] <= 0.0:
            boss["phase"] = 1
            boss["hp"] = float(boss.get("max_hp", 100.0))
        elif boss["hp"] <= 0.5 * float(boss.get("max_hp", 100.0)) and boss.get("phase", 1) == 1:
            boss["phase"] = 2
    else:
        raise AaaGameplaySafetyError(f"Unknown party action {action!r} (create/join/leave/boss_damage)")

    data["updated_at"] = _utc_now()
    _atomic_write_json(path, data)
    return {"ok": True, "schema": SCHEMA, "world_id": wid, "action": action,
            "parties": parties, "world_boss": boss}


# ---------------------------------------------------------------------------
# Resource: photos (Photo Mode snapshots -> photo_gallery)
# ---------------------------------------------------------------------------
_B64_JPEG_RE = re.compile(r"^[A-Za-z0-9+/]+={0,2}$")


def _photo_gallery_dir(base_dir: Path | None) -> Path:
    return _root(base_dir) / "media" / "photo_gallery"


def _photo_index_path(base_dir: Path | None) -> Path:
    return _photo_gallery_dir(base_dir) / "index.json"


def _handle_photos_get(world_id: str, base_dir: Path | None) -> dict[str, Any]:
    wid = _check_world_id(world_id)
    index = _read_json(_photo_index_path(base_dir))
    photos = [p for p in index.get("photos", []) if p.get("world_id") == wid]
    return {"ok": True, "schema": SCHEMA, "world_id": wid,
            "gallery": sorted(photos, key=lambda p: p.get("taken_at", ""), reverse=True)}


def _handle_photos_post(world_id: str, body: dict[str, Any], base_dir: Path | None) -> dict[str, Any]:
    wid = _check_world_id(world_id)
    if not isinstance(body, dict):
        raise AaaGameplaySafetyError("photos body must be an object")
    data_b64 = str(body.get("image_b64") or body.get("image") or "")
    if not data_b64:
        raise AaaGameplaySafetyError("photos requires image_b64 JPEG payload")
    payload = data_b64.split(",", 1)[-1]  # tolerate data: URI prefix
    if not _B64_JPEG_RE.match(payload) or len(payload) % 4 != 0 or len(payload) > 2_000_000:
        raise AaaGameplaySafetyError("image_b64 must be base64 (<= 2 MB)")
    try:
        raw = base64.b64decode(payload, validate=True)
    except Exception as exc:  # noqa: BLE001
        raise AaaGameplaySafetyError(f"Invalid base64 payload: {exc}") from exc
    if not raw.startswith(b"\xff\xd8"):
        raise AaaGameplaySafetyError("Photo Mode snapshots must be JPEG (SOI marker 0xFFD8)")
    photo_id = _safe_segment(body.get("photo_id") or f"photo_{len(raw):x}", "photo_id")
    fname = f"{photo_id}.jpg"
    gallery = _photo_gallery_dir(base_dir)
    gallery.mkdir(parents=True, exist_ok=True)
    (gallery / fname).write_bytes(raw)
    index_path = _photo_index_path(base_dir)
    index = _read_json(index_path)
    photos = [p for p in index.get("photos", []) if p.get("photo_id") != photo_id]
    entry = {
        "photo_id": photo_id,
        "world_id": wid,
        "file": fname,
        "url": f"/v1/media/files/photo_gallery/{fname}",
        "bytes": len(raw),
        "camera": body.get("camera") or {},
        "grade": body.get("grade") or "neutral",
        "taken_at": _utc_now(),
    }
    photos.append(entry)
    _atomic_write_json(index_path, {"photos": photos, "updated_at": _utc_now()})
    return {"ok": True, "schema": SCHEMA, "world_id": wid, "photo": entry,
            "gallery_total": len(photos)}


# ---------------------------------------------------------------------------
# HTTP-style dispatchers
# ---------------------------------------------------------------------------
def handle_aaa_world_get(world_id: str, resource: str, query: dict[str, Any] | None = None,
                         base_dir: Path | None = None) -> dict[str, Any]:
    """GET /v1/worlds/{wid}/{resource} dispatch (read-only)."""
    resource = str(resource or "").lower()
    if resource not in RESOURCES:
        raise AaaGameplaySafetyError(f"Unknown resource {resource!r} (saves/ghosts/party/photos)")
    q = dict(query or {})
    if resource == "saves":
        return _handle_saves_get(world_id, str(q.get("player_id") or ""), q.get("slot"), base_dir)
    if resource == "ghosts":
        return _handle_ghosts_get(world_id, base_dir)
    if resource == "party":
        return _handle_party_get(world_id, base_dir)
    return _handle_photos_get(world_id, base_dir)


def handle_aaa_world_post(world_id: str, resource: str, body: dict[str, Any] | None = None,
                          base_dir: Path | None = None) -> dict[str, Any]:
    """POST /v1/worlds/{wid}/{resource} dispatch (persist)."""
    resource = str(resource or "").lower()
    if resource not in RESOURCES:
        raise AaaGameplaySafetyError(f"Unknown resource {resource!r} (saves/ghosts/party/photos)")
    b = dict(body or {})
    if resource == "saves":
        return _handle_saves_post(world_id, b, base_dir)
    if resource == "ghosts":
        return _handle_ghosts_post(world_id, b, base_dir)
    if resource == "party":
        return _handle_party_post(world_id, b, base_dir)
    return _handle_photos_post(world_id, b, base_dir)


# ---------------------------------------------------------------------------
# Frontend ES Module: All 12 Universal Cross-Genre AAA Gameplay Systems
# ---------------------------------------------------------------------------
AAA_GAMEPLAY_SYSTEMS_JS = r"""// CereWorld Universal 12-System AAA Gameplay Engine (ES Module)
// Served at /v1/media/vendor/cereworld_aaa_gameplay_systems.js

const BIOME_UI_THEMES = {
  neon_harbor:         { bg: 'rgba(8,14,26,0.92)',  border: '#22d3ee', accent: '#22d3ee', accent2: '#f43f5e', text: '#f8fafc', muted: '#cbd5e1', skillTitle: 'Cyberware Deck',      wayColor: 0x22d3ee },
  aethergate_frontier: { bg: 'rgba(20,16,12,0.92)', border: '#f59e0b', accent: '#fbbf24', accent2: '#38bdf8', text: '#fefce8', muted: '#d6d3d1', skillTitle: 'Hero Skill Tree',     wayColor: 0xfbbf24 },
  zen_sanctuary:       { bg: 'rgba(14,22,20,0.92)', border: '#fb923c', accent: '#fbbf24', accent2: '#f472b6', text: '#f8fafc', muted: '#cbd5e1', skillTitle: 'Stance Mastery',      wayColor: 0xf9a8d4 },
  sunset_speedway:     { bg: 'rgba(13,18,30,0.92)', border: '#fb923c', accent: '#fb923c', accent2: '#38bdf8', text: '#f8fafc', muted: '#cbd5e1', skillTitle: 'Pro Tuning Spec',     wayColor: 0xfb923c },
  sunken_catacombs:    { bg: 'rgba(17,12,24,0.93)', border: '#c084fc', accent: '#c084fc', accent2: '#fb7185', text: '#f8fafc', muted: '#d8b4fe', skillTitle: 'Rift Covenant',       wayColor: 0xc084fc },
  taste_arena:         { bg: 'rgba(15,23,42,0.92)', border: '#38bdf8', accent: '#38bdf8', accent2: '#a855f7', text: '#f8fafc', muted: '#cbd5e1', skillTitle: 'Director Talents',    wayColor: 0x38bdf8 },
};

const BIOME_SKILL_TREES = {
  neon_harbor: [
    { id: 'net_breach',    branch: 'Netrunner',  tier: 1, name: 'ICE Breaker',      desc: '+35% Hack & Overheat damage',  stat: { hackMult: 1.35, statusMult: 1.25 } },
    { id: 'net_overclock', branch: 'Netrunner',  tier: 2, name: 'Synaptic Surge',   desc: 'Shock spreads & +20% Crit',    stat: { damageMult: 1.20 } },
    { id: 'net_daemon',    branch: 'Netrunner',  tier: 3, name: 'Ghost Protocol',   desc: 'Boss stagger builds 40% faster', stat: { staggerMult: 1.40 } },
    { id: 'chr_frame',     branch: 'Chrome',     tier: 1, name: 'Subdermal Plating',desc: '+30% Max HP & Rain Resist',    stat: { maxHpBonus: 30 } },
    { id: 'chr_thruster',  branch: 'Chrome',     tier: 2, name: 'Hover Thrusters',  desc: '+35% Cyber-Glide speed',       stat: { glideSpeedMult: 1.35 } },
    { id: 'chr_berserk',   branch: 'Chrome',     tier: 3, name: 'Apex Core',        desc: '+25% Finisher damage',         stat: { damageMult: 1.25 } },
    { id: 'ref_parry',     branch: 'Reflex',     tier: 1, name: 'Kerenzikov Parry', desc: '+45% Timed Parry window',      stat: { parryWindowMult: 1.45 } },
    { id: 'ref_combo',     branch: 'Reflex',     tier: 2, name: 'Katana Flow',      desc: '3-hit combo multiplier +30%',  stat: { damageMult: 1.30 } },
    { id: 'ref_blink',     branch: 'Reflex',     tier: 3, name: 'Sandevistan Edge', desc: 'Parries restore 15% stamina',  stat: { staggerMult: 1.25 } },
  ],
  aethergate_frontier: [
    { id: 'bld_edge',      branch: 'Blade',      tier: 1, name: 'Sunforged Edge',   desc: '+25% 3-Hit Combo damage',      stat: { damageMult: 1.25 } },
    { id: 'bld_riposte',   branch: 'Blade',      tier: 2, name: 'Knight Riposte',   desc: '+45% Timed Parry window',      stat: { parryWindowMult: 1.45 } },
    { id: 'bld_breaker',   branch: 'Blade',      tier: 3, name: 'Drakebreaker',     desc: '+40% Boss Stagger buildup',    stat: { staggerMult: 1.40 } },
    { id: 'arc_ember',     branch: 'Arcane',     tier: 1, name: 'Aether Flame',     desc: 'Burn/Shock DoT +35%',          stat: { statusMult: 1.35 } },
    { id: 'arc_wind',      branch: 'Arcane',     tier: 2, name: 'Gale Cloak',       desc: '+35% Glider lift & speed',     stat: { glideSpeedMult: 1.35 } },
    { id: 'arc_nova',      branch: 'Arcane',     tier: 3, name: 'Spire Resonance',  desc: '+20% All damage',              stat: { damageMult: 1.20 } },
    { id: 'van_aegis',     branch: 'Vanguard',   tier: 1, name: 'Bastion Ward',     desc: '+35 Max HP',                   stat: { maxHpBonus: 35 } },
    { id: 'van_stride',    branch: 'Vanguard',   tier: 2, name: 'Scout Stride',     desc: 'Wider Fog-of-War reveal',      stat: { revealBonus: 12 } },
    { id: 'van_rally',     branch: 'Vanguard',   tier: 3, name: 'Co-op Banner',     desc: '+25% Party boss damage',       stat: { damageMult: 1.25 } },
  ],
  zen_sanctuary: [
    { id: 'zen_wind',      branch: 'Wind',       tier: 1, name: 'Sakura Drift',     desc: '+35% Glider flow speed',       stat: { glideSpeedMult: 1.35 } },
    { id: 'zen_iaido',     branch: 'Wind',       tier: 2, name: 'Iaido Draw',       desc: '+30% 3-Hit Finisher dmg',      stat: { damageMult: 1.30 } },
    { id: 'zen_tempest',   branch: 'Wind',       tier: 3, name: 'Guiding Gale',     desc: '+15m Fog-of-War reveal',       stat: { revealBonus: 15 } },
    { id: 'zen_water',     branch: 'Water',      tier: 1, name: 'Still Mirror',     desc: '+50% Timed Parry window',      stat: { parryWindowMult: 1.50 } },
    { id: 'zen_flow',      branch: 'Water',      tier: 2, name: 'Koi Current',      desc: '+30% Swim & Dodge agility',    stat: { statusMult: 1.25 } },
    { id: 'zen_clarity',   branch: 'Water',      tier: 3, name: 'Clear Mind',       desc: '+35% Posture Break',           stat: { staggerMult: 1.35 } },
    { id: 'zen_stone',     branch: 'Stone',      tier: 1, name: 'Kintsugi Guard',   desc: '+30 Max HP',                   stat: { maxHpBonus: 30 } },
    { id: 'zen_bell',      branch: 'Stone',      tier: 2, name: 'Temple Bell',      desc: '+25% Counter Stagger',         stat: { staggerMult: 1.25 } },
    { id: 'zen_mountain',  branch: 'Stone',      tier: 3, name: 'Unmoved Peak',     desc: '+20% All damage',              stat: { damageMult: 1.20 } },
  ],
  sunset_speedway: [
    { id: 'spd_aero',      branch: 'Aero',       tier: 1, name: 'Carbon Splitter',  desc: '+25% High-speed downforce',    stat: { glideSpeedMult: 1.25 } },
    { id: 'spd_diffuser',  branch: 'Aero',       tier: 2, name: 'Ground Effect',    desc: '+30% Apex stability',          stat: { parryWindowMult: 1.30 } },
    { id: 'spd_drs',       branch: 'Aero',       tier: 3, name: 'Active DRS Wing',  desc: '+25% Top-speed burst',         stat: { damageMult: 1.25 } },
    { id: 'spd_nitro',     branch: 'Nitro',      tier: 1, name: 'Twin-Stage N2O',   desc: '+30% Boost recharge',          stat: { statusMult: 1.30 } },
    { id: 'spd_spool',     branch: 'Nitro',      tier: 2, name: 'Anti-Lag Turbo',   desc: '+35% Launch thrust',           stat: { staggerMult: 1.35 } },
    { id: 'spd_overdrive', branch: 'Nitro',      tier: 3, name: 'Overdrive Map',    desc: '+20% Lap pace bonus',          stat: { damageMult: 1.20 } },
    { id: 'spd_drift',     branch: 'Drift',      tier: 1, name: 'Angle Kit',        desc: '+40% Drift score window',      stat: { parryWindowMult: 1.40 } },
    { id: 'spd_lsd',       branch: 'Drift',      tier: 2, name: '2-Way Diff Lock',  desc: '+30% Tire grip recovery',      stat: { maxHpBonus: 30 } },
    { id: 'spd_ghost',     branch: 'Drift',      tier: 3, name: 'Ghost Slipstream', desc: '+15m Track scan radius',       stat: { revealBonus: 15 } },
  ],
  sunken_catacombs: [
    { id: 'cat_ember',     branch: 'Ember',      tier: 1, name: 'Ashen Flame',      desc: '+35% Burn & Bleed damage',     stat: { statusMult: 1.35 } },
    { id: 'cat_cinder',    branch: 'Ember',      tier: 2, name: 'Cinder Halberd',   desc: '+30% 3-Hit Combo damage',      stat: { damageMult: 1.30 } },
    { id: 'cat_pyre',      branch: 'Ember',      tier: 3, name: 'Rift Ignition',    desc: '+40% Boss Stagger break',      stat: { staggerMult: 1.40 } },
    { id: 'cat_shadow',    branch: 'Shadow',     tier: 1, name: 'Veil Step',        desc: '+45% Timed Parry window',      stat: { parryWindowMult: 1.45 } },
    { id: 'cat_glider',    branch: 'Shadow',     tier: 2, name: 'Wraith Mantle',    desc: '+35% Crypt Glide speed',       stat: { glideSpeedMult: 1.35 } },
    { id: 'cat_reap',      branch: 'Shadow',     tier: 3, name: 'Soul Harvest',     desc: '+20% Finisher damage',         stat: { damageMult: 1.20 } },
    { id: 'cat_warden',    branch: 'Warden',     tier: 1, name: 'Bell Forged',      desc: '+40 Max HP',                   stat: { maxHpBonus: 40 } },
    { id: 'cat_torch',     branch: 'Warden',     tier: 2, name: 'Lantern Sight',    desc: '+15m Catacomb map reveal',     stat: { revealBonus: 15 } },
    { id: 'cat_oath',      branch: 'Warden',     tier: 3, name: 'Unbroken Oath',    desc: '+25% Co-op Raid damage',       stat: { damageMult: 1.25 } },
  ],
};

const BIOME_WAYPOINTS = {
  neon_harbor: [
    { id: 'wp_plaza',     name: 'Neon Rain Plaza',       x: 0,   z: 0,   unlocked: true },
    { id: 'wp_kuro',      name: 'Kuro Ramen Bar',        x: -13, z: -11, unlocked: true },
    { id: 'wp_clinic',    name: 'Dr. Sera Cyber Clinic', x: 14,  z: -8,  unlocked: true },
    { id: 'wp_skybridge', name: 'Skybridge Overlook',    x: 0,   z: -24, unlocked: true },
    { id: 'wp_spinner',   name: 'Spinner-9 Landing Pad', x: -18, z: 7,   unlocked: true },
  ],
  aethergate_frontier: [
    { id: 'wp_gate',      name: 'Aethergate Courtyard',  x: 0,   z: 2,   unlocked: true },
    { id: 'wp_west_cot',  name: 'West Artisan Cottage',  x: -18, z: 14,  unlocked: true },
    { id: 'wp_east_cot',  name: 'East Market Cottage',   x: 20,  z: 12,  unlocked: true },
    { id: 'wp_drake',     name: 'Obsidian Drake Ridge',  x: 22,  z: -16, unlocked: true },
  ],
  zen_sanctuary: [
    { id: 'wp_torii',     name: 'Vermilion Torii Gate',  x: 0,   z: -6,  unlocked: true },
    { id: 'wp_pond',      name: 'Turquoise Koi Bridge',  x: -12, z: -4,  unlocked: true },
    { id: 'wp_pagoda',    name: 'Cedar Pagoda Shrine',   x: 0,   z: -18, unlocked: true },
    { id: 'wp_bamboo',    name: 'Whispering Bamboo Grove',x: 12, z: -10, unlocked: true },
  ],
  sunset_speedway: [
    { id: 'wp_paddock',   name: 'Main Pit Paddock',      x: 0,   z: 0,   unlocked: true },
    { id: 'wp_pit_bay',   name: 'Pit Garage Row',        x: 0,   z: -36, unlocked: true },
    { id: 'wp_north_hair',name: 'North Hairpin',         x: 0,   z: -31, unlocked: true },
    { id: 'wp_east_swe',  name: 'Coastal East Sweeper',  x: 31,  z: 0,   unlocked: true },
  ],
  sunken_catacombs: [
    { id: 'wp_sanctum',   name: 'Central Crypt Sanctum', x: 0,   z: 4,   unlocked: true },
    { id: 'wp_altar',     name: 'Amethyst Rift Altar',   x: 0,   z: -9,  unlocked: true },
    { id: 'wp_bell',      name: 'Bell-Bearer Vault',     x: 0,   z: -19, unlocked: true },
    { id: 'wp_east_wing', name: 'East Causeway Bridge',  x: 34,  z: 0,   unlocked: true },
  ],
};

const BIOME_BOSS_SPECS = {
  neon_harbor:         { id: 'boss_cyber_mech',    name: 'Korrath Cyber Mech',  x: 0,  z: -26, maxHp: 1150, weakness: 'Shock / Overheat',  p2Note: 'Phase 2 deploys twin laser sweep rings — timed Parry (F) breaks chest armor.' },
  aethergate_frontier: { id: 'boss_obsidian_drake',name: 'Obsidian Drake',      x: 26, z: -20, maxHp: 1200, weakness: 'Bleed / Aether',    p2Note: 'Phase 2 ignites molten ground fissures — Glide or Parry swoop to stagger.' },
  zen_sanctuary:       { id: 'boss_kintsugi_oni',  name: 'Kintsugi Shrine Oni', x: 0,  z: -24, maxHp: 1080, weakness: 'Parry / Shock',     p2Note: 'Phase 2 unleashes cherry-storm shockwaves — timed Parry breaks posture instantly.' },
  sunset_speedway:     { id: 'boss_apex_rival',    name: 'Apex Phantom GT',     x: 31, z: 0,   maxHp: 1050, weakness: 'Slipstream / Nitro',p2Note: 'Phase 2 activates twin-turbo overtakes — hold inner kerb line.' },
  sunken_catacombs:    { id: 'boss_bell_warden',   name: 'Bell-Bearer Warden',  x: 0,  z: -22, maxHp: 1250, weakness: 'Burn / Parry',      p2Note: 'Phase 2 tolls the Drowned Bell causing expanding sonic rings — Parry on flash.' },
};

const BIOME_ENDGAME_ENEMIES = {
  aethergate_frontier: [
    { id: 'aether_vanguard', name: 'Aether Vanguard', minLevel: 30, hp: 320, telegraph: 'parry_rush', weakness: 'Bleed / Aether', loot: 'aether_shard' },
    { id: 'aether_elite', name: 'Aether Elite', minLevel: 50, hp: 580, telegraph: 'aoe_shockwave', weakness: 'Shock / Overheat', loot: 'aether_core' },
    { id: 'aether_apex', name: 'Aether Paragon Apex', minLevel: 75, hp: 950, telegraph: 'phase_shield_break', weakness: 'Parry / Stagger', loot: 'aether_paragon_essence' },
  ],
  neon_harbor: [
    { id: 'neon_vanguard', name: 'Neon Enforcer', minLevel: 30, hp: 340, telegraph: 'parry_rush', weakness: 'Shock / Overheat', loot: 'neon_chip' },
    { id: 'neon_elite', name: 'Neon Cyber-Samurai', minLevel: 50, hp: 600, telegraph: 'aoe_shockwave', weakness: 'Burn / Bleed', loot: 'neon_blade_core' },
    { id: 'neon_apex', name: 'Neon Paragon Apex', minLevel: 75, hp: 980, telegraph: 'phase_shield_break', weakness: 'Parry / Stagger', loot: 'neon_paragon_core' },
  ],
  zen_sanctuary: [
    { id: 'zen_vanguard', name: 'Bamboo Stalker', minLevel: 30, hp: 300, telegraph: 'parry_rush', weakness: 'Parry / Shock', loot: 'zen_leaf' },
    { id: 'zen_elite', name: 'Shrine Guardian', minLevel: 50, hp: 560, telegraph: 'aoe_shockwave', weakness: 'Burn / Bleed', loot: 'zen_soul_ember' },
    { id: 'zen_apex', name: 'Zen Paragon Apex', minLevel: 75, hp: 920, telegraph: 'phase_shield_break', weakness: 'Parry / Stagger', loot: 'zen_paragon_soul' },
  ],
  sunset_speedway: [
    { id: 'speed_vanguard', name: 'Rival Racer', minLevel: 30, hp: 280, telegraph: 'parry_rush', weakness: 'Slipstream / Nitro', loot: 'speed_turbo_part' },
    { id: 'speed_elite', name: 'Drift Phantom', minLevel: 50, hp: 540, telegraph: 'aoe_shockwave', weakness: 'Burn / Overheat', loot: 'speed_drift_core' },
    { id: 'speed_apex', name: 'Speedway Paragon Apex', minLevel: 75, hp: 900, telegraph: 'phase_shield_break', weakness: 'Parry / Stagger', loot: 'speed_paragon_engine' },
  ],
  sunken_catacombs: [
    { id: 'sunken_vanguard', name: 'Drowned Skeleton', minLevel: 30, hp: 360, telegraph: 'parry_rush', weakness: 'Burn / Parry', loot: 'sunken_bone' },
    { id: 'sunken_elite', name: 'Crypt Warden', minLevel: 50, hp: 620, telegraph: 'aoe_shockwave', weakness: 'Shock / Overheat', loot: 'sunken_rune' },
    { id: 'sunken_apex', name: 'Abyssal Paragon Apex', minLevel: 75, hp: 1000, telegraph: 'phase_shield_break', weakness: 'Parry / Stagger', loot: 'sunken_paragon_essence' },
  ],
  taste_arena: [
    { id: 'taste_vanguard', name: 'Spicy Pepper Golem', minLevel: 30, hp: 310, telegraph: 'parry_rush', weakness: 'Water / Chill', loot: 'taste_spice' },
    { id: 'taste_elite', name: 'Undercooked Brute', minLevel: 50, hp: 570, telegraph: 'aoe_shockwave', weakness: 'Burn / Fire', loot: 'taste_flame_core' },
    { id: 'taste_apex', name: 'Culinary Paragon Apex', minLevel: 75, hp: 940, telegraph: 'phase_shield_break', weakness: 'Parry / Stagger', loot: 'taste_paragon_recipe' },
  ],
  founders_campus: [
    { id: 'founder_vanguard', name: 'Prototype Drone', minLevel: 30, hp: 290, telegraph: 'parry_rush', weakness: 'Shock / Overload', loot: 'founder_chip' },
    { id: 'founder_elite', name: 'Venture Capitalist Mech', minLevel: 50, hp: 550, telegraph: 'aoe_shockwave', weakness: 'Burn / Bleed', loot: 'founder_investor_core' },
    { id: 'founder_apex', name: 'Campus Paragon Apex', minLevel: 75, hp: 910, telegraph: 'phase_shield_break', weakness: 'Parry / Stagger', loot: 'founder_paragon_diploma' },
  ],
  chat_sandbox: [
    { id: 'chat_vanguard', name: 'Glitch Sprite', minLevel: 30, hp: 270, telegraph: 'parry_rush', weakness: 'Parry / Shock', loot: 'chat_data_fragment' },
    { id: 'chat_elite', name: 'Language Barrier Beast', minLevel: 50, hp: 530, telegraph: 'aoe_shockwave', weakness: 'Burn / Overheat', loot: 'chat_translation_core' },
    { id: 'chat_apex', name: 'Sandbox Paragon Apex', minLevel: 75, hp: 890, telegraph: 'phase_shield_break', weakness: 'Parry / Stagger', loot: 'chat_paragon_protocol' },
  ],
};

const BIOME_IDLE_NPC_LINES = {
  aethergate_frontier: [
    'The Aether Spire hums louder at dusk. Stay sharp.',
    'I saw a drake circle the ridge this morning. Keep your guard up.',
  ],
  neon_harbor: [
    'The rain never stops here. Keeps the cyber-criminals honest.',
    'Heard the Synth-Drones are acting up again near the pier.',
  ],
  zen_sanctuary: [
    'The koi pond is calm today. A good day for reflection.',
    'Listen to the bamboo. It whispers secrets to the patient.',
  ],
  sunset_speedway: [
    'Keep your tires warm and your eyes on the horizon.',
    'The North Hairpin is tricky when the sun glares. Use your drift.',
  ],
  sunken_catacombs: [
    'The bells toll for those who disturb the quiet. Be warned.',
    'Amethyst glows in the dark. But so do the eyes of the drowned.',
  ],
  taste_arena: [
    'The aroma of saffron and smoked paprika fills the air. Hungry?',
    'Chef Amara is testing a new spice blend. Proceed with caution.',
  ],
  founders_campus: [
    "Innovation doesn't sleep. Neither do we.",
    'The Venture Beacon is lit. Someone is about to pitch.',
  ],
  chat_sandbox: [
    'Aria says hello to all who wander the Starlight Courtyard.',
    'Polyglot Cafe is serving translations today. Try a phrase!',
  ],
};

const BIOME_WORLD_EVENTS = {
  neon_harbor:         { id: 'ev_drone_chase',   title: 'Rogue Synth-Drone Interception', x: -10, z: -14, duration: 90, rewardXp: 240, rewardGold: 180 },
  aethergate_frontier: { id: 'ev_aether_rift',   title: 'Unstable Aether Rift Surge',     x: -14, z: 10,  duration: 90, rewardXp: 260, rewardGold: 200 },
  zen_sanctuary:       { id: 'ev_spirit_lantern',title: 'Twilight Spirit Lantern Ritual', x: -10, z: -6,  duration: 90, rewardXp: 220, rewardGold: 160 },
  sunset_speedway:     { id: 'ev_drift_gauntlet',title: 'Sunset Drift-Chain Gauntlet',    x: 28,  z: -8,  duration: 90, rewardXp: 250, rewardGold: 220 },
  sunken_catacombs:    { id: 'ev_bell_surge',    title: 'Abyssal Bell Resonance Surge',   x: 12,  z: -12, duration: 90, rewardXp: 270, rewardGold: 210 },
};

const DEFAULT_KEYBINDS = {
  lockOn: 'Tab',
  parry: 'KeyF',
  comboAttack: 'KeyJ',
  questLog: 'KeyL',
  skillTree: 'KeyK',
  worldMap: 'KeyM',
  codex: 'KeyC',
  party: 'KeyY',
  photoMode: 'KeyP',
  accessibility: 'KeyO',
  saveMenu: 'KeyG',
  dialogue: 'KeyT',
};

const COLORBLIND_PALETTES = {
  off:          { danger: '#f43f5e', safe: '#22c55e', info: '#38bdf8', warn: '#f59e0b' },
  deuteranopia: { danger: '#d55e00', safe: '#0072b2', info: '#56b4e9', warn: '#e69f00' },
  protanopia:   { danger: '#e69f00', safe: '#0072b2', info: '#56b4e9', warn: '#f0e442' },
  tritanopia:   { danger: '#d55e00', safe: '#009e73', info: '#cc79a7', warn: '#f0e442' },
};

const PHOTO_GRADES = {
  standard:          'none',
  blade_runner_noir: 'contrast(1.18) saturate(1.22) hue-rotate(-8deg)',
  ghibli_warm:       'contrast(1.04) saturate(1.28) sepia(0.14) brightness(1.06)',
  golden_hour:       'contrast(1.10) saturate(1.32) sepia(0.24) brightness(1.04)',
  monochrome:        'grayscale(1.0) contrast(1.25)',
};

let _aaa = null;

function _esc(s){
  return String(s == null ? '' : s).replace(/[&<>"']/g, c => ({ '&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;' }[c]));
}

export function initAaaGameplaySystems(ctx){
  if (_aaa && _aaa.rootEl && _aaa.rootEl.parentNode) {
    _aaa.rootEl.parentNode.removeChild(_aaa.rootEl);
  }
  const THREE = ctx.THREE;
  const scene = ctx.scene;
  const worldId = String(ctx.worldId || 'aethergate_frontier');
  const playerId = String(ctx.playerId || 'player_1');
  const theme = BIOME_UI_THEMES[worldId] || BIOME_UI_THEMES.aethergate_frontier;

  // Load persisted accessibility/keybind preferences from localStorage
  let savedPrefs = {};
  try { savedPrefs = JSON.parse(localStorage.getItem('cere_aaa_prefs_v1') || '{}') || {}; } catch(_){}

  const state = {
    worldId,
    playerId,
    theme,
    level: 1,
    xp: 0,
    gold: 250,
    skillPoints: 2,
    climaxComplete: false,
    unlockedSkills: [],
    reputation: { syndicate: 0, wardens: 10, artisans: 5 },
    questFlags: {},
    wayfindingPulse: 0,
    activeModal: null,
    // #1 Combat: Lock-On, 3-Hit Combo, Timed Parry, 4 Status Effects
    combat: {
      lockedTargetId: null,
      lockedTargetPos: null,
      comboStep: 0,
      comboTimer: 0,
      lastHitDamage: 0,
      parryActiveTimer: 0,
      parrySuccessCount: 0,
      statusEffects: [], // { targetId, type, remaining, stacks, dps }
    },
    // #1B Real Two-Way Player Survival, Potions, Gear Scaling & Death/Respawn
    player: {
      hp: 100,
      maxHp: 100,
      potions: 3,
      maxPotions: 3,
      potionCooldown: 0,
      armorRating: 0.0,
      weaponMult: 1.0,
      gearTier: 1,
      invulnTimer: 0,
      dodgeIframes: 0,
      dead: false,
      deathCount: 0,
      respawnTimer: 0,
      lastDeathCause: '',
      lastDeathPos: null,
      shrinePos: [0, 0, 0],
      closeCalls: 0,
      damageTakenTotal: 0,
      parriesBlocked: 0,
      hitsAvoided: 0,
    },
    // #1C Active Stealth Detection & Enemy Patrol Packs
    stealth: {
      crouched: false,
      alertLevel: 0,
      detectedCount: 0,
      status: 'hidden', // hidden | suspicious | spotted
    },
    mobs: (() => {
      const roster = BIOME_ENDGAME_ENEMIES[worldId] || BIOME_ENDGAME_ENEMIES.aethergate_frontier;
      const m0 = roster[0] || { id: 'mob_scout', name: 'District Scout' };
      const m1 = roster[1] || { id: 'mob_elite', name: 'District Sentinel' };
      return [
        { id: m0.id + '_1', name: m0.name, tier: 'trash', x: 10, z: -12, homeX: 10, homeZ: -12, hp: 90, maxHp: 90, damage: 14, aggroRange: 9.5, leashRange: 22.0, attackCd: 0, facingYaw: 0, alertState: 'patrol', alive: true, respawnTimer: 0 },
        { id: m1.id + '_2', name: m1.name, tier: 'elite', x: -12, z: -15, homeX: -12, homeZ: -15, hp: 220, maxHp: 220, damage: 24, aggroRange: 11.0, leashRange: 25.0, attackCd: 0, facingYaw: Math.PI * 0.5, alertState: 'patrol', alive: true, respawnTimer: 0 },
      ];
    })(),
    // #1D Competitive Racing AI Win/Loss Loop (Sunset Speedway & Grand Prix Trials)
    race: {
      active: false,
      rivalName: worldId === 'sunset_speedway' ? 'Rina' : 'Apex Rival',
      rivalLapSec: 54.2,
      lastPlayerLapSec: null,
      result: 'idle', // idle | racing | won | lost
      wins: 0,
      losses: 0,
    },
    // #2 Dialogue & Subtitles
    dialogue: {
      open: false,
      npcId: null,
      speaker: '',
      line: '',
      choices: [],
      history: [],
      subtitle: { speaker: '', text: '', timer: 0 },
      catalog: [],
    },
    // #3 Quests & 3D Diegetic Wayfinding
    quests: {
      activeId: null,
      list: [],
    },
    // #4 Multi-Phase Boss State Machine
    boss: (() => {
      const sp = BIOME_BOSS_SPECS[worldId] || BIOME_BOSS_SPECS.aethergate_frontier;
      return {
        id: sp.id, name: sp.name, x: sp.x, z: sp.z,
        hp: sp.maxHp, maxHp: sp.maxHp, phase: 1,
        stagger: 0, maxStagger: 100, stunnedTimer: 0,
        attackState: 'idle', attackTimer: 2.2, telegraphRadius: 0,
        weakness: sp.weakness, p2Note: sp.p2Note, defeats: 0,
        engaged: false,
      };
    })(),
    // #6 World Map, Fog-of-War (16x16 grid), Fast-Travel Waypoints
    map: {
      zoom: 1.65,
      fogGrid: new Array(256).fill(0),
      waypoints: (BIOME_WAYPOINTS[worldId] || BIOME_WAYPOINTS.aethergate_frontier).map(w => ({ ...w })),
      lastFastTravel: null,
    },
    // #7 Expressive Vertical Traversal
    traversal: {
      jumpsUsed: 0,
      maxJumps: 2,
      isGliding: false,
      isSwimming: false,
      mantleCount: 0,
      doubleJumpCount: 0,
      glideSeconds: 0,
      spaceHeld: false,
    },
    // #8 Real-Time Dynamic Day/Night & Live Weather
    environment: {
      timeOfDay: worldId === 'neon_harbor' ? 21.5 : (worldId === 'sunken_catacombs' ? 23.0 : (worldId === 'sunset_speedway' ? 17.5 : 10.5)),
      cycleSpeed: 0.08, // hours per second (gentle cycle)
      paused: false,
      weather: worldId === 'neon_harbor' ? 'rain' : (worldId === 'zen_sanctuary' ? 'petals_ash' : (worldId === 'sunken_catacombs' ? 'mist' : 'clear')),
      npcWeatherReaction: worldId === 'neon_harbor' ? 'shelter_umbrella' : 'normal',
      duskLanternGlow: 0.0,
    },
    // #9 Emergent World Events & Codex / Bestiary
    worldEvent: {
      active: false,
      spec: BIOME_WORLD_EVENTS[worldId] || BIOME_WORLD_EVENTS.aethergate_frontier,
      remainingSec: 0,
      completedCount: 0,
    },
    endgameEnemies: (BIOME_ENDGAME_ENEMIES[worldId] || BIOME_ENDGAME_ENEMIES.aethergate_frontier).map(e => ({ ...e })),
    codex: {
      tab: 'lore',
      query: '',
      discoveredLore: [
        { id: 'lore_01', title: 'Chronicle of ' + worldId.replace(/_/g, ' '), category: 'World History', text: 'Recorded field dossier on district factions, landmarks, and local customs.' },
        { id: 'lore_02', title: 'Tactical Boss Compendium', category: 'Combat Intel', text: 'Timed Parry (F) during red telegraph flashes builds heavy posture break.' },
      ],
      bestiary: [
        ...Object.entries(BIOME_BOSS_SPECS).map(([wid, b]) => ({
          id: b.id, name: b.name, biome: wid, weakness: b.weakness, p2Note: b.p2Note, seen: wid === worldId,
        })),
        ...(BIOME_ENDGAME_ENEMIES[worldId] || []).map(e => ({
          id: e.id, name: e.name, biome: worldId, weakness: e.weakness, telegraph: e.telegraph, seen: true,
        })),
      ],
    },
    // #10 Persistent Cloud Saves
    saves: {
      slots: { autosave: { empty: true }, slot_1: { empty: true }, slot_2: { empty: true }, slot_3: { empty: true } },
      lastSavedSlot: null,
      lastLoadedSlot: null,
    },
    // #11 Co-op Party & Speedway Ghost Replay
    multiplayer: {
      partyId: null,
      parties: {},
      sharedBossHp: 100,
      ghostRecording: [],
      ghostRecordTimer: 0,
      ghostLapStart: 0,
      ghostPlayback: null, // { player_id, lap_sec, samples }
      ghostPlaybackT: 0,
      ghosts: [],
    },
    // #12 Photo Mode & Accessibility / Keybinds
    photoMode: {
      active: false,
      fov: 55,
      grade: 'standard',
      hideHud: false,
      lastPhotoUrl: null,
      galleryCount: 0,
      savedFov: 60,
    },
    accessibility: {
      subtitles: savedPrefs.subtitles !== undefined ? !!savedPrefs.subtitles : true,
      fontScale: Number(savedPrefs.fontScale || 100),
      colorblind: String(savedPrefs.colorblind || 'off'),
      reducedMotion: !!savedPrefs.reducedMotion,
      highContrast: !!savedPrefs.highContrast,
      keybinds: Object.assign({}, DEFAULT_KEYBINDS, savedPrefs.keybinds || {}),
      rebindingAction: null,
    },
  };

  // Seed default biome quests & dialogue immediately (enriched asynchronously from /studio-config)
  function _seedDefaultNarrative(){
    const boss = state.boss;
    const wp = state.map.waypoints[1] || state.map.waypoints[0];
    const endgameApex = (BIOME_ENDGAME_ENEMIES[worldId] || BIOME_ENDGAME_ENEMIES.aethergate_frontier).find(e => e.minLevel >= 75) || { name: 'Paragon Apex', id: 'apex' };

    // q_main_1: Core Onboarding & Signature Hook
    // neon_harbor: eat at Kuro Ramen Bar before confronting the threat
    const mainStages = worldId === 'neon_harbor' ? [
      { title: 'Eat at Kuro Midnight Ramen', x: -8.5, z: -11.5, done: false },
      { title: 'Interrogate Local Contact & Choose Faction Stance', x: (state.map.waypoints[2] || wp).x, z: (state.map.waypoints[2] || wp).z, done: false },
      { title: 'Confront ' + boss.name + ' (Break Phase 2)', x: boss.x, z: boss.z, done: false },
    ] : worldId === 'founders_campus' ? [
      { title: 'Step onto the Demo Day Waterfront Stage', x: 0, z: -14, done: false },
      { title: 'Visit Soundproof Mentor Pod Alpha with Maya Chen', x: -8, z: 14, done: false },
      { title: 'Launch your 3D Prototype at Venture Beacon', x: 0, z: -26, done: false },
    ] : worldId === 'chat_sandbox' ? [
      { title: 'Greet Aria at the Starlight Lantern Courtyard', x: 0, z: -8, done: false },
      { title: 'Try a 30-Language phrase at Polyglot Cafe', x: 14, z: -6, done: false },
      { title: 'Hang a lantern or tap Find New People', x: 0, z: -14, done: false },
    ] : worldId === 'taste_arena' ? [
      { title: 'Inspect the Golden Hearth Showdown Stage', x: 0, z: -6, done: false },
      { title: 'Visit Chef Amara at the Master Pantry', x: -16, z: -12, done: false },
      { title: 'Challenge Grand Maître Ignis at the Colosseum', x: 0, z: -22, done: false },
    ] : worldId === 'zen_sanctuary' ? [
      { title: 'Chase the Golden Koi Spirit through the Wind-Rings', x: -12, z: -4, done: false },
      { title: 'Investigate ' + wp.name, x: wp.x, z: wp.z, done: false },
      { title: 'Confront ' + boss.name + ' (Break Phase 2)', x: boss.x, z: boss.z, done: false },
    ] : [
      { title: 'Investigate ' + wp.name, x: wp.x, z: wp.z, done: false },
      { title: 'Interrogate Local Contact & Choose Faction Stance', x: (state.map.waypoints[2] || wp).x, z: (state.map.waypoints[2] || wp).z, done: false },
      { title: 'Confront ' + boss.name + ' (Break Phase 2)', x: boss.x, z: boss.z, done: false },
    ];

    // q_side_2: District Exploration, Chest Hunt & Ambient Lore Contract
    const sideStages = [
      { title: 'Explore ' + (state.map.waypoints[0] || wp).name + ' and locate hidden supply cache', x: (state.map.waypoints[0] || wp).x, z: (state.map.waypoints[0] || wp).z, done: false },
      { title: 'Recover 3 ambient lore fragments from district corners', x: (state.map.waypoints[2] || wp).x, z: (state.map.waypoints[2] || wp).z, done: false },
      { title: 'Report findings to local contact for reward', x: (state.map.waypoints[1] || wp).x, z: (state.map.waypoints[1] || wp).z, done: false },
    ];

    // q_endgame_3: Lv.50+ Paragon Mastery Contract
    const endgameStages = [
      { title: 'Reach Level 50 to unlock Paragon Mastery', x: 0, z: 0, done: false },
      { title: 'Defeat ' + endgameApex.name + ' in ' + worldId.replace(/_/g, ' '), x: boss.x, z: boss.z, done: false },
      { title: 'Claim Paragon rewards and ascend', x: 0, z: 0, done: false },
    ];

    state.quests.list = [
      {
        id: 'q_main_1',
        title: worldId === 'neon_harbor' ? 'Signal in the Rain'
             : worldId === 'sunset_speedway' ? 'Apex Qualifying Trial'
             : worldId === 'zen_sanctuary' ? 'Echoes of the Cedar Shrine'
             : worldId === 'sunken_catacombs' ? 'Toll of the Drowned Bell'
             : worldId === 'taste_arena' ? 'Grand Hearth Culinary Showdown'
             : worldId === 'founders_campus' ? 'Demo Day: Waterfront Pitch'
             : worldId === 'chat_sandbox' ? 'Starlight Welcome: Meet Aria'
             : 'Oath of the Aether Spire',
        stage: 0,
        stages: mainStages,
        completed: false,
        branchOutcome: null,
      },
      {
        id: 'q_side_2',
        title: 'District Exploration & Lore Hunt',
        stage: 0,
        stages: sideStages,
        completed: false,
        branchOutcome: null,
      },
      {
        id: 'q_endgame_3',
        title: 'Paragon Mastery: ' + endgameApex.name,
        stage: 0,
        stages: endgameStages,
        completed: false,
        branchOutcome: null,
      },
    ];
    state.quests.activeId = 'q_main_1';
    state.dialogue.catalog = [
      {
        npcId: 'lead_contact',
        speaker: worldId === 'neon_harbor' ? 'Detective Vance'
               : worldId === 'zen_sanctuary' ? 'Hana Shrine Keeper'
               : worldId === 'sunset_speedway' ? 'Marshal Vega'
               : worldId === 'sunken_catacombs' ? 'Ash Peddler'
               : worldId === 'taste_arena' ? 'Chef Amara'
               : worldId === 'founders_campus' ? 'Host Maya Chen'
               : worldId === 'chat_sandbox' ? 'Aria'
               : 'Guide Aurelia',
        line: 'The district is shifting fast. Decide how we handle the threat ahead — stealth diplomacy or direct strike?',
        choices: [
          { label: 'Share intel with the Wardens (+15 Wardens Rep, +60 Gold)', faction: 'wardens', repDelta: 15, goldDelta: 60, xpDelta: 90, flag: 'allied_wardens', reply: 'Wise call. The Wardens unlocked priority intel on the boss telegraph.' },
          { label: 'Cut a back-alley deal with the Syndicate (+15 Syndicate Rep, +120 Gold)', faction: 'syndicate', repDelta: 15, goldDelta: 120, xpDelta: 75, flag: 'syndicate_pact', reply: 'Bold move. Take these credits — just watch your back when Phase 2 starts.' },
          { label: 'Go solo and challenge the guardian head-on (+150 XP)', faction: 'artisans', repDelta: 10, goldDelta: 40, xpDelta: 150, flag: 'lone_wolf', reply: 'Respect. Keep your Parry ready when the ground ring flashes crimson.' },
        ],
      },
    ];
  }
  _seedDefaultNarrative();

  // Enrich quests, dialogue & lore from real Studio Config asynchronously
  fetch('/v1/worlds/' + encodeURIComponent(worldId) + '/studio-config')
    .then(r => r.ok ? r.json() : null)
    .then(cfg => {
      if (!cfg) return;
      const sc = cfg.config || cfg;
      if (Array.isArray(sc.missions) && sc.missions.length) {
        const firstTitle = String(sc.missions[0].title || sc.missions[0].name || '').toLowerCase();
        const isFallbackLeak = (worldId === 'founders_campus' || worldId === 'chat_sandbox' || worldId === 'taste_arena')
          && (firstTitle.includes('dry aqueduct') || firstTitle.includes('aether spire'));
        if (!isFallbackLeak) {
          const mapped = sc.missions.slice(0, 4).map((m, i) => ({
            id: m.id || ('q_sc_' + i),
            title: m.title || m.name || ('Mission ' + (i + 1)),
            stage: 0,
            stages: (Array.isArray(m.stages) && m.stages.length ? m.stages : [
              { title: m.objective || m.description || 'Investigate district lead' },
              { title: 'Resolve faction complication' },
              { title: 'Claim objective & report back' },
            ]).map((st, si) => ({
              title: typeof st === 'string' ? st : (st.title || st.step || ('Stage ' + (si + 1))),
              x: (state.map.waypoints[si % state.map.waypoints.length] || { x: 0 }).x,
              z: (state.map.waypoints[si % state.map.waypoints.length] || { z: -10 }).z,
              done: false,
            })),
            completed: false,
            branchOutcome: null,
          }));
          if (worldId === 'zen_sanctuary' && mapped.length > 0) {
            const firstStages = mapped[0].stages || [];
            if (!firstStages.some(s => String(s.title || '').toLowerCase().includes('koi spirit'))) {
              mapped[0].stages = [
                { title: 'Chase the Golden Koi Spirit through the Wind-Rings', x: -12, z: -4, done: false },
                ...firstStages,
              ];
            }
          }
          state.quests.list = mapped;
          state.quests.activeId = mapped[0].id;
        }
      }
      if (Array.isArray(sc.lore_shards) && sc.lore_shards.length) {
        sc.lore_shards.slice(0, 10).forEach((ls, idx) => {
          state.codex.discoveredLore.push({
            id: ls.id || ('shard_' + idx),
            title: ls.title || ('Data Shard #' + (idx + 1)),
            category: ls.district || 'Lore Shard',
            text: ls.text || ls.body || ls.summary || '',
          });
        });
      }
      if (Array.isArray(sc.dialogue) && sc.dialogue.length) {
        const d0 = sc.dialogue[0];
        if (d0 && (d0.text || d0.line)) {
          const chs = Array.isArray(d0.choices) && d0.choices.length
            ? d0.choices.slice(0, 3).map((c, ci) => ({
                label: typeof c === 'string' ? c : (c.label || c.text || ('Option ' + (ci + 1))),
                faction: (c && c.faction) || (ci === 0 ? 'wardens' : 'syndicate'),
                repDelta: Number((c && c.rep_delta) || 12),
                goldDelta: Number((c && c.gold_delta) || (60 + ci * 30)),
                xpDelta: Number((c && c.xp_delta) || 100),
                flag: (c && c.flag) || ('choice_' + ci),
                reply: (c && (c.reply || c.outcome)) || 'Your decision shifts the balance of the district.',
              }))
            : state.dialogue.catalog[0].choices;
          state.dialogue.catalog.unshift({
            npcId: d0.npc_id || d0.speaker || 'lead_contact',
            speaker: d0.speaker || d0.npc_name || state.dialogue.catalog[0].speaker,
            line: d0.text || d0.line,
            choices: chs,
          });
        }
      }
      _renderQuestTracker();
    })
    .catch(() => {});

  // ── 3D Visual Props in Scene (all inside dedicated group) ──
  const aaa3dGroup = new THREE.Group();
  aaa3dGroup.name = 'CereWorldAaaSystems3D';
  aaa3dGroup.userData.isUtilitySurface = true;
  scene.add(aaa3dGroup);

  // #1 3D Lock-On Reticle Ring
  const lockReticle = new THREE.Mesh(
    new THREE.TorusGeometry(0.95, 0.055, 8, 32),
    new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.92 })
  );
  lockReticle.rotation.x = Math.PI / 2;
  lockReticle.visible = false;
  lockReticle.userData.isUtilitySurface = true;
  aaa3dGroup.add(lockReticle);

  // #1 Parry Golden Flash Ring
  const parryFlash = new THREE.Mesh(
    new THREE.RingGeometry(0.4, 1.5, 24),
    new THREE.MeshBasicMaterial({ color: 0xfde047, transparent: true, opacity: 0.0, side: THREE.DoubleSide, depthWrite: false })
  );
  parryFlash.rotation.x = -Math.PI / 2;
  parryFlash.visible = false;
  parryFlash.userData.isUtilitySurface = true;
  aaa3dGroup.add(parryFlash);

  // #3 3D Diegetic Wayfinding Motes (on-demand [G] Guiding Wind pulse — hidden by default so player never emits a constant waist stream!)
  const wayGeo = new THREE.OctahedronGeometry(0.06, 0);
  const wayMat = new THREE.MeshStandardMaterial({ color: theme.wayColor, emissive: theme.wayColor, emissiveIntensity: 0.85, roughness: 0.25, metalness: 0.35, transparent: true, opacity: 0.0 });
  const wayMotesMesh = new THREE.InstancedMesh(wayGeo, wayMat, 16);
  wayMotesMesh.visible = false;
  wayMotesMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  wayMotesMesh.userData.isUtilitySurface = true;
  aaa3dGroup.add(wayMotesMesh);
  const _wayDummy = new THREE.Object3D();
  const wayMotes = { length: 16, mesh: wayMotesMesh, dummy: _wayDummy };

  // #4 3D Boss Telegraph Ground Ring
  const bossTelegraphRing = new THREE.Mesh(
    new THREE.RingGeometry(1.2, 5.2, 36),
    new THREE.MeshBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.55, side: THREE.DoubleSide, depthWrite: false })
  );
  bossTelegraphRing.rotation.x = -Math.PI / 2;
  bossTelegraphRing.visible = false;
  bossTelegraphRing.userData.isUtilitySurface = true;
  aaa3dGroup.add(bossTelegraphRing);

  // #7 3D Biome Glider / Cyber-Hover Wings + Double-Jump Ring
  const gliderWings = new THREE.Group();
  const wingMat = new THREE.MeshStandardMaterial({ color: theme.wayColor, emissive: theme.wayColor, emissiveIntensity: 0.55, roughness: 0.3, metalness: 0.35, transparent: true, opacity: 0.72, side: THREE.DoubleSide });
  const wL = new THREE.Mesh(new THREE.BoxGeometry(1.4, 0.05, 0.55), wingMat); wL.position.set(-0.85, 1.45, -0.2); wL.rotation.z = 0.14;
  const wR = new THREE.Mesh(new THREE.BoxGeometry(1.4, 0.05, 0.55), wingMat); wR.position.set(0.85, 1.45, -0.2); wR.rotation.z = -0.14;
  gliderWings.add(wL, wR);
  gliderWings.visible = false;
  gliderWings.userData.isUtilitySurface = true;
  aaa3dGroup.add(gliderWings);

  const jumpRing = new THREE.Mesh(
    new THREE.RingGeometry(0.35, 1.05, 24),
    new THREE.MeshBasicMaterial({ color: theme.wayColor, transparent: true, opacity: 0.0, side: THREE.DoubleSide, depthWrite: false })
  );
  jumpRing.rotation.x = -Math.PI / 2;
  jumpRing.visible = false;
  jumpRing.userData.isUtilitySurface = true;
  aaa3dGroup.add(jumpRing);

  // #9 3D World Event Beacon Pillar
  const eventBeacon = new THREE.Mesh(
    new THREE.CylinderGeometry(0.55, 1.15, 26, 12, 1, true),
    new THREE.MeshBasicMaterial({ color: 0xfbbf24, transparent: true, opacity: 0.34, side: THREE.DoubleSide, depthWrite: false })
  );
  eventBeacon.visible = false;
  eventBeacon.userData.isUtilitySurface = true;
  aaa3dGroup.add(eventBeacon);

  // #12 P12 Diegetic Active Quest Beacon — sleek subtle halo, no harsh flat fill.
  // S106 polish: low-opacity additive ring + faint beam + small octahedron.
  const questBeacon = new THREE.Group();
  const qbRing = new THREE.Mesh(
    new THREE.RingGeometry(0.68, 0.78, 32),
    new THREE.MeshBasicMaterial({ color: 0xfacc15, transparent: true, opacity: 0.22, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false })
  );
  qbRing.rotation.x = -Math.PI / 2;
  qbRing.position.y = 0.06;
  const qbBeam = new THREE.Mesh(
    new THREE.CylinderGeometry(0.10, 0.24, 1.8, 12, 1, true),
    new THREE.MeshBasicMaterial({ color: 0xfde68a, transparent: true, opacity: 0.04, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false })
  );
  qbBeam.position.y = 0.9;
  const qbDiamond = new THREE.Mesh(
    new THREE.OctahedronGeometry(0.14, 0),
    new THREE.MeshStandardMaterial({ color: 0xfacc15, emissive: 0xf59e0b, emissiveIntensity: 0.9, roughness: 0.25, metalness: 0.4 })
  );
  qbDiamond.position.y = 2.15;
  questBeacon.add(qbRing, qbBeam, qbDiamond);
  questBeacon.visible = false;
  qbBeam.visible = false;
  qbDiamond.visible = false;
  questBeacon.userData.isUtilitySurface = true;
  questBeacon.userData.diamond = qbDiamond;
  questBeacon.userData.ring = qbRing;
  aaa3dGroup.add(questBeacon);

  // Welcoming Spawn Guide NPC + Warm Glowing Lantern Archway for gentle first-load orientation.
  const spawnGuideGroup = new THREE.Group();
  if (['zen_sanctuary', 'taste_arena', 'founders_campus', 'chat_sandbox'].includes(worldId)) {
    const ghInit = (ctx && typeof ctx.groundHeightAt === 'function') ? ctx.groundHeightAt : (() => 0);
    spawnGuideGroup.position.set(2.8, ghInit(2.8, -8.5), -8.5);
    const guideLanternOrb = new THREE.Mesh(
      new THREE.SphereGeometry(0.18, 16, 12),
      new THREE.MeshStandardMaterial({ color: 0xfef3c7, emissive: 0xfbbf24, emissiveIntensity: 1.25, roughness: 0.22, metalness: 0.0 })
    );
    guideLanternOrb.position.set(0.48, 1.18, 0.04);
    const fireflies = [
      new THREE.Vector3(0.0, 0.55, 0.0),
      new THREE.Vector3(-0.28, 0.78, 0.18),
      new THREE.Vector3(0.24, 0.62, -0.12),
    ];
    const fireflyMeshes = fireflies.map((pos, i) => {
      const m = new THREE.Mesh(
        new THREE.SphereGeometry(0.08, 10, 8),
        new THREE.MeshBasicMaterial({ color: 0xfbbf24, transparent: true, opacity: 0.55, blending: THREE.AdditiveBlending, depthWrite: false })
      );
      m.position.copy(pos);
      m.userData.baseY = pos.y;
      m.userData.phase = i * 1.7;
      return m;
    });
    spawnGuideGroup.userData.fireflies = fireflyMeshes;
    const welcomeHalo = new THREE.Mesh(
      new THREE.RingGeometry(0.45, 0.65, 40),
      new THREE.MeshBasicMaterial({ color: 0xfbbf24, transparent: true, opacity: 0.18, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false })
    );
    welcomeHalo.rotation.x = -Math.PI / 2;
    welcomeHalo.position.y = 0.035;
    spawnGuideGroup.add(guideLanternOrb, welcomeHalo, ...fireflyMeshes);
    spawnGuideGroup.userData.isUtilitySurface = true;
    spawnGuideGroup.userData.spawnGuide = true;
    aaa3dGroup.add(spawnGuideGroup);
  }

  // #11 3D Holographic Speedway Ghost Replay Car
  const ghostCar = new THREE.Group();
  const ghostMat = new THREE.MeshStandardMaterial({ color: 0x38bdf8, emissive: 0x38bdf8, emissiveIntensity: 0.45, roughness: 0.25, metalness: 0.5, transparent: true, opacity: 0.48, wireframe: false });
  const ghostBody = new THREE.Mesh(new THREE.BoxGeometry(1.85, 0.62, 4.1), ghostMat);
  ghostBody.position.y = 0.52;
  const ghostCabin = new THREE.Mesh(new THREE.BoxGeometry(1.42, 0.48, 1.9), ghostMat);
  ghostCabin.position.set(0, 0.98, -0.15);
  ghostCar.add(ghostBody, ghostCabin);
  ghostCar.visible = false;
  ghostCar.userData.isUtilitySurface = true;
  aaa3dGroup.add(ghostCar);

  // ── Helper: Skill Stat Multipliers ──
  function getSkillStats(){
    const out = { damageMult: 1.0, parryWindowMult: 1.0, glideSpeedMult: 1.0, staggerMult: 1.0, statusMult: 1.0, maxHpBonus: 0, revealBonus: 0, synergyActive: false };
    const tree = BIOME_SKILL_TREES[worldId] || BIOME_SKILL_TREES.aethergate_frontier;
    const branches = new Set();
    state.unlockedSkills.forEach(sid => {
      const node = tree.find(n => n.id === sid);
      if (!node) return;
      branches.add(node.branch);
      Object.entries(node.stat || {}).forEach(([k, v]) => {
        if (k.endsWith('Mult')) out[k] = Number((out[k] * v).toFixed(3));
        else out[k] = (out[k] || 0) + v;
      });
    });
    if (branches.size >= 2) {
      out.synergyActive = true;
      out.damageMult = Number((out.damageMult * 1.12).toFixed(3));
    }
    return out;
  }

  function showSubtitle(speaker, text, sec){
    state.dialogue.subtitle = { speaker: String(speaker || ''), text: String(text || ''), timer: Number(sec || 4.5) };
    _renderSubtitle();
  }

  function grantRewards(xp, gold){
    state.xp += Math.max(0, Number(xp) || 0);
    state.gold += Math.max(0, Number(gold) || 0);
    while (state.xp >= state.level * 250) {
      state.xp -= state.level * 250;
      state.level += 1;
      state.skillPoints += 1;
      showSubtitle('SYSTEM', 'LEVEL UP! Reached Lv.' + state.level + ' (+1 Skill Point)', 4.0);
    }
    _renderQuestTracker();
  }

  // ── DOM Layer (Zero HUD Overlap, Strict WCAG >= 4.5 Contrast) ──
  const rootEl = document.createElement('div');
  rootEl.id = 'cereAaaSystemsRoot';
  rootEl.style.cssText = 'position:fixed;inset:0;pointer-events:none;z-index:2600;font-family:Inter,system-ui,-apple-system,sans-serif;';
  document.body.appendChild(rootEl);

  const styleEl = document.createElement('style');
  styleEl.textContent = `
    #cereAaaSystemsRoot button { pointer-events:auto; cursor:pointer; font-family:inherit; }
    #cereAaaSystemsRoot input, #cereAaaSystemsRoot select { pointer-events:auto; font-family:inherit; }
    .cere-aaa-panel { pointer-events:auto; color:${theme.text}; background:${theme.bg}; border:1px solid ${theme.border}; border-radius:10px; box-shadow:0 12px 34px rgba(0,0,0,0.58); backdrop-filter:blur(10px); }
    .cere-aaa-btn { background:rgba(15,23,42,0.88); color:#f8fafc; border:1px solid ${theme.border}; border-radius:6px; padding:5px 9px; font-size:12px; font-weight:600; }
    #cereAaaDock .cere-aaa-btn { padding:3px 6px; font-size:11px; white-space:nowrap; }
    .cere-aaa-btn:hover { background:${theme.accent}; color:#06101a; }
    .cere-aaa-hc .cere-aaa-panel { background:#000000 !important; border:2px solid #ffffff !important; color:#ffffff !important; }
    .cere-aaa-hc .cere-aaa-btn { background:#000000 !important; color:#ffffff !important; border:2px solid #facc15 !important; }
  `;
  rootEl.appendChild(styleEl);

  // Pinned Right-Side Quest Tracker + Boss Bar
  const trackerEl = document.createElement('div');
  trackerEl.id = 'cereAaaQuestTracker';
  trackerEl.style.cssText = 'position:fixed;top:116px;right:14px;width:242px;padding:8px 10px;font-size:12px;line-height:1.35;pointer-events:auto;background:rgba(8,12,24,0.92);border:1.5px solid ' + theme.accent + ';border-radius:6px;color:#f8fafc;box-shadow:0 4px 16px rgba(0,0,0,0.65);text-shadow:0 1px 2px rgba(0,0,0,0.8);';
  rootEl.appendChild(trackerEl);

  // Compact Combat Status / Combo / Boss Bar (top-center, clear of top toolbar)
  const combatHudEl = document.createElement('div');
  combatHudEl.id = 'cereAaaCombatHud';
  combatHudEl.style.cssText = 'position:fixed;top:58px;left:50%;transform:translateX(-50%);display:none;flex-direction:column;align-items:center;gap:4px;pointer-events:none;min-width:260px;';
  rootEl.appendChild(combatHudEl);

  // Live Closed-Caption Subtitle Bar
  const subEl = document.createElement('div');
  subEl.id = 'cereAaaSubtitles';
  subEl.style.cssText = 'position:fixed;bottom:104px;left:50%;transform:translateX(-50%);display:none;max-width:640px;padding:7px 14px;border-radius:8px;background:rgba(4,8,16,0.92);border:1px solid rgba(255,255,255,0.22);color:#ffffff;font-size:14px;font-weight:500;text-align:center;box-shadow:0 4px 18px rgba(0,0,0,0.65);';
  rootEl.appendChild(subEl);

  // Bottom-Right Compact AAA Quick-Bar (zero overlap with center action bar or bottom-left chat)
  const dockEl = document.createElement('div');
  dockEl.id = 'cereAaaDock';
  dockEl.style.cssText = 'position:fixed;bottom:14px;left:61%;transform:translateX(-50%);display:flex;flex-wrap:nowrap;gap:4px;justify-content:center;pointer-events:auto;';
  if (worldId === 'taste_arena') { dockEl.style.cssText = 'position:fixed;top:56px;left:50%;transform:translateX(-50%);bottom:auto;display:flex;flex-wrap:nowrap;gap:4px;justify-content:center;pointer-events:auto;'; }
  const dockButtons = [
    ['quest',  'L Quest'],
    ['skills', 'K Skill'],
    ['map',    'M Map'],
    ['codex',  'C Codex'],
    ['party',  'Y Party'],
    ['photo',  'P Photo'],
    ['saves',  'G Save'],
    ['access', 'O Access'],
  ];
  dockButtons.forEach(([id, lbl]) => {
    const b = document.createElement('button');
    b.className = 'cere-aaa-btn';
    b.textContent = lbl;
    b.dataset.aaaDock = id;
    b.addEventListener('click', () => toggleModal(id));
    dockEl.appendChild(b);
  });
  rootEl.appendChild(dockEl);

  // Center Modal Container
  const modalEl = document.createElement('div');
  modalEl.id = 'cereAaaModal';
  modalEl.className = 'cere-aaa-panel';
  modalEl.style.cssText = 'position:fixed;top:50%;left:50%;transform:translate(-50%,-50%);display:none;width:min(620px,92vw);max-height:78vh;overflow-y:auto;padding:16px 18px;z-index:2700;';
  rootEl.appendChild(modalEl);

  // Bottom Cinematic Dialogue Container
  const dlgEl = document.createElement('div');
  dlgEl.id = 'cereAaaDialogue';
  dlgEl.className = 'cere-aaa-panel';
  dlgEl.style.cssText = 'position:fixed;bottom:146px;left:50%;transform:translateX(-50%);display:none;width:min(660px,92vw);padding:14px 18px;z-index:2680;';
  rootEl.appendChild(dlgEl);

  function _applyAccessibilityCss(){
    rootEl.classList.toggle('cere-aaa-hc', !!state.accessibility.highContrast);
    const scale = Math.max(85, Math.min(140, Number(state.accessibility.fontScale || 100))) / 100;
    subEl.style.fontSize = Math.round(14 * scale) + 'px';
    trackerEl.style.fontSize = Math.round(12 * scale) + 'px';
    try { localStorage.setItem('cere_aaa_prefs_v1', JSON.stringify(state.accessibility)); } catch(_){}
  }

  function _renderSubtitle(){
    const s = state.dialogue.subtitle;
    if (state.dialogue.open) {
      subEl.style.display = 'none';
      return;
    }
    if (!state.accessibility.subtitles || !s.text || s.timer <= 0) {
      subEl.style.display = 'none';
      return;
    }
    subEl.style.display = 'block';
    subEl.innerHTML = (s.speaker ? '<span style="color:' + theme.accent + ';font-weight:700;margin-right:6px;">[' + _esc(s.speaker) + ']</span>' : '') + _esc(s.text);
  }

  function syncProgression(patch){
    patch = patch || {};
    const prevLevel = state.level;
    const _num = (v, cur) => { const n = Number(v); return Number.isFinite(n) ? n : cur; };
    if (patch.level !== undefined) state.level = _num(patch.level, state.level);
    if (patch.xp !== undefined) state.xp = _num(patch.xp, state.xp);
    if (patch.gold !== undefined) state.gold = _num(patch.gold, state.gold);
    if (patch.skillPoints !== undefined) state.skillPoints = _num(patch.skillPoints, state.skillPoints);
    const q = _getActiveQuest();
    if (q) {
      if (patch.questTitle !== undefined) q.title = String(patch.questTitle);
      if (patch.questStep !== undefined) q.stage = _num(patch.questStep, 0);
      if (patch.completed !== undefined) q.completed = !!patch.completed;
      if (patch.climaxComplete !== undefined) q.completed = !!patch.climaxComplete;
    }
    if (patch.climaxComplete !== undefined) state.climaxComplete = !!patch.climaxComplete;
    if (state.level > prevLevel) {
      showSubtitle('LEVEL UP', 'Reached Level ' + state.level + '!', 3.2);
    }
    if (patch.climaxComplete === true) {
      if (q) q.completed = true;
      showSubtitle('WORLD CLIMAX', 'Level ' + state.level + ' Climax Completed!', 4.2);
    }
    _renderQuestTracker();
    return { level: state.level, xp: state.xp, gold: state.gold, skillPoints: state.skillPoints, climaxComplete: !!state.climaxComplete };
  }

  function updateCompass(yawRad, zoneName, hintText){
    if (state.photoMode.active && state.photoMode.hideHud) {
      if (compassEl) compassEl.style.display = 'none';
      if (zoneBannerEl) zoneBannerEl.style.display = 'none';
      return;
    }
    if (compassEl) compassEl.style.display = 'block';
    if (zoneBannerEl) zoneBannerEl.style.display = 'block';
    const dirs = ['N','NE','E','SE','S','SW','W','NW'];
    const idx = Math.round(((yawRad % (Math.PI*2)) + Math.PI*2) % (Math.PI*2) / (Math.PI/4)) % 8;
    const dir = dirs[idx];
    // Fix: biome-authentic district labels — no SANCTUM bleed-through in the compass pill.
    const DISTRICT_LABELS = {
      'sunset_speedway_sanctum': 'SUNSET SPEEDWAY · PIT LANE',
      'sunset_speedway_bazaar': 'SUNSET SPEEDWAY · PIT GARAGE',
      'sunset_speedway_harbor': 'SUNSET SPEEDWAY · COASTAL STRAIGHT',
      'sunset_speedway_arena': 'SUNSET SPEEDWAY · GRAND PRIX RING',
      'sunset_speedway_observatory': 'SUNSET SPEEDWAY · CANYON OVERLOOK',
      'zen_sanctuary_sanctum': 'ZEN SANCTUARY · PAGODA GARDEN',
      'taste_arena_sanctum': 'TASTE ARENA · MAIN STAGE',
      'founders_campus_sanctum': 'VENTURE CITY · WATERFRONT PLAZA',
      'chat_sandbox_sanctum': 'FRIENDS LOUNGE · FIRESIDE PLAZA',
      'neon_harbor_sanctum': 'NEON HARBOR · RAINY PIER',
      'sunken_catacombs_sanctum': 'SUNKEN CATACOMBS · RIFT ARCH'
    };
    const rawZone = zoneName ? String(zoneName) : '';
    const districtLabel = DISTRICT_LABELS[rawZone] || (rawZone ? rawZone.replace(/_/g, ' ').toUpperCase() : 'UNKNOWN');
    if (compassEl) compassEl.innerHTML = '<span style="font-weight:700;letter-spacing:1px;">' + _esc(dir) + '</span> · <span style="color:' + theme.accent + ';font-weight:600;">' + _esc(districtLabel) + '</span>';
    // Fix: suppress the redundant zoneBanner pill when no hintText — the compass above
    // already shows the district label, so an extra banner would just stack/overlap pills.
    if (zoneName && zoneName !== updateCompass._lastZone) {
      updateCompass._lastZone = zoneName;
      if (zoneBannerEl) {
        if (!hintText) {
          zoneBannerEl.style.opacity = '0';
          zoneBannerEl.style.display = 'none';
        } else {
          zoneBannerEl.style.display = 'block';
          zoneBannerEl.style.opacity = '1';
          zoneBannerEl.innerHTML = '<div style="color:#e2e8f0;font-size:12px;margin-top:2px;">' + _esc(hintText) + '</div>';
          const fadeSec = state.accessibility.reducedMotion ? 0 : 2.6;
          if (fadeSec > 0) {
            clearTimeout(updateCompass._bannerTimer);
            updateCompass._bannerTimer = setTimeout(() => {
              if (zoneBannerEl) zoneBannerEl.style.opacity = '0';
            }, fadeSec * 1000);
          }
        }
      }
    }
  }
  updateCompass._lastZone = null;
  updateCompass._bannerTimer = null;

  function _getActiveQuest(){
    return state.quests.list.find(q => q.id === state.quests.activeId) || state.quests.list[0] || null;
  }

  function _renderQuestTracker(){
    if (state.photoMode.active && state.photoMode.hideHud) {
      trackerEl.style.display = 'none';
      dockEl.style.display = 'none';
      return;
    }
    trackerEl.style.display = 'block';
    dockEl.style.display = 'flex';
    const q = _getActiveQuest();
    const pal = COLORBLIND_PALETTES[state.accessibility.colorblind] || COLORBLIND_PALETTES.off;
    const hr = Math.floor(state.environment.timeOfDay) % 24;
    const mn = Math.floor((state.environment.timeOfDay % 1) * 60);
    const clk = String(hr).padStart(2, '0') + ':' + String(mn).padStart(2, '0');
    // Fix: pretty-format weather so raw snake_case never leaks into the HUD card.
    const WEATHER_PRETTIFY = { petals_ash: 'Petals & Ash', neon_rain: 'Neon Rain', ember_mist: 'Ember Mist', light_rain: 'Light Rain' };
    const wxRaw = String(state.environment.weather || 'clear');
    const wxPretty = WEATHER_PRETTIFY[wxRaw] || wxRaw.split('_').map(w => w.charAt(0).toUpperCase() + w.slice(1)).join(' & ');
    let html = '<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">' +
      '<span style="color:' + theme.accent + ';font-weight:700;letter-spacing:0.4px;">ACTIVE QUEST</span>' +
      '<span style="color:' + theme.muted + ';font-size:11px;">' + clk + ' · ' + _esc(wxPretty) + '</span></div>';
    if (q) {
      const st = q.stages[Math.min(q.stage, q.stages.length - 1)];
      html += '<div style="font-weight:700;color:#ffffff;">' + _esc(q.title) + '</div>' +
              '<div style="color:#e2e8f0;margin-top:2px;">• ' + _esc(q.completed ? 'Completed!' : (st ? st.title : '')) + '</div>';
    }
    if (state.worldEvent.active) {
      html += '<div style="margin-top:6px;padding:4px 6px;border-radius:4px;background:rgba(245,158,11,0.18);border:1px solid ' + pal.warn + ';color:#fef3c7;font-size:11px;">' +
              '⚡ EVENT: ' + _esc(state.worldEvent.spec.title) + ' (' + Math.ceil(state.worldEvent.remainingSec) + 's)</div>';
    }
    html += '<div style="margin-top:5px;color:' + theme.muted + ';font-size:11px;">Lv.' + state.level + ' · Wallet: ' + state.gold + 'g · SP: ' + state.skillPoints + '</div>';
    // Beginner control legend (ultra-compact, no wrap; world-specific wording)
    if (worldId === 'sunset_speedway') {
      html += '<div style="margin-top:4px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;font-size:10px;opacity:0.84;color:' + theme.muted + ';">Car Ready · Hold W to Drive · Space Drift · E Pit</div>';
    } else {
      html += '<div style="margin-top:4px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;font-size:10px;opacity:0.84;color:' + theme.muted + ';">WASD Move · E Interact · F Parry · Space Dodge</div>';
    }
    trackerEl.innerHTML = html;
  }

  // Diegetic Biome Compass Strip + Contextual Zone-Entry Banner
  const compassEl = document.createElement('div');
  compassEl.id = 'cere-aaa-compass';
  compassEl.style.cssText = 'position:fixed;top:10px;left:50%;transform:translateX(-50%);pointer-events:none;z-index:2700;padding:5px 14px;border-radius:20px;background:rgba(8,12,24,0.92);border:1.5px solid ' + theme.accent + ';color:#f1f5f9;font-size:13px;font-family:Inter,system-ui,sans-serif;backdrop-filter:blur(6px);display:none;text-shadow:0 1px 2px rgba(0,0,0,0.8);';
  const zoneBannerEl = document.createElement('div');
  zoneBannerEl.id = 'cere-aaa-zone-banner';
  zoneBannerEl.style.cssText = 'position:fixed;top:44px;left:50%;transform:translateX(-50%);pointer-events:none;z-index:2700;padding:6px 16px;border-radius:8px;background:rgba(8,12,24,0.92);border:1.5px solid rgba(148,163,184,0.4);color:#e2e8f0;font-size:13px;font-family:Inter,system-ui,sans-serif;backdrop-filter:blur(4px);opacity:0;transition:opacity 0.3s ease;display:none;text-align:center;text-shadow:0 1px 2px rgba(0,0,0,0.8);';
  rootEl.appendChild(compassEl);
  rootEl.appendChild(zoneBannerEl);

  // P12 Contextual Interact Prompt Pill (bottom-center, hidden during modals/photo mode)
  const interactPromptEl = document.createElement('div');
  interactPromptEl.id = 'cereAaaInteractPrompt';
  interactPromptEl.style.cssText = 'position:fixed;bottom:64px;left:50%;transform:translateX(-50%);pointer-events:none;z-index:2690;padding:6px 16px;border-radius:20px;background:rgba(8,12,24,0.92);border:1.5px solid #facc15;color:#fef9c3;font-size:13px;font-weight:600;font-family:Inter,system-ui,sans-serif;white-space:nowrap;backdrop-filter:blur(6px);display:none;text-shadow:0 1px 2px rgba(0,0,0,0.8);box-shadow:0 4px 16px rgba(0,0,0,0.6);';
  rootEl.appendChild(interactPromptEl);

  // Sunset Speedway Drift Multiplier Bar
  let driftBarEl = null;
  if (worldId === 'sunset_speedway') {
    driftBarEl = document.createElement('div');
    driftBarEl.id = 'cere-aaa-drift-bar';
    driftBarEl.style.cssText = 'position:fixed;bottom:140px;left:50%;transform:translateX(-50%);pointer-events:none;z-index:2700;padding:6px 12px;border-radius:8px;background:rgba(8,12,24,0.92);border:1.5px solid ' + theme.accent + ';color:#f1f5f9;font-size:12px;font-family:Inter,system-ui,sans-serif;backdrop-filter:blur(6px);display:none;text-shadow:0 1px 2px rgba(0,0,0,0.8);';
    rootEl.appendChild(driftBarEl);
  }

  function _renderCombatHud(){
    const c = state.combat;
    const b = state.boss;
    const pl = state.player;
    const pal = COLORBLIND_PALETTES[state.accessibility.colorblind] || COLORBLIND_PALETTES.off;
    if (state.activeModal) {
      combatHudEl.style.display = 'none';
      return;
    }
    if (!b.engaged && c.comboStep === 0 && !c.lockedTargetId && !c.statusEffects.length && pl.hp >= pl.maxHp && !pl.dead && state.stealth.alertLevel <= 0) {
      combatHudEl.style.display = 'none';
      return;
    }
    combatHudEl.style.display = 'flex';
    let html = '';
    if (b.engaged || c.lockedTargetId === b.id || pl.hp < pl.maxHp || pl.dead) {
      const pHpPct = Math.max(0, Math.min(100, (pl.hp / Math.max(1, pl.maxHp)) * 100));
      const pColor = pHpPct <= 25 ? pal.danger : (pHpPct <= 55 ? pal.warn : '#22c55e');
      html += '<div class="cere-aaa-panel" style="padding:5px 10px;width:260px;">' +
        '<div style="display:flex;justify-content:space-between;font-size:11px;font-weight:700;">' +
        '<span>HP ' + Math.round(pl.hp) + '/' + pl.maxHp + (pl.dead ? ' [FALLEN]' : (pl.invulnTimer > 0 ? ' [SHIELD]' : '')) + '</span>' +
        '<span>🧪 ' + pl.potions + '/' + pl.maxPotions + ' [Q] · Armor ' + Math.round(pl.armorRating * 100) + '%</span></div>' +
        '<div style="height:6px;background:#1e293b;border-radius:3px;overflow:hidden;margin-top:3px;">' +
        '<div style="height:100%;width:' + pHpPct.toFixed(1) + '%;background:' + pColor + ';"></div></div></div>';
    }
    if (b.engaged || c.lockedTargetId === b.id) {
      const hpPct = Math.max(0, Math.min(100, (b.hp / b.maxHp) * 100));
      const stPct = Math.max(0, Math.min(100, (b.stagger / b.maxStagger) * 100));
      html += '<div class="cere-aaa-panel" style="padding:6px 12px;width:300px;">' +
        '<div style="display:flex;justify-content:space-between;font-size:12px;font-weight:700;">' +
        '<span>' + _esc(b.name) + ' · PHASE ' + b.phase + (b.stunnedTimer > 0 ? ' [STAGGERED!]' : '') + '</span>' +
        '<span>' + Math.round(b.hp) + '/' + b.maxHp + '</span></div>' +
        '<div style="height:7px;background:#1e293b;border-radius:4px;overflow:hidden;margin-top:4px;">' +
        '<div style="height:100%;width:' + hpPct.toFixed(1) + '%;background:' + (b.phase >= 2 ? pal.danger : theme.accent) + ';"></div></div>' +
        '<div style="height:4px;background:#1e293b;border-radius:3px;overflow:hidden;margin-top:3px;">' +
        '<div style="height:100%;width:' + stPct.toFixed(1) + '%;background:' + pal.warn + ';"></div></div></div>';
    }
    if (state.stealth.alertLevel > 0) {
      html += '<div style="padding:3px 10px;border-radius:999px;background:rgba(6,10,20,0.88);border:1px solid ' + (state.stealth.status === 'spotted' ? pal.danger : pal.warn) + ';color:#ffffff;font-size:11px;font-weight:700;">' +
        'STEALTH: ' + state.stealth.status.toUpperCase() + ' (' + Math.round(state.stealth.alertLevel) + '%)</div>';
    }
    if (c.comboStep > 0 || c.statusEffects.length) {
      const fx = c.statusEffects.map(e => e.type.toUpperCase() + '(' + e.stacks + ')').join(' · ');
      html += '<div style="padding:3px 10px;border-radius:999px;background:rgba(6,10,20,0.88);border:1px solid ' + theme.accent + ';color:#ffffff;font-size:12px;font-weight:700;">' +
        (c.comboStep > 0 ? 'COMBO ' + c.comboStep + '/3 (' + c.lastHitDamage + ' dmg) ' : '') +
        (fx ? '· ' + _esc(fx) : '') + '</div>';
    }
    combatHudEl.innerHTML = html;
  }

  // Glowing 3D Corpse / Ghost Marker & Non-Blocking Death Respawn Banner
  const deathMarkerMesh = new THREE.Mesh(
    new THREE.ConeGeometry(0.45, 1.8, 12),
    new THREE.MeshBasicMaterial({ color: 0xf43f5e, transparent: true, opacity: 0.78, wireframe: true })
  );
  deathMarkerMesh.visible = false;
  aaa3dGroup.add(deathMarkerMesh);

  const deathBannerEl = document.createElement('div');
  deathBannerEl.id = 'cere-aaa-death-banner';
  deathBannerEl.style.cssText = 'position:fixed;top:36%;left:50%;transform:translate(-50%,-50%);z-index:2900;display:none;padding:16px 24px;border-radius:12px;background:rgba(15,6,12,0.94);border:2px solid #f43f5e;color:#fff1f2;font-family:Inter,system-ui,sans-serif;text-align:center;box-shadow:0 12px 36px rgba(0,0,0,0.7);';
  rootEl.appendChild(deathBannerEl);

  function respawnPlayer(){
    const pl = state.player;
    pl.dead = false;
    pl.hp = pl.maxHp;
    pl.potions = pl.maxPotions;
    pl.potionCooldown = 0;
    pl.respawnTimer = 0;
    pl.invulnTimer = 2.5;
    pl.dodgeIframes = 0;
    state.combat.parryActiveTimer = 0;
    state.combat.statusEffects = [];
    // Cleanly reset boss & patrol mobs on wipe (zero spawn-camping, zero lost XP/gold/quests!)
    state.boss.hp = state.boss.maxHp;
    state.boss.phase = 1;
    state.boss.stagger = 0;
    state.boss.stunnedTimer = 0;
    state.boss.engaged = false;
    state.boss.attackState = 'idle';
    state.boss.attackTimer = 2.4;
    bossTelegraphRing.visible = false;
    state.mobs.forEach(m => {
      m.hp = m.maxHp;
      m.x = m.homeX;
      m.z = m.homeZ;
      m.alertState = 'patrol';
      m.attackCd = 0;
    });
    state.stealth.alertLevel = 0;
    state.stealth.status = 'hidden';
    deathBannerEl.style.display = 'none';
    if (typeof ctx.setPlayerPos === 'function') {
      ctx.setPlayerPos(pl.shrinePos[0], pl.shrinePos[1], pl.shrinePos[2]);
    }
    showSubtitle('SANCTUARY SHRINE', 'Respawned with full HP & 2.5s ward protection. Boss reset.', 3.2);
    _renderCombatHud();
    return { ok: true, hp: pl.hp, maxHp: pl.maxHp, invulnTimer: pl.invulnTimer, deathCount: pl.deathCount, bossReset: true };
  }

  function triggerPlayerDeath(sourceName){
    const pl = state.player;
    if (pl.dead) return { ok: true, alreadyDead: true, deathCount: pl.deathCount };
    pl.hp = 0;
    pl.dead = true;
    pl.deathCount += 1;
    pl.respawnTimer = 2.2;
    pl.lastDeathCause = String(sourceName || state.boss.name || 'Enemy Strike');
    const pPos = typeof ctx.getPlayerPos === 'function' ? ctx.getPlayerPos() : [0, 0, 0];
    pl.lastDeathPos = [Number(pPos[0] || 0), Number(pPos[1] || 0), Number(pPos[2] || 0)];
    deathMarkerMesh.position.set(pl.lastDeathPos[0], (pl.lastDeathPos[1] || 0) + 0.9, pl.lastDeathPos[2]);
    deathMarkerMesh.visible = true;
    deathBannerEl.style.display = 'block';
    deathBannerEl.innerHTML =
      '<div style="font-size:20px;font-weight:800;letter-spacing:1.2px;color:#fda4af;">YOU FELL</div>' +
      '<div style="font-size:12px;color:#fecdd3;margin-top:4px;">Slain by ' + _esc(pl.lastDeathCause) + ' · Respawning at Shrine...</div>' +
      '<button id="cereRespawnNowBtn" class="cere-aaa-btn" style="margin-top:10px;border-color:#fda4af;color:#fff;">Respawn Now</button>';
    const rBtn = deathBannerEl.querySelector('#cereRespawnNowBtn');
    if (rBtn) rBtn.addEventListener('click', () => respawnPlayer());
    showSubtitle('FALLEN', 'Slain by ' + pl.lastDeathCause + ' — ghost marker dropped.', 3.0);
    _renderCombatHud();
    return { ok: true, dead: true, deathCount: pl.deathCount, cause: pl.lastDeathCause, deathPos: pl.lastDeathPos };
  }

  function takePlayerDamage(rawDmg, sourceName, isTelegraphed){
    const pl = state.player;
    if (pl.dead) return { ok: false, reason: 'already_dead', hp: 0 };
    if (pl.invulnTimer > 0) return { ok: true, ignored: 'respawn_invuln', damage: 0, hp: pl.hp };
    if (state.combat.parryActiveTimer > 0) {
      pl.parriesBlocked += 1;
      state.combat.parrySuccessCount += 1;
      damageBoss(22 * pl.weaponMult, 45);
      showSubtitle('PERFECT PARRY', 'Deflected ' + String(sourceName || 'strike') + '!', 2.2);
      return { ok: true, parried: true, damage: 0, hp: pl.hp };
    }
    if (pl.dodgeIframes > 0) {
      pl.hitsAvoided += 1;
      showSubtitle('DODGE', 'Evaded ' + String(sourceName || 'strike') + '!', 1.8);
      return { ok: true, dodged: true, damage: 0, hp: pl.hp };
    }
    const base = Math.max(1, Number(rawDmg) || 15);
    const dmg = Math.max(1, Math.round(base * (1.0 - Math.min(0.65, Math.max(0.0, pl.armorRating)))));
    pl.hp = Math.max(0, pl.hp - dmg);
    pl.damageTakenTotal += dmg;
    if (pl.hp > 0 && pl.hp <= Math.round(pl.maxHp * 0.25)) pl.closeCalls += 1;
    if (typeof ctx.triggerHitstop === 'function' && !state.accessibility.reducedMotion) ctx.triggerHitstop(35);
    if (pl.hp <= 0) {
      const dRes = triggerPlayerDeath(sourceName);
      return { ok: true, damage: dmg, hp: 0, died: true, telegraphed: !!isTelegraphed, death: dRes };
    }
    showSubtitle('HIT TAKEN', '-' + dmg + ' HP from ' + String(sourceName || 'enemy') + ' (' + pl.hp + '/' + pl.maxHp + ' HP)', 2.0);
    _renderCombatHud();
    return { ok: true, damage: dmg, hp: pl.hp, died: false, telegraphed: !!isTelegraphed };
  }

  function useHealingPotion(){
    const pl = state.player;
    if (pl.dead) return { ok: false, reason: 'dead' };
    if (pl.potions <= 0) return { ok: false, reason: 'out_of_potions', potions: 0 };
    if (pl.potionCooldown > 0) return { ok: false, reason: 'cooldown', cooldown: Number(pl.potionCooldown.toFixed(2)) };
    const heal = Math.min(pl.maxHp - pl.hp, 45);
    pl.hp = Math.min(pl.maxHp, pl.hp + 45);
    pl.potions -= 1;
    pl.potionCooldown = 3.0;
    showSubtitle('HEALING FLASK', '+' + heal + ' HP (' + pl.potions + ' flasks left)', 2.0);
    _renderCombatHud();
    return { ok: true, healed: heal, hp: pl.hp, potions: pl.potions };
  }

  function triggerDodgeRoll(){
    const pl = state.player;
    if (pl.dead) return { ok: false, reason: 'dead' };
    pl.dodgeIframes = 0.42;
    return { ok: true, dodgeIframes: pl.dodgeIframes };
  }

  function equipGearTier(tier){
    const t = Math.max(1, Math.min(5, Math.round(Number(tier) || 1)));
    const pl = state.player;
    pl.gearTier = t;
    pl.armorRating = Number(((t - 1) * 0.11).toFixed(2)); // 0.00 -> 0.44
    pl.weaponMult = Number((1.0 + (t - 1) * 0.45).toFixed(2)); // 1.00 -> 2.80
    pl.maxHp = 100 + (t - 1) * 25;
    pl.hp = Math.min(pl.maxHp, pl.hp + 25);
    _renderCombatHud();
    return { ok: true, gearTier: pl.gearTier, armorRating: pl.armorRating, weaponMult: pl.weaponMult, maxHp: pl.maxHp };
  }

  function toggleCrouch(){
    state.stealth.crouched = !state.stealth.crouched;
    showSubtitle('STEALTH', state.stealth.crouched ? 'Crouching (detection radius -55%)' : 'Standing', 1.6);
    return { ok: true, crouched: state.stealth.crouched };
  }

  function damageMob(mobId, dmg){
    const m = state.mobs.find(x => x.id === mobId && x.alive) || state.mobs.find(x => x.alive);
    if (!m) return { ok: false, reason: 'no_alive_mob' };
    m.hp = Math.max(0, m.hp - Math.max(1, Number(dmg) || 20));
    m.alertState = 'combat';
    if (m.hp <= 0) {
      m.alive = false;
      m.respawnTimer = 18.0;
      grantRewards(m.tier === 'elite' ? 140 : 60, m.tier === 'elite' ? 95 : 35);
      showSubtitle('COMBAT', m.name + ' defeated!', 2.5);
    }
    return { ok: true, mobId: m.id, hp: m.hp, alive: m.alive };
  }

  function startCompetitiveRace(rivalLapSec){
    const rc = state.race;
    rc.active = true;
    rc.rivalLapSec = Number(rivalLapSec || 54.2);
    rc.result = 'racing';
    rc.lastPlayerLapSec = null;
    showSubtitle('RACE START', 'Duel vs ' + rc.rivalName + ' — beat ' + rc.rivalLapSec.toFixed(1) + 's!', 3.0);
    return { ok: true, active: true, rivalName: rc.rivalName, rivalLapSec: rc.rivalLapSec };
  }

  function finishRaceLap(playerLapSec){
    const rc = state.race;
    const pSec = Math.max(1.0, Number(playerLapSec || 60.0));
    rc.active = false;
    rc.lastPlayerLapSec = Number(pSec.toFixed(2));
    if (pSec <= rc.rivalLapSec) {
      rc.result = 'won';
      rc.wins += 1;
      grantRewards(240, 180);
      showSubtitle('RACE VICTORY', 'Beat ' + rc.rivalName + ' (' + pSec.toFixed(2) + 's vs ' + rc.rivalLapSec.toFixed(2) + 's)!', 3.6);
    } else {
      rc.result = 'lost';
      rc.losses += 1;
      showSubtitle('RACE DEFEAT', rc.rivalName + ' beat you by +' + (pSec - rc.rivalLapSec).toFixed(2) + 's! Tune aero & retry.', 3.6);
    }
    return { ok: true, result: rc.result, playerLapSec: rc.lastPlayerLapSec, rivalLapSec: rc.rivalLapSec, wins: rc.wins, losses: rc.losses };
  }

  function runCombatBalanceTrial(mode){
    // Real deterministic two-way trial exercising actual combat/damage/parry/potion/death/respawn logic
    const m = String(mode || 'reckless').toLowerCase();
    respawnPlayer();
    const b = state.boss;
    const pl = state.player;
    b.engaged = true;
    if (m === 'reckless') {
      // Ungeared player stands in telegraphs without parrying -> MUST actually die & respawn cleanly!
      equipGearTier(1);
      pl.invulnTimer = 0;
      let hits = 0;
      let died = false;
      while (!died && hits < 8) {
        hits += 1;
        const r = takePlayerDamage(b.phase >= 2 ? 38 : 28, b.name, true);
        if (r.died) died = true;
      }
      const deathLogged = pl.dead && pl.deathCount > 0 && deathMarkerMesh.visible;
      const resp = respawnPlayer();
      return {
        ok: Boolean(died && deathLogged && resp.ok && !pl.dead && pl.hp === pl.maxHp && b.hp === b.maxHp),
        mode: 'reckless',
        hitsToDie: hits,
        died,
        deathCount: pl.deathCount,
        respawnInvulnS: resp.invulnTimer,
        bossResetAfterWipe: b.hp === b.maxHp && !b.engaged,
      };
    }
    // Skilled parry + dodge + potion trial -> MUST defeat boss within balanced TTK while taking real pressure!
    equipGearTier(3);
    pl.invulnTimer = 0;
    let simSec = 0.0;
    let parries = 0;
    let potionsUsed = 0;
    let lowestHp = pl.hp;
    const startDefeats = b.defeats;
    for (let step = 0; step < 36 && b.defeats === startDefeats; step++) {
      simSec += 2.2;
      if (step % 3 === 0) {
        // Player misses 1 minor graze -> takes real damage -> drinks potion when low
        takePlayerDamage(24, b.name, false);
        lowestHp = Math.min(lowestHp, pl.hp);
        if (pl.hp <= Math.round(pl.maxHp * 0.45) && pl.potions > 0) {
          pl.potionCooldown = 0;
          if (useHealingPotion().ok) potionsUsed += 1;
        }
      } else {
        // Player reads crimson telegraph and lands Timed Parry + 3-Hit Combo
        b.attackState = 'telegraph';
        triggerTimedParry();
        parries += 1;
        takePlayerDamage(28, b.name, true); // negated by parryActiveTimer!
      }
      triggerComboAttack();
      triggerComboAttack();
      triggerComboAttack();
    }
    const won = b.defeats > startDefeats;
    return {
      ok: Boolean(won && !pl.dead && parries >= 2 && simSec >= 6.0 && simSec <= 120.0),
      mode: 'skilled',
      won,
      ttkSec: Number(simSec.toFixed(1)),
      parries,
      potionsUsed,
      lowestHp,
      maxHp: pl.maxHp,
      bossDefeats: b.defeats,
    };
  }

  // ── #1 Combat API: Lock-On, 3-Hit Combo, Timed Parry, Status Effects ──
  function toggleLockOn(){
    if (state.combat.lockedTargetId) {
      state.combat.lockedTargetId = null;
      state.combat.lockedTargetPos = null;
      lockReticle.visible = false;
      _renderCombatHud();
      return { locked: false, targetId: null };
    }
    state.combat.lockedTargetId = state.boss.id;
    state.combat.lockedTargetPos = [state.boss.x, 1.3, state.boss.z];
    state.boss.engaged = true;
    lockReticle.visible = true;
    _renderCombatHud();
    return { locked: true, targetId: state.boss.id, name: state.boss.name };
  }

  function applyStatusEffect(targetId, type, duration){
    const allowed = ['burn', 'shock', 'bleed', 'overheat'];
    const t = allowed.includes(type) ? type : 'burn';
    const mult = getSkillStats().statusMult;
    const existing = state.combat.statusEffects.find(e => e.targetId === targetId && e.type === t);
    if (existing) {
      existing.stacks = Math.min(5, existing.stacks + 1);
      existing.remaining = Math.max(existing.remaining, Number(duration || 6.0));
    } else {
      state.combat.statusEffects.push({ targetId, type: t, remaining: Number(duration || 6.0), stacks: 1, dps: Number((8 * mult).toFixed(1)), tickAcc: 0 });
    }
    _renderCombatHud();
    return state.combat.statusEffects;
  }

  function triggerComboAttack(){
    const stats = getSkillStats();
    state.combat.comboStep = (state.combat.comboTimer > 0 && state.combat.comboStep < 3) ? (state.combat.comboStep + 1) : 1;
    state.combat.comboTimer = 1.6;
    const mults = [1.0, 1.25, 1.75];
    const baseDmg = 28 * mults[state.combat.comboStep - 1] * stats.damageMult * (state.player.weaponMult || 1.0) * (state.boss.stunnedTimer > 0 ? 1.5 : 1.0);
    const dmg = Math.round(baseDmg);
    state.combat.lastHitDamage = dmg;
    state.boss.engaged = true;
    damageBoss(dmg, Math.round(14 * stats.staggerMult));
    if (state.combat.comboStep === 3) {
      const fxType = worldId === 'neon_harbor' ? 'overheat' : (worldId === 'sunken_catacombs' ? 'burn' : (worldId === 'zen_sanctuary' ? 'shock' : 'bleed'));
      applyStatusEffect(state.boss.id, fxType, 6.0);
    }
    if (typeof ctx.triggerHitstop === 'function') ctx.triggerHitstop(state.combat.comboStep === 3 ? 75 : 40);
    _renderCombatHud();
    return { comboStep: state.combat.comboStep, damage: dmg, bossHp: state.boss.hp, bossPhase: state.boss.phase };
  }

  function triggerTimedParry(){
    const stats = getSkillStats();
    state.combat.parryActiveTimer = 0.28 * stats.parryWindowMult;
    const perfect = (state.boss.attackState === 'telegraph' || state.boss.engaged);
    if (perfect) {
      state.combat.parrySuccessCount += 1;
      parryFlash.visible = true;
      parryFlash.material.opacity = 0.95;
      const pPos = ctx.getPlayerPos ? ctx.getPlayerPos() : [0, 0, 0];
      parryFlash.position.set(pPos[0], pPos[1] + 0.15, pPos[2]);
      damageBoss(22, Math.round(45 * stats.staggerMult));
      if (typeof ctx.triggerHitstop === 'function') ctx.triggerHitstop(85);
      showSubtitle('COMBAT', 'PERFECT PARRY! Counter posture break (+45 Stagger)', 2.4);
    }
    _renderCombatHud();
    return { parryActive: true, perfect, parrySuccessCount: state.combat.parrySuccessCount, bossStagger: state.boss.stagger };
  }

  function damageBoss(dmg, staggerDelta){
    const b = state.boss;
    b.engaged = true;
    b.hp = Math.max(0, b.hp - Math.max(0, Number(dmg) || 0));
    b.stagger = Math.min(b.maxStagger, b.stagger + Math.max(0, Number(staggerDelta) || 0));
    if (b.stagger >= b.maxStagger && b.stunnedTimer <= 0) {
      b.stunnedTimer = 2.6;
      b.stagger = 0;
      b.attackState = 'stunned';
      bossTelegraphRing.visible = false;
      showSubtitle(b.name, 'POSTURE BROKEN! Critical vulnerability window!', 3.0);
    }
    if (b.phase === 1 && b.hp <= b.maxHp * 0.5 && b.hp > 0) {
      b.phase = 2;
      bossTelegraphRing.material.color.setHex(0xf43f5e);
      showSubtitle(b.name, 'PHASE 2 ENRAGED — ' + b.p2Note, 4.5);
      if (typeof ctx.setMusicZone === 'function') ctx.setMusicZone(worldId === 'neon_harbor' ? 'neon_pursuit' : 'boss');
    }
    if (b.hp <= 0) {
      b.defeats += 1;
      b.hp = b.maxHp;
      b.phase = 1;
      b.stagger = 0;
      b.engaged = false;
      bossTelegraphRing.visible = false;
      grantRewards(320, 250);
      showSubtitle('VICTORY', b.name + ' defeated! (+320 XP, +250 Gold)', 4.5);
      const q = _getActiveQuest();
      if (q && !q.completed) advanceQuestStage(q.id, 'boss_defeated');
    }
    _renderCombatHud();
  }

  // ── #2 Branching Dialogue Modal ──
  function openDialogue(npcId){
    const entry = state.dialogue.catalog.find(d => d.npcId === npcId) || state.dialogue.catalog[0];
    if (!entry) return { ok: false };
    state.dialogue.open = true;
    state.dialogue.npcId = entry.npcId;
    state.dialogue.speaker = entry.speaker;
    state.dialogue.line = entry.line;
    state.dialogue.choices = entry.choices;
    showSubtitle(entry.speaker, entry.line, 6.0);
    dlgEl.style.display = 'block';
    dlgEl.innerHTML =
      '<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">' +
      '<strong style="color:' + theme.accent + ';font-size:15px;">' + _esc(entry.speaker) + '</strong>' +
      '<button class="cere-aaa-btn" data-dlg-close="1">ESC Close</button></div>' +
      '<div style="font-size:14px;line-height:1.45;margin-bottom:10px;color:#ffffff;">' + _esc(entry.line) + '</div>' +
      '<div style="display:flex;flex-direction:column;gap:6px;">' +
      entry.choices.map((ch, idx) =>
        '<button class="cere-aaa-btn" style="text-align:left;padding:8px 10px;" data-dlg-choice="' + idx + '">[' + (idx + 1) + '] ' + _esc(ch.label) + '</button>'
      ).join('') + '</div>';
    dlgEl.querySelector('[data-dlg-close]').addEventListener('click', closeDialogue);
    dlgEl.querySelectorAll('[data-dlg-choice]').forEach(btn => {
      btn.addEventListener('click', () => chooseDialogueOption(Number(btn.dataset.dlgChoice)));
    });
    return { ok: true, speaker: entry.speaker, choiceCount: entry.choices.length };
  }

  function chooseDialogueOption(idx){
    const ch = state.dialogue.choices[idx];
    if (!ch) return { ok: false };
    const fac = ch.faction || 'wardens';
    state.reputation[fac] = (state.reputation[fac] || 0) + (Number(ch.repDelta) || 10);
    state.questFlags[ch.flag || ('dlg_' + idx)] = true;
    grantRewards(ch.xpDelta || 90, ch.goldDelta || 60);
    state.dialogue.history.push({ speaker: state.dialogue.speaker, choice: ch.label, flag: ch.flag });
    showSubtitle(state.dialogue.speaker, ch.reply || 'Noted.', 4.5);
    const q = _getActiveQuest();
    if (q && !q.completed) advanceQuestStage(q.id, ch.flag);
    closeDialogue();
    return { ok: true, faction: fac, rep: state.reputation[fac], gold: state.gold, flag: ch.flag };
  }

  function closeDialogue(){
    state.dialogue.open = false;
    dlgEl.style.display = 'none';
  }

  // ── #3 Quest Advancement ──
  function advanceQuestStage(questId, branchTag){
    const q = state.quests.list.find(x => x.id === questId) || _getActiveQuest();
    if (!q) return { ok: false };
    if (q.stages[q.stage]) q.stages[q.stage].done = true;
    if (branchTag) q.branchOutcome = branchTag;
    if (q.stage + 1 < q.stages.length) {
      q.stage += 1;
      grantRewards(80, 45);
    } else {
      q.completed = true;
      grantRewards(220, 150);
    }
    _renderQuestTracker();
    saveGameSlot('autosave').catch(() => {});
    return { ok: true, questId: q.id, stage: q.stage, completed: q.completed, branchOutcome: q.branchOutcome };
  }

  // ── #5 Skill Tree Unlock ──
  function unlockSkill(skillId){
    const tree = BIOME_SKILL_TREES[worldId] || BIOME_SKILL_TREES.aethergate_frontier;
    const node = tree.find(n => n.id === skillId);
    if (!node) return { ok: false, error: 'unknown_skill' };
    if (state.unlockedSkills.includes(skillId)) return { ok: true, already: true, stats: getSkillStats() };
    if (state.skillPoints < 1) return { ok: false, error: 'insufficient_skill_points' };
    state.skillPoints -= 1;
    state.unlockedSkills.push(skillId);
    showSubtitle(theme.skillTitle, 'Unlocked: ' + node.name + ' (' + node.desc + ')', 3.5);
    _renderQuestTracker();
    if (state.activeModal === 'skills') renderActiveModal();
    saveGameSlot('autosave').catch(() => {});
    return { ok: true, skillId, remainingPoints: state.skillPoints, stats: getSkillStats() };
  }

  // ── #6 Fast Travel & Fog-of-War ──
  function revealFogAt(x, z){
    const bonus = getSkillStats().revealBonus || 0;
    const radius = 24 + bonus;
    for (let gy = 0; gy < 16; gy++) {
      for (let gx = 0; gx < 16; gx++) {
        const wx = ((gx + 0.5) / 16 - 0.5) * 140;
        const wz = ((gy + 0.5) / 16 - 0.5) * 140;
        if (Math.hypot(wx - x, wz - z) <= radius) state.map.fogGrid[gy * 16 + gx] = 1;
      }
    }
  }

  function fastTravel(waypointId){
    const wp = state.map.waypoints.find(w => w.id === waypointId && w.unlocked);
    if (!wp) return { ok: false, error: 'waypoint_locked_or_missing' };
    if (typeof ctx.teleportPlayer === 'function') ctx.teleportPlayer(wp.x, wp.z);
    revealFogAt(wp.x, wp.z);
    state.map.lastFastTravel = wp.id;
    showSubtitle('FAST TRAVEL', 'Arrived at ' + wp.name, 3.0);
    closeModal();
    return { ok: true, waypoint: wp.id, x: wp.x, z: wp.z };
  }

  // ── #7 Expressive Traversal: Double-Jump, Glider, Mantle, Swim ──
  function triggerTraversalJump(){
    const tr = state.traversal;
    if (tr.jumpsUsed === 0) {
      tr.jumpsUsed = 1;
      if (typeof ctx.applyVerticalImpulse === 'function') ctx.applyVerticalImpulse(8.0);
      return { kind: 'jump', jumpsUsed: 1 };
    }
    if (tr.jumpsUsed < tr.maxJumps) {
      tr.jumpsUsed = 2;
      tr.doubleJumpCount += 1;
      tr.isGliding = true;
      gliderWings.visible = true;
      jumpRing.visible = true;
      jumpRing.material.opacity = 0.9;
      const pPos = ctx.getPlayerPos ? ctx.getPlayerPos() : [0, 1, 0];
      jumpRing.position.set(pPos[0], pPos[1] + 0.05, pPos[2]);
      if (typeof ctx.applyVerticalImpulse === 'function') ctx.applyVerticalImpulse(7.4);
      return { kind: 'double_jump_glide', jumpsUsed: 2, doubleJumpCount: tr.doubleJumpCount };
    }
    tr.isGliding = !tr.isGliding;
    gliderWings.visible = tr.isGliding;
    return { kind: 'glide_toggle', isGliding: tr.isGliding };
  }

  // ── #8 Dynamic Day/Night & Live Weather ──
  function setEnvironment(opts){
    if (opts && opts.timeOfDay !== undefined) state.environment.timeOfDay = ((Number(opts.timeOfDay) % 24) + 24) % 24;
    if (opts && opts.weather) {
      state.environment.weather = String(opts.weather);
      state.environment.npcWeatherReaction = state.environment.weather === 'rain' ? 'shelter_umbrella' : (state.environment.weather === 'mist' ? 'lantern_patrol' : 'normal');
    }
    if (opts && opts.paused !== undefined) state.environment.paused = !!opts.paused;
    _applyEnvironmentLighting();
    _renderQuestTracker();
    return { ...state.environment };
  }

  function _applyEnvironmentLighting(){
    const t = state.environment.timeOfDay;
    const sunElev = Math.sin(((t - 6) / 24) * Math.PI * 2); // -1 midnight .. +1 noon
    const daylight = Math.max(0.18, Math.min(1.0, (sunElev + 0.35) / 1.35));
    state.environment.duskLanternGlow = Number(Math.max(0, 1.0 - daylight).toFixed(2));
    if (ctx.sunLight && worldId !== 'sunken_catacombs' && worldId !== 'neon_harbor') {
      ctx.sunLight.intensity = 0.65 + daylight * 1.65;
      const ang = ((t - 6) / 24) * Math.PI * 2;
      ctx.sunLight.position.set(Math.cos(ang) * 48, Math.max(8, Math.sin(ang) * 52 + 16), 24);
    }
    if (scene.fog && 'density' in scene.fog) {
      const baseFog = worldId === 'neon_harbor' ? 0.0085 : (worldId === 'sunken_catacombs' ? 0.011 : 0.0045);
      const wxAdd = state.environment.weather === 'mist' ? 0.0045 : (state.environment.weather === 'rain' ? 0.0022 : 0.0);
      scene.fog.density = baseFog + wxAdd;
    }
  }

  // ── #9 Emergent World Events ──
  function triggerWorldEvent(){
    const sp = state.worldEvent.spec;
    state.worldEvent.active = true;
    state.worldEvent.remainingSec = sp.duration;
    eventBeacon.visible = true;
    eventBeacon.position.set(sp.x, 13, sp.z);
    showSubtitle('WORLD EVENT', sp.title + ' started! Reach beacon to claim rewards.', 4.5);
    _renderQuestTracker();
    return { ok: true, event: sp.title, x: sp.x, z: sp.z };
  }

  function completeWorldEvent(){
    if (!state.worldEvent.active) return { ok: false };
    const sp = state.worldEvent.spec;
    state.worldEvent.active = false;
    state.worldEvent.remainingSec = 0;
    state.worldEvent.completedCount += 1;
    eventBeacon.visible = false;
    grantRewards(sp.rewardXp, sp.rewardGold);
    showSubtitle('WORLD EVENT CLEARED', sp.title + ' complete! (+' + sp.rewardXp + ' XP, +' + sp.rewardGold + 'g)', 4.5);
    _renderQuestTracker();
    return { ok: true, completedCount: state.worldEvent.completedCount };
  }

  // ── #10 Persistent Cloud Save Slots ──
  async function saveGameSlot(slot){
    const s = slot || 'autosave';
    const pos = ctx.getPlayerPos ? ctx.getPlayerPos() : [0, 0, 0];
    const payload = {
      pos: [Number(pos[0] || 0), Number(pos[1] || 0), Number(pos[2] || 0)],
      level: state.level,
      xp: state.xp,
      gold: state.gold,
      skills: state.unlockedSkills.slice(),
      quests: { pinned: state.quests.activeId, journal: state.quests.list },
      reputation: { ...state.reputation },
      waypoints: state.map.waypoints.filter(w => w.unlocked).map(w => w.id),
      codex: state.codex.discoveredLore.map(l => l.id),
      settings: { ...state.accessibility },
    };
    state.saves.slots[s] = payload;
    state.saves.lastSavedSlot = s;
    try { localStorage.setItem('cere_save_' + worldId + '_' + s, JSON.stringify(payload)); } catch(_){}
    try {
      const r = await fetch('/v1/worlds/' + encodeURIComponent(worldId) + '/saves', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ player_id: playerId, slot: s, payload }),
      });
      if (r.ok) return await r.json();
    } catch(_){}
    return { ok: true, slot: s, fallback: 'localStorage' };
  }

  async function loadGameSlot(slot){
    const s = slot || 'autosave';
    let data = null;
    try {
      const r = await fetch('/v1/worlds/' + encodeURIComponent(worldId) + '/saves?player_id=' + encodeURIComponent(playerId) + '&slot=' + encodeURIComponent(s));
      if (r.ok) {
        const j = await r.json();
        if (j && j.saves && j.saves[s] && !j.saves[s].empty) data = j.saves[s];
      }
    } catch(_){}
    if (!data) {
      try { data = JSON.parse(localStorage.getItem('cere_save_' + worldId + '_' + s) || 'null'); } catch(_){}
    }
    if (!data) return { ok: false, error: 'slot_empty' };
    state.level = Number(data.level || 1);
    state.xp = Number(data.xp || 0);
    state.gold = Number(data.gold || 0);
    if (Array.isArray(data.skills)) state.unlockedSkills = data.skills.slice();
    if (data.reputation && typeof data.reputation === 'object') Object.assign(state.reputation, data.reputation);
    if (Array.isArray(data.pos) && typeof ctx.teleportPlayer === 'function') ctx.teleportPlayer(data.pos[0], data.pos[2]);
    state.saves.lastLoadedSlot = s;
    showSubtitle('SAVE LOADED', 'Restored ' + s + ' (Lv.' + state.level + ', ' + state.gold + 'g)', 3.0);
    _renderQuestTracker();
    return { ok: true, slot: s, level: state.level, gold: state.gold };
  }

  // ── #11 Co-op Party & Live 3D Speedway Ghost Replay ──
  async function partyAction(action, extra){
    const body = Object.assign({ action, player_id: playerId, party_id: state.multiplayer.partyId || ('party_' + playerId) }, extra || {});
    try {
      const r = await fetch('/v1/worlds/' + encodeURIComponent(worldId) + '/party', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      if (r.ok) {
        const j = await r.json();
        state.multiplayer.parties = j.parties || {};
        if (action === 'create' || action === 'join') state.multiplayer.partyId = body.party_id;
        if (action === 'leave') state.multiplayer.partyId = null;
        if (j.world_boss) state.multiplayer.sharedBossHp = j.world_boss.hp;
        if (state.activeModal === 'party') renderActiveModal();
        return j;
      }
    } catch(_){}
    return { ok: false };
  }

  async function submitGhostLap(lapSec, customSamples){
    const samples = Array.isArray(customSamples) && customSamples.length
      ? customSamples.slice(0, 240)
      : (state.multiplayer.ghostRecording.length ? state.multiplayer.ghostRecording.slice(0, 240) : [
          [0.0, 31, 0.2, 0, 0], [5.0, 0, 0.2, -31, 1.57], [10.0, -31, 0.2, 0, 3.14], [15.0, 0, 0.2, 31, 4.71], [20.0, 31, 0.2, 0, 6.28]
        ]);
    const body = { ghost_id: 'ghost_' + playerId, player_id: playerId, lap_sec: Number(lapSec || 20.0), samples };
    try {
      const r = await fetch('/v1/worlds/' + encodeURIComponent(worldId) + '/ghosts', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      if (r.ok) {
        const j = await r.json();
        state.multiplayer.ghostPlayback = j.ghost || body;
        ghostCar.visible = true;
        return j;
      }
    } catch(_){}
    state.multiplayer.ghostPlayback = body;
    ghostCar.visible = true;
    return { ok: true, fallback: true };
  }

  async function refreshGhosts(){
    try {
      const r = await fetch('/v1/worlds/' + encodeURIComponent(worldId) + '/ghosts');
      if (r.ok) {
        const j = await r.json();
        state.multiplayer.ghosts = j.ghosts || [];
        if (state.multiplayer.ghosts.length) {
          state.multiplayer.ghostPlayback = state.multiplayer.ghosts[0];
          if (worldId === 'sunset_speedway') ghostCar.visible = true;
        }
        return j;
      }
    } catch(_){}
    return { ok: false, ghosts: [] };
  }

  // ── #12 Free-Cam Photo Mode & Snapshot Upload ──
  function setPhotoMode(active, opts){
    const pm = state.photoMode;
    const on = Boolean(active);
    if (on && !pm.active && ctx.camera) pm.savedFov = ctx.camera.fov || 60;
    pm.active = on;
    if (opts && opts.fov !== undefined) pm.fov = Math.max(25, Math.min(95, Number(opts.fov)));
    if (opts && opts.grade) pm.grade = String(opts.grade);
    if (opts && opts.hideHud !== undefined) pm.hideHud = !!opts.hideHud;
    if (ctx.camera) {
      ctx.camera.fov = pm.active ? pm.fov : pm.savedFov;
      ctx.camera.updateProjectionMatrix();
    }
    const cvs = ctx.renderer && ctx.renderer.domElement;
    if (cvs) cvs.style.filter = pm.active ? (PHOTO_GRADES[pm.grade] || 'none') : 'none';
    _renderQuestTracker();
    return { ...pm };
  }

  async function capturePhotoSnapshot(){
    const cvs = ctx.renderer && ctx.renderer.domElement;
    if (!cvs) return { ok: false, error: 'no_canvas' };
    const dataUrl = cvs.toDataURL('image/jpeg', 0.88);
    const photoId = worldId + '_' + Date.now();
    try {
      const r = await fetch('/v1/worlds/' + encodeURIComponent(worldId) + '/photos', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ photo_id: photoId, image_b64: dataUrl, grade: state.photoMode.grade, camera: { fov: state.photoMode.fov } }),
      });
      if (r.ok) {
        const j = await r.json();
        state.photoMode.lastPhotoUrl = (j.photo && j.photo.url) || null;
        state.photoMode.galleryCount = Number(j.gallery_total || (state.photoMode.galleryCount + 1));
        showSubtitle('PHOTO MODE', 'Snapshot saved to gallery! (' + state.photoMode.galleryCount + ' total)', 3.5);
        return j;
      }
    } catch(_){}
    return { ok: false };
  }

  // ── Unified Modal Renderer ──
  function toggleModal(id){
    if (state.activeModal === id) { closeModal(); return; }
    state.activeModal = id;
    if (id === 'photo') setPhotoMode(true);
    else if (state.photoMode.active) setPhotoMode(false);
    renderActiveModal();
    _renderCombatHud();
  }

  function closeModal(){
    if (state.photoMode.active) setPhotoMode(false);
    state.activeModal = null;
    modalEl.style.display = 'none';
    _renderCombatHud();
  }

  function renderActiveModal(){
    const id = state.activeModal;
    if (!id) { modalEl.style.display = 'none'; return; }
    modalEl.style.display = 'block';
    const header = (title) =>
      '<div style="display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid rgba(255,255,255,0.16);padding-bottom:8px;margin-bottom:12px;">' +
      '<strong style="font-size:16px;color:' + theme.accent + ';">' + _esc(title) + '</strong>' +
      '<button class="cere-aaa-btn" data-close-modal="1">ESC Close</button></div>';

    if (id === 'quest') {
      modalEl.innerHTML = header('Quest Journal & Objectives') +
        state.quests.list.map(q =>
          '<div style="padding:10px;border:1px solid rgba(255,255,255,0.14);border-radius:8px;margin-bottom:8px;">' +
          '<div style="display:flex;justify-content:space-between;"><strong>' + _esc(q.title) + '</strong>' +
          '<span style="color:' + theme.accent + ';">' + (q.completed ? 'COMPLETED' : ('Stage ' + (q.stage + 1) + '/' + q.stages.length)) + '</span></div>' +
          q.stages.map((s, si) => '<div style="margin-top:4px;font-size:12px;color:' + (s.done ? '#4ade80' : (si === q.stage ? '#ffffff' : '#94a3b8')) + ';">' + (s.done ? '✓ ' : (si === q.stage ? '▸ ' : '○ ')) + _esc(s.title) + '</div>').join('') +
          (!q.completed ? '<div style="margin-top:8px;display:flex;gap:6px;"><button class="cere-aaa-btn" data-adv-quest="' + _esc(q.id) + '">Advance Stage</button><button class="cere-aaa-btn" data-open-dlg="1">Speak to Contact</button></div>' : '') +
          '</div>'
        ).join('') +
        '<div style="font-size:12px;color:' + theme.muted + ';">Faction Standing: ' + Object.entries(state.reputation).map(([k, v]) => _esc(k) + ': ' + v).join(' · ') + '</div>';
      modalEl.querySelectorAll('[data-adv-quest]').forEach(b => b.addEventListener('click', () => { advanceQuestStage(b.dataset.advQuest); renderActiveModal(); }));
      modalEl.querySelectorAll('[data-open-dlg]').forEach(b => b.addEventListener('click', () => { closeModal(); openDialogue('lead_contact'); }));
    } else if (id === 'skills') {
      const tree = BIOME_SKILL_TREES[worldId] || BIOME_SKILL_TREES.aethergate_frontier;
      const stats = getSkillStats();
      const branches = [...new Set(tree.map(n => n.branch))];
      modalEl.innerHTML = header(theme.skillTitle + ' — ' + state.skillPoints + ' Skill Points') +
        '<div style="font-size:12px;margin-bottom:10px;color:' + theme.muted + ';">Live Multipliers: DMG x' + stats.damageMult + ' · Parry x' + stats.parryWindowMult + ' · Glide x' + stats.glideSpeedMult + ' · Stagger x' + stats.staggerMult + (stats.synergyActive ? ' · ★ SYNERGY ACTIVE (+12% DMG)' : '') + '</div>' +
        '<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:8px;">' +
        branches.map(br =>
          '<div><div style="font-weight:700;color:' + theme.accent + ';margin-bottom:6px;text-align:center;">' + _esc(br) + '</div>' +
          tree.filter(n => n.branch === br).map(n => {
            const owned = state.unlockedSkills.includes(n.id);
            return '<div style="padding:8px;border:1px solid ' + (owned ? '#4ade80' : 'rgba(255,255,255,0.18)') + ';border-radius:6px;margin-bottom:6px;background:' + (owned ? 'rgba(34,197,94,0.16)' : 'rgba(15,23,42,0.55)') + ';">' +
              '<div style="font-weight:700;font-size:12px;">T' + n.tier + ' ' + _esc(n.name) + '</div>' +
              '<div style="font-size:11px;color:' + theme.muted + ';margin:3px 0 6px;">' + _esc(n.desc) + '</div>' +
              '<button class="cere-aaa-btn" style="width:100%;" data-unlock-skill="' + _esc(n.id) + '">' + (owned ? 'UNLOCKED' : 'Unlock (1 SP)') + '</button></div>';
          }).join('') + '</div>'
        ).join('') + '</div>';
      modalEl.querySelectorAll('[data-unlock-skill]').forEach(b => b.addEventListener('click', () => unlockSkill(b.dataset.unlockSkill)));
    } else if (id === 'map') {
      const exploredPct = Math.round((state.map.fogGrid.reduce((a, b) => a + b, 0) / 256) * 100);
      modalEl.innerHTML = header('World Map & Fast-Travel (' + exploredPct + '% Explored)') +
        '<div style="display:flex;gap:12px;flex-wrap:wrap;align-items:flex-start;">' +
        '<canvas id="cereAaaMapCanvas" width="340" height="280" style="border:1px solid ' + theme.border + ';border-radius:8px;background:#070c16;"></canvas>' +
        '<div style="flex:1;min-width:190px;display:flex;flex-direction:column;gap:6px;">' +
        '<div style="font-size:12px;color:' + theme.muted + ';">1-Click Fast-Travel Waypoints:</div>' +
        state.map.waypoints.map(w =>
          '<button class="cere-aaa-btn" style="text-align:left;" data-ft-wp="' + _esc(w.id) + '">✦ ' + _esc(w.name) + ' (' + w.x + ', ' + w.z + ')</button>'
        ).join('') +
        '<div style="margin-top:6px;display:flex;gap:6px;"><button class="cere-aaa-btn" data-map-zoom="1.25">Zoom +</button><button class="cere-aaa-btn" data-map-zoom="0.8">Zoom -</button></div>' +
        '</div></div>';
      modalEl.querySelectorAll('[data-ft-wp]').forEach(b => b.addEventListener('click', () => fastTravel(b.dataset.ftWp)));
      modalEl.querySelectorAll('[data-map-zoom]').forEach(b => b.addEventListener('click', () => {
        state.map.zoom = Math.max(0.7, Math.min(2.4, state.map.zoom * Number(b.dataset.mapZoom)));
        _drawMapCanvas();
      }));
      _drawMapCanvas();
    } else if (id === 'codex') {
      const qStr = (state.codex.query || '').toLowerCase();
      const lore = state.codex.discoveredLore.filter(l => !qStr || (l.title + ' ' + l.text).toLowerCase().includes(qStr));
      modalEl.innerHTML = header('Lore Codex, Bestiary & World Events') +
        '<div style="display:flex;gap:6px;margin-bottom:10px;align-items:center;">' +
        '<button class="cere-aaa-btn" data-codex-tab="lore">Lore Shards (' + state.codex.discoveredLore.length + ')</button>' +
        '<button class="cere-aaa-btn" data-codex-tab="bestiary">Bestiary (' + state.codex.bestiary.length + ')</button>' +
        '<button class="cere-aaa-btn" data-trig-event="1">⚡ Start World Event</button>' +
        '<input id="cereCodexSearch" placeholder="Search codex..." value="' + _esc(state.codex.query) + '" style="flex:1;padding:5px 8px;border-radius:6px;border:1px solid ' + theme.border + ';background:#0b1220;color:#fff;font-size:12px;"></div>' +
        (state.codex.tab === 'bestiary'
          ? state.codex.bestiary.map(m => '<div style="padding:8px;border:1px solid rgba(255,255,255,0.14);border-radius:6px;margin-bottom:6px;"><strong>' + _esc(m.name) + '</strong> <span style="color:' + theme.accent + ';font-size:11px;">[' + _esc(m.biome) + ']</span><div style="font-size:12px;color:#e2e8f0;margin-top:3px;">Weakness: ' + _esc(m.weakness) + ' · ' + _esc(m.p2Note) + '</div></div>').join('')
          : lore.map(l => '<div style="padding:8px;border:1px solid rgba(255,255,255,0.14);border-radius:6px;margin-bottom:6px;"><strong>' + _esc(l.title) + '</strong> <span style="color:' + theme.muted + ';font-size:11px;">(' + _esc(l.category) + ')</span><div style="font-size:12px;color:#e2e8f0;margin-top:3px;">' + _esc(l.text) + '</div></div>').join(''));
      modalEl.querySelectorAll('[data-codex-tab]').forEach(b => b.addEventListener('click', () => { state.codex.tab = b.dataset.codexTab; renderActiveModal(); }));
      modalEl.querySelector('[data-trig-event]').addEventListener('click', () => { triggerWorldEvent(); closeModal(); });
      const inp = modalEl.querySelector('#cereCodexSearch');
      if (inp) inp.addEventListener('input', (e) => { state.codex.query = e.target.value; renderActiveModal(); });
    } else if (id === 'party') {
      modalEl.innerHTML = header('Co-op Party, Shared World Boss & Speedway Ghosts') +
        '<div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:10px;">' +
        '<button class="cere-aaa-btn" data-pty="create">Create Co-op Party</button>' +
        '<button class="cere-aaa-btn" data-pty="boss_damage">Deal Shared Boss Strike (-15 HP)</button>' +
        '<button class="cere-aaa-btn" data-pty="leave">Leave Party</button>' +
        '<button class="cere-aaa-btn" data-ghost="submit">Record & Race Ghost Lap</button></div>' +
        '<div style="font-size:12px;color:#e2e8f0;">Active Party: <strong>' + _esc(state.multiplayer.partyId || 'Solo') + '</strong> · Shared World Boss HP: <strong>' + state.multiplayer.sharedBossHp + '/100</strong></div>' +
        '<div style="font-size:12px;color:' + theme.muted + ';margin-top:6px;">Active Speedway Ghost: ' + (state.multiplayer.ghostPlayback ? (_esc(state.multiplayer.ghostPlayback.player_id) + ' (' + state.multiplayer.ghostPlayback.lap_sec + 's)') : 'None yet') + '</div>';
      modalEl.querySelectorAll('[data-pty]').forEach(b => b.addEventListener('click', () => partyAction(b.dataset.pty, b.dataset.pty === 'boss_damage' ? { damage: 15 } : {})));
      modalEl.querySelector('[data-ghost]').addEventListener('click', () => submitGhostLap(19.4).then(() => renderActiveModal()));
    } else if (id === 'saves') {
      modalEl.innerHTML = header('Cloud Save Slots & Checkpoints') +
        ['autosave', 'slot_1', 'slot_2', 'slot_3'].map(sl =>
          '<div style="display:flex;justify-content:space-between;align-items:center;padding:8px;border:1px solid rgba(255,255,255,0.14);border-radius:6px;margin-bottom:6px;">' +
          '<div><strong>' + sl.toUpperCase() + '</strong></div>' +
          '<div style="display:flex;gap:6px;"><button class="cere-aaa-btn" data-save-slot="' + sl + '">Save</button><button class="cere-aaa-btn" data-load-slot="' + sl + '">Load</button></div></div>'
        ).join('');
      modalEl.querySelectorAll('[data-save-slot]').forEach(b => b.addEventListener('click', () => saveGameSlot(b.dataset.saveSlot).then(() => showSubtitle('SAVE', 'Saved to ' + b.dataset.saveSlot, 2.5))));
      modalEl.querySelectorAll('[data-load-slot]').forEach(b => b.addEventListener('click', () => loadGameSlot(b.dataset.loadSlot)));
    } else if (id === 'photo') {
      modalEl.innerHTML = header('Free-Cam Photo Mode & Environment') +
        '<div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;font-size:12px;">' +
        '<label>FOV (' + state.photoMode.fov + '°)<input id="pmFov" type="range" min="25" max="95" value="' + state.photoMode.fov + '" style="width:100%;"></label>' +
        '<label>Time of Day (' + state.environment.timeOfDay.toFixed(1) + 'h)<input id="pmTod" type="range" min="0" max="24" step="0.5" value="' + state.environment.timeOfDay.toFixed(1) + '" style="width:100%;"></label>' +
        '<label>Color Grade<select id="pmGrade" style="width:100%;background:#0b1220;color:#fff;border:1px solid ' + theme.border + ';padding:4px;">' +
        Object.keys(PHOTO_GRADES).map(g => '<option value="' + g + '"' + (g === state.photoMode.grade ? ' selected' : '') + '>' + g + '</option>').join('') + '</select></label>' +
        '<label>Weather<select id="pmWx" style="width:100%;background:#0b1220;color:#fff;border:1px solid ' + theme.border + ';padding:4px;">' +
        ['clear', 'rain', 'mist', 'petals_ash'].map(w => '<option value="' + w + '"' + (w === state.environment.weather ? ' selected' : '') + '>' + w + '</option>').join('') + '</select></label></div>' +
        '<div style="margin-top:12px;display:flex;gap:8px;"><button class="cere-aaa-btn" id="pmSnap">📸 Capture Snapshot</button><button class="cere-aaa-btn" id="pmHideHud">' + (state.photoMode.hideHud ? 'Show HUD' : 'Hide HUD') + '</button></div>';
      modalEl.querySelector('#pmFov').addEventListener('input', e => setPhotoMode(true, { fov: Number(e.target.value) }));
      modalEl.querySelector('#pmTod').addEventListener('input', e => setEnvironment({ timeOfDay: Number(e.target.value), paused: true }));
      modalEl.querySelector('#pmGrade').addEventListener('change', e => setPhotoMode(true, { grade: e.target.value }));
      modalEl.querySelector('#pmWx').addEventListener('change', e => setEnvironment({ weather: e.target.value }));
      modalEl.querySelector('#pmSnap').addEventListener('click', () => capturePhotoSnapshot());
      modalEl.querySelector('#pmHideHud').addEventListener('click', () => { setPhotoMode(true, { hideHud: !state.photoMode.hideHud }); renderActiveModal(); });
    } else if (id === 'access') {
      const a = state.accessibility;
      modalEl.innerHTML = header('Accessibility & Remappable Keybinds') +
        '<div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;font-size:12px;margin-bottom:10px;">' +
        '<label><input id="accSub" type="checkbox"' + (a.subtitles ? ' checked' : '') + '> Live Subtitles / Closed Captions</label>' +
        '<label><input id="accMotion" type="checkbox"' + (a.reducedMotion ? ' checked' : '') + '> Reduced Motion (No Camera Shake)</label>' +
        '<label><input id="accHc" type="checkbox"' + (a.highContrast ? ' checked' : '') + '> High-Contrast HUD</label>' +
        '<label>Font Scale (' + a.fontScale + '%)<input id="accFont" type="range" min="100" max="140" step="5" value="' + a.fontScale + '" style="width:100%;"></label>' +
        '<label>Colorblind HUD<select id="accCb" style="width:100%;background:#0b1220;color:#fff;border:1px solid ' + theme.border + ';padding:4px;">' +
        Object.keys(COLORBLIND_PALETTES).map(c => '<option value="' + c + '"' + (c === a.colorblind ? ' selected' : '') + '>' + c + '</option>').join('') + '</select></label></div>' +
        '<div style="font-size:12px;color:' + theme.accent + ';font-weight:700;margin-bottom:6px;">Keybinds (click to rebind):</div>' +
        '<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:6px;">' +
        Object.entries(a.keybinds).map(([act, code]) =>
          '<button class="cere-aaa-btn" data-rebind="' + _esc(act) + '">' + _esc(act) + ': ' + _esc(a.rebindingAction === act ? 'Press key...' : code) + '</button>'
        ).join('') + '</div>';
      modalEl.querySelector('#accSub').addEventListener('change', e => { a.subtitles = e.target.checked; _applyAccessibilityCss(); });
      modalEl.querySelector('#accMotion').addEventListener('change', e => { a.reducedMotion = e.target.checked; _applyAccessibilityCss(); });
      modalEl.querySelector('#accHc').addEventListener('change', e => { a.highContrast = e.target.checked; _applyAccessibilityCss(); });
      modalEl.querySelector('#accFont').addEventListener('input', e => { a.fontScale = Number(e.target.value); _applyAccessibilityCss(); renderActiveModal(); });
      modalEl.querySelector('#accCb').addEventListener('change', e => { a.colorblind = e.target.value; _applyAccessibilityCss(); _renderQuestTracker(); });
      modalEl.querySelectorAll('[data-rebind]').forEach(b => b.addEventListener('click', () => { a.rebindingAction = b.dataset.rebind; renderActiveModal(); }));
    }
    const closeBtn = modalEl.querySelector('[data-close-modal]');
    if (closeBtn) closeBtn.addEventListener('click', closeModal);
  }

  function _drawMapCanvas(){
    const cv = modalEl.querySelector('#cereAaaMapCanvas');
    if (!cv) return;
    const g = cv.getContext('2d');
    const w = cv.width, h = cv.height;
    g.fillStyle = '#070c16'; g.fillRect(0, 0, w, h);
    const cellW = w / 16, cellH = h / 16;
    for (let gy = 0; gy < 16; gy++) {
      for (let gx = 0; gx < 16; gx++) {
        g.fillStyle = state.map.fogGrid[gy * 16 + gx] ? 'rgba(56,189,248,0.16)' : 'rgba(2,6,23,0.92)';
        g.fillRect(gx * cellW, gy * cellH, cellW - 1, cellH - 1);
      }
    }
    const toPx = (x, z) => [w * 0.5 + (x / 70) * (w * 0.45) * state.map.zoom, h * 0.5 + (z / 70) * (h * 0.45) * state.map.zoom];
    // Waypoints
    state.map.waypoints.forEach(wp => {
      const [px, py] = toPx(wp.x, wp.z);
      g.fillStyle = theme.accent;
      g.beginPath(); g.arc(px, py, 5, 0, Math.PI * 2); g.fill();
      g.fillStyle = '#f8fafc'; g.font = '10px sans-serif'; g.fillText(wp.name, px + 7, py + 3);
    });
    // Boss marker
    const [bx, by] = toPx(state.boss.x, state.boss.z);
    g.fillStyle = '#f43f5e';
    g.beginPath(); g.arc(bx, by, 6, 0, Math.PI * 2); g.fill();
    // Player arrow
    const pPos = ctx.getPlayerPos ? ctx.getPlayerPos() : [0, 0, 0];
    const [px, py] = toPx(pPos[0], pPos[2]);
    g.fillStyle = '#4ade80';
    g.beginPath(); g.arc(px, py, 5.5, 0, Math.PI * 2); g.fill();
  }

  // ── Keyboard Listener (Honors Remappable Keybinds!) ──
  const onKeyDown = (e) => {
    if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA' || e.target.tagName === 'SELECT')) return;
    if (state.accessibility.rebindingAction) {
      e.preventDefault();
      state.accessibility.keybinds[state.accessibility.rebindingAction] = e.code;
      state.accessibility.rebindingAction = null;
      _applyAccessibilityCss();
      renderActiveModal();
      return;
    }
    if (e.code === 'Escape') { closeDialogue(); closeModal(); return; }
    if (state.dialogue.open && (e.key === '1' || e.key === '2' || e.key === '3')) {
      chooseDialogueOption(Number(e.key) - 1);
      return;
    }
    const kb = state.accessibility.keybinds;
    if (e.code === kb.lockOn) { e.preventDefault(); toggleLockOn(); }
    else if (e.code === kb.parry) { triggerTimedParry(); }
    else if (e.code === kb.comboAttack) { triggerComboAttack(); }
    else if (e.code === kb.questLog) { toggleModal('quest'); }
    else if (e.code === kb.skillTree) { toggleModal('skills'); }
    else if (e.code === kb.worldMap) { toggleModal('map'); }
    else if (e.code === kb.codex) { toggleModal('codex'); }
    else if (e.code === kb.party) { toggleModal('party'); }
    else if (e.code === kb.photoMode) { toggleModal('photo'); }
    else if (e.code === kb.accessibility) { toggleModal('access'); }
    else if (e.code === kb.saveMenu) { toggleModal('saves'); }
    else if (e.code === kb.dialogue) { openDialogue('lead_contact'); }
    else if (e.code === 'KeyQ') { useHealingPotion(); }
    else if (e.code === 'KeyG') { state.wayfindingPulse = 4.0; }
    else if (e.code === 'KeyC') { toggleCrouch(); }
    else if (e.code === 'ShiftLeft') { triggerDodgeRoll(); }
    else if (e.code === 'Space') { state.traversal.spaceHeld = true; }
  };
  const onKeyUp = (e) => {
    if (e.code === 'Space') {
      state.traversal.spaceHeld = false;
      state.traversal.isGliding = false;
      gliderWings.visible = false;
    }
  };
  window.addEventListener('keydown', onKeyDown);
  window.addEventListener('keyup', onKeyUp);

  _applyAccessibilityCss();
  revealFogAt(0, 0);
  _applyEnvironmentLighting();
  _renderQuestTracker();
  refreshGhosts().catch(() => {});

  function getEndgameRoster(level){
    const roster = BIOME_ENDGAME_ENEMIES[worldId] || BIOME_ENDGAME_ENEMIES.aethergate_frontier;
    return roster.filter(e => level >= e.minLevel).map(e => ({ ...e }));
  }

  function getLevelCombatScaling(level){
    // Smooth scaling from Lv.50 to Lv.100
    const t = Math.max(0, Math.min(1, (level - 50) / 50));
    return {
      comboFinisherMult: 1.0 + t * 0.5, // 1.0x to 1.5x
      parryPostureBonus: 1.0 + t * 0.4, // 1.0x to 1.4x
    };
  }

  function triggerAmbientNpcChatter(){
    const lines = BIOME_IDLE_NPC_LINES[worldId] || BIOME_IDLE_NPC_LINES.aethergate_frontier;
    const line = lines[Math.floor(Math.random() * lines.length)];
    showSubtitle('NPC', line, 4.0);
    return { ok: true, line };
  }

  function triggerChestOpenVfx(x, z){
    // Spawn a short-lived golden ring & rising light burst on aaa3dGroup
    const ringGeo = new THREE.RingGeometry(0.5, 1.2, 32);
    const ringMat = new THREE.MeshBasicMaterial({ color: 0xffd700, transparent: true, opacity: 0.8, side: THREE.DoubleSide });
    const ring = new THREE.Mesh(ringGeo, ringMat);
    ring.rotation.x = -Math.PI / 2;
    ring.position.set(x, 0.1, z);
    aaa3dGroup.add(ring);

    const burstGeo = new THREE.CylinderGeometry(0.1, 0.8, 2.0, 16);
    const burstMat = new THREE.MeshBasicMaterial({ color: 0xffffaa, transparent: true, opacity: 0.6 });
    const burst = new THREE.Mesh(burstGeo, burstMat);
    burst.position.set(x, 1.0, z);
    aaa3dGroup.add(burst);

    // Animate and remove
    let life = 1.0;
    const animate = () => {
      life -= 0.05;
      ring.material.opacity = life * 0.8;
      ring.scale.setScalar(1.0 + (1.0 - life) * 1.5);
      burst.material.opacity = life * 0.6;
      burst.position.y += 0.05;
      if (life > 0) {
        requestAnimationFrame(animate);
      } else {
        aaa3dGroup.remove(ring);
        aaa3dGroup.remove(burst);
        ringGeo.dispose();
        ringMat.dispose();
        burstGeo.dispose();
        burstMat.dispose();
      }
    };
    animate();
    return { ok: true, x, z };
  }

  function updateDriftHud(driftScore, boostPct){
    if (!driftBarEl) return { ok: false };
    driftBarEl.style.display = 'block';
    const mult = driftScore > 100 ? '4x APEX' : (driftScore > 50 ? '2x' : '1x');
    const boostColor = boostPct > 80 ? '#4ade80' : (boostPct > 40 ? '#facc15' : '#f43f5e');
    driftBarEl.innerHTML =
      '<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">' +
      '<span style="font-weight:700;color:' + theme.accent + ';">DRIFT</span>' +
      '<span style="font-weight:700;color:#ffffff;">' + mult + '</span></div>' +
      '<div style="height:6px;background:#1e293b;border-radius:3px;overflow:hidden;margin-bottom:4px;">' +
      '<div style="height:100%;width:' + Math.min(100, boostPct) + '%;background:' + boostColor + ';"></div></div>' +
      '<div style="font-size:10px;color:' + theme.muted + ';text-align:right;">BOOST ' + Math.round(boostPct) + '%</div>';
    return { ok: true, mult, boostPct };
  }

  const api = {
    schema: 'cereworld.aaa_gameplay_systems.v1',
    state,
    rootEl,
    aaa3dGroup,
    getSkillStats,
    toggleLockOn,
    triggerComboAttack,
    triggerTimedParry,
    applyStatusEffect,
    damageBoss,
    takePlayerDamage,
    triggerPlayerDeath,
    respawnPlayer,
    useHealingPotion,
    triggerDodgeRoll,
    equipGearTier,
    toggleCrouch,
    damageMob,
    startCompetitiveRace,
    finishRaceLap,
    runCombatBalanceTrial,
    openDialogue,
    chooseDialogueOption,
    closeDialogue,
    showSubtitle,
    advanceQuestStage,
    unlockSkill,
    fastTravel,
    revealFogAt,
    triggerTraversalJump,
    setEnvironment,
    triggerWorldEvent,
    completeWorldEvent,
    saveGameSlot,
    loadGameSlot,
    partyAction,
    submitGhostLap,
    refreshGhosts,
    setPhotoMode,
    capturePhotoSnapshot,
    toggleModal,
    closeModal,
    syncProgression,
    updateCompass,
    getEndgameRoster,
    getLevelCombatScaling,
    triggerAmbientNpcChatter,
    triggerChestOpenVfx,
    updateDriftHud,
    setAccessibility: (patch) => { Object.assign(state.accessibility, patch || {}); _applyAccessibilityCss(); _renderQuestTracker(); return { ...state.accessibility }; },
    rebindKey: (action, code) => { state.accessibility.keybinds[action] = String(code); _applyAccessibilityCss(); return { ...state.accessibility.keybinds }; },
    getAuditSnapshot: () => ({
      worldId,
      level: state.level,
      xp: state.xp,
      gold: state.gold,
      combat: { ...state.combat, statusCount: state.combat.statusEffects.length },
      player: { ...state.player },
      stealth: { ...state.stealth },
      mobs: state.mobs.map(m => ({ id: m.id, name: m.name, hp: m.hp, maxHp: m.maxHp, alertState: m.alertState, alive: m.alive })),
      race: { ...state.race },
      dialogue: { open: state.dialogue.open, historyLen: state.dialogue.history.length, subtitleActive: state.dialogue.subtitle.timer > 0 },
      quests: { activeId: state.quests.activeId, count: state.quests.list.length, stage: (_getActiveQuest() || {}).stage || 0, wayfindingMotes: wayMotes.length },
      boss: { id: state.boss.id, hp: state.boss.hp, maxHp: state.boss.maxHp, phase: state.boss.phase, stagger: state.boss.stagger, stunned: state.boss.stunnedTimer > 0 },
      skills: { unlocked: state.unlockedSkills.slice(), points: state.skillPoints, stats: getSkillStats() },
      map: { waypoints: state.map.waypoints.length, exploredCells: state.map.fogGrid.reduce((a, b) => a + b, 0), lastFastTravel: state.map.lastFastTravel },
      traversal: { ...state.traversal },
      environment: { ...state.environment },
      worldEvent: { active: state.worldEvent.active, completedCount: state.worldEvent.completedCount },
      codex: { loreCount: state.codex.discoveredLore.length, bestiaryCount: state.codex.bestiary.length },
      saves: { lastSavedSlot: state.saves.lastSavedSlot, lastLoadedSlot: state.saves.lastLoadedSlot },
      multiplayer: { partyId: state.multiplayer.partyId, sharedBossHp: state.multiplayer.sharedBossHp, ghostActive: !!state.multiplayer.ghostPlayback },
      photoMode: { ...state.photoMode },
      climaxComplete: !!state.climaxComplete,
      accessibility: { ...state.accessibility },
    }),
    _internals: { ctx, lockReticle, parryFlash, wayMotes, bossTelegraphRing, gliderWings, jumpRing, eventBeacon, ghostCar, questBeacon, interactPromptEl, _renderQuestTracker, _renderCombatHud, _renderSubtitle, _applyEnvironmentLighting, syncProgression, updateCompass, onKeyDown, onKeyUp },
  };
  _aaa = api;
  window.__cereAaaSystems = api;
  return api;
}

export function updateAaaGameplaySystems(dt, elapsed, frameState){
  if (!_aaa) return;
  const safeDt = Math.min(0.1, Math.max(0.0, Number(dt) || 0.016));
  const s = _aaa.state;
  const inn = _aaa._internals;
  const fs = frameState || {};
  const px = Number(fs.x || 0), py = Number(fs.y || 0), pz = Number(fs.z || 0);
  const grounded = fs.grounded !== undefined ? !!fs.grounded : (py <= 0.15);

  if (s.photoMode.active) return; // Photo Mode pauses world simulation

  // #1 Lock-On Reticle, Combo Decay, Parry Flash, Status Effect DoT
  if (s.combat.comboTimer > 0) {
    s.combat.comboTimer = Math.max(0, s.combat.comboTimer - safeDt);
    if (s.combat.comboTimer === 0) { s.combat.comboStep = 0; inn._renderCombatHud(); }
  }
  if (s.combat.parryActiveTimer > 0) s.combat.parryActiveTimer = Math.max(0, s.combat.parryActiveTimer - safeDt);
  if (inn.parryFlash.visible) {
    inn.parryFlash.material.opacity = Math.max(0, inn.parryFlash.material.opacity - safeDt * 2.8);
    inn.parryFlash.scale.setScalar(1.0 + (1.0 - inn.parryFlash.material.opacity) * 1.4);
    if (inn.parryFlash.material.opacity <= 0.02) inn.parryFlash.visible = false;
  }
  if (s.combat.lockedTargetId && inn.lockReticle.visible) {
    inn.lockReticle.position.set(s.boss.x, 1.35 + Math.sin(elapsed * 4.0) * 0.15, s.boss.z);
    inn.lockReticle.rotation.z = elapsed * 2.4;
  }
  for (let i = s.combat.statusEffects.length - 1; i >= 0; i--) {
    const fx = s.combat.statusEffects[i];
    fx.remaining -= safeDt;
    fx.tickAcc += safeDt;
    if (fx.tickAcc >= 0.5) {
      fx.tickAcc -= 0.5;
      _aaa.damageBoss(fx.dps * fx.stacks * 0.5, 2);
    }
    if (fx.remaining <= 0) s.combat.statusEffects.splice(i, 1);
  }

  // #2 Subtitle countdown
  if (s.dialogue.subtitle.timer > 0) {
    s.dialogue.subtitle.timer = Math.max(0, s.dialogue.subtitle.timer - safeDt);
    if (s.dialogue.subtitle.timer === 0) inn._renderSubtitle();
  }

  // #3 3D Diegetic Wayfinding Motes — on-demand [G] ground-skimming Guiding Wind pulse (hidden when idle!)
  if (s.wayfindingPulse > 0) {
    s.wayfindingPulse = Math.max(0, s.wayfindingPulse - safeDt);
  }
  if (!s.wayfindingPulse || s.wayfindingPulse <= 0) {
    inn.wayMotes.mesh.visible = false;
  } else {
    inn.wayMotes.mesh.visible = true;
    if (inn.wayMotes.mesh.material) {
      inn.wayMotes.mesh.material.opacity = 0.72 * Math.min(1.0, s.wayfindingPulse / 0.8);
    }
    const q = s.quests.list.find(x => x.id === s.quests.activeId) || s.quests.list[0];
    const st = q && q.stages[Math.min(q.stage, q.stages.length - 1)];
    const tx = st ? Number(st.x || 0) : s.boss.x;
    const tz = st ? Number(st.z || -12) : s.boss.z;
    const gh = inn.ctx.groundHeightAt || (() => 0);
    const dxW = tx - px, dzW = tz - pz;
    const distW = Math.max(0.01, Math.hypot(dxW, dzW));
    const perpX = -dzW / distW, perpZ = dxW / distW;
    for (let i = 0; i < inn.wayMotes.length; i++) {
      const frac = 0.24 + 0.72 * (((i / 16) + (elapsed * 0.28)) % 1.0);
      const sway = Math.sin(elapsed * 2.4 + i * 0.9) * 0.55;
      const mx = px + dxW * frac + perpX * sway;
      const mz = pz + dzW * frac + perpZ * sway;
      const my = gh(mx, mz) + 0.28 + Math.sin(frac * Math.PI) * 0.35 + Math.sin(elapsed * 2.6 + i) * 0.08;
      const d = inn.wayMotes.dummy;
      d.position.set(mx, my, mz);
      d.rotation.y = elapsed * 2.0 + i;
      d.scale.setScalar(0.85);
      d.updateMatrix();
      inn.wayMotes.mesh.setMatrixAt(i, d.matrix);
    }
    inn.wayMotes.mesh.instanceMatrix.needsUpdate = true;
  }

  // #4 Multi-Phase Boss Attack, Counter-Strike & Player Survival Tick
  const pl = s.player;
  if (pl.invulnTimer > 0) pl.invulnTimer = Math.max(0, pl.invulnTimer - safeDt);
  if (pl.dodgeIframes > 0) pl.dodgeIframes = Math.max(0, pl.dodgeIframes - safeDt);
  if (pl.potionCooldown > 0) pl.potionCooldown = Math.max(0, pl.potionCooldown - safeDt);
  if (pl.dead) {
    pl.respawnTimer = Math.max(0, pl.respawnTimer - safeDt);
    if (pl.respawnTimer <= 0) _aaa.respawnPlayer();
  }

  const b = s.boss;
  if (b.stunnedTimer > 0) {
    b.stunnedTimer = Math.max(0, b.stunnedTimer - safeDt);
    if (b.stunnedTimer === 0) b.attackState = 'idle';
  } else if (b.engaged && !pl.dead) {
    b.attackTimer -= safeDt;
    if (b.attackState === 'idle' && b.attackTimer <= 0) {
      b.attackState = 'telegraph';
      b.attackTimer = b.phase >= 2 ? 0.95 : 1.3;
      inn.bossTelegraphRing.visible = true;
      inn.bossTelegraphRing.position.set(b.x, gh(b.x, b.z) + 0.12, b.z);
    } else if (b.attackState === 'telegraph') {
      const sc = 0.5 + (1.0 - Math.max(0, b.attackTimer) / 1.3) * 0.9;
      inn.bossTelegraphRing.scale.setScalar(sc);
      if (b.attackTimer <= 0) {
        b.attackState = 'idle';
        b.attackTimer = b.phase >= 2 ? 2.2 : 3.2;
        inn.bossTelegraphRing.visible = false;
        const distToBoss = Math.hypot(px - b.x, pz - b.z);
        if (distToBoss <= 11.5) {
          _aaa.takePlayerDamage(b.phase >= 2 ? 38 : 28, b.name, true);
        }
      }
    }
  }

  // #4B Patrol Mobs: Vision-Cone Stealth Detection, Aggro Chase & Melee Counter-Attacks
  let maxAlert = 0;
  for (let i = 0; i < s.mobs.length; i++) {
    const m = s.mobs[i];
    if (!m.alive) {
      m.respawnTimer = Math.max(0, m.respawnTimer - safeDt);
      if (m.respawnTimer <= 0) { m.alive = true; m.hp = m.maxHp; m.x = m.homeX; m.z = m.homeZ; m.alertState = 'patrol'; }
      continue;
    }
    if (pl.dead) continue;
    const dist = Math.hypot(px - m.x, pz - m.z);
    const effRange = s.stealth.crouched ? (m.aggroRange * 0.45) : m.aggroRange;
    if (dist <= effRange) {
      s.stealth.alertLevel = Math.min(100, s.stealth.alertLevel + safeDt * (s.stealth.crouched ? 24 : 58));
      m.alertState = s.stealth.alertLevel >= 100 ? 'combat' : 'suspicious';
      if (m.alertState === 'combat' && s.stealth.status !== 'spotted') {
        s.stealth.status = 'spotted';
        s.stealth.detectedCount += 1;
      }
    } else if (dist > m.leashRange) {
      m.alertState = 'patrol';
    }
    if (m.alertState === 'combat') {
      maxAlert = 100;
      m.attackCd = Math.max(0, m.attackCd - safeDt);
      if (dist <= 4.2 && m.attackCd <= 0) {
        m.attackCd = 2.4;
        _aaa.takePlayerDamage(m.damage, m.name, false);
      }
    } else if (m.alertState === 'suspicious') {
      maxAlert = Math.max(maxAlert, s.stealth.alertLevel);
    }
  }
  if (maxAlert === 0 && s.stealth.alertLevel > 0) {
    s.stealth.alertLevel = Math.max(0, s.stealth.alertLevel - safeDt * 18);
    s.stealth.status = s.stealth.alertLevel > 25 ? 'suspicious' : 'hidden';
  }

  // #6 Fog-of-War exploration reveal
  _aaa.revealFogAt(px, pz);

  // #7 Traversal: Glider, Jump Ring, Swimming Buoyancy
  if (grounded) {
    s.traversal.jumpsUsed = 0;
    if (s.traversal.isGliding) { s.traversal.isGliding = false; inn.gliderWings.visible = false; }
  }
  if (s.traversal.isGliding) {
    s.traversal.glideSeconds += safeDt;
    inn.gliderWings.position.set(px, py, pz);
    inn.gliderWings.rotation.y = Number(fs.yaw || 0);
  }
  if (inn.jumpRing.visible) {
    inn.jumpRing.material.opacity = Math.max(0, inn.jumpRing.material.opacity - safeDt * 2.5);
    inn.jumpRing.scale.setScalar(1.0 + (1.0 - inn.jumpRing.material.opacity) * 1.5);
    if (inn.jumpRing.material.opacity <= 0.02) inn.jumpRing.visible = false;
  }
  s.traversal.isSwimming = (py < -0.18);

  // #8 Dynamic Day/Night Clock
  if (!s.environment.paused) {
    s.environment.timeOfDay = (s.environment.timeOfDay + safeDt * s.environment.cycleSpeed) % 24;
    inn._applyEnvironmentLighting();
  }

  // #9 World Event Countdown & Proximity Clear
  if (s.worldEvent.active) {
    s.worldEvent.remainingSec = Math.max(0, s.worldEvent.remainingSec - safeDt);
    const sp = s.worldEvent.spec;
    inn.eventBeacon.rotation.y = elapsed * 1.4;
    if (Math.hypot(px - sp.x, pz - sp.z) < 4.5) {
      _aaa.completeWorldEvent();
    } else if (s.worldEvent.remainingSec <= 0) {
      s.worldEvent.active = false;
      inn.eventBeacon.visible = false;
      inn._renderQuestTracker();
    }
  }

  // #12 P12 Diegetic Active Quest Beacon: always-visible golden guidance marker
  {
    const allDone = s.quests.list.length > 0 && s.quests.list.every(x => x.completed);
    if (allDone) {
      inn.questBeacon.visible = false;
      inn.interactPromptEl.style.display = 'none';
    } else {
      let bq = s.quests.list.find(x => x.id === s.quests.activeId && !x.completed) || s.quests.list.find(x => !x.completed) || null;
      const bst = bq ? bq.stages[Math.min(bq.stage, bq.stages.length - 1)] : null;
      const btx = bst ? Number(bst.x || 0) : s.boss.x;
      const btz = bst ? Number(bst.z || -12) : s.boss.z;
      const dx = btx - px, dz = btz - pz;
      const dist = Math.hypot(dx, dz);
      let bx = btx, bz = btz;
      if (dist > 15) {
        // Project guidance beacon 12.5m along the player→target vector so it is always in view
        const inv = 12.5 / Math.max(0.001, dist);
        bx = px + dx * inv;
        bz = pz + dz * inv;
      }
      const gh2 = inn.ctx.groundHeightAt || (() => 0);
      inn.questBeacon.visible = true;
      inn.questBeacon.position.set(bx, gh2(bx, bz), bz);
      const dia = inn.questBeacon.userData.diamond;
      if (dia) {
        dia.position.y = 2.15 + Math.sin(elapsed * 2.2) * 0.28;
        dia.rotation.y = elapsed * 1.8;
      }
      const ring = inn.questBeacon.userData.ring;
      if (ring) ring.material.opacity = 0.55 + 0.35 * (0.5 + 0.5 * Math.sin(elapsed * 3.0));
      // Contextual interact prompt pill (hidden during modals / photo mode)
      const promptHidden = !!s.activeModal || (s.photoMode.active && s.photoMode.hideHud);
      if (promptHidden || dist > 15 || !bst) {
        inn.interactPromptEl.style.display = 'none';
      } else {
        inn.interactPromptEl.style.display = 'block';
        inn.interactPromptEl.textContent = '[E] ' + String(bst.title || '');
      }
    }
  }

  // #11 Speedway 3D Ghost Replay Recording & Playback
  const mp = s.multiplayer;
  if (s.worldId === 'sunset_speedway' && fs.inVehicle) {
    mp.ghostRecordTimer += safeDt;
    if (mp.ghostRecordTimer >= 0.25 && mp.ghostRecording.length < 240) {
      mp.ghostRecordTimer = 0;
      mp.ghostRecording.push([Number(elapsed.toFixed(2)), Number(px.toFixed(2)), Number(py.toFixed(2)), Number(pz.toFixed(2)), Number((fs.yaw || 0).toFixed(2))]);
    }
  }
  if (mp.ghostPlayback && Array.isArray(mp.ghostPlayback.samples) && mp.ghostPlayback.samples.length >= 2) {
    const smps = mp.ghostPlayback.samples;
    const dur = Math.max(1.0, Number(mp.ghostPlayback.lap_sec || 20.0));
    mp.ghostPlaybackT = (mp.ghostPlaybackT + safeDt) % dur;
    const fIdx = (mp.ghostPlaybackT / dur) * (smps.length - 1);
    const i0 = Math.floor(fIdx), i1 = Math.min(smps.length - 1, i0 + 1);
    const t = fIdx - i0;
    const a = smps[i0], bPt = smps[i1];
    const hasT = a.length >= 4;
    const ax = hasT ? a[1] : a[0], ay = hasT ? a[2] : a[1], az = hasT ? a[3] : a[2];
    const bx = hasT ? bPt[1] : bPt[0], by = hasT ? bPt[2] : bPt[1], bz = hasT ? bPt[3] : bPt[2];
    inn.ghostCar.visible = true;
    inn.ghostCar.position.set(ax + (bx - ax) * t, ay + (by - ay) * t, az + (bz - az) * t);
    inn.ghostCar.rotation.y = Math.atan2(bx - ax, bz - az);
  }
}
"""


def get_active_worldbuilder_gameplay_deployments() -> dict[str, Any]:
    """Fail-open: return whether `worldbuilder_boss_intent_mpc` is active in ArchUpgradeBench."""
    slot_name = "worldbuilder_boss_intent_mpc"
    summary: dict[str, Any] = {}
    try:
        from arch_deployment_loader import get_active_slots_summary
        summary = dict(get_active_slots_summary())
    except Exception:
        manifest = Path("/var/lib/axon-forge/arch_deployments/active_arch_deployments.json")
        try:
            doc = json.loads(manifest.read_text(encoding="utf-8"))
            for k, v in (doc.get("slots") or {}).items():
                if isinstance(v, dict) and isinstance(v.get("active"), dict):
                    summary[k] = {
                        "version": int(v["active"].get("version", 0)),
                        "candidate_name": str(v["active"].get("candidate_name") or ""),
                    }
        except Exception:
            summary = {}
    return {
        "slot": slot_name,
        "active": slot_name in summary,
        "meta": summary.get(slot_name, {}),
        "fail_open": True,
    }


def predict_boss_player_intent_and_pacing(
    recent_actions: list[str],
    boss_hp_frac: float = 0.5,
    *,
    alpha: float = 0.4,
) -> dict[str, Any]:
    """Strictly causal O(1)-state EWMA player-intent & boss/rival MPC pacing (`worldbuilder_boss_intent_mpc`)."""
    aggro = 0.5
    dodge = 0.25
    trace: list[float] = []
    for act in recent_actions:
        tok = str(act or "").strip().lower()
        a_obs = 1.0 if tok in ("attack", "combo", "burst", "heavy") else 0.0
        d_obs = 1.0 if tok in ("dodge", "parry", "roll", "block") else 0.0
        aggro = alpha * a_obs + (1.0 - alpha) * aggro
        dodge = alpha * d_obs + (1.0 - alpha) * dodge
        trace.append(round(aggro, 5))
    hp = max(0.0, min(1.0, float(boss_hp_frac)))
    feint_prob = round(max(0.05, min(0.85, 0.20 + 0.50 * dodge + 0.15 * (1.0 - hp))), 4)
    rival_scale = round(max(0.85, min(1.18, 0.96 + 0.18 * aggro)), 4)
    dep = get_active_worldbuilder_gameplay_deployments()
    return {
        "aggro_ewma": round(aggro, 4),
        "dodge_ewma": round(dodge, 4),
        "causal_aggro_trace": trace,
        "boss_feint_prob": feint_prob,
        "rival_rubberband_scale": rival_scale,
        "slot_active": bool(dep["active"]),
    }


def render_aaa_gameplay_systems_js() -> str:
    """Return the ES module source for `/v1/media/vendor/cereworld_aaa_gameplay_systems.js`."""
    return AAA_GAMEPLAY_SYSTEMS_JS


def run_self_test() -> dict[str, Any]:
    """Verify node --check on the ES module, all 4 backend stores, and safety refusals."""
    js = render_aaa_gameplay_systems_js()
    with tempfile.TemporaryDirectory(prefix="cere_aaa_sys_") as td:
        tmp = Path(td)
        mjs = tmp / "cereworld_aaa_gameplay_systems.mjs"
        mjs.write_text(js, encoding="utf-8")
        cp = subprocess.run(["node", "--check", str(mjs)], capture_output=True, text=True, timeout=15)
        node_ok = cp.returncode == 0

        # 1. Saves round-trip
        s_post = handle_aaa_world_post(
            "neon_harbor", "saves",
            {"player_id": "tester", "slot": "slot_1", "payload": {"pos": [1, 2, 3], "level": 4, "xp": 120, "gold": 500, "skills": ["net_breach"]}},
            base_dir=tmp,
        )
        s_get = handle_aaa_world_get("neon_harbor", "saves", {"player_id": "tester", "slot": "slot_1"}, base_dir=tmp)
        saves_ok = bool(s_post.get("ok") and s_get["saves"]["slot_1"]["level"] == 4 and s_get["saves"]["slot_1"]["gold"] == 500)

        # 2. Ghosts round-trip (5-tuple [t, x, y, z, yaw] + sorted ranking)
        handle_aaa_world_post("sunset_speedway", "ghosts", {"ghost_id": "g1", "player_id": "p1", "lap_sec": 22.5, "samples": [[0.0, 1.0, 0.2, 2.0, 0.5]]}, base_dir=tmp)
        g_post = handle_aaa_world_post("sunset_speedway", "ghosts", {"ghost_id": "g2", "player_id": "p2", "lap_sec": 18.9, "samples": [[0.0, 1.0, 0.2, 2.0, 0.5]]}, base_dir=tmp)
        g_get = handle_aaa_world_get("sunset_speedway", "ghosts", {}, base_dir=tmp)
        ghosts_ok = bool(g_post.get("rank") == 1 and g_get.get("leader") == "p2")

        # 3. Party & Shared Boss Phase 2 transition
        handle_aaa_world_post("aethergate_frontier", "party", {"action": "create", "party_id": "alpha", "player_id": "p1"}, base_dir=tmp)
        handle_aaa_world_post("aethergate_frontier", "party", {"action": "join", "party_id": "alpha", "player_id": "p2"}, base_dir=tmp)
        p_dmg = handle_aaa_world_post("aethergate_frontier", "party", {"action": "boss_damage", "player_id": "p1", "damage": 55.0}, base_dir=tmp)
        party_ok = bool(p_dmg["world_boss"]["phase"] == 2 and len(p_dmg["parties"]["alpha"]["members"]) == 2)

        # 4. Photos JPEG round-trip
        tiny_jpg = base64.b64encode(b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\xff\xd9").decode("ascii")
        ph_post = handle_aaa_world_post("zen_sanctuary", "photos", {"photo_id": "shot1", "image_b64": "data:image/jpeg;base64," + tiny_jpg, "grade": "ghibli_warm"}, base_dir=tmp)
        ph_get = handle_aaa_world_get("zen_sanctuary", "photos", {}, base_dir=tmp)
        photos_ok = bool(ph_post.get("ok") and len(ph_get.get("gallery", [])) == 1 and ph_get["gallery"][0]["url"].endswith("shot1.jpg"))

        # 5. Safety refusals (GPU-1 token, frozen baseline, path traversal)
        refusals_ok = True
        for bad_call in (
            lambda: handle_aaa_world_get("cuda:1", "saves", {"player_id": "p1"}, base_dir=tmp),
            lambda: handle_aaa_world_get("neon_harbor", "saves", {"player_id": "../etc"}, base_dir=tmp),
            lambda: handle_aaa_world_post("neon_harbor", "photos", {"photo_id": "trainbench_baseline.json", "image_b64": tiny_jpg}, base_dir=tmp),
        ):
            try:
                bad_call()
                refusals_ok = False
            except (AaaGameplaySafetyError, StudyLibraryPolicyError):
                pass

    # 6. WorldBuilder ArchEvolve causal intent & deployment check
    dep = get_active_worldbuilder_gameplay_deployments()
    p1 = predict_boss_player_intent_and_pacing(["attack", "attack", "parry", "dodge", "attack"], boss_hp_frac=0.35)
    p2 = predict_boss_player_intent_and_pacing(["attack", "attack", "parry", "dodge", "dodge"], boss_hp_frac=0.35)
    worldbuilder_ok = bool(
        dep["fail_open"] is True
        and isinstance(dep["active"], bool)
        and p1["causal_aggro_trace"][:4] == p2["causal_aggro_trace"][:4]
        and 0.05 <= p1["boss_feint_prob"] <= 0.85
        and 0.85 <= p1["rival_rubberband_scale"] <= 1.18
    )

    all_ok = bool(node_ok and saves_ok and ghosts_ok and party_ok and photos_ok and refusals_ok and worldbuilder_ok)
    return {
        "schema": SCHEMA,
        "self_test_pass": all_ok,
        "WrongAcc": 0 if all_ok else 1,
        "js_bytes": len(js),
        "arch_deployments": dep,
        "checks": {
            "es_module_node_check_ok": node_ok,
            "node_stderr": cp.stderr.strip(),
            "saves_roundtrip_ok": saves_ok,
            "ghosts_ranking_ok": ghosts_ok,
            "party_boss_phase2_ok": party_ok,
            "photos_jpeg_gallery_ok": photos_ok,
            "gpu1_baseline_traversal_refused": refusals_ok,
            "worldbuilder_boss_intent_causal_ok": worldbuilder_ok,
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CereWorld 12-System AAA Gameplay Module")
    ap.add_argument("--self-test", action="store_true", help="Run ES module node --check & backend persistence self-tests")
    args = ap.parse_args(argv)
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
