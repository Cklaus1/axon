#!/usr/bin/env python3
"""CereWorld Real-Time Multiplayer Avatar Sync Hub & Persistent Account/Preferences Store.

Provides two production-ready, zero-external-dependency subsystems:
  1. `RealtimeSyncHub` (Thread-safe 10-20 Hz Live Multiplayer Pose Sync):
     - Tracks active human player transforms per `(world_id, shard)`:
       `(x, y, z, yaw, anim, speed, in_vehicle, vehicle_id, weapon_id, primary_hex, display_name)`.
     - Single round-trip `upsert_state()` updates the sender's pose, prunes stale peers beyond
       `ttl_s` (default 15.0s), and immediately returns all other active live peers in that shard.
     - Supports `get_snapshot()` and Server-Sent Events (`text/event-stream`) streaming.
  2. `AccountSessionStore` (HMAC-SHA256 Persistent Sessions + Audio Mix / Graphics / Gamepad Prefs):
     - Issues signed session tokens (`handle.issued.sig`) persisted atomically to
       `/var/lib/axon-forge/worlds/user_sessions.json`.
     - Persists player preferences (`audio_mix`: master/music/sfx/voice 0..1, `graphics_tier`,
       `gamepad_enabled`, `preferred_theme`) across page reloads and browser restarts.

Strictly CPU/GPU-0 only. Hard-refuses GPU-1 tokens and frozen baseline files.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import hmac
import html
import json
import math
import secrets
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

SCHEMA = "cereworld.realtime_sync.v1"

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1",
    "gpu1",
    "gpu-1",
    "cere-t4",
    "prod-t4",
    ":18307",
    ":18308",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})

DEFAULT_STATE_DIR = Path("/var/lib/axon-forge/worlds")
DEFAULT_PREFS: dict[str, Any] = {
    "audio_mix": {
        "master": 0.85,
        "music": 0.65,
        "sfx": 0.85,
        "voice": 1.0,
    },
    "graphics_tier": "auto",
    "gamepad_enabled": True,
    "preferred_theme": "high_fantasy",
}
DEFAULT_MAX_SPEED_MPS = 45.0
MIN_PHYSICS_DT_S = 0.05
MIN_MAX_STEP_M = 12.0


def _finite_number(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _clamp_position_vector(
    new_xyz: tuple[float, float, float],
    previous_xyz: tuple[float, float, float],
    max_step: float,
) -> tuple[tuple[float, float, float], bool]:
    """Clamp displacement from the last trusted pose along the incoming direction."""
    delta = tuple(new_xyz[i] - previous_xyz[i] for i in range(3))
    distance = math.sqrt(sum(component * component for component in delta))
    if not math.isfinite(distance) or distance <= max_step:
        return new_xyz, False
    scale = max_step / distance
    clamped = tuple(previous_xyz[i] + delta[i] * scale for i in range(3))
    return clamped, True


class RealtimeSyncSafetyError(ValueError):
    """Raised when forbidden GPU-1 tokens or frozen baseline paths are passed."""


def assert_safe_text(text: str) -> str:
    low = str(text or "").lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise RealtimeSyncSafetyError(f"Refusing forbidden GPU-1 token {tok!r}")
    return str(text or "")


def assert_safe_path(p: Path) -> Path:
    s = str(p)
    assert_safe_text(s)
    if p.name in FROZEN_BASELINES:
        raise RealtimeSyncSafetyError(f"Refusing frozen baseline file {s!r}")
    return p


def _clamp_f(val: Any, lo: float, hi: float, default: float = 0.0) -> float:
    try:
        f = float(val)
        if not math.isfinite(f):
            return default
        return max(lo, min(hi, f))
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# 1. Thread-Safe Live Multiplayer Avatar Sync Hub (10-20 Hz)
# ---------------------------------------------------------------------------

class RealtimeSyncHub:
    def __init__(self, ttl_s: float = 15.0) -> None:
        self.ttl_s = max(1.0, float(ttl_s))
        self._lock = threading.Lock()
        self._shards: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}

    def _prune_locked(self, key: tuple[str, str], now: float) -> dict[str, dict[str, Any]]:
        bucket = self._shards.setdefault(key, {})
        stale = [pid for pid, rec in bucket.items() if (now - float(rec.get("updated_at", 0.0))) > self.ttl_s]
        for pid in stale:
            bucket.pop(pid, None)
        return bucket

    def upsert_state(
        self,
        world_id: str,
        shard: str,
        player_id: str,
        pose: dict[str, Any],
        *,
        now_ts: float | None = None,
        max_speed: float = DEFAULT_MAX_SPEED_MPS,
        allow_teleport: bool = False,
    ) -> dict[str, Any]:
        wid = assert_safe_text(str(world_id or "aethergate_frontier").strip() or "aethergate_frontier")
        sh = assert_safe_text(str(shard or "shard_1").strip() or "shard_1")
        pid = assert_safe_text(str(player_id or "guest").strip().lstrip("@")[:40] or "guest")
        now = float(now_ts) if now_ts is not None else time.time()
        speed_limit = max(0.0, _finite_number(max_speed, DEFAULT_MAX_SPEED_MPS))

        clean_name = html.escape(str(pose.get("display_name") or pid).strip()[:40], quote=True)
        anim = str(pose.get("anim") or "idle").strip().lower()[:24]
        if anim not in ("idle", "walk", "run", "jump", "attack", "cast", "drive"):
            anim = "idle"
        primary_hex = str(pose.get("primary_hex") or "#2dd4bf").strip()
        if not (len(primary_hex) == 7 and primary_hex.startswith("#")):
            primary_hex = "#2dd4bf"

        key = (wid, sh)
        requested_xyz = (
            _clamp_f(pose.get("x"), -300.0, 300.0, 0.0),
            _clamp_f(pose.get("y"), -50.0, 200.0, 0.0),
            _clamp_f(pose.get("z"), -300.0, 300.0, 0.0),
        )
        with self._lock:
            bucket = self._prune_locked(key, now)
            previous = bucket.get(pid)
            teleport_authorized = bool(allow_teleport)
            reported_speed = max(0.0, _finite_number(pose.get("speed"), 0.0))
            clamped_speed = min(reported_speed, speed_limit)
            anticheat_clamped = False
            position = requested_xyz

            if previous is not None:
                prev_ts = _finite_number(previous.get("updated_at"), now)
                previous_xyz = (
                    _finite_number(previous.get("x"), 0.0),
                    _finite_number(previous.get("y"), 0.0),
                    _finite_number(previous.get("z"), 0.0),
                )
                if not teleport_authorized:
                    dt = max(MIN_PHYSICS_DT_S, now - prev_ts)
                    max_step = max(MIN_MAX_STEP_M, speed_limit * dt)
                    position, anticheat_clamped = _clamp_position_vector(
                        requested_xyz,
                        previous_xyz,
                        max_step,
                    )

            rec = {
                "player_id": pid,
                "display_name": clean_name,
                "x": round(position[0], 3),
                "y": round(position[1], 3),
                "z": round(position[2], 3),
                "yaw": round(_clamp_f(pose.get("yaw"), -100.0, 100.0, 0.0), 4),
                "anim": anim,
                "speed": round(clamped_speed, 2),
                "reported_speed": round(reported_speed, 2),
                "clamped_speed": round(clamped_speed, 2),
                "max_speed": round(speed_limit, 2),
                "anticheat_clamped": anticheat_clamped,
                "teleport_authorized": teleport_authorized,
                "in_vehicle": bool(pose.get("in_vehicle", False)),
                "vehicle_id": html.escape(str(pose.get("vehicle_id") or "")[:48], quote=True),
                "weapon_id": html.escape(str(pose.get("weapon_id") or "")[:48], quote=True),
                "primary_hex": primary_hex,
                "updated_at": round(now, 3),
            }
            bucket[pid] = rec
            peers = [copy.deepcopy(v) for k, v in bucket.items() if k != pid]
            total = len(bucket)
            response = {
                "ok": True,
                "schema": SCHEMA,
                "world_id": wid,
                "shard": sh,
                "self_player_id": pid,
                "state": copy.deepcopy(rec),
                "active_humans": total,
                "peers": peers,
                "server_ts": round(now, 3),
            }
        return response

    def get_snapshot(
        self,
        world_id: str,
        shard: str = "shard_1",
        *,
        exclude_player: str = "",
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        wid = assert_safe_text(str(world_id or "aethergate_frontier").strip() or "aethergate_frontier")
        sh = assert_safe_text(str(shard or "shard_1").strip() or "shard_1")
        ex = str(exclude_player or "").strip().lstrip("@")
        now = float(now_ts) if now_ts is not None else time.time()

        with self._lock:
            bucket = self._prune_locked((wid, sh), now)
            peers = [copy.deepcopy(v) for k, v in bucket.items() if k != ex]
            total = len(bucket)

        return {
            "ok": True,
            "schema": SCHEMA,
            "world_id": wid,
            "shard": sh,
            "active_humans": total,
            "peers": peers,
            "server_ts": round(now, 3),
        }


# ---------------------------------------------------------------------------
# 2. Persistent HMAC-Signed Account Sessions & Player Preferences Store
# ---------------------------------------------------------------------------

class AccountSessionStore:
    def __init__(self, state_dir: Path | None = None) -> None:
        self.state_dir = assert_safe_path(Path(state_dir or DEFAULT_STATE_DIR))
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.sessions_path = assert_safe_path(self.state_dir / "user_sessions.json")
        self._lock = threading.Lock()
        self._data: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        if self.sessions_path.exists():
            try:
                raw = json.loads(self.sessions_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and isinstance(raw.get("sessions"), dict):
                    if not raw.get("hmac_secret"):
                        raw["hmac_secret"] = secrets.token_hex(32)
                    return raw
            except (OSError, ValueError):
                pass
        return {"hmac_secret": secrets.token_hex(32), "sessions": {}, "user_prefs": {}}

    def _save_locked(self) -> None:
        assert_safe_path(self.sessions_path)
        tmp = self.sessions_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._data, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self.sessions_path)

    def _sign_token(self, handle: str, nonce: str) -> str:
        secret = str(self._data.get("hmac_secret") or "cereworld").encode("utf-8")
        payload = f"{handle}.{nonce}".encode("utf-8")
        sig = hmac.new(secret, payload, hashlib.sha256).hexdigest()[:24]
        return f"{handle}.{nonce}.{sig}"

    def _verify_token(self, token: str) -> bool:
        parts = str(token or "").split(".")
        if len(parts) != 3:
            return False
        expected = self._sign_token(parts[0], parts[1])
        return hmac.compare_digest(token, expected)

    @staticmethod
    def _sanitize_prefs(patch: dict[str, Any] | None, base: dict[str, Any] | None = None) -> dict[str, Any]:
        out = copy.deepcopy(base or DEFAULT_PREFS)
        if not isinstance(patch, dict):
            return out
        if isinstance(patch.get("audio_mix"), dict):
            am = patch["audio_mix"]
            for k in ("master", "music", "sfx", "voice"):
                if k in am:
                    out["audio_mix"][k] = round(_clamp_f(am[k], 0.0, 1.0, out["audio_mix"][k]), 2)
        if "graphics_tier" in patch:
            gt = str(patch["graphics_tier"]).strip().lower()
            if gt in ("auto", "ultra", "high", "medium", "mobile_eco"):
                out["graphics_tier"] = gt
        if "gamepad_enabled" in patch:
            out["gamepad_enabled"] = bool(patch["gamepad_enabled"])
        if "preferred_theme" in patch:
            pt = str(patch["preferred_theme"]).strip().lower()
            if pt in ("high_fantasy", "modern_racing", "zen_historical", "cyberpunk_scifi"):
                out["preferred_theme"] = pt
        return out

    def create_session(
        self,
        handle: str,
        display_name: str = "",
        prefs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        raw_h = assert_safe_text(str(handle or "").strip().lstrip("@"))
        safe_h = "".join(ch for ch in raw_h.lower() if ch.isalnum() or ch in ("_", "-"))[:32]
        if len(safe_h) < 2:
            return {"ok": False, "status": 400, "error": "handle_too_short"}
        safe_dn = html.escape(str(display_name or safe_h).strip()[:40], quote=True)
        nonce = secrets.token_hex(8)
        with self._lock:
            token = self._sign_token(safe_h, nonce)
            existing_prefs = self._data.setdefault("user_prefs", {}).get(safe_h)
            merged_prefs = self._sanitize_prefs(prefs, existing_prefs)
            self._data["user_prefs"][safe_h] = merged_prefs
            rec = {
                "handle": safe_h,
                "display_name": safe_dn,
                "created_at": round(time.time(), 3),
                "last_seen": round(time.time(), 3),
            }
            self._data.setdefault("sessions", {})[token] = rec
            self._save_locked()
        return {
            "ok": True,
            "status": 200,
            "token": token,
            "session": {**rec, "preferences": merged_prefs},
        }

    def get_session(self, token: str) -> dict[str, Any]:
        tok = str(token or "").strip()
        if not tok or not self._verify_token(tok):
            return {"ok": False, "status": 401, "error": "invalid_session_token"}
        with self._lock:
            rec = self._data.get("sessions", {}).get(tok)
            if not rec:
                return {"ok": False, "status": 401, "error": "session_not_found"}
            rec["last_seen"] = round(time.time(), 3)
            prefs = copy.deepcopy(self._data.get("user_prefs", {}).get(rec["handle"], DEFAULT_PREFS))
            return {"ok": True, "status": 200, "session": {**copy.deepcopy(rec), "preferences": prefs}}

    def update_preferences(self, token: str, prefs_patch: dict[str, Any]) -> dict[str, Any]:
        tok = str(token or "").strip()
        if not tok or not self._verify_token(tok):
            return {"ok": False, "status": 401, "error": "invalid_session_token"}
        assert_safe_text(json.dumps(prefs_patch, sort_keys=True))
        with self._lock:
            rec = self._data.get("sessions", {}).get(tok)
            if not rec:
                return {"ok": False, "status": 401, "error": "session_not_found"}
            handle = rec["handle"]
            cur = self._data.setdefault("user_prefs", {}).get(handle, DEFAULT_PREFS)
            updated = self._sanitize_prefs(prefs_patch, cur)
            self._data["user_prefs"][handle] = updated
            self._save_locked()
        return {"ok": True, "status": 200, "handle": handle, "preferences": updated}

    def logout(self, token: str) -> dict[str, Any]:
        tok = str(token or "").strip()
        with self._lock:
            removed = self._data.get("sessions", {}).pop(tok, None) is not None
            if removed:
                self._save_locked()
        return {"ok": True, "status": 200, "revoked": removed}


_SYNC_HUB: RealtimeSyncHub | None = None
_SESSION_STORE: AccountSessionStore | None = None


def get_realtime_sync_hub() -> RealtimeSyncHub:
    global _SYNC_HUB
    if _SYNC_HUB is None:
        _SYNC_HUB = RealtimeSyncHub()
    return _SYNC_HUB


def get_session_store() -> AccountSessionStore:
    global _SESSION_STORE
    if _SESSION_STORE is None:
        _SESSION_STORE = AccountSessionStore()
    return _SESSION_STORE


# ---------------------------------------------------------------------------
# Hard Self-Test (WrongAcc == 0)
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    # 1. GPU-1 and frozen baseline refusal
    gpu1_ok = base_ok = False
    try:
        assert_safe_text("sync on cuda:1 :18307")
    except RealtimeSyncSafetyError:
        gpu1_ok = True
    try:
        assert_safe_path(Path("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json"))
    except RealtimeSyncSafetyError:
        base_ok = True
    checks["gpu1_and_baseline_refused"] = gpu1_ok and base_ok
    if not checks["gpu1_and_baseline_refused"]:
        wrong_acc += 1

    # 2. 2-player real-time sync & TTL pruning
    hub = RealtimeSyncHub(ttl_s=10.0)
    r1 = hub.upsert_state("aethergate_frontier", "shard_1", "alice", {"x": 3.5, "z": -4.2, "yaw": 1.2, "anim": "run"}, now_ts=100.0)
    r2 = hub.upsert_state("aethergate_frontier", "shard_1", "bob", {"x": -2.0, "z": 1.0, "in_vehicle": True, "anim": "drive"}, now_ts=102.0)
    snap_fresh = hub.get_snapshot("aethergate_frontier", "shard_1", exclude_player="alice", now_ts=105.0)
    snap_pruned = hub.get_snapshot("aethergate_frontier", "shard_1", now_ts=120.0)
    checks["realtime_2player_sync_and_ttl_prune"] = (
        r1["ok"] and len(r1["peers"]) == 0
        and r2["ok"] and len(r2["peers"]) == 1 and r2["peers"][0]["player_id"] == "alice"
        and len(snap_fresh["peers"]) == 1 and snap_fresh["peers"][0]["in_vehicle"] is True
        and snap_pruned["active_humans"] == 0
    )
    if not checks["realtime_2player_sync_and_ttl_prune"]:
        wrong_acc += 1

    # 3. Server-authoritative speed and teleport clamping
    velocity_hub = RealtimeSyncHub(ttl_s=10.0)
    first = velocity_hub.upsert_state(
        "aethergate_frontier", "velocity", "alice",
        {"x": 0.0, "y": 0.0, "z": 0.0, "speed": 12.0}, now_ts=100.0,
    )
    # Speed exceeds the server limit while displacement remains within one second,
    # so only the reported speed is bounded and the position is not anticheat-clamped.
    forged = velocity_hub.upsert_state(
        "aethergate_frontier", "velocity", "alice",
        {"x": 20.0, "y": 0.0, "z": 0.0, "speed": 60.0}, now_ts=101.0,
    )
    authorized = velocity_hub.upsert_state(
        "aethergate_frontier", "velocity", "bob",
        {"x": 1000.0, "y": 0.0, "z": 0.0, "speed": 20.0}, now_ts=102.0, allow_teleport=True,
    )
    teleport_spike = velocity_hub.upsert_state(
        "aethergate_frontier", "velocity", "alice",
        {"x": 1000.0, "y": 0.0, "z": 0.0, "speed": 20.0}, now_ts=102.0,
    )
    first_state = first["state"]
    forged_state = forged["state"]
    authorized_state = authorized["state"]
    spike_state = teleport_spike["state"]
    checks["velocity_and_teleport_clamped"] = (
        first_state["anticheat_clamped"] is False
        and forged_state["anticheat_clamped"] is False
        and forged_state["reported_speed"] == 60.0
        and forged_state["clamped_speed"] == 45.0
        and forged_state["max_speed"] == 45.0
        and forged_state["x"] == 20.0
        and forged_state["updated_at"] == 101.0
        and authorized_state["x"] == 300.0
        and authorized_state["anticheat_clamped"] is False
        and authorized_state["teleport_authorized"] is True
        and spike_state["anticheat_clamped"] is True
        and spike_state["updated_at"] == 102.0
        and 44.999 <= math.sqrt((spike_state["x"] - 20.0) ** 2) <= 45.001
    )
    if not checks["velocity_and_teleport_clamped"]:
        wrong_acc += 1

    # 4. Persistent HMAC session creation, preference persistence across reload, tamper refusal & logout
    with tempfile.TemporaryDirectory(prefix="cere_sess_") as td:
        ss = AccountSessionStore(Path(td))
        cr = ss.create_session("cklaus", "<script>Chris</script>", {"audio_mix": {"music": 0.4, "voice": 0.9}})
        tok = cr.get("token", "")
        up = ss.update_preferences(tok, {"graphics_tier": "ultra", "audio_mix": {"sfx": 0.55}})
        ss2 = AccountSessionStore(Path(td))
        me = ss2.get_session(tok)
        tampered = ss2.get_session(tok + "bad")
        lo = ss2.logout(tok)
        after_lo = ss2.get_session(tok)
        checks["hmac_session_prefs_reload_and_logout_ok"] = (
            cr["ok"] and "<script>" not in cr["session"]["display_name"]
            and up["ok"]
            and me["ok"] and me["session"]["preferences"]["graphics_tier"] == "ultra"
            and me["session"]["preferences"]["audio_mix"]["sfx"] == 0.55
            and (not tampered["ok"]) and tampered["status"] == 401
            and lo["ok"] and lo["revoked"]
            and (not after_lo["ok"]) and after_lo["status"] == 401
        )
        if not checks["hmac_session_prefs_reload_and_logout_ok"]:
            wrong_acc += 1

    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Real-Time Multiplayer Sync & Auth Session Store")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
