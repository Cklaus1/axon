#!/usr/bin/env python3
"""OmniSurface Silent Session / Flight Recorder — zero-dependency session & visual state telemetry.

Captures structured OmniSurface desktop/mobile state (active skin, viewport, Tailscale node,
virtual desktop, open windows & coordinates, open drawers, recent action trail, errors) plus
optional JPEG/PNG visual snapshots stored under /var/lib/axon-forge/media/ (served via
/v1/media/files/<filename>) with automatic pruning and deep secret redaction.

Strictly CPU/GPU-0 only. Hard-refuses GPU-1 tokens and frozen baseline files.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "axon.omniworld.omnisurface_flight_recorder/1"
FORBIDDEN_GPU1 = ("cuda:1", "cere-t4", "prod-t4", ":18307", ":18308")
FROZEN_BASELINES = frozenset({
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
})
SENSITIVE_KEYS = frozenset({
    "password", "pin", "token", "secret", "cookie", "authorization",
    "id_number", "mrz", "unlock_pin", "unlockpininput", "audio_b64", "image_b64",
})
MAX_SNAP_BYTES = 700_000
RETENTION_SECONDS = 7 * 86400  # Keep 7 days with no snapshot count limit
MAX_ACTIONS = 40
MAX_STR_LEN = 2000

DEFAULT_JSONL_PATH = Path("/var/lib/axon-forge/telemetry/omnisurface_sessions.jsonl")
DEFAULT_MEDIA_DIR = Path("/var/lib/axon-forge/media")


class FlightRecorderSafetyError(ValueError):
    """Raised when a forbidden GPU-1 token or frozen baseline path is detected."""


def assert_safe_text(text: str) -> str:
    low = str(text or "").lower()
    for tok in FORBIDDEN_GPU1:
        if tok in low:
            raise FlightRecorderSafetyError(f"Refusing forbidden GPU-1 token: {tok!r}")
    return str(text or "")


def assert_safe_path(p: Path) -> Path:
    assert_safe_text(str(p))
    if p.name in FROZEN_BASELINES:
        raise FlightRecorderSafetyError(f"Refusing frozen baseline: {p.name}")
    return p


def _deep_redact(obj: Any, depth: int = 0) -> Any:
    if depth > 8:
        return "[truncated]"
    if isinstance(obj, dict):
        return {
            str(k)[:120]: (
                "[REDACTED]"
                if str(k).lower() in SENSITIVE_KEYS
                else _deep_redact(v, depth + 1)
            )
            for k, v in list(obj.items())[:80]
        }
    if isinstance(obj, list):
        return [_deep_redact(x, depth + 1) for x in obj[:MAX_ACTIONS]]
    if isinstance(obj, str) and len(obj) > MAX_STR_LEN:
        return obj[:MAX_STR_LEN]
    return obj


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class OmniSurfaceFlightRecorder:
    def __init__(
        self,
        jsonl_path: Path = DEFAULT_JSONL_PATH,
        media_dir: Path = DEFAULT_MEDIA_DIR,
        retention_seconds: int = RETENTION_SECONDS,
    ) -> None:
        self.jsonl_path = assert_safe_path(Path(jsonl_path))
        self.media_dir = assert_safe_path(Path(media_dir))
        self.retention_seconds = max(60, int(retention_seconds))
        self._lock = threading.RLock()

    def _prune_snapshots(self) -> None:
        if not self.media_dir.exists():
            return
        cutoff = time.time() - self.retention_seconds
        for p in self.media_dir.glob("os_snap_*"):
            try:
                if p.stat().st_mtime < cutoff:
                    p.unlink()
            except OSError:
                pass

    def _save_snapshot(self, image_data_url: str) -> str:
        if not image_data_url or not isinstance(image_data_url, str):
            return ""
        m = re.match(r"^data:image/(jpeg|jpg|png|webp);base64,([A-Za-z0-9+/=\s]+)$", image_data_url.strip())
        if not m:
            return ""
        ext = "jpg" if m.group(1) in ("jpeg", "jpg") else m.group(1)
        try:
            raw = base64.b64decode(m.group(2), validate=True)
        except Exception:
            return ""
        if not (0 < len(raw) <= MAX_SNAP_BYTES):
            return ""
        self.media_dir.mkdir(parents=True, exist_ok=True)
        fname = f"os_snap_{int(time.time() * 1000)}_{os.urandom(4).hex()}.{ext}"
        fpath = assert_safe_path(self.media_dir / fname)
        fpath.write_bytes(raw)
        self._prune_snapshots()
        return f"/v1/media/files/{fname}"

    def record_snapshot(
        self,
        session_id: str,
        state: dict[str, Any] | None = None,
        recent_actions: list[dict[str, Any]] | None = None,
        image_data_url: str = "",
        trigger: str = "auto",
        client_ip: str = "",
    ) -> dict[str, Any]:
        sid = assert_safe_text(str(session_id or "").strip()[:120])
        if not sid:
            raise ValueError("session_id must be a non-empty string")
        trig = assert_safe_text(str(trigger or "auto").strip()[:48]) or "auto"
        redacted_state = _deep_redact(state if isinstance(state, dict) else {})
        redacted_actions = _deep_redact(recent_actions[-MAX_ACTIONS:] if isinstance(recent_actions, list) else [])
        ts = _now_iso()
        with self._lock:
            snap_url = self._save_snapshot(image_data_url)
            wins = redacted_state.get("windows") if isinstance(redacted_state.get("windows"), list) else []
            rec = {
                "schema": SCHEMA,
                "ts_iso": ts,
                "session_id": sid,
                "trigger": trig,
                "client_ip": str(client_ip or "")[:64],
                "snapshot_url": snap_url,
                "state": redacted_state,
                "recent_actions": redacted_actions,
                "window_count": len(wins),
                "action_count": len(redacted_actions),
            }
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.jsonl_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return {
            "ok": True,
            "session_id": sid,
            "ts_iso": ts,
            "trigger": trig,
            "snapshot_url": snap_url,
            "window_count": rec["window_count"],
            "action_count": rec["action_count"],
        }

    def get_latest(self, session_id: str | None = None, limit: int = 30) -> dict[str, Any]:
        lim = max(1, min(100, int(limit or 30)))
        if not self.jsonl_path.exists():
            return {
                "ok": True,
                "session_id": session_id,
                "latest": None,
                "recent_snapshots": [],
                "latest_snapshot_url": "",
            }
        with self._lock:
            lines = self.jsonl_path.read_text(encoding="utf-8").splitlines()
        records: list[dict[str, Any]] = []
        latest_visual = ""
        for line in reversed(lines):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if session_id and r.get("session_id") != session_id:
                continue
            if not latest_visual and r.get("snapshot_url"):
                latest_visual = str(r["snapshot_url"])
            records.append(r)
            if len(records) >= lim:
                break
        latest = records[0] if records else None
        return {
            "ok": True,
            "session_id": (latest.get("session_id") if latest else session_id),
            "latest": latest,
            "recent_snapshots": records,
            "latest_snapshot_url": latest_visual,
        }

    def list_sessions(self, limit: int = 15) -> dict[str, Any]:
        lim = max(1, min(50, int(limit or 15)))
        if not self.jsonl_path.exists():
            return {"ok": True, "sessions": []}
        with self._lock:
            lines = self.jsonl_path.read_text(encoding="utf-8").splitlines()
        sessions: dict[str, dict[str, Any]] = {}
        for line in lines:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            sid = str(r.get("session_id") or "")
            if not sid:
                continue
            s = sessions.setdefault(sid, {
                "session_id": sid,
                "snapshot_count": 0,
                "latest_ts": "",
                "latest_skin": "",
                "latest_node": "",
                "latest_snapshot_url": "",
                "error_count": 0,
            })
            s["snapshot_count"] += 1
            st = r.get("state") if isinstance(r.get("state"), dict) else {}
            s["error_count"] = max(s["error_count"], int(st.get("console_errors") or 0))
            ts = str(r.get("ts_iso") or "")
            if ts >= s["latest_ts"]:
                s["latest_ts"] = ts
                s["latest_skin"] = str(st.get("skin") or "")
                s["latest_node"] = str(st.get("active_node") or "")
                if r.get("snapshot_url"):
                    s["latest_snapshot_url"] = str(r["snapshot_url"])
        ordered = sorted(sessions.values(), key=lambda x: x["latest_ts"], reverse=True)
        return {"ok": True, "sessions": ordered[:lim]}


_recorder: OmniSurfaceFlightRecorder | None = None
_recorder_lock = threading.Lock()


def get_omnisurface_flight_recorder() -> OmniSurfaceFlightRecorder:
    global _recorder
    with _recorder_lock:
        if _recorder is None:
            _recorder = OmniSurfaceFlightRecorder()
        return _recorder


def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    # 1. GPU-1 and frozen baseline hard refusal
    g1_ok = base_ok = False
    try:
        assert_safe_text("http://127.0.0.1:18307/cere-t4")
    except FlightRecorderSafetyError:
        g1_ok = True
    try:
        assert_safe_path(Path("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json"))
    except FlightRecorderSafetyError:
        base_ok = True
    checks["gpu1_and_baseline_refused"] = g1_ok and base_ok
    if not checks["gpu1_and_baseline_refused"]:
        wrong_acc += 1

    # 2. Isolated temp-dir round-trip: redaction, 7-day unlimited snapshot save/TTL prune, get_latest, list_sessions
    with tempfile.TemporaryDirectory() as td:
        rec = OmniSurfaceFlightRecorder(
            jsonl_path=Path(td) / "sessions.jsonl",
            media_dir=Path(td) / "media",
            retention_seconds=RETENTION_SECONDS,
        )
        # Plant an 8-day-old file to verify 7-day TTL expires it while keeping all recent files unlimited
        old_snap = Path(td) / "media" / "os_snap_1000_expired.jpg"
        old_snap.parent.mkdir(parents=True, exist_ok=True)
        old_snap.write_bytes(b"old")
        old_mtime = time.time() - (8 * 86400)
        os.utime(old_snap, (old_mtime, old_mtime))

        png_data = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64).decode()
        r1 = rec.record_snapshot(
            "sess_1",
            state={
                "skin": "desktop",
                "active_node": "gpumaster",
                "windows": [{"kind": "files", "title": "Files Explorer"}],
                "password": "secret-value",
                "nested": {"pin": "9999", "safe": "ok"},
            },
            recent_actions=[{"kind": "click", "target": "Files", "token": "tok_xyz"}],
            image_data_url=png_data,
            trigger="boot",
        )
        r2 = rec.record_snapshot("sess_1", state={"skin": "desktop", "windows": []}, image_data_url=png_data, trigger="action")
        r3 = rec.record_snapshot("sess_1", state={"skin": "desktop", "windows": []}, image_data_url=png_data, trigger="action")
        bad_snap = rec._save_snapshot("data:image/png;base64,!!!not-b64!!!")
        lat = rec.get_latest(session_id="sess_1", limit=10)
        sess = rec.list_sessions(limit=5)
        media_files = list((Path(td) / "media").glob("os_snap_*"))

        first_rec = lat["recent_snapshots"][-1]
        checks["redaction_ok"] = (
            first_rec["state"].get("password") == "[REDACTED]"
            and first_rec["state"]["nested"].get("pin") == "[REDACTED]"
            and first_rec["state"]["nested"].get("safe") == "ok"
            and first_rec["recent_actions"][0].get("token") == "[REDACTED]"
        )
        checks["snapshot_save_7day_ttl_and_no_count_cap"] = (
            r1["snapshot_url"].startswith("/v1/media/files/os_snap_")
            and r3["snapshot_url"].startswith("/v1/media/files/os_snap_")
            and not old_snap.exists()
            and len(media_files) == 3
            and bad_snap == ""
        )
        checks["latest_and_sessions_ok"] = (
            lat["ok"] is True
            and lat["latest_snapshot_url"] == r3["snapshot_url"]
            and len(lat["recent_snapshots"]) == 3
            and len(sess["sessions"]) == 1
            and sess["sessions"][0]["snapshot_count"] == 3
        )
        for k in ("redaction_ok", "snapshot_save_7day_ttl_and_no_count_cap", "latest_and_sessions_ok"):
            if not checks[k]:
                wrong_acc += 1

    return {"schema": SCHEMA, "self_test_pass": wrong_acc == 0, "WrongAcc": wrong_acc, "checks": checks}


def main() -> int:
    ap = argparse.ArgumentParser(description="OmniSurface Silent Session / Flight Recorder")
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
