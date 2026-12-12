#!/usr/bin/env python3
"""OmniSurface OS Depth Subsystems (1-5): Remote Input/WebRTC, Multi-Monitor Displays,
Hardware/Power/Privacy Control Plane, OS Security Boundary (Lock PIN, Encrypted Keyring,
App Permission Portals), and SQLite FTS5 Fast Full-Text File Search.

Strictly CPU/GPU-0 only. Hard-refuses GPU-1 tokens, destructive commands, and frozen baselines.
"""

from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import hmac
import html
import json
import os
import platform
import secrets
import shutil
import sqlite3
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

SCHEMA = "axon.omniworld.omnisurface_os_depth/1"
DEFAULT_STATE_DIR = Path("/var/lib/axon-forge/omnisurface")

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", "prod-t4", ":18307", ":18308",
)
FORBIDDEN_DESTRUCTIVE: tuple[str, ...] = (
    "rm -rf /", "mkfs", "dd if=", "shutdown", "poweroff", "reboot",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})
SENSITIVE_FILES: frozenset[str] = frozenset({
    ".env", "oob_tokens.json", "id_rsa", "id_ed25519", "fleet_nodes.json", "os_depth_state.json",
})

ALLOWED_POWER_PROFILES: frozenset[str] = frozenset({"performance", "balanced", "power-saver"})
ALLOWED_PERM_DECISIONS: frozenset[str] = frozenset({"allow", "deny", "ask"})
ALLOWED_ARRANGEMENTS: frozenset[str] = frozenset({"horizontal", "vertical", "mirror"})


class OSDepthPolicyError(PermissionError):
    """Raised on any GPU-1, frozen-baseline, or destructive policy violation."""


def assert_safe_text(text: str, ctx: str = "input") -> str:
    low = str(text or "").lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise OSDepthPolicyError(f"Denied forbidden GPU-1 token {tok!r} in {ctx}")
    for bad in FORBIDDEN_DESTRUCTIVE:
        if bad in low:
            raise OSDepthPolicyError(f"Denied destructive token {bad!r} in {ctx}")
    return str(text or "")


def assert_safe_path(p: Path) -> Path:
    s = str(p)
    assert_safe_text(s, "path")
    if p.name in FROZEN_BASELINES:
        raise OSDepthPolicyError(f"Denied frozen baseline {s!r}")
    return p


def _mime_viewer_for(ext: str) -> str:
    e = ext.lower()
    if e in (".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg"):
        return "image_viewer"
    if e in (".mp4", ".webm", ".wav", ".mp3", ".ogg"):
        return "media_viewer"
    if e == ".pdf":
        return "doc_viewer"
    if e in (".py", ".rs", ".js", ".ts", ".json", ".md", ".toml", ".yaml", ".yml", ".html", ".css", ".sh"):
        return "code_viewer"
    return "text_viewer"


def _xor_keystream(data: bytes, key: bytes, nonce: bytes) -> bytes:
    """Deterministic SHA-256 CTR stream transform (stdlib only)."""
    out = bytearray(len(data))
    pos = 0
    ctr = 0
    while pos < len(data):
        blk = hashlib.sha256(key + nonce + ctr.to_bytes(4, "big")).digest()
        n = min(len(blk), len(data) - pos)
        for i in range(n):
            out[pos + i] = data[pos + i] ^ blk[i]
        pos += n
        ctr += 1
    return bytes(out)


def _encrypt_secret(plaintext: str, passphrase: str) -> dict[str, str]:
    salt = secrets.token_bytes(16)
    nonce = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", passphrase.encode("utf-8"), salt, 120_000, dklen=64)
    enc_key, mac_key = dk[:32], dk[32:]
    ct = _xor_keystream(plaintext.encode("utf-8"), enc_key, nonce)
    tag = hmac.new(mac_key, salt + nonce + ct, hashlib.sha256).digest()
    return {
        "salt": base64.b64encode(salt).decode("ascii"),
        "nonce": base64.b64encode(nonce).decode("ascii"),
        "ct": base64.b64encode(ct).decode("ascii"),
        "tag": base64.b64encode(tag).decode("ascii"),
    }


def _decrypt_secret(blob: dict[str, str], passphrase: str) -> str:
    salt = base64.b64decode(blob["salt"])
    nonce = base64.b64decode(blob["nonce"])
    ct = base64.b64decode(blob["ct"])
    tag = base64.b64decode(blob["tag"])
    dk = hashlib.pbkdf2_hmac("sha256", passphrase.encode("utf-8"), salt, 120_000, dklen=64)
    enc_key, mac_key = dk[:32], dk[32:]
    exp_tag = hmac.new(mac_key, salt + nonce + ct, hashlib.sha256).digest()
    if not hmac.compare_digest(tag, exp_tag):
        raise PermissionError("Invalid keyring passphrase or tampered entry")
    return _xor_keystream(ct, enc_key, nonce).decode("utf-8")


class OmniSurfaceOSDepth:
    def __init__(self, state_dir: Path | None = None) -> None:
        self.state_dir = assert_safe_path(Path(state_dir or DEFAULT_STATE_DIR))
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = assert_safe_path(self.state_dir / "os_depth_state.json")
        self._lock = threading.RLock()
        self._signals: dict[str, list[dict[str, Any]]] = {}
        self._input_log: list[dict[str, Any]] = []
        self._data = self._load()

    def _default_state(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "display": {
                "scale": 1.0,
                "night_light_enabled": False,
                "night_light_kelvin": 4200,
                "arrangement": "horizontal",
            },
            "hardware": {
                "power_profile": "balanced",
                "cam_enabled": True,
                "mic_enabled": True,
            },
            "security": {
                "locked": False,
                "pin_salt": "",
                "pin_hash": "",
                "keyring": {},
                "permissions": {
                    "app_files": {"files": "allow", "clipboard": "allow"},
                    "app_terminal": {"terminal": "allow", "files": "ask"},
                    "app_remote": {"remote_input": "ask", "camera": "deny", "microphone": "ask"},
                    "app_melete": {"microphone": "allow", "camera": "ask", "files": "ask"},
                },
            },
        }

    def _load(self) -> dict[str, Any]:
        if self.state_path.exists():
            try:
                raw = json.loads(self.state_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    base = self._default_state()
                    for k in ("display", "hardware", "security"):
                        if isinstance(raw.get(k), dict):
                            base[k].update(raw[k])
                    return base
            except (OSError, ValueError):
                pass
        st = self._default_state()
        self._data = st
        self._save_locked()
        return st

    def _save_locked(self) -> None:
        assert_safe_path(self.state_path)
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._data, indent=2, sort_keys=True), encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        tmp.replace(self.state_path)

    # ─── 1. Remote Input Injection & WebRTC Signaling ────────────────────────
    def handle_remote_input(
        self,
        event_type: str,
        x: int = 0,
        y: int = 0,
        button: str = "left",
        text: str = "",
        key: str = "",
    ) -> dict[str, Any]:
        et = assert_safe_text(str(event_type or "").strip().lower(), "event_type")
        if et not in ("move", "click", "scroll", "type", "key"):
            raise ValueError(f"Unsupported remote input event_type {et!r}")
        safe_txt = assert_safe_text(str(text or "")[:256], "remote_text")
        safe_key = assert_safe_text(str(key or "")[:32], "remote_key")
        ix = max(0, min(7680, int(x)))
        iy = max(0, min(4320, int(y)))
        btn = str(button or "left").lower()
        if btn not in ("left", "right", "middle"):
            btn = "left"

        backend = "virtual_input_sink"
        if platform.system().lower() == "linux" and os.environ.get("DISPLAY") and shutil.which("xdotool"):
            btn_code = {"left": "1", "middle": "2", "right": "3"}[btn]
            try:
                if et == "move":
                    subprocess.run(["xdotool", "mousemove", str(ix), str(iy)], capture_output=True, check=False, timeout=2)
                    backend = "xdotool"
                elif et == "click":
                    subprocess.run(["xdotool", "mousemove", str(ix), str(iy), "click", btn_code], capture_output=True, check=False, timeout=2)
                    backend = "xdotool"
                elif et == "type" and safe_txt:
                    subprocess.run(["xdotool", "type", "--clearmodifiers", "--", safe_txt], capture_output=True, check=False, timeout=2)
                    backend = "xdotool"
            except Exception:
                backend = "virtual_input_sink"

        ev = {
            "event_type": et, "x": ix, "y": iy, "button": btn,
            "text_len": len(safe_txt), "key": safe_key, "backend": backend, "ts": round(time.time(), 3),
        }
        with self._lock:
            self._input_log.insert(0, ev)
            self._input_log = self._input_log[:50]
        return {"ok": True, **ev}

    def webrtc_post_signal(self, session_id: str, sender: str, kind: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        sid = assert_safe_text(str(session_id or "default").strip()[:64], "session_id")
        snd = assert_safe_text(str(sender or "peer").strip()[:48], "sender")
        knd = assert_safe_text(str(kind or "offer").strip().lower(), "kind")
        if knd not in ("offer", "answer", "ice"):
            raise ValueError(f"Unsupported WebRTC signal kind {knd!r}")
        pl = dict(payload or {})
        assert_safe_text(json.dumps(pl, sort_keys=True), "webrtc_payload")
        with self._lock:
            box = self._signals.setdefault(sid, [])
            seq = len(box) + 1
            msg = {"seq": seq, "sender": snd, "kind": knd, "payload": pl, "ts": round(time.time(), 3)}
            box.append(msg)
            if len(box) > 100:
                self._signals[sid] = box[-100:]
        return {"ok": True, "session_id": sid, "seq": seq, "kind": knd}

    def webrtc_poll_signals(self, session_id: str, since: int = 0) -> dict[str, Any]:
        sid = assert_safe_text(str(session_id or "default").strip()[:64], "session_id")
        with self._lock:
            items = [m for m in self._signals.get(sid, []) if int(m.get("seq", 0)) > int(since)]
        return {"ok": True, "session_id": sid, "signals": items}

    # ─── 2. Multi-Monitor Display Topology & Night Light ─────────────────────
    def get_display_topology(self) -> dict[str, Any]:
        monitors: list[dict[str, Any]] = []
        source = "virtual_multi_monitor_fallback"
        if platform.system().lower() == "linux" and os.environ.get("DISPLAY") and shutil.which("xrandr"):
            p = subprocess.run(["xrandr", "--query"], capture_output=True, text=True, check=False, timeout=2)
            if p.returncode == 0:
                for ln in p.stdout.splitlines():
                    if " connected" in ln:
                        name = ln.split()[0]
                        monitors.append({"id": name, "primary": "primary" in ln, "resolution": "auto", "refresh_hz": 60})
                if monitors:
                    source = "xrandr"
        if not monitors:
            monitors = [
                {"id": "DP-1", "name": "Primary Studio Display", "primary": True, "resolution": "2560x1440", "refresh_hz": 144, "pos": [0, 0]},
                {"id": "HDMI-1", "name": "Secondary Fleet Monitor", "primary": False, "resolution": "1920x1080", "refresh_hz": 60, "pos": [2560, 0]},
            ]
        with self._lock:
            cfg = copy.deepcopy(self._data["display"])
        return {"ok": True, "source": source, "monitors": monitors, "config": cfg}

    def set_display_config(
        self,
        scale: float | None = None,
        night_light_enabled: bool | None = None,
        night_light_kelvin: int | None = None,
        arrangement: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            prev = copy.deepcopy(self._data["display"])
            cur = self._data["display"]
            if scale is not None:
                sc = float(scale)
                if sc not in (1.0, 1.25, 1.5, 1.75, 2.0):
                    raise ValueError(f"Unsupported HiDPI scale {sc}")
                cur["scale"] = sc
            if night_light_enabled is not None:
                cur["night_light_enabled"] = bool(night_light_enabled)
            if night_light_kelvin is not None:
                cur["night_light_kelvin"] = max(2700, min(6500, int(night_light_kelvin)))
            if arrangement is not None:
                arr = str(arrangement).strip().lower()
                if arr not in ALLOWED_ARRANGEMENTS:
                    raise ValueError(f"Unsupported arrangement {arr!r}")
                cur["arrangement"] = arr
            self._save_locked()
            out = copy.deepcopy(cur)
        topo = self.get_display_topology()
        return {"ok": True, "config": out, "monitors": topo["monitors"], "undo_config": prev}

    # ─── 3. Hardware & Peripherals Control Plane ─────────────────────────────
    def probe_hardware(self) -> dict[str, Any]:
        net_ifaces: list[str] = []
        if shutil.which("ip"):
            p = subprocess.run(["ip", "-br", "addr"], capture_output=True, text=True, check=False, timeout=2)
            if p.returncode == 0:
                net_ifaces = [ln.strip() for ln in p.stdout.splitlines()[:8] if ln.strip()]

        drives: list[dict[str, Any]] = []
        if shutil.which("lsblk"):
            p = subprocess.run(["lsblk", "-J", "-o", "NAME,SIZE,TYPE,MOUNTPOINT"], capture_output=True, text=True, check=False, timeout=2)
            if p.returncode == 0 and p.stdout.strip():
                try:
                    for b in (json.loads(p.stdout).get("blockdevices") or [])[:8]:
                        drives.append({"name": b.get("name"), "size": b.get("size"), "type": b.get("type"), "mountpoint": b.get("mountpoint")})
                except ValueError:
                    pass

        battery: dict[str, Any] = {"present": False, "status": "AC_power"}
        ps_dir = Path("/sys/class/power_supply")
        if ps_dir.exists():
            for child in ps_dir.iterdir():
                if child.name.startswith("BAT"):
                    try:
                        cap = int((child / "capacity").read_text(encoding="utf-8").strip())
                        st = (child / "status").read_text(encoding="utf-8").strip()
                        battery = {"present": True, "name": child.name, "capacity_pct": cap, "status": st}
                        break
                    except OSError:
                        pass

        with self._lock:
            hw_ctrl = copy.deepcopy(self._data["hardware"])
        return {
            "ok": True,
            "controls": hw_ctrl,
            "network_interfaces": net_ifaces,
            "storage_drives": drives,
            "battery": battery,
            "bluetooth": {"available": bool(shutil.which("bluetoothctl")), "paired_devices": []},
            "printers": {"available": bool(shutil.which("lpstat")), "queues": []},
        }

    def set_hardware_control(
        self,
        power_profile: str | None = None,
        cam_enabled: bool | None = None,
        mic_enabled: bool | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            cur = self._data["hardware"]
            if power_profile is not None:
                pp = str(power_profile).strip().lower()
                if pp not in ALLOWED_POWER_PROFILES:
                    raise ValueError(f"Unsupported power_profile {pp!r}")
                cur["power_profile"] = pp
            if cam_enabled is not None:
                cur["cam_enabled"] = bool(cam_enabled)
            if mic_enabled is not None:
                cur["mic_enabled"] = bool(mic_enabled)
            self._save_locked()
            return {"ok": True, "controls": copy.deepcopy(cur)}

    # ─── 4. OS Security Boundary (Lock PIN, Keyring, App Portals) ────────────
    def set_lock_pin(self, pin: str) -> dict[str, Any]:
        clean = assert_safe_text(str(pin or "").strip(), "pin")
        if not (4 <= len(clean) <= 32):
            raise ValueError("PIN must be 4-32 characters")
        salt = secrets.token_hex(16)
        ph = hashlib.pbkdf2_hmac("sha256", clean.encode("utf-8"), bytes.fromhex(salt), 120_000).hex()
        with self._lock:
            self._data["security"]["pin_salt"] = salt
            self._data["security"]["pin_hash"] = ph
            self._save_locked()
        return {"ok": True, "pin_configured": True}

    def lock_session(self) -> dict[str, Any]:
        with self._lock:
            self._data["security"]["locked"] = True
            self._save_locked()
        return {"ok": True, "locked": True}

    def unlock_session(self, pin: str) -> dict[str, Any]:
        with self._lock:
            sec = self._data["security"]
            if not sec.get("pin_hash"):
                sec["locked"] = False
                self._save_locked()
                return {"ok": True, "unlocked": True, "note": "no_pin_configured"}
            cand = hashlib.pbkdf2_hmac("sha256", str(pin or "").encode("utf-8"), bytes.fromhex(sec["pin_salt"]), 120_000).hex()
            if hmac.compare_digest(cand, sec["pin_hash"]):
                sec["locked"] = False
                self._save_locked()
                return {"ok": True, "unlocked": True}
            return {"ok": False, "unlocked": False, "error": "Invalid PIN"}

    def keyring_set(self, name: str, secret: str, passphrase: str) -> dict[str, Any]:
        kn = assert_safe_text(str(name or "").strip()[:64], "keyring_name")
        if not kn or not secret or not passphrase:
            raise ValueError("name, secret, and passphrase are required")
        assert_safe_text(secret, "keyring_secret")
        blob = _encrypt_secret(secret, passphrase)
        with self._lock:
            self._data["security"].setdefault("keyring", {})[kn] = blob
            self._save_locked()
        return {"ok": True, "stored": kn}

    def keyring_get(self, name: str, passphrase: str) -> dict[str, Any]:
        kn = assert_safe_text(str(name or "").strip()[:64], "keyring_name")
        with self._lock:
            blob = self._data["security"].get("keyring", {}).get(kn)
        if not blob:
            raise ValueError(f"Unknown keyring key {kn!r}")
        val = _decrypt_secret(blob, passphrase)
        return {"ok": True, "name": kn, "secret": val}

    def keyring_list(self) -> list[str]:
        with self._lock:
            return sorted(self._data["security"].get("keyring", {}).keys())

    def keyring_delete(self, name: str) -> dict[str, Any]:
        kn = assert_safe_text(str(name or "").strip()[:64], "keyring_name")
        with self._lock:
            existed = self._data["security"].get("keyring", {}).pop(kn, None) is not None
            self._save_locked()
        return {"ok": True, "deleted": kn, "existed": existed}

    def get_security_summary(self) -> dict[str, Any]:
        with self._lock:
            sec = self._data["security"]
            return {
                "ok": True,
                "locked": bool(sec.get("locked", False)),
                "pin_configured": bool(sec.get("pin_hash")),
                "keyring_keys": sorted(sec.get("keyring", {}).keys()),
                "permissions": copy.deepcopy(sec.get("permissions", {})),
            }

    def set_permission(self, app_id: str, capability: str, decision: str) -> dict[str, Any]:
        aid = assert_safe_text(str(app_id or "").strip()[:48], "app_id")
        cap = assert_safe_text(str(capability or "").strip()[:48], "capability")
        dec = str(decision or "").strip().lower()
        if dec not in ALLOWED_PERM_DECISIONS:
            raise ValueError(f"Invalid permission decision {dec!r}")
        with self._lock:
            perms = self._data["security"].setdefault("permissions", {})
            perms.setdefault(aid, {})[cap] = dec
            self._save_locked()
            return {"ok": True, "app_id": aid, "capability": cap, "decision": dec}

    # ─── 5. Fast Full-Text File Search (SQLite FTS5) & MIME Viewers ──────────
    def index_and_search(self, query: str, root_dir: Path | None = None, limit: int = 25) -> dict[str, Any]:
        t0 = time.perf_counter()
        q = assert_safe_text(str(query or "").strip()[:120], "search_query")
        if not q:
            return {"ok": True, "query": "", "hits": [], "elapsed_ms": 0.0}
        root = assert_safe_path(Path(root_dir or "/home/cklaus/projects/axon/tools/omniworld")).resolve()
        if not root.exists() or not root.is_dir():
            return {"ok": True, "query": q, "hits": [], "elapsed_ms": 0.0}

        lim = max(1, min(50, int(limit)))
        conn = sqlite3.connect(":memory:")
        try:
            conn.execute("CREATE VIRTUAL TABLE docs USING fts5(path, filename, line_no, line_text)")
            rows_batch: list[tuple[str, str, int, str]] = []
            files_indexed = 0
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = [d for d in dirnames if not d.startswith(".") and d not in ("node_modules", "__pycache__", "target")]
                for fn in filenames:
                    if fn in FROZEN_BASELINES or fn.lower() in SENSITIVE_FILES or fn.endswith((".pyc", ".png", ".jpg", ".glb", ".wasm", ".bin")):
                        continue
                    fp = Path(dirpath) / fn
                    try:
                        if fp.stat().st_size > 128 * 1024:
                            continue
                        txt = fp.read_text(encoding="utf-8", errors="ignore")
                    except OSError:
                        continue
                    files_indexed += 1
                    for lno, ln in enumerate(txt.splitlines(), start=1):
                        if any(tok in ln.lower() for tok in FORBIDDEN_GPU1_TOKENS):
                            continue
                        if ln.strip():
                            rows_batch.append((str(fp), fn, lno, ln[:240]))
                    if files_indexed >= 80:
                        break
                if files_indexed >= 80:
                    break
            if rows_batch:
                conn.executemany("INSERT INTO docs(path, filename, line_no, line_text) VALUES (?,?,?,?)", rows_batch)
            # Safe quoted FTS5 token search
            safe_terms = ["".join(ch for ch in tok if ch.isalnum() or ch in ("_", "-")) for tok in q.split()]
            safe_terms = [t for t in safe_terms if t]
            fts_q = " ".join(f'"{t}"' for t in safe_terms) if safe_terms else f'"{q}"'
            cur = conn.execute(
                "SELECT path, filename, line_no, line_text FROM docs WHERE docs MATCH ? LIMIT ?",
                (fts_q, lim),
            )
            hits = []
            for p_s, fn_s, lno, ltxt in cur.fetchall():
                hits.append({
                    "path": p_s,
                    "filename": fn_s,
                    "line_no": int(lno),
                    "snippet": html.escape(ltxt.strip()[:160]),
                    "mime_viewer": _mime_viewer_for(Path(fn_s).suffix),
                })
        finally:
            conn.close()

        return {
            "ok": True,
            "query": q,
            "root": str(root),
            "files_indexed": files_indexed,
            "hit_count": len(hits),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "hits": hits,
        }


_DEPTH_SINGLETON: OmniSurfaceOSDepth | None = None
_DEPTH_LOCK = threading.Lock()


def get_os_depth() -> OmniSurfaceOSDepth:
    global _DEPTH_SINGLETON
    with _DEPTH_LOCK:
        if _DEPTH_SINGLETON is None:
            _DEPTH_SINGLETON = OmniSurfaceOSDepth()
        return _DEPTH_SINGLETON


# ---------------------------------------------------------------------------
# Hard Self-Test (WrongAcc == 0)
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    with tempfile.TemporaryDirectory(prefix="omnisurf_depth_") as td:
        root = Path(td)
        od = OmniSurfaceOSDepth(root / "state")

        # 1. GPU-1 and destructive refusal
        g1 = d1 = False
        try:
            od.handle_remote_input("type", text="restart cere-t4 on cuda:1")
        except OSDepthPolicyError:
            g1 = True
        try:
            od.handle_remote_input("type", text="rm -rf /")
        except OSDepthPolicyError:
            d1 = True
        checks["gpu1_and_destructive_refused"] = g1 and d1
        if not checks["gpu1_and_destructive_refused"]:
            wrong_acc += 1

        # 2. Remote input + WebRTC signaling
        ri = od.handle_remote_input("click", x=420, y=310, button="left")
        sg = od.webrtc_post_signal("s_demo", "browser", "offer", {"sdp": "v=0"})
        pl = od.webrtc_poll_signals("s_demo", since=0)
        checks["remote_input_and_webrtc_ok"] = ri["ok"] and sg["ok"] and len(pl["signals"]) == 1
        if not checks["remote_input_and_webrtc_ok"]:
            wrong_acc += 1

        # 3. Multi-monitor Display Topology + Night Light + Hardware Control
        dp = od.set_display_config(scale=1.5, night_light_enabled=True, night_light_kelvin=3600, arrangement="horizontal")
        hw = od.set_hardware_control(power_profile="performance", cam_enabled=False, mic_enabled=True)
        pr = od.probe_hardware()
        checks["display_and_hardware_control_ok"] = (
            dp["ok"] and dp["config"]["scale"] == 1.5 and dp["config"]["night_light_kelvin"] == 3600
            and hw["ok"] and pr["controls"]["power_profile"] == "performance" and pr["controls"]["cam_enabled"] is False
        )
        if not checks["display_and_hardware_control_ok"]:
            wrong_acc += 1

        # 4. Security Boundary: Lock PIN + Encrypted Keyring + Permission Portals
        od.set_lock_pin("4829")
        od.lock_session()
        bad_u = od.unlock_session("0000")
        ok_u = od.unlock_session("4829")
        od.keyring_set("api_demo", "super-secret-val", "vault-pass-99")
        got = od.keyring_get("api_demo", "vault-pass-99")
        bad_pass = False
        try:
            od.keyring_get("api_demo", "wrong-pass")
        except PermissionError:
            bad_pass = True
        pm = od.set_permission("app_files", "microphone", "deny")
        checks["security_pin_keyring_and_portals_ok"] = (
            (not bad_u["unlocked"]) and ok_u["unlocked"]
            and got["secret"] == "super-secret-val" and bad_pass
            and pm["ok"] and pm["decision"] == "deny"
        )
        if not checks["security_pin_keyring_and_portals_ok"]:
            wrong_acc += 1

        # 5. SQLite FTS5 Fast Full-Text File Search
        sdir = root / "docs"
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "sample.py").write_text("def hello_omnisurface():\n    return 'merkle_quantum_search'\n", encoding="utf-8")
        sr = od.index_and_search("merkle_quantum_search", root_dir=sdir)
        checks["fts5_fulltext_search_ok"] = (
            sr["ok"] and sr["hit_count"] == 1 and sr["hits"][0]["mime_viewer"] == "code_viewer"
        )
        if not checks["fts5_fulltext_search_ok"]:
            wrong_acc += 1

    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="OmniSurface OS Depth Subsystems")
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
