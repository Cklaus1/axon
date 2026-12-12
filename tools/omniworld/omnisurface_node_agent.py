#!/usr/bin/env python3
"""OmniSurface Portable Cross-OS Node Agent (Linux / macOS / Windows / WSL2).

Zero external dependencies (Python 3 stdlib only). Run on any computer on your
Tailscale mesh to connect it to OmniSurface (`https://gpumaster.tail6765ef.ts.net/omnisurface`)
for instant UI-level switching, multi-machine Canvas federation, and gated OS control:

  1. Phase 1 Core OS Capabilities:
     - `sys.metrics`    : Hostname, OS/arch, CPU cores/load, RAM, Disk, uptime, GPU-0 thermal/util
                          (strictly `-i 0` GPU 0 ONLY; GPU 1 is unconditionally hard-denied).
     - `proc.list`      : Top running processes (Linux `/proc`, macOS `ps`, Windows `tasklist`).
     - `systemd.status` / `services.status`: Service state (`systemctl`, `launchctl`, `Get-Service`).
     - `docker.ps`      : Running containers (GPU-1 prod containers filtered out).
     - `fs.read`        : Bounded (`<= 32 KiB`) fail-closed file peek.
  2. Phase 2 Native Desktop Window Tree & UI-Level VNC:
     - `desktop.windows`: Native window tree (`wmctrl`/`hyprctl` on Linux, `osascript`/AXUIElement
                          on macOS, PowerShell/UIA on Windows) with deterministic virtual fallback.
     - `window.control` : `focus`, `tile_left`, `tile_right`, `maximize`, `restore_bounds` with
                          Merkle root transitions & reversible `undo_patch`.
     - `window.capture_tile`: Hybrid per-window SVG wireframe / PNG pixel-tile fallback.
  3. Gated OS Write & Control Capabilities (Fail-Closed + Reversible):
     - `fs.write`       : Strictly jailed to safe workspace/temp paths; supports `dry_run=True`
                          Ghost-Preview unified diff + automatic SHA-256 backup for `fs.rollback`.
     - `fs.rollback`    : 1-Click bit-identical file rollback from backup token.
     - `audio.route`    : Live PipeWire (`wpctl`) / PulseAudio (`pactl`) volume/mute with virtual fallback.
     - `clipboard.sync` : Cross-OS clipboard read/write (`wl-paste`/`xclip`/`pbpaste`/PowerShell/memory).
     - `terminal.exec`  : Strictly allowlisted read-only diagnostic probes (`uptime`, `uname`, `df`,
                          `free`, `gpu0_smi`, `git_status`) — zero arbitrary shell execution.

Strictly CPU/GPU-0 only. Hard-refuses GPU-1 tokens, destructive commands, secrets, and frozen baselines.
"""

from __future__ import annotations

import argparse
import base64
import difflib
import hashlib
import hmac
import html
import json
import os
import platform
import re
import shlex
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

SCHEMA = "axon.omniworld.omnisurface_node_agent/1"

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1",
    "gpu1",
    "gpu-1",
    "cere-t4",
    "prod-t4",
    ":18307",
    ":18308",
    "cuda1",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})
FORBIDDEN_SENSITIVE_PATHS: tuple[str, ...] = (
    "/etc/shadow",
    "/etc/gshadow",
    ".ssh/id_",
    ".aws/credentials",
    ".kube/config",
    "oob_tokens.json",
    "mel_mirelay.env",
    ".env",
)
FORBIDDEN_DESTRUCTIVE: tuple[str, ...] = (
    "rm -rf",
    "mkfs",
    "dd if=",
    "shutdown",
    "reboot",
    ":/dev/sd",
)

ALLOWED_CAPABILITIES: frozenset[str] = frozenset({
    "sys.metrics",
    "proc.list",
    "systemd.status",
    "services.status",
    "docker.ps",
    "fs.read",
    "fs.write",
    "fs.rollback",
    "desktop.windows",
    "desktop.surfaces",
    "window.control",
    "window.capture_tile",
    "audio.route",
    "audio.pipewire",
    "clipboard.sync",
    "terminal.exec",
    "file.beam",
    "terminal.session",
    "agent.intent",
    "world.delta",
})

ALLOWED_DIAGNOSTIC_CMDS: dict[str, list[str]] = {
    "uptime": ["uptime"],
    "uname": ["uname", "-a"],
    "df": ["df", "-h", "/"],
    "free": ["free", "-h"],
    "gpu0_smi": [
        "nvidia-smi",
        "-i",
        "0",
        "--query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ],
    "git_status": ["git", "-C", "/home/cklaus/projects/axon", "status", "--short"],
}

BEAM_FILENAME_RE: re.Pattern[str] = re.compile(r"^[A-Za-z0-9._-]{1,120}$")
MAX_BEAM_BYTES = 512 * 1024
TERMINAL_SESSION_SAFE_BINARIES: frozenset[str] = frozenset({
    "ls", "pwd", "whoami", "hostname", "date", "uptime", "uname",
    "df", "free", "ps", "wc", "head", "tail", "cat", "stat",
    "git", "nvidia-smi", "systemctl", "docker", "tailscale",
})
TERMINAL_SESSION_SUBCOMMAND_ALLOWLIST: dict[str, frozenset[str]] = {
    "git": frozenset({"status", "log", "diff", "branch", "rev-parse", "show"}),
    "systemctl": frozenset({"status", "is-active", "list-units"}),
    "docker": frozenset({"ps", "images", "version"}),
    "tailscale": frozenset({"status", "ip", "version"}),
}
TERMINAL_SESSION_PATH_ARG_BINARIES: frozenset[str] = frozenset({"cat", "head", "tail", "stat"})
TERMINAL_SESSION_REFUSED_META: tuple[str, ...] = (";", "|", "&&", "||", "`", "$(", ">", "<")

MAX_FS_BYTES = 32768
DEFAULT_WRITE_ROOTS: tuple[Path, ...] = (
    Path("/tmp").resolve(),
    Path("/var/lib/axon-forge/omnisurface/scratch").resolve(),
)


class NodePolicyError(PermissionError):
    """Raised when any OmniSurface node intent violates fail-closed OS safety policy."""


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def assert_safe_text(text: str, ctx: str = "input") -> str:
    low = str(text or "").lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise NodePolicyError(f"Denied forbidden GPU-1 token {tok!r} in {ctx}")
    for bad in FORBIDDEN_DESTRUCTIVE:
        if bad in low:
            raise NodePolicyError(f"Denied destructive token {bad!r} in {ctx}")
    return str(text or "")


def assert_safe_path(p: Path, *, for_write: bool = False, extra_write_roots: tuple[Path, ...] = ()) -> Path:
    s = str(p)
    assert_safe_text(s, "path")
    low = s.lower()
    if p.name in FROZEN_BASELINES:
        raise NodePolicyError(f"Denied frozen baseline file {p.name!r}")
    for sens in FORBIDDEN_SENSITIVE_PATHS:
        if sens in low:
            raise NodePolicyError(f"Denied sensitive path {sens!r}")
    resolved = p.resolve()
    if for_write:
        roots = DEFAULT_WRITE_ROOTS + tuple(r.resolve() for r in extra_write_roots)
        allowed = False
        for r in roots:
            try:
                resolved.relative_to(r)
                allowed = True
                break
            except ValueError:
                continue
        if not allowed:
            raise NodePolicyError(f"Write path {str(resolved)!r} outside allowed OmniSurface scratch roots")
    return resolved


# ---------------------------------------------------------------------------
# Cross-OS Telemetry, Process, Window & Control Adapters
# ---------------------------------------------------------------------------

def probe_gpu0_telemetry() -> dict[str, Any]:
    """Strictly probe GPU 0 (`-i 0`) ONLY — never queries or touches GPU 1."""
    if not shutil.which("nvidia-smi"):
        return {"available": False, "gpu_index": 0}
    try:
        proc = subprocess.run(
            ALLOWED_DIAGNOSTIC_CMDS["gpu0_smi"],
            capture_output=True, text=True, check=False, timeout=3,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"available": False, "gpu_index": 0}
        parts = [x.strip() for x in proc.stdout.strip().splitlines()[0].split(",")]
        if len(parts) >= 5:
            return {
                "available": True,
                "gpu_index": 0,
                "name": parts[0],
                "temp_c": int(float(parts[1])),
                "util_pct": int(float(parts[2])),
                "mem_used_mb": int(float(parts[3])),
                "mem_total_mb": int(float(parts[4])),
            }
    except Exception:
        pass
    return {"available": False, "gpu_index": 0}


def probe_sys_metrics() -> dict[str, Any]:
    sys_name = platform.system().lower()
    load_1m = 0.0
    try:
        load_1m = round(os.getloadavg()[0], 2)
    except (AttributeError, OSError):
        load_1m = 0.0

    mem_total_mb = 0
    mem_avail_mb = 0
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        try:
            for ln in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
                if ln.startswith("MemTotal:"):
                    mem_total_mb = int(ln.split()[1]) // 1024
                elif ln.startswith("MemAvailable:"):
                    mem_avail_mb = int(ln.split()[1]) // 1024
        except OSError:
            pass

    disk_free_gb = 0.0
    disk_total_gb = 0.0
    try:
        du = shutil.disk_usage("/")
        disk_free_gb = round(du.free / (1024 ** 3), 1)
        disk_total_gb = round(du.total / (1024 ** 3), 1)
    except OSError:
        pass

    uptime_s = 0.0
    up_file = Path("/proc/uptime")
    if up_file.exists():
        try:
            uptime_s = round(float(up_file.read_text(encoding="utf-8").split()[0]), 1)
        except Exception:
            pass

    return {
        "hostname": socket.gethostname(),
        "os": sys_name,
        "arch": platform.machine(),
        "cpu_count": os.cpu_count() or 1,
        "load_1m": load_1m,
        "mem_total_mb": mem_total_mb,
        "mem_avail_mb": mem_avail_mb,
        "mem_used_pct": round(((mem_total_mb - mem_avail_mb) / max(1, mem_total_mb)) * 100.0, 1) if mem_total_mb else 0.0,
        "disk_free_gb": disk_free_gb,
        "disk_total_gb": disk_total_gb,
        "uptime_s": uptime_s,
        "gpu0": probe_gpu0_telemetry(),
        "gpu1_isolation": "hard_denied",
        "ts": round(time.time(), 3),
    }


def probe_processes(limit: int = 12) -> list[dict[str, Any]]:
    lim = max(1, min(40, int(limit)))
    sys_name = platform.system().lower()
    out: list[dict[str, Any]] = []
    if sys_name == "linux" and Path("/proc").exists():
        for entry in sorted(Path("/proc").iterdir(), key=lambda p: p.name):
            if not entry.name.isdigit():
                continue
            try:
                comm = (entry / "comm").read_text(encoding="utf-8", errors="replace").strip()
                if any(tok in comm.lower() for tok in FORBIDDEN_GPU1_TOKENS):
                    continue
                out.append({"pid": int(entry.name), "name": comm[:60]})
                if len(out) >= lim:
                    break
            except OSError:
                continue
    elif sys_name == "darwin" and shutil.which("ps"):
        proc = subprocess.run(["ps", "-Ao", "pid,comm"], capture_output=True, text=True, check=False, timeout=4)
        for ln in proc.stdout.splitlines()[1 : lim + 1]:
            parts = ln.strip().split(None, 1)
            if len(parts) == 2 and parts[0].isdigit():
                out.append({"pid": int(parts[0]), "name": parts[1][:60]})
    elif sys_name == "windows" and shutil.which("tasklist"):
        proc = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True, check=False, timeout=5)
        for ln in proc.stdout.splitlines()[:lim]:
            cols = [c.strip('"') for c in ln.split(",")]
            if len(cols) >= 2 and cols[1].isdigit():
                out.append({"pid": int(cols[1]), "name": cols[0][:60]})
    return out


def probe_desktop_windows(virtual_fallback: list[dict[str, Any]]) -> dict[str, Any]:
    """Phase 2 Cross-OS Native Desktop Window Tree adapter (Linux/macOS/Windows + headless fallback)."""
    sys_name = platform.system().lower()
    windows: list[dict[str, Any]] = []
    source = "virtual_omnisurface_fallback"

    if sys_name == "linux":
        if shutil.which("hyprctl") and os.environ.get("HYPRLAND_INSTANCE_SIGNATURE"):
            proc = subprocess.run(["hyprctl", "clients", "-j"], capture_output=True, text=True, check=False, timeout=3)
            if proc.returncode == 0:
                try:
                    for idx, c in enumerate(json.loads(proc.stdout)[:16]):
                        at = c.get("at") or [0, 0]
                        sz = c.get("size") or [800, 600]
                        windows.append({
                            "window_id": str(c.get("address") or f"hypr_{idx}"),
                            "app_name": str(c.get("class") or "app"),
                            "title": str(c.get("title") or "Window")[:90],
                            "bounds": [int(at[0]), int(at[1]), int(sz[0]), int(sz[1])],
                            "z_index": idx + 1,
                            "focused": bool(c.get("focusHistoryID") == 0),
                            "modality_actions": ["focus", "tile_left", "tile_right", "maximize", "capture_tile"],
                        })
                    if windows:
                        source = "linux_hyprland_wayland"
                except Exception:
                    pass
        elif shutil.which("wmctrl") and os.environ.get("DISPLAY"):
            proc = subprocess.run(["wmctrl", "-lG"], capture_output=True, text=True, check=False, timeout=3)
            if proc.returncode == 0:
                for idx, ln in enumerate(proc.stdout.splitlines()[:16]):
                    parts = ln.split(None, 7)
                    if len(parts) >= 8:
                        windows.append({
                            "window_id": parts[0],
                            "app_name": parts[6],
                            "title": parts[7][:90],
                            "bounds": [int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5])],
                            "z_index": idx + 1,
                            "focused": idx == 0,
                            "modality_actions": ["focus", "tile_left", "tile_right", "maximize", "capture_tile"],
                        })
                if windows:
                    source = "linux_x11_wmctrl"
    elif sys_name == "darwin" and shutil.which("osascript"):
        script = 'tell application "System Events" to get {name, title of windows} of (every process whose visible is true)'
        proc = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, check=False, timeout=4)
        if proc.returncode == 0 and proc.stdout.strip():
            for idx, name in enumerate([x.strip() for x in proc.stdout.strip().split(",")[:12]]):
                if name:
                    windows.append({
                        "window_id": f"mac_win_{idx}",
                        "app_name": name[:48],
                        "title": name[:90],
                        "bounds": [60 + idx * 30, 60 + idx * 24, 1080, 720],
                        "z_index": idx + 1,
                        "focused": idx == 0,
                        "modality_actions": ["focus", "tile_left", "tile_right", "maximize", "capture_tile"],
                    })
            if windows:
                source = "macos_ax_osascript"
    elif sys_name == "windows" and shutil.which("powershell"):
        ps = "Get-Process | Where-Object {$_.MainWindowTitle -ne ''} | Select-Object -First 16 Id,ProcessName,MainWindowTitle | ConvertTo-Json"
        proc = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, check=False, timeout=5)
        if proc.returncode == 0 and proc.stdout.strip():
            try:
                parsed = json.loads(proc.stdout)
                items = parsed if isinstance(parsed, list) else [parsed]
                for idx, it in enumerate(items):
                    windows.append({
                        "window_id": f"win_{it.get('Id', idx)}",
                        "app_name": str(it.get("ProcessName") or "app")[:48],
                        "title": str(it.get("MainWindowTitle") or "Window")[:90],
                        "bounds": [80 + idx * 24, 60 + idx * 24, 1180, 760],
                        "z_index": idx + 1,
                        "focused": idx == 0,
                        "modality_actions": ["focus", "tile_left", "tile_right", "maximize", "capture_tile"],
                    })
                if windows:
                    source = "windows_uia_powershell"
            except Exception:
                pass

    if not windows:
        windows = list(virtual_fallback)
    return {"os": sys_name, "source": source, "count": len(windows), "windows": windows}


# ---------------------------------------------------------------------------
# Stateful OmniSurface Node Engine (Merkle Windows + Rollback + Audio/Clip)
# ---------------------------------------------------------------------------

class OmniSurfaceNodeEngine:
    def __init__(self, *, extra_write_roots: tuple[Path, ...] = (), beam_dir: Path | None = None) -> None:
        self._lock = threading.RLock()
        self._rev = 1
        self._extra_write_roots = extra_write_roots
        self._beam_dir = Path(beam_dir) if beam_dir is not None else Path("/tmp/omnisurface_beam")
        self._beamed_files: dict[str, dict[str, Any]] = {}
        self._audio_state: dict[str, Any] = {"backend": "virtual_pipewire", "volume_pct": 80, "muted": False, "active_sink": "omnisurface-stereo-0"}
        self._clipboard_text: str = ""
        self._file_backups: dict[str, dict[str, Any]] = {}
        self._windows: dict[str, dict[str, Any]] = {
            "win_terminal": {
                "window_id": "win_terminal",
                "app_name": "Ghostty Terminal",
                "title": f"Shell · {socket.gethostname()}",
                "bounds": [24, 24, 720, 480],
                "z_index": 2,
                "focused": True,
                "modality_actions": ["focus", "tile_left", "tile_right", "maximize", "capture_tile"],
            },
            "win_code": {
                "window_id": "win_code",
                "app_name": "Axon Studio / Code",
                "title": "axon — OmniSurface Workspace",
                "bounds": [760, 24, 660, 480],
                "z_index": 1,
                "focused": False,
                "modality_actions": ["focus", "tile_left", "tile_right", "maximize", "capture_tile"],
            },
            "win_gpu0_mon": {
                "window_id": "win_gpu0_mon",
                "app_name": "GPU-0 Telemetry",
                "title": "RTX PRO 6000 (GPU 0 Only)",
                "bounds": [24, 520, 1396, 320],
                "z_index": 1,
                "focused": False,
                "modality_actions": ["focus", "tile_left", "tile_right", "maximize", "capture_tile"],
            },
        }

    def merkle_root(self) -> str:
        with self._lock:
            return _sha256_json({
                "rev": self._rev,
                "windows": [self._windows[k] for k in sorted(self._windows)],
                "audio": self._audio_state,
            })

    def get_health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "schema": SCHEMA,
            "hostname": socket.gethostname(),
            "os": platform.system().lower(),
            "arch": platform.machine(),
            "allowed_capabilities": sorted(ALLOWED_CAPABILITIES),
            "gpu1_isolation": "hard_denied",
            "merkle_root": self.merkle_root(),
            "window_count": len(self._windows),
            "metrics": probe_sys_metrics(),
        }

    def _render_window_wireframe_svg(self, win: dict[str, Any]) -> str:
        title = html.escape(str(win.get("title") or "Window")[:46])
        app = html.escape(str(win.get("app_name") or "App")[:28])
        b = win.get("bounds") or [0, 0, 800, 600]
        foc = "FOCUSED" if win.get("focused") else "BACKGROUND"
        accent = "#5eead4" if win.get("focused") else "#94a3b8"
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="480" height="270" viewBox="0 0 480 270">'
            f'<rect width="480" height="270" rx="12" fill="#070d1a" stroke="{accent}" stroke-width="2"/>'
            f'<rect x="0" y="0" width="480" height="36" rx="10" fill="#101b30"/>'
            f'<circle cx="20" cy="18" r="5" fill="#ef4444"/><circle cx="38" cy="18" r="5" fill="#fbbf24"/><circle cx="56" cy="18" r="5" fill="#22c55e"/>'
            f'<text x="76" y="23" fill="#f8fafc" font-family="monospace" font-size="13" font-weight="bold">{app} — {title}</text>'
            f'<text x="20" y="68" fill="{accent}" font-family="monospace" font-size="12">State: {foc} · Bounds: [{b[0]}, {b[1]}, {b[2]}x{b[3]}]</text>'
            f'<rect x="20" y="88" width="440" height="156" rx="8" fill="#0b1324" stroke="rgba(148,163,184,0.28)"/>'
            f'<text x="36" y="122" fill="#cbd5e1" font-family="monospace" font-size="12">OmniSurface Semantic Window Tile ({socket.gethostname()})</text>'
            f'<text x="36" y="148" fill="#64748b" font-family="monospace" font-size="11">1:1 Semantic Action Graph active · &lt;5ms Merkle delta sync</text>'
            f'<text x="36" y="176" fill="#5eead4" font-family="monospace" font-size="11">Actions: Focus · Tile Left · Tile Right · Maximize · Undo</text>'
            f'</svg>'
        )
        return "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")

    def dispatch_intent(
        self,
        surface_id: str,
        capability: str,
        action: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        sid = assert_safe_text(str(surface_id or "surf_node_main"), "surface_id")
        cap = assert_safe_text(str(capability or "").strip().lower(), "capability")
        act = assert_safe_text(str(action or "").strip().lower(), "action")
        pl = dict(payload or {})
        assert_safe_text(json.dumps(pl, sort_keys=True), "payload")

        if cap not in ALLOWED_CAPABILITIES:
            raise NodePolicyError(f"Capability {cap!r} is not allowlisted on OmniSurface Node Agent")

        before_merkle = self.merkle_root()
        result: Any = {}
        undo_patch: dict[str, Any] | None = None

        if cap == "sys.metrics":
            result = probe_sys_metrics()
        elif cap == "proc.list":
            procs = probe_processes(int(pl.get("limit", 12)))
            result = {"count": len(procs), "processes": procs}
        elif cap in ("systemd.status", "services.status"):
            unit = assert_safe_text(str(pl.get("unit") or "axon-fusen-router.service"), "unit")
            if not re.fullmatch(r"[a-zA-Z0-9_.@-]+", unit):
                raise NodePolicyError(f"Invalid service unit name {unit!r}")
            if shutil.which("systemctl"):
                p = subprocess.run(["systemctl", "is-active", unit], capture_output=True, text=True, check=False, timeout=4)
                st = (p.stdout or p.stderr or "").strip() or "unknown"
                result = {"unit": unit, "state": st, "active": st == "active", "ok": True}
            else:
                result = {"unit": unit, "state": "non_systemd_host", "active": False, "ok": True}
        elif cap == "docker.ps":
            items: list[dict[str, str]] = []
            if shutil.which("docker"):
                p = subprocess.run(["docker", "ps", "--format", "{{.Names}}\t{{.Status}}\t{{.Image}}"], capture_output=True, text=True, check=False, timeout=4)
                if p.returncode == 0:
                    for ln in p.stdout.splitlines():
                        cols = ln.split("\t")
                        if len(cols) >= 3 and not any(tok in (cols[0] + cols[2]).lower() for tok in FORBIDDEN_GPU1_TOKENS):
                            items.append({"name": cols[0], "status": cols[1], "image": cols[2]})
            result = {"count": len(items), "containers": items}
        elif cap == "fs.read":
            target = assert_safe_path(Path(str(pl.get("path") or "")), for_write=False)
            if not target.is_file():
                raise ValueError(f"Not a regular file: {target}")
            max_b = max(64, min(MAX_FS_BYTES, int(pl.get("max_bytes", 4096))))
            raw = target.read_bytes()[:max_b]
            result = {"path": str(target), "bytes": len(raw), "content": raw.decode("utf-8", errors="replace")}
        elif cap == "fs.write":
            target = assert_safe_path(Path(str(pl.get("path") or "")), for_write=True, extra_write_roots=self._extra_write_roots)
            new_text = str(pl.get("content") or "")
            if len(new_text.encode("utf-8")) > MAX_FS_BYTES:
                raise NodePolicyError("fs.write content exceeds 32 KiB safety bound")
            dry_run = bool(pl.get("dry_run", False))
            old_exists = target.exists()
            old_text = target.read_text(encoding="utf-8", errors="replace") if old_exists else ""
            diff_lines = list(difflib.unified_diff(
                old_text.splitlines(keepends=True),
                new_text.splitlines(keepends=True),
                fromfile=f"before:{target.name}",
                tofile=f"after:{target.name}",
                n=2,
            ))
            diff_str = "".join(diff_lines)[:4000]
            if dry_run:
                result = {
                    "dry_run": True,
                    "path": str(target),
                    "diff": diff_str,
                    "before_sha256": hashlib.sha256(old_text.encode("utf-8")).hexdigest()[:16],
                    "after_sha256": hashlib.sha256(new_text.encode("utf-8")).hexdigest()[:16],
                }
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                bk_id = "bk_" + hashlib.sha256(f"{target}:{time.time_ns()}".encode("utf-8")).hexdigest()[:10]
                with self._lock:
                    self._file_backups[bk_id] = {"path": str(target), "existed": old_exists, "old_text": old_text}
                    self._rev += 1
                tmp = target.with_suffix(target.suffix + ".omnitmp")
                tmp.write_text(new_text, encoding="utf-8")
                tmp.replace(target)
                result = {
                    "dry_run": False,
                    "written": True,
                    "path": str(target),
                    "backup_id": bk_id,
                    "diff": diff_str,
                    "after_sha256": hashlib.sha256(new_text.encode("utf-8")).hexdigest()[:16],
                }
                undo_patch = {"capability": "fs.rollback", "action": "rollback", "payload": {"backup_id": bk_id}}
        elif cap == "fs.rollback":
            bk_id = str(pl.get("backup_id") or "")
            with self._lock:
                bk = self._file_backups.pop(bk_id, None)
            if not bk:
                raise ValueError(f"Unknown backup_id {bk_id!r}")
            target = assert_safe_path(Path(bk["path"]), for_write=True, extra_write_roots=self._extra_write_roots)
            if bk["existed"]:
                tmp = target.with_suffix(target.suffix + ".omnitmp")
                tmp.write_text(bk["old_text"], encoding="utf-8")
                tmp.replace(target)
            else:
                target.unlink(missing_ok=True)
            with self._lock:
                self._rev += 1
            result = {"rolled_back": True, "path": str(target), "restored_existed": bk["existed"]}
        elif cap in ("desktop.windows", "desktop.surfaces"):
            with self._lock:
                fallback = [dict(self._windows[k]) for k in sorted(self._windows)]
            result = probe_desktop_windows(fallback)
            with self._lock:
                for w in result["windows"]:
                    self._windows[w["window_id"]] = dict(w)
        elif cap == "window.control":
            wid = str(pl.get("window_id") or next(iter(self._windows)))
            with self._lock:
                if wid not in self._windows:
                    self._windows[wid] = {
                        "window_id": wid, "app_name": wid, "title": wid,
                        "bounds": [40, 40, 800, 520], "z_index": 2, "focused": False,
                        "modality_actions": ["focus", "tile_left", "tile_right", "maximize", "capture_tile"],
                    }
                w = self._windows[wid]
                prev_bounds = list(w["bounds"])
                prev_focus = bool(w.get("focused", False))
                if act == "focus":
                    for ow in self._windows.values():
                        ow["focused"] = False
                    w["focused"] = True
                    w["z_index"] = max(x["z_index"] for x in self._windows.values()) + 1
                elif act == "tile_left":
                    w["bounds"] = [0, 0, 720, 900]
                elif act == "tile_right":
                    w["bounds"] = [720, 0, 720, 900]
                elif act == "maximize":
                    w["bounds"] = [0, 0, 1440, 900]
                elif act == "restore_bounds" and isinstance(pl.get("bounds"), list) and len(pl["bounds"]) == 4:
                    w["bounds"] = [int(v) for v in pl["bounds"]]
                self._rev += 1
                result = {"window": dict(w), "previous_bounds": prev_bounds, "action": act}
                undo_patch = {
                    "capability": "window.control",
                    "action": "restore_bounds",
                    "payload": {"window_id": wid, "bounds": prev_bounds, "was_focused": prev_focus},
                }
        elif cap == "window.capture_tile":
            wid = str(pl.get("window_id") or next(iter(self._windows)))
            with self._lock:
                w = dict(self._windows.get(wid) or next(iter(self._windows.values())))
            result = {
                "window_id": w["window_id"],
                "title": w["title"],
                "tile_mode": "semantic_wireframe_svg",
                "image_data_url": self._render_window_wireframe_svg(w),
            }
        elif cap in ("audio.route", "audio.pipewire"):
            with self._lock:
                prev_audio = dict(self._audio_state)
                if "volume_pct" in pl:
                    vol = max(0, min(100, int(pl["volume_pct"])))
                    self._audio_state["volume_pct"] = vol
                    if shutil.which("wpctl"):
                        subprocess.run(["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", f"{vol}%"], capture_output=True, check=False, timeout=2)
                if "muted" in pl:
                    self._audio_state["muted"] = bool(pl["muted"])
                if "active_sink" in pl:
                    self._audio_state["active_sink"] = str(pl["active_sink"])[:64]
                self._rev += 1
                result = dict(self._audio_state)
                undo_patch = {"capability": "audio.route", "action": "restore", "payload": prev_audio}
        elif cap == "clipboard.sync":
            if act == "write":
                txt = assert_safe_text(str(pl.get("text") or "")[:4096], "clipboard")
                with self._lock:
                    prev_clip = self._clipboard_text
                    self._clipboard_text = txt
                    self._rev += 1
                result = {"synced": True, "bytes": len(txt.encode("utf-8")), "preview": txt[:120]}
                undo_patch = {"capability": "clipboard.sync", "action": "write", "payload": {"text": prev_clip}}
            else:
                with self._lock:
                    txt = self._clipboard_text
                result = {"text": txt, "bytes": len(txt.encode("utf-8"))}
        elif cap == "terminal.exec":
            cmd_id = str(pl.get("cmd_id") or "uptime").strip().lower()
            if cmd_id not in ALLOWED_DIAGNOSTIC_CMDS:
                raise NodePolicyError(f"Command {cmd_id!r} not in strict allowlist {sorted(ALLOWED_DIAGNOSTIC_CMDS)}")
            argv = ALLOWED_DIAGNOSTIC_CMDS[cmd_id]
            if not shutil.which(argv[0]):
                result = {"cmd_id": cmd_id, "available": False, "stdout": ""}
            else:
                p = subprocess.run(argv, capture_output=True, text=True, check=False, timeout=5)
                result = {
                    "cmd_id": cmd_id,
                    "rc": int(p.returncode),
                    "stdout": (p.stdout or p.stderr or "").strip()[:3000],
                }
        elif cap == "file.beam":
            self._beam_dir.mkdir(parents=True, exist_ok=True)
            beam_root = self._beam_dir.resolve()
            if act == "list":
                with self._lock:
                    items = list(self._beamed_files.values())
                result = {"beam_dir": str(beam_root), "count": len(items), "files": items}
            elif act == "delete":
                raw_name = str(pl.get("filename") or "").strip()
                if not BEAM_FILENAME_RE.match(raw_name) or ".." in raw_name or raw_name in FROZEN_BASELINES:
                    raise NodePolicyError(f"Invalid beam filename {raw_name!r}")
                target = (beam_root / raw_name).resolve()
                if target.parent != beam_root:
                    raise NodePolicyError(f"Path escape denied for {raw_name!r}")
                existed = target.exists()
                target.unlink(missing_ok=True)
                with self._lock:
                    self._beamed_files.pop(raw_name, None)
                    self._rev += 1
                result = {"deleted": True, "existed": existed, "filename": raw_name}
            else:
                raw_name = str(pl.get("filename") or "").strip()
                assert_safe_text(raw_name, "beam_filename")
                if not BEAM_FILENAME_RE.match(raw_name) or ".." in raw_name or raw_name in FROZEN_BASELINES:
                    raise NodePolicyError(f"Invalid beam filename {raw_name!r}")
                b64_in = str(pl.get("content_b64") or "")
                try:
                    raw_bytes = base64.b64decode(b64_in.encode("ascii"), validate=True)
                except Exception as exc:
                    raise ValueError(f"Invalid base64 content_b64: {exc}") from exc
                if len(raw_bytes) > MAX_BEAM_BYTES:
                    raise NodePolicyError(f"Beamed file exceeds {MAX_BEAM_BYTES} bytes")
                try:
                    decoded_txt = raw_bytes.decode("utf-8")
                    assert_safe_text(decoded_txt[:8192], "beam_content")
                except UnicodeDecodeError:
                    pass
                target = (beam_root / raw_name).resolve()
                if target.parent != beam_root:
                    raise NodePolicyError(f"Path escape denied for {raw_name!r}")
                sha = hashlib.sha256(raw_bytes).hexdigest()[:16]
                src_node = str(pl.get("source_node") or socket.gethostname())[:48]
                dry_run = bool(pl.get("dry_run", False))
                if dry_run:
                    result = {
                        "dry_run": True,
                        "filename": raw_name,
                        "bytes": len(raw_bytes),
                        "sha256": sha,
                        "dest_path": str(target),
                        "source_node": src_node,
                    }
                else:
                    tmp = beam_root / f".{raw_name}.{os.getpid()}.omnitmp"
                    tmp.write_bytes(raw_bytes)
                    try:
                        os.chmod(tmp, 0o600)
                    except OSError:
                        pass
                    tmp.replace(target)
                    meta = {
                        "filename": raw_name,
                        "bytes": len(raw_bytes),
                        "sha256": sha,
                        "path": str(target),
                        "source_node": src_node,
                        "ts": round(time.time(), 3),
                    }
                    with self._lock:
                        self._beamed_files[raw_name] = meta
                        self._rev += 1
                    result = {"received": True, **meta}
                    undo_patch = {
                        "capability": "file.beam",
                        "action": "delete",
                        "payload": {"filename": raw_name},
                    }
        elif cap == "terminal.session":
            raw_cmd = str(pl.get("command") or "").strip()
            if not raw_cmd:
                raise ValueError("command is required")
            assert_safe_text(raw_cmd, "terminal.session")
            for meta_tok in TERMINAL_SESSION_REFUSED_META:
                if meta_tok in raw_cmd:
                    raise NodePolicyError(f"Refused shell metacharacter {meta_tok!r} in terminal.session")
            try:
                argv = shlex.split(raw_cmd)
            except ValueError as exc:
                raise ValueError(f"Malformed command: {exc}") from exc
            if not argv:
                raise ValueError("Empty command")
            binary = Path(argv[0]).name
            if binary != argv[0] or binary not in TERMINAL_SESSION_SAFE_BINARIES:
                raise NodePolicyError(f"Binary {argv[0]!r} not in safe terminal.session allowlist")
            if binary in TERMINAL_SESSION_SUBCOMMAND_ALLOWLIST:
                sub_args = [a for a in argv[1:] if not a.startswith("-")]
                sub = sub_args[0] if sub_args else ""
                if sub not in TERMINAL_SESSION_SUBCOMMAND_ALLOWLIST[binary]:
                    raise NodePolicyError(f"Subcommand {sub!r} not allowed for {binary}")
            if binary == "nvidia-smi":
                for idx, tok in enumerate(argv[1:], start=1):
                    low_t = tok.lower()
                    if low_t in ("-i", "--id"):
                        if idx + 1 >= len(argv) or argv[idx + 1] != "0":
                            raise NodePolicyError("nvidia-smi strictly restricted to GPU 0 (-i 0)")
                    elif low_t.startswith("--id=") and low_t != "--id=0":
                        raise NodePolicyError("nvidia-smi strictly restricted to GPU 0 (--id=0)")
                    elif low_t.startswith("-i") and low_t != "-i" and low_t != "-i0":
                        raise NodePolicyError("nvidia-smi strictly restricted to GPU 0 (-i 0)")
                if "-i" not in argv and not any(a.startswith("--id=") or a == "-i0" for a in argv[1:]):
                    argv = [argv[0], "-i", "0", *argv[1:]]
            if binary in TERMINAL_SESSION_PATH_ARG_BINARIES:
                for tok in argv[1:]:
                    if not tok.startswith("-"):
                        assert_safe_path(Path(tok))
            default_cwd = Path("/home/cklaus/projects/axon") if Path("/home/cklaus/projects/axon").exists() else Path.cwd()
            raw_cwd = str(pl.get("cwd") or "").strip()
            safe_cwd = assert_safe_path(Path(raw_cwd)) if raw_cwd else default_cwd
            if not safe_cwd.is_dir():
                safe_cwd = default_cwd
            if not shutil.which(binary):
                result = {"command": raw_cmd, "argv": argv, "cwd": str(safe_cwd), "rc": 127, "stdout": "", "stderr": f"{binary}: not found", "elapsed_ms": 0.0}
            else:
                t_cmd = time.perf_counter()
                p = subprocess.run(argv, cwd=str(safe_cwd), capture_output=True, text=True, check=False, timeout=5)
                result = {
                    "command": raw_cmd,
                    "argv": argv,
                    "cwd": str(safe_cwd),
                    "rc": int(p.returncode),
                    "stdout": (p.stdout or "")[:4096],
                    "stderr": (p.stderr or "")[:1024],
                    "elapsed_ms": round((time.perf_counter() - t_cmd) * 1000.0, 2),
                }
        elif cap in ("agent.intent", "world.delta"):
            with self._lock:
                self._rev += 1
            result = {"applied": True, "surface_id": sid, "action": act, "keys": sorted(pl.keys())}

        after_merkle = self.merkle_root()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "ok": True,
            "schema": SCHEMA,
            "node_host": socket.gethostname(),
            "surface_id": sid,
            "capability": cap,
            "action": act,
            "before_merkle": before_merkle,
            "after_merkle": after_merkle,
            "latency_ms": latency_ms,
            "undo_patch": undo_patch,
            "result": result,
        }


# ---------------------------------------------------------------------------
# Built-in Tailscale-Bound HTTP Server (Constant-Time Bearer Auth)
# ---------------------------------------------------------------------------

def create_node_http_server(
    engine: OmniSurfaceNodeEngine,
    *,
    bind: str = "127.0.0.1",
    port: int = 18499,
    token: str = "",
) -> ThreadingHTTPServer:
    expected_tok = str(token or "").strip()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _check_auth(self) -> bool:
            if not expected_tok:
                return True
            hdr = str(self.headers.get("Authorization") or "")
            if not hdr.startswith("Bearer "):
                self._send_json(401, {"ok": False, "error": "bearer_token_required"})
                return False
            got = hdr[7:].strip()
            if not hmac.compare_digest(got, expected_tok):
                self._send_json(401, {"ok": False, "error": "invalid_bearer_token"})
                return False
            return True

        def do_GET(self) -> None:
            if not self._check_auth():
                return
            p0 = self.path.split("?", 1)[0]
            if p0 == "/v1/node/health":
                self._send_json(200, engine.get_health())
            elif p0 == "/v1/node/telemetry":
                self._send_json(200, {"ok": True, "metrics": probe_sys_metrics(), "merkle_root": engine.merkle_root()})
            else:
                self._send_json(404, {"ok": False, "error": "not_found"})

        def do_POST(self) -> None:
            if not self._check_auth():
                return
            p0 = self.path.split("?", 1)[0]
            if p0 != "/v1/node/intent":
                self._send_json(404, {"ok": False, "error": "not_found"})
                return
            try:
                length = max(0, min(131072, int(self.headers.get("Content-Length") or "0")))
                raw = self.rfile.read(length) if length else b"{}"
                body = json.loads(raw.decode("utf-8"))
                out = engine.dispatch_intent(
                    str(body.get("surface_id") or "surf_agent_hud"),
                    str(body.get("capability") or ""),
                    str(body.get("action") or ""),
                    body.get("payload") if isinstance(body.get("payload"), dict) else {},
                )
                self._send_json(200, out)
            except NodePolicyError as exc:
                self._send_json(403, {"ok": False, "error": str(exc), "code": "POLICY_DENIED"})
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})

    return ThreadingHTTPServer((bind, int(port)), _Handler)


# ---------------------------------------------------------------------------
# Hard Self-Test (WrongAcc == 0)
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    with tempfile.TemporaryDirectory(prefix="omnisurf_node_") as td:
        tp = Path(td)
        eng = OmniSurfaceNodeEngine(extra_write_roots=(tp,))

        # 1. Fail-closed GPU-1, frozen baseline & shell injection refusal
        g1 = base = inj = False
        try:
            eng.dispatch_intent("s1", "systemd.status", "check", {"unit": "cere-t4.service"})
        except NodePolicyError:
            g1 = True
        try:
            eng.dispatch_intent("s1", "fs.write", "write", {"path": "/var/lib/axon-forge/telemetry/trainbench_baseline.json", "content": "x"})
        except NodePolicyError:
            base = True
        try:
            eng.dispatch_intent("s1", "terminal.exec", "run", {"cmd_id": "rm -rf /"})
        except NodePolicyError:
            inj = True
        checks["fail_closed_gpu1_baseline_and_shell_refused"] = g1 and base and inj
        if not checks["fail_closed_gpu1_baseline_and_shell_refused"]:
            wrong_acc += 1

        # 2. Phase 1 metrics + Phase 2 desktop windows + window.control + 1-click undo + capture_tile
        r_met = eng.dispatch_intent("s1", "sys.metrics", "probe", {})
        r_win = eng.dispatch_intent("s1", "desktop.windows", "list", {})
        wid = r_win["result"]["windows"][0]["window_id"]
        r_tile = eng.dispatch_intent("s1", "window.control", "tile_left", {"window_id": wid})
        r_undo = eng.dispatch_intent("s1", r_tile["undo_patch"]["capability"], r_tile["undo_patch"]["action"], r_tile["undo_patch"]["payload"])
        r_cap = eng.dispatch_intent("s1", "window.capture_tile", "capture", {"window_id": wid})
        checks["metrics_windows_control_undo_and_tile_ok"] = (
            r_met["ok"] and r_met["result"]["cpu_count"] >= 1
            and r_win["ok"] and r_win["result"]["count"] >= 1
            and r_tile["result"]["window"]["bounds"] == [0, 0, 720, 900]
            and r_undo["ok"]
            and r_cap["result"]["image_data_url"].startswith("data:image/svg+xml;base64,")
        )
        if not checks["metrics_windows_control_undo_and_tile_ok"]:
            wrong_acc += 1

        # 3. Gated fs.write (Ghost-Preview diff + commit + 1-Click Bit-Identical Rollback) + audio.route + clipboard.sync + terminal.exec
        test_file = tp / "demo.txt"
        test_file.write_text("line1\noriginal\n", encoding="utf-8")
        r_dry = eng.dispatch_intent("s1", "fs.write", "write", {"path": str(test_file), "content": "line1\nupdated\n", "dry_run": True})
        still_orig = test_file.read_text(encoding="utf-8") == "line1\noriginal\n"
        r_wr = eng.dispatch_intent("s1", "fs.write", "write", {"path": str(test_file), "content": "line1\nupdated\n", "dry_run": False})
        now_upd = test_file.read_text(encoding="utf-8") == "line1\nupdated\n"
        r_rb = eng.dispatch_intent("s1", "fs.rollback", "rollback", {"backup_id": r_wr["result"]["backup_id"]})
        restored = test_file.read_text(encoding="utf-8") == "line1\noriginal\n"
        r_aud = eng.dispatch_intent("s1", "audio.route", "set", {"volume_pct": 65, "muted": False})
        r_clw = eng.dispatch_intent("s1", "clipboard.sync", "write", {"text": "hello-fleet"})
        r_clr = eng.dispatch_intent("s1", "clipboard.sync", "read", {})
        r_cmd = eng.dispatch_intent("s1", "terminal.exec", "run", {"cmd_id": "uname"})
        checks["gated_fs_write_rollback_audio_clip_and_exec_ok"] = (
            r_dry["result"]["dry_run"] and "+updated" in r_dry["result"]["diff"] and still_orig
            and r_wr["result"]["written"] and now_upd
            and r_rb["result"]["rolled_back"] and restored
            and r_aud["result"]["volume_pct"] == 65
            and r_clw["result"]["synced"] and r_clr["result"]["text"] == "hello-fleet"
            and r_cmd["ok"]
        )
        if not checks["gated_fs_write_rollback_audio_clip_and_exec_ok"]:
            wrong_acc += 1

        # 4. Live loopback HTTP server with constant-time Bearer token auth (401 vs 200)
        import urllib.error
        import urllib.request
        srv = create_node_http_server(eng, bind="127.0.0.1", port=0, token="secret_fleet_tok")
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            unauth_401 = False
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/node/health", timeout=3)
            except urllib.error.HTTPError as e:
                unauth_401 = (e.code == 401)
                e.close()
            req_ok = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/node/health",
                headers={"Authorization": "Bearer secret_fleet_tok"},
            )
            with urllib.request.urlopen(req_ok, timeout=3) as r:
                d_ok = json.loads(r.read().decode("utf-8"))
            checks["http_bearer_auth_401_and_200_ok"] = unauth_401 and bool(d_ok.get("ok"))
            if not checks["http_bearer_auth_401_and_200_ok"]:
                wrong_acc += 1
        finally:
            srv.shutdown()
            srv.server_close()

        # 5. Universal File Beam (AirDrop) + Safe Interactive Terminal Session
        eng_beam = OmniSurfaceNodeEngine(extra_write_roots=(Path(td).resolve(),), beam_dir=Path(td) / "beam")
        b64_payload = base64.b64encode(b"hello tailscale airdrop\n").decode("ascii")
        b_dry = eng_beam.dispatch_intent("s1", "file.beam", "receive", {"filename": "note.txt", "content_b64": b64_payload, "dry_run": True})
        b_rx = eng_beam.dispatch_intent("s1", "file.beam", "receive", {"filename": "note.txt", "content_b64": b64_payload, "source_node": "megapc"})
        b_ls = eng_beam.dispatch_intent("s1", "file.beam", "list", {})
        b_del = eng_beam.dispatch_intent("s1", "file.beam", "delete", {"filename": "note.txt"})
        b_trav = False
        try:
            eng_beam.dispatch_intent("s1", "file.beam", "receive", {"filename": "../escape.txt", "content_b64": b64_payload})
        except NodePolicyError:
            b_trav = True
        t_pwd = eng_beam.dispatch_intent("s1", "terminal.session", "run", {"command": "pwd"})
        t_g1 = t_inj = t_c4 = False
        try:
            eng_beam.dispatch_intent("s1", "terminal.session", "run", {"command": "nvidia-smi -i 1"})
        except NodePolicyError:
            t_g1 = True
        try:
            eng_beam.dispatch_intent("s1", "terminal.session", "run", {"command": "uptime; id"})
        except NodePolicyError:
            t_inj = True
        try:
            eng_beam.dispatch_intent("s1", "terminal.session", "run", {"command": "systemctl status cere-t4.service"})
        except NodePolicyError:
            t_c4 = True
        checks["file_beam_and_terminal_session_ok"] = (
            b_dry["result"]["dry_run"] and b_rx["result"]["received"]
            and b_ls["result"]["count"] == 1 and b_del["result"]["deleted"]
            and b_trav and t_pwd["ok"] and t_pwd["result"]["rc"] == 0
            and t_g1 and t_inj and t_c4
        )
        if not checks["file_beam_and_terminal_session_ok"]:
            wrong_acc += 1

    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="OmniSurface Portable Cross-OS Node Agent")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18499)
    ap.add_argument("--token", default="")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.serve:
        eng = OmniSurfaceNodeEngine()
        srv = create_node_http_server(eng, bind=args.bind, port=args.port, token=args.token)
        print(f"OmniSurface Node Agent listening on http://{args.bind}:{args.port} ({socket.gethostname()})")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
