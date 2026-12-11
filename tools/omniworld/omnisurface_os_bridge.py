#!/usr/bin/env python3
"""OmniSurface Stage 1 Host OS Capability Bus + AxonWire AF_UNIX Socket Bridge.

Connects OmniSurface UI directly to the Linux host OS with zero kernel risk:
  1. `OSCapabilityPolicy`: fail-closed allowlisted capability gate unconditionally
     denying GPU 1 (`cuda:1`, `gpu1`, `cere-t4`, `:18307`, `:18308`, `prod-t4`),
     frozen baselines, Holdout-B, destructive commands, and credential files.
  2. `SystemAdapter`: capability-scoped `fs.read` (<= 32 KiB), `proc.list` (`/proc`),
     `systemd.status`, and `docker.ps` (automatically filtering out GPU-1 prod containers).
  3. `DesktopAudioAdapter`: probes live Wayland/X11 session, AT-SPI2 accessibility bus,
     and PipeWire/PulseAudio sinks with deterministic virtual-surface fallback when headless.
  4. `SurfaceRegistry` + `OmniSurfaceOSBridge`: maintains typed OmniSurface windows
     with deterministic SHA-256 Merkle root and compact `< 5 KB` delta diffs in `< 5 ms`.
  5. `AxonWireUnixServer`: lightweight non-blocking `AF_UNIX` newline-JSON socket bus
     routing typed `SurfaceIntent` messages directly into `OmniSurfaceOSBridge.dispatch_intent`.

HARD SAFETY: GPU 0 / CPU ONLY.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import select
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

SCHEMA = "axon.omniworld.omnisurface_os_bridge/1"

ALLOWED_CAPABILITIES: frozenset[str] = frozenset({
    "fs.read",
    "proc.list",
    "systemd.status",
    "docker.ps",
    "audio.pipewire",
    "desktop.surfaces",
    "agent.intent",
    "world.delta",
})

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", ":18307", ":18308", "prod-t4", "cuda1",
)
FROZEN_BASELINES: tuple[str, ...] = (
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
)
FORBIDDEN_DESTRUCTIVE_TOKENS: tuple[str, ...] = (
    "rm -rf", "mkfs", "dd if=", ":/dev/sd", "shutdown -h", "reboot",
)
FORBIDDEN_SENSITIVE_PATHS: tuple[str, ...] = (
    "/etc/shadow", "/etc/gshadow", ".ssh/id_", ".aws/credentials", ".kube/config",
)
_HOLDOUT_B_RE = re.compile(r"holdout[\s_-]*b(?![a-z0-9])", re.IGNORECASE)

MAX_FS_READ_BYTES = 32768
DEFAULT_UNIX_SOCKET = "/tmp/axon_omnisurface_bus.sock"


class OSPolicyError(PermissionError):
    """Raised when an OmniSurface OS intent violates capability or host-safety policy."""


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# 1. Fail-Closed Capability & Host-Safety Policy Gate
# ---------------------------------------------------------------------------

class OSCapabilityPolicy:
    """Fail-closed capability gate enforcing GPU-1 isolation, frozen baselines, and OS hygiene."""

    def __init__(self, allowed_caps: frozenset[str] = ALLOWED_CAPABILITIES) -> None:
        self.allowed_caps = frozenset(allowed_caps)

    def _scan_text(self, text: str, context: str) -> None:
        low = text.lower()
        for tok in FORBIDDEN_GPU1_TOKENS:
            if tok in low:
                raise OSPolicyError(f"Denied GPU-1 / prod-t4 reference in {context}: matched {tok!r}")
        for base in FROZEN_BASELINES:
            if base in low:
                raise OSPolicyError(f"Denied frozen baseline reference in {context}: matched {base!r}")
        if _HOLDOUT_B_RE.search(text):
            raise OSPolicyError(f"Denied Holdout-B reference in {context}")
        for tok in FORBIDDEN_DESTRUCTIVE_TOKENS:
            if tok in low:
                raise OSPolicyError(f"Denied destructive token in {context}: matched {tok!r}")
        for tok in FORBIDDEN_SENSITIVE_PATHS:
            if tok in low:
                raise OSPolicyError(f"Denied sensitive path in {context}: matched {tok!r}")

    def _scan_recursive(self, val: Any, context: str) -> None:
        if val is None:
            return
        if isinstance(val, str):
            self._scan_text(val, context)
        elif isinstance(val, (list, tuple, set)):
            for i, item in enumerate(val):
                self._scan_recursive(item, f"{context}[{i}]")
        elif isinstance(val, dict):
            for k, v in val.items():
                self._scan_text(str(k), f"{context}.key")
                self._scan_recursive(v, f"{context}.{k}")

    def validate(self, capability: str, action: str, payload: dict[str, Any] | None = None) -> None:
        if capability not in self.allowed_caps:
            raise OSPolicyError(f"Capability {capability!r} is not in allowlist {sorted(self.allowed_caps)}")
        self._scan_text(str(action), "action")
        if payload:
            self._scan_recursive(payload, "payload")


# ---------------------------------------------------------------------------
# 2. Host OS Adapters (System/FS/Docker/Systemd + Wayland/X11/AT-SPI2/PipeWire)
# ---------------------------------------------------------------------------

class SystemAdapter:
    """Safe, bounded host OS introspection adapter (read-only)."""

    def __init__(self, policy: OSCapabilityPolicy) -> None:
        self.policy = policy

    def read_file(self, path: str, max_bytes: int = MAX_FS_READ_BYTES) -> dict[str, Any]:
        self.policy._scan_text(path, "fs.read.path")
        resolved = Path(path).expanduser().resolve()
        self.policy._scan_text(str(resolved), "fs.read.resolved_path")
        if not resolved.exists() or not resolved.is_file():
            raise FileNotFoundError(f"File not found: {resolved}")
        limit = max(1, min(int(max_bytes), MAX_FS_READ_BYTES))
        data = resolved.read_bytes()[:limit]
        return {
            "path": str(resolved),
            "bytes": len(data),
            "truncated": resolved.stat().st_size > limit,
            "content": data.decode("utf-8", errors="replace"),
        }

    def list_processes(self, limit: int = 20) -> list[dict[str, Any]]:
        cap = max(1, min(int(limit), 100))
        procs: list[dict[str, Any]] = []
        proc_dir = Path("/proc")
        if not proc_dir.exists():
            return procs
        for entry in proc_dir.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                comm = (entry / "comm").read_text(encoding="utf-8", errors="replace").strip()
                cmdline = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()
            except OSError:
                continue
            # Never expose GPU-1 prod process details
            low = (comm + " " + cmdline).lower()
            if any(tok in low for tok in FORBIDDEN_GPU1_TOKENS):
                continue
            procs.append({"pid": int(entry.name), "comm": comm, "cmdline": cmdline[:140]})
            if len(procs) >= cap:
                break
        return procs

    def systemd_status(self, unit: str) -> dict[str, Any]:
        self.policy._scan_text(unit, "systemd.unit")
        if not re.fullmatch(r"[a-zA-Z0-9_.@-]+", unit):
            raise OSPolicyError(f"Invalid systemd unit name: {unit!r}")
        if not shutil.which("systemctl"):
            return {"unit": unit, "active": "unavailable", "ok": False}
        proc = subprocess.run(
            ["systemctl", "is-active", unit],
            capture_output=True, text=True, check=False, timeout=5,
        )
        state = (proc.stdout or proc.stderr or "").strip() or "unknown"
        return {"unit": unit, "state": state, "active": state == "active", "ok": True}

    def docker_ps(self) -> list[dict[str, Any]]:
        if not shutil.which("docker"):
            return []
        proc = subprocess.run(
            ["docker", "ps", "--format", "{{.Names}}\t{{.Status}}\t{{.Image}}"],
            capture_output=True, text=True, check=False, timeout=5,
        )
        if proc.returncode != 0:
            return []
        out: list[dict[str, Any]] = []
        for line in proc.stdout.splitlines():
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            name, status, image = parts[0], parts[1], parts[2]
            low = (name + " " + image).lower()
            if any(tok in low for tok in FORBIDDEN_GPU1_TOKENS):
                continue
            out.append({"name": name, "status": status, "image": image})
        return out


class DesktopAudioAdapter:
    """Probes live Wayland/X11 display, AT-SPI2 accessibility bus, and PipeWire/PulseAudio."""

    def probe_desktop(self) -> dict[str, Any]:
        wayland = os.environ.get("WAYLAND_DISPLAY", "").strip()
        x11 = os.environ.get("DISPLAY", "").strip()
        xdg_rt = os.environ.get("XDG_RUNTIME_DIR", "").strip()
        atspi_bus = bool(os.environ.get("AT_SPI_BUS_ADDRESS") or (xdg_rt and (Path(xdg_rt) / "at-spi").exists()))
        headless = not (wayland or x11)
        return {
            "wayland_display": wayland or None,
            "x11_display": x11 or None,
            "at_spi2_available": atspi_bus,
            "headless": headless,
            "mode": "virtual_omnisurface_fallback" if headless else "live_desktop_session",
        }

    def probe_audio(self) -> dict[str, Any]:
        backend = "virtual_pipewire_fallback"
        sinks: list[str] = []
        for tool, args in (("wpctl", ["wpctl", "status"]), ("pactl", ["pactl", "list", "short", "sinks"])):
            if shutil.which(tool):
                proc = subprocess.run(args, capture_output=True, text=True, check=False, timeout=4)
                if proc.returncode == 0 and proc.stdout.strip():
                    backend = "pipewire" if tool == "wpctl" else "pulseaudio"
                    sinks = [ln.strip()[:120] for ln in proc.stdout.splitlines()[:10] if ln.strip()]
                    break
        if not sinks:
            sinks = ["virtual://omnisurface-stereo-0 (48kHz)"]
        return {"backend": backend, "sinks": sinks, "sink_count": len(sinks)}


# ---------------------------------------------------------------------------
# 3. Surface Registry + Merkle Scene Graph + OmniSurfaceOSBridge
# ---------------------------------------------------------------------------

@dataclass
class SurfaceNode:
    surface_id: str
    kind: str  # "webgpu_3dgs", "wayland_app", "terminal", "media_player", "agent_hud"
    title: str
    bounds: tuple[int, int, int, int] = (0, 0, 1280, 720)
    z_index: int = 0
    capabilities: list[str] = field(default_factory=lambda: ["agent.intent", "world.delta"])
    state: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "surface_id": self.surface_id,
            "kind": self.kind,
            "title": self.title,
            "bounds": list(self.bounds),
            "z_index": self.z_index,
            "capabilities": sorted(self.capabilities),
            "state": self.state,
        }


class SurfaceRegistry:
    """Thread-safe Merkle-versioned registry of live OmniSurface windows & embedded OS surfaces."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._surfaces: dict[str, SurfaceNode] = {}
        self._rev = 0
        self.register(SurfaceNode("surf_3d_world", "webgpu_3dgs", "CereWorld 3D Viewport", (0, 0, 1280, 720), 0))
        self.register(SurfaceNode("surf_agent_hud", "agent_hud", "CerePack v3.1 Co-Pilot", (24, 24, 420, 260), 10))
        self.register(SurfaceNode("surf_media", "media_player", "Cinema Studio Player", (840, 24, 416, 260), 5))

    def register(self, node: SurfaceNode) -> str:
        with self._lock:
            self._surfaces[node.surface_id] = node
            self._rev += 1
            return self.merkle_root()

    def list_surfaces(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._surfaces[k].to_dict() for k in sorted(self._surfaces)]

    def merkle_root(self) -> str:
        with self._lock:
            leaves = [
                _sha256_json(self._surfaces[k].to_dict())
                for k in sorted(self._surfaces)
            ]
            return _sha256_json({"rev": self._rev, "leaves": leaves})

    def apply_patch(self, surface_id: str, patch: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
        with self._lock:
            before = self.merkle_root()
            if surface_id not in self._surfaces:
                self._surfaces[surface_id] = SurfaceNode(surface_id, "agent_hud", surface_id)
            node = self._surfaces[surface_id]
            changed: dict[str, Any] = {}
            for k, v in patch.items():
                if k == "bounds" and isinstance(v, (list, tuple)) and len(v) == 4:
                    node.bounds = (int(v[0]), int(v[1]), int(v[2]), int(v[3]))
                    changed["bounds"] = list(node.bounds)
                elif k == "z_index":
                    node.z_index = int(v)
                    changed["z_index"] = node.z_index
                elif k == "title":
                    node.title = str(v)[:120]
                    changed["title"] = node.title
                else:
                    node.state[str(k)] = v
                    changed[str(k)] = v
            self._rev += 1
            after = self.merkle_root()
            delta = {"rev": self._rev, "surface_id": surface_id, "changed": changed}
            return before, after, delta


class OmniSurfaceOSBridge:
    """Unified Stage-1 Host OS Bridge + Stage-2 Native Compositor Protocol descriptor."""

    def __init__(self) -> None:
        self.policy = OSCapabilityPolicy()
        self.system = SystemAdapter(self.policy)
        self.desktop_audio = DesktopAudioAdapter()
        self.registry = SurfaceRegistry()

    def dispatch_intent(
        self,
        surface_id: str,
        capability: str,
        action: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        pl = dict(payload or {})
        self.policy._scan_text(str(surface_id), "surface_id")
        self.policy.validate(capability, action, pl)

        result: Any = {}
        patch: dict[str, Any] = {"last_capability": capability, "last_action": action}

        if capability == "fs.read":
            result = self.system.read_file(str(pl.get("path", "")), int(pl.get("max_bytes", MAX_FS_READ_BYTES)))
            patch["last_read_path"] = result["path"]
        elif capability == "proc.list":
            procs = self.system.list_processes(int(pl.get("limit", 15)))
            result = {"count": len(procs), "processes": procs}
            patch["proc_count"] = len(procs)
        elif capability == "systemd.status":
            result = self.system.systemd_status(str(pl.get("unit", "axon-fusen-router.service")))
            patch["unit_state"] = result.get("state")
        elif capability == "docker.ps":
            containers = self.system.docker_ps()
            result = {"count": len(containers), "containers": containers}
            patch["docker_count"] = len(containers)
        elif capability == "desktop.surfaces":
            desk = self.desktop_audio.probe_desktop()
            result = {"desktop": desk, "surfaces": self.registry.list_surfaces()}
            patch["desktop_mode"] = desk["mode"]
        elif capability == "audio.pipewire":
            aud = self.desktop_audio.probe_audio()
            result = aud
            patch["audio_backend"] = aud["backend"]
        elif capability in ("agent.intent", "world.delta"):
            # Pure in-memory / agent / world state mutation (< 5 ms)
            patch.update(pl)
            result = {"applied": True, "action": action, "keys": sorted(pl.keys())}

        before, after, delta = self.registry.apply_patch(surface_id, patch)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "schema": SCHEMA,
            "ok": True,
            "surface_id": surface_id,
            "capability": capability,
            "action": action,
            "before_merkle": before,
            "after_merkle": after,
            "delta": delta,
            "delta_bytes": len(json.dumps(delta, separators=(",", ":")).encode("utf-8")),
            "latency_ms": latency_ms,
            "result": result,
        }

    def get_status(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "ok": True,
            "stage1_host_bridge": {
                "active": True,
                "allowed_capabilities": sorted(self.policy.allowed_caps),
                "gpu1_isolation": "hard_denied",
                "desktop": self.desktop_audio.probe_desktop(),
                "audio": self.desktop_audio.probe_audio(),
            },
            "stage2_native_compositor": {
                "crate": "crates/axon-gfx-mock/src/omnisurface_compositor.rs",
                "protocol": "Wayland/DRM-KMS + Merkle Scene Graph + Forge-Safe Slab Handles",
                "renderer_backend": "axon-gfx (wgpu / Vulkan)",
                "capability_grants": ["ReadScene", "WriteLayout", "InjectInput", "AudioRoute", "DrmScanout", "AgentControl"],
            },
            "surface_count": len(self.registry.list_surfaces()),
            "merkle_root": self.registry.merkle_root(),
        }


# ---------------------------------------------------------------------------
# 4. AxonWire AF_UNIX Newline-JSON Capability Bus Server
# ---------------------------------------------------------------------------

class AxonWireUnixServer:
    """Lightweight non-blocking AF_UNIX newline-JSON server routing intents to OmniSurfaceOSBridge."""

    def __init__(self, bridge: OmniSurfaceOSBridge, socket_path: str = DEFAULT_UNIX_SOCKET) -> None:
        self.bridge = bridge
        self.socket_path = Path(socket_path)
        self._sock: socket.socket | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> Path:
        if self.socket_path.exists():
            self.socket_path.unlink()
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(self.socket_path))
        os.chmod(self.socket_path, 0o600)
        srv.listen(16)
        srv.setblocking(False)
        self._sock = srv
        self._stop.clear()
        self._thread = threading.Thread(target=self._serve_loop, name="axonwire-unix-bus", daemon=True)
        self._thread.start()
        return self.socket_path

    def _serve_loop(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                rlist, _, _ = select.select([self._sock], [], [], 0.05)
            except (OSError, ValueError):
                break
            if not rlist:
                continue
            try:
                conn, _ = self._sock.accept()
            except OSError:
                continue
            with conn:
                conn.settimeout(2.0)
                try:
                    raw = b""
                    while b"\n" not in raw and len(raw) < 65536:
                        chunk = conn.recv(4096)
                        if not chunk:
                            break
                        raw += chunk
                    msg = json.loads(raw.decode("utf-8").strip())
                    resp = self.bridge.dispatch_intent(
                        surface_id=str(msg.get("surface_id") or "surf_agent_hud"),
                        capability=str(msg.get("capability") or ""),
                        action=str(msg.get("action") or ""),
                        payload=msg.get("payload") if isinstance(msg.get("payload"), dict) else {},
                    )
                except OSPolicyError as exc:
                    resp = {"ok": False, "error": str(exc), "code": "POLICY_DENIED"}
                except Exception as exc:
                    resp = {"ok": False, "error": str(exc), "code": "BAD_REQUEST"}
                try:
                    conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
                except OSError:
                    pass

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self.socket_path.exists():
            try:
                self.socket_path.unlink()
            except OSError:
                pass

    def __enter__(self) -> "AxonWireUnixServer":
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop()


def send_unix_intent(socket_path: Path, intent: dict[str, Any], timeout_s: float = 2.0) -> dict[str, Any]:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as cli:
        cli.settimeout(timeout_s)
        cli.connect(str(socket_path))
        cli.sendall((json.dumps(intent) + "\n").encode("utf-8"))
        raw = b""
        while b"\n" not in raw and len(raw) < 65536:
            chunk = cli.recv(4096)
            if not chunk:
                break
            raw += chunk
    return json.loads(raw.decode("utf-8").strip())


# ---------------------------------------------------------------------------
# 5. Deterministic Self-Test (WrongAcc == 0) + CLI
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    bridge = OmniSurfaceOSBridge()
    checks: dict[str, bool] = {}

    # (a) Hard safety refusals
    denied_cases = [
        ("gpu1_service", "systemd.status", "check", {"unit": "cere-t4.service"}),
        ("gpu1_port", "agent.intent", "call", {"url": "http://127.0.0.1:18307/v1"}),
        ("frozen_baseline", "fs.read", "open", {"path": "/var/lib/axon-forge/telemetry/trainbench_baseline.json"}),
        ("destructive_rm", "agent.intent", "exec", {"cmd": "rm -rf /tmp/foo"}),
        ("unknown_cap", "kernel.raw_write", "poke", {}),
    ]
    all_denied = True
    for label, cap, act, pl in denied_cases:
        try:
            bridge.dispatch_intent("surf_agent_hud", cap, act, pl)
            all_denied = False
        except OSPolicyError:
            pass
    checks["policy_refuses_gpu1_baselines_destructive"] = all_denied

    # (b) Safe fs.read + proc.list + desktop/audio probe
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        tf.write("hello omnisurface os bridge\n")
        tmp_txt = Path(tf.name)
    try:
        r_fs = bridge.dispatch_intent("surf_agent_hud", "fs.read", "open", {"path": str(tmp_txt)})
        checks["fs_read_ok"] = r_fs["ok"] and "hello omnisurface" in r_fs["result"]["content"]
    finally:
        tmp_txt.unlink(missing_ok=True)

    r_proc = bridge.dispatch_intent("surf_agent_hud", "proc.list", "scan", {"limit": 5})
    checks["proc_list_ok"] = r_proc["ok"] and r_proc["result"]["count"] > 0

    r_desk = bridge.dispatch_intent("surf_3d_world", "desktop.surfaces", "probe")
    r_aud = bridge.dispatch_intent("surf_media", "audio.pipewire", "probe")
    checks["desktop_and_audio_probe_ok"] = r_desk["ok"] and r_aud["ok"] and r_aud["result"]["sink_count"] >= 1

    # (c) Fast typed agent.intent updates Merkle root with compact delta (< 5 KB, < 50 ms)
    r_int = bridge.dispatch_intent(
        "surf_3d_world", "agent.intent", "set_camera",
        {"camera_yaw": 42.0, "zoom": 1.35, "bounds": [0, 0, 1280, 720]},
    )
    checks["intent_merkle_delta_fast"] = (
        r_int["ok"]
        and r_int["before_merkle"] != r_int["after_merkle"]
        and r_int["delta_bytes"] < 5120
        and r_int["latency_ms"] < 50.0
    )

    # (d) Live AF_UNIX AxonWire socket round-trip
    with tempfile.TemporaryDirectory(prefix="axon_omni_bus_") as tmpd:
        sock_path = Path(tmpd) / "bus.sock"
        with AxonWireUnixServer(bridge, str(sock_path)):
            u_ok = send_unix_intent(sock_path, {
                "surface_id": "surf_agent_hud",
                "capability": "world.delta",
                "action": "focus_window",
                "payload": {"z_index": 20, "focused": True},
            })
            u_deny = send_unix_intent(sock_path, {
                "surface_id": "surf_agent_hud",
                "capability": "systemd.status",
                "action": "check",
                "payload": {"unit": "cere-t4.service"},
            })
        checks["unix_socket_roundtrip_ok"] = (
            bool(u_ok.get("ok"))
            and u_ok["before_merkle"] != u_ok["after_merkle"]
            and (not u_deny.get("ok"))
            and u_deny.get("code") == "POLICY_DENIED"
        )

    wrong_acc = sum(1 for ok in checks.values() if not ok)
    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "intent_latency_ms": r_int["latency_ms"],
        "merkle_root": bridge.registry.merkle_root(),
        "checks": checks,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="OmniSurface Stage 1 Host OS Capability Bus (GPU 0 only)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        out = run_self_test()
        print(json.dumps(out, indent=2))
        return 0 if out["self_test_pass"] else 1
    bridge = OmniSurfaceOSBridge()
    print(json.dumps(bridge.get_status(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
