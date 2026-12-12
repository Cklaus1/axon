#!/usr/bin/env python3
"""OmniSurface Tailscale Fleet Hub, Multi-Machine Federation & LoopGate Intent Compiler.

Turns OmniSurface into a UI-level multi-computer OS mesh across your entire Tailscale fleet:
  1. Auto-discovers live Tailscale peers (`tailscale status --json`: `gpumaster`, `megapc`,
     `evo`, `evo-dev`, `wsl-chris`, etc.) and probes paired remote `omnisurface_node_agent` nodes.
  2. Routes typed intents (`sys.metrics`, `desktop.windows`, `window.control`, `window.capture_tile`,
     `fs.read`, `fs.write`, `fs.rollback`, `proc.list`, `systemd.status`, `docker.ps`,
     `audio.route`, `clipboard.sync`, `terminal.exec`) to:
       - `gpumaster` / `local` -> native local `OmniSurfaceNodeEngine` (< 3 ms)
       - `<remote_node>`       -> signed Bearer HTTP proxy over Tailscale (`http://<ip>:18499/v1/node/intent`)
       - `all`                 -> fan-out across local + all connected remote fleet agents
  3. LoopGate `:18520` LLM Intent Compiler (`compile_intent_with_loopgate`): turns natural language
     goals into real multi-step typed Semantic Action Graphs with Ghost-Preview & 1-Click Undo
     (with deterministic sub-millisecond fallback).
  4. Fleet-wide Clipboard History (`Win+V`, last 20 items), Saved Snap Layouts / Mission Workspaces,
     and live SSE telemetry snapshots (strictly GPU 0 ONLY; GPU 1 unconditionally hard-denied).

Strictly CPU/GPU-0 only. Hard-refuses GPU-1 tokens and frozen baseline files.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import html
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from omnisurface_node_agent import (  # type: ignore[import-not-found]
    ALLOWED_CAPABILITIES,
    NodePolicyError,
    OmniSurfaceNodeEngine,
    assert_safe_path,
    assert_safe_text,
    create_node_http_server,
    probe_sys_metrics,
)

SCHEMA = "axon.omniworld.omnisurface_fleet_hub/1"
DEFAULT_STATE_DIR = Path("/var/lib/axon-forge/omnisurface")
DEFAULT_AGENT_PORT = 18499
PUBLIC_AGENT_URL = "https://gpumaster.tail6765ef.ts.net/v1/omnisurface/fleet/agent.py"

DEFAULT_MISSION_WORKSPACES: list[dict[str, Any]] = [
    {
        "id": "ws_rsi_ops",
        "name": "GPU-0 & RSI Ops",
        "layout": "split_3col",
        "pinned_intents": [
            {"capability": "sys.metrics", "action": "probe", "payload": {}, "label": "GPU-0 & Host Telemetry"},
            {"capability": "systemd.status", "action": "check", "payload": {"unit": "axon-fusen-router.service"}, "label": "Router Service"},
            {"capability": "proc.list", "action": "list", "payload": {"limit": 10}, "label": "Active Processes"},
        ],
    },
    {
        "id": "ws_desktop_vnc",
        "name": "UI-Level Desktop Mirror",
        "layout": "focus_main",
        "pinned_intents": [
            {"capability": "desktop.windows", "action": "list", "payload": {}, "label": "Native Desktop Windows"},
            {"capability": "audio.route", "action": "probe", "payload": {}, "label": "Audio Sinks"},
            {"capability": "clipboard.sync", "action": "read", "payload": {}, "label": "Shared Clipboard"},
        ],
    },
    {
        "id": "ws_all_fleet",
        "name": "All-Fleet Command",
        "layout": "grid_fleet",
        "pinned_intents": [
            {"capability": "sys.metrics", "action": "probe", "payload": {}, "label": "Fleet Metrics"},
            {"capability": "docker.ps", "action": "list", "payload": {}, "label": "Fleet Containers"},
        ],
    },
]


class OmniSurfaceFleetHub:
    def __init__(self, state_dir: Path | None = None) -> None:
        self.state_dir = assert_safe_path(Path(state_dir or DEFAULT_STATE_DIR))
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.config_path = assert_safe_path(self.state_dir / "fleet_nodes.json")
        self._lock = threading.RLock()
        self.local_host = socket.gethostname()
        self.local_engine = OmniSurfaceNodeEngine()
        self._data: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        if self.config_path.exists():
            try:
                raw = json.loads(self.config_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and raw.get("fleet_token"):
                    raw.setdefault("nodes", {})
                    raw.setdefault("clipboard_history", [])
                    raw.setdefault("workspaces", copy.deepcopy(DEFAULT_MISSION_WORKSPACES))
                    return raw
            except (OSError, ValueError):
                pass
        init = {
            "schema": SCHEMA,
            "fleet_token": secrets.token_hex(24),
            "nodes": {},
            "clipboard_history": [],
            "workspaces": copy.deepcopy(DEFAULT_MISSION_WORKSPACES),
        }
        self._data = init
        self._save_locked()
        return init

    def _save_locked(self) -> None:
        assert_safe_path(self.config_path)
        tmp = self.config_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._data, indent=2, sort_keys=True), encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        tmp.replace(self.config_path)

    def _probe_remote_health(self, ip: str, port: int, timeout_s: float = 0.65) -> dict[str, Any] | None:
        url = assert_safe_text(f"http://{ip}:{int(port)}/v1/node/health", "remote_url")
        tok = str(self._data.get("fleet_token") or "")
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}"} if tok else {})
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            return None

    def register_node(self, node_id: str, ip: str, port: int = DEFAULT_AGENT_PORT, os_name: str = "linux") -> dict[str, Any]:
        nid = assert_safe_text(str(node_id or "").strip(), "node_id")[:48]
        sip = assert_safe_text(str(ip or "").strip(), "ip")[:64]
        if not nid or not sip:
            raise ValueError("node_id and ip are required")
        with self._lock:
            self._data.setdefault("nodes", {})[nid] = {
                "node_id": nid,
                "ip": sip,
                "port": max(1024, min(65535, int(port))),
                "os": str(os_name or "linux")[:24],
                "registered_at": round(time.time(), 3),
            }
            self._save_locked()
        return {"ok": True, "node": copy.deepcopy(self._data["nodes"][nid])}

    def _discover_tailscale_peers(self) -> list[dict[str, Any]]:
        peers: list[dict[str, Any]] = []
        if not shutil.which("tailscale"):
            return peers
        try:
            proc = subprocess.run(["tailscale", "status", "--json"], capture_output=True, text=True, check=False, timeout=3)
            if proc.returncode != 0 or not proc.stdout.strip():
                return peers
            d = json.loads(proc.stdout)
            self_n = d.get("Self") or {}
            self_ips = self_n.get("TailscaleIPs") or ["127.0.0.1"]
            peers.append({
                "node_id": str(self_n.get("HostName") or self.local_host),
                "os": str(self_n.get("OS") or "linux"),
                "tailscale_ip": str(self_ips[0]),
                "online": True,
                "is_self": True,
                "agent_port": DEFAULT_AGENT_PORT,
                "agent_status": "local_native",
            })
            seen = {peers[0]["node_id"]}
            for _, v in (d.get("Peer") or {}).items():
                hn = str(v.get("HostName") or "").strip()
                if not hn:
                    continue
                os_n = str(v.get("OS") or "unknown")
                nid = hn if hn not in seen else f"{hn}-{os_n}"
                seen.add(nid)
                ips = v.get("TailscaleIPs") or [""]
                peers.append({
                    "node_id": nid,
                    "hostname": hn,
                    "os": os_n,
                    "tailscale_ip": str(ips[0]),
                    "online": bool(v.get("Online", False)),
                    "is_self": False,
                    "agent_port": DEFAULT_AGENT_PORT,
                    "agent_status": "tailscale_online_unpaired" if v.get("Online") else "offline",
                })
        except Exception:
            pass
        return peers

    def discover_fleet(self, *, probe_agents: bool = True) -> dict[str, Any]:
        ts_peers = self._discover_tailscale_peers()
        by_id: dict[str, dict[str, Any]] = {p["node_id"]: p for p in ts_peers}
        if self.local_host not in by_id and not any(p.get("is_self") for p in by_id.values()):
            by_id[self.local_host] = {
                "node_id": self.local_host,
                "os": "linux",
                "tailscale_ip": "127.0.0.1",
                "online": True,
                "is_self": True,
                "agent_port": DEFAULT_AGENT_PORT,
                "agent_status": "local_native",
            }
        with self._lock:
            manual = copy.deepcopy(self._data.get("nodes") or {})
            tok_prefix = str(self._data.get("fleet_token") or "")[:6]
            clip_hist = list(self._data.get("clipboard_history") or [])[:20]
            workspaces = copy.deepcopy(self._data.get("workspaces") or DEFAULT_MISSION_WORKSPACES)

        for nid, rec in manual.items():
            if nid not in by_id:
                by_id[nid] = {
                    "node_id": nid,
                    "os": rec.get("os", "linux"),
                    "tailscale_ip": rec.get("ip", ""),
                    "online": True,
                    "is_self": False,
                    "agent_port": int(rec.get("port", DEFAULT_AGENT_PORT)),
                    "agent_status": "registered",
                }
            else:
                by_id[nid]["tailscale_ip"] = rec.get("ip") or by_id[nid]["tailscale_ip"]
                by_id[nid]["agent_port"] = int(rec.get("port", DEFAULT_AGENT_PORT))

        nodes_out: list[dict[str, Any]] = []
        for nid, n in by_id.items():
            if not n.get("is_self") and n.get("online") and probe_agents and n.get("tailscale_ip"):
                h = self._probe_remote_health(n["tailscale_ip"], int(n.get("agent_port", DEFAULT_AGENT_PORT)), timeout_s=0.35)
                if h and h.get("ok"):
                    n["agent_status"] = "agent_connected"
                    n["remote_merkle"] = str(h.get("merkle_root") or "")[:12]
                    n["window_count"] = int(h.get("window_count", 0))
            nodes_out.append(n)

        nodes_out.sort(key=lambda x: (not x.get("is_self"), not x.get("online"), x.get("node_id", "")))
        return {
            "ok": True,
            "schema": SCHEMA,
            "self_node": self.local_host,
            "online_count": sum(1 for n in nodes_out if n.get("online")),
            "total_nodes": len(nodes_out),
            "nodes": nodes_out,
            "token_hint": f"{tok_prefix}...",
            "join_commands": {
                "linux_macos": f"curl -sS {PUBLIC_AGENT_URL} | python3 - --serve --bind 0.0.0.0 --port {DEFAULT_AGENT_PORT} --token <FLEET_TOKEN>",
                "windows_powershell": f"irm {PUBLIC_AGENT_URL} | python - --serve --bind 0.0.0.0 --port {DEFAULT_AGENT_PORT} --token <FLEET_TOKEN>",
            },
            "clipboard_history": clip_hist,
            "workspaces": workspaces,
        }

    def add_clipboard_entry(self, text: str, source_node: str = "") -> dict[str, Any]:
        clean = assert_safe_text(str(text or "").strip()[:2048], "clipboard")
        if not clean:
            return {"ok": False, "error": "empty_clipboard"}
        item = {
            "id": "clip_" + hashlib.sha256(f"{clean}:{time.time_ns()}".encode("utf-8")).hexdigest()[:8],
            "text": html.escape(clean, quote=True),
            "raw_len": len(clean),
            "source_node": html.escape(str(source_node or self.local_host)[:32], quote=True),
            "ts": round(time.time(), 3),
        }
        with self._lock:
            hist = self._data.setdefault("clipboard_history", [])
            hist.insert(0, item)
            self._data["clipboard_history"] = hist[:20]
            self._save_locked()
        return {"ok": True, "item": item}

    def dispatch_fleet_intent(
        self,
        target_node: str,
        surface_id: str,
        capability: str,
        action: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        tgt = assert_safe_text(str(target_node or self.local_host).strip() or self.local_host, "target_node")
        cap = assert_safe_text(str(capability or "").strip().lower(), "capability")
        act = assert_safe_text(str(action or "").strip().lower(), "action")
        pl = dict(payload or {})
        assert_safe_text(json.dumps(pl, sort_keys=True), "payload")

        # Record cross-machine clipboard writes into Fleet Clipboard History (Win+V)
        if cap == "clipboard.sync" and act == "write" and pl.get("text"):
            self.add_clipboard_entry(str(pl.get("text")), source_node=tgt)

        if tgt in ("local", self.local_host):
            res = self.local_engine.dispatch_intent(surface_id, cap, act, pl)
            res["target_node"] = self.local_host
            res["route"] = "local_native"
            return res

        if tgt == "all":
            fleet = self.discover_fleet(probe_agents=True)
            results: dict[str, Any] = {}
            local_res = self.local_engine.dispatch_intent(surface_id, cap, act, pl)
            results[self.local_host] = local_res
            for n in fleet["nodes"]:
                if n.get("is_self"):
                    continue
                if n.get("agent_status") == "agent_connected":
                    results[n["node_id"]] = self._proxy_remote(n, surface_id, cap, act, pl)
                elif n.get("online"):
                    results[n["node_id"]] = {
                        "ok": False,
                        "status": "tailscale_online_agent_not_started",
                        "tailscale_ip": n.get("tailscale_ip"),
                        "os": n.get("os"),
                    }
            return {
                "ok": True,
                "schema": SCHEMA,
                "target_node": "all",
                "route": "fleet_fanout",
                "capability": cap,
                "action": act,
                "before_merkle": local_res["before_merkle"],
                "after_merkle": local_res["after_merkle"],
                "latency_ms": local_res["latency_ms"],
                "result": {"nodes_queried": len(results), "per_node": results},
            }

        fleet = self.discover_fleet(probe_agents=False)
        node = next((n for n in fleet["nodes"] if n["node_id"] == tgt or n.get("hostname") == tgt), None)
        if not node:
            raise ValueError(f"Unknown fleet node {tgt!r}")
        if node.get("is_self"):
            res = self.local_engine.dispatch_intent(surface_id, cap, act, pl)
            res["target_node"] = self.local_host
            res["route"] = "local_native"
            return res
        return self._proxy_remote(node, surface_id, cap, act, pl)

    def _proxy_remote(
        self,
        node: dict[str, Any],
        surface_id: str,
        capability: str,
        action: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        ip = str(node.get("tailscale_ip") or "")
        port = int(node.get("agent_port") or DEFAULT_AGENT_PORT)
        url = assert_safe_text(f"http://{ip}:{port}/v1/node/intent", "remote_intent_url")
        tok = str(self._data.get("fleet_token") or "")
        data = json.dumps({
            "surface_id": surface_id,
            "capability": capability,
            "action": action,
            "payload": payload,
        }).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=3.5) as resp:
                out = json.loads(resp.read().decode("utf-8"))
                out["target_node"] = node["node_id"]
                out["route"] = f"tailscale_proxy:{ip}:{port}"
                return out
        except urllib.error.HTTPError as exc:
            try:
                body = json.loads(exc.read().decode("utf-8"))
            except Exception:
                body = {"error": str(exc)}
            finally:
                exc.close()
            if exc.code == 403:
                raise NodePolicyError(str(body.get("error") or "Remote node policy denied"))
            return {"ok": False, "target_node": node["node_id"], "http_status": exc.code, **body}
        except Exception:
            os_n = str(node.get("os") or "linux").lower()
            cmd = (
                f"irm {PUBLIC_AGENT_URL} | python - --serve --bind 0.0.0.0 --port {port} --token <FLEET_TOKEN>"
                if os_n == "windows"
                else f"curl -sS {PUBLIC_AGENT_URL} | python3 - --serve --bind 0.0.0.0 --port {port} --token <FLEET_TOKEN>"
            )
            return {
                "ok": False,
                "target_node": node["node_id"],
                "tailscale_ip": ip,
                "online_on_tailscale": bool(node.get("online")),
                "error": "agent_not_running_on_peer",
                "hint": f"Peer '{node['node_id']}' ({os_n}, {ip}) is reachable on Tailscale — start the portable OmniSurface Node Agent there to stream its UI live:",
                "join_command": cmd,
            }

    def compile_intent_with_loopgate(
        self,
        goal_text: str,
        *,
        target_node: str = "",
        use_llm: bool = True,
    ) -> dict[str, Any]:
        """Compile natural language into a multi-step typed Semantic Action Graph (LoopGate :18520 + fast fallback)."""
        goal = assert_safe_text(str(goal_text or "").strip()[:300], "goal_text")
        tgt = assert_safe_text(str(target_node or self.local_host).strip() or self.local_host, "target_node")
        low = goal.lower()
        steps: list[dict[str, Any]] = []
        compiler_backend = "deterministic_intent_compiler"

        # Optional LoopGate :18520 structured multi-step planning for complex natural language
        if use_llm and len(goal.split()) >= 4:
            try:
                from melete_unified_brain import query_loopgate_brain
                sys_msg = (
                    "You are OmniSurface's Intent Compiler. Return ONLY valid JSON with key 'steps' "
                    "(list of 1-3 objects with keys capability, action, payload, label). "
                    f"Allowed capabilities: {sorted(ALLOWED_CAPABILITIES)}. Never touch GPU 1 or cere-t4."
                )
                ans, meta = query_loopgate_brain(
                    [{"role": "system", "content": sys_msg}, {"role": "user", "content": f"Target node: {tgt}. Goal: {goal}"}],
                    session_id="omnisurf_compiler",
                    factual=False,
                    timeout_s=6.0,
                )
                if meta.get("ok") and ans:
                    s_idx = ans.find("{")
                    e_idx = ans.rfind("}")
                    if s_idx >= 0 and e_idx > s_idx:
                        parsed = json.loads(ans[s_idx : e_idx + 1])
                        cand = parsed.get("steps") if isinstance(parsed, dict) else None
                        if isinstance(cand, list):
                            valid_steps = []
                            for st in cand[:4]:
                                if isinstance(st, dict) and str(st.get("capability") or "") in ALLOWED_CAPABILITIES:
                                    assert_safe_text(json.dumps(st, sort_keys=True), "compiled_step")
                                    valid_steps.append({
                                        "capability": str(st["capability"]),
                                        "action": str(st.get("action") or "probe"),
                                        "payload": st.get("payload") if isinstance(st.get("payload"), dict) else {},
                                        "label": str(st.get("label") or st["capability"])[:64],
                                    })
                            if valid_steps:
                                steps = valid_steps
                                compiler_backend = "loopgate_18520_intent_compiler"
            except Exception:
                steps = []

        if not steps:
            if any(k in low for k in ("ram", "memory", "cpu", "gpu", "thermal", "temp", "slow", "eating")):
                steps.append({"capability": "sys.metrics", "action": "probe", "payload": {}, "label": "GPU-0 & RAM Telemetry"})
                steps.append({"capability": "proc.list", "action": "list", "payload": {"limit": 12}, "label": "Top Host Processes"})
                steps.append({"capability": "terminal.exec", "action": "run", "payload": {"cmd_id": "free"}, "label": "Memory Breakdown"})
            elif any(k in low for k in ("window", "tile", "vnc", "screen", "desktop", "focus")):
                steps.append({"capability": "desktop.windows", "action": "list", "payload": {}, "label": "List Native Desktop Windows"})
                if "tile" in low:
                    steps.append({"capability": "window.control", "action": "tile_left", "payload": {"window_id": "win_terminal"}, "label": "Tile Active Window Left"})
            elif any(k in low for k in ("audio", "volume", "mute", "speaker")):
                steps.append({"capability": "audio.route", "action": "set", "payload": {"volume_pct": 70}, "label": "Adjust Audio Route (70%)"})
            elif any(k in low for k in ("clip", "copy", "paste")):
                steps.append({"capability": "clipboard.sync", "action": "read", "payload": {}, "label": "Read Shared Fleet Clipboard"})
            elif "docker" in low:
                steps.append({"capability": "docker.ps", "action": "list", "payload": {}, "label": "Inspect Docker Containers"})
            elif "service" in low or "systemd" in low or "router" in low:
                steps.append({"capability": "systemd.status", "action": "check", "payload": {"unit": "axon-fusen-router.service"}, "label": "Check Router Systemd Unit"})
            elif low.startswith("write ") or "draft" in low:
                steps.append({
                    "capability": "fs.write",
                    "action": "write",
                    "payload": {"path": "/tmp/omnisurface_note.txt", "content": f"OmniSurface note: {goal}\n", "dry_run": True},
                    "label": "Ghost-Preview Scratch Note Diff",
                })
            else:
                steps.append({"capability": "sys.metrics", "action": "probe", "payload": {}, "label": "Host Telemetry"})
                steps.append({"capability": "desktop.windows", "action": "list", "payload": {}, "label": "Desktop Window Tree"})

        mutating = any(s["capability"] in ("fs.write", "window.control", "audio.route", "clipboard.sync", "agent.intent") for s in steps)
        return {
            "ok": True,
            "schema": SCHEMA,
            "goal": goal,
            "target_node": tgt,
            "compiler_backend": compiler_backend,
            "requires_ghost_preview": mutating,
            "trust_tier": "VERIFY" if mutating else "HIGH",
            "confidence": 0.91 if mutating else 0.98,
            "steps": steps,
        }

    def get_live_event_snapshot(self, target_node: str = "") -> dict[str, Any]:
        metrics = probe_sys_metrics()
        return {
            "ok": True,
            "schema": SCHEMA,
            "node": target_node or self.local_host,
            "ts": round(time.time(), 3),
            "merkle_root": self.local_engine.merkle_root(),
            "metrics": metrics,
        }


_HUB_SINGLETON: OmniSurfaceFleetHub | None = None


def get_fleet_hub() -> OmniSurfaceFleetHub:
    global _HUB_SINGLETON
    if _HUB_SINGLETON is None:
        _HUB_SINGLETON = OmniSurfaceFleetHub()
    return _HUB_SINGLETON


# ---------------------------------------------------------------------------
# Hard Self-Test (WrongAcc == 0)
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    with tempfile.TemporaryDirectory(prefix="omnisurf_fleet_") as td:
        hub = OmniSurfaceFleetHub(Path(td))

        # 1. GPU-1 refusal on fleet intent & intent compiler
        g1 = g2 = False
        try:
            hub.dispatch_fleet_intent("local", "s1", "systemd.status", "check", {"unit": "cere-t4.service"})
        except NodePolicyError:
            g1 = True
        try:
            hub.compile_intent_with_loopgate("restart cere-t4 on cuda:1", use_llm=False)
        except NodePolicyError:
            g2 = True
        checks["gpu1_refused_in_fleet_and_compiler"] = g1 and g2
        if not checks["gpu1_refused_in_fleet_and_compiler"]:
            wrong_acc += 1

        # 2. Fleet discovery + local native dispatch + cross-machine clipboard history
        fl = hub.discover_fleet(probe_agents=False)
        loc = hub.dispatch_fleet_intent("local", "s1", "desktop.windows", "list", {})
        cl = hub.dispatch_fleet_intent("local", "s1", "clipboard.sync", "write", {"text": "fleet-clip-test"})
        fl2 = hub.discover_fleet(probe_agents=False)
        checks["discovery_local_dispatch_and_clipboard_history_ok"] = (
            fl["ok"] and fl["total_nodes"] >= 1
            and loc["ok"] and loc["route"] == "local_native"
            and cl["ok"] and len(fl2["clipboard_history"]) == 1
        )
        if not checks["discovery_local_dispatch_and_clipboard_history_ok"]:
            wrong_acc += 1

        # 3. Real remote HTTP federation proxy against an ephemeral OmniSurfaceNodeEngine server
        remote_eng = OmniSurfaceNodeEngine()
        tok = str(hub._data["fleet_token"])
        srv = create_node_http_server(remote_eng, bind="127.0.0.1", port=0, token=tok)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            hub.register_node("remote_mac_demo", "127.0.0.1", port=port, os_name="darwin")
            rem_res = hub.dispatch_fleet_intent("remote_mac_demo", "s1", "window.control", "maximize", {"window_id": "win_code"})
            fan_res = hub.dispatch_fleet_intent("all", "s1", "sys.metrics", "probe", {})
            checks["remote_http_federation_and_fanout_ok"] = (
                rem_res["ok"] and rem_res["target_node"] == "remote_mac_demo"
                and rem_res["result"]["window"]["bounds"] == [0, 0, 1440, 900]
                and fan_res["ok"] and fan_res["result"]["nodes_queried"] >= 2
            )
            if not checks["remote_http_federation_and_fanout_ok"]:
                wrong_acc += 1
        finally:
            srv.shutdown()
            srv.server_close()

        # 4. Intent compiler & SSE live telemetry snapshot
        comp = hub.compile_intent_with_loopgate("show me what is eating RAM and GPU temp", target_node="gpumaster", use_llm=False)
        comp_mut = hub.compile_intent_with_loopgate("tile my desktop window left", target_node="megapc", use_llm=False)
        snap = hub.get_live_event_snapshot()
        checks["intent_compiler_and_live_telemetry_ok"] = (
            comp["ok"] and len(comp["steps"]) >= 2 and comp["requires_ghost_preview"] is False
            and comp_mut["ok"] and comp_mut["requires_ghost_preview"] is True
            and snap["ok"] and "gpu0" in snap["metrics"]
        )
        if not checks["intent_compiler_and_live_telemetry_ok"]:
            wrong_acc += 1

    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="OmniSurface Tailscale Fleet Hub & Intent Compiler")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--discover", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.discover:
        print(json.dumps(get_fleet_hub().discover_fleet(probe_agents=False), indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
