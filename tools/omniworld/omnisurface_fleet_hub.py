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
import base64
import copy
import hashlib
import html
import json
import os
import re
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

from omni_browser_cdp import (  # type: ignore[import-not-found]
    MultiTabResearchSidecar,
    SiteAgentFirewall,
    WebMacroEngine,
    resolve_omni_pod_uri,
    scan_clipboard_before_paste,
)
from omni_browser_core import BrowserCore  # type: ignore[import-not-found]
from omni_pim_sync import PimSyncEngine  # type: ignore[import-not-found]
from omnisurface_node_agent import (  # type: ignore[import-not-found]
    ALLOWED_CAPABILITIES,
    NodePolicyError,
    OmniSurfaceNodeEngine,
    assert_safe_path,
    assert_safe_text,
    create_node_http_server,
    probe_sys_metrics,
)
from omnisurface_remote_switch import (  # type: ignore[import-not-found]
    OmniSurfaceRemoteSwitch,
    RemoteSwitchPolicyError,
    clipboard_prepare_sync,
    route_surface_stream,
)
from omnisurface_axond_bridge import (  # type: ignore[import-not-found]
    AxondBridgePolicyError,
    OmniSurfaceAxondBridge,
)

SCHEMA = "axon.omniworld.omnisurface_fleet_hub/1"
DEFAULT_STATE_DIR = Path("/var/lib/axon-forge/omnisurface")
DEFAULT_AGENT_PORT = 18499
PUBLIC_AGENT_URL = "https://gpumaster.tail6765ef.ts.net/v1/omnisurface/fleet/agent.py"

ALLOWED_FOCUS_MODES = ("available", "deep_work", "coding_rsi", "gaming")
_BEAM_HISTORY_CAP = 20
_INSTALL_URL_UNIX = "https://gpumaster.tail6765ef.ts.net/v1/omnisurface/fleet/install.sh"
_INSTALL_URL_WINDOWS = "https://gpumaster.tail6765ef.ts.net/v1/omnisurface/fleet/install.ps1"


def _default_focus_state() -> dict[str, Any]:
    return {
        "mode": "available",
        "quiet_hours": {"enabled": False, "start": "22:00", "end": "07:00"},
        "suppress_non_critical": False,
        "updated_at": 0.0,
    }


def _safe_hhmm(s: Any) -> bool:
    if not isinstance(s, str) or not re.fullmatch(r"\d{2}:\d{2}", s):
        return False
    h, m = int(s[:2]), int(s[3:5])
    return 0 <= h <= 23 and 0 <= m <= 59

def _default_desktops() -> dict[str, Any]:
    return {
        "active_id": "desk_1",
        "desktops": [
            {"id": "desk_1", "name": "Desktop 1 · Core", "pinned_apps": ["app_files", "app_mirror"]},
            {"id": "desk_2", "name": "Desktop 2 · Dev & RSI", "pinned_apps": ["app_terminal", "app_metrics"]},
            {"id": "desk_3", "name": "Desktop 3 · Comms & AI", "pinned_apps": ["app_beam", "app_clipboard"]},
        ],
    }

_NOTIFICATION_CAP = 30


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
        self.remote_switch = OmniSurfaceRemoteSwitch(state_dir=self.state_dir / "remote_switch")
        self.axond_bridge = OmniSurfaceAxondBridge()
        self.pim_sync = PimSyncEngine(self.state_dir / "pim_sync.sqlite")
        self.browser_core = BrowserCore(str(self.state_dir / "omni_browser.sqlite"))
        self.browser_fw = SiteAgentFirewall()
        self.browser_sidecar = MultiTabResearchSidecar()
        self.browser_macros = WebMacroEngine()
        self._data: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        if self.config_path.exists():
            try:
                raw = json.loads(self.config_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and raw.get("fleet_token"):
                    raw.setdefault("nodes", {})
                    raw.setdefault("clipboard_history", [])
                    raw.setdefault("workspaces", copy.deepcopy(DEFAULT_MISSION_WORKSPACES))
                    if not isinstance(raw.get("focus"), dict) or raw["focus"].get("mode") not in ALLOWED_FOCUS_MODES:
                        raw["focus"] = _default_focus_state()
                    if not isinstance(raw.get("beam_history"), list):
                        raw["beam_history"] = []
                    return raw
            except (OSError, ValueError):
                pass
        init = {
            "schema": SCHEMA,
            "fleet_token": secrets.token_hex(24),
            "nodes": {},
            "clipboard_history": [],
            "workspaces": copy.deepcopy(DEFAULT_MISSION_WORKSPACES),
            "focus": _default_focus_state(),
            "beam_history": [],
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

    def get_focus_state(self) -> dict[str, Any]:
        """Return a defensive copy of the persisted Focus/Do-Not-Disturb state."""
        with self._lock:
            return copy.deepcopy(self._data.get("focus") or _default_focus_state())

    # ─── Wave O3: RustDesk-Style Remote Switcher & Native axond Bridge ───
    def handle_remote_action(self, action: str, body: dict[str, Any]) -> dict[str, Any]:
        act = str(action or "status").strip().lower()
        sw = self.remote_switch
        if act == "status":
            return sw.status_snapshot()
        if act == "switch_peer":
            return sw.switch_peer(str(body.get("peer_id") or "local"))
        if act == "register_peer":
            return sw.register_peer(
                str(body.get("peer_id") or ""),
                label=str(body.get("label") or ""),
                kind=str(body.get("kind") or "tailscale_peer"),
            )
        if act == "configure_session":
            return sw.configure_session(
                peer_id=str(body["peer_id"]) if body.get("peer_id") else None,
                monitor=str(body["monitor"]) if body.get("monitor") else None,
                view_only=bool(body["view_only"]) if "view_only" in body else None,
                privacy_curtain=bool(body["privacy_curtain"]) if "privacy_curtain" in body else None,
                stream_mode=str(body["stream_mode"]) if body.get("stream_mode") else None,
            )
        if act == "handoff_mode":
            return sw.set_handoff_context(
                str(body.get("context") or "local_desk"),
                peer_id=str(body["peer_id"]) if body.get("peer_id") else None,
            )
        if act == "route_stream":
            return route_surface_stream(
                str(body.get("surface_kind") or "terminal"),
                str(body.get("stream_mode") or sw.status_snapshot().get("stream_mode", "auto_hybrid")),
            )
        if act == "chunk_init":
            return sw.chunk_init(
                str(body.get("peer_id") or "local"),
                str(body.get("rel_path") or "upload.bin"),
                int(body.get("total_bytes") or 0),
                str(body.get("expected_sha256") or ""),
                int(body.get("chunk_size") or 65536),
            )
        if act == "chunk_put":
            return sw.chunk_put(
                str(body.get("transfer_id") or ""),
                int(body.get("chunk_index") or 0),
                str(body.get("data_b64") or ""),
            )
        if act == "chunk_commit":
            return sw.chunk_commit(str(body.get("transfer_id") or ""), dry_run=bool(body.get("dry_run", False)))
        if act == "chunk_rollback":
            return sw.rollback_transfer(str(body.get("rollback_token") or ""))
        if act == "clipboard_prepare":
            return clipboard_prepare_sync(
                str(body.get("content") or ""),
                mime_type=str(body.get("mime_type") or "text/plain;charset=utf-8"),
                explicit_sensitive=bool(body.get("sensitive", False)),
            )
        if act == "pair_challenge":
            return sw.create_pairing_challenge(
                str(body.get("peer_id") or ""),
                tailscale_user=str(body.get("tailscale_user") or "local-owner"),
            )
        if act == "pair_verify":
            return sw.verify_pairing_response(
                str(body.get("challenge_id") or ""),
                str(body.get("signature_hex") or ""),
                attended_approved=bool(body.get("attended_approved", True)),
            )
        if act == "cursor_move":
            return sw.move_cursor(
                str(body.get("owner") or "human"),
                int(body.get("x") or 0),
                int(body.get("y") or 0),
                peer_id=str(body["peer_id"]) if body.get("peer_id") else None,
                is_input_event=bool(body.get("is_input_event", False)),
            )
        if act == "cursor_release_takeover":
            return sw.release_human_takeover()
        if act == "teleport_pin":
            return sw.teleport_pin(
                str(body.get("peer_id") or "local"),
                str(body.get("window_id") or "w1"),
                str(body.get("title") or "Window"),
                surface_kind=str(body.get("surface_kind") or "terminal"),
                bounds=body.get("bounds") if isinstance(body.get("bounds"), list) else None,
            )
        if act == "teleport_unpin":
            return sw.teleport_unpin(str(body.get("pin_id") or ""))
        if act == "timeline":
            return {"ok": True, "timeline": sw.timeline(limit=int(body.get("limit") or 50))}
        raise ValueError(f"Unsupported remote action {act!r}")

    def axond_status_snapshot(self) -> dict[str, Any]:
        br = self.axond_bridge
        return {
            "ok": True,
            "live_axond": br.is_live_connected(),
            "hud": br.hud().get("result", {}),
            "rooms": br.rooms_list().get("result", {}),
            "morning_diffs": br.morning_diffs().get("result", {}),
        }

    def pim_status_snapshot(self) -> dict[str, Any]:
        return {
            "ok": True,
            "summary": self.pim_sync.status_summary(),
            "providers": self.pim_sync.list_providers(),
            "accounts": self.pim_sync.list_accounts(),
            "outbox": self.pim_sync.list_outbox(),
            "conflicts": self.pim_sync.list_conflicts("open"),
        }

    def handle_pim_action(self, action: str, body: dict[str, Any]) -> dict[str, Any]:
        act = str(action or "status").strip().lower()
        if act == "status":
            return self.pim_status_snapshot()
        if act == "providers":
            return {"ok": True, "providers": self.pim_sync.list_providers()}
        if act == "accounts":
            return {"ok": True, "accounts": self.pim_sync.list_accounts()}
        if act == "register_account":
            return self.pim_sync.register_account(
                account_id=str(body.get("account_id") or "acct"),
                provider=str(body.get("provider") or "local_maildir"),
                label=str(body.get("label") or ""),
                email_address=str(body.get("email_address") or body.get("email") or ""),
                endpoints=body.get("endpoints") if isinstance(body.get("endpoints"), dict) else None,
                vault_handle=str(body.get("vault_handle") or ""),
                read_only=bool(body.get("read_only", False)),
            )
        if act == "pull_sync":
            return self.pim_sync.pull_sync(str(body.get("account_id") or ""))
        if act == "items":
            return {
                "ok": True,
                "items": self.pim_sync.list_items(
                    account_id=str(body.get("account_id") or "") or None,
                    resource=str(body.get("resource") or "") or None,
                ),
            }
        if act == "enqueue_write":
            return self.pim_sync.enqueue_write(
                account_id=str(body.get("account_id") or ""),
                action=str(body.get("write_action") or body.get("op") or "send_email"),
                resource=str(body.get("resource") or "mail"),
                payload=body.get("payload") if isinstance(body.get("payload"), dict) else {},
                remote_id=str(body.get("remote_id") or ""),
                base_etag=str(body.get("base_etag") or ""),
                idempotency_key=str(body.get("idempotency_key") or "") or None,
            )
        if act == "outbox":
            return {
                "ok": True,
                "outbox": self.pim_sync.list_outbox(
                    account_id=str(body.get("account_id") or "") or None,
                ),
            }
        if act == "flush_outbox":
            return self.pim_sync.flush_outbox(
                account_id=str(body.get("account_id") or ""),
                confirm_token=str(body.get("confirm_token") or "") or None,
                caller_taint=str(body.get("caller_taint") or "TRUSTED"),
            )
        if act == "conflicts":
            return {
                "ok": True,
                "conflicts": self.pim_sync.list_conflicts(
                    status=str(body.get("status") or "open"),
                ),
            }
        if act == "resolve_conflict":
            return self.pim_sync.resolve_conflict(
                conflict_id=str(body.get("conflict_id") or ""),
                strategy=str(body.get("strategy") or body.get("resolution") or "keep_local"),
                merged_payload=body.get("merged_payload") if isinstance(body.get("merged_payload"), dict) else None,
            )
        raise ValueError(f"Unsupported PIM action {act!r}")

    def browser_status_snapshot(self) -> dict[str, Any]:
        return {
            "ok": True,
            "spaces": self.browser_core.spaces(),
            "tabs": self.browser_core.list_tabs(),
            "split_view": getattr(self.browser_core, "split_view", None),
            "site_permissions": dict(self.browser_fw.permissions),
            "watchers": list(self.browser_macros.watchers),
            "adblock_rules": len(self.browser_core.adblock.cookie_banner_rules()),
        }

    def handle_browser_action(self, action: str, body: dict[str, Any]) -> dict[str, Any]:
        act = str(action or "status").strip().lower()
        if act == "status":
            return self.browser_status_snapshot()
        if act == "open_tab":
            space_id = str(body.get("space_id") or "work")
            url = str(body.get("url") or "https://example.com")
            title = str(body.get("title") or url)
            parent_id = body.get("parent_tab_id")
            mode = str(body.get("mode") or "auto")
            tab = self.browser_core.open_tab(space_id, url, title, parent_tab_id=parent_id, mode=mode)
            return {"ok": True, "tab": tab}
        if act == "close_tab":
            self.browser_core.close_tab(str(body.get("tab_id") or ""))
            return {"ok": True}
        if act == "list_tabs":
            sid = str(body.get("space_id") or "") or None
            return {"ok": True, "tabs": self.browser_core.list_tabs(sid)}
        if act == "set_split_view":
            sv = self.browser_core.set_split_view(
                str(body.get("left_tab_id") or ""),
                str(body.get("right_tab_id") or ""),
            )
            return {"ok": True, "split_view": sv}
        if act == "command_palette":
            hits = self.browser_core.command_palette_search(str(body.get("query") or ""))
            return {"ok": True, "results": hits}
        if act == "choose_mode":
            mode = self.browser_core.choose_render_mode(
                str(body.get("url") or ""),
                content_type=str(body.get("content_type") or "text/html"),
                user_override=str(body.get("user_override") or "auto"),
            )
            return {"ok": True, "mode": mode}
        if act == "adblock_check":
            raw_url = str(body.get("url") or "")
            return {
                "ok": True,
                "blocked": self.browser_core.adblock.is_blocked(raw_url),
                "clean_url": self.browser_core.adblock.strip_tracking_params(raw_url),
            }
        if act == "set_site_permission":
            origin = str(body.get("origin") or "")
            level = str(body.get("level") or "read_only")
            self.browser_fw.set_permission(origin, level)
            return {"ok": True, "origin": origin, "level": level}
        if act == "authorize_action":
            return self.browser_fw.authorize_agent_action(
                str(body.get("origin") or ""),
                str(body.get("agent_action") or "read"),
                str(body.get("target_desc") or ""),
                grant=body.get("grant") if isinstance(body.get("grant"), dict) else None,
            )
        if act == "compare_tabs":
            tabs = body.get("tabs") if isinstance(body.get("tabs"), list) else []
            fields = body.get("fields") if isinstance(body.get("fields"), list) else ["price"]
            comp = self.browser_sidecar.compare_tabs(tabs, fields)
            return {"ok": True, "comparison": comp, "csv": self.browser_sidecar.export_csv(comp)}
        if act == "record_macro_step":
            step = self.browser_macros.record_step(
                str(body.get("macro_name") or "default"),
                str(body.get("kind") or "read"),
                str(body.get("selector") or "body"),
                str(body.get("value") or ""),
            )
            return {"ok": True, "step": step}
        if act == "schedule_watcher":
            w = self.browser_macros.schedule_watcher(
                str(body.get("macro_name") or "default"),
                str(body.get("cron_expr") or "0 8 * * 1"),
                output_target=str(body.get("output_target") or "axon.notes"),
            )
            return {"ok": True, "watcher": w}
        if act == "send_tab":
            handoff = self.browser_core.send_tab_to_peer(
                str(body.get("tab_id") or ""),
                str(body.get("target_peer") or "zfold7"),
            )
            return {"ok": True, "handoff": handoff}
        if act == "list_identities":
            return {"ok": True, "identities": self.browser_core.list_identity_presets()}
        if act == "set_identity":
            scope = str(body.get("scope_key") or body.get("space_id") or "global")
            preset = self.browser_core.set_identity_profile(scope, str(body.get("preset") or "axon_native"))
            return {"ok": True, "scope_key": scope, "identity": preset}
        if act == "get_identity":
            ident = self.browser_core.get_identity_for_origin(str(body.get("origin") or ""), str(body.get("space_id") or "work"))
            return {"ok": True, "identity": ident}
        if act == "set_adblock_mode":
            scope = str(body.get("scope_key") or body.get("space_id") or "global")
            mode = self.browser_core.set_adblock_mode(scope, str(body.get("mode") or "auto"))
            return {"ok": True, "scope_key": scope, "mode": mode}
        if act == "get_adblock_mode":
            return {"ok": True, "mode": self.browser_core.get_adblock_mode_for_origin(str(body.get("url") or body.get("origin") or ""), str(body.get("space_id") or "work"))}
        if act == "handle_adblock_wall":
            res = self.browser_core.handle_adblock_wall_for_origin(
                str(body.get("url") or body.get("origin") or ""),
                f"{body.get('text') or ''}\n{body.get('html') or ''}",
                str(body.get("space_id") or "work"),
            )
            return {"ok": True, **res}
        if act == "hibernate_tab":
            return {"ok": True, **self.browser_core.hibernate_tab(int(body.get("tab_id") or 0), str(body.get("raw_html") or ""))}
        if act == "wake_tab":
            return {"ok": True, **self.browser_core.wake_tab(int(body.get("tab_id") or 0))}
        if act == "reopen_closed_tab":
            tid = self.browser_core.reopen_last_closed_tab()
            return {"ok": True, "tab_id": tid}
        if act == "search_history":
            return {"ok": True, "results": self.browser_core.search_history(str(body.get("query") or ""))}
        if act == "create_burner_space":
            sid = self.browser_core.create_burner_space(str(body.get("name") or "Burner"))
            return {"ok": True, "space_id": sid}
        if act == "destroy_burner_space":
            ok = self.browser_core.destroy_burner_space(str(body.get("space_id") or ""))
            return {"ok": True, "destroyed": bool(ok)}
        if act == "set_zoom":
            pct = self.browser_core.set_zoom(str(body.get("origin") or ""), int(body.get("pct") or 100))
            return {"ok": True, "zoom_pct": pct}
        if act == "check_https_only":
            return {"ok": True, **self.browser_core.check_https_only(str(body.get("url") or ""))}
        if act == "scan_clipboard_paste":
            res = scan_clipboard_before_paste(str(body.get("text") or ""), str(body.get("target_origin") or ""))
            return {"ok": True, **res}
        if act == "resolve_pod":
            return {"ok": True, **resolve_omni_pod_uri(str(body.get("uri") or "omni://pod"))}
        raise ValueError(f"Unsupported browser action {act!r}")

    def handle_axond_action(self, action: str, body: dict[str, Any]) -> dict[str, Any]:
        act = str(action or "status").strip().lower()
        br = self.axond_bridge
        if act == "status":
            return self.axond_status_snapshot()
        if act == "hud":
            return br.hud()
        if act == "room_create":
            return br.room_create(
                str(body.get("name") or "agent_room"),
                workspace_id=int(body.get("workspace_id") or 2),
                isolation=str(body.get("isolation") or "landlock"),
            )
        if act == "room_list":
            return br.rooms_list()
        if act == "room_destroy":
            return br.room_destroy(str(body.get("room_id") or ""))
        if act == "kvm_run":
            return br.kvm_run(str(body.get("cmd") or "echo ok"))
        if act == "rsi_inbox_push":
            return br.rsi_inbox_push(
                kind=str(body.get("kind") or "slow_launch"),
                source_app=str(body.get("source_app") or "omnisurface"),
                summary=str(body.get("summary") or "desktop optimization"),
                label=str(body.get("label") or "omni_opt"),
                abba_speedup_x=float(body.get("abba_speedup_x") or 1.25),
                min_speedup_x=float(body.get("min_speedup_x") or 1.05),
            )
        if act == "rsi_idle_tick":
            return br.rsi_idle_tick(
                screen_locked=bool(body.get("screen_locked", True)),
                power_safe=bool(body.get("power_safe", True)),
            )
        if act == "morning_diffs":
            return br.morning_diffs()
        if act == "approve_diff":
            return br.approve_diff(str(body.get("diff_id") or ""))
        if act == "dismiss_diff":
            return br.dismiss_diff(str(body.get("diff_id") or ""))
        if act == "rsi_pause":
            return br.rsi_pause(True)
        if act == "rsi_resume":
            return br.rsi_pause(False)
        if act == "panic_kill":
            return br.fleet_panic_kill()
        if act == "copilot_plan":
            return br.copilot.plan_cross_machine_workflow(
                str(body.get("goal") or "inspect peer"),
                source_peer=str(body.get("source_peer") or "megapc"),
                sandbox_peer=str(body.get("sandbox_peer") or "local"),
            )
        if act == "copilot_authorize":
            return br.copilot.authorize_action(
                str(body.get("source_taint") or "untrusted_external"),
                str(body.get("action_kind") or "inspect"),
                str(body.get("target_peer") or "megapc"),
                str(body.get("target_spec") or ""),
                grant=body.get("grant") if isinstance(body.get("grant"), dict) else None,
            )
        raise ValueError(f"Unsupported axond action {act!r}")

    # ─── Virtual Desktops ────────────────────────────────────────────────
    def _get_vd(self) -> dict[str, Any]:
        if "virtual_desktops" not in self._data:
            self._data["virtual_desktops"] = _default_desktops()
            self._save_locked()
        return self._data["virtual_desktops"]

    def get_desktops(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._get_vd())

    def switch_desktop(self, desktop_id: str) -> dict[str, Any]:
        did = assert_safe_text(str(desktop_id).strip(), "desktop_id")
        with self._lock:
            vd = self._get_vd()
            if not any(d["id"] == did for d in vd["desktops"]):
                return {"ok": False, "error": f"Desktop not found: {did}"}
            vd["active_id"] = did
            self._save_locked()
            return {"ok": True, "active_desktop_id": did}

    def create_desktop(self, name: str) -> dict[str, Any]:
        nm = assert_safe_text(str(name).strip(), "name")
        if not nm:
            return {"ok": False, "error": "empty name"}
        with self._lock:
            vd = self._get_vd()
            if len(vd["desktops"]) >= 8:
                return {"ok": False, "error": "Max 8 virtual desktops"}
            idx = len(vd["desktops"]) + 1
            new_id = f"desk_{idx}"
            while any(d["id"] == new_id for d in vd["desktops"]):
                idx += 1
                new_id = f"desk_{idx}"
            vd["desktops"].append({"id": new_id, "name": nm, "pinned_apps": []})
            vd["active_id"] = new_id
            self._save_locked()
            return {"ok": True, "desktop_id": new_id, "name": nm}

    def rename_desktop(self, desktop_id: str, name: str) -> dict[str, Any]:
        did = assert_safe_text(str(desktop_id).strip(), "desktop_id")
        nm = assert_safe_text(str(name).strip(), "name")
        if not nm:
            return {"ok": False, "error": "empty name"}
        with self._lock:
            vd = self._get_vd()
            for d in vd["desktops"]:
                if d["id"] == did:
                    d["name"] = nm
                    self._save_locked()
                    return {"ok": True, "desktop_id": did, "name": nm}
            return {"ok": False, "error": f"Desktop not found: {did}"}

    def move_app_to_desktop(self, app_id: str, desktop_id: str) -> dict[str, Any]:
        aid = assert_safe_text(str(app_id).strip(), "app_id")
        did = assert_safe_text(str(desktop_id).strip(), "desktop_id")
        with self._lock:
            vd = self._get_vd()
            target = next((d for d in vd["desktops"] if d["id"] == did), None)
            if target is None:
                return {"ok": False, "error": f"Desktop not found: {did}"}
            for d in vd["desktops"]:
                if aid in d.get("pinned_apps", []):
                    d["pinned_apps"].remove(aid)
            target.setdefault("pinned_apps", []).append(aid)
            self._save_locked()
            return {"ok": True, "app_id": aid, "desktop_id": did}

    def set_focus_mode(
        self,
        mode: str,
        quiet_enabled: bool | None = None,
        quiet_start: str | None = None,
        quiet_end: str | None = None,
    ) -> dict[str, Any]:
        """Set the Focus mode (validated against ALLOWED_FOCUS_MODES) plus quiet-hours fields."""
        m = str(mode or "").strip()
        if m not in ALLOWED_FOCUS_MODES:
            raise ValueError(f"Invalid focus mode {mode!r}; allowed: {ALLOWED_FOCUS_MODES}")
        with self._lock:
            state = copy.deepcopy(self._data.get("focus") or _default_focus_state())
            qh = state.setdefault("quiet_hours", {"enabled": False, "start": "22:00", "end": "07:00"})
            if quiet_enabled is not None:
                qh["enabled"] = bool(quiet_enabled)
            if quiet_start is not None:
                if not _safe_hhmm(quiet_start):
                    raise ValueError(f"Invalid quiet-hours start {quiet_start!r}; expected HH:MM")
                qh["start"] = quiet_start
            if quiet_end is not None:
                if not _safe_hhmm(quiet_end):
                    raise ValueError(f"Invalid quiet-hours end {quiet_end!r}; expected HH:MM")
                qh["end"] = quiet_end
            state["mode"] = m
            state["suppress_non_critical"] = (m != "available")
            state["updated_at"] = round(time.time(), 3)
            self._data["focus"] = state
            self._save_locked()
        return copy.deepcopy(state)

    # ─── Notification Center ──────────────────────────────────────────────
    def _get_notifications(self) -> list[dict[str, Any]]:
        if "notifications" not in self._data:
            self._data["notifications"] = []
            self._save_locked()
        return self._data["notifications"]

    def push_notification(self, title: str, body: str, level: str = "info", source: str = "system") -> dict[str, Any]:
        t = html.escape(assert_safe_text(str(title).strip()[:120], "title"))
        b = html.escape(assert_safe_text(str(body).strip()[:500], "body"))
        lv = assert_safe_text(str(level).strip().lower(), "level")
        if lv not in ("info", "warn", "critical"):
            lv = "info"
        src = assert_safe_text(str(source).strip()[:48], "source") or "system"
        with self._lock:
            suppressed = False
            if lv != "critical":
                focus = self._data.get("focus") or _default_focus_state()
                if focus.get("suppress_non_critical") is True:
                    suppressed = True
            note: dict[str, Any] = {
                "id": "ntf_" + hashlib.sha256(f"{t}:{b}:{time.time_ns()}".encode()).hexdigest()[:8],
                "title": t,
                "body": b,
                "level": lv,
                "source": src,
                "ts": round(time.time(), 3),
                "read": False,
                "suppressed_by_focus": suppressed,
            }
            notes = self._get_notifications()
            notes.insert(0, note)
            self._data["notifications"] = notes[:_NOTIFICATION_CAP]
            self._save_locked()
        return {"ok": True, "notification": note}

    def list_notifications(self) -> list[dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._get_notifications())

    def clear_notifications(self) -> dict[str, Any]:
        with self._lock:
            self._data["notifications"] = []
            self._save_locked()
            return {"ok": True}

    def _record_beam_history(self, result: dict[str, Any], target_node: str, source_node: str) -> None:
        """Cap the file.beam receive history at _BEAM_HISTORY_CAP entries."""
        with self._lock:
            hist = self._data.setdefault("beam_history", [])
            hist.insert(0, {
                "filename": str(result.get("filename") or "")[:256],
                "bytes": int(result.get("bytes") or 0),
                "sha256": str(result.get("sha256") or "")[:64],
                "target_node": str(target_node)[:48],
                "source_node": str(source_node)[:48],
                "ts": round(time.time(), 3),
            })
            self._data["beam_history"] = hist[:_BEAM_HISTORY_CAP]
            self._save_locked()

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
            focus = copy.deepcopy(self._data.get("focus") or _default_focus_state())
            beam_hist = list(self._data.get("beam_history") or [])[:_BEAM_HISTORY_CAP]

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
            "focus": focus,
            "beam_history": beam_hist,
            "install_urls": {
                "unix": _INSTALL_URL_UNIX,
                "windows": _INSTALL_URL_WINDOWS,
            },
            "virtual_desktops": self.get_desktops(),
            "notifications": self.list_notifications(),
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

        # Record real (non-dry-run) file.beam receives into the Fleet Beam History + RSI Telemetry Ledger
        def _maybe_record_beam(res: dict[str, Any], route: str, res_node: str) -> dict[str, Any]:
            inner = res.get("result") if isinstance(res.get("result"), dict) else {}
            if (
                cap == "file.beam"
                and act == "receive"
                and not pl.get("dry_run")
                and res.get("ok") and inner.get("received")
            ):
                self._record_beam_history(inner, target_node=res_node, source_node=str(inner.get("source_node") or pl.get("source_node") or ""))
            res["target_node"] = res_node
            res["route"] = route
            try:
                from omnisurface_rsi_telemetry import get_rsi_telemetry  # type: ignore[import-not-found]
                get_rsi_telemetry().record_capability_event(
                    node=res_node,
                    capability=cap,
                    action=act,
                    ok=bool(res.get("ok")),
                    latency_ms=float(res.get("latency_ms") or 0.0),
                    route=route,
                    code="OK" if res.get("ok") else str(res.get("error") or "ERR")[:40],
                    undo_used=(act in ("restore_bounds", "rollback", "restore_trash", "delete")),
                )
            except Exception:
                pass
            return res

        if tgt in ("local", self.local_host):
            res = self.local_engine.dispatch_intent(surface_id, cap, act, pl)
            return _maybe_record_beam(res, "local_native", self.local_host)

        if tgt == "all":
            fleet = self.discover_fleet(probe_agents=True)
            results: dict[str, Any] = {}
            local_res = _maybe_record_beam(self.local_engine.dispatch_intent(surface_id, cap, act, pl), "local_native", self.local_host)
            results[self.local_host] = local_res
            for n in fleet["nodes"]:
                if n.get("is_self"):
                    continue
                if n.get("agent_status") == "agent_connected":
                    rem_out = self._proxy_remote(n, surface_id, cap, act, pl)
                    results[n["node_id"]] = _maybe_record_beam(rem_out, str(rem_out.get("route") or "tailscale_proxy"), n["node_id"])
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
            return _maybe_record_beam(res, "local_native", self.local_host)
        rem_out = self._proxy_remote(node, surface_id, cap, act, pl)
        return _maybe_record_beam(rem_out, str(rem_out.get("route") or "tailscale_proxy"), node["node_id"])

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
        tkg_grounding: dict[str, Any] = {}
        if os.environ.get("OMNISURFACE_DISABLE_MIROOMS_SSE") != "1" and goal:
            try:
                if str(_THIS_DIR) not in sys.path:
                    sys.path.insert(0, str(_THIS_DIR))
                from federated_tkg_facade import get_federated_tkg_facade
                res = get_federated_tkg_facade().query(goal, scopes=("repo", "personal", "spatial"), active_repo="axon", limit=3)
                results = res.get("results") or {}
                tkg_grounding = {
                    "total_hits": int(res.get("total_hits") or 0),
                    "repo": (results.get("repo") or [])[:2],
                    "personal": (results.get("personal") or [])[:1],
                    "spatial": (results.get("spatial") or [])[:1],
                }
            except Exception:
                tkg_grounding = {}
        out = {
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
        if tkg_grounding:
            out["tkg_grounding"] = tkg_grounding
        return out

    def get_live_event_snapshot(self, target_node: str = "") -> dict[str, Any]:
        metrics = probe_sys_metrics()
        vd = self.get_desktops()
        notifs = self.list_notifications()
        unread = len([n for n in notifs if not n.get("read", False) and not n.get("suppressed_by_focus", False)])
        mp_snap: dict[str, Any] = {"protocol": "mp/1", "rev": 0, "marks": [], "ask_point": None}
        try:
            from omnisurface_mipoint_bridge import get_mipoint_engine  # type: ignore[import-not-found]
            mp_snap = get_mipoint_engine().get_snapshot()
        except Exception:
            pass
        mirooms_snap: dict[str, Any] = {"ok": False, "brand": "MiRooms", "rev": 0, "sse_connected": False, "event_count": 0}
        try:
            from omnisurface_mirooms_bridge import get_mirooms_bridge  # type: ignore[import-not-found]
            mirooms_snap = get_mirooms_bridge().get_live_snapshot(
                auto_start=(os.environ.get('OMNISURFACE_DISABLE_MIROOMS_SSE') != '1')
            )
        except Exception:
            pass
        return {
            "ok": True,
            "schema": SCHEMA,
            "node": target_node or self.local_host,
            "ts": round(time.time(), 3),
            "merkle_root": self.local_engine.merkle_root(),
            "metrics": metrics,
            "focus": self.get_focus_state(),
            "active_desktop_id": vd.get("active_id", "desk_1"),
            "unread_notifications": unread,
            "mipoint": mp_snap,
            "mirooms": mirooms_snap,
        }

    def render_installer_script(self, kind: str) -> str:
        """Convenience wrapper around the module-level render_installer_script()."""
        return render_installer_script(kind)


def render_installer_script(kind: str) -> str:
    """Render an installer script for the OmniSurface Node Agent.

    kind == 'unix':    bash script — systemd --user service on Linux, LaunchAgent plist on macOS.
    kind == 'windows': PowerShell script — downloads agent.py to LOCALAPPDATA and registers an
                       AtLogOn Scheduled Task.
    Both read the fleet token from the OMNISURFACE_FLEET_TOKEN environment variable; there are
    zero hardcoded secrets.
    """
    k = str(kind or "").strip().lower()
    if k == "unix":
        tpl = _RENDER_UNIX_INSTALLER()
    elif k == "windows":
        tpl = _RENDER_WINDOWS_INSTALLER()
    else:
        raise ValueError(f"Invalid installer kind {kind!r}; expected 'unix' or 'windows'")
    return (
        tpl
        .replace("__AGENT_URL__", PUBLIC_AGENT_URL)
        .replace("__AGENT_PORT__", str(DEFAULT_AGENT_PORT))
    )


def _RENDER_UNIX_INSTALLER() -> str:
    return """#!/usr/bin/env bash
# OmniSurface Node Agent installer (Linux: systemd --user | macOS: LaunchAgent).
# The fleet token is read from the OMNISURFACE_FLEET_TOKEN environment variable.
# Zero hardcoded secrets: nothing token-shaped is embedded in this script.
set -euo pipefail

AGENT_URL="__AGENT_URL__"
AGENT_PORT="__AGENT_PORT__"
INSTALL_DIR="$HOME/.local/share/omnisurface"
INSTALL_SH="$INSTALL_DIR/agent.py"

if [ -z "${OMNISURFACE_FLEET_TOKEN:-}" ]; then
  echo "error: OMNISURFACE_FLEET_TOKEN must be set in the environment" >&2
  exit 1
fi

mkdir -p "$INSTALL_DIR"
curl -fsSL "$AGENT_URL" -o "$INSTALL_SH"
chmod 700 "$INSTALL_SH"

case "$(uname -s)" in
  Linux)
    UNIT_DIR="$HOME/.config/systemd/user"
    mkdir -p "$UNIT_DIR"
    cat > "$UNIT_DIR/omnisurface-agent.service" <<EOF
[Unit]
Description=OmniSurface Node Agent
After=network-online.target

[Service]
ExecStart=/usr/bin/env python3 $INSTALL_SH --serve --bind 0.0.0.0 --port $AGENT_PORT --token "$OMNISURFACE_FLEET_TOKEN"
Restart=on-failure
RestartSec=3

[Install]
WantedBy=default.target
EOF
    systemctl --user daemon-reload
    systemctl --user enable --now omnisurface-agent.service
    echo "omnisurface-agent installed as systemd --user service"
    ;;
  Darwin)
    PLIST="$HOME/Library/LaunchAgents/com.omnisurface.agent.plist"
    mkdir -p "$HOME/Library/LaunchAgents"
    cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>com.omnisurface.agent</string>
  <key>ProgramArguments</key>
  <array>
    <string>/usr/bin/env</string>
    <string>python3</string>
    <string>$INSTALL_SH</string>
    <string>--serve</string>
    <string>--bind</string><string>0.0.0.0</string>
    <string>--port</string><string>$AGENT_PORT</string>
    <string>--token</string><string>${OMNISURFACE_FLEET_TOKEN}</string>
  </array>
  <key>EnvironmentVariables</key>
  <dict>
    <key>OMNISURFACE_FLEET_TOKEN</key>
    <string>${OMNISURFACE_FLEET_TOKEN}</string>
  </dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
</dict>
</plist>
EOF
    launchctl unload "$PLIST" 2>/dev/null || true
    launchctl load "$PLIST"
    echo "omnisurface-agent installed as macOS LaunchAgent"
    ;;
  *)
    echo "error: unsupported platform $(uname -s) (use install.ps1 on Windows)" >&2
    exit 1
    ;;
esac
"""


def _RENDER_WINDOWS_INSTALLER() -> str:
    return r"""
# OmniSurface Node Agent installer (Windows PowerShell, AtLogOn Scheduled Task).
# The fleet token is read from the OMNISURFACE_FLEET_TOKEN environment variable.
# Zero hardcoded secrets: nothing token-shaped is embedded in this script.
$ErrorActionPreference = 'Stop'

if (-not $env:OMNISURFACE_FLEET_TOKEN) {
    Write-Error 'OMNISURFACE_FLEET_TOKEN must be set in the environment'
    exit 1
}

$AgentUrl = '__AGENT_URL__'
$AgentPort = '__AGENT_PORT__'
$InstallDir = Join-Path $env:LOCALAPPDATA 'omnisurface'
$AgentPy = Join-Path $InstallDir 'agent.py'

New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
Invoke-WebRequest -Uri $AgentUrl -OutFile $AgentPy -UseBasicParsing

$Python = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $Python) { $Python = (Get-Command python3 -ErrorAction SilentlyContinue).Source }
if (-not $Python) { Write-Error 'python not found on PATH'; exit 1 }

$Arg = '"' + $AgentPy + '" --serve --bind 0.0.0.0 --port ' + $AgentPort + ' --token "' + $env:OMNISURFACE_FLEET_TOKEN + '"'
$Action = New-ScheduledTaskAction -Execute $Python -Argument $Arg -WorkingDirectory $InstallDir
$Trigger = New-ScheduledTaskTrigger -AtLogOn
$Settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)

Register-ScheduledTask -TaskName 'OmniSurfaceAgent' -Action $Action -Trigger $Trigger -Settings $Settings -Force | Out-Null
Start-ScheduledTask -TaskName 'OmniSurfaceAgent'
Write-Host 'omnisurface-agent installed as AtLogOn Scheduled Task'
"""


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
    os.environ['OMNISURFACE_DISABLE_MIROOMS_SSE'] = '1'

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

        # 5. Focus/DND mode persistence, File Beam history, and native startup installers
        foc = hub.set_focus_mode("deep_work", quiet_enabled=True, quiet_start="22:00", quiet_end="07:00")
        foc_read = hub.get_focus_state()
        b64 = base64.b64encode(b"fleet-beam-self-test\n").decode("ascii")
        hub.local_engine = OmniSurfaceNodeEngine(beam_dir=Path(td) / "beam_hub")
        bm = hub.dispatch_fleet_intent("local", "s1", "file.beam", "receive", {"filename": "airdrop.txt", "content_b64": b64, "source_node": "evo"})
        fl_bm = hub.discover_fleet(probe_agents=False)
        sh_u = hub.render_installer_script("unix")
        sh_w = hub.render_installer_script("windows")
        checks["focus_beam_history_and_installers_ok"] = (
            foc["mode"] == "deep_work" and foc["suppress_non_critical"] is True
            and foc_read["quiet_hours"]["enabled"] is True
            and bm["ok"] and len(fl_bm.get("beam_history") or []) == 1
            and "systemd" in sh_u and "LaunchAgents" in sh_u
            and "Register-ScheduledTask" in sh_w and "$AgentPy" in sh_w
        )
        if not checks["focus_beam_history_and_installers_ok"]:
            wrong_acc += 1

        # 6. Virtual Desktops & Notification Center
        cd = hub.create_desktop("Test Desk 4")
        sw = hub.switch_desktop(cd["desktop_id"])
        rn = hub.rename_desktop(cd["desktop_id"], "Renamed Desk")
        mv = hub.move_app_to_desktop("app_files", cd["desktop_id"])
        desk_ok = (cd["ok"] and sw["ok"] and rn["ok"] and mv["ok"])
        # Notification under deep_work: non-critical suppressed, critical not
        hub.set_focus_mode("deep_work")
        n_norm = hub.push_notification("Normal", "body", level="info")
        n_crit = hub.push_notification("Critical", "body", level="critical")
        n_suppressed = n_norm["notification"]["suppressed_by_focus"]
        n_crit_not = n_crit["notification"]["suppressed_by_focus"]
        hub.set_focus_mode("available")
        hub.clear_notifications()
        clr = hub.list_notifications()
        notif_ok = (n_suppressed is True and n_crit_not is False and clr == [])
        checks["virtual_desktops_and_notifications_ok"] = desk_ok and notif_ok
        if not checks["virtual_desktops_and_notifications_ok"]:
            wrong_acc += 1

        # Wave O3: RustDesk-style remote switcher + axond bridge integration
        sw_res = hub.handle_remote_action("switch_peer", {"peer_id": "megapc"})
        tp_res = hub.handle_remote_action("teleport_pin", {"peer_id": "megapc", "window_id": "w_ide", "title": "IDE", "surface_kind": "graphical_desktop"})
        rm_res = hub.handle_axond_action("room_create", {"name": "hub_room", "workspace_id": 4})
        pk_res = hub.handle_axond_action("panic_kill", {})
        checks["remote_switch_and_axond_bridge_ok"] = (
            sw_res.get("ok") is True
            and sw_res.get("active_peer") == "megapc"
            and tp_res.get("pin", {}).get("transport") == "webrtc_60fps"
            and rm_res.get("ok") is True
            and pk_res.get("result", {}).get("kill_latch_tripped") is True
        )
        if not checks["remote_switch_and_axond_bridge_ok"]:
            wrong_acc += 1

        # PIM sync bridge: 10 providers registered + register_account + enqueue_write
        # Wave S2: PIM Sync Hub bridge via handle_pim_action
        provs = hub.handle_pim_action("providers", {}).get("providers", [])
        reg = hub.handle_pim_action(
            "register_account",
            {
                "account_id": "test_acct",
                "provider": "local_maildir",
                "label": "Test Maildir",
                "email_address": "test@local",
                "endpoints": {"root": str(Path(td) / "pim_test")},
            },
        )
        enq = hub.handle_pim_action(
            "enqueue_write",
            {
                "account_id": "test_acct",
                "write_action": "send_email",
                "resource": "mail",
                "payload": {"to": "a@b.c", "subject": "hi", "body": "ok"},
            },
        )
        fl = hub.handle_pim_action("flush_outbox", {"account_id": "test_acct", "confirm_token": "CONFIRM_HUB_1"})
        checks["pim_sync_bridge_ok"] = (
            len(provs) == 10
            and reg.get("account_id") == "test_acct"
            and bool(enq.get("outbox_id"))
            and fl.get("sent") == 1
        )
        if not checks["pim_sync_bridge_ok"]:
            wrong_acc += 1

        # Wave B3: OmniBrowser dual-mode + spaces + adblock + firewall bridge
        bt = hub.handle_browser_action("open_tab", {"space_id": "work", "url": "https://docs.python.org/3/", "title": "Python Docs"})
        bm = hub.handle_browser_action("choose_mode", {"url": "https://docs.python.org/3/"})
        ba = hub.handle_browser_action("adblock_check", {"url": "https://doubleclick.net/ad?utm_source=x"})
        ident = hub.handle_browser_action("set_identity", {"scope_key": "space:work", "preset": "safari_macos"})
        admode = hub.handle_browser_action("get_adblock_mode", {"space_id": "space:work", "url": "https://example.com/"})
        wall_res = hub.handle_browser_action("handle_adblock_wall", {
            "url": "https://ads.example.com/article",
            "html": "<div>Please disable your ad blocker to read</div>",
            "space_id": "work",
        })
        checks["omni_browser_bridge_ok"] = (
            bool(bt.get("ok"))
            and bm.get("mode") == "semantic_reader"
            and ba.get("blocked") is True
            and ident.get("identity") == "safari_macos"
            and admode.get("mode") == "auto"
            and wall_res.get("switched") is True
            and wall_res.get("new_mode") == "fetch_and_hide"
        )
        if not checks["omni_browser_bridge_ok"]:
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
