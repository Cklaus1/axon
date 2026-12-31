#!/usr/bin/env python3
"""OmniSurface Native `axond` Bridge + Dual Pixel/Semantic Cross-Machine AI Co-Pilot.

Unifies OmniSurface with Axon OS's native `axond` control plane (Waves D0–D6):
  1. Live `AF_UNIX` length-prefixed (`>I`) JSON-RPC (`axon.os.rpc/1`) client to `axond`,
     with graceful offline shadow fallback when no live daemon socket is mounted:
       - `hud()`                       -> `desktop.hud` (live Worlds, Agent Rooms, KVM slots, Morning Diffs)
       - `rooms_list/create/destroy()` -> `desktop.room_*`
       - `kvm_run(cmd)`                -> `world.ephemeral_run` (`isolation: "microvm"`, `taint: "untrusted_external"`)
       - `morning_diffs()`, `approve_diff()`, `dismiss_diff()` -> `rsi.pending_diffs|approve_diff|dismiss_diff`
       - `rsi_pause()`, `rsi_resume()`, `rsi_inbox_push()`, `rsi_idle_tick()`
       - `fleet_panic_kill()`          -> `desktop.panic_kill` (`Super+Escape` instant kill-all)
  2. Dual Pixel + Semantic Cross-Machine AI Co-Pilot (`CrossMachineCopilotGate`):
       - Pairs remote peer pixel/window/DOM context with local `axond` KVM Worlds.
       - Enforces strict `untrusted_external` taint boundary + HMAC-SHA256 OS Approval Grants
         minted strictly outside the remote/web DOM (fails closed with `CrossMachineTaintDenied`).

HARD SAFETY: CPU / GPU-0 ONLY. Unconditionally refuses GPU-1 tokens and frozen baselines.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import secrets
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

SCHEMA = "axon.omniworld.omnisurface_axond_bridge/1"
AXOND_RPC_SCHEMA = "axon.os.rpc/1"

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


class AxondBridgePolicyError(PermissionError):
    """Fail-closed policy or taint violation in OmniSurface axond bridge."""


def assert_safe_text(text: str, field: str = "input") -> str:
    low = str(text or "").lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise AxondBridgePolicyError(f"GPU-1 token {tok!r} unconditionally refused in {field}")
    for fname in FROZEN_BASELINES:
        if fname in low:
            raise AxondBridgePolicyError(f"Frozen baseline {fname!r} unconditionally refused in {field}")
    return text


class CrossMachineCopilotGate:
    """Dual Pixel+Semantic Cross-Machine AI Co-Pilot with HMAC-SHA256 OS Approval Gate."""

    def __init__(self, os_secret: bytes | None = None) -> None:
        self._secret = os_secret if (os_secret and len(os_secret) >= 16) else secrets.token_bytes(32)

    def mint_os_approval(self, action_kind: str, target_peer: str, target_spec: str, nonce: str = "") -> dict[str, str]:
        n = nonce or secrets.token_hex(12)
        payload = f"axon.omnisurface.copilot_grant/1\0{action_kind}\0{target_peer}\0{target_spec}\0{n}".encode("utf-8")
        sig = hmac.new(self._secret, payload, hashlib.sha256).hexdigest()
        return {
            "action_kind": action_kind,
            "target_peer": target_peer,
            "target_spec": target_spec,
            "nonce": n,
            "sig_hex": sig,
        }

    def authorize_action(
        self,
        source_taint: str,
        action_kind: str,
        target_peer: str,
        target_spec: str,
        grant: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        assert_safe_text(f"{action_kind} {target_peer} {target_spec}", "copilot_action")
        read_only_kinds = {"inspect", "summarize", "dom_tree", "window_tree", "capture_tile"}
        if action_kind in read_only_kinds:
            return {"authorized": True, "mode": "read_only", "source_taint": source_taint}
        if source_taint == "clean":
            return {"authorized": True, "mode": "clean_origin", "source_taint": source_taint}

        # Untrusted remote/web pixels or DOM triggering write/shell/file mutations MUST carry OS HMAC grant!
        if not isinstance(grant, dict):
            raise AxondBridgePolicyError(
                f"CrossMachineTaintDenied: untrusted source cannot run {action_kind!r} on {target_peer!r} without OS approval grant"
            )
        if (
            grant.get("action_kind") != action_kind
            or grant.get("target_peer") != target_peer
            or grant.get("target_spec") != target_spec
        ):
            raise AxondBridgePolicyError("InvalidOsApprovalGrant: action/peer/spec mismatch")
        expected = self.mint_os_approval(action_kind, target_peer, target_spec, str(grant.get("nonce") or ""))
        if not hmac.compare_digest(str(grant.get("sig_hex") or ""), expected["sig_hex"]):
            raise AxondBridgePolicyError("InvalidOsApprovalGrant: HMAC verification failed")
        return {"authorized": True, "mode": "os_grant_verified", "source_taint": source_taint}

    def plan_cross_machine_workflow(
        self,
        goal: str,
        source_peer: str = "megapc",
        sandbox_peer: str = "local",
    ) -> dict[str, Any]:
        assert_safe_text(f"{goal} {source_peer} {sandbox_peer}", "copilot_goal")
        return {
            "schema": "axon.omnisurface.copilot_plan/1",
            "goal": goal,
            "source_peer": source_peer,
            "sandbox_peer": sandbox_peer,
            "steps": [
                {
                    "step": 1,
                    "peer": source_peer,
                    "modality": "pixel+semantic_dom",
                    "action": "inspect",
                    "output_taint": "untrusted_external",
                    "requires_os_grant": False,
                },
                {
                    "step": 2,
                    "peer": sandbox_peer,
                    "modality": "axond_warm_kvm",
                    "action": "kvm_verify",
                    "output_taint": "untrusted_external",
                    "requires_os_grant": True,
                },
                {
                    "step": 3,
                    "peer": sandbox_peer,
                    "modality": "morning_diff_cas",
                    "action": "stage_morning_diff",
                    "output_taint": "clean",
                    "requires_os_grant": True,
                },
            ],
        }


class OmniSurfaceAxondBridge:
    """Live `axond` AF_UNIX RPC bridge with graceful offline shadow fallback."""

    def __init__(self, socket_path: str | Path | None = None, os_secret: bytes | None = None) -> None:
        env_sock = os.environ.get("AXOND_SOCKET")
        self._socket_path: Path | None = Path(socket_path) if socket_path else (Path(env_sock) if env_sock else None)
        self._lock = threading.Lock()
        self._rpc_id = 1
        self.copilot = CrossMachineCopilotGate(os_secret=os_secret)

        # Offline shadow state (used only when live `axond` socket is unavailable)
        self._shadow_gen = 0
        self._shadow_paused = False
        self._shadow_rooms: dict[str, dict[str, Any]] = {}
        self._shadow_diffs: dict[str, dict[str, Any]] = {}
        self._shadow_inbox: list[dict[str, Any]] = []
        self._shadow_seq = 1

    def is_live_connected(self) -> bool:
        return bool(self._socket_path and self._socket_path.exists())

    def set_socket_path(self, socket_path: str | Path | None) -> None:
        with self._lock:
            self._socket_path = Path(socket_path) if socket_path else None

    def _rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        assert_safe_text(json.dumps(params, sort_keys=True), method)
        if not self.is_live_connected():
            raise ConnectionError("axond socket not connected")
        with self._lock:
            rid = self._rpc_id
            self._rpc_id += 1
            sock_path = str(self._socket_path)
        body = json.dumps({"schema": AXOND_RPC_SCHEMA, "id": rid, "method": method, "params": params}).encode("utf-8")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(10.0)
            s.connect(sock_path)
            s.sendall(struct.pack(">I", len(body)) + body)
            hdr = b""
            while len(hdr) < 4:
                chunk = s.recv(4 - len(hdr))
                if not chunk:
                    raise EOFError("short axond frame header")
                hdr += chunk
            n = struct.unpack(">I", hdr)[0]
            buf = b""
            while len(buf) < n:
                chunk = s.recv(n - len(buf))
                if not chunk:
                    raise EOFError("short axond frame body")
                buf += chunk
            resp = json.loads(buf.decode("utf-8"))
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error") or f"axond {method} failed")
        return resp.get("result") or {}

    def _call_or_shadow(self, method: str, params: dict[str, Any], shadow_fn) -> dict[str, Any]:
        if self.is_live_connected():
            res = self._rpc(method, params)
            return {"ok": True, "live_axond": True, "method": method, "result": res}
        res = shadow_fn()
        return {"ok": True, "live_axond": False, "method": method, "result": res}

    def hud(self) -> dict[str, Any]:
        def _shadow() -> dict[str, Any]:
            with self._lock:
                r_cnt = len(self._shadow_rooms)
                d_cnt = len(self._shadow_diffs)
                paused = self._shadow_paused
            return {
                "schema": "axon.os.hud/1",
                "active_worlds": r_cnt,
                "agent_rooms": r_cnt,
                "warm_kvm_ready": 0,
                "warm_kvm_target": 0,
                "gpu0_status": "online(ro)",
                "gpu1_status": "isolated(prod)",
                "pending_morning_diffs": d_cnt,
                "rsi_paused": paused,
                "text": f"AXON W:{r_cnt} R:{r_cnt} KVM:0/0 RSI:{'PAUSED' if paused else 'OK'}" + (f" +{d_cnt}diff" if d_cnt else ""),
                "class": "paused" if paused else ("attention" if d_cnt else "healthy"),
            }
        return self._call_or_shadow("desktop.hud", {}, _shadow)

    def room_create(self, name: str, workspace_id: int = 2, isolation: str = "landlock") -> dict[str, Any]:
        assert_safe_text(name, "room_name")
        def _shadow() -> dict[str, Any]:
            with self._lock:
                rid = f"room_{self._shadow_seq}_{name}"
                self._shadow_seq += 1
                room = {
                    "room_id": rid,
                    "name": name,
                    "workspace_id": int(workspace_id),
                    "world_id": f"w_{rid}",
                    "isolation_tier": isolation,
                    "border_color": "#ef4444" if isolation == "microvm" else "#f59e0b",
                }
                self._shadow_rooms[rid] = room
                return dict(room)
        return self._call_or_shadow(
            "desktop.room_create",
            {"name": name, "workspace_id": int(workspace_id), "isolation": isolation},
            _shadow,
        )

    def rooms_list(self) -> dict[str, Any]:
        def _shadow() -> dict[str, Any]:
            with self._lock:
                rooms = list(self._shadow_rooms.values())
            return {"count": len(rooms), "rooms": rooms}
        return self._call_or_shadow("desktop.room_list", {}, _shadow)

    def room_destroy(self, room_id: str) -> dict[str, Any]:
        assert_safe_text(room_id, "room_id")
        def _shadow() -> dict[str, Any]:
            with self._lock:
                self._shadow_rooms.pop(room_id, None)
            return {"destroyed": True, "room_id": room_id}
        return self._call_or_shadow("desktop.room_destroy", {"room_id": room_id}, _shadow)

    def kvm_run(self, cmd_str: str) -> dict[str, Any]:
        assert_safe_text(cmd_str, "kvm_cmd")
        def _shadow() -> dict[str, Any]:
            return {
                "exit_code": 0,
                "stdout": f"[shadow_kvm] {cmd_str}\n",
                "stderr": "",
                "isolation": "microvm_shadow",
                "taint": "untrusted_external",
            }
        out = self._call_or_shadow(
            "world.ephemeral_run",
            {"base_gen": 0, "isolation": "microvm", "program": "/bin/sh", "args": ["-c", cmd_str]},
            _shadow,
        )
        out["result"]["taint"] = "untrusted_external"
        return out

    def rsi_inbox_push(
        self,
        kind: str,
        source_app: str,
        summary: str,
        label: str = "omni_opt",
        abba_speedup_x: float = 1.25,
        min_speedup_x: float = 1.05,
    ) -> dict[str, Any]:
        assert_safe_text(f"{source_app} {summary} {label}", "rsi_inbox")
        def _shadow() -> dict[str, Any]:
            with self._lock:
                iid = f"inbox_{self._shadow_seq}"
                self._shadow_seq += 1
                item = {
                    "item_id": iid,
                    "kind": kind,
                    "source_app": source_app,
                    "label": label,
                    "summary": summary,
                    "abba_speedup_x": float(abba_speedup_x),
                    "min_speedup_x": float(min_speedup_x),
                }
                self._shadow_inbox.append(item)
                return dict(item)
        return self._call_or_shadow(
            "rsi.inbox_push",
            {
                "kind": kind,
                "source_app": source_app,
                "summary": summary,
                "label": label,
                "verify_program": "/bin/true",
                "abba_speedup_x": float(abba_speedup_x),
                "min_speedup_x": float(min_speedup_x),
            },
            _shadow,
        )

    def rsi_idle_tick(self, screen_locked: bool = True, power_safe: bool = True) -> dict[str, Any]:
        def _shadow() -> dict[str, Any]:
            with self._lock:
                if self._shadow_paused:
                    return {"ran": False, "reason": "rsi_paused"}
                if not screen_locked or not power_safe:
                    return {"ran": False, "reason": "not_idle_or_power_unsafe"}
                if not self._shadow_inbox:
                    return {"ran": False, "reason": "inbox_empty"}
                it = self._shadow_inbox.pop(0)
                did = f"mdiff_{self._shadow_seq}"
                self._shadow_seq += 1
                card = {
                    "diff_id": did,
                    "label": it["label"],
                    "summary": it["summary"],
                    "base_gen": self._shadow_gen,
                    "abba_speedup_x": it["abba_speedup_x"],
                    "status": "pending",
                }
                self._shadow_diffs[did] = card
                return {"ran": True, "reason": "staged_morning_diff", "staged_diff": dict(card)}
        return self._call_or_shadow(
            "rsi.idle_tick",
            {"screen_locked": bool(screen_locked), "power_safe": bool(power_safe)},
            _shadow,
        )

    def morning_diffs(self) -> dict[str, Any]:
        def _shadow() -> dict[str, Any]:
            with self._lock:
                diffs = list(self._shadow_diffs.values())
            return {"count": len(diffs), "diffs": diffs}
        return self._call_or_shadow("rsi.pending_diffs", {}, _shadow)

    def approve_diff(self, diff_id: str) -> dict[str, Any]:
        assert_safe_text(diff_id, "diff_id")
        def _shadow() -> dict[str, Any]:
            with self._lock:
                card = self._shadow_diffs.pop(diff_id, None)
                if not card:
                    raise RuntimeError(f"MorningDiffNotFound: {diff_id}")
                self._shadow_gen += 1
                card["status"] = "approved"
                return {"approved": True, "new_gen": self._shadow_gen, "card": card}
        return self._call_or_shadow("rsi.approve_diff", {"diff_id": diff_id}, _shadow)

    def dismiss_diff(self, diff_id: str) -> dict[str, Any]:
        assert_safe_text(diff_id, "diff_id")
        def _shadow() -> dict[str, Any]:
            with self._lock:
                card = self._shadow_diffs.pop(diff_id, None)
                if not card:
                    raise RuntimeError(f"MorningDiffNotFound: {diff_id}")
                card["status"] = "dismissed"
                return {"dismissed": True, "card": card}
        return self._call_or_shadow("rsi.dismiss_diff", {"diff_id": diff_id}, _shadow)

    def rsi_pause(self, paused: bool) -> dict[str, Any]:
        method = "rsi.pause" if paused else "rsi.resume"
        def _shadow() -> dict[str, Any]:
            with self._lock:
                self._shadow_paused = bool(paused)
            return {"paused": bool(paused)}
        return self._call_or_shadow(method, {}, _shadow)

    def fleet_panic_kill(self) -> dict[str, Any]:
        def _shadow() -> dict[str, Any]:
            with self._lock:
                n = len(self._shadow_rooms)
                self._shadow_rooms.clear()
            return {
                "schema": "axon.os.panic_kill/1",
                "kill_latch_tripped": True,
                "rooms_terminated": n,
                "worlds_destroyed": n,
                "kvm_slots_drained": 0,
                "desktop_session_preserved": True,
            }
        return self._call_or_shadow("desktop.panic_kill", {}, _shadow)


def _run_self_test() -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[2]
    axond_bin = repo_root / "target" / "release" / "axond"
    live_tested = False

    with tempfile.TemporaryDirectory(prefix="axon_omni_axond_st_") as td:
        sock = Path(td) / "axond.sock"
        root = Path(td) / "root"
        proc = None
        try:
            if axond_bin.is_file():
                proc = subprocess.Popen(
                    [str(axond_bin), "--root", str(root), "--socket", str(sock)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                for _ in range(100):
                    if sock.exists():
                        break
                    time.sleep(0.02)
            bridge = OmniSurfaceAxondBridge(socket_path=sock if sock.exists() else None)
            live_tested = bridge.is_live_connected()

            # 1. Agent Room + HUD
            r_room = bridge.room_create("copilot_repo", workspace_id=3, isolation="landlock")
            assert r_room["ok"] and r_room["result"]["workspace_id"] == 3
            r_hud = bridge.hud()
            assert r_hud["result"]["agent_rooms"] == 1

            # 2. Idle RSI -> Morning Diff -> CAS Approve
            bridge.rsi_inbox_push("slow_launch", "omnisurface", "Speed up peer switch", label="omni_switch_opt")
            r_tick = bridge.rsi_idle_tick(screen_locked=True, power_safe=True)
            assert r_tick["result"]["reason"] == "staged_morning_diff"
            diff_id = r_tick["result"]["staged_diff"]["diff_id"]
            r_app = bridge.approve_diff(diff_id)
            assert r_app["result"]["approved"] is True and r_app["result"]["new_gen"] == 1

            # 3. Fleet Panic Kill preserves daemon & destroys rooms
            r_pk = bridge.fleet_panic_kill()
            assert r_pk["result"]["kill_latch_tripped"] is True
            assert r_pk["result"]["rooms_terminated"] == 1
            assert r_pk["result"]["desktop_session_preserved"] is True

            # 4. Cross-Machine Co-Pilot Taint Gate (HMAC-SHA256 OS Approval)
            plan = bridge.copilot.plan_cross_machine_workflow("debug VS Code error on megapc")
            assert len(plan["steps"]) == 3
            assert bridge.copilot.authorize_action("untrusted_external", "inspect", "megapc", "win_1")["authorized"]
            blocked = False
            try:
                bridge.copilot.authorize_action("untrusted_external", "shell_exec", "megapc", "rm -rf /tmp/x")
            except AxondBridgePolicyError:
                blocked = True
            assert blocked, "Untrusted remote output must fail closed on write/shell without OS grant"
            grant = bridge.copilot.mint_os_approval("file_write", "megapc", "fix.rs")
            assert bridge.copilot.authorize_action("untrusted_external", "file_write", "megapc", "fix.rs", grant)["authorized"]
        finally:
            if proc is not None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()

    return {
        "schema": SCHEMA,
        "self_test_pass": True,
        "live_axond_verified": live_tested,
        "copilot_taint_gate_verified": True,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="OmniSurface Native axond Bridge")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        print(json.dumps(_run_self_test(), indent=2))
        return 0
    print(json.dumps(OmniSurfaceAxondBridge().hud(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
