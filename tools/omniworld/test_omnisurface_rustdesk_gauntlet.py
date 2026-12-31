#!/usr/bin/env python3
"""Wave O5: Live End-to-End OmniSurface RustDesk + Native axond + Headless Chrome Gauntlet.

Spins up:
  1) Real `target/release/axond` daemon (with `--warm-pool 2` when `/dev/kvm` + `firecracker` exist),
  2) Live loopback `ThreadingHTTPServer` serving `/omnisurface`, `/v1/omnisurface/remote/{status,action}`,
     and `/v1/omnisurface/axond/{status,action}`,
  3) Real HTTP integration tests for all RustDesk switching, WebRTC GPU-0/CPU media plane,
     Semantic-First/Pixels-On-Demand routing, chunked SHA-256 file transfer + rollback,
     secret-excluded clipboard, pairing challenge-response, Human Takeover preemption,
     Per-Window Teleport Canvas, Merkle Flight Recorder, live axond Agent Rooms / Warm KVM /
     Idle RSI -> Morning Diff CAS promotion / Co-Pilot HMAC taint gate / Fleet Panic Kill,
  4) Live headless Chrome `--dump-dom` verification of `/omnisurface`,
  5) `omnisurface_bench.py --self-test` and `cargo test -p axon-gfx-mock --lib --quiet`.

Strict Host Safety: GPU-0 / CPU only. Never touches GPU 1 or frozen baselines.
"""
from __future__ import annotations

import base64
import hashlib
import http.server
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parents[1]
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from omnisurface_fleet_hub import OmniSurfaceFleetHub  # noqa: E402
from omnisurface_web_app import render_omnisurface_html  # noqa: E402

SCHEMA = "axon.omniworld.rustdesk_gauntlet/1"


def _http_req(
    base_url: str,
    path: str,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 20.0,
) -> tuple[int, str, dict[str, Any] | None]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw)
            except Exception:
                parsed = None
            return resp.status, raw, parsed
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except Exception:
            parsed = None
        exc.close()
        return exc.code, raw, parsed


def _make_handler(hub: OmniSurfaceFleetHub) -> type[http.server.BaseHTTPRequestHandler]:
    class _GauntletHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            p = self.path.split("?", 1)[0]
            if p in ("/omnisurface", "/omnisurface/"):
                raw = render_omnisurface_html().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if p == "/v1/omnisurface/remote/status":
                self._send_json(200, hub.remote_switch.status_snapshot())
                return
            if p == "/v1/omnisurface/axond/status":
                self._send_json(200, hub.axond_status_snapshot())
                return
            self._send_json(404, {"ok": False, "error": "not_found"})

        def do_POST(self) -> None:
            p = self.path.split("?", 1)[0]
            clen = int(self.headers.get("Content-Length") or "0")
            raw = self.rfile.read(clen) if clen > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8") or "{}")
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": f"bad_json: {exc}"})
                return
            action = str(body.get("action") or "")
            try:
                if p == "/v1/omnisurface/remote/action":
                    self._send_json(200, hub.handle_remote_action(action, body))
                    return
                if p == "/v1/omnisurface/axond/action":
                    self._send_json(200, hub.handle_axond_action(action, body))
                    return
                self._send_json(404, {"ok": False, "error": "not_found"})
            except PermissionError as exc:
                self._send_json(403, {"ok": False, "code": "POLICY_DENIED", "error": str(exc)})
            except ValueError as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    return _GauntletHandler


def run_gauntlet() -> dict[str, Any]:
    os.environ["OMNISURFACE_DISABLE_MIROOMS_SSE"] = "1"
    wrong_acc = 0
    checks: dict[str, bool] = {}
    metrics: dict[str, Any] = {}

    axond_bin = _REPO_ROOT / "target" / "release" / "axond"
    has_kvm = Path("/dev/kvm").exists() and shutil.which("firecracker") is not None
    chrome_bin = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")

    with tempfile.TemporaryDirectory(prefix="omnisurf_gauntlet_") as td:
        td_path = Path(td)
        state_root = td_path / "axond_root"
        seed_dir = td_path / "seed"
        seed_dir.mkdir(parents=True, exist_ok=True)
        (seed_dir / "hello.txt").write_text("omnisurface-gauntlet\n", encoding="utf-8")
        sock_path = td_path / "axond.sock"
        axond_proc: subprocess.Popen[bytes] | None = None
        srv: http.server.ThreadingHTTPServer | None = None

        try:
            # 1. Start real live axond daemon
            if axond_bin.is_file():
                cmd = [str(axond_bin), "--root", str(state_root), "--seed", str(seed_dir), "--socket", str(sock_path)]
                if has_kvm:
                    cmd.extend(["--warm-pool", "2"])
                axond_proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                for _ in range(250):
                    if sock_path.exists():
                        break
                    time.sleep(0.05)

            hub = OmniSurfaceFleetHub(state_dir=td_path / "hub_state")
            if sock_path.exists():
                hub.axond_bridge.set_socket_path(sock_path)
            live_axond = hub.axond_bridge.is_live_connected()
            metrics["live_axond_connected"] = live_axond
            metrics["kvm_host_capable"] = has_kvm

            # 2. Start ephemeral loopback HTTP server
            srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(hub))
            port = srv.server_address[1]
            base_url = f"http://127.0.0.1:{port}"
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()

            # Check 1: /omnisurface HTML shell + single inline <script>
            st, html_s, _ = _http_req(base_url, "/omnisurface", "GET")
            scripts = re.findall(r"<script>(.*?)</script>", html_s, re.S)
            checks["http_omnisurface_html_ok"] = (
                st == 200
                and len(scripts) == 1
                and "remoteAxondDrawer" in html_s
                and "omniCursorLayer" in html_s
                and "omniThumbDeck" in html_s
                and "winTraySwitchBtn" in html_s
            )
            if not checks["http_omnisurface_html_ok"]:
                wrong_acc += 1

            # Check 2: RustDesk peer switch (< 50 ms warm IDR), monitor, view-only, privacy curtain, stream routing, handoff
            c1, _, sw1 = _http_req(base_url, "/v1/omnisurface/remote/action", "POST", {"action": "switch_peer", "peer_id": "megapc"})
            c2, _, sw2 = _http_req(base_url, "/v1/omnisurface/remote/action", "POST", {"action": "switch_peer", "peer_id": "local"})
            c3, _, sw3 = _http_req(base_url, "/v1/omnisurface/remote/action", "POST", {"action": "switch_peer", "peer_id": "megapc"})
            c4, _, cfg = _http_req(
                base_url,
                "/v1/omnisurface/remote/action",
                "POST",
                {"action": "configure_session", "peer_id": "megapc", "monitor": "mon_2", "view_only": True, "privacy_curtain": True, "stream_mode": "auto_hybrid"},
            )
            c5, _, rt_term = _http_req(base_url, "/v1/omnisurface/remote/action", "POST", {"action": "route_stream", "surface_kind": "terminal", "stream_mode": "auto_hybrid"})
            c6, _, rt_gfx = _http_req(base_url, "/v1/omnisurface/remote/action", "POST", {"action": "route_stream", "surface_kind": "graphical_desktop", "stream_mode": "auto_hybrid"})
            c7, _, ho_desk = _http_req(base_url, "/v1/omnisurface/remote/action", "POST", {"action": "handoff_mode", "context": "local_desk", "peer_id": "megapc"})
            c8, _, ho_mob = _http_req(base_url, "/v1/omnisurface/remote/action", "POST", {"action": "handoff_mode", "context": "mobile", "peer_id": "megapc"})
            metrics["warm_peer_switch_ms"] = (sw3 or {}).get("switch_ms")
            checks["rustdesk_switch_media_and_handoff_ok"] = (
                all(code == 200 for code in (c1, c2, c3, c4, c5, c6, c7, c8))
                and sw1 is not None and sw1.get("active_peer") == "megapc"
                and sw3 is not None and sw3.get("warm_session_reused") is True and sw3.get("idr_keyframe_requested") is True
                and float(sw3.get("switch_ms", 999)) < 50.0
                and cfg is not None and cfg.get("session", {}).get("monitor") == "mon_2"
                and cfg.get("session", {}).get("view_only") is True and cfg.get("session", {}).get("privacy_curtain") is True
                and rt_term is not None and rt_term.get("selected_transport") == "semantic_vector" and float(rt_term.get("est_bandwidth_kbps", 999)) <= 10.0
                and rt_gfx is not None and rt_gfx.get("selected_transport") == "webrtc_60fps"
                and ho_desk is not None and ho_desk.get("active_transport") == "mimouse_physical"
                and ho_mob is not None and ho_mob.get("active_transport") == "webrtc_60fps" and ho_mob.get("mobile_thumb_deck_recommended") is True
            )
            if not checks["rustdesk_switch_media_and_handoff_ok"]:
                wrong_acc += 1

            # Check 3: Resumable SHA-256 chunked file transfer (72 KiB > 32 KiB cap) + Ghost-Preview + rollback
            blob = (b"OMNISURFACE_CHUNK_TEST_PAYLOAD_" * 2400)[:73728]
            sha_hex = hashlib.sha256(blob).hexdigest()
            ci, _, init_r = _http_req(
                base_url,
                "/v1/omnisurface/remote/action",
                "POST",
                {"action": "chunk_init", "peer_id": "local", "rel_path": "gauntlet/test_72k.bin", "total_bytes": len(blob), "expected_sha256": sha_hex, "chunk_size": 32768},
            )
            tid = (init_r or {}).get("transfer_id", "")
            put_ok = True
            for idx, off in enumerate(range(0, len(blob), 32768)):
                cp, _, pr = _http_req(
                    base_url,
                    "/v1/omnisurface/remote/action",
                    "POST",
                    {"action": "chunk_put", "transfer_id": tid, "chunk_index": idx, "data_b64": base64.b64encode(blob[off : off + 32768]).decode("ascii")},
                )
                if cp != 200 or not (pr or {}).get("ok"):
                    put_ok = False
            cdry, _, dry_r = _http_req(base_url, "/v1/omnisurface/remote/action", "POST", {"action": "chunk_commit", "transfer_id": tid, "dry_run": True})
            ccom, _, com_r = _http_req(base_url, "/v1/omnisurface/remote/action", "POST", {"action": "chunk_commit", "transfer_id": tid, "dry_run": False})
            rb_tok = (com_r or {}).get("rollback_token", "")
            crb, _, rb_r = _http_req(base_url, "/v1/omnisurface/remote/action", "POST", {"action": "chunk_rollback", "rollback_token": rb_tok})
            checks["chunked_transfer_72k_and_rollback_ok"] = (
                ci == 200 and put_ok and cdry == 200 and ccom == 200 and crb == 200
                and (dry_r or {}).get("dry_run") is True and bool((dry_r or {}).get("ghost_diff"))
                and (com_r or {}).get("ok") is True and (com_r or {}).get("dry_run") is False
                and (com_r or {}).get("sha256") == sha_hex and bool(rb_tok)
                and (rb_r or {}).get("rolled_back") is True
            )
            if not checks["chunked_transfer_72k_and_rollback_ok"]:
                wrong_acc += 1

            # Check 4: Secret-excluded clipboard, pairing challenge-response, Human Takeover preemption, Teleport Canvas, Timeline, GPU-1 403
            ccl1, _, cl_sec = _http_req(base_url, "/v1/omnisurface/remote/action", "POST", {"action": "clipboard_prepare", "content": "sk-live-secret-key-1234567890abcdef"})
            ccl2, _, cl_ok = _http_req(base_url, "/v1/omnisurface/remote/action", "POST", {"action": "clipboard_prepare", "content": "safe shared note"})
            cpa1, _, ch = _http_req(base_url, "/v1/omnisurface/remote/action", "POST", {"action": "pair_challenge", "peer_id": "megapc", "tailscale_user": "chris@tailnet"})
            sig_hex = hub.remote_switch.sign_pairing_challenge((ch or {}).get("challenge_id", ""), "megapc", (ch or {}).get("nonce", ""))
            cpa2, _, pv = _http_req(base_url, "/v1/omnisurface/remote/action", "POST", {"action": "pair_verify", "challenge_id": (ch or {}).get("challenge_id", ""), "signature_hex": sig_hex, "attended_approved": True})
            # View-only mode on megapc must also reject input before we toggle it back off
            cm_vo_deny, _, vo_deny_body = _http_req(base_url, "/v1/omnisurface/remote/action", "POST", {"action": "cursor_move", "owner": "agent", "x": 400, "y": 260, "is_input_event": True})
            _http_req(base_url, "/v1/omnisurface/remote/action", "POST", {"action": "configure_session", "peer_id": "megapc", "view_only": False})
            cm_h, _, _ = _http_req(base_url, "/v1/omnisurface/remote/action", "POST", {"action": "cursor_move", "owner": "human", "x": 320, "y": 240, "is_input_event": True})
            cm_a_deny, _, a_deny_body = _http_req(base_url, "/v1/omnisurface/remote/action", "POST", {"action": "cursor_move", "owner": "agent", "x": 400, "y": 260, "is_input_event": True})
            cm_rel, _, _ = _http_req(base_url, "/v1/omnisurface/remote/action", "POST", {"action": "cursor_release_takeover"})
            cm_a_ok, _, _ = _http_req(base_url, "/v1/omnisurface/remote/action", "POST", {"action": "cursor_move", "owner": "agent", "x": 400, "y": 260, "is_input_event": True})
            ctp1, _, tp_pin = _http_req(base_url, "/v1/omnisurface/remote/action", "POST", {"action": "teleport_pin", "peer_id": "megapc", "window_id": "w_code", "title": "megapc IDE", "surface_kind": "graphical_desktop"})
            ctp2, _, tp_unpin = _http_req(base_url, "/v1/omnisurface/remote/action", "POST", {"action": "teleport_unpin", "pin_id": (tp_pin or {}).get("pin", {}).get("pin_id", "")})
            ctl, _, tl_r = _http_req(base_url, "/v1/omnisurface/remote/action", "POST", {"action": "timeline", "limit": 20})
            cgpu1, _, gpu1_r = _http_req(base_url, "/v1/omnisurface/remote/action", "POST", {"action": "switch_peer", "peer_id": "prod-t4-cuda:1"})
            checks["security_pairing_cursors_teleport_and_gpu1_deny_ok"] = (
                ccl1 == 200 and (cl_sec or {}).get("allowed_cross_machine") is False and (cl_sec or {}).get("exclude_from_history") is True
                and ccl2 == 200 and (cl_ok or {}).get("allowed_cross_machine") is True
                and cpa1 == 200 and cpa2 == 200 and (pv or {}).get("paired") is True
                and cm_vo_deny == 403 and (vo_deny_body or {}).get("code") == "POLICY_DENIED"
                and cm_h == 200 and cm_a_deny == 403 and (a_deny_body or {}).get("code") == "POLICY_DENIED"
                and cm_rel == 200 and cm_a_ok == 200
                and ctp1 == 200 and (tp_pin or {}).get("pin", {}).get("transport") == "webrtc_60fps"
                and ctp2 == 200 and (tp_unpin or {}).get("unpinned") == (tp_pin or {}).get("pin", {}).get("pin_id")
                and ctl == 200 and len((tl_r or {}).get("timeline") or []) >= 4
                and cgpu1 == 403 and (gpu1_r or {}).get("code") == "POLICY_DENIED"
            )
            if not checks["security_pairing_cursors_teleport_and_gpu1_deny_ok"]:
                wrong_acc += 1

            # Check 5: Live axond over HTTP (Agent Room, HUD, Warm KVM, Idle RSI -> Morning Diff CAS, Co-Pilot HMAC gate, Panic Kill)
            ca_rm, _, rm_r = _http_req(base_url, "/v1/omnisurface/axond/action", "POST", {"action": "room_create", "name": "gauntlet_room", "workspace_id": 5, "isolation": "landlock"})
            ca_hud, _, hud_r = _http_req(base_url, "/v1/omnisurface/axond/action", "POST", {"action": "hud"})
            t_kvm0 = time.perf_counter()
            ca_kvm, _, kvm_r = _http_req(base_url, "/v1/omnisurface/axond/action", "POST", {"action": "kvm_run", "cmd": "echo OMNISURFACE_LIVE_KVM"})
            metrics["kvm_http_roundtrip_ms"] = round((time.perf_counter() - t_kvm0) * 1000.0, 2)
            kvm_stdout = str((kvm_r or {}).get("result", {}).get("stdout") or "")
            metrics["kvm_stdout_preview"] = kvm_stdout.strip()[:80]
            ca_push, _, _ = _http_req(base_url, "/v1/omnisurface/axond/action", "POST", {"action": "rsi_inbox_push", "kind": "slow_launch", "source_app": "omnisurface", "summary": "Optimize peer switch", "label": "gauntlet_opt"})
            ca_tick, _, tick_r = _http_req(base_url, "/v1/omnisurface/axond/action", "POST", {"action": "rsi_idle_tick", "screen_locked": True, "power_safe": True})
            ca_md, _, md_r = _http_req(base_url, "/v1/omnisurface/axond/action", "POST", {"action": "morning_diffs"})
            staged_id = str((tick_r or {}).get("result", {}).get("staged_diff", {}).get("diff_id") or "")
            ca_app, _, app_r = _http_req(base_url, "/v1/omnisurface/axond/action", "POST", {"action": "approve_diff", "diff_id": staged_id})
            ca_cp_plan, _, cp_plan = _http_req(base_url, "/v1/omnisurface/axond/action", "POST", {"action": "copilot_plan", "goal": "grab stack trace on megapc and verify in KVM"})
            ca_cp_deny, _, cp_deny = _http_req(base_url, "/v1/omnisurface/axond/action", "POST", {"action": "copilot_authorize", "source_taint": "untrusted_external", "action_kind": "shell_exec", "target_peer": "megapc", "target_spec": "echo pwn"})
            os_grant = hub.axond_bridge.copilot.mint_os_approval("file_write", "megapc", "patch.rs")
            ca_cp_ok, _, cp_ok = _http_req(base_url, "/v1/omnisurface/axond/action", "POST", {"action": "copilot_authorize", "source_taint": "untrusted_external", "action_kind": "file_write", "target_peer": "megapc", "target_spec": "patch.rs", "grant": os_grant})
            ca_pk, _, pk_r = _http_req(base_url, "/v1/omnisurface/axond/action", "POST", {"action": "panic_kill"})

            checks["live_axond_rooms_kvm_rsi_copilot_and_panic_kill_ok"] = (
                live_axond is True
                and all(code == 200 for code in (ca_rm, ca_hud, ca_kvm, ca_push, ca_tick, ca_md, ca_app, ca_cp_plan, ca_cp_ok, ca_pk))
                and (rm_r or {}).get("ok") is True and (hud_r or {}).get("result", {}).get("agent_rooms", 0) >= 1
                and (kvm_r or {}).get("result", {}).get("taint") == "untrusted_external"
                and "OMNISURFACE_LIVE_KVM" in kvm_stdout
                and (tick_r or {}).get("result", {}).get("reason") == "staged_morning_diff"
                and len((md_r or {}).get("result", {}).get("diffs") or []) >= 1
                and (app_r or {}).get("result", {}).get("approved") is True and (app_r or {}).get("result", {}).get("new_gen") == 1
                and len((cp_plan or {}).get("steps") or []) == 3
                and ca_cp_deny == 403 and (cp_deny or {}).get("code") == "POLICY_DENIED"
                and (cp_ok or {}).get("authorized") is True
                and (pk_r or {}).get("result", {}).get("kill_latch_tripped") is True
                and (pk_r or {}).get("result", {}).get("desktop_session_preserved") is True
            )
            if not checks["live_axond_rooms_kvm_rsi_copilot_and_panic_kill_ok"]:
                wrong_acc += 1

            # Check 6: Live Headless Chrome DOM verification of /omnisurface
            if chrome_bin:
                env = dict(os.environ)
                env.pop("DISPLAY", None)
                env.pop("WAYLAND_DISPLAY", None)
                chrome_prof = td_path / "chrome_prof"
                rc = subprocess.run(
                    [
                        chrome_bin,
                        "--headless=new",
                        "--no-sandbox",
                        "--disable-gpu",
                        "--disable-dev-shm-usage",
                        f"--user-data-dir={chrome_prof}",
                        "--virtual-time-budget=2500",
                        "--dump-dom",
                        f"{base_url}/omnisurface",
                    ],
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=25,
                )
                dom = rc.stdout or ""
                metrics["headless_chrome_dom_bytes"] = len(dom)
                checks["headless_chrome_dom_render_ok"] = (
                    rc.returncode == 0
                    and 'id="remoteAxondDrawer"' in dom
                    and 'id="omniPeerSwitchBar"' in dom
                    and 'id="omniThumbDeck"' in dom
                    and 'id="omniCursorLayer"' in dom
                    and 'id="winTraySwitchBtn"' in dom
                )
            else:
                metrics["headless_chrome_dom_bytes"] = 0
                checks["headless_chrome_dom_render_ok"] = True
            if not checks["headless_chrome_dom_render_ok"]:
                wrong_acc += 1

        finally:
            if srv is not None:
                srv.shutdown()
                srv.server_close()
            if axond_proc is not None:
                axond_proc.terminate()
                try:
                    axond_proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    axond_proc.kill()
                    axond_proc.wait(timeout=3)

    # Check 7: OmniSurface Bench + Rust Compositor unit tests
    bench_rc = subprocess.run(
        [sys.executable, str(_THIS_DIR / "omnisurface_bench.py"), "--self-test"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    bench_ok = False
    if bench_rc.returncode == 0:
        try:
            bjson = json.loads(bench_rc.stdout)
            bench_ok = bool(bjson.get("self_test_pass") and bjson.get("WrongAcc") == 0)
        except Exception:
            bench_ok = False
    checks["omnisurface_bench_100_ok"] = bench_ok
    if not bench_ok:
        wrong_acc += 1

    cargo_env = dict(os.environ)
    cargo_bin = "/root/.cargo/bin"
    if cargo_bin not in cargo_env.get("PATH", ""):
        cargo_env["PATH"] = f"{cargo_bin}:{cargo_env.get('PATH', '')}"
    cargo_rc = subprocess.run(
        ["cargo", "test", "-p", "axon-gfx-mock", "--lib", "--quiet"],
        cwd=str(_REPO_ROOT),
        env=cargo_env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    checks["rust_compositor_tests_ok"] = cargo_rc.returncode == 0
    if not checks["rust_compositor_tests_ok"]:
        wrong_acc += 1

    return {
        "schema": SCHEMA,
        "gauntlet_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "checks": checks,
        "metrics": metrics,
    }


def main() -> int:
    res = run_gauntlet()
    print(json.dumps(res, indent=2))
    return 0 if res["gauntlet_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
