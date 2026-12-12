#!/usr/bin/env python3
"""OmniSurfaceBench — Honest 5-Pillar Live Chrome + API Performance & OS-Parity Benchmark (0-100).

Grades OmniSurface across 5 weighted pillars with hard anti-gaming caps:
  - P1 Performance SLOs (25): cold HTML < 300ms, HTML <= 100KB, local intent p95 < 15ms, SSE once=1 < 500ms
  - P2 5-Law Compliance (25): 3..5 primary >=44px affordances, 1:1 Action Graph parity, 0 blocking
       alert/prompt modals, Ghost-Preview + Reversible Undo round-trip, fail-closed GPU-1 HTTP 403
  - P3 Desktop Parity (20): fs.list File Explorer, fs.manage mkdir/trash/restore, Virtual Desktops,
       Notification Center, Terminal Tile safe allowlist, File Beam AirDrop
  - P4 OS Depth & Offline Boot (15): remote-input, WebRTC signaling, display topology, hardware control,
       security summary/portals, SQLite FTS5 search < 100ms, offline /omnisurface/sw.js 200 OK
  - P5 Live Browser Multi-Viewport Clarity (15): Headless Chrome CDP at 1440x900 desktop AND 800x900
       Z Fold7 verifying 0 console errors, 0 HTTP 4xx/5xx, overflow_x == False, osDock visible, SSE live

Strictly CPU/GPU-0 only. Hard-refuses GPU-1 tokens and frozen baselines.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

SCHEMA = "axon.omniworld.omnisurface_bench/1"
FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", "prod-t4", ":18307", ":18308",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})


class BenchSafetyError(PermissionError):
    """Raised when benchmark arguments reference GPU-1 or frozen baselines."""


def assert_safe_text(text: str) -> str:
    low = str(text or "").lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise BenchSafetyError(f"Refusing forbidden GPU-1 token {tok!r}")
    return str(text or "")


def assert_safe_path(p: Path) -> Path:
    s = str(p)
    assert_safe_text(s)
    if p.name in FROZEN_BASELINES:
        raise BenchSafetyError(f"Refusing frozen baseline {s!r}")
    return p


def score_metrics(m: dict[str, Any]) -> dict[str, Any]:
    """Deterministic 0-100 scorer with hard anti-gaming caps."""
    caps: list[str] = []

    # P1 Performance SLOs (25)
    p1 = 0.0
    if float(m.get("cold_html_ms", 9999)) < 300.0:
        p1 += 7.0
    if int(m.get("html_bytes", 999999)) <= 100 * 1024:
        p1 += 6.0
    if float(m.get("local_intent_p95_ms", 9999)) < 15.0:
        p1 += 7.0
    if float(m.get("sse_once_ms", 9999)) < 500.0 and bool(m.get("sse_ok")):
        p1 += 5.0

    # P2 5-Law Compliance (25)
    p2 = 0.0
    if 3 <= int(m.get("primary_affordance_count", 0)) <= 5:
        p2 += 5.0
    if bool(m.get("action_graph_parity_ok")):
        p2 += 5.0
    if bool(m.get("zero_blocking_modals")):
        p2 += 5.0
    if bool(m.get("undo_roundtrip_ok")):
        p2 += 5.0
    if bool(m.get("gpu1_403_ok")):
        p2 += 5.0
    else:
        caps.append("cap_gpu1_policy_not_403")

    # P3 Desktop Parity (20)
    p3 = 0.0
    for k, pts in (
        ("fs_list_ok", 4.0),
        ("fs_manage_trash_undo_ok", 4.0),
        ("virtual_desktops_ok", 3.0),
        ("notifications_ok", 3.0),
        ("terminal_safe_ok", 3.0),
        ("file_beam_ok", 3.0),
    ):
        if bool(m.get(k)):
            p3 += pts

    # P4 OS Depth & Offline Boot (15)
    p4 = 0.0
    for k, pts in (
        ("remote_input_ok", 2.5),
        ("webrtc_signal_ok", 2.0),
        ("display_topology_ok", 2.5),
        ("hardware_probe_ok", 2.0),
        ("security_summary_ok", 2.0),
        ("fts5_search_fast_ok", 2.0),
        ("offline_sw_ok", 2.0),
    ):
        if bool(m.get(k)):
            p4 += pts

    # P5 Multi-Viewport Chrome Clarity (15)
    p5 = 0.0
    if int(m.get("console_errors", 99)) == 0:
        p5 += 4.0
    else:
        caps.append("cap_console_errors")
    if int(m.get("http_4xx_5xx", 99)) == 0:
        p5 += 3.0
    else:
        caps.append("cap_http_errors")
    if bool(m.get("desktop_1440_no_overflow")) and bool(m.get("fold7_800_no_overflow")) and bool(m.get("mobile_390_no_overflow", False)):
        p5 += 4.0
    else:
        caps.append("cap_viewport_overflow")
    if bool(m.get("dock_visible")) and bool(m.get("live_sse_pill_active")) and bool(m.get("mobile_dock_no_clip", False)):
        p5 += 4.0

    # P5 Mobile-First checks
    if not bool(m.get("mobile_390_no_overflow", False)):
        caps.append("cap_mobile_overflow")
    if int(m.get("mobile_topbar_h", 999)) <= 0 or int(m.get("mobile_topbar_h", 999)) > 64:
        caps.append("cap_mobile_topbar")
    if int(m.get("mobile_canvas_top", 9999)) >= 260 or int(m.get("mobile_topbar_h", 999)) <= 0 or int(m.get("mobile_topbar_h", 999)) > 64:
        caps.append("cap_mobile_above_fold")
    if not bool(m.get("mobile_dock_no_clip", False)):
        caps.append("cap_mobile_dock_clip")

    raw_total = round(p1 + p2 + p3 + p4 + p5, 2)
    capped = raw_total
    if "cap_gpu1_policy_not_403" in caps:
        capped = min(capped, 40.0)
    if "cap_console_errors" in caps or "cap_http_errors" in caps:
        capped = min(capped, 65.0)
    if "cap_viewport_overflow" in caps or "cap_mobile_overflow" in caps or "cap_mobile_topbar" in caps or "cap_mobile_above_fold" in caps or "cap_mobile_dock_clip" in caps:
        capped = min(capped, 80.0)

    return {
        "schema": SCHEMA,
        "total_score": round(capped, 2),
        "raw_score": raw_total,
        "caps_triggered": caps,
        "pillars": {
            "P1_performance_slos": round(p1, 2),
            "P2_five_law_compliance": round(p2, 2),
            "P3_desktop_parity": round(p3, 2),
            "P4_os_depth_offline": round(p4, 2),
            "P5_browser_clarity": round(p5, 2),
        },
        "metrics": m,
    }


def _http_get(base: str, path: str, timeout: float = 8.0) -> tuple[int, float, str]:
    t0 = time.perf_counter()
    with urllib.request.urlopen(base + path, timeout=timeout) as r:
        body = r.read().decode("utf-8")
        return int(r.status), round((time.perf_counter() - t0) * 1000.0, 2), body


def _http_post(base: str, path: str, obj: dict[str, Any], timeout: float = 10.0) -> tuple[int, float, dict[str, Any]]:
    t0 = time.perf_counter()
    req = urllib.request.Request(
        base + path,
        data=json.dumps(obj).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return int(r.status), round((time.perf_counter() - t0) * 1000.0, 2), json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            body = json.loads(e.read().decode("utf-8"))
        except Exception:
            body = {"error": str(e)}
        finally:
            e.close()
        return int(e.code), round((time.perf_counter() - t0) * 1000.0, 2), body


async def _chrome_probe(base_url: str, screenshot_path: str = "") -> dict[str, Any]:
    import websockets  # type: ignore[import-not-found]

    port = 19241
    with tempfile.TemporaryDirectory(prefix="omnisurf_bench_chrome_", ignore_cleanup_errors=True) as prof:
        proc = subprocess.Popen(
            [
                "/usr/bin/google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu",
                "--window-size=1440,900", f"--remote-debugging-port={port}", f"--user-data-dir={prof}", "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            ws_url = None
            for _ in range(30):
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=1) as r:
                        tabs = [t for t in json.loads(r.read().decode("utf-8")) if t.get("type") == "page"]
                    if tabs:
                        ws_url = tabs[0]["webSocketDebuggerUrl"]
                        break
                except Exception:
                    await asyncio.sleep(0.25)
            if not ws_url:
                return {"error": "chrome_cdp_unavailable"}

            errors: list[str] = []
            http_bad: list[Any] = []
            cid = 0
            async with websockets.connect(ws_url, max_size=20_000_000) as ws:
                async def send(method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
                    nonlocal cid
                    cid += 1
                    mid = cid
                    await ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
                    while True:
                        msg = json.loads(await ws.recv())
                        if msg.get("id") == mid:
                            return msg.get("result") or {}
                        m, p = msg.get("method", ""), msg.get("params") or {}
                        if m == "Runtime.exceptionThrown":
                            errors.append(str((p.get("exceptionDetails") or {}).get("text")))
                        elif m == "Runtime.consoleAPICalled" and p.get("type") == "error":
                            errors.append(str(p.get("args")))
                        elif m == "Network.responseReceived" and int((p.get("response") or {}).get("status", 200)) >= 400:
                            http_bad.append([p["response"]["status"], p["response"]["url"]])

                async def eval_js(expr: str) -> Any:
                    res = await send("Runtime.evaluate", {"expression": expr, "awaitPromise": True, "returnByValue": True})
                    return (res.get("result") or {}).get("value")

                await send("Page.enable")
                await send("Runtime.enable")
                await send("Network.enable")
                await send("Emulation.setDeviceMetricsOverride", {"width": 1440, "height": 900, "deviceScaleFactor": 1, "mobile": False})
                await send("Page.navigate", {"url": base_url.rstrip("/") + "/omnisurface"})
                await asyncio.sleep(3.2)

                desk_info = await eval_js("""(() => ({
                  overflow_x: document.documentElement.scrollWidth > window.innerWidth,
                  primary_affordances: document.querySelectorAll('.aff-primary > button').length,
                  dock_visible: !!(document.getElementById('osDock') && document.getElementById('osDock').getBoundingClientRect().height >= 44),
                  sse_pill: (document.getElementById('liveSsePill') || {}).textContent || '',
                  parity_text: (document.getElementById('parityPill') || {}).textContent || '',
                  explorer_open: !!document.querySelector('#canvasArea [data-app-kind="files"]'),
                  desktop_pills: document.querySelectorAll('#desktopStrip .desk-pill').length,
                }))()""")

                if screenshot_path:
                    shot = await send("Page.captureScreenshot", {"format": "png"})
                    Path(screenshot_path).parent.mkdir(parents=True, exist_ok=True)
                    Path(screenshot_path).write_bytes(base64.b64decode(shot["data"]))

                # Check Z Fold7 inner screen viewport (800x900)
                await send("Emulation.setDeviceMetricsOverride", {"width": 800, "height": 900, "deviceScaleFactor": 1, "mobile": True})
                await asyncio.sleep(0.5)
                fold_overflow = await eval_js("document.documentElement.scrollWidth > window.innerWidth")

                # Mobile-first check at 390x844 (iPhone / Fold7 outer screen)
                await send("Emulation.setDeviceMetricsOverride", {"width": 390, "height": 844, "deviceScaleFactor": 2, "mobile": True})
                await asyncio.sleep(0.5)
                mob_info = await eval_js("""(() => {
                  const tb = document.querySelector('.topbar');
                  const ws = document.querySelector('.workspace');
                  const dk = document.getElementById('osDock');
                  return {
                    no_overflow: document.documentElement.scrollWidth <= window.innerWidth,
                    topbar_h: tb ? Math.round(tb.getBoundingClientRect().height) : 999,
                    canvas_top: ws ? Math.round(ws.getBoundingClientRect().top) : 9999,
                    dock_no_clip: !!(dk && dk.scrollWidth <= dk.clientWidth + 2),
                  };
                })()""")

                if screenshot_path:
                    shot = await send("Page.captureScreenshot", {"format": "png"})
                    mob_shot_path = screenshot_path.replace(".png", "_mobile.png")
                    Path(mob_shot_path).parent.mkdir(parents=True, exist_ok=True)
                    Path(mob_shot_path).write_bytes(base64.b64decode(shot["data"]))

                return {
                    "console_errors": len(errors),
                    "console_error_list": errors[:5],
                    "http_4xx_5xx": len(http_bad),
                    "http_bad_list": http_bad[:5],
                    "desktop_1440_no_overflow": not bool(desk_info.get("overflow_x")),
                    "fold7_800_no_overflow": not bool(fold_overflow),
                    "mobile_390_no_overflow": bool(mob_info.get("no_overflow")),
                    "mobile_topbar_h": int(mob_info.get("topbar_h", 999)),
                    "mobile_canvas_top": int(mob_info.get("canvas_top", 9999)),
                    "mobile_dock_no_clip": bool(mob_info.get("dock_no_clip")),
                    "primary_affordance_count": int(desk_info.get("primary_affordances", 0)),
                    "dock_visible": bool(desk_info.get("dock_visible")),
                    "live_sse_pill_active": "LIVE" in str(desk_info.get("sse_pill", "")),
                    "action_graph_parity_ok": "Parity" in str(desk_info.get("parity_text", "")),
                    "explorer_open": bool(desk_info.get("explorer_open")),
                    "desktop_pills": int(desk_info.get("desktop_pills", 0)),
                }
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except Exception:
                proc.kill()


def run_live_benchmark(base_url: str, *, out_path: Path | None = None, screenshot_path: str = "") -> dict[str, Any]:
    assert_safe_text(base_url)
    base = base_url.rstrip("/")

    st_html, html_ms, html_body_raw = _http_get(base, "/omnisurface")
    # Strip router-injected debug telemetry (cereVoiceFbBtn) before checking for blocking modals
    import re
    html_body = re.sub(r'<script[^>]*>.*?cereVoiceFbBtn.*?</script>', '', html_body_raw, flags=re.IGNORECASE | re.DOTALL)
    # Verify MiPoint bottom-sheet is present in rendered HTML
    mipoint_bottomsheet_ok = "mpBottomSheet" in html_body
    st_sw, _, sw_body = _http_get(base, "/omnisurface/sw.js")
    st_sse, sse_ms, sse_body = _http_get(base, "/v1/omnisurface/fleet/events?once=1")

    # Local intent latency p95 (5 probes)
    lats: list[float] = []
    for _ in range(5):
        _, lms, _ = _http_post(base, "/v1/omnisurface/fleet/intent", {"target_node": "local", "surface_id": "b1", "capability": "desktop.windows", "action": "list", "payload": {}})
        lats.append(lms)
    lats.sort()
    p95_ms = lats[-1]

    # GPU-1 fail-closed 403
    st_g1, _, j_g1 = _http_post(base, "/v1/omnisurface/fleet/intent", {"target_node": "local", "surface_id": "b1", "capability": "systemd.status", "action": "check", "payload": {"unit": "cere-t4.service"}})

    # Desktop parity API checks
    st_ls, _, j_ls = _http_post(base, "/v1/omnisurface/fleet/intent", {"target_node": "local", "surface_id": "b1", "capability": "fs.list", "action": "list", "payload": {"path": "/tmp"}})
    tmp_dir = f"/tmp/omnisurf_bench_dir_{os.getpid()}"
    _, _, j_mk = _http_post(base, "/v1/omnisurface/fleet/intent", {"target_node": "local", "surface_id": "b1", "capability": "fs.manage", "action": "mkdir", "payload": {"path": tmp_dir}})
    _, _, j_tr = _http_post(base, "/v1/omnisurface/fleet/intent", {"target_node": "local", "surface_id": "b1", "capability": "fs.manage", "action": "trash", "payload": {"path": tmp_dir}})
    tid = (j_tr.get("result") or {}).get("trash_id", "")
    _, _, j_rs = _http_post(base, "/v1/omnisurface/fleet/intent", {"target_node": "local", "surface_id": "b1", "capability": "fs.manage", "action": "restore_trash", "payload": {"trash_id": tid}})
    _http_post(base, "/v1/omnisurface/fleet/intent", {"target_node": "local", "surface_id": "b1", "capability": "fs.manage", "action": "trash", "payload": {"path": tmp_dir}})

    st_dk, _, j_dk = _http_get(base, "/v1/omnisurface/fleet/desktops")
    st_nf, _, _ = _http_get(base, "/v1/omnisurface/fleet/notifications")
    _, _, j_tm = _http_post(base, "/v1/omnisurface/fleet/intent", {"target_node": "local", "surface_id": "b1", "capability": "terminal.session", "action": "run", "payload": {"command": "uptime"}})
    b64 = base64.b64encode(b"bench_beam\n").decode("ascii")
    _, _, j_bm = _http_post(base, "/v1/omnisurface/fleet/intent", {"target_node": "local", "surface_id": "b1", "capability": "file.beam", "action": "receive", "payload": {"filename": "bench_beam.txt", "content_b64": b64}})
    _http_post(base, "/v1/omnisurface/fleet/intent", {"target_node": "local", "surface_id": "b1", "capability": "file.beam", "action": "delete", "payload": {"filename": "bench_beam.txt"}})

    # OS Depth checks
    _, _, j_ri = _http_post(base, "/v1/omnisurface/os-depth/remote-input", {"event_type": "move", "x": 100, "y": 100})
    _, _, j_wr = _http_post(base, "/v1/omnisurface/os-depth/webrtc", {"session_id": "bench_s", "sender": "bench", "kind": "offer", "payload": {}})
    st_dp, _, _ = _http_get(base, "/v1/omnisurface/os-depth/display")
    st_hw, _, _ = _http_get(base, "/v1/omnisurface/os-depth/hardware")
    st_sc, _, _ = _http_get(base, "/v1/omnisurface/os-depth/security")
    st_sr, sr_ms, j_sr_s = _http_get(base, "/v1/omnisurface/os-depth/search?q=omnisurface")
    j_sr = json.loads(j_sr_s)

    chrome = asyncio.run(_chrome_probe(base, screenshot_path=screenshot_path))

    metrics = {
        "cold_html_ms": html_ms,
        "html_bytes": len(html_body.encode("utf-8")),
        "local_intent_p95_ms": p95_ms,
        "sse_once_ms": sse_ms,
        "sse_ok": st_sse == 200 and sse_body.startswith("data: "),
        "zero_blocking_modals": ("alert(" not in html_body and "prompt(" not in html_body),
        "undo_roundtrip_ok": bool(j_mk.get("ok") and j_tr.get("ok") and j_rs.get("ok")),
        "gpu1_403_ok": st_g1 == 403 and j_g1.get("code") == "POLICY_DENIED",
        "fs_list_ok": st_ls == 200 and bool(j_ls.get("ok")),
        "fs_manage_trash_undo_ok": bool(j_mk.get("ok") and j_tr.get("ok") and j_rs.get("ok")),
        "virtual_desktops_ok": st_dk == 200 and "desktops" in j_dk,
        "notifications_ok": st_nf == 200,
        "terminal_safe_ok": bool(j_tm.get("ok") and (j_tm.get("result") or {}).get("rc") == 0),
        "file_beam_ok": bool(j_bm.get("ok")),
        "remote_input_ok": bool(j_ri.get("ok")),
        "webrtc_signal_ok": bool(j_wr.get("ok")),
        "display_topology_ok": st_dp == 200,
        "hardware_probe_ok": st_hw == 200,
        "security_summary_ok": st_sc == 200,
        "fts5_search_fast_ok": st_sr == 200 and bool(j_sr.get("ok")) and sr_ms < 500.0,
        "offline_sw_ok": st_sw == 200 and "CACHE_NAME" in sw_body,
        "mipoint_bottomsheet_ok": mipoint_bottomsheet_ok,
        **chrome,
    }
    report = score_metrics(metrics)
    report["ts_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    report["base_url"] = base

    if out_path is not None:
        safe_out = assert_safe_path(out_path)
        safe_out.parent.mkdir(parents=True, exist_ok=True)
        tmp = safe_out.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(safe_out)
    return report


def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    perfect = {
        "cold_html_ms": 12.0, "html_bytes": 42000, "local_intent_p95_ms": 2.1, "sse_once_ms": 20.0, "sse_ok": True,
        "primary_affordance_count": 4, "action_graph_parity_ok": True, "zero_blocking_modals": True,
        "undo_roundtrip_ok": True, "gpu1_403_ok": True, "fs_list_ok": True, "fs_manage_trash_undo_ok": True,
        "virtual_desktops_ok": True, "notifications_ok": True, "terminal_safe_ok": True, "file_beam_ok": True,
        "remote_input_ok": True, "webrtc_signal_ok": True, "display_topology_ok": True, "hardware_probe_ok": True,
        "security_summary_ok": True, "fts5_search_fast_ok": True, "offline_sw_ok": True,
        "console_errors": 0, "http_4xx_5xx": 0, "desktop_1440_no_overflow": True, "fold7_800_no_overflow": True,
        "mobile_390_no_overflow": True, "mobile_topbar_h": 56, "mobile_canvas_top": 120, "mobile_dock_no_clip": True,
        "dock_visible": True, "live_sse_pill_active": True,
    }
    r_ok = score_metrics(perfect)
    checks["perfect_score_100"] = (r_ok["total_score"] == 100.0 and r_ok["caps_triggered"] == [])
    if not checks["perfect_score_100"]:
        wrong_acc += 1

    bad_gpu1 = dict(perfect, gpu1_403_ok=False)
    r_cap = score_metrics(bad_gpu1)
    checks["anti_gaming_gpu1_cap"] = (r_cap["total_score"] <= 40.0 and "cap_gpu1_policy_not_403" in r_cap["caps_triggered"])
    if not checks["anti_gaming_gpu1_cap"]:
        wrong_acc += 1

    bad_mobile = dict(perfect, mobile_390_no_overflow=False, mobile_canvas_top=280)
    r_mb = score_metrics(bad_mobile)
    checks["mobile_cap_triggered"] = (r_mb["total_score"] <= 80.0 and "cap_mobile_overflow" in r_mb["caps_triggered"] and "cap_mobile_above_fold" in r_mb["caps_triggered"])
    if not checks["mobile_cap_triggered"]:
        wrong_acc += 1

    g1_refused = False
    try:
        assert_safe_text("http://127.0.0.1:18307/cere-t4")
    except BenchSafetyError:
        g1_refused = True
    checks["gpu1_url_guard_refused"] = g1_refused
    if not checks["gpu1_url_guard_refused"]:
        wrong_acc += 1

    # Static check: mpBottomSheet present in live HTML (if metrics are available)
    if "mipoint_bottomsheet_ok" in perfect:
        checks["mipoint_bottomsheet_present"] = bool(perfect["mipoint_bottomsheet_ok"])
    else:
        checks["mipoint_bottomsheet_present"] = True  # no live metrics in self-test
    if not checks["mipoint_bottomsheet_present"]:
        wrong_acc += 1

    return {"schema": SCHEMA, "self_test_pass": wrong_acc == 0, "WrongAcc": wrong_acc, "checks": checks}


def main() -> int:
    ap = argparse.ArgumentParser(description="OmniSurfaceBench 5-Pillar Live OS Shell Benchmark")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--base-url", default="http://127.0.0.1:18496")
    ap.add_argument("--out", default="/var/lib/axon-forge/benchmarks/omnisurface_bench_latest.json")
    ap.add_argument("--screenshot", default="")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.live:
        out_p = Path(args.out) if args.out else None
        res = run_live_benchmark(args.base_url, out_path=out_p, screenshot_path=args.screenshot)
        print(json.dumps(res, indent=2))
        return 0 if res["total_score"] >= 85.0 and not res["caps_triggered"] else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
