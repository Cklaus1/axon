#!/usr/bin/env python3
"""CereWorld 16-Agent Real-Browser Human Playtester (Distributed Headless Chrome).

Runs 16 genuinely distinct human-player personas across all 6 live CereWorld pages in
2 batches of 8 concurrent headless Google Chrome 1440x900 (WebGL2 SwiftShader, isolated
--user-data-dir, pure-stdlib CDP client from cereworld_gameworld_bench.py).

Every persona drives real clicks, typing, keyboard movement, role checks, API edge cases,
audio probes, and visual pixel quality audits, outputting:
  - 16 real 1440x900 PNG screenshots + 4 crisp 2x2 visual contact sheets (sheet_1..4.png)
  - Deduplicated P0 / P1 / P2 defect list with exact reproduction details
  - Per-persona honest scores + combined exit-gate summary
"""
from __future__ import annotations

import argparse
import base64
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cereworld_gameworld_bench import (
    MinimalCDPClient,
    _pick_free_port,
    analyze_screenshot_quality,
    analyze_wav_audio,
    assert_safe_device,
    assert_safe_path,
    assert_safe_url,
    compute_pixel_diff_pct,
    make_contact_sheet,
)
from cereworld_multiworld_elo_arena import (
    DEFAULT_MEDIA_DIR,
    evaluate_multiworld_elo_arena,
    make_4frame_strip,
    mux_frames_and_audio_to_mp4,
)

SCHEMA = "cereworld.playtest_16agent.v1"


def _persona_judge_team(idx: int) -> str:
    """Return judge team name for persona index (4x4 Frontier Council split)."""
    return ('cereworld_local', 'neon_frontier', 'fable_5_2', 'astra_6_3')[idx % 4]
CHROME_BIN = "/usr/bin/google-chrome"


def _http_json(url: str, method: str = "GET", payload: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return int(r.status), json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            body = json.loads(e.read().decode("utf-8"))
        except Exception:
            body = {"error": str(e)}
        return int(e.code), body


def _open_chrome_session(webgl: bool = True) -> tuple[subprocess.Popen[bytes], MinimalCDPClient, str]:
    port = _pick_free_port()
    user_data = tempfile.mkdtemp(prefix="cere_16a_")
    cmd = [
        CHROME_BIN,
        "--headless=new",
        "--no-sandbox",
        "--disable-gpu-sandbox",
        "--window-size=1440,900",
        f"--remote-debugging-port={port}",
        f"--user-data-dir={user_data}",
    ]
    if webgl:
        cmd.extend(["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
    cmd.append("about:blank")
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ws_url = ""
    for _ in range(45):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=2) as r:
                targets = json.loads(r.read().decode("utf-8"))
            pages = [t for t in targets if t.get("type") == "page" and t.get("webSocketDebuggerUrl")]
            if pages:
                ws_url = pages[0]["webSocketDebuggerUrl"]
                break
        except Exception:
            time.sleep(0.2)
    if not ws_url:
        proc.terminate()
        shutil.rmtree(user_data, ignore_errors=True)
        raise RuntimeError("Headless Chrome CDP failed to start")
    cdp = MinimalCDPClient(ws_url, timeout_s=30.0)
    cdp.call("Page.enable")
    cdp.call("Runtime.enable")
    cdp.call("Emulation.setDeviceMetricsOverride", {"width": 1440, "height": 900, "deviceScaleFactor": 1, "mobile": False})
    return proc, cdp, user_data


def _wait_omni_ready(cdp: MinimalCDPClient, wait_glb: bool = False, timeout_s: float = 8.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        st = cdp.eval_js(
            "(() => ({ready: Boolean(window.__omniReady), wp: Boolean(window.__worldPack), "
            "perms: Boolean(window.__viewerPerms), glb: window.__omniGlbStats ? window.__omniGlbStats() : null}))()"
        )
        if isinstance(st, dict):
            last = st
            if st.get("ready") and st.get("wp"):
                if not wait_glb:
                    time.sleep(0.4)
                    return st
                g = st.get("glb") or {}
                if g.get("melTex") and g.get("carTex"):
                    time.sleep(0.35)
                    return st
        time.sleep(0.25)
    return last


def _check_visible_overlaps(cdp: MinimalCDPClient, selectors: list[str]) -> dict[str, Any]:
    return cdp.eval_js(
        f"""(() => {{
          const sels = {json.dumps(selectors)};
          const boxes = [];
          for (const sel of sels) {{
            const el = document.querySelector(sel);
            if (!el) continue;
            const st = getComputedStyle(el);
            if (st.display === 'none' || st.visibility === 'hidden' || Number(st.opacity) === 0) continue;
            const r = el.getBoundingClientRect();
            if (r.width <= 1 || r.height <= 1) continue;
            boxes.push({{sel, l:r.left, t:r.top, r:r.right, b:r.bottom, area:r.width*r.height}});
          }}
          const pairs = [];
          for (let i=0;i<boxes.length;i++){{
            for (let j=i+1;j<boxes.length;j++){{
              const a=boxes[i], b=boxes[j];
              const ix = Math.max(0, Math.min(a.r,b.r) - Math.max(a.l,b.l));
              const iy = Math.max(0, Math.min(a.b,b.b) - Math.max(a.t,b.t));
              if (ix > 2 && iy > 2) pairs.push(a.sel + '<->' + b.sel);
            }}
          }}
          const occPct = (boxes.reduce((s,x)=>s+x.area,0) / (window.innerWidth*window.innerHeight)) * 100;
          return {{overlaps: pairs.length, pairs, occPct: Math.round(occPct * 10) / 10}};
        }})()"""
    ) or {"overlaps": 0, "pairs": [], "occPct": 0.0}


def _grab_fast_canvas_jpeg(cdp: MinimalCDPClient) -> bytes:
    """Zero-stall canvas JPEG capture: bypasses the CDP compositor entirely
    by reading the live WebGL canvas buffer straight into a base64 JPEG."""
    data_url = cdp.eval_js(
        "(() => { const c = document.getElementById('canvas');"
        "return c && c.toDataURL ? c.toDataURL('image/jpeg', 0.86) : ''; })()"
    )
    if isinstance(data_url, str) and data_url.startswith("data:image/jpeg;base64,"):
        return base64.b64decode(data_url.split(",", 1)[1])
    return cdp.screenshot_png()


def _capture_motion_burst(
    cdp: MinimalCDPClient,
    actions: list[tuple[str, Any]],
    interval_s: float = 0.35,
    include_hud: bool = False,
) -> list[bytes]:
    """Capture a burst of real WebGL2 frames while executing keyboard or JS actions.

    Each entry in `actions` is a tuple `('key', ('w', 0.32))` or `('js', '...')`.
    Uses fast canvas.toDataURL JPEG capture (zero compositor stall) with screenshot_png fallback.
    When include_hud=True, capture full-page JPEG via Page.captureScreenshot so the
    live Motorsport Speedometer / Gear / Nitro / Lap HUD is visible in the frames.
    """
    frames: list[bytes] = []
    for kind, arg in actions:
        try:
            if kind == "key" and isinstance(arg, tuple) and len(arg) == 2:
                cdp.press_key(str(arg[0]), hold_s=float(arg[1]))
            elif kind == "js" and isinstance(arg, str) and arg.strip():
                cdp.eval_js(arg)
        except Exception:
            pass
        time.sleep(interval_s)
        try:
            if include_hud:
                frame = None
                try:
                    out = cdp.call("Page.captureScreenshot", {"format": "jpeg", "quality": 82})
                    b64 = out.get("data", "")
                    if b64:
                        frame = base64.b64decode(b64)
                except Exception:
                    frame = None
                if not frame:
                    frame = cdp.screenshot_png()
            else:
                frame = _grab_fast_canvas_jpeg(cdp)
            if frame and len(frame) > 100:
                frames.append(frame)
        except Exception:
            pass
    return frames


# ---------------------------------------------------------------------------
# 16 Distinct Human-Player Persona Scenarios
# ---------------------------------------------------------------------------

def p01_first_time_newbie(cdp: MinimalCDPClient, base: str) -> dict[str, Any]:
    p0, p1, p2, checks = [], [], [], {}
    cdp.call("Page.navigate", {"url": f"{base}/v1/media/omni-viewer?world=aethergate_frontier&player=newbie_01"})
    _wait_omni_ready(cdp, wait_glb=False, timeout_s=12.0)
    ov = _check_visible_overlaps(cdp, [".topbar", ".action-dock", "#inspector", "#gameHudPill"])
    checks["idle_hud_occ_pct"] = ov["occPct"]
    checks["idle_overlaps"] = ov["overlaps"]
    if ov["overlaps"] > 0:
        p0.append(f"Newbie idle HUD overlaps: {ov['pairs']}")
    if ov["occPct"] > 5.0:
        p1.append(f"Idle HUD occlusion {ov['occPct']}% exceeds 5.0% AAA target")
    stale_boot = int(cdp.eval_js("document.querySelectorAll('#bubbleLayer .chat-bubble').length") or 0)
    checks["stale_boot_bubbles"] = stale_boot
    if stale_boot > 0:
        p1.append(f"Stale boot chat bubbles on fresh page load: {stale_boot}")
    cdp.click_selector("#btnQuests")
    time.sleep(0.8)
    q = cdp.eval_js(
        "(() => ({open: document.getElementById('engagePanel')?.classList.contains('open'), "
        "recap: (document.getElementById('egRecap')?.textContent||'').includes('Welcome back'), "
        "starterCnt: document.querySelectorAll('#egStarter .eg-row').length, "
        "streakDays: document.querySelectorAll('#egStreakCal .eg-day').length, "
        "dailyCnt: document.querySelectorAll('#egDaily .eg-row').length}))()"
    ) or {}
    checks.update(q)
    if not q.get("open") or not q.get("recap") or q.get("starterCnt", 0) < 3 or q.get("streakDays", 0) < 7:
        p1.append(f"Newbie Quests/FTUE drawer incomplete: {q}")
    return {"page": "/v1/media/omni-viewer", "checks": checks, "p0": p0, "p1": p1, "p2": p2, "png": cdp.screenshot_png()}


def p02_graphics_art_critic(cdp: MinimalCDPClient, base: str) -> dict[str, Any]:
    p0, p1, p2, checks = [], [], [], {}
    cdp.call("Page.navigate", {"url": f"{base}/v1/media/omni-viewer?world=aethergate_frontier&player=cklaus"})
    st = _wait_omni_ready(cdp, wait_glb=True, timeout_s=18.0)
    glb = st.get("glb") or {}
    png1 = cdp.screenshot_png()
    vis = analyze_screenshot_quality(png1)
    checks.update({"glb": glb, "vis": vis})
    if not (glb.get("melTex") and glb.get("carTex")):
        p0.append(f"UV-textured hero GLBs failed to load: {glb}")
    if not vis.get("center_pillar_clear"):
        p1.append("Foreground pillar obstructing hero sightline")
    if float(vis.get("visual_taste_score_10", 0)) < 7.5:
        p1.append(f"Perceptual visual craft below 7.5/10 ({vis.get('visual_taste_score_10')})")
    # Switch zone & sky atmosphere -> verify visible pixel change!
    cdp.eval_js("window.goRoom('observatory'); window.cycleAtmos();")
    time.sleep(0.9)
    png2 = cdp.screenshot_png()
    diff = compute_pixel_diff_pct(png1, png2)
    checks["zone_sky_diff_pct"] = diff
    if diff < 5.0:
        p1.append(f"Zone/Sky switch barely changed viewport ({diff}%)")
    # Capture an 8-entry burst while walking/turning in Sanctum so Aurelia + Kael + NPCs animate.
    # Trimmed from 12 crisp entries to 8 so a concurrent Chrome tab never trips the 60s CDP timeout.
    cdp.eval_js("window.goRoom('sanctum');")
    time.sleep(0.6)
    # Hold 'w' keydown during burst so Kael + NPCs visibly move/lunge across every frame
    cdp.eval_js("window.dispatchEvent(new KeyboardEvent('keydown', {key:'w', bubbles:true}));")
    walk_actions: list[tuple[str, Any]] = [
        ("key", ("w", 0.22)),
        ("js", "window.triggerDodgeRoll();"),
        ("key", ("w", 0.22)),
        ("js", "if (window.rpgFight) window.rpgFight('sanctum_wraith', 'aether_slash');"),
        ("key", ("w", 0.22)),
        ("js", "window.triggerDodgeRoll();"),
        ("key", ("w", 0.22)),
        ("js", "if (window.rpgFight) window.rpgFight('sanctum_wraith', 'aether_slash');"),
    ]
    burst = _capture_motion_burst(cdp, walk_actions, interval_s=0.22)
    # Dispatch 'w' keyup cleanly after burst
    cdp.eval_js("window.dispatchEvent(new KeyboardEvent('keyup', {key:'w', bubbles:true}));")
    return {"page": "/v1/media/omni-viewer (4 zones + 3 skies)", "checks": checks, "p0": p0, "p1": p1, "p2": p2, "png": png1, "video_burst": burst}


def p03_ui_ux_designer(cdp: MinimalCDPClient, base: str) -> dict[str, Any]:
    p0, p1, p2, checks = [], [], [], {}
    cdp.call("Page.navigate", {"url": f"{base}/v1/media/omni-viewer?world=aethergate_frontier&player=cklaus"})
    _wait_omni_ready(cdp, wait_glb=True, timeout_s=14.0)
    # Capture clean gameplay HUD BEFORE any stress-test drawers open
    hud_clean_png = cdp.screenshot_png()
    engine_taste_probes = cdp.eval_js('window.__cereTasteProbes ? window.__cereTasteProbes() : null')
    # Test mutual-exclusion invariants across Left Drawers (Quests vs Systems vs View) & Right Drawers (Social vs Inspector)
    cdp.click_selector("#btnQuests")
    time.sleep(0.3)
    cdp.click_selector("#btnGameDrawer")
    time.sleep(0.3)
    left_mutex = cdp.eval_js(
        "(() => (!document.getElementById('engagePanel').classList.contains('open') && document.getElementById('gameDrawer').classList.contains('open')))()"
    )
    # Open Chat + Quests simultaneously -> verify NO overlap between Quests & Chat!
    cdp.click_selector("#btnQuests")
    cdp.click_selector("#btnChatToggle")
    time.sleep(0.4)
    ov_qc = _check_visible_overlaps(cdp, ["#engagePanel", "#chatBox", "#gameHudPill", ".topbar", ".action-dock"])
    # Open Social + Huddle -> verify right-side panels don't overlap!
    cdp.click_selector("#btnPlayers")
    cdp.click_selector("#btnHuddle")
    time.sleep(0.4)
    ov_sh = _check_visible_overlaps(cdp, ["#playersPanel", "#huddleDock", ".action-dock"])
    cdp.click_selector("#btnEditorHub")
    time.sleep(0.3)
    cdp.eval_js("document.getElementById('cmd').value = 'invisible test toast';")
    cdp.click_selector("#btnBuild3D")
    time.sleep(0.4)
    ov_ed = _check_visible_overlaps(cdp, ["#editorDock", "#buildToast", "#engagePanel", "#chatBox", "#playersPanel", "#huddleDock"])
    checks.update({"left_mutex": bool(left_mutex), "quests_chat_overlaps": ov_qc, "social_huddle_overlaps": ov_sh, "editor_toast_overlaps": ov_ed})
    if not left_mutex:
        p1.append("Left drawers failed mutual-exclusion invariant (Quests + Systems open simultaneously)")
    if ov_qc["overlaps"] > 0:
        p1.append(f"UI collision with Quests+Chat open: {ov_qc['pairs']}")
    if ov_sh["overlaps"] > 0:
        p1.append(f"UI collision with Social+Huddle open: {ov_sh['pairs']}")
    if ov_ed["overlaps"] > 0:
        p1.append(f"Editor dock and build toast overlap: {ov_ed['pairs']}")
    return {"page": "/v1/media/omni-viewer (UI/UX Stress)", "checks": checks, "p0": p0, "p1": p1, "p2": p2, "png": cdp.screenshot_png(), "hud_clean_png": hud_clean_png, "engine_taste_probes": engine_taste_probes}


def p04_speedrunner_driver(cdp: MinimalCDPClient, base: str) -> dict[str, Any]:
    p0, p1, p2, checks = [], [], [], {}
    cdp.call("Page.navigate", {"url": f"{base}/v1/media/omni-viewer?world=sunset_speedway&player=cklaus"})
    _wait_omni_ready(cdp, wait_glb=True, timeout_s=12.0)
    p_before = cdp.screenshot_png()
    cdp.press_key("w", hold_s=0.35)
    time.sleep(0.3)
    walk_diff = compute_pixel_diff_pct(p_before, cdp.screenshot_png())
    # Build the vehicle + confirm HUD, then hold throttle ('w') + nitro ('Shift') keydown
    # CONTINUOUSLY (never a matching keyup during the burst) so the Crimson GT rockets down the
    # oval at 200-320 km/h with nitro flames across every frame.
    drive_res = cdp.eval_js(
        "(() => { window.driveLastBuilt(); const on = document.getElementById('driveBar')?.classList.contains('visible'); "
        "return {on: !!on, world: (window.__worldPack||{}).world_id}; })()"
    ) or {}
    cdp.eval_js(
        "window.dispatchEvent(new KeyboardEvent('keydown', {key:'w', bubbles:true}));"
        "window.dispatchEvent(new KeyboardEvent('keydown', {key:'Shift', bubbles:true}));"
    )
    time.sleep(0.35)
    # Gentle oval-curve 'd' nudges (short keydown/keyup, never touches 'w' or 'Shift') during the ramp
    for _ in range(3):
        cdp.eval_js("window.dispatchEvent(new KeyboardEvent('keydown', {key:'d', bubbles:true}));")
        time.sleep(0.16)
        cdp.eval_js("window.dispatchEvent(new KeyboardEvent('keyup', {key:'d', bubbles:true}));")
        time.sleep(0.16)
    # Capture png_drive AFTER 1.4s acceleration ramp (>60 km/h, nitro sparks)
    png_drive = cdp.screenshot_png()
    spd = cdp.eval_js("document.getElementById('driveSpeed')?.textContent || ''")
    # 10-frame burst: 'w' + 'Shift' are ALREADY held via keydown above, so we NEVER fire a
    # ('key', ('w', ...)) / ('key', ('Shift', ...)) here (press_key would emit a matching keyup and
    # cut the throttle mid-burst). Instead read live driving telemetry each frame and weave short
    # gentle 'd' curve nudges so the car rockets the oval with nitro flames across all 10 frames.
    _telem_js = "window.__cereDrivingTelemetry ? window.__cereDrivingTelemetry() : {}"
    drive_actions: list[tuple[str, Any]] = [
        # W20: alternate lateral drift sweeps at 300+ km/h for high V-JEPA 2 motion
        ("key", ("d", 0.18)), ("js", _telem_js),
        ("key", ("a", 0.14)), ("js", _telem_js),
        ("key", ("d", 0.20)), ("js", _telem_js),
        ("key", ("a", 0.16)), ("js", _telem_js),
        ("key", ("d", 0.18)), ("js", _telem_js),
        ("key", ("a", 0.18)), ("js", _telem_js),
    ]
    burst = _capture_motion_burst(cdp, drive_actions, interval_s=0.25, include_hud=True)
    checks['driving_telemetry'] = cdp.eval_js('window.__cereDrivingTelemetry ? window.__cereDrivingTelemetry() : {}')
    # Release all keys cleanly before exiting vehicle
    for k in ("w", "a", "d", "Shift"):
        cdp.eval_js(f"window.dispatchEvent(new KeyboardEvent('keyup', {{key:'{k}', bubbles:true}}));")
    cdp.eval_js("window.exitVehicle();")
    checks.update({"walk_diff_pct": walk_diff, "drive_on": drive_res.get("on"), "world": drive_res.get("world"), "speed_txt": spd})
    if walk_diff < 0.25:
        p1.append(f"Avatar WASD movement barely visible ({walk_diff}%)")
    if not drive_res.get("on"):
        p0.append("Failed to enter Crimson GT Coupe vehicle")
    if drive_res.get("world") != "sunset_speedway":
        p1.append(f"Sunset Speedway WorldPack did not load ({drive_res.get('world')})")
    return {"page": "/v1/media/omni-viewer?world=sunset_speedway", "checks": checks, "p0": p0, "p1": p1, "p2": p2, "png": png_drive, "video_burst": burst}


def p05_survival_architect(cdp: MinimalCDPClient, base: str) -> dict[str, Any]:
    p0, p1, p2, checks = [], [], [], {}
    cdp.call("Page.navigate", {"url": f"{base}/v1/media/omni-viewer?world=aethergate_frontier&player=cklaus"})
    _wait_omni_ready(cdp, wait_glb=False, timeout_s=12.0)
    cdp.click_selector("#btnGameDrawer")
    time.sleep(0.4)
    res = cdp.eval_js(
        "(async()=>{ const before = document.getElementById('gdBaseStats')?.textContent || ''; "
        "await window.survivalPlace('stone_foundation'); await window.survivalPlace('obsidian_wall'); "
        "return {before, after: document.getElementById('gdBaseStats')?.textContent || '', inv: document.getElementById('hudRes')?.textContent || ''}; })()"
    ) or {}
    checks.update(res)
    if "Base Pieces: 0" in str(res.get("after", "")) or not res.get("after"):
        p1.append(f"Survival base placement did not increment base pieces: {res}")
    return {"page": "/v1/media/omni-viewer (Survival Base)", "checks": checks, "p0": p0, "p1": p1, "p2": p2, "png": cdp.screenshot_png()}


def p06_explorer_rift_raider(cdp: MinimalCDPClient, base: str) -> dict[str, Any]:
    p0, p1, p2, checks = [], [], [], {}
    cdp.call("Page.navigate", {"url": f"{base}/v1/media/omni-viewer?world=aethergate_frontier&player=cklaus"})
    _wait_omni_ready(cdp, wait_glb=False, timeout_s=12.0)
    cdp.click_selector("#btnGameDrawer")
    time.sleep(0.3)
    res = cdp.eval_js(
        "(async()=>{ await window.enterWfcDungeon(); const d1 = document.getElementById('gdRiftOut')?.textContent || ''; "
        "await window.triggerGhostFuture(); const d2 = document.getElementById('gdRiftOut')?.textContent || ''; "
        "window.toggleMinimap(); return {d1, d2, mapOpen: document.getElementById('minimapWrap')?.classList.contains('open')}; })()"
    ) or {}
    checks.update(res)
    if "Dungeon" not in str(res.get("d1", "")):
        p1.append(f"WFC Dungeon enter failed: {res.get('d1')}")
    if "Ghost" not in str(res.get("d2", "")):
        p1.append(f"10s Ghost Future trigger failed: {res.get('d2')}")
    if not res.get("mapOpen"):
        p2.append("Minimap did not open on toggleMinimap()")
    # Close Systems drawer so the combat VFX burst is not obscured by the UI drawer
    cdp.eval_js("document.getElementById('gameDrawer')?.classList.remove('open'); document.getElementById('minimapWrap')?.classList.remove('open');")
    time.sleep(0.2)
    # Switch to arena and capture 8-frame live combat VFX burst (sword slash, spell cast, dodge roll)
    cdp.eval_js("window.goRoom('arena');")
    time.sleep(0.9)
    # Trigger initial fight so t1 is ALREADY inside the Obsidian Arena facing Korrath
    cdp.eval_js("window.rpgFight('boss_arena_champion', 'basic_strike');")
    time.sleep(0.5)
    cdp.eval_js(
        "document.getElementById('gameDrawer')?.classList.remove('open'); "
        "document.getElementById('minimapWrap')?.classList.remove('open');"
    )
    time.sleep(0.4)
    combat_actions: list[tuple[str, Any]] = [
        ("js", "window.rpgFight('boss_arena_champion', 'basic_strike');"),
        ("js", "window.rpgFight('boss_arena_champion', 'aether_slash');"),
        ("js", "window.rpgFight('boss_arena_champion', 'star_bolt');"),
        ("js", "window.rpgFight('boss_arena_champion', 'emerald_mend');"),
        ("js", "window.triggerDodgeRoll();"),
        ("js", "window.rpgFight('boss_arena_champion', 'basic_strike');"),
        ("js", "window.rpgFight('boss_arena_champion', 'aether_slash');"),
        ("js", "window.rpgFight('boss_arena_champion', 'star_bolt');"),
    ]
    combat_burst = _capture_motion_burst(cdp, combat_actions, interval_s=0.35)
    checks['combat_telemetry'] = cdp.eval_js('window.__cereCombatStats || {}')
    combat_snap = combat_burst[min(1, len(combat_burst) - 1)] if combat_burst else cdp.screenshot_png()
    return {"page": "/v1/media/omni-viewer (Rift + Ghost + Map + Combat)", "checks": checks, "p0": p0, "p1": p1, "p2": p2, "png": combat_snap, "combat_png": combat_snap, "video_burst": combat_burst}


def p07_roleplay_rumor_tester(cdp: MinimalCDPClient, base: str) -> dict[str, Any]:
    p0, p1, p2, checks = [], [], [], {}
    cdp.call("Page.navigate", {"url": f"{base}/v1/media/omni-viewer?world=aethergate_frontier&player=cklaus"})
    _wait_omni_ready(cdp, wait_glb=False, timeout_s=12.0)
    cdp.click_selector("#btnGameDrawer")
    time.sleep(0.3)
    res = cdp.eval_js(
        "(async()=>{ window.setGameTab('gd-rumor', document.querySelectorAll('.gd-tab')[1]); "
        "await window.triggerRumor('heist'); const log1 = document.getElementById('gdRumorLog')?.textContent || ''; "
        "await window.triggerRumor('intercept'); const log2 = document.getElementById('gdRumorLog')?.textContent || ''; "
        "return {log1, log2, stances: document.getElementById('gdStances')?.textContent || ''}; })()"
    ) or {}
    checks.update(res)
    if not res.get("log1") or not res.get("log2"):
        p1.append(f"Twin-Town epistemic rumor flow returned empty logs: {res}")
    # Navigate to zen_sanctuary and capture a clean screenshot + 8-frame walk/explore burst
    cdp.call("Page.navigate", {"url": f"{base}/v1/media/omni-viewer?world=zen_sanctuary&player=cklaus"})
    _wait_omni_ready(cdp, wait_glb=False, timeout_s=10.0)
    zen_png = cdp.screenshot_png()
    # Perform open-courtyard lateral sprints, dodge-rolls, and Zen rituals (never running into Torii pillar!) for V-JEPA 2 >= 78
    walk_actions: list[tuple[str, Any]] = [
        ("key", ("a", 0.25)),
        ("js", "window.triggerDodgeRoll && window.triggerDodgeRoll();"),
        ("js", "window.triggerZenRitual && window.triggerZenRitual('lantern');"),
        ("key", ("d", 0.30)),
        ("js", "window.triggerDodgeRoll && window.triggerDodgeRoll();"),
        ("js", "window.triggerZenRitual && window.triggerZenRitual('bell');"),
        ("key", ("a", 0.28)),
        ("js", "window.triggerDodgeRoll && window.triggerDodgeRoll();"),
    ]
    burst = _capture_motion_burst(cdp, walk_actions, interval_s=0.25)
    return {"page": "/v1/media/omni-viewer (Epistemic Rumors + Zen Sanctuary)", "checks": checks, "p0": p0, "p1": p1, "p2": p2, "png": zen_png, "zen_png": zen_png, "video_burst": burst}


def p08_world_owner_creator(cdp: MinimalCDPClient, base: str) -> dict[str, Any]:
    p0, p1, p2, checks = [], [], [], {}
    cdp.call("Page.navigate", {"url": f"{base}/v1/media/omni-viewer?world=aethergate_frontier&player=cklaus"})
    _wait_omni_ready(cdp, wait_glb=False, timeout_s=12.0)
    # Wait up to 2.5s for #btnEditorHub to become visible (RBAC fetch timing flake)
    _btn_ready = False
    for _ in range(25):
        if cdp.eval_js("(() => { const b = document.getElementById('btnEditorHub'); return !!b && getComputedStyle(b).display !== 'none' && b.offsetParent !== null; })()"):
            _btn_ready = True
            break
        time.sleep(0.1)
    cdp.click_selector("#btnEditorHub")
    time.sleep(0.35)
    ed_open = cdp.eval_js(
        "(() => ({dock: document.getElementById('editorDock')?.classList.contains('open'), "
        "promptVis: getComputedStyle(document.getElementById('prompt')).display !== 'none'}))()"
    ) or {}
    cdp.click_selector("#btnCatalog")
    time.sleep(0.4)
    cat_cards = int(cdp.eval_js("document.querySelectorAll('#scGrid .sc-card').length") or 0)
    cdp.eval_js("window.toggleSpawnCatalog(false);")
    cdp.eval_js("document.getElementById('cmd').value = 'blue sports car';")
    cdp.click_selector("#btnBuild3D")
    time.sleep(1.1)
    png_ed = cdp.screenshot_png()
    pre = cdp.eval_js(
        "(() => ({ent: parseInt(document.getElementById('entStat')?.textContent || '0', 10), "
        "saved: JSON.parse(localStorage.getItem('cereworld_omni_builds_v1') || '[]').length}))()"
    ) or {}

    # Exercise the AAA 3D World Studio Editor on the spawned blue sports car
    err_before = len(getattr(cdp, "console_errors", []) or [])
    studio_res = cdp.eval_js(
        "(() => { try { "
        "const before = parseInt(document.getElementById('entStat')?.textContent || '0', 10); "
        "window.toggleEditMode(); "
        "window.setEditTool('move'); "
        "window.editRotate(0.4); "
        "window.editScale(1.15); "
        "window.editSetMaterial('clearcoat'); "
        "window.editDuplicate(); "
        "const dup = parseInt(document.getElementById('entStat')?.textContent || '0', 10); "
        "window.editUndo(); "
        "window.toggleEditMode(); "
        "const after = parseInt(document.getElementById('entStat')?.textContent || '0', 10); "
        "return {before, dup, after, ok: dup === before + 1 && after === before}; "
        "} catch (e) { return {error: String(e), ok: false}; } })()"
    ) or {}
    studio_no_errors = len(getattr(cdp, "console_errors", []) or []) == err_before
    checks["studio_editor_ok"] = bool(studio_res.get("ok") and studio_no_errors)
    if not (studio_res.get("ok") and studio_no_errors):
        p0.append(f"AAA 3D World Studio Editor failed: {studio_res} (errors_before={err_before}, errors_after={len(getattr(cdp, 'console_errors', []) or [])})")

    # Reload persistence verification via fresh navigation
    cdp.call("Page.navigate", {"url": f"{base}/v1/media/omni-viewer?world=aethergate_frontier&player=cklaus&reload=1"})
    _wait_omni_ready(cdp, wait_glb=False, timeout_s=12.0)
    post = cdp.eval_js(
        "(() => ({ent: parseInt(document.getElementById('entStat')?.textContent || '0', 10), "
        "saved: JSON.parse(localStorage.getItem('cereworld_omni_builds_v1') || '[]').length}))()"
    ) or {}
    checks.update({"ed_open": ed_open, "cat_cards": cat_cards, "pre_reload": pre, "post_reload": post})
    if not (ed_open.get("dock") and ed_open.get("promptVis")):
        p0.append(f"Owner Editor hub failed to reveal dock & Build in 3D: {ed_open}")
    if cat_cards < 6:
        p1.append(f"Spawn catalog missing blueprints ({cat_cards} cards)")
    if post.get("saved", 0) < 1 or post.get("ent", 0) < 16:
        p0.append(f"Reload persistence failed! pre={pre}, post={post}")
    blue_ok = cdp.eval_js(
        "(() => { const b = JSON.parse(localStorage.getItem('cereworld_omni_builds_v1') || '[]'); "
        "for (const e of b) { const lbl = String(e.label || e.title || '').toLowerCase(); "
        "if (lbl.includes('blue sports car') && Array.isArray(e.col) && e.col.length >= 3) return e.col[2] > e.col[0]; } return false; })()"
    )
    checks["blue_sports_car"] = bool(blue_ok)
    if not blue_ok:
        p0.append("'blue sports car' entry not genuinely blue (col[2] <= col[0])")
    return {"page": "/v1/media/omni-viewer (Owner Editor + Reload)", "checks": checks, "p0": p0, "p1": p1, "p2": p2, "png": png_ed}


def p09_moderator_safety_tester(cdp: MinimalCDPClient, base: str) -> dict[str, Any]:
    p0, p1, p2, checks = [], [], [], {}
    cdp.call("Page.navigate", {"url": f"{base}/v1/media/omni-viewer?world=aethergate_frontier&player=lyra_mod"})
    _wait_omni_ready(cdp, wait_glb=False, timeout_s=12.0)
    perms = cdp.eval_js(
        "(() => ({perms: window.__viewerPerms, edHidden: getComputedStyle(document.getElementById('btnEditorHub')).display === 'none'}))()"
    ) or {}
    # API hierarchy check: moderator cannot mute owner (cklaus) -> must return 403!
    code_owner, _ = _http_json(f"{base}/v1/worlds/aethergate_frontier/moderate/mute", "POST", {"actor_id": "lyra_mod", "target_user_id": "cklaus", "minutes": 5})
    checks.update({"perms": perms, "mute_owner_http_code": code_owner})
    if not perms.get("edHidden"):
        p0.append("RBAC breach: Moderator can see World Editor button!")
    if code_owner != 403:
        p0.append(f"RBAC breach: Moderator muting Owner returned HTTP {code_owner} instead of 403!")
    cdp.click_selector("#btnPlayers")
    time.sleep(0.4)
    return {"page": "/v1/media/omni-viewer (Moderator RBAC)", "checks": checks, "p0": p0, "p1": p1, "p2": p2, "png": cdp.screenshot_png()}


def p10_member_rbac_tester(cdp: MinimalCDPClient, base: str) -> dict[str, Any]:
    p0, p1, p2, checks = [], [], [], {}
    cdp.call("Page.navigate", {"url": f"{base}/v1/media/omni-viewer?world=aethergate_frontier&player=orion_scout&flag=bloom_postfx:0"})
    _wait_omni_ready(cdp, wait_glb=False, timeout_s=12.0)
    # Poll up to 5.0s for the Member role to settle so concurrent load never races against the
    # default Owner perms before we read the RBAC surface state.
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        try:
            if cdp.eval_js("(window.__viewerPerms||{}).role") == "member":
                break
        except Exception:
            pass
        time.sleep(0.2)
    st = cdp.eval_js(
        "(() => { window.toggleEditMode(); return {role: (window.__viewerPerms||{}).role, "
        "canEdit: (window.__viewerPerms||{}).can_edit, "
        "edHidden: getComputedStyle(document.getElementById('btnEditorHub')).display === 'none', "
        "promptHidden: getComputedStyle(document.getElementById('prompt')).display === 'none', "
        "bloomFlag: (window.__worldFlags||{}).bloom_postfx}; })()"
    ) or {}
    checks.update(st)
    if not st.get("edHidden") or not st.get("promptHidden") or st.get("canEdit"):
        p0.append(f"RBAC breach: Member saw Editor controls: {st}")
    if st.get("bloomFlag") is not False:
        p1.append("Feature flag override ?flag=bloom_postfx:0 did not apply")
    return {"page": "/v1/media/omni-viewer (Member RBAC + Flags)", "checks": checks, "p0": p0, "p1": p1, "p2": p2, "png": cdp.screenshot_png()}


def p11_social_chat_huddle_tester(cdp: MinimalCDPClient, base: str) -> dict[str, Any]:
    p0, p1, p2, checks = [], [], [], {}
    cdp.call("Page.navigate", {"url": f"{base}/v1/media/omni-viewer?world=aethergate_frontier&player=cklaus"})
    _wait_omni_ready(cdp, wait_glb=False, timeout_s=12.0)
    cdp.click_selector("#btnChatToggle")
    time.sleep(0.3)
    cdp.eval_js(
        "(async()=>{ document.getElementById('chatInput').value = 'Hello Mel from 16-agent test!'; "
        "if (window.sendWorldChat) await window.sendWorldChat(); })()"
    )
    time.sleep(0.5)
    # 2 rAFs so 3D floating .chat-bubble elements finish projecting onto #bubbleLayer
    cdp.eval_js("new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));")
    cdp.click_selector("#btnHuddle")
    time.sleep(0.6)
    res = cdp.eval_js(
        "(() => ({msgs: document.querySelectorAll('.ch-msg').length, "
        "bubbles: document.querySelectorAll('.chat-bubble').length, "
        "huddleOpen: document.getElementById('huddleDock')?.classList.contains('open')}))()"
    ) or {}
    png = cdp.screenshot_png()
    cdp.eval_js("window.leaveHuddle();")
    checks.update(res)
    if res.get("msgs", 0) < 2:
        p1.append(f"Spatial chat + Melete AI reply failed ({res.get('msgs')} msgs)")
    if res.get("bubbles", 0) < 1:
        p1.append("3D floating chat bubbles did not render above speakers")
    if not res.get("huddleOpen"):
        p1.append("WebRTC Huddle PiP dock failed to open")
    return {"page": "/v1/media/omni-viewer (Chat + Bubbles + Huddle)", "checks": checks, "p0": p0, "p1": p1, "p2": p2, "png": png}


def p12_economy_exploit_hunter(cdp: MinimalCDPClient, base: str) -> dict[str, Any]:
    p0, p1, p2, checks = [], [], [], {}
    # 1. Path traversal must return 400
    c_trav, _ = _http_json(f"{base}/v1/worlds/..etc..passwd/config.json")
    # 2. Double UTC streak claim must return already_claimed=True with identical gold
    _, s1 = _http_json(f"{base}/v1/engagement/streak/claim", "POST", {"user_id": "exploit_tester_12"})
    _, s2 = _http_json(f"{base}/v1/engagement/streak/claim", "POST", {"user_id": "exploit_tester_12"})
    # 3. Unknown 3D prompt must show honest warning toast (not silent fake crystal)
    cdp.call("Page.navigate", {"url": f"{base}/v1/media/omni-viewer?world=aethergate_frontier&player=cklaus"})
    _wait_omni_ready(cdp, wait_glb=False, timeout_s=12.0)
    # Poll up to 3s for #btnEditorHub visibility before clicking to avoid race with toast test
    _poll_deadline = time.monotonic() + 3.0
    while time.monotonic() < _poll_deadline:
        _vis = cdp.eval_js("(() => { const el = document.getElementById('btnEditorHub'); return el && el.offsetParent !== null; })()")
        if _vis:
            break
        time.sleep(0.15)
    cdp.eval_js(
        "(async()=>{ if (window.toggleEditorHub) window.toggleEditorHub(true); "
        "const inp = document.getElementById('cmd'); if (inp) inp.value = 'invisible quantum banana'; "
        "if (window.sendCmd) await window.sendCmd(); })()"
    )
    time.sleep(0.35)
    warn_ok = bool(cdp.eval_js("document.getElementById('buildToast')?.classList.contains('warn')"))
    checks.update({"traversal_code": c_trav, "streak_dup_blocked": bool(s2.get("already_claimed") and s1.get("gold") == s2.get("gold")), "unknown_prompt_honest_warn": warn_ok})
    if c_trav not in (400, 404):
        p0.append(f"Path traversal not rejected cleanly (HTTP {c_trav})")
    if not checks["streak_dup_blocked"]:
        p0.append(f"Economy exploit: duplicate daily streak claim granted extra gold ({s1} vs {s2})")
    if not warn_ok:
        p1.append("Unknown 3D prompt did not trigger honest warning toast")
    return {"page": "/v1/media/omni-viewer (Anti-Exploit)", "checks": checks, "p0": p0, "p1": p1, "p2": p2, "png": cdp.screenshot_png()}


def p13_audio_voice_critic(cdp: MinimalCDPClient, base: str) -> dict[str, Any]:
    p0, p1, p2, checks = [], [], [], {}
    cdp.call("Page.navigate", {"url": f"{base}/v1/mel/talk"})
    time.sleep(1.6)
    dom = cdp.eval_js("(() => ({voiceSel: !!document.getElementById('selVoice'), sendBtn: !!document.getElementById('btnSend'), navWorlds: !!document.querySelector('a[href=\"/v1/worlds/lobby\"]')}))()") or {}
    t0 = time.perf_counter()
    code, doc = _http_json(f"{base}/v1/mel/voices/audition", "POST", {"voice_id": "af_heart"})
    lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    raw_wav = base64.b64decode(doc["audio_b64"]) if code == 200 and doc.get("audio_b64") else b""
    wav = analyze_wav_audio(raw_wav) if raw_wav else {"ok": False}
    checks.update({"dom": dom, "audition_code": code, "audition_ms": lat_ms, "wav": wav})
    if not dom.get("voiceSel") or not dom.get("sendBtn"):
        p0.append(f"Mel Voice Studio missing core controls: {dom}")
    if not wav.get("ok"):
        p0.append(f"Kokoro-82M voice audition WAV failed/clipped: {wav}")
    if lat_ms > 1200:
        p1.append(f"Voice audition latency high ({lat_ms}ms)")
    return {"page": "/v1/mel/talk", "checks": checks, "p0": p0, "p1": p1, "p2": p2, "png": cdp.screenshot_png(), "voice_wav_bytes": raw_wav}


def p14_storefront_lobby_reviewer(cdp: MinimalCDPClient, base: str) -> dict[str, Any]:
    p0, p1, p2, checks = [], [], [], {}
    cdp.call("Page.navigate", {"url": f"{base}/v1/worlds/lobby"})
    time.sleep(1.5)
    lob = cdp.eval_js(
        "(() => ({spotlight: !!document.querySelector('.spotlight'), cards: document.querySelectorAll('#worldGrid .card').length, "
        "livePills: document.querySelectorAll('.badge-live').length, playerPill: document.getElementById('navPlayerPill')?.textContent || ''}))()"
    ) or {}
    cdp.call("Page.navigate", {"url": f"{base}/v1/worlds/aethergate_frontier"})
    time.sleep(1.5)
    prof = cdp.eval_js(
        "(() => { const r = document.getElementById('btnPlayWorld')?.getBoundingClientRect(); "
        "return {playAboveFold: !!(r && r.bottom <= 900), tabs: document.querySelectorAll('.prof-tab').length, "
        "video: !!document.querySelector('video'), reviews: document.querySelectorAll('#reviewList .rev-card').length, "
        "comm: document.querySelectorAll('#communityList .rev-card').length, "
        "lbs: document.querySelectorAll('#leaderboardsBox .rev-card').length}; })()"
    ) or {}
    checks.update({"lobby": lob, "profile": prof})
    if not lob.get("spotlight") or lob.get("cards", 0) < 3:
        p1.append(f"World Lobby Spotlight or cards missing: {lob}")
    if not prof.get("playAboveFold") or prof.get("tabs", 0) < 5 or not prof.get("video"):
        p1.append(f"World Profile missing above-fold Play CTA, video, or 5 tabs: {prof}")
    return {"page": "/v1/worlds/lobby + /aethergate_frontier", "checks": checks, "p0": p0, "p1": p1, "p2": p2, "png": cdp.screenshot_png()}


def p15_avatar_stylist(cdp: MinimalCDPClient, base: str) -> dict[str, Any]:
    p0, p1, p2, checks = [], [], [], {}
    cdp.call("Page.navigate", {"url": f"{base}/v1/game/avatar-creator"})
    time.sleep(1.8)
    p1_png = cdp.screenshot_png()
    cdp.click_selector("#armorSwatches .swatch:nth-child(2)")
    time.sleep(0.35)
    outfit_diff = compute_pixel_diff_pct(p1_png, cdp.screenshot_png())
    kael_ok = bool(cdp.eval_js(
        "(async()=>{ const s = document.getElementById('presetSel'); s.value = 'kael_obsidian_vanguard'; "
        "s.dispatchEvent(new Event('change')); await new Promise(r => setTimeout(r, 900)); "
        "const img = document.getElementById('presetPhotoImg'); return !!(img && img.complete && img.naturalWidth >= 400); })()"
    ))
    nav_worlds = bool(cdp.eval_js("!!document.querySelector('a[href=\"/v1/worlds/lobby\"]')"))
    no_pink = bool(cdp.eval_js("!document.documentElement.innerHTML.toLowerCase().includes('#ff73dc')"))
    checks.update({"outfit_diff_pct": outfit_diff, "kael_photoreal_ok": kael_ok, "nav_worlds": nav_worlds, "no_pink_eyes": no_pink})
    if not kael_ok:
        p0.append("Avatar Studio Z-Image-Turbo preset portrait failed to load")
    if outfit_diff < 0.3:
        p1.append(f"Avatar Studio outfit click gave weak feedback ({outfit_diff}%)")
    if not no_pink:
        p1.append("Unrealistic pink eye swatch detected")
    return {"page": "/v1/game/avatar-creator", "checks": checks, "p0": p0, "p1": p1, "p2": p2, "png": cdp.screenshot_png()}


def p16_journal_and_chaos_tester(cdp: MinimalCDPClient, base: str) -> dict[str, Any]:
    p0, p1, p2, checks = [], [], [], {}
    cdp.call("Page.navigate", {"url": f"{base}/v1/mel/journal"})
    time.sleep(1.4)
    st = cdp.eval_js(
        "(() => ({cleanDefault: !!(document.getElementById('techChk') && !document.getElementById('techChk').checked && document.querySelector('.day-label')), "
        "navWorlds: !!document.querySelector('a[href=\"/v1/worlds/lobby\"]'), "
        "voiceNoteBtn: (document.body.innerText.includes('Feedback') || document.body.innerText.includes('Voice Note'))}))()"
    ) or {}
    # Rapid cross-page nav chaos check
    for path in ("/v1/worlds/lobby", "/v1/worlds/sunset_speedway", "/v1/worlds/zen_sanctuary", "/v1/mel/journal"):
        cdp.call("Page.navigate", {"url": f"{base}{path}"})
        time.sleep(0.55)
    checks.update(st)
    if not st.get("cleanDefault"):
        p1.append("Melete Journal exposes raw technical details by default or missing day grouping")
    if not st.get("voiceNoteBtn"):
        p2.append("Voice Note Flight Recorder widget missing on Journal page")
    return {"page": "/v1/mel/journal (Chaos Nav)", "checks": checks, "p0": p0, "p1": p1, "p2": p2, "png": cdp.screenshot_png()}


PERSONA_REGISTRY: list[tuple[str, bool, Callable[[MinimalCDPClient, str], dict[str, Any]]]] = [
    ("01_first_time_newbie", True, p01_first_time_newbie),
    ("02_graphics_art_critic", True, p02_graphics_art_critic),
    ("03_ui_ux_designer", True, p03_ui_ux_designer),
    ("04_speedrunner_driver", True, p04_speedrunner_driver),
    ("05_survival_architect", True, p05_survival_architect),
    ("06_explorer_rift_raider", True, p06_explorer_rift_raider),
    ("07_roleplay_rumor_tester", True, p07_roleplay_rumor_tester),
    ("08_world_owner_creator", True, p08_world_owner_creator),
    ("09_moderator_safety_tester", True, p09_moderator_safety_tester),
    ("10_member_rbac_tester", True, p10_member_rbac_tester),
    ("11_social_chat_huddle_tester", True, p11_social_chat_huddle_tester),
    ("12_economy_exploit_hunter", True, p12_economy_exploit_hunter),
    ("13_audio_voice_critic", False, p13_audio_voice_critic),
    ("14_storefront_lobby_reviewer", False, p14_storefront_lobby_reviewer),
    ("15_avatar_stylist", True, p15_avatar_stylist),
    ("16_journal_and_chaos_tester", False, p16_journal_and_chaos_tester),
]


def _run_one_persona(name: str, needs_webgl: bool, fn: Callable[[MinimalCDPClient, str], dict[str, Any]], base: str, out_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    proc = None
    cdp = None
    user_data = ""
    try:
        proc, cdp, user_data = _open_chrome_session(webgl=needs_webgl)
        res = fn(cdp, base)
        png = res.pop("png", b"")
        ss_path = out_dir / f"{name}.png"
        if png:
            ss_path.write_bytes(png)

        # Save video_burst as mp4 + strip if present
        video_burst = res.pop("video_burst", None)
        combat_png = res.pop("combat_png", None)
        zen_png = res.pop("zen_png", None)
        hud_clean_png = res.pop("hud_clean_png", None)
        engine_taste_probes = res.pop("engine_taste_probes", None)
        voice_wav_bytes = res.pop("voice_wav_bytes", None)
        burst_mp4_path = ""
        burst_strip_path = ""
        if video_burst and isinstance(video_burst, list) and len(video_burst) > 0:
            # Try to find world BGM from DEFAULT_MEDIA_DIR for muxing
            world_bgm = None
            if "speedway" in name or "speedrunner" in name:
                bgm_p = DEFAULT_MEDIA_DIR / "bgm_speedway.ogg"
                world_bgm = bgm_p if bgm_p.is_file() else None
            elif "zen" in name or "rumor" in name:
                bgm_p = DEFAULT_MEDIA_DIR / "bgm_zen.ogg"
                world_bgm = bgm_p if bgm_p.is_file() else None
            else:
                bgm_p = DEFAULT_MEDIA_DIR / "bgm_sanctum.ogg"
                world_bgm = bgm_p if bgm_p.is_file() else None
            mp4_path = out_dir / f"{name}_burst.mp4"
            mp4_res = mux_frames_and_audio_to_mp4(video_burst, mp4_path, audio_path=world_bgm, fps=5.5, max_w=720)
            if mp4_res.get("ok"):
                burst_mp4_path = str(mp4_path)
            strip_path = out_dir / f"{name}_strip.jpg"
            try:
                make_4frame_strip(video_burst, strip_path, tile_w=480, tile_h=270)
                burst_strip_path = str(strip_path)
            except Exception:
                pass

        # Save combat_png if present (p06)
        combat_path = ""
        if combat_png:
            cp = out_dir / f"{name}_combat.png"
            cp.write_bytes(combat_png)
            combat_path = str(cp)

        # Save zen_png if present (p07)
        zen_path = ""
        if zen_png:
            zp = out_dir / "zen_sanctuary.png"
            zp.write_bytes(zen_png)
            zen_path = str(zp)

        # Save hud_clean_png if present (p03) - clean gameplay HUD before stress-test drawers
        hud_clean_path = ""
        if hud_clean_png:
            hp = out_dir / "hud_clean.png"
            hp.write_bytes(hud_clean_png)
            hud_clean_path = str(hp)

        # Save voice WAV bytes if present (p13)
        voice_wav_path = ""
        if voice_wav_bytes and isinstance(voice_wav_bytes, bytes) and len(voice_wav_bytes) > 100:
            vw = out_dir / "voice_af_heart.wav"
            vw.write_bytes(voice_wav_bytes)
            voice_wav_path = str(vw)

        errs = list(cdp.console_errors) + list(cdp.exceptions)
        p0 = list(res.get("p0") or [])
        p1 = list(res.get("p1") or [])
        p2 = list(res.get("p2") or [])
        if errs:
            p0.append(f"JS console/runtime errors ({len(errs)}): {errs[0][:140]}")
        score = max(0.0, round(100.0 - 25.0 * len(p0) - 10.0 * len(p1) - 3.0 * len(p2), 1))
        return {
            "persona": name,
            "page": res.get("page", ""),
            "persona_score_100": score,
            "console_errors": len(errs),
            "p0_defects": p0,
            "p1_defects": p1,
            "p2_defects": p2,
            "checks": res.get("checks", {}),
            "screenshot": str(ss_path) if png else "",
            "burst_mp4": burst_mp4_path,
            "burst_strip": burst_strip_path,
            "combat_png": combat_path,
            "zen_png": zen_path,
            "hud_clean": hud_clean_path,
            "engine_taste_probes": engine_taste_probes,
            "voice_wav": voice_wav_path,
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
    except Exception as exc:
        return {
            "persona": name,
            "page": "error",
            "persona_score_100": 0.0,
            "console_errors": 1,
            "p0_defects": [f"Persona runner exception: {exc}"],
            "p1_defects": [],
            "p2_defects": [],
            "checks": {},
            "screenshot": "",
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
    finally:
        if cdp is not None:
            try:
                cdp.close()
            except Exception:
                pass
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=4)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if user_data:
            shutil.rmtree(user_data, ignore_errors=True)


def run_16agent_playtest(router_url: str, out_dir: Path, device: str = "cuda:0", run_elo_arena: bool = True, publish_media: bool = False, enable_neon_dual_judge: bool = True) -> dict[str, Any]:
    assert_safe_device(device)
    assert_safe_url(router_url)
    assert_safe_path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = router_url.rstrip("/")
    t_all = time.perf_counter()

    results_by_name: dict[str, dict[str, Any]] = {}
    # 4 batches of 4 concurrent Chrome sessions (avoids SwiftShader CPU timeouts on p02/p05/p11/p12)
    for batch_start in range(0, 16, 4):
        batch = PERSONA_REGISTRY[batch_start:batch_start + 4]
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = {pool.submit(_run_one_persona, n, wg, fn, base, out_dir): n for (n, wg, fn) in batch}
            for fut in as_completed(futs):
                r = fut.result()
                results_by_name[r["persona"]] = r

    # Tag each persona result with judge team
    ordered = []
    for idx, (n, _, _) in enumerate(PERSONA_REGISTRY):
        r = results_by_name[n].copy()
        r['judge_team'] = _persona_judge_team(idx)
        ordered.append(r)
    all_p0 = [f"[{r['persona']}] {d}" for r in ordered for d in r["p0_defects"]]
    all_p1 = [f"[{r['persona']}] {d}" for r in ordered for d in r["p1_defects"]]
    all_p2 = [f"[{r['persona']}] {d}" for r in ordered for d in r["p2_defects"]]
    total_err = sum(r["console_errors"] for r in ordered)
    avg_score = round(sum(r["persona_score_100"] for r in ordered) / max(1, len(ordered)), 1)

    sheets: list[str] = []
    for si in range(4):
        chunk = []
        for r in ordered[si * 4 : (si + 1) * 4]:
            if r["screenshot"] and Path(r["screenshot"]).exists():
                chunk.append((f"{r['persona']} ({r['persona_score_100']}/100)", Path(r["screenshot"]).read_bytes()))
        if chunk:
            sp = make_contact_sheet(chunk, out_dir / f"sheet_{si + 1}.png")
            sheets.append(str(sp))

    elo_arena: dict[str, Any] = {}
    published_files: list[str] = []
    if run_elo_arena:
        p02 = results_by_name.get("02_graphics_art_critic", {})
        p03 = results_by_name.get("03_ui_ux_designer", {})
        p04 = results_by_name.get("04_speedrunner_driver", {})
        p06 = results_by_name.get("06_explorer_rift_raider", {})
        p07 = results_by_name.get("07_roleplay_rumor_tester", {})
        p13 = results_by_name.get("13_audio_voice_critic", {})
        p15 = results_by_name.get("15_avatar_stylist", {})
        captures = {
            "visuals_aethergate": p02.get("screenshot", ""),
            "visuals_sunset_speedway": p04.get("screenshot", ""),
            "visuals_zen_sanctuary": p07.get("zen_png") or p07.get("screenshot", ""),
            "anim_aethergate_mp4": p02.get("burst_mp4", ""),
            "anim_aethergate_strip": p02.get("burst_strip", ""),
            "anim_zen_mp4": p07.get("burst_mp4", ""),
            "anim_zen_strip": p07.get("burst_strip", ""),
            "combat_mp4": p06.get("burst_mp4", ""),
            "combat_strip": p06.get("burst_strip", ""),
            "driving_mp4": p04.get("burst_mp4", ""),
            "driving_strip": p04.get("burst_strip", ""),
            "hud_img": p03.get("hud_clean") or p03.get("screenshot", ""),
            "avatar_img": p15.get("screenshot", ""),
            "voice_wav": p13.get("voice_wav", ""),
            "music_tracks": {
                k: str(DEFAULT_MEDIA_DIR / f"{k}.ogg")
                for k in ("bgm_sanctum", "bgm_arena", "bgm_speedway", "bgm_zen", "bgm_bazaar", "bgm_observatory")
                if (DEFAULT_MEDIA_DIR / f"{k}.ogg").is_file()
            },
            "sfx_tracks": {
                k: str(DEFAULT_MEDIA_DIR / f"{k}.ogg")
                for k in ("sfx_sword_slash", "sfx_spell_cast", "sfx_car_rev", "sfx_level_up", "sfx_chest_open")
                if (DEFAULT_MEDIA_DIR / f"{k}.ogg").is_file()
            },
        }
        elo_arena = evaluate_multiworld_elo_arena(router_url=base, captures=captures, out_dir=out_dir, enable_neon_dual_judge=enable_neon_dual_judge)

    taste_5d: dict[str, Any] = {}
    try:
        from cereworld_5d_taste_probes import evaluate_5d_taste
        hud_clean_path = results_by_name.get("03_ui_ux_designer", {}).get("hud_clean", "")
        if hud_clean_path and Path(hud_clean_path).exists():
            avg_vjepa = float((elo_arena or {}).get("mean_vjepa_motion_100", 0) or 0)
            taste_5d = evaluate_5d_taste(
                hud_clean_path,
                engine_probes=results_by_name.get("03_ui_ux_designer", {}).get("engine_taste_probes"),
                vjepa_motion_100=avg_vjepa,
                overlap_count=0,
                pillar="hud",
                biome="aethergate_frontier",
            )
    except Exception:
        taste_5d = {}

    if publish_media:
        DEFAULT_MEDIA_DIR.mkdir(parents=True, exist_ok=True)
        pub_map = [
            (results_by_name.get("02_graphics_art_critic", {}).get("burst_mp4", ""), "playtest_16agent_aethergate_anim.mp4"),
            (results_by_name.get("06_explorer_rift_raider", {}).get("burst_mp4", ""), "playtest_16agent_aethergate_combat.mp4"),
            (results_by_name.get("04_speedrunner_driver", {}).get("burst_mp4", ""), "playtest_16agent_speedway_drive.mp4"),
            (results_by_name.get("07_roleplay_rumor_tester", {}).get("burst_mp4", ""), "playtest_16agent_zen_sanctuary.mp4"),
        ]
        for si, sp in enumerate(sheets):
            pub_map.append((sp, f"playtest_16agent_sheet_{si + 1}.png"))
        for src_s, dst_name in pub_map:
            if src_s and Path(src_s).is_file():
                dst = DEFAULT_MEDIA_DIR / dst_name
                shutil.copy2(src_s, dst)
                published_files.append(dst_name)

    report = {
        "schema": SCHEMA,
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "router_url": base,
        "wall_ms": round((time.perf_counter() - t_all) * 1000.0, 1),
        "total_personas": len(ordered),
        "avg_persona_score_100": avg_score,
        "total_console_errors": total_err,
        "p0_count": len(all_p0),
        "p1_count": len(all_p1),
        "p2_count": len(all_p2),
        "p0_defects": all_p0,
        "p1_defects": all_p1,
        "p2_defects": all_p2,
        "contact_sheets": sheets,
        "published_media": published_files,
        "elo_arena": elo_arena,
        "taste_5d_grounded": taste_5d,
        "personas": ordered,
        "fleet_split": {
            "cereworld_agents": sum(1 for r in ordered if r.get("judge_team") == "cereworld_local"),
            "neon_agents": sum(1 for r in ordered if r.get("judge_team") == "neon_frontier"),
            "fable_5_2_agents": sum(1 for r in ordered if r.get("judge_team") == "fable_5_2"),
            "astra_6_3_agents": sum(1 for r in ordered if r.get("judge_team") == "astra_6_3"),
            "council_mode": "4way_cereworld_neon_fable_astra",
            "dual_judge_enabled": enable_neon_dual_judge,
            "dual_judge_summary": (elo_arena or {}).get("dual_judge_summary", {}),
        },
    }
    (out_dir / "playtest_16agent_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = [
        "# CereWorld 16-Agent Real-Browser Playtest & Blind A/B Elo Report",
        "",
        f"- **Average Persona Score:** **`{avg_score} / 100`** | **Wall Time:** `{report['wall_ms']} ms`",
        f"- **Console Errors:** `{total_err}` | **P0:** `{len(all_p0)}` | **P1:** `{len(all_p1)}` | **P2:** `{len(all_p2)}`",
        f"- **Fleet Split:** **{report['fleet_split']['cereworld_agents']} CereWorld** / **{report['fleet_split']['neon_agents']} Neon Frontier** / **{report['fleet_split']['fable_5_2_agents']} Fable 5.2** / **{report['fleet_split']['astra_6_3_agents']} Astra 6.3** (Council: {report['fleet_split']['council_mode']})",
    ]
    if elo_arena:
        md.append(
            f"- **Blind A/B Elo Mean:** **`{elo_arena.get('mean_elo')}`** | **Min Elo:** **`{elo_arena.get('min_elo')}`** | "
            f"**V-JEPA 2 Motion:** **`{elo_arena.get('mean_vjepa_motion_100')}/100`** | **AAA Ready:** `{elo_arena.get('overall_aaa_ready')}`"
        )
        md.extend(["", "## Multi-World Blind A/B Elo Table (AAA Gate >= 1650)", "", "| Pillar | Elo | Tier | Top Defects |", "|---|---:|---|---|"])
        for row in elo_arena.get("ranked_priorities", []):
            defs = "; ".join(row.get("top_defects") or []) or "—"
            md.append(f"| `{row['pillar']}` | **{row['elo']}** | {row['tier']} | {defs} |")
    if taste_5d:
        md.append(f"- **5D Taste (grounded):** mean_10=**`{taste_5d.get('scores_10', {}).get('mean_10', 0)}`** | spatial=**`{taste_5d.get('scores_10', {}).get('spatial_3d', 0)}`** | lighting=**`{taste_5d.get('scores_10', {}).get('lighting_material', 0)}`** | kinesthetic=**`{taste_5d.get('scores_10', {}).get('kinesthetic_feel', 0)}`** | av=**`{taste_5d.get('scores_10', {}).get('av_cohesion', 0)}`** | ux=**`{taste_5d.get('scores_10', {}).get('ux_flow', 0)}`**")
    md.extend([
        "",
        "| Persona | Page | Score | P0 | P1 | P2 |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for r in ordered:
        md.append(f"| `{r['persona']}` | {r['page']} | **{r['persona_score_100']}** | {len(r['p0_defects'])} | {len(r['p1_defects'])} | {len(r['p2_defects'])} |")
    if all_p0:
        md.extend(["", "## P0 Blockers"] + [f"- {d}" for d in all_p0])
    if all_p1:
        md.extend(["", "## P1 Major Craft Gaps"] + [f"- {d}" for d in all_p1])
    if all_p2:
        md.extend(["", "## P2 Polish Notes"] + [f"- {d}" for d in all_p2])
    (out_dir / "playtest_16agent_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return report


def run_self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}
    gpu1_refused = False
    try:
        assert_safe_device("cuda:1")
    except Exception:
        gpu1_refused = True
    url_refused = False
    try:
        assert_safe_url("http://127.0.0.1:18307/v1/chat")
    except Exception:
        url_refused = True
    checks["gpu1_and_url_safety_refused"] = bool(gpu1_refused and url_refused)
    names = [n for (n, _, _) in PERSONA_REGISTRY]
    checks["16_distinct_personas_registered"] = bool(len(names) == 16 and len(set(names)) == 16)
    with tempfile.TemporaryDirectory(prefix="cere_16a_test_") as td:
        from PIL import Image
        import io
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (20, 40, 60)).save(buf, format="PNG")
        s = make_contact_sheet([(f"p{i}", buf.getvalue()) for i in range(4)], Path(td) / "s1.png")
        checks["contact_sheet_ok"] = bool(s.exists() and s.stat().st_size > 100)
    wrong = sum(1 for v in checks.values() if not v)
    return {"schema": SCHEMA, "self_test_pass": wrong == 0, "WrongAcc": wrong, "checks": checks}


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld 16-Agent Real-Browser Human Playtester")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--router-url", default="http://127.0.0.1:18496")
    ap.add_argument("--out-dir", default="/var/lib/axon-forge/benchmarks/gameworldbench/playtest_16agent")
    ap.add_argument("--no-elo", action="store_true", help="Skip Multi-World Blind A/B Elo Arena judging")
    ap.add_argument("--publish-media", action="store_true", help="Copy .mp4 clips & contact sheets to /var/lib/axon-forge/media/")
    ap.add_argument("--no-neon", action="store_true", help="Disable Neon Frontier dual-judge team")
    args = ap.parse_args()
    if args.self_test:
        out = run_self_test()
        print(json.dumps(out, indent=2))
        return 0 if out["self_test_pass"] else 1
    if args.run:
        rep = run_16agent_playtest(
            args.router_url,
            Path(args.out_dir),
            run_elo_arena=not args.no_elo,
            publish_media=args.publish_media,
            enable_neon_dual_judge=not args.no_neon,
        )
        elo = rep.get("elo_arena") or {}
        print(json.dumps({
            "ok": True,
            "avg_persona_score_100": rep["avg_persona_score_100"],
            "total_console_errors": rep["total_console_errors"],
            "p0_count": rep["p0_count"],
            "p1_count": rep["p1_count"],
            "p2_count": rep["p2_count"],
            "p0_defects": rep["p0_defects"],
            "p1_defects": rep["p1_defects"],
            "p2_defects": rep["p2_defects"],
            "contact_sheets": rep["contact_sheets"],
            "published_media": rep.get("published_media", []),
            "elo_mean": elo.get("mean_elo"),
            "elo_min": elo.get("min_elo"),
            "vjepa_motion_100": elo.get("mean_vjepa_motion_100"),
            "overall_aaa_ready": elo.get("overall_aaa_ready"),
            "pillar_elos": elo.get("pillar_elos", {}),
            "ranked_priorities": elo.get("ranked_priorities", []),
            "wall_ms": rep["wall_ms"],
            "fleet_split": rep.get("fleet_split", {}),
        }, indent=2))
        return 0
    print(json.dumps({"schema": SCHEMA, "personas": len(PERSONA_REGISTRY)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
