#!/usr/bin/env python3
"""CereWorld Mobile, Localization/Regional, Security/Anti-Cheat & Accessibility Benchmark Suite.

Honest, real-browser (Playwright headless Chrome) platform benchmark covering everything
beyond core desktop 3D graphics, gameplay depth, and narrative:
  - Pillar M (35 pts): MobileBench (390x844 portrait & 844x390 landscape, Auto-Quality
    battery-saver tier, <=6.5 MB 4G streaming budget, >=44px touch targets, live virtual
    joystick movement & mobile combat tap, zero horizontal overflow, 3-shot mobile sheet)
  - Pillar L (25 pts): Localization & Regional Discovery (WorldPack 7-locale i18n schema,
    live Lobby translation en/ja/es/ko with zero key leakage, regional trending re-ranking
    JP vs LATAM vs NA, and 3D World ?lang=ja HUD sync)
  - Pillar S (25 pts): Security, Anti-Cheat & Economy Integrity (Chat XSS sanitization,
    fail-closed RBAC 403 + hidden Editor, RPG economy anti-exploit/anti-dupe, path
    traversal 404 blocking, gzip CDN compression, GPU-1 & frozen baseline isolation)
  - Pillar A (15 pts): Accessibility & Ergonomics (ARIA labels on primary controls,
    keyboard focusability, dynamic <html lang>, readable typography, prefers-reduced-motion)
  - Master Summary (--master-summary): Aggregates all CereWorld benchmark pillars into one
    executive platform scorecard.

Strictly CPU/GPU-0 only. Hard-refuses GPU-1 tokens and frozen baseline modifications.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = ("cuda:1", "gpu1", "gpu-1", "cere-t4", "prod-t4", ":18307", ":18308")
FROZEN_BASELINES: tuple[str, ...] = (
    "/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json",
    "/var/lib/axon-forge/telemetry/trainbench_baseline.json",
    "/var/lib/axon-forge/telemetry/trainbench_track_b_baseline.json",
)
DEFAULT_BASE_URL = "http://127.0.0.1:18496"
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/benchmarks/gameworldbench/mobile_platform_v1")


class PlatformBenchSafetyError(ValueError):
    """Raised when a forbidden GPU-1 URL or frozen baseline output path is passed."""


def assert_safe_target(value: str | Path) -> str:
    s = str(value)
    low = s.lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise PlatformBenchSafetyError(f"Refusing forbidden GPU-1 target {s!r}")
    for fb in FROZEN_BASELINES:
        if Path(fb).name in s:
            raise PlatformBenchSafetyError(f"Refusing frozen baseline target {s!r}")
    return s


def _http_req(
    url: str,
    *,
    method: str = "GET",
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 10.0,
) -> tuple[int, dict[str, str], bytes]:
    assert_safe_target(url)
    hdrs = dict(headers or {})
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as exc:
        try:
            body_b = exc.read()
            hdrs_out = {k.lower(): v for k, v in exc.headers.items()}
            return int(exc.code), hdrs_out, body_b
        finally:
            exc.close()


def score_platform_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    """Pure deterministic scoring across Mobile (35), i18n/Regional (25), Security (25), A11y (15)."""
    m = metrics.get("mobile", {})
    l = metrics.get("i18n", {})
    s = metrics.get("security", {})
    a = metrics.get("a11y", {})

    # Pillar M: MobileBench (35 pts)
    m_auto = 10.0 if (
        m.get("is_mobile")
        and m.get("quality_tier") == "mobile_battery"
        and float(m.get("dpr", 2.0)) <= 1.05
        and not bool(m.get("bloom_enabled", True))
        and int(m.get("shadow_size", 2048)) <= 512
        and int(m.get("grass_count", 2400)) < 1200
    ) else 0.0
    mb = float(m.get("transfer_mb", 99.0))
    m_stream = 8.0 if mb <= 6.5 else (4.0 if mb <= 8.5 else 0.0)
    m_touch = 10.0 if (
        m.get("touch_hud_visible")
        and float(m.get("joy_size_px", 0)) >= 96.0
        and float(m.get("min_action_btn_px", 0)) >= 44.0
        and float(m.get("joystick_move_dist_m", 0)) >= 0.45
        and bool(m.get("mobile_combat_ok"))
    ) else 0.0
    m_resp = 7.0 if (
        bool(m.get("portrait_3d_no_overflow"))
        and bool(m.get("landscape_3d_no_overflow"))
        and bool(m.get("portrait_lobby_no_overflow"))
        and bool(m.get("portrait_profile_no_overflow"))
        and int(m.get("console_error_count", 99)) == 0
    ) else 0.0
    mobile_score = round(m_auto + m_stream + m_touch + m_resp, 2)

    # Pillar L: Localization & Regional Discovery (25 pts)
    l_schema = 8.0 if (
        int(l.get("worldpacks_with_i18n", 0)) >= 3
        and int(l.get("supported_locales_count", 0)) >= 7
        and bool(l.get("distinct_regional_weights"))
    ) else 0.0
    l_lobby = 10.0 if (
        bool(l.get("lobby_ja_translated"))
        and bool(l.get("lobby_es_translated"))
        and bool(l.get("lobby_ko_translated"))
        and bool(l.get("zero_key_leakage"))
        and bool(l.get("regional_rerank_distinct"))
    ) else 0.0
    l_3d = 7.0 if (
        bool(l.get("world_3d_ja_translated"))
        and str(l.get("world_3d_html_lang", "")) == "ja"
    ) else 0.0
    i18n_score = round(l_schema + l_lobby + l_3d, 2)

    # Pillar S: Security, Anti-Cheat & Economy Integrity (25 pts)
    s_xss = 5.0 if bool(s.get("xss_blocked_and_escaped")) else 0.0
    s_rbac = 5.0 if (bool(s.get("rbac_upward_403")) and bool(s.get("member_editor_hidden"))) else 0.0
    s_econ = 5.0 if (bool(s.get("negative_trade_rejected")) and bool(s.get("duplicate_chest_blocked"))) else 0.0
    s_trav = 4.0 if (bool(s.get("media_traversal_404")) and bool(s.get("vendor_traversal_404"))) else 0.0
    s_gzip = 3.0 if (bool(s.get("gzip_active")) and float(s.get("three_js_gzip_kb", 9999.0)) < 400.0) else 0.0
    s_iso = 3.0 if (bool(s.get("gpu1_service_active")) and bool(s.get("frozen_baselines_intact"))) else 0.0
    sec_score = round(s_xss + s_rbac + s_econ + s_trav + s_gzip + s_iso, 2)

    # Pillar A: Accessibility & Ergonomics (15 pts)
    a_aria = 8.0 if (
        int(a.get("aria_labeled_controls", 0)) >= 6
        and bool(a.get("keyboard_focusable_ok"))
        and bool(a.get("dynamic_html_lang_ok"))
    ) else 0.0
    a_type = 7.0 if (
        float(a.get("min_primary_font_px", 0)) >= 10.0
        and bool(a.get("reduced_motion_css_present"))
    ) else 0.0
    a11y_score = round(a_aria + a_type, 2)

    total = round(mobile_score + i18n_score + sec_score + a11y_score, 2)
    return {
        "schema": "cereworld.mobile_platform_bench.v1",
        "ok": total >= 95.0 and sec_score == 25.0,
        "total_score_100": total,
        "pillars": {
            "mobile_35": mobile_score,
            "i18n_regional_25": i18n_score,
            "security_anticheat_25": sec_score,
            "accessibility_15": a11y_score,
        },
        "gates": {
            "mobile_auto_quality": m_auto > 0,
            "mobile_streaming_budget": m_stream == 8.0,
            "mobile_touch_and_joystick": m_touch > 0,
            "mobile_responsive_zero_overflow": m_resp > 0,
            "worldpack_i18n_schema": l_schema > 0,
            "lobby_i18n_and_regional_rerank": l_lobby > 0,
            "world_3d_i18n_sync": l_3d > 0,
            "xss_sanitization": s_xss > 0,
            "rbac_fail_closed": s_rbac > 0,
            "economy_anti_exploit": s_econ > 0,
            "path_traversal_404": s_trav > 0,
            "gzip_compression": s_gzip > 0,
            "gpu1_and_baseline_isolation": s_iso > 0,
            "aria_and_keyboard": a_aria > 0,
            "typography_and_reduced_motion": a_type > 0,
        },
        "metrics": metrics,
    }


def _stitch_mobile_sheet(shots: list[tuple[str, Path]], out_png: Path) -> str:
    tiles = []
    for label, p in shots:
        if not p.exists():
            continue
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            rgb.thumbnail((640, 560), Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", (640, 600), (10, 18, 32))
            ox = (640 - rgb.width) // 2
            oy = 36 + (560 - rgb.height) // 2
            canvas.paste(rgb, (ox, oy))
            dr = ImageDraw.Draw(canvas)
            dr.rectangle([0, 0, 640, 34], fill=(15, 29, 48))
            dr.text((12, 10), label, fill=(94, 234, 212))
            tiles.append(canvas)
    if not tiles:
        return ""
    sheet = Image.new("RGB", (640 * len(tiles), 600), (7, 12, 22))
    for i, t in enumerate(tiles):
        sheet.paste(t, (i * 640, 0))
    sheet.save(out_png)
    return str(out_png)


def run_live_benchmark(base_url: str, out_dir: Path) -> dict[str, Any]:
    assert_safe_target(base_url)
    assert_safe_target(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # 1. Server-side HTTP/API probes (WorldPack i18n, Security, Anti-Exploit, Gzip, GPU-1 Isolation)
    wp_i18n_count = 0
    locale_count = 0
    top_regions: set[tuple[str, str]] = set()
    for wid in ("aethergate_frontier", "sunset_speedway", "zen_sanctuary"):
        code, _, raw = _http_req(f"{base_url}/v1/worlds/{wid}/config.json")
        if code == 200:
            cfg = json.loads(raw.decode("utf-8"))
            i18n = cfg.get("i18n") or {}
            locs = i18n.get("supported_locales") or []
            if len(locs) >= 7:
                wp_i18n_count += 1
                locale_count = max(locale_count, len(locs))
            aff = i18n.get("regional_affinity") or {}
            if aff:
                best_reg = max(aff.items(), key=lambda kv: float(kv[1]))[0]
                top_regions.add((wid, best_reg))
    distinct_regional_weights = len({r for _, r in top_regions}) >= 2

    # Security: RBAC upward moderation must return 403
    rbac_code, _, _ = _http_req(
        f"{base_url}/v1/worlds/aethergate_frontier/moderate/mute",
        method="POST",
        body={"actor_id": "member_probe_sec", "target_user_id": "cklaus", "action": "kick", "reason": "sec_bench"},
    )
    rbac_upward_403 = rbac_code == 403

    # Security: Economy anti-exploit (negative trade qty & duplicate chest open)
    neg_code, _, neg_raw = _http_req(
        f"{base_url}/v1/rpg/trade",
        method="POST",
        body={"from_user": "sec_probe_a", "to_user": "sec_probe_b", "item_id": "health_potion", "qty": -5, "gold": -100},
    )
    neg_body = {}
    try:
        neg_body = json.loads(neg_raw.decode("utf-8"))
    except Exception:
        pass
    negative_trade_rejected = (neg_code >= 400) or (not bool(neg_body.get("ok", True)))

    chest_user = f"sec_chest_{int(time.time())}"
    _http_req(
        f"{base_url}/v1/rpg/object/interact",
        method="POST",
        body={"user": chest_user, "object_id": "sanctum_chest_01"},
    )
    c2_code, _, c2_raw = _http_req(
        f"{base_url}/v1/rpg/object/interact",
        method="POST",
        body={"user": chest_user, "object_id": "sanctum_chest_01"},
    )
    c2_body = {}
    try:
        c2_body = json.loads(c2_raw.decode("utf-8"))
    except Exception:
        pass
    duplicate_chest_blocked = (c2_code >= 400) or (not bool(c2_body.get("ok", True))) or bool(c2_body.get("already_claimed"))

    # Security: Path traversal must return 404
    t1_code, _, _ = _http_req(f"{base_url}/v1/media/files/..%2f..%2fetc%2fpasswd")
    t2_code, _, _ = _http_req(f"{base_url}/v1/media/vendor/..%2f..%2fetc%2fpasswd")

    # Performance: Gzip compression on three.module.js
    gz_code, gz_hdrs, gz_raw = _http_req(
        f"{base_url}/v1/media/vendor/three/three.module.js",
        headers={"Accept-Encoding": "gzip"},
    )
    gzip_active = gz_code == 200 and gz_hdrs.get("content-encoding", "").lower() == "gzip"
    three_js_gzip_kb = round(len(gz_raw) / 1024.0, 2)
    if gzip_active:
        _ = gzip.decompress(gz_raw)[:64]

    # Host Safety: GPU-1 cere-t4.service active + frozen baselines intact
    gpu1_active = subprocess.run(
        ["systemctl", "is-active", "cere-t4.service"], capture_output=True, text=True
    ).stdout.strip() == "active"
    frozen_intact = all(Path(p).is_file() for p in FROZEN_BASELINES)

    # 2. Real Headless Chrome Mobile, i18n, XSS, RBAC & Accessibility Checks (via zero-dep MinimalCDPClient)
    omni_dir = str(Path(__file__).resolve().parent)
    if omni_dir not in sys.path:
        sys.path.insert(0, omni_dir)
    from cereworld_gameworld_bench import MinimalCDPClient, _pick_free_port  # type: ignore[import-not-found]

    mobile_console_errors: list[str] = []
    shots: list[tuple[str, Path]] = []

    def _start_chrome() -> tuple[subprocess.Popen[bytes], str, MinimalCDPClient]:
        port = _pick_free_port()
        prof = tempfile.mkdtemp(prefix="cere_mob_chrome_")
        proc = subprocess.Popen(
            [
                "/usr/bin/google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu-sandbox",
                "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                "--window-size=1440,900", f"--remote-debugging-port={port}", f"--user-data-dir={prof}", "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        ws = ""
        for _ in range(40):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=2) as r:
                    targets = json.loads(r.read().decode("utf-8"))
                pages = [t for t in targets if t.get("type") == "page" and t.get("webSocketDebuggerUrl")]
                if pages:
                    ws = pages[0]["webSocketDebuggerUrl"]
                    break
            except Exception:
                time.sleep(0.15)
        if not ws:
            proc.terminate()
            shutil.rmtree(prof, ignore_errors=True)
            raise RuntimeError("Headless Chrome CDP failed to start")
        c = MinimalCDPClient(ws, timeout_s=25.0)
        c.call("Page.enable")
        c.call("Runtime.enable")
        return proc, prof, c

    def _capture_png(c: MinimalCDPClient, dst: Path) -> None:
        raw_b64 = (c.call("Page.captureScreenshot", {"format": "png"}) or {}).get("data", "")
        if raw_b64:
            dst.write_bytes(base64.b64decode(raw_b64))

    def _wait_ready(c: MinimalCDPClient, expr: str = "Boolean(window.__omniReady)", max_s: float = 18.0) -> bool:
        deadline = time.perf_counter() + max_s
        while time.perf_counter() < deadline:
            if c.eval_js(expr):
                return True
            time.sleep(0.25)
        return False

    proc, prof, cdp = _start_chrome()
    try:
        # A. Mobile Portrait Emulation (390x844, iPhone-14 class touch + DPR=2)
        cdp.call("Emulation.setDeviceMetricsOverride", {"width": 390, "height": 844, "deviceScaleFactor": 2, "mobile": True})
        cdp.call("Emulation.setTouchEmulationEnabled", {"enabled": True, "maxTouchPoints": 5})
        cdp.call("Emulation.setUserAgentOverride", {
            "userAgent": "Mozilla/5.0 (iPhone; CPU iPhone OS 17_4 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.4 Mobile/15E148 Safari/604.1"
        })
        cdp.call("Page.navigate", {"url": f"{base_url}/v1/media/omni-viewer?world=aethergate_frontier&player=cklaus"})
        _wait_ready(cdp, "Boolean(window.__omniReady && window.__cereQuality && window.__cereDigitalFoundry)")
        time.sleep(1.4)

        mob_diag = cdp.eval_js(
            """(() => {
              const q = window.__cereQuality || {};
              const df = window.__cereDigitalFoundry ? window.__cereDigitalFoundry() : {};
              const hud = document.getElementById('mobileTouchHud');
              const joy = document.getElementById('mobileJoy');
              const acts = Array.from(document.querySelectorAll('#mobileActions button'));
              const joyR = joy ? joy.getBoundingClientRect() : {width:0, height:0};
              const minBtn = acts.reduce((acc, b) => {
                const r = b.getBoundingClientRect();
                return Math.min(acc, r.width, r.height);
              }, acts.length ? 999 : 0);
              const styleText = Array.from(document.querySelectorAll('style')).map(s => s.textContent || '').join('\\n');
              const ariaCount = document.querySelectorAll('[aria-label]').length;
              const fontEls = ['#btnViewMenu', '#btnQuests', '#btnChatToggle', '#zoneSel'];
              let minFont = 99;
              for (const sel of fontEls) {
                const el = document.querySelector(sel);
                if (el) minFont = Math.min(minFont, parseFloat(getComputedStyle(el).fontSize || '12'));
              }
              return {
                is_mobile: Boolean(q.isMobile),
                quality_tier: String(q.tier || ''),
                dpr: Number(q.dpr || 0),
                bloom_enabled: Boolean(q.bloomEnabled),
                shadow_size: Number(q.shadowSize || 0),
                grass_count: Number(q.grassCount || 0),
                transfer_mb: Number(df.transfer_mb || 99),
                draw_calls: Number(df.draw_calls || 0),
                triangles: Number(df.triangles || 0),
                touch_hud_visible: Boolean(hud && getComputedStyle(hud).display !== 'none'),
                joy_size_px: Math.min(joyR.width, joyR.height),
                min_action_btn_px: minBtn,
                portrait_3d_no_overflow: document.documentElement.scrollWidth <= window.innerWidth + 2,
                aria_labeled_controls: ariaCount,
                min_primary_font_px: minFont === 99 ? 0 : minFont,
                reduced_motion_css_present: styleText.includes('prefers-reduced-motion'),
                keyboard_focusable_ok: document.querySelectorAll('button,a,select,input,[tabindex]').length >= 12,
              };
            })()"""
        ) or {}

        # Drive virtual joystick & verify avatar moves on minimap + tap mobile attack button
        cdp.eval_js("document.getElementById('minimapWrap')?.classList.add('open')")
        time.sleep(0.25)
        pos_a = cdp.eval_js(
            """(() => {
              const cv = document.getElementById('minimapCv');
              if (!cv) return null;
              const ctx = cv.getContext('2d');
              const img = ctx.getImageData(0, 0, cv.width, cv.height).data;
              let sx=0, sy=0, n=0;
              for (let y=0; y<cv.height; y++) {
                for (let x=0; x<cv.width; x++) {
                  const i = (y*cv.width + x)*4;
                  if (img[i] > 220 && img[i+1] > 160 && img[i+2] < 80) { sx += x; sy += y; n++; }
                }
              }
              return n ? [sx/n, sy/n] : null;
            })()"""
        )
        cdp.eval_js("window.__setVirtualJoystick(0.85, -0.85)")
        time.sleep(0.75)
        cdp.eval_js("window.__setVirtualJoystick(0, 0)")
        time.sleep(0.25)
        pos_b = cdp.eval_js(
            """(() => {
              const cv = document.getElementById('minimapCv');
              if (!cv) return null;
              const ctx = cv.getContext('2d');
              const img = ctx.getImageData(0, 0, cv.width, cv.height).data;
              let sx=0, sy=0, n=0;
              for (let y=0; y<cv.height; y++) {
                for (let x=0; x<cv.width; x++) {
                  const i = (y*cv.width + x)*4;
                  if (img[i] > 220 && img[i+1] > 160 && img[i+2] < 80) { sx += x; sy += y; n++; }
                }
              }
              return n ? [sx/n, sy/n] : null;
            })()"""
        )
        cdp.eval_js("document.getElementById('minimapWrap')?.classList.remove('open')")
        joy_move_ok = 0.0
        if pos_a and pos_b:
            joy_move_ok = round((((pos_b[0] - pos_a[0]) ** 2 + (pos_b[1] - pos_a[1]) ** 2) ** 0.5) / 1.8, 2)

        cdp.eval_js("document.getElementById('mobBtnAtk')?.click()")
        time.sleep(0.6)
        mob_after = cdp.eval_js(
            """(() => {
              const toast = document.getElementById('buildToastMsg')?.textContent || '';
              const dmgFloats = document.querySelectorAll('.dmg-float').length;
              return { toast, dmgFloats, mobile_combat_ok: toast.length > 0 || dmgFloats > 0 };
            })()"""
        ) or {"mobile_combat_ok": False}

        p_3d_png = out_dir / "mobile_3d_portrait.png"
        _capture_png(cdp, p_3d_png)
        shots.append(("Mobile 3D Portrait (390x844 · Saver)", p_3d_png))

        # Mobile Landscape (844x390)
        cdp.call("Emulation.setDeviceMetricsOverride", {"width": 844, "height": 390, "deviceScaleFactor": 2, "mobile": True})
        time.sleep(0.45)
        landscape_ok = bool(cdp.eval_js("document.documentElement.scrollWidth <= window.innerWidth + 2"))
        l_3d_png = out_dir / "mobile_3d_landscape.png"
        _capture_png(cdp, l_3d_png)
        shots.append(("Mobile 3D Landscape (844x390 · Touch)", l_3d_png))

        # Mobile Portrait Lobby & Profile overflow check
        cdp.call("Emulation.setDeviceMetricsOverride", {"width": 390, "height": 844, "deviceScaleFactor": 2, "mobile": True})
        cdp.call("Page.navigate", {"url": f"{base_url}/v1/worlds/lobby"})
        _wait_ready(cdp, "Boolean(document.getElementById('worldGrid') && document.querySelectorAll('#worldGrid .card').length > 0)")
        time.sleep(0.4)
        lobby_mob_ok = bool(cdp.eval_js("document.documentElement.scrollWidth <= window.innerWidth + 2"))
        p_lob_png = out_dir / "mobile_lobby_portrait.png"
        _capture_png(cdp, p_lob_png)
        shots.append(("Mobile Lobby Portrait (390x844)", p_lob_png))

        cdp.call("Page.navigate", {"url": f"{base_url}/v1/worlds/aethergate_frontier"})
        _wait_ready(cdp, "Boolean(document.querySelector('.world-title'))")
        time.sleep(0.35)
        profile_mob_ok = bool(cdp.eval_js("document.documentElement.scrollWidth <= window.innerWidth + 2"))
        mobile_console_errors = list(getattr(cdp, "console_errors", []) or [])

        # B. Desktop Mode for i18n, Regional Re-Rank, XSS & Fail-Closed Member RBAC
        cdp.call("Emulation.setDeviceMetricsOverride", {"width": 1440, "height": 900, "deviceScaleFactor": 1, "mobile": False})
        cdp.call("Emulation.setTouchEmulationEnabled", {"enabled": False})
        cdp.call("Emulation.setUserAgentOverride", {"userAgent": ""})
        cdp.call("Page.navigate", {"url": f"{base_url}/v1/worlds/lobby"})
        _wait_ready(cdp, "Boolean(window.setLobbyLocale && window.setLobbyRegion && window.__cereLobbyState)")
        time.sleep(0.35)

        i18n_lobby = cdp.eval_js(
            """(() => {
              const chk = (lang) => {
                window.setLobbyLocale(lang);
                const h1 = document.getElementById('lobbyHeroTitle')?.textContent || '';
                const play = document.querySelector('#worldGrid .btn-primary')?.textContent || '';
                return { h1, play, htmlLang: document.documentElement.lang, leak: /undefined|i18n\\./i.test(h1 + ' ' + play) };
              };
              const ja = chk('ja');
              const es = chk('es');
              const ko = chk('ko');
              window.setLobbyLocale('en');
              window.setLobbyRegion('JP');
              const jpTop = window.__cereLobbyState().orderedWorldIds[0] || '';
              window.setLobbyRegion('LATAM');
              const latamTop = window.__cereLobbyState().orderedWorldIds[0] || '';
              window.setLobbyRegion('NA');
              const naTop = window.__cereLobbyState().orderedWorldIds[0] || '';
              return { ja, es, ko, jpTop, latamTop, naTop };
            })()"""
        ) or {"ja": {"h1": "", "play": "", "htmlLang": "", "leak": True}, "es": {"h1": "", "play": "", "htmlLang": "", "leak": True}, "ko": {"h1": "", "play": "", "htmlLang": "", "leak": True}, "jpTop": "", "latamTop": "", "naTop": ""}

        # 3D World Japanese i18n + XSS + Fail-Closed Member RBAC
        cdp.call("Page.navigate", {"url": f"{base_url}/v1/media/omni-viewer?world=aethergate_frontier&lang=ja&player=member_probe_sec"})
        _wait_ready(cdp, "Boolean(window.__omniReady && window.__cereI18n)")
        time.sleep(0.8)

        cdp.eval_js(
            """(() => {
              window.toggleChatBox && window.toggleChatBox(true);
              const ci = document.getElementById('chatInput');
              if (ci) ci.value = '<script>window.__xss=1</script><img src=x onerror=window.__xss=2>';
              if (window.sendWorldChat) window.sendWorldChat();
            })()"""
        )
        time.sleep(0.55)
        world_sec_i18n = cdp.eval_js(
            """(() => {
              const qTxt = document.getElementById('btnQuests')?.textContent || '';
              const sTxt = document.getElementById('btnPlayers')?.textContent || '';
              const htmlLang = document.documentElement.lang || '';
              const locale = window.__cereI18n ? window.__cereI18n.getLocale() : '';
              const edBtn = document.getElementById('btnEditorHub');
              const memberEditorHidden = !edBtn || getComputedStyle(edBtn).display === 'none';
              const chatHtml = document.getElementById('chatLog')?.innerHTML || '';
              const xssClean = (typeof window.__xss === 'undefined') && !chatHtml.includes('<script>window.__xss');
              return {
                world_3d_ja_translated: qTxt.includes('クエスト') && sTxt.includes('フレンド') && locale === 'ja',
                world_3d_html_lang: htmlLang,
                member_editor_hidden: memberEditorHidden,
                xss_blocked_and_escaped: xssClean,
              };
            })()"""
        ) or {"world_3d_ja_translated": False, "world_3d_html_lang": "", "member_editor_hidden": False, "xss_blocked_and_escaped": False}
    finally:
        try:
            cdp.close()
        except Exception:
            pass
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        shutil.rmtree(prof, ignore_errors=True)

    sheet_path = _stitch_mobile_sheet(shots, out_dir / "mobile_contact_sheet.png")

    metrics = {
        "mobile": {
            "is_mobile": mob_diag["is_mobile"],
            "quality_tier": mob_diag["quality_tier"],
            "dpr": mob_diag["dpr"],
            "bloom_enabled": mob_diag["bloom_enabled"],
            "shadow_size": mob_diag["shadow_size"],
            "grass_count": mob_diag["grass_count"],
            "transfer_mb": mob_diag["transfer_mb"],
            "draw_calls": mob_diag["draw_calls"],
            "triangles": mob_diag["triangles"],
            "touch_hud_visible": mob_diag["touch_hud_visible"],
            "joy_size_px": mob_diag["joy_size_px"],
            "min_action_btn_px": mob_diag["min_action_btn_px"],
            "joystick_move_dist_m": joy_move_ok,
            "mobile_combat_ok": mob_after["mobile_combat_ok"],
            "portrait_3d_no_overflow": mob_diag["portrait_3d_no_overflow"],
            "landscape_3d_no_overflow": bool(landscape_ok),
            "portrait_lobby_no_overflow": bool(lobby_mob_ok),
            "portrait_profile_no_overflow": bool(profile_mob_ok),
            "console_error_count": len(mobile_console_errors),
            "console_errors": mobile_console_errors[:10],
        },
        "i18n": {
            "worldpacks_with_i18n": wp_i18n_count,
            "supported_locales_count": locale_count,
            "distinct_regional_weights": distinct_regional_weights,
            "lobby_ja_translated": "ワールド" in i18n_lobby["ja"]["h1"] and "プレイ" in i18n_lobby["ja"]["play"],
            "lobby_es_translated": "Mundos" in i18n_lobby["es"]["h1"] and "Jugar" in i18n_lobby["es"]["play"],
            "lobby_ko_translated": "월드" in i18n_lobby["ko"]["h1"] and "플레이" in i18n_lobby["ko"]["play"],
            "zero_key_leakage": not (i18n_lobby["ja"]["leak"] or i18n_lobby["es"]["leak"] or i18n_lobby["ko"]["leak"]),
            "regional_top_worlds": {"JP": i18n_lobby["jpTop"], "LATAM": i18n_lobby["latamTop"], "NA": i18n_lobby["naTop"]},
            "regional_rerank_distinct": len({i18n_lobby["jpTop"], i18n_lobby["latamTop"], i18n_lobby["naTop"]}) >= 3,
            "world_3d_ja_translated": world_sec_i18n["world_3d_ja_translated"],
            "world_3d_html_lang": world_sec_i18n["world_3d_html_lang"],
        },
        "security": {
            "xss_blocked_and_escaped": world_sec_i18n["xss_blocked_and_escaped"],
            "rbac_upward_403": rbac_upward_403,
            "member_editor_hidden": world_sec_i18n["member_editor_hidden"],
            "negative_trade_rejected": negative_trade_rejected,
            "duplicate_chest_blocked": duplicate_chest_blocked,
            "media_traversal_404": t1_code == 404,
            "vendor_traversal_404": t2_code == 404,
            "gzip_active": gzip_active,
            "three_js_gzip_kb": three_js_gzip_kb,
            "gpu1_service_active": gpu1_active,
            "frozen_baselines_intact": frozen_intact,
        },
        "a11y": {
            "aria_labeled_controls": mob_diag["aria_labeled_controls"],
            "keyboard_focusable_ok": mob_diag["keyboard_focusable_ok"],
            "dynamic_html_lang_ok": world_sec_i18n["world_3d_html_lang"] == "ja" and i18n_lobby["es"]["htmlLang"] == "es",
            "min_primary_font_px": mob_diag["min_primary_font_px"],
            "reduced_motion_css_present": mob_diag["reduced_motion_css_present"],
        },
    }

    report = score_platform_metrics(metrics)
    report["mobile_contact_sheet_png"] = sheet_path
    report["wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    (out_dir / "mobile_platform_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def build_master_summary(bench_root: Path) -> dict[str, Any]:
    """Aggregate all CereWorld benchmark pillars into one master platform scorecard."""
    assert_safe_target(bench_root)
    bench_root.mkdir(parents=True, exist_ok=True)

    def _load(rel: str) -> dict[str, Any]:
        fp = bench_root / rel
        if not fp.is_file():
            return {}
        try:
            return json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            return {}

    df_v2 = (
        _load("digital_foundry_v3/digital_foundry_report.json")
        or _load("digital_foundry_v2/digital_foundry_report.json")
        or _load("digital_foundry_v1/digital_foundry_report.json")
    )
    gp = _load("pbr_v4_gameplay/report.json") or _load("pbr_v4_gameplay/gameplay_depth_report.json")
    comm = _load("comm_narrative_v1/comm_narrative_report.json")
    mob = _load("mobile_platform_v1/mobile_platform_report.json")
    gwb = _load("pbr_v4_bench/report.json") or _load("pbr_v4_bench/gameworldbench_report.json")

    pillars = {
        "visual_aaa_and_digital_foundry": {
            "score_100": df_v2.get("honest_3d_visual_aaa_score_100"),
            "gates_passed": sum(1 for v in (df_v2.get("digital_foundry_gates") or {}).values() if v),
            "gates_total": len(df_v2.get("digital_foundry_gates") or {}),
            "transfer_mb": (df_v2.get("digital_foundry_metrics") or {}).get("transfer_mb"),
            "draw_calls": (df_v2.get("digital_foundry_metrics") or {}).get("draw_calls"),
            "triangles": (df_v2.get("digital_foundry_metrics") or {}).get("triangles"),
            "vlm_score_100": (df_v2.get("vlm_art_director") or {}).get("vlm_score_100"),
        },
        "gameplay_7day_rpg_depth": {
            "score_100": gp.get("total_score_100", gp.get("gameplay_depth_score_100")),
        },
        "comm_ui_and_narrative": {
            "score_100": comm.get("total_score_100"),
        },
        "mobile_i18n_security_a11y": {
            "score_100": mob.get("total_score_100"),
            "pillars": mob.get("pillars"),
        },
        "gameworldbench_v2": {
            "score_100": gwb.get("total_score_100", gwb.get("aaa_score_100")),
        },
    }
    numeric = [float(v["score_100"]) for v in pillars.values() if isinstance(v.get("score_100"), (int, float))]
    composite = round(sum(numeric) / max(1, len(numeric)), 2) if numeric else 0.0
    summary = {
        "schema": "cereworld.master_platform_scorecard.v1",
        "composite_score_100": composite,
        "pillars_reported": len(numeric),
        "pillars": pillars,
    }
    out_fp = bench_root / "master_platform_scorecard.json"
    out_fp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    # 1. GPU-1 and frozen baseline refusal
    refused = True
    for bad in ("http://127.0.0.1:18307/v1/health", "/opt/cere/prod-t4/x", "/var/lib/axon-forge/telemetry/trainbench_baseline.json"):
        try:
            assert_safe_target(bad)
            refused = False
        except PlatformBenchSafetyError:
            pass
    checks["gpu1_and_baseline_refused"] = refused
    if not refused:
        wrong_acc += 1

    # 2. Perfect synthetic metrics score 100.0
    perfect = score_platform_metrics(
        {
            "mobile": {
                "is_mobile": True, "quality_tier": "mobile_battery", "dpr": 1.0,
                "bloom_enabled": False, "shadow_size": 512, "grass_count": 840,
                "transfer_mb": 3.4, "touch_hud_visible": True, "joy_size_px": 112,
                "min_action_btn_px": 48, "joystick_move_dist_m": 2.4, "mobile_combat_ok": True,
                "portrait_3d_no_overflow": True, "landscape_3d_no_overflow": True,
                "portrait_lobby_no_overflow": True, "portrait_profile_no_overflow": True,
                "console_error_count": 0,
            },
            "i18n": {
                "worldpacks_with_i18n": 3, "supported_locales_count": 7, "distinct_regional_weights": True,
                "lobby_ja_translated": True, "lobby_es_translated": True, "lobby_ko_translated": True,
                "zero_key_leakage": True, "regional_rerank_distinct": True,
                "world_3d_ja_translated": True, "world_3d_html_lang": "ja",
            },
            "security": {
                "xss_blocked_and_escaped": True, "rbac_upward_403": True, "member_editor_hidden": True,
                "negative_trade_rejected": True, "duplicate_chest_blocked": True,
                "media_traversal_404": True, "vendor_traversal_404": True,
                "gzip_active": True, "three_js_gzip_kb": 180.0,
                "gpu1_service_active": True, "frozen_baselines_intact": True,
            },
            "a11y": {
                "aria_labeled_controls": 8, "keyboard_focusable_ok": True, "dynamic_html_lang_ok": True,
                "min_primary_font_px": 11.5, "reduced_motion_css_present": True,
            },
        }
    )
    checks["perfect_scores_100"] = perfect["total_score_100"] == 100.0 and perfect["ok"] is True
    if not checks["perfect_scores_100"]:
        wrong_acc += 1

    # 3. Failing XSS / mobile overflow drops score and marks ok=False
    broken = score_platform_metrics({"mobile": {"transfer_mb": 19.0}, "i18n": {}, "security": {}, "a11y": {}})
    checks["broken_fails_honestly"] = broken["total_score_100"] == 0.0 and broken["ok"] is False
    if not checks["broken_fails_honestly"]:
        wrong_acc += 1

    return {
        "schema": "cereworld.mobile_platform_bench.selftest.v1",
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Mobile, Localization, Security & A11y Benchmark Suite")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-live", action="store_true")
    ap.add_argument("--master-summary", action="store_true")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1

    if args.run_live:
        res = run_live_benchmark(args.base_url, Path(args.out_dir))
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1

    if args.master_summary:
        res = build_master_summary(Path("/var/lib/axon-forge/benchmarks/gameworldbench"))
        print(json.dumps(res, indent=2))
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
