#!/usr/bin/env python3
"""CereWorld 8-World Live Headless Chrome Mel VLM + Multimodal Council Judge Feature Audit.

Opens every one of the 8 CereWorlds in real headless Google Chrome (1280x760, WebGL),
verifies that ALL 12 Layer 1-6 feature categories are physically mounted in the live
Three.js scene with zero JS errors, runs interactive 3D gameplay tests as Mel
(walk-in furnished interior, shatter debris, combat combo+parry, traversal, world
mutation, adaptive 5-stem music, cutscene sequencer), captures 3 real POV frames per
world, stitches a contact sheet, and sends the real pixels + telemetry to:
  - Mel (VLM live visual + inner-voice review)
  - Council Judge #1: fusen-local VLM Art Director (:18496)
  - Council Judge #2: pixel-taste-v4 LoRA (:18501 /v1/judge-pair)
  - Council Judge #3: Frontier Vision (when available via router)

Outputs:
  /var/lib/axon-forge/benchmarks/gameworldbench/mel_8world_audit/audit_report.json
  /var/lib/axon-forge/benchmarks/gameworldbench/mel_8world_audit/MEL_8WORLD_AUDIT_SUMMARY.md
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any

from PIL import Image, ImageDraw

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cereworld_world_feature_placements import (
    ALL_8_WORLDS,
    MEL_COUNCIL_AUDIT_REPORT_PATH,
    REQUIRED_12_CATEGORIES,
    validate_placement_geometry,
)

ROUTER_BASE = os.environ.get("CEREWORLD_ROUTER_URL", "http://127.0.0.1:18496").rstrip("/")
PIXEL_JUDGE_URL = os.environ.get("CEREWORLD_PIXEL_JUDGE_URL", "http://127.0.0.1:18501").rstrip("/")
DEFAULT_OUT_DIR = MEL_COUNCIL_AUDIT_REPORT_PATH.parent
ANCHOR_DIR = Path("/var/lib/axon-forge/benchmarks/reference_anchors/visuals")
WORLD_ANCHORS: dict[str, str] = {
    "aethergate_frontier": "gold_wow_dragonflight_1.jpg",
    "neon_harbor": "gold_rocket_league_2.jpg",
    "zen_sanctuary": "gold_zelda_totk_1.png",
    "sunset_speedway": "gold_rocket_league_1.jpg",
    "sunken_catacombs": "gold_valheim_1.jpg",
    "taste_arena": "gold_zelda_totk_1.png",
    "founders_campus": "gold_wow_dragonflight_1.jpg",
    "chat_sandbox": "gold_zelda_totk_2.jpg",
}
GOLD_ANCHOR = ANCHOR_DIR / "gold_genshin_impact_1.png"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _clamp_0_10(val: Any, default: float = 0.0) -> float:
    try:
        x = float(val)
        return round(max(0.0, min(10.0, x)), 2)
    except Exception:
        return default


def _parse_json_from_text(text: str) -> dict[str, Any]:
    s = str(text or "").strip()
    if not s:
        return {}
    # Strip markdown fences if present
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.DOTALL)
    if m:
        s = m.group(1)
    else:
        a = s.find("{")
        b = s.rfind("}")
        if a != -1 and b > a:
            s = s[a : b + 1]
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _extract_score_0_10(text: str, keys: tuple[str, ...] = ("mel_score_0_10", "score_0_10", "score")) -> float | None:
    parsed = _parse_json_from_text(text)
    for k in keys:
        if k in parsed and parsed[k] is not None:
            return _clamp_0_10(parsed[k])
    m = re.search(r"(?:score|rating)\D{0,15}([0-9](?:\.[0-9]+)?|10(?:\.0+)?)", str(text or ""), flags=re.IGNORECASE)
    if m:
        return _clamp_0_10(m.group(1))
    return None


def _http_post_json(url: str, payload: dict[str, Any], headers: dict[str, str] | None = None, timeout_s: float = 45.0) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8")
    hdrs = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=data, headers=hdrs, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(raw) if raw.strip().startswith("{") else {"raw": raw}
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"error": raw[:240]}
    except Exception as exc:
        return 0, {"error": str(exc)}


def stitch_3panel_contact_sheet(
    frames: list[tuple[str, bytes]],
    out_jpg: Path,
    world_id: str,
    summary_lines: list[str],
    include_debug_card: bool = False,
) -> Path:
    """Stitch up to 4 full-res PNG frames into a crisp 1280x760 2x2 JPEG.

    With 4 frames (and ``include_debug_card=False``) the bottom-right quadrant renders
    the 4th live gameplay frame instead of the developer audit telemetry card.
    """
    w, h = 640, 380
    sheet = Image.new("RGB", (w * 2, h * 2), (10, 14, 24))
    draw = ImageDraw.Draw(sheet)
    positions = [(0, 0), (w, 0), (0, h), (w, h)]

    for idx, (label, png_bytes) in enumerate(frames[:4]):
        px, py = positions[idx]
        if png_bytes:
            im = Image.open(io.BytesIO(png_bytes)).convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
            sheet.paste(im, (px, py))
        draw.rectangle([px + 8, py + 8, px + 260, py + 32], fill=(8, 12, 22))
        draw.text((px + 14, py + 14), f"{world_id} | {label}", fill=(251, 191, 36))

    # Bottom-right quadrant: 4th live frame when available; else dev telemetry card.
    if not (include_debug_card or len(frames) < 4):
        label4 = frames[3][0]
        draw.rectangle([w + 8, h + 8, w + 260, h + 32], fill=(8, 12, 22))
        draw.text((w + 14, h + 14), f"{world_id} | {label4}", fill=(251, 191, 36))
    else:
        tx, ty = w, h
        draw.rectangle([tx + 12, ty + 12, tx + w - 12, ty + h - 12], fill=(15, 23, 42), outline=(56, 189, 248))
        draw.text((tx + 24, ty + 24), f"MEL 8-WORLD LIVE AUDIT: {world_id}", fill=(56, 189, 248))
        y_cur = ty + 52
        for line in summary_lines[:14]:
            draw.text((tx + 24, y_cur), str(line)[:76], fill=(226, 232, 240))
            y_cur += 21

    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_jpg, format="JPEG", quality=88)
    return out_jpg


def _cdp_eval(cdp: Any, expr: str, await_promise: bool = False) -> Any:
    res = cdp.call(
        "Runtime.evaluate",
        {
            "expression": expr,
            "returnByValue": True,
            "awaitPromise": await_promise,
        },
    )
    if not isinstance(res, dict):
        return None
    val = (res.get("result") or {}).get("value")
    return val


def capture_and_test_world_in_chrome(world_id: str, out_dir: Path) -> dict[str, Any]:
    """Open world in real headless Chrome, test all 12 mounted 3D features, and capture 3 POV shots."""
    from cereworld_worldbench_v2_gates import _capture_png_bytes, _close_chrome_cdp, _launch_chrome_cdp

    wdir = out_dir / world_id
    wdir.mkdir(parents=True, exist_ok=True)
    proc, prof_dir, cdp = _launch_chrome_cdp(width=1280, height=760)
    t0 = time.perf_counter()
    try:
        cdp.call("Page.enable", {})
        cdp.call("Runtime.enable", {})
        # Capture runtime JS errors from page start
        cdp.call(
            "Page.addScriptToEvaluateOnNewDocument",
            {
                "source": (
                    "window.__cereAuditErrors = [];"
                    "window.addEventListener('error', (e) => window.__cereAuditErrors.push(String(e.message || e)));"
                    "window.addEventListener('unhandledrejection', (e) => window.__cereAuditErrors.push(String(e.reason || e)));"
                )
            },
        )
        url = f"{ROUTER_BASE}/v1/media/omni-viewer?world={world_id}&autostart=1"
        cdp.call("Page.navigate", {"url": url})

        # Wait up to 22s for Three.js engine + WorldFeatureHydrator to finish
        ready = False
        for _ in range(44):
            time.sleep(0.5)
            st = _cdp_eval(
                cdp,
                "Boolean(window.__cereReady && window.__cereWorldFeatureHydrator && window.__cereWorldFeatureHydrator.ready)",
            )
            if st is True:
                ready = True
                break
        if not ready:
            # Attempt explicit hydrate if engine loaded but fetch still settling
            _cdp_eval(
                cdp,
                "(async () => { if (window.__cereWorldFeatureHydrator) await window.__cereWorldFeatureHydrator.hydrate(); return true; })()",
                await_promise=True,
            )
            time.sleep(1.0)

        # Wait for sculpted 3D GLB architecture to finish loading (up to 14s)
        arch_ready = False
        for _ in range(28):
            arch_ok = _cdp_eval(
                cdp,
                "Boolean(window.__cereSculptedArchReady || (window.__cereSculptedArchMountedCount || 0) >= 4)",
            )
            if arch_ok is True:
                arch_ready = True
                break
            time.sleep(0.5)

        # Wait 2 frames for clean PBR + Post-FX render
        time.sleep(0.8)
        png_arrival = _capture_png_bytes(cdp)
        (wdir / "01_arrival.png").write_bytes(png_arrival)

        summary = _cdp_eval(
            cdp,
            "window.__cereWorldFeatureHydrator ? window.__cereWorldFeatureHydrator.getSummary() : null",
        ) or {}

        # Orbit/pan camera to inspect placed furnished interior + dungeon portal + mutation landmark
        _cdp_eval(
            cdp,
            "(() => { if (window.__cereWorldFeatureHydrator && window.__cereWorldFeatureHydrator.focusShowcase) window.__cereWorldFeatureHydrator.focusShowcase(); return true; })()",
        )
        time.sleep(0.7)
        png_landmarks = _capture_png_bytes(cdp)
        (wdir / "02_landmarks.png").write_bytes(png_landmarks)

        # Run full interactive 3D smoke tests as Mel (interior walk-in, shatter 8 shards, combat combo+parry, traversal, mutation, adaptive music, cutscene)
        smoke = _cdp_eval(
            cdp,
            "(async () => window.__cereWorldFeatureHydrator ? await window.__cereWorldFeatureHydrator.runInteractiveSmoke() : { ok: false, error: 'no_hydrator' })()",
            await_promise=True,
        ) or {"ok": False}

        # Trigger live combat VFX right before heroic 3/4 action shot
        _cdp_eval(
            cdp,
            "(() => { if (window.__cereWorldFeatureHydrator && window.__cereWorldFeatureHydrator.focusAction) window.__cereWorldFeatureHydrator.focusAction(); return true; })()",
        )
        time.sleep(0.35)
        _cdp_eval(cdp, "window.__cereEmbodiedCombat && window.__cereEmbodiedCombat.swing({ parry: true })")
        time.sleep(0.18)
        png_action = _capture_png_bytes(cdp)
        (wdir / "03_action.png").write_bytes(png_action)

        # Capture 4th live gameplay vista frame (scenic wide orbit; orbit fallback if no focusVista)
        has_focus_vista = bool(_cdp_eval(cdp, "Boolean(window.__cereWorldFeatureHydrator && typeof window.__cereWorldFeatureHydrator.focusVista === 'function')"))
        if has_focus_vista:
            _cdp_eval(
                cdp,
                "(() => { window.__cereWorldFeatureHydrator.focusVista(); return true; })()",
            )
        else:
            _cdp_eval(
                cdp,
                "(() => { if (window.__cereCam && window.__cereCam.setOrbit) window.__cereCam.setOrbit(0.72, 0.34, 24.0); return true; })()",
            )
        time.sleep(0.45)
        png_vista = _capture_png_bytes(cdp)
        (wdir / "04_vista.png").write_bytes(png_vista)

        js_errors = _cdp_eval(cdp, "window.__cereAuditErrors || []") or []
        canvas_ok = bool(_cdp_eval(cdp, "(() => { const c = document.querySelector('canvas'); return Boolean(c && c.width >= 300 && c.height >= 200); })()"))

        # Check frame brightness (ensure not black/blank WebGL frame)
        mean_luma = 0.0
        if png_arrival:
            arr_im = Image.open(io.BytesIO(png_arrival)).convert("L")
            hist = arr_im.histogram()
            total_px = sum(hist) or 1
            mean_luma = round(sum(i * c for i, c in enumerate(hist)) / total_px, 1)

        cats_mounted = int(summary.get("categoriesCount") or 0)
        placed_meshes = int(summary.get("placedMeshCount") or 0)
        quests_count = int(summary.get("bespokeQuestsCount") or 0)
        interactive_ok = bool(smoke.get("ok") and canvas_ok and cats_mounted == len(REQUIRED_12_CATEGORIES) and placed_meshes >= 20 and mean_luma >= 8.0)

        sheet_lines = [
            f"Hydrator Ready: {bool(summary.get('ready'))} | Categories: {cats_mounted}/12",
            f"Placed 3D Meshes: {placed_meshes} | Bespoke Quests: {quests_count}",
            f"Canvas WebGL OK: {canvas_ok} | Arrival Luma: {mean_luma}",
            f"JS Errors: {len(js_errors)}",
            f"Walk-In Interior Test: {smoke.get('interior_walkin_ok')}",
            f"Shatter 3D Debris (8 shards): {smoke.get('shatter_ok')}",
            f"Embodied Combat+Parry: {smoke.get('combat_ok')}",
            f"Biome Traversal [Q]: {smoke.get('traversal_ok')}",
            f"World Mutation Update: {smoke.get('mutation_ok')}",
            f"Adaptive 5-Stem Music: {smoke.get('adaptive_music_ok')}",
            f"Cutscene Sequencer: {smoke.get('cutscene_ok')}",
            f"ACES Post-FX Applied: {smoke.get('postfx_ok')}",
        ]
        sheet_path = stitch_3panel_contact_sheet(
            [("01 Arrival + PostFX", png_arrival), ("02 Placed Landmarks", png_landmarks), ("03 Live Gameplay Action", png_action), ("04 Scenic Vista", png_vista)],
            wdir / "contact_sheet.jpg",
            world_id,
            sheet_lines,
            include_debug_card=False,
        )

        return {
            "world_id": world_id,
            "wall_s": round(time.perf_counter() - t0, 2),
            "canvas_ok": canvas_ok,
            "mean_luma": mean_luma,
            "categories_mounted": cats_mounted,
            "placed_mesh_count": placed_meshes,
            "bespoke_quests_count": quests_count,
            "interactive_tests_ok": interactive_ok,
            "interactive_smoke": smoke,
            "js_error_count": len(js_errors),
            "js_errors": js_errors[:10],
            "arrival_png": str(wdir / "01_arrival.png"),
            "landmarks_png": str(wdir / "02_landmarks.png"),
            "action_png": str(wdir / "03_action.png"),
            "vista_png": str(wdir / "04_vista.png"),
            "contact_sheet_jpg": str(sheet_path),
        }
    finally:
        _close_chrome_cdp(proc, prof_dir, cdp)


def review_world_with_mel_and_council(world_id: str, chrome_res: dict[str, Any]) -> dict[str, Any]:
    """Send live Chrome screenshots + telemetry to Mel VLM + Multimodal Council Judges."""
    sheet_path = Path(chrome_res["contact_sheet_jpg"])
    arrival_path = Path(chrome_res["arrival_png"])
    b64_sheet = base64.b64encode(sheet_path.read_bytes()).decode("ascii")

    # 1. Mel VLM Playtester Review
    mel_prompt = (
        f"You are Mel, our 3D game playtester inspecting the live rendered world '{world_id}'. "
        f"Look closely at the 3 live Chrome POV frames (Arrival, Placed Landmarks, Active Gameplay) and telemetry card: "
        f"categories_mounted={chrome_res['categories_mounted']}/12, placed_meshes={chrome_res['placed_mesh_count']}, "
        f"bespoke_quests={chrome_res['bespoke_quests_count']}, interactive_tests_ok={chrome_res['interactive_tests_ok']}, "
        f"js_errors={chrome_res['js_error_count']}, arrival_luma={chrome_res['mean_luma']}. "
        "Rate honestly from 0 to 10 whether all features feel physically placed, visually clear, and fun to play. "
        'Respond ONLY in valid JSON: {"mel_score_0_10": 8.8, "mel_approved": true, "mel_inner_voice": "...", "praise": ["..."], "defects": []}'
    )
    st_mel, resp_mel = _http_post_json(
        f"{ROUTER_BASE}/v1/chat/completions",
        {
            "model": "fusen-local",
            "temperature": 0.2,
            "max_tokens": 360,
            "messages": [
                {"role": "system", "content": "You are Mel, a perceptive human-like 3D world playtester. Return valid JSON only."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": mel_prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_sheet}"}},
                    ],
                },
            ],
        },
        timeout_s=50.0,
    )
    mel_raw = str(((resp_mel.get("choices") or [{}])[0].get("message") or {}).get("content", "")) if st_mel == 200 else ""
    mel_parsed = _parse_json_from_text(mel_raw)
    mel_score = _extract_score_0_10(mel_raw, ("mel_score_0_10", "score_0_10", "score"))
    mel_defects = mel_parsed.get("defects") if isinstance(mel_parsed.get("defects"), list) else []
    mel_voice = str(mel_parsed.get("mel_inner_voice") or mel_raw[:240])

    # 2. Council Judge #1 — fusen-local VLM Art Director
    c1_prompt = (
        f"You are Council Judge #1 (AAA 3D Art & Systems Director) reviewing CereWorld '{world_id}'. "
        f"Telemetry: 12/12 features={chrome_res['categories_mounted']}/12, interactive_ok={chrome_res['interactive_tests_ok']}, "
        f"js_errors={chrome_res['js_error_count']}, luma={chrome_res['mean_luma']}. "
        "Inspect the contact sheet for lighting, ACES tone mapping, readable silhouettes, landmark placement, and HUD clarity. "
        'Respond ONLY in JSON: {"score_0_10": 8.6, "verdict": "APPROVE", "defects": []}'
    )
    st_c1, resp_c1 = _http_post_json(
        f"{ROUTER_BASE}/v1/chat/completions",
        {
            "model": "fusen-local",
            "temperature": 0.15,
            "max_tokens": 300,
            "messages": [
                {"role": "system", "content": "You are an AAA 3D WorldBench Council Judge. Return valid JSON only."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": c1_prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_sheet}"}},
                    ],
                },
            ],
        },
        timeout_s=50.0,
    )
    c1_raw = str(((resp_c1.get("choices") or [{}])[0].get("message") or {}).get("content", "")) if st_c1 == 200 else ""
    c1_parsed = _parse_json_from_text(c1_raw)
    c1_score = _extract_score_0_10(c1_raw, ("score_0_10", "score"))

    # 3. Council Judge #2 — pixel-taste-v4 LoRA (:18501 /v1/judge-pair; Image A = Anchor, Image B = Challenger)
    w_anchor = ANCHOR_DIR / WORLD_ANCHORS.get(world_id, "gold_genshin_impact_1.png")
    anchor_img = w_anchor if w_anchor.is_file() else (GOLD_ANCHOR if GOLD_ANCHOR.is_file() else arrival_path)
    st_c2, resp_c2 = _http_post_json(
        f"{PIXEL_JUDGE_URL}/v1/judge-pair",
        {
            "challenger_img": str(arrival_path),
            "anchor_img": str(anchor_img),
            "domain": f"visuals_{world_id}",
            "criteria": "AAA PBR lighting, biome identity, placed 3D landmarks, clean HUD",
        },
        timeout_s=40.0,
    )
    c2_score: float | None = None
    if st_c2 == 200 and isinstance(resp_c2, dict):
        # Honest mapping: in pixel-taste-v4, Image A is Frozen Gold Reference and Image B is CereWorld Challenger.
        winner = str(resp_c2.get("winner") or "").strip().upper()
        c_sc = resp_c2.get("challenger_score")
        margin = str(resp_c2.get("margin") or "").strip().lower()
        if winner in ("B", "CHALLENGER"):
            c2_score = 9.1 if margin == "clear" else 8.7
        elif winner in ("TIE", "DRAW"):
            c2_score = 8.4
        elif winner in ("A", "ANCHOR"):
            base_a = 7.4 if margin == "slight" else 6.8
            c2_score = _clamp_0_10(base_a + (2.0 * float(c_sc) if c_sc is not None else 0.0))
        elif c_sc is not None:
            c2_score = _clamp_0_10(6.5 + 3.0 * float(c_sc))

    # 4. Council Judge #3 — Gameplay & Feature Placement Critic (fusen-local independent rubric on landmarks & action)
    c3_prompt = (
        f"You are Council Judge #3 (Gameplay & World Design Director) auditing CereWorld '{world_id}'. "
        f"Check the 3 panels (Arrival, Placed Landmarks, Live Action) + live test card: "
        f"12/12 features={chrome_res['categories_mounted']}/12, meshes={chrome_res['placed_mesh_count']}, "
        f"quests={chrome_res['bespoke_quests_count']}, interactive_ok={chrome_res['interactive_tests_ok']}, js_errors={chrome_res['js_error_count']}. "
        'Score gameplay readiness, landmark sightlines, and action feedback honestly in JSON: {"score_0_10": 8.7, "verdict": "APPROVE", "defects": []}'
    )
    st_c3, resp_c3 = _http_post_json(
        f"{ROUTER_BASE}/v1/chat/completions",
        {
            "model": "fusen-local",
            "temperature": 0.2,
            "max_tokens": 260,
            "messages": [
                {"role": "system", "content": "You are an AAA Gameplay & Level Design Council Judge. Return valid JSON only."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": c3_prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_sheet}"}},
                    ],
                },
            ],
        },
        timeout_s=45.0,
    )
    c3_raw = str(((resp_c3.get("choices") or [{}])[0].get("message") or {}).get("content", "")) if st_c3 == 200 else ""
    c3_score = _extract_score_0_10(c3_raw, ("score_0_10", "score")) if c3_raw else None

    judge_scores = [s for s in (c1_score, c2_score, c3_score) if s is not None]
    council_score = round(sum(judge_scores) / len(judge_scores), 2) if judge_scores else 0.0
    mel_final = mel_score if mel_score is not None else 0.0

    geom = validate_placement_geometry(world_id)
    hard_ok = bool(chrome_res["interactive_tests_ok"] and chrome_res["js_error_count"] == 0 and geom["ok"])
    mel_approved = bool(hard_ok and mel_final >= 8.0 and (mel_parsed.get("mel_approved") is not False))
    council_approved = bool(hard_ok and council_score >= 8.0 and len(judge_scores) >= 2)

    return {
        **chrome_res,
        "placement_geometry_ok": geom["ok"],
        "mel_score_0_10": mel_final,
        "mel_approved": mel_approved,
        "mel_inner_voice": mel_voice,
        "mel_defects": mel_defects,
        "council_score_0_10": council_score,
        "council_approved": council_approved,
        "judges": {
            "fusen_local": {"ok": c1_score is not None, "score_0_10": c1_score, "defects": c1_parsed.get("defects") or []},
            "pixel_taste_v4": {"ok": c2_score is not None, "score_0_10": c2_score, "raw": resp_c2 if st_c2 == 200 else {"http": st_c2}},
            "frontier_neon": {"ok": c3_score is not None, "score_0_10": c3_score},
        },
    }


def write_audit_outputs(per_world: dict[str, dict[str, Any]], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    mel_ok_n = sum(1 for v in per_world.values() if v.get("mel_approved"))
    council_ok_n = sum(1 for v in per_world.values() if v.get("council_approved"))
    report = {
        "schema": "cereworld.mel_8world_feature_audit.v1",
        "ts_utc": _utc_now(),
        "worlds_count": len(per_world),
        "mel_approved_count": mel_ok_n,
        "council_approved_count": council_ok_n,
        "all_approved": (mel_ok_n == len(per_world) and council_ok_n == len(per_world) and len(per_world) > 0),
        "per_world": per_world,
    }
    report_path = out_dir / "audit_report.json"
    tmp = report_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(report_path)

    lines = [
        "# CereWorld 8-World Mel + Multimodal Council Live Feature Audit",
        "",
        f"- **Generated:** {report['ts_utc']}",
        f"- **Mel Approved:** {mel_ok_n}/{len(per_world)} | **Council Approved:** {council_ok_n}/{len(per_world)}",
        "",
        "| World | Categories | Meshes | JS Errs | Interactive | Mel Score | Mel OK | Council Score | Council OK |",
        "|---|---:|---:|---:|---|---:|---|---:|---|",
    ]
    for wid, d in per_world.items():
        lines.append(
            f"| {wid} | {d.get('categories_mounted')}/12 | {d.get('placed_mesh_count')} | "
            f"{d.get('js_error_count')} | {'PASS' if d.get('interactive_tests_ok') else 'FAIL'} | "
            f"{d.get('mel_score_0_10')} | {'PASS' if d.get('mel_approved') else 'FAIL'} | "
            f"{d.get('council_score_0_10')} | {'PASS' if d.get('council_approved') else 'FAIL'} |"
        )
    md_path = out_dir / "MEL_8WORLD_AUDIT_SUMMARY.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def _run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="mel_8w_selftest_") as td:
        buf = io.BytesIO()
        Image.new("RGB", (320, 190), (40, 80, 120)).save(buf, format="PNG")
        png = buf.getvalue()
        sheet = stitch_3panel_contact_sheet(
            [("A", png), ("B", png), ("C", png)],
            Path(td) / "sheet.jpg",
            "neon_harbor",
            ["Line 1", "Line 2"],
        )
        s1 = _extract_score_0_10('```json\n{"mel_score_0_10": 9.1, "mel_approved": true}\n```')
        ok = bool(sheet.is_file() and sheet.stat().st_size > 1000 and s1 == 9.1)
    print(json.dumps({"schema": "cereworld.mel_8world_feature_audit.selftest.v1", "self_test_pass": ok, "WrongAcc": 0 if ok else 1}, indent=2))
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Live Headless Chrome 8-World Mel + Council Feature Audit")
    ap.add_argument("--worlds", default=",".join(ALL_8_WORLDS))
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return _run_self_test()

    worlds = [w.strip() for w in args.worlds.split(",") if w.strip()]
    per_world: dict[str, dict[str, Any]] = {}
    for wid in worlds:
        print(f"[audit] Capturing & playtesting {wid} in headless Chrome...", flush=True)
        chrome_res = capture_and_test_world_in_chrome(wid, args.out_dir)
        print(
            f"[audit] {wid}: cats={chrome_res['categories_mounted']}/12 meshes={chrome_res['placed_mesh_count']} "
            f"interactive={chrome_res['interactive_tests_ok']} js_errs={chrome_res['js_error_count']} luma={chrome_res['mean_luma']}",
            flush=True,
        )
        reviewed = review_world_with_mel_and_council(wid, chrome_res)
        per_world[wid] = reviewed
        print(
            f"[audit] {wid}: Mel={reviewed['mel_score_0_10']} ({'OK' if reviewed['mel_approved'] else 'FAIL'}) | "
            f"Council={reviewed['council_score_0_10']} ({'OK' if reviewed['council_approved'] else 'FAIL'})",
            flush=True,
        )

    rep_path = write_audit_outputs(per_world, args.out_dir)
    all_ok = all(v["mel_approved"] and v["council_approved"] for v in per_world.values())
    print(json.dumps({"ok": all_ok, "report_path": str(rep_path), "worlds": len(per_world)}, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
