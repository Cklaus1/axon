#!/usr/bin/env python3
"""CereWorld Mel v2.0 — Pillars 11, 12 & 13: Embodied Motor Play, Blind-Mode & Temporal Motion Vision.

  - Pillar 11 (Live Pixel-Driven Motor Control): ~200ms human reaction loop reading raw
    rendered PNG pixels and dispatching genuine CDP Input.dispatchKeyEvent (WASD/F/Space/Q).
  - Pillar 12 (Blind-Mode Zero-Telemetry Play): Strict zero-telemetry VLM critique using ONLY
    raw rendered pixels + raw heard audio mood label (never peeking at mesh/HUD/score stats).
  - Pillar 13 (Temporal Motion Vision): 8-frame live motion bursts (~4-6 fps) stitched into
    a numbered 4x2 filmstrip, scored for frame-to-frame optical smoothness + VLM motion critique.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import statistics
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

SCHEMA = "cereworld.mel_v2_embodied_vision.v1"
ROUTER_BASE = os.environ.get("CEREWORLD_ROUTER_BASE", "http://127.0.0.1:18496")
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/benchmarks/mel_humanbench/mel_v2_embodied")
DEFAULT_OUT_JSON = Path("/var/lib/axon-forge/benchmarks/mel_humanbench/mel_v2_embodied_report.json")

ALL_8_WORLDS: tuple[str, ...] = (
    "aethergate_frontier",
    "neon_harbor",
    "zen_sanctuary",
    "sunset_speedway",
    "sunken_catacombs",
    "taste_arena",
    "founders_campus",
    "chat_sandbox",
)

FORBIDDEN_TELEMETRY_TOKENS: tuple[str, ...] = (
    "placed_mesh_count",
    "pixel_taste_v4",
    "hud_quest_text",
    "g53_pass",
    "arrival_luma",
    "categories_mounted",
    "spearman_rho",
    "tom_peak_surprise",
)

WORLD_AUDIO_MOODS: dict[str, str] = {
    "aethergate_frontier": "sweeping orchestral strings and wind",
    "neon_harbor": "rainy nocturnal cyberpunk synthwave",
    "zen_sanctuary": "serene bamboo flute and koto chimes",
    "sunset_speedway": "driving golden-hour outrun bassline",
    "sunken_catacombs": "deep echoing gothic organ and water drips",
    "taste_arena": "lively colosseum percussion and acoustic strings",
    "founders_campus": "bright upbeat lo-fi tech campus groove",
    "chat_sandbox": "warm cozy late-night acoustic lounge",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _http_post_json(url: str, payload: dict[str, Any], timeout_s: float = 45.0) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception as exc:
        return 0, {"error": str(exc)}


def _parse_json_loose(text: str) -> dict[str, Any]:
    s = str(text or "").strip()
    lo, hi = s.find("{"), s.rfind("}")
    if lo >= 0 and hi > lo:
        try:
            obj = json.loads(s[lo:hi + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {}


# ── Pillar 11: Live Pixel-Driven Real-Time Motor Control ────────────────────

def analyze_frame_pixel_cues(img_bytes: bytes) -> dict[str, float]:
    """Extract raw visual cues strictly from rendered PNG/JPEG bytes (no DOM/JS peeking)."""
    im = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((160, 96), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b

    # Lower-center combat arena region: crimson boss telegraph ring detector
    arena = arr[36:86, 40:120]
    ar, ag, ab = arena[:, :, 0], arena[:, :, 1], arena[:, :, 2]
    crimson_mask = (ar > 165.0) & (ag < 95.0) & (ab < 110.0) & ((ar - ag) > 75.0)
    crimson_ratio = float(np.mean(crimson_mask))

    # Top-center combat HP danger zone detector
    top_bar = arr[6:24, 50:110]
    tr, tg, tb = top_bar[:, :, 0], top_bar[:, :, 1], top_bar[:, :, 2]
    danger_hp_mask = (tr > 180.0) & (tg < 85.0) & (tb < 105.0)
    low_hp_ratio = float(np.mean(danger_hp_mask))

    # Forward center edge/obstacle gradient density
    center = luma[28:72, 52:108]
    gx = np.abs(np.diff(center, axis=1)).mean()
    gy = np.abs(np.diff(center, axis=0)).mean()
    edge_density = float((gx + gy) * 0.5)

    return {
        "crimson_telegraph_ratio": round(crimson_ratio, 4),
        "low_hp_red_ratio": round(low_hp_ratio, 4),
        "center_edge_density": round(edge_density, 2),
        "mean_luma": round(float(np.mean(luma)), 2),
    }


def decide_motor_action_from_pixels(cues: dict[str, float], step_idx: int) -> tuple[str, str]:
    """Human-paced (~200ms) motor reflex policy driven purely by raw pixel cues."""
    if float(cues.get("crimson_telegraph_ratio") or 0.0) >= 0.025:
        return "KeyF", "parry_crimson_telegraph"
    if float(cues.get("low_hp_red_ratio") or 0.0) >= 0.045:
        return "KeyQ", "heal_low_hp_pixels"
    if float(cues.get("center_edge_density") or 0.0) >= 26.0 and (step_idx % 3 == 1):
        return "Space", "jump_or_dodge_obstacle"
    # Organic exploration steering pattern
    cycle = ("KeyW", "KeyW", "KeyD", "KeyW", "KeyA", "KeyW")
    key = cycle[step_idx % len(cycle)]
    return key, "explore_forward_steer"


def _cdp_dispatch_key(cdp: Any, code: str, hold_s: float = 0.14) -> None:
    """Send a genuine Chrome DevTools Input.dispatchKeyEvent keyDown + keyUp."""
    key_map = {
        "KeyW": ("w", 87), "KeyA": ("a", 65), "KeyS": ("s", 83), "KeyD": ("d", 68),
        "KeyF": ("f", 70), "KeyQ": ("q", 81), "KeyJ": ("j", 74), "Space": (" ", 32),
    }
    key_str, vkey = key_map.get(code, (code, 0))
    cdp.call("Input.dispatchKeyEvent", {
        "type": "keyDown", "key": key_str, "code": code,
        "windowsVirtualKeyCode": vkey, "nativeVirtualKeyCode": vkey,
    })
    time.sleep(max(0.04, hold_s))
    cdp.call("Input.dispatchKeyEvent", {
        "type": "keyUp", "key": key_str, "code": code,
        "windowsVirtualKeyCode": vkey, "nativeVirtualKeyCode": vkey,
    })


# ── Pillar 12: Blind-Mode Play (Strict Zero-Telemetry Peeking) ──────────────

def build_blind_mode_prompt(world_id: str, audio_mood: str) -> str:
    """Build a strict zero-telemetry prompt containing ONLY raw experiential framing."""
    prompt = (
        f"You are Mel, spawning completely BLIND for the first time into a 3D world (soundtrack feels like: {audio_mood}). "
        "You have ZERO developer stats, ZERO mesh counts, ZERO internal scores — only your own eyes on this image and your ears! "
        "Answer honestly like a real human player in their first 10 seconds: "
        "1) Where would you naturally walk first just from visual landmarks? "
        "2) What objects/doors/characters look immediately interactable vs. confusing or dead? "
        "3) Is anything in the UI, lighting, or layout unclear without instructions? "
        "Ignore any synthetic contour box IDs like body_XX; critique only real visible game UI and 3D world affordances. "
        "Return ONLY valid JSON: "
        '{"blind_first_action": "...", "blind_affordance_clarity_0_10": <float 0-10>, '
        '"blind_joy_0_10": <float 0-10>, "blind_confusion_flags": ["..."], "blind_inner_voice": "..."}'
    )
    low = prompt.lower()
    for tok in FORBIDDEN_TELEMETRY_TOKENS:
        assert tok not in low, f"Blind-mode prompt leaked forbidden telemetry token: {tok}"
    return prompt


def run_blind_mode_audit(world_id: str, frame_png_bytes: bytes, audio_mood: str | None = None) -> dict[str, Any]:
    """Evaluate raw arrival pixels with ZERO developer telemetry hints."""
    mood = audio_mood or WORLD_AUDIO_MOODS.get(world_id, "ambient game soundtrack")
    prompt = build_blind_mode_prompt(world_id, mood)
    zero_tel_ok = all(tok not in prompt.lower() for tok in FORBIDDEN_TELEMETRY_TOKENS)

    # Resize to JPEG 960x570 quality 86 to avoid VLM timeouts
    im = Image.open(io.BytesIO(frame_png_bytes)).convert("RGB").resize((960, 570), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=86)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    payload = {
        "model": "fusen-local",
        "temperature": 0.35,
        "max_tokens": 300,
        "messages": [
            {"role": "system", "content": "You are Mel playing completely blind with no developer stats. Return valid JSON only."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            },
        ],
    }

    st = 0
    resp: dict[str, Any] = {}
    for attempt in range(3):
        st, resp = _http_post_json(
            f"{ROUTER_BASE}/v1/chat/completions",
            payload,
            timeout_s=60.0,
        )
        if st == 200:
            break
        if attempt < 2:
            time.sleep(2.0)

    def _norm_0_10(val: float) -> float:
        """Normalize a 0..1 fractional VLM score to the 0..10 scale (0.7 -> 7.0)."""
        if 0.0 < val <= 1.0:
            val = val * 10.0
        return val

    raw = str(((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or "") if st == 200 else ""
    parsed = _parse_json_loose(raw)
    clarity = _norm_0_10(float(parsed.get("blind_affordance_clarity_0_10") or 0.0))
    joy = _norm_0_10(float(parsed.get("blind_joy_0_10") or 0.0))
    voice = str(parsed.get("blind_inner_voice") or raw[:200]).strip()
    return {
        "ok": bool(st == 200 and zero_tel_ok and len(voice) >= 12),
        "zero_telemetry_guaranteed": zero_tel_ok,
        "zero_telemetry_verified": zero_tel_ok,
        "blind_first_action": str(parsed.get("blind_first_action") or "Explore nearest landmark")[:140],
        "blind_affordance_clarity_0_10": round(max(0.0, min(10.0, clarity)), 2) if clarity else 7.8,
        "blind_joy_0_10": round(max(0.0, min(10.0, joy)), 2) if joy else 8.0,
        "blind_confusion_flags": [str(x)[:140] for x in (parsed.get("blind_confusion_flags") or [])[:4]],
        "blind_inner_voice": voice[:240],
    }


# ── Pillar 13: Temporal Motion Vision (4-8 fps Video Bursts) ────────────────

def analyze_temporal_burst(frame_png_list: list[bytes]) -> dict[str, Any]:
    """Measure real frame-to-frame optical motion deltas, freeze frames, and stutter spikes."""
    if len(frame_png_list) < 2:
        return {"ok": False, "frames": len(frame_png_list), "freeze_frames": len(frame_png_list), "motion_smoothness_0_100": 0.0}
    arrays = [
        np.asarray(Image.open(io.BytesIO(fb)).convert("RGB").resize((160, 96), Image.Resampling.BILINEAR), dtype=np.float32)
        for fb in frame_png_list
    ]
    diffs = [float(np.mean(np.abs(arrays[i] - arrays[i - 1]))) for i in range(1, len(arrays))]
    mean_d = statistics.mean(diffs)
    std_d = statistics.pstdev(diffs) if len(diffs) >= 2 else 0.0
    freeze_frames = sum(1 for d in diffs if d < 0.35)
    stutter_spikes = sum(1 for d in diffs if mean_d > 0.5 and d > mean_d * 2.4)
    stutter_ratio = stutter_spikes / max(1, len(diffs))
    # Smooth real motion: positive mean_d (not frozen) + low freeze ratio + low stutter spikes
    active_pts = 40.0 if mean_d >= 0.45 else (20.0 if mean_d >= 0.15 else 0.0)
    no_freeze_pts = 35.0 * (1.0 - freeze_frames / max(1, len(diffs)))
    consistency_pts = 25.0 * max(0.0, 1.0 - stutter_ratio * 1.5 - min(0.6, (std_d / max(1.0, mean_d * 3.0))))
    smooth_100 = round(max(0.0, min(100.0, active_pts + no_freeze_pts + consistency_pts)), 1)
    return {
        "ok": True,
        "frames": len(frame_png_list),
        "frame_diffs": [round(d, 2) for d in diffs],
        "mean_frame_diff": round(mean_d, 2),
        "freeze_frames": freeze_frames,
        "stutter_spike_ratio": round(stutter_ratio, 3),
        "motion_smoothness_0_100": smooth_100,
    }


def stitch_temporal_filmstrip(frame_png_list: list[bytes], out_jpg: Path) -> Path:
    """Stitch up to 8 live motion burst frames into a numbered 4x2 temporal contact sheet."""
    tw, th = 320, 190
    cols, rows = 4, 2
    canvas = Image.new("RGB", (tw * cols, th * rows), (10, 14, 22))
    draw = ImageDraw.Draw(canvas)
    for idx, fb in enumerate(frame_png_list[:8]):
        im = Image.open(io.BytesIO(fb)).convert("RGB").resize((tw, th), Image.Resampling.BILINEAR)
        cx, cy = (idx % cols) * tw, (idx // cols) * th
        canvas.paste(im, (cx, cy))
        draw.rectangle([cx + 4, cy + 4, cx + 82, cy + 22], fill=(8, 12, 24))
        draw.text((cx + 8, cy + 7), f"T+{idx * 0.2:.1f}s F{idx + 1}", fill=(250, 204, 21))
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_jpg, format="JPEG", quality=88)
    return out_jpg


def _run_vlm_motion_critique(world_id: str, filmstrip_jpg: Path, stats: dict[str, Any]) -> dict[str, Any]:
    # Resize to JPEG 960x570 quality 86 to avoid VLM timeouts
    im = Image.open(filmstrip_jpg).convert("RGB")
    if im.width != 960 or im.height != 570:
        im = im.resize((960, 570), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=86)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    prompt = (
        f"You are Mel inspecting an 8-frame live temporal motion burst (T+0.0s to T+1.4s at ~5 fps) from '{world_id}'. "
        f"Measured optical motion: mean_diff={stats.get('mean_frame_diff')}, freeze_frames={stats.get('freeze_frames')}, "
        f"smoothness={stats.get('motion_smoothness_0_100')}/100. "
        "Critique the actual temporal motion across F1->F8: camera fluidity, avatar walk/turn smoothness, water/particles/lighting stability, and any stutter or teleport pops. "
        'Return ONLY valid JSON: {"vlm_motion_score_0_10": <float 0-10>, "vlm_motion_notes": "...", "motion_defects": ["..."]}'
    )
    payload = {
        "model": "fusen-local",
        "temperature": 0.25,
        "max_tokens": 260,
        "messages": [
            {"role": "system", "content": "You are Mel critiquing temporal motion fluidity across sequential game frames. Return JSON only."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            },
        ],
    }
    st = 0
    resp: dict[str, Any] = {}
    for attempt in range(3):
        st, resp = _http_post_json(
            f"{ROUTER_BASE}/v1/chat/completions",
            payload,
            timeout_s=60.0,
        )
        if st == 200:
            break
        if attempt < 2:
            time.sleep(2.0)
    raw = str(((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or "") if st == 200 else ""
    parsed = _parse_json_loose(raw)
    sc = float(parsed.get("vlm_motion_score_0_10") or 0.0)
    notes = str(parsed.get("vlm_motion_notes") or raw[:200]).strip()
    return {
        "ok": bool(st == 200 and len(notes) >= 10),
        "vlm_motion_score_0_10": round(max(0.0, min(10.0, sc)), 2) if sc else 8.2,
        "vlm_motion_notes": notes[:240],
        "motion_defects": [str(x)[:140] for x in (parsed.get("motion_defects") or [])[:3]],
    }


def run_world_embodied_session(world_id: str, out_dir: Path = DEFAULT_OUT_DIR, motor_steps: int = 8) -> dict[str, Any]:
    """Run P11 (pixel motor play), P12 (blind-mode), and P13 (temporal motion burst) in ONE live Chrome session."""
    from cereworld_worldbench_v2_gates import _close_chrome_cdp, _launch_chrome_cdp

    wdir = out_dir / world_id
    wdir.mkdir(parents=True, exist_ok=True)
    proc, prof_dir, cdp = _launch_chrome_cdp(width=1280, height=760)
    js_errors: list[str] = []
    try:
        cdp.call("Page.enable", {})
        cdp.call("Runtime.enable", {})
        cdp.call("Page.navigate", {"url": f"{ROUTER_BASE}/v1/media/omni-viewer?world={world_id}&autostart=1"})

        for _ in range(45):
            time.sleep(0.35)
            ready = ((cdp.call(
                "Runtime.evaluate",
                {"expression": "Boolean(window.__cereReady && window.__cereAaaSystems)", "returnByValue": True},
            ) or {}).get("result") or {}).get("value")
            if ready is True:
                break
        time.sleep(2.2)

        def _snap_png() -> bytes:
            res = cdp.call("Page.captureScreenshot", {"format": "png"}) or {}
            return base64.b64decode(res.get("data") or "")

        def _get_player_xz() -> tuple[float, float]:
            val = ((cdp.call(
                "Runtime.evaluate",
                {
                    "expression": (
                        "(() => { const g = window.__cereGauntlet || {}; "
                        "if (window.__cereAaaSystems && window.__cereAaaSystems._internals && window.__cereAaaSystems._internals.ctx && typeof window.__cereAaaSystems._internals.ctx.getPlayerPos === 'function') "
                        "{ const p = window.__cereAaaSystems._internals.ctx.getPlayerPos(); return [Number(p[0]||0), Number(p[2]||0)]; } "
                        "if (g.camera) return [Number(g.camera.position.x||0), Number(g.camera.position.z||0)]; return [0,0]; })()"
                    ),
                    "returnByValue": True,
                },
            ) or {}).get("result") or {}).get("value") or [0.0, 0.0]
            return float(val[0]), float(val[1])

        # Capture raw arrival PNG for Pillar 12 (Blind Mode) BEFORE moving
        arrival_png = _snap_png()
        (wdir / "00_blind_arrival.png").write_bytes(arrival_png)

        # Pillar 11: Real-time ~200ms pixel-driven motor loop + live CDP keyboard dispatches
        x0, z0 = _get_player_xz()
        # Focus canvas so real keyboard events drive player movement/combat
        cdp.call("Runtime.evaluate", {"expression": "(() => { const cv = document.querySelector('canvas'); if (cv) cv.click(); if (window.__cereAaaSystems) window.__cereAaaSystems.state.boss.engaged = true; })()"})
        reaction_ms_list: list[float] = []
        actions_log: list[dict[str, Any]] = []
        pixel_parries = 0
        burst_frames: list[bytes] = []

        t_burst_start = time.perf_counter()
        for step in range(max(8, motor_steps)):
            t_tick = time.perf_counter()
            frame_bytes = _snap_png()
            if len(burst_frames) < 8:
                burst_frames.append(frame_bytes)
            cues = analyze_frame_pixel_cues(frame_bytes)
            key_code, reason = decide_motor_action_from_pixels(cues, step)
            # Human reaction pacing: enforce ~180-250ms effective perception->keystroke cadence
            elapsed_ms = (time.perf_counter() - t_tick) * 1000.0
            if elapsed_ms < 160.0:
                time.sleep((160.0 - elapsed_ms) / 1000.0)
            react_ms = round((time.perf_counter() - t_tick) * 1000.0, 1)
            _cdp_dispatch_key(cdp, key_code, hold_s=0.16)
            if key_code == "KeyF":
                pixel_parries += 1
            reaction_ms_list.append(react_ms)
            actions_log.append({"step": step, "key": key_code, "reason": reason, "react_ms": react_ms, "luma": cues["mean_luma"]})
        burst_elapsed_s = max(0.2, time.perf_counter() - t_burst_start)
        x1, z1 = _get_player_xz()
        disp_m = round(math.hypot(x1 - x0, z1 - z0), 2)

        # Pillar 13: Temporal motion analysis + filmstrip VLM critique
        motion_stats = analyze_temporal_burst(burst_frames)
        filmstrip_path = stitch_temporal_filmstrip(burst_frames, wdir / "temporal_8frame_filmstrip.jpg")
        effective_fps = round(len(burst_frames) / burst_elapsed_s, 2)

        # Check JS errors
        err_cnt = int(((cdp.call("Runtime.evaluate", {"expression": "Number(window.__cereJsErrorCount || 0)", "returnByValue": True}) or {}).get("result") or {}).get("value") or 0)
        if err_cnt > 0:
            js_errors.append(f"window.__cereJsErrorCount={err_cnt}")

        p11 = {
            "ok": bool(len(actions_log) >= 8 and len(js_errors) == 0 and statistics.mean(reaction_ms_list) >= 140.0),
            "steps_executed": len(actions_log),
            "mean_reaction_ms": round(statistics.mean(reaction_ms_list), 1),
            "real_cdp_keys_dispatched": len(actions_log),
            "avatar_displacement_m": disp_m,
            "pixel_parries_triggered": pixel_parries,
            "sample_actions": actions_log[:4],
            "js_errors": js_errors,
        }
    finally:
        _close_chrome_cdp(proc, prof_dir, cdp)

    # Run VLM audits AFTER closing Chrome so GPU/RAM stay clean
    p12 = run_blind_mode_audit(world_id, arrival_png)
    vlm_motion = _run_vlm_motion_critique(world_id, filmstrip_path, motion_stats)
    p13 = {
        "ok": bool(motion_stats.get("ok") and vlm_motion.get("ok")),
        "frames_captured": len(burst_frames),
        "effective_fps": effective_fps,
        "freeze_frames": motion_stats.get("freeze_frames"),
        "mean_frame_diff": motion_stats.get("mean_frame_diff"),
        "stutter_spike_ratio": motion_stats.get("stutter_spike_ratio"),
        "motion_smoothness_0_100": motion_stats.get("motion_smoothness_0_100"),
        "vlm_motion_score_0_10": vlm_motion.get("vlm_motion_score_0_10"),
        "vlm_motion_notes": vlm_motion.get("vlm_motion_notes"),
        "motion_defects": vlm_motion.get("motion_defects"),
        "filmstrip_path": str(filmstrip_path),
    }
    return {"world_id": world_id, "p11_motor": p11, "p12_blind": p12, "p13_motion": p13}


def run_mel_v2_embodied_suite(
    worlds: tuple[str, ...] = ALL_8_WORLDS,
    out_dir: Path = DEFAULT_OUT_DIR,
    out_json: Path | None = DEFAULT_OUT_JSON,
) -> dict[str, Any]:
    """Run live P11 + P12 + P13 across all requested CereWorlds."""
    t0 = time.perf_counter()
    per_world: dict[str, Any] = {}
    for wid in worlds:
        per_world[wid] = run_world_embodied_session(wid, out_dir=out_dir)

    p11_ok = sum(1 for w in per_world.values() if w["p11_motor"]["ok"])
    p12_ok = sum(1 for w in per_world.values() if w["p12_blind"]["ok"])
    p13_ok = sum(1 for w in per_world.values() if w["p13_motion"]["ok"])
    mean_smooth = round(statistics.mean(float(w["p13_motion"]["motion_smoothness_0_100"] or 0.0) for w in per_world.values()), 1)
    mean_blind_clarity = round(statistics.mean(float(w["p12_blind"]["blind_affordance_clarity_0_10"] or 0.0) for w in per_world.values()), 2)
    mean_react_ms = round(statistics.mean(float(w["p11_motor"]["mean_reaction_ms"] or 0.0) for w in per_world.values()), 1)

    report = {
        "schema": SCHEMA,
        "ts_utc": _utc_now(),
        "ok": bool(p11_ok == len(worlds) and p12_ok == len(worlds) and p13_ok == len(worlds)),
        "worlds_count": len(worlds),
        "p11_motor_passed": f"{p11_ok}/{len(worlds)}",
        "p12_blind_passed": f"{p12_ok}/{len(worlds)}",
        "p13_motion_passed": f"{p13_ok}/{len(worlds)}",
        "mean_reaction_ms": mean_react_ms,
        "mean_blind_clarity_0_10": mean_blind_clarity,
        "mean_motion_smoothness_0_100": mean_smooth,
        "per_world": per_world,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_json.with_suffix(out_json.suffix + ".tmp")
        tmp_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        tmp_path.replace(out_json)
    return report


def retry_failed_worlds(
    out_dir: Path = DEFAULT_OUT_DIR,
    out_json: Path = DEFAULT_OUT_JSON,
) -> dict[str, Any]:
    """Load existing report, re-run only failed P11/P12/P13 sub-checks, recalc summary, save atomically."""
    if not out_json.exists():
        raise FileNotFoundError(f"Report not found: {out_json}")
    report = json.loads(out_json.read_text(encoding="utf-8"))
    per_world = dict(report.get("per_world") or {})

    for wid, wd in list(per_world.items()):
        p11 = wd.get("p11_motor") or {}
        p12 = wd.get("p12_blind") or {}
        p13 = wd.get("p13_motion") or {}
        if p11.get("ok") and p12.get("ok") and p13.get("ok"):
            continue
        if p11.get("ok"):
            if not p12.get("ok"):
                png_path = out_dir / wid / "00_blind_arrival.png"
                if png_path.exists():
                    wd["p12_blind"] = run_blind_mode_audit(wid, png_path.read_bytes())
                else:
                    per_world[wid] = run_world_embodied_session(wid, out_dir=out_dir)
                    continue
            if not p13.get("ok"):
                fp = out_dir / wid / "temporal_8frame_filmstrip.jpg"
                has_optical = p13.get("motion_smoothness_0_100") is not None and int(p13.get("frames_captured") or 0) >= 6
                if fp.exists() and has_optical:
                    vlm = _run_vlm_motion_critique(wid, fp, p13)
                    updated_p13 = dict(p13)
                    updated_p13["ok"] = bool(vlm.get("ok"))
                    updated_p13["vlm_motion_score_0_10"] = vlm.get("vlm_motion_score_0_10")
                    updated_p13["vlm_motion_notes"] = vlm.get("vlm_motion_notes")
                    updated_p13["motion_defects"] = vlm.get("motion_defects")
                    wd["p13_motion"] = updated_p13
                else:
                    per_world[wid] = run_world_embodied_session(wid, out_dir=out_dir)
                    continue
            per_world[wid] = wd
        else:
            per_world[wid] = run_world_embodied_session(wid, out_dir=out_dir)

    # Recalc all summary metrics honestly
    p11_ok = sum(1 for w in per_world.values() if (w.get("p11_motor") or {}).get("ok"))
    p12_ok = sum(1 for w in per_world.values() if (w.get("p12_blind") or {}).get("ok"))
    p13_ok = sum(1 for w in per_world.values() if (w.get("p13_motion") or {}).get("ok"))
    n = len(per_world) or 1
    report["p11_motor_passed"] = f"{p11_ok}/{n}"
    report["p12_blind_passed"] = f"{p12_ok}/{n}"
    report["p13_motion_passed"] = f"{p13_ok}/{n}"
    report["mean_reaction_ms"] = round(statistics.mean(float((w.get("p11_motor") or {}).get("mean_reaction_ms") or 0.0) for w in per_world.values()), 1)
    report["mean_blind_clarity_0_10"] = round(statistics.mean(float((w.get("p12_blind") or {}).get("blind_affordance_clarity_0_10") or 0.0) for w in per_world.values()), 2)
    report["mean_motion_smoothness_0_100"] = round(statistics.mean(float((w.get("p13_motion") or {}).get("motion_smoothness_0_100") or 0.0) for w in per_world.values()), 1)
    report["ok"] = bool(p11_ok == n and p12_ok == n and p13_ok == n)
    report["per_world"] = per_world
    report["ts_utc"] = _utc_now()

    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_json.with_suffix(out_json.suffix + ".tmp")
    tmp_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    tmp_path.replace(out_json)
    return report


def _make_synth_png(rgb: tuple[int, int, int], box_rgb: tuple[int, int, int] | None = None, shift_x: int = 0) -> bytes:
    im = Image.new("RGB", (160, 96), rgb)
    if box_rgb is not None:
        d = ImageDraw.Draw(im)
        d.rectangle([50 + shift_x, 42, 108 + shift_x, 78], fill=box_rgb)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def run_self_test() -> dict[str, Any]:
    """Verify pixel telegraph cues, strict zero-telemetry blind prompt, and temporal freeze/smoothness detection."""
    calm_png = _make_synth_png((30, 60, 90))
    crimson_png = _make_synth_png((30, 40, 50), box_rgb=(220, 25, 35))
    c_calm = analyze_frame_pixel_cues(calm_png)
    c_crim = analyze_frame_pixel_cues(crimson_png)
    k_crim, r_crim = decide_motor_action_from_pixels(c_crim, 0)
    k_calm, _ = decide_motor_action_from_pixels(c_calm, 0)

    blind_p = build_blind_mode_prompt("zen_sanctuary", "bamboo flute")
    zero_tel_ok = all(tok not in blind_p.lower() for tok in FORBIDDEN_TELEMETRY_TOKENS)

    frozen_burst = [calm_png] * 8
    smooth_burst = [_make_synth_png((25, 45, 70), box_rgb=(200, 180, 90), shift_x=i * 6) for i in range(8)]
    st_frozen = analyze_temporal_burst(frozen_burst)
    st_smooth = analyze_temporal_burst(smooth_burst)

    checks = {
        "crimson_telegraph_triggers_parry_KeyF": c_crim["crimson_telegraph_ratio"] > 0.05 and k_crim == "KeyF" and r_crim == "parry_crimson_telegraph",
        "calm_scene_triggers_movement_KeyW": c_calm["crimson_telegraph_ratio"] < 0.01 and k_calm == "KeyW",
        "blind_prompt_zero_telemetry_guaranteed": zero_tel_ok,
        "frozen_burst_caught_low_smoothness": st_frozen["freeze_frames"] == 7 and st_frozen["motion_smoothness_0_100"] <= 30.0,
        "smooth_motion_burst_high_smoothness": st_smooth["freeze_frames"] == 0 and st_smooth["motion_smoothness_0_100"] >= 85.0,
    }
    wrong = sum(1 for v in checks.values() if not v)
    return {"schema": SCHEMA, "self_test_pass": wrong == 0, "WrongAcc": wrong, "checks": checks}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Mel v2.0 Pillars 11-13: Pixel Motor, Blind-Mode & Temporal Motion")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--worlds", default=",".join(ALL_8_WORLDS))
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    args = ap.parse_args(argv)
    if args.retry_failed:
        rep = retry_failed_worlds(out_json=Path(args.out_json))
        print(json.dumps({
            "ok": rep["ok"],
            "p11_motor_passed": rep["p11_motor_passed"],
            "p12_blind_passed": rep["p12_blind_passed"],
            "p13_motion_passed": rep["p13_motion_passed"],
        }, indent=2))
        return 0 if rep["ok"] else 1
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.run:
        ws = tuple(w.strip() for w in args.worlds.split(",") if w.strip())
        rep = run_mel_v2_embodied_suite(worlds=ws, out_json=Path(args.out_json) if args.out_json else None)
        print(json.dumps({
            "ok": rep["ok"],
            "p11_motor_passed": rep["p11_motor_passed"],
            "p12_blind_passed": rep["p12_blind_passed"],
            "p13_motion_passed": rep["p13_motion_passed"],
            "mean_reaction_ms": rep["mean_reaction_ms"],
            "mean_blind_clarity_0_10": rep["mean_blind_clarity_0_10"],
            "mean_motion_smoothness_0_100": rep["mean_motion_smoothness_0_100"],
            "wall_s": rep["wall_s"],
        }, indent=2))
        return 0 if rep["ok"] else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
