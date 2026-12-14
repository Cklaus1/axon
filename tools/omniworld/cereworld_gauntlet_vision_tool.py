#!/usr/bin/env python3
"""CereWorld 1000x Gauntlet — Visual Understanding, Live Chrome Play & Double-Blind AAA Judge Tool.

Gives persistent `micode` Builder & Critic sessions real eyes and hands:
  1. `play`        — Launches headless Chrome against live/preview CereWorld, plays the game
                     (WASD, jump, slash/drive, 360 orbit), captures multi-angle screenshots +
                     4s strip + WebGL/DOM/blocky/occlusion/flare/horizon telemetry.
  2. `blind-judge` — True double-blind A/B comparison (forward + swapped order) via GPU-0
                     Qwen3.5-VL Pixel-Native LoRA v4 (:18501) + CereWorld Multimodal
                     VisualPatchTokenizer (256-dim cosine parity) + pixel craft diagnostics
                     against real curated NAS AAA gameplay reference frames.
  3. `score-all`   — Plays & blind-judges all 6 worlds against their NAS AAA reference packs.

Safety: Strictly CPU / cuda:0 (:18501). NEVER touches GPU 1 (:18307/:18308/cere-t4.service),
Holdout-B, or frozen baselines.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import secrets
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cereworld_aaa_6gap_benches import (  # noqa: E402
    DEFAULT_LORA_V4_URL,
    DEFAULT_ROUTER_URL,
    _compute_nas_visual_parity,
    _measure_ui_occlusion_pct,
    _resolve_nas_ref_keyframe,
)
from cereworld_worldbench_v2_gates import (  # noqa: E402
    _capture_png_bytes,
    _close_chrome_cdp,
    _launch_chrome_cdp,
)
from cereworld_aaa_youtube_study_library import assert_safe_target  # noqa: E402

SCHEMA = "cereworld.gauntlet_vision_tool.v1"
GAUNTLET_AAA_REFS = Path("/var/lib/axon-forge/gauntlet/aaa_refs")
ALL_WORLDS = (
    "neon_harbor",
    "zen_sanctuary",
    "sunset_speedway",
    "aethergate_frontier",
    "sunken_catacombs",
    "taste_arena",
)
WORLD_TO_LANE = {
    "neon_harbor": "lane_02_neon_harbor",
    "zen_sanctuary": "lane_03_zen_sanctuary",
    "sunset_speedway": "lane_04_sunset_speedway",
    "aethergate_frontier": "lane_05_combat_kinesthetics",
    "sunken_catacombs": "lane_05_combat_kinesthetics",
    "taste_arena": "lane_06_hud_taste_arena",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _measure_orange_flare_blob_pct(frame_rgb: np.ndarray) -> float:
    """Detect oversized bright orange/amber additive glow blobs on the viewport."""
    arr = np.asarray(frame_rgb, dtype=np.float32)
    if arr.size == 0:
        return 0.0
    h, w = arr.shape[:2]
    # Inspect main gameplay area (exclude top bar & bottom HUD edges)
    reg = arr[int(h * 0.14):int(h * 0.86), int(w * 0.04):int(w * 0.96), :3]
    r, g, b = reg[:, :, 0], reg[:, :, 1], reg[:, :, 2]
    # Oversaturated glowing orange/peach flare cores
    flare = (r > 220.0) & (g > 135.0) & (g < 245.0) & (b < 155.0) & ((r - b) > 75.0)
    return round(100.0 * float(np.count_nonzero(flare)) / max(1, flare.size), 2)


def _measure_horizon_relief_100(frame_rgb: np.ndarray) -> float:
    """Measure silhouette & edge richness across the upper-mid horizon band (y in 12%..48%)."""
    arr = np.asarray(frame_rgb, dtype=np.float32)
    if arr.size == 0:
        return 0.0
    h, w = arr.shape[:2]
    band = arr[int(h * 0.12):int(h * 0.48), :, :3]
    lum = 0.299 * band[:, :, 0] + 0.587 * band[:, :, 1] + 0.114 * band[:, :, 2]
    # Vertical skyline edge + horizontal variation across columns
    col_profile = lum.mean(axis=0)
    col_var = float(np.std(col_profile))
    gx = float(np.abs(np.diff(lum, axis=1)).mean())
    gy = float(np.abs(np.diff(lum, axis=0)).mean())
    raw = col_var * 1.4 + (gx + gy) * 3.2
    return round(max(0.0, min(100.0, raw)), 1)


def _compute_multimodal_encoder_cosine(live_rgb: np.ndarray, ref_rgb: np.ndarray) -> float:
    """Compute 256-dim VisualPatchTokenizer cosine similarity via cereworld_multimodal_encoder (CPU)."""
    try:
        import torch
        from cereworld_multimodal_encoder import VisualPatchTokenizer  # noqa: E402

        torch.manual_seed(42)
        tok = VisualPatchTokenizer(d_latent=256).eval()
        def _prep(arr: np.ndarray) -> "torch.Tensor":
            im = Image.fromarray(np.asarray(arr, dtype=np.uint8)).convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
            t = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).unsqueeze(0)
            return t

        with torch.no_grad():
            z_live = tok(_prep(live_rgb))
            z_ref = tok(_prep(ref_rgb))
            # Handle tuple or tensor output cleanly
            if isinstance(z_live, tuple):
                z_live = z_live[0]
            if isinstance(z_ref, tuple):
                z_ref = z_ref[0]
            v1 = z_live.reshape(-1).float()
            v2 = z_ref.reshape(-1).float()
            cos = float(torch.nn.functional.cosine_similarity(v1.unsqueeze(0), v2.unsqueeze(0)).item())
            return round(max(0.0, min(1.0, (cos + 1.0) * 0.5)), 4)
    except Exception:
        return 0.5


def _call_lora_v4_pair(
    anchor_img: Path,
    challenger_img: Path,
    *,
    domain: str,
    criteria: str,
    lora_url: str = DEFAULT_LORA_V4_URL,
) -> dict[str, Any]:
    assert_safe_target(lora_url, "lora_v4_url")
    if anchor_img.resolve() == challenger_img.resolve():
        raise ValueError("ANTI-CHEAT: self-comparison (anchor_img == challenger_img) is forbidden")
    payload = {
        "anchor_img": str(anchor_img),
        "challenger_img": str(challenger_img),
        "domain": domain,
        "criteria": criteria,
    }
    req = urllib.request.Request(
        f"{lora_url.rstrip('/')}/v1/judge-pair",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        return json.loads(resp.read().decode("utf-8"))


def resolve_aaa_refs_for_lane(lane: str, world_id: str | None = None, limit: int = 3) -> list[Path]:
    """Return curated NAS AAA reference frames for a lane or world."""
    manifest_p = GAUNTLET_AAA_REFS / "manifest.json"
    refs: list[Path] = []
    if manifest_p.is_file():
        try:
            m = json.loads(manifest_p.read_text(encoding="utf-8"))
            for item in (m.get("lanes", {}).get(lane) or []):
                p = Path(str(item.get("path") or ""))
                if p.is_file():
                    refs.append(p)
        except Exception:
            pass
    if not refs and world_id:
        kf = _resolve_nas_ref_keyframe(world_id)
        if kf and kf.is_file():
            refs.append(kf)
    return refs[:limit]


def play_and_capture_world(
    world_id: str,
    *,
    base_url: str = DEFAULT_ROUTER_URL,
    out_dir: Path,
) -> dict[str, Any]:
    """Launch headless Chrome, actively play the 3D world, and capture multi-angle visuals + metrics."""
    assert_safe_target(base_url, "base_url")
    assert_safe_target(out_dir, "out_dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    proc, prof_dir, cdp = _launch_chrome_cdp(width=1280, height=720)
    console_errors: list[str] = []
    try:
        cdp.call("Runtime.enable")
        cdp.call("Page.enable")
        url = f"{base_url.rstrip('/')}/v1/media/omni-viewer?world={world_id}&autostart=1"
        cdp.call("Page.navigate", {"url": url})

        # Wait for engine + GLB assets to settle
        ready = False
        for _ in range(48):
            time.sleep(0.25)
            try:
                st = cdp.eval_js(
                    "Boolean(window.__omniReady) && "
                    "(!window.__cereCharacterAssetProbe || (window.__cereCharacterAssetProbe().hero_tris || 0) > 1000)"
                )
                if st:
                    ready = True
                    break
            except Exception:
                pass
        time.sleep(1.2)

        def _snap(name: str) -> tuple[Path, np.ndarray]:
            png = _capture_png_bytes(cdp)
            p = out_dir / f"{world_id}_{name}.jpg"
            with Image.open(io.BytesIO(png)) as im:
                rgb_im = im.convert("RGB")
                rgb_im.save(p, "JPEG", quality=90)
                arr = np.asarray(rgb_im, dtype=np.uint8)
            return p, arr

        def _press_key(code: str, key: str, hold_s: float = 0.35) -> None:
            try:
                cdp.call("Input.dispatchKeyEvent", {"type": "keyDown", "code": code, "key": key})
                time.sleep(hold_s)
                cdp.call("Input.dispatchKeyEvent", {"type": "keyUp", "code": code, "key": key})
            except Exception:
                pass

        # 1. Arrival hero vista
        p_arrival, arr_arrival = _snap("01_arrival")

        # 2. Active play: walk + turn
        _press_key("KeyW", "w", 0.45)
        _press_key("KeyD", "d", 0.25)
        time.sleep(0.2)
        p_move, arr_move = _snap("02_play_move")

        # 3. Genre action: drive car in speedway or combat slash / orbit
        if world_id == "sunset_speedway":
            _press_key("KeyF", "f", 0.1)
            _press_key("KeyW", "w", 0.55)
        else:
            cdp.eval_js("window.__cereTriggerAttack && window.__cereTriggerAttack()")
            _press_key("Space", " ", 0.15)
        time.sleep(0.2)
        p_action, arr_action = _snap("03_play_action")

        # 4. Wide scenic orbit sweep
        cdp.eval_js("window.__cereOrbitPan && window.__cereOrbitPan(0.65)")
        time.sleep(0.35)
        p_orbit, arr_orbit = _snap("04_orbit_wide")

        # Build 4-panel visual strip
        tw, th = 320, 180
        strip = Image.new("RGB", (tw * 4, th), (10, 14, 22))
        for i, arr in enumerate((arr_arrival, arr_move, arr_action, arr_orbit)):
            strip.paste(Image.fromarray(arr).resize((tw, th), Image.Resampling.LANCZOS), (i * tw, 0))
        p_strip = out_dir / f"{world_id}_play_strip.jpg"
        strip.save(p_strip, "JPEG", quality=90)

        # Gather engine telemetry
        craft = cdp.eval_js("window.__cereGeometryCraftAudit ? window.__cereGeometryCraftAudit() : {}") or {}
        gauntlet = cdp.eval_js(
            "window.__cereGauntlet ? {loaded: window.__cereGauntlet.loadedModules || [], "
            "errors: window.__cereGauntlet.moduleErrors || []} : {loaded: [], errors: []}"
        ) or {}
        perf = cdp.eval_js(
            "window.__cerePerfSnapshot ? window.__cerePerfSnapshot() : "
            "(window.__cereRendererInfo || {})"
        ) or {}
        js_errs = cdp.eval_js("window.__cereConsoleErrors || []") or []
        if isinstance(js_errs, list):
            console_errors.extend(str(e) for e in js_errs[:10])
        for me in (gauntlet.get("errors") or []):
            console_errors.append(f"gauntlet_module_error: {me}")

        ui_occ = _measure_ui_occlusion_pct(arr_arrival)
        flare_pct = _measure_orange_flare_blob_pct(arr_arrival)
        horizon_100 = _measure_horizon_relief_100(arr_arrival)

        # Real DOM UI occlusion: query actual fixed/absolute HTML elements overlapping the central gameplay box.
        # Fix reviewer issues: skip transparent layout wrappers, avoid double-counting nested elements, and
        # normalize by the gameplay box area rather than viewport area.
        dom_ui_occ = cdp.eval_js(
            """(function(){
                var vw = window.innerWidth || 1280, vh = window.innerHeight || 720;
                /* central gameplay box: y 18%-92%, x 5%-95% */
                var boxTop = vh * 0.18, boxBot = vh * 0.92;
                var boxLeft = vw * 0.05, boxRight = vw * 0.95;
                var boxArea = (boxRight - boxLeft) * (boxBot - boxTop);
                if (boxArea <= 0) return 0.0;

                /* Coarse occupancy grid (one boolean per 2% cell) to compute union area and avoid double-counting. */
                var CELL = Math.max(4, Math.floor(Math.min(vw, vh) / 50));
                var cols = Math.ceil(vw / CELL), rows = Math.ceil(vh / CELL);
                var grid = new Uint8Array(cols * rows);

                function isTransparentWrapper(el, cs) {
                    var bg = cs.backgroundColor || '';
                    var transparent = (bg === '' || bg === 'transparent' || bg === 'rgba(0, 0, 0, 0)');
                    if (!transparent) return false;
                    /* Still require it to have no border, no background-image, and no direct text content. */
                    if (cs.backgroundImage && cs.backgroundImage !== 'none') return false;
                    var bw = parseFloat(cs.borderTopWidth) || 0;
                    var br = parseFloat(cs.borderRightWidth) || 0;
                    var bb = parseFloat(cs.borderBottomWidth) || 0;
                    var bl = parseFloat(cs.borderLeftWidth) || 0;
                    if (bw > 0 || br > 0 || bb > 0 || bl > 0) return false;
                    /* Direct text only (ignore elements whose text is in children). */
                    var direct = '';
                    for (var n = el.firstChild; n; n = n.nextSibling) {
                        if (n.nodeType === 3) direct += n.textContent || '';
                    }
                    if (direct.trim().length > 0) return false;
                    return true;
                }

                var els = document.querySelectorAll('*');
                for (var i = 0; i < els.length; i++) {
                    var el = els[i];
                    var tag = el.tagName ? el.tagName.toUpperCase() : '';
                    if (tag === 'CANVAS' || tag === 'VIDEO') continue;
                    var cs = window.getComputedStyle ? window.getComputedStyle(el) : null;
                    if (!cs) continue;
                    if (cs.position !== 'fixed' && cs.position !== 'absolute') continue;
                    if (cs.display === 'none' || cs.visibility === 'hidden' || cs.opacity === '0') continue;
                    /* Skip transparent layout wrappers (full-viewport HUD containers). */
                    if (isTransparentWrapper(el, cs)) continue;

                    var rect = el.getBoundingClientRect();
                    if (!rect || rect.width <= 0 || rect.height <= 0) continue;

                    var ovL = Math.max(rect.left, boxLeft);
                    var ovR = Math.min(rect.right, boxRight);
                    var ovT = Math.max(rect.top, boxTop);
                    var ovB = Math.min(rect.bottom, boxBot);
                    if (ovR <= ovL || ovB <= ovT) continue;

                    var c0 = Math.max(0, Math.floor(ovL / CELL));
                    var c1 = Math.min(cols - 1, Math.floor((ovR - 1) / CELL));
                    var r0 = Math.max(0, Math.floor(ovT / CELL));
                    var r1 = Math.min(rows - 1, Math.floor((ovB - 1) / CELL));
                    for (var r = r0; r <= r1; r++) {
                        var rowOff = r * cols;
                        for (var c = c0; c <= c1; c++) {
                            grid[rowOff + c] = 1;
                        }
                    }
                }

                var occupied = 0;
                for (var k = 0; k < grid.length; k++) {
                    if (!grid[k]) continue;
                    /* Only count cells whose centre falls inside the gameplay box. */
                    var cy = (Math.floor(k / cols) + 0.5) * CELL;
                    var cx = (k % cols + 0.5) * CELL;
                    if (cy >= boxTop && cy <= boxBot && cx >= boxLeft && cx <= boxRight) {
                        occupied++;
                    }
                }
                var pct = (occupied * CELL * CELL) / boxArea * 100.0;
                return Math.round(Math.min(100.0, Math.max(0.0, pct)) * 10.0) / 10.0;
            })()"""
        )
        dom_ui_occlusion_pct = float(dom_ui_occ) if dom_ui_occ is not None else 0.0

        return {
            "ok": True,
            "schema": f"{SCHEMA}.play",
            "ts_utc": _utc_now(),
            "world_id": world_id,
            "url": url,
            "ready": ready,
            "images": {
                "arrival": str(p_arrival),
                "move": str(p_move),
                "action": str(p_action),
                "orbit": str(p_orbit),
                "strip": str(p_strip),
            },
            "telemetry": {
                "console_errors": console_errors,
                "console_error_count": len(console_errors),
                "loaded_gauntlet_modules": gauntlet.get("loaded") or [],
                "blocky_asset_pct": float(craft.get("blocky_asset_pct") or 0.0),
                "sculpted_glb_asset_pct": float(craft.get("sculpted_glb_asset_pct") or 0.0),
                "ui_occlusion_pct": ui_occ,
                "dom_ui_occlusion_pct": dom_ui_occlusion_pct,
                "orange_flare_blob_pct": flare_pct,
                "horizon_relief_100": horizon_100,
                "perf": perf if isinstance(perf, dict) else {},
            },
            "wall_s": round(time.perf_counter() - t0, 2),
        }
    finally:
        _close_chrome_cdp(proc, prof_dir, cdp)


def double_blind_judge(
    live_img: Path,
    ref_img: Path,
    *,
    lane: str,
    criteria: str = "AAA lighting, horizon depth, PBR material richness, silhouette separation, zero UI clutter, zero visual artifacts",
    lora_url: str = DEFAULT_LORA_V4_URL,
    dom_ui_occlusion_pct: float | None = None,
) -> dict[str, Any]:
    """True double-blind A/B Gauntlet critic: randomized forward + reversed GPU-0 vision pass + encoder + pixel craft."""
    assert_safe_target(lora_url, "lora_v4_url")
    if not live_img.is_file():
        return {"ok": False, "error": f"live_img not found: {live_img}"}
    if not ref_img.is_file():
        return {"ok": False, "error": f"ref_img not found: {ref_img}"}
    if live_img.resolve() == ref_img.resolve():
        raise ValueError("ANTI-CHEAT: live_img and ref_img must be different files")

    t0 = time.perf_counter()
    live_rgb = np.asarray(Image.open(live_img).convert("RGB"), dtype=np.uint8)
    ref_rgb = np.asarray(Image.open(ref_img).convert("RGB"), dtype=np.uint8)

    # 1. Pixel craft & NAS visual distribution diagnostics
    parity = _compute_nas_visual_parity(live_rgb, ref_rgb)
    if dom_ui_occlusion_pct is not None:
        ui_occ = float(dom_ui_occlusion_pct)
    else:
        ui_occ = _measure_ui_occlusion_pct(live_rgb)
    flare_pct = _measure_orange_flare_blob_pct(live_rgb)
    horizon_live = _measure_horizon_relief_100(live_rgb)
    horizon_ref = _measure_horizon_relief_100(ref_rgb)
    enc_cos = _compute_multimodal_encoder_cosine(live_rgb, ref_rgb)

    # 2. Double-blind randomized GPU-0 Pixel-Native Vision A/B audit (forward + swapped)
    flip_first = secrets.choice([True, False])
    lora_online = False
    fwd_score = 0.0
    rev_score = 0.0
    fwd_win = 0.0
    rev_win = 0.0
    defects: list[str] = []
    fixes: list[str] = []

    try:
        calls = [("fwd", ref_img, live_img), ("rev", live_img, ref_img)]
        if flip_first:
            calls.reverse()
        for tag, anchor, chal in calls:
            j = _call_lora_v4_pair(anchor, chal, domain=f"gauntlet_{lane}", criteria=criteria, lora_url=lora_url)
            if j.get("ok"):
                lora_online = True
                w = str(j.get("winner") or "TIE").upper()
                sc = float(j.get("challenger_score") if j.get("challenger_score") is not None else 0.5)
                if tag == "fwd":
                    # anchor=AAA_ref (A), challenger=ours (B)
                    fwd_score = sc
                    fwd_win = 1.0 if w == "B" else (0.5 if w == "TIE" else 0.0)
                    defects.extend(str(d) for d in (j.get("challenger_defects") or []) if d)
                    fixes.extend(str(f) for f in (j.get("challenger_fixes") or []) if f)
                else:
                    # anchor=ours (A), challenger=AAA_ref (B) -> ours wins if winner == "A"
                    rev_score = max(0.0, min(1.0, 1.0 - sc))
                    rev_win = 1.0 if w == "A" else (0.5 if w == "TIE" else 0.0)
    except Exception as exc:
        defects.append(f"lora_v4_unavailable: {exc}")

    # Deterministic craft defect detection (cannot be gamed!)
    if ui_occ > 28.0:
        defects.append(f"CRITICAL UI MODAL OCCLUSION: {ui_occ:.1f}% of gameplay viewport covered by dark UI panel (must be <= 25%).")
        fixes.append("Collapse/hide large opaque HUD modals by default; keep gameplay HUD minimal and diegetic.")
    if flare_pct > 2.2:
        defects.append(f"ORANGE FLARE BLOB ARTIFACT: {flare_pct:.2f}% of viewport blown out by bright orange sprite halos (must be <= 1.5%).")
        fixes.append("Reduce additive warmGlowTex sprite scale/opacity or hide fantasy lantern glows outside fantasy biome.")
    if horizon_live < max(12.0, horizon_ref * 0.45):
        defects.append(f"FLAT BARREN HORIZON: live horizon relief {horizon_live:.1f} vs AAA ref {horizon_ref:.1f}.")
        fixes.append("Add layered distant mountain silhouettes, atmospheric fog gradients, or dense skyline towers along horizon.")

    blind_win_rate = round((fwd_win + rev_win) * 0.5, 3) if lora_online else 0.0
    blind_score_100 = round(((fwd_score + rev_score) * 0.5) * 100.0, 1) if lora_online else 0.0
    hygiene_100 = round(
        max(0.0, 100.0 - max(0.0, ui_occ - 18.0) * 1.5 - max(0.0, flare_pct - 1.0) * 12.0),
        1,
    )
    nas_parity_100 = float(parity["nas_visual_parity_100"])
    enc_100 = round(enc_cos * 100.0, 1)

    gauntlet_score_100 = round(
        max(
            0.0,
            min(
                100.0,
                blind_score_100 * 0.45
                + nas_parity_100 * 0.25
                + enc_100 * 0.15
                + hygiene_100 * 0.15,
            ),
        ),
        1,
    )

    ours_beat_aaa = bool(
        lora_online
        and blind_win_rate >= 0.75
        and ui_occ <= 25.0
        and flare_pct <= 2.0
        and gauntlet_score_100 >= 78.0
    )

    return {
        "ok": True,
        "schema": f"{SCHEMA}.blind_judge",
        "ts_utc": _utc_now(),
        "lane": lane,
        "live_img": str(live_img),
        "aaa_ref_img": str(ref_img),
        "double_blind_randomized": True,
        "lora_v4_online": lora_online,
        "ours_beat_aaa": ours_beat_aaa,
        "verdict": "AAA_BEATEN" if ours_beat_aaa else "KEEP_LOOPING",
        "gauntlet_score_100": gauntlet_score_100,
        "blind_win_rate": blind_win_rate,
        "blind_score_100": blind_score_100,
        "nas_visual_parity_100": nas_parity_100,
        "encoder_cosine_sim": enc_cos,
        "craft_hygiene_100": hygiene_100,
        "metrics": {
            "ui_occlusion_pct": ui_occ,
            "orange_flare_blob_pct": flare_pct,
            "horizon_relief_live": horizon_live,
            "horizon_relief_aaa_ref": horizon_ref,
            **parity,
        },
        "exact_defects": list(dict.fromkeys(defects))[:8],
        "required_fixes": list(dict.fromkeys(fixes))[:8],
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld 1000x Gauntlet Vision, Playtest & Double-Blind Judge CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_play = sub.add_parser("play", help="Play a 3D world in headless Chrome and capture screenshots + telemetry")
    p_play.add_argument("--world", required=True)
    p_play.add_argument("--base-url", default=DEFAULT_ROUTER_URL)
    p_play.add_argument("--out-dir", type=Path, required=True)

    p_judge = sub.add_parser("blind-judge", help="Double-blind A/B visual judge against real NAS AAA footage")
    p_judge.add_argument("--live", type=Path, required=True)
    p_judge.add_argument("--ref", type=Path, default=None)
    p_judge.add_argument("--lane", required=True)
    p_judge.add_argument("--world", default="")
    p_judge.add_argument("--criteria", default="AAA lighting, horizon depth, PBR material richness, silhouette separation, zero UI clutter, zero visual artifacts")
    p_judge.add_argument("--lora-url", default=DEFAULT_LORA_V4_URL)

    p_all = sub.add_parser("score-all", help="Play and double-blind judge all 6 worlds against NAS AAA refs")
    p_all.add_argument("--base-url", default=DEFAULT_ROUTER_URL)
    p_all.add_argument("--out-dir", type=Path, default=Path("/var/lib/axon-forge/gauntlet/live_audit"))
    p_all.add_argument("--worlds", nargs="+", default=list(ALL_WORLDS))

    args = ap.parse_args()
    if args.cmd == "play":
        res = play_and_capture_world(args.world, base_url=args.base_url, out_dir=args.out_dir)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.cmd == "blind-judge":
        ref = args.ref
        if ref is None:
            refs = resolve_aaa_refs_for_lane(args.lane, world_id=args.world or None, limit=1)
            if not refs:
                print(json.dumps({"ok": False, "error": f"No NAS AAA ref found for lane={args.lane}"}))
                return 1
            ref = refs[0]
        res = double_blind_judge(args.live, ref, lane=args.lane, criteria=args.criteria, lora_url=args.lora_url)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.cmd == "score-all":
        args.out_dir.mkdir(parents=True, exist_ok=True)
        report: dict[str, Any] = {"schema": f"{SCHEMA}.score_all", "ts_utc": _utc_now(), "worlds": {}}
        scores: list[float] = []
        for wid in args.worlds:
            lane = WORLD_TO_LANE.get(wid, "lane_01_lighting_horizons")
            play_res = play_and_capture_world(wid, base_url=args.base_url, out_dir=args.out_dir / wid)
            refs = resolve_aaa_refs_for_lane(lane, world_id=wid, limit=1)
            judge_res = (
                double_blind_judge(
                    Path(play_res["images"]["arrival"]),
                    refs[0],
                    lane=lane,
                    dom_ui_occlusion_pct=(play_res.get('telemetry') or {}).get('dom_ui_occlusion_pct'),
                )
                if refs
                else {"ok": False, "error": "no_ref"}
            )
            report["worlds"][wid] = {"play": play_res, "blind_judge": judge_res}
            if judge_res.get("ok"):
                scores.append(float(judge_res["gauntlet_score_100"]))
        report["mean_gauntlet_score_100"] = round(sum(scores) / max(1, len(scores)), 1)
        (args.out_dir / "gauntlet_score_all.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
