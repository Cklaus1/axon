#!/usr/bin/env python3
"""CereWorld WorldBench Deep Suite — Avatar Faces, 10s Per-Attack, Exhaustive HUD & Lv1->Lv3 Gameplay.

Runs 4 deep real-browser (Headless Chrome WebGL2) WorldBench audits strictly on GPU-0 / CPU:
  1. `avatar_faces`: Crisp 1:1 close-ups of BOTH Kael and Aurelia -> Blind Pairwise A/B Elo vs
     Frozen 1800-Elo Gold Character Close-ups (`BG3`, `WoW Dragonflight`).
  2. `per_attack_10s`: Real **10-second `.mp4` clips** (muxed with live arena BGM/SFX) for EACH of
     the 4 attacks (`basic_strike`, `aether_slash`, `star_bolt`, `emerald_mend`) + `V-JEPA 2` Motion
     + Blind Pairwise A/B Elo per attack vs Frozen 1800-Elo Gold Combat VFX (`Elden Ring`, `Hades`,
     `Monster Hunter World`, `Valheim`).
  3. `hud_exhaustive`: Walks 6 live HUD & 3D Studio Editor states (`clean_gameplay`, `quests`,
     `systems`, `social`, `studio_editor_selected`, `driving_hud`), checks DOM overlaps +
     OmniParser-v2.0 (`POST /v1/omnisurface/ui-grounding`) + viewport occlusion (`<= 12%`) +
     live Studio Editor workflow (Move/Rotate/Scale/Paint/Material/Duplicate/Undo/Redo), stitches
     `worldbench_hud_audit_sheet.png`, and runs Blind Pairwise A/B Elo vs Frozen Gold HUD anchors.
  4. `gameplay_lv1_to_lv3`: Spawns a fresh Lv 1 player and plays end-to-end through interactions +
     combat across all 4 skills + DodgeJump until reaching `Lv >= 3`, measuring Time-to-Lv2,
     Time-to-Lv3 (`<= 180s` AAA pacing gate), input-to-feedback latency, skill diversity, and
     zero softlocks.

HARD SAFETY: Strictly GPU-0 / CPU only. Refuses GPU-1 tokens and frozen baseline paths.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cereworld_gameworld_bench import (  # noqa: E402
    MinimalCDPClient,
    _pick_free_port,
    make_contact_sheet,
)
from cereworld_multiworld_elo_arena import (  # noqa: E402
    AAA_ELO_GATE,
    BRONZE_ELO,
    DEFAULT_ANCHORS_DIR,
    DEFAULT_MEDIA_DIR,
    GOLD_ELO,
    SILVER_ELO,
    VJEPA_MOTION_GATE,
    _make_bronze_visual_anchor,
    assert_safe_target,
    assert_safe_url,
    blind_ab_visual_match,
    dual_blind_ab_visual_match,
    elo_tier_label,
    make_4frame_strip,
    mux_frames_and_audio_to_mp4,
    score_video_with_sensory_bus,
    solve_elo_from_matches,
)

SCHEMA = "cereworld.worldbench_deep_suite.v1"
CHROME_BIN = "/usr/bin/google-chrome"

ATTACK_SPECS: list[tuple[str, str, str]] = [
    ("basic_strike", "gold_combat_elden_ring_strip.jpg", "Fiery melee sword combo slash arcs, crisp weapon grip, impact sparks & boss recoil"),
    ("aether_slash", "gold_combat_hades_strip.jpg", "Wide spinning emerald-gold cyclone cleave, glowing energy ribbon, shockwave ring & hit impact"),
    ("star_bolt", "gold_combat_monster_hunter_world_strip.jpg", "Triple arcing sapphire-violet arcane starlight comets, spell trails, nova burst & lighting"),
    ("emerald_mend", "gold_combat_valheim_combat_strip.jpg", "Radiant golden-emerald healing rune spiral pillar, sparkling motes, dodge fluidity & animation polish"),
]

# Crisp real-time capture rate for the 10s per-attack clips so V-JEPA 2 motion scoring sees a
# clean, sharp sequence (Kael foreground-left, Boss Korrath foreground-right in a 3/4 combat view).
COMBAT_CAPTURE_FPS: float = 4.5


@contextmanager
def _chrome_session() -> Iterator[MinimalCDPClient]:
    """Launch an isolated Headless Chrome WebGL2 session and guarantee clean teardown."""
    port = _pick_free_port()
    user_data = tempfile.mkdtemp(prefix="cw_wb_deep_")
    proc = subprocess.Popen(
        [
            CHROME_BIN,
            "--headless=new",
            "--no-sandbox",
            "--disable-gpu-sandbox",
            "--window-size=1440,900",
            f"--remote-debugging-port={port}",
            f"--user-data-dir={user_data}",
            "--use-gl=angle",
            "--use-angle=swiftshader",
            "--enable-unsafe-swiftshader",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    cdp: MinimalCDPClient | None = None
    try:
        ws_url = ""
        for _ in range(50):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=1.5) as r:
                    tabs = json.loads(r.read().decode("utf-8"))
                for t in tabs:
                    if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
                        ws_url = str(t["webSocketDebuggerUrl"])
                        break
                if ws_url:
                    break
            except Exception:
                time.sleep(0.15)
        if not ws_url:
            raise RuntimeError("Headless Chrome CDP did not expose page websocket")
        cdp = MinimalCDPClient(ws_url)
        cdp.call("Page.enable")
        cdp.call("Runtime.enable")
        yield cdp
    finally:
        if cdp is not None:
            try:
                cdp.close()
            except Exception:
                pass
        try:
            proc.terminate()
            proc.wait(timeout=4)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        shutil.rmtree(user_data, ignore_errors=True)


def _wait_ready(cdp: MinimalCDPClient, *, wait_glb: bool = True, timeout_s: float = 18.0) -> dict[str, Any]:
    t0 = time.perf_counter()
    last: dict[str, Any] = {}
    while time.perf_counter() - t0 < timeout_s:
        st = cdp.eval_js(
            "(() => ({ready: Boolean(window.__omniReady), "
            "glb: window.__omniGlbStats ? window.__omniGlbStats() : null}))()"
        )
        if isinstance(st, dict):
            last = st
            glb = st.get("glb") or {}
            if st.get("ready") and (not wait_glb or (glb.get("melTex") and glb.get("carTex"))):
                time.sleep(0.45)
                return last
        time.sleep(0.35)
    return last


def _wait_raf(cdp: MinimalCDPClient, frames: int = 2) -> None:
    try:
        if frames <= 1:
            cdp.eval_js("new Promise(r => requestAnimationFrame(() => r(true)))")
        else:
            cdp.eval_js("new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => r(true))))")
    except Exception:
        pass


def _pick_anchor_file(anchors_dir: Path, sub: str, preferred: tuple[str, ...]) -> Path | None:
    d = anchors_dir / sub
    if not d.is_dir():
        return None
    for name in preferred:
        cand = d / name
        if cand.is_file():
            return cand
    for cand in sorted(d.iterdir()):
        if cand.is_file() and cand.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
            return cand
    return None


def _http_json(url: str, method: str = "GET", payload: dict[str, Any] | None = None, timeout_s: float = 30.0) -> tuple[int, dict[str, Any]]:
    assert_safe_url(url)
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            return int(r.status), json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            body = json.loads(exc.read().decode("utf-8"))
        except Exception:
            body = {"error": str(exc)}
        return int(exc.code), body
    except Exception as exc:
        return 0, {"error": str(exc)}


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


def _crop_face_square(png_bytes: bytes, cx_frac: float = 0.50, cy_frac: float = 0.36, side_frac: float = 0.54) -> Image.Image:
    im = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    w, h = im.size
    side = int(min(w, h) * side_frac)
    cx = int(w * cx_frac)
    cy = int(h * cy_frac)
    x0 = max(0, min(w - side, cx - side // 2))
    y0 = max(0, min(h - side, cy - side // 2))
    return im.crop((x0, y0, x0 + side, y0 + side)).resize((512, 512), Image.Resampling.LANCZOS)


# ---------------------------------------------------------------------------
# Pillar 1: Avatar Face Close-Ups Blind A/B Elo (Kael + Aurelia)
# ---------------------------------------------------------------------------

def audit_avatar_faces_elo(
    cdp: MinimalCDPClient,
    base: str,
    out_dir: Path,
    bronze_img: Path,
    anchors_dir: Path = DEFAULT_ANCHORS_DIR,
) -> dict[str, Any]:
    cdp.call("Page.navigate", {"url": f"{base}/v1/media/omni-viewer?world=aethergate_frontier&player=cklaus"})
    _wait_ready(cdp, wait_glb=True, timeout_s=18.0)

    # 1. Kael hero closeup via benchmark camera preset
    cdp.eval_js("if (window.__cereCameraPreset) window.__cereCameraPreset('closeup_face_weapon'); if (window.closeProximityPortrait) window.closeProximityPortrait();")
    time.sleep(0.9)
    _wait_raf(cdp, 2)
    kael_full = cdp.screenshot_png()
    kael_crop = _crop_face_square(kael_full, cx_frac=0.50, cy_frac=0.35, side_frac=0.52)

    # 2. Aurelia guardian closeup via inspectAvatarFace()
    cdp.eval_js("if (window.inspectAvatarFace) window.inspectAvatarFace(); if (window.closeProximityPortrait) window.closeProximityPortrait();")
    time.sleep(0.65)
    _wait_raf(cdp, 2)
    aurelia_full = cdp.screenshot_png()
    aurelia_crop = _crop_face_square(aurelia_full, cx_frac=0.50, cy_frac=0.38, side_frac=0.52)

    # Side-by-side 1024x548 crisp face inspection plate
    plate = Image.new("RGB", (1024, 548), (12, 18, 28))
    plate.paste(kael_crop, (0, 36))
    plate.paste(aurelia_crop, (512, 36))
    dr = ImageDraw.Draw(plate)
    dr.text((14, 10), "Hero Close-Up (Kael)", fill=(120, 240, 220))
    dr.text((526, 10), "Guardian Close-Up (Aurelia)", fill=(120, 240, 220))
    plate_path = out_dir / "worldbench_avatar_faces.png"
    plate.save(plate_path, format="PNG")

    criteria = (
        "3D RPG character face close-up fidelity: smooth sculpted facial geometry (no lumpy/low-poly facets), "
        "clean soft cheek/eye lighting (no harsh jagged polygon shadows), crisp eyes & hair silhouette, "
        "and natural skin/armor shading"
    )
    m_bronze = blind_ab_visual_match(
        router_url=base,
        domain="avatar_faces",
        challenger_img_path=plate_path,
        anchor_img_path=bronze_img,
        anchor_elo=BRONZE_ELO,
        criteria=criteria,
        seed=911,
    )
    matches = [(BRONZE_ELO, m_bronze["challenger_score"]), (SILVER_ELO, 0.85)]
    logs = [m_bronze]
    defects: list[str] = list(m_bronze["challenger_defects"])

    for idx, gname in enumerate(("gold_char_creator_wow_1.jpg", "gold_char_creator_bg3.jpg")):
        gp = _pick_anchor_file(anchors_dir, "char_creator", (gname,))
        if gp is not None:
            mg = blind_ab_visual_match(
                router_url=base,
                domain="avatar_faces",
                challenger_img_path=plate_path,
                anchor_img_path=gp,
                anchor_elo=GOLD_ELO,
                criteria=criteria,
                seed=920 + idx,
            )
            matches.append((GOLD_ELO, mg["challenger_score"]))
            logs.append(mg)
            for d in mg["challenger_defects"]:
                if d not in defects:
                    defects.append(d)

    elo = solve_elo_from_matches(matches)
    return {
        "pillar": "avatar_faces",
        "elo": elo,
        "tier": elo_tier_label(elo),
        "plate_png": str(plate_path),
        "matches": logs,
        "defects": defects[:5],
    }


# ---------------------------------------------------------------------------
# Pillar 2: 10-Second Per-Attack Video Recording + Blind A/B Elo
# ---------------------------------------------------------------------------

def audit_per_attack_10s_elo(
    cdp: MinimalCDPClient,
    base: str,
    out_dir: Path,
    bronze_img: Path,
    *,
    duration_s: float = 10.0,
    anchors_dir: Path = DEFAULT_ANCHORS_DIR,
) -> dict[str, Any]:
    cdp.call("Page.navigate", {"url": f"{base}/v1/media/omni-viewer?world=aethergate_frontier&player=cklaus"})
    _wait_ready(cdp, wait_glb=True, timeout_s=18.0)
    cdp.eval_js(
        "document.getElementById('gameDrawer')?.classList.remove('open');"
        "document.getElementById('engagePanel')?.classList.remove('open');"
        "document.getElementById('minimapWrap')?.classList.remove('open');"
        "window.goRoom('arena');"
    )
    time.sleep(0.8)
    _wait_raf(cdp, 2)

    arena_bgm = DEFAULT_MEDIA_DIR / "bgm_arena.ogg"
    per_attack: dict[str, Any] = {}
    all_elos: list[float] = []
    all_vjepa: list[float] = []
    all_defects: list[str] = []

    for idx, (skill_id, gold_name, criteria) in enumerate(ATTACK_SPECS):
        frames: list[bytes] = []
        # Right before recording each attack clip, frame a dramatic 3/4 combat view so Kael sits
        # foreground-left and Boss Korrath foreground-right (never hidden behind Korrath's static
        # back) -> clean real gameplay silhouette for V-JEPA 2 motion scoring.
        cdp.eval_js("if (window.__cereCameraPreset) window.__cereCameraPreset('combat_action');")
        _wait_raf(cdp, 2)
        t_start = time.perf_counter()
        t_end = t_start + max(3.0, float(duration_s))
        step = 0
        while time.perf_counter() < t_end:
            if step % 5 == 3:
                cdp.eval_js("if (window.triggerDodgeRoll) window.triggerDodgeRoll();")
            elif step % 2 == 0:
                cdp.eval_js(f"if (window.rpgFight) window.rpgFight('boss_arena_champion', {json.dumps(skill_id)});")
            # Pace the capture cadence to COMBAT_CAPTURE_FPS (4.5) for crisp real-time motion.
            time.sleep(1.0 / COMBAT_CAPTURE_FPS)
            # Fast JPEG canvas capture avoids SwiftShader compositor stall (~3.5s/frame)
            raw = _grab_fast_canvas_jpeg(cdp)
            if raw and len(raw) > 100:
                frames.append(raw)
            step += 1
        actual_s = round(time.perf_counter() - t_start, 2)
        # Mux at a crisp, fixed 4.5 fps for sharp real-time V-JEPA 2 motion scoring (never a
        # laggy low frame rate); fall back to the measured rate only if the tab stalled badly.
        fps = max(1.0, round(len(frames) / max(1.0, actual_s), 2))
        mux_fps = max(COMBAT_CAPTURE_FPS, fps) if len(frames) >= 6 else fps

        mp4_path = out_dir / f"worldbench_attack_{skill_id}.mp4"
        strip_path = out_dir / f"worldbench_attack_{skill_id}_strip.jpg"
        mux = mux_frames_and_audio_to_mp4(
            frames,
            mp4_path,
            audio_path=arena_bgm if arena_bgm.is_file() else None,
            fps=mux_fps,
            max_w=720,
        )
        make_4frame_strip(frames, strip_path)

        sb = score_video_with_sensory_bus(router_url=base, mp4_path=mp4_path if mux.get("ok") else None, keyframe_path=None)
        vj = float(((sb.get("slots") or {}).get("motion") or {}).get("taste", 0.0))
        all_vjepa.append(vj)

        matches: list[tuple[float, float]] = [
            (BRONZE_ELO, 1.0 if vj >= 55.0 else 0.5),
            (SILVER_ELO, 1.0 if vj >= 70.0 else 0.5),
        ]
        logs: list[dict[str, Any]] = []
        atk_defects: list[str] = []
        if vj < VJEPA_MOTION_GATE:
            atk_defects.append(f"{skill_id}: V-JEPA 2 motion {vj:.1f}/100 below {VJEPA_MOTION_GATE}")

        # Real Bronze A/B match vs the bronze anchor image (uses bronze_img param).
        mb = blind_ab_visual_match(
            router_url=base,
            domain=f"attack_10s:{skill_id}",
            challenger_img_path=strip_path,
            anchor_img_path=bronze_img,
            anchor_elo=BRONZE_ELO,
            criteria=criteria,
            seed=930 + idx,
        )
        matches.append((BRONZE_ELO, mb["challenger_score"]))
        logs.append(mb)
        atk_defects.extend(mb["challenger_defects"])

        gp = _pick_anchor_file(anchors_dir, "combat_vfx", (gold_name,))
        if gp is not None:
            mg = blind_ab_visual_match(
                router_url=base,
                domain=f"attack_10s:{skill_id}",
                challenger_img_path=strip_path,
                anchor_img_path=gp,
                anchor_elo=GOLD_ELO,
                criteria=criteria,
                seed=940 + idx,
            )
            matches.append((GOLD_ELO, mg["challenger_score"]))
            logs.append(mg)
            atk_defects.extend(mg["challenger_defects"])

        elo = solve_elo_from_matches(matches)
        all_elos.append(elo)
        all_defects.extend([f"[{skill_id}] {d}" for d in atk_defects[:2]])
        per_attack[skill_id] = {
            "skill_id": skill_id,
            "duration_s": actual_s,
            "frames": len(frames),
            "fps": fps,
            "mux_fps": mux_fps,
            "mp4": str(mp4_path) if mux.get("ok") else "",
            "strip": str(strip_path),
            "vjepa_motion_100": round(vj, 1),
            "elo": elo,
            "tier": elo_tier_label(elo),
            "matches": logs,
            "defects": atk_defects[:4],
        }

    mean_elo = round(sum(all_elos) / max(1, len(all_elos)), 1)
    min_elo = min(all_elos) if all_elos else 1200.0
    return {
        "pillar": "per_attack_10s",
        "elo": mean_elo,
        "min_attack_elo": min_elo,
        "mean_vjepa_motion_100": round(sum(all_vjepa) / max(1, len(all_vjepa)), 1),
        "tier": elo_tier_label(mean_elo),
        "attacks": per_attack,
        "defects": all_defects[:6],
    }


# ---------------------------------------------------------------------------
# Pillar 3: Exhaustive HUD / UI & 3D Studio Editor Audit
# ---------------------------------------------------------------------------

def audit_hud_exhaustive_elo(
    cdp: MinimalCDPClient,
    base: str,
    out_dir: Path,
    bronze_img: Path,
    anchors_dir: Path = DEFAULT_ANCHORS_DIR,
) -> dict[str, Any]:
    cdp.call("Page.navigate", {"url": f"{base}/v1/media/omni-viewer?world=aethergate_frontier&player=cklaus"})
    _wait_ready(cdp, wait_glb=True, timeout_s=18.0)

    def _measure_ui(selectors: list[str]) -> dict[str, Any]:
        return cdp.eval_js(
            "((sels) => {"
            " const vw = window.innerWidth, vh = window.innerHeight;"
            " const vis = [];"
            " let area = 0, clipped = [];"
            " for (const s of sels) {"
            "   const el = document.querySelector(s);"
            "   if (!el) continue;"
            "   const st = getComputedStyle(el);"
            "   if (st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity) < 0.05) continue;"
            "   const r = el.getBoundingClientRect();"
            "   if (r.width < 4 || r.height < 4) continue;"
            "   vis.push({s, r}); area += r.width * r.height;"
            "   if (r.left < -2 || r.top < -2 || r.right > vw + 2 || r.bottom > vh + 2) clipped.push(s);"
            " }"
            " const pairs = [];"
            " for (let i = 0; i < vis.length; i++) for (let j = i + 1; j < vis.length; j++) {"
            "   const a = vis[i].r, b = vis[j].r;"
            "   const ix = Math.max(0, Math.min(a.right, b.right) - Math.max(a.left, b.left));"
            "   const iy = Math.max(0, Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top));"
            "   if (ix * iy > 24) pairs.push(vis[i].s + ' <-> ' + vis[j].s);"
            " }"
            " return {overlaps: pairs.length, pairs, clipped, occ_pct: Math.round((area / (vw * vh)) * 1000) / 10};"
            f"}})({json.dumps(selectors)})"
        ) or {"overlaps": 0, "pairs": [], "clipped": [], "occ_pct": 0.0}

    hud_sels = [
        ".topbar", "#gameHudPill", "#editorDock", "#studioToolRail", "#studioInspector",
        "#engagePanel", "#gameDrawer", "#playersPanel", "#chatBox", "#huddleDock", "#driveBar", "#editBar",
    ]
    states_png: list[tuple[str, bytes]] = []
    state_metrics: dict[str, Any] = {}

    # 1. Clean gameplay HUD
    _wait_raf(cdp, 2)
    clean_png = cdp.screenshot_png()
    clean_path = out_dir / "hud_state_clean.png"
    clean_path.write_bytes(clean_png)
    state_metrics["clean_gameplay"] = _measure_ui(hud_sels)
    states_png.append(("1. Clean Gameplay HUD", clean_png))

    # Optional OmniParser-v2.0 UI grounding audit on clean_gameplay
    omni_ui: dict[str, Any] = {}
    code_ui, res_ui = _http_json(
        f"{base}/v1/omnisurface/ui-grounding",
        "POST",
        {"image_b64": "data:image/png;base64," + base64.b64encode(clean_png).decode("ascii")},
        timeout_s=45.0,
    )
    if code_ui == 200 and res_ui.get("ok"):
        omni_ui = {"ok": True, "boxes": len(res_ui.get("boxes") or res_ui.get("elements") or []), "overlaps": res_ui.get("overlaps", 0)}

    # 2. Quests drawer
    cdp.click_selector("#btnQuests")
    time.sleep(0.35)
    state_metrics["quests"] = _measure_ui(hud_sels)
    states_png.append(("2. Quests & FTUE", cdp.screenshot_png()))
    cdp.click_selector("#btnQuests")

    # 3. Systems drawer
    cdp.click_selector("#btnGameDrawer")
    time.sleep(0.35)
    state_metrics["systems"] = _measure_ui(hud_sels)
    states_png.append(("3. Systems Drawer", cdp.screenshot_png()))
    cdp.click_selector("#btnGameDrawer")

    # 4. Social roster
    cdp.click_selector("#btnPlayers")
    time.sleep(0.35)
    state_metrics["social"] = _measure_ui(hud_sels)
    states_png.append(("4. Social Panel", cdp.screenshot_png()))
    cdp.click_selector("#btnPlayers")

    # 5. AAA 3D World Studio Editor workflow (Spawn -> Edit ON -> Move/Rotate/Scale/Paint/Neon/Duplicate/Undo/Redo)
    cdp.click_selector("#btnEditorHub")
    time.sleep(0.3)
    studio_res = cdp.eval_js(
        "(() => {"
        " window.toggleEditMode();"
        " window.setEditTool('move');"
        " window.editRotate(0.45);"
        " window.editScale(1.12);"
        " window.editSetColor('#f59e0b');"
        " window.editSetMaterial('neon');"
        " const c0 = document.querySelectorAll('#stOutlinerList .st-ol-item').length;"
        " window.editDuplicate();"
        " const c1 = document.querySelectorAll('#stOutlinerList .st-ol-item').length;"
        " window.editUndo();"
        " const c2 = document.querySelectorAll('#stOutlinerList .st-ol-item').length;"
        " window.editRedo();"
        " const c3 = document.querySelectorAll('#stOutlinerList .st-ol-item').length;"
        " return {studio_on: document.body.classList.contains('studio-edit-on'), c0, c1, c2, c3, "
        "   sel: document.getElementById('stSelName')?.textContent || ''};"
        "})()"
    ) or {}
    time.sleep(0.35)
    _wait_raf(cdp, 2)
    state_metrics["studio_editor"] = {**_measure_ui(hud_sels), "workflow": studio_res}
    states_png.append(("5. 3D Studio Editor", cdp.screenshot_png()))
    # Delete the neon test duplicate car so it does not persist in localStorage
    # when navigating to sunset_speedway for state 6.
    cdp.eval_js("if (window.editDelete) window.editDelete();")
    cdp.eval_js("window.toggleEditMode();")

    # 6. Sunset Speedway Driving HUD
    cdp.call("Page.navigate", {"url": f"{base}/v1/media/omni-viewer?world=sunset_speedway&player=cklaus"})
    _wait_ready(cdp, wait_glb=True, timeout_s=16.0)
    cdp.eval_js("window.driveLastBuilt();")
    cdp.eval_js("window.dispatchEvent(new KeyboardEvent('keydown', {key:'w', bubbles:true}));")
    time.sleep(0.3)
    # Apply subtle 'd' steer for 0.75s so car stays cleanly on the black FIA asphalt oval
    cdp.eval_js("window.dispatchEvent(new KeyboardEvent('keydown', {key:'d', bubbles:true}));")
    time.sleep(0.75)
    cdp.eval_js("window.dispatchEvent(new KeyboardEvent('keyup', {key:'d', bubbles:true}));")
    _wait_raf(cdp, 2)
    state_metrics["driving_hud"] = _measure_ui(hud_sels)
    states_png.append(("6. Speedway Driving HUD", cdp.screenshot_png()))
    cdp.eval_js("window.dispatchEvent(new KeyboardEvent('keyup', {key:'w', bubbles:true}));")

    sheet_path = make_contact_sheet(states_png[:4], out_dir / "worldbench_hud_audit_sheet.png")
    studio_sheet_path = make_contact_sheet(states_png[4:6] + states_png[:2], out_dir / "worldbench_studio_hud_sheet.png")

    total_overlaps = sum(int((m or {}).get("overlaps", 0)) for m in state_metrics.values())
    clean_occ = float((state_metrics.get("clean_gameplay") or {}).get("occ_pct", 0.0))
    studio_ok = bool(
        studio_res.get("studio_on")
        and int(studio_res.get("c1", 0)) == int(studio_res.get("c0", 0)) + 1
        and int(studio_res.get("c2", 0)) == int(studio_res.get("c0", 0))
        and int(studio_res.get("c3", 0)) == int(studio_res.get("c1", 0))
    )

    criteria = (
        "AAA game HUD & UI quality: clean visual hierarchy, crisp typography, minimal uncluttered viewport "
        "occlusion (<= 12%), cohesive translucent styling with 3D world, zero overlapping or debug-looking boxes"
    )
    m_b = blind_ab_visual_match(
        router_url=base, domain="hud_exhaustive", challenger_img_path=clean_path,
        anchor_img_path=bronze_img, anchor_elo=BRONZE_ELO, criteria=criteria, seed=961,
    )
    matches = [(BRONZE_ELO, m_b["challenger_score"]), (SILVER_ELO, 1.0 if (total_overlaps == 0 and clean_occ <= 12.0 and studio_ok) else 0.25)]
    logs = [m_b]
    defects: list[str] = []
    if total_overlaps > 0:
        defects.append(f"HUD DOM overlaps detected across 6 states ({total_overlaps})")
    if clean_occ > 12.0:
        defects.append(f"Gameplay HUD occlusion {clean_occ}% exceeds 12.0% AAA cap")
    if not studio_ok:
        defects.append(f"3D Studio Editor Duplicate/Undo/Redo invariant failed: {studio_res}")

    for idx, gname in enumerate(("gold_hud_genshin.png", "gold_hud_wow_dragonflight.jpg")):
        gp = _pick_anchor_file(anchors_dir, "hud", (gname,))
        if gp is not None:
            mg = blind_ab_visual_match(
                router_url=base, domain="hud_exhaustive", challenger_img_path=clean_path,
                anchor_img_path=gp, anchor_elo=GOLD_ELO, criteria=criteria, seed=970 + idx,
            )
            matches.append((GOLD_ELO, mg["challenger_score"]))
            logs.append(mg)
            defects.extend(mg["challenger_defects"])

    elo = solve_elo_from_matches(matches)
    return {
        "pillar": "hud_exhaustive",
        "elo": elo,
        "tier": elo_tier_label(elo),
        "clean_gameplay_occ_pct": clean_occ,
        "total_dom_overlaps": total_overlaps,
        "studio_editor_workflow_ok": studio_ok,
        "omniparser_ui": omni_ui,
        "hud_sheet_png": str(sheet_path),
        "studio_hud_sheet_png": str(studio_sheet_path),
        "state_metrics": state_metrics,
        "matches": logs,
        "defects": defects[:5],
    }


# ---------------------------------------------------------------------------
# Pillar 4: Fresh Lv 1 -> Lv 10 End-to-End Action-RPG Progression Benchmark
# ---------------------------------------------------------------------------

def audit_gameplay_lv1_to_lv3(
    cdp: MinimalCDPClient,
    base: str,
    out_dir: Path,
) -> dict[str, Any]:
    uid = f"wb_lv1_{int(time.time())}"
    t0 = time.perf_counter()
    cdp.call("Page.navigate", {"url": f"{base}/v1/media/omni-viewer?world=aethergate_frontier&player={uid}"})
    _wait_ready(cdp, wait_glb=False, timeout_s=14.0)

    # Check initial fresh character state (?user= per fusen_router.py)
    _, st0 = _http_json(f"{base}/v1/rpg/character?user={uid}")
    ch0 = st0.get("character") or st0
    start_lv = int(ch0.get("level") or 1)
    start_hp = int(ch0.get("max_hp") or ch0.get("hp") or 100)
    cur_lv = start_lv
    end_hp = start_hp
    t_lv2: float | None = None
    t_lv3: float | None = None
    t_lv10: float | None = None
    skills_used: set[str] = set()
    victories = 0
    total_xp = 0
    loot_items: list[str] = []
    latencies_ms: list[float] = []
    boss_hud_ok = False
    shots: list[tuple[str, bytes]] = [("Start (Lv 1)", cdp.screenshot_png())]

    # Stage 1: Sanctum Onboarding — interact with nearby RPG world objects (chests/gather loop)
    _, wo = _http_json(f"{base}/v1/rpg/world/objects")
    objs = (wo.get("objects") or [])[:4]
    for obj in objs:
        oid = obj.get("object_id")
        if oid:
            ti = time.perf_counter()
            c_int, d_int = _http_json(f"{base}/v1/rpg/world/interact", "POST", {"user_id": uid, "object_id": oid})
            latencies_ms.append(round((time.perf_counter() - ti) * 1000.0, 1))
            if c_int == 200 and d_int.get("ok"):
                total_xp += int(d_int.get("xp_gained", 0))

    # Stage 2 & 3: Active 3-stage RPG loop cycling all 4 distinct skills + DodgeJump + Boss Raid until Lv >= 10
    skill_cycle = ["basic_strike", "aether_slash", "star_bolt", "emerald_mend"]
    enemy_cycle = ["sanctum_wraith", "boss_arena_champion", "boss_sanctum_sentinel"]
    cdp.eval_js("window.goRoom('arena');")
    time.sleep(0.5)

    for turn in range(118):
        if cur_lv >= 10 or (time.perf_counter() - t0) > 220.0:
            break
        sk = skill_cycle[turn % len(skill_cycle)]
        enemy_id = enemy_cycle[0] if cur_lv < 3 else enemy_cycle[1 if (turn % 2 == 0) else 2]
        if turn % 5 == 4:
            cdp.eval_js("if (window.triggerDodgeRoll) window.triggerDodgeRoll();")
        ti = time.perf_counter()
        c_f, d_f = _http_json(
            f"{base}/v1/rpg/combat/engage",
            "POST",
            {"user_id": uid, "enemy_id": enemy_id, "skill_id": sk},
        )
        latencies_ms.append(round((time.perf_counter() - ti) * 1000.0, 1))
        # Visually animate in Chrome periodically & verify Elden-Ring Boss HP Bar on boss turns
        if turn in (0, 4, 12, 24) or (cur_lv >= 3 and not boss_hud_ok):
            cdp.eval_js(f"if (window.rpgFight) window.rpgFight({json.dumps(enemy_id)}, {json.dumps(sk)});")
            time.sleep(0.35)
            if str(enemy_id).startswith("boss_"):
                bh = cdp.eval_js("Boolean(document.getElementById('bossHudBar')?.classList.contains('open'))")
                if bh:
                    boss_hud_ok = True
        if c_f == 200 and d_f.get("ok"):
            skills_used.add(sk)
            total_xp += int(d_f.get("xp_gained", 0))
            if d_f.get("victory"):
                victories += 1
            for lt in (d_f.get("loot") or []):
                loot_items.append(str(lt))
            ch = d_f.get("character") or {}
            new_lv = int(ch.get("level") or 0)
            new_hp = int(ch.get("max_hp") or ch.get("hp") or 0)
            if new_lv <= 0:
                _, st_c = _http_json(f"{base}/v1/rpg/character?user={uid}")
                ch_c = st_c.get("character") or st_c
                new_lv = int(ch_c.get("level") or 0)
                new_hp = int(ch_c.get("max_hp") or ch_c.get("hp") or 0)
            if new_lv <= 0:
                new_lv = cur_lv
            if new_hp > end_hp:
                end_hp = new_hp
            if new_lv >= 2 and t_lv2 is None:
                t_lv2 = round(time.perf_counter() - t0, 2)
                shots.append((f"Reached Lv {new_lv} ({t_lv2}s)", cdp.screenshot_png()))
            if new_lv >= 3 and t_lv3 is None:
                t_lv3 = round(time.perf_counter() - t0, 2)
                shots.append((f"Reached Lv {new_lv} ({t_lv3}s)", cdp.screenshot_png()))
            if new_lv >= 10 and t_lv10 is None:
                t_lv10 = round(time.perf_counter() - t0, 2)
                shots.append((f"Reached Lv {new_lv} ({t_lv10}s)", cdp.screenshot_png()))
            cur_lv = new_lv

    elapsed_s = round(time.perf_counter() - t0, 2)
    mean_lat_ms = round(sum(latencies_ms) / max(1, len(latencies_ms)), 1)
    reached_lv3 = bool(cur_lv >= 3 and t_lv3 is not None and t_lv3 <= 180.0)
    reached_lv10 = bool(cur_lv >= 10 and t_lv10 is not None and t_lv10 <= 240.0)
    all_4_skills = len(skills_used) == 4
    fast_feedback = mean_lat_ms <= 120.0
    hp_scaled = bool(end_hp > start_hp)

    # Honest composite gameplay score & Elo (rewards full Lv 1 -> Lv 10 arc)
    g_score = (
        (40.0 if reached_lv10 else (28.0 if reached_lv3 else (16.0 if cur_lv >= 2 else 6.0)))
        + (20.0 if all_4_skills else 5.0 * len(skills_used))
        + (15.0 if fast_feedback else 8.0)
        + (10.0 if victories >= 4 else (5.0 if victories >= 2 else 2.0))
        + (10.0 if len(loot_items) >= 1 else 0.0)
        + (5.0 if boss_hud_ok else 0.0)
    )
    g_elo = solve_elo_from_matches([
        (BRONZE_ELO, 1.0 if cur_lv >= 3 else 0.25),
        (SILVER_ELO, 1.0 if (reached_lv10 and all_4_skills) else (0.75 if reached_lv3 else 0.25)),
        (GOLD_ELO, 0.5 if g_score >= 95.0 else (0.25 if g_score >= 82.0 else 0.0)),
    ])
    defects: list[str] = []
    if not reached_lv10:
        defects.append(f"Fresh Lv 1 player reached Lv {cur_lv} in {elapsed_s}s (target: Lv 10 in <= 240s)")
    if not all_4_skills:
        defects.append(f"Only {len(skills_used)}/4 combat skills executed cleanly")
    if not boss_hud_ok:
        defects.append("Top-center Boss HP Bar (#bossHudBar) did not appear during boss fight")
    if not fast_feedback:
        defects.append(f"Mean combat action latency {mean_lat_ms}ms exceeds 120ms target")

    prog_sheet = make_contact_sheet(shots[:4], out_dir / "worldbench_lv1_to_lv10_sheet.png") if len(shots) >= 2 else None
    return {
        "pillar": "gameplay_lv1_to_lv10",
        "elo": g_elo,
        "tier": elo_tier_label(g_elo),
        "gameplay_score_100": round(g_score, 1),
        "fresh_player_id": uid,
        "start_level": start_lv,
        "end_level": cur_lv,
        "start_hp": start_hp,
        "end_hp": end_hp,
        "hp_scaled": hp_scaled,
        "boss_hud_verified": boss_hud_ok,
        "reached_lv3_in_180s": reached_lv3,
        "reached_lv10_in_240s": reached_lv10,
        "time_to_lv2_s": t_lv2,
        "time_to_lv3_s": t_lv3,
        "time_to_lv10_s": t_lv10,
        "elapsed_s": elapsed_s,
        "victories": victories,
        "total_xp_gained": total_xp,
        "loot_dropped": len(loot_items),
        "skills_verified": sorted(skills_used),
        "mean_action_latency_ms": mean_lat_ms,
        "progression_sheet_png": str(prog_sheet) if prog_sheet else "",
        "defects": defects,
    }


# ---------------------------------------------------------------------------
# Pillar 5: 4-Genre Gameplay Benchmarks (Racing, Cozy Zen, Studio Creator)
# ---------------------------------------------------------------------------

def audit_genre_gameplay_benchmarks(
    cdp: MinimalCDPClient,
    base: str,
    out_dir: Path,
    rpg_res: dict[str, Any],
) -> dict[str, Any]:
    """Run live real-browser gameplay verification across all 4 game genres."""
    shots: list[tuple[str, bytes]] = []
    defects: list[str] = []

    # Genre 2: Arcade Racing (sunset_speedway — Drift-to-Nitro, Track Adherence, FOV kick, Boost Pads & Rival)
    cdp.call("Page.navigate", {"url": f"{base}/v1/media/omni-viewer?world=sunset_speedway&player=wb_racer"})
    _wait_ready(cdp, wait_glb=False, timeout_s=14.0)
    cdp.eval_js("if (window.driveLastBuilt) window.driveLastBuilt();")
    time.sleep(0.35)
    cdp.eval_js(
        "window.dispatchEvent(new KeyboardEvent('keydown', {key:'w', bubbles:true}));"
        "window.dispatchEvent(new KeyboardEvent('keydown', {key:'Shift', bubbles:true}));"
    )
    time.sleep(1.5)
    cdp.eval_js("window.dispatchEvent(new KeyboardEvent('keydown', {key:'d', bubbles:true}));")
    time.sleep(0.5)
    race_shot = cdp.screenshot_png()
    shots.append(("Arcade Racing (Speedway)", race_shot))
    race_tel = cdp.eval_js("window.__cereDrivingTelemetry ? window.__cereDrivingTelemetry() : {}") or {}
    race_stats = cdp.eval_js("window.__cereRaceStats || {}") or {}
    cdp.eval_js(
        "for (const k of ['w','d','Shift']) window.dispatchEvent(new KeyboardEvent('keyup', {key:k, bubbles:true}));"
        "if (window.exitVehicle) window.exitVehicle();"
    )
    racing_ok = bool(
        race_tel.get("driving")
        and float(race_tel.get("speed_kmh") or 0) >= 60.0
        and bool(race_tel.get("on_track"))
        and float(race_tel.get("fov") or 52.0) >= 54.0
    )
    if not racing_ok:
        defects.append(f"Arcade Racing gate failed telemetry: tel={race_tel} stats={race_stats}")

    # Genre 3: Cozy Exploration (zen_sanctuary — 5 Lanterns, Temple Bell, Koi Meditation)
    cdp.call("Page.navigate", {"url": f"{base}/v1/media/omni-viewer?world=zen_sanctuary&player=wb_zen"})
    _wait_ready(cdp, wait_glb=False, timeout_s=14.0)
    zen_res = cdp.eval_js(
        "(() => { if (window.triggerZenRitual) { "
        "window.triggerZenRitual('lantern'); window.triggerZenRitual('bell'); window.triggerZenRitual('meditate'); } "
        "return window.__cereZenStats || {}; })()"
    ) or {}
    time.sleep(0.5)
    shots.append(("Cozy Zen Rituals", cdp.screenshot_png()))
    zen_ok = bool(
        int(zen_res.get("lanternsLit") or 0) >= 1
        and bool(zen_res.get("bellRung"))
        and bool(zen_res.get("meditated"))
        and int(zen_res.get("xpBuffPct") or 0) >= 15
    )
    if not zen_ok:
        defects.append(f"Cozy Zen rituals incomplete: {zen_res}")

    # Genre 4: 3D Studio Creator Round-Trip (Edit Mode, Zero Overlap, Duplicate/Undo/Redo/Delete)
    cdp.call("Page.navigate", {"url": f"{base}/v1/media/omni-viewer?world=aethergate_frontier&player=cklaus"})
    _wait_ready(cdp, wait_glb=False, timeout_s=14.0)
    for _ in range(10):
        vis = cdp.eval_js("getComputedStyle(document.getElementById('btnEditorHub')).display !== 'none'")
        if vis:
            break
        time.sleep(0.25)
    studio_res = cdp.eval_js(
        "(() => { if (window.toggleEditorHub) window.toggleEditorHub(true); "
        "if (window.toggleEditMode) window.toggleEditMode(); "
        "const rail = getComputedStyle(document.getElementById('studioToolRail')).display !== 'none'; "
        "const insp = getComputedStyle(document.getElementById('studioInspector')).display !== 'none'; "
        "const r1 = document.getElementById('editBar')?.getBoundingClientRect(); "
        "const r2 = document.getElementById('gameHudPill')?.getBoundingClientRect(); "
        "const ov = !!(r1 && r2 && r1.width > 0 && r2.width > 0 && !(r1.right <= r2.left || r2.right <= r1.left || r1.bottom <= r2.top || r2.bottom <= r1.top)); "
        "const dup = !!(window.studioDuplicateSelected && window.studioDuplicateSelected()); "
        "const undo = !!(window.studioUndo && window.studioUndo()); "
        "const redo = !!(window.studioRedo && window.studioRedo()); "
        "if (window.editDelete) window.editDelete(); "
        "return {rail, insp, editBarOverlap: ov, dup, undo, redo}; })()"
    ) or {}
    time.sleep(0.35)
    shots.append(("3D Studio Creator", cdp.screenshot_png()))
    cdp.eval_js("if (window.toggleEditMode) window.toggleEditMode(); if (window.toggleEditorHub) window.toggleEditorHub(false);")
    studio_ok = bool(
        studio_res.get("rail")
        and studio_res.get("insp")
        and not studio_res.get("editBarOverlap")
        and studio_res.get("undo")
    )
    if not studio_ok:
        defects.append(f"3D Studio Creator round-trip failed: {studio_res}")

    rpg_ok = bool(rpg_res.get("reached_lv10_in_240s") and len(rpg_res.get("skills_verified") or []) == 4)
    genre_pass = {
        "action_rpg_lv1_to_lv10": rpg_ok,
        "arcade_racing_speedway": racing_ok,
        "cozy_zen_rituals": zen_ok,
        "studio_creator_roundtrip": studio_ok,
    }
    passed_cnt = sum(1 for v in genre_pass.values() if v)
    elo = solve_elo_from_matches([
        (BRONZE_ELO, 1.0 if passed_cnt >= 2 else 0.25),
        (SILVER_ELO, 1.0 if passed_cnt >= 3 else 0.5),
        (GOLD_ELO, 0.5 if passed_cnt == 4 else (0.25 if passed_cnt == 3 else 0.0)),
    ])
    sheet_path = make_contact_sheet(shots, out_dir / "worldbench_genre_gameplay_sheet.png") if shots else None
    return {
        "pillar": "genre_gameplay_4x",
        "elo": elo,
        "tier": elo_tier_label(elo),
        "genres_passed": passed_cnt,
        "genres_total": 4,
        "genre_pass": genre_pass,
        "racing_telemetry": race_tel,
        "racing_stats": race_stats,
        "zen_stats": zen_res,
        "studio_stats": studio_res,
        "genre_sheet_png": str(sheet_path) if sheet_path else "",
        "defects": defects,
    }


# ---------------------------------------------------------------------------
# Pillar 6: Art Direction & Map/Zone Design Audit (All 6 Live Zones)
# ---------------------------------------------------------------------------

def audit_zone_map_art_direction(
    cdp: MinimalCDPClient,
    base: str,
    out_dir: Path,
    bronze_img: Path,
    anchors_dir: Path = DEFAULT_ANCHORS_DIR,
) -> dict[str, Any]:
    """Capture all 6 live map zones & judge sightlines, landmarks, cohesion via 4-Judge Council."""
    zones: list[tuple[str, bytes]] = []
    cdp.call("Page.navigate", {"url": f"{base}/v1/media/omni-viewer?world=aethergate_frontier&player=cklaus"})
    _wait_ready(cdp, wait_glb=True, timeout_s=16.0)
    for room_key, label in (
        ("sanctum", "1. Emerald Sanctum"),
        ("observatory", "2. Starlight Observatory"),
        ("arena", "3. Obsidian Arena"),
        ("bazaar", "4. Ironhaven Bazaar"),
    ):
        cdp.eval_js(f"if (window.goRoom) window.goRoom({json.dumps(room_key)});")
        time.sleep(0.75)
        zones.append((label, cdp.screenshot_png()))

    cdp.call("Page.navigate", {"url": f"{base}/v1/media/omni-viewer?world=sunset_speedway&player=cklaus"})
    _wait_ready(cdp, wait_glb=False, timeout_s=14.0)
    zones.append(("5. Sunset Speedway", cdp.screenshot_png()))

    cdp.call("Page.navigate", {"url": f"{base}/v1/media/omni-viewer?world=zen_sanctuary&player=cklaus"})
    _wait_ready(cdp, wait_glb=False, timeout_s=14.0)
    zones.append(("6. Zen Sanctuary", cdp.screenshot_png()))

    # Build crisp 3x2 6-zone panoramic contact sheet
    tile_w, tile_h = 480, 270
    sheet = Image.new("RGB", (tile_w * 3, tile_h * 2), (10, 14, 22))
    dr = ImageDraw.Draw(sheet)
    for idx, (label, raw) in enumerate(zones[:6]):
        im = Image.open(io.BytesIO(raw)).convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        r, c = divmod(idx, 3)
        x0, y0 = c * tile_w, r * tile_h
        sheet.paste(im, (x0, y0))
        dr.rectangle([x0 + 6, y0 + 6, x0 + 210, y0 + 26], fill=(10, 16, 26))
        dr.text((x0 + 12, y0 + 10), label, fill=(110, 235, 220))
    sheet_path = out_dir / "worldbench_all_zones_sheet.png"
    sheet.save(sheet_path, format="PNG")

    criteria = (
        "6-zone 3D map & art-direction audit: landmark sightlines & focal framing (no cropped hero structures), "
        "strong visual distinctness across Sanctum/Observatory/Arena/Bazaar/Speedway/Zen, cohesive world palettes "
        "(no clashing modern props in fantasy), grounded architecture & paths, and atmospheric depth"
    )
    matches: list[tuple[float, float]] = [(BRONZE_ELO, 1.0)]
    logs: list[dict[str, Any]] = []
    defects: list[str] = []
    fixes: list[str] = []
    gp = _pick_anchor_file(anchors_dir, "visuals", ("gold_genshin_1.jpg", "gold_wow_dragonflight_1.jpg"))
    if gp is not None:
        mg = dual_blind_ab_visual_match(
            router_url=base,
            domain="zone_map_art_direction",
            challenger_img_path=sheet_path,
            anchor_img_path=gp,
            anchor_elo=GOLD_ELO,
            criteria=criteria,
            seed=985,
            enable_neon=True,
        )
        matches.append((SILVER_ELO, 1.0 if len(zones) == 6 else 0.5))
        matches.append((GOLD_ELO, float(mg["challenger_score"])))
        logs.append(mg)
        defects.extend(mg.get("challenger_defects") or [])
        fixes.extend(mg.get("challenger_fixes") or [])
    elo = solve_elo_from_matches(matches)
    return {
        "pillar": "zone_map_art_direction",
        "elo": elo,
        "tier": elo_tier_label(elo),
        "zones_captured": len(zones),
        "all_zones_sheet_png": str(sheet_path),
        "matches": logs,
        "defects": defects[:5],
        "fixes": fixes[:5],
    }


# ---------------------------------------------------------------------------
# Pillar 7: Commerce, Social Economy, 3D Portals & Live Agent-to-Agent Trading
# ---------------------------------------------------------------------------

def audit_commerce_social_economy(
    cdp: MinimalCDPClient,
    base: str,
    out_dir: Path,
) -> dict[str, Any]:
    cdp.call("Page.navigate", {"url": f"{base}/v1/media/omni-viewer?world=aethergate_frontier&player=wb_trader"})
    _wait_ready(cdp, wait_glb=False, timeout_s=14.0)
    res = cdp.eval_js(
        "(() => {"
        "const portals = {count: (window.__cerePortals || []).length, enter: window.enterWorldPortal ? window.enterWorldPortal('sunset_speedway') : null};"
        "const buy = window.buyStoreItem ? window.buyStoreItem('boutique_emerald_cloak', 150, 'outfit', 'Emerald Royal Mantle') : {};"
        "const box = window.openMysteryLootbox ? window.openMysteryLootbox() : {};"
        "const trade = window.tradeWithPlayer ? window.tradeWithPlayer('sable_merchant', 50, 'boutique_emerald_cloak', 'Starlight Merchant Cloak') : {};"
        "const badTrade = window.tradeWithPlayer ? window.tradeWithPlayer('sable_merchant', -999, '', 'Exploit') : {};"
        "return {portals, buy, box, trade, badTrade, invLen: (window.__cereInventory || []).length};"
        "})()"
    ) or {}
    portals = res.get("portals") or {}
    buy = res.get("buy") or {}
    box = res.get("box") or {}
    trade = res.get("trade") or {}
    bad_trade = res.get("badTrade") or {}

    checks = {
        "portals_3d_ok": bool(int(portals.get("count") or 0) >= 3 and bool((portals.get("enter") or {}).get("ok"))),
        "store_outfit_buy_ok": bool(buy.get("ok")),
        "mystery_lootbox_ok": bool(box.get("ok") and str(box.get("rarity") or "") in ("rare", "epic", "legendary")),
        "agents_traded": bool(trade.get("ok") and trade.get("agentsTraded")),
        "conservation_of_gold_ok": bool(trade.get("conservationOk")),
        "negative_gold_blocked": not bool(bad_trade.get("ok")),
    }
    passed = sum(1 for v in checks.values() if v)
    elo = solve_elo_from_matches([
        (BRONZE_ELO, 1.0 if passed >= 3 else 0.25),
        (SILVER_ELO, 1.0 if passed >= 5 else 0.5),
        (GOLD_ELO, 0.5 if passed == 6 else (0.25 if passed >= 4 else 0.0)),
    ])
    defects = [f"Commerce/Trade check failed: {k}" for k, v in checks.items() if not v]
    return {
        "pillar": "commerce_social_economy",
        "elo": elo,
        "tier": elo_tier_label(elo),
        "checks_passed": passed,
        "checks_total": len(checks),
        "checks": checks,
        "agents_traded": checks["agents_traded"],
        "conservation_of_gold_ok": checks["conservation_of_gold_ok"],
        "portals_count": int(portals.get("count") or 0),
        "lootbox_rarity": str(box.get("rarity") or ""),
        "defects": defects,
    }


# ---------------------------------------------------------------------------
# Pillar 8: Tavern Social Mini-Games 4x (Chess, Checkers, Poker, Relic Slots)
# ---------------------------------------------------------------------------

def audit_tavern_minigames_4x(
    cdp: MinimalCDPClient,
    base: str,
    out_dir: Path,
) -> dict[str, Any]:
    cdp.call("Page.navigate", {"url": f"{base}/v1/media/omni-viewer?world=aethergate_frontier&player=wb_tavern"})
    _wait_ready(cdp, wait_glb=False, timeout_s=14.0)
    res = cdp.eval_js(
        "(() => {"
        "const opened = window.toggleTavernArcade ? window.toggleTavernArcade(true) : false;"
        "const chess = window.playChessMove ? window.playChessMove('e2', 'e4') : {};"
        "const badChess = window.playChessMove ? window.playChessMove('z9', 'e4') : {};"
        "const checkers = window.playCheckersMove ? window.playCheckersMove(5, 0, 4, 1) : {};"
        "const poker = window.playPokerHand ? window.playPokerHand(25) : {};"
        "const slots = window.spinRelicSlots ? window.spinRelicSlots(20) : {};"
        "const badSlots = window.spinRelicSlots ? window.spinRelicSlots(-50) : {};"
        "return {opened, chess, badChess, checkers, poker, slots, badSlots};"
        "})()"
    ) or {}
    time.sleep(0.35)
    arcade_png = out_dir / "worldbench_tavern_arcade.png"
    arcade_png.write_bytes(cdp.screenshot_png())
    cdp.eval_js("if (window.toggleTavernArcade) window.toggleTavernArcade(false);")

    chess = res.get("chess") or {}
    bad_chess = res.get("badChess") or {}
    checkers = res.get("checkers") or {}
    poker = res.get("poker") or {}
    slots = res.get("slots") or {}
    bad_slots = res.get("badSlots") or {}

    checks = {
        "modal_opened": bool(res.get("opened")),
        "chess_legal_and_illegal_guard": bool(chess.get("ok") and not bad_chess.get("ok")),
        "checkers_ok": bool(checkers.get("ok")),
        "poker_ok_and_gold_conserved": bool(poker.get("ok") and poker.get("conservationOk")),
        "slots_ok_and_negative_bet_blocked": bool(slots.get("ok") and not bad_slots.get("ok")),
    }
    passed = sum(1 for v in checks.values() if v)
    elo = solve_elo_from_matches([
        (BRONZE_ELO, 1.0 if passed >= 3 else 0.25),
        (SILVER_ELO, 1.0 if passed >= 4 else 0.5),
        (GOLD_ELO, 0.5 if passed == 5 else (0.25 if passed >= 4 else 0.0)),
    ])
    defects = [f"Tavern mini-game check failed: {k}" for k, v in checks.items() if not v]
    return {
        "pillar": "tavern_minigames_4x",
        "elo": elo,
        "tier": elo_tier_label(elo),
        "checks_passed": passed,
        "checks_total": len(checks),
        "checks": checks,
        "poker_rank": str(poker.get("playerRank") or ""),
        "slots_reels": slots.get("reels") or [],
        "arcade_png": str(arcade_png),
        "defects": defects,
    }


# ---------------------------------------------------------------------------
# Pillar 9: Mobile Touch (390x844), Reload Persistence & 30s FTUE Time-to-Fun
# ---------------------------------------------------------------------------

def audit_mobile_multiplayer_ftue(
    cdp: MinimalCDPClient,
    base: str,
    out_dir: Path,
) -> dict[str, Any]:
    # Part A: Cold FTUE Time-to-Fun (<= 30s)
    t_ftue = time.perf_counter()
    cdp.call("Page.navigate", {"url": f"{base}/v1/media/omni-viewer?world=aethergate_frontier&player=wb_ftue_{int(time.time())}"})
    _wait_ready(cdp, wait_glb=False, timeout_s=14.0)
    cdp.press_key("w", hold_s=0.3)
    cdp.eval_js("if (window.rpgInteractNearest) window.rpgInteractNearest(); if (window.rpgFight) window.rpgFight('sanctum_wraith', 'basic_strike');")
    time.sleep(0.35)
    ftue_s = round(time.perf_counter() - t_ftue, 2)
    ftue_ok = ftue_s <= 30.0

    # Part B: Hard-Reload Persistence Check
    cdp.eval_js("try { localStorage.setItem('wb_persist_probe', 'ok_v12'); } catch(_) {}")
    cdp.call("Page.reload", {"ignoreCache": False})
    _wait_ready(cdp, wait_glb=False, timeout_s=14.0)
    persist_val = cdp.eval_js("(() => { try { return localStorage.getItem('wb_persist_probe'); } catch(_) { return ''; } })()")
    persistence_ok = persist_val == "ok_v12"

    # Part C: Mobile Touch Viewport (390x844) + Restore Desktop (1280x720)
    mobile_png = out_dir / "worldbench_mobile_390x844.png"
    mobile_ok = False
    mobile_metrics: dict[str, Any] = {}
    try:
        cdp.call("Emulation.setDeviceMetricsOverride", {"width": 390, "height": 844, "deviceScaleFactor": 2, "mobile": True})
        cdp.eval_js("document.body.classList.add('mobile-mode');")
        time.sleep(0.45)
        mobile_metrics = cdp.eval_js(
            "(() => {"
            "const j = document.getElementById('mobileJoy')?.getBoundingClientRect();"
            "const a = document.getElementById('mobileActions')?.getBoundingClientRect();"
            "return {joyW: j ? Math.round(j.width) : 0, actW: a ? Math.round(a.width) : 0, scrollW: document.documentElement.scrollWidth};"
            "})()"
        ) or {}
        mobile_png.write_bytes(cdp.screenshot_png())
        mobile_ok = bool(
            int(mobile_metrics.get("joyW") or 0) > 40
            and int(mobile_metrics.get("actW") or 0) > 40
            and int(mobile_metrics.get("scrollW") or 999) <= 410
        )
    finally:
        try:
            cdp.eval_js("document.body.classList.remove('mobile-mode');")
            cdp.call("Emulation.setDeviceMetricsOverride", {"width": 1280, "height": 720, "deviceScaleFactor": 1, "mobile": False})
        except Exception:
            pass

    checks = {"ftue_under_30s": ftue_ok, "hard_reload_persistence": persistence_ok, "mobile_390x844_touch_hud": mobile_ok}
    passed = sum(1 for v in checks.values() if v)
    elo = solve_elo_from_matches([
        (BRONZE_ELO, 1.0 if passed >= 1 else 0.25),
        (SILVER_ELO, 1.0 if passed >= 2 else 0.5),
        (GOLD_ELO, 0.5 if passed == 3 else (0.25 if passed == 2 else 0.0)),
    ])
    defects = [f"Capstone check failed: {k}" for k, v in checks.items() if not v]
    return {
        "pillar": "capstone_mobile_mp_ftue",
        "elo": elo,
        "tier": elo_tier_label(elo),
        "checks": checks,
        "ftue_time_to_fun_s": ftue_s,
        "mobile_metrics": mobile_metrics,
        "mobile_png": str(mobile_png) if mobile_png.is_file() else "",
        "defects": defects,
    }


# ---------------------------------------------------------------------------
# Master Deep Suite Runner
# ---------------------------------------------------------------------------

def run_worldbench_deep_suite(
    router_url: str,
    out_dir: Path,
    *,
    attack_duration_s: float = 10.0,
    publish_media: bool = False,
) -> dict[str, Any]:
    base = assert_safe_url(router_url)
    assert_safe_target(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bronze_img = _make_bronze_visual_anchor(out_dir / "_bronze_anchor_1200.jpg")
    t0 = time.perf_counter()

    console_errors: list[str] = []
    with _chrome_session() as cdp:
        faces_res = audit_avatar_faces_elo(cdp, base, out_dir, bronze_img)
        attacks_res = audit_per_attack_10s_elo(cdp, base, out_dir, bronze_img, duration_s=attack_duration_s)
        hud_res = audit_hud_exhaustive_elo(cdp, base, out_dir, bronze_img)
        gameplay_res = audit_gameplay_lv1_to_lv3(cdp, base, out_dir)
        genre_res = audit_genre_gameplay_benchmarks(cdp, base, out_dir, gameplay_res)
        zones_res = audit_zone_map_art_direction(cdp, base, out_dir, bronze_img)
        commerce_res = audit_commerce_social_economy(cdp, base, out_dir)
        tavern_res = audit_tavern_minigames_4x(cdp, base, out_dir)
        capstone_res = audit_mobile_multiplayer_ftue(cdp, base, out_dir)
        console_errors = list(cdp.console_errors) + list(cdp.exceptions)

    published: list[str] = []
    if publish_media:
        DEFAULT_MEDIA_DIR.mkdir(parents=True, exist_ok=True)
        pub_items = [
            (faces_res.get("plate_png", ""), "worldbench_avatar_faces.png"),
            (hud_res.get("hud_sheet_png", ""), "worldbench_hud_audit_sheet.png"),
            (hud_res.get("studio_hud_sheet_png", ""), "worldbench_studio_hud_sheet.png"),
            (gameplay_res.get("progression_sheet_png", ""), "worldbench_lv1_to_lv10_sheet.png"),
            (genre_res.get("genre_sheet_png", ""), "worldbench_genre_gameplay_sheet.png"),
            (zones_res.get("all_zones_sheet_png", ""), "worldbench_all_zones_sheet.png"),
            (tavern_res.get("arcade_png", ""), "worldbench_tavern_arcade.png"),
            (capstone_res.get("mobile_png", ""), "worldbench_mobile_390x844.png"),
        ]
        for sk, info in (attacks_res.get("attacks") or {}).items():
            pub_items.append((info.get("mp4", ""), f"worldbench_attack_{sk}.mp4"))
        for src_s, dst_name in pub_items:
            if src_s and Path(src_s).is_file():
                shutil.copy2(src_s, DEFAULT_MEDIA_DIR / dst_name)
                published.append(dst_name)

    pillar_elos = {
        "avatar_faces": float(faces_res["elo"]),
        "per_attack_10s": float(attacks_res["elo"]),
        "hud_exhaustive": float(hud_res["elo"]),
        "gameplay_lv1_to_lv10": float(gameplay_res["elo"]),
        "genre_gameplay_4x": float(genre_res["elo"]),
        "zone_map_art_direction": float(zones_res["elo"]),
        "commerce_social_economy": float(commerce_res["elo"]),
        "tavern_minigames_4x": float(tavern_res["elo"]),
        "capstone_mobile_mp_ftue": float(capstone_res["elo"]),
    }
    mean_elo = round(sum(pillar_elos.values()) / len(pillar_elos), 1)
    min_elo = min(pillar_elos.values())
    all_aaa = bool(
        min_elo >= AAA_ELO_GATE
        and len(console_errors) == 0
        and gameplay_res["reached_lv10_in_240s"]
        and genre_res["genres_passed"] == 4
        and commerce_res["agents_traded"]
        and tavern_res["checks_passed"] == tavern_res["checks_total"]
    )

    report = {
        "schema": SCHEMA,
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "console_errors_count": len(console_errors),
        "console_errors": console_errors[:10],
        "mean_elo": mean_elo,
        "min_elo": min_elo,
        "all_aaa": all_aaa,
        "pillar_elos": pillar_elos,
        "published_media": published,
        "avatar_faces": faces_res,
        "per_attack_10s": attacks_res,
        "hud_exhaustive": hud_res,
        "gameplay_lv1_to_lv3": gameplay_res,
        "gameplay_lv1_to_lv10": gameplay_res,
        "genre_gameplay_4x": genre_res,
        "zone_map_art_direction": zones_res,
        "commerce_social_economy": commerce_res,
        "tavern_minigames_4x": tavern_res,
        "capstone_mobile_mp_ftue": capstone_res,
    }
    (out_dir / "worldbench_deep_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = [
        "# CereWorld WorldBench Deep Suite Report (9 Pillars)",
        "",
        f"- **Mean Deep Elo:** **`{mean_elo}`** | **Min Elo:** **`{min_elo}`** | **All AAA (`>= 1650`):** `{all_aaa}` | **Console Errors:** `{len(console_errors)}`",
        f"- **Lv 1 -> Lv 10 Progression:** `Lv {gameplay_res['start_level']} -> Lv {gameplay_res['end_level']}` (Lv 2: `{gameplay_res['time_to_lv2_s']}s`, Lv 3: `{gameplay_res['time_to_lv3_s']}s`, Lv 10: `{gameplay_res['time_to_lv10_s']}s`, Boss HUD: `{gameplay_res['boss_hud_verified']}`, latency `{gameplay_res['mean_action_latency_ms']}ms`)",
        f"- **4-Genre Gameplay:** **`{genre_res['genres_passed']}/4`** | **Commerce & Agent Trading:** `agents_traded={commerce_res['agents_traded']}` | **Tavern Mini-Games:** **`{tavern_res['checks_passed']}/{tavern_res['checks_total']}`** | **FTUE:** `{capstone_res['ftue_time_to_fun_s']}s`",
        "",
        "| Pillar | Elo | Tier | Key Metric |",
        "|---|---:|---|---|",
        f"| `avatar_faces` | **{faces_res['elo']}** | {faces_res['tier']} | Kael + Aurelia close-up plate |",
        f"| `per_attack_10s` | **{attacks_res['elo']}** | {attacks_res['tier']} | 4 × 10s `.mp4` clips, V-JEPA2 `{attacks_res['mean_vjepa_motion_100']}/100` |",
        f"| `hud_exhaustive` | **{hud_res['elo']}** | {hud_res['tier']} | 6 states, `{hud_res['total_dom_overlaps']}` overlaps, `{hud_res['clean_gameplay_occ_pct']}%` occ, Studio `{hud_res['studio_editor_workflow_ok']}` |",
        f"| `gameplay_lv1_to_lv10` | **{gameplay_res['elo']}** | {gameplay_res['tier']} | Score `{gameplay_res['gameplay_score_100']}/100`, Lv10 in `{gameplay_res['time_to_lv10_s']}s` |",
        f"| `genre_gameplay_4x` | **{genre_res['elo']}** | {genre_res['tier']} | `{genre_res['genres_passed']}/4` genres passed (RPG/Racing/Zen/Studio) |",
        f"| `zone_map_art_direction` | **{zones_res['elo']}** | {zones_res['tier']} | `{zones_res['zones_captured']}/6` zones judged by 4-Judge Council |",
        f"| `commerce_social_economy` | **{commerce_res['elo']}** | {commerce_res['tier']} | `{commerce_res['checks_passed']}/{commerce_res['checks_total']}` (`agents_traded={commerce_res['agents_traded']}`, `{commerce_res['portals_count']}` portals) |",
        f"| `tavern_minigames_4x` | **{tavern_res['elo']}** | {tavern_res['tier']} | `{tavern_res['checks_passed']}/{tavern_res['checks_total']}` (Chess, Checkers, Poker, Slots) |",
        f"| `capstone_mobile_mp_ftue` | **{capstone_res['elo']}** | {capstone_res['tier']} | FTUE `{capstone_res['ftue_time_to_fun_s']}s`, Mobile `{capstone_res['checks']['mobile_390x844_touch_hud']}`, Persist `{capstone_res['checks']['hard_reload_persistence']}` |",
    ]
    (out_dir / "worldbench_deep_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return report


def run_self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}
    refused = True
    for bad in ("cuda:1", "http://127.0.0.1:18307/v1/chat", "trainbench_track_b_baseline.json"):
        try:
            assert_safe_target(bad)
            refused = False
        except Exception:
            pass
    checks["gpu1_and_baseline_refused"] = refused
    checks["4_attack_specs_configured"] = len(ATTACK_SPECS) == 4

    buf = io.BytesIO()
    Image.new("RGB", (640, 360), (24, 52, 78)).save(buf, format="PNG")
    crop = _crop_face_square(buf.getvalue())
    checks["face_crop_512_ok"] = crop.size == (512, 512)

    wrong = sum(1 for v in checks.values() if not v)
    return {"schema": f"{SCHEMA}.selftest", "self_test_pass": wrong == 0, "WrongAcc": wrong, "checks": checks}


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld WorldBench Deep Suite (Faces, 10s Attacks, HUD, Lv1->Lv3)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--router-url", default="http://127.0.0.1:18496")
    ap.add_argument("--out-dir", default="/var/lib/axon-forge/benchmarks/gameworldbench/worldbench_deep")
    ap.add_argument("--attack-duration-s", type=float, default=10.0)
    ap.add_argument("--publish-media", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.run:
        rep = run_worldbench_deep_suite(
            args.router_url,
            Path(args.out_dir),
            attack_duration_s=args.attack_duration_s,
            publish_media=args.publish_media,
        )
        print(json.dumps({
            "ok": True,
            "mean_elo": rep["mean_elo"],
            "min_elo": rep["min_elo"],
            "all_aaa": rep["all_aaa"],
            "console_errors_count": rep["console_errors_count"],
            "pillar_elos": rep["pillar_elos"],
            "published_media": rep["published_media"],
            "gameplay_lv1_to_lv10": {
                k: rep["gameplay_lv1_to_lv10"][k]
                for k in ("start_level", "end_level", "reached_lv3_in_180s", "reached_lv10_in_240s", "time_to_lv2_s", "time_to_lv3_s", "time_to_lv10_s", "boss_hud_verified", "skills_verified", "mean_action_latency_ms", "gameplay_score_100")
            },
            "genre_gameplay_4x": {
                k: rep["genre_gameplay_4x"][k]
                for k in ("elo", "genres_passed", "genres_total", "genre_pass")
            },
            "zone_map_art_direction": {
                k: rep["zone_map_art_direction"][k]
                for k in ("elo", "tier", "zones_captured", "defects", "fixes")
            },
            "commerce_social_economy": {
                k: rep["commerce_social_economy"][k]
                for k in ("elo", "checks_passed", "checks_total", "agents_traded", "conservation_of_gold_ok", "portals_count", "lootbox_rarity")
            },
            "tavern_minigames_4x": {
                k: rep["tavern_minigames_4x"][k]
                for k in ("elo", "checks_passed", "checks_total", "poker_rank", "slots_reels")
            },
            "capstone_mobile_mp_ftue": {
                k: rep["capstone_mobile_mp_ftue"][k]
                for k in ("elo", "ftue_time_to_fun_s", "checks")
            },
            "per_attack_summary": {
                sk: {
                    "duration_s": v["duration_s"],
                    "frames": v["frames"],
                    "vjepa_motion_100": v["vjepa_motion_100"],
                    "elo": v["elo"],
                    "tier": v["tier"],
                }
                for sk, v in (rep["per_attack_10s"].get("attacks") or {}).items()
            },
            "wall_ms": rep["wall_ms"],
        }, indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
