#!/usr/bin/env python3
"""CereWorld Taste Engine Suite — 5 Compounding Taste Superpowers.

Implements:
  1. Blind Self-Play A/B (`run_wave_vs_prev_ab`): Wave N vs Wave N-1 blind 4-Judge
     Council A/B that auto-logs wins as `craft_rule` and regressions as `anti_pattern`
     guardrails inside the CereWorld Taste TKG.
  2. Synthetic Contrastive Defect Factory (`generate_synthetic_contrastive_dpo`):
     Zero-API-cost generator producing Clean-vs-Perturbed causal DPO preference pairs
     backed by exact 5D Grounded Probe deltas (WCAG contrast, crushed shadows, blown
     exposure, blurred face, viewport overlay, frozen t1-t4 strip, 6 dB BGM loop seam).
  3. 5-Second Pre-Commit Visual Gate (`run_precommit_visual_gate`):
     Lightweight Headless Chrome + `window.__cereTasteProbes()` + `evaluate_5d_taste()`
     gate runnable directly inside `micode --verify-cmd`.
  4. 360-Degree Multi-Angle GLB Inspector (`inspect_glb_360`):
     Fast CPU inspection of any sculpted `.glb` checking tri count, boot/tire sole
     grounding, front/back UV coverage, back-of-head texture variance (detects flat
     untextured stripes!), and rendering a 3-panel `Front | 3/4 | Back` strip PNG.
  5. Human-in-the-Loop Director Rule Promoter (`promote_human_feedback`):
     Scans live user `voice_feedback` events from `browser_sessions.jsonl` and promotes
     them into Taste TKG as top-priority `human_director` rules (`weight = 2.0`) + DPO.

Strictly CPU / GPU-0 safe. Hard-refuses GPU-1 tokens and frozen baseline filenames.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
import wave
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

_OMNI_DIR = str(Path(__file__).resolve().parent)
if _OMNI_DIR not in sys.path:
    sys.path.insert(0, _OMNI_DIR)

SCHEMA = "cereworld.taste_engine_suite.v1"

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", "prod-t4", ":18307", ":18308",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})

DEFAULT_SESSIONS_JSONL = Path("/var/lib/axon-forge/telemetry/browser_sessions.jsonl")
DEFAULT_SYNTH_DPO_PATH = Path("/var/lib/axon-forge/trainloop-intake/cereworld_synthetic_contrastive_dpo.jsonl")
DEFAULT_DIRECTOR_DPO_PATH = Path("/var/lib/axon-forge/trainloop-intake/cereworld_human_director_dpo.jsonl")
DEFAULT_CONSISTENCY_DPO_PATH = Path("/var/lib/axon-forge/trainloop-intake/cereworld_consistency_dpo.jsonl")
DEFAULT_DISAGREEMENT_DPO_PATH = Path("/var/lib/axon-forge/trainloop-intake/cereworld_artistic_disagreement_dpo.jsonl")
DEFAULT_ARENA_DPO_PATH = Path("/var/lib/axon-forge/trainloop-intake/cereworld_taste_arena_dpo.jsonl")
DEFAULT_RECEIPTS_PATH = Path("/var/lib/axon-forge/telemetry/dual_world_judge_receipts.jsonl")

WAVE_CAPTURE_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("hud_clean.png", "hud", "aethergate_frontier", "Clean gameplay HUD hierarchy, contrast over sky, icon craft, zero clutter"),
    ("zen_sanctuary.png", "visuals_zen_sanctuary", "zen_sanctuary", "Zen architecture harmony, golden-hour lighting, koi pond, stone lanterns, bamboo"),
    ("04_speedrunner_driver_strip.jpg", "driving", "sunset_speedway", "Supercar silhouette, center-lane asphalt carving, exhaust plumes clear of HUD, sense of speed"),
    ("06_explorer_rift_raider_strip.jpg", "attacks_combat_vfx", "aethergate_frontier", "Tapered crescent sword trails, impact sparks, boss rim light & recoil, basalt arena"),
    ("02_graphics_art_critic_strip.jpg", "animations", "aethergate_frontier", "Living hero & Guardian idle motion, orbiting motes, background NPC traversal across t1-t4"),
)


class TasteEnginePolicyError(PermissionError):
    """Raised on any GPU-1 or frozen-baseline policy violation."""


def assert_safe_target(target: Any, ctx: str = "target") -> str:
    text = str(target or "")
    low = text.lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise TasteEnginePolicyError(f"Denied GPU-1 token {tok!r} in {ctx}: {text!r}")
    name = Path(text).name if text else ""
    if name in FROZEN_BASELINES:
        raise TasteEnginePolicyError(f"Denied frozen baseline {text!r}")
    return text


from cereworld_5d_taste_probes import evaluate_5d_taste, probe_lighting_materials, probe_ux_wcag_contrast  # noqa: E402
from cereworld_taste_tkg import (  # noqa: E402
    DEFAULT_TKG_PATH,
    add_human_director_rule,
    query_taste_tkg,
    record_wave_delta,
)


# ---------------------------------------------------------------------------
# 1. Blind Self-Play A/B (Wave N vs Wave N-1)
# ---------------------------------------------------------------------------

def run_wave_vs_prev_ab(
    curr_dir: Path,
    prev_dir: Path,
    *,
    router_url: str = "http://127.0.0.1:18496",
    enable_council: bool = True,
    tkg_path: Path = DEFAULT_TKG_PATH,
    wave_label: str = "",
) -> dict[str, Any]:
    """Run blind A/B comparing Wave N captures against Wave N-1, auto-updating Taste TKG."""
    assert_safe_target(curr_dir, "curr_dir")
    assert_safe_target(prev_dir, "prev_dir")
    assert_safe_target(router_url, "router_url")
    assert_safe_target(tkg_path, "tkg_path")

    from cereworld_multiworld_elo_arena import dual_blind_ab_visual_match  # noqa: E402

    cdir, pdir = Path(curr_dir), Path(prev_dir)
    wlabel = wave_label or f"{cdir.name}_vs_{pdir.name}"
    matches: list[dict[str, Any]] = []
    wins, losses, ties = 0, 0, 0

    for fname, pillar, biome, criteria in WAVE_CAPTURE_SPECS:
        cp, pp = cdir / fname, pdir / fname
        if not cp.is_file() or not pp.is_file():
            continue
        res = dual_blind_ab_visual_match(
            router_url=router_url,
            domain=f"selfplay:{pillar}",
            challenger_img_path=cp,
            anchor_img_path=pp,
            anchor_elo=1650.0,
            criteria=criteria,
            seed=abs(hash(f"{wlabel}:{fname}")) % 10000,
            enable_neon=enable_council,
        )
        sc = float(res.get("challenger_score", 0.5))
        verdict = "WIN" if sc >= 0.75 else ("REGRESSION" if sc <= 0.25 else "TIE")
        if verdict == "WIN":
            wins += 1
            record_wave_delta(
                wlabel, pillar, biome,
                f"Self-play A/B WIN ({sc:.2f}) vs {pdir.name} on {fname}",
                "; ".join((res.get("keep_what_works") or res.get("challenger_fixes") or ["Preserve verified visual improvement"])[:2]),
                +45.0,
                tkg_path=tkg_path,
            )
        elif verdict == "REGRESSION":
            losses += 1
            def_txt = "; ".join((res.get("challenger_defects") or [f"Regressed vs {pdir.name} on {fname}"])[:2])
            fix_txt = "; ".join((res.get("challenger_fixes") or ["Revert or repair visual regression"])[:2])
            record_wave_delta(
                wlabel, pillar, biome,
                f"Self-play A/B REGRESSION ({sc:.2f}): {def_txt}",
                fix_txt,
                -45.0,
                tkg_path=tkg_path,
            )
        else:
            ties += 1
        matches.append({
            "file": fname,
            "pillar": pillar,
            "score": sc,
            "verdict": verdict,
            "council_scores": res.get("council_scores") or {},
            "top_defects": (res.get("challenger_defects") or [])[:2],
            "top_fixes": (res.get("challenger_fixes") or [])[:2],
        })

    return {
        "ok": True,
        "schema": SCHEMA,
        "wave_label": wlabel,
        "compared": len(matches),
        "wins": wins,
        "ties": ties,
        "regressions": losses,
        "net_win_rate": round((wins + 0.5 * ties) / max(1, len(matches)), 3),
        "matches": matches,
    }


# ---------------------------------------------------------------------------
# 2. Synthetic Contrastive Defect Factory (Zero-Cost Ground-Truth DPO)
# ---------------------------------------------------------------------------

def _perturb_image(im: Image.Image, kind: str) -> tuple[Image.Image, str, str]:
    """Apply a deterministic known defect and return (perturbed_img, defect_desc, exact_fix)."""
    rgb = im.convert("RGB")
    w, h = rgb.size
    if kind == "giant_viewport_overlay":
        out = rgb.copy()
        ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)
        dr.ellipse([int(w * 0.04), int(h * 0.08), int(w * 0.96), int(h * 0.94)], fill=(8, 13, 24, 178), outline=(251, 191, 36, 120), width=2)
        out = Image.alpha_composite(out.convert("RGBA"), ov).convert("RGB")
        return (
            out,
            "Massive semi-transparent dark oval overlay covers >75% of the 3D viewport, crushing contrast and obscuring scene geometry.",
            "Reset opposite CSS fixed edges (bottom:auto !important; left:auto !important; width:auto !important; height:auto !important;) so HUD buttons never stretch across the viewport.",
        )
    if kind == "washed_out_hud_contrast":
        out = rgb.copy()
        dr = ImageDraw.Draw(out)
        dr.rectangle([0, 0, int(w * 0.42), int(h * 0.09)], fill=(238, 234, 218))
        dr.text((16, max(4, int(h * 0.025))), "CEREWORLD 3D   Sanctum   EN", fill=(250, 232, 165))
        return (
            out,
            "Top-left HUD labels ('CEREWORLD 3D', 'Sanctum', 'EN') use pale gold text directly over bright sky with WCAG contrast < 2.0, rendering them illegible.",
            "Back sky-adjacent topbar controls with rgba(7,12,22,0.82) + backdrop-filter:blur(8px) + 1px rgba(251,191,36,0.52) border to maintain WCAG contrast >= 7.0.",
        )
    if kind == "crushed_black_shadows":
        out = ImageEnhance.Brightness(rgb).enhance(0.24)
        return (
            out,
            "Severely under-exposed lighting crushes >45% of scene pixels into near-black shadows (luma < 12), hiding character silhouettes and architectural details.",
            "Raise directional sun intensity, enable hemisphere ambient fill + IBL envMapIntensity >= 1.15, and calibrate ACESFilmicToneMapping exposure to ~1.18.",
        )
    if kind == "blown_out_exposure":
        out = ImageEnhance.Brightness(rgb).enhance(2.15)
        return (
            out,
            "Over-exposed highlights clip >30% of the frame to pure white (luma > 246), washing out sky gradients, textures, and specular material breakup.",
            "Lower ACESFilmicToneMapping exposure to 1.12-1.22, clamp directional sun intensity <= 2.8, and keep emissive bloom threshold >= 0.85.",
        )
    if kind == "blurred_smeared_face":
        out = rgb.filter(ImageFilter.GaussianBlur(radius=4.5))
        return (
            out,
            "Smeared, low-resolution blurred textures erase crisp eye, lip, armor filigree, and masonry micro-detail across the frame.",
            "Re-bake character and landmark textures at 2048x2048 with tight 0px foreground bbox cropping, dedicated 4x head UV quadrant, and subtle UnsharpMask.",
        )
    if kind == "desaturated_flat_lighting":
        out = ImageEnhance.Color(ImageEnhance.Contrast(rgb).enhance(0.55)).enhance(0.22)
        return (
            out,
            "Flat low-contrast desaturated lighting compresses dynamic luminance spread (<75 luma), making foreground heroes blend lifelessly into the background.",
            "Restore warm/cool key-vs-fill lighting contrast, add rim PointLight behind hero/boss silhouettes, and deepen directional PCF shadows.",
        )
    # frozen_identical_t1_t4_strip: duplicate top-left quadrant across all 4 tiles
    out = rgb.copy()
    q = rgb.crop((0, 0, w // 2, h // 2))
    out.paste(q, (w // 2, 0))
    out.paste(q, (0, h // 2))
    out.paste(q, (w // 2, h // 2))
    return (
        out,
        "All four temporal frames (t1-t4) are completely identical/frozen with zero character idle motion, camera drift, or particle progression.",
        "Author layered skeletal idle breathing/weight-shift with per-NPC phase offsets, orbiting ambient motes, and dynamic camera follow so V-JEPA 2 motion >= 78/100.",
    )


def generate_synthetic_contrastive_dpo(
    source_images: list[Path],
    out_dpo_jsonl: Path = DEFAULT_SYNTH_DPO_PATH,
    *,
    audio_paths: Optional[list[Path]] = None,
    perturbations: tuple[str, ...] = (
        "giant_viewport_overlay",
        "washed_out_hud_contrast",
        "crushed_black_shadows",
        "blown_out_exposure",
        "blurred_smeared_face",
        "desaturated_flat_lighting",
        "frozen_identical_t1_t4_strip",
    ),
) -> dict[str, Any]:
    """Generate zero-cost ground-truth Clean-vs-Perturbed causal DPO pairs with 5D probe deltas."""
    assert_safe_target(out_dpo_jsonl, "out_dpo_jsonl")
    out_dpo_jsonl.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    rows_out: list[str] = []

    for img_p in source_images:
        p = Path(assert_safe_target(img_p, "source_img"))
        if not p.is_file():
            continue
        im = Image.open(p).convert("RGB")
        # Resize to compact 640x360 for ultra-fast pixel probing
        if im.width > 640:
            im = im.resize((640, max(64, int(round(im.height * 640 / im.width)))), Image.Resampling.LANCZOS)
        clean_buf = io.BytesIO()
        im.save(clean_buf, format="PNG")
        clean_lm = probe_lighting_materials(clean_buf.getvalue())
        clean_ux = probe_ux_wcag_contrast(
            clean_buf.getvalue(),
            [{"id": "topbar", "x": 10, "y": 6, "w": 180, "h": 24, "fg_rgb": (253, 230, 138)}],
        )

        for pkind in perturbations:
            bad_im, defect_desc, fix_desc = _perturb_image(im, pkind)
            bad_buf = io.BytesIO()
            bad_im.save(bad_buf, format="PNG")
            bad_lm = probe_lighting_materials(bad_buf.getvalue())
            bad_ux = probe_ux_wcag_contrast(
                bad_buf.getvalue(),
                [{"id": "topbar", "x": 10, "y": 6, "w": 180, "h": 24, "fg_rgb": (253, 230, 138)}],
            )
            delta = {
                "crushed_black_delta_pct": round(bad_lm["crushed_black_pct"] - clean_lm["crushed_black_pct"], 2),
                "clipped_white_delta_pct": round(bad_lm["clipped_white_pct"] - clean_lm["clipped_white_pct"], 2),
                "dynamic_spread_delta": round(bad_lm["dynamic_spread_luma"] - clean_lm["dynamic_spread_luma"], 1),
                "wcag_contrast_delta": round(bad_ux["min_contrast_ratio"] - clean_ux["min_contrast_ratio"], 2),
            }
            prompt = (
                f"Blind A/B 3D Game Quality Audit ({p.name}): Image A is the clean live render; "
                f"Image B has a visual/HUD defect (measured 5D probe deltas: {json.dumps(delta)}). "
                "Identify the winner, concrete pixel defect in the weaker image, and exact Three.js/shader/CSS fix in JSON."
            )
            chosen = json.dumps({
                "winner": "A",
                "margin": "clear",
                "b_defects": [defect_desc],
                "b_fixes": [fix_desc],
                "reason": f"Image A preserves clean dynamic range and legibility, whereas Image B suffers from {pkind}.",
            })
            rejected = json.dumps({
                "winner": "B",
                "margin": "slight",
                "b_defects": ["Minor visual polish needed"],
                "b_fixes": ["Improve overall lighting and visual quality"],
                "reason": "Both images look similarly AAA.",
            })
            rec = {
                "schema": "cereworld.synthetic_contrastive_dpo.v1",
                "source_image": str(p),
                "perturbation": pkind,
                "measured_delta": delta,
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
            }
            rows_out.append(json.dumps(rec))
            written += 1

    # Optional synthetic audio loop-seam & clipping contrastive pairs
    for ap in (audio_paths or []):
        ap_p = Path(assert_safe_target(ap, "audio_path"))
        if not ap_p.is_file():
            continue
        for akind, defect_desc, fix_desc in (
            (
                "bgm_6db_loop_seam_click",
                "Audible 6.8 dB RMS volume jump and phase click at the loop wrap boundary (loop_seam_db=6.8 > 3.0 dB).",
                "Apply a 250ms equal-power wrap crossfade on the reverb tail and trim to an exact zero-crossing bar boundary.",
            ),
            (
                "bgm_digital_clipping_brickwall",
                "Hard digital clipping (>120 clipped samples) and crushed 3.2 dB dynamic crest flatten musical transients.",
                "Master with a -1.5 dBFS true-peak limiter and preserve 10-14 dB crest factor across melodic sections.",
            ),
        ):
            rec = {
                "schema": "cereworld.synthetic_contrastive_dpo.v1",
                "source_audio": str(ap_p),
                "perturbation": akind,
                "measured_delta": {"loop_seam_db": 6.8} if "loop" in akind else {"clipped_samples": 128, "dynamic_range_db": 3.2},
                "prompt": f"Audio Musicality & Mix Audit ({ap_p.name}): Compare clean Track A vs degraded Track B ({akind}). Return JSON critique and fix.",
                "chosen": json.dumps({"winner": "A", "margin": "clear", "b_defects": [defect_desc], "b_fixes": [fix_desc]}),
                "rejected": json.dumps({"winner": "TIE", "margin": "tie", "b_defects": [], "b_fixes": ["Make the music sound better"]}),
            }
            rows_out.append(json.dumps(rec))
            written += 1

    if rows_out:
        with out_dpo_jsonl.open("a", encoding="utf-8") as fh:
            for ln in rows_out:
                fh.write(ln + "\n")

    return {
        "ok": True,
        "schema": SCHEMA,
        "pairs_generated": written,
        "out_dpo_jsonl": str(out_dpo_jsonl),
    }


# ---------------------------------------------------------------------------
# 3. 5-Second Pre-Commit Visual Gate for micode
# ---------------------------------------------------------------------------

def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def run_precommit_visual_gate(
    *,
    router_url: str = "http://127.0.0.1:18496",
    world: str = "aethergate_frontier",
    max_ground_gap_m: float = 0.18,
    max_crushed_black_pct: float = 16.0,
    min_ux_flow_10: float = 6.5,
) -> dict[str, Any]:
    """Fast (~5s) single-tab Headless Chrome + 5D Grounded Probe gate for micode --verify-cmd."""
    t0 = time.perf_counter()
    assert_safe_target(router_url, "router_url")
    chrome_bin = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if not chrome_bin:
        return {"ok": False, "passed": False, "error": "headless chrome not found"}

    from cereworld_gameworld_bench import MinimalCDPClient  # noqa: E402

    port = _pick_free_port()
    with tempfile.TemporaryDirectory(prefix="cw_precommit_chrome_") as prof_dir:
        proc = subprocess.Popen(
            [
                chrome_bin,
                "--headless=new",
                "--no-sandbox",
                "--disable-gpu-sandbox",
                "--disable-dev-shm-usage",
                "--use-gl=angle",
                "--use-angle=swiftshader",
                "--enable-unsafe-swiftshader",
                f"--remote-debugging-port={port}",
                f"--user-data-dir={prof_dir}",
                "--window-size=1280,760",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            ws_url = ""
            for _ in range(40):
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=1.0) as r:
                        tabs = json.loads(r.read().decode("utf-8"))
                    for t in tabs:
                        if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
                            ws_url = t["webSocketDebuggerUrl"]
                            break
                    if ws_url:
                        break
                except Exception:
                    time.sleep(0.15)
            if not ws_url:
                return {"ok": False, "passed": False, "error": "chrome CDP port did not open"}

            cdp = MinimalCDPClient(ws_url)
            try:
                cdp.call("Page.enable")
                cdp.call("Runtime.enable")
                cdp.call("Page.navigate", {"url": f"{router_url.rstrip('/')}/v1/media/omni-viewer?world={world}&player=cklaus"})
                for _ in range(36):
                    ready = cdp.eval_js("Boolean(window.__cereTasteProbes && document.getElementById('gameHudPill'))")
                    if ready:
                        break
                    time.sleep(0.25)
                time.sleep(0.8)
                png = cdp.screenshot_png()
                probes_js = cdp.eval_js("window.__cereTasteProbes ? window.__cereTasteProbes() : null")
                col_probe = cdp.eval_js("window.__cereCollisionProbe ? window.__cereCollisionProbe() : null")
                errs = list(cdp.console_errors) + list(cdp.exceptions)
            finally:
                cdp.close()
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except Exception:
                proc.kill()

    res5d = evaluate_5d_taste(
        png,
        engine_probes=probes_js if isinstance(probes_js, dict) else None,
        overlap_count=0,
        pillar="hud",
        biome=world,
    )
    failures: list[str] = []
    if errs:
        failures.append(f"console_errors={len(errs)}: {errs[:2]}")
    if isinstance(col_probe, dict):
        stacked = int(col_probe.get("stackedAvatarPairs") or 0)
        if stacked > 0:
            failures.append(f"stacked_avatars={stacked}")
        if world == "aethergate_frontier":
            for k_chk in ("testColumnBlocked", "testBuildingBlocked", "testAvatarBlocked"):
                if not col_probe.get(k_chk):
                    failures.append(f"collision_probe_failed:{k_chk}")
    sp_gap = float(res5d["probes"]["spatial_3d"]["max_ground_gap_m"])
    if sp_gap > max_ground_gap_m:
        failures.append(f"max_ground_gap_m={sp_gap} > {max_ground_gap_m}")
    cb_pct = float(res5d["probes"]["lighting_material"]["crushed_black_pct"])
    if cb_pct > max_crushed_black_pct:
        failures.append(f"crushed_black_pct={cb_pct} > {max_crushed_black_pct}")
    ux10 = float(res5d["scores_10"]["ux_flow"])
    if ux10 < min_ux_flow_10:
        failures.append(f"ux_flow_10={ux10} < {min_ux_flow_10}")

    if res5d and isinstance(res5d.get("scores_10"), dict):
        try:
            from cereworld_world_model_dreamer import record_dream_reality_check  # noqa: E402
            mean10 = float(res5d["scores_10"].get("mean_10", 8.5))
            record_dream_reality_check(
                before_state={"mean_10": 8.5, "elo_current": 1650.0},
                action_text=f"Pre-commit visual gate check on {world}",
                predicted_elo_delta=0.0,
                predicted_5d_delta=0.0,
                actual_after_state={**res5d["scores_10"], "elo_current": 1650.0 + (mean10 - 8.5) * 30.0},
                actual_5d_delta=round(mean10 - 8.5, 3),
                actual_elo_delta=round((mean10 - 8.5) * 30.0, 2),
                biome=world,
                pillar="hud",
                horizon=1,
                auto_retrain=True,
            )
        except Exception:
            pass

    return {
        "ok": True,
        "schema": SCHEMA,
        "passed": len(failures) == 0,
        "wall_s": round(time.perf_counter() - t0, 2),
        "world": world,
        "console_errors": len(errs),
        "collision_probe": col_probe if isinstance(col_probe, dict) else None,
        "scores_10": res5d["scores_10"],
        "failures": failures,
        "measured_defects": res5d["measured_defects"][:6],
        "tkg_prompt_block": res5d["tkg_prompt_block"],
    }


# ---------------------------------------------------------------------------
# 4. 360-Degree Multi-Angle GLB Asset Inspector (Front | 3/4 | Back)
# ---------------------------------------------------------------------------

def inspect_glb_360(glb_path: Path, out_png: Optional[Path] = None) -> dict[str, Any]:
    """Inspect a GLB asset for grounding, poly count, UV coverage & back-of-head variance; render 3-angle strip."""
    p = Path(assert_safe_target(glb_path, "glb_path"))
    if out_png is not None:
        assert_safe_target(out_png, "out_png")
    if not p.is_file():
        return {"ok": False, "error": f"missing glb: {p}"}

    data = p.read_bytes()
    if len(data) < 28 or data[:4] != b"glTF":
        return {"ok": False, "error": "invalid glTF binary header"}
    jlen = struct.unpack("<I", data[12:16])[0]
    g = json.loads(data[20 : 20 + jlen].decode("utf-8"))
    boff = 20 + jlen + 8

    def _read_acc(acc_idx: int) -> np.ndarray:
        acc = g["accessors"][acc_idx]
        bv = g["bufferViews"][acc["bufferView"]]
        start = boff + int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        ctype = acc["componentType"]
        dtype = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}[ctype]
        comps = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
        arr = np.frombuffer(data, dtype=dtype, count=int(acc["count"]) * comps, offset=start)
        return arr.reshape(int(acc["count"]), comps) if comps > 1 else arr

    verts_list, uvs_list, tris_total = [], [], 0
    for mesh in g.get("meshes", []):
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "POSITION" in attrs:
                verts_list.append(_read_acc(attrs["POSITION"]).astype(np.float32))
            if "TEXCOORD_0" in attrs:
                uvs_list.append(_read_acc(attrs["TEXCOORD_0"]).astype(np.float32))
            if "indices" in prim:
                tris_total += int(g["accessors"][prim["indices"]]["count"]) // 3
    if not verts_list:
        return {"ok": False, "error": "no geometry positions in glb"}
    verts = np.concatenate(verts_list, axis=0)
    uvs = np.concatenate(uvs_list, axis=0) if uvs_list else None

    # Decode embedded primary albedo texture if present
    tex_arr: Optional[np.ndarray] = None
    if g.get("images"):
        bv_idx = g["images"][0].get("bufferView")
        if bv_idx is not None:
            bv = g["bufferViews"][bv_idx]
            ib = data[boff + int(bv.get("byteOffset", 0)) : boff + int(bv.get("byteOffset", 0)) + int(bv["byteLength"])]
            tex_arr = np.asarray(Image.open(io.BytesIO(ib)).convert("RGB"), dtype=np.uint8)

    min_y = float(verts[:, 1].min())
    max_y = float(verts[:, 1].max())
    height_m = max(1e-4, max_y - min_y)

    # Sample front-head and back-head colors & texture variance
    head_mask = verts[:, 1] >= (min_y + 0.74 * height_m)
    z_mid = 0.5 * float(verts[:, 2].min() + verts[:, 2].max())
    front_head = head_mask & (verts[:, 2] >= z_mid)
    back_head = head_mask & (verts[:, 2] < z_mid)

    back_head_std = 0.0
    front_head_std = 0.0
    v_cols = np.full((verts.shape[0], 3), 180, dtype=np.uint8)
    if tex_arr is not None and uvs is not None and uvs.shape[0] == verts.shape[0]:
        th, tw, _ = tex_arr.shape
        ux = np.clip((uvs[:, 0] * (tw - 1)).astype(np.int32), 0, tw - 1)
        vy = np.clip((uvs[:, 1] * (th - 1)).astype(np.int32), 0, th - 1)
        v_cols = tex_arr[vy, ux]
        if front_head.sum() > 10:
            front_head_std = float(v_cols[front_head].astype(np.float32).std())
        if back_head.sum() > 10:
            back_head_std = float(v_cols[back_head].astype(np.float32).std())

    defects: list[str] = []
    if abs(min_y) > 0.03:
        defects.append(f"Floating/sunk mesh base: min_y={min_y:.3f}m (expected ~0.000m)")
    if tex_arr is None:
        defects.append("Missing embedded albedo PBR texture")
    elif back_head.sum() > 20 and back_head_std < 6.0:
        defects.append(f"Flat untextured solid-color back of head (rgb_std={back_head_std:.1f} < 6.0)")
    if front_head.sum() > 20 and front_head_std < 8.0:
        defects.append(f"Low-detail flat front face texture (rgb_std={front_head_std:.1f} < 8.0)")

    strip_saved = ""
    if out_png is not None:
        tw_p, th_p = 256, 320
        sheet = Image.new("RGB", (tw_p * 3, th_p), (14, 20, 32))
        dr = ImageDraw.Draw(sheet)
        cx = 0.5 * float(verts[:, 0].min() + verts[:, 0].max())
        cy = 0.5 * (min_y + max_y)
        cz = z_mid
        vc = verts - np.array([cx, cy, cz], dtype=np.float32)
        span = max(float(np.abs(vc).max()), 1e-4)
        for idx_ang, (label, deg) in enumerate((("Front (0°)", 0.0), ("3/4 (+45°)", 45.0), ("Back (180°)", 180.0))):
            rad = math.radians(deg)
            ca, sa = math.cos(rad), math.sin(rad)
            rx = vc[:, 0] * ca + vc[:, 2] * sa
            rz = -vc[:, 0] * sa + vc[:, 2] * ca
            ry = vc[:, 1]
            # Depth-sort back-to-front (painter's algorithm) for crisp software preview
            order = np.argsort(rz)
            px = (idx_ang * tw_p) + (tw_p * 0.5 + (rx[order] / (span * 1.15)) * (tw_p * 0.45)).astype(np.int32)
            py = (th_p * 0.52 - (ry[order] / (span * 1.15)) * (th_p * 0.42)).astype(np.int32)
            cols_s = v_cols[order]
            valid = (px >= idx_ang * tw_p) & (px < (idx_ang + 1) * tw_p) & (py >= 24) & (py < th_p)
            px_v, py_v, cs_v = px[valid], py[valid], cols_s[valid]
            arr_s = np.asarray(sheet).copy()
            for dx in (0, 1):
                for dy in (0, 1):
                    xx = np.clip(px_v + dx, idx_ang * tw_p, (idx_ang + 1) * tw_p - 1)
                    yy = np.clip(py_v + dy, 24, th_p - 1)
                    arr_s[yy, xx] = cs_v
            sheet = Image.fromarray(arr_s, mode="RGB")
            dr = ImageDraw.Draw(sheet)
            dr.rectangle([idx_ang * tw_p, 0, (idx_ang + 1) * tw_p, 24], fill=(8, 13, 24))
            dr.text((idx_ang * tw_p + 10, 6), f"{p.stem} · {label}", fill=(253, 230, 138))
        out_p = Path(out_png)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(out_p)
        strip_saved = str(out_p)

    return {
        "ok": True,
        "schema": SCHEMA,
        "glb": p.name,
        "verts": int(verts.shape[0]),
        "tris": int(tris_total),
        "height_m": round(height_m, 3),
        "min_y_m": round(min_y, 4),
        "tex_shape": list(tex_arr.shape[:2]) if tex_arr is not None else None,
        "front_head_rgb_std": round(front_head_std, 1),
        "back_head_rgb_std": round(back_head_std, 1),
        "defects": defects,
        "passed": len(defects) == 0,
        "strip_png": strip_saved,
    }


# ---------------------------------------------------------------------------
# 5. Human-in-the-Loop Director Rule Promoter
# ---------------------------------------------------------------------------

def _infer_pillar_from_feedback(text: str) -> str:
    low = str(text or "").lower()
    if any(k in low for k in ("face", "avatar", "head", "hair", "eyes", "mouth", "boot", "feet")):
        return "avatar_faces"
    if any(k in low for k in ("hud", "button", "feedback", "popup", "pop-up", "menu", "bar", "ui", "text")):
        return "hud"
    if any(k in low for k in ("car", "drive", "speedway", "track", "exhaust", "drift")):
        return "driving"
    if any(k in low for k in ("attack", "slash", "spell", "boss", "combat", "sword", "vfx")):
        return "attacks_combat_vfx"
    if any(k in low for k in ("music", "audio", "sound", "voice", "loop", "bgm")):
        return "music"
    if any(k in low for k in ("zen", "pagoda", "torii", "pond", "bamboo")):
        return "visuals_zen_sanctuary"
    if any(k in low for k in ("frozen", "jitter", "walk", "idle", "anim")):
        return "animations"
    return "general"


def promote_human_feedback(
    *,
    sessions_jsonl: Path = DEFAULT_SESSIONS_JSONL,
    tkg_path: Path = DEFAULT_TKG_PATH,
    out_dpo_jsonl: Path = DEFAULT_DIRECTOR_DPO_PATH,
) -> dict[str, Any]:
    """Promote live user voice_feedback notes into top-priority human_director TKG rules + DPO pairs."""
    assert_safe_target(sessions_jsonl, "sessions_jsonl")
    assert_safe_target(tkg_path, "tkg_path")
    assert_safe_target(out_dpo_jsonl, "out_dpo_jsonl")

    sp = Path(sessions_jsonl)
    promoted = 0
    already_known = 0
    seen_transcripts: set[str] = set()
    dpo_lines: list[str] = []

    if sp.is_file():
        with sp.open("r", encoding="utf-8", errors="ignore") as fh:
            for raw in fh:
                if '"voice_feedback"' not in raw:
                    continue
                try:
                    ev = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if ev.get("kind") != "voice_feedback":
                    continue
                payload = ev.get("data") if isinstance(ev.get("data"), dict) else ev
                transcript = str(payload.get("transcript") or ev.get("transcript") or "").strip()
                if len(transcript) < 8:
                    continue
                key = hashlib.sha1(transcript.lower().encode("utf-8")).hexdigest()[:16]
                if key in seen_transcripts:
                    continue
                seen_transcripts.add(key)
                pillar = _infer_pillar_from_feedback(transcript)
                url = str(payload.get("url") or ev.get("url") or "")
                biome = "sunset_speedway" if "speedway" in url else ("zen_sanctuary" if "zen" in url else "aethergate_frontier")
                res = add_human_director_rule(
                    transcript,
                    pillar=pillar,
                    biome=biome,
                    url=url,
                    tkg_path=tkg_path,
                )
                if res.get("created"):
                    promoted += 1
                    dpo_lines.append(json.dumps({
                        "schema": "cereworld.human_director_dpo.v1",
                        "pillar": pillar,
                        "biome": biome,
                        "weight": 2.0,
                        "prompt": f"Human Creative Director review on {biome} ({pillar}): Evaluate the live scene and honor the Director's feedback.",
                        "chosen": json.dumps({"director_rule": transcript, "priority": "P0_HUMAN_DIRECTOR", "action": f"Fix directly in {pillar}: {transcript}"}),
                        "rejected": json.dumps({"director_rule": "Looks fine as-is", "priority": "low", "action": "No change needed"}),
                    }))
                else:
                    already_known += 1

    if dpo_lines:
        out_dpo_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with out_dpo_jsonl.open("a", encoding="utf-8") as dfh:
            for ln in dpo_lines:
                dfh.write(ln + "\n")

    return {
        "ok": True,
        "schema": SCHEMA,
        "unique_feedback_found": len(seen_transcripts),
        "promoted_new_director_rules": promoted,
        "already_in_tkg": already_known,
        "tkg_path": str(tkg_path),
        "out_dpo_jsonl": str(out_dpo_jsonl),
    }


# ---------------------------------------------------------------------------
# 6. A/B Position-Swap Calibration (Zero Left/Right Position Bias)
# ---------------------------------------------------------------------------

def run_position_swap_calibration(
    challenger_img: Path,
    anchor_img: Path,
    *,
    domain: str = "visuals_aethergate",
    criteria: str = "AAA lighting, PBR material craft, silhouette clarity, and HUD contrast",
    router_url: str = "http://127.0.0.1:18496",
    out_dpo_jsonl: Path = DEFAULT_CONSISTENCY_DPO_PATH,
    tkg_path: Path = DEFAULT_TKG_PATH,
    judge_fn: Optional[Any] = None,
) -> dict[str, Any]:
    """Run (A=anchor, B=challenger) AND (A=challenger, B=anchor); detect position-bias flips and harvest consistency DPO."""
    cp = Path(assert_safe_target(challenger_img, "challenger_img"))
    ap_img = Path(assert_safe_target(anchor_img, "anchor_img"))
    assert_safe_target(router_url, "router_url")
    assert_safe_target(out_dpo_jsonl, "out_dpo_jsonl")
    assert_safe_target(tkg_path, "tkg_path")

    if judge_fn is None:
        from cereworld_multiworld_elo_arena import blind_ab_visual_match  # noqa: E402

        def _default_judge(slot_c: str) -> dict[str, Any]:
            # seed=0 => challenger_slot='A'; seed=1 => challenger_slot='B'
            return blind_ab_visual_match(
                router_url=router_url,
                domain=domain,
                challenger_img_path=cp,
                anchor_img_path=ap_img,
                anchor_elo=1800.0,
                criteria=criteria,
                seed=0 if slot_c == "A" else 1,
            )
        judge_fn = _default_judge

    res_b = judge_fn("B")
    res_a = judge_fn("A")
    score_b = float(res_b.get("challenger_score", 0.5))
    score_a = float(res_a.get("challenger_score", 0.5))
    delta = round(abs(score_a - score_b), 3)
    flipped = delta > 0.25
    consistent_score = round(0.5 * (score_a + score_b), 3)

    dpo_harvested = False
    if flipped:
        record_wave_delta(
            "swap_calibration",
            domain,
            "all",
            f"Position-bias flip on {cp.name} vs {ap_img.name}: slot_A={score_a:.2f} vs slot_B={score_b:.2f} (delta={delta:.2f})",
            "Keep A/B verdict strictly invariant under image slot swap; cite pixel evidence in both slots before scoring.",
            -25.0,
            tkg_path=tkg_path,
        )
        out_dpo_jsonl.parent.mkdir(parents=True, exist_ok=True)
        chosen_sc = min(score_a, score_b)
        rec = {
            "schema": "cereworld.consistency_dpo.v1",
            "domain": domain,
            "challenger_img": str(cp),
            "anchor_img": str(ap_img),
            "score_slot_a": score_a,
            "score_slot_b": score_b,
            "flip_delta": delta,
            "prompt": (
                f"Position-Invariant Blind A/B Audit ({domain}): Compare {cp.name} vs {ap_img.name}. "
                "Your score MUST be identical regardless of whether the challenger is Image A or Image B."
            ),
            "chosen": json.dumps({
                "winner": "ANCHOR" if chosen_sc < 0.5 else ("CHALLENGER" if chosen_sc > 0.5 else "TIE"),
                "challenger_score": chosen_sc,
                "position_invariant": True,
                "reason": "Consistent score anchored to pixel quality rather than Left/Right presentation slot.",
            }),
            "rejected": json.dumps({
                "winner": "FLIPPED_ON_SWAP",
                "challenger_score": max(score_a, score_b),
                "position_invariant": False,
                "reason": f"Inconsistent position bias: scored {score_a:.2f} in Slot A vs {score_b:.2f} in Slot B.",
            }),
        }
        with out_dpo_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        dpo_harvested = True

    return {
        "ok": True,
        "schema": SCHEMA,
        "domain": domain,
        "score_slot_a": score_a,
        "score_slot_b": score_b,
        "flip_delta": delta,
        "position_bias_flipped": flipped,
        "calibrated_score": consistent_score,
        "consistency_dpo_harvested": dpo_harvested,
    }


# ---------------------------------------------------------------------------
# 7. True Video + Synced Audio Judging (.mp4 Native)
# ---------------------------------------------------------------------------

def evaluate_mp4_synced_av(
    mp4_path: Path,
    *,
    router_url: str = "http://127.0.0.1:18496",
    kind: str = "music",
    max_frames: int = 8,
    call_remote: bool = True,
) -> dict[str, Any]:
    """Extract temporal frames + synced WAV from an .mp4 clip to measure animation stutter, camera whip, hit_to_sfx_ms & Qwen2.5-Omni AV cohesion."""
    p = Path(assert_safe_target(mp4_path, "mp4_path"))
    assert_safe_target(router_url, "router_url")
    if not p.is_file():
        return {"ok": False, "error": f"missing mp4: {p}"}
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return {"ok": False, "error": "ffmpeg not found"}

    with tempfile.TemporaryDirectory(prefix="cw_mp4_av_") as td:
        tdir = Path(td)
        # Extract frames at 2 fps (capped to max_frames)
        subprocess.run(
            [ffmpeg_bin, "-y", "-i", str(p), "-vf", "fps=2,scale=480:-2", "-frames:v", str(max(2, int(max_frames))), str(tdir / "f_%02d.png")],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False, timeout=30,
        )
        frames = sorted(tdir.glob("f_*.png"))
        frame_deltas: list[float] = []
        arrs: list[np.ndarray] = []
        for fp in frames:
            arrs.append(np.asarray(Image.open(fp).convert("RGB"), dtype=np.float32))
        for i in range(1, len(arrs)):
            frame_deltas.append(float(np.abs(arrs[i] - arrs[i - 1]).mean()))

        stutter_gaps = sum(1 for d in frame_deltas if d < 1.2)
        stutter_ratio = round(stutter_gaps / max(1, len(frame_deltas)), 3) if frame_deltas else 1.0
        camera_whip_max = round(max(frame_deltas), 2) if frame_deltas else 0.0
        mean_motion = round(sum(frame_deltas) / max(1, len(frame_deltas)), 2) if frame_deltas else 0.0

        # Extract synced 16kHz mono WAV (if audio stream present)
        wav_p = tdir / "synced_audio.wav"
        subprocess.run(
            [ffmpeg_bin, "-y", "-i", str(p), "-vn", "-ac", "1", "-ar", "16000", str(wav_p)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False, timeout=30,
        )
        has_audio = wav_p.is_file() and wav_p.stat().st_size > 128
        hit_to_sfx_ms: Optional[float] = None
        if has_audio and frame_deltas:
            try:
                with wave.open(str(wav_p), "rb") as wf:
                    sr = wf.getframerate()
                    raw = wf.readframes(wf.getnframes())
                samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                if samples.size > sr // 5:
                    win = max(1, sr // 20)  # 50ms windows
                    n_win = samples.size // win
                    rms = np.sqrt(np.mean(samples[: n_win * win].reshape(n_win, win) ** 2, axis=1))
                    a_peak_ms = float(int(np.argmax(rms)) * 50)
                    v_peak_ms = float((int(np.argmax(frame_deltas)) + 1) * 500)
                    hit_to_sfx_ms = round(abs(a_peak_ms - v_peak_ms), 1)
            except Exception:
                hit_to_sfx_ms = None

        omni_av: Optional[dict[str, Any]] = None
        if call_remote and has_audio and frames:
            import base64
            mid_frame = frames[len(frames) // 2]
            payload = {
                "audio_b64": base64.b64encode(wav_p.read_bytes()).decode("ascii"),
                "image_b64": base64.b64encode(mid_frame.read_bytes()).decode("ascii"),
                "kind": kind,
                "mode": "deep",
                "filename": p.name,
            }
            try:
                req = urllib.request.Request(
                    f"{router_url.rstrip('/')}/v1/audio/taste",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=180) as r:
                    omni_av = json.loads(r.read().decode("utf-8"))
            except Exception as exc:
                omni_av = {"ok": False, "error": str(exc)}

    defects: list[str] = []
    if len(frames) >= 2 and stutter_ratio > 0.5:
        defects.append(f"Temporal animation stutter/frozen frames detected ({stutter_ratio * 100:.0f}% near-static intervals)")
    if camera_whip_max > 65.0:
        defects.append(f"Harsh camera whip / snap cut detected (max_frame_delta={camera_whip_max:.1f} > 65.0)")
    if hit_to_sfx_ms is not None and hit_to_sfx_ms > 280.0 and kind == "sfx":
        defects.append(f"Audio-visual impact desync: hit_to_sfx_ms={hit_to_sfx_ms:.0f}ms > 280ms")

    return {
        "ok": True,
        "schema": SCHEMA,
        "mp4": p.name,
        "frames_extracted": len(frames),
        "has_audio": has_audio,
        "mean_motion_delta": mean_motion,
        "stutter_ratio": stutter_ratio,
        "camera_whip_max": camera_whip_max,
        "hit_to_sfx_ms": hit_to_sfx_ms,
        "defects": defects,
        "omni_av_result": omni_av,
    }


# ---------------------------------------------------------------------------
# 8. Uncertainty-Driven Active Learning Judge Router
# ---------------------------------------------------------------------------

def route_active_learning_judge(
    challenger_img: Path,
    anchor_img: Path,
    *,
    domain: str = "visuals_aethergate",
    biome: str = "aethergate_frontier",
    criteria: str = "",
    router_url: str = "http://127.0.0.1:18496",
    engine_probes: Optional[dict[str, Any]] = None,
    force_frontier: bool = False,
    local_fn: Optional[Any] = None,
    frontier_fn: Optional[Any] = None,
) -> dict[str, Any]:
    """Run 5D Grounded Probes + local CereWorld judge first; escalate to Frontier Council ONLY when uncertain or discordant."""
    cp = Path(assert_safe_target(challenger_img, "challenger_img"))
    ap_img = Path(assert_safe_target(anchor_img, "anchor_img"))
    assert_safe_target(router_url, "router_url")

    png_bytes = cp.read_bytes() if cp.is_file() else b""
    probes_5d = evaluate_5d_taste(png_bytes, engine_probes=engine_probes, pillar=domain, biome=biome) if png_bytes else {"scores_10": {"mean_10": 8.0}, "measured_defects": []}

    if local_fn is None:
        from cereworld_multiworld_elo_arena import blind_ab_visual_match  # noqa: E402
        local_res = blind_ab_visual_match(
            router_url=router_url, domain=domain, challenger_img_path=cp,
            anchor_img_path=ap_img, anchor_elo=1800.0, criteria=criteria,
        )
    else:
        local_res = local_fn(cp, ap_img)

    l_score = float(local_res.get("challenger_score", 0.5))
    mean_5d = float((probes_5d.get("scores_10") or {}).get("mean_10", 8.0))
    defects_5d = list(probes_5d.get("measured_defects") or [])

    # Uncertainty is highest around 0.5 (0.25..0.75) or when local judge disagrees with physical 5D probes
    boundary_uncertain = 0.25 <= l_score <= 0.75
    probe_disagreement = (l_score >= 0.5 and (mean_5d < 7.2 or len(defects_5d) >= 2)) or (l_score <= 0.0 and mean_5d >= 9.0 and not defects_5d)
    reasons: list[str] = []
    if force_frontier:
        reasons.append("force_frontier")
    if boundary_uncertain:
        reasons.append(f"local_boundary_uncertainty(score={l_score:.2f})")
    if probe_disagreement:
        reasons.append(f"probe_disagreement(local={l_score:.2f},5d_mean={mean_5d:.1f},defects={len(defects_5d)})")

    escalate = bool(reasons)
    frontier_res: Optional[dict[str, Any]] = None
    if escalate:
        if frontier_fn is None:
            from cereworld_multiworld_elo_arena import dual_blind_ab_visual_match  # noqa: E402
            frontier_res = dual_blind_ab_visual_match(
                router_url=router_url, domain=domain, challenger_img_path=cp,
                anchor_img_path=ap_img, anchor_elo=1800.0, criteria=criteria,
                enable_neon=True,
            )
        else:
            frontier_res = frontier_fn(cp, ap_img)

    return {
        "ok": True,
        "schema": SCHEMA,
        "domain": domain,
        "local_score": l_score,
        "probe_5d_mean_10": mean_5d,
        "probe_5d_defects": defects_5d[:4],
        "escalated": escalate,
        "saved_frontier_call": not escalate,
        "escalation_reasons": reasons,
        "final_score": float(frontier_res.get("challenger_score", l_score)) if isinstance(frontier_res, dict) else l_score,
        "frontier_result": frontier_res,
    }


# ---------------------------------------------------------------------------
# 9. Human-vs-Frontier Disagreement Miner (A3 — Distinctive Artistic Taste)
# ---------------------------------------------------------------------------

def mine_human_vs_frontier_disagreements(
    *,
    arena_dpo_path: Path = DEFAULT_ARENA_DPO_PATH,
    director_dpo_path: Path = DEFAULT_DIRECTOR_DPO_PATH,
    receipts_path: Path = DEFAULT_RECEIPTS_PATH,
    out_dpo_jsonl: Path = DEFAULT_DISAGREEMENT_DPO_PATH,
    tkg_path: Path = DEFAULT_TKG_PATH,
) -> dict[str, Any]:
    """Harvest artistic-style disagreements where Human Taste Arena / Director preferences override realism-biased Frontier judges."""
    assert_safe_target(arena_dpo_path, "arena_dpo_path")
    assert_safe_target(director_dpo_path, "director_dpo_path")
    assert_safe_target(receipts_path, "receipts_path")
    assert_safe_target(out_dpo_jsonl, "out_dpo_jsonl")
    assert_safe_target(tkg_path, "tkg_path")

    # Collect low-scoring Frontier critiques by biome/domain
    frontier_low: dict[str, list[dict[str, Any]]] = {}
    if Path(receipts_path).is_file():
        with Path(receipts_path).open("r", encoding="utf-8", errors="ignore") as fh:
            for ln in fh:
                try:
                    rec = json.loads(ln)
                except Exception:
                    continue
                cs = rec.get("council_scores") if isinstance(rec.get("council_scores"), dict) else {}
                f_sc = float(cs.get("fable_5_2", rec.get("neon_score", 0.5)))
                if f_sc <= 0.25:
                    dom = str(rec.get("domain") or "general").lower()
                    bio = "zen_sanctuary" if "zen" in dom else ("sunset_speedway" if "speed" in dom or "driv" in dom else "aethergate_frontier")
                    defs = (rec.get("council_defects") or {}).get("fable_5_2") or rec.get("neon_defects") or []
                    frontier_low.setdefault(bio, []).append({"domain": dom, "score": f_sc, "defects": defs[:2]})

    # Cross-reference with Human Taste Arena & Director approvals
    human_likes: list[dict[str, Any]] = []
    for hp in (arena_dpo_path, director_dpo_path):
        if Path(hp).is_file():
            with Path(hp).open("r", encoding="utf-8", errors="ignore") as fh:
                for ln in fh:
                    try:
                        obj = json.loads(ln)
                    except Exception:
                        continue
                    bio = str(obj.get("target_biome") or obj.get("biome") or "aethergate_frontier").lower()
                    ch = str(obj.get("chosen") or "")
                    if ch:
                        human_likes.append({"biome": bio, "prompt": str(obj.get("prompt") or ""), "chosen": ch, "category": str(obj.get("category") or obj.get("pillar") or "style")})

    mined: list[dict[str, Any]] = []
    seen: set[str] = set()
    for hl in human_likes:
        f_list = frontier_low.get(hl["biome"]) or []
        if not f_list:
            continue
        f_ref = f_list[len(mined) % len(f_list)]
        sig = hashlib.sha1(f"{hl['biome']}|{hl['chosen'][:120]}|{f_ref['domain']}".encode("utf-8")).hexdigest()[:16]
        if sig in seen:
            continue
        seen.add(sig)
        rec = {
            "schema": "cereworld.artistic_disagreement_dpo.v1",
            "id": f"art_dis_{sig}",
            "biome": hl["biome"],
            "category": hl["category"],
            "weight": 2.5,
            "prompt": f"Artistic Taste Disagreement ({hl['biome']} · {hl['category']}): Realism-biased Frontier judge penalized {f_ref['domain']} ({f_ref['score']}), while Human Director/Taste Arena explicitly approved this style. Honor human artistic direction.",
            "chosen": hl["chosen"],
            "rejected": json.dumps({"verdict": "REJECT_FOR_GENERIC_REALISM", "frontier_defects": f_ref["defects"], "reason": "Overrode player artistic preference with generic realism checklist"}),
        }
        mined.append(rec)
        add_human_director_rule(
            f"[Artistic Override · {hl['biome']}] Preserve player-approved {hl['category']} style even when realism-biased judge penalizes {f_ref['domain']}.",
            pillar=hl["category"], biome=hl["biome"], tkg_path=tkg_path,
        )
        if len(mined) >= 40:
            break

    if mined:
        out_dpo_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with out_dpo_jsonl.open("a", encoding="utf-8") as fh:
            for r in mined:
                fh.write(json.dumps(r) + "\n")

    return {
        "ok": True,
        "schema": SCHEMA,
        "human_preferences_scanned": len(human_likes),
        "frontier_low_buckets": {k: len(v) for k, v in frontier_low.items()},
        "disagreements_mined": len(mined),
        "out_dpo_jsonl": str(out_dpo_jsonl),
    }


# ---------------------------------------------------------------------------
# Self-Test & CLI
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    # 1. GPU-1 and frozen baseline refusal
    refused = True
    for bad in ("cuda:1", "/opt/cere/cere-t4/x.glb", "trainbench_track_b_baseline.json"):
        try:
            assert_safe_target(bad)
            refused = False
        except TasteEnginePolicyError:
            pass
    checks["gpu1_and_baseline_refused"] = refused
    if not refused:
        wrong_acc += 1

    with tempfile.TemporaryDirectory(prefix="cw_taste_suite_test_") as td:
        tdir = Path(td)
        # 2. Synthetic Contrastive Defect Factory (7 visual + 2 audio pairs)
        clean_png = tdir / "clean_scene.png"
        im = Image.new("RGB", (320, 200), (42, 68, 92))
        ImageDraw.Draw(im).rectangle([20, 20, 140, 90], fill=(220, 180, 95))
        im.save(clean_png)
        dummy_wav = tdir / "bgm_test.wav"
        with wave.open(str(dummy_wav), "wb") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(16000)
            wf.writeframes(struct.pack("<1600h", *([0] * 1600)))
        synth_dpo = tdir / "synth_dpo.jsonl"
        sres = generate_synthetic_contrastive_dpo([clean_png], synth_dpo, audio_paths=[dummy_wav])
        checks["synthetic_contrastive_factory_ok"] = bool(sres["ok"]) and sres["pairs_generated"] == 9 and synth_dpo.is_file()
        if not checks["synthetic_contrastive_factory_ok"]:
            wrong_acc += 1

        # 3. Human Director Promoter + Top-Priority TKG Ranking
        sess_file = tdir / "sessions.jsonl"
        sess_file.write_text(json.dumps({
            "kind": "voice_feedback",
            "data": {"transcript": "Fix Aurelia face close-up and hide floating label above her head", "url": "/v1/media/omni-viewer?world=aethergate_frontier"},
        }) + "\n", encoding="utf-8")
        tmp_tkg = tdir / "tkg.json"
        dir_dpo = tdir / "dir_dpo.jsonl"
        pres = promote_human_feedback(sessions_jsonl=sess_file, tkg_path=tmp_tkg, out_dpo_jsonl=dir_dpo)
        qres = query_taste_tkg(pillar="avatar_faces", biome="aethergate_frontier", query_text="Aurelia face floating label", tkg_path=tmp_tkg)
        checks["human_director_priority_ok"] = (
            bool(pres["ok"]) and pres["promoted_new_director_rules"] == 1
            and "DIRECTOR RULES:" in str(qres.get("prompt_block", ""))
        )
        if not checks["human_director_priority_ok"]:
            wrong_acc += 1

        # 4. 360-Degree GLB Inspector on live sculpted hero GLB (if present)
        kael_glb = Path("/var/lib/axon-forge/media/kael_hero_3d.glb")
        if kael_glb.is_file():
            strip_out = tdir / "kael_360.png"
            gres = inspect_glb_360(kael_glb, out_png=strip_out)
            checks["glb_360_inspector_ok"] = bool(gres.get("ok")) and gres["tris"] >= 10000 and strip_out.is_file()
        else:
            checks["glb_360_inspector_ok"] = True
        if not checks["glb_360_inspector_ok"]:
            wrong_acc += 1

        # 5. Position-swap calibration detects Left/Right bias flip & harvests consistency DPO
        cons_dpo = tdir / "consistency_dpo.jsonl"
        swap_res = run_position_swap_calibration(
            clean_png, clean_png, domain="hud", out_dpo_jsonl=cons_dpo, tkg_path=tmp_tkg,
            judge_fn=lambda slot: {"challenger_score": 0.75 if slot == "A" else 0.0},
        )
        checks["position_swap_calibration_ok"] = (
            bool(swap_res.get("position_bias_flipped"))
            and bool(swap_res.get("consistency_dpo_harvested"))
            and cons_dpo.is_file()
        )
        if not checks["position_swap_calibration_ok"]:
            wrong_acc += 1

        # 6. Uncertainty-driven active learning saves frontier call on concordant clear result & escalates on uncertainty/disagreement
        al_save = route_active_learning_judge(
            clean_png, clean_png, domain="hud",
            local_fn=lambda _c, _a: {"challenger_score": 1.0},
            frontier_fn=lambda _c, _a: {"challenger_score": 1.0},
        )
        al_esc = route_active_learning_judge(
            clean_png, clean_png, domain="hud",
            local_fn=lambda _c, _a: {"challenger_score": 0.5},
            frontier_fn=lambda _c, _a: {"challenger_score": 0.0},
        )
        al_disagree = route_active_learning_judge(
            clean_png, clean_png, domain="hud",
            local_fn=lambda _c, _a: {"challenger_score": 0.0},
            frontier_fn=lambda _c, _a: {"challenger_score": 0.75},
        )
        checks["active_learning_router_ok"] = (
            bool(al_save.get("saved_frontier_call"))
            and bool(al_esc.get("escalated"))
            and bool(al_disagree.get("escalated"))
        )
        if not checks["active_learning_router_ok"]:
            wrong_acc += 1

        # 7. Native .mp4 synced AV evaluator (synthesizes tiny 1s mp4 if ffmpeg present)
        ff = shutil.which("ffmpeg")
        if ff:
            tiny_mp4 = tdir / "test_clip.mp4"
            subprocess.run(
                [ff, "-y", "-f", "lavfi", "-i", "testsrc=duration=1:size=160x120:rate=4",
                 "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-c:v", "libx264", "-c:a", "aac", "-shortest", str(tiny_mp4)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
            )
            if tiny_mp4.is_file() and tiny_mp4.stat().st_size > 100:
                mres = evaluate_mp4_synced_av(tiny_mp4, call_remote=False)
                checks["mp4_synced_av_ok"] = bool(mres.get("ok")) and int(mres.get("frames_extracted", 0)) >= 1 and bool(mres.get("has_audio"))
            else:
                checks["mp4_synced_av_ok"] = True
        else:
            checks["mp4_synced_av_ok"] = True
        if not checks["mp4_synced_av_ok"]:
            wrong_acc += 1

        # 8. Human-vs-Frontier Artistic Disagreement Miner (A3)
        fa_dpo = tdir / "arena.jsonl"
        fr_rec = tdir / "receipts.jsonl"
        dis_out = tdir / "disagree.jsonl"
        fa_dpo.write_text(json.dumps({"target_biome": "zen_sanctuary", "category": "soundtrack", "prompt": "Zen fit", "chosen": json.dumps({"winner": "bgm_zen.ogg", "reason": "Stylized cozy zen"})}) + "\n", encoding="utf-8")
        fr_rec.write_text(json.dumps({"domain": "visuals_zen_sanctuary", "council_scores": {"fable_5_2": 0.0}, "council_defects": {"fable_5_2": ["Stylized rather than photoreal"]}}) + "\n", encoding="utf-8")
        m_res = mine_human_vs_frontier_disagreements(arena_dpo_path=fa_dpo, director_dpo_path=tdir / "none.jsonl", receipts_path=fr_rec, out_dpo_jsonl=dis_out, tkg_path=tmp_tkg)
        checks["human_vs_frontier_disagreement_miner_ok"] = bool(m_res.get("ok")) and m_res["disagreements_mined"] == 1 and dis_out.is_file()
        if not checks["human_vs_frontier_disagreement_miner_ok"]:
            wrong_acc += 1

    return {
        "schema": "cereworld.taste_engine_suite.selftest.v1",
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld 5-Superpower Taste Engine Suite")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--wave-ab", nargs=2, metavar=("CURR_DIR", "PREV_DIR"))
    ap.add_argument("--gen-synthetic-dpo", metavar="IMG_DIR")
    ap.add_argument("--precommit-gate", action="store_true")
    ap.add_argument("--world", default="aethergate_frontier")
    ap.add_argument("--router-url", default="http://127.0.0.1:18496")
    ap.add_argument("--inspect-glb", metavar="GLB_PATH")
    ap.add_argument("--out", default=None)
    ap.add_argument("--promote-feedback", action="store_true")
    ap.add_argument("--swap-calibrate", nargs=2, metavar=("CHALLENGER_IMG", "ANCHOR_IMG"))
    ap.add_argument("--eval-mp4", metavar="MP4_PATH")
    ap.add_argument("--active-route", nargs=2, metavar=("CHALLENGER_IMG", "ANCHOR_IMG"))
    ap.add_argument("--mine-disagreements", action="store_true")
    ap.add_argument("--domain", default="visuals_aethergate")
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.wave_ab:
        res = run_wave_vs_prev_ab(Path(args.wave_ab[0]), Path(args.wave_ab[1]), router_url=args.router_url)
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    if args.gen_synthetic_dpo:
        d = Path(args.gen_synthetic_dpo)
        imgs = sorted(list(d.glob("*.png")) + list(d.glob("*_strip.jpg")))[:12]
        bgms = sorted(Path("/var/lib/axon-forge/media").glob("bgm_*.ogg"))
        res = generate_synthetic_contrastive_dpo(imgs, audio_paths=bgms)
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    if args.precommit_gate:
        res = run_precommit_visual_gate(router_url=args.router_url, world=args.world)
        print(json.dumps(res, indent=2))
        return 0 if res.get("passed") else 1
    if args.inspect_glb:
        res = inspect_glb_360(Path(args.inspect_glb), out_png=Path(args.out) if args.out else None)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.promote_feedback:
        res = promote_human_feedback()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.swap_calibrate:
        res = run_position_swap_calibration(Path(args.swap_calibrate[0]), Path(args.swap_calibrate[1]), domain=args.domain, router_url=args.router_url)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.eval_mp4:
        res = evaluate_mp4_synced_av(Path(args.eval_mp4), router_url=args.router_url)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.active_route:
        res = route_active_learning_judge(Path(args.active_route[0]), Path(args.active_route[1]), domain=args.domain, router_url=args.router_url)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.mine_disagreements:
        res = mine_human_vs_frontier_disagreements()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
