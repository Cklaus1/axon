#!/usr/bin/env python3
"""CereWorld 5D Taste Probes — grounded pixel/engine/audio metrics.

Five probes: UX WCAG contrast, lighting/material coherence, spatial 3D,
kinesthetic game feel, and cross-modal audio-visual cohesion. Zero LLM guessing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np

SCHEMA = "cereworld.5d_taste_probes.v1"

# ---------------------------------------------------------------------------
# Safety
# ---------------------------------------------------------------------------

FORBIDDEN_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", "prod-t4", ":18307", ":18308",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})


class SafetyPolicyError(PermissionError):
    """Raised on GPU-1 token or frozen-baseline violation."""


def assert_safe_target(target: Any, ctx: str = "target") -> str:
    text = str(target or "")
    low = text.lower()
    for tok in FORBIDDEN_TOKENS:
        if tok in low:
            raise SafetyPolicyError(f"Denied GPU-1 token {tok!r} in {ctx}: {text!r}")
    name = Path(text).name if text else ""
    if name in FROZEN_BASELINES:
        raise SafetyPolicyError(f"Denied frozen baseline {text!r}")
    return text


# ---------------------------------------------------------------------------
# WCAG helpers
# ---------------------------------------------------------------------------

def _srgb_to_linear(c: float) -> float:
    c /= 255.0
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _relative_luminance(r: float, g: float, b: float) -> float:
    return 0.2126 * _srgb_to_linear(r) + 0.7152 * _srgb_to_linear(g) + 0.0722 * _srgb_to_linear(b)


def _contrast_ratio(l1: float, l2: float) -> float:
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def _load_image(png_bytes_or_path: Any) -> np.ndarray:
    """Load image via PIL, return uint8 RGB numpy array."""
    from PIL import Image
    import io
    if isinstance(png_bytes_or_path, (bytes, bytearray)):
        img = Image.open(io.BytesIO(png_bytes_or_path))
    else:
        p = assert_safe_target(png_bytes_or_path, "image_path")
        img = Image.open(p)
    return np.array(img.convert("RGB"), dtype=np.uint8)

# ---------------------------------------------------------------------------
# Probe 5 — UX & Player Flow WCAG Pixel-Contrast Probe
# ---------------------------------------------------------------------------

def probe_ux_wcag_contrast(
    png_bytes_or_path: Any,
    hud_boxes: list[dict[str, Any]],
    ftue_s: Optional[float] = None,
    overlap_count: int = 0,
) -> dict[str, Any]:
    """WCAG 2.1 contrast for each HUD element box against rendered pixels."""
    arr = _load_image(png_bytes_or_path)
    h_img, w_img, _ = arr.shape
    defects: list[str] = []
    ratios: list[float] = []

    for box in hud_boxes:
        bx = int(box.get("x", 0))
        by = int(box.get("y", 0))
        bw = int(box.get("w", 10))
        bh = int(box.get("h", 10))
        fg = box.get("fg_rgb", (255, 255, 255))
        if not isinstance(fg, (list, tuple)) or len(fg) < 3:
            continue
        # Clamp crop region
        x0, y0 = max(0, bx), max(0, by)
        x1, y1 = min(w_img, bx + bw), min(h_img, by + bh)
        if x0 >= x1 or y0 >= y1:
            defects.append(f"box_{box.get('id','?')}: empty crop region")
            ratios.append(0.0)
            continue
        crop = arr[y0:y1, x0:x1, :]
        # Median background luminance per pixel
        med_r = float(np.median(crop[:, :, 0]))
        med_g = float(np.median(crop[:, :, 1]))
        med_b = float(np.median(crop[:, :, 2]))
        bg_lum = _relative_luminance(med_r, med_g, med_b)
        fg_lum = _relative_luminance(float(fg[0]), float(fg[1]), float(fg[2]))
        cr = _contrast_ratio(fg_lum, bg_lum)
        ratios.append(cr)
        if cr < 3.0:
            defects.append(
                f"box_{box.get('id','?')}: contrast_ratio={cr:.2f} < 3.0 (WCAG fail)"
            )

    if overlap_count > 0:
        defects.append(f"overlap_count={overlap_count}: prop/HUD overlap detected")

    n = max(len(ratios), 1)
    min_cr = min(ratios) if ratios else 0.0
    mean_cr = sum(ratios) / n if ratios else 0.0
    # Normalized legibility: 0..1 (1.0 at ratio >= 7.0 AAA)
    hud_legibility_01 = min(mean_cr / 7.0, 1.0)
    # UX flow score 0..10
    ux_flow_10 = round(hud_legibility_01 * 10.0, 2)

    return {
        "min_contrast_ratio": round(min_cr, 3),
        "mean_contrast_ratio": round(mean_cr, 3),
        "hud_legibility_01": round(hud_legibility_01, 4),
        "ux_flow_10": ux_flow_10,
        "defects": defects,
        "ftue_s": ftue_s,
        "overlap_count": overlap_count,
    }



# ---------------------------------------------------------------------------
# Probe 2 — Lighting & Material Coherence Probe
# ---------------------------------------------------------------------------

DEFAULT_AAA_GENRE_TARGETS_PATH = Path("/var/lib/axon-forge/telemetry/aaa_multimodal_genre_targets.json")
BIOME_TO_AAA_GENRE: dict[str, str] = {
    "aethergate_frontier": "high_fantasy_rpg",
    "zen_sanctuary": "cozy_ghibli_zen",
    "sunset_speedway": "arcade_motorsport",
    "obsidian_arena": "boss_dark_rpg",
    "neon_harbor": "scifi_cyberpunk",
    "sunken_catacombs": "horror_dungeon",
    "taste_arena": "arcade_minigame",
}


def load_aaa_genre_targets(
    biome_or_genre: str = "",
    *,
    targets_path: Path = DEFAULT_AAA_GENRE_TARGETS_PATH,
) -> dict[str, Any]:
    """Load empirical per-genre AAA visual/squint/motion/audio bands if calibrated."""
    if not targets_path.is_file():
        return {}
    try:
        data = json.loads(targets_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    by_genre = data.get("by_genre") or {}
    key = str(biome_or_genre or "").strip().lower()
    genre = BIOME_TO_AAA_GENRE.get(key, key)
    if genre and isinstance(by_genre.get(genre), dict):
        return dict(by_genre[genre])
    if isinstance(data.get("global_aaa"), dict):
        return dict(data["global_aaa"])
    return {}


def probe_lighting_materials(
    png_bytes_or_path: Any,
    engine_materials: Optional[dict[str, Any]] = None,
    *,
    biome_or_genre: str = "",
) -> dict[str, Any]:
    """Pixel luminance histogram + sky/horizon color harmony + PBR roughness coherence."""
    arr = _load_image(png_bytes_or_path).astype(np.float32)
    h, w, _ = arr.shape
    # Exclude top/bottom 8% HUD edges for scene histogram
    y0, y1 = max(0, int(h * 0.08)), max(1, int(h * 0.92))
    scene = arr[y0:y1, :, :]
    luma = 0.2126 * scene[:, :, 0] + 0.7152 * scene[:, :, 1] + 0.0722 * scene[:, :, 2]

    crushed_black_pct = float((luma < 12.0).mean() * 100.0)
    clipped_white_pct = float((luma > 246.0).mean() * 100.0)
    p05, p95 = float(np.percentile(luma, 5)), float(np.percentile(luma, 95))
    dynamic_spread = max(0.0, p95 - p05)

    sky_strip = arr[: max(1, int(h * 0.14)), :, :].mean(axis=(0, 1))
    hor_strip = arr[int(h * 0.30) : max(int(h * 0.30) + 1, int(h * 0.44)), :, :].mean(axis=(0, 1))
    sky_horizon_delta = float(np.linalg.norm(sky_strip - hor_strip))

    aaa_band = load_aaa_genre_targets(biome_or_genre) if biome_or_genre else {}
    max_crushed = 10.0
    max_clipped = 14.0
    min_spread = 75.0
    if aaa_band:
        cb_p90 = aaa_band.get("crushed_black_pct", {}).get("p90")
        cw_p90 = aaa_band.get("clipped_white_pct", {}).get("p90")
        ds_p10 = aaa_band.get("dynamic_spread_luma", {}).get("p10")
        if isinstance(cb_p90, (int, float)):
            max_crushed = max(6.0, min(18.0, float(cb_p90) + 4.0))
        if isinstance(cw_p90, (int, float)):
            max_clipped = max(8.0, min(20.0, float(cw_p90) + 5.0))
        if isinstance(ds_p10, (int, float)):
            min_spread = max(60.0, min(95.0, float(ds_p10)))

    defects: list[str] = []
    score = 9.2
    if crushed_black_pct > max_crushed:
        score -= min(3.5, (crushed_black_pct - max_crushed) * 0.18)
        defects.append(f"Crushed shadows ({crushed_black_pct:.1f}% pixels luma < 12, target <= {max_crushed:.1f}%)")
    if clipped_white_pct > max_clipped:
        score -= min(2.5, (clipped_white_pct - max_clipped) * 0.12)
        defects.append(f"Blown highlights ({clipped_white_pct:.1f}% pixels luma > 246, target <= {max_clipped:.1f}%)")
    if dynamic_spread < min_spread:
        score -= min(2.5, (min_spread - dynamic_spread) * 0.05)
        defects.append(f"Flat lighting dynamic range (p95-p05={dynamic_spread:.1f} < {min_spread:.1f})")

    em = engine_materials or {}
    r_mis = float(em.get("roughness_mismatch", 0.0) or 0.0)
    shadow_casters = int(em.get("shadow_caster_count", 1) or 0)
    if r_mis > 0.32:
        score -= min(2.0, (r_mis - 0.32) * 4.5)
        defects.append(f"PBR roughness clash between sculpted GLBs and procedural props (delta={r_mis:.2f})")
    if engine_materials is not None and shadow_casters <= 0:
        score -= 1.8
        defects.append("Zero real-time shadow casters active in scene")

    return {
        "crushed_black_pct": round(crushed_black_pct, 2),
        "clipped_white_pct": round(clipped_white_pct, 2),
        "dynamic_spread_luma": round(dynamic_spread, 1),
        "sky_horizon_delta_rgb": round(sky_horizon_delta, 1),
        "roughness_mismatch": round(r_mis, 3),
        "shadow_caster_count": shadow_casters,
        "lighting_material_10": round(max(0.0, min(10.0, score)), 2),
        "defects": defects,
    }


# ---------------------------------------------------------------------------
# Probe 1 — 3D Spatial & Composition Probe
# ---------------------------------------------------------------------------

def probe_spatial_3d(engine_spatial: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Ground-contact gaps, landmark top-of-frame NDC clipping, and scale harmony."""
    sp = engine_spatial or {}
    gaps = sp.get("ground_gaps") or {}
    tops = sp.get("landmark_top_ndc_y") or {}
    scales = sp.get("prop_scale_ratios") or {}

    defects: list[str] = []
    score = 9.4
    max_gap = 0.0
    for name, gap in gaps.items():
        try:
            g = abs(float(gap))
        except (TypeError, ValueError):
            continue
        max_gap = max(max_gap, g)
        if g > 0.12:
            score -= min(2.5, (g - 0.12) * 6.0)
            defects.append(f"Floating/sinking entity '{name}' (ground gap={g:.2f}m > 0.12m)")

    clipped_landmarks: list[str] = []
    for lname, ndc_y in tops.items():
        try:
            ny = float(ndc_y)
        except (TypeError, ValueError):
            continue
        if ny > 0.96:
            clipped_landmarks.append(lname)
            score -= 1.4
            defects.append(f"Hero landmark '{lname}' clipped at top of viewport (ndc_y={ny:.2f} > 0.96)")

    for sname, ratio in scales.items():
        try:
            rv = float(ratio)
        except (TypeError, ValueError):
            continue
        if rv < 0.35 or rv > 3.5:
            score -= 1.0
            defects.append(f"Out-of-scale proportion '{sname}' (ratio={rv:.2f})")

    return {
        "max_ground_gap_m": round(max_gap, 3),
        "clipped_landmarks": clipped_landmarks,
        "spatial_3d_10": round(max(0.0, min(10.0, score)), 2),
        "defects": defects,
    }


# ---------------------------------------------------------------------------
# Probe 3 — Kinesthetic "Game Feel" Probe
# ---------------------------------------------------------------------------

def probe_kinesthetics(
    engine_kinesthetics: Optional[dict[str, Any]] = None,
    vjepa_motion_100: Optional[float] = None,
) -> dict[str, Any]:
    """Combines Three.js foot-slide/latency/recoil/drift telemetry with V-JEPA 2 motion."""
    ek = engine_kinesthetics or {}
    defects: list[str] = []
    score = 9.2

    foot_slide = float(ek.get("foot_slide_m", 0.0) or 0.0)
    if foot_slide > 0.15:
        score -= min(2.5, (foot_slide - 0.15) * 6.0)
        defects.append(f"Visible character foot-sliding ({foot_slide:.2f}m > 0.15m)")

    lat_ms = ek.get("input_to_vfx_ms")
    if lat_ms is not None and float(lat_ms) > 80.0:
        score -= min(2.5, (float(lat_ms) - 80.0) * 0.03)
        defects.append(f"Sluggish input-to-VFX response ({float(lat_ms):.1f}ms > 80ms)")

    if vjepa_motion_100 is not None:
        vm = float(vjepa_motion_100)
        if vm < 75.0:
            score -= min(3.5, (75.0 - vm) * 0.18)
            defects.append(f"Low temporal motion energy (V-JEPA 2={vm:.1f}/100 < 75.0)")
        elif vm >= 82.0:
            score += 0.4

    return {
        "foot_slide_m": round(foot_slide, 3),
        "input_to_vfx_ms": round(float(lat_ms), 1) if lat_ms is not None else None,
        "boss_recoil_active": bool(ek.get("boss_recoil_active", False)),
        "camera_drift_deg": round(float(ek.get("camera_drift_deg", 0.0) or 0.0), 2),
        "vjepa_motion_100": round(float(vjepa_motion_100), 1) if vjepa_motion_100 is not None else None,
        "kinesthetic_feel_10": round(max(0.0, min(10.0, score)), 2),
        "defects": defects,
    }


# ---------------------------------------------------------------------------
# Probe 4 — Cross-Modal Audio-Visual Cohesion Probe
# ---------------------------------------------------------------------------

def probe_av_cohesion(
    audio_taste_res: Optional[dict[str, Any]] = None,
    av_omni_score: Optional[float] = None,
) -> dict[str, Any]:
    """Combines 4 musicality subscores + DSP seam/clipping + Qwen2.5-Omni AV mood match."""
    ar = audio_taste_res or {}
    subs = ar.get("musicality_subscores") or {}
    dsp = ar.get("dsp") or {}
    defects: list[str] = []

    vals = [float(subs[k]) for k in ("melody_progression", "seamless_looping", "dynamic_range", "instrument_realism") if k in subs]
    base_10 = (sum(vals) / len(vals)) if vals else (float(ar.get("taste_score", 82.0)) / 10.0)

    if av_omni_score is not None:
        av_10 = 0.55 * float(av_omni_score) + 0.45 * base_10
    else:
        omni_av = (ar.get("omni_critique") or {}).get("av_cohesion") if isinstance(ar.get("omni_critique"), dict) else None
        av_10 = (0.55 * float(omni_av) + 0.45 * base_10) if omni_av is not None else base_10

    seam_db = float(dsp.get("loop_seam_db", 0.0) or 0.0)
    clipped = int(dsp.get("clipped_samples", 0) or 0)
    if seam_db > 3.0:
        defects.append(f"Audible music loop seam ({seam_db:.1f} dB > 3.0 dB)")
    if clipped > 0:
        defects.append(f"Digital audio clipping ({clipped} samples)")
    for k in ("melody_progression", "seamless_looping", "dynamic_range", "instrument_realism"):
        if k in subs and float(subs[k]) < 7.5:
            defects.append(f"Music subscore {k}={float(subs[k]):.1f}/10 (<7.5)")

    return {
        "musicality_subscores": subs,
        "loop_seam_db": round(seam_db, 2),
        "clipped_samples": clipped,
        "av_cohesion_10": round(max(0.0, min(10.0, av_10)), 2),
        "defects": defects,
    }


# ---------------------------------------------------------------------------
# 6. Automated 160x90 Grayscale "Squint Test" (Value-Hierarchy & Silhouette)
# ---------------------------------------------------------------------------

def probe_squint_test_readability(image_path_or_bytes: Any) -> dict[str, Any]:
    """Shrink frame to 160x90 grayscale + squint blur to measure focal value hierarchy & clutter."""
    from PIL import Image, ImageFilter

    rgb = _load_image(image_path_or_bytes)
    gray = Image.fromarray(rgb, mode="RGB").convert("L")
    squint = gray.resize((160, 90), Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(radius=1.0))
    arr = np.asarray(squint, dtype=np.float32)

    # Center-focal hero/landmark band vs outer peripheral ring
    mask_c = np.zeros((90, 160), dtype=bool)
    mask_c[28:74, 42:118] = True
    center_px = arr[mask_c]
    outer_px = arr[~mask_c]

    fg_bg_sep = float(abs(float(np.median(center_px)) - float(np.median(outer_px))))
    center_spread = float(np.percentile(center_px, 90) - np.percentile(center_px, 10))

    # Simple Sobel-like gradient magnitude for saliency concentration vs visual clutter
    gx = np.abs(np.diff(arr, axis=1, prepend=arr[:, :1]))
    gy = np.abs(np.diff(arr, axis=0, prepend=arr[:1, :]))
    grad = np.sqrt(gx * gx + gy * gy)
    c_grad = float(grad[mask_c].mean())
    o_grad = float(grad[~mask_c].mean())
    saliency_ratio = c_grad / max(o_grad, 1.0)
    noisy_clutter_pct = float((grad[~mask_c] > 22.0).mean() * 100.0)

    defects: list[str] = []
    score = 9.0
    if fg_bg_sep < 12.0 and center_spread < 45.0:
        score -= 2.8
        defects.append(f"Squint test flat value hierarchy (fg_bg_sep={fg_bg_sep:.1f}, center_spread={center_spread:.1f} < 45)")
    if noisy_clutter_pct > 38.0 and saliency_ratio < 0.95:
        score -= 2.2
        defects.append(f"Squint test background clutter ({noisy_clutter_pct:.1f}% high-freq periphery, saliency_ratio={saliency_ratio:.2f})")
    if saliency_ratio >= 1.25 and center_spread >= 55.0:
        score += 0.6

    return {
        "squint_readability_10": round(max(1.0, min(10.0, score)), 2),
        "fg_bg_luma_separation": round(fg_bg_sep, 1),
        "center_value_spread": round(center_spread, 1),
        "saliency_focus_ratio": round(saliency_ratio, 2),
        "noisy_clutter_pct": round(noisy_clutter_pct, 1),
        "defects": defects,
    }


# ---------------------------------------------------------------------------
# Master 5D Grounded OmniWorld Taste Evaluator + Taste TKG Bridge
# ---------------------------------------------------------------------------

def evaluate_5d_taste(
    image_path_or_bytes: Any,
    *,
    engine_probes: Optional[dict[str, Any]] = None,
    audio_taste_res: Optional[dict[str, Any]] = None,
    vjepa_motion_100: Optional[float] = None,
    ftue_s: Optional[float] = None,
    overlap_count: int = 0,
    pillar: str = "",
    biome: str = "",
) -> dict[str, Any]:
    ep = engine_probes or {}
    hud_boxes = ep.get("hud_boxes") or []
    p5 = probe_ux_wcag_contrast(image_path_or_bytes, hud_boxes, ftue_s=ftue_s, overlap_count=overlap_count) if hud_boxes else {
        "min_contrast_ratio": 7.0, "mean_contrast_ratio": 7.0, "hud_legibility_01": 1.0,
        "ux_flow_10": 9.5 if overlap_count == 0 else max(4.0, 9.5 - overlap_count * 2.0),
        "defects": ([f"overlap_count={overlap_count}"] if overlap_count > 0 else []),
        "ftue_s": ftue_s, "overlap_count": overlap_count,
    }
    p2 = probe_lighting_materials(image_path_or_bytes, ep.get("materials"), biome_or_genre=biome)
    p1 = probe_spatial_3d(ep.get("spatial"))
    p3 = probe_kinesthetics(ep.get("kinesthetics"), vjepa_motion_100=vjepa_motion_100)
    p4 = probe_av_cohesion(audio_taste_res)
    p6 = probe_squint_test_readability(image_path_or_bytes)

    scores = {
        "spatial_3d": p1["spatial_3d_10"],
        "lighting_material": p2["lighting_material_10"],
        "kinesthetic_feel": p3["kinesthetic_feel_10"],
        "av_cohesion": p4["av_cohesion_10"],
        "ux_flow": p5["ux_flow_10"],
        "squint_readability": p6["squint_readability_10"],
    }
    scores["mean_10"] = round(sum(scores.values()) / float(len(scores)), 2)

    slot_readings: dict[str, float] = {
        "overlap_count": float(overlap_count),
        "hud_legibility": float(p5["hud_legibility_01"]),
        "loop_seam_db": float(p4["loop_seam_db"]),
        "clipping_events": float(p4["clipped_samples"]),
    }
    if vjepa_motion_100 is not None:
        slot_readings["vjepa_motion_100"] = float(vjepa_motion_100)
    if audio_taste_res and "clap_margin" in audio_taste_res:
        slot_readings["clap_margin"] = float(audio_taste_res["clap_margin"])

    measured_defects = (p1["defects"] + p2["defects"] + p3["defects"] + p4["defects"] + p5["defects"] + p6["defects"])[:12]

    tkg_block = ""
    try:
        from cereworld_taste_tkg import query_taste_tkg  # type: ignore[import-not-found]
        tkg = query_taste_tkg(
            pillar=pillar,
            biome=biome,
            slot_readings=slot_readings,
            query_text=" ".join(measured_defects[:4]),
            top_k=5,
        )
        tkg_block = str(tkg.get("prompt_block") or "")
    except Exception:
        tkg_block = ""

    return {
        "ok": True,
        "schema": SCHEMA,
        "scores_10": scores,
        "probes": {
            "spatial_3d": p1,
            "lighting_material": p2,
            "kinesthetic_feel": p3,
            "av_cohesion": p4,
            "ux_flow": p5,
            "squint_test": p6,
        },
        "slot_readings": slot_readings,
        "measured_defects": measured_defects,
        "tkg_prompt_block": tkg_block,
    }


def run_self_test() -> dict[str, Any]:
    from PIL import Image
    import io

    wrong_acc = 0
    checks: dict[str, bool] = {}

    # 1. GPU-1 and frozen baseline refusal
    refused = True
    for bad in ("cuda:1", "/opt/cere/cere-t4/a.png", "trainbench_baseline.json"):
        try:
            assert_safe_target(bad)
            refused = False
        except SafetyPolicyError:
            pass
    checks["gpu1_and_baseline_refused"] = refused
    if not refused:
        wrong_acc += 1

    # 2. Low-contrast vs high-contrast WCAG probe detection
    im_pale = Image.new("RGB", (200, 120), (242, 238, 224))
    buf_pale = io.BytesIO(); im_pale.save(buf_pale, format="PNG")
    low_c = probe_ux_wcag_contrast(buf_pale.getvalue(), [{"id": "sky_lbl", "x": 10, "y": 10, "w": 60, "h": 20, "fg_rgb": (253, 230, 138)}])
    im_dark = Image.new("RGB", (200, 120), (8, 14, 26))
    buf_dark = io.BytesIO(); im_dark.save(buf_dark, format="PNG")
    hi_c = probe_ux_wcag_contrast(buf_dark.getvalue(), [{"id": "pill_lbl", "x": 10, "y": 10, "w": 60, "h": 20, "fg_rgb": (253, 230, 138)}])
    checks["wcag_contrast_distinguishes_pale_vs_dark"] = (
        low_c["min_contrast_ratio"] < 2.0 and bool(low_c["defects"])
        and hi_c["min_contrast_ratio"] > 10.0 and not hi_c["defects"]
    )
    if not checks["wcag_contrast_distinguishes_pale_vs_dark"]:
        wrong_acc += 1

    # 3. Crushed black + spatial floating/clipped roof detection
    im_blk = Image.new("RGB", (128, 128), (4, 4, 6))
    buf_blk = io.BytesIO(); im_blk.save(buf_blk, format="PNG")
    lm = probe_lighting_materials(buf_blk.getvalue(), {"roughness_mismatch": 0.5, "shadow_caster_count": 0})
    sp = probe_spatial_3d({"ground_gaps": {"hero": 0.42}, "landmark_top_ndc_y": {"castle": 1.04}})
    checks["lighting_and_spatial_defects_caught"] = (
        lm["crushed_black_pct"] > 90.0 and len(lm["defects"]) >= 3
        and sp["max_ground_gap_m"] > 0.4 and "castle" in sp["clipped_landmarks"]
    )
    if not checks["lighting_and_spatial_defects_caught"]:
        wrong_acc += 1

    # 4. Full evaluate_5d_taste + Taste TKG integration
    full = evaluate_5d_taste(
        buf_dark.getvalue(),
        engine_probes={
            "hud_boxes": [{"id": "hudHp", "x": 10, "y": 10, "w": 60, "h": 20, "fg_rgb": (255, 255, 255)}],
            "spatial": {"ground_gaps": {"kael": 0.01}, "landmark_top_ndc_y": {"pagoda": 0.82}},
            "materials": {"roughness_mismatch": 0.12, "shadow_caster_count": 6},
            "kinesthetics": {"foot_slide_m": 0.02, "input_to_vfx_ms": 14.0, "boss_recoil_active": True},
        },
        audio_taste_res={"taste_score": 88.0, "clap_margin": 0.18, "dsp": {"loop_seam_db": 1.2, "clipped_samples": 0}, "musicality_subscores": {"melody_progression": 8.4, "seamless_looping": 9.1, "dynamic_range": 8.8, "instrument_realism": 8.5}},
        vjepa_motion_100=84.0,
        ftue_s=9.8,
        overlap_count=0,
        pillar="hud",
        biome="aethergate_frontier",
    )
    checks["full_5d_and_tkg_ok"] = bool(full.get("ok")) and full["scores_10"]["mean_10"] > 6.5 and "[CEREWORLD TASTE TKG]" in full["tkg_prompt_block"] and "squint_readability" in full["scores_10"]
    if not checks["full_5d_and_tkg_ok"]:
        wrong_acc += 1

    # 5. Automated 160x90 Squint Test distinguishes clear focal silhouette from flat grey mud
    from PIL import ImageDraw
    im_flat = Image.new("RGB", (320, 180), (124, 124, 124))
    buf_flat = io.BytesIO(); im_flat.save(buf_flat, format="PNG")
    im_focal = Image.new("RGB", (320, 180), (32, 42, 60))
    ImageDraw.Draw(im_focal).ellipse([110, 52, 210, 142], fill=(245, 220, 140))
    buf_focal = io.BytesIO(); im_focal.save(buf_focal, format="PNG")
    sq_flat = probe_squint_test_readability(buf_flat.getvalue())
    sq_focal = probe_squint_test_readability(buf_focal.getvalue())
    checks["squint_test_readability_ok"] = (
        sq_focal["squint_readability_10"] > sq_flat["squint_readability_10"] + 1.5
        and bool(sq_flat["defects"]) and not sq_focal["defects"]
    )
    if not checks["squint_test_readability_ok"]:
        wrong_acc += 1

    return {
        "schema": "cereworld.5d_taste_probes.selftest.v1",
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld 5D Grounded OmniWorld Taste Probes")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
