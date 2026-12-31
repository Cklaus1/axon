#!/usr/bin/env python3
"""CereWorld Frontier Sensory Engine v4 (Breakthroughs 1-5).

Extends Sensory v2/v3 and `crates/axon-gfx/src/gbuffer3d.rs` with 5 frontier capabilities:
1. Emotion + Lip-Sync Driven Character-ROI (`extract_viseme_timeline`, `build_emotional_lipsync_roi_spec`)
2. Closed-Loop Self-Correcting Sensory Critic (`SensoryInferenceGuard`)
3. Persistent World-Space Surface State Atlas (`PersistentSurfaceStateAtlas`)
4. Stereo-Locked VR / WebXR Dual-Eye Disparity Warp (`warp_left_to_right_stereo_vr`)
5. Per-Material Semantic Lens Mixing, Detective Vision & Director Camera Lens
   (`compose_semantic_region_lenses`, `apply_detective_vision`, `compute_director_camera_lens`)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = "cereworld.sensory_v4.v1"

# ─── 1. Emotion + Lip-Sync Driven Character-ROI ───────────────────────────────

VISEME_SHAPES: dict[str, tuple[float, float]] = {
    # viseme: (jaw_open, lip_round)
    "REST": (0.04, 0.05),
    "MBP": (0.02, 0.08),
    "FV": (0.18, 0.12),
    "TH": (0.28, 0.14),
    "EE": (0.36, 0.10),
    "AA": (0.85, 0.25),
    "OO": (0.52, 0.92),
}

EMOTION_ACTING_RIGS: dict[str, dict[str, Any]] = {
    "calm": {"brow_tension": 0.15, "eye_widen": 0.10, "clause": "composed expression, steady calm gaze, relaxed jaw"},
    "guarded": {"brow_tension": 0.55, "eye_widen": 0.20, "clause": "guarded narrowed eyes, slight defensive frown, tense posture"},
    "cornered": {"brow_tension": 0.85, "eye_widen": 0.65, "clause": "cornered furrowed brow, tense widened eyes, slight sweat sheen, caught off-guard"},
    "shocked": {"brow_tension": 0.78, "eye_widen": 0.92, "clause": "shocked raised brows, wide startled eyes, sudden gasp"},
    "betrayed": {"brow_tension": 0.90, "eye_widen": 0.55, "clause": "stung betrayed glare, tightly clenched brow, glistening eyes"},
    "relieved": {"brow_tension": 0.12, "eye_widen": 0.22, "clause": "warm relieved exhale, softened eyes, genuine subtle smile"},
}


def extract_viseme_timeline(text: str, fps: float = 24.0) -> list[dict[str, Any]]:
    """Deterministic text-to-viseme timeline compatible with Kokoro-82M phoneme bursts."""
    cleaned = re.sub(r"[^a-zA-Z\s,.!?]", "", str(text or "")).lower()
    if not cleaned.strip():
        return [{"t_s": 0.0, "viseme": "REST", "jaw_open": 0.04, "lip_round": 0.05}]

    dt = 1.0 / max(1.0, float(fps))
    step_dt = max(dt, 0.065)
    timeline: list[dict[str, Any]] = []
    i = 0
    t = 0.0
    n = len(cleaned)
    while i < n:
        ch = cleaned[i]
        nxt = cleaned[i + 1] if i + 1 < n else ""
        if ch in " \t\n":
            vis = "REST"
            i += 1
        elif ch in ",.!?":
            vis = "REST"
            t += step_dt * 1.4
            i += 1
        elif ch == "t" and nxt == "h":
            vis = "TH"
            i += 2
        elif ch in "mbp":
            vis = "MBP"
            i += 1
        elif ch in "fv":
            vis = "FV"
            i += 1
        elif ch in "ouqw":
            vis = "OO"
            i += 1
        elif ch in "eiy":
            vis = "EE"
            i += 1
        elif ch in "a":
            vis = "AA"
            i += 1
        else:
            vis = "TH" if ch in "szdlnrt" else "AA"
            i += 1
        jaw, rnd = VISEME_SHAPES[vis]
        timeline.append({"t_s": round(t, 3), "viseme": vis, "jaw_open": jaw, "lip_round": rnd})
        t += step_dt
    return timeline


def build_emotional_lipsync_roi_spec(
    figure_id: str,
    dialogue_text: str,
    emotion: str = "calm",
    *,
    time_offset_s: float = 0.25,
) -> dict[str, Any]:
    """Combine CereLegends emotion state + active Kokoro viseme into a Character-ROI acting directive."""
    emo_key = str(emotion or "calm").strip().lower()
    rig = EMOTION_ACTING_RIGS.get(emo_key) or EMOTION_ACTING_RIGS["calm"]
    tl = extract_viseme_timeline(dialogue_text)
    active = tl[0]
    for item in tl:
        if item["t_s"] <= float(time_offset_s):
            active = item
        else:
            break
    vis = active["viseme"]
    mouth_desc = {
        "REST": "lips gently closed",
        "MBP": "lips pressed together mid-syllable",
        "FV": "upper teeth touching lower lip mid-speech",
        "TH": "lips slightly parted speaking cleanly",
        "EE": "lips drawn slightly wide mid-word",
        "AA": "mouth naturally open mid-vowel speech",
        "OO": "lips rounded speaking clearly",
    }[vis]
    return {
        "figure_id": figure_id,
        "emotion": emo_key if emo_key in EMOTION_ACTING_RIGS else "calm",
        "brow_tension": rig["brow_tension"],
        "eye_widen": rig["eye_widen"],
        "mouth_viseme": vis,
        "jaw_open": active["jaw_open"],
        "lip_round": active["lip_round"],
        "timeline_frames": len(tl),
        "acting_prompt_clause": f"{rig['clause']}, {mouth_desc}",
    }


# ─── 2. Closed-Loop Self-Correcting Sensory Critic (Inference Guard) ──────────

class SensoryInferenceGuard:
    """Fast < 10 ms inline critic rejecting edge-drift, hallucinated ponds, or chroma spikes before display."""

    def __init__(
        self,
        *,
        min_edge_corr: float = 0.22,
        max_water_hallucination: float = 0.14,
        max_chroma_spike: float = 0.42,
        dpo_log_path: Path | str | None = None,
    ):
        self.min_edge_corr = float(min_edge_corr)
        self.max_water_hallucination = float(max_water_hallucination)
        self.max_chroma_spike = float(max_chroma_spike)
        self.dpo_log_path = Path(dpo_log_path) if dpo_log_path else None

    @staticmethod
    def _sobel_edge_corr(raw_rgb: np.ndarray, sens_rgb: np.ndarray) -> float:
        a = raw_rgb.astype(np.float32).mean(axis=2)
        b = sens_rgb.astype(np.float32).mean(axis=2)
        ea = np.abs(np.diff(a, axis=1, prepend=a[:, :1])) + np.abs(np.diff(a, axis=0, prepend=a[:1, :]))
        eb = np.abs(np.diff(b, axis=1, prepend=b[:, :1])) + np.abs(np.diff(b, axis=0, prepend=b[:1, :]))
        ea -= ea.mean()
        eb -= eb.mean()
        den = float(np.sqrt((ea * ea).sum() * (eb * eb).sum()) + 1e-8)
        return float(np.clip((ea * eb).sum() / den, -1.0, 1.0))

    def evaluate(
        self,
        raw_rgb: np.ndarray,
        sensory_rgb: np.ndarray,
        material_id_rgba: np.ndarray | None = None,
        *,
        world_id: str = "unknown",
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        raw = np.asarray(raw_rgb, dtype=np.uint8)
        sens = np.asarray(sensory_rgb, dtype=np.uint8)
        if raw.shape != sens.shape:
            raise ValueError(f"raw {raw.shape} != sensory {sens.shape}")

        ec = self._sobel_edge_corr(raw, sens)

        # Hallucinated water check on lower 60% ground region when material_id declares < 5% water
        H = raw.shape[0]
        g0 = int(H * 0.40)
        s_gnd = sens[g0:].astype(np.float32) / 255.0
        r_gnd = raw[g0:].astype(np.float32) / 255.0
        sens_blue_dom = float(np.mean((s_gnd[:, :, 2] > s_gnd[:, :, 0] + 0.14) & (s_gnd[:, :, 2] > s_gnd[:, :, 1] + 0.06)))
        raw_blue_dom = float(np.mean((r_gnd[:, :, 2] > r_gnd[:, :, 0] + 0.14) & (r_gnd[:, :, 2] > r_gnd[:, :, 1] + 0.06)))
        declared_water = 0.0
        if material_id_rgba is not None:
            mat_gnd = np.asarray(material_id_rgba[g0:], dtype=np.uint8)
            is_w = (mat_gnd[:, :, 2] >= 200) & (mat_gnd[:, :, 0] <= 65)
            declared_water = float(np.mean(is_w))
        hall_water = max(0.0, sens_blue_dom - max(raw_blue_dom, declared_water)) if declared_water < 0.05 else 0.0

        # Chroma explosion check (clipped neon artifacting)
        sf = sens.astype(np.float32) / 255.0
        chroma = sf.max(axis=2) - sf.min(axis=2)
        chroma_spike = float(np.mean(chroma > 0.88))

        reasons: list[str] = []
        if ec < self.min_edge_corr:
            reasons.append(f"edge_corr_low:{ec:.3f}<{self.min_edge_corr}")
        if hall_water > self.max_water_hallucination:
            reasons.append(f"hallucinated_water:{hall_water:.3f}>{self.max_water_hallucination}")
        if chroma_spike > self.max_chroma_spike:
            reasons.append(f"chroma_spike:{chroma_spike:.3f}>{self.max_chroma_spike}")

        verdict = "REROLL_LOWER_STRENGTH" if reasons else "ACCEPT"
        rec_delta = -0.12 if reasons else 0.0
        out = {
            "verdict": verdict,
            "recommended_strength_delta": rec_delta,
            "edge_corr": round(ec, 4),
            "hallucinated_water_delta": round(hall_water, 4),
            "chroma_spike": round(chroma_spike, 4),
            "guard_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "reasons": reasons,
        }
        if reasons and self.dpo_log_path is not None:
            self.dpo_log_path.parent.mkdir(parents=True, exist_ok=True)
            rec = {"schema": f"{SCHEMA}.guard_rejection", "world_id": world_id, **out}
            with self.dpo_log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
        return out


# ─── 3. Persistent World-Space Surface State Atlas ────────────────────────────

class PersistentSurfaceStateAtlas:
    """Tracks [wetness, snow_depth, scorch_scars, tire_rubber] in world space across a personal campaign."""

    def __init__(self, world_id: str, grid_size: int = 256, world_radius_m: float = 420.0):
        self.world_id = str(world_id)
        self.grid_size = int(grid_size)
        self.world_radius_m = float(world_radius_m)
        # ch0=wetness, ch1=snow_depth, ch2=scorch_scars, ch3=tire_rubber
        self.state = np.zeros((self.grid_size, self.grid_size, 4), dtype=np.float32)

    def _world_to_grid(self, wx: float, wz: float) -> tuple[int, int]:
        u = (float(wx) + self.world_radius_m) / max(1e-3, 2.0 * self.world_radius_m)
        v = (float(wz) + self.world_radius_m) / max(1e-3, 2.0 * self.world_radius_m)
        gx = int(np.clip(round(u * (self.grid_size - 1)), 0, self.grid_size - 1))
        gz = int(np.clip(round(v * (self.grid_size - 1)), 0, self.grid_size - 1))
        return gx, gz

    def _stamp_disk(self, ch: int, wx: float, wz: float, radius_m: float, delta: float, *, mode: str = "max") -> None:
        cx, cz = self._world_to_grid(wx, wz)
        rad_px = max(1, int(round((float(radius_m) / max(1e-3, 2.0 * self.world_radius_m)) * self.grid_size)))
        x0, x1 = max(0, cx - rad_px), min(self.grid_size, cx + rad_px + 1)
        z0, z1 = max(0, cz - rad_px), min(self.grid_size, cz + rad_px + 1)
        zz, xx = np.meshgrid(np.arange(z0, z1), np.arange(x0, x1), indexing="ij")
        d2 = ((xx - cx) ** 2 + (zz - cz) ** 2) / float(rad_px * rad_px)
        mask = d2 <= 1.0
        falloff = np.where(mask, (1.0 - d2) * float(delta), 0.0).astype(np.float32)
        patch = self.state[z0:z1, x0:x1, ch]
        if mode == "sub":
            self.state[z0:z1, x0:x1, ch] = np.clip(patch - falloff, 0.0, 1.0)
        else:
            self.state[z0:z1, x0:x1, ch] = np.clip(np.maximum(patch, falloff), 0.0, 1.0)

    def apply_rain(self, intensity: float = 0.8) -> None:
        self.state[:, :, 0] = np.clip(self.state[:, :, 0] + float(intensity), 0.0, 1.0)

    def apply_snowfall(self, depth: float = 0.7) -> None:
        self.state[:, :, 1] = np.clip(self.state[:, :, 1] + float(depth), 0.0, 1.0)

    def dry_step(self, dt_s: float = 5.0, rate_per_s: float = 0.06) -> None:
        # Wetness evaporates naturally; scorch_scars (ch2) and tire_rubber (ch3) persist!
        self.state[:, :, 0] = np.clip(self.state[:, :, 0] - float(dt_s) * float(rate_per_s), 0.0, 1.0)

    def stamp_scorch_scar(self, wx: float, wz: float, radius_m: float = 6.0, strength: float = 1.0) -> None:
        self._stamp_disk(2, wx, wz, radius_m, strength, mode="max")
        # Scorch also melts snow & evaporates wetness locally
        self._stamp_disk(0, wx, wz, radius_m, strength, mode="sub")
        self._stamp_disk(1, wx, wz, radius_m, strength, mode="sub")

    def stamp_tire_drift(self, wx: float, wz: float, radius_m: float = 4.0, strength: float = 0.85) -> None:
        self._stamp_disk(3, wx, wz, radius_m, strength, mode="max")

    def stamp_snow_footprint(self, wx: float, wz: float, radius_m: float = 2.0) -> None:
        self._stamp_disk(1, wx, wz, radius_m, 0.75, mode="sub")

    def sample_state(self, wx: float, wz: float) -> dict[str, float]:
        gx, gz = self._world_to_grid(wx, wz)
        s = self.state[gz, gx]
        return {
            "wetness": round(float(s[0]), 4),
            "snow_depth": round(float(s[1]), 4),
            "scorch_scars": round(float(s[2]), 4),
            "tire_rubber": round(float(s[3]), 4),
        }


# ─── 4. Stereo-Locked VR / WebXR Dual-Eye Disparity Warp ──────────────────────

def warp_left_to_right_stereo_vr(
    left_sensory_rgb: np.ndarray,
    left_depth_u8: np.ndarray,
    *,
    ipd_baseline_px: float = 14.0,
    right_raw_rgb: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Warp rendered Left-Eye sensory frame to Right-Eye via exact linear-depth binocular disparity with Z-near priority."""
    t0 = time.perf_counter()
    l_rgb = np.asarray(left_sensory_rgb, dtype=np.uint8)
    l_dep = np.asarray(left_depth_u8, dtype=np.uint8)
    if l_rgb.ndim != 3 or l_dep.shape != l_rgb.shape[:2]:
        raise ValueError(f"Mismatched stereo shapes: rgb={l_rgb.shape} depth={l_dep.shape}")
    H, W, _ = l_rgb.shape

    depth_norm = np.maximum(l_dep.astype(np.float32) / 255.0, 0.18)
    # Right eye sees nearer objects shifted further to the LEFT (smaller x)
    disp = np.rint(float(ipd_baseline_px) / depth_norm).astype(np.int32)
    yy, xx = np.meshgrid(np.arange(H, dtype=np.int32), np.arange(W, dtype=np.int32), indexing="ij")
    rx = xx - disp
    in_bounds = (rx >= 0) & (rx < W)

    # Sort far-to-near so nearer foreground objects cleanly overwrite background pixels (painter's Z-order)
    flat_y = yy[in_bounds]
    flat_rx = rx[in_bounds]
    flat_d = l_dep[in_bounds]
    flat_col = l_rgb[in_bounds]
    order = np.argsort(-flat_d, kind="mergesort")  # descending depth (255 far -> 0 near)

    right_rgb = np.zeros((H, W, 3), dtype=np.uint8)
    filled = np.zeros((H, W), dtype=bool)
    sy = flat_y[order]
    srx = flat_rx[order]
    right_rgb[sy, srx] = flat_col[order]
    filled[sy, srx] = True

    disoccluded = ~filled
    if np.any(disoccluded):
        if right_raw_rgb is not None and np.asarray(right_raw_rgb).shape == l_rgb.shape:
            right_rgb[disoccluded] = np.asarray(right_raw_rgb, dtype=np.uint8)[disoccluded]
        else:
            # Nearest horizontal neighbor edge fill as instant zero-latency fallback before sparse stereo inpaint
            right_rgb[disoccluded] = l_rgb[disoccluded]

    reuse_ratio = round(float(np.mean(filled)), 4)
    return right_rgb, disoccluded, {
        "stereo_reuse_ratio": reuse_ratio,
        "disoccluded_pixels": int(np.sum(disoccluded)),
        "mean_disparity_px": round(float(np.mean(disp)), 2),
        "stereo_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


# ─── 5. Per-Material Semantic Lens Mixing, Detective Vision & Director Lens ───

def _class_mask(mat: np.ndarray, cls_name: str) -> np.ndarray:
    r, g, b = mat[:, :, 0], mat[:, :, 1], mat[:, :, 2]
    c = cls_name.strip().lower()
    if c == "signage_text":
        return (r >= 230) & (g >= 195) & (b <= 55)
    if c == "mirror_water":
        return (r <= 45) & (g >= 160) & (b >= 220)
    if c == "transparent_glass":
        return (r >= 140) & (g >= 215) & (b >= 220)
    if c == "3dgs_vista":
        return (r >= 120) & (b >= 200) & (g <= 90)
    if c == "wood_vermilion":
        return (r >= 190) & (g <= 100) & (b <= 80)
    if c == "foliage_grass":
        return (g >= 180) & (r <= 80) & (b <= 85)
    if c == "stone_architecture":
        return (np.abs(r.astype(np.int16) - g.astype(np.int16)) <= 20) & (r >= 120) & (r <= 210)
    return np.zeros(mat.shape[:2], dtype=bool)


def compose_semantic_region_lenses(
    base_rgb: np.ndarray,
    overlay_rgb: np.ndarray,
    material_id_rgba: np.ndarray,
    target_classes: list[str],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Blend a secondary Style Lens strictly onto chosen AxonGFX `material_id` semantic classes."""
    base = np.asarray(base_rgb, dtype=np.uint8)
    over = np.asarray(overlay_rgb, dtype=np.uint8)
    mat = np.asarray(material_id_rgba, dtype=np.uint8)
    if base.shape != over.shape or mat.shape[:2] != base.shape[:2]:
        raise ValueError(f"Mismatched semantic mix shapes: base={base.shape} over={over.shape} mat={mat.shape}")
    mask = np.zeros(base.shape[:2], dtype=bool)
    for cls_name in target_classes:
        mask |= _class_mask(mat, cls_name)
    out = base.copy()
    if np.any(mask):
        out[mask] = over[mask]
    return out, {
        "target_classes": list(target_classes),
        "mixed_pixels": int(np.sum(mask)),
        "mixed_ratio": round(float(np.mean(mask)), 4),
    }


def apply_detective_vision(
    color_rgb: np.ndarray,
    material_id_rgba: np.ndarray,
    highlight_classes: list[str] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Sin-City Detective Vision: monochrome high-contrast noir world with vivid color clues/signage."""
    col = np.asarray(color_rgb, dtype=np.uint8)
    luma = (0.299 * col[:, :, 0] + 0.587 * col[:, :, 1] + 0.114 * col[:, :, 2]).astype(np.float32)
    noir_val = np.clip((luma - 128.0) * 1.45 + 115.0, 0.0, 255.0).astype(np.uint8)
    noir_rgb = np.stack([noir_val, noir_val, noir_val], axis=2)
    targets = highlight_classes or ["signage_text", "wood_vermilion"]
    return compose_semantic_region_lenses(noir_rgb, col, material_id_rgba, targets)


def compute_director_camera_lens(
    mode: str,
    *,
    speed_mps: float = 0.0,
    combat_intensity: float = 0.0,
) -> dict[str, Any]:
    """Gameplay-driven dynamic camera optics (85mm dialogue -> 50mm combat -> 24mm chase cam)."""
    m = str(mode or "explore").strip().lower()
    spd = max(0.0, float(speed_mps))
    cbt = max(0.0, min(1.0, float(combat_intensity)))
    if m in ("dialogue", "interrogation", "portrait"):
        focal_mm, fstop, focus_d = 85.0, 1.8, 0.22
    elif m in ("race", "chase", "sprint") or spd >= 18.0:
        focal_mm = max(18.0, round(28.0 - min(10.0, (spd - 15.0) * 0.25), 1))
        fstop, focus_d = 5.6, 0.48
    elif m == "combat" or cbt >= 0.4:
        focal_mm = round(50.0 - 8.0 * cbt, 1)
        fstop, focus_d = 2.8, 0.34
    else:
        focal_mm, fstop, focus_d = 35.0, 4.0, 0.40
    return {
        "mode": m,
        "focal_length_mm": focal_mm,
        "aperture_fstop": fstop,
        "focus_depth": focus_d,
        "fov_deg_approx": round(float(2.0 * np.degrees(np.arctan(18.0 / max(12.0, focal_mm)))), 1),
    }


# ─── Self-Test (All 5 Frontier v4 Subsystems, WrongAcc == 0) ──────────────────

def run_self_test() -> dict[str, Any]:
    H, W = 96, 160

    # 1. Emotion + Lip-Sync Character-ROI
    act = build_emotional_lipsync_roi_spec(
        "corvus_hale",
        "That lead plug proves nothing! Who forged my magistrate seal?",
        emotion="cornered",
        time_offset_s=0.30,
    )
    assert act["emotion"] == "cornered" and act["brow_tension"] >= 0.8
    assert act["mouth_viseme"] in VISEME_SHAPES and "cornered" in act["acting_prompt_clause"]

    # 2. Closed-Loop Sensory Inference Guard (accept clean, reject hallucinated water + scrambled edges)
    with tempfile.TemporaryDirectory(prefix="cere_v4_st_") as td:
        dpo_p = Path(td) / "guard_dpo.jsonl"
        guard = SensoryInferenceGuard(dpo_log_path=dpo_p)
        yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        raw = np.zeros((H, W, 3), dtype=np.uint8)
        raw[:, :, 0] = ((xx * 3) % 200 + 30).astype(np.uint8)
        raw[:, :, 1] = ((yy * 4) % 180 + 30).astype(np.uint8)
        raw[:, :, 2] = 60
        dry_mat = np.full((H, W, 4), [166, 166, 166, 255], dtype=np.uint8)
        g_ok = guard.evaluate(raw, np.clip(raw.astype(np.int16) + 8, 0, 255).astype(np.uint8), dry_mat, world_id="zen_sanctuary")
        assert g_ok["verdict"] == "ACCEPT" and g_ok["edge_corr"] > 0.9, g_ok

        # Bad frame: hallucinated deep blue pond + scrambled pattern
        bad_blue = np.zeros((H, W, 3), dtype=np.uint8)
        bad_blue[:, :, 2] = 240
        g_bad = guard.evaluate(raw, bad_blue, dry_mat, world_id="zen_sanctuary")
        assert g_bad["verdict"] == "REROLL_LOWER_STRENGTH" and g_bad["hallucinated_water_delta"] > 0.5, g_bad
        assert dpo_p.is_file() and len(dpo_p.read_text(encoding="utf-8").splitlines()) == 1

    # 3. Persistent World-Space Surface State Atlas
    surf = PersistentSurfaceStateAtlas("sunset_speedway", grid_size=128, world_radius_m=400.0)
    surf.apply_rain(0.9)
    surf.stamp_scorch_scar(20.0, -30.0, radius_m=10.0, strength=1.0)
    surf.stamp_tire_drift(50.0, 40.0, radius_m=8.0, strength=0.9)
    wet_before = surf.sample_state(0.0, 0.0)["wetness"]
    surf.dry_step(dt_s=12.0)
    wet_after = surf.sample_state(0.0, 0.0)["wetness"]
    scorch_pt = surf.sample_state(20.0, -30.0)
    tire_pt = surf.sample_state(50.0, 40.0)
    assert wet_before > 0.8 and wet_after < wet_before
    assert scorch_pt["scorch_scars"] > 0.8 and tire_pt["tire_rubber"] > 0.7

    # 4. Stereo-Locked VR / WebXR Dual-Eye Disparity Warp
    dep_vr = np.full((H, W), 160, dtype=np.uint8)
    dep_vr[30:70, 50:110] = 60  # nearer foreground hero
    r_rgb, r_disocc, vr_st = warp_left_to_right_stereo_vr(raw, dep_vr, ipd_baseline_px=10.0)
    assert r_rgb.shape == raw.shape and vr_st["stereo_reuse_ratio"] > 0.80, vr_st

    # 5. Per-Material Semantic Lens Mixing, Detective Vision & Director Camera Lens
    mat_det = dry_mat.copy()
    mat_det[20:40, 30:70] = [250, 217, 31, 255]  # signage_text clue
    vivid_src = np.full((H, W, 3), [220, 40, 30], dtype=np.uint8)
    det_im, det_st = apply_detective_vision(vivid_src, mat_det)
    # Clue stays vivid red [220, 40, 30]; background becomes monochrome (R == G == B)
    assert int(det_im[30, 50, 0]) == 220 and int(det_im[30, 50, 2]) == 30
    assert int(det_im[5, 5, 0]) == int(det_im[5, 5, 1]) == int(det_im[5, 5, 2])
    cam_dlg = compute_director_camera_lens("dialogue")
    cam_race = compute_director_camera_lens("race", speed_mps=45.0)
    assert cam_dlg["focal_length_mm"] == 85.0 and cam_race["focal_length_mm"] <= 28.0

    return {
        "ok": True,
        "schema": SCHEMA,
        "wrong_acc": 0,
        "acting_viseme": act["mouth_viseme"],
        "guard_accept_ec": g_ok["edge_corr"],
        "guard_reject_water": g_bad["hallucinated_water_delta"],
        "guard_ms": g_ok["guard_ms"],
        "surface_wet_decay": [wet_before, wet_after],
        "surface_scorch_persist": scorch_pt["scorch_scars"],
        "stereo_vr_reuse_ratio": vr_st["stereo_reuse_ratio"],
        "stereo_vr_ms": vr_st["stereo_ms"],
        "detective_mixed_px": det_st["mixed_pixels"],
        "director_dlg_mm": cam_dlg["focal_length_mm"],
        "director_race_mm": cam_race["focal_length_mm"],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CereWorld Frontier Sensory Engine v4 (Items 1-5)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
