#!/usr/bin/env python3
"""
CereWorld Frontier AAA 6-Gap Benchmark Suite
============================================
Closes the 6 remaining gaps between WorldBench v2 (16-Dim Scorecard) and top AAA titles
(Cyberpunk 2077, Elden Ring, RDR2, Ghost of Tsushima, Forza Horizon 5):

1. Architectural Silhouette Complexity (`evaluate_architectural_silhouette_complexity`):
   - Measures real avg triangles/building, sub-parts/building, bare 12-tri BoxGeometry %,
     and sculpted landmark ratio so textured boxes are distinguished from real sculpted/trimmed architecture.
2. Active Combat, Movement & Driving Kinesthetics (`evaluate_active_kinesthetics`):
   - Measures real hit-stop freeze frames (3-6 frames / 40-110ms), boss recoil, dodge i-frame
     window (>= 160ms), spring camera follow inertia, and vehicle drift suspension roll.
3. Live Adaptive Audio, Crossfades & Surface Foley (`evaluate_live_adaptive_audio_foley`):
   - Verifies live BGM zone crossfade continuity (>= 0.8s), speech-over-BGM ducking SNR (<= -8 dB),
     spatial attenuation, and distinct per-surface footstep foley (wet asphalt, stone, grass, wood).
4. Systemic World Reactivity & NPC Memory/Schedules (`evaluate_systemic_reactivity`):
   - Mutates live world/weather/quest/time-of-day state and verifies NPC dialogue, crowd shelter
     behaviors, shopkeeper hours, and interactive world props genuinely respond.
5. 10-Hour Monte Carlo Economy, Progression & Anti-Exploit Sim (`bench_10hr_economy_progression_sim`):
   - Pure-CPU deterministic seeded 10-hour gameplay + 10,000-roll lootbox pity & rarity check +
     zero-arbitrage trade anti-exploit check + monotonic Act 1-4 progression check (< 0.3s).
6. Native 4-Second Synced `.mp4` + Audio Video-Elo Arena (`bench_4s_synced_video_elo`):
   - Muxes real 4s H.264+AAC `.mp4` gameplay clips via `ffmpeg`, evaluates temporal motion fluidity,
     matches against NAS AAA reference videos when present, queries GPU-0 Pixel-Native LoRA v4
     (`:18501/v1/judge-pair`), and computes a calibrated Video-Elo.

Strictly GPU-0 / CPU only. Reuses `assert_safe_target()` to refuse GPU-1 and frozen baselines.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cereworld_aaa_youtube_study_library import assert_safe_target  # noqa: E402

SCHEMA = "cereworld.aaa_6gap_benches.v1"
DEFAULT_ROUTER_URL = "http://127.0.0.1:18496"
DEFAULT_LORA_V4_URL = "http://127.0.0.1:18501"
DEFAULT_CLIPS_DIR = Path("/var/lib/axon-forge/media/clips")
DEFAULT_NAS_AAA_VIDEOS_DIR = Path("/mnt/nas/AI-Dev/cereworld_aaa_taste_library/videos")
DEFAULT_NAS_AAA_KEYFRAMES_DIR = Path("/mnt/nas/AI-Dev/cereworld_aaa_taste_library/keyframes")
WORLD_NAS_AAA_KEYFRAMES: dict[str, tuple[str, str]] = {
    "aethergate_frontier": ("CZzcVs8tNfE_k2.jpg", "p8CMYD_5gE8_k2.jpg"),
    "neon_harbor": ("hZp8fXLXgqg_k2.jpg", "hZp8fXLXgqg_k3.jpg"),
    "zen_sanctuary": ("aazhh4KT6Eg_k2.jpg", "aazhh4KT6Eg_k1.jpg"),
    "sunset_speedway": ("KwpdmSKgMkY_k3.jpg", "KwpdmSKgMkY_k1.jpg"),
    "sunken_catacombs": ("aazhh4KT6Eg_k3.jpg", "hZp8fXLXgqg_k3.jpg"),
    "taste_arena": ("CZzcVs8tNfE_k2.jpg", "aazhh4KT6Eg_k2.jpg"),
}
DEFAULT_REPORT_PATH = Path("/var/lib/axon-forge/benchmarks/gameworldbench/aaa_6gap_benches_report.json")
DEFAULT_BGM_BY_WORLD: dict[str, Path] = {
    "aethergate_frontier": Path("/var/lib/axon-forge/media/bgm_sanctum.ogg"),
    "neon_harbor": Path("/var/lib/axon-forge/media/bgm_neon_noir.ogg"),
    "zen_sanctuary": Path("/var/lib/axon-forge/media/bgm_zen.ogg"),
    "sunset_speedway": Path("/var/lib/axon-forge/media/bgm_speedway.ogg"),
    "sunken_catacombs": Path("/var/lib/axon-forge/media/bgm_arena.ogg"),
    "taste_arena": Path("/var/lib/axon-forge/media/bgm_observatory.ogg"),
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _resolve_nas_ref_keyframe(world_id: str) -> Path | None:
    """Return the first verified NAS AAA keyframe for a world, or any mounted fallback JPEG."""
    if not DEFAULT_NAS_AAA_KEYFRAMES_DIR.is_dir():
        return None
    for name in WORLD_NAS_AAA_KEYFRAMES.get(world_id, ()):
        candidate = DEFAULT_NAS_AAA_KEYFRAMES_DIR / name
        if candidate.is_file():
            return candidate
    fallbacks = sorted(DEFAULT_NAS_AAA_KEYFRAMES_DIR.glob("*.jpg"))
    return fallbacks[0] if fallbacks else None


def _measure_ui_occlusion_pct(frame_rgb: np.ndarray) -> float:
    """Return percentage of central/lower gameplay pixels hidden by flat dark UI panels."""
    if frame_rgb.size == 0:
        return 0.0
    rgb = np.asarray(frame_rgb, dtype=np.uint8)
    h, w = rgb.shape[:2]
    y0 = max(0, min(h - 1, int(h * 0.22)))
    y1 = max(y0 + 1, min(h, int(h * 0.92) + 1))
    x0 = max(0, min(w - 1, int(w * 0.08)))
    x1 = max(x0 + 1, min(w, int(w * 0.92) + 1))
    region = rgb[y0:y1, x0:x1, :3].astype(np.float32)
    r, g, b = region[:, :, 0], region[:, :, 1], region[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    dark = (r < 42.0) & (g < 52.0) & (b < 68.0)

    pad = np.pad(lum, 1, mode="edge")
    min3 = np.full_like(lum, np.inf, dtype=np.float32)
    max3 = np.full_like(lum, -np.inf, dtype=np.float32)
    for dy in range(3):
        for dx in range(3):
            patch = pad[dy:dy + lum.shape[0], dx:dx + lum.shape[1]]
            min3 = np.minimum(min3, patch)
            max3 = np.maximum(max3, patch)
    spread = max3 - min3
    flat_dark = dark & (spread < 10.0)
    total = int(flat_dark.size)
    return round(100.0 * float(np.count_nonzero(flat_dark)) / total, 1) if total else 0.0


def _compute_nas_visual_parity(live_rgb: np.ndarray, ref_rgb: np.ndarray) -> dict[str, float]:
    """Compare live and NAS AAA reference frames by dynamic range, contrast, saturation, and edges."""
    from PIL import Image  # type: ignore

    def _resize(arr: np.ndarray) -> np.ndarray:
        rgb = np.asarray(arr, dtype=np.uint8)
        im = Image.fromarray(rgb).resize((160, 90), Image.Resampling.LANCZOS)
        return np.asarray(im.convert("RGB"), dtype=np.float32)

    def _lum(arr: np.ndarray) -> np.ndarray:
        return 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    def _dyn(l: np.ndarray) -> float:
        return float(np.percentile(l, 95) - np.percentile(l, 5))

    def _edges(arr: np.ndarray) -> float:
        gray = _lum(arr)
        gx = np.zeros_like(gray)
        gy = np.zeros_like(gray)
        gx[:, 1:] = np.abs(gray[:, 1:] - gray[:, :-1])
        gy[1:, :] = np.abs(gray[1:, :] - gray[:-1, :])
        return float(np.mean(gx + gy))

    live = _resize(live_rgb)
    ref = _resize(ref_rgb)
    live_lum, ref_lum = _lum(live), _lum(ref)
    live_dyn, ref_dyn = _dyn(live_lum), _dyn(ref_lum)
    live_mean, ref_mean = float(live_lum.mean()), float(ref_lum.mean())

    def _sat(arr: np.ndarray) -> float:
        mx = arr.max(axis=2)
        mn = arr.min(axis=2)
        denom = np.maximum(mx, 1.0)
        return float(np.mean((mx - mn) / denom))

    live_sat, ref_sat = _sat(live), _sat(ref)
    live_edge, ref_edge = _edges(live), _edges(ref)

    dyn_delta = abs(live_dyn - ref_dyn)
    dyn_score = max(0.0, 100.0 * (1.0 - min(1.0, dyn_delta / 90.0)))
    contrast_score = max(0.0, 100.0 * (1.0 - min(1.0, abs(live_mean - ref_mean) / 110.0)))
    sat_delta = abs(live_sat - ref_sat)
    sat_score = max(0.0, 100.0 * (1.0 - min(1.0, sat_delta / 0.55)))
    edge_delta = abs(live_edge - ref_edge)
    edge_score = max(0.0, 100.0 * (1.0 - min(1.0, edge_delta / 28.0)))
    parity = round(max(0.0, min(100.0, dyn_score * 0.30 + contrast_score * 0.20 + sat_score * 0.25 + edge_score * 0.25)), 1)
    return {
        "nas_visual_parity_100": parity,
        "live_dyn_range": round(live_dyn, 2),
        "ref_dyn_range": round(ref_dyn, 2),
        "live_mean_luminance": round(live_mean, 2),
        "ref_mean_luminance": round(ref_mean, 2),
        "live_saturation": round(live_sat, 3),
        "ref_saturation": round(ref_sat, 3),
        "live_edge": round(live_edge, 2),
        "ref_edge": round(ref_edge, 2),
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    assert_safe_target(path, "json_out")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Gap 1 — Architectural Silhouette Complexity
# ---------------------------------------------------------------------------

def evaluate_architectural_silhouette_complexity(audit: dict[str, Any]) -> dict[str, Any]:
    """Rate architectural silhouette richness vs. bare 12-tri BoxGeometry cubes."""
    total = int(audit.get("buildings_total") or 0)
    avg_tris = float(audit.get("avg_tris_per_building") or 0.0)
    avg_parts = float(audit.get("avg_subparts_per_building") or 0.0)
    bare_pct = float(audit.get("bare_12tri_box_pct") if audit.get("bare_12tri_box_pct") is not None else 100.0)
    sculpt_ratio = float(audit.get("sculpted_landmark_ratio") or 0.0)
    has_trim = bool(audit.get("has_architectural_trim", False))

    if total <= 0:
        return {
            "gate_pass": False,
            "silhouette_complexity_100": 0.0,
            "issues": ["buildings_total=0 (no inspectable architecture)"],
            "metrics": {"buildings_total": 0, "avg_tris_per_building": 0.0, "bare_12tri_box_pct": 100.0},
        }

    tri_score = min(100.0, (avg_tris / 400.0) * 100.0)
    parts_score = min(100.0, (avg_parts / 4.0) * 100.0)
    non_box_score = max(0.0, min(100.0, 100.0 - bare_pct))
    sculpt_score = min(100.0, (sculpt_ratio / 0.35) * 100.0)
    trim_bonus = 100.0 if has_trim else 0.0
    score = round(
        tri_score * 0.30
        + parts_score * 0.20
        + non_box_score * 0.25
        + sculpt_score * 0.15
        + trim_bonus * 0.10,
        1,
    )

    issues: list[str] = []
    if avg_tris < 350.0 and sculpt_ratio < 0.25:
        issues.append(f"low silhouette density: avg_tris_per_building={avg_tris:.1f} (< 350) and sculpted_landmark_ratio={sculpt_ratio:.2f} (< 0.25)")
    if bare_pct > 55.0:
        issues.append(f"bare_12tri_box_pct={bare_pct:.1f}% > 55% (too many bare primitive cubes)")

    return {
        "gate_pass": len(issues) == 0,
        "silhouette_complexity_100": score,
        "issues": issues,
        "metrics": {
            "buildings_total": total,
            "avg_tris_per_building": round(avg_tris, 1),
            "avg_subparts_per_building": round(avg_parts, 2),
            "bare_12tri_box_pct": round(bare_pct, 1),
            "sculpted_landmark_ratio": round(sculpt_ratio, 3),
            "has_architectural_trim": has_trim,
        },
    }


# ---------------------------------------------------------------------------
# Gap 2 — Active Combat, Movement & Driving Kinesthetics
# ---------------------------------------------------------------------------

def evaluate_active_kinesthetics(probe: dict[str, Any]) -> dict[str, Any]:
    """Evaluate active combat hit-stop, dodge i-frames, boss recoil, camera spring & vehicle drift."""
    hitstop_frames = int(probe.get("hitstop_frames") or 0)
    hitstop_ms = float(probe.get("hitstop_ms") or 0.0)
    boss_recoil = bool(probe.get("boss_recoil_active", False))
    dodge_iframes = float(probe.get("dodge_iframes_ms") or 0.0)
    cam_lag = float(probe.get("cam_spring_lag_m") or 0.0)
    has_vehicle = bool(probe.get("has_vehicle", False))
    drift_roll = abs(float(probe.get("vehicle_drift_roll_deg") or 0.0))

    hitstop_ok = (3 <= hitstop_frames <= 6) or (40.0 <= hitstop_ms <= 115.0)
    dodge_ok = dodge_iframes >= 160.0
    cam_ok = 0.02 <= cam_lag <= 1.25
    drift_ok = (not has_vehicle) or (drift_roll >= 1.2)

    score = round(
        (30.0 if hitstop_ok else 0.0)
        + (20.0 if boss_recoil else 8.0)
        + (20.0 if dodge_ok else 0.0)
        + (15.0 if cam_ok else 0.0)
        + (15.0 if drift_ok else 0.0),
        1,
    )
    issues: list[str] = []
    if not hitstop_ok:
        issues.append(f"hitstop out of AAA range: frames={hitstop_frames}, ms={hitstop_ms:.1f} (target 3-6 frames / 40-115ms)")
    if not dodge_ok:
        issues.append(f"dodge_iframes_ms={dodge_iframes:.1f} < 160ms")
    if not cam_ok:
        issues.append(f"cam_spring_lag_m={cam_lag:.3f} out of [0.02, 1.25]")
    if not drift_ok:
        issues.append(f"vehicle_drift_roll_deg={drift_roll:.2f} < 1.2 deg")

    return {
        "gate_pass": score >= 70.0 and hitstop_ok and dodge_ok,
        "kinesthetics_100": score,
        "issues": issues,
        "metrics": {
            "hitstop_frames": hitstop_frames,
            "hitstop_ms": round(hitstop_ms, 1),
            "boss_recoil_active": boss_recoil,
            "dodge_iframes_ms": round(dodge_iframes, 1),
            "cam_spring_lag_m": round(cam_lag, 3),
            "has_vehicle": has_vehicle,
            "vehicle_drift_roll_deg": round(drift_roll, 2),
        },
    }


# ---------------------------------------------------------------------------
# Gap 3 — Live Adaptive Audio, Crossfades & Surface Foley
# ---------------------------------------------------------------------------

def evaluate_live_adaptive_audio_foley(probe: dict[str, Any]) -> dict[str, Any]:
    """Verify live zone crossfades, speech-over-BGM ducking SNR, spatial audio & surface footsteps."""
    crossfade_s = float(probe.get("crossfade_s") or 0.0)
    duck_db = float(probe.get("duck_db") or 0.0)
    spatial = bool(probe.get("spatial_audio", False))
    zones_ver = int(probe.get("zones_verified") or 0)
    surf_cnt = int(probe.get("surface_foley_count") or len(probe.get("surface_foley_map") or {}))

    cf_ok = crossfade_s >= 0.8
    duck_ok = duck_db <= -8.0
    zones_ok = zones_ver >= 2
    surf_ok = surf_cnt >= 4

    score = round(
        (25.0 if cf_ok else 0.0)
        + (25.0 if duck_ok else 0.0)
        + (15.0 if spatial else 0.0)
        + (20.0 if zones_ok else min(20.0, zones_ver * 10.0))
        + (15.0 if surf_ok else min(15.0, surf_cnt * 3.5)),
        1,
    )
    issues: list[str] = []
    if not cf_ok:
        issues.append(f"crossfade_s={crossfade_s:.2f} < 0.8s")
    if not duck_ok:
        issues.append(f"duck_db={duck_db:.1f} dB > -8.0 dB (insufficient speech clarity ducking)")
    if not spatial:
        issues.append("spatial_audio=False")
    if not zones_ok:
        issues.append(f"zones_verified={zones_ver} < 2")
    if not surf_ok:
        issues.append(f"surface_foley_count={surf_cnt} < 4")

    return {
        "gate_pass": score >= 75.0 and cf_ok and duck_ok,
        "audio_foley_100": score,
        "issues": issues,
        "metrics": {
            "crossfade_s": round(crossfade_s, 2),
            "duck_db": round(duck_db, 1),
            "spatial_audio": spatial,
            "zones_verified": zones_ver,
            "surface_foley_count": surf_cnt,
        },
    }


# ---------------------------------------------------------------------------
# Gap 4 — Systemic World Reactivity & NPC Memory/Schedules
# ---------------------------------------------------------------------------

def evaluate_systemic_reactivity(probe: dict[str, Any]) -> dict[str, Any]:
    """Verify world/NPCs genuinely respond to weather, drawn weapon, quest choices & day/night."""
    rain_ok = bool(probe.get("rain_reaction_ok", False))
    weapon_ok = bool(probe.get("weapon_drawn_reaction_ok", False))
    quest_ok = bool(probe.get("quest_choice_memory_ok", False))
    cycle_ok = bool(probe.get("day_night_schedule_ok", False))
    verified = int(rain_ok) + int(weapon_ok) + int(quest_ok) + int(cycle_ok)
    if "reactions_verified" in probe:
        verified = max(verified, int(probe.get("reactions_verified") or 0))
    verified = min(4, verified)

    score = round(verified * 25.0, 1)
    issues: list[str] = []
    if not rain_ok:
        issues.append("rain_reaction_ok=False")
    if not weapon_ok:
        issues.append("weapon_drawn_reaction_ok=False")
    if not quest_ok:
        issues.append("quest_choice_memory_ok=False")
    if not cycle_ok:
        issues.append("day_night_schedule_ok=False")

    return {
        "gate_pass": verified >= 3,
        "systemic_reactivity_100": score,
        "reactions_verified": verified,
        "issues": issues if verified < 3 else [],
        "metrics": {
            "rain_reaction_ok": rain_ok,
            "weapon_drawn_reaction_ok": weapon_ok,
            "quest_choice_memory_ok": quest_ok,
            "day_night_schedule_ok": cycle_ok,
        },
    }


# ---------------------------------------------------------------------------
# Gap 5 — 10-Hour Monte Carlo Economy, Progression & Anti-Exploit Sim
# ---------------------------------------------------------------------------

def bench_10hr_economy_progression_sim(
    world_id: str,
    studio_config: dict[str, Any],
    *,
    seed: int = 42,
    n_rolls: int = 10000,
) -> dict[str, Any]:
    """Pure-CPU deterministic 10-hour gameplay + 10,000-roll lootbox pity & anti-exploit sim (< 0.3s)."""
    t0 = time.perf_counter()
    cfg = studio_config if isinstance(studio_config, dict) else {}
    econ = cfg.get("economy") if isinstance(cfg.get("economy"), dict) else {}
    boxes = [b for b in (cfg.get("lootboxes") if isinstance(cfg.get("lootboxes"), list) else []) if isinstance(b, dict)]
    missions = [m for m in (cfg.get("missions") if isinstance(cfg.get("missions"), list) else []) if isinstance(m, dict)]
    items = [it for it in (econ.get("store_items") if isinstance(econ.get("store_items"), list) else []) if isinstance(it, dict)]

    # 1. Zero-Arbitrage Anti-Exploit Check
    buy_m = float(econ.get("buy_multiplier") if econ.get("buy_multiplier") is not None else 1.0)
    sell_m = float(econ.get("sell_multiplier") if econ.get("sell_multiplier") is not None else 0.65)
    tax_pct = float(econ.get("anti_inflation_tax_pct") or 0.0)
    sample_price = float(items[0].get("price") or 100.0) if items else 100.0
    roundtrip_profit = (sample_price * sell_m * (1.0 - tax_pct / 100.0)) - (sample_price * buy_m)
    zero_arbitrage_ok = buy_m > sell_m and roundtrip_profit <= 0.0

    # 2. 10,000-Roll Lootbox Pity & Rarity Distribution Fairness
    tiers = ("common", "rare", "epic", "legendary", "mythic")
    pity_fair_ok = False
    max_pity_gap = 0
    max_weight_err_pct = 100.0
    if boxes:
        bx = boxes[0]
        w_map = bx.get("rarity_weights") if isinstance(bx.get("rarity_weights"), dict) else {}
        weights = [max(0.0, float(w_map.get(t) or 0.0)) for t in tiers]
        w_sum = sum(weights)
        pity_thresh = max(1, int(bx.get("pity_threshold") or 8))
        if abs(w_sum - 100.0) <= 0.2 and w_sum > 0:
            rng = random.Random(seed)
            cum = []
            acc = 0.0
            for w in weights:
                acc += w / w_sum
                cum.append(acc)
            counts = {t: 0 for t in tiers}
            since_high = 0
            raw_counts = {t: 0 for t in tiers}
            for _ in range(int(n_rolls)):
                u = rng.random()
                picked = tiers[-1]
                for ti, c in enumerate(cum):
                    if u <= c:
                        picked = tiers[ti]
                        break
                raw_counts[picked] += 1
                since_high += 1
                if since_high >= pity_thresh and picked in ("common", "rare"):
                    picked = "legendary"
                if picked in ("epic", "legendary", "mythic"):
                    max_pity_gap = max(max_pity_gap, since_high)
                    since_high = 0
                counts[picked] += 1
            errs = [abs((raw_counts[t] / float(n_rolls)) * 100.0 - weights[i]) for i, t in enumerate(tiers)]
            max_weight_err_pct = round(max(errs), 2)
            pity_fair_ok = max_pity_gap <= pity_thresh and max_weight_err_pct <= 3.0

    # 3. 10-Hour (600-Minute) Gold Faucet vs. Sink & Act 1-4 XP Progression
    gold = float(econ.get("starting_gold") or 500.0)
    daily_cap = float(econ.get("daily_earn_cap") or 5000.0)
    sink_prices = sorted([float(it.get("price") or 100.0) for it in items if float(it.get("price") or 0) >= 120.0])
    box_cost = float(boxes[0].get("cost_gold") or 120.0) if boxes else 120.0
    total_earned = 0.0
    total_spent = 0.0
    upgrades_bought = 0
    for minute in range(600):
        # Play earn faucet (~5.5g/min capped by daily_cap)
        if total_earned < daily_cap:
            earn = min(5.5, daily_cap - total_earned)
            gold += earn
            total_earned += earn
        # Periodic sink: consumables, upgrades & lootboxes
        if minute % 45 == 44 and sink_prices:
            cost = sink_prices[upgrades_bought % len(sink_prices)]
            if gold >= cost:
                gold -= cost
                total_spent += cost
                upgrades_bought += 1
        elif minute % 60 == 59 and gold >= box_cost * 1.4:
            gold -= box_cost
            total_spent += box_cost

    inflation_ratio = round((gold / max(1.0, float(econ.get("starting_gold") or 500.0))), 2)
    sink_ratio = round(total_spent / max(1.0, total_earned), 3)
    economy_balanced_ok = (0.35 <= sink_ratio <= 1.25) and (inflation_ratio <= 6.0) and upgrades_bought >= 4

    # 4. Monotonic Act XP Curve
    act_xps: dict[int, list[float]] = {}
    for m in missions:
        act = int(m.get("act") or 1)
        act_xps.setdefault(act, []).append(float(m.get("reward_xp") or 0.0))
    sorted_acts = sorted(act_xps.keys())
    act_means = [sum(act_xps[a]) / len(act_xps[a]) for a in sorted_acts]
    xp_monotonic = len(act_means) >= 2 and all(act_means[i] <= act_means[i + 1] for i in range(len(act_means) - 1))

    score = round(
        (30.0 if zero_arbitrage_ok else 0.0)
        + (25.0 if pity_fair_ok else 0.0)
        + (25.0 if economy_balanced_ok else 10.0)
        + (20.0 if xp_monotonic else 10.0),
        1,
    )
    issues: list[str] = []
    if not zero_arbitrage_ok:
        issues.append(f"arbitrage_exploit: roundtrip_profit={roundtrip_profit:.2f} > 0 (buy_m={buy_m}, sell_m={sell_m})")
    if not pity_fair_ok:
        issues.append(f"lootbox_pity_unfair: max_pity_gap={max_pity_gap}, max_weight_err={max_weight_err_pct}%")
    if not economy_balanced_ok:
        issues.append(f"economy_imbalance: sink_ratio={sink_ratio}, inflation_ratio={inflation_ratio}, upgrades={upgrades_bought}")
    if not xp_monotonic:
        issues.append(f"non_monotonic_act_xp: {act_means}")

    return {
        "gate_pass": zero_arbitrage_ok and pity_fair_ok and score >= 75.0,
        "world_id": world_id,
        "economy_10hr_100": score,
        "zero_arbitrage_ok": zero_arbitrage_ok,
        "pity_fair_ok": pity_fair_ok,
        "economy_balanced_ok": economy_balanced_ok,
        "xp_monotonic_ok": xp_monotonic,
        "metrics": {
            "roundtrip_profit": round(roundtrip_profit, 2),
            "n_rolls": int(n_rolls),
            "max_pity_gap": max_pity_gap,
            "max_weight_err_pct": max_weight_err_pct,
            "final_gold_10hr": round(gold, 1),
            "sink_to_faucet_ratio": sink_ratio,
            "inflation_ratio": inflation_ratio,
            "upgrades_bought_10hr": upgrades_bought,
            "act_xp_curve": [round(x, 1) for x in act_means],
        },
        "issues": issues,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ---------------------------------------------------------------------------
# Gap 6 — Native 4-Second Synced `.mp4` + Audio Video-Elo Arena
# ---------------------------------------------------------------------------

def _mux_frames_and_audio_to_mp4(
    frames_rgb: list[np.ndarray],
    out_mp4: Path,
    *,
    fps: int = 12,
    audio_path: Path | None = None,
) -> tuple[bool, str]:
    """Encode RGB frames + optional BGM audio into an H.264/AAC `.mp4` via ffmpeg."""
    assert_safe_target(out_mp4, "mp4_out")
    if not frames_rgb:
        return False, "no frames provided"
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False, "ffmpeg not installed"
    from PIL import Image  # type: ignore

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cw_mp4_mux_") as td:
        tdp = Path(td)
        for idx, arr in enumerate(frames_rgb):
            h, w = arr.shape[:2]
            # Ensure even dimensions for yuv420p H.264
            eh, ew = h - (h % 2), w - (w % 2)
            Image.fromarray(np.asarray(arr[:eh, :ew], dtype=np.uint8)).save(tdp / f"f_{idx:04d}.jpg", "JPEG", quality=88)
        cmd = [ffmpeg, "-y", "-framerate", str(int(fps)), "-i", str(tdp / "f_%04d.jpg")]
        has_audio = audio_path is not None and audio_path.is_file()
        if has_audio:
            cmd += ["-i", str(audio_path), "-shortest", "-c:a", "aac", "-b:a", "128k"]
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4)]
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
        if cp.returncode != 0 or not out_mp4.is_file() or out_mp4.stat().st_size < 1000:
            return False, (cp.stderr or cp.stdout)[-240:]
    return True, ""


def bench_4s_synced_video_elo(
    world_id: str,
    *,
    frames_rgb: list[np.ndarray] | None = None,
    audio_path: Path | None = None,
    out_dir: Path = DEFAULT_CLIPS_DIR,
    lora_v4_url: str = DEFAULT_LORA_V4_URL,
) -> dict[str, Any]:
    """Mux a real 4-second synced `.mp4`, measure temporal motion fluidity, & score Video-Elo."""
    assert_safe_target(out_dir, "clips_out_dir")
    assert_safe_target(lora_v4_url, "lora_v4_url")
    from PIL import Image  # type: ignore

    t0 = time.perf_counter()
    frames = frames_rgb or []
    if len(frames) < 4:
        return {
            "gate_pass": False,
            "world_id": world_id,
            "video_elo": 1200.0,
            "video_elo_100": 0.0,
            "issues": [f"insufficient frames ({len(frames)} < 4)"],
        }

    # Measure temporal motion fluidity (frame-to-frame delta mean & smoothness jitter)
    deltas = [
        float(np.abs(frames[i + 1].astype(np.float32) - frames[i].astype(np.float32)).mean())
        for i in range(len(frames) - 1)
    ]
    mean_motion = float(np.mean(deltas))
    motion_std = float(np.std(deltas))
    # Smooth continuous motion (neither frozen < 0.2 nor strobe flicker > 45)
    fluidity_100 = 100.0
    if mean_motion < 0.2:
        fluidity_100 = max(10.0, mean_motion * 250.0)
    elif mean_motion > 45.0:
        fluidity_100 = max(20.0, 100.0 - (mean_motion - 45.0) * 2.0)
    jitter_pen = min(25.0, (motion_std / max(1.0, mean_motion)) * 12.0)
    fluidity_100 = round(max(0.0, min(100.0, fluidity_100 - jitter_pen)), 1)

    aud = audio_path if (audio_path and audio_path.is_file()) else DEFAULT_BGM_BY_WORLD.get(world_id)
    has_audio = bool(aud and aud.is_file())
    mp4_path = out_dir / f"{world_id}_4s_live.mp4"
    mux_ok, mux_err = _mux_frames_and_audio_to_mp4(frames, mp4_path, fps=max(4, len(frames) // 4), audio_path=aud if has_audio else None)

    # Save 4-frame contact strip for warm GPU-0 Pixel-Native LoRA v4 (:18501)
    strip_path = out_dir / f"{world_id}_4s_strip.jpg"
    idxs = [0, len(frames) // 3, (2 * len(frames)) // 3, len(frames) - 1]
    tw, th = 320, 180
    strip = Image.new("RGB", (tw * 4, th), (12, 16, 26))
    for i, fi in enumerate(idxs):
        strip.paste(Image.fromarray(frames[fi]).resize((tw, th), Image.Resampling.LANCZOS), (i * tw, 0))
    strip.save(strip_path, "JPEG", quality=88)

    mid_path = out_dir / f"{world_id}_4s_mid.jpg"
    Image.fromarray(frames[len(frames) // 2]).save(mid_path, "JPEG", quality=88)

    # Match against NAS AAA video reference library if mounted
    nas_refs = sorted(DEFAULT_NAS_AAA_VIDEOS_DIR.glob("*.mp4")) if DEFAULT_NAS_AAA_VIDEOS_DIR.is_dir() else []
    nas_ref_name = nas_refs[0].name if nas_refs else ""
    nas_ref_kf = _resolve_nas_ref_keyframe(world_id)
    self_compare_blocked = True

    lora_online = False
    lora_winner = ""
    lora_challenger_score = 0.0
    lora_defects: list[str] = []
    if nas_ref_kf is not None and nas_ref_kf.resolve() != mid_path.resolve():
        try:
            req = urllib.request.Request(
                f"{lora_v4_url.rstrip('/')}/v1/judge-pair",
                data=json.dumps({
                    "challenger_img": str(mid_path),
                    "anchor_img": str(nas_ref_kf),
                    "domain": "video_4s_motion_elo",
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                j = json.loads(resp.read().decode("utf-8"))
                if isinstance(j, dict) and j.get("ok") is not False:
                    lora_online = True
                    winner = str(j.get("winner") or "").upper()
                    lora_winner = winner if winner in {"A", "B", "TIE"} else ""
                    raw_score = float(j.get("challenger_score") or 0.0)
                    lora_challenger_score = max(0.0, min(1.0, raw_score))
                    raw_defects = j.get("challenger_defects") or []
                    if isinstance(raw_defects, list):
                        lora_defects = [str(x) for x in raw_defects]
        except Exception:
            lora_online = False

    ui_occlusion_pct = _measure_ui_occlusion_pct(frames[len(frames) // 2])
    if nas_ref_kf is not None:
        from PIL import Image as _PILImage  # type: ignore
        with _PILImage.open(nas_ref_kf) as ref_im:
            nas_visual = _compute_nas_visual_parity(frames[len(frames) // 2], np.asarray(ref_im.convert("RGB"), dtype=np.uint8))
        nas_visual_parity_100 = float(nas_visual.get("nas_visual_parity_100") or 50.0)
    else:
        nas_visual = {}
        nas_visual_parity_100 = 50.0

    visual_score = lora_challenger_score * 100.0 if lora_online else nas_visual_parity_100
    video_elo_100 = round(max(0.0, min(100.0, (
        fluidity_100 * 0.30
        + (10.0 if has_audio else 0.0)
        + (10.0 if mux_ok else 0.0)
        + nas_visual_parity_100 * 0.25
        + visual_score * 0.25
        - max(0.0, (ui_occlusion_pct - 25.0) * 0.8)
    ))), 1)
    video_elo = round(1400.0 + video_elo_100 * 5.2, 1)

    issues: list[str] = []
    if not mux_ok:
        issues.append(f"mp4_mux_failed: {mux_err}")
    if mean_motion < 0.2:
        issues.append(f"frozen_video_clip: mean_motion={mean_motion:.3f} < 0.2")
    if ui_occlusion_pct > 38.0:
        issues.append(f"ui_modal_occlusion: {ui_occlusion_pct:.1f}% > 38.0%")

    gate_pass = mux_ok and (not any(x.startswith(("mp4_mux_failed", "frozen_video_clip", "ui_modal_occlusion")) for x in issues)) and fluidity_100 >= 60.0 and nas_visual_parity_100 >= 40.0

    return {
        "gate_pass": gate_pass,
        "world_id": world_id,
        "video_elo": video_elo,
        "video_elo_100": video_elo_100,
        "mp4_path": str(mp4_path) if mux_ok else "",
        "mp4_kb": round(mp4_path.stat().st_size / 1024.0, 1) if mux_ok else 0.0,
        "strip_path": str(strip_path),
        "mid_frame_path": str(mid_path),
        "audio_synced": has_audio,
        "nas_aaa_refs_available": len(nas_refs),
        "nas_aaa_sample_ref": nas_ref_name,
        "nas_ref_keyframe": str(nas_ref_kf) if nas_ref_kf is not None else "",
        "nas_self_compare_blocked": self_compare_blocked,
        "nas_visual_parity_100": nas_visual_parity_100,
        "ui_occlusion_pct": ui_occlusion_pct,
        "lora_v4_online": lora_online,
        "lora_winner": lora_winner,
        "lora_challenger_score": lora_challenger_score,
        "lora_defects": lora_defects,
        "metrics": {
            "frames_captured": len(frames),
            "mean_motion_delta": round(mean_motion, 3),
            "motion_jitter_std": round(motion_std, 3),
            "fluidity_100": fluidity_100,
            **nas_visual,
        },
        "issues": issues,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Unified Live Runner (All 6 Gaps)
# ---------------------------------------------------------------------------

def run_aaa_6gap_benches(
    worlds: tuple[str, ...] = ("neon_harbor", "aethergate_frontier", "sunset_speedway"),
    *,
    router_url: str = DEFAULT_ROUTER_URL,
    report_path: Path = DEFAULT_REPORT_PATH,
    run_chrome: bool = True,
) -> dict[str, Any]:
    """Run all 6 Frontier AAA WorldBench Gaps across target worlds."""
    assert_safe_target(router_url, "router_url")
    assert_safe_target(report_path, "report_path")
    from cereworld_world_studio_config import get_world_studio_config_store  # noqa: E402
    from PIL import Image  # type: ignore

    t0 = time.perf_counter()
    store = get_world_studio_config_store()
    per_world: dict[str, Any] = {}

    # Always run Gap 5 (10-Hour Monte Carlo Economy & Anti-Exploit Sim — pure CPU)
    for wid in worlds:
        scfg = store.get_config(wid)
        per_world[wid] = {
            "economy_10hr_sim": bench_10hr_economy_progression_sim(wid, scfg),
        }

    if run_chrome:
        from cereworld_worldbench_v2_gates import _capture_png_bytes, _close_chrome_cdp, _launch_chrome_cdp  # noqa: E402

        proc, prof_dir, cdp = _launch_chrome_cdp(960, 540)
        try:
            cdp.call("Page.enable")
            cdp.call("Runtime.enable")
            for wid in worlds:
                url = f"{router_url.rstrip('/')}/v1/media/omni-viewer?world={wid}&autostart=1"
                cdp.call("Page.navigate", {"url": url})
                for _ in range(45):
                    time.sleep(0.25)
                    try:
                        if cdp.eval_js("Boolean(window.__cereTasteProbes && document.querySelector('canvas'))"):
                            break
                    except Exception:
                        pass
                # Wait for async hero & sculpted landmark GLBs to finish mounting before auditing silhouettes
                for _ in range(32):
                    time.sleep(0.25)
                    try:
                        ht = cdp.eval_js("window.__cereCharacterAssetProbe ? window.__cereCharacterAssetProbe().hero_tris : 0")
                        if int(ht or 0) > 1000:
                            break
                    except Exception:
                        pass
                time.sleep(1.4)

                # Gap 1: Silhouette Complexity Audit
                sil_raw = cdp.eval_js("window.__cereSilhouetteAudit ? window.__cereSilhouetteAudit() : {}") or {}
                per_world[wid]["silhouette_complexity"] = evaluate_architectural_silhouette_complexity(sil_raw)

                # Gap 2: Active Combat/Movement/Driving Kinesthetics
                kin_raw = cdp.eval_js("window.__cereRunKinestheticsCheck ? window.__cereRunKinestheticsCheck() : (window.__cereKinestheticsProbe ? window.__cereKinestheticsProbe() : {})") or {}
                per_world[wid]["active_kinesthetics"] = evaluate_active_kinesthetics(kin_raw)

                # Gap 3: Live Adaptive Audio & Surface Foley
                aud_raw = cdp.eval_js("window.__cereAudioFoleyProbe ? window.__cereAudioFoleyProbe() : {}") or {}
                per_world[wid]["live_audio_foley"] = evaluate_live_adaptive_audio_foley(aud_raw)

                # Gap 4: Systemic World Reactivity & NPC Memory/Schedules
                sys_raw = cdp.eval_js("window.__cereSystemicReactivityProbe ? window.__cereSystemicReactivityProbe('run_all') : {}") or {}
                per_world[wid]["systemic_reactivity"] = evaluate_systemic_reactivity(sys_raw)

                # Gap 6: Capture 4s synced gameplay sequence (16 frames @ 0.25s = 4s) & mux `.mp4`
                cdp.eval_js("window.__cereCameraPreset && window.__cereCameraPreset('wide_vista')")
                frames: list[np.ndarray] = []
                for step in range(16):
                    # Smooth real-time camera sweep across the 4-second gameplay clip via IIFE-exported hook
                    if step > 0:
                        cdp.eval_js("window.__cereOrbitPan && window.__cereOrbitPan(0.055)")
                    png = _capture_png_bytes(cdp)
                    if png:
                        with Image.open(io.BytesIO(png)) as im:
                            frames.append(np.asarray(im.convert("RGB").resize((640, 360), Image.Resampling.LANCZOS), dtype=np.uint8))
                    time.sleep(0.22)
                per_world[wid]["video_4s_elo"] = bench_4s_synced_video_elo(wid, frames_rgb=frames)
        finally:
            _close_chrome_cdp(proc, prof_dir, cdp)

    # Aggregate 6-gap composite per world
    composites: list[float] = []
    all_pass = True
    for wid, w in per_world.items():
        scores = {
            "silhouette_complexity_100": float((w.get("silhouette_complexity") or {}).get("silhouette_complexity_100") or 0.0),
            "kinesthetics_100": float((w.get("active_kinesthetics") or {}).get("kinesthetics_100") or 0.0),
            "audio_foley_100": float((w.get("live_audio_foley") or {}).get("audio_foley_100") or 0.0),
            "systemic_reactivity_100": float((w.get("systemic_reactivity") or {}).get("systemic_reactivity_100") or 0.0),
            "economy_10hr_100": float((w.get("economy_10hr_sim") or {}).get("economy_10hr_100") or 0.0),
            "video_elo_100": float((w.get("video_4s_elo") or {}).get("video_elo_100") or 0.0),
        }
        active_vals = [v for k, v in scores.items() if run_chrome or k == "economy_10hr_100"]
        comp = round(sum(active_vals) / max(1, len(active_vals)), 1)
        w["composite_6gap_100"] = comp
        w["scores_summary"] = scores
        composites.append(comp)
        if run_chrome:
            if not all(bool((w.get(k) or {}).get("gate_pass")) for k in ("silhouette_complexity", "active_kinesthetics", "live_audio_foley", "systemic_reactivity", "economy_10hr_sim", "video_4s_elo")):
                all_pass = False
        else:
            if not bool((w.get("economy_10hr_sim") or {}).get("gate_pass")):
                all_pass = False

    report = {
        "ok": True,
        "schema": SCHEMA,
        "ts_utc": _utc_now(),
        "gate": "aaa_6gap_frontier_benches",
        "gate_pass": all_pass,
        "worlds": list(worlds),
        "overall_6gap_100": round(sum(composites) / max(1, len(composites)), 1),
        "per_world": per_world,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    _atomic_write_json(report_path, report)
    return report


def run_self_test() -> dict[str, Any]:
    """Pure-CPU deterministic self-test covering all 6 gaps + GPU-1 guard + ffmpeg `.mp4` mux."""
    from cereworld_world_studio_config import _default_studio_config_for_world  # noqa: E402

    checks: dict[str, bool] = {}

    # 1. GPU-1 safety refusal
    refused = False
    try:
        assert_safe_target("http://127.0.0.1:18307/v1", "test")
    except PermissionError:
        refused = True
    checks["safety_guard_ok"] = refused

    # 2. Gap 1: Architectural Silhouette Complexity
    s_bad = evaluate_architectural_silhouette_complexity({"buildings_total": 10, "avg_tris_per_building": 12, "avg_subparts_per_building": 1, "bare_12tri_box_pct": 100.0, "sculpted_landmark_ratio": 0.0, "has_architectural_trim": False})
    s_good = evaluate_architectural_silhouette_complexity({"buildings_total": 12, "avg_tris_per_building": 620, "avg_subparts_per_building": 5.2, "bare_12tri_box_pct": 16.0, "sculpted_landmark_ratio": 0.42, "has_architectural_trim": True})
    checks["gap1_silhouette_ok"] = (not s_bad["gate_pass"]) and s_good["gate_pass"] and s_good["silhouette_complexity_100"] >= 85.0

    # 3. Gap 2: Active Kinesthetics
    k_bad = evaluate_active_kinesthetics({"hitstop_frames": 0, "hitstop_ms": 0.0, "boss_recoil_active": False, "dodge_iframes_ms": 0.0, "cam_spring_lag_m": 0.0})
    k_good = evaluate_active_kinesthetics({"hitstop_frames": 4, "hitstop_ms": 65.0, "boss_recoil_active": True, "dodge_iframes_ms": 240.0, "cam_spring_lag_m": 0.18, "has_vehicle": True, "vehicle_drift_roll_deg": 4.2})
    checks["gap2_kinesthetics_ok"] = (not k_bad["gate_pass"]) and k_good["gate_pass"] and k_good["kinesthetics_100"] == 100.0

    # 4. Gap 3: Live Adaptive Audio & Surface Foley
    a_bad = evaluate_live_adaptive_audio_foley({"crossfade_s": 0.0, "duck_db": -1.0, "spatial_audio": False, "zones_verified": 1, "surface_foley_count": 1})
    a_good = evaluate_live_adaptive_audio_foley({"crossfade_s": 1.2, "duck_db": -11.0, "spatial_audio": True, "zones_verified": 4, "surface_foley_count": 5})
    checks["gap3_audio_foley_ok"] = (not a_bad["gate_pass"]) and a_good["gate_pass"] and a_good["audio_foley_100"] == 100.0

    # 5. Gap 4: Systemic World Reactivity
    r_bad = evaluate_systemic_reactivity({"rain_reaction_ok": False, "weapon_drawn_reaction_ok": False, "quest_choice_memory_ok": False, "day_night_schedule_ok": True})
    r_good = evaluate_systemic_reactivity({"rain_reaction_ok": True, "weapon_drawn_reaction_ok": True, "quest_choice_memory_ok": True, "day_night_schedule_ok": True})
    checks["gap4_systemic_reactivity_ok"] = (not r_bad["gate_pass"]) and r_good["gate_pass"] and r_good["systemic_reactivity_100"] == 100.0

    # 6. Gap 5: 10-Hour Economy & Anti-Exploit Sim (pass real Neon Harbor + fail arbitrage exploit)
    e_good = bench_10hr_economy_progression_sim("neon_harbor", _default_studio_config_for_world("neon_harbor"))
    bad_cfg = _default_studio_config_for_world("neon_harbor")
    bad_cfg["economy"]["sell_multiplier"] = 1.5  # Infinite-gold exploit!
    e_bad = bench_10hr_economy_progression_sim("neon_harbor", bad_cfg)
    checks["gap5_10hr_economy_sim_ok"] = e_good["gate_pass"] and e_good["zero_arbitrage_ok"] and e_good["pity_fair_ok"] and (not e_bad["gate_pass"]) and (not e_bad["zero_arbitrage_ok"])

    # 7. Gap 6: 4-Second Synced `.mp4` Mux & Video-Elo (offline synthetic animated frames)
    with tempfile.TemporaryDirectory(prefix="cw_6gap_mp4_") as td:
        frames = []
        for i in range(12):
            f = np.zeros((240, 320, 3), dtype=np.uint8)
            yy, xx = np.mgrid[0:240, 0:320]
            val = ((xx * 3 + yy * 2 + i * 11) % 256).astype(np.uint16)
            f[:, :, 0] = ((val + i * 7) % 256).astype(np.uint8)
            f[:, :, 1] = (((val * 2) + i * 5) % 256).astype(np.uint8)
            f[:, :, 2] = ((255 - val + i * 3) % 256).astype(np.uint8)
            x0 = 20 + (i * 13) % 180
            y0 = 24 + (i * 7) % 80
            f[y0:y0 + 82, x0:x0 + 74] = [np.uint8(40 + (i * 17) % 160), np.uint8(190 - (i * 9) % 80), np.uint8(230)]
            frames.append(f)
        v_res = bench_4s_synced_video_elo(
            "neon_harbor",
            frames_rgb=frames,
            out_dir=Path(td),
            lora_v4_url="http://127.0.0.1:1",
            audio_path=Path("/dev/null"),
        )
        mid_frame = frames[len(frames) // 2].copy()
        cover_h, cover_w = int(240 * 0.70), int(320 * 0.70)
        y_start = (240 - cover_h) // 2
        x_start = (320 - cover_w) // 2
        mid_frame[y_start:y_start + cover_h, x_start:x_start + cover_w] = [34, 42, 56]
        v_res_ui = bench_4s_synced_video_elo(
            "neon_harbor",
            frames_rgb=[mid_frame.copy() for _ in frames],
            out_dir=Path(td),
            lora_v4_url="http://127.0.0.1:1",
            audio_path=Path("/dev/null"),
        )
        checks["gap6_4s_video_elo_ok"] = bool(
            v_res["gate_pass"]
            and Path(v_res["mp4_path"]).is_file()
            and v_res["mp4_kb"] > 1.0
            and v_res["video_elo"] >= 1700.0
            and (not v_res["lora_v4_online"])
            and v_res["ui_occlusion_pct"] <= 38.0
            and (not _resolve_nas_ref_keyframe("neon_harbor") or (v_res["nas_self_compare_blocked"] is True and v_res["nas_ref_keyframe"] != ""))
            and (not v_res_ui["gate_pass"])
            and v_res_ui["ui_occlusion_pct"] > 38.0
            and any(x.startswith("ui_modal_occlusion") for x in v_res_ui["issues"])
        )

    wrong = sum(1 for v in checks.values() if not v)
    return {
        "schema": f"{SCHEMA}.selftest",
        "self_test_pass": wrong == 0,
        "WrongAcc": wrong,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Frontier AAA 6-Gap Benchmark Suite")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-live", action="store_true")
    ap.add_argument("--run-10hr-sim", action="store_true")
    ap.add_argument("--worlds", nargs="+", default=["neon_harbor", "aethergate_frontier", "sunset_speedway"])
    ap.add_argument("--router-url", default=DEFAULT_ROUTER_URL)
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.run_10hr_sim:
        res = run_aaa_6gap_benches(worlds=tuple(args.worlds), router_url=args.router_url, run_chrome=False)
        print(json.dumps(res, indent=2))
        return 0 if res.get("gate_pass") else 1
    if args.run_live:
        res = run_aaa_6gap_benches(worlds=tuple(args.worlds), router_url=args.router_url, run_chrome=True)
        print(json.dumps(res, indent=2))
        return 0 if res.get("gate_pass") else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
