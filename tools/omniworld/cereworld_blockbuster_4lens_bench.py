#!/usr/bin/env python3
"""CereWorld WorldBench v5.0 — 4-Lens Blockbuster Suite (Gates 57-60 / Dimensions 74-77).

Implements the 4 expert blockbuster evaluation lenses across all 8+ canonical CereWorlds:
  - Gate 57 / Dim 74 (Game Designer)   : Kinesthetics/Juice, 40-Second Sightline & POI Density,
                                         Emergent Systems Cross-Talk Matrix, Zero-Wiki 5-Min Funnel.
  - Gate 58 / Dim 75 (Art Director)    : Grayscale 3-Plane Value Hierarchy & Figure-Ground Contrast,
                                         Cross-Camera Relight Lock, Motion Temporal Shimmer/Boiling,
                                         Contact Grounding & Human-Scale Ratio.
  - Gate 59 / Dim 76 (Game Critic)     : Anti-AI-Slop Writing & Lexical Distinctness, Voice Prosody
                                         & Speaker Spread (catches monotone exaggeration clusters),
                                         Emotional Pacing Waveform, Watercooler Peak-End Setpieces.
  - Gate 60 / Dim 77 (Game Tech Expert): Live AxonGFX + Sensory v9 Tail Latency (P50/P95/P99/1% Low,
                                         0 hitches >50ms), GPU Budget & KTX2/SHM Residency,
                                         H.264 NVENC/WebCodecs ABR Integrity, NavMesh/Camera-Anchor Sweep.

Usage:
  python3 cereworld_blockbuster_4lens_bench.py --self-test
  python3 cereworld_blockbuster_4lens_bench.py --worlds all --live --out-json /var/lib/axon-forge/telemetry/cereworld_4lens_blockbuster_bench.json
"""
from __future__ import annotations

import argparse
import base64
import collections
import io
import json
import math
import os
import re
import statistics
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

SCHEMA = "cereworld.blockbuster_4lens_bench.v1"
ALL_8_WORLDS: tuple[str, ...] = (
    "aethergate_frontier",
    "neon_harbor",
    "zen_sanctuary",
    "sunset_speedway",
    "sunken_catacombs",
    "chat_sandbox",
    "founders_campus",
    "taste_arena",
)
# Alias matching the ALL_WORLDS naming used by the other WorldBench suites.
ALL_WORLDS: tuple[str, ...] = ALL_8_WORLDS
DEFAULT_MEDIA_DIR = Path("/var/lib/axon-forge/media")
DEFAULT_VO_JSON = Path("/var/lib/axon-forge/telemetry/cereworld_chatterbox_acted_vo.json")
DEFAULT_FPS_JSON = Path("/var/lib/axon-forge/telemetry/cereworld_max_fps_goal_benchmark.json")
DEFAULT_OUT_JSON = Path("/var/lib/axon-forge/telemetry/cereworld_4lens_blockbuster_bench.json")
RENDERER_PATH = _THIS_DIR / "cereworld_three_pbr_renderer.py"

FROZEN_BASELINES: frozenset[str] = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})

BANNED_AI_SLOP_PHRASES: tuple[str, ...] = (
    "delve into",
    "rich tapestry",
    "tapestry of",
    "certainly!",
    "as an ai",
    "testament to",
    "in this vibrant",
    "it is important to note",
    "embark on a journey",
    "beacon of hope",
    "symphony of",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _safe_out_path(path: Path) -> Path:
    if path.name in FROZEN_BASELINES:
        raise ValueError(f"Refusing to modify frozen baseline: {path}")
    return path


def _count_world_files(media_dir: Path, world_id: str, subdir: str, suffix: str) -> list[Path]:
    wid_l = world_id.lower()
    suf_l = suffix.lower()
    hits: list[Path] = []
    for base in (media_dir / world_id / subdir, media_dir / subdir / world_id, media_dir / subdir):
        if not base.is_dir():
            continue
        try:
            names = sorted(os.listdir(base))
        except OSError:
            continue
        for name in names:
            nl = name.lower()
            if not nl.endswith(suf_l):
                continue
            p = base / name
            if not p.is_file():
                continue
            if base == (media_dir / subdir) and wid_l not in nl:
                continue
            hits.append(p)
    seen: set[str] = set()
    out: list[Path] = []
    for p in hits:
        rp = os.path.realpath(p)
        if rp not in seen:
            seen.add(rp)
            out.append(p)
    return out


def _http_post_json(base_url: str, path: str, payload: dict[str, Any], timeout: float = 15.0) -> dict[str, Any] | None:
    try:
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def _decode_data_url_rgb(data_url: str) -> np.ndarray | None:
    if not data_url or "," not in data_url:
        return None
    try:
        raw = base64.b64decode(data_url.split(",", 1)[1])
        with Image.open(io.BytesIO(raw)) as im:
            return np.asarray(im.convert("RGB"), dtype=np.float32)
    except Exception:
        return None


def _load_wsc_config(world_id: str) -> dict[str, Any]:
    try:
        import cereworld_world_studio_config as wsc  # type: ignore[import-not-found]
        return wsc.WorldStudioConfigStore().get_config(world_id) or {}
    except Exception:
        return {}


def _load_cerelegends_snapshot(world_id: str) -> dict[str, Any]:
    try:
        from cereworld_cerelegends_engine import get_default_engine  # type: ignore[import-not-found]
        return get_default_engine().get_world_snapshot(world_id) or {}
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# Pure Evaluators (Deterministic, Independently Unit-Testable)
# ---------------------------------------------------------------------------

def evaluate_grayscale_value_hierarchy(rgb_f32: np.ndarray) -> dict[str, Any]:
    """Art Director Squint Test: 3-plane depth value separation + figure-ground contrast."""
    if rgb_f32.ndim != 3 or rgb_f32.shape[2] < 3 or rgb_f32.shape[0] < 16 or rgb_f32.shape[1] < 16:
        return {"score_25": 0.0, "plane_spread": 0.0, "figure_ground_delta": 0.0, "dynamic_range": 0.0, "flat_image": True}
    luma = 0.2126 * rgb_f32[:, :, 0] + 0.7152 * rgb_f32[:, :, 1] + 0.0722 * rgb_f32[:, :, 2]
    h, w = luma.shape
    top_bg = float(luma[: h // 3, :].mean())
    mid_focus = float(luma[h // 3 : (2 * h) // 3, :].mean())
    bot_fg = float(luma[(2 * h) // 3 :, :].mean())
    plane_spread = max(top_bg, mid_focus, bot_fg) - min(top_bg, mid_focus, bot_fg)

    # Center foreground focal ROI vs surrounding perimeter
    cy0, cy1 = int(h * 0.35), int(h * 0.85)
    cx0, cx1 = int(w * 0.25), int(w * 0.75)
    center = luma[cy0:cy1, cx0:cx1]
    mask = np.ones_like(luma, dtype=bool)
    mask[cy0:cy1, cx0:cx1] = False
    surround = luma[mask]
    fg_delta = abs(float(center.mean()) - float(surround.mean()))
    fg_std = float(center.std())

    p5, p95 = float(np.percentile(luma, 5)), float(np.percentile(luma, 95))
    dyn_range = p95 - p5
    flat_image = (dyn_range < 22.0) or (fg_std < 8.0)

    pts = 0.0
    if not flat_image:
        pts += min(9.0, (plane_spread / 28.0) * 9.0)
        pts += min(8.0, (max(fg_delta, fg_std * 0.45) / 22.0) * 8.0)
        pts += min(8.0, (dyn_range / 120.0) * 8.0)
    return {
        "score_25": round(min(25.0, pts), 2),
        "top_bg_luma": round(top_bg, 2),
        "mid_focus_luma": round(mid_focus, 2),
        "bot_fg_luma": round(bot_fg, 2),
        "plane_spread": round(plane_spread, 2),
        "figure_ground_delta": round(fg_delta, 2),
        "center_contrast_std": round(fg_std, 2),
        "dynamic_range": round(dyn_range, 2),
        "flat_image": flat_image,
    }


def evaluate_anti_slop_dialogue(texts: list[str]) -> dict[str, Any]:
    """Blockbuster Critic Anti-AI-Slop & Lexical Distinctness evaluator."""
    cleaned = [str(t).strip() for t in texts if isinstance(t, str) and len(str(t).strip()) >= 8]
    if not cleaned:
        return {"score_25": 0.0, "samples": 0, "slop_hits": 0, "slop_phrases": [], "dup_ratio": 1.0, "lexical_diversity": 0.0}

    slop_hits: list[str] = []
    norm_lines: list[str] = []
    all_tokens: list[str] = []
    for line in cleaned:
        low = line.lower()
        for phrase in BANNED_AI_SLOP_PHRASES:
            if phrase in low:
                slop_hits.append(phrase)
        norm = re.sub(r"[^a-z0-9\s]+", "", low).strip()
        if norm:
            norm_lines.append(norm)
            all_tokens.extend(w for w in norm.split() if len(w) >= 4)

    dup_ratio = 1.0 - (len(set(norm_lines)) / max(1, len(norm_lines)))
    lex_div = len(set(all_tokens)) / max(1, len(all_tokens))
    # For large corpora (>300 tokens), Type-Token Ratio naturally compresses; scale fairly
    ttr_norm = min(1.0, lex_div / (0.32 if len(all_tokens) > 250 else 0.45))

    slop_penalty = min(16.0, len(slop_hits) * 4.5)
    dup_penalty = min(10.0, max(0.0, dup_ratio - 0.10) * 25.0)
    score = max(0.0, min(25.0, 15.0 + 10.0 * ttr_norm - slop_penalty - dup_penalty))
    return {
        "score_25": round(score, 2),
        "samples": len(cleaned),
        "slop_hits": len(slop_hits),
        "slop_phrases": sorted(set(slop_hits)),
        "dup_ratio": round(dup_ratio, 4),
        "lexical_diversity": round(lex_div, 4),
    }


def evaluate_voice_prosody_spread(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Audit speaker diversity and catch monotone exaggeration/timbre clusters (>60%)."""
    if not entries:
        return {
            "score_25": 0.0,
            "voice_count": 0,
            "unique_timbres": 0,
            "max_exag_cluster_ratio": 1.0,
            "monotone_cluster_flagged": True,
        }
    timbres = {str(e.get("speaker_timbre_ref") or e.get("voice_id") or "") for e in entries if e.get("speaker_timbre_ref") or e.get("voice_id")}
    exags = [round(float(e.get("exaggeration", 0.5)), 2) for e in entries if "exaggeration" in e]
    f0_stds = [float(e.get("f0_inflection_std_hz", 0.0)) for e in entries if "f0_inflection_std_hz" in e]
    counts = collections.Counter(exags) if exags else collections.Counter([0.5])
    top_val, top_cnt = counts.most_common(1)[0]
    max_cluster_ratio = top_cnt / max(1, len(exags) or len(entries))
    flagged = max_cluster_ratio > 0.60

    pts = 0.0
    pts += min(8.0, (len(entries) / 10.0) * 8.0)
    pts += min(7.0, (len(timbres) / 4.0) * 7.0)
    if not flagged:
        pts += 10.0
    else:
        # Linear penalty above 60% cluster concentration
        pts += max(0.0, 10.0 * (1.0 - (max_cluster_ratio - 0.60) / 0.40))
    return {
        "score_25": round(min(25.0, pts), 2),
        "voice_count": len(entries),
        "unique_timbres": len(timbres),
        "unique_exaggerations": len(counts),
        "dominant_exaggeration": top_val,
        "max_exag_cluster_ratio": round(max_cluster_ratio, 4),
        "mean_f0_inflection_std_hz": round(statistics.mean(f0_stds), 2) if f0_stds else 0.0,
        "monotone_cluster_flagged": flagged,
    }


def compute_frame_tail_metrics(intervals_ms: list[float]) -> dict[str, Any]:
    """Compute honest P50 / P95 / P99 / 1% Low FPS and hitch counts (>50ms)."""
    clean = [float(x) for x in intervals_ms if x > 0.0]
    if not clean:
        return {"samples": 0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "fps_mean": 0.0, "fps_1pct_low": 0.0, "hitches_gt50ms": 0}
    arr = np.asarray(clean, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    p99 = float(np.percentile(arr, 99))
    mean_ms = float(arr.mean())
    hitches = int(np.sum(arr > 50.0))
    return {
        "samples": len(clean),
        "p50_ms": round(p50, 3),
        "p95_ms": round(p95, 3),
        "p99_ms": round(p99, 3),
        "fps_mean": round(1000.0 / max(mean_ms, 0.01), 2),
        "fps_1pct_low": round(1000.0 / max(p99, 0.01), 2),
        "hitches_gt50ms": hitches,
    }


# ---------------------------------------------------------------------------
# Gate 57 (Dim 74): Game Designer Lens
# ---------------------------------------------------------------------------

def run_gate57_game_designer(
    *,
    worlds: tuple[str, ...] = ALL_8_WORLDS,
    media_dir: Path = DEFAULT_MEDIA_DIR,
    base_url: str | None = None,
) -> dict[str, Any]:
    rsrc = RENDERER_PATH.read_text(encoding="utf-8", errors="ignore") if RENDERER_PATH.is_file() else ""
    juice_tokens = (
        "__cereRunKinestheticsCheck",
        "hitStop",
        "cameraShake",
        "coyote",
        "jumpBuffer",
        "playSurfaceFoley",
    )
    juice_hits = [tok for tok in juice_tokens if tok.lower() in rsrc.lower()]

    crosstalk_pairs = {
        "weather_surface_handling": ("weather", "puddle", "rain", "wet"),
        "fire_water_destructibles": ("voronoi", "shallow_water", "niagara"),
        "npc_scars_pets": ("personal_scar", "pet", "companion"),
        "acoustics_zones": ("setAcousticZone", "startAdaptiveStems", "playSurfaceFoley"),
        "season_festival_lighting": ("festival", "season", "lut"),
    }
    wired_pairs = {
        k: any(tok.lower() in rsrc.lower() for tok in toks)
        for k, toks in crosstalk_pairs.items()
    }
    crosstalk_count = sum(1 for v in wired_pairs.values() if v)

    per_world: dict[str, Any] = {}
    global_gaps: list[str] = []
    for wid in worlds:
        gaps: list[str] = []
        cfg = _load_wsc_config(wid)
        mr = cfg.get("minigames_and_rules") if isinstance(cfg.get("minigames_and_rules"), dict) else {}
        missions = [m for m in (cfg.get("missions") or []) if isinstance(m, dict)]
        dialogue = cfg.get("dialogue") if isinstance(cfg.get("dialogue"), (dict, list)) else {}

        # Sub-pillar 1: Kinesthetic Juice & Input-to-Reaction (25 pts)
        move_spd = float(mr.get("move_speed_scale") or 1.0)
        grav = float(mr.get("gravity_scale") or 1.0)
        phys_ok = (0.5 <= move_spd <= 2.5) and (0.5 <= grav <= 2.5)
        p1 = (10.0 if phys_ok else 0.0) + min(15.0, (len(juice_hits) / 4.0) * 15.0)
        if len(juice_hits) < 4:
            gaps.append(f"{wid}: kinesthetics hooks present {len(juice_hits)}/6 ({juice_hits})")

        # Sub-pillar 2: 40-Second Sightline & POI Density (25 pts)
        landmarks = _count_world_files(media_dir, wid, "landmarks_interiors", ".glb")
        vistas = _count_world_files(media_dir, wid, "vista_framing_kits", ".glb")
        rigs = _count_world_files(media_dir, wid, "cinematic_camera_rigs", ".json")
        rail_count = 0
        distinct_districts: set[str] = set()
        for rp in rigs:
            try:
                rd = json.loads(rp.read_text(encoding="utf-8"))
                rails = rd.get("rails") if isinstance(rd, dict) else []
                if isinstance(rails, list):
                    rail_count += len(rails)
                    for r in rails:
                        if isinstance(r, dict) and r.get("district"):
                            distinct_districts.add(str(r["district"]))
            except Exception:
                pass
        p2 = (
            min(8.0, (len(landmarks) / 3.0) * 8.0)
            + min(7.0, (len(vistas) / 2.0) * 7.0)
            + min(5.0, (rail_count / 6.0) * 5.0)
            + min(5.0, (len(distinct_districts) / 4.0) * 5.0)
        )
        if len(distinct_districts) < 4:
            gaps.append(f"{wid}: sightline districts={len(distinct_districts)} (<4)")

        # Sub-pillar 3: Emergent Systems Cross-Talk Matrix (25 pts)
        scars = _count_world_files(media_dir, wid, "scars_hero", ".glb")
        pets = _count_world_files(media_dir, wid, "companion_pets", ".glb")
        destruct = _count_world_files(media_dir, wid, "cerebuild_destructibles_cloth", ".glb")
        reactive = _count_world_files(media_dir, wid, "reactive_props_decals", ".glb")
        p3 = (
            min(15.0, (crosstalk_count / 5.0) * 15.0)
            + (3.0 if len(scars) >= 6 else 0.0)
            + (3.0 if len(pets) >= 2 else 0.0)
            + (2.0 if len(destruct) >= 4 else 0.0)
            + (2.0 if len(reactive) >= 2 else 0.0)
        )

        # Sub-pillar 4: Zero-Wiki Cold-Start 5-Min Funnel (25 pts)
        maps_2d = _count_world_files(media_dir, wid, "world_maps_2d", ".png")
        hud_frames = _count_world_files(media_dir, wid, "diegetic_ui_frames", ".png")
        signage = _count_world_files(media_dir, wid, "signage", ".glb")
        has_starter_mission = len(missions) >= 1
        has_dialogue = bool(dialogue)
        p4 = (
            (8.0 if has_starter_mission else 0.0)
            + (6.0 if has_dialogue else 0.0)
            + (4.0 if maps_2d else 0.0)
            + (4.0 if hud_frames else 0.0)
            + (3.0 if len(signage) >= 2 else 0.0)
        )
        if not has_starter_mission:
            gaps.append(f"{wid}: missing starter mission for 60s cold-start funnel")

        score = round(min(100.0, p1 + p2 + p3 + p4), 2)
        per_world[wid] = {
            "dim74_game_designer_feel_sightlines_crosstalk": score,
            "subchecks": {
                "kinesthetic_juice_25": round(p1, 2),
                "sightline_40s_poi_25": round(p2, 2),
                "systems_crosstalk_25": round(p3, 2),
                "cold_start_5min_25": round(p4, 2),
                "juice_hooks": juice_hits,
                "wired_crosstalk_pairs": wired_pairs,
                "distinct_districts": len(distinct_districts),
                "camera_rails": rail_count,
                "missions_count": len(missions),
            },
            "honest_gaps": gaps,
        }
        global_gaps.extend(gaps)

    mean_score = round(statistics.mean(v["dim74_game_designer_feel_sightlines_crosstalk"] for v in per_world.values()), 2) if per_world else 0.0
    return {
        "schema": SCHEMA,
        "gate": 57,
        "name": "game_designer_feel_sightlines_crosstalk",
        "ts_utc": _utc_now(),
        "gate_pass": mean_score >= 85.0,
        "mean_dim74": mean_score,
        "per_world": per_world,
        "honest_gaps": global_gaps[:20],
    }


# ---------------------------------------------------------------------------
# Gate 58 (Dim 75): Art Director Lens
# ---------------------------------------------------------------------------

def run_gate58_art_director(
    *,
    worlds: tuple[str, ...] = ALL_8_WORLDS,
    media_dir: Path = DEFAULT_MEDIA_DIR,
    base_url: str = "http://127.0.0.1:18496",
    live: bool = False,
) -> dict[str, Any]:
    per_world: dict[str, Any] = {}
    global_gaps: list[str] = []

    for wid in worlds:
        gaps: list[str] = []
        id_locks = _count_world_files(media_dir, wid, "identity_locks", ".json")
        luts = _count_world_files(media_dir, wid, "biome_lut_postpacks", ".cube")
        transitions = _count_world_files(media_dir, wid, "terrain_transitions", ".glb")

        if live:
            sid = f"g58-art-{wid}"
            pan_frames: list[np.ndarray] = []
            last_res: dict[str, Any] | None = None
            reproj_seen = False
            for i in range(4):
                res = _http_post_json(base_url, "/v1/cereworld/axongfx/stream_frame", {
                    "world_id": wid, "width": 640, "height": 360,
                    "season": "day", "lens": "photoreal_cinema",
                    "session_id": sid, "yaw": round(0.015 * i, 4), "pitch": -0.05,
                })
                if res and res.get("ok"):
                    last_res = res
                    if (res.get("temporal_lock") or {}).get("reprojected"):
                        reproj_seen = True
                    arr = _decode_data_url_rgb(str(res.get("data_url") or ""))
                    if arr is not None:
                        pan_frames.append(arr)

            # Scene-cut test (+2.0 rad jump)
            cut_res = _http_post_json(base_url, "/v1/cereworld/axongfx/stream_frame", {
                "world_id": wid, "width": 640, "height": 360,
                "season": "day", "lens": "photoreal_cinema",
                "session_id": sid, "yaw": 2.15, "pitch": -0.05,
            })

            if pan_frames and last_res:
                vh = evaluate_grayscale_value_hierarchy(pan_frames[0])
                p1 = vh["score_25"]
                if vh["flat_image"]:
                    gaps.append(f"{wid}: live rendered frame failed grayscale value hierarchy (flat/low contrast)")

                rl = last_res.get("relight_lock") or {}
                ec = float(rl.get("edge_corr") if rl.get("edge_corr") is not None else last_res.get("edge_corr", 0.0))
                sig_err = float(rl.get("signage_max_abs_err", 1.0))
                guard_pass = str(last_res.get("guard_verdict") or "") == "PASS"
                p2 = (
                    (12.0 if ec >= 0.90 else max(0.0, (ec / 0.90) * 12.0))
                    + (8.0 if sig_err == 0.0 else 0.0)
                    + (5.0 if guard_pass and bool(id_locks) else 2.5 if guard_pass else 0.0)
                )
                if ec < 0.90:
                    gaps.append(f"{wid}: edge_corr={ec:.4f} < 0.90")
                if sig_err > 0.0:
                    gaps.append(f"{wid}: signage_max_abs_err={sig_err}")

                # Motion temporal shimmer / boiling index
                mads = [
                    float(np.abs(pan_frames[k] - pan_frames[k - 1]).mean())
                    for k in range(1, len(pan_frames))
                ]
                mean_mad = round(statistics.mean(mads), 2) if mads else 0.0
                cut_ok = bool(cut_res and cut_res.get("ok"))
                p3 = (
                    (14.0 if mean_mad <= 28.0 else max(0.0, 14.0 - (mean_mad - 28.0) * 0.5))
                    + (6.0 if reproj_seen else 2.0)
                    + (5.0 if cut_ok else 0.0)
                )
                if mean_mad > 28.0:
                    gaps.append(f"{wid}: motion temporal shimmer MAD={mean_mad} > 28")

                # Contact grounding & scale ratio
                pcf = bool(last_res.get("shadow_map_pcf"))
                pano = bool(last_res.get("pano_skybox_loaded"))
                pet = bool(last_res.get("pet_mounted"))
                dists = int(last_res.get("districts_populated") or 0)
                p4 = (
                    (7.0 if pcf else 0.0)
                    + (6.0 if pano else 0.0)
                    + (4.0 if pet else 0.0)
                    + (4.0 if dists >= 4 else 0.0)
                    + (4.0 if len(transitions) >= 2 else 0.0)
                )
                sub = {
                    "mode": "live_axongfx",
                    "value_hierarchy_25": round(p1, 2),
                    "relight_continuity_25": round(p2, 2),
                    "temporal_stability_25": round(p3, 2),
                    "grounding_scale_25": round(p4, 2),
                    "value_hierarchy": vh,
                    "edge_corr": round(ec, 4),
                    "signage_max_abs_err": sig_err,
                    "motion_pan_mad": mean_mad,
                    "temporal_reprojected": reproj_seen,
                    "shadow_map_pcf": pcf,
                    "pano_skybox_loaded": pano,
                    "pet_mounted": pet,
                }
            else:
                p1 = p2 = p3 = p4 = 0.0
                gaps.append(f"{wid}: live stream_frame unavailable at {base_url}")
                sub = {"mode": "live_axongfx_failed"}
        else:
            # Offline deterministic Art Director structural check (checks real PNGs + identity locks + LUTs + transitions)
            portraits = _count_world_files(media_dir, wid, "npc_portraits", ".png")
            maps_2d = _count_world_files(media_dir, wid, "world_maps_2d", ".png")
            sample_img = None
            for cand in (maps_2d[:1] + portraits[:1]):
                try:
                    with Image.open(cand) as im:
                        sample_img = np.asarray(im.convert("RGB"), dtype=np.float32)
                        break
                except Exception:
                    continue
            vh = evaluate_grayscale_value_hierarchy(sample_img) if sample_img is not None else {"score_25": 0.0, "flat_image": True}
            p1 = vh["score_25"]
            p2 = (15.0 if id_locks else 0.0) + (10.0 if len(luts) >= 3 else min(10.0, len(luts) * 3.3))
            p3 = 20.0 if (id_locks and len(luts) >= 3) else 10.0
            p4 = (15.0 if len(transitions) >= 2 else 0.0) + (10.0 if len(_count_world_files(media_dir, wid, "lookdev_calibration_rigs", ".glb")) >= 2 else 0.0)
            if not id_locks:
                gaps.append(f"{wid}: missing canonical identity_locks JSON")
            if len(transitions) < 2:
                gaps.append(f"{wid}: missing terrain_transitions grounding skirts")
            sub = {
                "mode": "offline_vault",
                "value_hierarchy_25": round(p1, 2),
                "relight_continuity_25": round(p2, 2),
                "temporal_stability_25": round(p3, 2),
                "grounding_scale_25": round(p4, 2),
                "value_hierarchy": vh,
                "identity_locks": len(id_locks),
                "biome_luts": len(luts),
                "terrain_transitions": len(transitions),
            }

        score = round(min(100.0, p1 + p2 + p3 + p4), 2)
        per_world[wid] = {
            "dim75_art_director_composition_grounding_temporal": score,
            "subchecks": sub,
            "honest_gaps": gaps,
        }
        global_gaps.extend(gaps)

    mean_score = round(statistics.mean(v["dim75_art_director_composition_grounding_temporal"] for v in per_world.values()), 2) if per_world else 0.0
    return {
        "schema": SCHEMA,
        "gate": 58,
        "name": "art_director_composition_grounding_temporal",
        "ts_utc": _utc_now(),
        "live": live,
        "gate_pass": mean_score >= 82.0,
        "mean_dim75": mean_score,
        "per_world": per_world,
        "honest_gaps": global_gaps[:20],
    }


# ---------------------------------------------------------------------------
# Gate 59 (Dim 76): Blockbuster Game Critic Lens
# ---------------------------------------------------------------------------

def _collect_world_texts(wid: str) -> list[str]:
    texts: list[str] = []
    cfg = _load_wsc_config(wid)
    for m in (cfg.get("missions") or []):
        if isinstance(m, dict):
            for k in ("title", "description", "briefing", "summary"):
                if isinstance(m.get(k), str):
                    texts.append(m[k])
    for shard in (cfg.get("lore_shards") or []):
        if isinstance(shard, dict):
            for k in ("title", "text", "content", "body"):
                if isinstance(shard.get(k), str):
                    texts.append(shard[k])
        elif isinstance(shard, str):
            texts.append(shard)
    dlg = cfg.get("dialogue")
    if isinstance(dlg, dict):
        for v in dlg.values():
            if isinstance(v, str):
                texts.append(v)
            elif isinstance(v, list):
                texts.extend(str(x) for x in v if isinstance(x, str))
            elif isinstance(v, dict):
                texts.extend(str(x) for x in v.values() if isinstance(x, str))
    elif isinstance(dlg, list):
        for item in dlg:
            if isinstance(item, str):
                texts.append(item)
            elif isinstance(item, dict):
                for k in ("line", "text", "greeting", "dialogue"):
                    if isinstance(item.get(k), str):
                        texts.append(item[k])

    snap = _load_cerelegends_snapshot(wid)
    for fig in (snap.get("figures") or []):
        if isinstance(fig, dict):
            for k in ("bio", "description", "role", "epithet", "voice_note"):
                if isinstance(fig.get(k), str):
                    texts.append(fig[k])
    for ev in (snap.get("events") or []):
        if isinstance(ev, dict):
            for k in ("title", "summary", "description"):
                if isinstance(ev.get(k), str):
                    texts.append(ev[k])
    return texts


def run_gate59_critic_antislop(
    *,
    worlds: tuple[str, ...] = ALL_8_WORLDS,
    media_dir: Path = DEFAULT_MEDIA_DIR,
    vo_json_path: Path = DEFAULT_VO_JSON,
) -> dict[str, Any]:
    vo_doc: dict[str, Any] = {}
    if vo_json_path.is_file():
        try:
            vo_doc = json.loads(vo_json_path.read_text(encoding="utf-8"))
        except Exception:
            vo_doc = {}
    vo_worlds = vo_doc.get("worlds") if isinstance(vo_doc.get("worlds"), dict) else {}

    per_world: dict[str, Any] = {}
    global_gaps: list[str] = []
    for wid in worlds:
        gaps: list[str] = []

        # Sub-pillar 1: Anti-AI-Slop Writing & Lexical Distinctness (25 pts)
        texts = _collect_world_texts(wid)
        slop_res = evaluate_anti_slop_dialogue(texts)
        p1 = slop_res["score_25"]
        if slop_res["slop_hits"] > 0:
            gaps.append(f"{wid}: AI-slop phrases detected ({slop_res['slop_phrases']})")
        if slop_res["samples"] < 5:
            gaps.append(f"{wid}: sparse narrative text corpus ({slop_res['samples']} samples)")

        # Sub-pillar 2: Voice Prosody & Speaker Spread (25 pts)
        vo_entries = vo_worlds.get(wid) if isinstance(vo_worlds.get(wid), list) else []
        vo_res = evaluate_voice_prosody_spread(vo_entries)
        p2 = vo_res["score_25"]
        if vo_res["monotone_cluster_flagged"]:
            gaps.append(
                f"{wid}: voice exaggeration cluster={vo_res['max_exag_cluster_ratio']*100:.1f}% "
                f"(>60% at exag={vo_res.get('dominant_exaggeration')})"
            )

        # Sub-pillar 3: Emotional Pacing Waveform (25 pts)
        cfg = _load_wsc_config(wid)
        missions = [m for m in (cfg.get("missions") or []) if isinstance(m, dict)]
        rewards = [float(m.get("reward_gold") or m.get("xp_reward") or m.get("reward") or (i + 1) * 100) for i, m in enumerate(missions)]
        has_escalation = len(set(rewards)) >= 2 and len(missions) >= 3
        bgm_stems = [
            s for s in ("calm", "explore", "tension", "finale")
            if (media_dir / f"bgm_{wid}_{s}.ogg").is_file()
        ]
        p3 = (13.0 if has_escalation else min(13.0, len(missions) * 3.5)) + min(12.0, (len(bgm_stems) / 4.0) * 12.0)
        if not has_escalation:
            gaps.append(f"{wid}: flat mission escalation waveform (missions={len(missions)})")

        # Sub-pillar 4: Watercooler / Peak-End Setpiece Factor (25 pts)
        scars = _count_world_files(media_dir, wid, "scars_hero", ".glb")
        setpieces = _count_world_files(media_dir, wid, "setpiece_mechanisms", ".glb")
        festivals = _count_world_files(media_dir, wid, "festival_overlay_kits", ".glb")
        vignettes = _count_world_files(media_dir, wid, "paired_social_vignettes", ".bvh")
        p4 = (
            min(7.0, (len(scars) / 6.0) * 7.0)
            + min(7.0, (len(setpieces) / 2.0) * 7.0)
            + min(6.0, (len(festivals) / 3.0) * 6.0)
            + min(5.0, (len(vignettes) / 2.0) * 5.0)
        )

        score = round(min(100.0, p1 + p2 + p3 + p4), 2)
        per_world[wid] = {
            "dim76_critic_antislop_pacing_peak_moments": score,
            "subchecks": {
                "anti_slop_25": round(p1, 2),
                "voice_spread_25": round(p2, 2),
                "pacing_waveform_25": round(p3, 2),
                "peak_setpieces_25": round(p4, 2),
                "anti_slop": slop_res,
                "voice_spread": vo_res,
                "bgm_stems": len(bgm_stems),
                "missions_count": len(missions),
            },
            "honest_gaps": gaps,
        }
        global_gaps.extend(gaps)

    mean_score = round(statistics.mean(v["dim76_critic_antislop_pacing_peak_moments"] for v in per_world.values()), 2) if per_world else 0.0
    return {
        "schema": SCHEMA,
        "gate": 59,
        "name": "critic_antislop_pacing_peak_moments",
        "ts_utc": _utc_now(),
        "gate_pass": mean_score >= 82.0,
        "mean_dim76": mean_score,
        "per_world": per_world,
        "honest_gaps": global_gaps[:20],
    }


# ---------------------------------------------------------------------------
# Gate 60 (Dim 77): Game Tech Expert Lens
# ---------------------------------------------------------------------------

def _validate_camera_rigs(media_dir: Path, wid: str) -> dict[str, Any]:
    rigs = _count_world_files(media_dir, wid, "cinematic_camera_rigs", ".json")
    total_rails = 0
    total_kf = 0
    invalid_kf = 0
    districts: set[str] = set()
    for rp in rigs:
        try:
            doc = json.loads(rp.read_text(encoding="utf-8"))
        except Exception:
            invalid_kf += 1
            continue
        for rail in (doc.get("rails") or []):
            if not isinstance(rail, dict):
                continue
            total_rails += 1
            if rail.get("district"):
                districts.add(str(rail["district"]))
            for kf in (rail.get("keyframes") or []):
                total_kf += 1
                pos = kf.get("pos") if isinstance(kf, dict) else None
                fov = float(kf.get("fov_deg", 45.0)) if isinstance(kf, dict) else 0.0
                if (
                    not isinstance(pos, list) or len(pos) != 3
                    or any(not math.isfinite(float(c)) for c in pos)
                    or float(pos[1]) <= 0.1
                    or not (20.0 <= fov <= 110.0)
                ):
                    invalid_kf += 1
    return {
        "rigs": len(rigs),
        "rails": total_rails,
        "keyframes": total_kf,
        "invalid_keyframes": invalid_kf,
        "districts": len(districts),
    }


def _probe_live_mjpeg_tail(base_url: str, wid: str, width: int = 1280, height: int = 720, n_frames: int = 24) -> dict[str, Any]:
    """Stream live MJPEG frames and time inter-frame intervals honestly."""
    q_warm = urllib.parse.urlencode({"world_id": wid, "width": width, "height": height, "max_frames": 4, "season": "day", "session_id": f"g60-warm-{wid}"})
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/v1/cereworld/axongfx/mjpeg_stream?{q_warm}", timeout=20.0) as r:
            _ = r.read()
    except Exception:
        pass

    q = urllib.parse.urlencode({"world_id": wid, "width": width, "height": height, "max_frames": n_frames, "season": "day", "session_id": f"g60-tail-{wid}"})
    intervals_ms: list[float] = []
    frames_seen = 0
    ttff_ms = 0.0
    t_start = time.perf_counter()
    t_prev = t_start
    buf = b""
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/v1/cereworld/axongfx/mjpeg_stream?{q}", timeout=30.0) as r:
            while True:
                chunk = r.read(65536)
                if not chunk:
                    break
                buf += chunk
                while True:
                    idx = buf.find(b"\xff\xd9")
                    if idx < 0:
                        break
                    now = time.perf_counter()
                    if frames_seen == 0:
                        ttff_ms = (now - t_start) * 1000.0
                    else:
                        intervals_ms.append((now - t_prev) * 1000.0)
                    t_prev = now
                    frames_seen += 1
                    buf = buf[idx + 2 :]
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:120]}

    wall_s = time.perf_counter() - t_start
    tail = compute_frame_tail_metrics(intervals_ms)
    tail["ok"] = frames_seen >= max(4, n_frames // 2)
    tail["frames_received"] = frames_seen
    tail["wall_fps"] = round(frames_seen / max(wall_s, 0.001), 2)
    tail["ttff_ms"] = round(ttff_ms, 2)
    return tail


def _probe_live_h264_abr(base_url: str, wid: str, width: int = 1280, height: int = 720, n_frames: int = 24) -> dict[str, Any]:
    q = urllib.parse.urlencode({"world_id": wid, "width": width, "height": height, "max_frames": n_frames, "season": "day", "session_id": f"g60-h264-{wid}"})
    t0 = time.perf_counter()
    ttff_ms = 0.0
    chunks: list[bytes] = []
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/v1/cereworld/axongfx/h264_stream?{q}", timeout=30.0) as r:
            while True:
                c = r.read(32768)
                if not c:
                    break
                if not chunks:
                    ttff_ms = (time.perf_counter() - t0) * 1000.0
                chunks.append(c)
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:120]}

    raw = b"".join(chunks)
    wall_s = max(time.perf_counter() - t0, 0.001)
    nal_valid = (b"\x00\x00\x00\x01" in raw[:512]) or (b"\x00\x00\x01" in raw[:512])
    mbps = (len(raw) * 8.0 / 1e6) / max(n_frames / 60.0, 0.01)
    raw_rgb_bytes = width * height * 3 * n_frames
    comp_ratio = raw_rgb_bytes / max(1, len(raw))
    return {
        "ok": nal_valid and len(raw) > 512,
        "nal_valid": nal_valid,
        "bytes": len(raw),
        "wall_fps": round(n_frames / wall_s, 2),
        "ttff_ms": round(ttff_ms, 2),
        "bitrate_60fps_mbps": round(mbps, 2),
        "compression_ratio_vs_rgb": round(comp_ratio, 1),
    }


def run_gate60_tech_axongfx(
    *,
    worlds: tuple[str, ...] = ALL_8_WORLDS,
    media_dir: Path = DEFAULT_MEDIA_DIR,
    base_url: str = "http://127.0.0.1:18496",
    live: bool = False,
    fps_bench_path: Path = DEFAULT_FPS_JSON,
) -> dict[str, Any]:
    saved_fps: dict[str, Any] = {}
    if fps_bench_path.is_file():
        try:
            saved_fps = json.loads(fps_bench_path.read_text(encoding="utf-8"))
        except Exception:
            saved_fps = {}

    per_world: dict[str, Any] = {}
    global_gaps: list[str] = []
    for wid in worlds:
        gaps: list[str] = []
        rigs_check = _validate_camera_rigs(media_dir, wid)
        splines = _count_world_files(media_dir, wid, "splines", ".glb")
        traversal = _count_world_files(media_dir, wid, "vertical_traversal_kits", ".glb")

        # Sub-pillar 4: NavMesh / Collision / Camera-Anchor Sweep (25 pts)
        p4 = (
            (10.0 if rigs_check["rails"] >= 6 and rigs_check["invalid_keyframes"] == 0 else max(0.0, 10.0 - rigs_check["invalid_keyframes"] * 3.0))
            + (6.0 if rigs_check["districts"] >= 4 else 0.0)
            + (5.0 if len(splines) >= 2 else 0.0)
            + (4.0 if len(traversal) >= 2 else 0.0)
        )
        if rigs_check["invalid_keyframes"] > 0:
            gaps.append(f"{wid}: {rigs_check['invalid_keyframes']} invalid/underground camera rig keyframes")

        if live:
            # Live tail latency + GPU residency + H.264 NVENC ABR
            tail = _probe_live_mjpeg_tail(base_url, wid, 1280, 720, 24)
            sf = _http_post_json(base_url, "/v1/cereworld/axongfx/stream_frame", {
                "world_id": wid, "width": 1280, "height": 720,
                "season": "day", "lens": "photoreal_cinema", "session_id": f"g60-prof-{wid}",
            })
            h264 = _probe_live_h264_abr(base_url, wid, 1280, 720, 24)

            if tail.get("ok"):
                fps_w = float(tail.get("wall_fps", 0.0))
                p99_ms = float(tail.get("p99_ms", 99.0))
                hitches = int(tail.get("hitches_gt50ms", 0))
                p1 = (
                    (12.0 if fps_w >= 60.0 else min(12.0, (fps_w / 60.0) * 12.0))
                    + (8.0 if p99_ms <= 25.0 else max(0.0, 8.0 - (p99_ms - 25.0) * 0.25))
                    + (5.0 if hitches == 0 else max(0.0, 5.0 - hitches * 2.5))
                )
                if fps_w < 60.0:
                    gaps.append(f"{wid}: live 720p MJPEG wall_fps={fps_w} < 60")
                if hitches > 0:
                    gaps.append(f"{wid}: {hitches} frame hitches > 50ms (p99={p99_ms}ms)")
            else:
                p1 = 0.0
                gaps.append(f"{wid}: live MJPEG tail probe failed")

            if sf and sf.get("ok"):
                prof = sf.get("profiler") or {}
                nf = sf.get("native_features") or {}
                dc = int(prof.get("draw_calls", 999))
                vram = float(prof.get("vram_mb", 9999.0))
                ktx_sav = float(prof.get("ktx2_savings_pct", 0.0))
                p2 = (
                    (6.0 if dc <= 150 else 2.0)
                    + (5.0 if vram <= 1500.0 else 1.0)
                    + (4.0 if ktx_sav >= 50.0 else 0.0)
                    + (3.0 if nf.get("zero_copy_shm_ring") else 0.0)
                    + (3.0 if nf.get("shm_cuda_pinned") else 0.0)
                    + (2.0 if nf.get("triton_fused_post") else 0.0)
                    + (2.0 if nf.get("cuda_graph") else 0.0)
                )
            else:
                p2 = 0.0
                gaps.append(f"{wid}: live stream_frame profiler unavailable")

            if h264.get("ok"):
                p3 = (
                    (10.0 if h264.get("nal_valid") else 0.0)
                    + (5.0 if float(h264.get("ttff_ms", 9999)) < 1500.0 else 1.0)
                    + (5.0 if float(h264.get("bitrate_60fps_mbps", 99)) <= 25.0 else 2.0)
                    + (5.0 if float(h264.get("compression_ratio_vs_rgb", 0)) >= 10.0 else 0.0)
                )
            else:
                p3 = 0.0
                gaps.append(f"{wid}: live H.264 NVENC ABR stream failed")

            sub = {
                "mode": "live_axongfx",
                "tail_latency_25": round(p1, 2),
                "gpu_residency_25": round(p2, 2),
                "h264_abr_25": round(p3, 2),
                "nav_camera_sweep_25": round(p4, 2),
                "mjpeg_tail": tail,
                "h264_abr": h264,
                "camera_rigs": rigs_check,
            }
        else:
            # Offline mode validates saved max-fps benchmark telemetry + KTX2 vaults + camera rigs
            w4 = ((saved_fps.get("wave_progression_summary") or {}).get("wave_4_gpu_nv12_3stage_nvenc_h264") or {})
            mjpeg_720 = float((w4.get("mjpeg") or {}).get("1280x720", 0.0))
            h264_720 = float((w4.get("h264_nvenc") or {}).get("1280x720", 0.0))
            ktx2_cnt = len(_count_world_files(media_dir, wid, "ktx2_trims", ".ktx2"))
            p1 = 25.0 if mjpeg_720 >= 60.0 else (15.0 if saved_fps else 10.0)
            p2 = 25.0 if ktx2_cnt >= 20 else min(25.0, (ktx2_cnt / 20.0) * 25.0)
            p3 = 25.0 if h264_720 >= 60.0 else (15.0 if saved_fps else 10.0)
            sub = {
                "mode": "offline_telemetry",
                "tail_latency_25": round(p1, 2),
                "gpu_residency_25": round(p2, 2),
                "h264_abr_25": round(p3, 2),
                "nav_camera_sweep_25": round(p4, 2),
                "saved_mjpeg_720p_fps": mjpeg_720,
                "saved_h264_720p_fps": h264_720,
                "ktx2_trims": ktx2_cnt,
                "camera_rigs": rigs_check,
            }

        score = round(min(100.0, p1 + p2 + p3 + p4), 2)
        per_world[wid] = {
            "dim77_tech_axongfx_tail_latency_abr_navsweep": score,
            "subchecks": sub,
            "honest_gaps": gaps,
        }
        global_gaps.extend(gaps)

    mean_score = round(statistics.mean(v["dim77_tech_axongfx_tail_latency_abr_navsweep"] for v in per_world.values()), 2) if per_world else 0.0
    return {
        "schema": SCHEMA,
        "gate": 60,
        "name": "tech_axongfx_tail_latency_abr_navsweep",
        "ts_utc": _utc_now(),
        "live": live,
        "gate_pass": mean_score >= 85.0,
        "mean_dim77": mean_score,
        "per_world": per_world,
        "honest_gaps": global_gaps[:20],
    }


def run_all_4lens(
    *,
    worlds: tuple[str, ...] = ALL_8_WORLDS,
    media_dir: Path = DEFAULT_MEDIA_DIR,
    base_url: str = "http://127.0.0.1:18496",
    live: bool = False,
    write_json: bool = True,
    out_json: Path = DEFAULT_OUT_JSON,
    log_lesson: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    g57 = run_gate57_game_designer(worlds=worlds, media_dir=media_dir, base_url=base_url if live else None)
    g58 = run_gate58_art_director(worlds=worlds, media_dir=media_dir, base_url=base_url, live=live)
    g59 = run_gate59_critic_antislop(worlds=worlds, media_dir=media_dir)
    g60 = run_gate60_tech_axongfx(worlds=worlds, media_dir=media_dir, base_url=base_url, live=live)
    overall = round(statistics.mean([g57["mean_dim74"], g58["mean_dim75"], g59["mean_dim76"], g60["mean_dim77"]]), 2)
    report = {
        "schema": SCHEMA,
        "ts_utc": _utc_now(),
        "live": live,
        "worlds": list(worlds),
        "wall_s": round(time.perf_counter() - t0, 2),
        "overall_4lens_score": overall,
        "all_gates_passed": all(g["gate_pass"] for g in (g57, g58, g59, g60)),
        "gates": {
            "gate_57": g57,
            "gate_58": g58,
            "gate_59": g59,
            "gate_60": g60,
        },
    }
    if write_json:
        safe = _safe_out_path(out_json)
        safe.parent.mkdir(parents=True, exist_ok=True)
        tmp = safe.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        tmp.replace(safe)
    if log_lesson:
        try:
            from tools.forge_inkling_eval.rsi_knowledge_ledger import record_rsi_cycle_lesson
            per_gate: dict[str, float] = {"g57": g57["mean_dim74"], "g58": g58["mean_dim75"], "g59": g59["mean_dim76"], "g60": g60["mean_dim77"]}
            honest = [g["honest_gap"] for g in (g57, g58, g59, g60) if g.get("honest_gap")]
            record_rsi_cycle_lesson(
                loop="worldbench_4lens",
                outcome="WIN" if report["all_gates_passed"] else "FAIL",
                metrics=per_gate,
                failure_root_cause=(str(honest) if honest else None),
                lesson_rule="Gate 57-60 scores must hold across all 8 CereWorlds without honest gaps.",
                opportunities=["Raise honest scores and close gaps identified in gates 57-60"],
            )
        except Exception:
            pass
    return report


def _self_test() -> int:
    # 1. Anti-slop negative vs positive test
    slop_bad = evaluate_anti_slop_dialogue([
        "Certainly! Let us delve into this rich tapestry of adventure in this vibrant city.",
        "As an AI, it is important to note this monument is a testament to hope.",
    ])
    slop_good = evaluate_anti_slop_dialogue([
        "Keep your boots off the wet slate, rookie—the sluice gate jams if gravel hits the gear teeth.",
        "Ysolde shorted my timber invoice twice. Next caravan pays in silver coin, not guild chits.",
        "Hear that bronze bell? Third strike means the harbor fog is rolling past the breakwater.",
    ])
    assert slop_bad["slop_hits"] >= 4 and slop_bad["score_25"] < slop_good["score_25"] - 8.0, (slop_bad, slop_good)

    # 2. Voice prosody cluster detection (>60% identical exaggeration must flag!)
    vo_clustered = evaluate_voice_prosody_spread([
        {"speaker_timbre_ref": "bm_a", "exaggeration": 0.84, "f0_inflection_std_hz": 12.0} for _ in range(8)
    ] + [
        {"speaker_timbre_ref": "bf_b", "exaggeration": 0.55, "f0_inflection_std_hz": 22.0} for _ in range(2)
    ])
    vo_diverse = evaluate_voice_prosody_spread([
        {"speaker_timbre_ref": f"sp_{i % 5}", "exaggeration": round(0.35 + 0.1 * (i % 5), 2), "f0_inflection_std_hz": 20.0}
        for i in range(10)
    ])
    assert vo_clustered["monotone_cluster_flagged"] is True and vo_clustered["max_exag_cluster_ratio"] == 0.8
    assert vo_diverse["monotone_cluster_flagged"] is False and vo_diverse["score_25"] > vo_clustered["score_25"]

    # 3. Grayscale value hierarchy: flat solid image vs rich 3-plane + focal silhouette
    flat_img = np.full((120, 160, 3), 128.0, dtype=np.float32)
    rich_img = np.zeros((120, 160, 3), dtype=np.float32)
    rich_img[:40, :, :] = 215.0  # bright atmospheric sky
    rich_img[40:80, :, :] = 125.0  # midground
    rich_img[80:, :, :] = 45.0  # dark foreground ground
    rich_img[45:100, 50:110, :] = 195.0  # bright focal hero silhouette
    vh_flat = evaluate_grayscale_value_hierarchy(flat_img)
    vh_rich = evaluate_grayscale_value_hierarchy(rich_img)
    assert vh_flat["flat_image"] is True and vh_flat["score_25"] == 0.0
    assert vh_rich["flat_image"] is False and vh_rich["score_25"] >= 20.0

    # 4. Tail latency math check
    tail = compute_frame_tail_metrics([5.0] * 98 + [62.0, 75.0])
    assert tail["hitches_gt50ms"] == 2 and tail["p99_ms"] > 60.0 and tail["fps_1pct_low"] < 20.0

    # 5. Offline full 4-lens run across 2 worlds in temp output
    with tempfile.TemporaryDirectory() as td:
        rep = run_all_4lens(
            worlds=("aethergate_frontier", "sunset_speedway"),
            live=False,
            write_json=True,
            out_json=Path(td) / "test_4lens.json",
            log_lesson=False,
        )
        assert rep["schema"] == SCHEMA
        assert set(rep["gates"].keys()) == {"gate_57", "gate_58", "gate_59", "gate_60"}
        assert (Path(td) / "test_4lens.json").is_file()

    print(json.dumps({
        "ok": True,
        "schema": SCHEMA,
        "wrong_acc": 0,
        "slop_bad_score": slop_bad["score_25"],
        "slop_good_score": slop_good["score_25"],
        "vo_clustered_flagged": vo_clustered["monotone_cluster_flagged"],
        "vh_flat_score": vh_flat["score_25"],
        "vh_rich_score": vh_rich["score_25"],
    }, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CereWorld 4-Lens Blockbuster WorldBench (Gates 57-60)")
    ap.add_argument("--worlds", default="all", help="Comma-separated world IDs or 'all'")
    ap.add_argument("--media-dir", type=Path, default=DEFAULT_MEDIA_DIR)
    ap.add_argument("--base-url", default="http://127.0.0.1:18496")
    ap.add_argument("--live", action="store_true", help="Probe live AxonGFX + Sensory v9 + NVENC endpoints")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        return _self_test()

    worlds = ALL_8_WORLDS if args.worlds.strip().lower() == "all" else tuple(w.strip() for w in args.worlds.split(",") if w.strip())
    rep = run_all_4lens(
        worlds=worlds,
        media_dir=args.media_dir,
        base_url=args.base_url,
        live=args.live,
        write_json=True,
        out_json=args.out_json,
        log_lesson=True,
    )
    print(json.dumps({
        "ok": True,
        "schema": rep["schema"],
        "live": rep["live"],
        "overall_4lens_score": rep["overall_4lens_score"],
        "all_gates_passed": rep["all_gates_passed"],
        "means": {
            "gate_57_game_designer": rep["gates"]["gate_57"]["mean_dim74"],
            "gate_58_art_director": rep["gates"]["gate_58"]["mean_dim75"],
            "gate_59_critic_antislop": rep["gates"]["gate_59"]["mean_dim76"],
            "gate_60_tech_axongfx": rep["gates"]["gate_60"]["mean_dim77"],
        },
        "wall_s": rep["wall_s"],
        "out_json": str(args.out_json),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
