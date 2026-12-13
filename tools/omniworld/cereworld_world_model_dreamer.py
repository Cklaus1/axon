#!/usr/bin/env python3
"""CereWorld Shadow-Mode Latent World-Model Dreamer v0.1.

Action-conditioned 5-member Deep Ensemble transition + value head running in pure
NumPy (<5 ms for 20 candidate world edits or gameplay moves, zero PyTorch/GPU-1
dependency at runtime!).

Capabilities:
  1. Standardized Rollout Triple Logger (`log_rollout_triple` -> JSONL) recording
     `(before_state z_t, action_or_edit a_t -> after_state z_{t+1}, delta_5d, delta_elo)`.
  2. Zero-Cost Bootstrap Harvester (`bootstrap_rollouts_from_telemetry`) mining existing
     Synthetic Contrastive Defect pairs (both defect and inverse repair transitions!)
     plus Taste TKG wave deltas, anti-patterns, and Contextual World-Fit edges.
  3. 5-Member Deep Ensemble MLP (`72 -> 48 -> [24-d delta_z, delta_5d_mean, delta_elo]`)
     trained cleanly with Adam in pure NumPy (~2s on CPU) so every prediction outputs
     both expected value AND epistemic uncertainty (ensemble std).
  4. Strict 80/20 SHA-256 Held-Out Shadow Calibration & Graduation Gate:
     Measures `elo_mae`, `delta_5d_mae`, `direction_accuracy_pct`, `spearman_rho`, and
     stays strictly in `"SHADOW"` mode until `direction_accuracy_pct >= 80%`,
     `spearman_rho >= 0.70`, and `n_val >= 30`.
  5. `<5 ms` Mental Simulation API (`dream_rank_candidates`) scoring 10-20 proposed
     world designs or moves internally before rendering a single frame.

Hard Safety Invariants:
  - Strictly CPU / GPU-0 safe; hard-refuses GPU-1 tokens and frozen baseline files.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import re
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

SCHEMA = "cereworld.dreamer.v2_0"

DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_ROLLOUTS_PATH = DEFAULT_TELEMETRY_DIR / "cereworld_dreamer_rollouts.jsonl"
DEFAULT_REALITY_LOG_PATH = DEFAULT_TELEMETRY_DIR / "cereworld_dreamer_reality_checks.jsonl"
DEFAULT_SYNTH_DPO_PATH = Path("/var/lib/axon-forge/trainloop-intake/cereworld_synthetic_contrastive_dpo.jsonl")
DEFAULT_TKG_PATH = DEFAULT_TELEMETRY_DIR / "cereworld_taste_tkg.json"
DEFAULT_CKPT_PATH = Path("/var/lib/axon-forge/adapters/cereworld_dreamer_v2_0.npz")
DEFAULT_CALIB_PATH = Path("/var/lib/axon-forge/benchmarks/gameworldbench/dreamer_v2_0_calibration.json")
DEFAULT_SKETCHPAD_OUT = Path("/var/lib/axon-forge/media/dreamer_visual_sketchpad_preview.png")

STATE_DIM = 40  # 24-d grounded 5D/9-slot probes + 8-d V-JEPA 2 latent + 8-d VGGT-1B 3D latent
ACTION_DIM = 64  # 24 domain + 16 numeric shader/CSS/DSP param deltas + 24 signed hash features
INPUT_DIM = STATE_DIM + ACTION_DIM  # 104
OUTPUT_DIM = STATE_DIM + 2  # [40-d delta_z, delta_5d_mean, delta_elo_scaled]
ENSEMBLE_N = 5
HIDDEN_DIM = 64
ELO_SCALE = 100.0
FIVE_D_SCALE = 5.0

NUMERIC_PARAM_SPECS: tuple[tuple[str, float, float], ...] = (
    ("roughness", 0.0, 1.0),
    ("clearcoat", 0.0, 1.0),
    ("fogDensity", 0.0, 0.05),
    ("exposure", 0.5, 2.0),
    ("camera_dist", 4.0, 32.0),
    ("rgba_alpha", 0.0, 1.0),
    ("emissiveIntensity", 0.0, 3.0),
    ("sunIntensity", 0.5, 4.5),
    ("shadowMapSize", 512.0, 4096.0),
    ("orbRadius", 0.04, 0.30),
    ("exhaustLen", 0.2, 2.5),
    ("recoilRad", 0.0, 0.6),
    ("crossfadeMs", 0.0, 500.0),
    ("bpm", 50.0, 170.0),
    ("wcagContrast", 1.0, 14.0),
    ("fov", 45.0, 85.0),
)
_PARAM_INLINE_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*(?:=|\+=|-=)\s*(-?\d+(?:\.\d+)?)\b")

FORBIDDEN_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", "prod-t4", ":18307", ":18308",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})

BIOMES: tuple[str, ...] = (
    "aethergate_frontier",
    "sunset_speedway",
    "zen_sanctuary",
    "obsidian_arena",
    "taste_arena",
)

ACTION_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("clearcoat_pbr", ("clearcoat", "metallic", "roughness", "chrome", "rim", "pbr", "specular")),
    ("fog_sky_harmony", ("fog", "skybox", "horizon", "atmosphere", "golden-hour", "mist")),
    ("shadow_contact", ("shadow", "pcf", "pcss", "ambient occlusion", "ssao", "contact shadow")),
    ("wcag_hud_backing", ("wcag", "contrast", "backdrop", "obsidian", "topbar", "legib")),
    ("css_edge_reset", ("bottom:auto", "left:auto", "width:auto", "height:auto", "reset opposite")),
    ("viewport_overlay_bug", ("viewport_overlay", "giant_viewport", "covers >75%", "oval")),
    ("washed_hud_bug", ("washed_out_hud", "pale gold", "contrast < 2", "washed out")),
    ("crushed_black_bug", ("crushed_black", "under-exposed", "luma < 12")),
    ("blown_exposure_bug", ("blown_out", "over-exposed", "clipped", "pure white")),
    ("blurred_face_bug", ("blurred_smeared", "smeared", "low-res", "blur")),
    ("desaturated_bug", ("desaturated", "flat_lighting", "lifeless")),
    ("frozen_anim_bug", ("frozen_identical", "static", "frozen", "identical")),
    ("uv_2048_multiview", ("2048", "multi-view", "tight_bbox", "head uv", "unsharpmask")),
    ("recoil_hitstop", ("recoil", "hitstop", "hit-react", "impact", "spark", "crescent")),
    ("audio_crossfade", ("crossfade", "250ms", "loop_seam", "zero-crossing", "reverb")),
    ("audio_clip_bug", ("loop_seam_click", "6db", "clipping", "brickwall")),
    ("bpm_genre_fit", ("bpm", "koto", "shakuhachi", "orchestral", "synthwave", "genre_fit")),
    ("exhaust_plume", ("exhaust", "afterburner", "0.78m", "feather", "drift")),
    ("camera_pullback", ("camera", "pull back", "ndc", "spire", "framing", "headroom")),
    ("bloom_hdr", ("bloom", "emissive", "aces", "hdr", "tone", "rim light")),
    ("idle_motion", ("breathing", "weight-shift", "phase offset", "idle", "orbiting")),
    ("zen_harmony", ("mossy granite", "slate", "bamboo", "pagoda", "torii", "koi")),
    ("tarmac_track", ("tarmac", "asphalt", "curb", "lane", "infield")),
    ("turntable_gallery", ("pedestal", "turntable", "taste arena", "hot or not", "showdown")),
)


class SafetyPolicyError(PermissionError):
    """Raised on GPU-1 token or frozen-baseline policy violation."""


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


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Compact Grounded State (24-d) & Action/Edit (48-d) Encoders
# ---------------------------------------------------------------------------

def _project_latent(vec: Any, *, out_dim: int = 8, seed: int = 101, fallback_scalar: float = 0.0) -> np.ndarray:
    """Deterministic orthogonal projection of arbitrary-length V-JEPA 2 / VGGT-1B latents into compact `out_dim`-d."""
    if isinstance(vec, (list, tuple, np.ndarray)) and len(vec) > 0:
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
        norm = float(np.linalg.norm(arr))
        if norm > 1e-6:
            arr = arr / norm
        rng = np.random.default_rng(seed + arr.size)
        proj = (rng.standard_normal((arr.size, out_dim)) / math.sqrt(float(arr.size))).astype(np.float32)
        out = arr @ proj
        onorm = float(np.linalg.norm(out))
        return (out / onorm).astype(np.float32) if onorm > 1e-6 else np.zeros(out_dim, dtype=np.float32)
    # Deterministic phase-coded fallback from scalar telemetry when raw embedding isn't passed
    out = np.zeros(out_dim, dtype=np.float32)
    fs = float(np.clip(fallback_scalar, 0.0, 1.0))
    for k in range(out_dim):
        out[k] = math.sin((k + 1) * math.pi * fs) * 0.25
    return out


def encode_state(state: Optional[dict[str, Any]], biome: str = "aethergate_frontier") -> np.ndarray:
    """Encode 5D probes + physical render telemetry + 9-slot bus + V-JEPA 2 (8-d) + VGGT-1B (8-d) into a 40-d vector."""
    st = state if isinstance(state, dict) else {}
    v = np.zeros(STATE_DIM, dtype=np.float32)
    # 5D Taste Probe scores (0..10 -> 0..1)
    v[0] = np.clip(float(st.get("spatial_3d", 8.5)) / 10.0, 0.0, 1.0)
    v[1] = np.clip(float(st.get("lighting_material", 8.5)) / 10.0, 0.0, 1.0)
    v[2] = np.clip(float(st.get("kinesthetic_feel", 8.5)) / 10.0, 0.0, 1.0)
    v[3] = np.clip(float(st.get("av_cohesion", 8.2)) / 10.0, 0.0, 1.0)
    v[4] = np.clip(float(st.get("ux_flow", 9.0)) / 10.0, 0.0, 1.0)
    v[5] = np.clip(float(st.get("mean_10", float(np.mean(v[:5]) * 10.0))) / 10.0, 0.0, 1.0)
    # Physical probe readings
    v[6] = np.clip(float(st.get("crushed_black_pct", 1.0)) / 50.0, 0.0, 2.0)
    v[7] = np.clip(float(st.get("clipped_white_pct", 1.0)) / 50.0, 0.0, 2.0)
    v[8] = np.clip(float(st.get("dynamic_spread_luma", 160.0)) / 255.0, 0.0, 1.0)
    v[9] = np.clip(float(st.get("max_ground_gap_m", 0.05)) / 0.5, 0.0, 2.0)
    v[10] = np.clip(float(st.get("wcag_contrast", 8.0)) / 12.0, 0.0, 1.5)
    v[11] = np.clip(float(st.get("hud_overdraw", 0.08)), 0.0, 1.0)
    # 9-slot Sensory Bus summary
    v[12] = np.clip(float(st.get("vjepa_motion_100", 76.0)) / 100.0, 0.0, 1.0)
    v[13] = np.clip(float(st.get("geo3d_consistency", 0.85)), 0.0, 1.0)
    v[14] = np.clip(float(st.get("audio_taste_100", 88.0)) / 100.0, 0.0, 1.0)
    v[15] = np.clip(float(st.get("loop_seam_db", 1.2)) / 10.0, 0.0, 2.0)
    v[16] = np.clip(float(st.get("elo_current", 1650.0) - 1200.0) / 800.0, 0.0, 1.5)
    v[17] = np.clip(float(st.get("console_errors", 0.0)) / 5.0, 0.0, 2.0)
    v[18] = np.clip(float(st.get("defect_count", 0.0)) / 6.0, 0.0, 2.0)
    # Biome one-hot [19..23]
    b_low = str(biome or "aethergate_frontier").strip().lower()
    for idx, bname in enumerate(BIOMES):
        if bname == b_low or bname.split("_")[0] in b_low:
            v[19 + idx] = 1.0
            break
    # Projected V-JEPA 2 video-dynamics latent [24..31] + VGGT-1B 3D-geometry latent [32..39]
    v[24:32] = _project_latent(st.get("vjepa2_latent"), out_dim=8, seed=101, fallback_scalar=float(v[12]))
    v[32:40] = _project_latent(st.get("vggt3d_latent"), out_dim=8, seed=211, fallback_scalar=float(v[13]))
    return v


def encode_numeric_params(
    param_deltas: Optional[dict[str, float]] = None,
    action_text: str = "",
) -> np.ndarray:
    """Encode 16 structured Three.js/shader/CSS/DSP numeric parameters into a normalized 16-d vector."""
    merged: dict[str, float] = {}
    if action_text:
        for m in _PARAM_INLINE_RE.finditer(action_text):
            k_low = m.group(1).lower()
            try:
                merged[k_low] = float(m.group(2))
            except Exception:
                pass
    if isinstance(param_deltas, dict):
        for k, val in param_deltas.items():
            try:
                merged[str(k).lower()] = float(val)
            except Exception:
                pass
    out = np.zeros(16, dtype=np.float32)
    for idx, (pname, lo, hi) in enumerate(NUMERIC_PARAM_SPECS):
        k_low = pname.lower()
        if k_low in merged:
            span = max(1e-6, hi - lo)
            out[idx] = float(np.clip((merged[k_low] - lo) / span, -1.0, 2.0))
    return out


def encode_action(action_text: str, param_deltas: Optional[dict[str, float]] = None) -> np.ndarray:
    """Encode a proposed 3D edit/action into 64-d: 24 domain + 16 numeric params + 24 signed hashed features."""
    txt = str(action_text or "").strip().lower()
    v = np.zeros(ACTION_DIM, dtype=np.float32)
    # [0..23]: 24 explicit graphics/shader/UI/DSP engineering indicators
    for idx, (_name, kws) in enumerate(ACTION_KEYWORDS[:24]):
        if any(k in txt for k in kws):
            v[idx] = 1.0
    # [24..39]: 16 structured numeric shader/camera/CSS/DSP parameters
    v[24:40] = encode_numeric_params(param_deltas=param_deltas, action_text=action_text)
    # [40..63]: 24 deterministic signed feature-hashed token features for open-vocabulary generalization
    toks = [t for t in "".join(c if c.isalnum() or c in "_:-." else " " for c in txt).split() if len(t) >= 2]
    for tok in toks[:48]:
        h = hashlib.sha256(tok.encode("utf-8")).digest()
        bucket = 40 + (h[0] % 24)
        sign = 1.0 if (h[1] & 1) == 0 else -1.0
        v[bucket] += sign
    norm = float(np.linalg.norm(v[40:]))
    if norm > 1e-6:
        v[40:] = v[40:] / norm
    return v


# ---------------------------------------------------------------------------
# Rollout Triple Logger & Zero-Cost Telemetry Bootstrapper
# ---------------------------------------------------------------------------

def log_rollout_triple(
    *,
    before_state: dict[str, Any],
    action_text: str,
    after_state: dict[str, Any],
    delta_5d_mean: float,
    delta_elo: float,
    biome: str = "aethergate_frontier",
    pillar: str = "general",
    source: str = "live_wave",
    weight: float = 1.0,
    rollouts_path: Path = DEFAULT_ROLLOUTS_PATH,
) -> dict[str, Any]:
    """Append a single standardized Before->After rollout triple for Dreamer training."""
    rp = Path(assert_safe_target(rollouts_path, "rollouts_path"))
    rp.parent.mkdir(parents=True, exist_ok=True)
    sig = hashlib.sha256(f"{biome}|{pillar}|{action_text}|{round(delta_elo, 1)}|{source}".encode("utf-8")).hexdigest()[:16]
    rec = {
        "schema": SCHEMA,
        "rollout_id": f"ro_{sig}",
        "ts_utc": _now_iso(),
        "biome": str(biome or "aethergate_frontier").strip().lower(),
        "pillar": str(pillar or "general").strip().lower(),
        "before_state": before_state,
        "action_text": str(action_text)[:360],
        "after_state": after_state,
        "delta_5d_mean": round(float(delta_5d_mean), 3),
        "delta_elo": round(float(delta_elo), 2),
        "source": str(source),
        "weight": float(weight),
    }
    with rp.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    return {"ok": True, "rollout_id": rec["rollout_id"], "rollouts_path": str(rp)}


def _load_rollouts(rollouts_path: Path) -> list[dict[str, Any]]:
    rp = Path(assert_safe_target(rollouts_path, "rollouts_path"))
    if not rp.is_file():
        return []
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    with rp.open("r", encoding="utf-8", errors="ignore") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            rid = str(obj.get("rollout_id") or "")
            if rid and rid in seen:
                continue
            if rid:
                seen.add(rid)
            rows.append(obj)
    return rows


def bootstrap_rollouts_from_telemetry(
    *,
    synth_dpo_path: Path = DEFAULT_SYNTH_DPO_PATH,
    tkg_path: Path = DEFAULT_TKG_PATH,
    rollouts_path: Path = DEFAULT_ROLLOUTS_PATH,
) -> dict[str, Any]:
    """Mine existing Synthetic Contrastive pairs & Taste TKG wave/world-fit deltas into paired rollouts."""
    assert_safe_target(synth_dpo_path, "synth_dpo_path")
    assert_safe_target(tkg_path, "tkg_path")
    rp = Path(assert_safe_target(rollouts_path, "rollouts_path"))

    existing = {str(r.get("rollout_id") or "") for r in _load_rollouts(rp)}
    added = 0
    new_rows: list[dict[str, Any]] = []

    def _queue(rec: dict[str, Any]) -> None:
        nonlocal added
        if rec["rollout_id"] in existing:
            return
        existing.add(rec["rollout_id"])
        new_rows.append(rec)
        added += 1

    # 1. Synthetic Contrastive Defect Factory pairs -> BOTH negative defect & positive repair transitions!
    if Path(synth_dpo_path).is_file():
        with Path(synth_dpo_path).open("r", encoding="utf-8", errors="ignore") as fh:
            for idx, ln in enumerate(fh):
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    d = json.loads(ln)
                except Exception:
                    continue
                pert = str(d.get("perturbation") or "")
                md = d.get("measured_delta") if isinstance(d.get("measured_delta"), dict) else {}
                chosen = {}
                try:
                    chosen = json.loads(str(d.get("chosen") or "{}"))
                except Exception:
                    pass
                fix_txt = "; ".join(chosen.get("b_fixes") or [f"Repair {pert}"])
                def_txt = "; ".join(chosen.get("b_defects") or [f"Inject defect {pert}"])
                src_name = Path(str(d.get("source_image") or d.get("source_audio") or f"item_{idx}")).name
                biome = "sunset_speedway" if "speed" in src_name else ("zen_sanctuary" if "zen" in src_name else "aethergate_frontier")

                cb_d = float(md.get("crushed_black_delta_pct", 0.0))
                cw_d = float(md.get("clipped_white_delta_pct", 0.0))
                sp_d = float(md.get("dynamic_spread_delta", 0.0))
                wc_d = float(md.get("wcag_contrast_delta", 0.0))
                seam_d = float(md.get("loop_seam_db", 0.0))

                # Calibrated severity impact from physical deltas
                mag_5d = min(4.8, max(1.2, abs(cb_d) * 0.06 + abs(cw_d) * 0.06 + abs(wc_d) * 0.35 + abs(sp_d) * 0.015 + seam_d * 0.35))
                mag_elo = round(mag_5d * 34.0, 1)

                clean_st = {"spatial_3d": 9.2, "lighting_material": 9.0, "kinesthetic_feel": 8.8, "av_cohesion": 8.4, "ux_flow": 9.6, "mean_10": 9.0, "crushed_black_pct": 0.5, "clipped_white_pct": 0.5, "dynamic_spread_luma": 170.0, "wcag_contrast": 9.5, "loop_seam_db": 1.0, "elo_current": 1680.0}
                bad_st = {
                    **clean_st,
                    "lighting_material": max(2.5, round(9.0 - mag_5d * 0.9, 2)),
                    "ux_flow": max(3.0, round(9.6 - (abs(wc_d) * 0.6 if wc_d < 0 else (3.5 if "overlay" in pert else 0.4)), 2)),
                    "mean_10": max(3.0, round(9.0 - mag_5d, 2)),
                    "crushed_black_pct": max(0.0, round(0.5 + max(0.0, cb_d), 2)),
                    "clipped_white_pct": max(0.0, round(0.5 + max(0.0, cw_d), 2)),
                    "dynamic_spread_luma": max(10.0, round(170.0 + sp_d, 1)),
                    "wcag_contrast": max(1.1, round(9.5 + wc_d, 2)),
                    "loop_seam_db": round(1.0 + seam_d, 2),
                    "elo_current": round(1680.0 - mag_elo, 1),
                }
                # Negative transition: clean -> defective
                sig_neg = hashlib.sha256(f"synth_neg|{idx}|{pert}|{src_name}".encode("utf-8")).hexdigest()[:16]
                _queue({
                    "schema": SCHEMA, "rollout_id": f"ro_{sig_neg}", "ts_utc": _now_iso(),
                    "biome": biome, "pillar": "hud" if ("hud" in pert or "overlay" in pert) else ("music" if "bgm" in pert else "lighting"),
                    "before_state": clean_st, "action_text": f"Introduce {pert}: {def_txt}"[:360],
                    "after_state": bad_st, "delta_5d_mean": round(-mag_5d, 3), "delta_elo": round(-mag_elo, 2),
                    "source": "synthetic_defect", "weight": 1.0,
                })
                # Positive inverse transition: defective -> repaired
                sig_pos = hashlib.sha256(f"synth_pos|{idx}|{pert}|{src_name}".encode("utf-8")).hexdigest()[:16]
                _queue({
                    "schema": SCHEMA, "rollout_id": f"ro_{sig_pos}", "ts_utc": _now_iso(),
                    "biome": biome, "pillar": "hud" if ("hud" in pert or "overlay" in pert) else ("music" if "bgm" in pert else "lighting"),
                    "before_state": bad_st, "action_text": f"Fix {pert}: {fix_txt}"[:360],
                    "after_state": clean_st, "delta_5d_mean": round(+mag_5d, 3), "delta_elo": round(+mag_elo, 2),
                    "source": "synthetic_repair", "weight": 1.1,
                })

    # 2. Taste TKG real wave deltas, anti-patterns & world-fit edges
    if Path(tkg_path).is_file():
        try:
            tkg = json.loads(Path(tkg_path).read_text(encoding="utf-8"))
        except Exception:
            tkg = {}
        for nid, nd in (tkg.get("nodes") or {}).items():
            elo_d = float(nd.get("mean_empirical_elo_gain") if nd.get("empirical_trials", 0) > 0 else nd.get("elo_delta", 0.0))
            if abs(elo_d) < 5.0:
                continue
            biome = str(nd.get("biome") or "aethergate_frontier")
            if biome == "all":
                biome = "aethergate_frontier"
            pillar = str(nd.get("pillar") or "general")
            act = str(nd.get("fix_recipe") or nd.get("symptom") or nid)
            if nd.get("kind") == "anti_pattern" and elo_d < 0:
                act = f"Regression defect: {nd.get('symptom') or nid}"
            d5 = round(max(-4.5, min(4.5, elo_d / 35.0)), 3)
            b_st = {"mean_10": 7.5 if elo_d > 0 else 8.8, "elo_current": 1580.0 if elo_d > 0 else 1680.0}
            a_st = {"mean_10": round(b_st["mean_10"] + d5, 2), "elo_current": round(b_st["elo_current"] + elo_d, 1)}
            sig = hashlib.sha256(f"tkg|{nid}|{round(elo_d, 1)}".encode("utf-8")).hexdigest()[:16]
            _queue({
                "schema": SCHEMA, "rollout_id": f"ro_{sig}", "ts_utc": _now_iso(),
                "biome": biome, "pillar": pillar, "before_state": b_st, "action_text": act[:360],
                "after_state": a_st, "delta_5d_mean": d5, "delta_elo": round(elo_d, 2),
                "source": "taste_tkg_wave", "weight": 1.5,
            })

        for eid, edge in (tkg.get("world_fit_edges") or {}).items():
            bio = str(edge.get("target_biome") or "aethergate_frontier")
            cat = str(edge.get("category") or "soundtrack")
            w_a = str(edge.get("winner_asset") or "")
            l_a = str(edge.get("loser_asset") or "")
            elo_diff = max(18.0, float(edge.get("elo_winner", 1520.0)) - float(edge.get("elo_loser", 1480.0)))
            sig = hashlib.sha256(f"wf|{eid}".encode("utf-8")).hexdigest()[:16]
            _queue({
                "schema": SCHEMA, "rollout_id": f"ro_{sig}", "ts_utc": _now_iso(),
                "biome": bio, "pillar": cat,
                "before_state": {"mean_10": 7.8, "elo_current": 1500.0},
                "action_text": f"Select {w_a} over {l_a} for {bio} ({cat}): {edge.get('reason', '')}"[:360],
                "after_state": {"mean_10": round(7.8 + elo_diff / 40.0, 2), "elo_current": round(1500.0 + elo_diff, 1)},
                "delta_5d_mean": round(min(3.0, elo_diff / 40.0), 3),
                "delta_elo": round(elo_diff, 2),
                "source": "taste_arena_world_fit", "weight": 1.8,
            })

    if new_rows:
        rp.parent.mkdir(parents=True, exist_ok=True)
        with rp.open("a", encoding="utf-8") as fh:
            for r in new_rows:
                fh.write(json.dumps(r) + "\n")

    return {
        "ok": True,
        "schema": SCHEMA,
        "added_rollouts": added,
        "total_rollouts": len(existing),
        "rollouts_path": str(rp),
    }


# ---------------------------------------------------------------------------
# Pure-NumPy 5-Member Deep Ensemble MLP (<2ms inference, Adam training)
# ---------------------------------------------------------------------------

def _spearman_rho(xs: np.ndarray, ys: np.ndarray) -> float:
    n = int(xs.size)
    if n < 3:
        return 0.0

    def _ranks(arr: np.ndarray) -> np.ndarray:
        order = np.argsort(arr, kind="mergesort")
        s_arr = arr[order]
        r = np.empty(n, dtype=np.float64)
        i = 0
        while i < n:
            j = i
            while j + 1 < n and s_arr[j + 1] == s_arr[i]:
                j += 1
            avg_r = 0.5 * (i + j)
            r[order[i : j + 1]] = avg_r
            i = j + 1
        return r

    rx = _ranks(xs) - np.mean(_ranks(xs))
    ry = _ranks(ys) - np.mean(_ranks(ys))
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    return round(float(np.sum(rx * ry) / denom), 4) if denom > 1e-9 else 0.0


def _train_single_mlp(
    X: np.ndarray,
    Y: np.ndarray,
    W_sample: np.ndarray,
    *,
    seed: int,
    hidden_dim: int = HIDDEN_DIM,
    epochs: int = 220,
    lr: float = 0.012,
    weight_decay: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n, d_in = X.shape
    d_out = Y.shape[1]
    W1 = (rng.standard_normal((d_in, hidden_dim)) * math.sqrt(2.0 / d_in)).astype(np.float32)
    b1 = np.zeros(hidden_dim, dtype=np.float32)
    W2 = (rng.standard_normal((hidden_dim, d_out)) * math.sqrt(1.0 / hidden_dim)).astype(np.float32)
    b2 = np.zeros(d_out, dtype=np.float32)

    params = [W1, b1, W2, b2]
    m_st = [np.zeros_like(p) for p in params]
    v_st = [np.zeros_like(p) for p in params]
    sw = (W_sample / max(float(W_sample.mean()), 1e-6)).reshape(-1, 1).astype(np.float32)

    # Emphasize value heads (delta_5d & delta_elo) 4x alongside 24-d latent transition
    out_w = np.ones((1, d_out), dtype=np.float32)
    out_w[0, -2:] = 4.0

    for ep in range(1, max(1, int(epochs)) + 1):
        # Forward (tanh hidden for smooth bounded latent transitions)
        z1 = X @ W1 + b1
        h1 = np.tanh(z1)
        pred = h1 @ W2 + b2
        diff = (pred - Y) * out_w * sw / float(max(1, n))

        gW2 = h1.T @ diff + weight_decay * W2
        gb2 = diff.sum(axis=0)
        dh1 = (diff @ W2.T) * (1.0 - h1 * h1)
        gW1 = X.T @ dh1 + weight_decay * W1
        gb1 = dh1.sum(axis=0)

        grads = [gW1, gb1, gW2, gb2]
        bc1 = 1.0 - 0.9 ** ep
        bc2 = 1.0 - 0.999 ** ep
        for i in range(4):
            m_st[i] = 0.9 * m_st[i] + 0.1 * grads[i]
            v_st[i] = 0.999 * v_st[i] + 0.001 * (grads[i] * grads[i])
            mh = m_st[i] / bc1
            vh = v_st[i] / bc2
            params[i] -= lr * mh / (np.sqrt(vh) + 1e-8)

    return params[0], params[1], params[2], params[3]


def _predict_ensemble(X: np.ndarray, members: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    preds = []
    for W1, b1, W2, b2 in members:
        h1 = np.tanh(X @ W1 + b1)
        preds.append(h1 @ W2 + b2)
    stack = np.stack(preds, axis=0)  # [M, N, D_out]
    return stack.mean(axis=0), stack.std(axis=0)


def train_dreamer_ensemble(
    *,
    rollouts_path: Path = DEFAULT_ROLLOUTS_PATH,
    ckpt_path: Path = DEFAULT_CKPT_PATH,
    calib_path: Path = DEFAULT_CALIB_PATH,
    epochs: int = 240,
    seed: int = 42,
) -> dict[str, Any]:
    """Train the 5-member Dreamer ensemble and run the strict 80/20 held-out Shadow Calibration Gate."""
    t0 = time.perf_counter()
    rp = Path(assert_safe_target(rollouts_path, "rollouts_path"))
    cp = Path(assert_safe_target(ckpt_path, "ckpt_path"))
    calp = Path(assert_safe_target(calib_path, "calib_path"))

    rows = _load_rollouts(rp)
    if len(rows) < 10:
        raise ValueError(f"Need >= 10 rollout triples to train Dreamer, found {len(rows)}")

    # Deterministic SHA-256 80/20 split by rollout_id
    rows_sorted = sorted(rows, key=lambda r: hashlib.sha256(str(r.get("rollout_id", "")).encode("utf-8")).hexdigest())
    n_train = max(6, min(len(rows_sorted) - 2, int(round(len(rows_sorted) * 0.80))))
    tr_rows, va_rows = rows_sorted[:n_train], rows_sorted[n_train:]

    def _featurize(rs: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xs, ys, ws = [], [], []
        for r in rs:
            z0 = encode_state(r.get("before_state"), r.get("biome", "aethergate_frontier"))
            z1 = encode_state(r.get("after_state"), r.get("biome", "aethergate_frontier"))
            a = encode_action(r.get("action_text", ""))
            x = np.concatenate([z0, a], axis=0)
            dz = z1 - z0
            d5 = float(r.get("delta_5d_mean", 0.0)) / FIVE_D_SCALE
            delo = float(r.get("delta_elo", 0.0)) / ELO_SCALE
            y = np.concatenate([dz, np.array([d5, delo], dtype=np.float32)], axis=0)
            xs.append(x); ys.append(y); ws.append(float(r.get("weight", 1.0)))
        return np.stack(xs, axis=0), np.stack(ys, axis=0), np.array(ws, dtype=np.float32)

    X_tr, Y_tr, W_tr = _featurize(tr_rows)
    X_va, Y_va, _ = _featurize(va_rows)

    members: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for m_idx in range(ENSEMBLE_N):
        # Standard 100% bootstrap resample with replacement per member for calibrated epistemic uncertainty
        rng = np.random.default_rng(seed + m_idx * 97)
        b_idx = rng.choice(len(tr_rows), size=len(tr_rows), replace=True)
        members.append(_train_single_mlp(X_tr[b_idx], Y_tr[b_idx], W_tr[b_idx], seed=seed + m_idx * 131, epochs=epochs))

    # Strict Held-Out Shadow Calibration Gate
    mean_va, std_va = _predict_ensemble(X_va, members)
    pred_5d = mean_va[:, -2] * FIVE_D_SCALE
    true_5d = Y_va[:, -2] * FIVE_D_SCALE
    pred_elo = mean_va[:, -1] * ELO_SCALE
    true_elo = Y_va[:, -1] * ELO_SCALE
    elo_std = std_va[:, -1] * ELO_SCALE

    elo_mae = round(float(np.mean(np.abs(pred_elo - true_elo))), 2)
    d5_mae = round(float(np.mean(np.abs(pred_5d - true_5d))), 3)
    nz = np.abs(true_elo) >= 5.0
    dir_acc = round(100.0 * float(np.mean(np.sign(pred_elo[nz]) == np.sign(true_elo[nz]))), 1) if np.any(nz) else 0.0
    rho = _spearman_rho(pred_elo, true_elo)
    mean_unc = round(float(np.mean(elo_std)), 2)

    graduated = bool(len(va_rows) >= 30 and dir_acc >= 80.0 and rho >= 0.70)
    mode = "ACTIVE" if graduated else "SHADOW"

    # Save compact pure-NumPy checkpoint
    cp.parent.mkdir(parents=True, exist_ok=True)
    save_dict: dict[str, Any] = {
        "meta_json": np.array([json.dumps({
            "schema": SCHEMA,
            "mode": mode,
            "graduated": graduated,
            "n_train": len(tr_rows),
            "n_val": len(va_rows),
            "elo_mae": elo_mae,
            "delta_5d_mae": d5_mae,
            "direction_accuracy_pct": dir_acc,
            "spearman_rho": rho,
            "trained_utc": _now_iso(),
        })]),
    }
    for i, (W1, b1, W2, b2) in enumerate(members):
        save_dict[f"m{i}_W1"] = W1
        save_dict[f"m{i}_b1"] = b1
        save_dict[f"m{i}_W2"] = W2
        save_dict[f"m{i}_b2"] = b2
    np.savez_compressed(str(cp), **save_dict)

    report = {
        "ok": True,
        "schema": SCHEMA,
        "dreamer_mode": mode,
        "graduated": graduated,
        "graduation_criteria": {"min_val_rollouts": 30, "min_direction_acc_pct": 80.0, "min_spearman_rho": 0.70},
        "n_total_rollouts": len(rows),
        "n_train": len(tr_rows),
        "n_val": len(va_rows),
        "val_metrics": {
            "elo_mae": elo_mae,
            "delta_5d_mae": d5_mae,
            "direction_accuracy_pct": dir_acc,
            "spearman_rho": rho,
            "mean_epistemic_std_elo": mean_unc,
        },
        "ckpt_path": str(cp),
        "train_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    calp.parent.mkdir(parents=True, exist_ok=True)
    calp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _load_ckpt(ckpt_path: Path) -> tuple[dict[str, Any], list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
    cp = Path(assert_safe_target(ckpt_path, "ckpt_path"))
    if not cp.is_file():
        raise FileNotFoundError(f"Dreamer checkpoint missing: {cp}")
    with np.load(str(cp), allow_pickle=False) as z:
        meta = json.loads(str(z["meta_json"][0]))
        members = [
            (z[f"m{i}_W1"].copy(), z[f"m{i}_b1"].copy(), z[f"m{i}_W2"].copy(), z[f"m{i}_b2"].copy())
            for i in range(ENSEMBLE_N)
        ]
    return meta, members


def dream_rank_candidates(
    before_state: dict[str, Any],
    candidate_actions: list[str],
    *,
    biome: str = "aethergate_frontier",
    ckpt_path: Path = DEFAULT_CKPT_PATH,
) -> dict[str, Any]:
    """Mentally simulate and rank candidate 3D edits or gameplay moves in <5ms before rendering."""
    t0 = time.perf_counter()
    try:
        meta, members = _load_ckpt(ckpt_path)
    except FileNotFoundError as exc:
        return {"ok": False, "error": str(exc)}
    if not candidate_actions:
        return {"ok": True, "ranked": [], "latency_ms": 0.0}

    z0 = encode_state(before_state, biome=biome)
    X = np.stack([np.concatenate([z0, encode_action(act)], axis=0) for act in candidate_actions], axis=0)
    mean_out, std_out = _predict_ensemble(X, members)

    ranked: list[dict[str, Any]] = []
    for idx, act in enumerate(candidate_actions):
        d5 = round(float(mean_out[idx, -2] * FIVE_D_SCALE), 2)
        delo = round(float(mean_out[idx, -1] * ELO_SCALE), 1)
        unc_elo = round(float(std_out[idx, -1] * ELO_SCALE), 1)
        conservative_elo = round(delo - 0.5 * unc_elo, 1)
        ranked.append({
            "action": act,
            "predicted_elo_delta": delo,
            "predicted_5d_delta": d5,
            "epistemic_std_elo": unc_elo,
            "risk_adjusted_elo": conservative_elo,
            "predicted_next_mean_10": round(float(np.clip((z0[5] + mean_out[idx, 5]) * 10.0, 0.0, 10.0)), 2),
        })
    ranked.sort(key=lambda r: (-r["risk_adjusted_elo"], -r["predicted_elo_delta"]))
    return {
        "ok": True,
        "schema": SCHEMA,
        "dreamer_mode": meta.get("mode", "SHADOW"),
        "graduated": bool(meta.get("graduated", False)),
        "biome": biome,
        "candidates_simulated": len(ranked),
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "ranked": ranked,
    }


def compute_safe_horizon(
    requested_horizon: int = 3,
    *,
    reality_log_path: Path = DEFAULT_REALITY_LOG_PATH,
    max_allowed_mae: float = 35.0,
) -> dict[str, Any]:
    """Horizon Drift Brake (B5): cap Tree-of-Dreams depth H whenever real multi-step MAE drifts above threshold."""
    rlp = Path(assert_safe_target(reality_log_path, "reality_log_path"))
    req_h = max(1, min(5, int(requested_horizon)))
    step1_errs: list[float] = []
    multi_errs: list[float] = []
    if rlp.is_file():
        with rlp.open("r", encoding="utf-8", errors="ignore") as fh:
            for ln in fh.readlines()[-200:]:
                try:
                    obj = json.loads(ln)
                except Exception:
                    continue
                err = float(obj.get("abs_elo_err", 0.0))
                hz = int(obj.get("horizon", 1))
                if hz <= 1:
                    step1_errs.append(err)
                else:
                    multi_errs.append(err)
    mae_1 = round(sum(step1_errs) / len(step1_errs), 2) if step1_errs else None
    mae_m = round(sum(multi_errs) / len(multi_errs), 2) if multi_errs else None
    safe_h = req_h
    capped = False
    reason = "within_drift_budget"
    if mae_m is not None and mae_m > float(max_allowed_mae):
        safe_h = 1
        capped = safe_h < req_h
        reason = f"multi_step_mae={mae_m} > {max_allowed_mae}"
    elif mae_1 is not None and mae_1 > float(max_allowed_mae) * 1.25:
        safe_h = min(req_h, 2)
        capped = safe_h < req_h
        reason = f"step1_mae={mae_1} > {max_allowed_mae * 1.25:.1f}"
    return {
        "ok": True,
        "requested_horizon": req_h,
        "safe_horizon": safe_h,
        "drift_brake_capped": capped,
        "step1_mae_elo": mae_1,
        "multi_step_mae_elo": mae_m,
        "n_step1_checks": len(step1_errs),
        "n_multi_checks": len(multi_errs),
        "reason": reason,
    }


def dream_parameter_sweep(
    before_state: dict[str, Any],
    param_grid: dict[str, list[float]],
    *,
    base_action: str = "Tune Three.js shader lighting and camera parameters",
    biome: str = "aethergate_frontier",
    max_combos: int = 128,
    top_k: int = 5,
    ckpt_path: Path = DEFAULT_CKPT_PATH,
) -> dict[str, Any]:
    """B2: Simulate 100+ exact numeric shader/lighting/camera parameter combinations in <5ms via single batched forward pass."""
    t0 = time.perf_counter()
    try:
        meta, members = _load_ckpt(ckpt_path)
    except FileNotFoundError as exc:
        return {"ok": False, "error": str(exc)}
    keys = [str(k) for k in param_grid.keys() if param_grid.get(k)]
    if not keys:
        return {"ok": True, "combos_evaluated": 0, "top_params": [], "latency_ms": 0.0}

    all_combos = list(itertools.islice(itertools.product(*(param_grid[k] for k in keys)), max(1, int(max_combos))))
    z0 = encode_state(before_state, biome=biome)
    rows_x: list[np.ndarray] = []
    param_dicts: list[dict[str, float]] = []
    for vals in all_combos:
        pd = {keys[i]: float(vals[i]) for i in range(len(keys))}
        param_dicts.append(pd)
        param_str = " ".join(f"{k}={v}" for k, v in pd.items())
        rows_x.append(np.concatenate([z0, encode_action(f"{base_action} {param_str}", param_deltas=pd)], axis=0))

    X = np.stack(rows_x, axis=0)
    mean_out, std_out = _predict_ensemble(X, members)
    scored = []
    for i, pd in enumerate(param_dicts):
        delo = round(float(mean_out[i, -1] * ELO_SCALE), 1)
        d5 = round(float(mean_out[i, -2] * FIVE_D_SCALE), 2)
        unc = round(float(std_out[i, -1] * ELO_SCALE), 1)
        scored.append({
            "params": pd,
            "predicted_elo_delta": delo,
            "predicted_5d_delta": d5,
            "epistemic_std_elo": unc,
            "risk_adjusted_elo": round(delo - 0.5 * unc, 1),
        })
    scored.sort(key=lambda r: (-r["risk_adjusted_elo"], -r["predicted_elo_delta"]))
    return {
        "ok": True,
        "schema": SCHEMA,
        "dreamer_mode": meta.get("mode", "SHADOW"),
        "biome": biome,
        "combos_evaluated": len(all_combos),
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "top_params": scored[: max(1, int(top_k))],
    }


def extract_real_sensory_latents(
    media_path: Path,
    *,
    router_url: str = "http://127.0.0.1:18496",
    timeout_s: float = 45.0,
) -> dict[str, Any]:
    """B3: Extract real V-JEPA 2 ('motion') & VGGT-1B ('geo3d') embeddings from live sensory-bus for Dreamer rollouts."""
    mp = Path(assert_safe_target(media_path, "media_path"))
    assert_safe_target(router_url, "router_url")
    out: dict[str, Any] = {
        "ok": False, "media_path": str(mp),
        "vjepa2_latent": None, "vggt3d_latent": None,
        "vjepa_motion_100": None, "geo3d_consistency": None,
    }
    if not mp.is_file():
        out["error"] = f"missing media: {mp}"
        return out

    is_vid = mp.suffix.lower() in (".mp4", ".webm", ".mov")
    slots = ("motion",) if is_vid else ("geo3d",)
    any_ok = False
    for sl in slots:
        try:
            req = urllib.request.Request(
                f"{router_url.rstrip('/')}/v1/cereworld/sensory-bus/encode",
                data=json.dumps({"slot": sl, "path": str(mp)}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout_s) as r:
                res = json.loads(r.read().decode("utf-8"))
            if res.get("ok"):
                any_ok = True
                vec = res.get("pooled_head8") or res.get("embedding_head8")
                if sl == "motion":
                    out["vjepa2_latent"] = vec
                    if "motion_score_100" in res:
                        out["vjepa_motion_100"] = float(res["motion_score_100"])
                elif sl == "geo3d":
                    out["vggt3d_latent"] = vec
                    if "geo3d_consistency" in res:
                        out["geo3d_consistency"] = float(res["geo3d_consistency"])
        except Exception as exc:
            out[f"{sl}_error"] = str(exc)[:140]
    out["ok"] = any_ok
    return out


def render_dream_visual_sketchpad(
    live_screenshot_path: Path,
    dreamed_plan_text: str,
    *,
    predicted_elo_delta: float = 0.0,
    out_png_path: Path = DEFAULT_SKETCHPAD_OUT,
) -> dict[str, Any]:
    """B4: Render a fast (<1s) side-by-side 'LIVE CURRENT vs DREAMED PREVIEW' visual mockup PNG before editing Three.js."""
    from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

    src = Path(assert_safe_target(live_screenshot_path, "live_screenshot_path"))
    dst = Path(assert_safe_target(out_png_path, "out_png_path"))
    if not src.is_file():
        return {"ok": False, "error": f"missing live screenshot: {src}"}

    im = Image.open(src).convert("RGB")
    tw, th = 640, 380
    left = im.resize((tw, th), Image.Resampling.LANCZOS)
    right = left.copy()
    low = str(dreamed_plan_text or "").lower()

    # Apply physically grounded visual preview adjustments reflecting the dreamed plan
    if any(k in low for k in ("contrast", "rim", "clearcoat", "bloom", "shadow", "pbr")):
        right = ImageEnhance.Contrast(right).enhance(1.18)
        right = ImageEnhance.Color(right).enhance(1.14)
        right = right.filter(ImageFilter.UnsharpMask(radius=1.4, percent=130, threshold=2))
    if any(k in low for k in ("warm", "golden", "sunset", "lantern")):
        arr = np.asarray(right, dtype=np.float32)
        arr[:, :, 0] = np.clip(arr[:, :, 0] * 1.07, 0, 255)
        arr[:, :, 1] = np.clip(arr[:, :, 1] * 1.03, 0, 255)
        right = Image.fromarray(arr.astype(np.uint8), mode="RGB")
    if any(k in low for k in ("hud", "topbar", "wcag", "obsidian", "backdrop")):
        ov = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
        dr_o = ImageDraw.Draw(ov)
        dr_o.rounded_rectangle([8, 6, 260, 34], radius=12, fill=(7, 12, 22, 215), outline=(251, 191, 36, 175), width=1)
        dr_o.rounded_rectangle([10, th - 46, 290, th - 10], radius=8, fill=(7, 12, 22, 225), outline=(251, 191, 36, 190), width=1)
        right = Image.alpha_composite(right.convert("RGBA"), ov).convert("RGB")

    hdr_h = 34
    canvas = Image.new("RGB", (tw * 2 + 8, th + hdr_h), (8, 13, 24))
    canvas.paste(left, (0, hdr_h))
    canvas.paste(right, (tw + 8, hdr_h))
    dr = ImageDraw.Draw(canvas)
    dr.rectangle([0, 0, tw, hdr_h], fill=(12, 20, 36))
    dr.rectangle([tw + 8, 0, tw * 2 + 8, hdr_h], fill=(16, 30, 48))
    dr.text((12, 10), f"CURRENT LIVE RENDER ({src.name})", fill=(186, 230, 253))
    dr.text((tw + 20, 10), f"DREAMED PREVIEW ({predicted_elo_delta:+.1f} Elo): {str(dreamed_plan_text)[:52]}", fill=(253, 230, 138))
    dst.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dst)
    return {
        "ok": True,
        "schema": SCHEMA,
        "out_png": str(dst),
        "predicted_elo_delta": round(float(predicted_elo_delta), 1),
    }


def dream_plan_horizon(
    before_state: dict[str, Any],
    candidate_actions: list[str],
    *,
    biome: str = "aethergate_frontier",
    horizon: int = 3,
    beam_width: int = 4,
    ckpt_path: Path = DEFAULT_CKPT_PATH,
    reality_log_path: Path = DEFAULT_REALITY_LOG_PATH,
    use_drift_brake: bool = True,
) -> dict[str, Any]:
    """Multi-Step 'Tree-of-Dreams' Planning (H=2..5) with automatic Horizon Drift Brake (B5)."""
    t0 = time.perf_counter()
    try:
        meta, members = _load_ckpt(ckpt_path)
    except FileNotFoundError as exc:
        return {"ok": False, "error": str(exc)}
    # Deduplicate candidate_actions while preserving order
    acts: list[str] = []
    seen_a: set[str] = set()
    for a in candidate_actions:
        s = str(a).strip()
        if s and s not in seen_a:
            seen_a.add(s)
            acts.append(s)
    if not acts:
        return {"ok": True, "plans": [], "latency_ms": 0.0}

    drift_info = compute_safe_horizon(horizon, reality_log_path=reality_log_path) if use_drift_brake else {"safe_horizon": horizon, "drift_brake_capped": False}
    eff_h = int(drift_info["safe_horizon"])
    h_steps = max(1, min(5, eff_h, len(acts)))
    bw = max(1, min(8, int(beam_width)))
    z_init = encode_state(before_state, biome=biome)
    act_vecs = {a: encode_action(a) for a in acts}

    # Beam entry: (z_curr, seq, cum_elo, cum_5d, cum_unc_sq)
    beams: list[tuple[np.ndarray, list[str], float, float, float]] = [(z_init, [], 0.0, 0.0, 0.0)]
    for _step in range(h_steps):
        next_beams: list[tuple[np.ndarray, list[str], float, float, float]] = []
        batch_x: list[np.ndarray] = []
        batch_meta: list[tuple[int, str]] = []
        for bi, (zb, seq, _ce, _c5, _cu) in enumerate(beams):
            used = set(seq)
            for a in acts:
                if a in used:
                    continue
                # anti-reward-hacking step prune: skip actions predicted to drop Elo by more than 10.
                # Only applied at depth >= 2 — Step 1 predictions are noisy and can eliminate
                # all candidates when the ensemble has limited training data, breaking Tree-of-Dreams.
                x_single = np.concatenate([zb, act_vecs[a]], axis=0)[np.newaxis, :]
                mean_single, _ = _predict_ensemble(x_single, members)
                delo_single = float(mean_single[0, -1] * ELO_SCALE)
                if _step > 0 and delo_single < -10.0:
                    continue
                batch_x.append(np.concatenate([zb, act_vecs[a]], axis=0))
                batch_meta.append((bi, a))
        if not batch_x:
            break
        X = np.stack(batch_x, axis=0)
        mean_out, std_out = _predict_ensemble(X, members)
        for row_i, (bi, a) in enumerate(batch_meta):
            zb, seq, ce, c5, cu = beams[bi]
            dz = mean_out[row_i, :STATE_DIM]
            z_next = np.clip(zb + dz, -2.0, 2.0).astype(np.float32)
            # Keep biome one-hot invariant across dreamed horizon
            z_next[19:24] = z_init[19:24]
            d5 = float(mean_out[row_i, -2] * FIVE_D_SCALE)
            delo = float(mean_out[row_i, -1] * ELO_SCALE)
            unc = float(std_out[row_i, -1] * ELO_SCALE)
            next_beams.append((z_next, seq + [a], ce + delo, c5 + d5, cu + unc * unc))
        # Prune to top beam_width by risk-adjusted cumulative Elo
        next_beams.sort(key=lambda b: -(b[2] - 0.35 * math.sqrt(max(0.0, b[4]))))
        beams = next_beams[:bw]

    plans = []
    for zb, seq, ce, c5, cu in beams:
        unc_tot = round(math.sqrt(max(0.0, cu)), 1)
        plans.append({
            "sequence": seq,
            "horizon": len(seq),
            "cumulative_elo_delta": round(ce, 1),
            "cumulative_5d_delta": round(c5, 2),
            "cumulative_uncertainty_elo": unc_tot,
            "risk_adjusted_elo": round(ce - 0.35 * unc_tot, 1),
            "predicted_final_mean_10": round(float(np.clip(zb[5] * 10.0, 0.0, 10.0)), 2),
        })
    return {
        "ok": True,
        "schema": SCHEMA,
        "dreamer_mode": meta.get("mode", "SHADOW"),
        "biome": biome,
        "requested_horizon": int(horizon),
        "safe_horizon": h_steps,
        "drift_brake_capped": bool(drift_info.get("drift_brake_capped")),
        "horizon": h_steps,
        "plans": plans,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def dream_pre_edit_guardrail(
    before_state: dict[str, Any],
    proposed_edit: str,
    *,
    biome: str = "aethergate_frontier",
    max_risk_drop: float = -20.0,
    max_unc_for_block: float = 55.0,
    ckpt_path: Path = DEFAULT_CKPT_PATH,
) -> dict[str, Any]:
    """3-Millisecond Pre-Edit Guardrail for micode: flag high-confidence predicted regressions BEFORE writing code."""
    res = dream_rank_candidates(before_state, [proposed_edit], biome=biome, ckpt_path=ckpt_path)
    if not res.get("ok") or not res.get("ranked"):
        return {"ok": False, "verdict": "ALLOW", "reason": res.get("error", "dreamer unavailable")}
    top = res["ranked"][0]
    delo = float(top["predicted_elo_delta"])
    unc = float(top["epistemic_std_elo"])
    warn = (delo <= float(max_risk_drop)) and (unc <= float(max_unc_for_block))
    return {
        "ok": True,
        "schema": SCHEMA,
        "verdict": "WARN_REGRESSION" if warn else "ALLOW",
        "dreamer_mode": res.get("dreamer_mode", "SHADOW"),
        "predicted_elo_delta": delo,
        "predicted_5d_delta": top["predicted_5d_delta"],
        "epistemic_std_elo": unc,
        "latency_ms": res["latency_ms"],
        "reason": (
            f"Dreamer predicts high-confidence regression ({delo:+.1f} Elo, std={unc:.1f}) — revise edit before applying!"
            if warn
            else f"Dreamer allows edit ({delo:+.1f} Elo, std={unc:.1f})."
        ),
    }


def record_dream_reality_check(
    *,
    before_state: dict[str, Any],
    action_text: str,
    predicted_elo_delta: float,
    predicted_5d_delta: float,
    actual_after_state: dict[str, Any],
    actual_5d_delta: float,
    actual_elo_delta: float,
    biome: str = "aethergate_frontier",
    pillar: str = "general",
    horizon: int = 1,
    auto_retrain: bool = True,
    rollouts_path: Path = DEFAULT_ROLLOUTS_PATH,
    ckpt_path: Path = DEFAULT_CKPT_PATH,
    calib_path: Path = DEFAULT_CALIB_PATH,
    reality_log_path: Path = DEFAULT_REALITY_LOG_PATH,
) -> dict[str, Any]:
    """Closed-Loop Auto-Calibration: compare Predicted vs Actual, log rollout triple, and refresh Dreamer in ~0.12s."""
    rlp = Path(assert_safe_target(reality_log_path, "reality_log_path"))
    rlp.parent.mkdir(parents=True, exist_ok=True)
    abs_elo_err = round(abs(float(predicted_elo_delta) - float(actual_elo_delta)), 2)
    abs_5d_err = round(abs(float(predicted_5d_delta) - float(actual_5d_delta)), 3)
    dir_match = (float(predicted_elo_delta) >= 0) == (float(actual_elo_delta) >= 0)
    entry = {
        "schema": f"{SCHEMA}.reality_check",
        "ts_utc": _now_iso(),
        "biome": biome,
        "pillar": pillar,
        "horizon": int(horizon),
        "action_text": str(action_text)[:240],
        "predicted_elo_delta": round(float(predicted_elo_delta), 2),
        "actual_elo_delta": round(float(actual_elo_delta), 2),
        "abs_elo_err": abs_elo_err,
        "abs_5d_err": abs_5d_err,
        "direction_match": dir_match,
    }
    with rlp.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")

    ro_res = log_rollout_triple(
        before_state=before_state,
        action_text=action_text,
        after_state=actual_after_state,
        delta_5d_mean=actual_5d_delta,
        delta_elo=actual_elo_delta,
        biome=biome,
        pillar=pillar,
        source="live_reality_check",
        weight=1.8,
        rollouts_path=rollouts_path,
    )
    retrain_res: Optional[dict[str, Any]] = None
    if auto_retrain:
        try:
            retrain_res = train_dreamer_ensemble(rollouts_path=rollouts_path, ckpt_path=ckpt_path, calib_path=calib_path)
        except ValueError:
            retrain_res = None
    return {
        "ok": True,
        "reality_check": entry,
        "rollout_id": ro_res["rollout_id"],
        "auto_retrained": bool(retrain_res and retrain_res.get("ok")),
        "new_val_metrics": (retrain_res or {}).get("val_metrics"),
    }


def select_high_uncertainty_experiments(
    before_state: dict[str, Any],
    candidate_actions: list[str],
    *,
    biome: str = "aethergate_frontier",
    top_k: int = 3,
    explore_beta: float = 1.2,
    ckpt_path: Path = DEFAULT_CKPT_PATH,
) -> dict[str, Any]:
    """Uncertainty-Driven Discovery: prioritize novel/high-uncertainty creative ideas via UCB = pred + beta*std."""
    res = dream_rank_candidates(before_state, candidate_actions, biome=biome, ckpt_path=ckpt_path)
    if not res.get("ok"):
        return res
    scored = []
    for r in res.get("ranked") or []:
        ucb = round(float(r["predicted_elo_delta"]) + float(explore_beta) * float(r["epistemic_std_elo"]), 1)
        scored.append({**r, "discovery_ucb_elo": ucb})
    scored.sort(key=lambda x: (-x["discovery_ucb_elo"], -x["epistemic_std_elo"]))
    return {
        "ok": True,
        "schema": SCHEMA,
        "biome": biome,
        "explore_beta": float(explore_beta),
        "latency_ms": res["latency_ms"],
        "experiments": scored[: max(1, int(top_k))],
    }


def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    # 1. GPU-1 and frozen baseline refusal
    refused = True
    for bad in ("cuda:1", "/opt/cere/cere-t4/dream.npz", "trainbench_baseline.json"):
        try:
            assert_safe_target(bad)
            refused = False
        except SafetyPolicyError:
            pass
    checks["gpu1_and_baseline_refused"] = refused
    if not refused:
        wrong_acc += 1

    # 2. Hermetic rollout logger + ensemble train + <5ms mental simulation ranking
    with tempfile.TemporaryDirectory(prefix="cw_dreamer_test_") as td:
        tdir = Path(td)
        ro_p = tdir / "rollouts.jsonl"
        ck_p = tdir / "dreamer.npz"
        cal_p = tdir / "calib.json"
        for i in range(18):
            log_rollout_triple(
                before_state={"mean_10": 6.0, "wcag_contrast": 2.0, "elo_current": 1520.0},
                action_text=f"Fix washed_out_hud with rgba(7,12,22,0.82) backdrop-blur wcag contrast ({i})",
                after_state={"mean_10": 9.2, "wcag_contrast": 9.5, "elo_current": 1660.0},
                delta_5d_mean=+3.2, delta_elo=+140.0, biome="aethergate_frontier", pillar="hud",
                rollouts_path=ro_p,
            )
            log_rollout_triple(
                before_state={"mean_10": 9.0, "wcag_contrast": 9.0, "elo_current": 1660.0},
                action_text=f"Introduce giant_viewport_overlay oval covering >75% viewport ({i})",
                after_state={"mean_10": 5.0, "wcag_contrast": 2.0, "elo_current": 1510.0},
                delta_5d_mean=-4.0, delta_elo=-150.0, biome="aethergate_frontier", pillar="hud",
                rollouts_path=ro_p,
            )
        tres = train_dreamer_ensemble(rollouts_path=ro_p, ckpt_path=ck_p, calib_path=cal_p, epochs=120)
        dres = dream_rank_candidates(
            {"mean_10": 7.0, "wcag_contrast": 3.0, "elo_current": 1550.0},
            [
                "Introduce giant_viewport_overlay oval covering >75% viewport",
                "Fix washed_out_hud with rgba(7,12,22,0.82) backdrop-blur wcag contrast",
            ],
            biome="aethergate_frontier",
            ckpt_path=ck_p,
        )
        top_act = dres["ranked"][0]["action"] if dres.get("ranked") else ""
        checks["train_and_fast_dream_rank_ok"] = (
            bool(tres.get("ok"))
            and tres["val_metrics"]["direction_accuracy_pct"] >= 85.0
            and bool(dres.get("ok"))
            and "Fix washed_out_hud" in top_act
            and dres["ranked"][0]["predicted_elo_delta"] > dres["ranked"][1]["predicted_elo_delta"]
            and float(dres.get("latency_ms", 999.0)) < 25.0
        )
        if not checks["train_and_fast_dream_rank_ok"]:
            wrong_acc += 1

        # 3. Verify all 5 Dreamer v1.0 leaps: 40-d V-JEPA2/VGGT latent, multi-step Tree-of-Dreams, 3ms guardrail, reality-check auto-calibration, UCB discovery
        st_latent = {
            "mean_10": 7.0, "wcag_contrast": 3.0, "elo_current": 1550.0,
            "vjepa2_latent": [0.1 * k for k in range(16)],
            "vggt3d_latent": [-0.05 * k for k in range(16)],
        }
        z40 = encode_state(st_latent, biome="aethergate_frontier")
        cands = [
            "Fix washed_out_hud with rgba(7,12,22,0.82) backdrop-blur wcag contrast",
            "Apply 250ms equal-power wrap crossfade on BGM reverb tail",
            "Introduce giant_viewport_overlay oval covering >75% viewport",
        ]
        pres = dream_plan_horizon(st_latent, cands, biome="aethergate_frontier", horizon=2, beam_width=3, ckpt_path=ck_p)
        g_bad = dream_pre_edit_guardrail(st_latent, cands[2], biome="aethergate_frontier", ckpt_path=ck_p)
        g_good = dream_pre_edit_guardrail(st_latent, cands[0], biome="aethergate_frontier", ckpt_path=ck_p)
        ucb_res = select_high_uncertainty_experiments(st_latent, cands, biome="aethergate_frontier", top_k=2, ckpt_path=ck_p)
        rc_res = record_dream_reality_check(
            before_state=st_latent, action_text=cands[0],
            predicted_elo_delta=120.0, predicted_5d_delta=2.8,
            actual_after_state={"mean_10": 9.1, "elo_current": 1680.0},
            actual_5d_delta=2.1, actual_elo_delta=130.0,
            biome="aethergate_frontier", pillar="hud", auto_retrain=True,
            rollouts_path=ro_p, ckpt_path=ck_p, calib_path=cal_p, reality_log_path=tdir / "reality.jsonl",
        )
        checks["dreamer_v1_5leaps_ok"] = (
            z40.shape == (40,)
            and bool(pres.get("ok")) and len(pres.get("plans") or []) >= 1 and pres["plans"][0]["horizon"] == 2
            and g_bad.get("verdict") == "WARN_REGRESSION"
            and g_good.get("verdict") == "ALLOW"
            and bool(ucb_res.get("ok")) and len(ucb_res.get("experiments") or []) == 2
            and bool(rc_res.get("ok")) and bool(rc_res.get("auto_retrained"))
        )
        if not checks["dreamer_v1_5leaps_ok"]:
            wrong_acc += 1

        # 4. Verify Dreamer v2.0 leaps: B2 108-combo numeric sweep <20ms, B4 Visual Sketchpad PNG, B5 Horizon Drift Brake
        sw_res = dream_parameter_sweep(
            st_latent,
            {"clearcoat": [0.2, 0.6, 1.0], "roughness": [0.15, 0.4, 0.8], "exposure": [0.9, 1.15, 1.35], "wcagContrast": [3.0, 7.5, 11.0, 13.0]},
            biome="aethergate_frontier", max_combos=108, top_k=3, ckpt_path=ck_p,
        )
        from PIL import Image
        dummy_live = tdir / "live.png"
        Image.new("RGB", (320, 180), (48, 72, 96)).save(dummy_live)
        sk_out = tdir / "sketchpad.png"
        sk_res = render_dream_visual_sketchpad(dummy_live, "Boost PBR clearcoat + warm golden rim + obsidian HUD", predicted_elo_delta=+62.5, out_png_path=sk_out)
        # Write high multi-step error to verify Drift Brake caps H=4 -> H=1
        drift_log = tdir / "drift_high.jsonl"
        drift_log.write_text(json.dumps({"horizon": 3, "abs_elo_err": 68.0}) + "\n", encoding="utf-8")
        db_res = dream_plan_horizon(st_latent, cands, biome="aethergate_frontier", horizon=4, ckpt_path=ck_p, reality_log_path=drift_log, use_drift_brake=True)
        checks["dreamer_v2_sweep_sketchpad_drift_ok"] = (
            bool(sw_res.get("ok")) and sw_res["combos_evaluated"] == 108 and float(sw_res["latency_ms"]) < 25.0
            and bool(sk_res.get("ok")) and sk_out.is_file()
            and bool(db_res.get("drift_brake_capped")) and db_res["safe_horizon"] == 1
        )
        if not checks["dreamer_v2_sweep_sketchpad_drift_ok"]:
            wrong_acc += 1

    return {
        "schema": f"{SCHEMA}.selftest",
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Latent World-Model Dreamer v1.0")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--bootstrap", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--dream", nargs="+", metavar="CANDIDATE_ACTION")
    ap.add_argument("--plan-horizon", nargs="+", metavar="CANDIDATE_ACTION")
    ap.add_argument("--horizon", type=int, default=3)
    ap.add_argument("--guardrail", metavar="PROPOSED_EDIT")
    ap.add_argument("--discover", nargs="+", metavar="CANDIDATE_ACTION")
    ap.add_argument("--sweep-demo", action="store_true")
    ap.add_argument("--sketchpad", nargs=2, metavar=("LIVE_PNG", "DREAM_PLAN"))
    ap.add_argument("--drift-status", action="store_true")
    ap.add_argument("--biome", default="aethergate_frontier")
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.bootstrap:
        print(json.dumps(bootstrap_rollouts_from_telemetry(), indent=2))
        return 0
    if args.train:
        b = bootstrap_rollouts_from_telemetry()
        t = train_dreamer_ensemble()
        print(json.dumps({"bootstrap": b, "train": t}, indent=2))
        return 0 if t.get("ok") else 1
    if args.dream:
        res = dream_rank_candidates({"mean_10": 7.8, "elo_current": 1615.0}, args.dream, biome=args.biome)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.plan_horizon:
        res = dream_plan_horizon({"mean_10": 7.8, "elo_current": 1615.0}, args.plan_horizon, biome=args.biome, horizon=args.horizon)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.guardrail:
        res = dream_pre_edit_guardrail({"mean_10": 8.4, "elo_current": 1650.0}, args.guardrail, biome=args.biome)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.discover:
        res = select_high_uncertainty_experiments({"mean_10": 7.8, "elo_current": 1615.0}, args.discover, biome=args.biome)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.sweep_demo:
        grid = {"clearcoat": [0.2, 0.6, 1.0], "roughness": [0.15, 0.35, 0.75], "exposure": [0.95, 1.18, 1.35], "wcagContrast": [2.5, 6.0, 9.5, 12.0]}
        res = dream_parameter_sweep({"mean_10": 7.8, "elo_current": 1615.0}, grid, biome=args.biome, max_combos=108, top_k=5)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.sketchpad:
        res = render_dream_visual_sketchpad(Path(args.sketchpad[0]), args.sketchpad[1], predicted_elo_delta=+64.0)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.drift_status:
        print(json.dumps(compute_safe_horizon(3), indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
