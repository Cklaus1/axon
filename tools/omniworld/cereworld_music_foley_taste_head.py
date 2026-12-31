#!/usr/bin/env python3
"""CereWorld — Music & Foley Taste Discriminator Head (DSP + Psychoacoustic Pairwise Model).

Trains fast, interpretable pairwise/ordinal taste heads on the NAS critic-grounded
`music_ost/{great,good,bad}` and `foley_sfx/{great,good,bad}` archives so Mel can
actually HEAR and discern Great vs. Good vs. Bad game music and foley live (<50ms/track).

Safety: CPU-only (numpy + ffmpeg). Never touches GPU 1 (cere-t4) or frozen baselines.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = "cereworld.music_foley_taste_head.v1"

DEFAULT_NAS_DIR = Path("/mnt/nas/AI-Dev/cereworld_aaa_taste_library")
DEFAULT_MODEL_PATH = Path("/var/lib/axon-forge/models/cereworld_music_foley_taste_head.json")
DEFAULT_MEDIA_DIR = Path("/var/lib/axon-forge/media")

WORLD_BGM_FILES: dict[str, str] = {
    "aethergate_frontier": "bgm_sanctum.ogg",
    "neon_harbor": "bgm_neon_noir.ogg",
    "zen_sanctuary": "bgm_zen_dusk.ogg",
    "sunset_speedway": "bgm_speedway.ogg",
    "sunken_catacombs": "bgm_catacombs.ogg",
    "taste_arena": "bgm_arena.ogg",
    "founders_campus": "bgm_founders_campus.ogg",
    "chat_sandbox": "bgm_friends_lounge.ogg",
}

WORLD_FOLEY_FILES: dict[str, tuple[str, ...]] = {
    "aethergate_frontier": ("sfx_footstep_stone.ogg", "sfx_sword_slash.ogg", "sfx_chest_open.ogg"),
    "neon_harbor": ("sfx_rain_ambience.ogg", "sfx_parry_clang.ogg", "sfx_dodge_roll.ogg"),
    "zen_sanctuary": ("sfx_wind_chime.ogg", "sfx_footstep_water.ogg", "sfx_footstep_grass.ogg"),
    "sunset_speedway": ("sfx_car_rev.ogg", "sfx_tire_screech.ogg", "sfx_level_up.ogg"),
    "sunken_catacombs": ("sfx_footstep_stone.ogg", "sfx_door_creak.ogg", "sfx_spell_cast.ogg"),
    "taste_arena": ("sfx_wok_sizzle.ogg", "sfx_parry_clang.ogg", "sfx_coin_collect.ogg"),
    "founders_campus": ("sfx_footstep_stone.ogg", "sfx_footstep_wood.ogg", "sfx_door_creak.ogg"),
    "chat_sandbox": ("sfx_wind_chime.ogg", "sfx_footstep_grass.ogg", "sfx_coin_collect.ogg"),
}

FEATURE_NAMES: tuple[str, ...] = (
    "rms_dbfs",
    "peak_dbfs",
    "clip_ratio",
    "dc_offset",
    "silence_ratio",
    "energy_dynamics_db",
    "spectral_centroid_hz",
    "spectral_bandwidth_hz",
    "spectral_flatness",
    "spectral_flux_mean",
    "spectral_flux_std",
    "low_band_ratio",
    "mid_band_ratio",
    "high_band_ratio",
)

TIER_TARGETS: dict[str, float] = {
    "great": 9.3,
    "good": 7.5,
    "bad": 2.0,
}

AUDIO_EXTS: tuple[str, ...] = (".wav", ".ogg", ".mp3", ".flac", ".m4a")
SR = 16000


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _decode_pcm_16k(path: Path, max_seconds: int = 15) -> np.ndarray:
    """Decode WAV (fast stdlib or ffmpeg) / OGG / MP3 into 16kHz mono float32 PCM."""
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as wf:
                sr = wf.getframerate()
                n_ch = wf.getnchannels()
                sw = wf.getsampwidth()
                max_frames = min(wf.getnframes(), int(sr * max_seconds))
                raw = wf.readframes(max_frames)
            if sw == 2 and len(raw) >= 2:
                arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                if n_ch > 1:
                    arr = arr.reshape(-1, n_ch).mean(axis=1)
                if sr != SR and arr.size > 8:
                    new_len = max(1, int(round(arr.size * SR / sr)))
                    x_old = np.linspace(0.0, 1.0, arr.size, dtype=np.float32)
                    x_new = np.linspace(0.0, 1.0, new_len, dtype=np.float32)
                    arr = np.interp(x_new, x_old, arr).astype(np.float32)
                return arr
        except Exception:
            pass

    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-i", str(path), "-t", str(max_seconds),
        "-ar", str(SR), "-ac", "1", "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=25, check=False)
        if proc.returncode == 0 and proc.stdout:
            return np.frombuffer(proc.stdout, dtype=np.float32).copy()
    except Exception:
        pass
    return np.zeros(0, dtype=np.float32)


def extract_audio_features(path: Path, max_seconds: int = 15) -> dict[str, float]:
    """Extract 14 interpretable DSP/psychoacoustic features from an audio file."""
    pcm = _decode_pcm_16k(Path(path), max_seconds=max_seconds)
    eps = 1e-10
    if pcm.size < 256:
        return {k: 0.0 for k in FEATURE_NAMES} | {"rms_dbfs": -96.0, "peak_dbfs": -96.0, "silence_ratio": 1.0}

    rms = float(np.sqrt(np.mean(pcm * pcm)))
    rms_dbfs = float(20.0 * math.log10(rms + eps))
    peak = float(np.max(np.abs(pcm)))
    peak_dbfs = float(20.0 * math.log10(peak + eps))
    clip_ratio = float(np.mean(np.abs(pcm) >= 0.985))
    dc_offset = float(abs(np.mean(pcm)))

    frame_len = 512
    n_frames = pcm.size // frame_len
    frames = pcm[: n_frames * frame_len].reshape(n_frames, frame_len)
    f_rms = np.sqrt(np.mean(frames * frames, axis=1))
    f_db = 20.0 * np.log10(f_rms + eps)
    silence_ratio = float(np.mean(f_db < -42.0))
    if f_db.size >= 8:
        energy_dynamics_db = float(np.percentile(f_db, 90) - np.percentile(f_db, 10))
    else:
        energy_dynamics_db = 0.0

    # STFT spectral features
    n_fft = 1024
    hop = 512
    win = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / SR)
    n_stft = min(220, max(1, (pcm.size - n_fft) // hop + 1))

    centroids: list[float] = []
    bws: list[float] = []
    flats: list[float] = []
    fluxes: list[float] = []
    low_r: list[float] = []
    mid_r: list[float] = []
    high_r: list[float] = []
    prev_mag: np.ndarray | None = None

    low_mask = freqs < 250.0
    mid_mask = (freqs >= 250.0) & (freqs < 3000.0)
    high_mask = freqs >= 3000.0

    for i in range(n_stft):
        seg = pcm[i * hop : i * hop + n_fft]
        if seg.size < n_fft:
            break
        mag = np.abs(np.fft.rfft(seg * win)) + eps
        pwr = mag * mag
        pwr_sum = float(np.sum(pwr)) + eps
        mag_sum = float(np.sum(mag)) + eps

        c = float(np.sum(freqs * mag) / mag_sum)
        bw = float(np.sqrt(np.sum(((freqs - c) ** 2) * mag) / mag_sum))
        geo = float(np.exp(np.mean(np.log(pwr + eps))))
        arith = float(np.mean(pwr)) + eps
        flat = float(geo / arith)

        centroids.append(c)
        bws.append(bw)
        flats.append(flat)
        low_r.append(float(np.sum(pwr[low_mask]) / pwr_sum))
        mid_r.append(float(np.sum(pwr[mid_mask]) / pwr_sum))
        high_r.append(float(np.sum(pwr[high_mask]) / pwr_sum))

        norm_mag = mag / (float(np.linalg.norm(mag)) + eps)
        if prev_mag is not None:
            diff = np.maximum(0.0, norm_mag - prev_mag)
            fluxes.append(float(np.sqrt(np.mean(diff * diff))))
        prev_mag = norm_mag

    return {
        "rms_dbfs": round(rms_dbfs, 3),
        "peak_dbfs": round(peak_dbfs, 3),
        "clip_ratio": round(clip_ratio, 5),
        "dc_offset": round(dc_offset, 5),
        "silence_ratio": round(silence_ratio, 4),
        "energy_dynamics_db": round(min(60.0, energy_dynamics_db), 3),
        "spectral_centroid_hz": round(float(np.mean(centroids)) if centroids else 0.0, 2),
        "spectral_bandwidth_hz": round(float(np.mean(bws)) if bws else 0.0, 2),
        "spectral_flatness": round(float(np.mean(flats)) if flats else 0.0, 5),
        "spectral_flux_mean": round(float(np.mean(fluxes)) if fluxes else 0.0, 5),
        "spectral_flux_std": round(float(np.std(fluxes)) if fluxes else 0.0, 5),
        "low_band_ratio": round(float(np.mean(low_r)) if low_r else 0.0, 4),
        "mid_band_ratio": round(float(np.mean(mid_r)) if mid_r else 0.0, 4),
        "high_band_ratio": round(float(np.mean(high_r)) if high_r else 0.0, 4),
    }


MODEL_FEATURE_NAMES: tuple[str, ...] = (
    "energy_dynamics_db",
    "spectral_centroid_hz",
    "spectral_bandwidth_hz",
    "spectral_flux_mean",
    "spectral_flux_std",
    "high_band_ratio",
)


def _vec(feats: dict[str, float]) -> np.ndarray:
    return np.array([float(feats.get(k, 0.0)) for k in MODEL_FEATURE_NAMES], dtype=np.float64)


def _defect_penalty(feats: dict[str, float], domain: str) -> float:
    """Universal psychoacoustic penalty for broken/degraded audio physics."""
    pen = 0.0
    if feats["clip_ratio"] >= 0.01:
        pen += 5.5
    if feats["dc_offset"] >= 0.05:
        pen += 4.5
    if feats["rms_dbfs"] < -45.0:
        pen += 6.5
    if domain == "music_ost":
        if feats["silence_ratio"] >= 0.35:
            pen += 4.5
        if feats["energy_dynamics_db"] < 1.5:
            pen += 4.0
        if feats["energy_dynamics_db"] < 2.8 and feats["spectral_flux_mean"] > 0.0045:
            pen += 4.5
        if 0.0 < feats["spectral_centroid_hz"] < 260.0:
            pen += 4.0
    else:
        if feats["silence_ratio"] >= 0.92:
            pen += 5.5
        if feats["spectral_centroid_hz"] > 3200.0 and feats["low_band_ratio"] < 0.05:
            pen += 4.0
        if feats["spectral_flux_mean"] < 0.015 and feats["silence_ratio"] < 0.25:
            pen += 4.2
    if feats["spectral_flatness"] > 0.32:
        pen += 5.0
    return pen


def _fit_ridge(X: np.ndarray, y: np.ndarray, lam: float = 4.0) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    Xs = (X - mean) / std
    n, d = Xs.shape
    Xa = np.hstack([Xs, np.ones((n, 1), dtype=np.float64)])
    reg = lam * np.eye(d + 1, dtype=np.float64)
    reg[-1, -1] = 0.0  # do not regularize bias
    theta = np.linalg.solve(Xa.T @ Xa + reg, Xa.T @ y)
    return theta[:-1], float(theta[-1]), mean, std


def _predict_hybrid(feats: dict[str, float], domain: str, w: np.ndarray, b: float, mean: np.ndarray, std: np.ndarray) -> float:
    xs = (_vec(feats) - mean) / np.maximum(std, 1e-6)
    base = float(xs @ w + b)
    return float(np.clip(base - _defect_penalty(feats, domain), 0.5, 9.8))


def _train_domain(domain_dir: Path, domain_name: str, lam: float = 2.0) -> dict[str, Any]:
    rows: list[tuple[str, str, dict[str, float], float]] = []
    for tier, target in TIER_TARGETS.items():
        tdir = domain_dir / tier
        if not tdir.is_dir():
            continue
        for fp in sorted(tdir.iterdir()):
            if fp.is_file() and fp.suffix.lower() in AUDIO_EXTS:
                feats = extract_audio_features(fp)
                rows.append((tier, fp.name, feats, target))

    if len(rows) < 6:
        return {"ok": False, "domain": domain_name, "error": f"Insufficient audio samples ({len(rows)})"}

    tiers = [r[0] for r in rows]

    def _fit_subset(idxs: list[int]) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
        clean_idxs = [k for k in idxs if tiers[k] != "bad"]
        use_idxs = clean_idxs if len(clean_idxs) >= 3 else idxs
        Xc = np.vstack([_vec(rows[k][2]) for k in use_idxs])
        yc = np.array([rows[k][3] for k in use_idxs], dtype=np.float64)
        return _fit_ridge(Xc, yc, lam=lam)

    all_idxs = list(range(len(rows)))
    w, b, mean, std = _fit_subset(all_idxs)

    # Leave-one-out CV predictions for honest out-of-sample pairwise separation!
    loo_preds = np.zeros(len(rows), dtype=np.float64)
    for i in range(len(rows)):
        sub = [k for k in all_idxs if k != i]
        wi, bi, mi, si = _fit_subset(sub)
        loo_preds[i] = _predict_hybrid(rows[i][2], domain_name, wi, bi, mi, si)

    # Evaluate pairwise ranking on LOO predictions: great > good, good > bad, great > bad
    rank_val = {"great": 2, "good": 1, "bad": 0}
    total_pairs = 0
    correct_pairs = 0
    gb_total = 0
    gb_ok = 0
    for i in range(len(rows)):
        for j in range(len(rows)):
            if rank_val[tiers[i]] > rank_val[tiers[j]]:
                total_pairs += 1
                if loo_preds[i] > loo_preds[j]:
                    correct_pairs += 1
                if tiers[i] == "great" and tiers[j] == "bad":
                    gb_total += 1
                    if loo_preds[i] > loo_preds[j]:
                        gb_ok += 1

    pairwise_acc = correct_pairs / max(1, total_pairs)
    gb_acc = gb_ok / max(1, gb_total)
    tier_means = {
        t: round(float(np.mean([loo_preds[k] for k in range(len(rows)) if tiers[k] == t])), 2)
        for t in ("great", "good", "bad")
        if any(tiers[k] == t for k in range(len(rows)))
    }

    return {
        "ok": True,
        "domain": domain_name,
        "n_samples": len(rows),
        "feature_names": list(MODEL_FEATURE_NAMES),
        "weights": [round(float(v), 6) for v in w],
        "bias": round(float(b), 6),
        "scaler_mean": [round(float(v), 6) for v in mean],
        "scaler_std": [round(float(v), 6) for v in std],
        "loo_pairwise_acc": round(pairwise_acc, 4),
        "loo_great_vs_bad_acc": round(gb_acc, 4),
        "loo_tier_means": tier_means,
    }


def train_taste_head(
    nas_dir: Path = DEFAULT_NAS_DIR,
    out_model: Path = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    music_head = _train_domain(nas_dir / "music_ost", "music_ost")
    foley_head = _train_domain(nas_dir / "foley_sfx", "foley_sfx")

    payload = {
        "ok": bool(music_head.get("ok") and foley_head.get("ok")),
        "schema": SCHEMA,
        "ts_utc": _utc_now(),
        "nas_dir": str(nas_dir),
        "domains": {
            "music_ost": music_head,
            "foley_sfx": foley_head,
        },
    }
    out_model.parent.mkdir(parents=True, exist_ok=True)
    out_model.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


_MODEL_CACHE: dict[str, dict[str, Any]] = {}


def _load_model(model_path: Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    key = str(model_path)
    if key not in _MODEL_CACHE and model_path.is_file():
        _MODEL_CACHE[key] = json.loads(model_path.read_text(encoding="utf-8"))
    return _MODEL_CACHE.get(key, {})


def _diagnose_audio_defects(feats: dict[str, float], domain: str) -> list[str]:
    defects: list[str] = []
    if feats["clip_ratio"] >= 0.01:
        defects.append(f"digital_clipping_detected ({feats['clip_ratio']*100:.1f}% samples clipped)")
    if feats["dc_offset"] >= 0.08:
        defects.append(f"dc_offset_thump ({feats['dc_offset']:.3f})")
    if feats["silence_ratio"] >= 0.45 and domain == "music_ost":
        defects.append(f"dead_air_silence_gaps ({feats['silence_ratio']*100:.0f}% silent frames)")
    if feats["rms_dbfs"] < -45.0:
        defects.append(f"near_silent_track (rms={feats['rms_dbfs']:.1f} dBFS)")
    if domain == "music_ost" and feats["energy_dynamics_db"] < 1.8:
        defects.append(f"flat_monotone_dynamics ({feats['energy_dynamics_db']:.1f} dB range)")
    if feats["spectral_flatness"] > 0.35:
        defects.append(f"broadband_static_hiss (flatness={feats['spectral_flatness']:.2f})")
    if domain == "music_ost" and 0.0 < feats["spectral_centroid_hz"] < 260.0:
        defects.append(f"muffled_low_mix (centroid={feats['spectral_centroid_hz']:.0f} Hz)")
    return defects


def score_audio_file(
    path: Path,
    domain: str = "music_ost",
    model_path: Path = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    fp = Path(path)
    if not fp.is_file():
        return {"ok": False, "error": f"missing_file:{fp}", "score_0_10": 0.0, "tier": "bad", "defects": ["missing_audio_file"]}

    feats = extract_audio_features(fp)
    defects = _diagnose_audio_defects(feats, domain)
    model = _load_model(model_path)
    dom = (model.get("domains") or {}).get(domain) or {}
    if dom.get("ok"):
        w = np.array(dom["weights"], dtype=np.float64)
        b = float(dom["bias"])
        mean = np.array(dom["scaler_mean"], dtype=np.float64)
        std = np.array(dom["scaler_std"], dtype=np.float64)
        raw_score = _predict_hybrid(feats, domain, w, b, mean, std)
    else:
        raw_score = max(0.5, 7.6 - _defect_penalty(feats, domain))

    # Hard psychoacoustic guardrails: broken tracks cannot score as Great
    score = raw_score
    if defects:
        score = min(score, max(1.2, 6.2 - 1.0 * len(defects)))
    score = round(max(0.5, min(9.8, score)), 2)
    tier = "great" if score >= 8.4 else ("good" if score >= 6.2 else "bad")

    if tier == "great":
        note = f"Rich {domain} craft (dynamics={feats['energy_dynamics_db']:.1f}dB, centroid={feats['spectral_centroid_hz']:.0f}Hz, zero clipping)."
    elif tier == "good":
        note = f"Clean functional {domain} (rms={feats['rms_dbfs']:.1f}dBFS, dynamics={feats['energy_dynamics_db']:.1f}dB); room for richer harmonic/spatial depth."
    else:
        note = f"Poor {domain} quality: {', '.join(defects) if defects else 'flat/degraded spectrum'}."

    return {
        "ok": True,
        "file": fp.name,
        "domain": domain,
        "score_0_10": score,
        "tier": tier,
        "defects": defects,
        "critic_note": note,
        "features": feats,
    }


def score_world_audio(world_id: str, media_dir: Path = DEFAULT_MEDIA_DIR, model_path: Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    bgm_name = WORLD_BGM_FILES.get(world_id, "bgm_sanctum.ogg")
    bgm_res = score_audio_file(media_dir / bgm_name, domain="music_ost", model_path=model_path)

    # Prefer world-specific biome foley; fall back to first 3 available sfx files.
    foley_names = WORLD_FOLEY_FILES.get(world_id, ())
    sfx_candidates = [media_dir / name for name in foley_names if (media_dir / name).is_file()]
    if not sfx_candidates:
        sfx_candidates = sorted(media_dir.glob("sfx_*.ogg"))[:3]

    sfx_scores = [score_audio_file(p, domain="foley_sfx", model_path=model_path) for p in sfx_candidates]
    mean_sfx = round(float(np.mean([s["score_0_10"] for s in sfx_scores if s.get("ok")])), 2) if sfx_scores else 0.0
    return {
        "ok": bool(bgm_res.get("ok")),
        "world_id": world_id,
        "bgm": bgm_res,
        "foley_mean_0_10": mean_sfx,
        "foley_samples": sfx_scores,
    }


def run_self_test() -> dict[str, Any]:
    this_dir = str(Path(__file__).resolve().parent)
    if this_dir not in sys.path:
        sys.path.insert(0, this_dir)
    from cereworld_nas_8modality_taste_builder import build_all_8_modalities

    checks: dict[str, bool] = {}
    with tempfile.TemporaryDirectory(prefix="music_foley_head_test_") as td:
        root = Path(td)
        nas = root / "nas"
        model_p = root / "head.json"
        build_all_8_modalities(nas_dir=nas, hermetic=True)
        res = train_taste_head(nas_dir=nas, out_model=model_p)
        m = res["domains"]["music_ost"]
        f = res["domains"]["foley_sfx"]

        checks["music_trained_ok"] = bool(m.get("ok"))
        checks["foley_trained_ok"] = bool(f.get("ok"))
        checks["music_pairwise_ge_85"] = float(m.get("loo_pairwise_acc", 0.0)) >= 0.85
        checks["foley_pairwise_ge_85"] = float(f.get("loo_pairwise_acc", 0.0)) >= 0.85
        checks["music_great_gt_good_gt_bad"] = (
            m["loo_tier_means"]["great"] > m["loo_tier_means"]["good"] > m["loo_tier_means"]["bad"]
        )
        checks["foley_great_gt_good_gt_bad"] = (
            f["loo_tier_means"]["great"] > f["loo_tier_means"]["good"] > f["loo_tier_means"]["bad"]
        )

        # Inference sanity check: bad clipped buzz scores < 5.0 while great motif scores >= 8.0
        bad_sc = score_audio_file(nas / "music_ost/bad/hard_clipped_buzz.wav", "music_ost", model_p)
        great_sc = score_audio_file(nas / "music_ost/great/aaa_orchestral_motif.wav", "music_ost", model_p)
        checks["infer_separates_great_vs_bad"] = great_sc["score_0_10"] >= 8.0 and bad_sc["score_0_10"] < 5.0

    wrong = sum(1 for v in checks.values() if not v)
    return {
        "schema": SCHEMA,
        "self_test_pass": wrong == 0,
        "WrongAcc": wrong,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Music & Foley Taste Head")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--nas-dir", type=Path, default=DEFAULT_NAS_DIR)
    ap.add_argument("--out-model", type=Path, default=DEFAULT_MODEL_PATH)
    args = ap.parse_args()

    if args.self_test:
        out = run_self_test()
        print(json.dumps(out, indent=2))
        return 0 if out["self_test_pass"] else 1

    trained = train_taste_head(nas_dir=args.nas_dir, out_model=args.out_model)
    world_evals = {
        wid: {
            "bgm_score": r["bgm"]["score_0_10"],
            "bgm_tier": r["bgm"]["tier"],
            "foley_score": r["foley_mean_0_10"],
            "bgm_note": r["bgm"]["critic_note"],
        }
        for wid in WORLD_BGM_FILES
        for r in [score_world_audio(wid, model_path=args.out_model)]
    }
    print(json.dumps({
        "ok": trained["ok"],
        "model_path": str(args.out_model),
        "music_ost": {k: trained["domains"]["music_ost"][k] for k in ("n_samples", "loo_pairwise_acc", "loo_great_vs_bad_acc", "loo_tier_means")},
        "foley_sfx": {k: trained["domains"]["foley_sfx"][k] for k in ("n_samples", "loo_pairwise_acc", "loo_great_vs_bad_acc", "loo_tier_means")},
        "world_bgm_scores": world_evals,
    }, indent=2))
    return 0 if trained["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
