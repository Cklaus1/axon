#!/usr/bin/env python3
"""Mel (Melete) LivePortrait 4-Fix Realism Engine (GPU 0 / CPU Only).

Implements all 4 of Mel's self-critique visual realism recommendations:
  1. Organic Poisson Blink Cadence (`generate_poisson_blink_curve`):
     Exponential/Poisson inter-blink intervals clamped to [0.8, 6.5]s with
     natural rapid double-blink clusters and asymmetric eyelid timing
     (fast 60 ms ballistic close, 25 ms dwell, slower 135 ms organic reopen).
  2. Richer Open-Vowel Lip Sync + Coarticulation (`compute_vowel_coarticulated_lip_curve`):
     Broadband speech RMS combined with 250-1200 Hz vowel formant band FFT
     energy (+30% open-vowel boost on /ae/, /a/, /ou/) smoothed with a
     +/- 40 ms Gaussian coarticulation kernel.
  3. Natural Asymmetric Laughter (`build_natural_asymmetric_laugh_curves`):
     Smooth rhythmic chuckle mouth opening strictly bounded <= 0.72 (replacing
     exaggerated 0.95 cartoonish opening), joyful eye-crinkle squint, natural
     head bounce, and explicit left/right asymmetry in [0.85, 1.15].
  4. Balanced Key + Chin Fill Lighting (`balance_face_key_and_chin_fill`):
     Feathered horizontal key-fill gradient equalizing left-vs-right cheek
     shadow asymmetry + soft lower-chin fill reducing harsh emerald chest-core
     green cast on the chin.

HARD SAFETY: GPU 0 / CPU ONLY. Unconditionally refuses GPU-1 tokens and frozen
baseline paths.

CLI:
  python3 cereworld_mel_liveportrait_engine.py --self-test
  CUDA_VISIBLE_DEVICES=0 /opt/cere-layerb-venv/bin/python cereworld_mel_liveportrait_engine.py --render-all
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

SCHEMA = "axon.omniworld.cereworld_mel_liveportrait_engine/1"

FORBIDDEN_GPU1_TOKENS: Tuple[str, ...] = (
    "cere-t4",
    "cuda:1",
    ":18307",
    ":18308",
    "prod-t4",
    "gpu1",
    "gpu-1",
    "cuda1",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
})


class MelLivePortraitSafetyError(ValueError):
    """Raised on GPU-1 / prod-t4 / frozen-baseline or invalid parameter violations."""


def assert_safe_device_and_path(target: Any) -> str:
    """Refuse GPU-1 devices/paths and frozen baseline filenames."""
    s = str(target)
    low = s.lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise MelLivePortraitSafetyError(
                f"Refusing GPU-1 target {s!r} (matched forbidden token {tok!r})"
            )
    if Path(s).name in FROZEN_BASELINES:
        raise MelLivePortraitSafetyError(f"Refusing frozen baseline path {s!r}")
    return s


# ---------------------------------------------------------------------------
# 1. Organic Poisson Blink Cadence (Asymmetric Close/Open + Clusters)
# ---------------------------------------------------------------------------

def _asymmetric_blink_shape(
    dt: float,
    close_s: float = 0.060,
    dwell_s: float = 0.025,
    open_s: float = 0.135,
) -> float:
    """Evaluate single organic blink centered on peak [0, dwell_s] at dt=0.

    dt < 0 is closing phase (fast 60 ms cubic ease-in);
    0 <= dt <= dwell_s is full closure (1.0);
    dt > dwell_s is reopening phase (slower 135 ms ease-out).
    """
    if dt < -close_s or dt > dwell_s + open_s:
        return 0.0
    if dt < 0.0:
        u = (dt + close_s) / close_s  # 0 -> 1
        return float(u * u * (3.0 - 2.0 * u) * u)  # fast ballistic snap shut
    if dt <= dwell_s:
        return 1.0
    u = 1.0 - (dt - dwell_s) / open_s  # 1 -> 0
    return float(math.sin(0.5 * math.pi * max(0.0, u)) ** 1.4)


def generate_poisson_blink_curve(
    n_frames: int,
    fps: float = 24.0,
    seed: int = 42,
    cluster_prob: float = 0.28,
) -> Tuple[np.ndarray, List[float]]:
    """Generate Poisson-distributed blink times with occasional double-blink clusters."""
    if n_frames <= 0 or fps <= 0.0:
        raise MelLivePortraitSafetyError("n_frames and fps must be positive")
    dur_s = n_frames / float(fps)
    rng = np.random.default_rng(int(seed))

    peaks: List[float] = []
    # Initial offset so clip doesn't blink at frame 0
    t_cur = float(np.clip(rng.exponential(1.4), 0.75, min(2.2, max(0.8, dur_s * 0.45))))
    while t_cur < dur_s - 0.28:
        peaks.append(round(t_cur, 4))
        # Natural double-blink cluster (~28% chance, 0.24-0.34s flutter)
        if rng.random() < cluster_prob and t_cur + 0.36 < dur_s - 0.22:
            t_cluster = t_cur + float(rng.uniform(0.24, 0.34))
            peaks.append(round(t_cluster, 4))
            t_cur = t_cluster
        ibi = float(np.clip(rng.exponential(2.6), 0.80, 6.50))
        t_cur += ibi

    # Guarantee realistic coverage on short clips (>= 3.0s -> >= 1 blink; >= 4.0s -> cluster present)
    if dur_s >= 3.0 and len(peaks) == 0:
        peaks.append(round(dur_s * 0.35, 4))
    if dur_s >= 4.0:
        has_cluster = any((peaks[i + 1] - peaks[i]) < 0.45 for i in range(len(peaks) - 1))
        if not has_cluster:
            base_t = peaks[0] if peaks else round(dur_s * 0.28, 4)
            if not peaks:
                peaks.append(base_t)
            c2 = round(min(dur_s - 0.30, base_t + 0.28), 4)
            if c2 - base_t >= 0.20:
                peaks.append(c2)
            peaks.sort()

    curve = np.zeros(n_frames, dtype=np.float32)
    for i in range(n_frames):
        t = i / float(fps)
        val = 0.0
        for pk in peaks:
            v = _asymmetric_blink_shape(t - pk)
            if v > val:
                val = v
        curve[i] = min(1.0, val)
    return curve, peaks


# ---------------------------------------------------------------------------
# 2. Richer Open-Vowel Lip Sync + +/- 40 ms Coarticulation Smoothing
# ---------------------------------------------------------------------------

def compute_vowel_coarticulated_lip_curve(
    wav_path: Path,
    fps: float = 24.0,
    vowel_boost: float = 1.30,
    coartic_ms: float = 40.0,
) -> Tuple[np.ndarray, int]:
    """Extract vowel-boosted, +/-40 ms coarticulated mouth opening curve from PCM WAV."""
    assert_safe_device_and_path(wav_path)
    p = Path(wav_path)
    if not p.exists():
        raise MelLivePortraitSafetyError(f"WAV file not found: {p}")
    if fps <= 0.0 or vowel_boost < 1.0 or coartic_ms < 0.0:
        raise MelLivePortraitSafetyError("Invalid fps, vowel_boost, or coartic_ms")

    with wave.open(str(p), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        nf = wf.getnframes()
        raw = wf.readframes(nf)

    if sw != 2:
        raise MelLivePortraitSafetyError(f"Expected 16-bit PCM WAV (sampwidth=2), got {sw}")
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)

    dur_s = nf / float(sr)
    n_frames = max(1, int(round(dur_s * fps)))
    spf = max(16, int(round(sr / fps)))
    hann = np.hanning(spf).astype(np.float32)
    freqs = np.fft.rfftfreq(spf, d=1.0 / float(sr))
    vowel_mask = (freqs >= 250.0) & (freqs <= 1200.0)
    fric_mask = freqs >= 3000.0

    raw_score = np.zeros(n_frames, dtype=np.float32)
    for i in range(n_frames):
        seg = pcm[i * spf : (i + 1) * spf]
        if seg.size < spf:
            seg = np.pad(seg, (0, spf - seg.size))
        rms = float(np.sqrt(np.mean(seg * seg)))
        if rms < 0.008:
            raw_score[i] = 0.0
            continue
        spec = np.abs(np.fft.rfft(seg * hann))
        total_e = float(np.sum(spec * spec)) + 1e-9
        vowel_ratio = float(np.sum(spec[vowel_mask] ** 2)) / total_e
        fric_ratio = float(np.sum(spec[fric_mask] ** 2)) / total_e
        # Open vowels (/ae/, /a/, /ou/) carry dominant 250-1200 Hz formant energy -> boost by +30%
        # High-frequency fricatives (/s/, /f/) stay tighter -> attenuate slightly
        formant_gain = (1.0 + (vowel_boost - 1.0) * min(1.0, vowel_ratio * 1.45)) * (
            1.0 - 0.40 * min(1.0, fric_ratio * 1.35)
        )
        raw_score[i] = rms * max(0.25, formant_gain)

    p95 = float(np.percentile(raw_score, 95)) + 1e-6
    norm = np.clip((raw_score - 0.008) / (p95 * 0.82), 0.0, 1.0)

    # +/- coartic_ms Gaussian coarticulation smoothing across adjacent frames
    sigma_frames = max(0.35, (coartic_ms / 1000.0) * fps * 0.65)
    radius = max(1, int(math.ceil((coartic_ms / 1000.0) * fps)))
    kx = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (kx / sigma_frames) ** 2)
    kernel /= float(np.sum(kernel))
    smoothed = np.convolve(norm, kernel, mode="same")
    return np.clip(smoothed.astype(np.float32), 0.0, 1.0), n_frames


# ---------------------------------------------------------------------------
# 3. Natural Asymmetric Laughter Curves (Bounded <= 0.72, Eye Crinkle, Asym)
# ---------------------------------------------------------------------------

def build_natural_asymmetric_laugh_curves(
    n_frames: int,
    fps: float = 24.0,
    max_mouth_open: float = 0.72,
    asym_ratio: float = 0.90,
) -> Dict[str, np.ndarray]:
    """Generate warm, non-cartoonish asymmetric laughter modulation curves."""
    if n_frames <= 0 or fps <= 0.0:
        raise MelLivePortraitSafetyError("n_frames and fps must be positive")
    if not (0.20 <= max_mouth_open <= 0.75):
        raise MelLivePortraitSafetyError("max_mouth_open must be in [0.20, 0.75] to prevent cartoonish distortion")
    if not (0.85 <= asym_ratio <= 1.15):
        raise MelLivePortraitSafetyError("asym_ratio must be in [0.85, 1.15]")

    t = np.arange(n_frames, dtype=np.float32) / float(fps)
    dur = max(1e-3, n_frames / float(fps))

    # Smooth rise-and-settle envelope (smile -> joyful chuckle bursts -> warm lingering smile)
    env = np.sin(np.clip(t / dur, 0.0, 1.0) * math.pi) ** 0.75
    chuckle = 0.55 + 0.45 * np.sin(2.0 * math.pi * 4.2 * t - 0.5)
    mouth_open = np.clip(env * chuckle * max_mouth_open, 0.0, max_mouth_open).astype(np.float32)

    # Joyful Duchenne eye crinkle (squint 0.32..0.52 during laugh peaks)
    eye_crinkle = np.clip(0.12 + 0.42 * env * (0.7 + 0.3 * chuckle), 0.0, 0.56).astype(np.float32)

    # Gentle joyful head tilt & rhythmic chuckle bounce (zero violent shoulder jumps)
    head_pitch = (-3.2 * env + 1.8 * env * np.sin(2.0 * math.pi * 4.2 * t)).astype(np.float32)
    head_yaw = (3.4 * np.sin(2.0 * math.pi * 0.55 * t + 0.3) * env).astype(np.float32)
    head_roll = (2.8 * np.sin(2.0 * math.pi * 0.45 * t) * env).astype(np.float32)

    # Subtle natural left/right cheek & lip asymmetry oscillating smoothly around asym_ratio
    lr_ratio = np.clip(
        asym_ratio + 0.04 * np.sin(2.0 * math.pi * 1.1 * t),
        0.85,
        1.15,
    ).astype(np.float32)

    return {
        "mouth_open": mouth_open,
        "eye_crinkle": eye_crinkle,
        "head_pitch": head_pitch,
        "head_yaw": head_yaw,
        "head_roll": head_roll,
        "left_right_ratio": lr_ratio,
    }


# ---------------------------------------------------------------------------
# 4. Balanced Key + Chin Fill Lighting (Cheek Equalization + Emerald De-Green)
# ---------------------------------------------------------------------------

def balance_face_key_and_chin_fill(
    img_rgb: np.ndarray,
    face_bbox: Optional[Tuple[int, int, int, int]] = None,
    fill_strength: float = 0.15,
    chin_degreen: float = 0.35,
) -> np.ndarray:
    """Equalize left/right cheek shadow asymmetry and soften emerald glow on chin."""
    arr = np.asarray(img_rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise MelLivePortraitSafetyError(f"Expected HxWx3 RGB array, got shape {arr.shape}")
    H, W, _ = arr.shape
    out = arr.astype(np.float32)

    if face_bbox is None:
        x0, y0, x1, y1 = int(W * 0.34), int(H * 0.06), int(W * 0.66), int(H * 0.54)
    else:
        x0, y0, x1, y1 = face_bbox
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    x1, y1 = min(W, int(x1)), min(H, int(y1))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return arr.astype(np.uint8)

    roi = out[y0:y1, x0:x1]
    rh, rw, _ = roi.shape
    mid_x = rw // 2
    cheek_y0, cheek_y1 = int(rh * 0.25), int(rh * 0.72)

    lum = 0.299 * roi[:, :, 0] + 0.587 * roi[:, :, 1] + 0.114 * roi[:, :, 2]
    left_lum = float(np.mean(lum[cheek_y0:cheek_y1, :mid_x]))
    right_lum = float(np.mean(lum[cheek_y0:cheek_y1, mid_x:]))

    # Soft radial elliptical mask generous across both cheeks, feathered at perimeter
    yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)
    ny = (yy - rh * 0.48) / max(1.0, rh * 0.56)
    nx = (xx - rw * 0.50) / max(1.0, rw * 0.62)
    face_mask = np.clip(1.0 - (nx * nx + ny * ny), 0.0, 1.0) ** 0.75

    # 1) Equalize darker cheek via smooth horizontal fill ramp
    diff = right_lum - left_lum
    if abs(diff) > 1.0:
        # Positive diff -> left cheek darker -> lift left side gently; negative -> lift right side
        if diff > 0:
            side_ramp = np.clip(1.0 - (xx / max(1.0, rw * 0.72)), 0.0, 1.0)
        else:
            side_ramp = np.clip((xx - rw * 0.28) / max(1.0, rw * 0.72), 0.0, 1.0)
        lift = min(42.0, abs(diff) * 0.95 + fill_strength * 20.0)
        roi += (lift * side_ramp * face_mask)[:, :, None]

    # 2) Subtle bottom-up warm fill + emerald green-cast reduction on lower chin
    chin_y = np.clip((yy - rh * 0.58) / max(1.0, rh * 0.40), 0.0, 1.0)
    chin_x = np.clip(1.0 - ((xx - rw * 0.50) / max(1.0, rw * 0.42)) ** 2, 0.0, 1.0)
    chin_mask = (chin_y * chin_x) ** 1.1

    # Measure excess green over red/blue average on lower chin
    rb_avg = 0.5 * (roi[:, :, 0] + roi[:, :, 2])
    excess_g = np.maximum(0.0, roi[:, :, 1] - rb_avg)
    roi[:, :, 1] -= excess_g * chin_mask * float(np.clip(chin_degreen, 0.0, 0.85))
    # Gentle warm skin fill (+R, subtle +G, low +B) to soften chin shadow
    warm_fill = float(np.clip(fill_strength, 0.0, 0.5)) * 22.0
    roi[:, :, 0] += warm_fill * 1.15 * chin_mask
    roi[:, :, 1] += warm_fill * 0.55 * chin_mask
    roi[:, :, 2] += warm_fill * 0.30 * chin_mask

    out[y0:y1, x0:x1] = np.clip(roi, 0.0, 255.0)
    return out.astype(np.uint8)


# ---------------------------------------------------------------------------
# 5. Live GPU-0 LivePortrait 3-Clip Renderer (Listening / Talking / Laughing)
# ---------------------------------------------------------------------------

def render_mel_upgraded_clips(
    media_dir: Path = Path("/var/lib/axon-forge/media"),
    seed: int = 42,
) -> Dict[str, Any]:
    """Render all 3 upgraded Mel close-up videos on GPU 0 using LivePortrait."""
    assert_safe_device_and_path(media_dir)
    media = Path(media_dir)
    src_img_path = media / "melete_closeup_locked.png"
    wav_path = media / "melete_voice_af_heart.wav"
    if not wav_path.exists():
        wav_path = media / "melete_voice_greeting.wav"
    if not src_img_path.exists():
        raise MelLivePortraitSafetyError(f"Missing source portrait: {src_img_path}")

    import cv2
    from PIL import Image, ImageDraw

    if "/opt/cere-liveportrait" not in sys.path:
        sys.path.insert(0, "/opt/cere-liveportrait")
    from src.config.crop_config import CropConfig
    from src.config.inference_config import InferenceConfig
    from src.live_portrait_wrapper import LivePortraitWrapper
    from src.utils.camera import get_rotation_matrix
    from src.utils.crop import paste_back, prepare_paste_back
    from src.utils.cropper import Cropper
    from src.utils.retargeting_utils import calc_eye_close_ratio, calc_lip_close_ratio

    raw_rgb = np.array(Image.open(src_img_path).convert("RGB"))
    # Apply Fix #4 (Balanced Key + Chin Fill Lighting) cleanly to Mel's base portrait!
    img_rgb = balance_face_key_and_chin_fill(raw_rgb, fill_strength=0.16, chin_degreen=0.38)
    H, W = img_rgb.shape[:2]

    inf_cfg = InferenceConfig(flag_use_half_precision=True, device_id=0)
    crop_cfg = CropConfig()
    wrapper = LivePortraitWrapper(inference_cfg=inf_cfg)
    cropper = Cropper(crop_cfg=crop_cfg)
    crop_info = cropper.crop_source_image(img_rgb, crop_cfg)
    if crop_info is None:
        raise RuntimeError("LivePortrait face cropper failed on balanced portrait")

    img_crop_256 = crop_info["img_crop_256x256"]
    source_lmk = crop_info["lmk_crop"]
    M_c2o = crop_info["M_c2o"]
    I_s = wrapper.prepare_source(img_crop_256)
    x_s_info = wrapper.get_kp_info(I_s, flag_refine_info=True)
    x_c_s = x_s_info["kp"]
    f_s = wrapper.extract_feature_3d(I_s)
    x_s = wrapper.transform_keypoint(x_s_info)
    base_eye = float(np.mean(calc_eye_close_ratio(source_lmk[None])))
    base_lip = float(np.mean(calc_lip_close_ratio(source_lmk[None])))
    mask_ori = prepare_paste_back(inf_cfg.mask_crop, M_c2o, dsize=(W, H))

    fps = 24

    def _render(
        out_mp4: Path,
        n_frames: int,
        blink_curve: np.ndarray,
        lip_curve: np.ndarray,
        pitch_deg: np.ndarray,
        yaw_deg: np.ndarray,
        roll_deg: np.ndarray,
        *,
        eye_squint: Optional[np.ndarray] = None,
        asym_lr: Optional[np.ndarray] = None,
        lip_scale: float = 0.74,
        audio_wav: Optional[Path] = None,
    ) -> Tuple[List[np.ndarray], Dict[str, Any]]:
        t0 = time.perf_counter()
        raw_mp4 = out_mp4.with_name(out_mp4.stem + "_raw.mp4")
        writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (W, H))
        frames: List[np.ndarray] = []

        for i in range(n_frames):
            blk = float(blink_curve[i])
            sq = float(eye_squint[i]) if eye_squint is not None else 0.0
            eye_close_eff = min(0.97, max(blk * 0.96, sq))
            eye_target = max(0.0, base_eye * (1.0 - eye_close_eff))
            lip_ratio = max(0.0, base_lip + lip_scale * float(lip_curve[i]))

            R_new = get_rotation_matrix(
                x_s_info["pitch"] + float(pitch_deg[i]),
                x_s_info["yaw"] + float(yaw_deg[i]),
                x_s_info["roll"] + float(roll_deg[i]),
            )
            x_d = x_s_info["scale"] * (x_c_s @ R_new + x_s_info["exp"]) + x_s_info["t"]

            comb_eye = wrapper.calc_combined_eye_ratio(np.array([[eye_target]], dtype=np.float32), source_lmk)
            delta_eye = wrapper.retarget_eye(x_s, comb_eye)
            comb_lip = wrapper.calc_combined_lip_ratio(np.array([lip_ratio], dtype=np.float32), source_lmk)
            delta_lip = wrapper.retarget_lip(x_s, comb_lip)

            # Subtle natural left/right mouth/cheek asymmetry during laughter
            if asym_lr is not None:
                ratio = float(asym_lr[i])
                # Scale horizontal delta asymmetrically on keypoints with negative vs positive X
                x_sign = (x_s[:, :, 0] >= 0.0).float()
                asym_scale = (x_sign * ratio + (1.0 - x_sign) * (2.0 - ratio)).unsqueeze(-1)
                delta_lip = delta_lip * asym_scale

            x_d = wrapper.stitching(x_s, x_d + delta_eye + delta_lip)
            crop_out = wrapper.parse_output(wrapper.warp_decode(f_s, x_s, x_d)["out"])[0]
            full_rgb = paste_back(crop_out, M_c2o, img_rgb, mask_ori)
            frames.append(full_rgb)
            writer.write(cv2.cvtColor(full_rgb, cv2.COLOR_RGB2BGR))

        writer.release()
        cmd = ["ffmpeg", "-y", "-i", str(raw_mp4)]
        if audio_wav is not None and audio_wav.exists():
            cmd += [
                "-i", str(audio_wav), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(out_mp4),
            ]
        else:
            cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4)]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        raw_mp4.unlink(missing_ok=True)
        dt = time.perf_counter() - t0
        return frames, {
            "path": str(out_mp4),
            "frames": n_frames,
            "fps": fps,
            "render_s": round(dt, 2),
            "render_fps": round(n_frames / max(dt, 1e-6), 1),
            "bytes": int(out_mp4.stat().st_size),
        }

    # 1. LISTENING (4.5s = 108 frames): Poisson blinks + natural double-blink cluster + gentle nods
    n_listen = 108
    t_l = np.arange(n_listen, dtype=np.float32) / float(fps)
    blk_l, peaks_l = generate_poisson_blink_curve(n_listen, fps=fps, seed=seed, cluster_prob=0.55)
    listen_frames, listen_meta = _render(
        media / "melete_closeup_listening.mp4",
        n_listen,
        blk_l,
        np.zeros(n_listen, dtype=np.float32),
        pitch_deg=3.4 * np.sin(2.0 * math.pi * 0.48 * t_l) + 1.4 * blk_l,
        yaw_deg=2.4 * np.sin(2.0 * math.pi * 0.30 * t_l + 0.5),
        roll_deg=1.4 * np.sin(2.0 * math.pi * 0.36 * t_l + 1.1),
        lip_scale=0.0,
    )
    listen_meta["blink_peaks_s"] = peaks_l

    # 2. TALKING (full Kokoro af_heart WAV): +30% vowel formant boost + +/-40 ms coarticulation + Poisson blinks
    lip_t, n_talk = compute_vowel_coarticulated_lip_curve(wav_path, fps=fps, vowel_boost=1.30, coartic_ms=40.0)
    t_t = np.arange(n_talk, dtype=np.float32) / float(fps)
    blk_t, peaks_t = generate_poisson_blink_curve(n_talk, fps=fps, seed=seed + 7, cluster_prob=0.35)
    talk_frames, talk_meta = _render(
        media / "melete_closeup_talking.mp4",
        n_talk,
        blk_t,
        lip_t,
        pitch_deg=2.8 * np.sin(2.0 * math.pi * 0.52 * t_t) + 1.5 * blk_t,
        yaw_deg=2.5 * np.sin(2.0 * math.pi * 0.33 * t_t + 0.4),
        roll_deg=1.3 * np.sin(2.0 * math.pi * 0.39 * t_t + 1.0),
        lip_scale=0.75,
        audio_wav=wav_path,
    )
    talk_meta["blink_peaks_s"] = peaks_t

    # 3. LAUGHING (3.5s = 84 frames): Natural asymmetric LivePortrait chuckle (<=0.72), crinkled eyes, zero shoulder artifacts
    n_laugh = 84
    laugh_c = build_natural_asymmetric_laugh_curves(n_laugh, fps=fps, max_mouth_open=0.72, asym_ratio=0.90)
    blk_g, peaks_g = generate_poisson_blink_curve(n_laugh, fps=fps, seed=seed + 13, cluster_prob=0.25)
    laugh_frames, laugh_meta = _render(
        media / "melete_closeup_laughing.mp4",
        n_laugh,
        blk_g,
        laugh_c["mouth_open"],
        pitch_deg=laugh_c["head_pitch"],
        yaw_deg=laugh_c["head_yaw"],
        roll_deg=laugh_c["head_roll"],
        eye_squint=laugh_c["eye_crinkle"],
        asym_lr=laugh_c["left_right_ratio"],
        lip_scale=0.68,
    )
    laugh_meta["blink_peaks_s"] = peaks_g

    # Build 3x4 zoomed face proof sheet (Listening / Talking / Laughing)
    fx0, fy0, fx1, fy1 = int(W * 0.28), int(H * 0.02), int(W * 0.72), int(H * 0.56)
    tw, th, pad = 280, 240, 8
    sheet = Image.new("RGB", (4 * tw + 5 * pad, 3 * th + 4 * pad), (8, 12, 20))
    draw = ImageDraw.Draw(sheet)

    p1_l = int(round(peaks_l[0] * fps)) if peaks_l else 24
    p2_l = int(round(peaks_l[1] * fps)) if len(peaks_l) > 1 else min(n_listen - 1, p1_l + 7)
    listen_picks = [
        (0, "LISTEN OPEN f0"),
        (min(n_listen - 1, p1_l), f"POISSON BLINK f{p1_l}"),
        (min(n_listen - 1, p1_l + 2), f"SLOW REOPEN f{p1_l+2}"),
        (min(n_listen - 1, p2_l), f"CLUSTER BLINK f{p2_l}"),
    ]

    top_t = np.argsort(lip_t)[::-1]
    pk1 = int(top_t[0])
    pk2 = int(next((k for k in top_t if abs(int(k) - pk1) > 14), top_t[min(10, len(top_t) - 1)]))
    q_t = int(np.argmin(lip_t))
    tb_f = int(round(peaks_t[0] * fps)) if peaks_t else 32
    talk_picks = [
        (q_t, f"TALK PAUSE f{q_t}"),
        (pk1, f"VOWEL PEAK1 f{pk1}"),
        (pk2, f"VOWEL PEAK2 f{pk2}"),
        (min(n_talk - 1, tb_f), f"TALK BLINK f{tb_f}"),
    ]

    lp_idx = np.argsort(laugh_c["mouth_open"])[::-1]
    lg1 = int(lp_idx[0])
    lg2 = int(next((k for k in lp_idx if abs(int(k) - lg1) > 10), min(n_laugh - 1, 40)))
    laugh_picks = [
        (4, "LAUGH SMILE f4"),
        (lg1, f"ASYM CHUCKLE1 f{lg1}"),
        (lg2, f"ASYM CHUCKLE2 f{lg2}"),
        (n_laugh - 8, f"WARM SETTLE f{n_laugh-8}"),
    ]

    for r_i, (fr_list, picks) in enumerate([
        (listen_frames, listen_picks),
        (talk_frames, talk_picks),
        (laugh_frames, laugh_picks),
    ]):
        for c_i, (fi, label) in enumerate(picks):
            im = Image.fromarray(fr_list[min(fi, len(fr_list) - 1)][fy0:fy1, fx0:fx1]).resize((tw, th), Image.LANCZOS)
            ox, oy = pad + c_i * (tw + pad), pad + r_i * (th + pad)
            sheet.paste(im, (ox, oy))
            draw.rectangle([ox + 4, oy + 4, ox + 190, oy + 24], fill=(6, 10, 18))
            draw.text((ox + 8, oy + 8), label, fill=(85, 255, 220))

    sheet_p = media / "melete_mel4fix_proof_sheet.png"
    sheet.save(str(sheet_p), format="PNG")
    return {
        "ok": True,
        "schema": SCHEMA,
        "listening": listen_meta,
        "talking": talk_meta,
        "laughing": laugh_meta,
        "proof_sheet": str(sheet_p),
    }


# ---------------------------------------------------------------------------
# 6. CPU-Only Self-Test (6 strict invariants, WrongAcc == 0)
# ---------------------------------------------------------------------------

def _write_synth_wav(path: Path, sr: int = 16000) -> None:
    """Create 2.0s synthetic WAV: 0.4s silence, 0.6s 500 Hz vowel, 0.4s 4500 Hz fricative, 0.6s silence."""
    n = int(sr * 2.0)
    t = np.arange(n, dtype=np.float32) / float(sr)
    sig = np.zeros(n, dtype=np.float32)
    i1, i2, i3 = int(0.4 * sr), int(1.0 * sr), int(1.4 * sr)
    sig[i1:i2] = 0.55 * np.sin(2.0 * math.pi * 500.0 * t[i1:i2])
    sig[i2:i3] = 0.55 * np.sin(2.0 * math.pi * 4500.0 * t[i2:i3])
    pcm = np.clip(sig * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def run_self_test() -> Dict[str, Any]:
    checks: Dict[str, bool] = {}

    # 1. GPU-1 & frozen baseline safety guards
    refused = 0
    for bad in ("cuda:1", "/tmp/cere-t4/vid.mp4", "/var/lib/axon-forge/telemetry/trainbench_baseline.json"):
        try:
            assert_safe_device_and_path(bad)
        except MelLivePortraitSafetyError:
            refused += 1
    checks["c1_safety_guards"] = refused == 3

    # 2. Organic Poisson asymmetric blink curve (fast close < slow open + cluster present)
    curve, peaks = generate_poisson_blink_curve(120, fps=24.0, seed=42, cluster_prob=0.5)
    has_cluster = any((peaks[i + 1] - peaks[i]) < 0.45 for i in range(len(peaks) - 1))
    # Verify asymmetric shape directly: dt=-0.04s (closing) drops faster than dt=+0.065s (reopening)
    v_close = _asymmetric_blink_shape(-0.045)
    v_open = _asymmetric_blink_shape(0.025 + 0.045)
    checks["c2_poisson_asymmetric_blink_curve"] = bool(
        len(peaks) >= 2
        and has_cluster
        and float(np.max(curve)) >= 0.90
        and v_open > v_close  # slower reopen stays higher at equal 45 ms offset!
    )

    # 3. Vowel formant boost (500 Hz > 4500 Hz) + +/-40 ms coarticulation smoothing
    with tempfile.TemporaryDirectory(prefix="cere_mel4fix_test_") as td:
        wp = Path(td) / "synth.wav"
        _write_synth_wav(wp)
        lip, nf = compute_vowel_coarticulated_lip_curve(wp, fps=24.0, vowel_boost=1.30, coartic_ms=40.0)
    vowel_mean = float(np.mean(lip[12:22]))  # 0.50-0.92s (500 Hz vowel)
    fric_mean = float(np.mean(lip[26:32]))   # 1.08-1.33s (4500 Hz fricative)
    silence_mean = float(np.mean(lip[0:7]))
    # Coarticulation bleeds slightly into frame 9 (just before 0.4s onset)
    checks["c3_vowel_boost_and_coarticulation"] = bool(
        nf == 48
        and vowel_mean > fric_mean * 1.15
        and silence_mean < 0.05
        and float(lip[9]) > 0.02
    )

    # 4. Natural asymmetric laughter strictly <= 0.72 and asymmetric ratio in [0.85, 1.15]
    lc = build_natural_asymmetric_laugh_curves(84, fps=24.0, max_mouth_open=0.72, asym_ratio=0.90)
    checks["c4_natural_asymmetric_laugh_bounds"] = bool(
        float(np.max(lc["mouth_open"])) <= 0.7201
        and float(np.max(lc["mouth_open"])) > 0.45
        and float(np.min(lc["left_right_ratio"])) >= 0.85
        and float(np.max(lc["left_right_ratio"])) <= 1.15
        and abs(float(np.mean(lc["left_right_ratio"])) - 1.0) >= 0.05
        and float(np.max(lc["eye_crinkle"])) >= 0.35
    )

    # 5. Balanced key + chin fill reduces left/right shadow delta AND excess green on chin
    synth = np.full((200, 200, 3), 130, dtype=np.uint8)
    # Darken left half of face ROI (68..100), brighten right half (100..132)
    synth[12:108, 68:100, :] = [95, 85, 80]
    synth[12:108, 100:132, :] = [145, 130, 120]
    # Add harsh emerald green cast on lower chin (y=75..105, x=80..120)
    synth[75:105, 80:120, 1] = 200
    before_diff = abs(
        float(np.mean(synth[35:80, 68:100])) - float(np.mean(synth[35:80, 100:132]))
    )
    before_g = float(np.mean(synth[75:105, 80:120, 1].astype(np.float32) - 0.5 * (synth[75:105, 80:120, 0].astype(np.float32) + synth[75:105, 80:120, 2].astype(np.float32))))
    bal = balance_face_key_and_chin_fill(synth, face_bbox=(68, 12, 132, 108), fill_strength=0.16, chin_degreen=0.38)
    after_diff = abs(
        float(np.mean(bal[35:80, 68:100])) - float(np.mean(bal[35:80, 100:132]))
    )
    after_g = float(np.mean(bal[75:105, 80:120, 1].astype(np.float32) - 0.5 * (bal[75:105, 80:120, 0].astype(np.float32) + bal[75:105, 80:120, 2].astype(np.float32))))
    checks["c5_balanced_key_and_chin_fill"] = bool(
        after_diff < before_diff * 0.70 and after_g < before_g * 0.85
    )

    # 6. Invalid parameter guards
    bad_p = 0
    for fn in (
        lambda: generate_poisson_blink_curve(0),
        lambda: build_natural_asymmetric_laugh_curves(48, max_mouth_open=0.95),
        lambda: build_natural_asymmetric_laugh_curves(48, asym_ratio=1.40),
    ):
        try:
            fn()
        except MelLivePortraitSafetyError:
            bad_p += 1
    checks["c6_cli_and_schema"] = bool(bad_p == 3 and SCHEMA.startswith("axon.omniworld."))

    wrong_acc = sum(0 if v else 1 for v in checks.values())
    return {
        "schema": SCHEMA,
        "passed": wrong_acc == 0,
        "wrong_acc": wrong_acc,
        "checks": checks,
        "metrics": {
            "blink_peaks_s": peaks,
            "vowel_mean": round(vowel_mean, 4),
            "fric_mean": round(fric_mean, 4),
            "cheek_diff_before": round(before_diff, 2),
            "cheek_diff_after": round(after_diff, 2),
            "chin_excess_green_before": round(before_g, 2),
            "chin_excess_green_after": round(after_g, 2),
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Mel 4-Fix LivePortrait Realism Engine")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--render-all", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    if args.self_test:
        out = run_self_test()
        print(json.dumps(out, indent=2))
        return 0 if out["passed"] else 1
    if args.render_all:
        out = render_mel_upgraded_clips(seed=args.seed)
        print(json.dumps(out, indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
