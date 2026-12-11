#!/usr/bin/env python3
"""CereWorld Cinema Music Video Pipeline: GPU 3D/Shader Renderer + MusicGen-Medium + Closed-Loop Audio/Vision Critic.

End-to-end multimodal music video generator & closed-loop critic:
  1. Audio: Real studio audio via local `facebook--musicgen-medium` (`bfloat16` on `cuda:0`)
     OR deterministic kick+bass+arp synthesizer (`audio_mode="synth"`).
  2. Audio DSP: Hann-windowed `rfft` 32-band logarithmic spectrum + bass/flux beat envelope
     + loudness/clipping/balance metrics + high-contrast Mel-spectrogram PNG.
  3. GPU Cinema Renderer (`cuda:0` vectorized PyTorch):
     - Deep cyberpunk/solar/emerald sky gradient, procedural starfield, beat-reactive aurora
     - Retro-futuristic segmented synthwave sun with radial atmospheric bloom
     - Distant lit neon city skyline silhouette
     - True perspective 3D scrolling neon floor grid + wet-floor reflections
     - 32-band real-FFT neon equalizer towers with peak caps
     - Volumetric sweeping stage spotlights + floating bokeh particles
     - Animated SMPL-style SDF dancing figure with groove choreography + neon rim aura
     - Multi-scale GPU bloom + ACES filmic tone mapping + cinematic vignette
  4. Closed-Loop Critic (`DiagTuple` iterative refinement):
     - Audio DSP Critic (RMS dB, peak dB, clipping ratio, bass/mid/treble balance)
     - Optional neural AudioSet Critic (`MIT--ast-finetuned-audioset-10-10-0.4593` on `cuda:0`)
     - Visual + AV Beat-Sync Critic (luminance, contrast, saturation, motion, Pearson AV beat correlation)
     - Optional Multimodal Vision Critic hook (Ollama `qwen2.5vl:7b` / `gemma4:e4b`)
     - Automatically tunes exposure/bloom/beat-pulse on Pass 2 if any fixable visual `DiagTuple` fires.
  5. Export: H.264/GPU-0 NVENC `.mp4` (with AAC audio) + 2x2 keyframe contact sheet PNG + Mel-spectrogram PNG.

HARD SAFETY: GPU 0 / CPU ONLY. Unconditionally refuses `cuda:1`, `gpu1`, `cere-t4`, `:18307`, `:18308`,
`prod-t4`, frozen baselines, and Holdout-B paths.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import re
import sys
import tempfile
import time
import urllib.error
import urllib.request
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

_OMNI_DIR = Path(__file__).resolve().parent
if str(_OMNI_DIR) not in sys.path:
    sys.path.insert(0, str(_OMNI_DIR))

from media_export import (  # noqa: E402
    DEFAULT_MEDIA_DIR,
    FORBIDDEN_GPU1_TOKENS,
    MediaSafetyError,
    assert_safe_media_path,
    export_mp4,
    probe_media_streams,
    synthesize_demo_music_wav,
)

SCHEMA = "axon.omniworld.cinema_music_video_pipeline/1"
MODEL_MUSICGEN = "/mnt/nas/Models/hf-research/facebook--musicgen-medium"
MODEL_AST = "/mnt/nas/Models/hf-research/MIT--ast-finetuned-audioset-10-10-0.4593"
DEFAULT_FPS = 24
DEFAULT_W = 640
DEFAULT_H = 360
N_BANDS = 32

_PALETTES: dict[str, dict[str, tuple[float, float, float]]] = {
    "cyberpunk": {
        "sky_top": (0.03, 0.02, 0.11),
        "sky_mid": (0.14, 0.04, 0.28),
        "sky_hor": (0.48, 0.09, 0.38),
        "sun_top": (1.00, 0.88, 0.25),
        "sun_bot": (1.00, 0.16, 0.52),
        "grid_a": (0.10, 0.92, 1.00),
        "grid_b": (1.00, 0.18, 0.68),
        "eq_low": (0.08, 0.95, 1.00),
        "eq_mid": (0.62, 0.26, 1.00),
        "eq_high": (1.00, 0.18, 0.58),
        "rim": (0.20, 0.98, 1.00),
        "spot_a": (0.15, 0.88, 1.00),
        "spot_b": (1.00, 0.20, 0.65),
    },
    "solar": {
        "sky_top": (0.04, 0.02, 0.06),
        "sky_mid": (0.26, 0.07, 0.09),
        "sky_hor": (0.72, 0.26, 0.08),
        "sun_top": (1.00, 0.96, 0.60),
        "sun_bot": (1.00, 0.34, 0.08),
        "grid_a": (1.00, 0.66, 0.14),
        "grid_b": (1.00, 0.22, 0.28),
        "eq_low": (1.00, 0.78, 0.18),
        "eq_mid": (1.00, 0.38, 0.12),
        "eq_high": (1.00, 0.18, 0.44),
        "rim": (1.00, 0.82, 0.30),
        "spot_a": (1.00, 0.70, 0.22),
        "spot_b": (1.00, 0.28, 0.20),
    },
    "emerald": {
        "sky_top": (0.01, 0.06, 0.09),
        "sky_mid": (0.03, 0.18, 0.22),
        "sky_hor": (0.08, 0.42, 0.36),
        "sun_top": (0.78, 1.00, 0.72),
        "sun_bot": (0.10, 0.92, 0.68),
        "grid_a": (0.12, 1.00, 0.68),
        "grid_b": (0.12, 0.72, 1.00),
        "eq_low": (0.12, 1.00, 0.58),
        "eq_mid": (0.10, 0.84, 0.96),
        "eq_high": (0.64, 0.36, 1.00),
        "rim": (0.22, 1.00, 0.72),
        "spot_a": (0.16, 1.00, 0.66),
        "spot_b": (0.22, 0.68, 1.00),
    },
}


def assert_safe_device(device: str) -> str:
    low = str(device).strip().lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise MediaSafetyError(f"Refusing forbidden GPU-1 device/target {device!r} (matched {tok!r})")
    if low.startswith("cuda:") and low != "cuda:0":
        raise MediaSafetyError(f"Only cuda:0 or cpu is permitted, got {device!r}")
    return device


def _sanitize_slug(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_")
    return (slug or "cereworld_cinema")[:48]


def _read_wav_mono_float32(wav_path: Path) -> tuple[np.ndarray, int]:
    assert_safe_media_path(wav_path)
    with wave.open(str(wav_path), "rb") as wf:
        sr = int(wf.getframerate())
        ch = int(wf.getnchannels())
        sw = int(wf.getsampwidth())
        raw = wf.readframes(wf.getnframes())
    if sw == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 4:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw}")
    if ch > 1 and samples.size > 0:
        samples = samples.reshape(-1, ch).mean(axis=1)
    samples = np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0)
    return samples, max(1, sr)


def _resample_linear(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or samples.size == 0:
        return samples.astype(np.float32, copy=False)
    n_new = max(1, int(round(samples.size * float(target_sr) / float(orig_sr))))
    x_new = np.linspace(0.0, float(samples.size - 1), n_new, dtype=np.float64)
    x_old = np.arange(samples.size, dtype=np.float64)
    return np.interp(x_new, x_old, samples).astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Audio Generation (MusicGen-Medium on cuda:0 + Synth Fallback)
# ---------------------------------------------------------------------------

def generate_musicgen_wav(
    prompt: str,
    out_wav: Path,
    *,
    duration_s: float = 5.0,
    device: str = "cuda:0",
    model_path: str = MODEL_MUSICGEN,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate real studio music using local `facebook--musicgen-medium` (`bfloat16` on `cuda:0`)."""
    assert_safe_media_path(out_wav)
    assert_safe_device(device)
    model_dir = Path(model_path)
    if not model_dir.exists():
        raise FileNotFoundError(f"MusicGen model directory not found: {model_dir}")

    t0 = time.perf_counter()
    use_cuda = device == "cuda:0" and torch.cuda.is_available()
    dev = torch.device("cuda:0" if use_cuda else "cpu")
    dtype = torch.bfloat16 if use_cuda else torch.float32

    from transformers import AutoProcessor, MusicgenForConditionalGeneration

    torch.manual_seed(int(seed))
    if use_cuda:
        torch.cuda.manual_seed_all(int(seed))

    processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
    model = MusicgenForConditionalGeneration.from_pretrained(
        str(model_dir),
        torch_dtype=dtype,
        local_files_only=True,
    )
    model = model.to(dev).eval()

    frame_rate = float(getattr(model.config.audio_encoder, "frame_rate", 50.0) or 50.0)
    sr = int(getattr(model.config.audio_encoder, "sampling_rate", 32000) or 32000)
    # MusicGen generates `frame_rate` (~50) codec tokens per second of audio.
    max_new_tokens = max(25, min(1500, int(round(float(duration_s) * frame_rate))))

    inputs = processor(text=[prompt], padding=True, return_tensors="pt")
    inputs = {k: v.to(dev) for k, v in inputs.items()}

    with torch.inference_mode():
        audio_values = model.generate(
            **inputs,
            do_sample=True,
            guidance_scale=3.0,
            max_new_tokens=max_new_tokens,
        )

    audio_np = audio_values[0, 0].detach().float().cpu().numpy()
    audio_np = np.nan_to_num(audio_np, nan=0.0, posinf=0.0, neginf=0.0)
    # Trim or pad gently to exact requested duration
    target_samples = max(1, int(round(float(duration_s) * sr)))
    if audio_np.size > target_samples:
        audio_np = audio_np[:target_samples]
    elif audio_np.size < target_samples:
        audio_np = np.pad(audio_np, (0, target_samples - audio_np.size))

    # Clean mastering: DC-offset removal + soft limiter + peak normalization (-1.5 dBFS)
    audio_np = audio_np - float(np.mean(audio_np))
    peak = float(np.max(np.abs(audio_np))) if audio_np.size else 0.0
    if peak > 1e-6:
        audio_np = np.tanh((audio_np / peak) * 1.15)
        audio_np = audio_np / max(1e-6, float(np.max(np.abs(audio_np)))) * 0.85

    # Short 25ms fade-in/fade-out to avoid edge clicks
    fade_n = min(audio_np.size // 4, int(0.025 * sr))
    if fade_n > 1:
        ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
        audio_np[:fade_n] *= ramp
        audio_np[-fade_n:] *= ramp[::-1]

    pcm = np.clip(audio_np * 32767.0, -32767, 32767).astype("<i2")
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    del model, processor, inputs, audio_values
    if use_cuda:
        torch.cuda.empty_cache()

    return {
        "ok": True,
        "engine": "musicgen-medium",
        "device": str(dev),
        "out_wav": str(out_wav),
        "sample_rate": sr,
        "duration_s": round(float(audio_np.size) / float(sr), 3),
        "max_new_tokens": max_new_tokens,
        "gen_time_s": round(time.perf_counter() - t0, 3),
    }


# ---------------------------------------------------------------------------
# 2. Audio DSP Analysis (32-Band Log-FFT + Beat Envelope + Mel-Spectrogram)
# ---------------------------------------------------------------------------

def extract_audio_fft_bands(
    wav_path: Path,
    n_frames: int,
    n_bands: int = N_BANDS,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Compute per-frame 32-band log-FFT spectrum [n_frames, n_bands], beat_env [n_frames], and DSP metrics."""
    samples, sr = _read_wav_mono_float32(wav_path)
    n_frames = max(1, int(n_frames))
    n_bands = max(4, int(n_bands))

    if samples.size == 0:
        zeros_b = np.zeros((n_frames, n_bands), dtype=np.float32)
        zeros_e = np.zeros((n_frames,), dtype=np.float32)
        return zeros_b, zeros_e, {
            "sample_rate": float(sr),
            "duration_s": 0.0,
            "rms_db": -96.0,
            "peak_db": -96.0,
            "clipping_ratio": 0.0,
            "bass_ratio": 0.33,
            "mid_ratio": 0.34,
            "treble_ratio": 0.33,
            "beat_contrast": 0.0,
            "dynamic_range_db": 0.0,
        }

    n_fft = 2048
    window = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))

    f_min = 40.0
    f_max = min(float(sr) * 0.48, 12000.0)
    if f_max <= f_min * 1.5:
        f_max = max(f_min * 2.0, float(sr) * 0.48)
    edges = np.geomspace(f_min, f_max, n_bands + 1)

    band_slices: list[tuple[int, int]] = []
    n_bins = freqs.size
    for b in range(n_bands):
        lo = int(np.searchsorted(freqs, edges[b], side="left"))
        hi = int(np.searchsorted(freqs, edges[b + 1], side="right"))
        lo = min(max(1, lo), n_bins - 1)
        hi = min(max(lo + 1, hi), n_bins)
        band_slices.append((lo, hi))

    centers = np.linspace(0, max(0, samples.size - 1), n_frames, dtype=np.int64)
    raw_spec = np.zeros((n_frames, n_bands), dtype=np.float32)
    rms_frames = np.zeros((n_frames,), dtype=np.float32)
    bass_energy = np.zeros((n_frames,), dtype=np.float32)
    mid_energy = np.zeros((n_frames,), dtype=np.float32)
    treble_energy = np.zeros((n_frames,), dtype=np.float32)

    half = n_fft // 2
    bass_mask = (freqs >= 35.0) & (freqs < 250.0)
    mid_mask = (freqs >= 250.0) & (freqs < 2500.0)
    treble_mask = (freqs >= 2500.0) & (freqs <= f_max)

    for i, c in enumerate(centers):
        start = int(c) - half
        end = start + n_fft
        if start < 0 or end > samples.size:
            seg = np.zeros((n_fft,), dtype=np.float32)
            src_lo = max(0, start)
            src_hi = min(samples.size, end)
            dst_lo = src_lo - start
            dst_hi = dst_lo + (src_hi - src_lo)
            if src_hi > src_lo:
                seg[dst_lo:dst_hi] = samples[src_lo:src_hi]
        else:
            seg = samples[start:end]

        rms_frames[i] = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        mag = np.abs(np.fft.rfft(seg * window))
        power = mag * mag
        bass_energy[i] = float(np.sum(power[bass_mask]))
        mid_energy[i] = float(np.sum(power[mid_mask]))
        treble_energy[i] = float(np.sum(power[treble_mask]))
        for b, (lo, hi) in enumerate(band_slices):
            raw_spec[i, b] = float(np.sqrt(np.mean(power[lo:hi]) + 1e-12))

    # Log-compress and robustly normalize bands to [0, 1]
    log_spec = np.log1p(raw_spec * 8.0)
    lo_p = float(np.percentile(log_spec, 5))
    hi_p = float(np.percentile(log_spec, 99.5))
    denom = max(1e-6, hi_p - lo_p)
    bands = np.clip((log_spec - lo_p) / denom, 0.0, 1.0).astype(np.float32)

    # Mild temporal attack/release smoothing on bands so bars look musical, not jittery
    smooth_bands = bands.copy()
    for i in range(1, n_frames):
        up = bands[i] >= smooth_bands[i - 1]
        smooth_bands[i] = np.where(
            up,
            0.78 * bands[i] + 0.22 * smooth_bands[i - 1],
            0.38 * bands[i] + 0.62 * smooth_bands[i - 1],
        )

    # Beat envelope combines sub-bass punch + positive spectral flux + RMS
    sub_bass = np.mean(bands[:, : max(2, n_bands // 6)], axis=1)
    flux = np.zeros((n_frames,), dtype=np.float32)
    if n_frames > 1:
        diff = np.maximum(0.0, bands[1:] - bands[:-1])
        flux[1:] = np.mean(diff, axis=1)
    rms_norm = rms_frames / max(1e-6, float(np.max(rms_frames)))
    flux_norm = flux / max(1e-6, float(np.max(flux))) if float(np.max(flux)) > 1e-6 else flux
    beat_raw = 0.50 * sub_bass + 0.30 * rms_norm + 0.20 * flux_norm
    b_min = float(np.min(beat_raw))
    b_max = float(np.max(beat_raw))
    beat_env = ((beat_raw - b_min) / max(1e-6, b_max - b_min)).astype(np.float32)
    beat_env = np.clip(beat_env, 0.0, 1.0)

    # Global DSP audio quality metrics
    rms_all = float(np.sqrt(np.mean(samples * samples) + 1e-12))
    peak_all = float(np.max(np.abs(samples)))
    rms_db = 20.0 * math.log10(max(1e-6, rms_all))
    peak_db = 20.0 * math.log10(max(1e-6, peak_all))
    clipping_ratio = float(np.mean(np.abs(samples) >= 0.995))

    tot_e = float(np.sum(bass_energy) + np.sum(mid_energy) + np.sum(treble_energy) + 1e-12)
    bass_ratio = float(np.sum(bass_energy)) / tot_e
    mid_ratio = float(np.sum(mid_energy)) / tot_e
    treble_ratio = float(np.sum(treble_energy)) / tot_e

    rms_db_frames = 20.0 * np.log10(np.maximum(1e-6, rms_frames))
    dyn_range = float(np.percentile(rms_db_frames, 95) - np.percentile(rms_db_frames, 10))
    beat_contrast = float(np.percentile(beat_env, 90) - np.percentile(beat_env, 10))

    metrics = {
        "sample_rate": float(sr),
        "duration_s": round(float(samples.size) / float(sr), 3),
        "rms_db": round(rms_db, 2),
        "peak_db": round(peak_db, 2),
        "clipping_ratio": round(clipping_ratio, 6),
        "bass_ratio": round(bass_ratio, 4),
        "mid_ratio": round(mid_ratio, 4),
        "treble_ratio": round(treble_ratio, 4),
        "beat_contrast": round(beat_contrast, 4),
        "dynamic_range_db": round(dyn_range, 2),
    }
    return smooth_bands, beat_env, metrics


def save_mel_spectrogram_png(
    bands: np.ndarray,
    beat_env: np.ndarray,
    out_png: Path,
    *,
    width: int = 640,
    height: int = 240,
) -> dict[str, Any]:
    """Render a magma-colored log-frequency spectrogram + beat-envelope overlay PNG for visual/LLM inspection."""
    assert_safe_media_path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    # Transpose to [n_bands (high->low), n_frames]
    spec = np.flipud(np.clip(bands.T, 0.0, 1.0))

    # Magma-like colormap LUT (0=black -> indigo -> magenta -> orange -> bright yellow)
    stops = np.array([
        [0.00, 0.00, 0.02],
        [0.18, 0.05, 0.36],
        [0.62, 0.14, 0.48],
        [0.96, 0.44, 0.18],
        [0.99, 0.96, 0.72],
    ], dtype=np.float32)
    pos = np.linspace(0.0, 1.0, len(stops))
    r = np.interp(spec, pos, stops[:, 0])
    g = np.interp(spec, pos, stops[:, 1])
    b = np.interp(spec, pos, stops[:, 2])
    rgb = np.clip(np.stack([r, g, b], axis=-1) * 255.0, 0, 255).astype(np.uint8)

    im = Image.fromarray(rgb, mode="RGB").resize((int(width), int(height)), Image.Resampling.BICUBIC)
    draw = ImageDraw.Draw(im)

    # Overlay cyan beat envelope polyline across bottom 28% of spectrogram
    n_f = len(beat_env)
    if n_f >= 2:
        pts = []
        for i, val in enumerate(beat_env):
            x = int(round(i * (width - 1) / float(n_f - 1)))
            y = int(round(height - 8 - float(val) * (height * 0.28)))
            pts.append((x, y))
        draw.line(pts, fill=(40, 245, 255), width=2)
    draw.rectangle([6, 6, 260, 24], fill=(8, 8, 18))
    draw.text((12, 10), "CereWorld Audio Log-Spectrum + Beat Env", fill=(235, 245, 255))

    im.save(str(out_png), format="PNG")
    return {"path": str(out_png), "width": int(width), "height": int(height), "bytes": int(out_png.stat().st_size)}


def save_contact_sheet_png(
    frames_u8: Sequence[np.ndarray],
    beat_env: np.ndarray,
    out_png: Path,
) -> dict[str, Any]:
    """Save a crisp 2x2 keyframe contact sheet with frame/beat annotations for Vision Critic & human review."""
    assert_safe_media_path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    n = len(frames_u8)
    if n == 0:
        raise ValueError("frames_u8 must be non-empty")

    # Pick 4 informative keyframes: start, peak-beat, mid, late-peak
    peak_idx = int(np.argmax(beat_env)) if len(beat_env) == n else n // 2
    idxs = [
        min(n - 1, max(0, int(round(0.08 * (n - 1))))),
        min(n - 1, max(0, peak_idx)),
        min(n - 1, max(0, int(round(0.55 * (n - 1))))),
        min(n - 1, max(0, int(round(0.86 * (n - 1))))),
    ]
    # Ensure distinct indices when n >= 4
    if n >= 4 and len(set(idxs)) < 4:
        idxs = [int(round(f * (n - 1))) for f in (0.08, 0.35, 0.62, 0.88)]

    h, w, _ = frames_u8[0].shape
    pad = 6
    canvas = Image.new("RGB", (w * 2 + pad * 3, h * 2 + pad * 3), (10, 12, 22))
    draw = ImageDraw.Draw(canvas)
    coords = [(pad, pad), (w + pad * 2, pad), (pad, h + pad * 2), (w + pad * 2, h + pad * 2)]

    for idx, (ox, oy) in zip(idxs, coords):
        tile = Image.fromarray(frames_u8[idx], mode="RGB")
        canvas.paste(tile, (ox, oy))
        b_val = float(beat_env[idx]) if idx < len(beat_env) else 0.0
        draw.rectangle([ox + 6, oy + 6, ox + 178, oy + 24], fill=(6, 8, 18))
        draw.text((ox + 10, oy + 10), f"f={idx:03d}  beat={b_val:.2f}", fill=(120, 245, 255))

    canvas.save(str(out_png), format="PNG")
    return {
        "path": str(out_png),
        "width": int(canvas.width),
        "height": int(canvas.height),
        "keyframes": idxs,
        "bytes": int(out_png.stat().st_size),
    }


# ---------------------------------------------------------------------------
# 3. GPU-Accelerated PyTorch Cinema Shader Renderer (cuda:0 / CPU fallback)
# ---------------------------------------------------------------------------

def _sdf_capsule(
    px: torch.Tensor,
    py: torch.Tensor,
    ax: float,
    ay: float,
    bx: float,
    by: float,
    rad: float,
) -> torch.Tensor:
    abx = bx - ax
    aby = by - ay
    ab_len2 = abx * abx + aby * aby + 1e-8
    t = torch.clamp(((px - ax) * abx + (py - ay) * aby) / ab_len2, 0.0, 1.0)
    dx = px - (ax + t * abx)
    dy = py - (ay + t * aby)
    return torch.sqrt(dx * dx + dy * dy + 1e-9) - rad


def _rgb_tensor(rgb: tuple[float, float, float], dev: torch.device) -> torch.Tensor:
    return torch.tensor(rgb, dtype=torch.float32, device=dev).view(1, 1, 3)


def _aces_filmic(x: torch.Tensor) -> torch.Tensor:
    a = 2.51
    b = 0.03
    c = 2.43
    d = 0.59
    e = 0.14
    return torch.clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)


def render_cinema_gpu_frames(
    bands: np.ndarray,
    beat_env: np.ndarray,
    *,
    width: int = DEFAULT_W,
    height: int = DEFAULT_H,
    fps: int = DEFAULT_FPS,
    device: str = "cuda:0",
    style: str = "cyberpunk",
    exposure: float = 1.15,
    bloom: float = 0.55,
    beat_gain: float = 1.0,
    spotlight_gain: float = 1.0,
) -> list[np.ndarray]:
    """Render vectorized HDR cinema music-video frames on GPU 0 (or CPU fallback)."""
    assert_safe_device(device)
    use_cuda = device == "cuda:0" and torch.cuda.is_available()
    dev = torch.device("cuda:0" if use_cuda else "cpu")

    pal = _PALETTES.get(style.lower(), _PALETTES["cyberpunk"])
    sky_top = _rgb_tensor(pal["sky_top"], dev)
    sky_mid = _rgb_tensor(pal["sky_mid"], dev)
    sky_hor = _rgb_tensor(pal["sky_hor"], dev)
    sun_top = _rgb_tensor(pal["sun_top"], dev)
    sun_bot = _rgb_tensor(pal["sun_bot"], dev)
    grid_a = _rgb_tensor(pal["grid_a"], dev)
    grid_b = _rgb_tensor(pal["grid_b"], dev)
    eq_low = _rgb_tensor(pal["eq_low"], dev)
    eq_mid = _rgb_tensor(pal["eq_mid"], dev)
    eq_high = _rgb_tensor(pal["eq_high"], dev)
    rim_col = _rgb_tensor(pal["rim"], dev)
    spot_a = _rgb_tensor(pal["spot_a"], dev)
    spot_b = _rgb_tensor(pal["spot_b"], dev)

    n_frames, n_bands = bands.shape
    w = int(width)
    h = int(height)
    aspect = float(w) / float(max(1, h))
    horizon = 0.52  # normalized y in [0 (top), 1 (bottom)]

    # Normalized pixel grids
    ys = torch.linspace(0.0, 1.0, h, device=dev)
    xs = torch.linspace(0.0, 1.0, w, device=dev)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")  # [H, W]

    # Centered aspect-corrected coordinates around horizon
    cx_base = (xx - 0.5) * aspect
    cy_base = yy - horizon  # negative in sky, positive on floor

    sky_mask = (yy <= horizon).float()
    floor_mask = 1.0 - sky_mask

    # Static sky gradient
    sky_t = torch.clamp(yy / horizon, 0.0, 1.0).unsqueeze(-1)
    sky_base = torch.where(
        sky_t < 0.55,
        sky_top + (sky_mid - sky_top) * (sky_t / 0.55),
        sky_mid + (sky_hor - sky_mid) * ((sky_t - 0.55) / 0.45),
    )

    # Static deterministic starfield in upper sky
    gen = torch.Generator(device="cpu")
    gen.manual_seed(1337)
    n_stars = 90
    star_x = torch.rand(n_stars, generator=gen).to(dev)
    star_y = (torch.rand(n_stars, generator=gen) * (horizon * 0.78)).to(dev)
    star_phase = (torch.rand(n_stars, generator=gen) * (2.0 * math.pi)).to(dev)
    star_size = (0.0022 + 0.0025 * torch.rand(n_stars, generator=gen)).to(dev)

    # Static deterministic cyberpunk city skyline across 48 columns
    n_bldg = 48
    bldg_h = (0.04 + 0.14 * torch.rand(n_bldg, generator=gen)).to(dev)
    # Keep a valley open near center for the retro sun & dancer
    bldg_pos = torch.linspace(-1.0, 1.0, n_bldg, device=dev)
    valley = torch.clamp(torch.abs(bldg_pos) * 1.45, 0.25, 1.0)
    bldg_h = bldg_h * valley
    bldg_idx = torch.clamp((xx * n_bldg).long(), 0, n_bldg - 1)
    bldg_top = horizon - bldg_h[bldg_idx]
    in_bldg = ((yy >= bldg_top) & (yy <= horizon)).float()
    # Lit window grid inside buildings
    win_x = ((xx * n_bldg * 4.0) % 1.0)
    win_y = ((yy * 90.0) % 1.0)
    win_hash = torch.sin(bldg_idx.float() * 12.9898 + torch.floor(yy * 90.0) * 78.233) * 43758.5453
    win_on = ((win_hash - torch.floor(win_hash)) > 0.62).float()
    windows = in_bldg * ((win_x > 0.25) & (win_x < 0.72) & (win_y > 0.28) & (win_y < 0.68)).float() * win_on

    # Precompute EQ bar column mapping (spans x in [0.06, 0.94])
    eq_u = (xx - 0.06) / 0.88
    eq_valid = ((eq_u >= 0.0) & (eq_u < 1.0)).float()
    eq_idx = torch.clamp((eq_u * n_bands).long(), 0, n_bands - 1)
    eq_local_x = (eq_u * n_bands) - eq_idx.float()
    eq_bar_xmask = eq_valid * ((eq_local_x > 0.14) & (eq_local_x < 0.86)).float()

    # Band color gradient across 32 bars
    b_frac = (eq_idx.float() / float(max(1, n_bands - 1))).unsqueeze(-1)
    eq_col_map = torch.where(
        b_frac < 0.5,
        eq_low + (eq_mid - eq_low) * (b_frac * 2.0),
        eq_mid + (eq_high - eq_mid) * ((b_frac - 0.5) * 2.0),
    )

    # Floating bokeh particles (24 deterministic particles drifting upward)
    n_part = 24
    part_x0 = (torch.rand(n_part, generator=gen) * 0.96 + 0.02).to(dev)
    part_y0 = torch.rand(n_part, generator=gen).to(dev)
    part_spd = (0.08 + 0.18 * torch.rand(n_part, generator=gen)).to(dev)
    part_rad = (0.008 + 0.014 * torch.rand(n_part, generator=gen)).to(dev)
    part_hue = torch.rand(n_part, generator=gen).to(dev)

    # Vignette mask
    vig_r2 = (xx - 0.5) ** 2 * 1.4 + (yy - 0.5) ** 2 * 1.6
    vignette = torch.clamp(1.05 - 0.55 * vig_r2, 0.42, 1.0).unsqueeze(-1)

    bands_t = torch.from_numpy(bands).to(dev)
    beat_t = torch.from_numpy(beat_env).to(dev)
    frames_out: list[np.ndarray] = []

    with torch.inference_mode():
        for f in range(n_frames):
            t_sec = float(f) / float(max(1, fps))
            b_val = float(beat_t[f].item())
            pulse = b_val * float(beat_gain)
            band_f = bands_t[f]  # [n_bands]
            bass_f = float(torch.mean(band_f[:6]).item())
            mid_f = float(torch.mean(band_f[6:18]).item())
            high_f = float(torch.mean(band_f[18:]).item())

            # Subtle camera sway synced to music
            cam_x = 0.035 * math.sin(t_sec * 1.65)
            cam_y = 0.010 * math.sin(t_sec * 3.30) - 0.008 * pulse
            cx = cx_base + cam_x
            cy = cy_base + cam_y

            # 1. Sky + Aurora + Twinkling Stars
            img = sky_base.clone() * sky_mask.unsqueeze(-1)

            aurora_wave = 0.24 + 0.08 * torch.sin(xx * 7.5 + t_sec * 1.9) + 0.04 * torch.cos(xx * 13.0 - t_sec * 2.6)
            aurora_band = torch.exp(-((yy - aurora_wave) ** 2) / 0.0065) * sky_mask
            aurora_col = grid_a * (0.22 + 0.45 * mid_f) + grid_b * (0.18 + 0.45 * high_f)
            img = img + aurora_band.unsqueeze(-1) * aurora_col * (0.45 + 0.70 * pulse)

            # Twinkling stars (batched broadcast over small n_stars)
            # Compute fast sparse splat via nearest pixel indices for speed
            star_twinkle = (0.45 + 0.55 * torch.sin(t_sec * 4.5 + star_phase)) * (0.7 + 0.5 * high_f)
            sx_i = torch.clamp((star_x * (w - 1)).long(), 1, w - 2)
            sy_i = torch.clamp((star_y * (h - 1)).long(), 1, h - 2)
            star_layer = torch.zeros((h, w), dtype=torch.float32, device=dev)
            star_layer[sy_i, sx_i] = star_twinkle * 1.4
            star_layer[sy_i - 1, sx_i] += star_twinkle * 0.45
            star_layer[sy_i + 1, sx_i] += star_twinkle * 0.45
            star_layer[sy_i, sx_i - 1] += star_twinkle * 0.45
            star_layer[sy_i, sx_i + 1] += star_twinkle * 0.45
            img = img + (star_layer * sky_mask).unsqueeze(-1) * torch.tensor([0.85, 0.92, 1.0], device=dev).view(1, 1, 3)

            # 2. Retro-Futuristic Synthwave Segmented Sun
            sun_cx = 0.0
            sun_cy = -0.17
            sun_rad = 0.20 + 0.035 * bass_f + 0.020 * pulse
            sun_d = torch.sqrt((cx - sun_cx) ** 2 + (cy - sun_cy) ** 2 + 1e-8)
            sun_disc = torch.sigmoid((sun_rad - sun_d) * 95.0) * sky_mask
            # Horizontal scanline cutouts on lower half of sun
            stripe_phase = torch.sin((yy - horizon) * 145.0 - t_sec * 1.8)
            stripe_mask = torch.where(yy > (horizon - 0.16), (stripe_phase > -0.25).float(), torch.ones_like(yy))
            sun_grad = torch.clamp((cy - (sun_cy - sun_rad)) / max(1e-4, 2.0 * sun_rad), 0.0, 1.0).unsqueeze(-1)
            sun_color = sun_top * (1.0 - sun_grad) + sun_bot * sun_grad
            sun_halo = torch.exp(-(sun_d / (sun_rad * 2.15)) ** 2) * sky_mask * (0.45 + 0.55 * pulse)
            img = img + sun_halo.unsqueeze(-1) * sun_bot * 0.95
            img = img * (1.0 - (sun_disc * stripe_mask).unsqueeze(-1) * 0.85) + (sun_disc * stripe_mask).unsqueeze(-1) * sun_color * (1.35 + 0.45 * pulse)

            # 3. Distant Neon City Skyline Silhouette + Glowing Windows
            img = img * (1.0 - in_bldg.unsqueeze(-1) * 0.82) + in_bldg.unsqueeze(-1) * torch.tensor([0.03, 0.02, 0.07], device=dev).view(1, 1, 3)
            img = img + windows.unsqueeze(-1) * (grid_a * 0.55 + grid_b * 0.45) * (0.55 + 0.65 * mid_f)

            # 4. 32-Band Real-FFT Neon Equalizer Towers (rising from horizon)
            bar_h = (0.03 + 0.31 * band_f[eq_idx]) * (0.85 + 0.35 * pulse)
            eq_top = horizon - bar_h
            in_eq = eq_bar_xmask * ((yy >= eq_top) & (yy <= horizon)).float()
            eq_cap = eq_bar_xmask * ((yy >= eq_top - 0.010) & (yy < eq_top + 0.006)).float()
            eq_vert_fade = torch.clamp((horizon - yy) / torch.clamp(bar_h, min=0.01), 0.0, 1.0)
            eq_core = in_eq * (0.55 + 0.75 * eq_vert_fade)
            img = img + eq_core.unsqueeze(-1) * eq_col_map * (0.95 + 0.65 * pulse)
            img = img + eq_cap.unsqueeze(-1) * torch.tensor([1.0, 0.98, 1.0], device=dev).view(1, 1, 3) * (1.3 + 0.5 * pulse)

            # 5. Perspective 3D Scrolling Neon Floor Grid + Wet-Floor Reflections
            dy_floor = torch.clamp(yy - horizon, min=0.003)
            depth_z = 0.22 / dy_floor
            floor_u = (cx / dy_floor) * 0.55
            floor_v = depth_z + t_sec * (2.6 + 0.9 * bass_f)

            # Anti-aliased neon grid lines
            gx = torch.abs(torch.frac(floor_u + 0.5) - 0.5)
            gz = torch.abs(torch.frac(floor_v + 0.5) - 0.5)
            line_w = torch.clamp(0.028 + 0.014 * depth_z * 0.15, 0.022, 0.11)
            line_x = torch.exp(-((gx / line_w) ** 2))
            line_z = torch.exp(-((gz / line_w) ** 2))
            depth_fade = torch.exp(-depth_z * 0.14) * floor_mask

            floor_base = (sky_top * 0.65 + sky_hor * 0.18 * torch.exp(-dy_floor * 9.0).unsqueeze(-1)) * floor_mask.unsqueeze(-1)
            grid_glow = (line_x * depth_fade).unsqueeze(-1) * grid_a + (line_z * depth_fade).unsqueeze(-1) * grid_b
            img = img + floor_base + grid_glow * (0.75 + 0.95 * pulse)

            # Wet-floor mirror reflection of EQ towers + sun glow below horizon
            refl_eq = eq_bar_xmask * ((yy > horizon) & (yy <= horizon + bar_h * 0.72)).float()
            refl_fade = torch.exp(-dy_floor * 7.5) * floor_mask
            img = img + (refl_eq * refl_fade).unsqueeze(-1) * eq_col_map * (0.42 + 0.30 * pulse)
            sun_refl = torch.exp(-((cx * 2.8) ** 2) / (0.18 + dy_floor * 1.4)) * refl_fade
            img = img + sun_refl.unsqueeze(-1) * sun_bot * (0.55 + 0.45 * pulse)

            # Horizon laser seam glow
            hor_glow = torch.exp(-((yy - horizon) ** 2) / 0.00022)
            img = img + hor_glow.unsqueeze(-1) * (grid_a * 0.6 + grid_b * 0.8) * (1.1 + 1.1 * pulse)

            # 6. Sweeping Volumetric Stage Spotlights
            if spotlight_gain > 0.0:
                sp_total = torch.zeros_like(img)
                for s_idx, (ox, ang0, speed, col) in enumerate([
                    (-0.78, 0.62, 1.35, spot_a),
                    (0.78, -0.62, -1.25, spot_b),
                    (-0.36, 0.30, -1.85, grid_b),
                    (0.36, -0.30, 1.75, grid_a),
                ]):
                    oy = 0.48
                    ang = ang0 + 0.34 * math.sin(t_sec * speed + s_idx * 1.3)
                    dx_s = cx - ox
                    dy_s = cy - oy
                    # Beam points upward from floor corner toward sky
                    dir_x = math.sin(ang)
                    dir_y = -math.cos(ang)
                    proj = dx_s * dir_x + dy_s * dir_y
                    perp = torch.abs(dx_s * (-dir_y) + dy_s * dir_x)
                    beam_w = 0.032 + 0.16 * torch.clamp(proj, min=0.0)
                    cone = (proj > 0.0).float() * torch.exp(-((perp / beam_w) ** 2)) * torch.exp(-torch.clamp(proj, min=0.0) * 1.05)
                    sp_total = sp_total + cone.unsqueeze(-1) * col
                img = img + sp_total * (0.28 + 0.48 * pulse + 0.25 * high_f) * float(spotlight_gain)

            # 7. Animated SMPL-Style SDF Dancing Figure Center-Stage (groove synced to beat)
            groove = math.sin(t_sec * 4.2)
            groove2 = math.cos(t_sec * 8.4)
            hip_x = 0.045 * groove
            bounce = -0.028 * pulse - 0.010 * abs(groove)
            hip_y = 0.08 + bounce
            sh_x = hip_x + 0.025 * math.sin(t_sec * 4.2 + 0.5)
            sh_y = hip_y - 0.155
            head_x = sh_x + 0.012 * groove
            head_y = sh_y - 0.058

            # Expressive arms raising on beats
            l_arm_lift = 0.07 + 0.11 * pulse + 0.04 * groove
            r_arm_lift = 0.07 + 0.11 * pulse - 0.04 * groove
            l_el_x, l_el_y = sh_x - 0.085, sh_y + 0.02 - 0.5 * l_arm_lift
            l_hd_x, l_hd_y = l_el_x - 0.055 - 0.02 * groove2, l_el_y - 0.075 - 0.5 * l_arm_lift
            r_el_x, r_el_y = sh_x + 0.085, sh_y + 0.02 - 0.5 * r_arm_lift
            r_hd_x, r_hd_y = r_el_x + 0.055 + 0.02 * groove2, r_el_y - 0.075 - 0.5 * r_arm_lift

            # Grooving legs planted on neon floor
            l_kn_x, l_kn_y = hip_x - 0.052 + 0.018 * groove, hip_y + 0.115
            l_ft_x, l_ft_y = hip_x - 0.068, 0.315
            r_kn_x, r_kn_y = hip_x + 0.052 + 0.018 * groove, hip_y + 0.115
            r_ft_x, r_ft_y = hip_x + 0.068, 0.315

            d_head = torch.sqrt((cx - head_x) ** 2 + (cy - head_y) ** 2 + 1e-9) - 0.036
            d_torso = _sdf_capsule(cx, cy, hip_x, hip_y, sh_x, sh_y, 0.042)
            d_l_ua = _sdf_capsule(cx, cy, sh_x - 0.028, sh_y + 0.01, l_el_x, l_el_y, 0.019)
            d_l_la = _sdf_capsule(cx, cy, l_el_x, l_el_y, l_hd_x, l_hd_y, 0.015)
            d_r_ua = _sdf_capsule(cx, cy, sh_x + 0.028, sh_y + 0.01, r_el_x, r_el_y, 0.019)
            d_r_la = _sdf_capsule(cx, cy, r_el_x, r_el_y, r_hd_x, r_hd_y, 0.015)
            d_l_ul = _sdf_capsule(cx, cy, hip_x - 0.022, hip_y + 0.01, l_kn_x, l_kn_y, 0.025)
            d_l_ll = _sdf_capsule(cx, cy, l_kn_x, l_kn_y, l_ft_x, l_ft_y, 0.019)
            d_r_ul = _sdf_capsule(cx, cy, hip_x + 0.022, hip_y + 0.01, r_kn_x, r_kn_y, 0.025)
            d_r_ll = _sdf_capsule(cx, cy, r_kn_x, r_kn_y, r_ft_x, r_ft_y, 0.019)

            d_body = d_head
            for seg_d in (d_torso, d_l_ua, d_l_la, d_r_ua, d_r_la, d_l_ul, d_l_ll, d_r_ul, d_r_ll):
                d_body = torch.minimum(d_body, seg_d)

            body_fill = torch.sigmoid(-d_body * 180.0)
            body_rim = torch.exp(-((d_body / 0.012) ** 2)) * (1.0 - body_fill * 0.45)
            body_aura = torch.exp(-(torch.clamp(d_body, min=0.0) / (0.045 + 0.03 * pulse)) ** 2)

            # Dark glossy cyber-suit interior with beat-synced neon chest/rim glow
            suit_col = torch.tensor([0.04, 0.04, 0.09], device=dev).view(1, 1, 3) + rim_col * (0.06 + 0.08 * pulse)
            img = img * (1.0 - body_fill.unsqueeze(-1) * 0.94) + body_fill.unsqueeze(-1) * suit_col
            img = img + body_rim.unsqueeze(-1) * rim_col * (1.35 + 0.95 * pulse)
            img = img + body_aura.unsqueeze(-1) * grid_b * (0.35 + 0.55 * pulse)

            # Floor neon shadow/ring under dancer's feet
            foot_ring_d = torch.sqrt(((cx - hip_x) * 1.4) ** 2 + ((cy - 0.32) * 5.2) ** 2 + 1e-8)
            foot_ring = torch.exp(-((foot_ring_d - (0.14 + 0.06 * pulse)) ** 2) / 0.0014) * floor_mask
            img = img + foot_ring.unsqueeze(-1) * grid_a * (0.9 + 1.1 * pulse)

            # 8. Beat-Reactive Floating Bokeh Particles
            px_cur = (part_x0 + 0.03 * torch.sin(t_sec * 1.5 + part_hue * 6.28)) % 1.0
            py_cur = (part_y0 - t_sec * part_spd) % 1.0
            part_layer = torch.zeros((h, w, 3), dtype=torch.float32, device=dev)
            # Vectorized chunk over 24 particles (tiny memory: [24, H, W] -> ~5M floats)
            dx_p = (xx.unsqueeze(0) - px_cur.view(-1, 1, 1)) * aspect
            dy_p = yy.unsqueeze(0) - py_cur.view(-1, 1, 1)
            r_p = part_rad.view(-1, 1, 1) * (0.85 + 0.45 * pulse)
            glow_p = torch.exp(-((dx_p * dx_p + dy_p * dy_p) / (r_p * r_p + 1e-6)))
            p_cols = (part_hue.view(-1, 1, 1, 1) * grid_a.unsqueeze(0) + (1.0 - part_hue.view(-1, 1, 1, 1)) * grid_b.unsqueeze(0))
            part_layer = torch.sum(glow_p.unsqueeze(-1) * p_cols, dim=0)
            img = img + part_layer * (0.28 + 0.42 * pulse)

            # 9. Multi-Scale GPU Bloom (bright-pass + downsample/upsample glow)
            if bloom > 0.0:
                bright = torch.clamp(img - 0.52, min=0.0)
                b_nchw = bright.permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]
                b1 = F.avg_pool2d(b_nchw, kernel_size=4, stride=4)
                b2 = F.avg_pool2d(b1, kernel_size=4, stride=4)
                up1 = F.interpolate(b1, size=(h, w), mode="bilinear", align_corners=False)
                up2 = F.interpolate(b2, size=(h, w), mode="bilinear", align_corners=False)
                bloom_rgb = (0.55 * up1 + 0.65 * up2).squeeze(0).permute(1, 2, 0)
                img = img + bloom_rgb * float(bloom) * (0.85 + 0.45 * pulse)

            # 10. Exposure + ACES Filmic Tone Map + Vignette + sRGB Gamma
            img = img * float(exposure) * (0.94 + 0.14 * pulse)
            img = _aces_filmic(img) * vignette
            img = torch.pow(torch.clamp(img, 0.0, 1.0), 1.0 / 2.2)

            u8 = torch.clamp(img * 255.0, 0.0, 255.0).to(torch.uint8).cpu().numpy()
            frames_out.append(np.ascontiguousarray(u8))

    return frames_out


# ---------------------------------------------------------------------------
# 4. Closed-Loop Audio + Visual + AV-Sync + MIT-AST + Vision Critic
# ---------------------------------------------------------------------------

def evaluate_audio_ast(
    wav_path: Path,
    *,
    device: str = "cuda:0",
    model_path: str = MODEL_AST,
    top_k: int = 5,
) -> dict[str, Any]:
    """Run local `MIT--ast-finetuned-audioset-10-10-0.4593` Audio Critic on GPU 0 (or CPU)."""
    assert_safe_media_path(wav_path)
    assert_safe_device(device)
    model_dir = Path(model_path)
    if not model_dir.exists():
        return {"ok": False, "skipped": True, "reason": f"AST model not found: {model_dir}"}

    t0 = time.perf_counter()
    samples, sr = _read_wav_mono_float32(wav_path)
    samples_16k = _resample_linear(samples, sr, 16000)
    if samples_16k.size == 0:
        return {"ok": False, "skipped": False, "reason": "Empty audio"}

    use_cuda = device == "cuda:0" and torch.cuda.is_available()
    dev = torch.device("cuda:0" if use_cuda else "cpu")

    from transformers import ASTForAudioClassification, AutoFeatureExtractor

    extractor = AutoFeatureExtractor.from_pretrained(str(model_dir), local_files_only=True)
    model = ASTForAudioClassification.from_pretrained(str(model_dir), local_files_only=True).to(dev).eval()

    inputs = extractor(samples_16k, sampling_rate=16000, return_tensors="pt")
    inputs = {k: v.to(dev) for k, v in inputs.items()}

    with torch.inference_mode():
        logits = model(**inputs).logits[0].float()
        probs = torch.sigmoid(logits)
        top_vals, top_idxs = torch.topk(probs, k=min(int(top_k), probs.numel()))

    id2label = model.config.id2label
    top_tags = [
        {"label": str(id2label[int(idx)]), "prob": round(float(val), 4)}
        for val, idx in zip(top_vals.cpu().tolist(), top_idxs.cpu().tolist())
    ]

    # Sum/max music-related probabilities across AudioSet labels
    music_keywords = ("music", "synth", "techno", "electronic", "beat", "drum", "bass", "disco", "hip hop", "trance", "dance", "pop", "rock", "instrument")
    noise_keywords = ("static", "white noise", "silence", "hum", "buzz", "distortion")
    music_prob = 0.0
    noise_prob = 0.0
    for idx_i, label in id2label.items():
        low = str(label).lower()
        p = float(probs[int(idx_i)].item())
        if any(k in low for k in music_keywords):
            music_prob = max(music_prob, p)
        if any(k in low for k in noise_keywords):
            noise_prob = max(noise_prob, p)

    del model, extractor, inputs, logits, probs
    if use_cuda:
        torch.cuda.empty_cache()

    return {
        "ok": True,
        "engine": "MIT-AST-AudioSet",
        "device": str(dev),
        "top_tags": top_tags,
        "music_prob": round(music_prob, 4),
        "noise_prob": round(noise_prob, 4),
        "eval_time_s": round(time.perf_counter() - t0, 3),
    }


def evaluate_visual_and_av_sync(
    frames_u8: Sequence[np.ndarray],
    beat_env: np.ndarray,
) -> dict[str, Any]:
    """Deterministic visual quality + audio-visual beat-sync correlation critic."""
    if not frames_u8:
        raise ValueError("frames_u8 must be non-empty")

    n = len(frames_u8)
    luma_series = np.zeros((n,), dtype=np.float32)
    motion_series = np.zeros((n,), dtype=np.float32)
    sat_series = np.zeros((n,), dtype=np.float32)
    contrast_series = np.zeros((n,), dtype=np.float32)
    edge_series = np.zeros((n,), dtype=np.float32)

    prev_luma: np.ndarray | None = None
    for i, fr in enumerate(frames_u8):
        f = fr.astype(np.float32) / 255.0
        luma = 0.2126 * f[:, :, 0] + 0.7152 * f[:, :, 1] + 0.0722 * f[:, :, 2]
        luma_series[i] = float(np.mean(luma))
        contrast_series[i] = float(np.percentile(luma, 95) - np.percentile(luma, 5))

        c_max = np.max(f, axis=2)
        c_min = np.min(f, axis=2)
        sat = np.where(c_max > 1e-4, (c_max - c_min) / np.maximum(c_max, 1e-4), 0.0)
        sat_series[i] = float(np.mean(sat))

        # Spatial detail (Sobel-like finite gradient magnitude)
        gx = np.abs(luma[:, 1:] - luma[:, :-1]).mean()
        gy = np.abs(luma[1:, :] - luma[:-1, :]).mean()
        edge_series[i] = float(gx + gy)

        if prev_luma is not None:
            motion_series[i] = float(np.mean(np.abs(luma - prev_luma)))
        prev_luma = luma

    # Exact Pearson correlation between audio beat_env and visual energy (luma)
    def _pearson(a: np.ndarray, b: np.ndarray) -> float:
        if a.size < 3 or b.size < 3:
            return 0.0
        a0 = a - float(np.mean(a))
        b0 = b - float(np.mean(b))
        denom = float(np.sqrt(np.sum(a0 * a0) * np.sum(b0 * b0)))
        if denom < 1e-8:
            return 0.0
        return float(np.clip(np.sum(a0 * b0) / denom, -1.0, 1.0))

    b_arr = np.asarray(beat_env[:n], dtype=np.float32)
    av_luma_corr = _pearson(b_arr, luma_series)
    av_motion_corr = _pearson(b_arr[1:], motion_series[1:]) if n > 3 else 0.0
    av_sync_corr = max(av_luma_corr, 0.7 * av_luma_corr + 0.3 * av_motion_corr)

    return {
        "mean_luma": round(float(np.mean(luma_series)), 4),
        "mean_contrast": round(float(np.mean(contrast_series)), 4),
        "mean_saturation": round(float(np.mean(sat_series)), 4),
        "mean_spatial_detail": round(float(np.mean(edge_series)), 4),
        "mean_motion": round(float(np.mean(motion_series[1:])) if n > 1 else 0.0, 4),
        "av_luma_corr": round(av_luma_corr, 4),
        "av_motion_corr": round(av_motion_corr, 4),
        "av_sync_corr": round(av_sync_corr, 4),
    }


def query_vision_critic_ollama(
    contact_sheet_png: Path,
    mel_png: Path | None,
    *,
    ollama_url: str = "http://127.0.0.1:11434/api/chat",
    model: str = "qwen2.5vl:7b",
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Optional Multimodal Vision Critic query against local/MegaPC Ollama (qwen2.5vl:7b / gemma4:e4b)."""
    assert_safe_device(ollama_url)
    images_b64 = [base64.b64encode(contact_sheet_png.read_bytes()).decode("ascii")]
    if mel_png is not None and mel_png.exists():
        images_b64.append(base64.b64encode(mel_png.read_bytes()).decode("ascii"))
    payload = {
        "model": model,
        "stream": False,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Rate this 2x2 music video keyframe contact sheet (and audio spectrogram if attached) "
                    "as JSON with keys: visual_score (0-10), composition_ok (bool), exposure_note (str), "
                    "and one concrete improvement."
                ),
                "images": images_b64,
            }
        ],
    }
    req = urllib.request.Request(
        ollama_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
        content = ((body.get("message") or {}).get("content")) or ""
        return {"ok": True, "model": model, "url": ollama_url, "response": content[:1200]}
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        return {"ok": False, "model": model, "url": ollama_url, "error": str(exc)}


def compute_closed_loop_critic(
    audio_dsp: dict[str, float],
    visual: dict[str, Any],
    ast_res: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fuse Audio DSP + MIT-AST + Visual + AV-Sync metrics into a 0-10 score & typed DiagTuples."""
    diags: list[dict[str, Any]] = []

    # 1. Visual exposure & contrast (target mean_luma in [0.18, 0.56], contrast >= 0.45)
    luma = float(visual["mean_luma"])
    contrast = float(visual["mean_contrast"])
    sat = float(visual["mean_saturation"])
    detail = float(visual["mean_spatial_detail"])
    av_corr = float(visual["av_sync_corr"])

    v_score = 10.0
    if luma < 0.16:
        v_score -= min(3.0, (0.16 - luma) * 18.0)
        diags.append({"code": "UNDEREXPOSED", "severity": "warn", "value": luma, "action": "increase_exposure"})
    elif luma > 0.62:
        v_score -= min(3.0, (luma - 0.62) * 14.0)
        diags.append({"code": "OVEREXPOSED", "severity": "warn", "value": luma, "action": "decrease_exposure"})

    if contrast < 0.40:
        v_score -= min(2.5, (0.40 - contrast) * 7.0)
        diags.append({"code": "LOW_CONTRAST", "severity": "warn", "value": contrast, "action": "increase_bloom"})

    if sat < 0.28:
        v_score -= min(1.5, (0.28 - sat) * 6.0)
        diags.append({"code": "LOW_SATURATION", "severity": "warn", "value": sat, "action": "increase_spotlight"})

    if detail < 0.015:
        v_score -= 1.5
        diags.append({"code": "LOW_SPATIAL_DETAIL", "severity": "warn", "value": detail, "action": "none"})

    # 2. AV Beat-Sync Score (0-10)
    av_score = float(np.clip((av_corr + 0.15) / 0.90 * 10.0, 0.0, 10.0))
    if av_corr < 0.55:
        diags.append({"code": "LOW_AV_SYNC", "severity": "warn", "value": av_corr, "action": "increase_beat_gain"})

    # 3. Audio Quality Score (0-10)
    rms_db = float(audio_dsp["rms_db"])
    clip = float(audio_dsp["clipping_ratio"])
    a_score = 10.0
    if rms_db < -30.0:
        a_score -= 3.0
        diags.append({"code": "AUDIO_TOO_QUIET", "severity": "warn", "value": rms_db, "action": "normalize"})
    elif rms_db > -5.5:
        a_score -= 1.5
        diags.append({"code": "AUDIO_OVERCOMPRESSED", "severity": "warn", "value": rms_db, "action": "normalize"})
    if clip > 0.005:
        a_score -= min(4.0, clip * 80.0)
        diags.append({"code": "AUDIO_CLIPPING", "severity": "error", "value": clip, "action": "limit"})

    if ast_res and ast_res.get("ok"):
        mp = float(ast_res.get("music_prob", 0.0))
        np_p = float(ast_res.get("noise_prob", 0.0))
        if mp < 0.15:
            a_score -= 2.0
            diags.append({"code": "AST_LOW_MUSIC_PROB", "severity": "warn", "value": mp, "action": "check_prompt"})
        if np_p > 0.40:
            a_score -= 1.5
            diags.append({"code": "AST_NOISE_DETECTED", "severity": "warn", "value": np_p, "action": "check_audio"})

    v_score = round(float(np.clip(v_score, 0.0, 10.0)), 2)
    av_score = round(float(np.clip(av_score, 0.0, 10.0)), 2)
    a_score = round(float(np.clip(a_score, 0.0, 10.0)), 2)
    overall = round(0.45 * v_score + 0.30 * av_score + 0.25 * a_score, 2)

    return {
        "overall_score": overall,
        "visual_score": v_score,
        "av_sync_score": av_score,
        "audio_score": a_score,
        "diag_tuples": diags,
    }


# ---------------------------------------------------------------------------
# 5. End-to-End Closed-Loop Pipeline Entrypoint
# ---------------------------------------------------------------------------

def render_cinema_music_video(
    *,
    prompt: str = "upbeat neon cyberpunk synthwave electronic dance track, punchy kick drum, shimmering arpeggio, 124 bpm",
    title: str = "cereworld_cinema_mv",
    out_dir: Path = DEFAULT_MEDIA_DIR,
    duration_s: float = 5.0,
    fps: int = DEFAULT_FPS,
    width: int = DEFAULT_W,
    height: int = DEFAULT_H,
    bpm: float = 124.0,
    style: str = "cyberpunk",
    audio_mode: str = "musicgen",
    audio_wav: Path | None = None,
    device: str = "cuda:0",
    codec: str = "libx264",
    use_ast_critic: bool = True,
    max_iters: int = 2,
    vision_critic_url: str | None = None,
    vision_critic_model: str = "qwen2.5vl:7b",
    seed: int = 42,
) -> dict[str, Any]:
    """Generate audio, render GPU cinema video with closed-loop critic refinement, and export MP4 + diagnostics."""
    assert_safe_media_path(out_dir)
    assert_safe_device(device)
    if audio_wav is not None:
        assert_safe_media_path(audio_wav)

    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = _sanitize_slug(title)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    stem = f"cereworld_cinema_{slug}_{ts}"

    out_mp4 = out_dir / f"{stem}.mp4"
    out_contact = out_dir / f"{stem}_contact.png"
    out_mel = out_dir / f"{stem}_mel.png"
    assert_safe_media_path(out_mp4)
    assert_safe_media_path(out_contact)
    assert_safe_media_path(out_mel)

    n_frames = max(4, int(round(float(duration_s) * int(fps))))

    with tempfile.TemporaryDirectory(prefix="cereworld_cinema_") as tmp:
        tmp_dir = Path(tmp)
        if audio_wav is not None and audio_wav.exists():
            wav_path = audio_wav
            audio_info: dict[str, Any] = {"ok": True, "engine": "external_wav", "out_wav": str(wav_path)}
        elif audio_mode == "musicgen" and Path(MODEL_MUSICGEN).exists():
            wav_path = tmp_dir / "musicgen.wav"
            audio_info = generate_musicgen_wav(
                prompt=prompt,
                out_wav=wav_path,
                duration_s=duration_s,
                device=device,
                seed=seed,
            )
        else:
            wav_path = tmp_dir / "synth.wav"
            synthesize_demo_music_wav(wav_path, duration_s=duration_s, bpm=bpm)
            audio_info = {"ok": True, "engine": "synth", "out_wav": str(wav_path), "bpm": float(bpm)}

        # Extract 32-band FFT + beat envelope + DSP audio metrics
        bands, beat_env, audio_dsp = extract_audio_fft_bands(wav_path, n_frames=n_frames, n_bands=N_BANDS)

        # Neural Audio Critic (MIT-AST) if enabled
        ast_res: dict[str, Any] | None = None
        if use_ast_critic:
            ast_res = evaluate_audio_ast(wav_path, device=device)

        # Closed-loop render + visual/AV critic refinement
        exposure = 1.18
        bloom = 0.55
        beat_gain = 1.05
        spotlight_gain = 1.0

        best_frames: list[np.ndarray] | None = None
        best_critic: dict[str, Any] | None = None
        best_visual: dict[str, Any] | None = None
        best_params: dict[str, float] = {}
        history: list[dict[str, Any]] = []

        for it in range(1, max(1, int(max_iters)) + 1):
            t_r = time.perf_counter()
            frames = render_cinema_gpu_frames(
                bands,
                beat_env,
                width=width,
                height=height,
                fps=fps,
                device=device,
                style=style,
                exposure=exposure,
                bloom=bloom,
                beat_gain=beat_gain,
                spotlight_gain=spotlight_gain,
            )
            render_s = round(time.perf_counter() - t_r, 3)
            visual = evaluate_visual_and_av_sync(frames, beat_env)
            critic = compute_closed_loop_critic(audio_dsp, visual, ast_res)

            cur_params = {
                "exposure": round(exposure, 3),
                "bloom": round(bloom, 3),
                "beat_gain": round(beat_gain, 3),
                "spotlight_gain": round(spotlight_gain, 3),
            }
            history.append({
                "iter": it,
                "render_time_s": render_s,
                "params": cur_params,
                "visual": visual,
                "critic": critic,
            })

            if best_critic is None or critic["overall_score"] >= best_critic["overall_score"]:
                best_frames = frames
                best_critic = critic
                best_visual = visual
                best_params = cur_params

            # Early stop if clean pass (>= 8.8 and zero fixable visual DiagTuples)
            actions = {d["action"] for d in critic["diag_tuples"]}
            fixable = actions & {"increase_exposure", "decrease_exposure", "increase_bloom", "increase_beat_gain", "increase_spotlight"}
            if not fixable and critic["overall_score"] >= 8.8:
                break

            # Apply typed DiagTuple closed-loop fixes for next pass
            if "increase_exposure" in actions:
                exposure = min(2.0, exposure * 1.28)
            if "decrease_exposure" in actions:
                exposure = max(0.65, exposure * 0.80)
            if "increase_bloom" in actions:
                bloom = min(1.10, bloom + 0.22)
            if "increase_beat_gain" in actions:
                beat_gain = min(2.20, beat_gain * 1.45)
            if "increase_spotlight" in actions:
                spotlight_gain = min(1.80, spotlight_gain + 0.35)
            if not fixable:
                # Mild contrast + beat polish if below 8.8
                exposure = min(1.65, exposure * 1.08)
                beat_gain = min(1.85, beat_gain * 1.20)

        assert best_frames is not None and best_critic is not None and best_visual is not None

        # Export final MP4 + 2x2 contact sheet + Mel-spectrogram
        mp4_meta = export_mp4(best_frames, out_mp4, fps=fps, audio_wav=wav_path, codec=codec)
        streams = probe_media_streams(out_mp4)
        contact_meta = save_contact_sheet_png(best_frames, beat_env, out_contact)
        mel_meta = save_mel_spectrogram_png(bands, beat_env, out_mel)

        vision_llm_res: dict[str, Any] | None = None
        if vision_critic_url:
            vision_llm_res = query_vision_critic_ollama(
                out_contact,
                out_mel,
                ollama_url=vision_critic_url,
                model=vision_critic_model,
            )

    return {
        "schema": SCHEMA,
        "ok": True,
        "prompt": prompt,
        "style": style,
        "device": device,
        "filename": out_mp4.name,
        "media": mp4_meta,
        "streams": streams,
        "contact_sheet": contact_meta,
        "mel_spectrogram": mel_meta,
        "audio": audio_info,
        "audio_dsp": audio_dsp,
        "audio_ast_critic": ast_res,
        "visual_metrics": best_visual,
        "critic": best_critic,
        "vision_llm_critic": vision_llm_res,
        "best_params": best_params,
        "iterations": len(history),
        "history": history,
        "total_time_s": round(time.perf_counter() - t0, 3),
    }


# ---------------------------------------------------------------------------
# 6. Deterministic Self-Test (WrongAcc == 0) + CLI
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    """Verify GPU-1 safety guards, DSP FFT, GPU cinema shader, closed-loop critic, and MP4/PNG export."""
    checks: dict[str, bool] = {}

    # 1. GPU-1 safety refusal
    refused = False
    try:
        assert_safe_device("cuda:1")
    except MediaSafetyError:
        refused = True
    checks["gpu1_device_refused"] = refused

    refused_t4 = False
    try:
        assert_safe_device("http://127.0.0.1:18307/api")
    except MediaSafetyError:
        refused_t4 = True
    checks["gpu1_port_refused"] = refused_t4

    # 2. Fast end-to-end cinema pipeline on cuda:0 (or cpu) with synth audio (no slow model load in unit test)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    with tempfile.TemporaryDirectory(prefix="cereworld_cinema_test_") as tmp:
        res = render_cinema_music_video(
            prompt="self test neon beat",
            title="selftest",
            out_dir=Path(tmp),
            duration_s=1.0,
            fps=12,
            width=320,
            height=180,
            bpm=120.0,
            style="cyberpunk",
            audio_mode="synth",
            device=dev,
            codec="libx264",
            use_ast_critic=False,
            max_iters=2,
        )
        checks["render_ok"] = bool(res["ok"])
        checks["mp4_exists"] = Path(res["media"]["path"]).exists() and res["media"]["bytes"] > 5000
        checks["has_video_and_audio"] = ("video" in res["streams"]) and ("audio" in res["streams"])
        checks["contact_sheet_exists"] = Path(res["contact_sheet"]["path"]).exists() and res["contact_sheet"]["bytes"] > 2000
        checks["mel_png_exists"] = Path(res["mel_spectrogram"]["path"]).exists() and res["mel_spectrogram"]["bytes"] > 1000
        checks["score_healthy"] = float(res["critic"]["overall_score"]) >= 7.0
        checks["av_sync_positive"] = float(res["visual_metrics"]["av_sync_corr"]) > 0.20

    wrong_acc = sum(1 for v in checks.values() if not v)
    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "device_used": dev,
        "checks": checks,
        "sample_score": res["critic"]["overall_score"],
        "sample_av_sync": res["visual_metrics"]["av_sync_corr"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CereWorld Cinema Music Video Pipeline (GPU 0 only)")
    ap.add_argument("--self-test", action="store_true", help="Run fast deterministic self-test")
    ap.add_argument("--prompt", default="upbeat neon cyberpunk synthwave electronic dance track, punchy kick drum, shimmering arpeggio, 124 bpm")
    ap.add_argument("--title", default="cereworld_cinema_mv")
    ap.add_argument("--out-dir", default=str(DEFAULT_MEDIA_DIR))
    ap.add_argument("--duration-s", type=float, default=5.0)
    ap.add_argument("--fps", type=int, default=DEFAULT_FPS)
    ap.add_argument("--width", type=int, default=DEFAULT_W)
    ap.add_argument("--height", type=int, default=DEFAULT_H)
    ap.add_argument("--bpm", type=float, default=124.0)
    ap.add_argument("--style", default="cyberpunk", choices=sorted(_PALETTES.keys()))
    ap.add_argument("--audio-mode", default="musicgen", choices=["musicgen", "synth"])
    ap.add_argument("--audio-wav", default="")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--codec", default="libx264", choices=["libx264", "h264_nvenc"])
    ap.add_argument("--no-ast-critic", action="store_true")
    ap.add_argument("--max-iters", type=int, default=2)
    ap.add_argument("--vision-critic-url", default="")
    ap.add_argument("--vision-critic-model", default="qwen2.5vl:7b")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    if args.self_test:
        out = run_self_test()
        print(json.dumps(out, indent=2))
        return 0 if out["self_test_pass"] else 1

    out = render_cinema_music_video(
        prompt=args.prompt,
        title=args.title,
        out_dir=Path(args.out_dir),
        duration_s=args.duration_s,
        fps=args.fps,
        width=args.width,
        height=args.height,
        bpm=args.bpm,
        style=args.style,
        audio_mode=args.audio_mode,
        audio_wav=Path(args.audio_wav) if args.audio_wav else None,
        device=args.device,
        codec=args.codec,
        use_ast_critic=not args.no_ast_critic,
        max_iters=args.max_iters,
        vision_critic_url=args.vision_critic_url or None,
        vision_critic_model=args.vision_critic_model,
        seed=args.seed,
    )
    print(json.dumps(out, indent=2))
    return 0 if out.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
