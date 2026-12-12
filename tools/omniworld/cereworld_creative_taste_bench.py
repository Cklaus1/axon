#!/usr/bin/env python3
"""CereWorld Honest 7-Pillar Creative Taste Benchmark + Blind Pairwise Elo A/B Arena.

Evaluates genuine perceptual & creative taste strictly on GPU 0 / CPU (never touches GPU 1
or frozen baselines) using real local NAS neural judges + acoustic DSP + live Chrome probes:

  1. Music Taste (20 pts): GPU-0 `laion/larger_clap_general` aesthetic margin +
     `MIT/ast-finetuned-audioset` instrument/music classification + 4-zone musical
     distinctness + seamless loop & peak-safe loudness DSP on the 4 MusicGen zone WAVs.
  2. Sound FX Taste (20 pts): GPU-0 CLAP semantic match margin + AudioSet event tagging +
     crisp transient attack & broadband spectral richness DSP + live +/-8% pitch variation.
  3. Voice Taste (15 pts): Live Kokoro-82M `af_heart` WAV + GPU-0 CLAP naturalness margin +
     AudioSet Speech verification + acoustic SNR/prosody expressiveness DSP.
  4. Visual Taste & Saliency (15 pts): GPU-0 `facebook/dinov2-large` 4-shot semantic
     diversity + Nintendo-style focal landmark saliency + HSV palette & contrast discipline.
  5. Audio Mix & Ducking Taste (10 pts): Live Chrome `-6 dB` auto-ducking verification on
     portrait/fanfare + real mixed Voice + ducked-BGM Speech-to-Music SNR & zero mix clipping.
  6. Writing & Anti-AI-Slop Taste (10 pts): Live Mel dialogue + RPG campaign quests/lore
     checked for zero chatbot clichés, punchy cadence & lexical distinctness.
  7. Kinesthetic Game-Feel & UI Tactile Taste (10 pts): Live Chrome 50ms crit hitstop,
     organic SFX pitch variation, eased CSS transitions & zero console errors.

Plus a Persistent Blind Pairwise Elo A/B Arena (`elo_ladder.json`) calibrated against
Frozen Bronze (1200) / Silver (1500) / Gold (1800) Reference Anchors in:
  `/var/lib/axon-forge/benchmarks/reference_anchors/{visuals,music,sfx,voices}/`
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = ("cuda:1", "gpu1", "gpu-1", "cere-t4", "prod-t4", ":18307", ":18308")
FROZEN_BASELINES: frozenset[str] = frozenset(
    {"axon_tools_perf_baseline.json", "trainbench_baseline.json", "trainbench_track_b_baseline.json"}
)

DEFAULT_BASE_URL = "http://127.0.0.1:18496"
DEFAULT_MEDIA_DIR = Path("/var/lib/axon-forge/media")
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/benchmarks/gameworldbench/creative_taste_v1")
DEFAULT_ANCHORS_DIR = Path("/var/lib/axon-forge/benchmarks/reference_anchors")
DEFAULT_VENV_PY = Path("/opt/cere-layerb-venv/bin/python")
CLAP_DIR = Path("/mnt/nas/Models/hf-research/laion--larger_clap_general")
AST_DIR = Path("/mnt/nas/Models/hf-research/MIT--ast-finetuned-audioset-10-10-0.4593")
DINOV2_DIR = Path("/mnt/nas/Models/hf-research/facebook--dinov2-large")

ELO_K = 32.0
BRONZE_ELO = 1200.0
SILVER_ELO = 1500.0
GOLD_ELO = 1800.0

AI_SLOP_CLICHES: tuple[str, ...] = (
    "certainly!",
    "as an ai",
    "i'd be happy to",
    "delve into",
    "embark on an exciting",
    "tapestry of",
    "here is your response",
    "i cannot assist",
)

MUSIC_EVAL_PROMPTS: dict[str, str] = {
    "bgm_sanctum": "lush fantasy RPG orchestral sanctuary soundtrack with warm strings harp and flute, studio quality",
    "bgm_observatory": "ethereal cosmic starlight ambient game soundtrack with celesta and warm synthesizer pads, studio quality",
    "bgm_bazaar": "warm medieval fantasy marketplace acoustic music with lute guitar and light hand drum, studio quality",
    "bgm_arena": "epic heroic fantasy boss battle orchestral soundtrack with war drums brass horns and cello, studio quality",
}
MUSIC_NEG_PROMPT = "harsh retro 8-bit square wave oscillator beep, noisy static distortion, harsh buzzing tone"

SFX_EVAL_PROMPTS: dict[str, str] = {
    "sfx_sword_slash": "crisp steel sword slash whoosh metallic blade impact sound effect",
    "sfx_spell_cast": "magical sparkling arcane spell cast crystal chime swoosh sound effect",
    "sfx_chest_open": "medieval wooden treasure chest opening with golden chime sparkle sound effect",
    "sfx_level_up": "heroic fantasy RPG victory level up brass and bell fanfare chime",
    "sfx_car_rev": "deep powerful V8 sports car engine revving and accelerating exhaust sound effect",
}
SFX_NEG_PROMPT = "flat monotonous continuous single sine wave test beep tone"

VOICE_POS_PROMPT = "warm natural expressive young woman speaking clearly into a studio microphone"
VOICE_NEG_PROMPT = "robotic metallic distorted choppy synthetic computer voice with static"


class TasteBenchSafetyError(ValueError):
    """Raised when a forbidden GPU-1 endpoint/device or frozen baseline path is passed."""


def assert_safe_target(value: str | Path) -> str:
    s = str(value)
    low = s.lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise TasteBenchSafetyError(f"Refusing forbidden GPU-1 target {s!r}")
    if Path(s).name in FROZEN_BASELINES:
        raise TasteBenchSafetyError(f"Refusing frozen baseline target {s!r}")
    return s


# ---------------------------------------------------------------------------
# Elo Arena & Frozen Reference Anchors
# ---------------------------------------------------------------------------

def expected_elo_score(ra: float, rb: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))


def update_elo(ra: float, rb: float, sa: float, k: float = ELO_K) -> tuple[float, float]:
    ea = expected_elo_score(ra, rb)
    return round(ra + k * (sa - ea), 2), round(rb + k * ((1.0 - sa) - (1.0 - ea)), 2)


def run_blind_ab_match(
    *,
    domain: str,
    challenger_id: str,
    challenger_score: float,
    anchor_id: str,
    anchor_score: float,
    challenger_elo: float,
    anchor_elo: float,
    anchor_frozen: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Run a blind position-randomized A/B match and compute Elo delta."""
    rng = random.Random(seed)
    swap = bool(rng.randint(0, 1))
    if swap:
        slot_a, slot_b = (anchor_id, anchor_score), (challenger_id, challenger_score)
    else:
        slot_a, slot_b = (challenger_id, challenger_score), (anchor_id, anchor_score)

    diff = slot_a[1] - slot_b[1]
    if abs(diff) < 1e-4:
        win_a = 0.5
    else:
        win_a = 1.0 if diff > 0 else 0.0

    sa_challenger = (1.0 - win_a) if swap else win_a
    new_c_elo, new_a_elo = update_elo(challenger_elo, anchor_elo, sa_challenger)
    if anchor_frozen:
        new_a_elo = anchor_elo
    return {
        "domain": domain,
        "blind_slot_a": slot_a[0],
        "blind_slot_b": slot_b[0],
        "challenger_id": challenger_id,
        "anchor_id": anchor_id,
        "challenger_metric": round(challenger_score, 4),
        "anchor_metric": round(anchor_score, 4),
        "margin": round(challenger_score - anchor_score, 4),
        "challenger_won": sa_challenger > 0.5,
        "outcome": "WIN" if sa_challenger > 0.5 else ("DRAW" if sa_challenger == 0.5 else "LOSS"),
        "challenger_elo_before": round(challenger_elo, 2),
        "challenger_elo_after": new_c_elo,
        "anchor_elo": new_a_elo,
        "anchor_frozen": anchor_frozen,
    }


def ensure_reference_anchors_dir(anchors_dir: Path = DEFAULT_ANCHORS_DIR) -> dict[str, list[str]]:
    """Ensure drop-in Bronze/Silver/Gold Reference Anchor folders exist and return user Gold files."""
    assert_safe_target(anchors_dir)
    found: dict[str, list[str]] = {}
    for sub in ("visuals", "music", "sfx", "voices", "hud", "combat_vfx", "mobile_hud", "char_creator"):
        d = anchors_dir / sub
        d.mkdir(parents=True, exist_ok=True)
        found[sub] = sorted(
            str(p)
            for p in d.iterdir()
            if p.is_file()
            and not p.name.startswith(".")
            and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".wav", ".ogg", ".mp3"}
        )
    readme = anchors_dir / "README.md"
    if not readme.exists():
        readme.write_text(
            "# CereWorld Frozen Reference Anchors (Gold 1800 Elo Calibrators)\n\n"
            "Drop reference screenshots, HUD captures, combat VFX bursts, or audio clips from North Star games\n"
            "(Genshin Impact, World of Warcraft Dragonflight, Zelda: TotK, Valheim, Rocket League, Elden Ring, Hades)\n"
            "into the subfolders below:\n\n"
            "- `visuals/`: `.png` / `.jpg` reference screenshots\n"
            "- `hud/`: `.png` / `.jpg` live-HUD gameplay screenshots\n"
            "- `combat_vfx/<slug>/frame_{1..4}.jpg`: 4-frame combat VFX & animation bursts\n"
            "- `music/`: `.wav` / `.ogg` / `.mp3` zone OST references\n"
            "- `sfx/`: `.wav` / `.ogg` / `.mp3` combat/vehicle SFX references\n"
            "- `voices/`: `.wav` / `.ogg` / `.mp3` voice acting references\n\n"
            "`cereworld_creative_taste_bench.py` automatically loads any files placed here\n"
            "as frozen 1800-Elo Gold calibrators in the Blind Pairwise Elo Arena.\n",
            encoding="utf-8",
        )
    return found


def discover_combat_vfx_bursts(anchors_dir: Path = DEFAULT_ANCHORS_DIR) -> dict[str, list[str]]:
    """Return mapping of slug -> sorted 4-frame burst image paths under reference_anchors/combat_vfx/."""
    assert_safe_target(anchors_dir)
    root = anchors_dir / "combat_vfx"
    bursts: dict[str, list[str]] = {}
    if not root.exists():
        return bursts
    for sub in sorted(root.iterdir()):
        if not sub.is_dir() or sub.name.startswith("."):
            continue
        frames = sorted(
            str(p)
            for p in sub.iterdir()
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
        )
        if len(frames) >= 2:
            bursts[sub.name] = frames[:4]
    return bursts


# ---------------------------------------------------------------------------
# Acoustic DSP, Mix Ducking, Writing & Palette Utilities (CPU)
# ---------------------------------------------------------------------------

def read_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    if nch > 1:
        arr = arr.reshape(-1, nch).mean(axis=1)
    return arr, int(sr)


def compute_audio_dsp(arr: np.ndarray, sr: int) -> dict[str, float]:
    x = np.asarray(arr, dtype=np.float32).reshape(-1)
    if x.size < 32:
        return {"duration_s": 0.0, "peak_dbfs": -99.0, "rms_dbfs": -99.0, "loop_jump": 1.0, "attack_ms": 999.0, "spectral_spread_hz": 0.0, "zcr_std": 0.0}
    peak = float(np.max(np.abs(x)) + 1e-9)
    rms = float(np.sqrt(np.mean(x * x)) + 1e-9)
    peak_dbfs = round(20.0 * math.log10(peak), 2)
    rms_dbfs = round(20.0 * math.log10(rms), 2)
    loop_jump = round(abs(float(x[0]) - float(x[-1])), 4)

    # Crisp transient attack time (from first 10% peak threshold to 80% peak threshold)
    abs_x = np.abs(x)
    idx10 = int(np.argmax(abs_x >= 0.10 * peak))
    idx80 = int(np.argmax(abs_x >= 0.80 * peak))
    attack_ms = round(max(0.5, (max(0, idx80 - idx10) / float(sr)) * 1000.0), 2)

    # Broadband spectral spread (Hz)
    nfft = min(len(x), 65536)
    spec = np.abs(np.fft.rfft(x[:nfft] * np.hanning(nfft))) + 1e-12
    freqs = np.fft.rfftfreq(nfft, d=1.0 / sr)
    p = spec / float(np.sum(spec))
    centroid = float(np.sum(freqs * p))
    spread = float(np.sqrt(np.sum(((freqs - centroid) ** 2) * p)))

    # Frame-level zero-crossing variation (prosody / dynamic texture proxy)
    win = max(256, sr // 40)
    nframes = max(1, len(x) // win)
    zcrs = []
    for i in range(min(nframes, 200)):
        seg = x[i * win : (i + 1) * win]
        if seg.size > 4:
            zcrs.append(float(np.mean(seg[:-1] * seg[1:] < 0)))
    zcr_std = round(float(np.std(zcrs)) if len(zcrs) > 1 else 0.0, 5)
    return {
        "duration_s": round(len(x) / float(sr), 2),
        "peak_dbfs": peak_dbfs,
        "rms_dbfs": rms_dbfs,
        "loop_jump": loop_jump,
        "attack_ms": attack_ms,
        "spectral_spread_hz": round(spread, 1),
        "zcr_std": zcr_std,
    }


def simulate_ducked_mix(
    voice_wav: np.ndarray,
    voice_sr: int,
    bgm_wav: np.ndarray,
    bgm_sr: int,
    duck_db: float = -11.0,
    bgm_base_gain: float = 0.32,
) -> dict[str, float]:
    """Mix voice over ducked BGM (-11 dB) and measure true Speech-to-Music SNR & peak headroom."""
    v = np.asarray(voice_wav, dtype=np.float32).reshape(-1)
    b = np.asarray(bgm_wav, dtype=np.float32).reshape(-1)
    if bgm_sr != voice_sr and b.size > 16:
        idx = np.linspace(0, b.size - 1, int(round(b.size * (voice_sr / float(bgm_sr))))).astype(np.int64)
        b = b[idx]
    n = min(v.size, b.size)
    if n < 64:
        return {"speech_to_bgm_snr_db": 0.0, "mix_peak_dbfs": 0.0, "clipping_free": False}
    v_seg = v[:n]
    # Trim leading/trailing silence on voice when measuring active speech RMS
    v_peak = float(np.max(np.abs(v_seg)) + 1e-9)
    active = v_seg[np.abs(v_seg) >= 0.04 * v_peak]
    v_rms = float(np.sqrt(np.mean(active * active)) + 1e-9) if active.size > 64 else float(np.sqrt(np.mean(v_seg * v_seg)) + 1e-9)
    bgm_ducked = b[:n] * float(bgm_base_gain) * (10.0 ** (duck_db / 20.0))
    b_rms = float(np.sqrt(np.mean(bgm_ducked * bgm_ducked)) + 1e-9)
    snr_db = round(20.0 * math.log10(v_rms / b_rms), 2)
    mix = v_seg * 0.85 + bgm_ducked
    mix_peak = round(20.0 * math.log10(float(np.max(np.abs(mix)) + 1e-9)), 2)
    return {
        "speech_to_bgm_snr_db": snr_db,
        "mix_peak_dbfs": mix_peak,
        "clipping_free": mix_peak <= -0.5,
    }


def synth_bronze_anchors(tmp_dir: Path, sr: int = 32000) -> tuple[Path, Path]:
    """Synthesize our exact old WebAudio oscillator BGM & sawtooth SFX beep as Bronze (1200 Elo) anchors."""
    # 1. Old WebAudio C-Lydian sine scale oscillator loop (6s)
    dur_bgm = 6.0
    n = int(sr * dur_bgm)
    t = np.linspace(0.0, dur_bgm, n, endpoint=False, dtype=np.float32)
    notes = [261.6, 329.6, 392.0, 493.9, 587.3, 493.9, 392.0, 329.6]
    step_s = 0.68
    bgm = np.zeros(n, dtype=np.float32)
    for i, hz in enumerate(notes * 2):
        s0 = int(i * step_s * sr)
        s1 = min(n, int((i + 1) * step_s * sr))
        if s0 >= n:
            break
        lt = np.linspace(0.0, (s1 - s0) / float(sr), s1 - s0, endpoint=False, dtype=np.float32)
        bgm[s0:s1] = 0.25 * np.sin(2.0 * math.pi * hz * lt) * np.exp(-lt * 4.5)
    bgm_p = tmp_dir / "bronze_old_webaudio_bgm.wav"
    _write_wav(bgm_p, bgm, sr)

    # 2. Old WebAudio sawtooth frequency-sweep sword beep (0.18s)
    n2 = int(sr * 0.22)
    t2 = np.linspace(0.0, 0.22, n2, endpoint=False, dtype=np.float32)
    f = 520.0 * np.exp(-t2 * 9.0)
    ph = np.cumsum(f) / sr
    saw = (2.0 * (ph - np.floor(ph + 0.5))).astype(np.float32) * 0.35 * np.exp(-t2 * 18.0)
    sfx_p = tmp_dir / "bronze_old_sawtooth_sfx.wav"
    _write_wav(sfx_p, saw, sr)
    return bgm_p, sfx_p


def _write_wav(path: Path, arr: np.ndarray, sr: int) -> None:
    pcm = (np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def evaluate_palette_harmony(image_paths: list[Path]) -> dict[str, float]:
    """Compute HSV saturation balance, dynamic contrast & highlight/shadow clipping across screenshots."""
    sats, contrasts, clips = [], [], []
    for p in image_paths:
        if not p.exists():
            continue
        with Image.open(p) as im:
            rgb = np.asarray(im.convert("RGB").resize((360, 225)), dtype=np.float32) / 255.0
            hsv = np.asarray(im.convert("HSV").resize((360, 225)), dtype=np.float32) / 255.0
        lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        sats.append(float(np.mean(hsv[:, :, 1])))
        contrasts.append(float(np.percentile(lum, 95) - np.percentile(lum, 5)))
        clips.append(float(np.mean((lum > 0.98) | (lum < 0.02))))
    if not sats:
        return {"mean_saturation": 0.0, "dynamic_contrast": 0.0, "clipping_ratio": 1.0}
    return {
        "mean_saturation": round(float(np.mean(sats)), 3),
        "dynamic_contrast": round(float(np.mean(contrasts)), 3),
        "clipping_ratio": round(float(np.mean(clips)), 4),
    }


def evaluate_hud_craft(image_path: Path) -> dict[str, float]:
    """Blind image-only HUD/UI craft scorer applied identically to CereWorld & Gold live-HUD anchors."""
    if not image_path.exists():
        return {"center_open": 0.0, "perim_craft": 0.0, "visual_bal": 0.0, "hud_score": 0.0}
    with Image.open(image_path) as im:
        rgb = np.asarray(im.convert("RGB").resize((640, 360), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    gx = np.abs(lum[:, 1:] - lum[:, :-1])
    gy = np.abs(lum[1:, :] - lum[:-1, :])
    edge = 0.5 * (gx[:-1, :] + gy[:, :-1])
    lum_e = lum[:-1, :-1]
    h, w = edge.shape

    center_mask = np.zeros((h, w), dtype=bool)
    center_mask[int(h * 0.28) : int(h * 0.72), int(w * 0.28) : int(w * 0.72)] = True
    perim_mask = np.ones((h, w), dtype=bool)
    perim_mask[int(h * 0.16) : int(h * 0.84), int(w * 0.16) : int(w * 0.84)] = False

    sharp = (edge > 0.18).astype(np.float32)
    center_clutter = float(np.mean(sharp[center_mask]))
    perim_density = float(np.mean(sharp[perim_mask]))
    center_open = float(np.clip(1.0 - center_clutter * 6.0, 0.0, 1.0))

    if perim_density < 0.01:
        perim_craft = (perim_density / 0.01) * 0.5
    elif perim_density <= 0.14:
        perim_craft = 0.5 + 0.5 * min(1.0, (perim_density - 0.01) / 0.07)
    else:
        perim_craft = max(0.2, 1.0 - (perim_density - 0.14) * 3.0)

    left_p = float(np.mean(sharp[:, : int(w * 0.22)]))
    right_p = float(np.mean(sharp[:, int(w * 0.78) :]))
    lr_balance = float(1.0 - min(1.0, abs(left_p - right_p) / (left_p + right_p + 0.02)))
    perim_contrast = float(np.percentile(lum_e[perim_mask], 95) - np.percentile(lum_e[perim_mask], 5))
    visual_bal = float(np.clip(0.55 * lr_balance + 0.45 * min(1.0, perim_contrast / 0.75), 0.0, 1.0))
    hud_score = round(0.45 * center_open + 0.35 * perim_craft + 0.20 * visual_bal, 4)
    return {
        "center_open": round(center_open, 4),
        "perim_craft": round(perim_craft, 4),
        "visual_bal": round(visual_bal, 4),
        "hud_score": hud_score,
    }


def evaluate_combat_vfx_burst(
    frame_paths: list[Path],
    *,
    dino_seq_velocity: float | None = None,
) -> dict[str, float]:
    """Blind 4-frame Combat VFX & Animation burst scorer applied identically to CereWorld & Gold fight clips."""
    arrs: list[np.ndarray] = []
    for p in frame_paths:
        if p.exists():
            with Image.open(p) as im:
                arrs.append(np.asarray(im.convert("RGB").resize((360, 202), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0)
    if len(arrs) < 2:
        return {"temporal_motion": 0.0, "emissive_vfx_pop": 0.0, "combat_contrast": 0.0, "combat_vfx_score": 0.0}

    # 1. Temporal animation & VFX motion dynamics (pixel motion + optional DINOv2 sequential velocity)
    px_diffs = [float(np.mean(np.abs(arrs[i + 1] - arrs[i]))) for i in range(len(arrs) - 1)]
    mean_px_diff = float(np.mean(px_diffs))
    # Sweet spot for lively animation/VFX motion is 0.03..0.28; hard scene-cuts > 0.38 taper off
    if mean_px_diff <= 0.28:
        px_motion = min(1.0, mean_px_diff / 0.14)
    else:
        px_motion = max(0.35, 1.0 - (mean_px_diff - 0.28) * 2.5)
    if dino_seq_velocity is not None:
        dino_vel_norm = min(1.0, max(0.0, float(dino_seq_velocity) / 0.22))
        temporal_motion = 0.55 * px_motion + 0.45 * dino_vel_norm
    else:
        temporal_motion = px_motion

    # 2. Emissive combat VFX pop: bright saturated highlights (slashes, spells, sparks, flames)
    emissive_ratios = []
    contrasts = []
    clips = []
    for a in arrs:
        mx = a.max(axis=2)
        mn = a.min(axis=2)
        emissive_ratios.append(float(np.mean((mx > 0.76) & ((mx - mn) > 0.22))))
        lum = 0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]
        contrasts.append(float(np.percentile(lum, 95) - np.percentile(lum, 5)))
        clips.append(float(np.mean(lum > 0.985)))

    mean_emissive = float(np.mean(emissive_ratios))
    emissive_vfx_pop = float(np.clip(mean_emissive / 0.12, 0.0, 1.0))
    mean_contrast = float(np.mean(contrasts))
    mean_clip = float(np.mean(clips))
    combat_contrast = float(np.clip(mean_contrast / 0.75 - mean_clip * 2.0, 0.0, 1.0))

    score = round(0.40 * temporal_motion + 0.35 * emissive_vfx_pop + 0.25 * combat_contrast, 4)
    return {
        "temporal_motion": round(float(temporal_motion), 4),
        "emissive_vfx_pop": round(float(emissive_vfx_pop), 4),
        "combat_contrast": round(float(combat_contrast), 4),
        "combat_vfx_score": score,
    }


def evaluate_char_creator_craft(image_path: Path) -> dict[str, float]:
    """Blind Character Creator UI & Hero Showcase scorer applied identically to CereWorld & Gold anchors."""
    if not image_path.exists():
        return {"center_hero_stage": 0.0, "flank_rail_balance": 0.0, "studio_contrast_clean": 0.0, "char_creator_score": 0.0}
    with Image.open(image_path) as im:
        rgb = np.asarray(im.convert("RGB").resize((640, 360), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    gx = np.abs(lum[:, 1:] - lum[:, :-1])
    gy = np.abs(lum[1:, :] - lum[:-1, :])
    edge = 0.5 * (gx[:-1, :] + gy[:, :-1])
    lum_e = lum[:-1, :-1]
    h, w = edge.shape

    # 1. Center Hero Stage prominence (x in 26%..74%, y in 12%..88%)
    cy0, cy1 = int(h * 0.12), int(h * 0.88)
    cx0, cx1 = int(w * 0.26), int(w * 0.74)
    center_lum = lum_e[cy0:cy1, cx0:cx1]
    center_contrast = float(np.percentile(center_lum, 95) - np.percentile(center_lum, 5))
    center_hero_stage = float(np.clip(center_contrast / 0.72, 0.0, 1.0))

    # 2. Balanced Left/Right Customization Flank Rails (BG3 / WoW Character Creation layout!)
    sharp = (edge > 0.14).astype(np.float32)
    left_d = float(np.mean(sharp[:, : int(w * 0.26)]))
    right_d = float(np.mean(sharp[:, int(w * 0.74) :]))
    flank_density = 0.5 * (left_d + right_d)
    flank_presence = min(1.0, flank_density / 0.055) if flank_density <= 0.22 else max(0.3, 1.0 - (flank_density - 0.22) * 2.5)
    lr_sym = float(1.0 - min(1.0, abs(left_d - right_d) / (left_d + right_d + 0.025)))
    flank_rail_balance = float(np.clip(0.55 * flank_presence + 0.45 * lr_sym, 0.0, 1.0))

    # 3. Clean studio contrast with low white glare clipping
    full_contrast = float(np.percentile(lum_e, 95) - np.percentile(lum_e, 5))
    glare_clip = float(np.mean(lum_e > 0.985))
    studio_contrast_clean = float(np.clip(full_contrast / 0.75 - glare_clip * 2.5, 0.0, 1.0))

    score = round(0.45 * center_hero_stage + 0.35 * flank_rail_balance + 0.20 * studio_contrast_clean, 4)
    return {
        "center_hero_stage": round(center_hero_stage, 4),
        "flank_rail_balance": round(flank_rail_balance, 4),
        "studio_contrast_clean": round(studio_contrast_clean, 4),
        "char_creator_score": score,
    }


def evaluate_writing_taste(samples: list[str]) -> dict[str, Any]:
    """Score dialogue/quest writing for zero AI-slop clichés, punchiness, and lexical diversity."""
    cleaned = [s.strip() for s in samples if s and s.strip()]
    if not cleaned:
        return {"sample_count": 0, "cliche_hits": [], "lexical_ttr": 0.0, "avg_words": 0.0, "anti_slop_clean": False}
    joined_low = " \n ".join(cleaned).lower()
    hits = [c for c in AI_SLOP_CLICHES if c in joined_low]
    words = re.findall(r"[a-z']+", joined_low)
    ttr = round(len(set(words)) / max(1, len(words)), 3)
    avg_words = round(len(words) / max(1, len(cleaned)), 1)
    return {
        "sample_count": len(cleaned),
        "cliche_hits": hits,
        "lexical_ttr": ttr,
        "avg_words": avg_words,
        "anti_slop_clean": len(hits) == 0 and ttr >= 0.38 and 4.0 <= avg_words <= 65.0,
    }


# ---------------------------------------------------------------------------
# GPU-0 Neural Judge Worker (CLAP + AudioSet AST + DINOv2-Large)
# ---------------------------------------------------------------------------

def run_gpu0_neural_judges(payload: dict[str, Any], *, venv_py: Path = DEFAULT_VENV_PY) -> dict[str, Any]:
    """Run CLAP, AudioSet AST, and DINOv2-Large sequentially on GPU 0 via /opt/cere-layerb-venv."""
    for p in (CLAP_DIR, AST_DIR, DINOV2_DIR):
        assert_safe_target(p)
    worker_code = r"""
import json, os, sys, time, wave
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.signal import resample_poly
import torch
from transformers import (
    ASTForAudioClassification,
    AutoFeatureExtractor,
    AutoImageProcessor,
    AutoModel,
    ClapModel,
    ClapProcessor,
)

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
cfg = json.loads(sys.argv[1])
device = "cuda:0" if torch.cuda.is_available() else "cpu"

def load_wav_sr(path, target_sr):
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    if nch > 1:
        arr = arr.reshape(-1, nch).mean(axis=1)
    if sr != target_sr and arr.size > 16:
        from math import gcd
        g = gcd(int(sr), int(target_sr))
        arr = resample_poly(arr, int(target_sr) // g, int(sr) // g).astype(np.float32)
    return arr

out = {"device": device, "clap": {}, "ast": {}, "dinov2": {}}

# 1) LAION Larger CLAP General (48kHz audio-text aesthetic alignment & audio embeddings)
t0 = time.perf_counter()
clap_proc = ClapProcessor.from_pretrained(cfg["clap_dir"], local_files_only=True)
clap_model = ClapModel.from_pretrained(cfg["clap_dir"], local_files_only=True).to(device)
clap_model.eval()

def clap_text_emb(texts):
    inp = clap_proc(text=texts, return_tensors="pt", padding=True).to(device)
    with torch.inference_mode():
        e = clap_model.get_text_features(**inp)
        if not isinstance(e, torch.Tensor):
            e = e.pooler_output
        e = e / (e.norm(dim=-1, keepdim=True) + 1e-8)
    return e.float().cpu().numpy()

def clap_audio_emb(wav_paths):
    wavs = [load_wav_sr(p, 48000) for p in wav_paths]
    inp = clap_proc(audio=wavs, sampling_rate=48000, return_tensors="pt", padding=True).to(device)
    with torch.inference_mode():
        e = clap_model.get_audio_features(**inp)
        if not isinstance(e, torch.Tensor):
            e = e.pooler_output
        e = e / (e.norm(dim=-1, keepdim=True) + 1e-8)
    return e.float().cpu().numpy()

audio_items = cfg["audio_items"]
if audio_items:
    a_embs = clap_audio_emb([it["wav"] for it in audio_items])
    unique_prompts = sorted({it["pos_prompt"] for it in audio_items} | {it["neg_prompt"] for it in audio_items})
    t_embs = clap_text_emb(unique_prompts)
    p_map = {txt: t_embs[i] for i, txt in enumerate(unique_prompts)}
    clap_scores = {}
    zone_embs, sfx_embs, voice_embs = [], [], []
    gold_music_embs, gold_sfx_embs, gold_voice_embs = [], [], []
    for i, it in enumerate(audio_items):
        pos_sim = float(np.dot(a_embs[i], p_map[it["pos_prompt"]]))
        neg_sim = float(np.dot(a_embs[i], p_map[it["neg_prompt"]]))
        clap_scores[it["id"]] = {
            "pos_sim": round(pos_sim, 4),
            "neg_sim": round(neg_sim, 4),
            "margin": round(pos_sim - neg_sim, 4),
        }
        grp = it.get("group")
        if grp == "zone_bgm":
            zone_embs.append(a_embs[i])
        elif grp == "sfx":
            sfx_embs.append(a_embs[i])
        elif grp == "voice":
            voice_embs.append(a_embs[i])
        elif grp == "gold_music":
            gold_music_embs.append(a_embs[i])
        elif grp == "gold_sfx":
            gold_sfx_embs.append(a_embs[i])
        elif grp == "gold_voice":
            gold_voice_embs.append(a_embs[i])
    z_dists = []
    for i in range(len(zone_embs)):
        for j in range(i + 1, len(zone_embs)):
            z_dists.append(1.0 - float(np.dot(zone_embs[i], zone_embs[j])))

    def _cross_sim(a_list, b_list):
        if not a_list or not b_list:
            return None
        return round(float(np.mean([float(np.dot(a, b)) for a in a_list for b in b_list])), 4)

    out["clap"] = {
        "scores": clap_scores,
        "zone_bgm_mean_cosine_dist": round(float(np.mean(z_dists)) if z_dists else 0.0, 4),
        "gold_music_cosine_sim": _cross_sim(zone_embs, gold_music_embs),
        "gold_sfx_cosine_sim": _cross_sim(sfx_embs, gold_sfx_embs),
        "gold_voice_cosine_sim": _cross_sim(voice_embs, gold_voice_embs),
        "wall_s": round(time.perf_counter() - t0, 2),
    }

del clap_model
torch.cuda.empty_cache()

# 2) MIT AudioSet AST 527-Class Event / Instrument Classifier (16kHz)
t1 = time.perf_counter()
ast_fe = AutoFeatureExtractor.from_pretrained(cfg["ast_dir"], local_files_only=True)
ast_model = ASTForAudioClassification.from_pretrained(cfg["ast_dir"], local_files_only=True).to(device)
ast_model.eval()
ast_res = {}
for it in audio_items:
    wav16 = load_wav_sr(it["wav"], 16000)
    inp = ast_fe(wav16, sampling_rate=16000, return_tensors="pt").to(device)
    with torch.inference_mode():
        logits = ast_model(**inp).logits[0]
        probs = torch.softmax(logits, dim=-1)
        topv, topi = torch.topk(probs, 5)
    ast_res[it["id"]] = [
        {"label": ast_model.config.id2label[int(idx)], "prob": round(float(val), 4)}
        for val, idx in zip(topv.cpu().tolist(), topi.cpu().tolist())
    ]
out["ast"] = {"top5": ast_res, "wall_s": round(time.perf_counter() - t1, 2)}
del ast_model
torch.cuda.empty_cache()

# 3) Facebook DINOv2-Large Visual Structure, 4-Shot Diversity & Focal Landmark Saliency
t2 = time.perf_counter()
dino_proc = AutoImageProcessor.from_pretrained(cfg["dinov2_dir"], local_files_only=True)
dino_model = AutoModel.from_pretrained(cfg["dinov2_dir"], local_files_only=True).to(device)
dino_model.eval()

def dino_features(img_paths):
    cls_list, sal_list = [], []
    for p in img_paths:
        if not Path(p).exists():
            continue
        with Image.open(p) as im:
            rgb = im.convert("RGB")
        inp = dino_proc(images=rgb, return_tensors="pt").to(device)
        with torch.inference_mode():
            hs = dino_model(**inp).last_hidden_state[0]  # [1 + N_patches, D]
        cls = hs[0]
        cls = cls / (cls.norm() + 1e-8)
        patches = hs[1:]
        pnorms = patches.norm(dim=-1)
        k = max(1, int(pnorms.numel() * 0.10))
        top10 = float(torch.topk(pnorms, k).values.mean().item())
        mean_n = float(pnorms.mean().item() + 1e-6)
        cls_list.append(cls.float().cpu().numpy())
        sal_list.append(top10 / mean_n)
    return cls_list, sal_list

v3_cls, v3_sal = dino_features(cfg.get("v3_images", []))
v1_cls, v1_sal = dino_features(cfg.get("v1_images", []))
gold_cls, gold_sal = dino_features(cfg.get("gold_images", []))
hud_cls, _ = dino_features(cfg.get("hud_images", []))
gold_hud_cls, _ = dino_features(cfg.get("gold_hud_images", []))
cere_cb_cls, _ = dino_features(cfg.get("combat_burst_frames", []))
mob_hud_cls, _ = dino_features(cfg.get("mobile_hud_images", []))
gold_mob_hud_cls, _ = dino_features(cfg.get("gold_mobile_hud_images", []))
cc_cls, _ = dino_features(cfg.get("char_creator_images", []))
gold_cc_cls, _ = dino_features(cfg.get("gold_char_creator_images", []))

def mean_pairwise_dist(embs):
    if len(embs) < 2:
        return 0.0
    ds = [1.0 - float(np.dot(embs[i], embs[j])) for i in range(len(embs)) for j in range(i + 1, len(embs))]
    return round(float(np.mean(ds)), 4)

def mean_seq_velocity(embs):
    if len(embs) < 2:
        return 0.0
    ds = [1.0 - float(np.dot(embs[i], embs[i + 1])) for i in range(len(embs) - 1)]
    return round(float(np.mean(ds)), 4)

def mean_cross_sim(a_list, b_list):
    if not a_list or not b_list:
        return None
    return round(float(np.mean([float(np.dot(a, b)) for a in a_list for b in b_list])), 4)

gold_cb_vel = {}
gold_cb_all_cls = []
for slug, fpaths in (cfg.get("gold_combat_bursts") or {}).items():
    g_cls, _ = dino_features(fpaths)
    if g_cls:
        gold_cb_vel[slug] = mean_seq_velocity(g_cls)
        gold_cb_all_cls.extend(g_cls)

out["dinov2"] = {
    "v3_4shot_diversity": mean_pairwise_dist(v3_cls),
    "v1_4shot_diversity": mean_pairwise_dist(v1_cls),
    "v3_focal_saliency": round(float(np.mean(v3_sal)) if v3_sal else 0.0, 4),
    "v1_focal_saliency": round(float(np.mean(v1_sal)) if v1_sal else 0.0, 4),
    "gold_4shot_diversity": mean_pairwise_dist(gold_cls),
    "gold_focal_saliency": round(float(np.mean(gold_sal)) if gold_sal else 0.0, 4),
    "gold_anchor_cosine_sim": mean_cross_sim(v3_cls, gold_cls),
    "gold_hud_cosine_sim": mean_cross_sim(hud_cls, gold_hud_cls),
    "cere_combat_dino_vel": mean_seq_velocity(cere_cb_cls),
    "gold_combat_dino_vel_by_slug": gold_cb_vel,
    "gold_combat_vfx_cosine_sim": mean_cross_sim(cere_cb_cls, gold_cb_all_cls),
    "gold_mobile_hud_cosine_sim": mean_cross_sim(mob_hud_cls, gold_mob_hud_cls),
    "gold_char_creator_cosine_sim": mean_cross_sim(cc_cls, gold_cc_cls),
    "wall_s": round(time.perf_counter() - t2, 2),
}
print(json.dumps(out))
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0"
    cp = subprocess.run(
        [str(venv_py), "-c", worker_code, json.dumps(payload)],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if cp.returncode != 0:
        raise RuntimeError(f"GPU-0 neural judge failed rc={cp.returncode}: {cp.stderr[-1200:]}")
    lines = [ln.strip() for ln in cp.stdout.splitlines() if ln.strip().startswith("{")]
    if not lines:
        raise RuntimeError(f"GPU-0 neural judge produced no JSON: {cp.stderr[-400:]}")
    return json.loads(lines[-1])


# ---------------------------------------------------------------------------
# Pure Deterministic 7-Pillar Taste Scorer
# ---------------------------------------------------------------------------

def score_creative_taste(obs: dict[str, Any]) -> dict[str, Any]:
    """Deterministically score all 7 Creative Taste pillars (100 pts total)."""
    # 1. Music Taste (20 pts)
    m = obs.get("music", {})
    m_clap = 7.0 if float(m.get("mean_clap_margin", -1.0)) >= 0.08 else (3.5 if float(m.get("mean_clap_margin", -1.0)) > 0.0 else 0.0)
    m_ast = 5.0 if int(m.get("ast_music_verified_count", 0)) >= 4 else (2.5 if int(m.get("ast_music_verified_count", 0)) >= 2 else 0.0)
    m_dsp = 4.0 if (bool(m.get("all_loop_click_free")) and bool(m.get("all_peak_safe"))) else 0.0
    m_dist = 4.0 if float(m.get("zone_bgm_mean_cosine_dist", 0.0)) >= 0.15 else (2.0 if float(m.get("zone_bgm_mean_cosine_dist", 0.0)) >= 0.08 else 0.0)
    music_pts = round(m_clap + m_ast + m_dsp + m_dist, 2)

    # 2. SFX Taste (20 pts)
    s = obs.get("sfx", {})
    s_clap = 8.0 if float(s.get("mean_clap_margin", -1.0)) >= 0.06 else (4.0 if float(s.get("mean_clap_margin", -1.0)) > 0.0 else 0.0)
    s_broad = 6.0 if (float(s.get("mean_spectral_spread_hz", 0.0)) >= 450.0 and bool(s.get("all_peak_safe"))) else 0.0
    s_var = 6.0 if (int(s.get("pitch_variation_pct", 0)) >= 5 and float(s.get("sword_attack_ms", 999.0)) <= 60.0) else 0.0
    sfx_pts = round(s_clap + s_broad + s_var, 2)

    # 3. Voice Taste (15 pts)
    v = obs.get("voice", {})
    v_clap = 6.0 if float(v.get("clap_margin", -1.0)) >= 0.05 else (3.0 if float(v.get("clap_margin", -1.0)) > 0.0 else 0.0)
    v_ast = 5.0 if bool(v.get("ast_speech_verified")) else 0.0
    v_dsp = 4.0 if (bool(v.get("peak_safe")) and float(v.get("zcr_std", 0.0)) >= 0.005) else 0.0
    voice_pts = round(v_clap + v_ast + v_dsp, 2)

    # 4. Visual Taste & Saliency (15 pts)
    vi = obs.get("visual", {})
    vi_div = 5.0 if float(vi.get("v3_4shot_diversity", 0.0)) >= 0.20 else (2.5 if float(vi.get("v3_4shot_diversity", 0.0)) >= 0.10 else 0.0)
    vi_sal = 5.0 if float(vi.get("v3_focal_saliency", 0.0)) >= 1.045 else 0.0
    pal = vi.get("palette", {})
    vi_pal = 5.0 if (
        0.15 <= float(pal.get("mean_saturation", 0.0)) <= 0.68
        and float(pal.get("dynamic_contrast", 0.0)) >= 0.45
        and float(pal.get("clipping_ratio", 1.0)) <= 0.15
    ) else 0.0
    visual_pts = round(vi_div + vi_sal + vi_pal, 2)

    # 5. Audio Mix & Ducking Taste (10 pts)
    mx = obs.get("mix", {})
    mix_pts = 0.0
    if bool(mx.get("live_chrome_ducking_ok")) and float(mx.get("duck_gain_db", 0.0)) <= -5.0:
        mix_pts += 5.0
    if float(mx.get("speech_to_bgm_snr_db", 0.0)) >= 6.0 and bool(mx.get("clipping_free")):
        mix_pts += 5.0
    mix_pts = round(mix_pts, 2)

    # 6. Writing & Anti-AI-Slop Taste (10 pts)
    w = obs.get("writing", {})
    writing_pts = 10.0 if bool(w.get("anti_slop_clean")) else (5.0 if len(w.get("cliche_hits", [])) == 0 else 0.0)

    # 7. Kinesthetic Game-Feel & UI Tactile Taste (10 pts)
    k = obs.get("kinesthetic", {})
    kin_pts = 0.0
    if int(k.get("hitstop_ms", 0)) >= 40:
        kin_pts += 4.0
    if bool(k.get("eased_css_transitions")):
        kin_pts += 3.0
    if int(k.get("console_errors", 99)) == 0:
        kin_pts += 3.0
    kin_pts = round(kin_pts, 2)

    total = round(music_pts + sfx_pts + voice_pts + visual_pts + mix_pts + writing_pts + kin_pts, 2)
    return {
        "schema": "cereworld.creative_taste_bench.v1",
        "ok": total >= 85.0,
        "total_taste_score_100": total,
        "pillars": {
            "music_taste_20": music_pts,
            "sfx_taste_20": sfx_pts,
            "voice_taste_15": voice_pts,
            "visual_taste_saliency_15": visual_pts,
            "audio_mix_ducking_10": mix_pts,
            "writing_anti_slop_10": writing_pts,
            "kinesthetic_tactile_10": kin_pts,
        },
        "observations": obs,
    }


def _http_json(url: str, *, method: str = "GET", body: dict[str, Any] | None = None, timeout: float = 15.0) -> tuple[int, bytes]:
    assert_safe_target(url)
    data = json.dumps(body).encode("utf-8") if body is not None else None
    hdrs = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), resp.read()
    except urllib.error.HTTPError as exc:
        try:
            return int(exc.code), exc.read()
        finally:
            exc.close()


def run_live_taste_benchmark(
    *,
    base_url: str = DEFAULT_BASE_URL,
    media_dir: Path = DEFAULT_MEDIA_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    anchors_dir: Path = DEFAULT_ANCHORS_DIR,
) -> dict[str, Any]:
    assert_safe_target(base_url)
    assert_safe_target(media_dir)
    assert_safe_target(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    gold_anchors = ensure_reference_anchors_dir(anchors_dir)
    gold_combat_bursts = discover_combat_vfx_bursts(anchors_dir)
    masters_dir = media_dir / "audio_masters"

    with tempfile.TemporaryDirectory(prefix="cere_taste_") as td:
        tmp_dir = Path(td)
        bronze_bgm_wav, bronze_sfx_wav = synth_bronze_anchors(tmp_dir)

        # 1. Fetch live Mel Kokoro-82M voice WAV
        voice_wav = tmp_dir / "mel_live_kokoro.wav"
        try:
            v_code, v_bytes = _http_json(
                f"{base_url}/v1/audio/speech",
                method="POST",
                body={"model": "kokoro", "input": "Welcome back to the Emerald Sanctum. Watch the eastern ridge, the wraiths are stirring.", "voice": "af_heart", "response_format": "wav"},
                timeout=25.0,
            )
            speech_ok = v_code == 200 and v_bytes[:4] == b"RIFF"
        except Exception:
            # Transient speech timeout/connection error falls back cleanly.
            speech_ok = False
        if speech_ok:
            voice_wav.write_bytes(v_bytes)
        else:
            # Fallback to existing Kokoro sample on media dir if speech endpoint unavailable
            fallback_v = media_dir / "mel_kokoro_af_heart_sample.wav"
            if fallback_v.exists():
                voice_wav.write_bytes(fallback_v.read_bytes())
            else:
                _write_wav(voice_wav, np.zeros(16000, dtype=np.float32), 16000)

        # 2. Collect live writing samples (Mel dialogue + RPG campaign quests/lore)
        writing_samples: list[str] = []
        c_code, c_raw = _http_json(f"{base_url}/v1/rpg/campaign?user_id=taste_probe")
        if c_code == 200:
            camp = json.loads(c_raw.decode("utf-8"))
            for ch in (camp.get("chapters") or [])[:7]:
                if ch.get("summary"):
                    writing_samples.append(str(ch["summary"]))
            for q in (camp.get("quests") or [])[:12]:
                if q.get("description"):
                    writing_samples.append(str(q["description"]))
            for le in (camp.get("lore") or [])[:6]:
                if le.get("excerpt") or le.get("text"):
                    writing_samples.append(str(le.get("excerpt") or le.get("text")))
        writing_res = evaluate_writing_taste(writing_samples)

        # 3. Acoustic DSP on all 4 MusicGen zone WAVs + 5 SFX WAVs + Live Mel Voice + Mix Ducking
        music_dsp: dict[str, dict[str, float]] = {}
        sfx_dsp: dict[str, dict[str, float]] = {}
        audio_items: list[dict[str, str]] = []

        for zid, prompt in MUSIC_EVAL_PROMPTS.items():
            wp = masters_dir / f"{zid}.wav"
            if wp.exists():
                arr, sr = read_wav_mono(wp)
                music_dsp[zid] = compute_audio_dsp(arr, sr)
                audio_items.append({"id": zid, "group": "zone_bgm", "wav": str(wp), "pos_prompt": prompt, "neg_prompt": MUSIC_NEG_PROMPT})

        for sid, prompt in SFX_EVAL_PROMPTS.items():
            wp = masters_dir / f"{sid}.wav"
            if wp.exists():
                arr, sr = read_wav_mono(wp)
                sfx_dsp[sid] = compute_audio_dsp(arr, sr)
                audio_items.append({"id": sid, "group": "sfx", "wav": str(wp), "pos_prompt": prompt, "neg_prompt": SFX_NEG_PROMPT})

        # Bronze & Gold (1800 Elo) Audio Anchors + Live Voice into one GPU-0 CLAP+AST batch!
        audio_items.append({"id": "bronze_old_bgm", "group": "anchor", "wav": str(bronze_bgm_wav), "pos_prompt": MUSIC_EVAL_PROMPTS["bgm_sanctum"], "neg_prompt": MUSIC_NEG_PROMPT})
        audio_items.append({"id": "bronze_old_sfx", "group": "anchor", "wav": str(bronze_sfx_wav), "pos_prompt": SFX_EVAL_PROMPTS["sfx_sword_slash"], "neg_prompt": SFX_NEG_PROMPT})
        for idx, gp in enumerate(gold_anchors.get("music", [])):
            if gp.lower().endswith(".wav"):
                audio_items.append({"id": f"gold_music_{idx}", "group": "gold_music", "wav": gp, "pos_prompt": MUSIC_EVAL_PROMPTS["bgm_sanctum"], "neg_prompt": MUSIC_NEG_PROMPT})
        for idx, gp in enumerate(gold_anchors.get("sfx", [])):
            if gp.lower().endswith(".wav"):
                audio_items.append({"id": f"gold_sfx_{idx}", "group": "gold_sfx", "wav": gp, "pos_prompt": SFX_EVAL_PROMPTS["sfx_sword_slash"], "neg_prompt": SFX_NEG_PROMPT})
        for idx, gp in enumerate(gold_anchors.get("voices", [])):
            if gp.lower().endswith(".wav"):
                audio_items.append({"id": f"gold_voice_{idx}", "group": "gold_voice", "wav": gp, "pos_prompt": VOICE_POS_PROMPT, "neg_prompt": VOICE_NEG_PROMPT})
        v_arr, v_sr = read_wav_mono(voice_wav)
        voice_dsp = compute_audio_dsp(v_arr, v_sr)
        audio_items.append({"id": "mel_live_voice", "group": "voice", "wav": str(voice_wav), "pos_prompt": VOICE_POS_PROMPT, "neg_prompt": VOICE_NEG_PROMPT})

        # Real Voice + Ducked (-11 dB) BGM mix simulation (matches engine duckGainDb=-11, bgmBaseGain=0.32)
        sanctum_wav = masters_dir / "bgm_sanctum.wav"
        if sanctum_wav.exists():
            b_arr, b_sr = read_wav_mono(sanctum_wav)
            mix_sim = simulate_ducked_mix(v_arr, v_sr, b_arr, b_sr, duck_db=-11.0, bgm_base_gain=0.32)
        else:
            mix_sim = {"speech_to_bgm_snr_db": 0.0, "mix_peak_dbfs": 0.0, "clipping_free": False}

        # 4. Live Headless Chrome Capture: Default HUD + 4-Frame Live Combat VFX Burst + Audio Ducking
        omni_dir = str(Path(__file__).resolve().parent)
        if omni_dir not in sys.path:
            sys.path.insert(0, omni_dir)
        from cereworld_gameworld_bench import MinimalCDPClient, _pick_free_port  # type: ignore[import-not-found]

        port = _pick_free_port()
        prof = tempfile.mkdtemp(prefix="cere_taste_chrome_")
        proc = subprocess.Popen(
            [
                "/usr/bin/google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu-sandbox",
                "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                "--window-size=1440,900", f"--remote-debugging-port={port}", f"--user-data-dir={prof}", "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        chrome_probe: dict[str, Any] = {}
        console_errs: list[str] = []
        cere_hud_path = out_dir / "cereworld_hud_desktop.png"
        cere_combat_frames: list[Path] = []
        cere_combat_strip_path = out_dir / "cereworld_combat_burst_strip.png"
        cere_cc_photo_path = out_dir / "cereworld_char_creator_photo.png"
        cere_cc_3d_path = out_dir / "cereworld_char_creator_3d.png"
        cere_mel_settings_path = out_dir / "cereworld_mel_settings.png"
        char_creator_qa: dict[str, Any] = {}
        cdp: MinimalCDPClient | None = None
        try:
            ws = ""
            for _ in range(40):
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=2) as r:
                        targets = json.loads(r.read().decode("utf-8"))
                    pages = [t for t in targets if t.get("type") == "page" and t.get("webSocketDebuggerUrl")]
                    if pages:
                        ws = pages[0]["webSocketDebuggerUrl"]
                        break
                except Exception:
                    time.sleep(0.15)
            if ws:
                cdp = MinimalCDPClient(ws, timeout_s=25.0)
                cdp.call("Page.enable")
                cdp.call("Runtime.enable")
                cdp.call("Page.navigate", {"url": f"{base_url}/v1/media/omni-viewer?world=aethergate_frontier&player=cklaus"})
                for _ in range(48):
                    if cdp.eval_js("Boolean(window.__omniReady && window.__cereAudioEngine)"):
                        break
                    time.sleep(0.25)
                time.sleep(1.5)
                # (a) Unmodified full-frame live default HUD capture (1440x900)
                shot_hud = cdp.call("Page.captureScreenshot", {"format": "png"})
                if shot_hud and shot_hud.get("data"):
                    cere_hud_path.write_bytes(base64.b64decode(shot_hud["data"]))
                # (b) Live 4-frame Combat VFX & Animation burst capture
                cdp.eval_js("window.__cereCameraPreset && window.__cereCameraPreset('combat_action')")
                time.sleep(0.35)
                for k in range(4):
                    if k == 1:
                        cdp.eval_js("window.rpgFight && window.rpgFight('boss_arena_champion', 'aether_slash')")
                    elif k == 2:
                        cdp.eval_js("window.rpgFight && window.rpgFight('boss_arena_champion', 'star_bolt')")
                    elif k == 3:
                        cdp.eval_js("window.rpgFight && window.rpgFight('boss_arena_champion', 'emerald_mend')")
                    time.sleep(0.16)
                    sc = cdp.call("Page.captureScreenshot", {"format": "png"})
                    if sc and sc.get("data"):
                        fp = out_dir / f"cereworld_combat_frame_{k+1}.png"
                        fp.write_bytes(base64.b64decode(sc["data"]))
                        cere_combat_frames.append(fp)
                if len(cere_combat_frames) == 4:
                    strip = Image.new("RGB", (1440, 810), (10, 14, 24))
                    for k, fp in enumerate(cere_combat_frames):
                        with Image.open(fp) as im:
                            strip.paste(im.convert("RGB").resize((720, 405), Image.Resampling.LANCZOS), ((k % 2) * 720, (k // 2) * 405))
                    strip.save(cere_combat_strip_path)
                # (c) Audio ducking & kinesthetic probe
                chrome_probe = cdp.eval_js(
                    """(() => {
                      window.showProximityPortrait && window.showProximityPortrait('melete');
                      const ae = window.__cereAudioEngine || {};
                      const css = Array.from(document.querySelectorAll('style')).map(s => s.textContent || '').join('\\n');
                      return {
                        live_chrome_ducking_ok: Boolean(ae.ducked),
                        duck_gain_db: Number(ae.duckGainDb || 0),
                        pitch_variation_pct: Number(ae.pitchVariationPct || 0),
                        hitstop_ms: Number(ae.hitstopMs || 0),
                        eased_css_transitions: /transition:/.test(css),
                      };
                    })()"""
                ) or {}
                # (d) Exhaustive Real-Chrome QA Playtest Agent on My Hero Studio (/v1/game/avatar-creator)
                cdp.call("Page.navigate", {"url": f"{base_url}/v1/game/avatar-creator"})
                for _ in range(30):
                    if cdp.eval_js("Boolean(document.getElementById('heroNameInput') && window.__myHeroState)"):
                        break
                    time.sleep(0.2)
                time.sleep(0.8)
                sc_cc1 = cdp.call("Page.captureScreenshot", {"format": "png"})
                if sc_cc1 and sc_cc1.get("data"):
                    cere_cc_photo_path.write_bytes(base64.b64decode(sc_cc1["data"]))
                qa_hero = cdp.eval_js(
                    """(() => {
                      const checks = {};
                      const initSt = window.__myHeroState ? window.__myHeroState() : {};
                      checks.defaults_to_player_hero = initSt.preset !== 'melete_emerald_guardian';
                      // Tab 1: Hero Name, Archetype Presets, Starting Weapon, Gender, Armor Swatches
                      const hn = document.getElementById('heroNameInput');
                      hn.value = 'Aurelia'; hn.dispatchEvent(new Event('input', {bubbles:true}));
                      checks.hero_name_updates = (document.getElementById('heroSummaryName')?.textContent || '').includes('Aurelia');
                      const ps = document.getElementById('presetSel');
                      for (const p of ['lyra_neon_alchemist', 'orion_cyber_scout', 'sable_bazaar_artisan', 'vega_starlight_synth', 'kael_obsidian_vanguard']) {
                        ps.value = p; ps.dispatchEvent(new Event('change', {bubbles:true}));
                      }
                      checks.presets_cycle_ok = window.__myHeroState().preset === 'kael_obsidian_vanguard';
                      const ws = document.getElementById('weaponSel');
                      for (const w of ['apprentice_blade', 'legendary_spire_blade', 'aether_blade']) {
                        ws.value = w; ws.dispatchEvent(new Event('change', {bubbles:true}));
                      }
                      checks.weapon_select_ok = window.__myHeroState().weapon === 'aether_blade';
                      const gs = document.getElementById('genderSel');
                      for (const g of ['feminine', 'androgynous', 'non_binary', 'masculine']) {
                        gs.value = g; gs.dispatchEvent(new Event('change', {bubbles:true}));
                      }
                      checks.gender_select_ok = window.__myHeroState().gender === 'masculine';
                      const aSw = document.querySelectorAll('#armorSwatches .swatch');
                      if (aSw.length > 2) aSw[2].click();
                      checks.armor_swatches_ok = aSw.length >= 6;
                      // Tab 2: Face & Hair (Skin, Eye, Hair swatches, Hair Style, Hair Physics, Breeze, Fine Color)
                      document.querySelector('[data-tab=\"tab-face\"]')?.click();
                      const skSw = document.querySelectorAll('#skinSwatches .swatch');
                      if (skSw.length > 3) skSw[3].click();
                      const eySw = document.querySelectorAll('#eyeSwatches .swatch');
                      if (eySw.length > 4) eySw[4].click();
                      const hrSw = document.querySelectorAll('#hairSwatches .swatch');
                      if (hrSw.length > 2) hrSw[2].click();
                      const hs = document.getElementById('hairStyleSel');
                      for (const st of ['twin_braids', 'ponytail', 'flowing_long', 'cropped']) {
                        hs.value = st; hs.dispatchEvent(new Event('change', {bubbles:true}));
                      }
                      const hp = document.getElementById('hairPhysicsSel');
                      hp.value = 'bouncy_spring'; hp.dispatchEvent(new Event('change', {bubbles:true}));
                      const wr = document.getElementById('windRange');
                      wr.value = '0.88'; wr.dispatchEvent(new Event('input', {bubbles:true}));
                      const ac = document.getElementById('armorColor');
                      ac.value = '#2c4e68'; ac.dispatchEvent(new Event('input', {bubbles:true}));
                      checks.face_hair_options_ok = skSw.length >= 8 && eySw.length >= 9 && hrSw.length >= 8 && window.__myHeroState().hairStyle === 'cropped';
                      // Tab 3: Body (Height, Build, Camera Framing -> 360° 3D Studio)
                      document.querySelector('[data-tab=\"tab-body\"]')?.click();
                      const hr = document.getElementById('hRange');
                      hr.value = '1.92'; hr.dispatchEvent(new Event('input', {bubbles:true}));
                      const br = document.getElementById('bRange');
                      br.value = '1.14'; br.dispatchEvent(new Event('input', {bubbles:true}));
                      window.setCameraView && window.setCameraView('threequarter');
                      checks.body_and_3d_ok = document.getElementById('mode3D')?.classList.contains('active') === true;
                      // Tab 4: Voice & Pose
                      document.querySelector('[data-tab=\"tab-voice\"]')?.click();
                      const vs = document.getElementById('voiceSel');
                      vs.value = 'am_michael'; vs.dispatchEvent(new Event('change', {bubbles:true}));
                      const vr = document.getElementById('vpRange');
                      vr.value = '1.08'; vr.dispatchEvent(new Event('input', {bubbles:true}));
                      window.setAction && window.setAction('wave', 'smirk');
                      checks.voice_pose_ok = vs.value === 'am_michael';
                      // Randomize, Undo, Redo, then set deterministic final hero + Save
                      document.getElementById('btnRand')?.click();
                      document.getElementById('btnUndo')?.click();
                      document.getElementById('btnRedo')?.click();
                      document.querySelector('[data-tab=\"tab-character\"]')?.click();
                      hn.value = 'Aurelia'; hn.dispatchEvent(new Event('input', {bubbles:true}));
                      ws.value = 'legendary_spire_blade'; ws.dispatchEvent(new Event('change', {bubbles:true}));
                      document.getElementById('btnSave')?.click();
                      return { checks, state_before_reload: window.__myHeroState() };
                    })()"""
                ) or {}
                time.sleep(0.5)
                cdp.eval_js("window.setViewMode && window.setViewMode('3d')")
                time.sleep(1.5)
                sc_cc2 = cdp.call("Page.captureScreenshot", {"format": "png"})
                if sc_cc2 and sc_cc2.get("data"):
                    cere_cc_3d_path.write_bytes(base64.b64decode(sc_cc2["data"]))
                # Reload /v1/game/avatar-creator to confirm reload persistence
                cdp.call("Page.reload")
                for _ in range(25):
                    if cdp.eval_js("Boolean(window.__myHeroState)"):
                        break
                    time.sleep(0.2)
                st_after = cdp.eval_js("window.__myHeroState ? window.__myHeroState() : {}") or {}
                hero_persisted = st_after.get("heroName") == "Aurelia" and st_after.get("weapon") == "legendary_spire_blade"

                # (e) QA Playtest Agent on Melete Appearance Settings inside /v1/mel/talk#studioSettings
                cdp.call("Page.navigate", {"url": f"{base_url}/v1/mel/talk#studioSettings"})
                for _ in range(25):
                    if cdp.eval_js("Boolean(document.getElementById('melOutfitSel') && document.getElementById('btnSaveMelLook'))"):
                        break
                    time.sleep(0.2)
                time.sleep(0.6)
                mel_qa = cdp.eval_js(
                    """(() => {
                      const det = document.getElementById('studioSettings');
                      const auto_opened = Boolean(det && det.open);
                      const o = document.getElementById('melOutfitSel');
                      const h = document.getElementById('melHairSel');
                      const e = document.getElementById('melEyeSel');
                      o.value = 'plum_starlight'; o.dispatchEvent(new Event('change', {bubbles:true}));
                      h.value = 'twin_braids'; h.dispatchEvent(new Event('change', {bubbles:true}));
                      e.value = '#3b7097'; e.dispatchEvent(new Event('change', {bubbles:true}));
                      document.getElementById('btnSaveMelLook')?.click();
                      return { auto_opened, status: document.getElementById('melLookStatus')?.textContent || '' };
                    })()"""
                ) or {}
                time.sleep(0.4)
                sc_mel = cdp.call("Page.captureScreenshot", {"format": "png"})
                if sc_mel and sc_mel.get("data"):
                    cere_mel_settings_path.write_bytes(base64.b64decode(sc_mel["data"]))
                cdp.call("Page.reload")
                for _ in range(25):
                    if cdp.eval_js("Boolean(document.getElementById('melOutfitSel'))"):
                        break
                    time.sleep(0.2)
                mel_after = cdp.eval_js(
                    "({outfit: document.getElementById('melOutfitSel')?.value, hair: document.getElementById('melHairSel')?.value, eye: document.getElementById('melEyeSel')?.value})"
                ) or {}
                mel_persisted = (
                    mel_after.get("outfit") == "plum_starlight"
                    and mel_after.get("hair") == "twin_braids"
                    and mel_after.get("eye") == "#3b7097"
                )
                qa_checks = dict(qa_hero.get("checks") or {})
                qa_checks["hero_reload_persisted"] = hero_persisted
                qa_checks["mel_settings_auto_opened"] = bool(mel_qa.get("auto_opened"))
                qa_checks["mel_settings_persisted"] = mel_persisted
                char_creator_qa = {
                    "options_tested": len(qa_checks),
                    "options_passed": sum(1 for v in qa_checks.values() if v),
                    "all_options_passed": bool(qa_checks) and all(qa_checks.values()),
                    "checks": qa_checks,
                    "photo_png": str(cere_cc_photo_path) if cere_cc_photo_path.exists() else "",
                    "studio_3d_png": str(cere_cc_3d_path) if cere_cc_3d_path.exists() else "",
                    "mel_settings_png": str(cere_mel_settings_path) if cere_mel_settings_path.exists() else "",
                }
                console_errs = list(getattr(cdp, "console_errors", []) or [])
        finally:
            if cdp is not None:
                try:
                    cdp.close()
                except Exception:
                    pass
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
            shutil.rmtree(prof, ignore_errors=True)

        # 5. Run GPU-0 Neural Judges (CLAP + AudioSet AST + DINOv2-Large across Visuals, HUD & Combat VFX)
        bench_base = Path("/var/lib/axon-forge/benchmarks/gameworldbench")
        v3_dir = bench_base / "digital_foundry_v3"
        foundry_dirs = []
        for cand in bench_base.glob("digital_foundry_v*"):
            m = re.fullmatch(r"digital_foundry_v(\d+)", cand.name)
            if m and cand.is_dir() and int(m.group(1)) > 1 and (cand / "shot1_wide_vista.png").exists():
                foundry_dirs.append((int(m.group(1)), cand))
        if foundry_dirs:
            v3_dir = max(foundry_dirs, key=lambda x: x[0])[1]
        v1_dir = bench_base / "digital_foundry_v1"
        shot_names = ["shot1_wide_vista.png", "shot2_closeup_face_weapon.png", "shot3_closeup_vehicle.png", "shot4_combat_action.png"]
        v3_imgs = [str(v3_dir / nm) for nm in shot_names if (v3_dir / nm).exists()]
        v1_imgs = [str(v1_dir / nm) for nm in shot_names if (v1_dir / nm).exists()]

        cere_hud_imgs = [str(cere_hud_path)] if cere_hud_path.exists() else []
        mob_hud_p = bench_base / "mobile_platform_v1" / "mobile_3d_portrait.png"
        if mob_hud_p.exists():
            cere_hud_imgs.append(str(mob_hud_p))

        cere_mob_hud_imgs = [str(p) for p in [
            bench_base / "mobile_platform_v1" / "mobile_3d_portrait.png",
            bench_base / "mobile_platform_v1" / "mobile_3d_landscape.png",
        ] if p.exists()]
        cere_cc_imgs = [str(p) for p in (cere_cc_photo_path, cere_cc_3d_path) if p.exists()]

        neural = run_gpu0_neural_judges(
            {
                "clap_dir": str(CLAP_DIR),
                "ast_dir": str(AST_DIR),
                "dinov2_dir": str(DINOV2_DIR),
                "audio_items": audio_items,
                "v3_images": v3_imgs,
                "v1_images": v1_imgs,
                "gold_images": gold_anchors.get("visuals", []),
                "hud_images": cere_hud_imgs,
                "gold_hud_images": gold_anchors.get("hud", []),
                "combat_burst_frames": [str(p) for p in cere_combat_frames],
                "gold_combat_bursts": gold_combat_bursts,
                "mobile_hud_images": cere_mob_hud_imgs,
                "gold_mobile_hud_images": gold_anchors.get("mobile_hud", []),
                "char_creator_images": cere_cc_imgs,
                "gold_char_creator_images": gold_anchors.get("char_creator", []),
            }
        )
        palette = evaluate_palette_harmony([Path(p) for p in v3_imgs])

        cere_hud_evals = [evaluate_hud_craft(Path(p)) for p in cere_hud_imgs]
        gold_hud_evals = [evaluate_hud_craft(Path(p)) for p in gold_anchors.get("hud", [])]
        cere_hud_mean = round(float(np.mean([e["hud_score"] for e in cere_hud_evals])) if cere_hud_evals else 0.0, 4)
        gold_hud_mean = round(float(np.mean([e["hud_score"] for e in gold_hud_evals])) if gold_hud_evals else 0.0, 4)

        cere_mob_hud_evals = [evaluate_hud_craft(Path(p)) for p in cere_mob_hud_imgs]
        gold_mob_hud_evals = [evaluate_hud_craft(Path(p)) for p in gold_anchors.get("mobile_hud", [])]
        cere_mob_hud_mean = round(float(np.mean([e["hud_score"] for e in cere_mob_hud_evals])) if cere_mob_hud_evals else 0.0, 4)
        gold_mob_hud_mean = round(float(np.mean([e["hud_score"] for e in gold_mob_hud_evals])) if gold_mob_hud_evals else 0.0, 4)

        cere_cc_evals = [evaluate_char_creator_craft(Path(p)) for p in cere_cc_imgs]
        gold_cc_evals = [evaluate_char_creator_craft(Path(p)) for p in gold_anchors.get("char_creator", [])]
        cere_cc_mean = round(float(np.mean([e["char_creator_score"] for e in cere_cc_evals])) if cere_cc_evals else 0.0, 4)
        gold_cc_mean = round(float(np.mean([e["char_creator_score"] for e in gold_cc_evals])) if gold_cc_evals else 0.0, 4)

        cere_combat_eval = evaluate_combat_vfx_burst(
            cere_combat_frames,
            dino_seq_velocity=neural["dinov2"].get("cere_combat_dino_vel"),
        )
        gold_cb_vel_map = neural["dinov2"].get("gold_combat_dino_vel_by_slug", {})
        gold_combat_evals = {
            slug: evaluate_combat_vfx_burst([Path(fp) for fp in fpaths], dino_seq_velocity=gold_cb_vel_map.get(slug))
            for slug, fpaths in gold_combat_bursts.items()
        }
        gold_combat_mean = round(
            float(np.mean([v["combat_vfx_score"] for v in gold_combat_evals.values()])) if gold_combat_evals else 0.0,
            4,
        )

    # 6. Aggregate Neural + DSP Observations
    clap_scores = neural["clap"]["scores"]
    ast_top5 = neural["ast"]["top5"]

    music_margins = [clap_scores[z]["margin"] for z in MUSIC_EVAL_PROMPTS if z in clap_scores]
    ast_music_kw = ("music", "instrument", "orchestra", "harp", "string", "guitar", "lute", "drum", "bell", "synth", "soundtrack", "brass", "flute", "violin", "piano", "percussion")
    ast_music_ok = sum(
        1 for z in MUSIC_EVAL_PROMPTS
        if any(any(kw in item["label"].lower() for kw in ast_music_kw) for item in ast_top5.get(z, []))
    )

    sfx_margins = [clap_scores[s]["margin"] for s in SFX_EVAL_PROMPTS if s in clap_scores]
    v_ast_ok = any("speech" in item["label"].lower() or "voice" in item["label"].lower() or "narration" in item["label"].lower() for item in ast_top5.get("mel_live_voice", []))

    obs = {
        "music": {
            "mean_clap_margin": round(float(np.mean(music_margins)) if music_margins else 0.0, 4),
            "per_zone_clap": {z: clap_scores[z] for z in MUSIC_EVAL_PROMPTS if z in clap_scores},
            "per_zone_ast_top3": {z: ast_top5.get(z, [])[:3] for z in MUSIC_EVAL_PROMPTS},
            "per_zone_dsp": music_dsp,
            "ast_music_verified_count": ast_music_ok,
            "all_loop_click_free": bool(music_dsp) and all(d["loop_jump"] < 0.08 for d in music_dsp.values()),
            "all_peak_safe": bool(music_dsp) and all(d["peak_dbfs"] <= -1.0 for d in music_dsp.values()),
            "zone_bgm_mean_cosine_dist": neural["clap"]["zone_bgm_mean_cosine_dist"],
            "gold_music_cosine_sim": neural["clap"].get("gold_music_cosine_sim"),
        },
        "sfx": {
            "mean_clap_margin": round(float(np.mean(sfx_margins)) if sfx_margins else 0.0, 4),
            "per_sfx_clap": {s: clap_scores[s] for s in SFX_EVAL_PROMPTS if s in clap_scores},
            "per_sfx_ast_top3": {s: ast_top5.get(s, [])[:3] for s in SFX_EVAL_PROMPTS},
            "per_sfx_dsp": sfx_dsp,
            "mean_spectral_spread_hz": round(float(np.mean([d["spectral_spread_hz"] for d in sfx_dsp.values()])) if sfx_dsp else 0.0, 1),
            "all_peak_safe": bool(sfx_dsp) and all(d["peak_dbfs"] <= -1.0 for d in sfx_dsp.values()),
            "sword_attack_ms": sfx_dsp.get("sfx_sword_slash", {}).get("attack_ms", 999.0),
            "pitch_variation_pct": int(chrome_probe.get("pitch_variation_pct", 0)),
            "gold_sfx_cosine_sim": neural["clap"].get("gold_sfx_cosine_sim"),
        },
        "voice": {
            "clap_margin": clap_scores.get("mel_live_voice", {}).get("margin", 0.0),
            "clap_detail": clap_scores.get("mel_live_voice", {}),
            "ast_top3": ast_top5.get("mel_live_voice", [])[:3],
            "ast_speech_verified": v_ast_ok,
            "dsp": voice_dsp,
            "peak_safe": voice_dsp["peak_dbfs"] <= -0.2,
            "zcr_std": voice_dsp["zcr_std"],
            "gold_voice_cosine_sim": neural["clap"].get("gold_voice_cosine_sim"),
        },
        "visual": {
            "v3_4shot_diversity": neural["dinov2"]["v3_4shot_diversity"],
            "v1_4shot_diversity": neural["dinov2"]["v1_4shot_diversity"],
            "v3_focal_saliency": neural["dinov2"]["v3_focal_saliency"],
            "v1_focal_saliency": neural["dinov2"]["v1_focal_saliency"],
            "gold_anchor_cosine_sim": neural["dinov2"]["gold_anchor_cosine_sim"],
            "palette": palette,
        },
        "mix": {
            "live_chrome_ducking_ok": bool(chrome_probe.get("live_chrome_ducking_ok")),
            "duck_gain_db": float(chrome_probe.get("duck_gain_db", 0.0)),
            **mix_sim,
        },
        "writing": writing_res,
        "kinesthetic": {
            "hitstop_ms": int(chrome_probe.get("hitstop_ms", 0)),
            "eased_css_transitions": bool(chrome_probe.get("eased_css_transitions")),
            "console_errors": len(console_errs),
        },
        "hud_ui": {
            "cereworld_hud_score": cere_hud_mean,
            "gold_hud_score": gold_hud_mean,
            "cereworld_hud_per_shot": cere_hud_evals,
            "gold_hud_cosine_sim": neural["dinov2"].get("gold_hud_cosine_sim"),
            "hud_desktop_png": str(cere_hud_path) if cere_hud_path.exists() else "",
        },
        "mobile_hud": {
            "cereworld_mobile_hud_score": cere_mob_hud_mean,
            "gold_mobile_hud_score": gold_mob_hud_mean,
            "gold_mobile_hud_cosine_sim": neural["dinov2"].get("gold_mobile_hud_cosine_sim"),
            "cereworld_per_shot": cere_mob_hud_evals,
        },
        "char_creator": {
            "cereworld_char_creator_score": cere_cc_mean,
            "gold_char_creator_score": gold_cc_mean,
            "gold_char_creator_cosine_sim": neural["dinov2"].get("gold_char_creator_cosine_sim"),
            "cereworld_per_shot": cere_cc_evals,
            "qa_playtest": char_creator_qa,
        },
        "combat_vfx": {
            "cereworld_combat_vfx_score": cere_combat_eval["combat_vfx_score"],
            "cereworld_detail": cere_combat_eval,
            "cereworld_dino_seq_velocity": neural["dinov2"].get("cere_combat_dino_vel"),
            "gold_combat_vfx_score": gold_combat_mean,
            "gold_combat_by_game": gold_combat_evals,
            "gold_combat_vfx_cosine_sim": neural["dinov2"].get("gold_combat_vfx_cosine_sim"),
            "combat_burst_strip_png": str(cere_combat_strip_path) if cere_combat_strip_path.exists() else "",
        },
    }

    # 7. Blind Pairwise Elo A/B Arena against Frozen Bronze (1200) / Silver (1500) / Gold (1800) Anchors!
    ladder_path = out_dir / "elo_ladder.json"
    ladder = json.loads(ladder_path.read_text(encoding="utf-8")) if ladder_path.exists() else {"ratings": {}, "matches": []}
    ratings = ladder.setdefault("ratings", {})
    ratings.setdefault("bronze_old_webaudio_bgm", BRONZE_ELO)
    ratings.setdefault("bronze_old_sawtooth_sfx", BRONZE_ELO)
    ratings.setdefault("silver_visual_v1", SILVER_ELO)
    ratings.setdefault("gold_steam_ost_1800", GOLD_ELO)
    ratings.setdefault("gold_steam_sfx_1800", GOLD_ELO)
    ratings.setdefault("gold_steam_voice_1800", GOLD_ELO)
    ratings.setdefault("gold_aaa_visuals_1800", GOLD_ELO)
    ratings.setdefault("gold_aaa_hud_1800", GOLD_ELO)
    ratings.setdefault("gold_aaa_combat_vfx_1800", GOLD_ELO)
    ratings.setdefault("gold_aaa_mobile_hud_1800", GOLD_ELO)
    ratings.setdefault("gold_aaa_char_creator_1800", GOLD_ELO)
    ratings.setdefault("cereworld_musicgen_bgm", SILVER_ELO)
    ratings.setdefault("cereworld_layered_sfx", SILVER_ELO)
    ratings.setdefault("cereworld_mel_voice", SILVER_ELO)
    ratings.setdefault("cereworld_visual_v3", SILVER_ELO)
    ratings.setdefault("cereworld_hud_ui", SILVER_ELO)
    ratings.setdefault("cereworld_combat_vfx", SILVER_ELO)
    ratings.setdefault("cereworld_mobile_hud", SILVER_ELO)
    ratings.setdefault("cereworld_char_creator", SILVER_ELO)

    gold_music_margins = [clap_scores[k]["margin"] for k in clap_scores if k.startswith("gold_music_")]
    gold_sfx_margins = [clap_scores[k]["margin"] for k in clap_scores if k.startswith("gold_sfx_")]
    gold_voice_margins = [clap_scores[k]["margin"] for k in clap_scores if k.startswith("gold_voice_")]

    matches = [
        run_blind_ab_match(
            domain="music",
            challenger_id="cereworld_musicgen_bgm",
            challenger_score=clap_scores.get("bgm_sanctum", {}).get("margin", 0.0),
            anchor_id="bronze_old_webaudio_bgm",
            anchor_score=clap_scores.get("bronze_old_bgm", {}).get("margin", 0.0),
            challenger_elo=ratings["cereworld_musicgen_bgm"],
            anchor_elo=BRONZE_ELO,
            anchor_frozen=True,
            seed=101,
        ),
        run_blind_ab_match(
            domain="sfx",
            challenger_id="cereworld_layered_sfx",
            challenger_score=clap_scores.get("sfx_sword_slash", {}).get("margin", 0.0),
            anchor_id="bronze_old_sawtooth_sfx",
            anchor_score=clap_scores.get("bronze_old_sfx", {}).get("margin", 0.0),
            challenger_elo=ratings["cereworld_layered_sfx"],
            anchor_elo=BRONZE_ELO,
            anchor_frozen=True,
            seed=202,
        ),
        run_blind_ab_match(
            domain="visual",
            challenger_id="cereworld_visual_v3",
            challenger_score=neural["dinov2"]["v3_4shot_diversity"] + 0.5 * neural["dinov2"]["v3_focal_saliency"],
            anchor_id="silver_visual_v1",
            anchor_score=neural["dinov2"]["v1_4shot_diversity"] + 0.5 * neural["dinov2"]["v1_focal_saliency"],
            challenger_elo=ratings["cereworld_visual_v3"],
            anchor_elo=SILVER_ELO,
            anchor_frozen=True,
            seed=303,
        ),
    ]
    if gold_music_margins:
        matches.append(
            run_blind_ab_match(
                domain="music_vs_gold",
                challenger_id="cereworld_musicgen_bgm",
                challenger_score=float(np.mean(music_margins)) if music_margins else 0.0,
                anchor_id="gold_steam_ost_1800",
                anchor_score=float(np.mean(gold_music_margins)),
                challenger_elo=matches[0]["challenger_elo_after"],
                anchor_elo=GOLD_ELO,
                anchor_frozen=True,
                seed=404,
            )
        )
    if gold_sfx_margins:
        matches.append(
            run_blind_ab_match(
                domain="sfx_vs_gold",
                challenger_id="cereworld_layered_sfx",
                challenger_score=float(np.mean(sfx_margins)) if sfx_margins else 0.0,
                anchor_id="gold_steam_sfx_1800",
                anchor_score=float(np.mean(gold_sfx_margins)),
                challenger_elo=matches[1]["challenger_elo_after"],
                anchor_elo=GOLD_ELO,
                anchor_frozen=True,
                seed=505,
            )
        )
    if gold_voice_margins:
        matches.append(
            run_blind_ab_match(
                domain="voice_vs_gold",
                challenger_id="cereworld_mel_voice",
                challenger_score=clap_scores.get("mel_live_voice", {}).get("margin", 0.0),
                anchor_id="gold_steam_voice_1800",
                anchor_score=float(np.mean(gold_voice_margins)),
                challenger_elo=ratings["cereworld_mel_voice"],
                anchor_elo=GOLD_ELO,
                anchor_frozen=True,
                seed=606,
            )
        )
    if neural["dinov2"].get("gold_focal_saliency", 0.0) > 0.0:
        matches.append(
            run_blind_ab_match(
                domain="visual_vs_gold",
                challenger_id="cereworld_visual_v3",
                challenger_score=neural["dinov2"]["v3_4shot_diversity"] + 0.5 * neural["dinov2"]["v3_focal_saliency"],
                anchor_id="gold_aaa_visuals_1800",
                anchor_score=neural["dinov2"]["gold_4shot_diversity"] + 0.5 * neural["dinov2"]["gold_focal_saliency"],
                challenger_elo=matches[2]["challenger_elo_after"],
                anchor_elo=GOLD_ELO,
                anchor_frozen=True,
                seed=707,
            )
        )
    if gold_hud_evals and cere_hud_evals:
        matches.append(
            run_blind_ab_match(
                domain="hud_vs_gold",
                challenger_id="cereworld_hud_ui",
                challenger_score=cere_hud_mean,
                anchor_id="gold_aaa_hud_1800",
                anchor_score=gold_hud_mean,
                challenger_elo=ratings["cereworld_hud_ui"],
                anchor_elo=GOLD_ELO,
                anchor_frozen=True,
                seed=808,
            )
        )
    if gold_combat_evals and len(cere_combat_frames) >= 2:
        matches.append(
            run_blind_ab_match(
                domain="combat_vfx_vs_gold",
                challenger_id="cereworld_combat_vfx",
                challenger_score=cere_combat_eval["combat_vfx_score"],
                anchor_id="gold_aaa_combat_vfx_1800",
                anchor_score=gold_combat_mean,
                challenger_elo=ratings["cereworld_combat_vfx"],
                anchor_elo=GOLD_ELO,
                anchor_frozen=True,
                seed=909,
            )
        )
    if gold_mob_hud_evals and cere_mob_hud_evals:
        matches.append(
            run_blind_ab_match(
                domain="mobile_hud_vs_gold",
                challenger_id="cereworld_mobile_hud",
                challenger_score=cere_mob_hud_mean,
                anchor_id="gold_aaa_mobile_hud_1800",
                anchor_score=gold_mob_hud_mean,
                challenger_elo=ratings["cereworld_mobile_hud"],
                anchor_elo=GOLD_ELO,
                anchor_frozen=True,
                seed=1010,
            )
        )
    if gold_cc_evals and cere_cc_evals:
        matches.append(
            run_blind_ab_match(
                domain="char_creator_vs_gold",
                challenger_id="cereworld_char_creator",
                challenger_score=cere_cc_mean,
                anchor_id="gold_aaa_char_creator_1800",
                anchor_score=gold_cc_mean,
                challenger_elo=ratings["cereworld_char_creator"],
                anchor_elo=GOLD_ELO,
                anchor_frozen=True,
                seed=1111,
            )
        )
    for m in matches:
        ratings[m["challenger_id"]] = m["challenger_elo_after"]
    ladder["matches"].extend(matches)
    ladder["gold_reference_anchors_dir"] = str(anchors_dir)
    ladder["gold_reference_files_found"] = gold_anchors
    ladder_path.write_text(json.dumps(ladder, indent=2), encoding="utf-8")

    report = score_creative_taste(obs)
    report["elo_arena"] = {
        "ladder_path": str(ladder_path),
        "ratings": ratings,
        "latest_matches": matches,
        "gold_reference_anchors_dir": str(anchors_dir),
        "gold_reference_files_count": sum(len(v) for v in gold_anchors.values()),
    }
    report["wall_s"] = round(time.perf_counter() - t0, 2)
    (out_dir / "creative_taste_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    # 1. GPU-1 and frozen baseline refusal
    refused = True
    for bad in ("cuda:1", "http://127.0.0.1:18307/v1", "/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json"):
        try:
            assert_safe_target(bad)
            refused = False
        except TasteBenchSafetyError:
            pass
    checks["gpu1_and_baseline_refused"] = refused
    if not refused:
        wrong_acc += 1

    # 2. Blind Pairwise Elo math & frozen anchor invariance
    m = run_blind_ab_match(
        domain="music",
        challenger_id="new_ost",
        challenger_score=0.42,
        anchor_id="bronze_osc",
        anchor_score=-0.15,
        challenger_elo=1500.0,
        anchor_elo=1200.0,
        anchor_frozen=True,
        seed=7,
    )
    checks["blind_elo_math_ok"] = m["challenger_won"] is True and m["challenger_elo_after"] > 1500.0 and m["anchor_elo"] == 1200.0
    if not checks["blind_elo_math_ok"]:
        wrong_acc += 1

    # 3. Anti-AI-Slop case-insensitive detection catches uppercase clichés
    slop = evaluate_writing_taste(["Certainly! As an AI, I'd be happy to delve into your quest."])
    clean = evaluate_writing_taste([
        "Keep your blade close near the east bridge. The wraiths hate lantern light.",
        "Sable drove up iron prices again—bring three ember shards if you want a fair trade.",
    ])
    checks["anti_slop_case_insensitive_ok"] = (not slop["anti_slop_clean"]) and len(slop["cliche_hits"]) >= 3 and clean["anti_slop_clean"]
    if not checks["anti_slop_case_insensitive_ok"]:
        wrong_acc += 1

    # 4. Real DSP & ducked mix simulation math
    sr = 16000
    t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    voice = 0.45 * np.sin(2.0 * math.pi * 240.0 * t)
    bgm = 0.20 * np.sin(2.0 * math.pi * 110.0 * t)
    mx = simulate_ducked_mix(voice, sr, bgm, sr, duck_db=-6.0)
    checks["mix_ducking_snr_ok"] = mx["speech_to_bgm_snr_db"] >= 12.0 and mx["clipping_free"]
    if not checks["mix_ducking_snr_ok"]:
        wrong_acc += 1

    # 5. Deterministic 7-pillar scoring sums cleanly to 100.0
    perf = score_creative_taste(
        {
            "music": {"mean_clap_margin": 0.25, "ast_music_verified_count": 4, "all_loop_click_free": True, "all_peak_safe": True, "zone_bgm_mean_cosine_dist": 0.28},
            "sfx": {"mean_clap_margin": 0.22, "mean_spectral_spread_hz": 1200.0, "all_peak_safe": True, "pitch_variation_pct": 8, "sword_attack_ms": 14.0},
            "voice": {"clap_margin": 0.18, "ast_speech_verified": True, "peak_safe": True, "zcr_std": 0.02},
            "visual": {"v3_4shot_diversity": 0.32, "v3_focal_saliency": 1.35, "palette": {"mean_saturation": 0.38, "dynamic_contrast": 0.72, "clipping_ratio": 0.02}},
            "mix": {"live_chrome_ducking_ok": True, "duck_gain_db": -6.0, "speech_to_bgm_snr_db": 11.5, "clipping_free": True},
            "writing": {"anti_slop_clean": True, "cliche_hits": []},
            "kinesthetic": {"hitstop_ms": 50, "eased_css_transitions": True, "console_errors": 0},
        }
    )
    checks["perfect_taste_scores_100"] = perf["total_taste_score_100"] == 100.0 and perf["ok"] is True
    if not checks["perfect_taste_scores_100"]:
        wrong_acc += 1

    # 6. Deterministic HUD craft & 4-frame Combat VFX burst scoring
    with tempfile.TemporaryDirectory(prefix="cere_taste_st_") as st_td:
        st_dir = Path(st_td)
        # Clean open-center image with crisp perimeter HUD bars beats center-cluttered image
        open_img = np.full((180, 320, 3), 50, dtype=np.uint8)
        open_img[6:22, 8:90] = 240
        open_img[6:22, 230:312] = 240
        open_img[156:172, 10:120] = 220
        clutter_img = open_img.copy()
        for y in range(52, 128, 6):
            clutter_img[y : y + 2, 92:228] = 245
        p_open, p_clut = st_dir / "open.png", st_dir / "clut.png"
        Image.fromarray(open_img).save(p_open)
        Image.fromarray(clutter_img).save(p_clut)
        h_open = evaluate_hud_craft(p_open)
        h_clut = evaluate_hud_craft(p_clut)
        checks["hud_craft_prefers_open_center"] = h_open["center_open"] > h_clut["center_open"] and h_open["hud_score"] > h_clut["hud_score"]
        if not checks["hud_craft_prefers_open_center"]:
            wrong_acc += 1

        # Animated emissive combat burst beats static dark frames
        f_static, f_action = [], []
        for k in range(4):
            s_arr = np.full((120, 200, 3), 24, dtype=np.uint8)
            sp = st_dir / f"s_{k}.png"
            Image.fromarray(s_arr).save(sp)
            f_static.append(sp)
            a_arr = np.full((120, 200, 3), 24, dtype=np.uint8)
            x0 = 25 + k * 34
            a_arr[30:90, x0 : x0 + 42] = [255, 195, 30]
            ap = st_dir / f"a_{k}.png"
            Image.fromarray(a_arr).save(ap)
            f_action.append(ap)
        cb_st = evaluate_combat_vfx_burst(f_static, dino_seq_velocity=0.0)
        cb_act = evaluate_combat_vfx_burst(f_action, dino_seq_velocity=0.18)
        checks["combat_vfx_prefers_animated_emissive"] = cb_act["combat_vfx_score"] > cb_st["combat_vfx_score"] + 0.35
        if not checks["combat_vfx_prefers_animated_emissive"]:
            wrong_acc += 1

        # Character Creator scorer prefers rich centered hero + balanced left/right rails over flat blank screen
        cc_good = np.full((180, 320, 3), 14, dtype=np.uint8)
        cc_good[24:156, 124:196] = [210, 175, 130]  # centered hero figure
        for y in range(18, 162, 12):
            cc_good[y : y + 4, 8:72] = 190
            cc_good[y : y + 4, 248:312] = 190
        cc_flat = np.full((180, 320, 3), 120, dtype=np.uint8)
        p_cg, p_cf = st_dir / "cc_good.png", st_dir / "cc_flat.png"
        Image.fromarray(cc_good).save(p_cg)
        Image.fromarray(cc_flat).save(p_cf)
        sc_cg = evaluate_char_creator_craft(p_cg)
        sc_cf = evaluate_char_creator_craft(p_cf)
        checks["char_creator_prefers_balanced_studio"] = sc_cg["char_creator_score"] > sc_cf["char_creator_score"] + 0.45
        if not checks["char_creator_prefers_balanced_studio"]:
            wrong_acc += 1

    return {
        "schema": "cereworld.creative_taste_bench.selftest.v1",
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld 7-Pillar Creative Taste Benchmark + Blind Pairwise Elo A/B Arena")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-live", action="store_true")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.run_live:
        res = run_live_taste_benchmark(base_url=args.base_url, out_dir=Path(args.out_dir))
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
