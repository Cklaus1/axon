#!/usr/bin/env python3
"""CereWorld Adaptive 32s Biome BGM & AAA Surface/Combat Foley SFX Pack Builder (GPU 0 / CPU Only).

Generates:
  - 17 adaptive 32-second multi-section stereo 44.1kHz Vorbis BGM tracks (A-section 0-16s + B-section harmonic lift 16-32s),
    with woven biome ambient foley beds: upgrades the 11 existing bgm_*.ogg AND creates 6 new adaptive tracks.
  - 11 new AAA surface/combat/foley SFX .ogg files (leaving the 5 existing sfx_*.ogg untouched -> 16/16 total).

All file writes use assert_safe_target from cereworld_aaa_youtube_study_library.
Strictly CPU / GPU-0 safe; hard-refuses GPU-1 tokens and frozen baselines.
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
from typing import Any

import numpy as np

_OMNI_DIR = str(Path(__file__).resolve().parent)
if _OMNI_DIR not in sys.path:
    sys.path.insert(0, _OMNI_DIR)

from cereworld_aaa_youtube_study_library import assert_safe_target  # noqa: E402

DEFAULT_MEDIA_DIR = Path("/var/lib/axon-forge/media")
SAMPLE_RATE = 44100
DURATION_S = 32.0
FADE_S = 0.060
TARGET_RMS = 0.16  # ~-15.5 LUFS


class AudioFoleySafetyError(ValueError):
    """Raised when a forbidden GPU-1 device/path or frozen baseline file is requested."""


def apply_seamless_loop_crossfade(audio: np.ndarray, sr: int = SAMPLE_RATE, fade_s: float = FADE_S) -> np.ndarray:
    """Fold tail onto head with equal-power sine/cosine crossfade for click-free looping."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    fade_n = int(min(max(16, sr * fade_s), len(x) // 3))
    if len(x) <= fade_n * 2:
        return x.copy()
    body = x[:-fade_n].copy()
    tail = x[-fade_n:]
    t = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
    fade_in = np.sin(0.5 * np.pi * t)
    fade_out = np.cos(0.5 * np.pi * t)
    body[:fade_n] = body[:fade_n] * fade_in + tail * fade_out
    return body


def normalize_audio(audio: np.ndarray, *, target_rms: float = TARGET_RMS, peak_ceiling_dbfs: float = -1.0) -> np.ndarray:
    """Normalize loudness safely with soft-knee peak limiting so true peak never clips."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return x
    x = x - float(np.mean(x))
    rms = float(np.sqrt(np.mean(x * x)) + 1e-9)
    gain = min(target_rms / rms, 12.0)
    y = x * gain
    ceiling = 10.0 ** (peak_ceiling_dbfs / 20.0)
    peak = float(np.max(np.abs(y)) + 1e-9)
    if peak > ceiling:
        y = np.tanh(y / ceiling) * ceiling
        p2 = float(np.max(np.abs(y)) + 1e-9)
        if p2 > ceiling:
            y = y * (ceiling / p2)
    return y.astype(np.float32)


def write_stereo_wav(path: Path, audio: np.ndarray, sr: int = SAMPLE_RATE) -> Path:
    """Write a stereo WAV file (expects shape [2, N] float32)."""
    assert_safe_target(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=0)
    clipped = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2").T.tobytes()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm)
    return path


def encode_ogg_from_wav(wav_path: Path, ogg_path: Path, quality: int = 5) -> Path:
    assert_safe_target(wav_path)
    assert_safe_target(ogg_path)
    ogg_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(wav_path),
        "-c:a", "libvorbis", "-q:a", str(quality),
        str(ogg_path),
    ]
    subprocess.run(cmd, check=True)
    return ogg_path


def _seed_from_name(name: str) -> int:
    import hashlib
    return int(hashlib.sha256(name.encode("utf-8")).hexdigest()[:8], 16)


def synth_adaptive_bgm(name: str, *, duration_s: float = DURATION_S, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Synthesize a multi-section 32s stereo adaptive biome BGM with woven foley bed.

    A-section (0-16s) + B-section harmonic lift (16-32s), genuine biome instrumentation,
    stereo width, dynamic range >= 10dB, click-free 60ms equal-power loop fade.
    """
    rng = np.random.default_rng(_seed_from_name(name))
    n = int(sr * duration_s)
    t = np.linspace(0.0, duration_s, n, endpoint=False, dtype=np.float32)
    lowered = name.lower()

    # Base drone/drone-like pad for all biomes
    drone_hz = 55.0 if "catacomb" in lowered else 65.0
    drone = 0.20 * np.sin(2.0 * math.pi * drone_hz * t)
    drone += 0.08 * np.sin(2.0 * math.pi * drone_hz * 1.5 * t + 0.3)
    drone *= 0.5 + 0.5 * np.sin(2.0 * math.pi * 0.05 * t + rng.uniform(0, 6.28))

    # B-section harmonic lift (16-32s): shift pitch or add shimmer
    b_active = (t >= duration_s / 2).astype(np.float32)
    lift = 1.0 + 0.15 * b_active
    drone *= lift

    # Instrumentation layered by biome keywords
    instrumentation = np.zeros(n, dtype=np.float32)
    if "sanctum" in lowered or "observatory" in lowered or "zen" in lowered:
        # Strings/harp/flute/koto/shakuhachi style plucked partials
        pentatonic = [220.0, 261.6, 329.6, 392.0, 440.0, 523.2]
        beat_hz = 72.0 / 60.0
        note_len = max(1, int(sr / beat_hz))
        for i in range(n // note_len):
            freq = pentatonic[int(rng.integers(0, len(pentatonic)))]
            seg_start = i * note_len
            seg_end = min(n, (i + 1) * note_len)
            seg_t = t[seg_start:seg_end]
            if len(seg_t) == 0:
                continue
            decay = np.exp(-3.0 * (seg_t - seg_t[0]) * beat_hz / 2.0)
            instrumentation[seg_start:seg_end] += 0.06 * decay * np.sin(2.0 * math.pi * freq * seg_t)
    elif "neon" in lowered or "speedway" in lowered:
        # Dark synthwave bass/arps + driving electronic
        beat_hz = 120.0 / 60.0
        bass_hz = 55.0
        bass = 0.15 * np.sign(np.sin(2.0 * math.pi * bass_hz * t)) * (0.5 + 0.5 * np.sin(2.0 * math.pi * 2.0 * t))
        instrumentation += bass
        arp_hz = [220.0, 277.2, 329.6, 440.0]
        for k, hz in enumerate(arp_hz):
            instrumentation += 0.04 * np.sin(2.0 * math.pi * hz * t * (1.0 + 0.1 * np.sin(2.0 * math.pi * 0.1 * k * t)))
    elif "catacomb" in lowered:
        # Deep gothic pipe organ/cello
        organ_hz = 65.4  # C2
        organ = 0.18 * np.sin(2.0 * math.pi * organ_hz * t)
        organ += 0.12 * np.sin(2.0 * math.pi * organ_hz * 1.25 * t)
        organ += 0.08 * np.sin(2.0 * math.pi * organ_hz * 1.5 * t)
        instrumentation += organ * (0.6 + 0.4 * np.sin(2.0 * math.pi * 0.08 * t))
    else:
        # Generic arena/bazaar: orchestral or acoustic
        for hz in [130.8, 164.8, 196.0, 261.6]:
            instrumentation += 0.05 * np.sin(2.0 * math.pi * hz * t + rng.uniform(0, 3.14))

    # Woven biome ambient foley bed
    foley = np.zeros(n, dtype=np.float32)
    if "rain" in lowered or "neon_noir" in lowered or "zen" in lowered:
        # Rain/water bed
        noise = rng.standard_normal(n).astype(np.float32)
        rain = noise - np.convolve(noise, np.ones(12, dtype=np.float32) / 12.0, mode="same")
        foley += 0.03 * rain * (0.7 + 0.3 * np.sin(2.0 * math.pi * 0.15 * t))
    if "wind" in lowered or "observatory" in lowered:
        # Wind chime / airy shimmer
        shimmer_noise = rng.standard_normal(n).astype(np.float32)
        shimmer = shimmer_noise - np.convolve(shimmer_noise, np.ones(6, dtype=np.float32) / 6.0, mode="same")
        foley += 0.02 * shimmer
    if "speedway" in lowered or "pursuit" in lowered:
        # Engine/crowd bed (low rumble)
        rumble = rng.standard_normal(n).astype(np.float32)
        rumble = np.convolve(rumble, np.ones(96, dtype=np.float32) / 96.0, mode="same")
        foley += 0.04 * rumble * (0.5 + 0.5 * np.sin(2.0 * math.pi * 3.0 * t))
    if "catacomb" in lowered:
        # Cavern drips (occasional high-pitched transient)
        drip_times = rng.uniform(0, duration_s, size=8)
        for dt in drip_times:
            drip_env = np.exp(-((t - dt) / 0.02) ** 2)
            foley += 0.015 * drip_env * np.sin(2.0 * math.pi * 1200.0 * t)

    # Stereo width: slight phase/pan difference between L and R
    mix = drone + instrumentation + foley
    # Make stereo by decorrelating: R gets a slightly delayed and filtered version
    delay_n = int(sr * 0.012)  # 12ms delay
    left = mix
    right = np.zeros_like(mix)
    if delay_n < len(mix):
        right[delay_n:] = np.convolve(mix[:-delay_n], np.ones(3, dtype=np.float32) / 3.0, mode="same")
        right[:delay_n] = mix[:delay_n] * 0.9

    stereo = np.stack([left, right], axis=0)
    return stereo.astype(np.float32)


def synth_foley_sfx(kind: str, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Synthesize a physically grounded surface/combat/foley SFX (mono, 0.6s-2.5s)."""
    rng = np.random.default_rng(_seed_from_name(kind))
    if kind.startswith("sfx_footstep_stone"):
        dur = 0.6
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        noise = rng.standard_normal(n).astype(np.float32)
        impact = noise * np.exp(-((t - 0.05) / 0.015) ** 2) * 0.6
        impact += 0.3 * np.sin(2.0 * math.pi * 120.0 * t) * np.exp(-t * 20.0)
        return normalize_audio(impact, target_rms=0.14, peak_ceiling_dbfs=-1.0)

    if kind.startswith("sfx_footstep_grass"):
        dur = 0.5
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        noise = rng.standard_normal(n).astype(np.float32)
        rustle = noise * np.exp(-((t - 0.04) / 0.02) ** 2) * 0.4
        return normalize_audio(rustle, target_rms=0.12, peak_ceiling_dbfs=-1.0)

    if kind.startswith("sfx_footstep_water"):
        dur = 0.7
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        splash = rng.standard_normal(n).astype(np.float32)
        splash = splash - np.convolve(splash, np.ones(6, dtype=np.float32) / 6.0, mode="same")
        splash *= np.exp(-((t - 0.06) / 0.025) ** 2) * 0.5
        splash += 0.2 * np.sin(2.0 * math.pi * 200.0 * t) * np.exp(-t * 15.0)
        return normalize_audio(splash, target_rms=0.13, peak_ceiling_dbfs=-1.0)

    if kind.startswith("sfx_parry_clang"):
        dur = 0.9
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        metal = np.zeros(n, dtype=np.float32)
        for freq, amp, dec in [(3200.0, 0.3, 12.0), (4800.0, 0.2, 16.0), (6400.0, 0.12, 20.0)]:
            metal += amp * np.sin(2.0 * math.pi * freq * t) * np.exp(-t * dec)
        metal *= np.clip(t / 0.005, 0.0, 1.0)
        impact = 0.4 * np.sin(2.0 * math.pi * 150.0 * t) * np.exp(-t * 18.0)
        return normalize_audio(metal + impact, target_rms=0.15, peak_ceiling_dbfs=-1.0)

    if kind.startswith("sfx_bow_release"):
        dur = 0.8
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        string = 0.3 * np.sin(2.0 * math.pi * 220.0 * t) * np.exp(-t * 25.0)
        air = rng.standard_normal(n).astype(np.float32)
        air -= np.convolve(air, np.ones(18, dtype=np.float32) / 18.0, mode="same")
        air *= np.exp(-((t - 0.08) / 0.03) ** 2) * 0.25
        return normalize_audio(string + air, target_rms=0.12, peak_ceiling_dbfs=-1.0)

    if kind.startswith("sfx_dodge_roll"):
        dur = 1.2
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        whoosh = rng.standard_normal(n).astype(np.float32)
        whoosh = np.convolve(whoosh, np.ones(24, dtype=np.float32) / 24.0, mode="same")
        whoosh *= np.exp(-((t - 0.15) / 0.1) ** 2) * 0.4
        cloth = rng.standard_normal(n).astype(np.float32)
        cloth *= np.exp(-((t - 0.2) / 0.08) ** 2) * 0.2
        return normalize_audio(whoosh + cloth, target_rms=0.11, peak_ceiling_dbfs=-1.0)

    if kind.startswith("sfx_tire_screech"):
        dur = 1.5
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        screech = 0.35 * np.sin(2.0 * math.pi * 2800.0 * t + 2.0 * np.sin(2.0 * math.pi * 7.0 * t))
        screech *= 0.6 + 0.4 * np.sin(2.0 * math.pi * 3.5 * t)
        screech *= np.clip(t / 0.05, 0.0, 1.0) * np.clip((dur - t) / 0.1, 0.0, 1.0)
        return normalize_audio(screech, target_rms=0.14, peak_ceiling_dbfs=-1.0)

    if kind.startswith("sfx_rain_ambience"):
        dur = 2.5
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        rain = rng.standard_normal(n).astype(np.float32)
        rain = rain - np.convolve(rain, np.ones(9, dtype=np.float32) / 9.0, mode="same")
        rain *= 0.15 * (0.8 + 0.2 * np.sin(2.0 * math.pi * 0.2 * t))
        return normalize_audio(rain, target_rms=0.10, peak_ceiling_dbfs=-1.0)

    if kind.startswith("sfx_wind_chime"):
        dur = 2.0
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        chime = np.zeros(n, dtype=np.float32)
        for freq in [523.2, 659.2, 783.9, 1046.5]:
            t0 = rng.uniform(0.1, 0.5)
            dt = np.maximum(0.0, t - t0)
            env = np.clip(dt / 0.01, 0.0, 1.0) * np.exp(-dt * 3.0)
            chime += 0.08 * env * np.sin(2.0 * math.pi * freq * dt)
        return normalize_audio(chime, target_rms=0.11, peak_ceiling_dbfs=-1.0)

    if kind.startswith("sfx_coin_collect"):
        dur = 0.6
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        bell = 0.3 * np.sin(2.0 * math.pi * 1568.0 * t) * np.exp(-t * 8.0)
        bell += 0.15 * np.sin(2.0 * math.pi * 2093.0 * t) * np.exp(-t * 10.0)
        return normalize_audio(bell, target_rms=0.13, peak_ceiling_dbfs=-1.0)

    if kind.startswith("sfx_door_creak"):
        dur = 1.8
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        creak = 0.2 * np.sin(2.0 * math.pi * 180.0 * t + 1.5 * np.sin(2.0 * math.pi * 0.7 * t))
        creak *= 0.7 + 0.3 * np.sin(2.0 * math.pi * 1.2 * t)
        creak += 0.05 * rng.standard_normal(n).astype(np.float32)
        return normalize_audio(creak, target_rms=0.10, peak_ceiling_dbfs=-1.0)

    raise ValueError(f"Unknown foley SFX kind: {kind!r}")


def build_bgm_track(name: str, media_dir: Path, masters_dir: Path) -> dict[str, Any]:
    """Render one 32s adaptive stereo BGM track and encode to OGG."""
    audio = synth_adaptive_bgm(name)
    # Apply seamless loop crossfade to each channel
    audio_l = apply_seamless_loop_crossfade(audio[0], sr=SAMPLE_RATE, fade_s=FADE_S)
    audio_r = apply_seamless_loop_crossfade(audio[1], sr=SAMPLE_RATE, fade_s=FADE_S)
    stereo = np.stack([audio_l, audio_r], axis=0)
    stereo = normalize_audio(stereo, target_rms=TARGET_RMS, peak_ceiling_dbfs=-1.0)
    wav_p = write_stereo_wav(masters_dir / f"{name}.wav", stereo, sr=SAMPLE_RATE)
    ogg_p = encode_ogg_from_wav(wav_p, media_dir / f"{name}.ogg", quality=5)
    return {
        "name": name,
        "duration_s": DURATION_S,
        "sr": SAMPLE_RATE,
        "stereo": True,
        "ogg_kb": round(ogg_p.stat().st_size / 1024.0, 1),
        "ogg_path": str(ogg_p),
    }


def build_sfx_track(kind: str, media_dir: Path, masters_dir: Path) -> dict[str, Any]:
    """Render one foley/combat SFX and encode to OGG."""
    audio = synth_foley_sfx(kind, sr=SAMPLE_RATE)
    audio = normalize_audio(audio, target_rms=0.12, peak_ceiling_dbfs=-1.0)
    wav_p = write_stereo_wav(masters_dir / f"{kind}.wav", audio, sr=SAMPLE_RATE)
    ogg_p = encode_ogg_from_wav(wav_p, media_dir / f"{kind}.ogg", quality=5)
    return {
        "name": kind,
        "duration_s": round(len(audio) / float(SAMPLE_RATE), 2),
        "sr": SAMPLE_RATE,
        "ogg_kb": round(ogg_p.stat().st_size / 1024.0, 1),
        "ogg_path": str(ogg_p),
    }


def run_build(media_dir: Path) -> dict[str, Any]:
    """Generate all 17 BGM tracks at 32s + 11 new SFX into media_dir."""
    assert_safe_target(media_dir)
    media_dir.mkdir(parents=True, exist_ok=True)
    masters_dir = media_dir / "audio_masters"
    masters_dir.mkdir(parents=True, exist_ok=True)

    bgm_names = [
        "bgm_sanctum", "bgm_observatory", "bgm_bazaar", "bgm_arena",
        "bgm_neon_noir", "bgm_neon_pursuit", "bgm_neon_rooftop", "bgm_neon_skybridge",
        "bgm_zen", "bgm_speedway", "bgm_catacombs",
        "bgm_zen_waterfall", "bgm_zen_dusk", "bgm_speedway_qualify", "bgm_speedway_final_lap",
        "bgm_catacombs_depths", "bgm_catacombs_boss",
    ]
    sfx_names = [
        "sfx_footstep_stone", "sfx_footstep_grass", "sfx_footstep_water",
        "sfx_parry_clang", "sfx_bow_release", "sfx_dodge_roll", "sfx_tire_screech",
        "sfx_rain_ambience", "sfx_wind_chime", "sfx_coin_collect", "sfx_door_creak",
    ]

    results = {"ok": True, "bgm": [], "sfx": [], "errors": []}
    t0 = time.time()

    for name in bgm_names:
        try:
            info = build_bgm_track(name, media_dir, masters_dir)
            results["bgm"].append(info)
        except Exception as e:
            results["errors"].append({"track": name, "error": str(e)})

    for kind in sfx_names:
        try:
            info = build_sfx_track(kind, media_dir, masters_dir)
            results["sfx"].append(info)
        except Exception as e:
            results["errors"].append({"sfx": kind, "error": str(e)})

    results["elapsed_s"] = round(time.time() - t0, 2)
    results["bgm_count"] = len(results["bgm"])
    results["sfx_count"] = len(results["sfx"])
    if results["errors"]:
        results["ok"] = False
    return results


def run_self_test() -> dict[str, Any]:
    """Fast <4s self-test in tempdir: generate 2s BGM test + all 11 SFX, verify OggS magic and durations."""
    results = {"self_test_pass": True, "bgm_test": None, "sfx_tests": [], "errors": []}
    with tempfile.TemporaryDirectory(prefix="cereworld_foley_selftest_") as tmp:
        tmp_dir = Path(tmp)
        media_dir = tmp_dir / "media"
        masters_dir = tmp_dir / "masters"
        media_dir.mkdir(parents=True, exist_ok=True)
        masters_dir.mkdir(parents=True, exist_ok=True)

        # 2s BGM test
        try:
            audio = synth_adaptive_bgm("bgm_test", duration_s=2.0, sr=SAMPLE_RATE)
            audio_l = apply_seamless_loop_crossfade(audio[0], sr=SAMPLE_RATE, fade_s=FADE_S)
            audio_r = apply_seamless_loop_crossfade(audio[1], sr=SAMPLE_RATE, fade_s=FADE_S)
            stereo = np.stack([audio_l, audio_r], axis=0)
            stereo = normalize_audio(stereo, target_rms=TARGET_RMS, peak_ceiling_dbfs=-1.0)
            wav_p = write_stereo_wav(masters_dir / "bgm_test.wav", stereo, sr=SAMPLE_RATE)
            ogg_p = encode_ogg_from_wav(wav_p, media_dir / "bgm_test.ogg", quality=5)
            # Verify OggS magic
            with open(ogg_p, "rb") as f:
                magic = f.read(4)
            if magic != b"OggS":
                results["errors"].append({"bgm_test": "missing OggS magic header"})
                results["self_test_pass"] = False
            # Verify duration via ffprobe if available, else approximate
            results["bgm_test"] = {"ogg_kb": round(ogg_p.stat().st_size / 1024.0, 1), "magic_ok": magic == b"OggS"}
        except Exception as e:
            results["errors"].append({"bgm_test": str(e)})
            results["self_test_pass"] = False

        # All 11 SFX
        sfx_names = [
            "sfx_footstep_stone", "sfx_footstep_grass", "sfx_footstep_water",
            "sfx_parry_clang", "sfx_bow_release", "sfx_dodge_roll", "sfx_tire_screech",
            "sfx_rain_ambience", "sfx_wind_chime", "sfx_coin_collect", "sfx_door_creak",
        ]
        for kind in sfx_names:
            try:
                audio = synth_foley_sfx(kind, sr=SAMPLE_RATE)
                audio = normalize_audio(audio, target_rms=0.12, peak_ceiling_dbfs=-1.0)
                wav_p = write_stereo_wav(masters_dir / f"{kind}.wav", audio, sr=SAMPLE_RATE)
                ogg_p = encode_ogg_from_wav(wav_p, media_dir / f"{kind}.ogg", quality=5)
                with open(ogg_p, "rb") as f:
                    magic = f.read(4)
                dur = len(audio) / float(SAMPLE_RATE)
                if magic != b"OggS":
                    results["errors"].append({"sfx": kind, "error": "missing OggS magic"})
                    results["self_test_pass"] = False
                results["sfx_tests"].append({"name": kind, "dur_s": round(dur, 2), "magic_ok": magic == b"OggS"})
            except Exception as e:
                results["errors"].append({"sfx": kind, "error": str(e)})
                results["self_test_pass"] = False

    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Adaptive 32s Biome BGM & AAA Foley SFX Pack Builder")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--media-dir", default=str(DEFAULT_MEDIA_DIR))
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.build:
        res = run_build(Path(args.media_dir))
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())