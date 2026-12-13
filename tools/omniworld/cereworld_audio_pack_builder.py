#!/usr/bin/env python3
"""CereWorld AAA Audio & MusicGen Soundtrack Pack Builder (GPU 0 / CPU Only).

Generates:
  - Seamless 12-second looping zone soundtracks via GPU-0 `facebook/musicgen-medium`:
      * `bgm_sanctum.ogg` (Lush fantasy sanctuary harp, warm strings & flute)
      * `bgm_observatory.ogg` (Ethereal starlight celesta, warm cosmic pads & strings)
      * `bgm_bazaar.ogg` (Medieval fantasy tavern acoustic lute, guitar & light hand drum)
      * `bgm_arena.ogg` (Epic orchestral boss battle taiko war drums, brass & cello)
      * `bgm_catacombs.ogg` (Solemn gothic cathedral dungeon pipe organ, sunken bronze bells, low cello drone)
  - 5 punchy broadband AAA Sound Effects (MusicGen + layered foley transient shaping):
      * `sfx_sword_slash.ogg` (Crisp steel whoosh + metallic ring shimmer + sub-thump)
      * `sfx_spell_cast.ogg` (Crystalline arcane chime cascade + rising resonant swoosh)
      * `sfx_chest_open.ogg` (Warm wooden latch + golden harmonic treasure arpeggio)
      * `sfx_level_up.ogg` (Heroic orchestral brass & bell victory fanfare via MusicGen)
      * `sfx_car_rev.ogg` (Deep V8 GT sports car engine acceleration rev via MusicGen)

Applies true 1.2-second equal-power loop crossfading, peak-safe loudness normalization
(-1.5 dBFS peak ceiling), lossless WAV masters in `audio_masters/`, and compact OGG Vorbis
encoding via `ffmpeg` for fast browser streaming.

Strictly GPU 0 / CPU only. Hard-refuses GPU-1 tokens and frozen baseline files.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import tempfile
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = ("cuda:1", "gpu1", "gpu-1", "cere-t4", "prod-t4", ":18307", ":18308")
FROZEN_BASELINES: frozenset[str] = frozenset(
    {"axon_tools_perf_baseline.json", "trainbench_baseline.json", "trainbench_track_b_baseline.json"}
)
DEFAULT_MEDIA_DIR = Path("/var/lib/axon-forge/media")
DEFAULT_MUSICGEN_DIR = Path("/mnt/nas/Models/hf-research/facebook--musicgen-medium")
DEFAULT_VENV_PY = Path("/opt/cere-layerb-venv/bin/python")
SAMPLE_RATE = 32000

ZONE_TRACK_PROMPTS: dict[str, str] = {
    "bgm_sanctum": (
        "Lush fantasy RPG sanctuary soundtrack, warm orchestral strings, Celtic harp arpeggios, "
        "soft woodwind flute melody, peaceful twilight atmosphere, Genshin Impact and World of Warcraft OST style, studio mastered"
    ),
    "bgm_observatory": (
        "Ethereal cosmic starlight observatory ambient score, shimmering celesta bells, warm synthesizer pads, "
        "delicate violin harmonics, wonder and mystery, Zelda Tears of the Kingdom sky temple OST, studio mastered"
    ),
    "bgm_bazaar": (
        "Warm medieval fantasy marketplace tavern acoustic music, acoustic lute, nylon string guitar, "
        "gentle bodhran hand drum, cheerful friendly town ambiance, World of Warcraft Goldshire and Genshin Mondstadt OST"
    ),
    "bgm_arena": (
        "Epic heroic fantasy boss battle orchestral soundtrack, taiko war drums, bold brass French horns, "
        "driving cello ostinato, high energy cinematic RPG combat music, studio mastered"
    ),
    "bgm_speedway": (
        "Energetic neon sunset synthwave and outrun arcade racing soundtrack, punchy electronic drums, "
        "driving analog bassline, shimmering retro lead synthesizer, Rocket League and Outrun OST style, studio mastered"
    ),
    "bgm_zen": (
        "Serene Japanese sanctuary ambient soundtrack, expressive shakuhachi bamboo flute, delicate plucked koto strings, "
        "warm harmonic pads and soft temple wind chimes, peaceful meditative atmosphere, Hollow Knight and Ghost of Tsushima OST style, studio mastered"
    ),
    "bgm_neon_noir": (
        "Slow lush vintage CS-80 style analog brass swells, glacial rain-washed synthesizer pads, deep melancholic minor-key sub-bass drone, "
        "distant soft rain shimmer, nocturnal cyberpunk neo-noir cinema atmosphere, wide dynamic range, studio mastered"
    ),
    "bgm_neon_skybridge": (
        "Sweeping soaring vintage analog synthesizer pads, luminous arpeggiated glass-bell motifs, slow warm cinematic brass swell, "
        "awe-inspiring nocturnal futuristic megacity skyline wonder, studio mastered"
    ),
    "bgm_neon_pursuit": (
        "Tense dark cyberpunk synthwave bassline pulse, industrial rain-soaked electronic percussion, pulsing analog arpeggios, "
        "urgent neo-noir detective alley chase energy, studio mastered"
    ),
    "bgm_neon_rooftop": (
        "Emotional elegiac slow analog synthesizer brass melody, warm shimmering ambient pads, haunting reflective sci-fi neo-noir rooftop finale, "
        "studio mastered"
    ),
    "bgm_catacombs": (
        "Solemn dark gothic cathedral dungeon soundtrack, deep reverberant pipe organ chords, distant tolling bronze sunken bells, "
        "moody low cello drone, Dark Souls and Hollow Knight subterranean atmosphere, wide dynamic range, studio mastered"
    ),
}

MUSICGEN_SFX_PROMPTS: dict[str, tuple[str, int]] = {
    "sfx_level_up": (
        "Heroic triumphant medieval fantasy RPG level up fanfare, bright orchestral brass horns, shimmering harp glissando and golden bells, short crisp victory chime",
        140,
    ),
    "sfx_car_rev": (
        "Punchy high-energy arcade supercar twin-turbo V8 exhaust roar with crisp gearshift whoosh and turbo boost, clean studio racing game action SFX",
        130,
    ),
}


class AudioPackSafetyError(ValueError):
    """Raised when a forbidden GPU-1 device/path or frozen baseline file is requested."""


def assert_safe_target(value: str | Path) -> str:
    s = str(value)
    low = s.lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise AudioPackSafetyError(f"Refusing forbidden GPU-1 token in {s!r}")
    if Path(s).name in FROZEN_BASELINES:
        raise AudioPackSafetyError(f"Refusing frozen baseline file {s!r}")
    return s


def apply_seamless_loop_crossfade(audio: np.ndarray, sr: int = SAMPLE_RATE, fade_s: float = 1.2) -> np.ndarray:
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


def normalize_audio(audio: np.ndarray, *, target_rms_dbfs: float = -16.0, peak_ceiling_dbfs: float = -1.5) -> np.ndarray:
    """Normalize loudness safely with soft-knee peak limiting so true peak never clips."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return x
    x = x - float(np.mean(x))
    rms = float(np.sqrt(np.mean(x * x)) + 1e-9)
    target_rms = 10.0 ** (target_rms_dbfs / 20.0)
    gain = min(target_rms / rms, 12.0)
    y = x * gain
    ceiling = 10.0 ** (peak_ceiling_dbfs / 20.0)
    peak = float(np.max(np.abs(y)) + 1e-9)
    if peak > ceiling:
        # Soft saturation + exact ceiling clamp
        y = np.tanh(y / ceiling) * ceiling
        p2 = float(np.max(np.abs(y)) + 1e-9)
        if p2 > ceiling:
            y = y * (ceiling / p2)
    return y.astype(np.float32)


def write_wav_pcm16(path: Path, audio: np.ndarray, sr: int = SAMPLE_RATE) -> Path:
    assert_safe_target(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def encode_ogg_from_wav(wav_path: Path, ogg_path: Path, quality: int = 4) -> Path:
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


def _prompt_seed(prompt: str) -> int:
    """Stable non-negative seed derived from a track prompt (deterministic offline render)."""
    import hashlib
    return int(hashlib.sha256(str(prompt).encode("utf-8")).hexdigest()[:8], 16)


def synth_adaptive_bgm(prompt: str, *, duration_s: float = 12.0, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Deterministic offline analog-synth-noir BGM renderer (MusicGen GPU-free fallback).

    Synthesizes a layered vintage-synth bed seeded from the prompt text: minor-key
    sub-bass drone, detuned sawtooth brass swell, slow filtered pad, glass-bell
    arpeggio motif, and rain-noise shimmer. Suitable for seamless looping and
    studio-style normalization downstream.
    """
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(_prompt_seed(prompt))
    lowered = str(prompt).lower()
    # Genre mood from prompt keywords (all original noir/synth vocabulary)
    is_pursuit = any(k in lowered for k in ("pursuit", "chase", "tense"))
    is_skybridge = any(k in lowered for k in ("skybridge", "skyline", "soaring", "wonder"))
    is_rooftop = any(k in lowered for k in ("rooftop", "elegiac", "finale"))
    bpm = 92.0 if is_pursuit else (64.0 if is_rooftop else 72.0)
    if is_skybridge:
        bpm = 68.0
    beat_hz = bpm / 60.0

    def _env_attack_release(length: int, attack: float, release: float) -> np.ndarray:
        e = np.ones(length, dtype=np.float32)
        a = max(1, int(attack * sr))
        r = max(1, int(release * sr))
        if a < length:
            e[:a] = np.linspace(0.0, 1.0, a, dtype=np.float32)
        if r < length:
            e[-r:] = np.linspace(1.0, 0.0, r, dtype=np.float32)
        return e

    # Deep melancholic minor-key sub-bass drone (A1 root with fifth)
    root_hz = 55.0
    drone = 0.22 * np.sin(2.0 * np.pi * root_hz * t) + 0.10 * np.sin(2.0 * np.pi * root_hz * 1.5 * t + 0.4)
    slow_lfo = 0.5 + 0.5 * np.sin(2.0 * np.pi * 0.07 * t + rng.uniform(0, 6.28))
    drone = (drone * slow_lfo).astype(np.float32)

    # Vintage CS-80 style analog brass swell: detuned sawtooth stack through slow tremolo
    brass_note_hz = root_hz * (2.0 if is_skybridge else (1.5 if is_rooftop else 1.0))
    brass = np.zeros_like(t)
    for detune in (0.996, 1.0, 1.004):
        phase = 2.0 * np.pi * brass_note_hz * detune * t
        saw = 2.0 * (phase / (2.0 * np.pi) - np.floor(phase / (2.0 * np.pi) + 0.5))
        brass += saw
    brass = (brass / 3.0).astype(np.float32)
    brass *= _env_attack_release(len(t), 3.0, 3.0) * (0.6 + 0.4 * np.sin(2.0 * np.pi * 0.23 * t))
    brass *= 0.16

    # Glacial rain-washed pad: lowpassed noise bed, spectral-ish via cascaded smoothing
    noise = rng.standard_normal(len(t)).astype(np.float32)
    pad = noise.copy()
    for _ in range(4):
        pad = np.convolve(pad, np.ones(48, dtype=np.float32) / 48.0, mode="same")
    pad = (pad / (float(np.max(np.abs(pad))) + 1e-9)).astype(np.float32)
    pad *= 0.10 * (0.7 + 0.3 * np.sin(2.0 * np.pi * 0.11 * t + 1.2))

    # Luminous arpeggiated glass-bell motif on the beat grid (minor pentatonic)
    bells = np.zeros_like(t)
    pentatonic = np.array([root_hz * 4.0, root_hz * 4.0 * 6.0 / 5.0, root_hz * 4.0 * 9.0 / 5.0,
                           root_hz * 4.0 * 1.2, root_hz * 4.0 * 3.0 / 2.0], dtype=np.float32)
    note_len = max(1, int(sr / beat_hz))
    for i in range(len(t) // note_len):
        freq = pentatonic[int(rng.integers(0, len(pentatonic)))]
        seg = t[i * note_len:(i + 1) * note_len]
        if len(seg) == 0:
            continue
        decay = np.exp(-3.0 * seg * beat_hz / 2.0).astype(np.float32)
        bells[i * note_len:(i + 1) * note_len] += 0.05 * decay * np.sin(2.0 * np.pi * freq * seg)

    # Industrial rain-soaked percussion pulse for pursuit energy
    perc = np.zeros_like(t)
    if is_pursuit:
        pulse = np.abs(np.sin(2.0 * np.pi * beat_hz * t)) ** 8
        perc = (0.12 * pulse * rng.standard_normal(len(t))).astype(np.float32)
        perc = np.convolve(perc, np.ones(6, dtype=np.float32) / 6.0, mode="same")

    # Distant soft rain shimmer: highpassed airy noise
    shimmer = rng.standard_normal(len(t)).astype(np.float32)
    shimmer -= np.convolve(shimmer, np.ones(12, dtype=np.float32) / 12.0, mode="same")
    shimmer = (shimmer / (float(np.max(np.abs(shimmer))) + 1e-9)).astype(np.float32) * 0.02

    mix = drone + brass + pad + bells + perc + shimmer
    return np.clip(mix, -1.0, 1.0).astype(np.float32)


def build_bgm_asset(name: str, prompt: str, media_dir: Path, masters_dir: Path) -> dict[str, Any]:
    """Render one adaptive BGM track offline (deterministic synth) and encode OGG master."""
    audio = synth_adaptive_bgm(prompt)
    audio = apply_seamless_loop_crossfade(audio, sr=SAMPLE_RATE, fade_s=1.2)
    audio = normalize_audio(audio, target_rms_dbfs=-16.0, peak_ceiling_dbfs=-1.5)
    wav_p = write_wav_pcm16(masters_dir / f"{name}.wav", audio, sr=SAMPLE_RATE)
    ogg_p = encode_ogg_from_wav(wav_p, media_dir / f"{name}.ogg", quality=4)
    return {
        "name": name,
        "source": "deterministic_analog_synth_fallback",
        "duration_s": round(len(audio) / float(SAMPLE_RATE), 2),
        "ogg_kb": round(ogg_p.stat().st_size / 1024.0, 1),
        "wav_path": str(wav_p),
        "ogg_path": str(ogg_p),
    }


def synth_layered_sfx(kind: str, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Synthesize punchy broadband layered foley/combat SFX with crisp <10ms transient attack."""
    rng = np.random.default_rng(abs(hash(kind)) % (2**32))
    if kind == "sfx_sword_slash":
        dur = 0.58
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        # 1) Broadband air whoosh (filtered white noise sweeping high->mid)
        noise = rng.standard_normal(n).astype(np.float32)
        win_env = np.exp(-((t - 0.085) / 0.065) ** 2).astype(np.float32)
        # Moving bandpass via cumulative smooth diff
        whoosh = np.convolve(noise, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="same")
        whoosh = whoosh - np.convolve(whoosh, np.ones(25, dtype=np.float32) / 25.0, mode="same")
        whoosh *= win_env * 0.85
        # 2) Crisp steel blade ring shimmer (inharmonic metallic partials)
        metal = np.zeros(n, dtype=np.float32)
        for freq, amp, dec in [(2480.0, 0.32, 11.0), (3710.0, 0.24, 14.0), (5290.0, 0.16, 18.0), (7420.0, 0.10, 22.0)]:
            metal += amp * np.sin(2.0 * math.pi * freq * t) * np.exp(-t * dec)
        metal *= np.clip(t / 0.006, 0.0, 1.0)
        # 3) Punchy sub-thump impact body (160Hz -> 58Hz pitch drop)
        f_inst = 58.0 + 115.0 * np.exp(-t * 28.0)
        phase = 2.0 * math.pi * np.cumsum(f_inst) / sr
        thump = 0.72 * np.sin(phase) * np.exp(-t * 16.0) * np.clip(t / 0.004, 0.0, 1.0)
        sig = whoosh + metal + thump
        return normalize_audio(sig, target_rms_dbfs=-13.0, peak_ceiling_dbfs=-1.5)

    if kind == "sfx_spell_cast":
        dur = 0.88
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        # Rising arcane crystalline chord + airy shimmer sweep
        notes = [523.25, 659.25, 783.99, 1046.5, 1318.5, 1567.98]
        sig = np.zeros(n, dtype=np.float32)
        for idx, hz in enumerate(notes):
            t0 = idx * 0.055
            dt = np.maximum(0.0, t - t0)
            active = (t >= t0).astype(np.float32)
            env = active * np.clip(dt / 0.008, 0.0, 1.0) * np.exp(-dt * 4.8)
            sig += (0.28 * np.sin(2.0 * math.pi * hz * dt) + 0.10 * np.sin(4.0 * math.pi * hz * dt)) * env
        # Airy shimmer burst
        noise = rng.standard_normal(n).astype(np.float32)
        hi = noise - np.convolve(noise, np.ones(9, dtype=np.float32) / 9.0, mode="same")
        sig += hi * 0.24 * np.exp(-((t - 0.16) / 0.14) ** 2)
        # Warm resonant sub swell
        f_sw = 130.0 + 190.0 * (t / dur)
        sig += 0.26 * np.sin(2.0 * math.pi * np.cumsum(f_sw) / sr) * np.exp(-((t - 0.14) / 0.18) ** 2)
        return normalize_audio(sig, target_rms_dbfs=-13.5, peak_ceiling_dbfs=-1.5)

    if kind == "sfx_chest_open":
        dur = 1.15
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        # Wooden latch click at t=0.02s + rising golden harp/bell treasure arpeggio
        noise = rng.standard_normal(n).astype(np.float32)
        latch = noise * np.exp(-((t - 0.025) / 0.015) ** 2) * 0.55
        latch += 0.45 * np.sin(2.0 * math.pi * 195.0 * t) * np.exp(-t * 32.0)
        sig = latch.astype(np.float32)
        arp = [392.0, 493.88, 587.33, 783.99, 987.77, 1174.66]
        for idx, hz in enumerate(arp):
            t0 = 0.09 + idx * 0.075
            dt = np.maximum(0.0, t - t0)
            active = (t >= t0).astype(np.float32)
            env = active * np.clip(dt / 0.006, 0.0, 1.0) * np.exp(-dt * 3.4)
            sig += (0.30 * np.sin(2.0 * math.pi * hz * dt) + 0.12 * np.sin(6.0 * math.pi * hz * dt)) * env
        return normalize_audio(sig, target_rms_dbfs=-13.5, peak_ceiling_dbfs=-1.5)

    raise ValueError(f"Unknown layered SFX kind: {kind!r}")


def _generate_musicgen_batch_gpu0(
    model_dir: Path,
    jobs: list[dict[str, Any]],
    *,
    venv_py: Path = DEFAULT_VENV_PY,
) -> list[dict[str, Any]]:
    """Run facebook/musicgen-medium in fp16 strictly on GPU 0 via /opt/cere-layerb-venv."""
    assert_safe_target(model_dir)
    if not model_dir.exists():
        raise FileNotFoundError(f"MusicGen model missing at {model_dir}")
    if not venv_py.exists():
        raise FileNotFoundError(f"Layer-B venv python missing at {venv_py}")

    worker_code = r"""
import json, os, sys, time, wave
import numpy as np
import torch
from transformers import AutoProcessor, MusicgenForConditionalGeneration

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
model_dir = sys.argv[1]
jobs_json = sys.argv[2]
jobs = json.loads(jobs_json)

device = "cuda:0" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda:0" else torch.float32
t0 = time.perf_counter()
proc = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
model = MusicgenForConditionalGeneration.from_pretrained(model_dir, torch_dtype=dtype, local_files_only=True).to(device)
model.eval()
sr = int(model.config.audio_encoder.sampling_rate)
out = []
for j in jobs:
    jt0 = time.perf_counter()
    torch.manual_seed(int(j.get("seed", 42)))
    inputs = proc(text=[j["prompt"]], padding=True, return_tensors="pt").to(device)
    with torch.inference_mode():
        wav = model.generate(**inputs, do_sample=True, guidance_scale=3.2, max_new_tokens=int(j["max_new_tokens"]))
    arr = wav[0, 0].detach().float().cpu().numpy()
    np.save(j["raw_npy"], arr)
    out.append({"name": j["name"], "samples": int(arr.size), "sr": sr, "wall_s": round(time.perf_counter() - jt0, 2)})
print(json.dumps({"ok": True, "device": device, "sr": sr, "total_wall_s": round(time.perf_counter() - t0, 2), "items": out}))
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0"
    cp = subprocess.run(
        [str(venv_py), "-c", worker_code, str(model_dir), json.dumps(jobs)],
        env=env,
        capture_output=True,
        text=True,
        timeout=420,
        check=True,
    )
    lines = [ln.strip() for ln in cp.stdout.splitlines() if ln.strip().startswith("{")]
    if not lines:
        raise RuntimeError(f"MusicGen worker produced no JSON output: {cp.stderr[-400:]}")
    return json.loads(lines[-1])["items"]


def build_audio_pack(
    media_dir: Path = DEFAULT_MEDIA_DIR,
    *,
    musicgen_dir: Path = DEFAULT_MUSICGEN_DIR,
    venv_py: Path = DEFAULT_VENV_PY,
    skip_musicgen: bool = False,
    only_names: list[str] | None = None,
) -> dict[str, Any]:
    assert_safe_target(media_dir)
    assert_safe_target(musicgen_dir)
    media_dir.mkdir(parents=True, exist_ok=True)
    masters_dir = media_dir / "audio_masters"
    masters_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="cere_audio_build_") as tmp:
        tmp_dir = Path(tmp)
        jobs: list[dict[str, Any]] = []
        if not skip_musicgen:
            for idx, (name, prompt) in enumerate(ZONE_TRACK_PROMPTS.items()):
                if only_names is not None and name not in only_names:
                    continue
                # 50 Hz frame rate -> 660 tokens ~= 13.2s raw -> 12.0s after 1.2s seamless loop crossfade
                jobs.append({
                    "name": name,
                    "prompt": prompt,
                    "max_new_tokens": 660,
                    "seed": 1001 + idx * 17,
                    "raw_npy": str(tmp_dir / f"{name}.npy"),
                    "is_loop": True,
                })
            for idx, (name, (prompt, toks)) in enumerate(MUSICGEN_SFX_PROMPTS.items()):
                if only_names is not None and name not in only_names:
                    continue
                jobs.append({
                    "name": name,
                    "prompt": prompt,
                    "max_new_tokens": toks,
                    "seed": 2027 + idx * 31,
                    "raw_npy": str(tmp_dir / f"{name}.npy"),
                    "is_loop": False,
                })
            mg_items = _generate_musicgen_batch_gpu0(musicgen_dir, jobs, venv_py=venv_py)
            sr_map = {it["name"]: int(it["sr"]) for it in mg_items}
            for j in jobs:
                raw = np.load(j["raw_npy"]).astype(np.float32)
                sr = sr_map.get(j["name"], SAMPLE_RATE)
                if j["is_loop"]:
                    proc_wav = apply_seamless_loop_crossfade(raw, sr=sr, fade_s=1.2)
                    proc_wav = normalize_audio(proc_wav, target_rms_dbfs=-16.0, peak_ceiling_dbfs=-1.5)
                else:
                    # Short 12ms fade-in/out to prevent clicks
                    fade = min(int(sr * 0.012), len(raw) // 8)
                    if fade > 4:
                        raw[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
                        raw[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
                    proc_wav = normalize_audio(raw, target_rms_dbfs=-12.5, peak_ceiling_dbfs=-1.5)
                wav_p = write_wav_pcm16(masters_dir / f"{j['name']}.wav", proc_wav, sr=sr)
                ogg_p = encode_ogg_from_wav(wav_p, media_dir / f"{j['name']}.ogg", quality=4)
                results.append({
                    "name": j["name"],
                    "source": "musicgen_medium_gpu0",
                    "duration_s": round(len(proc_wav) / float(sr), 2),
                    "ogg_kb": round(ogg_p.stat().st_size / 1024.0, 1),
                    "wav_path": str(wav_p),
                    "ogg_path": str(ogg_p),
                })

        # Layered crisp broadband foley SFX
        for name in ("sfx_sword_slash", "sfx_spell_cast", "sfx_chest_open"):
            if only_names is not None and name not in only_names:
                continue
            wav_arr = synth_layered_sfx(name, sr=SAMPLE_RATE)
            wav_p = write_wav_pcm16(masters_dir / f"{name}.wav", wav_arr, sr=SAMPLE_RATE)
            ogg_p = encode_ogg_from_wav(wav_p, media_dir / f"{name}.ogg", quality=5)
            results.append({
                "name": name,
                "source": "layered_broadband_foley",
                "duration_s": round(len(wav_arr) / float(SAMPLE_RATE), 2),
                "ogg_kb": round(ogg_p.stat().st_size / 1024.0, 1),
                "wav_path": str(wav_p),
                "ogg_path": str(ogg_p),
            })

    manifest = {
        "schema": "cereworld.audio_pack.v1",
        "ok": True,
        "wall_s": round(time.perf_counter() - t0, 2),
        "total_ogg_kb": round(sum(r["ogg_kb"] for r in results), 1),
        "assets": results,
    }
    (masters_dir / "audio_pack_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def build_bgm_pack(
    media_dir: Path = DEFAULT_MEDIA_DIR,
    *,
    only_names: set[str] | None = None,
) -> dict[str, Any]:
    """Build the adaptive BGM soundtrack pack (all ZONE_TRACK_PROMPTS) offline.

    Deterministic analog-synth renderer; no GPU or MusicGen required. Each track is
    loop-crossfaded, peak-normalized, and encoded to OGG alongside a WAV master.
    """
    assert_safe_target(media_dir)
    media_dir.mkdir(parents=True, exist_ok=True)
    masters_dir = media_dir / "audio_masters"
    masters_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    for name, prompt in ZONE_TRACK_PROMPTS.items():
        if only_names is not None and name not in only_names:
            continue
        results.append(build_bgm_asset(name, prompt, media_dir, masters_dir))
    manifest = {
        "schema": "cereworld.adaptive_bgm_pack.v1",
        "ok": True,
        "wall_s": round(time.perf_counter() - t0, 2),
        "total_ogg_kb": round(sum(r["ogg_kb"] for r in results), 1),
        "assets": results,
    }
    (masters_dir / "adaptive_bgm_pack_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    # 1. GPU-1 and frozen baseline guard
    refused = True
    for bad in ("cuda:1", "/opt/cere/prod-t4/bgm.wav", "trainbench_baseline.json"):
        try:
            assert_safe_target(bad)
            refused = False
        except AudioPackSafetyError:
            pass
    checks["gpu1_and_baseline_refused"] = refused
    if not refused:
        wrong_acc += 1

    # 2. Seamless loop crossfade produces click-free wraparound & peak-safe normalization
    t = np.linspace(0.0, 6.0, SAMPLE_RATE * 6, endpoint=False, dtype=np.float32)
    raw = 0.6 * np.sin(2.0 * math.pi * 220.0 * t) + 0.3 * np.sin(2.0 * math.pi * 330.0 * t)
    looped = apply_seamless_loop_crossfade(raw, sr=SAMPLE_RATE, fade_s=1.0)
    normed = normalize_audio(looped, target_rms_dbfs=-16.0, peak_ceiling_dbfs=-1.5)
    peak = float(np.max(np.abs(normed)))
    boundary_jump = abs(float(normed[0]) - float(normed[-1]))
    checks["seamless_loop_and_peak_safe"] = (peak <= 0.85 and boundary_jump < 0.08 and len(looped) == SAMPLE_RATE * 5)
    if not checks["seamless_loop_and_peak_safe"]:
        wrong_acc += 1

    # 3. Layered broadband SFX & ffmpeg OGG encoding works cleanly offline
    with tempfile.TemporaryDirectory(prefix="cere_audio_st_") as td:
        res = build_audio_pack(Path(td), skip_musicgen=True)
        checks["layered_sfx_ogg_ok"] = (
            res["ok"]
            and len(res["assets"]) == 3
            and all(Path(a["ogg_path"]).stat().st_size > 1000 for a in res["assets"])
        )
        if not checks["layered_sfx_ogg_ok"]:
            wrong_acc += 1

    # 4. Deterministic offline adaptive BGM render for all zone tracks (incl. 4 noir tracks)
    with tempfile.TemporaryDirectory(prefix="cere_bgm_st_") as td:
        bgm_res = build_bgm_pack(Path(td))
        zone_tracks = (
            "bgm_neon_noir", "bgm_neon_skybridge", "bgm_neon_pursuit", "bgm_neon_rooftop",
            "bgm_catacombs",
        )
        built_names = {a["name"] for a in bgm_res["assets"]}
        checks["adaptive_bgm_zone_tracks_ok"] = (
            bgm_res["ok"]
            and len(bgm_res["assets"]) == len(ZONE_TRACK_PROMPTS)
            and all(name in built_names for name in zone_tracks)
            and all(Path(a["ogg_path"]).stat().st_size > 1000 for a in bgm_res["assets"])
        )
        if not checks["adaptive_bgm_zone_tracks_ok"]:
            wrong_acc += 1

    return {
        "schema": "cereworld.audio_pack_builder.selftest.v1",
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld GPU-0 MusicGen & AAA SFX Pack Builder")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--media-dir", default=str(DEFAULT_MEDIA_DIR))
    ap.add_argument("--only", nargs="*", help="Only build specified track names")
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.build:
        res = build_audio_pack(Path(args.media_dir), only_names=args.only)
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
