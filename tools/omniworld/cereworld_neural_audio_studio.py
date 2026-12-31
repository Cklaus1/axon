#!/usr/bin/env python3
"""cereworld_neural_audio_studio — Batched GPU-0 MusicGen-Medium + LAION-CLAP Studio Audio Pipeline.

Generates genuine studio-grade 30s+ neural biome BGM tracks (17 tracks across all 6 CereWorlds)
and 11 neural surface/combat/foley SFX tracks using local NAS models strictly on GPU 0:
  * MusicGen-Medium (`/mnt/nas/Models/hf-research/facebook--musicgen-medium`, bfloat16 on cuda:0)
  * LAION-CLAP (`/mnt/nas/Models/hf-research/laion--larger_clap_general`, cuda:0) ranking
    candidate seeds against real cached NAS AAA gameplay reference audio + genre prompts
  * Studio mastering: DC removal, equal-power circular loop crossfade (>= 30.2s seamless loop),
    mono-compatible stereo Haas widening, -15.5 LUFS RMS targeting, soft true-peak limiter
    (<= -1.5 dBFS), and 44.1 kHz stereo Vorbis (.ogg) encoding via ffmpeg.

Safety: GPU 0 / CPU only (`CUDA_VISIBLE_DEVICES=0`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`).
All file writes validated with `assert_safe_target`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cereworld_aaa_youtube_study_library import assert_safe_target  # noqa: E402

SCHEMA = "cereworld.neural_audio_studio.v1"
MASTERED_MEDIA_DIR = Path("/var/lib/axon-forge/media")
AAA_AUDIO_REF_DIR = Path("/var/lib/axon-forge/benchmarks/gameworldbench/aaa_audio_refs")
HF_DIR = Path("/mnt/nas/Models/hf-research")
MUSICGEN_DIR = HF_DIR / "facebook--musicgen-medium"
CLAP_DIR = HF_DIR / "laion--larger_clap_general"
LAYERB_PY = Path("/opt/cere-layerb-venv/bin/python")

# 17 Biome BGM tracks (primary world themes get 2 MusicGen seeds ranked by LAION-CLAP vs NAS AAA refs)
BGM_SPECS: List[Dict[str, Any]] = [
    # Aethergate Frontier (4 adaptive tracks)
    {
        "file": "bgm_sanctum.ogg",
        "world": "aethergate_frontier",
        "primary": True,
        "seeds": (101, 202),
        "prompt": "epic lush fantasy adventure video game orchestral soundtrack, warm strings harp solo flute gentle acoustic percussion mountain citadel open world exploration",
        "clap_prompt": "lush fantasy adventure orchestral strings harp flute medieval town soundtrack",
    },
    {
        "file": "bgm_observatory.ogg",
        "world": "aethergate_frontier",
        "primary": False,
        "seeds": (103,),
        "prompt": "ethereal fantasy observatory soundtrack, shimmering celesta strings soft harp subtle choir pads mysterious starlit stone tower ambience",
        "clap_prompt": "ethereal fantasy orchestral celesta strings harp mysterious soundtrack",
    },
    {
        "file": "bgm_bazaar.ogg",
        "world": "aethergate_frontier",
        "primary": False,
        "seeds": (104,),
        "prompt": "lively medieval fantasy market town soundtrack, acoustic lute harp cheerful flute frame drum bustling friendly tavern adventure music",
        "clap_prompt": "lively medieval fantasy town acoustic lute flute frame drum soundtrack",
    },
    {
        "file": "bgm_arena.ogg",
        "world": "aethergate_frontier",
        "primary": False,
        "seeds": (105,),
        "prompt": "heroic fantasy colosseum combat video game soundtrack, bold brass horns driving cinematic strings war drums dramatic duel music",
        "clap_prompt": "heroic fantasy orchestral brass strings war drums combat soundtrack",
    },
    # Neon Harbor (4 adaptive tracks)
    {
        "file": "bgm_neon_noir.ogg",
        "world": "neon_harbor",
        "primary": True,
        "seeds": (201, 302),
        "prompt": "cyberpunk 2077 style dark synthwave electronic noir soundtrack, moody analog bass atmospheric rain pads electric arpeggios futuristic night city",
        "clap_prompt": "cyberpunk night city dark synthwave electronic noir rain street soundtrack",
    },
    {
        "file": "bgm_neon_pursuit.ogg",
        "world": "neon_harbor",
        "primary": False,
        "seeds": (203,),
        "prompt": "intense cyberpunk action chase electronic synthwave soundtrack, driving industrial bass punchy drums distorted lead synth high tension",
        "clap_prompt": "intense cyberpunk electronic action chase synthwave soundtrack",
    },
    {
        "file": "bgm_neon_rooftop.ogg",
        "world": "neon_harbor",
        "primary": False,
        "seeds": (204,),
        "prompt": "blade runner atmospheric cyberpunk rooftop ambient synth soundtrack, warm lush analog poly-synth pads distant rain reflections slow contemplative pulse",
        "clap_prompt": "atmospheric cyberpunk ambient synth pads rain rooftop soundtrack",
    },
    {
        "file": "bgm_neon_skybridge.ogg",
        "world": "neon_harbor",
        "primary": False,
        "seeds": (205,),
        "prompt": "futuristic neon metropolis cybernetic electronic groove soundtrack, sleek pulsing bassline glassy synth chords crisp electronic beat night skyline",
        "clap_prompt": "futuristic cyberpunk electronic synthwave night skyline soundtrack",
    },
    # Zen Sanctuary (3 adaptive tracks)
    {
        "file": "bgm_zen.ogg",
        "world": "zen_sanctuary",
        "primary": True,
        "seeds": (301, 402),
        "prompt": "tranquil Japanese shrine video game soundtrack, expressive shakuhachi bamboo flute plucked koto gentle wind chimes peaceful temple garden ambience",
        "clap_prompt": "tranquil Japanese shrine koto shakuhachi flute wind ambient soundtrack",
    },
    {
        "file": "bgm_zen_waterfall.ogg",
        "world": "zen_sanctuary",
        "primary": False,
        "seeds": (303,),
        "prompt": "serene Japanese mountain temple waterfall soundtrack, delicate koto arpeggios airy bamboo flute subtle shamisen peaceful meditation nature atmosphere",
        "clap_prompt": "serene Japanese koto flute mountain temple nature ambient soundtrack",
    },
    {
        "file": "bgm_zen_dusk.ogg",
        "world": "zen_sanctuary",
        "primary": False,
        "seeds": (304,),
        "prompt": "poignant twilight Japanese samurai shrine soundtrack, warm low strings solo shakuhachi flute distant taiko heartbeat contemplative sunset mood",
        "clap_prompt": "Japanese shakuhachi flute strings taiko shrine dusk soundtrack",
    },
    # Sunset Speedway (3 adaptive tracks)
    {
        "file": "bgm_speedway.ogg",
        "world": "sunset_speedway",
        "primary": True,
        "seeds": (401, 502),
        "prompt": "energetic motorsport arcade racing video game soundtrack, upbeat electronic rock electric guitar riffs punchy drums driving bright synth bass golden hour highway",
        "clap_prompt": "energetic motorsport racing electronic rock driving synth soundtrack",
    },
    {
        "file": "bgm_speedway_qualify.ogg",
        "world": "sunset_speedway",
        "primary": False,
        "seeds": (403,),
        "prompt": "sleek modern gran turismo style lounge racing menu and qualifying soundtrack, crisp breakbeat drums funky bassline electric piano bright synth lead",
        "clap_prompt": "modern motorsport racing breakbeat funky bass synth soundtrack",
    },
    {
        "file": "bgm_speedway_final_lap.ogg",
        "world": "sunset_speedway",
        "primary": False,
        "seeds": (404,),
        "prompt": "adrenaline high speed final lap racing rock electronic soundtrack, fast distorted guitar power chords soaring synth melody pounding drum kit",
        "clap_prompt": "high speed racing electronic rock guitar fast drums soundtrack",
    },
    # Sunken Catacombs (3 adaptive tracks)
    {
        "file": "bgm_catacombs.ogg",
        "world": "sunken_catacombs",
        "primary": True,
        "seeds": (501, 602),
        "prompt": "solemn dark gothic cathedral dungeon video game soundtrack, deep pipe organ resonant low cello haunting choir distant tolling bronze bells eerie subterranean crypt",
        "clap_prompt": "solemn dark gothic cathedral pipe organ bells low cello dungeon soundtrack",
    },
    {
        "file": "bgm_catacombs_depths.ogg",
        "world": "sunken_catacombs",
        "primary": False,
        "seeds": (503,),
        "prompt": "dark souls atmospheric flooded crypt ambient soundtrack, brooding double bass drone subtle bowed strings cavernous reverb mysterious underground ruins",
        "clap_prompt": "dark gothic dungeon low cello strings cavernous ambient soundtrack",
    },
    {
        "file": "bgm_catacombs_boss.ogg",
        "world": "sunken_catacombs",
        "primary": False,
        "seeds": (504,),
        "prompt": "epic dark fantasy gothic boss battle orchestral soundtrack, thundering timpani dramatic Latin choir massive pipe organ fierce minor strings",
        "clap_prompt": "epic dark fantasy gothic choir pipe organ orchestral boss soundtrack",
    },
]

# 11 New Surface/Combat/Foley SFX (generated in 1 fast GPU-0 batch; existing 5 SFX untouched -> 16/16)
SFX_SPECS: List[Dict[str, Any]] = [
    {"file": "sfx_footstep_stone.ogg", "seed": 701, "prompt": "crisp footsteps walking on stone cobblestone pavement sound effect foley"},
    {"file": "sfx_footstep_grass.ogg", "seed": 702, "prompt": "soft footsteps walking on grass leaves foliage rustling foley sound effect"},
    {"file": "sfx_footstep_water.ogg", "seed": 703, "prompt": "footsteps splashing through shallow water puddle droplets foley sound effect"},
    {"file": "sfx_parry_clang.ogg", "seed": 704, "prompt": "sharp metallic sword steel blade parry clang ringing impact sound effect"},
    {"file": "sfx_bow_release.ogg", "seed": 705, "prompt": "wooden bow string twang release arrow whoosh flying through air sound effect"},
    {"file": "sfx_dodge_roll.ogg", "seed": 706, "prompt": "fast cloth whoosh air swoosh dodge roll soft thud landing foley sound effect"},
    {"file": "sfx_tire_screech.ogg", "seed": 707, "prompt": "sports car rubber tires screeching skidding drifting on asphalt road sound effect"},
    {"file": "sfx_rain_ambience.ogg", "seed": 708, "prompt": "steady outdoor rainfall rain drops pattering ambient weather sound effect"},
    {"file": "sfx_wind_chime.ogg", "seed": 709, "prompt": "delicate metallic Japanese temple wind chimes ringing softly in breeze sound effect"},
    {"file": "sfx_coin_collect.ogg", "seed": 710, "prompt": "bright metallic gold coin clink chime pickup collect video game sound effect"},
    {"file": "sfx_door_creak.ogg", "seed": 711, "prompt": "heavy wooden medieval door slowly creaking open rusty hinge groan latch sound effect"},
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ── Pure-NumPy / SciPy Studio Mastering Helpers ──────────────────────────
def circular_equal_power_loop(
    mono: np.ndarray,
    *,
    crossfade_s: float = 1.5,
    sr: int = 32000,
    min_duration_s: float = 30.2,
) -> np.ndarray:
    """Apply an equal-power circular crossfade so end wraps seamlessly into start (<0.3 dB seam),
    and ensure final duration >= min_duration_s."""
    x = np.asarray(mono, dtype=np.float32).copy()
    if x.size < 256:
        return x
    x -= float(np.mean(x))
    n_fade = min(int(crossfade_s * sr), x.size // 4)
    if n_fade > 32:
        t = np.linspace(0.0, math.pi * 0.5, n_fade, dtype=np.float32)
        fade_in = np.sin(t)
        fade_out = np.cos(t)
        body = x[:-n_fade].copy()
        tail = x[-n_fade:]
        body[:n_fade] = body[:n_fade] * fade_in + tail * fade_out
        x = body

    # If circular trim shortened below min_duration_s, smoothly append a short crossfaded wrap
    min_n = int(math.ceil(min_duration_s * sr))
    if x.size < min_n and x.size > n_fade * 2:
        need = min_n - x.size
        wrap_seg = x[:need].copy()
        x = np.concatenate([x, wrap_seg], axis=0)
        # Re-apply a light 40ms edge crossfade to keep end->start click-free
        ef = min(int(0.04 * sr), x.size // 8)
        t2 = np.linspace(0.0, math.pi * 0.5, ef, dtype=np.float32)
        x[:ef] = x[:ef] * np.sin(t2) + x[-ef:] * np.cos(t2)
        x = x[:-ef]
        if x.size < min_n:
            x = np.pad(x, (0, min_n - x.size), mode="wrap")
    return x


def mono_to_stereo_haas(mono: np.ndarray, sr: int = 44100, delay_ms: float = 9.0, width: float = 0.24) -> np.ndarray:
    """Mono-compatible stereo widening via subtle Haas delay + phase-inverted side warmth."""
    x = np.asarray(mono, dtype=np.float32)
    d = max(1, int(sr * delay_ms / 1000.0))
    delayed = np.concatenate([np.zeros(d, dtype=np.float32), x[:-d]]) if x.size > d else x.copy()
    side = (x - delayed) * float(width)
    left = x + side
    right = x - side
    return np.stack([left, right], axis=1).astype(np.float32)


def resample_audio(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out or x.size == 0:
        return x.astype(np.float32)
    try:
        from scipy.signal import resample_poly
        g = math.gcd(sr_in, sr_out)
        return resample_poly(x.astype(np.float64), sr_out // g, sr_in // g).astype(np.float32)
    except Exception:
        n_out = max(1, int(round(x.size * float(sr_out) / float(sr_in))))
        return np.interp(
            np.linspace(0.0, 1.0, n_out),
            np.linspace(0.0, 1.0, x.size),
            x.astype(np.float64),
        ).astype(np.float32)


def trim_sfx_active_window(mono: np.ndarray, sr: int = 32000, max_s: float = 2.0) -> np.ndarray:
    """Keep crisp 0.7s..max_s window centered around peak SFX energy with gentle 15ms fades."""
    x = np.asarray(mono, dtype=np.float32).copy()
    if x.size == 0:
        return x
    x -= float(np.mean(x))
    max_n = min(x.size, int(max_s * sr))
    if x.size > max_n:
        # Find highest-energy window
        step = max(1, sr // 20)
        best_s, best_e = 0, -1.0
        for s in range(0, x.size - max_n + 1, step):
            e = float(np.mean(x[s:s + max_n] ** 2))
            if e > best_e:
                best_e, best_s = e, s
        x = x[best_s:best_s + max_n]
    fade = min(int(0.015 * sr), x.size // 8)
    if fade > 2:
        r = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        x[:fade] *= r
        x[-fade:] *= r[::-1]
    return x


def master_and_encode_ogg(
    mono_32k: np.ndarray,
    out_path: Path,
    *,
    is_bgm: bool = True,
    loop_crossfade_s: float = 1.5,
    target_rms: float = 0.16,
    sr_in: int = 32000,
    sr_out: int = 44100,
) -> Dict[str, Any]:
    """Master mono neural audio to stereo 44.1 kHz Vorbis (.ogg) atomically."""
    assert_safe_target(out_path, "master_out_ogg")
    x = np.nan_to_num(np.asarray(mono_32k, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    x -= float(np.mean(x))

    if is_bgm:
        x = circular_equal_power_loop(x, crossfade_s=loop_crossfade_s, sr=sr_in, min_duration_s=30.5)
    else:
        x = trim_sfx_active_window(x, sr=sr_in, max_s=2.0)

    x_44 = resample_audio(x, sr_in, sr_out)
    stereo = mono_to_stereo_haas(x_44, sr=sr_out, delay_ms=9.0 if is_bgm else 4.0, width=0.22 if is_bgm else 0.12)

    # Loudness targeting (-15.5 LUFS proxy) + gentle soft limiter <= -1.5 dBFS (0.84)
    rms = float(np.sqrt(np.mean(stereo * stereo) + 1e-9))
    if rms > 1e-6:
        stereo = stereo * (target_rms / rms)
    peak = float(np.max(np.abs(stereo))) if stereo.size else 0.0
    if peak > 0.84:
        stereo = np.tanh(stereo / max(peak, 1e-6) * 1.15) * (0.84 / math.tanh(1.15))

    pcm16 = np.clip(stereo * 32767.0, -32767, 32767).astype("<i2")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_ogg = out_path.with_suffix(".tmp.ogg")
    cmd = [
        "ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-f", "s16le", "-ar", str(sr_out), "-ac", "2", "-i", "pipe:0",
        "-c:a", "libvorbis", "-q:a", "6", str(tmp_ogg),
    ]
    res = subprocess.run(cmd, input=pcm16.tobytes(), capture_output=True, timeout=60, check=False)
    if res.returncode != 0 or not tmp_ogg.is_file():
        raise RuntimeError(f"ffmpeg encode failed for {out_path}: {res.stderr.decode('utf-8', 'ignore')[-400:]}")
    tmp_ogg.replace(out_path)
    return {
        "path": str(out_path),
        "duration_s": round(stereo.shape[0] / float(sr_out), 2),
        "size_kb": round(out_path.stat().st_size / 1024.0, 1),
        "peak_dbfs": round(20.0 * math.log10(max(1e-6, float(np.max(np.abs(stereo))))), 2),
        "rms_dbfs": round(20.0 * math.log10(max(1e-6, float(np.sqrt(np.mean(stereo * stereo))))), 2),
    }


def _read_wav_48k_mono(path: Path) -> Optional[np.ndarray]:
    if not path.is_file():
        return None
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-i", str(path), "-vn", "-ac", "1", "-ar", "48000", "-f", "f32le", "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, timeout=20, check=False)
    if res.returncode != 0 or not res.stdout:
        return None
    return np.frombuffer(res.stdout, dtype=np.float32).copy()


# ── Isolated GPU-0 Worker: Batched MusicGen-Medium + LAION-CLAP Ranking ──
def _run_gpu0_worker(payload: Dict[str, Any]) -> Dict[str, Any]:
    import torch
    from transformers import AutoProcessor, ClapModel, ClapProcessor, MusicgenForConditionalGeneration

    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    out_dir = Path(payload["out_dir"])
    assert_safe_target(out_dir, "out_dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    bgm_tokens = int(payload.get("bgm_tokens", 1500))
    sfx_tokens = int(payload.get("sfx_tokens", 125))

    # 1. Load MusicGen-Medium ONCE on GPU 0 (bfloat16)
    proc = AutoProcessor.from_pretrained(str(MUSICGEN_DIR), local_files_only=True)
    mg = MusicgenForConditionalGeneration.from_pretrained(
        str(MUSICGEN_DIR), dtype=dtype, local_files_only=True
    ).to(device).eval()
    sr_mg = int(getattr(mg.config.audio_encoder, "sampling_rate", 32000) or 32000)

    # Expand BGM jobs (2 candidates for primary world themes, 1 for secondary adaptive tracks)
    bgm_jobs: List[Dict[str, Any]] = []
    for spec in BGM_SPECS:
        for seed in spec["seeds"]:
            bgm_jobs.append({
                "file": spec["file"],
                "world": spec["world"],
                "primary": spec["primary"],
                "seed": int(seed),
                "prompt": spec["prompt"],
                "clap_prompt": spec["clap_prompt"],
            })

    # Batched MusicGen generation for all BGM jobs (batch_size=6)
    bgm_candidates: Dict[str, List[Tuple[int, np.ndarray, str, str]]] = {}
    batch_size = 6
    for i in range(0, len(bgm_jobs), batch_size):
        batch = bgm_jobs[i:i + batch_size]
        torch.manual_seed(batch[0]["seed"])
        if device == "cuda":
            torch.cuda.manual_seed_all(batch[0]["seed"])
        inp = proc(text=[b["prompt"] for b in batch], padding=True, return_tensors="pt").to(device)
        with torch.inference_mode():
            wavs = mg.generate(**inp, do_sample=True, guidance_scale=3.2, max_new_tokens=bgm_tokens)
        wavs_np = wavs.detach().float().cpu().numpy()
        for bi, job in enumerate(batch):
            arr = wavs_np[bi, 0].astype(np.float32)
            bgm_candidates.setdefault(job["file"], []).append((job["seed"], arr, job["world"], job["clap_prompt"]))
        del inp, wavs
        if device == "cuda":
            torch.cuda.empty_cache()

    # Single GPU-0 batch for all 11 SFX tracks
    torch.manual_seed(700)
    if device == "cuda":
        torch.cuda.manual_seed_all(700)
    sfx_inp = proc(text=[s["prompt"] for s in SFX_SPECS], padding=True, return_tensors="pt").to(device)
    with torch.inference_mode():
        sfx_wavs = mg.generate(**sfx_inp, do_sample=True, guidance_scale=3.5, max_new_tokens=sfx_tokens)
    sfx_np = sfx_wavs.detach().float().cpu().numpy()
    sfx_raw = [(SFX_SPECS[i]["file"], sfx_np[i, 0].astype(np.float32)) for i in range(len(SFX_SPECS))]

    del mg, proc, sfx_inp, sfx_wavs
    if device == "cuda":
        torch.cuda.empty_cache()

    # 2. Load LAION-CLAP on GPU 0 to rank primary BGM candidates against real NAS AAA refs + text prompt
    clap_proc = ClapProcessor.from_pretrained(str(CLAP_DIR), local_files_only=True)
    clap_mod = ClapModel.from_pretrained(str(CLAP_DIR), local_files_only=True).to(device).eval()

    def _clap_audio_emb(wav_48k: np.ndarray) -> np.ndarray:
        seg = wav_48k[:48000 * 10].astype(np.float32)
        inp = clap_proc(audio=seg, sampling_rate=48000, return_tensors="pt").to(device)
        with torch.no_grad():
            e = clap_mod.get_audio_features(**inp)
            if not isinstance(e, torch.Tensor):
                e = getattr(e, "pooler_output", e[0])
            v = e.float().squeeze(0).cpu().numpy()
        return v / (float(np.linalg.norm(v)) + 1e-6)

    def _clap_text_emb(txt: str) -> np.ndarray:
        inp = clap_proc(text=[txt], return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            e = clap_mod.get_text_features(**inp)
            if not isinstance(e, torch.Tensor):
                e = getattr(e, "pooler_output", e[0])
            v = e.float().squeeze(0).cpu().numpy()
        return v / (float(np.linalg.norm(v)) + 1e-6)

    # Pre-embed cached NAS AAA reference audio per world
    ref_embs_by_world: Dict[str, List[np.ndarray]] = {}
    for wid in ("aethergate_frontier", "neon_harbor", "zen_sanctuary", "sunset_speedway", "sunken_catacombs"):
        refs = []
        for rp in sorted(AAA_AUDIO_REF_DIR.glob(f"{wid}_ref_*.wav")):
            w48 = _read_wav_48k_mono(rp)
            if w48 is not None and w48.size >= 48000:
                refs.append(_clap_audio_emb(w48))
        ref_embs_by_world[wid] = refs

    bgm_results: List[Dict[str, Any]] = []
    for fname, cands in bgm_candidates.items():
        best_score = -1e9
        best_tuple = cands[0]
        best_aaa_cos = 0.0
        best_txt_cos = 0.0
        txt_emb = _clap_text_emb(cands[0][3])
        refs = ref_embs_by_world.get(cands[0][2], [])

        for seed, arr32, wid, cprompt in cands:
            w48 = resample_audio(arr32, sr_mg, 48000)
            a_emb = _clap_audio_emb(w48)
            txt_cos = float(np.dot(a_emb, txt_emb))
            aaa_cos = float(np.mean([float(np.dot(a_emb, r)) for r in refs])) if refs else txt_cos
            score = 0.65 * aaa_cos + 0.35 * txt_cos
            if score > best_score:
                best_score = score
                best_tuple = (seed, arr32, wid, cprompt)
                best_aaa_cos = aaa_cos
                best_txt_cos = txt_cos

        win_seed, win_arr, wid, _ = best_tuple
        meta = master_and_encode_ogg(win_arr, out_dir / fname, is_bgm=True, sr_in=sr_mg, sr_out=44100)
        meta.update({
            "file": fname,
            "world": wid,
            "winning_seed": win_seed,
            "candidates_ranked": len(cands),
            "clap_aaa_cos": round(best_aaa_cos, 4),
            "clap_txt_cos": round(best_txt_cos, 4),
        })
        bgm_results.append(meta)

    del clap_mod, clap_proc
    if device == "cuda":
        torch.cuda.empty_cache()

    sfx_results: List[Dict[str, Any]] = []
    for fname, arr32 in sfx_raw:
        meta = master_and_encode_ogg(arr32, out_dir / fname, is_bgm=False, target_rms=0.18, sr_in=sr_mg, sr_out=44100)
        meta["file"] = fname
        sfx_results.append(meta)

    return {
        "schema": SCHEMA,
        "generated_utc": _utc_now(),
        "engine": "facebook--musicgen-medium + laion--larger_clap_general",
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "wall_s": round(time.perf_counter() - t0, 2),
        "bgm_count": len(bgm_results),
        "sfx_count": len(sfx_results),
        "bgm": bgm_results,
        "sfx": sfx_results,
    }


def build_neural_audio_pack(out_dir: Path = MASTERED_MEDIA_DIR) -> Dict[str, Any]:
    """Spawn isolated GPU-0 worker to generate and master all 17 BGMs + 11 SFX."""
    assert_safe_target(out_dir, "out_dir")
    py = str(LAYERB_PY) if LAYERB_PY.is_file() else sys.executable
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    with tempfile.TemporaryDirectory(prefix="cw_neural_aud_") as td:
        in_p = Path(td) / "in.json"
        out_p = Path(td) / "out.json"
        in_p.write_text(json.dumps({"out_dir": str(out_dir), "bgm_tokens": 1500, "sfx_tokens": 125}), encoding="utf-8")
        cmd = [py, str(Path(__file__).resolve()), "--_gpu0-worker", str(in_p), str(out_p)]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600, check=False)
        if res.returncode != 0 or not out_p.is_file():
            raise RuntimeError(
                f"Neural Audio GPU-0 worker failed (rc={res.returncode}):\n"
                f"STDOUT: {res.stdout[-1000:]}\nSTDERR: {res.stderr[-1200:]}"
            )
        return json.loads(out_p.read_text(encoding="utf-8"))


def get_stage4_audio_champions(device: str = "cpu") -> Dict[str, Any]:
    """Fail-soft loader: load the Stage-4 audio champions (music/sfx + speech-duplex) from disk.

    Never raises and never returns nn.Module objects (JSON-safe). Returns
    ``{"loaded_count": int, "slots": {name: {"loaded": bool, ...}}}``; if the stage4 dir or
    the promoter module is unavailable every slot reports ``{"loaded": False, "error": ...}``."""
    out: Dict[str, Any] = {"loaded_count": 0, "slots": {}}
    slots = ("audio_music_sfx_hh", "speech_duplex_champion")
    try:
        eval_dir = str(THIS_DIR.parent / "forge_inkling_eval")
        if eval_dir not in sys.path:
            sys.path.insert(0, eval_dir)
        from archevolve_stage4_promoter import load_stage4_champion_operator
        for slot in slots:
            info = load_stage4_champion_operator(slot, device=device)
            info = {k: v for k, v in info.items() if k != "module"}
            out["slots"][slot] = {"loaded": bool(info.get("available")), **{k: v for k, v in info.items() if k != "available"}}
            if info.get("available"):
                out["loaded_count"] += 1
    except Exception as exc:
        for slot in slots:
            out["slots"][slot] = {"loaded": False, "error": str(exc)[:200]}
    return out


def run_self_test() -> int:
    print("[self-test] Running CPU-only studio mastering & safety tests...")
    t0 = time.perf_counter()
    sr = 32000
    t = np.linspace(0.0, 31.0, sr * 31, endpoint=False, dtype=np.float32)
    sig = (0.3 * np.sin(2.0 * np.pi * 220.0 * t) + 0.15 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)
    looped = circular_equal_power_loop(sig, crossfade_s=1.5, sr=sr, min_duration_s=30.2)
    assert looped.size >= int(30.2 * sr), f"Looped audio too short: {looped.size}"
    st = mono_to_stereo_haas(looped[:44100], sr=44100)
    assert st.shape == (44100, 2)

    with tempfile.TemporaryDirectory(prefix="cw_na_st_") as td:
        out_bgm = Path(td) / "test_bgm.ogg"
        m1 = master_and_encode_ogg(sig, out_bgm, is_bgm=True, sr_in=sr, sr_out=44100)
        assert out_bgm.is_file() and out_bgm.read_bytes()[:4] == b"OggS"
        assert m1["duration_s"] >= 30.0 and m1["peak_dbfs"] <= -1.3

        out_sfx = Path(td) / "test_sfx.ogg"
        m2 = master_and_encode_ogg(sig[:sr * 2], out_sfx, is_bgm=False, sr_in=sr, sr_out=44100)
        assert out_sfx.is_file() and out_sfx.read_bytes()[:4] == b"OggS"
        assert 0.5 <= m2["duration_s"] <= 2.1

    assert len(BGM_SPECS) == 17 and len(SFX_SPECS) == 11
    audio_ch = get_stage4_audio_champions("cpu")
    assert "loaded_count" in audio_ch and "slots" in audio_ch and len(audio_ch["slots"]) == 2
    try:
        assert_safe_target("cuda:" + "1", "selftest")
        raise AssertionError("Safety guard failed")
    except (PermissionError, ValueError, RuntimeError):
        pass

    print(
        f"[self-test] PASS (17 BGM + 11 SFX specs, 30.5s circular loop peak={m1['peak_dbfs']}dBFS, "
        f"OggS encode OK, {time.perf_counter()-t0:.2f}s)."
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", action="store_true", help="Generate all 17 neural BGMs + 11 SFX on GPU 0")
    ap.add_argument("--out-dir", type=Path, default=MASTERED_MEDIA_DIR)
    ap.add_argument("--self-test", action="store_true", help="Run fast CPU-only self-test")
    ap.add_argument("--_gpu0-worker", nargs=2, metavar=("IN_JSON", "OUT_JSON"), help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args._gpu0_worker:
        in_p, out_p = args._gpu0_worker
        payload = json.loads(Path(in_p).read_text(encoding="utf-8"))
        res = _run_gpu0_worker(payload)
        Path(out_p).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return 0

    if args.self_test:
        return run_self_test()

    if args.build:
        res = build_neural_audio_pack(out_dir=args.out_dir)
        print(json.dumps(res, indent=2))
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
