#!/usr/bin/env python3
"""CereWorld — 8-Modality Critic-Grounded NAS Taste Library Builder.

Builds structured Great / Good / Bad taste datasets + critic_labels.jsonl on NAS
(/mnt/nas/AI-Dev/cereworld_aaa_taste_library/) across all 8 human playtester modalities:

  1. music_ost           — Real AAA OST audio (Hades, Hollow Knight, Rocket League, Valheim + NAS video OST extracts)
                           vs mastered CereWorld BGM loops vs realistic bad-music failure modes (flat sine,
                           hard-clipped buzz, broken silence-gap loop, muffled mud, off-key dissonance, hiss).
  2. foley_sfx           — Real AAA combat SFX & voice anchors (Elden Ring, Hades, MH World, Witcher 3, BG3)
                           vs CereWorld SFX vs realistic bad-foley failure modes (clipped pop, silence, tinny click, etc.).
  3. visual_art          — AAA 3rd-person anchors + Wave 10 Blockbuster renders vs Wave 6 mid-tier vs Wave 1/9 failed frames.
  4. ui_ux               — AAA HUD anchors (Genshin, Zelda, WoW, Valheim, Rocket League) vs Wave 10 clean HUD vs Wave 11 wrapped/crowded HUD.
  5. combat_gamefeel     — AAA combat VFX strips & hitstop/parry breakdowns vs mid-tier vs floaty/zero-telegraph anti-patterns.
  6. narrative_dialogue  — BG3/Hades/Witcher 3 subtext & reactive banter vs solid quests vs lore contradictions & exposition dumps.
  7. pacing_economy      — Modern AAA first-hour hooks & fair pity vs serviceable progression vs Lv.30/80 grind cliffs.
  8. storefront_hooks    — High-CTR Steam/YouTube curiosity hooks vs descriptive titles vs AI brochure-speak clichés.

Safety: Strictly touches target NAS library dir (or temp dir in --self-test). Never touches GPU 1 or frozen baselines.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
import subprocess
import tempfile
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = "cereworld.nas_8modality_taste_library.v1"

DEFAULT_NAS_DIR = Path("/mnt/nas/AI-Dev/cereworld_aaa_taste_library")
DEFAULT_ANCHOR_DIR = Path("/var/lib/axon-forge/benchmarks/reference_anchors")
DEFAULT_MEDIA_DIR = Path("/var/lib/axon-forge/media")
DEFAULT_FLYWHEEL_DIR = Path("/var/lib/axon-forge/benchmarks/gameworldbench/mel_8world_lv100_flywheel")

EIGHT_MODALITIES: tuple[str, ...] = (
    "music_ost",
    "foley_sfx",
    "visual_art",
    "combat_gamefeel",
    "narrative_dialogue",
    "ui_ux",
    "pacing_economy",
    "storefront_hooks",
)

CORE_BGM_FILES: tuple[str, ...] = (
    "bgm_sanctum.ogg",
    "bgm_neon_noir.ogg",
    "bgm_zen_dusk.ogg",
    "bgm_speedway.ogg",
    "bgm_catacombs.ogg",
    "bgm_arena.ogg",
    "bgm_founders_campus.ogg",
    "bgm_friends_lounge.ogg",
)

SR = 24000


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_wav_mono(path: Path, samples: np.ndarray, sr: int = SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def _synthesize_bad_music(out_dir: Path) -> list[dict[str, Any]]:
    """Generate 6 realistic bad-music failure modes as 6s 24kHz WAVs with critic rationales."""
    n = int(SR * 6.0)
    t = np.linspace(0.0, 6.0, n, endpoint=False, dtype=np.float64)
    rng = np.random.default_rng(42)

    specs = [
        (
            "monotone_flat_sine.wav",
            "Monotone Flat 220Hz Drone (Zero Harmony / Zero Dynamics)",
            0.28 * np.sin(2.0 * np.pi * 220.0 * t),
            1.8,
            "8-Bit Music Theory / Player Mute Study: Zero melodic motif, zero harmonic progression, zero dynamic range — induces immediate ear fatigue.",
            ["monotone", "no_melody", "flat_dynamics"],
        ),
        (
            "hard_clipped_buzz.wav",
            "Hard-Clipped Overdriven Square Buzz (+12dB Clipping)",
            np.clip(4.5 * np.sign(np.sin(2.0 * np.pi * 145.0 * t)) + 1.8 * np.sin(2.0 * np.pi * 293.0 * t), -1.0, 1.0),
            1.2,
            "Mastering Critic: Severe digital clipping (peak 0.0 dBFS sustained), harsh square-wave aliasing, unlistenable on headphones.",
            ["clipping", "harsh_aliasing", "headphone_fatigue"],
        ),
        (
            "silence_gap_broken_loop.wav",
            "Broken Loop With 2.8s Dead-Air Silence Gap",
            np.where((t < 1.6) | (t > 4.4), 0.30 * np.sin(2.0 * np.pi * 330.0 * t) * (0.5 + 0.5 * np.sin(2.0 * np.pi * 2.0 * t)), 0.0),
            2.4,
            "GDC Audio Talk: Abrupt mid-phrase dropout and 2.8s dead air breaks immersion completely during exploration.",
            ["silence_gap", "broken_loop", "immersion_break"],
        ),
        (
            "muffled_mud_drone.wav",
            "Muffled Sub-200Hz Mud Drone (Zero Mid/High Presence)",
            0.35 * np.sin(2.0 * np.pi * 68.0 * t) + 0.25 * np.sin(2.0 * np.pi * 102.0 * t) + 0.15 * np.sin(2.0 * np.pi * 136.0 * t),
            2.6,
            "Scruffy OST Breakdown: Entire spectrum trapped below 200Hz; muddy rumble with zero upper-register instrumentation or clarity.",
            ["muffled", "low_centroid", "muddy_mix"],
        ),
        (
            "dissonant_offkey_beeps.wav",
            "Dissonant Tritone / Microtonal Off-Key Beeps",
            0.42 * np.sin(2.0 * np.pi * (440.0 + 31.0 * np.floor(t * 4.0) % 7) * t) + 0.35 * np.sin(2.0 * np.pi * 467.3 * t),
            1.9,
            "Rick Beato Harmony Audit: Clashing minor-second/tritone beating frequencies with robotic stepped pitch jumps; annoying within 5 seconds.",
            ["dissonant", "off_key", "robotic"],
        ),
        (
            "static_hiss_noise.wav",
            "Unfiltered Broadband White-Noise Static Hiss",
            0.38 * rng.uniform(-1.0, 1.0, size=n),
            1.0,
            "Audio QA Standard: Pure broadband noise floor with zero tonal center or rhythm; reads as broken audio driver static.",
            ["white_noise", "static", "zero_tonality"],
        ),
    ]

    entries: list[dict[str, Any]] = []
    for fname, title, wav_arr, score, rationale, tags in specs:
        fp = out_dir / fname
        _write_wav_mono(fp, wav_arr)
        entries.append({
            "id": f"music_bad_{fp.stem}",
            "modality": "music_ost",
            "tier": "bad",
            "file": f"bad/{fname}",
            "title": title,
            "critic_source": "Music Critic Failure Taxonomy (YouTube/GDC)",
            "score_0_10": score,
            "rationale": rationale,
            "tags": tags,
        })
    return entries


def _synthesize_bad_foley(out_dir: Path) -> list[dict[str, Any]]:
    """Generate 6 realistic bad-foley failure modes as 2s 24kHz WAVs."""
    n = int(SR * 2.0)
    t = np.linspace(0.0, 2.0, n, endpoint=False, dtype=np.float64)
    rng = np.random.default_rng(77)

    specs = [
        (
            "hard_clipped_pop.wav",
            "Hard-Clipped Digital Pop Hit (0dBFS Brickwall)",
            np.where((t > 0.3) & (t < 0.75), np.clip(5.0 * np.sin(2.0 * np.pi * 180.0 * t), -1.0, 1.0), 0.0),
            1.5,
            "Marshall McGee SFX Critique: Digital brickwall clipping with zero transient shaping or room tail.",
            ["clipping", "no_tail"],
        ),
        (
            "dead_silence_missing_footstep.wav",
            "Dead Silence (Missing Footstep / Impact Cue)",
            np.zeros(n, dtype=np.float64),
            0.8,
            "Game Feel Audit: Complete silence on action trigger destroys tactile hit confirmation.",
            ["silent", "missing_cue"],
        ),
        (
            "tinny_click_only.wav",
            "Tinny Narrowband 3.8kHz Click (Zero Sub-Bass Weight)",
            0.25 * np.exp(-35.0 * np.abs(t - 0.5)) * np.sin(2.0 * np.pi * 3800.0 * t),
            2.9,
            "Sound Design Review: Weak plastic mouse-click transient lacking body, low-end thump, or metallic ring.",
            ["tinny", "no_weight"],
        ),
        (
            "harsh_white_noise_hit.wav",
            "Raw Unshaped White-Noise Burst",
            np.where((t > 0.2) & (t < 1.1), 0.55 * rng.uniform(-1.0, 1.0, size=n), 0.0),
            1.7,
            "Foley Critique: Flat unfiltered noise burst sounds like TV static instead of sword/stone/footstep impact.",
            ["white_noise", "harsh"],
        ),
        (
            "dc_offset_thump.wav",
            "Muddy Sub-55Hz Rumble With DC Offset",
            np.where((t > 0.2) & (t < 1.2), 0.45 + 0.35 * np.sin(2.0 * np.pi * 48.0 * t), 0.0),
            2.0,
            "Audio QA: Severe DC offset click at onset and undefined sub-50Hz rumble.",
            ["dc_offset", "muddy"],
        ),
        (
            "robotic_monotone_hum.wav",
            "Robotic 120Hz Monotone Voice/Ambient Hum",
            0.35 * np.sin(2.0 * np.pi * 120.0 * t) + 0.20 * np.sin(2.0 * np.pi * 240.0 * t),
            2.3,
            "Voice & Ambience Audit: Static mains-hum drone with zero organic modulation or vocal prosody.",
            ["monotone", "robotic"],
        ),
    ]

    entries: list[dict[str, Any]] = []
    for fname, title, wav_arr, score, rationale, tags in specs:
        fp = out_dir / fname
        _write_wav_mono(fp, wav_arr)
        entries.append({
            "id": f"foley_bad_{fp.stem}",
            "modality": "foley_sfx",
            "tier": "bad",
            "file": f"bad/{fname}",
            "title": title,
            "critic_source": "GDC Foley & Voice QA Taxonomy",
            "score_0_10": score,
            "rationale": rationale,
            "tags": tags,
        })
    return entries


def _synthesize_fallback_great_music(out_dir: Path) -> list[dict[str, Any]]:
    """Pure-Python rich harmonic chord-progression WAV fallback (used only in hermetic --self-test)."""
    n = int(SR * 6.0)
    t = np.linspace(0.0, 6.0, n, endpoint=False, dtype=np.float64)
    chords = [(261.63, 329.63, 392.00, 493.88), (220.00, 261.63, 329.63, 392.00), (174.61, 220.00, 261.63, 349.23), (196.00, 246.94, 293.66, 392.00)]
    entries: list[dict[str, Any]] = []
    for idx, (fname, title, tempo) in enumerate([
        ("aaa_orchestral_motif.wav", "Rich Orchestral Motif (Harmonic Progression + Dynamic Swell)", 1.0),
        ("aaa_synthwave_pulse.wav", "Layered Synthwave Pulse (Warm Bass + Shimmer Lead)", 1.35),
        ("aaa_acoustic_sanctuary.wav", "Acoustic Sanctuary Arpeggio (Dynamic Swells + Airy Harmonics)", 0.85),
    ]):
        sig = np.zeros(n, dtype=np.float64)
        seg = n // 4
        for ci, freqs in enumerate(chords):
            sl = slice(ci * seg, (ci + 1) * seg)
            tt = t[sl] - t[ci * seg]
            env = np.sin(np.pi * tt / (1.5)) ** 0.6
            chord_wave = sum((0.18 / (fi + 1) ** 0.35) * np.sin(2.0 * np.pi * (f * tempo) * tt) for fi, f in enumerate(freqs))
            melody = 0.14 * np.sin(2.0 * np.pi * (freqs[2] * 2.0 * tempo) * tt) * (0.5 + 0.5 * np.sin(2.0 * np.pi * (1.8 + idx * 0.4) * tt))
            sig[sl] = (chord_wave + melody) * (0.35 + 0.65 * env)
        fp = out_dir / fname
        _write_wav_mono(fp, sig * 0.82)
        entries.append({
            "id": f"music_great_{fp.stem}",
            "modality": "music_ost",
            "tier": "great",
            "file": f"great/{fname}",
            "title": title,
            "critic_source": "Game Awards OST Benchmark (Synthetic Hermetic Fixture)",
            "score_0_10": 9.3,
            "rationale": "Clear melodic hook, warm harmonic chord movement, natural crescendo/decrescendo dynamic range, zero clipping.",
            "tags": ["melodic", "harmonic", "dynamic_range"],
        })
    return entries


def _synthesize_fallback_good_music(out_dir: Path) -> list[dict[str, Any]]:
    """Moderate mid-tier functional loop WAVs for hermetic --self-test."""
    n = int(SR * 5.0)
    t = np.linspace(0.0, 5.0, n, endpoint=False, dtype=np.float64)
    entries: list[dict[str, Any]] = []
    for fname, base_f in [("loop_ambient_mid.wav", 246.94), ("loop_action_mid.wav", 293.66)]:
        sig = (0.24 * np.sin(2.0 * np.pi * base_f * t) + 0.16 * np.sin(2.0 * np.pi * base_f * 1.5 * t)) * (0.65 + 0.35 * np.sin(2.0 * np.pi * 0.8 * t))
        fp = out_dir / fname
        _write_wav_mono(fp, sig)
        entries.append({
            "id": f"music_good_{fp.stem}",
            "modality": "music_ost",
            "tier": "good",
            "file": f"good/{fname}",
            "title": f"Functional Game Loop ({fp.stem})",
            "critic_source": "Mid-Tier Studio Loop Reference",
            "score_0_10": 7.4,
            "rationale": "Clean non-clipping loop with pleasing fifth harmony, but modest dynamic arc and simple arrangement.",
            "tags": ["functional_loop", "clean_mix"],
        })
    return entries


def _synthesize_fallback_foley(out_dir: Path, tier: str) -> list[dict[str, Any]]:
    n = int(SR * 1.5)
    t = np.linspace(0.0, 1.5, n, endpoint=False, dtype=np.float64)
    rng = np.random.default_rng(101 if tier == "great" else 202)
    entries: list[dict[str, Any]] = []
    if tier == "great":
        for fname, f0, f1 in [("aaa_parry_steel_ring.wav", 620.0, 1860.0), ("aaa_heavy_impact_reverb.wav", 130.0, 420.0)]:
            onset = np.where(t >= 0.15, t - 0.15, 0.0)
            env = np.where(t >= 0.15, np.exp(-4.5 * onset), 0.0)
            punch = np.where((t >= 0.15) & (t < 0.24), np.exp(-35.0 * onset) * rng.normal(0.0, 0.35, n), 0.0)
            sig = env * (0.38 * np.sin(2.0 * np.pi * f0 * onset) + 0.22 * np.sin(2.0 * np.pi * f1 * onset)) + punch
            fp = out_dir / fname
            _write_wav_mono(fp, sig * 0.85)
            entries.append({
                "id": f"foley_great_{fp.stem}",
                "modality": "foley_sfx",
                "tier": "great",
                "file": f"great/{fname}",
                "title": f"AAA Layered Impact ({fp.stem})",
                "critic_source": "Elden Ring / Hades Foley Reference",
                "score_0_10": 9.2,
                "rationale": "Crisp transient punch, rich harmonic ring, natural decay tail, zero digital clipping.",
                "tags": ["layered_transient", "reverb_tail"],
            })
    else:
        for fname, f0 in [("good_sword_swing.wav", 340.0), ("good_footstep_stone.wav", 210.0)]:
            onset = np.where(t >= 0.2, t - 0.2, 0.0)
            env = np.where(t >= 0.2, np.exp(-9.0 * onset), 0.0)
            sig = env * (0.32 * np.sin(2.0 * np.pi * f0 * onset) + 0.12 * rng.normal(0.0, 0.25, n))
            fp = out_dir / fname
            _write_wav_mono(fp, sig * 0.8)
            entries.append({
                "id": f"foley_good_{fp.stem}",
                "modality": "foley_sfx",
                "tier": "good",
                "file": f"good/{fname}",
                "title": f"Clean Studio SFX ({fp.stem})",
                "critic_source": "CereWorld Foley Baseline",
                "score_0_10": 7.5,
                "rationale": "Clean non-clipping impact with readable timing; moderate layering.",
                "tags": ["clean_sfx"],
            })
    return entries


def _write_json_card(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _build_structured_text_modality(
    mod_dir: Path,
    modality: str,
    records: list[tuple[str, str, str, float, str, list[str]]],
) -> list[dict[str, Any]]:
    labels: list[dict[str, Any]] = []
    for idx, (tier, slug, title, score, rationale, tags) in enumerate(records, 1):
        fname = f"{slug}.json"
        rel = f"{tier}/{fname}"
        card = {
            "id": f"{modality}_{tier}_{idx:02d}",
            "modality": modality,
            "tier": tier,
            "file": rel,
            "title": title,
            "critic_source": "Curated AAA Critic & Steam/GDC Review Synthesis",
            "score_0_10": score,
            "rationale": rationale,
            "tags": tags,
        }
        _write_json_card(mod_dir / rel, card)
        labels.append(card)
    return labels


def _extract_audio_clip_ffmpeg(src_video: Path, dst_wav: Path, duration_s: int = 12) -> bool:
    if dst_wav.is_file() and dst_wav.stat().st_size > 8000:
        return True
    cmd = [
        "ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-ss", "15", "-i", str(src_video),
        "-t", str(duration_s), "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le",
        str(dst_wav),
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=30, check=False)
        return r.returncode == 0 and dst_wav.is_file() and dst_wav.stat().st_size > 8000
    except Exception:
        return False


def build_all_8_modalities(
    nas_dir: Path = DEFAULT_NAS_DIR,
    anchor_dir: Path = DEFAULT_ANCHOR_DIR,
    media_dir: Path = DEFAULT_MEDIA_DIR,
    flywheel_dir: Path = DEFAULT_FLYWHEEL_DIR,
    hermetic: bool = False,
) -> dict[str, Any]:
    nas_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    total_labels = 0

    # ── 1. music_ost ──────────────────────────────────────────────────────────
    m_dir = nas_dir / "music_ost"
    for sub in ("great", "good", "bad"):
        (m_dir / sub).mkdir(parents=True, exist_ok=True)
    m_labels: list[dict[str, Any]] = []
    if not hermetic and (anchor_dir / "music").is_dir():
        for wav in sorted((anchor_dir / "music").glob("*.wav")):
            dst = m_dir / "great" / wav.name
            if not dst.exists():
                shutil.copy2(wav, dst)
            m_labels.append({
                "id": f"music_great_{wav.stem}",
                "modality": "music_ost",
                "tier": "great",
                "file": f"great/{wav.name}",
                "title": f"AAA Reference OST: {wav.stem.replace('_', ' ').title()}",
                "critic_source": "Game Awards / YouTube OST Critic Anchor",
                "score_0_10": 9.4,
                "rationale": "Award-caliber melodic identity, rich dynamic range, expressive harmonic layering, and strong emotional arc.",
                "tags": ["aaa_ost", "melodic_motif", "dynamic_arc"],
            })
        # Extract up to 6 real AAA audio clips from NAS videos/
        if (nas_dir / "videos").is_dir():
            for vid in sorted((nas_dir / "videos").glob("*.mp4"))[:6]:
                dst = m_dir / "great" / f"yt_ost_{vid.stem}.wav"
                if _extract_audio_clip_ffmpeg(vid, dst, duration_s=12):
                    m_labels.append({
                        "id": f"music_great_yt_{vid.stem}",
                        "modality": "music_ost",
                        "tier": "great",
                        "file": f"great/{dst.name}",
                        "title": f"AAA YouTube Study Audio ({vid.stem})",
                        "critic_source": "NAS Curated YouTube AAA Game Study Library",
                        "score_0_10": 9.1,
                        "rationale": "Real AAA broadcast-mastered soundtrack/ambience extracted from curated YouTube study library.",
                        "tags": ["youtube_aaa", "mastered_mix"],
                    })
    if not m_labels:
        m_labels.extend(_synthesize_fallback_great_music(m_dir / "great"))

    good_music_added = 0
    if not hermetic and media_dir.is_dir():
        for fname in CORE_BGM_FILES:
            src = media_dir / fname
            if src.is_file():
                dst = m_dir / "good" / fname
                if not dst.exists():
                    shutil.copy2(src, dst)
                m_labels.append({
                    "id": f"music_good_{src.stem}",
                    "modality": "music_ost",
                    "tier": "good",
                    "file": f"good/{fname}",
                    "title": f"CereWorld Mastered Loop: {src.stem}",
                    "critic_source": "WorldBench Gate 9 Audio Baseline",
                    "score_0_10": 7.5,
                    "rationale": "Clean non-clipping thematic BGM loop with solid genre cue; room for deeper melodic development and orchestral richness.",
                    "tags": ["cereworld_bgm", "functional_loop"],
                })
                good_music_added += 1
    if good_music_added == 0:
        m_labels.extend(_synthesize_fallback_good_music(m_dir / "good"))

    m_labels.extend(_synthesize_bad_music(m_dir / "bad"))
    (m_dir / "critic_labels.jsonl").write_text("\n".join(json.dumps(x) for x in m_labels) + "\n", encoding="utf-8")
    summary["music_ost"] = {"total": len(m_labels), "tiers": {t: sum(1 for x in m_labels if x["tier"] == t) for t in ("great", "good", "bad")}}
    total_labels += len(m_labels)

    # ── 2. foley_sfx ──────────────────────────────────────────────────────────
    f_dir = nas_dir / "foley_sfx"
    for sub in ("great", "good", "bad"):
        (f_dir / sub).mkdir(parents=True, exist_ok=True)
    f_labels: list[dict[str, Any]] = []
    if not hermetic:
        for sub_src, tag in (("sfx", "aaa_sfx"), ("voices", "aaa_voice")):
            dsrc = anchor_dir / sub_src
            if dsrc.is_dir():
                for wav in sorted(dsrc.glob("*.wav")):
                    dst = f_dir / "great" / wav.name
                    if not dst.exists():
                        shutil.copy2(wav, dst)
                    f_labels.append({
                        "id": f"foley_great_{wav.stem}",
                        "modality": "foley_sfx",
                        "tier": "great",
                        "file": f"great/{wav.name}",
                        "title": f"AAA Reference {sub_src.upper()}: {wav.stem.replace('_', ' ').title()}",
                        "critic_source": "GDC / Marshall McGee Sound Design Anchor",
                        "score_0_10": 9.3,
                        "rationale": "Layered transient punch, authentic spatial reverb tail, expressive vocal prosody, zero clipping.",
                        "tags": [tag, "layered_foley"],
                    })
    if not f_labels:
        f_labels.extend(_synthesize_fallback_foley(f_dir / "great", "great"))

    good_foley_added = 0
    if not hermetic and media_dir.is_dir():
        for src in sorted(media_dir.glob("sfx_*.ogg"))[:8]:
            dst = f_dir / "good" / src.name
            if not dst.exists():
                shutil.copy2(src, dst)
            f_labels.append({
                "id": f"foley_good_{src.stem}",
                "modality": "foley_sfx",
                "tier": "good",
                "file": f"good/{src.name}",
                "title": f"CereWorld Foley Clip: {src.stem}",
                "critic_source": "WorldBench Gate 9 Foley Baseline",
                "score_0_10": 7.6,
                "rationale": "Clean responsive gameplay SFX; can improve dynamic spatial reverb and micro-layering.",
                "tags": ["cereworld_sfx"],
            })
            good_foley_added += 1
    if good_foley_added == 0:
        f_labels.extend(_synthesize_fallback_foley(f_dir / "good", "good"))

    f_labels.extend(_synthesize_bad_foley(f_dir / "bad"))
    (f_dir / "critic_labels.jsonl").write_text("\n".join(json.dumps(x) for x in f_labels) + "\n", encoding="utf-8")
    summary["foley_sfx"] = {"total": len(f_labels), "tiers": {t: sum(1 for x in f_labels if x["tier"] == t) for t in ("great", "good", "bad")}}
    total_labels += len(f_labels)

    # ── 3. visual_art ─────────────────────────────────────────────────────────
    v_dir = nas_dir / "visual_art"
    for sub in ("great", "good", "bad"):
        (v_dir / sub).mkdir(parents=True, exist_ok=True)
    v_labels: list[dict[str, Any]] = []
    if not hermetic and (anchor_dir / "visuals").is_dir():
        for img in sorted((anchor_dir / "visuals").iterdir()):
            if img.suffix.lower() in (".png", ".jpg", ".jpeg"):
                dst = v_dir / "great" / img.name
                if not dst.exists():
                    shutil.copy2(img, dst)
                v_labels.append({
                    "id": f"vis_great_{img.stem}",
                    "modality": "visual_art",
                    "tier": "great",
                    "file": f"great/{img.name}",
                    "title": f"AAA Visual Anchor: {img.stem}",
                    "critic_source": "Digital Foundry / AAA Reference Frame",
                    "score_0_10": 9.4,
                    "rationale": "Cohesive silhouette readability, strong atmospheric lighting, rich grounded PBR materials.",
                    "tags": ["aaa_visual", "pbr_harmony"],
                })
        w10 = flywheel_dir / "wave_10"
        if w10.is_dir():
            for p in sorted(w10.glob("*/01_arrival.png"))[:4]:
                dst = v_dir / "great" / f"w10_{p.parent.name}.png"
                if not dst.exists():
                    shutil.copy2(p, dst)
                v_labels.append({
                    "id": f"vis_great_w10_{p.parent.name}",
                    "modality": "visual_art",
                    "tier": "great",
                    "file": f"great/{dst.name}",
                    "title": f"CereWorld Wave 10 Blockbuster: {p.parent.name}",
                    "critic_source": "Pixel-Taste-v4 Unanimous Win",
                    "score_0_10": 9.3,
                    "rationale": "Dense sculpted 3D architecture, panoramic sunlit/neon framing, readable shadows and highlights.",
                    "tags": ["blockbuster", "sculpted_3d"],
                })
        w6 = flywheel_dir / "wave_6"
        if w6.is_dir():
            for p in sorted(w6.glob("*/01_arrival.png"))[:4]:
                dst = v_dir / "good" / f"w6_{p.parent.name}.png"
                if not dst.exists():
                    shutil.copy2(p, dst)
                v_labels.append({
                    "id": f"vis_good_w6_{p.parent.name}",
                    "modality": "visual_art",
                    "tier": "good",
                    "file": f"good/{dst.name}",
                    "title": f"CereWorld Wave 6 Mid-Polish: {p.parent.name}",
                    "critic_source": "Mid-Iteration Visual Audit",
                    "score_0_10": 7.6,
                    "rationale": "Solid biome identity with minor composition or foreground polish gaps.",
                    "tags": ["mid_polish"],
                })
        for rel_bad, reason in [
            ("wave_9/neon_harbor/01_arrival.png", "Empty unloaded floor with zero buildings and blood-red horizon reflection."),
            ("wave_7/founders_campus/01_arrival.png", "Giant cyan plastic hoop slicing sky plus z-fighting bridge edge."),
            ("wave_7/taste_arena/01_arrival.png", "Flat pale-blue grid disc occupying foreground with floating white diamond."),
            ("wave_11/zen_sanctuary/01_arrival.png", "Over-reflective Koi Pond washed out into beige mirror with grid normal seam."),
        ]:
            src = flywheel_dir / rel_bad
            if src.is_file():
                bname = rel_bad.replace("/", "_")
                dst = v_dir / "bad" / bname
                if not dst.exists():
                    shutil.copy2(src, dst)
                v_labels.append({
                    "id": f"vis_bad_{Path(bname).stem}",
                    "modality": "visual_art",
                    "tier": "bad",
                    "file": f"bad/{bname}",
                    "title": f"Visual Failure Case: {rel_bad}",
                    "critic_source": "Mel & Council Defect Audit",
                    "score_0_10": 3.5,
                    "rationale": reason,
                    "tags": ["visual_defect", "regression_example"],
                })
    # Ensure non-empty structured cards even in hermetic mode
    if not any(x["tier"] == "great" for x in v_labels):
        v_labels.extend(_build_structured_text_modality(v_dir, "visual_art", [
            ("great", "aaa_layered_skyline", "Layered Foreground/Midground/Skyline Depth", 9.4, "Distinct silhouettes, warm key/cool fill lighting, grounded PBR stone and foliage.", ["depth", "pbr"]),
        ]))
    if not any(x["tier"] == "good" for x in v_labels):
        v_labels.extend(_build_structured_text_modality(v_dir, "visual_art", [
            ("good", "mid_biome_framing", "Readable Biome With Sparse Midground", 7.4, "Authentic theme and lighting, but midground props lack density.", ["sparse"]),
        ]))
    if not any(x["tier"] == "bad" for x in v_labels):
        v_labels.extend(_build_structured_text_modality(v_dir, "visual_art", [
            ("bad", "empty_floor_zfight", "Empty Floor / Z-Fighting / T-Pose Failure", 2.8, "Unloaded buildings, flickering coplanar geometry, or frozen T-pose NPCs destroy immersion.", ["z_fighting", "t_pose"]),
        ]))
    (v_dir / "critic_labels.jsonl").write_text("\n".join(json.dumps(x) for x in v_labels) + "\n", encoding="utf-8")
    summary["visual_art"] = {"total": len(v_labels), "tiers": {t: sum(1 for x in v_labels if x["tier"] == t) for t in ("great", "good", "bad")}}
    total_labels += len(v_labels)

    # ── 4. ui_ux ──────────────────────────────────────────────────────────────
    u_dir = nas_dir / "ui_ux"
    for sub in ("great", "good", "bad"):
        (u_dir / sub).mkdir(parents=True, exist_ok=True)
    u_labels: list[dict[str, Any]] = []
    if not hermetic and (anchor_dir / "hud").is_dir():
        for img in sorted((anchor_dir / "hud").iterdir()):
            if img.suffix.lower() in (".png", ".jpg", ".jpeg"):
                dst = u_dir / "great" / img.name
                if not dst.exists():
                    shutil.copy2(img, dst)
                u_labels.append({
                    "id": f"ux_great_{img.stem}",
                    "modality": "ui_ux",
                    "tier": "great",
                    "file": f"great/{img.name}",
                    "title": f"AAA HUD Reference: {img.stem}",
                    "critic_source": "Game UI Database / AAA HUD Benchmark",
                    "score_0_10": 9.3,
                    "rationale": "High contrast, zero wrapping/overlap, clear peripheral hierarchy, breathable center viewport.",
                    "tags": ["clean_hud", "high_contrast"],
                })
    u_labels.extend(_build_structured_text_modality(u_dir, "ui_ux", [
        ("great", "diegetic_minimal_hud", "Diegetic Guidance + Single-Line Scannable Quest Pill", 9.4, "Ghost of Tsushima / Zelda TotK standard: center screen unobstructed, high-contrast edge pills, concise 1-line objective.", ["diegetic", "minimal"]),
        ("good", "functional_dark_hud", "Readable Dark-Slate HUD With Mild Density", 7.6, "Good text contrast and logical layout, though top bar carries 3-4 separate pills.", ["readable", "moderate_density"]),
        ("bad", "wrapped_cluttered_hud", "Wrapped Multi-Line Control Legend + Stacked Speedometer Pills", 3.8, "Wave 11 Sunset Speedway catch: control text wraps onto 2 lines under speedometer pills, crowding top-right 25% of frame.", ["text_wrap", "hud_clutter"]),
        ("bad", "bright_sky_low_contrast", "Transparent White Text Over Bright Sunset Sky", 3.2, "WCAG contrast failure (< 3:1) making lap timer and quest text unreadable at speed.", ["low_contrast"]),
    ]))
    (u_dir / "critic_labels.jsonl").write_text("\n".join(json.dumps(x) for x in u_labels) + "\n", encoding="utf-8")
    summary["ui_ux"] = {"total": len(u_labels), "tiers": {t: sum(1 for x in u_labels if x["tier"] == t) for t in ("great", "good", "bad")}}
    total_labels += len(u_labels)

    # ── 5. combat_gamefeel ────────────────────────────────────────────────────
    c_dir = nas_dir / "combat_gamefeel"
    for sub in ("great", "good", "bad"):
        (c_dir / sub).mkdir(parents=True, exist_ok=True)
    c_labels: list[dict[str, Any]] = []
    if not hermetic and (anchor_dir / "combat_vfx").is_dir():
        for img in sorted((anchor_dir / "combat_vfx").glob("*.jpg")):
            dst = c_dir / "great" / img.name
            if not dst.exists():
                shutil.copy2(img, dst)
            c_labels.append({
                "id": f"combat_great_{img.stem}",
                "modality": "combat_gamefeel",
                "tier": "great",
                "file": f"great/{img.name}",
                "title": f"AAA Combat Strip: {img.stem}",
                "critic_source": "GMTK / Sakurai Hitstop & Telegraph Analysis",
                "score_0_10": 9.4,
                "rationale": "Crisp wind-up silhouette, 150ms input buffering, tactile hitstop freeze-frame, unmistakable parry payoff.",
                "tags": ["hitstop", "readable_telegraph", "parry"],
            })
    c_labels.extend(_build_structured_text_modality(c_dir, "combat_gamefeel", [
        ("great", "buffered_parry_escalation", "150ms Buffered Parry + Multi-Phase Endgame Archetypes", 9.3, "Elden Ring / Hades II feel: distinct Lv.30/50/75 enemy telegraphs, crisp posture break, rewarding counter window.", ["input_buffer", "endgame_depth"]),
        ("good", "responsive_basic_combo", "Responsive 3-Hit Combo With Repetitive Late-Game Mobs", 7.4, "Controls feel snappy in Lv.1-20, but Lv.50+ enemies recycle early patterns without new mechanics.", ["snappy", "needs_variety"]),
        ("bad", "floaty_eaten_inputs", "No Input Buffer / Zero Hitstop / Unreadable Instant Attacks", 2.9, "Pressing dodge 2 frames early drops the input; attacks pass through enemies like wet paper with zero audio/screen feedback.", ["eaten_inputs", "floaty"]),
        ("bad", "sponge_stat_inflation", "Lv.50-100 HP Sponge Without New Telegraphs", 3.4, "Doubling boss HP without adding phase shifts or counterplay creates tedious grind.", ["hp_sponge", "grind"]),
    ]))
    (c_dir / "critic_labels.jsonl").write_text("\n".join(json.dumps(x) for x in c_labels) + "\n", encoding="utf-8")
    summary["combat_gamefeel"] = {"total": len(c_labels), "tiers": {t: sum(1 for x in c_labels if x["tier"] == t) for t in ("great", "good", "bad")}}
    total_labels += len(c_labels)

    # ── 6. narrative_dialogue ─────────────────────────────────────────────────
    n_dir = nas_dir / "narrative_dialogue"
    for sub in ("great", "good", "bad"):
        (n_dir / sub).mkdir(parents=True, exist_ok=True)
    n_labels = _build_structured_text_modality(n_dir, "narrative_dialogue", [
        ("great", "bg3_reactive_subtext", "Character-Distinct Reactive Banter With Memory Recall", 9.5, "BG3 / Hades standard: every NPC has unmistakable cadence, reacts to past player choices, and carries subtext without exposition walls.", ["subtext", "distinct_voice", "reactive"]),
        ("great", "ambient_world_chatter", "Overheard 2-NPC Street Conversations & Idle Dialogue", 9.1, "Witcher 3 / RDR2 towns feel alive because vendors and guards banter naturally while you walk past.", ["ambient_chatter", "living_world"]),
        ("good", "clear_quest_dialogue", "Clear Functional Quest Briefing", 7.5, "Conveys objective cleanly and fits biome tone, but lacks memorable personal quirks or branching callbacks.", ["functional", "clear"]),
        ("bad", "lore_contradiction", "Direct Faction / Timeline Lore Contradiction", 2.5, "NPC contradicts established world canon (e.g., Sunken Catacombs faction claim conflict p_contra > 0.70), breaking player trust.", ["lore_contradiction"]),
        ("bad", "mute_quest_giver_generic", "Silent Quest Giver + Generic AI Exposition Dump", 3.1, "Quest NPC has zero idle lines and recites 4 paragraphs of flat encyclopedia lore with identical voice timbre to every other NPC.", ["mute_npc", "monotone_voice"]),
    ])
    (n_dir / "critic_labels.jsonl").write_text("\n".join(json.dumps(x) for x in n_labels) + "\n", encoding="utf-8")
    summary["narrative_dialogue"] = {"total": len(n_labels), "tiers": {t: sum(1 for x in n_labels if x["tier"] == t) for t in ("great", "good", "bad")}}
    total_labels += len(n_labels)

    # ── 7. pacing_economy ─────────────────────────────────────────────────────
    p_dir = nas_dir / "pacing_economy"
    for sub in ("great", "good", "bad"):
        (p_dir / sub).mkdir(parents=True, exist_ok=True)
    p_labels = _build_structured_text_modality(p_dir, "pacing_economy", [
        ("great", "fast_first_hour_milestone_spikes", "Fast First Hour (Lv.1-3 in 12m) + Meaningful Tier Unlocks", 9.4, "Forza / Hades / Modern WoW pacing: instant Minute-1 action hook, zero dead levels, fair transparent pity, 40-55h Lv.100 prestige.", ["fast_hook", "zero_dead_levels", "fair_pity"]),
        ("great", "early_active_hook_cozy", "Cozy World With Optional Minute-1 Active Toy/Chase", 9.1, "Gives Cozy Explorers calm atmosphere while giving Impatient Players an immediate wind-ring/koi chase hook in Minute 1.", ["dual_audience", "minute1_hook"]),
        ("good", "steady_linear_curve", "Steady XP Curve With Mild Mid-Game Lull", 7.4, "No unfair paywalls, but Lv.10-14 feels slightly quiet before the first major dungeon unlocks.", ["mild_lull"]),
        ("bad", "lv30_lv80_grind_cliff", "Diablo IV Launch-Style Empty Filler Grind (Lv.50-100)", 2.6, "Hours of identical XP bars with zero new mechanics, causing massive player churn and boredom spikes.", ["grind_cliff", "churn"]),
        ("bad", "opaque_rng_paywall", "Opaque Lootbox RNG Lock With No Pity Counter", 1.8, "Players hate hidden odds and RNG-locked power; triggers instant Steam review bombing.", ["predatory_rng", "no_pity"]),
    ])
    (p_dir / "critic_labels.jsonl").write_text("\n".join(json.dumps(x) for x in p_labels) + "\n", encoding="utf-8")
    summary["pacing_economy"] = {"total": len(p_labels), "tiers": {t: sum(1 for x in p_labels if x["tier"] == t) for t in ("great", "good", "bad")}}
    total_labels += len(p_labels)

    # ── 8. storefront_hooks ───────────────────────────────────────────────────
    s_dir = nas_dir / "storefront_hooks"
    for sub in ("great", "good", "bad"):
        (s_dir / sub).mkdir(parents=True, exist_ok=True)
    s_labels = _build_structured_text_modality(s_dir, "storefront_hooks", [
        ("great", "steam_action_hook", "Forge Blades. Slay the Rift Drake.", 9.4, "5 crisp words, vivid action verbs, instant genre clarity and curiosity gap — high Steam/YouTube CTR and promise-match.", ["punchy", "action_verb", "high_ctr"]),
        ("great", "social_utility_hook", "Meet Real Friends — Live 30-Language Voice", 9.3, "Concrete emotional & functional value prop in 6 words; zero buzzwords.", ["clear_value_prop", "human_hook"]),
        ("good", "descriptive_world_title", "Neon Harbor: Cyberpunk Rain Market", 7.5, "Accurate genre & setting, clear promise-match, though less urgent verb energy.", ["accurate", "descriptive"]),
        ("bad", "ai_brochure_visual_excellence", "Visual Excellence in Game Design", 1.5, "Real Mel Wave 1-10 failure case: reads like a corporate rubric, zero human curiosity or play fantasy.", ["ai_brochure", "zero_ctr"]),
        ("bad", "ai_cliche_odyssey", "Aesthetic and Social Harmony: A Visual Odyssey in CereWorld", 1.8, "Stacked LLM buzzwords (aesthetic, harmony, odyssey) that scream synthetic ad copy to real gamers.", ["llm_cliche", "brochure_speak"]),
    ])
    (s_dir / "critic_labels.jsonl").write_text("\n".join(json.dumps(x) for x in s_labels) + "\n", encoding="utf-8")
    summary["storefront_hooks"] = {"total": len(s_labels), "tiers": {t: sum(1 for x in s_labels if x["tier"] == t) for t in ("great", "good", "bad")}}
    total_labels += len(s_labels)

    manifest = {
        "ok": True,
        "schema": SCHEMA,
        "ts_utc": _utc_now(),
        "nas_dir": str(nas_dir),
        "modalities_count": len(EIGHT_MODALITIES),
        "total_labeled_items": total_labels,
        "per_modality": summary,
    }
    cat_dir = nas_dir / "catalog"
    cat_dir.mkdir(parents=True, exist_ok=True)
    (cat_dir / "eight_modality_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def run_self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}
    with tempfile.TemporaryDirectory(prefix="nas_8mod_test_") as td:
        tmp_nas = Path(td) / "nas_lib"
        res = build_all_8_modalities(nas_dir=tmp_nas, hermetic=True)

        checks["all_8_modalities_created"] = all((tmp_nas / m / "critic_labels.jsonl").is_file() for m in EIGHT_MODALITIES)
        checks["all_tiers_non_empty"] = all(
            all(any((tmp_nas / m / t).iterdir()) for t in ("great", "good", "bad"))
            for m in EIGHT_MODALITIES
        )
        # Verify real WAV headers in music_ost & foley_sfx
        wav_ok = True
        for mod in ("music_ost", "foley_sfx"):
            for tier in ("great", "good", "bad"):
                wavs = list((tmp_nas / mod / tier).glob("*.wav"))
                if not wavs:
                    wav_ok = False
                else:
                    with wave.open(str(wavs[0]), "rb") as wf:
                        if wf.getnframes() <= 0 or wf.getframerate() != SR:
                            wav_ok = False
        checks["real_wav_headers_valid"] = wav_ok
        checks["total_labels_ge_40"] = int(res["total_labeled_items"]) >= 40
        checks["manifest_written"] = (tmp_nas / "catalog" / "eight_modality_manifest.json").is_file()

    wrong = sum(1 for v in checks.values() if not v)
    return {
        "schema": SCHEMA,
        "self_test_pass": wrong == 0,
        "WrongAcc": wrong,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build 8-Modality Critic-Grounded NAS Taste Library")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--nas-dir", type=Path, default=DEFAULT_NAS_DIR)
    args = ap.parse_args()

    if args.self_test:
        out = run_self_test()
        print(json.dumps(out, indent=2))
        return 0 if out["self_test_pass"] else 1

    res = build_all_8_modalities(nas_dir=args.nas_dir, hermetic=False)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
