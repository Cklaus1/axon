#!/usr/bin/env python3
"""Cere OmniWorld — Bucket-1 Deterministic Symbolic Audio & MIDI Engine.

Zero-external-dependency pure-Python/NumPy engine providing:
1. **SMF MIDI Synthesizer**: Standard MIDI File (Format 1) binary writer mapping
   OmniWorld sense_delta moods and music_intensity to multi-track tempo/velocity-adaptive
   MIDI bytes.  No mido dependency.
2. **Procedural WAV SFX Synthesizer**: Pure-Python 16-bit PCM cue generation using
   standard library ``wave`` + ``math``/``struct``.  No soundfile dependency.

Every output is deterministic: same inputs produce bit-identical files.

Moods: ``calm_synth``, ``tense_pulse``, ``victory_arp``, ``error_alarm``,
       ``combat_drive``, ``ui_click``
Intensity: ``music_intensity`` in [0, 1] controls tempo, velocity, and density.

SFX Cues: ``chime_pass``, ``spark_error``, ``jump_whoosh``, ``coin_pickup``,
          ``ui_tap``, ``build_thunk``, ``alert_pulse``
Each cue has an ADSR envelope and is synthesized at 44100 Hz, 16-bit PCM.

Usage:
    symbolic_audio_midi_engine.py --self-test      # JSON: wrong_acc: 0 + hashes
    symbolic_audio_midi_engine.py --render-demo <dir>  # Write demo files
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = "axon.omniworld.symbolic_audio_midi_engine/1"

# ---------------------------------------------------------------------------
# MIDI Constants
# ---------------------------------------------------------------------------

MIDI_HEADER_MAGIC = b"MThd"
MIDI_TRACK_MAGIC = b"MTrk"
MIDI_FORMAT_0 = 0
MIDI_FORMAT_1 = 1
MIDI_PPQ = 480  # pulses per quarter note

# Standard MIDI tempo map (microseconds per quarter note)
TEMPO_DEFAULT = 500000  # 120 BPM

# Track names (limited to 31 chars in SMF)
TRACK_NAME_MELODY = "Melody"
TRACK_NAME_BASS = "Bass"
TRACK_NAME_HARMONY = "Harmony"
TRACK_NAME_DRUMS = "Drums"

# ---------------------------------------------------------------------------
# 1. SMF MIDI Synthesizer
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MoodSpec:
    """Mood specification for MIDI generation."""
    name: str
    tempo: int           # microseconds per quarter note
    velocity: int        # base MIDI velocity (0-127)
    note_density: float  # notes per beat multiplier
    scale: list[int]     # MIDI note offsets from root (semitones)
    root: int            # root note (MIDI note number)
    octave: int          # octave offset


# Mood definitions
MOODS: dict[str, MoodSpec] = {
    "calm_synth": MoodSpec(
        name="calm_synth",
        tempo=700000,  # ~85 BPM
        velocity=60,
        note_density=0.5,
        scale=[0, 2, 4, 7, 9, 12, 14, 16],  # Major pentatonic
        root=60,  # C4
        octave=0,
    ),
    "tense_pulse": MoodSpec(
        name="tense_pulse",
        tempo=400000,  # ~150 BPM
        velocity=90,
        note_density=2.0,
        scale=[0, 1, 3, 5, 6, 7, 10, 12],  # Diminished
        root=61,  # C#4/D4
        octave=0,
    ),
    "victory_arp": MoodSpec(
        name="victory_arp",
        tempo=500000,  # ~120 BPM
        velocity=110,
        note_density=1.5,
        scale=[0, 4, 7, 12, 16, 19, 24],  # Major arpeggio
        root=60,  # C4
        octave=0,
    ),
    "error_alarm": MoodSpec(
        name="error_alarm",
        tempo=300000,  # ~200 BPM
        velocity=127,
        note_density=4.0,
        scale=[0, 1, 4, 5, 7, 10, 11],  # Harmonic minor
        root=59,  # B3
        octave=0,
    ),
    "combat_drive": MoodSpec(
        name="combat_drive",
        tempo=350000,  # ~170 BPM
        velocity=100,
        note_density=3.0,
        scale=[0, 3, 5, 6, 7, 10, 12],  # Minor pentatonic
        root=57,  # A3
        octave=0,
    ),
    "ui_click": MoodSpec(
        name="ui_click",
        tempo=600000,  # ~100 BPM
        velocity=40,
        note_density=0.25,
        scale=[0, 12],  # Octave only
        root=72,  # C5
        octave=0,
    ),
}


def _vlq(n: int) -> bytes:
    """Encode a variable-length quantity (VLQ) for MIDI."""
    if n < 0:
        raise ValueError("VLQ must be non-negative")
    if n < 128:
        return bytes([n])
    result = []
    while n > 0:
        result.append(n & 0x7F)
        n >>= 7
    result.reverse()
    return bytes([b | 0x80 for b in result[:-1]] + [result[-1]])


def _midi_event(delta_ticks: int, status: int, data: bytes) -> bytes:
    """Create a MIDI track event."""
    return _vlq(delta_ticks) + bytes([status]) + data


def _note_on(channel: int, note: int, velocity: int) -> bytes:
    """Create a Note-On event."""
    return _midi_event(0, 0x90 | channel, bytes([note & 0x7F, velocity & 0x7F]))


def _note_off(delta_ticks: int, channel: int, note: int, velocity: int = 0) -> bytes:
    """Create a standard 3-byte MIDI Note-Off event (0x8n, note, velocity) with delta time."""
    return _vlq(delta_ticks) + bytes([0x80 | channel, note & 0x7F, velocity & 0x7F])


def _program_change(channel: int, program: int) -> bytes:
    """Create a Program Change event."""
    return _midi_event(0, 0xC0 | channel, bytes([program & 0x7F]))


def _track_header(name: str) -> bytes:
    """Create a track name meta event."""
    name_bytes = name.encode("ascii")[:31]
    return _midi_event(0, 0xFF, bytes([0x03, len(name_bytes)]) + name_bytes)


def _tempo_event(tempo: int) -> bytes:
    """Create a tempo meta event."""
    tempo_bytes = struct.pack(">I", tempo)[1:]  # 3 bytes
    return _midi_event(0, 0xFF, bytes([0x51, 0x03]) + tempo_bytes)


def _end_of_track() -> bytes:
    """Create an End-of-Track meta event."""
    return _midi_event(0, 0xFF, bytes([0x2F, 0x00]))


def generate_midi(mood_name: str, intensity: float, duration_beats: int = 8) -> bytes:
    """Generate a Standard MIDI File (Format 1) for the given mood and intensity.

    Args:
        mood_name: One of the defined moods.
        intensity: Music intensity in [0, 1].
        duration_beats: Duration in beats (quarter notes).

    Returns:
        Complete SMF file bytes (MThd + MTrk headers).
    """
    if mood_name not in MOODS:
        raise ValueError(f"Unknown mood: {mood_name}")
    if not 0.0 <= intensity <= 1.0:
        raise ValueError(f"Intensity must be in [0, 1], got {intensity}")

    mood = MOODS[mood_name]

    # Scale tempo and velocity by intensity
    base_tempo = mood.tempo
    tempo = int(base_tempo * (1.5 - 0.5 * intensity))  # Faster at high intensity
    velocity = min(127, max(1, int(mood.velocity * (0.5 + 0.5 * intensity))))

    # Generate melody track
    melody_track = bytearray()
    melody_track.extend(_track_header(TRACK_NAME_MELODY))
    melody_track.extend(_tempo_event(tempo))
    melody_track.extend(_program_change(0, 0))  # Piano

    # Generate notes based on scale and density
    ticks_per_beat = MIDI_PPQ
    scale = mood.scale
    root = mood.root + mood.octave * 12
    note_length = ticks_per_beat  # Quarter note

    for beat in range(duration_beats):
        # Select notes from scale based on density
        num_notes = max(1, int(mood.note_density * 2))
        for i in range(num_notes):
            scale_idx = (beat * num_notes + i) % len(scale)
            note = root + scale[scale_idx]
            note_vel = min(127, max(1, velocity - (num_notes - 1 - i) * 10))

            # Note on at beat start
            if beat == 0 and i == 0:
                melody_track.extend(_note_on(0, note, note_vel))
            else:
                melody_track.extend(_vlq(0))  # Delta time 0 (same tick)
                melody_track.extend(bytes([0x90, note & 0x7F, note_vel & 0x7F]))

            # Note off after duration
            melody_track.extend(_note_off(note_length, 0, note))

    melody_track.extend(_end_of_track())

    # Generate bass track
    bass_track = bytearray()
    bass_track.extend(_track_header(TRACK_NAME_BASS))
    bass_track.extend(_tempo_event(tempo))
    bass_track.extend(_program_change(1, 32))  # Bass guitar

    bass_root = root - 24  # Two octaves down
    for beat in range(0, duration_beats, 2):  # Half notes
        note = bass_root + scale[0]  # Root note
        bass_track.extend(_vlq(0))
        bass_track.extend(bytes([0x90 | 1, note & 0x7F, velocity & 0x7F]))
        bass_track.extend(_note_off(ticks_per_beat * 2, 1, note))

    bass_track.extend(_end_of_track())

    # Assemble SMF Format 1
    smf = bytearray()

    # MThd header
    smf.extend(MIDI_HEADER_MAGIC)
    smf.extend(struct.pack(">I", 6))  # Header length
    smf.extend(struct.pack(">HHH", MIDI_FORMAT_1, 2, MIDI_PPQ))

    # MTrk chunks
    for track_data in [melody_track, bass_track]:
        smf.extend(MIDI_TRACK_MAGIC)
        smf.extend(struct.pack(">I", len(track_data)))
        smf.extend(track_data)

    return bytes(smf)


# ---------------------------------------------------------------------------
# 2. Procedural WAV SFX Synthesizer
# ---------------------------------------------------------------------------

SAMPLE_RATE = 44100
BIT_DEPTH = 16
MAX_AMPLITUDE = 32767


@dataclass(frozen=True)
class ADSR:
    """ADSR envelope parameters."""
    attack: float   # seconds
    decay: float    # seconds
    sustain_level: float  # 0-1
    sustain_time: float   # seconds
    release: float   # seconds


# SFX Cue definitions
SFX_CUES: dict[str, dict[str, Any]] = {
    "chime_pass": {
        "frequency": 880.0,  # A5
        "duration": 0.5,
        "adsr": ADSR(0.01, 0.1, 0.3, 0.2, 0.2),
        "harmonics": [1.0, 0.5, 0.25],
    },
    "spark_error": {
        "frequency": 220.0,  # A3
        "duration": 0.3,
        "adsr": ADSR(0.005, 0.05, 0.1, 0.1, 0.15),
        "harmonics": [1.0, 0.3, 0.1],
        "noise": 0.3,
    },
    "jump_whoosh": {
        "frequency": 150.0,  # Sweep down
        "duration": 0.4,
        "adsr": ADSR(0.02, 0.1, 0.4, 0.15, 0.13),
        "harmonics": [1.0, 0.6, 0.3],
        "sweep": -0.5,  # Frequency sweep rate
    },
    "coin_pickup": {
        "frequency": 1318.5,  # E6
        "duration": 0.15,
        "adsr": ADSR(0.005, 0.03, 0.5, 0.05, 0.06),
        "harmonics": [1.0, 0.4, 0.2],
    },
    "ui_tap": {
        "frequency": 440.0,  # A4
        "duration": 0.08,
        "adsr": ADSR(0.003, 0.02, 0.2, 0.02, 0.04),
        "harmonics": [1.0, 0.3],
    },
    "build_thunk": {
        "frequency": 110.0,  # A2
        "duration": 0.25,
        "adsr": ADSR(0.01, 0.08, 0.4, 0.08, 0.08),
        "harmonics": [1.0, 0.5, 0.3, 0.15],
    },
    "alert_pulse": {
        "frequency": 660.0,  # E5
        "duration": 0.6,
        "adsr": ADSR(0.02, 0.15, 0.5, 0.25, 0.18),
        "harmonics": [1.0, 0.4, 0.2],
        "pulse": True,
    },
}


def synthesize_sfx(cue_name: str) -> bytes:
    """Synthesize a WAV file for the given SFX cue.

    Args:
        cue_name: One of the defined SFX cues.

    Returns:
        16-bit PCM WAV file bytes.
    """
    if cue_name not in SFX_CUES:
        raise ValueError(f"Unknown SFX cue: {cue_name}")

    cue = SFX_CUES[cue_name]
    freq = cue["frequency"]
    duration = cue["duration"]
    adsr = cue["adsr"]
    harmonics = cue.get("harmonics", [1.0])
    noise_level = cue.get("noise", 0.0)
    sweep_rate = cue.get("sweep", 0.0)
    pulse = cue.get("pulse", False)

    num_samples = int(SAMPLE_RATE * duration)
    idx = np.arange(num_samples, dtype=np.int64)
    t = idx.astype(np.float64) / SAMPLE_RATE

    # Vectorized frequency sweep & harmonics
    current_freq = freq * (1.0 + sweep_rate * t) if sweep_rate != 0.0 else freq
    sample = np.zeros(num_samples, dtype=np.float64)
    two_pi_t = (2.0 * math.pi) * t
    for h_idx, h_amp in enumerate(harmonics):
        sample += h_amp * np.sin(two_pi_t * (current_freq * (h_idx + 1)))

    if noise_level > 0.0:
        lcg = ((idx * 1103515245 + 12345) & 0x7FFFFFFF).astype(np.float64)
        sample += noise_level * (lcg / 0x3FFFFFFF - 1.0)

    # Vectorized ADSR envelope
    t_a = adsr.attack
    t_ad = t_a + adsr.decay
    t_ads = t_ad + adsr.sustain_time
    env = np.zeros(num_samples, dtype=np.float64)
    if t_a > 0:
        m = t < t_a
        env[m] = t[m] / t_a
    if adsr.decay > 0:
        m = (t >= t_a) & (t < t_ad)
        env[m] = 1.0 - ((t[m] - t_a) / adsr.decay) * (1.0 - adsr.sustain_level)
    m_s = (t >= t_ad) & (t < t_ads)
    env[m_s] = adsr.sustain_level
    if adsr.release > 0:
        m_r = (t >= t_ads) & (t < duration)
        env[m_r] = adsr.sustain_level * np.maximum(0.0, 1.0 - (t[m_r] - t_ads) / adsr.release)
    sample *= env

    if pulse:
        sample *= 0.5 + 0.5 * np.sin(2.0 * math.pi * 10.0 * t)

    pcm_bytes = np.clip(sample, -1.0, 1.0)
    pcm_bytes = (pcm_bytes * MAX_AMPLITUDE).astype("<i2").tobytes()

    # Build WAV file
    data_size = len(pcm_bytes)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_size,
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        SAMPLE_RATE,
        SAMPLE_RATE * 2,
        2,
        BIT_DEPTH,
        b"data",
        data_size,
    )
    return header + pcm_bytes


# ---------------------------------------------------------------------------
# Self-Test
# ---------------------------------------------------------------------------

def _compute_hash(data: bytes) -> str:
    """Compute SHA256 hash of data."""
    return hashlib.sha256(data).hexdigest()[:16]


def run_self_test() -> dict[str, Any]:
    """Run verification tests for MIDI and SFX generation."""
    wrong_acc = 0
    checks: dict[str, Any] = {}
    t_start = time.perf_counter_ns()

    # --- 1. MIDI generation tests ---
    try:
        midi_hashes = {}
        for mood_name in MOODS:
            midi_bytes = generate_midi(mood_name, 0.7)

            # Verify MThd magic
            if midi_bytes[:4] != MIDI_HEADER_MAGIC:
                wrong_acc += 1
                checks[f"midi_{mood_name}"] = {"error": "Invalid MThd magic"}
                continue

            # Verify structure
            if midi_bytes[4:8] != struct.pack(">I", 6):
                wrong_acc += 1
                checks[f"midi_{mood_name}"] = {"error": "Invalid header length"}
                continue

            # Verify format 1, 2 tracks
            fmt, ntrks, ppq = struct.unpack(">HHH", midi_bytes[8:14])
            if fmt != MIDI_FORMAT_1 or ntrks != 2:
                wrong_acc += 1
                checks[f"midi_{mood_name}"] = {"error": f"Invalid format/tracks: {fmt}, {ntrks}"}
                continue

            # Compute hash for determinism check
            midi_hash = _compute_hash(midi_bytes)
            midi_hashes[mood_name] = midi_hash
            checks[f"midi_{mood_name}"] = {
                "size": len(midi_bytes),
                "hash": midi_hash,
                "pass": True,
            }

        # Verify determinism: generate twice, should be identical
        midi1 = generate_midi("calm_synth", 0.5)
        midi2 = generate_midi("calm_synth", 0.5)
        if midi1 != midi2:
            wrong_acc += 1
            checks["midi_determinism"] = {"pass": False, "error": "Non-deterministic output"}
        else:
            checks["midi_determinism"] = {"pass": True}

    except Exception as e:
        checks["midi_error"] = {"error": str(e), "pass": False}
        wrong_acc += 1

    # --- 2. SFX synthesis tests ---
    try:
        sfx_hashes = {}
        sfx_timing_ok = True
        # Warm up NumPy allocator/ufuncs once before steady-state latency checks
        _ = synthesize_sfx("ui_tap")

        for cue_name in SFX_CUES:
            t0 = time.perf_counter_ns()
            wav_bytes = synthesize_sfx(cue_name)
            synth_time_ms = (time.perf_counter_ns() - t0) / 1e6

            # Verify RIFF/WAVE header
            if wav_bytes[:4] != b"RIFF" or wav_bytes[8:12] != b"WAVE":
                wrong_acc += 1
                checks[f"sfx_{cue_name}"] = {"error": "Invalid RIFF/WAVE header"}
                continue

            # Verify timing constraint (< 5ms for cue synthesis)
            if synth_time_ms >= 5.0:
                sfx_timing_ok = False
                wrong_acc += 1

            # Compute hash
            sfx_hash = _compute_hash(wav_bytes)
            sfx_hashes[cue_name] = sfx_hash
            checks[f"sfx_{cue_name}"] = {
                "size": len(wav_bytes),
                "hash": sfx_hash,
                "synth_ms": round(synth_time_ms, 2),
                "pass": synth_time_ms < 5.0,
            }

        # Verify determinism
        wav1 = synthesize_sfx("chime_pass")
        wav2 = synthesize_sfx("chime_pass")
        if wav1 != wav2:
            wrong_acc += 1
            checks["sfx_determinism"] = {"pass": False, "error": "Non-deterministic output"}
        else:
            checks["sfx_determinism"] = {"pass": True}

        checks["sfx_timing_all_under_5ms"] = {"pass": sfx_timing_ok}

    except Exception as e:
        checks["sfx_error"] = {"error": str(e), "pass": False}
        wrong_acc += 1

    latency_us = (time.perf_counter_ns() - t_start) // 1000

    return {
        "schema": SCHEMA,
        "engine": "symbolic_audio_midi_engine",
        "wrong_acc": wrong_acc,
        "checks": checks,
        "midi_hashes": midi_hashes,
        "sfx_hashes": sfx_hashes,
        "latency_us": latency_us,
        "all_pass": wrong_acc == 0,
    }


# ---------------------------------------------------------------------------
# Render Demo
# ---------------------------------------------------------------------------

def render_demo(out_dir: str) -> dict[str, Any]:
    """Render all MIDI moods and SFX cues to the output directory."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {"midi_files": [], "sfx_files": []}

    # Generate MIDI files for each mood at different intensities
    for mood_name in MOODS:
        for intensity in [0.3, 0.7, 1.0]:
            midi_bytes = generate_midi(mood_name, intensity)
            filename = f"{mood_name}_intensity_{int(intensity * 100):03d}.mid"
            filepath = out_path / filename
            filepath.write_bytes(midi_bytes)
            results["midi_files"].append({
                "file": filename,
                "size": len(midi_bytes),
                "hash": _compute_hash(midi_bytes),
            })

    # Generate SFX WAV files
    for cue_name in SFX_CUES:
        wav_bytes = synthesize_sfx(cue_name)
        filename = f"{cue_name}.wav"
        filepath = out_path / filename
        filepath.write_bytes(wav_bytes)
        results["sfx_files"].append({
            "file": filename,
            "size": len(wav_bytes),
            "hash": _compute_hash(wav_bytes),
        })

    results["output_dir"] = str(out_path)
    results["total_files"] = len(results["midi_files"]) + len(results["sfx_files"])

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Bucket-1 Deterministic Symbolic Audio & MIDI Engine")
    ap.add_argument("--self-test", action="store_true",
                    help="Run verification tests")
    ap.add_argument("--render-demo", metavar="OUT_DIR",
                    help="Render demo files to directory")
    args = ap.parse_args()

    if args.self_test:
        result = run_self_test()
        print(json.dumps(result, indent=2, default=str))
        sys.exit(0 if result["all_pass"] else 1)
    elif args.render_demo:
        result = render_demo(args.render_demo)
        print(json.dumps(result, indent=2))
        sys.exit(0)
    else:
        ap.print_help()
        sys.exit(0)


if __name__ == "__main__":
    main()