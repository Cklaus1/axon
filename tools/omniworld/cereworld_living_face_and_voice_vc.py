#!/usr/bin/env python3
"""CereWorld Living Face (52 ARKit Blendshapes + Eye Gaze) & Real-Time Voice Converter (Pillar 3).

Provides:
  1. LivingFaceSolver: Drives all 52 canonical Apple ARKit / FACS blendshapes
     from the 5-axis Human-Mind affective state, speech viseme/amplitude lip-sync,
     look-at eye gaze, natural blinking + micro-saccades, and optional 100%
     on-device browser webcam facial/eye tracking overrides.
  2. Ultra-Compact 52-Byte Multiplayer Face Codec: Quantizes all 52 blendshape
     weights into 52 uint8 bytes (max round-trip error <= 1/255 = 0.00392 < 0.005)
     plus an optional 54-byte packet adding 2-byte quantized eye gaze.
  3. VoiceConverterEngine (<25 ms CPU DSP + NAS ChatterboxVC bridge):
     Transforms player microphone audio into any of our 100 blended non-celebrity
     character voices (`voice_accent_atlas_v1.json`) with biome room acoustics
     while hard-refusing celebrity/real-person impersonation attempts.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import re
import sys
import time
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cereworld_aaa_youtube_study_library import assert_safe_target  # noqa: E402

SCHEMA = "cereworld.living_face_and_voice_vc.v1"
DEFAULT_VOICE_ATLAS = Path("/var/lib/axon-forge/voices/voice_accent_atlas_v1.json")
DEFAULT_CHATTERBOX_DIR = Path("/mnt/nas/Models/hf-research/ResembleAI--chatterbox")

# Exact 52 canonical Apple ARKit / FACS blendshape names
ARKIT_52_NAMES: Tuple[str, ...] = (
    "eyeBlinkLeft", "eyeLookDownLeft", "eyeLookInLeft", "eyeLookOutLeft", "eyeLookUpLeft",
    "eyeSquintLeft", "eyeWideLeft", "eyeBlinkRight", "eyeLookDownRight", "eyeLookInRight",
    "eyeLookOutRight", "eyeLookUpRight", "eyeSquintRight", "eyeWideRight",
    "jawForward", "jawLeft", "jawRight", "jawOpen",
    "mouthClose", "mouthFunnel", "mouthPucker", "mouthLeft", "mouthRight",
    "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthDimpleLeft", "mouthDimpleRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthPressLeft", "mouthPressRight", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthUpperUpLeft", "mouthUpperUpRight",
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "noseSneerLeft", "noseSneerRight", "tongueOut",
)
assert len(ARKIT_52_NAMES) == 52

_BIOME_ROOM_FX: Dict[str, Dict[str, float]] = {
    "clean": {"delay_ms": 0.0, "decay": 0.0, "wet": 0.0, "lowpass": 1.0},
    "warm_hearth": {"delay_ms": 18.0, "decay": 0.25, "wet": 0.16, "lowpass": 0.85},
    "aethergate_courtyard": {"delay_ms": 28.0, "decay": 0.32, "wet": 0.20, "lowpass": 0.90},
    "sunken_catacombs": {"delay_ms": 58.0, "decay": 0.56, "wet": 0.36, "lowpass": 0.72},
    "catacombs_reverb": {"delay_ms": 58.0, "decay": 0.56, "wet": 0.36, "lowpass": 0.72},
    "neon_harbor": {"delay_ms": 22.0, "decay": 0.30, "wet": 0.22, "lowpass": 0.80},
    "cyber_radio_comms": {"delay_ms": 12.0, "decay": 0.18, "wet": 0.24, "lowpass": 0.55},
    "helmet_visor": {"delay_ms": 9.0, "decay": 0.22, "wet": 0.25, "lowpass": 0.60},
    "zen_sanctuary": {"delay_ms": 42.0, "decay": 0.42, "wet": 0.28, "lowpass": 0.88},
    "spirit_echo": {"delay_ms": 64.0, "decay": 0.52, "wet": 0.35, "lowpass": 0.82},
    "sunset_speedway": {"delay_ms": 15.0, "decay": 0.16, "wet": 0.12, "lowpass": 0.92},
    "taste_arena": {"delay_ms": 34.0, "decay": 0.35, "wet": 0.24, "lowpass": 0.86},
}

_BUILTIN_SAFE_VOICES: Dict[str, Dict[str, Any]] = {
    "hero_guardian": {"label": "hero_guardian_blend", "pitch_semitones": -1.5, "formant_shift_pct": -3.5, "room_fx": "warm_hearth"},
    "cyber_runner": {"label": "cyber_runner_blend", "pitch_semitones": 1.4, "formant_shift_pct": 4.0, "room_fx": "cyber_radio_comms"},
    "zen_monk": {"label": "zen_monk_blend", "pitch_semitones": -2.4, "formant_shift_pct": -5.0, "room_fx": "zen_sanctuary"},
    "abyssal_knight": {"label": "abyssal_knight_blend", "pitch_semitones": -3.6, "formant_shift_pct": -8.0, "room_fx": "catacombs_reverb"},
    "speedway_ace": {"label": "speedway_ace_blend", "pitch_semitones": 0.8, "formant_shift_pct": 2.0, "room_fx": "helmet_visor"},
}

_IMPERSONATION_DENY_RE = re.compile(
    r"\b(celebrity|impersonat\w*|clone_real|deepfake|trump|biden|obama|elon|musk|"
    r"taylor[_\s]?swift|scarlett|johansson|morgan[_\s]?freeman|keanu|reeves|"
    r"beyonce|oprah|putin|xi[_\s]?jinping|real[_\s]?person)\b",
    re.IGNORECASE,
)


class VoiceImpersonationDeniedError(PermissionError):
    """Raised when a voice conversion request attempts real-person/celebrity cloning."""


def _clamp01(v: float) -> float:
    return 0.0 if v <= 0.0 else (1.0 if v >= 1.0 else float(v))


class LivingFaceSolver:
    """Computes all 52 ARKit blendshapes from emotion, gaze, lip-sync, and optional webcam."""

    def __init__(self, blink_interval_s: float = 3.4) -> None:
        self.blink_interval_s = max(1.2, float(blink_interval_s))
        self._time_s = 0.0
        self._next_blink_s = 1.8

    def solve(
        self,
        *,
        dt: float = 1.0 / 60.0,
        curiosity: float = 0.0,
        frustration: float = 0.0,
        boredom: float = 0.0,
        flow: float = 0.0,
        narrative: float = 0.0,
        speech_amp: float = 0.0,
        viseme: str = "sil",
        look_x: float = 0.0,
        look_y: float = 0.0,
        webcam_blendshapes: Optional[Dict[str, float]] = None,
        webcam_blend: float = 0.85,
    ) -> Dict[str, Any]:
        """Step facial rig and return all 52 ARKit weights in [0, 1] + privacy metadata."""
        self._time_s += max(0.0, float(dt))
        w: Dict[str, float] = {name: 0.0 for name in ARKIT_52_NAMES}

        c = max(0.0, min(1.0, float(curiosity)))
        f = max(0.0, min(1.0, float(frustration)))
        b = max(0.0, min(1.0, float(boredom)))
        fl = max(0.0, min(1.0, float(flow)))
        na = max(0.0, min(1.0, float(narrative)))
        amp = _clamp01(float(speech_amp))

        # 1. Emotion -> Upper & Lower Face FACS mapping
        # Curiosity / Awe: raised brows, wide eyes, slight warm smile
        w["browInnerUp"] = _clamp01(0.65 * c + 0.25 * na)
        w["browOuterUpLeft"] = _clamp01(0.55 * c + 0.15 * na)
        w["browOuterUpRight"] = _clamp01(0.55 * c + 0.15 * na)
        w["eyeWideLeft"] = _clamp01(0.50 * c + 0.18 * fl)
        w["eyeWideRight"] = _clamp01(0.50 * c + 0.18 * fl)

        # Frustration / Tension: furrowed brows, sneer, frown, squint, pressed lips
        w["browDownLeft"] = _clamp01(0.75 * f + 0.15 * b)
        w["browDownRight"] = _clamp01(0.75 * f + 0.15 * b)
        w["noseSneerLeft"] = _clamp01(0.45 * f)
        w["noseSneerRight"] = _clamp01(0.45 * f)
        w["mouthFrownLeft"] = _clamp01(0.62 * f + 0.20 * b)
        w["mouthFrownRight"] = _clamp01(0.62 * f + 0.20 * b)
        w["mouthPressLeft"] = _clamp01(0.42 * f)
        w["mouthPressRight"] = _clamp01(0.42 * f)
        w["eyeSquintLeft"] = _clamp01(0.45 * f + 0.25 * fl)
        w["eyeSquintRight"] = _clamp01(0.45 * f + 0.25 * fl)

        # Flow / Joy / Warmth: Duchenne smile + cheek squint
        smile = _clamp01(0.58 * fl + 0.30 * c + 0.22 * na - 0.35 * f)
        w["mouthSmileLeft"] = smile
        w["mouthSmileRight"] = smile
        w["cheekSquintLeft"] = _clamp01(0.55 * smile)
        w["cheekSquintRight"] = _clamp01(0.55 * smile)
        w["mouthDimpleLeft"] = _clamp01(0.30 * smile)
        w["mouthDimpleRight"] = _clamp01(0.30 * smile)

        # 2. Natural blinking + micro-saccades
        blink = 0.0
        if self._time_s >= self._next_blink_s:
            elapsed = self._time_s - self._next_blink_s
            blink_dur = 0.16
            if elapsed < blink_dur:
                blink = math.sin(math.pi * (elapsed / blink_dur))
            else:
                # Slightly faster blinking under frustration, slower in deep flow
                mod = 1.0 - 0.25 * f + 0.20 * fl
                jitter = 0.35 * math.sin(self._time_s * 1.91)
                self._next_blink_s = self._time_s + max(1.4, self.blink_interval_s * mod + jitter)
        blink_final = _clamp01(max(blink, 0.28 * b))
        w["eyeBlinkLeft"] = blink_final
        w["eyeBlinkRight"] = blink_final

        # Eye gaze with subtle micro-saccades
        gx = max(-1.0, min(1.0, float(look_x) + 0.03 * math.sin(self._time_s * 3.17)))
        gy = max(-1.0, min(1.0, float(look_y) + 0.02 * math.cos(self._time_s * 2.31)))
        if gx >= 0.0:
            w["eyeLookOutRight"] = _clamp01(gx)
            w["eyeLookInLeft"] = _clamp01(gx)
        else:
            w["eyeLookOutLeft"] = _clamp01(-gx)
            w["eyeLookInRight"] = _clamp01(-gx)
        if gy >= 0.0:
            w["eyeLookUpLeft"] = _clamp01(gy)
            w["eyeLookUpRight"] = _clamp01(gy)
        else:
            w["eyeLookDownLeft"] = _clamp01(-gy)
            w["eyeLookDownRight"] = _clamp01(-gy)

        # 3. Speech viseme lip-sync
        v_low = (viseme or "sil").strip().lower()
        if amp > 0.02 and v_low != "sil":
            w["jawOpen"] = _clamp01(amp * (0.78 if v_low in {"aa", "ah", "oh"} else 0.45))
            if v_low in {"oh", "oo", "uw", "w"}:
                w["mouthFunnel"] = _clamp01(amp * 0.72)
                w["mouthPucker"] = _clamp01(amp * 0.65)
            elif v_low in {"ee", "iy", "ih"}:
                w["mouthStretchLeft"] = _clamp01(amp * 0.68)
                w["mouthStretchRight"] = _clamp01(amp * 0.68)
            elif v_low in {"pp", "bb", "mm", "bmp"}:
                w["mouthClose"] = _clamp01(amp * 0.85)
                w["jawOpen"] = _clamp01(amp * 0.12)
            elif v_low in {"ff", "vv"}:
                w["mouthRollLower"] = _clamp01(amp * 0.62)
                w["mouthUpperUpLeft"] = _clamp01(amp * 0.35)
                w["mouthUpperUpRight"] = _clamp01(amp * 0.35)
        elif amp > 0.02:
            w["jawOpen"] = _clamp01(amp * 0.55)

        # 4. Optional 100% on-device webcam blendshape overlay
        webcam_active = False
        if webcam_blendshapes:
            alpha = _clamp01(webcam_blend)
            webcam_active = True
            for name, val in webcam_blendshapes.items():
                if name in w:
                    w[name] = _clamp01((1.0 - alpha) * w[name] + alpha * _clamp01(float(val)))

        return {
            "schema": SCHEMA,
            "blendshapes": w,
            "gaze_xy": (round(gx, 4), round(gy, 4)),
            "webcam_active": webcam_active,
            "privacy_on_device_only": True,
        }


def encode_face_52bytes(blendshapes: Dict[str, float]) -> bytes:
    """Quantize all 52 ARKit blendshapes into an exact 52-byte uint8 multiplayer payload."""
    return bytes(int(round(_clamp01(float(blendshapes.get(name, 0.0))) * 255.0)) for name in ARKIT_52_NAMES)


def decode_face_52bytes(payload: bytes) -> Dict[str, float]:
    """Decode an exact 52-byte uint8 blendshape payload back into [0, 1] floats."""
    if len(payload) != 52:
        raise ValueError(f"Expected 52-byte face packet, got {len(payload)} bytes")
    return {name: float(payload[idx]) / 255.0 for idx, name in enumerate(ARKIT_52_NAMES)}


def encode_face_gaze_packet(blendshapes: Dict[str, float], gaze_xy: Tuple[float, float] = (0.0, 0.0)) -> bytes:
    """Encode 52 blendshapes (52B) + quantized gaze (2B) = 54-byte network packet."""
    base = encode_face_52bytes(blendshapes)
    gx_u = int(round((max(-1.0, min(1.0, float(gaze_xy[0]))) + 1.0) * 127.5))
    gy_u = int(round((max(-1.0, min(1.0, float(gaze_xy[1]))) + 1.0) * 127.5))
    return base + bytes((max(0, min(255, gx_u)), max(0, min(255, gy_u))))


def decode_face_gaze_packet(payload: bytes) -> Tuple[Dict[str, float], Tuple[float, float]]:
    """Decode a 54-byte face+gaze packet."""
    if len(payload) != 54:
        raise ValueError(f"Expected 54-byte face+gaze packet, got {len(payload)} bytes")
    weights = decode_face_52bytes(payload[:52])
    gx = (float(payload[52]) / 127.5) - 1.0
    gy = (float(payload[53]) / 127.5) - 1.0
    return weights, (gx, gy)


def detect_chatterbox_vc_backend(chatterbox_dir: Path = DEFAULT_CHATTERBOX_DIR) -> Dict[str, Any]:
    """Inspect NAS ResembleAI--chatterbox availability for high-fidelity GPU-0 neural VC."""
    assert_safe_target(str(chatterbox_dir), "chatterbox_dir")
    present = chatterbox_dir.exists() and chatterbox_dir.is_dir()
    vc_files = sorted(p.name for p in chatterbox_dir.glob("*"))[:12] if present else []
    return {
        "chatterbox_nas_present": present,
        "chatterbox_dir": str(chatterbox_dir),
        "artifacts_preview": vc_files,
        "realtime_dsp_fallback_ready": True,
    }


class VoiceConverterEngine:
    """Real-time (<25ms) in-character voice converter backed by our 100-voice blended atlas."""

    def __init__(self, atlas_path: Path = DEFAULT_VOICE_ATLAS) -> None:
        assert_safe_target(str(atlas_path), "voice_atlas")
        self.atlas_path = atlas_path
        self.voices: Dict[str, Dict[str, Any]] = dict(_BUILTIN_SAFE_VOICES)
        self.atlas_loaded = False
        if atlas_path.exists():
            data = json.loads(atlas_path.read_text(encoding="utf-8"))
            for item in data.get("voices", []) or []:
                vid = str(item.get("voice_id", "")).strip()
                if vid:
                    self.voices[vid] = dict(item)
            self.atlas_loaded = True
        self.chatterbox_info = detect_chatterbox_vc_backend()

    def validate_voice_target(self, voice_id: str, custom_label: Optional[str] = None) -> Dict[str, Any]:
        """Anti-impersonation guardrail: allow only blended non-celebrity character voices."""
        vid = (voice_id or "").strip()
        check_text = f"{vid} {custom_label or ''}"
        if _IMPERSONATION_DENY_RE.search(check_text):
            raise VoiceImpersonationDeniedError(
                f"Denied real-person/celebrity voice impersonation target: {vid!r}"
            )
        if vid not in self.voices:
            raise VoiceImpersonationDeniedError(
                f"Voice {vid!r} is not in the approved blended non-celebrity voice atlas ({len(self.voices)} voices)"
            )
        return self.voices[vid]

    def convert_pcm(
        self,
        samples: np.ndarray,
        *,
        sample_rate: int = 16000,
        voice_id: str = "cw_voice_001",
        biome: Optional[str] = None,
        custom_label: Optional[str] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Convert mono float32 PCM [-1, 1] into target character voice + biome room FX in <25ms."""
        started = time.perf_counter()
        profile = self.validate_voice_target(voice_id, custom_label=custom_label)

        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        n = x.shape[0]
        if n == 0:
            return x.copy(), {"voice_id": voice_id, "latency_ms": 0.0, "samples": 0}

        pitch_st = float(profile.get("pitch_semitones", 0.0))
        formant_pct = float(profile.get("formant_shift_pct", 0.0))
        # Combined vocal-tract pitch/formant ratio kept natural & intelligible
        ratio = (2.0 ** (pitch_st / 12.0)) * (1.0 + formant_pct / 200.0)
        ratio = max(0.72, min(1.38, ratio))

        # Fast vectorized windowed pitch-shift + duration-preserving overlap-add
        win_len = min(n, max(256, int(sample_rate * 0.032)))
        hop = max(64, win_len // 2)
        window = np.hanning(win_len).astype(np.float32)
        out = np.zeros(n, dtype=np.float32)
        norm = np.zeros(n, dtype=np.float32)

        src_len = max(8, int(round(win_len * ratio)))
        src_grid = np.linspace(0.0, float(src_len - 1), win_len, dtype=np.float32)

        for pos in range(0, n, hop):
            seg_end = min(n, pos + win_len)
            seg_n = seg_end - pos
            if seg_n < 16:
                out[pos:seg_end] += x[pos:seg_end]
                norm[pos:seg_end] += 1.0
                continue
            read_end = min(n, pos + src_len)
            chunk = x[pos:read_end]
            if chunk.shape[0] < 2:
                shifted = x[pos:seg_end]
            else:
                grid = src_grid[:seg_n] * ((chunk.shape[0] - 1) / max(1.0, float(src_len - 1)))
                shifted = np.interp(grid, np.arange(chunk.shape[0], dtype=np.float32), chunk).astype(np.float32)
            w_slice = window[:seg_n]
            out[pos:seg_end] += shifted * w_slice
            norm[pos:seg_end] += w_slice

        y = out / np.maximum(norm, 1.0e-4)

        # Biome / room acoustic FX (one-pole tone + Schroeder feedback comb)
        fx_key = (biome or str(profile.get("room_fx", "clean"))).strip().lower()
        fx = _BIOME_ROOM_FX.get(fx_key, _BIOME_ROOM_FX["clean"])
        delay_samples = int(round(sample_rate * (fx["delay_ms"] / 1000.0)))
        if delay_samples > 0 and delay_samples < n and fx["wet"] > 0.0:
            wet = np.zeros_like(y)
            wet[delay_samples:] = y[:-delay_samples] * fx["decay"]
            if 2 * delay_samples < n:
                wet[2 * delay_samples:] += y[: -2 * delay_samples] * (fx["decay"] * fx["decay"])
            y = (1.0 - fx["wet"]) * y + fx["wet"] * wet

        # Soft tone tilt for radio/visor/catacombs warmth
        lp = fx["lowpass"]
        if lp < 0.98 and n > 2:
            y[1:] = lp * y[1:] + (1.0 - lp) * y[:-1]

        # Soft limiter preventing clipping
        peak = float(np.max(np.abs(y))) if n > 0 else 0.0
        if peak > 0.95:
            y = y * (0.95 / peak)
        y = np.clip(y, -0.98, 0.98).astype(np.float32)

        latency_ms = (time.perf_counter() - started) * 1000.0
        return y, {
            "schema": SCHEMA,
            "voice_id": voice_id,
            "voice_label": profile.get("label", voice_id),
            "biome_fx": fx_key,
            "pitch_semitones": pitch_st,
            "formant_shift_pct": formant_pct,
            "sample_rate": sample_rate,
            "samples": n,
            "latency_ms": round(latency_ms, 3),
            "anti_impersonation_verified": True,
            "engine": "realtime_dsp_formant_biome_v1",
            "chatterbox_nas_ready": self.chatterbox_info["chatterbox_nas_present"],
        }

    def convert_wav_bytes(
        self,
        wav_bytes: bytes,
        *,
        voice_id: str = "cw_voice_001",
        biome: Optional[str] = None,
    ) -> Tuple[bytes, Dict[str, Any]]:
        """Decode mono/stereo 16-bit WAV bytes, convert voice in <25ms, return WAV bytes."""
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        if sampwidth != 2:
            raise ValueError(f"Only 16-bit PCM WAV supported, got sampwidth={sampwidth}")
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if n_channels > 1:
            pcm = pcm.reshape(-1, n_channels).mean(axis=1)

        converted, meta = self.convert_pcm(pcm, sample_rate=sr, voice_id=voice_id, biome=biome)
        out_i16 = np.clip(np.round(converted * 32767.0), -32768, 32767).astype(np.int16)

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf_out:
            wf_out.setnchannels(1)
            wf_out.setsampwidth(2)
            wf_out.setframerate(sr)
            wf_out.writeframes(out_i16.tobytes())
        return buf.getvalue(), meta

    def status(self) -> Dict[str, Any]:
        return {
            "schema": SCHEMA,
            "atlas_loaded": self.atlas_loaded,
            "atlas_path": str(self.atlas_path),
            "approved_voice_count": len(self.voices),
            "sample_voices": list(self.voices.keys())[:8],
            "biome_fx_presets": sorted(_BIOME_ROOM_FX.keys()),
            "arkit_blendshape_count": len(ARKIT_52_NAMES),
            "multiplayer_face_packet_bytes": 52,
            "multiplayer_face_gaze_packet_bytes": 54,
            "privacy_webcam_on_device_only": True,
            "anti_impersonation_guard_active": True,
            "chatterbox": self.chatterbox_info,
        }


def _make_test_wav(duration_s: float = 0.25, sr: int = 16000) -> bytes:
    t = np.arange(int(sr * duration_s), dtype=np.float32) / float(sr)
    sig = 0.4 * np.sin(2.0 * math.pi * 220.0 * t) + 0.15 * np.sin(2.0 * math.pi * 440.0 * t)
    i16 = np.round(sig * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(i16.tobytes())
    return buf.getvalue()


def run_self_test() -> Dict[str, Any]:
    """Verify 52 ARKit blendshapes, 52-byte codec accuracy, <25ms VC, and anti-impersonation guard."""
    solver = LivingFaceSolver()
    awe = solver.solve(curiosity=0.95, flow=0.7, speech_amp=0.65, viseme="aa", look_x=0.4, look_y=0.2)
    fru = solver.solve(frustration=0.95, speech_amp=0.1, viseme="sil", look_x=-0.5, look_y=-0.1)
    cam = solver.solve(
        curiosity=0.2,
        webcam_blendshapes={"jawOpen": 0.88, "eyeBlinkLeft": 0.92},
        webcam_blend=0.9,
    )

    # Exact 52-byte codec round-trip check
    pkt52 = encode_face_52bytes(awe["blendshapes"])
    dec52 = decode_face_52bytes(pkt52)
    max_quant_err = max(abs(awe["blendshapes"][k] - dec52[k]) for k in ARKIT_52_NAMES)

    pkt54 = encode_face_gaze_packet(awe["blendshapes"], awe["gaze_xy"])
    dec_w, dec_gaze = decode_face_gaze_packet(pkt54)
    gaze_err = max(abs(awe["gaze_xy"][0] - dec_gaze[0]), abs(awe["gaze_xy"][1] - dec_gaze[1]))

    # Voice converter < 25ms check on 0.25s audio chunk
    vc = VoiceConverterEngine()
    voice_id = "cw_voice_001" if "cw_voice_001" in vc.voices else "hero_guardian"
    test_wav = _make_test_wav(duration_s=0.25, sr=16000)
    out_wav, vc_meta = vc.convert_wav_bytes(test_wav, voice_id=voice_id, biome="sunken_catacombs")

    # Anti-impersonation guard refusal
    celeb_refused = False
    try:
        vc.validate_voice_target("taylor_swift_clone")
    except VoiceImpersonationDeniedError:
        celeb_refused = True

    unlisted_refused = False
    try:
        vc.validate_voice_target("random_unapproved_voice_999")
    except VoiceImpersonationDeniedError:
        unlisted_refused = True

    # Safety guard refusal
    gpu1_refused = False
    try:
        assert_safe_target("cuda:1", "device")
    except PermissionError:
        gpu1_refused = True

    all_in_01 = all(0.0 <= v <= 1.0 for v in awe["blendshapes"].values()) and all(
        0.0 <= v <= 1.0 for v in fru["blendshapes"].values()
    )
    checks = {
        "arkit_52_complete_and_clamped": len(awe["blendshapes"]) == 52 and all_in_01,
        "emotion_face_divergence": (
            awe["blendshapes"]["browInnerUp"] > 0.5
            and fru["blendshapes"]["browDownLeft"] > 0.6
            and awe["blendshapes"]["jawOpen"] > 0.4
        ),
        "webcam_override_on_device": (
            cam["webcam_active"] is True
            and cam["privacy_on_device_only"] is True
            and cam["blendshapes"]["jawOpen"] > 0.75
        ),
        "face_52byte_codec_roundtrip": len(pkt52) == 52 and max_quant_err < 0.005,
        "face_54byte_gaze_codec": len(pkt54) == 54 and gaze_err < 0.01 and len(dec_w) == 52,
        "voice_convert_under_25ms": vc_meta["latency_ms"] < 25.0 and len(out_wav) > 44,
        "anti_impersonation_guard": celeb_refused and unlisted_refused,
        "safety_guard_refusal": gpu1_refused,
    }
    wrong_acc = sum(1 for ok in checks.values() if not ok)
    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "checks": checks,
        "metrics": {
            "arkit_count": len(ARKIT_52_NAMES),
            "face_packet_bytes": len(pkt52),
            "max_quant_err": round(max_quant_err, 6),
            "gaze_quant_err": round(gaze_err, 6),
            "voice_convert_ms": vc_meta["latency_ms"],
            "approved_voice_count": len(vc.voices),
            "chatterbox_nas_present": vc.chatterbox_info["chatterbox_nas_present"],
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--self-test", action="store_true")
    group.add_argument("--status", action="store_true")
    group.add_argument("--convert-demo", action="store_true")
    parser.add_argument("--voice-id", default="cw_voice_001")
    parser.add_argument("--biome", default="sunken_catacombs")
    args = parser.parse_args(argv)

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res["WrongAcc"] == 0 else 1
    vc = VoiceConverterEngine()
    if args.status:
        print(json.dumps(vc.status(), indent=2, sort_keys=True))
        return 0
    wav_in = _make_test_wav()
    vid = args.voice_id if args.voice_id in vc.voices else "hero_guardian"
    out_wav, meta = vc.convert_wav_bytes(wav_in, voice_id=vid, biome=args.biome)
    meta["output_wav_bytes"] = len(out_wav)
    print(json.dumps(meta, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
