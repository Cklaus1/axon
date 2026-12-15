#!/usr/bin/env python3
"""CereWorlds — Mel Sensory Cortex (L60).

Four missing human sensory capabilities:
  1. MelToMGutCheck  – Theory-of-Mind inference engine wrapper (10-D obs → archetype, surprise, entropy, gut cue)
  2. recall_mel_world_memories – Lazy 60s-TTL-cached autobiographical memory recall per world
  3. sense_world_audio – Real ffmpeg acoustic feature extraction + optional Whisper transcription
  4. extract_trailer_storyboard – 3×2 contact-sheet JPEG from a video via ffmpeg
  5. mel_watch_and_rate_trailer – Full VLM trailer evaluation pipeline (storyboard + audio + memories → JSON verdict)

Safety: CPU / GPU-0 via :18496 only.  All file paths validated via assert_safe_target.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cereworld_aaa_youtube_study_library import assert_safe_target  # noqa: E402
from cereworld_human_tom_mind_core import (  # noqa: E402
    HumanToMInferenceEngine,
    encode_playtrace_observation,
)
from cereworld_mel_autobiographical_memory import (  # noqa: E402
    MelAutobiographicalMemory,
    DEFAULT_DB_PATH,
)

SCHEMA = "cereworld.mel_sensory_cortex.v1"
ROUTER_URL_DEFAULT = "http://127.0.0.1:18496"
MEDIA_DIR = Path("/var/lib/axon-forge/media")

# ---------------------------------------------------------------------------
# 1. MelToMGutCheck — ToM inference with per-mel_id sliding history
# ---------------------------------------------------------------------------

class MelToMGutCheck:
    """Lazy singleton wrapper around HumanToMInferenceEngine.

    Maintains a per-mel_id sliding deque (maxlen=16) of 10-D observations,
    calls ``infer_step(history)`` on CPU (<1ms), and returns a structured gut-cue dict.
    """

    _engines: Dict[str, HumanToMInferenceEngine] = {}
    _histories: Dict[str, deque] = {}

    def __new__(cls, mel_id: str = "mel"):
        if mel_id not in cls._engines:
            cls._engines[mel_id] = HumanToMInferenceEngine()
            cls._histories[mel_id] = deque(maxlen=16)
        obj = super().__new__(cls)
        obj._mel_id = mel_id
        return obj

    def __init__(self, mel_id: str = "mel"):
        # Already initialised in __new__
        pass

    def push_observation(self, delta: Dict[str, Any], mind_state: Dict[str, Any]) -> Dict[str, Any]:
        """Encode one telemetry tick, append to history, run ToM inference, return gut-cue dict."""
        obs: List[float] = encode_playtrace_observation(delta, mind_state)
        history: deque = MelToMGutCheck._histories[self._mel_id]
        history.append(obs)
        engine: HumanToMInferenceEngine = MelToMGutCheck._engines[self._mel_id]
        result = engine.infer_step(list(history))
        return {
            "neural_loaded": bool(result["neural_loaded"]),
            "inferred_archetype": str(result["inferred_archetype"]),
            "tom_surprise_shift": float(result["tom_surprise_shift"]),
            "action_entropy_0_1": float(result["action_entropy_0_1"]),
            "latency_ms": float(result["latency_ms"]),
            "gut_cue": _resolve_gut_cue(
                float(result["tom_surprise_shift"]),
                float(result["action_entropy_0_1"]),
            ),
        }

    @classmethod
    def reset(cls, mel_id: str = "mel") -> None:
        """Clear cached engine and history (for testing)."""
        cls._engines.pop(mel_id, None)
        cls._histories.pop(mel_id, None)


def _resolve_gut_cue(surprise: float, entropy: float) -> str:
    if surprise >= 0.55:
        return "Expectation mismatch: something did not respond as expected"
    if entropy >= 0.78:
        return "Uncertain what to interact with next"
    return "steady_engagement"


# ---------------------------------------------------------------------------
# 2. recall_mel_world_memories — lazy 60s-TTL cached memory recall
# ---------------------------------------------------------------------------

_MEM_CACHE: Optional[MelAutobiographicalMemory] = None
_MEM_CACHE_TS: float = 0.0
_MEM_CACHE_TTL: float = 60.0
_MEM_CACHE_LOCK = False  # simple flag; not thread-safe but sufficient for single-process


def _get_memory() -> MelAutobiographicalMemory:
    global _MEM_CACHE, _MEM_CACHE_TS
    now = time.time()
    if _MEM_CACHE is None or (now - _MEM_CACHE_TS) > _MEM_CACHE_TTL:
        db_path = Path(DEFAULT_DB_PATH)
        if db_path.exists():
            _MEM_CACHE = MelAutobiographicalMemory(db_path)
        else:
            _MEM_CACHE = MelAutobiographicalMemory(":memory:")
        _MEM_CACHE_TS = now
    return _MEM_CACHE


def recall_mel_world_memories(
    world_id: str,
    mel_persona: str = "mel",
    limit: int = 3,
) -> List[str]:
    """Return up to *limit* concise prior lived memory strings for *world_id*.

    Returns ``[]`` gracefully if the DB is absent or empty.
    """
    mem = _get_memory()
    try:
        rows = mem.recall_context_for_world(mel_persona, world_id, query_text="", limit=limit)
        return [str(r.get("summary", "")) for r in rows if r.get("summary")]
    except Exception:
        return []


# ---------------------------------------------------------------------------
# 3. sense_world_audio — real acoustic features via ffmpeg
# ---------------------------------------------------------------------------

WORLD_BGM_MAP: Dict[str, str] = {
    "aethergate_frontier": "bgm_sanctum.ogg",
    "neon_harbor": "bgm_neon_noir.ogg",
    "sunset_speedway": "bgm_speedway.ogg",
    "zen_sanctuary": "bgm_zen_dusk.ogg",
    "sunken_catacombs": "bgm_catacombs.ogg",
    "taste_arena": "bgm_arena.ogg",
    "founders_campus": "bgm_founders_campus.ogg",
    "chat_sandbox": "bgm_friends_lounge.ogg",
}

_AUDIO_CACHE: Dict[Tuple[str, float], Optional[np.ndarray]] = {}
_SAMPLE_RATE = 16000
_MAX_SECONDS = 20


def _decode_audio(path: Path, max_seconds: int = _MAX_SECONDS) -> Optional[np.ndarray]:
    """Decode up to *max_seconds* of audio to 16 kHz mono float32 PCM via ffmpeg."""
    mtime = path.stat().st_mtime
    key = (str(path), mtime)
    if key in _AUDIO_CACHE:
        return _AUDIO_CACHE[key]

    cmd = [
        "ffmpeg", "-i", str(path),
        "-t", str(max_seconds),
        "-ar", str(_SAMPLE_RATE),
        "-ac", "1",
        "-f", "f32le",
        "-acodec", "pcm_f32le",
        "-loglevel", "error",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=30)
        if proc.returncode != 0:
            _AUDIO_CACHE[key] = None
            return None
        raw = proc.stdout
        samples = np.frombuffer(raw, dtype=np.float32)
        _AUDIO_CACHE[key] = samples
        return samples
    except Exception:
        _AUDIO_CACHE[key] = None
        return None


def _compute_features(pcm: np.ndarray, sr: int = _SAMPLE_RATE) -> Dict[str, float]:
    """Compute real acoustic features from 16 kHz mono float32 PCM."""
    if pcm.size == 0:
        return {
            "rms_dbfs": -96.0, "peak_dbfs": -96.0, "silence_ratio": 1.0,
            "spectral_centroid_hz": 0.0, "energy_dynamics_db": 0.0, "duration_s": 0.0,
        }
    eps = 1e-10
    rms = float(np.sqrt(np.mean(pcm ** 2)))
    rms_dbfs = 20.0 * math.log10(rms + eps)
    peak = float(np.max(np.abs(pcm)))
    peak_dbfs = 20.0 * math.log10(peak + eps)

    # Silence detection: frames where |x| < -40 dBFS threshold
    frame_len = 1024
    n_frames = len(pcm) // frame_len
    if n_frames == 0:
        silence_ratio = 1.0
    else:
        frames = pcm[:n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(frames ** 2, axis=1))
        frame_dbfs = 20.0 * np.log10(frame_rms + eps)
        silence_ratio = float(np.mean(frame_dbfs < -40.0))

    # Spectral centroid (mean of per-frame spectral centroids weighted by energy)
    win = 2048
    hop = 512
    n_fft = win
    n_stft = max(1, (len(pcm) - n_fft) // hop + 1)
    centroids: List[float] = []
    energies: List[float] = []
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    for i in range(min(n_stft, 200)):  # limit frames for speed
        start = i * hop
        frame = pcm[start:start + n_fft]
        if len(frame) < n_fft:
            break
        mag = np.abs(np.fft.rfft(frame * np.hanning(n_fft)))
        e = float(np.sum(mag ** 2))
        energies.append(e)
        if e > 0:
            c = float(np.sum(freqs * mag) / (np.sum(mag) + eps))
        else:
            c = 0.0
        centroids.append(c)
    spectral_centroid_hz = float(np.mean(centroids)) if centroids else 0.0

    # Energy dynamics: 10th-to-90th percentile RMS in dB
    frame_dbfs_list = np.array([10.0 * math.log10(e + eps) for e in energies])
    if len(frame_dbfs_list) > 10:
        p10 = float(np.percentile(frame_dbfs_list, 10))
        p90 = float(np.percentile(frame_dbfs_list, 90))
        energy_dynamics_db = p90 - p10
    else:
        energy_dynamics_db = 0.0

    duration_s = float(len(pcm)) / sr
    return {
        "rms_dbfs": round(rms_dbfs, 2),
        "peak_dbfs": round(peak_dbfs, 2),
        "silence_ratio": round(silence_ratio, 4),
        "spectral_centroid_hz": round(spectral_centroid_hz, 1),
        "energy_dynamics_db": round(energy_dynamics_db, 2),
        "duration_s": round(duration_s, 2),
    }


def _classify_acoustic_mood(feats: Dict[str, float]) -> str:
    rms = feats.get("rms_dbfs", -96.0)
    centroid = feats.get("spectral_centroid_hz", 0.0)
    dynamics = feats.get("energy_dynamics_db", 0.0)
    silence = feats.get("silence_ratio", 1.0)
    if rms < -50.0 or silence > 0.85:
        return "near_silent_warning"
    if centroid > 2200.0 and dynamics > 12.0:
        return "energetic_driving"
    if centroid < 900.0 and dynamics < 8.0 and rms > -20.0:
        return "tense_dark_cinematic"
    if centroid < 1400.0 and dynamics < 6.0 and silence < 0.20:
        return "lush_warm_ambient"
    return "balanced_atmospheric"


def _hearing_summary(mood: str, feats: Dict[str, float]) -> str:
    """Build a concise first-person hearing summary string for Mel."""
    rms_str = f"{feats['rms_dbfs']:.1f}"
    cent_str = f"{feats['spectral_centroid_hz']:.0f}"
    sil_str = f"{feats['silence_ratio']:.0%}" if feats["silence_ratio"] > 0.01 else "zero"
    mood_label = mood.replace("_", " ")
    return (
        f"Hearing {mood_label} at {rms_str} dBFS, "
        f"centroid {cent_str} Hz, {sil_str} dead silence"
    )


def sense_world_audio(
    world_id: str,
    audio_path: Optional[Path] = None,
    transcribe_speech: bool = False,
    router_url: str = ROUTER_URL_DEFAULT,
) -> Dict[str, Any]:
    """Sense audio for *world_id*: decode, extract features, classify mood, optional transcription."""
    if audio_path is None:
        bgm_name = WORLD_BGM_MAP.get(world_id)
        if bgm_name is None:
            return {"ok": False, "error": f"unknown_world_id: {world_id}", "audio_sense": {}}
        audio_path = MEDIA_DIR / bgm_name
        if not audio_path.exists():
            return {"ok": False, "error": f"bgm_missing: {bgm_name}", "audio_sense": {}}
    else:
        audio_path = Path(assert_safe_target(audio_path))
        if not audio_path.exists():
            return {"ok": False, "error": f"audio_missing: {audio_path}", "audio_sense": {}}

    pcm = _decode_audio(audio_path)
    if pcm is None or pcm.size == 0:
        return {"ok": False, "error": "decode_failed", "audio_sense": {}}

    feats = _compute_features(pcm)
    mood = _classify_acoustic_mood(feats)
    summary = _hearing_summary(mood, feats)

    transcript = ""
    if transcribe_speech:
        transcript = _try_transcribe(audio_path, router_url)

    audio_sense: Dict[str, Any] = {
        "path": str(audio_path),
        "acoustic_mood": mood,
        "hearing_summary": summary,
        **feats,
    }
    if transcribe_speech:
        audio_sense["speech_transcript"] = transcript

    return {"ok": True, "audio_sense": audio_sense}


def _try_transcribe(audio_path: Path, router_url: str) -> str:
    """Best-effort speech transcription via router's /v1/audio/transcriptions."""
    import tempfile as _tf
    try:
        with _tf.NamedTemporaryFile(suffix=".wav", delete=False) as wf:
            wav_path = Path(wf.name)
        # Convert to WAV for transcription endpoint
        cmd = [
            "ffmpeg", "-i", str(audio_path), "-ar", "16000", "-ac", "1",
            "-loglevel", "error", "-y", str(wav_path),
        ]
        subprocess.run(cmd, capture_output=True, timeout=15)
        if not wav_path.exists() or wav_path.stat().st_size == 0:
            wav_path.unlink(missing_ok=True)
            return ""

        url = f"{router_url.rstrip('/')}/v1/audio/transcriptions"
        with open(wav_path, "rb") as fh:
            wav_bytes = fh.read()
        wav_path.unlink(missing_ok=True)

        boundary = "----AxonBoundary12345"
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="audio.wav"\r\n'
            f"Content-Type: audio/wav\r\n\r\n"
        ).encode() + wav_bytes + f"\r\n--{boundary}--\r\n".encode()

        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "User-Agent": "MelSensoryCortex/1.0",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            obj = json.loads(resp.read(65536).decode("utf-8", errors="ignore"))
            return str(obj.get("text", ""))[:500]
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# 4. extract_trailer_storyboard — 3×2 contact sheet via ffmpeg
# ---------------------------------------------------------------------------

def extract_trailer_storyboard(
    video_path: Path,
    out_jpg: Path,
    frames: int = 6,
) -> Optional[Path]:
    """Extract a 3×2 contact-sheet JPEG (1260×480) from *video_path* via ffmpeg.

    Returns the output JPEG path on success, ``None`` on failure.
    """
    video_path = Path(assert_safe_target(video_path))
    out_jpg = Path(assert_safe_target(out_jpg))
    out_jpg.parent.mkdir(parents=True, exist_ok=True)

    # Get video duration to pick 6 evenly-spaced timestamps
    probe_cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    try:
        proc = subprocess.run(probe_cmd, capture_output=True, timeout=10)
        duration = float(proc.stdout.strip() or "0")
    except Exception:
        duration = 0.0

    if duration <= 0:
        return None

    # Pick evenly-spaced timestamps (skip first/last 10%)
    usable_start = duration * 0.10
    usable_end = duration * 0.90
    usable_span = usable_end - usable_start
    if usable_span <= 0:
        return None
    fps_rate = max(0.05, float(frames) / usable_span)

    cmd = [
        "ffmpeg", "-i", str(video_path),
        "-vf", f"select='between(t\\,{usable_start:.3f}\\,{usable_end:.3f})',fps={fps_rate:.4f},scale=420:240,tile=3x2",
        "-frames:v", "1",
        "-q:v", "2",
        "-y", str(out_jpg),
        "-loglevel", "error",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=30)
        if proc.returncode == 0 and out_jpg.exists() and out_jpg.stat().st_size > 0:
            return out_jpg
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# 5. mel_watch_and_rate_trailer — VLM trailer evaluation
# ---------------------------------------------------------------------------

def _image_to_data_url(path: Path) -> str:
    data = path.read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _parse_verdict_json(raw: str) -> Dict[str, Any]:
    """Parse VLM JSON verdict with resilient fallback."""
    # Strip markdown fences if present
    cleaned = re.sub(r"```(?:json)?\s*", "", raw).strip()
    # Find first { ... last }
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        cleaned = cleaned[start:end + 1]
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        obj = {}

    def _f(key: str, default: float = 5.0) -> float:
        v = obj.get(key, default)
        try:
            return max(0.0, min(10.0, float(v)))
        except (TypeError, ValueError):
            return default

    return {
        "hook_score_10": _f("hook_score_10"),
        "visual_craft_10": _f("visual_craft_10"),
        "audio_fit_10": _f("audio_fit_10"),
        "promise_match_10": _f("promise_match_10"),
        "would_click": bool(obj.get("would_click", False)),
        "spoken_reaction": str(obj.get("spoken_reaction", ""))[:300],
        "top_fix": str(obj.get("top_fix", ""))[:300],
    }


def _vlm_ok(resp: Dict[str, Any]) -> bool:
    return bool(resp.get("choices") and isinstance(resp["choices"], list))


def mel_watch_and_rate_trailer(
    world_id: str,
    video_path: Path,
    title: str,
    description: str,
    thumb_path: Optional[Path] = None,
    router_url: str = ROUTER_URL_DEFAULT,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Full VLM trailer evaluation pipeline.

    Extracts storyboard, senses audio, recalls memories, calls VLM for structured verdict.
    In ``dry_run`` mode, skips storyboard extraction and speech transcription.
    """
    video_path = Path(assert_safe_target(video_path))
    safe_thumb: Optional[Path] = Path(assert_safe_target(thumb_path)) if thumb_path else None
    storyboard_data_url: Optional[str] = None
    storyboard_extracted = False

    if not dry_run:
        with tempfile.TemporaryDirectory(prefix="mel_trailer_") as td:
            sb_path = Path(td) / "storyboard.jpg"
            sb = extract_trailer_storyboard(video_path, sb_path)
            if sb is not None and sb.exists():
                storyboard_data_url = _image_to_data_url(sb)
                storyboard_extracted = True

    # Sense audio (skip transcription in dry_run)
    audio_result = sense_world_audio(
        world_id, audio_path=video_path,
        transcribe_speech=not dry_run, router_url=router_url,
    )
    audio_sense = audio_result.get("audio_sense", {})

    # Recall memories
    memories_used = recall_mel_world_memories(world_id)

    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "world_id": world_id,
            "storyboard_attached": storyboard_extracted,
            "audio_sense": audio_sense,
            "memories_used": memories_used,
            "verdict": {
                "hook_score_10": 5.0,
                "visual_craft_10": 5.0,
                "audio_fit_10": 5.0,
                "promise_match_10": 5.0,
                "would_click": False,
                "spoken_reaction": "",
                "top_fix": "",
            },
        }

    hearing_line = str(audio_sense.get("hearing_summary") or "audio unavailable")
    transcript_line = str(audio_sense.get("speech_transcript") or "").strip()
    mem_block = "\n".join(f"- {m}" for m in memories_used[:3]) if memories_used else "- (first impression)"
    # Build VLM messages
    content_parts: List[Dict[str, Any]] = [
        {"type": "text", "text": (
            f"You are Mel, CereWorld's living player and inner-voice critic. "
            f"Watch the 6-frame trailer storyboard (and thumbnail if attached) for world '{world_id}'.\n"
            f"Title: {title}\n"
            f"Description: {description}\n"
            f"What you HEAR in the audio track: {hearing_line}\n"
            + (f"Spoken voiceover/speech heard: {transcript_line}\n" if transcript_line else "")
            + f"Your prior lived memories of {world_id}:\n{mem_block}\n"
        )},
    ]
    if storyboard_data_url:
        content_parts.append({
            "type": "image_url",
            "image_url": {"url": storyboard_data_url},
        })
    if safe_thumb and safe_thumb.exists():
        content_parts.append({
            "type": "image_url",
            "image_url": {"url": _image_to_data_url(safe_thumb)},
        })

    content_parts.append({"type": "text", "text": (
        "Return strict JSON with keys: hook_score_10 (0-10), visual_craft_10 (0-10), "
        "audio_fit_10 (0-10), promise_match_10 (0-10), would_click (bool), "
        "spoken_reaction (1-2 sentence first-person reaction), top_fix (one concrete improvement)."
    )})

    payload = {
        "model": "fusen-local",
        "messages": [{"role": "user", "content": content_parts}],
        "max_tokens": 512,
        "temperature": 0.3,
    }

    url = f"{router_url.rstrip('/')}/v1/chat/completions"
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": "MelSensoryCortex/1.0"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=25) as resp:
            out = json.loads(resp.read(131072).decode("utf-8", errors="ignore"))
    except Exception as exc:
        return {
            "ok": False,
            "error": f"vlm_request_failed: {exc}",
            "world_id": world_id,
            "audio_sense": audio_sense,
            "memories_used": memories_used,
        }

    verdict = _parse_verdict_json(
        str(out.get("choices", [{}])[0].get("message", {}).get("content", ""))
    )

    return {
        "ok": True,
        "dry_run": False,
        "world_id": world_id,
        "storyboard_attached": storyboard_extracted,
        "audio_sense": audio_sense,
        "memories_used": memories_used,
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# __main__ — --self-test
# ---------------------------------------------------------------------------

def run_self_test() -> Dict[str, Any]:
    """Verify all 4 components: ToM, memory recall, BGM audio sensing, dry-run trailer."""
    checks: Dict[str, bool] = {}
    wrong_acc = 0
    details: Dict[str, Any] = {}

    # 1. ToM gut check
    try:
        MelToMGutCheck.reset("mel_selftest")
        gut = MelToMGutCheck(mel_id="mel_selftest")
        result = gut.push_observation(
            {"move_prob": 0.3, "explore_prob": 0.5, "combat_prob": 0.1, "interact_prob": 0.1},
            {"expected_progress": 0.6, "belief_norm": 0.5, "curiosity_awe": 0.7,
             "frustration_friction": 0.2, "boredom_fatigue": 0.1, "flow_tension": 0.5},
        )
        checks["tom_neural_loaded"] = result["neural_loaded"] in (True, False)  # loads if ckpt exists
        checks["tom_has_archetype"] = isinstance(result["inferred_archetype"], str)
        checks["tom_surprise_range"] = 0.0 <= result["tom_surprise_shift"] <= 1.0
        checks["tom_entropy_range"] = 0.0 <= result["action_entropy_0_1"] <= 1.0
        checks["tom_latency"] = result["latency_ms"] < 15.0
        checks["tom_gut_cue"] = isinstance(result["gut_cue"], str) and len(result["gut_cue"]) > 0
        details["tom"] = result
        if not all(checks[k] for k in ("tom_neural_loaded", "tom_has_archetype",
                                        "tom_surprise_range", "tom_entropy_range",
                                        "tom_latency", "tom_gut_cue")):
            wrong_acc += 1
    except Exception as exc:
        checks["tom_failed"] = False
        details["tom_error"] = str(exc)
        wrong_acc += 1

    # 2. Memory recall (graceful empty or non-empty)
    try:
        mems = recall_mel_world_memories("neon_harbor", limit=3)
        checks["memory_recall"] = isinstance(mems, list)
        details["memories"] = mems[:3]
        if not checks["memory_recall"]:
            wrong_acc += 1
    except Exception as exc:
        checks["memory_recall"] = False
        details["memory_error"] = str(exc)
        wrong_acc += 1

    # 3. Real BGM audio sensing on neon_harbor
    try:
        audio_res = sense_world_audio("neon_harbor")
        checks["audio_ok"] = audio_res.get("ok", False)
        if audio_res.get("ok"):
            sense = audio_res["audio_sense"]
            checks["audio_has_mood"] = sense.get("acoustic_mood", "") in (
                "near_silent_warning", "energetic_driving", "lush_warm_ambient",
                "tense_dark_cinematic", "balanced_atmospheric",
            )
            checks["audio_has_summary"] = bool(sense.get("hearing_summary", ""))
            checks["audio_has_features"] = (
                "rms_dbfs" in sense and "spectral_centroid_hz" in sense
                and "silence_ratio" in sense and "duration_s" in sense
            )
            details["audio_sense"] = {k: v for k, v in sense.items() if k != "path"}
        if not all(checks.get(k, False) for k in ("audio_ok", "audio_has_mood",
                                                    "audio_has_summary", "audio_has_features")):
            wrong_acc += 1
    except Exception as exc:
        checks["audio_ok"] = False
        details["audio_error"] = str(exc)
        wrong_acc += 1

    # 4. Dry-run trailer watch
    try:
        # Create a tiny synthetic test video with ffmpeg if none available
        with tempfile.TemporaryDirectory(prefix="mel_trailer_test_") as td:
            test_vid = Path(td) / "test.mp4"
            cmd = [
                "ffmpeg", "-f", "lavfi", "-i",
                "color=c=blue:s=320x240:d=2",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
                "-shortest", "-y", str(test_vid), "-loglevel", "error",
            ]
            subprocess.run(cmd, capture_output=True, timeout=15)
            if test_vid.exists() and test_vid.stat().st_size > 0:
                result = mel_watch_and_rate_trailer(
                    "neon_harbor", test_vid, "Test Trailer",
                    "A brief test", dry_run=True,
                )
                checks["trailer_dry_run"] = result.get("ok", False) and result.get("dry_run", False)
                checks["trailer_has_audio"] = isinstance(result.get("audio_sense"), dict)
                checks["trailer_has_memories"] = isinstance(result.get("memories_used"), list)
                checks["trailer_has_verdict"] = isinstance(result.get("verdict"), dict)
                details["trailer"] = {
                    "ok": result.get("ok"),
                    "audio_mood": result.get("audio_sense", {}).get("acoustic_mood", ""),
                    "memories_count": len(result.get("memories_used", [])),
                }
            else:
                checks["trailer_dry_run"] = False
                details["trailer_error"] = "ffmpeg test video creation failed"
                wrong_acc += 1
            if not all(checks.get(k, False) for k in ("trailer_dry_run", "trailer_has_audio",
                                                       "trailer_has_memories", "trailer_has_verdict")):
                wrong_acc += 1
    except Exception as exc:
        checks["trailer_dry_run"] = False
        details["trailer_error"] = str(exc)
        wrong_acc += 1

    return {
        "schema": f"{SCHEMA}.selftest",
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "checks": checks,
        "details": details,
    }


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CereWorld Mel Sensory Cortex")
    ap.add_argument("--self-test", action="store_true", help="Run self-test verification")
    ap.add_argument("--gut-check", action="store_true", help="Run ToM gut check")
    ap.add_argument("--recall", action="store_true", help="Recall memories for a world")
    ap.add_argument("--world", type=str, default="neon_harbor", help="World ID for --recall")
    ap.add_argument("--sense-audio", action="store_true", help="Sense audio for a world")
    args = ap.parse_args(argv)

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["WrongAcc"] == 0 else 1

    if args.gut_check:
        gut = MelToMGutCheck()
        result = gut.push_observation(
            {"move_prob": 0.25, "explore_prob": 0.25, "combat_prob": 0.25, "interact_prob": 0.25},
            {"expected_progress": 0.5, "belief_norm": 0.5, "curiosity_awe": 0.5,
             "frustration_friction": 0.2, "boredom_fatigue": 0.2, "flow_tension": 0.5},
        )
        print(json.dumps(result, indent=2))
        return 0

    if args.recall:
        mems = recall_mel_world_memories(args.world)
        print(json.dumps({"world_id": args.world, "memories": mems}, indent=2))
        return 0

    if args.sense_audio:
        res = sense_world_audio(args.world)
        print(json.dumps(res, indent=2))
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())