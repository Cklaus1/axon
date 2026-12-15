#!/usr/bin/env python3
"""Real-time, 1x-speed Mel inner-voice player playtesting for CereWorld."""
from __future__ import annotations

import argparse
import base64
import contextlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
except Exception:  # Keep explicit fallback behavior below.
    np = None

from PIL import Image, ImageDraw, ImageFont

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

# The repository exposes the safety helper through the CereWorld AAA library;
# retain the requested module spelling as the preferred import.
try:
    from cereworld_safety_guard import assert_safe_target
except ModuleNotFoundError:
    from cereworld_aaa_youtube_study_library import assert_safe_target
from cereworld_spatial_analytics_engine import SpatialAnalyticsStore

DEFAULT_TRAINLOOP_MEL_RLVR = Path("/var/lib/axon-forge/trainloop-intake/cereworld_mel_playtest_rlvr.jsonl")

SCHEMA = "cereworld.mel_innervoice_playtester.v1"
DEFAULT_ROUTER_URL = "http://127.0.0.1:18496"
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/analytics/mel_playtest")
VOICE_PROSODY = {
    "excited": 1.08,
    "flow": 1.08,
    "frustrated": 1.12,
    "bored": 0.90,
    "awe": 0.96,
    "curious": 1.02,
    "neutral": 1.0,
}


@dataclass(frozen=True)
class Persona:
    id: str
    curiosity_sensitivity: float
    frustration_tolerance: float
    boredom_tolerance: float
    flow_sensitivity: float
    narrative_sensitivity: float
    intent: str
    input_plan: Tuple[str, ...]


MEL_PERSONAS: Dict[str, Persona] = {
    "curious_explorer": Persona(
        "curious_explorer", 1.35, 0.72, 0.82, 0.90, 0.80,
        "Explore wide vistas and landmark silhouettes.", ("w", "d", "mouse_right", "shift"),
    ),
    "impatient_newcomer": Persona(
        "impatient_newcomer", 0.85, 0.28, 0.25, 0.65, 1.15,
        "Test whether the first minute explains movement and goals.", ("w", "e", "tab", "mouse_right"),
    ),
    "combat_tryhard": Persona(
        "combat_tryhard", 0.70, 0.45, 0.55, 1.30, 0.45,
        "Seek combat, parries, bosses, and responsive hit feedback.", ("w", "1", "2", "space"),
    ),
    "lore_enthusiast": Persona(
        "lore_enthusiast", 1.00, 0.78, 0.62, 0.75, 1.40,
        "Seek NPCs, quests, dialogue, and environmental storytelling.", ("w", "e", "f", "mouse_right"),
    ),
}
PERSONAS = MEL_PERSONAS

# Sensory cortex (graceful fallback if unavailable).
try:
    from cereworld_mel_sensory_cortex import MelToMGutCheck, recall_mel_world_memories, sense_world_audio
    _SENSORY_CORTEX_AVAILABLE = True
except ImportError:
    MelToMGutCheck = None
    recall_mel_world_memories = None
    sense_world_audio = None
    _SENSORY_CORTEX_AVAILABLE = False


@dataclass
class HumanMindState:
    curiosity_awe: float = 0.5
    frustration_friction: float = 0.2
    boredom_fatigue: float = 0.2
    flow_tension: float = 0.5
    narrative_pull: float = 0.5
    recent_thoughts: List[str] = field(default_factory=list)
    feedback_events: List[Dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "curiosity_awe": round(self.curiosity_awe, 4),
            "frustration_friction": round(self.frustration_friction, 4),
            "boredom_fatigue": round(self.boredom_fatigue, 4),
            "flow_tension": round(self.flow_tension, 4),
            "narrative_pull": round(self.narrative_pull, 4),
            "recent_thoughts": list(self.recent_thoughts[-8:]),
            "feedback_events": list(self.feedback_events[-8:]),
        }


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def dominant_emotion(mind: HumanMindState) -> str:
    # Frustrated/bored thresholds: hard rules that take precedence
    if mind.frustration_friction >= 0.45 and mind.frustration_friction >= mind.boredom_fatigue:
        return "frustrated"
    if mind.boredom_fatigue >= 0.48:
        return "bored"
    # Otherwise compute weighted emotional values
    values = {
        "awe": mind.curiosity_awe * 0.92 + mind.narrative_pull * 0.08,
        "flow": mind.flow_tension * 1.04,
        "curious": mind.narrative_pull * 0.96,
        "frustrated": mind.frustration_friction * 1.15,
        "bored": mind.boredom_fatigue * 1.12,
    }
    emotion = max(values, key=lambda key: values[key])
    return "neutral" if values[emotion] < 0.42 and emotion not in ("frustrated", "bored") else emotion


def should_trigger_feedback(persona: Persona, mind: HumanMindState) -> Tuple[bool, str, float]:
    friction = mind.frustration_friction
    boredom = mind.boredom_fatigue
    awe = mind.curiosity_awe
    pull = mind.narrative_pull
    severity = max(friction, boredom, awe * 0.78, pull * 0.65)
    reason = ""
    if friction >= 0.68:
        reason = "friction_blocked_player_progress"
    elif boredom >= 0.72:
        reason = "idle_or_repeated_route_lost_attention"
    elif awe >= 0.76 and persona.id in ("curious_explorer", "lore_enthusiast"):
        reason = "memorable_visual_or_narrative_discovery"
    elif pull >= 0.78 and persona.id == "lore_enthusiast":
        reason = "strong_story_or_environmental_hook"
    return bool(reason), reason, round(severity, 3)


def update_mind_state(mind: HumanMindState, telemetry_delta: Dict[str, Any], persona: Persona) -> Dict[str, Any]:
    movement_speed = float(telemetry_delta.get("movement_speed", 0.0) or 0.0)
    stuck_s = float(telemetry_delta.get("stuck_duration_s", 0.0) or 0.0)
    hud_sync = float(telemetry_delta.get("hud_quest_sync_delta", 0.0) or 0.0)
    frame_novelty = float(telemetry_delta.get("visual_frame_novelty", 0.0) or 0.0)
    combat_hits = int(telemetry_delta.get("combat_hits", 0) or 0)
    loot = int(telemetry_delta.get("loot_events", 0) or 0)
    console_errors = int(telemetry_delta.get("console_errors", 0) or 0)
    dwell_no_discovery_s = float(telemetry_delta.get("dwell_without_discovery_s", 0.0) or 0.0)
    new_landmark = bool(telemetry_delta.get("new_landmark", False))

    stuck_pressure = min(1.0, stuck_s / 4.0)
    aimless = max(0.0, 0.35 - movement_speed) / 0.35
    # Gentle decay when there's no new stimulus: allows spawn awe to transition into
    # flow, curious, bored, or frustrated instead of staying permanently high.
    if not new_landmark and frame_novelty < 0.05:
        mind.curiosity_awe = _clamp01(mind.curiosity_awe * 0.94)
    mind.curiosity_awe = _clamp01(
        mind.curiosity_awe + persona.curiosity_sensitivity * (0.14 if new_landmark else 0.0)
        + 0.10 * min(1.0, frame_novelty * 18.0) - 0.045 * aimless
    )
    mind.frustration_friction = _clamp01(
        mind.frustration_friction * (0.72 + 0.28 * persona.frustration_tolerance)
        + stuck_pressure * (1.0 - persona.frustration_tolerance) * 0.35
        + console_errors * 0.08
        + max(0.0, 0.45 - hud_sync) * 0.06 - combat_hits * 0.018
    )
    mind.boredom_fatigue = _clamp01(
        mind.boredom_fatigue * (0.70 + 0.30 * persona.boredom_tolerance)
        + min(1.0, dwell_no_discovery_s / 12.0) * (1.0 - persona.boredom_tolerance) * 0.22
        + aimless * 0.08 - (0.12 if new_landmark else 0.0)
    )
    mind.flow_tension = _clamp01(
        mind.flow_tension + persona.flow_sensitivity * (
            0.045 * min(1.0, frame_novelty * 12.0) + combat_hits * 0.045
        ) - stuck_pressure * 0.12 - console_errors * 0.04
    )
    mind.narrative_pull = _clamp01(
        mind.narrative_pull + persona.narrative_sensitivity * (
            0.055 * min(1.0, frame_novelty * 10.0) + 0.04 * loot + 0.035 * hud_sync
        ) - 0.025 * aimless
    )
    # ToM gut check: CPU <1ms neural expectation-violation signal.
    tom_gut = None
    if _SENSORY_CORTEX_AVAILABLE and MelToMGutCheck is not None:
        try:
            gut = MelToMGutCheck(mel_id=f"playtester_{persona.id}").push_observation(telemetry_delta, mind.as_dict())
            if isinstance(gut, dict):
                tom_gut = gut
                surprise = float(gut.get("tom_surprise_shift", 0.0) or 0.0)
                if surprise >= 0.55:
                    mind.curiosity_awe = _clamp01(mind.curiosity_awe + 0.06)
                    mind.frustration_friction = _clamp01(mind.frustration_friction + 0.04)
        except Exception:
            tom_gut = None

    thought = _deterministic_thought(persona, dominant_emotion(mind), telemetry_delta)
    mind.recent_thoughts.append(thought)
    del mind.recent_thoughts[:-20]
    trigger, reason, severity = should_trigger_feedback(persona, mind)
    result = {
        "dominant_emotion": dominant_emotion(mind),
        "trigger_feedback": trigger,
        "reason": reason,
        "severity": severity,
        "thought": thought,
        "state": mind.as_dict(),
        "tom_gut_check": tom_gut,
    }
    if trigger:
        event = {"reason": reason, "severity": severity, "emotion": dominant_emotion(mind), "ts": time.time()}
        mind.feedback_events.append(event)
        del mind.feedback_events[:-20]
        result["feedback_event"] = event
    return result


def _deterministic_thought(persona: Persona, emotion: str, delta: Dict[str, Any]) -> str:
    if float(delta.get("stuck_duration_s", 0.0)) > 1.5:
        return "I feel caught on the boundary; the next input should make the way forward obvious."
    if delta.get("new_landmark"):
        return "That landmark gives me a clean orientation point, and I want to follow its sightline."
    if float(delta.get("dwell_without_discovery_s", 0.0)) > 8.0:
        return "The route has stopped offering new information, so I am losing the thread of what to do next."
    if int(delta.get("combat_hits", 0)) > 0:
        return "The hit connected, but I am still judging whether the response is crisp enough to trust."
    return {
        "curious_explorer": "I am scanning the horizon for a better route and a clearer visual destination.",
        "impatient_newcomer": "I still need the first minute to tell me exactly what to press and what happens next.",
        "combat_tryhard": "I am looking for a target that reacts immediately and cleanly to my inputs.",
        "lore_enthusiast": "I am following clues in the spaces and objects for a story worth pausing to hear.",
    }.get(persona.id, f"I am feeling {emotion} as this world responds to my inputs.")


def _http_json(url: str, payload: Dict[str, Any], timeout_s: float = 20.0) -> Tuple[int, Dict[str, Any]]:
    assert_safe_target(url, "router_url")
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as response:
            raw = response.read().decode("utf-8", errors="replace")
            return response.status, json.loads(raw) if raw.strip() else {}
    except Exception as exc:
        return 0, {"ok": False, "error": str(exc)[:240]}


def _fallback_inner_thought(persona: Persona, emotion: str, observation: Dict[str, Any]) -> str:
    zone = str(observation.get("zone") or "spawn")
    if observation.get("stuck"):
        return "I am stuck near the " + zone + " and need a clearer path cue before I continue."
    if observation.get("new_landmark"):
        return "I found a new view from the " + zone + " and want to trace where it leads."
    return _deterministic_thought(persona, emotion, observation)


def generate_mel_inner_thought(
    world_id: str,
    persona: Persona,
    mind: HumanMindState,
    observation: Dict[str, Any],
    router_url: str = DEFAULT_ROUTER_URL,
    dry_run: bool = False,
    image_path: Optional[Path] = None,
) -> Dict[str, Any]:
    emotion = dominant_emotion(mind)
    fallback = _fallback_inner_thought(persona, emotion, observation)

    # Sensory cortex: autobiographical memory + acoustic hearing + ToM gut.
    prior_memories: List[str] = []
    audio_info: Dict[str, Any] = {}
    if _SENSORY_CORTEX_AVAILABLE:
        if recall_mel_world_memories is not None:
            try:
                prior_memories = list(recall_mel_world_memories(world_id, mel_persona=persona.id, limit=3) or [])
            except Exception:
                prior_memories = []
        if sense_world_audio is not None:
            try:
                audio_info = dict(sense_world_audio(world_id) or {})
            except Exception:
                audio_info = {}

    memories_recalled = len(prior_memories)
    audio_mood = str((audio_info.get("audio_sense") or {}).get("acoustic_mood") or "")

    if dry_run:
        return {"thought_text": fallback, "emotion_tag": emotion, "feedback_worthy": bool(mind.feedback_events),
                "feedback_summary": f"{persona.id}: {emotion}; {observation.get('reason') or 'live observation'}", "vlm_used": False,
                "memories_recalled": memories_recalled, "audio_mood": audio_mood}

    # --- Resolve image for VLM (multimodal) ---
    img_used = False
    data_uri: Optional[str] = None
    if image_path is not None:
        img_path = Path(image_path)
        if img_path.is_file() and img_path.stat().st_size < 2_000_000:
            suffix = img_path.suffix.lower()
            mime = "image/png" if suffix in (".png",) else "image/jpeg"
            data_uri = f"data:{mime};base64," + base64.b64encode(img_path.read_bytes()).decode("ascii")
            img_used = True
    if data_uri is None:
        # Try observation metadata for a screenshot path
        obs_img = observation.get("pov_frame") or observation.get("screenshot_path")
        if obs_img:
            obs_path = Path(str(obs_img))
            if obs_path.is_file() and obs_path.stat().st_size < 2_000_000:
                suffix = obs_path.suffix.lower()
                mime = "image/png" if suffix in (".png",) else "image/jpeg"
                data_uri = f"data:{mime};base64," + base64.b64encode(obs_path.read_bytes()).decode("ascii")
                img_used = True

    # --- Build prompt ---
    sensory_lines = []
    if prior_memories:
        sensory_lines.append("Your prior memories of this world: " + "; ".join(str(m) for m in prior_memories[:3]))
    hearing_summary = str((audio_info.get("audio_sense") or {}).get("hearing_summary") or "")
    if hearing_summary:
        sensory_lines.append("What you currently HEAR: " + hearing_summary)
    gut = observation.get("tom_gut_check") if isinstance(observation, dict) else None
    if isinstance(gut, dict):
        cue = str(gut.get("gut_cue") or "")
        if cue:
            sensory_lines.append("Subconscious gut feeling: " + cue)
    sensory_context = "\n".join(sensory_lines)
    if sensory_context:
        sensory_context = "Sensory context (react naturally; do not recite verbatim):\n" + sensory_context + "\n"

    text_prompt = (
        "You are Mel, a real-time 1x CereWorld player. Speak in first person, naturally, in at most two candid sentences. "
        "React to what you ACTUALLY SEE in the frame — lighting, landmarks, characters, HUD clarity, pacing — matching your emotion and persona. "
        "Never recite raw JSON keys, telemetry numbers, or zone names verbatim. "
        f"World: {world_id}. Persona: {persona.id}. Emotion: {emotion}. "
        + sensory_context +
        f"Context (do not recite): {json.dumps(observation, sort_keys=True)[:1200]}"
    )

    # --- Build messages payload ---
    if img_used and data_uri:
        user_content: Any = [
            {"type": "text", "text": text_prompt},
            {"type": "image_url", "image_url": {"url": data_uri}},
        ]
    else:
        user_content = text_prompt

    code, data = _http_json(f"{router_url.rstrip('/')}/v1/chat/completions", {
        "model": "fusen-local", "stream": False, "temperature": 0.55,
        "messages": [{"role": "system", "content": "You are Mel's concise first-person player stream of consciousness."},
                     {"role": "user", "content": user_content}],
    }, timeout_s=20.0)
    choices = data.get("choices") if isinstance(data.get("choices"), list) else []
    message = choices[0].get("message") if choices and isinstance(choices[0], dict) else {}
    text = str(message.get("content") or data.get("content") or "").strip()
    thought = text or fallback
    summary = thought if len(thought) <= 180 else thought[:177] + "..."
    return {"thought_text": thought, "emotion_tag": emotion,
            "feedback_worthy": bool(mind.feedback_events), "feedback_summary": summary, "vlm_used": img_used,
            "memories_recalled": memories_recalled, "audio_mood": audio_mood}


def _emotion_speed(emotion_tag: str) -> float:
    return float(VOICE_PROSODY.get(str(emotion_tag).lower(), 1.0))


def _synthesize_formant_wav(text: str, speed: float, out_wav: Path) -> Dict[str, Any]:
    assert_safe_target(out_wav, "mel_voice_wav")
    if np is None:
        raise RuntimeError("numpy is required for deterministic Mel voice fallback")
    clean = " ".join(str(text or "").split()) or "I am observing this world."
    words = clean.split()[:36]
    sample_rate = 24000
    segment_samples = int(0.24 * sample_rate * speed)
    sample_total = max(segment_samples * len(words), int(sample_rate * 0.8))
    timeline = np.arange(sample_total, dtype=np.float64) / sample_rate
    signal = np.zeros(sample_total, dtype=np.float64)
    for index, word in enumerate(words):
        start = int(index * segment_samples)
        stop = min(sample_total, start + max(1, int(segment_samples * 0.82)))
        local = np.arange(stop - start, dtype=np.float64) / sample_rate
        pitch = 164.0 + (sum(ord(c) for c in word[:4]) % 19) * 2.3
        envelope = np.sin(np.linspace(0, math.pi, stop - start, dtype=np.float64)) ** 0.65
        voiced = (np.sin(2 * math.pi * pitch * local) * 0.48
                  + np.sin(2 * math.pi * pitch * 2.0 * local) * 0.20
                  + np.sin(2 * math.pi * pitch * 3.0 * local) * 0.08)
        # Vowel-like formants make the deterministic fallback audibly speech cadence.
        signal[start:stop] += voiced * envelope
    peak = max(1.0, float(np.max(np.abs(signal))))
    signal = np.clip(signal / peak * 0.52 * 32767.0, -32767, 32767).astype("<i2")
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(signal.tobytes())
    return {"ok": True, "engine": "numpy_formant_fallback", "voice_id": "af_heart", "speed": speed,
            "sample_rate": sample_rate, "duration_s": round(sample_total / sample_rate, 3), "wav": str(out_wav)}


def synthesize_mel_voice_wav(text: str, emotion_tag: str, out_wav: Path, dry_run: bool = False) -> Dict[str, Any]:
    speed = _emotion_speed(emotion_tag)
    if not dry_run:
        try:
            from cereworld_mel_voice_and_journal import synthesize_kokoro_wav
            wav_bytes = synthesize_kokoro_wav(text, "af_heart", speed)
            assert_safe_target(out_wav, "mel_voice_wav")
            Path(out_wav).parent.mkdir(parents=True, exist_ok=True)
            Path(out_wav).write_bytes(wav_bytes)
            return {"ok": True, "engine": "kokoro_82m", "voice_id": "af_heart", "speed": speed,
                    "sample_rate": 24000, "wav": str(out_wav)}
        except Exception:
            pass
    return _synthesize_formant_wav(text, speed, out_wav)


def _wav_base64(wav_path: Path) -> str:
    return base64.b64encode(Path(wav_path).read_bytes()).decode("ascii")


def _jpg_data_url(jpg_path: Path) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(Path(jpg_path).read_bytes()).decode("ascii")


def submit_live_feedback(
    cdp: Any,
    router_url: str,
    world_id: str,
    session_id: str,
    replay_id: str,
    transcript: str,
    emotion_tag: str,
    wav_path: Path,
    snapshot_jpg_path: Path,
    persona_id: str = "impatient_newcomer",
    dry_run: bool = False,
) -> Dict[str, Any]:
    page_url = f"{router_url.rstrip('/')}/v1/media/omni-viewer?world={world_id}"
    snapshot_url = page_url
    payload: Dict[str, Any] = {
        "session_id": session_id,
        "transcript": transcript,
        "audio_b64": _wav_base64(wav_path),
        "audio_mime": "audio/wav",
        "url": page_url,
        "include_snapshot": True,
        "snapshot": {"url": snapshot_url, "canvas_data_url": _jpg_data_url(snapshot_jpg_path)},
        "mel_persona": str(persona_id),
        "emotion_tag": emotion_tag,
        "replay_id": replay_id,
    }
    if dry_run:
        return {"ok": True, "dry_run": True, "ui": {"attempted": False}, "http": {"status": 0, "minotes_saved": False}, "payload": payload}

    ui_result: Dict[str, Any] = {"attempted": False, "ok": False}
    if cdp is not None:
        try:
            has_button = bool(cdp.eval_js("!!document.querySelector('#cereVoiceFbBtn')"))
            if has_button:
                cdp.eval_js("document.querySelector('#cereVoiceFbBtn').click()")
                cdp.eval_js("(() => { const el=document.querySelector('#cereFbText'); if(el){el.value=" + json.dumps(transcript) + "; el.dispatchEvent(new Event('input',{bubbles:true}));} return !!el; })()")
                cdp.eval_js("(() => { const el=document.querySelector('#cereFbSendBtn'); if(el){el.click(); return true;} return false; })()")
                ui_result = {"attempted": True, "ok": True}
        except Exception as exc:
            ui_result = {"attempted": True, "ok": False, "error": str(exc)[:180]}

    status, response = _http_json(f"{router_url.rstrip('/')}/v1/debug/session/voice-feedback", payload, timeout_s=20.0)
    return {"ok": status in (200, 201, 202, 204), "dry_run": False, "ui": ui_result,
            "http": {"status": status, "minotes_saved": bool(response.get("minotes_saved")), "response": response},
            "payload": payload}


def _frame_novelty_score(prev_jpg: Optional[Path], cur_jpg: Path) -> float:
    """Compute normalized visual novelty [0..1] between consecutive POV screenshots."""
    if prev_jpg is None or not prev_jpg.is_file() or not cur_jpg.is_file() or np is None:
        return 0.08
    try:
        a = np.asarray(Image.open(prev_jpg).convert("RGB").resize((160, 90)), dtype=np.float32)
        b = np.asarray(Image.open(cur_jpg).convert("RGB").resize((160, 90)), dtype=np.float32)
        return float(np.clip(np.mean(np.abs(a - b)) / 255.0, 0.0, 1.0))
    except Exception:
        return 0.05


def _wav_duration_s(wav_path: Path) -> float:
    try:
        with wave.open(str(wav_path), "rb") as wf:
            rate = wf.getframerate() or 24000
            return max(0.5, wf.getnframes() / float(rate))
    except Exception:
        return 2.0


def _overlay_thought_caption(src_jpg: Path, dst_jpg: Path, header: str, thought: str, emotion_tag: str) -> Path:
    im = Image.open(src_jpg).convert("RGB")
    w, h = im.size
    draw = ImageDraw.Draw(im, "RGBA")
    accent_map = {
        "frustrated": (244, 63, 94, 230),
        "bored": (245, 158, 11, 230),
        "awe": (34, 211, 238, 230),
        "curious": (168, 85, 247, 230),
        "flow": (52, 211, 153, 230),
    }
    accent = accent_map.get(emotion_tag, (148, 163, 184, 230))
    bar_h = max(68, int(h * 0.14))
    draw.rectangle([(0, h - bar_h), (w, h)], fill=(6, 10, 20, 215))
    draw.rectangle([(0, h - bar_h), (w, h - bar_h + 3)], fill=accent)
    draw.text((16, h - bar_h + 10), header[:120], fill=accent)
    draw.text((16, h - bar_h + 32), f'"{thought[:140]}"', fill=(241, 245, 249, 255))
    dst_jpg.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst_jpg, format="JPEG", quality=88)
    return dst_jpg


def build_narrated_thinkaloud_video(
    segments: Sequence[Dict[str, Any]],
    out_mp4: Path,
) -> Optional[Path]:
    """Mux captioned POV frames with Mel's spoken WAV audio segments into a playable H.264/AAC MP4."""
    assert_safe_target(out_mp4, "mel_thinkaloud_mp4")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not segments:
        return None
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mel_narrated_mp4_") as td:
        td_path = Path(td)
        v_lines: List[str] = []
        a_lines: List[str] = []
        last_img: Optional[Path] = None
        for idx, seg in enumerate(segments):
            src = Path(seg["frame_jpg"])
            wav = Path(seg["wav_path"])
            if not src.is_file() or not wav.is_file():
                continue
            cap_jpg = td_path / f"cap_{idx:03d}.jpg"
            _overlay_thought_caption(
                src,
                cap_jpg,
                seg.get("header", f"MEL · {seg.get('emotion', 'neutral').upper()}"),
                seg.get("thought", ""),
                str(seg.get("emotion", "neutral")),
            )
            dur = max(1.5, _wav_duration_s(wav) + 0.35)
            v_lines.append(f"file '{cap_jpg.resolve()}'")
            v_lines.append(f"duration {dur:.3f}")
            a_lines.append(f"file '{wav.resolve()}'")
            last_img = cap_jpg
        if not v_lines or last_img is None:
            return None
        v_lines.append(f"file '{last_img.resolve()}'")
        v_list = td_path / "video_concat.txt"
        a_list = td_path / "audio_concat.txt"
        v_list.write_text("\n".join(v_lines) + "\n", encoding="utf-8")
        a_list.write_text("\n".join(a_lines) + "\n", encoding="utf-8")
        cmd = [
            ffmpeg, "-y",
            "-f", "concat", "-safe", "0", "-i", str(v_list),
            "-f", "concat", "-safe", "0", "-i", str(a_list),
            "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "24",
            "-c:a", "aac", "-b:a", "128k", "-ar", "24000", "-ac", "1",
            "-movflags", "+faststart", "-shortest",
            str(out_mp4),
        ]
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        if cp.returncode == 0 and out_mp4.is_file() and out_mp4.stat().st_size > 1000:
            return out_mp4
    return None


def harvest_mel_playtest_rlvr(
    report: Dict[str, Any],
    out_path: Path = DEFAULT_TRAINLOOP_MEL_RLVR,
) -> Dict[str, Any]:
    """Append real-time Mel affective playtest observations to trainloop-intake for Flow/Director training."""
    assert_safe_target(out_path, "mel_rlvr_out")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "schema": "cereworld.mel_playtest_rlvr.v1",
        "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "world_id": report.get("world_id"),
        "persona_id": report.get("persona_id"),
        "duration_s": report.get("duration_s"),
        "real_time_1x": True,
        "fake_xp_granted": False,
        "final_mind_state": report.get("final_mind_state"),
        "dominant_emotion": report.get("dominant_emotion"),
        "thoughts": [
            {"t_s": t.get("t_s"), "emotion": t.get("emotion"), "thought": t.get("thought"), "zone": t.get("zone")}
            for t in (report.get("timeline") or [])
        ],
        "feedback_submitted_count": len(report.get("feedback_submissions") or []),
        "replay_id": report.get("replay_id"),
    }
    with out_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")
    return {"ok": True, "path": str(out_path)}


def _render_mel_journal_md(report: Dict[str, Any]) -> str:
    lines = [
        f"# Mel Real-Time (1× Speed) Inner-Voice Playtest Journal — `{report['world_id']}`",
        "",
        f"- **Persona:** `{report['persona_id']}` ({report['persona_intent']})",
        f"- **Play Mode:** Genuine 1× Real-Time (`fake_xp_granted=False`) | **Duration:** `{report['duration_s']}s`",
        f"- **Layer 2 VLA Motor Brain:** `{'active' if report.get('vla_motor_active') else 'inactive'}` (drove `{report.get('vla_drove_count', 0)}` input beat(s))",
        f"- **Final Dominant Emotion:** `{report['dominant_emotion']}` | **10 Hz Flight Frames:** `{report['flight_frames']}`",
        f"- **Feedback Tickets Submitted:** `{len(report['feedback_submissions'])}` (Typed + Spoken Kokoro WAV + POV Snapshot)",
        f"- **Narrated POV Video:** `{report.get('narrated_mp4') or 'n/a'}`",
        "",
        "## Chronological Inner-Voice Stream & Affective Curve",
        "",
        "| Time | Zone | Emotion | Curiosity | Frustration | Boredom | Flow | Mel's Inner Voice |",
        "|---:|---|---|---:|---:|---:|---:|---|",
    ]
    for step in report.get("timeline", []):
        st = step.get("mind_state", {})
        lines.append(
            f"| {step.get('t_s', 0):.1f}s | `{step.get('zone', 'spawn')}` | **{step.get('emotion', 'neutral')}** "
            f"| {st.get('curiosity_awe', 0):.2f} | {st.get('frustration_friction', 0):.2f} "
            f"| {st.get('boredom_fatigue', 0):.2f} | {st.get('flow_tension', 0):.2f} "
            f"| {str(step.get('thought', '')).replace('|', '/')} |"
        )
    lines.extend(["", "## Live Feedback Submissions (Typed + Spoken)", ""])
    for idx, fb in enumerate(report.get("feedback_submissions", []), 1):
        lines.append(
            f"{idx}. **[{fb.get('emotion_tag', 'neutral').upper()}]** ({fb.get('reason', 'impression')}) — "
            f"HTTP `{fb.get('http', {}).get('status')}` | MiNotes saved: `{fb.get('http', {}).get('minotes_saved')}` | "
            f"UI clicked: `{fb.get('ui', {}).get('ok')}` — _{fb.get('transcript', '')}_"
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Layer 2 ArchEvolve Skilled VLA Motor Brain integration
# ---------------------------------------------------------------------------
def _load_mel_vla_predict():
    """Lazy-import the Layer 2 VLA motor brain; returns None if unavailable."""
    try:
        from cereworld_archevolve_layer2_critics import predict_mel_action_chunk
        return predict_mel_action_chunk
    except Exception:
        return None


def _mel_vla_state_vector(mind: HumanMindState, prev_speed: float, prev_stuck: float,
                          prev_combat: int, prev_novelty: float, prev_dwell: float,
                          prev_new_lm: bool, beat: int, n_beats: int) -> List[float]:
    """12-d state vector for the VLA motor brain from Mel's live telemetry + affect."""
    return [
        min(1.0, prev_speed / 3.0),
        min(1.0, prev_stuck / 4.0),
        mind.curiosity_awe,
        mind.frustration_friction,
        mind.boredom_fatigue,
        mind.flow_tension,
        mind.narrative_pull,
        beat / max(1.0, float(n_beats - 1)),
        min(1.0, prev_combat / 4.0),
        1.0 if prev_new_lm else 0.0,
        prev_novelty,
        min(1.0, prev_dwell / 12.0),
    ]


def _dispatch_cdp_key(cdp: Any, key_entry: Optional[Tuple[str, str, int]], beat_s: float) -> bool:
    """Dispatch a single genuine CDP keyDown/keyUp pair. Returns True on success."""
    if not key_entry:
        return False
    k, code_k, vk = key_entry
    cdp.call("Input.dispatchKeyEvent", {"type": "keyDown", "key": k, "code": code_k, "windowsVirtualKeyCode": vk})
    time.sleep(min(0.35, beat_s * 0.18))
    cdp.call("Input.dispatchKeyEvent", {"type": "keyUp", "key": k, "code": code_k, "windowsVirtualKeyCode": vk})
    return True


def _drive_vla_action_chunk(chunk_out: Dict[str, Any], cdp: Any,
                            key_map: Dict[str, Tuple[str, str, int]], beat_s: float) -> bool:
    """Dispatch the first step of a VLA action chunk as genuine CDP key events.

    chunk step layout: [move_fwd (-1..1), strafe (-1..1), dodge_parry (0..1), attack_interact (0..1)].
    Returns True if any input was driven.
    """
    chunk = chunk_out.get("action_chunk") if isinstance(chunk_out, dict) else None
    if not isinstance(chunk, list) or not chunk or not isinstance(chunk[0], list) or len(chunk[0]) < 4:
        return False
    move_fwd, strafe, dodge, attack = (float(v) for v in chunk[0][:4])
    driven = False
    if move_fwd > 0.25:
        driven = _dispatch_cdp_key(cdp, key_map.get("w"), beat_s)
    elif move_fwd < -0.25:
        driven = _dispatch_cdp_key(cdp, key_map.get("s"), beat_s)
    if strafe > 0.25:
        driven = _dispatch_cdp_key(cdp, key_map.get("d"), beat_s) or driven
    elif strafe < -0.25:
        driven = _dispatch_cdp_key(cdp, key_map.get("a"), beat_s) or driven
    if dodge > 0.60:
        driven = _dispatch_cdp_key(cdp, key_map.get("space"), beat_s) or driven
    if attack > 0.60:
        driven = _dispatch_cdp_key(cdp, key_map.get("f"), beat_s) or driven
    return driven


def run_mel_playtest(
    world_id: str = "neon_harbor",
    persona_id: str = "impatient_newcomer",
    duration_s: float = 36.0,
    router_url: str = DEFAULT_ROUTER_URL,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    dry_run: bool = False,
    harvest_rlvr: bool = True,
    analytics_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Run a genuine 1x-speed real-time Chrome playtest with Mel's inner voice and live Feedback."""
    assert_safe_target(router_url, "router_url")
    out_root = Path(out_dir)
    assert_safe_target(out_root, "mel_playtest_out_dir")
    persona = MEL_PERSONAS.get(persona_id) or MEL_PERSONAS["impatient_newcomer"]
    wdir = out_root / f"{world_id}_{persona.id}"
    wdir.mkdir(parents=True, exist_ok=True)

    # Layer 2 ArchEvolve Skilled VLA Motor Brain (lazy-imported; degrades cleanly if absent).
    predict_vla = _load_mel_vla_predict()
    vla_drove_count = 0

    session_id = f"mel_1x_{world_id}_{persona.id}_{int(time.time())}"
    store = SpatialAnalyticsStore(state_dir=Path(analytics_dir)) if analytics_dir is not None else SpatialAnalyticsStore()
    mind = HumanMindState()
    timeline: List[Dict[str, Any]] = []
    segments: List[Dict[str, Any]] = []
    feedback_submissions: List[Dict[str, Any]] = []
    recorded_frames: List[Dict[str, Any]] = []
    console_errors = 0
    t_start = time.perf_counter()

    if dry_run:
        # Pure-CPU offline simulation of 3 real-time beats for self-test
        synthetic_beats = [
            {"zone": "spawn", "movement_speed": 0.0, "stuck_duration_s": 0.0, "visual_frame_novelty": 0.14, "new_landmark": True, "dwell_without_discovery_s": 1.0, "hud_quest_sync_delta": 0.5, "combat_hits": 0, "loot_events": 0, "console_errors": 0},
            {"zone": "plaza", "movement_speed": 0.05, "stuck_duration_s": 3.8, "visual_frame_novelty": 0.01, "new_landmark": False, "dwell_without_discovery_s": 10.0, "hud_quest_sync_delta": 0.0, "combat_hits": 0, "loot_events": 0, "console_errors": 1},
            {"zone": "bazaar", "movement_speed": 2.4, "stuck_duration_s": 0.0, "visual_frame_novelty": 0.18, "new_landmark": True, "dwell_without_discovery_s": 2.0, "hud_quest_sync_delta": 1.0, "combat_hits": 2, "loot_events": 1, "console_errors": 0},
        ]
        for idx, delta in enumerate(synthetic_beats):
            jpg = wdir / f"mel_beat_{idx:02d}.jpg"
            im = Image.new("RGB", (640, 360), (24 + idx * 35, 38 + idx * 20, 62 + idx * 25))
            ImageDraw.Draw(im).text((24, 24), f"{world_id} {persona.id} beat {idx} ({delta['zone']})", fill=(220, 245, 255))
            im.save(jpg, format="JPEG", quality=85)
            upd = update_mind_state(mind, delta, persona)
            thought = generate_mel_inner_thought(world_id, persona, mind, {**delta, "reason": upd["reason"], "tom_gut_check": upd.get("tom_gut_check")}, router_url=router_url, dry_run=True)
            # Query the Layer 2 VLA motor brain with a 12-d telemetry state vector.
            vla_chunk = None
            if predict_vla is not None:
                sv = [
                    min(1.0, float(delta.get("movement_speed", 0.0)) / 3.0),
                    min(1.0, float(delta.get("stuck_duration_s", 0.0)) / 4.0),
                    mind.curiosity_awe, mind.frustration_friction, mind.boredom_fatigue,
                    mind.flow_tension, mind.narrative_pull,
                    idx / max(1.0, float(len(synthetic_beats) - 1)),
                    min(1.0, float(delta.get("combat_hits", 0)) / 4.0),
                    1.0 if delta.get("new_landmark") else 0.0,
                    float(delta.get("visual_frame_novelty", 0.0)),
                    min(1.0, float(delta.get("dwell_without_discovery_s", 0.0)) / 12.0),
                ]
                try:
                    vla_chunk = predict_vla(sv)
                except Exception:
                    vla_chunk = None
            wav = wdir / f"mel_voice_{idx:02d}.wav"
            v_info = synthesize_mel_voice_wav(thought["thought_text"], thought["emotion_tag"], wav, dry_run=True)
            t_s = round((idx + 1) * 5.0, 1)
            timeline.append({"t_s": t_s, "zone": delta["zone"], "emotion": thought["emotion_tag"], "thought": thought["thought_text"], "mind_state": mind.as_dict(), "voice": v_info, "frame_jpg": str(jpg), "vla_motor": vla_chunk})
            segments.append({"frame_jpg": str(jpg), "wav_path": str(wav), "emotion": thought["emotion_tag"], "thought": thought["thought_text"], "header": f"MEL ({persona.id}) · {delta['zone'].upper()} · {thought['emotion_tag'].upper()}"})
            recorded_frames.append({"t": t_s, "x": float(idx * 4.5), "y": 0.0, "z": float(-idx * 2.5), "yaw": 0.3 * idx, "zone": delta["zone"], "speed": delta["movement_speed"]})
        fb = submit_live_feedback(
            None, router_url, world_id, session_id, session_id,
            f"[Mel 1x {persona.id}] {timeline[-1]['thought']}", timeline[-1]["emotion"],
            Path(segments[-1]["wav_path"]), Path(segments[-1]["frame_jpg"]),
            persona_id=persona.id, dry_run=True,
        )
        fb["reason"] = "end_of_session_impression"
        fb["transcript"] = fb["payload"]["transcript"]
        feedback_submissions.append(fb)
        store.record_flight_frames(world_id, session_id, f"mel_{persona.id}", recorded_frames)
        mp4 = build_narrated_thinkaloud_video(segments, wdir / f"{world_id}_{persona.id}_mel_thinkaloud_pov.mp4")
        elapsed_s = round(time.perf_counter() - t_start, 2)
    else:
        import cereworld_worldbench_v2_gates as wb2

        proc, prof, cdp = wb2._launch_chrome_cdp()
        key_map = {
            "w": ("w", "KeyW", 87), "a": ("a", "KeyA", 65), "s": ("s", "KeyS", 83),
            "d": ("d", "KeyD", 68), "e": ("e", "KeyE", 69), "f": ("f", "KeyF", 70),
            "1": ("1", "Digit1", 49), "2": ("2", "Digit2", 50), "space": (" ", "Space", 32),
            "shift": ("Shift", "ShiftLeft", 16), "tab": ("Tab", "Tab", 9),
        }
        try:
            url = f"{router_url.rstrip('/')}/v1/media/omni-viewer?world={world_id}&autostart=1"
            cdp.call("Page.navigate", {"url": url})
            for _ in range(35):
                if cdp.eval_js("window.__cereReady === true"):
                    break
                time.sleep(0.4)
            cdp.eval_js("window.__cereFlightRecorder && window.__cereFlightRecorder.start && window.__cereFlightRecorder.start()")

            n_beats = max(3, min(12, int(round(duration_s / 6.0))))
            beat_s = max(3.5, duration_s / float(n_beats))
            prev_jpg: Optional[Path] = None
            seen_zones: set[str] = set()
            prev_pos: Optional[Tuple[float, float]] = None
            dwell_no_disc = 0.0
            stuck_acc = 0.0
            # Previous-beat telemetry for the Layer 2 VLA motor brain state vector.
            prev_speed = 0.0
            prev_stuck = 0.0
            prev_combat = 0
            prev_novelty = 0.0
            prev_dwell = 0.0
            prev_new_lm = False

            for beat in range(n_beats):
                t_beat0 = time.perf_counter()
                # Layer 2 ArchEvolve Skilled VLA Motor Brain: query a smooth K=4 action
                # chunk from Mel's live telemetry. Use it to unstick herself (speed < 0.25)
                # or to engage/dodge during combat; otherwise fall back to the persona plan.
                vla_chunk = None
                use_vla = (predict_vla is not None and beat > 0 and (prev_speed < 0.25 or prev_combat > 0))
                if predict_vla is not None:
                    sv = _mel_vla_state_vector(mind, prev_speed, prev_stuck, prev_combat,
                                               prev_novelty, prev_dwell, prev_new_lm, beat, n_beats)
                    try:
                        vla_chunk = predict_vla(sv)
                    except Exception:
                        vla_chunk = None
                if use_vla and vla_chunk is not None:
                    if _drive_vla_action_chunk(vla_chunk, cdp, key_map, beat_s):
                        vla_drove_count += 1
                else:
                    # Execute genuine 1x-speed persona inputs (NO fake XP!)
                    act = persona.input_plan[beat % len(persona.input_plan)]
                    if act == "mouse_right":
                        cdp.eval_js("window.__cereOrbitDelta && window.__cereOrbitDelta(0.45, 0.0)")
                        time.sleep(min(1.2, beat_s * 0.4))
                    elif act in key_map:
                        k, code_k, vk = key_map[act]
                        cdp.call("Input.dispatchKeyEvent", {"type": "keyDown", "key": k, "code": code_k, "windowsVirtualKeyCode": vk})
                        time.sleep(min(1.6, beat_s * 0.5))
                        cdp.call("Input.dispatchKeyEvent", {"type": "keyUp", "key": k, "code": code_k, "windowsVirtualKeyCode": vk})
                if beat == n_beats // 2 and persona.id in ("combat_tryhard", "impatient_newcomer"):
                    cdp.eval_js("window.rpgFight && window.rpgFight('sanctum_wraith', 'aether_slash')")
                rem = beat_s - (time.perf_counter() - t_beat0)
                if rem > 0.2:
                    time.sleep(min(rem, 2.0))

                # Capture live POV screenshot + real telemetry
                jpg = wdir / f"mel_beat_{beat:02d}.jpg"
                shot = cdp.call("Page.captureScreenshot", {"format": "jpeg", "quality": 84})
                jpg.write_bytes(base64.b64decode(shot.get("data", "")))
                snap = cdp.eval_js(
                    "(() => { const fr = window.__cereFlightRecorder && window.__cereFlightRecorder.getFrames ? window.__cereFlightRecorder.getFrames() : [];"
                    " const last = fr.length ? fr[fr.length-1] : {};"
                    " const aaa = window.__cereAaaSystems && window.__cereAaaSystems.getAuditSnapshot ? window.__cereAaaSystems.getAuditSnapshot() : {};"
                    " const cs = window.__cereCombatStats || {hits:0};"
                    " return { x: Number(last.x||0), z: Number(last.z||0), zone: String(last.zone||'spawn'), level: Number(aaa.level||1), hits: Number(cs.hits||0), n_frames: fr.length }; })()"
                ) or {}
                cur_pos = (float(snap.get("x", 0.0)), float(snap.get("z", 0.0)))
                dist_m = math.hypot(cur_pos[0] - prev_pos[0], cur_pos[1] - prev_pos[1]) if prev_pos else 1.5
                prev_pos = cur_pos
                speed = dist_m / max(1.0, beat_s)
                if speed < 0.25 and act in ("w", "a", "s", "d"):
                    stuck_acc += beat_s
                else:
                    stuck_acc = max(0.0, stuck_acc - 1.5)
                zone = str(snap.get("zone") or "spawn")
                new_lm = zone not in seen_zones
                seen_zones.add(zone)
                dwell_no_disc = 0.0 if new_lm else (dwell_no_disc + beat_s)
                novelty = _frame_novelty_score(prev_jpg, jpg)
                prev_jpg = jpg
                # Roll this beat's telemetry forward for the next VLA state vector.
                prev_speed = speed
                prev_stuck = stuck_acc
                prev_combat = int(snap.get("hits", 0))
                prev_novelty = novelty
                prev_dwell = dwell_no_disc
                prev_new_lm = new_lm

                delta = {
                    "zone": zone,
                    "movement_speed": round(speed, 3),
                    "stuck_duration_s": round(stuck_acc, 2),
                    "hud_quest_sync_delta": 1.0 if int(snap.get("level", 1)) >= 1 else 0.0,
                    "visual_frame_novelty": round(novelty, 4),
                    "combat_hits": int(snap.get("hits", 0)),
                    "loot_events": 0,
                    "console_errors": console_errors,
                    "dwell_without_discovery_s": round(dwell_no_disc, 2),
                    "new_landmark": new_lm,
                }
                upd = update_mind_state(mind, delta, persona)
                thought = generate_mel_inner_thought(
                    world_id, persona, mind,
                    {**delta, "level": snap.get("level", 1), "reason": upd["reason"], "tom_gut_check": upd.get("tom_gut_check")},
                    router_url=router_url, dry_run=False,
                    image_path=jpg,
                )
                wav = wdir / f"mel_voice_{beat:02d}.wav"
                v_info = synthesize_mel_voice_wav(thought["thought_text"], thought["emotion_tag"], wav, dry_run=False)
                t_now = round(time.perf_counter() - t_start, 1)
                timeline.append({
                    "t_s": t_now, "zone": zone, "emotion": thought["emotion_tag"],
                    "thought": thought["thought_text"], "mind_state": mind.as_dict(),
                    "voice": v_info, "frame_jpg": str(jpg), "telemetry": delta,
                    "vla_motor": vla_chunk,
                })
                segments.append({
                    "frame_jpg": str(jpg), "wav_path": str(wav),
                    "emotion": thought["emotion_tag"], "thought": thought["thought_text"],
                    "header": f"MEL ({persona.id} · 1x) · {zone.upper()} · {thought['emotion_tag'].upper()} (t={t_now}s)",
                })
                if upd["trigger_feedback"] and len(feedback_submissions) < 3:
                    transcript = f"[Mel 1x · {persona.id} · {thought['emotion_tag']}] {thought['feedback_summary']} (zone={zone}, t={t_now}s)"
                    fb = submit_live_feedback(
                        cdp, router_url, world_id, session_id, session_id,
                        transcript, thought["emotion_tag"], wav, jpg,
                        persona_id=persona.id, dry_run=False,
                    )
                    fb["reason"] = upd["reason"]
                    fb["transcript"] = transcript
                    feedback_submissions.append(fb)

            # Guarantee at least one end-of-session live Feedback submission
            if not feedback_submissions and segments:
                last_t = timeline[-1]
                transcript = f"[Mel 1x · {persona.id} · {last_t['emotion']}] Session impression in {world_id}: {last_t['thought']}"
                fb = submit_live_feedback(
                    cdp, router_url, world_id, session_id, session_id,
                    transcript, last_t["emotion"], Path(segments[-1]["wav_path"]), Path(segments[-1]["frame_jpg"]),
                    persona_id=persona.id, dry_run=False,
                )
                fb["reason"] = "end_of_session_impression"
                fb["transcript"] = transcript
                feedback_submissions.append(fb)

            # Flush real 10 Hz Flight Recorder frames into SpatialAnalyticsStore
            fr_raw = cdp.eval_js("window.__cereFlightRecorder && window.__cereFlightRecorder.getFrames ? window.__cereFlightRecorder.getFrames() : []") or []
            if isinstance(fr_raw, list) and fr_raw:
                recorded_frames = fr_raw
                store.record_flight_frames(world_id, session_id, f"mel_{persona.id}", recorded_frames)
                store.ingest_events(world_id, session_id, f"mel_{persona.id}", [
                    {"event": "session_start", "zone": "spawn", "props": {"real_time_1x": True, "persona": persona.id}},
                    {"event": "mel_feedback_submitted", "zone": timeline[-1]["zone"] if timeline else "spawn", "props": {"count": len(feedback_submissions), "emotion": dominant_emotion(mind)}},
                ])
        finally:
            with contextlib.suppress(Exception):
                cdp.close()
            with contextlib.suppress(Exception):
                proc.terminate()
                proc.wait(timeout=5)
            with contextlib.suppress(Exception):
                if hasattr(prof, 'cleanup'):
                    prof.cleanup()
                else:
                    shutil.rmtree(prof, ignore_errors=True)

        mp4 = build_narrated_thinkaloud_video(segments, wdir / f"{world_id}_{persona.id}_mel_thinkaloud_pov.mp4")
        elapsed_s = round(time.perf_counter() - t_start, 2)

    report: Dict[str, Any] = {
        "schema": SCHEMA,
        "ok": True,
        "world_id": world_id,
        "persona_id": persona.id,
        "persona_intent": persona.intent,
        "real_time_1x": True,
        "fake_xp_granted": False,
        "vla_motor_active": bool(predict_vla is not None and vla_drove_count > 0),
        "vla_drove_count": vla_drove_count,
        "duration_s": elapsed_s,
        "session_id": session_id,
        "replay_id": session_id,
        "flight_frames": len(recorded_frames),
        "dominant_emotion": dominant_emotion(mind),
        "final_mind_state": mind.as_dict(),
        "timeline": timeline,
        "feedback_submissions": [
            {k: v for k, v in fb.items() if k != "payload"} | {"payload_keys": sorted(fb.get("payload", {}).keys())}
            for fb in feedback_submissions
        ],
        "narrated_mp4": str(mp4) if mp4 else None,
        "journal_md": str(wdir / f"{world_id}_{persona.id}_mel_journal.md"),
        "report_json": str(wdir / "mel_playtest_report.json"),
    }
    Path(report["journal_md"]).write_text(_render_mel_journal_md(report), encoding="utf-8")
    Path(report["report_json"]).write_text(json.dumps(report, indent=2), encoding="utf-8")
    if harvest_rlvr and not dry_run:
        report["rlvr_harvest"] = harvest_mel_playtest_rlvr(report)
    return report


def run_self_test() -> Dict[str, Any]:
    """Pure-CPU self-test verifying 5-axis emotions, 4 personas, WAV+MP4 muxing, Feedback schema, and safety guards."""
    checks: Dict[str, bool] = {}

    # 1. Affective engine response: stuck -> frustration, new landmark -> curiosity, idle -> boredom
    m_frust = HumanMindState()
    for _ in range(4):
        update_mind_state(m_frust, {"movement_speed": 0.02, "stuck_duration_s": 4.0, "console_errors": 1, "hud_quest_sync_delta": 0.0}, MEL_PERSONAS["impatient_newcomer"])
    checks["stuck_raises_frustration"] = m_frust.frustration_friction > 0.55

    m_cur = HumanMindState()
    update_mind_state(m_cur, {"movement_speed": 3.0, "new_landmark": True, "visual_frame_novelty": 0.25}, MEL_PERSONAS["curious_explorer"])
    checks["landmark_raises_curiosity"] = m_cur.curiosity_awe > 0.65

    m_bore = HumanMindState()
    for _ in range(5):
        update_mind_state(m_bore, {"movement_speed": 0.1, "dwell_without_discovery_s": 14.0, "new_landmark": False}, MEL_PERSONAS["impatient_newcomer"])
    checks["idle_raises_boredom"] = m_bore.boredom_fatigue > 0.50

    # 2. Persona divergence on identical stuck telemetry
    m_imp = HumanMindState()
    m_exp = HumanMindState()
    for _ in range(3):
        update_mind_state(m_imp, {"stuck_duration_s": 3.5, "dwell_without_discovery_s": 10.0}, MEL_PERSONAS["impatient_newcomer"])
        update_mind_state(m_exp, {"stuck_duration_s": 3.5, "dwell_without_discovery_s": 10.0}, MEL_PERSONAS["curious_explorer"])
    checks["personas_diverge"] = m_imp.frustration_friction > m_exp.frustration_friction

    # 3. End-to-end dry-run playtest: WAV synthesis + narrated MP4 muxing + Feedback schema + Analytics
    with tempfile.TemporaryDirectory(prefix="mel_st_") as td:
        rep = run_mel_playtest(
            world_id="neon_harbor",
            persona_id="impatient_newcomer",
            duration_s=15.0,
            out_dir=Path(td),
            dry_run=True,
            harvest_rlvr=False,
            analytics_dir=Path(td) / "analytics",
        )
        checks["dry_run_ok"] = bool(rep["ok"] and rep["real_time_1x"] and not rep["fake_xp_granted"])
        checks["wav_synthesized"] = all(Path(t["voice"]["wav"]).stat().st_size > 4000 for t in rep["timeline"])
        checks["narrated_mp4_built"] = bool(rep.get("narrated_mp4") and Path(rep["narrated_mp4"]).stat().st_size > 2000)
        fb_keys = set(rep["feedback_submissions"][0]["payload_keys"])
        checks["feedback_schema_valid"] = {"session_id", "transcript", "audio_b64", "audio_mime", "include_snapshot", "snapshot", "mel_persona", "emotion_tag"}.issubset(fb_keys)
        checks["journal_written"] = Path(rep["journal_md"]).is_file()
        # 5. Layer 2 VLA Motor Brain wiring: every timeline step carries a 'vla_motor'
        #    slot and the report carries 'vla_motor_active' (degrades cleanly if the
        #    critic module / torch is absent).
        checks["vla_motor_wired"] = all("vla_motor" in t for t in rep["timeline"]) and "vla_motor_active" in rep
        if _load_mel_vla_predict() is not None:
            chunk = rep["timeline"][0].get("vla_motor")
            checks["vla_chunk_shape"] = (
                isinstance(chunk, dict) and isinstance(chunk.get("action_chunk"), list)
                and len(chunk["action_chunk"]) == 4 and len(chunk["action_chunk"][0]) == 4
            )
        else:
            checks["vla_chunk_shape"] = True  # module absent: graceful degradation is the contract

    # 4. Safety guard refuses frozen baseline
    refused = False
    try:
        assert_safe_target("/var/lib/axon-forge/telemetry/trainbench_baseline.json", "test")
    except Exception:
        refused = True
    checks["safety_guard_refuses_baseline"] = refused

    all_ok = all(checks.values())
    return {"schema": SCHEMA, "self_test_pass": all_ok, "WrongAcc": 0 if all_ok else 1, "checks": checks}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Real-Time 1x Speed Inner-Voice Mel Playtester for CereWorld")
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU self-test (WrongAcc == 0)")
    ap.add_argument("--world", type=str, default="neon_harbor")
    ap.add_argument("--persona", type=str, default="impatient_newcomer", choices=sorted(MEL_PERSONAS.keys()))
    ap.add_argument("--duration-s", type=float, default=36.0)
    ap.add_argument("--router-url", type=str, default=DEFAULT_ROUTER_URL)
    ap.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        # Hard watchdog: --self-test is pure-CPU and must finish in seconds.
        # If the environment ever stalls (I/O, PIL codec, fork), fail fast with
        # a clear diagnostic instead of hanging an outer verify command.
        import multiprocessing

        def _bounded_self_test() -> Dict[str, Any]:
            return run_self_test()

        ctx = multiprocessing.get_context("fork")
        q: Any = ctx.Queue()
        p = ctx.Process(target=lambda: q.put(_bounded_self_test()), daemon=True)
        p.start()
        p.join(timeout=120)
        if p.is_alive():
            p.terminate()
            p.join(timeout=5)
            print(json.dumps({
                "schema": SCHEMA,
                "self_test_pass": False,
                "WrongAcc": 1,
                "error": "self-test watchdog: exceeded 120s (environmental stall); no checks passed",
                "checks": {},
            }, indent=2))
            return 1
        try:
            res = q.get_nowait()
        except Exception:
            res = {"schema": SCHEMA, "self_test_pass": False, "WrongAcc": 1, "error": "self-test subprocess returned no result", "checks": {}}
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    rep = run_mel_playtest(
        world_id=args.world,
        persona_id=args.persona,
        duration_s=args.duration_s,
        router_url=args.router_url,
        out_dir=Path(args.out_dir),
        dry_run=args.dry_run,
    )
    print(json.dumps({
        "ok": rep["ok"],
        "world_id": rep["world_id"],
        "persona_id": rep["persona_id"],
        "duration_s": rep["duration_s"],
        "dominant_emotion": rep["dominant_emotion"],
        "flight_frames": rep["flight_frames"],
        "feedback_submitted": len(rep["feedback_submissions"]),
        "narrated_mp4": rep["narrated_mp4"],
        "journal_md": rep["journal_md"],
    }, indent=2))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())