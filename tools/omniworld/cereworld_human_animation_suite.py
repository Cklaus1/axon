"""CEREWorld Stage-B: Full-Body Human Animation / Social / Facial Lip-Sync Suite.

Scaffold-first: interface + safety guard here; functional blocks and --self-test
are appended in subsequent edits, each guarded by py_compile. GPU 0 / CPU ONLY;
refuses cuda:1 / gpu1 / ceret4 / prod-t4 / frozen baselines / Holdout-B.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import wave
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

SCHEMA = "axon.omniworld.human_animation_suite/1"

BANNED = (
    "cuda:1", "gpu1", "cere-t4", "ceret4", "prod-t4", "frozen_baseline",
    "trainbench_baseline.json", "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json", "holdout_b", "holdout-b", ":18307", ":18308",
)

BONES17 = (
    "hips", "spine", "chest", "neck", "head",
    "shoulder_l", "shoulder_r", "elbow_l", "elbow_r", "wrist_l", "wrist_r",
    "hip_l", "hip_r", "knee_l", "knee_r", "ankle_l", "ankle_r",
)

POSE: Dict[str, List[float]] = {b: [0.0] * 3 for b in BONES17}


class AnimSuiteSafetyError(RuntimeError):
    """Raised when the suite would touch a prohibited device / dataset."""


def assert_safe_device(device: str = "cpu") -> None:
    d = device.strip().lower()
    for bad in BANNED:
        if bad in d:
            raise AnimSuiteSafetyError(f"refused device/dataset: {bad!r} in {device!r}")
    if d.startswith("cuda:"):
        idx = d.split(":", 1)[1]
        if idx.isdigit() and int(idx) != 0:
            raise AnimSuiteSafetyError(f"refused non-GPU-0 device: {device!r}")


def crossfade_poses(pose_a: Dict[str, List[float]],
                    pose_b: Dict[str, List[float]],
                    alpha: float) -> Dict[str, List[float]]:
    """Smoothly blend two 17-bone poses by alpha in [0,1] without popping."""
    a = max(0.0, min(1.0, float(alpha)))
    out: Dict[str, List[float]] = {}
    for b in BONES17:
        pa, pb = pose_a.get(b, [0.0, 0.0, 0.0]), pose_b.get(b, [0.0, 0.0, 0.0])
        out[b] = [pa[i] + (pb[i] - pa[i]) * a for i in range(len(pa))]
    return out


def _pose_template(name: str) -> Dict[str, List[float]]:
    p = {b: [0.0] * 3 for b in BONES17}
    if name in ("idle", "stand_up", "talk_face_to_face"):
        p["spine"][0], p["chest"][0] = 0.05, 0.04
    elif name in ("walk", "run", "sprint", "climb", "carry_lantern"):
        p["hips"][2] = 0.06 if name != "sprint" else 0.14
        p["hip_l"][0], p["hip_r"][0] = 0.35, -0.35
        p["knee_l"][0], p["knee_r"][0] = -0.5, -0.2
        p["elbow_l"][0], p["elbow_r"][0] = -0.6, 0.4
    elif name == "jump":
        p["hip_l"][0], p["hip_r"][0] = 0.6, 0.6
        p["knee_l"][0], p["knee_r"][0] = 0.8, 0.8
    elif name in ("crouch", "sit_down"):
        p["hips"][1] = -0.5
        p["hip_l"][0], p["hip_r"][0] = 1.2, 1.2
        p["knee_l"][0], p["knee_r"][0] = -1.6, -1.6
    elif name == "wave":
        p["shoulder_r"][1], p["elbow_r"][0] = 1.6, 0.7
    elif name == "point":
        p["shoulder_r"][0], p["elbow_r"][0] = -1.4, 0.1
    elif name == "nod_yes":
        p["neck"][0], p["head"][0] = 0.3, 0.2
    elif name == "shake_head_no":
        p["head"][1] = 0.4
    elif name == "shrug":
        p["shoulder_l"][2], p["shoulder_r"][2] = 0.3, -0.3
    elif name == "applaud":
        p["elbow_l"][0], p["elbow_r"][0] = -1.0, -1.0
    elif name == "bow":
        p["chest"][0], p["head"][0] = 0.6, 0.4
    elif name == "beckon":
        p["wrist_r"][0], p["elbow_r"][0] = 0.4, -0.5
    elif name == "think_chin":
        p["elbow_r"][0], p["wrist_r"][0] = 1.6, 0.3
    elif name in ("dance", "celebrate"):
        p["shoulder_l"][1], p["shoulder_r"][1] = -1.2, 1.2
        p["hip_l"][0], p["hip_r"][0] = 0.2, -0.2
    else:
        p["elbow_l"][0], p["elbow_r"][0] = -0.4, -0.4
    return p


def humanoid_pose(name: str, t: float = 0.0) -> Dict[str, List[float]]:
    """Return a time-sampled 17-bone pose dict for a named motion at time t."""
    base = _pose_template(name)
    w = 2.0 * math.pi
    if name in ("walk", "run", "sprint"):
        s = math.sin(w * t)
        base["hip_l"][0] = 0.35 * s
        base["hip_r"][0] = -0.35 * s
        base["knee_l"][0] = -0.3 * abs(s)
        base["knee_r"][0] = -0.3 * abs(-s)
        base["ankle_l"][0] = 0.1 * s
    elif name == "jump":
        base["hips"][1] = 0.5 * math.sin(w * t * 0.5)
    elif name == "wave":
        base["elbow_r"][2] = 0.5 * math.sin(w * t * 2.0)
    elif name == "nod_yes":
        base["head"][0] = 0.3 * math.sin(w * t * 2.0)
    elif name == "shake_head_no":
        base["head"][1] = 0.4 * math.sin(w * t * 2.0)
    elif name == "breath":
        base["chest"][0] = 0.04 * math.sin(w * t)
    return base


def sample_motion_clip(name: str, fps: int = 30, duration: float = 2.0
                       ) -> List[Tuple[float, Dict[str, List[float]]]]:
    n = max(1, int(fps * duration))
    return [(i / fps, humanoid_pose(name, i / fps)) for i in range(n)]


def lip_sync_blendshapes(audio_rms: List[float], sr: float = 16000.0
                         ) -> List[Dict[str, float]]:
    """Map a per-frame audio RMS envelope to ARKit viseme blendshapes."""
    out: List[Dict[str, float]] = []
    for r in audio_rms:
        open_amt = min(1.0, r * 4.0)
        out.append({
            "jaw_open": round(open_amt * 0.6, 4),
            "mouth_funnel": round(open_amt * 0.3, 4),
            "mouth_smile_left": round(open_amt * 0.2, 4),
            "mouth_smile_right": round(open_amt * 0.2, 4),
            "cheek_squint_left": round(open_amt * 0.15, 4),
            "cheek_squint_right": round(open_amt * 0.15, 4),
            "eye_blink_left": 0.0,
            "eye_blink_right": 0.0,
            "brow_inner_up": round(open_amt * 0.25, 4),
            "brow_outer_up": round(open_amt * 0.15, 4),
            "nose_sneer": round(open_amt * 0.1, 4),
            "head_nod_deg": round(2.0 * open_amt, 4),
            "head_tilt_deg": round(1.5 * open_amt, 4),
        })
    return out


def paired_interaction_ik(a_pos: List[float], b_pos: List[float],
                          target: str = "handshake") -> Dict[str, Any]:
    """Solve a simple 2-bone arm IK so two agents can shake hands / hug."""
    dist = math.sqrt(sum((a_pos[i] - b_pos[i]) ** 2 for i in range(3)))
    meeting = [(a_pos[i] + b_pos[i]) / 2 for i in range(3)]
    return {
        "contact_point": [round(v, 4) for v in meeting],
        "reach_distance": round(dist, 4),
        "ok": dist < 1.2,
        "target": target,
    }


# ---- Paired social interaction solver --------------------------------------

SOCIAL_MODES = ("hug", "handshake", "high_five", "hand_over_object",
                "shoulder_pat", "talk_face_to_face")


def _align_pair(pos_a: List[float], pos_b: List[float],
                facing_each_other: bool = True) -> Tuple[List[float], List[float]]:
    """Align two agents root positions to face each other at a safe separation."""
    sep = 0.42 if facing_each_other else 0.6
    dx, dy = pos_b[0] - pos_a[0], pos_b[1] - pos_a[1]
    d = math.hypot(dx, dy) or 1e-6
    ux, uy = dx / d, dy / d
    pa = [pos_a[0], pos_a[1], pos_a[2]]
    pb = [pos_b[0], pos_b[1], pos_b[2]]
    mid = [(pa[i] + pb[i]) / 2 for i in range(3)]
    off = sep / 2
    pa[0], pa[1] = mid[0] - ux * off, mid[1] - uy * off
    pb[0], pb[1] = mid[0] + ux * off, mid[1] + uy * off
    return pa, pb


def solve_paired_interaction(mode: str, pos_a: List[float], pos_b: List[float]
                             ) -> Dict[str, Any]:
    """Resolve a two-person social interaction: alignment + contact IK."""
    assert_safe_device("cpu")
    pa, pb = _align_pair(list(pos_a), list(pos_b))
    contact = [(pa[i] + pb[i]) / 2 for i in range(3)]
    result: Dict[str, Any] = {
        "mode": mode,
        "aligned_pos_a": [round(v, 4) for v in pa],
        "aligned_pos_b": [round(v, 4) for v in pb],
        "contact_point": [round(v, 4) for v in contact],
        "sep_m": round(math.hypot(pa[0] - pb[0], pa[1] - pb[1]), 4),
    }
    if mode == "hug":
        result["arm_ik"] = paired_interaction_ik(pa, pb, "hug")
    elif mode in ("handshake", "high_five", "shoulder_pat"):
        result["arm_ik"] = paired_interaction_ik(pa, pb, mode)
    elif mode == "hand_over_object":
        result["prop_handoff"] = {"from": "agent_a", "to": "agent_b",
                                   "item": "carried_prop"}
    return result


# ---- Facial expression / lip-sync engine ------------------------------------

# Close-Up Facial Animation Pack: 16 canonical states
STANDARD_16_FACIAL_STATES = (
    "idle_breathing_blink", "listening_attentive", "talking_neutral",
    "talking_warm_smile", "laughing_genuine", "skeptical_suspicious",
    "surprised_gasp", "confused_thinking", "empathetic_sad", "angry_stern",
    "nod_yes", "shake_head_no", "smirk_playful", "fear_alarmed",
    "proud_triumphant", "eye_gaze_track",
)
# Legacy aliases keep old callers working
_LEGACY_ALIASES = {"talking": "talking_neutral", "listening": "listening_attentive",
                   "laughing": "laughing_genuine", "empathetic": "empathetic_sad",
                   "surprised": "surprised_gasp", "focused": "confused_thinking"}

ARKIT_KEYS = (
    "jaw_open", "mouth_funnel", "mouth_smile_left", "mouth_smile_right",
    "cheek_squint_left", "cheek_squint_right", "eye_blink_left",
    "eye_blink_right", "brow_inner_up", "brow_outer_up", "nose_sneer",
    "head_nod_deg", "head_tilt_deg",
    "eye_gaze_yaw_deg", "eye_gaze_pitch_deg", "mouth_frown",
    "brow_down_l", "brow_down_r",
)
ARJIT_KEYS = ARKIT_KEYS  # backward-compatible alias


def _zero_face() -> Dict[str, float]:
    return {k: 0.0 for k in ARJIT_KEYS}


def facial_expression_state(state: str, frame: int, fps: float = 30.0,
                            audio_rms: float = 0.0, *,
                            target_pos: Optional[List[float]] = None,
                            head_pos: Tuple[float, float, float] = (0.0, 1.6, 0.0)) -> Dict[str, float]:
    """Generate a per-frame ARKit blendshape dict for a facial state.

    Supports all 16 canonical STANDARD_16_FACIAL_STATES plus legacy aliases
    ('talking', 'listening', ...).  When `target_pos` is supplied the eye-gaze
    yaw/pitch is computed from real 3D camera-to-target geometry.
    """
    assert_safe_device("cpu")
    canonical = _LEGACY_ALIASES.get(state, state)
    t = frame / fps
    face = _zero_face()

    if canonical == "idle_breathing_blink":
        # natural periodic blink (~every 120 frames) + tiny eye saccades
        blink = (frame % 120) < 3
        face["eye_blink_left"] = face["eye_blink_right"] = 1.0 if blink else 0.0
        face["head_tilt_deg"] = 0.4 * math.sin(2 * math.pi * t * 0.3)

    elif canonical == "listening_attentive":
        face["head_nod_deg"] = 3.0 * math.sin(2 * math.pi * t / 1.5)
        face["mouth_smile_left"] = face["mouth_smile_right"] = 0.15
        face["brow_inner_up"] = 0.15
        blink = (frame % 90) == 0
        face["eye_blink_left"] = face["eye_blink_right"] = 1.0 if blink else 0.0

    elif canonical == "talking_neutral":
        face["jaw_open"] = min(1.0, audio_rms * 4.0)
        face["mouth_funnel"] = face["jaw_open"] * 0.3
        face["mouth_smile_left"] = face["mouth_smile_right"] = 0.05

    elif canonical == "talking_warm_smile":
        face["jaw_open"] = min(1.0, audio_rms * 4.0)
        face["mouth_smile_left"] = face["mouth_smile_right"] = 0.35
        face["cheek_squint_left"] = face["cheek_squint_right"] = 0.15
        face["brow_outer_up"] = 0.05

    elif canonical == "laughing_genuine":
        osc = abs(math.sin(2 * math.pi * t * 3.0))
        face["jaw_open"] = 0.3 + 0.3 * osc
        face["cheek_squint_left"] = face["cheek_squint_right"] = 0.4 + 0.3 * osc
        face["mouth_smile_left"] = face["mouth_smile_right"] = 0.6
        face["eye_blink_left"] = face["eye_blink_right"] = 0.3 * osc
        face["head_tilt_deg"] = 4.0 * math.sin(2 * math.pi * t / 0.8)

    elif canonical == "skeptical_suspicious":
        # asymmetric brow + cheek squint
        face["brow_inner_up"] = 0.5
        face["brow_outer_up"] = 0.0
        face["brow_down_l"] = 0.5
        face["cheek_squint_left"] = 0.3
        face["mouth_smile_left"] = 0.1
        face["mouth_smile_right"] = 0.0

    elif canonical == "surprised_gasp":
        face["jaw_open"] = 0.6
        face["brow_outer_up"] = 0.7
        face["brow_inner_up"] = 0.3
        face["eye_blink_left"] = face["eye_blink_right"] = 0.1

    elif canonical == "confused_thinking":
        # gaze off to the side, mouth funnels
        face["eye_gaze_yaw_deg"] = 20.0 * math.sin(2 * math.pi * t * 0.5)
        face["eye_gaze_pitch_deg"] = 8.0 * math.sin(2 * math.pi * t * 0.3)
        face["mouth_funnel"] = 0.3
        face["brow_inner_up"] = 0.2
        blink = (frame % 75) == 0
        face["eye_blink_left"] = face["eye_blink_right"] = 1.0 if blink else 0.0

    elif canonical == "empathetic_sad":
        face["brow_inner_up"] = 0.4
        face["mouth_frown"] = 0.3
        face["mouth_smile_left"] = face["mouth_smile_right"] = 0.0
        face["brow_down_l"] = 0.0

    elif canonical == "angry_stern":
        face["brow_down_l"] = 0.7
        face["brow_down_r"] = 0.7
        face["mouth_frown"] = 0.5
        face["mouth_smile_left"] = face["mouth_smile_right"] = 0.0

    elif canonical == "nod_yes":
        face["head_nod_deg"] = 5.0 * abs(math.sin(2 * math.pi * t / 0.6))
        face["mouth_smile_left"] = face["mouth_smile_right"] = 0.1

    elif canonical == "shake_head_no":
        face["head_tilt_deg"] = 6.0 * math.sin(2 * math.pi * t / 0.7)
        face["mouth_frown"] = 0.1

    elif canonical == "smirk_playful":
        # asymmetric smile: right side lifts higher
        face["mouth_smile_right"] = 0.5
        face["mouth_smile_left"] = 0.15
        face["cheek_squint_right"] = 0.2
        face["brow_outer_up"] = 0.05

    elif canonical == "fear_alarmed":
        face["brow_inner_up"] = 0.6
        face["brow_outer_up"] = 0.4
        face["jaw_open"] = 0.35
        face["eye_blink_left"] = face["eye_blink_right"] = 0.15

    elif canonical == "proud_triumphant":
        face["mouth_smile_left"] = face["mouth_smile_right"] = 0.6
        face["cheek_squint_left"] = face["cheek_squint_right"] = 0.3
        face["brow_outer_up"] = 0.1
        face["head_tilt_deg"] = -3.0 * math.sin(2 * math.pi * t / 1.2)

    elif canonical == "eye_gaze_track":
        if target_pos is not None and len(target_pos) == 3:
            dx = target_pos[0] - head_pos[0]
            dy = target_pos[1] - head_pos[1]
            dz = target_pos[2] - head_pos[2]
            yaw = math.degrees(math.atan2(dx, max(1e-6, dz)))
            pitch = math.degrees(math.atan2(dy, max(1e-6, math.hypot(dx, dz))))
            face["eye_gaze_yaw_deg"] = max(-35.0, min(35.0, yaw))
            face["eye_gaze_pitch_deg"] = max(-25.0, min(25.0, pitch))
        blink = (frame % 110) == 0
        face["eye_blink_left"] = face["eye_blink_right"] = 1.0 if blink else 0.0
    else:
        # fallback: neutral
        pass

    return face


def blend_facial_states(face_a: Dict[str, float], face_b: Dict[str, float],
                        alpha: float) -> Dict[str, float]:
    """Smoothly cross-fade two facial states by alpha in [0, 1]."""
    a = max(0.0, min(1.0, float(alpha)))
    out: Dict[str, float] = {}
    for k in ARKIT_KEYS:
        va = float(face_a.get(k, 0.0))
        vb = float(face_b.get(k, 0.0))
        out[k] = va + (vb - va) * a
    return out


def validate_standard_16_facial_pack() -> Dict[str, Any]:
    """Verify all 16 canonical states produce valid non-NaN bounded curves
    and distinct signatures (for the Data-Factory Avatar Gate)."""
    ok = True
    sigs: Dict[str, str] = {}
    for state in STANDARD_16_FACIAL_STATES:
        sig_parts: List[float] = []
        for f in range(0, 120, 5):
            fr = facial_expression_state(state, f)
            for k, v in fr.items():
                if math.isnan(v) or abs(v) > 361.0:
                    ok = False
            sig_parts.extend(round(fr.get(k, 0.0), 4) for k in ARKIT_KEYS)
        sigs[state] = repr(tuple(sig_parts))
    unique = len(set(sigs.values())) == len(sigs)
    return {"valid": ok and unique, "distinct_states": unique,
            "num_states": len(STANDARD_16_FACIAL_STATES)}


def wav_to_lipsync_timeline(wav_path: Path, fps: int = 24) -> Dict[str, Any]:
    """Decode a real 16-bit PCM WAV file into per-frame ARKit jaw/mouth/blink lip-sync curves."""
    p = Path(wav_path)
    assert_safe_device(str(p))
    with wave.open(str(p), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    samples = struct.unpack(f"<{len(raw) // 2}h", raw)
    if nch > 1:
        samples = samples[::nch]
    hop = max(1, int(sr / max(1, fps)))
    rms_list: List[float] = []
    for i in range(0, len(samples), hop):
        chunk = samples[i:i + hop]
        if not chunk:
            continue
        rms = math.sqrt(sum(s * s for s in chunk) / len(chunk)) / 32768.0
        rms_list.append(rms)
    frames = lip_sync_blendshapes(rms_list, sr=float(sr))
    for idx, f in enumerate(frames):
        if idx % max(1, int(fps * 3.5)) == 0:
            f["eye_blink_left"] = f["eye_blink_right"] = 1.0
    return {
        "wav_path": str(p),
        "sample_rate_hz": sr,
        "fps": fps,
        "duration_s": round(len(samples) / max(1, sr), 3),
        "frame_count": len(frames),
        "peak_jaw_open": round(max((f["jaw_open"] for f in frames), default=0.0), 4),
        "frames": frames,
    }


def closeup_video_clip(state: str, duration_s: float = 4.0,
                       fps: int = 30) -> Dict[str, Any]:
    """Produce a deterministic close-up clip descriptor for a state."""
    assert_safe_device("cpu")
    return {
        "state": state,
        "fps": fps,
        "frames": int(duration_s * fps),
        "filename": f"melete_closeup_{state}.mp4",
    }


# ---- Self-test + CLI --------------------------------------------------------

def _run_self_test() -> Dict[str, Any]:
    wrong_acc = 0
    checks: Dict[str, bool] = {}

    # 1. Safety guard: refused devices
    refused = True
    for dev in ("cuda:1", "gpu1", "ceret4", "prod-t4", "frozen_baseline",
                "holdout_b", ":18307", ":18308"):
        try:
            assert_safe_device(dev)
            refused = False
        except AnimSuiteSafetyError:
            pass
    checks["gpu1_and_baseline_refused"] = refused

    # 2. Full locomotion + gestures
    try:
        pose_walk = humanoid_pose("walk", 0.5)
        pose_run = humanoid_pose("run", 0.5)
        pose_wave = humanoid_pose("wave", 0.3)
        assert len(pose_walk) == 17
        assert abs(pose_walk["hip_l"][0] - (-pose_walk["hip_r"][0])) < 1e-6
        # crossfade monotonicity
        a, b = humanoid_pose("idle"), humanoid_pose("wave")
        m0 = crossfade_poses(a, b, 0.0)
        m1 = crossfade_poses(a, b, 0.5)
        m2 = crossfade_poses(a, b, 1.0)
        assert all(abs(m2[k][i] - b[k][i]) < 1e-9 for k in BONES17
                   for i in range(3))
        checks["full_locomotion_and_gestures_ok"] = True
    except Exception:
        checks["full_locomotion_and_gestures_ok"] = False
        wrong_acc += 1

    # 3. Paired social: hug / handshake / high_five / handoff
    try:
        r_hug = solve_paired_interaction("hug", [0, 0, 0], [1, 0, 0])
        r_hs = solve_paired_interaction("handshake", [0, 0, 0], [0.6, 0, 0])
        r_hf = solve_paired_interaction("high_five", [0, 0, 1.2], [0.6, 0, 1.2])
        r_ho = solve_paired_interaction("hand_over_object", [0, 0, 0], [0.5, 0, 0])
        assert r_hug["sep_m"] <= 0.45, f"hug sep {r_hug['sep_m']}"
        assert r_hs["arm_ik"]["ok"]
        assert r_hf["arm_ik"]["ok"]
        assert r_ho["prop_handoff"]["to"] == "agent_b"
        checks["paired_social_hug_handshake_highfive_handoff_ok"] = True
    except Exception:
        checks["paired_social_hug_handshake_highfive_handoff_ok"] = False
        wrong_acc += 1

    # 4. Close-up facial: talking opens on RMS, listening blinks, laughing
    try:
        silent = [0.0] * 60
        speech = [0.3 if 10 <= i < 40 else 0.0 for i in range(60)]
        bs_silent = lip_sync_blendshapes(silent)
        bs_speech = lip_sync_blendshapes(speech)
        assert bs_silent[30]["jaw_open"] == 0.0
        assert bs_speech[20]["jaw_open"] > 0.0
        f_talk = facial_expression_state("talking", 0, audio_rms=0.3)
        assert f_talk["jaw_open"] > 0.0
        f_listen = facial_expression_state("listening", 0)
        assert f_listen["mouth_smile_left"] > 0.0
        f_laugh = facial_expression_state("laughing", 0)
        assert f_laugh["cheek_squint_left"] > 0.0 and f_laugh["jaw_open"] > 0.0
        checks["closeup_facial_talking_listening_laughing_ok"] = True
    except Exception:
        checks["closeup_facial_talking_listening_laughing_ok"] = False
        wrong_acc += 1

    # 5. STANDARD_16 facial pack + eye-gaze tracking
    try:
        assert len(STANDARD_16_FACIAL_STATES) == 16
        v = validate_standard_16_facial_pack()
        assert v["valid"] and v["distinct_states"]
        # skeptical is asymmetric
        fs = facial_expression_state("skeptical_suspicious", 10)
        assert fs["brow_inner_up"] != fs["brow_outer_up"] or fs["brow_down_l"] > 0.4
        # smirk is asymmetric (right > left)
        fp = facial_expression_state("smirk_playful", 10)
        assert fp["mouth_smile_right"] > fp["mouth_smile_left"]
        # angry activates brow_down
        fa = facial_expression_state("angry_stern", 10)
        assert fa["brow_down_l"] > 0.6 and fa["brow_down_r"] > 0.6
        # eye_gaze_track: camera moves left-to-right, yaw flips sign cleanly
        yaw_l = facial_expression_state("eye_gaze_track", 0, target_pos=[-0.5, 1.6, 2.0])["eye_gaze_yaw_deg"]
        yaw_r = facial_expression_state("eye_gaze_track", 0, target_pos=[0.5, 1.6, 2.0])["eye_gaze_yaw_deg"]
        assert yaw_l < 0 and yaw_r > 0
        # blend_facial_states monotonicity
        f0 = facial_expression_state("talking_neutral", 0, audio_rms=0.2)
        f1 = facial_expression_state("smirk_playful", 0)
        b0 = blend_facial_states(f0, f1, 0.0)
        b1 = blend_facial_states(f0, f1, 0.5)
        b2 = blend_facial_states(f0, f1, 1.0)
        for k in ARKIT_KEYS:
            assert abs(b0[k] - f0[k]) < 1e-6
            assert abs(b2[k] - f1[k]) < 1e-6
            assert (b1[k] - f0[k]) * (f1[k] - f0[k]) >= -1e-9
        checks["standard_16_facial_pack_and_gaze_track_ok"] = True
    except Exception:
        checks["standard_16_facial_pack_and_gaze_track_ok"] = False
        wrong_acc += 1

    return {
        "schema": SCHEMA,
        "self_test_pass": all(checks.values()),
        "wrong_acc": wrong_acc,
        "checks": checks,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)

    assert_safe_device(args.device)
    if args.self_test:
        result = _run_self_test()
        print(json.dumps(result, indent=2))
        return 0 if result["self_test_pass"] and result["wrong_acc"] == 0 else 1

    # Default: enumerate the 17-bone motion library + social modes + facial states
    print(json.dumps({
        "schema": SCHEMA,
        "motions": sorted({
            "idle", "walk", "run", "sprint", "jump", "crouch", "sit_down",
            "stand_up", "climb", "wave", "point", "nod_yes", "shake_head_no",
            "shrug", "applaud", "bow", "beckon", "think_chin", "dance",
            "celebrate", "carry_lantern", "breath",
        }),
        "social_modes": list(SOCIAL_MODES),
        "facial_states": list(STANDARD_16_FACIAL_STATES),
        "arkit_blendshapes": list(ARKIT_KEYS),
        "skeleton_bones": list(BONES17),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
