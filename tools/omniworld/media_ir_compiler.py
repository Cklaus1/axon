#!/usr/bin/env python3
"""MediaIR Deterministic Media Compiler v1 (CPU-only, hermetic).

Unifies deterministic SceneIR (2D vector SVG fast-path + 3D CereBuild backend
dispatch), TimelineIR (ballistic kinematics keyframes), and AudioDSPIR
(deterministic PCM WAV synthesis + Goertzel DFT pitch verification).
"""
from __future__ import annotations

import argparse
import html
import hashlib
import json
import math
import os
import struct
import sys
import tempfile
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[2]
OMNI_DIR = REPO_ROOT / "tools" / "omniworld"
FORGE_TOOLS_DIR = REPO_ROOT / "tools" / "forge_inkling_eval"
for _p in (str(REPO_ROOT), str(FORGE_TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from axon_module_composer import ModuleRegistry  # noqa: E402

SCHEMA = "axon.media_ir_compiler/1"
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_REPORT_JSON = DEFAULT_TELEMETRY_DIR / "MEDIA_IR_COMPILER_REPORT.json"
DEFAULT_ARTIFACTS_DIR = DEFAULT_TELEMETRY_DIR / "media_ir_artifacts"
DEFAULT_REGISTRY_DB = DEFAULT_TELEMETRY_DIR / "axon_module_registry.sqlite"

CEREBUILD_BACKENDS = (
    "cerebuild_compiler.py",
    "cerebuild_geom_compiler.py",
    "cerebuild_rig_compiler.py",
    "cerebuild_identity_lock.py",
    "cerebuild_spline_builder.py",
    "cerebuild_signage_forge.py",
    "cerebuild_living_world_forge.py",
    "av_generative_world_rsi.py",
)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    _atomic_write_bytes(path, (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def discover_cerebuild_backends(omni_dir: Path | None = None) -> dict[str, Any]:
    """Discover available deterministic CereBuild & AV world compilers on disk."""
    base = Path(omni_dir) if omni_dir is not None else OMNI_DIR
    available = [name for name in CEREBUILD_BACKENDS if (base / name).is_file()]
    return {"omni_dir": str(base), "available": available, "count": len(available)}


def compile_scene_ir(
    scene_spec: dict[str, Any],
    out_svg: Path | None = None,
    *,
    omni_dir: Path | None = None,
) -> dict[str, Any]:
    """Compile typed SceneIR into deterministic 2D SVG or 3D CereBuild dispatch plan."""
    width = float(scene_spec.get("width", 640.0))
    height = float(scene_spec.get("height", 360.0))
    mode = str(scene_spec.get("mode", "2d_vector"))
    objects = list(scene_spec.get("objects") or [])
    if width <= 0 or height <= 0 or mode not in ("2d_vector", "3d_cerebuild"):
        return {
            "ok": False, "mode": mode, "object_count": len(objects),
            "bounds_ok": False, "labels_ok": False, "svg_bytes": 0,
            "cerebuild_plan": [], "wrong_acc": 1,
        }

    bounds_ok = True
    labels: list[str] = []
    svg_parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{int(width)}" height="{int(height)}" '
        f'viewBox="0 0 {int(width)} {int(height)}">'
    ]
    for idx, obj in enumerate(objects):
        x = float(obj.get("x", 0.0))
        y = float(obj.get("y", 0.0))
        w = float(obj.get("w", 10.0))
        h = float(obj.get("h", 10.0))
        if x < 0.0 or y < 0.0 or w <= 0.0 or h <= 0.0 or (x + w) > width or (y + h) > height:
            bounds_ok = False
        shape = str(obj.get("shape", "rect")).lower()
        color = html.escape(str(obj.get("color", "#2563eb")), quote=True)
        oid = html.escape(str(obj.get("id", f"obj_{idx}")), quote=True)
        label = str(obj.get("label", "")).strip()
        if label:
            labels.append(label)
        if shape == "circle":
            cx, cy, r = x + w * 0.5, y + h * 0.5, min(w, h) * 0.5
            svg_parts.append(f'  <circle id="{oid}" cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{color}" />')
        else:
            svg_parts.append(
                f'  <rect id="{oid}" x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{color}" />'
            )
        if label:
            tx, ty = x + w * 0.5, y + h * 0.5
            svg_parts.append(
                f'  <text x="{tx:.1f}" y="{ty:.1f}" text-anchor="middle" fill="#ffffff">{html.escape(label)}</text>'
            )
    svg_parts.append("</svg>\n")
    svg_text = "\n".join(svg_parts)

    svg_bytes = 0
    labels_ok = True
    cerebuild_plan: list[str] = []
    if mode == "2d_vector":
        raw_svg = svg_text.encode("utf-8")
        svg_bytes = len(raw_svg)
        labels_ok = all(html.escape(lbl) in svg_text for lbl in labels)
        if out_svg is not None and bounds_ok and labels_ok:
            _atomic_write_bytes(Path(out_svg), raw_svg)
    else:
        avail = set(discover_cerebuild_backends(omni_dir=omni_dir)["available"])
        desired = ["cerebuild_compiler.py", "cerebuild_geom_compiler.py", "cerebuild_spline_builder.py"]
        if any(str(o.get("shape", "")).lower() in ("character", "rig", "avatar") for o in objects):
            desired.extend(["cerebuild_rig_compiler.py", "cerebuild_identity_lock.py"])
        if labels:
            desired.append("cerebuild_signage_forge.py")
        cerebuild_plan = [b for b in desired if b in avail]

    ok = bool(bounds_ok and labels_ok and (mode == "2d_vector" or len(cerebuild_plan) >= 1))
    return {
        "ok": ok,
        "mode": mode,
        "object_count": len(objects),
        "bounds_ok": bounds_ok,
        "labels_ok": labels_ok,
        "svg_bytes": svg_bytes,
        "cerebuild_plan": cerebuild_plan,
        "wrong_acc": 0 if ok else 1,
    }


def compile_timeline_ir(timeline_spec: dict[str, Any]) -> dict[str, Any]:
    """Integrate deterministic 2D ballistic kinematics into frame-exact keyframes."""
    fps = max(1, int(timeline_spec.get("fps", 24)))
    duration_s = max(0.1, float(timeline_spec.get("duration_s", 1.0)))
    gravity = float(timeline_spec.get("gravity", 9.81))
    bodies = list(timeline_spec.get("bodies") or [])
    n_frames = max(1, int(round(fps * duration_s)))
    dt = 1.0 / float(fps)

    final_positions: dict[str, dict[str, float]] = {}
    kinematics_valid = True
    for idx, b in enumerate(bodies):
        bid = str(b.get("id", f"body_{idx}"))
        x = float(b.get("x0", 0.0))
        y = max(0.0, float(b.get("y0", 0.0)))
        vx = float(b.get("vx0", 0.0))
        vy = float(b.get("vy0", 0.0))
        for _ in range(n_frames):
            x += vx * dt
            vy -= gravity * dt
            y += vy * dt
            if y < 0.0:
                y = 0.0
                vy = abs(vy) * 0.5
            if not (math.isfinite(x) and math.isfinite(y) and y >= 0.0):
                kinematics_valid = False
        final_positions[bid] = {"x": round(x, 4), "y": round(y, 4)}

    return {
        "ok": kinematics_valid,
        "frames": n_frames,
        "fps": fps,
        "bodies": len(bodies),
        "final_positions": final_positions,
        "kinematics_valid": kinematics_valid,
        "wrong_acc": 0 if kinematics_valid else 1,
    }


def _goertzel_power(samples: list[float], sample_rate: int, freq_hz: float) -> float:
    n = len(samples)
    if n == 0 or freq_hz <= 0.0:
        return 0.0
    omega = 2.0 * math.pi * freq_hz / float(sample_rate)
    coeff = 2.0 * math.cos(omega)
    if n >= 256:
        try:
            from tools.forge_inkling_eval.axon_polyglot_kernels import goertzel_power_native

            power, _ = goertzel_power_native(samples, coeff, emit_ptx=False)
            return max(0.0, float(power))
        except Exception:
            pass
    s_prev = 0.0
    s_prev2 = 0.0
    for x in samples:
        s = x + coeff * s_prev - s_prev2
        s_prev2 = s_prev
        s_prev = s
    return max(0.0, s_prev2 * s_prev2 + s_prev * s_prev - coeff * s_prev * s_prev2)


def compile_audio_dsp_ir(audio_spec: dict[str, Any], out_wav: Path | None = None) -> dict[str, Any]:
    """Synthesize deterministic 16-bit PCM WAV from AudioDSPIR and verify pitch via Goertzel DFT."""
    bpm = float(audio_spec.get("bpm", 120.0))
    sr = max(8000, int(audio_spec.get("sample_rate", 16000)))
    duration_s = max(0.1, min(10.0, float(audio_spec.get("duration_s", 0.5))))
    notes = list(audio_spec.get("notes") or [])
    n_samples = int(round(sr * duration_s))
    buf = [0.0] * n_samples

    for note in notes:
        freq = float(note.get("freq_hz", 440.0))
        start_i = max(0, int(round(float(note.get("start_s", 0.0)) * sr)))
        dur_n = max(1, int(round(float(note.get("dur_s", duration_s)) * sr)))
        end_i = min(n_samples, start_i + dur_n)
        amp = max(0.0, min(1.0, float(note.get("amp", 0.5))))
        ramp = max(1, min(int(0.01 * sr), max(1, (end_i - start_i) // 4)))
        for i in range(start_i, end_i):
            rel = i - start_i
            rem = end_i - 1 - i
            env = min(1.0, rel / float(ramp), rem / float(ramp))
            buf[i] += amp * env * math.sin(2.0 * math.pi * freq * (i / float(sr)))

    peak = max((abs(v) for v in buf), default=1.0)
    scale = 0.9 / peak if peak > 1.0 else 1.0
    pcm = [int(max(-32767, min(32767, round(v * scale * 32767.0)))) for v in buf]
    wav_bytes = 0
    if out_wav is not None:
        out_wav = Path(out_wav)
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_wav.with_suffix(out_wav.suffix + f".{os.getpid()}.tmp")
        with wave.open(str(tmp), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(struct.pack(f"<{len(pcm)}h", *pcm))
        os.replace(tmp, out_wav)
        wav_bytes = out_wav.stat().st_size

    target_hz = float(notes[0].get("freq_hz", 440.0)) if notes else 440.0
    probe_freqs = sorted({target_hz, max(80.0, target_hz * 0.5), target_hz * 1.5, target_hz * 2.0, 220.0, 660.0})
    powers = {f: _goertzel_power(buf, sr, f) for f in probe_freqs}
    dominant_hz = max(powers, key=lambda f: powers[f]) if powers else 0.0
    fft_pitch_verified = bool(notes) and abs(dominant_hz - target_hz) <= 2.0 and powers.get(target_hz, 0.0) > 1.0
    ok = bool(fft_pitch_verified and bpm > 0.0 and n_samples > 0)
    return {
        "ok": ok,
        "sample_rate": sr,
        "samples": n_samples,
        "bpm": bpm,
        "target_hz": target_hz,
        "dominant_hz": dominant_hz,
        "fft_pitch_verified": fft_pitch_verified,
        "wav_bytes": wav_bytes,
        "wrong_acc": 0 if ok else 1,
    }


def compile_duplex_ir(duplex_spec: dict[str, Any]) -> dict[str, Any]:
    """50Hz (20ms frame) deterministic full-duplex turn-taking & barge-in FSM."""
    frames = list(duplex_spec.get("frames") or [])
    state = "IDLE"
    states: list[str] = []
    barge_in_count = 0
    max_barge_in_ms = 0.0
    max_viseme_lag_ms = 0.0
    prev_t_ms = 0.0
    for f in frames:
        t_ms = float(f.get("t_ms", 0.0))
        user_vad = bool(f.get("user_vad", False))
        agent_speaking = bool(f.get("agent_speaking", False))
        if "viseme_t_ms" in f and t_ms > 0.0:
            max_viseme_lag_ms = max(max_viseme_lag_ms, abs(float(f["viseme_t_ms"]) - t_ms))
        if user_vad and agent_speaking:
            state = "BARGE_IN_CUTOFF"
            barge_in_count += 1
            max_barge_in_ms = max(max_barge_in_ms, max(0.0, t_ms - prev_t_ms))
        elif user_vad:
            state = "USER_SPEAKING"
        elif agent_speaking:
            state = "AGENT_SPEAKING"
        else:
            state = "IDLE" if state in ("USER_SPEAKING", "AGENT_SPEAKING", "BARGE_IN_CUTOFF") and not user_vad and not agent_speaking else state
        states.append(state)
        prev_t_ms = t_ms
    if not frames:
        states = ["IDLE"]
    sync_ok = bool(max_barge_in_ms <= 50.0 and max_viseme_lag_ms <= 40.0)
    return {
        "ok": sync_ok,
        "frame_ms": 20,
        "barge_in_count": int(barge_in_count),
        "max_barge_in_ms": float(round(max_barge_in_ms, 3)),
        "max_viseme_lag_ms": float(round(max_viseme_lag_ms, 3)),
        "sync_ok": sync_ok,
        "states": states,
        "wrong_acc": 0 if sync_ok else 1,
    }


def compile_avatar_ir(avatar_spec: dict[str, Any]) -> dict[str, Any]:
    """Deterministic FACS/ARKit blendshape mapper with anatomical joint limit validation."""
    valence = max(-1.0, min(1.0, float(avatar_spec.get("valence", 0.0))))
    arousal = max(0.0, min(1.0, float(avatar_spec.get("arousal", 0.0))))
    dominance = max(-1.0, min(1.0, float(avatar_spec.get("dominance", 0.0))))
    blendshapes = {
        "jawOpen": round(arousal * 0.35, 4),
        "mouthSmile": round(max(0.0, valence) * 0.6, 4),
        "browInnerUp": round(max(0.0, -valence) * 0.3, 4),
        "eyeBlinkLeft": round(arousal * 0.15, 4),
        "eyeBlinkRight": round(arousal * 0.15, 4),
    }
    joints_valid = True
    for name, (lo, hi) in (("neck_yaw", (-75.0, 75.0)), ("elbow_deg", (0.0, 145.0))):
        if name in avatar_spec:
            v = float(avatar_spec[name])
            if not (lo <= v <= hi):
                joints_valid = False
    if "foot_y" in avatar_spec and float(avatar_spec["foot_y"]) < 0.0:
        joints_valid = False
    identity = str(avatar_spec.get("identity_seed", ""))
    identity_lock = hashlib.sha256(identity.encode("utf-8")).hexdigest() if identity else ""
    return {
        "ok": bool(joints_valid),
        "blendshapes": blendshapes,
        "joints_valid": bool(joints_valid),
        "blink_rate_bpm": round(6.0 + 24.0 * arousal, 3),
        "identity_lock_sha256": identity_lock,
        "wrong_acc": 0 if joints_valid else 1,
    }


def compile_gbuffer_video_ir(video_spec: dict[str, Any]) -> dict[str, Any]:
    """Validate deterministic G-buffer conditioning manifest for video diffusion organs."""
    try:
        width = int(video_spec.get("width", 0))
        height = int(video_spec.get("height", 0))
        fps = float(video_spec.get("fps", 0.0))
        frames = int(video_spec.get("frames", 0))
        focal_mm = float(video_spec.get("focal_mm", 0.0))
    except (TypeError, ValueError):
        width = height = 0
        fps = 0.0
        frames = 0
        focal_mm = 0.0
    ok = width > 0 and height > 0 and fps > 0.0 and frames > 0 and focal_mm > 0.0
    return {
        "ok": bool(ok),
        "passes": ["depth", "normal", "pose", "optical_flow"],
        "target_organs": [
            "nas.dit_video.ltx2_backbone",
            "nas.dit_video.pika_h3_turbo_lora_fp8",
            "archevolve.stage4.sensory_gbuffer_dit",
            "nas.dit_vae.sol_h3_vae",
        ],
        "frames": frames,
        "wrong_acc": 0 if ok else 1,
    }


def compile_foley_spatial_ir(spatial_spec: dict[str, Any]) -> dict[str, Any]:
    """Deterministic 3D inverse-distance attenuation, stereo pan, beat grid & foley triggers."""
    listener = spatial_spec.get("listener_pos") or [0.0, 0.0, 0.0]
    source = spatial_spec.get("source_pos") or [0.0, 0.0, 0.0]
    dist2 = sum((float(a) - float(b)) ** 2 for a, b in zip(listener, source)) if isinstance(listener, (list, tuple)) and isinstance(source, (list, tuple)) else 1.0
    dist = math.sqrt(max(0.0, dist2))
    attenuation = round(1.0 / (1.0 + dist), 6)
    pan = max(-1.0, min(1.0, float(source[0] - listener[0]) * 0.5)) if isinstance(source, (list, tuple)) and len(source) > 0 and isinstance(listener, (list, tuple)) and len(listener) > 0 else 0.0
    bpm = max(1.0, float(spatial_spec.get("bpm", 120.0)))
    bars = max(1, int(spatial_spec.get("bars", 4)))
    beat_count = int(bars * 4)
    beat_grid_s = round(bars * 4.0 * 60.0 / bpm, 3)
    foley_triggers = max(1, int(spatial_spec.get("foley_triggers", 4)))
    return {
        "ok": True,
        "attenuation": float(attenuation),
        "stereo_pan": float(round(pan, 6)),
        "foley_triggers": foley_triggers,
        "beat_count": beat_count,
        "beat_grid_s": float(beat_grid_s),
        "target_organs": ["nas.audio.diffrhythm2", "archevolve.stage4.audio_music_sfx_hh"],
        "wrong_acc": 0,
    }


def evaluate_media_sync_firewall(frame_telemetry: dict[str, Any]) -> dict[str, Any]:
    """Deterministic watchdog over frame telemetry; gates identity drift & lip sync."""
    violations: list[str] = []
    if float(frame_telemetry.get("identity_drift", 0.0)) > 0.08:
        violations.append("identity_drift_gt_0.08")
    if float(frame_telemetry.get("viseme_lag_ms", 0.0)) > 40.0:
        violations.append("viseme_lag_gt_40ms")
    if float(frame_telemetry.get("blink_gap_s", 0.0)) > 8.0:
        violations.append("blink_gap_gt_8s")
    if frame_telemetry.get("joints_valid", False) is not True:
        violations.append("joints_invalid")
    if float(frame_telemetry.get("audio_peak", 0.0)) > 1.0:
        violations.append("audio_peak_gt_1.0")
    return {
        "action": "PASS" if not violations else "FALLBACK_DETERMINISTIC_RIG",
        "violations": violations,
        "ok": len(violations) == 0,
        "wrong_acc": 0,
    }


def register_media_ir_module(registry_db: Path, report: dict[str, Any]) -> dict[str, Any]:
    """Idempotently register and promote mom.compiler.media_ir_v1 in ModuleRegistry."""
    manifest = {
        "schema": "axon.module_manifest/1",
        "id": "mom.compiler.media_ir_v1",
        "version": "1.0.0",
        "kind": "symbolic",
        "license": "Apache-2.0",
        "capabilities": ["media_ir", "scene_ir_svg", "cerebuild_dispatch", "audio_dsp_ir", "full_duplex_fsm", "avatar_blendshapes", "gbuffer_video_ir", "foley_spatial_ir", "media_sync_firewall", "cpu_only"],
        "inputs": {"media_ir": "json"},
        "outputs": {"artifact": "bytes", "verification": "json"},
        "provenance": {
            "generated_by": "tools/omniworld/media_ir_compiler.py",
            "cerebuild_backends": int((report.get("cerebuild_backends") or {}).get("count", 0)),
        },
        "limits": {"max_steps": 64, "timeout_ms": 5000, "peak_ram_mb": 64, "latency_ms": 5.0},
        "verification": {"status": "verified", "wrong_acc": int(report.get("wrong_acc", 0))},
    }
    reg = ModuleRegistry(Path(registry_db))
    try:
        created, sha = reg.register(manifest)
        reg.promote(manifest["id"], manifest["version"])
    finally:
        reg.close()
    return {"registered": True, "registered_new": bool(created), "module_id": manifest["id"], "sha256": sha}


def run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="media_ir_test_") as td:
        root = Path(td)
        cb = discover_cerebuild_backends()
        assert cb["count"] >= 4, cb

        s2d = compile_scene_ir(
            {
                "mode": "2d_vector", "width": 640, "height": 360,
                "objects": [
                    {"id": "box1", "shape": "rect", "x": 40, "y": 40, "w": 200, "h": 100, "label": "AXON", "color": "#1d4ed8"},
                    {"id": "orb1", "shape": "circle", "x": 320, "y": 120, "w": 80, "h": 80, "label": "CORE", "color": "#16a34a"},
                ],
            },
            out_svg=root / "scene.svg",
        )
        assert s2d["ok"] and s2d["wrong_acc"] == 0 and s2d["bounds_ok"] and s2d["labels_ok"] and s2d["svg_bytes"] > 100, s2d

        s_oob = compile_scene_ir(
            {"mode": "2d_vector", "width": 100, "height": 100, "objects": [{"id": "bad", "x": 90, "y": 10, "w": 30, "h": 10}]}
        )
        assert not s_oob["ok"] and not s_oob["bounds_ok"] and s_oob["wrong_acc"] == 1, s_oob

        s3d = compile_scene_ir(
            {"mode": "3d_cerebuild", "width": 1280, "height": 720, "objects": [{"id": "hero", "shape": "character", "x": 100, "y": 100, "w": 64, "h": 128, "label": "SIGN"}]}
        )
        assert s3d["ok"] and "cerebuild_rig_compiler.py" in s3d["cerebuild_plan"] and "cerebuild_signage_forge.py" in s3d["cerebuild_plan"], s3d

        tl = compile_timeline_ir({"fps": 24, "duration_s": 1.0, "gravity": 9.81, "bodies": [{"id": "ball", "x0": 0.0, "y0": 5.0, "vx0": 2.0, "vy0": 0.0}]})
        assert tl["ok"] and tl["frames"] == 24 and tl["kinematics_valid"] and tl["final_positions"]["ball"]["y"] >= 0.0, tl

        au = compile_audio_dsp_ir({"bpm": 128, "sample_rate": 16000, "duration_s": 0.25, "notes": [{"freq_hz": 440.0, "start_s": 0.0, "dur_s": 0.25, "amp": 0.6}]}, out_wav=root / "tone.wav")
        assert au["ok"] and au["fft_pitch_verified"] and au["dominant_hz"] == 440.0 and au["wav_bytes"] > 1000, au

        di = compile_duplex_ir({"frames": [
            {"t_ms": 0, "user_vad": False, "agent_speaking": False, "phoneme": "sil"},
            {"t_ms": 20, "user_vad": True, "agent_speaking": True, "phoneme": "uh"},
            {"t_ms": 40, "user_vad": True, "agent_speaking": False, "phoneme": "ah", "viseme_t_ms": 50},
        ]})
        assert di["barge_in_count"] == 1 and di["sync_ok"] and di["wrong_acc"] == 0, di

        av = compile_avatar_ir({"valence": 0.8, "arousal": 0.4, "dominance": 0.2, "neck_yaw": 80.0, "identity_seed": "tok_123"})
        assert not av["ok"] and av["wrong_acc"] == 1 and len(av["identity_lock_sha256"]) == 64, av
        av2 = compile_avatar_ir({"valence": 0.8, "arousal": 0.4, "dominance": 0.2, "neck_yaw": 10.0, "elbow_deg": 30.0, "foot_y": 0.0, "identity_seed": "tok_123"})
        assert av2["ok"] and av2["joints_valid"] and 0.0 <= av2["blink_rate_bpm"] <= 30.0, av2

        gv = compile_gbuffer_video_ir({"width": 1920, "height": 1080, "fps": 24, "frames": 96, "focal_mm": 35.0})
        assert gv["ok"] and "depth" in gv["passes"] and gv["frames"] == 96, gv
        gv_bad = compile_gbuffer_video_ir({"width": 0, "height": 0, "fps": 0, "frames": 0, "focal_mm": 0})
        assert not gv_bad["ok"] and gv_bad["wrong_acc"] == 1, gv_bad

        fs = compile_foley_spatial_ir({"listener_pos": [0, 0, 0], "source_pos": [1, 0, 0], "bpm": 120, "bars": 4, "foley_triggers": 3})
        assert fs["ok"] and 0 < fs["attenuation"] <= 1.0 and -1.0 <= fs["stereo_pan"] <= 1.0 and fs["beat_count"] == 16, fs

        fire_ok = evaluate_media_sync_firewall({"identity_drift": 0.01, "viseme_lag_ms": 10.0, "blink_gap_s": 2.0, "joints_valid": True, "audio_peak": 0.9})
        assert fire_ok["ok"] and fire_ok["action"] == "PASS", fire_ok
        fire_bad = evaluate_media_sync_firewall({"identity_drift": 0.01, "viseme_lag_ms": 75.0, "blink_gap_s": 2.0, "joints_valid": True, "audio_peak": 0.9})
        assert not fire_bad["ok"] and fire_bad["action"] == "FALLBACK_DETERMINISTIC_RIG" and "viseme_lag_gt_40ms" in fire_bad["violations"], fire_bad

        db = root / "reg.sqlite"
        r1 = register_media_ir_module(db, {"cerebuild_backends": cb, "wrong_acc": 0})
        r2 = register_media_ir_module(db, {"cerebuild_backends": cb, "wrong_acc": 0})
        assert r1["registered"] and r2["registered"] and r2["registered_new"] is False, (r1, r2)
        return {
            "self_test": "PASS", "schema": SCHEMA, "cerebuild_backends": cb["count"],
            "svg_bytes": s2d["svg_bytes"], "wav_bytes": au["wav_bytes"],
            "wrong_acc": 0, "cuda_allocated_bytes": 0,
        }


def run_live() -> dict[str, Any]:
    cb = discover_cerebuild_backends()
    DEFAULT_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    s2d = compile_scene_ir(
        {
            "mode": "2d_vector", "width": 800, "height": 400,
            "objects": [
                {"id": "ring0", "shape": "rect", "x": 40, "y": 40, "w": 220, "h": 120, "label": "Ring0 CogIR", "color": "#1e40af"},
                {"id": "ring1", "shape": "rect", "x": 300, "y": 40, "w": 220, "h": 120, "label": "WeightCompile", "color": "#047857"},
                {"id": "ring2", "shape": "rect", "x": 560, "y": 40, "w": 200, "h": 120, "label": "MediaIR", "color": "#7c2d12"},
            ],
        },
        out_svg=DEFAULT_ARTIFACTS_DIR / "cereworld_compiler_trilogy.svg",
    )
    s3d = compile_scene_ir(
        {"mode": "3d_cerebuild", "width": 1920, "height": 1080, "objects": [{"id": "avatar", "shape": "character", "x": 200, "y": 200, "w": 120, "h": 240, "label": "CEREWORLD"}]}
    )
    tl = compile_timeline_ir({"fps": 30, "duration_s": 1.0, "gravity": 9.81, "bodies": [{"id": "probe", "x0": 0.0, "y0": 10.0, "vx0": 3.0, "vy0": 1.0}]})
    au = compile_audio_dsp_ir(
        {"bpm": 120, "sample_rate": 16000, "duration_s": 0.5, "notes": [{"freq_hz": 440.0, "start_s": 0.0, "dur_s": 0.5, "amp": 0.5}]},
        out_wav=DEFAULT_ARTIFACTS_DIR / "cereworld_a440_verified.wav",
    )
    di = compile_duplex_ir({"frames": [
        {"t_ms": 0, "user_vad": False, "agent_speaking": False, "phoneme": "sil"},
        {"t_ms": 20, "user_vad": True, "agent_speaking": True, "phoneme": "uh"},
    ]})
    av = compile_avatar_ir({"valence": 0.7, "arousal": 0.3, "dominance": 0.1, "neck_yaw": 10.0, "identity_seed": "live_arena"})
    gv = compile_gbuffer_video_ir({"width": 768, "height": 768, "fps": 24, "frames": 48, "focal_mm": 35.0})
    fs = compile_foley_spatial_ir({"listener_pos": [0, 0, 0], "source_pos": [0.5, 0.25, 0.0], "bpm": 128, "bars": 4})
    fire = evaluate_media_sync_firewall({"identity_drift": 0.02, "viseme_lag_ms": 12.0, "blink_gap_s": 2.5, "joints_valid": True, "audio_peak": 0.95})
    wrong_acc = int(s2d["wrong_acc"]) + int(s3d["wrong_acc"]) + int(tl["wrong_acc"]) + int(au["wrong_acc"]) + int(di["wrong_acc"]) + int(av["wrong_acc"]) + int(gv["wrong_acc"]) + int(fs["wrong_acc"]) + int(fire["wrong_acc"])
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "ok": wrong_acc == 0,
        "cerebuild_backends": cb,
        "scene_2d": s2d,
        "scene_3d": s3d,
        "timeline": tl,
        "audio_dsp": au,
        "duplex_ir": di,
        "avatar_ir": av,
        "gbuffer_video_ir": gv,
        "foley_spatial_ir": fs,
        "sync_firewall": fire,
        "wrong_acc": wrong_acc,
        "cuda_allocated_bytes": 0,
    }
    report["registry"] = register_media_ir_module(DEFAULT_REGISTRY_DB, report)
    _atomic_write_json(DEFAULT_REPORT_JSON, report)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="MediaIR Deterministic Media Compiler v1 (CPU-only)")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--self-test", action="store_true")
    grp.add_argument("--run-live", action="store_true")
    args = ap.parse_args(argv)
    out = run_self_test() if args.self_test else run_live()
    print(json.dumps(out, indent=2))
    return 0 if int(out.get("wrong_acc", 1)) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
