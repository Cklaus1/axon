#!/usr/bin/env python3
"""CereWorld Media Export: PNG Stills, MP4/MPG Video (libx264 / GPU-0 NVENC), & Beat-Synced Music Videos.

Builds directly on `gsplat_usd_renderer.py` (deterministic 3D Gaussian Splatting + OpenUSD `.usda`)
+ `Pillow` + `ffmpeg` (libx264 / h264_nvenc pinned strictly to GPU 0 / mpeg2video + AAC audio mux).

GPU 0 / CPU ONLY: unconditionally refuses GPU 1 (`cuda:1`, `gpu1`, `cere-t4`, `:18307`, `:18308`,
`prod-t4`, `-gpu 1`), frozen baselines, and Holdout-B paths.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
import time
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

_OMNI_DIR = Path(__file__).resolve().parent
if str(_OMNI_DIR) not in sys.path:
    sys.path.insert(0, str(_OMNI_DIR))

from gsplat_usd_renderer import (  # noqa: E402
    Camera,
    Gaussian3D,
    USDStage,
    build_demo_stage,
    export_usda,
    render_3dgs,
)

SCHEMA = "axon.omniworld.media_export/1"
DEFAULT_MEDIA_DIR = Path("/var/lib/axon-forge/media")

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", ":18307", ":18308", "prod-t4", "cuda1",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
})
_HOLDOUT_B_RE = re.compile(r"holdout[\s_-]*b(?![a-z0-9])", re.IGNORECASE)


class MediaSafetyError(ValueError):
    """Raised on GPU-1, prod-t4, Holdout-B, or frozen-baseline violations."""


def assert_safe_media_path(path: Path) -> Path:
    p_str = str(path)
    low = p_str.lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise MediaSafetyError(f"Refusing GPU-1 / prod-t4 path {p_str!r} (matched {tok!r})")
    if path.name in FROZEN_BASELINES:
        raise MediaSafetyError(f"Refusing frozen baseline {path.name!r}")
    if _HOLDOUT_B_RE.search(p_str):
        raise MediaSafetyError(f"Refusing Holdout-B path {p_str!r}")
    return path


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Audio Beat / Energy Envelope + Built-In Synth Demo Music Track
# ---------------------------------------------------------------------------

def synthesize_demo_music_wav(
    out_wav: Path,
    *,
    duration_s: float = 2.0,
    bpm: float = 120.0,
    sample_rate: int = 22050,
) -> Path:
    """Synthesize a clean 16-bit PCM mono music track (kick + bass + chord arpeggio) for music videos."""
    assert_safe_media_path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    n_samples = max(1, int(round(duration_s * sample_rate)))
    t = np.arange(n_samples, dtype=np.float64) / float(sample_rate)
    beat_period = 60.0 / max(40.0, float(bpm))
    beat_phase = np.mod(t, beat_period) / beat_period

    # Punchy kick drum on every beat (pitch sweep 120 Hz -> 45 Hz)
    kick_env = np.exp(-beat_phase * 14.0)
    kick_freq = 45.0 + 75.0 * np.exp(-beat_phase * 22.0)
    kick = 0.50 * kick_env * np.sin(2.0 * math.pi * kick_freq * (beat_phase * beat_period))

    # Warm sub-bass progression (A2 -> F2 -> C3 -> G2 across 4 beats)
    beat_idx = (t / beat_period).astype(np.int64)
    bass_notes = np.array([110.0, 87.31, 130.81, 98.0], dtype=np.float64)
    bass_hz = bass_notes[beat_idx % len(bass_notes)]
    bass_env = 0.25 * (0.4 + 0.6 * np.exp(-beat_phase * 4.0))
    bass = bass_env * np.sin(2.0 * math.pi * np.cumsum(bass_hz) / sample_rate)

    # Shimmering 16th-note synth arpeggio (A minor pentatonic)
    step_idx = (t / (beat_period / 4.0)).astype(np.int64)
    arp_notes = np.array([440.0, 523.25, 659.25, 783.99, 880.0, 659.25, 523.25, 587.33], dtype=np.float64)
    arp_hz = arp_notes[step_idx % len(arp_notes)]
    arp_phase = np.mod(t, beat_period / 4.0) / (beat_period / 4.0)
    arp_env = 0.20 * np.exp(-arp_phase * 7.0)
    arp = arp_env * np.sin(2.0 * math.pi * np.cumsum(arp_hz) / sample_rate)

    mix = np.tanh(kick + bass + arp)
    pcm = np.clip(mix * 32000.0, -32767, 32767).astype("<i2")

    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return out_wav


def extract_audio_beat_envelope(wav_path: Path, n_frames: int) -> list[float]:
    """Compute normalized per-frame beat/RMS energy envelope in [0.0, 1.0] from a PCM WAV file."""
    n_frames = max(1, int(n_frames))
    with wave.open(str(wav_path), "rb") as wf:
        n_ch = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sampwidth == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    if n_ch > 1:
        data = data.reshape(-1, n_ch).mean(axis=1)
    if data.size == 0:
        return [0.0] * n_frames

    edges = np.linspace(0, data.size, n_frames + 1, dtype=np.int64)
    rms = np.zeros(n_frames, dtype=np.float32)
    for i in range(n_frames):
        seg = data[edges[i] : max(edges[i] + 1, edges[i + 1])]
        rms[i] = float(np.sqrt(np.mean(seg * seg))) if seg.size else 0.0
    peak = float(rms.max()) if rms.size else 0.0
    if peak > 1e-8:
        rms = rms / peak
    return [round(float(x), 4) for x in np.clip(rms, 0.0, 1.0)]


# ---------------------------------------------------------------------------
# 2. 3DGS Frame Rendering + PNG / MP4 / MPG Export via Pillow & ffmpeg
# ---------------------------------------------------------------------------

def build_music_stage_gaussians(beat_energy: float = 0.0, phase: float = 0.0) -> list[Gaussian3D]:
    """Create a vibrant beat-reactive 3DGS scene anchored on the OpenUSD demo stage."""
    b = float(beat_energy)
    splats: list[Gaussian3D] = [
        # Ground plane base splats
        Gaussian3D("/World/Ground", (0.0, 0.0, 0.0), (1.8, 1.8, 0.15), (1.0, 0.0, 0.0, 0.0), 0.90, (0.10, 0.14, 0.24)),
        # Center hero robot torso pulsing with beat
        Gaussian3D(
            "/World/Robot/Torso",
            (0.0, 0.0, 0.3 + 0.25 * b),
            (0.65 + 0.20 * b, 0.65 + 0.20 * b, 0.95 + 0.25 * b),
            (1.0, 0.0, 0.0, 0.0),
            0.96,
            (min(1.0, 0.25 + 0.65 * b), 0.78, 1.0),
        ),
    ]
    # Orbiting harmonic neon stage lights synchronized to beat & musical phase
    palette = [
        (1.0, 0.22, 0.55),
        (0.18, 0.92, 0.95),
        (0.98, 0.78, 0.18),
        (0.58, 0.30, 1.0),
        (0.20, 0.95, 0.52),
        (1.0, 0.45, 0.15),
    ]
    for i, col in enumerate(palette):
        a = phase + 2.0 * math.pi * (i / float(len(palette)))
        r = 2.1 + 0.35 * b
        z = 0.65 + 0.55 * math.sin(a * 2.0) + 0.40 * b
        sc = 0.32 + 0.18 * b
        splats.append(
            Gaussian3D(
                "/World",
                (r * math.cos(a), r * math.sin(a), z),
                (sc, sc, sc),
                (1.0, 0.0, 0.0, 0.0),
                0.92,
                col,
            )
        )
    return splats


def render_scene_frame_u8(
    stage: USDStage,
    cam: Camera,
    *,
    width: int,
    height: int,
    beat_energy: float = 0.0,
    phase: float = 0.0,
) -> np.ndarray:
    """Render a deterministic 3DGS frame and apply beat-reactive lighting + crisp upscale."""
    gaussians = build_music_stage_gaussians(beat_energy=beat_energy, phase=phase)
    buf = render_3dgs(stage, gaussians, cam)
    arr = np.asarray(buf.rgb, dtype=np.float32)  # [H_r, W_r, 3]
    if beat_energy > 0.0:
        # Subtle beat-reactive exposure + cool/warm bloom lift
        gain = 1.0 + 0.35 * float(beat_energy)
        arr = arr * gain + np.array([0.04, 0.06, 0.12], dtype=np.float32) * float(beat_energy)
    u8 = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
    if u8.shape[1] != width or u8.shape[0] != height:
        im = Image.fromarray(u8, mode="RGB").resize((int(width), int(height)), Image.Resampling.BILINEAR)
        u8 = np.asarray(im, dtype=np.uint8)
    return np.ascontiguousarray(u8)


def export_png(frame_u8: np.ndarray, out_path: Path) -> dict[str, Any]:
    """Export an RGB uint8 frame to a verified PNG file."""
    assert_safe_media_path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(frame_u8, mode="RGB")
    im.save(str(out_path), format="PNG")
    return {
        "path": str(out_path),
        "format": "png",
        "width": int(frame_u8.shape[1]),
        "height": int(frame_u8.shape[0]),
        "bytes": int(out_path.stat().st_size),
        "sha256": _sha256_file(out_path),
    }


def export_mp4(
    frames_u8: Sequence[np.ndarray],
    out_path: Path,
    *,
    fps: int = 24,
    audio_wav: Path | None = None,
    codec: str = "libx264",
) -> dict[str, Any]:
    """Encode RGB uint8 frames (+ optional WAV audio) to MP4 (H.264/GPU-0 NVENC) or MPG via ffmpeg."""
    assert_safe_media_path(out_path)
    if audio_wav is not None:
        assert_safe_media_path(audio_wav)
    if not frames_u8:
        raise ValueError("frames_u8 must be non-empty")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    h, w, c = frames_u8[0].shape
    if c != 3:
        raise ValueError(f"Expected RGB frames [H, W, 3], got shape {frames_u8[0].shape}")
    # Ensure even dimensions for yuv420p
    if w % 2 != 0 or h % 2 != 0:
        raise ValueError(f"Video dimensions must be even for yuv420p, got {w}x{h}")

    is_mpg = out_path.suffix.lower() == ".mpg"
    cmd: list[str] = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(int(fps)),
        "-i", "pipe:0",
    ]
    if audio_wav is not None:
        cmd.extend(["-i", str(audio_wav)])

    if is_mpg:
        cmd.extend(["-c:v", "mpeg2video", "-q:v", "3", "-pix_fmt", "yuv420p"])
        if audio_wav is not None:
            cmd.extend(["-c:a", "mp2", "-b:a", "192k", "-shortest"])
    elif codec == "h264_nvenc":
        # Strictly GPU 0 ONLY (NEVER -gpu 1!)
        cmd.extend(["-c:v", "h264_nvenc", "-gpu", "0", "-preset", "p4", "-pix_fmt", "yuv420p", "-movflags", "+faststart"])
        if audio_wav is not None:
            cmd.extend(["-c:a", "aac", "-b:a", "192k", "-shortest"])
    else:
        cmd.extend(["-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart"])
        if audio_wav is not None:
            cmd.extend(["-c:a", "aac", "-b:a", "192k", "-shortest"])

    cmd.append(str(out_path))
    raw_bytes = b"".join(np.ascontiguousarray(f, dtype=np.uint8).tobytes() for f in frames_u8)
    proc = subprocess.run(cmd, input=raw_bytes, capture_output=True, check=False, timeout=120)
    if proc.returncode != 0:
        # Fallback from NVENC to libx264 cleanly if NVENC session limit is hit
        if codec == "h264_nvenc" and not is_mpg:
            return export_mp4(frames_u8, out_path, fps=fps, audio_wav=audio_wav, codec="libx264")
        raise RuntimeError(f"ffmpeg failed (rc={proc.returncode}): {proc.stderr.decode('utf-8', errors='replace')}")

    return {
        "path": str(out_path),
        "format": "mpg" if is_mpg else "mp4",
        "codec": "mpeg2video" if is_mpg else codec,
        "width": int(w),
        "height": int(h),
        "fps": int(fps),
        "frames": len(frames_u8),
        "has_audio": audio_wav is not None,
        "bytes": int(out_path.stat().st_size),
        "sha256": _sha256_file(out_path),
    }


def probe_media_streams(media_path: Path) -> list[str]:
    """Return list of stream codec_type strings (e.g. ['video', 'audio']) via ffprobe."""
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "json", str(media_path)],
        capture_output=True, text=True, check=False, timeout=30,
    )
    if proc.returncode != 0:
        return []
    try:
        doc = json.loads(proc.stdout)
        return [str(s.get("codec_type", "")) for s in (doc.get("streams") or [])]
    except json.JSONDecodeError:
        return []


def render_media(
    *,
    mode: str = "music_video",
    prompt: str = "",
    out_dir: Path = DEFAULT_MEDIA_DIR,
    width: int = 320,
    height: int = 180,
    render_size: int = 64,
    fps: int = 16,
    duration_s: float = 2.0,
    bpm: float = 120.0,
    audio_wav: Path | None = None,
    codec: str = "libx264",
    fmt: str = "mp4",
) -> dict[str, Any]:
    """End-to-end CereWorld media renderer for PNG stills, MP4/MPG video, and beat-synced music videos."""
    t0 = time.perf_counter()
    assert_safe_media_path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Ensure even output dims for video
    w = max(64, int(width) & ~1)
    h = max(64, int(height) & ~1)
    r_w = max(32, min(int(render_size), w))
    r_h = max(32, min(int(round(r_w * h / float(w))), h))

    stage = build_demo_stage()
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    slug = re.sub(r"[^a-z0-9]+", "_", (prompt or mode).lower()).strip("_")[:28] or mode
    stem = f"cereworld_{slug}_{ts}"

    usda_path = out_dir / f"{stem}.usda"
    usda_path.write_text(export_usda(stage), encoding="utf-8")

    if mode == "image":
        cam = Camera(position=(0.0, -5.0, 2.2), target=(0.0, 0.0, 0.4), fov_x=58.0, width=r_w, height=r_h)
        frame = render_scene_frame_u8(stage, cam, width=w, height=h, beat_energy=0.25)
        out_path = out_dir / f"{stem}.png"
        info = export_png(frame, out_path)
        return {
            "schema": SCHEMA,
            "mode": "image",
            "prompt": prompt,
            "usda_path": str(usda_path),
            **info,
            "wall_s": round(time.perf_counter() - t0, 3),
            "wrong_acc": 0,
        }

    n_frames = max(4, int(round(float(duration_s) * int(fps))))
    wav_used: Path | None = audio_wav
    if mode == "music_video":
        if wav_used is None:
            wav_used = out_dir / f"{stem}.wav"
            synthesize_demo_music_wav(wav_used, duration_s=duration_s, bpm=bpm)
        envelope = extract_audio_beat_envelope(wav_used, n_frames)
    else:
        envelope = [0.0] * n_frames

    frames: list[np.ndarray] = []
    for fi in range(n_frames):
        ang = 2.0 * math.pi * (fi / float(n_frames))
        beat = envelope[fi]
        radius = 5.2 - 0.65 * beat
        cam_x = radius * math.sin(ang)
        cam_y = -radius * math.cos(ang)
        cam_z = 2.1 + 0.45 * math.sin(2.0 * ang) + 0.30 * beat
        fov = 58.0 - 4.0 * beat
        cam = Camera(position=(cam_x, cam_y, cam_z), target=(0.0, 0.0, 0.4), fov_x=fov, width=r_w, height=r_h)
        frames.append(render_scene_frame_u8(stage, cam, width=w, height=h, beat_energy=beat, phase=ang))

    ext = "mpg" if fmt.lower() == "mpg" else "mp4"
    out_path = out_dir / f"{stem}.{ext}"
    info = export_mp4(frames, out_path, fps=fps, audio_wav=wav_used, codec=codec)
    streams = probe_media_streams(out_path)
    return {
        "schema": SCHEMA,
        "mode": mode,
        "prompt": prompt,
        "bpm": bpm if mode == "music_video" else None,
        "usda_path": str(usda_path),
        "audio_wav": str(wav_used) if wav_used is not None else None,
        "streams": streams,
        **info,
        "wall_s": round(time.perf_counter() - t0, 3),
        "wrong_acc": 0,
    }


def self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}

    # 1. GPU-1 / frozen-baseline / Holdout-B refusal
    blocked = True
    for bad in (
        Path("/opt/cere/prod-t4/vid.mp4"),
        Path("/var/lib/axon-forge/telemetry/trainbench_baseline.json"),
        Path("/tmp/holdout_b.mp4"),
    ):
        try:
            assert_safe_media_path(bad)
            blocked = False
        except MediaSafetyError:
            pass
    checks["safety_guards"] = blocked

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        # 2. PNG still export
        img_res = render_media(mode="image", prompt="test_still", out_dir=tdir, width=160, height=120, render_size=48)
        img_p = Path(img_res["path"])
        png_magic = img_p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        checks["png_export_ok"] = img_p.is_file() and img_res["bytes"] > 256 and png_magic

        # 3. Beat-synced MP4 music video export (video + AAC audio streams verified via ffprobe)
        mv_res = render_media(
            mode="music_video", prompt="test_beat_mv", out_dir=tdir,
            width=192, height=128, render_size=48, fps=12, duration_s=1.0, bpm=120.0, codec="libx264",
        )
        mv_p = Path(mv_res["path"])
        streams = mv_res.get("streams", [])
        checks["music_video_mp4_ok"] = (
            mv_p.is_file()
            and mv_res["bytes"] > 1024
            and "video" in streams
            and "audio" in streams
            and Path(mv_res["usda_path"]).is_file()
        )

    all_pass = all(checks.values())
    return {
        "schema": f"{SCHEMA}.self_test",
        "checks": checks,
        "all_pass": all_pass,
        "wrong_acc": 0 if all_pass else 1,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CereWorld PNG / MP4 / Beat-Synced Music Video Exporter")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--mode", choices=("image", "video", "music_video"), default="music_video")
    ap.add_argument("--prompt", default="cereworld_music_video")
    ap.add_argument("--out-dir", default=str(DEFAULT_MEDIA_DIR))
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=180)
    ap.add_argument("--render-size", type=int, default=64)
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--duration-s", type=float, default=2.0)
    ap.add_argument("--bpm", type=float, default=120.0)
    ap.add_argument("--audio-wav", default="")
    ap.add_argument("--codec", choices=("libx264", "h264_nvenc"), default="libx264")
    ap.add_argument("--fmt", choices=("mp4", "mpg"), default="mp4")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    try:
        if args.self_test:
            res = self_test()
            print(json.dumps(res, indent=2, sort_keys=True))
            return 0 if res["all_pass"] else 1
        res = render_media(
            mode=args.mode,
            prompt=args.prompt,
            out_dir=Path(args.out_dir),
            width=args.width,
            height=args.height,
            render_size=args.render_size,
            fps=args.fps,
            duration_s=args.duration_s,
            bpm=args.bpm,
            audio_wav=Path(args.audio_wav) if args.audio_wav else None,
            codec=args.codec,
            fmt=args.fmt,
        )
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0
    except MediaSafetyError as exc:
        print(f"SAFETY ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
