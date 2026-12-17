#!/usr/bin/env python3
"""Multimodal 3D Visual-Geometry Grounding & Native Video Keyframe Extraction Slots.

Two general, fail-open multimodal capability slots for CereWorld & Fusen-Decision:
  1. 3D Visual-Geometry Grounding Slot (`select_best_spatial_vlm`, `analyze_multiview_3d_geometry`):
     - Auto-selects the highest-capability spatial VLM available on MegaPC (preferring
       `qwen2.5vl:32b`, falling back gracefully to `qwen2.5vl:7b` + `gemma-4-E4B-it-GGUF:UD-Q8_K_XL`
       or `gemma4:e4b`).
     - Pure-NumPy + PIL multi-view 3D geometry analyzer (<60 ms): Hann-windowed 2D FFT phase
       correlation, multi-scale radial zoom matching (0.86..1.15), 3x3 spatial-grid block flow
       (separating foreground lower-band parallax from background upper-band flow to distinguish
       pure rotation vs. lateral strafe vs. forward/backward translation), radial FOE divergence,
       and cumulative 2D camera pose trajectory [(x_rel, y_rel, yaw_deg), ...].
  2. Native Video Keyframe Extraction Slot (`probe_video_metadata`, `extract_video_keyframes`,
     `resolve_video_mme_keyframes`):
     - Uses real `/usr/bin/ffprobe` + `/usr/bin/ffmpeg` for hybrid uniform-temporal + scene-change
       keyframe extraction (always covering start, middle, and final 5% of video), resizing cleanly
       and returning OpenAI `image_url` base64 JPEG blocks with `MM:SS` timeline captions.

Zero external Python dependencies beyond stdlib + `numpy` + `PIL`. Fail-open on all runtime paths.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

SCHEMA = "axon.multimodal_3d_video_slots/1"

_VLM_CACHE_LOCK = threading.Lock()
_VLM_TAGS_CACHE: dict[str, tuple[float, list[str]]] = {}

DEFAULT_VIDEO_MME_DIR = "/var/lib/axon-forge/eval_datasets/decision_v1/video_mme_videos"


# ---------------------------------------------------------------------------
# 1. Auto-Select Best 3D / Spatial VLM on MegaPC Sidecar
# ---------------------------------------------------------------------------

def _fetch_ollama_tags(megapc_url: str, timeout_s: float = 3.0) -> list[str]:
    url = f"{megapc_url.rstrip('/')}/api/tags"
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [str(m.get("name") or "") for m in (data.get("models") or []) if m.get("name")]


def select_best_spatial_vlm(
    megapc_url: str,
    fallback: str = "qwen2.5vl:7b",
    cache_ttl_s: float = 60.0,
    *,
    available_override: list[str] | None = None,
) -> dict[str, Any]:
    """Select the strongest available spatial VLM pair (primary + secondary eye) on MegaPC."""
    if available_override is not None:
        avail = [str(x) for x in available_override if x]
    else:
        key = megapc_url.rstrip("/")
        now = time.monotonic()
        cached: list[str] | None = None
        with _VLM_CACHE_LOCK:
            entry = _VLM_TAGS_CACHE.get(key)
            if entry is not None and (now - entry[0]) < cache_ttl_s:
                cached = list(entry[1])
        if cached is not None:
            avail = cached
        else:
            try:
                avail = _fetch_ollama_tags(key)
            except Exception:
                avail = []
            with _VLM_CACHE_LOCK:
                _VLM_TAGS_CACHE[key] = (now, list(avail))

    avail_set = set(avail)
    has_32b = any(m.startswith("qwen2.5vl:32b") for m in avail)

    # Primary preference order: 32B spatial VLM -> 7B Qwen2.5-VL -> high-precision Gemma-4 -> fallback
    primary_candidates = [
        next((m for m in avail if m.startswith("qwen2.5vl:32b")), ""),
        next((m for m in avail if m.startswith("qwen2.5vl:7b")), ""),
        next((m for m in avail if "gemma-4-E4B-it-GGUF:UD-Q8_K_XL" in m), ""),
        next((m for m in avail if m.startswith("gemma4:e4b")), ""),
        fallback,
    ]
    primary = next((c for c in primary_candidates if c and (not avail_set or c in avail_set or c == fallback)), fallback)

    # Secondary complementary eye (distinct family for dual-eye triangulation)
    secondary_candidates = [
        next((m for m in avail if "gemma-4-E4B-it-GGUF:UD-Q8_K_XL" in m), ""),
        next((m for m in avail if m.startswith("gemma4:e4b")), ""),
        next((m for m in avail if m.startswith("qwen2.5vl:7b") and m != primary), ""),
    ]
    secondary = next((c for c in secondary_candidates if c and c != primary), "")

    return {
        "primary": primary,
        "secondary": secondary,
        "has_32b": has_32b,
        "available": avail,
    }


# ---------------------------------------------------------------------------
# 2. Pure-NumPy + PIL 3D Multi-View Visual-Geometry Grounding Engine
# ---------------------------------------------------------------------------

def _decode_image_block_to_bytes(blk: Any) -> bytes:
    """Decode base64 data URL, raw base64, or local file path from an image block."""
    if isinstance(blk, (str, Path)):
        s = str(blk)
        if s.startswith("data:") and "base64," in s:
            return base64.b64decode(s.split("base64,", 1)[1])
        p = Path(s)
        if p.is_file():
            return p.read_bytes()
        return b""
    if not isinstance(blk, dict):
        return b""
    raw_url = ""
    if isinstance(blk.get("image_url"), dict):
        raw_url = str(blk["image_url"].get("url") or "")
    elif isinstance(blk.get("image_url"), str):
        raw_url = str(blk["image_url"])
    elif blk.get("image_base64"):
        raw_url = str(blk["image_base64"])
    elif blk.get("url"):
        raw_url = str(blk["url"])
    elif blk.get("path"):
        p = Path(str(blk["path"]))
        return p.read_bytes() if p.is_file() else b""
    if not raw_url:
        return b""
    if "base64," in raw_url:
        return base64.b64decode(raw_url.split("base64,", 1)[1])
    if raw_url.startswith(("http://", "https://")):
        return b""
    p = Path(raw_url)
    if p.is_file():
        return p.read_bytes()
    try:
        return base64.b64decode(raw_url)
    except Exception:
        return b""


def _fft_phase_corr(a_win: Any, b_win: Any, np_mod: Any) -> tuple[float, float, float]:
    """2D FFT phase correlation returning (dx, dy, peak) where +dx means scene shifted RIGHT in b."""
    fa = np_mod.fft.fft2(a_win)
    fb = np_mod.fft.fft2(b_win)
    cross = fa * np_mod.conj(fb)
    cross /= np_mod.abs(cross) + 1e-8
    cc = np_mod.fft.ifft2(cross).real
    idx = np_mod.unravel_index(np_mod.argmax(cc), cc.shape)
    h, w = a_win.shape
    dy_raw = int(idx[0]) if int(idx[0]) <= h // 2 else int(idx[0]) - h
    dx_raw = int(idx[1]) if int(idx[1]) <= w // 2 else int(idx[1]) - w
    return float(-dx_raw), float(-dy_raw), float(cc[idx])


def analyze_multiview_3d_geometry(
    img_blocks: list[Any],
    *,
    fov_h_deg: float = 65.0,
) -> dict[str, Any]:
    """Analyze 2..4 ordered frames for 3D ego-motion, depth parallax, FOE divergence & camera trajectory."""
    if not img_blocks or len(img_blocks) < 2:
        return {"ok": False, "pairs": [], "trajectory": [], "report_text": ""}
    try:
        import numpy as np
        from PIL import Image
    except Exception as exc:
        return {"ok": False, "error": str(exc), "pairs": [], "trajectory": [], "report_text": ""}

    w, h = 256, 192
    win = np.hanning(h)[:, None].astype(np.float32) * np.hanning(w)[None, :].astype(np.float32)

    frames: list[tuple[Any, Any]] = []
    try:
        for blk in img_blocks[:4]:
            raw_b = _decode_image_block_to_bytes(blk)
            if not raw_b:
                return {"ok": False, "pairs": [], "trajectory": [], "report_text": ""}
            im = Image.open(io.BytesIO(raw_b)).convert("L").resize((w, h))
            arr = np.asarray(im, dtype=np.float32) / 255.0
            frames.append((arr, (arr - float(arr.mean())) * win))
    except Exception as exc:
        return {"ok": False, "error": str(exc), "pairs": [], "trajectory": [], "report_text": ""}

    fov_v_deg = fov_h_deg * (h / float(w))
    pairs: list[dict[str, Any]] = []
    # Cumulative camera pose in top-down relative coordinates: (x_right, y_forward, yaw_deg_ccw_left)
    x_rel, y_rel, yaw_cum = 0.0, 0.0, 0.0
    trajectory: list[dict[str, float]] = [{"frame": 1, "x_rel": 0.0, "y_rel": 0.0, "yaw_deg": 0.0}]
    report_lines: list[str] = []

    for i in range(len(frames) - 1):
        a_raw, a_win = frames[i]
        b_raw, b_win = frames[i + 1]

        # (a) Global translation via Hann-windowed FFT phase correlation
        dx, dy, peak = _fft_phase_corr(a_win, b_win, np)

        # (b) Multi-scale zoom correlation (0.86..1.15) for forward/backward FOE scale change
        best_zoom, best_zpeak = 1.0, peak
        im_a_u8 = Image.fromarray((a_raw * 255.0).clip(0, 255).astype(np.uint8))
        for z in (0.86, 0.92, 0.96, 1.04, 1.09, 1.15):
            nw, nh = max(16, int(round(w * z))), max(16, int(round(h * z)))
            sa = np.asarray(im_a_u8.resize((nw, nh)), dtype=np.float32) / 255.0
            canvas = np.full((h, w), float(sa.mean()), dtype=np.float32)
            cy0, cx0 = max(0, (nh - h) // 2), max(0, (nw - w) // 2)
            dy0, dx0 = max(0, (h - nh) // 2), max(0, (w - nw) // 2)
            ch, cw = min(h, nh), min(w, nw)
            canvas[dy0 : dy0 + ch, dx0 : dx0 + cw] = sa[cy0 : cy0 + ch, cx0 : cx0 + cw]
            _, _, zpk = _fft_phase_corr((canvas - float(canvas.mean())) * win, b_win, np)
            if zpk > best_zpeak + 0.005:
                best_zpeak = zpk
                best_zoom = z

        # (c) 3x3 spatial grid local block-matching optical flow for depth parallax & radial FOE
        cell_h, cell_w = h // 3, w // 3
        c_win = np.hanning(cell_h)[:, None].astype(np.float32) * np.hanning(cell_w)[None, :].astype(np.float32)
        upper_mags: list[float] = []
        lower_mags: list[float] = []
        radial_vals: list[float] = []
        for gy in range(3):
            ys = slice(gy * cell_h, (gy + 1) * cell_h)
            ry = gy - 1  # -1 top, 0 mid, +1 bottom
            for gx in range(3):
                xs = slice(gx * cell_w, (gx + 1) * cell_w)
                rx = gx - 1  # -1 left, 0 center, +1 right
                ca = a_raw[ys, xs]
                cb = b_raw[ys, xs]
                cdx, cdy, cpk = _fft_phase_corr((ca - float(ca.mean())) * c_win, (cb - float(cb.mean())) * c_win, np)
                if cpk >= 0.05:
                    mag = math.hypot(cdx, cdy)
                    if gy == 0:
                        upper_mags.append(mag)
                    elif gy == 2:
                        lower_mags.append(mag)
                    if rx != 0 or ry != 0:
                        radial_vals.append(rx * (cdx - dx) + ry * (cdy - dy))

        upper_flow = float(np.mean(upper_mags)) if upper_mags else 0.0
        lower_flow = float(np.mean(lower_mags)) if lower_mags else 0.0
        parallax_ratio = round((lower_flow + 0.5) / (upper_flow + 0.5), 2)
        radial_div = round(float(np.mean(radial_vals)), 2) if radial_vals else 0.0

        # Pinhole camera physics:
        # Scene shifts RIGHT (+dx) -> camera rotated LEFT (negative yaw in clockwise-right convention,
        # or positive CCW yaw; we report signed yaw_deg where + = LEFT/CCW and - = RIGHT/CW, plus explicit words!)
        yaw_deg = round((dx / float(w)) * fov_h_deg, 1)  # +yaw = camera turned LEFT; -yaw = camera turned RIGHT
        pitch_deg = round((dy / float(h)) * fov_v_deg, 1)  # +pitch = camera pitched UP; -pitch = camera pitched DOWN

        eff_peak = max(peak, best_zpeak)
        motion_mode = "STATIC"
        cues: list[str] = []

        if eff_peak >= 0.04:
            z_forward = best_zoom >= 1.04 or (best_zoom >= 1.0 and radial_div >= 3.0)
            z_backward = best_zoom <= 0.96 or (best_zoom <= 1.0 and radial_div <= -3.0)
            has_h = abs(dx) >= 4.0
            has_v = abs(dy) >= 4.0

            if z_forward:
                motion_mode = "FORWARD"
                cues.append(f"scene expanded (scale={best_zoom:.2f}, radial_div={radial_div:+.1f}) -> camera moved FORWARD")
            elif z_backward:
                motion_mode = "BACKWARD"
                cues.append(f"scene contracted (scale={best_zoom:.2f}, radial_div={radial_div:+.1f}) -> camera moved BACKWARD")
            elif has_h or has_v:
                if parallax_ratio >= 1.45 and has_h:
                    motion_mode = "LATERAL_TRANSLATION"
                    cues.append(f"strong foreground parallax (fg/bg={parallax_ratio:.2f}x) -> lateral strafe")
                else:
                    motion_mode = "PURE_ROTATION"
                    cues.append(f"uniform depth flow (fg/bg={parallax_ratio:.2f}x) -> camera rotation")

            if dx >= 4.0:
                cues.append(f"scene shifted RIGHT ({dx:+.1f}px) -> camera yawed/moved LEFT (~{abs(yaw_deg):.1f} deg)")
            elif dx <= -4.0:
                cues.append(f"scene shifted LEFT ({dx:+.1f}px) -> camera yawed/moved RIGHT (~{abs(yaw_deg):.1f} deg)")
            if dy >= 4.0:
                cues.append(f"scene shifted DOWN ({dy:+.1f}px) -> camera pitched UP (~{abs(pitch_deg):.1f} deg)")
            elif dy <= -4.0:
                cues.append(f"scene shifted UP ({dy:+.1f}px) -> camera pitched DOWN (~{abs(pitch_deg):.1f} deg)")

            # Update relative top-down pose trajectory
            yaw_cum = round(yaw_cum + (yaw_deg if motion_mode != "LATERAL_TRANSLATION" else 0.0), 1)
            step_fwd = 1.0 if z_forward else (-1.0 if z_backward else 0.0)
            step_lat = (-0.5 if dx >= 4.0 else (0.5 if dx <= -4.0 else 0.0)) if motion_mode == "LATERAL_TRANSLATION" else 0.0
            rad = math.radians(yaw_cum)
            x_rel = round(x_rel + step_lat * math.cos(rad) - step_fwd * math.sin(rad), 2)
            y_rel = round(y_rel + step_fwd * math.cos(rad) + step_lat * math.sin(rad), 2)

            if cues:
                report_lines.append(
                    f"Frame {i+1}->{i+2} [{motion_mode}, peak={eff_peak:.3f}]: " + "; ".join(cues)
                )

        trajectory.append({"frame": i + 2, "x_rel": x_rel, "y_rel": y_rel, "yaw_deg": yaw_cum})
        pairs.append({
            "from_frame": i + 1,
            "to_frame": i + 2,
            "dx_px": round(dx, 2),
            "dy_px": round(dy, 2),
            "peak": round(eff_peak, 4),
            "zoom_scale": round(best_zoom, 3),
            "radial_div": radial_div,
            "parallax_ratio": parallax_ratio,
            "yaw_deg": yaw_deg,
            "pitch_deg": pitch_deg,
            "motion_mode": motion_mode,
        })

    report_text = ""
    if report_lines:
        traj_str = " -> ".join(
            f"F{t['frame']}(x={t['x_rel']:+.1f},y={t['y_rel']:+.1f},yaw={t['yaw_deg']:+.1f}deg)"
            for t in trajectory
        )
        report_text = (
            "[3D_VISUAL_GEOMETRY_GROUNDING]\n"
            + "\n".join(report_lines)
            + f"\nEstimated Camera Pose Trajectory (+yaw=LEFT, +y=FORWARD): {traj_str}"
        )

    return {
        "ok": True,
        "pairs": pairs,
        "trajectory": trajectory,
        "report_text": report_text,
    }


# ---------------------------------------------------------------------------
# 3. Native Video Keyframe Extraction Slot (ffmpeg / ffprobe)
# ---------------------------------------------------------------------------

def _fmt_ts(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    return f"{s // 60:02d}:{s % 60:02d}"


def probe_video_metadata(video_path: str) -> dict[str, Any]:
    """Probe video duration, resolution, and fps via ffprobe (graceful fallback)."""
    p = Path(video_path)
    if not p.is_file():
        return {"ok": False, "error": "file_not_found", "duration_s": 0.0, "width": 0, "height": 0, "fps": 0.0}
    ffprobe = shutil.which("ffprobe") or "/usr/bin/ffprobe"
    if not Path(ffprobe).is_file():
        return {"ok": False, "error": "ffprobe_missing", "duration_s": 0.0, "width": 0, "height": 0, "fps": 0.0}
    try:
        proc = subprocess.run(
            [ffprobe, "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", str(p)],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0:
            return {"ok": False, "error": f"ffprobe_rc_{proc.returncode}", "duration_s": 0.0, "width": 0, "height": 0, "fps": 0.0}
        info = json.loads(proc.stdout or "{}")
        v_stream = next((s for s in (info.get("streams") or []) if s.get("codec_type") == "video"), {})
        dur = float((info.get("format") or {}).get("duration") or v_stream.get("duration") or 0.0)
        width = int(v_stream.get("width") or 0)
        height = int(v_stream.get("height") or 0)
        fps = 0.0
        rate_s = str(v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate") or "0/1")
        if "/" in rate_s:
            num, den = rate_s.split("/", 1)
            if float(den) > 0:
                fps = round(float(num) / float(den), 3)
        return {"ok": True, "duration_s": round(dur, 3), "width": width, "height": height, "fps": fps}
    except Exception as exc:
        return {"ok": False, "error": str(exc), "duration_s": 0.0, "width": 0, "height": 0, "fps": 0.0}


def _encode_pil_jpeg_data_url(img_path: Path, max_width: int = 640, quality: int = 82) -> str:
    from PIL import Image
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        if im.width > max_width > 0:
            new_h = max(1, int(round(im.height * (max_width / float(im.width)))))
            im = im.resize((max_width, new_h))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def extract_video_keyframes(
    video_path: str,
    *,
    max_frames: int = 6,
    scene_thresh: float = 0.25,
    max_width: int = 640,
    cache_dir: str | None = None,
) -> dict[str, Any]:
    """Extract hybrid uniform + scene-change keyframes from a local video file or frame directory."""
    p = Path(video_path)
    max_frames = max(1, min(16, int(max_frames)))

    # Case 1: Pre-extracted frame directory
    if p.is_dir():
        img_files = sorted(
            f for f in p.iterdir() if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
        )
        if not img_files:
            return {"ok": False, "error": "empty_frame_dir", "frames": [], "image_blocks": [], "timeline_caption": ""}
        if len(img_files) > max_frames:
            idxs = [int(round(i * (len(img_files) - 1) / float(max(1, max_frames - 1)))) for i in range(max_frames)]
            img_files = [img_files[idx] for idx in sorted(set(idxs))]
        frames_out = []
        for idx, fp in enumerate(img_files):
            url = _encode_pil_jpeg_data_url(fp, max_width=max_width)
            ts = float(idx)
            frames_out.append({"timestamp_s": ts, "ts_label": _fmt_ts(ts), "image_url": url, "source": fp.name})
        blocks = [{"type": "image_url", "image_url": {"url": f["image_url"]}} for f in frames_out]
        cap = "Extracted Video Keyframes: " + ", ".join(
            f"[Frame {i+1} @ {f['ts_label']}]" for i, f in enumerate(frames_out)
        )
        return {
            "ok": True,
            "video_path": str(p),
            "duration_s": float(len(frames_out)),
            "frames": frames_out,
            "image_blocks": blocks,
            "timeline_caption": cap,
        }

    # Case 2: Local video file via /usr/bin/ffmpeg
    if not p.is_file():
        return {"ok": False, "error": "video_not_found", "frames": [], "image_blocks": [], "timeline_caption": ""}
    ffmpeg = shutil.which("ffmpeg") or "/usr/bin/ffmpeg"
    if not Path(ffmpeg).is_file():
        return {"ok": False, "error": "ffmpeg_missing", "frames": [], "image_blocks": [], "timeline_caption": ""}

    meta = probe_video_metadata(str(p))
    dur = float(meta.get("duration_s") or 0.0)
    if dur <= 0.05:
        dur = 2.0

    # Uniform anchor timestamps covering start (2%), middle, and final 5% (95%) of video
    if max_frames == 1:
        uniform_ts = [dur * 0.5]
    else:
        uniform_ts = [
            round(dur * (0.02 + 0.93 * (i / float(max_frames - 1))), 3)
            for i in range(max_frames)
        ]

    # Best-effort scene-change timestamp discovery (bounded 10s timeout)
    scene_ts: list[float] = []
    try:
        proc = subprocess.run(
            [
                ffmpeg, "-hide_banner", "-i", str(p),
                "-vf", f"select='gt(scene,{scene_thresh})',showinfo",
                "-vsync", "vfr", "-f", "null", "-",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        import re as _re
        for m in _re.finditer(r"pts_time:([0-9]+(?:\.[0-9]+)?)", proc.stderr or ""):
            t_val = float(m.group(1))
            if 0.0 <= t_val <= dur:
                scene_ts.append(round(t_val, 3))
    except Exception:
        scene_ts = []

    # Merge scene-change peaks with uniform temporal anchors, preserving end-of-video coverage
    min_gap = max(0.15, dur / float(max_frames * 2))
    chosen_ts: list[float] = []
    # Always prioritize start, end (last 5%), then scene changes, then uniform fill
    priority_pool = [uniform_ts[0], uniform_ts[-1]] + scene_ts[:max_frames] + uniform_ts[1:-1]
    for ts in priority_pool:
        if len(chosen_ts) >= max_frames:
            break
        if all(abs(ts - ex) >= min_gap for ex in chosen_ts):
            chosen_ts.append(ts)
    if not chosen_ts:
        chosen_ts = [0.0]
    chosen_ts.sort()

    work_dir_obj = None
    if cache_dir:
        out_dir = Path(cache_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        work_dir_obj = tempfile.TemporaryDirectory(prefix="axon_vkey_")
        out_dir = Path(work_dir_obj.name)

    frames_out: list[dict[str, Any]] = []
    try:
        for idx, ts in enumerate(chosen_ts):
            out_jpg = out_dir / f"frame_{idx:02d}.jpg"
            proc = subprocess.run(
                [
                    ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                    "-ss", f"{ts:.3f}", "-i", str(p),
                    "-frames:v", "1", "-q:v", "4", str(out_jpg),
                ],
                capture_output=True,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0 and out_jpg.is_file() and out_jpg.stat().st_size > 100:
                url = _encode_pil_jpeg_data_url(out_jpg, max_width=max_width)
                frames_out.append({
                    "timestamp_s": ts,
                    "ts_label": _fmt_ts(ts),
                    "image_url": url,
                })
    finally:
        if work_dir_obj is not None:
            work_dir_obj.cleanup()

    if not frames_out:
        return {"ok": False, "error": "no_frames_extracted", "frames": [], "image_blocks": [], "timeline_caption": ""}

    blocks = [{"type": "image_url", "image_url": {"url": f["image_url"]}} for f in frames_out]
    cap = "Extracted Video Keyframes: " + ", ".join(
        f"[Frame {i+1} @ {f['ts_label']}]" for i, f in enumerate(frames_out)
    )
    return {
        "ok": True,
        "video_path": str(p),
        "duration_s": round(dur, 3),
        "frames": frames_out,
        "image_blocks": blocks,
        "timeline_caption": cap,
    }


def resolve_video_mme_keyframes(
    video_id: str,
    *,
    video_dir: str = DEFAULT_VIDEO_MME_DIR,
    max_frames: int = 10,
) -> dict[str, Any]:
    """Auto-resolve a cached Video-MME video file or frame directory into keyframe image blocks."""
    if not video_id:
        return {"ok": False, "frames": [], "image_blocks": [], "timeline_caption": ""}
    base = Path(video_dir)
    if not base.exists():
        return {"ok": False, "frames": [], "image_blocks": [], "timeline_caption": ""}
    for cand in (
        base / video_id,
        base / f"{video_id}.mp4",
        base / f"{video_id}.webm",
        base / f"{video_id}.mkv",
        base / f"{video_id}.mov",
    ):
        if cand.exists():
            return extract_video_keyframes(str(cand), max_frames=max_frames, max_width=512)
    return {"ok": False, "frames": [], "image_blocks": [], "timeline_caption": ""}


def downscale_image_blocks(
    img_blocks: list[dict[str, Any]],
    *,
    max_side: int = 640,
    quality: int = 84,
) -> list[dict[str, Any]]:
    """Downscale base64 image blocks so max(width, height) <= max_side and encode as compact JPEG.

    Handles both OpenAI `image_url` (`{"type": "image_url", "image_url": {"url": "data:..."}}`)
    and `input_image` / `image` dicts. Fail-open per block: unparseable or already-small blocks
    pass through unchanged.
    """
    from PIL import Image

    out: list[dict[str, Any]] = []
    max_side_i = max(64, int(max_side))
    qual_i = max(40, min(95, int(quality)))
    for blk in img_blocks or []:
        try:
            raw = _decode_image_block_to_bytes(blk)
            if not raw:
                out.append(blk)
                continue
            with Image.open(io.BytesIO(raw)) as im:
                w, h = im.size
                if max(w, h) <= max_side_i:
                    out.append(blk)
                    continue
                im_rgb = im.convert("RGB")
                im_rgb.thumbnail((max_side_i, max_side_i), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                im_rgb.save(buf, format="JPEG", quality=qual_i, optimize=True)
                data_url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
            out.append({"type": "image_url", "image_url": {"url": data_url}})
        except Exception:
            out.append(blk)
    return out


# ---------------------------------------------------------------------------
# Hermetic Self-Test (WrongAcc == 0)
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    import numpy as np
    from PIL import Image

    # 1. VLM auto-selection (32B preferred over 7B; clean fallback when 32B absent)
    sel_32 = select_best_spatial_vlm(
        "http://127.0.0.1:18355",
        available_override=["qwen2.5vl:7b", "qwen2.5vl:32b", "gemma4:e4b"],
    )
    assert sel_32["primary"] == "qwen2.5vl:32b" and sel_32["has_32b"] is True and sel_32["secondary"] == "gemma4:e4b", sel_32

    sel_fb = select_best_spatial_vlm(
        "http://127.0.0.1:18355",
        available_override=["qwen2.5vl:7b", "hf.co/unsloth/gemma-4-E4B-it-GGUF:UD-Q8_K_XL"],
    )
    assert sel_fb["primary"] == "qwen2.5vl:7b" and sel_fb["has_32b"] is False and "UD-Q8_K_XL" in sel_fb["secondary"], sel_fb

    # 2. 3D Visual-Geometry Grounding physics checks
    def _arr_to_blk(arr: Any) -> dict[str, Any]:
        buf = io.BytesIO()
        Image.fromarray(arr.astype(np.uint8)).save(buf, format="PNG")
        return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}}

    rng = np.random.default_rng(42)
    base = rng.integers(0, 255, size=(192, 256), dtype=np.uint8)

    # (i) Scene shifts RIGHT by +16px -> camera rotated/moved LEFT (+yaw_deg)
    shifted_r = np.roll(base, shift=16, axis=1)
    g_left = analyze_multiview_3d_geometry([_arr_to_blk(base), _arr_to_blk(shifted_r)])
    assert g_left["ok"] is True and g_left["pairs"][0]["dx_px"] > 10.0 and g_left["pairs"][0]["yaw_deg"] > 2.0, g_left
    assert "camera yawed/moved LEFT" in g_left["report_text"], g_left["report_text"]

    # (ii) 1.12x radial zoom-in -> FORWARD motion
    im_b = Image.fromarray(base)
    zoomed_full = np.asarray(im_b.resize((int(256 * 1.12), int(192 * 1.12))))
    cy = (zoomed_full.shape[0] - 192) // 2
    cx = (zoomed_full.shape[1] - 256) // 2
    zoomed_crop = zoomed_full[cy : cy + 192, cx : cx + 256]
    g_fwd = analyze_multiview_3d_geometry([_arr_to_blk(base), _arr_to_blk(zoomed_crop)])
    assert g_fwd["ok"] is True and g_fwd["pairs"][0]["motion_mode"] == "FORWARD", g_fwd
    assert "FORWARD" in g_fwd["report_text"], g_fwd["report_text"]

    # (iii) Static identical frames -> STATIC and empty directional report
    g_stat = analyze_multiview_3d_geometry([_arr_to_blk(base), _arr_to_blk(base)])
    assert g_stat["ok"] is True and g_stat["pairs"][0]["motion_mode"] == "STATIC" and g_stat["report_text"] == "", g_stat

    # 3. Real /usr/bin/ffmpeg end-to-end video keyframe extraction
    ffmpeg = shutil.which("ffmpeg") or "/usr/bin/ffmpeg"
    assert Path(ffmpeg).is_file(), "ffmpeg not installed"
    with tempfile.TemporaryDirectory(prefix="axon_vslot_st_") as td:
        mp4 = Path(td) / "synthetic_test.mp4"
        proc = subprocess.run(
            [
                ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc=duration=2:size=320x240:rate=10",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", str(mp4),
            ],
            capture_output=True,
            timeout=20,
            check=False,
        )
        assert proc.returncode == 0 and mp4.is_file(), proc.stderr.decode(errors="ignore")
        meta = probe_video_metadata(str(mp4))
        assert meta["ok"] is True and meta["duration_s"] >= 1.5 and meta["width"] == 320, meta
        kf = extract_video_keyframes(str(mp4), max_frames=4, max_width=320)
        assert kf["ok"] is True and len(kf["image_blocks"]) >= 3, kf
        ts_list = [f["timestamp_s"] for f in kf["frames"]]
        assert ts_list == sorted(ts_list), ts_list
        assert all(b["image_url"]["url"].startswith("data:image/jpeg;base64,") for b in kf["image_blocks"])
        assert "Extracted Video Keyframes:" in kf["timeline_caption"]

    # 4. Multi-image downscale guard (1200x900 PNG -> <=640px JPEG, small image preserved)
    big_buf = io.BytesIO()
    Image.new("RGBA", (1200, 900), color=(40, 120, 200, 255)).save(big_buf, format="PNG")
    big_blk = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(big_buf.getvalue()).decode()}}
    small_blk = _arr_to_blk(base)
    resized = downscale_image_blocks([big_blk, small_blk], max_side=640, quality=84)
    assert len(resized) == 2
    assert resized[0]["image_url"]["url"].startswith("data:image/jpeg;base64,"), resized[0]["image_url"]["url"][:40]
    with Image.open(io.BytesIO(_decode_image_block_to_bytes(resized[0]))) as im_r:
        assert max(im_r.size) == 640 and im_r.size == (640, 480), im_r.size
    assert resized[1] == small_blk

    return {
        "ok": True,
        "schema": "axon.multimodal_3d_video_slots.selftest/1",
        "wrong_acc": 0,
        "passed": [
            "spatial_vlm_32b_auto_selection_and_fallback",
            "downscale_image_blocks_max640_jpeg",
            "3d_multiview_yaw_left_physics",
            "3d_multiview_radial_zoom_forward_physics",
            "3d_multiview_static_zero_noise",
            "ffmpeg_ffprobe_real_video_keyframe_extraction",
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="3D Visual-Geometry Grounding & Video Keyframe Extraction Slots")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    print(json.dumps({"schema": SCHEMA, "usage": "--self-test"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
