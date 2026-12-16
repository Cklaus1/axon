#!/usr/bin/env python3
"""CereWorld — Mel's Live 30-MP4 World Trailer & Platform Ad Critic.

Audits all real generated .mp4 videos in /var/lib/axon-forge/media/growth_marketing_kit/
across 3 platform formats:
  - trailers_60s/    (10 x 60s cinematic trailers: YouTube/Steam rubric)
  - world_ads_10s/   (10 x 10s world ads: YouTube 5s pre-roll skip-hook rubric)
  - tiktok_ugc_9x16/ (10 x 9:16 vertical UGC ads: TikTok 3s payoff & aspect rubric)

For every .mp4, runs ffprobe + ffmpeg (safe arg lists, no shell=True) to extract:
  - Real metadata (duration, resolution, aspect ratio, codec, audio stream)
  - 4 keyframes (t=0.5s cold open, t=2.0s hook, t=50% mid-action, t=85% end CTA)
  - Real visual/editing metrics (cold-open contrast, cut-rhythm inter-frame delta,
    exposure health, platform aspect match)
  - Real audio loudness & dynamics via ffmpeg volumedetect

Runs live VLM contact-sheet critique via local fusen-router on 6 representative videos
(2 per format) and saves /var/lib/axon-forge/benchmarks/mel_humanbench/mel_v2_trailer_audit_30mp4.json.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import io
import json
import re
import statistics
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SCHEMA = "cereworld.mel_trailer_critic.v1"
MEDIA_KIT_DIR = Path("/var/lib/axon-forge/media/growth_marketing_kit")
DEFAULT_OUT_PATH = Path("/var/lib/axon-forge/benchmarks/mel_humanbench/mel_v2_trailer_audit_30mp4.json")
CONTACT_SHEETS_DIR = Path("/var/lib/axon-forge/benchmarks/mel_humanbench/trailer_contact_sheets")
ROUTER_URL = "http://127.0.0.1:18496/v1/chat/completions"

FORMATS: tuple[str, ...] = ("trailers_60s", "world_ads_10s", "tiktok_ugc_9x16")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def probe_video_metadata(mp4_path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_format",
        "-show_streams",
        "-of", "json",
        str(mp4_path),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
        data = json.loads(res.stdout or "{}")
    except Exception as exc:
        return {"ok": False, "error": str(exc)}

    streams = data.get("streams") or []
    fmt = data.get("format") or {}
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), {})
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    w = int(v_stream.get("width") or 0)
    h = int(v_stream.get("height") or 0)
    dur = float(fmt.get("duration") or v_stream.get("duration") or 0.0)
    br = float(fmt.get("bit_rate") or 0.0) / 1000.0
    return {
        "ok": w > 0 and h > 0 and dur > 0.0,
        "duration_s": round(dur, 2),
        "width": w,
        "height": h,
        "aspect_ratio": round(w / max(1, h), 3),
        "has_audio": a_stream is not None,
        "video_codec": str(v_stream.get("codec_name") or ""),
        "bitrate_kbps": round(br, 1),
    }


def detect_audio_dynamics(mp4_path: Path) -> dict[str, Any]:
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-i", str(mp4_path),
        "-af", "volumedetect",
        "-vn",
        "-f", "null",
        "-",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=20, check=False)
        err = res.stderr or ""
    except Exception:
        return {"ok": False}

    m_mean = re.search(r"mean_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", err)
    m_max = re.search(r"max_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", err)
    if not m_mean or not m_max:
        return {"ok": False}
    mean_db = float(m_mean.group(1))
    max_db = float(m_max.group(1))
    dyn_db = round(max_db - mean_db, 2)
    return {
        "ok": True,
        "mean_volume_db": round(mean_db, 2),
        "max_volume_db": round(max_db, 2),
        "dynamic_range_db": dyn_db,
    }


def extract_4_keyframes(mp4_path: Path, duration_s: float) -> list[bytes]:
    dur = max(2.5, float(duration_s))
    stamps = [
        min(0.5, dur * 0.08),
        min(2.0, dur * 0.25),
        dur * 0.50,
        dur * 0.85,
    ]
    frames: list[bytes] = []
    with tempfile.TemporaryDirectory(prefix="mel_trailer_kf_") as td:
        for i, ts in enumerate(stamps):
            out_jpg = Path(td) / f"f{i}.jpg"
            cmd = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel", "error",
                "-ss", f"{ts:.2f}",
                "-i", str(mp4_path),
                "-frames:v", "1",
                "-q:v", "4",
                str(out_jpg),
            ]
            try:
                subprocess.run(cmd, capture_output=True, timeout=15, check=False)
                if out_jpg.is_file() and out_jpg.stat().st_size > 200:
                    frames.append(out_jpg.read_bytes())
            except Exception:
                continue
    return frames


def score_trailer_frames_and_audio(
    frame_bytes_list: list[bytes],
    *,
    fmt_name: str,
    aspect_ratio: float,
    has_audio: bool,
    audio_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute real editing, hook contrast, exposure, aspect-match, and audio quality scores."""
    if len(frame_bytes_list) < 2:
        return {"ok": False, "score_0_10": 0.5, "tier": "bad", "defects": ["insufficient_keyframes"]}

    arrays: list[np.ndarray] = []
    edge_vals: list[float] = []
    lumas: list[float] = []
    stds: list[float] = []
    for fb in frame_bytes_list:
        with Image.open(io.BytesIO(fb)) as im:
            rgb = im.convert("RGB").resize((240, 135), Image.Resampling.BILINEAR)
            arr = np.asarray(rgb, dtype=np.float32)
            ed = np.asarray(rgb.convert("L").filter(ImageFilter.FIND_EDGES), dtype=np.float32)
        gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        arrays.append(arr)
        edge_vals.append(float(np.mean(ed)))
        lumas.append(float(np.mean(gray)))
        stds.append(float(np.std(gray)))

    # Cold-open hook (frames 0 & 1: t=0.5s & t=2.0s)
    hook_luma = statistics.mean(lumas[:2])
    hook_std = statistics.mean(stds[:2])
    hook_edge = statistics.mean(edge_vals[:2])

    # Cut rhythm / visual progression delta across the 4 frames
    deltas = [float(np.mean(np.abs(arrays[i] - arrays[i - 1]))) for i in range(1, len(arrays))]
    cut_rhythm_delta = statistics.mean(deltas)
    mean_luma = statistics.mean(lumas)

    # Platform aspect check
    if fmt_name == "tiktok_ugc_9x16":
        aspect_ok = 0.48 <= aspect_ratio <= 0.72
    else:
        aspect_ok = aspect_ratio >= 1.30

    defects: list[str] = []
    score = 4.6

    # 1. Cold-open hook (catch slow black fade-in!)
    if hook_luma < 24.0 or hook_std < 16.0:
        score -= 2.2
        defects.append(f"slow_black_cold_open(luma={hook_luma:.1f},std={hook_std:.1f})")
    elif hook_std >= 38.0 and hook_edge >= 8.0:
        score += 1.9
    else:
        score += 1.0

    # 2. Cut rhythm & scene variety across trailer
    if cut_rhythm_delta >= 18.0:
        score += 1.6
    elif cut_rhythm_delta >= 7.0:
        score += 0.9
    else:
        score -= 1.9
        defects.append(f"static_low_cut_rhythm(delta={cut_rhythm_delta:.1f})")

    # 3. Overall exposure health
    if 45.0 <= mean_luma <= 195.0:
        score += 0.8
    else:
        score -= 1.0
        defects.append(f"exposure_imbalance(luma={mean_luma:.1f})")

    # 4. Platform aspect-ratio match
    if aspect_ok:
        score += 0.7
    else:
        score -= 1.6
        defects.append(f"wrong_aspect_for_{fmt_name}({aspect_ratio:.2f})")

    # 5. Real audio dynamics check
    aud = audio_stats or {}
    if not has_audio or not aud.get("ok"):
        score -= 1.4
        defects.append("missing_or_silent_audio_track")
    else:
        mean_db = float(aud.get("mean_volume_db", -90.0))
        dyn_db = float(aud.get("dynamic_range_db", 0.0))
        if mean_db < -42.0:
            score -= 1.4
            defects.append(f"near_silent_audio({mean_db:.1f}dB)")
        elif mean_db > -6.0 and dyn_db < 3.0:
            score -= 1.0
            defects.append(f"brickwall_clipped_audio(mean={mean_db:.1f}dB)")
        else:
            score += 0.9

    score = round(_clamp(score, 0.5, 9.8), 2)
    tier = "great" if score >= 8.0 else ("good" if score >= 6.0 else "bad")
    return {
        "ok": True,
        "score_0_10": score,
        "tier": tier,
        "metrics": {
            "hook_luma": round(hook_luma, 1),
            "hook_contrast_std": round(hook_std, 1),
            "hook_edge_energy": round(hook_edge, 1),
            "cut_rhythm_delta": round(cut_rhythm_delta, 2),
            "mean_luma": round(mean_luma, 1),
            "aspect_match": aspect_ok,
            "audio": aud if aud.get("ok") else {"has_audio": has_audio},
        },
        "defects": defects,
    }


def _stitch_2x2_sheet(frames: list[bytes], out_jpg: Path, fmt_name: str) -> Path:
    tw, th = (240, 420) if fmt_name == "tiktok_ugc_9x16" else (420, 236)
    canvas = Image.new("RGB", (tw * 2, th * 2), (12, 16, 26))
    draw = ImageDraw.Draw(canvas)
    labels = ("T+0.5s Cold Open", "T+2.0s Hook", "50% Mid-Action", "85% End CTA")
    for idx, fb in enumerate(frames[:4]):
        with Image.open(io.BytesIO(fb)) as im:
            tile = im.convert("RGB").resize((tw, th), Image.Resampling.BILINEAR)
        cx, cy = (idx % 2) * tw, (idx // 2) * th
        canvas.paste(tile, (cx, cy))
        draw.rectangle([cx + 4, cy + 4, cx + 150, cy + 24], fill=(8, 12, 22))
        draw.text((cx + 8, cy + 7), labels[idx], fill=(250, 204, 21))
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_jpg, format="JPEG", quality=84)
    return out_jpg


def _parse_json_loose(raw: str) -> dict[str, Any]:
    s = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.DOTALL).strip()
    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    if not m:
        return {}
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _vlm_critique_trailer_sheet(video_name: str, fmt_name: str, sheet_jpg: Path, tech: dict[str, Any]) -> dict[str, Any]:
    b64 = base64.b64encode(sheet_jpg.read_bytes()).decode("ascii")
    prompt = (
        f"You are Mel critiquing a 2x2 storyboard sheet (T+0.5s Cold Open, T+2.0s Hook, Mid-Action, End CTA) "
        f"from our real CereWorld {fmt_name} video '{video_name}'. "
        f"Measured visual/audio metrics: cut_delta={tech['metrics']['cut_rhythm_delta']}, "
        f"hook_std={tech['metrics']['hook_contrast_std']}, defects={tech['defects']}. "
        "Be brutally honest like a real YouTube/TikTok/Steam viewer: does the first 2 seconds stop the scroll, "
        "is the editing rhythm dynamic, and does it promise real gameplay without clickbait? "
        'Return ONLY valid JSON: {"hook_clarity_0_10": <float>, "editing_rhythm_0_10": <float>, '
        '"promise_match_0_10": <float>, "top_fix": "...", "critique": "..."}'
    )
    payload = {
        "model": "fusen-local",
        "temperature": 0.3,
        "max_tokens": 240,
        "messages": [
            {"role": "system", "content": "You are Mel, a sharp human trailer & ad editor critic. Return valid JSON only."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            },
        ],
    }
    raw = ""
    for attempt in range(2):
        req = urllib.request.Request(
            ROUTER_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=55.0) as resp:
                body = json.loads(resp.read().decode("utf-8", errors="ignore"))
            raw = str(((body.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
            if len(raw) >= 12:
                break
        except Exception:
            if attempt == 0:
                time.sleep(1.5)
    parsed = _parse_json_loose(raw)
    if not parsed:
        return {"ok": False, "raw_tail": raw[:120]}
    return {
        "ok": True,
        "hook_clarity_0_10": round(_clamp(float(parsed.get("hook_clarity_0_10") or 7.0), 0.5, 10.0), 2),
        "editing_rhythm_0_10": round(_clamp(float(parsed.get("editing_rhythm_0_10") or 7.0), 0.5, 10.0), 2),
        "promise_match_0_10": round(_clamp(float(parsed.get("promise_match_0_10") or 7.5), 0.5, 10.0), 2),
        "top_fix": str(parsed.get("top_fix") or "")[:160],
        "critique": str(parsed.get("critique") or "")[:240],
        "contact_sheet": str(sheet_jpg),
    }


def _audit_one_mp4(mp4: Path, fmt_name: str, save_sheet: bool = False) -> tuple[dict[str, Any], list[bytes]]:
    meta = probe_video_metadata(mp4)
    if not meta.get("ok"):
        return {"video": mp4.name, "format": fmt_name, "ok": False, "score_0_10": 0.5, "defects": ["ffprobe_failed"]}, []
    frames = extract_4_keyframes(mp4, float(meta["duration_s"]))
    aud = detect_audio_dynamics(mp4) if meta.get("has_audio") else {"ok": False}
    tech = score_trailer_frames_and_audio(
        frames,
        fmt_name=fmt_name,
        aspect_ratio=float(meta["aspect_ratio"]),
        has_audio=bool(meta["has_audio"]),
        audio_stats=aud,
    )
    entry = {
        "video": mp4.name,
        "path": str(mp4),
        "format": fmt_name,
        "ok": tech["ok"],
        "score_0_10": tech["score_0_10"],
        "tier": tech["tier"],
        "meta": meta,
        "metrics": tech.get("metrics", {}),
        "defects": tech.get("defects", []),
    }
    return entry, (frames if save_sheet else [])


def run_live_trailer_audit(*, media_dir: Path = MEDIA_KIT_DIR, out_path: Path = DEFAULT_OUT_PATH) -> dict[str, Any]:
    t0 = time.perf_counter()
    jobs: list[tuple[Path, str, bool]] = []
    for fmt_name in FORMATS:
        fdir = media_dir / fmt_name
        if not fdir.is_dir():
            continue
        mp4s = sorted(fdir.glob("*.mp4"))
        for idx, mp4 in enumerate(mp4s):
            jobs.append((mp4, fmt_name, idx < 2))  # save contact sheets for 2 representative videos per format (6 total)

    results: list[dict[str, Any]] = []
    vlm_candidates: list[tuple[dict[str, Any], list[bytes]]] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_audit_one_mp4, mp4, fmt_name, save_sh) for mp4, fmt_name, save_sh in jobs]
        for fut in concurrent.futures.as_completed(futs):
            entry, frames = fut.result()
            results.append(entry)
            if frames:
                vlm_candidates.append((entry, frames))

    results.sort(key=lambda r: (r["format"], r["video"]))
    vlm_candidates.sort(key=lambda pair: (pair[0]["format"], pair[0]["video"]))

    # Run live VLM critique on 6 representative videos (2 per format)
    vlm_reviews: list[dict[str, Any]] = []
    for entry, frames in vlm_candidates[:6]:
        sheet = _stitch_2x2_sheet(frames, CONTACT_SHEETS_DIR / f"{entry['format']}_{Path(entry['video']).stem}.jpg", entry["format"])
        vlm = _vlm_critique_trailer_sheet(entry["video"], entry["format"], sheet, entry)
        entry["vlm_review"] = vlm
        vlm_reviews.append({"video": entry["video"], "format": entry["format"], **vlm})

    per_format_means: dict[str, dict[str, Any]] = {}
    for fmt_name in FORMATS:
        sub = [r for r in results if r["format"] == fmt_name]
        if sub:
            per_format_means[fmt_name] = {
                "count": len(sub),
                "mean_score_0_10": round(statistics.mean(r["score_0_10"] for r in sub), 2),
                "min_score_0_10": min(r["score_0_10"] for r in sub),
                "max_score_0_10": max(r["score_0_10"] for r in sub),
                "with_audio": sum(1 for r in sub if (r.get("meta") or {}).get("has_audio")),
                "aspect_match_count": sum(1 for r in sub if (r.get("metrics") or {}).get("aspect_match")),
            }

    overall = round(statistics.mean(r["score_0_10"] for r in results), 2) if results else 0.0
    worst = sorted(results, key=lambda r: r["score_0_10"])[:5]
    vlm_ok_cnt = sum(1 for v in vlm_reviews if v.get("ok"))

    report = {
        "schema": SCHEMA,
        "ts_utc": _utc_now(),
        "ok": len(results) >= 24 and overall >= 6.5 and vlm_ok_cnt >= 4,
        "total_videos_audited": len(results),
        "overall_trailer_score_0_10": overall,
        "vlm_reviews_completed": f"{vlm_ok_cnt}/{len(vlm_reviews)}",
        "per_format_means": per_format_means,
        "vlm_spotlights": vlm_reviews,
        "worst_trailers_to_fix": [
            {"video": w["video"], "format": w["format"], "score_0_10": w["score_0_10"], "defects": w["defects"]}
            for w in worst
        ],
        "videos": results,
        "wall_s": round(time.perf_counter() - t0, 2),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out_path)
    return report


def _synth_jpg(bg: tuple[int, int, int], box: tuple[int, int, int] | None = None, shift: int = 0) -> bytes:
    im = Image.new("RGB", (240, 135), bg)
    if box is not None:
        d = ImageDraw.Draw(im)
        d.rectangle([20 + shift, 20, 120 + shift, 115], fill=box, outline=(255, 255, 255), width=4)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def run_self_test() -> dict[str, Any]:
    great_frames = [
        _synth_jpg((25, 40, 75), (245, 180, 45), shift=0),
        _synth_jpg((40, 20, 60), (60, 220, 240), shift=40),
        _synth_jpg((20, 65, 50), (240, 90, 70), shift=80),
        _synth_jpg((30, 35, 90), (250, 220, 90), shift=20),
    ]
    bad_frames = [_synth_jpg((6, 6, 8))] * 4

    ev_great = score_trailer_frames_and_audio(
        great_frames,
        fmt_name="trailers_60s",
        aspect_ratio=1.778,
        has_audio=True,
        audio_stats={"ok": True, "mean_volume_db": -16.5, "max_volume_db": -1.2, "dynamic_range_db": 15.3},
    )
    ev_bad = score_trailer_frames_and_audio(
        bad_frames,
        fmt_name="tiktok_ugc_9x16",
        aspect_ratio=1.778,  # wrong aspect for vertical TikTok!
        has_audio=False,
        audio_stats={"ok": False},
    )

    checks = {
        "great_trailer_scores_ge_8_5": ev_great["score_0_10"] >= 8.5 and ev_great["tier"] == "great",
        "bad_black_static_silent_scores_lt_2": ev_bad["score_0_10"] <= 1.5 and ev_bad["tier"] == "bad",
        "bad_catches_cold_open_static_aspect_audio": (
            any("cold_open" in d for d in ev_bad["defects"])
            and any("static" in d for d in ev_bad["defects"])
            and any("wrong_aspect" in d for d in ev_bad["defects"])
            and any("audio" in d for d in ev_bad["defects"])
        ),
    }
    wrong = sum(1 for v in checks.values() if not v)
    return {
        "schema": SCHEMA,
        "self_test_pass": wrong == 0,
        "WrongAcc": wrong,
        "great_score": ev_great["score_0_10"],
        "bad_score": ev_bad["score_0_10"],
        "bad_defects": ev_bad["defects"],
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CereWorld Mel Live 30-MP4 Trailer & Ad Critic")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    args = ap.parse_args(argv)

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.run:
        res = run_live_trailer_audit(out_path=args.out)
        compact = {k: v for k, v in res.items() if k != "videos"}
        print(json.dumps(compact, indent=2))
        return 0 if res["ok"] else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
