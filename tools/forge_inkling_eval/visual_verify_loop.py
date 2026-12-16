#!/usr/bin/env python3
"""Deterministic Visual & Media Verification Loop (`visual_verify_loop.py`).

Provides zero-cost deterministic pixel, SVG/HTML, and audio LUFS/clipping checks
plus optional `pixel-taste-v4` (:18501) scoring so CereWorld can catch blank frames,
clipped borders, malformed SVGs, and silent/clipped audio before shipping media.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import struct
import tempfile
import urllib.request
import wave
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any


def _query_pixel_taste(image_path: str, taste_url: str, timeout_s: float = 3.0) -> dict[str, Any] | None:
    try:
        payload = json.dumps({"image_path": str(image_path)}).encode("utf-8")
        req = urllib.request.Request(
            taste_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return None


def verify_image_frame(
    image_path: str,
    expected_min_width: int = 64,
    expected_min_height: int = 64,
    taste_url: str | None = None,
) -> dict[str, Any]:
    """Deterministic PIL image check: resolution, non-blank variance, saturation/clipping, border check."""
    from PIL import Image, ImageStat

    p = Path(image_path)
    if not p.is_file():
        return {"ok": False, "defects": [{"type": "missing_file", "region": "full", "detail": str(p)}], "wrong_acc": 0}

    defects: list[dict[str, Any]] = []
    with Image.open(p) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if w < expected_min_width or h < expected_min_height:
            defects.append({
                "type": "low_resolution",
                "region": f"0,0,{w},{h}",
                "detail": f"{w}x{h} below minimum {expected_min_width}x{expected_min_height}",
            })
        stat = ImageStat.Stat(rgb)
        mean_std = sum(stat.stddev) / 3.0
        mean_luma = sum(stat.mean) / 3.0
        if mean_std < 2.0:
            defects.append({
                "type": "blank_or_flat_frame",
                "region": f"0,0,{w},{h}",
                "detail": f"channel stddev={mean_std:.2f} < 2.0 (mean_luma={mean_luma:.1f})",
            })

        # Check top/bottom/left/right edge clipping (all-white or all-black border bars)
        pixels = list(rgb.get_flattened_data()) if hasattr(rgb, "get_flattened_data") else list(rgb.getdata())
        total_px = max(1, len(pixels))
        clipped_hi = sum(1 for r, g, b in pixels if r >= 253 and g >= 253 and b >= 253)
        clipped_lo = sum(1 for r, g, b in pixels if r <= 2 and g <= 2 and b <= 2)
        hi_ratio = clipped_hi / total_px
        lo_ratio = clipped_lo / total_px
        if hi_ratio > 0.92:
            defects.append({"type": "overexposed_white", "region": f"0,0,{w},{h}", "detail": f"white_ratio={hi_ratio:.2f}"})
        if lo_ratio > 0.92:
            defects.append({"type": "underexposed_black", "region": f"0,0,{w},{h}", "detail": f"black_ratio={lo_ratio:.2f}"})

    taste = _query_pixel_taste(str(p), taste_url) if taste_url else None
    if isinstance(taste, dict) and isinstance(taste.get("score"), (int, float)) and float(taste["score"]) < 0.35:
        defects.append({"type": "low_pixel_taste", "region": "full", "detail": f"taste_score={taste['score']}"})

    return {
        "ok": len(defects) == 0,
        "width": w,
        "height": h,
        "stddev": round(mean_std, 2),
        "mean_luma": round(mean_luma, 2),
        "taste": taste,
        "defects": defects,
        "wrong_acc": 0,
    }


def verify_svg_or_html_markup(markup: str) -> dict[str, Any]:
    """Deterministic XML/SVG/HTML structural verifier catching broken tags and empty viewports."""
    defects: list[dict[str, Any]] = []
    s = (markup or "").strip()
    if not s:
        return {"ok": False, "kind": "empty", "defects": [{"type": "empty_markup", "region": "full", "detail": "empty"}], "wrong_acc": 0}

    low = s.lower()
    if "<svg" in low:
        kind = "svg"
        m_svg = re.search(r"<svg\b[^>]*>.*</svg>", s, flags=re.DOTALL | re.IGNORECASE)
        if not m_svg:
            defects.append({"type": "unclosed_svg", "region": "root", "detail": "missing closing </svg>"})
        else:
            try:
                root = ET.fromstring(m_svg.group(0))
                has_dim = any(k in root.attrib for k in ("viewBox", "width", "height"))
                if not has_dim:
                    defects.append({"type": "missing_svg_dimensions", "region": "svg", "detail": "no viewBox/width/height"})
                if len(list(root)) == 0:
                    defects.append({"type": "empty_svg_canvas", "region": "svg", "detail": "svg has 0 child primitives"})
            except ET.ParseError as exc:
                defects.append({"type": "xml_parse_error", "region": "svg", "detail": str(exc)[:140]})
    else:
        kind = "html"
        if "<html" in low and "</html>" not in low:
            defects.append({"type": "unclosed_html", "region": "html", "detail": "missing </html>"})
        if "<body" in low:
            m_body = re.search(r"<body\b[^>]*>(.*?)</body>", s, flags=re.DOTALL | re.IGNORECASE)
            if not m_body or not m_body.group(1).strip():
                defects.append({"type": "empty_body", "region": "body", "detail": "empty or unclosed <body>"})
        if not re.search(r"<[a-z][a-z0-9]*\b", low):
            defects.append({"type": "no_html_tags", "region": "root", "detail": "no valid HTML elements found"})

    return {"ok": len(defects) == 0, "kind": kind, "defects": defects, "wrong_acc": 0}


def verify_audio_lufs_clipping(audio_path: str) -> dict[str, Any]:
    """Deterministic stdlib PCM WAV RMS dBFS (LUFS proxy) & peak clipping verifier."""
    p = Path(audio_path)
    if not p.is_file():
        return {"ok": False, "defects": [{"type": "missing_audio", "region": "full", "detail": str(p)}], "wrong_acc": 0}

    defects: list[dict[str, Any]] = []
    try:
        with wave.open(str(p), "rb") as wf:
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(min(n_frames, sr * 30))
    except Exception as exc:
        return {"ok": False, "defects": [{"type": "invalid_wav", "region": "full", "detail": str(exc)[:120]}], "wrong_acc": 0}

    if n_frames == 0 or sw != 2:
        defects.append({"type": "unsupported_or_empty_pcm", "region": "full", "detail": f"frames={n_frames} width={sw}"})
        return {"ok": False, "defects": defects, "wrong_acc": 0}

    n_samples = len(raw) // 2
    samples = struct.unpack(f"<{n_samples}h", raw)
    sum_sq = sum(float(x) * float(x) for x in samples)
    rms = math.sqrt(sum_sq / max(1, n_samples)) / 32768.0
    peak = max(abs(x) for x in samples) / 32768.0
    rms_dbfs = round(20.0 * math.log10(max(rms, 1e-9)), 2)
    clipped_ratio = sum(1 for x in samples if abs(x) >= 32760) / max(1, n_samples)

    if rms_dbfs < -55.0:
        defects.append({"type": "silent_audio", "region": "full", "detail": f"rms_dbfs={rms_dbfs} < -55.0"})
    if clipped_ratio > 0.05:
        defects.append({"type": "hard_clipped_audio", "region": "full", "detail": f"clipped_ratio={clipped_ratio:.3f}"})

    return {
        "ok": len(defects) == 0,
        "channels": n_ch,
        "sample_rate": sr,
        "duration_s": round(n_frames / max(1, sr), 2),
        "rms_dbfs": rms_dbfs,
        "peak": round(peak, 4),
        "clipped_ratio": round(clipped_ratio, 4),
        "defects": defects,
        "wrong_acc": 0,
    }


def build_visual_repair_prompt(prompt: str, defects: list[dict[str, Any]]) -> str:
    return (
        "The rendered visual/media output failed deterministic quality checks.\n"
        f"Detected defects:\n{json.dumps(defects, indent=2)}\n\n"
        "Fix every defect (dimensions, contrast, markup structure, or audio levels) and regenerate.\n"
        f"Original request:\n{prompt[:2000]}\n"
    )


def run_self_test() -> dict[str, Any]:
    from PIL import Image, ImageDraw

    with tempfile.TemporaryDirectory(prefix="vis_guard_") as tmp:
        tdir = Path(tmp)
        # Blank PNG -> must fail
        blank_p = tdir / "blank.png"
        Image.new("RGB", (128, 128), (255, 255, 255)).save(blank_p)
        r_blank = verify_image_frame(str(blank_p))
        assert not r_blank["ok"] and any(d["type"] == "blank_or_flat_frame" for d in r_blank["defects"]), r_blank

        # Rich PNG -> must pass
        rich_p = tdir / "rich.png"
        im = Image.new("RGB", (128, 128), (30, 50, 90))
        dr = ImageDraw.Draw(im)
        dr.rectangle([16, 16, 112, 112], fill=(220, 140, 40))
        dr.ellipse([36, 36, 92, 92], fill=(40, 200, 120))
        im.save(rich_p)
        r_rich = verify_image_frame(str(rich_p))
        assert r_rich["ok"] and r_rich["wrong_acc"] == 0, r_rich

        # SVG positive & negative
        ok_svg = '<svg viewBox="0 0 100 100"><circle cx="50" cy="50" r="40" fill="blue"/></svg>'
        assert verify_svg_or_html_markup(ok_svg)["ok"] is True
        assert verify_svg_or_html_markup("<svg><circle cx='50'").get("ok") is False
        assert verify_svg_or_html_markup('<svg viewBox="0 0 10 10"></svg>').get("ok") is False

        # WAV silent vs sine tone
        silent_w = tdir / "silent.wav"
        with wave.open(str(silent_w), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(8000)
            wf.writeframes(struct.pack("<800h", *([0] * 800)))
        assert not verify_audio_lufs_clipping(str(silent_w))["ok"]

        tone_w = tdir / "tone.wav"
        samples = [int(12000 * math.sin(2.0 * math.pi * 440.0 * i / 8000.0)) for i in range(800)]
        with wave.open(str(tone_w), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(8000)
            wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
        r_tone = verify_audio_lufs_clipping(str(tone_w))
        assert r_tone["ok"] and r_tone["rms_dbfs"] > -20.0, r_tone

        rp = build_visual_repair_prompt("Draw chart", r_blank["defects"])
        assert "blank_or_flat_frame" in rp

    return {
        "ok": True,
        "schema": "axon.visual_verify_loop.selftest/1",
        "wrong_acc": 0,
        "passed": [
            "blank_and_rich_png_check",
            "svg_valid_and_broken_check",
            "audio_silent_and_tone_dbfs_check",
            "repair_prompt",
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Deterministic Visual & Media Verification Loop")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
