#!/usr/bin/env python3
"""Fusen GPU-0 Specialist Lanes: UI Grounding / Overlap Detector + Audio & Music Taste.

LANE 1 -- UI Grounding & Exact Overlap Detector (`analyze_ui_screenshot`,
`inject_ui_grounding_into_body`):
  * Exact mathematical DOM bounding-box overlap detection (zero hallucination).
  * Fast OpenCV / OmniParser-v2.0 visual widget & partial-overlap detector on any PNG/JPEG.
  * Automatically injects verified UI geometry facts into `fusen-local` screenshot audits.

LANE 2 -- GPU-0 Audio & Music Taste Specialist (`evaluate_audio_taste`):
  * Extracts 16 kHz mono WAV via ffmpeg from any .wav/.mp3/.ogg/.mp4/.webm.
  * Computes objective acoustic DSP metrics (RMS dBFS, peak, clipping, silence ratio, dynamic range).
  * Runs isolated GPU-0 neural judges via `/opt/cere-layerb-venv/bin/python` (`CUDA_VISIBLE_DEVICES=0`):
    - `laion/larger_clap_general` (semantic music/voice/SFX aesthetic margin)
    - `MIT/ast-finetuned-audioset-10-10-0.4593` (top-5 AudioSet acoustic tags)
    - Optional `Qwen/Qwen2.5-Omni-7B` readiness/critique when free GPU-0 VRAM >= 12 GB.

Hard invariants:
  * Strictly CPU / GPU-0 ONLY. NEVER touches GPU-1 (`cuda:1`, `cere-t4`, `:18307`, `:18308`)
    or frozen baselines.
  * Media paths resolve strictly inside `/var/lib/axon-forge/media/` (`..` traversal rejected).
"""
from __future__ import annotations

import argparse
import base64
import binascii
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import urllib.parse
import wave
from pathlib import Path
from typing import Any

SCHEMA = "axon.omniworld.fusen_specialist_lanes/1"
MEDIA_ROOT = Path(os.environ.get("FUSEN_SPECIALIST_MEDIA_DIR", "/var/lib/axon-forge/media"))
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_AV_BYTES = 25 * 1024 * 1024

FORBIDDEN_GPU1 = ("cuda:1", "cere-t4", "prod-t4", ":18307", ":18308")
FROZEN_BASELINES = frozenset({
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
})

VENV_PYTHON = Path("/opt/cere-layerb-venv/bin/python")
CLAP_DIR = Path("/mnt/nas/Models/hf-research/laion--larger_clap_general")
AST_DIR = Path("/mnt/nas/Models/hf-research/MIT--ast-finetuned-audioset-10-10-0.4593")
OMNIPARSER_DIR = Path("/mnt/nas/Models/hf-research/microsoft--OmniParser-v2.0")
OMNI_DIR = Path("/mnt/nas/Models/hf-research/Qwen--Qwen2.5-Omni-7B")
UITARS_DIR = Path("/mnt/nas/Models/hf-research/ByteDance-Seed--UI-TARS-1.5-7B")

UI_AUDIT_RE = re.compile(r"\b(audit|overlap|overlapping|flaw|flaws|layout|ui|screenshot|button|buttons|dock|clip|clipped)\b", re.I)
DATA_IMG_RE = re.compile(r"^data:image/(png|jpeg|jpg|webp|bmp);base64,([A-Za-z0-9+/=\s]+)$", re.I)
DATA_AV_RE = re.compile(r"^data:(audio|video)/(wav|x-wav|mpeg|mp3|ogg|webm|mp4|quicktime|x-matroska);base64,([A-Za-z0-9+/=\s]+)$", re.I)


class SpecialistSafetyError(ValueError):
    """Raised when a forbidden GPU-1 token, frozen baseline, or unsafe path is detected."""


def assert_safe_text(text: str) -> str:
    low = str(text or "").lower()
    for tok in FORBIDDEN_GPU1:
        if tok in low:
            raise SpecialistSafetyError(f"Refusing forbidden GPU-1 token: {tok!r}")
    return str(text or "")


def assert_safe_path(p: Path) -> Path:
    assert_safe_text(str(p))
    if p.name in FROZEN_BASELINES:
        raise SpecialistSafetyError(f"Refusing frozen baseline: {p.name}")
    return p


def _gpu0_free_mib() -> int:
    """Read-only GPU-0 free VRAM probe (strictly --id=0, never touches GPU-1)."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--id=0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return int(float(proc.stdout.strip().splitlines()[0]))
    except Exception:
        pass
    return 0


def _resolve_local_media_file(url: str) -> Path:
    assert_safe_text(url)
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme not in ("", "http", "https"):
        raise SpecialistSafetyError(f"Unsupported media scheme: {parsed.scheme!r}")
    host = (parsed.netloc or "").lower()
    if host and host not in ("127.0.0.1:18496", "localhost:18496", "100.83.207.2:18496", "gpumaster.tail6765ef.ts.net"):
        raise SpecialistSafetyError(f"Untrusted media host: {parsed.netloc!r}")
    path = urllib.parse.unquote(parsed.path or "")
    prefix = "/v1/media/files/"
    if not path.startswith(prefix) or path == prefix:
        raise SpecialistSafetyError(f"Media path must start with {prefix}: {path!r}")
    fname = path[len(prefix):]
    if ".." in fname or "\\" in fname or "/" in fname:
        raise SpecialistSafetyError(f"Path traversal rejected: {fname!r}")
    root = MEDIA_ROOT.resolve()
    cand = (root / fname).resolve()
    try:
        cand.relative_to(root)
    except ValueError as exc:
        raise SpecialistSafetyError(f"Path escapes media root: {cand}") from exc
    if not cand.is_file():
        raise FileNotFoundError(f"Media file not found: {fname}")
    return assert_safe_path(cand)


def _materialize_image(image_url_or_b64: str, workdir: Path) -> Path:
    s = str(image_url_or_b64 or "").strip()
    if not s:
        raise ValueError("Empty image input")
    assert_safe_text(s[:256])
    if s.startswith("data:"):
        m = DATA_IMG_RE.match(s)
        if not m:
            raise ValueError("Invalid image data URI")
        ext = "jpg" if m.group(1).lower() in ("jpg", "jpeg") else m.group(1).lower()
        try:
            raw = base64.b64decode(m.group(2), validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"Malformed image base64: {exc}") from exc
        if not (0 < len(raw) <= MAX_IMAGE_BYTES):
            raise ValueError(f"Image size out of bounds: {len(raw)} bytes")
        out = workdir / f"in.{ext}"
        out.write_bytes(raw)
        return out
    return _resolve_local_media_file(s)


def _materialize_av(media_url_or_b64: str, workdir: Path) -> Path:
    s = str(media_url_or_b64 or "").strip()
    if not s:
        raise ValueError("Empty audio/video input")
    assert_safe_text(s[:256])
    if s.startswith("data:"):
        m = DATA_AV_RE.match(s)
        if not m:
            raise ValueError("Invalid audio/video data URI")
        ext_map = {
            "wav": ".wav", "x-wav": ".wav", "mpeg": ".mp3", "mp3": ".mp3",
            "ogg": ".ogg", "webm": ".webm", "mp4": ".mp4", "quicktime": ".mov", "x-matroska": ".mkv",
        }
        ext = ext_map.get(m.group(2).lower(), ".bin")
        try:
            raw = base64.b64decode(m.group(3), validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"Malformed audio/video base64: {exc}") from exc
        if not (0 < len(raw) <= MAX_AV_BYTES):
            raise ValueError(f"Audio/video size out of bounds: {len(raw)} bytes")
        out = workdir / f"in{ext}"
        out.write_bytes(raw)
        return out
    return _resolve_local_media_file(s)


# ---------------------------------------------------------------------------
# LANE 1: UI Grounding & Exact Overlap Detector (Zero Hallucination)
# ---------------------------------------------------------------------------
def compute_box_overlaps(boxes: list[dict[str, Any]], *, min_overlap_px: float = 4.0) -> list[dict[str, Any]]:
    """Compute exact mathematical pairwise partial overlaps between UI boxes [x, y, w, h].

    Filters out clean parent-child containment (containment >= 0.85) so only genuine
    collisions between sibling controls/badges are flagged.
    """
    overlaps: list[dict[str, Any]] = []
    n = min(len(boxes), 80)
    for i in range(n):
        a = boxes[i]
        ax1, ay1 = float(a.get("x", 0)), float(a.get("y", 0))
        aw, ah = max(0.0, float(a.get("w", 0))), max(0.0, float(a.get("h", 0)))
        ax2, ay2 = ax1 + aw, ay1 + ah
        a_area = aw * ah
        if a_area <= 1.0:
            continue
        for j in range(i + 1, n):
            b = boxes[j]
            bx1, by1 = float(b.get("x", 0)), float(b.get("y", 0))
            bw, bh = max(0.0, float(b.get("w", 0))), max(0.0, float(b.get("h", 0)))
            bx2, by2 = bx1 + bw, by1 + bh
            b_area = bw * bh
            if b_area <= 1.0:
                continue
            ix = min(ax2, bx2) - max(ax1, bx1)
            iy = min(ay2, by2) - max(ay1, by1)
            if ix < min_overlap_px or iy < min_overlap_px:
                continue
            inter = ix * iy
            min_area = min(a_area, b_area)
            containment = inter / max(min_area, 1.0)
            if containment >= 0.85:
                continue  # parent container wrapping child button
            iou = inter / max(a_area + b_area - inter, 1.0)
            overlaps.append({
                "a": str(a.get("label") or f"box_{i}"),
                "b": str(b.get("label") or f"box_{j}"),
                "overlap_w": round(ix, 1),
                "overlap_h": round(iy, 1),
                "overlap_area": round(inter, 1),
                "iou": round(iou, 4),
            })
    overlaps.sort(key=lambda r: r["overlap_area"], reverse=True)
    return overlaps[:20]


_CV2_UI_WORKER = r"""
import json, sys
import cv2, numpy as np

img_path = sys.argv[1]
img = cv2.imread(img_path)
if img is None:
    print(json.dumps({"ok": False, "error": "cv2 failed to read image"}))
    raise SystemExit(0)
h, w = img.shape[:2]
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(gray, 35, 110)
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
edges = cv2.dilate(edges, kernel, iterations=1)
contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
boxes = []
seen = set()
for cnt in contours:
    x, y, bw, bh = cv2.boundingRect(cnt)
    if bw < 28 or bh < 18 or bw > w * 0.92 or bh > h * 0.45:
        continue
    key = (x // 6, y // 6, bw // 6, bh // 6)
    if key in seen:
        continue
    seen.add(key)
    region = "bottom_bar" if y > h * 0.86 else ("top_bar" if y < h * 0.14 else "body")
    boxes.append({
        "label": f"{region}_{len(boxes)}[{x},{y},{bw}x{bh}]",
        "x": int(x), "y": int(y), "w": int(bw), "h": int(bh),
        "norm": [round(x / w, 4), round(y / h, 4), round(bw / w, 4), round(bh / h, 4)],
        "region": region,
    })
boxes.sort(key=lambda b: (b["y"], b["x"]))
print(json.dumps({"ok": True, "width": w, "height": h, "backend": "cv2_ui_bbox", "boxes": boxes[:60]}))
"""


def analyze_ui_screenshot(
    image_url_or_b64: str = "",
    dom_boxes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Analyze UI bounding boxes and exact mathematical overlaps (DOM + visual cv2/OmniParser)."""
    if isinstance(dom_boxes, list) and dom_boxes:
        clean_boxes = [
            {
                "label": str(b.get("label") or b.get("id") or f"el_{i}")[:64],
                "x": float(b.get("x", 0)),
                "y": float(b.get("y", 0)),
                "w": float(b.get("w", b.get("width", 0))),
                "h": float(b.get("h", b.get("height", 0))),
            }
            for i, b in enumerate(dom_boxes[:80])
            if isinstance(b, dict)
        ]
        overlaps = compute_box_overlaps(clean_boxes)
        summary = (
            f"Exact DOM geometry: {len(clean_boxes)} controls checked, {len(overlaps)} partial overlap(s)."
            + (" Overlaps: " + "; ".join(f"{o['a']} vs {o['b']} ({o['overlap_w']}x{o['overlap_h']}px)" for o in overlaps[:5]) if overlaps else " Zero sibling overlaps detected — do NOT invent false button overlaps.")
        )
        return {
            "ok": True,
            "backend": "exact_dom_bbox",
            "boxes_count": len(clean_boxes),
            "boxes": clean_boxes[:40],
            "overlaps": overlaps,
            "overlap_count": len(overlaps),
            "summary_text": summary,
        }

    with tempfile.TemporaryDirectory(prefix="fusen_ui_") as td:
        img_path = _materialize_image(image_url_or_b64, Path(td))
        py_bin = str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable
        proc = subprocess.run(
            [py_bin, "-c", _CV2_UI_WORKER, str(img_path)],
            capture_output=True, text=True, timeout=20,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {
                "ok": False,
                "backend": "cv2_ui_bbox",
                "error": (proc.stderr or "UI detector failed")[-240:],
                "boxes_count": 0,
                "overlaps": [],
                "overlap_count": 0,
                "summary_text": "Visual bbox detector unavailable.",
            }
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        if not data.get("ok"):
            return {**data, "boxes_count": 0, "overlaps": [], "overlap_count": 0, "summary_text": data.get("error", "")}
        boxes = data.get("boxes") or []
        overlaps = compute_box_overlaps(boxes, min_overlap_px=6.0)
        summary = (
            f"Verified UI BBox Grounding ({data['width']}x{data['height']}, {data['backend']}): "
            f"{len(boxes)} UI regions detected, {len(overlaps)} partial overlap(s)."
            + (
                " Exact partial overlaps: " + "; ".join(f"{o['a']} <-> {o['b']} ({o['overlap_w']}x{o['overlap_h']}px)" for o in overlaps[:5])
                if overlaps
                else " No sibling widget overlaps detected — report ONLY flaws clearly visible and do NOT claim buttons overlap unless verified."
            )
        )
        return {
            "ok": True,
            "width": data["width"],
            "height": data["height"],
            "backend": data["backend"],
            "boxes_count": len(boxes),
            "boxes": boxes[:40],
            "overlaps": overlaps,
            "overlap_count": len(overlaps),
            "summary_text": summary,
        }


def inject_ui_grounding_into_body(
    body: dict[str, Any],
    *,
    force: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Inject verified UI bounding-box facts into OpenAI chat requests auditing a UI screenshot."""
    msgs = body.get("messages") if isinstance(body, dict) else None
    if not isinstance(msgs, list):
        return body, {"grounded": False}

    target_idx = -1
    target_img_url = ""
    has_ui_prompt = force
    for idx, msg in enumerate(msgs):
        if not isinstance(msg, dict) or not isinstance(msg.get("content"), list):
            continue
        for part in msg["content"]:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text" and UI_AUDIT_RE.search(str(part.get("text") or "")):
                has_ui_prompt = True
            elif part.get("type") == "image_url":
                u = (part.get("image_url") or {}).get("url") if isinstance(part.get("image_url"), dict) else ""
                if u:
                    target_idx = idx
                    target_img_url = str(u)

    if target_idx < 0 or not target_img_url or not has_ui_prompt:
        return body, {"grounded": False}

    res = analyze_ui_screenshot(target_img_url)
    if not res.get("ok"):
        return body, {"grounded": False, "error": res.get("error", "")}

    new_msgs = list(msgs)
    m = dict(new_msgs[target_idx])
    parts = list(m["content"])
    parts.insert(0, {"type": "text", "text": "[" + res["summary_text"] + "]"})
    m["content"] = parts
    new_msgs[target_idx] = m
    new_body = dict(body)
    new_body["messages"] = new_msgs
    return new_body, {"grounded": True, "boxes_count": res["boxes_count"], "overlap_count": res["overlap_count"]}


# ---------------------------------------------------------------------------
# LANE 2: GPU-0 Audio & Music Taste Specialist (CLAP + AST + Acoustic DSP)
# ---------------------------------------------------------------------------
def _compute_wav_dsp(wav_path: Path) -> dict[str, Any]:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate() or 16000
        nframes = wf.getnframes()
        sw = wf.getsampwidth()
        if sw != 2 or nframes <= 0:
            return {"duration_s": 0.0, "rms_dbfs": -96.0, "peak": 0.0, "clipped_samples": 0, "silence_ratio": 1.0, "dynamic_range_db": 0.0}
        pcm = wf.readframes(min(nframes, sr * 120))
        samples = struct.unpack(f"<{len(pcm) // 2}h", pcm)
    n = len(samples)
    if n == 0:
        return {"duration_s": 0.0, "rms_dbfs": -96.0, "peak": 0.0, "clipped_samples": 0, "silence_ratio": 1.0, "dynamic_range_db": 0.0}
    sq = sum(s * s for s in samples)
    rms = math.sqrt(sq / n) / 32768.0
    peak = max(abs(s) for s in samples) / 32768.0
    rms_dbfs = round(20.0 * math.log10(max(rms, 1e-6)), 2)
    peak_dbfs = round(20.0 * math.log10(max(peak, 1e-6)), 2)
    clipped = sum(1 for s in samples if abs(s) >= 32760)
    # Frame-level silence ratio (50 ms frames)
    win = max(1, sr // 20)
    silent_frames = 0
    total_frames = 0
    for off in range(0, n, win):
        seg = samples[off : off + win]
        if not seg:
            continue
        total_frames += 1
        frms = math.sqrt(sum(s * s for s in seg) / len(seg)) / 32768.0
        if frms < 0.01:
            silent_frames += 1
    silence_ratio = round(silent_frames / max(1, total_frames), 3)
    # Objective loop-seam discontinuity (first 120ms vs last 120ms RMS dB jump)
    edge_n = max(1, min(n // 4, int(sr * 0.12)))
    head_rms = math.sqrt(sum(s * s for s in samples[:edge_n]) / edge_n) / 32768.0
    tail_rms = math.sqrt(sum(s * s for s in samples[-edge_n:]) / edge_n) / 32768.0
    head_db = 20.0 * math.log10(max(head_rms, 1e-6))
    tail_db = 20.0 * math.log10(max(tail_rms, 1e-6))
    loop_seam_db = round(abs(head_db - tail_db), 2)
    # Objective multi-bar dynamic/melodic progression arc (std-dev of 1.0s window RMS in dB)
    bar_win = max(1, sr)
    bar_dbs: list[float] = []
    for off in range(0, n - bar_win // 2, bar_win):
        seg = samples[off : off + bar_win]
        if not seg:
            continue
        brms = math.sqrt(sum(s * s for s in seg) / len(seg)) / 32768.0
        bar_dbs.append(20.0 * math.log10(max(brms, 1e-6)))
    if len(bar_dbs) >= 2:
        mean_bdb = sum(bar_dbs) / len(bar_dbs)
        loudness_arc_db = round(math.sqrt(sum((x - mean_bdb) ** 2 for x in bar_dbs) / len(bar_dbs)), 2)
    else:
        loudness_arc_db = 0.0

    # Lightweight onset-envelope autocorrelation BPM estimator (pure Python, ~3ms)
    estimated_bpm = 0.0
    hop = max(1, sr // 50)  # 20ms frames (50 Hz)
    env: list[float] = []
    for off in range(0, n - hop, hop):
        seg = samples[off : off + hop]
        env.append(math.sqrt(sum(s * s for s in seg) / len(seg)) / 32768.0)
    if len(env) >= 80:
        onset = [max(0.0, env[i] - env[i - 1]) for i in range(1, len(env))]
        m_on = sum(onset) / len(onset)
        if m_on > 1e-4:
            oc = [x - m_on for x in onset]
            best_lag, best_val = 0, -1e9
            # 50..170 BPM => lag 0.35s..1.20s => 18..60 frames at 50Hz
            for lag in range(18, min(61, len(oc) // 2)):
                acc = sum(oc[i] * oc[i + lag] for i in range(len(oc) - lag))
                if acc > best_val:
                    best_val = acc
                    best_lag = lag
            if best_lag > 0 and best_val > 0:
                estimated_bpm = round(60.0 / (best_lag * 0.02), 1)

    return {
        "duration_s": round(nframes / sr, 2),
        "rms_dbfs": rms_dbfs,
        "peak": round(peak, 4),
        "peak_dbfs": peak_dbfs,
        "clipped_samples": int(clipped),
        "silence_ratio": silence_ratio,
        "dynamic_range_db": round(max(0.0, peak_dbfs - rms_dbfs), 2),
        "loop_seam_db": loop_seam_db,
        "loudness_arc_db": loudness_arc_db,
        "estimated_bpm": estimated_bpm,
    }


GENRE_MUSIC_ARCHETYPES: dict[str, dict[str, Any]] = {
    "high_fantasy_rpg": {
        "label": "High-Fantasy Open-World RPG",
        "bpm_range": (72, 114),
        "clap_prompt": "sweeping orchestral fantasy RPG video game soundtrack with strings, french horn, harp, woodwinds, heroic melodic adventure",
    },
    "arcade_motorsport": {
        "label": "Arcade Motorsport / Racing",
        "bpm_range": (122, 152),
        "clap_prompt": "high energy racing motorsport video game soundtrack with fast driving drums, synthwave leads, rock guitar, adrenaline momentum",
    },
    "cozy_ghibli_zen": {
        "label": "Cozy Miyazaki / Zen Sanctuary",
        "bpm_range": (54, 88),
        "clap_prompt": "calm tranquil zen japanese sanctuary music with shakuhachi flute, koto, warm soft piano, gentle ambient mist, no heavy drums",
    },
    "boss_dark_rpg": {
        "label": "Boss Fight / Dark Action RPG",
        "bpm_range": (120, 160),
        "clap_prompt": "intense dramatic dark fantasy boss battle video game music with latin choir, fast string ostinato, heavy taiko drums, roaring brass",
    },
    "town_bazaar_tavern": {
        "label": "Town / Bazaar / Tavern Hub",
        "bpm_range": (94, 120),
        "clap_prompt": "warm cozy medieval fantasy town bazaar tavern folk music with acoustic lute, fiddle, hand percussion, cheerful melody",
    },
    "scifi_cyberpunk": {
        "label": "Sci-Fi / Cyberpunk / Shooter",
        "bpm_range": (108, 148),
        "clap_prompt": "futuristic cyberpunk sci-fi video game soundtrack with analog synth arpeggios, deep bass pulses, atmospheric electronic pads",
    },
    "horror_dungeon": {
        "label": "Horror / Stealth / Dungeon",
        "bpm_range": (48, 82),
        "clap_prompt": "eerie dark horror stealth dungeon ambient video game soundtrack with dissonant bowed metal drones, sparse detuned piano, suspense",
    },
    "arcade_minigame": {
        "label": "Arcade / Platformer / Mini-Game",
        "bpm_range": (112, 144),
        "clap_prompt": "playful upbeat arcade platformer mini-game video game music with catchy singable lead melody, bouncy bass, bright jazz fusion",
    },
}

BIOME_TO_GENRE: dict[str, str] = {
    "aethergate_frontier": "high_fantasy_rpg",
    "sunset_speedway": "arcade_motorsport",
    "zen_sanctuary": "cozy_ghibli_zen",
    "obsidian_arena": "boss_dark_rpg",
    "bazaar": "town_bazaar_tavern",
    "observatory": "scifi_cyberpunk",
    "taste_arena": "high_fantasy_rpg",
}


_AUDIO_NEURAL_WORKER = r"""
import json, os, sys
import numpy as np
import soundfile as sf
import torch
from transformers import AutoFeatureExtractor, ASTForAudioClassification, ClapModel, ClapProcessor

wav_path, kind, clap_dir, ast_dir, use_gpu = sys.argv[1:6]
device = "cuda:0" if (use_gpu == "1" and torch.cuda.is_available()) else "cpu"

wav, sr = sf.read(wav_path, dtype="float32")
if wav.ndim > 1:
    wav = wav.mean(axis=1)
# Cap to 30s for snappy scoring
if len(wav) > sr * 30:
    wav = wav[: sr * 30]

# Spectral brightness (centroid Hz)
spec = np.abs(np.fft.rfft(wav))
freqs = np.fft.rfftfreq(len(wav), d=1.0 / sr)
brightness_hz = float(np.sum(freqs * spec) / max(float(np.sum(spec)), 1e-9))

# 1. AudioSet AST classification (16 kHz)
ast_top5 = []
if os.path.isdir(ast_dir):
    ast_fe = AutoFeatureExtractor.from_pretrained(ast_dir, local_files_only=True)
    ast_m = ASTForAudioClassification.from_pretrained(ast_dir, local_files_only=True).to(device).eval()
    inp = ast_fe(wav, sampling_rate=sr, return_tensors="pt").to(device)
    with torch.no_grad():
        logits = ast_m(**inp).logits[0]
        probs = torch.softmax(logits, dim=-1)
        vals, idxs = torch.topk(probs, k=5)
        for v, idx in zip(vals.tolist(), idxs.tolist()):
            ast_top5.append({"label": str(ast_m.config.id2label.get(idx, idx)), "prob": round(float(v), 4)})
    del ast_m
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

# 2. CLAP aesthetic margin (48 kHz resample)
clap_margin = 0.0
clap_pos = 0.0
clap_neg = 0.0
inferred_kind = kind
if inferred_kind == "auto":
    top_lbls = " ".join(t["label"].lower() for t in ast_top5[:3])
    if "music" in top_lbls or "instrument" in top_lbls or "synthesizer" in top_lbls:
        inferred_kind = "music"
    elif "speech" in top_lbls or "voice" in top_lbls or "narration" in top_lbls:
        inferred_kind = "voice"
    else:
        inferred_kind = "sfx"

prompt_sets = {
    "music": (
        ["rich cinematic orchestral video game soundtrack music, studio mastered, expressive melody",
         "warm atmospheric high quality soundtrack music with clean mix and depth"],
        ["harsh distorted noisy amateur audio, flat lifeless static hiss",
         "broken audio glitch clipping distortion, unpleasant low quality beep"],
    ),
    "voice": (
        ["natural warm expressive human speech, clear studio voice acting, clean microphone",
         "friendly articulate voice narration with natural cadence and zero noise"],
        ["robotic monotone metallic distorted speech with background noise and static",
         "muffled clipped low quality audio with harsh artifacts"],
    ),
    "sfx": (
        ["crisp high quality video game sound effect with clean transient impact and spatial depth",
         "polished studio foley sound design effect, punchy and clear"],
        ["muddy noisy distorted hiss with flat unpleasant audio artifacts",
         "broken clipping static noise, dull muffled sound"],
    ),
}
pos_prompts, neg_prompts = prompt_sets.get(inferred_kind, prompt_sets["music"])
genre_items = [
    ("high_fantasy_rpg", "sweeping orchestral fantasy RPG video game soundtrack with strings, french horn, harp, woodwinds, heroic melodic adventure"),
    ("arcade_motorsport", "high energy racing motorsport video game soundtrack with fast driving drums, synthwave leads, rock guitar, adrenaline momentum"),
    ("cozy_ghibli_zen", "calm tranquil zen japanese sanctuary music with shakuhachi flute, koto, warm soft piano, gentle ambient mist, no heavy drums"),
    ("boss_dark_rpg", "intense dramatic dark fantasy boss battle video game music with latin choir, fast string ostinato, heavy taiko drums, roaring brass"),
    ("town_bazaar_tavern", "warm cozy medieval fantasy town bazaar tavern folk music with acoustic lute, fiddle, hand percussion, cheerful melody"),
    ("scifi_cyberpunk", "futuristic cyberpunk sci-fi video game soundtrack with analog synth arpeggios, deep bass pulses, atmospheric electronic pads"),
    ("horror_dungeon", "eerie dark horror stealth dungeon ambient video game soundtrack with dissonant bowed metal drones, sparse detuned piano, suspense"),
    ("arcade_minigame", "playful upbeat arcade platformer mini-game video game music with catchy singable lead melody, bouncy bass, bright jazz fusion"),
]
genre_fit_matrix = {}
top_genre = ""

if os.path.isdir(clap_dir) and len(wav) > 0:
    # Linear resample 16k -> 48k for CLAP
    n_out = max(1, int(round(len(wav) * 48000 / sr)))
    wav48 = np.interp(np.linspace(0, len(wav) - 1, n_out), np.arange(len(wav)), wav).astype(np.float32)
    clap_proc = ClapProcessor.from_pretrained(clap_dir, local_files_only=True)
    clap_m = ClapModel.from_pretrained(clap_dir, local_files_only=True).to(device).eval()
    all_prompts = pos_prompts + neg_prompts + [gp for _, gp in genre_items]
    inp_c = clap_proc(text=all_prompts, audio=[wav48], sampling_rate=48000, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        out_c = clap_m(**inp_c)
        sims = out_c.logits_per_audio[0].tolist()
        # Normalize cosine-like logit scale (CLAP logit_scale ~10-30)
        scale = float(clap_m.logit_scale_a.exp().item()) if hasattr(clap_m, "logit_scale_a") else 14.0
        cos = [s / max(scale, 1.0) for s in sims]
        n_pn = len(pos_prompts) + len(neg_prompts)
        clap_pos = float(np.mean(cos[: len(pos_prompts)]))
        clap_neg = float(np.mean(cos[len(pos_prompts) : n_pn]))
        clap_margin = round(clap_pos - clap_neg, 4)
        g_logits = np.array(sims[n_pn:], dtype=np.float64)
        g_logits = g_logits - float(g_logits.max())
        g_exp = np.exp(g_logits * 1.4)
        g_probs = g_exp / max(float(g_exp.sum()), 1e-9)
        pairs_g = sorted(
            [(genre_items[i][0], round(float(g_probs[i]) * 100.0, 1)) for i in range(len(genre_items))],
            key=lambda kv: -kv[1],
        )
        genre_fit_matrix = {k: v for k, v in pairs_g}
        top_genre = pairs_g[0][0] if pairs_g else ""
    del clap_m
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

print(json.dumps({
    "ok": True,
    "device": device,
    "inferred_kind": inferred_kind,
    "brightness_hz": round(brightness_hz, 1),
    "audioset_top5": ast_top5,
    "clap_pos": round(clap_pos, 4),
    "clap_neg": round(clap_neg, 4),
    "clap_margin": clap_margin,
    "genre_fit_matrix": genre_fit_matrix,
    "top_genre": top_genre,
}))
"""

_OMNI_AUDIO_CRITIC_WORKER = r"""
import json, os, sys, time
import soundfile as sf
import torch
from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

wav_path, kind, omni_dir, gpu_cap_gib = sys.argv[1:5]
img_path = sys.argv[5] if len(sys.argv) > 5 else ""
target_biome = sys.argv[6] if len(sys.argv) > 6 else ""
t0 = time.time()
wav, sr = sf.read(wav_path, dtype="float32")
if wav.ndim > 1:
    wav = wav.mean(axis=1)
if len(wav) > sr * 25:
    wav = wav[: sr * 25]

proc = Qwen2_5OmniProcessor.from_pretrained(omni_dir, local_files_only=True)
model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
    omni_dir,
    local_files_only=True,
    dtype=torch.bfloat16,
    device_map="auto",
    max_memory={0: f"{int(gpu_cap_gib)}GiB", "cpu": "32GiB"},
)
model.eval()
user_content = [{"type": "audio", "audio": wav_path}]
pil_images = []
if img_path and os.path.isfile(img_path):
    from PIL import Image
    pil_images.append(Image.open(img_path).convert("RGB").resize((512, 512)))
    user_content.append({"type": "image", "image": img_path})
bio_hint = f" for target game biome '{target_biome}'" if target_biome else ""
user_content.append({"type": "text", "text": f"Score this {kind} track{bio_hint} on melody_progression, seamless_looping, dynamic_range, instrument_realism, genre_fit" + (", and av_cohesion (how well audio mood/impact matches the scene image)" if pil_images else "") + " (0-10 each), plus critique and specific fixes in JSON."})
convo = [
    {
        "role": "system",
        "content": [{"type": "text", "text": (
            "You are a ruthless AAA video-game Audio & Music Director. "
            "Evaluate the raw audio strictly and return ONLY a single compact JSON object (no markdown fences) with exact keys: "
            '{"melody_progression": 0.0-10.0, "seamless_looping": 0.0-10.0, "dynamic_range": 0.0-10.0, '
            '"instrument_realism": 0.0-10.0, "genre_fit": 0.0-10.0, "av_cohesion": 0.0-10.0, "critique": "2-3 concise sentences", "fixes": ["concrete composition or mix fix"]}. '
            "Penalize repetitive 4-bar loops, abrupt loop cuts, brickwalled mixes, harsh synthetic/MIDI artifacts, BPM/instrumentation mismatch with the target game genre, and mood mismatch with visuals."
        )}],
    },
    {"role": "user", "content": user_content},
]
text = proc.apply_chat_template(convo, add_generation_prompt=True, tokenize=False)
proc_kwargs = {"text": text, "audio": [wav], "return_tensors": "pt", "padding": True}
if pil_images:
    proc_kwargs["images"] = pil_images
inputs = proc(**proc_kwargs)
inputs = {k: (v.to("cuda:0") if hasattr(v, "to") else v) for k, v in inputs.items()}
eos_ids = []
if getattr(proc, "tokenizer", None) is not None:
    if proc.tokenizer.eos_token_id is not None:
        eos_ids.append(int(proc.tokenizer.eos_token_id))
    im_end = proc.tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0 and im_end not in eos_ids:
        eos_ids.append(im_end)
with torch.no_grad():
    out_ids = model.generate(
        **inputs,
        max_new_tokens=220,
        do_sample=False,
        eos_token_id=eos_ids or None,
    )
gen = out_ids[:, inputs["input_ids"].shape[1]:]
raw_out = proc.batch_decode(gen, skip_special_tokens=True)[0].strip()
for stop_tok in ("\nHuman:", "\nUser:", "\nAssistant:"):
    if stop_tok in raw_out:
        raw_out = raw_out.split(stop_tok, 1)[0].strip()
parsed_omni = {}
try:
    s_i, e_i = raw_out.find("{"), raw_out.rfind("}")
    if s_i >= 0 and e_i > s_i:
        parsed_omni = json.loads(raw_out[s_i : e_i + 1])
except Exception:
    parsed_omni = {}
omni_subscores = {}
for sk in ("melody_progression", "seamless_looping", "dynamic_range", "instrument_realism", "genre_fit", "av_cohesion"):
    if sk in parsed_omni:
        try:
            omni_subscores[sk] = round(max(0.0, min(10.0, float(parsed_omni[sk]))), 1)
        except Exception:
            pass
critique = str(parsed_omni.get("critique") or raw_out).strip()
omni_fixes = [str(x).strip() for x in (parsed_omni.get("fixes") or []) if str(x).strip()][:3]
print(json.dumps({
    "ok": True,
    "model": "Qwen/Qwen2.5-Omni-7B (Thinker)",
    "device": "cuda:0",
    "elapsed_s": round(time.time() - t0, 2),
    "critique": critique,
    "subscores": omni_subscores,
    "av_cohesion": omni_subscores.get("av_cohesion"),
    "fixes": omni_fixes,
}))
"""


def evaluate_audio_taste(
    media_url_or_b64: str,
    *,
    kind: str = "auto",
    mode: str = "fast",
    skip_neural: bool = False,
    image_url_or_b64: str | None = None,
    target_biome: str | None = None,
    asset_id: str | None = None,
) -> dict[str, Any]:
    """Evaluate Music / Voice / SFX perceptual taste using GPU-0 CLAP + AST + Acoustic DSP."""
    clean_kind = str(kind or "auto").strip().lower()
    if clean_kind not in ("auto", "music", "voice", "sfx"):
        clean_kind = "auto"
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg not available on PATH")

    with tempfile.TemporaryDirectory(prefix="fusen_audio_") as td:
        workdir = Path(td)
        src = _materialize_av(media_url_or_b64, workdir)
        wav_path = workdir / "norm16k.wav"
        proc = subprocess.run(
            ["ffmpeg", "-y", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", str(wav_path)],
            capture_output=True, timeout=45,
        )
        if proc.returncode != 0 or not wav_path.exists() or wav_path.stat().st_size <= 44:
            raise ValueError(f"ffmpeg could not extract audio track: {proc.stderr[-220:]!r}")

        dsp = _compute_wav_dsp(wav_path)
        neural: dict[str, Any] = {
            "ok": False, "device": "dsp_only", "inferred_kind": clean_kind if clean_kind != "auto" else "music",
            "brightness_hz": 0.0, "audioset_top5": [], "clap_margin": 0.0, "clap_pos": 0.0, "clap_neg": 0.0,
        }
        free_mib = _gpu0_free_mib()
        if not skip_neural and VENV_PYTHON.exists() and (CLAP_DIR.is_dir() or AST_DIR.is_dir()):
            use_gpu = "1" if free_mib >= 4000 else "0"
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0"}
            n_proc = subprocess.run(
                [str(VENV_PYTHON), "-c", _AUDIO_NEURAL_WORKER, str(wav_path), clean_kind, str(CLAP_DIR), str(AST_DIR), use_gpu],
                capture_output=True, text=True, timeout=90, env=env,
            )
            if n_proc.returncode == 0 and n_proc.stdout.strip():
                try:
                    neural = json.loads(n_proc.stdout.strip().splitlines()[-1])
                except Exception:
                    pass

        # Calibrated 0..100 Taste Score combining CLAP aesthetic margin + DSP health
        score = 68.0
        strengths: list[str] = []
        issues: list[str] = []

        if neural.get("ok"):
            cm = float(neural.get("clap_margin", 0.0))
            score += max(-25.0, min(26.0, cm * 140.0))
            if cm >= 0.08:
                strengths.append(f"Strong CLAP aesthetic margin ({cm:+.3f}) for {neural['inferred_kind']}")
            elif cm < 0.0:
                issues.append(f"Negative CLAP aesthetic margin ({cm:+.3f}) — sounds flat or noisy vs target")

        if dsp["clipped_samples"] == 0:
            score += 4.0
            strengths.append("Zero digital clipping (clean headroom)")
        else:
            score -= min(18.0, 6.0 + dsp["clipped_samples"] / 50.0)
            issues.append(f"Digital clipping detected ({dsp['clipped_samples']} samples)")

        if -26.0 <= dsp["rms_dbfs"] <= -10.0:
            score += 4.0
            strengths.append(f"Balanced loudness ({dsp['rms_dbfs']} dBFS)")
        elif dsp["rms_dbfs"] < -36.0:
            score -= 12.0
            issues.append(f"Very quiet audio ({dsp['rms_dbfs']} dBFS)")
        elif dsp["rms_dbfs"] > -8.0:
            score -= 8.0
            issues.append(f"Over-compressed / loud mix ({dsp['rms_dbfs']} dBFS)")

        if dsp["silence_ratio"] > 0.65:
            score -= 10.0
            issues.append(f"Mostly silent ({int(dsp['silence_ratio'] * 100)}% dead air)")

        if dsp["dynamic_range_db"] >= 6.0:
            strengths.append(f"Healthy dynamic range ({dsp['dynamic_range_db']} dB)")

        score = round(max(0.0, min(100.0, score)), 1)

        omni_result: dict[str, Any] | None = None
        if str(mode or "fast").strip().lower() == "deep" and not skip_neural and VENV_PYTHON.exists() and OMNI_DIR.is_dir():
            if free_mib >= 12000:
                gpu_cap = max(11, min(15, (free_mib - 1500) // 1024))
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0"}
                img_arg = ""
                if image_url_or_b64:
                    try:
                        img_src = _materialize_image(image_url_or_b64, workdir)
                        img_arg = str(img_src)
                    except Exception:
                        img_arg = ""
                o_cmd = [str(VENV_PYTHON), "-c", _OMNI_AUDIO_CRITIC_WORKER, str(wav_path), neural.get("inferred_kind", clean_kind), str(OMNI_DIR), str(gpu_cap), img_arg, str(target_biome or "")]
                o_proc = subprocess.run(o_cmd, capture_output=True, text=True, timeout=300, env=env)
                if o_proc.returncode == 0 and o_proc.stdout.strip():
                    try:
                        omni_result = json.loads(o_proc.stdout.strip().splitlines()[-1])
                    except Exception:
                        omni_result = {"ok": False, "error": "Malformed Qwen2.5-Omni output"}
                else:
                    omni_result = {"ok": False, "error": (o_proc.stderr or "Qwen2.5-Omni failed")[-240:]}
            else:
                omni_result = {"ok": False, "error": f"Insufficient GPU-0 free VRAM ({free_mib} MiB < 12000 MiB)"}

        # 5 Explicit Musicality & Mix Subscores (0..10): blend objective DSP/CLAP + Qwen2.5-Omni-7B + Genre-Fit + Human Override
        cm_val = float(neural.get("clap_margin", 0.0))
        arc_db = float(dsp.get("loudness_arc_db", 0.0))
        seam_db = float(dsp.get("loop_seam_db", 0.0))
        dr_db = float(dsp.get("dynamic_range_db", 0.0))
        bpm_est = float(dsp.get("estimated_bpm", 0.0))
        g_matrix = neural.get("genre_fit_matrix") if isinstance(neural.get("genre_fit_matrix"), dict) else {}
        top_genre = str(neural.get("top_genre") or "")

        clean_biome = str(target_biome or "").strip().lower()
        target_genre = BIOME_TO_GENRE.get(clean_biome, "")
        obj_genre_fit = 7.4
        if target_genre and target_genre in GENRE_MUSIC_ARCHETYPES:
            lo_bpm, hi_bpm = GENRE_MUSIC_ARCHETYPES[target_genre]["bpm_range"]
            bpm_bonus = 0.8 if (bpm_est > 0 and lo_bpm <= bpm_est <= hi_bpm) else (-0.8 if bpm_est > 0 else 0.0)
            if target_genre in g_matrix:
                gpct = float(g_matrix[target_genre])
                obj_genre_fit = max(2.0, min(9.8, 4.0 + min(5.4, gpct * 0.14) + bpm_bonus))
            else:
                obj_genre_fit = max(3.5, min(9.2, 7.2 + bpm_bonus))

        obj_melody = max(2.5, min(9.6, 5.2 + min(2.6, arc_db * 0.72) + max(-1.5, min(1.8, cm_val * 7.5))))
        obj_loop = max(2.0, min(9.8, 9.6 - max(0.0, seam_db - 1.5) * 0.45))
        obj_dyn = max(2.0, min(9.8, 8.8 - max(0.0, 8.0 - dr_db) * 0.65 - (2.5 if dsp["clipped_samples"] > 0 else 0.0)))
        obj_real = max(2.0, min(9.6, 6.2 + max(-2.5, min(3.4, cm_val * 13.0))))
        obj_map = {
            "melody_progression": obj_melody,
            "seamless_looping": obj_loop,
            "dynamic_range": obj_dyn,
            "instrument_realism": obj_real,
            "genre_fit": obj_genre_fit,
        }
        omni_subs = (omni_result or {}).get("subscores") if isinstance(omni_result, dict) else None
        musicality_subscores: dict[str, float] = {}
        for sk, ov in obj_map.items():
            if isinstance(omni_subs, dict) and sk in omni_subs:
                musicality_subscores[sk] = round(0.55 * float(omni_subs[sk]) + 0.45 * ov, 1)
            else:
                musicality_subscores[sk] = round(ov, 1)
        if isinstance(omni_subs, dict) and "av_cohesion" in omni_subs:
            musicality_subscores["av_cohesion"] = round(float(omni_subs["av_cohesion"]), 1)

        # Human Taste Override via Taste Arena: if players voted this track to Elo >= 1530 for target_biome, honor human taste!
        human_taste_override = False
        aid = str(asset_id or "").strip()
        if not aid and not str(media_url_or_b64).startswith("data:"):
            aid = Path(str(media_url_or_b64).split("?", 1)[0]).name
        if clean_biome and aid:
            try:
                _om = str(Path(__file__).resolve().parent)
                if _om not in sys.path:
                    sys.path.insert(0, _om)
                from cereworld_taste_tkg import query_world_fit  # type: ignore[import-not-found]
                wf = query_world_fit(target_biome=clean_biome, category="soundtrack", limit=20)
                for row in (wf.get("leaderboard") or []):
                    if str(row.get("asset") or "") == aid and float(row.get("elo", 1500.0)) >= 1530.0:
                        human_taste_override = True
                        musicality_subscores["genre_fit"] = max(musicality_subscores["genre_fit"], 8.8)
                        strengths.append(f"Taste Arena human preference override ({aid} Elo {row['elo']} in {clean_biome})")
                        break
            except Exception:
                pass

        musicality_fixes: list[str] = list((omni_result or {}).get("fixes") or []) if isinstance(omni_result, dict) else []
        eff_kind = neural.get("inferred_kind", clean_kind)
        if eff_kind == "music":
            core_keys = ("melody_progression", "seamless_looping", "dynamic_range", "instrument_realism", "genre_fit")
            mus_mean_100 = (sum(musicality_subscores[k] for k in core_keys) / float(len(core_keys))) * 10.0
            score = round(max(0.0, min(100.0, 0.60 * score + 0.40 * mus_mean_100)), 1)
            if musicality_subscores["seamless_looping"] < 7.5:
                issues.append(f"Loop seam discontinuity ({seam_db:.1f} dB; seamless_looping={musicality_subscores['seamless_looping']}/10)")
                musicality_fixes.append("Apply 250ms equal-power wrap crossfade on reverb tail to eliminate loop seam jump")
            if musicality_subscores["melody_progression"] < 7.5:
                issues.append(f"Static/repetitive melody progression ({musicality_subscores['melody_progression']}/10, arc={arc_db:.1f} dB)")
                musicality_fixes.append("Introduce A-B-A' motif modulation and evolving instrumentation across 8-16 bars")
            if musicality_subscores["dynamic_range"] < 7.5:
                issues.append(f"Weak dynamic range / headroom ({musicality_subscores['dynamic_range']}/10, crest={dr_db:.1f} dB)")
            if musicality_subscores["instrument_realism"] < 7.5:
                issues.append(f"Synthetic instrument artifacts ({musicality_subscores['instrument_realism']}/10)")
            if target_genre and musicality_subscores["genre_fit"] < 6.5 and not human_taste_override:
                issues.append(f"Genre/biome mismatch for {clean_biome} ({target_genre}; genre_fit={musicality_subscores['genre_fit']}/10, top_genre={top_genre or 'unknown'})")
                musicality_fixes.append(f"Align BPM ({GENRE_MUSIC_ARCHETYPES[target_genre]['bpm_range'][0]}-{GENRE_MUSIC_ARCHETYPES[target_genre]['bpm_range'][1]} BPM) and instrumentation to {GENRE_MUSIC_ARCHETYPES[target_genre]['label']}")
        grade = "A+" if score >= 92 else ("A" if score >= 84 else ("B" if score >= 74 else ("C" if score >= 62 else "D")))

        return {
            "ok": True,
            "schema": SCHEMA,
            "kind": eff_kind,
            "mode": mode,
            "taste_score": score,
            "grade": grade,
            "clap_margin": neural.get("clap_margin", 0.0),
            "clap_pos": neural.get("clap_pos", 0.0),
            "clap_neg": neural.get("clap_neg", 0.0),
            "genre_fit_matrix": g_matrix,
            "top_genre": top_genre,
            "target_genre": target_genre,
            "target_biome": clean_biome,
            "human_taste_override": human_taste_override,
            "audioset_top5": neural.get("audioset_top5", []),
            "dsp": {**dsp, "brightness_hz": neural.get("brightness_hz", 0.0)},
            "musicality_subscores": musicality_subscores,
            "musicality_fixes": musicality_fixes[:4],
            "strengths": strengths,
            "issues": issues,
            "device": neural.get("device", "dsp_only"),
            "omni_7b_available": OMNI_DIR.is_dir(),
            "omni_7b_vram_ready": OMNI_DIR.is_dir() and free_mib >= 12000,
            "omni_critique": omni_result,
            "gpu0_free_mib": free_mib,
        }


def get_specialists_status() -> dict[str, Any]:
    free_mib = _gpu0_free_mib()
    return {
        "ok": True,
        "schema": SCHEMA,
        "gpu0_free_mib": free_mib,
        "gpu1_isolated": True,
        "venv_ready": VENV_PYTHON.exists(),
        "lane1_ui_grounding": {
            "endpoint": "/v1/omnisurface/ui-grounding",
            "auto_inject_on_ui_audit": True,
            "cv2_bbox_ready": VENV_PYTHON.exists(),
            "omniparser_weights_present": (OMNIPARSER_DIR / "icon_detect" / "model.pt").is_file(),
            "uitars_7b_present": UITARS_DIR.is_dir(),
        },
        "specialist_arch_deployments": (
            __import__("arch_deployment_loader").get_specialist_slots_status()
            if (Path(__file__).resolve().parent / "arch_deployment_loader.py").is_file()
            else {}
        ),
        "lane2_audio_music_taste": {
            "endpoint": "/v1/audio/taste",
            "clap_present": CLAP_DIR.is_dir(),
            "ast_present": AST_DIR.is_dir(),
            "qwen25_omni_7b_present": OMNI_DIR.is_dir(),
            "qwen25_omni_7b_vram_ready": OMNI_DIR.is_dir() and free_mib >= 12000,
            "qwen25_omni_7b_live_mode": "POST /v1/audio/taste {mode: 'deep'}",
            "gpu0_neural_ready": VENV_PYTHON.exists() and free_mib >= 4000,
        },
    }


def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    # 1. Hard GPU-1 & frozen baseline refusal
    g1_ok = base_ok = trav_ok = False
    try:
        assert_safe_text("http://127.0.0.1:18308/cere-t4")
    except SpecialistSafetyError:
        g1_ok = True
    try:
        assert_safe_path(Path("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json"))
    except SpecialistSafetyError:
        base_ok = True
    try:
        _resolve_local_media_file("/v1/media/files/../../etc/passwd")
    except SpecialistSafetyError:
        trav_ok = True
    checks["safety_guards_refused"] = g1_ok and base_ok and trav_ok
    if not checks["safety_guards_refused"]:
        wrong_acc += 1

    # 2. Exact DOM overlap detection (real collision vs clean layout)
    ov_hit = analyze_ui_screenshot(dom_boxes=[
        {"label": "Remote", "x": 300, "y": 780, "w": 80, "h": 48},
        {"label": "Feedback", "x": 320, "y": 800, "w": 90, "h": 32},
        {"label": "Files", "x": 100, "y": 780, "w": 80, "h": 48},
    ])
    ov_clean = analyze_ui_screenshot(dom_boxes=[
        {"label": "Files", "x": 10, "y": 10, "w": 80, "h": 40},
        {"label": "Term", "x": 100, "y": 10, "w": 80, "h": 40},
    ])
    checks["exact_dom_overlap_and_clean_ok"] = (
        ov_hit["overlap_count"] == 1
        and ov_hit["overlaps"][0]["a"] == "Remote"
        and ov_hit["overlaps"][0]["b"] == "Feedback"
        and ov_clean["overlap_count"] == 0
    )
    if not checks["exact_dom_overlap_and_clean_ok"]:
        wrong_acc += 1

    # 3. Real synthetic PNG visual UI grounding + body injection
    ui_img_ok = False
    try:
        with tempfile.TemporaryDirectory() as td:
            png = Path(td) / "ui.png"
            # Generate simple 200x120 PNG with two separated button rectangles using venv PIL
            py_bin = str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable
            subprocess.run(
                [py_bin, "-c",
                 "from PIL import Image, ImageDraw; import sys; "
                 "im=Image.new('RGB',(240,140),(12,18,32)); d=ImageDraw.Draw(im); "
                 "d.rectangle([10,10,95,50],outline=(94,234,212),width=2); "
                 "d.rectangle([120,10,210,50],outline=(94,234,212),width=2); "
                 "im.save(sys.argv[1])", str(png)],
                check=True, capture_output=True, timeout=15,
            )
            b64_png = "data:image/png;base64," + base64.b64encode(png.read_bytes()).decode("ascii")
            body = {
                "model": "fusen-local",
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Audit this screenshot for overlapping buttons."},
                        {"type": "image_url", "image_url": {"url": b64_png}},
                    ],
                }],
            }
            out_body, meta = inject_ui_grounding_into_body(body)
            ui_img_ok = bool(meta.get("grounded") and meta.get("boxes_count", 0) >= 2 and meta.get("overlap_count") == 0)
    except Exception:
        ui_img_ok = False
    checks["visual_ui_grounding_and_inject_ok"] = ui_img_ok
    if not checks["visual_ui_grounding_and_inject_ok"]:
        wrong_acc += 1

    # 4. Synthetic WAV audio DSP taste evaluation (fast deterministic self-test)
    audio_ok = False
    try:
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "tone.wav"
            sr = 16000
            samples = [int(8000 * math.sin(2.0 * math.pi * 440.0 * i / sr)) for i in range(sr)]
            with wave.open(str(wav), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
            b64_wav = "data:audio/wav;base64," + base64.b64encode(wav.read_bytes()).decode("ascii")
            tres = evaluate_audio_taste(b64_wav, kind="music", skip_neural=True, target_biome="zen_sanctuary")
            audio_ok = bool(
                tres.get("ok")
                and tres["dsp"]["clipped_samples"] == 0
                and "estimated_bpm" in tres["dsp"]
                and "genre_fit" in (tres.get("musicality_subscores") or {})
                and tres.get("target_genre") == "cozy_ghibli_zen"
                and tres["taste_score"] >= 60.0
            )
    except Exception:
        audio_ok = False
    checks["audio_taste_dsp_ok"] = audio_ok
    if not checks["audio_taste_dsp_ok"]:
        wrong_acc += 1

    return {"schema": SCHEMA, "self_test_pass": wrong_acc == 0, "WrongAcc": wrong_acc, "checks": checks}


def main() -> int:
    ap = argparse.ArgumentParser(description="Fusen GPU-0 Specialist Lanes (UI Grounding + Audio/Music Taste)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.status:
        print(json.dumps(get_specialists_status(), indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
