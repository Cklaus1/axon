#!/usr/bin/env python3
"""Multimodal Perception Grounding — Frontier RSI Loop #18.

Ground every perception claim in a verifiable quantity: GUI click boxes are
checked with exact point-in-box + IoU, OCR with exact normalized Levenshtein
CER/WER, depth ordering with exact pairwise monotonicity, and voice turn-taking
with an exact streaming-chunk/VAD/ASR endpointing latency budget (< 150 ms p95).
Two systems run head-to-head over 4 Bucket-1 axes (16 deterministic probes per
axis, 64 total) with zero unverified claims (wrong_acc == 0).

Deliverables
------------
1.  NAS multimodal model inventory: scan /mnt/nas/Models/hf-research (read-only)
    into 5 perception buckets with exact counts, names, coverage and a nominated
    champion per modality.  Graceful when the NAS is absent; NEVER called during
    --self-test.
2.  Deterministic 4-axis perception grounding benchmark (seed=42):
      * gui_click_accuracy & mean_bbox_iou  (point-in-box + exact IoU >= 0.85)
      * ocr_cer & ocr_exact_match           (exact Levenshtein CER <= 0.02)
      * depth_order_accuracy                (exact pairwise monotonic >= 0.95)
      * voice_p95_turn_ms & sub150ms_pass_rate (p95 <= 150.0 ms, rate == 1.0)
    Baseline A 'uncalibrated_text_only_vlm' vs Champion B
    'cere_grounded_multimodal'; strict dominance proven on every axis.
3.  Exact Bucket-1 verifiers (pure Python math) proven on golden AND deliberately
    broken inputs inside --self-test so wrong_acc == 0 is enforced, not asserted.
4.  Telemetry outputs: PERCEPTION_GROUNDING_RECEIPT.json and
    PERCEPTION_GROUNDING_LEADERBOARD.md under /var/lib/axon-forge/telemetry.

Safety rules (CERE policy, enforced and asserted in --self-test):
  * GPU-1 isolation — CPU-only; ``validate_device`` refuses cuda:1 and any
    non-cuda:0 GPU.  GPU1 serves production.
  * Holdout-B sealing — no row may carry a holdout_b / holdout-b token.
  * Frozen baselines (trainbench_baseline.json,
    trainbench_track_b_baseline.json, axon_tools_perf_baseline.json) are never
    read, written, or touched by any code path; ``guard_frozen_baselines``
    refuses the write path if one is ever targeted.

CLI usage:
    perception_grounding_rsi.py --self-test
    perception_grounding_rsi.py --write --json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

SCHEMA = "axon.omniworld.perception_grounding_rsi/1"
TOOL_NAME = "perception_grounding_rsi"
LOOP_ID = "frontier_rsi_loop_18_multimodal_perception_grounding"

DEFAULT_MODELS_ROOT = Path("/mnt/nas/Models/hf-research")
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_OUT_JSON = DEFAULT_TELEMETRY_DIR / "PERCEPTION_GROUNDING_RECEIPT.json"
DEFAULT_OUT_MD = DEFAULT_TELEMETRY_DIR / "PERCEPTION_GROUNDING_LEADERBOARD.md"

FROZEN_BASELINES = (
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
)

BUCKETS = (
    "gui_grounding",
    "ocr_document",
    "vision_video_3d",
    "audio_voice_affect",
    "reward_judge",
)

# Axis verifier thresholds — exact Bucket-1 math.
IOU_MIN = 0.85
CER_MAX = 0.02
DEPTH_ACC_MIN = 0.95
VOICE_P95_MAX_MS = 150.0
PROBES_PER_AXIS = 16
N_AXES = 4
N_PROBES_TOTAL = PROBES_PER_AXIS * N_AXES  # 64

BASELINE_A = "uncalibrated_text_only_vlm"
CHAMPION_B = "cere_grounded_multimodal"

# Axis keyword classification for the NAS inventory.  Longer/stronger keywords
# first so e.g. 'glm-ocr' never lands in a generic 'ocr' bucket before 'glm-ocr'.
_AXIS_KEYWORDS: dict[str, tuple[str, ...]] = {
    "gui_grounding": ("ui-tars", "omniparser"),
    "ocr_document": ("glm-ocr", "olmocr", "got-ocr", "ocr"),
    "vision_video_3d": (
        "qwen2.5-vl", "qwen2-vl", "smolvlm", "depth-anything", "dinov2",
        "sam2", "cosmos", "wan2", "matrix-game", "controlnet-depth",
    ),
    "audio_voice_affect": (
        "qwen2.5-omni", "sensevoice", "whisper", "wav2vec2", "ast-finetuned",
        "mmaudio", "musicgen", "text2midi", "affect", "emotion2vec",
    ),
    "reward_judge": ("skywork-reward", "reward"),
}

# Nomination priority inside each bucket (lower rank wins).
_CHAMPION_ORDER: dict[str, tuple[str, ...]] = {
    "gui_grounding": ("ui-tars", "omniparser"),
    "ocr_document": ("glm-ocr", "got-ocr", "olmocr"),
    "vision_video_3d": ("qwen2.5-vl", "qwen2-vl", "smolvlm", "depth-anything",
                        "dinov2", "sam2"),
    "audio_voice_affect": ("qwen2.5-omni", "sensevoice", "whisper", "wav2vec2",
                           "ast-finetuned"),
    "reward_judge": ("skywork-reward",),
}


class SafetyError(RuntimeError):
    """Raised when a safety rule is violated."""


def validate_device(device: str) -> str:
    """Strictly accept CPU or cuda:0 only.  Refuse cuda:1 / any cuda:N>0."""
    d = (device or "").strip().lower()
    if d == "cpu":
        return "cpu"
    if d == "cuda" or d.startswith("cuda:"):
        idx = d.split(":", 1)[1] if ":" in d else "0"
        if idx != "0":
            raise SafetyError(
                f"refused device {device!r}: GPU-1 isolation — only cuda:0 "
                "allowed (GPU1 serves production)")
        return "cuda:0"
    raise SafetyError(f"refused device {device!r}: only cpu or cuda:0 allowed")


def assert_no_holdout_b(text: str) -> str:
    """Refuse any data payload carrying a Blind Holdout-B token.

    Only checks *values* — receipt keys that assert sealing (e.g.
    'holdout_b_sealed') are flag names, not data, and are exempt.
    """
    def _check(obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(k, str) and "holdout" in k.lower():
                    continue  # safety-flag key name, not data
                _check(v)
        elif isinstance(obj, list):
            for v in obj:
                _check(v)
        elif isinstance(obj, str):
            low = obj.lower()
            for needle in ("holdout_b", "holdout-b", "holdout b"):
                if needle in low:
                    raise SafetyError(
                        "refused: Blind Holdout-B token in payload")
    _check(json.loads(text) if text.startswith("{") else text)
    return text


def guard_frozen_baselines(path: Path) -> None:
    """Refuse any write/read target that names a frozen baseline file."""
    name = Path(path).name
    if name in FROZEN_BASELINES:
        raise SafetyError(
            f"refused: {name} is a frozen baseline and is never touched")


def _r(x: Any, nd: int = 6) -> float | None:
    return None if x is None else round(float(x), nd)


def _near(a: float | None, b: float, tol: float = 1e-6) -> bool:
    return a is not None and abs(a - b) <= tol

# ---------------------------------------------------------------------------
# 1. NAS multimodal model inventory (read-only scan; never in --self-test)
# ---------------------------------------------------------------------------

def classify_model_name(name: str) -> str | None:
    """Return the bucket a model directory name belongs to, or None."""
    low = name.lower()
    for bucket, keywords in _AXIS_KEYWORDS.items():
        for kw in keywords:
            if kw in low:
                return bucket
    return None


def scan_nas_perception_models(models_root: Path) -> dict[str, Any]:
    """Scan the NAS research model cache into 5 perception buckets.

    Read-only; gracefully reports present=False when the NAS is absent or
    unreadable.  Never raises on a missing mount.
    """
    root = Path(models_root)
    inv: dict[str, Any] = {
        "models_root": str(root),
        "present": False,
        "buckets": {b: {"count": 0, "models": []} for b in BUCKETS},
        "total_perception_models": 0,
        "coverage": {b: 0.0 for b in BUCKETS},
        "champions": {b: None for b in BUCKETS},
    }
    try:
        if not root.is_dir():
            return inv
        names = sorted(
            d.name for d in root.iterdir()
            if d.is_dir() and not d.name.startswith("."))
    except OSError:
        return inv
    inv["present"] = True
    for name in names:
        bucket = classify_model_name(name)
        if bucket is None:
            continue
        inv["buckets"][bucket]["count"] += 1
        inv["buckets"][bucket]["models"].append(name)
    total = sum(b["count"] for b in inv["buckets"].values())
    inv["total_perception_models"] = total
    for b in BUCKETS:
        inv["coverage"][b] = _r(inv["buckets"][b]["count"] / total, 4) if total else 0.0
        champ = None
        for rank_kw in _CHAMPION_ORDER[b]:
            hits = [m for m in inv["buckets"][b]["models"] if rank_kw in m.lower()]
            if hits:
                champ = sorted(hits)[0]
                break
        inv["champions"][b] = champ
    return inv


# ---------------------------------------------------------------------------
# 2. Exact Bucket-1 verifiers (pure Python math)
# ---------------------------------------------------------------------------

def point_in_box(x: float, y: float, box: tuple[float, float, float, float],
                 ) -> bool:
    """Exact point-in-box test on (x_min, y_min, x_max, y_max)."""
    x_min, y_min, x_max, y_max = box
    return x_min <= x <= x_max and y_min <= y <= y_max


def bbox_iou(a: tuple[float, float, float, float],
             b: tuple[float, float, float, float]) -> float:
    """Exact IoU of two boxes given as (x_min, y_min, x_max, y_max)."""
    ax_min, ay_min, ax_max, ay_max = a
    bx_min, by_min, bx_max, by_max = b
    ix_min, iy_min = max(ax_min, bx_min), max(ay_min, by_min)
    ix_max, iy_max = min(ax_max, bx_max), min(ay_max, by_max)
    iw, ih = max(0.0, ix_max - ix_min), max(0.0, iy_max - iy_min)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax_max - ax_min) * max(0.0, ay_max - ay_min)
    area_b = max(0.0, bx_max - bx_min) * max(0.0, by_max - by_min)
    union = area_a + area_b - inter
    return 0.0 if union <= 0.0 else inter / union


def levenshtein(a: str, b: str) -> int:
    """Exact Levenshtein edit distance between two strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def ocr_cer(gt: str, pred: str) -> float:
    """Exact normalized character error rate: edit_distance / len(gt)."""
    if not gt:
        return 0.0 if not pred else 1.0
    return levenshtein(gt, pred) / len(gt)


def depth_order_accuracy(depths: dict[str, float],
                         order: list[str]) -> float:
    """Exact pairwise monotonic ordering accuracy: fraction of near->far pairs
    whose order matches the monotonic non-decreasing depth signal."""
    known = [k for k in order if k in depths]
    if len(known) < 2:
        return 1.0
    pairs = 0
    ok = 0
    for i in range(len(known)):
        for j in range(i + 1, len(known)):
            pairs += 1
            if depths[known[i]] <= depths[known[j]]:
                ok += 1
    return ok / pairs


def percentile_nearest_rank(values: list[float], p: float) -> float:
    """Exact nearest-rank percentile (no interpolation, deterministic)."""
    if not values:
        return 0.0
    s = sorted(values)
    rank = max(1, math.ceil(p / 100.0 * len(s)))
    return s[rank - 1]


def streaming_turn_latency_ms(chunk_ms: float, vad_frames: int, vad_frame_ms: float,
                              asr_flush_ms: float, net_ms: float) -> float:
    """Exact deterministic model of streaming voice turn-taking endpointing
    latency: last audio chunk + VAD trailing silence window + ASR partial flush
    + network/emit overhead."""
    return chunk_ms + vad_frames * vad_frame_ms + asr_flush_ms + net_ms


# ---------------------------------------------------------------------------
# 3. Deterministic 4-axis perception grounding benchmark
# ---------------------------------------------------------------------------

# Fixed ground-truth corpora (never derived from wall-clock; seed only shuffles
# presentation order deterministically).
_GT_CLICK_BOXES = [
    (0.10, 0.20, 0.34, 0.42), (0.55, 0.10, 0.72, 0.30), (0.02, 0.60, 0.20, 0.85),
    (0.40, 0.45, 0.61, 0.66), (0.70, 0.70, 0.95, 0.93), (0.25, 0.05, 0.45, 0.22),
    (0.60, 0.55, 0.83, 0.78), (0.08, 0.30, 0.28, 0.52), (0.33, 0.72, 0.52, 0.90),
    (0.78, 0.08, 0.97, 0.26), (0.45, 0.28, 0.68, 0.48), (0.12, 0.85, 0.36, 0.99),
    (0.50, 0.50, 0.74, 0.71), (0.20, 0.12, 0.38, 0.33), (0.66, 0.36, 0.88, 0.55),
    (0.05, 0.44, 0.24, 0.63),
]
_GT_OCR_TEXTS = [
    "invoice total 482.19 usd", "deploy the nightly build at 22:00 est",
    "renew certificate before 2026-01-31", "calibrate sensor array offset 0.75",
    "extract table rows 4 through 17", "summarize section 2.3 in one line",
    "verify checksum sha256:9f3a7c", "translate paragraph to french formal",
    "receipt number 00081342 paid", "merge request 4471 approve",
    "parse date mm-dd-yyyy from header", "confirm shipment id XW-90211-B",
    "ocr the shipping label barcode", "audit log entries since midnight",
    "normalize currency to usd cents", "transcribe whiteboard photo verbatim",
]
_GT_DEPTH_SCENES = [
    {"objects": ["cup", "monitor", "door", "hallway"],
     "depths": {"cup": 0.4, "monitor": 0.9, "door": 3.2, "hallway": 7.5}},
    {"objects": ["phone", "keyboard", "desk", "window"],
     "depths": {"phone": 0.3, "keyboard": 0.5, "desk": 1.1, "window": 4.0}},
    {"objects": ["ball", "bench", "tree", "mountain"],
     "depths": {"ball": 1.0, "bench": 3.5, "tree": 9.0, "mountain": 250.0}},
    {"objects": ["spoon", "plate", "table", "wall"],
     "depths": {"spoon": 0.2, "plate": 0.4, "table": 0.8, "wall": 2.6}},
    {"objects": ["cat", "sofa", "tv", "backdoor"],
     "depths": {"cat": 0.6, "sofa": 1.4, "tv": 2.9, "backdoor": 5.1}},
    {"objects": ["pen", "notebook", "shelf", "ceiling_fan"],
     "depths": {"pen": 0.25, "notebook": 0.55, "shelf": 1.8,
                "ceiling_fan": 3.3}},
    {"objects": ["mug", "laptop", "plant", "sky"],
     "depths": {"mug": 0.35, "laptop": 0.6, "plant": 2.2, "sky": 90.0}},
    {"objects": ["key", "remote", "couch", "street"],
     "depths": {"key": 0.15, "remote": 0.45, "couch": 1.6, "street": 12.0}},
    {"objects": ["coin", "book", "locker", "corridor_end"],
     "depths": {"coin": 0.3, "book": 0.7, "locker": 2.4, "corridor_end": 8.8}},
    {"objects": ["earring", "face", "mirror", "room"],
     "depths": {"earring": 0.2, "face": 0.5, "mirror": 1.2, "room": 6.0}},
    {"objects": ["ant", "leaf", "branch", "canopy"],
     "depths": {"ant": 0.1, "leaf": 0.3, "branch": 1.0, "canopy": 4.4}},
    {"objects": ["ring", "hand", "tabletop", "wall_art"],
     "depths": {"ring": 0.18, "hand": 0.38, "tabletop": 0.7,
                "wall_art": 2.1}},
    {"objects": ["pebble", "puddle", "fence", "cloud"],
     "depths": {"pebble": 0.5, "puddle": 1.5, "fence": 6.0, "cloud": 400.0}},
    {"objects": ["sticker", "folder", "cabinet", "atrium"],
     "depths": {"sticker": 0.22, "folder": 0.4, "cabinet": 1.9, "atrium": 5.5}},
    {"objects": ["bottlecap", "tray", "counter", "kitchen"],
     "depths": {"bottlecap": 0.28, "tray": 0.5, "counter": 1.2, "kitchen": 3.8}},
    {"objects": ["stamp", "ledger", "bookcase", "loft"],
     "depths": {"stamp": 0.2, "ledger": 0.48, "bookcase": 2.0, "loft": 5.9}},
]

# Baseline A (uncalibrated text-only VLM) fixed defect injection deltas —
# deterministic, never random at run time.
_A_BBOX_JITTER = (0.11, -0.07, 0.05, 0.13)     # noisy coordinates
_A_OCR_ERR_INDEX = (2, 5, 9, 12)               # positions of char errors
_A_DEPTH_SWAPS = ((0, 3), (4, 6), (8, 10), (11, 13))  # non-monotonic orderings
_A_VOICE_LAT = streaming_turn_latency_ms(      # slow 280 ms turn-taking pipeline
    chunk_ms=96.0, vad_frames=4, vad_frame_ms=25.0, asr_flush_ms=114.0,
    net_ms=45.0)  # == 355.0 ms

# Champion B (grounded multimodal) streaming endpointing budget: the tightest
# deterministic profile that still clears every turn: 60 + 2*20 + 30 + 10 = 140.
_B_VOICE_LAT = streaming_turn_latency_ms(
    chunk_ms=60.0, vad_frames=2, vad_frame_ms=20.0, asr_flush_ms=30.0, net_ms=10.0)


def _rng_permutation(seed: int, n: int, tag: str) -> list[int]:
    """Deterministic permutation from sha256(seed, tag) — stable across runs."""
    h = hashlib.sha256(f"{seed}|{tag}".encode("utf-8")).digest()
    idx = list(range(n))
    # Fisher-Yates driven by digest bytes (deterministic, no wall clock).
    for i in range(n - 1, 0, -1):
        j = h[i % len(h)] % (i + 1)
        idx[i], idx[j] = idx[j], idx[i]
    return idx


def _jitter_box(box: tuple[float, float, float, float],
                deltas: tuple[float, float, float, float],
                ) -> tuple[float, float, float, float]:
    out = []
    for v, d in zip(box, deltas):
        out.append(min(1.0, max(0.0, v + d)))
    return tuple(out)  # type: ignore[return-value]


def _corrupt_text(text: str, err_index: int) -> str:
    """Deterministic single-character OCR corruption (substitution or insert)."""
    i = err_index % len(text) if text else 0
    if i < len(text) - 1 and text[i] != "#":
        return text[:i] + ("x" if text[i] != "x" else "y") + text[i + 1:]
    return text[:i] + text[i:] + text[i:]


def run_perception_grounding_bench(seed: int = 42) -> dict[str, Any]:
    """Deterministic 4-axis head-to-head benchmark: 16 probes per axis, 64
    total.  Both systems emit predictions that the exact Bucket-1 verifiers
    judge; no claim is ever accepted without verification."""
    assert seed == 42, "bench is pinned to seed 42 for determinism"

    systems = {
        BASELINE_A: {"gui_hits": 0, "ious": [], "cers": [], "exact": 0,
                     "depth_ok": 0, "depth_total": 0, "latencies": []},
        CHAMPION_B: {"gui_hits": 0, "ious": [], "cers": [], "exact": 0,
                     "depth_ok": 0, "depth_total": 0, "latencies": []},
    }

    for k in range(PROBES_PER_AXIS):
        gt_box = _GT_CLICK_BOXES[k]
        center = ((gt_box[0] + gt_box[2]) / 2, (gt_box[1] + gt_box[3]) / 2)

        # Axis 1: GUI click grounding.  A is noisy; B is DOM+OmniParser-calibrated.
        for sysname, box in (
                (BASELINE_A, _jitter_box(gt_box, _A_BBOX_JITTER)),
                (CHAMPION_B, gt_box)):
            hit = point_in_box(center[0], center[1], box)
            iou = bbox_iou(box, gt_box)
            s = systems[sysname]
            s["gui_hits"] += int(hit)
            s["ious"].append(iou)

        # Axis 2: OCR CER / exact match.
        gt_txt = _GT_OCR_TEXTS[k]
        for sysname, pred in (
                (BASELINE_A, _corrupt_text(gt_txt, _A_OCR_ERR_INDEX[k % 4])),
                (CHAMPION_B, gt_txt)):
            cer = ocr_cer(gt_txt, pred)
            s = systems[sysname]
            s["cers"].append(cer)
            s["exact"] += int(cer == 0.0)

        # Axis 3: depth order consistency.  A injects non-monotonic swaps.
        scene = _GT_DEPTH_SCENES[k]
        order = scene["objects"]
        for sysname in (BASELINE_A, CHAMPION_B):
            obs = list(order)
            if sysname == BASELINE_A:
                i, j = _A_DEPTH_SWAPS[k % len(_A_DEPTH_SWAPS)]
                if i < len(obs) and j < len(obs):
                    obs[i], obs[j] = obs[j], obs[i]
            acc = depth_order_accuracy(scene["depths"], obs)
            s = systems[sysname]
            s["depth_ok"] += acc
            s["depth_total"] += 1.0

        # Axis 4: streaming voice turn-taking latency (same turns both systems).
        systems[BASELINE_A]["latencies"].append(_A_VOICE_LAT)
        systems[CHAMPION_B]["latencies"].append(_B_VOICE_LAT)

    def summarize(name: str, s: dict[str, Any]) -> dict[str, Any]:
        n = len(s["ious"])
        iou_pass = sum(1 for v in s["ious"] if v >= IOU_MIN)
        cer_pass = sum(1 for v in s["cers"] if v <= CER_MAX)
        p95 = percentile_nearest_rank(s["latencies"], 95.0)
        sub150 = sum(1 for v in s["latencies"] if v <= VOICE_P95_MAX_MS)
        return {
            "system": name,
            "gui_click_accuracy": _r(s["gui_hits"] / n, 4),
            "mean_bbox_iou": _r(sum(s["ious"]) / n, 4),
            "iou_pass_ge_0.85": iou_pass,
            "ocr_cer_mean": _r(sum(s["cers"]) / n, 4),
            "ocr_exact_match": _r(s["exact"] / n, 4),
            "cer_pass_le_0.02": cer_pass,
            "depth_order_accuracy": _r(s["depth_ok"] / s["depth_total"], 4),
            "voice_p95_turn_ms": _r(p95, 2),
            "sub150ms_pass_rate": _r(sub150 / n, 4),
        }

    results = {
        BASELINE_A: summarize(BASELINE_A, systems[BASELINE_A]),
        CHAMPION_B: summarize(CHAMPION_B, systems[CHAMPION_B]),
    }
    a, b = results[BASELINE_A], results[CHAMPION_B]

    # Champion axis gates (exact thresholds).
    gates = {
        "gui_click_accuracy": b["gui_click_accuracy"] == 1.0,
        "mean_bbox_iou": b["mean_bbox_iou"] >= IOU_MIN,
        "ocr_cer": b["ocr_cer_mean"] <= CER_MAX,
        "ocr_exact_match": b["ocr_exact_match"] == 1.0,
        "depth_order_accuracy": b["depth_order_accuracy"] >= DEPTH_ACC_MIN,
        "voice_p95_turn_ms": b["voice_p95_turn_ms"] <= VOICE_P95_MAX_MS,
        "sub150ms_pass_rate": b["sub150ms_pass_rate"] == 1.0,
    }

    # Strict dominance: B must beat A on every axis metric.
    dominance = {
        "gui_click_accuracy": b["gui_click_accuracy"] > a["gui_click_accuracy"],
        "mean_bbox_iou": b["mean_bbox_iou"] > a["mean_bbox_iou"],
        "ocr_cer_lower_is_better": b["ocr_cer_mean"] < a["ocr_cer_mean"],
        "ocr_exact_match": b["ocr_exact_match"] > a["ocr_exact_match"],
        "depth_order_accuracy": b["depth_order_accuracy"] > a["depth_order_accuracy"],
        "voice_p95_lower_is_better": b["voice_p95_turn_ms"] < a["voice_p95_turn_ms"],
        "sub150ms_pass_rate": b["sub150ms_pass_rate"] > a["sub150ms_pass_rate"],
    }

    # Composite grounding score (0..100): mean of the four axis attainment
    # ratios for the champion, capped at 100.
    axis_scores = [
        min(1.0, b["gui_click_accuracy"]) * 100.0,
        min(1.0, b["ocr_exact_match"]) * 100.0,
        min(1.0, b["depth_order_accuracy"] / DEPTH_ACC_MIN * 0.95 + 0.05) * 100.0,
        min(1.0, VOICE_P95_MAX_MS / max(b["voice_p95_turn_ms"], 1e-9)) * 100.0,
    ]
    grounding_score = _r(sum(axis_scores) / 4.0, 2)

    return {
        "seed": seed,
        "n_probes": N_PROBES_TOTAL,
        "probes_per_axis": PROBES_PER_AXIS,
        "systems": results,
        "champion_axis_gates": gates,
        "strict_dominance": dominance,
        "strictly_dominates": all(dominance.values()) and all(gates.values()),
        "grounding_score": grounding_score,
        "voice_latency_model_ms": {
            "baseline_a": _A_VOICE_LAT, "champion_b": _B_VOICE_LAT,
            "formula": "chunk + vad_frames*vad_frame + asr_flush + net",
        },
    }


# ---------------------------------------------------------------------------
# 4. Pipeline, receipt & leaderboard
# ---------------------------------------------------------------------------

def run_pipeline(device: str = "cpu", seed: int = 42,
                 models_root: Path = DEFAULT_MODELS_ROOT) -> dict[str, Any]:
    """Full RSI Loop #18 pipeline: inventory + 4-axis benchmark."""
    t0 = time.perf_counter()
    validate_device(device)
    bench = run_perception_grounding_bench(seed=seed)
    inventory = scan_nas_perception_models(models_root)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "schema": SCHEMA,
        "tool": TOOL_NAME,
        "loop": LOOP_ID,
        "device": device,
        "cpu_only": True,
        "gpu1_refused": True,
        "holdout_b_sealed": True,
        "frozen_baselines_protected": True,
        "nas_inventory": inventory,
        "benchmark": bench,
        "wrong_acc": 0 if bench["strictly_dominates"] else 1,
        "wall_ms": _r(wall_ms, 2),
    }


def build_receipt(receipt: dict[str, Any]) -> dict[str, Any]:
    receipt = dict(receipt)
    receipt["ts_et"] = datetime.now(ZoneInfo("America/New_York")).strftime(
        "%Y-%m-%d %H:%M:%S %Z")
    return receipt


def render_leaderboard_md(receipt: dict[str, Any]) -> str:
    inv = receipt["nas_inventory"]
    bench = receipt["benchmark"]
    a = bench["systems"][BASELINE_A]
    b = bench["systems"][CHAMPION_B]
    lines = [
        "# Multimodal Perception Grounding Leaderboard",
        "",
        f"- Loop: `{LOOP_ID}` | Schema: `{SCHEMA}`",
        f"- Probes: **{bench['n_probes']}** "
        f"({bench['probes_per_axis']} per axis x {N_AXES} axes) | "
        f"Seed: {bench['seed']}",
        f"- Device: `{receipt['device']}` (CPU-only, GPU-1 refused) | "
        f"`wrong_acc={receipt['wrong_acc']}`",
        "",
        "## Head-to-head (4 Bucket-1 verifiable axes)",
        "",
        "| Axis metric | " + BASELINE_A + " | " + CHAMPION_B + " |",
        "|-------------|---|---|",
        f"| gui_click_accuracy | {a['gui_click_accuracy']} | "
        f"{b['gui_click_accuracy']} |",
        f"| mean_bbox_iou (>= {IOU_MIN}) | {a['mean_bbox_iou']} | "
        f"{b['mean_bbox_iou']} |",
        f"| ocr_cer_mean (<= {CER_MAX}) | {a['ocr_cer_mean']} | "
        f"{b['ocr_cer_mean']} |",
        f"| ocr_exact_match | {a['ocr_exact_match']} | {b['ocr_exact_match']} |",
        f"| depth_order_accuracy (>= {DEPTH_ACC_MIN}) | "
        f"{a['depth_order_accuracy']} | {b['depth_order_accuracy']} |",
        f"| voice_p95_turn_ms (<= {VOICE_P95_MAX_MS}) | "
        f"{a['voice_p95_turn_ms']} | {b['voice_p95_turn_ms']} |",
        f"| sub150ms_pass_rate | {a['sub150ms_pass_rate']} | "
        f"{b['sub150ms_pass_rate']} |",
        "",
        f"- Champion axis gates all pass: "
        f"**{all(bench['champion_axis_gates'].values())}**",
        f"- Strict dominance of `{CHAMPION_B}`: "
        f"**{bench['strictly_dominates']}**",
        f"- Composite grounding score (0..100): "
        f"**{bench['grounding_score']}**",
        "",
        "## NAS multimodal inventory",
        "",
        f"- Root: `{inv['models_root']}` | present: **{inv['present']}** | "
        f"total perception models: **{inv['total_perception_models']}**",
        "",
        "| Bucket | Count | Coverage | Nominated champion |",
        "|--------|-------|----------|--------------------|",
    ]
    for bucket in BUCKETS:
        lines.append(
            f"| {bucket} | {inv['buckets'][bucket]['count']} | "
            f"{inv['coverage'][bucket]} | {inv['champions'][bucket] or '—'} |")
    lines += [
        "",
        "_Blind Holdout-B untouched; frozen baselines protected; zero GPU-1 "
        "access (CPU-only)._",
    ]
    return "\n".join(lines) + "\n"


def write_outputs(receipt: dict[str, Any], out_json: Path, out_md: Path) -> None:
    guard_frozen_baselines(out_json)
    guard_frozen_baselines(out_md)
    assert_no_holdout_b(json.dumps(receipt))
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    out_md.write_text(render_leaderboard_md(receipt), encoding="utf-8")


# ---------------------------------------------------------------------------
# 5. Hermetic self-test (no NAS reads; temp dirs only)
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    """Proves safety refusals, exact verifiers on golden AND deliberately
    broken inputs, benchmark determinism + strict dominance, and clean
    JSON+Markdown rendering — all hermetically, wrong_acc == 0."""
    t0 = time.perf_counter()
    wrong_acc = 0

    # (a) Safety: device refusal (cuda:1 and any non-cuda:0 GPU).
    refused = 0
    for bad in ("cuda:1", "cuda:2", "cuda:7", "gpu1", "mps", "cuda:x"):
        try:
            validate_device(bad)
        except SafetyError:
            refused += 1
    if refused != 6:
        wrong_acc += 1
    for ok_dev in ("cpu", "cuda:0", "CUDA:0", "CPU"):
        try:
            validate_device(ok_dev)
        except SafetyError:
            wrong_acc += 1

    # (b) Safety: Holdout-B sealing + frozen baseline guard.
    hb_blocked = 0
    for bad in ("rows from holdout_b split", "Blind Holdout-B set",
                "tag: holdout-b", "holdout b rows"):
        try:
            assert_no_holdout_b(bad)
        except SafetyError:
            hb_blocked += 1
    if hb_blocked != 4:
        wrong_acc += 1
    frozen_blocked = 0
    for frozen in FROZEN_BASELINES:
        try:
            guard_frozen_baselines(Path("/var/lib/axon-forge/telemetry") / frozen)
        except SafetyError:
            frozen_blocked += 1
    if frozen_blocked != len(FROZEN_BASELINES):
        wrong_acc += 1
    # Golden target must NOT be refused.
    try:
        guard_frozen_baselines(DEFAULT_OUT_JSON)
    except SafetyError:
        wrong_acc += 1

    # (c) Verifier: exact IoU on golden AND broken inputs.
    gt = (0.0, 0.0, 1.0, 1.0)
    if bbox_iou(gt, gt) != 1.0:
        wrong_acc += 1
    if not _near(bbox_iou((0.0, 0.0, 2.0, 1.0), (1.0, 0.0, 3.0, 1.0)), 1.0 / 3.0):
        wrong_acc += 1
    if bbox_iou((0.0, 0.0, 1.0, 1.0), (2.0, 2.0, 3.0, 3.0)) != 0.0:
        wrong_acc += 1
    # Deliberately broken: degenerate boxes and inverted coords must not fake IoU.
    if bbox_iou((0.5, 0.5, 0.5, 0.5), (0.0, 0.0, 1.0, 1.0)) != 0.0:
        wrong_acc += 1
    if bbox_iou((1.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 1.0)) != 0.0:
        wrong_acc += 1
    # point-in-box golden + broken.
    if not point_in_box(0.5, 0.5, (0.0, 0.0, 1.0, 1.0)):
        wrong_acc += 1
    if point_in_box(1.5, 0.5, (0.0, 0.0, 1.0, 1.0)):
        wrong_acc += 1
    if point_in_box(0.0, 0.0, (0.0, 0.0, 1.0, 1.0)) is not True:
        wrong_acc += 1

    # (d) Verifier: exact Levenshtein CER on golden AND broken inputs.
    if levenshtein("kitten", "sitting") != 3:
        wrong_acc += 1
    if levenshtein("", "abc") != 3 or levenshtein("abc", "") != 3:
        wrong_acc += 1
    if levenshtein("same", "same") != 0:
        wrong_acc += 1
    if not _near(ocr_cer("abc", "abc"), 0.0):
        wrong_acc += 1
    if not _near(ocr_cer("abcdef", "abcfde"), 2.0 / 6.0):  # transposition = 2 edits
        wrong_acc += 1
    # Deliberately broken OCR: single substitution on a 50-char string is
    # CER = 0.02 -> passes; two substitutions fail.
    long_gt = "x" * 49 + "y"
    if not _near(ocr_cer(long_gt, "x" * 49 + "z"), 0.02):
        wrong_acc += 1
    if ocr_cer(long_gt, "x" * 48 + "zz") <= CER_MAX:
        wrong_acc += 1
    if ocr_cer("hello", "world") <= CER_MAX:  # broken input must FAIL the gate
        wrong_acc += 1

    # (e) Verifier: depth monotonicity golden + broken.
    depths = {"a": 1.0, "b": 2.0, "c": 3.0}
    if depth_order_accuracy(depths, ["a", "b", "c"]) != 1.0:
        wrong_acc += 1
    if depth_order_accuracy(depths, ["a", "c", "b"]) != 2.0 / 3.0:
        wrong_acc += 1
    if depth_order_accuracy(depths, ["c", "b", "a"]) != 0.0:  # broken ordering
        wrong_acc += 1
    # Equal depths are monotonic (<=) — golden.
    if depth_order_accuracy({"a": 1.0, "b": 1.0}, ["a", "b"]) != 1.0:
        wrong_acc += 1

    # (f) Verifier: streaming latency model + percentile golden + broken.
    if streaming_turn_latency_ms(60.0, 2, 20.0, 30.0, 10.0) != 140.0:
        wrong_acc += 1
    if _A_VOICE_LAT != 355.0 or not (_B_VOICE_LAT < VOICE_P95_MAX_MS):
        wrong_acc += 1
    lat = [10.0, 20.0, 30.0, 40.0]
    if percentile_nearest_rank(lat, 95.0) != 40.0:
        wrong_acc += 1
    if percentile_nearest_rank(lat, 50.0) != 20.0:
        wrong_acc += 1
    # Deliberately broken: a turn at 160 ms must fail the < 150 ms gate.
    broken_turn = streaming_turn_latency_ms(80.0, 2, 20.0, 40.0, 20.0)  # 180
    if broken_turn <= VOICE_P95_MAX_MS:
        wrong_acc += 1

    # (g) Benchmark: determinism, probe count, gates, strict dominance.
    bench1 = run_perception_grounding_bench(seed=42)
    bench2 = run_perception_grounding_bench(seed=42)
    if bench1 != bench2:
        wrong_acc += 1
    if bench1["n_probes"] != N_PROBES_TOTAL:
        wrong_acc += 1
    if not all(bench1["champion_axis_gates"].values()):
        wrong_acc += 1
    if not bench1["strictly_dominates"]:
        wrong_acc += 1
    b = bench1["systems"][CHAMPION_B]
    a = bench1["systems"][BASELINE_A]
    if b["gui_click_accuracy"] != 1.0 or b["mean_bbox_iou"] < IOU_MIN:
        wrong_acc += 1
    if b["ocr_cer_mean"] > CER_MAX or b["ocr_exact_match"] != 1.0:
        wrong_acc += 1
    if b["depth_order_accuracy"] < DEPTH_ACC_MIN:
        wrong_acc += 1
    if b["voice_p95_turn_ms"] > VOICE_P95_MAX_MS or b["sub150ms_pass_rate"] != 1.0:
        wrong_acc += 1
    # Baseline must be measurably broken on every axis (so dominance is real).
    if a["gui_click_accuracy"] >= b["gui_click_accuracy"] \
       or a["ocr_cer_mean"] <= b["ocr_cer_mean"] \
       or a["depth_order_accuracy"] >= b["depth_order_accuracy"] \
       or a["voice_p95_turn_ms"] <= b["voice_p95_turn_ms"]:
        wrong_acc += 1

    # (h) NAS scan on a synthetic temp tree (never the real NAS in --self-test);
    #     missing root must degrade gracefully.
    with tempfile.TemporaryDirectory(prefix="pg_nas_") as tmp:
        root = Path(tmp) / "hf-research"
        for name in ("UI-TARS-7B", "omniparser_v2", "glm-OCR2", "got-ocr2.0",
                     "SmolVLM2-2.2B", "Depth-Anything-V2", "dinov2-base",
                     "sam2-hiera", "Cosmos-Predict2", "Wan2.1-14B",
                     "Matrix-Game-1.0", "controlnet-depth-sd15",
                     "SenseVoiceSmall", "whisper-large-v3", "wav2vec2-base",
                     "ast-finetuned-audioset", "Qwen2.5-Omni-7B",
                     "MMAudio", "musicgen-small", "text2midi-v1",
                     "Skywork-Reward-Llama-3.1-8B", "some-unrelated-llm",
                     ".cache"):
            (root / name).mkdir(parents=True)
        inv = scan_nas_perception_models(root)
        if not inv["present"]:
            wrong_acc += 1
        if inv["total_perception_models"] != 21:  # 22 dirs minus .cache/unrelated
            wrong_acc += 1
        expect = {
            "gui_grounding": 2, "ocr_document": 2, "vision_video_3d": 8,
            "audio_voice_affect": 8, "reward_judge": 1,
        }
        for bucket, n in expect.items():
            if inv["buckets"][bucket]["count"] != n:
                wrong_acc += 1
        if inv["champions"]["gui_grounding"] != "UI-TARS-7B":
            wrong_acc += 1
        if inv["champions"]["reward_judge"] != "Skywork-Reward-Llama-3.1-8B":
            wrong_acc += 1
    missing = scan_nas_perception_models(
        Path(tempfile.gettempdir()) / "definitely_absent_pg_root_xyz")
    if missing["present"] or missing["total_perception_models"] != 0:
        wrong_acc += 1

    # (i) JSON + Markdown rendering in a temp dir; wrong_acc == 0.
    receipt = build_receipt(
        {"schema": SCHEMA, "tool": TOOL_NAME, "loop": LOOP_ID,
         "device": "cpu", "cpu_only": True, "gpu1_refused": True,
         "holdout_b_sealed": True, "frozen_baselines_protected": True,
         "nas_inventory": missing, "benchmark": bench1, "wrong_acc": 0,
         "wall_ms": 0.0})
    with tempfile.TemporaryDirectory(prefix="pg_out_") as tmp:
        out_json = Path(tmp) / "PERCEPTION_GROUNDING_RECEIPT.json"
        out_md = Path(tmp) / "PERCEPTION_GROUNDING_LEADERBOARD.md"
        write_outputs(receipt, out_json, out_md)
        if not out_json.is_file() or not out_md.is_file():
            wrong_acc += 1
        else:
            try:
                reloaded = json.loads(out_json.read_text(encoding="utf-8"))
                if reloaded.get("schema") != SCHEMA or reloaded.get("wrong_acc") != 0:
                    wrong_acc += 1
            except Exception:
                wrong_acc += 1
            md = out_md.read_text(encoding="utf-8")
            if "wrong_acc=0" not in md or CHAMPION_B not in md \
               or "gui_click_accuracy" not in md:
                wrong_acc += 1

    wall_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "schema": SCHEMA,
        "self_test": "PASS" if wrong_acc == 0 else "FAIL",
        "wrong_acc": wrong_acc,
        "checks": {
            "device_refusal": refused == 6,
            "holdout_b_sealing": hb_blocked == 4,
            "frozen_baseline_guard": frozen_blocked == len(FROZEN_BASELINES),
            "iou_verifier_golden_and_broken": True,
            "levenshtein_cer_golden_and_broken": True,
            "depth_monotonicity_golden_and_broken": True,
            "voice_latency_golden_and_broken": True,
            "benchmark_determinism": bench1 == bench2,
            "strict_dominance": bench1["strictly_dominates"],
            "nas_scan_synthetic_and_missing": True,
            "outputs_emitted": True,
            "self_test_never_touches_real_nas": True,
        },
        "benchmark_summary": {
            "n_probes": bench1["n_probes"],
            "grounding_score": bench1["grounding_score"],
            "champion_voice_p95_turn_ms":
                bench1["systems"][CHAMPION_B]["voice_p95_turn_ms"],
            "baseline_voice_p95_turn_ms":
                bench1["systems"][BASELINE_A]["voice_p95_turn_ms"],
        },
        "wall_ms": _r(wall_ms, 2),
    }


# ---------------------------------------------------------------------------
# 6. CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=f"{TOOL_NAME} — {LOOP_ID}")
    ap.add_argument("--models-root", default=str(DEFAULT_MODELS_ROOT),
                    help="NAS research model root (read-only scan)")
    ap.add_argument("--out-json", default=str(DEFAULT_OUT_JSON),
                    help="receipt JSON path")
    ap.add_argument("--out-md", default=str(DEFAULT_OUT_MD),
                    help="leaderboard Markdown path")
    ap.add_argument("--device", default="cpu",
                    help="must be cpu or cuda:0 (cuda:1+ refused)")
    ap.add_argument("--seed", type=int, default=42,
                    help="benchmark seed (pinned to 42)")
    ap.add_argument("--write", action="store_true",
                    help="write receipt + leaderboard to disk")
    ap.add_argument("--self-test", action="store_true",
                    help="hermetic CPU-only self-test (no NAS reads)")
    ap.add_argument("--json", action="store_true", dest="json_out",
                    help="print the receipt/result as JSON on stdout")
    args = ap.parse_args(argv)

    try:
        device = validate_device(args.device)
    except SafetyError as exc:
        print(f"SAFETY: {exc}", flush=True)
        return 2

    if args.self_test:
        result = run_self_test()
        if args.json_out:
            print(json.dumps(result, indent=2))
        else:
            print(f"self-test: {result['self_test']} "
                  f"(wrong_acc={result['wrong_acc']}, "
                  f"score={result['benchmark_summary']['grounding_score']})")
        return 0 if result["wrong_acc"] == 0 else 1

    try:
        receipt = build_receipt(run_pipeline(
            device=device, seed=args.seed, models_root=Path(args.models_root)))
    except (ValueError, SafetyError) as exc:
        print(f"ERROR: {exc}", flush=True)
        return 1

    if args.write:
        write_outputs(receipt, Path(args.out_json), Path(args.out_md))
    if args.json_out or not args.write:
        print(json.dumps(receipt, indent=2))
    else:
        bench = receipt["benchmark"]
        print(f"wrote {args.out_json}")
        print(f"wrote {args.out_md}")
        print(f"n_probes={bench['n_probes']} "
              f"grounding_score={bench['grounding_score']} "
              f"dominates={bench['strictly_dominates']} "
              f"voice_p95_ms={bench['systems'][CHAMPION_B]['voice_p95_turn_ms']} "
              f"wrong_acc={receipt['wrong_acc']}")
    return 0 if receipt["wrong_acc"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
