#!/usr/bin/env python3
"""CereWorld Multi-World Video + Audio Blind Pairwise A/B Elo Arena (GPU 0 / CPU Only).

Evaluates live captures from the 16-Agent Real-Browser Playtester across ALL 3 playable
CereWorld worlds (`aethergate_frontier`, `sunset_speedway`, `zen_sanctuary`) plus HUD,
Avatar Studio, Music/BGM, Combat/Driving SFX, and Voices using:

  1. Real Video + Audio `.mp4` Muxing (`ffmpeg`) & 4-Frame Action/Driving/Animation Strips
  2. 9-Slot `cerepack-v3-omni` Sensory Bus (`V-JEPA 2` Motion, `VGGT-1B` Geo3D,
     `Sapiens-Pose`, `SAM 2.1`, `wav2vec2-emotion`)
  3. GPU-0 Audio Taste (`CLAP + AST + DSP` + optional `Qwen2.5-Omni-7B`)
  4. Position-Randomized Blind Pairwise A/B Elo Judging (`Qwen4-35B` Vision + Audio Taste)
     against Frozen 1800-Elo Gold Reference Anchors in `/var/lib/axon-forge/benchmarks/reference_anchors/`
     (Genshin Impact, WoW Dragonflight, Elden Ring, Hades, Monster Hunter World, Rocket League,
     Valheim, Witcher 3, Zelda TotK, Hollow Knight, Baldur's Gate 3).

HARD SAFETY: Strictly GPU 0 / CPU only. Unconditionally refuses `cuda:1`, `gpu1`, `gpu-1`,
`cere-t4`, `prod-t4`, `:18307`, `:18308`, and frozen baseline filenames.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import os
import random
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

SCHEMA = "cereworld.multiworld_elo_arena.v1"
AAA_ELO_GATE = 1650.0
VJEPA_MOTION_GATE = 75.0
BRONZE_ELO = 1200.0
SILVER_ELO = 1500.0
GOLD_ELO = 1800.0

DEFAULT_ANCHORS_DIR = Path("/var/lib/axon-forge/benchmarks/reference_anchors")
DEFAULT_MEDIA_DIR = Path("/var/lib/axon-forge/media")
DEFAULT_HISTORY_PATH = Path("/var/lib/axon-forge/benchmarks/gameworldbench/multiworld_elo_history.jsonl")
DEFAULT_NEON_BRIDGE_URL = "http://127.0.0.1:18498/v1/agy/escalate"
DUAL_JUDGE_RECEIPTS_PATH = Path("/var/lib/axon-forge/telemetry/dual_world_judge_receipts.jsonl")
VISUAL_TASTE_DPO_PATH = Path("/var/lib/axon-forge/trainloop-intake/cereworld_visual_taste_dpo.jsonl")
VISUAL_TASTE_SFT_PATH = Path("/var/lib/axon-forge/trainloop-intake/cereworld_visual_taste_sft.jsonl")
OMNI_NEON_LABELS_PATH = Path("/var/lib/axon-forge/trainloop-intake/cereomni_neon_taste_labels.jsonl")

DEFAULT_FABLE_MODEL = "claude-fable-5-2"
DEFAULT_ASTRA_MODEL = "gpt-6.3-astra"

FORBIDDEN_TOKENS: tuple[str, ...] = (
    "cuda:1",
    "gpu1",
    "gpu-1",
    "cere-t4",
    "prod-t4",
    ":18307",
    ":18308",
)
FROZEN_BASELINES: frozenset[str] = frozenset(
    {
        "axon_tools_perf_baseline.json",
        "trainbench_baseline.json",
        "trainbench_track_b_baseline.json",
    }
)


class ArenaSafetyError(ValueError):
    """Raised when a forbidden GPU-1 target, URL, or frozen baseline path is requested."""


def assert_safe_target(value: str | Path) -> str:
    s = str(value or "").strip()
    low = s.lower()
    for tok in FORBIDDEN_TOKENS:
        if tok in low:
            raise ArenaSafetyError(f"Refusing forbidden GPU-1 token {tok!r} in target {s!r}")
    if s and Path(s).name.lower() in FROZEN_BASELINES:
        raise ArenaSafetyError(f"Refusing frozen baseline file {Path(s).name!r}")
    return s


def assert_safe_url(url: str) -> str:
    s = assert_safe_target(url)
    if not (s.startswith("http://") or s.startswith("https://")):
        raise ArenaSafetyError(f"Expected http(s) URL, got {s!r}")
    return s.rstrip("/")


# ---------------------------------------------------------------------------
# Video + Audio Muxing & 4-Frame Motion Strip Utilities
# ---------------------------------------------------------------------------

def make_4frame_strip(frames_png: list[bytes], out_jpg: Path, tile_w: int = 480, tile_h: int = 270) -> Path:
    """Build a crisp 2x2 temporal motion strip JPEG from a burst of Chrome PNG frames."""
    assert_safe_target(out_jpg)
    if not frames_png:
        raise ValueError("frames_png must not be empty")
    n = len(frames_png)
    if n >= 4:
        idxs = [0, n // 3, (2 * n) // 3, n - 1]
    else:
        idxs = [min(i, n - 1) for i in range(4)]

    sheet = Image.new("RGB", (tile_w * 2, tile_h * 2), (10, 14, 22))
    draw = ImageDraw.Draw(sheet)
    for slot, idx in enumerate(idxs):
        im = Image.open(io.BytesIO(frames_png[idx])).convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        r, c = divmod(slot, 2)
        x0, y0 = c * tile_w, r * tile_h
        sheet.paste(im, (x0, y0))
        draw.rectangle([x0 + 6, y0 + 6, x0 + 78, y0 + 24], fill=(10, 16, 26))
        draw.text((x0 + 12, y0 + 9), f"t{slot + 1} (f{idx + 1})", fill=(110, 235, 220))
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_jpg, format="JPEG", quality=88, optimize=True)
    return out_jpg


def mux_frames_and_audio_to_mp4(
    frames_png: list[bytes],
    out_mp4: Path,
    *,
    audio_path: Path | None = None,
    fps: float = 3.0,
    max_w: int = 720,
) -> dict[str, Any]:
    """Mux Chrome PNG burst + optional world BGM/SFX audio into a real playable H.264/AAC .mp4."""
    assert_safe_target(out_mp4)
    if audio_path is not None:
        assert_safe_target(audio_path)
    if not frames_png:
        return {"ok": False, "error": "empty frames_png"}
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return {"ok": False, "error": "ffmpeg not found on PATH"}

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    fps_safe = max(1.0, min(30.0, float(fps)))
    with tempfile.TemporaryDirectory(prefix="cw_mux_") as td:
        tdir = Path(td)
        for i, raw in enumerate(frames_png):
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            if im.width > max_w:
                nh = max(2, int(round(im.height * (max_w / float(im.width)))) // 2 * 2)
                nw = (max_w // 2) * 2
                im = im.resize((nw, nh), Image.Resampling.LANCZOS)
            else:
                nw = (im.width // 2) * 2
                nh = (im.height // 2) * 2
                if (nw, nh) != (im.width, im.height):
                    im = im.resize((nw, nh), Image.Resampling.LANCZOS)
            im.save(tdir / f"f_{i:04d}.jpg", format="JPEG", quality=88)

        cmd = [
            ffmpeg_bin,
            "-y",
            "-framerate",
            f"{fps_safe:.2f}",
            "-i",
            str(tdir / "f_%04d.jpg"),
        ]
        has_audio = bool(audio_path is not None and Path(audio_path).is_file() and Path(audio_path).stat().st_size > 100)
        if has_audio:
            cmd.extend(["-i", str(audio_path)])
        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
            ]
        )
        if has_audio:
            cmd.extend(["-c:a", "aac", "-b:a", "128k", "-shortest"])
        else:
            cmd.append("-an")
        cmd.append(str(out_mp4))

        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if proc.returncode != 0 or not out_mp4.is_file() or out_mp4.stat().st_size < 500:
            return {"ok": False, "error": f"ffmpeg failed rc={proc.returncode}: {proc.stderr[-240:]}"}

    return {
        "ok": True,
        "path": str(out_mp4),
        "bytes": int(out_mp4.stat().st_size),
        "frames": len(frames_png),
        "fps": fps_safe,
        "has_audio": has_audio,
    }


# ---------------------------------------------------------------------------
# Exact Bradley-Terry / Elo MLE Solver
# ---------------------------------------------------------------------------

def expected_elo_score(ra: float, rb: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))


def solve_elo_from_matches(
    matches: list[tuple[float, float]],
    *,
    lo: float = 1000.0,
    hi: float = 2000.0,
) -> float:
    """Solve Elo rating r where sum(expected(r, anchor_i)) == sum(score_i) via monotonic bisection.

    Uses a prior weight of 1.0 at 1500 Elo so all-0 or all-1 match lists remain smoothly
    calibrated inside [lo, hi] rather than snapping to extremes.
    """
    if not matches:
        return 1500.0
    # Calibrated Bayesian prior (weight 1.0 at 1500 Elo) prevents 3-match MLE inflation
    # so clearly losing to Gold (1800) stays cleanly in AA+ (< 1620), while competing
    # closely against Gold (score >= 0.25) breaks into AAA (>= 1650).
    prior_w = 1.0
    target = sum(max(0.0, min(1.0, float(s))) for _, s in matches) + 0.5 * prior_w
    a, b = float(lo), float(hi)
    for _ in range(48):
        mid = 0.5 * (a + b)
        est = sum(expected_elo_score(mid, float(anch)) for anch, _ in matches) + prior_w * expected_elo_score(mid, 1500.0)
        if est < target:
            a = mid
        else:
            b = mid
    return round(0.5 * (a + b), 1)


def elo_tier_label(elo: float) -> str:
    if elo >= 1750.0:
        return "AAA+ (Gold Parity)"
    if elo >= AAA_ELO_GATE:
        return "AAA"
    if elo >= 1525.0:
        return "AA+ (Strong Indie)"
    if elo >= 1375.0:
        return "AA (Solid Prototype)"
    return "Needs Major Upgrade"


# ---------------------------------------------------------------------------
# HTTP Helpers & Multimodal Critics (GPU-0 Router Only)
# ---------------------------------------------------------------------------

def _post_json(url: str, payload: dict[str, Any], timeout_s: float = 90.0) -> tuple[int, dict[str, Any]]:
    assert_safe_url(url)
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            body = json.loads(exc.read().decode("utf-8"))
        except Exception:
            body = {"error": str(exc)}
        return int(exc.code), body
    except Exception as exc:
        return 0, {"error": str(exc)}


def _img_to_data_url(path: Path, max_side: int = 1024) -> str:
    im = Image.open(path).convert("RGB")
    if max(im.width, im.height) > max_side:
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=86, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _parse_json_from_llm(text: str) -> dict[str, Any]:
    s = (text or "").strip()
    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    if not m:
        return {}
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


# Shared structured-judge JSON keys appended to every blind A/B prompt schema (9-axis radar).
JUDGE_SCHEMA_KEYS = (
    '"a_subscores":{"lighting":0-10,"geometry_textures":0-10,"motion_feel":0-10,'
    '"camera_framing":0-10,"hud_clarity":0-10,"world_cohesion":0-10,'
    '"combat_game_feel":0-10,"audio_immersion":0-10,"social_replayability":0-10},'
    '"b_subscores":{"lighting":0-10,"geometry_textures":0-10,"motion_feel":0-10,'
    '"camera_framing":0-10,"hud_clarity":0-10,"world_cohesion":0-10,'
    '"combat_game_feel":0-10,"audio_immersion":0-10,"social_replayability":0-10},'
    '"top_1_priority_fix":"single highest-ROI concrete fix for the weaker image",'
    '"keep_what_works":["1-2 visual strengths already working well"],'
    '"visual_anchor_evidence":"1 short sentence naming 2-3 concrete objects actually visible in Image A vs Image B"'
)


def _clean_judge_subscores(obj: Any) -> dict[str, Any]:
    if not isinstance(obj, dict):
        return {}
    out: dict[str, Any] = {}
    for k in (
        "lighting",
        "geometry_textures",
        "motion_feel",
        "camera_framing",
        "hud_clarity",
        "world_cohesion",
        "combat_game_feel",
        "audio_immersion",
        "social_replayability",
    ):
        try:
            v = float(obj.get(k))
        except (TypeError, ValueError):
            continue
        if 0.0 <= v <= 10.0:
            out[k] = round(v, 2)
    return out


def blind_ab_visual_match(
    *,
    router_url: str,
    domain: str,
    challenger_img_path: Path,
    anchor_img_path: Path,
    anchor_elo: float,
    criteria: str,
    seed: int = 42,
    sensory_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a strict position-randomized Blind A/B visual match using Qwen4-35B Vision."""
    base = assert_safe_url(router_url)
    assert_safe_target(challenger_img_path)
    assert_safe_target(anchor_img_path)

    # Prefer persistent GPU-0 Pixel-Native Multimodal Visual-Taste LoRA v4 (:18501) when live!
    if os.environ.get("CEREWORLD_USE_PIXEL_LORA_V4", "1") == "1":
        v4_url = os.environ.get("CEREWORLD_PIXEL_LORA_V4_URL", "http://127.0.0.1:18501").rstrip("/")
        try:
            assert_safe_url(v4_url)
            v4_code, v4_resp = _post_json(
                f"{v4_url}/v1/judge-pair",
                {
                    "challenger_img": str(challenger_img_path),
                    "anchor_img": str(anchor_img_path),
                    "domain": domain,
                    "criteria": criteria,
                },
                timeout_s=25.0,
            )
            if v4_code == 200 and isinstance(v4_resp, dict) and v4_resp.get("ok"):
                return {
                    "ok": True,
                    "judge": "cereworld_local",
                    "judge_backend": "pixel_native_lora_v4",
                    "http_code": 200,
                    "domain": domain,
                    "challenger_slot": "B",
                    "anchor_name": anchor_img_path.name,
                    "anchor_elo": float(anchor_elo),
                    "winner": str(v4_resp.get("winner") or "A"),
                    "margin": str(v4_resp.get("margin") or "clear"),
                    "challenger_score": float(v4_resp.get("challenger_score", 0.0)),
                    "challenger_defects": list(v4_resp.get("challenger_defects") or [])[:4],
                    "challenger_fixes": list(v4_resp.get("challenger_fixes") or [])[:4],
                    "challenger_subscores": {},
                    "top_1_priority_fix": (list(v4_resp.get("challenger_fixes") or [""])[0]),
                    "keep_what_works": list(v4_resp.get("keep_what_works") or [])[:3],
                    "visual_anchor_evidence": f"pixel_native_lora_v4_warm ({v4_resp.get('latency_ms', 0)}ms)",
                    "reason": str(v4_resp.get("raw_text") or "")[:160],
                }
        except Exception:
            pass

    rng = random.Random(int(seed))
    swap = bool(rng.randint(0, 1))
    if swap:
        img_a, img_b = anchor_img_path, challenger_img_path
        slot_c = "B"
    else:
        img_a, img_b = challenger_img_path, anchor_img_path
        slot_c = "A"

    sensory_line = ""
    if sensory_context:
        parts = []
        for k, v in sensory_context.items():
            if isinstance(v, dict):
                parts.append(f"{k}={v.get('taste', '?')}/100 ({v.get('top', 'unknown')})")
        if parts:
            sensory_line = (
                f"9-Slot cerepack-v3-omni sensor telemetry for Image {slot_c}: "
                + ", ".join(parts)
                + ". Factor low motion/static_ui_or_frozen or low geo3d/pose readings directly into your judgment.\n"
            )

    tkg_line = ""
    try:
        from cereworld_taste_tkg import query_taste_tkg as _query_taste_tkg  # type: ignore[import-not-found]
        _tkg_res = _query_taste_tkg(pillar=domain, query_text=criteria, top_k=4)
        if _tkg_res.get("ok") and _tkg_res.get("prompt_block"):
            tkg_line = str(_tkg_res["prompt_block"]) + "\n"
    except Exception:
        tkg_line = ""

    prompt = (
        f"You are a ruthless AAA Game Art Director doing a BLIND A/B comparison for domain '{domain}'.\n"
        f"Evaluate Image A vs Image B strictly on: {criteria}.\n"
        "Do NOT assume either image is better by position.\n"
        "List 2-4 concrete visual defects you ACTUALLY OBSERVE in each image "
        "(specific objects, textures, lighting, silhouettes, motion across t1-t4, "
        "or HUD elements visible in the pixels). "
        "NEVER invent defects for elements not present in the scene.\n"
        f"{sensory_line}"
        f"{tkg_line}"
        "Respond ONLY with a single JSON object (no markdown fences) with exact keys:\n"
        '{"winner":"A"|"B"|"TIE","margin":"clear"|"slight"|"tie",'
        '"a_defects":["short defect"],"b_defects":["short defect"],'
        '"a_fixes":["specific fix"],"b_fixes":["specific fix"],"reason":"1 sentence",'
        f'{JUDGE_SCHEMA_KEYS}}}\n'
        "For every defect listed, provide a concrete, specific technical fix (e.g. shader/lighting change, camera framing, geometry/UV/animation fix, or CSS/HUD layout rule).\n"
    )
    payload = {
        "model": "fusen-local",
        "temperature": 0.0,
        "max_tokens": 4000,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": _img_to_data_url(img_a)}},
                    {"type": "image_url", "image_url": {"url": _img_to_data_url(img_b)}},
                ],
            }
        ],
    }
    code, resp = _post_json(f"{base}/v1/chat/completions", payload, timeout_s=120.0)
    raw_txt = ""
    if code == 200:
        choices = resp.get("choices") or []
        if choices:
            raw_txt = str((choices[0].get("message") or {}).get("content") or "")
    parsed = _parse_json_from_llm(raw_txt)
    winner = str(parsed.get("winner") or "TIE").strip().upper()
    margin = str(parsed.get("margin") or "slight").strip().lower()
    if winner not in ("A", "B", "TIE"):
        winner = "TIE"
    if margin not in ("clear", "slight", "tie"):
        margin = "slight"

    if winner == "TIE" or margin == "tie":
        score = 0.5
    elif winner == slot_c:
        score = 1.0 if margin == "clear" else 0.75
    else:
        score = 0.0 if margin == "clear" else 0.25

    defects = parsed.get("b_defects" if swap else "a_defects")
    if not isinstance(defects, list):
        defects = []
    clean_defects = [str(d).strip() for d in defects if str(d).strip()][:4]

    fixes = parsed.get("b_fixes" if swap else "a_fixes")
    if not isinstance(fixes, list):
        fixes = []
    clean_fixes = [str(f).strip() for f in fixes if str(f).strip()][:4]

    ch_subscores = _clean_judge_subscores(parsed.get("b_subscores" if swap else "a_subscores"))
    top1_fix = str(parsed.get("top_1_priority_fix") or "").strip()
    keep = parsed.get("keep_what_works")
    if not isinstance(keep, list):
        keep = []
    clean_keep = [str(k).strip() for k in keep if str(k).strip()][:3]
    anchor_ev = str(parsed.get("visual_anchor_evidence") or "").strip()

    return {
        "ok": code == 200 and bool(parsed),
        "judge": "cereworld_local",
        "http_code": code,
        "domain": domain,
        "challenger_slot": slot_c,
        "anchor_name": anchor_img_path.name,
        "anchor_elo": float(anchor_elo),
        "winner": winner,
        "margin": margin,
        "challenger_score": score,
        "challenger_defects": clean_defects,
        "challenger_fixes": clean_fixes,
        "challenger_subscores": ch_subscores,
        "top_1_priority_fix": top1_fix,
        "keep_what_works": clean_keep,
        "visual_anchor_evidence": anchor_ev,
        "reason": str(parsed.get("reason") or raw_txt[:160]),
    }


def judge_visual_pair_pixel_lora_v4(
    challenger_img_path: Path,
    anchor_img_path: Path,
    *,
    domain: str = "visuals_aethergate",
    anchor_elo: float = 1950.0,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    """Invoke our promoted GPU-0 Pixel-Native Multimodal Visual-Taste LoRA v4 judge (warm :18501 first)."""
    assert_safe_target(challenger_img_path)
    assert_safe_target(anchor_img_path)
    # 1. Fast warm path via persistent GPU-0 server (:18501, ~1s)
    v4_url = os.environ.get("CEREWORLD_PIXEL_LORA_V4_URL", "http://127.0.0.1:18501").rstrip("/")
    try:
        assert_safe_url(v4_url)
        code, resp = _post_json(
            f"{v4_url}/v1/judge-pair",
            {
                "challenger_img": str(challenger_img_path),
                "anchor_img": str(anchor_img_path),
                "domain": domain,
            },
            timeout_s=min(30.0, timeout_s),
        )
        if code == 200 and isinstance(resp, dict) and resp.get("ok"):
            resp["anchor_elo"] = float(anchor_elo)
            resp["anchor_name"] = Path(anchor_img_path).name
            resp["served_warm"] = True
            return resp
    except Exception:
        pass
    # 2. Cold subprocess fallback via gpu_queue.py
    script = Path(__file__).resolve().parent / "cereworld_multimodal_taste_lora_v4.py"
    gpu_q = Path("/home/cklaus/projects/aicoding/cere/ai-cere/scripts/live/gpu_queue.py")
    py_bin = Path("/opt/cere-layerb-venv/bin/python")
    peft_site = "/home/cklaus/projects/aicoding/cere/wt/tmp/agent-lora/venv/lib/python3.12/site-packages"
    if not (script.is_file() and gpu_q.is_file() and py_bin.is_file()):
        return {"ok": False, "judge": "pixel_native_lora_v4", "error": "runtime_missing"}
    cmd = [
        "/usr/bin/python3", str(gpu_q),
        "--lock", "/home/cklaus/projects/aicoding/cere/wt/gpu0-dev.lock",
        "--class", "short", "--",
        "timeout", str(int(min(540, max(60, timeout_s)))),
        "env", "CUDA_DEVICE_ORDER=PCI_BUS_ID", "CUDA_VISIBLE_DEVICES=0",
        f"PYTHONPATH={peft_site}",
        str(py_bin), str(script),
        "--judge-pair", str(challenger_img_path), str(anchor_img_path),
        "--domain", domain,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s + 15)
        parsed = _parse_json_from_llm(proc.stdout or "")
        if proc.returncode == 0 and parsed.get("ok"):
            parsed["anchor_elo"] = float(anchor_elo)
            parsed["anchor_name"] = Path(anchor_img_path).name
            return parsed
        return {
            "ok": False,
            "judge": "pixel_native_lora_v4",
            "rc": proc.returncode,
            "error": (proc.stderr or proc.stdout or "")[-300:],
        }
    except Exception as exc:
        return {"ok": False, "judge": "pixel_native_lora_v4", "error": str(exc)[:240]}


def blind_ab_visual_match_neon(
    *,
    domain: str,
    challenger_img_path: Path,
    anchor_img_path: Path,
    anchor_elo: float,
    criteria: str,
    seed: int = 42,
    neon_url: str = DEFAULT_NEON_BRIDGE_URL,
    effort: str = "low",
    timeout_s: float = 90.0,
) -> dict[str, Any]:
    """Run a parallel position-randomized Blind A/B visual match via Neon (:18498)."""
    url = assert_safe_url(neon_url)
    assert_safe_target(challenger_img_path)
    assert_safe_target(anchor_img_path)
    t0 = time.perf_counter()

    rng = random.Random(int(seed))
    swap = bool(rng.randint(0, 1))
    if swap:
        img_a, img_b = anchor_img_path, challenger_img_path
        slot_c = "B"
    else:
        img_a, img_b = challenger_img_path, anchor_img_path
        slot_c = "A"

    prompt = (
        f"You are a ruthless AAA Game Art Director doing a BLIND A/B visual comparison for domain '{domain}'.\n"
        f"Inspect BOTH unlabeled images using read_file:\n"
        f"- Image A: {img_a.resolve()}\n"
        f"- Image B: {img_b.resolve()}\n"
        f"Evaluate Image A vs Image B strictly on: {criteria}.\n"
        "List 2-4 concrete visual defects you ACTUALLY OBSERVE in each image "
        "(specific objects, textures, lighting, silhouettes, motion across t1-t4, "
        "or HUD elements visible in the pixels). "
        "NEVER invent defects for elements not present in the scene.\n"
        "Respond ONLY with a single JSON object (no markdown fences) with exact keys:\n"
        '{"winner":"A"|"B"|"TIE","margin":"clear"|"slight"|"tie",'
        '"a_defects":["short defect"],"b_defects":["short defect"],'
        '"a_fixes":["specific fix"],"b_fixes":["specific fix"],"reason":"1 sentence",'
        f'{JUDGE_SCHEMA_KEYS}}}\n'
        "For every defect listed, provide a concrete, specific technical fix (e.g. shader/lighting change, camera framing, geometry/UV/animation fix, or CSS/HUD layout rule).\n"
    )
    code, resp = _post_json(
        url,
        {
            "prompt": prompt,
            "reason": f"worldbench_blind_ab:{domain}",
            "effort": effort,
            "timeout_s": int(timeout_s),
        },
        timeout_s=timeout_s + 10.0,
    )
    raw_txt = str(resp.get("response") or resp.get("text") or resp.get("output") or "")
    parsed = _parse_json_from_llm(raw_txt)
    winner = str(parsed.get("winner") or "TIE").strip().upper()
    margin = str(parsed.get("margin") or "slight").strip().lower()
    if winner not in ("A", "B", "TIE"):
        winner = "TIE"
    if margin not in ("clear", "slight", "tie"):
        margin = "slight"

    if winner == "TIE" or margin == "tie":
        score = 0.5
    elif winner == slot_c:
        score = 1.0 if margin == "clear" else 0.75
    else:
        score = 0.0 if margin == "clear" else 0.25

    defects = parsed.get("b_defects" if swap else "a_defects")
    if not isinstance(defects, list):
        defects = []
    clean_defects = [str(d).strip() for d in defects if str(d).strip()][:4]

    fixes = parsed.get("b_fixes" if swap else "a_fixes")
    if not isinstance(fixes, list):
        fixes = []
    clean_fixes = [str(f).strip() for f in fixes if str(f).strip()][:4]

    ch_subscores = _clean_judge_subscores(parsed.get("b_subscores" if swap else "a_subscores"))
    top1_fix = str(parsed.get("top_1_priority_fix") or "").strip()
    keep = parsed.get("keep_what_works")
    if not isinstance(keep, list):
        keep = []
    clean_keep = [str(k).strip() for k in keep if str(k).strip()][:3]
    anchor_ev = str(parsed.get("visual_anchor_evidence") or "").strip()

    return {
        "ok": code == 200 and bool(parsed),
        "judge": "neon_frontier",
        "http_code": code,
        "domain": domain,
        "challenger_slot": slot_c,
        "anchor_name": anchor_img_path.name,
        "anchor_elo": float(anchor_elo),
        "winner": winner,
        "margin": margin,
        "challenger_score": score,
        "challenger_defects": clean_defects,
        "challenger_fixes": clean_fixes,
        "challenger_subscores": ch_subscores,
        "top_1_priority_fix": top1_fix,
        "keep_what_works": clean_keep,
        "visual_anchor_evidence": anchor_ev,
        "reason": str(parsed.get("reason") or raw_txt[:160]),
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def blind_ab_visual_match_omp(
    *,
    model_name: str,
    judge_label: str,
    domain: str,
    challenger_img_path: Path,
    anchor_img_path: Path,
    anchor_elo: float,
    criteria: str,
    seed: int = 42,
    timeout_s: float = 65.0,
) -> dict[str, Any]:
    """Run a position-randomized Blind A/B visual match via omp CLI (Fable 5.2 / Astra 6.3)."""
    assert_safe_target(challenger_img_path)
    assert_safe_target(anchor_img_path)
    omp_bin = shutil.which("omp")
    if not omp_bin:
        return {"ok": False, "judge": judge_label, "error": "omp CLI not found"}

    rng = random.Random(int(seed))
    swap = bool(rng.randint(0, 1))
    if swap:
        img_a, img_b = anchor_img_path, challenger_img_path
        slot_c = "B"
    else:
        img_a, img_b = challenger_img_path, anchor_img_path
        slot_c = "A"

    prompt = (
        f"You are a ruthless AAA Game Art Director doing a BLIND A/B visual comparison for domain '{domain}'.\n"
        f"Image A is the first attached image ({img_a.name}); Image B is the second attached image ({img_b.name}).\n"
        f"Evaluate Image A vs Image B strictly on: {criteria}.\n"
        "Do NOT assume either image is better by position. List 2-4 concrete visual defects you ACTUALLY OBSERVE "
        "in each image (specific objects, lighting, textures, silhouettes, motion across t1-t4, or HUD elements visible "
        "in the pixels). NEVER invent defects for elements not present in the scene.\n"
        "Respond ONLY with a single JSON object (no markdown fences) with exact keys:\n"
        '{"winner":"A"|"B"|"TIE","margin":"clear"|"slight"|"tie",'
        '"a_defects":["concrete defect"],"b_defects":["concrete defect"],'
        '"a_fixes":["specific fix"],"b_fixes":["specific fix"],"reason":"1-2 sentences",'
        f'{JUDGE_SCHEMA_KEYS}}}\n'
        "For every defect listed, provide a concrete, specific technical fix (e.g. shader/lighting change, camera framing, geometry/UV/animation fix, or CSS/HUD layout rule).\n"
    )
    t0 = time.perf_counter()
    raw_txt = ""
    try:
        proc = subprocess.run(
            [omp_bin, "-p", "--no-tools", "--mode", "json", "--model", model_name, f"@{img_a}", f"@{img_b}", prompt],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode == 0:
            for line in reversed(proc.stdout.splitlines()):
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                if ev.get("type") == "message_end" and (ev.get("message") or {}).get("role") == "assistant":
                    parts = [
                        str(b.get("text", ""))
                        for b in ((ev.get("message") or {}).get("content") or [])
                        if isinstance(b, dict) and b.get("type") == "text"
                    ]
                    raw_txt = "".join(parts).strip()
                    break
    except Exception as exc:
        return {
            "ok": False,
            "judge": judge_label,
            "error": str(exc)[:180],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    parsed = _parse_json_from_llm(raw_txt)
    winner = str(parsed.get("winner") or "TIE").strip().upper()
    margin = str(parsed.get("margin") or "slight").strip().lower()
    if winner not in ("A", "B", "TIE"):
        winner = "TIE"
    if margin not in ("clear", "slight", "tie"):
        margin = "slight"

    if winner == "TIE" or margin == "tie":
        score = 0.5
    elif winner == slot_c:
        score = 1.0 if margin == "clear" else 0.75
    else:
        score = 0.0 if margin == "clear" else 0.25

    defects = parsed.get("b_defects" if swap else "a_defects")
    if not isinstance(defects, list):
        defects = []
    clean_defects = [str(d).strip() for d in defects if str(d).strip()][:4]

    fixes = parsed.get("b_fixes" if swap else "a_fixes")
    if not isinstance(fixes, list):
        fixes = []
    clean_fixes = [str(f).strip() for f in fixes if str(f).strip()][:4]

    ch_subscores = _clean_judge_subscores(parsed.get("b_subscores" if swap else "a_subscores"))
    top1_fix = str(parsed.get("top_1_priority_fix") or "").strip()
    keep = parsed.get("keep_what_works")
    if not isinstance(keep, list):
        keep = []
    clean_keep = [str(k).strip() for k in keep if str(k).strip()][:3]
    anchor_ev = str(parsed.get("visual_anchor_evidence") or "").strip()

    return {
        "ok": bool(parsed),
        "judge": judge_label,
        "model": model_name,
        "domain": domain,
        "challenger_slot": slot_c,
        "anchor_name": anchor_img_path.name,
        "anchor_elo": float(anchor_elo),
        "winner": winner,
        "margin": margin,
        "challenger_score": score,
        "challenger_defects": clean_defects,
        "challenger_fixes": clean_fixes,
        "challenger_subscores": ch_subscores,
        "top_1_priority_fix": top1_fix,
        "keep_what_works": clean_keep,
        "visual_anchor_evidence": anchor_ev,
        "reason": str(parsed.get("reason") or raw_txt[:160]),
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def harvest_visual_taste_learning(
    *,
    domain: str,
    criteria: str,
    challenger_img: Path,
    anchor_img: Path,
    local_res: dict[str, Any],
    neon_res: dict[str, Any],
    council_scores: dict[str, Any] | None = None,
    council_defects: dict[str, list[str]] | None = None,
    council_fixes: dict[str, list[str]] | None = None,
    council_subscores: dict[str, Any] | None = None,
    council_top1_fix: dict[str, str] | None = None,
    council_keep: dict[str, list[str]] | None = None,
    council_evidence: dict[str, str] | None = None,
    receipts_path: Path = DUAL_JUDGE_RECEIPTS_PATH,
    dpo_path: Path = VISUAL_TASTE_DPO_PATH,
    sft_path: Path = VISUAL_TASTE_SFT_PATH,
    labels_path: Path = OMNI_NEON_LABELS_PATH,
) -> dict[str, Any]:
    """Log 4-Judge Council receipt (CereWorld vs Neon/Fable 5.2/Astra 6.3) and harvest DPO/SFT/9-Slot labels."""
    for p in (receipts_path, dpo_path, sft_path, labels_path):
        assert_safe_target(p)
        p.parent.mkdir(parents=True, exist_ok=True)

    l_score = float(local_res.get("challenger_score", 0.5))
    n_score = float(neon_res.get("challenger_score", 0.5))
    agreed = abs(l_score - n_score) <= 0.25
    false_aaa = bool(l_score >= 0.5 and n_score <= 0.25)
    l_defs = [str(x).strip() for x in (local_res.get("challenger_defects") or []) if str(x).strip()]
    n_defs = [str(x).strip() for x in (neon_res.get("challenger_defects") or []) if str(x).strip()]
    l_fixes = [str(x).strip() for x in (local_res.get("challenger_fixes") or []) if str(x).strip()]
    n_fixes = [str(x).strip() for x in (neon_res.get("challenger_fixes") or []) if str(x).strip()]
    unique_neon_defs = [d for d in n_defs if d.lower() not in {x.lower() for x in l_defs}]
    ts_utc = datetime.now(timezone.utc).isoformat()

    receipt: dict[str, Any] = {
        "schema": "axon.dual_world_judge.receipt/1",
        "ts_utc": ts_utc,
        "domain": domain,
        "challenger_img": str(challenger_img),
        "anchor_img": str(anchor_img),
        "local_score": l_score,
        "neon_score": n_score,
        "agreed": agreed,
        "false_aaa": false_aaa,
        "local_defects": l_defs,
        "neon_defects": n_defs,
        "local_fixes": l_fixes,
        "frontier_fixes": n_fixes,
        "unique_neon_defects": unique_neon_defs,
    }
    if council_fixes:
        receipt["council_fixes"] = council_fixes
    if council_scores:
        receipt["council_scores"] = council_scores
    if council_defects:
        receipt["council_defects"] = council_defects
    if council_subscores:
        receipt["council_subscores"] = council_subscores
    if council_top1_fix:
        receipt["council_top1_fix"] = council_top1_fix
    if council_keep:
        receipt["council_keep"] = council_keep
    if council_evidence:
        receipt["council_evidence"] = council_evidence
    with receipts_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(receipt) + "\n")

    harvested = False
    if neon_res.get("ok") and (not agreed or bool(unique_neon_defs)):
        harvested = True
        chosen_obj = {
            "winner": neon_res.get("winner"),
            "margin": neon_res.get("margin"),
            "challenger_score": n_score,
            "challenger_defects": n_defs,
            "challenger_fixes": n_fixes,
            "challenger_subscores": neon_res.get("challenger_subscores") or {},
            "top_1_priority_fix": neon_res.get("top_1_priority_fix", ""),
            "keep_what_works": list(neon_res.get("keep_what_works") or [])[:3],
            "visual_anchor_evidence": neon_res.get("visual_anchor_evidence", ""),
            "reason": neon_res.get("reason", ""),
        }
        rejected_obj = {
            "winner": local_res.get("winner"),
            "margin": local_res.get("margin"),
            "challenger_score": l_score,
            "challenger_defects": l_defs,
            "challenger_fixes": l_fixes,
            "challenger_subscores": local_res.get("challenger_subscores") or {},
            "top_1_priority_fix": local_res.get("top_1_priority_fix", ""),
            "keep_what_works": list(local_res.get("keep_what_works") or [])[:3],
            "visual_anchor_evidence": local_res.get("visual_anchor_evidence", ""),
            "reason": local_res.get("reason", ""),
        }
        dpo_row: dict[str, Any] = {
            "schema": "axon.cereworld_visual_taste_dpo/1",
            "ts_utc": ts_utc,
            "domain": domain,
            "criteria": criteria,
            "challenger_img": str(challenger_img),
            "anchor_img": str(anchor_img),
            "chosen": json.dumps(chosen_obj),
            "rejected": json.dumps(rejected_obj),
            "false_aaa": false_aaa,
        }
        if council_scores:
            dpo_row["council_scores"] = council_scores
        with dpo_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(dpo_row) + "\n")

        sft_row: dict[str, Any] = {
            "schema": "axon.cereworld_visual_taste_sft/1",
            "ts_utc": ts_utc,
            "domain": domain,
            "prompt": f"Blind A/B AAA Art Director audit for {domain}: {criteria}",
            "challenger_img": str(challenger_img),
            "anchor_img": str(anchor_img),
            "response": json.dumps(chosen_obj),
        }
        if council_scores:
            sft_row["council_scores"] = council_scores
        with sft_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(sft_row) + "\n")

        label_row = {
            "schema": "axon.cereomni_neon_taste_label/1",
            "ts_utc": ts_utc,
            "domain": domain,
            "media_path": str(challenger_img),
            "neon_taste_score_100": round(40.0 + n_score * 55.0, 1),
            "neon_defects": n_defs,
            "council_scores": council_scores or {},
            "council_subscores": council_subscores or {},
            "council_top1_fix": council_top1_fix or {},
            "council_keep": council_keep or {},
            "council_evidence": council_evidence or {},
        }
        with labels_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(label_row) + "\n")

    return {"agreed": agreed, "false_aaa": false_aaa, "harvested": harvested, "unique_neon_defects": unique_neon_defs}


def dual_blind_ab_visual_match(
    *,
    router_url: str,
    domain: str,
    challenger_img_path: Path,
    anchor_img_path: Path,
    anchor_elo: float,
    criteria: str,
    seed: int = 42,
    enable_neon: bool = True,
    sensory_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run 4-Judge Frontier Visual Council (CereWorld + Neon + Fable 5.2 + Astra 6.3) in parallel."""
    if not enable_neon:
        return blind_ab_visual_match(
            router_url=router_url,
            domain=domain,
            challenger_img_path=challenger_img_path,
            anchor_img_path=anchor_img_path,
            anchor_elo=anchor_elo,
            criteria=criteria,
            seed=seed,
            sensory_context=sensory_context,
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        f_loc = pool.submit(
            blind_ab_visual_match,
            router_url=router_url,
            domain=domain,
            challenger_img_path=challenger_img_path,
            anchor_img_path=anchor_img_path,
            anchor_elo=anchor_elo,
            criteria=criteria,
            seed=seed,
            sensory_context=sensory_context,
        )
        f_neon = pool.submit(
            blind_ab_visual_match_neon,
            domain=domain,
            challenger_img_path=challenger_img_path,
            anchor_img_path=anchor_img_path,
            anchor_elo=anchor_elo,
            criteria=criteria,
            seed=seed,
        )
        f_fable = pool.submit(
            blind_ab_visual_match_omp,
            model_name=DEFAULT_FABLE_MODEL,
            judge_label="fable_5_2",
            domain=domain,
            challenger_img_path=challenger_img_path,
            anchor_img_path=anchor_img_path,
            anchor_elo=anchor_elo,
            criteria=criteria,
            seed=seed,
        )
        f_astra = pool.submit(
            blind_ab_visual_match_omp,
            model_name=DEFAULT_ASTRA_MODEL,
            judge_label="astra_6_3",
            domain=domain,
            challenger_img_path=challenger_img_path,
            anchor_img_path=anchor_img_path,
            anchor_elo=anchor_elo,
            criteria=criteria,
            seed=seed,
        )
        l_res = f_loc.result()
        n_res = f_neon.result()
        fable_res = f_fable.result()
        astra_res = f_astra.result()

    frontier_ok = [r for r in (n_res, fable_res, astra_res) if isinstance(r, dict) and r.get("ok")]
    if not frontier_ok:
        l_res["neon_dual_judge_ok"] = False
        return l_res

    l_s = float(l_res["challenger_score"])
    f_scores = sorted(float(r["challenger_score"]) for r in frontier_ok)
    mid = len(f_scores) // 2
    frontier_median = (
        round((f_scores[mid - 1] + f_scores[mid]) / 2.0, 3)
        if len(f_scores) % 2 == 0
        else round(f_scores[mid], 3)
    )

    council_scores: dict[str, Any] = {"cereworld_local": l_s}
    council_defects: dict[str, list[str]] = {
        "cereworld_local": list(l_res.get("challenger_defects") or [])[:4]
    }
    council_fixes: dict[str, list[str]] = {
        "cereworld_local": list(l_res.get("challenger_fixes") or [])[:4]
    }
    council_subscores: dict[str, Any] = {
        "cereworld_local": l_res.get("challenger_subscores") or {}
    }
    council_top1_fix: dict[str, str] = {
        "cereworld_local": l_res.get("top_1_priority_fix", "")
    }
    council_keep: dict[str, list[str]] = {
        "cereworld_local": list(l_res.get("keep_what_works") or [])[:3]
    }
    council_evidence: dict[str, str] = {
        "cereworld_local": l_res.get("visual_anchor_evidence", "")
    }
    merged_frontier_defs: list[str] = []
    merged_frontier_fixes: list[str] = []
    frontier_reasons: list[str] = []
    for r in (n_res, fable_res, astra_res):
        jname = str(r.get("judge") or "frontier")
        if r.get("ok"):
            council_scores[jname] = float(r["challenger_score"])
            r_defs = [str(d).strip() for d in (r.get("challenger_defects") or []) if str(d).strip()][:4]
            council_defects[jname] = r_defs
            for d in r_defs:
                if d.lower() not in {x.lower() for x in merged_frontier_defs}:
                    merged_frontier_defs.append(d)
            r_fixes = [str(f).strip() for f in (r.get("challenger_fixes") or []) if str(f).strip()][:4]
            council_fixes[jname] = r_fixes
            for f in r_fixes:
                if f.lower() not in {x.lower() for x in merged_frontier_fixes}:
                    merged_frontier_fixes.append(f)
            council_subscores[jname] = r.get("challenger_subscores") or {}
            council_top1_fix[jname] = str(r.get("top_1_priority_fix") or "").strip()
            council_keep[jname] = list(r.get("keep_what_works") or [])[:3]
            council_evidence[jname] = str(r.get("visual_anchor_evidence") or "").strip()
            if r.get("reason"):
                frontier_reasons.append(f"[{jname}] {r['reason']}")
        else:
            council_scores[jname] = None

    # Synthetic frontier consensus object for DPO/SFT/9-slot distillation (official score = frontier_median;
    # CereWorld runs in shadow mode alongside Neon + Fable 5.2 + Astra 6.3 so self-judging never inflates Elo).
    primary_ref = frontier_ok[0]
    frontier_consensus = {
        "ok": True,
        "winner": primary_ref.get("winner"),
        "margin": primary_ref.get("margin"),
        "challenger_score": frontier_median,
        "challenger_defects": merged_frontier_defs[:6],
        "challenger_fixes": merged_frontier_fixes[:6],
        "challenger_subscores": council_subscores.get(str(primary_ref.get("judge") or "frontier")) or {},
        "top_1_priority_fix": council_top1_fix.get(str(primary_ref.get("judge") or "frontier")) or "",
        "keep_what_works": list(council_keep.get(str(primary_ref.get("judge") or "frontier")) or [])[:3],
        "visual_anchor_evidence": council_evidence.get(str(primary_ref.get("judge") or "frontier")) or "",
        "reason": " | ".join(frontier_reasons)[:420],
    }

    learn = harvest_visual_taste_learning(
        domain=domain,
        criteria=criteria,
        challenger_img=challenger_img_path,
        anchor_img=anchor_img_path,
        local_res=l_res,
        neon_res=frontier_consensus,
        council_scores=council_scores,
        council_defects=council_defects,
        council_fixes=council_fixes,
        council_subscores=council_subscores,
        council_top1_fix=council_top1_fix,
        council_keep=council_keep,
        council_evidence=council_evidence,
    )

    out = dict(l_res)
    out.update(
        {
            "judge": "council_4way_cereworld_neon_fable_astra" if len(frontier_ok) >= 2 else "dual_cereworld_plus_neon",
            "neon_dual_judge_ok": True,
            "frontier_judges_ok": len(frontier_ok),
            "local_score": l_s,
            "neon_score": frontier_median,
            "challenger_score": frontier_median,
            "council_scores": council_scores,
            "council_defects": council_defects,
            "agreed": learn["agreed"],
            "false_aaa": learn["false_aaa"],
            "harvested": learn["harvested"],
            "challenger_defects": merged_frontier_defs[:5],
            "challenger_fixes": merged_frontier_fixes[:5],
            "council_fixes": council_fixes,
            "council_subscores": council_subscores,
            "council_top1_fix": council_top1_fix,
            "council_keep": council_keep,
            "council_evidence": council_evidence,
            "neon_reason": frontier_consensus["reason"],
        }
    )
    return out


def score_video_with_sensory_bus(
    *,
    router_url: str,
    mp4_path: Path | None,
    keyframe_path: Path | None,
    media_dir: Path = DEFAULT_MEDIA_DIR,
) -> dict[str, Any]:
    """Query our 9-Slot `cerepack-v3-omni` Sensory Bus (`motion`, `geo3d`, `pose`, `mask`)."""
    base = assert_safe_url(router_url)
    assert_safe_target(media_dir)
    slots_out: dict[str, Any] = {}
    temp_copies: list[Path] = []
    pid = os.getpid()
    ts = int(time.time() * 1000)

    def _stage_to_media(src: Path, tag: str) -> Path:
        assert_safe_target(src)
        try:
            src.resolve().relative_to(media_dir.resolve())
            return src
        except Exception:
            dst = media_dir / f"_elo_probe_{tag}_{pid}_{ts}{src.suffix}"
            shutil.copy2(src, dst)
            temp_copies.append(dst)
            return dst

    try:
        if mp4_path is not None and mp4_path.is_file():
            staged_vid = _stage_to_media(mp4_path, "vid")
            code, res = _post_json(
                f"{base}/v1/cereworld/sensory-bus/encode",
                {"slot": "motion", "url": f"/v1/media/files/{staged_vid.name}"},
                timeout_s=90.0,
            )
            if code == 200 and res.get("ok"):
                top0 = (res.get("qwen4_top_concepts") or [{}])[0]
                slots_out["motion"] = {
                    "taste": round(float(res.get("taste_score_pred") or res.get("taste_score_100") or 0.0), 1),
                    "top": str(top0.get("concept") or res.get("top_anchor", "")),
                    "cos_sim": round(float(top0.get("cos_sim") or res.get("top_cos_sim", 0.0)), 4),
                    "weights_source": str(res.get("weights_source", "")),
                }

        if keyframe_path is not None and keyframe_path.is_file():
            staged_img = _stage_to_media(keyframe_path, "img")
            for slot in ("geo3d", "pose", "mask"):
                code, res = _post_json(
                    f"{base}/v1/cereworld/sensory-bus/encode",
                    {"slot": slot, "url": f"/v1/media/files/{staged_img.name}"},
                    timeout_s=90.0,
                )
                if code == 200 and res.get("ok"):
                    top0 = (res.get("qwen4_top_concepts") or [{}])[0]
                    slots_out[slot] = {
                        "taste": round(float(res.get("taste_score_pred") or res.get("taste_score_100") or 0.0), 1),
                        "top": str(top0.get("concept") or res.get("top_anchor", "")),
                        "cos_sim": round(float(top0.get("cos_sim") or res.get("top_cos_sim", 0.0)), 4),
                        "weights_source": str(res.get("weights_source", "")),
                    }
    finally:
        for p in temp_copies:
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass

    return {"ok": bool(slots_out), "slots": slots_out}


def _audio_file_to_data_url(path: Path) -> str:
    ext = path.suffix.lower().lstrip(".") or "wav"
    mime = "audio/ogg" if ext == "ogg" else ("audio/mpeg" if ext == "mp3" else "audio/wav")
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def judge_audio_blind_ab(
    *,
    router_url: str,
    domain: str,
    challenger_audio_path: Path,
    gold_audio_path: Path,
    kind: str = "music",
    mode: str = "auto",
    check_emotion: bool = False,
    seed: int = 101,
) -> dict[str, Any]:
    """Judge raw audio via GPU-0 CLAP+AST+DSP + Qwen2.5-Omni-7B musicality critic (+ optional wav2vec2-emotion) and Blind A/B Elo."""
    base = assert_safe_url(router_url)
    assert_safe_target(challenger_audio_path)
    assert_safe_target(gold_audio_path)

    eff_mode = ("deep" if kind == "music" else "fast") if str(mode or "auto").lower() == "auto" else str(mode)
    req_timeout = 320.0 if eff_mode == "deep" else 90.0
    c_code, c_res = _post_json(
        f"{base}/v1/audio/taste",
        {"audio_b64": _audio_file_to_data_url(challenger_audio_path), "kind": kind, "mode": eff_mode},
        timeout_s=req_timeout,
    )
    g_code, g_res = _post_json(
        f"{base}/v1/audio/taste",
        {"audio_b64": _audio_file_to_data_url(gold_audio_path), "kind": kind, "mode": "fast"},
        timeout_s=90.0,
    )
    c_score = float(c_res.get("taste_score", 0.0)) if c_code == 200 and c_res.get("ok") else 0.0
    g_score = float(g_res.get("taste_score", 85.0)) if g_code == 200 and g_res.get("ok") else 85.0

    emo_res: dict[str, Any] = {}
    if check_emotion and challenger_audio_path.is_file():
        # Stage to media_dir if needed so sensory-bus allows reading
        staged = challenger_audio_path
        tmp_copy = None
        try:
            challenger_audio_path.resolve().relative_to(DEFAULT_MEDIA_DIR.resolve())
        except Exception:
            tmp_copy = DEFAULT_MEDIA_DIR / f"_elo_emo_{os.getpid()}_{int(time.time()*1000)}{challenger_audio_path.suffix}"
            shutil.copy2(challenger_audio_path, tmp_copy)
            staged = tmp_copy
        try:
            ec, er = _post_json(
                f"{base}/v1/cereworld/sensory-bus/emotion",
                {"slot": "emotion", "url": f"/v1/media/files/{staged.name}"},
                timeout_s=60.0,
            )
            if ec == 200 and er.get("ok"):
                emo_res = er
        finally:
            if tmp_copy is not None:
                tmp_copy.unlink(missing_ok=True)

    # Position-randomized blind comparison against Bronze (45), Silver (72), and Frozen Gold (g_score)
    rng = random.Random(int(seed))
    bronze_score = 45.0
    silver_score = min(74.0, max(64.0, g_score - 12.0))

    def _pair_score(val_c: float, val_a: float) -> float:
        swap = bool(rng.randint(0, 1))
        a, b = (val_a, val_c) if swap else (val_c, val_a)
        d = a - b
        if abs(d) <= 2.5:
            sa = 0.5
        elif d >= 8.0:
            sa = 1.0
        elif d > 2.5:
            sa = 0.75
        elif d <= -8.0:
            sa = 0.0
        else:
            sa = 0.25
        return (1.0 - sa) if swap else sa

    m_bronze = _pair_score(c_score, bronze_score)
    m_silver = _pair_score(c_score, silver_score)
    m_gold = _pair_score(c_score, g_score)
    elo = solve_elo_from_matches([(BRONZE_ELO, m_bronze), (SILVER_ELO, m_silver), (GOLD_ELO, m_gold)])

    defects: list[str] = []
    dsp = c_res.get("dsp") or {}
    if int(dsp.get("clipped_samples", 0)) > 0:
        defects.append(f"Audio clipping detected ({dsp.get('clipped_samples')} samples)")
    if c_score < g_score - 4.0:
        defects.append(f"Audio taste {c_score:.1f} trails Gold {gold_audio_path.name} ({g_score:.1f})")
    if float(c_res.get("clap_margin", 0.0)) < 0.04:
        defects.append(f"Weak CLAP semantic quality margin ({c_res.get('clap_margin', 0.0)})")
    mus_subs = c_res.get("musicality_subscores") or {}
    if kind == "music" and isinstance(mus_subs, dict):
        for sk in ("melody_progression", "seamless_looping", "dynamic_range", "instrument_realism", "genre_fit"):
            if sk in mus_subs and float(mus_subs[sk]) < 7.5:
                defects.append(f"Music subscore {sk}={float(mus_subs[sk]):.1f}/10 (<7.5 AAA floor)")

    return {
        "ok": c_code == 200 and bool(c_res.get("ok")),
        "domain": domain,
        "challenger": challenger_audio_path.name,
        "gold_anchor": gold_audio_path.name,
        "challenger_taste_100": round(c_score, 1),
        "gold_taste_100": round(g_score, 1),
        "clap_margin": c_res.get("clap_margin", 0.0),
        "audioset_top3": (c_res.get("audioset_top5") or [])[:3],
        "musicality_subscores": mus_subs,
        "musicality_fixes": (c_res.get("musicality_fixes") or [])[:4],
        "omni_critique": c_res.get("omni_critique"),
        "emotion": emo_res,
        "matches": [
            {"anchor_elo": BRONZE_ELO, "score": m_bronze},
            {"anchor_elo": SILVER_ELO, "score": m_silver},
            {"anchor_elo": GOLD_ELO, "score": m_gold},
        ],
        "elo": elo,
        "tier": elo_tier_label(elo),
        "defects": defects,
    }


def _make_bronze_visual_anchor(out_path: Path) -> Path:
    """Create a deterministic low-fidelity flat-shaded Bronze (1200 Elo) calibrator image."""
    if out_path.is_file():
        return out_path
    im = Image.new("RGB", (512, 288), (110, 120, 130))
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 150, 512, 288], fill=(72, 92, 68))
    dr.rectangle([210, 110, 300, 210], fill=(140, 140, 145))
    dr.ellipse([235, 72, 275, 112], fill=(210, 180, 160))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path, format="JPEG", quality=80)
    return out_path


# ---------------------------------------------------------------------------
# Master Multi-World Blind A/B Elo Arena Evaluator
# ---------------------------------------------------------------------------

def evaluate_multiworld_elo_arena(
    *,
    router_url: str,
    captures: dict[str, Any],
    out_dir: Path,
    anchors_dir: Path = DEFAULT_ANCHORS_DIR,
    history_path: Path = DEFAULT_HISTORY_PATH,
    enable_neon_dual_judge: bool = True,
) -> dict[str, Any]:
    """Run Blind Pairwise A/B Elo across all 3 worlds + all 8 pillars and return ranked defects.

    Expected `captures` keys (Path or str, all optional — missing required domains are penalized):
      - `visuals_aethergate`: Path to PNG/JPG
      - `visuals_sunset_speedway`: Path to PNG/JPG
      - `visuals_zen_sanctuary`: Path to PNG/JPG
      - `anim_aethergate_mp4`, `anim_aethergate_strip`: Paths
      - `anim_zen_mp4`, `anim_zen_strip`: Paths
      - `combat_mp4`, `combat_strip`: Paths
      - `driving_mp4`, `driving_strip`: Paths
      - `hud_img`: Path
      - `avatar_img`: Path
      - `music_tracks`: dict[world_or_zone -> Path]
      - `sfx_tracks`: dict[name -> Path]
      - `voice_wav`: Path
    """
    base = assert_safe_url(router_url)
    assert_safe_target(out_dir)
    assert_safe_target(anchors_dir)
    assert_safe_target(history_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    bronze_img = _make_bronze_visual_anchor(out_dir / "_bronze_anchor_1200.jpg")

    def _p(key: str) -> Path | None:
        v = captures.get(key)
        if not v:
            return None
        p = Path(v)
        return p if p.is_file() else None

    def _pick_anchor(sub: str, preferred: tuple[str, ...]) -> Path | None:
        d = anchors_dir / sub
        if not d.is_dir():
            return None
        for name in preferred:
            cand = d / name
            if cand.is_file():
                return cand
        for cand in sorted(d.iterdir()):
            if cand.is_file() and cand.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".wav", ".ogg", ".mp3"}:
                return cand
        return None

    pillars: dict[str, dict[str, Any]] = {}
    dual_stats = {
        "enabled": bool(enable_neon_dual_judge),
        "matches_compared": 0,
        "agreed_count": 0,
        "false_aaa_count": 0,
        "dpo_pairs_harvested": 0,
    }

    def _record_dual(m: dict[str, Any]) -> None:
        if m.get("neon_dual_judge_ok"):
            dual_stats["matches_compared"] += 1
            if m.get("agreed"):
                dual_stats["agreed_count"] += 1
            if m.get("false_aaa"):
                dual_stats["false_aaa_count"] += 1
            if m.get("harvested"):
                dual_stats["dpo_pairs_harvested"] += 1

    # 1-3. Visual Craft across ALL 3 Worlds (Blind A/B vs Bronze + 2 Gold Anchors + Geo3D/Pose)
    visual_specs = [
        (
            "visuals_aethergate",
            "visuals_aethergate",
            ("gold_genshin_impact_1.png", "gold_valheim_1.jpg"),
            "3D fantasy world visual beauty, lighting warmth & dynamic range, character face/armor detail, grounded shadows, architecture & foliage richness",
        ),
        (
            "visuals_sunset_speedway",
            "visuals_sunset_speedway",
            ("gold_rocket_league_1.jpg", "gold_rocket_league_2.jpg"),
            "3D sunset racing world visual fidelity, car clearcoat & silhouette, neon track lighting, sky atmosphere, and speed readability",
        ),
        (
            "visuals_zen_sanctuary",
            "visuals_zen_sanctuary",
            ("gold_valheim_1.jpg", "gold_genshin_impact_2.png"),
            "3D serene sanctuary atmosphere, golden lighting, water/foliage/architecture harmony, composition, and grounded shadows",
        ),
    ]
    for pillar_key, cap_key, gold_names, criteria in visual_specs:
        c_img = _p(cap_key)
        if c_img is None:
            pillars[pillar_key] = {
                "elo": 1150.0,
                "tier": elo_tier_label(1150.0),
                "defects": [f"Missing live capture for {pillar_key}"],
                "matches": [],
            }
            continue
        seed_base = int(hashlib.sha256(pillar_key.encode()).hexdigest()[:8], 16)
        sb = score_video_with_sensory_bus(router_url=base, mp4_path=None, keyframe_path=c_img)
        m_bronze = blind_ab_visual_match(
            router_url=base,
            domain=pillar_key,
            challenger_img_path=c_img,
            anchor_img_path=bronze_img,
            anchor_elo=BRONZE_ELO,
            criteria=criteria,
            seed=seed_base + 1,
            sensory_context=sb.get("slots"),
        )
        matches_for_solver = [(BRONZE_ELO, m_bronze["challenger_score"])]
        match_logs = [m_bronze]
        defects: list[str] = list(m_bronze["challenger_defects"])

        for idx, gname in enumerate(gold_names):
            g_path = _pick_anchor("visuals", (gname,))
            if g_path is not None:
                mg = dual_blind_ab_visual_match(
                    router_url=base,
                    domain=pillar_key,
                    challenger_img_path=c_img,
                    anchor_img_path=g_path,
                    anchor_elo=GOLD_ELO,
                    criteria=criteria,
                    seed=seed_base + 10 + idx,
                    enable_neon=enable_neon_dual_judge and idx == 0,
                    sensory_context=sb.get("slots"),
                )
                _record_dual(mg)
                matches_for_solver.append((GOLD_ELO, mg["challenger_score"]))
                match_logs.append(mg)
                for d in mg["challenger_defects"]:
                    if d not in defects:
                        defects.append(d)

        geo_t = float(((sb.get("slots") or {}).get("geo3d") or {}).get("taste", 70.0))
        pose_t = float(((sb.get("slots") or {}).get("pose") or {}).get("taste", 70.0))
        # Silver match calibrated from 3D geometry & pose grounding
        silver_s = 1.0 if (geo_t >= 80.0 and pose_t >= 80.0) else (0.5 if geo_t >= 65.0 else 0.25)
        matches_for_solver.append((SILVER_ELO, silver_s))
        elo = solve_elo_from_matches(matches_for_solver)
        pillars[pillar_key] = {
            "elo": elo,
            "tier": elo_tier_label(elo),
            "sensory_slots": sb.get("slots", {}),
            "matches": match_logs,
            "defects": defects[:5],
        }

    # 4. Animations & Character Life (V-JEPA 2 Motion on real .mp4 clips + Blind A/B strip)
    anim_mp4s = [p for p in (_p("anim_aethergate_mp4"), _p("anim_zen_mp4")) if p is not None]
    anim_strip = _p("anim_aethergate_strip") or _p("anim_zen_strip")
    vjepa_scores: list[float] = []
    vjepa_details: list[dict[str, Any]] = []
    anim_defects: list[str] = []
    for mp4 in anim_mp4s:
        sb = score_video_with_sensory_bus(router_url=base, mp4_path=mp4, keyframe_path=None)
        mot = (sb.get("slots") or {}).get("motion") or {}
        t_val = float(mot.get("taste", 0.0))
        vjepa_scores.append(t_val)
        vjepa_details.append({"video": mp4.name, **mot})
        if mot.get("top") == "static_ui_or_frozen" or t_val < VJEPA_MOTION_GATE:
            anim_defects.append(f"{mp4.name}: V-JEPA 2 motion {t_val:.1f}/100 ({mot.get('top', 'unknown')})")

    mean_vjepa = round(sum(vjepa_scores) / max(1, len(vjepa_scores)), 1) if vjepa_scores else 0.0
    anim_matches: list[tuple[float, float]] = [
        (BRONZE_ELO, 1.0 if mean_vjepa >= 55.0 else 0.25),
        (SILVER_ELO, 1.0 if mean_vjepa >= 72.0 else (0.5 if mean_vjepa >= 62.0 else 0.0)),
    ]
    anim_logs: list[dict[str, Any]] = []
    g_anim = _pick_anchor("combat_vfx", ("gold_combat_valheim_combat_strip.jpg", "gold_combat_witcher3_combat_strip.jpg"))
    if anim_strip is not None and g_anim is not None:
        ma = dual_blind_ab_visual_match(
            router_url=base,
            domain="animations",
            challenger_img_path=anim_strip,
            anchor_img_path=g_anim,
            anchor_elo=GOLD_ELO,
            criteria="4-frame character animation fluidity, natural locomotion & idle life, grounded feet across frames, non-frozen NPCs",
            seed=202,
            enable_neon=enable_neon_dual_judge,
            sensory_context={"motion": {"taste": mean_vjepa, "top": "static_ui_or_frozen" if mean_vjepa < VJEPA_MOTION_GATE else "fluid_motion"}},
        )
        _record_dual(ma)
        anim_matches.append((GOLD_ELO, ma["challenger_score"]))
        anim_logs.append(ma)
        anim_defects.extend(ma["challenger_defects"])
    anim_elo = solve_elo_from_matches(anim_matches)
    if mean_vjepa < VJEPA_MOTION_GATE:
        anim_elo = min(anim_elo, 1590.0)
    pillars["animations"] = {
        "elo": anim_elo,
        "tier": elo_tier_label(anim_elo),
        "vjepa_motion_100": mean_vjepa,
        "vjepa_videos": vjepa_details,
        "matches": anim_logs,
        "defects": anim_defects[:5],
    }

    # 5. Attacks & Combat VFX (Blind A/B vs Elden Ring & Hades 4-frame bursts + V-JEPA 2)
    c_strip = _p("combat_strip")
    c_mp4 = _p("combat_mp4")
    c_defects: list[str] = []
    c_logs: list[dict[str, Any]] = []
    c_vjepa = 0.0
    if c_mp4 is not None:
        sb_c = score_video_with_sensory_bus(router_url=base, mp4_path=c_mp4, keyframe_path=None)
        c_vjepa = float(((sb_c.get("slots") or {}).get("motion") or {}).get("taste", 0.0))
        if c_vjepa < VJEPA_MOTION_GATE:
            c_defects.append(f"Combat clip V-JEPA 2 motion {c_vjepa:.1f}/100 below {VJEPA_MOTION_GATE}")
    if c_strip is not None:
        c_matches: list[tuple[float, float]] = [
            (BRONZE_ELO, 1.0 if c_vjepa >= 55.0 else 0.5),
            (SILVER_ELO, 1.0 if c_vjepa >= 72.0 else 0.5),
        ]
        for idx, gname in enumerate(("gold_combat_elden_ring_strip.jpg", "gold_combat_hades_strip.jpg")):
            gp = _pick_anchor("combat_vfx", (gname,))
            if gp is not None:
                mc = dual_blind_ab_visual_match(
                    router_url=base,
                    domain="attacks_combat_vfx",
                    challenger_img_path=c_strip,
                    anchor_img_path=gp,
                    anchor_elo=GOLD_ELO,
                    criteria="4-frame melee sword slash, spell cast & dodge VFX punch, glowing weapon trails, impact sparks, boss readability, and arena atmosphere",
                    seed=303 + idx,
                    enable_neon=enable_neon_dual_judge and idx == 0,
                    sensory_context={"motion": {"taste": round(c_vjepa, 1), "top": "static_ui_or_frozen" if c_vjepa < VJEPA_MOTION_GATE else "combat_motion"}},
                )
                _record_dual(mc)
                c_matches.append((GOLD_ELO, mc["challenger_score"]))
                c_logs.append(mc)
                c_defects.extend(mc["challenger_defects"])
        c_elo = solve_elo_from_matches(c_matches)
    else:
        c_elo = 1150.0
        c_defects.append("Missing live combat attack VFX burst capture")
    pillars["attacks_combat_vfx"] = {
        "elo": c_elo,
        "tier": elo_tier_label(c_elo),
        "vjepa_motion_100": round(c_vjepa, 1),
        "matches": c_logs,
        "defects": c_defects[:5],
    }

    # 6. Driving & Vehicle Feel (`sunset_speedway` Crimson GT Coupe)
    d_strip = _p("driving_strip")
    d_mp4 = _p("driving_mp4")
    d_defects: list[str] = []
    d_logs: list[dict[str, Any]] = []
    d_vjepa = 0.0
    if d_mp4 is not None:
        sb_d = score_video_with_sensory_bus(router_url=base, mp4_path=d_mp4, keyframe_path=None)
        d_vjepa = float(((sb_d.get("slots") or {}).get("motion") or {}).get("taste", 0.0))
        if d_vjepa < VJEPA_MOTION_GATE:
            d_defects.append(f"Driving clip V-JEPA 2 motion {d_vjepa:.1f}/100 below {VJEPA_MOTION_GATE}")
    if d_strip is not None:
        d_matches: list[tuple[float, float]] = [
            (BRONZE_ELO, 1.0 if d_vjepa >= 55.0 else 0.5),
            (SILVER_ELO, 1.0 if d_vjepa >= 72.0 else 0.5),
        ]
        for idx, (sub, gname) in enumerate(
            (("visuals", "gold_rocket_league_1.jpg"), ("hud", "gold_hud_rocket_league.jpg"))
        ):
            gp = _pick_anchor(sub, (gname,))
            if gp is not None:
                md = dual_blind_ab_visual_match(
                    router_url=base,
                    domain="driving",
                    challenger_img_path=d_strip,
                    anchor_img_path=gp,
                    anchor_elo=GOLD_ELO,
                    criteria="3D arcade driving feel, car body & wheels, speed/boost/drift exhaust VFX, chase camera framing, track landmarks & speedometer HUD",
                    seed=404 + idx,
                    enable_neon=enable_neon_dual_judge and idx == 0,
                    sensory_context={"motion": {"taste": round(d_vjepa, 1), "top": "static_ui_or_frozen" if d_vjepa < VJEPA_MOTION_GATE else "driving_motion"}},
                )
                _record_dual(md)
                d_matches.append((GOLD_ELO, md["challenger_score"]))
                d_logs.append(md)
                d_defects.extend(md["challenger_defects"])
        d_elo = solve_elo_from_matches(d_matches)
    else:
        d_elo = 1150.0
        d_defects.append("Missing live sunset_speedway driving burst capture")
    pillars["driving"] = {
        "elo": d_elo,
        "tier": elo_tier_label(d_elo),
        "vjepa_motion_100": round(d_vjepa, 1),
        "matches": d_logs,
        "defects": d_defects[:5],
    }

    # 7. Music / BGM Taste across ALL 3 Worlds
    music_tracks = captures.get("music_tracks") or {}
    music_results: list[dict[str, Any]] = []
    music_defects: list[str] = []
    music_gold_map = {
        "bgm_sanctum": "gold_valheim_ost_trailer.wav",
        "bgm_arena": "gold_hades_ost_trailer.wav",
        "bgm_speedway": "gold_rocket_league_ost_trailer.wav",
        "bgm_zen": "gold_hollow_knight_ost_trailer.wav",
        "bgm_bazaar": "gold_valheim_ost_trailer.wav",
        "bgm_observatory": "gold_hollow_knight_ost_trailer.wav",
    }
    for req_world_bgm in ("bgm_sanctum", "bgm_arena", "bgm_speedway", "bgm_zen"):
        tp = Path(music_tracks[req_world_bgm]) if req_world_bgm in music_tracks else None
        if tp is None or not tp.is_file():
            music_defects.append(f"Missing dedicated world soundtrack: {req_world_bgm}.ogg")
            music_results.append({"domain": req_world_bgm, "elo": 1200.0, "missing": True})
            continue
        gp = _pick_anchor("music", (music_gold_map.get(req_world_bgm, "gold_valheim_ost_trailer.wav"),))
        if gp is not None:
            mr = judge_audio_blind_ab(
                router_url=base,
                domain=f"music:{req_world_bgm}",
                challenger_audio_path=tp,
                gold_audio_path=gp,
                kind="music",
                mode="auto",
                seed=505 + len(music_results),
            )
            music_results.append(mr)
            music_defects.extend(mr["defects"])
    music_elo = round(sum(float(r["elo"]) for r in music_results) / max(1, len(music_results)), 1) if music_results else 1200.0
    mus_sub_avg: dict[str, float] = {}
    for sk in ("melody_progression", "seamless_looping", "dynamic_range", "instrument_realism"):
        vals = [float((r.get("musicality_subscores") or {})[sk]) for r in music_results if isinstance(r.get("musicality_subscores"), dict) and sk in r["musicality_subscores"]]
        if vals:
            mus_sub_avg[sk] = round(sum(vals) / len(vals), 2)
    pillars["music"] = {
        "elo": music_elo,
        "tier": elo_tier_label(music_elo),
        "musicality_subscores_avg": mus_sub_avg,
        "tracks": music_results,
        "defects": music_defects[:6],
    }

    # 8. Sounds / Combat & Driving SFX Taste
    sfx_tracks = captures.get("sfx_tracks") or {}
    sfx_results: list[dict[str, Any]] = []
    sfx_defects: list[str] = []
    sfx_gold_map = {
        "sfx_sword_slash": "gold_combat_sfx_elden_ring.wav",
        "sfx_spell_cast": "gold_combat_sfx_hades.wav",
        "sfx_car_rev": "gold_rocket_league_action_sfx.wav",
        "sfx_level_up": "gold_valheim_action_sfx.wav",
    }
    for sname, gname in sfx_gold_map.items():
        tp = Path(sfx_tracks[sname]) if sname in sfx_tracks else None
        if tp is None or not tp.is_file():
            sfx_defects.append(f"Missing SFX asset: {sname}.ogg")
            sfx_results.append({"domain": sname, "elo": 1200.0, "missing": True})
            continue
        gp = _pick_anchor("sfx", (gname,))
        if gp is not None:
            sr = judge_audio_blind_ab(
                router_url=base,
                domain=f"sfx:{sname}",
                challenger_audio_path=tp,
                gold_audio_path=gp,
                kind="sfx",
                mode="fast",
                seed=606 + len(sfx_results),
            )
            sfx_results.append(sr)
            sfx_defects.extend(sr["defects"])
    sfx_elo = round(sum(float(r["elo"]) for r in sfx_results) / max(1, len(sfx_results)), 1) if sfx_results else 1200.0
    pillars["sfx"] = {
        "elo": sfx_elo,
        "tier": elo_tier_label(sfx_elo),
        "tracks": sfx_results,
        "defects": sfx_defects[:6],
    }

    # 9. Voices (Kokoro-82M + Slot 9 wav2vec2-emotion)
    v_wav = _p("voice_wav")
    g_voice = _pick_anchor("voices", ())
    if v_wav is not None and g_voice is not None:
        vr = judge_audio_blind_ab(
            router_url=base,
            domain="voices",
            challenger_audio_path=v_wav,
            gold_audio_path=g_voice,
            kind="voice",
            mode="fast",
            check_emotion=True,
            seed=707,
        )
        pillars["voices"] = {
            "elo": vr["elo"],
            "tier": vr["tier"],
            "result": vr,
            "defects": vr["defects"],
        }
    else:
        pillars["voices"] = {
            "elo": 1200.0,
            "tier": elo_tier_label(1200.0),
            "defects": ["Missing live voice audition WAV or Gold voice anchor"],
        }

    # 10. HUD / UI Polish (Blind A/B vs Gold HUD)
    hud_img = _p("hud_img")
    g_hud = _pick_anchor("hud", ("gold_hud_genshin.png", "gold_hud_wow_dragonflight.jpg"))
    if hud_img is not None and g_hud is not None:
        mh_b = blind_ab_visual_match(
            router_url=base,
            domain="hud",
            challenger_img_path=hud_img,
            anchor_img_path=bronze_img,
            anchor_elo=BRONZE_ELO,
            criteria="Clean uncluttered AAA game HUD typography, readability, minimal viewport occlusion, zero overlapping panels",
            seed=808,
        )
        mh_g = dual_blind_ab_visual_match(
            router_url=base,
            domain="hud",
            challenger_img_path=hud_img,
            anchor_img_path=g_hud,
            anchor_elo=GOLD_ELO,
            criteria="Clean uncluttered AAA game HUD typography, readability, minimal viewport occlusion, zero overlapping panels",
            seed=809,
            enable_neon=enable_neon_dual_judge,
        )
        _record_dual(mh_g)
        hud_elo = solve_elo_from_matches(
            [(BRONZE_ELO, mh_b["challenger_score"]), (SILVER_ELO, 0.75), (GOLD_ELO, mh_g["challenger_score"])]
        )
        pillars["hud"] = {
            "elo": hud_elo,
            "tier": elo_tier_label(hud_elo),
            "matches": [mh_b, mh_g],
            "defects": mh_g["challenger_defects"][:4],
        }
    else:
        pillars["hud"] = {"elo": 1300.0, "tier": elo_tier_label(1300.0), "defects": ["Missing HUD capture"]}

    # Aggregate & Rank Priorities (Lowest Elo first!)
    elos = {k: float(v["elo"]) for k, v in pillars.items()}
    mean_elo = round(sum(elos.values()) / max(1, len(elos)), 1)
    min_elo = min(elos.values()) if elos else 0.0
    below_aaa = [k for k, e in sorted(elos.items(), key=lambda kv: kv[1]) if e < AAA_ELO_GATE]
    overall_aaa_ready = bool(not below_aaa and mean_vjepa >= VJEPA_MOTION_GATE)

    ranked_priorities = []
    for k, e in sorted(elos.items(), key=lambda kv: kv[1]):
        ranked_priorities.append(
            {
                "pillar": k,
                "elo": e,
                "gap_to_aaa": round(max(0.0, AAA_ELO_GATE - e), 1),
                "tier": pillars[k]["tier"],
                "top_defects": pillars[k].get("defects", [])[:3],
            }
        )

    mc_cnt = int(dual_stats["matches_compared"])
    dual_stats["agreement_pct"] = round((100.0 * dual_stats["agreed_count"]) / mc_cnt, 1) if mc_cnt > 0 else None

    summary = {
        "schema": SCHEMA,
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "aaa_elo_gate": AAA_ELO_GATE,
        "vjepa_motion_gate": VJEPA_MOTION_GATE,
        "mean_elo": mean_elo,
        "min_elo": min_elo,
        "mean_vjepa_motion_100": mean_vjepa,
        "overall_aaa_ready": overall_aaa_ready,
        "below_aaa_pillars": below_aaa,
        "pillar_elos": elos,
        "ranked_priorities": ranked_priorities,
        "pillars": pillars,
        "dual_judge_summary": dual_stats,
    }

    (out_dir / "multiworld_elo_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    try:
        history_path.parent.mkdir(parents=True, exist_ok=True)
        hist_row = {
            "ts_utc": summary["ts_utc"],
            "mean_elo": mean_elo,
            "min_elo": min_elo,
            "mean_vjepa_motion_100": mean_vjepa,
            "overall_aaa_ready": overall_aaa_ready,
            "pillar_elos": elos,
        }
        with history_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(hist_row) + "\n")
    except Exception:
        pass

    return summary


# ---------------------------------------------------------------------------
# Offline Self-Test (Zero Network / Zero GPU Calls)
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}

    # 1. GPU-1 and frozen baseline safety refusals
    refused_ok = True
    for bad in ("cuda:1", "http://127.0.0.1:18307/v1/chat", "/opt/cere/prod-t4/x", "trainbench_baseline.json"):
        try:
            assert_safe_target(bad)
            refused_ok = False
        except ArenaSafetyError:
            pass
    checks["gpu1_and_baseline_refused"] = refused_ok

    # 2. Bradley-Terry Elo solver monotonicity & calibration
    e_weak = solve_elo_from_matches([(1200.0, 1.0), (1500.0, 0.0), (1800.0, 0.0)])
    e_aa = solve_elo_from_matches([(1200.0, 1.0), (1500.0, 1.0), (1800.0, 0.0)])
    e_aaa_slight = solve_elo_from_matches([(1200.0, 1.0), (1500.0, 1.0), (1800.0, 0.25)])
    e_aaa_tie = solve_elo_from_matches([(1200.0, 1.0), (1500.0, 1.0), (1800.0, 0.5)])
    checks["elo_monotonic_and_honest"] = bool(
        e_weak < 1420.0
        and 1520.0 <= e_aa < 1630.0
        and e_aaa_slight >= 1650.0
        and e_aaa_tie >= 1740.0
        and e_weak < e_aa < e_aaa_slight < e_aaa_tie
    )

    # 3. Synthetic 4-frame strip & ffmpeg .mp4 muxing
    with tempfile.TemporaryDirectory(prefix="cw_arena_test_") as td:
        tdir = Path(td)
        frames: list[bytes] = []
        for i in range(4):
            im = Image.new("RGB", (320, 180), (20 + i * 35, 45 + i * 20, 90))
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            frames.append(buf.getvalue())
        strip = make_4frame_strip(frames, tdir / "strip.jpg", tile_w=160, tile_h=90)
        mp4_res = mux_frames_and_audio_to_mp4(frames, tdir / "clip.mp4", fps=2.0, max_w=320)
        checks["strip_and_mp4_mux_ok"] = bool(
            strip.is_file()
            and strip.stat().st_size > 1000
            and mp4_res.get("ok")
            and Path(mp4_res["path"]).stat().st_size > 1000
        )

        # 4. Offline Dual-Judge Disagreement & DPO/SFT/9-Slot Harvest test
        r_p = tdir / "receipts.jsonl"
        d_p = tdir / "dpo.jsonl"
        s_p = tdir / "sft.jsonl"
        l_p = tdir / "labels.jsonl"
        h_res = harvest_visual_taste_learning(
            domain="avatar_faces",
            criteria="face smoothness",
            challenger_img=strip,
            anchor_img=strip,
            local_res={"ok": True, "winner": "TIE", "margin": "tie", "challenger_score": 0.5, "challenger_defects": [], "reason": "ok"},
            neon_res={"ok": True, "winner": "B", "margin": "clear", "challenger_score": 0.0, "challenger_defects": ["cheek self-shadow"], "reason": "shadow"},
            receipts_path=r_p,
            dpo_path=d_p,
            sft_path=s_p,
            labels_path=l_p,
        )
        checks["dual_judge_harvest_ok"] = bool(
            not h_res["agreed"]
            and h_res["false_aaa"]
            and h_res["harvested"]
            and all(p.is_file() and p.stat().st_size > 20 for p in (r_p, d_p, s_p, l_p))
        )

    wrong = sum(1 for v in checks.values() if not v)
    return {
        "schema": f"{SCHEMA}.selftest",
        "self_test_pass": wrong == 0,
        "WrongAcc": wrong,
        "checks": checks,
        "elo_calibration_samples": {
            "weak": e_weak,
            "aa_loss_to_gold": e_aa,
            "aaa_slight_loss_to_gold": e_aaa_slight,
            "aaa_tie_gold": e_aaa_tie,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Multi-World Video + Audio Blind A/B Elo Arena")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
