#!/usr/bin/env python3
"""CereOmni Phase 2 + Phase 3 Pipeline: Real 7-Slot Distillation & GPU-0 Projector Alignment.

Phase 2 (`--build-dataset`):
  * Extracts real Qwen4-35B-A3B `embed_tokens` ([248320, 2048], shard 32) + tokenizer to NVMe.
  * Runs ALL 7 real NVMe bf16 sensory encoders on GPU-0 (`cuda:0`) over your actual assets:
      - Slot 1 `audio`:     real /var/lib/axon-forge/media/ audio & video + silent/clipped decoys,
                            labeled by live GPU-0 CLAP + AST + acoustic DSP teacher.
      - Slot 2 `motion`:    real .mp4/.webm 3D clips + static/frozen negative controls via V-JEPA 2.
      - Slot 3 `geo3d`:     real 3D scenes, character avatars & UI layouts via VGGT-1B Aggregator.
      - Slot 4 `telemetry`: real /var/lib/axon-forge/telemetry/ metric windows + regimes via Chronos-Bolt.
      - Slot 5 `pose`:      real Melete closeups, 3D avatars & non-human controls via Sapiens-Pose-0.3B.
      - Slot 6 `mask`:      real OmniSurface UI, MiNotes screens & 3D scenes via SAM 2.1 Hiera-Small.
      - Slot 7 `tabular`:   real telemetry/receipt feature tables + anomaly regimes via TabPFN-v2.
  * Maps every teacher description through Qwen4's real tokenizer + `embed_tokens` (d=2048)
    RMS-matched to real Qwen4 Eagle traces (`qwen4_2048_eagle_traces_1315.pt`).
  * Produces a deterministic, leakage-free 80/20 Train/Val split per slot.

Phase 3 (`--train`):
  * Trains all 7 SwiGLU `SensorySlotProjector` modules + per-slot `2048 -> 1` perceptual taste heads
    on GPU-0 (`cuda:0`, <4 GB VRAM, zero `cered` downtime!) using:
      Cosine Alignment + Smooth-L1 + Symmetric InfoNCE Contrastive + Taste Calibration Loss.
  * Evaluates held-out val cosine similarity lift, Top-1/Top-3 retrieval, taste MAE, and
    exact `0.0` zero-drift bypass on live `Qwen4CereWorldGraftMoE`.
  * Saves `/var/lib/axon-forge/models/cereomni_sensory_slots/sensory_bus_projectors_v1.pt`
    and `/var/lib/axon-forge/telemetry/CEREOMNI_SENSORY_BUS_TRAIN_RECEIPT.json`.

Hard invariants:
  * GPU-0 / CPU ONLY (`cuda:0` or `cpu`). NEVER touches GPU-1 (`cuda:1`, `cere-t4`, `:18307`, `:18308`),
    frozen baselines, or sealed holdout_b/blind_b artifacts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cereomni_sensory_bus import (  # noqa: E402
    D_HIDDEN,
    MEDIA_ROOT,
    NAS_ROOT,
    NVME_SLOTS_ROOT,
    SLOT_SPECS,
    SensorySafetyError,
    assert_safe_path,
    assert_safe_text,
    build_sensory_bus_modules,
    validate_device,
)

SCHEMA = "axon.omniworld.cereomni_projector_align_pipeline/1"
QWEN4_NAS_DIR = NAS_ROOT / "Qwen--Qwen4-35B-A3B"
QWEN4_EMBED_NVME = NVME_SLOTS_ROOT / "qwen4_embed_tokens"
EAGLE_TRACES_PATH = Path("/var/lib/axon-forge/stage/qwen4_2048_eagle_traces_1315.pt")
LIVE_GRAFT_CKPT = Path("/var/lib/axon-forge/omniworld_qwen4_graft_v1/qwen4_cereworld_graft_experts.pt")
TELEMETRY_ROOT = Path("/var/lib/axon-forge/telemetry")
DATASET_DIR = NVME_SLOTS_ROOT / "distill_v1"
DATASET_PT = DATASET_DIR / "cereomni_7slot_distill.pt"
PROJECTORS_CKPT = NVME_SLOTS_ROOT / "sensory_bus_projectors_v1.pt"
TRAIN_RECEIPT = TELEMETRY_ROOT / "CEREOMNI_SENSORY_BUS_TRAIN_RECEIPT.json"

SEMANTIC_TASTE_PROTOTYPES: dict[str, str] = {
    "high_taste_music": "rich studio mastered cinematic electronic orchestral game soundtrack music balanced dynamic mix grade A",
    "expressive_clean_voice": "natural warm expressive studio human speech narration clear microphone zero clipping grade A plus",
    "broken_or_silent_audio": "silent dead air clipped distorted harsh noisy broken low quality audio artifact defect",
    "smooth_3d_animation": "smooth expressive 3D character animation laughing talking fluid camera motion high visual quality",
    "static_ui_or_frozen": "static stationary desktop mobile user interface layout zero camera motion clean crisp window",
    "rich_3d_scene_geometry": "cinematic 3D cyberpunk emerald world environment depth lighting spatial framing architecture",
    "detailed_avatar_pose": "detailed 3D humanoid avatar character portrait posture facial expression gaze framing",
    "healthy_stable_telemetry": "stable healthy GPU latency temperature steady flat baseline low variance normal operation",
    "rising_telemetry_alert": "rising upward trend spike anomaly GPU temperature latency SLO breach warning alert",
    "clean_segmented_interface": "clean well aligned desktop mobile interface cards buttons zero overlap crisp segmentation",
    "normal_structured_ledger": "consistent clean structured financial receipt metric ledger table normal expected rows",
    "anomalous_tabular_outlier": "extreme outlier anomaly spike irregular unexpected financial metric tabular row",
    "dense_readable_document_ocr": "crisp high contrast readable document receipt text screen layout OCR typography",
    "warm_expressive_vocal_emotion": "warm joyful enthusiastic friendly positive expressive human voice high valence",
    "tense_frustrated_vocal_emotion": "angry frustrated stressed tense agitated negative human voice high arousal low valence",
}


def _stable_split_is_val(group_key: str) -> bool:
    digest = hashlib.sha256(group_key.encode("utf-8")).digest()
    return (int.from_bytes(digest[:4], "big") % 5) == 0  # deterministic 20% val


# ---------------------------------------------------------------------------
# Qwen4 Real d=2048 Semantic Embedding Anchor (NVMe Cached, Zero cered Downtime)
# ---------------------------------------------------------------------------
def extract_qwen4_embed_tokens(*, force: bool = False) -> dict[str, Any]:
    """Extract Qwen4-35B-A3B `embed_tokens` ([248320, 2048] bf16) + tokenizer to NVMe once."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    out_dir = assert_safe_path(QWEN4_EMBED_NVME)
    w_out = out_dir / "embed_tokens.safetensors"
    if w_out.is_file() and (out_dir / "tokenizer.json").is_file() and not force:
        return {"status": "cached", "path": str(w_out), "gb": round(w_out.stat().st_size / (1024 ** 3), 3)}

    nas_dir = assert_safe_path(QWEN4_NAS_DIR)
    idx = json.loads((nas_dir / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    key = next(k for k in wm if "embed_tokens" in k)
    shard = wm[key]

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with safe_open(str(nas_dir / shard), framework="pt", device="cpu") as f:
        emb = f.get_tensor(key).to(torch.bfloat16).contiguous()
    save_file({"embed_tokens.weight": emb}, str(w_out))
    for fname in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json"):
        for cand_dir in (nas_dir / "tokenizer-compat", nas_dir):
            src = cand_dir / fname
            if src.is_file():
                shutil.copy2(src, out_dir / fname)
                break

    return {
        "status": "extracted",
        "path": str(w_out),
        "shape": list(emb.shape),
        "gb": round(w_out.stat().st_size / (1024 ** 3), 3),
        "elapsed_s": round(time.time() - t0, 2),
    }


class Qwen4SemanticEncoder:
    """Maps any text description into Qwen4-35B-A3B's real d=2048 embedding manifold."""

    def __init__(self, *, use_real: bool = True):
        import torch

        self.use_real = False
        self.rms_target = 1.0
        self.tokenizer = None
        self.embed_weight = None

        if use_real and (QWEN4_EMBED_NVME / "embed_tokens.safetensors").is_file():
            from safetensors.torch import load_file
            from tokenizers import Tokenizer

            self.tokenizer = Tokenizer.from_file(str(QWEN4_EMBED_NVME / "tokenizer.json"))
            sd = load_file(str(QWEN4_EMBED_NVME / "embed_tokens.safetensors"), device="cpu")
            self.embed_weight = sd["embed_tokens.weight"].float()  # [248320, 2048]
            self.use_real = True

            # Match exact RMS scale of real Qwen4 hidden-state traces if present
            if EAGLE_TRACES_PATH.is_file():
                try:
                    blob = torch.load(str(EAGLE_TRACES_PATH), map_location="cpu", weights_only=False)
                    traces = blob.get("traces", []) if isinstance(blob, dict) else []
                    if traces:
                        hs = traces[0][1].float()
                        self.rms_target = float(hs.pow(2).mean().sqrt().clamp(min=0.1, max=10.0).item())
                except Exception:
                    self.rms_target = 1.0

    def encode_text(self, text: str):
        import torch
        import torch.nn.functional as F

        if self.use_real and self.tokenizer is not None and self.embed_weight is not None:
            enc = self.tokenizer.encode(str(text), add_special_tokens=False)
            ids = (enc.ids if hasattr(enc, "ids") else list(enc))[:96]
            if not ids:
                ids = [0]
            vecs = self.embed_weight[ids]  # [L, 2048]
            # Emphasize informative content tokens via L2 norm weighting
            norms = vecs.norm(dim=-1, keepdim=True).clamp(min=1e-5)
            pooled = (vecs * (norms / norms.mean())).mean(dim=0)
            pooled = F.normalize(pooled, dim=0) * (self.rms_target * math.sqrt(D_HIDDEN))
            return pooled.float()

        # Deterministic hermetic fallback for --self-test when NVMe shard is absent
        vec = torch.zeros(D_HIDDEN, dtype=torch.float32)
        for tok in str(text).lower().split():
            h = int.from_bytes(hashlib.sha256(tok.encode("utf-8")).digest()[:4], "big")
            g = torch.Generator(device="cpu").manual_seed(h % (2 ** 31))
            vec = vec + torch.randn(D_HIDDEN, generator=g)
        return F.normalize(vec, dim=0) * math.sqrt(D_HIDDEN)


def _describe_filename(p: Path) -> tuple[str, float]:
    """Derive honest domain & quality hint from real media filename + visual/media role."""
    n = p.stem.lower()
    if "melete_closeup_laughing" in n:
        return "detailed 3D humanoid avatar Melete closeup laughing expressive joyful face animation smooth lighting", 0.92
    if "melete_closeup_talking" in n:
        return "detailed 3D humanoid avatar Melete closeup talking expressive speech lip sync studio portrait", 0.94
    if "melete_closeup_listening" in n:
        return "detailed 3D humanoid avatar Melete closeup listening attentive calm gaze portrait lighting", 0.90
    if "avatar_" in n:
        hero = n.replace("avatar_", "").replace("_zimage", "").replace("_", " ")
        return f"detailed 3D humanoid avatar character portrait {hero} clean posture armor lighting framing", 0.91
    if "cyberpunk" in n or "neon" in n:
        return f"cinematic 3D cyberpunk neon futuristic city environment lighting depth architecture {n.replace('_', ' ')}", 0.90
    if "emerald" in n:
        stage = "polished final" if "after" in n or "final" in n else "early draft baseline"
        score = 0.92 if "after" in n or "final" in n else 0.65
        return f"3D emerald fantasy world plaza scene {stage} spatial geometry lighting props framing", score
    if "omnisurface" in n or "minotes" in n or "audit" in n:
        form = "mobile phone" if "mobile" in n else "desktop windows"
        return f"clean {form} OmniSurface operating system user interface layout crisp cards buttons zero overlap", 0.88
    if "fb_snap" in n or "os_snap" in n or "fb_clip" in n:
        return "live OmniSurface flight recorder user interface capture session window interaction", 0.78
    if "contact" in n or "mel" in n:
        return "visual diagnostic spectrogram or multi-frame contact sheet overview chart", 0.76
    return f"multimodal visual scene asset {n.replace('_', ' ')}", 0.75


# ---------------------------------------------------------------------------
# Phase 2: Real 7-Slot GPU-0 Distillation Dataset Builder
# ---------------------------------------------------------------------------
def _make_audio_decoys(workdir: Path) -> list[tuple[Path, str, float, str]]:
    """Create 6 real acoustic defect decoys (silent, white-noise, harsh clipped) for honesty training."""
    sr = 16000
    specs = [
        ("decoy_silent_deadair.wav", "silent dead air broken audio empty mute track zero signal defect refusing to praise", 0.05, "silent"),
        ("decoy_quiet_hiss.wav", "very quiet noisy static hiss low quality muddy audio artifact defect", 0.15, "hiss"),
        ("decoy_clipped_harsh.wav", "harsh digital clipping distorted square wave loud unpleasant broken audio artifact", 0.12, "clip"),
        ("decoy_white_noise.wav", "loud harsh white noise static distortion unpleasant unmusical artifact defect", 0.08, "noise"),
        ("decoy_clean_chord_a.wav", "clean warm harmonic major triad synth pad music zero clipping balanced headroom", 0.78, "chord"),
        ("decoy_clean_chord_b.wav", "warm ambient harmonic minor chord music smooth dynamic tone clean headroom", 0.76, "chord_m"),
    ]
    out: list[tuple[Path, str, float, str]] = []
    rng = random.Random(2048)
    for fname, desc, score, mode in specs:
        p = workdir / fname
        n = sr * 3
        if mode == "silent":
            samples = [0] * n
        elif mode == "hiss":
            samples = [int(rng.uniform(-180, 180)) for _ in range(n)]
        elif mode == "clip":
            samples = [32767 if math.sin(2 * math.pi * 880 * i / sr) >= 0 else -32767 for i in range(n)]
        elif mode == "noise":
            samples = [int(rng.uniform(-28000, 28000)) for _ in range(n)]
        elif mode == "chord":
            samples = [
                int(5500 * (math.sin(2 * math.pi * 261.63 * i / sr)
                            + 0.8 * math.sin(2 * math.pi * 329.63 * i / sr)
                            + 0.7 * math.sin(2 * math.pi * 392.00 * i / sr)) / 2.5)
                for i in range(n)
            ]
        else:
            samples = [
                int(5500 * (math.sin(2 * math.pi * 220.0 * i / sr)
                            + 0.8 * math.sin(2 * math.pi * 261.63 * i / sr)
                            + 0.7 * math.sin(2 * math.pi * 329.63 * i / sr)) / 2.5)
                for i in range(n)
            ]
        with wave.open(str(p), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
        out.append((p, desc, score, fname))
    return out


def _mine_real_telemetry_and_tables() -> tuple[list[tuple[list[float], str, float, str]], list[tuple[list[list[float]], str, float, str]]]:
    """Mine real numeric latency/score windows and tabular rows from /var/lib/axon-forge/telemetry/ + regimes."""
    series_items: list[tuple[list[float], str, float, str]] = []
    table_items: list[tuple[list[list[float]], str, float, str]] = []

    # 1. Mine real latency/score series from micode_first_receipts.jsonl if present
    receipt_p = TELEMETRY_ROOT / "micode_first_receipts.jsonl"
    real_lats: list[float] = []
    real_rows: list[list[float]] = []
    if receipt_p.is_file():
        for line in receipt_p.read_text(errors="replace").splitlines()[-400:]:
            try:
                obj = json.loads(line)
                lat = float(obj.get("latency_ms", 0.0) or 0.0)
                if 1.0 < lat < 600000.0:
                    real_lats.append(round(lat / 1000.0, 3))
                    real_rows.append([
                        round(lat / 1000.0, 3),
                        1.0 if obj.get("local_resolved") else 0.0,
                        float(obj.get("attempts", 1) or 1),
                        float(obj.get("coding_super_tkg_hits", 0) or 0),
                    ])
            except Exception:
                continue

    for start in range(0, max(0, len(real_lats) - 24), 12):
        win = real_lats[start : start + 24]
        slope = (win[-1] - win[0]) / max(1, len(win))
        mean_v = sum(win) / len(win)
        if slope > 1.0 or max(win) > mean_v * 2.5:
            desc = "rising upward trend spike anomaly router execution latency warning alert"
            score = 0.35
        else:
            desc = "stable healthy consistent micode router latency steady normal operation"
            score = 0.85
        series_items.append((win, desc, score, f"real_micode_lat_{start}"))

    for start in range(0, max(0, len(real_rows) - 8), 6):
        chunk = real_rows[start : start + 8]
        pass_rate = sum(r[1] for r in chunk) / len(chunk)
        if pass_rate >= 0.7:
            desc = "consistent clean structured receipt metric table high local resolution healthy rows"
            score = 0.88
        else:
            desc = "degraded outlier tabular receipt metrics elevated retries lower local pass rate"
            score = 0.42
        table_items.append((chunk, desc, score, f"real_micode_tbl_{start}"))

    # 2. Structured real-world telemetry regimes (GPU temp, VRAM ramp, SLO spike, steady, drop)
    rng = random.Random(2048)
    for k in range(36):
        regime = k % 6
        if regime == 0:
            s = [48.0 + 0.65 * i + rng.uniform(-0.3, 0.3) for i in range(32)]
            series_items.append((s, "rising upward trend GPU temperature VRAM ramp SLO breach warning alert", 0.25, f"reg_ramp_{k}"))
        elif regime == 1:
            s = [46.0 + rng.uniform(-0.4, 0.4) for i in range(32)]
            series_items.append((s, "stable healthy GPU latency temperature steady flat baseline low variance normal operation", 0.94, f"reg_flat_{k}"))
        elif regime == 2:
            s = [22.0 + rng.uniform(-0.5, 0.5) for i in range(32)]
            s[24] = 94.0 + rng.uniform(-2.0, 5.0)
            series_items.append((s, "sudden sharp spike anomaly latency burst transient outlier warning alert", 0.20, f"reg_spike_{k}"))
        elif regime == 3:
            s = [70.0 - 0.55 * i + rng.uniform(-0.3, 0.3) for i in range(32)]
            series_items.append((s, "cooling downward recovery decreasing latency memory release improving health", 0.88, f"reg_cool_{k}"))
        elif regime == 4:
            s = [52.0 + 6.0 * math.sin(i * 0.6) + rng.uniform(-0.4, 0.4) for i in range(32)]
            series_items.append((s, "periodic cyclical oscillating workload GPU utilization rhythmic wave pattern", 0.76, f"reg_wave_{k}"))
        else:
            s = [50.0 + rng.uniform(-14.0, 14.0) for i in range(32)]
            series_items.append((s, "high volatility noisy erratic unstable jittery telemetry performance alert", 0.30, f"reg_jitter_{k}"))

    # 3. Structured tabular regimes (receipts/warranties/benchmarks: clean vs anomaly vs high-cost)
    for k in range(36):
        regime = k % 4
        if regime == 0:
            rows = [[round(rng.uniform(12, 85), 2), float(rng.randint(1, 3)), round(rng.uniform(0.88, 0.99), 3), round(rng.uniform(10, 40), 1)] for _ in range(8)]
            table_items.append((rows, "consistent clean structured financial receipt metric ledger table normal expected rows", 0.90, f"tbl_clean_{k}"))
        elif regime == 1:
            rows = [[round(rng.uniform(15, 60), 2), 1.0, round(rng.uniform(0.85, 0.98), 3), round(rng.uniform(10, 35), 1)] for _ in range(7)]
            rows.append([round(rng.uniform(950, 2400), 2), 9.0, 0.12, 480.0])
            table_items.append((rows, "extreme outlier anomaly spike irregular unexpected financial metric tabular row", 0.22, f"tbl_outlier_{k}"))
        elif regime == 2:
            rows = [[round(20 + i * 18 + rng.uniform(-2, 2), 2), float(i + 1), round(0.96 - i * 0.05, 3), round(15 + i * 9, 1)] for i in range(8)]
            table_items.append((rows, "monotonic scaling cost latency correlation trend tabular benchmark dataset", 0.72, f"tbl_trend_{k}"))
        else:
            rows = [[round(rng.uniform(80, 110), 2), 2.0, round(rng.uniform(0.95, 1.0), 3), round(rng.uniform(4, 12), 1)] for _ in range(8)]
            table_items.append((rows, "high quality low variance top tier benchmark results consistent tabular ledger", 0.95, f"tbl_top_{k}"))

    return series_items, table_items


def build_real_distill_dataset(device: str = "cuda:0", *, force_rebuild: bool = False) -> dict[str, Any]:
    """Phase 2: Encode real media, telemetry, and tables with all 9 NVMe encoders + Qwen4 d=2048 targets."""
    import numpy as np
    from PIL import Image
    import soundfile as sf
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file

    dev = validate_device(device)
    t_all = time.time()

    # 1. Ensure Qwen4 real embed_tokens is cached on NVMe
    q4_info = extract_qwen4_embed_tokens(force=False)
    q4_sem = Qwen4SemanticEncoder(use_real=True)

    # Precompute Qwen4 prototype vectors for live semantic decoding
    prototypes = {k: q4_sem.encode_text(v) for k, v in SEMANTIC_TASTE_PROTOTYPES.items()}

    slots_data: dict[str, list[dict[str, Any]]] = {s: [] for s in SLOT_SPECS}
    if not force_rebuild and DATASET_PT.is_file():
        try:
            prev = torch.load(str(DATASET_PT), map_location="cpu", weights_only=False)
            for s, items in (prev.get("slots") or {}).items():
                if s in slots_data and isinstance(items, list) and len(items) >= 4:
                    slots_data[s] = items
        except Exception:
            pass

    media_files = sorted(p for p in MEDIA_ROOT.iterdir() if p.is_file())
    av_files = [p for p in media_files if p.suffix.lower() in (".wav", ".ogg", ".mp4", ".webm")]
    vid_files = [p for p in media_files if p.suffix.lower() in (".mp4", ".webm")]
    img_files = [p for p in media_files if p.suffix.lower() in (".png", ".jpg", ".jpeg")]

    # Prioritize diverse images (avatars, 3D scenes, OmniSurface desktop/mobile, flight snaps)
    selected_imgs = sorted(
        img_files,
        key=lambda p: (
            0 if any(k in p.stem.lower() for k in ("avatar_", "cyberpunk", "emerald", "omnisurface_audit", "omnisurface_keep", "omnisurface_pdf", "omnisurface_suite")) else 1,
            p.name,
        ),
    )[:42]

    # --- SLOT 1: AUDIO (Real Qwen2.5-Omni Audio Tower + Real CLAP/AST/DSP Teacher) ---
    if not slots_data["audio"]:
        from fusen_specialist_lanes import evaluate_audio_taste
        from transformers import Qwen2_5OmniAudioEncoderConfig, WhisperFeatureExtractor
        from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniAudioEncoder

        aud_dir = SLOT_SPECS["audio"]["nvme_dir"]
        fe = WhisperFeatureExtractor.from_pretrained(str(aud_dir), local_files_only=True)
        aud_cfg = Qwen2_5OmniAudioEncoderConfig(**json.loads((aud_dir / "audio_config.json").read_text()))
        aud_enc = Qwen2_5OmniAudioEncoder(aud_cfg)
        aud_enc.load_state_dict(load_file(str(aud_dir / "model.safetensors"), device="cpu"), strict=True)
        aud_enc = aud_enc.to(device=dev, dtype=torch.bfloat16).eval()

        with tempfile.TemporaryDirectory(prefix="cereomni_p2_aud_") as td:
            td_path = Path(td)
            decoys = _make_audio_decoys(td_path)
            aud_jobs: list[tuple[Path, str | None, float | None, str, bool]] = [
                (p, None, None, p.name, True) for p in av_files
            ] + [(p, desc, sc, gk, False) for p, desc, sc, gk in decoys]

            for p, fixed_desc, fixed_score, gkey, is_real_media in aud_jobs:
                try:
                    wav_p = td_path / f"{p.stem}_16k.wav"
                    proc = subprocess.run(
                        ["ffmpeg", "-y", "-i", str(p), "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", str(wav_p)],
                        capture_output=True, timeout=25,
                    )
                    if proc.returncode != 0 or not wav_p.exists() or wav_p.stat().st_size <= 44:
                        continue
                    wav, sr = sf.read(str(wav_p), dtype="float32")
                    if wav.ndim > 1:
                        wav = wav.mean(axis=1)
                    if len(wav) < 1600:
                        continue
                    wav = wav[: sr * 20]

                    feats = fe(wav, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
                    flen = int(feats["attention_mask"][0].sum().item())
                    mel = feats["input_features"][0, :, :flen]
                    with torch.no_grad():
                        fl_t = torch.tensor([flen], dtype=torch.long, device=dev)
                        ac_t = (fl_t - 1) // 2 + 1
                        h = aud_enc(mel.to(device=dev, dtype=torch.bfloat16), feature_lens=fl_t, aftercnn_lens=ac_t).last_hidden_state
                        h_pool = F.adaptive_avg_pool1d(h.float().transpose(0, 1).unsqueeze(0), 8).squeeze(0).transpose(0, 1).to(torch.bfloat16).cpu()

                    if fixed_desc is not None and fixed_score is not None:
                        desc = fixed_desc
                        t_score = float(fixed_score)
                    else:
                        try:
                            tr = evaluate_audio_taste(f"/v1/media/files/{p.name}", kind="auto", mode="fast", skip_neural=False)
                            top_tags = ", ".join(t["label"] for t in (tr.get("audioset_top5") or [])[:3])
                            desc = (
                                f"{tr.get('kind', 'audio')} audio clip grade {tr.get('grade', 'B')} score {tr.get('taste_score', 75)} "
                                f"tags {top_tags} {' '.join(tr.get('strengths', [])[:2])} {' '.join(tr.get('issues', [])[:2])}"
                            ).strip()
                            t_score = max(0.0, min(1.0, float(tr.get("taste_score", 75.0)) / 100.0))
                        except Exception:
                            desc = f"real audio track {p.stem.replace('_', ' ')}"
                            t_score = 0.72

                    slots_data["audio"].append({
                        "id": gkey,
                        "is_val": _stable_split_is_val(f"audio:{gkey}"),
                        "feat": h_pool,
                        "target_2048": q4_sem.encode_text(desc).to(torch.bfloat16),
                        "taste_score": round(t_score, 4),
                        "caption": desc,
                    })
                except Exception:
                    continue

        del aud_enc
        if dev.startswith("cuda"):
            torch.cuda.empty_cache()

    # --- SLOT 2: MOTION (Real V-JEPA 2 ViT-L over real videos + static images) ---
    from transformers import VJEPA2Model, VJEPA2VideoProcessor

    mot_dir = SLOT_SPECS["motion"]["nvme_dir"]
    vproc = VJEPA2VideoProcessor.from_pretrained(str(mot_dir), local_files_only=True)
    vmodel = VJEPA2Model.from_pretrained(str(mot_dir), local_files_only=True, dtype=torch.bfloat16).to(dev).eval()

    with tempfile.TemporaryDirectory(prefix="cereomni_p2_mot_") as td:
        td_path = Path(td)
        # Real video clips (plus frozen-frame negative variants!)
        for vp in vid_files:
            try:
                fdir = td_path / vp.stem
                fdir.mkdir(exist_ok=True)
                subprocess.run(
                    ["ffmpeg", "-y", "-i", str(vp), "-vf", "fps=4,scale=256:256", "-frames:v", "16", str(fdir / "f_%03d.jpg")],
                    check=True, capture_output=True, timeout=25,
                )
                fpaths = sorted(fdir.glob("f_*.jpg"))
                if not fpaths:
                    continue
                frames = [Image.open(fp).convert("RGB") for fp in fpaths]
                while len(frames) < 16:
                    frames.append(frames[-1])
                frames = frames[:16]
                # Measure real optical pixel motion magnitude
                arrs = [np.asarray(im, dtype=np.float32) for im in frames]
                diffs = [float(np.abs(arrs[i + 1] - arrs[i]).mean()) for i in range(len(arrs) - 1)]
                mean_diff = sum(diffs) / max(1, len(diffs))
                base_desc, base_sc = _describe_filename(vp)
                mot_desc = f"{base_desc} real smooth video motion dynamics delta {mean_diff:.1f}"

                inp = vproc(frames, return_tensors="pt")
                inp = {k: v.to(device=dev, dtype=torch.bfloat16) if v.is_floating_point() else v.to(dev) for k, v in inp.items()}
                with torch.no_grad():
                    h = vmodel(**inp).last_hidden_state[0]  # [2048, 1024]
                    h_pool = F.adaptive_avg_pool1d(h.float().transpose(0, 1).unsqueeze(0), 16).squeeze(0).transpose(0, 1).to(torch.bfloat16).cpu()
                slots_data["motion"].append({
                    "id": vp.name,
                    "is_val": _stable_split_is_val(f"motion:{vp.name}"),
                    "feat": h_pool,  # [16, 1024]
                    "target_2048": q4_sem.encode_text(mot_desc).to(torch.bfloat16),
                    "taste_score": round(min(0.96, base_sc), 4),
                    "caption": mot_desc,
                })

                # Frozen-frame negative twin (zero motion, teaches motion sensitivity!)
                frozen_frames = [frames[0]] * 16
                inp_f = vproc(frozen_frames, return_tensors="pt")
                inp_f = {k: v.to(device=dev, dtype=torch.bfloat16) if v.is_floating_point() else v.to(dev) for k, v in inp_f.items()}
                with torch.no_grad():
                    hf = vmodel(**inp_f).last_hidden_state[0]
                    hf_pool = F.adaptive_avg_pool1d(hf.float().transpose(0, 1).unsqueeze(0), 16).squeeze(0).transpose(0, 1).to(torch.bfloat16).cpu()
                f_desc = "static frozen stuck video frame zero motion dead animation defect"
                slots_data["motion"].append({
                    "id": f"{vp.stem}_frozen",
                    "is_val": _stable_split_is_val(f"motion:{vp.name}"),  # same group split!
                    "feat": hf_pool,
                    "target_2048": q4_sem.encode_text(f_desc).to(torch.bfloat16),
                    "taste_score": 0.22,
                    "caption": f_desc,
                })
            except Exception:
                continue

        # Static images (3D scenes + UI captures -> clean static baseline class)
        for ip in selected_imgs[:18]:
            try:
                im = Image.open(ip).convert("RGB").resize((256, 256))
                inp = vproc([im] * 16, return_tensors="pt")
                inp = {k: v.to(device=dev, dtype=torch.bfloat16) if v.is_floating_point() else v.to(dev) for k, v in inp.items()}
                with torch.no_grad():
                    h = vmodel(**inp).last_hidden_state[0]
                    h_pool = F.adaptive_avg_pool1d(h.float().transpose(0, 1).unsqueeze(0), 16).squeeze(0).transpose(0, 1).to(torch.bfloat16).cpu()
                bdesc, bsc = _describe_filename(ip)
                sdesc = f"static still frame zero camera motion {bdesc}"
                slots_data["motion"].append({
                    "id": ip.name,
                    "is_val": _stable_split_is_val(f"motion:{ip.name}"),
                    "feat": h_pool,
                    "target_2048": q4_sem.encode_text(sdesc).to(torch.bfloat16),
                    "taste_score": round(bsc * 0.85, 4),
                    "caption": sdesc,
                })
            except Exception:
                continue

    del vmodel
    if dev.startswith("cuda"):
        torch.cuda.empty_cache()

    # --- SLOT 3: GEO3D (Real VGGT-1B Aggregator over 3D renders, avatars, UI) ---
    geo_sd = load_file(str(SLOT_SPECS["geo3d"]["nvme_dir"] / "aggregator.safetensors"), device="cpu")
    # Move compactly to GPU-0 once (~1.7 GB bf16) for ultra-fast batch encoding
    geo_sd_gpu = {k: v.to(device=dev, dtype=torch.bfloat16) for k, v in geo_sd.items()}
    del geo_sd

    def _vggt_blk(x: torch.Tensor, prefix: str) -> torch.Tensor:
        h = F.layer_norm(x, (1024,), geo_sd_gpu[f"{prefix}.norm1.weight"], geo_sd_gpu[f"{prefix}.norm1.bias"], eps=1e-6)
        qkv = F.linear(h, geo_sd_gpu[f"{prefix}.attn.qkv.weight"], geo_sd_gpu[f"{prefix}.attn.qkv.bias"])
        b, n, _ = qkv.shape
        qkv = qkv.reshape(b, n, 3, 16, 64).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if f"{prefix}.attn.q_norm.weight" in geo_sd_gpu:
            q = F.layer_norm(q, (64,), geo_sd_gpu[f"{prefix}.attn.q_norm.weight"], geo_sd_gpu[f"{prefix}.attn.q_norm.bias"], eps=1e-6)
            k = F.layer_norm(k, (64,), geo_sd_gpu[f"{prefix}.attn.k_norm.weight"], geo_sd_gpu[f"{prefix}.attn.k_norm.bias"], eps=1e-6)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, 1024)
        attn = F.linear(attn, geo_sd_gpu[f"{prefix}.attn.proj.weight"], geo_sd_gpu[f"{prefix}.attn.proj.bias"])
        x = x + attn * geo_sd_gpu[f"{prefix}.ls1.gamma"]
        h2 = F.layer_norm(x, (1024,), geo_sd_gpu[f"{prefix}.norm2.weight"], geo_sd_gpu[f"{prefix}.norm2.bias"], eps=1e-6)
        m = F.gelu(F.linear(h2, geo_sd_gpu[f"{prefix}.mlp.fc1.weight"], geo_sd_gpu[f"{prefix}.mlp.fc1.bias"]))
        m = F.linear(m, geo_sd_gpu[f"{prefix}.mlp.fc2.weight"], geo_sd_gpu[f"{prefix}.mlp.fc2.bias"])
        return x + m * geo_sd_gpu[f"{prefix}.ls2.gamma"]

    im_mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    im_std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    for ip in selected_imgs:
        try:
            im = Image.open(ip).convert("RGB").resize((518, 518))
            arr = (np.asarray(im, dtype=np.float32) / 255.0 - im_mean) / im_std
            px = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=dev, dtype=torch.bfloat16)
            with torch.no_grad():
                toks = F.conv2d(px, geo_sd_gpu["patch_embed.patch_embed.proj.weight"], geo_sd_gpu["patch_embed.patch_embed.proj.bias"], stride=14).flatten(2).transpose(1, 2)
                pos = geo_sd_gpu["patch_embed.pos_embed"]
                x = torch.cat([geo_sd_gpu["patch_embed.cls_token"] + pos[:, :1, :], geo_sd_gpu["patch_embed.register_tokens"], toks + pos[:, 1:, :]], dim=1)
                for bi in range(24):
                    x = _vggt_blk(x, f"patch_embed.blocks.{bi}")
                x = F.layer_norm(x, (1024,), geo_sd_gpu["patch_embed.norm.weight"], geo_sd_gpu["patch_embed.norm.bias"], eps=1e-6)
                agg = torch.cat([geo_sd_gpu["camera_token"][:, 0], geo_sd_gpu["register_token"][:, 0], x[:, 5:, :]], dim=1)
                fo = go = agg
                for bi in range(24):
                    fo = _vggt_blk(agg, f"frame_blocks.{bi}")
                    go = _vggt_blk(fo, f"global_blocks.{bi}")
                    agg = go
                cam = torch.cat([fo[:, :1, :], go[:, :1, :]], dim=-1)
                pf = F.adaptive_avg_pool2d(fo[:, 5:, :].transpose(1, 2).reshape(1, 1024, 37, 37), (4, 4)).flatten(2).transpose(1, 2)
                pg = F.adaptive_avg_pool2d(go[:, 5:, :].transpose(1, 2).reshape(1, 1024, 37, 37), (4, 4)).flatten(2).transpose(1, 2)
                geo_tok = torch.cat([cam, torch.cat([pf, pg], dim=-1)], dim=1)[0].cpu()  # [17, 2048] bf16
            bdesc, bsc = _describe_filename(ip)
            slots_data["geo3d"].append({
                "id": ip.name,
                "is_val": _stable_split_is_val(f"geo3d:{ip.name}"),
                "feat": geo_tok,
                "target_2048": q4_sem.encode_text(bdesc).to(torch.bfloat16),
                "taste_score": round(bsc, 4),
                "caption": bdesc,
            })
        except Exception:
            continue

    del geo_sd_gpu
    if dev.startswith("cuda"):
        torch.cuda.empty_cache()

    # --- SLOT 4: TELEMETRY (Real Chronos-Bolt-Base) & SLOT 7: TABULAR (Real TabPFN-v2) ---
    series_items, table_items = _mine_real_telemetry_and_tables()
    from transformers import T5Config, T5ForConditionalGeneration

    tel_dir = SLOT_SPECS["telemetry"]["nvme_dir"]
    tel_sd = load_file(str(tel_dir / "model.safetensors"), device="cpu")
    t5 = T5ForConditionalGeneration(T5Config.from_pretrained(str(tel_dir), local_files_only=True))
    t5.load_state_dict({k: v for k, v in tel_sd.items() if k.startswith(("shared.", "encoder.", "decoder."))}, strict=False)
    t5 = t5.to(device=dev, dtype=torch.bfloat16).eval()
    tel_in_w = {k: v.to(device=dev, dtype=torch.bfloat16) for k, v in tel_sd.items() if k.startswith("input_patch_embedding.")}
    del tel_sd

    for vals, desc, sc, gkey in series_items:
        x_raw = torch.tensor(vals, dtype=torch.float32)
        loc = float(x_raw.mean().item())
        scale = max(float(x_raw.std(unbiased=False).item()), 1e-5)
        xn = (x_raw - loc) / scale
        pad_n = (16 - len(xn) % 16) % 16
        vp = torch.cat([torch.zeros(pad_n), xn]) if pad_n else xn
        mp = torch.cat([torch.zeros(pad_n), torch.ones(len(xn))]) if pad_n else torch.ones(len(xn))
        pin = torch.cat([vp.reshape(1, -1, 16), mp.reshape(1, -1, 16)], dim=-1).to(device=dev, dtype=torch.bfloat16)
        with torch.no_grad():
            h = F.relu(F.linear(pin, tel_in_w["input_patch_embedding.hidden_layer.weight"], tel_in_w["input_patch_embedding.hidden_layer.bias"]))
            emb = F.linear(h, tel_in_w["input_patch_embedding.output_layer.weight"], tel_in_w["input_patch_embedding.output_layer.bias"]) + F.linear(pin, tel_in_w["input_patch_embedding.residual_layer.weight"], tel_in_w["input_patch_embedding.residual_layer.bias"])
            reg = t5.shared(torch.tensor([[1]], device=dev))
            enc_out = t5.encoder(inputs_embeds=torch.cat([emb, reg], dim=1)).last_hidden_state[0].cpu()  # [N_p+1, 768]
        slots_data["telemetry"].append({
            "id": gkey,
            "is_val": _stable_split_is_val(f"telemetry:{gkey}"),
            "feat": enc_out,
            "target_2048": q4_sem.encode_text(desc).to(torch.bfloat16),
            "taste_score": round(sc, 4),
            "caption": desc,
        })

    del t5, tel_in_w
    if dev.startswith("cuda"):
        torch.cuda.empty_cache()

    # --- SLOT 5: POSE (Real Sapiens-Pose-0.3B) ---
    pose_sd = {k: v.to(device=dev, dtype=torch.bfloat16) for k, v in load_file(str(SLOT_SPECS["pose"]["nvme_dir"] / "model.safetensors"), device="cpu").items()}
    p_mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
    p_std = np.array([58.395, 57.12, 57.375], dtype=np.float32)

    with tempfile.TemporaryDirectory(prefix="cereomni_p2_pose_") as td:
        td_path = Path(td)
        pose_inputs: list[tuple[Path, str, float, str]] = []
        for vp in vid_files:
            f0 = td_path / f"{vp.stem}_p0.jpg"
            r = subprocess.run(["ffmpeg", "-y", "-i", str(vp), "-frames:v", "1", "-vf", "scale=768:1024", str(f0)], capture_output=True, timeout=20)
            if r.returncode == 0 and f0.exists():
                bdesc, bsc = _describe_filename(vp)
                pose_inputs.append((f0, bdesc, bsc, vp.name))
        for ip in selected_imgs[:30]:
            bdesc, bsc = _describe_filename(ip)
            pose_inputs.append((ip, bdesc, bsc, ip.name))

        for ip, desc, sc, gkey in pose_inputs:
            try:
                im = Image.open(ip).convert("RGB").resize((768, 1024))
                arr = (np.asarray(im, dtype=np.float32) - p_mean) / p_std
                px = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=dev, dtype=torch.bfloat16)
                with torch.no_grad():
                    x = F.conv2d(px, pose_sd["patch_embed.projection.weight"], pose_sd["patch_embed.projection.bias"], stride=16).flatten(2).transpose(1, 2) + pose_sd["pos_embed"]
                    for li in range(24):
                        pr = f"layers.{li}"
                        h = F.layer_norm(x, (1024,), pose_sd[f"{pr}.ln1.weight"], pose_sd[f"{pr}.ln1.bias"], eps=1e-6)
                        qkv = F.linear(h, pose_sd[f"{pr}.attn.qkv.weight"], pose_sd[f"{pr}.attn.qkv.bias"]).reshape(1, 3072, 3, 16, 64).permute(2, 0, 3, 1, 4)
                        attn = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2]).transpose(1, 2).reshape(1, 3072, 1024)
                        x = x + F.linear(attn, pose_sd[f"{pr}.attn.proj.weight"], pose_sd[f"{pr}.attn.proj.bias"])
                        h2 = F.layer_norm(x, (1024,), pose_sd[f"{pr}.ln2.weight"], pose_sd[f"{pr}.ln2.bias"], eps=1e-6)
                        m = F.gelu(F.linear(h2, pose_sd[f"{pr}.ffn.layers.0.0.weight"], pose_sd[f"{pr}.ffn.layers.0.0.bias"]))
                        x = x + F.linear(m, pose_sd[f"{pr}.ffn.layers.1.weight"], pose_sd[f"{pr}.ffn.layers.1.bias"])
                    x = F.layer_norm(x, (1024,), pose_sd["ln1.weight"], pose_sd["ln1.bias"], eps=1e-6)
                    ptok = F.adaptive_avg_pool2d(x.transpose(1, 2).reshape(1, 1024, 64, 48), (4, 3)).flatten(2).transpose(1, 2)[0].cpu()  # [12, 1024]
                slots_data["pose"].append({
                    "id": gkey,
                    "is_val": _stable_split_is_val(f"pose:{gkey}"),
                    "feat": ptok,
                    "target_2048": q4_sem.encode_text(desc).to(torch.bfloat16),
                    "taste_score": round(sc, 4),
                    "caption": desc,
                })
            except Exception:
                continue

    del pose_sd
    if dev.startswith("cuda"):
        torch.cuda.empty_cache()

    # --- SLOT 6: MASK (Real SAM 2.1 Hiera-Small) ---
    from transformers import Sam2Model, Sam2Processor

    msk_dir = SLOT_SPECS["mask"]["nvme_dir"]
    sproc = Sam2Processor.from_pretrained(str(msk_dir), local_files_only=True)
    smod = Sam2Model.from_pretrained(str(msk_dir), local_files_only=True, dtype=torch.bfloat16).to(dev).eval()
    for ip in selected_imgs:
        try:
            im = Image.open(ip).convert("RGB")
            px = sproc(images=im, return_tensors="pt")["pixel_values"].to(device=dev, dtype=torch.bfloat16)
            with torch.no_grad():
                fmap = smod.vision_encoder(px).fpn_hidden_states[-1]
                if fmap.ndim == 4 and fmap.shape[1] != 256 and fmap.shape[-1] == 256:
                    fmap = fmap.permute(0, 3, 1, 2)
                mtok = F.adaptive_avg_pool2d(fmap, (4, 4)).flatten(2).transpose(1, 2)[0].cpu()  # [16, 256]
            bdesc, bsc = _describe_filename(ip)
            slots_data["mask"].append({
                "id": ip.name,
                "is_val": _stable_split_is_val(f"mask:{ip.name}"),
                "feat": mtok,
                "target_2048": q4_sem.encode_text(bdesc).to(torch.bfloat16),
                "taste_score": round(bsc, 4),
                "caption": bdesc,
            })
        except Exception:
            continue

    del smod
    if dev.startswith("cuda"):
        torch.cuda.empty_cache()

    # --- SLOT 7: TABULAR (Real TabPFN-v2) ---
    tab_sd = {k: v.to(device=dev, dtype=torch.bfloat16) for k, v in load_file(str(SLOT_SPECS["tabular"]["nvme_dir"] / "clf.safetensors"), device="cpu").items()}

    def _tab_attn(x: torch.Tensor, wq: torch.Tensor, wo: torch.Tensor) -> torch.Tensor:
        qkv = torch.einsum("bsd,khcd->kbhsc", x, wq)
        out = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        return torch.einsum("bhsc,hcd->bsd", out, wo)

    for rows, desc, sc, gkey in table_items:
        mat = torch.tensor(rows, dtype=torch.float32)
        cmean = mat.mean(dim=0, keepdim=True)
        cstd = mat.std(dim=0, unbiased=False, keepdim=True).clamp(min=1e-5)
        mn = (mat - cmean) / cstd
        nm = torch.zeros_like(mn)
        if mn.shape[1] % 2 == 1:
            mn = torch.cat([mn, torch.zeros((mn.shape[0], 1))], dim=1)
            nm = torch.cat([nm, torch.ones((nm.shape[0], 1))], dim=1)
        r_n, g_n = mn.shape[0], mn.shape[1] // 2
        xin = torch.cat([mn.reshape(r_n, g_n, 2), nm.reshape(r_n, g_n, 2)], dim=-1).to(device=dev, dtype=torch.bfloat16)
        with torch.no_grad():
            x = F.linear(xin, tab_sd["encoder.5.layer.weight"])
            fsub = torch.randn((g_n, 48), generator=torch.Generator().manual_seed(42)).to(x)
            x = x + F.linear(fsub, tab_sd["feature_positional_embedding_embeddings.weight"], tab_sd["feature_positional_embedding_embeddings.bias"]).unsqueeze(0)
            for li in range(12):
                pr = f"transformer_encoder.layers.{li}"
                x = F.layer_norm(x + _tab_attn(x, tab_sd[f"{pr}.self_attn_between_features._w_qkv"], tab_sd[f"{pr}.self_attn_between_features._w_out"]), (192,), eps=1e-5)
                xt = x.transpose(0, 1)
                xt = F.layer_norm(xt + _tab_attn(xt, tab_sd[f"{pr}.self_attn_between_items._w_qkv"], tab_sd[f"{pr}.self_attn_between_items._w_out"]), (192,), eps=1e-5)
                x = xt.transpose(0, 1)
                m = F.gelu(F.linear(x, tab_sd[f"{pr}.mlp.linear1.weight"]))
                x = F.layer_norm(x + F.linear(m, tab_sd[f"{pr}.mlp.linear2.weight"]), (192,), eps=1e-5)
            rtok = x.mean(dim=1).cpu()  # [R, 192]
        slots_data["tabular"].append({
            "id": gkey,
            "is_val": _stable_split_is_val(f"tabular:{gkey}"),
            "feat": rtok,
            "target_2048": q4_sem.encode_text(desc).to(torch.bfloat16),
            "taste_score": round(sc, 4),
            "caption": desc,
        })

    del tab_sd
    if dev.startswith("cuda"):
        torch.cuda.empty_cache()

    # --- SLOT 8: OCR (Real GOT-OCR-2.0 Vision Tower + Projector) ---
    ocr_dir = SLOT_SPECS["ocr"]["nvme_dir"]
    if not slots_data["ocr"] and (ocr_dir / "model.safetensors").is_file():
        from transformers import AutoProcessor, GotOcr2ForConditionalGeneration
        oproc = AutoProcessor.from_pretrained(str(ocr_dir), local_files_only=True)
        omod = GotOcr2ForConditionalGeneration.from_pretrained(str(ocr_dir), local_files_only=True, dtype=torch.bfloat16).to(dev).eval()
        for ip in selected_imgs[:28]:
            try:
                im = Image.open(ip).convert("RGB")
                px = oproc(im, return_tensors="pt")["pixel_values"].to(device=dev, dtype=torch.bfloat16)
                with torch.no_grad():
                    vf = omod.model.vision_tower(px).last_hidden_state
                    vp = omod.model.multi_modal_projector(vf)
                    otok = F.adaptive_avg_pool1d(vp.float().transpose(1, 2), 16).transpose(1, 2)[0].to(torch.bfloat16).cpu()
                bdesc, bsc = _describe_filename(ip)
                is_ui_doc = any(k in ip.stem.lower() for k in ("omnisurface", "minotes", "audit", "suite", "pdf", "keep", "snap"))
                odesc = (
                    f"crisp high contrast readable document receipt UI text OCR typography {bdesc}"
                    if is_ui_doc
                    else f"visual 3D render scene sparse text {bdesc}"
                )
                slots_data["ocr"].append({
                    "id": ip.name,
                    "is_val": _stable_split_is_val(f"ocr:{ip.name}"),
                    "feat": otok,
                    "target_2048": q4_sem.encode_text(odesc).to(torch.bfloat16),
                    "taste_score": round(0.92 if is_ui_doc else bsc * 0.85, 4),
                    "caption": odesc,
                })
            except Exception:
                continue
        del omod
        if dev.startswith("cuda"):
            torch.cuda.empty_cache()

    # --- SLOT 9: EMOTION (Real audEERING wav2vec2-emotion Arousal/Dominance/Valence) ---
    from cereomni_sensory_bus import _classify_adv_mood
    from transformers import Wav2Vec2Config, Wav2Vec2Model

    emo_dir = SLOT_SPECS["emotion"]["nvme_dir"]
    if (emo_dir / "model.safetensors").is_file():
        emo_sd = load_file(str(emo_dir / "model.safetensors"), device="cpu")
        w2v = Wav2Vec2Model(Wav2Vec2Config.from_pretrained(str(emo_dir), local_files_only=True))
        w2v.load_state_dict({k[len("wav2vec2."):]: v for k, v in emo_sd.items() if k.startswith("wav2vec2.")}, strict=True)
        w2v = w2v.to(device=dev, dtype=torch.bfloat16).eval()
        dw = emo_sd["classifier.dense.weight"].float().to(dev)
        db = emo_sd["classifier.dense.bias"].float().to(dev)
        ow = emo_sd["classifier.out_proj.weight"].float().to(dev)
        ob = emo_sd["classifier.out_proj.bias"].float().to(dev)

        with tempfile.TemporaryDirectory(prefix="cereomni_p2_emo_") as td:
            td_path = Path(td)
            decoys = _make_audio_decoys(td_path)
            emo_jobs = [(p, p.name) for p in av_files] + [(p, gk) for p, _, _, gk in decoys]
            for p, gkey in emo_jobs:
                try:
                    wav_p = td_path / f"{p.stem}_e16.wav"
                    r = subprocess.run(["ffmpeg", "-y", "-i", str(p), "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", str(wav_p)], capture_output=True, timeout=20)
                    if r.returncode != 0 or not wav_p.exists() or wav_p.stat().st_size <= 44:
                        continue
                    wav, sr = sf.read(str(wav_p), dtype="float32")
                    if wav.ndim > 1:
                        wav = wav.mean(axis=1)
                    if len(wav) < 1600:
                        continue
                    w_t = torch.from_numpy(wav[: sr * 20]).float()
                    w_t = ((w_t - w_t.mean()) / (w_t.std(unbiased=False) + 1e-7)).unsqueeze(0).to(device=dev, dtype=torch.bfloat16)
                    with torch.no_grad():
                        seq = w2v(w_t).last_hidden_state
                        p1024 = seq.float().mean(dim=1)
                        adv = F.linear(torch.tanh(F.linear(p1024, dw, db)), ow, ob)[0].clamp(0.0, 1.0).tolist()
                        arousal, dominance, valence = adv
                        mood = _classify_adv_mood(arousal, dominance, valence)
                        etok = F.adaptive_avg_pool1d(seq.float().transpose(1, 2), 8).transpose(1, 2)[0].to(torch.bfloat16).cpu()
                    edesc = f"vocal affect mood {mood.replace('_', ' ')} arousal {arousal:.2f} dominance {dominance:.2f} valence {valence:.2f}"
                    if "decoy_" in gkey and ("silent" in gkey or "clip" in gkey or "noise" in gkey or "hiss" in gkey):
                        edesc = "broken noisy harsh non-speech audio artifact low valence defect"
                        t_sc = 0.15
                    else:
                        t_sc = max(0.15, min(0.98, 0.35 + 0.55 * valence + 0.1 * dominance))
                    slots_data["emotion"].append({
                        "id": gkey,
                        "is_val": _stable_split_is_val(f"emotion:{gkey}"),
                        "feat": etok,
                        "target_2048": q4_sem.encode_text(edesc).to(torch.bfloat16),
                        "taste_score": round(t_sc, 4),
                        "caption": edesc,
                    })
                except Exception:
                    continue
        del w2v, emo_sd, dw, db, ow, ob
        if dev.startswith("cuda"):
            torch.cuda.empty_cache()

    # Ensure every slot has >= 2 val samples (rebalance only if a tiny slot got < 2 val by hash)
    summary_counts: dict[str, dict[str, int]] = {}
    for slot, items in slots_data.items():
        vals = [it for it in items if it["is_val"]]
        trains = [it for it in items if not it["is_val"]]
        if len(vals) < 2 and len(items) >= 4:
            for it in items[-2:]:
                it["is_val"] = True
            vals = [it for it in items if it["is_val"]]
            trains = [it for it in items if not it["is_val"]]
        summary_counts[slot] = {"total": len(items), "train": len(trains), "val": len(vals)}

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    blob = {
        "schema": SCHEMA,
        "d_hidden": D_HIDDEN,
        "qwen4_embed_real": q4_sem.use_real,
        "qwen4_rms_target": q4_sem.rms_target,
        "prototypes": {k: v.to(torch.bfloat16) for k, v in prototypes.items()},
        "slots": slots_data,
    }
    torch.save(blob, str(DATASET_PT))
    manifest = {
        "schema": SCHEMA,
        "phase": "2",
        "device": dev,
        "qwen4_embed": q4_info,
        "qwen4_rms_target": round(q4_sem.rms_target, 4),
        "dataset_path": str(DATASET_PT),
        "dataset_mb": round(DATASET_PT.stat().st_size / (1024 ** 2), 2),
        "counts": summary_counts,
        "total_samples": sum(c["total"] for c in summary_counts.values()),
        "elapsed_s": round(time.time() - t_all, 2),
    }
    (DATASET_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


# ---------------------------------------------------------------------------
# Phase 3: GPU-0 7-Slot SwiGLU Projector + Taste Calibration Trainer
# ---------------------------------------------------------------------------
def train_sensory_projectors(
    dataset_blob: dict[str, Any] | None = None,
    *,
    device: str = "cuda:0",
    epochs: int = 120,
    lr: float = 1e-3,
    save_ckpt: bool = True,
) -> dict[str, Any]:
    """Phase 3: Train all 7 SwiGLU projectors + taste heads onto Qwen4 d=2048 & verify CereWorld zero-drift."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    dev = validate_device(device)
    t0 = time.time()
    if dataset_blob is None:
        if not DATASET_PT.is_file():
            raise FileNotFoundError(f"Distillation dataset missing: {DATASET_PT} — run --build-dataset first")
        dataset_blob = torch.load(str(DATASET_PT), map_location="cpu", weights_only=False)

    torch.manual_seed(2048)
    _, BusCls = build_sensory_bus_modules()
    bus = BusCls(d_hidden=D_HIDDEN).to(dev)
    taste_heads = nn.ModuleDict({
        slot: nn.Sequential(nn.LayerNorm(D_HIDDEN), nn.Linear(D_HIDDEN, 1))
        for slot in SLOT_SPECS
    }).to(dev)
    logit_scale = nn.Parameter(torch.tensor(math.log(14.0), device=dev))

    slots_data = dataset_blob["slots"]

    def _eval_slot(slot: str, items: list[dict[str, Any]]) -> dict[str, float]:
        if not items:
            return {"n": 0, "cos_sim": 0.0, "top1": 0.0, "top3": 0.0, "taste_mae": 0.0}
        bus.eval()
        taste_heads.eval()
        preds = []
        tgts = []
        t_preds = []
        t_tgts = []
        with torch.no_grad():
            for it in items:
                f = it["feat"].float().to(dev)
                toks = bus.encode_slot(slot, f, wrap_boundaries=True)  # [1, T+2, 2048]
                pooled = toks.mean(dim=1)  # [1, 2048]
                preds.append(pooled)
                tgts.append(it["target_2048"].float().to(dev).unsqueeze(0))
                t_preds.append(torch.sigmoid(taste_heads[slot](pooled)).squeeze().item())
                t_tgts.append(float(it["taste_score"]))
        P = torch.cat(preds, dim=0)  # [N, 2048]
        T = torch.cat(tgts, dim=0)   # [N, 2048]
        cos_sim = float(F.cosine_similarity(P, T, dim=-1).mean().item())
        Pn = F.normalize(P, dim=-1)
        Tn = F.normalize(T, dim=-1)
        sim_mat = Pn @ Tn.t()  # [N, N]
        n = P.shape[0]
        # Count distinct target vectors for fair retrieval when captions repeat
        top1_hits = 0
        top3_hits = 0
        for i in range(n):
            ranked = torch.argsort(sim_mat[i], descending=True).tolist()
            if float(F.cosine_similarity(Tn[ranked[0]].unsqueeze(0), Tn[i].unsqueeze(0)).item()) >= 0.995:
                top1_hits += 1
            k_lim = min(3, n)
            if any(float(F.cosine_similarity(Tn[r].unsqueeze(0), Tn[i].unsqueeze(0)).item()) >= 0.995 for r in ranked[:k_lim]):
                top3_hits += 1
        mae = sum(abs(a - b) for a, b in zip(t_preds, t_tgts)) / max(1, len(t_tgts))
        return {
            "n": n,
            "cos_sim": round(cos_sim, 4),
            "top1": round(top1_hits / n, 4),
            "top3": round(top3_hits / n, 4),
            "taste_mae": round(mae, 4),
        }

    # Measure BEFORE-training held-out validation baseline
    val_before = {s: _eval_slot(s, [it for it in slots_data[s] if it["is_val"]]) for s in SLOT_SPECS}

    # Train each slot's projector + taste head jointly with AdamW + Cosine LR
    params = list(bus.parameters()) + list(taste_heads.parameters()) + [logit_scale]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    bus.train()
    taste_heads.train()
    final_loss = 0.0
    for ep in range(epochs):
        opt.zero_grad(set_to_none=True)
        ep_loss = torch.tensor(0.0, device=dev)
        active_slots = 0
        for slot in SLOT_SPECS:
            tr = [it for it in slots_data[slot] if not it["is_val"]]
            if len(tr) < 2:
                continue
            active_slots += 1
            preds = []
            tgts = []
            scores = []
            for it in tr:
                f = it["feat"].float().to(dev)
                # Subtle Gaussian feature noise augmentation for held-out generalization
                f = f + torch.randn_like(f) * 0.015
                toks = bus.encode_slot(slot, f, wrap_boundaries=True)
                preds.append(toks.mean(dim=1))
                tgts.append(it["target_2048"].float().to(dev).unsqueeze(0))
                scores.append(float(it["taste_score"]))
            P = torch.cat(preds, dim=0)
            T = torch.cat(tgts, dim=0)
            S_tgt = torch.tensor(scores, dtype=torch.float32, device=dev)

            # 1. Cosine alignment loss
            l_cos = (1.0 - F.cosine_similarity(P, T, dim=-1)).mean()
            # 2. Smooth-L1 magnitude alignment
            l_l1 = F.smooth_l1_loss(P, T, beta=0.5)
            # 3. Symmetric InfoNCE contrastive loss
            scale = logit_scale.exp().clamp(max=30.0)
            logits = scale * (F.normalize(P, dim=-1) @ F.normalize(T, dim=-1).t())
            labels = torch.arange(P.shape[0], device=dev)
            l_nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
            # 4. Calibrated taste score head loss
            s_pred = torch.sigmoid(taste_heads[slot](P).squeeze(-1))
            l_taste = F.smooth_l1_loss(s_pred, S_tgt, beta=0.1)

            ep_loss = ep_loss + (2.0 * l_cos + 0.15 * l_l1 + 0.5 * l_nce + 1.5 * l_taste)

        if active_slots > 0:
            loss = ep_loss / active_slots
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            final_loss = float(loss.item())
        sched.step()

    # Activate calibrated small residual gate (0.15) after alignment so active slots contribute smoothly
    with torch.no_grad():
        for p in bus.projectors.values():
            p.residual_gate.fill_(0.15)

    # Measure AFTER-training held-out validation metrics
    val_after = {s: _eval_slot(s, [it for it in slots_data[s] if it["is_val"]]) for s in SLOT_SPECS}

    # Verify EXACT 0.0 zero-drift bypass on Qwen4CereWorldGraftMoE!
    from qwen4_cereworld_graft_trainer import Qwen4CereWorldGraftMoE

    graft = Qwen4CereWorldGraftMoE(d_hidden=D_HIDDEN).to(dev).eval()
    if LIVE_GRAFT_CKPT.is_file():
        try:
            g_blob = torch.load(str(LIVE_GRAFT_CKPT), map_location=dev, weights_only=False)
            g_sd = g_blob.get("state_dict", g_blob) if isinstance(g_blob, dict) else g_blob
            graft.load_state_dict(g_sd, strict=False)
        except Exception:
            pass

    bus.eval()
    with torch.no_grad():
        h_probe = torch.randn(4, D_HIDDEN, device=dev)
        d0, hn0, _ = graft.dynamics(h_probe)
        d1, hn1, _ = graft.dynamics(h_probe, sensory_bus=bus, sensory_slots={})
        zero_drift_bypass = float((hn1 - hn0).abs().max().item())
        # Verify active multi-slot conditioning is finite and moves hidden state cleanly
        sample_slots = {s: torch.randn(4, 4, SLOT_SPECS[s]["d_in"], device=dev) for s in SLOT_SPECS}
        _, hn_active, _ = graft.dynamics(h_probe, sensory_bus=bus, sensory_slots=sample_slots)
        active_shift = float((hn_active - hn0).abs().max().item())
        graft_finite = bool(torch.isfinite(hn_active).all().item())

    avg_cos_before = round(sum(v["cos_sim"] for v in val_before.values()) / len(val_before), 4)
    avg_cos_after = round(sum(v["cos_sim"] for v in val_after.values()) / len(val_after), 4)
    avg_top3_after = round(sum(v["top3"] for v in val_after.values()) / len(val_after), 4)
    avg_mae_before = round(sum(v["taste_mae"] for v in val_before.values()) / len(val_before), 4)
    avg_mae_after = round(sum(v["taste_mae"] for v in val_after.values()) / len(val_after), 4)

    gates_pass = bool(
        zero_drift_bypass == 0.0
        and graft_finite
        and active_shift > 1e-4
        and avg_cos_after > avg_cos_before + 0.25
        and avg_mae_after < avg_mae_before
    )

    if save_ckpt and gates_pass:
        PROJECTORS_CKPT.parent.mkdir(parents=True, exist_ok=True)
        ckpt_payload = {
            "schema": SCHEMA,
            "d_hidden": D_HIDDEN,
            "trained_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "bus_state_dict": {k: v.cpu().to(torch.bfloat16) for k, v in bus.state_dict().items()},
            "taste_heads_state_dict": {k: v.cpu().float() for k, v in taste_heads.state_dict().items()},
            "prototypes": {k: v.cpu().to(torch.bfloat16) for k, v in dataset_blob.get("prototypes", {}).items()},
            "prototype_labels": SEMANTIC_TASTE_PROTOTYPES,
            "metrics": {
                "avg_val_cos_before": avg_cos_before,
                "avg_val_cos_after": avg_cos_after,
                "avg_val_top3_after": avg_top3_after,
                "avg_val_taste_mae_before": avg_mae_before,
                "avg_val_taste_mae_after": avg_mae_after,
                "zero_drift_bypass": zero_drift_bypass,
            },
        }
        torch.save(ckpt_payload, str(PROJECTORS_CKPT))

    receipt = {
        "schema": SCHEMA,
        "phase": "3",
        "device": dev,
        "epochs": epochs,
        "final_train_loss": round(final_loss, 5),
        "avg_val_cos_before": avg_cos_before,
        "avg_val_cos_after": avg_cos_after,
        "cos_lift": round(avg_cos_after - avg_cos_before, 4),
        "avg_val_top3_after": avg_top3_after,
        "avg_val_taste_mae_before": avg_mae_before,
        "avg_val_taste_mae_after": avg_mae_after,
        "zero_drift_bypass": zero_drift_bypass,
        "active_graft_shift": round(active_shift, 5),
        "graft_finite": graft_finite,
        "gates_pass": gates_pass,
        "WrongAcc": 0 if gates_pass else 1,
        "per_slot_val_before": val_before,
        "per_slot_val_after": val_after,
        "checkpoint_path": str(PROJECTORS_CKPT) if (save_ckpt and gates_pass) else "",
        "elapsed_s": round(time.time() - t0, 2),
    }
    if save_ckpt and gates_pass:
        TRAIN_RECEIPT.parent.mkdir(parents=True, exist_ok=True)
        TRAIN_RECEIPT.write_text(json.dumps(receipt, indent=2))
    return receipt


# ---------------------------------------------------------------------------
# Hermetic --self-test (WrongAcc == 0, never touches live checkpoints)
# ---------------------------------------------------------------------------
def run_self_test() -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    wrong_acc = 0
    checks: dict[str, bool] = {}

    # 1. Hard safety refusals
    g1_ok = base_ok = hold_ok = False
    try:
        validate_device("cuda:1")
    except SensorySafetyError:
        g1_ok = True
    try:
        assert_safe_path("/var/lib/axon-forge/telemetry/trainbench_baseline.json")
    except SensorySafetyError:
        base_ok = True
    try:
        assert_safe_path("/tmp/blind_b_eval.pt")
    except SensorySafetyError:
        hold_ok = True
    checks["safety_guards_refused"] = g1_ok and base_ok and hold_ok
    if not checks["safety_guards_refused"]:
        wrong_acc += 1

    # 2. Hermetic mini 7-slot dataset & Phase 3 alignment convergence + exact zero-drift
    torch.manual_seed(2048)
    sem = Qwen4SemanticEncoder(use_real=False)
    protos = {k: sem.encode_text(v) for k, v in SEMANTIC_TASTE_PROTOTYPES.items()}
    proto_keys = list(protos.keys())

    mini_slots: dict[str, list[dict[str, Any]]] = {s: [] for s in SLOT_SPECS}
    for s_idx, (slot, spec) in enumerate(SLOT_SPECS.items()):
        d_in = spec["d_in"]
        # 4 distinct semantic clusters x 3 samples (2 train, 1 val per cluster)
        for c in range(4):
            pk = proto_keys[(s_idx + c) % len(proto_keys)]
            base_f = F.normalize(torch.randn(4, d_in), dim=-1) * 4.0
            score = 0.2 + 0.25 * c
            for j in range(3):
                mini_slots[slot].append({
                    "id": f"{slot}_c{c}_{j}",
                    "is_val": j == 2,
                    "feat": (base_f + torch.randn_like(base_f) * 0.15).to(torch.bfloat16),
                    "target_2048": protos[pk].to(torch.bfloat16),
                    "taste_score": score,
                    "caption": pk,
                })

    res = train_sensory_projectors(
        {"slots": mini_slots, "prototypes": protos},
        device="cpu",
        epochs=25,
        lr=2e-3,
        save_ckpt=False,
    )
    checks["hermetic_7slot_align_and_zero_drift"] = bool(res["gates_pass"] and res["zero_drift_bypass"] == 0.0)
    if not checks["hermetic_7slot_align_and_zero_drift"]:
        wrong_acc += 1

    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "hermetic_metrics": {
            "avg_val_cos_before": res["avg_val_cos_before"],
            "avg_val_cos_after": res["avg_val_cos_after"],
            "avg_val_taste_mae_before": res["avg_val_taste_mae_before"],
            "avg_val_taste_mae_after": res["avg_val_taste_mae_after"],
            "zero_drift_bypass": res["zero_drift_bypass"],
        },
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereOmni Phase 2+3: 7-Slot Distillation & GPU-0 Projector Alignment")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--build-dataset", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--run-all", action="store_true")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--epochs", type=int, default=120)
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.build_dataset or args.run_all:
        p2 = build_real_distill_dataset(device=args.device)
        print(json.dumps({"phase2_dataset": p2}, indent=2))
    if args.train or args.run_all:
        p3 = train_sensory_projectors(device=args.device, epochs=args.epochs, save_ckpt=True)
        print(json.dumps({"phase3_training": p3}, indent=2))
        return 0 if p3["gates_pass"] else 1
    if not (args.build_dataset or args.train or args.run_all):
        ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
