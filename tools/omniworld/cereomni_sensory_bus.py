#!/usr/bin/env python3
"""CereOmni 7-Slot Sensory Bus for Qwen4-35B-A3B + CereWorld (d_hidden = 2048).

Unifies 7 hot-swappable pretrained sensory encoders into Qwen4-35B-A3B's d=2048
token space via trainable SwiGLU SensorySlotProjector adapters with learnable
boundary tokens and mathematically guaranteed zero-drift bypass when inactive:

  Slot 1 (`audio`,     d_in=3584 -> 2048): Qwen2.5-Omni Audio Tower (~1.2 GB bf16)
  Slot 2 (`motion`,    d_in=1024 -> 2048): V-JEPA 2 ViT-L fpc64-256 (~0.6 GB bf16)
  Slot 3 (`geo3d`,     d_in=2048 -> 2048): VGGT-1B Aggregator-only  (~1.7 GB bf16)
  Slot 4 (`telemetry`, d_in=768  -> 2048): Chronos-Bolt-Base T5 Enc (~0.4 GB bf16)
                                           + instant zero-shot p10/p50/p90 forecast
  Slot 5 (`pose`,      d_in=1024 -> 2048): Sapiens-Pose-0.3B ViT-L  (~0.6 GB bf16)
  Slot 6 (`mask`,      d_in=256  -> 2048): SAM 2.1 Hiera-Small FPN  (~0.09 GB bf16)
  Slot 7 (`tabular`,   d_in=192  -> 2048): TabPFN-v2 Clf + Reg      (~0.04 GB bf16)

Hard invariants:
  * GPU-0 / CPU ONLY (`CUDA_VISIBLE_DEVICES="0"`, `cuda:0` or `cpu`).
    NEVER touches GPU-1 (`cuda:1`, `cere-t4`, `:18307`, `:18308`) or frozen baselines.
  * Exact zero-drift bypass: when no sensory slot features are provided,
    `fuse_into_hidden(h_base, {})` returns `h_base` with `max_abs_drift == 0.0`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
from pathlib import Path
from typing import Any

SCHEMA = "axon.omniworld.cereomni_sensory_bus/1"
D_HIDDEN = 2048
NAS_ROOT = Path(os.environ.get("CEREOMNI_NAS_ROOT", "/mnt/nas/Models/hf-research"))
NVME_SLOTS_ROOT = Path(os.environ.get("CEREOMNI_SLOTS_ROOT", "/var/lib/axon-forge/models/cereomni_sensory_slots"))
MEDIA_ROOT = Path(os.environ.get("FUSEN_SPECIALIST_MEDIA_DIR", "/var/lib/axon-forge/media"))
VENV_PYTHON = Path("/opt/cere-layerb-venv/bin/python")

FORBIDDEN_GPU1 = (
    "cuda:1", "cuda:2", "cuda:3", "cuda1", "gpu1", "gpu-1", "gpu_1",
    "cere-t4", "prod-t4", ":18307", ":18308",
)
FROZEN_BASELINES = frozenset({
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
})
FORBIDDEN_HOLDOUT = ("holdout_b", "holdout-b", "holdout b", "blind_b", "blind-b")

SLOT_SPECS: dict[str, dict[str, Any]] = {
    "audio": {
        "slot_index": 1,
        "label": "Ears (Qwen2.5-Omni Audio Tower)",
        "d_in": 3584,
        "proj_hidden": 4096,
        "nas_dir": NAS_ROOT / "Qwen--Qwen2.5-Omni-7B",
        "nvme_dir": NVME_SLOTS_ROOT / "slot1_audio_qwen_omni",
        "weights_file": "model.safetensors",
        "est_vram_gb": 1.3,
    },
    "motion": {
        "slot_index": 2,
        "label": "Motion & Physics (V-JEPA 2 ViT-L)",
        "d_in": 1024,
        "proj_hidden": 3072,
        "nas_dir": NAS_ROOT / "facebook--vjepa2-vitl-fpc64-256",
        "nvme_dir": NVME_SLOTS_ROOT / "slot2_motion_vjepa2_vitl",
        "weights_file": "model.safetensors",
        "est_vram_gb": 0.6,
    },
    "geo3d": {
        "slot_index": 3,
        "label": "3D Spatial Geometry (VGGT-1B Aggregator)",
        "d_in": 2048,
        "proj_hidden": 4096,
        "nas_dir": NAS_ROOT / "facebook--vggt-1b",
        "nvme_dir": NVME_SLOTS_ROOT / "slot3_geo3d_vggt1b",
        "weights_file": "aggregator.safetensors",
        "est_vram_gb": 1.6,
    },
    "telemetry": {
        "slot_index": 4,
        "label": "Telemetry & Time-Series (Chronos-Bolt-Base)",
        "d_in": 768,
        "proj_hidden": 2048,
        "nas_dir": NAS_ROOT / "amazon--chronos-bolt-base",
        "nvme_dir": NVME_SLOTS_ROOT / "slot4_telemetry_chronos_bolt",
        "weights_file": "model.safetensors",
        "est_vram_gb": 0.4,
    },
    "pose": {
        "slot_index": 5,
        "label": "3D Avatar & Body Pose (Sapiens-Pose-0.3B)",
        "d_in": 1024,
        "proj_hidden": 3072,
        "nas_dir": NAS_ROOT / "facebook--sapiens-pose-0.3b",
        "nvme_dir": NVME_SLOTS_ROOT / "slot5_pose_sapiens03b",
        "weights_file": "model.safetensors",
        "est_vram_gb": 0.6,
    },
    "mask": {
        "slot_index": 6,
        "label": "Object Segmentation & Tracking (SAM 2.1 Hiera-Small)",
        "d_in": 256,
        "proj_hidden": 1024,
        "nas_dir": NAS_ROOT / "facebook--sam2.1-hiera-small",
        "nvme_dir": NVME_SLOTS_ROOT / "slot6_mask_sam21_small",
        "weights_file": "model.safetensors",
        "est_vram_gb": 0.1,
    },
    "tabular": {
        "slot_index": 7,
        "label": "Tabular & Ledger Reasoning (TabPFN-v2 Clf + Reg)",
        "d_in": 192,
        "proj_hidden": 1024,
        "nas_dir": NAS_ROOT / "Prior-Labs--TabPFN-v2-clf",
        "nas_reg_dir": NAS_ROOT / "Prior-Labs--TabPFN-v2-reg",
        "nvme_dir": NVME_SLOTS_ROOT / "slot7_tabular_tabpfn_v2",
        "weights_file": "clf.safetensors",
        "est_vram_gb": 0.05,
    },
    "ocr": {
        "slot_index": 8,
        "label": "Dense Document & Receipt OCR (GOT-OCR-2.0)",
        "d_in": 1024,
        "proj_hidden": 3072,
        "nas_dir": NAS_ROOT / "stepfun-ai--GOT-OCR-2.0-hf",
        "nvme_dir": NVME_SLOTS_ROOT / "slot8_ocr_got_ocr2",
        "weights_file": "model.safetensors",
        "est_vram_gb": 1.07,
    },
    "emotion": {
        "slot_index": 9,
        "label": "Vocal Emotion Affect (wav2vec2-emotion Arousal/Dominance/Valence)",
        "d_in": 1024,
        "proj_hidden": 3072,
        "nas_dir": NAS_ROOT / "audeering--wav2vec2-large-robust-12-ft-emotion-msp-dim",
        "nvme_dir": NVME_SLOTS_ROOT / "slot9_emotion_wav2vec2",
        "weights_file": "model.safetensors",
        "est_vram_gb": 0.32,
    },
}


class SensorySafetyError(ValueError):
    """Raised on GPU-1 isolation, frozen baseline, holdout sealing, or path traversal violations."""


def assert_safe_text(text: str) -> str:
    low = str(text or "").lower()
    for tok in FORBIDDEN_GPU1:
        if tok in low:
            raise SensorySafetyError(f"GPU-1 isolation violation: refusing token {tok!r}")
    return str(text or "")


def validate_device(device: str | None) -> str:
    d = str(device or "cpu").strip().lower()
    if d in ("cpu", "cpu:0"):
        return "cpu"
    if d in ("cuda", "cuda:0"):
        return "cuda:0"
    assert_safe_text(d)
    raise SensorySafetyError(f"Unsupported device {device!r}; only 'cpu' or 'cuda:0' allowed")


def assert_safe_path(path: str | Path) -> Path:
    p = Path(path)
    assert_safe_text(str(p))
    if p.name in FROZEN_BASELINES or p.name.endswith("_baseline.json"):
        raise SensorySafetyError(f"Refusing frozen baseline path: {p}")
    low = str(p).lower()
    for tok in FORBIDDEN_HOLDOUT:
        if tok in low:
            raise SensorySafetyError(f"Refusing sealed holdout path: {p}")
    return p


def _resolve_media_path(url_or_path: str) -> Path:
    s = assert_safe_text(str(url_or_path or "").strip())
    if not s:
        raise ValueError("Empty media path")
    parsed = urllib.parse.urlparse(s)
    if parsed.scheme in ("http", "https"):
        host = (parsed.netloc or "").lower()
        if host not in ("127.0.0.1:18496", "localhost:18496", "100.83.207.2:18496", "gpumaster.tail6765ef.ts.net"):
            raise SensorySafetyError(f"Untrusted media host: {parsed.netloc!r}")
        raw_path = urllib.parse.unquote(parsed.path or "")
    else:
        raw_path = urllib.parse.unquote(parsed.path or s)
    prefix = "/v1/media/files/"
    if raw_path.startswith(prefix):
        fname = raw_path[len(prefix):]
    else:
        fname = Path(raw_path).name if raw_path.startswith(str(MEDIA_ROOT)) else raw_path
    if ".." in fname or "/" in fname or "\\" in fname:
        raise SensorySafetyError(f"Path traversal rejected: {fname!r}")
    root = MEDIA_ROOT.resolve()
    cand = (root / fname).resolve()
    try:
        cand.relative_to(root)
    except ValueError as exc:
        raise SensorySafetyError(f"Path escapes media root: {cand}") from exc
    if not cand.is_file():
        raise FileNotFoundError(f"Media file not found: {fname}")
    return assert_safe_path(cand)


def _gpu0_free_mib() -> int:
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


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# PyTorch 4-Slot Sensory Bus (Lazy torch import so router stays light)
# ---------------------------------------------------------------------------
def build_sensory_bus_modules():
    """Return `(SensorySlotProjector, CereOmniSensoryBus)` PyTorch nn.Module classes."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class SensorySlotProjector(nn.Module):
        """LayerNorm -> SwiGLU(d_in -> hidden -> 2048) + learnable start/end tokens + zero-init residual gate."""

        def __init__(self, d_in: int, hidden: int = 4096, d_out: int = D_HIDDEN):
            super().__init__()
            self.d_in = int(d_in)
            self.hidden = int(hidden)
            self.d_out = int(d_out)
            self.norm = nn.LayerNorm(self.d_in)
            self.gate_proj = nn.Linear(self.d_in, self.hidden, bias=False)
            self.up_proj = nn.Linear(self.d_in, self.hidden, bias=False)
            self.down_proj = nn.Linear(self.hidden, self.d_out, bias=False)
            self.out_norm = nn.LayerNorm(self.d_out)
            self.start_token = nn.Parameter(torch.randn(1, 1, self.d_out) * 0.02)
            self.end_token = nn.Parameter(torch.randn(1, 1, self.d_out) * 0.02)
            # Zero-initialized gate guarantees 0.0 drift on residual fusion at init
            self.residual_gate = nn.Parameter(torch.zeros(1))

        def project(self, x: torch.Tensor) -> torch.Tensor:
            if x.ndim == 2:
                x = x.unsqueeze(0)
            h = self.norm(x)
            h = F.silu(self.gate_proj(h)) * self.up_proj(h)
            return self.out_norm(self.down_proj(h))

        def forward(self, x: torch.Tensor, *, wrap_boundaries: bool = True) -> torch.Tensor:
            proj = self.project(x)
            if not wrap_boundaries:
                return proj
            bsz = proj.shape[0]
            start = self.start_token.expand(bsz, -1, -1).to(dtype=proj.dtype, device=proj.device)
            end = self.end_token.expand(bsz, -1, -1).to(dtype=proj.dtype, device=proj.device)
            return torch.cat([start, proj, end], dim=1)

    class CereOmniSensoryBus(nn.Module):
        """4-Slot Modular Sensory Bus bridging Audio/Motion/Geo3D/Telemetry into Qwen4 d=2048."""

        def __init__(self, d_hidden: int = D_HIDDEN):
            super().__init__()
            self.d_hidden = int(d_hidden)
            self.projectors = nn.ModuleDict({
                name: SensorySlotProjector(
                    d_in=spec["d_in"],
                    hidden=spec["proj_hidden"],
                    d_out=self.d_hidden,
                )
                for name, spec in SLOT_SPECS.items()
            })

        def encode_slot(self, slot: str, raw_features: torch.Tensor, *, wrap_boundaries: bool = True) -> torch.Tensor:
            if slot not in self.projectors:
                raise KeyError(f"Unknown sensory slot: {slot!r}")
            return self.projectors[slot](raw_features, wrap_boundaries=wrap_boundaries)

        def build_multimodal_prefix(
            self,
            slot_features: dict[str, torch.Tensor] | None,
        ) -> tuple[torch.Tensor | None, list[dict[str, Any]]]:
            if not slot_features:
                return None, []
            chunks: list[torch.Tensor] = []
            spans: list[dict[str, Any]] = []
            cursor = 0
            for slot in SLOT_SPECS:
                if slot not in slot_features or slot_features[slot] is None:
                    continue
                toks = self.encode_slot(slot, slot_features[slot], wrap_boundaries=True)
                n_tok = int(toks.shape[1])
                chunks.append(toks)
                spans.append({"slot": slot, "start": cursor, "end": cursor + n_tok, "tokens": n_tok})
                cursor += n_tok
            if not chunks:
                return None, []
            return torch.cat(chunks, dim=1), spans

        def fuse_into_hidden(
            self,
            h_base: torch.Tensor,
            slot_features: dict[str, torch.Tensor] | None = None,
        ) -> tuple[torch.Tensor, dict[str, Any]]:
            """Fuse active sensory slots into Qwen4 d=2048 hidden states with exact 0.0 bypass when empty."""
            if not slot_features:
                return h_base, {"active_slots": [], "bypassed": True, "sensory_tokens": 0}
            active: list[str] = []
            delta = torch.zeros_like(h_base)
            total_toks = 0
            for slot in SLOT_SPECS:
                raw = slot_features.get(slot)
                if raw is None:
                    continue
                proj_mod = self.projectors[slot]
                toks = proj_mod(raw.to(device=h_base.device, dtype=h_base.dtype), wrap_boundaries=True)
                total_toks += int(toks.shape[1])
                pooled = toks.mean(dim=1, keepdim=True)  # [B, 1, 2048]
                gate = torch.tanh(proj_mod.residual_gate).to(device=h_base.device, dtype=h_base.dtype)
                delta = delta + gate * pooled
                active.append(slot)
            if not active:
                return h_base, {"active_slots": [], "bypassed": True, "sensory_tokens": 0}
            return h_base + delta, {"active_slots": active, "bypassed": False, "sensory_tokens": total_toks}

        def parameter_summary(self) -> dict[str, int]:
            out = {name: sum(p.numel() for p in mod.parameters()) for name, mod in self.projectors.items()}
            out["total"] = sum(out.values())
            return out

    return SensorySlotProjector, CereOmniSensoryBus


# ---------------------------------------------------------------------------
# Phase 1: Lean NVMe bf16 Encoder Extraction (Zero cered downtime)
# ---------------------------------------------------------------------------
def extract_slot_to_nvme(slot: str, *, force: bool = False) -> dict[str, Any]:
    """Extract ONLY the lean encoder weights for a slot into local NVMe in bfloat16."""
    if slot not in SLOT_SPECS:
        raise ValueError(f"Unknown slot: {slot!r}")
    spec = SLOT_SPECS[slot]
    nas_dir: Path = assert_safe_path(spec["nas_dir"])
    out_dir: Path = assert_safe_path(spec["nvme_dir"])
    weights_out = out_dir / spec["weights_file"]

    if not nas_dir.is_dir():
        raise FileNotFoundError(f"NAS source directory missing for {slot}: {nas_dir}")
    if weights_out.is_file() and not force:
        return {
            "slot": slot,
            "status": "cached",
            "path": str(weights_out),
            "bytes": weights_out.stat().st_size,
            "gb": round(weights_out.stat().st_size / (1024 ** 3), 3),
        }

    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tensors: dict[str, torch.Tensor] = {}

    if slot == "audio":
        idx = json.loads((nas_dir / "model.safetensors.index.json").read_text())
        wm = idx["weight_map"]
        audio_keys = [k for k in wm if k.startswith("thinker.audio_tower.")]
        shards = sorted({wm[k] for k in audio_keys})
        for shard in shards:
            with safe_open(str(nas_dir / shard), framework="pt", device="cpu") as f:
                for k in audio_keys:
                    if wm[k] == shard:
                        t = f.get_tensor(k)
                        if t.is_floating_point():
                            t = t.to(torch.bfloat16)
                        tensors[k[len("thinker.audio_tower."):]] = t.contiguous()
        full_cfg = json.loads((nas_dir / "config.json").read_text())
        audio_cfg = full_cfg.get("thinker_config", {}).get("audio_config", {})
        (out_dir / "audio_config.json").write_text(json.dumps(audio_cfg, indent=2))
        if (nas_dir / "preprocessor_config.json").is_file():
            shutil.copy2(nas_dir / "preprocessor_config.json", out_dir / "preprocessor_config.json")

    elif slot == "motion":
        with safe_open(str(nas_dir / "model.safetensors"), framework="pt", device="cpu") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                if t.is_floating_point():
                    t = t.to(torch.bfloat16)
                tensors[k] = t.contiguous()
        for cfg_name in ("config.json", "video_preprocessor_config.json"):
            if (nas_dir / cfg_name).is_file():
                shutil.copy2(nas_dir / cfg_name, out_dir / cfg_name)

    elif slot == "geo3d":
        with safe_open(str(nas_dir / "model.safetensors"), framework="pt", device="cpu") as f:
            for k in f.keys():
                if not k.startswith("aggregator."):
                    continue
                t = f.get_tensor(k)
                if t.is_floating_point():
                    t = t.to(torch.bfloat16)
                tensors[k[len("aggregator."):]] = t.contiguous()
        if (nas_dir / "config.json").is_file():
            shutil.copy2(nas_dir / "config.json", out_dir / "config.json")

    elif slot == "telemetry":
        enc_tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(nas_dir / "model.safetensors"), framework="pt", device="cpu") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                if t.is_floating_point():
                    t = t.to(torch.bfloat16)
                t_c = t.contiguous()
                tensors[k] = t_c
                if k.startswith(("encoder.", "input_patch_embedding.", "shared.")):
                    enc_tensors[k] = t_c
        save_file(enc_tensors, str(out_dir / "encoder_only.safetensors"))
        if (nas_dir / "config.json").is_file():
            shutil.copy2(nas_dir / "config.json", out_dir / "config.json")

    elif slot == "pose":
        class _MMStub:
            def __init__(self, *a, **kw):
                pass
            def __setstate__(self, st):
                pass

        class _SafeMMUnpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if module.startswith("numpy._core"):
                    return super().find_class(module.replace("numpy._core", "numpy.core"), name)
                if module.startswith(("mmengine", "mmpose", "mmcv")):
                    return _MMStub
                return super().find_class(module, name)

        class _SafeMMPickle:
            Unpickler = _SafeMMUnpickler
            load = staticmethod(lambda f, **kw: _SafeMMUnpickler(f).load())

        ckpt_path = nas_dir / "sapiens_0.3b_goliath_best_goliath_AP_573.pth"
        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False, pickle_module=_SafeMMPickle)
        sd = ck.get("state_dict", ck) if isinstance(ck, dict) else ck
        for k, t in sd.items():
            if not k.startswith("backbone.") or not isinstance(t, torch.Tensor):
                continue
            if t.is_floating_point():
                t = t.to(torch.bfloat16)
            tensors[k[len("backbone."):]] = t.contiguous()
        (out_dir / "pose_config.json").write_text(json.dumps({
            "arch": "sapiens_0.3b_vit_l16", "hidden_size": 1024, "num_layers": 24,
            "num_heads": 16, "patch_size": 16, "grid_hw": [64, 48],
        }, indent=2))

    elif slot == "mask":
        with safe_open(str(nas_dir / "model.safetensors"), framework="pt", device="cpu") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                if t.is_floating_point():
                    t = t.to(torch.bfloat16)
                tensors[k] = t.contiguous()
        for cfg_name in ("config.json", "preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json"):
            if (nas_dir / cfg_name).is_file():
                shutil.copy2(nas_dir / cfg_name, out_dir / cfg_name)

    elif slot == "tabular":
        clf_ck = torch.load(str(nas_dir / "tabpfn-v2-classifier-v2_default.ckpt"), map_location="cpu", weights_only=False)
        clf_sd = clf_ck.get("state_dict", clf_ck)
        for k, t in clf_sd.items():
            if isinstance(t, torch.Tensor):
                tensors[k] = (t.to(torch.bfloat16) if t.is_floating_point() else t).contiguous()
        (out_dir / "clf_config.json").write_text(json.dumps(clf_ck.get("config", {}), indent=2))

        reg_dir = assert_safe_path(spec["nas_reg_dir"])
        reg_ckpt = reg_dir / "tabpfn-v2-regressor-v2_default.ckpt"
        if reg_ckpt.is_file():
            reg_ck = torch.load(str(reg_ckpt), map_location="cpu", weights_only=False)
            reg_sd = reg_ck.get("state_dict", reg_ck)
            reg_tensors = {
                k: (t.to(torch.bfloat16) if t.is_floating_point() else t).contiguous()
                for k, t in reg_sd.items() if isinstance(t, torch.Tensor)
            }
            save_file(reg_tensors, str(out_dir / "reg.safetensors"))
            (out_dir / "reg_config.json").write_text(json.dumps(reg_ck.get("config", {}), indent=2))

    elif slot == "ocr":
        with safe_open(str(nas_dir / "model.safetensors"), framework="pt", device="cpu") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                tensors[k] = (t.to(torch.bfloat16) if t.is_floating_point() else t).contiguous()
        for cfg_name in ("config.json", "generation_config.json", "preprocessor_config.json", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json"):
            if (nas_dir / cfg_name).is_file():
                shutil.copy2(nas_dir / cfg_name, out_dir / cfg_name)

    elif slot == "emotion":
        with safe_open(str(nas_dir / "model.safetensors"), framework="pt", device="cpu") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                tensors[k] = (t.to(torch.bfloat16) if t.is_floating_point() else t).contiguous()
        for cfg_name in ("config.json", "preprocessor_config.json", "vocab.json"):
            if (nas_dir / cfg_name).is_file():
                shutil.copy2(nas_dir / cfg_name, out_dir / cfg_name)

    save_file(tensors, str(weights_out))
    size_bytes = weights_out.stat().st_size
    elapsed_s = round(time.time() - t0, 2)
    return {
        "slot": slot,
        "status": "extracted",
        "path": str(weights_out),
        "tensor_count": len(tensors),
        "bytes": size_bytes,
        "gb": round(size_bytes / (1024 ** 3), 3),
        "sha256": _sha256_file(weights_out),
        "elapsed_s": elapsed_s,
    }


def extract_all_slots(*, force: bool = False) -> dict[str, Any]:
    NVME_SLOTS_ROOT.mkdir(parents=True, exist_ok=True)
    results = {}
    total_bytes = 0
    for slot in SLOT_SPECS:
        info = extract_slot_to_nvme(slot, force=force)
        results[slot] = info
        total_bytes += int(info.get("bytes", 0))
    manifest = {
        "schema": SCHEMA,
        "d_hidden": D_HIDDEN,
        "total_bytes": total_bytes,
        "total_gb": round(total_bytes / (1024 ** 3), 3),
        "slots": results,
    }
    (NVME_SLOTS_ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


# ---------------------------------------------------------------------------
# Live GPU-0 Native Encoders (Zero external pip deps)
# ---------------------------------------------------------------------------
PROJECTORS_CKPT = NVME_SLOTS_ROOT / "sensory_bus_projectors_v1.pt"
CEREPACK_V3_SENSORY = Path(
    os.environ.get(
        "CEREPACK_V3_OMNI",
        "/var/lib/axon-forge/stage/cere-artifacts/qwen4-35b-a3b-cerepack-v3-omni",
    )
) / "sensory_bus"


def _load_slot_state_dict(slot: str, weights_name: str | None = None) -> tuple[dict[str, "Any"], str]:
    """Load slot weights, preferring verified FP8/BF16 `cerepack-v3-omni` bundle with automatic BF16 NVMe fallback."""
    import torch
    from safetensors.torch import load_file

    spec = SLOT_SPECS[slot]
    fname = weights_name or spec["weights_file"]
    cp_man = CEREPACK_V3_SENSORY / "sensory_manifest.json"
    cp_w = CEREPACK_V3_SENSORY / spec["nvme_dir"].name / fname
    source = "nvme_bf16"
    wpath = spec["nvme_dir"] / fname

    if cp_man.is_file() and cp_w.is_file():
        try:
            if json.loads(cp_man.read_text()).get("verified"):
                wpath = cp_w
                source = "cerepack_v3_omni_fp8" if slot in ("audio", "motion", "geo3d", "pose") else "cerepack_v3_omni_bf16"
        except Exception:
            pass

    if not wpath.is_file():
        raise FileNotFoundError(f"Weights missing for slot {slot}: {wpath}")

    raw = load_file(str(wpath), device="cpu")
    out: dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        if k.endswith(".__fp8_scale"):
            continue
        sk = f"{k}.__fp8_scale"
        if sk in raw and v.dtype == torch.float8_e4m3fn:
            sc = raw[sk].float()
            if sc.ndim == 2 and sc.shape[1] > 1 and v.ndim == 2 and v.shape[1] % sc.shape[1] == 0:
                g = sc.shape[1]
                gs = v.shape[1] // g
                out[k] = (v.float().reshape(v.shape[0], g, gs) * sc.unsqueeze(-1)).reshape(v.shape).to(torch.bfloat16)
            else:
                out[k] = (v.float() * sc).to(torch.bfloat16)
        else:
            out[k] = v.to(torch.bfloat16) if v.is_floating_point() else v
    return out, source


def _project_and_score_slot(slot: str, raw_tokens: "Any", device: str) -> dict[str, Any]:
    """Project raw encoder tokens into Qwen4 d=2048 using the trained checkpoint (if present) and score taste."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _, BusCls = build_sensory_bus_modules()
    bus = BusCls().to(device=device, dtype=torch.bfloat16).eval()
    trained = False
    taste_pred: float | None = None
    top_concepts: list[dict[str, Any]] = []

    if PROJECTORS_CKPT.is_file():
        try:
            ck = torch.load(str(PROJECTORS_CKPT), map_location="cpu", weights_only=False)
            bus.load_state_dict(ck["bus_state_dict"], strict=True)
            trained = True
            with torch.no_grad():
                proj = bus.encode_slot(slot, raw_tokens.to(device=device, dtype=torch.bfloat16))
                pooled = proj.float().mean(dim=1)  # [1, 2048]
                # Calibrated 0..100 taste score from trained taste head
                th = nn.Sequential(nn.LayerNorm(D_HIDDEN), nn.Linear(D_HIDDEN, 1)).to(device).eval()
                prefix = f"{slot}."
                th_sd = {k[len(prefix):]: v for k, v in ck.get("taste_heads_state_dict", {}).items() if k.startswith(prefix)}
                if th_sd:
                    th.load_state_dict(th_sd, strict=True)
                    taste_pred = round(float(torch.sigmoid(th(pooled)).squeeze().item()) * 100.0, 1)
                # Top-3 semantic matches in Qwen4 d=2048 prototype space
                protos = ck.get("prototypes", {})
                if protos:
                    pn = F.normalize(pooled, dim=-1)
                    scored = []
                    for cname, pvec in protos.items():
                        sim = float((pn @ F.normalize(pvec.float().to(device).unsqueeze(0), dim=-1).t()).item())
                        scored.append({"concept": cname, "cos_sim": round(sim, 4)})
                    scored.sort(key=lambda r: r["cos_sim"], reverse=True)
                    top_concepts = scored[:3]
                proj_shape = list(proj.shape)
            del bus
            return {
                "projected_shape": proj_shape,
                "projector_trained": trained,
                "taste_score_pred": taste_pred,
                "qwen4_top_concepts": top_concepts,
            }
        except Exception:
            pass

    with torch.no_grad():
        proj = bus.encode_slot(slot, raw_tokens.to(device=device, dtype=torch.bfloat16))
        proj_shape = list(proj.shape)
    del bus
    return {
        "projected_shape": proj_shape,
        "projector_trained": False,
        "taste_score_pred": None,
        "qwen4_top_concepts": [],
    }


def _encode_audio_slot_torch(media_path: Path, device: str) -> dict[str, Any]:
    import soundfile as sf
    import torch
    from safetensors.torch import load_file
    from transformers import Qwen2_5OmniAudioEncoderConfig, WhisperFeatureExtractor
    from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniAudioEncoder

    dev = validate_device(device)
    slot_dir = SLOT_SPECS["audio"]["nvme_dir"]
    if not (slot_dir / "model.safetensors").is_file():
        raise FileNotFoundError("Slot 1 audio weights not extracted yet — run --extract-all")

    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="cereomni_aud_") as td:
        wav_path = Path(td) / "a16k.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(media_path), "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", str(wav_path)],
            check=True, capture_output=True, timeout=30,
        )
        wav, sr = sf.read(str(wav_path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if len(wav) > sr * 25:
        wav = wav[: sr * 25]

    fe = WhisperFeatureExtractor.from_pretrained(str(slot_dir), local_files_only=True)
    feats = fe(wav, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
    mel = feats["input_features"][0]  # [128, T]
    attn_mask = feats["attention_mask"][0]
    flen = int(attn_mask.sum().item())
    mel = mel[:, :flen]

    cfg = Qwen2_5OmniAudioEncoderConfig(**json.loads((slot_dir / "audio_config.json").read_text()))
    enc = Qwen2_5OmniAudioEncoder(cfg)
    aud_sd, weights_src = _load_slot_state_dict("audio")
    enc.load_state_dict(aud_sd, strict=True)
    del aud_sd
    enc = enc.to(device=dev, dtype=torch.bfloat16).eval()

    with torch.no_grad():
        feature_lens = torch.tensor([flen], dtype=torch.long, device=dev)
        aftercnn_lens = (feature_lens - 1) // 2 + 1
        out = enc(
            mel.to(device=dev, dtype=torch.bfloat16),
            feature_lens=feature_lens,
            aftercnn_lens=aftercnn_lens,
        )
        hidden = out.last_hidden_state.unsqueeze(0)  # [1, T_a, 3584]
        shape = list(hidden.shape)
        norm_val = float(hidden.float().norm(dim=-1).mean().item())
        pooled = hidden.float().mean(dim=1)[0]

    proj_meta = _project_and_score_slot("audio", hidden, dev)

    del enc
    if dev.startswith("cuda"):
        torch.cuda.empty_cache()

    return {
        "ok": True,
        "slot": "audio",
        "device": dev,
        "weights_source": weights_src,
        "raw_shape": shape,
        **proj_meta,
        "mean_token_norm": round(norm_val, 3),
        "pooled_head8": [round(float(x), 4) for x in pooled[:8].tolist()],
        "elapsed_s": round(time.time() - t0, 2),
    }


def _encode_motion_slot_torch(media_path: Path, device: str, num_frames: int = 16) -> dict[str, Any]:
    from PIL import Image
    import torch
    from transformers import VJEPA2Model, VJEPA2VideoProcessor

    dev = validate_device(device)
    slot_dir = SLOT_SPECS["motion"]["nvme_dir"]
    if not (slot_dir / "model.safetensors").is_file():
        raise FileNotFoundError("Slot 2 motion weights not extracted yet — run --extract-all")

    t0 = time.time()
    frames: list[Image.Image] = []
    with tempfile.TemporaryDirectory(prefix="cereomni_mot_") as td:
        if media_path.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
            im = Image.open(media_path).convert("RGB").resize((256, 256))
            frames = [im] * num_frames
        else:
            out_pat = str(Path(td) / "f_%03d.jpg")
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(media_path), "-vf", "fps=4,scale=256:256", "-frames:v", str(num_frames), out_pat],
                check=True, capture_output=True, timeout=30,
            )
            paths = sorted(Path(td).glob("f_*.jpg"))
            if not paths:
                raise ValueError(f"No video frames extracted from {media_path.name}")
            frames = [Image.open(p).convert("RGB") for p in paths]
            while len(frames) < num_frames:
                frames.append(frames[-1])
            frames = frames[:num_frames]

    proc = VJEPA2VideoProcessor.from_pretrained(str(slot_dir), local_files_only=True)
    model = VJEPA2Model.from_pretrained(str(slot_dir), local_files_only=True, dtype=torch.bfloat16)
    mot_sd, weights_src = _load_slot_state_dict("motion")
    model.load_state_dict(mot_sd, strict=True)
    del mot_sd
    model = model.to(dev).eval()
    inputs = proc(frames, return_tensors="pt")
    inputs = {k: v.to(device=dev, dtype=torch.bfloat16) if v.is_floating_point() else v.to(dev) for k, v in inputs.items()}

    with torch.no_grad():
        out = model(**inputs)
        hidden = out.last_hidden_state  # [1, T_m, 1024]
        shape = list(hidden.shape)
        norm_val = float(hidden.float().norm(dim=-1).mean().item())
        pooled = hidden.float().mean(dim=1)[0]

    proj_meta = _project_and_score_slot("motion", hidden, dev)

    del model
    if dev.startswith("cuda"):
        torch.cuda.empty_cache()

    return {
        "ok": True,
        "slot": "motion",
        "device": dev,
        "weights_source": weights_src,
        "frames_encoded": len(frames),
        "raw_shape": shape,
        **proj_meta,
        "mean_token_norm": round(norm_val, 3),
        "pooled_head8": [round(float(x), 4) for x in pooled[:8].tolist()],
        "elapsed_s": round(time.time() - t0, 2),
    }


def _encode_geo3d_slot_torch(media_paths: list[Path], device: str) -> dict[str, Any]:
    """Run real VGGT-1B Aggregator weights (DINOv2-L patch stem + 24 alternating frame/global blocks)."""
    import numpy as np
    from PIL import Image
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file

    dev = validate_device(device)
    slot_dir = SLOT_SPECS["geo3d"]["nvme_dir"]
    wpath = slot_dir / "aggregator.safetensors"
    if not wpath.is_file():
        raise FileNotFoundError("Slot 3 geo3d weights not extracted yet — run --extract-all")

    t0 = time.time()
    sd, weights_src = _load_slot_state_dict("geo3d")

    def _run_block(x: torch.Tensor, prefix: str) -> torch.Tensor:
        # Pre-norm attention with QK-Norm & LayerScale
        h = F.layer_norm(x, (1024,), sd[f"{prefix}.norm1.weight"].to(x), sd[f"{prefix}.norm1.bias"].to(x), eps=1e-6)
        qkv = F.linear(h, sd[f"{prefix}.attn.qkv.weight"].to(x), sd[f"{prefix}.attn.qkv.bias"].to(x))
        b, n, _ = qkv.shape
        qkv = qkv.reshape(b, n, 3, 16, 64).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if f"{prefix}.attn.q_norm.weight" in sd:
            q = F.layer_norm(q, (64,), sd[f"{prefix}.attn.q_norm.weight"].to(x), sd[f"{prefix}.attn.q_norm.bias"].to(x), eps=1e-6)
            k = F.layer_norm(k, (64,), sd[f"{prefix}.attn.k_norm.weight"].to(x), sd[f"{prefix}.attn.k_norm.bias"].to(x), eps=1e-6)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, 1024)
        attn = F.linear(attn, sd[f"{prefix}.attn.proj.weight"].to(x), sd[f"{prefix}.attn.proj.bias"].to(x))
        x = x + attn * sd[f"{prefix}.ls1.gamma"].to(x)
        h2 = F.layer_norm(x, (1024,), sd[f"{prefix}.norm2.weight"].to(x), sd[f"{prefix}.norm2.bias"].to(x), eps=1e-6)
        m = F.linear(h2, sd[f"{prefix}.mlp.fc1.weight"].to(x), sd[f"{prefix}.mlp.fc1.bias"].to(x))
        m = F.gelu(m)
        m = F.linear(m, sd[f"{prefix}.mlp.fc2.weight"].to(x), sd[f"{prefix}.mlp.fc2.bias"].to(x))
        return x + m * sd[f"{prefix}.ls2.gamma"].to(x)

    # Load 1-4 views (518x518, ImageNet normalized)
    imgs = []
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    for p in media_paths[:4]:
        if p.suffix.lower() in (".mp4", ".webm", ".mov", ".mkv"):
            with tempfile.TemporaryDirectory(prefix="cereomni_3d_") as td:
                f1 = Path(td) / "v0.jpg"
                subprocess.run(["ffmpeg", "-y", "-i", str(p), "-frames:v", "1", "-vf", "scale=518:518", str(f1)], check=True, capture_output=True, timeout=20)
                im = Image.open(f1).convert("RGB")
        else:
            im = Image.open(p).convert("RGB").resize((518, 518))
        arr = (np.asarray(im, dtype=np.float32) / 255.0 - mean) / std
        imgs.append(torch.from_numpy(arr).permute(2, 0, 1))
    px = torch.stack(imgs, dim=0).to(device=dev, dtype=torch.bfloat16)  # [S, 3, 518, 518]
    s_views = px.shape[0]

    with torch.no_grad():
        # DINOv2-L Patch Stem inside VGGT
        pw = sd["patch_embed.patch_embed.proj.weight"].to(px)
        pb = sd["patch_embed.patch_embed.proj.bias"].to(px)
        toks = F.conv2d(px, pw, pb, stride=14).flatten(2).transpose(1, 2)  # [S, 1369, 1024]
        cls_tok = sd["patch_embed.cls_token"].to(px).expand(s_views, -1, -1)
        reg_tok = sd["patch_embed.register_tokens"].to(px).expand(s_views, -1, -1)
        pos = sd["patch_embed.pos_embed"].to(px)  # [1, 1370, 1024]
        x = torch.cat([cls_tok + pos[:, :1, :], reg_tok, toks + pos[:, 1:, :]], dim=1)  # [S, 1374, 1024]
        # Run DINOv2-L 24 stem blocks
        for blk_i in range(24):
            x = _run_block(x, f"patch_embed.blocks.{blk_i}")
        x = F.layer_norm(x, (1024,), sd["patch_embed.norm.weight"].to(x), sd["patch_embed.norm.bias"].to(x), eps=1e-6)
        patch_tokens = x[:, 5:, :]  # [S, 1369, 1024]

        # Prepend VGGT camera + 4 register tokens per view
        cam = sd["camera_token"][:, 0:1, :, :].to(x).squeeze(0).expand(s_views, -1, -1)
        reg = sd["register_token"][:, 0:1, :, :].to(x).squeeze(0).expand(s_views, -1, -1)
        agg = torch.cat([cam, reg, patch_tokens], dim=1)  # [S, 1374, 1024]

        # Run 24 alternating frame + global blocks; concat final frame + global -> [1, S*P, 2048]
        frame_out = agg
        global_out = agg
        for i in range(24):
            frame_out = _run_block(agg, f"frame_blocks.{i}")
            g_in = frame_out.reshape(1, s_views * frame_out.shape[1], 1024)
            global_out = _run_block(g_in, f"global_blocks.{i}").reshape(s_views, frame_out.shape[1], 1024)
            agg = global_out

        # Pool 37x37 spatial grid -> 8x8 compact 3D scene tokens (64 tokens/view) + camera token
        cam_2048 = torch.cat([frame_out[:, :1, :], global_out[:, :1, :]], dim=-1)  # [S, 1, 2048]
        grid_f = frame_out[:, 5:, :].transpose(1, 2).reshape(s_views, 1024, 37, 37)
        grid_g = global_out[:, 5:, :].transpose(1, 2).reshape(s_views, 1024, 37, 37)
        p_f = F.adaptive_avg_pool2d(grid_f, (8, 8)).flatten(2).transpose(1, 2)
        p_g = F.adaptive_avg_pool2d(grid_g, (8, 8)).flatten(2).transpose(1, 2)
        geo_tokens = torch.cat([cam_2048, torch.cat([p_f, p_g], dim=-1)], dim=1).reshape(1, s_views * 65, 2048)

        raw_shape = list(geo_tokens.shape)
        norm_val = float(geo_tokens.float().norm(dim=-1).mean().item())
        pooled = geo_tokens.float().mean(dim=1)[0]

    proj_meta = _project_and_score_slot("geo3d", geo_tokens, dev)

    del sd
    if dev.startswith("cuda"):
        torch.cuda.empty_cache()

    return {
        "ok": True,
        "slot": "geo3d",
        "device": dev,
        "weights_source": weights_src,
        "views_encoded": s_views,
        "raw_shape": raw_shape,
        **proj_meta,
        "mean_token_norm": round(norm_val, 3),
        "pooled_head8": [round(float(x), 4) for x in pooled[:8].tolist()],
        "elapsed_s": round(time.time() - t0, 2),
    }


def _encode_and_forecast_telemetry_torch(
    series: list[float],
    device: str,
    horizon: int = 16,
) -> dict[str, Any]:
    """Run real Chronos-Bolt-Base T5 encoder (d=768 -> 2048) + zero-shot p10/p50/p90 forecast."""
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file
    from transformers import T5Config, T5ForConditionalGeneration

    dev = validate_device(device)
    slot_dir = SLOT_SPECS["telemetry"]["nvme_dir"]
    wpath = slot_dir / "model.safetensors"
    if not wpath.is_file():
        raise FileNotFoundError("Slot 4 telemetry weights not extracted yet — run --extract-all")

    clean_vals = [float(v) for v in series if isinstance(v, (int, float)) and math.isfinite(float(v))]
    if len(clean_vals) < 4:
        raise ValueError("Telemetry series requires at least 4 finite numeric points")
    clean_vals = clean_vals[-2048:]

    t0 = time.time()
    cfg_raw = json.loads((slot_dir / "config.json").read_text())
    patch_size = int(cfg_raw.get("chronos_config", {}).get("input_patch_size", 16))
    pred_len = int(cfg_raw.get("chronos_config", {}).get("prediction_length", 64))
    quantiles = list(cfg_raw.get("chronos_config", {}).get("quantiles", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]))
    horizon = max(1, min(pred_len, int(horizon)))

    sd = load_file(str(wpath), device="cpu")
    t5_cfg = T5Config.from_pretrained(str(slot_dir), local_files_only=True)
    t5 = T5ForConditionalGeneration(t5_cfg)
    t5_sd = {k: v for k, v in sd.items() if k.startswith(("shared.", "encoder.", "decoder."))}
    t5.load_state_dict(t5_sd, strict=False)
    t5 = t5.to(device=dev, dtype=torch.bfloat16).eval()

    # Instance normalization (mean/std) matching Chronos-Bolt
    x_raw = torch.tensor(clean_vals, dtype=torch.float32)
    loc = float(x_raw.mean().item())
    scale = float(x_raw.std(unbiased=False).item())
    if scale < 1e-5:
        scale = 1.0
    x_norm = (x_raw - loc) / scale

    # Left-pad to multiple of patch_size=16 with mask
    rem = len(x_norm) % patch_size
    pad_n = (patch_size - rem) % patch_size
    if pad_n > 0:
        vals_pad = torch.cat([torch.zeros(pad_n), x_norm])
        mask_pad = torch.cat([torch.zeros(pad_n), torch.ones(len(x_norm))])
    else:
        vals_pad = x_norm
        mask_pad = torch.ones(len(x_norm))

    patches_v = vals_pad.reshape(1, -1, patch_size)
    patches_m = mask_pad.reshape(1, -1, patch_size)
    patch_in = torch.cat([patches_v, patches_m], dim=-1).to(device=dev, dtype=torch.bfloat16)  # [1, N_p, 32]

    def _res_block(inp: torch.Tensor, prefix: str) -> torch.Tensor:
        h = F.relu(F.linear(inp, sd[f"{prefix}.hidden_layer.weight"].to(inp), sd[f"{prefix}.hidden_layer.bias"].to(inp)))
        out = F.linear(h, sd[f"{prefix}.output_layer.weight"].to(inp), sd[f"{prefix}.output_layer.bias"].to(inp))
        res = F.linear(inp, sd[f"{prefix}.residual_layer.weight"].to(inp), sd[f"{prefix}.residual_layer.bias"].to(inp))
        return out + res

    with torch.no_grad():
        emb = _res_block(patch_in, "input_patch_embedding")  # [1, N_p, 768]
        reg_emb = t5.shared(torch.tensor([[1]], device=dev))
        enc_in = torch.cat([emb, reg_emb], dim=1)  # [1, N_p + 1, 768]
        enc_out = t5.encoder(inputs_embeds=enc_in).last_hidden_state  # [1, N_p + 1, 768]
        raw_shape = list(enc_out.shape)
        norm_val = float(enc_out.float().norm(dim=-1).mean().item())
        pooled = enc_out.float().mean(dim=1)[0]

        # Single-step Chronos-Bolt decoder -> 9 quantiles x 64 future steps
        dec_in = t5.shared(torch.tensor([[0]], device=dev))
        dec_out = t5.decoder(inputs_embeds=dec_in, encoder_hidden_states=enc_out).last_hidden_state[:, 0, :]  # [1, 768]
        q_raw = _res_block(dec_out, "output_patch_embedding").float().reshape(len(quantiles), pred_len)
        q_pred = q_raw * scale + loc  # denormalize

        idx10 = quantiles.index(0.1) if 0.1 in quantiles else 0
        idx50 = quantiles.index(0.5) if 0.5 in quantiles else len(quantiles) // 2
        idx90 = quantiles.index(0.9) if 0.9 in quantiles else len(quantiles) - 1
        p10 = [round(float(v), 4) for v in q_pred[idx10, :horizon].tolist()]
        p50 = [round(float(v), 4) for v in q_pred[idx50, :horizon].tolist()]
        p90 = [round(float(v), 4) for v in q_pred[idx90, :horizon].tolist()]

    proj_meta = _project_and_score_slot("telemetry", enc_out, dev)

    del t5, sd
    if dev.startswith("cuda"):
        torch.cuda.empty_cache()

    return {
        "ok": True,
        "slot": "telemetry",
        "device": dev,
        "input_points": len(clean_vals),
        "horizon": horizon,
        "raw_shape": raw_shape,
        **proj_meta,
        "mean_token_norm": round(norm_val, 3),
        "pooled_head8": [round(float(x), 4) for x in pooled[:8].tolist()],
        "forecast": {"p10": p10, "p50": p50, "p90": p90},
        "elapsed_s": round(time.time() - t0, 2),
    }


def _encode_pose_slot_torch(media_path: Path, device: str) -> dict[str, Any]:
    """Run real Sapiens-Pose-0.3B 24L ViT-L/16 backbone (1024 -> 2048) on GPU-0."""
    import numpy as np
    from PIL import Image
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file

    dev = validate_device(device)
    slot_dir = SLOT_SPECS["pose"]["nvme_dir"]
    wpath = slot_dir / "model.safetensors"
    if not wpath.is_file():
        raise FileNotFoundError("Slot 5 pose weights not extracted yet — run --extract-all")

    t0 = time.time()
    sd, weights_src = _load_slot_state_dict("pose")
    if media_path.suffix.lower() in (".mp4", ".webm", ".mov", ".mkv"):
        with tempfile.TemporaryDirectory(prefix="cereomni_pose_") as td:
            f1 = Path(td) / "p0.jpg"
            subprocess.run(["ffmpeg", "-y", "-i", str(media_path), "-frames:v", "1", "-vf", "scale=768:1024", str(f1)], check=True, capture_output=True, timeout=20)
            im = Image.open(f1).convert("RGB")
    else:
        im = Image.open(media_path).convert("RGB").resize((768, 1024))

    mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
    std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
    arr = (np.asarray(im, dtype=np.float32) - mean) / std
    px = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=dev, dtype=torch.bfloat16)  # [1, 3, 1024, 768]

    with torch.no_grad():
        x = F.conv2d(px, sd["patch_embed.projection.weight"].to(px), sd["patch_embed.projection.bias"].to(px), stride=16)
        x = x.flatten(2).transpose(1, 2)  # [1, 3072, 1024]
        x = x + sd["pos_embed"].to(x)
        for i in range(24):
            p = f"layers.{i}"
            h = F.layer_norm(x, (1024,), sd[f"{p}.ln1.weight"].to(x), sd[f"{p}.ln1.bias"].to(x), eps=1e-6)
            qkv = F.linear(h, sd[f"{p}.attn.qkv.weight"].to(x), sd[f"{p}.attn.qkv.bias"].to(x))
            b, n, _ = qkv.shape
            qkv = qkv.reshape(b, n, 3, 16, 64).permute(2, 0, 3, 1, 4)
            attn = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2]).transpose(1, 2).reshape(b, n, 1024)
            x = x + F.linear(attn, sd[f"{p}.attn.proj.weight"].to(x), sd[f"{p}.attn.proj.bias"].to(x))
            h2 = F.layer_norm(x, (1024,), sd[f"{p}.ln2.weight"].to(x), sd[f"{p}.ln2.bias"].to(x), eps=1e-6)
            m = F.gelu(F.linear(h2, sd[f"{p}.ffn.layers.0.0.weight"].to(x), sd[f"{p}.ffn.layers.0.0.bias"].to(x)))
            x = x + F.linear(m, sd[f"{p}.ffn.layers.1.weight"].to(x), sd[f"{p}.ffn.layers.1.bias"].to(x))
        x = F.layer_norm(x, (1024,), sd["ln1.weight"].to(x), sd["ln1.bias"].to(x), eps=1e-6)
        # Pool 64x48 spatial grid -> 8x6 (48 body/face pose tokens)
        grid = x.transpose(1, 2).reshape(1, 1024, 64, 48)
        pose_toks = F.adaptive_avg_pool2d(grid, (8, 6)).flatten(2).transpose(1, 2)  # [1, 48, 1024]
        raw_shape = list(pose_toks.shape)
        norm_val = float(pose_toks.float().norm(dim=-1).mean().item())
        pooled = pose_toks.float().mean(dim=1)[0]

    proj_meta = _project_and_score_slot("pose", pose_toks, dev)

    del sd
    if dev.startswith("cuda"):
        torch.cuda.empty_cache()

    return {
        "ok": True,
        "slot": "pose",
        "device": dev,
        "weights_source": weights_src,
        "raw_shape": raw_shape,
        **proj_meta,
        "mean_token_norm": round(norm_val, 3),
        "pooled_head8": [round(float(v), 4) for v in pooled[:8].tolist()],
        "elapsed_s": round(time.time() - t0, 2),
    }


def _encode_mask_slot_torch(media_path: Path, device: str) -> dict[str, Any]:
    """Run real SAM 2.1 Hiera-Small FPN vision encoder (256 -> 2048) on GPU-0."""
    from PIL import Image
    import torch
    import torch.nn.functional as F
    from transformers import Sam2Model, Sam2Processor

    dev = validate_device(device)
    slot_dir = SLOT_SPECS["mask"]["nvme_dir"]
    if not (slot_dir / "model.safetensors").is_file():
        raise FileNotFoundError("Slot 6 mask weights not extracted yet — run --extract-all")

    t0 = time.time()
    if media_path.suffix.lower() in (".mp4", ".webm", ".mov", ".mkv"):
        with tempfile.TemporaryDirectory(prefix="cereomni_sam_") as td:
            f1 = Path(td) / "s0.jpg"
            subprocess.run(["ffmpeg", "-y", "-i", str(media_path), "-frames:v", "1", str(f1)], check=True, capture_output=True, timeout=20)
            im = Image.open(f1).convert("RGB")
    else:
        im = Image.open(media_path).convert("RGB")

    proc = Sam2Processor.from_pretrained(str(slot_dir), local_files_only=True)
    model = Sam2Model.from_pretrained(str(slot_dir), local_files_only=True, dtype=torch.bfloat16).to(dev).eval()
    inputs = proc(images=im, return_tensors="pt")
    px = inputs["pixel_values"].to(device=dev, dtype=torch.bfloat16)

    with torch.no_grad():
        v_out = model.vision_encoder(px)
        # Last FPN feature map: [1, 256, 64, 64] -> pool to 8x8 (64 mask-grounded tokens)
        fmap = v_out.fpn_hidden_states[-1]
        if fmap.ndim == 4 and fmap.shape[1] != 256 and fmap.shape[-1] == 256:
            fmap = fmap.permute(0, 3, 1, 2)
        mask_toks = F.adaptive_avg_pool2d(fmap, (8, 8)).flatten(2).transpose(1, 2)  # [1, 64, 256]
        raw_shape = list(mask_toks.shape)
        norm_val = float(mask_toks.float().norm(dim=-1).mean().item())
        pooled = mask_toks.float().mean(dim=1)[0]

    proj_meta = _project_and_score_slot("mask", mask_toks, dev)

    del model
    if dev.startswith("cuda"):
        torch.cuda.empty_cache()

    return {
        "ok": True,
        "slot": "mask",
        "device": dev,
        "raw_shape": raw_shape,
        **proj_meta,
        "mean_token_norm": round(norm_val, 3),
        "pooled_head8": [round(float(v), 4) for v in pooled[:8].tolist()],
        "elapsed_s": round(time.time() - t0, 2),
    }


def _encode_tabular_slot_torch(
    rows: list[list[float]],
    device: str,
    task: str = "clf",
) -> dict[str, Any]:
    """Run real TabPFN-v2 12L dual-axis (between-features + between-items) transformer (192 -> 2048)."""
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file

    dev = validate_device(device)
    slot_dir = SLOT_SPECS["tabular"]["nvme_dir"]
    clean_task = "reg" if str(task or "clf").strip().lower().startswith("reg") else "clf"
    wpath = slot_dir / ("reg.safetensors" if clean_task == "reg" else "clf.safetensors")
    if not wpath.is_file():
        raise FileNotFoundError(f"Slot 7 tabular ({clean_task}) weights not extracted yet — run --extract-all")

    if not isinstance(rows, list) or len(rows) < 2:
        raise ValueError("Tabular slot requires 'rows' with at least 2 numeric rows")
    n_cols = max((len(r) for r in rows if isinstance(r, list)), default=0)
    if n_cols < 1:
        raise ValueError("Tabular rows must have at least 1 feature column")

    t0 = time.time()
    sd = load_file(str(wpath), device="cpu")
    mat = torch.zeros((min(len(rows), 256), min(n_cols, 84)), dtype=torch.float32)
    nan_mask = torch.zeros_like(mat)
    for ri, row in enumerate(rows[: mat.shape[0]]):
        for ci in range(mat.shape[1]):
            val = row[ci] if (isinstance(row, list) and ci < len(row)) else None
            if isinstance(val, (int, float)) and math.isfinite(float(val)):
                mat[ri, ci] = float(val)
            else:
                nan_mask[ri, ci] = 1.0

    # Column-wise standardization
    col_mean = mat.mean(dim=0, keepdim=True)
    col_std = mat.std(dim=0, unbiased=False, keepdim=True).clamp(min=1e-5)
    mat_n = (mat - col_mean) / col_std

    # Group features in pairs (features_per_group=2 -> 2 vals + 2 nan flags = 4 -> Linear(4, 192))
    if mat_n.shape[1] % 2 == 1:
        mat_n = torch.cat([mat_n, torch.zeros((mat_n.shape[0], 1))], dim=1)
        nan_mask = torch.cat([nan_mask, torch.ones((nan_mask.shape[0], 1))], dim=1)
    n_rows, padded_cols = mat_n.shape
    n_groups = padded_cols // 2
    g_vals = mat_n.reshape(n_rows, n_groups, 2)
    g_nans = nan_mask.reshape(n_rows, n_groups, 2)
    x_in = torch.cat([g_vals, g_nans], dim=-1).to(device=dev, dtype=torch.bfloat16)  # [R, G, 4]

    def _dual_attn(x: torch.Tensor, w_qkv: torch.Tensor, w_out: torch.Tensor) -> torch.Tensor:
        # w_qkv: [3, 6, 32, 192], w_out: [6, 32, 192]
        b, s, d = x.shape
        qkv = torch.einsum("bsd,khcd->kbhs c".replace(" ", ""), x, w_qkv)  # [3, B, 6, S, 32]
        out = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])  # [B, 6, S, 32]
        return torch.einsum("bhsc,hcd->bsd", out, w_out)

    with torch.no_grad():
        x = F.linear(x_in, sd["encoder.5.layer.weight"].to(x_in))  # [R, G, 192]
        # Deterministic feature-group positional embedding via pretrained subspace projection (48 -> 192)
        gen = torch.Generator(device="cpu").manual_seed(42)
        f_sub = torch.randn((n_groups, 48), generator=gen).to(x)
        f_pos = F.linear(
            f_sub,
            sd["feature_positional_embedding_embeddings.weight"].to(x),
            sd["feature_positional_embedding_embeddings.bias"].to(x),
        ).unsqueeze(0)  # [1, G, 192]
        x = x + f_pos

        for i in range(12):
            p = f"transformer_encoder.layers.{i}"
            # 1) Attention between features (within each row)
            x = x + _dual_attn(x, sd[f"{p}.self_attn_between_features._w_qkv"].to(x), sd[f"{p}.self_attn_between_features._w_out"].to(x))
            x = F.layer_norm(x, (192,), eps=1e-5)
            # 2) Attention between items/rows (within each feature group)
            xt = x.transpose(0, 1)  # [G, R, 192]
            xt = xt + _dual_attn(xt, sd[f"{p}.self_attn_between_items._w_qkv"].to(x), sd[f"{p}.self_attn_between_items._w_out"].to(x))
            x = F.layer_norm(xt.transpose(0, 1), (192,), eps=1e-5)
            # 3) MLP (192 -> 768 -> 192)
            m = F.gelu(F.linear(x, sd[f"{p}.mlp.linear1.weight"].to(x)))
            x = F.layer_norm(x + F.linear(m, sd[f"{p}.mlp.linear2.weight"].to(x)), (192,), eps=1e-5)

        # Row-level tabular tokens: [1, R, 192]
        row_toks = x.mean(dim=1).unsqueeze(0)
        raw_shape = list(row_toks.shape)
        norm_val = float(row_toks.float().norm(dim=-1).mean().item())
        pooled = row_toks.float().mean(dim=1)[0]

        # Standard TabPFN decoder summary on last row
        dec_h = F.gelu(F.linear(row_toks[0, -1], sd["decoder_dict.standard.0.weight"].to(x), sd["decoder_dict.standard.0.bias"].to(x)))
        logits = F.linear(dec_h, sd["decoder_dict.standard.2.weight"].to(x), sd["decoder_dict.standard.2.bias"].to(x)).float()
        if clean_task == "clf":
            probs = torch.softmax(logits, dim=-1)
            head_out = {"task": "clf", "top3_class_probs": [round(float(v), 4) for v in probs[:3].tolist()]}
        else:
            probs = torch.softmax(logits, dim=-1)
            borders = sd["criterion.borders"].float().to(probs.device)
            mids = 0.5 * (borders[:-1] + borders[1:])
            pred_norm = float((probs * mids).sum().item())
            head_out = {"task": "reg", "pred_normalized_z": round(pred_norm, 4)}

    proj_meta = _project_and_score_slot("tabular", row_toks, dev)

    del sd
    if dev.startswith("cuda"):
        torch.cuda.empty_cache()

    return {
        "ok": True,
        "slot": "tabular",
        "task": clean_task,
        "device": dev,
        "rows_encoded": n_rows,
        "cols_encoded": mat.shape[1],
        "raw_shape": raw_shape,
        **proj_meta,
        "mean_token_norm": round(norm_val, 3),
        "pooled_head8": [round(float(v), 4) for v in pooled[:8].tolist()],
        "decoder_summary": head_out,
        "elapsed_s": round(time.time() - t0, 2),
    }


def _classify_adv_mood(arousal: float, dominance: float, valence: float) -> str:
    """Map continuous audEERING Arousal/Dominance/Valence (0..1) to an interpretable vocal mood."""
    if valence < 0.42:
        if arousal >= 0.56:
            return "angry_or_frustrated" if dominance >= 0.50 else "anxious_or_stressed"
        return "sad_or_discouraged"
    if valence >= 0.58:
        if arousal >= 0.56:
            return "excited_or_joyful"
        return "warm_calm_content"
    return "energetic_focused" if arousal >= 0.58 else "calm_neutral"


def _encode_ocr_slot_torch(media_path: Path, device: str, *, extract_text: bool = False, max_new_tokens: int = 160) -> dict[str, Any]:
    """Run real GOT-OCR-2.0 vision_tower + projector (1024 -> 2048) + optional live OCR text extraction."""
    from PIL import Image
    import torch
    import torch.nn.functional as F
    from transformers import AutoProcessor, GotOcr2ForConditionalGeneration

    dev = validate_device(device)
    slot_dir = SLOT_SPECS["ocr"]["nvme_dir"]
    if not (slot_dir / "model.safetensors").is_file():
        raise FileNotFoundError("Slot 8 ocr weights not extracted yet — run --extract-all")

    t0 = time.time()
    if media_path.suffix.lower() in (".mp4", ".webm", ".mov", ".mkv"):
        with tempfile.TemporaryDirectory(prefix="cereomni_ocr_") as td:
            f1 = Path(td) / "o0.jpg"
            subprocess.run(["ffmpeg", "-y", "-i", str(media_path), "-frames:v", "1", str(f1)], check=True, capture_output=True, timeout=20)
            im = Image.open(f1).convert("RGB")
    else:
        im = Image.open(media_path).convert("RGB")

    proc = AutoProcessor.from_pretrained(str(slot_dir), local_files_only=True)
    model = GotOcr2ForConditionalGeneration.from_pretrained(str(slot_dir), local_files_only=True, dtype=torch.bfloat16).to(dev).eval()
    inputs = proc(im, return_tensors="pt")
    px = inputs["pixel_values"].to(device=dev, dtype=torch.bfloat16)

    ocr_text = ""
    with torch.no_grad():
        v_feat = model.model.vision_tower(px).last_hidden_state
        v_proj = model.model.multi_modal_projector(v_feat)  # [1, 256, 1024]
        ocr_toks = F.adaptive_avg_pool1d(v_proj.float().transpose(1, 2), 64).transpose(1, 2).to(torch.bfloat16)  # [1, 64, 1024]
        raw_shape = list(ocr_toks.shape)
        norm_val = float(ocr_toks.float().norm(dim=-1).mean().item())
        pooled = ocr_toks.float().mean(dim=1)[0]
        if extract_text:
            gen_in = {k: (v.to(device=dev, dtype=torch.bfloat16) if v.is_floating_point() else v.to(dev)) for k, v in inputs.items()}
            gen_ids = model.generate(
                **gen_in,
                do_sample=False,
                tokenizer=proc.tokenizer,
                stop_strings="<|im_end|>",
                max_new_tokens=max(16, min(384, int(max_new_tokens))),
            )
            ocr_text = proc.decode(gen_ids[0, gen_in["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    proj_meta = _project_and_score_slot("ocr", ocr_toks, dev)

    del model
    if dev.startswith("cuda"):
        torch.cuda.empty_cache()

    return {
        "ok": True,
        "slot": "ocr",
        "device": dev,
        "weights_source": "cerepack_v3_omni_bf16" if (CEREPACK_V3_SENSORY / "sensory_manifest.json").is_file() else "nvme_bf16",
        "raw_shape": raw_shape,
        **proj_meta,
        "mean_token_norm": round(norm_val, 3),
        "pooled_head8": [round(float(v), 4) for v in pooled[:8].tolist()],
        "ocr_text": ocr_text,
        "elapsed_s": round(time.time() - t0, 2),
    }


def _encode_emotion_slot_torch(media_path: Path, device: str) -> dict[str, Any]:
    """Run real audEERING wav2vec2-emotion (1024 -> 2048) + Arousal/Dominance/Valence vocal affect."""
    import soundfile as sf
    import torch
    import torch.nn.functional as F
    from transformers import Wav2Vec2Config, Wav2Vec2Model

    dev = validate_device(device)
    slot_dir = SLOT_SPECS["emotion"]["nvme_dir"]
    if not (slot_dir / "model.safetensors").is_file():
        raise FileNotFoundError("Slot 9 emotion weights not extracted yet — run --extract-all")

    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="cereomni_emo_") as td:
        wav_path = Path(td) / "e16k.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(media_path), "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", str(wav_path)],
            check=True, capture_output=True, timeout=30,
        )
        wav, sr = sf.read(str(wav_path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if len(wav) < 800:
        raise ValueError("Audio clip too short for vocal emotion analysis")
    wav = wav[: sr * 25]
    # Zero-mean unit-variance waveform normalization matching Wav2Vec2FeatureExtractor
    w_t = torch.from_numpy(wav).float()
    w_t = (w_t - w_t.mean()) / (w_t.std(unbiased=False) + 1e-7)
    w_t = w_t.unsqueeze(0).to(device=dev, dtype=torch.bfloat16)

    sd, weights_src = _load_slot_state_dict("emotion")
    cfg = Wav2Vec2Config.from_pretrained(str(slot_dir), local_files_only=True)
    w2v = Wav2Vec2Model(cfg)
    w2v_sd = {k[len("wav2vec2."):]: v for k, v in sd.items() if k.startswith("wav2vec2.")}
    w2v.load_state_dict(w2v_sd, strict=True)
    w2v = w2v.to(device=dev, dtype=torch.bfloat16).eval()

    with torch.no_grad():
        seq = w2v(w_t).last_hidden_state  # [1, T, 1024]
        pooled_1024 = seq.float().mean(dim=1)  # [1, 1024]
        # Official audEERING RegressionHead: Linear(1024,1024) -> tanh -> Linear(1024,3)
        h = torch.tanh(F.linear(
            pooled_1024,
            sd["classifier.dense.weight"].float().to(dev),
            sd["classifier.dense.bias"].float().to(dev),
        ))
        adv = F.linear(
            h,
            sd["classifier.out_proj.weight"].float().to(dev),
            sd["classifier.out_proj.bias"].float().to(dev),
        )[0].clamp(0.0, 1.0).tolist()
        arousal, dominance, valence = [round(float(x), 4) for x in adv]
        mood = _classify_adv_mood(arousal, dominance, valence)
        emo_toks = F.adaptive_avg_pool1d(seq.float().transpose(1, 2), 8).transpose(1, 2).to(torch.bfloat16)  # [1, 8, 1024]
        raw_shape = list(emo_toks.shape)
        norm_val = float(emo_toks.float().norm(dim=-1).mean().item())
        pooled = pooled_1024[0]

    proj_meta = _project_and_score_slot("emotion", emo_toks, dev)

    del w2v, sd
    if dev.startswith("cuda"):
        torch.cuda.empty_cache()

    return {
        "ok": True,
        "slot": "emotion",
        "device": dev,
        "weights_source": weights_src,
        "raw_shape": raw_shape,
        **proj_meta,
        "mean_token_norm": round(norm_val, 3),
        "pooled_head8": [round(float(v), 4) for v in pooled[:8].tolist()],
        "emotion": {
            "arousal": arousal,
            "dominance": dominance,
            "valence": valence,
            "mood": mood,
        },
        "elapsed_s": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Router-Friendly Status + Subprocess Bridges (Strict CUDA_VISIBLE_DEVICES=0)
# ---------------------------------------------------------------------------
def get_sensory_bus_status() -> dict[str, Any]:
    free_mib = _gpu0_free_mib()
    slots_info: dict[str, Any] = {}
    extracted_count = 0
    total_nvme_bytes = 0
    for name, spec in SLOT_SPECS.items():
        wpath = spec["nvme_dir"] / spec["weights_file"]
        ready = wpath.is_file()
        sz = wpath.stat().st_size if ready else 0
        if ready:
            extracted_count += 1
            total_nvme_bytes += sz
        slots_info[name] = {
            "slot_index": spec["slot_index"],
            "label": spec["label"],
            "d_in": spec["d_in"],
            "d_out": D_HIDDEN,
            "nas_present": spec["nas_dir"].is_dir(),
            "nvme_extracted": ready,
            "nvme_gb": round(sz / (1024 ** 3), 3),
            "est_vram_gb": spec["est_vram_gb"],
        }
    return {
        "ok": True,
        "schema": SCHEMA,
        "d_hidden": D_HIDDEN,
        "gpu0_free_mib": free_mib,
        "gpu1_isolated": True,
        "extracted_slots": extracted_count,
        "total_slots": len(SLOT_SPECS),
        "total_nvme_gb": round(total_nvme_bytes / (1024 ** 3), 3),
        "projectors_trained": PROJECTORS_CKPT.is_file(),
        "projectors_ckpt": str(PROJECTORS_CKPT) if PROJECTORS_CKPT.is_file() else "",
        "slots": slots_info,
    }


def run_slot_via_venv(payload: dict[str, Any], *, timeout_s: int = 120) -> dict[str, Any]:
    """Execute a live GPU-0 sensory slot request via `/opt/cere-layerb-venv/bin/python`."""
    if not VENV_PYTHON.exists():
        raise RuntimeError(f"ML venv not found: {VENV_PYTHON}")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0"}
    proc = subprocess.run(
        [str(VENV_PYTHON), str(Path(__file__).resolve()), "--rpc-json", json.dumps(payload)],
        capture_output=True, text=True, timeout=timeout_s, env=env,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError((proc.stderr or proc.stdout or "Sensory slot worker failed")[-400:])
    return json.loads(proc.stdout.strip().splitlines()[-1])


def handle_rpc_request(req: dict[str, Any]) -> dict[str, Any]:
    slot = str(req.get("slot") or "").strip().lower()
    if slot not in SLOT_SPECS:
        raise ValueError(f"Invalid slot {slot!r}; expected one of {list(SLOT_SPECS)}")
    req_dev = req.get("device")
    if req_dev is None:
        dev = "cuda:0" if _gpu0_free_mib() >= 3500 else "cpu"
    else:
        dev = validate_device(str(req_dev))

    if slot == "audio":
        p = _resolve_media_path(str(req.get("url") or req.get("path") or ""))
        return _encode_audio_slot_torch(p, dev)
    if slot == "motion":
        p = _resolve_media_path(str(req.get("url") or req.get("path") or ""))
        return _encode_motion_slot_torch(p, dev, num_frames=int(req.get("num_frames", 16)))
    if slot == "geo3d":
        urls = req.get("urls")
        if isinstance(urls, list) and urls:
            paths = [_resolve_media_path(str(u)) for u in urls[:4]]
        else:
            paths = [_resolve_media_path(str(req.get("url") or req.get("path") or ""))]
        return _encode_geo3d_slot_torch(paths, dev)
    if slot == "telemetry":
        series = req.get("series")
        if not isinstance(series, list):
            raise ValueError("telemetry slot requires numeric list 'series'")
        return _encode_and_forecast_telemetry_torch(series, dev, horizon=int(req.get("horizon", 16)))
    if slot == "pose":
        p = _resolve_media_path(str(req.get("url") or req.get("path") or ""))
        return _encode_pose_slot_torch(p, dev)
    if slot == "mask":
        p = _resolve_media_path(str(req.get("url") or req.get("path") or ""))
        return _encode_mask_slot_torch(p, dev)
    if slot == "tabular":
        rows = req.get("rows")
        if not isinstance(rows, list):
            raise ValueError("tabular slot requires 2D numeric list 'rows'")
        return _encode_tabular_slot_torch(rows, dev, task=str(req.get("task") or "clf"))
    if slot == "ocr":
        p = _resolve_media_path(str(req.get("url") or req.get("path") or ""))
        return _encode_ocr_slot_torch(
            p, dev,
            extract_text=bool(req.get("extract_text", False)),
            max_new_tokens=int(req.get("max_new_tokens", 160)),
        )
    if slot == "emotion":
        p = _resolve_media_path(str(req.get("url") or req.get("path") or ""))
        return _encode_emotion_slot_torch(p, dev)
    raise ValueError(f"Unhandled slot: {slot}")


# ---------------------------------------------------------------------------
# Hermetic Self-Test (WrongAcc == 0) + Live 4-Slot GPU-0 Smoke Test
# ---------------------------------------------------------------------------
def run_self_test() -> dict[str, Any]:
    import torch

    wrong_acc = 0
    checks: dict[str, bool] = {}

    # 1. Hard GPU-1, frozen-baseline, holdout, and path traversal refusals
    g1_ok = base_ok = hold_ok = trav_ok = False
    try:
        validate_device("cuda:1")
    except SensorySafetyError:
        g1_ok = True
    try:
        assert_safe_path("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json")
    except SensorySafetyError:
        base_ok = True
    try:
        assert_safe_path("/tmp/holdout_b_eval.jsonl")
    except SensorySafetyError:
        hold_ok = True
    try:
        _resolve_media_path("/v1/media/files/../../etc/passwd")
    except SensorySafetyError:
        trav_ok = True
    checks["safety_guards_refused"] = g1_ok and base_ok and hold_ok and trav_ok
    if not checks["safety_guards_refused"]:
        wrong_acc += 1

    # 2. All 9 projectors shape check -> exact d_hidden=2048 + learnable boundary tokens
    _, BusCls = build_sensory_bus_modules()
    torch.manual_seed(2048)
    bus = BusCls(d_hidden=D_HIDDEN).eval()
    raw_feats = {
        "audio": torch.randn(2, 12, 3584),
        "motion": torch.randn(2, 16, 1024),
        "geo3d": torch.randn(2, 65, 2048),
        "telemetry": torch.randn(2, 8, 768),
        "pose": torch.randn(2, 48, 1024),
        "mask": torch.randn(2, 64, 256),
        "tabular": torch.randn(2, 10, 192),
        "ocr": torch.randn(2, 64, 1024),
        "emotion": torch.randn(2, 8, 1024),
    }
    prefix, spans = bus.build_multimodal_prefix(raw_feats)
    expected_toks = (12 + 2) + (16 + 2) + (65 + 2) + (8 + 2) + (48 + 2) + (64 + 2) + (10 + 2) + (64 + 2) + (8 + 2)
    checks["all_9_slots_project_to_2048"] = (
        prefix is not None
        and list(prefix.shape) == [2, expected_toks, D_HIDDEN]
        and len(spans) == 9
        and torch.isfinite(prefix).all().item()
    )
    if not checks["all_9_slots_project_to_2048"]:
        wrong_acc += 1

    # 3. Exact zero-drift bypass when inactive AND at zero-init gate
    h_base = torch.randn(2, 10, D_HIDDEN)
    h_bypass, meta_bypass = bus.fuse_into_hidden(h_base, {})
    drift_bypass = float((h_bypass - h_base).abs().max().item())
    h_init, meta_init = bus.fuse_into_hidden(h_base, raw_feats)
    drift_init = float((h_init - h_base).abs().max().item())
    checks["zero_drift_bypass_and_init"] = (
        drift_bypass == 0.0
        and meta_bypass["bypassed"] is True
        and drift_init == 0.0
        and len(meta_init["active_slots"]) == 9
    )
    if not checks["zero_drift_bypass_and_init"]:
        wrong_acc += 1

    # 4. Non-zero gate activates smoothly + integrates directly with Qwen4CereWorldGraftMoE shape [B, T, 2048]
    with torch.no_grad():
        for p in bus.projectors.values():
            p.residual_gate.fill_(0.25)
    h_active, meta_active = bus.fuse_into_hidden(h_base, raw_feats)
    active_delta = float((h_active - h_base).abs().max().item())
    checks["active_slot_fusion_and_graft_compat"] = (
        active_delta > 1e-4
        and list(h_active.shape) == [2, 10, D_HIDDEN]
        and torch.isfinite(h_active).all().item()
    )
    if not checks["active_slot_fusion_and_graft_compat"]:
        wrong_acc += 1

    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "param_counts": bus.parameter_summary(),
        "drift_bypass": drift_bypass,
        "drift_zero_init": drift_init,
        "active_delta_max": round(active_delta, 5),
        "checks": checks,
    }


def run_gpu0_live_smoke() -> dict[str, Any]:
    """Run all 7 real NVMe encoders live on GPU-0 (`cuda:0`)."""
    dev = "cuda:0" if _gpu0_free_mib() >= 4000 else "cpu"
    aud_file = MEDIA_ROOT / "cereworld_cinema_neon_horizon_musicgen_20261211T153445Z.mp4"
    vid_file = MEDIA_ROOT / "melete_closeup_talking.mp4"
    img_file = MEDIA_ROOT / "omnisurface_audit_fixed_desktop_mobile.png"
    sample_series = [48.1, 48.4, 49.0, 49.6, 50.2, 51.1, 51.8, 52.4, 53.0, 53.7, 54.2, 55.1, 55.8, 56.3, 57.0, 57.6,
                     58.1, 58.9, 59.4, 60.0, 60.5, 61.1, 61.7, 62.2, 62.8, 63.4, 64.0, 64.5, 65.1, 65.8, 66.2, 66.9]
    sample_rows = [
        [120.5, 1.0, 42.0, 0.95],
        [45.0, 2.0, 12.0, 0.88],
        [310.0, 1.0, 95.0, 0.72],
        [18.5, 3.0, 5.0, 0.99],
        [215.0, 2.0, 60.0, 0.81],
    ]
    out = {
        "schema": SCHEMA,
        "device": dev,
        "gpu0_free_mib_before": _gpu0_free_mib(),
        "slot1_audio": _encode_audio_slot_torch(aud_file, dev),
        "slot2_motion": _encode_motion_slot_torch(vid_file, dev, num_frames=16),
        "slot3_geo3d": _encode_geo3d_slot_torch([img_file], dev),
        "slot4_telemetry": _encode_and_forecast_telemetry_torch(sample_series, dev, horizon=8),
        "slot5_pose": _encode_pose_slot_torch(vid_file, dev),
        "slot6_mask": _encode_mask_slot_torch(img_file, dev),
        "slot7_tabular_clf": _encode_tabular_slot_torch(sample_rows, dev, task="clf"),
        "slot7_tabular_reg": _encode_tabular_slot_torch(sample_rows, dev, task="reg"),
        "slot8_ocr": _encode_ocr_slot_torch(img_file, dev, extract_text=True, max_new_tokens=64),
        "slot9_emotion": _encode_emotion_slot_torch(vid_file, dev),
        "gpu0_free_mib_after": _gpu0_free_mib(),
    }
    keys = (
        "slot1_audio", "slot2_motion", "slot3_geo3d", "slot4_telemetry",
        "slot5_pose", "slot6_mask", "slot7_tabular_clf", "slot7_tabular_reg",
        "slot8_ocr", "slot9_emotion",
    )
    out["all_9_slots_ok"] = all(out[k].get("ok") for k in keys)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="CereOmni 4-Slot Sensory Bus (Qwen4-35B-A3B + CereWorld d=2048)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--extract-all", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--smoke-gpu0", action="store_true")
    ap.add_argument("--rpc-json", type=str, default="")
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.status:
        print(json.dumps(get_sensory_bus_status(), indent=2))
        return 0
    if args.extract_all:
        print(json.dumps(extract_all_slots(force=args.force), indent=2))
        return 0
    if args.smoke_gpu0:
        res = run_gpu0_live_smoke()
        print(json.dumps(res, indent=2))
        return 0 if res.get("all_9_slots_ok") else 1
    if args.rpc_json:
        req = json.loads(args.rpc_json)
        print(json.dumps(handle_rpc_request(req)))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
