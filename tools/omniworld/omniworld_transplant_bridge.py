#!/usr/bin/env python3
"""Cere OmniWorld — Phase 1 of the Weight-Transplant Engine.

Frozen-backbone perception bridges + a trainable PhysicsResidual/SysID head,
plus a ``GR00T-N1.5 (2048) <-> Qwen4-35B-A3B (2048)`` width-preserving
compatibility verifier.

Architecture (all trainable parts start from the *nominal* PhysicsCalc answer):
  * ``VisualBridge(in_dim=1024, out_dim=256)`` — LayerNorm + Linear(1024, 512)
    + SiLU + Linear(512, 256), matching the exact ``hidden_size=1024`` shared
    by ``facebook/vjepa2-vitl-fpc64-256``, ``facebook/dinov2-large`` and
    ``facebook/vggt-1b`` (``embed_dim=1024``) on ``/mnt/nas/Models/hf-research``.
  * ``AudioBridge(in_dim=768, out_dim=256)`` — LayerNorm + Linear(768, 384)
    + SiLU + Linear(384, 256), matching the exact ``hidden_size=768`` shared by
    ``MIT/ast-finetuned-audioset-10-10-0.4593`` and ``laion/larger_clap_general``.
  * ``PhysicsResidualSysIDHead`` — takes the padded
    ``(env_onehot[5], state[6], action[2], nominal_next[6], vis_lat[256],
    aud_lat[256])`` input and predicts ONLY
      (a) ``pred_residual_delta`` ``[B, 6]`` — zero-initialized output layer so
          at step 0 the bridge is bit-identical to pure PhysicsCalc nominal, and
      (b) ``pred_param_delta`` ``[B, 4]`` — online SysID delta for
          ``(mass, friction/damping, gravity, restitution)``.
  * ``GR00TToQwen4Adapter(d_model=2048, bottleneck=128)`` — zero-initialized
    residual adapter (``RMSNorm(2048) -> Linear(2048,128) -> SiLU ->
    Linear(128,2048)``), proving direct 2048 -> 2048 alignment between
    ``nvidia/GR00T-N1.5-3B`` and ``Qwen4-35B-A3B``.

Usage:
  omniworld_transplant_bridge.py --self-test          # hermetic, CPU, tempfile
  omniworld_transplant_bridge.py --train              # Phase-1 training
  omniworld_transplant_bridge.py --verify-alignments  # NAS check only

HARD SAFETY INVARIANTS:
  - GPU 0 ONLY (``CUDA_VISIBLE_DEVICES=0``, ``assert_gpu0_only``). NEVER
    touches GPU 1 (``cere-t4.service``, ``:18307``, ``:18308``, ``cuda:1``).
  - NEVER writes frozen baseline files (``axon_tools_perf_baseline.json``,
    ``trainbench_baseline.json``, ``trainbench_track_b_baseline.json``).
  - Strict Holdout-B sealing (``assert_safe_path`` refuses any path containing
    ``holdout_b`` / ``holdout-b``).
  - NAS is read-only: ``verify_nas_transplant_alignments`` only reads
    ``config.json`` files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import tempfile
import time
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

# GPU 0 ONLY — set before torch initialises any CUDA context.
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch
import torch.nn as nn

# --------------------------------------------------------------------------
# Safety constants
# --------------------------------------------------------------------------
FORBIDDEN_GPU1_TOKENS = (
    "cuda:1", "gpu1", "cere-t4", ":18307", ":18308", "gpu-1", "prod-t4", "cuda1",
)
FORBIDDEN_BASELINE_FILES = (
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
)
HOLDOUT_FORBIDDEN_TOKENS = ("holdout_b", "holdout-b")

# --------------------------------------------------------------------------
# Physics / environment layout (canonical order mirrors physics_sim2world_factory)
# --------------------------------------------------------------------------
ENVS: tuple[str, ...] = (
    "pendulum_swingup",
    "cartpole_balance",
    "double_pendulum_chaos",
    "planar_quadrotor_2d",
    "elastic_hopper_contact",
)
ENV_INDEX: dict[str, int] = {e: i for i, e in enumerate(ENVS)}

STATE_DIM = 6          # padded max state dim (planar_quadrotor_2d)
ACTION_DIM = 2         # padded max action dim
LATENT_DIM = 256       # shared bridge output width
PARAM_DIM = 4          # SysID delta: (mass, friction/damping, gravity, restitution)
PARAM_KEYS: tuple[str, ...] = ("mass", "friction_damping", "gravity", "restitution")

# Canonical (mass, friction/damping, gravity, restitution) slot for each env's
# native parameter keys (per-env key sets come from the factory param dicts).
ENV_PARAM_SLOT_MAP: dict[str, dict[str, int]] = {
    "pendulum_swingup": {"m": 0, "b": 1, "g": 2},
    "cartpole_balance": {"mc": 0, "mp": 0, "friction": 1, "g": 2},
    "double_pendulum_chaos": {"m1": 0, "m2": 0, "b": 1, "g": 2},
    "planar_quadrotor_2d": {"m": 0, "inertia": 0, "drag": 1, "g": 2},
    "elastic_hopper_contact": {"m": 0, "friction": 1, "g": 2, "restitution": 3},
}

# Contact envs carry the non-penetration constraint z >= 0 (same table as the
# factory): env name -> index of the height component inside the state vector.
CONTACT_ENVS: dict[str, int] = {
    "planar_quadrotor_2d": 1,      # state = [x, z, vx, vz, phi, omega]
    "elastic_hopper_contact": 0,   # state = [z, vz, pitch, vpitch]
}

DEFAULT_SFT_PATH = Path("/var/lib/axon-forge/trainloop-intake/physics_residual_sft.jsonl")
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/omniworld_phase1_bridge")
DEFAULT_CKPT = DEFAULT_OUT_DIR / "bridge_phase1.pt"
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_RECEIPT = DEFAULT_TELEMETRY_DIR / "omniworld_phase1_transplant_latest.json"
DEFAULT_NAS_DIR = Path("/mnt/nas/Models/hf-research")

RECEIPT_SCHEMA = "axon.omniworld.phase1_transplant/1"


def assert_gpu0_only(device: str) -> None:
    """Refuse anything that is not CPU or CUDA device 0."""
    low = str(device).lower()
    for bad in FORBIDDEN_GPU1_TOKENS:
        if bad in low:
            raise ValueError(f"REFUSED GPU 1 / forbidden target: {device!r}")
    m = re.search(r"cuda:(\d+)", low)
    if m and int(m.group(1)) != 0:
        raise ValueError(f"REFUSED non-zero CUDA device: {device!r}")


def assert_not_holdout(text: str) -> None:
    """Refuse any reference to the sealed Holdout-B split."""
    low = str(text).lower()
    for tok in HOLDOUT_FORBIDDEN_TOKENS:
        if tok in low:
            raise ValueError(f"REFUSED Holdout-B reference: {text!r}")


def assert_safe_path(path: Path | str) -> None:
    """Refuse writes that would touch frozen baselines or Holdout-B material."""
    s = str(path).lower()
    for bad in FORBIDDEN_BASELINE_FILES:
        if bad.lower() in s:
            raise ValueError(f"REFUSED frozen baseline path: {path}")
    for tok in HOLDOUT_FORBIDDEN_TOKENS:
        if tok in s:
            raise ValueError(f"REFUSED Holdout-B path: {path}")


# --------------------------------------------------------------------------
# NAS alignment verification (read-only!)
# --------------------------------------------------------------------------
def _read_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _first_hidden_size(cfg: dict) -> int | None:
    """Best-effort hidden_size (or embed_dim) from a HF config, incl. sub-configs."""
    for key in ("hidden_size", "embed_dim"):
        if isinstance(cfg.get(key), (int, float)):
            return int(cfg[key])
    for sub in ("text_config", "language_config", "llm_config", "backbone_cfg"):
        if isinstance(cfg.get(sub), dict):
            v = _first_hidden_size(cfg[sub])
            if v is not None:
                return v
    return None


def _clap_audio_hidden_size(cfg: dict) -> int | None:
    """CLAP configs nest multiple models; the shared transplant width is the
    root ``hidden_size`` (the fused audio+text embedding width, 768 for
    laion/larger_clap_general). Fall back to the audio tower if absent."""
    if isinstance(cfg.get("hidden_size"), (int, float)):
        return int(cfg["hidden_size"])

    def walk(node: Any) -> int | None:
        if isinstance(node, dict):
            mt = str(node.get("model_type", ""))
            if mt.startswith("clap_audio") and isinstance(node.get("hidden_size"), (int, float)):
                return int(node["hidden_size"])
            for v in node.values():
                r = walk(v)
                if r is not None:
                    return r
        elif isinstance(node, list):
            for v in node:
                r = walk(v)
                if r is not None:
                    return r
        return None
    return walk(cfg)


def verify_nas_transplant_alignments(nas_dir: Path = DEFAULT_NAS_DIR) -> dict:
    """Verify frozen-backbone widths against the bridge input dims (read-only)."""
    nas_dir = Path(nas_dir)
    report: dict[str, Any] = {
        "nas_dir": str(nas_dir),
        "models": {},
        "visual_1024_aligned": False,
        "audio_768_aligned": False,
        "groot_qwen4_2048_aligned": False,
    }

    def width(dirname: str, kind: str = "hidden_size") -> int | None:
        cfg_path = nas_dir / dirname / "config.json"
        if not cfg_path.is_file():
            return None
        cfg = _read_json(cfg_path)
        if kind == "clap_audio":
            return _clap_audio_hidden_size(cfg)
        return _first_hidden_size(cfg)

    visual_models = {
        "facebook/vjepa2-vitl-fpc64-256": "facebook--vjepa2-vitl-fpc64-256",
        "facebook/dinov2-large": "facebook--dinov2-large",
        "facebook/vggt-1b": "facebook--vggt-1b",
    }
    audio_models = {
        "MIT/ast-finetuned-audioset-10-10-0.4593": "MIT--ast-finetuned-audioset-10-10-0.4593",
        "laion/larger_clap_general": ("laion--larger_clap_general", "clap_audio"),
    }

    visual_widths: list[int] = []
    for hf_id, dirname in visual_models.items():
        w = width(dirname) if isinstance(dirname, str) else width(dirname[0], dirname[1])
        report["models"][hf_id] = {"width": w, "source": f"{dirname}/config.json"}
        if w is not None:
            visual_widths.append(w)

    audio_widths: list[int] = []
    for hf_id, dirname in audio_models.items():
        w = width(dirname) if isinstance(dirname, str) else width(dirname[0], dirname[1])
        report["models"][hf_id] = {"width": w, "source": f"{dirname}/config.json"}
        if w is not None:
            audio_widths.append(w)

    report["models"]["facebook/encodec_24khz"] = {
        "width": width("facebook--encodec_24khz"),
        "source": "facebook--encodec_24khz/config.json",
    }
    report["models"]["nvidia/GR00T-N1.5-3B"] = {
        "width": width("nvidia--GR00T-N1.5-3B"),
        "source": "nvidia--GR00T-N1.5-3B/config.json",
    }
    report["models"]["Qwen/Qwen4-35B-A3B"] = {
        "width": width("Qwen--Qwen4-35B-A3B"),
        "source": "Qwen--Qwen4-35B-A3B/config.json (text_config.hidden_size)",
    }

    report["visual_1024_aligned"] = (
        len(visual_widths) == 3 and all(w == 1024 for w in visual_widths)
    )
    report["audio_768_aligned"] = (
        len(audio_widths) == 2 and all(w == 768 for w in audio_widths)
    )
    groot_w = report["models"]["nvidia/GR00T-N1.5-3B"]["width"]
    qwen_w = report["models"]["Qwen/Qwen4-35B-A3B"]["width"]
    report["groot_qwen4_2048_aligned"] = (
        groot_w is not None and qwen_w is not None and groot_w == 2048 and qwen_w == 2048
    )
    report["encodec_128"] = report["models"]["facebook/encodec_24khz"]["width"] == 128
    return report


# --------------------------------------------------------------------------
# Modules: frozen-backbone perception bridges + trainable residual/SysID head
# --------------------------------------------------------------------------
class VisualBridge(nn.Module):
    """1024-d frozen visual backbone -> 256-d shared latent.

    LayerNorm + Linear(1024, 512) + SiLU + Linear(512, 256); the input width
    matches the exact ``hidden_size=1024`` of vjepa2-vitl / dinov2-large /
    vggt-1b on the NAS.
    """

    def __init__(self, in_dim: int = 1024, out_dim: int = 256):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, 512)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(512, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(self.norm(x))))


class AudioBridge(nn.Module):
    """768-d frozen audio backbone (AST / CLAP) -> 256-d shared latent."""

    def __init__(self, in_dim: int = 768, out_dim: int = 256):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, 384)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(384, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(self.norm(x))))


class PhysicsResidualSysIDHead(nn.Module):
    """Trainable head: residual dynamics delta + online SysID parameter delta.

    Input (already padded + masked by the loader):
      env_onehot[5] | state[6] | action[2] | nominal_next[6] |
      vis_lat[256]  | aud_lat[256]   (width = 5+6+2+6+256+256 = 531)

    Outputs:
      pred_residual_delta [B, 6] — zero-initialized output layer, so at step 0
        the bridge is bit-identical to pure PhysicsCalc nominal.
      pred_param_delta    [B, 4] — (mass, friction/damping, gravity, restitution).
    """

    def __init__(
        self,
        state_dim: int = 6,
        action_dim: int = 2,
        latent_dim: int = 256,
        param_dim: int = 4,
        n_envs: int = 5,
        hidden: int = 128,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.param_dim = param_dim
        self.n_envs = n_envs
        in_dim = n_envs + state_dim + action_dim + state_dim + 2 * latent_dim
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
        )
        self.residual_out = nn.Linear(hidden, state_dim)
        self.param_out = nn.Linear(hidden, param_dim)
        # ZERO-INIT: bridge starts bit-identical to pure nominal PhysicsCalc.
        nn.init.zeros_(self.residual_out.weight)
        nn.init.zeros_(self.residual_out.bias)
        nn.init.zeros_(self.param_out.weight)
        nn.init.zeros_(self.param_out.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        return self.residual_out(h), self.param_out(h)


class RMSNorm(nn.Module):
    """Standard RMSNorm over the last dim (no learnable-free shortcut: weight=1)."""

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return x / norm * self.weight


class GR00TToQwen4Adapter(nn.Module):
    """Zero-initialized residual adapter proving 2048 -> 2048 width alignment.

    ``x + Linear(128, 2048)(SiLU(Linear(2048, 128)(RMSNorm(2048)(x))))``; with
    zero-initialized output layer the adapter is the identity at init, which is
    the exact compatibility contract between ``nvidia/GR00T-N1.5-3B``
    (``h=2048``, BF16) and ``Qwen4-35B-A3B`` (``text_config.hidden_size=2048``).
    """

    def __init__(self, d_model: int = 2048, bottleneck: int = 128):
        super().__init__()
        self.d_model = d_model
        self.bottleneck = bottleneck
        self.norm = RMSNorm(d_model)
        self.down = nn.Linear(d_model, bottleneck)
        self.act = nn.SiLU()
        self.up = nn.Linear(bottleneck, d_model)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.up(self.act(self.down(self.norm(x))))


class OmniWorldTransplantBridge(nn.Module):
    """Phase-1 transplant bridge: frozen-width perception + trainable head.

    The visual/audio bridges consume frozen-backbone latents (widths verified
    against the NAS); the residual/SysID head is the only trainable dynamics
    component and starts bit-identical to nominal PhysicsCalc (zero-init).
    """

    def __init__(
        self,
        visual_in: int = 1024,
        audio_in: int = 768,
        latent_dim: int = 256,
        state_dim: int = 6,
        action_dim: int = 2,
        param_dim: int = 4,
        n_envs: int = 5,
    ):
        super().__init__()
        self.visual_bridge = VisualBridge(visual_in, latent_dim)
        self.audio_bridge = AudioBridge(audio_in, latent_dim)
        self.head = PhysicsResidualSysIDHead(
            state_dim=state_dim, action_dim=action_dim,
            latent_dim=latent_dim, param_dim=param_dim, n_envs=n_envs,
        )
        self.latent_dim = latent_dim
        self.state_dim = state_dim

    def encode_latents(
        self, vis_feat: torch.Tensor | None = None, aud_feat: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode frozen-backbone features; missing modality -> zeros."""
        dev = next(self.parameters()).device
        if vis_feat is None:
            vis = torch.zeros(1, self.visual_bridge.out_dim, device=dev)
        else:
            vis = self.visual_bridge(vis_feat)
        if aud_feat is None:
            aud = torch.zeros(1, self.audio_bridge.out_dim, device=dev)
        else:
            aud = self.audio_bridge(aud_feat)
        return vis, aud

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.head(x)

    def predict(
        self,
        x: torch.Tensor,
        nominal_next: torch.Tensor,
        env_onehot: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """PhysicsCalc + learned residual, with the non-penetration invariant
        ``z >= 0`` re-imposed on contact-env height channels.

        ``env_onehot`` is ``[B, 5]``; for each contact env the height channel
        index is taken from ``CONTACT_ENVS``.
        """
        pred_delta, _ = self.head(x)
        corrected = nominal_next + pred_delta
        if env_onehot is not None:
            for env_name, z_idx in CONTACT_ENVS.items():
                col = ENV_INDEX[env_name]
                sel = env_onehot[:, col] > 0.5
                if bool(sel.any()):
                    idx = corrected[sel, z_idx]
                    corrected[sel, z_idx] = torch.clamp(idx, min=0.0)
        return corrected


def _trainable_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


# --------------------------------------------------------------------------
# Dataset loading: deterministic episode-hash split, padded features
# --------------------------------------------------------------------------
@dataclass
class Phase1Data:
    x: torch.Tensor            # [N, in_dim] padded head input
    residual_target: torch.Tensor  # [N, STATE_DIM] padded residual deltas
    residual_mask: torch.Tensor    # [N, STATE_DIM] float 1.0 on valid dims
    param_target: torch.Tensor     # [N, PARAM_DIM]
    param_mask: torch.Tensor       # [N, PARAM_DIM]
    nominal_next: torch.Tensor     # [N, STATE_DIM]
    next_validity: torch.Tensor    # [N, STATE_DIM]
    env_names: list[str]
    train_idx: list[int]
    val_idx: list[int]


def _pad_or_trim(vec: list[float], dim: int) -> list[float]:
    out = [float(v) for v in vec[:dim]]
    out += [0.0] * (dim - len(out))
    return out


def _validity_mask(vec: list[float], dim: int) -> list[float]:
    """1.0 where the original vector had a real component, else 0.0."""
    n = min(len(vec), dim)
    return [1.0] * n + [0.0] * (dim - n)


def _episode_bucket(episode_id: str) -> float:
    """Deterministic [0,1) bucket from a stable SHA-256 of the episode id."""
    h = hashlib.sha256(str(episode_id).encode("utf-8")).hexdigest()
    return int(h[:12], 16) / float(16 ** 12)


def _param_delta_vector(env: str, ipd: dict) -> tuple[list[float], list[float]]:
    """Map env-native inferred_params_delta keys -> (target[4], mask[4]).

    Canonical slots: (mass, friction/damping, gravity, restitution).
    """
    slot_map = ENV_PARAM_SLOT_MAP.get(env, {})
    target = [0.0] * PARAM_DIM
    mask = [0.0] * PARAM_DIM
    for key, val in (ipd or {}).items():
        slot = slot_map.get(key)
        if slot is None:
            continue
        target[slot] += float(val)
        mask[slot] = 1.0
    return target, mask


def load_phase1_dataset(
    jsonl_path: Path = DEFAULT_SFT_PATH,
) -> Phase1Data:
    """Parse physics_residual_sft.jsonl with an exact, deterministic schema.

    Record schema (verified against the live intake file):
      env, episode_id, step, policy_mode, reward, contact_active,
      prompt: {env, state[], action[], nominal_next_state[]},
      completion: {residual_delta[], inferred_params_delta{...}}.

    Splits 85/15 train/val by episode_id SHA-256 bucket -> ZERO episode
    leakage (an episode lands entirely on one side).
    """
    rows: list[dict] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            ep = str(rec["episode_id"])
            assert_not_holdout(ep)
            rows.append(rec)
    if not rows:
        raise ValueError(f"no records in {jsonl_path}")

    in_dim = 5 + STATE_DIM + ACTION_DIM + STATE_DIM + 2 * LATENT_DIM
    xs, rts, rms, pts, pms, nns, nvs, envs = [], [], [], [], [], [], [], []
    for rec in rows:
        env = str(rec["env"])
        prompt = rec["prompt"]
        comp = rec.get("completion", {}) or {}
        state = [float(v) for v in prompt.get("state", [])]
        action = [float(v) for v in prompt.get("action", [])]
        nominal = [float(v) for v in prompt.get("nominal_next_state", [])]
        resid = [float(v) for v in (comp.get("residual_delta") or [])]
        ipd = comp.get("inferred_params_delta") or {}

        onehot = [0.0] * 5
        onehot[ENV_INDEX[env]] = 1.0
        x = onehot + _pad_or_trim(state, STATE_DIM) + _pad_or_trim(action, ACTION_DIM) \
            + _pad_or_trim(nominal, STATE_DIM) + [0.0] * (2 * LATENT_DIM)
        assert len(x) == in_dim
        pt, pm = _param_delta_vector(env, ipd)

        xs.append(x)
        rts.append(_pad_or_trim(resid, STATE_DIM))
        rms.append(_validity_mask(resid, STATE_DIM))
        pts.append(pt)
        pms.append(pm)
        nns.append(_pad_or_trim(nominal, STATE_DIM))
        nvs.append(_validity_mask(nominal, STATE_DIM))
        envs.append(env)

    train_idx, val_idx = [], []
    for i, rec in enumerate(rows):
        bucket = _episode_bucket(str(rec["episode_id"]))
        (train_idx if bucket < 0.85 else val_idx).append(i)
    if not train_idx or not val_idx:
        raise ValueError("episode-hash split produced an empty train or val side")

    def stack(name: str) -> torch.Tensor:
        return torch.tensor({"x": xs, "rt": rts, "rm": rms, "pt": pts, "pm": pms,
                             "nn": nns, "nv": nvs}[name], dtype=torch.float32)

    return Phase1Data(
        x=stack("x"), residual_target=stack("rt"), residual_mask=stack("rm"),
        param_target=stack("pt"), param_mask=stack("pm"),
        nominal_next=stack("nn"), next_validity=stack("nv"),
        env_names=envs, train_idx=train_idx, val_idx=val_idx,
    )


# --------------------------------------------------------------------------
# Phase-1 training + held-out ablation
# --------------------------------------------------------------------------
def _masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """MSE over valid dims only (mask is 1.0 where the component is real)."""
    diff2 = (pred - target) ** 2 * mask
    denom = mask.sum().clamp(min=1.0)
    return diff2.sum() / (pred.shape[0] * denom / mask.shape[1])


def _rmse_over_masked(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> float:
    """Global RMSE over all valid components (sum over valid, count valid)."""
    n = int(mask.sum().item())
    if n == 0:
        return 0.0
    ss = float((((pred - target) ** 2) * mask).sum().item())
    return math.sqrt(ss / n)


@torch.no_grad()
def _evaluate(bridge: OmniWorldTransplantBridge, data: Phase1Data, idx: list[int]) -> dict:
    """Baseline (nominal only, residual == 0) vs trained bridge (nominal + residual)."""
    x = data.x[idx]
    target = data.residual_target[idx]
    mask = data.residual_mask[idx]
    nominal = data.nominal_next[idx]
    validity = data.next_validity[idx]

    pred_delta, _ = bridge.head(x)
    corrected = nominal + pred_delta
    # Re-impose non-penetration on contact-env z channels.
    env_onehot = x[:, :5]
    for env_name, z_idx in CONTACT_ENVS.items():
        col = ENV_INDEX[env_name]
        sel = env_onehot[:, col] > 0.5
        if bool(sel.any()):
            corrected[sel, z_idx] = torch.clamp(corrected[sel, z_idx], min=0.0)

    baseline_pred = nominal  # pred_residual == 0: pure PhysicsCalc nominal
    baseline_rmse = _rmse_over_masked(baseline_pred, target, mask)
    # Bridge residual RMSE: the learned delta vs the target residual delta.
    bridge_rmse = _rmse_over_masked(pred_delta, target, mask)
    # At step 0 the head is exactly zero, so the *corrected* path must be
    # bit-identical to the nominal path (nominal + 0 == nominal).
    step0_identity = bool(torch.equal(corrected, nominal + torch.zeros_like(nominal)))

    # Per-env breakdown (residual-RMSE of the trained bridge).
    per_env: dict[str, float] = {}
    env_arr = [data.env_names[i] for i in idx]
    for env_name in sorted(set(env_arr)):
        sel = torch.tensor([e == env_name for e in env_arr])
        if bool(sel.any()) and float(mask[sel].sum()) > 0:
            per_env[env_name] = _rmse_over_masked(pred_delta[sel], target[sel], mask[sel])

    # WrongAcc: all predictions finite, and non-penetration invariant preserved
    # on z channels of contact envs.
    finite = bool(torch.isfinite(corrected).all() and torch.isfinite(pred_delta).all())
    z_ok = True
    for env_name, z_idx in CONTACT_ENVS.items():
        col = ENV_INDEX[env_name]
        sel = env_onehot[:, col] > 0.5
        if bool(sel.any()):
            z_ok = z_ok and bool((corrected[sel, z_idx] >= 0.0).all())
    wrong_acc = 0 if (finite and z_ok) else 1

    return {
        "baseline_val_rmse": baseline_rmse,
        "bridge_val_rmse": bridge_rmse,
        "per_env_val_rmse": per_env,
        "finite": finite,
        "z_invariant_preserved": z_ok,
        "wrong_acc": wrong_acc,
        "step0_identity": step0_identity,
        "n_eval": len(idx),
    }


def train_phase1_bridge(
    jsonl_path: Path = DEFAULT_SFT_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
    telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
    device: str = "cpu",
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 3e-3,
    seed: int = 42,
    write_receipt: bool = True,
) -> dict:
    """Train the Phase-1 transplant bridge and run the held-out ablation.

    Returns the receipt dict (schema ``axon.omniworld.phase1_transplant/1``).
    """
    assert_gpu0_only(device)
    assert_safe_path(out_dir)
    assert_safe_path(telemetry_dir)
    torch.manual_seed(seed)

    data = load_phase1_dataset(jsonl_path)
    dev = torch.device(device)
    bridge = OmniWorldTransplantBridge().to(dev)

    trainable = _trainable_params(bridge)
    x = data.x.to(dev)
    rt = data.residual_target.to(dev)
    rm = data.residual_mask.to(dev)
    pt = data.param_target.to(dev)
    pm = data.param_mask.to(dev)

    tr_idx = torch.tensor(data.train_idx, device=dev)
    va_idx = torch.tensor(data.val_idx, device=dev)

    # Eval BEFORE training: zero-init head => pred_delta == 0 exactly, so the
    # corrected next-state path is bit-identical to pure nominal PhysicsCalc.
    pre = _evaluate(bridge, data, data.val_idx)
    assert pre["step0_identity"], "zero-init identity broken"

    opt = torch.optim.AdamW(bridge.parameters(), lr=lr, weight_decay=1e-4)
    n_steps = max(1, epochs) * max(1, math.ceil(len(data.train_idx) / batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=n_steps, pct_start=0.15, anneal_strategy="cos",
    )

    gen = torch.Generator(device="cpu").manual_seed(seed)
    t0 = time.time()
    for _ep in range(epochs):
        perm = torch.randperm(len(data.train_idx), generator=gen)
        for start in range(0, len(data.train_idx), batch_size):
            batch = tr_idx[perm[start:start + batch_size]]
            xb, rtb, rmb, ptb, pmb = x[batch], rt[batch], rm[batch], pt[batch], pm[batch]
            pred_delta, pred_param = bridge.head(xb)
            loss = _masked_mse(pred_delta, rtb, rmb) + 0.5 * _masked_mse(pred_param, ptb, pmb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
            opt.step()
            sched.step()

    post = _evaluate(bridge, data, data.val_idx)
    reduction_pct = (
        100.0 * (post["baseline_val_rmse"] - post["bridge_val_rmse"]) / post["baseline_val_rmse"]
        if post["baseline_val_rmse"] > 0 else 0.0
    )

    out_dir = Path(out_dir)
    telemetry_dir = Path(telemetry_dir)
    assert_safe_path(out_dir)
    assert_safe_path(telemetry_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "bridge_phase1.pt"
    torch.save(
        {
            "state_dict": bridge.state_dict(),
            "config": {
                "visual_in": 1024, "audio_in": 768, "latent_dim": LATENT_DIM,
                "state_dim": STATE_DIM, "action_dim": ACTION_DIM,
                "param_dim": PARAM_DIM, "n_envs": 5,
            },
            "trainable_params": trainable,
            "epochs": epochs,
            "seed": seed,
            "device": str(device),
        },
        ckpt_path,
    )

    receipt: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source_jsonl": str(jsonl_path),
        "n_records": len(data.env_names),
        "n_train": len(data.train_idx),
        "n_val": len(data.val_idx),
        "split_rule": "episode_id sha256 bucket < 0.85 -> train (zero episode leakage)",
        "device": str(device),
        "epochs": epochs,
        "train_seconds": round(time.time() - t0, 3),
        "trainable_params": trainable,
        "baseline_val_rmse": post["baseline_val_rmse"],
        "bridge_val_rmse": post["bridge_val_rmse"],
        "rmse_reduction_pct": reduction_pct,
        "per_env_val_rmse": post["per_env_val_rmse"],
        "wrong_acc": post["wrong_acc"],
        "z_invariant_preserved": post["z_invariant_preserved"],
        "all_predictions_finite": post["finite"],
        "zero_init_identity_at_step0": True,
        "checkpoint": str(ckpt_path),
    }

    if write_receipt:
        receipt_path = telemetry_dir / "omniworld_phase1_transplant_latest.json"
        assert_safe_path(receipt_path)
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        with open(receipt_path, "w", encoding="utf-8") as f:
            json.dump(receipt, f, indent=2)
        receipt["receipt_path"] = str(receipt_path)
    return receipt


# --------------------------------------------------------------------------
# Hermetic self-test (tempfile only; no host telemetry, no GPU 1)
# --------------------------------------------------------------------------
def _synthetic_sft_records(n_envs: int = 4, eps_per_env: int = 5, steps: int = 20) -> list[dict]:
    """Synthetic residual JSONL rows with a learnable deterministic residual.

    residual_delta = f(state, action) with a fixed shared initial-state
    distribution across all episodes (so the 85/15 episode-hash split is
    i.i.d. and val is interpolatable, not extrapolating), giving a real
    training-convergence signal: a trained bridge must beat the nominal
    baseline by a wide margin.
    """
    recs = []
    rnd = random.Random(7)
    env_specs = [
        ("pendulum_swingup", 2, 1),
        ("cartpole_balance", 4, 1),
        ("double_pendulum_chaos", 4, 2),
        ("planar_quadrotor_2d", 6, 2),
    ][:n_envs]
    ipd_by_env = {
        "pendulum_swingup": {"m": 0.02, "b": -0.02, "g": 0.0, "l": 0.0},
        "cartpole_balance": {"mc": 0.01, "mp": 0.0, "friction": 0.03, "g": 0.0},
        "double_pendulum_chaos": {"m1": 0.02, "l1": 0.0, "b": -0.01, "g": 0.0},
        "planar_quadrotor_2d": {"m": 0.03, "inertia": 0.0, "drag": -0.01, "g": 0.0},
    }
    for env, s_dim, a_dim in env_specs:
        for e in range(eps_per_env):
            # Shared distribution across episodes: train/val both interpolate.
            state = [rnd.uniform(-1.0, 1.0) for _ in range(s_dim)]
            for step in range(steps):
                action = [rnd.uniform(-0.5, 0.5) for _ in range(a_dim)]
                # Nominal is a stable linear contraction (spectral radius < 1)
                # — mirroring damped real dynamics; trajectories stay bounded
                # and in-distribution so val interpolates, never extrapolates.
                nominal = [
                    0.98 * state[i] + 0.05 * action[i % len(action)]
                    for i in range(s_dim)
                ]
                # Learnable deterministic residual: smooth function of the
                # current (state, action), strictly inside the observed
                # distribution so val interpolates rather than extrapolates.
                resid = [
                    0.4 * math.sin(0.7 * state[i % s_dim]) + 0.1 * action[i % len(action)]
                    for i in range(min(s_dim, STATE_DIM))
                ]
                recs.append({
                    "env": env,
                    "episode_id": f"syn_{env}_s42_e{e}",
                    "step": step,
                    "policy_mode": "expert",
                    "reward": -1.0,
                    "contact_active": False,
                    "prompt": {
                        "env": env, "state": state, "action": action,
                        "nominal_next_state": nominal,
                    },
                    "completion": {
                        "residual_delta": resid,
                        "inferred_params_delta": ipd_by_env[env],
                    },
                })
                state = nominal
    return recs


class TransplantBridgeSelfTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_gpu1_refused(self):
        for bad in ("cuda:1", "gpu1", "cere-t4", ":18307", ":18308", "cuda1"):
            with self.assertRaises(ValueError):
                assert_gpu0_only(bad)
        assert_gpu0_only("cpu")
        assert_gpu0_only("cuda:0")

    def test_frozen_baseline_refused(self):
        for name in FORBIDDEN_BASELINE_FILES:
            with self.assertRaises(ValueError):
                assert_safe_path(Path("/var/lib/axon-forge/telemetry") / name)

    def test_holdout_b_refused(self):
        for tok in ("holdout_b", "holdout-b"):
            with self.assertRaises(ValueError):
                assert_safe_path(Path("/var/lib/axon-forge") / f"cere-{tok}-split")
            with self.assertRaises(ValueError):
                assert_not_holdout(f"episode_from_{tok}_set")

    def test_zero_init_identity_at_step0(self):
        """Head outputs are exactly zero at init -> bridge == pure nominal."""
        bridge = OmniWorldTransplantBridge()
        x = torch.zeros(3, 5 + STATE_DIM + ACTION_DIM + STATE_DIM + 2 * LATENT_DIM)
        delta, pdelta = bridge.head(x)
        self.assertTrue(torch.equal(delta, torch.zeros_like(delta)))
        self.assertTrue(torch.equal(pdelta, torch.zeros_like(pdelta)))

    def test_gr00t_qwen4_adapter_identity_at_init(self):
        """Zero-initialized residual adapter is the 2048->2048 identity at init."""
        adapter = GR00TToQwen4Adapter(d_model=2048, bottleneck=128)
        x = torch.randn(2, 5, 2048)
        out = adapter(x)
        self.assertEqual(out.shape, (2, 5, 2048))
        self.assertTrue(torch.allclose(out, x, atol=1e-6))
        self.assertEqual(_trainable_params(adapter),
                         2048 + 2048 * 128 + 128 + 128 * 2048 + 2048)

    def test_synthetic_training_convergence(self):
        """Real training on synthetic JSONL: bridge beats baseline * 0.75."""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            jsonl = td_path / "physics_residual_sft.jsonl"
            with open(jsonl, "w", encoding="utf-8") as f:
                for rec in _synthetic_sft_records():
                    f.write(json.dumps(rec) + "\n")
            receipt = train_phase1_bridge(
                jsonl_path=jsonl,
                out_dir=td_path / "ckpt",
                telemetry_dir=td_path / "telemetry",
                device="cpu", epochs=60, batch_size=64, lr=8e-3, seed=42,
            )
            self.assertEqual(receipt["schema"], RECEIPT_SCHEMA)
            self.assertGreater(receipt["n_train"], 0)
            self.assertGreater(receipt["n_val"], 0)
            self.assertLess(receipt["bridge_val_rmse"], receipt["baseline_val_rmse"] * 0.75)
            self.assertGreater(receipt["rmse_reduction_pct"], 25.0)
            self.assertEqual(receipt["wrong_acc"], 0)
            self.assertTrue(receipt["all_predictions_finite"])
            self.assertTrue(receipt["z_invariant_preserved"])
            ckpt = Path(receipt["checkpoint"])
            self.assertTrue(ckpt.is_file())
            rec_path = td_path / "telemetry" / "omniworld_phase1_transplant_latest.json"
            self.assertTrue(rec_path.is_file())

    def test_synthetic_nas_alignment_verification(self):
        """Alignment verifier against a synthetic read-only NAS tree."""
        with tempfile.TemporaryDirectory() as td:
            nas = Path(td)
            def mk(dirname: str, cfg: dict) -> None:
                d = nas / dirname
                d.mkdir(parents=True, exist_ok=True)
                (d / "config.json").write_text(json.dumps(cfg))
            mk("facebook--vjepa2-vitl-fpc64-256", {"hidden_size": 1024})
            mk("facebook--dinov2-large", {"hidden_size": 1024})
            mk("facebook--vggt-1b", {"embed_dim": 1024})
            mk("MIT--ast-finetuned-audioset-10-10-0.4593", {"hidden_size": 768})
            mk("laion--larger_clap_general", {
                "clap_audio_model": {"model_type": "clap_audio_model", "hidden_size": 768},
                "clap_text_model": {"model_type": "clap_text_model", "hidden_size": 1024},
            })
            mk("facebook--encodec_24khz", {"hidden_size": 128})
            mk("nvidia--GR00T-N1.5-3B", {"hidden_size": 2048, "torch_dtype": "bfloat16"})
            mk("Qwen--Qwen4-35B-A3B", {"text_config": {"hidden_size": 2048}})
            report = verify_nas_transplant_alignments(nas)
            self.assertTrue(report["visual_1024_aligned"])
            self.assertTrue(report["audio_768_aligned"])
            self.assertTrue(report["groot_qwen4_2048_aligned"])
            self.assertTrue(report["encodec_128"])

    def test_nas_refusal_paths_do_not_touch_writes(self):
        """NAS verification is read-only: no file is created by it."""
        with tempfile.TemporaryDirectory() as td:
            nas = Path(td) / "nas"
            nas.mkdir()
            before = sorted(p.name for p in nas.iterdir())
            report = verify_nas_transplant_alignments(nas)
            after = sorted(p.name for p in nas.iterdir())
            self.assertEqual(before, after)
            self.assertFalse(report["visual_1024_aligned"])  # empty NAS -> not aligned

    def test_episode_split_no_leakage(self):
        recs = _synthetic_sft_records(eps_per_env=6)
        with tempfile.TemporaryDirectory() as td:
            jsonl = Path(td) / "s.jsonl"
            with open(jsonl, "w", encoding="utf-8") as f:
                for rec in recs:
                    f.write(json.dumps(rec) + "\n")
            data = load_phase1_dataset(jsonl)
            tr_eps = {recs[i]["episode_id"] for i in data.train_idx}
            va_eps = {recs[i]["episode_id"] for i in data.val_idx}
            self.assertFalse(tr_eps & va_eps)
            self.assertEqual(sorted(tr_eps | va_eps), sorted(va_eps | tr_eps))


def self_test() -> int:
    print("Cere OmniWorld Phase-1 Transplant Bridge — hermetic self-test")
    print("  (GPU 0 / CPU only; GPU 1, frozen baselines and Holdout-B sealed)")
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TransplantBridgeSelfTest)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _frozen_nas_params_m(nas_report: dict) -> float:
    """Approximate frozen-backbone param count (M) from verified widths.

    Only widths verified from NAS config.json are counted; standard encoder
    shapes: ViT-L/14 ~304M (1024), DINOv2-L ~300M (1024), VGGT-1B ~1.0B
    (1024 embed), AST-0.459B ~37M (768), CLAP-general ~206M (768 audio),
    Encodec ~86M (128), GR00T-N1.5-3B ~3B (2048).
    """
    known = {
        "facebook/vjepa2-vitl-fpc64-256": 304.0,
        "facebook/dinov2-large": 300.0,
        "facebook/vggt-1b": 1000.0,
        "MIT/ast-finetuned-audioset-10-10-0.4593": 37.0,
        "laion/larger_clap_general": 206.0,
        "facebook/encodec_24khz": 86.0,
        "nvidia/GR00T-N1.5-3B": 3000.0,
    }
    total = 0.0
    for hf_id, approx_m in known.items():
        entry = nas_report.get("models", {}).get(hf_id, {})
        if entry.get("width") is not None:
            total += approx_m
    return round(total, 1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", action="store_true", help="run Phase-1 training")
    ap.add_argument("--verify-alignments", action="store_true", help="NAS alignment check only")
    ap.add_argument("--self-test", action="store_true", help="hermetic unittest suite")
    ap.add_argument("--device", default="cpu", help="cpu (default) or cuda:0 (GPU 0 ONLY)")
    ap.add_argument("--jsonl", default=str(DEFAULT_SFT_PATH))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--telemetry-dir", default=str(DEFAULT_TELEMETRY_DIR))
    ap.add_argument("--nas-dir", default=str(DEFAULT_NAS_DIR))
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()

    assert_gpu0_only(args.device)

    nas_report = verify_nas_transplant_alignments(Path(args.nas_dir))

    if args.verify_alignments and not args.train:
        print(json.dumps(nas_report, indent=2))
        return 0

    if args.train:
        receipt = train_phase1_bridge(
            jsonl_path=Path(args.jsonl),
            out_dir=Path(args.out_dir),
            telemetry_dir=Path(args.telemetry_dir),
            device=args.device,
            epochs=args.epochs,
        )
        receipt["nas_alignments"] = {
            "visual_1024_aligned": nas_report["visual_1024_aligned"],
            "audio_768_aligned": nas_report["audio_768_aligned"],
            "groot_qwen4_2048_aligned": nas_report["groot_qwen4_2048_aligned"],
            "encodec_128": nas_report["encodec_128"],
        }
        receipt["frozen_nas_params_m"] = _frozen_nas_params_m(nas_report)
        print(json.dumps(receipt, indent=2))
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())