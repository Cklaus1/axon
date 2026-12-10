#!/usr/bin/env python3
"""CereWorld Multimodal Visual/DOM/Audio Latent World Tokenizer & Encoder Bridge.

Bridges CereWorld from 24-dim compact state vectors to unified d_latent=256
spatio-temporal world latents across 4 synchronized modality towers:
  * VisualPatchTokenizer   — RGB frames [B,T,3,H,W] -> 256-dim + Cosmos-style cosine codebook tokens
  * DOMAffordanceEncoder   — K=16 DOM/OmniParser bounding boxes [B,T,K,8] -> 256-dim
  * AudioAffectEncoder     — streaming mel/affect features [B,T,16] -> 256-dim
  * State24Bridge          — reversible 24-dim <-> 256-dim encoder+decoder

Cross-Modal Gated Fusion handles missing modalities without NaNs and guarantees
strict temporal causality (perturbing t > t0 produces 0.0 diff on latents[:, :t0+1]).

Safety invariants:
  * validate_device() refuses cuda:1 or any non-cuda:0 GPU (only cpu / cuda:0).
  * Never touches Blind Holdout-B or frozen baselines.
  * --self-test is 100% hermetic on CPU (never reads NAS; temp dirs only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SCHEMA = "axon.omniworld.multimodal_encoder/1"

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", ":18307", ":18308", "prod-t4", "cuda1",
)
ALLOWED_DEVICES: frozenset[str] = frozenset({"cpu", "cuda:0"})
FROZEN_BASELINE_NAMES: frozenset[str] = frozenset({
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
})
_HOLDOUT_B_RE = re.compile(r"holdout[\s_-]*b(?![a-z0-9])", re.IGNORECASE)

D_LATENT = 256
STATE_DIM = 24
DOM_K = 16
DOM_FEATURES = 8  # x1, y1, x2, y2, clickable, role_id, depth_z, focus
AUDIO_FEATURES = 16
PATCH_SIZE = 8
CODEBOOK_SIZE = 256
DEFAULT_H = 64
DEFAULT_W = 64
DEFAULT_PATCHES = (DEFAULT_H // PATCH_SIZE) * (DEFAULT_W // PATCH_SIZE)  # 64

NAS_BACKBONES: tuple[str, ...] = (
    "nvidia--Cosmos-Tokenizer-DV4x8x8",
    "nvidia--Cosmos-Tokenizer-CV4x8x8",
    "facebook--dinov2-large",
    "depth-anything--Depth-Anything-V2-Small-hf",
    "microsoft--OmniParser-v2.0",
    "ByteDance-Seed--UI-TARS-1.5-7B",
    "FunAudioLLM--SenseVoiceSmall",
    "audeering--wav2vec2-large-robust-12-ft-emotion-msp-dim",
)

DEFAULT_MODELS_ROOT = "/mnt/nas/Models/hf-research"
DEFAULT_RECEIPT = "/var/lib/axon-forge/telemetry/CEREWORLD_MULTIMODAL_ENCODER_RECEIPT.json"
DEFAULT_LEADERBOARD = "/var/lib/axon-forge/telemetry/CEREWORLD_MULTIMODAL_ENCODER_LEADERBOARD.md"


class SafetyError(ValueError):
    """Raised on GPU-1 isolation, Holdout-B sealing, or frozen-baseline violations."""


def validate_device(device: str) -> str:
    """Strictly refuse cuda:1 or any non-cuda:0 GPU; allow only cpu and cuda:0."""
    low = str(device or "cpu").strip().lower()
    for bad in FORBIDDEN_GPU1_TOKENS:
        if bad in low:
            raise SafetyError(f"GPU-1 isolation violation: refusing device {device!r}")
    if low == "cuda":
        low = "cuda:0"
    if low.startswith("cuda:"):
        tail = low.split("cuda:", 1)[-1]
        if tail != "0":
            raise SafetyError(f"GPU-1 isolation violation: refusing device {device!r}")
    if low not in ALLOWED_DEVICES:
        raise SafetyError(f"Refusing unsupported device {device!r}; allowed={sorted(ALLOWED_DEVICES)}")
    return low


def _assert_safe_output(path: Path) -> None:
    if path.name in FROZEN_BASELINE_NAMES:
        raise SafetyError(f"Refusing to overwrite frozen baseline: {path}")
    if _HOLDOUT_B_RE.search(str(path)):
        raise SafetyError(f"Holdout-B sealing violation: {path}")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# 1. Visual Frame Patch Tower (Cosmos-style cosine codebook + residual latent)
# ---------------------------------------------------------------------------
class VisualPatchTokenizer(nn.Module):
    """Encodes RGB frames [B, T, 3, H, W] -> continuous latent [B, T, D_LATENT],
    discrete codebook indices [B, T, n_patches], and VQ commitment loss."""

    def __init__(self, patch_size: int = PATCH_SIZE, d_latent: int = D_LATENT,
                 codebook_size: int = CODEBOOK_SIZE, image_h: int = DEFAULT_H,
                 image_w: int = DEFAULT_W):
        super().__init__()
        self.patch_size = patch_size
        self.d_latent = d_latent
        self.codebook_size = codebook_size
        self.image_h = image_h
        self.image_w = image_w
        self.n_patches = (image_h // patch_size) * (image_w // patch_size)
        patch_dim = 3 * patch_size * patch_size
        self.patch_embed = nn.Linear(patch_dim, d_latent)
        self.patch_norm = nn.LayerNorm(d_latent)
        self.frame_proj = nn.Linear(d_latent, d_latent)
        self.codebook = nn.Embedding(codebook_size, d_latent)
        nn.init.normal_(self.codebook.weight, std=0.5)
        with torch.no_grad():
            self.codebook.weight.copy_(F.normalize(self.codebook.weight, dim=-1))
        self.commitment_weight = 0.25

    def _extract_patches(self, frames: torch.Tensor) -> torch.Tensor:
        """[B, T, 3, H, W] -> [B, T, n_patches, patch_dim]."""
        B, T, C, H, W = frames.shape
        ps = self.patch_size
        if H % ps != 0 or W % ps != 0:
            raise ValueError(f"Frame size ({H}, {W}) must be divisible by patch_size={ps}")
        patches = frames.reshape(B, T, C, H // ps, ps, W // ps, ps)
        patches = patches.permute(0, 1, 3, 5, 2, 4, 6).contiguous()
        n_p = (H // ps) * (W // ps)
        return patches.reshape(B, T, n_p, C * ps * ps)

    def forward(self, frames: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (latent [B, T, D_LATENT], indices [B, T, n_patches], commit_loss)."""
        patches = self._extract_patches(frames)
        patch_latents = self.patch_norm(self.patch_embed(patches))
        z_norm = F.normalize(patch_latents, dim=-1, eps=1e-6)
        cb_norm = F.normalize(self.codebook.weight, dim=-1, eps=1e-6)
        # [B, T, n_patches, d_latent] x [codebook_size, d_latent] -> [B, T, n_patches, codebook_size]
        similarities = torch.einsum("btnd,cd->btnc", z_norm, cb_norm)
        indices = similarities.argmax(dim=-1)  # [B, T, n_patches]
        quantized = cb_norm[indices]  # [B, T, n_patches, d_latent]
        # Straight-through estimator + codebook alignment loss
        ste_patches = z_norm + (quantized - z_norm).detach()
        commit_loss = (
            F.mse_loss(z_norm, quantized.detach()) * self.commitment_weight
            + F.mse_loss(quantized, z_norm.detach()) * 0.25
        )
        # Residual combination of continuous + quantized patch representation (strictly per-frame -> causal)
        pooled = (patch_latents + ste_patches).mean(dim=2)  # [B, T, d_latent]
        latent = self.frame_proj(pooled)
        return latent, indices, commit_loss


# ---------------------------------------------------------------------------
# 2. GUI/DOM Structural Affordance Tower
# ---------------------------------------------------------------------------
class DOMAffordanceEncoder(nn.Module):
    """Encodes up to K=16 DOM/OmniParser bounding boxes [B, T, K, 8] -> [B, T, D_LATENT]."""

    def __init__(self, k: int = DOM_K, d_latent: int = D_LATENT):
        super().__init__()
        self.k = k
        self.d_latent = d_latent
        self.spatial_embed = nn.Linear(4, d_latent)  # x1, y1, x2, y2
        self.meta_embed = nn.Linear(4, d_latent)     # clickable, role_id, depth_z, focus
        self.attn_score = nn.Linear(d_latent, 1)
        self.proj = nn.Linear(d_latent, d_latent)
        self.norm = nn.LayerNorm(d_latent)

    def forward(self, boxes: torch.Tensor, box_mask: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """boxes: [B, T, K, 8], box_mask: optional [B, T, K] bool (True=valid)."""
        B, T, K, _D = boxes.shape
        spatial = boxes[..., :4] * 2.0 - 1.0
        meta = boxes[..., 4:8]
        box_repr = F.silu(self.spatial_embed(spatial) + self.meta_embed(meta))  # [B, T, K, d]
        logits = self.attn_score(box_repr).squeeze(-1)  # [B, T, K]
        if box_mask is not None:
            has_any = box_mask.any(dim=-1, keepdim=True)  # [B, T, 1]
            safe_logits = logits.masked_fill(~box_mask, -1e9)
            attn_weights = F.softmax(safe_logits, dim=-1)
            attn_weights = torch.where(has_any, attn_weights, torch.zeros_like(attn_weights))
        else:
            attn_weights = F.softmax(logits, dim=-1)
        pooled = (box_repr * attn_weights.unsqueeze(-1)).sum(dim=2)  # [B, T, d]
        latent = self.norm(self.proj(pooled))
        return latent, attn_weights


# ---------------------------------------------------------------------------
# 3. Audio/Voice/Affect Tower
# ---------------------------------------------------------------------------
class AudioAffectEncoder(nn.Module):
    """Encodes streaming mel/affect features [B, T, 16] -> [B, T, D_LATENT]."""

    def __init__(self, d_input: int = AUDIO_FEATURES, d_latent: int = D_LATENT):
        super().__init__()
        self.d_latent = d_latent
        self.input_proj = nn.Linear(d_input, d_latent)
        self.norm = nn.LayerNorm(d_latent)
        self.mlp = nn.Sequential(
            nn.Linear(d_latent, d_latent),
            nn.SiLU(),
            nn.Linear(d_latent, d_latent),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.input_proj(features))
        return h + self.mlp(h)


# ---------------------------------------------------------------------------
# 4. Legacy 24-Dim State Vector Bridge
# ---------------------------------------------------------------------------
class State24Bridge(nn.Module):
    """Reversible encoder+decoder between 24-dim OmniWorld states and d_latent=256."""

    def __init__(self, state_dim: int = STATE_DIM, d_latent: int = D_LATENT):
        super().__init__()
        self.state_dim = state_dim
        self.d_latent = d_latent
        self.encoder = nn.Sequential(
            nn.Linear(state_dim, d_latent),
            nn.SiLU(),
            nn.Linear(d_latent, d_latent),
            nn.LayerNorm(d_latent),
        )
        self.decoder = nn.Sequential(
            nn.Linear(d_latent, d_latent),
            nn.SiLU(),
            nn.Linear(d_latent, state_dim),
        )

    def encode(self, state: torch.Tensor) -> torch.Tensor:
        return self.encoder(state)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return self.decoder(latent)


# ---------------------------------------------------------------------------
# 5. Cross-Modal Gated Fusion + Strictly Causal Temporal Mixing
# ---------------------------------------------------------------------------
class CrossModalGatedFusion(nn.Module):
    """Softmax-weighted fusion over active modality mask (NaN-safe for all-False)."""

    def __init__(self, n_modalities: int = 4, d_latent: int = D_LATENT):
        super().__init__()
        self.n_modalities = n_modalities
        self.d_latent = d_latent
        self.gate_logits = nn.Parameter(torch.zeros(n_modalities))
        self.fuse_proj = nn.Linear(d_latent, d_latent)
        # Strictly causal depthwise conv (kernel_size=3, left-padded only -> zero future leak!)
        self.causal_conv = nn.Conv1d(d_latent, d_latent, kernel_size=3, groups=d_latent)
        self.norm = nn.LayerNorm(d_latent)

    def forward(self, modality_latents: List[torch.Tensor],
                active_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (fused [B, T, D_LATENT], fusion_weights [n_modalities])."""
        ref = modality_latents[0]
        if not bool(active_mask.any().item()):
            zeros = torch.zeros_like(ref)
            zero_w = torch.zeros(self.n_modalities, device=ref.device, dtype=ref.dtype)
            return zeros, zero_w
        gate = self.gate_logits.to(device=ref.device, dtype=ref.dtype)
        gate = gate.masked_fill(~active_mask.to(ref.device), -1e9)
        weights = F.softmax(gate, dim=0)
        stacked = torch.stack(modality_latents, dim=0)  # [M, B, T, D]
        mixed = (stacked * weights.view(-1, 1, 1, 1)).sum(dim=0)
        h = self.fuse_proj(mixed)
        # Left-only causal padding (2 on left, 0 on right) -> output[:, t] depends ONLY on <= t
        h_t = h.transpose(1, 2)  # [B, D, T]
        h_pad = F.pad(h_t, (2, 0))
        h_causal = self.causal_conv(h_pad).transpose(1, 2)
        fused = self.norm(h + 0.25 * h_causal)
        return fused, weights


# ---------------------------------------------------------------------------
# 6. Unified CereWorld Multimodal Encoder + Reversible Decoder Heads
# ---------------------------------------------------------------------------
class CereWorldMultimodalEncoder(nn.Module):
    """Unified 4-tower spatio-temporal world encoder + reversible decoders."""

    def __init__(self, d_latent: int = D_LATENT, state_dim: int = STATE_DIM,
                 dom_k: int = DOM_K, audio_dim: int = AUDIO_FEATURES,
                 patch_size: int = PATCH_SIZE, codebook_size: int = CODEBOOK_SIZE,
                 image_h: int = DEFAULT_H, image_w: int = DEFAULT_W):
        super().__init__()
        self.d_latent = d_latent
        self.state_dim = state_dim
        self.dom_k = dom_k
        self.n_patches = (image_h // patch_size) * (image_w // patch_size)
        self.codebook_size = codebook_size

        self.visual_tower = VisualPatchTokenizer(
            patch_size=patch_size, d_latent=d_latent,
            codebook_size=codebook_size, image_h=image_h, image_w=image_w,
        )
        self.dom_tower = DOMAffordanceEncoder(k=dom_k, d_latent=d_latent)
        self.audio_tower = AudioAffectEncoder(d_input=audio_dim, d_latent=d_latent)
        self.state_bridge = State24Bridge(state_dim=state_dim, d_latent=d_latent)
        self.fusion = CrossModalGatedFusion(n_modalities=4, d_latent=d_latent)

        # Reversible decoder heads
        self.dom_heatmap_head = nn.Linear(d_latent, dom_k)
        # Factorized per-patch visual index decoder: [B,T,D] -> [B,T,n_patches,32] -> codebook logits
        self.patch_query = nn.Parameter(torch.randn(self.n_patches, 32) * 0.05)
        self.visual_proj = nn.Linear(d_latent, 32)
        self.visual_code_head = nn.Linear(32, codebook_size)

    def forward(
        self,
        frames: Optional[torch.Tensor] = None,
        dom_boxes: Optional[torch.Tensor] = None,
        dom_mask: Optional[torch.Tensor] = None,
        audio_affect: Optional[torch.Tensor] = None,
        state24: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        # Determine batch/time/device/dtype from first present modality
        ref = next((t for t in (frames, dom_boxes, audio_affect, state24) if t is not None), None)
        if ref is None:
            raise ValueError("At least one modality tensor must be provided")
        B, T = ref.shape[0], ref.shape[1]
        dev, dt = ref.device, ref.dtype
        zero_lat = torch.zeros((B, T, self.d_latent), device=dev, dtype=dt)

        active = [False, False, False, False]
        commit_loss = torch.zeros((), device=dev, dtype=dt)
        enc_indices: Optional[torch.Tensor] = None
        dom_attn: Optional[torch.Tensor] = None

        if frames is not None:
            z_vis, enc_indices, commit_loss = self.visual_tower(frames)
            active[0] = True
        else:
            z_vis = zero_lat

        if dom_boxes is not None:
            z_dom, dom_attn = self.dom_tower(dom_boxes, box_mask=dom_mask)
            active[1] = True
        else:
            z_dom = zero_lat

        if audio_affect is not None:
            z_aud = self.audio_tower(audio_affect)
            active[2] = True
        else:
            z_aud = zero_lat

        if state24 is not None:
            z_s24 = self.state_bridge.encode(state24)
            active[3] = True
        else:
            z_s24 = zero_lat

        active_mask = torch.tensor(active, dtype=torch.bool, device=dev)
        z_fused, fusion_weights = self.fusion([z_vis, z_dom, z_aud, z_s24], active_mask)

        # Decode reversible outputs
        state24_recon = self.state_bridge.decode(z_fused)  # [B, T, 24]
        dom_heatmap_logits = self.dom_heatmap_head(z_fused)  # [B, T, K]
        vis_hidden = F.silu(
            self.visual_proj(z_fused).unsqueeze(2) + self.patch_query.view(1, 1, self.n_patches, 32)
        )
        visual_logits = self.visual_code_head(vis_hidden)  # [B, T, n_patches, codebook_size]
        visual_pred_indices = visual_logits.argmax(dim=-1)  # [B, T, n_patches]

        return {
            "latents": z_fused,
            "fusion_weights": fusion_weights,
            "state24_recon": state24_recon,
            "dom_heatmap_logits": dom_heatmap_logits,
            "visual_logits": visual_logits,
            "visual_pred_indices": visual_pred_indices,
            "visual_enc_indices": enc_indices,
            "dom_attn": dom_attn,
            "commit_loss": commit_loss,
            "active_modalities": active,
        }


# ---------------------------------------------------------------------------
# 7. NAS Multimodal Backbone Probe (read-only; NEVER called in --self-test)
# ---------------------------------------------------------------------------
def probe_nas_multimodal_backbones(models_root: Path) -> Dict[str, Any]:
    root = Path(models_root)
    out: Dict[str, Any] = {
        "models_root": str(root),
        "present": root.is_dir(),
        "ready_count": 0,
        "total_checked": len(NAS_BACKBONES),
        "backbones": [],
    }
    if not root.is_dir():
        return out
    for name in NAS_BACKBONES:
        d = root / name
        exists = d.is_dir()
        cfg_path = d / "config.json"
        meta: Dict[str, Any] = {"model": name, "present": exists, "config_found": cfg_path.is_file()}
        if cfg_path.is_file():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8", errors="replace"))
                for key in ("model_type", "hidden_size", "patch_size", "image_size", "num_hidden_layers", "vocab_size"):
                    if key in cfg:
                        meta[key] = cfg[key]
            except Exception:
                meta["config_parse_error"] = True
        if exists:
            out["ready_count"] += 1
        out["backbones"].append(meta)
    return out


# ---------------------------------------------------------------------------
# 8. Deterministic 4-Modality Benchmark & Reconstruction Proof
# ---------------------------------------------------------------------------
def _make_coupled_batch(B: int, T: int, device: torch.device, seed: int
                        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    # Latent driver driving all 4 modalities coherently
    driver = torch.randn((B, T, 8), generator=g)
    # Smooth temporal correlation (causal cumulative EMA)
    for t in range(1, T):
        driver[:, t] = 0.7 * driver[:, t - 1] + 0.3 * driver[:, t]
    proj24 = torch.randn((8, STATE_DIM), generator=g) / math.sqrt(8.0)
    state24 = torch.tanh(driver @ proj24)  # [B, T, 24]

    # Visual RGB frames [B, T, 3, 64, 64] driven by spatial gradients of state24
    gy = torch.linspace(-1.0, 1.0, DEFAULT_H).view(1, 1, 1, DEFAULT_H, 1)
    gx = torch.linspace(-1.0, 1.0, DEFAULT_W).view(1, 1, 1, 1, DEFAULT_W)
    c0 = state24[..., 0:1].unsqueeze(-1).unsqueeze(-1) * gx + state24[..., 1:2].unsqueeze(-1).unsqueeze(-1) * gy
    c1 = state24[..., 2:3].unsqueeze(-1).unsqueeze(-1) * gx - state24[..., 3:4].unsqueeze(-1).unsqueeze(-1) * gy
    c2 = torch.sin(state24[..., 4:5].unsqueeze(-1).unsqueeze(-1) * 3.14 * (gx + gy))
    frames = torch.cat([c0, c1, c2], dim=2).clamp(-1.0, 1.0)  # [B, T, 3, 64, 64]

    # DOM boxes [B, T, K, 8] + mask + clickable target heatmap
    dom_boxes = torch.rand((B, T, DOM_K, DOM_FEATURES), generator=g)
    dom_boxes[..., 0:2] = dom_boxes[..., 0:2] * 0.5
    dom_boxes[..., 2:4] = dom_boxes[..., 0:2] + 0.1 + 0.3 * dom_boxes[..., 2:4]
    dom_mask = torch.ones((B, T, DOM_K), dtype=torch.bool)
    dom_mask[..., -2:] = False
    dom_target = (dom_boxes[..., 4] > 0.5).float() * dom_mask.float()

    # Audio/affect [B, T, 16]
    proj16 = torch.randn((8, AUDIO_FEATURES), generator=g) / math.sqrt(8.0)
    audio_affect = torch.tanh(driver @ proj16)

    return (
        frames.to(device),
        dom_boxes.to(device),
        dom_mask.to(device),
        audio_affect.to(device),
        state24.to(device),
        dom_target.to(device),
    )


def run_multimodal_bridge_bench(device: str = "cpu", steps: int = 30,
                                seed: int = 42) -> Dict[str, Any]:
    dev_str = validate_device(device)
    dev = torch.device(dev_str if (dev_str == "cpu" or torch.cuda.is_available()) else "cpu")
    torch.manual_seed(seed)
    model = CereWorldMultimodalEncoder().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)

    B, T = 4, 8
    frames, dom_boxes, dom_mask, audio_affect, state24, dom_target = _make_coupled_batch(
        B, T, dev, seed
    )

    t0 = time.perf_counter()
    initial_loss = None
    final_loss = None
    final_s24_mse = None
    codebook_used: set[int] = set()

    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        out = model(
            frames=frames,
            dom_boxes=dom_boxes,
            dom_mask=dom_mask,
            audio_affect=audio_affect,
            state24=state24,
        )
        s24_mse = F.mse_loss(out["state24_recon"], state24)
        dom_bce = F.binary_cross_entropy_with_logits(out["dom_heatmap_logits"], dom_target)
        loss = s24_mse + 0.1 * dom_bce + out["commit_loss"]
        loss.backward()
        opt.step()

        lv = float(loss.detach().item())
        if step == 0:
            initial_loss = lv
        final_loss = lv
        final_s24_mse = float(s24_mse.detach().item())
        if step == steps - 1 and out["visual_enc_indices"] is not None:
            codebook_used.update(int(x) for x in out["visual_enc_indices"].unique().tolist())

    wall_s = max(time.perf_counter() - t0, 1e-6)
    frames_per_sec = (B * T * steps) / wall_s
    codebook_usage_pct = round(100.0 * len(codebook_used) / float(CODEBOOK_SIZE), 2)

    # Exact strict causality check: perturb t > t0 -> max diff on latents[:, :t0+1] MUST be 0.0
    model.eval()
    with torch.no_grad():
        t_cut = T // 2
        out_base = model(
            frames=frames, dom_boxes=dom_boxes, dom_mask=dom_mask,
            audio_affect=audio_affect, state24=state24,
        )["latents"]
        frames_p = frames.clone()
        dom_p = dom_boxes.clone()
        aud_p = audio_affect.clone()
        s24_p = state24.clone()
        frames_p[:, t_cut:] = -frames_p[:, t_cut:] + 0.77
        dom_p[:, t_cut:] = 1.0 - dom_p[:, t_cut:]
        aud_p[:, t_cut:] = -aud_p[:, t_cut:] + 0.55
        s24_p[:, t_cut:] = -s24_p[:, t_cut:] + 0.33
        out_pert = model(
            frames=frames_p, dom_boxes=dom_p, dom_mask=dom_mask,
            audio_affect=aud_p, state24=s24_p,
        )["latents"]
        causal_leak = float((out_base[:, :t_cut] - out_pert[:, :t_cut]).abs().max().item())

        # Missing-modality invariance (finite, zero NaN)
        m_vis = model(frames=frames)["latents"]
        m_dom = model(dom_boxes=dom_boxes, dom_mask=dom_mask)["latents"]
        m_s24 = model(state24=state24)["latents"]
        m_empty_dom = model(dom_boxes=dom_boxes, dom_mask=torch.zeros_like(dom_mask))["latents"]
        missing_ok = all(
            bool(torch.isfinite(z).all().item())
            for z in (m_vis, m_dom, m_s24, m_empty_dom)
        )

    assert initial_loss is not None and final_loss is not None and final_s24_mse is not None
    gates = {
        "loss_dropped_40pct": final_loss < initial_loss * 0.6,
        "state24_mse_lt_0.05": final_s24_mse < 0.05,
        "causal_leak_eq_0": causal_leak == 0.0,
        "missing_modality_finite": missing_ok,
        "codebook_usage_gt_0": codebook_usage_pct > 0.0,
    }
    wrong_acc = 0 if all(gates.values()) else 1
    return {
        "device": str(dev),
        "steps": steps,
        "seed": seed,
        "d_latent": D_LATENT,
        "params": sum(p.numel() for p in model.parameters()),
        "initial_loss": round(initial_loss, 6),
        "final_loss": round(final_loss, 6),
        "state24_recon_mse": round(final_s24_mse, 6),
        "causal_leak_max_abs_diff": causal_leak,
        "missing_modality_finite": missing_ok,
        "codebook_usage_pct": codebook_usage_pct,
        "frames_per_sec": round(frames_per_sec, 1),
        "wall_s": round(wall_s, 4),
        "gates": gates,
        "all_pass": all(gates.values()),
        "wrong_acc": wrong_acc,
    }


def render_leaderboard_md(receipt: Dict[str, Any]) -> str:
    b = receipt["bench"]
    nas = receipt.get("nas_backbones") or {}
    lines = [
        "# CereWorld Multimodal Latent Encoder Leaderboard",
        "",
        f"- Schema: `{receipt['schema']}` | Generated: `{receipt['generated_utc']}`",
        f"- Device: `{b['device']}` | Params: `{b['params']:,}` | `d_latent={b['d_latent']}`",
        f"- **WrongAcc == {receipt['wrong_acc']}** | All gates pass: **{b['all_pass']}**",
        "",
        "## 4-Modality Bridge Metrics",
        "",
        "| Metric | Value | Gate |",
        "|---|---|---|",
        f"| initial_loss -> final_loss | `{b['initial_loss']}` -> `{b['final_loss']}` | {'PASS' if b['gates']['loss_dropped_40pct'] else 'FAIL'} |",
        f"| state24_recon_mse | `{b['state24_recon_mse']}` (< 0.05) | {'PASS' if b['gates']['state24_mse_lt_0.05'] else 'FAIL'} |",
        f"| causal_leak_max_abs_diff | `{b['causal_leak_max_abs_diff']}` (== 0.0) | {'PASS' if b['gates']['causal_leak_eq_0'] else 'FAIL'} |",
        f"| missing_modality_finite | `{b['missing_modality_finite']}` | {'PASS' if b['gates']['missing_modality_finite'] else 'FAIL'} |",
        f"| codebook_usage_pct | `{b['codebook_usage_pct']}%` | {'PASS' if b['gates']['codebook_usage_gt_0'] else 'FAIL'} |",
        f"| throughput | `{b['frames_per_sec']}` frames/s ({b['wall_s']}s) | LIVE |",
        "",
    ]
    if nas.get("present"):
        lines += [
            f"## NAS Multimodal Backbones (`{nas['ready_count']}/{nas['total_checked']}` ready)",
            "",
            "| Backbone | Present | Model Type | Hidden | Patch |",
            "|---|---|---|---|---|",
        ]
        for row in nas.get("backbones", []):
            lines.append(
                f"| `{row['model']}` | {'yes' if row['present'] else 'no'} "
                f"| `{row.get('model_type', '-')}` | `{row.get('hidden_size', '-')}` | `{row.get('patch_size', '-')}` |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def run_self_test() -> Dict[str, Any]:
    """100% hermetic CPU self-test (no NAS reads, temp dirs only)."""
    t0 = time.perf_counter()
    checks: Dict[str, bool] = {}

    # 1. Safety refusals
    bad_refused = True
    for bad in ("cuda:1", "cuda:2", "gpu1", "cere-t4", "mps"):
        try:
            validate_device(bad)
            bad_refused = False
        except SafetyError:
            pass
    checks["cuda1_refused"] = bad_refused
    checks["cpu_and_cuda0_allowed"] = (
        validate_device("cpu") == "cpu" and validate_device("cuda:0") == "cuda:0"
    )
    bl_refused = False
    try:
        _assert_safe_output(Path("/var/lib/axon-forge/telemetry/trainbench_baseline.json"))
    except SafetyError:
        bl_refused = True
    hb_refused = False
    try:
        _assert_safe_output(Path("/tmp/holdout_b_dump.json"))
    except SafetyError:
        hb_refused = True
    checks["frozen_baseline_and_holdout_refused"] = bl_refused and hb_refused

    # 2. Backward gradient flow across all 4 towers
    torch.manual_seed(7)
    m = CereWorldMultimodalEncoder()
    fr, db, dm, au, s24, dtgt = _make_coupled_batch(2, 4, torch.device("cpu"), 7)
    out = m(frames=fr, dom_boxes=db, dom_mask=dm, audio_affect=au, state24=s24)
    loss = (
        F.mse_loss(out["state24_recon"], s24)
        + F.binary_cross_entropy_with_logits(out["dom_heatmap_logits"], dtgt)
        + out["commit_loss"]
        + 0.01 * out["visual_logits"].pow(2).mean()
    )
    loss.backward()
    checks["all_4_towers_have_grads"] = all(
        any(p.grad is not None and torch.isfinite(p.grad).all().item() for p in tower.parameters())
        for tower in (m.visual_tower, m.dom_tower, m.audio_tower, m.state_bridge)
    )
    # Also test all-False fusion mask NaN guard
    z_zero, w_zero = m.fusion(
        [torch.zeros(2, 4, D_LATENT)] * 4,
        torch.zeros(4, dtype=torch.bool),
    )
    checks["all_false_fusion_nan_safe"] = bool(torch.isfinite(z_zero).all().item() and torch.isfinite(w_zero).all().item())

    # 3. Benchmark & causality proof
    bench = run_multimodal_bridge_bench(device="cpu", steps=25, seed=42)
    checks["bench_all_pass"] = bool(bench["all_pass"])
    checks["causal_leak_eq_0"] = bench["causal_leak_max_abs_diff"] == 0.0

    # 4. Hermetic JSON + Markdown output
    receipt = {
        "schema": SCHEMA,
        "generated_utc": _now_iso(),
        "bench": bench,
        "nas_backbones": {"present": False, "ready_count": 0, "total_checked": len(NAS_BACKBONES), "backbones": []},
        "wrong_acc": bench["wrong_acc"],
    }
    with tempfile.TemporaryDirectory() as td:
        jp = Path(td) / "receipt.json"
        mp = Path(td) / "leaderboard.md"
        jp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        mp.write_text(render_leaderboard_md(receipt), encoding="utf-8")
        checks["json_and_md_written"] = (
            json.loads(jp.read_text(encoding="utf-8"))["schema"] == SCHEMA
            and "CereWorld Multimodal Latent Encoder" in mp.read_text(encoding="utf-8")
        )

    wrong_acc = 0 if all(checks.values()) else 1
    return {
        "schema": SCHEMA,
        "self_test": "PASS" if wrong_acc == 0 else "FAIL",
        "checks": checks,
        "bench_summary": {
            "initial_loss": bench["initial_loss"],
            "final_loss": bench["final_loss"],
            "state24_recon_mse": bench["state24_recon_mse"],
            "causal_leak_max_abs_diff": bench["causal_leak_max_abs_diff"],
            "codebook_usage_pct": bench["codebook_usage_pct"],
            "frames_per_sec": bench["frames_per_sec"],
        },
        "wrong_acc": wrong_acc,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="CereWorld Multimodal Visual/DOM/Audio Latent Encoder Bridge")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--models-root", default=DEFAULT_MODELS_ROOT)
    ap.add_argument("--out-json", default=DEFAULT_RECEIPT)
    ap.add_argument("--out-md", default=DEFAULT_LEADERBOARD)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--json", action="store_true", dest="json_out")
    args = ap.parse_args(argv)

    try:
        dev = validate_device(args.device)
    except SafetyError as exc:
        print(f"SAFETY: {exc}", file=sys.stderr)
        return 2

    if args.self_test:
        st = run_self_test()
        print(json.dumps(st, indent=2))
        return 0 if st["wrong_acc"] == 0 else 1

    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    try:
        _assert_safe_output(out_json)
        _assert_safe_output(out_md)
    except SafetyError as exc:
        print(f"SAFETY: {exc}", file=sys.stderr)
        return 2

    bench = run_multimodal_bridge_bench(device=dev, steps=args.steps, seed=args.seed)
    nas = probe_nas_multimodal_backbones(Path(args.models_root))
    receipt: Dict[str, Any] = {
        "schema": SCHEMA,
        "generated_utc": _now_iso(),
        "device": dev,
        "bench": bench,
        "nas_backbones": nas,
        "wall_s": bench["wall_s"],
        "wrong_acc": bench["wrong_acc"],
    }
    receipt["sha256"] = hashlib.sha256(
        json.dumps(receipt, sort_keys=True).encode("utf-8")
    ).hexdigest()

    if args.write:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        out_md.write_text(render_leaderboard_md(receipt), encoding="utf-8")

    if args.json_out or not args.write:
        print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0 if receipt["wrong_acc"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
