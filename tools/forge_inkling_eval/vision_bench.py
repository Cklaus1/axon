#!/usr/bin/env python3
"""Vision Perception Shootout — 'How to See' 6-algorithm benchmark.

Compares 6 distinct vision encoder architectures on 4 perception tasks
(motion velocity, occlusion count, small-detail bbox localization, and
static vs subtle-edit change detection) using deterministic synthetic clips
of shape [B, T=8, C=3, H=32, W=32].

Safety invariants:
  * assert_primary_device() allows only 'cpu', 'cuda', or 'cuda:0'.
  * atomic_write_text() refuses symlinks and any *_baseline.json filename.
  * Deterministic synthetic dataset — zero external downloads or network I/O.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SCHEMA = "axon.forge.vision_bench/1"

FEATURE_DIM = 64
CLIP_T, CLIP_C, CLIP_H, CLIP_W = 8, 3, 32, 32
BOTTLENECK = 32
PATCH_GRID = 4  # 4x4 grid of 8x8 patches over 32x32 frame
TOKENS_DENSE = CLIP_T * PATCH_GRID * PATCH_GRID  # 128

TASK_NAMES = (
    "motion_velocity",
    "occlusion_count",
    "small_detail_bbox",
    "static_change_detect",
)


# ── Safety guards ─────────────────────────────────────────────────────────────
def assert_primary_device(device: str) -> torch.device:
    """Allow only 'cpu', 'cuda', or 'cuda:0'. Raise ValueError otherwise."""
    dev = str(device).strip().lower()
    if dev == "cpu":
        return torch.device("cpu")
    if dev in ("cuda", "cuda:0"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        return torch.device("cuda:0")
    raise ValueError(
        f"Refusing device '{device}': only 'cpu', 'cuda', or 'cuda:0' allowed"
    )


def resolve_device(device_arg: str) -> torch.device:
    """Resolve 'auto' to cuda:0 if available else cpu; enforce primary device guard."""
    if str(device_arg).strip().lower() == "auto":
        return torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    return assert_primary_device(device_arg)


def atomic_write_text(path: Path, text: str) -> None:
    """Write text atomically via tempfile + os.replace.

    Refuses symlinks and any filename ending with '_baseline.json'.
    """
    path = Path(path)
    if path.name.endswith("_baseline.json"):
        raise ValueError(f"Refusing to write baseline file: {path.name!r}")
    if path.is_symlink():
        raise ValueError(f"Refusing to write through symlink: {path!r}")
    path = Path(os.path.abspath(str(path)))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_path = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(tmp_fd, "wb") as f:
            f.write(text.encode("utf-8"))
        os.replace(tmp_path, str(path))
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _enc_layer(d: int, nhead: int = 4, layers: int = 1) -> nn.Sequential:
    """Lightweight TransformerEncoderLayer stack with dropout=0 for determinism."""
    return nn.Sequential(
        *[
            nn.TransformerEncoderLayer(
                d_model=d,
                nhead=nhead,
                dim_feedforward=2 * d,
                dropout=0.0,
                batch_first=True,
                norm_first=True,
                activation="gelu",
            )
            for _ in range(layers)
        ]
    )


# ── Common encoder interface ──────────────────────────────────────────────────
class VisionEncoderAlgorithm(nn.Module):
    """Base interface for all competing vision perception algorithms.

    encode(clips: [B, T=8, C=3, H=32, W=32]) -> (features [B, D=64], tokens_per_clip: int)
    """

    name: str = "base"
    family: str = "base"

    def __init__(self, d_model: int = FEATURE_DIM):
        super().__init__()
        self.d_model = d_model

    def encode(self, clips: torch.Tensor) -> Tuple[torch.Tensor, int]:
        raise NotImplementedError


# ── 1) dense_vit_patch ────────────────────────────────────────────────────────
class DenseViTPatch(VisionEncoderAlgorithm):
    """Fixed 4x4 patch grid every frame (128 tokens) + Transformer + mean pool."""

    name = "dense_vit_patch"
    family = "dense_transformer"

    def __init__(self, d_model: int = FEATURE_DIM):
        super().__init__(d_model)
        d = BOTTLENECK
        self.patch_embed = nn.Conv2d(CLIP_C, d, kernel_size=8, stride=8)
        self.pos = nn.Parameter(torch.zeros(1, TOKENS_DENSE, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.encoder = _enc_layer(d, layers=2)
        self.head = nn.Linear(d, d_model)

    def encode(self, clips: torch.Tensor) -> Tuple[torch.Tensor, int]:
        B, T, C, H, W = clips.shape
        x = clips.reshape(B * T, C, H, W)
        tok = self.patch_embed(x).flatten(2).transpose(1, 2)  # [B*T, 16, d]
        tok = tok.reshape(B, T * PATCH_GRID * PATCH_GRID, -1) + self.pos
        tok = self.encoder(tok)
        return self.head(tok.mean(dim=1)), TOKENS_DENSE


# ── 2) event_motion_retina ────────────────────────────────────────────────────
class EventMotionRetina(VisionEncoderAlgorithm):
    """Event-driven sparse retina: keyframe t=0 anchor + active frame-delta patches.

    Computes frame-to-frame delta energy per 8x8 patch across frames 1..T-1.
    Only patches exceeding `threshold` are packed into the sparse transformer,
    so static clips run on ONLY the 16 anchor tokens (8x token reduction).
    """

    name = "event_motion_retina"
    family = "event_sparse"

    def __init__(self, d_model: int = FEATURE_DIM, threshold: float = 0.02):
        super().__init__(d_model)
        d = BOTTLENECK
        self.threshold = threshold
        self.anchor_embed = nn.Conv2d(CLIP_C, d, kernel_size=8, stride=8)
        self.delta_embed = nn.Conv2d(CLIP_C, d, kernel_size=8, stride=8)
        self.pos_anchor = nn.Parameter(torch.zeros(1, PATCH_GRID * PATCH_GRID, d))
        self.pos_delta = nn.Parameter(
            torch.zeros(1, (CLIP_T - 1) * PATCH_GRID * PATCH_GRID, d)
        )
        nn.init.trunc_normal_(self.pos_anchor, std=0.02)
        nn.init.trunc_normal_(self.pos_delta, std=0.02)
        self.encoder = _enc_layer(d, layers=1)
        self.motion_gate = nn.Linear(2, d)
        self.head = nn.Linear(2 * d, d_model)

    def encode(self, clips: torch.Tensor) -> Tuple[torch.Tensor, int]:
        B, T, C, H, W = clips.shape
        anchor = self.anchor_embed(clips[:, 0]).flatten(2).transpose(1, 2) + self.pos_anchor
        n_anchor = anchor.shape[1]  # 16

        # Frame-to-frame RGB diffs: [B, T-1, C, H, W]
        diffs = clips[:, 1:] - clips[:, :-1]
        diff_energy = diffs.abs().amax(dim=2)  # [B, T-1, H, W]
        # Per-frame 4x4 patch activity: [B, T-1, 16]
        patch_max = F.max_pool2d(
            diff_energy.reshape(B * (T - 1), 1, H, W), kernel_size=8, stride=8
        ).reshape(B, (T - 1) * PATCH_GRID * PATCH_GRID)
        active_mask = patch_max > self.threshold  # [B, 112]
        active_counts = active_mask.sum(dim=1)  # [B]
        max_active = int(active_counts.max().item())
        mean_active = int(round(active_counts.float().mean().item()))
        used_tokens = n_anchor + mean_active

        # Explicit global motion energy stats (helps static vs subtle-change discrimination)
        total_energy = patch_max.amax(dim=1, keepdim=True)
        frac_active = active_counts.float().unsqueeze(1) / float(patch_max.shape[1])
        stat_emb = self.motion_gate(torch.cat([total_energy, frac_active], dim=1))

        if max_active == 0:
            # Pure static batch: skip delta embedding and delta attention completely!
            enc_anchor = self.encoder(anchor)
            pooled_anchor = enc_anchor.mean(dim=1)
            pooled_delta = stat_emb
            return self.head(torch.cat([pooled_anchor, pooled_delta], dim=1)), used_tokens

        # Embed deltas and pack top-max_active active tokens per clip
        d_tok = (
            self.delta_embed(diffs.reshape(B * (T - 1), C, H, W))
            .flatten(2)
            .transpose(1, 2)
            .reshape(B, (T - 1) * PATCH_GRID * PATCH_GRID, -1)
            + self.pos_delta
        )
        # Select top `max_active` patches by energy, zeroing inactive slots
        top_vals, top_idx = patch_max.topk(max_active, dim=1)
        top_active = (top_vals > self.threshold).float().unsqueeze(-1)  # [B, M, 1]
        packed_delta = d_tok.gather(
            1, top_idx.unsqueeze(-1).expand(-1, -1, d_tok.shape[-1])
        ) * top_active

        tok = self.encoder(torch.cat([anchor, packed_delta], dim=1))
        pooled_anchor = tok[:, :n_anchor].mean(dim=1)
        denom = top_active.sum(dim=1).clamp_min(1.0)
        pooled_delta = (tok[:, n_anchor:] * top_active).sum(dim=1) / denom + stat_emb
        return self.head(torch.cat([pooled_anchor, pooled_delta], dim=1)), used_tokens


# ── 3) foveated_pyramid ───────────────────────────────────────────────────────
class FoveatedPyramid(VisionEncoderAlgorithm):
    """Coarse 4x4 spatiotemporal periphery (16 tokens) + saliency-centered 12x12
    high-res foveal crop (9 tokens) + fovea coordinate embedding = 25 tokens."""

    name = "foveated_pyramid"
    family = "foveated"

    def __init__(self, d_model: int = FEATURE_DIM):
        super().__init__(d_model)
        d = BOTTLENECK
        in_ch = CLIP_C * 4  # [t=0, t=mid, t=last, max-abs-diff]
        self.coarse = nn.Conv2d(in_ch, d, kernel_size=8, stride=8)  # 4x4 = 16
        self.fine = nn.Conv2d(in_ch, d, kernel_size=4, stride=4)  # 12x12 -> 3x3 = 9
        self.pos_c = nn.Parameter(torch.zeros(1, 16, d))
        self.pos_f = nn.Parameter(torch.zeros(1, 9, d))
        self.coord_embed = nn.Linear(2, d)
        nn.init.trunc_normal_(self.pos_c, std=0.02)
        nn.init.trunc_normal_(self.pos_f, std=0.02)
        self.encoder = _enc_layer(d, layers=2)
        self.head = nn.Linear(d, d_model)

    def encode(self, clips: torch.Tensor) -> Tuple[torch.Tensor, int]:
        B, T, C, H, W = clips.shape
        temporal_diff = (clips[:, 1:] - clips[:, :-1]).abs().amax(dim=1)  # [B, C, H, W]
        stacked = torch.cat(
            [clips[:, 0], clips[:, T // 2], clips[:, -1], temporal_diff], dim=1
        )  # [B, 4C, H, W]

        # Saliency map combines temporal change + spatial high-contrast peak
        sal = temporal_diff.mean(dim=1) + 0.5 * clips[:, -1].abs().mean(dim=1)  # [B, H, W]
        idx = sal.flatten(1).argmax(dim=1)
        cy = (idx // W - 6).clamp(0, H - 12)
        cx = (idx % W - 6).clamp(0, W - 12)

        crops = [
            stacked[b, :, int(cy[b].item()):int(cy[b].item()) + 12,
                    int(cx[b].item()):int(cx[b].item()) + 12]
            for b in range(B)
        ]
        crop = torch.stack(crops, dim=0)  # [B, 4C, 12, 12]
        coords = torch.stack(
            [(cx.float() + 6.0) / float(W), (cy.float() + 6.0) / float(H)], dim=1
        )  # [B, 2]
        coord_emb = self.coord_embed(coords).unsqueeze(1)  # [B, 1, d]

        coarse_tok = self.coarse(stacked).flatten(2).transpose(1, 2) + self.pos_c
        fine_tok = self.fine(crop).flatten(2).transpose(1, 2) + self.pos_f + coord_emb
        tok = self.encoder(torch.cat([coarse_tok, fine_tok], dim=1))
        return self.head(tok.mean(dim=1)), 16 + 9


# ── 4) slot_object_attention ──────────────────────────────────────────────────
class SlotObjectAttention(VisionEncoderAlgorithm):
    """3-iteration competitive SlotAttention compressing 128 patches into K=8 slots."""

    name = "slot_object_attention"
    family = "object_centric"

    def __init__(self, d_model: int = FEATURE_DIM, num_slots: int = 8, n_iters: int = 3):
        super().__init__(d_model)
        d = BOTTLENECK
        self.K = num_slots
        self.n_iters = n_iters
        self.patch_embed = nn.Conv2d(CLIP_C, d, kernel_size=8, stride=8)
        self.pos = nn.Parameter(torch.zeros(1, TOKENS_DENSE, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.slots_mu = nn.Parameter(torch.randn(1, self.K, d) * 0.25)
        self.norm_inputs = nn.LayerNorm(d)
        self.norm_slots = nn.LayerNorm(d)
        self.norm_mlp = nn.LayerNorm(d)
        self.to_q = nn.Linear(d, d, bias=False)
        self.to_k = nn.Linear(d, d, bias=False)
        self.to_v = nn.Linear(d, d, bias=False)
        self.gru = nn.GRUCell(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.slot_readout = nn.Linear(self.K * d, d_model)

    def encode(self, clips: torch.Tensor) -> Tuple[torch.Tensor, int]:
        B, T, C, H, W = clips.shape
        x = clips.reshape(B * T, C, H, W)
        inputs = self.patch_embed(x).flatten(2).transpose(1, 2)
        inputs = self.norm_inputs(inputs.reshape(B, TOKENS_DENSE, -1) + self.pos)
        k = self.to_k(inputs)  # [B, N, d]
        v = self.to_v(inputs)  # [B, N, d]
        scale = 1.0 / math.sqrt(k.shape[-1])

        slots = self.slots_mu.expand(B, -1, -1)  # [B, K, d]
        for _ in range(self.n_iters):
            slots_prev = slots
            q = self.to_q(self.norm_slots(slots))  # [B, K, d]
            logits = torch.bmm(q, k.transpose(1, 2)) * scale  # [B, K, N]
            # Competitive softmax over slots (dim=1), then weighted mean over inputs
            attn = F.softmax(logits, dim=1)
            attn = attn / (attn.sum(dim=-1, keepdim=True) + 1e-8)
            updates = torch.bmm(attn, v)  # [B, K, d]
            slots = self.gru(
                updates.reshape(B * self.K, -1), slots_prev.reshape(B * self.K, -1)
            ).reshape(B, self.K, -1)
            slots = slots + self.mlp(self.norm_mlp(slots))

        # Bottleneck compresses 128 patches into K=8 object slots (linear O(K*N))
        return self.slot_readout(slots.reshape(B, -1)), self.K * 4


# ── 5) tome_token_merge ───────────────────────────────────────────────────────
class TomeTokenMerge(VisionEncoderAlgorithm):
    """Patch tokens with true 50% cosine bipartite Token Merging mid-encoder (128 -> 64)."""

    name = "tome_token_merge"
    family = "token_merging"

    def __init__(self, d_model: int = FEATURE_DIM):
        super().__init__(d_model)
        d = BOTTLENECK
        self.patch_embed = nn.Conv2d(CLIP_C, d, kernel_size=8, stride=8)
        self.pos = nn.Parameter(torch.zeros(1, TOKENS_DENSE, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.pre_merge = _enc_layer(d, layers=1)
        self.post_merge = _enc_layer(d, layers=1)
        self.head = nn.Linear(d, d_model)

    def encode(self, clips: torch.Tensor) -> Tuple[torch.Tensor, int]:
        B, T, C, H, W = clips.shape
        x = clips.reshape(B * T, C, H, W)
        tok = self.patch_embed(x).flatten(2).transpose(1, 2)
        tok = tok.reshape(B, TOKENS_DENSE, -1) + self.pos
        tok = self.pre_merge(tok)  # [B, 128, d]

        # Bipartite soft matching: merge every set_b token into its closest set_a partner
        set_a = tok[:, 0::2]  # [B, 64, d]
        set_b = tok[:, 1::2]  # [B, 64, d]
        a_norm = F.normalize(set_a, dim=-1)
        b_norm = F.normalize(set_b, dim=-1)
        sim = torch.bmm(b_norm, a_norm.transpose(1, 2))  # [B, 64, 64]
        best_a = sim.argmax(dim=-1)  # [B, 64]

        # Scatter-average matched set_b tokens into set_a -> exact 50% token count (64)
        d = set_a.shape[-1]
        merged = set_a.clone()
        counts = torch.ones(B, set_a.shape[1], 1, device=clips.device, dtype=tok.dtype)
        merged.scatter_add_(1, best_a.unsqueeze(-1).expand(-1, -1, d), set_b)
        counts.scatter_add_(
            1,
            best_a.unsqueeze(-1),
            torch.ones(B, set_b.shape[1], 1, device=clips.device, dtype=tok.dtype),
        )
        merged = merged / counts  # [B, 64, d]
        merged = self.post_merge(merged)
        return self.head(merged.mean(dim=1)), int(merged.shape[1])


# ── 6) vjepa_householder_tubelet ──────────────────────────────────────────────
class VJEPAHouseholderTubelet(VisionEncoderAlgorithm):
    """3D RGB spatiotemporal tubelet (2x8x8 -> 64 tokens) + exact O(d) 2-reflection
    Householder orthogonal mixer + Mish activation + damped residual (0.72)."""

    name = "vjepa_householder_tubelet"
    family = "tubelet_orthogonal"

    def __init__(self, d_model: int = FEATURE_DIM):
        super().__init__(d_model)
        d = BOTTLENECK
        # Conv3d over full RGB clips [B, 3, T=8, H=32, W=32] -> [B, d, 4, 4, 4] = 64 tubelets
        self.tubelet = nn.Conv3d(CLIP_C, d, kernel_size=(2, 8, 8), stride=(2, 8, 8))
        self.pos = nn.Parameter(torch.zeros(1, 64, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        # 2-reflection Householder orthogonal vectors for channel & token mixing
        self.v1 = nn.Parameter(torch.randn(d) * 0.2)
        self.v2 = nn.Parameter(torch.randn(d) * 0.2)
        self.tok_v1 = nn.Parameter(torch.randn(64) * 0.2)
        self.tok_v2 = nn.Parameter(torch.randn(64) * 0.2)
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.Mish(), nn.Linear(2 * d, d))
        self.head = nn.Linear(d, d_model)
        self.resid_damp = 0.72

    @staticmethod
    def _reflect(z: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Exact O(d) Householder reflection: H(v)z = z - 2 (<z,v> / ||v||^2) v."""
        denom = (v * v).sum() + 1e-8
        dot = (z * v).sum(dim=-1, keepdim=True)
        return z - (2.0 * dot / denom) * v

    def _two_reflection_ortho(
        self, z: torch.Tensor, v1: torch.Tensor, v2: torch.Tensor
    ) -> torch.Tensor:
        return self._reflect(self._reflect(z, v1), v2)

    def encode(self, clips: torch.Tensor) -> Tuple[torch.Tensor, int]:
        # clips: [B, T, C, H, W] -> [B, C, T, H, W] for Conv3d
        x = clips.permute(0, 2, 1, 3, 4).contiguous()
        feat = self.tubelet(x).flatten(2).transpose(1, 2) + self.pos  # [B, 64, d]

        # Token-axis 2-reflection orthogonal mixing + damped residual
        tok_mixed = self._two_reflection_ortho(
            self.norm1(feat).transpose(1, 2), self.tok_v1, self.tok_v2
        ).transpose(1, 2)
        feat = feat + self.resid_damp * F.mish(tok_mixed)

        # Channel-axis 2-reflection orthogonal mixing + Mish FFN + damped residual
        ch_mixed = self._two_reflection_ortho(self.norm2(feat), self.v1, self.v2)
        feat = feat + self.resid_damp * self.ffn(ch_mixed)
        return self.head(feat.mean(dim=1)), int(feat.shape[1])


# ── Synthetic 4-task benchmark dataset ────────────────────────────────────────
def _make_motion_clip(rng: random.Random) -> Tuple[torch.Tensor, torch.Tensor]:
    """Task 0: Moving colored block with known normalized velocity (vx, vy) in [-1, 1]."""
    clip = torch.zeros(CLIP_T, CLIP_C, CLIP_H, CLIP_W)
    sx = rng.uniform(5.0, 22.0)
    sy = rng.uniform(5.0, 22.0)
    vx = rng.uniform(-2.0, 2.0)
    vy = rng.uniform(-2.0, 2.0)
    size = rng.randint(4, 6)
    color = torch.tensor(
        [rng.uniform(0.4, 1.0), rng.uniform(0.4, 1.0), rng.uniform(0.4, 1.0)]
    )
    for t in range(CLIP_T):
        x = int(round(sx + vx * t)) % (CLIP_W - size)
        y = int(round(sy + vy * t)) % (CLIP_H - size)
        clip[t, :, y : y + size, x : x + size] = color.view(3, 1, 1)
    return clip, torch.tensor([vx / 2.0, vy / 2.0], dtype=torch.float32)


def _make_occlusion_clip(rng: random.Random) -> Tuple[torch.Tensor, int]:
    """Task 1: Count 1..4 objects when an occluder bar hides objects mid-clip."""
    clip = torch.zeros(CLIP_T, CLIP_C, CLIP_H, CLIP_W)
    n_obj = rng.randint(1, 4)
    # Place objects on non-overlapping grid cells so count is unambiguous
    cells = [(r, c) for r in range(4) for c in range(4)]
    rng.shuffle(cells)
    chosen = cells[:n_obj]
    bar_x = rng.randint(10, 20)
    for r, c in chosen:
        oy = r * 8 + rng.randint(1, 3)
        ox = c * 8 + rng.randint(1, 3)
        col = torch.tensor(
            [rng.uniform(0.5, 1.0), rng.uniform(0.5, 1.0), rng.uniform(0.5, 1.0)]
        )
        for t in range(CLIP_T):
            clip[t, :, oy : oy + 4, ox : ox + 4] = col.view(3, 1, 1)
    # Vertical occluder bar sweeps across frames 2..5
    for t in range(2, 6):
        bx = min(CLIP_W - 6, max(0, bar_x + (t - 3) * 2))
        clip[t, :, :, bx : bx + 6] = -0.8
    return clip, n_obj - 1  # class index 0..3


def _make_small_detail_clip(rng: random.Random) -> Tuple[torch.Tensor, torch.Tensor]:
    """Task 2: Tiny 4x4 high-contrast UI icon on a cluttered canvas -> (cx, cy) in [0,1]."""
    clip = torch.zeros(CLIP_T, CLIP_C, CLIP_H, CLIP_W)
    # Static low-contrast clutter patches
    for _ in range(6):
        cx = rng.randint(0, CLIP_W - 6)
        cy = rng.randint(0, CLIP_H - 6)
        val = rng.uniform(0.15, 0.35)
        clip[:, :, cy : cy + 5, cx : cx + 5] = val
    # High-contrast 4x4 target icon (bright red-yellow signature)
    tx = rng.randint(2, CLIP_W - 6)
    ty = rng.randint(2, CLIP_H - 6)
    target_col = torch.tensor([1.0, 0.9, 0.1]).view(1, 3, 1, 1)
    clip[:, :, ty : ty + 4, tx : tx + 4] = target_col
    # Normalized center in [0, 1]
    center = torch.tensor(
        [(tx + 2.0) / float(CLIP_W), (ty + 2.0) / float(CLIP_H)], dtype=torch.float32
    )
    return clip, center


def _make_change_detect_clip(
    rng: random.Random, force_changed: bool | None = None
) -> Tuple[torch.Tensor, float]:
    """Task 3: 50% truly static clips, 50% subtle 1-patch edit at t >= 4."""
    is_changed = (rng.random() < 0.5) if force_changed is None else bool(force_changed)
    clip = torch.zeros(CLIP_T, CLIP_C, CLIP_H, CLIP_W)
    for _ in range(3):
        bx = rng.randint(1, CLIP_W - 7)
        by = rng.randint(1, CLIP_H - 7)
        val = rng.uniform(0.25, 0.55)
        clip[:, :, by : by + 5, bx : bx + 5] = val
    if is_changed:
        cx = rng.randint(0, CLIP_W - 4)
        cy = rng.randint(0, CLIP_H - 4)
        clip[4:, 0, cy : cy + 4, cx : cx + 4] = 1.0
        clip[4:, 1, cy : cy + 4, cx : cx + 4] = 0.85
    return clip, (1.0 if is_changed else 0.0)


def generate_dataset(n_samples: int, seed: int = 42) -> Dict[str, torch.Tensor]:
    """Build deterministic tensor dataset containing balanced examples across all 4 tasks."""
    rng = random.Random(seed)
    per_task = max(4, n_samples // 4)
    clips: List[torch.Tensor] = []
    task_ids: List[int] = []
    vel_targets: List[torch.Tensor] = []
    occ_targets: List[int] = []
    bbox_targets: List[torch.Tensor] = []
    change_targets: List[float] = []

    for i in range(per_task):
        # Task 0: motion velocity
        c0, v0 = _make_motion_clip(rng)
        clips.append(c0)
        task_ids.append(0)
        vel_targets.append(v0)
        occ_targets.append(0)
        bbox_targets.append(torch.zeros(2))
        change_targets.append(0.0)

        # Task 1: occlusion count
        c1, o1 = _make_occlusion_clip(rng)
        clips.append(c1)
        task_ids.append(1)
        vel_targets.append(torch.zeros(2))
        occ_targets.append(o1)
        bbox_targets.append(torch.zeros(2))
        change_targets.append(0.0)

        # Task 2: small-detail bbox
        c2, b2 = _make_small_detail_clip(rng)
        clips.append(c2)
        task_ids.append(2)
        vel_targets.append(torch.zeros(2))
        occ_targets.append(0)
        bbox_targets.append(b2)
        change_targets.append(0.0)

        # Task 3: exact 50/50 static vs subtle edit
        c3, ch3 = _make_change_detect_clip(rng, force_changed=(i % 2 == 1))
        clips.append(c3)
        task_ids.append(3)
        vel_targets.append(torch.zeros(2))
        occ_targets.append(0)
        bbox_targets.append(torch.zeros(2))
        change_targets.append(ch3)

    return {
        "clips": torch.stack(clips, dim=0),
        "task_id": torch.tensor(task_ids, dtype=torch.long),
        "motion_vel": torch.stack(vel_targets, dim=0),
        "occlusion_count": torch.tensor(occ_targets, dtype=torch.long),
        "bbox_center": torch.stack(bbox_targets, dim=0),
        "is_changed": torch.tensor(change_targets, dtype=torch.float32),
    }


def _box_iou_4x4(pred_center: torch.Tensor, true_center: torch.Tensor) -> torch.Tensor:
    """Compute exact box IoU between predicted and ground-truth 4x4 boxes on 32x32 grid."""
    half = 2.0 / float(CLIP_W)
    px1 = (pred_center[:, 0] - half).clamp(0.0, 1.0)
    py1 = (pred_center[:, 1] - half).clamp(0.0, 1.0)
    px2 = (pred_center[:, 0] + half).clamp(0.0, 1.0)
    py2 = (pred_center[:, 1] + half).clamp(0.0, 1.0)

    tx1 = (true_center[:, 0] - half).clamp(0.0, 1.0)
    ty1 = (true_center[:, 1] - half).clamp(0.0, 1.0)
    tx2 = (true_center[:, 0] + half).clamp(0.0, 1.0)
    ty2 = (true_center[:, 1] + half).clamp(0.0, 1.0)

    inter_w = (torch.minimum(px2, tx2) - torch.maximum(px1, tx1)).clamp_min(0.0)
    inter_h = (torch.minimum(py2, ty2) - torch.maximum(py1, ty1)).clamp_min(0.0)
    inter = inter_w * inter_h
    area_p = (px2 - px1).clamp_min(0.0) * (py2 - py1).clamp_min(0.0)
    area_t = (tx2 - tx1).clamp_min(0.0) * (ty2 - ty1).clamp_min(0.0)
    union = (area_p + area_t - inter).clamp_min(1e-8)
    return (inter / union).clamp(0.0, 1.0)


# ── Multi-task wrapper & benchmark harness ────────────────────────────────────
class MultiTaskVisionProbe(nn.Module):
    """Lightweight shared multi-task heads attached to any VisionEncoderAlgorithm."""

    def __init__(self, encoder: VisionEncoderAlgorithm):
        super().__init__()
        self.encoder = encoder
        d = encoder.d_model
        self.motion_head = nn.Linear(d, 2)
        self.occlusion_head = nn.Linear(d, 4)
        self.bbox_head = nn.Linear(d, 2)
        self.change_head = nn.Linear(d, 1)

    def forward(self, clips: torch.Tensor) -> Tuple[Dict[str, torch.Tensor], int]:
        feat, tokens = self.encoder.encode(clips)
        return (
            {
                "features": feat,
                "motion": torch.tanh(self.motion_head(feat)),
                "occlusion": self.occlusion_head(feat),
                "bbox": torch.sigmoid(self.bbox_head(feat)),
                "change": self.change_head(feat).squeeze(-1),
            },
            tokens,
        )


def build_algorithms() -> List[VisionEncoderAlgorithm]:
    return [
        DenseViTPatch(FEATURE_DIM),
        EventMotionRetina(FEATURE_DIM),
        FoveatedPyramid(FEATURE_DIM),
        SlotObjectAttention(FEATURE_DIM),
        TomeTokenMerge(FEATURE_DIM),
        VJEPAHouseholderTubelet(FEATURE_DIM),
    ]


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def evaluate_algorithm(
    encoder: VisionEncoderAlgorithm,
    train_data: Dict[str, torch.Tensor],
    val_data: Dict[str, torch.Tensor],
    device: torch.device,
    steps: int,
    batch_size: int,
    seed: int,
) -> Dict[str, Any]:
    """Train encoder + multi-task heads for `steps` and evaluate on held-out val split."""
    _set_deterministic_seed(seed)
    model = MultiTaskVisionProbe(encoder).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)

    n_train = train_data["clips"].shape[0]
    bs = min(batch_size, n_train)
    gen = torch.Generator().manual_seed(seed + 101)

    model.train()
    for _ in range(steps):
        idx = torch.randint(0, n_train, (bs,), generator=gen)
        clips = train_data["clips"][idx].to(device)
        tid = train_data["task_id"][idx].to(device)
        vel = train_data["motion_vel"][idx].to(device)
        occ = train_data["occlusion_count"][idx].to(device)
        bbox = train_data["bbox_center"][idx].to(device)
        chg = train_data["is_changed"][idx].to(device)

        out, _ = model(clips)
        loss = torch.tensor(0.0, device=device)
        m0 = tid == 0
        if m0.any():
            loss = loss + F.smooth_l1_loss(out["motion"][m0], vel[m0])
        m1 = tid == 1
        if m1.any():
            loss = loss + F.cross_entropy(out["occlusion"][m1], occ[m1])
        m2 = tid == 2
        if m2.any():
            loss = loss + 2.0 * F.smooth_l1_loss(out["bbox"][m2], bbox[m2])
        m3 = tid == 3
        if m3.any():
            loss = loss + F.binary_cross_entropy_with_logits(out["change"][m3], chg[m3])

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

    # Evaluation + wall-clock encode latency measurement
    model.eval()
    wrong_acc = 0
    val_clips = val_data["clips"].to(device)
    val_tid = val_data["task_id"].to(device)
    val_vel = val_data["motion_vel"].to(device)
    val_occ = val_data["occlusion_count"].to(device)
    val_bbox = val_data["bbox_center"].to(device)
    val_chg = val_data["is_changed"].to(device)

    with torch.no_grad():
        # Warmup encode
        warm_batch = val_clips[: min(batch_size, val_clips.shape[0])]
        _ = model.encoder.encode(warm_batch)
        _sync_device(device)

        n_timing = 5
        t0 = time.perf_counter()
        for _ in range(n_timing):
            feat_sample, _ = model.encoder.encode(warm_batch)
        _sync_device(device)
        encode_ms = ((time.perf_counter() - t0) * 1000.0) / n_timing

        out, tokens_per_clip = model(val_clips)
        feat = out["features"]

        # Integrity checks (WrongAcc == 0)
        if not torch.isfinite(feat).all() or not torch.isfinite(feat_sample).all():
            wrong_acc += 1
        if tuple(feat.shape) != (val_clips.shape[0], FEATURE_DIM):
            wrong_acc += 1
        if int(tokens_per_clip) <= 0:
            wrong_acc += 1

        # Static clip token check
        static_mask = (val_tid == 3) & (val_chg < 0.5)
        static_tokens_per_clip = int(tokens_per_clip)
        if static_mask.any():
            _, static_tokens_per_clip = model.encoder.encode(val_clips[static_mask])
            if static_tokens_per_clip <= 0:
                wrong_acc += 1

        # Task 0: motion velocity accuracy (L2 error < 0.45 in normalized [-1, 1] space)
        m0 = val_tid == 0
        vel_err = torch.linalg.norm(out["motion"][m0] - val_vel[m0], dim=-1)
        motion_acc = float((vel_err < 0.45).float().mean().item())

        # Task 1: occlusion count exact accuracy
        m1 = val_tid == 1
        occ_pred = out["occlusion"][m1].argmax(dim=-1)
        occlusion_count_acc = float((occ_pred == val_occ[m1]).float().mean().item())

        # Task 2: small-detail 4x4 bbox IoU
        m2 = val_tid == 2
        small_detail_iou = float(
            _box_iou_4x4(out["bbox"][m2], val_bbox[m2]).mean().item()
        )

        # Task 3: static vs subtle-edit change detection & static hallucination rate
        m3 = val_tid == 3
        chg_prob = torch.sigmoid(out["change"][m3])
        chg_pred = (chg_prob >= 0.5).float()
        change_detect_acc = float((chg_pred == val_chg[m3]).float().mean().item())
        static_sub = val_chg[m3] < 0.5
        static_hallucination_rate = float(
            chg_pred[static_sub].mean().item() if static_sub.any() else 0.0
        )

    for metric_val in (
        motion_acc,
        occlusion_count_acc,
        small_detail_iou,
        change_detect_acc,
        static_hallucination_rate,
    ):
        if not math.isfinite(metric_val) or metric_val < 0.0 or metric_val > 1.0:
            wrong_acc += 1

    task_accuracy = (
        motion_acc + occlusion_count_acc + small_detail_iou + change_detect_acc
    ) / 4.0
    accuracy_per_ktok = task_accuracy / max(float(tokens_per_clip) / 1000.0, 1e-6)
    param_count = sum(p.numel() for p in encoder.parameters())

    return {
        "algorithm": encoder.name,
        "family": encoder.family,
        "params": int(param_count),
        "motion_acc": round(motion_acc, 4),
        "occlusion_count_acc": round(occlusion_count_acc, 4),
        "small_detail_iou": round(small_detail_iou, 4),
        "change_detect_acc": round(change_detect_acc, 4),
        "static_hallucination_rate": round(static_hallucination_rate, 4),
        "task_accuracy": round(task_accuracy, 4),
        "tokens_per_clip": int(tokens_per_clip),
        "static_tokens_per_clip": int(static_tokens_per_clip),
        "encode_ms": round(encode_ms, 3),
        "accuracy_per_ktok": round(accuracy_per_ktok, 3),
        "wrong_acc": int(wrong_acc),
    }


def score_and_rank(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Compute composite_score (0..100) and rank algorithms descending."""
    min_tok = min(r["tokens_per_clip"] for r in results)
    min_ms = min(max(r["encode_ms"], 1e-3) for r in results)
    scored: List[Dict[str, Any]] = []
    for r in results:
        tok_eff = min(1.0, float(min_tok) / max(float(r["tokens_per_clip"]), 1.0))
        lat_eff = min(1.0, float(min_ms) / max(float(r["encode_ms"]), 1e-3))
        composite = 100.0 * (
            0.65 * r["task_accuracy"]
            + 0.15 * (1.0 - r["static_hallucination_rate"])
            + 0.12 * tok_eff
            + 0.08 * lat_eff
        )
        row = dict(r)
        row["token_efficiency"] = round(tok_eff, 4)
        row["latency_efficiency"] = round(lat_eff, 4)
        row["composite_score"] = round(composite, 2)
        scored.append(row)
    scored.sort(key=lambda x: (-x["composite_score"], -x["task_accuracy"], x["encode_ms"]))
    for rank, row in enumerate(scored, start=1):
        row["rank"] = rank
    return scored


def render_markdown(report: Dict[str, Any]) -> str:
    lines = [
        "# VisionBench — 'How to See' 6-Algorithm Perception Shootout",
        "",
        f"- **Generated (UTC):** `{report['ts_utc']}`",
        f"- **Device:** `{report['device']}` | **Steps:** `{report['steps']}` | **Seed:** `{report['seed']}`",
        f"- **Winner:** `{report['winner']}` (`composite={report['leaderboard'][0]['composite_score']:.2f}`) | **WrongAcc:** `{report['wrong_acc']}`",
        "",
        "| Rank | Algorithm | Family | Composite | Task Acc | Motion | Occlusion | Small-Detail IoU | Change Acc | Static Halluc | Tok/Clip (Static) | Encode ms | Acc/kTok |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["leaderboard"]:
        lines.append(
            f"| {r['rank']} | `{r['algorithm']}` | `{r['family']}` | **{r['composite_score']:.2f}** "
            f"| {r['task_accuracy']:.3f} | {r['motion_acc']:.3f} | {r['occlusion_count_acc']:.3f} "
            f"| {r['small_detail_iou']:.3f} | {r['change_detect_acc']:.3f} "
            f"| {r['static_hallucination_rate']:.3f} "
            f"| {r['tokens_per_clip']} ({r['static_tokens_per_clip']}) "
            f"| {r['encode_ms']:.2f} | {r['accuracy_per_ktok']:.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_benchmark(
    device: torch.device,
    steps: int = 40,
    batch_size: int = 32,
    seed: int = 42,
    n_train: int = 256,
    n_val: int = 128,
) -> Dict[str, Any]:
    train_data = generate_dataset(n_train, seed=seed)
    val_data = generate_dataset(n_val, seed=seed + 1000)

    raw_results: List[Dict[str, Any]] = []
    for algo_idx, encoder in enumerate(build_algorithms()):
        res = evaluate_algorithm(
            encoder=encoder,
            train_data=train_data,
            val_data=val_data,
            device=device,
            steps=steps,
            batch_size=batch_size,
            seed=seed + algo_idx * 17,
        )
        raw_results.append(res)

    leaderboard = score_and_rank(raw_results)
    total_wrong_acc = sum(int(r["wrong_acc"]) for r in leaderboard)
    return {
        "schema": SCHEMA,
        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": str(device),
        "steps": int(steps),
        "batch_size": int(batch_size),
        "seed": int(seed),
        "n_train": int(train_data["clips"].shape[0]),
        "n_val": int(val_data["clips"].shape[0]),
        "tasks": list(TASK_NAMES),
        "wrong_acc": int(total_wrong_acc),
        "winner": leaderboard[0]["algorithm"],
        "leaderboard": leaderboard,
    }


def run_self_test() -> Dict[str, Any]:
    """Fast hermetic CPU self-test (< 10s). Never writes to /var/lib/axon-forge."""
    t0 = time.perf_counter()
    # Verify device guard rejects non-zero GPU indices
    try:
        assert_primary_device("cuda:99")
        raise AssertionError("assert_primary_device failed to reject non-zero GPU")
    except ValueError:
        pass

    report = run_benchmark(
        device=torch.device("cpu"),
        steps=6,
        batch_size=16,
        seed=42,
        n_train=64,
        n_val=32,
    )
    assert report["wrong_acc"] == 0, f"wrong_acc={report['wrong_acc']}"
    assert len(report["leaderboard"]) == 6, f"expected 6 algos, got {len(report['leaderboard'])}"

    by_name = {r["algorithm"]: r for r in report["leaderboard"]}
    assert (
        by_name["event_motion_retina"]["static_tokens_per_clip"]
        < by_name["dense_vit_patch"]["tokens_per_clip"]
    ), "event_motion_retina must use strictly fewer tokens on static clips"
    assert (
        by_name["tome_token_merge"]["tokens_per_clip"]
        < by_name["dense_vit_patch"]["tokens_per_clip"]
    ), "tome_token_merge must reduce token count"

    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir)
        json_path = out_dir / "VISION_BENCH_REPORT.json"
        md_path = out_dir / "VISION_BENCH_REPORT.md"
        atomic_write_text(json_path, json.dumps(report, indent=2) + "\n")
        atomic_write_text(md_path, render_markdown(report))
        parsed = json.loads(json_path.read_text(encoding="utf-8"))
        assert parsed["winner"] == report["winner"]
        assert "VisionBench" in md_path.read_text(encoding="utf-8")

        # Verify baseline guard refuses *_baseline.json
        try:
            atomic_write_text(out_dir / "test_baseline.json", "{}")
            raise AssertionError("atomic_write_text failed to refuse *_baseline.json")
        except ValueError:
            pass

    elapsed_s = round(time.perf_counter() - t0, 3)
    return {
        "self_test": "pass",
        "wrong_acc": report["wrong_acc"],
        "winner": report["winner"],
        "algorithms": len(report["leaderboard"]),
        "elapsed_s": elapsed_s,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="VisionBench 6-algorithm vision shootout")
    parser.add_argument("--device", default="auto", help="cpu | cuda:0 | auto")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-train", type=int, default=256)
    parser.add_argument("--n-val", type=int, default=128)
    parser.add_argument("--out-dir", default="/var/lib/axon-forge/telemetry")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res))
        return 0

    device = resolve_device(args.device)
    report = run_benchmark(
        device=device,
        steps=args.steps,
        batch_size=args.batch_size,
        seed=args.seed,
        n_train=args.n_train,
        n_val=args.n_val,
    )
    if args.write:
        out_dir = Path(args.out_dir)
        atomic_write_text(
            out_dir / "VISION_BENCH_REPORT.json",
            json.dumps(report, indent=2) + "\n",
        )
        atomic_write_text(
            out_dir / "VISION_BENCH_REPORT.md",
            render_markdown(report),
        )
    print(json.dumps(report, indent=2))
    return 0 if report["wrong_acc"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
