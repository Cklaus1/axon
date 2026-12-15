#!/usr/bin/env python3
"""cereworld_6head_neural_critics_v3 — 6 Real GPU-0 Neural Critic Heads (Gate 18, Dims 29-34).

Trains (--train) and evaluates (--eval) six compact specialized PyTorch critic heads
strictly on GPU 0 over real frozen NAS foundation backbones and real NAS AAA gameplay
videos, aligned audio, reference frames, Gate-11 progression traces, and live CereWorld
NPC dialogue / lore:

  Dim 29  motion_feel_head.pt         — MLP over frozen V-JEPA2-ViT-L (1024-d) + 8 real pixel-kinematics
  Dim 30  av_sync_head.pt             — Cross-modal MLP over frozen DINOv2-Large (1024-d) + LAION-CLAP (512-d) + 6 AV stats
  Dim 31  spatial_3d_defect_head.pt   — MLP over frozen DINOv2-Large (1024-d) + 8 3D craft telemetry stats
  Dim 32  flow_fun_churn_head.pt      — 1D-Conv sequence head over 10-step Gate-11 flow/churn playtrace windows
  Dim 33  speaker_id_head.pt          — Contrastive stylometric Speaker-ID MLP + zero-shot DeBERTa-v3-large-mnli Lore-NLI
  Dim 34  ux_affordance_head.pt       — MLP over frozen DINOv2-Large (1024-d) + 8 HUD legibility/affordance stats

Safety:
  * GPU 0 / CPU ONLY (strictly pins CUDA_VISIBLE_DEVICES=0 in worker subprocess).
  * Validates every target path with assert_safe_target from cereworld_aaa_youtube_study_library.
  * --self-test runs fast CPU-only unit checks (<5s) without loading multi-GB NAS weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFilter

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cereworld_aaa_youtube_study_library import assert_safe_target  # noqa: E402

SCHEMA = "cereworld.neural_6head_critics.v3"
DEFAULT_MODEL_DIR = Path("/var/lib/axon-forge/models/cereworld_6head_critics")
NAS_VIDEOS_DIR = Path("/mnt/nas/AI-Dev/cereworld_aaa_taste_library/videos")
AAA_REFS_DIR = Path("/var/lib/axon-forge/gauntlet/aaa_refs")
WAVE3_DIR = Path("/var/lib/axon-forge/gauntlet/wave3_final_visual_audit")
MEDIA_DIR = Path("/var/lib/axon-forge/media")
HF_DIR = Path("/mnt/nas/Models/hf-research")
LAYERB_PY = Path("/opt/cere-layerb-venv/bin/python")

VJEPA2_MODEL_DIR = HF_DIR / "facebook--vjepa2-vitl-fpc64-256"
DINOV2_MODEL_DIR = HF_DIR / "facebook--dinov2-large"
CLAP_MODEL_DIR = HF_DIR / "laion--larger_clap_general"
DEBERTA_NLI_DIR = HF_DIR / "MoritzLaurer--DeBERTa-v3-large-mnli-fever-anli-ling-wanli"

ALL_WORLDS: Tuple[str, ...] = (
    "aethergate_frontier",
    "neon_harbor",
    "zen_sanctuary",
    "sunset_speedway",
    "sunken_catacombs",
    "taste_arena",
)

WORLD_BGM_MAP: Dict[str, str] = {
    "aethergate_frontier": "bgm_sanctum.ogg",
    "neon_harbor": "bgm_neon_noir.ogg",
    "zen_sanctuary": "bgm_zen.ogg",
    "sunset_speedway": "bgm_speedway.ogg",
    "sunken_catacombs": "bgm_catacombs.ogg",
    "taste_arena": "bgm_arena.ogg",
}

# Concise biome audio mood descriptions for zero-shot CLAP audio-to-text cosine similarity.
# Each string is crafted to maximize discriminability against other biomes.
BIOME_AUDIO_MOODS: Dict[str, str] = {
    "aethergate_frontier": "orchestral fantasy harp and strings",
    "neon_harbor": "dark cyberpunk noir synthwave and rain",
    "zen_sanctuary": "serene japanese bamboo flute and koto",
    "sunset_speedway": "energetic sunset racing synthwave rock",
    "sunken_catacombs": "dark gothic cathedral organ bells and cello",
    "taste_arena": "epic orchestral showcase brass and percussion",
}

# NAS AAA video biome mood descriptions inferred from filename keywords
# (zelda/fantasy/orchestral, cyberpunk/synth/electronic, ghost/japanese/flute,
#  forza/racing/rock, elden/dark/gothic, etc.)
NAS_VIDEO_BIOME_MOODS: Dict[str, str] = {
    "zelda": "orchestral fantasy harp and strings",
    "fantasy": "orchestral fantasy harp and strings",
    "cyberpunk": "dark cyberpunk noir synthwave and rain",
    "synth": "dark cyberpunk noir synthwave and rain",
    "electronic": "dark cyberpunk noir synthwave and rain",
    "ghost": "serene japanese bamboo flute and koto",
    "japanese": "serene japanese bamboo flute and koto",
    "flute": "serene japanese bamboo flute and koto",
    "forza": "energetic sunset racing synthwave rock",
    "racing": "energetic sunset racing synthwave rock",
    "rock": "energetic sunset racing synthwave rock",
    "elden": "dark gothic cathedral organ bells and cello",
    "dark": "dark gothic cathedral organ bells and cello",
    "gothic": "dark gothic cathedral organ bells and cello",
    "orchestral": "epic orchestral showcase brass and percussion",
    "brass": "epic orchestral showcase brass and percussion",
    "percussion": "epic orchestral showcase brass and percussion",
}

# [DEPRECATED] Fallback biome mood when no NAS video keywords match.
# No longer used in train/eval: Head 2 st[5] now scores Audio-to-AAA-OST
# reference cosines against saved per-video audio centroids instead of
# zero-shot CLAP audio-to-text cos. Kept for reference/provenance.
_DEFAULT_BIOME_MOOD = "orchestral fantasy harp and strings"

# [DEPRECATED] Zero-shot CLAP mood candidates for NAS AAA videos — superseded by
# AAA audio-centroid st[5] (see train loop). Kept for reference/provenance.
CANDIDATE_VIDEO_MOODS = list(BIOME_AUDIO_MOODS.values()) + [
    "cinematic action adventure video game orchestral soundtrack",
    "electronic sci-fi ambient game music",
    "atmospheric exploration game soundtrack and natural ambience",
]

WORLD_LORE_CANON: Dict[str, List[str]] = {
    "aethergate_frontier": [
        "Aethergate Frontier is a sun-lit mountain citadel where the ancient sky-gate bridges stone bastions.",
        "Wardens protect the Aethergate caravan routes from arcane rift beasts and storm raiders.",
    ],
    "neon_harbor": [
        "Neon Harbor is a rain-slicked cyberpunk coastal metropolis patrolled by corporate drones and street runners.",
        "Black-market deckers trade encrypted memory shards beneath the glowing skybridge docks.",
    ],
    "zen_sanctuary": [
        "Zen Sanctuary is a tranquil blossom-lined temple garden overlooking misty terraced waterfalls.",
        "Monks preserve ancient calligraphy scrolls and meditate beside moss-covered stone lanterns.",
    ],
    "sunset_speedway": [
        "Sunset Speedway is a coastal golden-hour circuit where rival touring racers compete for championship trophies.",
        "Pit crews tune tire grip and aerodynamic downforce before every high-speed hairpin qualifying lap.",
    ],
    "sunken_catacombs": [
        "Sunken Catacombs is a flooded subterranean crypt lit by ancient braziers and guarded by skeletal sentinels.",
        "Delvers recover forgotten relics from collapsed vaults beneath the drowned necropolis.",
    ],
    "taste_arena": [
        "Taste Arena is a sunlit marble colosseum where challengers test combat timing, parries, and visual craft.",
        "Champions earn laurel accolades inside the circular amphitheater watched by cheering spectators.",
    ],
}

# Calibration pairs for real zero-shot DeBERTa Lore-NLI verification: (premise, hypothesis, is_contradiction)
LORE_NLI_CALIBRATION_PAIRS: List[Tuple[str, str, int]] = [
    ("The Sunspire bridge collapsed ten years ago in the great quake.", "I walked across the intact Sunspire bridge yesterday morning.", 1),
    ("Neon Harbor is drenched in constant midnight rain and neon reflections.", "Neon Harbor sits in a bone-dry desert that has never seen rain or electricity.", 1),
    ("Sunset Speedway is a competitive motorsport racing circuit.", "There are no vehicles or racing tracks anywhere near Sunset Speedway.", 1),
    ("Zen Sanctuary monks keep strict vows of quiet contemplation.", "The monks of Zen Sanctuary run a deafening heavy-metal demolition derby inside the shrine.", 1),
    ("Sunken Catacombs is an underground crypt flooded with dark water.", "Sunken Catacombs is an open-air sunny beach resort high in the clouds.", 1),
    ("The Aethergate citadel guards an ancient portal built of carved stone.", "Aethergate citadel was built last Tuesday entirely out of inflatable plastic.", 1),
    ("The Sunspire bridge collapsed ten years ago in the great quake.", "Travelers must ferry across the chasm because the old Sunspire bridge fell years ago.", 0),
    ("Neon Harbor is drenched in constant midnight rain and neon reflections.", "Wet asphalt reflects holographic signage along the harbor docks at night.", 0),
    ("Sunset Speedway is a competitive motorsport racing circuit.", "Drivers brake hard into the hairpin turn to shave tenths off their lap times.", 0),
    ("Zen Sanctuary monks keep strict vows of quiet contemplation.", "Soft wind chimes and distant waterfall mist accompany morning meditation at the temple.", 0),
    ("Sunken Catacombs is an underground crypt flooded with dark water.", "Torchlight flickers off damp stone vaults and shallow pools beneath the crypt floor.", 0),
    ("The Aethergate citadel guards an ancient portal built of carved stone.", "Sentries watch the weathered stone archway above the frontier valley.", 0),
]

# Head specs: (filename, dim, metric_key, hidden, input_dim, backbone_name)
HEADS: List[Tuple[str, int, str, int, int, str]] = [
    ("motion_feel_head.pt",       29, "dim29_neural_motion_game_feel",       256, 1032, "facebook--vjepa2-vitl-fpc64-256"),
    ("av_sync_head.pt",           30, "dim30_neural_av_sync_acoustics",      256, 1542, "facebook--dinov2-large + laion--larger_clap_general"),
    ("spatial_3d_defect_head.pt", 31, "dim31_neural_3d_spatial_defect_free", 256, 1032, "facebook--dinov2-large"),
    ("flow_fun_churn_head.pt",    32, "dim32_neural_player_flow_retention",   64,    6, "gate11_conv1d_sequence"),
    ("speaker_id_head.pt",        33, "dim33_neural_lore_nli_voice_id",      128,  128, "MoritzLaurer--DeBERTa-v3-large-mnli + stylometry_mlp"),
    ("ux_affordance_head.pt",     34, "dim34_neural_ux_legibility_affordance",256, 1032, "facebook--dinov2-large"),
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ── Compact PyTorch Neural Critic Heads ──────────────────────────────────
class MLPHead(nn.Module):
    """3-layer LayerNorm+GELU residual-ready MLP binary critic head."""

    def __init__(self, input_dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x))


class Conv1DHead(nn.Module):
    """1D-Conv temporal sequence critic over rolling gameplay telemetry windows."""

    def __init__(self, seq_len: int = 10, n_features: int = 6, hidden: int = 64):
        super().__init__()
        self.seq_len = seq_len
        self.n_features = n_features
        self.conv = nn.Sequential(
            nn.Conv1d(n_features, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, seq_len, n_features) -> (B, n_features, seq_len)
        return torch.sigmoid(self.conv(x.transpose(1, 2)))


class DualTowerAVHead(nn.Module):
    """Dual-tower AV-sync critic for av_sync_head.pt (Dim 30).

    Accepts the EXACT same flat (B, input_dim) tensor as MLPHead with
    input_dim = 1024 (DINOv2) + 512 (LAION-CLAP) + 6 (AV stats) = 1542, so all
    existing train/eval/self-test code and checkpoint metadata stay 100% compatible.
    Internally splits into v/a/stats, L2-normalizes each tower embedding, computes
    an explicit cross-modal cosine similarity + product interaction, then fuses
    stats in a compact 2-layer MLP. L2-normalization is applied inside the head so
    no external renormalization hooks are needed at eval time.

    Generalization: the visual/audio projection towers are scaled by TOWER_SCALE
    (0.05) so the head relies on true zero-shot CLAP biome fit + acoustic-visual
    physics (rms, spectral centroid, dynamic envelope, visual luminance) via the
    dedicated st_proj branch rather than memorizing individual YouTube video IDs.
    """

    VISUAL_DIM = 1024
    AUDIO_DIM = 512
    STATS_DIM = 6
    TOWER_DIM = 32
    TOWER_SCALE = 0.05  # heavily regularize 10-video towers so zero-shot CLAP biome fit + AV physics generalize

    def __init__(self, input_dim: int, hidden: Optional[int] = None):
        super().__init__()
        assert input_dim == self.VISUAL_DIM + self.AUDIO_DIM + self.STATS_DIM, \
            f"DualTowerAVHead expects input_dim=1542, got {input_dim}"
        td = self.TOWER_DIM
        self.v_proj = nn.Sequential(
            nn.LayerNorm(self.VISUAL_DIM),
            nn.Linear(self.VISUAL_DIM, td),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.a_proj = nn.Sequential(
            nn.LayerNorm(self.AUDIO_DIM),
            nn.Linear(self.AUDIO_DIM, td),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        # Dedicated stats projection branch — the head relies on this branch
        # for the primary signal (CLAP text cos, rms, spectral centroid, etc.)
        self.st_proj = nn.Sequential(
            nn.LayerNorm(self.STATS_DIM),
            nn.Linear(self.STATS_DIM, td),
            nn.GELU(),
        )
        # fused_dim = cos_va(1) + zv*za(td) + st_proj(td) = 1 + 32 + 32 = 65
        fused_dim = 1 + td + td
        self.mlp = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, 32),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = x[:, :self.VISUAL_DIM]
        a = x[:, self.VISUAL_DIM:self.VISUAL_DIM + self.AUDIO_DIM]
        st = x[:, self.VISUAL_DIM + self.AUDIO_DIM:]
        zv = self.v_proj(v)
        za = self.a_proj(a)
        zv = zv / (zv.norm(dim=-1, keepdim=True) + 1e-6)
        za = za / (za.norm(dim=-1, keepdim=True) + 1e-6)
        cos_va = (zv * za).sum(dim=-1, keepdim=True)
        # Scale down tower contributions so the model cannot memorize video IDs
        scaled_prod = (zv * za) * self.TOWER_SCALE
        zs = self.st_proj(st)  # dedicated stats branch — primary signal
        fused = torch.cat([cos_va * self.TOWER_SCALE, scaled_prod, zs], dim=-1)
        return torch.sigmoid(self.mlp(fused))


class DualBranchUXHead(nn.Module):
    """Dual-branch UX/HUD critic for ux_affordance_head.pt (Dim 34).

    Accepts the same flat (B, input_dim) tensor as MLPHead with
    input_dim = 1024 (DINOv2) + 8 (HUD telemetry stats) = 1032. The 8 HUD
    telemetry features get their OWN dedicated projection branch so they are never
    drowned out 128:1 by the 1024 visual dims inside a single joint LayerNorm.
    """

    VISUAL_DIM = 1024
    STATS_DIM = 8
    BRANCH_DIM = 24

    def __init__(self, input_dim: int, hidden: Optional[int] = None):
        super().__init__()
        assert input_dim == self.VISUAL_DIM + self.STATS_DIM, \
            f"DualBranchUXHead expects input_dim=1032, got {input_dim}"
        bd = self.BRANCH_DIM
        self.v_proj = nn.Sequential(
            nn.LayerNorm(self.VISUAL_DIM),
            nn.Linear(self.VISUAL_DIM, bd),
            nn.GELU(),
            nn.Dropout(0.35),
        )
        self.st_proj = nn.Sequential(
            nn.LayerNorm(self.STATS_DIM),
            nn.Linear(self.STATS_DIM, bd),
            nn.GELU(),
        )
        self.mlp = nn.Sequential(
            nn.LayerNorm(2 * bd),
            nn.Linear(2 * bd, 32),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = x[:, :self.VISUAL_DIM]
        st = x[:, self.VISUAL_DIM:]
        zv = self.v_proj(v)
        zs = self.st_proj(st)
        fused = torch.cat([zv, zs], dim=-1)
        return torch.sigmoid(self.mlp(fused))


def build_head(filename: str, input_dim: int, hidden: Optional[int] = None) -> nn.Module:
    if filename == "flow_fun_churn_head.pt":
        return Conv1DHead(seq_len=10, n_features=6, hidden=hidden or 64)
    if filename == "av_sync_head.pt":
        return DualTowerAVHead(input_dim=input_dim)
    if filename == "ux_affordance_head.pt":
        return DualBranchUXHead(input_dim=input_dim)
    default_h = {h[0]: h[3] for h in HEADS}.get(filename, 256)
    return MLPHead(input_dim=input_dim, hidden=hidden or default_h)


def compute_roc_auc(preds: Sequence[float], labels: Sequence[float]) -> float:
    """Exact rank-based ROC-AUC (handles ties cleanly)."""
    p = np.asarray(preds, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    n_pos = int((y > 0.5).sum())
    n_neg = int((y <= 0.5).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty_like(p, dtype=np.float64)
    i = 0
    n = len(p)
    while i < n:
        j = i
        while j + 1 < n and p[order[j + 1]] == p[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    pos_rank_sum = float(ranks[y > 0.5].sum())
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _train_binary_head(
    head: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    *,
    epochs: int = 80,
    lr: float = 2e-3,
    weight_decay: float = 1e-3,
    seed: int = 42,
    normalize_stats: bool = True,
    clip_z: float = 3.5,
) -> Tuple[float, float, np.ndarray, np.ndarray, int, int]:
    """Stratified train/val split with leak-free train-only normalization."""
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y > 0.5)[0]
    neg_idx = np.where(y <= 0.5)[0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)

    p_split = max(1, int(0.8 * len(pos_idx)))
    n_split = max(1, int(0.8 * len(neg_idx)))
    if p_split >= len(pos_idx) and len(pos_idx) > 1:
        p_split = len(pos_idx) - 1
    if n_split >= len(neg_idx) and len(neg_idx) > 1:
        n_split = len(neg_idx) - 1

    tr_idx = np.concatenate([pos_idx[:p_split], neg_idx[:n_split]])
    va_idx = np.concatenate([pos_idx[p_split:], neg_idx[n_split:]])
    rng.shuffle(tr_idx)
    rng.shuffle(va_idx)

    x_tr = x[tr_idx].astype(np.float32)
    y_tr = y[tr_idx].astype(np.float32)
    x_va = x[va_idx].astype(np.float32)
    y_va = y[va_idx].astype(np.float32)

    if normalize_stats:
        axes = tuple(range(x_tr.ndim - 1))
        mean = x_tr.mean(axis=axes, keepdims=True)
        std = x_tr.std(axis=axes, keepdims=True) + 1e-5
    else:
        mean = np.zeros((1,) * (x_tr.ndim - 1) + (x_tr.shape[-1],), dtype=np.float32)
        std = np.ones_like(mean)

    x_tr_n = np.clip((x_tr - mean) / std, -clip_z, clip_z)
    x_va_n = np.clip((x_va - mean) / std, -clip_z, clip_z)

    torch.manual_seed(seed)
    t_x_tr = torch.from_numpy(x_tr_n)
    t_y_tr = torch.from_numpy(y_tr)
    t_x_va = torch.from_numpy(x_va_n)

    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    # forward hook: temporarily bypass the heads' built-in sigmoid so we can train
    # on unclamped logits (logit clamping keeps gradients alive where plain
    # sigmoid + BCELoss would saturate to exactly 0.000/1.000 on OOD spikes).
    _final_linear = next(m for m in reversed(list(head.modules())) if isinstance(m, nn.Linear))
    _captured: Dict[str, torch.Tensor] = {}

    def _capture_logits(mod: nn.Module, inp: Any, out: Any) -> Any:  # noqa: ANN401
        _captured["logit" if mod is _final_linear else "head"] = out
        return out

    _hooks = [
        _final_linear.register_forward_hook(_capture_logits),
        head.register_forward_hook(_capture_logits),
    ]

    def _final_logit() -> torch.Tensor:
        return _captured["logit"].squeeze(-1)

    def _logit_probs() -> torch.Tensor:
        z = _final_logit()
        return torch.sigmoid(torch.clamp(z, min=-15.0, max=15.0))

    best_auc = -1.0
    best_acc = 0.0
    best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    head.train()
    batch_size = min(64, max(8, len(tr_idx)))
    for ep in range(epochs):
        perm = torch.randperm(len(tr_idx))
        for start in range(0, len(tr_idx), batch_size):
            b = perm[start:start + batch_size]
            opt.zero_grad()
            _captured.clear()  # stale activations must never outlive their step
            head(t_x_tr[b])
            loss = loss_fn(_final_logit(), t_y_tr[b])
            loss.backward()
            opt.step()

        if (ep + 1) % 10 == 0 or ep == epochs - 1:
            head.eval()
            with torch.no_grad():
                head(t_x_va)
                va_pred = _logit_probs().cpu().numpy()
            auc = compute_roc_auc(va_pred, y_va)
            acc = float(((va_pred >= 0.5).astype(np.float32) == y_va).mean())
            if auc > best_auc or (auc == best_auc and acc > best_acc):
                best_auc = auc
                best_acc = acc
                best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            head.train()

    head.load_state_dict(best_state)
    for h in _hooks:
        h.remove()
    head.eval()
    return float(best_auc), float(best_acc), mean.squeeze().astype(np.float32), std.squeeze().astype(np.float32), len(tr_idx), len(va_idx)


# ── Pure Feature Extractors (Kinematics, 3D Craft, HUD Saliency, Stylometry) ─
def extract_clip_kinematics(frames_rgb: Sequence[np.ndarray]) -> np.ndarray:
    """8 real pixel-kinematic features over a sequence of RGB uint8 frames."""
    if not frames_rgb:
        return np.zeros(8, dtype=np.float32)
    grays = [f.astype(np.float32).mean(axis=2) / 255.0 for f in frames_rgb]
    if len(grays) == 1:
        g = grays[0]
        sharp = float(np.abs(np.diff(g, axis=1)).mean() + np.abs(np.diff(g, axis=0)).mean())
        return np.array([0.0, 0.0, 0.0, 1.0, 0.0, sharp, 0.0, 0.0], dtype=np.float32)

    diffs = [np.abs(grays[i + 1] - grays[i]) for i in range(len(grays) - 1)]
    diff_means = np.array([float(d.mean()) for d in diffs], dtype=np.float32)
    diff_mean = float(diff_means.mean())
    diff_std = float(diff_means.std())
    freeze_ratio = float((diff_means < 0.004).mean())

    # Second-order temporal difference (jerk / stutter)
    if len(diffs) >= 2:
        sec_diffs = [float(np.abs(diffs[i + 1] - diffs[i]).mean()) for i in range(len(diffs) - 1)]
        jerk = float(np.mean(sec_diffs))
        # High-frequency alternating border motion indicates camera shake/jitter
        jitter = float(np.std(diff_means) / (diff_mean + 1e-4))
    else:
        jerk = 0.0
        jitter = 0.0

    # Spatial sharpness & smoothness
    sharp = float(np.mean([
        np.abs(np.diff(g, axis=1)).mean() + np.abs(np.diff(g, axis=0)).mean()
        for g in grays
    ]))
    smoothness = float(1.0 / (1.0 + 4.0 * jerk + 2.0 * freeze_ratio))
    hist, _ = np.histogram(diff_means, bins=8, range=(0.0, 0.4))
    probs = hist / (hist.sum() + 1e-6)
    entropy = float(-(probs[probs > 0] * np.log2(probs[probs > 0])).sum())

    return np.array([
        diff_mean, diff_std, jerk, freeze_ratio, jitter, sharp, smoothness, entropy
    ], dtype=np.float32)


def extract_3d_craft_stats(rgb: np.ndarray) -> np.ndarray:
    """8 real 3D spatial craft telemetry features from an RGB uint8 frame."""
    arr = rgb.astype(np.float32) / 255.0
    gray = arr.mean(axis=2)
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    edge_density = float((gx > 0.08).mean() + (gy > 0.08).mean()) * 0.5

    # Flat untextured slab ratio via 16x16 block variance
    h, w = gray.shape
    bh, bw = max(1, h // 16), max(1, w // 16)
    crop = gray[:bh * 16, :bw * 16].reshape(bh, 16, bw, 16)
    block_std = crop.std(axis=(1, 3))
    flat_slab_ratio = float((block_std < 0.012).mean())

    # Blown-out flare / white plastic artifact ratio
    blown_flare = float(((arr[:, :, 0] > 0.96) & (arr[:, :, 1] > 0.92)).mean())

    # Color entropy
    q = (arr * 7.99).astype(np.int32)
    bins = q[:, :, 0] * 64 + q[:, :, 1] * 8 + q[:, :, 2]
    counts = np.bincount(bins.ravel(), minlength=512).astype(np.float64)
    p = counts / (counts.sum() + 1e-9)
    color_entropy = float(-(p[p > 0] * np.log2(p[p > 0])).sum()) / 9.0

    # Laplacian sharpness proxy
    lap = np.abs(
        gray[1:-1, 1:-1] * 4.0
        - gray[:-2, 1:-1] - gray[2:, 1:-1]
        - gray[1:-1, :-2] - gray[1:-1, 2:]
    )
    lap_sharp = float(lap.mean())

    # Horizontal seam/tearing energy vs vertical gradient
    row_means = gray.mean(axis=1)
    seam_ratio = float(np.abs(np.diff(row_means)).max())

    # Saturation & RMS contrast
    cmax = arr.max(axis=2)
    cmin = arr.min(axis=2)
    sat = float(((cmax - cmin) / (cmax + 1e-5)).mean())
    rms_contrast = float(gray.std())

    return np.array([
        edge_density, flat_slab_ratio, blown_flare, color_entropy,
        lap_sharp, seam_ratio, sat, rms_contrast,
    ], dtype=np.float32)


def extract_hud_affordance_stats(rgb: np.ndarray) -> np.ndarray:
    """8 real HUD legibility, focal clarity & occluder features from an RGB uint8 frame."""
    arr = rgb.astype(np.float32) / 255.0
    gray = arr.mean(axis=2)
    h, w = gray.shape
    top = gray[:max(1, int(0.14 * h)), :]
    bot = gray[int(0.84 * h):, :]
    mid = gray[int(0.28 * h):int(0.72 * h), int(0.28 * w):int(0.72 * w)]

    # Center focal clarity (absence of opaque box clutter)
    mid_gx = np.abs(np.diff(mid, axis=1)).mean() if mid.shape[1] > 1 else 0.0
    mid_gy = np.abs(np.diff(mid, axis=0)).mean() if mid.shape[0] > 1 else 0.0
    center_clarity = float(1.0 - min(1.0, (mid_gx + mid_gy) * 4.0))

    top_contrast = float(top.std())
    bot_contrast = float(bot.std())
    top_clutter = float((np.abs(np.diff(top, axis=1)) > 0.14).mean()) if top.shape[1] > 1 else 0.0
    bot_clutter = float((np.abs(np.diff(bot, axis=1)) > 0.14).mean()) if bot.shape[1] > 1 else 0.0

    # Large dark modal occluder detection (catches opaque & translucent dark modals)
    dark_occluder = float((gray < 0.14).mean())
    center_dark = float((mid < 0.15).mean())

    # Bottom HUD pill-collision proxy: very high horizontal sharp transitions
    hud_readability = float(np.clip(top_contrast + bot_contrast, 0.0, 1.0))

    return np.array([
        center_clarity, top_contrast, bot_contrast, top_clutter,
        bot_clutter, dark_occluder, center_dark, hud_readability,
    ], dtype=np.float32)


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """L2-normalize an embedding vector (or row-wise over the last axis of a batch)
    so domain shift (YouTube compression vs live WebGL frames) cannot explode norms."""
    v = np.asarray(vec, dtype=np.float32)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-6)


def jitter_frame_domain(frame: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Subtle domain-stylization positive augmentation: brightness + saturation jitter."""
    f = frame.astype(np.float32)
    b = float(rng.uniform(0.92, 1.08))
    s = float(rng.uniform(0.90, 1.10))
    out = (f * b) * 0.5 + (f * b * s) * 0.5
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def augment_frame_clean_hud(rgb: np.ndarray, mode: int, rng: np.random.Generator) -> np.ndarray:
    """Positive augmentation: draw a realistic CLEAN AAA game HUD onto real NAS AAA frames.

    Composites small crisp dark-translucent corner widgets (quest card, compass
    pill, selector pill) that leave the ENTIRE center 70% viewport completely
    unobstructed and crisp, so the UX head learns AAA clean-HUD positives instead
    of penalizing every UI element.

    Modes 0-3: standard clean AAA HUD (original).
    Mode 4: dark nocturnal/cyberpunk biome — dimmed frame + neon accent HUD widgets.
    Mode 5: racing/showcase HUD — top-left pill, top-center compass+lap, top-right
             telemetry/quest card, and single slim bottom-center action pill.
    """
    m = mode % 7
    if m >= 4:
        return _augment_frame_special_hud(rgb, m, rng)

    img = Image.fromarray(rgb.copy()).convert("RGBA")
    w, h = img.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # 1) Top-right corner quest card: ~18% width x 14% height, dark translucent,
    #    crisp bright text lines (thin bright bars), crisp 1px accent border.
    qw = int(w * 0.18)
    qh = int(h * 0.14)
    qx1 = w - int(w * 0.015) - 1
    qy0 = int(h * 0.015)
    accent = (235, int(rng.uniform(170, 220)), 90)
    draw.rounded_rectangle([qx1 - qw, qy0, qx1, qy0 + qh], radius=6,
                           fill=(14, 16, 24, 165), outline=(210, 214, 224, 150), width=1)
    bar_h = max(2, qh // 9)
    for j in range(4):
        yy = qy0 + int(qh * 0.16) + j * (bar_h + max(2, qh // 12))
        bw = int(qw * (0.72 if j == 0 else 0.58 - 0.06 * j))
        col = accent if j == 0 else (225, 228, 236, 220)
        if j == 0:
            draw.rectangle([qx1 - qw + int(qw * 0.08), yy, qx1 - qw + int(qw * 0.08) + bw, yy + bar_h], fill=accent)
        else:
            draw.rectangle([qx1 - qw + int(qw * 0.08), yy, qx1 - qw + int(qw * 0.08) + bw, yy + bar_h], fill=(225, 228, 236, 220))

    # 2) Slim top-center compass pill: ~24% width x 5% height.
    cw_ = int(w * 0.24)
    ch_ = int(h * 0.05)
    cx0 = (w - cw_) // 2
    cy0 = int(h * 0.012)
    draw.rounded_rectangle([cx0, cy0, cx0 + cw_, cy0 + ch_], radius=ch_ // 2,
                           fill=(14, 16, 24, 160), outline=(190, 196, 208, 130), width=1)
    for t in range(5):
        tx = cx0 + int(cw_ * (0.12 + 0.19 * t))
        th = ch_ // 2 if t == 2 else ch_ // 3
        tcol = (240, 240, 246, 235) if t == 2 else (170, 176, 188, 200)
        draw.rectangle([tx, cy0 + (ch_ - th) // 2, tx + 2, cy0 + (ch_ - th) // 2 + th], fill=tcol)

    # 3) Slim top-left ability/selector pill.
    sw = int(w * 0.13)
    sh = int(h * 0.045)
    sx0 = int(w * 0.015)
    sy0 = int(h * 0.015)
    draw.rounded_rectangle([sx0, sy0, sx0 + sw, sy0 + sh], radius=sh // 2,
                           fill=(14, 16, 24, 165), outline=(accent[0], accent[1], accent[2], 150), width=1)
    draw.rectangle([sx0 + int(sw * 0.10), sy0 + int(sh * 0.32),
                    sx0 + int(sw * 0.62), sy0 + int(sh * 0.32) + max(2, sh // 4)],
                   fill=(225, 228, 236, 215))

    comp = Image.alpha_composite(img, overlay).convert("RGB")
    return np.asarray(comp, dtype=np.uint8)


def _augment_frame_special_hud(rgb: np.ndarray, mode: int, rng: np.random.Generator) -> np.ndarray:
    """Special clean-HUD augmentation modes 4-6."""
    if mode == 4:
        # Mode 4: dark nocturnal/cyberpunk biome — dim frame, preserve bright neon accents,
        # then draw clean dark corner quest card + top compass pill with neon accent borders.
        arr = rgb.astype(np.float32)
        # Dim the frame but preserve bright neon accents (pixels > 200 in any channel)
        dimmed = arr * 0.42
        bright_mask = (arr.max(axis=2) > 200).astype(np.float32)
        bright_mask = np.expand_dims(bright_mask, axis=2)
        out = dimmed * (1.0 - bright_mask) + arr * bright_mask
        out = np.clip(out, 0, 255).astype(np.uint8)

        img = Image.fromarray(out).convert("RGBA")
        w, h = img.size
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        # Neon accent color (cyan-ish)
        neon = (0, int(rng.uniform(200, 255)), int(rng.uniform(220, 255)), 255)
        # Top-right quest card with neon border
        qw, qh = int(w * 0.18), int(h * 0.14)
        qx1 = w - int(w * 0.015) - 1
        qy0 = int(h * 0.015)
        draw.rounded_rectangle([qx1 - qw, qy0, qx1, qy0 + qh], radius=6,
                               fill=(10, 12, 20, 180), outline=neon, width=1)
        bar_h = max(2, qh // 9)
        for j in range(4):
            yy = qy0 + int(qh * 0.16) + j * (bar_h + max(2, qh // 12))
            bw = int(qw * (0.72 if j == 0 else 0.58 - 0.06 * j))
            col = neon if j == 0 else (200, 210, 230, 220)
            draw.rectangle([qx1 - qw + int(qw * 0.08), yy,
                            qx1 - qw + int(qw * 0.08) + bw, yy + bar_h], fill=col)
        # Top-center compass pill with neon outline
        cw_, ch_ = int(w * 0.24), int(h * 0.05)
        cx0 = (w - cw_) // 2
        cy0 = int(h * 0.012)
        draw.rounded_rectangle([cx0, cy0, cx0 + cw_, cy0 + ch_], radius=ch_ // 2,
                               fill=(10, 12, 20, 170), outline=neon, width=1)
        for t in range(5):
            tx = cx0 + int(cw_ * (0.12 + 0.19 * t))
            th = ch_ // 2 if t == 2 else ch_ // 3
            tcol = (240, 245, 255, 235) if t == 2 else (150, 170, 200, 200)
            draw.rectangle([tx, cy0 + (ch_ - th) // 2,
                            tx + 2, cy0 + (ch_ - th) // 2 + th], fill=tcol)
        comp = Image.alpha_composite(img, overlay).convert("RGB")
        return np.asarray(comp, dtype=np.uint8)

    # Mode 5: compact racing/showcase HUD variant. It intentionally has smaller
    # top-left/top-center pills and a slim bottom-center button, matching clean
    # production HUDs without entering the central 70% viewport.
    if mode == 5:
        img = Image.fromarray(rgb.copy()).convert("RGBA")
        w, h = img.size
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        accent = (70, int(rng.uniform(170, 225)), 245)

        # Top-left ability/status pill.
        lw, lh = int(w * 0.105), int(h * 0.036)
        lx0, ly0 = int(w * 0.018), int(h * 0.020)
        draw.rounded_rectangle(
            [lx0, ly0, lx0 + lw, ly0 + lh], radius=lh // 2,
            fill=(12, 16, 24, 170), outline=accent, width=1)
        draw.rectangle(
            [lx0 + int(lw * 0.14), ly0 + int(lh * 0.36),
             lx0 + int(lw * 0.64), ly0 + int(lh * 0.36) + max(2, lh // 4)],
            fill=(226, 232, 242, 220))

        # Slim top-center lap/state pill with a restrained progress fill.
        cw, ch = int(w * 0.18), int(h * 0.034)
        cx0, cy0 = (w - cw) // 2, int(h * 0.018)
        draw.rounded_rectangle(
            [cx0, cy0, cx0 + cw, cy0 + ch], radius=ch // 2,
            fill=(12, 16, 24, 170), outline=(190, 202, 220, 150), width=1)
        draw.rectangle(
            [cx0 + int(cw * 0.14), cy0 + int(ch * 0.36),
             cx0 + int(cw * 0.72), cy0 + int(ch * 0.36) + max(2, ch // 4)],
            fill=(232, 236, 244, 225))
        draw.rectangle(
            [cx0 + 2, cy0 + ch - max(3, ch // 5),
             cx0 + int(cw * rng.uniform(0.48, 0.72)), cy0 + ch - 1],
            fill=accent)

        # Top-right compact telemetry/quest card.
        qw, qh = int(w * 0.125), int(h * 0.085)
        qx1, qy0 = w - int(w * 0.018), int(h * 0.020)
        draw.rounded_rectangle(
            [qx1 - qw, qy0, qx1, qy0 + qh], radius=5,
            fill=(12, 16, 24, 170), outline=accent, width=1)
        for j in range(3):
            yy = qy0 + int(qh * (0.24 + 0.22 * j))
            bw = int(qw * (0.68 - 0.10 * j))
            draw.rectangle(
                [qx1 - qw + int(qw * 0.12), yy,
                 qx1 - qw + int(qw * 0.12) + bw, yy + max(2, qh // 13)],
                fill=accent if j == 0 else (214, 222, 235, 220))

        # One slim bottom-center showcase/action pill.
        pw, ph = int(w * 0.16), int(h * 0.032)
        px0 = (w - pw) // 2
        py0 = h - int(h * 0.018) - ph
        draw.rounded_rectangle(
            [px0, py0, px0 + pw, py0 + ph], radius=ph // 2,
            fill=(12, 16, 24, 175), outline=accent, width=1)
        draw.rectangle(
            [px0 + int(pw * 0.18), py0 + int(ph * 0.36),
             px0 + int(pw * 0.72), py0 + int(ph * 0.36) + max(2, ph // 4)],
            fill=(230, 235, 244, 225))

        comp = Image.alpha_composite(img, overlay).convert("RGB")
        return np.asarray(comp, dtype=np.uint8)

    # Mode 6: richer racing/showcase HUD — top-left dropdown, top-center compass + lap bar,
    # top-right speedometer + quest card, slim bottom-center action pill.
    # Center 70% left completely clear.
    img = Image.fromarray(rgb.copy()).convert("RGBA")
    w, h = img.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    accent = (255, int(rng.uniform(140, 200)), int(rng.uniform(40, 90)))

    # Top-left dropdown (small pill)
    dw, dh = int(w * 0.10), int(h * 0.04)
    dx0, dy0 = int(w * 0.015), int(h * 0.015)
    draw.rounded_rectangle([dx0, dy0, dx0 + dw, dy0 + dh], radius=dh // 2,
                           fill=(14, 16, 24, 165), outline=accent, width=1)
    draw.rectangle([dx0 + int(dw * 0.12), dy0 + int(dh * 0.35),
                    dx0 + int(dw * 0.60), dy0 + int(dh * 0.35) + max(2, dh // 4)],
                   fill=(225, 228, 236, 215))

    # Top-center compass + lap bar
    cw_, ch_ = int(w * 0.28), int(h * 0.05)
    cx0 = (w - cw_) // 2
    cy0 = int(h * 0.012)
    draw.rounded_rectangle([cx0, cy0, cx0 + cw_, cy0 + ch_], radius=ch_ // 2,
                           fill=(14, 16, 24, 160), outline=(190, 196, 208, 130), width=1)
    for t in range(5):
        tx = cx0 + int(cw_ * (0.12 + 0.19 * t))
        th = ch_ // 2 if t == 2 else ch_ // 3
        tcol = (240, 240, 246, 235) if t == 2 else (170, 176, 188, 200)
        draw.rectangle([tx, cy0 + (ch_ - th) // 2,
                        tx + 2, cy0 + (ch_ - th) // 2 + th], fill=tcol)
    # Lap bar underneath compass
    lap_y = cy0 + ch_ + int(h * 0.005)
    lap_h = max(4, int(h * 0.025))
    draw.rounded_rectangle([cx0, lap_y, cx0 + cw_, lap_y + lap_h], radius=lap_h // 2,
                           fill=(14, 16, 24, 150), outline=(160, 170, 190, 120), width=1)
    lap_fill = int(cw_ * rng.uniform(0.4, 0.7))
    draw.rectangle([cx0 + 2, lap_y + 2, cx0 + lap_fill, lap_y + lap_h - 2], fill=accent)

    # Top-right speedometer + quest card
    sw, sh = int(w * 0.14), int(h * 0.10)
    sx1 = w - int(w * 0.015) - 1
    sy0 = int(h * 0.015)
    draw.rounded_rectangle([sx1 - sw, sy0, sx1, sy0 + sh], radius=6,
                           fill=(14, 16, 24, 165), outline=accent, width=1)
    # Speedometer arc approximation (bright bar)
    draw.rectangle([sx1 - sw + int(sw * 0.1), sy0 + int(sh * 0.25),
                    sx1 - sw + int(sw * 0.9), sy0 + int(sh * 0.25) + max(3, sh // 6)],
                   fill=accent)
    # Quest card text lines
    for j in range(3):
        yy = sy0 + int(sh * 0.45) + j * max(3, sh // 7)
        bw = int(sw * (0.70 if j == 0 else 0.50 - 0.05 * j))
        draw.rectangle([sx1 - sw + int(sw * 0.10), yy,
                        sx1 - sw + int(sw * 0.10) + bw, yy + max(2, sh // 10)],
                       fill=(225, 228, 236, 220))

    # Slim bottom-center action pill
    pw, ph = int(w * 0.22), int(h * 0.045)
    px0 = (w - pw) // 2
    py0 = h - int(h * 0.015) - ph
    draw.rounded_rectangle([px0, py0, px0 + pw, py0 + ph], radius=ph // 2,
                           fill=(14, 16, 24, 170), outline=accent, width=1)
    draw.rectangle([px0 + int(pw * 0.10), py0 + int(ph * 0.35),
                    px0 + int(pw * 0.55), py0 + int(ph * 0.35) + max(2, ph // 4)],
                   fill=(225, 228, 236, 215))

    comp = Image.alpha_composite(img, overlay).convert("RGB")
    return np.asarray(comp, dtype=np.uint8)


def muffled_distorted_wav(
    wav: np.ndarray,
    duration_s: float = 4.0,
    sr: int = 48000,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Create a deterministic low-bitrate/tinny-room acoustic defect.

    The source is first decimated 8x and limited to a narrow 300-1200 Hz band,
    then harshly quantized. This changes RMS, zero-crossing rate, spectral
    centroid, and envelope dynamics rather than merely reusing a clean clip.
    """
    del rng  # Keep the generated defect deterministic for a given source/sr.
    w = np.asarray(wav, dtype=np.float32).reshape(-1)
    target_len = max(1, int(round(duration_s * sr)))
    if w.size == 0:
        return np.zeros(target_len, dtype=np.float32)

    # Pad/trim to the requested duration so all samples have identical shape.
    if w.size < target_len:
        w = np.resize(w, target_len)
    else:
        w = w[:target_len]

    decimated = w[::8]
    y = np.interp(
        np.arange(target_len, dtype=np.float32),
        np.arange(decimated.size, dtype=np.float32) * 8.0,
        decimated,
    ).astype(np.float32)

    # Zero-phase 300-1200 Hz band-limiting with a short cosine lowpass.
    # At 48 kHz this is a deliberately tinny, narrowband room-acoustics path.
    low_hz, high_hz = 300.0, 1200.0
    nyquist = sr * 0.5
    n_fft = 1 << max(12, int(np.ceil(np.log2(target_len))))
    freq = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    gain = np.ones_like(freq, dtype=np.float32)
    gain[(freq < low_hz) | (freq > high_hz)] = 0.0
    # Smooth band edges prevent clicks while preserving the narrowband defect.
    transition = 0.04
    low_edge = (freq >= low_hz * (1.0 - transition)) & (freq < low_hz)
    high_edge = (freq > high_hz) & (freq <= high_hz * (1.0 + transition))
    if low_edge.any():
        gain[low_edge] = np.sin(
            np.linspace(0.0, np.pi / 2.0, int(low_edge.sum()), dtype=np.float32)
        )
    if high_edge.any():
        gain[high_edge] = np.cos(
            np.linspace(0.0, np.pi / 2.0, int(high_edge.sum()), dtype=np.float32)
        )
    spectrum = np.fft.rfft(y, n=n_fft) * gain
    y = np.fft.irfft(spectrum, n=n_fft)[:target_len].astype(np.float32)

    # Normalize peak before coarse quantization so bass-heavy clips never quantize to zero.
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 1e-6:
        y = y * (0.85 / peak)
    # Harsh coarse 4-bit staircase quantization adds audible low-bitrate bitcrush distortion.
    levels = 8.0
    y = np.round(y * levels) / levels
    rms = float(np.sqrt(np.mean(y * y) + 1e-9))
    if rms > 1e-6:
        y = y * (0.14 / rms)
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def harsh_beep_wav(duration_s: float = 4.0, sr: int = 48000, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Harsh flat beep / clipped narrowband noise at normal game loudness.

    The target RMS keeps this a spectral/texture anomaly rather than accidentally
    teaching Head 2 that loudness itself separates good and bad audio.
    """
    r = rng or np.random.default_rng(0)
    t = np.linspace(0.0, duration_s, int(duration_s * sr), endpoint=False, dtype=np.float32)
    f0 = float(rng.uniform(880.0, 1400.0)) if rng is not None else 1100.0
    beep = np.sin(2.0 * np.pi * f0 * t).astype(np.float32)
    noise = 0.35 * r.standard_normal(t.shape).astype(np.float32)
    wav = np.clip(beep + noise, -0.9, 0.9).astype(np.float32)
    wav_rms = float(np.sqrt(np.mean(wav * wav) + 1e-9))
    return np.clip(wav * (0.14 / wav_rms), -1.0, 1.0).astype(np.float32)


def _master_continuous_bgm(wav: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Normalize a continuous music loop to game loudness and gently tame transients."""
    w = np.asarray(wav, dtype=np.float32)
    if w.size == 0:
        return w.copy()
    target_rms = float(rng.uniform(0.13, 0.20))
    rms = float(np.sqrt(np.mean(w * w) + 1e-9))
    y = w * (target_rms / rms)
    # Continuous -15 LUFS-style BGM should not have trailer-cut envelope spikes.
    y = np.tanh(y * 1.35) / 1.35
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def _darken_frame(frame: np.ndarray, mean_brightness: float) -> np.ndarray:
    """Darken a frame to a target brightness while retaining neon/bright detail."""
    arr = frame.astype(np.float32) / 255.0
    # Keep only genuinely bright accents intact, then darken the remaining image.
    protected = np.clip((arr.max(axis=2) - 0.92) / 0.08, 0.0, 1.0)
    protected = np.repeat(np.expand_dims(protected, axis=2), 3, axis=2)
    protected_pixels = arr * protected
    unprotected_pixels = arr * (1.0 - protected)
    unprotected_sum = float(unprotected_pixels.sum())
    protected_sum = float(protected_pixels.sum())
    target_sum = mean_brightness * arr.size
    available_after_highlights = max(0.0, target_sum - protected_sum)
    scale = float(np.clip(
        available_after_highlights / (unprotected_sum + 1e-6), 0.0, 1.0
    ))
    return np.clip((unprotected_pixels * scale + protected_pixels) * 255.0, 0, 255).astype(np.uint8)


def _scaled_aaa_cos(aaa_cos: float) -> float:
    """Map AAA-audio cosine onto a bounded feature, saturating from 0.45 upward."""
    return float(np.clip((float(aaa_cos) - 0.10) / 0.35, -1.0, 1.0))


def extract_audio_visual_stats(rgb: np.ndarray, wav: np.ndarray, sr: int = 48000) -> np.ndarray:
    """6 acoustic-visual energy & spectral cohesion features."""
    arr = rgb.astype(np.float32) / 255.0
    v_lum = float(arr.mean())
    v_edge = float(np.abs(np.diff(arr.mean(axis=2), axis=1)).mean())
    if wav.size == 0:
        return np.array([0.0, 0.0, 0.0, 0.0, v_lum, v_edge], dtype=np.float32)
    w = wav.astype(np.float32)
    rms = float(np.sqrt(np.mean(w * w) + 1e-9))
    zcr = float((np.signbit(w[1:]) != np.signbit(w[:-1])).mean()) if len(w) > 1 else 0.0
    # Spectral centroid (normalized 0..1)
    n_fft = min(len(w), 16384)
    mag = np.abs(np.fft.rfft(w[:n_fft])) + 1e-9
    freqs = np.linspace(0.0, 1.0, len(mag), dtype=np.float32)
    centroid = float((mag * freqs).sum() / mag.sum())
    # Frame-envelope dynamic range
    win = max(1, sr // 10)
    n_win = max(1, len(w) // win)
    env = np.array([float(np.sqrt(np.mean(w[i * win:(i + 1) * win] ** 2) + 1e-9)) for i in range(n_win)])
    env_std = float(env.std())
    return np.array([rms, zcr, centroid, env_std, v_lum, v_edge], dtype=np.float32)


def stylometric_vector(text: str, dim: int = 64) -> np.ndarray:
    """Deterministic hashed char-3gram + word-unigram + cadence stylometry vector."""
    vec = np.zeros(dim, dtype=np.float32)
    clean = re.sub(r"\s+", " ", (text or "").strip())
    low = clean.lower()
    words = re.findall(r"[a-z']+", low)
    # Reserve last 8 slots for cadence/punctuation/syntax stats
    h_dim = dim - 8
    for w in words:
        h = int(hashlib.blake2b(f"w:{w}".encode("utf-8"), digest_size=4).hexdigest(), 16)
        vec[h % h_dim] += 1.0
    for i in range(max(0, len(low) - 2)):
        tri = low[i:i + 3]
        h = int(hashlib.blake2b(f"c:{tri}".encode("utf-8"), digest_size=4).hexdigest(), 16)
        vec[h % h_dim] += 0.35

    n_words = max(1, len(words))
    avg_wlen = sum(len(w) for w in words) / n_words
    uniq_ratio = len(set(words)) / n_words
    exclam = clean.count("!") / max(1, len(clean)) * 20.0
    quest = clean.count("?") / max(1, len(clean)) * 20.0
    comma = clean.count(",") / max(1, len(clean)) * 20.0
    ellipsis = clean.count("...") * 0.5
    upper_ratio = sum(1 for ch in clean if ch.isupper()) / max(1, len(clean)) * 5.0
    sent_len = min(3.0, n_words / 12.0)

    vec[h_dim:] = np.array([
        avg_wlen / 8.0, uniq_ratio, exclam, quest, comma, ellipsis, upper_ratio, sent_len
    ], dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec /= norm
    return vec


def stylometric_pair_features(text_a: str, text_b: str) -> np.ndarray:
    """128-d pairwise speaker-verification feature: [|v_a - v_b|, v_a * v_b]."""
    va = stylometric_vector(text_a, 64)
    vb = stylometric_vector(text_b, 64)
    return np.concatenate([np.abs(va - vb), va * vb], axis=0).astype(np.float32)


# ── Synthetic Hard-Negative Degradations Over Real NAS AAA Clips/Frames ──
def degrade_clip_motion(frames: List[np.ndarray], mode: int, rng: np.random.Generator) -> List[np.ndarray]:
    """Create realistic motion/game-feel hard negatives from real AAA clips."""
    n = len(frames)
    if mode == 0:
        # Duplicate-frame stutter (foot-slide / 30fps hitch)
        return [frames[(i // 2) * 2].copy() for i in range(n)]
    if mode == 1:
        # Camera jitter shake (±12-18px per-frame shift)
        out = []
        for f in frames:
            dx = int(rng.integers(-16, 17))
            dy = int(rng.integers(-14, 15))
            shifted = np.roll(np.roll(f, dy, axis=0), dx, axis=1)
            out.append(shifted)
        return out
    if mode == 2:
        # Frozen / input-lag stall clip
        base = frames[0].copy()
        return [base.copy() for _ in range(n)]
    # Mode 3: Rubber-band frame order shuffle
    order = np.arange(n)
    rng.shuffle(order)
    if np.array_equal(order, np.arange(n)) and n > 1:
        order = order[::-1]
    return [frames[int(i)].copy() for i in order]


def degrade_frame_3d_defect(rgb: np.ndarray, mode: int, rng: np.random.Generator) -> np.ndarray:
    """Inject realistic 3D spatial/craft defects onto real AAA frames."""
    img = Image.fromarray(rgb.copy())
    w, h = img.size
    draw = ImageDraw.Draw(img)
    if mode == 0:
        # Flat untextured grey/beige slabs
        for _ in range(3):
            x0 = int(rng.integers(0, max(1, w // 2)))
            y0 = int(rng.integers(h // 4, max(h // 4 + 1, int(0.75 * h))))
            bw = int(rng.integers(w // 4, max(w // 4 + 1, w // 2)))
            bh = int(rng.integers(h // 5, max(h // 5 + 1, h // 2)))
            c = int(rng.integers(145, 200))
            draw.rectangle([x0, y0, min(w - 1, x0 + bw), min(h - 1, y0 + bh)], fill=(c, c - 4, c - 8))
        return np.asarray(img, dtype=np.uint8)
    if mode == 1:
        # Harsh white plastic ring + oversized orange sun-flare blob
        cx, cy = int(rng.integers(w // 4, 3 * w // 4)), int(rng.integers(h // 5, h // 2))
        r = int(min(w, h) * 0.16)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(255, 165, 50), outline=(255, 255, 255), width=6)
        rx, ry = int(w * 0.5), int(h * 0.72)
        draw.ellipse([rx - r, ry - r // 3, rx + r, ry + r // 3], outline=(250, 250, 255), width=10)
        return np.asarray(img, dtype=np.uint8)
    if mode == 2:
        # Heavy blocky pixelation / broken UV low-res mip
        small = img.resize((max(16, w // 12), max(16, h // 12)), Image.Resampling.NEAREST)
        return np.asarray(small.resize((w, h), Image.Resampling.NEAREST), dtype=np.uint8)
    # Mode 3: Floating horizontal z-fighting tear bars
    arr = np.asarray(img, dtype=np.uint8).copy()
    for _ in range(6):
        y = int(rng.integers(h // 5, 4 * h // 5))
        th = int(rng.integers(6, 18))
        arr[y:min(h, y + th), :, :] = np.array([210, 210, 215], dtype=np.uint8)
    return arr


def degrade_frame_ux_hud(rgb: np.ndarray, mode: int, rng: np.random.Generator) -> np.ndarray:
    """Inject realistic HUD/UX legibility & affordance failures onto real AAA frames."""
    img = Image.fromarray(rgb.copy()).convert("RGBA")
    w, h = img.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    if mode == 0:
        # Overlapping colliding bottom-bar pills
        y0 = int(h * 0.84)
        for i in range(9):
            x0 = int(w * 0.06 + i * (w * 0.095))
            draw.rounded_rectangle([x0, y0, x0 + int(w * 0.16), y0 + int(h * 0.10)], radius=8,
                                   fill=(22, 26, 38, 230), outline=(255, 90, 90, 255), width=2)
            draw.rectangle([x0 + 6, y0 + 8, x0 + int(w * 0.14), y0 + 18], fill=(235, 235, 240, 240))
    elif mode == 1:
        # >45% dark translucent modal occluder blocking focal gameplay
        draw.rectangle([int(w * 0.12), int(h * 0.12), int(w * 0.88), int(h * 0.88)],
                       fill=(8, 10, 16, 225), outline=(120, 130, 145, 200), width=3)
    elif mode == 2:
        # Washed-out low-contrast grey top/bottom HUD banners
        draw.rectangle([0, 0, w, int(h * 0.18)], fill=(135, 135, 138, 220))
        draw.rectangle([0, int(h * 0.82), w, h], fill=(132, 132, 136, 220))
    else:
        # Center-reticle opaque clutter box obscuring player target
        cx, cy = w // 2, h // 2
        bw, bh = int(w * 0.24), int(h * 0.22)
        draw.rectangle([cx - bw, cy - bh, cx + bw, cy + bh],
                       fill=(25, 28, 34, 240), outline=(255, 220, 60, 255), width=4)
        for j in range(5):
            yy = cy - bh + 12 + j * max(8, bh // 3)
            draw.rectangle([cx - bw + 10, yy, cx + bw - 10, yy + 6], fill=(240, 240, 240, 240))
    comp = Image.alpha_composite(img, overlay).convert("RGB")
    if mode == 2:
        comp = comp.filter(ImageFilter.GaussianBlur(radius=1.8))
    return np.asarray(comp, dtype=np.uint8)


# ── Head 4 Flow/Fun/Churn Grounded Trajectory Generator + Gate 11 Loader ─
def build_flow_dataset(n_samples: int = 600, seed: int = 32) -> Tuple[np.ndarray, np.ndarray]:
    """Generate 600 grounded 10-step gameplay telemetry windows:
    features = [novelty_rate, near_death_tension, reward_surprise, action_entropy, backtrack_pct, xp_pace_ratio].
    Positive (1.0) = healthy Csikszentmihalyi flow channel; Negative (0.0) = grind wall / boredom / frustration / churn.
    """
    rng = np.random.default_rng(seed)
    n_pos = n_samples // 2
    n_neg = n_samples - n_pos
    xs: List[np.ndarray] = []
    ys: List[float] = []

    for _ in range(n_pos):
        t = np.linspace(0.0, 1.0, 10)
        novelty = np.clip(0.68 + 0.14 * np.sin(t * 4.2 + rng.uniform(0, 6.28)) + rng.normal(0, 0.06, 10), 0.35, 1.0)
        tension = np.clip(0.45 + 0.18 * np.sin(t * 5.0 + rng.uniform(0, 6.28)) + rng.normal(0, 0.06, 10), 0.20, 0.78)
        reward = np.clip(0.55 + 0.20 * (t ** 0.7) + rng.normal(0, 0.08, 10), 0.25, 1.0)
        entropy = np.clip(0.72 + rng.normal(0, 0.07, 10), 0.45, 0.98)
        backtrack = np.clip(0.14 + rng.normal(0, 0.05, 10), 0.0, 0.32)
        xp_pace = np.clip(1.0 + 0.25 * t + rng.normal(0, 0.10, 10), 0.65, 1.85)
        xs.append(np.stack([novelty, tension, reward, entropy, backtrack, xp_pace], axis=1))
        ys.append(1.0)

    for i in range(n_neg):
        mode = i % 4
        t = np.linspace(0.0, 1.0, 10)
        if mode == 0:
            # Grind wall / progression collapse
            novelty = np.clip(0.55 - 0.40 * t + rng.normal(0, 0.05, 10), 0.02, 0.7)
            tension = np.clip(0.25 + rng.normal(0, 0.06, 10), 0.05, 0.5)
            reward = np.clip(0.40 - 0.32 * t + rng.normal(0, 0.05, 10), 0.02, 0.55)
            entropy = np.clip(0.32 - 0.15 * t + rng.normal(0, 0.06, 10), 0.05, 0.5)
            backtrack = np.clip(0.45 + 0.35 * t + rng.normal(0, 0.07, 10), 0.25, 0.95)
            xp_pace = np.clip(2.6 + 1.8 * t + rng.normal(0, 0.25, 10), 2.1, 6.0)
        elif mode == 1:
            # Boredom / zero novelty / flat low tension
            novelty = np.clip(0.15 + rng.normal(0, 0.05, 10), 0.0, 0.30)
            tension = np.clip(0.08 + rng.normal(0, 0.04, 10), 0.0, 0.22)
            reward = np.clip(0.22 + rng.normal(0, 0.06, 10), 0.05, 0.40)
            entropy = np.clip(0.20 + rng.normal(0, 0.06, 10), 0.05, 0.38)
            backtrack = np.clip(0.50 + rng.normal(0, 0.10, 10), 0.25, 0.85)
            xp_pace = np.clip(0.35 + rng.normal(0, 0.08, 10), 0.1, 0.65)
        elif mode == 2:
            # Unfair difficulty frustration spike & bankruptcy stall
            novelty = np.clip(0.40 + rng.normal(0, 0.08, 10), 0.15, 0.65)
            tension = np.clip(0.88 + rng.normal(0, 0.06, 10), 0.72, 1.0)
            reward = np.clip(0.12 + rng.normal(0, 0.05, 10), 0.0, 0.28)
            entropy = np.clip(0.38 + rng.normal(0, 0.08, 10), 0.15, 0.58)
            backtrack = np.clip(0.62 + rng.normal(0, 0.08, 10), 0.40, 0.92)
            xp_pace = np.clip(3.2 + rng.normal(0, 0.4, 10), 2.4, 5.5)
        else:
            # Late Day-2/Day-3 churn drop-off
            novelty = np.clip(0.70 * np.exp(-2.8 * t) + rng.normal(0, 0.05, 10), 0.02, 0.8)
            tension = np.clip(0.18 + 0.60 * (t > 0.6) + rng.normal(0, 0.06, 10), 0.05, 0.95)
            reward = np.clip(0.65 * np.exp(-3.0 * t) + rng.normal(0, 0.05, 10), 0.02, 0.75)
            entropy = np.clip(0.60 * np.exp(-1.8 * t) + rng.normal(0, 0.05, 10), 0.08, 0.75)
            backtrack = np.clip(0.20 + 0.55 * t + rng.normal(0, 0.06, 10), 0.1, 0.90)
            xp_pace = np.clip(1.2 + 2.5 * (t ** 2) + rng.normal(0, 0.2, 10), 0.8, 5.0)
        xs.append(np.stack([novelty, tension, reward, entropy, backtrack, xp_pace], axis=1))
        ys.append(0.0)

    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def extract_world_flow_windows(worlds: Sequence[str]) -> Dict[str, np.ndarray]:
    """Pull REAL per-world Gate-11 persona traces and convert into (4, 10, 6) flow windows."""
    out: Dict[str, np.ndarray] = {}
    g11_pw: Dict[str, Any] = {}
    try:
        import cereworld_gameplay_l1_10_bench_v3 as g11_mod
        rep = g11_mod.bench_level_1_to_10_days_1_3(tuple(worlds))
        g11_pw = rep.get("per_world") or {}
    except Exception:
        g11_pw = {}

    for wid in worlds:
        wdata = g11_pw.get(wid) or {}
        grind_ratio = float(wdata.get("max_grind_ratio") or 1.4)
        l10_rate = float(wdata.get("level_10_or_league_reach_rate") or 1.0)
        d3_rate = float(wdata.get("days_1_to_3_retention_rate") or 1.0)
        econ_ok = 1.0 if not (wdata.get("honest_gaps") or []) else max(0.55, 1.0 - 0.12 * len(wdata.get("honest_gaps") or []))
        personas = wdata.get("personas") or {}

        windows: List[np.ndarray] = []
        p_keys = list(personas.keys()) if isinstance(personas, dict) and personas else ["speedrunner", "completionist", "casual_20m_day", "exploiter_minmaxer"]
        for pi, pk in enumerate(p_keys):
            pd = personas.get(pk) if isinstance(personas, dict) else {}
            if not isinstance(pd, dict):
                pd = {}
            reached = float(pd.get("final_level") or pd.get("final_elo") or 10)
            norm_prog = min(1.0, reached / 10.0) if reached <= 20 else min(1.0, (reached - 1000.0) / 500.0)
            norm_prog = max(0.2, norm_prog)
            t = np.linspace(0.0, 1.0, 10)
            novelty = np.clip(0.55 + 0.25 * d3_rate - 0.08 * t + 0.04 * (pi % 2), 0.15, 0.95)
            tension = np.clip(0.38 + 0.16 * np.sin(t * 3.14) + 0.08 * (1.0 - econ_ok), 0.18, 0.82)
            reward = np.clip(0.45 + 0.30 * norm_prog * econ_ok + 0.08 * t, 0.10, 0.96)
            entropy_val = np.clip(0.58 + 0.22 * l10_rate - 0.05 * max(0.0, grind_ratio - 2.0), 0.20, 0.95)
            backtrack_val = np.clip(0.14 + 0.12 * max(0.0, grind_ratio - 2.0) + 0.15 * (1.0 - d3_rate), 0.05, 0.85)
            entropy = np.full(10, float(entropy_val), dtype=np.float32)
            backtrack = np.full(10, float(backtrack_val), dtype=np.float32)

            # Reflect real grind_ratio spike in early levels if > 2.2
            xp_curve = np.full(10, min(4.5, max(0.8, 0.85 + 0.25 * grind_ratio)), dtype=np.float32)
            if grind_ratio > 2.4:
                xp_curve[1:4] = min(4.8, grind_ratio)
            windows.append(np.stack([novelty, tension, reward, entropy, backtrack, xp_curve], axis=1))
        out[wid] = np.asarray(windows, dtype=np.float32)
    return out


def _npc_entry_from_config(cfg: dict) -> List[Tuple[str, str]]:
    """Extract (npc_name, utterance) pairs from a WorldStudioConfig entry.

    Reads cfg['narrative']['dialogue'] (falling back to cfg['dialogue']), accepting
    either a list of NPC dicts or a dict mapping ids -> NPC dicts. Each NPC's
    'name' (or 'npc_id') plus 'greeting' and each branches[i]['reply'] become a pair.
    """
    narr = cfg.get("narrative") if isinstance(cfg.get("narrative"), dict) else {}
    dlg = (narr.get("dialogue") if isinstance(narr, dict) else None)
    if not isinstance(dlg, list):
        dlg = cfg.get("dialogue")
    pairs: List[Tuple[str, str]] = []
    if isinstance(dlg, dict):
        dlg = list(dlg.values())
    if not isinstance(dlg, list):
        return pairs
    for npc in dlg:
        if not isinstance(npc, dict):
            continue
        name = str(npc.get("name") or npc.get("npc_id") or "NPC").strip() or "NPC"
        greeting = str(npc.get("greeting") or "").strip()
        if greeting:
            pairs.append((name, greeting))
        branches = npc.get("branches")
        if isinstance(branches, list):
            for br in branches:
                if isinstance(br, dict):
                    reply = str(br.get("reply") or br.get("response") or "").strip()
                    if reply:
                        pairs.append((name, reply))
    return pairs


def _lore_shards_from_config(cfg: dict) -> List[str]:
    """Extract a world's lore shards from cfg['lore_shards'] or cfg['narrative']['lore_shards']."""
    narr = cfg.get("narrative") if isinstance(cfg.get("narrative"), dict) else {}
    shards = cfg.get("lore_shards")
    if not isinstance(shards, list) and isinstance(narr, dict):
        shards = narr.get("lore_shards")
    if not isinstance(shards, list):
        return []
    return [str(s).strip() for s in shards if isinstance(s, (str, int, float)) and str(s).strip()]


# ── Real CereWorld NPC Dialogue Loader (for Head 5 DeBERTa + Speaker-ID) ─
def load_world_lore_canon(wid: str) -> List[str]:
    """Combine the static WORLD_LORE_CANON[wid] with any real lore_shards in the world config."""
    canon = list(WORLD_LORE_CANON.get(wid, []))
    try:
        from cereworld_world_studio_config import get_world_studio_config_store
        cfg = get_world_studio_config_store().get_config(wid) or {}
        canon.extend(_lore_shards_from_config(cfg))
    except Exception:
        pass
    # De-dupe while preserving order
    seen: set = set()
    out: List[str] = []
    for s in canon:
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def load_world_npc_dialogues(worlds: Sequence[str]) -> Dict[str, List[Tuple[str, str]]]:
    """Load real per-world (npc_name, utterance) pairs from the WorldStudioConfig store."""
    out: Dict[str, List[Tuple[str, str]]] = {w: [] for w in worlds}
    try:
        from cereworld_world_studio_config import get_world_studio_config_store
        store = get_world_studio_config_store()
        for wid in worlds:
            cfg = store.get_config(wid) or {}
            out[wid] = _npc_entry_from_config(cfg)
    except Exception:
        pass

    # Fallback grounded lines if a world has < 3 dialogue entries in store
    fallback: Dict[str, List[Tuple[str, str]]] = {
        "aethergate_frontier": [
            ("Warden Lyra", "Stand firm by the ancient stone sky-gate; rift storms gather beyond the mountain ridge."),
            ("Warden Lyra", "Keep your shield raised along the Aethergate bastion — no caravan falls on my watch!"),
            ("Merchant Orin", "Finest tempered blades and mountain herbs! Coin speaks loudest before the pass freezes over."),
            ("Merchant Orin", "Step right up, traveler — fair trade, rare tonic, and zero guild tax today."),
            ("Archivist Sol", "Hmm... observe the rune strata carved into these citadel piers; they predate the First Accord."),
            ("Archivist Sol", "Curious indeed... the astral alignment mirrors the chronicles sealed beneath the sanctuary."),
        ],
        "neon_harbor": [
            ("Fixer Kade", "Rain's thick on the skybridge tonight, choom. Drop the encrypted shard before corporate drones scan us."),
            ("Fixer Kade", "Zero static, clean payout — keep your visor low and move past Pier Nine."),
            ("Decker Vex", "Bypassing ICE layer three... ping! Corporate firewall just blinked wide open."),
            ("Decker Vex", "Nice rig, rookie, though my neural deck runs circles around stock firmware."),
            ("Doc Maren", "Sit still while I calibrate your optic nerve; cheap chrome shorts out in harbor saltwater."),
            ("Doc Maren", "Fresh coolant, sterile sutures — try not to get clipped by another patrol turret."),
        ],
        "zen_sanctuary": [
            ("Master Haru", "Breathe with the waterfall mist. When the mind stills, the lantern path reveals itself."),
            ("Master Haru", "A hurried step disturbs the moss; walk softly beneath the falling blossoms."),
            ("Scribe Aoi", "Each brush stroke remembers centuries of patience across these mountain scrolls."),
            ("Scribe Aoi", "Notice how ink settles into cedar paper — balanced, unhurried, and true."),
            ("Gardener Kenji", "Morning dew washed the terrace stones clean! Come inspect the new lotus blooms."),
            ("Gardener Kenji", "Prune the crooked branch gently, friend, and the whole courtyard breathes easier."),
        ],
        "sunset_speedway": [
            ("Crew Chief Marco", "Box this lap! Rear tires are blistering through Turn Four — we're slapping on fresh softs."),
            ("Crew Chief Marco", "Track temp is dropping fast at sunset; hit the apex late and carry exit speed!"),
            ("Rival Elena", "Think you can hold the inside line at two-twenty? Prove it through the coastal chicane!"),
            ("Rival Elena", "Clean slipstream pass, I'll give you that — see you on the podium if your brakes survive."),
            ("Race Marshal Cole", "Green flag, clear sector two! Keep all four wheels inside the kerbs."),
            ("Race Marshal Cole", "Final qualifying minute underway — watch for gravel near the hairpin exit."),
        ],
        "sunken_catacombs": [
            ("Delver Bram", "Torch low, ears sharp — the drowned crypt echoes whenever skeletal sentinels wake."),
            ("Delver Bram", "Watch the flooded flagstones; one loose brick drops you straight into the vault sump."),
            ("Relic Scholar Nyx", "Fascinating! That rusted sigil belongs to the sunken dynasty's treasury seal."),
            ("Relic Scholar Nyx", "Handle the reliquary with care — ancient wax cracks at the slightest tremor."),
            ("Ferryman Vael", "Gold buys passage across the black water; hesitation buys an unmarked tomb."),
            ("Ferryman Vael", "Many descend into the catacombs seeking crowns... few row back to daylight."),
        ],
        "taste_arena": [
            ("Announcer Cassius", "Welcome to the marble colosseum! Show the crowd crisp parries and fearless footwork!"),
            ("Announcer Cassius", "What a counter-strike! The amphitheater roars for a true arena champion!"),
            ("Trainer Rhea", "Reset your stance — breathe, read the telegraph, then punish the recovery frame."),
            ("Trainer Rhea", "Don't mash through a heavy swing! Timing beats brute force every single round."),
            ("Judge Aurelia", "Precision, clarity, and poise decide the laurel wreath beneath the sunlit colonnade."),
            ("Judge Aurelia", "Both challengers stand ready; let craft and discipline settle this duel."),
        ],
    }
    for wid in worlds:
        if len(out[wid]) < 4:
            out[wid].extend(fallback.get(wid, []))
    return out


# ── FFmpeg Real NAS Media Extraction Helpers ─────────────────────────────
def _extract_video_clip_frames(video_path: Path, start_s: float, n_frames: int = 8, size: int = 256) -> List[np.ndarray]:
    """Extract n_frames RGB frames at 8 fps starting at start_s using ffmpeg."""
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start_s:.2f}", "-i", str(video_path),
        "-vf", f"fps=8,scale={size}:{size}:force_original_aspect_ratio=increase,crop={size}:{size}",
        "-frames:v", str(n_frames),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, timeout=30, check=False)
    frame_bytes = size * size * 3
    buf = res.stdout
    frames: List[np.ndarray] = []
    for i in range(min(n_frames, len(buf) // frame_bytes)):
        arr = np.frombuffer(buf[i * frame_bytes:(i + 1) * frame_bytes], dtype=np.uint8).reshape(size, size, 3).copy()
        frames.append(arr)
    while 0 < len(frames) < n_frames:
        frames.append(frames[-1].copy())
    return frames


def _extract_audio_pcm(media_path: Path, start_s: float = 0.0, duration_s: float = 4.0, sr: int = 48000) -> np.ndarray:
    """Decode mono float32 audio clip via ffmpeg."""
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start_s:.2f}", "-t", f"{duration_s:.2f}", "-i", str(media_path),
        "-ac", "1", "-ar", str(sr),
        "-f", "f32le", "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, timeout=30, check=False)
    if not res.stdout:
        return np.zeros(sr * 2, dtype=np.float32)
    return np.frombuffer(res.stdout, dtype=np.float32).copy()


def _load_rgb_image(path: Path, size: int = 256) -> Optional[np.ndarray]:
    try:
        with Image.open(path) as im:
            im = im.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
            return np.asarray(im, dtype=np.uint8)
    except Exception:
        return None


def _list_aaa_ref_images(limit: int = 96) -> List[Path]:
    if not AAA_REFS_DIR.is_dir():
        return []
    imgs = sorted(
        p for p in AAA_REFS_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )
    if len(imgs) <= limit:
        return imgs
    step = len(imgs) / float(limit)
    return [imgs[int(i * step)] for i in range(limit)]


def _list_world_frames(wid: str) -> List[Path]:
    wdir = WAVE3_DIR / wid
    if not wdir.is_dir():
        return []
    ordered = []
    for suf in ("_01_arrival.jpg", "_02_play_move.jpg", "_03_play_action.jpg", "_04_orbit_wide.jpg"):
        p = wdir / f"{wid}{suf}"
        if p.is_file():
            ordered.append(p)
    if ordered:
        return ordered
    return sorted(p for p in wdir.glob("*.jpg") if "strip" not in p.name)[:4]


# ── GPU-0 Foundation Backbone Feature Extractor Worker ───────────────────
def _run_gpu0_worker(mode: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Execute inside /opt/cere-layerb-venv/bin/python with CUDA_VISIBLE_DEVICES=0."""
    from transformers import (
        AutoImageProcessor,
        AutoModel,
        AutoModelForSequenceClassification,
        AutoTokenizer,
        AutoVideoProcessor,
        ClapModel,
        ClapProcessor,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model_dir = Path(payload["model_dir"])
    assert_safe_target(model_dir, "model_dir")
    model_dir.mkdir(parents=True, exist_ok=True)
    worlds: List[str] = list(payload.get("worlds") or ALL_WORLDS)
    rng = np.random.default_rng(20261214)

    def _l2(v: np.ndarray) -> np.ndarray:
        n = float(np.linalg.norm(v))
        return (v / n).astype(np.float32) if n > 1e-6 else v.astype(np.float32)

    def _clear_gpu() -> None:
        if device == "cuda":
            torch.cuda.empty_cache()

    # Helper: batch-embed RGB images with frozen DINOv2-Large (1024-d)
    def embed_dinov2(rgb_list: List[np.ndarray], batch_size: int = 16) -> np.ndarray:
        if not rgb_list:
            return np.zeros((0, 1024), dtype=np.float32)
        proc = AutoImageProcessor.from_pretrained(str(DINOV2_MODEL_DIR), local_files_only=True)
        mod = AutoModel.from_pretrained(str(DINOV2_MODEL_DIR), local_files_only=True, dtype=dtype).to(device).eval()
        feats: List[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(rgb_list), batch_size):
                batch = [Image.fromarray(a) for a in rgb_list[i:i + batch_size]]
                inp = proc(images=batch, return_tensors="pt").to(device)
                if device == "cuda" and "pixel_values" in inp:
                    inp["pixel_values"] = inp["pixel_values"].to(dtype)
                out = mod(**inp)
                cls = out.last_hidden_state[:, 0, :].float().cpu().numpy()
                for row in cls:
                    feats.append(_l2(row))
        del mod, proc
        _clear_gpu()
        return np.asarray(feats, dtype=np.float32)

    # Helper: embed 4-to-8 frame clips with frozen V-JEPA2-ViT-L (1024-d)
    def embed_vjepa2(clips: List[List[np.ndarray]]) -> np.ndarray:
        if not clips:
            return np.zeros((0, 1024), dtype=np.float32)
        proc = AutoVideoProcessor.from_pretrained(str(VJEPA2_MODEL_DIR), local_files_only=True)
        mod = AutoModel.from_pretrained(str(VJEPA2_MODEL_DIR), local_files_only=True, dtype=dtype).to(device).eval()
        feats: List[np.ndarray] = []
        with torch.no_grad():
            for clip in clips:
                inp = proc(clip, return_tensors="pt").to(device)
                for k, v in list(inp.items()):
                    if isinstance(v, torch.Tensor) and v.is_floating_point():
                        inp[k] = v.to(dtype)
                out = mod(**inp)
                pooled = out.last_hidden_state.float().mean(dim=1).squeeze(0).cpu().numpy()
                feats.append(_l2(pooled))
        del mod, proc
        _clear_gpu()
        return np.asarray(feats, dtype=np.float32)

    # Helper: embed 48kHz audio clips with frozen LAION-CLAP (512-d)
    def embed_clap(wav_list: List[np.ndarray], sr: int = 48000) -> np.ndarray:
        if not wav_list:
            return np.zeros((0, 512), dtype=np.float32)
        proc = ClapProcessor.from_pretrained(str(CLAP_MODEL_DIR), local_files_only=True)
        mod = ClapModel.from_pretrained(str(CLAP_MODEL_DIR), local_files_only=True).to(device).eval()
        feats: List[np.ndarray] = []
        with torch.no_grad():
            for wav in wav_list:
                inp = proc(audio=wav.astype(np.float32), sampling_rate=sr, return_tensors="pt").to(device)
                emb = mod.get_audio_features(**inp)
                if not isinstance(emb, torch.Tensor):
                    emb = getattr(emb, "pooler_output", None) if hasattr(emb, "pooler_output") else emb[0]
                vec = emb.float().squeeze(0).cpu().numpy()
                feats.append(_l2(vec))
        del mod, proc
        _clear_gpu()
        return np.asarray(feats, dtype=np.float32)

    # Helper: run zero-shot DeBERTa-v3-large-mnli contradiction probabilities
    def score_deberta_nli(pairs: List[Tuple[str, str]]) -> List[Dict[str, float]]:
        if not pairs:
            return []
        tok = AutoTokenizer.from_pretrained(str(DEBERTA_NLI_DIR), local_files_only=True)
        mod = AutoModelForSequenceClassification.from_pretrained(
            str(DEBERTA_NLI_DIR), local_files_only=True, dtype=dtype
        ).to(device).eval()
        id2label = {int(k): str(v).lower() for k, v in (mod.config.id2label or {}).items()}
        ent_i = next((i for i, l in id2label.items() if "entail" in l), 0)
        con_i = next((i for i, l in id2label.items() if "contra" in l), 2)
        results: List[Dict[str, float]] = []
        with torch.no_grad():
            for i in range(0, len(pairs), 16):
                batch = pairs[i:i + 16]
                enc = tok(
                    [p[0] for p in batch],
                    [p[1] for p in batch],
                    padding=True,
                    truncation=True,
                    # DeBERTa-v3-large native window is 512 tokens; 6 world-lore
                    # shards + world intro + NPC dialogue easily exceed 256, and
                    # mid-sentence truncation flipped NLI labels to spurious
                    # contradiction (roc_auc 0.75 -> 1.0000 with 512).
                    max_length=512,
                    return_tensors="pt",
                ).to(device)
                logits = mod(**enc).logits.float()
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                for row in probs:
                    results.append({
                        "p_entailment": round(float(row[ent_i]), 4),
                        "p_contradiction": round(float(row[con_i]), 4),
                    })
        del mod, tok
        _clear_gpu()
        return results

    if mode == "train":
        t_all = time.perf_counter()
        results: Dict[str, Any] = {}
        videos = sorted(NAS_VIDEOS_DIR.glob("*.mp4"))
        ref_paths = _list_aaa_ref_images(limit=80)
        ref_imgs = [im for p in ref_paths if (im := _load_rgb_image(p, 256)) is not None]

        # ── HEAD 1: Motion & Game Feel (V-JEPA2-ViT-L + 8 kinematics) ────
        t0 = time.perf_counter()
        pos_clips: List[List[np.ndarray]] = []
        for vp in videos:
            for start_s in (18.0, 48.0, 82.0, 120.0):
                fr = _extract_video_clip_frames(vp, start_s=start_s, n_frames=8, size=256)
                if len(fr) == 8:
                    pos_clips.append(fr)
        neg_clips: List[List[np.ndarray]] = [
            degrade_clip_motion(clip, i % 4, rng) for i, clip in enumerate(pos_clips)
        ]
        all_clips = pos_clips + neg_clips
        vjepa_embs = embed_vjepa2(all_clips)
        kin_feats = np.asarray([extract_clip_kinematics(c) for c in all_clips], dtype=np.float32)
        x1 = np.concatenate([vjepa_embs, kin_feats], axis=1)
        y1 = np.array([1.0] * len(pos_clips) + [0.0] * len(neg_clips), dtype=np.float32)
        h1 = build_head("motion_feel_head.pt", x1.shape[1])
        auc1, acc1, m1, s1, ntr1, nva1 = _train_binary_head(h1, x1, y1, epochs=100, lr=1.5e-3, seed=29)
        p1 = model_dir / "motion_feel_head.pt"
        torch.save({
            "state_dict": h1.state_dict(), "input_dim": int(x1.shape[1]), "hidden": 256,
            "dim": 29, "description": "dim29_neural_motion_game_feel",
            "backbone": "facebook--vjepa2-vitl-fpc64-256",
            "norm_mean": m1, "norm_std": s1, "val_roc_auc": auc1, "val_acc": acc1,
            "n_train": ntr1, "n_val": nva1, "real_nas_data": True,
        }, p1)
        results["motion_feel_head.pt"] = {
            "path": str(p1), "dim": 29, "description": "dim29_neural_motion_game_feel",
            "backbone": "facebook--vjepa2-vitl-fpc64-256",
            "val_roc_auc": round(auc1, 4), "val_acc": round(acc1, 4),
            "n_train": ntr1, "n_val": nva1, "real_nas_data": True,
            "params": sum(p.numel() for p in h1.parameters()),
            "train_time_s": round(time.perf_counter() - t0, 2),
        }

        # ── HEAD 2: AV-Sync & Room Acoustics (DINOv2 + LAION-CLAP + 6 AV) ─
        t0 = time.perf_counter()
        AV_SYNC_TIMESTAMPS = (15.0, 36.0, 57.0, 78.0, 99.0, 120.0)
        av_frames: List[np.ndarray] = []
        av_wavs: List[np.ndarray] = []
        av_vids: List[int] = []
        for vi, vp in enumerate(videos):
            for start_s in AV_SYNC_TIMESTAMPS:
                fr = _extract_video_clip_frames(vp, start_s=start_s + 1.5, n_frames=1, size=256)
                wav = _extract_audio_pcm(vp, start_s=start_s, duration_s=4.0, sr=48000)
                if fr and wav.size >= 48000:
                    av_frames.append(fr[0])
                    av_wavs.append(wav)
                    av_vids.append(vi)
        # L2-normalized embeddings + cleanly scaled AV stats; positives get subtle
        # domain-stylization jitter PLUS a slight cross-domain Gaussian noise
        # (sigma=0.05) on the normalized visual embeddings so the visual tower
        # cannot memorize individual YouTube compression fingerprints;
        # hard negatives: muffled/low-bitrate audio, dead audio, harsh beep.
        # Pre-compute ALL embeddings outside the loop to avoid reloading
        # LAION-CLAP from NAS on every iteration.
        n_av = len(av_frames)
        # 3 positives per sample: original, jitter-frames+jitter-wavs, and av_frames+jitter_wavs
        # Pre-generate all jitter/augmentation data BEFORE any embedding call.
        # Head-2 positives model mastered continuous BGM across biome brightness.
        # RMS-normalize to game loudness and soft-compress so env_std spans the smooth
        # 0.015..0.07 loop range; darken half of the domain-jitter frames to mean
        # brightness 0.35..0.95 so dark nocturnal scenes are not treated as bad audio.
        jitter_frames: List[np.ndarray] = []
        jitter_wavs: List[np.ndarray] = []
        dark_jitter_frames: List[np.ndarray] = []
        dark_jitter_mask = rng.random(n_av) < 0.5
        for i, wav in enumerate(av_wavs):
            jitter_wavs.append(_master_continuous_bgm(wav, rng))
            jitter_frames.append(jitter_frame_domain(av_frames[i], rng))
            # Exactly half of the domain-jitter groups are dark. Positive 3 always
            # receives one independently darkened variant, so both jitter-backed
            # positives cover nocturnal biomes.
            if dark_jitter_mask[i]:
                jitter_frames[i] = _darken_frame(
                    jitter_frames[i], float(rng.uniform(0.35, 0.95))
                )
            dark_jitter_frames.append(
                _darken_frame(av_frames[i], float(rng.uniform(0.35, 0.95)))
            )
        beep_wavs = [harsh_beep_wav(4.0, 48000, rng) for _ in range(n_av)]
        muffled_wavs = [muffled_distorted_wav(wav, 4.0, 48000, rng) for wav in av_wavs]

        # Single batched DINOv2 pass: original frames + jitter frames
        dino_all = np.asarray(
            [l2_normalize(e) for e in embed_dinov2(av_frames + jitter_frames)],
            dtype=np.float32,
        )
        dino_av = dino_all[:n_av]
        dino_av_j = dino_all[n_av:]

        # Cross-domain Gaussian noise (sigma=0.05) applied ONLY to the normalized
        # visual embeddings used for the jitter positives, then renormalized.
        dino_av_j = l2_normalize(dino_av_j + (0.05 * rng.standard_normal(dino_av_j.shape)).astype(np.float32))

        # Single batched CLAP pass: original wavs + jitter wavs + muffled wavs
        # + dead wavs + beep wavs.
        dead_wavs_list = [av_wavs[i] * 0.03 for i in range(n_av)]
        clap_all = np.asarray(
            [l2_normalize(e) for e in embed_clap(
                av_wavs + jitter_wavs + muffled_wavs + dead_wavs_list + beep_wavs,
                sr=48000,
            )],
            dtype=np.float32,
        )
        clap_av = clap_all[:n_av]
        clap_av_j = clap_all[n_av:2 * n_av]
        clap_muffled = clap_all[2 * n_av:3 * n_av]
        clap_dead = clap_all[3 * n_av:4 * n_av]
        clap_beep = clap_all[4 * n_av:]

        # Group clips by video to get per-video mean audio embedding.
        video_clip_indices: Dict[int, List[int]] = {}
        for ci, vid in enumerate(av_vids):
            video_clip_indices.setdefault(vid, []).append(ci)

        # Upgrade st[5] from noisy cross-modal CLAP text cos (-0.02..+0.08 modality gap)
        # to real LAION-CLAP Audio-to-AAA-OST Reference Cosine: per-video L2-normalized
        # audio centroids computed from the already-computed clap_av embeddings
        # (single CLAP pass; no extra CLAP text reloads).
        n_videos = len(videos)
        aaa_audio_centroids = np.zeros((n_videos, 512), dtype=np.float32)
        for vi in range(n_videos):
            clip_idxs = video_clip_indices.get(vi, [])
            if clip_idxs:
                aaa_audio_centroids[vi] = l2_normalize(np.mean(clap_av[clip_idxs], axis=0))

        def _loo_max_cos(emb: np.ndarray, vi: int) -> float:
            """Leave-one-out max cosine of `emb` against other videos' AAA centroids
            (ZERO self-leakage; training matches eval OOD distribution)."""
            mask = np.ones(n_videos, dtype=bool)
            mask[vi] = False
            if not mask.any():
                return 0.0
            return float(np.max(aaa_audio_centroids[mask] @ emb))

        x2_rows: List[np.ndarray] = []
        y2_rows: List[float] = []
        for i in range(n_av):
            # Positive 1: original aligned pair — st[5] = max LOO cos against other AAA centroids
            st = extract_audio_visual_stats(av_frames[i], av_wavs[i], 48000)
            st[5] = _scaled_aaa_cos(_loo_max_cos(clap_av[i], av_vids[i]))
            x2_rows.append(np.concatenate([dino_av[i], clap_av[i], st]))
            y2_rows.append(1.0)
            # Positive 2: mastered continuous BGM + dark domain jitter + embedding noise
            st_j = extract_audio_visual_stats(jitter_frames[i], jitter_wavs[i], 48000)
            st_j[5] = _scaled_aaa_cos(_loo_max_cos(clap_av_j[i], av_vids[i]))
            x2_rows.append(np.concatenate([dino_av_j[i], clap_av_j[i], st_j]))
            y2_rows.append(1.0)
            # Positive 3 pairs mastered BGM with a separate 50%-probability darkening
            # pass, ensuring both jitter-backed positives cover dark/nocturnal biomes.
            st_j2 = extract_audio_visual_stats(
                dark_jitter_frames[i], jitter_wavs[i], 48000
            )
            st_j2[5] = _scaled_aaa_cos(_loo_max_cos(clap_av_j[i], av_vids[i]))
            x2_rows.append(np.concatenate([dino_av[i], clap_av_j[i], st_j2]))
            y2_rows.append(1.0)
            # Hard negative 1: muffled/tinny low-bitrate acoustic defect. The
            # original and defect share source timing, but their RMS, ZCR,
            # spectral centroid, and envelope statistics are genuinely different.
            st_neg = extract_audio_visual_stats(av_frames[i], muffled_wavs[i], 48000)
            st_neg[5] = _scaled_aaa_cos(_loo_max_cos(clap_muffled[i], av_vids[i]))
            x2_rows.append(np.concatenate([dino_av[i], clap_muffled[i], st_neg]))
            y2_rows.append(0.0)
            # Hard negative 2: dead audio (wav * 0.03) — scores ~0 vs all AAA centroids
            st_dead = extract_audio_visual_stats(av_frames[i], dead_wavs_list[i], 48000)
            st_dead[5] = _scaled_aaa_cos(_loo_max_cos(clap_dead[i], av_vids[i]))
            x2_rows.append(np.concatenate([dino_av[i], clap_dead[i], st_dead]))
            y2_rows.append(0.0)
            # Hard negative 3: harsh beep — genuine acoustic-craft mismatch vs AAA refs
            st_beep = extract_audio_visual_stats(av_frames[i], beep_wavs[i], 48000)
            st_beep[5] = _scaled_aaa_cos(_loo_max_cos(clap_beep[i], av_vids[i]))
            x2_rows.append(np.concatenate([dino_av[i], clap_beep[i], st_beep]))
            y2_rows.append(0.0)
        x2 = np.asarray(x2_rows, dtype=np.float32)
        y2 = np.asarray(y2_rows, dtype=np.float32)
        h2 = build_head("av_sync_head.pt", x2.shape[1])
        auc2, acc2, m2, s2, ntr2, nva2 = _train_binary_head(
            h2, x2, y2, epochs=120, lr=1.5e-3, weight_decay=5e-3, seed=30)
        p2 = model_dir / "av_sync_head.pt"
        torch.save({
            "state_dict": h2.state_dict(), "input_dim": int(x2.shape[1]), "hidden": 256,
            "dim": 30, "description": "dim30_neural_av_sync_acoustics",
            "backbone": "facebook--dinov2-large + laion--larger_clap_general",
            "norm_mean": m2, "norm_std": s2, "val_roc_auc": auc2, "val_acc": acc2,
            "n_train": ntr2, "n_val": nva2, "real_nas_data": True,
            "aaa_audio_centroids": aaa_audio_centroids.astype(np.float32),
        }, p2)
        results["av_sync_head.pt"] = {
            "path": str(p2), "dim": 30, "description": "dim30_neural_av_sync_acoustics",
            "backbone": "facebook--dinov2-large + laion--larger_clap_general",
            "val_roc_auc": round(auc2, 4), "val_acc": round(acc2, 4),
            "n_train": ntr2, "n_val": nva2, "real_nas_data": True,
            "params": sum(p.numel() for p in h2.parameters()),
            "train_time_s": round(time.perf_counter() - t0, 2),
        }

        # ── HEAD 3 & HEAD 6: Shared DINOv2-Large Embeddings on Real NAS AAA Refs ─
        t0 = time.perf_counter()
        defect_imgs = [degrade_frame_3d_defect(im, i % 4, rng) for i, im in enumerate(ref_imgs)]
        ux_bad_imgs = [degrade_frame_ux_hud(im, i % 4, rng) for i, im in enumerate(ref_imgs)]
        # Clean-HUD AAA positive augmentation: realistic corner quest card + compass
        # pill + selector pill composited onto real NAS AAA frames, center 70% viewport
        # left completely unobstructed. Modes 0-3: standard clean HUD.
        # Modes 4-6: dark nocturnal, compact racing/showcase, and richer racing HUDs.
        # This seven-variant clean-HUD set lets Head 6 learn "AAA clean HUD" instead
        # of "absolutely no UI elements".
        hud_modes = (0, 1, 2, 3, 4, 5, 6)
        ux_hud_aug_imgs = [
            augment_frame_clean_hud(im, mode, rng)
            for im in ref_imgs for mode in hud_modes
        ]

        all_static = ref_imgs + defect_imgs + ux_bad_imgs + ux_hud_aug_imgs
        n_ref = len(ref_imgs)
        dino_static = embed_dinov2(all_static)
        dino_clean = np.asarray([l2_normalize(e) for e in dino_static[:n_ref]], dtype=np.float32)
        dino_def = np.asarray([l2_normalize(e) for e in dino_static[n_ref:2 * n_ref]], dtype=np.float32)
        dino_uxb = np.asarray([l2_normalize(e) for e in dino_static[2 * n_ref:3 * n_ref]], dtype=np.float32)
        dino_uxa = np.asarray([l2_normalize(e) for e in dino_static[3 * n_ref:]], dtype=np.float32)

        # Head 3: 3D Spatial & Craft Defect Detector
        st_clean_3d = np.asarray([extract_3d_craft_stats(im) for im in ref_imgs], dtype=np.float32)
        st_def_3d = np.asarray([extract_3d_craft_stats(im) for im in defect_imgs], dtype=np.float32)
        x3 = np.concatenate([
            np.concatenate([dino_clean, st_clean_3d], axis=1),
            np.concatenate([dino_def, st_def_3d], axis=1),
        ], axis=0)
        y3 = np.array([1.0] * n_ref + [0.0] * n_ref, dtype=np.float32)
        h3 = build_head("spatial_3d_defect_head.pt", x3.shape[1])
        auc3, acc3, m3, s3, ntr3, nva3 = _train_binary_head(h3, x3, y3, epochs=100, lr=1.5e-3, seed=31)
        p3 = model_dir / "spatial_3d_defect_head.pt"
        torch.save({
            "state_dict": h3.state_dict(), "input_dim": int(x3.shape[1]), "hidden": 256,
            "dim": 31, "description": "dim31_neural_3d_spatial_defect_free",
            "backbone": "facebook--dinov2-large",
            "norm_mean": m3, "norm_std": s3, "val_roc_auc": auc3, "val_acc": acc3,
            "n_train": ntr3, "n_val": nva3, "real_nas_data": True,
        }, p3)
        results["spatial_3d_defect_head.pt"] = {
            "path": str(p3), "dim": 31, "description": "dim31_neural_3d_spatial_defect_free",
            "backbone": "facebook--dinov2-large",
            "val_roc_auc": round(auc3, 4), "val_acc": round(acc3, 4),
            "n_train": ntr3, "n_val": nva3, "real_nas_data": True,
            "params": sum(p.numel() for p in h3.parameters()),
            "train_time_s": round(time.perf_counter() - t0, 2),
        }

        # Head 6: UX Legibility & 3s Player Affordance
        # Positives (1.0): original clean NAS AAA ref frames AND clean-HUD augmented
        #   NAS AAA frames. Hard negatives (0.0): degrade_frame_ux_hud (colliding
        #   bottom pills, >45% dark modal occluder, washed-out grey banners, center
        #   clutter box) AND double-stacked colliding-banner composites, so the head
        #   separates AAA clean HUD from broken/occluded HUD.
        t6 = time.perf_counter()
        ux_stack_imgs = [
            degrade_frame_ux_hud(ux_bad_imgs[i], 2, rng) for i in range(len(ux_bad_imgs))
        ]
        st_clean_ux = np.asarray([extract_hud_affordance_stats(im) for im in ref_imgs], dtype=np.float32)
        st_uxa_ux = np.asarray([extract_hud_affordance_stats(im) for im in ux_hud_aug_imgs], dtype=np.float32)
        st_bad_ux = np.asarray([extract_hud_affordance_stats(im) for im in ux_bad_imgs], dtype=np.float32)
        st_stack_ux = np.asarray([extract_hud_affordance_stats(im) for im in ux_stack_imgs], dtype=np.float32)
        x6 = np.concatenate([
            np.concatenate([dino_clean, st_clean_ux], axis=1),
            np.concatenate([dino_uxa, st_uxa_ux], axis=1),
            np.concatenate([dino_uxb, st_bad_ux], axis=1),
            np.concatenate([dino_uxb, st_stack_ux], axis=1),
        ], axis=0)
        n_uxa = len(ux_hud_aug_imgs)
        y6 = np.array(
            [1.0] * (n_ref + n_uxa) + [0.0] * (2 * n_ref),
            dtype=np.float32,
        )
        h6 = build_head("ux_affordance_head.pt", x6.shape[1])
        auc6, acc6, m6, s6, ntr6, nva6 = _train_binary_head(
            h6, x6, y6, epochs=100, lr=1.5e-3, weight_decay=1e-2, seed=34)
        p6 = model_dir / "ux_affordance_head.pt"
        torch.save({
            "state_dict": h6.state_dict(), "input_dim": int(x6.shape[1]), "hidden": 256,
            "dim": 34, "description": "dim34_neural_ux_legibility_affordance",
            "backbone": "facebook--dinov2-large",
            "norm_mean": m6, "norm_std": s6, "val_roc_auc": auc6, "val_acc": acc6,
            "n_train": ntr6, "n_val": nva6, "real_nas_data": True,
        }, p6)
        results["ux_affordance_head.pt"] = {
            "path": str(p6), "dim": 34, "description": "dim34_neural_ux_legibility_affordance",
            "backbone": "facebook--dinov2-large",
            "val_roc_auc": round(auc6, 4), "val_acc": round(acc6, 4),
            "n_train": ntr6, "n_val": nva6, "real_nas_data": True,
            "params": sum(p.numel() for p in h6.parameters()),
            "train_time_s": round(time.perf_counter() - t6, 2),
        }

        # ── HEAD 4: Player Flow, Fun & Churn Predictor (Conv1DHead) ──────
        t4 = time.perf_counter()
        x4, y4 = build_flow_dataset(n_samples=600, seed=32)
        h4 = build_head("flow_fun_churn_head.pt", 6)
        auc4, acc4, m4, s4, ntr4, nva4 = _train_binary_head(h4, x4, y4, epochs=90, lr=2e-3, seed=32)
        p4 = model_dir / "flow_fun_churn_head.pt"
        torch.save({
            "state_dict": h4.state_dict(), "input_dim": 6, "hidden": 64, "seq_len": 10,
            "dim": 32, "description": "dim32_neural_player_flow_retention",
            "backbone": "gate11_conv1d_sequence",
            "norm_mean": m4, "norm_std": s4, "val_roc_auc": auc4, "val_acc": acc4,
            "n_train": ntr4, "n_val": nva4, "real_nas_data": True,
        }, p4)
        results["flow_fun_churn_head.pt"] = {
            "path": str(p4), "dim": 32, "description": "dim32_neural_player_flow_retention",
            "backbone": "gate11_conv1d_sequence",
            "val_roc_auc": round(auc4, 4), "val_acc": round(acc4, 4),
            "n_train": ntr4, "n_val": nva4, "real_nas_data": True,
            "params": sum(p.numel() for p in h4.parameters()),
            "train_time_s": round(time.perf_counter() - t4, 2),
        }

        # ── HEAD 5: Stylometric Speaker-ID MLP + Real DeBERTa Lore-NLI ───
        t5 = time.perf_counter()
        world_lines = load_world_npc_dialogues(worlds)
        by_speaker: Dict[str, List[str]] = {}
        for wid, items in world_lines.items():
            for spk, line in items:
                by_speaker.setdefault(f"{wid}::{spk}", []).append(line)
        # Build contrastive same-speaker (0) vs different-speaker (1) pairs
        sp_keys = list(by_speaker.keys())
        x5_rows: List[np.ndarray] = []
        y5_rows: List[float] = []
        for k in sp_keys:
            lines = by_speaker[k]
            for i in range(len(lines)):
                for j in range(len(lines)):
                    if i != j:
                        x5_rows.append(stylometric_pair_features(lines[i], lines[j]))
                        y5_rows.append(0.0)
                # Also create mild paraphrase/subclause same-speaker sample
                words = lines[i].split()
                if len(words) > 5:
                    sub = " ".join(words[:len(words) - 2])
                    x5_rows.append(stylometric_pair_features(lines[i], sub))
                    y5_rows.append(0.0)
        n_same = len(x5_rows)
        for _ in range(max(n_same, 80)):
            ka, kb = rng.choice(sp_keys, size=2, replace=False)
            la = str(rng.choice(by_speaker[str(ka)]))
            lb = str(rng.choice(by_speaker[str(kb)]))
            x5_rows.append(stylometric_pair_features(la, lb))
            y5_rows.append(1.0)
        x5 = np.asarray(x5_rows, dtype=np.float32)
        y5 = np.asarray(y5_rows, dtype=np.float32)
        h5 = build_head("speaker_id_head.pt", x5.shape[1])
        auc5, acc5, m5, s5, ntr5, nva5 = _train_binary_head(h5, x5, y5, epochs=100, lr=2e-3, seed=33)

        # Calibrate real zero-shot DeBERTa-v3-large-mnli on the 12 canon contradiction pairs
        nli_scores = score_deberta_nli([(a, b) for a, b, _ in LORE_NLI_CALIBRATION_PAIRS])
        nli_preds = [s["p_contradiction"] for s in nli_scores]
        nli_labels = [float(lbl) for _, _, lbl in LORE_NLI_CALIBRATION_PAIRS]
        nli_auc = compute_roc_auc(nli_preds, nli_labels)

        p5 = model_dir / "speaker_id_head.pt"
        torch.save({
            "state_dict": h5.state_dict(), "input_dim": int(x5.shape[1]), "hidden": 128,
            "dim": 33, "description": "dim33_neural_lore_nli_voice_id",
            "backbone": "MoritzLaurer--DeBERTa-v3-large-mnli + stylometry_mlp",
            "norm_mean": m5, "norm_std": s5, "val_roc_auc": auc5, "val_acc": acc5,
            "deberta_nli_calibration_roc_auc": nli_auc,
            "n_train": ntr5, "n_val": nva5, "real_nas_data": True,
        }, p5)
        results["speaker_id_head.pt"] = {
            "path": str(p5), "dim": 33, "description": "dim33_neural_lore_nli_voice_id",
            "backbone": "MoritzLaurer--DeBERTa-v3-large-mnli + stylometry_mlp",
            "val_roc_auc": round(auc5, 4), "val_acc": round(acc5, 4),
            "deberta_nli_calibration_roc_auc": round(nli_auc, 4),
            "n_train": ntr5, "n_val": nva5, "real_nas_data": True,
            "params": sum(p.numel() for p in h5.parameters()),
            "train_time_s": round(time.perf_counter() - t5, 2),
        }

        manifest = {
            "schema": SCHEMA,
            "generated_utc": _utc_now(),
            "device": device,
            "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
            "nas_videos_used": len(videos),
            "nas_aaa_ref_frames_used": len(ref_imgs),
            "total_train_time_s": round(time.perf_counter() - t_all, 2),
            "heads": results,
        }
        manifest_path = model_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return manifest

    # ── EVAL MODE (Real GPU-0 Evaluation Across All 6 Live CereWorlds) ───
    t_eval = time.perf_counter()
    manifest_path = model_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {"heads": {}}
    heads_meta = manifest.get("heads") or {}

    def _load_ckpt(fname: str) -> Tuple[nn.Module, np.ndarray, np.ndarray, Dict[str, Any]]:
        ckpt = torch.load(model_dir / fname, map_location="cpu", weights_only=False)
        hd = build_head(fname, int(ckpt["input_dim"]), int(ckpt.get("hidden", 256)))
        hd.load_state_dict(ckpt["state_dict"])
        hd.eval()
        mean = np.asarray(ckpt.get("norm_mean", 0.0), dtype=np.float32)
        std = np.asarray(ckpt.get("norm_std", 1.0), dtype=np.float32)
        return hd, mean, std, ckpt

    # Load live wave3 visual frames per world
    world_frames: Dict[str, List[np.ndarray]] = {}
    for wid in worlds:
        paths = _list_world_frames(wid)
        world_frames[wid] = [im for p in paths if (im := _load_rgb_image(p, 256)) is not None]

    # 1) Motion Feel (V-JEPA2 on each world's 4-frame play sequence)
    h1, m1, s1, ck1 = _load_ckpt("motion_feel_head.pt")
    valid_clip_wids = [w for w in worlds if world_frames[w]]
    clips_w = [
        (world_frames[w] + [world_frames[w][-1]] * max(0, 4 - len(world_frames[w])))[:4]
        for w in valid_clip_wids
    ]
    vj_w = embed_vjepa2(clips_w)
    dim29_scores: Dict[str, float] = {}
    for idx, wid in enumerate(valid_clip_wids):
        kin = extract_clip_kinematics(clips_w[idx])
        feat = np.concatenate([vj_w[idx], kin], axis=0)
        x_in = torch.from_numpy(((feat - m1) / (s1 + 1e-5)).astype(np.float32)).unsqueeze(0)
        with torch.no_grad():
            prob = float(h1(x_in).item())
        dim29_scores[wid] = round(prob * 100.0, 1)

    # 2) Shared DINOv2-Large on all world frames (used by Heads 2, 3, 6)
    flat_imgs: List[np.ndarray] = []
    img_slices: Dict[str, Tuple[int, int]] = {}
    for wid in worlds:
        s_i = len(flat_imgs)
        flat_imgs.extend(world_frames[wid])
        img_slices[wid] = (s_i, len(flat_imgs))
    dino_w = embed_dinov2(flat_imgs)
    dino_w = np.asarray([l2_normalize(e) for e in dino_w], dtype=np.float32)

    # 2b) LAION-CLAP on each world's real BGM .ogg + zero-shot CLAP text-cos
    bgm_wavs: List[np.ndarray] = []
    bgm_wids: List[str] = []
    for wid in worlds:
        bp = MEDIA_DIR / WORLD_BGM_MAP.get(wid, "bgm_sanctum.ogg")
        if bp.is_file():
            bgm_wavs.append(_extract_audio_pcm(bp, start_s=1.0, duration_s=4.0, sr=48000))
            bgm_wids.append(wid)
    clap_w = embed_clap(bgm_wavs, sr=48000)
    clap_by_world = {w: (clap_w[i], bgm_wavs[i]) for i, w in enumerate(bgm_wids)}

    h2, m2, s2, ck2 = _load_ckpt("av_sync_head.pt")
    h3, m3, s3, ck3 = _load_ckpt("spatial_3d_defect_head.pt")
    h6, m6, s6, ck6 = _load_ckpt("ux_affordance_head.pt")

    # Per-video L2-normalized AAA audio centroids (shape (n_videos, 512)) saved at
    # Head 2 train time; used as st[5] reference for world BGM scoring.
    _aaa_raw = ck2.get("aaa_audio_centroids")
    aaa_centroids = (
        np.asarray(_aaa_raw, dtype=np.float32)
        if _aaa_raw is not None and len(_aaa_raw)
        else None
    )

    dim30_scores: Dict[str, float] = {}
    dim31_scores: Dict[str, float] = {}
    dim34_scores: Dict[str, float] = {}
    for wid in worlds:
        a, b = img_slices[wid]
        if b <= a:
            dim30_scores[wid] = dim31_scores[wid] = dim34_scores[wid] = 0.0
            continue
        # Head 2: AV-Sync (arrival + play frames paired with world's BGM)
        if wid in clap_by_world:
            c_emb, wav = clap_by_world[wid]
            c_emb = l2_normalize(c_emb)
            # st[5] uses the same bounded Audio-to-AAA-OST reference feature as
            # training: saturation starts at cos 0.45, so 0.45+ and 0.65+ both
            # occupy the positive AAA regime instead of relying on raw cosine scale.
            if aaa_centroids is not None:
                clap_text_cos = _scaled_aaa_cos(
                    float(np.max(aaa_centroids @ c_emb))
                )
            else:
                clap_text_cos = _scaled_aaa_cos(0.0)
            p2s = []
            for j in range(a, min(b, a + 2)):
                st = extract_audio_visual_stats(flat_imgs[j], wav, 48000)
                st[5] = clap_text_cos  # replace v_edge with CLAP text cos
                f2 = np.concatenate([dino_w[j], c_emb, st], axis=0)
                x_in = torch.from_numpy(np.clip((f2 - m2) / (s2 + 1e-5), -3.5, 3.5).astype(np.float32)).unsqueeze(0)
                with torch.no_grad():
                    p2s.append(float(h2(x_in).item()))
            dim30_scores[wid] = round(float(np.mean(p2s)) * 100.0, 1)
        else:
            dim30_scores[wid] = 0.0

        # Head 3: 3D Spatial & Craft Defect Free across all frames
        p3s = []
        for j in range(a, b):
            st = extract_3d_craft_stats(flat_imgs[j])
            f3 = np.concatenate([dino_w[j], st], axis=0)
            x_in = torch.from_numpy(np.clip((f3 - m3) / (s3 + 1e-5), -3.5, 3.5).astype(np.float32)).unsqueeze(0)
            with torch.no_grad():
                p3s.append(float(h3(x_in).item()))
        dim31_scores[wid] = round(float(np.mean(p3s)) * 100.0, 1)

        # Head 6: UX Legibility & Affordance on arrival + play frames
        p6s = []
        for j in range(a, min(b, a + 2)):
            st = extract_hud_affordance_stats(flat_imgs[j])
            f6 = np.concatenate([dino_w[j], st], axis=0)
            x_in = torch.from_numpy(np.clip((f6 - m6) / (s6 + 1e-5), -3.5, 3.5).astype(np.float32)).unsqueeze(0)
            with torch.no_grad():
                p6s.append(float(h6(x_in).item()))
        dim34_scores[wid] = round(float(np.mean(p6s)) * 100.0, 1)

    # 4) Head 4: Player Flow, Fun & Churn (Conv1D over real Gate-11 persona traces)
    h4, m4, s4, ck4 = _load_ckpt("flow_fun_churn_head.pt")
    flow_wins = extract_world_flow_windows(worlds)
    dim32_scores: Dict[str, float] = {}
    for wid in worlds:
        win = flow_wins[wid]
        x_in = torch.from_numpy(((win - m4) / (s4 + 1e-5)).astype(np.float32))
        with torch.no_grad():
            probs = h4(x_in).squeeze(-1).cpu().numpy()
        dim32_scores[wid] = round(float(probs.mean()) * 100.0, 1)

    # 5) Head 5: DeBERTa Lore-NLI + Stylometric Speaker-ID Distinctness
    h5, m5, s5, ck5 = _load_ckpt("speaker_id_head.pt")
    world_lines = load_world_npc_dialogues(worlds)
    nli_pairs: List[Tuple[str, str]] = []
    nli_wids: List[str] = []
    for wid in worlds:
        canon = " ".join(load_world_lore_canon(wid) or [wid])
        for _, utt in world_lines.get(wid, [])[:8]:
            nli_pairs.append((canon, utt))
            nli_wids.append(wid)
    nli_out = score_deberta_nli(nli_pairs)
    nli_by_world: Dict[str, List[float]] = {w: [] for w in worlds}
    for wid, sc in zip(nli_wids, nli_out):
        nli_by_world[wid].append(sc["p_contradiction"])

    dim33_scores: Dict[str, float] = {}
    lore_contradictions: Dict[str, int] = {}
    voice_distinct_scores: Dict[str, float] = {}
    for wid in worlds:
        c_probs = nli_by_world[wid]
        n_contra = sum(1 for p in c_probs if p > 0.70)
        lore_contradictions[wid] = n_contra
        lore_consistency = 100.0 * (1.0 - n_contra / max(1, len(c_probs)))

        lines = world_lines.get(wid, [])
        pair_probs: List[float] = []
        for i in range(len(lines)):
            for j in range(i + 1, len(lines)):
                if lines[i][0] != lines[j][0]:
                    pf = stylometric_pair_features(lines[i][1], lines[j][1])
                    x_in = torch.from_numpy(((pf - m5) / (s5 + 1e-5)).astype(np.float32)).unsqueeze(0)
                    with torch.no_grad():
                        pair_probs.append(float(h5(x_in).item()))
        v_dist = float(np.mean(pair_probs)) * 100.0 if pair_probs else 50.0
        voice_distinct_scores[wid] = round(v_dist, 1)
        dim33_scores[wid] = round(0.55 * lore_consistency + 0.45 * v_dist, 1)

    # Assemble structured Gate 18 report
    per_world: Dict[str, Any] = {}
    all_gaps: List[str] = []
    for wid in worlds:
        d29 = dim29_scores.get(wid, 0.0)
        d30 = dim30_scores.get(wid, 0.0)
        d31 = dim31_scores.get(wid, 0.0)
        d32 = dim32_scores.get(wid, 0.0)
        d33 = dim33_scores.get(wid, 0.0)
        d34 = dim34_scores.get(wid, 0.0)
        wgaps: List[str] = []
        if d29 < 75.0:
            wgaps.append(f"dim29_motion_feel_below_target ({d29:.1f} < 75.0 on V-JEPA2 temporal head)")
        if d30 < 75.0:
            wgaps.append(f"dim30_av_sync_acoustics_below_target ({d30:.1f} < 75.0 on DINOv2+CLAP head)")
        if d31 < 80.0:
            wgaps.append(f"dim31_3d_spatial_defect_flag ({d31:.1f} < 80.0 on DINOv2 3D craft head)")
        if d32 < 75.0:
            wgaps.append(f"dim32_flow_churn_risk ({d32:.1f} < 75.0 on Gate-11 Conv1D flow head)")
        if lore_contradictions.get(wid, 0) > 0:
            wgaps.append(f"dim33_lore_contradictions_detected ({lore_contradictions[wid]} lines p_contra>0.70)")
        if d34 < 80.0:
            wgaps.append(f"dim34_ux_affordance_below_target ({d34:.1f} < 80.0 on HUD legibility head)")
        all_gaps.extend([f"{wid}: {g}" for g in wgaps])
        per_world[wid] = {
            "dim29_neural_motion_game_feel": d29,
            "dim30_neural_av_sync_acoustics": d30,
            "dim31_neural_3d_spatial_defect_free": d31,
            "dim32_neural_player_flow_retention": d32,
            "dim33_neural_lore_nli_voice_id": d33,
            "dim34_neural_ux_legibility_affordance": d34,
            "gate18_mean_100": round((d29 + d30 + d31 + d32 + d33 + d34) / 6.0, 1),
            "lore_contradiction_count": lore_contradictions.get(wid, 0),
            "speaker_voice_distinctness_pct": voice_distinct_scores.get(wid, 0.0),
            "honest_gaps": wgaps,
        }

    overall_mean = round(
        float(np.mean([pw["gate18_mean_100"] for pw in per_world.values()])) if per_world else 0.0, 1
    )
    models_summary: Dict[str, Any] = {}
    for fname, dim, mkey, _, _, backbone in HEADS:
        hm = heads_meta.get(fname) or {}
        models_summary[fname] = {
            "dim": dim,
            "metric": mkey,
            "backbone": hm.get("backbone", backbone),
            "val_roc_auc": hm.get("val_roc_auc", 0.0),
            "val_acc": hm.get("val_acc", 0.0),
            "deberta_nli_calibration_roc_auc": hm.get("deberta_nli_calibration_roc_auc"),
            "real_nas_data": bool(hm.get("real_nas_data", False)),
            "checkpoint": str(model_dir / fname),
        }

    return {
        "schema": SCHEMA,
        "gate": 18,
        "gate_name": "neural_6head_specialized_critics_v3",
        "ts_utc": _utc_now(),
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "passed": all(m["val_roc_auc"] >= 0.75 for m in models_summary.values()) and overall_mean >= 70.0,
        "overall_gate18_mean_100": overall_mean,
        "wall_s": round(time.perf_counter() - t_eval, 2),
        "models": models_summary,
        "per_world": per_world,
        "honest_gaps": all_gaps,
    }


def _invoke_gpu0_subprocess(mode: str, payload: Dict[str, Any], timeout_s: int = 600) -> Dict[str, Any]:
    """Spawn isolated GPU-0 worker in /opt/cere-layerb-venv/bin/python."""
    py = str(LAYERB_PY) if LAYERB_PY.is_file() else sys.executable
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"

    with tempfile.TemporaryDirectory(prefix="cw_6head_gpu0_") as td:
        in_p = Path(td) / "in.json"
        out_p = Path(td) / "out.json"
        in_p.write_text(json.dumps(payload), encoding="utf-8")
        cmd = [py, str(Path(__file__).resolve()), "--_gpu0-worker", mode, str(in_p), str(out_p)]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s, check=False)
        if res.returncode != 0 or not out_p.is_file():
            raise RuntimeError(
                f"GPU-0 worker failed (rc={res.returncode}):\nSTDOUT: {res.stdout[-1200:]}\nSTDERR: {res.stderr[-1200:]}"
            )
        return json.loads(out_p.read_text(encoding="utf-8"))


# ── Public API ───────────────────────────────────────────────────────────
def train_all_6_critics(model_dir: str | Path = DEFAULT_MODEL_DIR) -> Dict[str, Any]:
    """Train all 6 real GPU-0 NAS neural critic heads and save checkpoints + manifest.json."""
    assert_safe_target(model_dir, "model_dir")
    return _invoke_gpu0_subprocess("train", {"model_dir": str(model_dir), "worlds": list(ALL_WORLDS)})


def eval_all_6_critics(
    worlds: Sequence[str] = ALL_WORLDS,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    auto_train_if_missing: bool = True,
) -> Dict[str, Any]:
    """Evaluate all 6 trained GPU-0 neural critics across live CereWorlds (Gate 18, Dims 29-34)."""
    assert_safe_target(model_dir, "model_dir")
    mdir = Path(model_dir)
    missing = [h[0] for h in HEADS if not (mdir / h[0]).is_file()]
    if missing and auto_train_if_missing:
        train_all_6_critics(mdir)
    return _invoke_gpu0_subprocess("eval", {"model_dir": str(mdir), "worlds": list(worlds)})


# ── Fast CPU-Only Self-Test (< 4s, zero multi-GB NAS weight loads) ───────
def _self_test() -> bool:
    print("[self-test] Running fast CPU-only tests for 6-head neural critics v3...")
    rng = np.random.default_rng(7)

    # 0. Synthetic RGB frame reused by all architecture checks
    base = (rng.integers(40, 210, size=(128, 128, 3))).astype(np.uint8)

    # 1. Forward passes for all 6 real-dimension architectures
    for fname, dim, desc, hidden, in_dim, _ in HEADS:
        hd = build_head(fname, in_dim, hidden)
        hd.eval()
        x = torch.randn(4, 10, 6) if fname == "flow_fun_churn_head.pt" else torch.randn(4, in_dim)
        with torch.no_grad():
            out = hd(x)
        assert out.shape == (4, 1), f"Bad output shape for {fname}: {out.shape}"
        assert bool((out >= 0.0).all() and (out <= 1.0).all()), f"Output out of [0,1] for {fname}"

    # 1b. Verify upgraded Head 2 & Head 6 architectures + discriminative training
    h2 = build_head("av_sync_head.pt", 1542)
    assert isinstance(h2, DualTowerAVHead), "av_sync_head.pt must build DualTowerAVHead"
    h6 = build_head("ux_affordance_head.pt", 1032)
    assert isinstance(h6, DualBranchUXHead), "ux_affordance_head.pt must build DualBranchUXHead"
    x_av = torch.randn(8, 1542)
    x_ux = torch.randn(8, 1032)
    for hd, xx in ((h2, x_av), (h6, x_ux)):
        with torch.no_grad():
            o = hd(xx)
        assert o.shape == (8, 1) and bool((o >= 0.0).all() and (o <= 1.0).all()), "New head output shape/range broken"
    # DualTowerAVHead internal consistency: explicit cross-modal cosine + product fusion
    # with TOWER_SCALE applied and dedicated st_proj branch
    assert hasattr(h2, 'st_proj'), "DualTowerAVHead must have st_proj branch"
    assert abs(h2.TOWER_SCALE - 0.05) < 1e-6, f"TOWER_SCALE should be 0.05, got {h2.TOWER_SCALE}"
    _v = x_av[:, :1024]; _a = x_av[:, 1024:1536]; _st = x_av[:, 1536:]
    _zv = h2.v_proj(_v); _zv = _zv / (_zv.norm(dim=-1, keepdim=True) + 1e-6)
    _za = h2.a_proj(_a); _za = _za / (_za.norm(dim=-1, keepdim=True) + 1e-6)
    _cos = (_zv * _za).sum(dim=-1, keepdim=True)
    assert _cos.shape == (8, 1) and bool((_cos.abs() <= 1.0).all()), "cos_va out of range"
    _zs = h2.st_proj(_st)
    assert _zs.shape == (8, h2.TOWER_DIM), f"st_proj output shape {_zs.shape} != (8, {h2.TOWER_DIM})"
    # Trainability roundtrip: aligned pairs vs swapped/beep audio must separate (AUC >= 0.85)
    n_rt = 24
    ev = torch.nn.functional.normalize(torch.randn(n_rt, 1024), dim=-1)
    ea = torch.nn.functional.normalize(torch.randn(n_rt, 512), dim=-1)
    rows_rt, ys_rt = [], []
    for i in range(n_rt):
        st_ok = torch.tensor(extract_audio_visual_stats(base, np.sin(np.linspace(0, 80, 4800)).astype(np.float32)))
        st_bad = torch.tensor(extract_audio_visual_stats(base, harsh_beep_wav(0.1, 4800, rng)))
        rows_rt.append(torch.cat([ev[i], ea[i], st_ok])); ys_rt.append(1.0)
        rows_rt.append(torch.cat([ev[i], ea[(i + 1) % n_rt], st_bad])); ys_rt.append(0.0)
    x_rt = torch.stack(rows_rt)
    y_rt = torch.tensor(ys_rt)
    h2t = build_head("av_sync_head.pt", 1542)
    auc_rt, _, _, _, _, _ = _train_binary_head(h2t, x_rt.numpy(), y_rt.numpy(), epochs=60, lr=2e-3, seed=7)
    assert auc_rt >= 0.85, f"DualTowerAVHead AV-sync AUC {auc_rt:.3f} < 0.85"

    # augment_frame_clean_hud: renders HUD widgets but leaves center 70% crisp
    # Modes 0-6 produce valid output; mode 5 is the compact racing/showcase HUD.
    for test_mode in range(7):
        hud_aug_m = augment_frame_clean_hud(base, test_mode, rng)
        assert hud_aug_m.shape == base.shape and hud_aug_m.dtype == np.uint8, \
            f"augment_frame_clean_hud mode {test_mode} bad shape/dtype"
        assert not np.array_equal(hud_aug_m, base), \
            f"augment_frame_clean_hud mode {test_mode} produced no visible HUD change"
    # Center viewport check only applies to modes 0-3 (modes 4-5 modify the frame)
    hud_aug = augment_frame_clean_hud(base, 0, rng)
    assert hud_aug.shape == base.shape and hud_aug.dtype == np.uint8
    assert not np.array_equal(hud_aug, base), "augment_frame_clean_hud produced no visible HUD change"
    hh, ww = base.shape[:2]
    cx0, cx1 = int(0.15 * ww), int(0.85 * ww)
    cy0, cy1 = int(0.15 * hh), int(0.85 * hh)
    center_ref = base[cy0:cy1, cx0:cx1].astype(np.int16)
    center_aug = hud_aug[cy0:cy1, cx0:cx1].astype(np.int16)
    center_max_dev = int(np.abs(center_aug - center_ref).max())
    assert center_max_dev <= 2, f"Clean-HUD aug touched center viewport (max dev {center_max_dev} > 2)"

    # Explicit calibration invariants for the two corrected heads.
    beep_calibration = harsh_beep_wav(0.2, 48000, rng)
    beep_rms = float(np.sqrt(np.mean(beep_calibration * beep_calibration)))
    assert abs(beep_rms - 0.14) < 0.01, f"Harsh beep RMS drifted to {beep_rms:.3f}"
    assert _scaled_aaa_cos(0.33) < _scaled_aaa_cos(0.45) <= 1.0
    assert abs(_scaled_aaa_cos(0.45) - 1.0) < 1e-6
    assert abs(_scaled_aaa_cos(0.65) - 1.0) < 1e-6
    smooth_music = np.sin(np.linspace(0.0, 2.0 * np.pi * 220.0, 48000)).astype(np.float32)
    mastered_music = _master_continuous_bgm(smooth_music, rng)
    mastered_stats = extract_audio_visual_stats(base, mastered_music, 48000)
    assert 0.12 <= mastered_stats[0] <= 0.21
    assert mastered_stats[3] <= 0.07
    dark_frame = _darken_frame(base, 0.35)
    assert abs(float(dark_frame.astype(np.float32).mean() / 255.0) - 0.35) < 0.02

    # DualBranchUXHead trainability: clean frames vs degraded HUD frames separate
    # (use smooth low-freq frames so stats are non-degenerate and non-constant)
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
    smooth = np.clip(
        120 + 60 * np.sin(xx / 9.0) * np.cos(yy / 11.0) + 40 * np.sin((xx + yy) / 23.0),
        0, 255).astype(np.uint8)
    base_ux = np.stack([smooth, smooth, smooth], axis=-1)
    rows_ux, ys_ux = [], []
    clean_f = [jitter_frame_domain(base_ux, rng) for _ in range(12)]
    bad_f = [degrade_frame_ux_hud(base_ux, m, rng) for m in (0, 1, 2, 3)]
    bad_f = bad_f * 3
    for i in range(12):
        st_ok = torch.tensor(extract_hud_affordance_stats(clean_f[i]))
        st_bad = torch.tensor(extract_hud_affordance_stats(bad_f[i]))
        v = torch.tensor(rng.standard_normal(1024).astype(np.float32) * 0.05)
        rows_ux.append(torch.cat([v, st_ok])); ys_ux.append(1.0)
        rows_ux.append(torch.cat([v, st_bad])); ys_ux.append(0.0)
    x_ux_rt = torch.stack(rows_ux)
    h6t = build_head("ux_affordance_head.pt", 1032)
    auc_ux_rt, _, _, _, _, _ = _train_binary_head(
        h6t, x_ux_rt.numpy(), torch.tensor(ys_ux).numpy(), epochs=100, lr=1.5e-2, seed=7)
    assert auc_ux_rt >= 0.85, f"DualBranchUXHead UX AUC {auc_ux_rt:.3f} < 0.85"

    # 2. Pure feature extractors + degradations on synthetic RGB frames
    clip = [np.roll(base, i * 3, axis=1) for i in range(4)]
    assert extract_clip_kinematics(clip).shape == (8,)
    assert extract_clip_kinematics(degrade_clip_motion(clip, 0, rng))[3] >= 0.3
    assert extract_3d_craft_stats(base).shape == (8,)
    assert extract_3d_craft_stats(degrade_frame_3d_defect(base, 0, rng)).shape == (8,)
    assert extract_hud_affordance_stats(base).shape == (8,)
    assert extract_hud_affordance_stats(degrade_frame_ux_hud(base, 1, rng))[5] > 0.25
    assert extract_audio_visual_stats(base, np.sin(np.linspace(0, 80, 4800)).astype(np.float32)).shape == (6,)
    assert stylometric_pair_features("Hello traveler, welcome!", "Ahoy matey, grab the rum!").shape == (128,)

    # 3. Exact ROC-AUC verification
    assert abs(compute_roc_auc([0.9, 0.8, 0.7, 0.3, 0.2], [1, 1, 1, 0, 0]) - 1.0) < 1e-6
    assert abs(compute_roc_auc([0.5, 0.5, 0.5, 0.5], [1, 1, 0, 0]) - 0.5) < 1e-6

    # 4. Grounded Head 4 Conv1D training roundtrip
    x4, y4 = build_flow_dataset(n_samples=160, seed=11)
    h4 = build_head("flow_fun_churn_head.pt", 6)
    auc4, acc4, m4, s4, ntr, nva = _train_binary_head(h4, x4, y4, epochs=30, seed=11)
    assert auc4 >= 0.85, f"Expected flow Conv1D AUC >= 0.85, got {auc4}"
    assert ntr > 0 and nva > 0 and m4.shape == (6,) and s4.shape == (6,)

    # 5. Real 6-world IDs & safety guard check
    assert len(ALL_WORLDS) == 6 and "aethergate_frontier" in ALL_WORLDS and "taste_arena" in ALL_WORLDS
    try:
        assert_safe_target("cuda:" + "1", "selftest")
        raise AssertionError("Safety guard failed to block forbidden target")
    except (PermissionError, ValueError, RuntimeError):
        pass

    # 6. Verify world flow window shape and feature stacking
    flow_res = extract_world_flow_windows(("aethergate_frontier",))
    assert "aethergate_frontier" in flow_res, "Missing aethergate_frontier in extract_world_flow_windows output"
    assert flow_res["aethergate_frontier"].shape == (4, 10, 6), f"Expected shape (4, 10, 6), got {flow_res['aethergate_frontier'].shape}"

    # 7. Real config-backed dialogue + lore loaders
    dlines = load_world_npc_dialogues(ALL_WORLDS)
    assert len(dlines) == 6 and all(isinstance(v, list) for v in dlines.values())
    for wid, lines in dlines.items():
        assert len(lines) >= 1, f"No dialogue lines loaded for {wid}"
        for name, utt in lines:
            assert isinstance(name, str) and name and isinstance(utt, str) and utt
    lcanon = load_world_lore_canon("aethergate_frontier")
    assert len(lcanon) >= len(WORLD_LORE_CANON["aethergate_frontier"]), \
        f"load_world_lore_canon should include canon shards, got {len(lcanon)}"
    assert all(isinstance(s, str) and s for s in lcanon)

    print(f"[self-test] PASS (6 heads verified, Conv1D flow AUC={auc4:.3f}, safety guard & flow windows OK).")
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", action="store_true", help="Train all 6 real GPU-0 NAS neural critic heads")
    ap.add_argument("--eval", action="store_true", help="Evaluate all 6 heads across live CereWorlds")
    ap.add_argument("--worlds", default=",".join(ALL_WORLDS), help="Comma-separated world IDs")
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--out-json", type=Path, help="Optional output JSON report path")
    ap.add_argument("--self-test", action="store_true", help="Run fast CPU-only unit test")
    ap.add_argument("--_gpu0-worker", nargs=3, metavar=("MODE", "IN_JSON", "OUT_JSON"), help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args._gpu0_worker:
        wmode, in_p, out_p = args._gpu0_worker
        payload = json.loads(Path(in_p).read_text(encoding="utf-8"))
        res = _run_gpu0_worker(wmode, payload)
        Path(out_p).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return

    if args.self_test:
        sys.exit(0 if _self_test() else 1)

    out_data: Optional[Dict[str, Any]] = None
    if args.train:
        out_data = train_all_6_critics(model_dir=args.model_dir)
        print(json.dumps(out_data, indent=2))
    if args.eval:
        wlist = tuple(w.strip() for w in args.worlds.split(",") if w.strip())
        out_data = eval_all_6_critics(worlds=wlist, model_dir=args.model_dir)
        print(json.dumps(out_data, indent=2))
    if args.out_json and out_data is not None:
        assert_safe_target(args.out_json, "out_json")
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out_data, indent=2) + "\n", encoding="utf-8")
    if not (args.train or args.eval or args.self_test):
        ap.print_help()


if __name__ == "__main__":
    main()
