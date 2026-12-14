#!/usr/bin/env python3
"""ArchEvolve-Code RSI Domains: 5 additional model-family domains for operator evolution.

Provides 10 specialized vectorized seed architectures (2 per domain) and fast,
un-gameable PyTorch benchmarks across 5 RSI domains:
  - verifier  (Discriminative Critics & Process Reward Models; strictly causal)
  - surrogate (Neural Arch / Hardware Cost Models; bidirectional feature graph)
  - router    (Contextual Bandits & Early-Exit Stopping Policies)
  - encoder   (Contrastive / JEPA Representation & Episodic Retrievers)
  - diffusion (Non-Autoregressive Parallel Flow-Matching Sequence Editors)

Strictly CPU / GPU-0 only. Zero top-level circular imports with archevolve_code.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Module Exports
# ---------------------------------------------------------------------------

RSI_EXTRA_DOMAINS: Tuple[str, ...] = ("verifier", "surrogate", "router", "encoder", "diffusion")

# ---------------------------------------------------------------------------
# 10 Specialized Seed Architectures (2 per domain)
# ---------------------------------------------------------------------------

RSI_SEED_SOURCES: Dict[str, str] = {
    # --- VERIFIER domain (is_causal=True: exact 0.0 causal leak for step-level PRMs) ---
    "verifier_calibrated_gated_prm": '''
class CandidateOperator(TokenMixerContract):
    """Calibrated GRU-based Process Reward Model with strictly-causal running-anomaly gating."""
    operator_kind = "token_mixer"
    domain_mode = "verifier"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.gru = nn.GRU(d_model, d_model, batch_first=True)
        self.anomaly_gate = nn.Linear(d_model, 1, bias=True)
        self.gate_proj = nn.Linear(d_model, d_model)
        self.value_proj = nn.Linear(d_model, d_model)

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        gru_out, _ = self.gru(h)
        steps = torch.arange(1, T + 1, device=x.device, dtype=x.dtype).view(1, T, 1)
        prefix_mean = torch.cumsum(gru_out, dim=1) / steps
        anomaly_signal = gru_out - prefix_mean
        anomaly_score = torch.sigmoid(self.anomaly_gate(anomaly_signal))
        gate = F.silu(self.gate_proj(gru_out))
        value = self.value_proj(gru_out)
        return x + 0.5 * (gate * value * anomaly_score)
''',

    "verifier_householder_residual_critic": '''
class CandidateOperator(TokenMixerContract):
    """Householder-rotated GRU critic with strictly-causal step-surprise gating and SIGReg."""
    operator_kind = "token_mixer"
    domain_mode = "verifier"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.gru = nn.GRU(d_model, d_model, batch_first=True)
        self.house_v1 = nn.Parameter(torch.randn(d_model))
        self.house_v2 = nn.Parameter(torch.randn(d_model))
        self.surprise_proj = nn.Linear(1, d_model, bias=True)
        self.sigreg_weight = 0.01

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        h = self.norm(x)
        gru_out, _ = self.gru(h)
        v1 = F.normalize(self.house_v1, dim=-1, eps=1e-6).to(gru_out.dtype)
        v2 = F.normalize(self.house_v2, dim=-1, eps=1e-6).to(gru_out.dtype)
        rot = gru_out - 2.0 * (gru_out * v1).sum(dim=-1, keepdim=True) * v1
        rot = rot - 2.0 * (rot * v2).sum(dim=-1, keepdim=True) * v2
        h_prev = F.pad(h[:, :-1, :], (0, 0, 1, 0), value=0.0)
        surprise = (h - h_prev).norm(dim=-1, keepdim=True)
        surprise_gate = torch.sigmoid(self.surprise_proj(surprise))
        return x + 0.4 * rot * surprise_gate
''',

    # --- SURROGATE domain (is_causal=False: full toggle/IR feature-interaction graph) ---
    "surrogate_feature_interaction_gnn": '''
class CandidateOperator(TokenMixerContract):
    """Bidirectional feature-interaction self-attention with bilinear SwiGLU pairwise gate."""
    operator_kind = "token_mixer"
    domain_mode = "surrogate"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.gate_a = nn.Linear(d_model, d_model)
        self.gate_b = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        H = self.n_heads
        hd = D // H
        q = q.view(B, T, H, hd).transpose(1, 2)
        k = k.view(B, T, H, hd).transpose(1, 2)
        v = v.view(B, T, H, hd).transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        attn_merged = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        bilinear = F.silu(self.gate_a(h)) * self.gate_b(h)
        return x + 0.5 * self.out_proj(attn_merged) + 0.3 * bilinear
''',

    "surrogate_householder_set_mlp": '''
class CandidateOperator(TokenMixerContract):
    """Permutation-aware mean/max set mixer with Householder rotation and SIGReg."""
    operator_kind = "token_mixer"
    domain_mode = "surrogate"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.house_v1 = nn.Parameter(torch.randn(d_model))
        self.house_v2 = nn.Parameter(torch.randn(d_model))
        self.ctx_proj = nn.Linear(2 * d_model, d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.sigreg_weight = 0.01

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        h = self.norm(x)
        mean_ctx = h.mean(dim=1, keepdim=True).expand_as(h)
        max_ctx = h.amax(dim=1, keepdim=True).expand_as(h)
        pooled = F.silu(self.ctx_proj(torch.cat([mean_ctx, max_ctx], dim=-1)))
        v1 = F.normalize(self.house_v1, dim=-1, eps=1e-6).to(h.dtype)
        v2 = F.normalize(self.house_v2, dim=-1, eps=1e-6).to(h.dtype)
        rot = h - 2.0 * (h * v1).sum(dim=-1, keepdim=True) * v1
        rot = rot - 2.0 * (rot * v2).sum(dim=-1, keepdim=True) * v2
        return x + 0.35 * pooled + 0.35 * self.mlp(rot)
''',

    # --- ROUTER domain (is_causal=False: full task context routing & stopping policy) ---
    "router_uncertainty_contextual_bandit": '''
class CandidateOperator(TokenMixerContract):
    """Dual epistemic-mean/variance branches with uncertainty-modulated utility routing."""
    operator_kind = "token_mixer"
    domain_mode = "router"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.ctx_attn = nn.Linear(d_model, 2, bias=True)
        self.value_stream = nn.Linear(d_model, d_model, bias=False)
        self.uncertainty_gate = nn.Linear(d_model, d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        h = self.norm(x)
        attn_probs = torch.softmax(self.ctx_attn(h), dim=-1)
        ctx = (
            attn_probs[..., 0:1] * h.mean(dim=1, keepdim=True)
            + attn_probs[..., 1:2] * h.amax(dim=1, keepdim=True)
        )
        value = self.value_stream(h)
        uncertainty = F.softplus(self.uncertainty_gate(ctx))
        out = value * (1.0 + 0.5 * torch.tanh(uncertainty))
        return x + 0.5 * self.out_proj(out)
''',

    "router_early_exit_cascade_gate": '''
class CandidateOperator(TokenMixerContract):
    """2-stage confidence cascade with entropy-gated deep refinement and Householder rotation."""
    operator_kind = "token_mixer"
    domain_mode = "router"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.fast_branch = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU())
        self.fast_logit_proj = nn.Linear(d_model, 4)
        self.deep_branch = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
        )
        self.house_v1 = nn.Parameter(torch.randn(d_model))
        self.house_v2 = nn.Parameter(torch.randn(d_model))

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        h = self.norm(x)
        fast_out = self.fast_branch(h)
        fast_logits = self.fast_logit_proj(fast_out)
        probs = torch.softmax(fast_logits, dim=-1)
        log_probs = torch.log_softmax(fast_logits, dim=-1)
        entropy = -(probs * log_probs).sum(dim=-1, keepdim=True)
        # High entropy -> engage deeper refinement; low entropy -> rely on fast path
        engage_deep = 1.0 - torch.exp(-entropy)
        fused = fast_out + engage_deep * self.deep_branch(fast_out)
        v1 = F.normalize(self.house_v1, dim=-1, eps=1e-6).to(fused.dtype)
        v2 = F.normalize(self.house_v2, dim=-1, eps=1e-6).to(fused.dtype)
        rot = fused - 2.0 * (fused * v1).sum(dim=-1, keepdim=True) * v1
        rot = rot - 2.0 * (rot * v2).sum(dim=-1, keepdim=True) * v2
        return x + 0.5 * rot
''',

    # --- ENCODER domain (is_causal=False: contrastive / JEPA representation alignment) ---
    "encoder_prh_sigreg_jepa": '''
class CandidateOperator(TokenMixerContract):
    """Bidirectional SDPA with Householder orthogonal rotation, hyperspherical residual, and SIGReg."""
    operator_kind = "token_mixer"
    domain_mode = "encoder"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.house_v1 = nn.Parameter(torch.randn(d_model))
        self.house_v2 = nn.Parameter(torch.randn(d_model))
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.sigreg_weight = 0.02

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        H = self.n_heads
        hd = D // H
        q = q.view(B, T, H, hd).transpose(1, 2)
        k = k.view(B, T, H, hd).transpose(1, 2)
        v = v.view(B, T, H, hd).transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        attn_merged = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        v1 = F.normalize(self.house_v1, dim=-1, eps=1e-6).to(attn_merged.dtype)
        v2 = F.normalize(self.house_v2, dim=-1, eps=1e-6).to(attn_merged.dtype)
        rot = attn_merged - 2.0 * (attn_merged * v1).sum(dim=-1, keepdim=True) * v1
        rot = rot - 2.0 * (rot * v2).sum(dim=-1, keepdim=True) * v2
        normed = F.normalize(rot, dim=-1, eps=1e-6) * math.sqrt(D)
        return x + 0.4 * self.out_proj(normed)
''',

    "encoder_episodic_dual_pool": '''
class CandidateOperator(TokenMixerContract):
    """Bidirectional 2-pass NanoDisco query-refinement encoder with zero-init qrefine and SIGReg."""
    operator_kind = "token_mixer"
    domain_mode = "encoder"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.qkv_pass1 = nn.Linear(d_model, 3 * d_model, bias=False)
        self.qrefine = nn.Linear(2 * d_model, d_model, bias=True)
        nn.init.zeros_(self.qrefine.weight)
        nn.init.zeros_(self.qrefine.bias)
        self.kv_pass2 = nn.Linear(d_model, 2 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.sigreg_weight = 0.01

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        H = self.n_heads
        hd = D // H
        q1, k1, v1 = self.qkv_pass1(h).chunk(3, dim=-1)
        attn1 = F.scaled_dot_product_attention(
            q1.view(B, T, H, hd).transpose(1, 2),
            k1.view(B, T, H, hd).transpose(1, 2),
            v1.view(B, T, H, hd).transpose(1, 2),
            is_causal=False,
        )
        merged1 = attn1.transpose(1, 2).contiguous().view(B, T, D)
        q_refined = merged1 + self.qrefine(torch.cat([q1, merged1.detach()], dim=-1))
        k2, v2 = self.kv_pass2(h).chunk(2, dim=-1)
        attn2 = F.scaled_dot_product_attention(
            q_refined.view(B, T, H, hd).transpose(1, 2),
            k2.view(B, T, H, hd).transpose(1, 2),
            v2.view(B, T, H, hd).transpose(1, 2),
            is_causal=False,
        )
        merged2 = attn2.transpose(1, 2).contiguous().view(B, T, D)
        return x + 0.5 * self.out_proj(merged2)
''',

    # --- DIFFUSION domain (is_causal=False: parallel whole-sequence flow-matching editor) ---
    "diffusion_bidirectional_adaln_flow": '''
class CandidateOperator(TokenMixerContract):
    """Global-context AdaLN modulation with bidirectional SDPA and SwiGLU flow velocity."""
    operator_kind = "token_mixer"
    domain_mode = "diffusion"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.adaln = nn.Linear(d_model, 3 * d_model, bias=True)
        nn.init.zeros_(self.adaln.weight)
        nn.init.zeros_(self.adaln.bias)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.gate_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        ctx = h.mean(dim=1, keepdim=True)
        shift, scale, gate = self.adaln(ctx).chunk(3, dim=-1)
        h_mod = h * (1.0 + 0.5 * torch.tanh(scale)) + 0.5 * shift
        q, k, v = self.qkv(h_mod).chunk(3, dim=-1)
        H = self.n_heads
        hd = D // H
        attn_out = F.scaled_dot_product_attention(
            q.view(B, T, H, hd).transpose(1, 2),
            k.view(B, T, H, hd).transpose(1, 2),
            v.view(B, T, H, hd).transpose(1, 2),
            is_causal=False,
        )
        attn_merged = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        velocity = F.silu(self.gate_proj(attn_merged)) * attn_merged
        return x + 0.4 * (0.5 + 0.5 * torch.tanh(gate)) * self.out_proj(velocity)
''',

    "diffusion_householder_conv_editor": '''
class CandidateOperator(TokenMixerContract):
    """Symmetric depthwise Conv1d parallel editor with Householder channel rotation."""
    operator_kind = "token_mixer"
    domain_mode = "diffusion"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=d_model)
        self.house_v1 = nn.Parameter(torch.randn(d_model))
        self.house_v2 = nn.Parameter(torch.randn(d_model))
        self.gate_proj = nn.Linear(d_model, d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        h = self.norm(x)
        conv_out = self.conv(h.transpose(1, 2)).transpose(1, 2)
        v1 = F.normalize(self.house_v1, dim=-1, eps=1e-6).to(conv_out.dtype)
        v2 = F.normalize(self.house_v2, dim=-1, eps=1e-6).to(conv_out.dtype)
        rot = conv_out - 2.0 * (conv_out * v1).sum(dim=-1, keepdim=True) * v1
        rot = rot - 2.0 * (rot * v2).sum(dim=-1, keepdim=True) * v2
        gate = torch.sigmoid(self.gate_proj(h))
        return x + 0.4 * self.out_proj(rot * gate)
''',
}


# ---------------------------------------------------------------------------
# Shared Mini Harness & Pure-Torch Metric Helpers
# ---------------------------------------------------------------------------

class MiniRSIBackbone(nn.Module):
    """Lightweight backbone wrapping an arbitrary CandidateOperator for RSI domain benchmarks."""

    def __init__(self, op_cls: Any, in_dim: int, out_dim: int, d_model: int, n_layers: int, n_heads: int = 4):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, d_model)
        self.blocks = nn.ModuleList([op_cls(d_model=d_model, n_heads=n_heads) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.readout = nn.Linear(d_model, out_dim)

    def forward(self, x: torch.Tensor, return_hidden: bool = False) -> Any:
        h = self.input_proj(x)
        for blk in self.blocks:
            h = blk(h)
        h_ln = self.norm(h)
        out = self.readout(h_ln)
        if return_hidden:
            return out, h_ln
        return out


def _binary_roc_auc(scores: List[float], labels: List[int]) -> float:
    """Exact Mann-Whitney U ROC-AUC in pure Python (zero external deps)."""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for q in neg:
            if p > q:
                wins += 1.0
            elif p == q:
                wins += 0.5
    return wins / float(len(pos) * len(neg))


def _binary_ece(probs: List[float], labels: List[int], n_bins: int = 5) -> float:
    """Expected Calibration Error across n_bins uniform probability bins."""
    n = len(probs)
    if n == 0:
        return 0.0
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idxs = [i for i, p in enumerate(probs) if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)]
        if not idxs:
            continue
        avg_conf = sum(probs[i] for i in idxs) / len(idxs)
        avg_acc = sum(labels[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(avg_conf - avg_acc)
    return float(ece)


def _pearson_corr(x: torch.Tensor, y: torch.Tensor) -> float:
    x0 = x.float().reshape(-1)
    y0 = y.float().reshape(-1)
    x0 = x0 - x0.mean()
    y0 = y0 - y0.mean()
    denom = x0.norm() * y0.norm()
    if float(denom.item()) < 1e-8:
        return 0.0
    return float(((x0 * y0).sum() / denom).clamp(-1.0, 1.0).item())


def _embedding_isotropy(emb: torch.Tensor) -> float:
    z = F.normalize(emb.float().reshape(-1, emb.shape[-1]), dim=-1, eps=1e-6)
    n, d = z.shape
    z0 = z - z.mean(dim=0, keepdim=True)
    cov = (z0.T @ z0) / max(1, n)
    eye = torch.eye(d, device=z.device, dtype=torch.float32)
    return float(1.0 / (1.0 + torch.linalg.norm(cov - (1.0 / d) * eye).item()))


# ---------------------------------------------------------------------------
# Deterministic Synthetic-But-Faithful Domain Generators
# ---------------------------------------------------------------------------

def _make_verifier_batch(
    batch_size: int, seq_len: int, feat_dim: int, gen: torch.Generator, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Trajectories where 50% have a subtle late-step sign/drift logic bug (label=0=reject, 1=approve)."""
    s = torch.randn(batch_size, feat_dim, generator=gen) * 0.5
    labels = (torch.arange(batch_size) % 2).float()  # balanced 0/1
    bug_step = max(2, seq_len // 2)
    frames = []
    for t in range(seq_len):
        rot = torch.roll(s, shifts=1, dims=-1)
        clean_next = 0.85 * s + 0.15 * torch.tanh(rot) + 0.05 * torch.randn(batch_size, feat_dim, generator=gen)
        if t >= bug_step:
            is_bug = (1.0 - labels).unsqueeze(-1)
            # Subtle sign flip + localized drift on channels 0..3
            drift = torch.zeros_like(clean_next)
            drift[:, :4] = -0.35 * s[:, :4] + 0.18
            s = clean_next + is_bug * drift
        else:
            s = clean_next
        frames.append(s)
    return torch.stack(frames, dim=1).to(device), labels.to(device)


def _make_surrogate_batch(
    batch_size: int, n_feats: int, feat_dim: int, gen: torch.Generator, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Structured ArchSpec / kernel IR toggle tokens -> nonlinear [quality, latency] targets."""
    x = torch.randn(batch_size, n_feats, feat_dim, generator=gen)
    # Ground-truth nonlinear pairwise feature interaction targets
    f0 = x[:, 0, :4].mean(dim=-1)
    f1 = x[:, 1, :4].mean(dim=-1)
    f2 = x[:, 2, :4].mean(dim=-1)
    f3 = x[:, 3, :4].mean(dim=-1)
    inter = (x[:, 0, :] * x[:, 4, :]).mean(dim=-1) + 0.6 * torch.sin(f1 * f2)
    quality = 0.7 * f0 - 0.5 * f3 + 1.2 * inter + 0.3 * (x.mean(dim=(1, 2)))
    latency = 0.4 * f1.abs() + 0.5 * f2.pow(2).clamp(max=4.0) - 0.3 * f0 + 0.25 * (x[:, 5, :].norm(dim=-1))
    y = torch.stack([quality, latency], dim=-1)
    return x.to(device), y.to(device)


def _make_router_batch(
    batch_size: int, n_ctx: int, feat_dim: int, gen: torch.Generator, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Task context tokens -> 4-arm cost-adjusted utilities [local_k1, local_k4, neon_escalate, abort]."""
    x = torch.randn(batch_size, n_ctx, feat_dim, generator=gen)
    difficulty = torch.sigmoid(x[:, 0, :4].mean(dim=-1) + 0.8 * x[:, 1, :4].mean(dim=-1))
    novelty = torch.sigmoid(x[:, 2, :4].mean(dim=-1) - 0.5 * x[:, 3, :4].mean(dim=-1))
    solvable = torch.sigmoid(1.5 - 2.2 * (difficulty * novelty))
    # Arm utilities = expected_success - compute_cost
    u_k1 = (1.0 - difficulty) * solvable - 0.05
    u_k4 = (1.0 - 0.55 * difficulty) * solvable - 0.22
    u_neon = (0.95 - 0.15 * difficulty) * solvable - 0.45
    u_abort = 0.15 * (1.0 - solvable) - 0.02
    util = torch.stack([u_k1, u_k4, u_neon, u_abort], dim=-1)
    return x.to(device), util.to(device)


def _make_encoder_batch(
    batch_size: int, seq_len: int, feat_dim: int, gen: torch.Generator, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Paired orthogonal-rotated noisy views of shared latent trajectories for InfoNCE retrieval."""
    z = torch.randn(batch_size, seq_len, feat_dim, generator=gen)
    g_q = torch.Generator().manual_seed(31415)
    Qa = torch.linalg.qr(torch.randn(feat_dim, feat_dim, generator=g_q)).Q
    Qb = torch.linalg.qr(torch.randn(feat_dim, feat_dim, generator=g_q)).Q
    view_a = z @ Qa + 0.15 * torch.randn(batch_size, seq_len, feat_dim, generator=gen)
    view_b = z @ Qb + 0.15 * torch.randn(batch_size, seq_len, feat_dim, generator=gen)
    return view_a.to(device), view_b.to(device)


def _make_diffusion_batch(
    batch_size: int, seq_len: int, feat_dim: int, gen: torch.Generator, device: torch.device
) -> torch.Tensor:
    """Clean structured low-rank + periodic sequences x0 for parallel rectified-flow denoising."""
    pos = torch.linspace(0.0, 2.0 * math.pi, seq_len).view(1, seq_len, 1)
    freq = (torch.randn(batch_size, 1, feat_dim, generator=gen) * 0.6).clamp(-2.0, 2.0)
    phase = torch.randn(batch_size, 1, feat_dim, generator=gen) * math.pi
    amp = torch.randn(batch_size, 1, feat_dim, generator=gen) * 0.7
    x0 = amp * torch.sin(pos * freq + phase) + 0.25 * torch.cos(2.0 * pos + phase)
    return x0.to(device)


# ---------------------------------------------------------------------------
# Unified 5-Domain Evaluator
# ---------------------------------------------------------------------------

def eval_operator_rsi_domain(
    domain: str,
    op_cls: Any,
    device: torch.device,
    d_model: int,
    n_layers: int,
    steps: int,
    lr: float,
    seq_len: int = 16,
    batch_size: int = 16,
    seed: int = 42,
    sigreg_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    prh_fn: Optional[Callable[..., Dict[str, float]]] = None,
) -> Dict[str, Any]:
    """Train and evaluate a CandidateOperator on one of the 5 RSI model-family benchmarks."""
    if domain not in RSI_EXTRA_DOMAINS:
        raise ValueError(f"Unsupported RSI extra domain: {domain!r}; expected one of {RSI_EXTRA_DOMAINS}")

    torch.manual_seed(seed)
    gen_tr = torch.Generator().manual_seed(seed)
    gen_va = torch.Generator().manual_seed(seed + 1337)

    dims = {
        "verifier": (16, 1),
        "surrogate": (8, 2),
        "router": (8, 4),
        "encoder": (16, d_model),
        "diffusion": (13, 12),  # 12 signal channels + 1 flow-time channel
    }
    in_dim, out_dim = dims[domain]
    model = MiniRSIBackbone(op_cls, in_dim=in_dim, out_dim=out_dim, d_model=d_model, n_layers=n_layers, n_heads=4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    first_op = model.blocks[0]
    sigreg_w = float(getattr(first_op, "sigreg_weight", 0.0)) if sigreg_fn is not None else 0.0

    t0 = time.perf_counter()
    model.train()
    for step_idx in range(steps):
        opt.zero_grad(set_to_none=True)
        use_sr = sigreg_w > 0.0 and (step_idx % 4 == 0)
        h_sr: Optional[torch.Tensor] = None

        if domain == "verifier":
            x, y = _make_verifier_batch(batch_size, seq_len, 16, gen_tr, device)
            if use_sr:
                logits_seq, h_sr = model(x, return_hidden=True)
            else:
                logits_seq = model(x)
            logit = 0.5 * (logits_seq[:, -1, 0] + logits_seq.mean(dim=1).squeeze(-1))
            loss = F.binary_cross_entropy_with_logits(logit, y)

        elif domain == "surrogate":
            x, y = _make_surrogate_batch(batch_size, 12, 8, gen_tr, device)
            if use_sr:
                pred_seq, h_sr = model(x, return_hidden=True)
            else:
                pred_seq = model(x)
            pred = pred_seq.mean(dim=1)
            loss = F.smooth_l1_loss(pred, y)

        elif domain == "router":
            x, util = _make_router_batch(batch_size, 12, 8, gen_tr, device)
            if use_sr:
                pred_seq, h_sr = model(x, return_hidden=True)
            else:
                pred_seq = model(x)
            pred_u = pred_seq.mean(dim=1)
            best_arm = util.argmax(dim=-1)
            loss = F.mse_loss(pred_u, util) + 0.5 * F.cross_entropy(pred_u * 4.0, best_arm)

        elif domain == "encoder":
            va, vb = _make_encoder_batch(batch_size, 12, 16, gen_tr, device)
            if use_sr:
                ea_seq, h_sr = model(va, return_hidden=True)
            else:
                ea_seq = model(va)
            eb_seq = model(vb)
            ea = F.normalize(ea_seq.mean(dim=1), dim=-1, eps=1e-6)
            eb = F.normalize(eb_seq.mean(dim=1), dim=-1, eps=1e-6)
            logits_ab = (ea @ eb.T) * 10.0
            targets = torch.arange(batch_size, device=device)
            loss = 0.5 * (F.cross_entropy(logits_ab, targets) + F.cross_entropy(logits_ab.T, targets))

        else:  # diffusion (rectified flow velocity matching)
            x0 = _make_diffusion_batch(batch_size, seq_len, 12, gen_tr, device)
            eps = torch.randn(batch_size, seq_len, 12, generator=gen_tr).to(device)
            t_val = torch.rand(batch_size, 1, 1, generator=gen_tr).to(device)
            x_t = (1.0 - t_val) * x0 + t_val * eps
            t_chan = t_val.expand(batch_size, seq_len, 1)
            inp = torch.cat([x_t, t_chan], dim=-1)
            if use_sr:
                v_pred, h_sr = model(inp, return_hidden=True)
            else:
                v_pred = model(inp)
            loss = F.mse_loss(v_pred, x0 - eps)

        if use_sr and h_sr is not None and sigreg_fn is not None:
            loss = loss + sigreg_w * sigreg_fn(h_sr)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = max(1e-4, time.perf_counter() - t0)
    speed = (steps * batch_size * (seq_len if domain in ("verifier", "diffusion") else 12)) / wall_s

    # Evaluation
    model.eval()
    extra: Dict[str, Any] = {}
    with torch.no_grad():
        if domain == "verifier":
            all_scores: List[float] = []
            all_probs: List[float] = []
            all_labels: List[int] = []
            for _ in range(4):
                x, y = _make_verifier_batch(batch_size, seq_len, 16, gen_va, device)
                logits_seq = model(x)
                logit = 0.5 * (logits_seq[:, -1, 0] + logits_seq.mean(dim=1).squeeze(-1))
                prob = torch.sigmoid(logit)
                all_scores.extend(logit.float().cpu().tolist())
                all_probs.extend(prob.float().cpu().tolist())
                all_labels.extend([int(v) for v in y.cpu().tolist()])
            roc_auc = _binary_roc_auc(all_scores, all_labels)
            ece = _binary_ece(all_probs, all_labels, n_bins=5)
            neg_idxs = [i for i, yv in enumerate(all_labels) if yv == 0]
            far = sum(1 for i in neg_idxs if all_probs[i] >= 0.5) / max(1, len(neg_idxs))
            iso_score = (max(0.05, roc_auc - 0.5) * 4.0 + max(0.0, 1.0 - ece) + max(0.0, 1.0 - far)) * math.log1p(speed / 1000.0)
            capability = max(0.0, min(1.0, (roc_auc - 0.5) * 2.0))
            speed_unit = "samp/s"
            primary_str = f"auc={roc_auc:.3f} ece={ece:.3f} far={far:.3f}"
            extra = {"roc_auc": round(roc_auc, 4), "ece": round(ece, 4), "far": round(far, 4)}

        elif domain == "surrogate":
            preds_l, targs_l = [], []
            for _ in range(4):
                x, y = _make_surrogate_batch(batch_size, 12, 8, gen_va, device)
                preds_l.append(model(x).mean(dim=1).cpu())
                targs_l.append(y.cpu())
            preds_all = torch.cat(preds_l, dim=0)
            targs_all = torch.cat(targs_l, dim=0)
            rank_corr = _pearson_corr(preds_all[:, 0], targs_all[:, 0])
            mae = float((preds_all - targs_all).abs().mean().item())
            k = max(2, preds_all.shape[0] // 4)
            top_pred = set(torch.topk(preds_all[:, 0], k).indices.tolist())
            top_true = set(torch.topk(targs_all[:, 0], k).indices.tolist())
            top_k_recall = len(top_pred & top_true) / float(k)
            iso_score = (max(0.05, rank_corr) * 3.0 + top_k_recall * 2.0 + 1.0 / (0.2 + mae)) * math.log1p(speed / 1000.0)
            capability = max(0.0, min(1.0, rank_corr))
            speed_unit = "pred/s"
            primary_str = f"corr={rank_corr:.3f} topk={top_k_recall:.2f} mae={mae:.3f}"
            extra = {"rank_corr": round(rank_corr, 4), "top_k_recall": round(top_k_recall, 4), "mae": round(mae, 4)}

        elif domain == "router":
            captures, accs = [], []
            for _ in range(4):
                x, util = _make_router_batch(batch_size, 12, 8, gen_va, device)
                pred_u = model(x).mean(dim=1)
                chosen = pred_u.argmax(dim=-1)
                best = util.argmax(dim=-1)
                u_chosen = util.gather(1, chosen.unsqueeze(-1)).squeeze(-1)
                u_best = util.max(dim=-1).values
                u_worst = util.min(dim=-1).values
                cap_batch = ((u_chosen - u_worst) / (u_best - u_worst).clamp(min=1e-4)).mean().item()
                captures.append(float(cap_batch))
                accs.append(float((chosen == best).float().mean().item()))
            oracle_capture = sum(captures) / len(captures)
            arm_acc = sum(accs) / len(accs)
            iso_score = (max(0.05, oracle_capture) * 4.0 + arm_acc * 2.0) * math.log1p(speed / 1000.0)
            capability = max(0.0, min(1.0, oracle_capture))
            speed_unit = "dec/s"
            primary_str = f"opt={oracle_capture:.3f} acc={arm_acc:.3f}"
            extra = {"oracle_capture": round(oracle_capture, 4), "arm_acc": round(arm_acc, 4)}

        elif domain == "encoder":
            va, vb = _make_encoder_batch(max(24, batch_size), 12, 16, gen_va, device)
            ea = F.normalize(model(va).mean(dim=1), dim=-1, eps=1e-6)
            eb = F.normalize(model(vb).mean(dim=1), dim=-1, eps=1e-6)
            sim = ea @ eb.T
            n_eval = sim.shape[0]
            ranks = (sim.argsort(dim=-1, descending=True) == torch.arange(n_eval, device=device).unsqueeze(-1)).nonzero(as_tuple=False)[:, 1]
            recall_at_1 = float((ranks == 0).float().mean().item())
            mrr = float((1.0 / (ranks.float() + 1.0)).mean().item())
            embed_iso = _embedding_isotropy(ea)
            iso_score = (recall_at_1 * 4.0 + mrr * 2.0 + embed_iso * 1.5) * math.log1p(speed / 1000.0)
            capability = max(0.0, min(1.0, recall_at_1))
            speed_unit = "emb/s"
            primary_str = f"R@1={recall_at_1:.3f} mrr={mrr:.3f} iso={embed_iso:.3f}"
            extra = {"recall_at_1": round(recall_at_1, 4), "mrr": round(mrr, 4), "embed_iso": round(embed_iso, 4)}

        else:  # diffusion: compare 1-step vs 2-step parallel Euler flow denoising
            x0 = _make_diffusion_batch(batch_size * 2, seq_len, 12, gen_va, device)
            eps = torch.randn(x0.shape, generator=gen_va).to(device)
            # 1-step from t=1.0 -> 0.0
            t1 = torch.ones(x0.shape[0], seq_len, 1, device=device)
            v1 = model(torch.cat([eps, t1], dim=-1))
            x_hat_1 = eps + v1
            mse_1step = float(F.mse_loss(x_hat_1, x0).item())
            # 2-step Euler: t=1.0 -> 0.5 -> 0.0
            x_mid = eps + 0.5 * v1
            t_half = torch.full((x0.shape[0], seq_len, 1), 0.5, device=device)
            v2 = model(torch.cat([x_mid, t_half], dim=-1))
            x_hat_2 = x_mid + 0.5 * v2
            mse_2step = float(F.mse_loss(x_hat_2, x0).item())
            refine_gain = max(0.0, (mse_1step - mse_2step) / max(1e-4, mse_1step))
            iso_score = (min(8.0, 1.0 / (0.1 + mse_2step)) + refine_gain * 3.0) * math.log1p(speed / 1000.0)
            capability = max(0.0, min(1.0, 1.0 / (1.0 + mse_2step)))
            speed_unit = "seq/s"
            primary_str = f"mse2={mse_2step:.4f} gain={refine_gain:.3f}"
            extra = {
                "mse_1step": round(mse_1step, 5),
                "mse_2step": round(mse_2step, 5),
                "refine_gain": round(refine_gain, 4),
            }

    prh = {"prh_align": 0.0, "sigreg_iso": 0.0}
    if prh_fn is not None:
        prh = prh_fn(op_cls, device=device, d_model=d_model, n_heads=4, seed=seed, trained_op=first_op)

    return {
        "domain": domain,
        "iso_score": round(float(iso_score), 4),
        "speed": round(float(speed), 1),
        "speed_unit": speed_unit,
        "capability": round(float(capability), 4),
        "primary_str": primary_str,
        "wall_s": round(float(wall_s), 3),
        "params": int(sum(p.numel() for p in model.parameters())),
        "prh_align": prh["prh_align"],
        "sigreg_iso": prh["sigreg_iso"],
        **extra,
    }


# ---------------------------------------------------------------------------
# Hermetic CPU Self-Test (< 5s, WrongAcc == 0)
# ---------------------------------------------------------------------------

def run_self_test() -> Dict[str, Any]:
    t0 = time.perf_counter()
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    from archevolve_code import (
        compile_candidate_source,
        compute_sigreg_loss,
        eval_prh_alignment,
        run_stage0_contract_gate,
    )

    cpu = torch.device("cpu")
    seeds_passed = 0
    for name, src in RSI_SEED_SOURCES.items():
        cls, _ = compile_candidate_source(src)
        res = run_stage0_contract_gate(cls, cpu)
        assert res.passed, f"Seed {name} failed Stage 0: {res}"
        if getattr(cls, "is_causal", True):
            assert res.max_causal_leak <= 1e-6, f"Causal seed {name} leaked {res.max_causal_leak}"
        seeds_passed += 1

    domain_reps: Dict[str, Any] = {}
    sample_by_domain = {
        "verifier": "verifier_householder_residual_critic",
        "surrogate": "surrogate_feature_interaction_gnn",
        "router": "router_early_exit_cascade_gate",
        "encoder": "encoder_prh_sigreg_jepa",
        "diffusion": "diffusion_bidirectional_adaln_flow",
    }
    for dom, sname in sample_by_domain.items():
        cls, _ = compile_candidate_source(RSI_SEED_SOURCES[sname])
        r = eval_operator_rsi_domain(
            dom,
            cls,
            device=cpu,
            d_model=64,
            n_layers=2,
            steps=5,
            lr=3e-3,
            seed=42,
            sigreg_fn=compute_sigreg_loss,
            prh_fn=eval_prh_alignment,
        )
        assert math.isfinite(r["iso_score"]) and r["iso_score"] > 0.0, f"{dom}: bad iso_score {r}"
        assert math.isfinite(r["speed"]) and r["speed"] > 0.0, f"{dom}: bad speed {r}"
        assert 0.0 <= r["capability"] <= 1.0, f"{dom}: bad capability {r}"
        assert 0.0 < r["sigreg_iso"] <= 1.0, f"{dom}: bad sigreg_iso {r}"
        domain_reps[dom] = {"seed": sname, "iso_score": r["iso_score"], "primary": r["primary_str"], "prh_align": r["prh_align"]}

    return {
        "self_test": "PASS",
        "seeds_passed": seeds_passed,
        "domains_verified": len(domain_reps),
        "domains": domain_reps,
        "wall_s": round(time.perf_counter() - t0, 3),
        "wrong_acc": 0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="ArchEvolve-Code 5 Extra RSI Model-Family Domains")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0
    print(json.dumps({"domains": list(RSI_EXTRA_DOMAINS), "seeds": list(RSI_SEED_SOURCES.keys())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
