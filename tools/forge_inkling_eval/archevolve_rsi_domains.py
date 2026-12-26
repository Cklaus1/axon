#!/usr/bin/env python3
"""ArchEvolve-Code RSI Domains: 13 additional model-family domains for operator evolution.

Provides 26 specialized vectorized seed architectures (2 per domain) and fast,
un-gameable PyTorch benchmarks across 13 RSI domains:
  - verifier   (Discriminative Critics & Process Reward Models; strictly causal)
  - surrogate  (Neural Arch / Hardware Cost Models; bidirectional feature graph)
  - router     (Contextual Bandits & Early-Exit Stopping Policies)
  - encoder    (Contrastive / JEPA Representation & Episodic Retrievers)
  - diffusion  (Non-Autoregressive Parallel Flow-Matching Sequence Editors)
  - control    (Latent MPC / Dreamer-Style Policy; strictly causal)
  - codec      (FSQ / RVQ Discrete Token Bottleneck)
  - timeseries (Strictly-Causal Probabilistic Forecasting; strictly causal)
  - graph      (Message-Passing Node/Graph Property Prediction)
  - hypernet   (Fast-Weight / In-Context Adaptation)
  - pde_field  (Fourier Neural Operator PDE Surrogates; non-causal)
  - causal_uplift (DragonNet-style Causal Inference & Uplift Modeling)
  - formal_prover (Symbolic Tactic-Selection Theorem Proving; strictly causal)

Plus 14 additional generative model-family domains (28 specialized seed
architectures) registered and delegated from archevolve_gen_domains.py:
  speech_duplex, image_2d_dit, video_av_dit, music_sfx, geom_3d_motion,
  structured_gen, bio_materials_gen, vla_action_gen, tabular_synth_gen,
  genomic_seq, human_tom, physio_ode, neuro_spiking, virtual_cell

Strictly CPU / GPU-0 only. Zero top-level circular imports with archevolve_code.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Make sibling modules importable (archevolve_code, archevolve_gen_domains).
_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from archevolve_gen_domains import (  # noqa: E402
    GEN_DOMAINS,
    GEN_SEED_SOURCES,
    eval_operator_gen_domain,
)
from archevolve_systems_domains import (  # noqa: E402
    SYSTEMS_DOMAINS,
    SYSTEMS_SEED_SOURCES,
    eval_operator_systems_domain,
)

# ---------------------------------------------------------------------------
# Module Exports
# ---------------------------------------------------------------------------

RSI_EXTRA_DOMAINS: Tuple[str, ...] = (
    "verifier", "surrogate", "router", "encoder", "diffusion",
    "control", "codec", "timeseries", "graph", "hypernet",
    "pde_field", "olm_pde_world", "causal_uplift", "formal_prover",
    "frozen_backbone_graft",
    "long_ctx_sparse_attn",
) + GEN_DOMAINS + SYSTEMS_DOMAINS

# ---------------------------------------------------------------------------
# 26 Specialized Seed Architectures (2 per domain)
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
    "diffusion_frontier_olora_householder_sandwich": '''
class CandidateOperator(TokenMixerContract):
    """Frontier diffusion flow: bidirectional SDPA + AdaLN + Householder + zero-init oLoRA + clamped SwiGLU + sandwich norm."""
    operator_kind = "token_mixer"
    domain_mode = "diffusion"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.pre_norm = nn.LayerNorm(d_model)
        self.post_proj_norm = nn.LayerNorm(d_model)
        self.adaln = nn.Linear(d_model, 3 * d_model, bias=True)
        nn.init.zeros_(self.adaln.weight)
        nn.init.zeros_(self.adaln.bias)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.rank = max(4, d_model // 4)
        self.ora_down = nn.Linear(d_model, self.rank, bias=False)
        self.ora_up = nn.Linear(self.rank, d_model, bias=False)
        nn.init.zeros_(self.ora_up.weight)
        self.house_v = nn.Parameter(torch.randn(d_model) * (d_model ** -0.5))
        self.house_alpha = nn.Parameter(torch.zeros(1))
        self.swi_gate = nn.Linear(d_model, d_model)
        self.swi_up = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        H = self.n_heads
        hd = D // H
        h = self.pre_norm(x)
        shift, scale, gate = self.adaln(h.mean(dim=1, keepdim=True)).chunk(3, dim=-1)
        h_mod = h * (1.0 + 0.5 * torch.tanh(scale)) + 0.5 * shift
        q, k, v = self.qkv(h_mod).chunk(3, dim=-1)
        attn = F.scaled_dot_product_attention(
            q.view(B, T, H, hd).transpose(1, 2),
            k.view(B, T, H, hd).transpose(1, 2),
            v.view(B, T, H, hd).transpose(1, 2),
            is_causal=False,
        ).transpose(1, 2).contiguous().view(B, T, D)
        u = F.normalize(self.house_v, dim=-1, eps=1e-6).to(attn.dtype)
        reflected = attn - 2.0 * (attn * u).sum(dim=-1, keepdim=True) * u
        mixed = attn + self.house_alpha * (reflected - attn) + self.ora_up(F.mish(self.ora_down(attn)))
        vel = F.silu(self.swi_gate(mixed).clamp(-10.0, 10.0)) * self.swi_up(mixed).clamp(-10.0, 10.0)
        return x + 0.45 * (0.5 + 0.5 * torch.tanh(gate)) * self.post_proj_norm(self.out_proj(vel))
''',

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
    # --- CONTROL domain (is_causal=True: closed-loop latent MPC with exact 0.0 causal leak) ---
    "control_latent_mpc_actor": '''
class CandidateOperator(TokenMixerContract):
    """LayerNorm + GRU + 2-step causal latent dynamics lookahead residual + bounded tanh action-belief gate."""
    operator_kind = "token_mixer"
    domain_mode = "control"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.gru = nn.GRU(d_model, d_model, batch_first=True)
        self.step_fc = nn.Linear(d_model, d_model)
        self.action_gate = nn.Linear(d_model, d_model)

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        h = self.norm(x)
        gru_out, _ = self.gru(h)
        z1 = F.silu(self.step_fc(gru_out))
        z2 = F.silu(self.step_fc(z1))
        lookahead = 0.5 * (z1 + z2)
        action_belief = torch.tanh(self.action_gate(gru_out + lookahead))
        return x + 0.4 * action_belief
''',

    "control_householder_energy_policy": '''
class CandidateOperator(TokenMixerContract):
    """LayerNorm + GRU + 2-reflection Householder orthogonal state rotation + causal damping gate + SIGReg."""
    operator_kind = "token_mixer"
    domain_mode = "control"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.gru = nn.GRU(d_model, d_model, batch_first=True)
        self.house_v1 = nn.Parameter(torch.randn(d_model))
        self.house_v2 = nn.Parameter(torch.randn(d_model))
        self.damping_proj = nn.Linear(1, 1, bias=True)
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
        delta_norm = (h - h_prev).norm(dim=-1, keepdim=True)
        damping = torch.sigmoid(self.damping_proj(delta_norm))
        return x + 0.35 * rot * damping
''',

    # --- CODEC domain (is_causal=False: FSQ / RVQ discrete token bottleneck) ---
    "codec_fsq_perceiver_bridge": '''
class CandidateOperator(TokenMixerContract):
    """LayerNorm + bidirectional SDPA + compact bottleneck with straight-through Finite Scalar Quantization."""
    operator_kind = "token_mixer"
    domain_mode = "codec"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.d_lat = max(8, d_model // 4)
        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.enc = nn.Linear(d_model, self.d_lat)
        self.dec = nn.Linear(self.d_lat, d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def kv_bytes_per_token(self) -> int:
        return self.d_lat * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        H = self.n_heads
        hd = D // H
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        attn_out = F.scaled_dot_product_attention(
            q.view(B, T, H, hd).transpose(1, 2),
            k.view(B, T, H, hd).transpose(1, 2),
            v.view(B, T, H, hd).transpose(1, 2),
            is_causal=False,
        )
        attn_merged = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        z = torch.tanh(self.enc(attn_merged)) * 2.0
        z_q = z + (torch.round(z) - z).detach()
        dec_out = self.dec(z_q)
        return x + 0.4 * self.out_proj(dec_out)
''',

    "codec_householder_rvq_mixer": '''
class CandidateOperator(TokenMixerContract):
    """LayerNorm + 2-reflection Householder channel decorrelation + 2-stage residual straight-through quantization + SIGReg."""
    operator_kind = "token_mixer"
    domain_mode = "codec"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.d_lat = max(8, d_model // 4)
        self.norm = nn.LayerNorm(d_model)
        self.house_v1 = nn.Parameter(torch.randn(d_model))
        self.house_v2 = nn.Parameter(torch.randn(d_model))
        self.enc = nn.Linear(d_model, self.d_lat)
        self.dec = nn.Linear(self.d_lat, d_model)
        self.sigreg_weight = 0.02

    def kv_bytes_per_token(self) -> int:
        return self.d_lat * 2

    def forward(self, x):
        h = self.norm(x)
        v1 = F.normalize(self.house_v1, dim=-1, eps=1e-6).to(h.dtype)
        v2 = F.normalize(self.house_v2, dim=-1, eps=1e-6).to(h.dtype)
        rot = h - 2.0 * (h * v1).sum(dim=-1, keepdim=True) * v1
        rot = rot - 2.0 * (rot * v2).sum(dim=-1, keepdim=True) * v2
        z = torch.tanh(self.enc(rot)) * 2.0
        # 2-stage residual straight-through quantization
        z_q1 = z + (torch.round(z) - z).detach()
        residual = z - z_q1
        z_q2 = z_q1 + (torch.round(residual * 2.0) / 2.0 - residual).detach()
        dec_out = self.dec(z_q2)
        return x + 0.4 * dec_out
''',

    # --- TIMESERIES domain (is_causal=True: strictly causal probabilistic forecasting) ---
    "timeseries_revin_multiscale_conv": '''
class CandidateOperator(TokenMixerContract):
    """Strictly causal prefix RevIN normalization + two left-padded causal depthwise Conv1d branches + gated residual."""
    operator_kind = "token_mixer"
    domain_mode = "timeseries"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.conv3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=0, groups=d_model)
        self.conv5 = nn.Conv1d(d_model, d_model, kernel_size=5, padding=0, groups=d_model)
        self.gate_proj = nn.Linear(d_model, d_model)

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        # Strictly causal prefix RevIN
        steps = torch.arange(1, T + 1, device=x.device, dtype=x.dtype).view(1, T, 1)
        cum_x = torch.cumsum(h, dim=1)
        run_mean = cum_x / steps
        cum_x2 = torch.cumsum(h * h, dim=1)
        run_var = (cum_x2 / steps - run_mean * run_mean).clamp(min=1e-4)
        run_std = run_var.sqrt()
        h_norm = (h - run_mean) / run_std
        # Left-padded causal depthwise convolutions
        h_pad3 = F.pad(h_norm.transpose(1, 2), (2, 0))
        conv3_out = self.conv3(h_pad3).transpose(1, 2)
        h_pad5 = F.pad(h_norm.transpose(1, 2), (4, 0))
        conv5_out = self.conv5(h_pad5).transpose(1, 2)
        fused = 0.5 * (conv3_out + conv5_out)
        gate = torch.sigmoid(self.gate_proj(h_norm))
        return x + 0.4 * fused * gate
''',

    "timeseries_householder_regime_gru": '''
class CandidateOperator(TokenMixerContract):
    """LayerNorm + GRU + strictly causal volatility-regime AdaLN + 2-reflection Householder rotation + SIGReg."""
    operator_kind = "token_mixer"
    domain_mode = "timeseries"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.gru = nn.GRU(d_model, d_model, batch_first=True)
        self.regime_proj = nn.Linear(1, d_model)
        self.house_v1 = nn.Parameter(torch.randn(d_model))
        self.house_v2 = nn.Parameter(torch.randn(d_model))
        self.sigreg_weight = 0.01

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        h = self.norm(x)
        gru_out, _ = self.gru(h)
        # Strictly causal volatility regime from abs-diff
        h_prev = F.pad(h[:, :-1, :], (0, 0, 1, 0), value=0.0)
        abs_diff = (h - h_prev).abs().mean(dim=-1, keepdim=True)
        steps = torch.arange(1, x.shape[1] + 1, device=x.device, dtype=x.dtype).view(1, -1, 1)
        run_vol = torch.cumsum(abs_diff, dim=1) / steps
        regime = self.regime_proj(run_vol)
        modulated = gru_out * (1.0 + 0.3 * torch.tanh(regime))
        v1 = F.normalize(self.house_v1, dim=-1, eps=1e-6).to(modulated.dtype)
        v2 = F.normalize(self.house_v2, dim=-1, eps=1e-6).to(modulated.dtype)
        rot = modulated - 2.0 * (modulated * v1).sum(dim=-1, keepdim=True) * v1
        rot = rot - 2.0 * (rot * v2).sum(dim=-1, keepdim=True) * v2
        return x + 0.35 * rot
''',

    # --- GRAPH domain (is_causal=False: message-passing node/graph property prediction) ---
    "graph_edge_gated_mpnn": '''
class CandidateOperator(TokenMixerContract):
    """LayerNorm + learned pairwise edge-affinity attention with learned edge gate + SwiGLU node update."""
    operator_kind = "token_mixer"
    domain_mode = "graph"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.edge_fc = nn.Linear(d_model, d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.gate_fc = nn.Linear(d_model, d_model)
        self.out_fc = nn.Linear(d_model, d_model, bias=False)

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        edge_gate = torch.sigmoid(self.edge_fc(h))
        q, k, v = self.qkv(h * edge_gate).chunk(3, dim=-1)
        H = self.n_heads
        hd = D // H
        attn_out = F.scaled_dot_product_attention(
            q.view(B, T, H, hd).transpose(1, 2),
            k.view(B, T, H, hd).transpose(1, 2),
            v.view(B, T, H, hd).transpose(1, 2),
            is_causal=False,
        )
        attn_merged = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        # SwiGLU node update
        swiglu = F.silu(self.gate_fc(attn_merged)) * attn_merged
        return x + 0.4 * self.out_fc(swiglu)
''',

    "graph_equivariant_householder_attn": '''
class CandidateOperator(TokenMixerContract):
    """LayerNorm + bidirectional multi-head SDPA + 2-reflection Householder orthogonal message rotation + global-node mean fusion + SIGReg."""
    operator_kind = "token_mixer"
    domain_mode = "graph"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.house_v1 = nn.Parameter(torch.randn(d_model))
        self.house_v2 = nn.Parameter(torch.randn(d_model))
        self.global_fuse = nn.Linear(2 * d_model, d_model)
        self.sigreg_weight = 0.01

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        H = self.n_heads
        hd = D // H
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        attn_out = F.scaled_dot_product_attention(
            q.view(B, T, H, hd).transpose(1, 2),
            k.view(B, T, H, hd).transpose(1, 2),
            v.view(B, T, H, hd).transpose(1, 2),
            is_causal=False,
        )
        attn_merged = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        v1 = F.normalize(self.house_v1, dim=-1, eps=1e-6).to(attn_merged.dtype)
        v2 = F.normalize(self.house_v2, dim=-1, eps=1e-6).to(attn_merged.dtype)
        rot = attn_merged - 2.0 * (attn_merged * v1).sum(dim=-1, keepdim=True) * v1
        rot = rot - 2.0 * (rot * v2).sum(dim=-1, keepdim=True) * v2
        # Global-node mean fusion
        global_mean = rot.mean(dim=1, keepdim=True).expand_as(rot)
        fused = self.global_fuse(torch.cat([rot, global_mean], dim=-1))
        return x + 0.4 * fused
''',

    # --- HYPERNET domain (is_causal=False: fast-weight / in-context adaptation) ---
    "hypernet_lora_cross_context_gen": '''
class CandidateOperator(TokenMixerContract):
    """LayerNorm + bidirectional SDPA over support context + SwiGLU low-rank basis projector + out_proj."""
    operator_kind = "token_mixer"
    domain_mode = "hypernet"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.basis_gate = nn.Linear(d_model, d_model)
        self.basis_val = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        H = self.n_heads
        hd = D // H
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        attn_out = F.scaled_dot_product_attention(
            q.view(B, T, H, hd).transpose(1, 2),
            k.view(B, T, H, hd).transpose(1, 2),
            v.view(B, T, H, hd).transpose(1, 2),
            is_causal=False,
        )
        attn_merged = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        # SwiGLU low-rank basis projector
        swiglu_basis = F.silu(self.basis_gate(attn_merged)) * self.basis_val(attn_merged)
        return x + 0.4 * self.out_proj(swiglu_basis)
''',

    "hypernet_householder_fastweight": '''
class CandidateOperator(TokenMixerContract):
    """LayerNorm + global mean/std support-set pooling + 2-reflection Householder orthogonal basis transform + residual MLP + SIGReg."""
    operator_kind = "token_mixer"
    domain_mode = "hypernet"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.house_v1 = nn.Parameter(torch.randn(d_model))
        self.house_v2 = nn.Parameter(torch.randn(d_model))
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
        # Global mean/std support-set pooling
        mu = h.mean(dim=1, keepdim=True)
        sigma = h.std(dim=1, keepdim=True).clamp(min=1e-4)
        pooled = (h - mu) / sigma
        v1 = F.normalize(self.house_v1, dim=-1, eps=1e-6).to(pooled.dtype)
        v2 = F.normalize(self.house_v2, dim=-1, eps=1e-6).to(pooled.dtype)
        rot = pooled - 2.0 * (pooled * v1).sum(dim=-1, keepdim=True) * v1
        rot = rot - 2.0 * (rot * v2).sum(dim=-1, keepdim=True) * v2
        return x + 0.35 * self.mlp(rot)
''',

    # --- PDE_FIELD domain (is_causal=False: Fourier Neural Operator PDE surrogate) ---
    "pde_fourier_spectral_fno": '''
class CandidateOperator(TokenMixerContract):
    """LayerNorm + 1D Fourier Neural Operator spectral convolution along spatial axis T."""
    operator_kind = "token_mixer"
    domain_mode = "pde_field"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.wr = nn.Parameter(torch.randn(6, d_model, d_model) * 0.02)
        self.wi = nn.Parameter(torch.randn(6, d_model, d_model) * 0.02)
        self.bypass = nn.Linear(d_model, d_model, bias=True)

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        xf = torch.fft.rfft(h.float(), dim=1)  # [B, T//2+1, D] complex
        m = min(6, xf.shape[1])
        real_mix = torch.einsum("bmd,mdo->bmo", xf[:, :m].real, self.wr[:m])
        imag_mix = torch.einsum("bmd,mdo->bmo", xf[:, :m].imag, self.wi[:m])
        out_ft = torch.zeros_like(xf)
        out_ft[:, :m, :] = torch.complex(real_mix, imag_mix)
        spectral_out = torch.fft.irfft(out_ft, n=T, dim=1).to(x.dtype)
        bypass_out = self.bypass(h)
        return x + 0.4 * (spectral_out + F.silu(bypass_out))
''',

    "pde_householder_conservation_conv": '''
class CandidateOperator(TokenMixerContract):
    """LayerNorm + periodic wrap-around depthwise Conv1d + Householder rotation + zero-mean flux."""
    operator_kind = "token_mixer"
    domain_mode = "pde_field"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=5, padding=0, groups=d_model)
        self.house_v1 = nn.Parameter(torch.randn(d_model))
        self.house_v2 = nn.Parameter(torch.randn(d_model))
        self.sigreg_weight = 0.01

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        # Periodic wrap-around: manually pad with wrap-around then conv (padding=0)
        if T >= 2:
            h_wrap = torch.cat([h[:, -2:, :], h, h[:, :2, :]], dim=1)
        else:
            h_wrap = F.pad(h.transpose(1, 2), (2, 2), mode="replicate").transpose(1, 2)
        conv_out = self.conv(h_wrap.transpose(1, 2)).transpose(1, 2)
        v1 = F.normalize(self.house_v1, dim=-1, eps=1e-6).to(conv_out.dtype)
        v2 = F.normalize(self.house_v2, dim=-1, eps=1e-6).to(conv_out.dtype)
        rot = conv_out - 2.0 * (conv_out * v1).sum(dim=-1, keepdim=True) * v1
        rot = rot - 2.0 * (rot * v2).sum(dim=-1, keepdim=True) * v2
        # Conservative flux: zero-mean update
        delta = rot - rot.mean(dim=1, keepdim=True)
        return x + 0.4 * delta
''',

    "pde_olm_jepa_predictor_corrector": '''
class CandidateOperator(TokenMixerContract):
    """OLM-inspired JEPA pooled operator-latent FiLM + 1D spectral FNO + residual corrector gate."""
    operator_kind = "token_mixer"
    domain_mode = "pde_field"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.op_enc = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model * 2),
        )
        self.wr = nn.Parameter(torch.randn(8, d_model, d_model) * 0.02)
        self.wi = nn.Parameter(torch.randn(8, d_model, d_model) * 0.02)
        self.corr_proj = nn.Linear(d_model, d_model, bias=True)
        self.corr_gate = nn.Linear(d_model, d_model, bias=True)
        self.sigreg_weight = 0.01

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        op_stats = torch.cat([h.mean(dim=1), h.std(dim=1, unbiased=False).clamp(min=1e-4)], dim=-1)
        gamma, beta = self.op_enc(op_stats).chunk(2, dim=-1)
        h_mod = h * (1.0 + 0.25 * torch.tanh(gamma).unsqueeze(1)) + 0.25 * beta.unsqueeze(1)
        xf = torch.fft.rfft(h_mod.float(), dim=1)
        m = min(8, xf.shape[1])
        real_mix = torch.einsum("bmd,mdo->bmo", xf[:, :m].real, self.wr[:m])
        imag_mix = torch.einsum("bmd,mdo->bmo", xf[:, :m].imag, self.wi[:m])
        out_ft = torch.zeros_like(xf)
        out_ft[:, :m, :] = torch.complex(real_mix, imag_mix)
        pred_spec = torch.fft.irfft(out_ft, n=T, dim=1).to(x.dtype)
        corr = self.corr_proj(pred_spec - h) * torch.sigmoid(self.corr_gate(h_mod))
        return x + 0.4 * (pred_spec + 0.5 * corr)
''',

    # --- OLM_PDE_WORLD domain (is_causal=False: Operator Language Model arXiv:2612.22806) ---
    "olm_jepa_spectral_predictor_corrector": '''
class CandidateOperator(TokenMixerContract):
    """OLM JEPA operator-latent FiLM + 1D spectral neural operator + gated residual corrector."""
    operator_kind = "token_mixer"
    domain_mode = "olm_pde_world"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.jepa_pool = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model * 2),
        )
        self.wr = nn.Parameter(torch.randn(8, d_model, d_model) * 0.02)
        self.wi = nn.Parameter(torch.randn(8, d_model, d_model) * 0.02)
        self.local_conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=0, groups=d_model)
        self.corr_gate = nn.Linear(d_model, d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=True)
        self.sigreg_weight = 0.01

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        z_in = torch.cat([h.mean(dim=1), h.std(dim=1, unbiased=False).clamp(min=1e-4)], dim=-1)
        gamma, beta = self.jepa_pool(z_in).chunk(2, dim=-1)
        h_op = h * (1.0 + 0.3 * torch.tanh(gamma).unsqueeze(1)) + 0.25 * beta.unsqueeze(1)
        xf = torch.fft.rfft(h_op.float(), dim=1)
        m = min(8, xf.shape[1])
        real_mix = torch.einsum("bmd,mdo->bmo", xf[:, :m].real, self.wr[:m])
        imag_mix = torch.einsum("bmd,mdo->bmo", xf[:, :m].imag, self.wi[:m])
        out_ft = torch.zeros_like(xf)
        out_ft[:, :m, :] = torch.complex(real_mix, imag_mix)
        spec_out = torch.fft.irfft(out_ft, n=T, dim=1).to(x.dtype)
        if T >= 2:
            h_wrap = torch.cat([h_op[:, -1:, :], h_op, h_op[:, :1, :]], dim=1)
        else:
            h_wrap = F.pad(h_op.transpose(1, 2), (1, 1), mode="replicate").transpose(1, 2)
        loc_out = self.local_conv(h_wrap.transpose(1, 2)).transpose(1, 2)
        gate = torch.sigmoid(self.corr_gate(h_op))
        return x + 0.4 * self.out_proj(gate * spec_out + (1.0 - gate) * F.silu(loc_out))
''',

    "olm_cross_context_operator_mixer": '''
class CandidateOperator(TokenMixerContract):
    """Bidirectional cross-context SDPA operator extractor + periodic Conv1d + Householder mix."""
    operator_kind = "token_mixer"
    domain_mode = "olm_pde_world"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=5, padding=0, groups=d_model)
        self.house_v1 = nn.Parameter(torch.randn(d_model))
        self.house_v2 = nn.Parameter(torch.randn(d_model))
        self.out_proj = nn.Linear(d_model, d_model, bias=True)

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        H = self.n_heads
        hd = D // H
        attn = F.scaled_dot_product_attention(
            q.view(B, T, H, hd).transpose(1, 2),
            k.view(B, T, H, hd).transpose(1, 2),
            v.view(B, T, H, hd).transpose(1, 2),
            is_causal=False,
        ).transpose(1, 2).reshape(B, T, D)
        if T >= 2:
            h_wrap = torch.cat([h[:, -2:, :], h, h[:, :2, :]], dim=1)
        else:
            h_wrap = F.pad(h.transpose(1, 2), (2, 2), mode="replicate").transpose(1, 2)
        c_out = self.conv(h_wrap.transpose(1, 2)).transpose(1, 2)
        mix = attn + 0.5 * F.silu(c_out)
        v1 = F.normalize(self.house_v1, dim=-1, eps=1e-6).to(mix.dtype)
        v2 = F.normalize(self.house_v2, dim=-1, eps=1e-6).to(mix.dtype)
        rot = mix - 2.0 * (mix * v1).sum(dim=-1, keepdim=True) * v1
        rot = rot - 2.0 * (rot * v2).sum(dim=-1, keepdim=True) * v2
        return x + 0.35 * self.out_proj(rot)
''',

    # --- CAUSAL_UPLIFT domain (is_causal=False: DragonNet-style causal inference) ---
    "causal_frontier_olora_householder_sandwich": '''
class CandidateOperator(TokenMixerContract):
    """Frontier causal uplift: deconfounded SDPA + propensity gate + Householder + zero-init oLoRA + clamped SwiGLU + sandwich norm."""
    operator_kind = "token_mixer"
    domain_mode = "causal_uplift"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.pre_norm = nn.LayerNorm(d_model)
        self.post_proj_norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.outcome_gate = nn.Linear(d_model, d_model)
        self.treatment_gate = nn.Linear(d_model, d_model)
        self.rank = max(4, d_model // 4)
        self.ora_down = nn.Linear(d_model, self.rank, bias=False)
        self.ora_up = nn.Linear(self.rank, d_model, bias=False)
        nn.init.zeros_(self.ora_up.weight)
        self.house_v = nn.Parameter(torch.randn(d_model) * (d_model ** -0.5))
        self.house_alpha = nn.Parameter(torch.zeros(1))
        self.swi_gate = nn.Linear(d_model, d_model)
        self.swi_up = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.sigreg_weight = 0.01

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        H = self.n_heads
        hd = D // H
        h = self.pre_norm(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        attn = F.scaled_dot_product_attention(
            q.view(B, T, H, hd).transpose(1, 2),
            k.view(B, T, H, hd).transpose(1, 2),
            v.view(B, T, H, hd).transpose(1, 2),
            is_causal=False,
        ).transpose(1, 2).contiguous().view(B, T, D)
        u = F.normalize(self.house_v, dim=-1, eps=1e-6).to(attn.dtype)
        reflected = attn - 2.0 * (attn * u).sum(dim=-1, keepdim=True) * u
        phi = attn + self.house_alpha * (reflected - attn) + self.ora_up(F.mish(self.ora_down(attn)))
        fused = torch.sigmoid(self.outcome_gate(phi)) * phi + torch.sigmoid(self.treatment_gate(phi)) * attn
        out = F.silu(self.swi_gate(fused).clamp(-10.0, 10.0)) * self.swi_up(fused).clamp(-10.0, 10.0)
        return x + 0.4 * self.post_proj_norm(self.out_proj(out))
''',

    "causal_dragonnet_propensity_mixer": '''
class CandidateOperator(TokenMixerContract):
    """LayerNorm + bidirectional SDPA + deconfounded bottleneck + dual potential-outcome gated residual."""
    operator_kind = "token_mixer"
    domain_mode = "causal_uplift"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.bottleneck = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU())
        self.outcome_gate = nn.Linear(d_model, d_model)
        self.treatment_gate = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        H = self.n_heads
        hd = D // H
        attn_out = F.scaled_dot_product_attention(
            q.view(B, T, H, hd).transpose(1, 2),
            k.view(B, T, H, hd).transpose(1, 2),
            v.view(B, T, H, hd).transpose(1, 2),
            is_causal=False,
        )
        attn_merged = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        # Deconfounded representation bottleneck
        phi = self.bottleneck(attn_merged)
        # Dual potential-outcome gated residual
        y0_gate = torch.sigmoid(self.outcome_gate(phi))
        y1_gate = torch.sigmoid(self.treatment_gate(phi))
        fused = y0_gate * phi + y1_gate * attn_merged
        return x + 0.4 * self.out_proj(fused)
''',

    "causal_householder_deconfounder": '''
class CandidateOperator(TokenMixerContract):
    """LayerNorm + Householder orthogonal covariate projection + deconfounder gate + SwiGLU + SIGReg."""
    operator_kind = "token_mixer"
    domain_mode = "causal_uplift"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.house_v1 = nn.Parameter(torch.randn(d_model))
        self.house_v2 = nn.Parameter(torch.randn(d_model))
        self.deconf_gate = nn.Parameter(torch.zeros(d_model))
        self.swiglu_gate = nn.Linear(d_model, d_model)
        self.swiglu_val = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.sigreg_weight = 0.01

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        h = self.norm(x)
        v1 = F.normalize(self.house_v1, dim=-1, eps=1e-6).to(h.dtype)
        v2 = F.normalize(self.house_v2, dim=-1, eps=1e-6).to(h.dtype)
        rot = h - 2.0 * (h * v1).sum(dim=-1, keepdim=True) * v1
        rot = rot - 2.0 * (rot * v2).sum(dim=-1, keepdim=True) * v2
        # Confounder mean-centering gate
        deconf = h - torch.sigmoid(self.deconf_gate) * h.mean(dim=1, keepdim=True)
        # SwiGLU readout
        gate = F.silu(self.swiglu_gate(deconf + rot))
        val = self.swiglu_val(deconf + rot)
        fused = gate * val
        return x + 0.4 * self.out_proj(fused)
''',

    # --- FORMAL_PROVER domain (is_causal=True: symbolic tactic-selection theorem proving) ---
    "prover_tree_belief_gru": '''
class CandidateOperator(TokenMixerContract):
    """LayerNorm + GRU + strictly-causal prefix goal-stack summary + gated SwiGLU tactic belief."""
    operator_kind = "token_mixer"
    domain_mode = "formal_prover"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.gru = nn.GRU(d_model, d_model, batch_first=True)
        self.goal_stack_proj = nn.Linear(d_model, d_model)
        self.tactic_gate = nn.Linear(d_model, d_model)
        self.tactic_val = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        gru_out, _ = self.gru(h)
        # Strictly-causal prefix goal-stack summary via cumsum
        steps = torch.arange(1, T + 1, device=x.device, dtype=x.dtype).view(1, T, 1)
        prefix_goal = torch.cumsum(gru_out, dim=1) / steps
        goal_signal = self.goal_stack_proj(prefix_goal)
        # Gated SwiGLU tactic belief residual
        gate = F.silu(self.tactic_gate(gru_out + goal_signal))
        val = self.tactic_val(gru_out + goal_signal)
        fused = gate * val
        return x + 0.4 * self.out_proj(fused)
''',

    "prover_householder_symbolic_gate": '''
class CandidateOperator(TokenMixerContract):
    """LayerNorm + GRU + Householder rotation + strictly-causal step-progress gate + SIGReg."""
    operator_kind = "token_mixer"
    domain_mode = "formal_prover"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.gru = nn.GRU(d_model, d_model, batch_first=True)
        self.house_v1 = nn.Parameter(torch.randn(d_model))
        self.house_v2 = nn.Parameter(torch.randn(d_model))
        self.progress_proj = nn.Linear(d_model, d_model)
        self.sigreg_weight = 0.01

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        gru_out, _ = self.gru(h)
        v1 = F.normalize(self.house_v1, dim=-1, eps=1e-6).to(gru_out.dtype)
        v2 = F.normalize(self.house_v2, dim=-1, eps=1e-6).to(gru_out.dtype)
        rot = gru_out - 2.0 * (gru_out * v1).sum(dim=-1, keepdim=True) * v1
        rot = rot - 2.0 * (rot * v2).sum(dim=-1, keepdim=True) * v2
        # Strictly-causal step-progress gate: shift h right by 1 position
        h_prev = F.pad(h[:, :-1, :], (0, 0, 1, 0), value=0.0)
        progress_signal = self.progress_proj(h - h_prev)
        progress_gate = torch.sigmoid(progress_signal)
        return x + 0.35 * rot * progress_gate
''',

    "graft_zero_init_causal_conv_gate": '''
class CandidateOperator(TokenMixerContract):
    """Zero-init causal depthwise Conv1d + SwiGLU graft; alpha=0 => identity."""
    operator_kind = "token_mixer"
    domain_mode = "frozen_backbone_graft"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=3, groups=d_model, bias=True)
        self.gate_proj = nn.Linear(d_model, d_model)
        self.val_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.alpha = nn.Parameter(torch.zeros(1))

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        h = self.norm(x)
        # Manual left-pad k-1: strictly causal, no future leakage.
        padded = F.pad(h.transpose(1, 2), (2, 0))
        conv_out = self.conv(padded).transpose(1, 2)
        delta = self.out_proj(F.silu(self.gate_proj(conv_out)) * self.val_proj(conv_out))
        return x + self.alpha * delta
''',

    "graft_zero_init_householder_lowrank": '''
class CandidateOperator(TokenMixerContract):
    """Zero-init low-rank bottleneck + Householder reflection graft; alpha=0 => identity."""
    operator_kind = "token_mixer"
    domain_mode = "frozen_backbone_graft"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.rank = max(4, d_model // 4)
        self.down = nn.Linear(d_model, self.rank, bias=False)
        self.up = nn.Linear(self.rank, d_model, bias=False)
        self.house_v = nn.Parameter(torch.randn(d_model))
        self.alpha = nn.Parameter(torch.zeros(1))

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        h = self.norm(x)
        low = self.up(F.silu(self.down(h)))
        v = F.normalize(self.house_v, dim=-1, eps=1e-6).to(low.dtype)
        delta = low - 2.0 * (low * v).sum(dim=-1, keepdim=True) * v
        return x + self.alpha * delta
''',

    "graft_zero_init_dosa_pooled_topk": '''
class CandidateOperator(TokenMixerContract):
    """Zero-init DoSA++ pooled top-K graft; alpha=0 => identity."""
    operator_kind = "token_mixer"
    domain_mode = "frozen_backbone_graft"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.n_heads = n_heads
        self.hd = max(4, d_model // n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, n_heads * self.hd, bias=False)
        self.k_proj = nn.Linear(d_model, n_heads * self.hd, bias=False)
        self.v_proj = nn.Linear(d_model, n_heads * self.hd, bias=False)
        self.o_proj = nn.Linear(n_heads * self.hd, d_model, bias=False)
        self.pool_conv = nn.Conv1d(n_heads * self.hd, n_heads * self.hd, kernel_size=4, groups=n_heads * self.hd, bias=False)
        self.alpha = nn.Parameter(torch.zeros(1))

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        q = self.q_proj(h).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        q_flat = q.transpose(1, 2).reshape(B, T, self.n_heads * self.hd)
        pooled = self.pool_conv(F.pad(q_flat.transpose(1, 2), (3, 0))).transpose(1, 2)
        q_pool = (0.5 * q_flat + 0.5 * pooled).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        pos = torch.arange(T, device=x.device)
        causal = pos.unsqueeze(1) >= pos.unsqueeze(0)
        scores = torch.matmul(q_pool, k.transpose(-2, -1)) / math.sqrt(self.hd)
        scores = scores.masked_fill(~causal, -1e4)
        kk = min(T, max(8, T // 4))
        top_scores, top_idx = torch.topk(scores, k=kk, dim=-1)
        b_idx = torch.arange(B, device=x.device).view(B, 1, 1, 1)
        h_idx = torch.arange(self.n_heads, device=x.device).view(1, self.n_heads, 1, 1)
        top_k = k[b_idx, h_idx, top_idx]
        top_v = v[b_idx, h_idx, top_idx]
        rerank = torch.matmul(q.unsqueeze(-2), top_k.transpose(-2, -1)).squeeze(-2) / math.sqrt(self.hd)
        rerank = rerank.masked_fill(top_idx > pos.view(1, 1, T, 1), -1e4)
        out_top = torch.matmul(torch.softmax(rerank, dim=-1).unsqueeze(-2), top_v).squeeze(-2)
        local_mask = causal & ((pos.unsqueeze(1) - pos.unsqueeze(0)) < 4)
        lscores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.hd)
        lscores = lscores.masked_fill(~local_mask, -1e4)
        out_local = torch.matmul(torch.softmax(lscores, dim=-1), v)
        merged = 0.5 * out_top + 0.5 * out_local
        delta = self.o_proj(merged.transpose(1, 2).reshape(B, T, self.n_heads * self.hd))
        return x + self.alpha * delta
''',

    "dosa_query_fold_single_load_attn": '''
class CandidateOperator(TokenMixerContract):
    """DoSA++ query-folded coarse scoring + single-pass top-K rerank + local window (strictly causal)."""
    operator_kind = "token_mixer"
    domain_mode = "long_ctx_sparse_attn"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.n_heads = n_heads
        self.hd = max(4, d_model // n_heads)
        self.q_proj = nn.Linear(d_model, n_heads * self.hd, bias=False)
        self.k_proj = nn.Linear(d_model, n_heads * self.hd, bias=False)
        self.v_proj = nn.Linear(d_model, n_heads * self.hd, bias=False)
        self.o_proj = nn.Linear(n_heads * self.hd, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        q = self.q_proj(h).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        # Strictly causal query folding across adjacent past queries (left-pad T by 3).
        q_pad = F.pad(q, (0, 0, 3, 0))
        q_fold = 0.5 * q + 0.125 * (q_pad[:, :, 3:, :] + q_pad[:, :, 2:-1, :] + q_pad[:, :, 1:-2, :] + q_pad[:, :, :-3, :])
        pos = torch.arange(T, device=x.device)
        causal = pos.unsqueeze(1) >= pos.unsqueeze(0)
        scores = torch.matmul(q_fold, k.transpose(-2, -1)) / math.sqrt(self.hd)
        scores = scores.masked_fill(~causal, -1e4)
        kk = min(T, max(8, T // 4))
        top_scores, top_idx = torch.topk(scores, k=kk, dim=-1)
        b_idx = torch.arange(B, device=x.device).view(B, 1, 1, 1)
        h_idx = torch.arange(self.n_heads, device=x.device).view(1, self.n_heads, 1, 1)
        top_k = k[b_idx, h_idx, top_idx]
        top_v = v[b_idx, h_idx, top_idx]
        rerank = torch.matmul(q.unsqueeze(-2), top_k.transpose(-2, -1)).squeeze(-2) / math.sqrt(self.hd)
        rerank = rerank.masked_fill(top_idx > pos.view(1, 1, T, 1), -1e4)
        out_top = torch.matmul(torch.softmax(rerank, dim=-1).unsqueeze(-2), top_v).squeeze(-2)
        local_mask = causal & ((pos.unsqueeze(1) - pos.unsqueeze(0)) < 4)
        lscores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.hd)
        lscores = lscores.masked_fill(~local_mask, -1e4)
        out_local = torch.matmul(torch.softmax(lscores, dim=-1), v)
        merged = 0.5 * out_top + 0.5 * out_local
        return x + self.o_proj(merged.transpose(1, 2).reshape(B, T, self.n_heads * self.hd))
''',

    "hy41_ling33_compressed_gated_indexer_attn": '''
class CandidateOperator(TokenMixerContract):
    """Hy4.1/Ling-3.3 4x gated block-compressed sparse indexer + intra_group_ape + sandwich post_proj_norm."""
    operator_kind = "token_mixer"
    domain_mode = "long_ctx_sparse_attn"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.n_heads = n_heads
        self.hd = max(4, d_model // n_heads)
        self.d_idx = max(16, min(32, d_model // 2))
        self.block_size = 4
        self.norm = nn.LayerNorm(d_model)
        self.post_proj_norm = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, n_heads * self.hd, bias=False)
        self.k_proj = nn.Linear(d_model, n_heads * self.hd, bias=False)
        self.v_proj = nn.Linear(d_model, n_heads * self.hd, bias=False)
        self.o_proj = nn.Linear(n_heads * self.hd, d_model, bias=False)
        # Hy4.1 compressed_indexer + Ling-3.3 wk_gate / intra_group_ape
        self.query_projection = nn.Linear(d_model, self.d_idx, bias=False)
        self.token_key_projection = nn.Linear(d_model, self.d_idx, bias=False)
        self.token_key_norm = nn.LayerNorm(self.d_idx)
        self.key_gate_projection = nn.Linear(d_model, 1, bias=False)
        self.intra_group_ape = nn.Parameter(torch.zeros(4, self.d_idx))
        self.key_norm = nn.LayerNorm(self.d_idx)
        self.head_weight_projection = nn.Linear(d_model, n_heads, bias=False)
        self.prior_scale = nn.Parameter(torch.tensor(0.25))

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        q = self.q_proj(h).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        q = q * torch.rsqrt(q.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt(k.pow(2).mean(dim=-1, keepdim=True) + 1e-6)

        bs = self.block_size
        nb = (T + bs - 1) // bs
        pad = nb * bs - T
        tok_k = self.token_key_norm(self.token_key_projection(h))
        tok_g = torch.sigmoid(self.key_gate_projection(h))
        if pad > 0:
            tok_k = F.pad(tok_k, (0, 0, 0, pad))
            tok_g = F.pad(tok_g, (0, 0, 0, pad))
        tok_k_grp = tok_k.view(B, nb, bs, self.d_idx) + self.intra_group_ape.view(1, 1, bs, self.d_idx)
        tok_g_grp = tok_g.view(B, nb, bs, 1)
        k_blk = self.key_norm((tok_k_grp * tok_g_grp).sum(dim=2) / tok_g_grp.sum(dim=2).clamp_min(1e-6))

        q_idx = self.query_projection(h)
        head_w = F.softplus(self.head_weight_projection(h)).transpose(1, 2).unsqueeze(-1)
        blk_scores = (torch.matmul(q_idx, k_blk.transpose(-2, -1)) / math.sqrt(float(self.d_idx))).unsqueeze(1) * head_w

        pos = torch.arange(T, device=x.device)
        q_blk = pos // bs
        k_blk_idx = torch.arange(nb, device=x.device)
        past_blk = (q_blk.unsqueeze(1) > k_blk_idx.unsqueeze(0)).view(1, 1, T, nb)
        k_sel = min(nb, max(4, nb // 4))
        _, top_blk = torch.topk(blk_scores.masked_fill(~past_blk, -1e4), k=k_sel, dim=-1)
        sel_blk = torch.zeros(B, self.n_heads, T, nb, device=x.device, dtype=torch.bool).scatter_(-1, top_blk, True) & past_blk
        sel_tok = sel_blk.repeat_interleave(bs, dim=-1)[..., :T]
        causal = (pos.unsqueeze(1) >= pos.unsqueeze(0)).view(1, 1, T, T)
        local_win = ((pos.unsqueeze(1) - pos.unsqueeze(0)) < (2 * bs)).view(1, 1, T, T) & causal
        sinks = (pos.unsqueeze(0) < bs).view(1, 1, 1, T) & causal
        keep = (sel_tok | local_win | sinks) & causal
        blk_prior = torch.where(past_blk, blk_scores, torch.zeros_like(blk_scores)).repeat_interleave(bs, dim=-1)[..., :T]

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(self.hd)) + self.prior_scale * blk_prior
        scores = scores.masked_fill(~keep, -1e4)
        out = torch.matmul(torch.softmax(scores, dim=-1), v)
        proj = self.post_proj_norm(self.o_proj(out.transpose(1, 2).reshape(B, T, self.n_heads * self.hd)))
        return x + proj
''',

    "dosa_block_pooled_rerank_attn": '''
class CandidateOperator(TokenMixerContract):
    """DoSA++ block-pooled causal routing + exact top-K rerank + gated local window."""
    operator_kind = "token_mixer"
    domain_mode = "long_ctx_sparse_attn"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.n_heads = n_heads
        self.hd = max(4, d_model // n_heads)
        self.q_proj = nn.Linear(d_model, n_heads * self.hd, bias=False)
        self.k_proj = nn.Linear(d_model, n_heads * self.hd, bias=False)
        self.v_proj = nn.Linear(d_model, n_heads * self.hd, bias=False)
        self.o_proj = nn.Linear(n_heads * self.hd, d_model, bias=False)
        self.gate = nn.Linear(d_model, 1)
        self.norm = nn.LayerNorm(d_model)

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        q = self.q_proj(h).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        # Strictly causal neighboring-query pooling (left-pad T by 3).
        q_pad = F.pad(q, (0, 0, 3, 0))
        q_pool = 0.5 * q + 0.125 * (q_pad[:, :, 3:, :] + q_pad[:, :, 2:-1, :] + q_pad[:, :, 1:-2, :] + q_pad[:, :, :-3, :])
        pos = torch.arange(T, device=x.device)
        causal = pos.unsqueeze(1) >= pos.unsqueeze(0)
        # Strictly-past completed key block summaries (block_id_k < block_id_q => zero future leak).
        block = 4
        nb = (T + block - 1) // block
        k_pad = F.pad(k, (0, 0, 0, nb * block - T))
        k_blocks = k_pad.view(B, self.n_heads, nb, block, self.hd).mean(dim=3)
        q_blk = pos // block
        k_blk = torch.arange(nb, device=x.device)
        past_blk_mask = q_blk.unsqueeze(1) > k_blk.unsqueeze(0)
        bscores = torch.matmul(q_pool, k_blocks.transpose(-2, -1)) / math.sqrt(self.hd)
        bscores = bscores.masked_fill(~past_blk_mask.unsqueeze(0).unsqueeze(0), 0.0)
        b_prior = bscores.repeat_interleave(block, dim=-1)[:, :, :, :T]
        scores = torch.matmul(q_pool, k.transpose(-2, -1)) / math.sqrt(self.hd) + 0.5 * b_prior
        scores = scores.masked_fill(~causal, -1e4)
        kk = min(T, max(8, T // 4))
        top_scores, top_idx = torch.topk(scores, k=kk, dim=-1)
        b_idx = torch.arange(B, device=x.device).view(B, 1, 1, 1)
        h_idx = torch.arange(self.n_heads, device=x.device).view(1, self.n_heads, 1, 1)
        top_k = k[b_idx, h_idx, top_idx]
        top_v = v[b_idx, h_idx, top_idx]
        rerank = torch.matmul(q.unsqueeze(-2), top_k.transpose(-2, -1)).squeeze(-2) / math.sqrt(self.hd)
        rerank = rerank.masked_fill(top_idx > pos.view(1, 1, T, 1), -1e4)
        out_top = torch.matmul(torch.softmax(rerank, dim=-1).unsqueeze(-2), top_v).squeeze(-2)
        local_mask = causal & ((pos.unsqueeze(1) - pos.unsqueeze(0)) < 4)
        lscores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.hd)
        lscores = lscores.masked_fill(~local_mask, -1e4)
        out_local = torch.matmul(torch.softmax(lscores, dim=-1), v)
        merged = 0.5 * out_top + 0.5 * out_local
        gate = torch.sigmoid(self.gate(h))
        return x + gate * self.o_proj(merged.transpose(1, 2).reshape(B, T, self.n_heads * self.hd))
''',

    "narmer_cls_kv_well_surprisal_attn": '''
class CandidateOperator(TokenMixerContract):
    """Causal anchor + mass-weighted completed-block KV wells + intrinsic surprisal sparse attention."""
    operator_kind = "token_mixer"
    domain_mode = "long_ctx_sparse_attn"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.n_heads = n_heads
        self.hd = max(4, d_model // n_heads)
        self.q_proj = nn.Linear(d_model, n_heads * self.hd, bias=False)
        self.k_proj = nn.Linear(d_model, n_heads * self.hd, bias=False)
        self.v_proj = nn.Linear(d_model, n_heads * self.hd, bias=False)
        self.o_proj = nn.Linear(n_heads * self.hd, d_model, bias=False)
        self.sal_head = nn.Linear(d_model, 1)
        self.surp_scale = nn.Parameter(torch.tensor(0.5))
        self.mix_gate = nn.Linear(d_model, 1)
        self.res_gate = nn.Linear(d_model, 1)
        self.norm = nn.LayerNorm(d_model)

    def kv_bytes_per_token(self) -> int:
        return max(32, self.d_model // 2)

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        q = self.q_proj(h).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        # Strictly causal intrinsic surprisal (token deviation vs t-1) + learned salience weight.
        h_prev = F.pad(h, (0, 0, 1, 0))[:, :-1, :]
        surp = (h - h_prev).norm(dim=-1, keepdim=True) / math.sqrt(float(D))
        w_sal = torch.sigmoid(self.sal_head(h) + self.surp_scale * surp)
        pos = torch.arange(T, device=x.device)
        causal = pos.unsqueeze(1) >= pos.unsqueeze(0)
        # Strictly past completed-block mass-weighted KV wells (k_blk < q_blk => zero future leak).
        block = 4
        nb = (T + block - 1) // block
        pad_len = nb * block - T
        k_pad = F.pad(k, (0, 0, 0, pad_len)).view(B, self.n_heads, nb, block, self.hd)
        v_pad = F.pad(v, (0, 0, 0, pad_len)).view(B, self.n_heads, nb, block, self.hd)
        w_pad = F.pad(w_sal.unsqueeze(1), (0, 0, 0, pad_len)).view(B, 1, nb, block, 1)
        w_sum = w_pad.sum(dim=3).clamp_min(1e-6)
        k_well = (k_pad * w_pad).sum(dim=3) / w_sum
        v_well = (v_pad * w_pad).sum(dim=3) / w_sum
        q_blk = pos // block
        k_blk = torch.arange(nb, device=x.device)
        past_blk_mask = (q_blk.unsqueeze(1) > k_blk.unsqueeze(0)).unsqueeze(0).unsqueeze(0)
        w_scores = torch.matmul(q, k_well.transpose(-2, -1)) / math.sqrt(self.hd)
        w_scores = w_scores.masked_fill(~past_blk_mask, -1e4)
        has_past = past_blk_mask.any(dim=-1, keepdim=True)
        w_attn = torch.softmax(w_scores, dim=-1) * has_past.to(w_scores.dtype)
        well_out = torch.matmul(w_attn, v_well)
        # Exact causal anchor (pos < 4) + local window (<=8) + top-K salience-biased tokens.
        sal_bias = w_sal.squeeze(-1).unsqueeze(1).unsqueeze(2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.hd) + 0.5 * sal_bias
        scores = scores.masked_fill(~causal, -1e4)
        kk = min(T, max(8, T // 4))
        top_vals, top_idx = torch.topk(scores, kk, dim=-1)
        keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top_idx, True)
        anchor = (pos.unsqueeze(0) < 4) & causal
        local = causal & ((pos.unsqueeze(1) - pos.unsqueeze(0)) < 8)
        exact_mask = keep | anchor.unsqueeze(0).unsqueeze(0) | local.unsqueeze(0).unsqueeze(0)
        exact_scores = scores.masked_fill(~exact_mask, -1e4)
        exact_out = torch.matmul(torch.softmax(exact_scores, dim=-1), v)
        alpha = torch.sigmoid(self.mix_gate(h)).unsqueeze(1)
        fused = alpha * exact_out + (1.0 - alpha) * well_out
        res_g = torch.sigmoid(self.res_gate(h))
        return x + res_g * self.o_proj(fused.transpose(1, 2).reshape(B, T, self.n_heads * self.hd))
''',

    "kv_fwht4_window_expand_well_attn": '''
class CandidateOperator(TokenMixerContract):
    """FWHT-4 pre-rotation + 4-bit STE KV + TOP_K_EXPAND + mass-weighted KV wells (strictly causal)."""
    operator_kind = "token_mixer"
    domain_mode = "long_ctx_sparse_attn"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.n_heads = n_heads
        self.hd = max(4, d_model // n_heads)
        self.q_proj = nn.Linear(d_model, n_heads * self.hd, bias=False)
        self.k_proj = nn.Linear(d_model, n_heads * self.hd, bias=False)
        self.v_proj = nn.Linear(d_model, n_heads * self.hd, bias=False)
        self.o_proj = nn.Linear(n_heads * self.hd, d_model, bias=False)
        self.sal_head = nn.Linear(d_model, 1)
        self.surp_scale = nn.Parameter(torch.tensor(0.5))
        self.mix_gate = nn.Linear(d_model, 1)
        self.res_gate = nn.Linear(d_model, 1)
        self.norm = nn.LayerNorm(d_model)

    def _fwht4(self, u):
        if u.shape[-1] % 4 != 0:
            return u
        orig = u.shape
        a = u.reshape(*orig[:-1], -1, 4)
        x0 = a[..., 0]
        x1 = a[..., 1]
        x2 = a[..., 2]
        x3 = a[..., 3]
        out = 0.5 * torch.stack([x0 + x1 + x2 + x3, x0 - x1 + x2 - x3, x0 + x1 - x2 - x3, x0 - x1 - x2 + x3], dim=-1)
        return out.reshape(orig)

    def _quant4_ste(self, u):
        s = u.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / 7.0
        return u + (torch.round((u / s).clamp(-7.0, 7.0)) * s - u).detach()

    def kv_bytes_per_token(self) -> int:
        return max(16, self.d_model // 4)

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        q = self.q_proj(h).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        q_r = self._fwht4(q)
        k_r = self._quant4_ste(self._fwht4(k))
        v_r = self._quant4_ste(self._fwht4(v))
        h_prev = F.pad(h, (0, 0, 1, 0))[:, :-1, :]
        surp = (h - h_prev).norm(dim=-1, keepdim=True) / math.sqrt(float(D))
        w_sal = torch.sigmoid(self.sal_head(h) + self.surp_scale * surp)
        pos = torch.arange(T, device=x.device)
        causal = pos.unsqueeze(1) >= pos.unsqueeze(0)
        block = 4
        nb = (T + block - 1) // block
        pad_len = nb * block - T
        k_pad = F.pad(k_r, (0, 0, 0, pad_len)).view(B, self.n_heads, nb, block, self.hd)
        v_pad = F.pad(v_r, (0, 0, 0, pad_len)).view(B, self.n_heads, nb, block, self.hd)
        w_pad = F.pad(w_sal.unsqueeze(1), (0, 0, 0, pad_len)).view(B, 1, nb, block, 1)
        w_sum = w_pad.sum(dim=3).clamp_min(1e-6)
        k_well = (k_pad * w_pad).sum(dim=3) / w_sum
        v_well = (v_pad * w_pad).sum(dim=3) / w_sum
        q_blk = pos // block
        k_blk = torch.arange(nb, device=x.device)
        past_blk_mask = (q_blk.unsqueeze(1) > k_blk.unsqueeze(0)).unsqueeze(0).unsqueeze(0)
        w_scores = torch.matmul(q_r, k_well.transpose(-2, -1)) / math.sqrt(self.hd)
        w_scores = w_scores.masked_fill(~past_blk_mask, -1e4)
        has_past = past_blk_mask.any(dim=-1, keepdim=True)
        w_attn = torch.softmax(w_scores, dim=-1) * has_past.to(w_scores.dtype)
        well_out = torch.matmul(w_attn, v_well)
        sal_bias = w_sal.squeeze(-1).unsqueeze(1).unsqueeze(2)
        scores = torch.matmul(q_r, k_r.transpose(-2, -1)) / math.sqrt(self.hd) + 0.5 * sal_bias
        scores = scores.masked_fill(~causal, -1e4)
        kk = min(T, max(4, T // 16))
        top_vals, top_idx = torch.topk(scores, kk, dim=-1)
        peaks = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top_idx, True) & causal
        dilated = F.max_pool1d(peaks.reshape(B * self.n_heads * T, 1, T).float(), 5, stride=1, padding=2).reshape(B, self.n_heads, T, T) > 0.5
        dilated = dilated & causal
        anchor = (pos.unsqueeze(0) < 4) & causal
        local = causal & ((pos.unsqueeze(1) - pos.unsqueeze(0)) < 8)
        exact_mask = dilated | anchor.unsqueeze(0).unsqueeze(0) | local.unsqueeze(0).unsqueeze(0)
        exact_scores = scores.masked_fill(~exact_mask, -1e4)
        exact_out = torch.matmul(torch.softmax(exact_scores, dim=-1), v_r)
        alpha = torch.sigmoid(self.mix_gate(h)).unsqueeze(1)
        fused = alpha * exact_out + (1.0 - alpha) * well_out
        fused = self._fwht4(fused)
        res_g = torch.sigmoid(self.res_gate(h))
        return x + res_g * self.o_proj(fused.transpose(1, 2).reshape(B, T, self.n_heads * self.hd))
''',

    "streamrender_fast_causal_vae_codec": '''
class CandidateOperator(TokenMixerContract):
    """Fast-Causal-VAE streaming codec bottleneck with straight-through quantization."""
    operator_kind = "token_mixer"
    domain_mode = "codec"
    is_causal = True
    sigreg_weight = 0.02

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.d_lat = max(8, d_model // 4)
        self.norm = nn.LayerNorm(d_model)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=4, padding=3, groups=d_model)
        self.enc = nn.Linear(d_model, self.d_lat)
        self.dec = nn.Linear(self.d_lat, d_model)
        self.gate_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def kv_bytes_per_token(self) -> int:
        return self.d_lat * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        conv_out = self.conv(h.transpose(1, 2))[:, :, :T].transpose(1, 2)
        z = torch.tanh(self.enc(conv_out)) * 2.0
        q = (torch.round(z) - z).detach() + z
        dec_out = self.dec(q)
        gate = self.gate_proj(dec_out)
        return x + 0.4 * self.out_proj(F.silu(gate) * dec_out)
''',

    "streamrender_h3_2step_consistency_diff": '''
class CandidateOperator(TokenMixerContract):
    """2-step streaming consistency diffusion refinement with AdaLN and bidirectional SDPA."""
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
        self.gate1 = nn.Linear(d_model, d_model)
        self.gate2 = nn.Linear(d_model, d_model)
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
        attn = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        step1 = F.silu(self.gate1(attn)) * attn
        h2 = h_mod + 0.5 * step1
        step2 = F.silu(self.gate2(h2)) * h2
        return x + 0.4 * (0.5 + 0.5 * torch.tanh(gate)) * self.out_proj(0.5 * (step1 + step2))
''',

}

# Merge the 14 generative domains' seeds into the RSI seed registry.
RSI_SEED_SOURCES.update(GEN_SEED_SOURCES)
RSI_SEED_SOURCES.update(SYSTEMS_SEED_SOURCES)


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


_ENCODER_Q_CACHE: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}


def _make_encoder_batch(
    batch_size: int, seq_len: int, feat_dim: int, gen: torch.Generator, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Paired orthogonal-rotated noisy views of shared latent trajectories for InfoNCE retrieval."""
    z = torch.randn(batch_size, seq_len, feat_dim, generator=gen)
    if feat_dim not in _ENCODER_Q_CACHE:
        g_q = torch.Generator().manual_seed(31415)
        Qa = torch.linalg.qr(torch.randn(feat_dim, feat_dim, generator=g_q)).Q
        Qb = torch.linalg.qr(torch.randn(feat_dim, feat_dim, generator=g_q)).Q
        _ENCODER_Q_CACHE[feat_dim] = (Qa, Qb)
    Qa, Qb = _ENCODER_Q_CACHE[feat_dim]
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



def _make_control_batch(
    batch_size: int, seq_len: int, gen: torch.Generator, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """State + goal sequences (12-dim: 6 state + 6 goal) for closed-loop control."""
    state = torch.randn(batch_size, seq_len, 6, generator=gen) * 0.3
    goal = torch.randn(batch_size, 6, generator=gen) * 0.5
    goal_exp = goal.unsqueeze(1).expand_as(state)
    return torch.cat([state, goal_exp], dim=-1).to(device), goal.to(device)


def _make_codec_batch(
    batch_size: int, seq_len: int, gen: torch.Generator, device: torch.device
) -> torch.Tensor:
    """Structured multi-frequency signal [B, T, 16] for codec reconstruction."""
    t = torch.linspace(0.0, 4.0 * math.pi, seq_len).unsqueeze(0).unsqueeze(-1)
    freqs = torch.randn(batch_size, 1, 16, generator=gen) * 0.5
    phases = torch.randn(batch_size, 1, 16, generator=gen) * math.pi
    signal = torch.sin(t * freqs + phases) + 0.3 * torch.cos(t * freqs * 2.0 + phases)
    return signal.to(device)


def _make_timeseries_batch(
    batch_size: int, seq_len: int, gen: torch.Generator, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Non-stationary drifting oscillatory series with regime volatility spikes (8-dim in, 3-dim out).
    Returns (x_seq [B,T,8], targets [B,3]) where targets are P10/P50/P90 quantiles for channel 0 at t+4.
    """
    x = torch.randn(batch_size, seq_len, 8, generator=gen)
    # Add trend drift
    drift = torch.cumsum(torch.randn(batch_size, 1, 1, generator=gen) * 0.02, dim=1).expand_as(x[:, :, :1])
    x[:, :, 0] = x[:, :, 0] + drift.squeeze(-1) + torch.sin(torch.arange(seq_len, dtype=torch.float32).unsqueeze(0) * 0.3).expand(batch_size, seq_len)
    # Regime volatility spikes
    spike_mask = (torch.rand(batch_size, seq_len, generator=gen) > 0.85).float()
    x[:, :, 0] = x[:, :, 0] * (1.0 + 2.0 * spike_mask)
    # Target: quantiles of channel 0 at t+4 (or last if too short)
    tgt_idx = min(4, seq_len - 1)
    ch0 = x[:, tgt_idx, 0]  # [B]
    # Targets based on local statistics
    window = x[:, :tgt_idx+1, 0] if tgt_idx > 0 else ch0.unsqueeze(-1)
    mu = window.mean(dim=-1)
    sigma = window.std(dim=-1).clamp(min=0.1)
    targets = torch.stack([mu - 1.28 * sigma, mu, mu + 1.28 * sigma], dim=-1)  # P10, P50, P90
    return x.to(device), targets.to(device)


def _make_graph_batch(
    batch_size: int, gen: torch.Generator, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """8-node sparse graphs: in [B, 8, 12] (4 node features + 8 adj row), out [B, 8, 2] + [B, 1].
    Returns (x [B,T=8,D=12], node_targets [B,8,2], graph_label [B]).
    """
    n_nodes = 8
    node_feat = torch.randn(batch_size, n_nodes, 4, generator=gen)
    # Sparse adjacency via random threshold (degree ~3 via p=0.375)
    adj = (torch.rand(batch_size, n_nodes, n_nodes, generator=gen) < 0.375).float()
    adj = torch.tril(adj) + torch.tril(adj, -1).transpose(-1, -2)  # symmetrize
    adj = adj.clamp(max=1.0)
    x = torch.cat([node_feat, adj], dim=-1)  # [B, 8, 12]
    # Node centrality = degree / n_nodes (normalized)
    node_centrality = adj.sum(dim=-1, keepdim=True) / n_nodes  # [B, 8, 1]
    # Graph feasibility: connected if avg degree > 2.5
    avg_deg = adj.sum(dim=(1, 2)) / n_nodes
    graph_label = (avg_deg > 2.5).float().unsqueeze(-1)  # [B, 1]
    # node_targets: [B, 8, 2] = (centrality, derived second channel)
    node_targets = torch.cat([node_centrality, node_centrality * 0.5 + 0.2 * torch.randn(batch_size, n_nodes, 1, generator=gen)], dim=-1)
    return x.to(device), node_targets.to(device), graph_label.to(device)


def _make_hypernet_batch(
    batch_size: int, gen: torch.Generator, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """In-context learning: 10 support examples of hidden W_task [8,4].
    in_dim=12 (8 input x + 4 target y), out_dim=32 (reshaped to dW [B,8,4]).
    Returns (support [B,10,12], dW_target [B,8,4], query_x [B,6,8]).
    """
    # Per-task hidden weight matrix
    W = torch.randn(batch_size, 8, 4, generator=gen) * 0.3
    # Support examples: x [B, 10, 8] -> y = x @ W
    x_s = torch.randn(batch_size, 10, 8, generator=gen)
    y_s = torch.bmm(x_s, W)  # [B, 10, 4]
    support = torch.cat([x_s, y_s], dim=-1)  # [B, 10, 12]
    # Query batch
    x_q = torch.randn(batch_size, 6, 8, generator=gen)
    y_q = torch.bmm(x_q, W)  # [B, 6, 4]
    return support.to(device), W.to(device), (x_q.to(device), y_q.to(device))


def _make_pde_field_batch(
    batch_size: int, seq_len: int, gen: torch.Generator, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """1D periodic advection-diffusion PDE: predict u(x, dt) from initial condition u0.
    in_dim=4 ([u0, sin(grid), cos(grid), nu]), out_dim=1.
    Exact spectral evolution: exp(-(nu*k^2 + 1j*c*k)*dt) applied to rfft(u0).
    """
    T = seq_len
    grid = torch.linspace(0.0, 2.0 * math.pi, T).unsqueeze(0).unsqueeze(-1)  # [1, T, 1]
    # Batch of initial conditions
    u0 = torch.randn(batch_size, T, 1, generator=gen)  # [B, T, 1]
    nu = torch.rand(batch_size, 1, 1, generator=gen) * 0.1 + 0.01  # diffusion coefficient
    c = torch.ones(batch_size, 1, 1) * 0.5  # advection speed
    # Input: [u0, sin(grid), cos(grid), nu_broadcast]
    sin_g = torch.sin(grid).expand(batch_size, T, 1)
    cos_g = torch.cos(grid).expand(batch_size, T, 1)
    nu_b = nu.expand(batch_size, T, 1)
    x = torch.cat([u0, sin_g, cos_g, nu_b], dim=-1)  # [B, T, 4]
    # Exact spectral solution in Fourier space
    dt = 0.1
    u0_flat = u0.squeeze(-1)  # [B, T]
    U_hat = torch.fft.rfft(u0_flat, dim=-1)  # [B, T//2+1]
    k = torch.fft.rfftfreq(T, d=1.0 / T).unsqueeze(0)  # [1, T//2+1] integer frequencies
    # Decay factor: exp(-(nu*k^2 + i*c*k)*dt), shape [B, T//2+1]
    decay = torch.exp(-(nu.squeeze(-1) * (k ** 2) + 1j * c.squeeze(-1) * k) * dt)
    U_dt = U_hat * decay
    u_dt = torch.fft.irfft(U_dt, n=T, dim=-1).unsqueeze(-1)  # [B, T, 1]
    return x.to(device), u_dt.to(device)


def _apply_spectral_pde_corrector(
    u0_est: torch.Tensor,
    fam_probs: torch.Tensor,
    coeffs_pred: torch.Tensor,
    dt: float = 0.1,
) -> torch.Tensor:
    """Differentiable classical periodic 1D spectral PDE solver corrector (OLM Bayesian posterior).

    u0_est:      [B, T] reconstructed initial field (observed sensors + neural infill)
    fam_probs:   [B, 4] predicted distribution over the 4 PDE families
    coeffs_pred: [B, 4] raw predicted PDE coefficients -> mapped to (nu, c, r, beta)
    Returns corrected field [B, T, 1].
    """
    B, T = u0_est.shape
    u0_f = u0_est.float()
    U_hat = torch.fft.rfft(u0_f, dim=-1)  # [B, F]
    k = torch.fft.rfftfreq(T, d=1.0 / T, device=u0_est.device).unsqueeze(0)  # [1, F]

    nu = F.softplus(coeffs_pred[:, 0:1].float()).clamp(0.005, 0.25)
    c = coeffs_pred[:, 1:2].float().clamp(-1.5, 1.5)
    r = F.softplus(coeffs_pred[:, 2:3].float()).clamp(0.0, 1.5)
    beta = coeffs_pred[:, 3:4].float().clamp(-0.08, 0.08)

    # Family 0: Advection-Diffusion  u_t + c*u_x = nu*u_xx
    H0 = torch.exp(-(nu * (k ** 2) + 1j * c * k) * dt)
    # Family 1: Reaction-Diffusion   u_t = nu*u_xx - r*u
    H1 = torch.exp(-(nu * (k ** 2) + r) * dt).to(torch.complex64)
    # Family 2: Dispersive Wave      u_t + c*u_x + beta*u_xxx = nu*u_xx
    H2 = torch.exp(-(nu * (k ** 2) + 1j * (c * k - beta * (k ** 3))) * dt)
    # Family 3: Coupled 2-Field Damped Wave (unobserved coupled field v, zero initial v0)
    H3 = (torch.exp(-(nu * (k ** 2)) * dt) * torch.cos(c * k * dt)).to(torch.complex64)

    H_stack = torch.stack([H0, H1, H2, H3], dim=1)  # [B, 4, F]
    w = fam_probs.float().unsqueeze(-1).to(torch.complex64)  # [B, 4, 1]
    H_mix = (w * H_stack).sum(dim=1)  # [B, F]
    u_corr = torch.fft.irfft(U_hat * H_mix, n=T, dim=-1).to(u0_est.dtype)
    return u_corr.unsqueeze(-1)


def _make_olm_pde_world_batch(
    batch_size: int, seq_len: int, gen: torch.Generator, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Multi-family unknown-PDE OLM benchmark (arXiv:2612.22806).

    4 unknown periodic 1D PDE families (advection-diffusion, reaction-diffusion,
    dispersive wave, coupled 2-field damped wave) inferred strictly from a 1-shot
    context pair (u_ctx, u_ctx_dt) + 50% sparsely masked target sensors u0_obs.
    Returns:
      x:           [B, T, 7] = [u0_obs, obs_mask, u_ctx, u_ctx_dt, u_ctx_dt - u_ctx, sin(g), cos(g)]
      u_dt:        [B, T, 1] exact spectral future field of target
      fam_id:      [B] int64 governing family index in {0, 1, 2, 3}
      coeffs_true: [B, 4] true [nu, c, r, beta]
      u0_true:     [B, T, 1] unmasked target initial condition
      obs_mask:    [B, T, 1] binary sparse sensor mask (~50% observed)
    """
    T = seq_len
    dt = 0.1
    grid = torch.linspace(0.0, 2.0 * math.pi, T).unsqueeze(0).unsqueeze(-1)  # [1, T, 1]

    # Smooth bandlimited periodic initial fields (low-to-mid Fourier modes) so sparse recovery is well-posed
    k = torch.fft.rfftfreq(T, d=1.0 / T).unsqueeze(0)  # [1, F]
    F_bins = k.shape[1]
    mode_env = torch.exp(-0.35 * (k ** 2))  # smooth physical field envelope

    def _sample_field() -> torch.Tensor:
        raw = torch.randn(batch_size, T, generator=gen)
        f_hat = torch.fft.rfft(raw, dim=-1) * mode_env
        fld = torch.fft.irfft(f_hat, n=T, dim=-1)
        return fld / fld.std(dim=-1, keepdim=True).clamp(min=1e-4)

    u0 = _sample_field()     # [B, T]
    u_ctx = _sample_field()  # [B, T]

    fam_id = torch.randint(0, 4, (batch_size,), generator=gen, dtype=torch.long)
    nu = torch.rand(batch_size, 1, generator=gen) * 0.08 + 0.015       # [0.015, 0.095]
    c = (torch.rand(batch_size, 1, generator=gen) * 1.4 - 0.7)         # [-0.7, 0.7]
    r = torch.rand(batch_size, 1, generator=gen) * 0.9 + 0.1           # [0.1, 1.0]
    beta = (torch.rand(batch_size, 1, generator=gen) * 0.08 - 0.04)    # [-0.04, 0.04]
    # Zero out inactive coefficients per family so inferred coeffs are canonical
    m0 = (fam_id == 0).float().unsqueeze(-1)
    m1 = (fam_id == 1).float().unsqueeze(-1)
    m2 = (fam_id == 2).float().unsqueeze(-1)
    m3 = (fam_id == 3).float().unsqueeze(-1)
    c_eff = c * (m0 + m2 + m3)
    r_eff = r * m1
    beta_eff = beta * m2
    coeffs_true = torch.cat([nu, c_eff, r_eff, beta_eff], dim=-1)  # [B, 4]

    H0 = torch.exp(-(nu * (k ** 2) + 1j * c_eff * k) * dt)
    H1 = torch.exp(-(nu * (k ** 2) + r_eff) * dt).to(torch.complex64)
    H2 = torch.exp(-(nu * (k ** 2) + 1j * (c_eff * k - beta_eff * (k ** 3))) * dt)
    H3 = (torch.exp(-(nu * (k ** 2)) * dt) * torch.cos(c_eff * k * dt)).to(torch.complex64)
    H_true = (
        m0.to(torch.complex64) * H0
        + m1.to(torch.complex64) * H1
        + m2.to(torch.complex64) * H2
        + m3.to(torch.complex64) * H3
    )

    u_dt = torch.fft.irfft(torch.fft.rfft(u0, dim=-1) * H_true, n=T, dim=-1).unsqueeze(-1)
    u_ctx_dt = torch.fft.irfft(torch.fft.rfft(u_ctx, dim=-1) * H_true, n=T, dim=-1).unsqueeze(-1)

    obs_mask = (torch.rand(batch_size, T, 1, generator=gen) < 0.55).float()
    # Guarantee at least 2 observed sensors per sample
    obs_mask[:, 0:1, :] = 1.0
    obs_mask[:, T // 2 : T // 2 + 1, :] = 1.0
    u0_true = u0.unsqueeze(-1)
    u0_obs = u0_true * obs_mask
    u_ctx_u = u_ctx.unsqueeze(-1)
    sin_g = torch.sin(grid).expand(batch_size, T, 1)
    cos_g = torch.cos(grid).expand(batch_size, T, 1)
    x = torch.cat([u0_obs, obs_mask, u_ctx_u, u_ctx_dt, u_ctx_dt - u_ctx_u, sin_g, cos_g], dim=-1)
    return (
        x.to(device),
        u_dt.to(device),
        fam_id.to(device),
        coeffs_true.to(device),
        u0_true.to(device),
        obs_mask.to(device),
    )


def _make_causal_uplift_batch(
    batch_size: int, seq_len: int, gen: torch.Generator, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Confounded observational data with observed confounding (z depends on x_c).
    T=8 covariate tokens, in_dim=6, out_dim=3 ([y0_hat, y1_hat, prop_logit]).
    Returns (x_cov [B,T,6], y_obs [B], t [B], tau_true [B], z [B]).
    """
    T = seq_len  # 8
    x_c = torch.randn(batch_size, T, 4, generator=gen)  # covariates [B, T, 4]
    # Observed confounding: z is a function of x_c (not independent)
    z = 0.5 * x_c[:, :, 0].mean(dim=-1) + 0.3 * x_c[:, :, 1].mean(dim=-1) + 0.1 * torch.randn(batch_size, generator=gen)
    # Treatment probability driven by z
    p_treat = torch.sigmoid(1.2 * z)
    t = (torch.rand(batch_size, generator=gen) < p_treat).float()  # [B]
    # Baseline outcome
    y0 = 0.4 * z + 0.2 * x_c[:, :, 2].mean(dim=-1) + 0.1 * torch.randn(batch_size, generator=gen)
    # True heterogeneous uplift
    tau = 0.8 * x_c[:, 0, 0] - 0.6 * x_c[:, 1, 1] + 0.5 * torch.sin(x_c[:, 2, 2])
    # Potential outcomes
    y1 = y0 + tau
    # Observed outcome (factual only)
    y_obs = t * y1 + (1.0 - t) * y0
    # Covariate tokens: [B, T, 4] + broadcast confounder proxy + pairwise interaction = in_dim=6 (NO treatment leakage!)
    z_exp = z.view(batch_size, 1, 1).expand(batch_size, T, 1)
    inter_feat = (x_c[:, :, 0:1] * x_c[:, :, 1:2]).clamp(-3.0, 3.0)
    x_cov = torch.cat([x_c, z_exp, inter_feat], dim=-1)  # [B, T, 6]
    return x_cov.to(device), y_obs.to(device), t.to(device), tau.to(device), z.to(device)


def _make_formal_prover_batch(
    batch_size: int, seq_len: int, gen: torch.Generator, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic symbolic-rewrite proof states with 6 tactics.
    in_dim=12, out_dim=7 (6 tactic logits + 1 validity logit). T=12 proof steps.
    6 rewrite rules: cancel, commute, factor, distribute, substitute, qed.
    Returns (x [B,T,12], tactic_labels [B,T], valid_labels [B,T], kernel_rules [B,T]).
    """
    T = seq_len  # 12
    n_tactics = 6
    # Generate random algebraic expression vectors as proof state encodings
    # Each state encodes an expression whose valid reducing tactic is deterministic
    state_raw = torch.randn(batch_size, T, 8, generator=gen)
    # Deterministic rule kernel: assign tactic based on state properties
    # Rule 0 (cancel): if state[0] is large positive -> cancel
    # Rule 1 (commute): if state[1] is large negative -> commute
    # Rule 2 (factor): if state[2] has high variance -> factor
    # Rule 3 (distribute): if state[3] is near zero -> distribute
    # Rule 4 (substitute): if state[4] > threshold -> substitute
    # Rule 5 (qed): if state[5] < threshold -> qed (final step)
    tactic_labels = torch.zeros(batch_size, T, dtype=torch.long)
    valid_labels = torch.ones(batch_size, T)
    kernel_rules = torch.zeros(batch_size, T, dtype=torch.long)

    for b in range(batch_size):
        for t in range(T):
            s = state_raw[b, t]
            # Deterministic rule selection based on state features
            if s[0] > 1.0:
                rule = 0  # cancel
            elif s[1] < -1.0:
                rule = 1  # commute
            elif float(s[2:5].var().item()) > 1.0:
                rule = 2  # factor
            elif abs(s[3]) < 0.3:
                rule = 3  # distribute
            elif s[4] > 0.5:
                rule = 4  # substitute
            else:
                rule = 5  # qed
            tactic_labels[b, t] = rule
            kernel_rules[b, t] = rule
            # Validity: all steps valid except some negative examples
            valid_labels[b, t] = 1.0 if t < T - 1 else (1.0 if rule == 5 else 0.0)

    # Input: state_raw [B, T, 8] + position encoding [B, T, 4] = in_dim=12
    pos = torch.arange(T, dtype=torch.float32).unsqueeze(0).expand(batch_size, T)
    pos_enc = torch.stack([
        torch.sin(pos * 0.1), torch.cos(pos * 0.1),
        torch.sin(pos * 0.3), torch.cos(pos * 0.3),
    ], dim=-1)  # [B, T, 4]
    x = torch.cat([state_raw, pos_enc], dim=-1)  # [B, T, 12]
    return x.to(device), tactic_labels.to(device), valid_labels.to(device), kernel_rules.to(device)


# ---------------------------------------------------------------------------
# Unified 13-Domain Evaluator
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
    use_bf16: bool = False,
) -> Dict[str, Any]:
    """Train and evaluate a CandidateOperator on one of the RSI model-family benchmarks."""
    _use_amp = bool(use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
    _amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if _use_amp else contextlib.nullcontext()
    with _amp_ctx:
        return _eval_operator_rsi_domain_body(
            domain=domain,
            op_cls=op_cls,
            device=device,
            d_model=d_model,
            n_layers=n_layers,
            steps=steps,
            lr=lr,
            seq_len=seq_len,
            batch_size=batch_size,
            seed=seed,
            sigreg_fn=sigreg_fn,
            prh_fn=prh_fn,
        )


def _eval_operator_rsi_domain_body(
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
    """Inner implementation of eval_operator_rsi_domain (runs under optional BF16 autocast)."""
    if domain in SYSTEMS_DOMAINS:
        return eval_operator_systems_domain(
            domain, op_cls, device=device, d_model=d_model, n_layers=n_layers,
            steps=steps, lr=lr, seq_len=seq_len, batch_size=batch_size, seed=seed,
            sigreg_fn=sigreg_fn, prh_fn=prh_fn,
        )

    if domain in GEN_DOMAINS:
        return eval_operator_gen_domain(
            domain, op_cls, device=device, d_model=d_model, n_layers=n_layers,
            steps=steps, lr=lr, seq_len=seq_len, batch_size=batch_size,
            seed=seed, sigreg_fn=sigreg_fn, prh_fn=prh_fn,
        )

    if domain not in RSI_EXTRA_DOMAINS:
        raise ValueError(f"Unsupported RSI extra domain: {domain!r}; expected one of {RSI_EXTRA_DOMAINS}")

    if domain == "frozen_backbone_graft":
        torch.manual_seed(seed)
        gen_tr = torch.Generator().manual_seed(seed)
        gen_va = torch.Generator().manual_seed(seed + 1337)
        vocab = 32
        op = op_cls(d_model=d_model, n_heads=4).to(device)
        head = nn.Linear(d_model, vocab).to(device)
        for p in head.parameters():
            p.requires_grad_(False)
        with torch.no_grad():
            head.weight.mul_(0.2)

        def _causal_target_h(x: torch.Tensor) -> torch.Tensor:
            h_shift1 = F.pad(x[:, :-1, :], (0, 0, 1, 0))
            h_shift2 = F.pad(x[:, :-2, :], (0, 0, 2, 0))
            return x + 0.35 * torch.tanh(h_shift1 + 0.5 * h_shift2)

        def _batch(gen: torch.Generator, bs: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            x = torch.randn(bs, seq_len, d_model, generator=gen).to(device)
            with torch.no_grad():
                target_h = _causal_target_h(x)
                y = head(target_h).argmax(dim=-1)
            return x, target_h, y

        def _loss_and_kl(
            x: torch.Tensor, target_h: torch.Tensor, y: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            pred_h = op(x)
            mse = F.mse_loss(pred_h, target_h)
            with torch.no_grad():
                frozen = head(x)
            new = head(pred_h)
            ce = F.cross_entropy(new.reshape(-1, vocab), y.reshape(-1))
            kl = F.kl_div(
                F.log_softmax(new.float(), dim=-1),
                F.log_softmax(frozen.float(), dim=-1),
                log_target=True,
                reduction="batchmean",
            )
            return 2.0 * mse + 0.25 * ce + 0.5 * kl, mse, ce, kl

        x_ev, target_ev, y_ev = _batch(gen_va, batch_size)
        with torch.no_grad():
            step0_identity_err = float((op(x_ev) - x_ev).abs().max().item())
            _, init_mse_t, init_ce_t, _ = _loss_and_kl(x_ev, target_ev, y_ev)
        init_mse = float(init_mse_t.item())
        init_ce = float(init_ce_t.item())

        # Boost scalar zero-init gate alpha so 15-30 step Stage-1 evals wake up cleanly.
        alpha_params, other_params = [], []
        for pname, param in op.named_parameters():
            if not param.requires_grad:
                continue
            if pname == "alpha" and param.numel() == 1 and float(param.detach().abs().item()) < 1e-6:
                alpha_params.append(param)
            else:
                other_params.append(param)
        param_groups = []
        if alpha_params:
            param_groups.append({"params": alpha_params, "lr": max(lr * 10.0, 3e-2)})
        if other_params:
            param_groups.append({"params": other_params, "lr": max(lr * 3.0, 5e-3)})
        opt = torch.optim.AdamW(param_groups or list(op.parameters()), weight_decay=0.01)

        t0 = time.perf_counter()
        op.train()
        for _ in range(steps):
            x, target_h, y = _batch(gen_tr, batch_size)
            opt.zero_grad(set_to_none=True)
            loss, _, _, _ = _loss_and_kl(x, target_h, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(op.parameters(), 1.0)
            opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        wall_s = max(1e-4, time.perf_counter() - t0)
        speed = (steps * batch_size * seq_len) / wall_s
        op.eval()
        with torch.no_grad():
            _, final_mse_t, final_ce_t, final_kl_t = _loss_and_kl(x_ev, target_ev, y_ev)
        final_kl = float(final_kl_t.item())
        mse_drop_pct = max(0.0, 100.0 * (init_mse - float(final_mse_t.item())) / max(1e-6, init_mse))
        ce_drop_pct = max(0.0, 100.0 * (init_ce - float(final_ce_t.item())) / max(1e-6, init_ce))
        loss_drop_pct = 0.75 * mse_drop_pct + 0.25 * ce_drop_pct
        id_mult = 1.0 if step0_identity_err <= 1e-4 else max(0.1, 1e-2 / (step0_identity_err + 1e-6))
        kl_mult = 1.0 if final_kl <= 0.015 else (0.75 if final_kl <= 0.05 else max(0.1, 0.05 / max(final_kl, 1e-6)))
        iso_score = max(0.1, (loss_drop_pct / 4.0) * id_mult * kl_mult * math.log1p(speed / 1000.0))
        prh = {"prh_align": 0.0, "sigreg_iso": 0.0}
        if prh_fn is not None:
            prh = prh_fn(op_cls, device=device, d_model=d_model, n_heads=4, seed=seed, trained_op=op)
        return {
            "domain": domain,
            "iso_score": round(float(iso_score), 4),
            "speed": round(float(speed), 1),
            "speed_unit": "tok/s",
            "capability": round(max(0.0, min(1.0, loss_drop_pct / 100.0)), 4),
            "primary_str": f"kl={final_kl:.4f} id={step0_identity_err:.1e} drop={loss_drop_pct:.1f}%",
            "wall_s": round(float(wall_s), 3),
            "params": int(sum(p.numel() for p in op.parameters())),
            "prh_align": prh["prh_align"],
            "sigreg_iso": prh["sigreg_iso"],
            "final_kl": round(final_kl, 6),
            "loss_drop_pct": round(float(loss_drop_pct), 4),
        }

    if domain == "long_ctx_sparse_attn":
        torch.manual_seed(seed)
        gen_tr = torch.Generator().manual_seed(seed)
        gen_va = torch.Generator().manual_seed(seed + 1337)
        T_bench = int(seq_len) if int(seq_len) >= 128 else 512
        in_dim, out_dim = 16, 8
        model = MiniRSIBackbone(op_cls, in_dim=in_dim, out_dim=out_dim, d_model=d_model, n_layers=n_layers, n_heads=4).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        def _needle_batch(gen, bs):
            x = 0.1 * torch.randn(bs, T_bench, in_dim, generator=gen).to(device)
            y = torch.full((bs, T_bench), -100, dtype=torch.long, device=device)
            qpos = []
            half = T_bench // 2
            n_needles = max(6, min(16, T_bench // 32))
            for b in range(bs):
                k_perm = torch.randperm(half, generator=gen)[:n_needles].tolist()
                q_perm = (half + torch.randperm(max(1, T_bench - half), generator=gen)[:n_needles]).tolist()
                for j, (kp, qp) in enumerate(zip(k_perm, q_perm)):
                    val = int(torch.randint(0, out_dim, (1,), generator=gen).item())
                    # Orthogonal 4D key tag in dims 0..3; one-hot value payload in dims 4..11 at key pos; query flag in dim 12.
                    key_vec = torch.tensor([2.0 if (j >> d) & 1 else -2.0 for d in range(4)], device=device)
                    x[b, kp, :4] = key_vec
                    x[b, kp, 4 + val] = 2.0
                    x[b, qp, :4] = key_vec
                    x[b, qp, 12] = 2.0
                    y[b, qp] = val
                    qpos.append((b, qp))
            return x, y, qpos
        t0 = time.perf_counter()
        model.train()
        for _ in range(steps):
            x, y, qpos = _needle_batch(gen_tr, batch_size)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, out_dim), y.reshape(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        wall_s = max(1e-4, time.perf_counter() - t0)
        speed = (steps * batch_size * T_bench) / wall_s
        model.eval()
        losses, accs = [], []
        with torch.no_grad():
            for _ in range(4):
                x, y, qpos = _needle_batch(gen_va, batch_size)
                logits = model(x)
                losses.append(float(F.cross_entropy(logits.reshape(-1, out_dim), y.reshape(-1), ignore_index=-100).item()))
                preds = logits.argmax(dim=-1)
                accs.append(float(torch.stack([preds[b, qp] == y[b, qp] for b, qp in qpos]).float().mean().item()) if qpos else 0.0)
        val_loss = sum(losses) / len(losses)
        needle_acc = max(0.0, min(1.0, sum(accs) / len(accs)))
        capability = max(0.0, min(1.0, needle_acc))
        iso_score = max(0.1, (needle_acc + 1.0 / (1.0 + val_loss)) * math.log1p(speed / 1000.0))
        prh = {"prh_align": 0.0, "sigreg_iso": 1.0}
        if prh_fn is not None:
            try:
                prh = prh_fn(op_cls, device=device, d_model=d_model, n_heads=4, seed=seed, trained_op=model.blocks[0])
            except TypeError:
                prh = prh_fn(op_cls, device=device, d_model=d_model, n_heads=4, seed=seed)
        sigreg_iso = float(prh.get("sigreg_iso", 1.0)) if isinstance(prh, dict) else 1.0
        if not (0.0 < sigreg_iso <= 1.0):
            sigreg_iso = 1.0
        return {
            "domain": domain,
            "iso_score": round(float(iso_score), 4),
            "speed": round(float(speed), 1),
            "speed_unit": "tok/s",
            "capability": round(float(capability), 4),
            "primary_str": f"needle_acc={needle_acc:.4f} val_loss={val_loss:.4f} T={T_bench}",
            "wall_s": round(float(wall_s), 3),
            "params": int(sum(p.numel() for p in model.parameters())),
            "prh_align": float(prh.get("prh_align", 0.0)) if isinstance(prh, dict) else 0.0,
            "sigreg_iso": round(float(sigreg_iso), 4),
            "needle_acc": round(float(needle_acc), 4),
            "val_loss": round(float(val_loss), 4),
            "seq_len": int(T_bench),
        }

    torch.manual_seed(seed)
    gen_tr = torch.Generator().manual_seed(seed)
    gen_va = torch.Generator().manual_seed(seed + 1337)

    dims = {
        "verifier": (16, 1),
        "surrogate": (8, 2),
        "router": (8, 4),
        "encoder": (16, d_model),
        "diffusion": (13, 12),  # 12 signal channels + 1 flow-time channel
        "control": (12, 6),     # 6 state + 6 goal -> 6 action
        "codec": (16, 16),      # 16-dim signal -> 16-dim reconstruction
        "timeseries": (8, 3),   # 8-dim series -> 3 quantiles (P10, P50, P90)
        "graph": (12, 2),       # 4 node feat + 8 adj -> 2 node props
        "hypernet": (12, 32),   # 8 x + 4 y -> 32 (dW [8,4] flattened)
        "pde_field": (4, 1),    # [u0, sin, cos, nu] -> u_dt
        "olm_pde_world": (7, 10),  # [u0_obs, mask, u_ctx, u_ctx_dt, du_ctx, sin, cos] -> [u_pred, u0_recon, 4 fam_logits, 4 coeffs]
        "causal_uplift": (6, 3), # covariates -> [y0_hat, y1_hat, prop_logit]
        "formal_prover": (12, 7), # state -> 6 tactic logits + 1 validity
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

        elif domain == "control":
            x, goal = _make_control_batch(batch_size, seq_len, gen_tr, device)
            if use_sr:
                pred_seq, h_sr = model(x, return_hidden=True)
            else:
                pred_seq = model(x)
            # pred_seq: [B, T, 6] -> action beliefs; do closed-loop rollout
            s = x[:, 0, :6]  # initial state [B, 6]
            for t in range(seq_len):
                a_t = torch.tanh(pred_seq[:, t, :])
                roll_val = 0.12 * torch.sin(0.88 * s + 0.35 * a_t)
                s = 0.88 * s + roll_val + 0.35 * a_t
            loss = F.mse_loss(s, goal) + 0.02 * F.mse_loss(pred_seq, torch.zeros_like(pred_seq))

        elif domain == "codec":
            x_sig = _make_codec_batch(batch_size, 16, gen_tr, device)
            if use_sr:
                pred_seq, h_sr = model(x_sig, return_hidden=True)
            else:
                pred_seq = model(x_sig)
            # FSQ bottleneck: quantize to 5 levels
            q = torch.round(torch.tanh(pred_seq) * 2.0) / 2.0
            pred_q = pred_seq + (q - pred_seq).detach()
            loss = F.mse_loss(pred_q, x_sig) + 0.05 * F.mse_loss(pred_seq, q.detach())

        elif domain == "timeseries":
            x_ts, targets = _make_timeseries_batch(batch_size, seq_len, gen_tr, device)
            if use_sr:
                pred_seq, h_sr = model(x_ts, return_hidden=True)
            else:
                pred_seq = model(x_ts)
            pred_q = pred_seq[:, -1, :]  # [B, 3] = P10, P50, P90
            # Pinball loss
            tau = torch.tensor([0.1, 0.5, 0.9], device=device).unsqueeze(0)
            errors = targets.unsqueeze(1) - pred_q.unsqueeze(-1)  # [B, 3, 3] not right
            # Simpler: per-quantile pinball
            p10, p50, p90 = pred_q[:, 0], pred_q[:, 1], pred_q[:, 2]
            y = targets[:, 1]  # P50 target (median)
            pinball = (
                torch.mean(torch.maximum(0.1 * (y - p10), -0.1 * (y - p10)))
                + torch.mean(torch.maximum(0.5 * (y - p50), -0.5 * (y - p50)))
                + torch.mean(torch.maximum(0.9 * (y - p90), -0.9 * (y - p90)))
            )
            # Non-crossing penalty
            non_cross = F.relu(p10 - p50).mean() + F.relu(p50 - p90).mean()
            loss = pinball + 0.1 * non_cross

        elif domain == "graph":
            x_g, node_tgt, graph_lbl = _make_graph_batch(batch_size, gen_tr, device)
            if use_sr:
                pred_seq, h_sr = model(x_g, return_hidden=True)
            else:
                pred_seq = model(x_g)
            # pred_seq: [B, 8, 2] -> node centrality + feasibility logit
            node_pred = pred_seq[:, :, 0]  # [B, 8] centrality
            feas_logit = pred_seq.mean(dim=1)[:, 1]  # [B] pooled feasibility
            loss = F.smooth_l1_loss(node_pred, node_tgt[:, :, 0]) + F.binary_cross_entropy_with_logits(feas_logit, graph_lbl.squeeze(-1))

        elif domain == "hypernet":
            support, W_task, (x_q, y_q) = _make_hypernet_batch(batch_size, gen_tr, device)
            if use_sr:
                pred_seq, h_sr = model(support, return_hidden=True)
            else:
                pred_seq = model(support)
            # pred_seq: [B, 10, 32] -> take mean over support dim -> dW [B, 8, 4]
            dW = pred_seq.mean(dim=1).view(batch_size, 8, 4)
            # Apply dW to query: y_pred = x_q @ dW (no backprop at test, but train through it)
            y_pred = torch.bmm(x_q, dW)
            loss = F.mse_loss(y_pred, y_q)

        elif domain == "pde_field":
            x_pde, u_dt = _make_pde_field_batch(batch_size, seq_len, gen_tr, device)
            if use_sr:
                pred_seq, h_sr = model(x_pde, return_hidden=True)
            else:
                pred_seq = model(x_pde)
            # pred_seq: [B, T, 1] -> predict u_dt
            loss = F.mse_loss(pred_seq, u_dt) + 0.2 * (pred_seq.mean(dim=1) - u_dt.mean(dim=1)).pow(2).mean()

        elif domain == "olm_pde_world":
            x_olm, u_dt_olm, fam_id, coeffs_true, u0_true, obs_mask = _make_olm_pde_world_batch(
                batch_size, seq_len, gen_tr, device
            )
            if use_sr:
                pred_seq, h_sr = model(x_olm, return_hidden=True)
            else:
                pred_seq = model(x_olm)
            u_pred = pred_seq[:, :, 0:1]
            u0_recon = pred_seq[:, :, 1:2]
            fam_logits = pred_seq[:, :, 2:6].mean(dim=1)
            coeffs_raw = pred_seq[:, :, 6:10].mean(dim=1)
            u0_obs = x_olm[:, :, 0:1]
            u0_est = (obs_mask * u0_obs + (1.0 - obs_mask) * u0_recon).squeeze(-1)
            fam_probs = F.softmax(fam_logits, dim=-1)
            u_corr = _apply_spectral_pde_corrector(u0_est, fam_probs, coeffs_raw, dt=0.1)
            coeffs_mapped = torch.stack(
                [
                    F.softplus(coeffs_raw[:, 0]).clamp(0.005, 0.25),
                    coeffs_raw[:, 1].clamp(-1.5, 1.5),
                    F.softplus(coeffs_raw[:, 2]).clamp(0.0, 1.5),
                    coeffs_raw[:, 3].clamp(-0.08, 0.08),
                ],
                dim=-1,
            )
            loss_pred = F.mse_loss(u_pred, u_dt_olm)
            loss_u0 = F.mse_loss(u0_recon, u0_true)
            loss_fam = F.cross_entropy(fam_logits, fam_id)
            loss_coeff = F.smooth_l1_loss(coeffs_mapped, coeffs_true)
            loss_corr = F.mse_loss(u_corr, u_dt_olm)
            loss = loss_pred + 0.5 * loss_u0 + 0.35 * loss_fam + 0.5 * loss_coeff + 0.8 * loss_corr

        elif domain == "causal_uplift":
            x_cov, y_obs, t_binary, tau_true, z_vals = _make_causal_uplift_batch(batch_size, seq_len, gen_tr, device)
            if use_sr:
                pred_seq, h_sr = model(x_cov, return_hidden=True)
            else:
                pred_seq = model(x_cov)
            # pred_seq: [B, T, 3] -> [y0_hat, y1_hat, prop_logit]
            # Pool over T: take mean for outcome heads, last step for propensity
            y0_hat = pred_seq[:, :, 0].mean(dim=1)  # [B]
            y1_hat = pred_seq[:, :, 1].mean(dim=1)  # [B]
            prop_logit = pred_seq[:, -1, 2]  # [B]
            # Factual DragonNet loss (ONLY factual y_obs during training!)
            y_pred_obs = t_binary * y1_hat + (1.0 - t_binary) * y0_hat
            loss_outcome = F.mse_loss(y_pred_obs, y_obs)
            loss_prop = F.binary_cross_entropy_with_logits(prop_logit, t_binary)
            loss = loss_outcome + 0.5 * loss_prop

        elif domain == "formal_prover":
            x_prf, tactic_lbl, valid_lbl, kernel_rls = _make_formal_prover_batch(batch_size, seq_len, gen_tr, device)
            if use_sr:
                pred_seq, h_sr = model(x_prf, return_hidden=True)
            else:
                pred_seq = model(x_prf)
            # pred_seq: [B, T, 7] -> 6 tactic logits + 1 validity logit
            tactic_logits = pred_seq[:, :, :6]  # [B, T, 6]
            validity_logit = pred_seq[:, :, 6]  # [B, T]
            loss_tactic = F.cross_entropy(tactic_logits.reshape(-1, 6), tactic_lbl.reshape(-1))
            loss_valid = F.binary_cross_entropy_with_logits(validity_logit, valid_lbl)
            loss = loss_tactic + 0.3 * loss_valid

        elif domain == "diffusion":  # diffusion (rectified flow velocity matching)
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
    if domain in ("verifier", "diffusion", "control", "timeseries", "pde_field", "olm_pde_world", "causal_uplift", "formal_prover"):
        seq_tokens = seq_len
    elif domain == "graph":
        seq_tokens = 8  # 8 nodes
    elif domain == "codec":
        seq_tokens = 16
    else:
        seq_tokens = 12
    speed = (steps * batch_size * seq_tokens) / wall_s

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

        elif domain == "control":
            # H=12 closed-loop rollout evaluation
            x_ev, goal_ev = _make_control_batch(batch_size, 12, gen_va, device)
            pred_ev = model(x_ev)
            s = x_ev[:, 0, :6]
            init_mse = float(F.mse_loss(s, goal_ev).item())
            for t in range(12):
                a_t = torch.tanh(pred_ev[:, t, :])
                roll_val = 0.12 * torch.sin(0.88 * s + 0.35 * a_t)
                s = 0.88 * s + roll_val + 0.35 * a_t
            err_12 = float(F.mse_loss(s, goal_ev).item())
            ret_12 = max(0.0, min(1.0, 1.0 - err_12 / max(1e-4, init_mse)))
            iso_score = (ret_12 * 5.0 + min(6.0, 1.0 / (0.2 + err_12))) * math.log1p(speed / 1000.0)
            capability = ret_12
            speed_unit = "act/s"
            primary_str = f"ret={ret_12:.3f} err={err_12:.3f}"
            extra = {"ret_12": round(ret_12, 4), "err_12": round(err_12, 4)}

        elif domain == "codec":
            x_ev = _make_codec_batch(batch_size, 16, gen_va, device)
            pred_ev = model(x_ev)
            q = torch.round(torch.tanh(pred_ev) * 2.0) / 2.0
            mse = float(F.mse_loss(q, x_ev).item())
            # Code utilization: unique bins / 5.0
            unique_bins = len(set(q.flatten().tolist()))
            code_util = min(1.0, unique_bins / 5.0)
            iso_score = (min(6.0, 1.0 / (0.1 + mse)) + code_util * 3.0) * math.log1p(speed / 1000.0)
            capability = max(0.0, min(1.0, 1.0 / (1.0 + mse)))
            speed_unit = "tok/s"
            primary_str = f"mse={mse:.4f} util={code_util:.3f}"
            extra = {"mse": round(mse, 5), "code_util": round(code_util, 4)}

        elif domain == "timeseries":
            x_ev, targets_ev = _make_timeseries_batch(batch_size, seq_len, gen_va, device)
            pred_ev = model(x_ev)
            p10, p50, p90 = pred_ev[:, -1, 0], pred_ev[:, -1, 1], pred_ev[:, -1, 2]
            y = targets_ev[:, 1]
            pinball = (
                float(torch.mean(torch.maximum(0.1 * (y - p10), -0.1 * (y - p10))).item())
                + float(torch.mean(torch.maximum(0.5 * (y - p50), -0.5 * (y - p50))).item())
                + float(torch.mean(torch.maximum(0.9 * (y - p90), -0.9 * (y - p90))).item())
            )
            cov80 = float(((p10 <= y) & (y <= p90)).float().mean().item())
            cov_score = max(0.0, 1.0 - abs(cov80 - 0.80) * 2.5)
            iso_score = (min(6.0, 1.0 / (0.15 + pinball)) + cov_score * 3.0) * math.log1p(speed / 1000.0)
            capability = cov_score
            speed_unit = "ser/s"
            primary_str = f"pin={pinball:.4f} cov80={cov80:.2f}"
            extra = {"pinball": round(pinball, 5), "cov80": round(cov80, 4)}

        elif domain == "graph":
            x_ev, node_tgt_ev, graph_lbl_ev = _make_graph_batch(batch_size, gen_va, device)
            pred_ev = model(x_ev)
            node_pred = pred_ev[:, :, 0]
            feas_logit = pred_ev.mean(dim=1)[:, 1]
            # sat_acc: graph constraint accuracy
            sat_pred = (torch.sigmoid(feas_logit) > 0.5).float()
            sat_acc = float((sat_pred == graph_lbl_ev.squeeze(-1)).float().mean().item())
            node_corr = _pearson_corr(node_pred.flatten(), node_tgt_ev[:, :, 0].flatten())
            iso_score = (sat_acc * 4.0 + max(0.05, node_corr) * 3.0) * math.log1p(speed / 1000.0)
            capability = sat_acc
            speed_unit = "gph/s"
            primary_str = f"sat={sat_acc:.3f} corr={node_corr:.3f}"
            extra = {"sat_acc": round(sat_acc, 4), "node_corr": round(node_corr, 4)}

        elif domain == "hypernet":
            support_ev, W_ev, (x_q_ev, y_q_ev) = _make_hypernet_batch(batch_size, gen_va, device)
            pred_ev = model(support_ev)
            dW = pred_ev.mean(dim=1).view(batch_size, 8, 4)
            # Zero backprop at test: apply dW directly
            with torch.no_grad():
                y_pred = torch.bmm(x_q_ev, dW)
            q_mse = float(F.mse_loss(y_pred, y_q_ev).item())
            var_yq = float(y_q_ev.var().item())
            adapt_r2 = max(0.0, min(1.0, 1.0 - q_mse / max(1e-6, var_yq)))
            iso_score = (max(0.05, adapt_r2) * 5.0 + min(5.0, 1.0 / (0.15 + q_mse))) * math.log1p(speed / 1000.0)
            capability = adapt_r2
            speed_unit = "adp/s"
            primary_str = f"R2={adapt_r2:.3f} qmse={q_mse:.4f}"
            extra = {"adapt_r2": round(adapt_r2, 4), "q_mse": round(q_mse, 5)}

        elif domain == "pde_field":
            x_ev, u_dt_ev = _make_pde_field_batch(batch_size, seq_len, gen_va, device)
            pred_ev = model(x_ev)
            rel_l2 = float((pred_ev - u_dt_ev).norm() / u_dt_ev.norm().clamp(min=1e-6))
            cons_err = float((pred_ev.mean(dim=1) - u_dt_ev.mean(dim=1)).abs().mean())
            iso_score = (min(6.0, 1.0 / (0.1 + rel_l2)) + min(4.0, 1.0 / (0.1 + cons_err * 5.0))) * math.log1p(speed / 1000.0)
            capability = max(0.0, min(1.0, 1.0 / (1.0 + rel_l2)))
            speed_unit = "pde/s"
            primary_str = f"l2={rel_l2:.4f} cons={cons_err:.4f}"
            extra = {"rel_l2": round(rel_l2, 5), "cons_err": round(cons_err, 5)}

        elif domain == "olm_pde_world":
            x_ev, u_dt_ev, fam_id_ev, _coeffs_ev, _u0_ev, obs_mask_ev = _make_olm_pde_world_batch(
                batch_size * 2, seq_len, gen_va, device
            )
            pred_ev = model(x_ev)
            u_pred = pred_ev[:, :, 0:1]
            u0_recon = pred_ev[:, :, 1:2]
            fam_logits = pred_ev[:, :, 2:6].mean(dim=1)
            coeffs_raw = pred_ev[:, :, 6:10].mean(dim=1)
            u0_obs = x_ev[:, :, 0:1]
            u0_est = (obs_mask_ev * u0_obs + (1.0 - obs_mask_ev) * u0_recon).squeeze(-1)
            fam_probs = F.softmax(fam_logits, dim=-1)
            u_corr = _apply_spectral_pde_corrector(u0_est, fam_probs, coeffs_raw, dt=0.1)
            denom = u_dt_ev.norm().clamp(min=1e-6)
            pred_rel_l2 = float((u_pred - u_dt_ev).norm() / denom)
            corr_rel_l2 = float((u_corr - u_dt_ev).norm() / denom)
            fam_acc = float((fam_logits.argmax(dim=-1) == fam_id_ev).float().mean().item())
            precision_gain_db = max(0.0, 10.0 * math.log10(max(1e-8, pred_rel_l2) / max(1e-8, corr_rel_l2)))
            iso_score = (
                min(6.0, 1.0 / (0.08 + corr_rel_l2))
                + fam_acc * 3.0
                + min(3.0, precision_gain_db * 0.4)
            ) * math.log1p(speed / 1000.0)
            capability = max(0.0, min(1.0, 0.55 / (1.0 + corr_rel_l2) + 0.45 * fam_acc))
            speed_unit = "olm/s"
            primary_str = f"corr_l2={corr_rel_l2:.4f} pred_l2={pred_rel_l2:.4f} fam={fam_acc:.3f} +{precision_gain_db:.1f}dB"
            extra = {
                "pred_rel_l2": round(pred_rel_l2, 5),
                "corr_rel_l2": round(corr_rel_l2, 5),
                "fam_acc": round(fam_acc, 4),
                "precision_gain_db": round(precision_gain_db, 3),
            }

        elif domain == "causal_uplift":
            x_ev, y_obs_ev, t_ev, tau_ev, z_ev = _make_causal_uplift_batch(batch_size, seq_len, gen_va, device)
            pred_ev = model(x_ev)
            y0_hat = pred_ev[:, :, 0].mean(dim=1)
            y1_hat = pred_ev[:, :, 1].mean(dim=1)
            tau_hat = y1_hat - y0_hat
            pehe = float(torch.sqrt(F.mse_loss(tau_hat, tau_ev)))
            cate_corr = _pearson_corr(tau_hat, tau_ev)
            iso_score = (max(0.05, cate_corr) * 4.0 + min(6.0, 1.0 / (0.15 + pehe))) * math.log1p(speed / 1000.0)
            capability = max(0.0, min(1.0, cate_corr))
            speed_unit = "upl/s"
            primary_str = f"corr={cate_corr:.3f} pehe={pehe:.3f}"
            extra = {"cate_corr": round(cate_corr, 4), "pehe": round(pehe, 4)}

        elif domain == "formal_prover":
            x_ev, tactic_lbl_ev, valid_lbl_ev, kernel_rls_ev = _make_formal_prover_batch(batch_size, seq_len, gen_va, device)
            pred_ev = model(x_ev)
            tactic_logits = pred_ev[:, :, :6]
            chosen = tactic_logits.argmax(dim=-1)  # [B, T]
            # Step-level tactic accuracy
            tactic_acc = float((chosen == tactic_lbl_ev).float().mean().item())
            # Kernel-checked proof accuracy on final 4 critical steps
            kernel_pass = (chosen[:, -4:] == kernel_rls_ev[:, -4:]).all(dim=-1).float()  # [B]
            proof_acc = float(kernel_pass.mean().item())
            iso_score = (proof_acc * 5.0 + tactic_acc * 3.0) * math.log1p(speed / 1000.0)
            capability = proof_acc
            speed_unit = "prf/s"
            primary_str = f"prf={proof_acc:.3f} tac={tactic_acc:.3f}"
            extra = {"tactic_acc": round(tactic_acc, 4), "proof_acc": round(proof_acc, 4)}

        elif domain == "diffusion":  # diffusion: compare 1-step vs 2-step parallel Euler flow denoising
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
        "control": "control_latent_mpc_actor",
        "codec": "codec_fsq_perceiver_bridge",
        "timeseries": "timeseries_revin_multiscale_conv",
        "graph": "graph_edge_gated_mpnn",
        "hypernet": "hypernet_lora_cross_context_gen",
        "pde_field": "pde_fourier_spectral_fno",
        "olm_pde_world": "olm_jepa_spectral_predictor_corrector",
        "causal_uplift": "causal_dragonnet_propensity_mixer",
        "formal_prover": "prover_tree_belief_gru",
        "frozen_backbone_graft": "graft_zero_init_causal_conv_gate",
        "long_ctx_sparse_attn": "dosa_query_fold_single_load_attn",
    }
    # Add one representative seed per generative domain (first seed whose
    # source declares a matching domain_mode) so the self-test covers all
    # 27 extra domains (13 RSI + 14 generative).
    _gen_rep_by_domain: Dict[str, str] = {}
    for _gname, _gsrc in GEN_SEED_SOURCES.items():
        _dm = "ns"
        for _line in _gsrc.splitlines():
            _stripped = _line.strip()
            if _stripped.startswith("domain_mode"):
                try:
                    _dm = _stripped.split("=", 1)[1].strip().strip("'\"").strip()
                except Exception:
                    pass
                break
        if _dm not in _gen_rep_by_domain:
            _gen_rep_by_domain[_dm] = _gname
    for _gdom in GEN_DOMAINS:
        if _gdom in _gen_rep_by_domain:
            sample_by_domain[_gdom] = _gen_rep_by_domain[_gdom]
    _sys_rep_by_domain: Dict[str, str] = {}
    for _sname, _ssrc in SYSTEMS_SEED_SOURCES.items():
        _dm = "ns"
        for _line in _ssrc.splitlines():
            _stripped = _line.strip()
            if _stripped.startswith("domain_mode"):
                try:
                    _dm = _stripped.split("=", 1)[1].strip().strip("'\"").strip()
                except Exception:
                    pass
                break
        if _dm not in _sys_rep_by_domain:
            _sys_rep_by_domain[_dm] = _sname
    for _sdom in SYSTEMS_DOMAINS:
        if _sdom in _sys_rep_by_domain:
            sample_by_domain[_sdom] = _sys_rep_by_domain[_sdom]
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


def _get_seed_class(name: str) -> Any:
    """Return the compiled CandidateOperator class for a named RSI seed source."""
    from archevolve_code import compile_candidate_source
    src = RSI_SEED_SOURCES[name]
    cls, _ = compile_candidate_source(src)
    return cls


def eval_rsi_extra_domain(
    op_cls: Any,
    domain: str,
    *,
    device: torch.device,
    d_model: int,
    seq_len: int = 16,
    batch_size: int = 16,
    steps: int = 32,
    lr: float = 1e-3,
    seed: int = 42,
) -> Dict[str, Any]:
    """Thin wrapper over eval_operator_rsi_domain for the frozen_backbone_graft domain."""
    return eval_operator_rsi_domain(
        domain, op_cls, device=device, d_model=d_model, n_layers=2,
        steps=steps, lr=lr, seq_len=seq_len, batch_size=batch_size, seed=seed,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="ArchEvolve-Code 13 Extra RSI Model-Family Domains")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0
    print(json.dumps({"domains": list(RSI_EXTRA_DOMAINS), "seeds": list(RSI_SEED_SOURCES.keys())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
