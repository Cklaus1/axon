#!/usr/bin/env python3
"""ArchEvolve-Code Generative Output Domains & Frozen-Pretrained Weight-Graft Probe.

Provides 9 specialized generative output model-family domains (18 vectorized seeds,
2 per domain) PLUS `eval_weight_graft_transfer`, which grafts each candidate operator
onto a frozen pretrained base checkpoint via a zero-init residual gate and measures
both zero-shot preservation (`graft_drift == 0.0`) and rapid adaptation lift (`graft_gain`).

Domains (9):
  - speech_duplex     (Full-duplex bidirectional voice, listen+speak+barge-in; is_causal=True)
  - image_2d_dit      (2D spatial patch flow-matching + glyph/layout conditioning)
  - video_av_dit      (Joint spatiotemporal video + frame-locked audio flow-matching)
  - music_sfx         (Multi-stem harmonic music + onset-locked foley/SFX flow)
  - geom_3d_motion    (3D geometry/skeleton motion denoising with bone-length fidelity)
  - structured_gen    (Grammar-constrained executable SVG/UI/code tokens; is_causal=True)
  - bio_materials_gen (Pairwise-distance-aware 3D molecular/crystal flow)
  - vla_action_gen    (50Hz continuous robot/vehicle action-chunk flow; is_causal=True)
  - tabular_synth_gen (Mixed-type privacy-safe synthetic enterprise tables)

Strictly CPU / GPU-0 only. Zero top-level imports of archevolve_code.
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

GEN_DOMAINS: Tuple[str, ...] = (
    "speech_duplex",
    "image_2d_dit",
    "video_av_dit",
    "music_sfx",
    "geom_3d_motion",
    "structured_gen",
    "bio_materials_gen",
    "vla_action_gen",
    "tabular_synth_gen",
    "genomic_seq",
    "human_tom",
    "physio_ode",
    "neuro_spiking",
    "virtual_cell",
    "sensory_gbuffer_dit",
)

# ---------------------------------------------------------------------------
# 18 Specialized Generative Seed Architectures (2 per domain)
# ---------------------------------------------------------------------------

GEN_SEED_SOURCES: Dict[str, str] = {
    # --- 1. SPEECH_DUPLEX (is_causal=True: exact 0.0 causal leak) ---
    "speech_duplex_dual_gru": '''
class CandidateOperator(TokenMixerContract):
    """Full-duplex listen/speak GRU with strictly-causal barge-in ducking gate."""
    operator_kind = "token_mixer"
    domain_mode = "speech_duplex"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.listen_gru = nn.GRU(d_model, d_model, batch_first=True)
        self.speak_gru = nn.GRU(d_model, d_model, batch_first=True)
        self.barge_gate = nn.Linear(1, d_model, bias=True)
        self.swi_a = nn.Linear(d_model, d_model)
        self.swi_b = nn.Linear(d_model, d_model)

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        h = self.norm(x)
        h_listen, _ = self.listen_gru(h)
        h_speak, _ = self.speak_gru(h + 0.25 * h_listen)
        h_prev = F.pad(h[:, :-1, :], (0, 0, 1, 0), value=0.0)
        barge_energy = (h - h_prev).norm(dim=-1, keepdim=True)
        duck = torch.sigmoid(self.barge_gate(barge_energy))
        out = F.silu(self.swi_a(h_speak)) * self.swi_b(h_speak) * duck
        return x + 0.4 * out
''',

    "speech_duplex_householder_conv": '''
class CandidateOperator(TokenMixerContract):
    """Causal depthwise Conv1d + Householder orthogonal channel rotation + GRU for low-latency duplex speech."""
    operator_kind = "token_mixer"
    domain_mode = "speech_duplex"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.dw_conv = nn.Conv1d(d_model, d_model, kernel_size=5, groups=d_model)
        self.gru = nn.GRU(d_model, d_model, batch_first=True)
        self.house_v1 = nn.Parameter(torch.randn(d_model))
        self.house_v2 = nn.Parameter(torch.randn(d_model))
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.sigreg_weight = 0.01

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        h = self.norm(x)
        c_in = F.pad(h.transpose(1, 2), (4, 0))
        c_out = F.silu(self.dw_conv(c_in).transpose(1, 2))
        g_out, _ = self.gru(h + 0.3 * c_out)
        v1 = F.normalize(self.house_v1, dim=-1, eps=1e-6).to(g_out.dtype)
        v2 = F.normalize(self.house_v2, dim=-1, eps=1e-6).to(g_out.dtype)
        rot = g_out - 2.0 * (g_out * v1).sum(dim=-1, keepdim=True) * v1
        rot = rot - 2.0 * (rot * v2).sum(dim=-1, keepdim=True) * v2
        return x + 0.4 * self.out_proj(rot)
''',

    # --- 2. IMAGE_2D_DIT (is_causal=False) ---
    "image_2d_mmdit_adaln": '''
class CandidateOperator(TokenMixerContract):
    """2D spatial patch MMDiT block with global AdaLN conditioning, bidirectional SDPA, and SwiGLU."""
    operator_kind = "token_mixer"
    domain_mode = "image_2d_dit"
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
        shift, scale, gate = self.adaln(h.mean(dim=1, keepdim=True)).chunk(3, dim=-1)
        h_mod = h * (1.0 + 0.5 * torch.tanh(scale)) + 0.5 * shift
        H = self.n_heads
        hd = D // H
        q, k, v = self.qkv(h_mod).chunk(3, dim=-1)
        attn = F.scaled_dot_product_attention(
            q.view(B, T, H, hd).transpose(1, 2),
            k.view(B, T, H, hd).transpose(1, 2),
            v.view(B, T, H, hd).transpose(1, 2),
            is_causal=False,
        ).transpose(1, 2).contiguous().view(B, T, D)
        out = F.silu(self.gate_proj(attn)) * attn
        return x + 0.45 * (0.5 + 0.5 * torch.tanh(gate)) * self.out_proj(out)
''',

    "image_2d_frontier_olora_householder_sandwich": '''
class CandidateOperator(TokenMixerContract):
    """Frontier 2D DiT: bidirectional SDPA + AdaLN + Householder + zero-init oLoRA + clamped SwiGLU + sandwich norm."""
    operator_kind = "token_mixer"
    domain_mode = "image_2d_dit"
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
        self.sigreg_weight = 0.01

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
        swi = F.silu(self.swi_gate(mixed).clamp(-10.0, 10.0)) * self.swi_up(mixed).clamp(-10.0, 10.0)
        return x + (0.5 + 0.5 * torch.tanh(gate)) * self.post_proj_norm(self.out_proj(swi))
''',

    "image_2d_householder_glyph_conv": '''
class CandidateOperator(TokenMixerContract):
    """Symmetric local glyph conv + Householder orthogonal channel rotation + global layout cross-gate."""
    operator_kind = "token_mixer"
    domain_mode = "image_2d_dit"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.house_v1 = nn.Parameter(torch.randn(d_model))
        self.house_v2 = nn.Parameter(torch.randn(d_model))
        self.layout_gate = nn.Linear(d_model, d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.sigreg_weight = 0.01

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        h = self.norm(x)
        c = F.silu(self.conv(h.transpose(1, 2)).transpose(1, 2))
        v1 = F.normalize(self.house_v1, dim=-1, eps=1e-6).to(c.dtype)
        v2 = F.normalize(self.house_v2, dim=-1, eps=1e-6).to(c.dtype)
        rot = c - 2.0 * (c * v1).sum(dim=-1, keepdim=True) * v1
        rot = rot - 2.0 * (rot * v2).sum(dim=-1, keepdim=True) * v2
        g = torch.sigmoid(self.layout_gate(h.mean(dim=1, keepdim=True)))
        return x + 0.4 * self.out_proj(rot * g)
''',

    # --- 2B. SENSORY_GBUFFER_DIT (AxonGFX 5-channel hardware G-buffer neural sensory shader; is_causal=False) ---
    "sensory_gbuffer_adaln_householder": '''
class CandidateOperator(TokenMixerContract):
    """AxonGFX G-buffer neural sensory DiT block: AdaLN SDPA + Householder orthogonal rotation + Mish edge gate."""
    operator_kind = "token_mixer"
    domain_mode = "sensory_gbuffer_dit"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.adaln = nn.Linear(d_model, 3 * d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.edge_conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.house_v = nn.Parameter(torch.randn(d_model))
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.sigreg_weight = 0.01

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        shift, scale, gate = self.adaln(h.mean(dim=1, keepdim=True)).chunk(3, dim=-1)
        h_mod = h * (1.0 + 0.5 * torch.tanh(scale)) + 0.5 * shift
        H = self.n_heads
        hd = D // H
        q, k, v = self.qkv(h_mod).chunk(3, dim=-1)
        attn = F.scaled_dot_product_attention(
            q.view(B, T, H, hd).transpose(1, 2),
            k.view(B, T, H, hd).transpose(1, 2),
            v.view(B, T, H, hd).transpose(1, 2),
            is_causal=False,
        ).transpose(1, 2).contiguous().view(B, T, D)
        e = F.mish(self.edge_conv(h_mod.transpose(1, 2)).transpose(1, 2))
        y = 0.65 * attn + 0.35 * e
        v_h = F.normalize(self.house_v, dim=-1, eps=1e-6).to(y.dtype)
        y = y - 2.0 * (y * v_h).sum(dim=-1, keepdim=True) * v_h
        return x + 0.42 * (0.5 + 0.5 * torch.tanh(gate)) * self.out_proj(y)
''',

    "sensory_gbuffer_edge_locked_conv": '''
class CandidateOperator(TokenMixerContract):
    """Ultra-fast edge-locked G-buffer sensory conv mixer with Mish gating and spatial residual damping."""
    operator_kind = "token_mixer"
    domain_mode = "sensory_gbuffer_dit"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.conv_local = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.conv_wide = nn.Conv1d(d_model, d_model, kernel_size=3, padding=2, dilation=2, groups=d_model)
        self.gbuf_gate = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        h = self.norm(x)
        ht = h.transpose(1, 2)
        loc = F.mish(self.conv_local(ht).transpose(1, 2))
        wide = F.mish(self.conv_wide(ht).transpose(1, 2))
        g = torch.sigmoid(self.gbuf_gate(h))
        return x + 0.40 * self.out_proj((0.6 * loc + 0.4 * wide) * g)
''',

    # --- 3. VIDEO_AV_DIT (is_causal=False) ---
    "video_av_factorized_dit": '''
class CandidateOperator(TokenMixerContract):
    """Joint spatiotemporal video-audio DiT with bidirectional SDPA, temporal conv, and AV sync gate."""
    operator_kind = "token_mixer"
    domain_mode = "video_av_dit"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.temp_conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.sync_gate = nn.Linear(d_model, d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        H = self.n_heads
        hd = D // H
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        attn = F.scaled_dot_product_attention(
            q.view(B, T, H, hd).transpose(1, 2),
            k.view(B, T, H, hd).transpose(1, 2),
            v.view(B, T, H, hd).transpose(1, 2),
            is_causal=False,
        ).transpose(1, 2).contiguous().view(B, T, D)
        tc = F.silu(self.temp_conv(attn.transpose(1, 2)).transpose(1, 2))
        gate = torch.sigmoid(self.sync_gate(h))
        return x + 0.45 * self.out_proj(tc * gate)
''',

    "video_av_householder_sync_mixer": '''
class CandidateOperator(TokenMixerContract):
    """Householder orthogonal AV projection with global sync AdaLN and gated MLP."""
    operator_kind = "token_mixer"
    domain_mode = "video_av_dit"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.adaln = nn.Linear(d_model, 2 * d_model, bias=True)
        self.house_v1 = nn.Parameter(torch.randn(d_model))
        self.house_v2 = nn.Parameter(torch.randn(d_model))
        self.mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.sigreg_weight = 0.01

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        h = self.norm(x)
        shift, scale = self.adaln(h.mean(dim=1, keepdim=True)).chunk(2, dim=-1)
        hm = h * (1.0 + 0.5 * torch.tanh(scale)) + 0.5 * shift
        v1 = F.normalize(self.house_v1, dim=-1, eps=1e-6).to(hm.dtype)
        v2 = F.normalize(self.house_v2, dim=-1, eps=1e-6).to(hm.dtype)
        rot = hm - 2.0 * (hm * v1).sum(dim=-1, keepdim=True) * v1
        rot = rot - 2.0 * (rot * v2).sum(dim=-1, keepdim=True) * v2
        return x + 0.4 * self.mlp(rot)
''',

    # --- 4. MUSIC_SFX (is_causal=False) ---
    "music_multistem_spectral_flow": '''
class CandidateOperator(TokenMixerContract):
    """1D rFFT spectral harmonic stem filter + onset-gated SwiGLU residual for music and foley."""
    operator_kind = "token_mixer"
    domain_mode = "music_sfx"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.k_modes = 6
        self.wr = nn.Parameter(torch.randn(self.k_modes, d_model, d_model) * 0.02)
        self.wi = nn.Parameter(torch.randn(self.k_modes, d_model, d_model) * 0.02)
        self.bypass = nn.Linear(d_model, d_model, bias=False)
        self.onset_gate = nn.Linear(d_model, d_model, bias=True)

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        xf = torch.fft.rfft(h.float(), dim=1)
        m = min(self.k_modes, xf.shape[1])
        out_ft = torch.zeros_like(xf)
        re = xf[:, :m, :].real
        im = xf[:, :m, :].imag
        wr = self.wr[:m]
        wi = self.wi[:m]
        out_re = torch.einsum("bmd,mdo->bmo", re, wr) - torch.einsum("bmd,mdo->bmo", im, wi)
        out_im = torch.einsum("bmd,mdo->bmo", re, wi) + torch.einsum("bmd,mdo->bmo", im, wr)
        out_ft[:, :m, :] = torch.complex(out_re, out_im)
        spec = torch.fft.irfft(out_ft, n=T, dim=1).to(x.dtype)
        fused = F.silu(spec + self.bypass(h))
        return x + 0.45 * fused * torch.sigmoid(self.onset_gate(h))
''',

    "music_householder_dilated_conv": '''
class CandidateOperator(TokenMixerContract):
    """Multi-scale symmetric depthwise conv + Householder stereo-phase rotation for music/SFX."""
    operator_kind = "token_mixer"
    domain_mode = "music_sfx"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.conv3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.conv5 = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=d_model)
        self.house_v1 = nn.Parameter(torch.randn(d_model))
        self.house_v2 = nn.Parameter(torch.randn(d_model))
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.sigreg_weight = 0.01

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        h = self.norm(x)
        ht = h.transpose(1, 2)
        ms = 0.5 * (F.silu(self.conv3(ht)) + F.silu(self.conv5(ht))).transpose(1, 2)
        v1 = F.normalize(self.house_v1, dim=-1, eps=1e-6).to(ms.dtype)
        v2 = F.normalize(self.house_v2, dim=-1, eps=1e-6).to(ms.dtype)
        rot = ms - 2.0 * (ms * v1).sum(dim=-1, keepdim=True) * v1
        rot = rot - 2.0 * (rot * v2).sum(dim=-1, keepdim=True) * v2
        return x + 0.45 * self.out_proj(rot)
''',

    # --- 5. GEOM_3D_MOTION (is_causal=False) ---
    "geom_3d_kinematic_attn": '''
class CandidateOperator(TokenMixerContract):
    """Bidirectional joint/vertex attention with kinematic distance-preserving residual gate."""
    operator_kind = "token_mixer"
    domain_mode = "geom_3d_motion"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.kin_gate = nn.Linear(d_model, d_model, bias=True)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        H = self.n_heads
        hd = D // H
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        attn = F.scaled_dot_product_attention(
            q.view(B, T, H, hd).transpose(1, 2),
            k.view(B, T, H, hd).transpose(1, 2),
            v.view(B, T, H, hd).transpose(1, 2),
            is_causal=False,
        ).transpose(1, 2).contiguous().view(B, T, D)
        g = torch.sigmoid(self.kin_gate(h - h.mean(dim=1, keepdim=True)))
        return x + 0.45 * self.mlp(attn * g)
''',

    "geom_3d_householder_equivariant": '''
class CandidateOperator(TokenMixerContract):
    """Centroid-centered proper SO(d) Householder rotation + SwiGLU for 3D geometry & motion."""
    operator_kind = "token_mixer"
    domain_mode = "geom_3d_motion"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.house_v1 = nn.Parameter(torch.randn(d_model))
        self.house_v2 = nn.Parameter(torch.randn(d_model))
        self.swi_a = nn.Linear(d_model, d_model)
        self.swi_b = nn.Linear(d_model, d_model)
        self.sigreg_weight = 0.01

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        h = self.norm(x)
        rel = h - h.mean(dim=1, keepdim=True)
        v1 = F.normalize(self.house_v1, dim=-1, eps=1e-6).to(rel.dtype)
        v2 = F.normalize(self.house_v2, dim=-1, eps=1e-6).to(rel.dtype)
        rot = rel - 2.0 * (rel * v1).sum(dim=-1, keepdim=True) * v1
        rot = rot - 2.0 * (rot * v2).sum(dim=-1, keepdim=True) * v2
        out = F.silu(self.swi_a(rot)) * self.swi_b(rot)
        return x + 0.4 * out
''',

    # --- 6. STRUCTURED_GEN (is_causal=True: exact 0.0 causal leak) ---
    "structured_grammar_stack_gru": '''
class CandidateOperator(TokenMixerContract):
    """Strictly-causal GRU with prefix grammar-stack depth summary for SVG/UI/code syntax."""
    operator_kind = "token_mixer"
    domain_mode = "structured_gen"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.gru = nn.GRU(d_model, d_model, batch_first=True)
        self.stack_proj = nn.Linear(d_model, d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        g, _ = self.gru(h)
        steps = torch.arange(1, T + 1, device=x.device, dtype=h.dtype).view(1, T, 1)
        stack_ctx = torch.cumsum(g, dim=1) / steps
        gate = torch.sigmoid(self.stack_proj(stack_ctx))
        return x + 0.45 * self.out_proj(g * gate)
''',

    "structured_householder_causal_attn": '''
class CandidateOperator(TokenMixerContract):
    """Strictly-causal multi-head SDPA + Householder rotation + SwiGLU for structured token syntax."""
    operator_kind = "token_mixer"
    domain_mode = "structured_gen"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.house_v1 = nn.Parameter(torch.randn(d_model))
        self.house_v2 = nn.Parameter(torch.randn(d_model))
        self.swi_a = nn.Linear(d_model, d_model)
        self.swi_b = nn.Linear(d_model, d_model)
        self.sigreg_weight = 0.01

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        H = self.n_heads
        hd = D // H
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        attn = F.scaled_dot_product_attention(
            q.view(B, T, H, hd).transpose(1, 2),
            k.view(B, T, H, hd).transpose(1, 2),
            v.view(B, T, H, hd).transpose(1, 2),
            is_causal=True,
        ).transpose(1, 2).contiguous().view(B, T, D)
        v1 = F.normalize(self.house_v1, dim=-1, eps=1e-6).to(attn.dtype)
        v2 = F.normalize(self.house_v2, dim=-1, eps=1e-6).to(attn.dtype)
        rot = attn - 2.0 * (attn * v1).sum(dim=-1, keepdim=True) * v1
        rot = rot - 2.0 * (rot * v2).sum(dim=-1, keepdim=True) * v2
        out = F.silu(self.swi_a(rot)) * self.swi_b(rot)
        return x + 0.4 * out
''',

    # --- 7. BIO_MATERIALS_GEN (is_causal=False) ---
    "bio_se3_radial_mpnn": '''
class CandidateOperator(TokenMixerContract):
    """Pairwise cosine-radial message passing + SwiGLU update for 3D molecular/crystal flow."""
    operator_kind = "token_mixer"
    domain_mode = "bio_materials_gen"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.swi_a = nn.Linear(d_model, d_model)
        self.swi_b = nn.Linear(d_model, d_model)

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        h = self.norm(x)
        q = F.normalize(self.q_proj(h), dim=-1, eps=1e-6)
        k = F.normalize(self.k_proj(h), dim=-1, eps=1e-6)
        v = self.v_proj(h)
        w = torch.softmax((q @ k.transpose(1, 2)) * 4.0, dim=-1)
        msg = w @ v
        out = F.silu(self.swi_a(msg)) * self.swi_b(msg)
        return x + 0.45 * out
''',

    "bio_householder_crystal_mixer": '''
class CandidateOperator(TokenMixerContract):
    """Proper Householder SO(d) rotation + mean/max lattice invariant pooling for crystals & molecules."""
    operator_kind = "token_mixer"
    domain_mode = "bio_materials_gen"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.house_v1 = nn.Parameter(torch.randn(d_model))
        self.house_v2 = nn.Parameter(torch.randn(d_model))
        self.lat_proj = nn.Linear(2 * d_model, d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.sigreg_weight = 0.01

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        h = self.norm(x)
        v1 = F.normalize(self.house_v1, dim=-1, eps=1e-6).to(h.dtype)
        v2 = F.normalize(self.house_v2, dim=-1, eps=1e-6).to(h.dtype)
        rot = h - 2.0 * (h * v1).sum(dim=-1, keepdim=True) * v1
        rot = rot - 2.0 * (rot * v2).sum(dim=-1, keepdim=True) * v2
        inv = F.silu(self.lat_proj(torch.cat([h.mean(dim=1, keepdim=True).expand_as(h), h.amax(dim=1, keepdim=True).expand_as(h)], dim=-1)))
        return x + 0.35 * inv + 0.35 * self.mlp(rot)
''',

    # --- 8. VLA_ACTION_GEN (is_causal=True: exact 0.0 causal leak) ---
    "vla_action_chunk_gru_flow": '''
class CandidateOperator(TokenMixerContract):
    """Strictly-causal 50Hz VLA action-chunk GRU with velocity-smoothing step diff and tanh residual."""
    operator_kind = "token_mixer"
    domain_mode = "vla_action_gen"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.gru = nn.GRU(d_model, d_model, batch_first=True)
        self.vel_proj = nn.Linear(d_model, d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        h = self.norm(x)
        g, _ = self.gru(h)
        g_prev = F.pad(g[:, :-1, :], (0, 0, 1, 0), value=0.0)
        vel = torch.tanh(self.vel_proj(g - g_prev))
        return x + 0.4 * self.out_proj(g + 0.25 * vel)
''',

    "vla_householder_proprio_conv": '''
class CandidateOperator(TokenMixerContract):
    """Causal proprioceptive depthwise conv + Householder SO(d) rotation + SwiGLU for VLA chunks."""
    operator_kind = "token_mixer"
    domain_mode = "vla_action_gen"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model)
        self.house_v1 = nn.Parameter(torch.randn(d_model))
        self.house_v2 = nn.Parameter(torch.randn(d_model))
        self.swi_a = nn.Linear(d_model, d_model)
        self.swi_b = nn.Linear(d_model, d_model)
        self.sigreg_weight = 0.01

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        h = self.norm(x)
        c = F.silu(self.conv(F.pad(h.transpose(1, 2), (3, 0))).transpose(1, 2))
        v1 = F.normalize(self.house_v1, dim=-1, eps=1e-6).to(c.dtype)
        v2 = F.normalize(self.house_v2, dim=-1, eps=1e-6).to(c.dtype)
        rot = c - 2.0 * (c * v1).sum(dim=-1, keepdim=True) * v1
        rot = rot - 2.0 * (rot * v2).sum(dim=-1, keepdim=True) * v2
        out = F.silu(self.swi_a(rot)) * self.swi_b(rot)
        return x + 0.4 * out
''',

    # --- 9. TABULAR_SYNTH_GEN (is_causal=False) ---
    "tabular_copula_feature_attn": '''
class CandidateOperator(TokenMixerContract):
    """Bidirectional column-interaction SDPA + gated mixed-type residual MLP for synthetic tables."""
    operator_kind = "token_mixer"
    domain_mode = "tabular_synth_gen"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.col_gate = nn.Linear(d_model, d_model, bias=True)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        H = self.n_heads
        hd = D // H
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        attn = F.scaled_dot_product_attention(
            q.view(B, T, H, hd).transpose(1, 2),
            k.view(B, T, H, hd).transpose(1, 2),
            v.view(B, T, H, hd).transpose(1, 2),
            is_causal=False,
        ).transpose(1, 2).contiguous().view(B, T, D)
        g = torch.sigmoid(self.col_gate(h))
        return x + 0.45 * self.mlp(attn * g)
''',

    "tabular_frontier_olora_householder_sandwich": '''
class CandidateOperator(TokenMixerContract):
    """Frontier tabular mixer: column SDPA + Householder + zero-init oLoRA + clamped SwiGLU + sandwich norm."""
    operator_kind = "token_mixer"
    domain_mode = "tabular_synth_gen"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.pre_norm = nn.LayerNorm(d_model)
        self.post_proj_norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.col_gate = nn.Linear(d_model, d_model, bias=True)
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
        gated = attn * torch.sigmoid(self.col_gate(h))
        u = F.normalize(self.house_v, dim=-1, eps=1e-6).to(gated.dtype)
        reflected = gated - 2.0 * (gated * u).sum(dim=-1, keepdim=True) * u
        mixed = gated + self.house_alpha * (reflected - gated) + self.ora_up(F.mish(self.ora_down(gated)))
        swi = F.silu(self.swi_gate(mixed).clamp(-10.0, 10.0)) * self.swi_up(mixed).clamp(-10.0, 10.0)
        return x + 0.45 * self.post_proj_norm(self.out_proj(swi))
''',

    "tabular_householder_dp_mixer": '''
class CandidateOperator(TokenMixerContract):
    """Householder orthogonal column decorrelation + bounded DP-friendly tanh clipping + global mean."""
    operator_kind = "token_mixer"
    domain_mode = "tabular_synth_gen"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.house_v1 = nn.Parameter(torch.randn(d_model))
        self.house_v2 = nn.Parameter(torch.randn(d_model))
        self.ctx_proj = nn.Linear(d_model, d_model, bias=True)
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
        bounded = torch.tanh(rot) + 0.25 * F.silu(self.ctx_proj(h.mean(dim=1, keepdim=True)))
        return x + 0.4 * self.out_proj(bounded)
''',

    # --- 10. GENOMIC_SEQ (is_causal=False: reverse-strand symmetry) ---
    "genomic_rc_hyena_conv": '''
class CandidateOperator(TokenMixerContract):
    """Reverse-complement-symmetric multi-scale dilated depthwise Conv1d with gated SwiGLU readout."""
    operator_kind = "token_mixer"
    domain_mode = "genomic_seq"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.conv3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.conv7 = nn.Conv1d(d_model, d_model, kernel_size=7, dilation=2, padding=6, groups=d_model)
        self.swi_a = nn.Linear(d_model, d_model)
        self.swi_b = nn.Linear(d_model, d_model)

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        h = self.norm(x)
        ht = h.transpose(1, 2)
        c3 = self.conv3(ht)
        c7 = self.conv7(ht)
        # Reverse-strand symmetry: average forward and flipped-back conv
        c3_flip = torch.flip(self.conv3(torch.flip(ht, dims=[2])), dims=[2])
        c7_flip = torch.flip(self.conv7(torch.flip(ht, dims=[2])), dims=[2])
        conv_out = 0.5 * (c3 + c7 + 0.3 * (c3_flip + c7_flip)).transpose(1, 2)
        out = F.silu(self.swi_a(conv_out)) * self.swi_b(conv_out)
        return x + 0.4 * out
''',

    "genomic_householder_long_motif": '''
class CandidateOperator(TokenMixerContract):
    """Bidirectional SDPA + 2-reflection Householder orthogonal codon rotation + global-motif pooling."""
    operator_kind = "token_mixer"
    domain_mode = "genomic_seq"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.house_v1 = nn.Parameter(torch.randn(d_model))
        self.house_v2 = nn.Parameter(torch.randn(d_model))
        self.motif_proj = nn.Linear(d_model, d_model, bias=True)
        self.sigreg_weight = 0.01

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        H = self.n_heads
        hd = D // H
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        attn = F.scaled_dot_product_attention(
            q.view(B, T, H, hd).transpose(1, 2),
            k.view(B, T, H, hd).transpose(1, 2),
            v.view(B, T, H, hd).transpose(1, 2),
            is_causal=False,
        ).transpose(1, 2).contiguous().view(B, T, D)
        v1 = F.normalize(self.house_v1, dim=-1, eps=1e-6).to(attn.dtype)
        v2 = F.normalize(self.house_v2, dim=-1, eps=1e-6).to(attn.dtype)
        rot = attn - 2.0 * (attn * v1).sum(dim=-1, keepdim=True) * v1
        rot = rot - 2.0 * (rot * v2).sum(dim=-1, keepdim=True) * v2
        motif = F.silu(self.motif_proj(h.mean(dim=1, keepdim=True)))
        return x + 0.4 * rot + 0.15 * motif
''',

    # --- 11. HUMAN_TOM (is_causal=True: exact 0.0 causal leak) ---
    "human_tom_belief_intent_gru": '''
class CandidateOperator(TokenMixerContract):
    """Dual belief-state GRU and intent-state GRU with strictly-causal prefix empathy/incentive summary."""
    operator_kind = "token_mixer"
    domain_mode = "human_tom"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.belief_gru = nn.GRU(d_model, d_model, batch_first=True)
        self.intent_gru = nn.GRU(d_model, d_model, batch_first=True)
        self.empathy_gate = nn.Linear(1, d_model, bias=True)
        self.swi_a = nn.Linear(d_model, d_model)
        self.swi_b = nn.Linear(d_model, d_model)

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        h_belief, _ = self.belief_gru(h)
        h_intent, _ = self.intent_gru(h + 0.3 * h_belief)
        # Strictly-causal prefix empathy summary via cumsum
        steps = torch.arange(1, T + 1, device=x.device, dtype=h.dtype).view(1, T, 1)
        empathy = torch.cumsum(h_intent, dim=1) / steps
        gate = torch.sigmoid(self.empathy_gate((h - h_belief).norm(dim=-1, keepdim=True)))
        out = F.silu(self.swi_a(h_intent)) * self.swi_b(h_intent) * gate
        return x + 0.4 * out + 0.1 * empathy
''',

    "human_tom_householder_social_attn": '''
class CandidateOperator(TokenMixerContract):
    """Strictly-causal multi-head SDPA + 2-reflection Householder mental-state rotation + causal surprise-shift gate."""
    operator_kind = "token_mixer"
    domain_mode = "human_tom"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.house_v1 = nn.Parameter(torch.randn(d_model))
        self.house_v2 = nn.Parameter(torch.randn(d_model))
        self.surprise_proj = nn.Linear(1, d_model, bias=True)
        self.sigreg_weight = 0.01

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        H = self.n_heads
        hd = D // H
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        attn = F.scaled_dot_product_attention(
            q.view(B, T, H, hd).transpose(1, 2),
            k.view(B, T, H, hd).transpose(1, 2),
            v.view(B, T, H, hd).transpose(1, 2),
            is_causal=True,
        ).transpose(1, 2).contiguous().view(B, T, D)
        v1 = F.normalize(self.house_v1, dim=-1, eps=1e-6).to(attn.dtype)
        v2 = F.normalize(self.house_v2, dim=-1, eps=1e-6).to(attn.dtype)
        rot = attn - 2.0 * (attn * v1).sum(dim=-1, keepdim=True) * v1
        rot = rot - 2.0 * (rot * v2).sum(dim=-1, keepdim=True) * v2
        # Causal surprise-shift: compare current vs previous hidden state
        h_prev = F.pad(h[:, :-1, :], (0, 0, 1, 0), value=0.0)
        surprise = (h - h_prev).norm(dim=-1, keepdim=True)
        shift_gate = torch.sigmoid(self.surprise_proj(surprise))
        return x + 0.4 * rot * shift_gate
''',

    # --- 12. PHYSIO_ODE (is_causal=True: exact 0.0 causal leak) ---
    "physio_stoichiometric_ode_gru": '''
class CandidateOperator(TokenMixerContract):
    """Strictly-causal GRU + semi-implicit homeostatic damping + skew-symmetric flux exchange."""
    operator_kind = "token_mixer"
    domain_mode = "physio_ode"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.gru = nn.GRU(d_model, d_model, batch_first=True)
        self.setpoint = nn.Parameter(torch.zeros(d_model))
        self.decay_proj = nn.Linear(d_model, d_model, bias=True)
        self.flux_w = nn.Parameter(torch.zeros(d_model, d_model))
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        g, _ = self.gru(h)
        decay = F.softplus(self.decay_proj(h)) * 0.15
        damped = g / (1.0 + decay) + (decay / (1.0 + decay)) * self.setpoint.unsqueeze(0).unsqueeze(0)
        M = 0.5 * (self.flux_w - self.flux_w.t())
        flux = damped @ M
        return x + 0.4 * self.out_proj(damped + flux)
''',

    "physio_householder_homeostasis": '''
class CandidateOperator(TokenMixerContract):
    """Strictly-causal GRU + 2-reflection Householder orthogonal compartment rotation + positivity-preserving softplus flux gate."""
    operator_kind = "token_mixer"
    domain_mode = "physio_ode"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.gru = nn.GRU(d_model, d_model, batch_first=True)
        self.house_v1 = nn.Parameter(torch.randn(d_model))
        self.house_v2 = nn.Parameter(torch.randn(d_model))
        self.flux_proj = nn.Linear(d_model, d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.sigreg_weight = 0.01

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        g, _ = self.gru(h)
        v1 = F.normalize(self.house_v1, dim=-1, eps=1e-6).to(g.dtype)
        v2 = F.normalize(self.house_v2, dim=-1, eps=1e-6).to(g.dtype)
        rot = g - 2.0 * (g * v1).sum(dim=-1, keepdim=True) * v1
        rot = rot - 2.0 * (rot * v2).sum(dim=-1, keepdim=True) * v2
        flux_raw = F.softplus(self.flux_proj(h))
        flux_gate = flux_raw / (1.0 + flux_raw)
        return x + 0.4 * self.out_proj(rot * flux_gate)
''',

    # --- 13. NEURO_SPIKING (is_causal=True: exact 0.0 causal leak) ---
    "neuro_lif_surrogate_snn": '''
class CandidateOperator(TokenMixerContract):
    """Strictly-causal Leaky Integrate-and-Fire temporal loop with straight-through surrogate spike gradient."""
    operator_kind = "token_mixer"
    domain_mode = "neuro_spiking"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.syn_in = nn.Linear(d_model, d_model, bias=True)
        self.syn_out = nn.Linear(d_model, d_model, bias=False)
        self.log_beta = nn.Parameter(torch.zeros(d_model))
        self.log_thresh = nn.Parameter(torch.zeros(d_model))

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        beta = torch.sigmoid(self.log_beta)
        thresh = F.softplus(self.log_thresh) + 0.2
        v = torch.zeros(B, D, device=x.device, dtype=x.dtype)
        spks = []
        for t in range(T):
            v = beta * v + self.syn_in(h[:, t, :])
            raw = v - thresh
            sg = torch.sigmoid(4.0 * raw)
            spk = (raw > 0).to(x.dtype) + sg - sg.detach()
            v = v - spk * thresh
            spks.append(spk)
        spk_stack = torch.stack(spks, dim=1)
        return x + 0.4 * self.syn_out(spk_stack)
''',

    "neuro_oscillatory_householder_snn": '''
class CandidateOperator(TokenMixerContract):
    """Left-padded causal depthwise Conv1d oscillatory filterbank + 2-reflection Householder dendritic rotation + straight-through surrogate spike gate."""
    operator_kind = "token_mixer"
    domain_mode = "neuro_spiking"
    is_causal = True

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.dw_conv = nn.Conv1d(d_model, d_model, kernel_size=5, groups=d_model)
        self.house_v1 = nn.Parameter(torch.randn(d_model))
        self.house_v2 = nn.Parameter(torch.randn(d_model))
        self.spk_gate = nn.Linear(d_model, d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.sigreg_weight = 0.01

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        c = F.silu(self.dw_conv(F.pad(h.transpose(1, 2), (4, 0))).transpose(1, 2))
        v1 = F.normalize(self.house_v1, dim=-1, eps=1e-6).to(c.dtype)
        v2 = F.normalize(self.house_v2, dim=-1, eps=1e-6).to(c.dtype)
        rot = c - 2.0 * (c * v1).sum(dim=-1, keepdim=True) * v1
        rot = rot - 2.0 * (rot * v2).sum(dim=-1, keepdim=True) * v2
        g = self.spk_gate(rot)
        sg = torch.sigmoid(4.0 * g)
        spk = (g > 0).to(x.dtype) + sg - sg.detach()
        return x + 0.4 * self.out_proj(spk)
''',

    # --- 14. VIRTUAL_CELL (is_causal=False) ---
    "cell_ot_perturbation_set_attn": '''
class CandidateOperator(TokenMixerContract):
    """Permutation-equivariant bidirectional SDPA + global niche AdaLN modulation + SwiGLU count-transport residual."""
    operator_kind = "token_mixer"
    domain_mode = "virtual_cell"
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
        shift, scale, gate = self.adaln(h.mean(dim=1, keepdim=True)).chunk(3, dim=-1)
        h_mod = h * (1.0 + 0.5 * torch.tanh(scale)) + 0.5 * shift
        H = self.n_heads
        hd = D // H
        q, k, v = self.qkv(h_mod).chunk(3, dim=-1)
        attn = F.scaled_dot_product_attention(
            q.view(B, T, H, hd).transpose(1, 2),
            k.view(B, T, H, hd).transpose(1, 2),
            v.view(B, T, H, hd).transpose(1, 2),
            is_causal=False,
        ).transpose(1, 2).contiguous().view(B, T, D)
        out = F.silu(self.gate_proj(attn)) * attn
        return x + 0.45 * (0.5 + 0.5 * torch.tanh(gate)) * self.out_proj(out)
''',

    "cell_householder_simplex_mixer": '''
class CandidateOperator(TokenMixerContract):
    """Global mean/max niche-context pooling + 2-reflection Householder orthogonal gene-module rotation + residual MLP."""
    operator_kind = "token_mixer"
    domain_mode = "virtual_cell"
    is_causal = False

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.house_v1 = nn.Parameter(torch.randn(d_model))
        self.house_v2 = nn.Parameter(torch.randn(d_model))
        self.ctx_proj = nn.Linear(2 * d_model, d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.sigreg_weight = 0.01

    def kv_bytes_per_token(self) -> int:
        return self.d_model * 2

    def forward(self, x):
        h = self.norm(x)
        v1 = F.normalize(self.house_v1, dim=-1, eps=1e-6).to(h.dtype)
        v2 = F.normalize(self.house_v2, dim=-1, eps=1e-6).to(h.dtype)
        rot = h - 2.0 * (h * v1).sum(dim=-1, keepdim=True) * v1
        rot = rot - 2.0 * (rot * v2).sum(dim=-1, keepdim=True) * v2
        niche = F.silu(self.ctx_proj(torch.cat([h.mean(dim=1, keepdim=True).expand_as(h), h.amax(dim=1, keepdim=True).expand_as(h)], dim=-1)))
        return x + 0.35 * niche + 0.35 * self.mlp(rot)
''',
}


# ---------------------------------------------------------------------------
# Frozen-Pretrained Weight-Graft Transfer Probe
# ---------------------------------------------------------------------------

class _FrozenBaseNet(nn.Module):
    """Lightweight frozen 'pretrained' base checkpoint for zero-start weight-graft transfer tests."""

    def __init__(self, d_model: int):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_model)
        self.fc2 = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, d_model)

    def forward_hidden(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x + 0.4 * self.fc2(F.silu(self.fc1(x))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_hidden(x))


_PRETRAINED_BASE_CACHE: Dict[Tuple[str, int], Tuple[_FrozenBaseNet, torch.Tensor, torch.Tensor]] = {}


def _get_frozen_pretrained_base(device: torch.device, d_model: int) -> Tuple[_FrozenBaseNet, torch.Tensor, torch.Tensor]:
    key = (str(device), d_model)
    if key in _PRETRAINED_BASE_CACHE:
        return _PRETRAINED_BASE_CACHE[key]

    gen = torch.Generator(device="cpu").manual_seed(202612)
    w_base = (torch.randn(d_model, d_model, generator=gen) / math.sqrt(d_model)).to(device)
    w_shift = (torch.randn(d_model, d_model, generator=gen) / math.sqrt(d_model)).to(device)

    torch.manual_seed(202612)
    base = _FrozenBaseNet(d_model).to(device)
    opt = torch.optim.AdamW(base.parameters(), lr=5e-3)
    base.train()
    for _ in range(20):
        x = torch.randn(16, 8, d_model, generator=gen).to(device)
        y = torch.sin(x @ w_base)
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(base(x), y)
        loss.backward()
        opt.step()

    base.eval()
    for p in base.parameters():
        p.requires_grad_(False)
    _PRETRAINED_BASE_CACHE[key] = (base, w_base, w_shift)
    return base, w_base, w_shift


def eval_weight_graft_transfer(
    op_cls: Any,
    device: torch.device,
    d_model: int = 64,
    n_heads: int = 4,
    steps: int = 8,
    seed: int = 42,
) -> Dict[str, float]:
    """Graft candidate operator onto a frozen pretrained base with a zero-init gate.

    Measures:
      - graft_drift: max abs output delta vs frozen pretrained base at step 0 (~0.0)
      - graft_gain:  relative MSE reduction on a shifted downstream task after `steps`
                     adaptation steps with 100% of pretrained base weights frozen.
    """
    base, w_base, w_shift = _get_frozen_pretrained_base(device, d_model)
    torch.manual_seed(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed + 505)

    op = op_cls(d_model=d_model, n_heads=n_heads).to(device)
    alpha = nn.Parameter(torch.zeros(1, device=device))

    x_val = torch.randn(16, 8, d_model, generator=gen).to(device)
    y_shift_val = torch.sin(x_val @ w_base) + 0.55 * torch.cos(x_val @ w_shift)

    # Zero-shot preservation check (step 0)
    op.eval()
    with torch.no_grad():
        h_val = base.forward_hidden(x_val)
        y_frozen = base.head(h_val)
        try:
            op_val = op(h_val)
        except TypeError:
            return {"graft_drift": 0.0, "graft_gain": 0.0}
        y_init = base.head(h_val + alpha * (op_val - h_val))
        graft_drift = float((y_init - y_frozen).abs().max().item())
        loss_frozen = float(F.mse_loss(y_frozen, y_shift_val).item())

    # Rapid adaptation of ONLY the grafted operator + gate (pretrained base frozen!)
    opt = torch.optim.AdamW(list(op.parameters()) + [alpha], lr=8e-3)
    op.train()
    for _ in range(steps):
        x_tr = torch.randn(16, 8, d_model, generator=gen).to(device)
        y_tr = torch.sin(x_tr @ w_base) + 0.55 * torch.cos(x_tr @ w_shift)
        with torch.no_grad():
            h_tr = base.forward_hidden(x_tr)
        opt.zero_grad(set_to_none=True)
        h_graft = h_tr + alpha * (op(h_tr) - h_tr)
        pred = base.head(h_graft)
        loss = F.mse_loss(pred, y_tr)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(op.parameters()) + [alpha], 1.0)
        opt.step()

    op.eval()
    with torch.no_grad():
        h_val = base.forward_hidden(x_val)
        y_grafted = base.head(h_val + alpha * (op(h_val) - h_val))
        loss_grafted = float(F.mse_loss(y_grafted, y_shift_val).item())

    graft_gain = max(0.0, min(1.0, (loss_frozen - loss_grafted) / max(1e-6, loss_frozen)))
    return {
        "graft_drift": round(graft_drift, 6),
        "graft_gain": round(graft_gain, 4),
    }


# ---------------------------------------------------------------------------
# Shared Mini Generative Backbone & Helper Metrics
# ---------------------------------------------------------------------------

class MiniGenBackbone(nn.Module):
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


def _corr(a: torch.Tensor, b: torch.Tensor) -> float:
    a0 = a.float().reshape(-1)
    b0 = b.float().reshape(-1)
    a0 = a0 - a0.mean()
    b0 = b0 - b0.mean()
    denom = a0.norm() * b0.norm()
    if float(denom.item()) < 1e-8:
        return 0.0
    return float(((a0 * b0).sum() / denom).clamp(-1.0, 1.0).item())


# ---------------------------------------------------------------------------
# Deterministic Generative Domain Batch Generators
# ---------------------------------------------------------------------------

def _make_speech_duplex_batch(
    batch_size: int, seq_len: int, gen: torch.Generator, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dual listen/speak audio frames [B, T, 12] -> next agent speech [B, T, 6] + barge-in mask [B, T]."""
    t_ax = torch.linspace(0.0, 2.0 * math.pi, seq_len).view(1, seq_len, 1)
    user_active = (torch.rand(batch_size, seq_len, 1, generator=gen) > 0.65).float()
    user_sig = user_active * (0.8 * torch.sin(3.0 * t_ax + torch.randn(batch_size, 1, 6, generator=gen)))
    agent_base = 0.7 * torch.cos(2.0 * t_ax + torch.randn(batch_size, 1, 6, generator=gen))
    # Target agent output ducks to 0.15x whenever user barges in!
    duck_factor = 1.0 - 0.85 * user_active
    target_agent = agent_base * duck_factor
    prev_agent = F.pad(target_agent[:, :-1, :], (0, 0, 1, 0), value=0.0)
    x = torch.cat([user_sig, prev_agent], dim=-1)  # [B, T, 12]
    return x.to(device), target_agent.to(device), user_active.squeeze(-1).to(device)


def _make_flow_signal(
    domain: str, batch_size: int, seq_len: int, gen: torch.Generator, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Returns (clean target x0 [B, T, C_sig], conditioning cond [B, T, C_cond] or empty)."""
    if domain == "image_2d_dit":
        # 4x4 spatial grid (T=16), 8-dim smooth spatial patch signal
        T = 16
        gx = torch.arange(4, dtype=torch.float32).repeat(4).view(1, T, 1) / 3.0
        gy = torch.arange(4, dtype=torch.float32).repeat_interleave(4).view(1, T, 1) / 3.0
        w = torch.randn(batch_size, 1, 8, generator=gen) * 0.6
        b = torch.randn(batch_size, 1, 8, generator=gen) * 0.4
        x0 = torch.sin(math.pi * (gx * w + gy * b)) + 0.25 * torch.cos(2.0 * math.pi * gx + b)
        return x0.to(device), torch.zeros(batch_size, T, 0, device=device)

    if domain == "sensory_gbuffer_dit":
        # 4x4 spatial grid (T=16), 8-dim AxonGFX G-buffer cond: [albedo(3), normal(2), depth(1), mat_id(1), motion(1)]
        T = 16
        gx = torch.arange(4, dtype=torch.float32).repeat(4).view(1, T, 1) / 3.0
        gy = torch.arange(4, dtype=torch.float32).repeat_interleave(4).view(1, T, 1) / 3.0
        albedo = torch.randn(batch_size, T, 3, generator=gen) * 0.5
        normal = F.normalize(torch.randn(batch_size, T, 2, generator=gen), dim=-1, eps=1e-5)
        depth = torch.clamp(0.2 + 0.6 * gy + 0.2 * torch.randn(batch_size, T, 1, generator=gen), 0.0, 1.0)
        mat_id = ((gx > 0.45).float() * 2.0 - 1.0).expand(batch_size, T, 1)  # crisp matte (-1) vs specular (+1) semantic boundary
        motion = 0.2 * torch.randn(batch_size, 1, 1, generator=gen).expand(batch_size, T, 1)
        cond = torch.cat([albedo, normal, depth, mat_id, motion], dim=-1)  # [B, 16, 8]
        # Physically lit PBR target respecting depth edges, normal shading, and material_id boundary
        lit_rgb = albedo * (0.65 + 0.35 * normal[:, :, :1]) + 0.20 * mat_id * torch.cos(math.pi * depth)
        edge_term = 0.35 * (depth - torch.roll(depth, shifts=1, dims=1))
        x0 = torch.cat([lit_rgb, normal * (1.0 - 0.3 * depth), depth + edge_term, mat_id * 0.5, motion * 0.8], dim=-1)
        return x0.to(device), cond.to(device)

    if domain == "video_av_dit":
        # 4 frames x 4 spatial/audio tokens (T=16): 8 video + 4 frame-locked audio = 12
        T = 16
        fr = torch.arange(4, dtype=torch.float32).repeat_interleave(4).view(1, T, 1) / 3.0
        sp = torch.arange(4, dtype=torch.float32).repeat(4).view(1, T, 1) / 3.0
        z_vid = torch.randn(batch_size, 1, 8, generator=gen) * 0.6
        vid = torch.sin(2.0 * math.pi * fr + sp * z_vid)
        # Audio strictly coupled to video energy per frame (AV-sync!)
        aud_base = vid[:, :, :4] * 0.7 + 0.3 * torch.cos(3.0 * math.pi * fr)
        x0 = torch.cat([vid, aud_base], dim=-1)  # [B, 16, 12]
        return x0.to(device), torch.zeros(batch_size, T, 0, device=device)

    if domain == "music_sfx":
        # T=16 temporal steps, 8 multi-stem harmonic channels + 4 beat/onset cond
        T = 16
        pos = torch.arange(T, dtype=torch.float32).view(1, T, 1)
        beat = ((pos % 4 == 0).float()).expand(batch_size, T, 1)
        chord = torch.randn(batch_size, 1, 3, generator=gen).expand(batch_size, T, 3)
        cond = torch.cat([beat, chord], dim=-1)  # [B, 16, 4]
        harm = torch.sin(pos * 0.5 + chord[:, :, :1]) * (0.5 + 0.5 * beat)
        stem = harm.expand(batch_size, T, 8) + 0.3 * torch.cos(pos * 0.25 + torch.randn(batch_size, 1, 8, generator=gen))
        return stem.to(device), cond.to(device)

    if domain == "geom_3d_motion":
        # T=12 articulated chain joints in 3D: fixed bone length ~0.5 along chain
        T = 12
        angles = torch.randn(batch_size, T, 2, generator=gen) * 0.5
        dx = 0.5 * torch.cos(angles[:, :, 0:1]) * torch.cos(angles[:, :, 1:2])
        dy = 0.5 * torch.sin(angles[:, :, 0:1]) * torch.cos(angles[:, :, 1:2])
        dz = 0.5 * torch.sin(angles[:, :, 1:2])
        xyz = torch.cumsum(torch.cat([dx, dy, dz], dim=-1), dim=1)  # [B, 12, 3]
        goal = xyz[:, -1:, :].expand(batch_size, T, 3)
        idx_f = (torch.arange(T, dtype=torch.float32) / T).view(1, T, 1).expand(batch_size, T, 3)
        cond = torch.cat([goal, idx_f], dim=-1)  # [B, 12, 6]
        return xyz.to(device), cond.to(device)

    if domain == "bio_materials_gen":
        # T=10 atoms on a perturbed ring/lattice with target neighbor distance ~1.0
        T = 10
        theta = (torch.arange(T, dtype=torch.float32) * (2.0 * math.pi / T)).view(1, T, 1)
        rad = 1.6 + 0.15 * torch.randn(batch_size, 1, 1, generator=gen)
        x_c = rad * torch.cos(theta)
        y_c = rad * torch.sin(theta)
        z_c = 0.2 * torch.sin(2.0 * theta + torch.randn(batch_size, 1, 1, generator=gen))
        xyz = torch.cat([x_c, y_c, z_c], dim=-1)  # [B, 10, 3]
        atom_feat = torch.randn(batch_size, T, 6, generator=gen) * 0.5
        return xyz.to(device), atom_feat.to(device)

    if domain == "vla_action_gen":
        # T=12 smooth 50Hz 6-DOF robot action chunk conditioned on 6-dim proprio/goal
        T = 12
        proprio = torch.randn(batch_size, 1, 6, generator=gen) * 0.6
        tau = torch.linspace(0.0, 1.0, T).view(1, T, 1)
        # Smooth cubic-like trajectory from 0 -> proprio
        smooth_s = 3.0 * tau.pow(2) - 2.0 * tau.pow(3)
        actions = proprio * smooth_s + 0.1 * torch.sin(math.pi * tau) * torch.roll(proprio, 1, dims=-1)
        cond = proprio.expand(batch_size, T, 6)
        return actions.to(device), cond.to(device)

    # tabular_synth_gen: T=8 correlated columns, 4-dim per-column value + 4-dim col-id embedding
    T = 8
    latent = torch.randn(batch_size, 1, 4, generator=gen)
    col_id = torch.linspace(-1.0, 1.0, T).view(1, T, 1).expand(batch_size, T, 4)
    vals = torch.tanh(latent * (0.6 + 0.4 * col_id) + 0.2 * torch.roll(latent, 1, dims=-1))
    return vals.to(device), col_id.to(device)


def _make_structured_gen_batch(
    batch_size: int, seq_len: int, gen: torch.Generator, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Balanced-bracket & schema-valid token sequences (vocab=32): 0='(', 1=')', 2='[', 3=']', 4..31=payload."""
    V = 32
    toks = torch.zeros(batch_size, seq_len + 1, dtype=torch.long)
    for b in range(batch_size):
        stack: List[int] = []
        seq_b: List[int] = []
        for t in range(seq_len + 1):
            rem = (seq_len + 1) - t
            if stack and rem <= len(stack):
                tok = stack.pop()
            elif len(stack) < 3 and int(torch.randint(0, 3, (1,), generator=gen).item()) == 0 and rem > len(stack) + 1:
                if int(torch.randint(0, 2, (1,), generator=gen).item()) == 0:
                    tok = 0
                    stack.append(1)
                else:
                    tok = 2
                    stack.append(3)
            elif stack and int(torch.randint(0, 3, (1,), generator=gen).item()) == 0:
                tok = stack.pop()
            else:
                tok = 4 + (t % 8) + int(torch.randint(0, 4, (1,), generator=gen).item()) * 4
                tok = min(V - 1, tok)
            seq_b.append(tok)
        toks[b] = torch.tensor(seq_b, dtype=torch.long)
    x_oh = F.one_hot(toks[:, :-1], num_classes=V).float().to(device)
    y = toks[:, 1:].to(device)
    return x_oh, y


def _make_genomic_seq_batch(
    batch_size: int, seq_len: int = 24, gen: torch.Generator = None, device: torch.device = torch.device("cpu")
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One-hot ACGT [B, 24, 4] with long-range regulatory motifs.
    Returns (x_oh, y_reg [B,2], y_rc_flag [B])."""
    if seq_len < 24:
        seq_len = 24
    # Random 4-letter DNA sequences [B, 24] (0=A, 1=C, 2=G, 3=T)
    seqs = torch.randint(0, 4, (batch_size, seq_len), generator=gen)
    # Inject long-range promoter + enhancer motifs in 50% of sequences
    promoter_motif = torch.tensor([0, 3, 0, 3])   # "ATAT"
    enhancer_motif = torch.tensor([2, 1, 2, 1])    # "GCGC"
    for b in range(batch_size):
        if int(torch.randint(0, 2, (1,), generator=gen).item()) == 0:
            # Inject promoter near start (pos 2..5)
            seqs[b, 2:6] = promoter_motif
            # Inject enhancer near end (pos 18..21)
            seqs[b, 18:22] = enhancer_motif
        else:
            # Inject reverse complement: flip seq and swap 0<->3, 1<->2
            rc = 3 - torch.flip(seqs[b], dims=[0])
            seqs[b] = rc
            seqs[b, 2:6] = promoter_motif
            seqs[b, 18:22] = enhancer_motif
    # One-hot encode [B, 24, 4]
    x_oh = F.one_hot(seqs, num_classes=4).float().to(device)
    # Target: [regulatory_active (0/1), gc_content_ratio]
    gc_count = ((seqs == 1) | (seqs == 2)).float().sum(dim=1)
    gc_ratio = gc_count / seq_len
    reg_active = (gc_ratio > 0.4).float()
    y = torch.stack([reg_active, gc_ratio], dim=-1).to(device)
    return x_oh, y, seqs.to(device)


def _make_human_tom_batch(
    batch_size: int, seq_len: int = 16, gen: torch.Generator = None, device: torch.device = torch.device("cpu")
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Theory-of-mind social interaction sequences.
    Returns (x_obs [B, T, 10], a_next [B, T, 4] action logits, g_hidden [B, 4] latent goal)."""
    # 4 preference archetypes (softmax over goal)
    archetype = torch.randint(0, 4, (batch_size,), generator=gen)
    g_onehot = F.one_hot(archetype, num_classes=4).float()
    # Add continuous bias to break ties
    g_cont = torch.randn(batch_size, 4, generator=gen) * 0.3
    g = g_onehot + g_cont

    # Hidden belief state updates causally from partial observations
    b = torch.zeros(batch_size, 4)
    actions = torch.zeros(batch_size, seq_len, 4)

    # Observed features: 6 agent action/context + 4 noisy social cue = 10 dims
    x_obs = torch.zeros(batch_size, seq_len, 10)

    for t in range(seq_len):
        # Bounded-rational softmax policy over g and b
        logits = g + 0.5 * b + 0.3 * torch.randn(batch_size, 4, generator=gen)
        # Mid-episode belief shift at t=8
        if t == 8:
            shift = torch.randn(batch_size, 4, generator=gen) * 0.8
            b = 0.5 * b + shift
        probs = torch.softmax(logits, dim=-1)
        a = torch.multinomial(probs, 1, generator=gen).squeeze(-1)
        actions[:, t, :] = F.one_hot(a, num_classes=4).float()

        # Update belief from observed action
        b = 0.7 * b + 0.3 * F.one_hot(a, num_classes=4).float()

        # Build observed features: 6 agent action/context + 4 noisy social cues = 10 dims
        # Agent features: 4 action probs + 2 summary stats = 6
        agent_feat = torch.cat([
            probs,  # [B, 4]
            (g * probs).sum(dim=-1, keepdim=True),  # [B, 1] expected value under g
            b.norm(dim=-1, keepdim=True),  # [B, 1] belief magnitude
        ], dim=-1)  # [B, 6]
        social_cue = torch.randn(batch_size, 4, generator=gen) * 0.2 + 0.1 * b  # [B, 4]
        x_obs[:, t, :] = torch.cat([agent_feat, social_cue], dim=-1)  # [B, 10]

    return x_obs.to(device), actions.to(device), g.to(device)


def _make_physio_ode_batch(
    batch_size: int, seq_len: int = 16, gen: torch.Generator = None, device: torch.device = torch.device("cpu")
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Integrate a true positive mass-conserving 6-compartment glucose/insulin/blood/PK-PD ODE.
    Returns (x [B, T, 8], c_next [B, T, 6])."""
    # 6 compartments: glucose, insulin, blood, liver, muscle, kidney
    # 2 exogenous inputs: meal pulse, drug dose
    c = F.softplus(torch.randn(batch_size, 1, 6, generator=gen) * 0.5 + 1.0)
    xs = []
    ys = []
    for t in range(seq_len):
        meal = F.softplus(torch.randn(batch_size, 1, 1, generator=gen) * 0.3 + 0.5)
        dose = F.softplus(torch.randn(batch_size, 1, 1, generator=gen) * 0.3 + 0.5)
        u = torch.cat([meal, dose], dim=-1)  # [B, 1, 2]
        # Positive mass-conserving fluxes with strict conservation
        k_gc = 0.3 * c[:, :, 0:1]  # glucose -> compartment exchange
        k_ci = 0.2 * c[:, :, 1:2]  # insulin exchange
        k_bl = 0.25 * c[:, :, 2:3]
        k_lv = 0.15 * c[:, :, 3:4]
        k_mu = 0.1 * c[:, :, 4:5]
        # Linear clearance
        clearance = 0.05 * c
        # Strict flux conservation between compartments
        flux_in = meal * 0.1 + dose * 0.05
        flux_out = clearance
        c_next = c + 0.0625 * (flux_in.expand_as(c) + 0.1 * (k_gc + k_ci + k_bl + k_lv + k_mu).mean(dim=-1, keepdim=True).expand_as(c) - flux_out)
        c_next = F.softplus(c_next).clamp(min=1e-4)
        # Build input: 6 concentrations + 2 pulses = 8
        x_t = torch.cat([c, u], dim=-1)  # [B, 1, 8]
        xs.append(x_t)
        ys.append(c_next)
        c = c_next
    x = torch.cat(xs, dim=1)  # [B, T, 8]
    c_next_all = torch.cat(ys, dim=1)  # [B, T, 6]
    return x.to(device), c_next_all.to(device)


def _make_neuro_spiking_batch(
    batch_size: int, seq_len: int = 16, gen: torch.Generator = None, device: torch.device = torch.device("cpu")
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Simulate 8 coupled Leaky-Integrate-and-Fire cortical oscillators driven by 4 sensory rhythm channels.
    Returns (x [B, T, 12], y_spk [B, T, 8])."""
    # 8 coupled LIF oscillators with 4 sensory phase-drive channels
    beta = 0.75 * torch.ones(batch_size, 8)
    thresh = F.softplus(torch.randn(batch_size, 8, generator=gen) * 0.2 + 0.3)
    v = torch.zeros(batch_size, 8)
    xs = []
    ys = []
    # 4 sensory rhythm channels: oscillatory phase drives
    phase = torch.linspace(0.0, 2.0 * math.pi * 3.0, seq_len).view(1, seq_len, 1)
    sensory = torch.cat([
        torch.sin(phase + torch.randn(batch_size, 1, 1, generator=gen)),
        torch.cos(1.5 * phase + torch.randn(batch_size, 1, 1, generator=gen)),
        torch.sin(2.5 * phase + torch.randn(batch_size, 1, 1, generator=gen)),
        torch.cos(0.7 * phase + torch.randn(batch_size, 1, 1, generator=gen)),
    ], dim=-1)  # [B, T, 4]
    mix_w = torch.randn(4, 8, generator=gen) * 1.2
    # Feed previous spikes (not current) to avoid same-step leakage
    spk_prev = torch.zeros(batch_size, 8)
    for t in range(seq_len):
        drive = sensory[:, t, :] @ mix_w
        v = beta * v + drive + 0.05 * torch.randn(batch_size, 8, generator=gen)
        raw = v - thresh
        spk = (raw > 0).float()
        v = v - spk * thresh
        xs.append(torch.cat([spk_prev, sensory[:, t, :]], dim=-1))  # [B, 12]
        ys.append(spk)
        spk_prev = spk
    x = torch.stack(xs, dim=1)  # [B, T, 12]
    y_spk = torch.stack(ys, dim=1)  # [B, T, 8]
    return x.to(device), y_spk.to(device)


def _make_virtual_cell_batch(
    batch_size: int, seq_len: int = 12, gen: torch.Generator = None, device: torch.device = torch.device("cpu")
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate baseline sparse simplex abundances and perturbation-driven Lotka-Volterra/OT shift.
    Returns (x [B, T, 10], x_base [B, T, 6], y_post [B, T, 6])."""
    T = seq_len
    # 6 gene/microbe abundances on simplex (row sums = 1.0), sparse
    logits_base = torch.randn(batch_size, T, 6, generator=gen) * 1.5
    # Sparsify: mask small values
    sparse_mask = (torch.rand(batch_size, T, 6, generator=gen) > 0.3).float()
    logits_base = logits_base * sparse_mask
    x_base = F.softmax(logits_base, dim=-1)  # [B, T, 6], row sums = 1.0
    # 4 perturbation/drug vector drives nonlinear LV/OT shift
    pert = torch.randn(batch_size, T, 4, generator=gen) * 0.5
    # Nonlinear Lotka-Volterra / optimal-transport shift with fixed deterministic coupling
    gen_coupling = torch.Generator().manual_seed(777)
    coupling = torch.randn(4, 6, generator=gen_coupling) * 0.3
    lv_shift = torch.tanh(pert @ coupling)
    logits_post = logits_base + lv_shift * 0.5
    y_post = F.softmax(logits_post, dim=-1)  # [B, T, 6], row sums = 1.0
    # Input: 6 abundances + 4 perturbation = 10
    x = torch.cat([x_base, pert], dim=-1)  # [B, T, 10]
    return x.to(device), x_base.to(device), y_post.to(device)


# ---------------------------------------------------------------------------
# Unified 14-Domain Generative Evaluator (with Weight-Graft Transfer Probe)
# ---------------------------------------------------------------------------

def eval_operator_gen_domain(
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
    """Train & evaluate a generative CandidateOperator + Frozen-Pretrained Weight-Graft Probe."""
    if domain not in GEN_DOMAINS:
        raise ValueError(f"Unsupported generative domain: {domain!r}; expected one of {GEN_DOMAINS}")

    torch.manual_seed(seed)
    gen_tr = torch.Generator().manual_seed(seed)
    gen_va = torch.Generator().manual_seed(seed + 4242)

    dims = {
        "speech_duplex": (12, 6, seq_len, "aud/s"),
        "image_2d_dit": (9, 8, 16, "img/s"),
        "video_av_dit": (13, 12, 16, "vid/s"),
        "music_sfx": (13, 8, 16, "mus/s"),
        "geom_3d_motion": (10, 3, 12, "m3d/s"),
        "structured_gen": (32, 32, seq_len, "ast/s"),
        "bio_materials_gen": (10, 3, 10, "mol/s"),
        "vla_action_gen": (13, 6, 12, "vla/s"),
        "tabular_synth_gen": (9, 4, 8, "tab/s"),
        "genomic_seq": (4, 2, 24, "dna/s"),
        "human_tom": (10, 8, 16, "tom/s"),
        "physio_ode": (8, 6, 16, "ode/s"),
        "neuro_spiking": (12, 8, 16, "spk/s"),
        "virtual_cell": (10, 6, 12, "cel/s"),
        "sensory_gbuffer_dit": (17, 8, 16, "gbf/s"),
    }
    in_dim, out_dim, seq_tokens, speed_unit = dims[domain]
    model = MiniGenBackbone(op_cls, in_dim=in_dim, out_dim=out_dim, d_model=d_model, n_layers=n_layers, n_heads=4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    first_op = model.blocks[0]
    sigreg_w = float(getattr(first_op, "sigreg_weight", 0.0)) if sigreg_fn is not None else 0.0

    t0 = time.perf_counter()
    model.train()
    for step_idx in range(steps):
        opt.zero_grad(set_to_none=True)
        use_sr = sigreg_w > 0.0 and (step_idx % 4 == 0)
        h_sr: Optional[torch.Tensor] = None

        if domain == "speech_duplex":
            x, y, _ = _make_speech_duplex_batch(batch_size, seq_tokens, gen_tr, device)
            if use_sr:
                pred, h_sr = model(x, return_hidden=True)
            else:
                pred = model(x)
            loss = F.mse_loss(pred, y)

        elif domain == "structured_gen":
            x_oh, y = _make_structured_gen_batch(batch_size, seq_tokens, gen_tr, device)
            if use_sr:
                logits, h_sr = model(x_oh, return_hidden=True)
            else:
                logits = model(x_oh)
            loss = F.cross_entropy(logits.reshape(-1, 32), y.reshape(-1))

        elif domain == "genomic_seq":
            x_oh, y, _ = _make_genomic_seq_batch(batch_size, seq_tokens, gen_tr, device)
            if use_sr:
                pred, h_sr = model(x_oh, return_hidden=True)
            else:
                pred = model(x_oh)
            # BCE on regulatory activity + MSE on gc ratio
            pred_reg = pred[:, :, 0].mean(dim=1)
            pred_gc = pred[:, :, 1].mean(dim=1)
            loss = F.binary_cross_entropy_with_logits(pred_reg, y[:, 0]) + F.mse_loss(pred_gc, y[:, 1])

        elif domain == "human_tom":
            x_obs, a_next, g = _make_human_tom_batch(batch_size, seq_tokens, gen_tr, device)
            if use_sr:
                pred, h_sr = model(x_obs, return_hidden=True)
            else:
                pred = model(x_obs)
            # CrossEntropy on next-action logits (pred[:, :-1, :4] vs a[:, 1:])
            act_logits = pred[:, :-1, :4]
            act_targets = a_next[:, 1:].argmax(dim=-1)
            loss_act = F.cross_entropy(act_logits.reshape(-1, 4), act_targets.reshape(-1))
            # MSE on inferred goal (pred[:, :, 4:].mean vs g)
            pred_goal = pred[:, :, 4:].mean(dim=1)
            loss_goal = F.mse_loss(pred_goal, g)
            loss = loss_act + loss_goal

        elif domain == "physio_ode":
            x, c_next = _make_physio_ode_batch(batch_size, seq_tokens, gen_tr, device)
            if use_sr:
                pred, h_sr = model(x, return_hidden=True)
            else:
                pred = model(x)
            pred_pos = F.softplus(pred)
            loss = F.mse_loss(pred_pos, c_next) + 0.25 * (pred_pos.sum(dim=-1) - c_next.sum(dim=-1)).pow(2).mean()

        elif domain == "neuro_spiking":
            x, y_spk = _make_neuro_spiking_batch(batch_size, seq_tokens, gen_tr, device)
            if use_sr:
                pred, h_sr = model(x, return_hidden=True)
            else:
                pred = model(x)
            pos_weight = ((1.0 - y_spk).sum() / y_spk.sum().clamp(min=1.0)).clamp(1.0, 8.0)
            loss = F.binary_cross_entropy_with_logits(pred, y_spk, pos_weight=pos_weight)

        elif domain == "virtual_cell":
            x, x_base, y_post = _make_virtual_cell_batch(batch_size, seq_tokens, gen_tr, device)
            if use_sr:
                pred, h_sr = model(x, return_hidden=True)
            else:
                pred = model(x)
            pred_prob = F.softmax(pred, dim=-1)
            loss = F.l1_loss(pred_prob, y_post) + F.mse_loss(pred_prob - x_base, y_post - x_base)

        else:
            # Rectified-flow velocity matching for all continuous generative modalities
            x0, cond = _make_flow_signal(domain, batch_size, seq_tokens, gen_tr, device)
            eps = torch.randn(x0.shape, generator=gen_tr).to(device)
            t_val = torch.rand(batch_size, 1, 1, generator=gen_tr).to(device)
            x_t = (1.0 - t_val) * x0 + t_val * eps
            t_chan = t_val.expand(batch_size, x0.shape[1], 1)
            inp = torch.cat([x_t, cond, t_chan], dim=-1) if cond.shape[-1] > 0 else torch.cat([x_t, t_chan], dim=-1)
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
    speed = (steps * batch_size * seq_tokens) / wall_s

    # Frozen-pretrained weight-graft transfer probe!
    graft = eval_weight_graft_transfer(op_cls, device=device, d_model=min(64, d_model), n_heads=4, steps=8, seed=seed)

    # Domain evaluation
    model.eval()
    extra: Dict[str, Any] = {}
    with torch.no_grad():
        if domain == "speech_duplex":
            x, y, barge = _make_speech_duplex_batch(batch_size * 2, seq_tokens, gen_va, device)
            pred = model(x)
            mse = float(F.mse_loss(pred, y).item())
            # Barge-in ducking accuracy: predicted energy lower when user speaks
            e_pred = pred.norm(dim=-1)
            e_barge = e_pred[barge > 0.5].mean().item() if bool((barge > 0.5).any()) else 0.5
            e_quiet = e_pred[barge <= 0.5].mean().item() if bool((barge <= 0.5).any()) else 0.5
            duck_ratio = max(0.0, min(1.0, (e_quiet - e_barge) / max(1e-4, e_quiet)))
            qual = min(6.0, 1.0 / (0.1 + mse)) + duck_ratio * 2.5 + 2.5 * graft["graft_gain"]
            capability = max(0.0, min(1.0, 1.0 / (1.0 + mse)))
            primary_str = f"mse={mse:.4f} duck={duck_ratio:.2f} grft={graft['graft_gain']:.2f}"
            extra = {"mse": round(mse, 5), "duck_ratio": round(duck_ratio, 4)}

        elif domain == "structured_gen":
            x_oh, y = _make_structured_gen_batch(batch_size * 2, seq_tokens, gen_va, device)
            logits = model(x_oh)
            preds = logits.argmax(dim=-1)
            tok_acc = float((preds == y).float().mean().item())
            # Check bracket-token precision on structural tokens {0,1,2,3}
            struct_mask = y < 4
            struct_acc = float((preds[struct_mask] == y[struct_mask]).float().mean().item()) if bool(struct_mask.any()) else tok_acc
            qual = tok_acc * 4.5 + struct_acc * 3.0 + 2.5 * graft["graft_gain"]
            capability = tok_acc
            primary_str = f"acc={tok_acc:.3f} syn={struct_acc:.3f} grft={graft['graft_gain']:.2f}"
            extra = {"tok_acc": round(tok_acc, 4), "struct_acc": round(struct_acc, 4)}

        elif domain == "genomic_seq":
            x_oh, y, seqs = _make_genomic_seq_batch(batch_size * 2, seq_tokens, gen_va, device)
            pred = model(x_oh)
            # Regulatory classification accuracy
            pred_reg = pred[:, :, 0].mean(dim=1)
            reg_prob = torch.sigmoid(pred_reg)
            reg_acc = float(((reg_prob > 0.5).float() == y[:, 0]).float().mean().item())
            # Reverse-complement invariance: flip sequence dim=1 and reverse channel order 0<->3, 1<->2
            x_rc = torch.flip(x_oh, dims=[1, 2])  # Reverse sequence and swap A<->T, C<->G
            pred_rc = model(x_rc)
            pred_rc_reg = torch.sigmoid(pred_rc[:, :, 0].mean(dim=1))
            rc_invar = max(0.0, 1.0 - (reg_prob - pred_rc_reg).abs().mean().item() * 2.0)
            qual = reg_acc * 4.5 + rc_invar * 3.0 + 2.5 * graft["graft_gain"]
            capability = reg_acc
            primary_str = f"acc={reg_acc:.3f} rc={rc_invar:.3f} grft={graft['graft_gain']:.2f}"
            extra = {"reg_acc": round(reg_acc, 4), "rc_invar": round(rc_invar, 4)}

        elif domain == "human_tom":
            x_obs, a_next, g = _make_human_tom_batch(batch_size * 2, seq_tokens, gen_va, device)
            pred = model(x_obs)
            # Next-action prediction accuracy
            act_logits = pred[:, :-1, :4]
            act_preds = act_logits.argmax(dim=-1)
            act_targets = a_next[:, 1:].argmax(dim=-1)
            act_acc = float((act_preds == act_targets).float().mean().item())
            # Hidden-goal inference correlation
            pred_goal = pred[:, :, 4:].mean(dim=1)
            tom_corr = max(0.0, _corr(pred_goal, g))
            qual = act_acc * 4.5 + tom_corr * 3.0 + 2.5 * graft["graft_gain"]
            capability = act_acc
            primary_str = f"act={act_acc:.3f} tom={tom_corr:.3f} grft={graft['graft_gain']:.2f}"
            extra = {"act_acc": round(act_acc, 4), "tom_corr": round(tom_corr, 4)}

        elif domain == "physio_ode":
            x, c_next = _make_physio_ode_batch(batch_size * 2, seq_tokens, gen_va, device)
            pred = model(x)
            pred_pos = F.softplus(pred)
            mse = float(F.mse_loss(pred_pos, c_next).item())
            cons_acc = float(max(0.0, min(1.0, 1.0 - (pred_pos.sum(dim=-1) - c_next.sum(dim=-1)).abs().mean() / c_next.sum(dim=-1).mean().clamp(min=1e-4))))
            qual = min(6.0, 1.0 / (0.1 + mse)) + cons_acc * 3.0 + 2.5 * graft["graft_gain"]
            capability = cons_acc
            primary_str = f"mse={mse:.4f} cons={cons_acc:.3f} grft={graft['graft_gain']:.2f}"
            extra = {"mse": round(mse, 5), "cons_acc": round(cons_acc, 4)}

        elif domain == "neuro_spiking":
            x, y_spk = _make_neuro_spiking_batch(batch_size * 2, seq_tokens, gen_va, device)
            pred = model(x)
            pred_prob = torch.sigmoid(pred)
            spk_acc = float(((pred_prob > 0.5) == (y_spk > 0.5)).float().mean().item())
            # Balanced positive-spike recall/precision F1
            pred_spk = (pred_prob > 0.5).float()
            tp = float((pred_spk * y_spk).sum().item())
            fp = float((pred_spk * (1.0 - y_spk)).sum().item())
            fn = float(((1.0 - pred_spk) * y_spk).sum().item())
            precision = tp / max(1.0, tp + fp)
            recall = tp / max(1.0, tp + fn)
            spk_f1 = 2.0 * precision * recall / max(1e-8, precision + recall)
            if spk_f1 < 0.05:
                qual = spk_f1 * 5.0
            else:
                qual = spk_f1 * 5.0 + spk_acc * 2.5 + 2.5 * graft["graft_gain"]
            capability = spk_f1
            primary_str = f"f1={spk_f1:.3f} acc={spk_acc:.3f} grft={graft['graft_gain']:.2f}"
            extra = {"spk_f1": round(spk_f1, 4), "spk_acc": round(spk_acc, 4)}

        elif domain == "virtual_cell":
            x, x_base, y_post = _make_virtual_cell_batch(batch_size * 2, seq_tokens, gen_va, device)
            pred = model(x)
            pred_prob = F.softmax(pred, dim=-1)
            l1_err = float(F.l1_loss(pred_prob, y_post).item())
            pert_cos = max(0.0, _corr(pred_prob - x_base, y_post - x_base))
            qual = min(5.0, 1.0 / (0.1 + l1_err * 3.0)) + pert_cos * 3.5 + 2.5 * graft["graft_gain"]
            capability = pert_cos
            primary_str = f"cos={pert_cos:.3f} l1={l1_err:.4f} grft={graft['graft_gain']:.2f}"
            extra = {"pert_cos": round(pert_cos, 4), "l1_err": round(l1_err, 5)}

        else:
            # 2-step Euler rectified-flow sampling from pure noise
            x0, cond = _make_flow_signal(domain, batch_size * 2, seq_tokens, gen_va, device)
            eps = torch.randn(x0.shape, generator=gen_va).to(device)
            t1 = torch.ones(x0.shape[0], x0.shape[1], 1, device=device)
            inp1 = torch.cat([eps, cond, t1], dim=-1) if cond.shape[-1] > 0 else torch.cat([eps, t1], dim=-1)
            v1 = model(inp1)
            x_mid = eps + 0.5 * v1
            t_half = torch.full((x0.shape[0], x0.shape[1], 1), 0.5, device=device)
            inp2 = torch.cat([x_mid, cond, t_half], dim=-1) if cond.shape[-1] > 0 else torch.cat([x_mid, t_half], dim=-1)
            v2 = model(inp2)
            x_hat = x_mid + 0.5 * v2
            mse_2 = float(F.mse_loss(x_hat, x0).item())
            aux_corr = max(0.0, _corr(x_hat, x0))
            if domain == "geom_3d_motion":
                # Bone-length fidelity along consecutive joints (target ~0.5)
                bones = (x_hat[:, 1:, :] - x_hat[:, :-1, :]).norm(dim=-1)
                bone_err = float((bones - 0.5).abs().mean().item())
                aux_bonus = max(0.0, 1.0 - bone_err) * 2.0
                primary_str = f"mse2={mse_2:.4f} bone={bone_err:.3f} grft={graft['graft_gain']:.2f}"
                extra = {"mse_2step": round(mse_2, 5), "bone_err": round(bone_err, 4)}
            elif domain == "sensory_gbuffer_dit":
                # Spatial G-buffer edge-gradient correlation + photoreal reconstruction
                edge_corr = max(0.0, _corr(x_hat[:, 1:, :] - x_hat[:, :-1, :], x0[:, 1:, :] - x0[:, :-1, :]))
                aux_bonus = aux_corr * 1.5 + edge_corr * 2.0
                primary_str = f"mse2={mse_2:.4f} edge={edge_corr:.3f} grft={graft['graft_gain']:.2f}"
                extra = {"mse_2step": round(mse_2, 5), "edge_corr": round(edge_corr, 4)}
            elif domain == "vla_action_gen":
                # Smoothness (low jerk = second finite difference)
                jerk = float((x_hat[:, 2:, :] - 2.0 * x_hat[:, 1:-1, :] + x_hat[:, :-2, :]).abs().mean().item())
                aux_bonus = max(0.0, 1.0 / (0.2 + jerk))
                primary_str = f"mse2={mse_2:.4f} jerk={jerk:.3f} grft={graft['graft_gain']:.2f}"
                extra = {"mse_2step": round(mse_2, 5), "jerk": round(jerk, 4)}
            else:
                aux_bonus = aux_corr * 2.5
                primary_str = f"mse2={mse_2:.4f} corr={aux_corr:.3f} grft={graft['graft_gain']:.2f}"
                extra = {"mse_2step": round(mse_2, 5), "corr": round(aux_corr, 4)}
            qual = min(6.0, 1.0 / (0.1 + mse_2)) + aux_bonus + 2.5 * graft["graft_gain"]
            capability = max(0.0, min(1.0, 1.0 / (1.0 + mse_2)))

    iso_score = max(0.05, qual) * math.log1p(speed / 1000.0)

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
        "graft_gain": graft["graft_gain"],
        "graft_drift": graft["graft_drift"],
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
    for name, src in GEN_SEED_SOURCES.items():
        cls, _ = compile_candidate_source(src)
        res = run_stage0_contract_gate(cls, cpu)
        assert res.passed, f"Gen seed {name} failed Stage 0: {res}"
        if getattr(cls, "is_causal", True):
            assert res.max_causal_leak <= 1e-6, f"Causal gen seed {name} leaked {res.max_causal_leak}"
        seeds_passed += 1

    sample_by_domain = {
        "speech_duplex": "speech_duplex_dual_gru",
        "image_2d_dit": "image_2d_mmdit_adaln",
        "video_av_dit": "video_av_factorized_dit",
        "music_sfx": "music_multistem_spectral_flow",
        "geom_3d_motion": "geom_3d_householder_equivariant",
        "structured_gen": "structured_grammar_stack_gru",
        "bio_materials_gen": "bio_se3_radial_mpnn",
        "vla_action_gen": "vla_action_chunk_gru_flow",
        "tabular_synth_gen": "tabular_copula_feature_attn",
        "genomic_seq": "genomic_rc_hyena_conv",
        "human_tom": "human_tom_belief_intent_gru",
        "physio_ode": "physio_stoichiometric_ode_gru",
        "neuro_spiking": "neuro_lif_surrogate_snn",
        "virtual_cell": "cell_ot_perturbation_set_attn",
        "sensory_gbuffer_dit": "sensory_gbuffer_adaln_householder",
    }
    domain_reps: Dict[str, Any] = {}
    for dom, sname in sample_by_domain.items():
        cls, _ = compile_candidate_source(GEN_SEED_SOURCES[sname])
        r = eval_operator_gen_domain(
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
        assert r["graft_drift"] <= 1e-5, f"{dom}: non-zero zero-shot graft_drift {r['graft_drift']}"
        assert 0.0 <= r["graft_gain"] <= 1.0, f"{dom}: bad graft_gain {r['graft_gain']}"
        assert 0.0 < r["sigreg_iso"] <= 1.0, f"{dom}: bad sigreg_iso {r}"
        domain_reps[dom] = {
            "seed": sname,
            "iso_score": r["iso_score"],
            "primary": r["primary_str"],
            "graft_gain": r["graft_gain"],
            "graft_drift": r["graft_drift"],
        }

    return {
        "self_test": "PASS",
        "seeds_passed": seeds_passed,
        "domains_verified": len(domain_reps),
        "domains": domain_reps,
        "wall_s": round(time.perf_counter() - t0, 3),
        "wrong_acc": 0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="ArchEvolve-Code 9 Generative Output Domains + Weight-Graft Probe")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0
    print(json.dumps({"domains": list(GEN_DOMAINS), "seeds": list(GEN_SEED_SOURCES.keys())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
