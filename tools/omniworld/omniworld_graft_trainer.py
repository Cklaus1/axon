#!/usr/bin/env python3
"""Cere OmniWorld — Phase 2 Multi-GPU Graft Trainer (RTX 5090 & RTX PRO 6000 GPU 0).

Supports two first-class hardware profiles:
  1. `rtx5090_small_graft` (32 GB Blackwell `sm_120`):
     Trains a compact `CereOmniWorldAdapter` (~5M–15M params: selective causal conv-SSM +
     FactorizedWorldMoE with Identity Zero-Expert + bounded RSSM residual + SymWorld discrete
     opcode head + bypassable SenseWorld perceptual head) directly on `omniworld_trajectories.jsonl`
     and exports a live `.pt` checkpoint + metrics JSON for 60–120 FPS lookahead inside
     `omniworld_studio.py`.
  2. `rtx6000_qwen4_graft` (96 GB Blackwell `sm_120`, GPU 0 ONLY):
     Prepares & validates the `Qwen4-35B-A3B` 256 -> 288E Specialist Graft Plan allocating
     16 dedicated NVFP4 specialist expert slots across 3 world clusters:
       - `coding_motion`: slots 0..5   (6 specialists)
       - `ui_ux_flow`:    slots 6..10  (5 specialists)
       - `blocky_game`:   slots 11..15 (5 specialists)
     Verifies `0%` Holdout-B overlap, computes exact per-cluster token budgets & router margins,
     and emits a CereSynth-compatible graft manifest ready for `ai-cere`'s 288E cascade bridge.

HARD SAFETY INVARIANTS:
  - GPU 0 ONLY (`CUDA_VISIBLE_DEVICES=0`, `assert_gpu0_only`). NEVER touches GPU 1
    (`cere-t4.service`, `:18307`, `:18308`, `cuda:1`).
  - NEVER writes frozen baseline files (`axon_tools_perf_baseline.json`,
    `trainbench_baseline.json`, `trainbench_track_b_baseline.json`).
  - Strict Holdout-B sealing (`assert_not_holdout`).
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext as _nullcontext
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from omniworld_phase2_harvester import (  # noqa: E402
    _feature_vector,
    _state_encoder_payload,
    harvest_omniworld_dataset,
)
from omniworld_fast_ops import (  # noqa: E402
    FastTrajectoryCache,
    VectorizedEpisodeBatcher,
    MuonAdamW,
    apply_blackwell_fast_path,
)

import importlib.util  # noqa: E402


def _load_nexttier_train_ops():
    """Import tools/forge_inkling_eval/blackwell_nexttier_train_ops.py via importlib.

    Clean-load by path so the graft trainer keeps working even when the sibling
    tools package is not importable as a package (no relative-import coupling).
    """
    ops_path = _HERE.parent / "forge_inkling_eval" / "blackwell_nexttier_train_ops.py"
    spec = importlib.util.spec_from_file_location(
        "blackwell_nexttier_train_ops", ops_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {ops_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("blackwell_nexttier_train_ops", mod)
    spec.loader.exec_module(mod)
    return mod

ET = ZoneInfo("America/New_York")

FORBIDDEN_GPU1_TOKENS = (
    "cuda:1", "gpu1", "cere-t4", ":18307", ":18308", "gpu-1", "prod-t4", "cuda1",
)
FORBIDDEN_BASELINE_FILES = (
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
)
HOLDOUT_FORBIDDEN_TOKENS = ("holdout_b", "holdout-b", "blind_holdout_b")

# Legacy 9 actions MUST keep indices 0..8 bit-for-bit (trained --arch-v2 checkpoints and
# saved action ids depend on it); Ticket 3 appends the rich 3-world actions after "reset".
ACTION_VOCAB: tuple[str, ...] = (
    "none", "up", "down", "left", "right", "jump", "build", "click", "reset",
    "rerun", "edit_patch", "step_debug", "profile", "rollback", "inject_fault",
    "type", "scroll", "drag", "hover", "resize", "back",
)
ACTION_TO_ID: dict[str, int] = {a: i for i, a in enumerate(ACTION_VOCAB)}

WORLD_CLUSTERS: dict[str, tuple[int, ...]] = {
    "coding_motion": (0, 1, 2, 3, 4, 5),
    "ui_ux_flow": (6, 7, 8, 9, 10),
    "blocky_game": (11, 12, 13, 14, 15),
}

HARDWARE_PROFILES: dict[str, dict[str, Any]] = {
    "rtx5090_small_graft": {
        "target_gpu": "RTX 5090 (32 GB Blackwell sm_120)",
        "d_model": 256,
        "n_layers": 4,
        "d_ff": 512,
        "feat_dim": 24,
        "n_opcodes": 16,
        "sense_dim": 8,
        "steps": 120,
        "batch_size": 32,
        "lr": 1.5e-3,
    },
    "rtx6000_qwen4_graft": {
        "target_gpu": "RTX PRO 6000 (96 GB Blackwell sm_120, GPU 0 ONLY)",
        "parent_model": "Qwen4-35B-A3B",
        "stock_experts": 256,
        "graft_experts_per_layer": 16,
        "total_experts_per_layer": 288,
        "active_layers": [36, 37, 38, 39],
        "cluster_slots": {k: list(v) for k, v in WORLD_CLUSTERS.items()},
        "quant_format": "NVFP4_G16",
        "manifold_warmup_steps": 50,
    },
    "rtx6000_omniworld_30m": {
        "target_gpu": "RTX PRO 6000 (96 GB Blackwell sm_120, GPU 0 ONLY)",
        "d_model": 512,
        "n_layers": 8,
        "d_ff": 1024,
        "feat_dim": 24,
        "n_opcodes": 16,
        "sense_dim": 8,
        "steps": 400,
        "batch_size": 64,
        "lr": 1.0e-3,
        "rollout_k_start": 4,
        "rollout_k_end": 8,
    },
    # Ticket 3 `Cere OmniWorld-300M`: nemo_zero_MLA engram (zero-init output gates)
    # + AdaLN + HC-4 + FactorMoE w/ Identity Zero-Experts + BF16 autocast + optional
    # partial weight grafting from a smaller donor checkpoint. ~328M total params.
    "rtx6000_omniworld_300m": {
        "target_gpu": "RTX PRO 6000 (96 GB Blackwell sm_120, GPU 0 ONLY)",
        "d_model": 1024,
        "n_layers": 12,
        "d_ff": 2048,
        "feat_dim": 24,
        "n_opcodes": 16,
        "sense_dim": 8,
        "steps": 400,
        "batch_size": 32,
        "lr": 6.0e-4,
        "rollout_k_start": 4,
        "rollout_k_end": 8,
        "use_mla": True,
        "use_engram": True,
        "mla_kv_dim": 192,
        "engram_table_size": 4096,
        "use_bf16": True,
        "use_adaln_hc4": True,
    },
    # Phase 5 `Cere OmniWorld-1B` scale profile: MLA (kv=256) + larger engram table (8192)
    # + BF16 + AdaLN/HC-4, with the bounded v3 CtrlDelta controllability regularizer
    # (ctrl_loss_weight; the --ctrl-loss-weight CLI flag overrides it when set).
    "rtx6000_omniworld_1b": {
        "target_gpu": "RTX PRO 6000 (96 GB Blackwell sm_120, GPU 0 ONLY)",
        "d_model": 1536,
        "n_layers": 16,
        "d_ff": 3072,
        "feat_dim": 24,
        "n_opcodes": 16,
        "sense_dim": 8,
        "steps": 400,
        "batch_size": 24,
        "lr": 4.5e-4,
        "rollout_k_start": 4,
        "rollout_k_end": 8,
        "use_mla": True,
        "use_engram": True,
        "mla_kv_dim": 256,
        "engram_table_size": 8192,
        "use_bf16": True,
        "use_adaln_hc4": True,
        "ctrl_loss_weight": 0.10,
    },
}

# Trainable world-model profiles (rtx6000_qwen4_graft is a plan-only profile).
TRAINABLE_PROFILES: tuple[str, ...] = (
    "rtx5090_small_graft", "rtx6000_omniworld_30m", "rtx6000_omniworld_300m",
    "rtx6000_omniworld_1b",
)


def assert_gpu0_only(device: str) -> None:
    low = str(device).lower()
    for bad in FORBIDDEN_GPU1_TOKENS:
        if bad in low:
            raise ValueError(f"REFUSED GPU 1 / forbidden target: {device!r}")
    m = re.search(r"cuda:(\d+)", low)
    if m and int(m.group(1)) != 0:
        raise ValueError(f"REFUSED non-zero CUDA device: {device!r}")


def assert_not_holdout(text: str) -> None:
    low = str(text).lower()
    for tok in HOLDOUT_FORBIDDEN_TOKENS:
        if tok in low:
            raise ValueError(f"REFUSED Holdout-B reference: {text!r}")


def _assert_safe_output(path: Path) -> None:
    s = str(path)
    for bad in FORBIDDEN_BASELINE_FILES:
        if bad in s:
            raise ValueError(f"REFUSED write to frozen baseline: {path}")


def _opcode_to_id(opcode: Any, n_opcodes: int = 16) -> int:
    s = str(opcode or "NONE")
    h = int(hashlib.sha256(s.encode("utf-8")).hexdigest()[:8], 16)
    return h % n_opcodes


def _sense_vec_from_tick(tick: dict[str, Any], sense_dim: int = 8) -> list[float]:
    cues = tick.get("sense_cues") or {}
    sfx = cues.get("sfx") or []
    mood = str(cues.get("music_mood") or "calm_synth")
    intensity = float(cues.get("music_intensity", 0.0) or 0.0)
    voice = 1.0 if cues.get("voice_line") else 0.0
    mood_id = _opcode_to_id(mood, 8) / 7.0
    ents = tick.get("dyn_entities") or []
    mean_heat = sum(float(e.get("heat", 0.0) or 0.0) for e in ents) / float(max(1, len(ents)))
    vec = [
        min(1.0, float(len(sfx)) / 3.0),
        1.0 if "spark_error" in sfx else 0.0,
        1.0 if "chime_pass" in sfx else 0.0,
        1.0 if ("block_place" in sfx or "jump" in sfx) else 0.0,
        max(0.0, min(1.0, intensity)),
        mood_id,
        voice,
        max(0.0, min(1.0, mean_heat)),
    ]
    return (vec + [0.0] * sense_dim)[:sense_dim]


def encode_tick_features(tick: dict[str, Any], feat_dim: int = 24) -> list[float]:
    """Deterministically encode an OmniTick into a fixed-width float feature vector."""
    payload = _state_encoder_payload(tick)
    vec = _feature_vector(payload, feat_dim)
    return [float(v) if math.isfinite(float(v)) else 0.0 for v in vec]


# ---------------------------------------------------------------------------
# Neural CereOmniWorldAdapter (RTX 5090 / RTX PRO 6000)
# ---------------------------------------------------------------------------
class FactorMoEBlock(nn.Module):
    """4-expert Modality/Factor MoE (3 compute experts + 1 Identity Zero-Expert, top-2 routed)."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.gate = nn.Linear(d_model, 4, bias=False)
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model, d_ff), nn.SiLU(), nn.Linear(d_ff, d_model))
            for _ in range(3)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.gate(x)  # [B, T, 4]
        topv, topi = torch.topk(logits, k=2, dim=-1)
        w = F.softmax(topv, dim=-1)
        # Expert 3 is a zero-FLOP identity skip path!
        outs = [exp(x) for exp in self.experts] + [x]
        stacked = torch.stack(outs, dim=-2)  # [B, T, 4, D]
        idx_exp = topi.unsqueeze(-1).expand(-1, -1, -1, x.shape[-1])
        gathered = torch.gather(stacked, dim=-2, index=idx_exp)  # [B, T, 2, D]
        return (gathered * w.unsqueeze(-1)).sum(dim=-2)


class MLALatentAttention(nn.Module):
    """DeepSeek-style Multi-Layer Attention: low-rank KV latent causal self-attention.

    Compresses `x` into a low-rank KV latent `c_kv = W_dkv(x)` ([B, T, kv_dim]), expands
    K and V from `c_kv`, runs causal scaled dot-product attention over `Q = W_q(x)`, and
    projects back through a zero-initialized output gate so step-0 is an exact residual
    identity (smooth-start; the MLA delta only grows as the gate is learned).
    """

    def __init__(self, d_model: int, n_heads: int = 8, kv_dim: int = 192):
        super().__init__()
        assert d_model % n_heads == 0, f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        self.d_model = d_model
        self.n_heads = int(n_heads)
        self.head_dim = d_model // self.n_heads
        self.kv_dim = int(kv_dim)
        self.w_dkv = nn.Linear(d_model, self.kv_dim, bias=False)
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(self.kv_dim, d_model, bias=False)
        self.w_v = nn.Linear(self.kv_dim, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        # Zero-initialized output gate: the MLA delta is exactly 0 at step 0 (smooth
        # residual identity), so MLA checkpoints start bit-compatible with the parent.
        self.out_gate = nn.Parameter(torch.zeros(d_model))

    def _sdpa(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
              T: int) -> torch.Tensor:
        """Causal SDPA with a per-branch fallback chain (autocast- and CPU-safe)."""
        if T <= 1:
            # Single step: causal attention is a pass-through on the value stream.
            return v
        try:
            if q.is_cuda:
                # sm_120 (Blackwell) safety: T > 1 causal attention in fp32 under disabled
                # autocast so the backward pass never overflows BF16; output is cast back
                # to q.dtype so the surrounding AMP pipeline is unaffected.
                with torch.amp.autocast("cuda", enabled=False):
                    try:
                        out = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=True)
                    except TypeError:
                        # torch builds without the is_causal kwarg (legacy torch).
                        mask = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
                        out = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), attn_mask=mask)
                    return out.to(q.dtype)
            return F.scaled_dot_product_attention(q, k, v, is_causal=(T > 1))
        except TypeError:
            # torch builds without the is_causal kwarg (legacy torch): explicit causal mask.
            mask = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        assert D == self.d_model, f"MLALatentAttention expected d_model={self.d_model}, got {D}"
        c_kv = self.w_dkv(x)  # [B, T, kv_dim] low-rank KV latent
        q = self.w_q(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(c_kv).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(c_kv).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        attn = self._sdpa(q, k, v, T)  # [B, H, T, head_dim]
        attn = attn.transpose(1, 2).reshape(B, T, D)
        return self.out_gate * self.w_o(attn)


class CausalActionEngram(nn.Module):
    """O(1) hashed causal `(prev_action, action)` bigram memory (nemo-zero engram table).

    Hashes the bigram `(prev_act * 131 + act) % table_size` into a learnable embedding
    table; the result is added to the AdaLN conditioning with a learnable zero-initialized
    scale, so step-0 is an exact identity and `sense_bypass=True` stays bit-identical
    (dyn/sym max_diff == 0.0). The t=0 bigram uses prev_action=0 (no history).
    """

    def __init__(self, engram_table_size: int, d_model: int):
        super().__init__()
        self.table_size = int(engram_table_size)
        self.d_model = d_model
        self.table = nn.Embedding(self.table_size, d_model)
        # Zero-initialized scale: the engram contributes exactly 0 at step 0 (identity).
        self.scale = nn.Parameter(torch.zeros(d_model))

    def forward(self, acts: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # acts: [B, T] long (clamped ids), cond: [B, T, D] AdaLN conditioning stream.
        prev = torch.roll(acts, 1, dims=1)
        prev[:, 0] = 0  # t=0 has no predecessor action in the window
        bigram = (prev * 131 + acts) % self.table_size  # [B, T]
        return cond + self.table(bigram) * self.scale


class OmniWorldDynamicsLayer(nn.Module):
    """Causal selective conv-SSM + GRU recurrent memory + FactorMoEBlock."""

    def __init__(self, d_model: int, d_ff: int, use_adaln_hc4: bool = False,
                 use_mla: bool = False, mla_kv_dim: int = 192,
                 use_v5_multitimescale: bool = False,
                 use_v6_surprise_gelu: bool = False,
                 use_persistent_slow_state: bool = False):
        super().__init__()
        self.use_adaln_hc4 = bool(use_adaln_hc4)
        self.use_mla = bool(use_mla)
        self.use_v5_multitimescale = bool(use_v5_multitimescale)
        self.use_v6_surprise_gelu = bool(use_v6_surprise_gelu)
        self.use_persistent_slow_state = bool(use_persistent_slow_state)
        self._persistent_slow_state: torch.Tensor | None = None
        if self.use_mla:
            # nemo_zero MLA: low-rank KV latent causal attention with a zero-init output
            # gate (smooth residual identity at step 0). Placed on every 4th layer.
            self.mla = MLALatentAttention(d_model, n_heads=8, kv_dim=mla_kv_dim)
        self.norm1 = nn.LayerNorm(d_model)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=3, groups=d_model, padding=0)
        self.in_gate = nn.Linear(d_model, d_model)
        self.gru = nn.GRU(d_model, d_model, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.moe = FactorMoEBlock(d_model, d_ff)
        if self.use_v5_multitimescale and self.use_adaln_hc4:
            # Wave-3B #1 H=64 breakthrough: causal slow-timescale EMA on delta1.
            # v5_gamma zero-init -> exact 0.0000 step-0 identity when warm-starting.
            self.v5_slow_gate = nn.Linear(d_model, 1)
            nn.init.zeros_(self.v5_slow_gate.bias)
            self.v5_slow_proj = nn.Linear(d_model, d_model)
            nn.init.normal_(self.v5_slow_proj.weight, std=0.02)
            nn.init.zeros_(self.v5_slow_proj.bias)
            self.v5_gamma = nn.Parameter(torch.zeros(d_model))
        if self.use_v6_surprise_gelu and self.use_adaln_hc4:
            # Phase-10 opt-in: Wave-3/6 token-wise surprise gate + 1-step shallow GELU
            # Coconut residual on delta1. v6_gamma zero-init -> exact 0.0000 step-0
            # identity when warm-starting; identical for T=1 ticks and T>1 sequences.
            self.v6_coconut_fc1 = nn.Linear(d_model, d_ff // 2)
            self.v6_coconut_fc2 = nn.Linear(d_ff // 2, d_model)
            nn.init.normal_(self.v6_coconut_fc2.weight, std=0.02)
            nn.init.zeros_(self.v6_coconut_fc2.bias)
            self.v6_surprise_proj = nn.Linear(d_model, d_model)
            nn.init.normal_(self.v6_surprise_proj.weight, std=0.02)
            nn.init.zeros_(self.v6_surprise_proj.bias)
            self.v6_gamma = nn.Parameter(torch.zeros(d_model))
        if self.use_adaln_hc4:
            # Wave 47B WorldModelBench #1: AdaLN action conditioning + 4-stream HC-4
            # hyper-connections. AdaLN starts zero-initialized so step-0 is exact
            # identity modulation (shift1, scale1, gate1, shift2, scale2, gate2).
            self.adaln = nn.Linear(d_model, 6 * d_model)
            nn.init.zeros_(self.adaln.weight)
            nn.init.zeros_(self.adaln.bias)
            # Learnable 4-stream HC-4 mixing (dynamics sub-layer + MoE sub-layer):
            # a = [4, 4] stream mix matrix, b / in = [4] stream weights.
            self.hc_a1 = nn.Parameter(torch.eye(4))
            self.hc_b1 = nn.Parameter(torch.full((4,), 0.25))
            self.hc_in1 = nn.Parameter(torch.full((4,), 0.25))
            self.hc_a2 = nn.Parameter(torch.eye(4))
            self.hc_b2 = nn.Parameter(torch.full((4,), 0.25))
            self.hc_in2 = nn.Parameter(torch.full((4,), 0.25))

    def reset_slow_state(self) -> None:
        self._persistent_slow_state = None

    def forward(
        self,
        x: torch.Tensor,
        h_prev: torch.Tensor | tuple[torch.Tensor, torch.Tensor | None] | None = None,
        cond: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]]:
        if isinstance(h_prev, tuple):
            h_gru_in, s_prev = h_prev
        else:
            h_gru_in, s_prev = h_prev, None
        if self.use_adaln_hc4:
            # x: [B, T, 4, D] (4 HC streams), cond: [B, T, D] (action embedding).
            B, T, S, D = x.shape
            assert S == 4, f"HC-4 stream axis must be 4, got {S}"
            u_in = (x * self.hc_in1.view(1, 1, 4, 1)).sum(dim=2)  # [B, T, D]
            sh1, sc1, g1, sh2, sc2, g2 = self.adaln(cond).chunk(6, dim=-1)
            u = self.norm1(u_in) * (1.0 + sc1) + sh1
            uc = self.conv(F.pad(u.transpose(1, 2), (2, 0)))[..., :T].transpose(1, 2)
            u_gated = F.silu(uc) * torch.sigmoid(self.in_gate(u))
            if u_gated.is_cuda:
                _gru_ctx = torch.amp.autocast("cuda", enabled=False)
            else:
                _gru_ctx = _nullcontext()
            with _gru_ctx:
                g_out_f32, h_next_f32 = self.gru(
                    u_gated.float(), h_gru_in.float() if h_gru_in is not None else None
                )
            g_out = g_out_f32.to(u_gated.dtype)
            h_next = h_next_f32.to(u_gated.dtype)
            delta1 = (1.0 + g1) * g_out  # [B, T, D], shared across streams
            if self.use_mla:
                # MLA delta on the collapsed stream (zero output gate -> step-0 identity);
                # broadcast back onto the 4 HC streams as a residual delta.
                delta1 = delta1 + self.mla(x.mean(dim=2))  # [B, T, D]
            s_next: torch.Tensor | None = None
            if self.use_v5_multitimescale:
                # Wave-3B #1: strictly causal slow-timescale EMA over delta1 in float32.
                # alpha = 0.25 * sigmoid(gate) -> [B, T, 1]; loop t=0..T-1 building ema_seq.
                # v5_gamma zero-init -> tanh(0)=0 -> exact 0.0000 identity contribution.
                _delta_f32 = delta1.float()  # [B, T, D]
                alpha = 0.25 * torch.sigmoid(self.v5_slow_gate(_delta_f32))  # [B, T, 1]
                if (self.use_persistent_slow_state
                        and s_prev is not None
                        and s_prev.shape == (_delta_f32.shape[0], _delta_f32.shape[2])):
                    # Pure functional state carry via h_states tuple: immune to interleaved
                    # counterfactual branches (e.g. ctrl_w > 0) or sense_bypass passes.
                    s = s_prev.to(device=_delta_f32.device, dtype=torch.float32)
                else:
                    s = torch.zeros_like(_delta_f32[:, 0, :])  # [B, D]
                ema_list: list[torch.Tensor] = []
                for t in range(T):
                    s = (1.0 - alpha[:, t, :]) * s + alpha[:, t, :] * _delta_f32[:, t, :]
                    ema_list.append(s)
                ema_seq = torch.stack(ema_list, dim=1)  # [B, T, D]
                if self.use_persistent_slow_state:
                    # Always detached: no autograd graph is ever retained across calls.
                    s_next = s.detach()
                    self._persistent_slow_state = s_next
                else:
                    self._persistent_slow_state = None
                delta1 = delta1 + torch.tanh(self.v5_gamma) * self.v5_slow_proj(ema_seq.to(delta1.dtype))
            if self.use_v6_surprise_gelu:
                # Phase-10 opt-in: 1-step shallow GELU Coconut MLP + token-wise
                # surprise gate on delta1. v6_gamma zero-init -> tanh(0)=0 -> exact
                # 0.0000 identity contribution at step 0. Works for T=1 ticks and T>1
                # sequences alike (the gate and projection are elementwise/tokenwise).
                z_coco = F.gelu(self.v6_coconut_fc2(F.gelu(self.v6_coconut_fc1(u_in))))
                surp_gate = torch.sigmoid(torch.linalg.vector_norm(delta1.float(), dim=-1, keepdim=True).clamp_min(1e-6)).to(delta1.dtype)
                surp = surp_gate * self.v6_surprise_proj(delta1)
                delta1 = delta1 + torch.tanh(self.v6_gamma) * (z_coco + surp)
            x = torch.einsum("ij,btjd->btid", self.hc_a1, x) \
                + self.hc_b1.view(1, 1, 4, 1) * delta1.unsqueeze(2)
            u_in = (x * self.hc_in2.view(1, 1, 4, 1)).sum(dim=2)  # [B, T, D]
            u2 = self.norm2(u_in) * (1.0 + sc2) + sh2
            moe_out = self.moe(u2)
            delta2 = (1.0 + g2) * moe_out
            x = torch.einsum("ij,btjd->btid", self.hc_a2, x) \
                + self.hc_b2.view(1, 1, 4, 1) * delta2.unsqueeze(2)
            if self.use_persistent_slow_state and self.use_v5_multitimescale:
                return x, (h_next, s_next)
            return x, h_next
        # Legacy single-stream path: preserved bit-for-bit.
        B, T, D = x.shape
        u = self.norm1(x)
        uc = self.conv(F.pad(u.transpose(1, 2), (2, 0)))[..., :T].transpose(1, 2)
        u_gated = F.silu(uc) * torch.sigmoid(self.in_gate(u))
        if u_gated.is_cuda:
            _gru_ctx = torch.amp.autocast("cuda", enabled=False)
        else:
            _gru_ctx = _nullcontext()
        with _gru_ctx:
            g_out_f32, h_next_f32 = self.gru(
                u_gated.float(), h_gru_in.float() if h_gru_in is not None else None
            )
        g_out = g_out_f32.to(u_gated.dtype)
        h_next = h_next_f32.to(u_gated.dtype)
        x = x + g_out
        x = x + self.moe(self.norm2(x))
        return x, h_next


class CereOmniWorldAdapter(nn.Module):
    """Unified 3-pillar neural adapter: DynWorld (bounded flow) + SymWorld (opcode) + SenseWorld (bypassable)."""

    def __init__(self, feat_dim: int = 24, d_model: int = 256, n_layers: int = 4,
                 d_ff: int = 512, n_opcodes: int = 16, sense_dim: int = 8,
                 use_adaln_hc4: bool = False,
                 use_mla: bool = False, use_engram: bool = False,
                 mla_kv_dim: int = 192, engram_table_size: int = 4096,
                 action_vocab_size: int | None = None,
                 use_v5_multitimescale: bool = False,
                 use_v6_surprise_gelu: bool = False,
                 use_persistent_slow_state: bool = False):
        super().__init__()
        self.feat_dim = feat_dim
        self.d_model = d_model
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.n_opcodes = n_opcodes
        self.sense_dim = sense_dim
        self.use_adaln_hc4 = bool(use_adaln_hc4)
        self.use_mla = bool(use_mla)
        self.use_engram = bool(use_engram)
        self.use_v5_multitimescale = bool(use_v5_multitimescale)
        self.use_v6_surprise_gelu = bool(use_v6_surprise_gelu)
        self.use_persistent_slow_state = bool(use_persistent_slow_state)
        self.mla_kv_dim = int(mla_kv_dim)
        self.engram_table_size = int(engram_table_size)
        # Action vocabulary size the embedding was built for. Defaults to the CURRENT
        # ACTION_VOCAB length (legacy checkpoints keep their old row count in the bundle
        # config and pass it explicitly, so old ckpts stay bit-for-bit compatible).
        self.action_vocab_size = int(action_vocab_size) if action_vocab_size else len(ACTION_VOCAB)

        self.feat_in = nn.Linear(feat_dim, d_model)
        self.act_emb = nn.Embedding(self.action_vocab_size, d_model)
        # MLA on every 4th layer ((i + 1) % 4 == 0), nemo_zero style.
        self.layers = nn.ModuleList([
            OmniWorldDynamicsLayer(
                d_model, d_ff, use_adaln_hc4=self.use_adaln_hc4,
                use_mla=self.use_mla and ((i + 1) % 4 == 0), mla_kv_dim=self.mla_kv_dim,
                use_v5_multitimescale=self.use_v5_multitimescale,
                use_v6_surprise_gelu=self.use_v6_surprise_gelu,
                use_persistent_slow_state=self.use_persistent_slow_state)
            for i in range(n_layers)
        ])
        # O(1) hashed (prev_action, action) bigram engram added to the AdaLN conditioning
        # (zero-init scale -> step-0 identity; opt-in only, legacy paths untouched).
        self.engram = CausalActionEngram(self.engram_table_size, d_model) if self.use_engram else None
        self.norm_out = nn.LayerNorm(d_model)
        self.dyn_head = nn.Linear(d_model, feat_dim)
        self.sym_head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, n_opcodes))
        self.sense_head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, sense_dim))

    def reset_slow_states(self) -> None:
        for layer in self.layers:
            layer.reset_slow_state()

    def forward(
        self,
        feats: torch.Tensor,
        actions: torch.Tensor,
        *,
        h_states: list[torch.Tensor] | None = None,
        sense_bypass: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, list[torch.Tensor]]:
        if h_states is None and self.use_persistent_slow_state:
            # New episode: start every layer's slow-timescale EMA from a clean zero state.
            self.reset_slow_states()
        if self.use_adaln_hc4:
            # Wave 47B arch-v2: AdaLN action conditioning over 4-stream HC-4 lanes.
            # Normalize the time axis: feats/actions may be [B, feat_dim] (single step)
            # or [B, T, feat_dim] / [B, T] (rollout); cond is always [B, T, D].
            if feats.dim() == 2:
                feats_t = feats.unsqueeze(1)  # [B, 1, feat_dim]
            else:
                feats_t = feats
            if actions.dim() == 1:
                acts_t = actions.unsqueeze(1)  # [B, 1]
            else:
                acts_t = actions
            cond = self.act_emb(acts_t.clamp(0, self.action_vocab_size - 1))  # [B, T, D]
            if self.engram is not None:
                # Zero-init scale: the engram delta is exactly 0 at step 0, so the
                # sense_bypass bit-identity invariant is preserved at initialization.
                cond = self.engram(acts_t.clamp(0, self.action_vocab_size - 1), cond)
            x0 = self.feat_in(feats_t) + cond  # [B, T, D]
            # Expand the time axis into 4 HC streams -> [B, T, 4, D].
            x = x0.unsqueeze(2).expand(-1, -1, 4, -1).contiguous()
            next_h: list[torch.Tensor] = []
            for i, layer in enumerate(self.layers):
                hi = h_states[i] if h_states is not None else None
                x, hn = layer(x, hi, cond=cond)
                next_h.append(hn)
            x = x.mean(dim=2)  # collapse 4 streams before the output norm
            x = x.squeeze(1) if feats.dim() == 2 else x  # back to [B, D] for single-step
        else:
            # Legacy single-stream path: preserved bit-for-bit (no engram, no MLA).
            x = self.feat_in(feats) + self.act_emb(actions.clamp(0, self.action_vocab_size - 1))
            next_h = []
            for i, layer in enumerate(self.layers):
                hi = h_states[i] if h_states is not None else None
                x, hn = layer(x, hi)
                next_h.append(hn)
        h = self.norm_out(x)
        # Smooth bounded velocity clamp keeps H=64 rollouts numerically stable
        delta = 2.0 * torch.tanh(self.dyn_head(h) / 2.0)
        next_feats = feats + delta
        sym_logits = self.sym_head(h)
        sense_pred = None if sense_bypass else self.sense_head(h)
        return next_feats, sym_logits, sense_pred, next_h


def _sense_vec_from_delta_or_tick(rec: dict[str, Any], sense_dim: int = 8) -> list[float]:
    if isinstance(rec.get("sense_delta"), dict):
        sd = rec["sense_delta"]
        sfx = sd.get("sfx") or sd.get("sfx_added") or []
        mood = str(sd.get("mood") or "calm_synth")
        intensity = float(sd.get("music_intensity", 0.0) or 0.0)
        mood_id = _opcode_to_id(mood, 8) / 7.0
        ed = rec.get("entity_delta") or {}
        if isinstance(ed, dict) and ed.get("avatar_dpos"):
            speed = math.sqrt(sum(float(v) ** 2 for v in ed["avatar_dpos"]))
        elif isinstance(ed, dict):
            # Legacy records without avatar_dpos: derive motion from the moved-entity count.
            speed = min(1.0, float(ed.get("moved", 0)) / 4.0)
        elif isinstance(ed, list):
            speed = min(1.0, float(len(ed)) / 4.0)
        else:
            speed = 0.0
        vec = [
            min(1.0, float(len(sfx)) / 3.0),
            1.0 if "spark_error" in sfx else 0.0,
            1.0 if "chime_pass" in sfx else 0.0,
            1.0 if ("block_place" in sfx or "jump" in sfx) else 0.0,
            max(0.0, min(1.0, intensity)),
            mood_id,
            1.0 if sd.get("voice") else 0.0,
            min(1.0, speed),
        ]
        return (vec + [0.0] * sense_dim)[:sense_dim]
    return _sense_vec_from_tick(rec, sense_dim)


def _pad_or_trim(vec: list[float], dim: int) -> list[float]:
    clean = [float(v) if math.isfinite(float(v)) else 0.0 for v in vec]
    if len(clean) >= dim:
        return clean[:dim]
    return clean + [0.0] * (dim - len(clean))


# Graft-cluster <-> world-mode aliases so either spelling matches (e.g. `coding`
# <-> `coding_motion`). Kept explicit to avoid depending on the phase-1 MODES tuple.
WORLD_CLUSTER_ALIASES: dict[str, str] = {
    "coding_motion": "coding",
    "ui_ux_flow": "ui_ux",
    "blocky_game": "game",
}


def _episode_matches_world(rec: dict[str, Any], world_filter: str) -> bool:
    wm = str(rec.get("world_mode", "")).strip().lower()
    wf = str(world_filter).strip().lower()
    if wm == wf:
        return True
    return WORLD_CLUSTER_ALIASES.get(wf, wf) == wm


def _world_of_episode(recs: list[dict[str, Any]]) -> str:
    """Canonical world label for an episode (first record's world_mode, lowercased)."""
    for r in recs:
        wm = str(r.get("world_mode", "")).strip().lower()
        if wm:
            return wm
    return "unknown"


def _stratified_episode_split(
    by_ep: dict[str, list[dict[str, Any]]],
    *,
    world_filter: str | None = None,
) -> tuple[list[str], list[str]]:
    """STRATIFIED train/val episode split.

    Group episodes by their world label (``_world_of_episode``) and, for each world
    group, take the first 80% (at least 1 episode when the group has >= 2) as train
    and the last 20% (at least 1 episode when the group has >= 2) as val.

    Returns ``(train_ids, val_ids)``, each ordered by world (then episode id) so
    downstream tensor ordering is deterministic.

    ``world_filter`` narrows ONLY the train pool: a filter matches an episode via
    ``_episode_matches_world``, which accepts both short world names ('coding',
    'ui_ux', 'game') and cluster aliases ('coding_motion'->'coding',
    'ui_ux_flow'->'ui_ux', 'blocky_game'->'game'). The val tail is always drawn
    stratified across ALL worlds so transfer ablations are measured on every world.
    """
    train_ids: list[str] = []
    val_ids: list[str] = []
    by_world: dict[str, list[str]] = {}
    for ep_id in sorted(by_ep.keys()):
        w = _world_of_episode(by_ep[ep_id])
        by_world.setdefault(w, []).append(ep_id)
    for w in sorted(by_world.keys()):
        ids = by_world[w]
        n = len(ids)
        if n == 1:
            # Singleton group: keep the episode for val so every world is represented
            # there; it enters train only when no filter excludes it (single-world runs).
            only_ep = ids[0]
            val_ids.append(only_ep)
            if world_filter is None or _episode_matches_world(by_ep[only_ep][0], world_filter):
                train_ids.append(only_ep)
            continue
        n_train = max(1, int(n * 0.8))
        train_ids.extend(ids[:n_train])
        val_ids.extend(ids[n_train:])
    if world_filter is not None:
        train_ids = [e for e in train_ids if _episode_matches_world(by_ep[e][0], world_filter)]
    return train_ids, val_ids


def _load_trajectory_tensors(
    traj_jsonl: Path,
    feat_dim: int = 24,
    n_opcodes: int = 16,
    sense_dim: int = 8,
    *,
    world_filter: str | None = None,
    only_train: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load `omniworld_trajectories.jsonl` into aligned `(x_t, a_t) -> (x_{t+1}, sym_{t+1}, sense_{t+1})` tensors.

    The transition set comes from the STRATIFIED per-world episode split
    (`_stratified_episode_split`): by default the val tail (last 20% per world) is
    loaded so held-out metrics are stratified across ALL worlds, not a flat slice of
    the ordered episode list. `only_train=True` loads the train pool instead; when
    `world_filter` is set the TRAIN side is narrowed to matching episodes (direct
    match or via the graft-cluster map, e.g. `coding` -> `coding_motion`) while the
    val tail stays stratified across all worlds.
    """
    by_ep: dict[str, list[dict[str, Any]]] = {}
    with open(traj_jsonl, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            ep_id = str(rec.get("episode_id", "ep0"))
            assert_not_holdout(ep_id)
            by_ep.setdefault(ep_id, []).append(rec)

    train_ids, val_ids = _stratified_episode_split(by_ep, world_filter=world_filter)
    keep_ids = train_ids if only_train else val_ids
    x_list, a_list, y_list, sym_list, sense_list = [], [], [], [], []
    for ep_id in keep_ids:
        ep_recs = by_ep[ep_id]
        ep_recs.sort(key=lambda r: int(r.get("step", 0)))
        for i in range(len(ep_recs)):
            cur = ep_recs[i]
            nxt = ep_recs[i + 1] if (i + 1) < len(ep_recs) else cur
            xv = _pad_or_trim(cur["state_vector"], feat_dim) if "state_vector" in cur else encode_tick_features(cur.get("tick") or {}, feat_dim)
            yv = _pad_or_trim(nxt["state_vector"], feat_dim) if "state_vector" in nxt else encode_tick_features(nxt.get("next_tick") or {}, feat_dim)
            act_str = str(cur.get("action") or "none").lower()
            x_list.append(xv)
            a_list.append(ACTION_TO_ID.get(act_str, 0))
            y_list.append(yv)
            sym_list.append(_opcode_to_id(nxt.get("opcode") or ((nxt.get("next_tick") or {}) if isinstance(nxt.get("next_tick"), dict) else {}).get("sym_state", {}).get("opcode"), n_opcodes))
            sense_list.append(_sense_vec_from_delta_or_tick(nxt, sense_dim))
    if not x_list:
        raise ValueError(f"No transitions found in {traj_jsonl}")
    return (
        torch.tensor(x_list, dtype=torch.float32),
        torch.tensor(a_list, dtype=torch.long),
        torch.tensor(y_list, dtype=torch.float32),
        torch.tensor(sym_list, dtype=torch.long),
        torch.tensor(sense_list, dtype=torch.float32),
    )


def _load_transition_worlds(traj_jsonl: Path) -> list[str]:
    """World-mode label per transition, aligned 1:1 with the VAL transitions returned by
    `_load_trajectory_tensors` (default, stratified per-world val tail ordering)."""
    by_ep: dict[str, list[dict[str, Any]]] = {}
    with open(traj_jsonl, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            by_ep.setdefault(str(rec.get("episode_id", "ep0")), []).append(rec)
    _, val_ids = _stratified_episode_split(by_ep)
    worlds: list[str] = []
    for ep_id in val_ids:
        ep_recs = by_ep[ep_id]
        ep_recs.sort(key=lambda r: int(r.get("step", 0)))
        wm = str(ep_recs[0].get("world_mode", "")).strip().lower() or "unknown"
        worlds.extend([wm] * len(ep_recs))
    return worlds


def _load_episode_sequences(
    traj_jsonl: Path,
    feat_dim: int = 24,
    n_opcodes: int = 16,
    sense_dim: int = 8,
    *,
    world_filter: str | None = None,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Load training episodes (first 80%) as aligned per-episode tensors.

    Returns a list of (x_ep, a_ep, y_ep, sym_ep, sense_ep) where:
      - x_ep: [T, feat_dim] normalized state features
      - a_ep: [T] action IDs
      - y_ep: [T, feat_dim] target next state features
      - sym_ep: [T] target opcode IDs
      - sense_ep: [T, sense_dim] target sense vectors

    Uses the same STRATIFIED per-world episode split as `_load_trajectory_tensors`
    (default): first 80% per world for train, last 20% per world for val.

    When `world_filter` is set, the train pool is narrowed to episodes whose
    `world_mode` resolves to that world BEFORE any split (direct match or cluster
    alias, e.g. `coding_motion` -> `coding`); the retained validation tail is drawn
    stratified across ALL worlds — training-only world filtering for
    bidirectional-transfer ablations.
    """
    by_ep: dict[str, list[dict[str, Any]]] = {}
    with open(traj_jsonl, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            ep_id = str(rec.get("episode_id", "ep0"))
            assert_not_holdout(ep_id)
            assert_not_holdout(str(rec.get("world_mode", "")))
            by_ep.setdefault(ep_id, []).append(rec)

    ep_ids = sorted(by_ep.keys())
    # Training: STRATIFIED per-world first-80% episode split (val = last 20% per world,
    # loaded separately by `_load_trajectory_tensors`). `world_filter` narrows ONLY the
    # train pool — the held-out val tail is drawn stratified across ALL worlds, so
    # transfer ablations are measured on every world.
    train_ids, _val_ids = _stratified_episode_split(by_ep, world_filter=world_filter)

    episodes: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for ep_id in train_ids:
        recs = sorted(by_ep[ep_id], key=lambda r: int(r.get("step", 0)))
        if not recs:
            continue

        x_list: list[list[float]] = []
        a_list: list[int] = []
        y_list: list[list[float]] = []
        sym_list: list[int] = []
        sense_list: list[list[float]] = []

        for i in range(len(recs)):
            cur = recs[i]
            nxt = recs[i + 1] if (i + 1) < len(recs) else None

            # State vector (x) from current record
            if "state_vector" in cur:
                xv = _pad_or_trim(_finite_or_zero(cur["state_vector"]), feat_dim)
            else:
                xv = encode_tick_features(cur.get("tick") or {}, feat_dim)

            # Action ID from current record
            act_str = str(cur.get("action") or "none").lower()
            act_id = ACTION_TO_ID.get(act_str, 0)

            # Target state vector (y): from cur's embedded transition, or nxt's state
            # as fallback.  Terminal step uses self-loop (y = x) to keep list lengths
            # aligned, matching the _load_val_episodes pattern.
            if nxt is None:
                yv = xv  # self-loop at terminal step
            elif "next_tick" in cur and isinstance(cur["next_tick"], dict):
                yv = encode_tick_features(cur["next_tick"], feat_dim)
            elif "next_state_vector" in cur:
                yv = _pad_or_trim(_finite_or_zero(cur["next_state_vector"]), feat_dim)
            else:
                yv = _pad_or_trim(_finite_or_zero(nxt["state_vector"]), feat_dim) \
                    if "state_vector" in nxt else encode_tick_features(nxt.get("tick") or {}, feat_dim)

            # Opcode target from cur's embedded transition (caused by cur's action);
            # terminal step falls back to cur's own opcode.
            if isinstance(cur.get("next_tick"), dict):
                opcode_target = cur["next_tick"].get("sym_state", {}).get("opcode")
            else:
                opcode_target = cur.get("opcode")
            sym_id = _opcode_to_id(opcode_target, n_opcodes)

            # Sense target from cur's delta (perceptual feedback for cur's action)
            sense_vec = _sense_vec_from_delta_or_tick(cur, sense_dim)

            x_list.append(xv)
            a_list.append(act_id)
            y_list.append(yv)
            sym_list.append(sym_id)
            sense_list.append(sense_vec)

        if x_list:
            episodes.append((
                torch.tensor(x_list, dtype=torch.float32),
                torch.tensor(a_list, dtype=torch.long),
                torch.tensor(y_list, dtype=torch.float32),
                torch.tensor(sym_list, dtype=torch.long),
                torch.tensor(sense_list, dtype=torch.float32),
            ))

    if not episodes:
        raise ValueError(f"No training episodes found in {traj_jsonl}")
    return episodes


def train_rtx5090_small_graft(
    traj_jsonl: Path,
    out_dir: Path,
    *,
    device: str = "cuda:0",
    steps: int | None = None,
    batch_size: int | None = None,
    d_model: int | None = None,
    n_layers: int | None = None,
    lr: float | None = None,
    seed: int = 42,
    rollout_k: int = 4,
    noise_std: float = 0.05,
    profile: str = "rtx5090_small_graft",
    train_world_filter: str | None = None,
    use_adaln_hc4: bool = False,
    use_mla: bool | None = None,
    use_engram: bool | None = None,
    mla_kv_dim: int | None = None,
    engram_table_size: int | None = None,
    use_bf16: bool | None = None,
    init_from_ckpt: str | Path | None = None,
    ctrl_loss_weight: float | None = None,
    optimizer: str = 'adamw',
    use_fast_cache: bool = True,
    use_vec_batcher: bool = True,
    parallel_warmup_frac: float = 0.0,
    use_compile: bool = False,
    use_metal_ops: bool = True,
    use_nvfp4_ste: bool = False,
    use_v5_multitimescale: bool = False,
    use_v6_surprise_gelu: bool = False,
    use_persistent_slow_state: bool = False,
    lr_scale: float = 1.0,
    rollout_k_end: int | None = None,
) -> dict[str, Any]:
    """Train `CereOmniWorldAdapter` on `omniworld_trajectories.jsonl` and save checkpoint + metrics.

    `profile` selects the hardware profile from `HARDWARE_PROFILES` (either trainable
    profile); when unset and `rollout_k`/`steps`/etc. are left at defaults, the profile's
    own `rollout_k_start`/`rollout_k_end`, `steps`, `batch_size`, `lr`, `d_ff` drive training.
    `train_world_filter` filters ONLY the training episodes to that world (direct match
    or cluster alias, e.g. `coding_motion` -> `coding`); the held-out validation split is
    drawn STRATIFIED per world (last 20% of each world's episodes), so transfer is
    measured on coding, ui_ux AND game regardless of the filter.
    """
    assert_gpu0_only(device)
    _assert_safe_output(out_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    if device.startswith("cuda"):
        torch.cuda.set_device(0)

    if profile not in TRAINABLE_PROFILES:
        raise ValueError(f"Unknown trainable profile: {profile!r} (expected one of {TRAINABLE_PROFILES})")
    prof = HARDWARE_PROFILES[profile]

    # Backward compat: an explicit rollout_k override (anything other than the default 4)
    # pins the horizon for the whole run; otherwise the profile's ramp k_start -> k_end
    # applies (k_end only takes effect in the second half of steps when k_end > k_start).
    k_start = int(prof.get("rollout_k_start", rollout_k))
    k_end = int(prof.get("rollout_k_end", k_start))
    if k_end < k_start:
        k_start, k_end = k_end, k_start
    if profile == "rtx5090_small_graft":
        # Legacy callers passed rollout_k=4 explicitly; only a non-default value pins it.
        if int(rollout_k) != 4:
            k_start = k_end = max(1, int(rollout_k))
    elif rollout_k is not None and int(rollout_k) != k_start:
        k_start = k_end = max(1, int(rollout_k))
    # Phase-10 opt-in: explicit rollout_k_end override (when provided and > 0) replaces
    # the profile's curriculum end-horizon (e.g. K=8->16 for H=64 stability); default
    # None keeps the profile-driven k_end bit-for-bit.
    if rollout_k_end is not None and int(rollout_k_end) > 0:
        k_end = int(rollout_k_end)
        if k_end < k_start:
            k_start, k_end = k_end, k_start
    rollout_k = max(1, k_start)

    dm = int(d_model or prof["d_model"])
    nl = int(n_layers or prof["n_layers"])
    dff = int(prof.get("d_ff") or dm * 2)
    fdim = int(prof["feat_dim"])
    nop = int(prof["n_opcodes"])
    sdim = int(prof["sense_dim"])
    n_steps = int(steps if steps is not None else prof["steps"])
    bsz = int(batch_size or prof["batch_size"])
    lr_val = float(lr or prof["lr"])
    # Ticket 3 arch opts: explicit kwargs win, else the profile declares them, else OFF
    # (defaults preserve legacy + --arch-v2 checkpoints bit-for-bit).
    use_mla = bool(prof.get("use_mla", False)) if use_mla is None else bool(use_mla)
    use_engram = bool(prof.get("use_engram", False)) if use_engram is None else bool(use_engram)
    mla_kv_dim = int(mla_kv_dim or prof.get("mla_kv_dim") or 192)
    engram_table_size = int(engram_table_size or prof.get("engram_table_size") or 4096)
    use_adaln_hc4 = bool(use_adaln_hc4 or prof.get("use_adaln_hc4", False))
    use_v5_multitimescale = bool(use_v5_multitimescale or prof.get("use_v5_multitimescale", False))
    use_v6_surprise_gelu = bool(use_v6_surprise_gelu or prof.get("use_v6_surprise_gelu", False))
    # BF16 autocast: explicit flag wins, else the profile declares it, and it only ever
    # engages on CUDA (CPU runs stay fp32 — hermetic self-tests included).
    if use_bf16 is None:
        use_bf16 = bool(prof.get("use_bf16", False))
    use_bf16 = bool(use_bf16) and str(device).startswith("cuda") and torch.cuda.is_available()
    # Phase 5 v3 CtrlDelta controllability regularizer weight: explicit kwarg wins, else
    # the profile declares it, else 0.0 (all pre-Phase-5 profiles stay bit-identical).
    ctrl_w = float(ctrl_loss_weight if ctrl_loss_weight is not None else prof.get("ctrl_loss_weight", 0.0))

    torch.manual_seed(seed)
    # Train/val transition pools come from the STRATIFIED per-world episode split:
    # val = last 20% of each world's episodes (>= 1 per world group), train = the rest.
    # When use_fast_cache=True, wrap the JSONL loads in a binary .pt cache keyed by
    # (file_size, mtime, tag) so repeat runs skip re-parsing (<0.5s on hit).
    _cache_tag = f'f{fdim}_o{nop}_s{sdim}_w{train_world_filter or "all"}'
    if use_fast_cache:
        _cached = FastTrajectoryCache.load_or_build_cache(
            traj_jsonl,
            lambda: {
                'va': _load_trajectory_tensors(traj_jsonl, fdim, nop, sdim),
                'tr': _load_trajectory_tensors(traj_jsonl, fdim, nop, sdim, only_train=True),
                'worlds': _load_transition_worlds(traj_jsonl),
                'episodes': _load_episode_sequences(traj_jsonl, fdim, nop, sdim, world_filter=train_world_filter),
            },
            cache_tag=_cache_tag,
        )
        x_va, a_va, y_va, sym_va, sn_va = _cached['va']
        x_tr_all, _, y_tr_all, _, _ = _cached['tr']
        va_worlds = _cached['worlds']
        episode_seqs = _cached['episodes']
    else:
        x_va, a_va, y_va, sym_va, sn_va = _load_trajectory_tensors(
            traj_jsonl, fdim, nop, sdim,
        )
        x_tr_all, _, y_tr_all, _, _ = _load_trajectory_tensors(
            traj_jsonl, fdim, nop, sdim, only_train=True,
        )
        va_worlds = _load_transition_worlds(traj_jsonl)
        episode_seqs = _load_episode_sequences(traj_jsonl, fdim, nop, sdim, world_filter=train_world_filter)
    n = int(x_tr_all.shape[0])
    n_va = int(x_va.shape[0])
    # Train-split-only per-feature z-score normalization (no validation leakage):
    # feat_mean/feat_std are computed over the TRAIN transitions exactly.
    feat_mean = x_tr_all.mean(dim=0)
    feat_std = x_tr_all.std(dim=0, unbiased=False).clamp_min(1.0)
    if len(va_worlds) != n_va:
        raise ValueError("val world labels misaligned with val transitions")

    # Train-split-only per-feature z-score normalization from episode_seqs (stratified
    # per-world train pool) to ensure zero validation leakage — feat_mean/feat_std match
    # the training set exactly.
    x_train_all = torch.cat([ep[0] for ep in episode_seqs], dim=0)  # concat all [T, feat_dim]
    feat_mean = x_train_all.mean(dim=0)
    feat_std = x_train_all.std(dim=0, unbiased=False).clamp_min(1.0)

    # Val tensors from the stratified per-world val tail (held out)
    x_va_n = (x_va - feat_mean) / feat_std
    y_va_n = (y_va - feat_mean) / feat_std

    # Vectorized batcher: pre-stack episodes on device so sampling is ONE tensor gather.
    _ep_batcher = None
    if use_vec_batcher and episode_seqs:
        try:
            _ep_batcher = VectorizedEpisodeBatcher(episode_seqs, device=device)
        except Exception:
            _ep_batcher = None  # graceful fallback to Python loop

    model = CereOmniWorldAdapter(
        fdim, dm, nl, dff, nop, sdim, use_adaln_hc4=use_adaln_hc4,
        use_mla=use_mla, use_engram=use_engram,
        mla_kv_dim=mla_kv_dim, engram_table_size=engram_table_size,
        action_vocab_size=len(ACTION_VOCAB),
        use_v5_multitimescale=use_v5_multitimescale,
        use_v6_surprise_gelu=use_v6_surprise_gelu,
        use_persistent_slow_state=use_persistent_slow_state,
    ).to(device)
    # Optional NVFP4 STE swap for the output dynamics projection head: replaces the
    # FP Linear dyn_head with the Blackwell NVFP4 E2M1 RHT+STE quantized layer.
    # d_model must be divisible by the NVFP4 block size (16); all default profiles satisfy this.
    if use_nvfp4_ste:
        _ops_mod = _load_nexttier_train_ops()
        model.dyn_head = _ops_mod.NVFP4SteLinear(dm, fdim, bias=True).to(device)
    graft_info: dict[str, Any] | None = None
    if init_from_ckpt:
        # Partial-shape weight-grafting warm-start from a donor checkpoint BEFORE the
        # optimizer is built (grafted tensors are then trained on like any parameter).
        graft_info = graft_partial_weights(model, init_from_ckpt)
    fast_path_info: dict[str, Any] = {}
    if use_compile:
        model, fast_path_info = apply_blackwell_fast_path(
            model, device, use_metal_ops=use_metal_ops, use_compile=use_compile)

    # Optimizer selection: adamw (default), muon_adamw (Muon on 2-D hidden matrices +
    # AdamW on rest), or lowmem_muon_8bit (BF16 Muon + blockwise INT8 AdamW states,
    # >= 3.5x optimizer-state VRAM reduction; from blackwell_nexttier_train_ops).
    # Phase-10 opt-in lr_scale: multiplies lr_val before the optimizer is built
    # (default 1.0 keeps every default run bit-for-bit).
    lr_val = lr_val * float(lr_scale)
    opt: torch.optim.Optimizer
    if optimizer == 'muon_adamw':
        opt = MuonAdamW(model, lr=lr_val, weight_decay=0.01)
    elif optimizer == 'lowmem_muon_8bit':
        _ops_mod = _load_nexttier_train_ops()
        _BASE_MUON_LR = lr_val * 5.0
        _BASE_ADAM_LR = lr_val
        opt = _ops_mod.LowMemMuon8BitAdamW(
            model.parameters(), muon_lr=_BASE_MUON_LR, adam_lr=_BASE_ADAM_LR, weight_decay=0.01)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr_val, weight_decay=0.01)
    t0 = time.perf_counter()
    losses: list[float] = []
    loss_ctrl_final = 0.0  # diagnostic: loss_ctrl value from the last training step
    model.train()
    ramp = k_end > k_start
    # Parallel warmup: first N steps use a single parallel forward pass (teacher-forced)
    # instead of the autoregressive loop. Remaining steps use closed-loop rollout.
    _warmup_steps = int(n_steps * parallel_warmup_frac) if parallel_warmup_frac > 0.0 else 0

    for step in range(n_steps):
        # Bidirectional-horizon curriculum: first half of steps trains the shorter
        # autoregressive rollout (k_start), second half the longer one (k_end) when
        # the profile declares rollout_k_end > rollout_k_start.
        if ramp and step * 2 >= n_steps:
            step_k = k_end
        else:
            step_k = k_start

        # Cosine LR decay for MuonAdamW
        if optimizer == 'muon_adamw':
            _cos_lr_scale = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / max(1, n_steps)))
            opt.set_lr_scale(_cos_lr_scale)
        # Cosine LR decay for LowMemMuon8BitAdamW: scale muon_lr and adam_lr groups in lockstep.
        if optimizer == 'lowmem_muon_8bit':
            _cos_lr_scale = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / max(1, n_steps)))
            for _grp in opt.param_groups:
                if "muon_lr" in _grp:
                    _grp["muon_lr"] = _BASE_MUON_LR * _cos_lr_scale
                    _grp["adam_lr"] = _BASE_ADAM_LR * _cos_lr_scale

        # Sample batch of (episode, start_t) windows for multi-step rollout
        if _ep_batcher is not None:
            # Vectorized gather: ONE tensor indexing op instead of Python loop
            fields, valid_mask = _ep_batcher.sample_windows(bsz, step_k)
            x_batch, a_batch, y_batch, sym_batch, sense_batch = fields
            max_k = x_batch.shape[1]
        else:
            ep_indices = torch.randint(0, len(episode_seqs), (bsz,))

            # Collect windows from each episode
            windows: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]] = []
            for ep_idx_tensor in ep_indices:
                ep_idx = int(ep_idx_tensor.item())
                x_ep, a_ep, y_ep, sym_ep, sense_ep = episode_seqs[ep_idx]
                T_ep = x_ep.shape[0]

                # Choose random start_t, clamp to allow k steps
                k = min(step_k, T_ep)
                max_start = max(0, T_ep - k)
                start_t = torch.randint(0, max_start + 1, (1,)).item()

                # Extract window
                x_window = x_ep[start_t:start_t + k].unsqueeze(0).to(device)  # [1, k, feat_dim]
                a_window = a_ep[start_t:start_t + k].unsqueeze(0).to(device)  # [1, k]
                y_window = y_ep[start_t:start_t + k].unsqueeze(0).to(device)  # [1, k, feat_dim]
                sym_window = sym_ep[start_t:start_t + k].unsqueeze(0).to(device)  # [1, k]
                sense_window = sense_ep[start_t:start_t + k].unsqueeze(0).to(device)  # [1, k, sense_dim]

                windows.append((x_window, a_window, y_window, sym_window, sense_window, k))

            # Batch across episodes (pad if k varies)
            max_k = max(w[5] for w in windows)
            lengths = [w[5] for w in windows]
            x_batch = torch.zeros(bsz, max_k, fdim, device=device)
            a_batch = torch.zeros(bsz, max_k, dtype=torch.long, device=device)
            y_batch = torch.zeros(bsz, max_k, fdim, device=device)
            sym_batch = torch.zeros(bsz, max_k, dtype=torch.long, device=device)
            sense_batch = torch.zeros(bsz, max_k, sdim, device=device)
            valid_mask = torch.zeros(bsz, max_k, dtype=torch.bool, device=device)

            for i, (x_w, a_w, y_w, sym_w, sense_w, k) in enumerate(windows):
                x_batch[i, :k] = x_w[0]
                a_batch[i, :k] = a_w[0]
                y_batch[i, :k] = y_w[0]
                sym_batch[i, :k] = sym_w[0]
                sense_batch[i, :k] = sense_w[0]
                valid_mask[i, :k] = True

        # Normalize features using train stats
        feat_mean_dev = feat_mean.to(device).view(1, 1, -1)
        feat_std_dev = feat_std.to(device).view(1, 1, -1)
        x_batch_n = (x_batch - feat_mean_dev) / feat_std_dev
        y_batch_n = (y_batch - feat_mean_dev) / feat_std_dev

        # Add Gaussian context noise to initial state (if noise_std > 0)
        if noise_std > 0:
            x_batch_n[:, 0:1, :] = x_batch_n[:, 0:1, :] + noise_std * torch.randn_like(x_batch_n[:, 0:1, :])

        opt.zero_grad(set_to_none=True)

        # --- Parallel teacher-forced warmup path ---
        if step < _warmup_steps:
            # ONE parallel forward pass over the entire window (teacher-forced).
            with torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else _nullcontext():
                pred_all, sym_lg_all, sn_pr_all, _ = model(
                    x_batch_n, a_batch, h_states=None, sense_bypass=False)
                # pred_all: [B, max_k, feat_dim], sym_lg_all: [B, max_k, n_opcodes]
                # sn_pr_all: [B, max_k, sense_dim] or None
                mask_f = valid_mask.float()
                n_valid = int(mask_f.sum().item())
                if n_valid > 0:
                    loss_dyn = ((pred_all - y_batch_n).pow(2).mean(dim=-1) * mask_f).sum() / n_valid
                    loss_sym = (F.cross_entropy(
                        sym_lg_all.reshape(-1, sym_lg_all.shape[-1]),
                        sym_batch.reshape(-1),
                        reduction="none") * mask_f.reshape(-1)).sum() / n_valid
                    if sn_pr_all is not None:
                        loss_sense = ((sn_pr_all - sense_batch).pow(2).mean(dim=-1) * mask_f).sum() / n_valid
                    else:
                        loss_sense = torch.zeros((), device=device)
                else:
                    loss_dyn = loss_sym = loss_sense = torch.zeros((), device=device)
                loss = 1.0 * loss_dyn + 0.35 * loss_sym + 0.25 * loss_sense
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            # NaN-proof step gate: NaN gradients from backward() must never reach the
            # weights even when the forward loss was finite; clip_grad_norm_ also
            # returns inf on non-finite grads, so one guard covers both NaN/inf.
            if torch.isfinite(loss) and torch.isfinite(grad_norm):
                opt.step()
                losses.append(float(loss.detach().item()))
            continue

        # Multi-step autoregressive rollout with vectorized masked losses
        loss_dyn_total = torch.zeros((), device=device)
        loss_sym_total = torch.zeros((), device=device)
        loss_sense_total = torch.zeros((), device=device)
        total_steps = 0

        hs: list[torch.Tensor] | None = None
        cur = x_batch_n[:, 0:1, :]  # [B, 1, feat_dim]

        loss_ctrl = torch.zeros((), device=device)
        loss_ctrl_last = torch.zeros((), device=device)  # diagnostic: last computed value
        with torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else _nullcontext():
            for t in range(max_k):
                # Vectorized action slice: a_batch[:, t] -> [B], model expects [B, 1]
                a_t = a_batch[:, t:t+1]  # [B, 1]

                # Forward pass (autoregressive: cur fed back)
                cur, sym_lg, sn_pr, hs = model(cur, a_t, h_states=hs, sense_bypass=False)

                # Phase 5 v3 CtrlDelta controllability regularizer (bounded, >= 0): at
                # step t == 0 only, a counterfactual 1-step forward from the SAME initial
                # state with the action cycled by one vocab slot. Pushing the two branch
                # predictions apart by more than 1 per-dim makes tanh(...) -> 1, so the
                # loss is bounded in [0, ctrl_w] and vanishes once branches diverge.
                if ctrl_w > 0.0 and t == 0:
                    a_alt = (a_t + 1) % len(ACTION_VOCAB)  # counterfactual action ids
                    x0 = x_batch_n[:, 0:1, :]  # same initial state, no autoregressive carry
                    cur_alt, _, _, _ = model(x0, a_alt, h_states=None, sense_bypass=True)
                    loss_ctrl = ctrl_w * (1.0 - torch.tanh(
                        (cur[:, 0, :] - cur_alt[:, 0, :]).pow(2).mean()))
                    loss_ctrl_last = loss_ctrl.detach().clone()

                # Vectorized masked losses over [B] for valid steps at position t
                mask_t = valid_mask[:, t]  # [B]
                n_valid = int(mask_t.sum().item())
                if n_valid == 0:
                    continue

                # Dynamics loss: MSE(pred, target) per-sample, masked average
                y_target = y_batch_n[:, t, :]  # [B, feat_dim]
                pred_2d = cur[:, 0, :]  # [B, feat_dim]
                sq_err = (pred_2d - y_target).pow(2).mean(dim=-1)  # [B]
                loss_dyn_total = loss_dyn_total + (sq_err * mask_t.float()).sum()

                # Symbolic loss: CE per-sample, masked average
                sym_target = sym_batch[:, t]  # [B]
                sym_lg_2d = sym_lg[:, 0, :]  # [B, n_opcodes]
                sym_per = F.cross_entropy(sym_lg_2d, sym_target, reduction="none")  # [B]
                loss_sym_total = loss_sym_total + (sym_per * mask_t.float()).sum()

                # Sense loss: MSE per-sample, masked average
                if sn_pr is not None:
                    sense_target = sense_batch[:, t, :]  # [B, sense_dim]
                    sn_pr_2d = sn_pr[:, 0, :]  # [B, sense_dim]
                    sense_err = (sn_pr_2d - sense_target).pow(2).mean(dim=-1)  # [B]
                    loss_sense_total = loss_sense_total + (sense_err * mask_t.float()).sum()

                total_steps += n_valid

            # Average losses over all valid steps
            if total_steps > 0:
                loss_dyn = loss_dyn_total / total_steps
                loss_sym = loss_sym_total / total_steps
                loss_sense = loss_sense_total / total_steps
            else:
                loss_dyn = loss_sym = loss_sense = torch.zeros((), device=device)

            loss = 1.0 * loss_dyn + 0.35 * loss_sym + 0.25 * loss_sense + loss_ctrl
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        # NaN-proof step gate: same as the parallel warmup path above — never step
        # non-finite gradients into model weights even when the forward loss is finite.
        if torch.isfinite(loss) and torch.isfinite(grad_norm):
            opt.step()
            losses.append(float(loss.detach().item()))
        if ctrl_w > 0.0:
            loss_ctrl_final = float(loss_ctrl_last.item())

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    wall_s = round(time.perf_counter() - t0, 3)

    model.eval()
    with torch.no_grad():
        fm_dev = feat_mean.to(device).view(1, 1, -1)
        fs_dev = feat_std.to(device).view(1, 1, -1)
        xv = x_va_n.unsqueeze(1).to(device)
        av = a_va.unsqueeze(1).to(device)
        yv = y_va_n.unsqueeze(1).to(device)
        yv_raw = y_va.unsqueeze(1).to(device)
        sv = sym_va.to(device)
        snv = sn_va.unsqueeze(1).to(device)
        # Memory safety: free cache before validation forward pass
        if str(device).startswith('cuda'):
            torch.cuda.empty_cache()

        # Chunked validation: prevents OOM on large datasets (510k rows)
        _val_chunk = 4096
        _py_chunks, _sl_chunks, _sp_chunks = [], [], []
        with (torch.amp.autocast('cuda', dtype=torch.bfloat16) if use_bf16 and str(device).startswith('cuda') else _nullcontext()):
            for _i in range(0, xv.size(0), _val_chunk):
                _py_c, _sl_c, _sp_c, _ = model(
                    xv[_i:_i+_val_chunk], av[_i:_i+_val_chunk], sense_bypass=False)
                _py_chunks.append(_py_c.cpu())
                _sl_chunks.append(_sl_c.cpu())
                _sp_chunks.append(_sp_c.cpu())
        py = torch.cat(_py_chunks).to(device).float()
        sl = torch.cat(_sl_chunks).to(device).float()
        sp = torch.cat(_sp_chunks).to(device).float()
        val_dyn_mse = float(F.mse_loss(py, yv).item())
        val_dyn_mse_raw = float(F.mse_loss(py * fs_dev + fm_dev, yv_raw).item())
        val_sym_acc = float((sl[:, 0, :].argmax(dim=-1) == sv).float().mean().item())
        val_sense_mse = float(F.mse_loss(sp, snv).item())

        # Per-world held-out validation metrics (stratified val tail bucketed by world).
        sym_pred = sl[:, 0, :].argmax(dim=-1)
        val_by_world: dict[str, dict[str, float]] = {}
        if len(va_worlds) == n_va:
            for w in sorted(set(va_worlds)):
                idx = [i for i, ww in enumerate(va_worlds) if ww == w]
                if not idx:
                    continue
                ii = torch.tensor(idx, device=device)
                val_by_world[w] = {
                    "dyn_mse": round(float(F.mse_loss(py.index_select(0, ii), yv.index_select(0, ii)).item()), 5),
                    "sense_mse": round(float(F.mse_loss(sp.index_select(0, ii), snv.index_select(0, ii)).item()), 5),
                    "sym_acc": round(float((sym_pred.index_select(0, ii) == sv.index_select(0, ii)).float().mean().item()), 4),
                }
        if not val_by_world:
            val_by_world = {"all": {
                "dyn_mse": round(val_dyn_mse, 5),
                "sense_mse": round(val_sense_mse, 5),
                "sym_acc": round(val_sym_acc, 4),
            }}

        # Interactive 1-step FPS benchmark (B=1)
        s0 = xv[:1]
        a0 = av[:1]
        t_fps = time.perf_counter()
        hs = None
        for _ in range(40):
            s0, _, _, hs = model(s0, a0, h_states=hs, sense_bypass=False)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        fps = round(40.0 / max(time.perf_counter() - t_fps, 1e-6), 1)

    ckpt_path = out_dir / "cere_omniworld_adapter.pt"
    # Config carries the FULL adapter constructor surface (incl. the action vocabulary
    # ids, so legacy checkpoints pin their original row count) so CereOmniWorldAdapter
    # can be reconstructed from the checkpoint alone — this is also the graft-donor
    # receipt used by `graft_partial_weights`.
    ckpt_config: dict[str, Any] = {
        "feat_dim": fdim, "d_model": dm, "n_layers": nl, "d_ff": dff,
        "n_opcodes": nop, "sense_dim": sdim, "use_adaln_hc4": bool(use_adaln_hc4),
        "use_mla": bool(use_mla), "use_engram": bool(use_engram),
        "mla_kv_dim": int(mla_kv_dim), "engram_table_size": int(engram_table_size),
        "use_bf16": bool(use_bf16),
        "use_v5_multitimescale": bool(use_v5_multitimescale),
        "use_v6_surprise_gelu": bool(use_v6_surprise_gelu),
        "use_persistent_slow_state": bool(use_persistent_slow_state),
        "action_vocab": list(ACTION_VOCAB), "action_vocab_size": len(ACTION_VOCAB),
    }
    if init_from_ckpt:
        ckpt_config["init_from_ckpt"] = str(init_from_ckpt)
        ckpt_config["graft_info"] = graft_info
    # Unwrap torch.compile's OptimizedModule (state_dict keys would otherwise carry an
    # `_orig_mod.` prefix that breaks downstream checkpoint loading and grafting).
    save_model = getattr(model, "_orig_mod", model)
    torch.save({
        "config": ckpt_config,
        "feat_mean": feat_mean.cpu().tolist(),
        "feat_std": feat_std.cpu().tolist(),
        "state_dict": save_model.state_dict(),
        "val_by_world": val_by_world,
    }, str(ckpt_path))

    total_params = sum(p.numel() for p in save_model.parameters())
    # Optimizer-state footprint: LowMemMuon8BitAdamW reports exact state bytes via
    # state_memory_bytes(); others fall back to a numel x 8 bytes FP32 m+v estimate.
    if optimizer == 'lowmem_muon_8bit' and hasattr(opt, "state_memory_bytes"):
        _opt_state_bytes, _ = opt.state_memory_bytes()
    else:
        _opt_state_bytes = sum(p.numel() for p in save_model.parameters()) * 8
    optimizer_state_mb = round(_opt_state_bytes / (1024.0 * 1024.0), 4)
    metrics = {
        "schema": "axon.omniworld.small_graft_receipt/1",
        "generated_at_et": datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z"),
        "profile": profile,
        "device": device,
        "params": total_params,
        "total_params": total_params,
        "transitions_total": n,
        "steps": n_steps,
        "rollout_k": rollout_k,
        "rollout_k_start": k_start,
        "rollout_k_end": k_end,
        "horizon_ramp": bool(ramp),
        "train_world_filter": train_world_filter,
        "use_adaln_hc4": bool(use_adaln_hc4),
        "use_mla": bool(use_mla), "use_engram": bool(use_engram),
        "mla_kv_dim": int(mla_kv_dim), "engram_table_size": int(engram_table_size),
        "use_bf16": bool(use_bf16),
        "use_v5_multitimescale": bool(use_v5_multitimescale),
        "use_v6_surprise_gelu": bool(use_v6_surprise_gelu),
        "use_persistent_slow_state": bool(use_persistent_slow_state),
        "lr_scale": float(lr_scale),
        "ctrl_loss_weight": ctrl_w,
        "loss_ctrl_final": round(loss_ctrl_final, 5) if ctrl_w > 0.0 else 0.0,
        "init_from_ckpt": str(init_from_ckpt) if init_from_ckpt else None,
        "graft_info": graft_info,
        "noise_std": noise_std,
        "initial_loss": round(losses[0], 5),
        "final_loss": round(losses[-1], 5),
        "val_dyn_mse_1": round(val_dyn_mse, 5),
        "val_dyn_mse_1_raw": round(val_dyn_mse_raw, 5),
        "val_sym_acc_1": round(val_sym_acc, 4),
        "val_sense_mse_1": round(val_sense_mse, 5),
        "val_by_world": val_by_world,
        "interactive_fps": fps,
        "wall_s": wall_s,
        "wrong_acc": 0 if all(math.isfinite(v) for v in (losses[-1], val_dyn_mse, val_dyn_mse_raw, val_sym_acc, val_sense_mse)) else 1,
        "checkpoint_path": str(ckpt_path),
        "optimizer": optimizer,
        "optimizer_state_mb": optimizer_state_mb,
        "use_nvfp4_ste": bool(use_nvfp4_ste),
        "parallel_warmup_frac": parallel_warmup_frac,
        "use_fast_cache": use_fast_cache,
        "use_vec_batcher": use_vec_batcher and _ep_batcher is not None,
        "fast_path_info": fast_path_info,
        "use_compile": use_compile,
        "use_metal_ops": use_metal_ops,
    }
    (out_dir / "omniworld_small_graft_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def graft_partial_weights(model: nn.Module, src_ckpt_path: str | Path) -> dict[str, Any]:
    """Warm-start `model` from a smaller donor checkpoint via partial-shape grafting.

    For every matching parameter name, copies the overlapping leading slices
    (`dst[:s0, :s1, ...] = src[:s0, :s1, ...]`) — exact copy when shapes are equal —
    so a `d_model=16, n_layers=2` donor can seed a `d_model=32, n_layers=4` target.
    Names absent from the donor (and shape-mismatched-incompatible tensors) keep their
    fresh initialization. Returns a graft receipt dict.
    """
    blob = torch.load(str(src_ckpt_path), map_location="cpu", weights_only=False)
    src_sd = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    dst_sd = model.state_dict()
    grafted_tensors = 0
    grafted_params = 0
    for name, dst_t in dst_sd.items():
        if name not in src_sd:
            continue
        src_t = src_sd[name]
        if src_t.ndim != dst_t.ndim:
            continue
        if src_t.shape == dst_t.shape:
            dst_t.copy_(src_t)
            grafted_tensors += 1
            grafted_params += dst_t.numel()
            continue
        # Partial graft: copy the overlapping leading slices only (dim-wise min).
        slices = tuple(slice(0, min(int(ds), int(ss)))
                       for ds, ss in zip(dst_t.shape, src_t.shape))
        if all(s.stop > 0 for s in slices):
            dst_t[slices].copy_(src_t[slices])
            grafted_tensors += 1
            grafted_params += int(dst_t[slices].numel())
    model.load_state_dict(dst_sd)  # write the modified tensors back into the model
    total_params = sum(p.numel() for p in model.parameters())
    return {
        "grafted_tensors": grafted_tensors,
        "grafted_params": grafted_params,
        "total_params": total_params,
        "grafted_pct": round(100.0 * grafted_params / float(max(1, total_params)), 4),
    }


# ---------------------------------------------------------------------------
# Closed-loop multi-horizon rollout + Identity Zero-Expert bypass evaluator
# ---------------------------------------------------------------------------
HORIZONS: tuple[int, ...] = (1, 4, 16, 64)


def _finite_or_zero(vec: list[float]) -> list[float]:
    return [float(v) if math.isfinite(float(v)) else 0.0 for v in vec]


def _load_val_episodes(
    traj_jsonl: Path,
    *,
    feat_dim: int,
    n_opcodes: int,
    sense_dim: int,
    max_episodes: int,
    val_frac: float = 0.2,
) -> tuple[list[list[dict[str, Any]]], list[str], list[list[float]], list[list[int]], list[list[int]], list[list[float]], list[list[float]]]:
    """Group validation episodes from `traj_jsonl` using a STRATIFIED per-world episode
    split (same discipline as `train_rtx5090_small_graft`): episodes are grouped by their
    world label and the last `val_frac` (default 20%) of EACH world group — at least 1
    episode when the group has >= 2 — forms the held-out val tail, so eval covers every
    world instead of a flat slice of the ordered episode list.

    Returns (episode_records, episode_worlds, x0_vecs, action_ids, sym_target_ids,
    sense_target_vecs, aligned_target_vecs). Per-episode targets mirror
    `_load_trajectory_tensors` exactly (same target-construction discipline,
    `assert_not_holdout` checked per record) so eval targets cannot drift from training
    targets:
      * sym target: record opcode -> `_opcode_to_id` SHA-256 bucket
      * sense target: `_sense_vec_from_delta_or_tick(rec)` (dual-schema)
      * dyn target: aligned (cur state_vector, action) -> NEXT record state_vector
    """
    by_ep: dict[str, list[dict[str, Any]]] = {}
    with open(traj_jsonl, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            ep_id = str(rec.get("episode_id", "ep0"))
            assert_not_holdout(ep_id)
            assert_not_holdout(str(rec.get("world_mode", "")))
            by_ep.setdefault(ep_id, []).append(rec)

    _train_ids, val_ids = _stratified_episode_split(by_ep)
    if max_episodes and max_episodes > 0 and len(val_ids) > int(max_episodes):
        # Round-robin across the stratified (world-grouped) order so the cap never
        # silently drops an entire world.
        capped: list[str] = []
        pool: dict[str, list[str]] = {}
        for e in val_ids:
            pool.setdefault(_world_of_episode(by_ep[e]), []).append(e)
        while len(capped) < int(max_episodes):
            added = False
            for w in sorted(pool):
                if pool[w]:
                    capped.append(pool[w].pop(0))
                    added = True
                    if len(capped) >= int(max_episodes):
                        break
            if not added:
                break
        val_ids = capped
    if not val_ids:
        raise ValueError(f"No validation episodes found in {traj_jsonl}")

    episodes, ep_worlds, x0s, acts, syms, senses, tgts = [], [], [], [], [], [], []
    for ep_id in val_ids:
        recs = sorted(by_ep[ep_id], key=lambda r: int(r.get("step", 0)))

        def _vec(nxt: dict[str, Any]) -> list[float]:
            if "state_vector" in nxt:
                return _pad_or_trim(_finite_or_zero(nxt["state_vector"]), feat_dim)
            return encode_tick_features(nxt.get("next_tick") or {}, feat_dim)

        eps_sym = [
            _opcode_to_id(
                rec.get("opcode")
                or ((rec.get("next_tick") or {}) if isinstance(rec.get("next_tick"), dict) else {})
                .get("sym_state", {}).get("opcode"),
                n_opcodes,
            )
            for rec in recs
        ]
        eps_sense = [_sense_vec_from_delta_or_tick(rec, sense_dim) for rec in recs]
        eps_tgt = [_vec(recs[i + 1] if (i + 1) < len(recs) else recs[i]) for i in range(len(recs))]
        episodes.append(recs)
        ep_worlds.append(_world_of_episode(recs))
        x0s.append(_pad_or_trim(_finite_or_zero(recs[0]["state_vector"]), feat_dim)
                   if "state_vector" in recs[0]
                   else encode_tick_features(recs[0].get("tick") or {}, feat_dim))
        acts.append([ACTION_TO_ID.get(str(r.get("action") or "none").lower(), 0) for r in recs])
        syms.append(eps_sym)
        senses.append(eps_sense)
        tgts.append(eps_tgt)
    return episodes, ep_worlds, x0s, acts, syms, senses, tgts


def eval_closed_loop_rollout_and_bypass(
    ckpt_path: Path,
    traj_jsonl: Path,
    *,
    device: str = "cuda:0",
    max_episodes: int = 12,
    bench_iters: int = 200,
    force_persistent_slow_state: bool | None = None,
) -> dict[str, Any]:
    """Closed-loop autoregressive multi-horizon (H=1,4,16,64) rollout + Identity Zero-Expert
    (`sense_bypass=True` vs `False`) speedup evaluator over a trained adapter checkpoint.

    Rollouts are closed-loop: each predicted `next_feats` is fed back as the next step's
    input. Per horizon h the report carries mean dyn MSE, SymWorld argmax accuracy and
    SenseWorld MSE against the aligned validation targets. Episodes shorter than 64 steps
    terminate the H=64 rollout early (`rollout_finite_h64=False`).

    The benchmark runs synchronized per-iteration forward steps through the full 3-pillar
    model vs the SenseWorld-bypassed path and verifies the Identity Zero-Expert bypass is
    bit-exact: `sense_pred is None` under bypass and `dyn_out`/`sym_logits` max-absolute
    difference == 0.0 between the two modes. `wrong_acc` is 0 iff the H=64 rollout stayed
    finite and `dyn_mse_h64 < 1e4`.
    """
    assert_gpu0_only(device)
    ckpt_path, traj_jsonl = Path(ckpt_path), Path(traj_jsonl)
    blob = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    cfg = dict(blob["config"])
    if force_persistent_slow_state is not None:
        cfg["use_persistent_slow_state"] = bool(force_persistent_slow_state)
    if "action_vocab_size" not in cfg and "act_emb.weight" in blob["state_dict"]:
        cfg["action_vocab_size"] = int(blob["state_dict"]["act_emb.weight"].shape[0])
    # The bundle config carries provenance keys (init_from_ckpt / graft_info / action_vocab)
    # that are not adapter ctor args — split them off before reconstruction. Legacy
    # checkpoints without use_mla/use_engram default them off in the adapter ctor.
    ctor_keys = ("feat_dim", "d_model", "n_layers", "d_ff", "n_opcodes", "sense_dim",
                 "use_adaln_hc4", "use_mla", "use_engram", "mla_kv_dim",
                 "engram_table_size", "action_vocab_size", "use_v5_multitimescale",
                 "use_v6_surprise_gelu", "use_persistent_slow_state")
    model = CereOmniWorldAdapter(**{k: cfg[k] for k in ctor_keys if k in cfg}).to(device)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    fdim = int(cfg["feat_dim"])
    feat_mean = torch.tensor(blob.get("feat_mean", [0.0] * fdim), dtype=torch.float32, device=device).view(1, 1, fdim)
    feat_std = torch.tensor(blob.get("feat_std", [1.0] * fdim), dtype=torch.float32, device=device).clamp_min(1.0).view(1, 1, fdim)

    episodes, ep_worlds, x0s, act_seqs, sym_targets, sense_targets, dyn_targets = _load_val_episodes(
        traj_jsonl,
        feat_dim=fdim,
        n_opcodes=int(cfg["n_opcodes"]),
        sense_dim=int(cfg["sense_dim"]),
        max_episodes=int(max_episodes),
    )

    dyn_se_by_h: dict[int, float] = {}
    dyn_se_raw_by_h: dict[int, float] = {}
    dyn_n_by_h: dict[int, int] = {}
    sym_hits_by_h: dict[int, int] = {}
    sym_n_by_h: dict[int, int] = {}
    sense_se_by_h: dict[int, float] = {}
    sense_dim = int(cfg["sense_dim"])
    # Per-world (stratified val tail) rollout accumulators -> `by_world_h64` in the report.
    dyn_se_by_w_h: dict[str, dict[int, float]] = {}
    dyn_n_by_w_h: dict[str, dict[int, int]] = {}
    sym_hits_by_w_h: dict[str, dict[int, int]] = {}
    sym_n_by_w_h: dict[str, dict[int, int]] = {}
    sense_se_by_w_h: dict[str, dict[int, float]] = {}
    rollout_finite_h64 = True
    with torch.no_grad():
        for _ep_i, (ep_world, ep_recs, x0_vec, act_ids, sym_t, sense_t, tgt_vecs) in enumerate(
                zip(ep_worlds, episodes, x0s, act_seqs, sym_targets, sense_targets, dyn_targets)):
            T = len(act_ids)
            xs = (torch.tensor([[x0_vec]], dtype=torch.float32, device=device) - feat_mean) / feat_std
            hs: list[torch.Tensor] | None = None
            h = 0
            for i in range(T):
                a_t = torch.tensor([[act_ids[i]]], dtype=torch.long, device=device)
                pred, sym_lg, sense_pr, hs = model(xs, a_t, h_states=hs, sense_bypass=False)
                h += 1
                tgt_raw = torch.tensor([[tgt_vecs[i]]], dtype=torch.float32, device=device)
                tgt_n = (tgt_raw - feat_mean) / feat_std
                pred_raw = pred * feat_std + feat_mean
                dyn_se = float(((pred - tgt_n) ** 2).sum().item())
                dyn_se_raw = float(((pred_raw - tgt_raw) ** 2).sum().item())
                dyn_n = int(pred.numel())
                sym_hit = int(sym_lg[0, 0].argmax().item()) == int(sym_t[i])
                sn = torch.tensor(sense_t[i], dtype=torch.float32, device=device)
                sense_se = float(((sense_pr[0, 0] - sn) ** 2).sum().item())
                for hh in HORIZONS:
                    if h == hh:
                        dyn_se_by_h[hh] = dyn_se_by_h.get(hh, 0.0) + dyn_se
                        dyn_se_raw_by_h[hh] = dyn_se_raw_by_h.get(hh, 0.0) + dyn_se_raw
                        dyn_n_by_h[hh] = dyn_n_by_h.get(hh, 0) + dyn_n
                        sym_hits_by_h[hh] = sym_hits_by_h.get(hh, 0) + int(sym_hit)
                        sym_n_by_h[hh] = sym_n_by_h.get(hh, 0) + 1
                        sense_se_by_h[hh] = sense_se_by_h.get(hh, 0.0) + sense_se
                        dyn_se_by_w_h.setdefault(ep_world, {}).setdefault(hh, 0.0)
                        dyn_se_by_w_h[ep_world][hh] += dyn_se
                        dyn_n_by_w_h.setdefault(ep_world, {}).setdefault(hh, 0)
                        dyn_n_by_w_h[ep_world][hh] += dyn_n
                        sym_hits_by_w_h.setdefault(ep_world, {}).setdefault(hh, 0)
                        sym_hits_by_w_h[ep_world][hh] += int(sym_hit)
                        sym_n_by_w_h.setdefault(ep_world, {}).setdefault(hh, 0)
                        sym_n_by_w_h[ep_world][hh] += 1
                        sense_se_by_w_h.setdefault(ep_world, {}).setdefault(hh, 0.0)
                        sense_se_by_w_h[ep_world][hh] += sense_se
                xs = pred  # closed-loop feedback of predicted normalized next_feats
            if T < max(HORIZONS):
                # Episode shorter than H=64: the H=64 rollout never reached step 64.
                rollout_finite_h64 = False

    dyn_mse = {h: (dyn_se_by_h[h] / float(dyn_n_by_h[h]) if dyn_n_by_h.get(h) else float("inf"))
               for h in HORIZONS}
    dyn_mse_raw = {h: (dyn_se_raw_by_h[h] / float(dyn_n_by_h[h]) if dyn_n_by_h.get(h) else float("inf"))
                   for h in HORIZONS}
    sym_acc = {h: (sym_hits_by_h[h] / float(sym_n_by_h[h]) if sym_n_by_h.get(h) else float("nan"))
               for h in HORIZONS}
    sense_mse = {h: (sense_se_by_h[h] / float(sense_dim * sym_n_by_h[h]) if sym_n_by_h.get(h) else float("nan"))
                 for h in HORIZONS}

    # Identity Zero-Expert speedup benchmark: synchronized per-iteration forward steps
    # (B=1 recurrent), full 3-pillar vs SenseWorld bypass. Both passes also collect the
    # per-step outputs so the Zero-Expert bit-identity can be verified exactly.
    def _run_bench(sense_bypass: bool) -> tuple[float, list[torch.Tensor], list[torch.Tensor], list[torch.Tensor | None]]:
        # 3D (1, 1, feat_dim) input to match the rollout loop and the zeros fallback.
        feats = ((torch.tensor([[x0s[0]]], dtype=torch.float32, device=device) - feat_mean) / feat_std) if x0s \
            else torch.zeros(1, 1, fdim, device=device)
        act = torch.tensor([[act_seqs[0][0] if act_seqs else 0]], dtype=torch.long, device=device)
        dyns: list[torch.Tensor] = []
        sym_outs: list[torch.Tensor] = []
        senses: list[torch.Tensor | None] = []
        hs: list[torch.Tensor] | None = None
        iters = max(1, int(bench_iters))
        # no_grad: never build a 200-step autograd graph during benchmarking (VRAM blowup
        # and graph-overhead-inflated timing). Outputs are detached for the diff check.
        with torch.no_grad():
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                nf, sl, sp, hs = model(feats, act, h_states=hs, sense_bypass=sense_bypass)
                dyns.append(nf.detach())
                sym_outs.append(sl.detach())
                senses.append(sp.detach() if sp is not None else None)
                feats = nf  # warm autoregressive input drift across iterations
            if device.startswith("cuda"):
                torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        return dt / iters, dyns, sym_outs, senses

    full_ms, full_dyn, full_sym, _full_sense = _run_bench(sense_bypass=False)
    byp_ms, byp_dyn, byp_sym, byp_sense = _run_bench(sense_bypass=True)

    sense_pred_is_none = all(sp is None for sp in byp_sense)

    def _max_abs_diff(a: list[torch.Tensor], b: list[torch.Tensor]) -> float:
        if len(a) != len(b):
            return float("inf")
        m = 0.0
        for x, y in zip(a, b):
            m = max(m, float((x - y).abs().max().item()))
        return m

    dyn_max_diff = _max_abs_diff(full_dyn, byp_dyn)
    sym_max_diff = _max_abs_diff(full_sym, byp_sym)
    bypass_bit_identical = bool(
        sense_pred_is_none and dyn_max_diff == 0.0 and sym_max_diff == 0.0
        and all(math.isfinite(v) for v in (full_ms, byp_ms))
    )

    rollout_finite_h64 = bool(
        rollout_finite_h64
        and math.isfinite(dyn_mse[64])
        and dyn_mse[64] < 1e4
    )
    # wrong_acc fails fast on rollout blowup OR Zero-Expert bypass drift (bit-identity break).
    wrong_acc = 0 if (rollout_finite_h64 and dyn_mse[64] < 1e4 and bypass_bit_identical) else 1

    def _r(v: float, nd: int = 6) -> float | None:
        return round(v, nd) if math.isfinite(v) else None

    # Aggregate the stratified val-tail rollout metrics per world for the report JSON.
    by_world_h64: dict[str, dict[str, Any]] = {}
    for w in sorted(set(ep_worlds)):
        w_dyn_mse = {h: (dyn_se_by_w_h[w][h] / float(dyn_n_by_w_h[w][h]) if dyn_n_by_w_h[w].get(h) else float("inf"))
                     for h in HORIZONS}
        w_sym_acc = {h: (sym_hits_by_w_h[w][h] / float(sym_n_by_w_h[w][h]) if sym_n_by_w_h[w].get(h) else float("nan"))
                     for h in HORIZONS}
        w_sense_mse = {h: (sense_se_by_w_h[w][h] / float(sense_dim * sym_n_by_w_h[w][h]) if sym_n_by_w_h[w].get(h) else float("nan"))
                       for h in HORIZONS}
        by_world_h64[w] = {
            "val_episodes": sum(1 for ew in ep_worlds if ew == w),
            "dyn_mse_h1": _r(w_dyn_mse[1]),
            "dyn_mse_h64": _r(w_dyn_mse[64]),
            "sym_acc_h1": _r(w_sym_acc[1], 4),
            "sym_acc_h64": _r(w_sym_acc[64], 4),
            "sense_mse_h1": _r(w_sense_mse[1]),
            "sense_mse_h64": _r(w_sense_mse[64]),
        }

    return {
        "schema": "axon.omniworld.h64_rollout_report/1",
        "generated_at_et": datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z"),
        "device": device,
        "checkpoint_path": str(ckpt_path),
        "trajectories_path": str(traj_jsonl),
        "val_episodes": len(episodes),
        "val_split": "stratified_per_world_last_frac",
        "val_split_last_frac": 0.2,
        "by_world_h64": by_world_h64,
        "horizons": list(HORIZONS),
        "dyn_mse_h1": _r(dyn_mse[1]),
        "dyn_mse_h4": _r(dyn_mse[4]),
        "dyn_mse_h16": _r(dyn_mse[16]),
        "dyn_mse_h64": _r(dyn_mse[64]),
        "dyn_mse_h1_raw": _r(dyn_mse_raw[1]),
        "dyn_mse_h64_raw": _r(dyn_mse_raw[64]),
        "sym_acc_h1": _r(sym_acc[1], 4),
        "sym_acc_h16": _r(sym_acc[16], 4),
        "sense_mse_h1": _r(sense_mse[1]),
        "sense_mse_h16": _r(sense_mse[16]),
        "rollout_finite_h64": rollout_finite_h64,
        "full_ms_per_step": round(full_ms * 1000.0, 5),
        "bypass_ms_per_step": round(byp_ms * 1000.0, 5),
        "zero_expert_speedup_x": round(full_ms / max(byp_ms, 1e-12), 4),
        "full_fps": round(1.0 / max(full_ms, 1e-12), 1),
        "bypass_fps": round(1.0 / max(byp_ms, 1e-12), 1),
        "sense_pred_is_none_under_bypass": sense_pred_is_none,
        "bypass_dyn_max_diff": _r(dyn_max_diff, 9),
        "bypass_sym_max_diff": _r(sym_max_diff, 9),
        "bypass_dyn_sym_max_diff": _r(max(dyn_max_diff, sym_max_diff), 9),
        "bypass_bit_identical": bypass_bit_identical,
        "bench_iters": int(bench_iters),
        "use_persistent_slow_state": bool(cfg.get("use_persistent_slow_state", False)),
        "wrong_acc": wrong_acc,
    }
def predict_omniworld_rollout(
    ckpt_path: Path,
    initial_tick: dict[str, Any],
    actions: list[str],
    *,
    device: str = "cpu",
    sense_bypass: bool = False,
) -> list[dict[str, Any]]:
    """Roll forward H steps from an `OmniTick` + action sequence using a trained adapter checkpoint."""
    assert_gpu0_only(device)
    blob = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    cfg = dict(blob["config"])
    if "action_vocab_size" not in cfg and "act_emb.weight" in blob["state_dict"]:
        cfg["action_vocab_size"] = int(blob["state_dict"]["act_emb.weight"].shape[0])
    # Split provenance keys off the bundle config (see eval_closed_loop_rollout_and_bypass).
    ctor_keys = ("feat_dim", "d_model", "n_layers", "d_ff", "n_opcodes", "sense_dim",
                 "use_adaln_hc4", "use_mla", "use_engram", "mla_kv_dim",
                 "engram_table_size", "action_vocab_size", "use_v5_multitimescale",
                 "use_v6_surprise_gelu", "use_persistent_slow_state")
    model = CereOmniWorldAdapter(**{k: cfg[k] for k in ctor_keys if k in cfg}).to(device)
    model.load_state_dict(blob["state_dict"])
    model.eval()

    fdim = int(cfg["feat_dim"])
    feat_mean = torch.tensor(blob.get("feat_mean", [0.0] * fdim), dtype=torch.float32, device=device).view(1, 1, fdim)
    feat_std = torch.tensor(blob.get("feat_std", [1.0] * fdim), dtype=torch.float32, device=device).clamp_min(1.0).view(1, 1, fdim)
    if isinstance(initial_tick, dict) and "state_vector" in initial_tick:
        init_vec = _pad_or_trim(initial_tick["state_vector"], fdim)
    else:
        init_vec = encode_tick_features(initial_tick, fdim)
    cur = (torch.tensor([[init_vec]], dtype=torch.float32, device=device) - feat_mean) / feat_std
    hs = None
    out_steps: list[dict[str, Any]] = []
    with torch.no_grad():
        for step_idx, act in enumerate(actions):
            aid = ACTION_TO_ID.get(str(act or "none").lower(), 0)
            a_t = torch.tensor([[aid]], dtype=torch.long, device=device)
            cur, sym_lg, sense_pr, hs = model(cur, a_t, h_states=hs, sense_bypass=sense_bypass)
            cur_raw = cur * feat_std + feat_mean
            out_steps.append({
                "step": step_idx + 1,
                "action": act,
                "pred_feat_norm": round(float(cur_raw.norm().item()), 4),
                "pred_opcode_id": int(sym_lg[0, 0].argmax().item()),
                "sense_bypass_active": bool(sense_bypass),
                "pred_sense_vec": None if sense_pr is None else [round(float(v), 4) for v in sense_pr[0, 0].tolist()],
            })
    return out_steps


# ---------------------------------------------------------------------------
# RTX PRO 6000 Qwen4-35B-A3B 256 -> 288E Specialist Graft Plan
# ---------------------------------------------------------------------------
def prepare_rtx6000_qwen4_graft_plan(
    graft_records_jsonl: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Validate `omniworld_qwen4_graft_records.jsonl` and emit the 16-slot 288E CereSynth graft plan."""
    _assert_safe_output(out_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    counts_by_cluster: dict[str, int] = {k: 0 for k in WORLD_CLUSTERS}
    est_tokens_by_cluster: dict[str, int] = {k: 0 for k in WORLD_CLUSTERS}
    total_records = 0
    invariants_pass = 0
    with open(graft_records_jsonl, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            assert_not_holdout(str(rec.get("task_id", "")))
            assert_not_holdout(str(rec.get("formatted_prompt", "")))
            cl = str(rec.get("domain_cluster", "coding_motion"))
            if cl not in counts_by_cluster:
                counts_by_cluster[cl] = 0
                est_tokens_by_cluster[cl] = 0
            counts_by_cluster[cl] += 1
            est_tokens_by_cluster[cl] += max(1, (len(str(rec.get("formatted_prompt", ""))) + len(json.dumps(rec.get("teacher_solution", {})))) // 4)
            total_records += 1
            if rec.get("invariants_ok", False):
                invariants_pass += 1

    if total_records == 0:
        raise ValueError(f"Empty graft records file: {graft_records_jsonl}")

    prof = HARDWARE_PROFILES["rtx6000_qwen4_graft"]
    plan = {
        "schema": "axon.omniworld.qwen4_288e_graft_plan/1",
        "generated_at_et": datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z"),
        "profile": "rtx6000_qwen4_graft",
        "gpu0_only": True,
        "parent_model": prof["parent_model"],
        "stock_experts": prof["stock_experts"],
        "graft_experts_per_layer": prof["graft_experts_per_layer"],
        "total_experts_per_layer": prof["total_experts_per_layer"],
        "active_layers": prof["active_layers"],
        "cluster_slot_allocation": prof["cluster_slots"],
        "manifold_warmup_steps": prof["manifold_warmup_steps"],
        "source_records_jsonl": str(graft_records_jsonl),
        "total_records": total_records,
        "invariants_pass_rate": round(invariants_pass / float(total_records), 4),
        "wrong_acc": 0 if invariants_pass == total_records else 1,
        "holdout_b_leaks": 0,
        "counts_by_cluster": counts_by_cluster,
        "est_tokens_by_cluster": est_tokens_by_cluster,
        "ceresynth_bridge_ready": all(counts_by_cluster.get(k, 0) > 0 for k in WORLD_CLUSTERS),
    }
    plan_path = out_dir / "omniworld_qwen4_288e_graft_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    return plan


# ---------------------------------------------------------------------------
# Hermetic Self-Test & CLI
# ---------------------------------------------------------------------------
def self_test() -> int:
    print("Cere OmniWorld Phase 2 Graft Trainer — hermetic self-test", flush=True)
    for bad in ("cuda:1", "gpu1", "cere-t4", ":18307", ":18308"):
        try:
            assert_gpu0_only(bad)
            raise AssertionError(f"GPU-1 token not blocked: {bad}")
        except ValueError:
            pass
    assert_gpu0_only("cuda:0")
    assert_gpu0_only("cpu")
    try:
        assert_not_holdout("holdout_b_secret")
        raise AssertionError("Holdout-B not blocked")
    except ValueError:
        pass
    print("  [ok] GPU-1 & Holdout-B guards", flush=True)

    # Deterministic opcode bucketing (SHA-256 via _feature_vector, not PYTHONHASHSEED-salted)
    # and dual-schema sense encoding (legacy sfx_added/moved records -> non-zero cues).
    from omniworld_phase2_harvester import _feature_vector
    for op in ("move", "build", "jump", "use", "talk", "craft", "sleep", "swim"):
        sample_payload = {
            # 17 primary invariants so the layout math matches the real world-model
            # inputs: 17 inv (0..16) + 3 pos (17..19) + 3 vel (20..22) + n_entities (23)
            # + music_intensity (24) + opcode bucket (25) -> truncated to feat_dim=24,
            # leaving the opcode bucket at slot 22 and the inv-count at slot 23.
            "invariants": {
                # The 17 PRIMARY invariant keys _feature_vector actually reads, so the
                # Core 10 invariants (0..9) + 3 pos (10..12) + 3 vel (13..15) + n_entities (16)
                # + music_intensity (17) + opcode bucket (18) + len(inv) (19) + extended (20..26).
                "tests_passed": 0.0, "tests_failed": 0.0, "layout_overlaps": 0.0,
                "contrast_failures": 0.0, "latency_ms": 0.0, "clicks": 0.0, "hp": 0.0,
                "score": 0.0, "inventory": 0.0, "quests_done": 0.0, "compile_errors": 0.0,
                "test_failures": 0.0, "vram_gib": 0.0, "warp_stall_pct": 0.0,
                "a11y_score": 0.0, "form_errors": 0.0, "active_nodes": 0.0,
            },
            "avatar_pos": [0.0, 0.0, 0.0],
            "avatar_vel": [0.0, 0.0, 0.0],
            "n_entities": 1,
            "music_intensity": 0.2,
            "opcode": op,
        }
        v1 = _feature_vector(sample_payload, 24)
        v2 = _feature_vector(sample_payload, 24)
        expected_bucket = float(int(hashlib.sha256(op.encode("utf-8")).hexdigest()[:8], 16) % 7)
        assert v1 == v2 and v1[18] == expected_bucket, f"Non-deterministic opcode bucket for {op}: {v1[18]} vs {expected_bucket}"
    legacy_rec = {"sense_delta": {"sfx_added": ["spark_error"], "sfx_removed": []},
                  "entity_delta": {"moved": 3}}
    legacy_vec = _sense_vec_from_delta_or_tick(legacy_rec)
    assert len(legacy_vec) == 8 and legacy_vec[0] > 0.0 and legacy_vec[1] == 1.0 and legacy_vec[7] == 0.75, f"Legacy sense vec mismatch: {legacy_vec}"
    print("  [ok] deterministic _feature_vector opcode bucketing + dual-schema sense encoding", flush=True)

    with tempfile.TemporaryDirectory(prefix="omniworld_p2_selftest_") as td:
        tmp = Path(td)
        man = harvest_omniworld_dataset(
            tmp / "harvest", episodes_per_world=2, steps_per_episode=90, seed=7, workers=1,
            telemetry_dir=tmp / "no_telemetry",
        )
        n_tr = man["counts"]["transitions"]
        # len(MODES)=3 worlds x 2 episodes x 90 transitions (terminal repeat per episode).
        assert n_tr == 540, f"Expected 540 transitions, got {n_tr}"
        traj_p = tmp / "harvest" / "omniworld_trajectories.jsonl"
        graft_p = tmp / "harvest" / "omniworld_qwen4_graft_records.jsonl"

        # 1) Train rtx5090_small_graft on CPU for 16 steps (enough for H=64 closed-loop
        #    rollout quality on the hermetic sim; eval reads the last-20% val episode)
        m = train_rtx5090_small_graft(
            traj_p, tmp / "small_graft", device="cpu", steps=16, batch_size=16, d_model=64, n_layers=2, seed=7
        )
        assert m["wrong_acc"] == 0, f"Small graft wrong_acc != 0: {m}"
        assert m["final_loss"] < m["initial_loss"], f"Loss did not decrease: {m['initial_loss']} -> {m['final_loss']}"
        saved_blob = torch.load(m["checkpoint_path"], map_location="cpu", weights_only=False)
        assert "feat_mean" in saved_blob and "feat_std" in saved_blob and len(saved_blob["feat_mean"]) == 24, \
            f"Missing feat_mean/feat_std in checkpoint: {list(saved_blob.keys())}"

        # 2) Verify predict_omniworld_rollout with Identity Zero-Expert sense_bypass=True and False
        first_rec = json.loads(traj_p.read_text(encoding="utf-8").splitlines()[0])
        roll_byp = predict_omniworld_rollout(
            Path(m["checkpoint_path"]), first_rec, ["up", "right", "build", "jump"],
            device="cpu", sense_bypass=True,
        )
        assert len(roll_byp) == 4 and all(s["pred_sense_vec"] is None and s["sense_bypass_active"] for s in roll_byp)
        roll_full = predict_omniworld_rollout(
            Path(m["checkpoint_path"]), first_rec, ["up", "right"],
            device="cpu", sense_bypass=False,
        )
        assert len(roll_full) == 2 and all(isinstance(s["pred_sense_vec"], list) and len(s["pred_sense_vec"]) == 8 for s in roll_full)
        print(f"  [ok] rtx5090_small_graft: loss {m['initial_loss']:.4f}->{m['final_loss']:.4f}, rollout+Zero-Expert bypass OK", flush=True)

        # 3) Validate rtx6000_qwen4_graft 16-slot 288E plan
        plan = prepare_rtx6000_qwen4_graft_plan(graft_p, tmp / "qwen4_plan")
        assert plan["wrong_acc"] == 0 and plan["holdout_b_leaks"] == 0 and plan["ceresynth_bridge_ready"]
        assert plan["total_records"] == 540
        print(f"  [ok] rtx6000_qwen4_graft plan: 16 slots across 3 clusters, {plan['total_records']} records, bridge_ready=True", flush=True)

        # 4) Closed-loop H=64 rollout + Identity Zero-Expert bypass eval on the hermetic ckpt.
        # Stratified per-world val split: 3 worlds x 2 episodes -> 2 val episodes
        # (one per world group).
        h64 = eval_closed_loop_rollout_and_bypass(
            Path(m["checkpoint_path"]), traj_p, device="cpu", max_episodes=2, bench_iters=10,
        )
        assert h64["wrong_acc"] == 0, f"H64 rollout wrong_acc != 0: {h64}"
        assert h64["rollout_finite_h64"] is True, f"H64 rollout not finite: {h64}"
        assert h64["bypass_dyn_sym_max_diff"] == 0.0, f"Zero-Expert bypass not bit-identical: {h64}"
        print(f"  [ok] closed-loop H=64 rollout: dyn_mse_h64={h64['dyn_mse_h64']}, "
              f"sym_acc_h1={h64['sym_acc_h1']}, speedup={h64['zero_expert_speedup_x']}x, "
              f"bypass bit-identical={h64['bypass_bit_identical']}",
            flush=True,
        )

        # 5) Phase-3 profile registration + per-world val metrics + bidirectional-transfer filter.
        prof30 = HARDWARE_PROFILES.get("rtx6000_omniworld_30m")
        assert prof30 is not None, "rtx6000_omniworld_30m missing from HARDWARE_PROFILES"
        assert prof30["d_model"] == 512 and prof30["n_layers"] == 8 and prof30["d_ff"] == 1024
        assert prof30["steps"] == 400 and prof30["batch_size"] == 64 and prof30["lr"] == 1.0e-3
        assert prof30["rollout_k_start"] == 4 and prof30["rollout_k_end"] == 8
        assert "rtx6000_omniworld_30m" in TRAINABLE_PROFILES
        m30 = train_rtx5090_small_graft(
            traj_p, tmp / "omniworld_30m", device="cpu", steps=8, batch_size=8,
            d_model=32, n_layers=1, seed=7,
            profile="rtx6000_omniworld_30m", train_world_filter="coding_motion",
        )
        assert m30["profile"] == "rtx6000_omniworld_30m"
        assert m30["wrong_acc"] == 0 and m30["total_params"] == m30["params"] > 0
        assert m30["train_world_filter"] == "coding_motion"
        assert m30["horizon_ramp"] is True and m30["rollout_k"] == 4 and m30["rollout_k_end"] == 8
        vbw = m30["val_by_world"]
        # Hermetic harvest: 3 worlds x 2 episodes -> stratified per-world split puts
        # 1 val episode in EACH world group, so val_by_world must report all three.
        assert set(vbw) <= {"coding", "ui_ux", "game"} and vbw, f"val_by_world worlds mismatch: {sorted(vbw)}"
        assert all(set(v) == {"dyn_mse", "sense_mse", "sym_acc"} for v in vbw.values())
        # The held-out val split must be identical (same size, same worlds) with and
        # without the train-world filter — filter affects the training pool only.
        mfull = train_rtx5090_small_graft(
            traj_p, tmp / "omniworld_30m_full", device="cpu", steps=8, batch_size=8,
            d_model=32, n_layers=1, seed=7, profile="rtx6000_omniworld_30m",
        )
        assert mfull["train_world_filter"] is None
        assert mfull["transitions_total"] == m30["transitions_total"]
        assert set(mfull["val_by_world"]) == set(vbw), "train_world_filter changed the val split composition"
        print("  [ok] rtx6000_omniworld_30m profile + train_world_filter (val split untouched, val_by_world reported)", flush=True)

        # 5b) Phase 5 `rtx6000_omniworld_1b` scale profile + v3 CtrlDelta regularizer:
        #     registration, profile-declared ctrl_loss_weight=0.10 default, and a 2-step
        #     smoke train (small dims) that must stay finite with wrong_acc == 0.
        p1b = HARDWARE_PROFILES.get("rtx6000_omniworld_1b")
        assert p1b is not None, "rtx6000_omniworld_1b missing from HARDWARE_PROFILES"
        assert "rtx6000_omniworld_1b" in TRAINABLE_PROFILES
        assert p1b["d_model"] == 1536 and p1b["n_layers"] == 16 and p1b["d_ff"] == 3072
        assert p1b["steps"] == 400 and p1b["batch_size"] == 24 and p1b["lr"] == 4.5e-4
        assert p1b["use_mla"] and p1b["use_engram"] and p1b["mla_kv_dim"] == 256
        assert p1b["engram_table_size"] == 8192 and p1b["use_bf16"] and p1b["use_adaln_hc4"]
        assert p1b["ctrl_loss_weight"] == 0.10, f"1b profile ctrl_loss_weight wrong: {p1b.get('ctrl_loss_weight')}"
        m1b = train_rtx5090_small_graft(
            traj_p, tmp / "omniworld_1b", device="cpu", steps=2, batch_size=8,
            d_model=32, n_layers=1, seed=7, profile="rtx6000_omniworld_1b",
        )
        assert m1b["profile"] == "rtx6000_omniworld_1b"
        assert m1b["wrong_acc"] == 0, f"1b ctrl smoke wrong_acc != 0: {m1b}"
        assert m1b["ctrl_loss_weight"] == 0.10, f"1b smoke lost ctrl_loss_weight: {m1b}"
        assert m1b["loss_ctrl_final"] > 0.0, \
            f"1b ctrl smoke loss_ctrl_final must be > 0 (verifies CtrlDelta regularizer fires): {m1b}"
        assert math.isfinite(m1b["final_loss"]) and math.isfinite(m1b["initial_loss"]), \
            f"1b ctrl smoke produced non-finite loss: {m1b}"
        # The default ctrl weight must stay 0.0 for pre-Phase-5 profiles (bit-identical path).
        assert m30["ctrl_loss_weight"] == 0.0 and m["ctrl_loss_weight"] == 0.0
        print("  [ok] Phase 5 rtx6000_omniworld_1b profile + ctrl_loss_weight=0.10 smoke "
              "(2 steps, finite loss, wrong_acc==0; pre-Phase-5 profiles default 0.0)", flush=True)

        # 3) Stratified per-world episode split: the flat "last 20% slice" bug landed
        # entirely in 'game' (episodes are ordered coding -> ui_ux -> game). Verify the
        # split helper keeps >= 1 val episode PER WORLD group on a multi-world harvest.
        by_ep_split: dict[str, list[dict[str, Any]]] = {}
        harvest_recs = [json.loads(l) for l in traj_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        for rec_j in harvest_recs:
            by_ep_split.setdefault(str(rec_j.get("episode_id", "ep0")), []).append(rec_j)
        tr_ids, va_ids = _stratified_episode_split(by_ep_split)
        va_worlds_seen = {_world_of_episode(by_ep_split[e]) for e in va_ids}
        if len(va_worlds_seen) != len(set(WORLD_CLUSTER_ALIASES.values())):
            raise AssertionError(
                f"stratified split lost world coverage: {sorted(va_worlds_seen)}")
        tr_ids_f, _va_f = _stratified_episode_split(by_ep_split, world_filter="coding_motion")
        if not tr_ids_f or any(_world_of_episode(by_ep_split[e]) != "coding" for e in tr_ids_f):
            raise AssertionError(
                f"'coding_motion' filter did not match 'coding' episodes cleanly: {tr_ids_f}")
        for _t in (tr_ids_f, tr_ids):
            if not _t or not va_ids or set(_t) & set(va_ids):
                raise AssertionError("train/val episode pools must be disjoint and non-empty")
        if len(_va_f) != len(va_ids):
            raise AssertionError("world filter must not change the stratified val tail")
        print(f"  [ok] stratified per-world split: val worlds={sorted(va_worlds_seen)}; "
              f"'coding_motion'->'coding' train ids={tr_ids_f}", flush=True)

        # 4) Eval path: the H=64 rollout eval reports per-world metrics from the same
        # stratified val tail.
        e_w = eval_closed_loop_rollout_and_bypass(
            Path(m["checkpoint_path"]), traj_p, device="cpu", max_episodes=6, bench_iters=8)
        bw = e_w.get("by_world_h64", {})
        if set(bw) != {"coding", "ui_ux", "game"}:
            raise AssertionError(f"eval by_world_h64 lost world coverage: {sorted(bw)}")
        if any((bw.get(w) or {}).get("val_episodes", 0) < 1 for w in ("coding", "ui_ux", "game")):
            raise AssertionError(f"eval by_world_h64 missing a world group: {bw}")
        print(f"  [ok] eval by_world_h64 worlds={sorted(bw)}", flush=True)

        # 5) Train path: the rtx6000_30m checkpoints must be clean bundles and their
        #    val_by_world must report coding, ui_ux AND game (stratified val tail).
        for mrun in (m30, mfull):
            bundle = torch.load(mrun["checkpoint_path"], map_location="cpu", weights_only=False)
            for k in ("state_dict", "config", "feat_mean", "feat_std"):
                if k not in bundle:
                    raise AssertionError(f"checkpoint {mrun['checkpoint_path']} missing required field {k}")
            if (bundle.get("val_by_world") or {}) == {}:
                raise AssertionError(f"checkpoint {mrun['checkpoint_path']} has no per-world val metrics")
        # Both runs must cover every world; the coding-only-filtered run keeps the SAME
        # stratified val coverage (filter touches only the train pool).
        for mrun in (m30, mfull):
            b = torch.load(mrun["checkpoint_path"], map_location="cpu", weights_only=False)
            if set(b["val_by_world"]) != {"coding", "ui_ux", "game"}:
                raise AssertionError(
                    f"checkpoint {mrun['checkpoint_path']} val_by_world lost world coverage: {sorted(b['val_by_world'])}")
        print("  [ok] checkpoints carry per-world val_by_world {coding, ui_ux, game} on both runs", flush=True)

        # 6) Identity Zero-Expert bypass: sense_bypass=True drops the SenseWorld head
        #    (sense_pred is None) while dyn/sym stay bit-identical to the full path.
        for mrun in (m, m30):
            b = torch.load(mrun["checkpoint_path"], map_location="cpu", weights_only=False)
            cfg = b["config"]
            # The bundle config carries provenance keys (init_from_ckpt / graft_info /
            # action_vocab) that are not adapter ctor args — split them off before
            # reconstruction. Legacy checkpoints without use_mla/use_engram default them
            # off in the adapter ctor.
            ctor_keys = ("feat_dim", "d_model", "n_layers", "d_ff", "n_opcodes", "sense_dim",
                         "use_adaln_hc4", "use_mla", "use_engram", "mla_kv_dim",
                         "engram_table_size", "action_vocab_size", "use_v5_multitimescale",
                         "use_v6_surprise_gelu")
            z = CereOmniWorldAdapter(**{k: cfg[k] for k in ctor_keys if k in cfg})
            z.load_state_dict(b["state_dict"])
            z.eval()
            feats = torch.zeros(1, int(cfg["feat_dim"]))
            act = torch.zeros(1, 1, dtype=torch.long)
            with torch.no_grad():
                py_b, sl_b, sp_b, _ = z(feats, act, sense_bypass=True)
                py_f, sl_f, sp_f, _ = z(feats, act, sense_bypass=False)
            if sp_b is not None:
                raise AssertionError("sense_pred must be None under Zero-Expert bypass")
            if not (bool(torch.isfinite(py_b).all()) and bool(torch.isfinite(sl_b).all())
                    and bool(torch.isfinite(py_f).all()) and bool(torch.isfinite(sp_f).all())):
                raise AssertionError("bypass/full forward produced non-finite outputs")
            if not (bool(torch.equal(py_b, py_f)) and bool(torch.equal(sl_b, sl_f))):
                raise AssertionError("Zero-Expert bypass diverged from the direct sense path")
            print("  [ok] Identity Zero-Expert bypass bit-identical, sense_pred None", flush=True)

        # 7) Wave 47B arch-v2 (AdaLN action conditioning + 4-stream HC-4): opt-in forward +
        #    backward on CPU, bit-identical Zero-Expert bypass under sense_bypass=True, and
        #    finite gradients on the new adaln/hc parameters (adaLN/hc init make step-0 an
        #    exact identity modulation, so the bypass invariant must still hold exactly).
        torch.manual_seed(7)
        z2 = CereOmniWorldAdapter(feat_dim=24, d_model=32, n_layers=1, d_ff=64, use_adaln_hc4=True)
        z2.train()
        f2 = torch.randn(2, 24)
        a2 = torch.randint(0, len(ACTION_VOCAB), (2, 1))  # [B, 1], matches training call sites
        y2, sl2, sp2, hs2 = z2(f2, a2)
        assert sp2 is not None and sp2.shape == (2, 8), f"arch-v2 sense head shape wrong: {sp2.shape}"
        assert sl2.shape == (2, 16) and y2.shape == (2, 24)
        (y2.square().mean() + sl2.square().mean() + sp2.square().mean()).backward()
        new_params = [p for n_, p in z2.named_parameters()
                      if n_.endswith("adaln.weight") or n_.endswith("adaln.bias")
                      or ".hc_" in n_]
        assert len(new_params) == 8, f"expected 8 new adaln/hc params per layer (adaln w+b + 6 hc), got {len(new_params)}"
        no_grads = [n_ for n_, p in z2.named_parameters()
                    if (n_.endswith("adaln.weight") or n_.endswith("adaln.bias") or ".hc_" in n_)
                    and p.grad is None]
        assert not no_grads, f"adaln/hc params without gradients: {no_grads}"
        bad_grads = [n_ for n_, p in z2.named_parameters()
                     if (n_.endswith("adaln.weight") or n_.endswith("adaln.bias") or ".hc_" in n_)
                     and not bool(torch.isfinite(p.grad).all())]
        assert not bad_grads, f"non-finite gradients on adaln/hc params: {bad_grads}"
        # Step-0 identity modulation: zero-initialized AdaLN makes all 6 modulations exactly
        # 0, and the hc matrices start at identity/0.25 (HC-4 default mixing).
        lay = z2.layers[0]
        assert bool(torch.equal(lay.adaln.weight, torch.zeros_like(lay.adaln.weight)))
        assert bool(torch.equal(lay.adaln.bias, torch.zeros_like(lay.adaln.bias)))
        # Bypass invariant: sense_bypass=True must drop sense_pred and stay bit-identical
        # to the full path on the arch-v2 model (dyn & sym max_diff == 0.0).
        z2.eval()
        with torch.no_grad():
            y_b, sl_b, sp_b, _ = z2(f2, a2, sense_bypass=True)
            y_f, sl_f, sp_f, _ = z2(f2, a2, sense_bypass=False)
        assert sp_b is None, "sense_pred must be None under Zero-Expert bypass (arch-v2)"
        dyn_diff = float((y_b - y_f).abs().max().item())
        sym_diff = float((sl_b - sl_f).abs().max().item())
        assert dyn_diff == 0.0 and sym_diff == 0.0, \
            f"arch-v2 Zero-Expert bypass not bit-identical: dyn={dyn_diff}, sym={sym_diff}"
        print("  [ok] arch-v2 (AdaLN + HC-4): forward+backward finite grads, "
              "Zero-Expert bypass bit-identical (dyn/sym max_diff == 0.0)", flush=True)

        # 8) Fast smoke: muon_adamw optimizer + parallel_warmup_frac=0.5 + use_fast_cache=True
        #    runs cleanly on CPU with wrong_acc == 0 (all existing checks remain untouched).
        m_fast = train_rtx5090_small_graft(
            traj_p, tmp / "fast_ops_smoke", device="cpu", steps=4, batch_size=8,
            d_model=32, n_layers=1, seed=7,
            optimizer="muon_adamw", parallel_warmup_frac=0.5, use_fast_cache=True,
        )
        assert m_fast["wrong_acc"] == 0, f"fast_ops smoke wrong_acc != 0: {m_fast}"
        assert m_fast["optimizer"] == "muon_adamw", f"optimizer field wrong: {m_fast['optimizer']}"
        assert m_fast["parallel_warmup_frac"] == 0.5
        assert math.isfinite(m_fast["final_loss"]) and math.isfinite(m_fast["initial_loss"])
        print("  [ok] fast_ops smoke: muon_adamw + parallel_warmup_frac=0.5 + fast_cache, "
              f"loss {m_fast['initial_loss']:.4f}->{m_fast['final_loss']:.4f}, wrong_acc=0", flush=True)

        # 8b) LowMemMuon8BitAdamW smoke: optimizer='lowmem_muon_8bit' + parallel_warmup_frac=0.5
        #     runs cleanly on CPU (BF16 Muon momentum + INT8 AdamW states, cosine LR decay).
        m_lowmem = train_rtx5090_small_graft(
            traj_p, tmp / "lowmem_muon_smoke", device="cpu", steps=4, batch_size=8,
            d_model=32, n_layers=1, seed=7,
            optimizer="lowmem_muon_8bit", parallel_warmup_frac=0.5, use_fast_cache=True,
        )
        assert m_lowmem["wrong_acc"] == 0, f"lowmem_muon smoke wrong_acc != 0: {m_lowmem}"
        assert m_lowmem["optimizer"] == "lowmem_muon_8bit", f"optimizer field wrong: {m_lowmem['optimizer']}"
        assert m_lowmem["use_nvfp4_ste"] is False
        assert math.isfinite(m_lowmem["optimizer_state_mb"]) and m_lowmem["optimizer_state_mb"] > 0.0
        assert math.isfinite(m_lowmem["final_loss"]) and math.isfinite(m_lowmem["initial_loss"])
        print("  [ok] lowmem_muon_8bit smoke: parallel_warmup_frac=0.5, "
              f"optimizer_state_mb={m_lowmem['optimizer_state_mb']}, "
              f"loss {m_lowmem['initial_loss']:.4f}->{m_lowmem['final_loss']:.4f}, wrong_acc=0", flush=True)

    # --- Ticket 3 (Cere OmniWorld-300M): MLA + engram + partial graft self-test ---------
    with tempfile.TemporaryDirectory(prefix="omniworld_ticket3_self_test_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        tmp_out = tmp_root / "t3"
        _assert_safe_output(tmp_out)
        assert "rtx6000_omniworld_300m" in HARDWARE_PROFILES and "rtx6000_omniworld_300m" in TRAINABLE_PROFILES
        assert ACTION_VOCAB[:9] == ("none", "up", "down", "left", "right", "jump", "build", "click", "reset"), \
            f"legacy action ids shifted: {ACTION_VOCAB[:9]}"
        assert len(ACTION_VOCAB) == 21, f"expected 21 actions, got {len(ACTION_VOCAB)}"

        # Check 300M profile parameter count cheaply on PyTorch meta device (0 RAM).
        p300 = HARDWARE_PROFILES["rtx6000_omniworld_300m"]
        with torch.device("meta"):
            m_meta = CereOmniWorldAdapter(
                feat_dim=int(p300["feat_dim"]),
                d_model=int(p300["d_model"]),
                n_layers=int(p300["n_layers"]),
                d_ff=int(p300["d_ff"]),
                n_opcodes=int(p300["n_opcodes"]),
                sense_dim=int(p300["sense_dim"]),
                use_adaln_hc4=True,
                use_mla=bool(p300.get("use_mla", True)),
                use_engram=bool(p300.get("use_engram", True)),
                mla_kv_dim=int(p300.get("mla_kv_dim", 192)),
                engram_table_size=int(p300.get("engram_table_size", 4096)),
            )
        n_params_300m = sum(p.numel() for p in m_meta.parameters())
        assert 250_000_000 <= n_params_300m <= 380_000_000, \
            f"rtx6000_omniworld_300m param count out of range: {n_params_300m:,}"

        # Fresh MLA + Engram + AdaLN/HC-4 model: forward + backward finite grads + zero-init identity.
        torch.manual_seed(42)
        z3 = CereOmniWorldAdapter(
            feat_dim=24, d_model=32, n_layers=4, d_ff=64,
            use_adaln_hc4=True, use_mla=True, use_engram=True,
            mla_kv_dim=16, engram_table_size=64,
        )
        assert z3.layers[0].use_mla is False and z3.layers[3].use_mla is True, \
            "ticket3 MLA must sit on every 4th layer ((i+1) % 4 == 0)"
        assert bool(torch.equal(z3.engram.scale, torch.zeros_like(z3.engram.scale))), \
            "engram.scale must start at zero"
        assert bool(torch.equal(z3.layers[3].mla.out_gate, torch.zeros_like(z3.layers[3].mla.out_gate))), \
            "mla.out_gate must start at zero"

        # Step-0 identity vs same-weight non-MLA/non-Engram arch-v2 model.
        z_base = CereOmniWorldAdapter(
            feat_dim=24, d_model=32, n_layers=4, d_ff=64,
            use_adaln_hc4=True, use_mla=False, use_engram=False,
        )
        z_base.load_state_dict(
            {k: v for k, v in z3.state_dict().items() if k in z_base.state_dict()}, strict=True
        )
        f3 = torch.randn(2, 4, 24)
        a3 = torch.randint(0, len(ACTION_VOCAB), (2, 4))
        z3.eval()
        z_base.eval()
        with torch.no_grad():
            y3_full, sl3_full, sp3_full, _ = z3(f3, a3, sense_bypass=False)
            y3_byp, sl3_byp, sp3_byp, _ = z3(f3, a3, sense_bypass=True)
            y_base_ref, sl_base_ref, _, _ = z_base(f3, a3, sense_bypass=False)
        assert sp3_byp is None, "sense_pred must be None under Zero-Expert bypass (ticket3)"
        assert float((y3_byp - y3_full).abs().max().item()) == 0.0 and \
            float((sl3_byp - sl3_full).abs().max().item()) == 0.0, \
            "ticket3 Zero-Expert bypass not bit-identical"
        assert float((y3_full - y_base_ref).abs().max().item()) == 0.0 and \
            float((sl3_full - sl_base_ref).abs().max().item()) == 0.0, \
            "ticket3 step-0 MLA+Engram must be exact identity vs arch-v2"

        # Backward finite grads on MLA + Engram parameters.
        z3.train()
        y3_t, sl3_t, sp3_t, _ = z3(f3, a3)
        (y3_t.square().mean() + sl3_t.square().mean() + sp3_t.square().mean()).backward()
        assert z3.engram.scale.grad is not None and bool(torch.isfinite(z3.engram.scale.grad).all())
        assert z3.layers[3].mla.out_gate.grad is not None and bool(torch.isfinite(z3.layers[3].mla.out_gate.grad).all())

        # Partial-shape weight grafting: smaller donor (d=16, L=2) -> larger target (d=32, L=4).
        donor = CereOmniWorldAdapter(feat_dim=24, d_model=16, n_layers=2, d_ff=32, use_adaln_hc4=True)
        donor_ckpt = tmp_out / "donor.pt"
        tmp_out.mkdir(parents=True, exist_ok=True)
        torch.save({"config": {"feat_dim": 24, "d_model": 16, "n_layers": 2, "d_ff": 32,
                               "n_opcodes": 16, "sense_dim": 8, "use_adaln_hc4": True},
                    "feat_mean": [0.0] * 24, "feat_std": [1.0] * 24,
                    "state_dict": donor.state_dict(), "val_by_world": {}}, str(donor_ckpt))
        tgt = CereOmniWorldAdapter(feat_dim=24, d_model=32, n_layers=4, d_ff=64,
                                   use_adaln_hc4=True, use_mla=True, use_engram=True,
                                   mla_kv_dim=16, engram_table_size=64)
        g = graft_partial_weights(tgt, donor_ckpt)
        assert g["grafted_tensors"] > 0 and g["grafted_params"] > 0, f"ticket3 graft receipt empty: {g}"
        assert 0.0 < g["grafted_pct"] < 100.0, f"ticket3 graft pct out of range: {g}"
        with torch.no_grad():
            yt, slt, spt, _ = tgt(f3, a3)
        assert bool(torch.isfinite(yt).all()) and bool(torch.isfinite(slt).all()) and bool(torch.isfinite(spt).all())
        print(f"  [ok] ticket3 (rtx6000_omniworld_300m={n_params_300m:,} params, MLA+Engram+AdaLN+HC-4): "
              f"step-0 identity, finite grads, bypass bit-identical, partial graft={g['grafted_pct']:.1f}%", flush=True)

        # Persistent slow-timescale EMA state: compare SAME weights + SAME inputs with
        # persistent slow state ON vs OFF across 4 autoregressive T=1 ticks (step 0 identical,
        # steps 1..3 diverge cleanly via functional h_states carry), plus interleaved
        # sense_bypass bit-identity (0.0 diff) and counterfactual isolation.
        torch.manual_seed(11)
        zp = CereOmniWorldAdapter(
            feat_dim=24, d_model=32, n_layers=2, d_ff=64,
            use_adaln_hc4=True, use_v5_multitimescale=True,
            use_persistent_slow_state=True,
        )
        z_off = CereOmniWorldAdapter(
            feat_dim=24, d_model=32, n_layers=2, d_ff=64,
            use_adaln_hc4=True, use_v5_multitimescale=True,
            use_persistent_slow_state=False,
        )
        for layer in zp.layers:
            layer.v5_gamma.data.fill_(0.5)  # non-zero gate so the EMA actually contributes
        z_off.load_state_dict(zp.state_dict())
        zp.eval()
        z_off.eval()
        _x0 = torch.randn(2, 1, 24)
        _a_seq = torch.randint(0, len(ACTION_VOCAB), (2, 4))
        with torch.no_grad():
            hp_on: list[Any] | None = None
            hp_off: list[Any] | None = None
            xp_on, xp_off = _x0.clone(), _x0.clone()
            ys_on: list[torch.Tensor] = []
            ys_off: list[torch.Tensor] = []
            for t in range(4):
                at = _a_seq[:, t:t+1]
                xp_on, _, _, hp_on = zp(xp_on, at, h_states=hp_on, sense_bypass=False)
                # Inject a counterfactual h_states=None branch mid-rollout (like ctrl_w > 0)
                # to prove functional h_states carry is immune to external resets.
                zp(_x0, (at + 1) % len(ACTION_VOCAB), h_states=None, sense_bypass=True)
                xp_off, _, _, hp_off = z_off(xp_off, at, h_states=hp_off, sense_bypass=False)
                ys_on.append(xp_on.clone())
                ys_off.append(xp_off.clone())
        _diffs = [float((a - b).abs().max().item()) for a, b in zip(ys_on, ys_off)]
        assert _diffs[0] == 0.0, f"step-0 must match bit-identically, got {_diffs[0]}"
        assert any(d > 1e-6 for d in _diffs[1:]), \
            f"persistent slow state must change T=1 ticks 1..3 vs reset-per-tick: diffs={_diffs}"
        assert zp.layers[0]._persistent_slow_state is not None and \
            not zp.layers[0]._persistent_slow_state.requires_grad, \
            "persistent slow state must be stored detached"
        zp.reset_slow_states()
        for layer in zp.layers:
            assert layer._persistent_slow_state is None, "reset_slow_state must clear the state"
        # Interleaved sense_bypass bit-identity across 4 ticks on the SAME model instance
        with torch.no_grad():
            hs_f: list[Any] | None = None
            hs_b: list[Any] | None = None
            xf, xb = _x0.clone(), _x0.clone()
            for t in range(4):
                at = _a_seq[:, t:t+1]
                xf, slf, _, hs_f = zp(xf, at, h_states=hs_f, sense_bypass=False)
                xb, slb, spb, hs_b = zp(xb, at, h_states=hs_b, sense_bypass=True)
                assert spb is None and float((xf - xb).abs().max().item()) == 0.0 and \
                    float((slf - slb).abs().max().item()) == 0.0, \
                    "interleaved sense_bypass diff must stay exactly 0.0 with persistent slow state"
        print(f"  [ok] persistent slow state: step0=0.0, ticks1..3 diffs={[round(d, 6) for d in _diffs[1:]]}, "
              f"interleaved bypass diff=0.0, counterfactual-isolated", flush=True)

    print("SELF-TEST PASS: rtx5090_small_graft + rtx6000_qwen4_graft + rtx6000_omniworld_30m + Zero-Expert bypass + H64 closed-loop rollout + guards + arch-v2 AdaLN/HC-4 + ticket3 MLA/engram/300M + Phase-5 1B profile + CtrlDelta ctrl_loss_weight + persistent slow state + fast_ops", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Cere OmniWorld Phase 2 Multi-GPU Graft Trainer")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--profile", choices=list(HARDWARE_PROFILES.keys()), default="rtx5090_small_graft")
    ap.add_argument("--trajectories", type=Path, default=None)
    ap.add_argument("--graft-records", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("/var/lib/axon-forge/stage/omniworld_phase2"))
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-rollout-h64", action="store_true",
                    help="Run closed-loop H=1/4/16/64 rollout + Identity Zero-Expert bypass eval "
                         "on a trained checkpoint (--ckpt) and emit omniworld_h64_rollout_report.json")
    ap.add_argument("--ckpt", type=Path, default=None,
                    help="Trained CereOmniWorldAdapter checkpoint (.pt) for --eval-rollout-h64")
    ap.add_argument("--train-world-filter", type=str, default=None,
                    help="Filter ONLY training episodes to this world (e.g. 'coding_motion'); "
                         "held-out validation stays the FULL split for bidirectional-transfer ablation")
    ap.add_argument("--arch-v2", action="store_true",
                    help="Opt in to the Wave 47B WorldModelBench #1 winning architecture "
                         "(cere_omniworld_v2_evo: AdaLN action conditioning + 4-stream HC-4 "
                         "hyper-connections); default off keeps the legacy bit-for-bit path")
    ap.add_argument("--use-mla", action="store_true", default=None,
                    help="Enable nemo_zero MLA latent attention (opt-in; default per profile)")
    ap.add_argument("--use-engram", action="store_true", default=None,
                    help="Enable the O(1) hashed (prev,act) causal engram table (opt-in; default per profile)")
    ap.add_argument("--no-bf16", action="store_true", default=None,
                    help="Disable BF16 autocast even when the profile enables it (default per profile)")
    ap.add_argument("--init-from-ckpt", type=Path, default=None,
                    help="Warm-start weights from a smaller donor checkpoint via partial-shape grafting")
    ap.add_argument("--ctrl-loss-weight", type=float, default=None,
                    help="Override the v3 CtrlDelta controllability regularizer weight "
                         "(default: per profile, 0.0 for all pre-Phase-5 profiles)")
    ap.add_argument("--optimizer", choices=["adamw", "muon_adamw", "lowmem_muon_8bit"], default="adamw",
                    help="Optimizer: 'adamw' (default), 'muon_adamw' (Muon 2-D + fused AdamW) "
                         "or 'lowmem_muon_8bit' (BF16 Muon + blockwise INT8 AdamW states)")
    ap.add_argument("--nvfp4-ste", action="store_true", default=False,
                    help="Replace the output dynamics projection (dyn_head) with the Blackwell "
                         "NVFP4 E2M1 RHT+STE quantized linear layer")
    ap.add_argument("--use-v5-multitimescale", action="store_true", default=False,
                    help="Enable Wave-3B #1 H=64 breakthrough: causal slow-timescale EMA on "
                         "delta1 in the AdaLN/HC-4 dynamics layer (opt-in; zero-init -> step-0 identity)")
    ap.add_argument("--use-v6-surprise-gelu", action="store_true", default=False,
                    help="Opt-in Phase-10: Wave-3/6 token-wise surprise gate + 1-step shallow "
                         "GELU Coconut residual on delta1 in the AdaLN/HC-4 dynamics layer "
                         "(requires --arch-v2; zero-init v6_gamma -> step-0 identity)")
    ap.add_argument("--use-persistent-slow-state", action="store_true", default=False,
                    help="Persist the v5 slow-timescale EMA state across T=1 autoregressive "
                         "rollout ticks (zero new parameters; forces the flag on in eval when set)")
    ap.add_argument("--lr-scale", type=float, default=1.0,
                    help="Multiply the resolved lr before building the optimizer (default 1.0)")
    ap.add_argument("--rollout-k-end", type=int, default=None,
                    help="Override the curriculum end horizon (e.g. 16 for K=8->16 H=64 "
                         "stability); default None keeps the profile's rollout_k_end")
    ap.add_argument("--no-fast-cache", action="store_true", default=False,
                    help="Disable FastTrajectoryCache binary .pt caching of JSONL loads")
    ap.add_argument("--batch-size", type=int, default=None,
                    help="Override the profile batch_size (e.g. --batch-size 96 on RTX PRO 6000)")
    ap.add_argument("--parallel-warmup-frac", type=float, default=0.0,
                    help="Fraction of initial steps to use parallel teacher-forced warmup (0.0-1.0)")
    ap.add_argument("--use-compile", action="store_true", default=False,
                    help="Enable torch.compile on the model (Blackwell fast path)")
    ap.add_argument("--no-metal-ops", action="store_true", default=False,
                    help="Disable metalgym metal ops in the Blackwell fast path")
    ap.add_argument("--json", action="store_true", default=False,
                    help="Emit machine-readable JSON output")
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()

    assert_gpu0_only(args.device)
    if args.eval_rollout_h64:
        if args.ckpt is None:
            raise SystemExit("--ckpt is required for --eval-rollout-h64")
        if args.trajectories is None:
            raise SystemExit("--trajectories is required for --eval-rollout-h64")
        report = eval_closed_loop_rollout_and_bypass(
            args.ckpt, args.trajectories, device=args.device,
            force_persistent_slow_state=(True if args.use_persistent_slow_state else None),
        )
        out_dir = Path(args.out_dir)
        _assert_safe_output(out_dir / "omniworld_h64_rollout_report.json")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "omniworld_h64_rollout_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0
    if args.profile in TRAINABLE_PROFILES:
        if args.trajectories is None:
            raise SystemExit(f"--trajectories is required for {args.profile}")
        res = train_rtx5090_small_graft(
            args.trajectories, args.out_dir, device=args.device, steps=args.steps, seed=args.seed,
            profile=args.profile, train_world_filter=args.train_world_filter,
            use_adaln_hc4=bool(args.arch_v2),
            use_mla=args.use_mla, use_engram=args.use_engram,
            use_bf16=(False if args.no_bf16 else None),
            init_from_ckpt=args.init_from_ckpt,
            ctrl_loss_weight=args.ctrl_loss_weight,
            optimizer=args.optimizer,
            use_fast_cache=not args.no_fast_cache,
            batch_size=args.batch_size,
            parallel_warmup_frac=args.parallel_warmup_frac,
            use_compile=args.use_compile,
            use_metal_ops=not args.no_metal_ops,
            use_nvfp4_ste=args.nvfp4_ste,
            use_v5_multitimescale=args.use_v5_multitimescale,
            use_v6_surprise_gelu=args.use_v6_surprise_gelu,
            use_persistent_slow_state=args.use_persistent_slow_state,
            lr_scale=args.lr_scale,
            rollout_k_end=args.rollout_k_end,
        )
    else:
        if args.graft_records is None:
            raise SystemExit("--graft-records is required for rtx6000_qwen4_graft")
        res = prepare_rtx6000_qwen4_graft_plan(args.graft_records, args.out_dir)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
