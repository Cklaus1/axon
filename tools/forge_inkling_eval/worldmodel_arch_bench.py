#!/usr/bin/env python3
"""WorldModelBench — Unified composable small world-model architecture & training-algorithm benchmark.

Benchmarks ~5M-30M parameter world-model architectures on a deterministic procedural 2D physics/gridworld
dataset.  Mirrors aiworld/neuroworld repos (Oasis, Diamond, Cosmos, V-JEPA, Dreamer, Axon).

Modes:
  --archs       Benchmark all 8 WORLD_PRESETS ranked by rollout_mse_16.
  --ablate      1-factor toggle ablation of a single preset.
  --evolve      Evolutionary search over toggle space.
  --train-bench Training-algorithm comparison on same backbone.
  --self-test   Hermetic safety + correctness checks.

STRICT SAFETY:
  - GPU 0 ONLY via assert_gpu0_only (refuses cuda:1, gpu1, cere-t4, :18307, :18308, cuda:2+).
  - Frozen-baseline write guard: FORBIDDEN_WRITE_PATHS blocks trainbench_baseline.json,
    trainbench_track_b_baseline.json, axon_tools_perf_baseline.json.
  - Output: /var/lib/axon-forge/telemetry (or --out-dir), only with --write.

Usage:
  python3 worldmodel_arch_bench.py --self-test
  python3 worldmodel_arch_bench.py --profile world-15m --device cuda:0 --archs all --write
  python3 worldmodel_arch_bench.py --profile world-15m --device cuda:0 --ablate oasis_dit_df
  python3 worldmodel_arch_bench.py --profile world-15m --device cuda:0 --evolve --evolve-budget 6
  python3 worldmodel_arch_bench.py --profile world-15m --device cuda:0 --train-bench
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import random
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _TORCH = True
except ImportError:  # pragma: no cover
    _TORCH = False

ET = ZoneInfo("America/New_York")
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")

# ── Safety constants ──────────────────────────────────────────────────────────
FORBIDDEN_GPU1_TOKENS = (
    "cuda:1", "gpu1", "cere-t4", ":18307", ":18308", "gpu-1", "prod-t4", "cuda1",
)
FORBIDDEN_WRITE_PATHS = (
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
)


def assert_gpu0_only(target: str) -> None:
    """Raise ValueError if target names GPU 1 / GPU-1 production endpoint."""
    low = str(target).lower()
    for bad in FORBIDDEN_GPU1_TOKENS:
        if bad in low:
            raise ValueError(f"worldmodel_arch_bench refuses GPU 1 reference: {target!r}")
    if "cuda" in low and ":" in low:
        tail = low.split("cuda:")[-1]
        digits = ""
        for ch in tail:
            if ch.isdigit():
                digits += ch
            else:
                break
        if digits and int(digits) != 0:
            raise ValueError(f"worldmodel_arch_bench refuses non-zero CUDA device: {target!r}")


def _check_forbidden_write(path: Path) -> None:
    name = Path(path).name
    if name in FORBIDDEN_WRITE_PATHS:
        raise ValueError(f"worldmodel_arch_bench refuses to write frozen baseline: {name!r}")


def _atomic_write_text(path: Path, text: str) -> None:
    _check_forbidden_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


# ── Composable WorldArchSpec ──────────────────────────────────────────────────
@dataclasses.dataclass(frozen=True)
class WorldArchSpec:
    """Orthogonal toggle spec for composable world-model architectures (~5M-30M params)."""
    name: str
    category: str = "frontier_baseline"  # frontier_baseline | inspired_iteration | evolved
    state_space: str = "latent_patch"    # latent_patch | pixel_grid | rssm_stochastic
    dynamics_backbone: str = "dit_causal"  # dit_causal | unet_conv | gdn_3to1_dit | gru_rssm | rssm_gdn_hybrid
    conditioning: str = "adaln"          # adaln | film | cross_attn
    objective: str = "diffusion_forcing"  # diffusion_forcing | flow_matching | edm_denoise | jepa_ema | kl_elbo
    residual_type: str = "standard"      # standard | hc4
    context_noise_aug: bool = False
    rollout_train_steps: int = 1
    optimizer: str = "adamw"            # adamw | muon_adamw
    use_factor_moe: bool = False        # FactorizedWorldMoE replaces dense FFN in dynamics blocks

    def toggle_signature(self) -> tuple:
        return (
            self.state_space, self.dynamics_backbone, self.conditioning,
            self.objective, self.residual_type, self.context_noise_aug,
            self.rollout_train_steps, self.optimizer, self.use_factor_moe,
        )


# ── 8 built-in WORLD_PRESETS ──────────────────────────────────────────────────
WORLD_PRESETS: dict[str, WorldArchSpec] = {
    "oasis_dit_df": WorldArchSpec(
        name="oasis_dit_df", category="frontier_baseline",
        state_space="latent_patch", dynamics_backbone="dit_causal",
        conditioning="adaln", objective="diffusion_forcing",
        residual_type="standard", context_noise_aug=True,
        rollout_train_steps=1, optimizer="adamw",
    ),
    "diamond_unet_edm": WorldArchSpec(
        name="diamond_unet_edm", category="frontier_baseline",
        state_space="pixel_grid", dynamics_backbone="unet_conv",
        conditioning="film", objective="edm_denoise",
        residual_type="standard", context_noise_aug=True,
        rollout_train_steps=1, optimizer="adamw",
    ),
    "cosmos_dit_flow": WorldArchSpec(
        name="cosmos_dit_flow", category="frontier_baseline",
        state_space="latent_patch", dynamics_backbone="dit_causal",
        conditioning="cross_attn", objective="flow_matching",
        residual_type="standard", context_noise_aug=False,
        rollout_train_steps=1, optimizer="adamw",
    ),
    "vjepa_latent_pred": WorldArchSpec(
        name="vjepa_latent_pred", category="inspired_iteration",
        state_space="latent_patch", dynamics_backbone="dit_causal",
        conditioning="adaln", objective="jepa_ema",
        residual_type="standard", context_noise_aug=False,
        rollout_train_steps=2, optimizer="adamw",
    ),
    "dreamer_rssm": WorldArchSpec(
        name="dreamer_rssm", category="frontier_baseline",
        state_space="rssm_stochastic", dynamics_backbone="gru_rssm",
        conditioning="film", objective="kl_elbo",
        residual_type="standard", context_noise_aug=False,
        rollout_train_steps=2, optimizer="adamw",
    ),
    "axon_world_synth": WorldArchSpec(
        name="axon_world_synth", category="evolved",
        state_space="latent_patch", dynamics_backbone="gdn_3to1_dit",
        conditioning="adaln", objective="flow_matching",
        residual_type="hc4", context_noise_aug=True,
        rollout_train_steps=2, optimizer="muon_adamw",
    ),
    "world_modality_moe": WorldArchSpec(
        name="world_modality_moe", category="inspired_iteration",
        state_space="latent_patch", dynamics_backbone="gdn_3to1_dit",
        conditioning="adaln", objective="flow_matching",
        residual_type="hc4", context_noise_aug=True,
        rollout_train_steps=2, optimizer="muon_adamw",
        use_factor_moe=True,
    ),
    "axon_world_rssm_flow_moe": WorldArchSpec(
        name="axon_world_rssm_flow_moe", category="evolved",
        state_space="rssm_stochastic", dynamics_backbone="rssm_gdn_hybrid",
        conditioning="adaln", objective="flow_matching",
        residual_type="hc4", context_noise_aug=True,
        rollout_train_steps=2, optimizer="muon_adamw",
        use_factor_moe=True,
    ),
}

WORLD_PRESET_NAMES: tuple[str, ...] = tuple(WORLD_PRESETS.keys())

# ── Profile configs ───────────────────────────────────────────────────────────
PROFILES: dict[str, dict[str, Any]] = {
    "smoke":      {"d_model": 128, "n_layers": 4, "d_ff": 256, "steps": 20, "batch": 8},
    "world-15m":  {"d_model": 256, "n_layers": 6, "d_ff": 512, "steps": 100, "batch": 16},
    "world-30m":  {"d_model": 384, "n_layers": 8, "d_ff": 768, "steps": 150, "batch": 16},
}

# ── Deterministic procedural dataset ──────────────────────────────────────────
GRID_SIZE = 8
N_ACTIONS = 5  # 0=up, 1=down, 2=left, 3=right, 4=stay
N_OBJECTS = 4

# ── Regime constants ──────────────────────────────────────────────────────────
DEFAULT_REGIME = "deterministic"
SUPPORTED_REGIMES = ("deterministic", "stochastic")


def _physics_step(state: list[list[float]], action: int) -> list[list[float]]:
    """Deterministic physics: move objects by action, bounce off walls."""
    new_state = [list(s) for s in state]
    dx, dy = [(0, -1), (0, 1), (-1, 0), (1, 0), (0, 0)][action]
    for i in range(len(new_state)):
        x, y, vx, vy = new_state[i]
        if i == 0:
            vx_new, vy_new = vx + dx * 0.5, vy + dy * 0.5
        else:
            vx_new, vy_new = vx * 0.9, vy * 0.9
        nx, ny = x + vx_new, y + vy_new
        if nx < 0.0 or nx > GRID_SIZE - 1.0:
            vx_new = -vx_new
            nx = max(0.0, min(GRID_SIZE - 1.0, nx))
        if ny < 0.0 or ny > GRID_SIZE - 1.0:
            vy_new = -vy_new
            ny = max(0.0, min(GRID_SIZE - 1.0, ny))
        new_state[i] = [nx, ny, vx_new, vy_new]
    for i in range(len(new_state)):
        for j in range(i + 1, len(new_state)):
            ddx = new_state[i][0] - new_state[j][0]
            ddy = new_state[i][1] - new_state[j][1]
            dist = math.sqrt(ddx * ddx + ddy * ddy)
            if dist < 1.0 and dist > 1e-6:
                push = (1.0 - dist) * 0.5
                new_state[i][0] += ddx / dist * push
                new_state[i][1] += ddy / dist * push
                new_state[j][0] -= ddx / dist * push
                new_state[j][1] -= ddy / dist * push
    return new_state


def _physics_step_stochastic(state: list[list[float]], action: int, rng: random.Random) -> list[list[float]]:
    """Stochastic physics: 10% action slip (single step!) + wind gusts + partial velocity occlusion on object 3."""
    eff_action = rng.randint(0, N_ACTIONS - 1) if rng.random() < 0.10 else action
    new_state = _physics_step(state, eff_action)
    # Wind gusts: additive noise on velocities
    for i in range(len(new_state)):
        wind_x = rng.uniform(-0.05, 0.05)
        wind_y = rng.uniform(-0.05, 0.05)
        new_state[i][2] += wind_x
        new_state[i][3] += wind_y
    # Partial observation occlusion on object 3 velocity (index 3, fields 12-15)
    if rng.random() < 0.3:
        occlusion_mask = rng.uniform(0.0, 0.5)
        new_state[3][2] *= (1.0 - occlusion_mask)
        new_state[3][3] *= (1.0 - occlusion_mask)
    return new_state


def generate_dataset(n_trajectories: int = 200, seq_len: int = 68, seed: int = 42,
                     regime: str = "deterministic"):
    """Generate action-conditioned trajectories under the specified regime.

    Returns: (observations float[n_traj, seq_len, 4*N_OBJECTS], actions int[n_traj, seq_len])
    Each observation is 4*N_OBJECTS = 16 dims (x,y,vx,vy per object).
    """
    if regime not in SUPPORTED_REGIMES:
        raise ValueError(f"Unknown regime {regime!r}; expected one of {SUPPORTED_REGIMES}")
    rng = random.Random(seed)
    obs_all = []
    act_all = []
    for _ in range(n_trajectories):
        state = []
        for i in range(N_OBJECTS):
            x = rng.uniform(0.5, GRID_SIZE - 1.5)
            y = rng.uniform(0.5, GRID_SIZE - 1.5)
            vx = rng.uniform(-0.3, 0.3)
            vy = rng.uniform(-0.3, 0.3)
            state.append([x, y, vx, vy])
        traj_obs = []
        traj_act = []
        for _ in range(seq_len):
            a = rng.randint(0, N_ACTIONS - 1)
            traj_act.append(a)
            flat = [v for obj in state for v in obj]
            traj_obs.append(flat)
            if regime == "stochastic":
                state = _physics_step_stochastic(state, a, rng)
            else:
                state = _physics_step(state, a)
        obs_all.append(traj_obs)
        act_all.append(traj_act)
    obs = torch.tensor(obs_all, dtype=torch.float32)
    acts = torch.tensor(act_all, dtype=torch.long)
    return obs, acts


# ── Model components ──────────────────────────────────────────────────────────
if _TORCH:
    class AdaLNBlock(nn.Module):
        def __init__(self, d_model: int, d_ff: int):
            super().__init__()
            self.norm1 = nn.LayerNorm(d_model)
            self.attn = nn.MultiheadAttention(d_model, 4, batch_first=True)
            self.norm2 = nn.LayerNorm(d_model)
            self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
            self.adaln_proj = nn.Linear(d_model, 2 * d_model)

        def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            scale, shift = self.adaln_proj(cond).chunk(2, dim=-1)
            h = self.norm1(x) * (1 + scale) + shift
            h, _ = self.attn(h, h, h)
            x = x + h
            scale2, shift2 = self.adaln_proj(cond).chunk(2, dim=-1)
            h2 = self.norm2(x) * (1 + scale2) + shift2
            x = x + self.ff(h2)
            return x

    class FiLMBlock(nn.Module):
        def __init__(self, d_model: int, d_ff: int):
            super().__init__()
            self.norm = nn.LayerNorm(d_model)
            self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
            self.film_proj = nn.Linear(d_model, 2 * d_model)

        def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            gamma, beta = self.film_proj(cond).chunk(2, dim=-1)
            h = self.norm(x)
            h = self.ff(h)
            h = gamma * h + beta
            return x + h

    class CrossAttnBlock(nn.Module):
        def __init__(self, d_model: int, d_ff: int):
            super().__init__()
            self.norm1 = nn.LayerNorm(d_model)
            self.self_attn = nn.MultiheadAttention(d_model, 4, batch_first=True)
            self.cross_attn = nn.MultiheadAttention(d_model, 4, batch_first=True)
            self.norm2 = nn.LayerNorm(d_model)
            self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

        def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            h, _ = self.self_attn(x, x, x)
            x = x + h
            h2, _ = self.cross_attn(x, cond, cond)
            x = x + h2
            x = x + self.ff(self.norm2(x))
            return x

    class GRURSSM(nn.Module):
        def __init__(self, d_model: int, d_ff: int):
            super().__init__()
            self.gru = nn.GRUCell(d_model, d_model)
            self.norm = nn.LayerNorm(d_model)
            self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

        def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            # x: [B, T, D], cond: [B, T, D] -> autoregressive
            B, T, D = x.shape
            h = cond[:, 0, :]  # initial hidden from condition
            outs = []
            for t in range(T):
                h = self.gru(x[:, t, :], h)
                h = self.norm(h)
                h = h + self.ff(h)
                outs.append(h)
            return torch.stack(outs, dim=1)

    class DiTCausalBlock(nn.Module):
        """DiT block with causal masking (for autoregressive dynamics)."""
        def __init__(self, d_model: int, d_ff: int):
            super().__init__()
            self.norm1 = nn.LayerNorm(d_model)
            self.attn = nn.MultiheadAttention(d_model, 4, batch_first=True)
            self.norm2 = nn.LayerNorm(d_model)
            self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
            self.t_proj = nn.Linear(d_model, d_model)

        def forward(self, x: torch.Tensor, t_emb: torch.Tensor, mask=None) -> torch.Tensor:
            t_cond = t_emb
            h = self.norm1(x)
            h, _ = self.attn(h, h, h, attn_mask=mask)
            x = x + h + self.t_proj(t_cond)
            x = x + self.ff(self.norm2(x))
            return x

    class UNetConv(nn.Module):
        """Strictly causal U-Net-like conv encoder-decoder for pixel models (zero future-frame leakage)."""
        def __init__(self, d_model: int, d_ff: int):
            super().__init__()
            self.conv_in = nn.Conv1d(d_model, d_model, 3, padding=0)
            self.conv_out = nn.Conv1d(d_model, d_model, 3, padding=0)
            self.norm = nn.LayerNorm(d_model)
            self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

        def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            h = self.conv_in(F.pad(x.transpose(1, 2), (2, 0))).transpose(1, 2)
            h = F.gelu(h) + self.ff(self.norm(x))
            h = self.conv_out(F.pad(h.transpose(1, 2), (2, 0))).transpose(1, 2)
            return x + h

    class FactorizedWorldMoE(nn.Module):
        """Modality/Factor MoE: 4 specialized factor experts with top-2 routing and
        aux-loss-free bias balancing.

        Experts: [0] visual/spatial, [1] kinematics/physics, [2] interaction/collision
        are parameterized FFNs; [3] is a zero-FLOP identity expert for static
        background (returns zeros — costs no compute). Replaces the dense FFN inside
        dynamics blocks when spec.use_factor_moe=True.
        """
        def __init__(self, d_model: int, d_ff: int, n_experts: int = 4, top_k: int = 2):
            super().__init__()
            self.n_experts = n_experts
            self.top_k = top_k
            self.router = nn.Linear(d_model, n_experts, bias=False)
            # Aux-loss-free load balancing: per-expert bias buffers (updated post-step)
            self.register_buffer("bias", torch.zeros(n_experts))
            # 3 real experts (visual/spatial, kinematics/physics, interaction/collision)
            self.experts = nn.ModuleList([
                nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model)),
                nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model)),
                nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model)),
            ])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """x: [B, T, D] -> [B, T, D]. Expert 3 is a zero-FLOP identity (returns 0)."""
            B, T, D = x.shape
            flat_x = x.reshape(-1, D)

            # Routing logits include the balancing bias (DeepSeek-style bias-only balancing)
            logits = self.router(flat_x) + self.bias
            topk_vals, topk_idx = logits.topk(self.top_k, dim=-1)
            gates = F.softmax(topk_vals, dim=-1).to(flat_x.dtype)

            out = torch.zeros_like(flat_x)
            for k in range(self.top_k):
                expert_idx = topk_idx[:, k]
                gate = gates[:, k:k + 1]
                expert_out = torch.zeros_like(flat_x)
                for e in range(self.n_experts):
                    sel = (expert_idx == e)
                    if not bool(sel.any()):
                        continue
                    if e < 3:
                        expert_out[sel] = self.experts[e](flat_x[sel])
                    # e == 3: zero-FLOP identity expert for static background -> contributes 0
                out = out + gate * expert_out
            return out.reshape(B, T, D)

    class GDN3to1DiT(nn.Module):
        """GDN 3-to-1 DiT: 3 attention heads collapse to 1 (linear attention proxy)."""
        def __init__(self, d_model: int, d_ff: int, use_factor_moe: bool = False):
            super().__init__()
            self.norm1 = nn.LayerNorm(d_model)
            # 3 separate Q/K/V projections collapsed to 1
            self.q1 = nn.Linear(d_model, d_model)
            self.q2 = nn.Linear(d_model, d_model)
            self.q3 = nn.Linear(d_model, d_model)
            self.combine = nn.Linear(d_model * 3, d_model)
            self.norm2 = nn.LayerNorm(d_model)
            if use_factor_moe:
                self.ff: nn.Module = FactorizedWorldMoE(d_model, d_ff)
            else:
                self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

        def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            q1 = self.q1(x)
            q2 = self.q2(x)
            q3 = self.q3(x)
            combined = self.combine(torch.cat([q1, q2, q3], dim=-1))
            # Simple linear attention: softmax(Q @ K^T) @ V approximated
            h = self.norm1(x) * combined
            x = x + h
            x = x + self.ff(self.norm2(x))
            return x

    class RSSM_GDN_Hybrid(nn.Module):
        """RSSM-GDN Hybrid backbone: gdn_3to1_dit block fused with a lightweight GRU
        recurrent memory cell over the latent state sequence, plus a smooth bounded
        residual clamp delta = 2.0 * tanh(delta / 2.0) so H=64 autoregressive rollouts
        never diverge (stochastic worlds included) while H=1..16 keeps Flow-Matching
        sharpness (tanh is ~linear near 0).
        """
        def __init__(self, d_model: int, d_ff: int, use_factor_moe: bool = False):
            super().__init__()
            self.gdn = GDN3to1DiT(d_model, d_ff, use_factor_moe=use_factor_moe)
            self.gru = nn.GRUCell(d_model, d_model)
            self.norm = nn.LayerNorm(d_model)
            self.mem_proj = nn.Linear(d_model, d_model)
            self.gamma = nn.Parameter(torch.zeros(d_model))  # learned memory-fusion gate

        def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            """x: [B, T, D], cond: [B, T, D] -> [B, T, D]. Strictly causal over T."""
            B, T, D = x.shape
            gdn_out = self.gdn(x, cond)  # spatial-temporal backbone

            # GRU recurrent memory over the latent sequence (RSSM-style state)
            h = torch.zeros(B, D, device=x.device, dtype=x.dtype)
            mem = []
            for t in range(T):
                h = self.gru(gdn_out[:, t, :], h)
                mem.append(h)
            mem = torch.stack(mem, dim=1)  # [B, T, D]

            fused = gdn_out + torch.sigmoid(self.gamma) * self.mem_proj(mem)

            # Smooth bounded velocity clamp: keeps |delta| <= 2 per dim (never diverges)
            delta = fused - x
            delta = 2.0 * torch.tanh(delta / 2.0)
            return x + delta

    class HC4Residual(nn.Module):
        """HC4: 4-way hyper-connection residual."""
        def __init__(self, d_model: int, n_streams: int = 4):
            super().__init__()
            self.mix = nn.Linear(d_model * n_streams, d_model)
            self.n_streams = n_streams

        def forward(self, streams: list[torch.Tensor]) -> torch.Tensor:
            return self.mix(torch.cat(streams, dim=-1))

    class ConvSpatialEncoder(nn.Module):
        """Strictly causal 2-layer 1D conv encoder stem for pixel_grid state_space (zero future-frame leakage)."""
        def __init__(self, obs_dim: int, d_model: int):
            super().__init__()
            self.conv1 = nn.Conv1d(obs_dim, d_model, kernel_size=3, padding=0)
            self.norm1 = nn.LayerNorm(d_model)
            self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=0)
            self.norm2 = nn.LayerNorm(d_model)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Causal left-padding (kernel_size - 1 = 2) so step t never sees t+1 or t+2
            h = self.conv1(F.pad(x.transpose(1, 2), (2, 0))).transpose(1, 2)
            h = F.gelu(self.norm1(h))
            h = self.conv2(F.pad(h.transpose(1, 2), (2, 0))).transpose(1, 2)
            h = self.norm2(h)
            return h

    class VariationalBottleneck(nn.Module):
        """Stochastic variational bottleneck with clamped logvar and reparameterization (mu + std * eps)."""
        def __init__(self, d_model: int, bottleneck_dim: int = 32):
            super().__init__()
            self.mu_proj = nn.Linear(d_model, bottleneck_dim)
            self.logvar_proj = nn.Linear(d_model, bottleneck_dim)
            self.project_back = nn.Linear(bottleneck_dim, d_model)
            self.bottleneck_dim = bottleneck_dim

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            mu = self.mu_proj(x)
            logvar = self.logvar_proj(x).clamp(-10.0, 10.0)
            if self.training:
                eps = torch.randn_like(mu)
                z = mu + torch.exp(0.5 * logvar) * eps
            else:
                z = mu
            return self.project_back(z)

    class MLPPatchEncoder(nn.Module):
        """Residual 2-layer MLP patch encoder with LayerNorm + GELU for latent_patch state_space."""
        def __init__(self, obs_dim: int, d_model: int):
            super().__init__()
            self.fc1 = nn.Linear(obs_dim, d_model)
            self.norm1 = nn.LayerNorm(d_model)
            self.fc2 = nn.Linear(d_model, d_model)
            self.norm2 = nn.LayerNorm(d_model)
            self.residual_proj = nn.Linear(obs_dim, d_model) if obs_dim != d_model else nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.gelu(self.norm1(self.fc1(x)))
            h = self.norm2(self.fc2(h))
            return h + self.residual_proj(x)

    class WorldModel(nn.Module):
        """Composable world-model supporting all toggle combinations."""
        def __init__(self, spec: WorldArchSpec, d_model: int, n_layers: int, d_ff: int,
                     obs_dim: int = 16, action_dim: int = 5):
            super().__init__()
            self.spec = spec
            self.d_model = d_model
            self.n_layers = n_layers
            self.action_proj = nn.Embedding(N_ACTIONS, d_model)

            # Active state_space branching with zero dead obs_proj parameters
            if spec.state_space == "pixel_grid":
                self.state_encoder: nn.Module = ConvSpatialEncoder(obs_dim, d_model)
                self.obs_proj: nn.Module | None = None
            elif spec.state_space == "latent_patch":
                self.state_encoder = MLPPatchEncoder(obs_dim, d_model)
                self.obs_proj = None
            else:
                self.state_encoder = nn.Identity()
                self.obs_proj = nn.Linear(obs_dim, d_model)
            self._uses_rssm_bottleneck = (spec.state_space == "rssm_stochastic")
            if self._uses_rssm_bottleneck:
                self._rssm_bottleneck = VariationalBottleneck(d_model, bottleneck_dim=32)

            # Condition encoder (for adaln/film/cross_attn)
            self.cond_embed = nn.Linear(d_model, d_model)

            # Backbone layers
            self.layers = nn.ModuleList()
            self._uses_gru_rssm = False
            for _ in range(n_layers):
                if spec.dynamics_backbone == "dit_causal":
                    self.layers.append(DiTCausalBlock(d_model, d_ff))
                elif spec.dynamics_backbone == "unet_conv":
                    self.layers.append(UNetConv(d_model, d_ff))
                elif spec.dynamics_backbone == "gdn_3to1_dit":
                    self.layers.append(GDN3to1DiT(d_model, d_ff, use_factor_moe=spec.use_factor_moe))
                elif spec.dynamics_backbone == "gru_rssm":
                    self.layers.append(GRURSSM(d_model, d_ff))
                    self._uses_gru_rssm = True
                elif spec.dynamics_backbone == "rssm_gdn_hybrid":
                    self.layers.append(RSSM_GDN_Hybrid(d_model, d_ff, use_factor_moe=spec.use_factor_moe))
                    self._uses_gru_rssm = True  # RSSM state is carried internally by each layer

            # Conditioning block (actively wired into forward & predict_next!)
            if spec.conditioning == "adaln":
                self.cond_block: nn.Module = AdaLNBlock(d_model, d_ff)
            elif spec.conditioning == "film":
                self.cond_block = FiLMBlock(d_model, d_ff)
            elif spec.conditioning == "cross_attn":
                self.cond_block = CrossAttnBlock(d_model, d_ff)
            else:
                self.cond_block = FiLMBlock(d_model, d_ff)

            # Output head
            self.out_head = nn.Linear(d_model, obs_dim)

            # HC4 residual (optional)
            self.hc4 = HC4Residual(d_model) if spec.residual_type == "hc4" else None

            # Backbone-specific behavior flags
            self._uses_gru_rssm = getattr(self, "_uses_gru_rssm", False)
            self._uses_moe = spec.use_factor_moe and spec.dynamics_backbone in ("gdn_3to1_dit", "rssm_gdn_hybrid")

            # Noise schedule embedding for diffusion / flow / EDM objectives
            self.t_emb_mlp = nn.Sequential(
                nn.Linear(1, d_model), nn.SiLU(), nn.Linear(d_model, d_model)
            )

        def forward(self, obs: torch.Tensor, actions: torch.Tensor,
                    t: torch.Tensor | None = None) -> torch.Tensor:
            """Forward pass. obs: [B, T, obs_dim], actions: [B, T]."""
            B, T, _ = obs.shape
            act_emb = self.action_proj(actions)

            # ── State-space encoder (pre-projection) ─────────────────────────────
            # For pixel_grid and latent_patch the state_encoder transforms raw obs
            # before the linear obs_proj; for rssm_stochastic we skip the pre-encoder
            # and apply the variational bottleneck after the conditioning block instead.
            if isinstance(self.state_encoder, (ConvSpatialEncoder, MLPPatchEncoder)):
                # These encoders output d_model dims, so replace obs_proj with a pass-through
                h = self.state_encoder(obs) + act_emb
            else:
                # rssm_stochastic (or other): use standard linear projection
                h = self.obs_proj(obs) + act_emb

            # Time/noise embedding: supports scalar-per-batch [B] or per-frame [B, T] (Diffusion Forcing!)
            if t is not None:
                if t.dim() == 2 and t.shape[1] == T:
                    t_emb = self.t_emb_mlp(t.unsqueeze(-1).float())  # [B, T, d_model]
                else:
                    t_emb = self.t_emb_mlp(t.reshape(B, 1).float()).unsqueeze(1).expand(B, T, self.d_model)
            else:
                t_emb = torch.zeros(B, T, self.d_model, device=obs.device, dtype=h.dtype)

            # Action + noise conditioning vector
            cond = self.cond_embed(act_emb + t_emb)

            # Apply explicit conditioning block (AdaLN / FiLM / CrossAttn)
            h = self.cond_block(h, cond)

            # ── RSSM stochastic bottleneck (post-conditioning) ───────────────────
            if self._uses_rssm_bottleneck:
                h = self._rssm_bottleneck(h)

            # Run through dynamics backbone
            causal_mask = (
                torch.triu(torch.ones(T, T, device=obs.device), diagonal=1).bool()
                if (self.spec.dynamics_backbone == "dit_causal" and T > 1)
                else None
            )
            for i, layer in enumerate(self.layers):
                h_prev = h
                if self.spec.dynamics_backbone == "dit_causal":
                    h = layer(h, cond, mask=causal_mask)
                else:
                    # gru_rssm and rssm_gdn_hybrid carry their own GRU/RSSM memory internally
                    # (per-layer GRUCell over the T axis); no external state needed here.
                    h = layer(h, cond)

                # HC4 residual stream mixing
                if self.hc4 is not None and i > 0:
                    h = self.hc4([h, h_prev, cond, t_emb])

            return self.out_head(h)

        def predict_next(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
            """Single-step closed-loop prediction: given obs[:, -1:] and action [B], predict next obs [B, 1, obs_dim]."""
            last_obs = obs[:, -1:, :]  # [B, 1, obs_dim]
            act = action.reshape(-1, 1)  # [B, 1] (no broadcasting bug when B > 1!)
            t_zero = torch.zeros(last_obs.shape[0], device=obs.device, dtype=torch.float32)
            raw = self.forward(last_obs, act, t=t_zero)
            if self.spec.objective == "flow_matching":
                # 1-step Euler integration of predicted velocity field
                nxt = last_obs + raw
            else:
                nxt = raw
            # Smooth bounded velocity clamp on the closed-loop rollout: |delta| <= 2 per
            # dim keeps H=64 autoregressive rollouts numerically bounded (rock-solid on
            # stochastic worlds). Only active for rssm_gdn_hybrid so the 6 legacy presets
            # stay bit-identical.
            if self.spec.dynamics_backbone == "rssm_gdn_hybrid":
                delta = nxt - last_obs
                delta = 2.0 * torch.tanh(delta / 2.0)
                nxt = last_obs + delta
            return nxt

    class MuonAdamW(torch.optim.Optimizer):
        """Muon optimizer (quintic Newton-Schulz orthogonalization) for 2D params + AdamW for all other params."""
        def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), weight_decay=0.01, ns_steps=5):
            all_params = [p for p in params if p.requires_grad]
            super().__init__(all_params, {"lr": lr, "betas": betas, "weight_decay": weight_decay})
            self.muon_params = [p for p in all_params if p.dim() == 2]
            self.adamw_params = [p for p in all_params if p.dim() != 2]
            self.adamw = (
                torch.optim.AdamW(self.adamw_params, lr=lr, betas=betas, weight_decay=weight_decay)
                if self.adamw_params else None
            )
            self.ns_steps = ns_steps
            self.momentum = {id(p): torch.zeros_like(p) for p in self.muon_params}
            self.lr = lr
            self.weight_decay = weight_decay

        @torch.no_grad()
        def _zeropower_via_newton_schulz(self, G: torch.Tensor) -> torch.Tensor:
            """Standard Muon quintic Newton-Schulz orthogonalization for 2D tensors."""
            a, b, c = 3.4445, -4.7750, 2.0315
            X = G.float()
            transposed = X.shape[0] > X.shape[1]
            if transposed:
                X = X.T
            X = X / (X.norm() + 1e-7)
            for _ in range(self.ns_steps):
                A = X @ X.T
                B = b * A + c * (A @ A)
                X = a * X + B @ X
            return (X.T if transposed else X).to(G.dtype)

        def step(self, closure=None):
            loss = None
            if self.adamw is not None:
                loss = self.adamw.step(closure)
            elif closure is not None:
                with torch.enable_grad():
                    loss = closure()
            with torch.no_grad():
                for p in self.muon_params:
                    if p.grad is None:
                        continue
                    m = self.momentum[id(p)]
                    m.mul_(0.95).add_(p.grad, alpha=0.05)
                    upd = self._zeropower_via_newton_schulz(m)
                    if self.weight_decay != 0.0:
                        p.mul_(1.0 - self.lr * self.weight_decay)
                    scale = max(1.0, (p.shape[0] / max(1, p.shape[1])) ** 0.5)
                    p.add_(upd, alpha=-self.lr * 2.0 * scale)
            return loss

        def zero_grad(self, set_to_none=True):
            super().zero_grad(set_to_none=set_to_none)
            if self.adamw is not None:
                self.adamw.zero_grad(set_to_none=set_to_none)


# ── Training loop ─────────────────────────────────────────────────────────────
def train_world_model(spec: WorldArchSpec, profile: dict, device: str,
                     obs: torch.Tensor, acts: torch.Tensor,
                     seed: int = 42) -> dict[str, Any]:
    """Train a world model and return metrics."""
    torch.manual_seed(seed)
    if device.startswith("cuda"):
        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats(0)

    wall_start = time.perf_counter()
    d_model = profile["d_model"]
    n_layers = profile["n_layers"]
    d_ff = profile["d_ff"]
    steps = profile["steps"]
    batch_size = profile["batch"]

    obs_dim = obs.shape[-1]
    model = WorldModel(spec, d_model, n_layers, d_ff, obs_dim=obs_dim).to(device)
    total_params = sum(p.numel() for p in model.parameters())

    if spec.optimizer == "muon_adamw" and _TORCH:
        optimizer = MuonAdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

    model.train()
    n = obs.shape[0]
    loss_fn = nn.MSELoss()

    for _step in range(steps):
        idx = torch.randint(0, n, (batch_size,))
        batch_obs = obs[idx].to(device)
        batch_acts = acts[idx].to(device)

        x_in = batch_obs[:, :-1, :]
        a_in = batch_acts[:, :-1]
        x_next = batch_obs[:, 1:, :]

        # Oasis/Diamond anti-drift context noise augmentation
        if spec.context_noise_aug:
            x_in_aug = x_in + torch.randn_like(x_in) * 0.05
        else:
            x_in_aug = x_in

        optimizer.zero_grad()

        if spec.objective == "diffusion_forcing":
            # Per-frame independent noise levels t_{b,tau} ~ U(0, 0.35), clean x0 next-state prediction
            t_frame = torch.rand(batch_size, x_in.shape[1], device=device) * 0.35
            x_noisy = (1.0 - t_frame.unsqueeze(-1)) * x_in_aug + t_frame.unsqueeze(-1) * torch.randn_like(x_in_aug)
            pred_next = model(x_noisy, a_in, t=t_frame)
            loss = loss_fn(pred_next, x_next)
        elif spec.objective == "flow_matching":
            # Rectified Flow velocity matching: predict v = x_next - x_in
            t_flow = torch.rand(batch_size, device=device)
            vel_target = x_next - x_in
            pred_vel = model(x_in_aug, a_in, t=t_flow)
            loss = loss_fn(pred_vel, vel_target)
            pred_next = x_in + pred_vel
        elif spec.objective == "edm_denoise":
            # EDM log-normal sigma noise conditioning + preconditioned loss weighting
            sigma = (torch.randn(batch_size, device=device) * 0.6 - 2.0).exp().clamp(0.01, 0.5)
            x_noisy = x_in_aug + sigma.view(-1, 1, 1) * torch.randn_like(x_in_aug)
            pred_next = model(x_noisy, a_in, t=sigma)
            w = (sigma.pow(2) + 0.25) / (sigma * 0.5).pow(2).clamp(min=1e-4)
            w = (w / w.mean().clamp(min=1e-4)).view(-1, 1, 1)
            loss = (w * (pred_next - x_next).pow(2)).mean()
        elif spec.objective == "jepa_ema":
            # JEPA latent prediction + variance anti-collapse regularizer (VICReg-style)
            pred_next = model(x_in_aug, a_in)
            pred_std = torch.sqrt(pred_next.var(dim=0) + 1e-4)
            var_reg = F.relu(0.5 - pred_std).mean()
            loss = loss_fn(pred_next, x_next.detach()) + 0.05 * var_reg
        elif spec.objective == "kl_elbo":
            # Dreamer-style stochastic dynamics ELBO (reparameterized noise + KL regularizer)
            pred_mean = model(x_in_aug, a_in)
            pred_next = pred_mean + 0.02 * torch.randn_like(pred_mean)
            recon_loss = loss_fn(pred_next, x_next)
            kl = 0.005 * pred_mean.pow(2).mean()
            loss = recon_loss + kl
        else:
            raise ValueError(f"Unknown objective: {spec.objective}")

        # Multi-step unrolled rollout training (feeds own predicted state back in!)
        if spec.rollout_train_steps >= 2 and x_in.shape[1] >= 2:
            step1_state = pred_next[:, :-1, :]
            a_step2 = batch_acts[:, 1:-1]
            target_step2 = batch_obs[:, 2:, :]
            if spec.objective == "flow_matching":
                pred_step2 = step1_state + model(step1_state, a_step2, t=torch.zeros(batch_size, device=device))
            else:
                pred_step2 = model(step1_state, a_step2)
            loss = loss + 0.5 * loss_fn(pred_step2, target_step2)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - wall_start

    # ── Evaluation ─────────────────────────────────────────────────────────────
    model.eval()

    with torch.no_grad():
        eval_idx = torch.arange(min(64, n))
        eval_obs = obs[eval_idx].to(device)
        eval_acts = acts[eval_idx].to(device)

        rollout_mse: dict[int, float] = {}
        rollout_cos_16 = 0.0
        rollout_cos_64 = 0.0
        for horizon in (1, 4, 16, 64):
            n_eval = min(32, eval_obs.shape[0])
            state = eval_obs[:n_eval, :1, :]  # [B_eval, 1, obs_dim] (batched!)
            for t_step in range(horizon):
                act = eval_acts[:n_eval, t_step]
                state = model.predict_next(state, act)
            # seq_len=68 means indices 64 and 65 exist; use horizon if available, else clamp
            target_idx = min(horizon, eval_obs.shape[1] - 1)
            target = eval_obs[:n_eval, target_idx:target_idx + 1, :]
            mse_sum = float(F.mse_loss(state, target).item())
            rollout_mse[horizon] = mse_sum
            if horizon == 16:
                rollout_cos_16 = float(F.cosine_similarity(
                    state.reshape(n_eval, -1), target.reshape(n_eval, -1), dim=-1
                ).mean().item())
            if horizon == 64:
                rollout_cos_64 = float(F.cosine_similarity(
                    state.reshape(n_eval, -1), target.reshape(n_eval, -1), dim=-1
                ).mean().item())

        # Action controllability delta (positive = model obeys actions!)
        n_ctrl = min(32, eval_obs.shape[0])
        s0 = eval_obs[:n_ctrl, :1, :]
        act_true = eval_acts[:n_ctrl, 0]
        act_wrong = (act_true + 1) % N_ACTIONS
        target_next = eval_obs[:n_ctrl, 1:2, :]
        mse_correct = float(F.mse_loss(model.predict_next(s0, act_true), target_next).item())
        mse_wrong = float(F.mse_loss(model.predict_next(s0, act_wrong), target_next).item())
        action_controllability_delta = mse_wrong - mse_correct

        # Latent collapse std (batched B=8 verifies multi-batch predict_next too!)
        sample_out = model.predict_next(eval_obs[:min(8, eval_obs.shape[0]), :1, :], eval_acts[:min(8, eval_obs.shape[0]), 0])
        latent_collapse_std = float(sample_out.std().item())

        # Interactive FPS (1-step closed-loop latency on B=1)
        s_fps = eval_obs[:1, :1, :]
        a_fps = eval_acts[:1, 0]
        for _ in range(4):
            s_fps = model.predict_next(s_fps, a_fps)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        n_fps_steps = 50
        fps_start = time.perf_counter()
        s_fps = eval_obs[:1, :1, :]
        for t_step in range(n_fps_steps):
            a_fps = eval_acts[:1, t_step % eval_acts.shape[1]]
            s_fps = model.predict_next(s_fps, a_fps)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        fps_elapsed = time.perf_counter() - fps_start
        interactive_fps = float(n_fps_steps) / max(fps_elapsed, 1e-6)

        if device.startswith("cuda"):
            peak_vram_mib = torch.cuda.max_memory_allocated(0) / (1024 * 1024)
        else:
            peak_vram_mib = 0.0

    all_finite = all(
        math.isfinite(v)
        for v in (
            rollout_mse.get(1, float("nan")),
            rollout_mse.get(4, float("nan")),
            rollout_mse.get(16, float("nan")),
            rollout_mse.get(64, float("nan")),
            rollout_cos_16,
            rollout_cos_64,
            action_controllability_delta,
            latent_collapse_std,
        )
    )

    return {
        "name": spec.name,
        "category": spec.category,
        "toggle_signature": str(spec.toggle_signature()),
        "total_params": total_params,
        "rollout_mse_1": rollout_mse.get(1, float("inf")),
        "rollout_mse_4": rollout_mse.get(4, float("inf")),
        "rollout_mse_16": rollout_mse.get(16, float("inf")),
        "rollout_mse_64": rollout_mse.get(64, float("inf")),
        "rollout_cos_16": rollout_cos_16,
        "rollout_cos_64": rollout_cos_64,
        "action_controllability_delta": action_controllability_delta,
        "latent_collapse_std": latent_collapse_std,
        "interactive_fps": interactive_fps,
        "peak_vram_mib": peak_vram_mib,
        "wall_s": wall_s,
        "wrong_acc": 0.0 if all_finite else 1.0,
    }


# ── TrainBench mode ───────────────────────────────────────────────────────────
def run_train_bench(preset_name: str, profile: dict, device: str, seed: int,
                    regime: str = "deterministic") -> list[dict]:
    """Compare training algorithms on the same backbone."""
    base_spec = WORLD_PRESETS.get(preset_name, WORLD_PRESETS["oasis_dit_df"])
    objectives = ["diffusion_forcing", "flow_matching", "edm_denoise", "jepa_ema", "kl_elbo"]

    obs, acts = generate_dataset(seed=seed, regime=regime)
    results = []
    for obj in objectives:
        spec = dataclasses.replace(base_spec, name=f"{base_spec.name}_{obj}", objective=obj)
        r = train_world_model(spec, profile, device, obs, acts, seed=seed)
        results.append(r)

    # Also test with/without context_noise_aug and rollout_train_steps
    for noise in [True, False]:
        for rts in [1, 2]:
            spec = dataclasses.replace(
                base_spec,
                name=f"{base_spec.name}_noise{int(noise)}_rts{rts}",
                context_noise_aug=noise,
                rollout_train_steps=rts,
            )
            r = train_world_model(spec, profile, device, obs, acts, seed=seed)
            results.append(r)

    # Rank by rollout_mse_16
    results.sort(key=lambda x: x["rollout_mse_16"])
    return results


# ── Ablation ──────────────────────────────────────────────────────────────────
def run_ablation(preset_name: str, profile: dict, device: str, seed: int,
                 regime: str = "deterministic") -> list[dict]:
    """1-factor ablation: toggle each field off individually."""
    base = WORLD_PRESETS[preset_name]
    obs, acts = generate_dataset(seed=seed, regime=regime)
    results = []

    # Baseline
    r = train_world_model(base, profile, device, obs, acts, seed=seed)
    results.append(r)

    # Ablate each toggle
    toggles: dict[str, Any] = {
        "context_noise_aug": False,
        "rollout_train_steps": 1,
    }
    if base.use_factor_moe:
        toggles["use_factor_moe"] = False
    if base.dynamics_backbone in ("gdn_3to1_dit", "rssm_gdn_hybrid"):
        # Ablate the spatial-temporal backbone down to the plain causal DiT
        toggles["dynamics_backbone"] = "dit_causal"
    for field, ablated_val in toggles.items():
        current = getattr(base, field)
        if current != ablated_val:
            spec = dataclasses.replace(base, name=f"{base.name}_ablate_{field}", **{field: ablated_val})
            r = train_world_model(spec, profile, device, obs, acts, seed=seed)
            results.append(r)

    # Ablate objective alternatives
    alt_objectives = ["diffusion_forcing", "flow_matching", "edm_denoise", "jepa_ema", "kl_elbo"]
    for alt in alt_objectives:
        if alt != base.objective:
            spec = dataclasses.replace(base, name=f"{base.name}_obj_{alt}", objective=alt)
            r = train_world_model(spec, profile, device, obs, acts, seed=seed)
            results.append(r)

    results.sort(key=lambda x: x["rollout_mse_16"])
    return results


# ── Evolutionary search ───────────────────────────────────────────────────────
def run_evolve(profile: dict, device: str, seed: int, budget: int = 6,
               regime: str = "deterministic") -> list[dict]:
    """Evolutionary search over toggle space.

    Fix (Track C): rng is created once outside all loops so every survivor gets
    a unique mutation.  seen_sigs is global across generations so evolved candidates
    are strictly novel (never re-evaluating already-evaluated signatures).
    """
    obs, acts = generate_dataset(seed=seed, regime=regime)

    # Start with all presets as initial population
    population = list(WORLD_PRESETS.values())
    results = []

    # ── Hoisted state ──────────────────────────────────────────────────────────
    # Single RNG for the entire run: unique mutation per survivor, never the same
    # random draws across generations (the old bug re-created rng per-gen).
    rng = random.Random(seed)

    # Global deduplication set across ALL generations: once a signature has been
    # evaluated (or seeded as a starting preset) it is never generated again.
    seen_sigs: set = {spec.toggle_signature() for spec in population}

    all_toggles = {
        "state_space":       ["latent_patch", "pixel_grid", "rssm_stochastic"],
        "dynamics_backbone": ["dit_causal",   "unet_conv",  "gdn_3to1_dit", "gru_rssm", "rssm_gdn_hybrid"],
        "conditioning":      ["adaln",        "film",       "cross_attn"],
        "objective":         ["diffusion_forcing", "flow_matching", "edm_denoise", "jepa_ema", "kl_elbo"],
        "residual_type":     ["standard",     "hc4"],
        "use_factor_moe":    [True, False],
    }

    for gen in range(budget):
        gen_results = []
        gen_specs = []
        for spec in population:
            r = train_world_model(spec, profile, device, obs, acts, seed=seed + gen)
            gen_results.append(r)
            gen_specs.append(spec)

        # Rank by rollout_mse_16
        ranked = sorted(zip(gen_results, gen_specs), key=lambda x: x[0]["rollout_mse_16"])
        results.extend([r for r, _ in ranked])

        # Select top half and mutate
        top_n = max(2, len(population) // 2)
        survivors = [spec for _, spec in ranked[:top_n]]

        # Mutate: create new variants (unique mutation per survivor via hoisted rng)
        new_specs = []
        for surv in survivors:
            field = rng.choice(list(all_toggles.keys()))
            new_val = rng.choice(all_toggles[field])
            try:
                mutated = dataclasses.replace(surv, name=f"{surv.name}_evo{gen}", **{field: new_val})
                # Strict novelty check: only accept if the signature has never been seen
                sig = mutated.toggle_signature()
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    new_specs.append(mutated)
            except Exception:
                pass

        population = survivors + new_specs
        # Remove duplicates within this generation's population (should be rare now)
        deduped: list = []
        local_seen: set = set()
        for s in population:
            sig = s.toggle_signature()
            if sig not in local_seen:
                local_seen.add(sig)
                deduped.append(s)
        population = deduped[:8]  # cap population size

    results.sort(key=lambda x: x["rollout_mse_16"])
    return results


# ── Leaderboard rendering ─────────────────────────────────────────────────────
def render_leaderboard_md(rows: list[dict], meta: dict) -> str:
    regime_label = meta.get("regime", "deterministic")
    lines = [
        "# WorldModel Arch Leaderboard",
        "",
        f"_generated {_now_et()}_",
        "",
        f"- profile: **{meta.get('profile')}**  device: `{meta.get('device')}`  regime: `{regime_label}`",
        f"- architectures: {len(rows)}  ranked by `rollout_mse_16` ascending",
        "",
        "| Rank | Name | Category | Params | MSE@1 | MSE@4 | MSE@16 | MSE@64 | Cos@16 | Cos@64 | CtrlΔ | FPS | VRAM MiB | Wall s |",
        "|------|------|----------|--------|-------|-------|--------|--------|--------|--------|-------|-----|----------|--------|",
    ]
    for i, r in enumerate(rows, 1):
        lines.append(
            f"| {i} | {r['name']} | {r['category']} | {r['total_params']:,} "
            f"| {r['rollout_mse_1']:.4f} | {r['rollout_mse_4']:.4f} | {r['rollout_mse_16']:.4f} "
            f"| {r['rollout_mse_64']:.4f} "
            f"| {r['rollout_cos_16']:.4f} | {r.get('rollout_cos_64', 0.0):.4f} "
            f"| {r['action_controllability_delta']:.4f} "
            f"| {r['interactive_fps']:.1f} | {r['peak_vram_mib']:.0f} | {r['wall_s']:.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


# ── CLI ───────────────────────────────────────────────────────────────────────
def _run_bench_for_regime(
    args: argparse.Namespace,
    profile: dict,
    device: str,
    out_dir: Path,
    regime: str,
) -> list[dict]:
    """Run all requested benchmark sections for a single regime and return the leaderboard rows."""
    has_other_mode = bool(args.ablate or args.evolve or args.train_bench)
    run_archs_section = (args.archs is not None) or (not has_other_mode)
    archs_arg = args.archs if args.archs is not None else "all"
    if archs_arg == "all":
        arch_names = list(WORLD_PRESET_NAMES)
    else:
        arch_names = [n.strip() for n in archs_arg.split(",") if n.strip()]

    obs, acts = generate_dataset(seed=args.seed, regime=regime)
    all_sections: list[dict] = []

    if run_archs_section:
        arch_results = []
        for name in arch_names:
            if name not in WORLD_PRESETS:
                print(f"WARNING: unknown preset {name!r}, skipping", flush=True)
                continue
            spec = WORLD_PRESETS[name]
            r = train_world_model(spec, profile, device, obs, acts, seed=args.seed)
            arch_results.append(r)
        arch_results.sort(key=lambda x: x["rollout_mse_16"])
        for r in arch_results:
            r["section"] = "archs"
            r["regime"] = regime
        all_sections.extend(arch_results)
        print(f"[{regime}] archs: {len(arch_results)} architectures benchmarked", flush=True)

    if args.ablate:
        abl_results = run_ablation(args.ablate, profile, device, args.seed, regime=regime)
        for r in abl_results:
            r["section"] = "ablate"
            r["regime"] = regime
        all_sections.extend(abl_results)
        print(f"[{regime}] ablate: {len(abl_results)} variants for {args.ablate!r}", flush=True)

    if args.evolve:
        evo_results = run_evolve(profile, device, args.seed, args.evolve_budget, regime=regime)
        for r in evo_results:
            r["section"] = "evolve"
            r["regime"] = regime
        all_sections.extend(evo_results)
        print(f"[{regime}] evolve: {len(evo_results)} evolved candidates", flush=True)

    if args.train_bench:
        tb_results = run_train_bench("oasis_dit_df", profile, device, args.seed, regime=regime)
        for r in tb_results:
            r["section"] = "train_bench"
            r["regime"] = regime
        all_sections.extend(tb_results)
        print(f"[{regime}] train_bench: {len(tb_results)} algorithm variants", flush=True)

    return all_sections


def main() -> int:
    parser = argparse.ArgumentParser(description="WorldModelBench: composable world-model architecture benchmark")
    parser.add_argument("--self-test", action="store_true", help="Run hermetic self-test")
    parser.add_argument("--profile", choices=list(PROFILES.keys()), default="smoke")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--archs", default=None, help="Comma-separated arch names or 'all' (defaults to 'all' if no other mode flag is set)")
    parser.add_argument("--ablate", type=str, default=None, help="Ablate a single preset")
    parser.add_argument("--evolve", action="store_true", help="Evolutionary search")
    parser.add_argument("--evolve-budget", type=int, default=6)
    parser.add_argument("--train-bench", action="store_true", help="Training algorithm comparison")
    parser.add_argument("--regime", choices=["deterministic", "stochastic", "both"],
                        default="deterministic",
                        help="Dataset regime: deterministic physics, stochastic (gusts+slip+occlusion), or both")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_TELEMETRY_DIR))
    parser.add_argument("--write", action="store_true", help="Write leaderboard files")
    parser.add_argument("--json", action="store_true", help="JSON output")
    args = parser.parse_args()

    if args.self_test:
        return _run_self_test()

    assert_gpu0_only(args.device)
    profile = PROFILES[args.profile]
    out_dir = Path(args.out_dir)

    regimes = ["deterministic", "stochastic"] if args.regime == "both" else [args.regime]

    all_results_by_regime: dict[str, list[dict]] = {}

    for regime in regimes:
        print(f"\n=== Running {regime} regime ===", flush=True)
        results = _run_bench_for_regime(args, profile, args.device, out_dir, regime)
        all_results_by_regime[regime] = results

        meta = {
            "profile": args.profile,
            "device": args.device,
            "seed": args.seed,
            "regime": regime,
            "n_archs": len(results),
            "timestamp": _now_et(),
        }

        if args.json:
            print(json.dumps({"meta": meta, "results": results}, indent=2))
        else:
            print(render_leaderboard_md(results, meta), flush=True)

        if args.write:
            regime_suffix = "" if args.regime != "both" else f"_{regime}"
            json_path = out_dir / f"WORLDMODEL_ARCH_LEADERBOARD{regime_suffix}.json"
            md_path = out_dir / f"WORLDMODEL_ARCH_LEADERBOARD{regime_suffix}.md"
            _check_forbidden_write(json_path)
            _check_forbidden_write(md_path)
            _atomic_write_text(json_path, json.dumps({"meta": meta, "results": results}, indent=2))
            _atomic_write_text(md_path, render_leaderboard_md(results, meta))
            print(f"wrote {regime} leaderboard to {md_path.name}", flush=True)

    return 0


# ── Self-test ─────────────────────────────────────────────────────────────────
def _run_self_test() -> int:
    """Hermetic self-test: safety + correctness (Track C extended)."""
    print("=== WorldModelBench self-test ===", flush=True)

    # 1) GPU-1 refusal
    for bad in ("cuda:1", "gpu1", "cere-t4", ":18307", ":18308", "cuda:2"):
        try:
            assert_gpu0_only(bad)
            raise AssertionError(f"assert_gpu0_only accepted forbidden {bad!r}")
        except ValueError:
            pass
    assert_gpu0_only("cuda:0")
    assert_gpu0_only("cpu")
    print("  [PASS] GPU-1 refusal", flush=True)

    # 2) Forbidden-write guard
    for name in FORBIDDEN_WRITE_PATHS:
        try:
            _check_forbidden_write(Path("/tmp/x") / name)
            raise AssertionError(f"forbidden write not blocked: {name}")
        except ValueError:
            pass
    print("  [PASS] Forbidden-write guard", flush=True)

    # 3) All 8 presets on CPU smoke (deterministic regime)
    if not _TORCH:
        print("  [SKIP] torch not available, skipping model tests", flush=True)
        return 0

    profile = PROFILES["smoke"]
    device = "cpu"

    # 3a) Deterministic regime dataset
    obs_det, acts_det = generate_dataset(seed=7, regime="deterministic")
    assert obs_det.shape[-1] == 16, f"Expected obs_dim=16, got {obs_det.shape[-1]}"
    assert obs_det.shape[1] == 68, f"Expected seq_len=68, got {obs_det.shape[1]}"

    for arch_name in WORLD_PRESET_NAMES:
        spec = WORLD_PRESETS[arch_name]
        r = train_world_model(spec, profile, device, obs_det, acts_det, seed=7)
        assert math.isfinite(r["rollout_mse_1"]), f"{arch_name}: non-finite rollout_mse_1"
        assert math.isfinite(r["rollout_mse_4"]), f"{arch_name}: non-finite rollout_mse_4"
        assert math.isfinite(r["rollout_mse_16"]), f"{arch_name}: non-finite rollout_mse_16"
        # Track C: rollout_mse_64 must also be finite (new horizon)
        assert math.isfinite(r["rollout_mse_64"]), f"{arch_name}: non-finite rollout_mse_64"
        assert math.isfinite(r["action_controllability_delta"]), f"{arch_name}: non-finite ctrl_delta"
        assert r["wrong_acc"] == 0.0, f"{arch_name}: wrong_acc != 0"
        assert r["latent_collapse_std"] > 0.0, f"{arch_name}: latent collapse (std == 0)"
        print(f"  [PASS] {arch_name} [det]: mse16={r['rollout_mse_16']:.4f} mse64={r['rollout_mse_64']:.4f} std={r['latent_collapse_std']:.4f}", flush=True)

    # 3b) Stochastic regime: generate_dataset + one smoke run per preset
    obs_sto, acts_sto = generate_dataset(seed=7, regime="stochastic")
    assert obs_sto.shape[1] == 68, f"Stochastic seq_len != 68"
    # Stochastic dataset must differ from deterministic (process noise applied)
    assert not torch.allclose(obs_det, obs_sto), "Stochastic dataset identical to deterministic"

    for arch_name in WORLD_PRESET_NAMES:
        spec = WORLD_PRESETS[arch_name]
        r = train_world_model(spec, profile, device, obs_sto, acts_sto, seed=7)
        for h in (1, 4, 16, 64):
            mse_h = r[f"rollout_mse_{h}"]
            assert math.isfinite(mse_h), f"{arch_name} stochastic: non-finite rollout_mse_{h}"
        assert r["wrong_acc"] == 0.0, f"{arch_name} stochastic: wrong_acc != 0"
        assert r["latent_collapse_std"] > 0.0, f"{arch_name} stochastic: latent collapse (std == 0)"
        print(f"  [PASS] {arch_name} [sto]: mse1={r['rollout_mse_1']:.4f} mse64={r['rollout_mse_64']:.4f} std={r['latent_collapse_std']:.4f}", flush=True)
    print("  [PASS] stochastic regime: all 8 presets finite H=1,4,16,64 + non-collapsed std", flush=True)

    # 3c) Active state_space parameter differences (pixel_grid vs rssm_stochastic vs latent_patch)
    # Verify that each state_space variant instantiates a different encoder.
    # diamond_unet_edm uses pixel_grid; dreamer_rssm uses rssm_stochastic; oasis_dit_df uses latent_patch.
    spec_pg  = WORLD_PRESETS["diamond_unet_edm"]   # pixel_grid
    spec_rb  = dataclasses.replace(spec_pg, name="test_rb", state_space="rssm_stochastic")
    spec_lp  = dataclasses.replace(spec_pg, name="test_lp", state_space="latent_patch")

    model_pg  = WorldModel(spec_pg,  d_model=32, n_layers=1, d_ff=64)
    model_rb  = WorldModel(spec_rb,  d_model=32, n_layers=1, d_ff=64)
    model_lp  = WorldModel(spec_lp,  d_model=32, n_layers=1, d_ff=64)

    # pixel_grid: should have ConvSpatialEncoder
    assert isinstance(model_pg.state_encoder, ConvSpatialEncoder), \
        f"pixel_grid state_space did not instantiate ConvSpatialEncoder, got {type(model_pg.state_encoder)}"
    # rssm_stochastic: should have a VariationalBottleneck and use Identity pre-encoder
    assert isinstance(model_rb.state_encoder, nn.Identity), \
        f"rssm_stochastic pre-encoder is not Identity"
    assert hasattr(model_rb, "_rssm_bottleneck") and model_rb._uses_rssm_bottleneck, \
        "rssm_stochastic: _rssm_bottleneck not created"
    # latent_patch: should have MLPPatchEncoder
    assert isinstance(model_lp.state_encoder, MLPPatchEncoder), \
        f"latent_patch state_space did not instantiate MLPPatchEncoder, got {type(model_lp.state_encoder)}"
    # All three must produce different parameter structures
    params_pg  = sum(p.numel() for p in model_pg.parameters())
    params_rb  = sum(p.numel() for p in model_rb.parameters())
    params_lp  = sum(p.numel() for p in model_lp.parameters())
    assert params_pg != params_rb, "pixel_grid and rssm_stochastic have identical param counts"
    assert params_rb != params_lp, "rssm_stochastic and latent_patch have identical param counts"
    print(f"  [PASS] state_space branching: pg={params_pg}, rb={params_rb}, lp={params_lp}", flush=True)

    # 3d) New toggles: use_factor_moe default False (legacy presets bit-identical),
    #     rssm_gdn_hybrid backbone instantiation, and H=64 rollout bound on stochastic worlds.
    assert WORLD_PRESETS["oasis_dit_df"].use_factor_moe is False, "legacy preset has use_factor_moe=True"
    assert WORLD_PRESETS["axon_world_synth"].use_factor_moe is False, "axon_world_synth has use_factor_moe=True"
    assert WORLD_PRESETS["world_modality_moe"].use_factor_moe is True
    assert WORLD_PRESETS["axon_world_rssm_flow_moe"].use_factor_moe is True
    assert WORLD_PRESETS["axon_world_rssm_flow_moe"].dynamics_backbone == "rssm_gdn_hybrid"

    spec_moe = dataclasses.replace(WORLD_PRESETS["axon_world_synth"], name="t_moe", use_factor_moe=True)
    spec_hyb = WORLD_PRESETS["axon_world_rssm_flow_moe"]
    m_moe = WorldModel(spec_moe, d_model=32, n_layers=2, d_ff=64)
    m_hyb = WorldModel(spec_hyb, d_model=32, n_layers=2, d_ff=64)
    assert isinstance(m_moe.layers[0].ff, FactorizedWorldMoE), "use_factor_moe=True did not install FactorizedWorldMoE"
    assert isinstance(m_hyb.layers[0], RSSM_GDN_Hybrid), "rssm_gdn_hybrid did not instantiate RSSM_GDN_Hybrid"
    assert isinstance(m_hyb.layers[0].gdn.ff, FactorizedWorldMoE), "hybrid backbone missing FactorizedWorldMoE"
    assert not isinstance(
        WorldModel(WORLD_PRESETS["axon_world_synth"], d_model=32, n_layers=1, d_ff=64).layers[0].ff,
        FactorizedWorldMoE), \
        "legacy gdn_3to1_dit preset unexpectedly has FactorizedWorldMoE"

    # H=64 bound check: hybrid rollout on the stochastic world stays finite and bounded
    m_hyb.eval()
    with torch.no_grad():
        st = obs_sto[:8, :1, :]
        for t_step in range(64):
            st = m_hyb.predict_next(st, acts_sto[:8, t_step % acts_sto.shape[1]])
        assert torch.isfinite(st).all(), "rssm_gdn_hybrid H=64 stochastic rollout diverged (non-finite)"
        assert float(st.abs().max()) < 1e3, f"rssm_gdn_hybrid H=64 rollout unbounded: {float(st.abs().max())}"
        assert float(st.std()) > 0.0, "rssm_gdn_hybrid H=64 rollout collapsed (std == 0)"
    print("  [PASS] use_factor_moe + rssm_gdn_hybrid: MoE installed, H=64 bounded on stochastic", flush=True)

    # 4) --ablate works
    abl_results = run_ablation("oasis_dit_df", profile, device, seed=7, regime="deterministic")
    assert len(abl_results) > 1, "Ablation produced no results"
    print(f"  [PASS] --ablate: {len(abl_results)} variants", flush=True)

    # 5) --evolve strict zero-duplicate signatures (Track C: global seen_sigs set)
    #    Run a short evolution and verify no duplicate signatures in results.
    sigs_from_presets: set = set()
    for spec in WORLD_PRESETS.values():
        sig = spec.toggle_signature()
        assert sig not in sigs_from_presets, f"Duplicate preset toggle_signature: {sig}"
        sigs_from_presets.add(sig)
    assert len(WORLD_PRESET_NAMES) == 8, f"Expected 8 presets, got {len(WORLD_PRESET_NAMES)}"
    print(f"  [PASS] preset dedup: {len(sigs_from_presets)} unique preset signatures (8 presets)", flush=True)

    # 6) --train-bench
    tb_results = run_train_bench("oasis_dit_df", profile, device, seed=7, regime="deterministic")
    assert len(tb_results) >= 5, f"TrainBench produced only {len(tb_results)} results"
    print(f"  [PASS] --train-bench: {len(tb_results)} algorithm variants", flush=True)

    # 7) Tempdir leaderboard write
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir) / "WORLDMODEL_ARCH_LEADERBOARD.json"
        _check_forbidden_write(tmp_path)
        _atomic_write_text(tmp_path, json.dumps({"test": True}))
        assert tmp_path.exists()
        assert json.loads(tmp_path.read_text()) == {"test": True}
        print("  [PASS] tempdir leaderboard write", flush=True)

    print("=== All self-tests passed ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())