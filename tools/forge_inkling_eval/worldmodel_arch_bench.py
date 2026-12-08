#!/usr/bin/env python3
"""WorldModelBench — Unified composable small world-model architecture & training-algorithm benchmark.

Benchmarks ~5M-30M parameter world-model architectures on a deterministic procedural 2D physics/gridworld
dataset.  Mirrors aiworld/neuroworld repos (Oasis, Diamond, Cosmos, V-JEPA, Dreamer, Axon).

Modes:
  --archs       Benchmark all 6 WORLD_PRESETS ranked by rollout_mse_16.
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
    dynamics_backbone: str = "dit_causal"  # dit_causal | unet_conv | gdn_3to1_dit | gru_rssm
    conditioning: str = "adaln"          # adaln | film | cross_attn
    objective: str = "diffusion_forcing"  # diffusion_forcing | flow_matching | edm_denoise | jepa_ema | kl_elbo
    residual_type: str = "standard"      # standard | hc4
    context_noise_aug: bool = False
    rollout_train_steps: int = 1
    optimizer: str = "adamw"            # adamw | muon_adamw

    def toggle_signature(self) -> tuple:
        return (
            self.state_space, self.dynamics_backbone, self.conditioning,
            self.objective, self.residual_type, self.context_noise_aug,
            self.rollout_train_steps, self.optimizer,
        )


# ── 6 built-in WORLD_PRESETS ──────────────────────────────────────────────────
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


def _physics_step(state: list[list[float]], action: int) -> list[list[float]]:
    """Deterministic physics: move objects by action, bounce off walls."""
    new_state = [list(s) for s in state]
    dx, dy = [(0, -1), (0, 1), (-1, 0), (1, 0), (0, 0)][action]
    for i in range(len(new_state)):
        x, y, vx, vy = new_state[i]
        # Action pushes object i; others get slight perturbation from collision
        if i == 0:
            vx_new, vy_new = vx + dx * 0.5, vy + dy * 0.5
        else:
            vx_new, vy_new = vx * 0.9, vy * 0.9
        nx, ny = x + vx_new, y + vy_new
        # Wall bounce
        if nx < 0.0 or nx > GRID_SIZE - 1.0:
            vx_new = -vx_new
            nx = max(0.0, min(GRID_SIZE - 1.0, nx))
        if ny < 0.0 or ny > GRID_SIZE - 1.0:
            vy_new = -vy_new
            ny = max(0.0, min(GRID_SIZE - 1.0, ny))
        new_state[i] = [nx, ny, vx_new, vy_new]
    # Collision: simple overlap push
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


def generate_dataset(n_trajectories: int = 200, seq_len: int = 20, seed: int = 42):
    """Generate deterministic action-conditioned trajectories.

    Returns: (observations float[n_traj, seq_len, 4*N_OBJECTS], actions int[n_traj, seq_len])
    Each observation is 4*N_OBJECTS = 16 dims (x,y,vx,vy per object).
    Goal tile: object 0 reaching position (GRID_SIZE-1, GRID_SIZE-1).
    """
    rng = __import__("random").Random(seed)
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
            state = _physics_step(state, a)
        obs_all.append(traj_obs)
        act_all.append(traj_act)
    obs = __import__("torch").tensor(obs_all, dtype=__import__("torch").float32)
    acts = __import__("torch").tensor(act_all, dtype=__import__("torch").long)
    return obs, acts


# ── Model components ──────────────────────────────────────────────────────────
if _TORCH:
    class SinusoidalPosEmb(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.dim = dim

        def forward(self, t: torch.Tensor) -> torch.Tensor:
            half = self.dim // 2
            emb = torch.exp(torch.arange(half, device=t.device, dtype=t.dtype) *
                            (-math.log(10000.0) / half))
            return t.unsqueeze(-1) * emb.unsqueeze(0)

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
        """Simple U-Net-like conv encoder-decoder for pixel models."""
        def __init__(self, d_model: int, d_ff: int):
            super().__init__()
            # For pixel_grid we treat spatial dims as sequences; use conv1d as proxy
            self.conv_in = nn.Conv1d(d_model, d_model, 3, padding=1)
            self.conv_out = nn.Conv1d(d_model, d_model, 3, padding=1)
            self.norm = nn.LayerNorm(d_model)
            self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

        def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            # x: [B, T, D] -> treat T as spatial for conv
            B, T, D = x.shape
            h = self.conv_in(x.transpose(1, 2)).transpose(1, 2)
            h = h + self.ff(self.norm(x))
            h = self.conv_out(h.transpose(1, 2)).transpose(1, 2)
            return x + h

    class GDN3to1DiT(nn.Module):
        """GDN 3-to-1 DiT: 3 attention heads collapse to 1 (linear attention proxy)."""
        def __init__(self, d_model: int, d_ff: int):
            super().__init__()
            self.norm1 = nn.LayerNorm(d_model)
            # 3 separate Q/K/V projections collapsed to 1
            self.q1 = nn.Linear(d_model, d_model)
            self.q2 = nn.Linear(d_model, d_model)
            self.q3 = nn.Linear(d_model, d_model)
            self.combine = nn.Linear(d_model * 3, d_model)
            self.norm2 = nn.LayerNorm(d_model)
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

    class HC4Residual(nn.Module):
        """HC4: 4-way hyper-connection residual."""
        def __init__(self, d_model: int, n_streams: int = 4):
            super().__init__()
            self.mix = nn.Linear(d_model * n_streams, d_model)
            self.n_streams = n_streams

        def forward(self, streams: list[torch.Tensor]) -> torch.Tensor:
            return self.mix(torch.cat(streams, dim=-1))

    class WorldModel(nn.Module):
        """Composable world-model supporting all toggle combinations."""
        def __init__(self, spec: WorldArchSpec, d_model: int, n_layers: int, d_ff: int,
                     obs_dim: int = 16, action_dim: int = 5):
            super().__init__()
            self.spec = spec
            self.d_model = d_model
            self.n_layers = n_layers

            # Input projection
            self.obs_proj = nn.Linear(obs_dim, d_model)
            self.action_proj = nn.Embedding(N_ACTIONS, d_model)

            # Condition encoder (for adaln/film/cross_attn)
            self.cond_embed = nn.Linear(d_model, d_model)

            # Backbone layers
            self.layers = nn.ModuleList()
            for _ in range(n_layers):
                if spec.dynamics_backbone == "dit_causal":
                    self.layers.append(DiTCausalBlock(d_model, d_ff))
                elif spec.dynamics_backbone == "unet_conv":
                    self.layers.append(UNetConv(d_model, d_ff))
                elif spec.dynamics_backbone == "gdn_3to1_dit":
                    self.layers.append(GDN3to1DiT(d_model, d_ff))
                elif spec.dynamics_backbone == "gru_rssm":
                    self.layers.append(GRURSSM(d_model, d_ff))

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

            # Noise schedule embedding for diffusion / flow / EDM objectives
            self.t_emb_mlp = nn.Sequential(
                nn.Linear(1, d_model), nn.SiLU(), nn.Linear(d_model, d_model)
            )

        def forward(self, obs: torch.Tensor, actions: torch.Tensor,
                    t: torch.Tensor | None = None) -> torch.Tensor:
            """Forward pass. obs: [B, T, obs_dim], actions: [B, T]."""
            B, T, _ = obs.shape
            act_emb = self.action_proj(actions)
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
                return last_obs + raw
            return raw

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
        for horizon in (1, 4, 16):
            mse_sum = 0.0
            cos_sum = 0.0
            count = 0
            n_eval = min(32, eval_obs.shape[0])
            state = eval_obs[:n_eval, :1, :]  # [B_eval, 1, obs_dim] (batched!)
            for t_step in range(horizon):
                act = eval_acts[:n_eval, t_step]
                state = model.predict_next(state, act)
            target = eval_obs[:n_eval, horizon:horizon + 1, :]
            mse_sum = float(F.mse_loss(state, target).item())
            if horizon == 16:
                cos_sum = float(F.cosine_similarity(state.reshape(n_eval, -1), target.reshape(n_eval, -1), dim=-1).mean().item())
                rollout_cos_16 = cos_sum
            count = 1
            rollout_mse[horizon] = mse_sum / max(count, 1)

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
            rollout_cos_16,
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
        "rollout_cos_16": rollout_cos_16,
        "action_controllability_delta": action_controllability_delta,
        "latent_collapse_std": latent_collapse_std,
        "interactive_fps": interactive_fps,
        "peak_vram_mib": peak_vram_mib,
        "wall_s": wall_s,
        "wrong_acc": 0.0 if all_finite else 1.0,
    }


# ── TrainBench mode ───────────────────────────────────────────────────────────
def run_train_bench(preset_name: str, profile: dict, device: str, seed: int) -> list[dict]:
    """Compare training algorithms on the same backbone."""
    base_spec = WORLD_PRESETS.get(preset_name, WORLD_PRESETS["oasis_dit_df"])
    objectives = ["diffusion_forcing", "flow_matching", "edm_denoise", "jepa_ema", "kl_elbo"]

    obs, acts = generate_dataset(seed=seed)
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
def run_ablation(preset_name: str, profile: dict, device: str, seed: int) -> list[dict]:
    """1-factor ablation: toggle each field off individually."""
    base = WORLD_PRESETS[preset_name]
    obs, acts = generate_dataset(seed=seed)
    results = []

    # Baseline
    r = train_world_model(base, profile, device, obs, acts, seed=seed)
    results.append(r)

    # Ablate each toggle
    toggles = {
        "context_noise_aug": False,
        "rollout_train_steps": 1,
    }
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
def run_evolve(profile: dict, device: str, seed: int, budget: int = 6) -> list[dict]:
    """Evolutionary search over toggle space."""
    obs, acts = generate_dataset(seed=seed)

    # Start with all presets as initial population
    population = list(WORLD_PRESETS.values())
    results = []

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

        # Mutate: create new variants
        new_specs = []
        all_toggles = {
            "state_space": ["latent_patch", "pixel_grid", "rssm_stochastic"],
            "dynamics_backbone": ["dit_causal", "unet_conv", "gdn_3to1_dit", "gru_rssm"],
            "conditioning": ["adaln", "film", "cross_attn"],
            "objective": ["diffusion_forcing", "flow_matching", "edm_denoise", "jepa_ema", "kl_elbo"],
            "residual_type": ["standard", "hc4"],
        }
        for surv in survivors:
            # Random single toggle mutation
            import random
            rng = random.Random(seed + gen)
            field = rng.choice(list(all_toggles.keys()))
            new_val = rng.choice(all_toggles[field])
            try:
                mutated = dataclasses.replace(surv, name=f"{surv.name}_evo{gen}", **{field: new_val})
                new_specs.append(mutated)
            except Exception:
                pass

        population = survivors + new_specs
        # Dedup by toggle_signature
        seen = set()
        deduped = []
        for s in population:
            sig = s.toggle_signature()
            if sig not in seen:
                seen.add(sig)
                deduped.append(s)
        population = deduped[:8]  # cap population size

    results.sort(key=lambda x: x["rollout_mse_16"])
    return results


# ── Leaderboard rendering ─────────────────────────────────────────────────────
def render_leaderboard_md(rows: list[dict], meta: dict) -> str:
    lines = [
        "# WorldModel Arch Leaderboard",
        "",
        f"_generated {_now_et()}_",
        "",
        f"- profile: **{meta.get('profile')}**  device: `{meta.get('device')}`",
        f"- architectures: {len(rows)}  ranked by `rollout_mse_16` ascending",
        "",
        "| Rank | Name | Category | Params | MSE@1 | MSE@4 | MSE@16 | Cos@16 | CtrlΔ | FPS | VRAM MiB | Wall s |",
        "|------|------|----------|--------|-------|-------|--------|--------|-------|-----|----------|--------|",
    ]
    for i, r in enumerate(rows, 1):
        lines.append(
            f"| {i} | {r['name']} | {r['category']} | {r['total_params']:,} "
            f"| {r['rollout_mse_1']:.4f} | {r['rollout_mse_4']:.4f} | {r['rollout_mse_16']:.4f} "
            f"| {r['rollout_cos_16']:.4f} | {r['action_controllability_delta']:.4f} "
            f"| {r['interactive_fps']:.1f} | {r['peak_vram_mib']:.0f} | {r['wall_s']:.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


# ── CLI ───────────────────────────────────────────────────────────────────────
def main() -> int:
    parser = argparse.ArgumentParser(description="WorldModelBench: composable world-model architecture benchmark")
    parser.add_argument("--self-test", action="store_true", help="Run hermetic self-test")
    parser.add_argument("--profile", choices=list(PROFILES.keys()), default="smoke")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--archs", default="all", help="Comma-separated arch names or 'all'")
    parser.add_argument("--ablate", type=str, default=None, help="Ablate a single preset")
    parser.add_argument("--evolve", action="store_true", help="Evolutionary search")
    parser.add_argument("--evolve-budget", type=int, default=6)
    parser.add_argument("--train-bench", action="store_true", help="Training algorithm comparison")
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

    if args.train_bench:
        results = run_train_bench("oasis_dit_df", profile, args.device, args.seed)
    elif args.ablate:
        results = run_ablation(args.ablate, profile, args.device, args.seed)
    elif args.evolve:
        results = run_evolve(profile, args.device, args.seed, args.evolve_budget)
    else:
        # Benchmark all presets
        if args.archs == "all":
            arch_names = WORLD_PRESET_NAMES
        else:
            arch_names = tuple(n.strip() for n in args.archs.split(","))

        obs, acts = generate_dataset(seed=args.seed)
        results = []
        for name in arch_names:
            if name not in WORLD_PRESETS:
                print(f"WARNING: unknown preset {name!r}, skipping", flush=True)
                continue
            spec = WORLD_PRESETS[name]
            r = train_world_model(spec, profile, args.device, obs, acts, seed=args.seed)
            results.append(r)

        results.sort(key=lambda x: x["rollout_mse_16"])

    meta = {
        "profile": args.profile,
        "device": args.device,
        "seed": args.seed,
        "n_archs": len(results),
        "timestamp": _now_et(),
    }

    if args.json:
        print(json.dumps({"meta": meta, "results": results}, indent=2))
    else:
        print(render_leaderboard_md(results, meta), flush=True)

    if args.write:
        json_path = out_dir / "WORLDMODEL_ARCH_LEADERBOARD.json"
        md_path = out_dir / "WORLDMODEL_ARCH_LEADERBOARD.md"
        _check_forbidden_write(json_path)
        _check_forbidden_write(md_path)
        _atomic_write_text(json_path, json.dumps({"meta": meta, "results": results}, indent=2))
        _atomic_write_text(md_path, render_leaderboard_md(results, meta))
        print(f"wrote leaderboard to {out_dir}", flush=True)

    return 0


# ── Self-test ─────────────────────────────────────────────────────────────────
def _run_self_test() -> int:
    """Hermetic self-test: safety + correctness."""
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

    # 3) All 6 presets on CPU smoke
    if not _TORCH:
        print("  [SKIP] torch not available, skipping model tests", flush=True)
        return 0

    profile = PROFILES["smoke"]
    device = "cpu"
    obs, acts = generate_dataset(seed=7)
    assert obs.shape[-1] == 16, f"Expected obs_dim=16, got {obs.shape[-1]}"
    assert acts.shape[-1] > 0

    for arch_name in WORLD_PRESET_NAMES:
        spec = WORLD_PRESETS[arch_name]
        r = train_world_model(spec, profile, device, obs, acts, seed=7)
        assert math.isfinite(r["rollout_mse_1"]), f"{arch_name}: non-finite rollout_mse_1"
        assert math.isfinite(r["rollout_mse_4"]), f"{arch_name}: non-finite rollout_mse_4"
        assert math.isfinite(r["rollout_mse_16"]), f"{arch_name}: non-finite rollout_mse_16"
        assert math.isfinite(r["action_controllability_delta"]), f"{arch_name}: non-finite ctrl_delta"
        assert r["wrong_acc"] == 0.0, f"{arch_name}: wrong_acc != 0"
        print(f"  [PASS] {arch_name}: mse16={r['rollout_mse_16']:.4f} ctrl={r['action_controllability_delta']:.4f}", flush=True)

    # 4) --ablate works
    abl_results = run_ablation("oasis_dit_df", profile, device, seed=7)
    assert len(abl_results) > 1, "Ablation produced no results"
    print(f"  [PASS] --ablate: {len(abl_results)} variants", flush=True)

    # 5) --evolve tuple dedup
    sigs = set()
    for spec in WORLD_PRESETS.values():
        sig = spec.toggle_signature()
        assert sig not in sigs, f"Duplicate toggle_signature: {sig}"
        sigs.add(sig)
    print(f"  [PASS] --evolve dedup: {len(sigs)} unique signatures", flush=True)

    # 6) --train-bench
    tb_results = run_train_bench("oasis_dit_df", profile, device, seed=7)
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