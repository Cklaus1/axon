#!/usr/bin/env python3
"""WorldModelBench — Unified composable small world-model architecture & training-algorithm benchmark.

Benchmarks ~5M-30M parameter world-model architectures on a deterministic procedural 2D physics/gridworld
dataset.  Mirrors aiworld/neuroworld repos (Oasis, Diamond, Cosmos, V-JEPA, Dreamer, Axon).

Modes:
  --archs       Benchmark all 11 WORLD_PRESETS ranked by rollout_mse_16.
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
    ctrl_loss_weight: float = 0.0       # optional action-controllability (CtrlDelta) auxiliary loss
    ortho_rot: str = "none"         # none | householder2
    sigreg_weight: float = 0.0      # 0.0 | 0.005 | 0.02
    episodic_qrefine: bool = False  # NanoDisco 2-pass strictly-causal episodic query refinement
    activation: str = "gelu"        # gelu | mish
    resid_damp: float = 1.0         # 1.0 (undamped) | 0.72 (ArchEvolve damped residual)

    def toggle_signature(self) -> tuple:
        return (
            self.state_space, self.dynamics_backbone, self.conditioning,
            self.objective, self.residual_type, self.context_noise_aug,
            self.rollout_train_steps, self.optimizer, self.use_factor_moe, self.ctrl_loss_weight,
            self.ortho_rot, self.sigreg_weight, self.episodic_qrefine,
            self.activation, self.resid_damp,
        )


# ── 11 built-in WORLD_PRESETS ─────────────────────────────────────────────────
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
    "cere_omniworld_moe": WorldArchSpec(
        name="cere_omniworld_moe", category="evolved",
        state_space="rssm_stochastic", dynamics_backbone="rssm_gdn_hybrid",
        conditioning="adaln", objective="flow_matching",
        residual_type="hc4", context_noise_aug=True,
        rollout_train_steps=1, optimizer="muon_adamw",
        use_factor_moe=True,
    ),
    "cere_omniworld_jepa_moe": WorldArchSpec(
        name="cere_omniworld_jepa_moe", category="evolved",
        state_space="rssm_stochastic", dynamics_backbone="rssm_gdn_hybrid",
        conditioning="adaln", objective="jepa_ema",
        residual_type="hc4", context_noise_aug=True,
        rollout_train_steps=2, optimizer="muon_adamw",
        use_factor_moe=True,
    ),
    "cere_omniworld_v2_evo": WorldArchSpec(
        name="cere_omniworld_v2_evo", category="evolved",
        state_space="latent_patch", dynamics_backbone="gru_rssm",
        conditioning="adaln", objective="flow_matching",
        residual_type="hc4", context_noise_aug=True,
        rollout_train_steps=1, optimizer="muon_adamw",
        use_factor_moe=True,
    ),
    "cere_omniworld_v3_hybrid_moe": WorldArchSpec(
        name="cere_omniworld_v3_hybrid_moe", category="evolved",
        state_space="latent_patch", dynamics_backbone="rssm_gdn_hybrid",
        conditioning="adaln", objective="flow_matching",
        residual_type="hc4", context_noise_aug=True,
        rollout_train_steps=2, optimizer="muon_adamw",
        use_factor_moe=True, ctrl_loss_weight=0.10,
    ),
    "cere_omniworld_v3_gru_moe_engram": WorldArchSpec(
        name="cere_omniworld_v3_gru_moe_engram", category="evolved",
        state_space="latent_patch", dynamics_backbone="gru_rssm_moe",
        conditioning="adaln", objective="flow_matching",
        residual_type="hc4", context_noise_aug=True,
        rollout_train_steps=2, optimizer="muon_adamw",
        use_factor_moe=True, ctrl_loss_weight=0.10,
    ),
    "cere_omniworld_v3_gdn_mla_engram": WorldArchSpec(
        name="cere_omniworld_v3_gdn_mla_engram", category="evolved",
        state_space="latent_patch", dynamics_backbone="gru_gdn_mla_engram",
        conditioning="adaln", objective="flow_matching",
        residual_type="hc4", context_noise_aug=True,
        rollout_train_steps=2, optimizer="muon_adamw",
        use_factor_moe=True, ctrl_loss_weight=0.10,
    ),
    "cere_omniworld_v4_adaln_coconut_gdn": WorldArchSpec(
        name="cere_omniworld_v4_adaln_coconut_gdn", category="evolved",
        state_space="latent_patch", dynamics_backbone="adaln_coconut_gdn_mla",
        conditioning="adaln", objective="flow_matching",
        residual_type="hc4", context_noise_aug=True,
        rollout_train_steps=2, optimizer="muon_adamw",
        use_factor_moe=True, ctrl_loss_weight=0.10,
    ),
    "cere_omniworld_v4_surprise_gdn": WorldArchSpec(
        name="cere_omniworld_v4_surprise_gdn", category="evolved",
        state_space="latent_patch", dynamics_backbone="surprise_gdn_mla",
        conditioning="adaln", objective="flow_matching",
        residual_type="hc4", context_noise_aug=True,
        rollout_train_steps=2, optimizer="muon_adamw",
        use_factor_moe=True, ctrl_loss_weight=0.10,
    ),
    "cere_omniworld_v5_multitimescale_hier_mla": WorldArchSpec(
        name="cere_omniworld_v5_multitimescale_hier_mla", category="evolved",
        state_space="latent_patch", dynamics_backbone="multitimescale_hier_gdn_mla",
        conditioning="adaln", objective="flow_matching",
        residual_type="hc4", context_noise_aug=True,
        rollout_train_steps=4, optimizer="muon_adamw",
        use_factor_moe=True, ctrl_loss_weight=0.10,
    ),
    "cere_omniworld_v5_surprise_coconut_gru_mla": WorldArchSpec(
        name="cere_omniworld_v5_surprise_coconut_gru_mla", category="evolved",
        state_space="latent_patch", dynamics_backbone="surprise_coconut_gdn_mla",
        conditioning="adaln", objective="flow_matching",
        residual_type="hc4", context_noise_aug=True,
        rollout_train_steps=4, optimizer="muon_adamw",
        use_factor_moe=True, ctrl_loss_weight=0.10,
    ),
    "cere_omniworld_v5_falcon_parallel_gru_mla": WorldArchSpec(
        name="cere_omniworld_v5_falcon_parallel_gru_mla", category="evolved",
        state_space="latent_patch", dynamics_backbone="falcon_parallel_gru_mla",
        conditioning="adaln", objective="flow_matching",
        residual_type="hc4", context_noise_aug=True,
        rollout_train_steps=4, optimizer="muon_adamw",
        use_factor_moe=True, ctrl_loss_weight=0.10,
    ),
    "cere_omniworld_v6_hier_surprise_shallow_gelu": WorldArchSpec(
        name="cere_omniworld_v6_hier_surprise_shallow_gelu", category="evolved",
        state_space="latent_patch", dynamics_backbone="hier_surprise_shallow_gelu_mla",
        conditioning="adaln", objective="flow_matching",
        residual_type="hc4", context_noise_aug=True,
        rollout_train_steps=4, optimizer="muon_adamw",
        use_factor_moe=True, ctrl_loss_weight=0.10,
    ),
    "cere_omniworld_v7_persistent_multitimescale": WorldArchSpec(
        name="cere_omniworld_v7_persistent_multitimescale", category="evolved",
        state_space="latent_patch", dynamics_backbone="persistent_multitimescale_mla",
        conditioning="adaln", objective="flow_matching",
        residual_type="hc4", context_noise_aug=True,
        rollout_train_steps=4, optimizer="muon_adamw",
        use_factor_moe=True, ctrl_loss_weight=0.10,
    ),
    "cere_omniworld_v7_jepa_patch_world": WorldArchSpec(
        name="cere_omniworld_v7_jepa_patch_world", category="evolved",
        state_space="latent_patch", dynamics_backbone="jepa_patch_world_mla",
        conditioning="adaln", objective="flow_matching",
        residual_type="hc4", context_noise_aug=True,
        rollout_train_steps=4, optimizer="muon_adamw",
        use_factor_moe=True, ctrl_loss_weight=0.10,
    ),
    "cere_omniworld_v7_distributional_flow": WorldArchSpec(
        name="cere_omniworld_v7_distributional_flow", category="evolved",
        state_space="latent_patch", dynamics_backbone="distributional_flow_mla",
        conditioning="adaln", objective="flow_matching",
        residual_type="hc4", context_noise_aug=True,
        rollout_train_steps=4, optimizer="muon_adamw",
        use_factor_moe=True, ctrl_loss_weight=0.10,
    ),
    "cere_omniworld_v8_prh_sigreg_qrefine": WorldArchSpec(
        name="cere_omniworld_v8_prh_sigreg_qrefine", category="evolved",
        state_space="latent_patch", dynamics_backbone="distributional_flow_mla",
        conditioning="adaln", objective="flow_matching",
        residual_type="hc4", context_noise_aug=True,
        rollout_train_steps=4, optimizer="muon_adamw",
        use_factor_moe=True, ctrl_loss_weight=0.10,
        ortho_rot="householder2", sigreg_weight=0.005, episodic_qrefine=True,
    ),
    "prh_householder_world_mish_damp": WorldArchSpec(
        name="prh_householder_world_mish_damp", category="evolved",
        state_space="latent_patch", dynamics_backbone="distributional_flow_mla",
        conditioning="adaln", objective="flow_matching",
        residual_type="hc4", context_noise_aug=True,
        rollout_train_steps=4, optimizer="muon_adamw",
        use_factor_moe=True, ctrl_loss_weight=0.10,
        ortho_rot="householder2", sigreg_weight=0.005, episodic_qrefine=True,
        activation="mish", resid_damp=0.72,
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
SUPPORTED_REGIMES = ("deterministic", "stochastic", "omniworld")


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




def _sym_invariant(state: list[list[float]], action: int, prev_collision: int, prev_fsm: int) -> int:
    """Compute the 8-class discrete symbolic invariant from exact algebraic/program invariants.

    Encodes 3 bits:
      bit 0 (LSB): parity of floor(active-object quadrant) sum mod 2
      bit 1: collision/boundary assertion — any pair within 1.0 units OR any object at boundary
      bit 2 (MSB): FSM opcode step (prev_fsm + action) mod 2

    Returns int in 0..7.
    """
    # bit 0: quadrant parity of all objects
    q_sum = sum(int(x // (GRID_SIZE / 2)) + int(y // (GRID_SIZE / 2)) for x, y, *_ in state)
    bit0 = q_sum & 1
    # bit 1: collision or boundary assertion
    bit1 = prev_collision
    for i, (xi, yi, *_ ) in enumerate(state):
        if xi < 0.5 or xi > GRID_SIZE - 1.5 or yi < 0.5 or yi > GRID_SIZE - 1.5:
            bit1 = 1
            break
        for j in range(i + 1, len(state)):
            xj, yj = state[j][0], state[j][1]
            if math.sqrt((xi - xj) ** 2 + (yi - yj) ** 2) < 1.0:
                bit1 = 1
                break
        if bit1:
            break
    # bit 2: FSM opcode driven by action + collision transition
    bit2 = (prev_fsm + action + prev_collision) & 1
    return bit0 | (bit1 << 1) | (bit2 << 2)


def _sense_features(state: list[list[float]], action: int, collision: int, sym_cls: int) -> list[float]:
    """Compute synchronized 8-dim SenseWorld perceptual target (audio spectrum + visual field).

    Bands 0..3: collision/boundary transient impulse & per-object kinetic energy spectrum.
    Bands 4..5: Doppler velocity pitch & radial motion cue.
    Bands 6..7: symbolic opcode harmonic chime & spatial visual centroid brightness.
    """
    ke = [0.5 * (vx * vx + vy * vy) for _, _, vx, vy in state]
    b0 = float(collision) * 0.8 + min(1.0, sum(ke))
    b1 = min(1.0, ke[0] + ke[1])
    b2 = min(1.0, ke[2] + ke[3])
    b3 = float(sum(1 for x, y, *_ in state if x < 0.6 or x > GRID_SIZE - 1.6 or y < 0.6 or y > GRID_SIZE - 1.6)) / float(len(state))
    mean_vx = sum(vx for _, _, vx, _ in state) / float(len(state))
    mean_vy = sum(vy for _, _, _, vy in state) / float(len(state))
    b4 = math.tanh(2.0 * mean_vx)
    b5 = math.tanh(2.0 * mean_vy)
    b6 = math.sin(0.785398 * float(sym_cls) + 0.25 * float(action))
    cx = sum(x for x, *_ in state) / (float(len(state)) * GRID_SIZE)
    cy = sum(y for _, y, *_ in state) / (float(len(state)) * GRID_SIZE)
    b7 = 0.5 * (cx + cy)
    return [b0, b1, b2, b3, b4, b5, b6, b7]


def generate_dataset(n_trajectories: int = 200, seq_len: int = 68, seed: int = 42,
                     regime: str = "deterministic"):
    """Generate action-conditioned trajectories under the specified regime.

    Returns:
      (obs float[N, T, 16], acts int[N, T], sym_targets int[N, T]|None, sense_targets float[N, T, 8]|None)
    For `omniworld`, uses stochastic DynWorld physics + exact SymWorld symbolic invariants
    + synchronized 8-band SenseWorld acoustic/visual targets computed from real per-step states & actions.
    """
    if regime not in SUPPORTED_REGIMES:
        raise ValueError(f"Unknown regime {regime!r}; expected one of {SUPPORTED_REGIMES}")
    rng = random.Random(seed)
    obs_all = []
    act_all = []
    sym_all = []
    sense_all = []
    is_omni = (regime == "omniworld")
    use_stoch = regime in ("stochastic", "omniworld")
    for _ in range(n_trajectories):
        state = []
        for _i in range(N_OBJECTS):
            x = rng.uniform(0.5, GRID_SIZE - 1.5)
            y = rng.uniform(0.5, GRID_SIZE - 1.5)
            vx = rng.uniform(-0.3, 0.3)
            vy = rng.uniform(-0.3, 0.3)
            state.append([x, y, vx, vy])
        traj_obs = []
        traj_act = []
        traj_sym = []
        traj_sense = []
        prev_collision = 0
        prev_fsm = 0
        for _t in range(seq_len):
            a = rng.randint(0, N_ACTIONS - 1)
            traj_act.append(a)
            flat = [v for obj in state for v in obj]
            traj_obs.append(flat)
            if is_omni:
                collision = 0
                for i in range(len(state)):
                    for j in range(i + 1, len(state)):
                        if math.hypot(state[i][0] - state[j][0], state[i][1] - state[j][1]) < 1.0:
                            collision = 1
                            break
                    if collision:
                        break
                sym_cls = _sym_invariant(state, a, prev_collision, prev_fsm)
                traj_sym.append(sym_cls)
                traj_sense.append(_sense_features(state, a, collision, sym_cls))
                prev_collision = collision
                prev_fsm = (prev_fsm + a + collision) & 7
            if use_stoch:
                state = _physics_step_stochastic(state, a, rng)
            else:
                state = _physics_step(state, a)
        obs_all.append(traj_obs)
        act_all.append(traj_act)
        if is_omni:
            sym_all.append(traj_sym)
            sense_all.append(traj_sense)
    obs = torch.tensor(obs_all, dtype=torch.float32)
    acts = torch.tensor(act_all, dtype=torch.long)
    if is_omni:
        sym_targets = torch.tensor(sym_all, dtype=torch.long)
        sense_targets = torch.tensor(sense_all, dtype=torch.float32)
        return obs, acts, sym_targets, sense_targets
    return obs, acts, None, None


# ── Model components ──────────────────────────────────────────────────────────
if _TORCH:
    def _make_act(activation: str = "gelu"):
        """Return the activation module based on the activation string."""
        if activation == "gelu":
            return nn.GELU()
        if activation == "mish":
            return nn.Mish()
        raise ValueError(f"Unsupported activation {activation!r}; expected 'gelu' or 'mish'")

    class AdaLNBlock(nn.Module):
        def __init__(self, d_model: int, d_ff: int, activation: str = "gelu"):
            super().__init__()
            self.norm1 = nn.LayerNorm(d_model)
            self.attn = nn.MultiheadAttention(d_model, 4, batch_first=True)
            self.norm2 = nn.LayerNorm(d_model)
            self.ff = nn.Sequential(nn.Linear(d_model, d_ff), _make_act(activation), nn.Linear(d_ff, d_model))
            self.adaln_proj = nn.Linear(d_model, 2 * d_model)

        def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            scale, shift = self.adaln_proj(cond).chunk(2, dim=-1)
            h = self.norm1(x) * (1 + scale) + shift
            T = h.shape[1]
            causal_mask = (
                torch.triu(torch.ones(T, T, device=h.device, dtype=torch.bool), diagonal=1)
                if T > 1
                else None
            )
            h, _ = self.attn(h, h, h, attn_mask=causal_mask, need_weights=False)
            x = x + h
            scale2, shift2 = self.adaln_proj(cond).chunk(2, dim=-1)
            h2 = self.norm2(x) * (1 + scale2) + shift2
            x = x + self.ff(h2)
            return x

    class FiLMBlock(nn.Module):
        def __init__(self, d_model: int, d_ff: int, activation: str = "gelu"):
            super().__init__()
            self.norm = nn.LayerNorm(d_model)
            self.ff = nn.Sequential(nn.Linear(d_model, d_ff), _make_act(activation), nn.Linear(d_ff, d_model))
            self.film_proj = nn.Linear(d_model, 2 * d_model)

        def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            gamma, beta = self.film_proj(cond).chunk(2, dim=-1)
            h = self.norm(x)
            h = self.ff(h)
            h = gamma * h + beta
            return x + h

    class CrossAttnBlock(nn.Module):
        def __init__(self, d_model: int, d_ff: int, activation: str = "gelu"):
            super().__init__()
            self.norm1 = nn.LayerNorm(d_model)
            self.self_attn = nn.MultiheadAttention(d_model, 4, batch_first=True)
            self.cross_attn = nn.MultiheadAttention(d_model, 4, batch_first=True)
            self.norm2 = nn.LayerNorm(d_model)
            self.ff = nn.Sequential(nn.Linear(d_model, d_ff), _make_act(activation), nn.Linear(d_ff, d_model))

        def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            h, _ = self.self_attn(x, x, x)
            x = x + h
            h2, _ = self.cross_attn(x, cond, cond)
            x = x + h2
            x = x + self.ff(self.norm2(x))
            return x

    class GRURSSM(nn.Module):
        def __init__(self, d_model: int, d_ff: int, activation: str = "gelu"):
            super().__init__()
            self.gru = nn.GRUCell(d_model, d_model)
            self.norm = nn.LayerNorm(d_model)
            self.ff = nn.Sequential(nn.Linear(d_model, d_ff), _make_act(activation), nn.Linear(d_ff, d_model))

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
        def __init__(self, d_model: int, d_ff: int, activation: str = "gelu"):
            super().__init__()
            self.norm1 = nn.LayerNorm(d_model)
            self.attn = nn.MultiheadAttention(d_model, 4, batch_first=True)
            self.norm2 = nn.LayerNorm(d_model)
            self.ff = nn.Sequential(nn.Linear(d_model, d_ff), _make_act(activation), nn.Linear(d_ff, d_model))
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
        def __init__(self, d_model: int, d_ff: int, activation: str = "gelu"):
            super().__init__()
            self.conv_in = nn.Conv1d(d_model, d_model, 3, padding=0)
            self.conv_out = nn.Conv1d(d_model, d_model, 3, padding=0)
            self.norm = nn.LayerNorm(d_model)
            self._act = _make_act(activation)
            self.ff = nn.Sequential(nn.Linear(d_model, d_ff), self._act, nn.Linear(d_ff, d_model))

        def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            h = self.conv_in(F.pad(x.transpose(1, 2), (2, 0))).transpose(1, 2)
            h = self._act(h) + self.ff(self.norm(x))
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
        def __init__(self, d_model: int, d_ff: int, n_experts: int = 4, top_k: int = 2, activation: str = "gelu"):
            super().__init__()
            self.n_experts = n_experts
            self.top_k = top_k
            self.router = nn.Linear(d_model, n_experts, bias=False)
            # Aux-loss-free load balancing: per-expert bias buffers (updated post-step)
            self.register_buffer("bias", torch.zeros(n_experts))
            # 3 real experts (visual/spatial, kinematics/physics, interaction/collision)
            self.experts = nn.ModuleList([
                nn.Sequential(nn.Linear(d_model, d_ff), _make_act(activation), nn.Linear(d_ff, d_model)),
                nn.Sequential(nn.Linear(d_model, d_ff), _make_act(activation), nn.Linear(d_ff, d_model)),
                nn.Sequential(nn.Linear(d_model, d_ff), _make_act(activation), nn.Linear(d_ff, d_model)),
            ])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """x: [B, T, D] or [B, D] -> same shape. Expert 3 is a zero-FLOP identity (returns 0)."""
            squeeze = x.dim() == 2
            if squeeze:
                x = x.unsqueeze(1)  # [B, 1, D]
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
            out = out.reshape(B, T, D)
            if squeeze:
                out = out.squeeze(1)
            return out

    class GDN3to1DiT(nn.Module):
        """GDN 3-to-1 DiT: 3 attention heads collapse to 1 (linear attention proxy)."""
        def __init__(self, d_model: int, d_ff: int, use_factor_moe: bool = False, activation: str = "gelu"):
            super().__init__()
            self.norm1 = nn.LayerNorm(d_model)
            # 3 separate Q/K/V projections collapsed to 1
            self.q1 = nn.Linear(d_model, d_model)
            self.q2 = nn.Linear(d_model, d_model)
            self.q3 = nn.Linear(d_model, d_model)
            self.combine = nn.Linear(d_model * 3, d_model)
            self.norm2 = nn.LayerNorm(d_model)
            if use_factor_moe:
                self.ff: nn.Module = FactorizedWorldMoE(d_model, d_ff, activation=activation)
            else:
                self.ff = nn.Sequential(nn.Linear(d_model, d_ff), _make_act(activation), nn.Linear(d_ff, d_model))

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
        def __init__(self, d_model: int, d_ff: int, use_factor_moe: bool = False, activation: str = "gelu"):
            super().__init__()
            self.gdn = GDN3to1DiT(d_model, d_ff, use_factor_moe=use_factor_moe, activation=activation)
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

    class GRURSSMMoE(nn.Module):
        """GRU-RSSM with FactorizedWorldMoE: combines the ultra-stable GRU recurrent
        state with the factorized MoE feed-forward path.
        """
        def __init__(self, d_model: int, d_ff: int, use_factor_moe: bool = False, activation: str = "gelu"):
            super().__init__()
            self.gru = nn.GRUCell(d_model, d_model)
            self.norm = nn.LayerNorm(d_model)
            if use_factor_moe:
                self.ff: nn.Module = FactorizedWorldMoE(d_model, d_ff, activation=activation)
            else:
                self.ff = nn.Sequential(nn.Linear(d_model, d_ff), _make_act(activation), nn.Linear(d_ff, d_model))

        def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            B, T, D = x.shape
            h = cond[:, 0, :]  # initial hidden from condition
            outs = []
            for t in range(T):
                h = self.gru(x[:, t, :], h)
                h = self.norm(h)
                h = h + self.ff(h)
                outs.append(h)
            return torch.stack(outs, dim=1)

    class RSSM_GDN_MLA_Engam(nn.Module):
        """RSSM-GDN Hybrid augmented with a low-rank MLA causal attention residual
        (kv_dim = max(32, d_model // 4)).
        """
        def __init__(self, d_model: int, d_ff: int, use_factor_moe: bool = False, activation: str = "gelu"):
            super().__init__()
            kv_dim = max(32, d_model // 4)
            self.gdn = RSSM_GDN_Hybrid(d_model, d_ff, use_factor_moe=use_factor_moe, activation=activation)
            self.q = nn.Linear(d_model, kv_dim)
            self.k = nn.Linear(d_model, kv_dim)
            self.v = nn.Linear(d_model, d_model)
            self.out = nn.Linear(d_model, d_model)
            self.gate = nn.Parameter(torch.zeros(d_model))  # zero-initialized output gate

        def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            B, T, D = x.shape
            base = self.gdn(x, cond)

            q = self.q(x)
            k = self.k(x)
            v = self.v(x)
            # Causal masking (upper triangular) with standard 1/sqrt(d_k) scaling
            mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
            attn = torch.bmm(q, k.transpose(1, 2)) * (q.shape[-1] ** -0.5)
            attn = attn.masked_fill(mask, float("-inf"))
            attn = F.softmax(attn, dim=-1)
            mla_out = torch.bmm(attn, v)
            mla_out = self.out(mla_out)
            # Zero-initialized tanh gate so step-0 starts cleanly at 0.0
            fused = base + torch.tanh(self.gate) * mla_out

            # Bounded clamp (reuse RSSM_GDN_Hybrid's logic)
            delta = fused - x
            delta = 2.0 * torch.tanh(delta / 2.0)
            return x + delta

    class GRU_GDN_MLA_Engam(nn.Module):
        """RSSM_GDN_MLA_Engam fused with a lightweight GRU residual stream for extra
        stable recurrent dynamics, matching the gru_rssm_moe interface.
        """
        def __init__(self, d_model: int, d_ff: int, use_factor_moe: bool = False, activation: str = "gelu"):
            super().__init__()
            self.mla_engram = RSSM_GDN_MLA_Engam(d_model, d_ff, use_factor_moe=use_factor_moe, activation=activation)
            self.gru = nn.GRUCell(d_model, d_model)
            self.gamma = nn.Parameter(torch.zeros(d_model))

        def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            B, T, D = x.shape
            base = self.mla_engram(x, cond)
            h = torch.zeros(B, D, device=x.device, dtype=x.dtype)
            mem = []
            for t in range(T):
                h = self.gru(base[:, t, :], h)
                mem.append(h)
            mem = torch.stack(mem, dim=1)
            fused = base + torch.tanh(self.gamma) * mem
            delta = fused - x
            delta = 2.0 * torch.tanh(delta / 2.0)
            return x + delta

    class AdaLNCoconutGDNMLA(nn.Module):
        """ArchEvolve-Code discovery: GRU_GDN_MLA_Engam wrapped with strictly causal
        prefix-mean AdaLN modulation + left-padded causal depthwise conv (k=4) and a
        2-step Coconut continuous-latent MLP refinement, fused via bounded delta."""
        def __init__(self, d_model: int, d_ff: int, use_factor_moe: bool = False, activation: str = "gelu"):
            super().__init__()
            self.core = GRU_GDN_MLA_Engam(d_model, d_ff, use_factor_moe=use_factor_moe, activation=activation)
            # Strictly causal prefix-mean AdaLN: cumsum(x)/arange(1..T) -> zero-init Linear(D, 2D)
            self.adaln = nn.Linear(d_model, 2 * d_model)
            nn.init.zeros_(self.adaln.weight)
            nn.init.zeros_(self.adaln.bias)
            # Left-padded depthwise causal conv (k=4, pad=(3,0)): step t sees only t-3..t
            self.dwconv = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model, padding=0)
            # 2-step Coconut continuous latent refinement (token-wise, zero future leak)
            self.fc1 = nn.Linear(d_model, d_ff)
            self.fc2 = nn.Linear(d_ff, d_model)
            nn.init.normal_(self.fc2.weight, std=0.02)
            nn.init.zeros_(self.fc2.bias)
            # Zero-init gamma gives exact step-0 identity while non-zero fc2 ensures live grad on step 1
            self.gamma = nn.Parameter(torch.zeros(d_model))

        def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            B, T, D = x.shape
            base = self.core(x, cond)

            # Strictly causal prefix-mean modulation (no future leakage)
            counts = torch.arange(1, T + 1, device=x.device, dtype=torch.float32).view(1, T, 1)
            prefix = (torch.cumsum(x.float(), dim=1) / counts).to(x.dtype)
            scale, shift = self.adaln(prefix).chunk(2, dim=-1)
            x_mod = x * (1.0 + 0.5 * torch.tanh(scale)) + 0.5 * shift

            # Left-padded causal depthwise conv over the modulated stream
            conv_out = self.dwconv(F.pad(x_mod.transpose(1, 2), (3, 0)))[..., :T].transpose(1, 2)

            # Token-wise 2-step Coconut continuous latent refinement (strictly causal)
            z = F.silu(conv_out)
            for _ in range(2):
                z = z + self.fc2(F.silu(self.fc1(z)))

            fused = base + torch.tanh(self.gamma) * z
            delta = fused - x
            delta = 2.0 * torch.tanh(delta / 2.0)
            return x + delta

    class SurpriseGDNMLA(nn.Module):
        """ArchEvolve-Code discovery: GRU_GDN_MLA_Engam wrapped with a strictly causal
        prediction-error surprise-gated residual correction, fused via bounded delta."""
        def __init__(self, d_model: int, d_ff: int, use_factor_moe: bool = False, activation: str = "gelu"):
            super().__init__()
            self.core = GRU_GDN_MLA_Engam(d_model, d_ff, use_factor_moe=use_factor_moe, activation=activation)
            # Small non-zero err_proj + zero-init gamma: exact step-0 identity with live step-1 grad
            self.err_proj = nn.Linear(d_model, d_model)
            nn.init.normal_(self.err_proj.weight, std=0.02)
            nn.init.zeros_(self.err_proj.bias)
            self.gamma = nn.Parameter(torch.zeros(d_model))

        def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            B, T, D = x.shape
            base = self.core(x, cond)

            # Strictly causal prediction-error surprise gate: surprise_t from (base - x)
            err = base - x
            surprise = torch.tanh(err.norm(dim=-1, keepdim=True)) * self.err_proj(err)

            fused = base + torch.tanh(self.gamma) * surprise
            delta = fused - x
            delta = 2.0 * torch.tanh(delta / 2.0)
            return x + delta

    class MultiTimescaleHierGDNMLA(nn.Module):
        """GRU_GDN_MLA_Engam wrapped with a strictly causal slow-timescale EMA anchor:
        alpha_t = 0.25 * sigmoid(slow_gate(base_t)), s_t = (1-alpha_t)*s_{t-1} + alpha_t*base_t,
        fused via slow_proj(s) * tanh(gamma) + bounded 2*tanh(delta/2) residual."""
        def __init__(self, d_model: int, d_ff: int, use_factor_moe: bool = False, activation: str = "gelu"):
            super().__init__()
            self.core = GRU_GDN_MLA_Engam(d_model, d_ff, use_factor_moe=use_factor_moe, activation=activation)
            self.slow_gate = nn.Linear(d_model, 1)
            nn.init.zeros_(self.slow_gate.bias)
            self.slow_proj = nn.Linear(d_model, d_model)
            nn.init.normal_(self.slow_proj.weight, std=0.02)
            nn.init.zeros_(self.slow_proj.bias)
            self.gamma = nn.Parameter(torch.zeros(d_model))

        def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            B, T, D = x.shape
            base = self.core(x, cond)

            # Strictly causal slow-timescale EMA anchor (zero future leak)
            alpha = 0.25 * torch.sigmoid(self.slow_gate(base))  # [B, T, 1]
            s = torch.zeros(B, D, device=x.device, dtype=x.dtype)
            ema_out = []
            for t in range(T):
                a_t = alpha[:, t, :]
                s = (1.0 - a_t) * s + a_t * base[:, t, :]
                ema_out.append(s)
            ema_out = torch.stack(ema_out, dim=1)  # [B, T, D]

            fused = base + torch.tanh(self.gamma) * self.slow_proj(ema_out)
            delta = fused - x
            delta = 2.0 * torch.tanh(delta / 2.0)
            return x + delta

    class SurpriseCoconutGDNMLA(nn.Module):
        """GRU_GDN_MLA_Engam wrapped with BOTH strictly causal prefix-mean AdaLN +
        1-step Coconut latent MLP AND strictly causal surprise gate sigmoid(norm(err)) * err_proj(err),
        fused via zero-init gamma + bounded 2*tanh(delta/2)."""
        def __init__(self, d_model: int, d_ff: int, use_factor_moe: bool = False, activation: str = "gelu"):
            super().__init__()
            self.core = GRU_GDN_MLA_Engam(d_model, d_ff, use_factor_moe=use_factor_moe, activation=activation)
            # Strictly causal prefix-mean AdaLN
            self.adaln = nn.Linear(d_model, 2 * d_model)
            nn.init.zeros_(self.adaln.weight)
            nn.init.zeros_(self.adaln.bias)
            # 1-step Coconut latent MLP
            self.coconut_fc1 = nn.Linear(d_model, d_ff)
            self.coconut_fc2 = nn.Linear(d_ff, d_model)
            nn.init.normal_(self.coconut_fc2.weight, std=0.02)
            nn.init.zeros_(self.coconut_fc2.bias)
            # Strictly causal surprise gate
            self.surprise_proj = nn.Linear(d_model, d_model)
            nn.init.normal_(self.surprise_proj.weight, std=0.02)
            nn.init.zeros_(self.surprise_proj.bias)
            self.gamma = nn.Parameter(torch.zeros(d_model))

        def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            B, T, D = x.shape
            base = self.core(x, cond)

            # Strictly causal prefix-mean AdaLN (no future leakage)
            counts = torch.arange(1, T + 1, device=x.device, dtype=torch.float32).view(1, T, 1)
            prefix = (torch.cumsum(x.float(), dim=1) / counts).to(x.dtype)
            scale, shift = self.adaln(prefix).chunk(2, dim=-1)
            x_mod = x * (1.0 + 0.5 * torch.tanh(scale)) + 0.5 * shift

            # 1-step Coconut latent MLP refinement (token-wise, strictly causal)
            z = F.silu(self.coconut_fc2(F.silu(self.coconut_fc1(x_mod))))

            # Strictly causal surprise gate: sigmoid(norm(err)) * proj(err)
            err = base - x
            surprise = torch.sigmoid(err.norm(dim=-1, keepdim=True)) * self.surprise_proj(err)

            fused = base + torch.tanh(self.gamma) * (z + surprise)
            delta = fused - x
            delta = 2.0 * torch.tanh(delta / 2.0)
            return x + delta

    class HierSurpriseShallowGELUMLA(nn.Module):
        """Wave-3 fusion: GRU_GDN_MLA_Engam wrapped with strictly causal slow-timescale
        EMA anchor + prefix-mean AdaLN + 1-step shallow GELU Coconut MLP + surprise gate,
        fused via two zero-init vector gates (gamma_slow, gamma_fast) + bounded
        2*tanh(delta/2).  GELU is the Wave-3A-2 ArchEvolve-Code #1 activation discovery."""
        def __init__(self, d_model: int, d_ff: int, use_factor_moe: bool = False, activation: str = "gelu"):
            super().__init__()
            self.core = GRU_GDN_MLA_Engam(d_model, d_ff, use_factor_moe=use_factor_moe, activation=activation)
            # Strictly causal slow-timescale EMA anchor
            self.slow_gate = nn.Linear(d_model, 1)
            nn.init.zeros_(self.slow_gate.bias)
            self.slow_proj = nn.Linear(d_model, d_model)
            nn.init.normal_(self.slow_proj.weight, std=0.02)
            nn.init.zeros_(self.slow_proj.bias)
            # Strictly causal prefix-mean AdaLN
            self.adaln = nn.Linear(d_model, 2 * d_model)
            nn.init.zeros_(self.adaln.weight)
            nn.init.zeros_(self.adaln.bias)
            # 1-step shallow GELU Coconut latent MLP
            self.coconut_fc1 = nn.Linear(d_model, d_ff)
            self.coconut_fc2 = nn.Linear(d_ff, d_model)
            nn.init.normal_(self.coconut_fc2.weight, std=0.02)
            nn.init.zeros_(self.coconut_fc2.bias)
            # Strictly causal surprise gate
            self.surprise_proj = nn.Linear(d_model, d_model)
            nn.init.normal_(self.surprise_proj.weight, std=0.02)
            nn.init.zeros_(self.surprise_proj.bias)
            # Two zero-init learnable fusion gates
            self.gamma_slow = nn.Parameter(torch.zeros(d_model))
            self.gamma_fast = nn.Parameter(torch.zeros(d_model))

        def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            B, T, D = x.shape
            base = self.core(x, cond)

            # Strictly causal slow-timescale EMA anchor (zero future leak)
            alpha = 0.25 * torch.sigmoid(self.slow_gate(base))  # [B, T, 1]
            s = torch.zeros(B, D, device=x.device, dtype=x.dtype)
            ema_out = []
            for t in range(T):
                a_t = alpha[:, t, :]
                s = (1.0 - a_t) * s + a_t * base[:, t, :]
                ema_out.append(s)
            ema_out = torch.stack(ema_out, dim=1)  # [B, T, D]

            # Strictly causal prefix-mean AdaLN (no future leakage)
            counts = torch.arange(1, T + 1, device=x.device, dtype=torch.float32).view(1, T, 1)
            prefix = (torch.cumsum(x.float(), dim=1) / counts).to(x.dtype)
            scale, shift = self.adaln(prefix).chunk(2, dim=-1)
            x_mod = x * (1.0 + 0.5 * torch.tanh(scale)) + 0.5 * shift

            # 1-step shallow GELU Coconut latent MLP (token-wise, strictly causal)
            z = F.gelu(self.coconut_fc2(F.gelu(self.coconut_fc1(x_mod))))

            # Strictly causal surprise gate: sigmoid(norm(err)) * proj(err)
            err = base - x
            surprise = torch.sigmoid(err.norm(dim=-1, keepdim=True)) * self.surprise_proj(err)

            # Fuse slow + fast branches via two zero-init learnable gates
            fused = base + torch.tanh(self.gamma_slow) * self.slow_proj(ema_out) \
                      + torch.tanh(self.gamma_fast) * (z + surprise)
            delta = 2.0 * torch.tanh((fused - x) / 2.0)
            return x + delta

    class PersistentMultiTimescaleWorldBlock(nn.Module):
        """v7 frontier: persistent slow-timescale state carried across autoregressive ticks.
        Zero future leak; full causal scan when T>1, persistent EMA buffer when T=1."""
        def __init__(self, d_model: int, d_ff: int, use_factor_moe: bool = False, activation: str = "gelu"):
            super().__init__()
            self.core = HierSurpriseShallowGELUMLA(d_model, d_ff, use_factor_moe=use_factor_moe, activation=activation)
            self.alpha_persist = nn.Parameter(torch.zeros(d_model))
            self.gamma_persist = nn.Parameter(torch.zeros(d_model))
            self.register_buffer("_persistent_slow_state", torch.zeros(1, d_model))

        def reset_persistent_state(self) -> None:
            with torch.no_grad():
                d = self._persistent_slow_state.shape[-1]
                self._persistent_slow_state = torch.zeros(
                    1, d, device=self._persistent_slow_state.device, dtype=self._persistent_slow_state.dtype
                )

        def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            B, T, D = x.shape
            base = self.core(x, cond)
            alpha = torch.sigmoid(self.alpha_persist)
            if T == 1:
                if self._persistent_slow_state.shape[0] != B or self._persistent_slow_state.device != x.device:
                    self._persistent_slow_state = torch.zeros(B, D, device=x.device, dtype=x.dtype)
                s_prev = self._persistent_slow_state.detach().to(device=x.device, dtype=x.dtype)
                s_cur = (1.0 - alpha) * s_prev + alpha * base[:, 0, :]
                with torch.no_grad():
                    self._persistent_slow_state = s_cur.detach().clone()
                slow_out = s_cur.unsqueeze(1)
            else:
                # Full causal scan from zeros when T > 1 (no persistent state carryover)
                s = torch.zeros(B, D, device=x.device, dtype=x.dtype)
                ema_steps: list[torch.Tensor] = []
                for t in range(T):
                    s = (1.0 - alpha) * s + alpha * base[:, t, :]
                    ema_steps.append(s)
                slow_out = torch.stack(ema_steps, dim=1)
            fused = base + torch.tanh(self.gamma_persist) * slow_out
            delta = 2.0 * torch.tanh((fused - x) / 2.0)
            return x + delta

    class JEPAPatchLatentWorldBlock(nn.Module):
        """v7 frontier: hierarchical 2-scale patch encoder + stop-gradient EMA latent
        consistency projection. Strictly causal via left-padded causal AvgPool1d."""
        def __init__(self, d_model: int, d_ff: int, use_factor_moe: bool = False, activation: str = "gelu"):
            super().__init__()
            self.core = HierSurpriseShallowGELUMLA(d_model, d_ff, use_factor_moe=use_factor_moe, activation=activation)
            self.fine_proj = nn.Linear(d_model, d_model)
            nn.init.normal_(self.fine_proj.weight, std=0.02)
            nn.init.zeros_(self.fine_proj.bias)
            self.coarse_proj = nn.Linear(d_model, d_model)
            nn.init.normal_(self.coarse_proj.weight, std=0.02)
            nn.init.zeros_(self.coarse_proj.bias)
            self.cross_scale_fuse = nn.Linear(2 * d_model, d_model)
            nn.init.normal_(self.cross_scale_fuse.weight, std=0.02)
            nn.init.zeros_(self.cross_scale_fuse.bias)
            self.jepa_pred = nn.Linear(d_model, d_model)
            nn.init.normal_(self.jepa_pred.weight, std=0.02)
            nn.init.zeros_(self.jepa_pred.bias)
            self.gamma_jepa = nn.Parameter(torch.zeros(d_model))
            self.jepa_aux_loss: torch.Tensor | None = None

        def _causal_avg_pool_k2(self, x: torch.Tensor) -> torch.Tensor:
            # Strictly causal left-padded k=2 average pool: out[0]=x[0], out[t]=0.5*(x[t-1]+x[t])
            xp = F.pad(x.transpose(1, 2), (1, 0), mode="replicate")
            return F.avg_pool1d(xp, kernel_size=2, stride=1).transpose(1, 2)

        def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            base = self.core(x, cond)
            fine = self.fine_proj(x)
            coarse = self.coarse_proj(self._causal_avg_pool_k2(x))
            cross = self.cross_scale_fuse(torch.cat([fine, coarse], dim=-1))
            # EMA latent consistency (stop-gradient target)
            target = base.detach()
            pred = self.jepa_pred(cross)
            if self.training:
                self.jepa_aux_loss = F.mse_loss(pred, target)
            else:
                self.jepa_aux_loss = None
            fused = base + torch.tanh(self.gamma_jepa) * (cross + pred)
            delta = 2.0 * torch.tanh((fused - x) / 2.0)
            return x + delta

    class DistributionalFlowWorldBlock(nn.Module):
        """v7 frontier: calibrated uncertainty/distributional latent refinement head.
        Predicts (mu_delta, log_std); deterministic mean in eval, reparameterized in train."""
        def __init__(self, d_model: int, d_ff: int, use_factor_moe: bool = False, activation: str = "gelu"):
            super().__init__()
            self.core = HierSurpriseShallowGELUMLA(d_model, d_ff, use_factor_moe=use_factor_moe, activation=activation)
            self.dist_head = nn.Linear(d_model, 2 * d_model)
            nn.init.normal_(self.dist_head.weight, std=0.02)
            nn.init.zeros_(self.dist_head.bias)
            self.gamma_dist = nn.Parameter(torch.zeros(d_model))
            self.dist_aux_loss: torch.Tensor | None = None

        def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            B, T, D = x.shape
            base = self.core(x, cond)
            dist = self.dist_head(base)
            mu_delta, log_std = dist.chunk(2, dim=-1)
            log_std = log_std.clamp(-4.0, 1.5)
            if self.training:
                eps = torch.randn_like(mu_delta)
                residual = mu_delta + 0.05 * torch.exp(log_std) * eps
                # Calibrated Gaussian heteroscedastic NLL using sigma = exp(log_std):
                # 0.5 * (mu^2 / sigma^2 + log(sigma^2)) = 0.5 * (mu^2 * exp(-2*log_std) + 2*log_std)
                nll = 0.5 * (mu_delta.pow(2) * torch.exp(-2.0 * log_std) + 2.0 * log_std)
                self.dist_aux_loss = nll.mean()
            else:
                self.dist_aux_loss = None
                residual = mu_delta
            fused = base + torch.tanh(self.gamma_dist) * residual
            delta = 2.0 * torch.tanh((fused - x) / 2.0)
            return x + delta

    class FalconParallelGRUMLABlock(nn.Module):
        """GRU_GDN_MLA_Engam wrapped with a strictly causal parallel selective diagonal SSM branch:
        left-padded depthwise Conv1d k=4 + sigmoid decay scan s_t = a_t * s_{t-1} + (1-a_t) * u_t,
        gated by zero-init gamma + bounded 2*tanh(delta/2)."""
        def __init__(self, d_model: int, d_ff: int, use_factor_moe: bool = False, activation: str = "gelu"):
            super().__init__()
            self.core = GRU_GDN_MLA_Engam(d_model, d_ff, use_factor_moe=use_factor_moe, activation=activation)
            self.dwconv = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model, padding=0)
            self.decay_proj = nn.Linear(d_model, d_model)
            nn.init.normal_(self.decay_proj.weight, std=0.02)
            nn.init.zeros_(self.decay_proj.bias)
            self.gamma = nn.Parameter(torch.zeros(d_model))

        def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            B, T, D = x.shape
            base = self.core(x, cond)

            # Strictly causal parallel selective diagonal SSM branch
            conv_out = self.dwconv(F.pad(x.transpose(1, 2), (3, 0)))[..., :T].transpose(1, 2)
            a_t = torch.sigmoid(self.decay_proj(conv_out))  # [B, T, D]
            u_t = conv_out

            # Strictly causal scan: s_t = a_t * s_{t-1} + (1 - a_t) * u_t
            s = torch.zeros(B, D, device=x.device, dtype=x.dtype)
            ssm_out = []
            for t in range(T):
                s = a_t[:, t, :] * s + (1.0 - a_t[:, t, :]) * u_t[:, t, :]
                ssm_out.append(s)
            ssm_out = torch.stack(ssm_out, dim=1)  # [B, T, D]

            fused = base + torch.tanh(self.gamma) * ssm_out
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


    def _compute_sigreg_loss(h: torch.Tensor) -> torch.Tensor:
        h_flat = h.reshape(-1, h.shape[-1]).float()
        N, D = h_flat.shape
        h0 = h_flat - h_flat.mean(dim=0, keepdim=True)
        hn = F.normalize(h0, dim=-1, eps=1e-6)
        cov = (hn.T @ hn) / max(1, N)
        return (cov - (1.0 / D) * torch.eye(D, device=h.device, dtype=torch.float32)).pow(2).sum()

    def _compute_sigreg_iso(h: torch.Tensor) -> float:
        with torch.no_grad():
            h_flat = h.reshape(-1, h.shape[-1]).float()
            N, D = h_flat.shape
            h0 = h_flat - h_flat.mean(dim=0, keepdim=True)
            hn = F.normalize(h0, dim=-1, eps=1e-6)
            cov = (hn.T @ hn) / max(1, N)
            diff = cov - (1.0 / D) * torch.eye(D, device=h.device, dtype=torch.float32)
            return float(1.0 / (1.0 + torch.linalg.norm(diff).item()))

    class WorldEpisodicQRefine(nn.Module):
        def __init__(self, d_model: int):
            super().__init__()
            d_k = max(16, d_model // 4)
            self.norm = nn.LayerNorm(d_model)
            self.q_proj = nn.Linear(d_model, d_k, bias=False)
            self.k_proj = nn.Linear(d_model, d_k, bias=False)
            self.v_proj = nn.Linear(d_model, d_k, bias=False)
            self.write_gate = nn.Linear(d_model, d_k)
            self.assoc_temp = nn.Parameter(torch.full((1,), 4.0))
            self.qrefine = nn.Linear(2 * d_k + 1, d_k)
            nn.init.zeros_(self.qrefine.weight)
            nn.init.zeros_(self.qrefine.bias)
            self.out_proj = nn.Linear(d_k, d_model, bias=False)
            nn.init.zeros_(self.out_proj.weight)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, T, D = x.shape
            h = self.norm(x)
            w_gate = torch.sigmoid(self.write_gate(h) + 4.0)
            q = F.normalize(self.q_proj(h), dim=-1, eps=1e-6)
            k = F.normalize(self.k_proj(h) * w_gate, dim=-1, eps=1e-6)
            v = self.v_proj(h) * w_gate

            # strictly causal tril bool mask over T
            mask = torch.tril(torch.ones(T, T, device=x.device), diagonal=0).bool()

            # Pass 1
            temp = self.assoc_temp.to(h.dtype)
            attn1 = (q @ k.transpose(1, 2)) * temp
            attn1 = attn1.masked_fill(~mask.unsqueeze(0), float("-inf"))
            attn1 = F.softmax(attn1.float(), dim=-1).to(h.dtype)
            r1 = attn1 @ v
            conf1 = attn1.max(dim=-1).values.unsqueeze(-1)

            # Pass 2
            q2 = F.normalize(q + self.qrefine(torch.cat([q, r1.detach(), conf1.detach()], dim=-1)), dim=-1, eps=1e-6)
            attn2 = (q2 @ k.transpose(1, 2)) * temp
            attn2 = attn2.masked_fill(~mask.unsqueeze(0), float("-inf"))
            attn2 = F.softmax(attn2.float(), dim=-1).to(h.dtype)
            r2 = attn2 @ v

            return x + self.out_proj(r2.to(x.dtype))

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
            self._uses_moe = False
            self._act = spec.activation
            self.resid_damp = spec.resid_damp
            for _ in range(n_layers):
                if spec.dynamics_backbone == "dit_causal":
                    self.layers.append(DiTCausalBlock(d_model, d_ff, activation=spec.activation))
                elif spec.dynamics_backbone == "unet_conv":
                    self.layers.append(UNetConv(d_model, d_ff, activation=spec.activation))
                elif spec.dynamics_backbone == "gdn_3to1_dit":
                    self.layers.append(GDN3to1DiT(d_model, d_ff, use_factor_moe=spec.use_factor_moe, activation=spec.activation))
                elif spec.dynamics_backbone == "gru_rssm":
                    self.layers.append(GRURSSM(d_model, d_ff, activation=spec.activation))
                    self._uses_gru_rssm = True
                elif spec.dynamics_backbone == "rssm_gdn_hybrid":
                    self.layers.append(RSSM_GDN_Hybrid(d_model, d_ff, use_factor_moe=spec.use_factor_moe, activation=spec.activation))
                    self._uses_gru_rssm = True  # RSSM state is carried internally by each layer
                elif spec.dynamics_backbone == "gru_rssm_moe":
                    self.layers.append(GRURSSMMoE(d_model, d_ff, use_factor_moe=spec.use_factor_moe, activation=spec.activation))
                    self._uses_gru_rssm = True
                elif spec.dynamics_backbone == "gru_gdn_mla_engram":
                    self.layers.append(GRU_GDN_MLA_Engam(d_model, d_ff, use_factor_moe=spec.use_factor_moe, activation=spec.activation))
                    self._uses_gru_rssm = True
                elif spec.dynamics_backbone == "adaln_coconut_gdn_mla":
                    self.layers.append(AdaLNCoconutGDNMLA(d_model, d_ff, use_factor_moe=spec.use_factor_moe, activation=spec.activation))
                    self._uses_gru_rssm = True
                elif spec.dynamics_backbone == "surprise_gdn_mla":
                    self.layers.append(SurpriseGDNMLA(d_model, d_ff, use_factor_moe=spec.use_factor_moe, activation=spec.activation))
                    self._uses_gru_rssm = True
                elif spec.dynamics_backbone == "multitimescale_hier_gdn_mla":
                    self.layers.append(MultiTimescaleHierGDNMLA(d_model, d_ff, use_factor_moe=spec.use_factor_moe, activation=spec.activation))
                    self._uses_gru_rssm = True
                elif spec.dynamics_backbone == "surprise_coconut_gdn_mla":
                    self.layers.append(SurpriseCoconutGDNMLA(d_model, d_ff, use_factor_moe=spec.use_factor_moe, activation=spec.activation))
                    self._uses_gru_rssm = True
                elif spec.dynamics_backbone == "falcon_parallel_gru_mla":
                    self.layers.append(FalconParallelGRUMLABlock(d_model, d_ff, use_factor_moe=spec.use_factor_moe, activation=spec.activation))
                    self._uses_gru_rssm = True
                elif spec.dynamics_backbone == "hier_surprise_shallow_gelu_mla":
                    self.layers.append(HierSurpriseShallowGELUMLA(d_model, d_ff, use_factor_moe=spec.use_factor_moe, activation=spec.activation))
                    self._uses_gru_rssm = True
                elif spec.dynamics_backbone == "persistent_multitimescale_mla":
                    self.layers.append(PersistentMultiTimescaleWorldBlock(d_model, d_ff, use_factor_moe=spec.use_factor_moe, activation=spec.activation))
                    self._uses_gru_rssm = True
                elif spec.dynamics_backbone == "jepa_patch_world_mla":
                    self.layers.append(JEPAPatchLatentWorldBlock(d_model, d_ff, use_factor_moe=spec.use_factor_moe, activation=spec.activation))
                    self._uses_gru_rssm = True
                elif spec.dynamics_backbone == "distributional_flow_mla":
                    self.layers.append(DistributionalFlowWorldBlock(d_model, d_ff, use_factor_moe=spec.use_factor_moe, activation=spec.activation))
                    self._uses_gru_rssm = True

            # Conditioning block (actively wired into forward & predict_next!)
            if spec.conditioning == "adaln":
                self.cond_block: nn.Module = AdaLNBlock(d_model, d_ff, activation=spec.activation)
            elif spec.conditioning == "film":
                self.cond_block = FiLMBlock(d_model, d_ff, activation=spec.activation)
            elif spec.conditioning == "cross_attn":
                self.cond_block = CrossAttnBlock(d_model, d_ff, activation=spec.activation)
            else:
                self.cond_block = FiLMBlock(d_model, d_ff, activation=spec.activation)

            # Output head
            self.out_head = nn.Linear(d_model, obs_dim)

            # Symbolic head: predicts 8-class discrete symbolic invariant (omniworld regime)
            # 2-layer residual MLP when use_factor_moe=True (dual-tower readout), linear otherwise
            if spec.use_factor_moe:
                self.sym_head: nn.Module = nn.Sequential(
                    nn.Linear(d_model, d_model), nn.LayerNorm(d_model), nn.GELU(),
                    nn.Linear(d_model, d_model), nn.LayerNorm(d_model), nn.GELU(),
                    nn.Linear(d_model, 8),
                )
            else:
                self.sym_head = nn.Linear(d_model, 8)
            # SenseWorld 8-band perceptual (acoustic/visual) decoder head (bypassable via sense_active=False)
            if spec.use_factor_moe or spec.name == "cere_omniworld_moe":
                self.sense_head = nn.Sequential(
                    nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 8)
                )
            else:
                self.sense_head = nn.Linear(d_model, 8)

            # HC4 residual (optional)
            self.hc4 = HC4Residual(d_model) if spec.residual_type == "hc4" else None

            # Backbone-specific behavior flags
            self._uses_gru_rssm = getattr(self, "_uses_gru_rssm", False)
            self._uses_gru_rssm = getattr(self, "_uses_gru_rssm", False)
            self._uses_moe = (
                spec.use_factor_moe
                and spec.dynamics_backbone in ("gdn_3to1_dit", "rssm_gdn_hybrid", "gru_rssm_moe", "gru_gdn_mla_engram",
                                               "adaln_coconut_gdn_mla", "surprise_gdn_mla",
                                               "multitimescale_hier_gdn_mla", "surprise_coconut_gdn_mla", "falcon_parallel_gru_mla",
                                               "hier_surprise_shallow_gelu_mla", "persistent_multitimescale_mla",
                                               "jepa_patch_world_mla", "distributional_flow_mla")
            )

            # Noise schedule embedding for diffusion / flow / EDM objectives
            self.t_emb_mlp = nn.Sequential(
                nn.Linear(1, d_model), nn.SiLU(), nn.Linear(d_model, d_model)
            )

            self.use_ortho_rot = (spec.ortho_rot == "householder2")
            if self.use_ortho_rot:
                self.prh_house_v1 = nn.Parameter(torch.randn(d_model))
                self.prh_house_v2 = nn.Parameter(torch.randn(d_model))
                self.prh_rot_scale = nn.Parameter(torch.zeros(1))

            self.use_episodic_qrefine = bool(spec.episodic_qrefine)
            if self.use_episodic_qrefine:
                self.episodic_qrefine_mod = WorldEpisodicQRefine(d_model)

            self._last_hidden: torch.Tensor | None = None

        def forward(self, obs: torch.Tensor, actions: torch.Tensor,
                    t: torch.Tensor | None = None,
                    sense_active: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
            """Forward pass. obs: [B, T, obs_dim], actions: [B, T].
            Returns (out_obs [B,T,obs_dim], sym_logits [B,T,8], sense_pred [B,T,8]|None).
            Setting `sense_active=False` activates the Identity Zero-Expert bypass (0 SenseWorld FLOPs)."""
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
                    # recurrent backbones carry their own GRU/RSSM memory internally.
                    h = layer(h, cond)

                # ArchEvolve damped residual: scale the residual update
                if self.resid_damp != 1.0:
                    h = h_prev + self.resid_damp * (h - h_prev)

                # HC4 residual stream mixing
                if self.hc4 is not None and i > 0:
                    h = self.hc4([h, h_prev, cond, t_emb])

            if self.use_episodic_qrefine:
                h = self.episodic_qrefine_mod(h)
            if self.use_ortho_rot:
                v1 = F.normalize(self.prh_house_v1, dim=-1, eps=1e-6).to(h.dtype)
                v2 = F.normalize(self.prh_house_v2, dim=-1, eps=1e-6).to(h.dtype)
                hr = h - 2.0 * (h * v1).sum(dim=-1, keepdim=True) * v1
                hr = hr - 2.0 * (hr * v2).sum(dim=-1, keepdim=True) * v2
                h = h + self.prh_rot_scale.to(h.dtype) * (hr - h)

            self._last_hidden = h

            sym_logits = self.sym_head(h)
            sense_pred = self.sense_head(h) if sense_active else None
            return self.out_head(h), sym_logits, sense_pred

        def reset_states(self) -> None:
            """Reset persistent per-episode state buffers across all dynamics layers."""
            self._last_hidden = None
            for layer in self.layers:
                if hasattr(layer, "reset_persistent_state"):
                    layer.reset_persistent_state()

        def pop_aux_loss(self) -> torch.Tensor | None:
            """Collect and clear differentiable auxiliary losses (JEPA / distributional NLL) to avoid graph retention."""
            total: torch.Tensor | None = None
            for layer in self.layers:
                for attr in ("jepa_aux_loss", "dist_aux_loss"):
                    val = getattr(layer, attr, None)
                    if isinstance(val, torch.Tensor):
                        total = val if total is None else (total + val)
                    if hasattr(layer, attr):
                        setattr(layer, attr, None)
            return total

        def predict_next(self, obs: torch.Tensor, action: torch.Tensor,
                         sense_active: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
            """Single-step closed-loop prediction. Returns (next_obs [B,1,obs_dim], sym_logits [B,1,8], sense_pred [B,1,8]|None)."""
            last_obs = obs[:, -1:, :]  # [B, 1, obs_dim]
            act = action.reshape(-1, 1)  # [B, 1]
            t_zero = torch.zeros(last_obs.shape[0], device=obs.device, dtype=torch.float32)
            raw, sym_logits, sense_pred = self.forward(last_obs, act, t=t_zero, sense_active=sense_active)
            if self.spec.objective == "flow_matching":
                nxt = last_obs + raw
            else:
                nxt = raw
            if self.spec.dynamics_backbone in ("rssm_gdn_hybrid", "gru_gdn_mla_engram",
                                               "adaln_coconut_gdn_mla", "surprise_gdn_mla",
                                               "multitimescale_hier_gdn_mla", "surprise_coconut_gdn_mla", "falcon_parallel_gru_mla",
                                               "hier_surprise_shallow_gelu_mla", "persistent_multitimescale_mla",
                                               "jepa_patch_world_mla", "distributional_flow_mla"):
                delta = nxt - last_obs
                delta = 2.0 * torch.tanh(delta / 2.0)
                nxt = last_obs + delta
            return nxt, sym_logits, sense_pred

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
                     sym_targets: torch.Tensor | None = None,
                     sense_targets: torch.Tensor | None = None,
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

        use_sense = sense_targets is not None
        pred = None
        if spec.objective == "diffusion_forcing":
            # Per-frame independent noise levels t_{b,tau} ~ U(0, 0.35), clean x0 next-state prediction
            t_frame = torch.rand(batch_size, x_in.shape[1], device=device) * 0.35
            x_noisy = (1.0 - t_frame.unsqueeze(-1)) * x_in_aug + t_frame.unsqueeze(-1) * torch.randn_like(x_in_aug)
            pred, _sym_logits, _sense_pred = model(x_noisy, a_in, t=t_frame, sense_active=use_sense)
            pred_next = pred
            loss = loss_fn(pred, x_next)
        elif spec.objective == "flow_matching":
            # Rectified Flow velocity matching: predict v = x_next - x_in
            t_flow = torch.rand(batch_size, device=device)
            vel_target = x_next - x_in
            _pred_vel, _sym_logits, _sense_pred = model(x_in_aug, a_in, t=t_flow, sense_active=use_sense)
            pred = _pred_vel
            pred_next = x_in + pred
            loss = loss_fn(pred, vel_target)
        elif spec.objective == "edm_denoise":
            # EDM log-normal sigma noise conditioning + preconditioned loss weighting
            sigma = (torch.randn(batch_size, device=device) * 0.6 - 2.0).exp().clamp(0.01, 0.5)
            x_noisy = x_in_aug + sigma.view(-1, 1, 1) * torch.randn_like(x_in_aug)
            pred_next, _sym_logits, _sense_pred = model(x_noisy, a_in, t=sigma, sense_active=use_sense)
            pred = pred_next
            w = (sigma.pow(2) + 0.25) / (sigma * 0.5).pow(2).clamp(min=1e-4)
            w = (w / w.mean().clamp(min=1e-4)).view(-1, 1, 1)
            loss = (w * (pred - x_next).pow(2)).mean()
        elif spec.objective == "jepa_ema":
            # JEPA latent prediction + variance anti-collapse regularizer (VICReg-style)
            pred_next, _sym_logits, _sense_pred = model(x_in_aug, a_in, sense_active=use_sense)
            pred = pred_next
            pred_std = torch.sqrt(pred.var(dim=0) + 1e-4)
            var_reg = F.relu(0.5 - pred_std).mean()
            loss = loss_fn(pred, x_next.detach()) + 0.05 * var_reg
        elif spec.objective == "kl_elbo":
            # Dreamer-style stochastic dynamics ELBO (reparameterized noise + KL regularizer)
            _pred_mean, _sym_logits, _sense_pred = model(x_in_aug, a_in, sense_active=use_sense)
            pred_next = _pred_mean + 0.02 * torch.randn_like(_pred_mean)
            pred = pred_next
            recon_loss = loss_fn(pred_next, x_next)
            kl = 0.005 * _pred_mean.pow(2).mean()
            loss = recon_loss + kl
        else:
            raise ValueError(f"Unknown objective: {spec.objective}")

        primary_hidden = model._last_hidden

        # Multi-step unrolled rollout training (feeds own predicted state back in!)
        if spec.rollout_train_steps >= 2 and x_in.shape[1] >= 2:
            step1_state = pred_next[:, :-1, :]
            a_step2 = batch_acts[:, 1:-1]
            target_step2 = batch_obs[:, 2:, :]
            if spec.objective == "flow_matching":
                _vel, _, _ = model(step1_state, a_step2, t=torch.zeros(batch_size, device=device), sense_active=False)
                pred_step2 = step1_state + _vel
            else:
                pred_step2, _, _ = model(step1_state, a_step2, sense_active=False)
            loss = loss + 0.5 * loss_fn(pred_step2, target_step2)

        # Action-controllability (CtrlDelta) auxiliary penalty: strictly non-negative
        # bounded penalty (1 - tanh(ctrl_delta)) in [0, 1] that penalizes action-collapsed
        # dynamics (where pred_next ~= pred_alt) using matched next-state predictions.
        if spec.ctrl_loss_weight > 0.0:
            alt_actions = (a_in + 1) % N_ACTIONS
            if spec.objective == "flow_matching":
                _pred_alt_vel, _, _ = model(x_in_aug, alt_actions, t=t_flow, sense_active=False)
                pred_alt = x_in + _pred_alt_vel
            else:
                pred_alt, _, _ = model(x_in_aug, alt_actions, sense_active=False)
            ctrl_delta = (pred_next - pred_alt).abs().mean()
            ctrl_penalty = 1.0 - torch.tanh(ctrl_delta)
            loss = loss + spec.ctrl_loss_weight * ctrl_penalty

        # ── OmniWorld: SymWorld CE + SenseWorld MSE (reusing forward pass, zero extra compute!) ──
        if sym_targets is not None:
            sym_targets_next = sym_targets[idx][:, 1:].to(device)  # [B, T-1]
            sym_loss = F.cross_entropy(_sym_logits.reshape(-1, 8), sym_targets_next.reshape(-1))
            loss = loss + 0.35 * sym_loss
        if sense_targets is not None and _sense_pred is not None:
            sense_targets_next = sense_targets[idx][:, 1:, :].to(device)  # [B, T-1, 8]
            sense_loss = F.mse_loss(_sense_pred, sense_targets_next)
            loss = loss + 0.25 * sense_loss

        aux_v7 = model.pop_aux_loss()
        if aux_v7 is not None:
            loss = loss + 0.05 * aux_v7

        if spec.sigreg_weight > 0.0 and (_step % 4 == 0) and primary_hidden is not None:
            loss = loss + float(spec.sigreg_weight) * _compute_sigreg_loss(primary_hidden)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        model._last_hidden = None
        primary_hidden = None

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - wall_start

    # ── Evaluation ─────────────────────────────────────────────────────────────
    model.eval()

    with torch.no_grad():
        eval_idx = torch.arange(min(64, n))
        eval_obs = obs[eval_idx].to(device)
        eval_acts = acts[eval_idx].to(device)

        model.eval()
        model.reset_states()
        sigreg_iso = 1.0
        if eval_obs.shape[0] > 0 and eval_obs.shape[1] > 1:
            n_probe = min(16, eval_obs.shape[0])
            _model_forward = model(eval_obs[:n_probe, :-1, :], eval_acts[:n_probe, :-1])
            if model._last_hidden is not None:
                sigreg_iso = _compute_sigreg_iso(model._last_hidden)
            model._last_hidden = None
            model.reset_states()

        rollout_mse: dict[int, float] = {}
        rollout_cos_16 = 0.0
        rollout_cos_64 = 0.0
        sym_acc_16: float | None = None
        sym_acc_64: float | None = None
        sense_mse_16: float | None = None
        sense_cos_16: float | None = None
        eval_sense_active = sense_targets is not None
        for horizon in (1, 4, 16, 64):
            model.reset_states()
            n_eval = min(32, eval_obs.shape[0])
            state = eval_obs[:n_eval, :1, :]  # [B_eval, 1, obs_dim] (batched!)
            sym_preds = []  # collect sym_logits [B, 1, 8] per step
            sense_preds = []  # collect sense_pred [B, 1, 8] per step
            for t_step in range(horizon):
                act = eval_acts[:n_eval, t_step]
                state, sym_logits_step, sense_step = model.predict_next(state, act, sense_active=eval_sense_active)
                if sym_targets is not None:
                    sym_preds.append(sym_logits_step)  # [B, 1, 8]
                if sense_targets is not None and sense_step is not None:
                    sense_preds.append(sense_step)  # [B, 1, 8]
            # Compute SymWorld accuracy aligned with next-step target indices [1 .. horizon]
            if sym_targets is not None and len(sym_preds) == horizon and (1 + horizon) <= sym_targets.shape[1]:
                sym_target_slice = sym_targets[eval_idx[:n_eval], 1 : 1 + horizon].to(device)  # [B, horizon]
                sym_pred_stack = torch.cat(sym_preds, dim=1)  # [B, horizon, 8]
                sym_pred_classes = sym_pred_stack.argmax(dim=-1)  # [B, horizon]
                sym_acc_h = float((sym_pred_classes == sym_target_slice).float().mean().item())
                if horizon == 16:
                    sym_acc_16 = sym_acc_h
                elif horizon == 64:
                    sym_acc_64 = sym_acc_h
            # Compute SenseWorld perceptual audio/visual fidelity at H=16
            if sense_targets is not None and horizon == 16 and len(sense_preds) == horizon and (1 + horizon) <= sense_targets.shape[1]:
                sense_target_slice = sense_targets[eval_idx[:n_eval], 1 : 1 + horizon, :].to(device)  # [B, 16, 8]
                sense_pred_stack = torch.cat(sense_preds, dim=1)  # [B, 16, 8]
                sense_mse_16 = float(F.mse_loss(sense_pred_stack, sense_target_slice).item())
                sense_cos_16 = float(F.cosine_similarity(
                    sense_pred_stack.reshape(-1, 8), sense_target_slice.reshape(-1, 8), dim=-1
                ).mean().item())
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
        model.reset_states()
        _pred_correct, _, _ = model.predict_next(s0, act_true, sense_active=False)
        model.reset_states()
        _pred_wrong, _, _ = model.predict_next(s0, act_wrong, sense_active=False)
        mse_correct = float(F.mse_loss(_pred_correct, target_next).item())
        mse_wrong = float(F.mse_loss(_pred_wrong, target_next).item())
        action_controllability_delta = mse_wrong - mse_correct

        # Latent collapse std (batched B=8 verifies multi-batch predict_next too!)
        model.reset_states()
        sample_out, _, _ = model.predict_next(eval_obs[:min(8, eval_obs.shape[0]), :1, :], eval_acts[:min(8, eval_obs.shape[0]), 0], sense_active=eval_sense_active)
        latent_collapse_std = float(sample_out.std().item())

        # Interactive FPS (1-step closed-loop latency on B=1)
        model.reset_states()
        s_fps = eval_obs[:1, :1, :]
        a_fps = eval_acts[:1, 0]
        for _ in range(4):
            s_fps, _, _ = model.predict_next(s_fps, a_fps, sense_active=eval_sense_active)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        n_fps_steps = 50
        fps_start = time.perf_counter()
        model.reset_states()
        s_fps = eval_obs[:1, :1, :]
        for t_step in range(n_fps_steps):
            a_fps = eval_acts[:1, t_step % eval_acts.shape[1]]
            s_fps, _, _ = model.predict_next(s_fps, a_fps, sense_active=eval_sense_active)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        fps_elapsed = time.perf_counter() - fps_start
        interactive_fps = float(n_fps_steps) / max(fps_elapsed, 1e-6)

        if device.startswith("cuda"):
            peak_vram_mib = torch.cuda.max_memory_allocated(0) / (1024 * 1024)
        else:
            peak_vram_mib = 0.0

    _finite_vals = [
        rollout_mse.get(1, float("nan")),
        rollout_mse.get(4, float("nan")),
        rollout_mse.get(16, float("nan")),
        rollout_mse.get(64, float("nan")),
        rollout_cos_16,
        rollout_cos_64,
        action_controllability_delta,
        latent_collapse_std,
    ]
    if sym_acc_16 is not None:
        _finite_vals.append(sym_acc_16)
    if sym_acc_64 is not None:
        _finite_vals.append(sym_acc_64)
    if sense_mse_16 is not None:
        _finite_vals.append(sense_mse_16)
    if sense_cos_16 is not None:
        _finite_vals.append(sense_cos_16)
    all_finite = all(math.isfinite(v) for v in _finite_vals)

    omni_extras: dict[str, Any] = {}
    if sym_targets is not None:
        omni_extras["sym_acc_16"] = sym_acc_16
        omni_extras["sym_acc_64"] = sym_acc_64
    if sense_targets is not None:
        omni_extras["sense_audio_mse_16"] = sense_mse_16
        omni_extras["sense_audio_cos_16"] = sense_cos_16
    if sym_acc_16 is not None and sense_mse_16 is not None:
        dyn_s = 1.0 / (1.0 + max(0.0, rollout_mse.get(16, 10.0)))
        dyn64_s = 1.0 / (1.0 + max(0.0, rollout_mse.get(64, 10.0)))
        sense_s = 1.0 / (1.0 + max(0.0, sense_mse_16))
        omni_extras["omni_score"] = round(0.35 * dyn_s + 0.25 * dyn64_s + 0.20 * sym_acc_16 + 0.20 * sense_s, 4)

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
        "sigreg_iso": round(sigreg_iso, 4),
        **omni_extras,
    }


# ── TrainBench mode ───────────────────────────────────────────────────────────
def run_train_bench(preset_name: str, profile: dict, device: str, seed: int,
                    regime: str = "deterministic",
                    sym_targets: "torch.Tensor | None" = None,
                    sense_targets: "torch.Tensor | None" = None) -> list[dict]:
    """Compare training algorithms on the same backbone."""
    base_spec = WORLD_PRESETS.get(preset_name, WORLD_PRESETS["oasis_dit_df"])
    objectives = ["diffusion_forcing", "flow_matching", "edm_denoise", "jepa_ema", "kl_elbo"]

    obs, acts, sym_tb, sense_tb = generate_dataset(seed=seed, regime=regime)
    if sym_targets is not None:
        sym_tb = sym_targets
    if sense_targets is not None:
        sense_tb = sense_targets
    results = []
    for obj in objectives:
        spec = dataclasses.replace(base_spec, name=f"{base_spec.name}_{obj}", objective=obj)
        r = train_world_model(spec, profile, device, obs, acts, sym_targets=sym_tb, sense_targets=sense_tb, seed=seed)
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
            r = train_world_model(spec, profile, device, obs, acts, sym_targets=sym_tb, sense_targets=sense_tb, seed=seed)
            results.append(r)

    # Rank by rollout_mse_16
    results.sort(key=lambda x: x["rollout_mse_16"])
    return results


# ── Ablation ──────────────────────────────────────────────────────────────────
def run_ablation(preset_name: str, profile: dict, device: str, seed: int,
                 regime: str = "deterministic",
                 sym_targets: "torch.Tensor | None" = None,
                 sense_targets: "torch.Tensor | None" = None) -> list[dict]:
    """1-factor ablation: toggle each field off individually."""
    base = WORLD_PRESETS[preset_name]
    obs, acts, sym_abl, sense_abl = generate_dataset(seed=seed, regime=regime)
    if sym_targets is not None:
        sym_abl = sym_targets
    if sense_targets is not None:
        sense_abl = sense_targets
    results = []

    # Baseline
    r = train_world_model(base, profile, device, obs, acts, sym_targets=sym_abl, sense_targets=sense_abl, seed=seed)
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
    if base.ortho_rot != "none":
        toggles["ortho_rot"] = "none"
    if base.sigreg_weight > 0.0:
        toggles["sigreg_weight"] = 0.0
    if base.episodic_qrefine:
        toggles["episodic_qrefine"] = False
    if base.ctrl_loss_weight > 0.0:
        toggles["ctrl_loss_weight"] = 0.0
    for field, ablated_val in toggles.items():
        current = getattr(base, field)
        if current != ablated_val:
            spec = dataclasses.replace(base, name=f"{base.name}_ablate_{field}", **{field: ablated_val})
            r = train_world_model(spec, profile, device, obs, acts, sym_targets=sym_abl, sense_targets=sense_abl, seed=seed)
            results.append(r)

    # Ablate objective alternatives
    alt_objectives = ["diffusion_forcing", "flow_matching", "edm_denoise", "jepa_ema", "kl_elbo"]
    for alt in alt_objectives:
        if alt != base.objective:
            spec = dataclasses.replace(base, name=f"{base.name}_obj_{alt}", objective=alt)
            r = train_world_model(spec, profile, device, obs, acts, sym_targets=sym_abl, sense_targets=sense_abl, seed=seed)
            results.append(r)

    results.sort(key=lambda x: x["rollout_mse_16"])
    return results


# ── Evolutionary search ───────────────────────────────────────────────────────
def run_evolve(profile: dict, device: str, seed: int, budget: int = 6,
               regime: str = "deterministic",
               sym_targets: "torch.Tensor | None" = None,
               sense_targets: "torch.Tensor | None" = None) -> list[dict]:
    """Evolutionary search over toggle space.

    Fix (Track C): rng is created once outside all loops so every survivor gets
    a unique mutation.  seen_sigs is global across generations so evolved candidates
    are strictly novel (never re-evaluating already-evaluated signatures).
    """
    obs, acts, sym_evo, sense_evo = generate_dataset(seed=seed, regime=regime)
    if sym_targets is not None:
        sym_evo = sym_targets
    if sense_targets is not None:
        sense_evo = sense_targets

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
        "dynamics_backbone": ["dit_causal",   "unet_conv",  "gdn_3to1_dit", "gru_rssm", "rssm_gdn_hybrid",
                               "gru_rssm_moe", "gru_gdn_mla_engram", "adaln_coconut_gdn_mla", "surprise_gdn_mla",
                               "multitimescale_hier_gdn_mla", "surprise_coconut_gdn_mla", "falcon_parallel_gru_mla",
                               "hier_surprise_shallow_gelu_mla", "persistent_multitimescale_mla",
                               "jepa_patch_world_mla", "distributional_flow_mla"],
        "conditioning":      ["adaln",        "film",       "cross_attn"],
        "objective":         ["diffusion_forcing", "flow_matching", "edm_denoise", "jepa_ema", "kl_elbo"],
        "residual_type":     ["standard",     "hc4"],
        "use_factor_moe":    [True, False],
        "ortho_rot": ["none", "householder2"],
        "sigreg_weight": [0.0, 0.005, 0.02],
        "episodic_qrefine": [False, True],
        "ctrl_loss_weight": [0.0, 0.10],
    }

    for gen in range(budget):
        gen_results = []
        gen_specs = []
        for spec in population:
            r = train_world_model(spec, profile, device, obs, acts, sym_targets=sym_evo, sense_targets=sense_evo, seed=seed + gen)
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
    is_omniworld = regime_label == "omniworld"
    if is_omniworld:
        lines[-2] = "| Rank | Name | Category | Params | MSE@1 | MSE@4 | MSE@16 | MSE@64 | Cos@16 | Cos@64 | CtrlΔ | Sym@16 | Sym@64 | SenseMSE@16 | SenseCos@16 | OmniScore | FPS | Wall s |"
        lines[-1] = "|------|------|----------|--------|-------|-------|--------|--------|--------|--------|-------|--------|--------|-------------|-------------|-----------|-----|--------|"
    for i, r in enumerate(rows, 1):
        if is_omniworld:
            lines.append(
                f"| {i} | {r['name']} | {r['category']} | {r['total_params']:,} "
                f"| {r['rollout_mse_1']:.4f} | {r['rollout_mse_4']:.4f} | {r['rollout_mse_16']:.4f} "
                f"| {r['rollout_mse_64']:.4f} "
                f"| {r['rollout_cos_16']:.4f} | {r.get('rollout_cos_64', 0.0):.4f} "
                f"| {r['action_controllability_delta']:.4f} "
                f"| {r.get('sym_acc_16', 0.0):.4f} | {r.get('sym_acc_64', 0.0):.4f} "
                f"| {r.get('sense_audio_mse_16', 0.0):.4f} | {r.get('sense_audio_cos_16', 0.0):.4f} "
                f"| {r.get('omni_score', 0.0):.4f} "
                f"| {r['interactive_fps']:.1f} | {r['wall_s']:.2f} |"
            )
        else:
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

    obs, acts, sym_targets, sense_targets = generate_dataset(seed=args.seed, regime=regime)
    all_sections: list[dict] = []

    if run_archs_section:
        arch_results = []
        for name in arch_names:
            if name not in WORLD_PRESETS:
                print(f"WARNING: unknown preset {name!r}, skipping", flush=True)
                continue
            spec = WORLD_PRESETS[name]
            r = train_world_model(spec, profile, device, obs, acts, sym_targets=sym_targets, sense_targets=sense_targets, seed=args.seed)
            arch_results.append(r)
        arch_results.sort(key=lambda x: x["rollout_mse_16"])
        for r in arch_results:
            r["section"] = "archs"
            r["regime"] = regime
        all_sections.extend(arch_results)
        print(f"[{regime}] archs: {len(arch_results)} architectures benchmarked", flush=True)

    if args.ablate:
        abl_results = run_ablation(args.ablate, profile, device, args.seed, regime=regime, sym_targets=sym_targets, sense_targets=sense_targets)
        for r in abl_results:
            r["section"] = "ablate"
            r["regime"] = regime
        all_sections.extend(abl_results)
        print(f"[{regime}] ablate: {len(abl_results)} variants for {args.ablate!r}", flush=True)

    if args.evolve:
        evo_results = run_evolve(profile, device, args.seed, args.evolve_budget, regime=regime, sym_targets=sym_targets, sense_targets=sense_targets)
        for r in evo_results:
            r["section"] = "evolve"
            r["regime"] = regime
        all_sections.extend(evo_results)
        print(f"[{regime}] evolve: {len(evo_results)} evolved candidates", flush=True)

    if args.train_bench:
        tb_results = run_train_bench("oasis_dit_df", profile, device, args.seed, regime=regime, sym_targets=sym_targets, sense_targets=sense_targets)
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
    parser.add_argument("--regime", choices=["deterministic", "stochastic", "omniworld", "both"],
                        default="deterministic",
                        help="Dataset regime: deterministic physics, stochastic (gusts+slip+occlusion), omniworld (stochastic+symbolic), or both")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_TELEMETRY_DIR))
    parser.add_argument("--write", action="store_true", help="Write leaderboard files")
    parser.add_argument("--json", action="store_true", help="JSON output")
    args = parser.parse_args()

    if args.self_test:
        return _run_self_test(device=args.device)

    assert_gpu0_only(args.device)
    profile = PROFILES[args.profile]
    out_dir = Path(args.out_dir)

    regimes = ["deterministic", "stochastic", "omniworld"] if args.regime == "both" else [args.regime]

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
def _run_self_test(device: str = "cpu") -> int:
    """Hermetic self-test: safety + correctness (Track C extended)."""
    assert_gpu0_only(device)
    if device.startswith("cuda") and not (_TORCH and torch.cuda.is_available()):
        device = "cpu"
    print(f"=== WorldModelBench self-test (device={device}) ===", flush=True)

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

    # 3) All 11 presets on CPU smoke (deterministic regime)
    if not _TORCH:
        print("  [SKIP] torch not available, skipping model tests", flush=True)
        return 0

    profile = PROFILES["smoke"]

    # 3a) Deterministic regime dataset: instantiate + forward-check all presets, full rollout smoke on representative families
    obs_det, acts_det, _sym_det, _sense_det = generate_dataset(seed=7, regime="deterministic")
    assert obs_det.shape[-1] == 16, f"Expected obs_dim=16, got {obs_det.shape[-1]}"
    assert obs_det.shape[1] == 68, f"Expected seq_len=68, got {obs_det.shape[1]}"

    rep_subset = [
        n for n in (
            "oasis_dit_df",
            "diamond_unet_edm",
            "dreamer_rssm",
            "axon_world_synth",
            "cere_omniworld_v8_prh_sigreg_qrefine",
            "prh_householder_world_mish_damp",
        )
        if n in WORLD_PRESETS
    ]
    for arch_name in WORLD_PRESET_NAMES:
        spec = WORLD_PRESETS[arch_name]
        if arch_name in rep_subset:
            r = train_world_model(spec, profile, device, obs_det, acts_det, seed=7)
            assert math.isfinite(r["rollout_mse_1"]), f"{arch_name}: non-finite rollout_mse_1"
            assert math.isfinite(r["rollout_mse_4"]), f"{arch_name}: non-finite rollout_mse_4"
            assert math.isfinite(r["rollout_mse_16"]), f"{arch_name}: non-finite rollout_mse_16"
            assert math.isfinite(r["rollout_mse_64"]), f"{arch_name}: non-finite rollout_mse_64"
            assert math.isfinite(r["action_controllability_delta"]), f"{arch_name}: non-finite ctrl_delta"
            assert r["wrong_acc"] == 0.0, f"{arch_name}: wrong_acc != 0"
            assert r["latent_collapse_std"] > 0.0, f"{arch_name}: latent collapse (std == 0)"
            print(f"  [PASS] {arch_name} [det]: mse16={r['rollout_mse_16']:.4f} mse64={r['rollout_mse_64']:.4f} std={r['latent_collapse_std']:.4f}", flush=True)
        else:
            m_chk = WorldModel(spec, profile["d_model"], profile["n_layers"], profile["d_ff"]).to(device)
            with torch.no_grad():
                m_chk.reset_states()
                o_chk, _, _ = m_chk(obs_det[:2, :4, :].to(device), acts_det[:2, :4].to(device))
            assert torch.isfinite(o_chk).all(), f"{arch_name}: non-finite forward"
    print(f"  [PASS] deterministic regime: all {len(WORLD_PRESET_NAMES)} presets forward-checked + {len(rep_subset)} full rollouts", flush=True)

    # 3b) Stochastic regime: generate_dataset + representative smoke run across all families
    obs_sto, acts_sto, _sym_sto, _sense_sto = generate_dataset(seed=7, regime="stochastic")
    assert obs_sto.shape[1] == 68, f"Stochastic seq_len != 68"
    assert not torch.allclose(obs_det, obs_sto), "Stochastic dataset identical to deterministic"

    sto_subset = [
        n for n in (
            "oasis_dit_df",
            "diamond_unet_edm",
            "dreamer_rssm",
            "axon_world_synth",
            "cere_omniworld_v8_prh_sigreg_qrefine",
            "prh_householder_world_mish_damp",
        )
        if n in WORLD_PRESETS
    ]
    for arch_name in sto_subset:
        spec = WORLD_PRESETS[arch_name]
        r = train_world_model(spec, profile, device, obs_sto, acts_sto, seed=7)
        for h in (1, 4, 16, 64):
            mse_h = r[f"rollout_mse_{h}"]
            assert math.isfinite(mse_h), f"{arch_name} stochastic: non-finite rollout_mse_{h}"
        assert r["wrong_acc"] == 0.0, f"{arch_name} stochastic: wrong_acc != 0"
        assert r["latent_collapse_std"] > 0.0, f"{arch_name} stochastic: latent collapse (std == 0)"
        print(f"  [PASS] {arch_name} [sto]: mse1={r['rollout_mse_1']:.4f} mse64={r['rollout_mse_64']:.4f} std={r['latent_collapse_std']:.4f}", flush=True)
    print(f"  [PASS] stochastic regime: {len(sto_subset)} representative presets finite H=1,4,16,64 + non-collapsed std", flush=True)

    # 3c) Active state_space parameter differences (pixel_grid vs rssm_stochastic vs latent_patch)
    spec_pg  = WORLD_PRESETS["diamond_unet_edm"]   # pixel_grid
    spec_rb  = dataclasses.replace(spec_pg, name="test_rb", state_space="rssm_stochastic")
    spec_lp  = dataclasses.replace(spec_pg, name="test_lp", state_space="latent_patch")

    sp = PROFILES["smoke"]
    model_pg  = WorldModel(spec_pg,  sp["d_model"], sp["n_layers"], sp["d_ff"])
    model_rb  = WorldModel(spec_rb,  sp["d_model"], sp["n_layers"], sp["d_ff"])
    model_lp  = WorldModel(spec_lp,  sp["d_model"], sp["n_layers"], sp["d_ff"])

    assert isinstance(model_pg.state_encoder, ConvSpatialEncoder), \
        f"pixel_grid state_space did not instantiate ConvSpatialEncoder, got {type(model_pg.state_encoder)}"
    assert isinstance(model_rb.state_encoder, nn.Identity), \
        f"rssm_stochastic pre-encoder is not Identity"
    assert hasattr(model_rb, "_rssm_bottleneck") and model_rb._uses_rssm_bottleneck, \
        "rssm_stochastic: _rssm_bottleneck not created"
    assert isinstance(model_lp.state_encoder, MLPPatchEncoder), \
        f"latent_patch state_space did not instantiate MLPPatchEncoder, got {type(model_lp.state_encoder)}"

    params_pg  = sum(p.numel() for p in model_pg.parameters())
    params_rb  = sum(p.numel() for p in model_rb.parameters())
    params_lp  = sum(p.numel() for p in model_lp.parameters())
    assert params_pg != params_rb, "pixel_grid and rssm_stochastic have identical param counts"
    assert params_rb != params_lp, "rssm_stochastic and latent_patch have identical param counts"
    print(f"  [PASS] state_space branching: pg={params_pg}, rb={params_rb}, lp={params_lp}", flush=True)

    # 3d) New toggles: use_factor_moe default False (legacy presets bit-identical),
    #     rssm_gdn_hybrid/gru_rssm_moe/gru_gdn_mla_engram backbones, and H=64 bound.
    assert WORLD_PRESETS["oasis_dit_df"].use_factor_moe is False, "legacy preset has use_factor_moe=True"
    assert WORLD_PRESETS["axon_world_synth"].use_factor_moe is False, "axon_world_synth has use_factor_moe=True"
    assert WORLD_PRESETS["world_modality_moe"].use_factor_moe is True
    assert WORLD_PRESETS["axon_world_rssm_flow_moe"].use_factor_moe is True
    assert WORLD_PRESETS["axon_world_rssm_flow_moe"].dynamics_backbone == "rssm_gdn_hybrid"
    assert WORLD_PRESETS["cere_omniworld_v3_hybrid_moe"].dynamics_backbone == "rssm_gdn_hybrid"
    assert WORLD_PRESETS["cere_omniworld_v3_gru_moe_engram"].dynamics_backbone == "gru_rssm_moe"
    assert WORLD_PRESETS["cere_omniworld_v3_gdn_mla_engram"].dynamics_backbone == "gru_gdn_mla_engram"
    assert WORLD_PRESETS["cere_omniworld_v3_hybrid_moe"].ctrl_loss_weight == 0.10
    assert WORLD_PRESETS["cere_omniworld_v3_gru_moe_engram"].ctrl_loss_weight == 0.10
    assert WORLD_PRESETS["cere_omniworld_v3_gdn_mla_engram"].ctrl_loss_weight == 0.10

    spec_moe = dataclasses.replace(WORLD_PRESETS["axon_world_synth"], name="t_moe", use_factor_moe=True)
    spec_hyb = WORLD_PRESETS["axon_world_rssm_flow_moe"]
    spec_gru = WORLD_PRESETS["cere_omniworld_v3_gru_moe_engram"]
    spec_eng = WORLD_PRESETS["cere_omniworld_v3_gdn_mla_engram"]
    m_moe = WorldModel(spec_moe, sp["d_model"], sp["n_layers"], sp["d_ff"])
    m_hyb = WorldModel(spec_hyb, sp["d_model"], sp["n_layers"], sp["d_ff"])
    m_gru = WorldModel(spec_gru, sp["d_model"], sp["n_layers"], sp["d_ff"])
    m_eng = WorldModel(spec_eng, sp["d_model"], sp["n_layers"], sp["d_ff"])
    assert isinstance(m_moe.layers[0].ff, FactorizedWorldMoE), "use_factor_moe=True did not install FactorizedWorldMoE"
    assert isinstance(m_hyb.layers[0], RSSM_GDN_Hybrid), "rssm_gdn_hybrid did not instantiate RSSM_GDN_Hybrid"
    assert isinstance(m_hyb.layers[0].gdn.ff, FactorizedWorldMoE), "hybrid backbone missing FactorizedWorldMoE"
    assert isinstance(m_gru.layers[0], GRURSSMMoE), "gru_rssm_moe did not instantiate GRURSSMMoE"
    assert isinstance(m_gru.layers[0].ff, FactorizedWorldMoE), "gru_rssm_moe missing FactorizedWorldMoE"
    assert isinstance(m_eng.layers[0], GRU_GDN_MLA_Engam), "gru_gdn_mla_engram did not instantiate GRU_GDN_MLA_Engam"
    assert isinstance(m_eng.layers[0].mla_engram, RSSM_GDN_MLA_Engam), "gru_gdn_mla_engram missing inner MLA engram"

    assert not isinstance(
        WorldModel(WORLD_PRESETS["axon_world_synth"], sp["d_model"], sp["n_layers"], sp["d_ff"]).layers[0].ff,
        FactorizedWorldMoE), \
        "legacy gdn_3to1_dit preset unexpectedly has FactorizedWorldMoE"

    # H=64 bound check: hybrid + gru_moe + gdn_mla rollouts on the stochastic world stay finite and bounded
    m_hyb.eval()
    m_gru.eval()
    m_eng.eval()
    for model, label in ((m_hyb, "rssm_gdn_hybrid"), (m_gru, "gru_rssm_moe"), (m_eng, "gru_gdn_mla_engram")):
        with torch.no_grad():
            st = obs_sto[:8, :1, :]
            for t_step in range(64):
                st, _, _ = model.predict_next(st, acts_sto[:8, t_step % acts_sto.shape[1]], sense_active=False)
            assert torch.isfinite(st).all(), f"{label} H=64 stochastic rollout diverged (non-finite)"
            assert float(st.abs().max()) < 1e3, f"{label} H=64 rollout unbounded: {float(st.abs().max())}"
            assert float(st.std()) > 0.0, f"{label} H=64 rollout collapsed (std == 0)"
    print("  [PASS] v3 backbones: MoE installed, H=64 bounded on stochastic", flush=True)

    # 3e) New v3 backbones: bit-identical Identity Zero-Expert bypass & finite H=16 rollouts
    for name, cls in (
        ("cere_omniworld_v3_hybrid_moe", RSSM_GDN_Hybrid),
        ("cere_omniworld_v3_gru_moe_engram", GRURSSMMoE),
        ("cere_omniworld_v3_gdn_mla_engram", GRU_GDN_MLA_Engam),
    ):
        spec = WORLD_PRESETS[name]
        model = WorldModel(spec, 64, 2, 128)
        model.eval()
        assert isinstance(model.layers[0], cls), f"{name}: unexpected layer0 {type(model.layers[0])}"
        with torch.no_grad():
            o_f, sym_f, sense_f = model.predict_next(obs_sto[:4, :1, :], acts_sto[:4, 0], sense_active=True)
            o_b, sym_b, sense_b = model.predict_next(obs_sto[:4, :1, :], acts_sto[:4, 0], sense_active=False)
        assert sense_f is not None and sense_b is None, f"{name}: sense_active=False must bypass sense head"
        assert float((o_f - o_b).abs().max().item()) == 0.0, f"{name}: Zero-Expert bypass dyn diverged"
        assert float((sym_f - sym_b).abs().max().item()) == 0.0, f"{name}: Zero-Expert bypass sym diverged"
        print(f"  [PASS] v3 Zero-Expert bypass bit-identical: {name} ({cls.__name__})", flush=True)

    # 3f) Muon optimizer split: param_groups must separate 2D and non-2D tensors
    for optimizer_name in ("adamw", "muon_adamw"):
        spec = dataclasses.replace(WORLD_PRESETS["cere_omniworld_v3_hybrid_moe"], name="opt_test", optimizer=optimizer_name)
        r = train_world_model(spec, profile, device, obs_det, acts_det, seed=7)
        assert math.isfinite(r["rollout_mse_1"]), f"optimizer={optimizer_name}: non-finite mse1"
        print(f"  [PASS] optimizer split: {optimizer_name}", flush=True)

    # 3c) OmniWorld 3-pillar regime (SymWorld + DynWorld + SenseWorld) end-to-end smoke
    obs_om, acts_om, sym_om, sense_om = generate_dataset(n_trajectories=40, seed=7, regime="omniworld")
    assert sym_om is not None and sym_om.shape == (40, 68), f"Bad sym_om shape: {getattr(sym_om, 'shape', None)}"
    assert sense_om is not None and sense_om.shape == (40, 68, 8), f"Bad sense_om shape: {getattr(sense_om, 'shape', None)}"
    for arch_name in ("oasis_dit_df", "dreamer_rssm", "cere_omniworld_moe", "cere_omniworld_jepa_moe", "cere_omniworld_v3_hybrid_moe", "cere_omniworld_v3_gru_moe_engram", "cere_omniworld_v3_gdn_mla_engram"):
        spec = WORLD_PRESETS[arch_name]
        r_om = train_world_model(spec, profile, device, obs_om, acts_om, sym_targets=sym_om, sense_targets=sense_om, seed=7)
        assert r_om["wrong_acc"] == 0.0, f"{arch_name} [omniworld] wrong_acc != 0: {r_om}"
        assert 0.0 <= r_om["sym_acc_16"] <= 1.0 and 0.0 <= r_om["sym_acc_64"] <= 1.0
        assert math.isfinite(r_om["sense_audio_mse_16"]) and math.isfinite(r_om["sense_audio_cos_16"])
        assert math.isfinite(r_om["omni_score"])
    m_om = WorldModel(WORLD_PRESETS["cere_omniworld_moe"], sp["d_model"], sp["n_layers"], sp["d_ff"])
    _o_byp, _sym_byp, _sense_byp = m_om.predict_next(obs_om[:4, :1, :], acts_om[:4, 0], sense_active=False)
    assert _sense_byp is None, "Expected None sense_pred when sense_active=False (Identity Zero-Expert bypass)"
    m_om_j = WorldModel(WORLD_PRESETS["cere_omniworld_jepa_moe"], sp["d_model"], sp["n_layers"], sp["d_ff"])
    _o_byp_j, _sym_byp_j, _sense_byp_j = m_om_j.predict_next(obs_om[:4, :1, :], acts_om[:4, 0], sense_active=False)
    assert _sense_byp_j is None, "Expected None sense_pred when sense_active=False (cere_omniworld_jepa_moe Identity Zero-Expert bypass)"
    print("  [PASS] omniworld 3-pillar regime (SymWorld+DynWorld+SenseWorld) + Zero-Expert bypass", flush=True)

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
    assert len(WORLD_PRESET_NAMES) == 25, f"Expected 25 presets, got {len(WORLD_PRESET_NAMES)}"
    print(f"  [PASS] preset dedup: {len(sigs_from_presets)} unique preset signatures (25 presets)", flush=True)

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

    # 8) activation + resid_damp showcase preset
    spec_md = WORLD_PRESETS["prh_householder_world_mish_damp"]
    assert spec_md.activation == "mish"
    assert spec_md.resid_damp == 0.72
    # Unique toggle_signature (differs from cere_omniworld_v8_prh_sigreg_qrefine)
    sig_md = spec_md.toggle_signature()
    sig_v8 = WORLD_PRESETS["cere_omniworld_v8_prh_sigreg_qrefine"].toggle_signature()
    assert sig_md != sig_v8, "prh_householder_world_mish_damp has same toggle_signature as cere_omniworld_v8_prh_sigreg_qrefine"
    # Build, forward + backward with finite loss
    spec_md_small = dataclasses.replace(spec_md, name="smoke_md")
    m_md = WorldModel(spec_md_small, sp["d_model"], sp["n_layers"], sp["d_ff"])
    obs_md, acts_md, _, _ = generate_dataset(n_trajectories=4, seed=7, regime="deterministic")
    out_md, sym_md, _ = m_md(obs_md[:2, :8, :], acts_md[:2, :8])
    loss_md = out_md.pow(2).mean()
    loss_md.backward()
    assert torch.isfinite(loss_md), "prh_householder_world_mish_damp: non-finite loss"
    assert m_md.resid_damp == 0.72
    # Strict causality: output at t depends only on obs[:t]
    m_md.eval()
    with torch.no_grad():
        m_md.reset_states()
        o1, s1, _ = m_md(obs_md[:2, :4, :], acts_md[:2, :4])
        m_md.reset_states()
        o2, s2, _ = m_md(obs_md[:2, :8, :], acts_md[:2, :8])
        # First 4 steps must be identical (causality)
        assert torch.allclose(o1, o2[:, :4, :], atol=1e-5), "prh_householder_world_mish_damp: causality violation"
    print("  [PASS] prh_householder_world_mish_damp: mish+damp build, fwd/bwd, causality, unique sig", flush=True)

    print("=== All self-tests passed ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())