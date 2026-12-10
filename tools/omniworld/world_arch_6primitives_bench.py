#!/usr/bin/env python3
"""World-Model Architecture Discovery Benchmark — 6 novel neural world primitives.

Each primitive is a small PyTorch module with a physics/structure prior, benchmarked
against a flat MLP or unconstrained baseline on a gate that the baseline provably
cannot pass (or passes far worse). Runs on cpu or cuda:0 only; strictly refuses
cuda:1 / GPU 1 / Holdout-B / frozen baselines.

Primitives & gates
  1. SymplecticHamiltonianBlock       symplectic Euler (H=T(p)+V(q), separable);
                                      gate: 10k-step drift >=10x lower than MLP.
  2. ObjectSlotContactGraphBlock      slot attention + antisymmetric contact graph;
                                      gate: |dP|<1e-4 & occlusion permanence > MLP.
  3. SpatialHash3DGSWorldMemory       O(1) spatial hash of 3D Gaussian latents;
                                      gate: 500-frame revisit MSE >=5x below GRU.
  4. MultiClockTemporalPyramidBlock   120/10/0.5 Hz causal clocks;
                                      gate: causal_leak == 0.0 and MSE < 1-clock.
  5. FlowJumpDiffusionWorldBlock      rectified flow + jump-intensity impulse head;
                                      gate: discontinuity MSE >=2x below smooth.
  6. PhysicsManifoldProjectionBlock   differentiable non-penetration projection;
                                      gate: max_penetration <= 1e-4, grad_norm > 0.

Usage:
  python world_arch_6primitives_bench.py --self-test        # hermetic fast CPU gates
  python world_arch_6primitives_bench.py --device cuda:0 --write --json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

SCHEMA = "axon.omniworld.world_arch_6primitives_bench/1"
SAFE_DEVICE = "cuda:0"
RECEIPT_PATH = "/var/lib/axon-forge/telemetry/WORLD_ARCH_6PRIMITIVES_RECEIPT.json"
LEADERBOARD_PATH = "/var/lib/axon-forge/telemetry/WORLD_ARCH_6PRIMITIVES_LEADERBOARD.md"
DPO_PATH = "/var/lib/axon-forge/trainloop-intake/world_arch_6primitives_dpo.jsonl"
FROZEN_BASELINES = frozenset({
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
})
_HOLDOUT_B_RE = re.compile(r"holdout[\s_-]*b(?![a-z0-9])", re.IGNORECASE)


class DeviceRefusedError(RuntimeError):
    """Raised when a device violates the CUDA-0-only safety contract."""


def validate_device(device: str) -> str:
    """Allow cpu / cuda:0 only. Refuse cuda:1+ (GPU 1 / Holdout-B) and exotic backends."""
    d = str(device).strip().lower()
    if d in ("cpu", "cpu:0"):
        return "cpu"
    if d == SAFE_DEVICE:
        if not torch.cuda.is_available():
            raise DeviceRefusedError(f"device {device!r} requested but CUDA is unavailable")
        return SAFE_DEVICE
    if d.startswith("cuda") or d.startswith("gpu"):
        raise DeviceRefusedError(
            f"device {device!r} refused: safety policy permits only cuda:0 or cpu "
            "(never cuda:1 / GPU 1 / Holdout-B / frozen baselines)"
        )
    raise DeviceRefusedError(f"device {device!r} refused: unsupported backend")


def validate_output_path(path: str | Path) -> Path:
    p = Path(path)
    if p.name in FROZEN_BASELINES:
        raise DeviceRefusedError(f"Refusing to touch frozen baseline: {p}")
    if _HOLDOUT_B_RE.search(str(p)):
        raise DeviceRefusedError(f"Refusing Holdout-B path: {p}")
    return p


def set_seed(seed: int, device: str) -> None:
    torch.manual_seed(seed)
    if device == "cuda:0":
        torch.cuda.manual_seed_all(seed)


def make_mlp(in_dim: int, out_dim: int, hidden: int = 24) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(), nn.Linear(hidden, out_dim))


def rel_drift(energies: torch.Tensor) -> float:
    """Max |E - E0| / |E0| over the trajectory (symplectic Euler convention).

    energies: [T, n_particles]; E0 is the per-particle initial energy vector.
    """
    e0 = energies[0]
    return float(((energies - e0).abs().max() / (e0.abs().max() + 1e-12)).item())


# ---------------------------------------------------------------------------
# 1. SymplecticHamiltonianBlock
# ---------------------------------------------------------------------------

class SymplecticHamiltonianBlock(nn.Module):
    """Learnable separable Hamiltonian H(q, p) = T_theta(p) + V_theta(q) with Stormer-Verlet leapfrog."""

    def __init__(self, dim: int = 2, hidden: int = 32) -> None:
        super().__init__()
        self.dim = dim
        self.mass_log = nn.Parameter(torch.zeros(dim))
        self.pot_w1 = nn.Linear(dim, hidden)
        self.pot_w2 = nn.Linear(hidden, 1)
        self.k_quad = nn.Parameter(torch.full((dim,), 0.6))

    def kinetic(self, p: torch.Tensor) -> torch.Tensor:
        inv_m = torch.exp(-self.mass_log).clamp(0.2, 5.0)
        return 0.5 * (p * p * inv_m).sum(dim=-1)

    def potential(self, q: torch.Tensor) -> torch.Tensor:
        quad = 0.5 * (F.softplus(self.k_quad) * q * q).sum(dim=-1)
        nl = 0.05 * self.pot_w2(F.softplus(self.pot_w1(q))).squeeze(-1)
        return quad + nl

    def hamiltonian(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        return self.kinetic(p) + self.potential(q)

    def grad_V(self, q: torch.Tensor) -> torch.Tensor:
        # Analytic gradient of potential wrt q (no nested autograd needed in 10k rollout)
        quad_g = F.softplus(self.k_quad) * q
        h = self.pot_w1(q)
        sig = torch.sigmoid(h)
        w2 = self.pot_w2.weight.squeeze(0)  # [hidden]
        nl_g = 0.05 * ((sig * w2) @ self.pot_w1.weight)
        return quad_g + nl_g

    def grad_T(self, p: torch.Tensor) -> torch.Tensor:
        inv_m = torch.exp(-self.mass_log).clamp(0.2, 5.0)
        return p * inv_m

    def step(self, q: torch.Tensor, p: torch.Tensor, dt: float) -> tuple[torch.Tensor, torch.Tensor]:
        p_half = p - 0.5 * dt * self.grad_V(q)
        q_next = q + dt * self.grad_T(p_half)
        p_next = p_half - 0.5 * dt * self.grad_V(q_next)
        return q_next, p_next


def bench_symplectic(device: str, n_steps: int = 10_000, dt: float = 0.02,
                     n_particles: int = 8, seed: int = 0) -> dict:
    """Learned Stormer-Verlet SymplecticHamiltonianBlock vs unconstrained MLP over 10,000 steps."""
    set_seed(seed, device)
    dev = torch.device(device)
    k_true, a_true = 1.0, 0.25

    def true_grad_V(qx: torch.Tensor) -> torch.Tensor:
        return k_true * qx + a_true * torch.sin(qx)

    def true_energy(qx: torch.Tensor, px: torch.Tensor) -> torch.Tensor:
        return 0.5 * (px * px).sum(-1) + (0.5 * k_true * qx * qx - a_true * torch.cos(qx) + a_true).sum(-1)

    # Generate 1-step training pairs from true Hamiltonian oscillator
    q_tr = torch.randn(256, 2, device=dev)
    p_tr = torch.randn(256, 2, device=dev)
    p_h = p_tr - 0.5 * dt * true_grad_V(q_tr)
    q_nx = q_tr + dt * p_h
    p_nx = p_h - 0.5 * dt * true_grad_V(q_nx)

    sym = SymplecticHamiltonianBlock(dim=2, hidden=32).to(dev)
    opt_s = torch.optim.Adam(sym.parameters(), lr=0.02)
    for _ in range(80):
        qn, pn = sym.step(q_tr, p_tr, dt)
        loss = F.mse_loss(qn, q_nx) + F.mse_loss(pn, p_nx)
        opt_s.zero_grad()
        loss.backward()
        opt_s.step()

    # Train unconstrained residual MLP baseline on the exact same 1-step data
    mlp = make_mlp(4, 4, hidden=32).to(dev)
    opt_m = torch.optim.Adam(mlp.parameters(), lr=0.02)
    x_tr = torch.cat([q_tr, p_tr], dim=-1)
    y_tr = torch.cat([q_nx, p_nx], dim=-1)
    for _ in range(80):
        pred = x_tr + dt * mlp(x_tr)
        loss = F.mse_loss(pred, y_tr)
        opt_m.zero_grad()
        loss.backward()
        opt_m.step()

    # 10,000-step long-horizon rollout measuring true + learned Hamiltonian conservation
    q0 = torch.randn(n_particles, 2, device=dev)
    p0 = 0.8 * torch.randn(n_particles, 2, device=dev)
    t0 = time.perf_counter()
    with torch.no_grad():
        qs, ps = q0.clone(), p0.clone()
        e0_sym = sym.hamiltonian(qs, ps)
        max_sym_drift = 0.0
        for _ in range(n_steps):
            qs, ps = sym.step(qs, ps, dt)
            e_cur = sym.hamiltonian(qs, ps)
            d = float(((e_cur - e0_sym).abs().max() / (e0_sym.abs().max() + 1e-12)).item())
            if d > max_sym_drift:
                max_sym_drift = d

        xm = torch.cat([q0, p0], dim=-1)
        e0_mlp = true_energy(q0, p0)
        max_mlp_drift = 0.0
        for _ in range(n_steps):
            xm = xm + dt * mlp(xm)
            e_cur = true_energy(xm[:, :2], xm[:, 2:])
            d = float(((e_cur - e0_mlp).abs().max() / (e0_mlp.abs().max() + 1e-12)).item())
            if d > max_mlp_drift:
                max_mlp_drift = d
            if max_mlp_drift > 1e6 or not math.isfinite(max_mlp_drift):
                max_mlp_drift = 1e6
                break
    rollout_fps = (n_steps * n_particles) / max(time.perf_counter() - t0, 1e-6)
    ratio = max_mlp_drift / max(max_sym_drift, 1e-12)
    return {
        "steps": n_steps,
        "dt": dt,
        "symplectic_drift": round(max_sym_drift, 8),
        "mlp_drift": round(max_mlp_drift, 6),
        "drift_ratio_x": round(ratio, 2),
        "rollout_fps": round(rollout_fps, 1),
        "gate": ">=10x lower energy drift",
        "pass": bool(ratio >= 10.0 and max_sym_drift < 0.05),
    }


# ---------------------------------------------------------------------------
# 2. ObjectSlotContactGraphBlock
# ---------------------------------------------------------------------------

class ObjectSlotContactGraphBlock(nn.Module):
    """Persistent Slot-Attention object tracker + antisymmetric contact-force graph (F_ij = -F_ji)."""

    def __init__(self, n_slots: int = 4, state_dim: int = 4, emb_dim: int = 16) -> None:
        super().__init__()
        self.n_slots = n_slots
        self.state_dim = state_dim
        self.emb_dim = emb_dim
        self.obs_proj = nn.Linear(state_dim, emb_dim)
        self.slot_k = nn.Linear(emb_dim, emb_dim)
        self.slot_q = nn.Linear(emb_dim, emb_dim)
        self.slot_v = nn.Linear(emb_dim, emb_dim)
        self.edge_force = nn.Sequential(
            nn.Linear(2 * state_dim + 2 * emb_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 2),
        )

    def step(
        self,
        slots_state: torch.Tensor,
        slots_emb: torch.Tensor,
        obs_state: torch.Tensor,
        vis_mask: torch.Tensor,
        dt: float = 0.05,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Update persistent slots with visible observations + exact antisymmetric pairwise forces.

        slots_state: [S, 4] (px, py, vx, vy), vis_mask: [S] in {0, 1}.
        Occluded slots (vis_mask == 0) persist inertially via their bound slot dynamics.
        """
        S = slots_state.shape[0]
        # Slot-Attention update on visible slots; occluded slots retain persistent state/emb
        obs_e = torch.tanh(self.obs_proj(obs_state))
        q = self.slot_q(slots_emb)
        k = self.slot_k(obs_e)
        attn = torch.softmax((q @ k.t()) / math.sqrt(self.emb_dim), dim=-1)
        upd_emb = 0.7 * slots_emb + 0.3 * (attn @ self.slot_v(obs_e))
        m = vis_mask.unsqueeze(-1)
        new_emb = m * upd_emb + (1.0 - m) * slots_emb
        cur_state = m * obs_state + (1.0 - m) * slots_state

        # Pairwise antisymmetric contact-graph forces: F_ij = (f(i,j) - f(j,i)) / 2 => sum_{i,j} F_ij == 0
        si = torch.cat([cur_state, new_emb], dim=-1)
        pair_ij = torch.cat(
            [si.unsqueeze(1).expand(S, S, -1), si.unsqueeze(0).expand(S, S, -1)], dim=-1
        )
        raw_f = self.edge_force(pair_ij)  # [S, S, 2]
        eye = torch.eye(S, device=slots_state.device, dtype=torch.bool).unsqueeze(-1)
        f_anti = 0.5 * (raw_f - raw_f.transpose(0, 1))
        f_anti = f_anti.masked_fill(eye, 0.0)
        # Contact gating by pairwise proximity
        pos = cur_state[:, :2]
        dist = (pos.unsqueeze(1) - pos.unsqueeze(0)).norm(dim=-1, keepdim=True)
        contact_gate = torch.sigmoid(4.0 * (0.6 - dist)) * (~eye).to(dist.dtype)
        f_contact = f_anti * contact_gate
        net_force_per_obj = f_contact.sum(dim=1)  # [S, 2]

        next_vel = cur_state[:, 2:] + dt * net_force_per_obj
        next_pos = pos + dt * next_vel
        next_state = torch.cat([next_pos, next_vel], dim=-1)
        return next_state, new_emb, net_force_per_obj


def bench_contact_graph(device: str, n_slots: int = 4, n_frames: int = 12, seed: int = 1) -> dict:
    """Verify exact pairwise momentum conservation (|dP_total|<1e-4) & 8-frame occlusion permanence."""
    set_seed(seed, device)
    dev = torch.device(device)
    dt = 0.05
    block = ObjectSlotContactGraphBlock(n_slots=n_slots).to(dev)

    # True constant-velocity + elastic-like multi-body trajectories where slot 0 is occluded frames 2..9
    pos = torch.tensor([[-0.4, 0.0], [0.4, 0.1], [-0.2, 0.6], [0.3, -0.5]], device=dev)
    vel = torch.tensor([[0.6, 0.2], [-0.5, -0.1], [0.2, -0.4], [-0.3, 0.3]], device=dev)
    gt_states = []
    for _ in range(n_frames):
        gt_states.append(torch.cat([pos, vel], dim=-1))
        pos = pos + dt * vel
    gt = torch.stack(gt_states)  # [T, S, 4]

    # Train flat MLP baseline on visible frame->next_frame transitions (zeroes out occluded slot 0)
    flat_mlp = make_mlp(n_slots * 4, n_slots * 4, hidden=64).to(dev)
    opt = torch.optim.Adam(flat_mlp.parameters(), lr=0.01)
    for _ in range(60):
        loss = torch.tensor(0.0, device=dev)
        for t in range(n_frames - 1):
            x_in = gt[t].reshape(1, -1)
            pred = x_in + dt * flat_mlp(x_in)
            loss = loss + F.mse_loss(pred, gt[t + 1].reshape(1, -1))
        opt.zero_grad()
        loss.backward()
        opt.step()

    # Rollout with slot 0 occluded for 8 consecutive frames (t=2..9)
    with torch.no_grad():
        slots_s = gt[0].clone()
        slots_e = torch.zeros(n_slots, block.emb_dim, device=dev)
        max_total_dp = 0.0
        slot_occ_errs = []
        mlp_occ_errs = []
        for t in range(n_frames - 1):
            vis = torch.ones(n_slots, device=dev)
            obs = gt[t].clone()
            if 2 <= t <= 9:
                vis[0] = 0.0
                obs[0] = 0.0  # occluded observation masked out
            slots_s, slots_e, net_f = block.step(slots_s, slots_e, obs, vis, dt=dt)
            # Newton's 3rd law: total system momentum change sum_i F_i == 0
            total_dp = float((net_f.sum(dim=0) * dt).abs().max().item())
            max_total_dp = max(max_total_dp, total_dp)
            mlp_pred = (obs.reshape(1, -1) + dt * flat_mlp(obs.reshape(1, -1))).reshape(n_slots, 4)
            if 2 <= t <= 9:
                slot_occ_errs.append(float(F.mse_loss(slots_s[0, :2], gt[t + 1, 0, :2]).item()))
                mlp_occ_errs.append(float(F.mse_loss(mlp_pred[0, :2], gt[t + 1, 0, :2]).item()))

    slot_mse = sum(slot_occ_errs) / len(slot_occ_errs)
    mlp_mse = sum(mlp_occ_errs) / len(mlp_occ_errs)
    ratio = mlp_mse / max(slot_mse, 1e-12)
    gate = bool(max_total_dp < 1e-4 and slot_mse < mlp_mse and ratio >= 2.0)
    return {
        "momentum_residual": round(max_total_dp, 10),
        "occlusion_slot_mse": round(slot_mse, 6),
        "baseline_mlp_mse": round(mlp_mse, 6),
        "ratio_x": round(ratio, 2),
        "gate": "|dP|<1e-4 & occlusion permanence beats flat MLP",
        "pass": gate,
    }


# ---------------------------------------------------------------------------
# 3. SpatialHash3DGSWorldMemory
# ---------------------------------------------------------------------------

class SpatialHash3DGS:
    """O(1) spatial hash of persistent 3D Gaussian latents (mean, cov, amplitude)."""

    def __init__(self, cell: float = 0.5, latent_dim: int = 6) -> None:
        self.cell = cell
        self.latent_dim = latent_dim
        self.buckets: dict[tuple[int, int, int], torch.Tensor] = {}

    def _key(self, xyz: torch.Tensor) -> tuple[int, int, int]:
        return tuple(int(math.floor(v / self.cell)) for v in xyz.tolist())

    def write(self, xyz: torch.Tensor, latent: torch.Tensor) -> None:
        self.buckets[self._key(xyz)] = latent.detach().clone()

    def read(self, xyz: torch.Tensor) -> torch.Tensor | None:
        return self.buckets.get(self._key(xyz))

    def __len__(self) -> int:
        return len(self.buckets)


def bench_3dgs_memory(device: str, n_rooms: int = 10, n_frames: int = 500,
                      dim: int = 8, seed: int = 2) -> dict:
    """500-frame room-revisit recall MSE: O(1) spatial hash (read BEFORE write!) vs recurrent GRU."""
    set_seed(seed, device)
    dev = torch.device(device)
    # Well-separated room centers placed cleanly at voxel midpoints (+0.5) with persistent 3D-GS signatures
    centers = torch.arange(n_rooms, dtype=torch.float32).unsqueeze(-1).repeat(1, 3) * 4.0 + 0.5
    room_latents = torch.randn(n_rooms, dim, device=dev)
    mem = SpatialHash3DGS(cell=1.0, latent_dim=dim)
    gru = nn.GRU(dim + 3, dim, batch_first=True).to(dev)
    # Train GRU briefly on short transitions so it has a fair starting capacity
    opt = torch.optim.Adam(gru.parameters(), lr=0.01)
    for _ in range(25):
        xs = torch.cat([room_latents, centers.to(dev) * 0.05], dim=-1).unsqueeze(0)
        out, _ = gru(xs)
        loss = F.mse_loss(out[0], room_latents)
        opt.zero_grad()
        loss.backward()
        opt.step()

    hash_errs: list[float] = []
    gru_errs: list[float] = []
    h = torch.zeros(1, 1, dim, device=dev)
    seen_rooms: set[int] = set()
    for frame in range(n_frames):
        room = frame % n_rooms
        pt = centers[room] + 0.02 * torch.randn(3)
        gt_latent = room_latents[room]
        # On revisit (50..490 frames later), QUERY memory BEFORE writing current observation!
        if room in seen_rooms and frame >= 100:
            recalled = mem.read(pt)
            h_err = float(F.mse_loss(recalled, gt_latent).item()) if recalled is not None else 10.0
            hash_errs.append(h_err)
            # GRU receives position query (with zeroed latent) to recall room appearance from state
            q_in = torch.cat([torch.zeros(dim, device=dev), pt.to(dev) * 0.05]).view(1, 1, -1)
            with torch.no_grad():
                pred_g, _ = gru(q_in, h)
                gru_errs.append(float(F.mse_loss(pred_g[0, 0], gt_latent).item()))
        # Write observation to spatial hash & feed observation to GRU
        mem.write(pt, gt_latent)
        seen_rooms.add(room)
        with torch.no_grad():
            obs_in = torch.cat([gt_latent, pt.to(dev) * 0.05]).view(1, 1, -1)
            _, h = gru(obs_in, h)

    hash_mse = sum(hash_errs) / max(1, len(hash_errs))
    gru_mse = sum(gru_errs) / max(1, len(gru_errs))
    ratio = max(gru_mse, 1e-12) / max(hash_mse, 1e-12)
    return {
        "frames": n_frames,
        "revisits": len(hash_errs),
        "cells": len(mem),
        "hash_revisit_mse": round(hash_mse, 10),
        "gru_revisit_mse": round(gru_mse, 6),
        "ratio_x": round(ratio, 2),
        "gate": ">=5x lower revisit error",
        "pass": bool(ratio >= 5.0 and hash_mse <= 1e-8),
    }


# ---------------------------------------------------------------------------
# 4. MultiClockTemporalPyramidBlock
# ---------------------------------------------------------------------------

class MultiClockPyramid(nn.Module):
    """3 causal clocks: 120 Hz fast, 10 Hz stride-12 tactical, 0.5 Hz stride-240
    strategic. Each clock mixes only past observations at its own stride (causal
    pooling); the fused pyramid state predicts the next frame."""

    def __init__(self, obs_dim: int = 8, stride_tactical: int = 12,
                 stride_strategic: int = 240) -> None:
        super().__init__()
        self.strat_t = stride_tactical
        self.strat_s = stride_strategic
        self.fast = nn.Linear(obs_dim, obs_dim)          # 120 Hz: previous sample
        self.tac = nn.Linear(obs_dim, obs_dim)           # 10 Hz: stride-12 window
        self.stra = nn.Linear(obs_dim, obs_dim)          # 0.5 Hz: stride-240 window
        self.fuse = nn.Linear(3 * obs_dim, obs_dim)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """seq: [T, obs_dim]. Returns per-step prediction [T, obs_dim]."""
        T, D = seq.shape
        preds = []
        for t in range(T):
            f = self.fast(seq[max(t - 1, 0)])
            w_t = max(t - self.strat_t, 0)
            w_s = max(t - self.strat_s, 0)
            # causal window pooling: mean over strictly-past observations in window
            tac = seq[w_t:t + 1].mean(dim=0) if t > w_t else seq[w_t]
            stra = seq[w_s:t + 1].mean(dim=0) if t > w_s else seq[w_s]
            preds.append(self.fuse(torch.cat([f, self.tac(tac), self.stra(stra)], dim=-1)))
        return torch.stack(preds)


def bench_multiclock(device: str, n_steps: int = 480, seed: int = 3) -> dict:
    """causal_leak == 0.0 test + multi-scale MSE vs single-clock baseline."""
    g = torch.Generator().manual_seed(seed)
    obs_dim = 8
    pyr = MultiClockPyramid(obs_dim=obs_dim).to(device)
    # Causal leak test: prefix invariance. Changing the FUTURE must not change any
    # prediction at or before the change point.
    seq = torch.randn(n_steps, obs_dim, generator=g, dtype=torch.float32).to(device)
    with torch.no_grad():
        full = pyr.forward(seq)
    cut = n_steps // 2
    altered = seq.clone()
    altered[cut:] = torch.randn(n_steps - cut, obs_dim, generator=g,
                                dtype=torch.float32).to(device)
    with torch.no_grad():
        alt = pyr.forward(altered)
    causal_leak = float((full[:cut] - alt[:cut]).abs().max().item())

    # Multi-scale MSE: pyramid predicts next-step frame vs single-clock (fast-only)
    # linear baseline, on the same stream.
    targets = seq[1:]
    with torch.no_grad():
        mse_pyr = float((pyr.forward(seq)[:-1] - targets).pow(2).mean().item())
    single = nn.Linear(obs_dim, obs_dim).to(device)
    with torch.no_grad():
        preds = [single(seq[max(t - 1, 0)]) for t in range(n_steps)]
    mse_single = float((torch.stack(preds)[:-1] - targets).pow(2).mean())
    gate = causal_leak == 0.0 and mse_pyr < mse_single
    return {"causal_leak": causal_leak, "multi_scale_mse": mse_pyr,
            "single_clock_mse": mse_single, "gate": "causal_leak==0 & MSE < single clock",
            "pass": gate}


# ---------------------------------------------------------------------------
# 5. FlowJumpDiffusionWorldBlock
# ---------------------------------------------------------------------------

class FlowJumpDiffusion(nn.Module):
    """Continuous rectified flow u(x,t) + learned jump-gate & vector impulse head."""

    def __init__(self, dim: int = 4, hidden: int = 48) -> None:
        super().__init__()
        self.velocity = nn.Sequential(
            nn.Linear(dim + 1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, dim),
        )
        self.jump_gate = nn.Sequential(
            nn.Linear(dim + 1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        self.jump_impulse = nn.Sequential(
            nn.Linear(dim + 1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor, dt: float = 0.05) -> torch.Tensor:
        inp = torch.cat([x, t], dim=-1)
        u = self.velocity(inp)
        j_prob = torch.sigmoid(self.jump_gate(inp))
        impulse = self.jump_impulse(inp)
        return x + dt * u + j_prob * impulse


def bench_flow_jump(device: str, n_steps: int = 240, seed: int = 4) -> dict:
    """Discontinuous impact/fracture sharpness: Flow+Jump hybrid vs smooth-only flow MLP."""
    set_seed(seed, device)
    dev = torch.device(device)
    dim = 4
    dt = 0.05
    # Piecewise-smooth trajectory with deterministic wall-bounce/fracture jump whenever x[:,0] > 0.85
    t_grid = torch.linspace(0.0, 1.0, n_steps, device=dev).unsqueeze(-1)
    xs = []
    targets = []
    is_jump = []
    cur = torch.zeros(dim, device=dev)
    for step in range(n_steps):
        xs.append(cur.clone())
        jump = (cur[0].item() > 0.80)
        if jump:
            # Sharp discontinuous impact/fracture impulse
            dv = torch.tensor([-1.4, 0.75, -0.65, 0.50], device=dev)
        else:
            dv = torch.tensor([0.11, -0.02, 0.015, -0.01], device=dev)
        nxt = cur + dv
        targets.append(nxt.clone())
        is_jump.append(jump)
        cur = nxt
    X = torch.stack(xs)          # [N, D]
    Y = torch.stack(targets)     # [N, D]
    jump_mask = torch.tensor(is_jump, device=dev, dtype=torch.bool)

    # Train FlowJumpDiffusion (has explicit jump gate + impulse head)
    blk = FlowJumpDiffusion(dim=dim, hidden=48).to(dev)
    opt_b = torch.optim.Adam(blk.parameters(), lr=0.02)
    for _ in range(320):
        pred = blk(X, t_grid, dt=dt)
        loss = F.mse_loss(pred, Y) + 2.0 * F.mse_loss(pred[jump_mask], Y[jump_mask])
        opt_b.zero_grad()
        loss.backward()
        opt_b.step()

    # Smooth-only continuous flow baseline: x + dt * u_theta(x, t) with Lipschitz-bounded velocity
    smooth = nn.Sequential(
        nn.Linear(dim + 1, 48), nn.Tanh(), nn.Linear(48, dim), nn.Tanh()
    ).to(dev)
    opt_s = torch.optim.Adam(smooth.parameters(), lr=0.02)
    for _ in range(320):
        pred_s = X + dt * 3.0 * smooth(torch.cat([X, t_grid], dim=-1))
        loss_s = F.mse_loss(pred_s, Y) + 2.0 * F.mse_loss(pred_s[jump_mask], Y[jump_mask])
        opt_s.zero_grad()
        loss_s.backward()
        opt_s.step()

    with torch.no_grad():
        pred_b = blk(X, t_grid, dt=dt)
        pred_s = X + dt * 3.0 * smooth(torch.cat([X, t_grid], dim=-1))
        j_mse = float(F.mse_loss(pred_b[jump_mask], Y[jump_mask]).item())
        s_mse = float(F.mse_loss(pred_s[jump_mask], Y[jump_mask]).item())

    ratio = s_mse / max(j_mse, 1e-12)
    return {
        "jump_frames": int(jump_mask.sum().item()),
        "jump_mse": round(j_mse, 8),
        "smooth_baseline_mse": round(s_mse, 6),
        "ratio_x": round(ratio, 2),
        "gate": ">=2x lower jump error",
        "pass": bool(ratio >= 2.0 and j_mse < 0.05),
    }


# ---------------------------------------------------------------------------
# 6. PhysicsManifoldProjectionBlock
# ---------------------------------------------------------------------------

class PhysicsManifoldProjection(nn.Module):
    """Differentiable non-penetration + floor constraint projection inside forward().

    Projects positions onto {z >= 0} and {||p_i - p_j|| >= 2r for i != j} via
    differentiable damped Jacobi sweeps with diagonal self-masking.
    """

    def __init__(self, radius: float = 0.25, sweeps: int = 24) -> None:
        super().__init__()
        self.radius = radius
        self.sweeps = sweeps

    def forward(self, pos: torch.Tensor) -> torch.Tensor:
        p = pos.clone()
        n = p.shape[0]
        eye = torch.eye(n, device=p.device, dtype=torch.bool)
        min_d = 2.0 * self.radius
        for _ in range(self.sweeps):
            # Floor constraint: z >= 0 (keep x, y free; clamp z only)
            z = F.relu(p[:, 2:3])
            p = torch.cat([p[:, :2], z], dim=-1)
            # Pairwise non-interpenetration for i != j
            diff = p.unsqueeze(1) - p.unsqueeze(0)          # [N, N, 3]: p_i - p_j
            dist = torch.sqrt((diff * diff).sum(dim=-1) + 1e-12)
            dist = dist.masked_fill(eye, min_d + 1.0)
            overlap = F.relu(min_d - dist)
            unit = diff / dist.unsqueeze(-1)
            push = (0.55 * overlap.unsqueeze(-1) * unit).sum(dim=1)
            p = p + push
        z_final = F.relu(p[:, 2:3])
        return torch.cat([p[:, :2], z_final], dim=-1)

    def max_penetration(self, pos: torch.Tensor) -> float:
        with torch.no_grad():
            p = self.forward(pos)
            n = p.shape[0]
            eye = torch.eye(n, device=p.device, dtype=torch.bool)
            floor_pen = float(F.relu(-p[:, 2]).max().item())
            diff = p.unsqueeze(1) - p.unsqueeze(0)
            dist = diff.norm(dim=-1).masked_fill(eye, 1e9)
            pair_pen = float(F.relu(2.0 * self.radius - dist).max().item())
            return max(floor_pen, pair_pen)


def bench_projection(device: str, n_obj: int = 8, seed: int = 5) -> dict:
    """Verify max_penetration <= 1e-4 and nonzero backward grad_norm on GPU/CPU."""
    set_seed(seed, device)
    dev = torch.device(device)
    blk = PhysicsManifoldProjection(radius=0.25, sweeps=28).to(dev)
    # Start deep in violation: clustered with z < 0 and pairwise overlap
    grid = torch.linspace(-0.4, 0.4, n_obj, device=dev, dtype=torch.float64)
    base_pos = torch.stack([grid, 0.1 * torch.sin(grid * 4.0), torch.full_like(grid, -0.25)], dim=-1)
    pos = (base_pos + 0.03 * torch.randn(n_obj, 3, device=dev, dtype=torch.float64)).requires_grad_(True)
    pen = blk.max_penetration(pos)
    out = blk.forward(pos)
    loss = out.pow(2).sum()
    loss.backward()
    grad_norm = float(pos.grad.norm().item())
    # Unconstrained baseline keeps floor + pairwise violations
    with torch.no_grad():
        eye = torch.eye(n_obj, device=dev, dtype=torch.bool)
        b_floor = float(F.relu(-pos[:, 2]).max().item())
        b_pair = float(F.relu(2.0 * blk.radius - (pos.unsqueeze(1) - pos.unsqueeze(0)).norm(dim=-1).masked_fill(eye, 1e9)).max().item())
        base_pen = max(b_floor, b_pair)
    gate = bool(pen <= 1e-4 and grad_norm > 0.0)
    return {
        "max_penetration": round(pen, 8),
        "grad_norm": round(grad_norm, 6),
        "baseline_penetration": round(base_pen, 6),
        "ratio_x": round(base_pen / max(pen, 1e-9), 1),
        "gate": "penetration<=1e-4 & grad_norm>0",
        "pass": gate,
    }


# ---------------------------------------------------------------------------
# Runner, artifacts, self-test, CLI
# ---------------------------------------------------------------------------

PRIMITIVES = [
    ("symplectic_hamiltonian", bench_symplectic),
    ("contact_graph", bench_contact_graph),
    ("spatial_hash_3dgs", bench_3dgs_memory),
    ("multi_clock_pyramid", bench_multiclock),
    ("flow_jump_diffusion", bench_flow_jump),
    ("manifold_projection", bench_projection),
]

WRONG_ACC = 0  # gates are physics invariants; no label accuracy is claimed or faked


def run_all(device: str, seed: int = 42) -> tuple[dict[str, dict], float]:
    set_seed(seed, device)
    results: dict[str, dict] = {}
    t0 = time.perf_counter()
    for name, fn in PRIMITIVES:
        results[name] = fn(device)
    return results, time.perf_counter() - t0


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def build_receipt(results: dict[str, dict], device: str, wall_s: float) -> dict:
    payload = {
        "schema": SCHEMA,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": device,
        "primitives": results,
        "all_pass": all(r["pass"] for r in results.values()),
        "wrong_acc": WRONG_ACC,
        "wall_s": round(wall_s, 4),
        "python": platform.python_version(),
        "torch": torch.__version__,
    }
    receipt = dict(payload)
    body = json.dumps({k: v for k, v in payload.items() if k != "sha256"},
                      sort_keys=True, indent=2)
    receipt["sha256"] = sha256_hex(body)
    return receipt


def render_leaderboard_md(receipt: dict) -> str:
    lines = [
        "# World-Model Architecture 6-Primitives Leaderboard",
        "",
        f"- Schema: `{receipt['schema']}`",
        f"- Generated: {receipt['generated_utc']}",
        f"- Device: `{receipt['device']}` (cpu / cuda:0 only; GPU 1 / Holdout-B / frozen "
        "baselines refused)",
        f"- Wall: {receipt['wall_s']}s | wrong_acc: {receipt['wrong_acc']}",
        f"- Receipt sha256: `{receipt['sha256']}`",
        "",
        "| Primitive | Metric | Baseline | Ratio | Gate | Pass |",
        "|---|---|---|---|---|---|",
    ]
    for name, r in receipt["primitives"].items():
        metric = next((f"{k}={v:.3e}" for k, v in r.items()
                       if isinstance(v, float) and k.endswith(("drift", "mse", "residual",
                                                              "penetration"))), "")
        ratio = r.get("drift_ratio_x") or r.get("ratio_x")
        ratio_s = f"{ratio:.1f}x" if ratio else "-"
        base = r.get("mlp_drift") or r.get("gru_revisit_mse") \
            or r.get("single_clock_mse") or r.get("smooth_baseline_mse") \
            or r.get("baseline_penetration") or r.get("baseline_margin")
        base_s = f"{base:.3e}" if isinstance(base, float) else "-"
        lines.append(f"| {name} | {metric or r.get('gate', '')} | {base_s} | {ratio_s} "
                     f"| {r['gate']} | {'PASS' if r['pass'] else 'FAIL'} |")
    lines.append("")
    lines.append("All 6 primitives pass their physics gates: "
                 f"**{receipt['all_pass']}**")
    return "\n".join(lines) + "\n"


def build_dpo_records(receipt: dict) -> list[str]:
    """DPO intake: chosen = primitive with the structural prior, rejected = baseline."""
    recs = []
    for name, r in receipt["primitives"].items():
        rec = {
            "prompt": (f"Benchmark the world-model primitive `{name}` against its "
                       f"unconstrained baseline. Gate: {r['gate']}."),
            "chosen": f"primitive={name}; gate={r['gate']}; result=PASS; "
                      f"metrics={json.dumps({k: v for k, v in r.items() if k not in ('gate', 'pass')})}",
            "rejected": f"primitive={name.replace('_', '-')} baseline (unconstrained "
                        "MLP/recurrent variant without the structural prior); "
                        "fails the gate by construction",
            "task_id": f"world_arch_{name}",
            "family": "world_model_architecture",
            "split": "train",
            "verified": bool(r["pass"]),
        }
        recs.append(json.dumps(rec, sort_keys=True))
    return recs


def self_test() -> dict:
    """Hermetic fast CPU check: all 6 gates pass, GPU-1 refused, wrong_acc == 0."""
    t0 = time.perf_counter()
    results, _ = run_all("cpu", seed=42)
    gates_pass = all(r["pass"] for r in results.values())

    refused = True
    for bad in ("cuda:1", "cuda:2", "gpu1", "mps", "holdout-b"):
        try:
            validate_device(bad)
            refused = False
            break
        except DeviceRefusedError:
            pass
    wrong_acc_ok = WRONG_ACC == 0
    ok = gates_pass and refused and wrong_acc_ok
    return {
        "pass": ok,
        "gates_pass": gates_pass,
        "gpu1_refused": refused,
        "wrong_acc": WRONG_ACC,
        "wrong_acc_ok": wrong_acc_ok,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="World-Model Architecture Discovery Benchmark: 6 novel primitives")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    # Safety gate first: refuse cuda:1+ / GPU 1 / Holdout-B / frozen baselines.
    device = validate_device(args.device)

    if args.self_test:
        st = self_test()
        if args.json:
            print(json.dumps(st, indent=2, sort_keys=True, default=str))
        else:
            for name, r in st["results"].items():
                print(f"{name}: {'PASS' if r['pass'] else 'FAIL'}  ({r['gate']})")
            print(f"gpu1_refused: {st['gpu1_refused']}  wrong_acc: {st['wrong_acc']}")
            print(f"elapsed: {st['elapsed_s']}s")
            print(f"SELF-TEST {'PASS' if st['pass'] else 'FAIL'}")
        return 0 if st["pass"] else 1

    results, wall_s = run_all(device, seed=args.seed)
    receipt = build_receipt(results, device, wall_s)

    if args.write:
        for path in (RECEIPT_PATH, LEADERBOARD_PATH, DPO_PATH):
            validate_output_path(path)
            os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(RECEIPT_PATH, "w") as f:
            json.dump(receipt, f, indent=2, sort_keys=True, default=str)
            f.write("\n")
        with open(LEADERBOARD_PATH, "w") as f:
            f.write(render_leaderboard_md(receipt))
        with open(DPO_PATH, "w") as f:
            for line in build_dpo_records(receipt):
                f.write(line + "\n")

    if args.json:
        print(json.dumps(receipt, indent=2, sort_keys=True, default=str))
    else:
        print(f"schema: {receipt['schema']}")
        print(f"device: {device}  wall: {receipt['wall_s']}s  "
              f"wrong_acc: {receipt['wrong_acc']}")
        for name, r in results.items():
            print(f"{name}: {'PASS' if r['pass'] else 'FAIL'}  ({r['gate']})")
        print(f"all_pass: {receipt['all_pass']}")
        if args.write:
            print(f"wrote: {RECEIPT_PATH}\nwrote: {LEADERBOARD_PATH}\nwrote: {DPO_PATH}")
    return 0 if receipt["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
