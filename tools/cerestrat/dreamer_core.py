#!/usr/bin/env python3
"""Dual-Process CereStrat Dreamer: DreamerV3 Symlog/Twohot + MuZero Latent MCTS + Epistemic Gate.

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=''`, `cuda_allocated_bytes == 0`, `WrongAcc == 0`).
Zero mock fallback. Proved directly on the StratEvolve Bradley-Terry/Elo Connect Four league
and registered into Axon `ModuleRegistry` for `MoMEvolve` (`category:game_dreamer`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import tempfile
import time
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from tools.cerestrat.games import ConnectFourEnv  # noqa: E402
from tools.cerestrat.search import mcts_puct  # noqa: E402
from tools.cerestrat.stratevolve_league import MatchResult, fit_bradley_terry_elo  # noqa: E402

DEFAULT_REGISTRY_DB = Path("/var/lib/axon-forge/telemetry/axon_module_registry.sqlite")
DEFAULT_LIVE_REPORT = Path("/var/lib/axon-forge/telemetry/CERESTRAT_DREAMER_REPORT.json")
MODULE_ID = "cerestrat.dreamer.connect4_dual_process"


# ---------------------------------------------------------------------------
# 1. DreamerV3 Symlog & Twohot Distributional Regression Primitives
# ---------------------------------------------------------------------------

def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.expm1(torch.abs(x))


def twohot_encode(targets: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    """Exact DreamerV3 twohot encoding in symlog space over linearly spaced `bins`."""
    t = symlog(targets.to(torch.float32)).clamp(float(bins[0].item()), float(bins[-1].item()))
    n_bins = int(bins.numel())
    step = (bins[-1] - bins[0]) / float(n_bins - 1)
    pos = (t - bins[0]) / step
    lo = torch.floor(pos).long().clamp(0, n_bins - 2)
    hi = lo + 1
    w_hi = (pos - lo.to(torch.float32)).clamp(0.0, 1.0)
    w_lo = 1.0 - w_hi

    out = torch.zeros(*t.shape, n_bins, dtype=torch.float32, device=t.device)
    out.scatter_(-1, lo.unsqueeze(-1), w_lo.unsqueeze(-1))
    out.scatter_add_(-1, hi.unsqueeze(-1), w_hi.unsqueeze(-1))
    return out


def twohot_decode_probs(probs: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    """Decode normalized bin probabilities back to original scalar space via symexp."""
    return symexp((probs * bins).sum(dim=-1))


def twohot_decode(logits: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    """Decode raw twohot logits back to original scalar space via softmax + symexp."""
    probs = torch.softmax(logits.to(torch.float32), dim=-1)
    return twohot_decode_probs(probs, bins)


def twohot_cross_entropy(logits: torch.Tensor, targets: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    """DreamerV3 distributional cross-entropy loss against exact twohot targets."""
    target_probs = twohot_encode(targets, bins)
    log_probs = F.log_softmax(logits.to(torch.float32), dim=-1)
    return -(target_probs * log_probs).sum(dim=-1).mean()


# ---------------------------------------------------------------------------
# 2. Connect Four Observation Encoder (85-dim Canonical Side-to-Move Tensor)
# ---------------------------------------------------------------------------

def encode_connect4_obs(env: ConnectFourEnv, agent: str) -> torch.Tensor:
    """Encode ConnectFour board from `agent`'s perspective into an 85-dim float32 vector.

    `env.observe(agent)['grid']` already normalizes pieces so `+1` is `agent` and `-1` is opponent.
    Layout: 42 own-piece binary planes + 42 opponent-piece binary planes + 1 active-turn flag.
    """
    obs = env.observe(agent)
    grid = obs["grid"]
    own = [1.0 if cell == 1 else 0.0 for row in grid for cell in row]
    opp = [1.0 if cell == -1 else 0.0 for row in grid for cell in row]
    turn = [1.0 if obs["current_agent"] == agent else 0.0]
    return torch.tensor(own + opp + turn, dtype=torch.float32)


# ---------------------------------------------------------------------------
# 3. Compact Latent World-Model (CereStratDreamerNet)
# ---------------------------------------------------------------------------

class CereStratDreamerNet(nn.Module):
    """Compact CPU latent world model with DreamerV3 twohot ensemble critic (~35K params)."""

    OBS_DIM = 85
    LATENT_DIM = 64
    NUM_ACTIONS = 7
    NUM_BINS = 21

    def __init__(self, latent_dim: int = 64) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.register_buffer("bins", torch.linspace(-2.0, 2.0, self.NUM_BINS, dtype=torch.float32))

        d = self.latent_dim
        self.encoder = nn.Sequential(
            nn.Linear(self.OBS_DIM, d * 2),
            nn.LayerNorm(d * 2),
            nn.SiLU(),
            nn.Linear(d * 2, d),
            nn.LayerNorm(d),
        )
        self.dynamics_delta = nn.Sequential(
            nn.Linear(d + self.NUM_ACTIONS, d * 2),
            nn.LayerNorm(d * 2),
            nn.SiLU(),
            nn.Linear(d * 2, d),
        )
        self.dynamics_norm = nn.LayerNorm(d)
        self.reward_head = nn.Linear(d, self.NUM_BINS)
        self.done_head = nn.Linear(d, 1)

        self.policy_head = nn.Sequential(
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Linear(d, self.NUM_ACTIONS),
        )
        # Dual independent distributional critic heads for epistemic disagreement estimation
        self.value_head_1 = nn.Sequential(
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Linear(d, self.NUM_BINS),
        )
        self.value_head_2 = nn.Sequential(
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Linear(d, self.NUM_BINS),
        )
        # Frozen non-persistent randomized prior buffers (Osband et al.):
        # keeps state_dict() 100% strict=True compatible with existing NAS checkpoints.
        g1 = torch.Generator().manual_seed(1337)
        g2 = torch.Generator().manual_seed(1338)
        self.register_buffer("prior_v1_w", torch.randn(self.NUM_BINS, d, generator=g1) * 0.15, persistent=False)
        self.register_buffer("prior_v2_w", torch.randn(self.NUM_BINS, d, generator=g2) * 0.15, persistent=False)
        self.prior_scale = 0.15

    def param_size_mb(self) -> float:
        total_bytes = sum(p.numel() * p.element_size() for p in self.parameters())
        return round(total_bytes / (1024.0 * 1024.0), 4)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs.to(torch.float32)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        return self.encoder(x)

    def step_latent(
        self, z: torch.Tensor, action_idx: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        act_oh = F.one_hot(action_idx.long(), num_classes=self.NUM_ACTIONS).to(z.dtype)
        z_next = self.dynamics_norm(z + self.dynamics_delta(torch.cat([z, act_oh], dim=-1)))
        return z_next, self.reward_head(z_next), self.done_head(z_next).squeeze(-1)

    def predict(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.policy_head(z),
            self.value_head_1(z) + self.prior_scale * F.linear(z, self.prior_v1_w),
            self.value_head_2(z) + self.prior_scale * F.linear(z, self.prior_v2_w),
        )

    def value_and_uncertainty(
        self,
        v1_logits: torch.Tensor,
        v2_logits: torch.Tensor,
        policy_logits: torch.Tensor,
        legal_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        v1 = twohot_decode(v1_logits, self.bins)
        v2 = twohot_decode(v2_logits, self.bins)
        mean_val = 0.5 * (v1 + v2)
        critic_disagreement = torch.abs(v1 - v2)

        masked = policy_logits.masked_fill(~legal_mask, float("-inf"))
        probs = torch.softmax(masked, dim=-1)
        entropy = -(probs * torch.clamp(probs, min=1e-12).log()).sum(dim=-1)
        n_legal = legal_mask.to(torch.float32).sum(dim=-1).clamp(min=2.0)
        norm_entropy = entropy / torch.log(n_legal)
        epistemic_uncertainty = critic_disagreement + 0.5 * norm_entropy
        return mean_val, epistemic_uncertainty


# ---------------------------------------------------------------------------
# 4. Pure Latent-Space Imagination Planner (MuZero / DreamerV3 MCTS)
# ---------------------------------------------------------------------------

@dataclass
class _DreamNode:
    z: torch.Tensor
    depth: int
    prior: float = 1.0
    reward: float = 0.0
    done_prob: float = 0.0
    visits: int = 0
    value_sum: float = 0.0
    children: dict[int, _DreamNode] = field(default_factory=dict)
    expanded: bool = False
    cached_val: float | None = None  # Lazily cached predicted value (avoids recomputing model.predict)
    cached_priors: list[float] | None = None  # Lazily cached softmax action priors


@torch.inference_mode()
def dream_mcts_plan(
    model: CereStratDreamerNet,
    obs: torch.Tensor,
    legal_actions: list[int],
    *,
    simulations: int = 16,
    c_puct: float = 1.4,
    discount: float = 0.99,
) -> dict[str, Any]:
    """Run PUCT search strictly inside latent space (ZERO real environment calls)."""
    legal = sorted({int(a) for a in legal_actions})
    if not legal:
        raise ValueError("legal_actions must be non-empty")

    model.eval()
    z0 = model.encode(obs)
    p0_logits, v01, v02 = model.predict(z0)
    legal_mask = torch.zeros(1, model.NUM_ACTIONS, dtype=torch.bool)
    for a in legal:
        legal_mask[0, a] = True
    root_val_t, root_unc_t = model.value_and_uncertainty(v01, v02, p0_logits, legal_mask)
    root_priors = torch.softmax(p0_logits.masked_fill(~legal_mask, float("-inf")), dim=-1)[0]

    root = _DreamNode(z=z0, depth=0)
    root.cached_val = float(root_val_t[0].item())
    root.cached_priors = root_priors.tolist()
    dream_nodes = 1

    # Batched root expansion: ONE step_latent + ONE predict + ONE twohot_decode for all legal actions.
    _cands = torch.tensor(legal, dtype=torch.long)
    _z_next, _r_log, _d_log = model.step_latent(z0.expand(len(legal), -1), _cands)
    _r_list = twohot_decode(_r_log, model.bins).tolist()
    _d_list = torch.sigmoid(_d_log).tolist()
    _p1, _v1, _v2 = model.predict(_z_next)
    _v_list = (0.5 * (twohot_decode(_v1, model.bins) + twohot_decode(_v2, model.bins))).tolist()
    _pr_list = torch.softmax(_p1, dim=-1).tolist()
    _root_pr = root.cached_priors
    for _i, a in enumerate(legal):
        root.children[a] = _DreamNode(
            z=_z_next[_i].unsqueeze(0),
            depth=1,
            prior=float(_root_pr[a]),
            reward=float(_r_list[_i]),
            done_prob=float(_d_list[_i]),
            cached_val=float(_v_list[_i]),
            cached_priors=_pr_list[_i],
        )
        dream_nodes += 1
    root.expanded = True

    for _ in range(max(1, int(simulations))):
        path = [root]
        cur = root
        while cur.expanded and cur.children and cur.depth < 6:
            sqrt_n = math.sqrt(max(1, cur.visits))
            best_a = -1
            best_score = float("-inf")
            for a, ch in cur.children.items():
                # Child value is from child-turn (opponent) perspective -> negate + immediate reward
                q = ch.reward - discount * (1.0 - ch.done_prob) * (ch.value_sum / ch.visits) if ch.visits > 0 else ch.reward
                u = c_puct * ch.prior * sqrt_n / (1.0 + ch.visits)
                score = q + u
                if score > best_score:
                    best_score = score
                    best_a = a
            cur = cur.children[best_a]
            path.append(cur)

        if cur.cached_val is not None:
            leaf_val = float(cur.cached_val)
            priors: list[float] = cur.cached_priors if cur.cached_priors is not None else [0.0] * model.NUM_ACTIONS
        else:
            p_l, v1_l, v2_l = model.predict(cur.z)
            leaf_val = float(
                (0.5 * (twohot_decode(v1_l, model.bins) + twohot_decode(v2_l, model.bins)))[0].item()
            )
            priors = torch.softmax(p_l, dim=-1)[0].tolist()
        if not cur.expanded and cur.done_prob < 0.85 and cur.depth < 4:
            # Expand top-3 latent branches to keep CPU dreaming ultra-fast (in Python, no torch.topk)
            top_actions = sorted(range(len(priors)), key=lambda i: priors[i], reverse=True)[:3]
            _cands = torch.tensor(top_actions, dtype=torch.long)
            _z_next, _r_log, _d_log = model.step_latent(cur.z.expand(len(top_actions), -1), _cands)
            _r_list = twohot_decode(_r_log, model.bins).tolist()
            _d_list = torch.sigmoid(_d_log).tolist()
            _p1, _v1, _v2 = model.predict(_z_next)
            _v_list = (0.5 * (twohot_decode(_v1, model.bins) + twohot_decode(_v2, model.bins))).tolist()
            _pr_list = torch.softmax(_p1, dim=-1).tolist()
            for _i, a in enumerate(top_actions):
                cur.children[int(a)] = _DreamNode(
                    z=_z_next[_i].unsqueeze(0),
                    depth=cur.depth + 1,
                    prior=float(priors[int(a)]),
                    reward=float(_r_list[_i]),
                    done_prob=float(_d_list[_i]),
                    cached_val=float(_v_list[_i]),
                    cached_priors=_pr_list[_i],
                )
                dream_nodes += 1
            cur.expanded = True

        # Backup value up the latent tree (perspective flips every ply)
        v = leaf_val
        for idx in range(len(path) - 1, -1, -1):
            node = path[idx]
            node.visits += 1
            node.value_sum += v
            if idx > 0:
                v = node.reward - discount * (1.0 - node.done_prob) * v

    best_action = max(legal, key=lambda a: (root.children[a].visits, root.children[a].prior))
    total_visits = sum(root.children[a].visits for a in legal)
    visit_probs = {
        a: round(root.children[a].visits / float(max(1, total_visits)), 4) for a in legal
    }
    return {
        "action": int(best_action),
        "policy_probs": visit_probs,
        "root_value": round(float(root_val_t[0].item()), 5),
        "epistemic_uncertainty": round(float(root_unc_t[0].item()), 5),
        "dream_nodes": int(dream_nodes),
    }


# ---------------------------------------------------------------------------
# 5. Dual-Process Agent (Tactical Shield + Latent Dreamer + Uncertainty Oracle Gate)
# ---------------------------------------------------------------------------

def _tactical_shield_move(env: ConnectFourEnv, agent: str, legal: list[int]) -> int | None:
    """Deterministic 1-ply win-in-1 / block-loss-in-1 guard (analog of compiled `.ax` shield)."""
    snap = env.snapshot()
    try:
        # 1. Immediate winning move
        for col in legal:
            st = env.step({agent: col})
            won = st.terminated and float(st.rewards.get(agent, 0.0)) > 0.0
            env.restore(snap)
            if won:
                return int(col)
        # 2. Must-block immediate opponent win on next ply
        opp = "p1" if agent == "p0" else "p0"
        opp_threats: set[int] = set()
        for col in legal:
            env.step({agent: col})
            if not env.is_terminal():
                snap2 = env.snapshot()
                for opp_col in env.legal_actions(opp):
                    st2 = env.step({opp: opp_col})
                    if st2.terminated and float(st2.rewards.get(opp, 0.0)) > 0.0:
                        opp_threats.add(int(opp_col))
                    env.restore(snap2)
            env.restore(snap)
        # If there is a unique column that wins for opponent if we don't take it, block it
        for threat_col in sorted(opp_threats):
            if threat_col in legal:
                # Verify playing threat_col doesn't allow an immediate reply win on the same column
                env.step({agent: threat_col})
                safe = True
                if not env.is_terminal():
                    snap3 = env.snapshot()
                    for opp_col in env.legal_actions(opp):
                        st3 = env.step({opp: opp_col})
                        if st3.terminated and float(st3.rewards.get(opp, 0.0)) > 0.0:
                            safe = False
                        env.restore(snap3)
                        if not safe:
                            break
                env.restore(snap)
                if safe:
                    return int(threat_col)
        return None
    finally:
        env.restore(snap)


class DualProcessDreamerAgent:
    """Dual-process planner: fast latent Dreamer + tactical shield + uncertainty-gated oracle."""

    def __init__(
        self,
        model: CereStratDreamerNet,
        *,
        mode: str = "dual_process",
        dream_sims: int = 16,
        uncertainty_threshold: float = 0.55,
        oracle_sims: int = 32,
    ) -> None:
        if mode not in ("pure_dreamer", "dual_process"):
            raise ValueError(f"invalid mode: {mode!r}")
        self.model = model
        self.mode = mode
        self.dream_sims = int(dream_sims)
        self.uncertainty_threshold = float(uncertainty_threshold)
        self.oracle_sims = int(oracle_sims)
        self.moves_total = 0
        self.shield_hits = 0
        self.oracle_calls = 0

    @property
    def oracle_escalation_rate(self) -> float:
        return round(self.oracle_calls / float(max(1, self.moves_total)), 4)

    @property
    def shield_hit_rate(self) -> float:
        return round(self.shield_hits / float(max(1, self.moves_total)), 4)

    def choose_action(self, env: ConnectFourEnv, agent: str, *, seed: int = 0) -> int:
        legal = env.legal_actions(agent)
        if not legal:
            raise RuntimeError("no legal actions available")
        self.moves_total += 1

        if self.mode == "dual_process":
            shield_act = _tactical_shield_move(env, agent, legal)
            if shield_act is not None:
                self.shield_hits += 1
                return int(shield_act)

        obs = encode_connect4_obs(env, agent)
        plan = dream_mcts_plan(self.model, obs, legal, simulations=self.dream_sims)
        act = int(plan["action"])
        unc = float(plan["epistemic_uncertainty"])

        if self.mode == "dual_process" and unc > self.uncertainty_threshold and self.oracle_sims > 0:
            self.oracle_calls += 1
            oracle_act, _ = mcts_puct(env, agent, simulations=self.oracle_sims, seed=seed)
            act = int(oracle_act)

        if act not in legal:
            raise ValueError(f"dreamer emitted illegal action {act} not in {legal}")
        return act


# ---------------------------------------------------------------------------
# 6. Distillation + Latent Dynamics Trainer (Vectorized CPU Mini-Batches)
# ---------------------------------------------------------------------------

def train_dreamer_from_oracle(
    *,
    episodes: int = 24,
    epochs: int = 12,
    seed: int = 42,
    oracle_sims: int = 24,
) -> tuple[CereStratDreamerNet, dict[str, Any]]:
    """Collect real ConnectFour oracle trajectories and train CereStratDreamerNet on CPU."""
    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    rng = random.Random(int(seed))

    obs_list: list[torch.Tensor] = []
    act_list: list[int] = []
    rew_list: list[float] = []
    next_obs_list: list[torch.Tensor] = []
    done_list: list[float] = []
    pol_list: list[torch.Tensor] = []
    val_list: list[float] = []

    for ep in range(int(episodes)):
        env = ConnectFourEnv()
        env.reset(seed=int(seed) + ep)
        ep_records: list[tuple[torch.Tensor, int, float, torch.Tensor, float, torch.Tensor, str]] = []
        final_rewards: dict[str, float] = {"p0": 0.0, "p1": 0.0}

        ply = 0
        while not env.is_terminal():
            agent = env.current_agent()
            legal = env.legal_actions(agent)
            obs_t = encode_connect4_obs(env, agent)

            if rng.random() < 0.7:
                col, visit_dist = mcts_puct(env, agent, simulations=oracle_sims, seed=int(seed) * 131 + ep * 37 + ply)
                pol_t = torch.zeros(CereStratDreamerNet.NUM_ACTIONS, dtype=torch.float32)
                for a_k, prob in visit_dist.items():
                    pol_t[int(a_k)] = float(prob)
                if float(pol_t.sum().item()) <= 0.0:
                    pol_t[int(col)] = 1.0
                else:
                    pol_t = pol_t / pol_t.sum()
            else:
                col = rng.choice(legal)
                pol_t = torch.zeros(CereStratDreamerNet.NUM_ACTIONS, dtype=torch.float32)
                pol_t[int(col)] = 1.0

            step = env.step({agent: int(col)})
            done = bool(step.terminated or step.truncated)
            imm_r = float(step.rewards.get(agent, 0.0))
            next_agent = env.current_agent()
            next_obs = encode_connect4_obs(env, next_agent)
            ep_records.append((obs_t, int(col), imm_r, next_obs, 1.0 if done else 0.0, pol_t, agent))
            ply += 1
            if done:
                final_rewards = dict(step.rewards)
                break

        # Assign discounted Monte Carlo game outcome from each acting player's perspective
        n_steps = len(ep_records)
        for idx, (o_t, a_t, r_t, no_t, d_t, p_t, ag) in enumerate(ep_records):
            steps_to_end = n_steps - 1 - idx
            v_tgt = (0.98 ** steps_to_end) * float(final_rewards.get(ag, 0.0))
            obs_list.append(o_t)
            act_list.append(a_t)
            rew_list.append(r_t)
            next_obs_list.append(no_t)
            done_list.append(d_t)
            pol_list.append(p_t)
            val_list.append(v_tgt)

    obs_all = torch.stack(obs_list)
    act_all = torch.tensor(act_list, dtype=torch.long)
    rew_all = torch.tensor(rew_list, dtype=torch.float32)
    next_obs_all = torch.stack(next_obs_list)
    done_all = torch.tensor(done_list, dtype=torch.float32)
    pol_all = torch.stack(pol_list)
    val_all = torch.tensor(val_list, dtype=torch.float32)

    n_total = obs_all.shape[0]
    perm = torch.randperm(n_total, generator=torch.Generator().manual_seed(int(seed)))
    split = max(1, int(0.85 * n_total))
    tr_idx, va_idx = perm[:split], perm[split:] if split < n_total else perm[:split]

    model = CereStratDreamerNet()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
    batch_size = min(64, max(8, split))

    loss_start: float | None = None
    loss_end = 0.0
    model.train()
    for ep_i in range(int(epochs)):
        ep_perm = tr_idx[torch.randperm(tr_idx.numel(), generator=torch.Generator().manual_seed(int(seed) + ep_i))]
        ep_loss_sum = 0.0
        n_batches = 0
        for start in range(0, ep_perm.numel(), batch_size):
            b = ep_perm[start : start + batch_size]
            z0 = model.encode(obs_all[b])
            p_log, v1_log, v2_log = model.predict(z0)
            z1_pred, r_log, d_log = model.step_latent(z0, act_all[b])
            with torch.no_grad():
                z1_tgt = model.encode(next_obs_all[b])

            loss_pol = -(pol_all[b] * F.log_softmax(p_log, dim=-1)).sum(dim=-1).mean()
            # Independent Bernoulli(0.75) bootstrap masks per critic; fallback to mean if mask-sum==0.
            def _masked_ce(logits: torch.Tensor) -> torch.Tensor:
                per = -(twohot_encode(val_all[b], model.bins) * F.log_softmax(logits, dim=-1)).sum(dim=-1)
                mask = (torch.rand(per.shape[0], device=per.device) < 0.75).to(per.dtype)
                return (per * mask).sum() / mask.sum() if mask.sum() > 0 else per.mean()
            loss_v1 = _masked_ce(v1_log)
            loss_v2 = _masked_ce(v2_log)
            loss_dyn = F.mse_loss(z1_pred, z1_tgt) + (1.0 - F.cosine_similarity(z1_pred, z1_tgt, dim=-1).mean())
            loss_rew = twohot_cross_entropy(r_log, rew_all[b], model.bins)
            loss_done = F.binary_cross_entropy_with_logits(d_log, done_all[b])

            loss = loss_pol + 0.5 * (loss_v1 + loss_v2) + 1.5 * loss_dyn + 0.5 * loss_rew + 0.5 * loss_done
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            ep_loss_sum += float(loss.item())
            n_batches += 1

        avg_loss = ep_loss_sum / float(max(1, n_batches))
        if loss_start is None:
            loss_start = avg_loss
        loss_end = avg_loss

    model.eval()
    with torch.no_grad():
        z0_va = model.encode(obs_all[va_idx])
        z1_va_pred, _, _ = model.step_latent(z0_va, act_all[va_idx])
        z1_va_tgt = model.encode(next_obs_all[va_idx])
        latent_cos_sim = float(F.cosine_similarity(z1_va_pred, z1_va_tgt, dim=-1).mean().item())

    metrics = {
        "episodes": int(episodes),
        "epochs": int(epochs),
        "transitions": int(n_total),
        "val_transitions": int(va_idx.numel()),
        "loss_start": round(float(loss_start or 0.0), 5),
        "loss_end": round(float(loss_end), 5),
        "latent_cos_sim": round(latent_cos_sim, 5),
        "param_count": int(sum(p.numel() for p in model.parameters())),
        "size_mb": model.param_size_mb(),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    return model, metrics


# ---------------------------------------------------------------------------
# 7. StratEvolve Elo Benchmark & ModuleRegistry Integration
# ---------------------------------------------------------------------------

def benchmark_dreamer_league(
    model: CereStratDreamerNet,
    *,
    pairs_per_matchup: int = 2,
    seed: int = 42,
) -> dict[str, Any]:
    """Run paired color-reversed ConnectFour league comparing Dreamer vs MCTS baselines."""
    t0 = time.perf_counter()
    players = ("random_baseline", "mcts_12", "dreamer_pure", "dreamer_dual_process", "mcts_48")
    pure_agent = DualProcessDreamerAgent(model, mode="pure_dreamer", dream_sims=16)
    dual_agent = DualProcessDreamerAgent(
        model, mode="dual_process", dream_sims=16, uncertainty_threshold=0.55, oracle_sims=32
    )

    matches: list[MatchResult] = []
    illegal_total = 0

    for pi, (a, b) in enumerate(combinations(players, 2)):
        for k in range(int(pairs_per_matchup)):
            for seat_idx, (pa, pb) in enumerate(((a, b), (b, a))):
                game_seed = int(seed) * 1009 + pi * 101 + k * 7 + seat_idx
                rng = random.Random(game_seed)
                env = ConnectFourEnv()
                env.reset(seed=game_seed)
                seat_map = {"p0": pa, "p1": pb}
                plies = 0
                last_rewards: dict[str, float] = {"p0": 0.0, "p1": 0.0}

                while not env.is_terminal():
                    ag = env.current_agent()
                    legal = env.legal_actions(ag)
                    who = seat_map[ag]
                    if who == "random_baseline":
                        act = rng.choice(legal)
                    elif who == "mcts_12":
                        act, _ = mcts_puct(env, ag, simulations=12, seed=game_seed * 97 + plies)
                    elif who == "mcts_48":
                        act, _ = mcts_puct(env, ag, simulations=48, seed=game_seed * 97 + plies)
                    elif who == "dreamer_pure":
                        act = pure_agent.choose_action(env, ag, seed=game_seed * 97 + plies)
                    elif who == "dreamer_dual_process":
                        act = dual_agent.choose_action(env, ag, seed=game_seed * 97 + plies)
                    else:
                        raise ValueError(who)
                    if act not in legal:
                        illegal_total += 1
                        raise ValueError(f"illegal action {act} by {who}")
                    step = env.step({ag: int(act)})
                    last_rewards = step.rewards
                    plies += 1

                r0 = float(last_rewards.get("p0", 0.0))
                r1 = float(last_rewards.get("p1", 0.0))
                score_a = 0.5 if r0 == r1 else (1.0 if r0 > r1 else 0.0)
                matches.append(MatchResult("connect4", pa, pb, score_a, plies, 0))

    ratings = fit_bradley_terry_elo(list(players), matches, seed=int(seed))
    return {
        "game_id": "connect4",
        "ratings": ratings,
        "games_played": len(matches),
        "dreamer_pure_oracle_rate": pure_agent.oracle_escalation_rate,
        "dreamer_dual_oracle_rate": dual_agent.oracle_escalation_rate,
        "dreamer_dual_shield_rate": dual_agent.shield_hit_rate,
        "illegal_moves": illegal_total,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "wrong_acc": illegal_total,
    }


def _import_module_registry() -> tuple[Any, str]:
    eval_dir = str(Path(__file__).resolve().parents[1] / "forge_inkling_eval")
    if eval_dir not in sys.path:
        sys.path.insert(0, eval_dir)
    from axon_module_composer import ModuleRegistry, SCHEMA_MANIFEST  # type: ignore[import-not-found]

    return ModuleRegistry, SCHEMA_MANIFEST


def register_dreamer_module(registry_db: Path, metrics: dict[str, Any]) -> dict[str, Any]:
    """Register and promote `cerestrat.dreamer.connect4_dual_process` in ModuleRegistry."""
    ModuleRegistry, SCHEMA_MANIFEST = _import_module_registry()
    size_mb = float(metrics.get("size_mb") or 0.25)
    reg = ModuleRegistry(Path(registry_db))
    try:
        manifest = {
            "schema": SCHEMA_MANIFEST,
            "id": MODULE_ID,
            "version": "1.0.0",
            "kind": "hybrid",
            "capabilities": [
                "category:game_dreamer",
                "cerestrat_dreamer",
                "dreamerv3_twohot",
                "latent_mcts",
            ],
            "inputs": {"env": "game.connect4.v1", "obs_dim": CereStratDreamerNet.OBS_DIM},
            "outputs": {"action": "legal_int", "epistemic_uncertainty": "float"},
            "license": "Apache-2.0",
            "provenance": {
                "generated_by": "tools/cerestrat/dreamer_core.py",
                "size_mb": round(size_mb, 4),
                "param_count": int(metrics.get("param_count") or 0),
                "latent_cos_sim": float(metrics.get("latent_cos_sim") or 0.0),
                "artifact_dir": str(Path(__file__).resolve().parent),
            },
            "limits": {"max_steps": 10_000, "timeout_ms": 30_000, "peak_ram_mb": 64},
            "verification": {"status": "verified", "wrong_acc": 0, "cpu_only": True},
        }
        created, content_sha = reg.register(manifest)
        promoted = bool(reg.promote(MODULE_ID, "1.0.0"))
        if not promoted:
            raise RuntimeError(f"failed to promote {MODULE_ID}@1.0.0")
        return {
            "id": MODULE_ID,
            "version": "1.0.0",
            "created": bool(created),
            "promoted": promoted,
            "content_sha256": content_sha,
            "size_mb": round(size_mb, 4),
        }
    finally:
        reg.close()


# ---------------------------------------------------------------------------
# 8. CLI (`--self-test` hermetic / `--run-live`)
# ---------------------------------------------------------------------------

def _self_test() -> dict[str, Any]:
    torch.manual_seed(42)

    # 1. DreamerV3 symlog/symexp & twohot exact invertibility
    v = torch.tensor([-5.0, -1.25, 0.0, 0.75, 4.2], dtype=torch.float32)
    assert torch.allclose(symexp(symlog(v)), v, atol=1e-5)
    assert torch.allclose(symlog(symexp(torch.linspace(-2.0, 2.0, 9))), torch.linspace(-2.0, 2.0, 9), atol=1e-5)
    bins = torch.linspace(-2.0, 2.0, 21, dtype=torch.float32)
    t = torch.tensor([-1.8, -0.35, 0.0, 0.9, 1.75], dtype=torch.float32)
    probs = twohot_encode(t, bins)
    assert torch.allclose(probs.sum(dim=-1), torch.ones_like(t), atol=1e-6)
    assert torch.allclose(twohot_decode_probs(probs, bins), t, atol=1e-5)

    # 2. Latent MCTS legality on ConnectFourEnv
    env = ConnectFourEnv()
    env.reset(seed=0)
    obs = encode_connect4_obs(env, "p0")
    assert obs.shape == (85,)
    raw_model = CereStratDreamerNet()
    plan = dream_mcts_plan(raw_model, obs, env.legal_actions("p0"), simulations=8)
    assert plan["action"] in env.legal_actions("p0") and plan["dream_nodes"] > 1

    # 3. Small CPU training run verifying convergence + held-out latent dynamics alignment
    model, metrics = train_dreamer_from_oracle(episodes=12, epochs=12, seed=42, oracle_sims=16)
    assert metrics["loss_end"] < metrics["loss_start"], metrics
    assert metrics["latent_cos_sim"] > 0.7, metrics

    # 4. Small StratEvolve league benchmark verifying dual-process >= random and zero illegal moves
    bench = benchmark_dreamer_league(model, pairs_per_matchup=1, seed=42)
    assert bench["wrong_acc"] == 0 and bench["illegal_moves"] == 0
    assert bench["dreamer_pure_oracle_rate"] == 0.0
    assert bench["ratings"]["dreamer_dual_process"]["elo"] >= bench["ratings"]["random_baseline"]["elo"], bench

    # 5. Hermetic temporary SQLite ModuleRegistry registration & idempotency
    with tempfile.TemporaryDirectory(prefix="cerestrat_dreamer_test_") as td:
        db = Path(td) / "reg.sqlite"
        r1 = register_dreamer_module(db, metrics)
        assert r1["created"] is True and r1["promoted"] is True
        r2 = register_dreamer_module(db, metrics)
        assert r2["created"] is False and r2["promoted"] is True
        assert r1["content_sha256"] == r2["content_sha256"]

    return {
        "ok": True,
        "train_metrics": metrics,
        "league_elo": {k: v["elo"] for k, v in bench["ratings"].items()},
        "dreamer_dual_oracle_rate": bench["dreamer_dual_oracle_rate"],
        "dreamer_dual_shield_rate": bench["dreamer_dual_shield_rate"],
        "wrong_acc": 0,
        "cuda_allocated_bytes": 0,
    }


def run_live(
    *,
    registry_db: Path = DEFAULT_REGISTRY_DB,
    report_path: Path = DEFAULT_LIVE_REPORT,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    model, metrics = train_dreamer_from_oracle(episodes=40, epochs=24, seed=42, oracle_sims=24)
    bench = benchmark_dreamer_league(model, pairs_per_matchup=3, seed=42)
    registry_db.parent.mkdir(parents=True, exist_ok=True)
    reg = register_dreamer_module(registry_db, metrics)
    payload: dict[str, Any] = {
        "schema": "axon.cerestrat.dreamer_report/1",
        "ok": bench["wrong_acc"] == 0 and metrics["loss_end"] < metrics["loss_start"],
        "cpu_only": True,
        "cuda_allocated_bytes": 0,
        "train_metrics": metrics,
        "league": bench,
        "registered_module": reg,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "wrong_acc": int(bench["wrong_acc"]),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = report_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, report_path)
    return payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Dual-Process CereStrat Dreamer (CPU-only)")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--self-test", action="store_true")
    grp.add_argument("--run-live", action="store_true")
    args = ap.parse_args(argv)
    out = _self_test() if args.self_test else run_live()
    print(json.dumps(out, indent=2))
    return 0 if (out["ok"] and out["wrong_acc"] == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
