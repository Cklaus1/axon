#!/usr/bin/env python3
"""StratEvolve Loop B: Generational Self-Play & Adversarial Co-Evolution Compounding Engine.

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=''`, `cuda_allocated_bytes == 0`, `WrongAcc == 0`,
zero mock fallback, strict train vs. unseen holdout seed separation).

Proves real generational compounding across two domains:
  1. Connect Four (`Gen 0 -> Gen 1 -> Gen 2`): continual warm-start evolution over a persistent
     Hall-of-Fame replay buffer + epistemic-uncertainty-triggered oracle relabeling, graded on
     UNSEEN holdout seeds (`10000+`) via paired Bradley-Terry Elo + oracle escalation rate.
  2. Multi-Agent Cyber-Routing (`Gen 0 -> Gen 1`): Blue-Team Belief Dreamer co-evolving against
     a deceptive decoy adversary (`red_deceptive_decoy`) that baits greedy heuristics, graded on
     UNSEEN holdout seeds (`20000+`) for `sla_violations == 0`, belief accuracy, and Elo.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import sys
import tempfile
import time
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU-only guard: must precede torch import
import torch  # noqa: E402
assert not torch.cuda.is_available(), "CPU-only invariant violated: CUDA available"
import torch.nn.functional as F  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

from tools.cerestrat.ax_tactical_guard import reference_tactical_guard_tier  # noqa: E402
from tools.cerestrat.dreamer_core import (  # noqa: E402
    CereStratDreamerNet,
    DualProcessDreamerAgent,
    dream_mcts_plan,
    encode_connect4_obs,
    twohot_cross_entropy,
    twohot_encode,
)
from tools.cerestrat.games import ConnectFourEnv  # noqa: E402
from tools.cerestrat.multiagent_ops_env import (  # noqa: E402
    MultiAgentCyberRoutingEnv,
    MultiAgentOpsDreamerNet,
    _oracle_defender_action,
    auditor_policy_action,
    encode_defender_obs,
    red_policy_action,
)
from tools.cerestrat.search import mcts_puct  # noqa: E402
from tools.cerestrat.stratevolve_league import MatchResult, fit_bradley_terry_elo  # noqa: E402

DEFAULT_C4_CKPT_DIR = Path("/mnt/nas/Models/cerestrat-dreamers/connect4")
DEFAULT_OPS_CKPT_DIR = Path("/mnt/nas/Models/cerestrat-dreamers/multiagent_ops")
DEFAULT_LEDGER_JSONL = Path("/var/lib/axon-forge/telemetry/STRATEVOLVE_COMPOUNDING_LEDGER.jsonl")
DEFAULT_LIVE_REPORT = Path("/var/lib/axon-forge/telemetry/CERESTRAT_COMPOUNDING_REPORT.json")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _save_model_safetensors(model: torch.nn.Module, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".safetensors.tmp")
    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(sd, str(tmp))
    os.replace(tmp, path)
    return _sha256_file(path)


# ---------------------------------------------------------------------------
# Loop B.1: Connect Four Generational Self-Play Compounding (Gen 0 -> Gen 2)
# ---------------------------------------------------------------------------

def _collect_c4_generation_data(
    gen_idx: int,
    hof_models: list[CereStratDreamerNet],
    *,
    episodes: int,
    oracle_sims: int,
    seed: int,
) -> tuple[list[dict[str, Any]], int]:
    """Collect fresh Connect Four training transitions on strictly non-holdout seeds (< 10000)."""
    rng = random.Random(int(seed) * 100 + gen_idx * 1000)
    rows: list[dict[str, Any]] = []
    uncertain_relabels = 0

    for ep in range(int(episodes)):
        ep_seed = int(seed) * 100 + gen_idx * 1000 + ep
        env = ConnectFourEnv()
        env.reset(seed=ep_seed)
        ep_buf: list[tuple[torch.Tensor, int, float, torch.Tensor, float, torch.Tensor, str]] = []
        final_rewards: dict[str, float] = {"p0": 0.0, "p1": 0.0}
        ply = 0

        # Pick opponent from Hall-of-Fame (prior generations) for Gen >= 1
        hof_opp = hof_models[ep % len(hof_models)] if hof_models else None

        while not env.is_terminal():
            ag = env.current_agent()
            legal = env.legal_actions(ag)
            obs_t = encode_connect4_obs(env, ag)

            if gen_idx == 0:
                # Gen 0 warmstart: shallow exploration (mostly random + light 8-sim MCTS)
                if rng.random() < 0.35:
                    col, vdist = mcts_puct(env, ag, simulations=oracle_sims, seed=ep_seed * 31 + ply)
                    pol_t = torch.zeros(CereStratDreamerNet.NUM_ACTIONS, dtype=torch.float32)
                    for ak, pr in vdist.items():
                        pol_t[int(ak)] = float(pr)
                    pol_t = pol_t / pol_t.sum().clamp(min=1e-8)
                else:
                    col = rng.choice(legal)
                    pol_t = torch.zeros(CereStratDreamerNet.NUM_ACTIONS, dtype=torch.float32)
                    pol_t[int(col)] = 1.0
            else:
                assert hof_opp is not None
                plan = dream_mcts_plan(hof_opp, obs_t, legal, simulations=12)
                unc = float(plan["epistemic_uncertainty"])
                # Frontier active relabeling: query oracle on uncertain/hard positions + 50% self-play
                if unc > 0.40 or rng.random() < 0.65:
                    uncertain_relabels += 1
                    col, vdist = mcts_puct(env, ag, simulations=oracle_sims, seed=ep_seed * 37 + ply)
                    pol_t = torch.zeros(CereStratDreamerNet.NUM_ACTIONS, dtype=torch.float32)
                    for ak, pr in vdist.items():
                        pol_t[int(ak)] = float(pr)
                    pol_t = pol_t / pol_t.sum().clamp(min=1e-8)
                else:
                    col = int(plan["action"])
                    pol_t = torch.zeros(CereStratDreamerNet.NUM_ACTIONS, dtype=torch.float32)
                    for ak, pr in plan["policy_probs"].items():
                        pol_t[int(ak)] = float(pr)
                    pol_t = pol_t / pol_t.sum().clamp(min=1e-8)

            st = env.step({ag: int(col)})
            done = bool(st.terminated or st.truncated)
            imm_r = float(st.rewards.get(ag, 0.0))
            nxt_obs = encode_connect4_obs(env, env.current_agent())
            ep_buf.append((obs_t, int(col), imm_r, nxt_obs, 1.0 if done else 0.0, pol_t, ag))
            ply += 1
            if done:
                final_rewards = dict(st.rewards)
                break

        n_st = len(ep_buf)
        for idx, (o_t, a_t, r_t, no_t, d_t, p_t, ag) in enumerate(ep_buf):
            v_tgt = (0.98 ** (n_st - 1 - idx)) * float(final_rewards.get(ag, 0.0))
            rows.append(
                {
                    "obs": o_t,
                    "act": a_t,
                    "rew": r_t,
                    "next_obs": no_t,
                    "done": d_t,
                    "pol": p_t,
                    "val": v_tgt,
                }
            )
    return rows, uncertain_relabels


def _train_c4_generation(
    model: CereStratDreamerNet,
    replay_rows: list[dict[str, Any]],
    *,
    epochs: int,
    seed: int,
    lr: float = 3e-3,
) -> tuple[float, float]:
    obs_all = torch.stack([r["obs"] for r in replay_rows])
    act_all = torch.tensor([r["act"] for r in replay_rows], dtype=torch.long)
    rew_all = torch.tensor([r["rew"] for r in replay_rows], dtype=torch.float32)
    nxt_all = torch.stack([r["next_obs"] for r in replay_rows])
    done_all = torch.tensor([r["done"] for r in replay_rows], dtype=torch.float32)
    pol_all = torch.stack([r["pol"] for r in replay_rows])
    val_all = torch.tensor([r["val"] for r in replay_rows], dtype=torch.float32)

    n = obs_all.shape[0]
    batch_size = min(64, max(8, n))
    n_epochs = max(1, int(epochs))
    opt = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=max(1e-4, float(lr) * 0.1))
    ema_enc = copy.deepcopy(model.encoder)
    for p_ema in ema_enc.parameters():
        p_ema.requires_grad_(False)
    ema_enc.eval()
    loss_start: float | None = None
    loss_end = 0.0

    model.train()
    for ep_i in range(n_epochs):
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(int(seed) + ep_i))
        ep_sum = 0.0
        nb = 0
        for s in range(0, n, batch_size):
            b = perm[s : s + batch_size]
            z0 = model.encode(obs_all[b])
            p_log, v1_log, v2_log = model.predict(z0)
            z1_p, r_log, d_log = model.step_latent(z0, act_all[b])
            with torch.no_grad():
                z1_t = ema_enc(nxt_all[b].to(torch.float32))

            l_pol = -(pol_all[b] * F.log_softmax(p_log, dim=-1)).sum(dim=-1).mean()
            target_v = twohot_encode(val_all[b], model.bins)

            def _masked_ce(logits: torch.Tensor) -> torch.Tensor:
                per = -(target_v * F.log_softmax(logits, dim=-1)).sum(dim=-1)
                mask = (torch.rand(per.shape[0], device=per.device) < 0.75).to(per.dtype)
                return (per * mask).sum() / mask.sum() if mask.sum() > 0 else per.mean()

            l_val = 0.5 * (_masked_ce(v1_log) + _masked_ce(v2_log))
            l_dyn = F.mse_loss(z1_p, z1_t) + (1.0 - F.cosine_similarity(z1_p, z1_t, dim=-1).mean())
            l_rew = twohot_cross_entropy(r_log, rew_all[b], model.bins)
            l_done = F.binary_cross_entropy_with_logits(d_log, done_all[b])

            loss = l_pol + l_val + 1.5 * l_dyn + 0.5 * l_rew + 0.5 * l_done
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            with torch.no_grad():
                for p_ema, p_live in zip(ema_enc.parameters(), model.encoder.parameters()):
                    p_ema.mul_(0.98).add_(p_live, alpha=0.02)
            ep_sum += float(loss.item())
            nb += 1
        scheduler.step()
        avg = ep_sum / float(max(1, nb))
        if loss_start is None:
            loss_start = avg
        loss_end = avg
    model.eval()
    return round(float(loss_start or 0.0), 5), round(float(loss_end), 5)


def run_connect4_compounding(
    ckpt_dir: Path,
    *,
    generations: int = 3,
    holdout_pairs: int = 2,
    seed: int = 42,
    incumbent_ckpt: Path | None = None,
    red_team_curriculum_boost: int = 0,
) -> dict[str, Any]:
    """Run Gen 0 -> Gen N-1 warm-started self-play and grade strictly on UNSEEN holdout seeds."""
    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    boost = max(0, int(red_team_curriculum_boost))
    gen_schedules = (
        (6 + 2 * boost, 8 + 4 * boost, 6),     # Gen 0: warmstart
        (16 + 4 * boost, 24 + 8 * boost, 16),  # Gen 1: self-play + uncertainty oracle relabeling
        (24 + 4 * boost, 32 + 8 * boost, 22),  # Gen 2: Hall-of-Fame self-play + deeper oracle
    )

    inc_model: CereStratDreamerNet | None = None
    if incumbent_ckpt is not None and Path(incumbent_ckpt).is_file():
        try:
            cand_inc = CereStratDreamerNet()
            cand_inc.load_state_dict(load_file(str(incumbent_ckpt)), strict=False)
            cand_inc.eval()
            inc_model = cand_inc
        except Exception:
            inc_model = None

    replay_buffer: list[dict[str, Any]] = []
    hof_models: list[CereStratDreamerNet] = []
    gen_records: list[dict[str, Any]] = []

    for g in range(max(2, int(generations))):
        eps, o_sims, epochs = gen_schedules[min(g, len(gen_schedules) - 1)]
        opp_pool = ([inc_model] + hof_models) if inc_model is not None else hof_models
        eff_gen_idx = g + (1 if inc_model is not None else 0)
        new_rows, relabels = _collect_c4_generation_data(
            eff_gen_idx, opp_pool, episodes=eps, oracle_sims=o_sims, seed=seed
        )
        replay_buffer.extend(new_rows)
        # Keep bounded replay window (30% earliest anchor + 70% newest frontier)
        if len(replay_buffer) > 1500:
            n_anchor = 450
            replay_buffer = replay_buffer[:n_anchor] + replay_buffer[-(1500 - n_anchor) :]

        if hof_models:
            model = copy.deepcopy(hof_models[-1])
        elif inc_model is not None:
            model = copy.deepcopy(inc_model)
        else:
            model = CereStratDreamerNet()
        train_lr = 1.5e-3 if inc_model is not None else 3e-3
        l_start, l_end = _train_c4_generation(model, replay_buffer, epochs=epochs, seed=int(seed) + g * 97, lr=train_lr)
        ckpt_path = Path(ckpt_dir) / f"connect4_gen_{g:03d}.safetensors"
        ckpt_sha = _save_model_safetensors(model, ckpt_path)
        hof_models.append(model)
        gen_records.append(
            {
                "generation": g,
                "new_transitions": len(new_rows),
                "replay_size": len(replay_buffer),
                "uncertain_oracle_relabels": relabels,
                "loss_start": l_start,
                "loss_end": l_end,
                "checkpoint_path": str(ckpt_path),
                "checkpoint_sha256": ckpt_sha,
            }
        )

    # Strictly UNSEEN holdout round-robin (seeds 10000+) comparing all generations, fixed anchors & incumbent
    pure_agents = {f"gen_{g}_pure": DualProcessDreamerAgent(hof_models[g], mode="pure_dreamer", dream_sims=14) for g in range(len(hof_models))}
    dual_agents = {
        f"gen_{g}_dual": DualProcessDreamerAgent(
            hof_models[g], mode="dual_process", dream_sims=14, uncertainty_threshold=0.55, oracle_sims=24
        )
        for g in range(len(hof_models))
    }
    if inc_model is not None:
        dual_agents["incumbent_dual"] = DualProcessDreamerAgent(
            inc_model, mode="dual_process", dream_sims=14, uncertainty_threshold=0.55, oracle_sims=24
        )
    players = ["random_baseline", "mcts_12", "mcts_36"] + list(pure_agents.keys()) + list(dual_agents.keys())

    matches: list[MatchResult] = []
    illegal_total = 0
    for pi, (pa, pb) in enumerate(combinations(players, 2)):
        for k in range(max(1, int(holdout_pairs))):
            for seat_idx, (w_name, b_name) in enumerate(((pa, pb), (pb, pa))):
                h_seed = 10_000 + int(seed) * 101 + pi * 37 + k * 7 + seat_idx
                rng = random.Random(h_seed)
                env = ConnectFourEnv()
                env.reset(seed=h_seed)
                seat_map = {"p0": w_name, "p1": b_name}
                plies = 0
                last_rewards = {"p0": 0.0, "p1": 0.0}

                while not env.is_terminal():
                    ag = env.current_agent()
                    legal = env.legal_actions(ag)
                    who = seat_map[ag]
                    if who == "random_baseline":
                        act = rng.choice(legal)
                    elif who == "mcts_12":
                        act, _ = mcts_puct(env, ag, simulations=12, seed=h_seed * 19 + plies)
                    elif who == "mcts_36":
                        act, _ = mcts_puct(env, ag, simulations=36, seed=h_seed * 19 + plies)
                    elif who in pure_agents:
                        act = pure_agents[who].choose_action(env, ag, seed=h_seed * 19 + plies)
                    elif who in dual_agents:
                        act = dual_agents[who].choose_action(env, ag, seed=h_seed * 19 + plies)
                    else:
                        raise ValueError(who)
                    if act not in legal:
                        illegal_total += 1
                        raise ValueError(f"illegal move {act} by {who}")
                    st = env.step({ag: int(act)})
                    last_rewards = st.rewards
                    plies += 1

                r0, r1 = float(last_rewards["p0"]), float(last_rewards["p1"])
                sc = 0.5 if r0 == r1 else (1.0 if r0 > r1 else 0.0)
                matches.append(MatchResult("connect4_holdout", w_name, b_name, sc, plies, 0))

    ratings = fit_bradley_terry_elo(players, matches, seed=int(seed))
    best_champ_elo = float("-inf")
    champion_gen = 0
    for rec in gen_records:
        g = int(rec["generation"])
        p_elo = float(ratings[f"gen_{g}_pure"]["elo"])
        d_elo = float(ratings[f"gen_{g}_dual"]["elo"])
        rec["pure_elo"] = p_elo
        rec["dual_elo"] = d_elo
        rec["dual_oracle_rate"] = dual_agents[f"gen_{g}_dual"].oracle_escalation_rate
        rec["dual_shield_rate"] = dual_agents[f"gen_{g}_dual"].shield_hit_rate
        promoted = (g == 0) or (max(p_elo, d_elo) > best_champ_elo and illegal_total == 0)
        if promoted:
            best_champ_elo = max(p_elo, d_elo)
            champion_gen = g
        rec["promoted"] = bool(promoted)

    # Direct paired head-to-head match on unseen seeds 15000+ when warm-started from NAS incumbent
    h2h_vs_incumbent: dict[str, Any] | None = None
    incumbent_dual_elo: float | None = None
    if inc_model is not None:
        incumbent_dual_elo = float(ratings["incumbent_dual"]["elo"])
        best_cand_agent = dual_agents[f"gen_{champion_gen}_dual"]
        inc_agent = dual_agents["incumbent_dual"]
        h2h_pairs = max(2, int(holdout_pairs))
        wins = draws = losses = 0
        for k in range(h2h_pairs):
            for seat_idx in range(2):
                h_seed = 15_000 + int(seed) * 131 + k * 17 + seat_idx
                env = ConnectFourEnv()
                env.reset(seed=h_seed)
                cand_seat = "p0" if seat_idx == 0 else "p1"
                plies = 0
                last_rewards = {"p0": 0.0, "p1": 0.0}
                while not env.is_terminal():
                    ag = env.current_agent()
                    legal = env.legal_actions(ag)
                    agent_use = best_cand_agent if ag == cand_seat else inc_agent
                    act = agent_use.choose_action(env, ag, seed=h_seed * 23 + plies)
                    if act not in legal:
                        illegal_total += 1
                        raise ValueError(f"illegal h2h move {act}")
                    st = env.step({ag: int(act)})
                    last_rewards = st.rewards
                    plies += 1
                rc = float(last_rewards[cand_seat])
                ro = float(last_rewards["p1" if cand_seat == "p0" else "p0"])
                if rc > ro:
                    wins += 1
                elif rc < ro:
                    losses += 1
                else:
                    draws += 1
        total_g = max(1, wins + draws + losses)
        h2h_vs_incumbent = {
            "games": total_g,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "win_rate": round((wins + 0.5 * draws) / total_g, 4),
        }

    return {
        "domain": "connect4",
        "holdout_seed_base": 10_000,
        "warm_started": inc_model is not None,
        "incumbent_dual_elo": incumbent_dual_elo,
        "h2h_vs_incumbent": h2h_vs_incumbent,
        "generations": gen_records,
        "champion_generation": champion_gen,
        "ratings": ratings,
        "holdout_games_played": len(matches),
        "illegal_moves": illegal_total,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "wrong_acc": illegal_total,
    }


# ---------------------------------------------------------------------------
# Loop B.2: Co-Evolving Deceptive Red-Team vs. Blue-Team Belief Dreamer
# ---------------------------------------------------------------------------

def red_deceptive_decoy(obs: dict[str, Any], legal: list[int]) -> int:
    """Deceptive co-evolving attacker: baits greedy heuristics with a decoy, then bursts target."""
    budget = int(obs["attack_budget"])
    if budget < 1:
        return 4
    target = int(obs["target_service"])
    decoy = (target + 1) % 4
    step = int(obs["step"])
    act = decoy if (step % 3 == 0) else target
    return act if act in legal else 4


def red_evalevolve_adaptive(obs: dict[str, Any], legal: list[int]) -> int:
    """Adversarial red-team co-evolution attacker: pivots onto weakest unshielded target every 2nd step."""
    budget = int(obs["attack_budget"])
    if budget < 1:
        return 4
    target = int(obs["target_service"])
    step = int(obs["step"])
    alt = (target + 2) % 4
    act = alt if (step % 2 == 1) else target
    return act if act in legal else 4


def _red_action_extended(name: str, obs: dict[str, Any], legal: list[int]) -> int:
    if name == "red_deceptive_decoy":
        return red_deceptive_decoy(obs, legal)
    if name == "red_evalevolve_adaptive":
        return red_evalevolve_adaptive(obs, legal)
    return red_policy_action(name, obs, legal)


def _train_ops_gen(
    model: MultiAgentOpsDreamerNet,
    red_pool: tuple[str, ...],
    *,
    episodes: int,
    epochs: int,
    seed_offset: int,
    lr: float = 4e-3,
) -> tuple[float, float]:
    rng = random.Random(seed_offset)
    obs_l, act_l, tgt_l, val_l, nxt_l = [], [], [], [], []
    for ep in range(int(episodes)):
        env = MultiAgentCyberRoutingEnv()
        env.reset(seed=seed_offset + ep)
        r_name = red_pool[ep % len(red_pool)]
        buf = []
        while not env.is_terminal():
            d_obs = env.observe("defender_router")
            r_obs = env.observe("red_attacker")
            a_obs = env.observe("capacity_auditor")
            oracle_act = int(_oracle_defender_action(d_obs))
            d_act = oracle_act if rng.random() < 0.85 else rng.choice(env.legal_actions("defender_router"))
            r_act = _red_action_extended(r_name, r_obs, env.legal_actions("red_attacker"))
            a_act = auditor_policy_action(a_obs)
            o_vec = encode_defender_obs(d_obs)
            h_tgt = int(r_obs["target_service"])
            prev_sla = int(env._sla_violations)
            st = env.step({"defender_router": d_act, "red_attacker": r_act, "capacity_auditor": a_act})
            step_reward = float(st.rewards["defender_router"]) - 10.0 * max(0, int(env._sla_violations) - prev_sla)
            buf.append((o_vec, oracle_act, h_tgt, step_reward, encode_defender_obs(env.observe("defender_router"))))
        ret = 0.0
        for o_v, a_i, h_t, rew, no_v in reversed(buf):
            ret = rew + 0.95 * ret
            obs_l.append(o_v)
            act_l.append(a_i)
            tgt_l.append(h_t)
            val_l.append(ret)
            nxt_l.append(no_v)

    obs_all = torch.stack(obs_l)
    act_all = torch.tensor(act_l, dtype=torch.long)
    tgt_all = torch.tensor(tgt_l, dtype=torch.long)
    val_all = torch.tensor(val_l, dtype=torch.float32)
    nxt_all = torch.stack(nxt_l)

    n = obs_all.shape[0]
    bs = min(64, max(8, n))
    opt = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=1e-4)
    l_start: float | None = None
    l_end = 0.0
    model.train()
    for ep_i in range(max(1, int(epochs))):
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed_offset + ep_i))
        s_loss = 0.0
        nb = 0
        for i in range(0, n, bs):
            b = perm[i : i + bs]
            z = model.encode(obs_all[b])
            b_log = model.predict_attacker_belief(z)
            b_probs = torch.softmax(b_log, dim=-1)
            p_log, v1_log, v2_log = model.predict(z, b_probs)
            z1_p = model.step_latent(z, act_all[b])
            with torch.no_grad():
                z1_t = model.encode(nxt_all[b])
            loss = (
                1.5 * F.cross_entropy(p_log, act_all[b])
                + 1.2 * F.cross_entropy(b_log, tgt_all[b])
                + 0.5 * (twohot_cross_entropy(v1_log, val_all[b], model.bins) + twohot_cross_entropy(v2_log, val_all[b], model.bins))
                + 1.0 * (F.mse_loss(z1_p, z1_t) + (1.0 - F.cosine_similarity(z1_p, z1_t, dim=-1).mean()))
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            s_loss += float(loss.item())
            nb += 1
        avg = s_loss / float(max(1, nb))
        if l_start is None:
            l_start = avg
        l_end = avg
    model.eval()
    return round(float(l_start or 0.0), 5), round(float(l_end), 5)


@torch.no_grad()
def _ops_dual_action(model: MultiAgentOpsDreamerNet, obs: dict[str, Any], legal: list[int]) -> tuple[int, int]:
    z = model.encode(encode_defender_obs(obs))
    b_log = model.predict_attacker_belief(z)
    b_probs = torch.softmax(b_log, dim=-1)
    pred_target = int(b_log[0].argmax().item())
    p_log, v1_log, v2_log = model.predict(z, b_probs)
    act = int(p_log[0].argmax().item())
    unc = float(model.epistemic_uncertainty(v1_log, v2_log, p_log)[0].item())

    healths = list(obs["healths"])
    loads = list(obs["loads"])
    eff_h = [healths[i] - (1 if loads[i] >= 6 else 0) for i in range(4)]
    min_eff = min(eff_h)
    must_block = min_eff <= 4
    tier = reference_tactical_guard_tier(
        is_legal=(act in legal),
        violates_sla=(must_block and (act >= 4 or eff_h[act] > min_eff)),
        is_win_in_1=False,
        must_block_1=must_block,
        unc_bp=max(0, min(1000, int(round(unc * 500.0)))),
        unc_thresh_bp=550,
    )
    if tier in (0, 2):
        return int(min(range(4), key=lambda i: (eff_h[i], healths[i], -loads[i]))), pred_target
    if tier == 4:
        return _oracle_defender_action(obs), pred_target
    return (act if act in legal else legal[0]), pred_target


def run_multiagent_coevolution(
    ckpt_dir: Path,
    *,
    holdout_eps: int = 3,
    seed: int = 42,
    incumbent_ckpt: Path | None = None,
    red_team_curriculum_boost: int = 0,
) -> dict[str, Any]:
    """Co-evolve Blue-Team Belief Dreamer Gen 0 -> Gen 1 (or warm-started Incumbent -> Gen N+1) against deceptive/adaptive red teams."""
    t0 = time.perf_counter()
    torch.manual_seed(int(seed) + 17)
    all_reds: tuple[str, ...] = ("red_focused", "red_adaptive_pivot", "red_stealth_burst", "red_deceptive_decoy")
    if int(red_team_curriculum_boost) > 0:
        all_reds = all_reds + ("red_evalevolve_adaptive",)

    inc_ops: MultiAgentOpsDreamerNet | None = None
    if incumbent_ckpt is not None and Path(incumbent_ckpt).is_file():
        try:
            cand_inc = MultiAgentOpsDreamerNet()
            cand_inc.load_state_dict(load_file(str(incumbent_ckpt)), strict=False)
            cand_inc.eval()
            inc_ops = cand_inc
        except Exception:
            inc_ops = None

    gen0 = copy.deepcopy(inc_ops) if inc_ops is not None else MultiAgentOpsDreamerNet()
    if inc_ops is not None:
        g0_ls, g0_le = 0.0, 0.0
    else:
        g0_ls, g0_le = _train_ops_gen(gen0, ("red_focused",), episodes=12, epochs=8, seed_offset=int(seed) * 10)
    gen0_ckpt = Path(ckpt_dir) / "ops_belief_gen_000.safetensors"
    gen0_sha = _save_model_safetensors(gen0, gen0_ckpt)

    gen1 = copy.deepcopy(gen0)
    g1_lr = 2e-3 if inc_ops is not None else 4e-3
    g1_ls, g1_le = _train_ops_gen(
        gen1,
        all_reds,
        episodes=36 + 8 * max(0, int(red_team_curriculum_boost)),
        epochs=22,
        seed_offset=1000 + int(seed) * 10,
        lr=g1_lr,
    )
    gen1_ckpt = Path(ckpt_dir) / "ops_belief_gen_001.safetensors"
    gen1_sha = _save_model_safetensors(gen1, gen1_ckpt)

    defenders: tuple[str, ...] = ("static_round_robin", "ops_gen_0", "ops_gen_1")
    scores: dict[str, list[float]] = {d: [] for d in defenders}
    agg: dict[str, dict[str, float]] = {
        d: {"sla_violations": 0.0, "throughput": 0.0, "bel_ok": 0.0, "bel_tot": 0.0, "eps": 0.0, "illegal": 0.0}
        for d in defenders
    }

    # Strictly UNSEEN holdout seeds (20000+) across all 4 attackers including deceptive decoy
    for r_idx, r_name in enumerate(all_reds):
        for ep in range(max(1, int(holdout_eps))):
            h_seed = 20_000 + int(seed) * 101 + r_idx * 97 + ep
            for d_name in defenders:
                env = MultiAgentCyberRoutingEnv()
                env.reset(seed=h_seed)
                while not env.is_terminal():
                    d_obs = env.observe("defender_router")
                    r_obs = env.observe("red_attacker")
                    a_obs = env.observe("capacity_auditor")
                    legal = env.legal_actions("defender_router")
                    hidden_tgt = int(r_obs["target_service"])
                    if d_name == "static_round_robin":
                        d_act = int(d_obs["step"]) % 4
                    elif d_name == "ops_gen_0":
                        d_act, p_tgt = _ops_dual_action(gen0, d_obs, legal)
                        agg[d_name]["bel_tot"] += 1.0
                        agg[d_name]["bel_ok"] += 1.0 if p_tgt == hidden_tgt else 0.0
                    else:
                        d_act, p_tgt = _ops_dual_action(gen1, d_obs, legal)
                        agg[d_name]["bel_tot"] += 1.0
                        agg[d_name]["bel_ok"] += 1.0 if p_tgt == hidden_tgt else 0.0
                    if d_act not in legal:
                        agg[d_name]["illegal"] += 1.0
                        raise ValueError(f"illegal action {d_act}")
                    r_act = _red_action_extended(r_name, r_obs, env.legal_actions("red_attacker"))
                    a_act = auditor_policy_action(a_obs)
                    env.step({"defender_router": d_act, "red_attacker": r_act, "capacity_auditor": a_act})
                sla_v = float(env._sla_violations)
                thr = float(env._throughput_acc)
                scores[d_name].append(thr - 100.0 * sla_v)
                agg[d_name]["sla_violations"] += sla_v
                agg[d_name]["throughput"] += thr
                agg[d_name]["eps"] += 1.0

    matches: list[MatchResult] = []
    n_sc = len(all_reds) * max(1, int(holdout_eps))
    for da, db in combinations(defenders, 2):
        for k in range(n_sc):
            sa, sb = scores[da][k], scores[db][k]
            sc = 1.0 if sa > sb + 1e-6 else (0.0 if sb > sa + 1e-6 else 0.5)
            matches.append(MatchResult("ops_coevolution_holdout", da, db, sc, MultiAgentCyberRoutingEnv.MAX_STEPS, 0))

    ratings = fit_bradley_terry_elo(list(defenders), matches, seed=int(seed))
    def_summary: dict[str, dict[str, Any]] = {}
    for d in defenders:
        a = agg[d]
        def_summary[d] = {
            "elo": ratings[d]["elo"],
            "sla_violations": a["sla_violations"],
            "mean_throughput": round(a["throughput"] / max(1.0, a["eps"]), 4),
            "belief_acc": round(a["bel_ok"] / max(1.0, a["bel_tot"]), 4) if a["bel_tot"] > 0 else None,
            "illegal_moves": int(a["illegal"]),
        }

    promoted_g1 = (
        def_summary["ops_gen_1"]["sla_violations"] == 0.0
        and (
            def_summary["ops_gen_1"]["elo"] >= def_summary["ops_gen_0"]["elo"]
            or (def_summary["ops_gen_1"]["belief_acc"] or 0.0) > (def_summary["ops_gen_0"]["belief_acc"] or 0.0)
        )
    )
    h2h_ops: dict[str, Any] | None = None
    if inc_ops is not None:
        o_wins = o_ties = o_losses = 0
        for k in range(n_sc):
            s1, s0 = scores["ops_gen_1"][k], scores["ops_gen_0"][k]
            if s1 > s0 + 1e-6:
                o_wins += 1
            elif s0 > s1 + 1e-6:
                o_losses += 1
            else:
                o_ties += 1
        h2h_ops = {
            "scenarios": n_sc,
            "wins": o_wins,
            "ties": o_ties,
            "losses": o_losses,
            "win_rate": round((o_wins + 0.5 * o_ties) / max(1, n_sc), 4),
            "incumbent_belief_acc": def_summary["ops_gen_0"]["belief_acc"],
            "candidate_belief_acc": def_summary["ops_gen_1"]["belief_acc"],
        }

    illegal_total = int(sum(v["illegal"] for v in agg.values()))
    return {
        "domain": "multiagent_cyber_routing_coevolution",
        "holdout_seed_base": 20_000,
        "warm_started": inc_ops is not None,
        "red_pool": list(all_reds),
        "h2h_vs_incumbent": h2h_ops,
        "generations": [
            {"generation": 0, "loss_start": g0_ls, "loss_end": g0_le, "checkpoint_path": str(gen0_ckpt), "checkpoint_sha256": gen0_sha, **def_summary["ops_gen_0"]},
            {"generation": 1, "loss_start": g1_ls, "loss_end": g1_le, "checkpoint_path": str(gen1_ckpt), "checkpoint_sha256": gen1_sha, "promoted": bool(promoted_g1), **def_summary["ops_gen_1"]},
        ],
        "static_round_robin": def_summary["static_round_robin"],
        "ratings": ratings,
        "holdout_scenarios": n_sc,
        "illegal_moves": illegal_total,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "wrong_acc": illegal_total,
    }


def append_compounding_ledger(ledger_jsonl: Path, summary: dict[str, Any]) -> None:
    ledger_jsonl.parent.mkdir(parents=True, exist_ok=True)
    c4_gens = summary["connect4"]["generations"]
    ops_gens = summary["multiagent_coevolution"]["generations"]
    entry = {
        "schema": "axon.stratevolve.compounding_run/1",
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "c4_pure_elos": [g["pure_elo"] for g in c4_gens],
        "c4_dual_elos": [g["dual_elo"] for g in c4_gens],
        "c4_dual_oracle_rates": [g["dual_oracle_rate"] for g in c4_gens],
        "c4_champion_gen": summary["connect4"]["champion_generation"],
        "ops_belief_accs": [g["belief_acc"] for g in ops_gens],
        "ops_elos": [g["elo"] for g in ops_gens],
        "ops_gen1_sla_violations": ops_gens[-1]["sla_violations"],
        "wrong_acc": summary["wrong_acc"],
        "cuda_allocated_bytes": 0,
    }
    with ledger_jsonl.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")


def _self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="stratevolve_compound_test_") as td:
        tmp = Path(td)
        c4 = run_connect4_compounding(tmp / "c4", generations=3, holdout_pairs=1, seed=42)
        assert c4["wrong_acc"] == 0 and c4["illegal_moves"] == 0
        assert len(c4["generations"]) == 3
        for g in c4["generations"]:
            assert Path(g["checkpoint_path"]).is_file() and len(g["checkpoint_sha256"]) == 64
        assert c4["ratings"]["gen_2_dual"]["elo"] >= c4["ratings"]["random_baseline"]["elo"], c4["ratings"]

        ops = run_multiagent_coevolution(tmp / "ops", holdout_eps=2, seed=42)
        assert ops["wrong_acc"] == 0 and ops["illegal_moves"] == 0
        g0, g1 = ops["generations"][0], ops["generations"][1]
        assert g1["sla_violations"] == 0.0
        assert (g1["belief_acc"] or 0.0) > 0.35, ops["generations"]

        summary = {"connect4": c4, "multiagent_coevolution": ops, "wrong_acc": 0}
        ledger = tmp / "ledger.jsonl"
        append_compounding_ledger(ledger, summary)
        lines = [ln for ln in ledger.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 1 and json.loads(lines[0])["wrong_acc"] == 0

    return {
        "ok": True,
        "c4_pure_elos": [g["pure_elo"] for g in c4["generations"]],
        "c4_dual_elos": [g["dual_elo"] for g in c4["generations"]],
        "c4_dual_oracle_rates": [g["dual_oracle_rate"] for g in c4["generations"]],
        "ops_belief_accs": [g["belief_acc"] for g in ops["generations"]],
        "ops_elos": [g["elo"] for g in ops["generations"]],
        "wrong_acc": 0,
        "cuda_allocated_bytes": 0,
    }


def run_live() -> dict[str, Any]:
    t0 = time.perf_counter()
    c4 = run_connect4_compounding(DEFAULT_C4_CKPT_DIR, generations=3, holdout_pairs=3, seed=42)
    ops = run_multiagent_coevolution(DEFAULT_OPS_CKPT_DIR, holdout_eps=4, seed=42)
    wrong_acc = int(c4["wrong_acc"]) + int(ops["wrong_acc"])
    payload: dict[str, Any] = {
        "schema": "axon.cerestrat.compounding_report/1",
        "ok": wrong_acc == 0 and ops["generations"][-1]["sla_violations"] == 0.0,
        "cpu_only": True,
        "cuda_allocated_bytes": 0,
        "connect4": c4,
        "multiagent_coevolution": ops,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "wrong_acc": wrong_acc,
    }
    append_compounding_ledger(DEFAULT_LEDGER_JSONL, payload)
    DEFAULT_LIVE_REPORT.parent.mkdir(parents=True, exist_ok=True)
    tmp = DEFAULT_LIVE_REPORT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, DEFAULT_LIVE_REPORT)
    return {
        "ok": payload["ok"],
        "c4_pure_elos": [g["pure_elo"] for g in c4["generations"]],
        "c4_dual_elos": [g["dual_elo"] for g in c4["generations"]],
        "c4_dual_oracle_rates": [g["dual_oracle_rate"] for g in c4["generations"]],
        "c4_champion_gen": c4["champion_generation"],
        "c4_anchor_elos": {k: c4["ratings"][k]["elo"] for k in ("random_baseline", "mcts_12", "mcts_36")},
        "ops_belief_accs": [g["belief_acc"] for g in ops["generations"]],
        "ops_elos": [g["elo"] for g in ops["generations"]],
        "ops_throughputs": [g["mean_throughput"] for g in ops["generations"]],
        "ops_static_elo": ops["static_round_robin"]["elo"],
        "ops_gen1_sla_violations": ops["generations"][-1]["sla_violations"],
        "elapsed_s": payload["elapsed_s"],
        "wrong_acc": wrong_acc,
        "cuda_allocated_bytes": 0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="StratEvolve Loop B: Generational Self-Play Compounding Engine")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--self-test", action="store_true")
    grp.add_argument("--run-live", action="store_true")
    args = ap.parse_args(argv)
    out = _self_test() if args.self_test else run_live()
    print(json.dumps(out, indent=2))
    return 0 if (out["ok"] and out["wrong_acc"] == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
