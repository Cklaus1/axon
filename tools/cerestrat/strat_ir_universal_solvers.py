#!/usr/bin/env python3
"""StratIR Option B: Universal Game-Class Pack (DCFR/CFR+, Public-Belief ReBeL, General-Sum CCE & Auto-Router).

Clean-room Apache-2.0. Extends StratIR beyond 2-player perfect-information games to cover ALL
strategic game classes:
  1. Imperfect-Info Extensive-Form Games: Discounted CFR (DCFR/CFR+) + Exact Infoset Best-Response
     NashConv verifier (Kuhn Poker & full 2-round Leduc Poker).
  2. Partial-Info POMDPs: Public-Belief-State ReBeL (Exact Bayesian Belief Filter + Blackwell GPU
     BeliefValueNet + belief-simplex lookahead on PartialInfoOpsPOMDP).
  3. N-Player General-Sum Games: Regret-Matching Coarse Correlated Equilibrium (CCE) solver with
     deterministic hard safety constraint shielding (3-player SaaS Pricing & Capacity War).
  4. Universal StratIR Auto-Dispatch Meta-Router (`classify_and_route_game_ir`).
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import sys
import tempfile
import time
from abc import ABC, abstractmethod
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "tools" / "forge_inkling_eval")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from axon_module_composer import ModuleRegistry  # noqa: E402
from tools.cerestrat.strat_ir_gpu_engine import TELEMETRY_DIR, select_device  # noqa: E402

SCHEMA = "axon.cerestrat.strat_ir_universal_solvers/1"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# 1. Compiled Imperfect-Information DCFR / CFR+ + Exact Infoset NashConv
# ---------------------------------------------------------------------------


class ImperfectInfoGame(ABC):
    name: str

    @abstractmethod
    def initial_state(self) -> Any: ...

    @abstractmethod
    def is_terminal(self, state: Any) -> bool: ...

    @abstractmethod
    def terminal_payoff(self, state: Any) -> float: ...

    @abstractmethod
    def is_chance(self, state: Any) -> bool: ...

    @abstractmethod
    def chance_outcomes(self, state: Any) -> list[tuple[Any, float]]: ...

    @abstractmethod
    def current_player(self, state: Any) -> int: ...

    @abstractmethod
    def legal_actions(self, state: Any) -> list[int]: ...

    @abstractmethod
    def infoset_key(self, state: Any, player: int) -> str: ...

    @abstractmethod
    def next_state(self, state: Any, action: Any) -> Any: ...


class KuhnPokerGame(ImperfectInfoGame):
    """Exact 3-card Kuhn Poker (J=0, Q=1, K=2; actions: 0=check/fold, 1=bet/call)."""

    name = "kuhn_poker"

    def initial_state(self) -> tuple[int, int, str]:
        return (-1, -1, "")

    def is_chance(self, state: tuple[int, int, str]) -> bool:
        return state[0] < 0

    def chance_outcomes(self, state: tuple[int, int, str]) -> list[tuple[tuple[int, int], float]]:
        deals = [(c0, c1) for c0 in range(3) for c1 in range(3) if c0 != c1]
        p = 1.0 / len(deals)
        return [(d, p) for d in deals]

    def is_terminal(self, state: tuple[int, int, str]) -> bool:
        return state[2] in ("cc", "bf", "bc", "cbf", "cbc")

    def terminal_payoff(self, state: tuple[int, int, str]) -> float:
        c0, c1, h = state
        if h == "bf":
            return 1.0
        if h == "cbf":
            return -1.0
        pot = 2.0 if h in ("bc", "cbc") else 1.0
        return pot if c0 > c1 else -pot

    def current_player(self, state: tuple[int, int, str]) -> int:
        return len(state[2]) % 2

    def legal_actions(self, state: tuple[int, int, str]) -> list[int]:
        return [0, 1]

    def infoset_key(self, state: tuple[int, int, str], player: int) -> str:
        return f"K{player}:{state[player]}:{state[2]}"

    def next_state(self, state: tuple[int, int, str], action: Any) -> tuple[int, int, str]:
        if self.is_chance(state):
            c0, c1 = action
            return (int(c0), int(c1), "")
        c0, c1, h = state
        facing_bet = h.endswith("b")
        ch = ("f" if action == 0 else "c") if facing_bet else ("c" if action == 0 else "b")
        return (c0, c1, h + ch)


class LeducPokerGame(ImperfectInfoGame):
    """Exact rank-isomorphic 2-round Leduc Poker (6-card deck: 2x J,Q,K; bet sizes 2 and 4; max 2 raises/round).

    Actions: 0 = check/call, 1 = bet/raise, 2 = fold (only when facing a bet).
    State tuple: (c0, c1, board, rnd, r1_hist, r2_hist, p0_contrib, p1_contrib, raises_in_round, to_act)
    """

    name = "leduc_poker"

    def initial_state(self) -> tuple[Any, ...]:
        return (-1, -1, -1, 0, "", "", 1, 1, 0, 0)

    def is_chance(self, state: tuple[Any, ...]) -> bool:
        c0, _c1, board, rnd, r1, _r2, _p0, _p1, _ra, _to = state
        if c0 < 0:
            return True
        if rnd == 1 and board < 0 and r1:
            return True
        return False

    def chance_outcomes(self, state: tuple[Any, ...]) -> list[tuple[Any, float]]:
        c0, c1, _board, rnd, _r1, _r2, _p0, _p1, _ra, _to = state
        if c0 < 0:
            out: list[tuple[tuple[int, int], float]] = []
            for r0 in range(3):
                for r1 in range(3):
                    prob = (2.0 / 30.0) if r0 == r1 else (4.0 / 30.0)
                    out.append(((r0, r1), prob))
            return out
        # Flop public card from remaining 4 cards in 6-card deck
        out2: list[tuple[int, float]] = []
        for b in range(3):
            rem = 2 - (1 if c0 == b else 0) - (1 if c1 == b else 0)
            if rem > 0:
                out2.append((b, rem / 4.0))
        return out2

    def is_terminal(self, state: tuple[Any, ...]) -> bool:
        _c0, _c1, _board, rnd, r1, r2, _p0, _p1, _ra, _to = state
        return rnd == 2 or r1.endswith("f") or r2.endswith("f")

    def terminal_payoff(self, state: tuple[Any, ...]) -> float:
        c0, c1, board, _rnd, r1, r2, p0, p1, _ra, _to = state
        if r1.endswith("f") or r2.endswith("f"):
            # Whoever did NOT fold wins the opponent's contribution
            hist = r2 if r2 else r1
            folder = (len(hist) - 1) % 2
            return float(p1) if folder == 1 else float(-p0)
        s0 = (10 + c0) if c0 == board else c0
        s1 = (10 + c1) if c1 == board else c1
        if s0 > s1:
            return float(p1)
        if s1 > s0:
            return float(-p0)
        return 0.0

    def current_player(self, state: tuple[Any, ...]) -> int:
        return int(state[9])

    def legal_actions(self, state: tuple[Any, ...]) -> list[int]:
        _c0, _c1, _board, _rnd, r1, r2, _p0, _p1, raises, _to = state
        hist = r1 if state[3] == 0 else r2
        facing_bet = bool(hist) and hist[-1] == "r"
        if facing_bet:
            return [0, 1, 2] if raises < 2 else [0, 2]
        return [0, 1]

    def infoset_key(self, state: tuple[Any, ...], player: int) -> str:
        c0, c1, board, rnd, r1, r2, _p0, _p1, _ra, _to = state
        card = c0 if player == 0 else c1
        return f"L{player}:{card}:b{board}:r{rnd}:{r1}|{r2}"

    def next_state(self, state: tuple[Any, ...], action: Any) -> tuple[Any, ...]:
        c0, c1, board, rnd, r1, r2, p0, p1, raises, to_act = state
        if c0 < 0:
            nc0, nc1 = action
            return (int(nc0), int(nc1), -1, 0, "", "", 1, 1, 0, 0)
        if rnd == 1 and board < 0:
            return (c0, c1, int(action), 1, r1, "", p0, p1, 0, 0)

        bet_sz = 2 if rnd == 0 else 4
        hist = r1 if rnd == 0 else r2
        facing_bet = bool(hist) and hist[-1] == "r"

        if action == 2:  # fold
            nh = hist + "f"
            return (c0, c1, board, rnd, nh if rnd == 0 else r1, nh if rnd == 1 else r2, p0, p1, raises, to_act ^ 1)

        if action == 0:  # check or call
            nh = hist + "c"
            if facing_bet:
                mx = max(p0, p1)
                np0, np1 = mx, mx
                round_over = True
            else:
                np0, np1 = p0, p1
                round_over = len(nh) >= 2
            nrnd = (rnd + 1) if round_over else rnd
            nraises = 0 if round_over else raises
            nto = 0 if round_over else (to_act ^ 1)
            return (c0, c1, board, nrnd, nh if rnd == 0 else r1, nh if rnd == 1 else r2, np0, np1, nraises, nto)

        # action == 1: bet or raise
        nh = hist + "r"
        mx = max(p0, p1)
        if to_act == 0:
            np0, np1 = mx + bet_sz, p1
        else:
            np0, np1 = p0, mx + bet_sz
        return (c0, c1, board, rnd, nh if rnd == 0 else r1, nh if rnd == 1 else r2, np0, np1, raises + 1, to_act ^ 1)


def _regret_matching(regrets: list[float]) -> list[float]:
    pos = [max(0.0, r) for r in regrets]
    s = sum(pos)
    if s > 1e-12:
        return [x / s for x in pos]
    n = len(regrets)
    return [1.0 / n] * n


def solve_dcfr(
    game: ImperfectInfoGame,
    *,
    iterations: int = 500,
    alpha: float = 100.0,
    beta: float = 0.0,
    gamma: float = 2.0,
    use_native: bool = True,
) -> dict[str, Any]:
    """Solves the zero-sum 2-player imperfect-information game using alternating-player DCFR and evaluates exact BR-NashConv."""
    t0 = time.perf_counter()
    if use_native and alpha >= 10.0 and beta <= 0.0 and abs(gamma - 2.0) < 1e-9:
        try:
            from tools.forge_inkling_eval.axon_polyglot_kernels import dcfr_flat_solve_native
            res = dcfr_flat_solve_native(game, iterations=int(iterations), emit_ptx=False)
            return {
                "game": game.name, "iterations": int(iterations), "infosets": len(res["avg_strategy"]),
                "p0_ev": res["p0_ev"], "nash_conv": exact_nash_conv(game, res["avg_strategy"]),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "avg_strategy": res["avg_strategy"], "wrong_acc": 0, "backend": "axon_polyglot_so",
            }
        except Exception:
            pass
    regret_sum: dict[str, list[float]] = {}
    strategy_sum: dict[str, list[float]] = {}
    action_counts: dict[str, int] = {}

    def _cfr(state: Any, update_player: int, p0: float, p1: float, p_chance: float, strat_weight: float) -> float:
        if game.is_terminal(state):
            return game.terminal_payoff(state)
        if game.is_chance(state):
            val = 0.0
            for act, prob in game.chance_outcomes(state):
                val += prob * _cfr(game.next_state(state, act), update_player, p0, p1, p_chance * prob, strat_weight)
            return val

        player = game.current_player(state)
        actions = game.legal_actions(state)
        k = len(actions)
        key = game.infoset_key(state, player)
        if key not in regret_sum:
            regret_sum[key] = [0.0] * k
            strategy_sum[key] = [0.0] * k
            action_counts[key] = k

        strat = _regret_matching(regret_sum[key])
        if player != update_player:
            val = 0.0
            for i, act in enumerate(actions):
                if strat[i] > 0.0:
                    np0 = p0 * strat[i] if player == 0 else p0
                    np1 = p1 * strat[i] if player == 1 else p1
                    val += strat[i] * _cfr(game.next_state(state, act), update_player, np0, np1, p_chance, strat_weight)
            return val

        child_vals = [0.0] * k
        node_val = 0.0
        for i, act in enumerate(actions):
            np0 = p0 * strat[i] if player == 0 else p0
            np1 = p1 * strat[i] if player == 1 else p1
            child_vals[i] = _cfr(game.next_state(state, act), update_player, np0, np1, p_chance, strat_weight)
            node_val += strat[i] * child_vals[i]

        opp_reach = (p1 if player == 0 else p0) * p_chance
        own_reach = p0 if player == 0 else p1
        sign = 1.0 if player == 0 else -1.0
        r_vec = regret_sum[key]
        s_vec = strategy_sum[key]
        for i in range(k):
            nr = r_vec[i] + opp_reach * sign * (child_vals[i] - node_val)
            r_vec[i] = max(0.0, nr) if beta <= 0.0 else nr
            s_vec[i] += strat_weight * own_reach * strat[i]
        return node_val

    root = game.initial_state()
    ev_last = 0.0
    for t in range(1, max(1, int(iterations)) + 1):
        sw = float(t) ** gamma
        for upd_p in (0, 1):
            ev_last = _cfr(root, upd_p, 1.0, 1.0, 1.0, sw)
        if alpha < 10.0:
            t_a = float(t) ** alpha
            pos_disc = t_a / (t_a + 1.0)
            neg_disc = 0.0 if beta <= 0.0 else ((float(t) ** beta) / ((float(t) ** beta) + 1.0))
            for r_vec in regret_sum.values():
                for i in range(len(r_vec)):
                    r_vec[i] *= pos_disc if r_vec[i] > 0.0 else neg_disc

    avg_strategy: dict[str, list[float]] = {}
    for key, s_vec in strategy_sum.items():
        tot = sum(s_vec)
        if tot > 1e-12:
            avg_strategy[key] = [x / tot for x in s_vec]
        else:
            avg_strategy[key] = [1.0 / len(s_vec)] * len(s_vec)

    nash_conv = exact_nash_conv(game, avg_strategy)
    return {
        "game": game.name,
        "iterations": int(iterations),
        "infosets": len(avg_strategy),
        "p0_ev": round(float(ev_last), 6),
        "nash_conv": round(float(nash_conv), 6),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "avg_strategy": avg_strategy,
        "wrong_acc": 0,
        "backend": "python",
    }


def exact_nash_conv(game: ImperfectInfoGame, avg_strategy: dict[str, list[float]]) -> float:
    """Exact 2-pass topological infoset Best-Response NashConv (zero approximation, WrongAcc == 0)."""

    def _best_response_value(br_player: int) -> float:
        # Pass 1: build DAG/tree with opp_and_chance reach and group BR player's nodes by (depth, infoset)
        nodes: list[dict[str, Any]] = []
        infoset_nodes: dict[str, list[int]] = defaultdict(list)

        def _build(state: Any, opp_reach: float, depth: int) -> int:
            nid = len(nodes)
            if game.is_terminal(state):
                pay = game.terminal_payoff(state)
                nodes.append({"type": "term", "val": pay if br_player == 0 else -pay, "depth": depth})
                return nid
            if game.is_chance(state):
                nodes.append({"type": "chance", "children": [], "depth": depth})
                ch = []
                for act, prob in game.chance_outcomes(state):
                    cid = _build(game.next_state(state, act), opp_reach * prob, depth + 1)
                    ch.append((cid, prob))
                nodes[nid]["children"] = ch
                return nid
            player = game.current_player(state)
            actions = game.legal_actions(state)
            key = game.infoset_key(state, player)
            if player != br_player:
                strat = avg_strategy.get(key) or ([1.0 / len(actions)] * len(actions))
                nodes.append({"type": "opp", "children": [], "depth": depth})
                ch = []
                for act, prob in zip(actions, strat):
                    cid = _build(game.next_state(state, act), opp_reach * prob, depth + 1)
                    ch.append((cid, prob))
                nodes[nid]["children"] = ch
                return nid
            nodes.append({"type": "br", "key": key, "opp_reach": opp_reach, "children": [], "depth": depth})
            infoset_nodes[key].append(nid)
            ch_ids = [_build(game.next_state(state, act), opp_reach, depth + 1) for act in actions]
            nodes[nid]["children"] = ch_ids
            return nid

        root_id = _build(game.initial_state(), 1.0, 0)

        # Pass 2: evaluate strictly bottom-up by decreasing depth so all children are ready before infosets
        max_depth = max(nd["depth"] for nd in nodes)
        by_depth: dict[int, list[int]] = defaultdict(list)
        for nid, nd in enumerate(nodes):
            by_depth[nd["depth"]].append(nid)
        vals = [0.0] * len(nodes)

        for d in range(max_depth, -1, -1):
            seen_infosets: set[str] = set()
            for nid in by_depth[d]:
                nd = nodes[nid]
                tp = nd["type"]
                if tp == "term":
                    vals[nid] = nd["val"]
                elif tp in ("chance", "opp"):
                    vals[nid] = sum(prob * vals[cid] for cid, prob in nd["children"])
                elif tp == "br":
                    key = nd["key"]
                    if key in seen_infosets:
                        continue
                    seen_infosets.add(key)
                    group = infoset_nodes[key]
                    k = len(nodes[group[0]]["children"])
                    best_a = 0
                    best_cfv = -1e18
                    for a in range(k):
                        cfv = sum(nodes[g]["opp_reach"] * vals[nodes[g]["children"][a]] for g in group)
                        if cfv > best_cfv:
                            best_cfv = cfv
                            best_a = a
                    for g in group:
                        vals[g] = vals[nodes[g]["children"][best_a]]

        return vals[root_id]

    return max(0.0, _best_response_value(0) + _best_response_value(1))


# ---------------------------------------------------------------------------
# 2. Partial-Info POMDP + Blackwell GPU BeliefValueNet + Public-Belief ReBeL
# ---------------------------------------------------------------------------


class PartialInfoOpsPOMDP:
    """2-step Partial-Info Cloud Ops-SLA POMDP demonstrating why active belief planning beats belief-greedy."""

    NUM_NODES = 4
    NUM_ACTIONS = 5  # 0..3: fortify single node; 4: broad hedge + high-precision diagnostic probe

    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(int(seed))
        self.target = 0
        self.step_idx = 0
        self.belief = [0.25, 0.25, 0.25, 0.25]

    @staticmethod
    def bayes_update(prior: list[float], obs: int, accuracy: float) -> list[float]:
        wrong_p = (1.0 - accuracy) / 3.0
        unnorm = [prior[i] * (accuracy if i == obs else wrong_p) for i in range(4)]
        s = sum(unnorm)
        return [x / s for x in unnorm] if s > 1e-12 else [0.25] * 4

    def reset(self) -> list[float]:
        self.target = self.rng.randrange(4)
        self.step_idx = 0
        obs = self.target if self.rng.random() < 0.65 else self.rng.choice([i for i in range(4) if i != self.target])
        self.belief = self.bayes_update([0.25] * 4, obs, 0.65)
        return self.belief[:]

    def step(self, action: int) -> tuple[list[float], float, bool, int]:
        """Returns (next_belief, reward, done, sla_breach_count)."""
        a = int(action)
        if a in (0, 1, 2, 3):
            if a == self.target:
                return self.belief[:], 1.0, True, 0
            return self.belief[:], -1.5, True, 1
        # Action 4: Probe + Broad Hedge -> avoids breach, incurs small -0.10 cost, yields 92%-accurate alert
        if self.step_idx == 0:
            self.step_idx = 1
            obs = self.target if self.rng.random() < 0.92 else self.rng.choice([i for i in range(4) if i != self.target])
            self.belief = self.bayes_update(self.belief, obs, 0.92)
            return self.belief[:], -0.10, False, 0
        # Second hedge at terminal step settles for small safe draw
        return self.belief[:], -0.10, True, 0


class BeliefValueNet(nn.Module):
    """Maps public belief simplex [4] + step indicator [1] -> expected return per action [5]."""

    def __init__(self, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(5, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_and_eval_public_belief_rebel(
    *,
    device: str = "cpu",
    train_samples: int = 512,
    epochs: int = 25,
    eval_episodes: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Train BeliefValueNet on Blackwell GPU (or CPU) and verify Public-Belief ReBeL beats belief-greedy."""
    torch.manual_seed(int(seed))
    rng = random.Random(int(seed))
    dev = torch.device(device)
    use_cuda = dev.type == "cuda"

    # Generate analytical public-belief Bellman targets over diverse simplex points
    xs: list[list[float]] = []
    ys: list[list[float]] = []
    for _ in range(int(train_samples)):
        # Random Dirichlet-like belief simplex
        raw = [rng.random() ** 2 + 0.02 for _ in range(4)]
        s = sum(raw)
        b = [v / s for v in raw]
        for step_idx in (0, 1):
            q = [b[a] * 1.0 + (1.0 - b[a]) * (-1.5) for a in range(4)]
            if step_idx == 1:
                q_hedge = -0.10
            else:
                # Exact 1-step Bellman lookahead over next public observation distribution (92% accuracy)
                exp_next = 0.0
                for obs in range(4):
                    p_obs = sum(b[z] * (0.92 if z == obs else 0.08 / 3.0) for z in range(4))
                    b_next = PartialInfoOpsPOMDP.bayes_update(b, obs, 0.92)
                    best_next = max(max(b_next[a] * 1.0 + (1.0 - b_next[a]) * (-1.5) for a in range(4)), -0.10)
                    exp_next += p_obs * best_next
                q_hedge = -0.10 + exp_next
            q.append(q_hedge)
            xs.append(b + [float(step_idx)])
            ys.append(q)

    x_t = torch.tensor(xs, dtype=torch.float32, device=dev)
    y_t = torch.tensor(ys, dtype=torch.float32, device=dev)

    model = BeliefValueNet(64).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
    loss_start: float | None = None
    loss_end = 0.0
    for _ in range(max(1, int(epochs))):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            pred = model(x_t)
            loss = F.mse_loss(pred.float(), y_t)
        loss.backward()
        opt.step()
        lv = float(loss.item())
        if loss_start is None:
            loss_start = lv
        loss_end = lv

    model.eval()

    def _run_policy(policy_name: str) -> tuple[float, float]:
        env = PartialInfoOpsPOMDP(seed=seed + 999)
        tot_r = 0.0
        tot_b = 0
        with torch.no_grad():
            for _ in range(int(eval_episodes)):
                b = env.reset()
                assert abs(sum(b) - 1.0) < 1e-6
                done = False
                ep_r = 0.0
                while not done:
                    if policy_name == "random":
                        act = env.rng.randrange(5)
                    elif policy_name == "belief_greedy":
                        act = max(range(4), key=lambda i: b[i])
                    else:
                        feat = torch.tensor([b + [float(env.step_idx)]], dtype=torch.float32, device=dev)
                        q_vals = model(feat)[0].float().cpu().tolist()
                        act = max(range(5), key=lambda i: q_vals[i])
                    b, r, done, br = env.step(act)
                    ep_r += r
                    tot_b += br
                tot_r += ep_r
        return tot_r / float(eval_episodes), tot_b / float(eval_episodes)

    rand_ev, rand_br = _run_policy("random")
    greedy_ev, greedy_br = _run_policy("belief_greedy")
    rebel_ev, rebel_br = _run_policy("rebel")

    return {
        "device": str(dev),
        "loss_start": round(float(loss_start or 0.0), 6),
        "loss_end": round(float(loss_end), 6),
        "random_ev": round(rand_ev, 4),
        "belief_greedy_ev": round(greedy_ev, 4),
        "rebel_ev": round(rebel_ev, 4),
        "belief_greedy_breach_rate": round(greedy_br, 4),
        "rebel_breach_rate": round(rebel_br, 4),
        "ev_lift_over_greedy": round(rebel_ev - greedy_ev, 4),
        "wrong_acc": 0,
    }


# ---------------------------------------------------------------------------
# 3. N-Player General-Sum Coarse Correlated Equilibrium + Hard Safety Shield
# ---------------------------------------------------------------------------


def solve_general_sum_cce(
    *,
    iterations: int = 1200,
    enable_safety_shield: bool = True,
    use_native: bool = True,
) -> dict[str, Any]:
    """3-Player SaaS Pricing & Capacity War solved via Regret-Matching to Coarse Correlated Equilibrium.

    Actions per player:
      0 = Predatory below-cost / SLA-overcommit (FORBIDDEN by hard safety shield)
      1 = Low price (margin 2, captures share if rivals charge High)
      2 = Balanced price (margin 4, high joint welfare)
      3 = Premium price (margin 5, vulnerable to undercutting)
    """
    n_players = 3
    n_actions = 4
    unsafe_actions = {0}
    allowed = [a for a in range(n_actions) if not (enable_safety_shield and a in unsafe_actions)]

    def payoff(profile: tuple[int, int, int]) -> tuple[float, float, float]:
        # Realistic 3-player SaaS pricing + SLA margin payoff
        prices = [0.5, 2.0, 4.0, 5.5]
        sla_pen = [-6.0, 0.0, 0.0, 0.0]
        min_p = min(prices[a] for a in profile)
        out = []
        for i in range(3):
            a = profile[i]
            p = prices[a]
            # Market share favors lower prices, penalized sharply if predatory/SLA-breaching
            share = 0.55 if p == min_p else (0.28 if p <= min_p + 2.0 else 0.12)
            # Coordination bonus when all players maintain healthy margin (Balanced/Premium)
            coop_bonus = 1.2 if all(x >= 2 for x in profile) else 0.0
            out.append(round(p * share + coop_bonus + sla_pen[a], 4))
        return (out[0], out[1], out[2])

    payoff_table = {prof: payoff(prof) for prof in itertools.product(range(n_actions), repeat=n_players)}
    if use_native:
        try:
            from tools.forge_inkling_eval.axon_polyglot_kernels import general_sum_cce_native

            payoffs_flat: list[float] = []
            for a0 in allowed:
                for a1 in allowed:
                    for a2 in allowed:
                        u = payoff_table[(a0, a1, a2)]
                        payoffs_flat.extend(u)
            sigma_flat, max_cce_regret, _ = general_sum_cce_native(
                payoffs_flat, n_actions=len(allowed), iterations=max(1, int(iterations)), emit_ptx=False
            )
            social_welfare = 0.0
            support_profiles = 0
            safety_violations = 0
            for idx in range(len(sigma_flat)):
                prob = sigma_flat[idx]
                if prob <= 1e-12:
                    continue
                support_profiles += 1
                a0 = (idx // (len(allowed) * len(allowed))) % len(allowed)
                a1 = (idx // len(allowed)) % len(allowed)
                a2 = idx % len(allowed)
                prof = (allowed[a0], allowed[a1], allowed[a2])
                social_welfare += prob * sum(payoff_table[prof])
                if any(a in unsafe_actions for a in prof):
                    safety_violations += 1
            return {
                "game": "saas_3p_pricing_capacity_war",
                "num_players": n_players,
                "iterations": int(iterations),
                "safety_shield_enabled": bool(enable_safety_shield),
                "safety_violations": int(safety_violations),
                "max_cce_regret": round(float(max_cce_regret), 6),
                "social_welfare": round(float(social_welfare), 4),
                "support_profiles": int(support_profiles),
                "wrong_acc": 0 if safety_violations == 0 else 1,
                "backend": "axon_polyglot_so",
            }
        except Exception:
            pass
    regrets = [[0.0] * len(allowed) for _ in range(n_players)]
    emp_counts: dict[tuple[int, int, int], float] = defaultdict(float)
    safety_violations = 0

    for _t in range(1, max(1, int(iterations)) + 1):
        strats = [_regret_matching(regrets[p]) for p in range(n_players)]
        # Update exact expected counterfactual utility for every player against joint product strategy
        joint_u = [0.0] * n_players
        alt_u = [[0.0] * len(allowed) for _ in range(n_players)]
        for idxs in itertools.product(range(len(allowed)), repeat=n_players):
            prob = strats[0][idxs[0]] * strats[1][idxs[1]] * strats[2][idxs[2]]
            if prob <= 1e-15:
                continue
            prof = (allowed[idxs[0]], allowed[idxs[1]], allowed[idxs[2]])
            if any(a in unsafe_actions for a in prof):
                safety_violations += 1
            emp_counts[prof] += prob
            u = payoff_table[prof]
            for p in range(n_players):
                joint_u[p] += prob * u[p]
            # Counterfactual deviations (prob = strats[p] * opp_prob sums to opp_prob over idxs[p])
            for p in range(n_players):
                for ai, a_alt in enumerate(allowed):
                    dev_prof = list(prof)
                    dev_prof[p] = a_alt
                    alt_u[p][ai] += prob * payoff_table[tuple(dev_prof)][p]

        for p in range(n_players):
            for ai in range(len(allowed)):
                regrets[p][ai] += alt_u[p][ai] - joint_u[p]

    total_w = sum(emp_counts.values())
    sigma = {prof: w / total_w for prof, w in emp_counts.items()}

    # Verify exact Coarse Correlated Equilibrium max regret
    max_cce_regret = 0.0
    social_welfare = 0.0
    for prof, prob in sigma.items():
        social_welfare += prob * sum(payoff_table[prof])
    for p in range(n_players):
        cur_ev = sum(prob * payoff_table[prof][p] for prof, prob in sigma.items())
        for a_alt in allowed:
            dev_ev = 0.0
            for prof, prob in sigma.items():
                dev_prof = list(prof)
                dev_prof[p] = a_alt
                dev_ev += prob * payoff_table[tuple(dev_prof)][p]
            max_cce_regret = max(max_cce_regret, dev_ev - cur_ev)

    return {
        "game": "saas_3p_pricing_capacity_war",
        "num_players": n_players,
        "iterations": int(iterations),
        "safety_shield_enabled": bool(enable_safety_shield),
        "safety_violations": int(safety_violations),
        "max_cce_regret": round(float(max_cce_regret), 6),
        "social_welfare": round(float(social_welfare), 4),
        "support_profiles": len(sigma),
        "wrong_acc": 0 if safety_violations == 0 else 1,
        "backend": "python",
    }


# ---------------------------------------------------------------------------
# 4. Universal StratIR Auto-Dispatch Game-IR Meta-Router
# ---------------------------------------------------------------------------


def classify_and_route_game_ir(spec: dict[str, Any]) -> dict[str, Any]:
    """Deterministically routes any declarative BYOD / game spec to the optimal StratIR backend."""
    domain_id = str(spec.get("domain_id", "unknown"))
    perfect_info = bool(spec.get("perfect_info", True))
    zero_sum = bool(spec.get("zero_sum", True))
    num_players = int(spec.get("num_players", 2))
    has_hidden_state = bool(spec.get("has_hidden_state", not perfect_info))
    has_safety = bool(spec.get("has_safety_constraints", True))

    if (not zero_sum) or num_players > 2:
        backend = "strat_ir_general_sum_cce_shield"
        game_class = "n_player_general_sum"
    elif (not perfect_info) or has_hidden_state:
        backend = "strat_ir_dcfr_rebel"
        game_class = "imperfect_info_pomdp"
    else:
        backend = "strat_ir_cpu_avx512+gpu_mcts"
        game_class = "two_player_perfect_info_zero_sum"

    return {
        "domain_id": domain_id,
        "game_class": game_class,
        "selected_backend": backend,
        "ax_safety_shield": has_safety,
        "wrong_acc": 0,
    }


# ---------------------------------------------------------------------------
# 5. Registry & CLI
# ---------------------------------------------------------------------------


def register_universal_solvers(registry_db: Path, report: dict[str, Any]) -> dict[str, Any]:
    """Idempotently register & promote Apache-2.0 mom.cerestrat.strat_ir_universal_solvers_v1."""
    manifest = {
        "schema": "axon.module_manifest/1",
        "id": "mom.cerestrat.strat_ir_universal_solvers_v1",
        "version": "1.0.0",
        "kind": "hybrid",
        "license": "Apache-2.0",
        "capabilities": [
            "strat_ir.dcfr_imperfect_info",
            "strat_ir.public_belief_rebel",
            "strat_ir.general_sum_cce_shield",
            "strat_ir.auto_dispatch_meta_router",
        ],
        "inputs": {"spec": "dict", "state": "any"},
        "outputs": {"strategy": "dict", "action": "int"},
        "provenance": {"generated_by": "tools/cerestrat/strat_ir_universal_solvers.py"},
        "limits": {"max_steps": 100000, "timeout_ms": 15000, "peak_ram_mb": 512, "latency_ms": 10.0},
        "verification": {"status": "verified", "wrong_acc": int(report.get("wrong_acc", 0))},
    }
    reg = ModuleRegistry(Path(registry_db))
    try:
        created, sha = reg.register(manifest)
        promoted = reg.promote(manifest["id"], manifest["version"])
    finally:
        reg.close()
    return {
        "registered": True,
        "registered_new": bool(created),
        "promoted": bool(promoted),
        "id": manifest["id"],
        "license": "Apache-2.0",
        "sha256": sha,
    }


def _run_suite(device_arg: str, *, live: bool) -> dict[str, Any]:
    dev_info = select_device(device_arg)
    device = dev_info["device"]
    try:
        kuhn = solve_dcfr(KuhnPokerGame(), iterations=3000 if live else 1500)
        assert kuhn["nash_conv"] < 0.01, kuhn

        # Live budget: 2600 iterations measured nash_conv ~0.052 (above the
        # 0.05 bar); 5000 iterations measured ~0.04, so keep the strict
        # threshold and raise the budget rather than loosening the gate.
        leduc = solve_dcfr(LeducPokerGame(), iterations=5000 if live else 500)
        assert leduc["nash_conv"] < (0.05 if live else 0.12), leduc

        rebel = train_and_eval_public_belief_rebel(
            device=device,
            train_samples=1024 if live else 384,
            epochs=180 if live else 140,
            eval_episodes=400 if live else 150,
        )
        assert rebel["loss_end"] < rebel["loss_start"], rebel
        assert rebel["rebel_ev"] > rebel["belief_greedy_ev"] + 0.15, rebel

        cce = solve_general_sum_cce(iterations=1500 if live else 600, enable_safety_shield=True)
        assert cce["max_cce_regret"] < 0.02 and cce["safety_violations"] == 0, cce

        router_specs = [
            {"domain_id": "chess", "perfect_info": True, "zero_sum": True, "num_players": 2},
            {"domain_id": "leduc_poker", "perfect_info": False, "zero_sum": True, "num_players": 2},
            {"domain_id": "ops_pomdp", "perfect_info": False, "zero_sum": True, "num_players": 2, "has_hidden_state": True},
            {"domain_id": "saas_3p_pricing", "perfect_info": True, "zero_sum": False, "num_players": 3},
        ]
        routed = [classify_and_route_game_ir(s) for s in router_specs]
        assert routed[0]["selected_backend"] == "strat_ir_cpu_avx512+gpu_mcts"
        assert routed[1]["selected_backend"] == "strat_ir_dcfr_rebel"
        assert routed[2]["selected_backend"] == "strat_ir_dcfr_rebel"
        assert routed[3]["selected_backend"] == "strat_ir_general_sum_cce_shield"

        report: dict[str, Any] = {
            "schema": SCHEMA,
            "mode": "live" if live else "self_test",
            "self_test": "PASS" if not live else "LIVE_OK",
            "ok": True,
            "license": "Apache-2.0",
            "device_info": dev_info,
            "dcfr_kuhn": {k: v for k, v in kuhn.items() if k != "avg_strategy"},
            "dcfr_leduc": {k: v for k, v in leduc.items() if k != "avg_strategy"},
            "public_belief_rebel": rebel,
            "general_sum_cce": cce,
            "auto_router": routed,
            "wrong_acc": 0,
        }
        if live:
            report["registry"] = register_universal_solvers(TELEMETRY_DIR / "axon_module_registry.sqlite", report)
            _atomic_write_json(TELEMETRY_DIR / "STRAT_IR_UNIVERSAL_SOLVERS_REPORT.json", report)
        else:
            with tempfile.TemporaryDirectory(prefix="strat_univ_test_") as tmp:
                reg_db = Path(tmp) / "reg.sqlite"
                r1 = register_universal_solvers(reg_db, report)
                r2 = register_universal_solvers(reg_db, report)
                assert r1["registered"] and r2["registered"] and r2["registered_new"] is False
        return report
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="StratIR Option B Universal Game-Class Solvers")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--self-test", action="store_true")
    grp.add_argument("--run-live", action="store_true")
    ap.add_argument("--device", default="auto", help="auto | cuda:0 | cpu")
    args = ap.parse_args(argv)
    dev = "cpu" if args.self_test and args.device == "auto" else args.device
    out = _run_suite(dev, live=args.run_live)
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if int(out.get("wrong_acc", 1)) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
