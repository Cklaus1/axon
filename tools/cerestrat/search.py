"""CereStrat §7 Baseline Search Algorithms: Exact Alpha-Beta Minimax (with TT) & Seeded MCTS/PUCT."""
from __future__ import annotations

import math
import random
from typing import Any


def _terminal_value_for(env: Any, root_agent: str) -> float:
    winner = getattr(env, "_winner", 0)
    if winner is None or winner == 0:
        return 0.0
    root_sign = 1 if root_agent == "p0" else -1
    return 1.0 if winner == root_sign else -1.0


def minimax_alpha_beta(
    env: Any,
    agent_id: str,
    *,
    max_depth: int = 9,
) -> tuple[int, float, int]:
    """Exact alpha-beta minimax with transposition table over `env.snapshot()`.

    Restores `env` to its exact initial state before returning `(best_action, value, nodes)`.
    """
    root_snap = env.snapshot()
    if env.is_terminal():
        raise ValueError("cannot search terminal state")
    if env.current_agent() != agent_id:
        raise ValueError(f"agent {agent_id} is not active (active={env.current_agent()})")

    # TT entry: (depth, flag, value) where flag: 0=EXACT, -1=UPPER, 1=LOWER
    tt: dict[tuple[bytes, int], tuple[int, float]] = {}
    nodes = 0

    def _order(actions: list[int]) -> list[int]:
        mid = len(actions) // 2
        return sorted(actions, key=lambda a: (abs(a - (actions[mid] if actions else 0)), a))

    def _ab(depth: int, alpha: float, beta: float) -> float:
        nonlocal nodes
        nodes += 1
        if env.is_terminal():
            return _terminal_value_for(env, agent_id)
        if depth <= 0:
            return 0.0
        snap = env.snapshot()
        key = (snap, depth)
        if key in tt:
            flag, val = tt[key]
            if flag == 0:
                return val
            if flag == 1:
                alpha = max(alpha, val)
            elif flag == -1:
                beta = min(beta, val)
            if alpha >= beta:
                return val

        cur = env.current_agent()
        maximizing = cur == agent_id
        acts = _order(env.legal_actions(cur))
        orig_alpha, orig_beta = alpha, beta

        if maximizing:
            best = float("-inf")
            for a in acts:
                env.step({cur: a})
                v = _ab(depth - 1, alpha, beta)
                env.restore(snap)
                if v > best:
                    best = v
                if best > alpha:
                    alpha = best
                if alpha >= beta:
                    break
        else:
            best = float("inf")
            for a in acts:
                env.step({cur: a})
                v = _ab(depth - 1, alpha, beta)
                env.restore(snap)
                if v < best:
                    best = v
                if best < beta:
                    beta = best
                if alpha >= beta:
                    break

        if best <= orig_alpha:
            flag = -1
        elif best >= orig_beta:
            flag = 1
        else:
            flag = 0
        tt[key] = (flag, best)
        return best

    try:
        acts = _order(env.legal_actions(agent_id))
        best_action = acts[0]
        best_val = float("-inf")
        alpha = float("-inf")
        beta = float("inf")
        for a in acts:
            env.step({agent_id: a})
            v = _ab(max_depth - 1, alpha, beta)
            env.restore(root_snap)
            if v > best_val or (v == best_val and a < best_action):
                best_val = v
                best_action = a
            alpha = max(alpha, best_val)
        return int(best_action), float(best_val), int(nodes)
    finally:
        env.restore(root_snap)


class _MCTSNode:
    __slots__ = ("snap", "agent", "legal", "visits", "value_sum", "children")

    def __init__(self, snap: bytes, agent: str, legal: list[int]) -> None:
        self.snap = snap
        self.agent = agent
        self.legal = list(legal)
        self.visits = 0
        self.value_sum = 0.0
        self.children: dict[int, _MCTSNode] = {}


def mcts_puct(
    env: Any,
    agent_id: str,
    *,
    simulations: int = 64,
    c_puct: float = 1.4,
    seed: int = 42,
) -> tuple[int, dict[int, float]]:
    """Deterministic seeded MCTS/PUCT strictly over legal actions; restores `env` on exit."""
    root_snap = env.snapshot()
    if env.is_terminal():
        raise ValueError("cannot run MCTS on terminal state")
    if env.current_agent() != agent_id:
        raise ValueError(f"agent {agent_id} is not active")

    rng = random.Random(int(seed))
    root = _MCTSNode(root_snap, agent_id, env.legal_actions(agent_id))
    if not root.legal:
        raise ValueError("no legal actions available")

    try:
        for _ in range(max(1, int(simulations))):
            env.restore(root_snap)
            node = root
            path: list[tuple[_MCTSNode, str]] = []

            # Selection & single-step expansion
            while not env.is_terminal():
                unexpanded = [a for a in node.legal if a not in node.children]
                if unexpanded:
                    act = unexpanded[rng.randrange(len(unexpanded))]
                    cur_ag = node.agent
                    path.append((node, cur_ag))
                    env.step({cur_ag: act})
                    child_snap = env.snapshot()
                    child_ag = env.current_agent()
                    child = _MCTSNode(child_snap, child_ag, env.legal_actions(child_ag))
                    node.children[act] = child
                    node = child
                    break
                # PUCT with uniform prior P = 1 / len(legal)
                prior = 1.0 / max(1, len(node.legal))
                sqrt_n = math.sqrt(max(1, node.visits))
                best_act = node.legal[0]
                best_score = float("-inf")
                for a in node.legal:
                    ch = node.children[a]
                    # Sign-adjust Q when turn did not flip (e.g., terminal child keeps mover's agent id).
                    sign = 1.0 if ch.agent == node.agent else -1.0
                    q = sign * (ch.value_sum / ch.visits) if ch.visits > 0 else 0.0
                    u = c_puct * prior * sqrt_n / (1.0 + ch.visits)
                    if q + u > best_score:
                        best_score = q + u
                        best_act = a
                path.append((node, node.agent))
                env.step({node.agent: best_act})
                node = node.children[best_act]

            path.append((node, node.agent))

            # Random legal rollout to terminal state
            while not env.is_terminal():
                cur_ag = env.current_agent()
                acts = env.legal_actions(cur_ag)
                env.step({cur_ag: acts[rng.randrange(len(acts))]})

            # Backpropagate exact terminal value from each node's player perspective
            winner = getattr(env, "_winner", 0)
            for n, ag in path:
                n.visits += 1
                ag_sign = 1 if ag == "p0" else -1
                if winner == ag_sign:
                    n.value_sum += 1.0
                elif winner == -ag_sign:
                    n.value_sum -= 1.0

        total_v = sum(ch.visits for ch in root.children.values())
        dist = {
            a: round(root.children[a].visits / max(1, total_v), 6)
            for a in root.legal
            if a in root.children
        }
        best_act = max(root.legal, key=lambda a: (root.children[a].visits if a in root.children else -1, -a))
        return int(best_act), dist
    finally:
        env.restore(root_snap)
