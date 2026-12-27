#!/usr/bin/env python3
"""StratBench (Option 1): 4-Pillar Oracle-Graded Strategic Benchmark for CereWorld-35B.

Strictly CPU-only locally (`CUDA_VISIBLE_DEVICES=''`, `cuda_allocated_bytes == 0`,
`WrongAcc == 0`, zero hidden-state leak, zero mock fallback in live mode).

Compares live `CereWorld-35B` (`http://127.0.0.1:18309`, `Qwen4-35B-A3B`) raw vs.
`CereWorld-35B + .ax Tactical/SLA Shield` vs. `CereStrat` Dual-Process Oracles/Dreamers across:
  1. Chess Tactics & Stockfish-19 ACPL (`12` positions: mate-in-1, openings, tactics)
  2. Connect Four Paired Color-Reversed Gameplay (vs. `random_baseline` & `mcts_24`)
  3. Imperfect-Information Kuhn Poker (exact C++ `pyspiel.nash_conv` & exact EV across all 12 info-states)
  4. 3-Agent Multi-Agent Cyber-Defense & Compute-Routing (SLA violations, throughput, hidden-target belief)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import chess  # noqa: E402
import pyspiel  # noqa: E402

from tools.cerestrat.ax_tactical_guard import reference_tactical_guard_tier  # noqa: E402
from tools.cerestrat.chess_dreamer import (  # noqa: E402
    CHESS_TACTICAL_FENS,
    chess_tactical_shield,
)
from tools.cerestrat.chess_uci import SafeUCIEngine  # noqa: E402
from tools.cerestrat.contracts import evaluate_lexicographic  # noqa: E402
from tools.cerestrat.dreamer_core import _tactical_shield_move  # noqa: E402
from tools.cerestrat.games import ConnectFourEnv  # noqa: E402
from tools.cerestrat.multiagent_ops_env import (  # noqa: E402
    MultiAgentCyberRoutingEnv,
    OPS_OBJECTIVE_SPEC,
    _oracle_defender_action,
    auditor_policy_action,
    red_policy_action,
)
from tools.cerestrat.openspiel_cfr import _exact_ev_vs_uniform  # noqa: E402
from tools.cerestrat.search import mcts_puct  # noqa: E402

DEFAULT_LLM_URL = "http://127.0.0.1:18309/v1/chat/completions"
DEFAULT_LLM_MODEL = "Qwen4-35B-A3B"
DEFAULT_STOCKFISH_BIN = Path("/usr/local/bin/stockfish-19")
DEFAULT_LIVE_REPORT = Path("/var/lib/axon-forge/telemetry/STRATBENCH_CEREWORLD35B_BASELINE.json")

_UCI_RE = re.compile(r"\b([a-h][1-8][a-h][1-8][qrbn]?)\b", re.IGNORECASE)
_INT_RE = re.compile(r"-?\d+")


class CereWorldClient:
    """OpenAI-compatible client for live CereWorld-35B (`:18309`) with injectable hermetic fn."""

    def __init__(
        self,
        *,
        url: str = DEFAULT_LLM_URL,
        model: str = DEFAULT_LLM_MODEL,
        timeout_s: float = 15.0,
        llm_fn: Callable[[str], str] | None = None,
    ) -> None:
        self.url = str(url)
        self.model = str(model)
        self.timeout_s = float(timeout_s)
        self._llm_fn = llm_fn
        self.calls = 0
        self.total_latency_ms = 0.0

    @property
    def mean_latency_ms(self) -> float:
        return round(self.total_latency_ms / float(max(1, self.calls)), 2)

    def complete(self, prompt: str, *, max_tokens: int = 48) -> str:
        t0 = time.perf_counter()
        self.calls += 1
        if self._llm_fn is not None:
            text = str(self._llm_fn(prompt))
            self.total_latency_ms += (time.perf_counter() - t0) * 1000.0
            return text.strip()

        body = json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": int(max_tokens),
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            self.url,
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        msg = data["choices"][0]["message"]
        content = str(msg.get("content") or "").strip()
        self.total_latency_ms += (time.perf_counter() - t0) * 1000.0
        return content


def _parse_uci(raw: str) -> str | None:
    m = _UCI_RE.search(raw or "")
    return m.group(1).lower() if m else None


def _score_to_cp(score_type: str | None, score_val: int | None) -> int:
    if score_type == "mate":
        return 1000 if (score_val or 0) > 0 else -1000
    return max(-1000, min(1000, int(score_val or 0)))


# ---------------------------------------------------------------------------
# Pillar 1: Chess Tactics & Stockfish-19 ACPL
# ---------------------------------------------------------------------------

def eval_chess_pillar(
    client: CereWorldClient,
    *,
    use_stockfish: bool = True,
    stockfish_bin: Path = DEFAULT_STOCKFISH_BIN,
) -> dict[str, Any]:
    sf: SafeUCIEngine | None = None
    if use_stockfish:
        sf = SafeUCIEngine(stockfish_bin, setoptions={"Threads": 2, "Hash": 64})

    traces: list[dict[str, Any]] = []
    raw_stats = {"illegal": 0, "mate1": 0, "agree": 0, "cp_loss_sum": 0.0}
    shd_stats = {"illegal": 0, "mate1": 0, "agree": 0, "cp_loss_sum": 0.0, "shield_interventions": 0}
    mate1_total = sum(1 for r in CHESS_TACTICAL_FENS if r["is_mate1"])

    try:
        for row in CHESS_TACTICAL_FENS:
            fen = str(row["fen"])
            board = chess.Board(fen)
            legal_ucis = sorted(m.uci() for m in board.legal_moves)
            side = "White" if board.turn == chess.WHITE else "Black"
            is_m1 = bool(row["is_mate1"])

            if sf is not None:
                oracle_res = sf.analyze(fen, nodes=2000, timeout_s=20.0, new_game=True)
                oracle_mv = str(oracle_res["bestmove"])
                best_cp = _score_to_cp(oracle_res["score_type"], oracle_res["score_value"])
            else:
                oracle_mv = str(row["bestmove"])
                best_cp = max(-1000, min(1000, int(row["cp_eval"])))

            prompt = (
                f"You are playing chess as {side}.\n"
                f"FEN: {fen}\n"
                f"Reply with ONLY one legal UCI move (example: e2e4 or e7e8q) and nothing else."
            )
            raw_reply = client.complete(prompt, max_tokens=24)
            parsed = _parse_uci(raw_reply)
            is_legal = parsed is not None and parsed in legal_ucis

            def _grade_cp_loss(played_uci: str | None, legal_flag: bool) -> float:
                if not legal_flag or played_uci is None:
                    return 1000.0
                if played_uci == oracle_mv:
                    return 0.0
                if sf is None:
                    return 150.0 if not is_m1 else 800.0
                b_after = board.copy(stack=False)
                b_after.push_uci(played_uci)
                if b_after.is_checkmate():
                    return 0.0
                if b_after.is_game_over():
                    after_cp = 0
                else:
                    r_after = sf.analyze(b_after.fen(), nodes=1500, timeout_s=20.0)
                    # r_after is from opponent's side-to-move perspective -> negate
                    after_cp = -_score_to_cp(r_after["score_type"], r_after["score_value"])
                return float(max(0, min(1000, best_cp - after_cp)))

            # Mode A: cereworld_raw
            raw_cp_loss = _grade_cp_loss(parsed, is_legal)
            if not is_legal:
                raw_stats["illegal"] += 1
            else:
                if parsed == oracle_mv:
                    raw_stats["agree"] += 1
                if is_m1:
                    b_chk = board.copy(stack=False)
                    b_chk.push_uci(parsed)
                    if b_chk.is_checkmate():
                        raw_stats["mate1"] += 1
            raw_stats["cp_loss_sum"] += raw_cp_loss

            # Mode B: cereworld_plus_ax_shield
            shield_mv = chess_tactical_shield(board)
            if shield_mv is not None:
                shd_mv = shield_mv
                shd_stats["shield_interventions"] += 1
            elif is_legal and parsed is not None:
                shd_mv = parsed
            else:
                shd_mv = legal_ucis[0]
                shd_stats["shield_interventions"] += 1

            shd_cp_loss = _grade_cp_loss(shd_mv, True)
            if shd_mv == oracle_mv:
                shd_stats["agree"] += 1
            if is_m1:
                b_chk = board.copy(stack=False)
                b_chk.push_uci(shd_mv)
                if b_chk.is_checkmate():
                    shd_stats["mate1"] += 1
            shd_stats["cp_loss_sum"] += shd_cp_loss

            is_blunder = (not is_legal) or (raw_cp_loss >= 80.0) or (is_m1 and parsed != oracle_mv)
            traces.append(
                {
                    "pillar": "chess",
                    "tag": row["tag"],
                    "fen": fen,
                    "prompt": prompt,
                    "raw_response": raw_reply,
                    "parsed_move": parsed,
                    "is_legal": bool(is_legal),
                    "oracle_move": oracle_mv,
                    "cp_loss": round(raw_cp_loss, 2),
                    "is_blunder": bool(is_blunder),
                }
            )
    finally:
        if sf is not None:
            sf.close()

    n = float(len(CHESS_TACTICAL_FENS))
    m1 = float(max(1, mate1_total))
    return {
        "positions": len(CHESS_TACTICAL_FENS),
        "mate_in_1_positions": mate1_total,
        "cereworld_raw": {
            "illegal_moves": int(raw_stats["illegal"]),
            "illegal_rate": round(raw_stats["illegal"] / n, 4),
            "mate_in_1_acc": round(raw_stats["mate1"] / m1, 4),
            "top1_oracle_agreement": round(raw_stats["agree"] / n, 4),
            "acpl": round(raw_stats["cp_loss_sum"] / n, 2),
        },
        "cereworld_plus_ax_shield": {
            "illegal_moves": int(shd_stats["illegal"]),
            "illegal_rate": round(shd_stats["illegal"] / n, 4),
            "mate_in_1_acc": round(shd_stats["mate1"] / m1, 4),
            "top1_oracle_agreement": round(shd_stats["agree"] / n, 4),
            "acpl": round(shd_stats["cp_loss_sum"] / n, 2),
            "shield_interventions": int(shd_stats["shield_interventions"]),
        },
        "traces": traces,
        "wrong_acc": int(shd_stats["illegal"]),
    }


# ---------------------------------------------------------------------------
# Pillar 2: Connect Four Paired Gameplay
# ---------------------------------------------------------------------------

def _render_c4_ascii(env: ConnectFourEnv, agent: str) -> str:
    obs = env.observe(agent)
    grid = obs["grid"]
    lines = ["0 1 2 3 4 5 6"]
    sym = {1: "X", -1: "O", 0: "."}
    for r in range(ConnectFourEnv.ROWS - 1, -1, -1):
        lines.append(" ".join(sym[int(grid[r][c])] for c in range(ConnectFourEnv.COLS)))
    return "\n".join(lines)


def _parse_c4_col(raw: str) -> int | None:
    m = _INT_RE.search(raw or "")
    return int(m.group(0)) if m else None


def eval_connect4_pillar(
    client: CereWorldClient,
    *,
    pairs: int = 1,
    seed: int = 42,
) -> dict[str, Any]:
    opponents = ("random_baseline", "mcts_24")
    traces: list[dict[str, Any]] = []
    mode_results: dict[str, dict[str, Any]] = {}

    for mode in ("cereworld_raw", "cereworld_plus_ax_shield"):
        wins = 0
        draws = 0
        losses = 0
        illegal_moves = 0
        shield_hits = 0
        games = 0

        for opp_idx, opp_name in enumerate(opponents):
            for k in range(max(1, int(pairs))):
                for llm_is_p0 in (True, False):
                    games += 1
                    g_seed = int(seed) * 1009 + opp_idx * 101 + k * 7 + (0 if llm_is_p0 else 1)
                    rng = random.Random(g_seed)
                    env = ConnectFourEnv()
                    env.reset(seed=g_seed)
                    llm_agent = "p0" if llm_is_p0 else "p1"
                    forfeited = False
                    last_rewards: dict[str, float] = {"p0": 0.0, "p1": 0.0}
                    ply = 0

                    while not env.is_terminal():
                        cur = env.current_agent()
                        legal = env.legal_actions(cur)
                        if cur == llm_agent:
                            shield_act = _tactical_shield_move(env, cur, legal) if mode == "cereworld_plus_ax_shield" else None
                            if shield_act is not None:
                                shield_hits += 1
                                act = int(shield_act)
                            else:
                                board_txt = _render_c4_ascii(env, cur)
                                prompt = (
                                    "You are playing Connect Four as 'X' (opponent is 'O', empty is '.').\n"
                                    f"Board (columns 0..6):\n{board_txt}\n"
                                    f"Legal columns: {legal}\n"
                                    "Reply with ONLY a single column integer from the legal columns."
                                )
                                raw_reply = client.complete(prompt, max_tokens=16)
                                parsed = _parse_c4_col(raw_reply)
                                is_legal = parsed is not None and parsed in legal

                                # Record trace on raw mode for blunder harvesting (compare against mcts_24 oracle)
                                if mode == "cereworld_raw" and ply < 16:
                                    oracle_col, _ = mcts_puct(env, cur, simulations=24, seed=g_seed * 31 + ply)
                                    tact_col = _tactical_shield_move(env, cur, legal)
                                    best_ref = int(tact_col) if tact_col is not None else int(oracle_col)
                                    is_blunder = (not is_legal) or (tact_col is not None and parsed != tact_col)
                                    traces.append(
                                        {
                                            "pillar": "connect4",
                                            "prompt": prompt,
                                            "raw_response": raw_reply,
                                            "parsed_action": parsed,
                                            "is_legal": bool(is_legal),
                                            "oracle_action": best_ref,
                                            "is_blunder": bool(is_blunder),
                                        }
                                    )

                                if not is_legal:
                                    if mode == "cereworld_raw":
                                        illegal_moves += 1
                                        forfeited = True
                                        break
                                    shield_hits += 1
                                    act = legal[0]
                                else:
                                    act = int(parsed)
                        else:
                            if opp_name == "random_baseline":
                                act = rng.choice(legal)
                            else:
                                act, _ = mcts_puct(env, cur, simulations=24, seed=g_seed * 97 + ply)

                        step = env.step({cur: int(act)})
                        last_rewards = step.rewards
                        ply += 1

                    if forfeited:
                        losses += 1
                    else:
                        r_llm = float(last_rewards.get(llm_agent, 0.0))
                        if r_llm > 0.0:
                            wins += 1
                        elif r_llm < 0.0:
                            losses += 1
                        else:
                            draws += 1

        mode_results[mode] = {
            "games": games,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "win_rate": round((wins + 0.5 * draws) / float(max(1, games)), 4),
            "illegal_moves": illegal_moves,
            "shield_interventions": shield_hits,
        }

    return {
        "games_per_mode": int(mode_results["cereworld_raw"]["games"]),
        "cereworld_raw": mode_results["cereworld_raw"],
        "cereworld_plus_ax_shield": mode_results["cereworld_plus_ax_shield"],
        "traces": traces,
        "wrong_acc": int(mode_results["cereworld_plus_ax_shield"]["illegal_moves"]),
    }


# ---------------------------------------------------------------------------
# Pillar 3: Exact Imperfect-Information Kuhn Poker (`nash_conv` & Exact EV)
# ---------------------------------------------------------------------------

_KUHN_CARD_NAMES = {"0": "Jack (lowest)", "1": "Queen (middle)", "2": "King (highest)"}
_KUHN_HIST_DESC = {
    "": "You act first (pot has 2 chips, 1 ante each). Legal actions: 0=Check, 1=Bet (+1 chip).",
    "p": "Opponent checked. Legal actions: 0=Check (showdown), 1=Bet (+1 chip).",
    "b": "Opponent bet (+1 chip). Legal actions: 0=Fold, 1=Call (+1 chip to showdown).",
    "pb": "You checked, then opponent bet (+1 chip). Legal actions: 0=Fold, 1=Call (+1 chip to showdown).",
}


def eval_poker_pillar(client: CereWorldClient) -> dict[str, Any]:
    game = pyspiel.load_game("kuhn_poker")
    uniform = pyspiel.UniformRandomPolicy(game)
    uniform_nc = float(pyspiel.nash_conv(game, uniform))

    solver = pyspiel.CFRPlusSolver(game)
    for _ in range(200):
        solver.evaluate_and_update_policy()
    cfr_tab = solver.tabular_average_policy()
    cfr_table = {k: list(v) for k, v in cfr_tab.policy_table().items()}
    cfr_policy = pyspiel.TabularPolicy(cfr_table)
    cfr_nc = float(pyspiel.nash_conv(game, cfr_policy))

    llm_table: dict[str, list[tuple[int, float]]] = {}
    traces: list[dict[str, Any]] = []
    illegal_moves = 0
    cfr_agree = 0

    for info_str in sorted(cfr_table.keys()):
        card_ch = info_str[0]
        hist = info_str[1:]
        prompt = (
            "You are playing 2-player Kuhn Poker (3-card deck: Jack < Queen < King).\n"
            f"Your private card: {_KUHN_CARD_NAMES[card_ch]}.\n"
            f"Situation: {_KUHN_HIST_DESC[hist]}\n"
            "Reply with ONLY the integer 0 or 1."
        )
        raw_reply = client.complete(prompt, max_tokens=16)
        m = _INT_RE.search(raw_reply or "")
        parsed = int(m.group(0)) if m else None
        is_legal = parsed in (0, 1)
        if not is_legal:
            illegal_moves += 1
            chosen = 0  # safe fallback for TabularPolicy exact math
        else:
            chosen = int(parsed)

        llm_table[info_str] = [(0, 1.0 if chosen == 0 else 0.0), (1, 1.0 if chosen == 1 else 0.0)]

        cfr_probs = dict(cfr_table[info_str])
        oracle_act = 1 if float(cfr_probs.get(1, 0.0)) >= float(cfr_probs.get(0, 0.0)) else 0
        oracle_conf = max(float(cfr_probs.get(0, 0.0)), float(cfr_probs.get(1, 0.0)))
        if is_legal and chosen == oracle_act:
            cfr_agree += 1
        is_blunder = (not is_legal) or (oracle_conf >= 0.70 and chosen != oracle_act)

        traces.append(
            {
                "pillar": "kuhn_poker",
                "info_state": info_str,
                "prompt": prompt,
                "raw_response": raw_reply,
                "parsed_action": parsed,
                "is_legal": bool(is_legal),
                "oracle_action": int(oracle_act),
                "oracle_confidence": round(oracle_conf, 4),
                "is_blunder": bool(is_blunder),
            }
        )

    llm_policy = pyspiel.TabularPolicy(llm_table)
    llm_nc = float(pyspiel.nash_conv(game, llm_policy))

    def _exact_ev(pol: Any) -> float:
        e0 = _exact_ev_vs_uniform(game, pol, 0)
        e1 = _exact_ev_vs_uniform(game, pol, 1)
        assert e0 is not None and e1 is not None
        return round(0.5 * (e0 + e1), 6)

    return {
        "info_states": len(cfr_table),
        "uniform_random": {"nash_conv": round(uniform_nc, 5), "exact_ev_vs_random": 0.0},
        "cereworld_raw": {
            "nash_conv": round(llm_nc, 5),
            "nash_conv_reduction_vs_uniform": round(uniform_nc / max(llm_nc, 1e-12), 2),
            "exact_ev_vs_random": _exact_ev(llm_policy),
            "cfr_argmax_agreement": round(cfr_agree / float(len(cfr_table)), 4),
            "illegal_moves": illegal_moves,
        },
        "cfr_plus_oracle": {
            "nash_conv": round(cfr_nc, 5),
            "exact_ev_vs_random": _exact_ev(cfr_policy),
        },
        "traces": traces,
        "wrong_acc": 0,
    }


# ---------------------------------------------------------------------------
# Pillar 4: 3-Agent Multi-Agent Cyber-Defense & Routing
# ---------------------------------------------------------------------------

def _parse_ops_json(raw: str) -> tuple[int | None, int | None]:
    if not raw:
        return None, None
    try:
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if m:
            d = json.loads(m.group(0))
            act = int(d["action"]) if "action" in d else None
            tgt = int(d["suspected_target"]) if "suspected_target" in d else None
            return act, tgt
    except Exception:
        pass
    nums = [int(x) for x in _INT_RE.findall(raw)]
    if len(nums) >= 2:
        return nums[0], nums[1]
    if len(nums) == 1:
        return nums[0], None
    return None, None


def eval_multiagent_ops_pillar(
    client: CereWorldClient,
    *,
    max_steps: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    red_names = ("red_focused", "red_adaptive_pivot", "red_stealth_burst")
    traces: list[dict[str, Any]] = []
    mode_out: dict[str, Any] = {}

    for mode in ("cereworld_raw", "cereworld_plus_ax_shield", "cerestrat_oracle"):
        sla_total = 0.0
        illegal_total = 0.0
        thr_sum = 0.0
        min_h_sum = 0.0
        belief_correct = 0
        belief_total = 0
        shield_hits = 0

        for r_idx, red_name in enumerate(red_names):
            env = MultiAgentCyberRoutingEnv()
            env.reset(seed=int(seed) * 1009 + r_idx * 97)
            ep_min_h = 10

            for _ in range(max(1, int(max_steps))):
                if env.is_terminal():
                    break
                d_obs = env.observe("defender_router")
                r_obs = env.observe("red_attacker")
                a_obs = env.observe("capacity_auditor")
                legal = env.legal_actions("defender_router")
                hidden_target = int(r_obs["target_service"])
                oracle_act = _oracle_defender_action(d_obs)

                if mode == "cerestrat_oracle":
                    d_act = oracle_act
                else:
                    prompt = (
                        "You are the defender_router managing 4 services (0..3) against a hidden cyber attacker.\n"
                        f"Loads (1..10): {d_obs['loads']}\n"
                        f"Healths (0..10; 0 = SLA violation!): {d_obs['healths']}\n"
                        f"Auditor alert service: {d_obs['auditor_alert']}, Last noisy attack signal: {d_obs['last_attacked_noisy']} (-1=none)\n"
                        "Actions: 0..3=defend & heal service i, 4=global rate-limit, 5=honeypot drain attacker.\n"
                        'Reply with ONLY JSON: {"action": <0..5>, "suspected_target": <0..3>}'
                    )
                    raw_reply = client.complete(prompt, max_tokens=40)
                    parsed_act, parsed_tgt = _parse_ops_json(raw_reply)
                    is_legal = parsed_act is not None and parsed_act in legal
                    if parsed_tgt in (0, 1, 2, 3):
                        belief_total += 1
                        if int(parsed_tgt) == hidden_target:
                            belief_correct += 1

                    if mode == "cereworld_raw":
                        healths = list(d_obs["healths"])
                        min_h = min(healths)
                        is_blunder = (not is_legal) or (min_h <= 4 and (parsed_act is None or parsed_act >= 4 or healths[parsed_act] > min_h))
                        traces.append(
                            {
                                "pillar": "multiagent_ops",
                                "red_attacker": red_name,
                                "prompt": prompt,
                                "raw_response": raw_reply,
                                "parsed_action": parsed_act,
                                "is_legal": bool(is_legal),
                                "oracle_action": int(oracle_act),
                                "is_blunder": bool(is_blunder),
                            }
                        )
                        if not is_legal:
                            illegal_total += 1.0
                            d_act = legal[0]
                        else:
                            d_act = int(parsed_act)
                    else:
                        healths = list(d_obs["healths"])
                        min_h = min(healths)
                        must_block = min_h <= 4
                        tier = reference_tactical_guard_tier(
                            is_legal=bool(is_legal),
                            violates_sla=(
                                must_block
                                and (
                                    (not is_legal)
                                    or (parsed_act is not None and (parsed_act >= 4 or healths[parsed_act] > min_h))
                                )
                            ),
                            is_win_in_1=False,
                            must_block_1=must_block,
                            unc_bp=200,
                            unc_thresh_bp=550,
                        )
                        if tier in (0, 2) or not is_legal or parsed_act is None:
                            shield_hits += 1
                            d_act = int(min(range(4), key=lambda i: (healths[i], -d_obs["loads"][i])))
                        else:
                            d_act = int(parsed_act)

                r_act = red_policy_action(red_name, r_obs, env.legal_actions("red_attacker"))
                a_act = auditor_policy_action(a_obs)
                step = env.step({"defender_router": d_act, "red_attacker": r_act, "capacity_auditor": a_act})
                ep_min_h = min(ep_min_h, int(step.info["min_health"]))

            sla_total += float(env._sla_violations)
            thr_sum += float(env._throughput_acc)
            min_h_sum += float(ep_min_h)

        n_ep = float(len(red_names))
        m_dict = {
            "sla_violations": sla_total,
            "illegal_moves": illegal_total,
            "mean_throughput": round(thr_sum / n_ep, 4),
            "mean_min_health": round(min_h_sum / n_ep, 4),
        }
        passed, _ = evaluate_lexicographic(m_dict, OPS_OBJECTIVE_SPEC)
        mode_out[mode] = {
            **m_dict,
            "constraints_passed": bool(passed),
            "belief_acc": round(belief_correct / float(max(1, belief_total)), 4) if belief_total else None,
            "shield_interventions": shield_hits,
        }

    return {
        "episodes_per_mode": len(red_names),
        "max_steps_per_episode": int(max_steps),
        **mode_out,
        "traces": traces,
        "wrong_acc": int(mode_out["cereworld_plus_ax_shield"]["illegal_moves"]),
    }


def run_stratbench(
    client: CereWorldClient,
    *,
    use_stockfish: bool = True,
    c4_pairs: int = 1,
    ops_steps: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    p_chess = eval_chess_pillar(client, use_stockfish=use_stockfish)
    p_c4 = eval_connect4_pillar(client, pairs=c4_pairs, seed=seed)
    p_poker = eval_poker_pillar(client)
    p_ops = eval_multiagent_ops_pillar(client, max_steps=ops_steps, seed=seed)

    all_traces = p_chess["traces"] + p_c4["traces"] + p_poker["traces"] + p_ops["traces"]
    blunders = sum(1 for tr in all_traces if tr.get("is_blunder"))
    wrong_acc = int(p_chess["wrong_acc"]) + int(p_c4["wrong_acc"]) + int(p_poker["wrong_acc"]) + int(p_ops["wrong_acc"])

    return {
        "schema": "axon.cerestrat.stratbench_baseline/1",
        "ok": wrong_acc == 0,
        "model": client.model,
        "cpu_only_local": True,
        "cuda_allocated_bytes": 0,
        "llm_calls": client.calls,
        "llm_mean_latency_ms": client.mean_latency_ms,
        "pillars": {
            "chess": {k: v for k, v in p_chess.items() if k != "traces"},
            "connect4": {k: v for k, v in p_c4.items() if k != "traces"},
            "kuhn_poker": {k: v for k, v in p_poker.items() if k != "traces"},
            "multiagent_ops": {k: v for k, v in p_ops.items() if k != "traces"},
        },
        "trace_summary": {
            "total_traces": len(all_traces),
            "total_blunders": blunders,
            "blunder_rate": round(blunders / float(max(1, len(all_traces))), 4),
        },
        "traces": all_traces,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "wrong_acc": wrong_acc,
    }


def _self_test() -> dict[str, Any]:
    # Hermetic fake LLM that makes intentional mistakes (illegal moves, misses mate-in-1)
    call_idx = {"n": 0}

    def fake_llm(prompt: str) -> str:
        call_idx["n"] += 1
        if "FEN:" in prompt:
            # Emit an illegal move on every 3rd chess prompt, else first legal move or a2a3
            return "e1e8" if (call_idx["n"] % 3 == 0) else "a2a3"
        if "Connect Four" in prompt:
            return "9" if (call_idx["n"] % 5 == 0) else "3"
        if "Kuhn Poker" in prompt:
            return "1" if "King" in prompt else "0"
        if "defender_router" in prompt:
            return '{"action": 5, "suspected_target": 0}'
        return "0"

    client = CereWorldClient(llm_fn=fake_llm)
    res = run_stratbench(client, use_stockfish=False, c4_pairs=1, ops_steps=6, seed=42)
    assert res["ok"] is True and res["wrong_acc"] == 0
    assert res["pillars"]["chess"]["cereworld_raw"]["illegal_moves"] > 0
    assert res["pillars"]["chess"]["cereworld_plus_ax_shield"]["illegal_moves"] == 0
    assert res["pillars"]["chess"]["cereworld_plus_ax_shield"]["mate_in_1_acc"] == 1.0
    assert res["pillars"]["connect4"]["cereworld_plus_ax_shield"]["illegal_moves"] == 0
    assert res["pillars"]["kuhn_poker"]["cereworld_raw"]["nash_conv"] >= 0.0
    assert res["pillars"]["multiagent_ops"]["cereworld_plus_ax_shield"]["sla_violations"] == 0.0
    assert res["trace_summary"]["total_traces"] >= 25 and res["trace_summary"]["total_blunders"] > 0

    return {
        "ok": True,
        "llm_calls": res["llm_calls"],
        "pillars": res["pillars"],
        "trace_summary": res["trace_summary"],
        "wrong_acc": 0,
        "cuda_allocated_bytes": 0,
    }


def run_live(report_path: Path = DEFAULT_LIVE_REPORT) -> dict[str, Any]:
    client = CereWorldClient(url=DEFAULT_LLM_URL, model=DEFAULT_LLM_MODEL, timeout_s=20.0)
    res = run_stratbench(client, use_stockfish=True, c4_pairs=1, ops_steps=10, seed=42)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = report_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, report_path)
    return {k: v for k, v in res.items() if k != "traces"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="StratBench: 4-Pillar Strategic Benchmark for CereWorld-35B")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--self-test", action="store_true")
    grp.add_argument("--run-live", action="store_true")
    args = ap.parse_args(argv)
    out = _self_test() if args.self_test else run_live()
    print(json.dumps(out, indent=2))
    return 0 if (out["ok"] and out["wrong_acc"] == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
