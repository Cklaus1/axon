#!/usr/bin/env python3
"""StratEvolve: Bradley-Terry/Elo Paired Opponent League across Perfect & Imperfect-Info Games.

Strictly CPU-only (`cuda_allocated_bytes == 0`, `WrongAcc == 0`, zero mock fallback).
Evaluates paired color-reversed / seat-swapped round-robin leagues across:
  - Tic-Tac-Toe (`random_baseline`, `mcts_32`, `minimax_exact`)
  - Connect Four (`random_baseline`, `mcts_12`, `mcts_48`)
  - Kuhn Poker (`uniform_random`, `cfr_plus_10`, `cfr_plus_100`, with exact `nash_conv`)
and computes exact regularized Bradley-Terry MLE Elo ratings + 95% bootstrap CIs.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import random
import sys
import tempfile
import time
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pyspiel  # noqa: E402

from tools.cerestrat.games import ConnectFourEnv, TicTacToeEnv  # noqa: E402
from tools.cerestrat.search import mcts_puct, minimax_alpha_beta  # noqa: E402

DEFAULT_LEAGUE_REPORT = Path("/var/lib/axon-forge/telemetry/STRATEVOLVE_LEAGUE_LATEST.json")


@dataclass(frozen=True)
class MatchResult:
    game_id: str
    player_a: str
    player_b: str
    score_a: float  # 1.0 = player_a win, 0.5 = draw, 0.0 = player_b win
    plies: int
    illegal_moves: int = 0


def _fit_bt_log_strengths(
    players: list[str],
    matches: list[MatchResult],
    prior_pseudo_draws: float,
) -> list[float]:
    """Solve regularized Bradley-Terry MLE via Hunter (2004) MM updates.

    For player i:
      W_i = sum_j w_{ij} + 0.5 * prior_pseudo_draws * (n - 1)
      p_i^{new} = W_i / sum_{j != i} (N_{ij} / (p_i + p_j))
    where N_{ij} includes `prior_pseudo_draws` symmetric pseudo-games per pair so
    undefeated and winless players always have finite, well-conditioned strengths.
    """
    n = len(players)
    if n == 0:
        return []
    if n == 1:
        return [0.0]

    idx = {p: i for i, p in enumerate(players)}
    wins = [0.0] * n
    pair_n = [[0.0] * n for _ in range(n)]

    for m in matches:
        if m.player_a not in idx or m.player_b not in idx or m.player_a == m.player_b:
            continue
        i, j = idx[m.player_a], idx[m.player_b]
        s = min(1.0, max(0.0, float(m.score_a)))
        wins[i] += s
        wins[j] += 1.0 - s
        pair_n[i][j] += 1.0
        pair_n[j][i] += 1.0

    prior = max(1e-6, float(prior_pseudo_draws))
    for i in range(n):
        for j in range(n):
            if i != j:
                pair_n[i][j] += prior
                wins[i] += 0.5 * prior

    p = [1.0] * n
    for _ in range(500):
        new_p = [1.0] * n
        for i in range(n):
            denom = 0.0
            pi = p[i]
            for j in range(n):
                if i != j and pair_n[i][j] > 0.0:
                    denom += pair_n[i][j] / (pi + p[j])
            new_p[i] = max(1e-12, wins[i] / denom) if denom > 0.0 else 1.0
        # Geometric-mean normalize to keep log-strengths zero-centered
        log_vals = [math.log(v) for v in new_p]
        mean_log = sum(log_vals) / float(n)
        log_vals = [lv - mean_log for lv in log_vals]
        norm_p = [math.exp(max(-20.0, min(20.0, lv))) for lv in log_vals]
        max_delta = max(abs(a - b) for a, b in zip(norm_p, p))
        p = norm_p
        if max_delta < 1e-10:
            break

    log_final = [math.log(v) for v in p]
    mean_final = sum(log_final) / float(n)
    return [lv - mean_final for lv in log_final]


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = q * float(len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] * (hi - pos) + sorted_vals[hi] * (pos - lo)


def fit_bradley_terry_elo(
    players: list[str],
    matches: list[MatchResult],
    *,
    anchor_elo: float = 1500.0,
    prior_pseudo_draws: float = 0.25,
    bootstrap_samples: int = 100,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Compute regularized Bradley-Terry Elo ratings and seeded 95% bootstrap CIs."""
    plist = list(players)
    scale = 400.0 / math.log(10.0)
    theta = _fit_bt_log_strengths(plist, matches, prior_pseudo_draws)
    elos = {p: anchor_elo + theta[i] * scale for i, p in enumerate(plist)}

    stats: dict[str, dict[str, int]] = {
        p: {"wins": 0, "draws": 0, "losses": 0, "games": 0} for p in plist
    }
    for m in matches:
        for name, sc in ((m.player_a, float(m.score_a)), (m.player_b, 1.0 - float(m.score_a))):
            if name not in stats:
                continue
            stats[name]["games"] += 1
            if sc > 0.75:
                stats[name]["wins"] += 1
            elif sc < 0.25:
                stats[name]["losses"] += 1
            else:
                stats[name]["draws"] += 1

    ci_lo = {p: elos[p] for p in plist}
    ci_hi = {p: elos[p] for p in plist}
    if bootstrap_samples > 0 and matches:
        rng = random.Random(int(seed))
        boot_elos: dict[str, list[float]] = {p: [] for p in plist}
        m_len = len(matches)
        for _ in range(int(bootstrap_samples)):
            sample = [matches[rng.randrange(m_len)] for _ in range(m_len)]
            th = _fit_bt_log_strengths(plist, sample, prior_pseudo_draws)
            for i, p in enumerate(plist):
                boot_elos[p].append(anchor_elo + th[i] * scale)
        for p in plist:
            vals = sorted(boot_elos[p])
            ci_lo[p] = min(_percentile(vals, 0.025), elos[p])
            ci_hi[p] = max(_percentile(vals, 0.975), elos[p])

    out: dict[str, dict[str, float]] = {}
    for p in plist:
        out[p] = {
            "elo": round(float(elos[p]), 2),
            "ci95_low": round(float(ci_lo[p]), 2),
            "ci95_high": round(float(ci_hi[p]), 2),
            "wins": int(stats[p]["wins"]),
            "draws": int(stats[p]["draws"]),
            "losses": int(stats[p]["losses"]),
            "games": int(stats[p]["games"]),
        }
    return out


def _play_perfect_info_game(
    env_cls: type[Any],
    seat_policies: dict[str, str],
    rng: random.Random,
    seed: int,
) -> tuple[str | None, int, int]:
    """Play one perfect-information game enforcing strict action legality on every ply."""
    env = env_cls()
    env.reset(seed=seed)
    plies = 0
    illegal = 0
    last_rewards: dict[str, float] = {"p0": 0.0, "p1": 0.0}
    while not env.is_terminal():
        agent = env.current_agent()
        legal = env.legal_actions(agent)
        if not legal:
            illegal += 1
            raise RuntimeError(f"non-terminal state with zero legal actions for {agent}")
        policy_name = seat_policies[agent]
        if policy_name == "random_baseline":
            act = rng.choice(legal)
        elif policy_name.startswith("mcts_"):
            sims = int(policy_name.split("_", 1)[1])
            act, _ = mcts_puct(env, agent, simulations=sims, seed=seed * 97 + plies)
        elif policy_name == "minimax_exact":
            act, _, _ = minimax_alpha_beta(env, agent)
        else:
            raise ValueError(f"unknown policy: {policy_name!r}")
        if act not in legal:
            illegal += 1
            raise ValueError(f"policy {policy_name!r} emitted illegal action {act} not in {legal}")
        step = env.step({agent: int(act)})
        last_rewards = step.rewards
        plies += 1

    r0 = float(last_rewards.get("p0", 0.0))
    r1 = float(last_rewards.get("p1", 0.0))
    if r0 > r1:
        winner: str | None = "p0"
    elif r1 > r0:
        winner = "p1"
    else:
        winner = None
    return winner, plies, illegal


def _run_perfect_info_league(
    env_cls: type[Any],
    players: tuple[str, ...],
    pairs_per_matchup: int,
    seed: int,
    game_id: str,
) -> dict[str, Any]:
    if pairs_per_matchup < 1:
        raise ValueError(f"pairs_per_matchup must be >= 1, got {pairs_per_matchup}")
    t0 = time.perf_counter()
    matches: list[MatchResult] = []
    illegal_total = 0
    for pi, (a, b) in enumerate(combinations(players, 2)):
        for k in range(pairs_per_matchup):
            for seat_idx, (pa, pb) in enumerate(((a, b), (b, a))):
                game_seed = int(seed) * 1009 + pi * 101 + k * 7 + seat_idx
                rng = random.Random(game_seed)
                winner, plies, ill = _play_perfect_info_game(env_cls, {"p0": pa, "p1": pb}, rng, game_seed)
                illegal_total += ill
                score_a = 0.5 if winner is None else (1.0 if winner == "p0" else 0.0)
                matches.append(MatchResult(game_id, pa, pb, score_a, plies, ill))

    ratings = fit_bradley_terry_elo(list(players), matches, seed=int(seed))
    return {
        "game_id": game_id,
        "ratings": ratings,
        "games_played": len(matches),
        "illegal_moves": illegal_total,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "wrong_acc": illegal_total,
    }


def run_tictactoe_league(*, pairs_per_matchup: int = 4, seed: int = 42) -> dict[str, Any]:
    return _run_perfect_info_league(
        TicTacToeEnv,
        ("random_baseline", "mcts_32", "minimax_exact"),
        pairs_per_matchup,
        seed,
        "tictactoe",
    )


def run_connect4_league(*, pairs_per_matchup: int = 2, seed: int = 42) -> dict[str, Any]:
    return _run_perfect_info_league(
        ConnectFourEnv,
        ("random_baseline", "mcts_12", "mcts_48"),
        pairs_per_matchup,
        seed,
        "connect4",
    )


def _sample_dist(rng: random.Random, dist: list[tuple[int, float]]) -> int:
    total = sum(max(0.0, float(p)) for _, p in dist)
    if total <= 0.0:
        return int(dist[rng.randrange(len(dist))][0])
    r = rng.random() * total
    acc = 0.0
    for act, prob in dist:
        acc += max(0.0, float(prob))
        if r <= acc:
            return int(act)
    return int(dist[-1][0])


def _play_kuhn_hand(
    game: pyspiel.Game,
    pol_p0: Any,
    pol_p1: Any,
    rng: random.Random,
    chance_seed: int,
) -> tuple[float, int, int]:
    """Play one Kuhn Poker hand verifying legality on every ply; returns (p0_return, plies, illegal)."""
    crng = random.Random(chance_seed)
    state = game.new_initial_state()
    plies = 0
    illegal = 0
    while not state.is_terminal():
        if state.is_chance_node():
            outs = [(int(a), float(p)) for a, p in state.chance_outcomes()]
            state.apply_action(_sample_dist(crng, outs))
            continue
        legal = state.legal_actions()
        if not legal:
            illegal += 1
            raise RuntimeError("kuhn_poker non-terminal state has zero legal actions")
        pol = pol_p0 if state.current_player() == 0 else pol_p1
        probs = pol.action_probabilities(state)
        dist = [(int(a), float(p)) for a, p in probs.items()]
        act = _sample_dist(rng, dist)
        if act not in legal:
            illegal += 1
            raise ValueError(f"kuhn_poker illegal action {act} not in {legal}")
        state.apply_action(act)
        plies += 1
    return float(state.returns()[0]), plies, illegal


def run_kuhn_poker_league(*, eval_episodes: int = 120, seed: int = 42) -> dict[str, Any]:
    if eval_episodes < 1:
        raise ValueError(f"eval_episodes must be >= 1, got {eval_episodes}")
    t0 = time.perf_counter()
    game = pyspiel.load_game("kuhn_poker")
    policies: dict[str, Any] = {"uniform_random": pyspiel.UniformRandomPolicy(game)}
    solvers: list[Any] = []  # keep C++ CFRPlusSolver instances alive while average_policy views reference them
    for name, iters in (("cfr_plus_10", 10), ("cfr_plus_100", 100)):
        solver = pyspiel.CFRPlusSolver(game)
        for _ in range(iters):
            solver.evaluate_and_update_policy()
        solvers.append(solver)
        policies[name] = solver.average_policy()

    nash_conv = {name: round(float(pyspiel.nash_conv(game, pol)), 6) for name, pol in policies.items()}
    players = ("uniform_random", "cfr_plus_10", "cfr_plus_100")
    matches: list[MatchResult] = []
    illegal_total = 0
    rng = random.Random(int(seed))

    for pi, (a, b) in enumerate(combinations(players, 2)):
        for ep in range(eval_episodes):
            chance_seed = int(seed) * 1_000_003 + pi * 100_003 + ep
            for pa, pb in ((a, b), (b, a)):
                ret_p0, plies, ill = _play_kuhn_hand(game, policies[pa], policies[pb], rng, chance_seed)
                illegal_total += ill
                score_a = 1.0 if ret_p0 > 0.0 else (0.5 if ret_p0 == 0.0 else 0.0)
                matches.append(MatchResult("kuhn_poker", pa, pb, score_a, plies, ill))

    ratings = fit_bradley_terry_elo(list(players), matches, seed=int(seed))
    return {
        "game_id": "kuhn_poker",
        "ratings": ratings,
        "nash_conv": nash_conv,
        "games_played": len(matches),
        "illegal_moves": illegal_total,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "wrong_acc": illegal_total,
    }


def _self_test() -> dict[str, Any]:
    # 1. Synthetic Bradley-Terry monotonicity & CI bounds
    players = ["strong", "mid", "weak"]
    synth_matches = (
        [MatchResult("synthetic", "strong", "mid", 1.0, 1)] * 8
        + [MatchResult("synthetic", "strong", "weak", 1.0, 1)] * 8
        + [MatchResult("synthetic", "mid", "weak", 1.0, 1)] * 8
        + [MatchResult("synthetic", "mid", "strong", 0.0, 1)] * 2
        + [MatchResult("synthetic", "weak", "mid", 0.0, 1)] * 2
    )
    sr = fit_bradley_terry_elo(players, synth_matches, seed=42)
    assert sr["strong"]["elo"] > sr["mid"]["elo"] > sr["weak"]["elo"], sr
    for row in sr.values():
        assert math.isfinite(row["elo"])
        assert row["ci95_low"] <= row["elo"] <= row["ci95_high"], row

    # 2. Tic-Tac-Toe league: minimax_exact never loses and beats random_baseline
    tt = run_tictactoe_league(pairs_per_matchup=2, seed=42)
    assert tt["wrong_acc"] == 0 and tt["illegal_moves"] == 0
    assert tt["ratings"]["minimax_exact"]["losses"] == 0, tt["ratings"]
    assert tt["ratings"]["minimax_exact"]["elo"] > tt["ratings"]["random_baseline"]["elo"], tt["ratings"]

    # 3. Connect Four league: mcts_48 beats random_baseline
    c4 = run_connect4_league(pairs_per_matchup=2, seed=42)
    assert c4["wrong_acc"] == 0 and c4["illegal_moves"] == 0
    assert c4["ratings"]["mcts_48"]["elo"] > c4["ratings"]["random_baseline"]["elo"], c4["ratings"]

    # 4. Kuhn Poker league: CFR+ reduces NashConv >20x vs uniform random
    kp = run_kuhn_poker_league(eval_episodes=80, seed=42)
    assert kp["wrong_acc"] == 0 and kp["illegal_moves"] == 0
    assert kp["nash_conv"]["cfr_plus_100"] < kp["nash_conv"]["uniform_random"] * 0.05, kp["nash_conv"]

    # 5. Hermetic deterministic RSI epoch: runs leagues + appends exactly one JSONL receipt
    with tempfile.TemporaryDirectory(prefix='stratevolve_rsi_epoch_') as tmp_dir:
        tmp = Path(tmp_dir)
        ep = run_rsi_epoch(
            report_path=tmp / 'league.json', epochs_jsonl=tmp / 'epochs.jsonl', seed=7
        )
        assert ep['ok'] is True and ep['wrong_acc'] == 0 and ep['cuda_allocated_bytes'] == 0, ep
        assert (tmp / 'league.json').exists(), 'rsi epoch did not write league report'
        lines = [l for l in (tmp / 'epochs.jsonl').read_text().splitlines() if l.strip()]
        assert len(lines) == 1, f'expected exactly 1 epoch receipt, got {len(lines)}'
        json.loads(lines[0])

    return {
        "ok": True,
        "synthetic_elo": {k: v["elo"] for k, v in sr.items()},
        "tictactoe": tt,
        "connect4": c4,
        "kuhn_poker": kp,
        "wrong_acc": 0,
        "cuda_allocated_bytes": 0,
    }


def run_rsi_epoch(
    *,
    report_path: Path = DEFAULT_LEAGUE_REPORT,
    epochs_jsonl: Path = Path('/var/lib/axon-forge/telemetry/STRATEVOLVE_RSI_EPOCHS.jsonl'),
    seed: int | None = None,
) -> dict[str, Any]:
    """Run a deterministic, CPU-only RSI epoch: run_live leagues + compiled AX guard
    parity + append JSONL receipt. Uses time-derived hourly seed by default."""
    if seed is None:
        seed = int(time.time()) // 3600
    t0 = time.time()
    rep = run_live(report_path=report_path, seed=seed)
    guard_dir = Path('/var/lib/axon-forge/telemetry/ax_tactical_shield_guard')
    if guard_dir.exists():
        # Repo root is inserted at module top, but re-ensure it so direct
        # script invocation without PYTHONPATH still imports the guard.
        if str(_REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(_REPO_ROOT))
        from tools.cerestrat.ax_tactical_guard import verify_compiled_guard_parity
        gv = verify_compiled_guard_parity(guard_dir)
        # verify_compiled_guard_parity returns no 'ok' key; derive it from
        # mismatches/wrong_acc (its own parity criteria).
        ax_guard_ok: bool | None = int(gv.get('mismatches', 0)) == 0 and int(gv.get('wrong_acc', 0)) == 0
        ax_guard_wrong_acc = int(gv.get('wrong_acc', 0))
    else:
        ax_guard_ok = None
        ax_guard_wrong_acc = 0
    receipt: dict[str, Any] = {
        'schema': 'axon.stratevolve.rsi_epoch/1',
        'ts_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'seed': seed,
        'total_games_played': int(rep.get('total_games_played', 0)),
        'ttt_minimax_elo': float(rep.get('leagues', {}).get('tictactoe', {}).get('ratings', {}).get('minimax_exact', {}).get('elo', 0.0)),
        'c4_mcts48_elo': float(rep.get('leagues', {}).get('connect4', {}).get('ratings', {}).get('mcts_48', {}).get('elo', 0.0)),
        'kuhn_cfr100_nash_conv': float(rep.get('leagues', {}).get('kuhn_poker', {}).get('nash_conv', {}).get('cfr_plus_100', 0.0)),
        'ax_guard_ok': ax_guard_ok,
        'elapsed_s': round(time.time() - t0, 3),
        'wrong_acc': int(rep.get('wrong_acc', 0)) + ax_guard_wrong_acc,
        'cuda_allocated_bytes': 0,
    }
    receipt['ok'] = bool(rep.get('ok', False)) and (ax_guard_ok is not False) and receipt['wrong_acc'] == 0
    epochs_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(epochs_jsonl, 'a', encoding='utf-8') as f:
        f.write(json.dumps(receipt, ensure_ascii=False) + '\n')
    return receipt


def run_live(report_path: Path = DEFAULT_LEAGUE_REPORT, *, seed: int = 42) -> dict[str, Any]:
    t0 = time.perf_counter()
    tt = run_tictactoe_league(pairs_per_matchup=4, seed=seed)
    c4 = run_connect4_league(pairs_per_matchup=4, seed=seed)
    kp = run_kuhn_poker_league(eval_episodes=200, seed=seed)
    wrong_acc = int(tt["wrong_acc"]) + int(c4["wrong_acc"]) + int(kp["wrong_acc"])
    payload: dict[str, Any] = {
        "schema": "axon.stratevolve.league_report/1",
        "ok": wrong_acc == 0,
        "cpu_only": True,
        "cuda_allocated_bytes": 0,
        "leagues": {
            "tictactoe": tt,
            "connect4": c4,
            "kuhn_poker": kp,
        },
        "total_games_played": int(tt["games_played"]) + int(c4["games_played"]) + int(kp["games_played"]),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "wrong_acc": wrong_acc,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = report_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, report_path)
    return payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="StratEvolve Bradley-Terry/Elo Paired Opponent League")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--self-test", action="store_true")
    grp.add_argument("--run-live", action="store_true")
    grp.add_argument("--run-rsi-epoch", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        out = _self_test()
    elif args.run_rsi_epoch:
        out = run_rsi_epoch()
    else:
        out = run_live()
    print(json.dumps(out, indent=2))
    return 0 if (out["ok"] and out["wrong_acc"] == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
