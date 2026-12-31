#!/usr/bin/env python3
"""Unified `cerestrat` CLI (USIE §18): env list / decide / shadow / status / --self-test."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

CANONICAL_ENVS = (
    "game.tictactoe.v1", "game.connect4.v1", "game.chess.uci.v1",
    "game.go.gtp.v1", "game.kuhn_poker.v1", "game.leduc_poker.v1",
    "ops.multiagent_cyber_routing.v1",
    "biz.management_sim.v1", "fin.paper_market.v1", "gtm.funnel_sim.v1",
    "byod.dsl.v1",
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _gw() -> "CereStratGateway":
    from tools.cerestrat.gateway import CereStratGateway
    return CereStratGateway(use_external_engines=False, allow_untrained=True)


def _print_json(obj: dict) -> None:
    print(json.dumps(obj, default=str, ensure_ascii=False))


def cmd_env_list(args: argparse.Namespace) -> int:
    _print_json({"environments": list(CANONICAL_ENVS), "count": len(CANONICAL_ENVS)})
    return 0


def cmd_decide(args: argparse.Namespace) -> int:
    obs = json.loads(args.obs_json) if args.obs_json else {}
    res = _gw().decide(domain=args.domain, observation=obs, budget_ms=float(args.budget_ms))
    _print_json(res)
    return 0


def cmd_shadow(args: argparse.Namespace) -> int:
    obs = json.loads(args.obs_json) if args.obs_json else {}
    prod = json.loads(args.prod_action) if args.prod_action is not None else None
    res = _gw().shadow_evaluate(
        domain=args.domain, observation=obs, production_action=prod, budget_ms=float(args.budget_ms),
        dpo_out=Path("/tmp/cerestrat_dpo.jsonl"),
    )
    _print_json(res)
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    from tools.cerestrat.gateway import build_operator_status
    _print_json(build_operator_status())
    return 0


def cmd_self_test(args: argparse.Namespace) -> int:
    from tools.cerestrat.gateway import CereStratGateway, SUPPORTED_DOMAINS, build_operator_status

    # 1) env list: canonical environment registry
    assert len(CANONICAL_ENVS) == 11
    assert "game.chess.uci.v1" in CANONICAL_ENVS and "ops.multiagent_cyber_routing.v1" in CANONICAL_ENVS
    assert "biz.management_sim.v1" in CANONICAL_ENVS and "byod.dsl.v1" in CANONICAL_ENVS

    # 2) hermetic decide
    with TemporaryDirectory() as td:
        dpo = Path(td) / "dpo.jsonl"
        gw = CereStratGateway(use_external_engines=False, allow_untrained=True)
        r = gw.decide("chess", {"fen": "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1"}, budget_ms=100.0)
        assert r["action"] == "d1d8", r  # Qxh7# (formal engine: checkmate-in-1)
        # business management sim (solvency-shielded policy)
        r_biz = gw.decide("business", {"initial_cash": 12000.0, "initial_customers": 120})
        assert r_biz["ok"] is True and isinstance(r_biz.get("action"), int) and r_biz["action"] in (0, 1, 2, 3, 4, 5), r_biz

        # 3) shadow: illegal prod action -> regret_flag True
        s = gw.shadow_evaluate(
            "chess",
            {"fen": "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1"},
            "e1e8", budget_ms=100.0, dpo_out=dpo,
        )
        assert s["regret_flag"] is True, s
        assert s["dpo_harvested"] is True, s
        assert dpo.is_file() and dpo.stat().st_size > 0

    st = build_operator_status()
    assert st["ok"] is True
    assert st["wrong_acc"] == 0
    assert st["cuda_allocated_bytes"] == 0

    print(json.dumps({"ok": True, "wrong_acc": 0, "cuda_allocated_bytes": 0}))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cerestrat", description="Unified CereStrat CLI (USIE §18)")
    sub = ap.add_subparsers(dest="cmd")

    sp = sub.add_parser("env", help="Environment registry operations")
    env_sub = sp.add_subparsers(dest="sub")
    env_sub.add_parser("list", help="List all registered environments")

    sp = sub.add_parser("decide", help="One-shot bounded decision")
    sp.add_argument("--domain", required=True)
    sp.add_argument("--obs-json", default="{}")
    sp.add_argument("--budget-ms", default=100.0, type=float)

    sp = sub.add_parser("shadow", help="Shadow-evaluate production action vs oracle")
    sp.add_argument("--domain", required=True)
    sp.add_argument("--obs-json", default="{}")
    sp.add_argument("--prod-action", default=None)
    sp.add_argument("--budget-ms", default=100.0, type=float)

    sub.add_parser("status", help="Build operator status report")

    ap.add_argument("--self-test", action="store_true", help="Run hermetic self-test")

    args = ap.parse_args(argv)
    if args.self_test:
        return cmd_self_test(args)
    if args.cmd == "env":
        if args.sub == "list":
            return cmd_env_list(args)
        ap.print_help()
        return 2
    if args.cmd == "decide":
        return cmd_decide(args)
    if args.cmd == "shadow":
        return cmd_shadow(args)
    if args.cmd == "status":
        return cmd_status(args)
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())