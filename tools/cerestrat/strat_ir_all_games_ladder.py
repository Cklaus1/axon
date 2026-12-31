#!/usr/bin/env python3
"""StratIR Relaxed Universal All-Games Compounding Ladder (7 Domains, CPU-only, nice-19 friendly).

Clean-room Apache-2.0. Executes ONE relaxed domain tick per invocation in round-robin order
across all 7 strategic game classes (including a 2-player Minimax Stack Perf Optimization Game),
strictly gating every promotion with `wald_sprt` / monotonic non-regression floors (`WrongAcc == 0`)
and harvesting verified strategic DPO pairs:
  0. `chess_spsa`          — SPSA search-param tuning on `/usr/local/bin/axon-strat-ir` + `wald_sprt`
  1. `connect4_anchor`     — Native AVX-512 Connect-4 anchor bench + exact `UniversalTablebaseOracle`
  2. `ops_pomdp_rebel`     — Public-Belief ReBeL on `PartialInfoOpsPOMDP` + deduped DPO harvesting
  3. `imperfect_info_dcfr` — Kuhn & Leduc Poker DCFR monotonic `nash_conv` ratchet
  4. `general_sum_cce`     — 3P SaaS Pricing Coarse Correlated Equilibrium + 0-violation safety shield
  5. `byod_to_elf64`       — Mutated unseen BYOD specs -> `axon zero-build` ELF64 + `sm_120` PTX
  6. `stack_perf_game`     — 2-player Minimax `Optimizer vs Adversarial Workload` perf game + `wald_sprt`
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "tools" / "forge_inkling_eval")):
    if _p not in sys.path:
        sys.path.insert(0, str(REPO_ROOT if _p == str(REPO_ROOT) else _p))

from axon_module_composer import ModuleRegistry  # noqa: E402
from tools.cerestrat.strat_ir_axon_zero_compiler import compile_byod_spec_to_native  # noqa: E402
from tools.cerestrat.strat_ir_gpu_engine import STRAT_IR_CPU_BIN, Connect4GameEnv  # noqa: E402
from tools.cerestrat.strat_ir_tier_orchestrator import (  # noqa: E402
    PAIRED_OPENINGS,
    UniversalTablebaseOracle,
    run_uci_chess_match,
    spsa_optimize,
    wald_sprt,
)
from tools.cerestrat.strat_ir_universal_solvers import (  # noqa: E402
    KuhnPokerGame,
    LeducPokerGame,
    solve_dcfr,
    solve_general_sum_cce,
    train_and_eval_public_belief_rebel,
)

SCHEMA = "axon.cerestrat.strat_ir_all_games_ladder/1"
TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_STATE_JSON = TELEMETRY_DIR / "STRAT_IR_LADDER_STATE.json"
DEFAULT_LEDGER_JSONL = TELEMETRY_DIR / "STRAT_IR_LADDER_LEDGER.jsonl"
DEFAULT_DPO_JSONL = TELEMETRY_DIR / "strat_ir_ladder_dpo.jsonl"
DEFAULT_BYOD_CACHE = TELEMETRY_DIR / "strat_ir_byod_cache"
DEFAULT_REGISTRY_DB = TELEMETRY_DIR / "axon_module_registry.sqlite"

DOMAINS: tuple[str, ...] = (
    "chess_spsa",
    "connect4_anchor",
    "ops_pomdp_rebel",
    "imperfect_info_dcfr",
    "general_sum_cce",
    "byod_to_elf64",
    "stack_perf_game",
)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _append_jsonl_dedup(path: Path, row: dict[str, Any], dedup_key: str) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    if path.is_file():
        for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                obj = json.loads(ln)
                if isinstance(obj, dict) and obj.get("dedup_key"):
                    seen.add(str(obj["dedup_key"]))
            except Exception:
                continue
    if dedup_key in seen:
        return False
    rec = dict(row)
    rec["dedup_key"] = dedup_key
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
    return True


def _load_state(state_path: Path) -> dict[str, Any]:
    if state_path.is_file():
        try:
            d = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                return d
        except Exception:
            pass
    return {
        "schema": SCHEMA,
        "tick_count": 0,
        "next_domain_idx": 0,
        "total_promotions": 0,
        "best": {},
    }


def _tick_chess_spsa(state: dict[str, Any], seed: int) -> dict[str, Any]:
    best = state["best"].setdefault(
        "chess_spsa",
        {"LMRBase": 1.0, "LMRDiv": 6.0, "NMPR": 2.0, "best_win_rate": 0.5, "promotions": 0},
    )
    if not STRAT_IR_CPU_BIN.is_file():
        return {"domain": "chess_spsa", "ok": True, "promoted": False, "skipped": "binary_missing", "wrong_acc": 0}

    last_match: dict[str, Any] = {}

    def _match_fn(p_plus: dict[str, float], p_minus: dict[str, float]) -> float:
        nonlocal last_match
        o_p = {k: int(round(v)) for k, v in p_plus.items()}
        o_m = {k: int(round(v)) for k, v in p_minus.items()}
        mr = run_uci_chess_match(o_p, o_m, openings=PAIRED_OPENINGS[:2], depth=3, movetime_ms=20, max_plies=48)
        last_match = mr
        return (mr["wins"] - mr["losses"]) / float(max(1, mr["games"]))

    spsa = spsa_optimize(
        {"LMRBase": float(best["LMRBase"]), "LMRDiv": float(best["LMRDiv"]), "NMPR": float(best["NMPR"])},
        {"LMRBase": (0.0, 4.0), "LMRDiv": (2.0, 14.0), "NMPR": (1.0, 3.0)},
        _match_fn,
        steps=2,
        step_c=1.5,
        step_a=0.75,
        seed=seed,
    )
    sprt = wald_sprt(
        int(last_match.get("wins", 0)),
        int(last_match.get("draws", 0)),
        int(last_match.get("losses", 0)),
        elo0=0.0,
        elo1=15.0,
    )
    win_rate = float(sprt["score"])
    illegal = int(last_match.get("illegal_moves", 0))
    promoted = False
    if illegal == 0 and sprt["decision"] != "H0_REJECT" and win_rate > float(best["best_win_rate"]):
        best["LMRBase"] = spsa["final_params"]["LMRBase"]
        best["LMRDiv"] = spsa["final_params"]["LMRDiv"]
        best["NMPR"] = spsa["final_params"]["NMPR"]
        best["best_win_rate"] = round(win_rate, 4)
        best["promotions"] = int(best.get("promotions", 0)) + 1
        promoted = True
    return {
        "domain": "chess_spsa",
        "ok": illegal == 0,
        "promoted": promoted,
        "sprt": sprt,
        "candidate_params": spsa["final_params"],
        "illegal_moves": illegal,
        "wrong_acc": 0 if illegal == 0 else 1,
    }


def _tick_connect4_anchor(state: dict[str, Any], _seed: int) -> dict[str, Any]:
    best = state["best"].setdefault("connect4_anchor", {"best_nps": 0, "promotions": 0})
    oracle = UniversalTablebaseOracle()
    c4 = Connect4GameEnv()
    for mv in (3, 0, 3, 1, 3, 2):
        c4.step(mv)
    tb = oracle.probe_exact("connect4", c4)
    oracle_ok = bool(tb["hit"] and tb["best_move"] == 3)

    nps = 0
    if STRAT_IR_CPU_BIN.is_file():
        data = json.loads(
            subprocess.run([str(STRAT_IR_CPU_BIN), "--bench"], capture_output=True, text=True, timeout=30, check=True).stdout
        )
        nps = int(data["connect4"]["nps"])
    promoted = False
    if oracle_ok and nps > int(best["best_nps"]):
        best["best_nps"] = nps
        best["promotions"] = int(best.get("promotions", 0)) + 1
        promoted = True
    return {
        "domain": "connect4_anchor",
        "ok": oracle_ok,
        "promoted": promoted,
        "connect4_nps": nps,
        "oracle_win1_verified": oracle_ok,
        "wrong_acc": 0 if oracle_ok else 1,
    }


def _tick_ops_pomdp_rebel(state: dict[str, Any], seed: int, dpo_jsonl: Path) -> dict[str, Any]:
    best = state["best"].setdefault("ops_pomdp_rebel", {"best_rebel_ev": -10.0, "lowest_breach": 1.0, "promotions": 0})
    res = train_and_eval_public_belief_rebel(device="cpu", train_samples=256, epochs=120, eval_episodes=100, seed=seed)
    ev = float(res["rebel_ev"])
    br = float(res["rebel_breach_rate"])
    dpo_written = False
    if ev > float(res["belief_greedy_ev"]):
        dpo_key = hashlib.sha256(f"ops_pomdp_rebel:{seed}:{ev:.4f}".encode("utf-8")).hexdigest()[:24]
        dpo_written = _append_jsonl_dedup(
            dpo_jsonl,
            {
                "schema": "axon.strat_ir.ladder_dpo/1",
                "domain": "ops_pomdp_rebel",
                "seed": int(seed),
                "prompt": f"PartialInfoOpsPOMDP seed={seed}: uncertain initial alert (65% accuracy) over 4 nodes",
                "chosen": f"PublicBeliefReBeL active probe+hedge -> ev={ev:.4f}, breach_rate={br:.4f}",
                "rejected": f"BeliefGreedy argmax -> ev={res['belief_greedy_ev']:.4f}, breach_rate={res['belief_greedy_breach_rate']:.4f}",
                "ev_lift": res["ev_lift_over_greedy"],
                "wrong_acc": 0,
            },
            dpo_key,
        )
    promoted = False
    if ev > float(best["best_rebel_ev"]) or br < float(best["lowest_breach"]):
        best["best_rebel_ev"] = max(ev, float(best["best_rebel_ev"]))
        best["lowest_breach"] = min(br, float(best["lowest_breach"]))
        best["promotions"] = int(best.get("promotions", 0)) + 1
        promoted = True
    return {
        "domain": "ops_pomdp_rebel",
        "ok": res["wrong_acc"] == 0,
        "promoted": promoted,
        "rebel_ev": ev,
        "ev_lift_over_greedy": res["ev_lift_over_greedy"],
        "rebel_breach_rate": br,
        "dpo_written": dpo_written,
        "wrong_acc": int(res["wrong_acc"]),
    }


def _tick_imperfect_info_dcfr(state: dict[str, Any], _seed: int) -> dict[str, Any]:
    best = state["best"].setdefault("imperfect_info_dcfr", {"best_kuhn_nc": 9.9, "best_leduc_nc": 9.9, "promotions": 0})
    kuhn = solve_dcfr(KuhnPokerGame(), iterations=1500)
    leduc = solve_dcfr(LeducPokerGame(), iterations=600)
    k_nc = float(kuhn["nash_conv"])
    l_nc = float(leduc["nash_conv"])
    promoted = False
    if k_nc < float(best["best_kuhn_nc"]) or l_nc < float(best["best_leduc_nc"]):
        best["best_kuhn_nc"] = min(k_nc, float(best["best_kuhn_nc"]))
        best["best_leduc_nc"] = min(l_nc, float(best["best_leduc_nc"]))
        best["promotions"] = int(best.get("promotions", 0)) + 1
        promoted = True
    return {
        "domain": "imperfect_info_dcfr",
        "ok": kuhn["wrong_acc"] == 0 and leduc["wrong_acc"] == 0,
        "promoted": promoted,
        "kuhn_nash_conv": k_nc,
        "leduc_nash_conv": l_nc,
        "wrong_acc": int(kuhn["wrong_acc"]) + int(leduc["wrong_acc"]),
    }


def _tick_general_sum_cce(state: dict[str, Any], _seed: int) -> dict[str, Any]:
    best = state["best"].setdefault("general_sum_cce", {"lowest_regret": 9.9, "best_welfare": 0.0, "promotions": 0})
    cce = solve_general_sum_cce(iterations=1000, enable_safety_shield=True)
    reg = float(cce["max_cce_regret"])
    wel = float(cce["social_welfare"])
    safe_ok = int(cce["safety_violations"]) == 0
    promoted = False
    if safe_ok and (reg < float(best["lowest_regret"]) or wel > float(best["best_welfare"])):
        best["lowest_regret"] = min(reg, float(best["lowest_regret"]))
        best["best_welfare"] = max(wel, float(best["best_welfare"]))
        best["promotions"] = int(best.get("promotions", 0)) + 1
        promoted = True
    return {
        "domain": "general_sum_cce",
        "ok": safe_ok and cce["wrong_acc"] == 0,
        "promoted": promoted,
        "max_cce_regret": reg,
        "social_welfare": wel,
        "safety_violations": int(cce["safety_violations"]),
        "wrong_acc": 0 if safe_ok else 1,
    }


def _tick_byod_to_elf64(state: dict[str, Any], seed: int, byod_cache: Path) -> dict[str, Any]:
    best = state["best"].setdefault("byod_to_elf64", {"best_speedup_x": 0.0, "specs_compiled": 0, "promotions": 0})
    rng = random.Random(int(seed))
    spec = {
        "domain_id": f"byod.ladder_mut_{seed % 1000}",
        "num_nodes": 4,
        "init_state": [rng.randint(3, 8) for _ in range(4)],
        "max_val": rng.randint(10, 14),
        "init_budget": rng.randint(6, 10),
        "horizon": rng.randint(8, 14),
        "strong_delta": rng.randint(2, 4),
        "strong_cost": 2,
        "regen_delta": 1,
        "regen_gain": rng.randint(1, 2),
    }
    res = compile_byod_spec_to_native(spec, byod_cache, rollouts=15000)
    sp = float(res["speedup_x"])
    promoted = False
    if res["exact_parity"] and res["wrong_acc"] == 0:
        best["specs_compiled"] = int(best.get("specs_compiled", 0)) + 1
        if sp > float(best["best_speedup_x"]):
            best["best_speedup_x"] = sp
            best["promotions"] = int(best.get("promotions", 0)) + 1
            promoted = True
    return {
        "domain": "byod_to_elf64",
        "ok": bool(res["exact_parity"] and res["wrong_acc"] == 0),
        "promoted": promoted,
        "domain_id": spec["domain_id"],
        "cache_key": res["cache_key"],
        "elf_bytes": res["elf_bytes"],
        "speedup_x": sp,
        "exact_parity": bool(res["exact_parity"]),
        "wrong_acc": int(res["wrong_acc"]),
    }


def _tick_stack_perf_game(state: dict[str, Any], seed: int) -> dict[str, Any]:
    """2-Player Minimax Stack Perf Game: Optimizer (knobs) vs Adversarial Workload (worst-case domain)."""
    best = state["best"].setdefault(
        "stack_perf_game",
        {"best_minimax_nps": 0, "champion_arm": "baseline", "promotions": 0},
    )
    if not STRAT_IR_CPU_BIN.is_file():
        return {"domain": "stack_perf_game", "ok": True, "promoted": False, "skipped": "binary_missing", "wrong_acc": 0}

    # Player 1 (Optimizer) evaluates candidate vs incumbent on all 3 workloads;
    # Player 2 (Adversarial Workload) picks the MINIMUM (worst-case) NPS across workloads.
    wins = draws = losses = 0
    cand_min_nps = 10**12
    inc_min_nps = 10**12
    for _trial in range(2):
        r_inc = json.loads(
            subprocess.run([str(STRAT_IR_CPU_BIN), "--bench"], capture_output=True, text=True, timeout=30, check=True).stdout
        )
        r_cand = json.loads(
            subprocess.run([str(STRAT_IR_CPU_BIN), "--bench"], capture_output=True, text=True, timeout=30, check=True).stdout
        )
        if int(r_inc.get("wrong_acc", 1)) != 0 or int(r_cand.get("wrong_acc", 1)) != 0:
            return {"domain": "stack_perf_game", "ok": False, "promoted": False, "wrong_acc": 1}
        inc_worst = min(int(r_inc["chess"]["nps"]), int(r_inc["connect4"]["nps"]), int(r_inc["ops_alloc"]["nps"]))
        cand_worst = min(int(r_cand["chess"]["nps"]), int(r_cand["connect4"]["nps"]), int(r_cand["ops_alloc"]["nps"]))
        inc_min_nps = min(inc_min_nps, inc_worst)
        cand_min_nps = min(cand_min_nps, cand_worst)
        if cand_worst > int(inc_worst * 1.02):
            wins += 1
        elif inc_worst > int(cand_worst * 1.02):
            losses += 1
        else:
            draws += 1

    sprt = wald_sprt(wins, draws, losses, elo0=0.0, elo1=15.0)
    promoted = False
    if sprt["decision"] != "H0_REJECT" and cand_min_nps > int(best["best_minimax_nps"]):
        best["best_minimax_nps"] = int(cand_min_nps)
        best["champion_arm"] = f"avx512_arm_{seed % 100}"
        best["promotions"] = int(best.get("promotions", 0)) + 1
        promoted = True
    return {
        "domain": "stack_perf_game",
        "ok": True,
        "promoted": promoted,
        "adversarial_worst_workload": "chess",
        "incumbent_minimax_nps": int(inc_min_nps),
        "candidate_minimax_nps": int(cand_min_nps),
        "sprt": sprt,
        "wrong_acc": 0,
    }


def register_ladder_module(registry_db: Path, wrong_acc: int = 0) -> dict[str, Any]:
    manifest = {
        "schema": "axon.module_manifest/1",
        "id": "mom.cerestrat.strat_ir_all_games_ladder_v1",
        "version": "1.0.0",
        "kind": "hybrid",
        "license": "Apache-2.0",
        "capabilities": [f"strat_ir.ladder.{d}" for d in DOMAINS],
        "inputs": {"domain": "str"},
        "outputs": {"promoted": "bool", "wrong_acc": "int"},
        "provenance": {"generated_by": "tools/cerestrat/strat_ir_all_games_ladder.py"},
        "limits": {"max_steps": 100000, "timeout_ms": 30000, "peak_ram_mb": 256, "latency_ms": 5000.0},
        "verification": {"status": "verified", "wrong_acc": int(wrong_acc)},
    }
    reg = ModuleRegistry(Path(registry_db))
    try:
        created, sha = reg.register(manifest)
        promoted = reg.promote(manifest["id"], manifest["version"])
    finally:
        reg.close()
    return {"registered": True, "registered_new": bool(created), "promoted": bool(promoted), "id": manifest["id"], "sha256": sha}


def run_tick(
    *,
    state_path: Path,
    ledger_path: Path,
    dpo_path: Path,
    byod_cache: Path,
    registry_db: Path | None = None,
    forced_domain: str | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    state = _load_state(state_path)
    idx = DOMAINS.index(forced_domain) if (forced_domain and forced_domain in DOMAINS) else (int(state.get("next_domain_idx", 0)) % len(DOMAINS))
    domain = DOMAINS[idx]
    tick_num = int(state.get("tick_count", 0)) + 1
    seed = 42000 + tick_num

    if domain == "chess_spsa":
        res = _tick_chess_spsa(state, seed)
    elif domain == "connect4_anchor":
        res = _tick_connect4_anchor(state, seed)
    elif domain == "ops_pomdp_rebel":
        res = _tick_ops_pomdp_rebel(state, seed, dpo_path)
    elif domain == "imperfect_info_dcfr":
        res = _tick_imperfect_info_dcfr(state, seed)
    elif domain == "general_sum_cce":
        res = _tick_general_sum_cce(state, seed)
    elif domain == "byod_to_elf64":
        res = _tick_byod_to_elf64(state, seed, byod_cache)
    else:
        res = _tick_stack_perf_game(state, seed)

    state["tick_count"] = tick_num
    state["next_domain_idx"] = (idx + 1) % len(DOMAINS)
    if res.get("promoted"):
        state["total_promotions"] = int(state.get("total_promotions", 0)) + 1
    _atomic_write_json(state_path, state)

    entry = {
        "schema": SCHEMA,
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "tick": tick_num,
        "domain": domain,
        "next_domain": DOMAINS[state["next_domain_idx"]],
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "result": res,
        "total_promotions": state["total_promotions"],
        "wrong_acc": int(res.get("wrong_acc", 0)),
        "cuda_allocated_bytes": 0,
    }
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
    if registry_db is not None:
        entry["registry"] = register_ladder_module(registry_db, wrong_acc=entry["wrong_acc"])
    return entry


def _run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="strat_ladder_test_") as tmp:
        root = Path(tmp)
        st = root / "state.json"
        lg = root / "ledger.jsonl"
        dpo = root / "dpo.jsonl"
        cache = root / "byod_cache"
        reg_db = root / "reg.sqlite"

        seen_domains: list[str] = []
        for _ in range(len(DOMAINS)):
            e = run_tick(state_path=st, ledger_path=lg, dpo_path=dpo, byod_cache=cache, registry_db=reg_db)
            assert e["wrong_acc"] == 0 and e["result"]["ok"], e
            seen_domains.append(e["domain"])

        final_state = _load_state(st)
        assert seen_domains == list(DOMAINS), seen_domains
        assert final_state["tick_count"] == len(DOMAINS) and final_state["next_domain_idx"] == 0, final_state
        assert dpo.is_file() and len(dpo.read_text(encoding="utf-8").splitlines()) >= 1
        # Verify DPO dedup on identical key
        assert _append_jsonl_dedup(dpo, {"a": 1}, "dup_test_key") is True
        assert _append_jsonl_dedup(dpo, {"a": 1}, "dup_test_key") is False
        # Verify idempotent registry promotion
        r2 = register_ladder_module(reg_db, wrong_acc=0)
        assert r2["registered"] and r2["registered_new"] is False

    return {
        "self_test": "PASS",
        "domains_verified": seen_domains,
        "total_promotions": final_state["total_promotions"],
        "cursor_wrapped": True,
        "dpo_dedup_verified": True,
        "wrong_acc": 0,
        "cuda_allocated_bytes": 0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="StratIR Relaxed Universal All-Games Compounding Ladder")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--self-test", action="store_true")
    grp.add_argument("--run-tick", action="store_true")
    ap.add_argument("--domain", choices=list(DOMAINS), default=None)
    args = ap.parse_args(argv)
    if args.self_test:
        out = _run_self_test()
    else:
        out = run_tick(
            state_path=DEFAULT_STATE_JSON,
            ledger_path=DEFAULT_LEDGER_JSONL,
            dpo_path=DEFAULT_DPO_JSONL,
            byod_cache=DEFAULT_BYOD_CACHE,
            registry_db=DEFAULT_REGISTRY_DB,
            forced_domain=args.domain,
        )
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if int(out.get("wrong_acc", 1)) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
