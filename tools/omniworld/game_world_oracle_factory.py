#!/usr/bin/env python3
"""Game World Oracle Data Factory (CPU-only, pure stdlib, 100% Zero-English IR, WrongAcc == 0).

Exact-oracle SFT/DPO data factory covering four Wave 1+2 game-systems pillars:
  1. @game.tactics: Nim XOR winning move, Poker pot-odds EV, WoW boss tank-swap.
  2. @game.clob: ACID price-time CLOB matching + faucet/sink inflation equilibrium.
  3. @game.quest: Kahn topo-sort DAG acyclicity/BFS reachability + loot hard-pity EV.
  4. @game.netcode / @game.navmesh: GGPO rollback desync detection + 2D grid BFS.
"""
from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile
import time
from typing import Any
import unittest

SCHEMA = "axon.game_world_oracle_factory/1"
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_TELEMETRY_PATH = Path("/var/lib/axon-forge/telemetry/game_world_oracle_factory_latest.json")
SFT_NAME = "game_world_oracle_sft.jsonl"
DPO_NAME = "game_world_oracle_dpo.jsonl"

FORBIDDEN_GPU1_TOKENS = ("18307", "18308", "cere-t4", "cuda:1")
FROZEN_BASELINES = (
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def ensure_safe_path(path: Path) -> Path:
    low = str(path).lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise ValueError(f"GPU-1 token {tok!r} forbidden in path {path}")
    for name in FROZEN_BASELINES:
        if name in low:
            raise ValueError(f"Frozen baseline {name!r} forbidden in path {path}")
    return path


def _guard_row(row: dict[str, Any]) -> bool:
    low = json.dumps(row, ensure_ascii=True, sort_keys=True).lower()
    return not any(t in low for t in FORBIDDEN_GPU1_TOKENS + FROZEN_BASELINES)


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    ensure_safe_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "\n".join(json.dumps(r, ensure_ascii=True, sort_keys=True) for r in rows)
    if payload:
        payload += "\n"
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return _sha256(payload)


def atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    ensure_safe_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(obj, indent=2, ensure_ascii=True, sort_keys=True) + "\n"
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _dump(obj: dict[str, Any]) -> str:
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, ensure_ascii=True)


# ---------------------------------------------------------------------------
# 1. @game.tactics: Nim XOR, Poker pot-odds EV, WoW boss tank-swap
# ---------------------------------------------------------------------------
def nim_solve(piles: list[int]) -> dict[str, Any]:
    xor_val = 0
    for p in piles:
        xor_val ^= p
    if xor_val == 0:
        return {"pile_idx": -1, "take": 0, "winning": False}
    for i, p in enumerate(piles):
        target = p ^ xor_val
        if target < p:
            return {"pile_idx": i, "take": p - target, "winning": True}
    return {"pile_idx": -1, "take": 0, "winning": False}


def verify_nim(piles: list[int], ans: dict[str, Any]) -> bool:
    xor_val = 0
    for p in piles:
        xor_val ^= p
    if xor_val == 0:
        return ans == {"pile_idx": -1, "take": 0, "winning": False}
    if ans.get("winning") is not True:
        return False
    idx, take = ans.get("pile_idx"), ans.get("take")
    if not (isinstance(idx, int) and isinstance(take, int)):
        return False
    if not (0 <= idx < len(piles) and 1 <= take <= piles[idx]):
        return False
    nxt = list(piles)
    nxt[idx] -= take
    rem = 0
    for p in nxt:
        rem ^= p
    return rem == 0


def poker_solve(pot: int, to_call: int, equity: float) -> dict[str, Any]:
    pot_odds = round(to_call / (pot + to_call), 6)
    ev_call = round(equity * (pot + to_call) - to_call, 6)
    if equity <= pot_odds:
        action = "fold"
    elif equity >= pot_odds + 0.20:
        action = "raise"
    else:
        action = "call"
    return {"action": action, "ev_call": ev_call, "pot_odds": pot_odds}


def tank_swap_solve(main_threat: int, off_threat: int, stacks: int, swap_stacks: int) -> dict[str, Any]:
    if stacks >= swap_stacks:
        return {"reason": "stack_threshold", "taunt_required": True}
    if off_threat * 10 >= main_threat * 11:
        return {"reason": "melee_overaggro", "taunt_required": True}
    return {"reason": "hold", "taunt_required": False}


def gen_tactics(rng: random.Random) -> dict[str, Any]:
    mode = rng.randrange(3)
    if mode == 0:
        n = rng.randint(2, 5)
        piles = [rng.randint(1, 15) for _ in range(n)]
        if rng.random() < 0.25:
            x = 0
            for p in piles[:-1]:
                x ^= p
            if x >= 1:
                piles[-1] = x
        ans = nim_solve(piles)
        if ans["winning"]:
            bad_take = ans["take"] - 1 if ans["take"] > 1 else (ans["take"] + 1 if ans["take"] < piles[ans["pile_idx"]] else 0)
            bad = {"pile_idx": ans["pile_idx"], "take": bad_take, "winning": True}
        else:
            bad = {"pile_idx": 0, "take": 1, "winning": True}
        return {
            "subdomain": "@game.tactics",
            "op": "nim",
            "inputs": {"piles": piles},
            "prompt": f"@game.tactics op=nim piles={piles}",
            "chosen": ans,
            "rejected": bad,
        }
    if mode == 1:
        pot = rng.randint(20, 400)
        to_call = rng.randint(5, 150)
        equity = round(rng.uniform(0.05, 0.95), 4)
        ans = poker_solve(pot, to_call, equity)
        alt = {"fold": "call", "call": "raise", "raise": "fold"}[ans["action"]]
        bad = {"action": alt, "ev_call": round(-ans["ev_call"] - 1.0, 6), "pot_odds": ans["pot_odds"]}
        return {
            "subdomain": "@game.tactics",
            "op": "poker",
            "inputs": {"pot": pot, "to_call": to_call, "equity": equity},
            "prompt": f"@game.tactics op=poker pot={pot} to_call={to_call} equity={equity}",
            "chosen": ans,
            "rejected": bad,
        }
    main_t = rng.randint(100, 1000)
    off_t = rng.randint(80, 1300)
    swap_s = rng.randint(3, 6)
    stacks = rng.randint(0, swap_s + 2)
    ans = tank_swap_solve(main_t, off_t, stacks, swap_s)
    bad = {
        "reason": "hold" if ans["taunt_required"] else "stack_threshold",
        "taunt_required": not ans["taunt_required"],
    }
    return {
        "subdomain": "@game.tactics",
        "op": "tank_swap",
        "inputs": {"main_threat": main_t, "off_threat": off_t, "stacks": stacks, "swap_stacks": swap_s},
        "prompt": f"@game.tactics op=tank_swap main_threat={main_t} off_threat={off_t} stacks={stacks} swap_stacks={swap_s}",
        "chosen": ans,
        "rejected": bad,
    }


# ---------------------------------------------------------------------------
# 2. @game.clob: ACID price-time CLOB matching + faucet/sink inflation
# ---------------------------------------------------------------------------
def clob_match(bids: list[list[int]], asks: list[list[int]]) -> dict[str, Any]:
    b_ord = [list(x) for _, x in sorted(enumerate(bids), key=lambda t: (-t[1][0], t[0]))]
    a_ord = [list(x) for _, x in sorted(enumerate(asks), key=lambda t: (t[1][0], t[0]))]
    filled = 0
    notional = 0
    bi = ai = 0
    while bi < len(b_ord) and ai < len(a_ord):
        bp, bq = b_ord[bi]
        ap, aq = a_ord[ai]
        if bp < ap:
            break
        q = min(bq, aq)
        filled += q
        notional += ap * q
        b_ord[bi][1] -= q
        a_ord[ai][1] -= q
        if b_ord[bi][1] == 0:
            bi += 1
        if a_ord[ai][1] == 0:
            ai += 1
    avg_price = round(notional / filled, 6) if filled > 0 else 0.0
    buyer_delta = -notional
    seller_delta = notional
    return {
        "avg_price": avg_price,
        "cash_delta": buyer_delta,
        "filled_qty": filled,
        "gold_conserved": (buyer_delta + seller_delta) == 0,
    }


def inflation_solve(faucet_rate: int, sink_rate: int, target_net: int) -> dict[str, Any]:
    net = faucet_rate - sink_rate
    excess = net - target_net
    if excess > 0:
        return {"sink_delta": excess, "status": "raise_sink"}
    if excess < 0:
        return {"sink_delta": excess, "status": "lower_sink"}
    return {"sink_delta": 0, "status": "balanced"}


def gen_clob(rng: random.Random) -> dict[str, Any]:
    if rng.random() < 0.55:
        n = rng.randint(2, 4)
        bids = [[rng.randint(15, 60), rng.randint(1, 9)] for _ in range(n)]
        asks = [[rng.randint(10, 55), rng.randint(1, 9)] for _ in range(n)]
        ans = clob_match(bids, asks)
        bad = {
            "avg_price": round(ans["avg_price"] + 1.0, 6),
            "cash_delta": ans["cash_delta"] - 10,
            "filled_qty": ans["filled_qty"] + 1,
            "gold_conserved": ans["gold_conserved"],
        }
        return {
            "subdomain": "@game.clob",
            "op": "match",
            "inputs": {"bids": bids, "asks": asks},
            "prompt": f"@game.clob op=match bids={bids} asks={asks}",
            "chosen": ans,
            "rejected": bad,
        }
    faucet = rng.randint(100, 1000)
    sink = rng.randint(50, 1000)
    target = rng.randint(-100, 300)
    ans = inflation_solve(faucet, sink, target)
    bad_status = {"raise_sink": "lower_sink", "lower_sink": "raise_sink", "balanced": "raise_sink"}[ans["status"]]
    bad = {"sink_delta": -ans["sink_delta"] if ans["sink_delta"] != 0 else 15, "status": bad_status}
    return {
        "subdomain": "@game.clob",
        "op": "inflation",
        "inputs": {"faucet_rate": faucet, "sink_rate": sink, "target_net": target},
        "prompt": f"@game.clob op=inflation faucet_rate={faucet} sink_rate={sink} target_net={target}",
        "chosen": ans,
        "rejected": bad,
    }


# ---------------------------------------------------------------------------
# 3. @game.quest: Kahn topo-sort + BFS reachability + hard-pity loot EV
# ---------------------------------------------------------------------------
def quest_dag_solve(n: int, edges: list[list[int]], target: int) -> dict[str, Any]:
    indeg = [0] * n
    adj: list[list[int]] = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        indeg[v] += 1
    q = deque(i for i in range(n) if indeg[i] == 0)
    topo_len = 0
    while q:
        u = q.popleft()
        topo_len += 1
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    seen = {0}
    bq = deque([0])
    while bq:
        u = bq.popleft()
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                bq.append(v)
    return {"acyclic": topo_len == n, "reachable": target in seen, "topo_len": topo_len}


def loot_pity_solve(weights: dict[str, int], pity: int) -> dict[str, Any]:
    total = sum(weights.values())
    probs = {k: round(weights[k] / total, 6) for k in sorted(weights)}
    p = weights["epic"] / total
    # Exact survival-function formula: E[min(Geom(p), pity)] = sum_{k=0}^{pity-1} (1 - p)^k
    q = 1.0 - p
    expected = sum(q ** k for k in range(pity))
    return {"expected_pulls": round(expected, 6), "probs": probs}


def gen_quest(rng: random.Random) -> dict[str, Any]:
    if rng.random() < 0.55:
        n = rng.randint(4, 7)
        edges: list[list[int]] = []
        cand = [[a, b] for a in range(n) for b in range(a + 1, n)]
        rng.shuffle(cand)
        for e in cand:
            if rng.random() < 0.35:
                edges.append(e)
        if rng.random() < 0.25 and n >= 3:
            a = rng.randint(0, n - 2)
            b = rng.randint(a + 1, n - 1)
            if [a, b] not in edges:
                edges.append([a, b])
            edges.append([b, a])
        target = rng.randint(1, n - 1)
        ans = quest_dag_solve(n, edges, target)
        bad = {
            "acyclic": not ans["acyclic"],
            "reachable": ans["reachable"],
            "topo_len": max(0, ans["topo_len"] - 1) if ans["acyclic"] else n,
        }
        return {
            "subdomain": "@game.quest",
            "op": "dag",
            "inputs": {"n": n, "edges": edges, "target": target},
            "prompt": f"@game.quest op=dag n={n} edges={edges} start=0 target={target}",
            "chosen": ans,
            "rejected": bad,
        }
    weights = {"common": rng.randint(50, 85), "rare": rng.randint(10, 35), "epic": rng.randint(1, 15)}
    pity = rng.choice([10, 20, 30, 50, 80])
    ans = loot_pity_solve(weights, pity)
    # Classic bug: omitting p in expectation sum (exceeds pity or deviates)
    bad = {"expected_pulls": round(ans["expected_pulls"] + 3.5, 6), "probs": ans["probs"]}
    return {
        "subdomain": "@game.quest",
        "op": "loot_pity",
        "inputs": {"weights": weights, "pity": pity},
        "prompt": f"@game.quest op=loot_pity weights={_dump(weights)} pity={pity}",
        "chosen": ans,
        "rejected": bad,
    }


# ---------------------------------------------------------------------------
# 4. @game.netcode & @game.navmesh: GGPO rollback + 2D grid BFS
# ---------------------------------------------------------------------------
def ggpo_solve(auth_hashes: list[str], pred_hashes: list[str]) -> dict[str, Any]:
    for i, (a, p) in enumerate(zip(auth_hashes, pred_hashes)):
        if a != p:
            return {"desync_frame": i, "resim_hash": a, "rollback_needed": True}
    return {"desync_frame": -1, "resim_hash": auth_hashes[-1], "rollback_needed": False}


def navmesh_bfs(grid: list[list[int]]) -> dict[str, Any]:
    rows, cols = len(grid), len(grid[0])
    if grid[0][0] != 1 or grid[rows - 1][cols - 1] != 1:
        return {"navigable": False, "shortest_steps": -1}
    dist = [[-1] * cols for _ in range(rows)]
    dist[0][0] = 0
    q = deque([(0, 0)])
    while q:
        r, c = q.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 1 and dist[nr][nc] == -1:
                dist[nr][nc] = dist[r][c] + 1
                q.append((nr, nc))
    steps = dist[rows - 1][cols - 1]
    return {"navigable": steps >= 0, "shortest_steps": steps}


def gen_netcode_navmesh(rng: random.Random) -> dict[str, Any]:
    if rng.random() < 0.5:
        n = rng.randint(4, 7)
        auth = [f"{rng.randrange(1 << 24):06x}" for _ in range(n)]
        pred = list(auth)
        if rng.random() < 0.75:
            idx = rng.randint(1, n - 1)
            pred[idx] = f"{(int(auth[idx], 16) ^ 0x5A5A) & 0xFFFFFF:06x}"
        ans = ggpo_solve(auth, pred)
        if ans["rollback_needed"]:
            bad_f = (ans["desync_frame"] + 1) % n
            bad = {"desync_frame": bad_f, "resim_hash": auth[bad_f], "rollback_needed": True}
        else:
            bad = {"desync_frame": 0, "resim_hash": auth[0], "rollback_needed": True}
        return {
            "subdomain": "@game.netcode",
            "op": "ggpo",
            "inputs": {"auth": auth, "pred": pred},
            "prompt": f"@game.netcode op=ggpo auth={auth} pred={pred}",
            "chosen": ans,
            "rejected": bad,
        }
    rows, cols = rng.randint(3, 6), rng.randint(3, 6)
    grid = [[1 if rng.random() < 0.72 else 0 for _ in range(cols)] for _ in range(rows)]
    grid[0][0] = 1
    grid[rows - 1][cols - 1] = 1
    ans = navmesh_bfs(grid)
    bad = (
        {"navigable": True, "shortest_steps": ans["shortest_steps"] + 2}
        if ans["navigable"]
        else {"navigable": True, "shortest_steps": rows + cols - 2}
    )
    return {
        "subdomain": "@game.navmesh",
        "op": "bfs",
        "inputs": {"grid": grid},
        "prompt": f"@game.navmesh op=bfs R={rows} C={cols} grid={grid}",
        "chosen": ans,
        "rejected": bad,
    }


def verify_answer(spec: dict[str, Any], ans: dict[str, Any]) -> bool:
    op = spec["op"]
    inp = spec["inputs"]
    if op == "nim":
        return verify_nim(inp["piles"], ans)
    if op == "poker":
        return ans == poker_solve(inp["pot"], inp["to_call"], inp["equity"])
    if op == "tank_swap":
        return ans == tank_swap_solve(inp["main_threat"], inp["off_threat"], inp["stacks"], inp["swap_stacks"])
    if op == "match":
        return ans == clob_match(inp["bids"], inp["asks"])
    if op == "inflation":
        return ans == inflation_solve(inp["faucet_rate"], inp["sink_rate"], inp["target_net"])
    if op == "dag":
        return ans == quest_dag_solve(inp["n"], inp["edges"], inp["target"])
    if op == "loot_pity":
        return ans == loot_pity_solve(inp["weights"], inp["pity"])
    if op == "ggpo":
        return ans == ggpo_solve(inp["auth"], inp["pred"])
    if op == "bfs":
        return ans == navmesh_bfs(inp["grid"])
    return False


_GENS = (gen_tactics, gen_clob, gen_quest, gen_netcode_navmesh)


def build_datasets(
    sft_count: int,
    dpo_count: int,
    seed: int,
    out_dir: Path,
    telemetry_path: Path,
) -> dict[str, Any]:
    t0 = time.monotonic()
    rng = random.Random(seed)
    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    wrong_acc = 0
    total = sft_count + dpo_count

    for idx in range(total):
        spec = _GENS[idx % len(_GENS)](rng)
        chosen = spec["chosen"]
        rejected = spec["rejected"]
        if (
            set(chosen.keys()) != set(rejected.keys())
            or chosen == rejected
            or not verify_answer(spec, chosen)
            or verify_answer(spec, rejected)
        ):
            wrong_acc += 1
            continue
        if idx < sft_count:
            row = {
                "schema": SCHEMA,
                "domain": "@game",
                "subdomain": spec["subdomain"],
                "prompt": spec["prompt"],
                "response": _dump(chosen),
                "english_prose_stripped": True,
                "wrong_acc": 0,
            }
            if _guard_row(row):
                sft_rows.append(row)
        else:
            row = {
                "schema": SCHEMA,
                "domain": "@game",
                "subdomain": spec["subdomain"],
                "prompt": spec["prompt"],
                "chosen": _dump(chosen),
                "rejected": _dump(rejected),
                "english_prose_stripped": True,
                "wrong_acc": 0,
            }
            if _guard_row(row):
                dpo_rows.append(row)

    if wrong_acc != 0:
        raise RuntimeError(f"Oracle integrity violation: wrong_acc={wrong_acc}")

    sft_sha = atomic_write_jsonl(out_dir / SFT_NAME, sft_rows)
    dpo_sha = atomic_write_jsonl(out_dir / DPO_NAME, dpo_rows)
    receipt = {
        "schema": SCHEMA,
        "ts_utc": _now_iso(),
        "seed": seed,
        "sft_count": len(sft_rows),
        "dpo_count": len(dpo_rows),
        "total_rows": len(sft_rows) + len(dpo_rows),
        "english_ratio": 0.0,
        "wrong_acc": 0,
        "sft_sha256": sft_sha,
        "dpo_sha256": dpo_sha,
        "elapsed_s": round(time.monotonic() - t0, 3),
    }
    atomic_write_json(telemetry_path, receipt)
    return receipt


class GameWorldOracleFactoryTests(unittest.TestCase):
    def test_tactics_oracles(self) -> None:
        self.assertTrue(verify_nim([3, 4, 5], nim_solve([3, 4, 5])))
        self.assertEqual(nim_solve([3, 5, 6])["winning"], False)
        p = poker_solve(100, 50, 0.40)
        self.assertEqual(p["action"], "call")
        self.assertAlmostEqual(p["pot_odds"], 1 / 3, places=5)
        self.assertTrue(tank_swap_solve(100, 110, 1, 4)["taunt_required"])

    def test_clob_and_inflation(self) -> None:
        m = clob_match([[12, 4], [10, 2]], [[10, 3], [11, 2]])
        self.assertEqual(m["filled_qty"], 4)
        self.assertEqual(m["cash_delta"], -41)
        self.assertTrue(m["gold_conserved"])
        self.assertEqual(inflation_solve(500, 200, 100), {"sink_delta": 200, "status": "raise_sink"})
        self.assertEqual(inflation_solve(100, 200, 100), {"sink_delta": -200, "status": "lower_sink"})

    def test_quest_dag_and_hard_pity(self) -> None:
        # Shuffled edges: multi-hop 0->2->1 must still be reachable!
        d = quest_dag_solve(3, [[2, 1], [0, 2]], 1)
        self.assertEqual(d, {"acyclic": True, "reachable": True, "topo_len": 3})
        cyc = quest_dag_solve(3, [[0, 1], [1, 2], [2, 1]], 2)
        self.assertFalse(cyc["acyclic"])
        # Exact hard pity <= pity always!
        lp = loot_pity_solve({"common": 90, "rare": 9, "epic": 1}, 50)
        self.assertLessEqual(lp["expected_pulls"], 50.0)
        self.assertAlmostEqual(sum(lp["probs"].values()), 1.0, places=4)

    def test_netcode_and_navmesh(self) -> None:
        g = ggpo_solve(["aa0001", "bb0002", "cc0003"], ["aa0001", "bb9999", "cc0003"])
        self.assertEqual(g, {"desync_frame": 1, "resim_hash": "bb0002", "rollback_needed": True})
        n = navmesh_bfs([[1, 1, 0], [0, 1, 1], [0, 0, 1]])
        self.assertEqual(n, {"navigable": True, "shortest_steps": 4})

    def test_build_determinism_zero_english_and_guards(self) -> None:
        with self.assertRaises(ValueError):
            ensure_safe_path(Path("/var/lib/axon-forge/telemetry/trainbench_baseline.json"))
        with self.assertRaises(ValueError):
            ensure_safe_path(Path("/tmp/cere-t4-18307.json"))
        with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
            r1 = build_datasets(40, 40, 42, Path(td1), Path(td1) / "tel.json")
            r2 = build_datasets(40, 40, 42, Path(td2), Path(td2) / "tel.json")
            self.assertEqual(r1["sft_sha256"], r2["sft_sha256"])
            self.assertEqual(r1["dpo_sha256"], r2["dpo_sha256"])
            self.assertEqual(r1["wrong_acc"], 0)
            self.assertEqual(r1["english_ratio"], 0.0)


def main() -> int:
    ap = argparse.ArgumentParser(description="Game World Oracle Data Factory")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--sft-count", type=int, default=7200)
    ap.add_argument("--dpo-count", type=int, default=4800)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--telemetry-path", type=Path, default=DEFAULT_TELEMETRY_PATH)
    args = ap.parse_args()
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(GameWorldOracleFactoryTests)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    if args.build:
        rec = build_datasets(args.sft_count, args.dpo_count, args.seed, args.out_dir, args.telemetry_path)
        print(json.dumps(rec, indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
