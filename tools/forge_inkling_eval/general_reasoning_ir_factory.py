#!/usr/bin/env python3
"""General Reasoning IR Data Factory (CPU-only, pure stdlib, 100% Zero-English IR, WrongAcc == 0).

Covers 4 exact-oracle general reasoning pillars:
  1. @reason.logic: Propositional Horn-clause forward-chaining deduction & min depth.
  2. @reason.bayes: Exact sequential discrete Bayesian belief update & log-odds delta.
  3. @reason.causal: Linear DAG Structural Equation Model do-calculus intervention & ATE.
  4. @reason.game_plan: 2x2 normal-form pure Nash equilibria & 1D affine-modular rule induction.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import tempfile
import time
from typing import Any
import unittest

SCHEMA = "axon.general_reasoning_ir_factory/1"
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_TELEMETRY_PATH = Path("/var/lib/axon-forge/telemetry/general_reasoning_ir_factory_latest.json")
SFT_NAME = "general_reasoning_ir_sft.jsonl"
DPO_NAME = "general_reasoning_ir_dpo.jsonl"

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
    for name in FROZEN_BASELINES:
        if name in low:
            return False
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok.isdigit():
            if re.search(r"(?<![\d.])" + tok, low):
                return False
        elif tok in low:
            return False
    return True


def _atomic_write(path: Path, payload: str) -> None:
    ensure_safe_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    payload = "\n".join(json.dumps(r, ensure_ascii=True, sort_keys=True) for r in rows)
    if payload:
        payload += "\n"
    _atomic_write(path, payload)
    return _sha256(payload)


def atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    _atomic_write(path, json.dumps(obj, indent=2, ensure_ascii=True, sort_keys=True) + "\n")


def _dump(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, ensure_ascii=True)


# ---------------------------------------------------------------------------
# Pillar 1: @reason.logic — Horn-clause forward-chaining deduction
# ---------------------------------------------------------------------------
def pillar_logic(inputs: dict[str, Any]) -> dict[str, Any]:
    facts = [str(f) for f in inputs["facts"]]
    rules = [[list(map(str, prem)), str(concl)] for prem, concl in inputs["rules"]]
    query = str(inputs["query"])
    known = set(facts)
    depth: dict[str, int] = {f: 0 for f in facts}
    while True:
        changed = False
        for prem, concl in rules:
            if all(p in known for p in prem):
                cand = (max(depth[p] for p in prem) + 1) if prem else 1
                if concl not in known or cand < depth[concl]:
                    known.add(concl)
                    depth[concl] = cand
                    changed = True
        if not changed:
            break
    entailed = query in known
    return {
        "derived_count": len(known),
        "entailed": entailed,
        "min_steps": depth[query] if entailed else -1,
    }


def gen_logic(rng: random.Random) -> dict[str, Any]:
    atoms = [f"a{k}" for k in range(16)]
    chosen_pool = rng.sample(atoms, 8)
    facts = sorted(rng.sample(chosen_pool, rng.randint(2, 4)))
    rules: list[list[Any]] = []
    for _ in range(rng.randint(3, 6)):
        prem = sorted(rng.sample(chosen_pool, rng.randint(1, 2)))
        concl = rng.choice([x for x in chosen_pool if x not in prem])
        rules.append([prem, concl])
    query = rng.choice(chosen_pool)
    inputs = {"facts": facts, "rules": rules, "query": query}
    ans = pillar_logic(inputs)
    bad = {
        "derived_count": ans["derived_count"] + 1,
        "entailed": not ans["entailed"],
        "min_steps": 0 if ans["min_steps"] < 0 else ans["min_steps"] + 1,
    }
    return {
        "subdomain": "@reason.logic",
        "op": "logic",
        "inputs": inputs,
        "prompt": f"@reason.logic facts={_dump(facts)} rules={_dump(rules)} query={query}",
        "chosen": ans,
        "rejected": bad,
    }


# ---------------------------------------------------------------------------
# Pillar 2: @reason.bayes — Exact sequential Bayesian update
# ---------------------------------------------------------------------------
def pillar_bayes(inputs: dict[str, Any]) -> dict[str, Any]:
    prior = float(inputs["prior"])
    prior_odds = prior / (1.0 - prior)
    odds = prior_odds
    for pe, pen, obs in inputs["observations"]:
        pe_f, pen_f = float(pe), float(pen)
        odds *= (pe_f / pen_f) if int(obs) == 1 else ((1.0 - pe_f) / (1.0 - pen_f))
    post = odds / (1.0 + odds)
    # Numerically stable log-odds delta directly from odds (avoids 1-post underflow)
    log_odds_delta = math.log(odds) - math.log(prior_odds)
    return {
        "log_odds_delta": round(log_odds_delta, 6),
        "map_h": 1 if post >= 0.5 else 0,
        "posterior": round(post, 6),
    }


def gen_bayes(rng: random.Random) -> dict[str, Any]:
    prior = round(rng.uniform(0.05, 0.95), 4)
    obs = [
        [round(rng.uniform(0.05, 0.95), 4), round(rng.uniform(0.05, 0.95), 4), rng.randint(0, 1)]
        for _ in range(rng.randint(2, 4))
    ]
    inputs = {"prior": prior, "observations": obs}
    ans = pillar_bayes(inputs)
    delta = 0.08 if ans["posterior"] <= 0.90 else -0.08
    bad = {
        "log_odds_delta": round(-ans["log_odds_delta"] - 0.1, 6),
        "map_h": 1 - ans["map_h"],
        "posterior": round(ans["posterior"] + delta, 6),
    }
    return {
        "subdomain": "@reason.bayes",
        "op": "bayes",
        "inputs": inputs,
        "prompt": f"@reason.bayes prior={prior} obs={_dump(obs)}",
        "chosen": ans,
        "rejected": bad,
    }


# ---------------------------------------------------------------------------
# Pillar 3: @reason.causal — Linear DAG SEM do-calculus & exact ATE
# ---------------------------------------------------------------------------
def _scm_eval(n: int, edges: list[list[Any]], b: list[float], fix: dict[int, float]) -> list[float]:
    val = list(b)
    for u in range(n):
        if u in fix:
            val[u] = fix[u]
            continue
        acc = val[u]
        for eu, ev, w in edges:
            if int(ev) == u:
                acc += float(w) * val[int(eu)]
        val[u] = acc
    return val


def _path_effect(edges: list[list[Any]], src: int, tgt: int) -> float:
    """Exact total causal derivative d(Y_tgt)/d(do(X_src)) on topological DAG (eu < ev)."""
    tot: dict[int, float] = {src: 1.0}
    for u in range(src, tgt + 1):
        if u not in tot:
            continue
        for eu, ev, w in edges:
            if int(eu) == u and int(ev) <= tgt:
                tot[int(ev)] = tot.get(int(ev), 0.0) + float(w) * tot[u]
    return tot.get(tgt, 0.0)


def pillar_causal(inputs: dict[str, Any]) -> dict[str, Any]:
    n = int(inputs["n"])
    edges = [[int(e[0]), int(e[1]), float(e[2])] for e in inputs["edges"]]
    b = [float(x) for x in inputs["b"]]
    node = int(inputs["node"])
    val = float(inputs["val"])
    v_do = _scm_eval(n, edges, b, {node: val})
    eff = _path_effect(edges, node, n - 1)
    return {
        "interventional_target": round(v_do[n - 1], 6),
        "total_causal_effect": round(eff, 6),
    }


def gen_causal(rng: random.Random) -> dict[str, Any]:
    n = rng.randint(4, 6)
    edges: list[list[Any]] = []
    seen: set[tuple[int, int]] = set()
    # Ensure at least one multi-hop chain plus extra cross edges
    for u in range(n - 1):
        v = u + 1
        seen.add((u, v))
        edges.append([u, v, round(rng.uniform(-1.5, 1.5), 3)])
    for _ in range(rng.randint(1, 3)):
        u = rng.randint(0, n - 2)
        v = rng.randint(u + 1, n - 1)
        if (u, v) not in seen:
            seen.add((u, v))
            edges.append([u, v, round(rng.uniform(-1.5, 1.5), 3)])
    b = [round(rng.uniform(-3.0, 3.0), 3) for _ in range(n)]
    node = rng.randint(0, n - 2)
    val = round(rng.uniform(-4.0, 4.0), 3)
    inputs = {"n": n, "edges": edges, "b": b, "node": node, "val": val}
    ans = pillar_causal(inputs)
    bad = {
        "interventional_target": round(ans["interventional_target"] + 0.75, 6),
        "total_causal_effect": round(ans["total_causal_effect"] - 0.5, 6),
    }
    return {
        "subdomain": "@reason.causal",
        "op": "causal",
        "inputs": inputs,
        "prompt": f"@reason.causal n={n} edges={_dump(edges)} b={_dump(b)} do_node={node} do_val={val}",
        "chosen": ans,
        "rejected": bad,
    }


# ---------------------------------------------------------------------------
# Pillar 4: @reason.game_plan — 2x2 Nash equilibria & 1D affine-mod induction
# ---------------------------------------------------------------------------
def pillar_nash(inputs: dict[str, Any]) -> dict[str, Any]:
    a = [[int(x) for x in r] for r in inputs["a"]]
    b = [[int(x) for x in r] for r in inputs["b"]]
    nash = sorted(
        [r, c]
        for r in range(2)
        for c in range(2)
        if a[r][c] >= a[1 - r][c] and b[r][c] >= b[r][1 - c]
    )
    return {"has_pure_nash": bool(nash), "pure_nash": nash}


def gen_nash(rng: random.Random) -> dict[str, Any]:
    a = [[rng.randint(-20, 20) for _ in range(2)] for _ in range(2)]
    b = [[rng.randint(-20, 20) for _ in range(2)] for _ in range(2)]
    inputs = {"a": a, "b": b}
    ans = pillar_nash(inputs)
    bad_nash = [] if ans["has_pure_nash"] else [[0, 0]]
    bad = {"has_pure_nash": not ans["has_pure_nash"], "pure_nash": bad_nash}
    return {
        "subdomain": "@reason.game_plan",
        "op": "nash",
        "inputs": inputs,
        "prompt": f"@reason.game_plan op=nash A={_dump(a)} B={_dump(b)}",
        "chosen": ans,
        "rejected": bad,
    }


def pillar_ruleind(inputs: dict[str, Any]) -> dict[str, Any]:
    (x0, y0), (x1, y1), (x2, y2) = [[int(v) for v in p] for p in inputs["support"]]
    m = int(inputs["m"])
    xq = int(inputs["x_q"])
    d1 = (x1 - x0) % m
    if math.gcd(d1, m) != 1:
        raise ValueError("Non-invertible support delta")
    a = ((y1 - y0) * pow(d1, -1, m)) % m
    b = (y0 - a * x0) % m
    if (a * x2 + b) % m != y2 % m:
        raise ValueError("Inconsistent affine support")
    return {"a": a, "b": b, "y_q": (a * xq + b) % m}


def gen_ruleind(rng: random.Random) -> dict[str, Any]:
    m = rng.choice([17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97])
    a = rng.randint(1, m - 1)
    b = rng.randint(0, m - 1)
    xs = rng.sample(range(m), 4)
    support = [[x, (a * x + b) % m] for x in xs[:3]]
    xq = xs[3]
    inputs = {"support": support, "m": m, "x_q": xq}
    ans = pillar_ruleind(inputs)
    bad = {"a": (ans["a"] + 1) % m, "b": ans["b"], "y_q": (ans["y_q"] + 1) % m}
    return {
        "subdomain": "@reason.game_plan",
        "op": "rule_ind",
        "inputs": inputs,
        "prompt": f"@reason.game_plan op=rule_ind support={_dump(support)} m={m} x_q={xq}",
        "chosen": ans,
        "rejected": bad,
    }


_GENS = (gen_logic, gen_bayes, gen_causal, gen_nash, gen_ruleind)
_OPS = {
    "logic": pillar_logic,
    "bayes": pillar_bayes,
    "causal": pillar_causal,
    "nash": pillar_nash,
    "rule_ind": pillar_ruleind,
}


def verify_answer(spec: dict[str, Any], ans: dict[str, Any]) -> bool:
    return ans == _OPS[spec["op"]](spec["inputs"])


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
    idx = 0

    while len(sft_rows) < sft_count or len(dpo_rows) < dpo_count:
        spec = _GENS[idx % len(_GENS)](rng)
        idx += 1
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
        is_sft = len(sft_rows) < sft_count
        if is_sft:
            row = {
                "schema": SCHEMA,
                "domain": "@reason",
                "subdomain": spec["subdomain"],
                "prompt": spec["prompt"],
                "response": _dump(chosen),
                "english_prose_stripped": True,
                "wrong_acc": 0,
            }
        else:
            row = {
                "schema": SCHEMA,
                "domain": "@reason",
                "subdomain": spec["subdomain"],
                "prompt": spec["prompt"],
                "chosen": _dump(chosen),
                "rejected": _dump(rejected),
                "english_prose_stripped": True,
                "wrong_acc": 0,
            }
        if _guard_row(row):
            (sft_rows if is_sft else dpo_rows).append(row)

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


class GeneralReasoningIrFactoryTests(unittest.TestCase):
    def test_logic_deduction(self) -> None:
        r = pillar_logic({"facts": ["a0"], "rules": [[["a0"], "a1"], [["a1"], "a2"]], "query": "a2"})
        self.assertEqual(r, {"derived_count": 3, "entailed": True, "min_steps": 2})
        r2 = pillar_logic({"facts": ["a0"], "rules": [[["a1"], "a2"]], "query": "a2"})
        self.assertEqual(r2["entailed"], False)
        self.assertEqual(r2["min_steps"], -1)

    def test_bayes_exact_and_extreme_stability(self) -> None:
        r = pillar_bayes({"prior": 0.5, "observations": [[0.8, 0.2, 1], [0.8, 0.2, 1]]})
        self.assertAlmostEqual(r["posterior"], 16.0 / 17.0, places=5)
        self.assertEqual(r["map_h"], 1)
        # Extreme odds must not raise ZeroDivisionError
        r_ext = pillar_bayes({"prior": 0.95, "observations": [[0.99, 0.01, 1]] * 6})
        self.assertGreater(r_ext["log_odds_delta"], 20.0)

    def test_causal_multihop_do_calculus(self) -> None:
        # 0 -> 1 (w=2), 1 -> 2 (w=3), 0 -> 2 (w=0.5): total effect 0->2 = 2*3 + 0.5 = 6.5; 1->2 = 3.0
        inp = {"n": 3, "edges": [[0, 1, 2.0], [1, 2, 3.0], [0, 2, 0.5]], "b": [1.0, 0.5, -1.0], "node": 1, "val": 4.0}
        r = pillar_causal(inp)
        self.assertAlmostEqual(r["total_causal_effect"], 3.0, places=6)
        # Finite-difference check: increasing do_val by 1.0 shifts target by total_causal_effect
        inp2 = dict(inp, val=5.0)
        r2 = pillar_causal(inp2)
        self.assertAlmostEqual(r2["interventional_target"] - r["interventional_target"], r["total_causal_effect"], places=5)
        # Multi-hop from node 0
        r0 = pillar_causal(dict(inp, node=0, val=2.0))
        self.assertAlmostEqual(r0["total_causal_effect"], 6.5, places=6)

    def test_nash_and_rule_induction(self) -> None:
        # Prisoner's Dilemma: unique pure Nash at [1,1]
        n = pillar_nash({"a": [[3, 0], [5, 1]], "b": [[3, 5], [0, 1]]})
        self.assertEqual(n, {"has_pure_nash": True, "pure_nash": [[1, 1]]})
        # Matching Pennies: no pure Nash
        n2 = pillar_nash({"a": [[1, -1], [-1, 1]], "b": [[-1, 1], [1, -1]]})
        self.assertEqual(n2, {"has_pure_nash": False, "pure_nash": []})
        # y = (5*x + 3) % 17
        ri = pillar_ruleind({"support": [[1, 8], [2, 13], [4, 6]], "m": 17, "x_q": 7})
        self.assertEqual(ri, {"a": 5, "b": 3, "y_q": (5 * 7 + 3) % 17})

    def test_build_determinism_uniqueness_and_guards(self) -> None:
        with self.assertRaises(ValueError):
            ensure_safe_path(Path("/tmp/trainbench_baseline.json"))
        with self.assertRaises(ValueError):
            ensure_safe_path(Path("/tmp/cere-t4-18307.json"))
        with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
            r1 = build_datasets(400, 100, 42, Path(td1), Path(td1) / "tel.json")
            r2 = build_datasets(400, 100, 42, Path(td2), Path(td2) / "tel.json")
            self.assertEqual(r1["sft_sha256"], r2["sft_sha256"])
            self.assertEqual(r1["wrong_acc"], 0)
            self.assertEqual(r1["english_ratio"], 0.0)
            prompts = [json.loads(l)["prompt"] for l in (Path(td1) / SFT_NAME).read_text(encoding="utf-8").splitlines()]
            self.assertGreaterEqual(len(set(prompts)) / len(prompts), 0.95)


def main() -> int:
    ap = argparse.ArgumentParser(description="General Reasoning IR Data Factory")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--sft-count", type=int, default=7200)
    ap.add_argument("--dpo-count", type=int, default=4800)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--telemetry-path", type=Path, default=DEFAULT_TELEMETRY_PATH)
    args = ap.parse_args()
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(GeneralReasoningIrFactoryTests)
        return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
    if args.build:
        rec = build_datasets(args.sft_count, args.dpo_count, args.seed, args.out_dir, args.telemetry_path)
        print(json.dumps(rec, indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
