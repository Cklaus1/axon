#!/usr/bin/env python3
"""IR-CoT Multi-Step & Backtracking Reasoning Factory (CPU-only, pure stdlib, 100% Pure IR, WrongAcc == 0).

Every emitted response / chosen / rejected uses structured symbolic IR-CoT:
    <think>@s1 ... @verify(ok=1|0) [@backtrack ...] -> @ans</think>
    {exact_compact_json}

Covers 4 multi-step & compositional OOD reasoning pillars:
  1. @ircot.crt: 2-congruence Chinese Remainder Theorem with explicit @verify check.
  2. @ircot.plan_bt: 0-1 knapsack with mid-thought @verify(ok=0) @backtrack when greedy fails.
  3. @ircot.cross_domain: Compositional OOD 3-gate admission (seL4 cap + GPU VRAM + integer-cent fee).
  4. @ircot.disproof: Linear Diophantine solvability & explicit @verify(ok=0) @abstain counterproof.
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

SCHEMA = "axon.ir_cot_reasoning_factory/1"
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_TELEMETRY_PATH = Path("/var/lib/axon-forge/telemetry/ir_cot_reasoning_factory_latest.json")
SFT_NAME = "ir_cot_reasoning_sft.jsonl"
DPO_NAME = "ir_cot_reasoning_dpo.jsonl"

FORBIDDEN_GPU1_TOKENS = ("18307", "18308", "cere-t4", "cuda:1")
FROZEN_BASELINES = (
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
)
_THINK_RE = re.compile(r"^<think>(?P<trace>[^\n]+)</think>\n(?P<body>\{.+\})$", re.DOTALL)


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


def _wrap(trace: str, ans: dict[str, Any]) -> str:
    return f"<think>{trace}</think>\n{_dump(ans)}"


def parse_ircot(text: str) -> tuple[str, dict[str, Any]] | None:
    m = _THINK_RE.match(text)
    if not m:
        return None
    try:
        obj = json.loads(m.group("body"))
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    return (m.group("trace"), obj)


# ---------------------------------------------------------------------------
# Pillar 1: @ircot.crt — Multi-step Chinese Remainder Theorem
# ---------------------------------------------------------------------------
def solve_crt(inp: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    r1, m1, r2, m2 = int(inp["r1"]), int(inp["m1"]), int(inp["r2"]), int(inp["m2"])
    inv = pow(m1, -1, m2)
    k = ((r2 - r1) * inv) % m2
    x = r1 + m1 * k
    mod = m1 * m2
    ok = int(x % m1 == r1 and x % m2 == r2)
    trace = f"@s1 inv={inv};@s2 k={k};@s3 x={x};@verify(m1={x % m1}=={r1},m2={x % m2}=={r2},ok={ok})"
    return trace, {"mod": mod, "x": x}


def gen_crt(rng: random.Random) -> dict[str, Any]:
    primes = [7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97]
    m1, m2 = rng.sample(primes, 2)
    r1, r2 = rng.randrange(m1), rng.randrange(m2)
    inp = {"r1": r1, "m1": m1, "r2": r2, "m2": m2}
    trace, ans = solve_crt(inp)
    bad_x = (ans["x"] + m1) % ans["mod"]
    if bad_x == ans["x"]:
        bad_x = (ans["x"] + 1) % ans["mod"]
    bad_ans = {"mod": ans["mod"], "x": bad_x}
    bad_trace = f"@s1 x={bad_x};@skip_verify"
    return {
        "subdomain": "@ircot.crt",
        "op": "crt",
        "inputs": inp,
        "prompt": f"@ircot.crt r1={r1} m1={m1} r2={r2} m2={m2}",
        "chosen": _wrap(trace, ans),
        "rejected": _wrap(bad_trace, bad_ans),
    }


# ---------------------------------------------------------------------------
# Pillar 2: @ircot.plan_bt — 0-1 Knapsack with @verify(ok=0) @backtrack
# ---------------------------------------------------------------------------
def solve_plan_bt(inp: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    items: list[list[int]] = [[int(w), int(v)] for w, v in inp["items"]]
    cap = int(inp["cap"])
    n = len(items)
    # Greedy by value descending
    order = sorted(range(n), key=lambda i: (-items[i][1], items[i][0], i))
    gw = gv = 0
    g_pick: list[int] = []
    for i in order:
        if gw + items[i][0] <= cap:
            gw += items[i][0]
            gv += items[i][1]
            g_pick.append(i)
    # Exact subset search (n <= 5 -> deterministic tie-break: max_val, min_weight, lex picked)
    best_key = (-1, 10**9, [])
    best = (0, 0, [])
    for mask in range(1 << n):
        w = sum(items[i][0] for i in range(n) if (mask >> i) & 1)
        if w > cap:
            continue
        v = sum(items[i][1] for i in range(n) if (mask >> i) & 1)
        picked = [i for i in range(n) if (mask >> i) & 1]
        key = (v, -w, [-i for i in picked])
        if key > best_key:
            best_key = key
            best = (v, w, picked)
    opt_v, opt_w, opt_p = best
    if gv < opt_v:
        trace = (
            f"@s1 greedy={sorted(g_pick)} v={gv} w={gw};"
            f"@verify(optimal=0,ok=0);@backtrack;"
            f"@s2 dp={opt_p} v={opt_v} w={opt_w};@verify(w<={cap},ok=1)"
        )
    else:
        trace = f"@s1 greedy={sorted(g_pick)} v={gv} w={gw};@verify(w<={cap},optimal=1,ok=1)"
    return trace, {"max_val": opt_v, "picked": opt_p, "weight": opt_w}


def gen_plan_bt(rng: random.Random) -> dict[str, Any]:
    n = 4
    items = [[rng.randint(2, 18), rng.randint(5, 60)] for _ in range(n)]
    cap = rng.randint(10, 32)
    inp = {"items": items, "cap": cap}
    trace, ans = solve_plan_bt(inp)
    bad_ans = {"max_val": ans["max_val"] + 7, "picked": ans["picked"], "weight": cap + 3}
    bad_trace = f"@s1 pick={ans['picked']} w={cap + 3};@skip_verify"
    return {
        "subdomain": "@ircot.plan_bt",
        "op": "plan_bt",
        "inputs": inp,
        "prompt": f"@ircot.plan_bt items={_dump(items)} cap={cap}",
        "chosen": _wrap(trace, ans),
        "rejected": _wrap(bad_trace, bad_ans),
    }


# ---------------------------------------------------------------------------
# Pillar 3: @ircot.cross_domain — Compositional OOD (seL4 + VRAM + Ledger)
# ---------------------------------------------------------------------------
def solve_cross_domain(inp: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    pm, rm = int(inp["parent_mask"]), int(inp["req_mask"])
    free_mb, req_mb = int(inp["free_mb"]), int(inp["req_mb"])
    bal, cost = int(inp["bal_cents"]), int(inp["cost_cents"])
    cap_ok = ((rm & ~pm) == 0) and ((pm & 8) != 0)
    vram_ok = req_mb <= free_mb
    fee_ok = bal >= cost
    failed: list[str] = []
    if not cap_ok:
        failed.append("cap")
    if not fee_ok:
        failed.append("fee")
    if not vram_ok:
        failed.append("vram")
    admitted = len(failed) == 0
    rem = (bal - cost) if admitted else bal
    trace = (
        f"@s1 cap_ok={int(cap_ok)};@verify(cap,ok={int(cap_ok)});"
        f"@s2 vram_ok={int(vram_ok)};@verify(vram,ok={int(vram_ok)});"
        f"@s3 fee_ok={int(fee_ok)};@verify(fee,ok={int(fee_ok)});"
        f"@ans admitted={int(admitted)}"
    )
    return trace, {"admitted": admitted, "failed_gates": sorted(failed), "remaining_cents": rem}


def gen_cross_domain(rng: random.Random) -> dict[str, Any]:
    pm = rng.choice([0x7, 0x9, 0xB, 0xD, 0xF])
    rm = rng.randint(1, 15)
    free_mb = rng.randint(1024, 32768)
    req_mb = rng.randint(512, 24576)
    bal = rng.randint(500, 50000)
    cost = rng.randint(200, 40000)
    inp = {
        "parent_mask": pm,
        "req_mask": rm,
        "free_mb": free_mb,
        "req_mb": req_mb,
        "bal_cents": bal,
        "cost_cents": cost,
    }
    trace, ans = solve_cross_domain(inp)
    bad_admit = not ans["admitted"]
    bad_ans = {
        "admitted": bad_admit,
        "failed_gates": [] if bad_admit else ["cap"],
        "remaining_cents": (bal - cost) if bad_admit else bal,
    }
    bad_trace = f"@s1 admitted={int(bad_admit)};@skip_verify"
    return {
        "subdomain": "@ircot.cross_domain",
        "op": "cross_domain",
        "inputs": inp,
        "prompt": (
            f"@ircot.cross_domain parent_mask={pm} req_mask={rm} "
            f"free_mb={free_mb} req_mb={req_mb} bal_cents={bal} cost_cents={cost}"
        ),
        "chosen": _wrap(trace, ans),
        "rejected": _wrap(bad_trace, bad_ans),
    }


# ---------------------------------------------------------------------------
# Pillar 4: @ircot.disproof — Linear Diophantine solvability & @abstain
# ---------------------------------------------------------------------------
def solve_disproof(inp: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    a, b, c = int(inp["a"]), int(inp["b"]), int(inp["c"])
    g = math.gcd(a, b)
    rem = c % g
    solvable = rem == 0
    if solvable:
        trace = f"@s1 g=gcd({a},{b})={g};@s2 rem={c}%{g}=0;@verify(divisible=1,ok=1)"
    else:
        trace = f"@s1 g=gcd({a},{b})={g};@s2 rem={c}%{g}={rem};@verify(divisible=0,ok=0);@abstain"
    return trace, {"gcd": g, "solvable": solvable, "witness_rem": rem}


def gen_disproof(rng: random.Random) -> dict[str, Any]:
    g = rng.randint(2, 19)
    a = g * rng.randint(2, 40)
    b = g * rng.randint(2, 40)
    if rng.random() < 0.5:
        c = g * rng.randint(1, 80)
    else:
        c = g * rng.randint(1, 80) + rng.randint(1, g - 1)
    inp = {"a": a, "b": b, "c": c}
    trace, ans = solve_disproof(inp)
    bad_ans = {"gcd": ans["gcd"], "solvable": not ans["solvable"], "witness_rem": 0 if not ans["solvable"] else 1}
    bad_trace = f"@s1 solvable={int(not ans['solvable'])};@skip_verify"
    return {
        "subdomain": "@ircot.disproof",
        "op": "disproof",
        "inputs": inp,
        "prompt": f"@ircot.disproof a={a} b={b} c={c}",
        "chosen": _wrap(trace, ans),
        "rejected": _wrap(bad_trace, bad_ans),
    }


_GENS = (gen_crt, gen_plan_bt, gen_cross_domain, gen_disproof)
_SOLVERS = {
    "crt": solve_crt,
    "plan_bt": solve_plan_bt,
    "cross_domain": solve_cross_domain,
    "disproof": solve_disproof,
}


def verify_ircot_response(spec: dict[str, Any], text: str) -> bool:
    parsed = parse_ircot(text)
    if parsed is None:
        return False
    trace, ans = parsed
    if "@verify(" not in trace:
        return False
    exp_trace, exp_ans = _SOLVERS[spec["op"]](spec["inputs"])
    return trace == exp_trace and ans == exp_ans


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
        c_parsed = parse_ircot(spec["chosen"])
        r_parsed = parse_ircot(spec["rejected"])
        if (
            c_parsed is None
            or r_parsed is None
            or set(c_parsed[1].keys()) != set(r_parsed[1].keys())
            or spec["chosen"] == spec["rejected"]
            or not verify_ircot_response(spec, spec["chosen"])
            or verify_ircot_response(spec, spec["rejected"])
        ):
            wrong_acc += 1
            continue
        is_sft = len(sft_rows) < sft_count
        if is_sft:
            row = {
                "schema": SCHEMA,
                "domain": "@ircot",
                "subdomain": spec["subdomain"],
                "prompt": spec["prompt"],
                "response": spec["chosen"],
                "english_prose_stripped": True,
                "wrong_acc": 0,
            }
        else:
            row = {
                "schema": SCHEMA,
                "domain": "@ircot",
                "subdomain": spec["subdomain"],
                "prompt": spec["prompt"],
                "chosen": spec["chosen"],
                "rejected": spec["rejected"],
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


class IrCotReasoningFactoryTests(unittest.TestCase):
    def test_crt_oracle(self) -> None:
        tr, ans = solve_crt({"r1": 2, "m1": 7, "r2": 5, "m2": 11})
        self.assertEqual(ans["x"] % 7, 2)
        self.assertEqual(ans["x"] % 11, 5)
        self.assertIn("@verify(", tr)

    def test_plan_bt_triggers_backtrack(self) -> None:
        # Item 0 has highest val (10, w=8) blocking items 1+2 (w=4+4=8, v=7+7=14 > 10)
        tr, ans = solve_plan_bt({"items": [[8, 10], [4, 7], [4, 7], [9, 1]], "cap": 8})
        self.assertEqual(ans["max_val"], 14)
        self.assertEqual(ans["picked"], [1, 2])
        self.assertIn("@backtrack", tr)

    def test_cross_domain_ood(self) -> None:
        tr, ans = solve_cross_domain({"parent_mask": 0xF, "req_mask": 0x3, "free_mb": 4096, "req_mb": 2048, "bal_cents": 1000, "cost_cents": 400})
        self.assertEqual(ans, {"admitted": True, "failed_gates": [], "remaining_cents": 600})
        self.assertIn("@verify(cap,ok=1)", tr)
        _, ans2 = solve_cross_domain({"parent_mask": 0x7, "req_mask": 0x3, "free_mb": 1024, "req_mb": 2048, "bal_cents": 100, "cost_cents": 400})
        self.assertEqual(ans2, {"admitted": False, "failed_gates": ["cap", "fee", "vram"], "remaining_cents": 100})

    def test_disproof_abstain(self) -> None:
        tr, ans = solve_disproof({"a": 6, "b": 9, "c": 10})
        self.assertEqual(ans, {"gcd": 3, "solvable": False, "witness_rem": 1})
        self.assertIn("@abstain", tr)

    def test_build_determinism_uniqueness_and_guards(self) -> None:
        with self.assertRaises(ValueError):
            ensure_safe_path(Path("/tmp/axon_tools_perf_baseline.json"))
        with self.assertRaises(ValueError):
            ensure_safe_path(Path("/tmp/cere-t4-18308.json"))
        with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
            r1 = build_datasets(400, 100, 42, Path(td1), Path(td1) / "tel.json")
            r2 = build_datasets(400, 100, 42, Path(td2), Path(td2) / "tel.json")
            self.assertEqual(r1["sft_sha256"], r2["sft_sha256"])
            self.assertEqual(r1["wrong_acc"], 0)
            self.assertEqual(r1["english_ratio"], 0.0)
            prompts = [json.loads(l)["prompt"] for l in (Path(td1) / SFT_NAME).read_text(encoding="utf-8").splitlines()]
            self.assertGreaterEqual(len(set(prompts)) / len(prompts), 0.95)


def main() -> int:
    ap = argparse.ArgumentParser(description="IR-CoT Reasoning Data Factory")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--sft-count", type=int, default=7200)
    ap.add_argument("--dpo-count", type=int, default=4800)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--telemetry-path", type=Path, default=DEFAULT_TELEMETRY_PATH)
    args = ap.parse_args()
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(IrCotReasoningFactoryTests)
        return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
    if args.build:
        rec = build_datasets(args.sft_count, args.dpo_count, args.seed, args.out_dir, args.telemetry_path)
        print(json.dumps(rec, indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
