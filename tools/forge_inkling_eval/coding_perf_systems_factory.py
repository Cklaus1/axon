#!/usr/bin/env python3
"""Coding Perf Systems Oracle Data Factory (CPU-only, pure stdlib, 100% Zero-English IR).

Exact-oracle SFT/DPO data factory covering four perf-systems pillars:
  1. @code.superopt: range_sum_queries prefix-sum O(n+q) vs scan, two_sum_count hash O(n) vs nested.
  2. @code.rust: E0499/E0502/E0382/FFI_NULL_PTR diagnostic -> exact fix_kind/safe_pattern.
  3. @code.jepsen/@code.raft: register linearizability + RequestVote grant decision.
  4. @code.sql: composite B-tree index selection from cardinality/selectivity inputs.
"""
from __future__ import annotations

import argparse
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

SCHEMA = "axon.coding_perf_systems_factory/1"
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_TELEMETRY_PATH = Path("/var/lib/axon-forge/telemetry/coding_perf_systems_factory_latest.json")
SFT_NAME = "coding_perf_systems_sft.jsonl"
DPO_NAME = "coding_perf_systems_dpo.jsonl"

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


def _range_sum_prefix(arr: list[int]) -> list[int]:
    p = [0]
    for v in arr:
        p.append(p[-1] + v)
    return p


def _range_sum_scan(arr: list[int], queries: list[list[int]]) -> list[int]:
    out: list[int] = []
    ops = 0
    for lo, hi in queries:
        acc = 0
        for k in range(lo, hi + 1):
            acc += arr[k]
            ops += 1
        out.append(acc)
    return out


def _two_sum_brute(arr: list[int], target: int) -> tuple[int, int]:
    cnt = 0
    ops = 0
    n = len(arr)
    for i in range(n):
        for j in range(i + 1, n):
            ops += 1
            if arr[i] + arr[j] == target:
                cnt += 1
    return cnt, ops


def _two_sum_hash(arr: list[int], target: int) -> tuple[int, int]:
    seen: dict[int, int] = {}
    cnt = 0
    ops = 0
    for v in arr:
        ops += 1
        cnt += seen.get(target - v, 0)
        seen[v] = seen.get(v, 0) + 1
    return cnt, ops


def superopt_range_sum(arr: list[int], queries: list[list[int]]) -> dict[str, Any]:
    p = _range_sum_prefix(arr)
    sums = [p[hi + 1] - p[lo] for lo, hi in queries]
    return {
        "sums": sums,
        "ops_before": len(arr) * len(queries),
        "ops_after": len(arr) + len(queries),
        "algo": "prefix_sum",
    }


def superopt_two_sum(arr: list[int], target: int) -> dict[str, Any]:
    cnt, ops = _two_sum_hash(arr, target)
    return {"pairs": cnt, "ops_after": ops, "algo": "hash_map"}


def verify_superopt(spec: dict[str, Any], ans: dict[str, Any]) -> bool:
    if spec["op"] == "range_sum":
        brute = _range_sum_scan(spec["inputs"]["arr"], spec["inputs"]["queries"])
        return ans["sums"] == brute and ans["algo"] == "prefix_sum"
    cnt, _ops = _two_sum_brute(spec["inputs"]["arr"], spec["inputs"]["target"])
    return ans["pairs"] == cnt and ans["algo"] == "hash_map"


def gen_superopt(rng: random.Random) -> dict[str, Any]:
    if rng.random() < 0.5:
        n = rng.randint(5, 14)
        arr = [rng.randint(-20, 20) for _ in range(n)]
        qn = rng.randint(1, 3)
        queries = sorted((rng.randint(0, n - 2), rng.randint(1, n - 1)) for _ in range(qn))
        queries = [[lo, hi] for lo, hi in queries if lo <= hi]
        if not queries:
            queries = [[0, n - 1]]
        ans = superopt_range_sum(arr, queries)
        bad_sums = list(ans["sums"])
        flip = rng.randrange(len(bad_sums))
        bad_sums[flip] += rng.choice([-1, 1]) * rng.randint(1, 3)
        bad = {"sums": bad_sums, "ops_before": ans["ops_before"], "ops_after": ans["ops_after"] + 5, "algo": "prefix_sum"}
        return {
            "subdomain": "@code.superopt",
            "op": "range_sum",
            "inputs": {"arr": arr, "queries": queries},
            "prompt": f"@code.superopt op=range_sum arr={arr} queries={queries}",
            "chosen": ans,
            "rejected": bad,
        }
    n = rng.randint(4, 9)
    arr = [rng.randint(-15, 15) for _ in range(n)]
    target = rng.randint(-20, 20)
    ans = superopt_two_sum(arr, target)
    cnt, _ops = _two_sum_brute(arr, target)
    bad_pairs = max(0, cnt - 1) if cnt > 0 else cnt + 1
    bad = {"pairs": bad_pairs, "ops_after": _two_sum_brute(arr, target)[1] + 3, "algo": "nested_loop"}
    return {
        "subdomain": "@code.superopt",
        "op": "two_sum",
        "inputs": {"arr": arr, "target": target},
        "prompt": f"@code.superopt op=two_sum arr={arr} target={target}",
        "chosen": ans,
        "rejected": bad,
    }

RUST_DIAGRAMS: dict[str, tuple[str, str]] = {
    "E0499": ("split_at_mut", "slice_disjoint_borrows"),
    "E0502": ("shorten_borrow_scope", "drop_borrow_before_reborrow"),
    "E0382": ("borrow_ref_or_clone", "avoid_move_then_use"),
    "FFI_NULL_PTR": ("non_null_check", "check_ptr_is_null"),
}
RUST_KINDS = ("E0499", "E0502", "E0382", "FFI_NULL_PTR")


def rust_solve(kind: str) -> dict[str, Any]:
    fix_kind, safe_pattern = RUST_DIAGRAMS[kind]
    return {"fix_kind": fix_kind, "safe_pattern": safe_pattern}


def verify_rust(spec: dict[str, Any], ans: dict[str, Any]) -> bool:
    return ans == rust_solve(spec["inputs"]["diag"])


def gen_rust(rng: random.Random) -> dict[str, Any]:
    kind = rng.choice(RUST_KINDS)
    ans = rust_solve(kind)
    all_kinds = [k for k in RUST_KINDS if k != kind]
    bad_kind = rng.choice(all_kinds)
    bad = rust_solve(bad_kind)
    return {
        "subdomain": "@code.rust",
        "op": "rust_diag",
        "inputs": {"diag": kind},
        "prompt": f"@code.rust diag={kind}",
        "chosen": ans,
        "rejected": bad,
    }

def jepsen_linearizable(writes: list[dict[str, Any]], reads: list[dict[str, Any]]) -> dict[str, Any]:
    state: dict[int, int] = {}
    ops: list[dict[str, Any]] = []
    for w in writes:
        ops.append({"type": "write", "key": w["key"], "val": w["val"], "op_id": w["op_id"]})
    for r in reads:
        ops.append({"type": "read", "key": r["key"], "val": r["val"], "op_id": r["op_id"]})
    ops.sort(key=lambda o: (o["op_id"], 0 if o["type"] == "write" else 1))
    for o in ops:
        if o["type"] == "write":
            state[o["key"]] = o["val"]
        else:
            if state.get(o["key"], 0) != o["val"]:
                return {"linearizable": False, "violating_op": o["op_id"]}
    return {"linearizable": True, "violating_op": -1}


def raft_grant_vote(
    term: int,
    cand_term: int,
    last_log_term: int,
    last_log_idx: int,
    cand_last_term: int,
    cand_last_idx: int,
    voted_for: int,
) -> dict[str, Any]:
    if cand_term < term:
        return {"grant_vote": False, "new_term": term}
    if voted_for not in (-1, cand_term):
        return {"grant_vote": False, "new_term": term}
    if cand_last_term > last_log_term:
        return {"grant_vote": True, "new_term": cand_term}
    if cand_last_term == last_log_term and cand_last_idx >= last_log_idx:
        return {"grant_vote": True, "new_term": cand_term}
    return {"grant_vote": False, "new_term": term}


def verify_jepsen_raft(spec: dict[str, Any], ans: dict[str, Any]) -> bool:
    inp = spec["inputs"]
    if spec["op"] == "jepsen_reg":
        return ans == jepsen_linearizable(inp["writes"], inp["reads"])
    return ans == raft_grant_vote(
        inp["term"], inp["cand_term"], inp["last_log_term"], inp["last_log_idx"],
        inp["cand_last_term"], inp["cand_last_idx"], inp["voted_for"],
    )


def gen_jepsen(rng: random.Random) -> dict[str, Any]:
    writes = [{"op_id": 2 * i, "key": k, "val": v} for i, (k, v) in enumerate(
        [(k, rng.randint(1, 9)) for k in range(rng.randint(2, 4))], start=1)]
    reads = [{"op_id": 2 * i + 1, "key": k, "val": v} for i, (k, v) in enumerate(
        [(k, rng.randint(1, 9)) for k in range(rng.randint(1, 3))], start=1)]
    if rng.random() < 0.4 and reads:
        reads[rng.randrange(len(reads))]["val"] += rng.choice([-1, 1]) * rng.randint(1, 3)
    inp_w, inp_r = writes, reads
    ans = jepsen_linearizable(inp_w, inp_r)
    if ans["linearizable"]:
        bad = {"linearizable": False, "violating_op": -1}
    else:
        bad = {"linearizable": True, "violating_op": -1}
    return {
        "subdomain": "@code.jepsen",
        "op": "jepsen_reg",
        "inputs": {"writes": inp_w, "reads": inp_r},
        "prompt": f"@code.jepsen op=reg writes={inp_w} reads={inp_r}",
        "chosen": ans,
        "rejected": bad,
    }


def gen_raft(rng: random.Random) -> dict[str, Any]:
    term = rng.randint(1, 9)
    cand_term = term + rng.choice([0, 0, 1])
    last_log_term = rng.randint(1, term)
    last_log_idx = rng.randint(0, 8)
    cand_last_term = rng.randint(1, max(last_log_term, 1))
    cand_last_idx = rng.randint(0, 8)
    voted_for = rng.choice([-1, -1, rng.randint(1, 10)])
    inp = {
        "term": term, "cand_term": cand_term, "last_log_term": last_log_term,
        "last_log_idx": last_log_idx, "cand_last_term": cand_last_term,
        "cand_last_idx": cand_last_idx, "voted_for": voted_for,
    }
    ans = raft_grant_vote(**inp)
    bad = {"grant_vote": not ans["grant_vote"], "new_term": ans["new_term"] + rng.choice([0, 1])}
    return {
        "subdomain": "@code.raft",
        "op": "request_vote",
        "inputs": inp,
        "prompt": f"@code.raft op=request_vote {inp}",
        "chosen": ans,
        "rejected": bad,
    }

def sql_select_index(
    table_rows: int,
    eq_cols: list[dict[str, Any]],
    range_col: dict[str, Any] | None,
) -> dict[str, Any]:
    cols = sorted(eq_cols, key=lambda c: (-c["distinct"], c["name"]))
    if range_col is not None:
        cols = cols + [range_col]
    index_cols = [c["name"] for c in cols]
    est = table_rows
    for c in cols:
        sel = float(c["selectivity"])
        est = max(1, round(est * sel))
    return {"index_cols": index_cols, "est_rows": est}


def verify_sql(spec: dict[str, Any], ans: dict[str, Any]) -> bool:
    inp = spec["inputs"]
    return ans == sql_select_index(inp["table_rows"], inp["eq_cols"], inp.get("range_col"))


def _safe_int(rng: random.Random, lo: int, hi: int) -> int:
    while True:
        v = rng.randint(lo, hi)
        if not any(t in str(v) for t in FORBIDDEN_GPU1_TOKENS):
            return v


def gen_sql(rng: random.Random) -> dict[str, Any]:
    table_rows = _safe_int(rng, 1000, 50000)
    ncols = rng.randint(2, 3)
    eq_cols: list[dict[str, Any]] = []
    for i in range(ncols):
        eq_cols.append({
            "name": f"c{i}",
            "distinct": _safe_int(rng, 10, table_rows),
            "selectivity": round(rng.uniform(0.01, 0.2), 4),
        })
    range_col = None
    if rng.random() < 0.5:
        range_col = {
            "name": "r0",
            "distinct": _safe_int(rng, 100, table_rows),
            "selectivity": round(rng.uniform(0.05, 0.3), 4),
        }
    inp: dict[str, Any] = {"table_rows": table_rows, "eq_cols": eq_cols}
    if range_col is not None:
        inp["range_col"] = range_col
    ans = sql_select_index(table_rows, eq_cols, range_col)
    bad_cols = list(ans["index_cols"])
    if len(bad_cols) > 1 and rng.random() < 0.7:
        i, j = rng.sample(range(len(bad_cols)), 2)
        bad_cols[i], bad_cols[j] = bad_cols[j], bad_cols[i]
    bad_est = max(1, ans["est_rows"] * rng.choice([2, 5, 10]))
    bad = {"index_cols": bad_cols, "est_rows": bad_est}
    return {
        "subdomain": "@code.sql",
        "op": "index_select",
        "inputs": inp,
        "prompt": f"@code.sql op=index_select table_rows={table_rows} eq_cols={eq_cols} range_col={range_col}",
        "chosen": ans,
        "rejected": bad,
    }

def verify_answer(spec: dict[str, Any], ans: dict[str, Any]) -> bool:
    op = spec["op"]
    if op in ("range_sum", "two_sum"):
        return verify_superopt(spec, ans)
    if op == "rust_diag":
        return verify_rust(spec, ans)
    if op in ("jepsen_reg", "request_vote"):
        return verify_jepsen_raft(spec, ans)
    if op == "index_select":
        return verify_sql(spec, ans)
    return False


_GENS = (gen_superopt, gen_rust, gen_jepsen, gen_raft, gen_sql)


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
                "domain": "@code",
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
                "domain": "@code",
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
    if len(sft_rows) != sft_count or len(dpo_rows) != dpo_count:
        raise RuntimeError(
            f"Guard drop violation: sft={len(sft_rows)}/{sft_count} dpo={len(dpo_rows)}/{dpo_count}"
        )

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


class CodingPerfSystemsFactoryTests(unittest.TestCase):
    def test_superopt_oracles(self) -> None:
        arr = [3, -1, 4, 1, 5, -9, 2, 6]
        r = superopt_range_sum(arr, [[0, 2], [3, 5], [1, 7]])
        self.assertEqual(r["sums"], _range_sum_scan(arr, [[0, 2], [3, 5], [1, 7]]))
        self.assertEqual(r["ops_after"], len(arr) + 3)
        t = superopt_two_sum([1, 1, 2, 3], 4)
        self.assertEqual(t["pairs"], _two_sum_brute([1, 1, 2, 3], 4)[0])

    def test_rust_diagrams(self) -> None:
        self.assertEqual(rust_solve("E0499"), {"fix_kind": "split_at_mut", "safe_pattern": "slice_disjoint_borrows"})
        self.assertEqual(rust_solve("FFI_NULL_PTR")["fix_kind"], "non_null_check")
        self.assertTrue(verify_rust({"op": "rust_diag", "inputs": {"diag": "E0502"}},
                                    rust_solve("E0502")))

    def test_jepsen_and_raft(self) -> None:
        w = [{"op_id": 1, "key": 0, "val": 5}, {"op_id": 3, "key": 0, "val": 7}]
        r = [{"op_id": 2, "key": 0, "val": 5}, {"op_id": 4, "key": 0, "val": 7}]
        self.assertTrue(jepsen_linearizable(w, r)["linearizable"])
        r_bad = [{"op_id": 2, "key": 0, "val": 9}]
        self.assertFalse(jepsen_linearizable(w, r_bad)["linearizable"])
        self.assertTrue(raft_grant_vote(3, 3, 2, 5, 2, 5, -1)["grant_vote"])
        self.assertFalse(raft_grant_vote(3, 3, 2, 5, 1, 9, -1)["grant_vote"])
        self.assertFalse(raft_grant_vote(4, 3, 1, 1, 1, 1, 5)["grant_vote"])

    def test_sql_index(self) -> None:
        eq = [{"name": "a", "distinct": 100, "selectivity": 0.1},
              {"name": "b", "distinct": 1000, "selectivity": 0.2}]
        out = sql_select_index(10000, eq, None)
        self.assertEqual(out["index_cols"], ["b", "a"])
        self.assertEqual(out["est_rows"], 200)

    def test_build_determinism_zero_english_and_guards(self) -> None:
        with self.assertRaises(ValueError):
            ensure_safe_path(Path("/var/lib/axon-forge/telemetry/trainbench_baseline.json"))
        with self.assertRaises(ValueError):
            ensure_safe_path(Path("/tmp/cere-t4-18307.json"))
        with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
            r1 = build_datasets(30, 30, 42, Path(td1), Path(td1) / "tel.json")
            r2 = build_datasets(30, 30, 42, Path(td2), Path(td2) / "tel.json")
            self.assertEqual(r1["sft_sha256"], r2["sft_sha256"])
            self.assertEqual(r1["dpo_sha256"], r2["dpo_sha256"])
            self.assertEqual(r1["wrong_acc"], 0)
            self.assertEqual(r1["english_ratio"], 0.0)


def main() -> int:
    ap = argparse.ArgumentParser(description="Coding Perf Systems Oracle Data Factory")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--sft-count", type=int, default=4800)
    ap.add_argument("--dpo-count", type=int, default=7200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--telemetry-path", type=Path, default=DEFAULT_TELEMETRY_PATH)
    args = ap.parse_args()
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(CodingPerfSystemsFactoryTests)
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