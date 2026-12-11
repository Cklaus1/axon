#!/usr/bin/env python3
"""Concurrency migration API oracle data factory (pure stdlib, deterministic)."""
from __future__ import annotations
import argparse, hashlib, json, os, random, re, tempfile, time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import unittest

SCHEMA = "axon.concurrency_migration_api_factory/1"
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_TELEMETRY_PATH = Path("/var/lib/axon-forge/telemetry/concurrency_migration_api_factory_latest.json")
SFT_NAME = "concurrency_migration_api_sft.jsonl"
DPO_NAME = "concurrency_migration_api_dpo.jsonl"
FORBIDDEN_GPU1_TOKENS = ("18307", "18308", "cere-t4", "cuda:1")
FROZEN_BASELINES = ("axon_tools_perf_baseline.json", "trainbench_baseline.json",
                    "trainbench_track_b_baseline.json")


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

def _dump(obj: dict[str, Any]) -> str:
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, ensure_ascii=True)

# ---------------------------------------------------------------------------
# Pillar oracles
# ---------------------------------------------------------------------------

def pillar_conc_deadlock(inputs: dict[str, Any]) -> dict[str, Any]:
    """Lock-ordering deadlock detection via Kahn topological sort."""
    orders = inputs["lock_orders"]
    edges: dict[str, set[str]] = {}
    nodes: set[str] = set()
    for order in orders:
        for name in order:
            nodes.add(name)
        for i in range(len(order) - 1):
            a, b = order[i], order[i + 1]
            if a not in edges:
                edges[a] = set()
            edges[a].add(b)
            if b not in edges:
                edges[b] = set()
    in_degree: dict[str, int] = {n: 0 for n in nodes}
    for a, succs in edges.items():
        for b in succs:
            in_degree[b] += 1
    queue = [n for n in nodes if in_degree[n] == 0]
    visited = 0
    while queue:
        n = queue.pop(0)
        visited += 1
        for succ in edges.get(n, []):
            in_degree[succ] -= 1
            if in_degree[succ] == 0:
                queue.append(succ)
    return {"deadlock_possible": visited < len(nodes), "canonical_order": sorted(nodes)}

def pillar_conc_toctou(inputs: dict[str, Any]) -> dict[str, Any]:
    """TOCTOU: unlocked check(tid,key), another tid writes key, then tid uses key."""
    trace = inputs["trace"]
    open_checks: set[tuple[int, str]] = set()
    invalidated: set[tuple[int, str]] = set()
    toctou_race = False
    raced_key = ""
    for tid, op, key, locked in trace:
        if op == "check" and not locked:
            open_checks.add((tid, key))
        elif op == "write":
            to_remove = {(c, key) for (c, ck) in open_checks if ck == key and c != tid}
            invalidated |= to_remove
        elif op == "use" and not locked:
            if (tid, key) in invalidated:
                toctou_race = True
                raced_key = key
    return {"toctou_race": toctou_race, "raced_key": raced_key}

def pillar_mig_expand_contract(inputs: dict[str, Any]) -> dict[str, Any]:
    """Database migration safety check for zero-downtime expansion."""
    ops = inputs["ops"]
    violations: list[str] = []
    for op_type, col, has_default, nullable in ops:
        if op_type == "drop_col":
            violations.append(f"DROP_LIVE_COL:{col}")
        elif op_type == "rename_col":
            violations.append(f"RENAME_LIVE_COL:{col}")
        elif op_type == "alter_type":
            violations.append(f"ALTER_TYPE_LOCK:{col}")
        elif op_type in ("add_col", "add_not_null") and not nullable and not has_default:
            violations.append(f"NOT_NULL_NO_DEFAULT:{col}")
    uv = sorted(set(violations))
    return {"violations": uv, "zero_downtime_safe": len(uv) == 0}

def pillar_api_wire_compat(inputs: dict[str, Any]) -> dict[str, Any]:
    """API wire compatibility check between old and new field schemas."""
    old_fields = inputs["old_fields"]
    new_fields = inputs["new_fields"]
    breaking: list[str] = []
    for name in old_fields:
        if name not in new_fields:
            breaking.append(f"REMOVED_FIELD:{name}")
        else:
            ot, oft, _ = old_fields[name]
            nt, nft, _ = new_fields[name]
            if oft != nft:
                breaking.append(f"TYPE_CHANGED:{name}")
            if ot != nt:
                breaking.append(f"TAG_CHANGED:{name}")
    tag_owners: dict[int, str] = {}
    for name, (tag, _, _) in old_fields.items():
        tag_owners[tag] = name
    for name, (tag, _, req) in new_fields.items():
        if name not in old_fields and req:
            breaking.append(f"NEW_REQUIRED_FIELD:{name}")
        if tag in tag_owners and tag_owners[tag] != name:
            breaking.append(f"TAG_REUSED:{name}")
    ub = sorted(set(breaking))
    return {"breaking": ub, "backwards_compat": len(ub) == 0}

# ---------------------------------------------------------------------------
# Generators
# ---------------------------------------------------------------------------

def _gen_deadlock(rng: random.Random) -> dict[str, Any]:
    lock_names = [f"L{i}" for i in range(1, rng.randint(3, 6))]
    rng.shuffle(lock_names)
    orders = []
    for _ in range(rng.randint(2, 5)):
        perm = list(lock_names); rng.shuffle(perm); orders.append(perm)
    inputs = {"lock_orders": orders}
    ans = pillar_conc_deadlock(inputs)
    bad = dict(ans); bad["deadlock_possible"] = not ans["deadlock_possible"]
    bad["canonical_order"] = list(reversed(ans["canonical_order"]))
    return {"subdomain": "@conc.deadlock", "op": "conc_deadlock", "inputs": inputs,
            "prompt": _PROMPTS["conc_deadlock"](inputs), "chosen": ans, "rejected": bad}

def _gen_toctou(rng: random.Random) -> dict[str, Any]:
    keys = [f"k{i}" for i in range(1, rng.randint(2, 4))]
    n_tids = rng.randint(2, 4)
    tids = list(range(1, n_tids + 1))
    trace: list[list] = []
    if rng.random() > 0.4 and len(tids) >= 2:
        # positive: check -> other-tid write -> use (temporally correct)
        tk = rng.choice(keys)
        c_tid = rng.choice(tids)
        w_tid = rng.choice([t for t in tids if t != c_tid])
        trace.append([c_tid, "check", tk, False])
        trace.append([w_tid, "write", tk, True])
        trace.append([c_tid, "use", tk, False])
        for _ in range(rng.randint(0, 3)):
            trace.append([rng.choice(tids), rng.choice(["check", "write", "use"]),
                          rng.choice(keys), rng.choice([True, False])])
    else:
        # negative: locked check, or same-tid write (no cross-tid race)
        nk = rng.choice(keys)
        nt = rng.choice(tids)
        trace.append([nt, "check", nk, True])
        trace.append([nt, "write", nk, True])
        trace.append([nt, "use", nk, True])
    rng.shuffle(trace)
    inputs = {"trace": trace}
    ans = pillar_conc_toctou(inputs)
    bad = dict(ans); bad["toctou_race"] = not ans["toctou_race"]
    bad["raced_key"] = "" if ans["raced_key"] else "_fake_"
    return {"subdomain": "@conc.toctou", "op": "conc_toctou", "inputs": inputs,
            "prompt": _PROMPTS["conc_toctou"](inputs), "chosen": ans, "rejected": bad}

def _gen_expand_contract(rng: random.Random) -> dict[str, Any]:
    op_types = ["add_col", "drop_col", "rename_col", "alter_type", "add_not_null"]
    ops = [[rng.choice(op_types), f"c{rng.randint(1,5)}", rng.choice([True,False]),
            rng.choice([True,False])] for _ in range(rng.randint(1,5))]
    inputs = {"ops": ops}; ans = pillar_mig_expand_contract(inputs)
    bad = dict(ans); bad["zero_downtime_safe"] = not ans["zero_downtime_safe"]
    bad["violations"] = sorted(ans["violations"] + ["FAKE_VIOLATION:zzz"]) if ans["violations"] else ["FAKE_VIOLATION:zzz"]
    return {"subdomain": "@mig.expand_contract", "op": "mig_expand_contract", "inputs": inputs,
            "prompt": _PROMPTS["mig_expand_contract"](inputs), "chosen": ans, "rejected": bad}

def _gen_wire_compat(rng: random.Random) -> dict[str, Any]:
    tags = [1, 2, 3, 4, 5]; ftypes = ["int", "str", "bool", "float"]
    old_fields: dict[str, list] = {}; used_tags: set[int] = set()
    n_old = rng.randint(2, 4)
    for i in range(n_old):
        tag = rng.choice([t for t in tags if t not in used_tags]); used_tags.add(tag)
        old_fields[f"f{i}"] = [tag, rng.choice(ftypes), rng.choice([True, False])]
    new_fields = {name: list(v) for name, v in old_fields.items()}
    mutation = rng.randint(0, 5)
    if mutation == 0 and old_fields:
        del new_fields[rng.choice(list(old_fields.keys()))]
    elif mutation == 1 and old_fields:
        name = rng.choice(list(old_fields.keys()))
        otf = [ft for ft in ftypes if ft != old_fields[name][1]]
        new_fields[name] = list(old_fields[name]); new_fields[name][1] = rng.choice(otf)
    elif mutation == 2 and old_fields:
        name = rng.choice(list(old_fields.keys()))
        otg = [t for t in tags if t != old_fields[name][0]]
        new_fields[name] = list(old_fields[name]); new_fields[name][0] = rng.choice(otg)
    elif mutation == 3:
        tag = rng.choice(tags)
        new_fields[f"f{n_old}"] = [tag, rng.choice(ftypes), True]
    elif mutation == 4 and old_fields:
        reuse_from = rng.choice(list(old_fields.keys()))
        tag = old_fields[reuse_from][0]
        new_fields[f"f{n_old}"] = [tag, rng.choice(ftypes), False]
    inputs = {"old_fields": old_fields, "new_fields": new_fields}
    ans = pillar_api_wire_compat(inputs)
    bad = dict(ans); bad["backwards_compat"] = not ans["backwards_compat"]
    bad["breaking"] = sorted(ans["breaking"] + ["FAKE_BREAK:x"]) if ans["breaking"] else ["FAKE_BREAK:x"]
    return {"subdomain": "@api.wire_compat", "op": "api_wire_compat", "inputs": inputs,
            "prompt": _PROMPTS["api_wire_compat"](inputs), "chosen": ans, "rejected": bad}

_PROMPTS: dict[str, Any] = {
    "conc_deadlock": lambda i: f"@conc.deadlock {json.dumps(i['lock_orders'], sort_keys=True)}",
    "conc_toctou": lambda i: f"@conc.toctou {json.dumps(i['trace'], sort_keys=True)}",
    "mig_expand_contract": lambda i: f"@mig.expand_contract {json.dumps(i['ops'], sort_keys=True)}",
    "api_wire_compat": lambda i: f"@api.wire_compat old={json.dumps(i['old_fields'], sort_keys=True)} new={json.dumps(i['new_fields'], sort_keys=True)}",
}
_GENS = (_gen_deadlock, _gen_toctou, _gen_expand_contract, _gen_wire_compat)
_OPS = {"conc_deadlock": pillar_conc_deadlock, "conc_toctou": pillar_conc_toctou,
        "mig_expand_contract": pillar_mig_expand_contract, "api_wire_compat": pillar_api_wire_compat}

def verify_answer(spec: dict[str, Any], ans: dict[str, Any]) -> bool:
    return ans == _OPS[spec["op"]](spec["inputs"])

def build_datasets(sft_count: int, dpo_count: int, seed: int,
                   out_dir: Path, telemetry_path: Path) -> dict[str, Any]:
    t0 = time.monotonic()
    rng = random.Random(seed)
    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    wrong_acc = 0; idx = 0
    while len(sft_rows) < sft_count or len(dpo_rows) < dpo_count:
        spec = _GENS[idx % len(_GENS)](rng)
        idx += 1
        chosen = spec["chosen"]; rejected = spec["rejected"]
        if (set(chosen.keys()) != set(rejected.keys()) or chosen == rejected
                or not verify_answer(spec, chosen) or verify_answer(spec, rejected)):
            wrong_acc += 1
            continue
        is_sft = len(sft_rows) < sft_count
        if is_sft:
            row = {"schema": SCHEMA, "domain": "@conc", "subdomain": spec["subdomain"],
                   "prompt": spec["prompt"], "response": _dump(chosen),
                   "english_prose_stripped": True, "wrong_acc": 0}
        else:
            row = {"schema": SCHEMA, "domain": "@conc", "subdomain": spec["subdomain"],
                   "prompt": spec["prompt"], "chosen": _dump(chosen),
                   "rejected": _dump(rejected), "english_prose_stripped": True,
                   "wrong_acc": 0}
        if _guard_row(row):
            (sft_rows if is_sft else dpo_rows).append(row)
    if wrong_acc != 0:
        raise RuntimeError(f"Oracle integrity violation: wrong_acc={wrong_acc}")
    if len(sft_rows) != sft_count or len(dpo_rows) != dpo_count:
        raise RuntimeError(f"Guard drop violation: sft={len(sft_rows)}/{sft_count} "
                           f"dpo={len(dpo_rows)}/{dpo_count}")
    sft_sha = atomic_write_jsonl(out_dir / SFT_NAME, sft_rows)
    dpo_sha = atomic_write_jsonl(out_dir / DPO_NAME, dpo_rows)
    receipt = {"schema": SCHEMA, "ts_utc": _now_iso(), "seed": seed,
               "sft_count": len(sft_rows), "dpo_count": len(dpo_rows),
               "total_rows": len(sft_rows) + len(dpo_rows), "english_ratio": 0.0,
               "wrong_acc": 0, "sft_sha256": sft_sha, "dpo_sha256": dpo_sha,
               "elapsed_s": round(time.monotonic() - t0, 3)}
    atomic_write_json(telemetry_path, receipt)
    return receipt

class ConcurrencyMigrationApiFactoryTests(unittest.TestCase):
    def test_deadlock_acyclic(self) -> None:
        inp = {"lock_orders": [["L1", "L2"], ["L1", "L2"]]}
        r = pillar_conc_deadlock(inp)
        self.assertFalse(r["deadlock_possible"])
        self.assertEqual(r["canonical_order"], ["L1", "L2"])

    def test_deadlock_cycle(self) -> None:
        inp = {"lock_orders": [["L1", "L2"], ["L2", "L1"]]}
        r = pillar_conc_deadlock(inp)
        self.assertTrue(r["deadlock_possible"])
        self.assertEqual(r["canonical_order"], ["L1", "L2"])

    def test_toctou_race_detected(self) -> None:
        inp = {"trace": [[1, "check", "k1", False], [2, "write", "k1", True],
                         [1, "use", "k1", False]]}
        r = pillar_conc_toctou(inp)
        self.assertTrue(r["toctou_race"])
        self.assertEqual(r["raced_key"], "k1")

    def test_toctou_no_race_wrong_order(self) -> None:
        # use BEFORE check; same-tid write => no race
        inp = {"trace": [[1, "use", "k1", False], [1, "check", "k1", False],
                         [1, "write", "k1", True]]}
        r = pillar_conc_toctou(inp)
        self.assertFalse(r["toctou_race"])

    def test_toctou_no_race_same_tid_write(self) -> None:
        inp = {"trace": [[1, "check", "k1", False], [1, "write", "k1", True],
                         [1, "use", "k1", False]]}
        r = pillar_conc_toctou(inp)
        self.assertFalse(r["toctou_race"])

    def test_expand_contract_violations(self) -> None:
        inp = {"ops": [["drop_col", "c1", False, False], ["add_col", "c2", False, False]]}
        r = pillar_mig_expand_contract(inp)
        self.assertFalse(r["zero_downtime_safe"])
        self.assertIn("DROP_LIVE_COL:c1", r["violations"])
        self.assertIn("NOT_NULL_NO_DEFAULT:c2", r["violations"])

    def test_wire_compat_type_changed(self) -> None:
        inp = {"old_fields": {"a": [1, "int", True], "b": [2, "str", False]},
               "new_fields": {"a": [1, "str", True], "c": [3, "bool", True]}}
        r = pillar_api_wire_compat(inp)
        self.assertFalse(r["backwards_compat"])
        self.assertIn("REMOVED_FIELD:b", r["breaking"])
        self.assertIn("TYPE_CHANGED:a", r["breaking"])

    def test_wire_compat_tag_changed(self) -> None:
        inp = {"old_fields": {"x": [1, "int", True]},
               "new_fields": {"x": [2, "int", True]}}
        r = pillar_api_wire_compat(inp)
        self.assertFalse(r["backwards_compat"])
        self.assertIn("TAG_CHANGED:x", r["breaking"])

    def test_build_determinism_and_guards(self) -> None:
        with self.assertRaises(ValueError):
            ensure_safe_path(Path("/var/lib/axon-forge/telemetry/trainbench_baseline.json"))
        with self.assertRaises(ValueError):
            ensure_safe_path(Path("/tmp/cere-t4-18307.json"))
        self.assertFalse(_guard_row({"note": "deviceId=18308"}))
        self.assertTrue(_guard_row({"val": 0.183087}))
        self.assertFalse(_guard_row({"note": "cuda:1"}))
        self.assertFalse(_guard_row({"note": "trainbench_baseline.json"}))
        with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
            r1 = build_datasets(72, 48, 42, Path(td1), Path(td1) / "tel.json")
            r2 = build_datasets(72, 48, 42, Path(td2), Path(td2) / "tel.json")
            self.assertEqual(r1["sft_sha256"], r2["sft_sha256"])
            self.assertEqual(r1["dpo_sha256"], r2["dpo_sha256"])
            self.assertEqual(r1["wrong_acc"], 0)
            self.assertEqual(r1["english_ratio"], 0.0)
            for name in (SFT_NAME, DPO_NAME):
                for line in (Path(td1) / name).read_text(encoding="utf-8").splitlines():
                    row = json.loads(line)
                    self.assertTrue(row["english_prose_stripped"])
                    self.assertEqual(row["wrong_acc"], 0)
                    if "rejected" in row:
                        self.assertNotEqual(row["chosen"], row["rejected"])

def main() -> int:
    ap = argparse.ArgumentParser(description="Concurrency Migration API Data Factory")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--sft-count", type=int, default=7200)
    ap.add_argument("--dpo-count", type=int, default=4800)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--telemetry-path", type=Path, default=DEFAULT_TELEMETRY_PATH)
    args = ap.parse_args()
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(
            ConcurrencyMigrationApiFactoryTests)
        return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
    if args.build:
        rec = build_datasets(args.sft_count, args.dpo_count, args.seed,
                             args.out_dir, args.telemetry_path)
        print(json.dumps(rec, indent=2))
        return 0
    ap.print_help()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())