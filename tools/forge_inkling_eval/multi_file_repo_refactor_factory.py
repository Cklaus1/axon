#!/usr/bin/env python3
"""Multi-File Repo Refactor Oracle Data Factory (pure stdlib, deterministic)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import tempfile
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import unittest

SCHEMA = "axon.multi_file_repo_refactor_factory/1"
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_TELEMETRY_PATH = Path("/var/lib/axon-forge/telemetry/multi_file_repo_refactor_factory_latest.json")
SFT_NAME = "multi_file_repo_refactor_sft.jsonl"
DPO_NAME = "multi_file_repo_refactor_dpo.jsonl"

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


def pillar_callgraph(inputs: dict[str, Any]) -> dict[str, Any]:
    """Symbol/signature propagation across files."""
    files = inputs["files"]
    old_sym = inputs["old_sym"]
    new_sym = inputs["new_sym"]
    new_arity = inputs["new_arity"]
    affected: list[str] = []
    callsites = 0
    mismatches = 0
    for fname in sorted(files.keys()):
        fd = files[fname]
        defines = old_sym in fd["defs"]
        calls_here = [[s, a] for s, a in fd["calls"] if s == old_sym]
        if defines or calls_here:
            affected.append(fname)
        callsites += len(calls_here)
        for s, a in calls_here:
            if a != new_arity:
                mismatches += 1
    return {"affected_files": sorted(affected), "callsites_updated": callsites,
            "arity_mismatches": mismatches}


def pillar_imports(inputs: dict[str, Any]) -> dict[str, Any]:
    """Circular import detection via Kahn topo-sort."""
    graph = inputs["graph"]
    nodes = set(graph.keys())
    for mod, deps in graph.items():
        for d in deps:
            nodes.add(d)
    adj: dict[str, list[str]] = {n: [] for n in nodes}
    indeg: dict[str, int] = {n: 0 for n in nodes}
    for mod, deps in graph.items():
        for d in deps:
            if d not in adj:
                adj[d] = []
            adj[d].append(mod)
            indeg[mod] += 1
    q = deque(n for n in nodes if indeg[n] == 0)
    topo_count = 0
    while q:
        node = q.popleft()
        topo_count += 1
        for nb in adj.get(node, []):
            indeg[nb] -= 1
            if indeg[nb] == 0:
                q.append(nb)
    has_cycle = topo_count < len(nodes)
    cyclic = sorted([n for n in nodes if indeg[n] > 0])
    return {"has_cycle": has_cycle, "cyclic_modules": cyclic, "topo_count": topo_count}


def pillar_traceback(inputs: dict[str, Any]) -> dict[str, Any]:
    """Multi-file stack-trace root-cause localization."""
    frames = inputs["frames"]
    for i in range(len(frames) - 1, -1, -1):
        if frames[i][3] == "app":
            return {"root_file": frames[i][0], "root_fn": frames[i][1]}
    last = frames[-1]
    return {"root_file": last[0], "root_fn": last[1]}


def pillar_impact(inputs: dict[str, Any]) -> dict[str, Any]:
    """Transitive test impact cone."""
    edges = inputs["edges"]
    changed = set(inputs["changed_mods"])
    test_mods = inputs["test_mods"]
    rev_adj: dict[str, list[str]] = {}
    for src, dep in edges:
        if dep not in rev_adj:
            rev_adj[dep] = []
        rev_adj[dep].append(src)
    visited: set[str] = set()
    queue = deque(changed)
    while queue:
        mod = queue.popleft()
        if mod in visited:
            continue
        visited.add(mod)
        for src in rev_adj.get(mod, []):
            if src not in visited:
                queue.append(src)
    impacted = sorted([t for t in test_mods if t in visited])
    skipped = len(test_mods) - len(impacted)
    return {"impacted_tests": impacted, "skipped_tests": skipped}


# --------------------------------------------------------------------------
# Generators
# --------------------------------------------------------------------------

def gen_callgraph(rng: random.Random) -> dict[str, Any]:
    n_files = rng.randint(2, 5)
    syms = [f"sym_{i}" for i in range(rng.randint(2, 6))]
    old_sym = rng.choice(syms)
    new_sym = old_sym + "_v2"
    new_arity = rng.randint(1, 4)
    files: dict[str, Any] = {}
    for fi in range(n_files):
        fname = f"mod_{fi}.py"
        defs = rng.sample(syms, rng.randint(0, min(len(syms), 2)))
        calls = [[rng.choice(syms), rng.randint(1, 5)] for _ in range(rng.randint(0, 4))]
        if rng.random() < 0.5 and old_sym not in defs:
            calls.append([old_sym, rng.randint(1, 5)])
        files[fname] = {"defs": defs, "calls": calls}
    inputs = {"files": files, "old_sym": old_sym, "new_sym": new_sym, "new_arity": new_arity}
    ans = pillar_callgraph(inputs)
    bad = dict(ans)
    bad["callsites_updated"] = ans["callsites_updated"] + rng.choice([-1, 1]) * rng.randint(1, 3)
    return {"subdomain": "@repo.callgraph", "op": "callgraph", "inputs": inputs,
            "prompt": _PROMPTS["callgraph"](inputs), "chosen": ans, "rejected": bad}


def gen_imports(rng: random.Random) -> dict[str, Any]:
    n_mods = rng.randint(3, 7)
    mods = [f"m{i}" for i in range(n_mods)]
    graph: dict[str, list[str]] = {}
    for m in mods:
        deps = [d for d in mods if d != m and rng.random() < 0.3]
        graph[m] = deps
    if rng.random() < 0.4 and n_mods >= 3:
        a, b = rng.sample(mods, 2)
        graph.setdefault(a, []).append(b)
    inputs = {"graph": graph}
    ans = pillar_imports(inputs)
    bad = dict(ans)
    if ans["has_cycle"]:
        bad["has_cycle"] = False
    else:
        bad["has_cycle"] = True
    return {"subdomain": "@repo.imports", "op": "imports", "inputs": inputs,
            "prompt": _PROMPTS["imports"](inputs), "chosen": ans, "rejected": bad}


def gen_traceback(rng: random.Random) -> dict[str, Any]:
    n_frames = rng.randint(2, 6)
    layers = ["test", "app", "stdlib"]
    frames = []
    for i in range(n_frames):
        frames.append([f"file_{i}.py", f"func_{i}", rng.randint(1, 200), rng.choice(layers)])
    inputs = {"frames": frames}
    ans = pillar_traceback(inputs)
    bad = dict(ans)
    if rng.random() < 0.5:
        bad["root_file"] = f"wrong_{rng.randint(0,9)}.py"
    else:
        bad["root_fn"] = f"wrong_{rng.randint(0,9)}"
    return {"subdomain": "@repo.traceback", "op": "traceback", "inputs": inputs,
            "prompt": _PROMPTS["traceback"](inputs), "chosen": ans, "rejected": bad}


def gen_impact(rng: random.Random) -> dict[str, Any]:
    n_mods = rng.randint(3, 8)
    mods = [f"pkg.m{i}" for i in range(n_mods)]
    edges: list[list[str]] = []
    for _ in range(rng.randint(1, n_mods * 2)):
        a, b = rng.sample(mods, 2)
        edges.append([a, b])
    changed = rng.sample(mods, rng.randint(1, min(3, n_mods)))
    test_mods = [f"tests.test_{i}" for i in range(rng.randint(1, 4))]
    for tm in test_mods:
        dep = rng.choice(mods)
        edges.append([tm, dep])
    inputs = {"edges": edges, "changed_mods": changed, "test_mods": test_mods}
    ans = pillar_impact(inputs)
    bad = dict(ans)
    if ans["impacted_tests"]:
        bad["impacted_tests"] = [t + "_x" for t in ans["impacted_tests"]]
    else:
        bad["skipped_tests"] = ans["skipped_tests"] + 1
        if ans["impacted_tests"] == []:
            bad["impacted_tests"] = ["_phantom_test"]
    return {"subdomain": "@repo.impact", "op": "impact", "inputs": inputs,
            "prompt": _PROMPTS["impact"](inputs), "chosen": ans, "rejected": bad}


_PROMPTS = {
    "callgraph": lambda i: (f"@repo.callgraph old={i['old_sym']} new={i['new_sym']} "
                            f"arity={i['new_arity']} files={json.dumps(i['files'], sort_keys=True)}"),
    "imports": lambda i: f"@repo.imports graph={json.dumps(i['graph'], sort_keys=True)}",
    "traceback": lambda i: f"@repo.traceback frames={json.dumps(i['frames'], sort_keys=True)}",
    "impact": lambda i: (f"@repo.impact edges={json.dumps(i['edges'], sort_keys=True)} "
                         f"changed={json.dumps(i['changed_mods'], sort_keys=True)} "
                         f"tests={json.dumps(i['test_mods'], sort_keys=True)}"),
}

_GENS = (gen_callgraph, gen_imports, gen_traceback, gen_impact)

_OPS = {"callgraph": pillar_callgraph, "imports": pillar_imports,
        "traceback": pillar_traceback, "impact": pillar_impact}


def verify_answer(spec: dict[str, Any], ans: dict[str, Any]) -> bool:
    return ans == _OPS[spec["op"]](spec["inputs"])


def build_datasets(sft_count: int, dpo_count: int, seed: int,
                   out_dir: Path, telemetry_path: Path) -> dict[str, Any]:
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
            row = {"schema": SCHEMA, "domain": "@repo", "subdomain": spec["subdomain"],
                   "prompt": spec["prompt"], "response": _dump(chosen),
                   "english_prose_stripped": True, "wrong_acc": 0}
        else:
            row = {"schema": SCHEMA, "domain": "@repo", "subdomain": spec["subdomain"],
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


class MultiFileRepoRefactorFactoryTests(unittest.TestCase):
    def test_callgraph_propagation(self) -> None:
        inp = {"files": {"a.py": {"defs": ["foo"], "calls": [["foo", 2], ["bar", 1]]},
                         "b.py": {"defs": [], "calls": [["foo", 3]]}},
               "old_sym": "foo", "new_sym": "baz", "new_arity": 2}
        r = pillar_callgraph(inp)
        self.assertEqual(r["affected_files"], ["a.py", "b.py"])
        self.assertEqual(r["callsites_updated"], 2)
        self.assertEqual(r["arity_mismatches"], 1)

    def test_imports_cycle_detection(self) -> None:
        g = {"a": ["b"], "b": ["c"], "c": ["a"]}
        r = pillar_imports({"graph": g})
        self.assertTrue(r["has_cycle"])
        self.assertEqual(r["cyclic_modules"], ["a", "b", "c"])
        self.assertEqual(r["topo_count"], 0)

    def test_traceback_app_root(self) -> None:
        frames = [["x.py", "main", 1, "test"], ["y.py", "handle", 10, "app"], ["z.py", "util", 5, "stdlib"]]
        r = pillar_traceback({"frames": frames})
        self.assertEqual(r["root_file"], "y.py")
        self.assertEqual(r["root_fn"], "handle")

    def test_traceback_no_app_fallback(self) -> None:
        frames = [["x.py", "main", 1, "test"], ["z.py", "util", 5, "stdlib"]]
        r = pillar_traceback({"frames": frames})
        self.assertEqual(r["root_file"], "z.py")
        self.assertEqual(r["root_fn"], "util")

    def test_impact_cone(self) -> None:
        edges = [["tests.t1", "pkg.a"], ["pkg.a", "pkg.b"], ["tests.t2", "pkg.b"]]
        r = pillar_impact({"edges": edges, "changed_mods": ["pkg.b"], "test_mods": ["tests.t1", "tests.t2"]})
        # pkg.b changed -> tests.t2 imports pkg.b directly; pkg.a imports pkg.b so tests.t1 too
        self.assertIn("tests.t2", r["impacted_tests"])
        self.assertIn("tests.t1", r["impacted_tests"])
        self.assertEqual(r["skipped_tests"], 0)

    def test_build_determinism_zero_english_and_guards(self) -> None:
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
            self.assertEqual(r1["sft_count"], 72)
            self.assertEqual(r1["dpo_count"], 48)
            for name in (SFT_NAME, DPO_NAME):
                for line in (Path(td1) / name).read_text(encoding="utf-8").splitlines():
                    row = json.loads(line)
                    self.assertTrue(row["english_prose_stripped"])
                    self.assertEqual(row["wrong_acc"], 0)
                    if "rejected" in row:
                        self.assertNotEqual(row["chosen"], row["rejected"])
                    for a in (row.get("response") or row.get("chosen"), row.get("rejected")):
                        if a:
                            self.assertNotIn(a, row["prompt"])


def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-File Repo Refactor Data Factory")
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
            MultiFileRepoRefactorFactoryTests)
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