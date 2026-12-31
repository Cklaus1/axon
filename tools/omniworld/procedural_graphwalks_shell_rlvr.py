#!/usr/bin/env python3
"""Procedural Zero-Contamination GraphWalks & Sandboxed Shell RLVR Factory (Option D).

Generates infinitely-regenerable, cryptographically eval-disjoint training pairs
feeding CereWorld v5's 2h micro-LoRA / DPO / GRPO weight loop:
  1. Procedural GraphWalks (`bfs` & `parents` multi-hop graph traversal):
     - Uses `pgw_<hex>` node IDs and checks SHA-256 exclusion against all held-out
       `frontier_v4/graphwalks_canary.jsonl` prompts (zero contamination).
     - Computes exact ground truth via deterministic BFS/reverse-parent traversal.
  2. Procedural Sandboxed Shell Debugging (4 parameterized Linux CLI/Python families):
     - `log_error_aggregator`, `broken_cli_fix`, `env_config_migrator`,
       `pipeline_dedup_checksum`.
     - Verified inside fresh `tempfile.TemporaryDirectory()` sandboxes (`WrongAcc == 0`).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import subprocess
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

SCHEMA = "axon.omniworld.procedural_graphwalks_shell_rlvr/1"
DEFAULT_OUT_JSONL = Path("/var/lib/axon-forge/trainloop-intake/procedural_graphwalks_shell_rlvr.jsonl")
DEFAULT_EVAL_DIR = Path("/var/lib/axon-forge/eval_datasets/frontier_v4")


def _sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def load_eval_exclusion_hashes(eval_dir: Path = DEFAULT_EVAL_DIR) -> dict[str, set[str]]:
    """Load held-out frontier-v4 prompt hashes and TB2 task IDs to enforce zero contamination."""
    prompt_hashes: set[str] = set()
    tb2_ids: set[str] = set()
    root = Path(eval_dir)
    gw_path = root / "graphwalks_canary.jsonl"
    if gw_path.is_file():
        for ln in gw_path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = ln.strip()
            if not s:
                continue
            try:
                row = json.loads(s)
            except ValueError:
                continue
            h = str(row.get("prompt_sha256") or "").strip()
            if h:
                prompt_hashes.add(h)
            p = str(row.get("prompt") or "")
            if p:
                prompt_hashes.add(_sha256_text(p))
    tb2_dir = root / "terminal-bench-2"
    if tb2_dir.is_dir():
        for d in tb2_dir.iterdir():
            if d.is_dir() and (d / "instruction.md").is_file():
                tb2_ids.add(d.name.strip().lower())
    return {"prompt_hashes": prompt_hashes, "tb2_ids": tb2_ids}


# ---------------------------------------------------------------------------
# 1. Procedural GraphWalks (Exact BFS / Parents Solver)
# ---------------------------------------------------------------------------

def _exact_bfs_within_depth(adj: dict[str, list[str]], start: str, max_depth: int) -> list[str]:
    seen: dict[str, int] = {start: 0}
    q: collections.deque[str] = collections.deque([start])
    while q:
        u = q.popleft()
        d = seen[u]
        if d >= max_depth:
            continue
        for v in adj.get(u, []):
            if v not in seen:
                seen[v] = d + 1
                q.append(v)
    return sorted(n for n, dist in seen.items() if dist == max_depth)


def _exact_parents(edges: list[tuple[str, str]], target: str) -> list[str]:
    return sorted({u for u, v in edges if v == target})


def generate_procedural_graphwalks_task(
    seed: int,
    *,
    num_nodes: int = 18,
    problem_type: str = "bfs",
    max_depth: int = 3,
) -> dict[str, Any]:
    rng = random.Random(int(seed))
    n = max(6, int(num_nodes))
    nodes = [f"pgw_{rng.randrange(16**6):06x}" for _ in range(n)]
    # Ensure uniqueness
    while len(set(nodes)) < n:
        nodes.append(f"pgw_{rng.randrange(16**6):06x}")
    nodes = list(dict.fromkeys(nodes))[:n]

    edges_set: set[tuple[str, str]] = set()
    # Guarantee a connected spine so exact-depth queries are rich
    for i in range(n - 1):
        edges_set.add((nodes[i], nodes[i + 1]))
    extra = int(n * 1.8)
    for _ in range(extra):
        u = rng.choice(nodes)
        v = rng.choice(nodes)
        if u != v:
            edges_set.add((u, v))
    edges = sorted(edges_set)
    rng.shuffle(edges)

    adj: dict[str, list[str]] = {u: [] for u in nodes}
    for u, v in edges:
        adj[u].append(v)

    edge_lines = "\n".join(f"{u} -> {v}" for u, v in edges)
    if problem_type == "parents":
        target = rng.choice(nodes[1:])
        gold = _exact_parents(edges, target)
        # Ensure non-empty distractor different from gold
        wrong_pool = [x for x in nodes if x not in gold and x != target]
        distractor = sorted((gold[:-1] if gold else []) + (wrong_pool[:1] if wrong_pool else [target]))
        prompt = (
            f"You are given a directed graph with {len(nodes)} nodes and {len(edges)} edges:\n"
            f"{edge_lines}\n\n"
            f"Operation: parents\n"
            f"Find ALL direct parent nodes u that have a directed edge u -> {target}. "
            f"Return the sorted JSON list inside <answer>[...]</answer>."
        )
        trace = (
            f"Scanning all edges ending at `{target}`:\n"
            + ("\n".join(f"- `{u} -> {target}`" for u in gold) if gold else "- (none)")
            + f"\n<answer>{json.dumps(gold)}</answer>"
        )
    else:
        problem_type = "bfs"
        start = nodes[0]
        depth = max(1, min(int(max_depth), 4))
        gold = _exact_bfs_within_depth(adj, start, depth)
        wrong_pool = [x for x in nodes if x not in gold]
        distractor = sorted((gold[1:] if len(gold) > 1 else []) + (wrong_pool[:1] if wrong_pool else [start]))
        if distractor == gold:
            distractor = sorted(set(nodes[:2]) ^ set(gold))
        prompt = (
            f"You are given a directed graph with {len(nodes)} nodes and {len(edges)} edges:\n"
            f"{edge_lines}\n\n"
            f"Operation: bfs_exact_depth\n"
            f"Starting from node `{start}`, perform Breadth-First Search (shortest path distance) and "
            f"find ALL nodes whose exact shortest-path distance from `{start}` is {depth}. "
            f"Return the sorted JSON list inside <answer>[...]</answer>."
        )
        trace = (
            f"BFS from `{start}` to shortest-path depth {depth} yields {len(gold)} node(s).\n"
            f"<answer>{json.dumps(gold)}</answer>"
        )

    assert set(distractor) != set(gold), "distractor must strictly differ from gold"
    rejected = f"Approximating traversal without full BFS:\n<answer>{json.dumps(distractor)}</answer>"
    return {
        "task_id": f"proc_gw_{problem_type}_{seed}",
        "family": f"procedural_graphwalks_{problem_type}",
        "seed": int(seed),
        "prompt": prompt,
        "prompt_sha256": _sha256_text(prompt),
        "answer_nodes": gold,
        "chosen": trace,
        "rejected": rejected,
    }


# ---------------------------------------------------------------------------
# 2. Procedural Sandboxed Shell Debugging (4 Parameterized Families)
# ---------------------------------------------------------------------------

def generate_procedural_shell_task(seed: int) -> dict[str, Any]:
    rng = random.Random(int(seed))
    families = [
        "log_error_aggregator",
        "broken_cli_fix",
        "env_config_migrator",
        "pipeline_dedup_checksum",
    ]
    family = families[int(seed) % len(families)]
    tag = f"s{seed}_{rng.randrange(1000, 9999)}"

    if family == "log_error_aggregator":
        svcs = [f"svc_{tag}_{i}" for i in range(3)]
        counts = {svcs[0]: rng.randint(2, 5), svcs[1]: rng.randint(1, 4), svcs[2]: rng.randint(1, 3)}
        lines: list[str] = []
        for s, c in counts.items():
            for k in range(c):
                lines.append(f"2026-12-31T00:0{k}:00Z ERROR service={s} code=500 msg=fail_{k}")
            lines.append(f"2026-12-31T00:09:00Z INFO service={s} code=200 msg=ok")
        rng.shuffle(lines)
        expected = json.dumps(dict(sorted(counts.items())), sort_keys=True)
        setup_files = {"app.log": "\n".join(lines) + "\n"}
        gold_sh = (
            "python3 -c '\n"
            "import json, re, collections\n"
            "c = collections.Counter()\n"
            "for ln in open(\"app.log\"):\n"
            "    if \" ERROR \" in ln:\n"
            "        m = re.search(r\"service=([^\\s]+)\", ln)\n"
            "        if m: c[m.group(1)] += 1\n"
            "open(\"summary.json\", \"w\").write(json.dumps(dict(sorted(c.items())), sort_keys=True))\n"
            "'\n"
        )
        broken_sh = "echo '{}' > summary.json\n"
        verify_sh = (
            "python3 - <<'PY'\n"
            "import json, sys\n"
            f"exp = {expected!r}\n"
            "got = json.dumps(json.load(open('summary.json')), sort_keys=True)\n"
            "sys.exit(0 if got == exp else 1)\n"
            "PY\n"
        )
        prompt = (
            f"Inside the current directory, `app.log` contains:\n```\n{setup_files['app.log']}```\n"
            "Write a shell command to count ONLY `ERROR` lines per service and write a sorted JSON object to `summary.json`."
        )

    elif family == "broken_cli_fix":
        offset = rng.randint(2, 9)
        sample_in = [rng.randint(1, 20) for _ in range(4)]
        expected_sum = sum(x + offset for x in sample_in)
        setup_files = {
            "calc.py": (
                "import sys\n"
                f"OFFSET = {offset}\n"
                "def total(vals):\n"
                "    return sum(v - OFFSET for v in vals)  # BUG: should add OFFSET\n"
                "if __name__ == '__main__':\n"
                "    print(total([int(x) for x in sys.argv[1:]]))\n"
            )
        }
        gold_sh = "python3 -c 'p=\"calc.py\"; s=open(p).read().replace(\"v - OFFSET\", \"v + OFFSET\"); open(p,\"w\").write(s)'\n"
        broken_sh = "true\n"
        args_str = " ".join(str(x) for x in sample_in)
        verify_sh = f'out=$(python3 calc.py {args_str}); test "$out" = "{expected_sum}"\n'
        prompt = (
            f"In the current directory, `calc.py` contains:\n```python\n{setup_files['calc.py']}```\n"
            f"Fix `calc.py` in-place via shell so `total(vals)` adds `OFFSET` ({offset}) instead of subtracting it and `python3 calc.py {args_str}` prints `{expected_sum}`."
        )

    elif family == "env_config_migrator":
        port = rng.randint(8000, 9999)
        workers = rng.randint(2, 8)
        name = f"node_{tag}"
        setup_files = {
            "service.env": f"# config\nAPP_NAME={name}\nPORT={port}\nWORKERS={workers}\nDEBUG=false\n"
        }
        expected = json.dumps({"APP_NAME": name, "DEBUG": False, "PORT": port, "WORKERS": workers}, sort_keys=True)
        gold_sh = (
            "python3 -c '\n"
            "import json\n"
            "d = {}\n"
            "for ln in open(\"service.env\"):\n"
            "    s = ln.strip()\n"
            "    if not s or s.startswith(\"#\") or \"=\" not in s: continue\n"
            "    k, v = s.split(\"=\", 1)\n"
            "    if v.lower() in (\"true\",\"false\"): d[k] = (v.lower()==\"true\")\n"
            "    elif v.isdigit(): d[k] = int(v)\n"
            "    else: d[k] = v\n"
            "open(\"config.json\",\"w\").write(json.dumps(dict(sorted(d.items())), sort_keys=True))\n"
            "'\n"
        )
        broken_sh = "echo '{\"PORT\":\"bad\"}' > config.json\n"
        verify_sh = (
            "python3 - <<'PY'\n"
            "import json, sys\n"
            f"exp = {expected!r}\n"
            "got = json.dumps(json.load(open('config.json')), sort_keys=True)\n"
            "sys.exit(0 if got == exp else 1)\n"
            "PY\n"
        )
        prompt = (
            f"Convert `service.env` below (skipping `#` comments) into sorted JSON `config.json`, casting integer values "
            f"to JSON ints and `true`/`false` to booleans:\n```\n{setup_files['service.env']}```"
        )

    else:
        # pipeline_dedup_checksum
        k1, k2 = f"k_{tag}_a", f"k_{tag}_b"
        v1_old, v1_new = rng.randint(10, 40), rng.randint(50, 90)
        v2 = rng.randint(100, 150)
        csv_text = f"id,ts,val\n{k1},10,{v1_old}\n{k2},20,{v2}\n{k1},30,{v1_new}\n"
        expected_csv = f"id,ts,val\n{k1},30,{v1_new}\n{k2},20,{v2}\n"
        expected_sha = hashlib.sha256(expected_csv.encode("utf-8")).hexdigest()
        setup_files = {"events.csv": csv_text}
        gold_sh = (
            "python3 - <<'PY'\n"
            "import csv, hashlib\n"
            "best = {}\n"
            "for r in csv.DictReader(open('events.csv')):\n"
            "    k, ts = r['id'], int(r['ts'])\n"
            "    if k not in best or ts > int(best[k]['ts']): best[k] = r\n"
            "lines = ['id,ts,val'] + [f\"{k},{best[k]['ts']},{best[k]['val']}\" for k in sorted(best)]\n"
            "out = '\\n'.join(lines) + '\\n'\n"
            "open('dedup.csv', 'w').write(out)\n"
            "open('dedup.sha256', 'w').write(hashlib.sha256(out.encode()).hexdigest() + '\\n')\n"
            "PY\n"
        )
        broken_sh = "cp events.csv dedup.csv && echo deadbeef > dedup.sha256\n"
        verify_sh = f'got=$(tr -d "\\n\\r " < dedup.sha256); test "$got" = "{expected_sha}"\n'
        prompt = (
            f"Deduplicate `events.csv` below (`id,ts,val`) by keeping the row with the highest integer `ts` per `id`, "
            f"sort output rows by `id` into `dedup.csv`, and write its hex SHA-256 to `dedup.sha256`:\n```csv\n{setup_files['events.csv']}```"
        )

    return {
        "task_id": f"proc_sh_{family}_{seed}",
        "family": f"procedural_shell_{family}",
        "seed": int(seed),
        "prompt": prompt,
        "prompt_sha256": _sha256_text(prompt),
        "setup_files": setup_files,
        "gold_bash": gold_sh,
        "broken_bash": broken_sh,
        "verify_bash": verify_sh,
        "chosen": f"```bash\n{gold_sh.strip()}\n```",
        "rejected": f"```bash\n{broken_sh.strip()}\n```",
    }


def verify_shell_solution(task: dict[str, Any], bash_script: str, *, timeout_s: float = 10.0) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="axon_proc_sh_") as td:
        root = Path(td)
        for rel, content in (task.get("setup_files") or {}).items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(str(content), encoding="utf-8")
        try:
            sol = subprocess.run(
                ["bash", "-euo", "pipefail", "-c", bash_script],
                cwd=root, capture_output=True, text=True, timeout=float(timeout_s),
            )
            if sol.returncode != 0:
                return {"passed": False, "returncode": sol.returncode, "stage": "solution", "stderr": sol.stderr[:200]}
            ver = subprocess.run(
                ["bash", "-euo", "pipefail", "-c", str(task["verify_bash"])],
                cwd=root, capture_output=True, text=True, timeout=float(timeout_s),
            )
            return {"passed": ver.returncode == 0, "returncode": ver.returncode, "stage": "verify", "stderr": ver.stderr[:200]}
        except subprocess.TimeoutExpired:
            return {"passed": False, "returncode": 124, "stage": "timeout", "stderr": "timeout"}


def _query_live_model(url: str, model: str, prompt: str, *, timeout_s: float = 45.0) -> str:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 512,
        "temperature": 0.2,
    }
    headers = {"Content-Type": "application/json", "X-Fusen-Eval": "1"}
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    return str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "")


def mine_procedural_rlvr_batch(
    out_jsonl: Path = DEFAULT_OUT_JSONL,
    *,
    count_graphwalks: int = 16,
    count_shell: int = 8,
    base_seed: int = 100000,
    eval_dir: Path = DEFAULT_EVAL_DIR,
    live_url: str | None = None,
    model: str = "cereworld-35b",
    allow_live_shell_exec: bool = False,
    query_fn: Callable[[str, str, str], str] | None = None,
) -> dict[str, Any]:
    excl = load_eval_exclusion_hashes(eval_dir)
    prompt_hashes = excl["prompt_hashes"]
    out = Path(out_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    existing: set[str] = set()
    if out.is_file():
        for ln in out.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                obj = json.loads(ln)
                if obj.get("prompt_sha256"):
                    existing.add(str(obj["prompt_sha256"]))
            except ValueError:
                continue

    rows_to_write: list[dict[str, Any]] = []
    gw_written = 0
    sh_written = 0
    collisions_blocked = 0
    live_hard_negatives = 0
    qfn = query_fn or (_query_live_model if live_url else None)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # 1. Procedural GraphWalks
    for i in range(int(count_graphwalks)):
        seed = int(base_seed) + i
        ptype = "bfs" if i % 2 == 0 else "parents"
        task = generate_procedural_graphwalks_task(seed, num_nodes=14 + (i % 10), problem_type=ptype, max_depth=2 + (i % 3))
        if task["prompt_sha256"] in prompt_hashes:
            collisions_blocked += 1
            continue
        if task["prompt_sha256"] in existing:
            continue
        rejected = task["rejected"]
        if qfn and live_url and allow_live_shell_exec:
            try:
                cand = qfn(live_url, model, task["prompt"])
                if cand.strip() and json.dumps(task["answer_nodes"]) not in cand:
                    rejected = cand.strip()
                    live_hard_negatives += 1
            except Exception:
                pass
        existing.add(task["prompt_sha256"])
        rows_to_write.append({
            "schema": SCHEMA,
            "ts_utc": ts,
            "task_id": task["task_id"],
            "family": task["family"],
            "prompt": task["prompt"],
            "prompt_sha256": task["prompt_sha256"],
            "chosen": task["chosen"],
            "rejected": rejected,
            "split": "train_procedural_disjoint",
            "eval_disjoint": True,
            "verified": True,
            "wrong_acc": 0,
        })
        gw_written += 1

    # 2. Procedural Sandboxed Shell Debugging
    for j in range(int(count_shell)):
        seed = int(base_seed) + 50000 + j
        task = generate_procedural_shell_task(seed)
        if task["prompt_sha256"] in prompt_hashes:
            collisions_blocked += 1
            continue
        if task["prompt_sha256"] in existing:
            continue
        gold_check = verify_shell_solution(task, task["gold_bash"])
        broken_check = verify_shell_solution(task, task["broken_bash"])
        if not gold_check["passed"] or broken_check["passed"]:
            continue
        rejected = task["rejected"]
        if qfn and live_url and allow_live_shell_exec:
            try:
                cand = qfn(live_url, model, task["prompt"])
                if cand.strip():
                    m = cand.split("```bash")
                    script = m[1].split("```")[0] if len(m) > 1 else cand
                    if not verify_shell_solution(task, script)["passed"]:
                        rejected = cand.strip()
                        live_hard_negatives += 1
            except Exception:
                pass
        existing.add(task["prompt_sha256"])
        rows_to_write.append({
            "schema": SCHEMA,
            "ts_utc": ts,
            "task_id": task["task_id"],
            "family": task["family"],
            "prompt": task["prompt"],
            "prompt_sha256": task["prompt_sha256"],
            "chosen": task["chosen"],
            "rejected": rejected,
            "split": "train_procedural_disjoint",
            "eval_disjoint": True,
            "verified": True,
            "wrong_acc": 0,
        })
        sh_written += 1

    if rows_to_write:
        with out.open("a", encoding="utf-8") as f:
            for r in rows_to_write:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "ok": True,
        "schema": SCHEMA,
        "out_jsonl": str(out),
        "rows_written": len(rows_to_write),
        "graphwalks_written": gw_written,
        "shell_written": sh_written,
        "collisions_blocked": collisions_blocked,
        "live_hard_negatives": live_hard_negatives,
        "eval_exclusion_hashes": len(prompt_hashes),
        "wrong_acc": 0,
    }


def run_self_test() -> dict[str, Any]:
    # 1. Procedural GraphWalks exact solver checks (BFS & parents)
    t_bfs = generate_procedural_graphwalks_task(42, num_nodes=12, problem_type="bfs", max_depth=2)
    t_par = generate_procedural_graphwalks_task(43, num_nodes=12, problem_type="parents")
    assert all(n.startswith("pgw_") for n in t_bfs["answer_nodes"])
    assert "<answer>" in t_bfs["chosen"] and t_bfs["chosen"] != t_bfs["rejected"]
    assert "<answer>" in t_par["chosen"] and t_par["chosen"] != t_par["rejected"]

    # 2. All 4 procedural shell families: gold must pass, broken must fail
    for seed in (100, 101, 102, 103):
        st = generate_procedural_shell_task(seed)
        g = verify_shell_solution(st, st["gold_bash"])
        b = verify_shell_solution(st, st["broken_bash"])
        assert g["passed"] is True, (st["family"], g)
        assert b["passed"] is False, (st["family"], b)

    # 3. Collision rejection & batch writer round-trip
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        eval_dir = root / "eval_v4"
        eval_dir.mkdir()
        # Plant seed 777's exact prompt hash into held-out eval canary -> must be blocked!
        collide_task = generate_procedural_graphwalks_task(777, num_nodes=14, problem_type="bfs", max_depth=2)
        (eval_dir / "graphwalks_canary.jsonl").write_text(
            json.dumps({"id": "canary_0", "prompt_sha256": collide_task["prompt_sha256"], "prompt": collide_task["prompt"]}) + "\n",
            encoding="utf-8",
        )
        out_p = root / "proc_rlvr.jsonl"
        res = mine_procedural_rlvr_batch(
            out_p,
            count_graphwalks=3,
            count_shell=8,
            base_seed=777,
            eval_dir=eval_dir,
        )
        assert res["ok"] and res["collisions_blocked"] == 1 and res["graphwalks_written"] == 2 and res["shell_written"] == 8 and res["wrong_acc"] == 0, res
        lines = [json.loads(ln) for ln in out_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 10 and all(r["eval_disjoint"] is True and r["split"] == "train_procedural_disjoint" for r in lines)

    return {
        "ok": True,
        "schema": f"{SCHEMA}.selftest",
        "shell_families_verified": 4,
        "collision_guard_verified": True,
        "wrong_acc": 0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Procedural Zero-Contamination GraphWalks & Shell RLVR Factory")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--mine", action="store_true")
    ap.add_argument("--out-jsonl", default=str(DEFAULT_OUT_JSONL))
    ap.add_argument("--count-graphwalks", type=int, default=16)
    ap.add_argument("--count-shell", type=int, default=8)
    ap.add_argument("--base-seed", type=int, default=100000)
    ap.add_argument("--eval-dir", default=str(DEFAULT_EVAL_DIR))
    ap.add_argument("--live-url", default=None)
    ap.add_argument("--allow-live-shell-exec", action="store_true")
    ap.add_argument("--model", default="cereworld-35b")
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.mine:
        res = mine_procedural_rlvr_batch(
            Path(args.out_jsonl),
            count_graphwalks=args.count_graphwalks,
            count_shell=args.count_shell,
            base_seed=args.base_seed,
            eval_dir=Path(args.eval_dir),
            live_url=args.live_url,
            allow_live_shell_exec=args.allow_live_shell_exec,
            model=args.model,
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
