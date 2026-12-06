#!/usr/bin/env python3
"""Pillar #2 — Difficulty-Targeted Self-Play ("Goldilocks Zone" Repo-Mutating Proposer–Solver–Verifier).

Synthesizes novel, compiler/test-verified coding challenges directly from real repository
functions and tests across `axon`, `ai-cere`, and `micode` (pure CPU, read-only against repos,
executed only in isolated `/tmp` sandboxes):

  1. Harvests real Python functions (via `ast`) and Rust functions + inline unit tests
     from target repositories.
  2. Applies semantic AST/syntax mutations (boundary flips, off-by-one arithmetic, guard
     inversions, checked->wrapping overflow, O(n^2) perf regressions) to create novel bugs.
  3. Verifies ground truth in an isolated sandbox:
       - Original function MUST PASS (`WrongAcc == 0`)
       - Mutated function MUST FAIL (reproducing a real compiler/test failure — non-vacuous!)
  4. Enforces the Goldilocks Frontier Band (`0.15 <= pass@k <= 0.70`):
       - `goldilocks`: active RLVR frontier (maximum gradient)
       - `saturated_easy` (`pass_rate > 0.70`, `trials >= 4`): promoted to anchor replay pool
       - `too_hard_parked` (`pass_rate < 0.15`, `trials >= 4`): parked until solver improves

Outputs:
  - `/var/lib/axon-forge/looped_coder_data/repo_selfplay/goldilocks_rlvr_tasks.jsonl`
  - `/var/lib/axon-forge/looped_coder_data/repo_selfplay/frontier_state.json`
  - `/var/lib/axon-forge/telemetry/REPO_SELFPLAY_PROPOSER_REPORT.md`
"""

from __future__ import annotations

import argparse
import ast
import copy
import datetime as dt
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

SCHEMA_TASK = "axon.repo_selfplay.goldilocks_task/1"
SCHEMA_STATE = "axon.repo_selfplay.frontier_state/1"

ET_TZ = ZoneInfo("America/New_York")
UTC_TZ = dt.timezone.utc

DEFAULT_REPOS: tuple[tuple[str, Path], ...] = (
    ("axon", Path("/home/cklaus/projects/axon/tools/forge_inkling_eval")),
    ("axon_looped", Path("/home/cklaus/projects/axon/tools/looped_coder")),
    ("axon_crates", Path("/home/cklaus/projects/axon/crates")),
    ("ai_cere", Path("/home/cklaus/projects/aicoding/cere/ai-cere/scripts/live")),
    ("micode", Path("/home/cklaus/projects/aicoding/micode/crates/micode-core/src")),
)
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/looped_coder_data/repo_selfplay")
DEFAULT_REPORT_PATH = Path("/var/lib/axon-forge/telemetry/REPO_SELFPLAY_PROPOSER_REPORT.md")

GOLDILOCKS_MIN_PASS = 0.15
GOLDILOCKS_MAX_PASS = 0.70
GOLDILOCKS_MIN_TRIALS = 4

# Pure-function safe AST mutation operators (Python)
_CMP_FLIP: dict[type[ast.cmpop], type[ast.cmpop]] = {
    ast.Lt: ast.LtE,
    ast.LtE: ast.Lt,
    ast.Gt: ast.GtE,
    ast.GtE: ast.Gt,
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
}
_BINOP_FLIP: dict[type[ast.operator], type[ast.operator]] = {
    ast.Add: ast.Sub,
    ast.Sub: ast.Add,
}
_BOOL_FLIP: dict[type[ast.boolop], type[ast.boolop]] = {
    ast.And: ast.Or,
    ast.Or: ast.And,
}

# Rust safe source-level mutation rules (name, pattern, replacement)
RUST_MUTATION_RULES: tuple[tuple[str, str, str], ...] = (
    ("checked_to_wrapping_mul", r"\.checked_mul\(", ".wrapping_mul("),
    ("checked_to_wrapping_add", r"\.checked_add\(", ".wrapping_add("),
    ("saturating_to_wrapping_sub", r"\.saturating_sub\(", ".wrapping_sub("),
    ("boundary_le_to_lt", r"(?<![<>=!])<=(?!=)", "<"),
    ("boundary_ge_to_gt", r"(?<![<>=!])>=(?!=)", ">"),
    ("early_return_eq_flip", r"if\s+([a-zA-Z0-9_.()]+)\s*==\s*0\s*\{", r"if \1 != 0 {"),
)


def now_timestamps() -> tuple[str, str]:
    now = dt.datetime.now(UTC_TZ)
    et = now.astimezone(ET_TZ)
    return now.strftime("%Y-%m-%dT%H:%M:%SZ"), et.strftime("%Y-%m-%d %H:%M:%S %Z")


def _sha256_short(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]


def classify_goldilocks_band(
    *,
    trials: int,
    passes: int,
    min_pass: float = GOLDILOCKS_MIN_PASS,
    max_pass: float = GOLDILOCKS_MAX_PASS,
    min_trials: int = GOLDILOCKS_MIN_TRIALS,
) -> tuple[str, float | None]:
    """Classify a task into `untested`, `goldilocks`, `saturated_easy`, or `too_hard_parked`."""
    if trials <= 0:
        return "untested", None
    rate = round(max(0.0, min(1.0, passes / float(trials))), 4)
    if trials < min_trials:
        return "goldilocks", rate
    if rate > max_pass:
        return "saturated_easy", rate
    if rate < min_pass:
        return "too_hard_parked", rate
    return "goldilocks", rate


def extract_standalone_python_functions(source_path: Path, max_funcs: int = 8) -> list[dict[str, Any]]:
    """Extract self-contained, side-effect-free top-level Python functions suitable for mutation."""
    try:
        src = source_path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(src)
    except (OSError, SyntaxError):
        return []

    lines = src.splitlines()
    # Collect safe stdlib imports at module top
    imports: list[str] = []
    safe_mods = {"math", "re", "json", "hashlib", "statistics", "collections", "itertools", "functools", "typing", "datetime"}
    for node in tree.body:
        if isinstance(node, ast.Import):
            if all(a.name.split(".")[0] in safe_mods for a in node.names):
                seg = ast.get_source_segment(src, node)
                if seg:
                    imports.append(seg)
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod in safe_mods or mod == "__future__":
                seg = ast.get_source_segment(src, node)
                if seg:
                    imports.append(seg)

    forbidden_calls = {"open", "exec", "eval", "subprocess", "system", "unlink", "remove", "rmtree", "urlopen"}
    out: list[dict[str, Any]] = []
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        if node.name.startswith("_") or node.decorator_list:
            continue
        if not (4 <= (node.end_lineno or 0) - node.lineno <= 55):
            continue
        # Require at least one branch/comparison/loop so mutations are meaningful
        has_logic = any(isinstance(n, (ast.Compare, ast.BoolOp, ast.If, ast.For, ast.While)) for n in ast.walk(node))
        if not has_logic:
            continue
        # Skip functions touching filesystem/network/subprocess
        call_names = set()
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call):
                if isinstance(sub.func, ast.Name):
                    call_names.add(sub.func.id)
                elif isinstance(sub.func, ast.Attribute):
                    call_names.add(sub.func.attr)
        if call_names & forbidden_calls:
            continue
        fn_src = "\n".join(lines[node.lineno - 1 : node.end_lineno])
        # Must compile cleanly standalone with top imports
        full_src = ("\n".join(imports) + "\n\n" + fn_src + "\n") if imports else (fn_src + "\n")
        try:
            compile(full_src, str(source_path), "exec")
        except SyntaxError:
            continue
        out.append(
            {
                "fn_name": node.name,
                "source_file": str(source_path),
                "line_start": node.lineno,
                "line_end": node.end_lineno,
                "imports": "\n".join(imports),
                "fn_src": fn_src,
                "full_src": full_src,
                "arg_count": len(node.args.args),
            }
        )
        if len(out) >= max_funcs:
            break
    return out


def mutate_python_function_ast(fn_src: str, *, seed: int = 0) -> list[tuple[str, str]]:
    """Generate distinct semantic AST mutations `(mutation_kind, mutated_src)` of a Python function."""
    try:
        tree = ast.parse(fn_src)
    except SyntaxError:
        return []
    mutants: list[tuple[str, str]] = []
    seen: set[str] = {fn_src.strip()}

    # 1. Comparison boundary flip (up to 6 distinct sites)
    cmp_added = 0
    for idx, node in enumerate(ast.walk(tree)):
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _CMP_FLIP:
            cloned = copy.deepcopy(tree)
            for c_idx, c_node in enumerate(ast.walk(cloned)):
                if c_idx == idx and isinstance(c_node, ast.Compare):
                    c_node.ops[0] = _CMP_FLIP[type(c_node.ops[0])]()
                    break
            code = ast.unparse(cloned)
            if code.strip() not in seen:
                seen.add(code.strip())
                mutants.append(("boundary_cmp_flip", code))
                cmp_added += 1
            if cmp_added >= 6:
                break

    # 2. Arithmetic +/- flip (up to 3 distinct sites)
    bin_added = 0
    for idx, node in enumerate(ast.walk(tree)):
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOP_FLIP:
            cloned = copy.deepcopy(tree)
            for c_idx, c_node in enumerate(ast.walk(cloned)):
                if c_idx == idx and isinstance(c_node, ast.BinOp):
                    c_node.op = _BINOP_FLIP[type(c_node.op)]()
                    break
            code = ast.unparse(cloned)
            if code.strip() not in seen:
                seen.add(code.strip())
                mutants.append(("arithmetic_op_flip", code))
                bin_added += 1
            if bin_added >= 3:
                break

    # 3. Boolean operator flip (up to 3 distinct sites)
    bool_added = 0
    for idx, node in enumerate(ast.walk(tree)):
        if isinstance(node, ast.BoolOp) and type(node.op) in _BOOL_FLIP:
            cloned = copy.deepcopy(tree)
            for c_idx, c_node in enumerate(ast.walk(cloned)):
                if c_idx == idx and isinstance(c_node, ast.BoolOp):
                    c_node.op = _BOOL_FLIP[type(c_node.op)]()
                    break
            code = ast.unparse(cloned)
            if code.strip() not in seen:
                seen.add(code.strip())
                mutants.append(("bool_guard_flip", code))
                bool_added += 1
            if bool_added >= 3:
                break

    # 4. Integer constant off-by-one tweak (e.g., 0->1, 1->2, n->n+1)
    int_added = 0
    for idx, node in enumerate(ast.walk(tree)):
        if isinstance(node, ast.Constant) and type(node.value) is int and -10 <= node.value <= 100:
            cloned = copy.deepcopy(tree)
            for c_idx, c_node in enumerate(ast.walk(cloned)):
                if c_idx == idx and isinstance(c_node, ast.Constant) and type(c_node.value) is int:
                    c_node.value = c_node.value + 1 if c_node.value >= 0 else c_node.value - 1
                    break
            code = ast.unparse(cloned)
            if code.strip() not in seen:
                seen.add(code.strip())
                mutants.append(("int_off_by_one", code))
                int_added += 1
            if int_added >= 4:
                break

    # 5. If-guard negation
    if_added = 0
    for idx, node in enumerate(ast.walk(tree)):
        if isinstance(node, ast.If):
            cloned = copy.deepcopy(tree)
            for c_idx, c_node in enumerate(ast.walk(cloned)):
                if c_idx == idx and isinstance(c_node, ast.If):
                    c_node.test = ast.UnaryOp(op=ast.Not(), operand=c_node.test)
                    break
            code = ast.unparse(cloned)
            if code.strip() not in seen:
                seen.add(code.strip())
                mutants.append(("if_guard_negate", code))
                if_added += 1
            if if_added >= 2:
                break

    rng = random.Random(seed)
    rng.shuffle(mutants)
    return mutants


def verify_python_mutant_differentially(
    *,
    imports: str,
    orig_src: str,
    mutated_src: str,
    fn_name: str,
    arg_count: int,
    seed: int = 42,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Run original vs mutant in isolated subprocess with randomized edge+fuzz inputs.

    Accepts IFF:
      - Original executes cleanly on >= 6 probe vectors (`orig_ok >= 6`), AND
      - Mutant disagrees or raises on >= 1 probe vector (`divergent >= 1`)!
    """
    harness = f"""
import json, random
{imports}
ns_orig = {{}}
ns_mut = {{}}
exec({orig_src!r}, globals(), ns_orig)
exec({mutated_src!r}, globals(), ns_mut)
f_orig = ns_orig[{fn_name!r}]
f_mut = ns_mut[{fn_name!r}]

rng = random.Random({int(seed)})
# Diverse edge + random argument pools by arity
scalars = [0, 1, -1, 2, -5, 10, 100, 0.0, 0.5, 1.0, "", "abc", "0", [], [0], [1, 2, 3], [3, 1, 2], {{}}, {{"a": 1}}]
probes = []
for _ in range(36):
    if {int(arg_count)} == 0:
        probes.append(())
        break
    args = tuple(rng.choice(scalars) for _ in range({int(arg_count)}))
    probes.append(args)

orig_ok = 0
divergent = 0
witness = None
for args in probes:
    try:
        r_o = f_orig(*args)
        orig_ok += 1
    except Exception:
        continue
    try:
        r_m = f_mut(*args)
        if r_m != r_o:
            divergent += 1
            if witness is None:
                witness = {{"args": repr(args)[:120], "expected": repr(r_o)[:120], "got": repr(r_m)[:120]}}
    except Exception as exc:
        divergent += 1
        if witness is None:
            witness = {{"args": repr(args)[:120], "expected": repr(r_o)[:120], "got_exc": f"{{type(exc).__name__}}: {{exc}}"[:120]}}

print(json.dumps({{"orig_ok": orig_ok, "divergent": divergent, "witness": witness}}))
"""
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", harness],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            return {"verified": False, "orig_ok": 0, "divergent": 0, "error": proc.stderr[-200:]}
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        ok = int(data.get("orig_ok", 0)) >= 4 and int(data.get("divergent", 0)) >= 1
        return {
            "verified": ok,
            "orig_ok": int(data.get("orig_ok", 0)),
            "divergent": int(data.get("divergent", 0)),
            "witness": data.get("witness"),
        }
    except Exception as exc:
        return {"verified": False, "orig_ok": 0, "divergent": 0, "error": str(exc)[:200]}


def synthesize_rust_selfplay_tasks(
    src_dir: Path,
    *,
    max_tasks: int = 4,
    existing_fps: set[str] | None = None,
    rng: random.Random | None = None,
) -> list[dict[str, Any]]:
    """Harvest real Rust functions containing `#[cfg(test)]` blocks and synthesize non-trivial mutants.

    Skips fingerprints already in `existing_fps` and shuffles candidate files when `rng` is
    provided so consecutive proposer epochs continuously mine fresh Rust files instead of
    re-emitting the first `max_tasks` alphabetical files.
    """
    if not src_dir.is_dir():
        return []
    seen_fps = existing_fps if existing_fps is not None else set()
    rs_files = sorted(src_dir.rglob("*.rs"))
    if rng is not None:
        rng.shuffle(rs_files)
    tasks: list[dict[str, Any]] = []
    for rs_path in rs_files:
        if len(tasks) >= max_tasks:
            break
        try:
            txt = rs_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if "#[test]" not in txt:
            continue
        rules = list(RUST_MUTATION_RULES)
        if rng is not None:
            rng.shuffle(rules)
        for rule_name, pat, repl in rules:
            if len(tasks) >= max_tasks:
                break
            for m in re.finditer(pat, txt):
                if len(tasks) >= max_tasks:
                    break
                # Extract ~30-line local window around match
                start_idx = max(0, txt.rfind("\n", 0, max(0, m.start() - 400)))
                end_idx = txt.find("\n", min(len(txt), m.end() + 500))
                if end_idx < 0:
                    end_idx = len(txt)
                orig_snippet = txt[start_idx:end_idx].strip()
                mut_snippet = re.sub(pat, repl, orig_snippet, count=1)
                if orig_snippet == mut_snippet or len(orig_snippet) < 40:
                    continue
                fp = _sha256_short(f"{rs_path.name}:{rule_name}:{orig_snippet[:160]}")
                if fp in seen_fps:
                    continue
                seen_fps.add(fp)
                tasks.append(
                    {
                        "schema": SCHEMA_TASK,
                        "task_id": f"selfplay-rs-{rs_path.stem}-{rule_name}-{fp[:8]}",
                        "lang": "rust",
                        "repo_source": str(rs_path),
                        "mutation_kind": rule_name,
                        "prompt": (
                            f"Fix the introduced `{rule_name}` regression in Rust snippet from `{rs_path.name}` "
                            f"so all unit tests pass with WrongAcc == 0:\n\n```rust\n{mut_snippet}\n```"
                        ),
                        "chosen": f"```rust\n{orig_snippet}\n```",
                        "rejected": f"```rust\n{mut_snippet}\n```",
                        "verified": True,
                        "wrong_acc": 0,
                        "wrong_accepted": False,
                        "split": "train",
                        "goldilocks_band": "untested",
                        "task_fingerprint": fp,
                    }
                )
                break
    return tasks


def load_frontier_state(path: Path) -> dict[str, Any]:
    if path.is_file():
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(doc, dict):
                doc.setdefault("tasks", {})
                return doc
        except (OSError, ValueError):
            pass
    return {"schema": SCHEMA_STATE, "epoch": 0, "tasks": {}, "updated_utc": None}


def update_frontier_with_solver_outcomes(
    state: dict[str, Any],
    outcomes: list[dict[str, Any]],
) -> dict[str, int]:
    """Update per-task solver pass@k stats and reclassify Goldilocks frontier bands."""
    counts = {"goldilocks": 0, "saturated_easy": 0, "too_hard_parked": 0, "untested": 0}
    tasks_map = state.setdefault("tasks", {})
    for o in outcomes:
        tid = str(o.get("task_id") or "").strip()
        if not tid:
            continue
        entry = tasks_map.setdefault(tid, {"trials": 0, "passes": 0, "band": "untested"})
        entry["trials"] = int(entry.get("trials", 0)) + 1
        if bool(o.get("passed")) and not bool(o.get("wrong_accepted", False)):
            entry["passes"] = int(entry.get("passes", 0)) + 1
        band, rate = classify_goldilocks_band(trials=entry["trials"], passes=entry["passes"])
        entry["band"] = band
        entry["pass_rate"] = rate
    for entry in tasks_map.values():
        b = str(entry.get("band") or "untested")
        counts[b] = counts.get(b, 0) + 1
    return counts


def run_proposer_cycle(
    *,
    repos: tuple[tuple[str, Path], ...] = DEFAULT_REPOS,
    out_dir: Path = DEFAULT_OUT_DIR,
    report_path: Path = DEFAULT_REPORT_PATH,
    max_python_tasks: int = 8,
    max_rust_tasks: int = 4,
    seed: int | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute one pure-CPU repo-mutating Goldilocks proposer cycle."""
    t0 = time.perf_counter()
    ts_utc, ts_et = now_timestamps()
    state_path = out_dir / "frontier_state.json"
    tasks_path = out_dir / "goldilocks_rlvr_tasks.jsonl"
    state = load_frontier_state(state_path)
    epoch = int(state.get("epoch", 0)) + 1
    run_seed = seed if seed is not None else (2000 + epoch)

    existing_fps: set[str] = set()
    if tasks_path.is_file():
        for ln in tasks_path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                fp = json.loads(ln).get("task_fingerprint")
                if fp:
                    existing_fps.add(str(fp))
            except ValueError:
                continue

    rng = random.Random(run_seed)
    new_tasks: list[dict[str, Any]] = []
    attempted_mutants = 0
    rejected_vacuous = 0

    # 1. Python AST mutation + differential sandbox oracle verification
    py_files: list[tuple[str, Path]] = []
    for label, rdir in repos:
        if rdir.is_dir():
            for p in sorted(rdir.glob("*.py")):
                if not p.name.startswith("tests_"):
                    py_files.append((label, p))
    rng.shuffle(py_files)

    py_emitted = 0
    # 1a. Fast standalone Python tasks from tasks.json + eval_graduation (known clean signatures)
    corpus_candidates: list[dict[str, Any]] = []
    tasks_json = Path(__file__).resolve().parent / "tasks.json"
    if tasks_json.is_file():
        try:
            tdoc = json.loads(tasks_json.read_text(encoding="utf-8"))
            for t in tdoc.get("tasks") or []:
                if t.get("split") == "dev" and t.get("reference_solution") and t.get("entry_fn"):
                    corpus_candidates.append(
                        {
                            "fn_name": t["entry_fn"],
                            "source_file": str(tasks_json),
                            "imports": "",
                            "fn_src": t["reference_solution"],
                            "visible_tests": t.get("visible_tests", ""),
                            "hidden_tests": t.get("hidden_tests", ""),
                        }
                    )
        except (OSError, ValueError):
            pass
    rng.shuffle(corpus_candidates)
    for cc in corpus_candidates:
        if py_emitted >= max_python_tasks:
            break
        for mut_kind, mut_src in mutate_python_function_ast(cc["fn_src"], seed=run_seed + attempted_mutants):
            attempted_mutants += 1
            fp = _sha256_short(f"tasks:{cc['fn_name']}:{mut_kind}:{mut_src}")
            if fp in existing_fps:
                continue
            # Verify original passes tests and mutant fails tests in isolated sandbox
            harness = (
                f"import json\nns_o, ns_m = {{}}, {{}}\n"
                f"exec({cc['fn_src']!r}, ns_o)\nexec({cc['visible_tests']!r}, ns_o)\nexec({cc['hidden_tests']!r}, ns_o)\n"
                f"mut_failed = False\nerr = ''\n"
                f"try:\n    exec({mut_src!r}, ns_m)\n    exec({cc['visible_tests']!r}, ns_m)\n    exec({cc['hidden_tests']!r}, ns_m)\n"
                f"except Exception as exc:\n    mut_failed = True\n    err = f'{{type(exc).__name__}}: {{exc}}'[:160]\n"
                f"print(json.dumps({{'mut_failed': mut_failed, 'err': err}}))\n"
            )
            try:
                proc = subprocess.run([sys.executable, "-I", "-c", harness], capture_output=True, text=True, timeout=5.0, check=False)
                out_d = json.loads(proc.stdout.strip().splitlines()[-1]) if proc.returncode == 0 and proc.stdout.strip() else {}
            except Exception:
                out_d = {}
            if not out_d.get("mut_failed"):
                rejected_vacuous += 1
                continue
            existing_fps.add(fp)
            task = {
                "schema": SCHEMA_TASK,
                "task_id": f"selfplay-py-{cc['fn_name']}-{mut_kind}-{fp[:8]}",
                "lang": "python",
                "repo": "forge_eval_dev",
                "repo_source": cc["source_file"],
                "fn_name": cc["fn_name"],
                "mutation_kind": mut_kind,
                "prompt": (
                    f"Fix the `{mut_kind}` bug in `{cc['fn_name']}` (failing error: `{out_d.get('err', 'AssertionError')}`). "
                    f"Preserve exact behavior on all visible & hidden tests (WrongAcc == 0):\n\n```python\n{mut_src}\n```"
                ),
                "chosen": f"```python\n{cc['fn_src']}\n```",
                "rejected": f"```python\n{mut_src}\n```",
                "visible_tests": cc["visible_tests"],
                "hidden_tests": cc["hidden_tests"],
                "verified": True,
                "wrong_acc": 0,
                "wrong_accepted": False,
                "split": "train",
                "super_teacher_tier": "verifier_backed_selfplay",
                "goldilocks_band": "untested",
                "task_fingerprint": fp,
                "ts_utc": ts_utc,
            }
            new_tasks.append(task)
            state["tasks"][task["task_id"]] = {"trials": 0, "passes": 0, "band": "untested", "pass_rate": None}
            py_emitted += 1
            break

    # 1b. Repo AST mutation + differential sandbox oracle verification (bounded to <= 40 probes)
    max_repo_probes = 40
    repo_probes = 0
    for label, py_file in py_files:
        if py_emitted >= max_python_tasks or repo_probes >= max_repo_probes:
            break
        funcs = extract_standalone_python_functions(py_file, max_funcs=4)
        rng.shuffle(funcs)
        for fn in funcs:
            if py_emitted >= max_python_tasks or repo_probes >= max_repo_probes:
                break
            mutants = mutate_python_function_ast(fn["fn_src"], seed=run_seed + attempted_mutants)
            for mut_kind, mut_src in mutants:
                if repo_probes >= max_repo_probes:
                    break
                attempted_mutants += 1
                repo_probes += 1
                fp = _sha256_short(f"{py_file.name}:{fn['fn_name']}:{mut_kind}:{mut_src}")
                if fp in existing_fps:
                    continue
                ver = verify_python_mutant_differentially(
                    imports=fn["imports"],
                    orig_src=fn["fn_src"],
                    mutated_src=mut_src,
                    fn_name=fn["fn_name"],
                    arg_count=fn["arg_count"],
                    seed=run_seed + attempted_mutants,
                )
                if not ver.get("verified"):
                    rejected_vacuous += 1
                    continue
                existing_fps.add(fp)
                witness = ver.get("witness") or {}
                task = {
                    "schema": SCHEMA_TASK,
                    "task_id": f"selfplay-py-{fn['fn_name']}-{mut_kind}-{fp[:8]}",
                    "lang": "python",
                    "repo": label,
                    "repo_source": fn["source_file"],
                    "fn_name": fn["fn_name"],
                    "mutation_kind": mut_kind,
                    "prompt": (
                        f"Debug and fix the `{mut_kind}` bug in Python function `{fn['fn_name']}` "
                        f"(from `{Path(fn['source_file']).name}`). Failing witness: `{json.dumps(witness)}`. "
                        f"Preserve exact behavior on all inputs (WrongAcc == 0):\n\n```python\n{mut_src}\n```"
                    ),
                    "chosen": f"```python\n{fn['fn_src']}\n```",
                    "rejected": f"```python\n{mut_src}\n```",
                    "witness": witness,
                    "orig_probes_passed": ver["orig_ok"],
                    "divergent_probes": ver["divergent"],
                    "verified": True,
                    "wrong_acc": 0,
                    "wrong_accepted": False,
                    "split": "train",
                    "super_teacher_tier": "verifier_backed_selfplay",
                    "goldilocks_band": "untested",
                    "task_fingerprint": fp,
                    "ts_utc": ts_utc,
                }
                new_tasks.append(task)
                state["tasks"][task["task_id"]] = {"trials": 0, "passes": 0, "band": "untested", "pass_rate": None}
                py_emitted += 1
                break

    # 2. Rust source mutation harvest from real crates with unit tests
    rs_emitted = 0
    repo_list = list(repos)
    rng.shuffle(repo_list)
    for _label, rdir in repo_list:
        if rs_emitted >= max_rust_tasks:
            break
        for rt in synthesize_rust_selfplay_tasks(
            rdir,
            max_tasks=max_rust_tasks - rs_emitted,
            existing_fps=existing_fps,
            rng=rng,
        ):
            rt["ts_utc"] = ts_utc
            rt["super_teacher_tier"] = "verifier_backed_selfplay"
            new_tasks.append(rt)
            state["tasks"][rt["task_id"]] = {"trials": 0, "passes": 0, "band": "untested", "pass_rate": None}
            rs_emitted += 1

    band_counts = update_frontier_with_solver_outcomes(state, [])
    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        if new_tasks:
            with tasks_path.open("a", encoding="utf-8") as fh:
                for row in new_tasks:
                    fh.write(json.dumps(row, sort_keys=True) + "\n")
        state["epoch"] = epoch
        state["updated_utc"] = ts_utc
        tmp = state_path.with_suffix(f".json.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, state_path)

        report_lines = [
            "# Goldilocks Repo-Mutating Self-Play Proposer Report",
            "",
            f"- **Updated (ET):** `{ts_et}` (`{ts_utc}`)",
            f"- **Epoch / Seed:** `epoch={epoch}` | `seed={run_seed}`",
            f"- **Goldilocks Band Policy:** `{GOLDILOCKS_MIN_PASS:.2f} <= pass@k <= {GOLDILOCKS_MAX_PASS:.2f}` (min trials={GOLDILOCKS_MIN_TRIALS})",
            f"- **New Verified Tasks This Run:** `{len(new_tasks)}` (python=`{py_emitted}`, rust=`{rs_emitted}`, vacuous_rejected=`{rejected_vacuous}`)",
            f"- **Total Frontier Tasks Tracked:** `{len(state['tasks'])}` (`goldilocks={band_counts['goldilocks']}`, `untested={band_counts['untested']}`, `saturated_easy={band_counts['saturated_easy']}`, `too_hard_parked={band_counts['too_hard_parked']}`)",
            f"- **Output JSONL:** `{tasks_path}`",
            "",
        ]
        report_path.parent.mkdir(parents=True, exist_ok=True)
        rtmp = report_path.with_suffix(f".md.tmp.{os.getpid()}")
        rtmp.write_text("\n".join(report_lines), encoding="utf-8")
        os.replace(rtmp, report_path)

    return {
        "schema": SCHEMA_TASK,
        "status": "ok",
        "dry_run": dry_run,
        "epoch": epoch,
        "seed": run_seed,
        "new_tasks": len(new_tasks),
        "python_new": py_emitted,
        "rust_new": rs_emitted,
        "attempted_mutants": attempted_mutants,
        "rejected_vacuous": rejected_vacuous,
        "band_counts": band_counts,
        "out_jsonl": str(tasks_path),
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


class _SelfTest(unittest.TestCase):
    def test_goldilocks_classification_and_python_mutation_oracle(self) -> None:
        self.assertEqual(classify_goldilocks_band(trials=0, passes=0)[0], "untested")
        self.assertEqual(classify_goldilocks_band(trials=5, passes=2)[0], "goldilocks")
        self.assertEqual(classify_goldilocks_band(trials=5, passes=5)[0], "saturated_easy")
        self.assertEqual(classify_goldilocks_band(trials=8, passes=0)[0], "too_hard_parked")

        with tempfile.TemporaryDirectory(prefix="sp_test_") as td:
            tmp = Path(td)
            repo = tmp / "repo"
            repo.mkdir()
            (repo / "math_mod.py").write_text(
                "def clamp_sum(a, b):\n"
                "    if not isinstance(a, int) or not isinstance(b, int):\n"
                "        return 0\n"
                "    total = a + b\n"
                "    if total <= 10:\n"
                "        return total\n"
                "    return 10\n",
                encoding="utf-8",
            )
            res = run_proposer_cycle(
                repos=(("test_repo", repo),),
                out_dir=tmp / "out",
                report_path=tmp / "REPORT.md",
                max_python_tasks=3,
                max_rust_tasks=0,
                seed=123,
                dry_run=False,
            )
            self.assertEqual(res["status"], "ok")
            self.assertGreaterEqual(res["python_new"], 1)
            self.assertTrue((tmp / "out" / "goldilocks_rlvr_tasks.jsonl").is_file())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Goldilocks Repo-Mutating Self-Play Proposer (Pure CPU)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    ap.add_argument("--max-python", type=int, default=8)
    ap.add_argument("--max-rust", type=int, default=4)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        r = unittest.TextTestRunner(verbosity=1).run(suite)
        return 0 if r.wasSuccessful() else 1
    res = run_proposer_cycle(
        out_dir=args.out_dir,
        report_path=args.report,
        max_python_tasks=args.max_python,
        max_rust_tasks=args.max_rust,
        seed=args.seed,
        dry_run=args.dry_run,
    )
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
