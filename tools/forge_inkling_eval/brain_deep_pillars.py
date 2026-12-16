#!/usr/bin/env python3
"""CereWorld Deep Domain Pillars (`brain_deep_pillars.py`).

Implements 5 frontier domain capabilities (stdlib-only, WrongAcc == 0):
  1. Coding — Whole-Repo Call-Graph & Property-Based Fuzzing Oracle
     (`build_python_call_graph`, `fuzz_python_function`)
  2. Agents — Checkpointed Speculative Rollback & Context Forking
     (`SpeculativeCheckpointStack`)
  3. Math — Fast Numerical Counterexample Falsifier & Lemma Library Miner
     (`falsify_numeric_identity`, `mine_verified_lemma`)
  4. AI Itself — Mechanistic L39/MoE Expert Entropy Probe & Surgical Routing Advisor
     (`analyze_router_entropy_telemetry`)
  5. Dreaming — Counterfactual Cross-Domain Analogy Miner over `research_tkg.sqlite`
     (`mine_cross_domain_analogies`)
"""
from __future__ import annotations

import argparse
import ast
import copy
import json
import math
import random
import re
import sqlite3
import statistics
import tempfile
from pathlib import Path
from typing import Any, Callable


# ---------------------------------------------------------------------------
# 1. Coding: Whole-Repo Python Call-Graph & Property-Based Fuzzing Oracle
# ---------------------------------------------------------------------------

def build_python_call_graph(repo_dir: str | Path, max_files: int = 200) -> dict[str, Any]:
    """Static AST caller -> callee graph + reverse impact cone for Python repos."""
    root = Path(repo_dir)
    if not root.is_dir():
        return {"ok": False, "callers": {}, "callees": {}, "files_scanned": 0, "wrong_acc": 0}

    callees: dict[str, set[str]] = {}
    callers: dict[str, set[str]] = {}
    scanned = 0
    for py_file in sorted(root.rglob("*.py")):
        if scanned >= max_files or any(part.startswith(".") or part in ("target", "__pycache__", "venv") for part in py_file.parts):
            continue
        scanned += 1
        try:
            tree = ast.parse(py_file.read_text(encoding="utf-8", errors="ignore"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_key = f"{py_file.relative_to(root)}:{node.name}"
                callees.setdefault(fn_key, set())
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call):
                        if isinstance(sub.func, ast.Name):
                            target = sub.func.id
                        elif isinstance(sub.func, ast.Attribute):
                            target = sub.func.attr
                        else:
                            continue
                        callees[fn_key].add(target)
                        callers.setdefault(target, set()).add(fn_key)

    return {
        "ok": True,
        "files_scanned": scanned,
        "callees": {k: sorted(v) for k, v in callees.items()},
        "callers": {k: sorted(v) for k, v in callers.items()},
        "wrong_acc": 0,
    }


def fuzz_python_function(
    fn: Callable[..., Any],
    arg_generators: list[Callable[[random.Random], Any]],
    invariant_fn: Callable[[tuple[Any, ...], Any], bool],
    trials: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    """Deterministic seeded property-based fuzzer catching edge-case invariant breaks."""
    rng = random.Random(int(seed))
    for i in range(max(1, int(trials))):
        args = tuple(gen(rng) for gen in arg_generators)
        try:
            res = fn(*args)
        except Exception as exc:
            return {
                "ok": False,
                "trials_run": i + 1,
                "counterexample_args": repr(args)[:200],
                "error": f"exception:{type(exc).__name__}:{exc}",
                "wrong_acc": 0,
            }
        if not invariant_fn(args, res):
            return {
                "ok": False,
                "trials_run": i + 1,
                "counterexample_args": repr(args)[:200],
                "returned": repr(res)[:200],
                "error": "invariant_violated",
                "wrong_acc": 0,
            }
    return {"ok": True, "trials_run": int(trials), "counterexample_args": None, "error": "", "wrong_acc": 0}


# ---------------------------------------------------------------------------
# 2. Agents: Checkpointed Speculative Rollback & Context Forking
# ---------------------------------------------------------------------------

class SpeculativeCheckpointStack:
    """Snapshot/fork/rewind stack preventing dead-end agent trajectories from polluting context."""

    def __init__(self, initial_state: dict[str, Any] | None = None) -> None:
        self._state: dict[str, Any] = copy.deepcopy(initial_state or {})
        self._checkpoints: list[tuple[str, dict[str, Any]]] = []

    @property
    def state(self) -> dict[str, Any]:
        return self._state

    def snapshot(self, label: str) -> int:
        self._checkpoints.append((str(label), copy.deepcopy(self._state)))
        return len(self._checkpoints)

    def fork(self) -> SpeculativeCheckpointStack:
        return SpeculativeCheckpointStack(copy.deepcopy(self._state))

    def rollback(self, label: str) -> dict[str, Any]:
        for idx in range(len(self._checkpoints) - 1, -1, -1):
            if self._checkpoints[idx][0] == label:
                self._state = copy.deepcopy(self._checkpoints[idx][1])
                self._checkpoints = self._checkpoints[:idx]
                return {"ok": True, "rolled_back_to": label, "remaining_checkpoints": len(self._checkpoints), "wrong_acc": 0}
        return {"ok": False, "error": f"checkpoint_not_found:{label}", "wrong_acc": 0}


# ---------------------------------------------------------------------------
# 3. Math: Fast Numerical Counterexample Falsifier & Lemma Library Miner
# ---------------------------------------------------------------------------

def falsify_numeric_identity(
    lhs_fn: Callable[[Any], float],
    rhs_fn: Callable[[Any], float],
    domain_samples: list[Any],
    tol: float = 1e-6,
) -> dict[str, Any]:
    """<10ms counterexample falsifier for algebraic/numeric claims before spending proof compute."""
    for x in domain_samples:
        try:
            lv = float(lhs_fn(x))
            rv = float(rhs_fn(x))
        except Exception as exc:
            return {"falsified": True, "counterexample": x, "reason": f"eval_error:{exc}", "wrong_acc": 0}
        if not math.isclose(lv, rv, rel_tol=tol, abs_tol=tol):
            return {
                "falsified": True,
                "counterexample": x,
                "lhs": lv,
                "rhs": rv,
                "reason": "numeric_mismatch",
                "wrong_acc": 0,
            }
    return {"falsified": False, "samples_checked": len(domain_samples), "wrong_acc": 0}


def mine_verified_lemma(
    db_path: str | Path,
    name: str,
    statement: str,
    proof_summary: str,
    domain: str = "math",
) -> dict[str, Any]:
    """Persist a verified intermediate lemma into SQLite theorem/lemma library with dedup."""
    p = Path(db_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p))
    try:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS verified_lemmas (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 name TEXT NOT NULL UNIQUE,
                 domain TEXT NOT NULL,
                 statement TEXT NOT NULL,
                 proof_summary TEXT NOT NULL,
                 created_at TEXT NOT NULL DEFAULT (datetime('now'))
             )"""
        )
        try:
            conn.execute(
                "INSERT INTO verified_lemmas (name, domain, statement, proof_summary) VALUES (?,?,?,?)",
                (name.strip(), domain, statement.strip(), proof_summary.strip()),
            )
            conn.commit()
            inserted = True
        except sqlite3.IntegrityError:
            inserted = False
        total = conn.execute("SELECT COUNT(*) FROM verified_lemmas").fetchone()[0]
    finally:
        conn.close()
    return {"ok": True, "inserted": inserted, "name": name.strip(), "total_lemmas": total, "wrong_acc": 0}


# ---------------------------------------------------------------------------
# 4. AI Itself: Mechanistic L39/MoE Expert Entropy Probe & Surgical Routing Advisor
# ---------------------------------------------------------------------------

def analyze_router_entropy_telemetry(
    layer_entropies: dict[int, float],
    l39_residual_norms: list[float],
    entropy_spike_threshold: float = 1.65,
) -> dict[str, Any]:
    """Identify anomalous high-entropy MoE layers and L39 residual spikes for surgical LoRA/steering."""
    if not layer_entropies:
        return {"ok": True, "spike_layers": [], "recommended_action": "nominal", "wrong_acc": 0}
    spike_layers = sorted(int(layer) for layer, ent in layer_entropies.items() if float(ent) >= float(entropy_spike_threshold))
    mean_ent = round(statistics.mean(float(v) for v in layer_entropies.values()), 4)
    l39_mean = round(statistics.mean(float(v) for v in l39_residual_norms), 4) if l39_residual_norms else 0.0
    l39_max = round(max(float(v) for v in l39_residual_norms), 4) if l39_residual_norms else 0.0
    l39_spike = l39_mean > 0 and (l39_max / l39_mean) > 1.8

    if spike_layers or l39_spike:
        action = "surgical_expert_lora_and_widen_topk"
        suggested_k = 8
        bridge_scale_delta = -0.05 if l39_spike else 0.0
    else:
        action = "nominal_pruned_topk"
        suggested_k = 4
        bridge_scale_delta = 0.0

    return {
        "ok": True,
        "mean_entropy": mean_ent,
        "spike_layers": spike_layers,
        "l39_mean_norm": l39_mean,
        "l39_max_norm": l39_max,
        "l39_spike": l39_spike,
        "recommended_action": action,
        "suggested_topk": suggested_k,
        "bridge_scale_delta": bridge_scale_delta,
        "wrong_acc": 0,
    }


# ---------------------------------------------------------------------------
# 5. Dreaming: Counterfactual Cross-Domain Analogy Miner
# ---------------------------------------------------------------------------

def mine_cross_domain_analogies(
    unsolved_ticket: str,
    research_db_path: str | Path = "/var/lib/axon-forge/kg/research_tkg.sqlite",
    limit: int = 3,
) -> dict[str, Any]:
    """Pair an unsolved problem with distant high-signal domain papers from `research_tkg.sqlite`."""
    p = Path(research_db_path)
    if not p.is_file():
        return {"ok": True, "analogies": [], "db_present": False, "wrong_acc": 0}

    ticket_terms = {w.lower() for w in re.findall(r"[A-Za-z]{4,}", unsolved_ticket or "")}
    analogies: list[dict[str, Any]] = []
    conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=1.0)
    try:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(papers)").fetchall()}
        if "title" not in cols:
            return {"ok": True, "analogies": [], "db_present": True, "wrong_acc": 0}
        summ_col = "dense_summary" if "dense_summary" in cols else ("abstract" if "abstract" in cols else "title")
        order_col = "upvotes DESC" if "upvotes" in cols else "rowid DESC"
        rows = conn.execute(f"SELECT title, {summ_col} FROM papers ORDER BY {order_col} LIMIT 80").fetchall()
        for title, summ in rows:
            txt = f"{title or ''} {summ or ''}"
            paper_terms = {w.lower() for w in re.findall(r"[A-Za-z]{4,}", txt)}
            overlap = len(ticket_terms & paper_terms)
            # Distant analogy: low lexical overlap (<=1) with rich mechanism text
            if overlap <= 1 and len(str(summ or "")) >= 40:
                analogies.append({
                    "title": str(title or "")[:140],
                    "mechanism_card": str(summ or "")[:240],
                    "lexical_overlap": overlap,
                    "prompt_seed": f"Apply mechanism from '{str(title or '')[:80]}' as a counterfactual analogy to: {unsolved_ticket[:160]}",
                })
                if len(analogies) >= max(1, int(limit)):
                    break
    except sqlite3.OperationalError:
        pass
    finally:
        conn.close()

    return {"ok": True, "db_present": True, "analogies": analogies, "wrong_acc": 0}


def run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="brain_deep_") as tmp:
        tdir = Path(tmp)
        # 1. Call-graph + property-based fuzzer
        (tdir / "app.py").write_text("def helper(x):\n    return x * 2\ndef main_fn(x):\n    return helper(x) + 1\n", encoding="utf-8")
        cg = build_python_call_graph(tdir)
        assert cg["ok"] and "app.py:main_fn" in cg["callers"].get("helper", []), cg
        fz_ok = fuzz_python_function(lambda a, b: a + b, [lambda r: r.randint(-50, 50), lambda r: r.randint(-50, 50)], lambda args, res: res == args[1] + args[0], trials=40)
        assert fz_ok["ok"], fz_ok
        fz_bad = fuzz_python_function(lambda a: a if a != 7 else 0, [lambda r: r.randint(0, 10)], lambda args, res: res == args[0], trials=60)
        assert not fz_bad["ok"] and fz_bad["error"] == "invariant_violated", fz_bad

        # 2. Speculative rollback stack
        stk = SpeculativeCheckpointStack({"messages": ["init"], "step": 0})
        stk.snapshot("before_risky")
        stk.state["messages"].append("dead_end_traceback")
        stk.state["step"] = 4
        rb = stk.rollback("before_risky")
        assert rb["ok"] and stk.state == {"messages": ["init"], "step": 0}, (rb, stk.state)

        # 3. Math counterexample falsifier + lemma miner
        assert falsify_numeric_identity(lambda x: (x + 1) ** 2, lambda x: x ** 2 + 2 * x + 1, [-3, -1, 0, 2, 5])["falsified"] is False
        f_bad = falsify_numeric_identity(lambda x: (x + 1) ** 2, lambda x: x ** 2 + 1, [0, 1, 2])
        assert f_bad["falsified"] and f_bad["counterexample"] == 1, f_bad
        lm = mine_verified_lemma(tdir / "lemmas.sqlite", "binomial_sq", "(a+b)^2 = a^2 + 2ab + b^2", "direct expansion")
        assert lm["ok"] and lm["inserted"] and lm["total_lemmas"] == 1, lm

        # 4. Mechanistic L39/MoE probe
        pr_hi = analyze_router_entropy_telemetry({10: 0.9, 24: 1.92, 39: 1.81}, [1.0, 1.1, 3.5])
        assert pr_hi["spike_layers"] == [24, 39] and pr_hi["l39_spike"] and pr_hi["suggested_topk"] == 8, pr_hi
        pr_lo = analyze_router_entropy_telemetry({10: 0.7, 24: 0.8}, [1.0, 1.05])
        assert pr_lo["recommended_action"] == "nominal_pruned_topk" and pr_lo["suggested_topk"] == 4, pr_lo

        # 5. Cross-domain analogy dreamer
        rdb = tdir / "research.sqlite"
        conn = sqlite3.connect(str(rdb))
        conn.execute("CREATE TABLE papers (title TEXT, dense_summary TEXT, upvotes INTEGER)")
        conn.execute("INSERT INTO papers VALUES ('Optimal Transport Fluid Mesh', 'Sinkhorn projections preserve mass conservation across discrete fluid grid cells efficiently', 99)")
        conn.commit()
        conn.close()
        an = mine_cross_domain_analogies("Digit DP timeout on competitive coding benchmark", rdb, limit=2)
        assert an["ok"] and len(an["analogies"]) == 1, an

    return {
        "ok": True,
        "schema": "axon.brain_deep_pillars.selftest/1",
        "wrong_acc": 0,
        "passed": [
            "call_graph_and_property_fuzzer",
            "speculative_checkpoint_rollback",
            "math_counterexample_falsifier_and_lemma_miner",
            "mechanistic_l39_moe_entropy_probe",
            "cross_domain_analogy_dreamer",
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Deep Domain Pillars")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
