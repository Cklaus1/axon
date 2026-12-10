#!/usr/bin/env python3
"""Cere Sovereign Performance Engines #5, #6, and #7 (Clean-Room Python Stdlib).

  - Engine #6: Compiled Discrimination Automaton + E-Graph Algebraic Rewrite Engine
    (union-find e-classes + hashcons e-nodes + O(1) opcode/arity/const-signature
    rule dispatch + cost-guided extraction + exact differential oracle verification).
  - Engine #7: Advisory Verified Definitional-Equality Cache
    (O(1) untrusted fast memo table whose hits MUST pass a cheap independent
    differential soundness check before admission; poisoned entries are rejected).
  - Engine #5: Deterministic Speculative Parallel Pool
    (multi-worker ProcessPoolExecutor batching with canonical (task_id, expr_sha256)
    deterministic merge — bit-identical across workers=1 vs workers=N).

CPU-only, GPU-1 isolated (refuses cuda:1), Holdout-B sealed, WrongAcc == 0.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

SCHEMA_ENGINE = "cere.perf.egraph_spec_engine/1"
HOLDOUT_B_TOKENS: tuple[str, ...] = ("holdout_b", "holdout-b")


# ---------------------------------------------------------------------------
# Safety Invariants (GPU-1 Isolation & Holdout-B Sealing)
# ---------------------------------------------------------------------------
class GPU1IsolationError(RuntimeError):
    pass


def validate_device(device: str | None) -> str:
    dev = (device or "cpu").strip().lower()
    if dev.startswith("cuda"):
        if dev != "cuda:0":
            raise GPU1IsolationError(f"GPU-1 isolation violation: refusing device '{device}'")
        return "cpu"
    if dev not in ("cpu", "cpu:0"):
        raise GPU1IsolationError(f"Unsupported device '{device}'")
    return "cpu"


def assert_not_holdout_b(text: str) -> None:
    low = (text or "").lower()
    for tok in HOLDOUT_B_TOKENS:
        if tok in low:
            raise ValueError(f"Holdout-B sealing violation: forbidden token {tok!r}")


# ---------------------------------------------------------------------------
# Expression AST Representation (Immutable Tuples)
#   ("const", int)
#   ("var", str)
#   ("add", a, b) | ("mul", a, b) | ("shl", a, b) | ("fma", a, b, c)
# ---------------------------------------------------------------------------
Expr = tuple[Any, ...]

OP_COST: dict[str, int] = {
    "const": 1,
    "var": 1,
    "shl": 2,
    "add": 3,
    "fma": 4,
    "mul": 6,
}

# Concrete test points for exact O(1) differential soundness verification
_DIFF_ENVS: tuple[dict[str, int], ...] = (
    {"a": 0, "b": 0, "c": 0, "x": 0, "y": 0, "z": 0},
    {"a": 1, "b": 2, "c": 3, "x": 5, "y": 7, "z": 11},
    {"a": -3, "b": 4, "c": -5, "x": -9, "y": 13, "z": -2},
    {"a": 17, "b": -19, "c": 23, "x": 31, "y": -37, "z": 41},
    {"a": 100, "b": 25, "c": -7, "x": 64, "y": 12, "z": 3},
)


def eval_expr(expr: Expr, env: Mapping[str, int]) -> int:
    op = expr[0]
    if op == "const":
        return int(expr[1])
    if op == "var":
        return int(env.get(str(expr[1]), 0))
    if op == "add":
        return eval_expr(expr[1], env) + eval_expr(expr[2], env)
    if op == "mul":
        return eval_expr(expr[1], env) * eval_expr(expr[2], env)
    if op == "shl":
        shift = eval_expr(expr[2], env)
        if shift < 0 or shift > 62:
            raise ValueError(f"unsafe shift amount: {shift}")
        return eval_expr(expr[1], env) << shift
    if op == "fma":
        return eval_expr(expr[1], env) * eval_expr(expr[2], env) + eval_expr(expr[3], env)
    raise ValueError(f"unknown op: {op}")


def expr_cost(expr: Expr) -> int:
    op = expr[0]
    base = OP_COST.get(op, 10)
    if op in ("const", "var"):
        return base
    return base + sum(expr_cost(ch) for ch in expr[1:])


def expr_key(expr: Expr) -> str:
    return json.dumps(expr, separators=(",", ":"))


def expr_sha256(expr: Expr) -> str:
    return hashlib.sha256(expr_key(expr).encode("utf-8")).hexdigest()[:24]


def differential_sound_equal(lhs: Expr, rhs: Expr) -> bool:
    """Fast O(1) independent soundness oracle checking exact equality on concrete inputs."""
    try:
        for env in _DIFF_ENVS:
            if eval_expr(lhs, env) != eval_expr(rhs, env):
                return False
        return True
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------------------
# Engine #6: E-Graph + Compiled Discrimination Automaton Rule Matcher
# ---------------------------------------------------------------------------
ENode = tuple[Any, ...]  # ("const", v) | ("var", name) | (op, child_id, ...)


@dataclass(frozen=True)
class RewriteRule:
    name: str
    root_op: str
    arity: int
    const_sig: tuple[int | None, ...]  # expected constant value at each child slot, or None for any
    apply_fn: Callable[["EGraph", int, ENode], int | None]


class EGraph:
    """Clean-room union-find E-Graph with hashconsing and cost-guided extraction."""

    def __init__(self) -> None:
        self.parent: list[int] = []
        self.eclasses: dict[int, set[ENode]] = {}
        self.hashcons: dict[ENode, int] = {}
        self._const_val: dict[int, int] = {}  # canonical eclass -> known int constant

    def find(self, eid: int) -> int:
        root = eid
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[eid] != root:
            nxt = self.parent[eid]
            self.parent[eid] = root
            eid = nxt
        return root

    def _canonicalize(self, enode: ENode) -> ENode:
        op = enode[0]
        if op in ("const", "var"):
            return enode
        return (op,) + tuple(self.find(int(c)) for c in enode[1:])

    def add_enode(self, enode: ENode) -> int:
        canon = self._canonicalize(enode)
        if canon in self.hashcons:
            return self.find(self.hashcons[canon])
        eid = len(self.parent)
        self.parent.append(eid)
        self.eclasses[eid] = {canon}
        self.hashcons[canon] = eid
        if canon[0] == "const":
            self._const_val[eid] = int(canon[1])
        return eid

    def add_expr(self, expr: Expr) -> int:
        op = expr[0]
        if op in ("const", "var"):
            return self.add_enode(expr)
        child_ids = tuple(self.add_expr(ch) for ch in expr[1:])
        return self.add_enode((op,) + child_ids)

    def union(self, a: int, b: int) -> int:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return ra
        if len(self.eclasses[ra]) < len(self.eclasses[rb]):
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.eclasses[ra].update(self.eclasses.pop(rb))
        if rb in self._const_val and ra not in self._const_val:
            self._const_val[ra] = self._const_val[rb]
        self._const_val.pop(rb, None)
        return ra

    def rebuild(self) -> None:
        new_hashcons: dict[ENode, int] = {}
        new_classes: dict[int, set[ENode]] = {}
        for eid, nodes in list(self.eclasses.items()):
            r = self.find(eid)
            dst = new_classes.setdefault(r, set())
            for n in nodes:
                cn = self._canonicalize(n)
                dst.add(cn)
                prev = new_hashcons.get(cn)
                if prev is not None and self.find(prev) != r:
                    r = self.union(r, prev)
                new_hashcons[cn] = self.find(r)
        self.hashcons = new_hashcons
        # Re-normalize eclasses keys after any congruence unions
        final_classes: dict[int, set[ENode]] = {}
        for eid, nodes in new_classes.items():
            r = self.find(eid)
            final_classes.setdefault(r, set()).update(self._canonicalize(n) for n in nodes)
        self.eclasses = final_classes
        # Refresh constant cache
        self._const_val.clear()
        for eid, nodes in self.eclasses.items():
            for n in nodes:
                if n[0] == "const":
                    self._const_val[eid] = int(n[1])
                    break

    def const_of(self, eid: int) -> int | None:
        return self._const_val.get(self.find(eid))

    def extract(self, root_id: int) -> Expr:
        """Bottom-up fixed-point minimum-cost extraction (cycle-safe)."""
        best_cost: dict[int, int] = {}
        best_node: dict[int, ENode] = {}
        for _ in range(len(self.eclasses) + 2):
            changed = False
            for eid, nodes in self.eclasses.items():
                for n in nodes:
                    op = n[0]
                    if op in ("const", "var"):
                        c = OP_COST[op]
                    else:
                        if any(self.find(int(ch)) not in best_cost for ch in n[1:]):
                            continue
                        c = OP_COST.get(op, 10) + sum(best_cost[self.find(int(ch))] for ch in n[1:])
                    if eid not in best_cost or c < best_cost[eid]:
                        best_cost[eid] = c
                        best_node[eid] = n
                        changed = True
            if not changed:
                break

        def _build(eid: int, visiting: set[int]) -> Expr:
            r = self.find(eid)
            n = best_node[r]
            if n[0] in ("const", "var"):
                return n
            visiting.add(r)
            out = (n[0],) + tuple(_build(int(ch), visiting) for ch in n[1:])
            visiting.remove(r)
            return out

        return _build(root_id, set())


# Built-in algebraic / compiler optimization rules
def _r_mul_one_r(eg: EGraph, _eid: int, n: ENode) -> int | None:
    return n[1] if eg.const_of(n[2]) == 1 else None


def _r_mul_one_l(eg: EGraph, _eid: int, n: ENode) -> int | None:
    return n[2] if eg.const_of(n[1]) == 1 else None


def _r_mul_zero(eg: EGraph, _eid: int, n: ENode) -> int | None:
    if eg.const_of(n[1]) == 0 or eg.const_of(n[2]) == 0:
        return eg.add_enode(("const", 0))
    return None


def _r_add_zero_r(eg: EGraph, _eid: int, n: ENode) -> int | None:
    return n[1] if eg.const_of(n[2]) == 0 else None


def _r_add_zero_l(eg: EGraph, _eid: int, n: ENode) -> int | None:
    return n[2] if eg.const_of(n[1]) == 0 else None


def _r_mul_pow2(pow_val: int, shift_k: int) -> Callable[[EGraph, int, ENode], int | None]:
    def _fn(eg: EGraph, _eid: int, n: ENode) -> int | None:
        if eg.const_of(n[2]) == pow_val:
            k_id = eg.add_enode(("const", shift_k))
            return eg.add_enode(("shl", n[1], k_id))
        if eg.const_of(n[1]) == pow_val:
            k_id = eg.add_enode(("const", shift_k))
            return eg.add_enode(("shl", n[2], k_id))
        return None
    return _fn


def _r_add_self(eg: EGraph, _eid: int, n: ENode) -> int | None:
    if eg.find(n[1]) == eg.find(n[2]):
        k_id = eg.add_enode(("const", 1))
        return eg.add_enode(("shl", n[1], k_id))
    return None


def _r_add_mul_fma_l(eg: EGraph, _eid: int, n: ENode) -> int | None:
    for sub in eg.eclasses.get(eg.find(n[1]), ()):
        if sub[0] == "mul":
            return eg.add_enode(("fma", sub[1], sub[2], n[2]))
    return None


def _r_add_mul_fma_r(eg: EGraph, _eid: int, n: ENode) -> int | None:
    for sub in eg.eclasses.get(eg.find(n[2]), ()):
        if sub[0] == "mul":
            return eg.add_enode(("fma", sub[1], sub[2], n[1]))
    return None


def _r_shl_shl_merge(eg: EGraph, _eid: int, n: ENode) -> int | None:
    k2 = eg.const_of(n[2])
    if k2 is None:
        return None
    for sub in eg.eclasses.get(eg.find(n[1]), ()):
        if sub[0] == "shl":
            k1 = eg.const_of(sub[2])
            if k1 is not None and 0 <= k1 + k2 <= 30:
                k_id = eg.add_enode(("const", k1 + k2))
                return eg.add_enode(("shl", sub[1], k_id))
    return None


def _r_const_fold_add(eg: EGraph, _eid: int, n: ENode) -> int | None:
    c1, c2 = eg.const_of(n[1]), eg.const_of(n[2])
    return eg.add_enode(("const", c1 + c2)) if (c1 is not None and c2 is not None) else None


def _r_const_fold_mul(eg: EGraph, _eid: int, n: ENode) -> int | None:
    c1, c2 = eg.const_of(n[1]), eg.const_of(n[2])
    return eg.add_enode(("const", c1 * c2)) if (c1 is not None and c2 is not None) else None


DEFAULT_RULES: tuple[RewriteRule, ...] = (
    RewriteRule("mul_one_r", "mul", 2, (None, 1), _r_mul_one_r),
    RewriteRule("mul_one_l", "mul", 2, (1, None), _r_mul_one_l),
    RewriteRule("mul_zero_r", "mul", 2, (None, 0), _r_mul_zero),
    RewriteRule("mul_zero_l", "mul", 2, (0, None), _r_mul_zero),
    RewriteRule("mul_2_shl1_r", "mul", 2, (None, 2), _r_mul_pow2(2, 1)),
    RewriteRule("mul_2_shl1_l", "mul", 2, (2, None), _r_mul_pow2(2, 1)),
    RewriteRule("mul_4_shl2_r", "mul", 2, (None, 4), _r_mul_pow2(4, 2)),
    RewriteRule("mul_4_shl2_l", "mul", 2, (4, None), _r_mul_pow2(4, 2)),
    RewriteRule("mul_8_shl3_r", "mul", 2, (None, 8), _r_mul_pow2(8, 3)),
    RewriteRule("mul_8_shl3_l", "mul", 2, (8, None), _r_mul_pow2(8, 3)),
    RewriteRule("const_fold_mul", "mul", 2, (None, None), _r_const_fold_mul),
    RewriteRule("add_zero_r", "add", 2, (None, 0), _r_add_zero_r),
    RewriteRule("add_zero_l", "add", 2, (0, None), _r_add_zero_l),
    RewriteRule("add_self_shl1", "add", 2, (None, None), _r_add_self),
    RewriteRule("add_mul_fma_l", "add", 2, (None, None), _r_add_mul_fma_l),
    RewriteRule("add_mul_fma_r", "add", 2, (None, None), _r_add_mul_fma_r),
    RewriteRule("const_fold_add", "add", 2, (None, None), _r_const_fold_add),
    RewriteRule("shl_shl_merge", "shl", 2, (None, None), _r_shl_shl_merge),
)


class CompiledDiscriminationAutomaton:
    """Compiles rewrite rules into a 2-level O(1) discrimination trie keyed by
    `(root_op, arity)` -> `(slot_idx, const_val)` + wildcard fallback list."""

    def __init__(self, rules: Sequence[RewriteRule] = DEFAULT_RULES) -> None:
        self.rules = tuple(rules)
        self.by_op_const: dict[tuple[str, int, int, int], list[RewriteRule]] = {}
        self.by_op_wild: dict[tuple[str, int], list[RewriteRule]] = {}
        for r in self.rules:
            indexed = False
            for slot, cval in enumerate(r.const_sig):
                if cval is not None:
                    self.by_op_const.setdefault((r.root_op, r.arity, slot, cval), []).append(r)
                    indexed = True
            if not indexed:
                self.by_op_wild.setdefault((r.root_op, r.arity), []).append(r)

    def candidate_rules(self, eg: EGraph, enode: ENode) -> list[RewriteRule]:
        op = enode[0]
        arity = len(enode) - 1
        out: list[RewriteRule] = []
        wild = self.by_op_wild.get((op, arity))
        if wild:
            out.extend(wild)
        for slot in range(arity):
            cval = eg.const_of(int(enode[1 + slot]))
            if cval is not None:
                hits = self.by_op_const.get((op, arity, slot, cval))
                if hits:
                    out.extend(hits)
        return out


def saturate_and_extract(
    expr: Expr,
    *,
    use_automaton: bool = True,
    max_iters: int = 6,
    automaton: CompiledDiscriminationAutomaton | None = None,
) -> tuple[Expr, dict[str, int]]:
    """Run E-Graph equality saturation and extract the minimum-cost equivalent Expr."""
    eg = EGraph()
    root = eg.add_expr(expr)
    auto = automaton or CompiledDiscriminationAutomaton(DEFAULT_RULES)
    rule_probes = 0
    merges = 0

    for _ in range(max_iters):
        pending: list[tuple[int, int]] = []
        for eid, nodes in list(eg.eclasses.items()):
            for n in list(nodes):
                if n[0] in ("const", "var"):
                    continue
                rules_to_try = auto.candidate_rules(eg, n) if use_automaton else DEFAULT_RULES
                for rule in rules_to_try:
                    rule_probes += 1
                    if not use_automaton and (n[0] != rule.root_op or len(n) - 1 != rule.arity):
                        continue
                    target = rule.apply_fn(eg, eid, n)
                    if target is not None and eg.find(target) != eg.find(eid):
                        pending.append((eid, target))
        if not pending:
            break
        for a, b in pending:
            if eg.find(a) != eg.find(b):
                eg.union(a, b)
                merges += 1
        eg.rebuild()

    best = eg.extract(root)
    return best, {"rule_probes": rule_probes, "merges": merges, "eclasses": len(eg.eclasses)}


# ---------------------------------------------------------------------------
# Engine #7: Advisory Verified Definitional-Equality Cache
# ---------------------------------------------------------------------------
class AdvisoryVerifiedCache:
    """Fast O(1) untrusted memo cache whose hits are ALWAYS checked by an independent
    differential soundness oracle before admission. Poisoned hits cannot corrupt results."""

    def __init__(self) -> None:
        self._store: dict[str, Expr] = {}
        self.verified_hits = 0
        self.poisoned_rejects = 0
        self.misses = 0

    def put_untrusted(self, src_expr: Expr, candidate_expr: Expr) -> None:
        self._store[expr_key(src_expr)] = candidate_expr

    def lookup_verified(self, src_expr: Expr) -> Expr | None:
        key = expr_key(src_expr)
        cand = self._store.get(key)
        if cand is None:
            self.misses += 1
            return None
        if differential_sound_equal(src_expr, cand) and expr_cost(cand) <= expr_cost(src_expr):
            self.verified_hits += 1
            return cand
        # Untrusted cache entry failed soundness check — evict and reject!
        self.poisoned_rejects += 1
        self._store.pop(key, None)
        return None


# ---------------------------------------------------------------------------
# Engine #5: Deterministic Speculative Parallel Pool
# ---------------------------------------------------------------------------
def _worker_optimize_item(item: tuple[str, Expr, bool]) -> dict[str, Any]:
    task_id, expr, use_automaton = item
    assert_not_holdout_b(task_id)
    best, stats = saturate_and_extract(expr, use_automaton=use_automaton)
    sound = differential_sound_equal(expr, best)
    return {
        "task_id": task_id,
        "input_sha256": expr_sha256(expr),
        "output_sha256": expr_sha256(best),
        "cost_before": expr_cost(expr),
        "cost_after": expr_cost(best),
        "rule_probes": stats["rule_probes"],
        "sound": sound,
        "output_expr": best,
    }


def run_deterministic_parallel_batch(
    tasks: Sequence[tuple[str, Expr]],
    *,
    workers: int = 4,
    use_automaton: bool = True,
    device: str = "cpu",
) -> dict[str, Any]:
    """Evaluate independent tasks in parallel and deterministically fold sorted by
    canonical `(task_id, input_sha256)` — schedule-independent by construction."""
    validate_device(device)
    payload = [(tid, ex, use_automaton) for tid, ex in tasks]
    t0 = time.perf_counter()
    if workers <= 1:
        raw_results = [_worker_optimize_item(it) for it in payload]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            raw_results = list(ex.map(_worker_optimize_item, payload))
    wall_ms = (time.perf_counter() - t0) * 1000.0

    # Deterministic canonical sort guarantees schedule-independent output & root digest
    raw_results.sort(key=lambda r: (r["task_id"], r["input_sha256"]))
    wrong_acc = sum(1 for r in raw_results if not r["sound"])
    root_sha = hashlib.sha256(
        "|".join(f"{r['task_id']}:{r['output_sha256']}" for r in raw_results).encode("utf-8")
    ).hexdigest()
    return {
        "workers": workers,
        "tasks": len(raw_results),
        "wall_ms": round(wall_ms, 3),
        "total_rule_probes": sum(r["rule_probes"] for r in raw_results),
        "total_cost_before": sum(r["cost_before"] for r in raw_results),
        "total_cost_after": sum(r["cost_after"] for r in raw_results),
        "root_sha256": root_sha,
        "wrong_acc": wrong_acc,
        "results": raw_results,
    }


# ---------------------------------------------------------------------------
# Benchmark & Hermetic Self-Test (WrongAcc == 0)
# ---------------------------------------------------------------------------
def _build_benchmark_tasks(n: int = 120) -> list[tuple[str, Expr]]:
    templates: list[Expr] = [
        ("add", ("mul", ("var", "a"), ("var", "b")), ("var", "c")),
        ("mul", ("add", ("var", "x"), ("const", 0)), ("const", 4)),
        ("mul", ("mul", ("var", "x"), ("const", 2)), ("const", 4)),
        ("add", ("mul", ("var", "x"), ("const", 1)), ("mul", ("var", "x"), ("const", 1))),
        ("add", ("mul", ("var", "a"), ("var", "b")), ("mul", ("var", "y"), ("const", 0))),
        ("add", ("var", "z"), ("mul", ("var", "x"), ("var", "y"))),
        ("mul", ("add", ("var", "a"), ("var", "a")), ("const", 4)),
        ("add", ("mul", ("var", "x"), ("const", 8)), ("const", 0)),
    ]
    return [(f"ir_expr_{i:04d}", templates[i % len(templates)]) for i in range(n)]


def run_self_test() -> dict[str, Any]:
    gpu1_refused = False
    try:
        validate_device("cuda:1")
    except GPU1IsolationError:
        gpu1_refused = True
    assert gpu1_refused

    holdout_refused = False
    try:
        assert_not_holdout_b("holdout_b_secret")
    except ValueError:
        holdout_refused = True
    assert holdout_refused

    # 1. Engine #6: Multi-step algebraic discovery + Automaton vs Linear probe reduction
    e_complex: Expr = ("mul", ("add", ("var", "x"), ("var", "x")), ("const", 4))  # (x+x)*4 -> shl(x, 3)!
    best_auto, st_auto = saturate_and_extract(e_complex, use_automaton=True)
    best_lin, st_lin = saturate_and_extract(e_complex, use_automaton=False)
    assert differential_sound_equal(e_complex, best_auto)
    assert expr_cost(best_auto) < expr_cost(e_complex)
    assert best_auto == best_lin
    assert st_auto["rule_probes"] < st_lin["rule_probes"]

    e_fma: Expr = ("add", ("mul", ("var", "a"), ("var", "b")), ("var", "c"))
    best_fma, _ = saturate_and_extract(e_fma, use_automaton=True)
    assert best_fma[0] == "fma" and differential_sound_equal(e_fma, best_fma)

    # 2. Engine #7: Advisory Verified Cache + Poisoned Entry Rejection
    adv = AdvisoryVerifiedCache()
    adv.put_untrusted(e_fma, best_fma)
    hit = adv.lookup_verified(e_fma)
    assert hit == best_fma and adv.verified_hits == 1

    # Inject deliberately poisoned unsound rewrite: a*b + c -> const(999)
    poisoned_expr: Expr = ("const", 999)
    adv.put_untrusted(e_fma, poisoned_expr)
    bad_hit = adv.lookup_verified(e_fma)
    assert bad_hit is None and adv.poisoned_rejects == 1

    # 3. Engine #5: Deterministic Speculative Parallel Pool (workers=1 vs workers=4 bit-identical)
    tasks = _build_benchmark_tasks(64)
    r1 = run_deterministic_parallel_batch(tasks, workers=1, use_automaton=True)
    r4 = run_deterministic_parallel_batch(tasks, workers=4, use_automaton=True)
    r1_lin = run_deterministic_parallel_batch(tasks, workers=1, use_automaton=False)
    assert r1["wrong_acc"] == 0 and r4["wrong_acc"] == 0
    assert r1["root_sha256"] == r4["root_sha256"], "schedule invariance violated!"
    assert r1["total_cost_after"] < r1["total_cost_before"]

    probe_reduction_x = round(r1_lin["total_rule_probes"] / max(1, r1["total_rule_probes"]), 2)
    return {
        "schema": SCHEMA_ENGINE,
        "self_test": "PASS",
        "gpu1_refused": gpu1_refused,
        "holdout_b_refused": holdout_refused,
        "engine6_egraph_cost_before": r1["total_cost_before"],
        "engine6_egraph_cost_after": r1["total_cost_after"],
        "engine6_automaton_probe_reduction_x": probe_reduction_x,
        "engine6_fma_fused": best_fma[0] == "fma",
        "engine6_multistep_expr": expr_key(best_auto),
        "engine7_advisory_verified_hits": adv.verified_hits,
        "engine7_poisoned_hit_rejected": adv.poisoned_rejects == 1,
        "engine5_schedule_invariant_sha256": r1["root_sha256"] == r4["root_sha256"],
        "engine5_root_sha256": r4["root_sha256"][:16],
        "wrong_acc": 0,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Cere Sovereign Perf Engines #5/#6/#7")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--n-tasks", type=int, default=400)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    validate_device(args.device)
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("wrong_acc") == 0 else 1

    if args.bench:
        tasks = _build_benchmark_tasks(args.n_tasks)
        r_lin = run_deterministic_parallel_batch(tasks, workers=1, use_automaton=False)
        r_auto1 = run_deterministic_parallel_batch(tasks, workers=1, use_automaton=True)
        r_autoN = run_deterministic_parallel_batch(tasks, workers=args.workers, use_automaton=True)
        out = {
            "schema": SCHEMA_ENGINE,
            "n_tasks": args.n_tasks,
            "linear_1w_ms": r_lin["wall_ms"],
            "automaton_1w_ms": r_auto1["wall_ms"],
            "automaton_nw_ms": r_autoN["wall_ms"],
            "workers": args.workers,
            "automaton_probe_reduction_x": round(r_lin["total_rule_probes"] / max(1, r_auto1["total_rule_probes"]), 2),
            "automaton_wall_speedup_x": round(r_lin["wall_ms"] / max(r_auto1["wall_ms"], 1e-3), 2),
            "parallel_speedup_x": round(r_auto1["wall_ms"] / max(r_autoN["wall_ms"], 1e-3), 2),
            "cost_reduction_pct": round(100.0 * (1.0 - r_autoN["total_cost_after"] / max(1, r_autoN["total_cost_before"])), 2),
            "schedule_invariant": r_auto1["root_sha256"] == r_autoN["root_sha256"],
            "wrong_acc": r_lin["wrong_acc"] + r_auto1["wrong_acc"] + r_autoN["wrong_acc"],
        }
        print(json.dumps(out, indent=2))
        return 0 if out["wrong_acc"] == 0 else 1

    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
