"""``cere/abstraction`` - structural isomorphism detection and analogical transfer.

A problem is classified into one of five canonical mathematical families from its
*structure only* (graph shape, constraint kinds, payload layout) - never from the
domain name, title or entity names. Each family has a real canonical solver and an
independent verifier written as a separate code path. Transfer is fail-closed:
the source solution must verify, the classes must match, the target's
preconditions must hold, and the target solution is verified independently.

Isomorphism here means *reduction to the same canonical problem class* with the
class-defining invariants satisfied on both sides; ``structural_similarity`` and
``identical_structure`` quantify how close the two instances really are.

``spine`` is imported lazily so the module works standalone. All timestamps are
Eastern Time (``America/New_York``).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Sequence
from zoneinfo import ZoneInfo

import numpy as np  # noqa: F401  (kept for parity with sibling subsystems)

try:  # lazy / optional: composes once the spine module lands
    from . import spine as _spine
except ImportError:  # pragma: no cover - exercised via standalone import
    _spine = None

SUBSYSTEM_NAME = "cere/abstraction"
SCHEMA_VERSION = 1
ET_ZONE = ZoneInfo("America/New_York")
_TOL = 1e-9


def et_now_iso() -> str:
    """Current Eastern Time as ISO-8601 with its numeric offset."""
    return datetime.now(ET_ZONE).replace(microsecond=0).isoformat()


def spine_available() -> bool:
    return _spine is not None


class CanonicalClass(str, Enum):
    CONSTRAINT_SATISFACTION = "constraint_satisfaction"
    WEIGHTED_DAG_OPTIMIZATION = "weighted_dag_optimization"
    CONSERVATION_FLOW = "conservation_flow"
    BIPARTITE_MATCHING_ASSIGNMENT = "bipartite_matching_assignment"
    MONOTONE_FIXED_POINT = "monotone_fixed_point"


CANONICAL_CLASSES: tuple[str, ...] = tuple(c.value for c in CanonicalClass)
_CSP = CanonicalClass.CONSTRAINT_SATISFACTION.value
_DAG = CanonicalClass.WEIGHTED_DAG_OPTIMIZATION.value
_FLOW = CanonicalClass.CONSERVATION_FLOW.value
_MATCH = CanonicalClass.BIPARTITE_MATCHING_ASSIGNMENT.value
_FP = CanonicalClass.MONOTONE_FIXED_POINT.value

CLASS_PRECONDITIONS: dict[str, list[str]] = {
    _CSP: ["non_empty_finite_domains_required"],
    _DAG: ["acyclic_graph_required", "finite_weights_required"],
    _FLOW: ["conservation_balance_required", "non_negative_capacities_required"],
    _MATCH: ["bipartite_structure_required"],
    _FP: ["monotone_operator_required"],
}
_DEFINING_INVARIANTS: dict[str, tuple[str, ...]] = {
    _CSP: ("finite_nonempty_domains",),
    _DAG: ("acyclic",),
    _FLOW: ("balanced", "nonneg_capacities"),
    _MATCH: ("bipartite_structure",),
    _FP: ("monotone",),
}
_CSP_TYPES = ("unary", "binary", "not_equal", "all_different", "capacity")


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class ProblemSpecification:
    problem_id: str
    domain: str
    title: str
    entities: list[str]
    relations: list[dict[str, Any]]
    constraints: list[dict[str, Any]]
    objective: str
    properties: dict[str, Any]
    payload: dict[str, Any]


@dataclass(frozen=True)
class StructuralBinding:
    canonical_role: str
    surface_symbol: str
    role_type: str


@dataclass
class StructuralSchema:
    canonical_class: str
    bindings: list[StructuralBinding]
    invariants: dict[str, Any]
    preconditions: list[str]
    confidence: float
    signature_hash: str
    extracted_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "canonical_class": self.canonical_class,
            "bindings": [b.__dict__ for b in self.bindings],
            "invariants": self.invariants,
            "preconditions": list(self.preconditions),
            "confidence": float(self.confidence),
            "signature_hash": self.signature_hash,
            "extracted_at_et": self.extracted_at_et,
        }


@dataclass
class IsomorphismResult:
    source_id: str
    target_id: str
    isomorphic: bool
    canonical_class: str
    structural_similarity: float
    symbol_map: dict[str, str]
    shared_invariants: list[str]
    mismatched_invariants: list[str]
    verified_at_et: str
    identical_structure: bool = False


@dataclass
class PreconditionReport:
    canonical_class: str
    ok: bool
    failed: list[str]


@dataclass
class VerificationResult:
    valid: bool
    reasons: list[str]


@dataclass
class TransferResult:
    source_id: str
    target_id: str
    source_class: str | None
    target_class: str | None
    transferred: bool
    reason: str
    source_verified: bool
    class_match: bool
    preconditions_ok: bool
    failed_preconditions: list[str]
    target_solution: dict[str, Any] | None
    target_verified: bool
    symbol_map: dict[str, str]
    verified_at_et: str


@dataclass
class CrossDomainTransferTask:
    task_id: str
    canonical_class: str
    description: str
    source: ProblemSpecification
    target: ProblemSpecification
    expected_target_value: float | None = None
    source_solution: dict[str, Any] | None = None


@dataclass
class IsomorphismSuiteReport:
    total: int
    passed: int
    all_passed: bool
    per_family_passed: dict[str, int]
    per_task: list[dict[str, Any]]
    evaluated_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "passed": self.passed,
            "all_passed": self.all_passed,
            "per_family_passed": dict(self.per_family_passed),
            "per_task": self.per_task,
            "evaluated_at_et": self.evaluated_at_et,
        }


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _h(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _is_list(x: Any) -> bool:
    return isinstance(x, (list, tuple))


def _topo_order(nodes: Sequence[str], edges: Sequence[tuple[str, str]]) -> list[str] | None:
    indeg = {n: 0 for n in nodes}
    adj: dict[str, list[str]] = {n: [] for n in nodes}
    for u, v in edges:
        adj[u].append(v)
        indeg[v] += 1
    queue = deque(n for n in nodes if indeg[n] == 0)
    order: list[str] = []
    while queue:
        u = queue.popleft()
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)
    return order if len(order) == len(nodes) else None


def _edge_list(problem: ProblemSpecification) -> list[tuple[str, str]]:
    return [(r["src"], r["dst"]) for r in problem.relations]


# ---------------------------------------------------------------------------
# Structural classification (never reads domain / title / entity names)
# ---------------------------------------------------------------------------


def _rel_has(rels: Sequence[Any], *keys: str) -> bool:
    return bool(rels) and all(isinstance(r, dict) and all(k in r for k in keys) for r in rels)


def _classification_scores(p: ProblemSpecification) -> dict[str, float]:
    rels, cons, pay = p.relations, p.constraints, p.payload
    has_cap = any(isinstance(r, dict) and "capacity" in r for r in rels)
    graph_rel = _rel_has(rels, "src", "dst")
    scores = {
        _CSP: [
            isinstance(pay.get("domains"), dict),
            bool(cons) and all(isinstance(c, dict) and c.get("type") in _CSP_TYPES for c in cons),
            not graph_rel and not _rel_has(rels, "premises", "conclusion"),
        ],
        _DAG: [
            _rel_has(rels, "src", "dst", "weight") and not has_cap,
            "source" in pay and "target" in pay,
            "left" not in pay and "right" not in pay,
        ],
        _FLOW: [
            _rel_has(rels, "src", "dst", "capacity"),
            "balance" in pay or ("source" in pay and "target" in pay),
            "left" not in pay and "right" not in pay,
        ],
        _MATCH: [
            _rel_has(rels, "src", "dst", "weight") and not has_cap,
            "left" in pay and "right" in pay,
            "source" not in pay and "target" not in pay,
        ],
        _FP: [
            _rel_has(rels, "premises", "conclusion"),
            "seed" in pay,
            not isinstance(pay.get("domains"), dict),
        ],
    }
    return {k: sum(1 for f in v if f) / len(v) for k, v in scores.items()}


def classify_structure(problem: ProblemSpecification) -> tuple[str, float]:
    """Return ``(canonical_class, confidence)`` from structural features only."""
    scores = _classification_scores(problem)
    best = max(CANONICAL_CLASSES, key=lambda c: (scores[c], -CANONICAL_CLASSES.index(c)))
    if scores[best] < 2.0 / 3.0 - 1e-9:
        raise ValueError("problem structure matches no canonical class")
    return best, float(scores[best])


@dataclass
class _Analysis:
    nodes: dict[str, tuple]
    edges: list[tuple[str, str, str, bool]]
    items: list[tuple[str, str, tuple[str, ...]]]  # (surface, kind, vars)
    invariants: dict[str, Any]


def _sense(objective: str) -> str:
    o = str(objective).lower()
    if "max" in o:
        return "maximize"
    if "min" in o:
        return "minimize"
    return "other"


def _analyze(p: ProblemSpecification, cls: str) -> _Analysis:
    pay = p.payload
    nodes: dict[str, tuple] = {}
    edges: list[tuple[str, str, str, bool]] = []
    items: list[tuple[str, str, tuple[str, ...]]] = []
    inv: dict[str, Any] = {}
    ents = list(p.entities)
    if cls == _CSP:
        doms = pay.get("domains") if isinstance(pay.get("domains"), dict) else {}
        unary: dict[str, int] = {}
        kinds: set[str] = set()
        for i, c in enumerate(p.constraints):
            t = c.get("type")
            kinds.add(str(t))
            vs = tuple(c["vars"]) if _is_list(c.get("vars")) else ((c["var"],) if "var" in c else ())
            items.append((str(c.get("id", f"{t}#{i}")), str(t), vs))
            if t == "unary" and vs:
                unary[vs[0]] = unary.get(vs[0], 0) + 1
            elif t in ("not_equal", "all_different"):
                for a, b in itertools.combinations(vs, 2):
                    edges.append((a, b, "ne", False))
            elif t == "capacity":
                for a, b in itertools.combinations(vs, 2):
                    edges.append((a, b, f"cap{c.get('limit')}", False))
            elif t == "binary" and len(vs) == 2:
                edges.append((vs[0], vs[1], "bin", True))
        for v in ents:
            d = doms.get(v)
            nodes[v] = ("var", len(d) if _is_list(d) else -1, unary.get(v, 0))
        sizes = [len(doms[v]) for v in ents if v in doms and _is_list(doms[v])]
        inv.update(
            finite_nonempty_domains=bool(ents)
            and all(v in doms and _is_list(doms[v]) and len(doms[v]) > 0 for v in ents),
            n_variables=len(ents),
            n_constraints=len(p.constraints),
            max_domain_size=max(sizes) if sizes else 0,
            constraint_kinds=sorted(kinds),
        )
    elif cls in (_DAG, _FLOW, _MATCH):
        rels = p.relations
        if cls == _DAG:
            s, t = pay.get("source"), pay.get("target")
            for v in ents:
                nodes[v] = ("node", v == s, v == t)
        elif cls == _FLOW:
            bal = pay.get("balance") if isinstance(pay.get("balance"), dict) else {}
            s, t = pay.get("source"), pay.get("target")
            for v in ents:
                b = bal.get(v, 0)
                sign = 0 if not _num(b) or b == 0 else (1 if b > 0 else -1)
                nodes[v] = ("node", sign, v == s, v == t)
        else:
            left, right = set(pay.get("left", [])), set(pay.get("right", []))
            for v in ents:
                nodes[v] = ("left" if v in left else "right" if v in right else "other",)
        for i, r in enumerate(rels):
            edges.append((r["src"], r["dst"], "arc", cls != _MATCH))
            items.append((f"{r['src']}->{r['dst']}", "edge", (r["src"], r["dst"])))
        if cls == _DAG:
            valid_edges = [(u, v) for u, v, _, _ in edges if u in nodes and v in nodes]
            acyclic = _topo_order(list(nodes), valid_edges) is not None
            reach = _reachable(pay.get("source"), valid_edges)
            inv.update(
                acyclic=acyclic,
                n_nodes=len(ents),
                n_edges=len(rels),
                objective_sense=_sense(p.objective),
                target_reachable=pay.get("target") in reach,
            )
        elif cls == _FLOW:
            caps = [r.get("capacity") for r in rels]
            bal = pay.get("balance") if isinstance(pay.get("balance"), dict) else {}
            total = sum(v for v in bal.values() if _num(v))
            inv.update(
                balanced=abs(total) <= _TOL and all(_num(v) for v in bal.values()),
                nonneg_capacities=all(_num(c) and c >= 0 for c in caps),
                n_nodes=len(ents),
                n_arcs=len(rels),
                mode="max_flow" if _sense_flow_max(p) else "feasible",
            )
        else:
            left, right = list(pay.get("left", [])), list(pay.get("right", []))
            inv.update(
                bipartite_structure=_bipartite_ok(p),
                n_left=len(left),
                n_right=len(right),
                n_edges=len(rels),
                objective_sense=_sense(p.objective),
            )
    else:  # fixed point
        seed = set(pay.get("seed", []))
        for v in ents:
            nodes[v] = ("elem", v in seed)
        for i, r in enumerate(p.relations):
            rid = f"\0rule#{i}"
            prem = list(r.get("premises", []))
            nodes[rid] = ("rule", len(prem))
            for q in prem:
                edges.append((q, rid, "premise", True))
            edges.append((rid, r.get("conclusion"), "conclusion", True))
            items.append((f"{'&'.join(map(str, prem))}=>{r.get('conclusion')}", "rule", tuple(prem) + (r.get("conclusion"),)))
        inv.update(
            monotone=_monotone_ok(p),
            n_elements=len(ents),
            n_rules=len(p.relations),
            n_seed=len(seed),
        )
    return _Analysis(nodes, edges, items, inv)


def _sense_flow_max(p: ProblemSpecification) -> bool:
    return "max_flow" in str(p.objective).lower() and "source" in p.payload and "target" in p.payload


def _reachable(start: Any, edges: Sequence[tuple[str, str]]) -> set[str]:
    adj: dict[str, list[str]] = {}
    for u, v in edges:
        adj.setdefault(u, []).append(v)
    seen: set[str] = set()
    stack = [start]
    while stack:
        u = stack.pop()
        if u in seen:
            continue
        seen.add(u)
        stack.extend(adj.get(u, []))
    return seen


def _bipartite_ok(p: ProblemSpecification) -> bool:
    pay = p.payload
    if not (_is_list(pay.get("left")) and _is_list(pay.get("right"))):
        return False
    left, right = list(pay["left"]), list(pay["right"])
    ls, rs = set(left), set(right)
    if ls & rs or len(ls) != len(left) or len(rs) != len(right):
        return False
    if set(p.entities) != ls | rs or len(p.entities) != len(ls | rs):
        return False
    seen: set[tuple[str, str]] = set()
    for r in p.relations:
        if not isinstance(r, dict) or r.get("src") not in ls or r.get("dst") not in rs:
            return False  # intra-partition edge, self loop or unknown endpoint
        key = (r["src"], r["dst"])
        if key in seen:
            return False
        seen.add(key)
    return True


def _monotone_ok(p: ProblemSpecification) -> bool:
    universe = set(p.entities)
    if not _is_list(p.payload.get("seed")) or not set(p.payload["seed"]) <= universe:
        return False
    for r in p.relations:
        if not isinstance(r, dict) or not _is_list(r.get("premises")):
            return False
        if r.get("negated_premises") or r.get("retracts"):
            return False
        if r.get("conclusion") not in universe or not set(r["premises"]) <= universe:
            return False
    return True


def _wl_colors(a: _Analysis, rounds: int = 3) -> dict[str, str]:
    color = {n: _h(repr(lbl)) for n, lbl in a.nodes.items()}
    for _ in range(rounds):
        nbrs: dict[str, list] = {n: [] for n in a.nodes}
        for u, v, label, directed in a.edges:
            if u not in a.nodes or v not in a.nodes:
                continue
            if directed:
                nbrs[u].append(("o", label, color[v]))
                nbrs[v].append(("i", label, color[u]))
            else:
                nbrs[u].append(("u", label, color[v]))
                nbrs[v].append(("u", label, color[u]))
        color = {n: _h(color[n] + repr(sorted(nbrs[n]))) for n in a.nodes}
    return color


class IsomorphismDetector:
    """Extract canonical schemas and detect cross-domain isomorphism."""

    def extract_schema(self, problem: ProblemSpecification) -> StructuralSchema:
        cls, conf = classify_structure(problem)
        a = _analyze(problem, cls)
        color = _wl_colors(a)
        ranked = sorted(a.nodes, key=lambda n: (a.nodes[n][0], color[n], n))
        counters: dict[str, int] = {}
        role_of: dict[str, str] = {}
        for n in ranked:
            kind = a.nodes[n][0]
            role_of[n] = f"{kind}:{counters.get(kind, 0)}"
            counters[kind] = counters.get(kind, 0) + 1
        bindings = [
            StructuralBinding(role_of[n], n, "variable") for n in ranked if a.nodes[n][0] != "rule"
        ]

        def ckey(item: tuple[str, str, tuple[str, ...]]) -> tuple:
            return (item[1], sorted(role_of.get(v, "?") for v in item[2]), item[0])

        for i, item in enumerate(sorted(a.items, key=ckey)):
            bindings.append(StructuralBinding(f"constraint:{i}", item[0], "constraint"))
        bindings.append(StructuralBinding("objective:0", str(problem.objective), "objective"))
        hist: dict[str, int] = {}
        for n, c in color.items():
            hist[c] = hist.get(c, 0) + 1
        invariants = dict(a.invariants)
        invariants["wl_histogram"] = dict(sorted(hist.items()))
        sig_src = json.dumps({"class": cls, "inv": invariants}, sort_keys=True, default=str)
        return StructuralSchema(
            canonical_class=cls,
            bindings=bindings,
            invariants=invariants,
            preconditions=list(CLASS_PRECONDITIONS[cls]),
            confidence=conf,
            signature_hash=hashlib.sha256(sig_src.encode("utf-8")).hexdigest(),
            extracted_at_et=et_now_iso(),
        )

    def detect(self, source: ProblemSpecification, target: ProblemSpecification) -> IsomorphismResult:
        s, t = self.extract_schema(source), self.extract_schema(target)
        keys = (set(s.invariants) | set(t.invariants)) - {"wl_histogram"}
        shared: list[str] = []
        mismatched: list[str] = []
        sims: list[float] = []
        for k in sorted(keys):
            a, b = s.invariants.get(k), t.invariants.get(k)
            if k in s.invariants and k in t.invariants and a == b:
                shared.append(k)
                sims.append(1.0)
            else:
                mismatched.append(k)
                if (
                    k in s.invariants
                    and k in t.invariants
                    and isinstance(a, int)
                    and isinstance(b, int)
                    and not isinstance(a, bool)
                    and not isinstance(b, bool)
                    and max(a, b) > 0
                ):
                    sims.append(min(a, b) / max(a, b))
                else:
                    sims.append(0.0)
        inv_sim = float(np.mean(sims)) if sims else 0.0
        ha, hb = s.invariants["wl_histogram"], t.invariants["wl_histogram"]
        overlap = sum(min(ha[c], hb.get(c, 0)) for c in ha)
        denom = max(sum(ha.values()), sum(hb.values()))
        wl_sim = overlap / denom if denom else 0.0
        similarity = float(min(1.0, max(0.0, 0.5 * inv_sim + 0.5 * wl_sim)))
        same_class = s.canonical_class == t.canonical_class
        defining = _DEFINING_INVARIANTS[s.canonical_class] if same_class else ()
        defining_ok = same_class and all(
            s.invariants.get(k) is True and t.invariants.get(k) is True for k in defining
        )
        sym: dict[str, str] = {}
        if same_class:
            t_roles = {b.canonical_role: b.surface_symbol for b in t.bindings if b.role_type == "variable"}
            for b in s.bindings:
                if b.role_type == "variable" and b.canonical_role in t_roles:
                    sym[b.surface_symbol] = t_roles[b.canonical_role]
        return IsomorphismResult(
            source_id=source.problem_id,
            target_id=target.problem_id,
            isomorphic=bool(defining_ok),
            canonical_class=s.canonical_class if same_class else f"{s.canonical_class}|{t.canonical_class}",
            structural_similarity=similarity,
            symbol_map=sym,
            shared_invariants=shared,
            mismatched_invariants=mismatched,
            verified_at_et=et_now_iso(),
            identical_structure=bool(same_class and s.signature_hash == t.signature_hash),
        )


# ---------------------------------------------------------------------------
# Preconditions
# ---------------------------------------------------------------------------


def _csp_wellformed(p: ProblemSpecification) -> bool:
    doms = p.payload.get("domains")
    if not isinstance(doms, dict):
        return False
    ents = set(p.entities)
    if len(ents) != len(p.entities):
        return False  # duplicate variable names (consistent with graph/bipartite checks)
    for i, c in enumerate(p.constraints):
        if not isinstance(c, dict):
            return False
        t = c.get("type")
        if t == "unary":
            if c.get("var") not in ents or not _is_list(c.get("allowed")):
                return False
        elif t == "binary":
            vs = c.get("vars")
            if not (_is_list(vs) and len(vs) == 2 and set(vs) <= ents and _is_list(c.get("allowed_pairs"))):
                return False
            if not all(_is_list(q) and len(q) == 2 for q in c["allowed_pairs"]):
                return False
        elif t in ("not_equal", "all_different", "capacity"):
            vs = c.get("vars")
            if not (_is_list(vs) and len(vs) >= 2 and set(vs) <= ents):
                return False
            if t == "not_equal" and len(vs) != 2:
                return False
            if t == "capacity":
                lim = c.get("limit")
                if not (isinstance(lim, int) and not isinstance(lim, bool) and lim >= 0):
                    return False
        else:
            return False
    return True


def _graph_wellformed(p: ProblemSpecification, need_weight: str | None) -> bool:
    ents = set(p.entities)
    if len(ents) != len(p.entities):
        return False
    for r in p.relations:
        if not (isinstance(r, dict) and r.get("src") in ents and r.get("dst") in ents):
            return False
        if need_weight is not None and need_weight not in r:
            return False
    return True


class AnalogyTransferEngine:
    """Canonical solvers, independent verifiers and fail-closed transfer."""

    def __init__(self) -> None:
        self.detector = IsomorphismDetector()

    # -- preconditions ------------------------------------------------------
    def check_preconditions(
        self, problem: ProblemSpecification, canonical_class: str | None = None
    ) -> PreconditionReport:
        cls = canonical_class
        if cls is None:
            cls, _ = classify_structure(problem)
        if cls not in CANONICAL_CLASSES:
            raise ValueError(f"unknown canonical class {cls!r}")
        failed: list[str] = []
        pay = problem.payload
        if cls == _CSP:
            doms = pay.get("domains")
            good = isinstance(doms, dict) and bool(problem.entities)
            if good:
                for v in problem.entities:
                    d = doms.get(v)
                    if not _is_list(d) or len(d) == 0:
                        good = False
                    elif any(isinstance(x, float) and not math.isfinite(x) for x in d):
                        good = False
            if not good:
                failed.append("non_empty_finite_domains_required")
            if not _csp_wellformed(problem):
                failed.append("well_formed_constraints_required")
        elif cls == _DAG:
            if not _graph_wellformed(problem, "weight") or pay.get("source") not in problem.entities or pay.get("target") not in problem.entities:
                failed.append("well_formed_graph_required")
            else:
                if not all(_num(r["weight"]) for r in problem.relations):
                    failed.append("finite_weights_required")
                edges = _edge_list(problem)
                if len(set(edges)) != len(edges):
                    failed.append("simple_edges_required")
                if _topo_order(problem.entities, edges) is None:
                    failed.append("acyclic_graph_required")
        elif cls == _FLOW:
            ents = set(problem.entities)
            bal = pay.get("balance", {})
            ok_graph = _graph_wellformed(problem, "capacity") and isinstance(bal, dict) and set(bal) <= ents
            if _sense_flow_max(problem) or "source" in pay or "target" in pay:
                ok_graph = ok_graph and pay.get("source") in ents and pay.get("target") in ents and pay.get("source") != pay.get("target")
            if not ok_graph:
                failed.append("well_formed_graph_required")
            else:
                if not all(_num(r["capacity"]) and r["capacity"] >= 0 for r in problem.relations):
                    failed.append("non_negative_capacities_required")
                if not all(_num(v) for v in bal.values()) or abs(sum(bal.values())) > _TOL:
                    failed.append("conservation_balance_required")
        elif cls == _MATCH:
            if not _bipartite_ok(problem):
                failed.append("bipartite_structure_required")
            elif not all(_num(r.get("weight")) for r in problem.relations):
                failed.append("finite_weights_required")
        else:
            if not _monotone_ok(problem):
                failed.append("monotone_operator_required")
        return PreconditionReport(cls, not failed, failed)

    # -- dispatch -----------------------------------------------------------
    def solve(self, problem: ProblemSpecification, canonical_class: str | None = None) -> dict[str, Any] | None:
        cls = canonical_class or classify_structure(problem)[0]
        rep = self.check_preconditions(problem, cls)
        if not rep.ok:
            raise ValueError(f"preconditions failed: {rep.failed}")
        return {
            _CSP: self._solve_csp,
            _DAG: self._solve_dag,
            _FLOW: self._solve_flow,
            _MATCH: self._solve_matching,
            _FP: self._solve_fixed_point,
        }[cls](problem)

    def verify(
        self, problem: ProblemSpecification, solution: Any, canonical_class: str | None = None
    ) -> VerificationResult:
        try:
            cls = canonical_class or classify_structure(problem)[0]
            rep = self.check_preconditions(problem, cls)
            if not rep.ok:
                return VerificationResult(False, [f"precondition:{x}" for x in rep.failed])
            if not isinstance(solution, dict):
                return VerificationResult(False, ["solution_not_a_mapping"])
            fn = {
                _CSP: self._verify_csp,
                _DAG: self._verify_dag,
                _FLOW: self._verify_flow,
                _MATCH: self._verify_matching,
                _FP: self._verify_fixed_point,
            }[cls]
            reasons = fn(problem, solution)
        except (KeyError, TypeError, ValueError) as exc:
            return VerificationResult(False, [f"malformed:{type(exc).__name__}"])
        return VerificationResult(not reasons, reasons)

    # -- CSP ----------------------------------------------------------------
    @staticmethod
    def _csp_partial_ok(c: dict[str, Any], asg: dict[str, Any]) -> bool:
        t = c["type"]
        if t == "unary":
            v = c["var"]
            return v not in asg or asg[v] in c["allowed"]
        if t == "binary":
            a, b = c["vars"]
            if a in asg and b in asg:
                return [asg[a], asg[b]] in [list(q) for q in c["allowed_pairs"]]
            return True
        vals = [asg[v] for v in c["vars"] if v in asg]
        if t == "not_equal":
            return not (len(vals) == 2 and vals[0] == vals[1])
        if t == "all_different":
            return len(vals) == len(set(vals))
        if t == "capacity":
            counts: dict[Any, int] = {}
            for x in vals:
                counts[x] = counts.get(x, 0) + 1
            return all(n <= c["limit"] for n in counts.values())
        return False

    def _solve_csp(self, p: ProblemSpecification) -> dict[str, Any] | None:
        doms = {v: list(p.payload["domains"][v]) for v in p.entities}
        by_var: dict[str, list[dict[str, Any]]] = {v: [] for v in p.entities}
        for c in p.constraints:
            for v in ([c["var"]] if c["type"] == "unary" else c["vars"]):
                by_var[v].append(c)
        asg: dict[str, Any] = {}

        def consistent(v: str, val: Any) -> bool:
            asg[v] = val
            ok = all(self._csp_partial_ok(c, asg) for c in by_var[v])
            del asg[v]
            return ok

        def search() -> bool:
            unassigned = [v for v in p.entities if v not in asg]
            if not unassigned:
                return True
            options = {v: [x for x in doms[v] if consistent(v, x)] for v in unassigned}
            var = min(unassigned, key=lambda v: (len(options[v]), p.entities.index(v)))
            for val in options[var]:
                asg[var] = val
                if search():
                    return True
                del asg[var]
            return False

        return {"assignment": dict(asg)} if search() else None

    def _verify_csp(self, p: ProblemSpecification, sol: dict[str, Any]) -> list[str]:
        asg = sol.get("assignment")
        if not isinstance(asg, dict):
            return ["assignment_missing"]
        reasons: list[str] = []
        if set(asg) != set(p.entities):
            reasons.append("assignment_variables_mismatch")
            return reasons
        for v in p.entities:
            if asg[v] not in p.payload["domains"][v]:
                reasons.append(f"domain_violation:{v}")
        for i, c in enumerate(p.constraints):
            t = c["type"]
            if t == "unary":
                bad = asg[c["var"]] not in c["allowed"]
            elif t == "binary":
                pair = (asg[c["vars"][0]], asg[c["vars"][1]])
                bad = not any((q[0], q[1]) == pair for q in c["allowed_pairs"])
            elif t == "not_equal":
                bad = asg[c["vars"][0]] == asg[c["vars"][1]]
            elif t == "all_different":
                vals = [asg[v] for v in c["vars"]]
                bad = any(vals[i] == vals[j] for i in range(len(vals)) for j in range(i + 1, len(vals)))
            else:  # capacity
                vals = [asg[v] for v in c["vars"]]
                bad = any(vals.count(x) > c["limit"] for x in set(vals))
            if bad:
                reasons.append(f"constraint_violation:{c.get('id', f'{t}#{i}')}")
        return reasons

    # -- weighted DAG -------------------------------------------------------
    def _solve_dag(self, p: ProblemSpecification) -> dict[str, Any] | None:
        maximize = _sense(p.objective) == "maximize"
        src, dst = p.payload["source"], p.payload["target"]
        order = _topo_order(p.entities, _edge_list(p))
        assert order is not None
        adj: dict[str, list[tuple[str, float]]] = {n: [] for n in p.entities}
        for r in p.relations:
            adj[r["src"]].append((r["dst"], r["weight"]))
        best: dict[str, float] = {src: 0}
        pred: dict[str, str] = {}
        for u in order:
            if u not in best:
                continue
            for v, w in adj[u]:
                cand = best[u] + w
                if v not in best or (cand > best[v] if maximize else cand < best[v]):
                    best[v], pred[v] = cand, u
        if dst not in best:
            return None
        path = [dst]
        while path[-1] != src:
            path.append(pred[path[-1]])
        path.reverse()
        return {"path": path, "cost": best[dst]}

    def _verify_dag(self, p: ProblemSpecification, sol: dict[str, Any]) -> list[str]:
        path, cost = sol.get("path"), sol.get("cost")
        if not _is_list(path) or not path or not _num(cost):
            return ["path_or_cost_missing"]
        w = {(r["src"], r["dst"]): r["weight"] for r in p.relations}
        src, dst = p.payload["source"], p.payload["target"]
        reasons: list[str] = []
        if path[0] != src or path[-1] != dst:
            reasons.append("path_endpoints_invalid")
        if len(set(path)) != len(path):
            reasons.append("path_repeats_node")
        total = 0.0
        for a, b in zip(path, path[1:]):
            if (a, b) not in w:
                reasons.append(f"missing_edge:{a}->{b}")
                return reasons
            total += w[(a, b)]
        if reasons:
            return reasons
        if abs(total - cost) > _TOL:
            reasons.append("cost_mismatch")
        maximize = _sense(p.objective) == "maximize"
        inf = float("inf")
        dist = {n: (-inf if maximize else inf) for n in p.entities}
        dist[src] = 0.0
        for _ in range(len(p.entities)):  # Bellman-Ford style relaxation
            changed = False
            for (a, b), wt in w.items():
                if math.isinf(dist[a]):
                    continue
                cand = dist[a] + wt
                if (cand > dist[b]) if maximize else (cand < dist[b]):
                    dist[b], changed = cand, True
            if not changed:
                break
        if abs(dist[dst] - total) > _TOL:
            reasons.append("path_not_optimal")
        return reasons

    # -- conservation flow --------------------------------------------------
    @staticmethod
    def _edmonds_karp(n: int, arcs: list[tuple[int, int, float]], s: int, t: int) -> tuple[float, list[float]]:
        """Edmonds-Karp max-flow: shortest (BFS) augmenting paths on the residual graph."""
        graph: list[list[int]] = [[] for _ in range(n)]
        to: list[int] = []
        cap: list[float] = []
        for u, v, c in arcs:
            graph[u].append(len(to)); to.append(v); cap.append(float(c))
            graph[v].append(len(to)); to.append(u); cap.append(0.0)
        value = 0.0
        while True:
            prev: dict[int, int] = {s: -1}
            queue = deque([s])
            while queue and t not in prev:
                u = queue.popleft()
                for e in graph[u]:
                    if cap[e] > 1e-12 and to[e] not in prev:
                        prev[to[e]] = e
                        queue.append(to[e])
            if t not in prev:
                break
            push = float("inf")
            v = t
            while v != s:
                e = prev[v]
                push = min(push, cap[e])
                v = to[e ^ 1]
            v = t
            while v != s:
                e = prev[v]
                cap[e] -= push
                cap[e ^ 1] += push
                v = to[e ^ 1]
            value += push
        flows = [cap[2 * i + 1] for i in range(len(arcs))]
        return value, flows

    def _solve_flow(self, p: ProblemSpecification) -> dict[str, Any] | None:
        idx = {v: i for i, v in enumerate(p.entities)}
        n = len(idx)
        arcs = [(idx[r["src"]], idx[r["dst"]], r["capacity"]) for r in p.relations]
        if _sense_flow_max(p):
            value, flows = self._edmonds_karp(n, arcs, idx[p.payload["source"]], idx[p.payload["target"]])
            return {"flows": [_clean(f) for f in flows], "value": _clean(value)}
        bal = p.payload.get("balance", {})
        ss, tt = n, n + 1
        extra: list[tuple[int, int, float]] = []
        need = 0.0
        for v, d in bal.items():
            if d < 0:
                extra.append((ss, idx[v], -d))
            elif d > 0:
                extra.append((idx[v], tt, d))
                need += d
        value, flows = self._edmonds_karp(n + 2, arcs + extra, ss, tt)
        if abs(value - need) > 1e-7:
            return None
        return {"flows": [_clean(f) for f in flows[: len(arcs)]], "value": _clean(need)}

    def _verify_flow(self, p: ProblemSpecification, sol: dict[str, Any]) -> list[str]:
        flows = sol.get("flows")
        if not _is_list(flows) or len(flows) != len(p.relations) or not all(_num(f) for f in flows):
            return ["flows_malformed"]
        max_flow = _sense_flow_max(p)
        value = sol.get("value")
        # IEEE-754: every comparison with NaN is False, so an absent/NaN value would
        # silently pass `abs(x - value) > tol`.  Require a finite non-bool number first.
        if max_flow and not _num(value):
            return ["flow_value_missing_or_malformed"]
        if not max_flow and "value" in sol and not _num(value):
            return ["flow_value_missing_or_malformed"]
        reasons: list[str] = []
        net = {v: 0.0 for v in p.entities}  # inflow - outflow
        for f, r in zip(flows, p.relations):
            if f < -_TOL:
                reasons.append("negative_flow")
            if f > r["capacity"] + _TOL:
                reasons.append("capacity_exceeded")
            net[r["dst"]] += f
            net[r["src"]] -= f
        if reasons:
            return sorted(set(reasons))
        if _sense_flow_max(p):
            s, t = p.payload["source"], p.payload["target"]
            for v in p.entities:
                if v not in (s, t) and abs(net[v]) > 1e-7:
                    reasons.append(f"kirchhoff_violation:{v}")
            if abs(net[t] - value) > 1e-7 or abs(net[s] + net[t]) > 1e-7:
                reasons.append("flow_value_mismatch")
            # optimality: no augmenting path in the residual graph
            seen = {s}
            queue = deque([s])
            while queue:
                u = queue.popleft()
                for f, r in zip(flows, p.relations):
                    if r["src"] == u and r["capacity"] - f > 1e-9 and r["dst"] not in seen:
                        seen.add(r["dst"]); queue.append(r["dst"])
                    if r["dst"] == u and f > 1e-9 and r["src"] not in seen:
                        seen.add(r["src"]); queue.append(r["src"])
            if t in seen:
                reasons.append("flow_not_maximum")
        else:
            bal = p.payload.get("balance", {})
            for v in p.entities:
                if abs(net[v] - bal.get(v, 0)) > 1e-7:
                    reasons.append(f"kirchhoff_violation:{v}")
            if "value" in sol:  # optional here, but if supplied it must be the demand served
                need = sum(d for d in bal.values() if d > 0)
                if abs(value - need) > 1e-7:
                    reasons.append("flow_value_mismatch")
        return reasons

    # -- bipartite matching -------------------------------------------------
    def _solve_matching(self, p: ProblemSpecification) -> dict[str, Any] | None:
        left, right = list(p.payload["left"]), list(p.payload["right"])
        w = {(r["src"], r["dst"]): r["weight"] for r in p.relations}
        maximize = _sense(p.objective) != "minimize"
        swap = len(left) > len(right)
        rows, cols = (right, left) if swap else (left, right)
        col_idx = {c: i for i, c in enumerate(cols)}
        cell: dict[tuple[int, int], float] = {}
        for ri, rname in enumerate(rows):
            for cname in cols:
                key = (cname, rname) if swap else (rname, cname)
                if key in w:
                    cell[(ri, col_idx[cname])] = w[key]
        memo: dict[tuple[int, int], tuple[float, tuple]] = {}
        bad = float("-inf") if maximize else float("inf")

        def go(i: int, used: int) -> tuple[float, tuple]:
            if i == len(rows):
                return 0.0, ()
            key = (i, used)
            if key in memo:
                return memo[key]
            best_v, best_pairs = bad, ()
            if maximize:  # a row may stay unmatched
                v0, p0 = go(i + 1, used)
                best_v, best_pairs = v0, p0
            for ci in range(len(cols)):
                if used >> ci & 1 or (i, ci) not in cell:
                    continue
                v1, p1 = go(i + 1, used | (1 << ci))
                if v1 == bad:
                    continue
                cand = v1 + cell[(i, ci)]
                if best_v == bad or (cand > best_v if maximize else cand < best_v):
                    best_v, best_pairs = cand, ((i, ci),) + p1
            memo[key] = (best_v, best_pairs)
            return memo[key]

        total, pairs = go(0, 0)
        if total == bad:
            return None
        out = []
        for ri, ci in pairs:
            a, b = rows[ri], cols[ci]
            out.append([b, a] if swap else [a, b])
        out.sort()
        return {"pairs": out, "total_weight": _clean(total)}

    def _verify_matching(self, p: ProblemSpecification, sol: dict[str, Any]) -> list[str]:
        pairs, total = sol.get("pairs"), sol.get("total_weight")
        if not _is_list(pairs) or not _num(total) or not all(_is_list(q) and len(q) == 2 for q in pairs):
            return ["pairs_malformed"]
        left, right = set(p.payload["left"]), set(p.payload["right"])
        w = {(r["src"], r["dst"]): r["weight"] for r in p.relations}
        reasons: list[str] = []
        ls = [q[0] for q in pairs]
        rs = [q[1] for q in pairs]
        if not set(ls) <= left or not set(rs) <= right:
            return ["partition_violation"]
        if len(set(ls)) != len(ls) or len(set(rs)) != len(rs):
            reasons.append("not_one_to_one")
        if any((a, b) not in w for a, b in pairs):
            return reasons + ["invalid_edge"]
        got = sum(w[(a, b)] for a, b in pairs)
        if abs(got - total) > _TOL:
            reasons.append("weight_mismatch")
        if reasons:
            return reasons
        maximize = _sense(p.objective) != "minimize"
        must = 0 if maximize else min(len(left), len(right))
        if len(pairs) < must:
            return ["not_saturating_smaller_side"]
        best = self._enumerate_matching(sorted(left), w, right, maximize, must)
        if best is None or abs(best - got) > _TOL:
            reasons.append("matching_not_optimal")
        return reasons

    @staticmethod
    def _enumerate_matching(
        left: list[str], w: dict[tuple[str, str], float], right: set[str], maximize: bool, must: int
    ) -> float | None:
        adj = {a: [(b, x) for (aa, b), x in w.items() if aa == a] for a in left}
        best: list[float | None] = [None]

        def rec(i: int, used: frozenset, acc: float, count: int) -> None:
            if count + (len(left) - i) < must:
                return
            if i == len(left):
                if count >= must and (best[0] is None or (acc > best[0] if maximize else acc < best[0])):
                    best[0] = acc
                return
            rec(i + 1, used, acc, count)
            for b, x in adj[left[i]]:
                if b not in used:
                    rec(i + 1, used | {b}, acc + x, count + 1)

        rec(0, frozenset(), 0.0, 0)
        return best[0]

    # -- monotone fixed point -----------------------------------------------
    def _solve_fixed_point(self, p: ProblemSpecification) -> dict[str, Any] | None:
        current = set(p.payload["seed"])
        changed = True
        while changed:  # Kleene iteration from the seed
            changed = False
            for r in p.relations:
                if r["conclusion"] not in current and set(r["premises"]) <= current:
                    current.add(r["conclusion"])
                    changed = True
        return {"closure": sorted(current, key=str)}

    def _verify_fixed_point(self, p: ProblemSpecification, sol: dict[str, Any]) -> list[str]:
        closure = sol.get("closure")
        if not _is_list(closure):
            return ["closure_missing"]
        cset = set(closure)
        reasons: list[str] = []
        if not cset <= set(p.entities):
            return ["closure_outside_universe"]
        if not set(p.payload["seed"]) <= cset:
            reasons.append("seed_not_contained")
        for r in p.relations:
            if set(r["premises"]) <= cset and r["conclusion"] not in cset:
                reasons.append("not_closed_under_rules")
                break
        # minimality: worklist derivation using per-rule unmet-premise counters
        remaining = [len(set(r["premises"])) for r in p.relations]
        watchers: dict[str, list[int]] = {}
        for i, r in enumerate(p.relations):
            for q in set(r["premises"]):
                watchers.setdefault(q, []).append(i)
        derived: set[str] = set()
        work = deque(p.payload["seed"])
        fire = [i for i, c in enumerate(remaining) if c == 0]
        for i in fire:
            work.append(p.relations[i]["conclusion"])
        while work:
            x = work.popleft()
            if x in derived:
                continue
            derived.add(x)
            for i in watchers.get(x, []):
                remaining[i] -= 1
                if remaining[i] == 0:
                    work.append(p.relations[i]["conclusion"])
        if derived != cset:
            reasons.append("closure_not_minimal")
        return reasons

    # -- transfer -----------------------------------------------------------
    def transfer(
        self,
        source_problem: ProblemSpecification,
        source_solution: dict[str, Any],
        target_problem: ProblemSpecification,
    ) -> TransferResult:
        def fail(reason: str, **kw: Any) -> TransferResult:
            base = dict(
                source_id=source_problem.problem_id,
                target_id=target_problem.problem_id,
                source_class=None,
                target_class=None,
                transferred=False,
                reason=reason,
                source_verified=False,
                class_match=False,
                preconditions_ok=False,
                failed_preconditions=[],
                target_solution=None,
                target_verified=False,
                symbol_map={},
                verified_at_et=et_now_iso(),
            )
            base.update(kw)
            return TransferResult(**base)

        try:
            s_cls, _ = classify_structure(source_problem)
            t_cls, _ = classify_structure(target_problem)
        except ValueError:
            return fail("unclassifiable_structure")
        sv = self.verify(source_problem, source_solution, s_cls)
        if not sv.valid:
            return fail("source_solution_failed_verification", source_class=s_cls, target_class=t_cls)
        if s_cls != t_cls:
            return fail("canonical_class_mismatch", source_class=s_cls, target_class=t_cls, source_verified=True)
        rep = self.check_preconditions(target_problem, t_cls)
        if not rep.ok:
            return fail(
                "target_precondition_failed:" + ",".join(rep.failed),
                source_class=s_cls, target_class=t_cls, source_verified=True,
                class_match=True, failed_preconditions=list(rep.failed),
            )
        solution = self.solve(target_problem, t_cls)
        if solution is None:
            return fail(
                "target_infeasible", source_class=s_cls, target_class=t_cls,
                source_verified=True, class_match=True, preconditions_ok=True,
            )
        tv = self.verify(target_problem, solution, t_cls)
        iso = self.detector.detect(source_problem, target_problem)
        return TransferResult(
            source_id=source_problem.problem_id,
            target_id=target_problem.problem_id,
            source_class=s_cls,
            target_class=t_cls,
            transferred=tv.valid,
            reason="ok" if tv.valid else "target_solution_failed_verification",
            source_verified=True,
            class_match=True,
            preconditions_ok=True,
            failed_preconditions=[],
            target_solution=solution if tv.valid else None,
            target_verified=tv.valid,
            symbol_map=iso.symbol_map,
            verified_at_et=et_now_iso(),
        )


def _clean(x: float) -> float | int:
    r = round(float(x))
    return int(r) if abs(float(x) - r) < 1e-9 else float(x)


# ---------------------------------------------------------------------------
# Problem builders
# ---------------------------------------------------------------------------


def make_csp(pid: str, domain: str, title: str, domains: dict[str, list], constraints: list[dict]) -> ProblemSpecification:
    return ProblemSpecification(
        pid, domain, title, list(domains), [], constraints, "satisfy",
        {"kind": "assignment"}, {"domains": {k: list(v) for k, v in domains.items()}},
    )


def make_dag(pid: str, domain: str, title: str, edges: list[tuple[str, str, float]], source: str, target: str, objective: str) -> ProblemSpecification:
    ents: list[str] = []
    for a, b, _ in edges:
        for x in (a, b):
            if x not in ents:
                ents.append(x)
    return ProblemSpecification(
        pid, domain, title, ents,
        [{"src": a, "dst": b, "weight": w} for a, b, w in edges], [], objective,
        {"kind": "path"}, {"source": source, "target": target},
    )


def make_flow(pid: str, domain: str, title: str, arcs: list[tuple[str, str, float]], balance: dict[str, float] | None = None,
              source: str | None = None, target: str | None = None, objective: str = "feasible_flow") -> ProblemSpecification:
    ents: list[str] = []
    for a, b, _ in arcs:
        for x in (a, b):
            if x not in ents:
                ents.append(x)
    pay: dict[str, Any] = {}
    if balance is not None:
        pay["balance"] = dict(balance)
        for k in balance:
            if k not in ents:
                ents.append(k)
    if source is not None:
        pay["source"], pay["target"] = source, target
    return ProblemSpecification(
        pid, domain, title, ents,
        [{"src": a, "dst": b, "capacity": c} for a, b, c in arcs], [], objective, {"kind": "flow"}, pay,
    )


def make_matching(pid: str, domain: str, title: str, left: list[str], right: list[str], edges: list[tuple[str, str, float]], objective: str) -> ProblemSpecification:
    return ProblemSpecification(
        pid, domain, title, list(left) + list(right),
        [{"src": a, "dst": b, "weight": w} for a, b, w in edges], [], objective,
        {"kind": "matching"}, {"left": list(left), "right": list(right)},
    )


def make_fixed_point(pid: str, domain: str, title: str, universe: list[str], seed: list[str], rules: list[tuple[list[str], str]]) -> ProblemSpecification:
    return ProblemSpecification(
        pid, domain, title, list(universe),
        [{"premises": list(pr), "conclusion": c} for pr, c in rules], [], "least_fixed_point",
        {"kind": "closure"}, {"seed": list(seed)},
    )


def _pairs(rel: Any, vals: Sequence[int]) -> list[list[int]]:
    return [[a, b] for a in vals for b in vals if rel(a, b)]


# ---------------------------------------------------------------------------
# 15-task cross-domain suite
# ---------------------------------------------------------------------------


def build_isomorphism_suite_15() -> list[CrossDomainTransferTask]:
    T = CrossDomainTransferTask
    tasks: list[CrossDomainTransferTask] = []

    # --- constraint satisfaction -------------------------------------------
    emp = {v: ["mon", "tue", "wed"] for v in ("ann", "bob", "cy", "di")}
    emp_c = [
        {"type": "unary", "var": "ann", "allowed": ["tue", "wed"]},
        {"type": "not_equal", "vars": ["ann", "bob"]}, {"type": "not_equal", "vars": ["bob", "cy"]},
        {"type": "not_equal", "vars": ["cy", "di"]}, {"type": "not_equal", "vars": ["ann", "cy"]},
        {"type": "capacity", "vars": ["ann", "bob", "cy", "di"], "limit": 2},
    ]
    gpu = {v: ["g0", "g1", "g2"] for v in ("job1", "job2", "job3", "job4")}
    gpu_c = [
        {"type": "unary", "var": "job1", "allowed": ["g1", "g2"]},
        {"type": "not_equal", "vars": ["job1", "job2"]}, {"type": "not_equal", "vars": ["job2", "job3"]},
        {"type": "not_equal", "vars": ["job3", "job4"]}, {"type": "not_equal", "vars": ["job1", "job3"]},
        {"type": "capacity", "vars": ["job1", "job2", "job3", "job4"], "limit": 2},
    ]
    tasks.append(T("csp-01", _CSP, "employee scheduling -> GPU workload placement",
                   make_csp("emp-sched", "hr", "employee shift scheduling", emp, emp_c),
                   make_csp("gpu-place", "compute", "GPU workload placement", gpu, gpu_c)))

    meet = {m: [1, 2, 3, 4] for m in ("m1", "m2", "m3", "m4")}
    meet_c = [
        {"type": "all_different", "vars": ["m1", "m2", "m3", "m4"]},
        {"type": "binary", "vars": ["m1", "m2"], "allowed_pairs": _pairs(lambda a, b: a < b, [1, 2, 3, 4])},
        {"type": "unary", "var": "m3", "allowed": [1, 2]},
    ]
    cells = [f"r{r}c{c}" for r in range(4) for c in range(4)]
    sud = {c: [1, 2, 3, 4] for c in cells}
    sud_c: list[dict[str, Any]] = []
    for i in range(4):
        sud_c.append({"type": "all_different", "vars": [f"r{i}c{c}" for c in range(4)], "id": f"row{i}"})
        sud_c.append({"type": "all_different", "vars": [f"r{r}c{i}" for r in range(4)], "id": f"col{i}"})
    for br in (0, 2):
        for bc in (0, 2):
            sud_c.append({"type": "all_different", "vars": [f"r{br + a}c{bc + b}" for a in range(2) for b in range(2)], "id": f"box{br}{bc}"})
    for cell, val in (("r0c0", 1), ("r1c2", 3), ("r2c1", 4), ("r3c3", 2)):
        sud_c.append({"type": "unary", "var": cell, "allowed": [val], "id": f"given-{cell}"})
    tasks.append(T("csp-02", _CSP, "meeting scheduling -> Sudoku mini-grid",
                   make_csp("meet-sched", "calendar", "meeting slot scheduling", meet, meet_c),
                   make_csp("sudoku-4x4", "puzzle", "4x4 Sudoku mini-grid", sud, sud_c)))

    pkgs = {"libA": [1, 2, 3], "libB": [1, 2, 3], "libC": [1, 2, 3], "app": [1, 2]}
    pkg_c = [
        {"type": "binary", "vars": ["libA", "libB"], "allowed_pairs": _pairs(lambda a, b: a <= b, [1, 2, 3])},
        {"type": "binary", "vars": ["libB", "libC"], "allowed_pairs": _pairs(lambda a, b: a != b, [1, 2, 3])},
        {"type": "unary", "var": "libC", "allowed": [1, 2]},
        {"type": "binary", "vars": ["app", "libA"], "allowed_pairs": _pairs(lambda a, b: a + b >= 3, [1, 2, 3])},
    ]
    exams = {e: ["s1", "s2", "s3"] for e in ("math", "physics", "art", "history", "music")}
    exam_c = [
        {"type": "not_equal", "vars": ["math", "physics"]}, {"type": "not_equal", "vars": ["physics", "art"]},
        {"type": "not_equal", "vars": ["art", "history"]}, {"type": "not_equal", "vars": ["math", "art"]},
        {"type": "capacity", "vars": ["math", "physics", "art", "history", "music"], "limit": 2},
        {"type": "unary", "var": "music", "allowed": ["s3"]},
    ]
    tasks.append(T("csp-03", _CSP, "software dependency resolution -> exam scheduling",
                   make_csp("dep-resolve", "software", "dependency version resolution", pkgs, pkg_c),
                   make_csp("exam-sched", "education", "exam timetable", exams, exam_c)))

    # --- weighted DAG -------------------------------------------------------
    build = [("fetch", "lex", 2), ("fetch", "parse", 3), ("lex", "parse", 4), ("parse", "opt", 5), ("parse", "emit", 2),
             ("opt", "emit", 6), ("emit", "link", 3), ("opt", "link", 1)]
    plan = [("kickoff", "design", 2), ("kickoff", "spec", 1), ("design", "spec", 3), ("spec", "build", 4), ("design", "build", 5),
            ("build", "test", 6), ("spec", "test", 2), ("test", "release", 2), ("build", "release", 1)]
    tasks.append(T("dag-01", _DAG, "build DAG -> task timeline (critical path)",
                   make_dag("build-dag", "software", "build step critical path", build, "fetch", "link", "maximize"),
                   make_dag("timeline", "project", "project task timeline", plan, "kickoff", "release", "maximize"),
                   expected_target_value=17))
    net = [("A", "B", 7), ("A", "C", 9), ("A", "F", 14), ("B", "C", 10), ("B", "D", 15), ("C", "D", 11), ("C", "F", 2),
           ("D", "E", 6), ("F", "E", 9)]
    pipe = [("ingest", "clean", 4), ("ingest", "enrich", 10), ("clean", "enrich", 3), ("clean", "join", 12), ("enrich", "join", 4),
            ("enrich", "score", 11), ("join", "score", 5), ("score", "publish", 3), ("enrich", "publish", 20)]
    tasks.append(T("dag-02", _DAG, "network routing -> pipeline scheduling (cheapest route)",
                   make_dag("net-route", "networking", "min-latency routing", net, "A", "E", "minimize"),
                   make_dag("pipe-sched", "data", "pipeline stage scheduling", pipe, "ingest", "publish", "minimize"),
                   expected_target_value=19))
    course = [("intro", "algebra", 3), ("intro", "stats", 4), ("algebra", "calc", 4), ("algebra", "stats", 2), ("calc", "ml", 5),
              ("stats", "ml", 3), ("ml", "capstone", 6), ("calc", "capstone", 2)]
    cascade = [("ligand", "receptor", 2), ("receptor", "kinaseA", 3), ("receptor", "kinaseB", 5), ("kinaseA", "kinaseB", 4),
               ("kinaseA", "factor", 6), ("kinaseB", "factor", 2), ("factor", "response", 3), ("kinaseB", "response", 8)]
    tasks.append(T("dag-03", _DAG, "course prerequisites -> signalling cascade (longest chain)",
                   make_dag("course-chain", "education", "prerequisite chain workload", course, "intro", "capstone", "maximize"),
                   make_dag("signal-cascade", "biology", "signalling cascade delay", cascade, "ligand", "response", "maximize"),
                   expected_target_value=17))

    # --- conservation flow --------------------------------------------------
    inv = make_flow("inventory", "logistics", "inventory distribution",
                    [("W1", "H1", 8), ("W1", "H2", 4), ("W2", "H2", 5), ("H1", "S1", 6), ("H1", "S2", 4), ("H2", "S1", 4), ("H2", "S2", 6)],
                    balance={"W1": -10, "W2": -5, "H1": 0, "H2": 0, "S1": 8, "S2": 7})
    cash = make_flow("cashflow", "finance", "cash flow allocation",
                     [("payroll", "opsA", 7), ("payroll", "opsB", 4), ("sales", "opsB", 6), ("opsA", "vendor", 5), ("opsA", "tax", 4),
                      ("opsB", "vendor", 4), ("opsB", "tax", 6)],
                     balance={"payroll": -9, "sales": -6, "opsA": 0, "opsB": 0, "vendor": 8, "tax": 7})
    tasks.append(T("flow-01", _FLOW, "inventory -> cashflow", inv, cash, expected_target_value=15))
    mem = make_flow("ownership", "systems", "memory ownership transfer",
                    [("alloc", "arena", 5), ("alloc", "thread1", 3), ("stack", "arena", 3), ("arena", "thread1", 2), ("arena", "thread2", 5), ("stack", "thread2", 1)],
                    balance={"alloc": -6, "stack": -3, "arena": 0, "thread1": 4, "thread2": 5})
    chg = make_flow("charge", "physics", "charge conservation",
                    [("cellP", "bus", 6), ("cellP", "load1", 2), ("cellQ", "bus", 2), ("bus", "load1", 3), ("bus", "load2", 6), ("cellQ", "load2", 1)],
                    balance={"cellP": -7, "cellQ": -2, "bus": 0, "load1": 3, "load2": 6})
    tasks.append(T("flow-02", _FLOW, "memory ownership -> charge conservation", mem, chg, expected_target_value=9))
    pipes = make_flow("water-net", "civil", "water pipe network",
                      [("s", "v1", 16), ("s", "v2", 13), ("v1", "v2", 10), ("v2", "v1", 4), ("v1", "v3", 12), ("v3", "v2", 9),
                       ("v2", "v4", 14), ("v4", "v3", 7), ("v3", "t", 20), ("v4", "t", 4)],
                      source="s", target="t", objective="max_flow")
    links = make_flow("dc-links", "datacenter", "bandwidth between racks",
                      [("s", "a", 10), ("s", "b", 5), ("a", "b", 4), ("a", "c", 8), ("b", "c", 6), ("b", "t", 6), ("c", "t", 7)],
                      source="s", target="t", objective="max_flow")
    tasks.append(T("flow-03", _FLOW, "pipe network max-flow -> data-center bandwidth", pipes, links, expected_target_value=13))

    # --- bipartite matching -------------------------------------------------
    wj = make_matching("worker-job", "labor", "worker-job assignment", ["w1", "w2", "w3"], ["j1", "j2", "j3"],
                       [("w1", "j1", 9), ("w1", "j2", 7), ("w2", "j1", 8), ("w2", "j3", 6), ("w3", "j2", 5), ("w3", "j3", 9), ("w3", "j1", 3)], "maximize")
    sp = make_matching("student-project", "education", "student-project allocation", ["s1", "s2", "s3", "s4"], ["p1", "p2", "p3"],
                       [("s1", "p1", 5), ("s1", "p2", 8), ("s2", "p1", 6), ("s2", "p3", 4), ("s3", "p2", 7), ("s3", "p3", 9), ("s4", "p3", 2), ("s4", "p1", 1)], "maximize")
    tasks.append(T("match-01", _MATCH, "worker-job assignment -> student-project allocation", wj, sp, expected_target_value=23))
    doc_cost = {("d1", "a"): 4, ("d1", "b"): 2, ("d1", "c"): 8, ("d2", "a"): 6, ("d2", "b"): 5, ("d2", "c"): 3, ("d3", "a"): 7, ("d3", "b"): 6, ("d3", "c"): 1}
    taxi_cost = {("t1", "r1"): 3, ("t1", "r2"): 9, ("t1", "r3"): 5, ("t2", "r1"): 4, ("t2", "r2"): 2, ("t2", "r3"): 7, ("t3", "r1"): 8, ("t3", "r2"): 4, ("t3", "r3"): 3}
    ds = make_matching("doctor-shift", "health", "doctor-shift roster", ["d1", "d2", "d3"], ["a", "b", "c"],
                       [(a, b, c) for (a, b), c in doc_cost.items()], "minimize")
    tr = make_matching("taxi-rider", "mobility", "taxi-rider dispatch", ["t1", "t2", "t3"], ["r1", "r2", "r3"],
                       [(a, b, c) for (a, b), c in taxi_cost.items()], "minimize")
    tasks.append(T("match-02", _MATCH, "doctor-shift roster -> taxi dispatch (min cost)", ds, tr, expected_target_value=8))
    rp = make_matching("reviewer-paper", "academia", "reviewer-paper assignment", ["r1", "r2"], ["p1", "p2", "p3"],
                       [("r1", "p1", 4), ("r1", "p2", 6), ("r2", "p2", 5), ("r2", "p3", 7), ("r1", "p3", 2)], "maximize")
    sc = make_matching("server-container", "cloud", "container-server packing", ["s1", "s2", "s3"], ["c1", "c2", "c3", "c4"],
                       [("s1", "c1", 3), ("s1", "c2", 8), ("s2", "c2", 6), ("s2", "c4", 5), ("s3", "c3", 4), ("s3", "c4", 9), ("s3", "c1", 1), ("s2", "c3", 2)], "maximize")
    tasks.append(T("match-03", _MATCH, "reviewer-paper -> server-container placement", rp, sc, expected_target_value=19))

    # --- monotone fixed point -----------------------------------------------
    pk = make_fixed_point("pkg-closure", "software", "transitive package closure",
                          ["app", "web", "db", "lib", "ssl", "log", "orphan"], ["app"],
                          [(["app"], "web"), (["app"], "db"), (["web"], "lib"), (["web", "db"], "ssl"), (["ssl"], "log"), (["orphan"], "lib")])
    ep = make_fixed_point("outbreak", "epidemiology", "infection spread",
                          ["p0", "p1", "p2", "p3", "p4", "p5"], ["p0"],
                          [(["p0"], "p1"), (["p1"], "p2"), (["p1", "p2"], "p3"), (["p4"], "p2"), (["p3"], "p5")])
    tasks.append(T("fp-01", _FP, "package closure -> epidemic spread", pk, ep))
    ty = make_fixed_point("type-infer", "compilers", "type fact propagation",
                          ["int_lit", "str_lit", "num", "comparable", "pair", "sortable", "never_typed"], ["int_lit", "str_lit"],
                          [(["int_lit"], "num"), (["num"], "comparable"), (["num", "str_lit"], "pair"), (["comparable"], "sortable"), (["never_typed"], "sortable")])
    ac = make_fixed_point("permissions", "security", "permission inheritance",
                          ["admin_role", "auditor_role", "write", "read", "audit_log", "export", "superuser", "delete"], ["admin_role", "auditor_role"],
                          [(["admin_role"], "write"), (["write"], "read"), (["auditor_role"], "audit_log"), (["read", "audit_log"], "export"), (["superuser"], "delete")])
    tasks.append(T("fp-02", _FP, "type inference -> permission inheritance", ty, ac))
    tn = make_fixed_point("taint", "security", "dataflow taint propagation",
                          ["user_input", "template", "raw_str", "concat", "sql", "log_line", "safe_const"], ["user_input", "template"],
                          [(["user_input"], "raw_str"), (["raw_str"], "concat"), (["concat", "template"], "sql"), (["raw_str"], "log_line"), (["safe_const"], "sql")])
    kn = make_fixed_point("lemmas", "logic", "derived knowledge",
                          ["axiom_a", "axiom_b", "lemma1", "lemma2", "theorem", "corollary", "conjecture"], ["axiom_a", "axiom_b"],
                          [(["axiom_a"], "lemma1"), (["axiom_a", "axiom_b"], "lemma2"), (["lemma1", "lemma2"], "theorem"), (["theorem"], "corollary"), (["conjecture"], "corollary")])
    tasks.append(T("fp-03", _FP, "taint analysis -> knowledge closure", tn, kn))

    engine = AnalogyTransferEngine()
    for t in tasks:
        t.source_solution = engine.solve(t.source)
    return tasks


def run_isomorphism_suite_15() -> IsomorphismSuiteReport:
    engine = AnalogyTransferEngine()
    detector = IsomorphismDetector()
    per_task: list[dict[str, Any]] = []
    per_family = {c: 0 for c in CANONICAL_CLASSES}
    for task in build_isomorphism_suite_15():
        checks: dict[str, bool] = {}
        try:
            s_schema = detector.extract_schema(task.source)
            t_schema = detector.extract_schema(task.target)
            checks["source_class"] = s_schema.canonical_class == task.canonical_class
            checks["target_class"] = t_schema.canonical_class == task.canonical_class
            iso = detector.detect(task.source, task.target)
            checks["isomorphic"] = iso.isomorphic and 0.0 <= iso.structural_similarity <= 1.0
            checks["symbol_map_nonempty"] = bool(iso.symbol_map)
            checks["source_verified"] = task.source_solution is not None and engine.verify(task.source, task.source_solution).valid
            tr = engine.transfer(task.source, task.source_solution or {}, task.target)
            checks["transferred"] = tr.transferred
            checks["target_verified"] = tr.target_solution is not None and engine.verify(task.target, tr.target_solution).valid
            if task.expected_target_value is not None and tr.target_solution is not None:
                sol = tr.target_solution
                val = sol.get("cost", sol.get("value", sol.get("total_weight")))
                checks["expected_value"] = val is not None and abs(val - task.expected_target_value) <= 1e-9
            sim = iso.structural_similarity
            reason = tr.reason
        except (ValueError, KeyError) as exc:  # fail closed: any error is a failure
            checks["no_exception"] = False
            sim, reason = 0.0, f"error:{type(exc).__name__}"
        ok = bool(checks) and all(checks.values())
        if ok:
            per_family[task.canonical_class] += 1
        per_task.append(
            {"task_id": task.task_id, "canonical_class": task.canonical_class, "description": task.description,
             "passed": ok, "checks": checks, "structural_similarity": sim, "reason": reason}
        )
    passed = sum(1 for t in per_task if t["passed"])
    return IsomorphismSuiteReport(len(per_task), passed, passed == len(per_task), per_family, per_task, et_now_iso())


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def to_spine_payload(report: IsomorphismSuiteReport) -> dict[str, Any]:
    return {
        "subsystem": SUBSYSTEM_NAME,
        "schema_version": SCHEMA_VERSION,
        "generated_at_et": et_now_iso(),
        "spine_available": spine_available(),
        "kind": type(report).__name__,
        "body": report.to_dict(),
    }


def build_subsystem_report() -> dict[str, Any]:
    return to_spine_payload(run_isomorphism_suite_15())
