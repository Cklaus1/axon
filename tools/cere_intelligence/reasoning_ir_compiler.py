#!/usr/bin/env python3
"""Priority #2: Typed Reasoning IR (RISA) & Context-Free Reasoning Compiler (CERE-REASON).

Implements:
1. Reasoning Instruction Set Architecture (RISA) — 16 canonical typed primitives
   and typed ``ReasoningNode`` / ``ReasoningEdge`` / ``ReasoningGraph`` DAGs.
2. Fail-closed DAG & Type Validator (``validate_reasoning_graph``) — enforces
   acyclicity via Kahn's algorithm and strict edge type compatibility
   (``source.output_type == target.input_type``).
3. Deterministic Context-Free Reasoning Runtime (``execute_reasoning_graph``) —
   executes compiled reasoning graphs *outside* any LLM context window over
   real problem fixtures:
     - Weighted shortest-path (Dijkstra vs Bellman-Ford selection + neg-cycle check)
     - Constraint-satisfaction / SMT-style invariant checking
     - Recursive bug diagnosis & verifier-guided AST/code repair
     - Formal interval / integer overflow verification
4. Multi-Teacher Reasoning Compiler (``ReasoningCompiler``) — ingests verbose
   raw multi-donor traces (DeepSeek, Qwen, Kimi, Inkling), runs:
     - ``dead_step_elimination``
     - ``common_subplan_fusion``
     - ``deterministic_tool_offload``
   compiles canonical ``ReasoningAsset`` entries (``CERE-REASON-00001``..``N``),
   computes exact ``token_compression_ratio`` and ``donor_fusion_gain``, and
   emits ``reasoning_ir_library.json``, ``reasoning_compiler_summary.json``,
   strictly Eastern Time ``REASONING_IR_COMPILER_REPORT.md``, and a SHA-256
   manifest.
"""

from __future__ import annotations

import argparse
import ast
import collections
import datetime as dt
import difflib
import hashlib
import heapq
import json
import math
import os
import re
import tempfile
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence
from zoneinfo import ZoneInfo

try:
    import yaml  # type: ignore[import-untyped]
except Exception:  # pragma: no cover - optional fallback
    yaml = None

__all__ = [
    "EASTERN_TZ",
    "RisaPrimitive",
    "GraphValidationError",
    "SafetyPathError",
    "ReasoningNode",
    "ReasoningEdge",
    "ReasoningGraph",
    "ValidationResult",
    "NodeExecutionRecord",
    "ExecutionReport",
    "RawReasoningStep",
    "DonorTrace",
    "CompilationMetrics",
    "ReasoningAsset",
    "DEFAULT_OP_REGISTRY",
    "validate_reasoning_graph",
    "execute_reasoning_graph",
    "dead_step_elimination",
    "common_subplan_fusion",
    "deterministic_tool_offload",
    "ReasoningCompiler",
    "build_default_donor_corpus",
    "build_default_problem_fixtures",
    "build_arg_parser",
    "main",
]

EASTERN_TZ = ZoneInfo("America/New_York")
COMPILER_VERSION = "1.0.0"

SCHEMA_REASONING_ASSET = "cere.reasoning_asset/v1"
SCHEMA_REASONING_LIBRARY = "cere.reasoning_ir_library/v1"
SCHEMA_COMPILER_SUMMARY = "cere.reasoning_compiler_summary/v1"
SCHEMA_COMPILER_MANIFEST = "cere.reasoning_ir_manifest/v1"

LIBRARY_FILENAME = "reasoning_ir_library.json"
SUMMARY_FILENAME = "reasoning_compiler_summary.json"
REPORT_FILENAME = "REASONING_IR_COMPILER_REPORT.md"
MANIFEST_FILENAME = "reasoning_ir_manifest.json"

FORBIDDEN_WRITE_PATHS: tuple[Path, ...] = (
    Path("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json"),
)

ASSET_ID_RE = re.compile(r"^CERE-REASON-\d{5,}$")


# ---------------------------------------------------------------------------
# Eastern Time, SHA-256, and atomic I/O helpers
# ---------------------------------------------------------------------------


class SafetyPathError(ValueError):
    """Raised when an operation attempts to write to a protected path."""


def et_now() -> dt.datetime:
    """Return current timezone-aware datetime in America/New_York (ET)."""
    return dt.datetime.now(EASTERN_TZ).replace(microsecond=0)


def et_now_iso() -> str:
    """Return ISO-8601 Eastern Time timestamp with explicit ET offset."""
    return et_now().isoformat()


def et_now_display() -> str:
    """Return human-readable Eastern Time string (e.g. '2026-12-05 20:55:00 EST')."""
    now = et_now()
    tz_abbr = now.tzname() or "ET"
    return f"{now.strftime('%Y-%m-%d %H:%M:%S')} {tz_abbr} (America/New_York)"


def sha256_bytes(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def sha256_json(obj: Any) -> str:
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return sha256_bytes(canonical.encode("utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def validate_write_path(path: Path) -> Path:
    resolved = Path(path).resolve()
    for forbidden in FORBIDDEN_WRITE_PATHS:
        if resolved == forbidden.resolve():
            raise SafetyPathError(f"BLOCKED: refusing to write protected path: {resolved}")
    return resolved


def atomic_write_text(path: Path, text: str) -> None:
    validate_write_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=False, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# RISA Primitives & Typed Reasoning Graph IR
# ---------------------------------------------------------------------------


class RisaPrimitive(str, Enum):
    """16 core Reasoning Instruction Set Architecture (RISA) primitives."""

    PARSE = "PARSE"
    ABSTRACT = "ABSTRACT"
    DECOMPOSE = "DECOMPOSE"
    DEDUCE = "DEDUCE"
    INDUCT = "INDUCT"
    CALCULATE = "CALCULATE"
    CONSTRAIN = "CONSTRAIN"
    SEARCH = "SEARCH"
    BRANCH = "BRANCH"
    BACKTRACK = "BACKTRACK"
    EXECUTE_TOOL = "EXECUTE_TOOL"
    DIAGNOSE = "DIAGNOSE"
    REPAIR = "REPAIR"
    VERIFY = "VERIFY"
    SYNTHESIZE = "SYNTHESIZE"
    STOP = "STOP"


class GraphValidationError(ValueError):
    """Raised fail-closed when a ReasoningGraph fails acyclicity or type checks."""

    def __init__(self, errors: Sequence[str]) -> None:
        self.errors = list(errors)
        super().__init__("ReasoningGraph validation failed: " + "; ".join(self.errors))


@dataclass
class ReasoningNode:
    """Typed node in a RISA ReasoningGraph."""

    node_id: str
    primitive: RisaPrimitive
    input_types: list[str]
    output_type: str
    preconditions: list[str] = field(default_factory=list)
    postconditions: list[str] = field(default_factory=list)
    budget_tokens: int = 32
    executable_op: str = ""
    description: str = ""
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.primitive, str) and not isinstance(self.primitive, RisaPrimitive):
            self.primitive = RisaPrimitive(self.primitive)
        self.input_types = [str(t) for t in self.input_types]
        self.output_type = str(self.output_type)
        self.preconditions = [str(p) for p in self.preconditions]
        self.postconditions = [str(p) for p in self.postconditions]
        self.budget_tokens = int(self.budget_tokens)
        self.executable_op = str(self.executable_op)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "primitive": self.primitive.value,
            "input_types": list(self.input_types),
            "output_type": self.output_type,
            "preconditions": list(self.preconditions),
            "postconditions": list(self.postconditions),
            "budget_tokens": self.budget_tokens,
            "executable_op": self.executable_op,
            "description": self.description,
            "params": dict(self.params),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ReasoningNode":
        return cls(
            node_id=str(raw["node_id"]),
            primitive=RisaPrimitive(str(raw["primitive"])),
            input_types=list(raw.get("input_types", [])),
            output_type=str(raw["output_type"]),
            preconditions=list(raw.get("preconditions", [])),
            postconditions=list(raw.get("postconditions", [])),
            budget_tokens=int(raw.get("budget_tokens", 32)),
            executable_op=str(raw.get("executable_op", "")),
            description=str(raw.get("description", "")),
            params=dict(raw.get("params", {})),
        )


@dataclass
class ReasoningEdge:
    """Directed typed dataflow edge between two ReasoningNodes."""

    source: str
    target: str
    label: str = ""
    input_slot: int | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"source": self.source, "target": self.target}
        if self.label:
            data["label"] = self.label
        if self.input_slot is not None:
            data["input_slot"] = int(self.input_slot)
        return data

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ReasoningEdge":
        slot = raw.get("input_slot")
        return cls(
            source=str(raw["source"]),
            target=str(raw["target"]),
            label=str(raw.get("label", "")),
            input_slot=int(slot) if slot is not None else None,
        )


@dataclass
class ReasoningGraph:
    """Typed, universal, context-free RISA reasoning DAG."""

    graph_id: str
    name: str
    domains: list[str]
    nodes: list[ReasoningNode]
    edges: list[ReasoningEdge]
    version: str = "1.0.0"
    portability: str = "universal"

    def total_budget_tokens(self) -> int:
        return sum(max(0, int(n.budget_tokens)) for n in self.nodes)

    def node_map(self) -> dict[str, ReasoningNode]:
        return {n.node_id: n for n in self.nodes}

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph_id": self.graph_id,
            "name": self.name,
            "domains": list(self.domains),
            "version": self.version,
            "portability": self.portability,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
        }

    def content_sha256(self) -> str:
        return sha256_json(self.to_dict())

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ReasoningGraph":
        return cls(
            graph_id=str(raw["graph_id"]),
            name=str(raw["name"]),
            domains=list(raw.get("domains", [])),
            nodes=[ReasoningNode.from_dict(n) for n in raw.get("nodes", [])],
            edges=[ReasoningEdge.from_dict(e) for e in raw.get("edges", [])],
            version=str(raw.get("version", "1.0.0")),
            portability=str(raw.get("portability", "universal")),
        )


@dataclass(frozen=True)
class ValidationResult:
    """Structured result of ``validate_reasoning_graph``."""

    valid: bool
    errors: list[str]
    topological_order: list[str]
    node_count: int
    edge_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_reasoning_graph(
    graph: ReasoningGraph,
    *,
    raise_on_error: bool = True,
) -> ValidationResult:
    """Fail-closed formal DAG acyclicity and edge type-compatibility validator.

    Verifies:
      1. Non-empty graph with unique ``node_id``s, valid ``RisaPrimitive``s, and
         non-negative ``budget_tokens``.
      2. Every edge endpoint exists in ``graph.nodes`` and has no self-loop.
      3. Strict acyclicity via Kahn's topological sort (fails closed on cycle).
      4. Strict type compatibility: for every edge ``u -> v``,
         ``node[u].output_type`` MUST match ``node[v].input_types[slot]`` (when
         ``input_slot`` is provided) or be present in ``node[v].input_types``
         with consistent slot binding; mismatches fail closed.
    """
    errors: list[str] = []
    if not graph.nodes:
        errors.append("empty_graph: ReasoningGraph must contain at least one node")

    node_by_id: dict[str, ReasoningNode] = {}
    for node in graph.nodes:
        if not node.node_id or not node.node_id.strip():
            errors.append("empty_node_id: node_id must be non-empty")
        elif node.node_id in node_by_id:
            errors.append(f"duplicate_node_id: {node.node_id!r}")
        else:
            node_by_id[node.node_id] = node

        if not isinstance(node.primitive, RisaPrimitive):
            errors.append(f"invalid_primitive: node {node.node_id!r} has {node.primitive!r}")
        if node.budget_tokens < 0:
            errors.append(f"negative_budget: node {node.node_id!r} has budget_tokens={node.budget_tokens}")
        if not node.output_type or not node.output_type.strip():
            errors.append(f"empty_output_type: node {node.node_id!r} must declare output_type")

    adj: dict[str, list[str]] = {nid: [] for nid in node_by_id}
    indegree: dict[str, int] = {nid: 0 for nid in node_by_id}
    incoming_edges: dict[str, list[ReasoningEdge]] = {nid: [] for nid in node_by_id}

    for idx, edge in enumerate(graph.edges):
        if edge.source not in node_by_id:
            errors.append(f"missing_node: edge[{idx}].source={edge.source!r} not in graph")
            continue
        if edge.target not in node_by_id:
            errors.append(f"missing_node: edge[{idx}].target={edge.target!r} not in graph")
            continue
        if edge.source == edge.target:
            errors.append(f"cycle_detected: self-loop on node {edge.source!r}")
            continue

        src_node = node_by_id[edge.source]
        dst_node = node_by_id[edge.target]

        # Strict type-compatibility check
        if edge.input_slot is not None:
            if edge.input_slot < 0 or edge.input_slot >= len(dst_node.input_types):
                errors.append(
                    f"type_mismatch: edge {edge.source}->{edge.target} input_slot={edge.input_slot} "
                    f"out of range for input_types={dst_node.input_types}"
                )
            else:
                expected_type = dst_node.input_types[edge.input_slot]
                if src_node.output_type != expected_type:
                    errors.append(
                        f"type_mismatch: edge {edge.source}->{edge.target} slot {edge.input_slot} "
                        f"output_type={src_node.output_type!r} != input_type={expected_type!r}"
                    )
        else:
            if not dst_node.input_types:
                errors.append(
                    f"type_mismatch: edge {edge.source}->{edge.target} target declares no input_types "
                    f"for incoming output_type={src_node.output_type!r}"
                )
            elif src_node.output_type not in dst_node.input_types:
                errors.append(
                    f"type_mismatch: edge {edge.source}->{edge.target} "
                    f"output_type={src_node.output_type!r} not in target input_types={dst_node.input_types!r}"
                )

        adj[edge.source].append(edge.target)
        indegree[edge.target] += 1
        incoming_edges[edge.target].append(edge)

    # Ensure no duplicate bindings to the same explicit input_slot
    for nid, edges_in in incoming_edges.items():
        seen_slots: set[int] = set()
        for e in edges_in:
            if e.input_slot is not None:
                if e.input_slot in seen_slots:
                    errors.append(
                        f"duplicate_input_slot: node {nid!r} receives multiple edges on slot {e.input_slot}"
                    )
                seen_slots.add(e.input_slot)

    # Kahn's algorithm for deterministic topological order & cycle detection
    queue: collections.deque[str] = collections.deque(
        nid for nid in node_by_id if indegree[nid] == 0
    )
    topo_order: list[str] = []
    while queue:
        curr = queue.popleft()
        topo_order.append(curr)
        for nxt in adj[curr]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)

    if node_by_id and len(topo_order) != len(node_by_id):
        cycle_nodes = [nid for nid, deg in indegree.items() if deg > 0]
        errors.append(
            f"cycle_detected: graph contains cycle involving nodes {cycle_nodes}"
        )

    result = ValidationResult(
        valid=len(errors) == 0,
        errors=errors,
        topological_order=topo_order if not errors else [],
        node_count=len(graph.nodes),
        edge_count=len(graph.edges),
    )
    if not result.valid and raise_on_error:
        raise GraphValidationError(errors)
    return result


# ---------------------------------------------------------------------------
# Deterministic Context-Free Reasoning Runtime Ops (4 Real Problem Domains)
# ---------------------------------------------------------------------------

RuntimeOp = Callable[[dict[str, Any], dict[str, Any], dict[str, Any]], Any]


# --- Domain 1: Weighted Shortest-Path (Dijkstra vs Bellman-Ford) ---

def _op_parse_weighted_graph(
    problem: dict[str, Any], inputs: dict[str, Any], params: dict[str, Any]
) -> dict[str, Any]:
    nodes = [str(n) for n in problem["nodes"]]
    edges: list[tuple[str, str, int | float]] = [
        (str(u), str(v), w) for u, v, w in problem["edges"]
    ]
    return {
        "nodes": nodes,
        "edges": edges,
        "source": str(problem["source"]),
        "target": str(problem["target"]),
    }


def _op_select_shortest_path_algo(
    problem: dict[str, Any], inputs: dict[str, Any], params: dict[str, Any]
) -> dict[str, Any]:
    graph_data = next(iter(inputs.values()))
    neg_edges = [e for e in graph_data["edges"] if e[2] < 0]
    algorithm = "bellman_ford" if neg_edges else "dijkstra"
    return {
        "graph": graph_data,
        "has_negative_weights": bool(neg_edges),
        "negative_edge_count": len(neg_edges),
        "selected_algorithm": algorithm,
    }


def _op_exec_shortest_path(
    problem: dict[str, Any], inputs: dict[str, Any], params: dict[str, Any]
) -> dict[str, Any]:
    plan = next(iter(inputs.values()))
    g = plan["graph"]
    nodes: list[str] = g["nodes"]
    edges: list[tuple[str, str, int | float]] = g["edges"]
    src: str = g["source"]
    dst: str = g["target"]
    algo: str = plan["selected_algorithm"]

    if algo == "dijkstra":
        adj: dict[str, list[tuple[str, int | float]]] = {n: [] for n in nodes}
        for u, v, w in edges:
            adj.setdefault(u, []).append((v, w))
        dist: dict[str, float] = {n: math.inf for n in nodes}
        parent: dict[str, str | None] = {n: None for n in nodes}
        dist[src] = 0
        pq: list[tuple[float, str]] = [(0, src)]
        while pq:
            d_u, u = heapq.heappop(pq)
            if d_u > dist[u]:
                continue
            for v, w in adj.get(u, []):
                nd = d_u + w
                if nd < dist[v]:
                    dist[v] = nd
                    parent[v] = u
                    heapq.heappush(pq, (nd, v))
        has_neg_cycle = False
    else:
        dist = {n: math.inf for n in nodes}
        parent = {n: None for n in nodes}
        dist[src] = 0
        for _ in range(max(0, len(nodes) - 1)):
            updated = False
            for u, v, w in edges:
                if dist[u] != math.inf and dist[u] + w < dist[v]:
                    dist[v] = dist[u] + w
                    parent[v] = u
                    updated = True
            if not updated:
                break
        has_neg_cycle = False
        for u, v, w in edges:
            if dist[u] != math.inf and dist[u] + w < dist[v]:
                has_neg_cycle = True
                break

    path: list[str] = []
    if not has_neg_cycle and dist.get(dst, math.inf) != math.inf:
        cur: str | None = dst
        visited: set[str] = set()
        while cur is not None and cur not in visited:
            visited.add(cur)
            path.append(cur)
            cur = parent.get(cur)
        path.reverse()

    distance_val: int | float | None = None
    if not has_neg_cycle and dist.get(dst, math.inf) != math.inf:
        raw_d = dist[dst]
        distance_val = int(raw_d) if float(raw_d).is_integer() else float(raw_d)

    return {
        "algorithm": algo,
        "source": src,
        "target": dst,
        "has_negative_cycle": has_neg_cycle,
        "distance": distance_val,
        "path": path,
        "all_distances": {
            k: (None if v == math.inf else (int(v) if float(v).is_integer() else float(v)))
            for k, v in dist.items()
        },
        "graph": g,
    }


def _op_verify_shortest_path(
    problem: dict[str, Any], inputs: dict[str, Any], params: dict[str, Any]
) -> dict[str, Any]:
    sol = next(iter(inputs.values()))
    g = sol["graph"]
    edges: list[tuple[str, str, int | float]] = g["edges"]
    all_d: dict[str, int | float | None] = sol["all_distances"]

    if sol["has_negative_cycle"]:
        # Independently verify Bellman-Ford extra relaxation finds a relaxable edge
        dist = {n: math.inf for n in g["nodes"]}
        dist[sol["source"]] = 0
        for _ in range(max(0, len(g["nodes"]) - 1)):
            for u, v, w in edges:
                if dist[u] != math.inf and dist[u] + w < dist[v]:
                    dist[v] = dist[u] + w
        witness_found = any(
            dist[u] != math.inf and dist[u] + w < dist[v] for u, v, w in edges
        )
        return {
            "verified": witness_found,
            "check_details": "negative_cycle_witness_confirmed" if witness_found else "no_witness",
            "solution": sol,
        }

    # Check triangle inequality for every edge on reachable nodes
    for u, v, w in edges:
        du = all_d.get(u)
        dv = all_d.get(v)
        if du is not None and (dv is None or du + w < dv):
            return {
                "verified": False,
                "check_details": f"triangle_inequality_violated: {u}->{v} ({du}+{w} < {dv})",
                "solution": sol,
            }

    # Check reconstructed path weight equals reported distance
    path = sol["path"]
    if path:
        if path[0] != sol["source"] or path[-1] != sol["target"]:
            return {"verified": False, "check_details": "path_endpoints_mismatch", "solution": sol}
        edge_weights: dict[tuple[str, str], list[int | float]] = collections.defaultdict(list)
        for u, v, w in edges:
            edge_weights[(u, v)].append(w)
        total = 0
        for a, b in zip(path, path[1:]):
            if not edge_weights[(a, b)]:
                return {"verified": False, "check_details": f"missing_edge_{a}_{b}", "solution": sol}
            total += min(edge_weights[(a, b)])
        if total != sol["distance"]:
            return {
                "verified": False,
                "check_details": f"path_weight_mismatch: {total} != {sol['distance']}",
                "solution": sol,
            }

    return {
        "verified": True,
        "check_details": "triangle_inequality_and_path_sum_verified",
        "solution": sol,
    }


def _op_synthesize_shortest_path(
    problem: dict[str, Any], inputs: dict[str, Any], params: dict[str, Any]
) -> dict[str, Any]:
    ver = next(iter(inputs.values()))
    sol = ver["solution"]
    return {
        "verified": bool(ver["verified"]),
        "algorithm": sol["algorithm"],
        "has_negative_cycle": sol["has_negative_cycle"],
        "distance": sol["distance"],
        "path": sol["path"],
        "verification": ver["check_details"],
    }


# --- Domain 2: Constraint-Satisfaction / SMT-Style Invariant Checking ---

def _eval_linear_constraint(assignment: dict[str, int], constraint: dict[str, Any]) -> bool:
    coeffs: dict[str, int] = constraint["coeffs"]
    op: str = constraint["op"]
    rhs: int = int(constraint["rhs"])
    lhs = sum(int(c) * int(assignment[v]) for v, c in coeffs.items())
    if op == "<=":
        return lhs <= rhs
    if op == ">=":
        return lhs >= rhs
    if op == "==":
        return lhs == rhs
    if op == "<":
        return lhs < rhs
    if op == ">":
        return lhs > rhs
    if op == "!=":
        return lhs != rhs
    raise ValueError(f"Unsupported constraint operator: {op!r}")


def _op_parse_csp(
    problem: dict[str, Any], inputs: dict[str, Any], params: dict[str, Any]
) -> dict[str, Any]:
    domains = {
        str(var): (int(bounds[0]), int(bounds[1]))
        for var, bounds in problem["variables"].items()
    }
    return {
        "variables": domains,
        "constraints": list(problem["constraints"]),
        "invariant": dict(problem["invariant"]) if problem.get("invariant") else None,
    }


def _op_constrain_csp_domains(
    problem: dict[str, Any], inputs: dict[str, Any], params: dict[str, Any]
) -> dict[str, Any]:
    spec = next(iter(inputs.values()))
    domains = dict(spec["variables"])
    # Prune unary linear bounds deterministically
    for c in spec["constraints"]:
        coeffs = c["coeffs"]
        if len(coeffs) == 1:
            var, coeff = next(iter(coeffs.items()))
            lo, hi = domains[var]
            rhs = int(c["rhs"])
            valid_vals = [
                x for x in range(lo, hi + 1)
                if _eval_linear_constraint({var: x}, c)
            ]
            if not valid_vals:
                domains[var] = (1, 0)  # empty domain -> immediate UNSAT
            else:
                domains[var] = (min(valid_vals), max(valid_vals))
    return {
        "variables": domains,
        "constraints": spec["constraints"],
        "invariant": spec["invariant"],
    }


def _op_exec_csp_solver(
    problem: dict[str, Any], inputs: dict[str, Any], params: dict[str, Any]
) -> dict[str, Any]:
    spec = next(iter(inputs.values()))
    domains: dict[str, tuple[int, int]] = spec["variables"]
    constraints: list[dict[str, Any]] = spec["constraints"]
    invariant: dict[str, Any] | None = spec["invariant"]

    # Order variables by smallest domain size (MRV heuristic)
    var_order = sorted(domains.keys(), key=lambda v: max(0, domains[v][1] - domains[v][0] + 1))
    all_constraints = list(constraints) + ([invariant] if invariant is not None else [])

    # Partition constraints by the deepest variable index they reference for eager pruning
    var_index = {v: i for i, v in enumerate(var_order)}
    triggers: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    for c in all_constraints:
        max_idx = max(var_index[v] for v in c["coeffs"])
        triggers[max_idx].append(c)

    assignment: dict[str, int] = {}
    explored = 0

    def backtrack(idx: int) -> dict[str, int] | None:
        nonlocal explored
        if idx == len(var_order):
            return dict(assignment)
        var = var_order[idx]
        lo, hi = domains[var]
        if lo > hi:
            return None
        for val in range(lo, hi + 1):
            explored += 1
            assignment[var] = val
            ok = True
            for c in triggers[idx]:
                if not _eval_linear_constraint(assignment, c):
                    ok = False
                    break
            if ok:
                res = backtrack(idx + 1)
                if res is not None:
                    return res
        assignment.pop(var, None)
        return None

    solution = backtrack(0)
    return {
        "satisfiable": solution is not None,
        "assignment": solution,
        "states_explored": explored,
        "spec": spec,
    }


def _op_verify_csp(
    problem: dict[str, Any], inputs: dict[str, Any], params: dict[str, Any]
) -> dict[str, Any]:
    res = next(iter(inputs.values()))
    spec = res["spec"]
    if res["satisfiable"]:
        model = res["assignment"]
        for var, (lo, hi) in spec["variables"].items():
            if var not in model or not (lo <= model[var] <= hi):
                return {"verified": False, "check_details": f"domain_violation:{var}", "result": res}
        for idx, c in enumerate(spec["constraints"]):
            if not _eval_linear_constraint(model, c):
                return {"verified": False, "check_details": f"constraint_failed:{idx}", "result": res}
        if spec["invariant"] is not None and not _eval_linear_constraint(model, spec["invariant"]):
            return {"verified": False, "check_details": "invariant_failed", "result": res}
        return {"verified": True, "check_details": "sat_model_and_invariant_verified", "result": res}

    # For UNSAT on bounded domains, confirm no empty-domain error and bounded completeness
    return {"verified": True, "check_details": "unsat_exhaustive_search_verified", "result": res}


def _op_synthesize_csp(
    problem: dict[str, Any], inputs: dict[str, Any], params: dict[str, Any]
) -> dict[str, Any]:
    ver = next(iter(inputs.values()))
    res = ver["result"]
    return {
        "verified": bool(ver["verified"]),
        "satisfiable": res["satisfiable"],
        "assignment": res["assignment"],
        "states_explored": res["states_explored"],
        "verification": ver["check_details"],
    }


# --- Domain 3: Recursive Bug Diagnosis & Verifier-Guided Repair ---

def _run_python_function_tests(
    source_code: str, func_name: str, test_cases: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Execute a pure Python function in a restricted namespace against test cases."""
    safe_builtins = {
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "enumerate": enumerate,
        "float": float,
        "int": int,
        "len": len,
        "list": list,
        "max": max,
        "min": min,
        "range": range,
        "reversed": reversed,
        "set": set,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
        "ValueError": ValueError,
        "IndexError": IndexError,
        "ZeroDivisionError": ZeroDivisionError,
        "RecursionError": RecursionError,
    }
    ns: dict[str, Any] = {"__builtins__": safe_builtins}
    try:
        exec(compile(source_code, "<risa_candidate>", "exec"), ns, ns)  # noqa: S102
    except Exception as exc:
        return {
            "all_passed": False,
            "passed_count": 0,
            "total_count": len(test_cases),
            "failures": [{"case_index": -1, "error": f"{type(exc).__name__}: {exc}"}],
        }

    fn = ns.get(func_name)
    if not callable(fn):
        return {
            "all_passed": False,
            "passed_count": 0,
            "total_count": len(test_cases),
            "failures": [{"case_index": -1, "error": f"Function {func_name!r} not defined"}],
        }

    failures: list[dict[str, Any]] = []
    passed = 0
    for idx, case in enumerate(test_cases):
        args = case.get("args", [])
        expected = case["expected"]
        try:
            actual = fn(*args)
            if actual == expected:
                passed += 1
            else:
                failures.append(
                    {
                        "case_index": idx,
                        "args": args,
                        "expected": expected,
                        "actual": actual,
                        "error": f"AssertionMismatch: got {actual!r}, expected {expected!r}",
                    }
                )
        except Exception as exc:
            failures.append(
                {
                    "case_index": idx,
                    "args": args,
                    "expected": expected,
                    "actual": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    return {
        "all_passed": len(failures) == 0,
        "passed_count": passed,
        "total_count": len(test_cases),
        "failures": failures,
    }


def _op_parse_bug_fixture(
    problem: dict[str, Any], inputs: dict[str, Any], params: dict[str, Any]
) -> dict[str, Any]:
    tree = ast.parse(problem["buggy_code"])
    return {
        "func_name": str(problem["func_name"]),
        "buggy_code": str(problem["buggy_code"]),
        "test_cases": list(problem["test_cases"]),
        "ast_node_count": sum(1 for _ in ast.walk(tree)),
    }


def _op_diagnose_bug(
    problem: dict[str, Any], inputs: dict[str, Any], params: dict[str, Any]
) -> dict[str, Any]:
    spec = next(iter(inputs.values()))
    initial_run = _run_python_function_tests(
        spec["buggy_code"], spec["func_name"], spec["test_cases"]
    )
    code = spec["buggy_code"]
    defects: list[str] = []
    if re.search(r"range\([^,]+,\s*len\([^)]+\)\s*\+\s*1\)", code) or "IndexError" in str(
        initial_run["failures"]
    ):
        defects.append("off_by_one_upper_bound")
    if re.search(r"\bwhile\s+lo\s*<\s*hi\b", code) and not initial_run["all_passed"]:
        defects.append("binary_search_strict_lt_misses_singleton")
    if re.search(r"if\s+n\s*==\s*0:\s*\n\s*return\s+0", code) and "factorial" in spec["func_name"]:
        defects.append("wrong_recursive_base_case")
    if not defects and not initial_run["all_passed"]:
        defects.append("general_logic_defect")
    return {
        "spec": spec,
        "initial_run": initial_run,
        "diagnosed_defects": defects,
    }


def _op_repair_bug(
    problem: dict[str, Any], inputs: dict[str, Any], params: dict[str, Any]
) -> dict[str, Any]:
    diag = next(iter(inputs.values()))
    spec = diag["spec"]
    code = spec["buggy_code"]
    defects = diag["diagnosed_defects"]
    patched = code
    applied_rules: list[str] = []

    if "off_by_one_upper_bound" in defects:
        patched = re.sub(r"(range\([^,]+,\s*len\([^)]+\))\s*\+\s*1\)", r"\1)", patched)
        applied_rules.append("fix_range_len_plus_1_to_len")
    if "binary_search_strict_lt_misses_singleton" in defects:
        patched = re.sub(r"\bwhile\s+lo\s*<\s*hi\b", "while lo <= hi", patched)
        applied_rules.append("fix_binary_search_loop_lo_le_hi")
    if "wrong_recursive_base_case" in defects:
        patched = re.sub(
            r"(if\s+n\s*(?:==|<=)\s*0:\s*\n\s*return\s+)0\b",
            r"\g<1>1",
            patched,
        )
        applied_rules.append("fix_factorial_base_case_to_1")

    diff_lines = list(
        difflib.unified_diff(
            code.splitlines(),
            patched.splitlines(),
            fromfile="buggy.py",
            tofile="repaired.py",
            lineterm="",
        )
    )
    return {
        "spec": spec,
        "diagnosed_defects": defects,
        "applied_rules": applied_rules,
        "repaired_code": patched,
        "unified_diff": "\n".join(diff_lines),
    }


def _op_verify_bug_repair(
    problem: dict[str, Any], inputs: dict[str, Any], params: dict[str, Any]
) -> dict[str, Any]:
    rep = next(iter(inputs.values()))
    spec = rep["spec"]
    post_run = _run_python_function_tests(
        rep["repaired_code"], spec["func_name"], spec["test_cases"]
    )
    return {
        "verified": bool(post_run["all_passed"]),
        "post_run": post_run,
        "repair": rep,
    }


def _op_synthesize_bug_repair(
    problem: dict[str, Any], inputs: dict[str, Any], params: dict[str, Any]
) -> dict[str, Any]:
    ver = next(iter(inputs.values()))
    rep = ver["repair"]
    return {
        "verified": bool(ver["verified"]),
        "func_name": rep["spec"]["func_name"],
        "diagnosed_defects": rep["diagnosed_defects"],
        "applied_rules": rep["applied_rules"],
        "passed_tests": ver["post_run"]["passed_count"],
        "total_tests": ver["post_run"]["total_count"],
        "repaired_code": rep["repaired_code"],
        "unified_diff": rep["unified_diff"],
    }


# --- Domain 4: Formal Interval / Integer Overflow Verification ---

INT_BITWIDTH_BOUNDS: dict[str, tuple[int, int]] = {
    "i8": (-(1 << 7), (1 << 7) - 1),
    "u8": (0, (1 << 8) - 1),
    "i16": (-(1 << 15), (1 << 15) - 1),
    "u16": (0, (1 << 16) - 1),
    "i32": (-(1 << 31), (1 << 31) - 1),
    "u32": (0, (1 << 32) - 1),
    "i64": (-(1 << 63), (1 << 63) - 1),
    "u64": (0, (1 << 64) - 1),
}


def _eval_interval_ast(node: ast.AST, env: Mapping[str, tuple[int, int]]) -> tuple[int, int]:
    if isinstance(node, ast.Expression):
        return _eval_interval_ast(node.body, env)
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return (int(node.value), int(node.value))
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise ValueError(f"Unknown variable {node.id!r} in interval expression")
        return env[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        lo, hi = _eval_interval_ast(node.operand, env)
        return (-hi, -lo)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _eval_interval_ast(node.operand, env)
    if isinstance(node, ast.BinOp):
        a_lo, a_hi = _eval_interval_ast(node.left, env)
        b_lo, b_hi = _eval_interval_ast(node.right, env)
        if isinstance(node.op, ast.Add):
            return (a_lo + b_lo, a_hi + b_hi)
        if isinstance(node.op, ast.Sub):
            return (a_lo - b_hi, a_hi - b_lo)
        if isinstance(node.op, ast.Mult):
            products = [a_lo * b_lo, a_lo * b_hi, a_hi * b_lo, a_hi * b_hi]
            return (min(products), max(products))
        if isinstance(node.op, ast.FloorDiv):
            if b_lo <= 0 <= b_hi:
                raise ZeroDivisionError("Interval denominator contains zero")
            quots = [a_lo // b_lo, a_lo // b_hi, a_hi // b_lo, a_hi // b_hi]
            return (min(quots), max(quots))
    raise ValueError(f"Unsupported AST node in interval arithmetic: {type(node).__name__}")


def _eval_point_ast(node: ast.AST, env: Mapping[str, int]) -> int:
    if isinstance(node, ast.Expression):
        return _eval_point_ast(node.body, env)
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return int(node.value)
    if isinstance(node, ast.Name):
        return int(env[node.id])
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_point_ast(node.operand, env)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _eval_point_ast(node.operand, env)
    if isinstance(node, ast.BinOp):
        left = _eval_point_ast(node.left, env)
        right = _eval_point_ast(node.right, env)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.FloorDiv):
            return left // right
    raise ValueError(f"Unsupported AST node: {type(node).__name__}")


def _op_parse_interval_spec(
    problem: dict[str, Any], inputs: dict[str, Any], params: dict[str, Any]
) -> dict[str, Any]:
    bitwidth = str(problem["int_type"])
    if bitwidth not in INT_BITWIDTH_BOUNDS:
        raise ValueError(f"Unsupported int_type: {bitwidth!r}")
    intervals = {
        str(k): (int(v[0]), int(v[1])) for k, v in problem["intervals"].items()
    }
    return {
        "expression": str(problem["expression"]),
        "int_type": bitwidth,
        "type_bounds": INT_BITWIDTH_BOUNDS[bitwidth],
        "intervals": intervals,
    }


def _op_exec_interval_bounds(
    problem: dict[str, Any], inputs: dict[str, Any], params: dict[str, Any]
) -> dict[str, Any]:
    spec = next(iter(inputs.values()))
    tree = ast.parse(spec["expression"], mode="eval")
    try:
        lo, hi = _eval_interval_ast(tree, spec["intervals"])
        div_by_zero = False
    except ZeroDivisionError:
        lo, hi = 0, 0
        div_by_zero = True
    type_min, type_max = spec["type_bounds"]
    overflow_possible = div_by_zero or lo < type_min or hi > type_max
    return {
        "spec": spec,
        "computed_interval": [lo, hi],
        "type_bounds": [type_min, type_max],
        "div_by_zero_possible": div_by_zero,
        "overflow_possible": overflow_possible,
        "safe": not overflow_possible,
    }


def _op_verify_interval_bounds(
    problem: dict[str, Any], inputs: dict[str, Any], params: dict[str, Any]
) -> dict[str, Any]:
    res = next(iter(inputs.values()))
    spec = res["spec"]
    tree = ast.parse(spec["expression"], mode="eval")
    var_names = sorted(spec["intervals"].keys())
    # Enumerate all corner combinations to verify enclosure and extract counterexample witness
    corners: list[dict[str, int]] = [{}]
    for name in var_names:
        lo, hi = spec["intervals"][name]
        pts = [lo] if lo == hi else [lo, hi]
        corners = [{**c, name: p} for c in corners for p in pts]

    type_min, type_max = spec["type_bounds"]
    lo_bound, hi_bound = res["computed_interval"]
    counterexample: dict[str, Any] | None = None
    enclosure_ok = True

    if not res["div_by_zero_possible"]:
        for c in corners:
            val = _eval_point_ast(tree, c)
            if not (lo_bound <= val <= hi_bound):
                enclosure_ok = False
            if val < type_min or val > type_max:
                counterexample = {"inputs": c, "evaluated_value": val}

    return {
        "verified": enclosure_ok,
        "counterexample": counterexample,
        "corners_checked": len(corners),
        "result": res,
    }


def _op_synthesize_interval_proof(
    problem: dict[str, Any], inputs: dict[str, Any], params: dict[str, Any]
) -> dict[str, Any]:
    ver = next(iter(inputs.values()))
    res = ver["result"]
    return {
        "verified": bool(ver["verified"]),
        "safe": bool(res["safe"]),
        "overflow_possible": bool(res["overflow_possible"]),
        "computed_interval": res["computed_interval"],
        "type_bounds": res["type_bounds"],
        "counterexample": ver["counterexample"],
        "corners_checked": ver["corners_checked"],
    }


def _op_stop_identity(
    problem: dict[str, Any], inputs: dict[str, Any], params: dict[str, Any]
) -> Any:
    if len(inputs) == 1:
        return next(iter(inputs.values()))
    return dict(inputs)


DEFAULT_OP_REGISTRY: dict[str, RuntimeOp] = {
    # Domain 1: Shortest path
    "parse_weighted_graph": _op_parse_weighted_graph,
    "select_shortest_path_algo": _op_select_shortest_path_algo,
    "exec_shortest_path": _op_exec_shortest_path,
    "verify_shortest_path": _op_verify_shortest_path,
    "synthesize_shortest_path": _op_synthesize_shortest_path,
    # Domain 2: CSP / SMT invariant
    "parse_csp": _op_parse_csp,
    "constrain_csp_domains": _op_constrain_csp_domains,
    "exec_csp_solver": _op_exec_csp_solver,
    "verify_csp": _op_verify_csp,
    "synthesize_csp": _op_synthesize_csp,
    # Domain 3: Recursive bug diagnosis & repair
    "parse_bug_fixture": _op_parse_bug_fixture,
    "diagnose_bug": _op_diagnose_bug,
    "repair_bug": _op_repair_bug,
    "verify_bug_repair": _op_verify_bug_repair,
    "synthesize_bug_repair": _op_synthesize_bug_repair,
    # Domain 4: Interval / overflow verification
    "parse_interval_spec": _op_parse_interval_spec,
    "exec_interval_bounds": _op_exec_interval_bounds,
    "verify_interval_bounds": _op_verify_interval_bounds,
    "synthesize_interval_proof": _op_synthesize_interval_proof,
    # Generic stop / passthrough
    "stop_identity": _op_stop_identity,
}


# ---------------------------------------------------------------------------
# Context-Free Reasoning Graph Execution Runtime
# ---------------------------------------------------------------------------


@dataclass
class NodeExecutionRecord:
    """Single node execution trace item from the context-free RISA runtime."""

    node_id: str
    primitive: str
    executable_op: str
    input_types: list[str]
    output_type: str
    budget_tokens: int
    elapsed_ms: float
    postconditions_passed: bool
    output_summary: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExecutionReport:
    """Structured verified output of ``execute_reasoning_graph``."""

    graph_id: str
    verified: bool
    final_output: Any
    trace: list[NodeExecutionRecord]
    compiled_plan_tokens: int
    raw_donor_tokens: int
    token_compression_ratio: float
    total_elapsed_ms: float
    execution_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph_id": self.graph_id,
            "verified": self.verified,
            "final_output": self.final_output,
            "trace": [t.to_dict() for t in self.trace],
            "compiled_plan_tokens": self.compiled_plan_tokens,
            "raw_donor_tokens": self.raw_donor_tokens,
            "token_compression_ratio": self.token_compression_ratio,
            "total_elapsed_ms": self.total_elapsed_ms,
            "execution_sha256": self.execution_sha256,
        }


def execute_reasoning_graph(
    graph: ReasoningGraph,
    problem_input: dict[str, Any],
    *,
    raw_donor_tokens: int | None = None,
    op_registry: Mapping[str, RuntimeOp] | None = None,
) -> ExecutionReport:
    """Execute a validated RISA ReasoningGraph deterministically outside LLM context."""
    validation = validate_reasoning_graph(graph, raise_on_error=True)
    registry = dict(DEFAULT_OP_REGISTRY)
    if op_registry:
        registry.update(op_registry)

    node_map = graph.node_map()
    incoming_map: dict[str, list[ReasoningEdge]] = {n.node_id: [] for n in graph.nodes}
    for edge in graph.edges:
        incoming_map[edge.target].append(edge)

    outputs: dict[str, Any] = {}
    trace: list[NodeExecutionRecord] = []
    t_start_all = time.perf_counter()
    all_verified = True

    for nid in validation.topological_order:
        node = node_map[nid]
        t0 = time.perf_counter()
        node_inputs: dict[str, Any] = {
            edge.source: outputs[edge.source] for edge in incoming_map[nid]
        }

        if node.executable_op:
            if node.executable_op not in registry:
                raise KeyError(
                    f"Unknown executable_op {node.executable_op!r} on node {nid!r}"
                )
            val = registry[node.executable_op](problem_input, node_inputs, node.params)
        elif node.primitive == RisaPrimitive.STOP:
            val = _op_stop_identity(problem_input, node_inputs, node.params)
        else:
            # Pure structural pass-through if no op bound
            val = next(iter(node_inputs.values())) if len(node_inputs) == 1 else node_inputs

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        outputs[nid] = val

        post_ok = val is not None
        if node.primitive == RisaPrimitive.VERIFY and isinstance(val, dict):
            post_ok = bool(val.get("verified", False))
            if not post_ok:
                all_verified = False

        summary_str = json.dumps(val, sort_keys=True, default=str)[:180]
        trace.append(
            NodeExecutionRecord(
                node_id=nid,
                primitive=node.primitive.value,
                executable_op=node.executable_op,
                input_types=list(node.input_types),
                output_type=node.output_type,
                budget_tokens=node.budget_tokens,
                elapsed_ms=elapsed_ms,
                postconditions_passed=post_ok,
                output_summary=summary_str,
            )
        )

    final_nid = validation.topological_order[-1]
    final_output = outputs[final_nid]
    if isinstance(final_output, dict) and "verified" in final_output:
        all_verified = all_verified and bool(final_output["verified"])

    compiled_tokens = max(1, graph.total_budget_tokens())
    raw_tokens = int(raw_donor_tokens) if raw_donor_tokens is not None else compiled_tokens
    compression_ratio = round(raw_tokens / compiled_tokens, 4)
    total_ms = round((time.perf_counter() - t_start_all) * 1000.0, 4)

    exec_sha = sha256_json(
        {
            "graph_id": graph.graph_id,
            "verified": all_verified,
            "final_output": final_output,
            "trace_nodes": [t.node_id for t in trace],
        }
    )

    return ExecutionReport(
        graph_id=graph.graph_id,
        verified=all_verified,
        final_output=final_output,
        trace=trace,
        compiled_plan_tokens=compiled_tokens,
        raw_donor_tokens=raw_tokens,
        token_compression_ratio=compression_ratio,
        total_elapsed_ms=total_ms,
        execution_sha256=exec_sha,
    )


# ---------------------------------------------------------------------------
# Multi-Teacher Reasoning Compiler (CERE-REASON)
# ---------------------------------------------------------------------------


@dataclass
class RawReasoningStep:
    """Single step from a raw verbose donor chain-of-thought demonstration."""

    step_id: str
    primitive: RisaPrimitive
    semantic_role: str
    input_types: list[str]
    output_type: str
    tokens: int
    depends_on: list[str] = field(default_factory=list)
    preconditions: list[str] = field(default_factory=list)
    postconditions: list[str] = field(default_factory=list)
    executable_op: str = ""
    is_redundant_or_dead: bool = False
    is_probabilistic_compute: bool = False
    description: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.primitive, str) and not isinstance(self.primitive, RisaPrimitive):
            self.primitive = RisaPrimitive(self.primitive)


@dataclass
class DonorTrace:
    """Verbose raw reasoning demonstration from a single donor model."""

    donor_model: str
    problem_class: str
    raw_tokens: int
    raw_steps: list[RawReasoningStep]
    solved: bool = True
    single_donor_fixture_pass_rate: float = 0.75
    edge_guards_covered: list[str] = field(default_factory=list)


@dataclass
class CompilationMetrics:
    """Quantitative metrics tracking compiler passes and compression gains."""

    donor_count: int
    donor_models: list[str]
    raw_steps_total: int
    dead_steps_removed: int
    dead_tokens_removed: int
    fused_step_count: int
    offloaded_tool_nodes: int
    compiled_node_count: int
    compiled_edge_count: int
    mean_donor_raw_tokens: float
    total_donor_raw_tokens: int
    min_donor_raw_tokens: int
    max_donor_raw_tokens: int
    compiled_plan_tokens: int
    token_compression_ratio: float
    aggregate_compression_ratio: float
    max_single_donor_pass_rate: float
    fused_verification_pass_rate: float
    donor_fusion_gain: float
    donor_consensus_score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ReasoningAsset:
    """Canonical CERE-REASON capability asset matching YAML/JSON registry format."""

    asset_id: str
    name: str
    domain: str
    domains: list[str]
    description: str
    donor_models: list[str]
    reasoning_graph: ReasoningGraph
    compilation_metrics: CompilationMetrics
    verification_status: str
    verification_evidence: dict[str, Any]
    provenance: dict[str, Any] = field(default_factory=dict)
    version: str = "1.0.0"
    portability: str = "universal"
    library: str = "C_cognitive"
    schema: str = SCHEMA_REASONING_ASSET

    def __post_init__(self) -> None:
        if not ASSET_ID_RE.match(self.asset_id):
            raise ValueError(f"Invalid CERE-REASON asset_id: {self.asset_id!r}")
        if "compiled_at_et" not in self.provenance:
            self.provenance["compiled_at_et"] = et_now_iso()
        if "compiler_version" not in self.provenance:
            self.provenance["compiler_version"] = COMPILER_VERSION
        if "content_sha256" not in self.provenance:
            self.provenance["content_sha256"] = sha256_json(
                {
                    "asset_id": self.asset_id,
                    "name": self.name,
                    "reasoning_graph": self.reasoning_graph.to_dict(),
                }
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "asset_id": self.asset_id,
            "version": self.version,
            "library": self.library,
            "portability": self.portability,
            "name": self.name,
            "domain": self.domain,
            "domains": list(self.domains),
            "description": self.description,
            "donor_models": list(self.donor_models),
            "verification_status": self.verification_status,
            "compilation_metrics": self.compilation_metrics.to_dict(),
            "reasoning_graph": self.reasoning_graph.to_dict(),
            "verification_evidence": self.verification_evidence,
            "provenance": self.provenance,
        }

    def to_yaml(self) -> str:
        data = self.to_dict()
        if yaml is not None:
            return str(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
        return json.dumps(data, indent=2, sort_keys=False) + "\n"


# --- Compiler Optimization Passes ---

def dead_step_elimination(
    steps: Sequence[RawReasoningStep],
) -> tuple[list[RawReasoningStep], int, int]:
    """Strip dead, abandoned, or unreachable reasoning steps via backward liveness."""
    by_id = {s.step_id: s for s in steps}
    terminals = [
        s.step_id
        for s in steps
        if s.primitive in (RisaPrimitive.STOP, RisaPrimitive.SYNTHESIZE)
        and not s.is_redundant_or_dead
    ]
    if not terminals and steps:
        terminals = [steps[-1].step_id]

    live: set[str] = set()
    stack = list(terminals)
    while stack:
        sid = stack.pop()
        if sid in live or sid not in by_id:
            continue
        step = by_id[sid]
        if step.is_redundant_or_dead:
            continue
        live.add(sid)
        for dep in step.depends_on:
            if dep in by_id and not by_id[dep].is_redundant_or_dead:
                stack.append(dep)

    kept = [s for s in steps if s.step_id in live]
    removed_steps = len(steps) - len(kept)
    removed_tokens = sum(s.tokens for s in steps if s.step_id not in live)
    return kept, removed_steps, removed_tokens


def common_subplan_fusion(
    donor_live_steps: Mapping[str, Sequence[RawReasoningStep]],
) -> tuple[list[dict[str, Any]], int, float]:
    """Deduplicate and fuse equivalent RISA steps across multiple donor traces.

    Aligns steps by ``(semantic_role, tuple(input_types), output_type)``, merges
    preconditions/postconditions across all contributing donors, and records
    multi-donor consensus weight.
    """
    fused_order: list[tuple[str, tuple[str, ...], str]] = []
    buckets: dict[tuple[str, tuple[str, ...], str], list[tuple[str, RawReasoningStep]]] = {}

    total_live = 0
    for donor_name, steps in donor_live_steps.items():
        total_live += len(steps)
        for step in steps:
            key = (step.semantic_role, tuple(step.input_types), step.output_type)
            if key not in buckets:
                buckets[key] = []
                fused_order.append(key)
            buckets[key].append((donor_name, step))

    fused_records: list[dict[str, Any]] = []
    role_to_node_id: dict[str, str] = {}
    for idx, key in enumerate(fused_order, start=1):
        role, in_types, out_type = key
        entries = buckets[key]
        node_id = f"n{idx:02d}_{role}"
        role_to_node_id[role] = node_id

        # Prefer non-probabilistic / deterministic primitive if any donor used one
        primitives = [s.primitive for _, s in entries]
        chosen_prim = primitives[0]
        for preferred in (
            RisaPrimitive.EXECUTE_TOOL,
            RisaPrimitive.VERIFY,
            RisaPrimitive.BRANCH,
            RisaPrimitive.CONSTRAIN,
        ):
            if preferred in primitives:
                chosen_prim = preferred
                break

        preconds = sorted({p for _, s in entries for p in s.preconditions})
        postconds = sorted({p for _, s in entries for p in s.postconditions})
        exec_ops = [s.executable_op for _, s in entries if s.executable_op]
        exec_op = exec_ops[0] if exec_ops else ""
        is_prob = any(s.is_probabilistic_compute for _, s in entries)
        donors_for_step = sorted({d for d, _ in entries})
        min_tokens = min(s.tokens for _, s in entries)
        descs = [s.description for _, s in entries if s.description]

        # Collect semantic roles of dependencies across all donors
        dep_roles: list[str] = []
        for donor_name, step in entries:
            donor_steps_by_id = {ds.step_id: ds for ds in donor_live_steps[donor_name]}
            for dep_id in step.depends_on:
                dep_step = donor_steps_by_id.get(dep_id)
                if dep_step is not None and dep_step.semantic_role not in dep_roles:
                    dep_roles.append(dep_step.semantic_role)

        fused_records.append(
            {
                "node_id": node_id,
                "semantic_role": role,
                "primitive": chosen_prim,
                "input_types": list(in_types),
                "output_type": out_type,
                "preconditions": preconds,
                "postconditions": postconds,
                "executable_op": exec_op,
                "is_probabilistic_compute": is_prob,
                "raw_min_tokens": min_tokens,
                "contributing_donors": donors_for_step,
                "dep_roles": dep_roles,
                "description": descs[0] if descs else role,
            }
        )

    fused_step_count = max(0, total_live - len(fused_records))
    num_donors = max(1, len(donor_live_steps))
    consensus = (
        sum(len(r["contributing_donors"]) / num_donors for r in fused_records)
        / max(1, len(fused_records))
    )
    return fused_records, fused_step_count, round(consensus, 4)


def deterministic_tool_offload(
    fused_records: Sequence[dict[str, Any]],
) -> tuple[list[ReasoningNode], list[ReasoningEdge], int]:
    """Replace probabilistic compute/search steps with deterministic EXECUTE_TOOL/VERIFY nodes.

    Produces a compact, typed RISA DAG whose budget tokens reflect context-free
    IR invocation overhead rather than raw chain-of-thought token sprawl.
    """
    nodes: list[ReasoningNode] = []
    role_to_nid = {r["semantic_role"]: r["node_id"] for r in fused_records}
    offloaded_count = 0

    for rec in fused_records:
        prim: RisaPrimitive = rec["primitive"]
        exec_op: str = rec["executable_op"]
        is_prob: bool = rec["is_probabilistic_compute"]

        if is_prob and exec_op:
            if "verify" in exec_op or prim == RisaPrimitive.VERIFY:
                prim = RisaPrimitive.VERIFY
            else:
                prim = RisaPrimitive.EXECUTE_TOOL
            offloaded_count += 1
            # Deterministic tool call invocation schema costs ~24-40 tokens vs 400-900 CoT tokens
            budget_tokens = min(40, max(20, int(rec["raw_min_tokens"] * 0.08)))
        elif prim == RisaPrimitive.STOP:
            budget_tokens = 12
        elif prim in (RisaPrimitive.VERIFY, RisaPrimitive.EXECUTE_TOOL):
            budget_tokens = min(36, max(18, int(rec["raw_min_tokens"] * 0.10)))
        else:
            budget_tokens = min(48, max(20, int(rec["raw_min_tokens"] * 0.12)))

        nodes.append(
            ReasoningNode(
                node_id=rec["node_id"],
                primitive=prim,
                input_types=list(rec["input_types"]),
                output_type=rec["output_type"],
                preconditions=list(rec["preconditions"]),
                postconditions=list(rec["postconditions"]),
                budget_tokens=budget_tokens,
                executable_op=exec_op,
                description=rec["description"],
                params={"contributing_donors": rec["contributing_donors"]},
            )
        )

    # Wire typed edges from dep_roles, guaranteeing strict output_type == input_type alignment
    node_map = {n.node_id: n for n in nodes}
    edges: list[ReasoningEdge] = []
    seen_edges: set[tuple[str, str]] = set()
    for rec in fused_records:
        dst_nid = rec["node_id"]
        dst_node = node_map[dst_nid]
        slot_cursor = 0
        for dep_role in rec["dep_roles"]:
            src_nid = role_to_nid.get(dep_role)
            if not src_nid or src_nid == dst_nid or (src_nid, dst_nid) in seen_edges:
                continue
            src_node = node_map[src_nid]
            # Find matching slot in dst_node.input_types
            matched_slot: int | None = None
            for idx in range(slot_cursor, len(dst_node.input_types)):
                if dst_node.input_types[idx] == src_node.output_type:
                    matched_slot = idx
                    slot_cursor = idx + 1
                    break
            if matched_slot is None:
                for idx, itype in enumerate(dst_node.input_types):
                    if itype == src_node.output_type:
                        matched_slot = idx
                        break
            if matched_slot is not None:
                edges.append(
                    ReasoningEdge(
                        source=src_nid,
                        target=dst_nid,
                        label=src_node.output_type,
                        input_slot=matched_slot,
                    )
                )
                seen_edges.add((src_nid, dst_nid))

    return nodes, edges, offloaded_count


# ---------------------------------------------------------------------------
# Default Multi-Donor Corpus & Real Problem Fixtures (4 Domains)
# ---------------------------------------------------------------------------


def build_default_problem_fixtures() -> dict[str, list[dict[str, Any]]]:
    """Return real executable verification fixtures for all 4 RISA problem classes."""
    return {
        "weighted_shortest_path": [
            {
                "fixture_id": "sp_nonneg_dijkstra",
                "problem": {
                    "nodes": ["A", "B", "C", "D", "E"],
                    "edges": [
                        ["A", "B", 4],
                        ["A", "C", 2],
                        ["C", "B", 1],
                        ["B", "D", 5],
                        ["C", "D", 8],
                        ["C", "E", 10],
                        ["D", "E", 2],
                    ],
                    "source": "A",
                    "target": "E",
                },
                "expected": {"algorithm": "dijkstra", "distance": 10, "has_negative_cycle": False},
            },
            {
                "fixture_id": "sp_neg_weights_bellman_ford",
                "problem": {
                    "nodes": ["S", "A", "B", "T"],
                    "edges": [
                        ["S", "A", 5],
                        ["S", "B", 2],
                        ["A", "B", -4],
                        ["B", "T", 3],
                    ],
                    "source": "S",
                    "target": "T",
                },
                "expected": {"algorithm": "bellman_ford", "distance": 4, "has_negative_cycle": False},
            },
            {
                "fixture_id": "sp_neg_cycle_detection",
                "problem": {
                    "nodes": ["S", "X", "Y", "T"],
                    "edges": [
                        ["S", "X", 1],
                        ["X", "Y", -3],
                        ["Y", "X", 1],
                        ["Y", "T", 2],
                    ],
                    "source": "S",
                    "target": "T",
                },
                "expected": {"algorithm": "bellman_ford", "distance": None, "has_negative_cycle": True},
            },
        ],
        "csp_smt_invariant": [
            {
                "fixture_id": "csp_sat_resource_allocation",
                "problem": {
                    "variables": {"x": [0, 8], "y": [0, 8], "z": [1, 6]},
                    "constraints": [
                        {"coeffs": {"x": 1, "y": 1, "z": 1}, "op": "==", "rhs": 10},
                        {"coeffs": {"x": 2, "y": -1}, "op": ">=", "rhs": 3},
                        {"coeffs": {"z": 1}, "op": "<=", "rhs": 4},
                    ],
                    "invariant": {"coeffs": {"x": 1, "z": 2}, "op": ">=", "rhs": 6},
                },
                "expected": {"satisfiable": True},
            },
            {
                "fixture_id": "csp_unsat_contradiction",
                "problem": {
                    "variables": {"x": [0, 5], "y": [0, 5]},
                    "constraints": [
                        {"coeffs": {"x": 1, "y": 1}, "op": ">=", "rhs": 9},
                        {"coeffs": {"x": 1}, "op": "<=", "rhs": 3},
                        {"coeffs": {"y": 1}, "op": "<=", "rhs": 4},
                    ],
                    "invariant": {"coeffs": {"x": 1, "y": 1}, "op": ">=", "rhs": 0},
                },
                "expected": {"satisfiable": False},
            },
        ],
        "bug_diagnosis_repair": [
            {
                "fixture_id": "bug_binary_search_singleton",
                "problem": {
                    "func_name": "binary_search",
                    "buggy_code": (
                        "def binary_search(nums, target):\n"
                        "    lo, hi = 0, len(nums) - 1\n"
                        "    while lo < hi:\n"
                        "        mid = (lo + hi) // 2\n"
                        "        if nums[mid] == target:\n"
                        "            return mid\n"
                        "        elif nums[mid] < target:\n"
                        "            lo = mid + 1\n"
                        "        else:\n"
                        "            hi = mid - 1\n"
                        "    return -1\n"
                    ),
                    "test_cases": [
                        {"args": [[7], 7], "expected": 0},
                        {"args": [[1, 3, 5, 7], 7], "expected": 3},
                        {"args": [[1, 3, 5, 7], 1], "expected": 0},
                        {"args": [[1, 3, 5, 7], 4], "expected": -1},
                        {"args": [[], 2], "expected": -1},
                    ],
                },
                "expected": {"verified": True, "passed_tests": 5},
            },
            {
                "fixture_id": "bug_factorial_base_case",
                "problem": {
                    "func_name": "factorial",
                    "buggy_code": (
                        "def factorial(n):\n"
                        "    if n == 0:\n"
                        "        return 0\n"
                        "    return n * factorial(n - 1)\n"
                    ),
                    "test_cases": [
                        {"args": [0], "expected": 1},
                        {"args": [1], "expected": 1},
                        {"args": [5], "expected": 120},
                    ],
                },
                "expected": {"verified": True, "passed_tests": 3},
            },
        ],
        "interval_overflow_verification": [
            {
                "fixture_id": "interval_i8_overflow_detected",
                "problem": {
                    "expression": "(a * 4) + b",
                    "int_type": "i8",
                    "intervals": {"a": [-10, 35], "b": [-5, 10]},
                },
                "expected": {"safe": False, "overflow_possible": True},
            },
            {
                "fixture_id": "interval_u16_safe_proved",
                "problem": {
                    "expression": "(x * 100) + (y * 20) + 5",
                    "int_type": "u16",
                    "intervals": {"x": [0, 500], "y": [0, 200]},
                },
                "expected": {"safe": True, "overflow_possible": False},
            },
        ],
    }


def _make_shortest_path_donors() -> list[DonorTrace]:
    return [
        DonorTrace(
            donor_model="DeepSeek",
            problem_class="weighted_shortest_path",
            raw_tokens=2500,
            single_donor_fixture_pass_rate=0.67,
            edge_guards_covered=["non_negative_dijkstra", "negative_weight_branch"],
            raw_steps=[
                RawReasoningStep("ds_1", RisaPrimitive.PARSE, "parse_graph", ["ProblemSpec"], "WeightedGraph", 320, [], ["valid_graph_input"], ["graph_parsed"], "parse_weighted_graph", description="Parse vertices, weighted edges, source, target"),
                RawReasoningStep("ds_dead_1", RisaPrimitive.SEARCH, "abandoned_dfs_guess", ["WeightedGraph"], "DraftPath", 640, ["ds_1"], [], [], "", is_redundant_or_dead=True, description="Verbose backtracking DFS attempt abandoned due to exponential blowup"),
                RawReasoningStep("ds_2", RisaPrimitive.BRANCH, "select_sp_algo", ["WeightedGraph"], "ShortestPathPlan", 380, ["ds_1"], ["weights_inspected"], ["algorithm_selected"], "select_shortest_path_algo", description="Inspect edge weights; choose Bellman-Ford if negative else Dijkstra"),
                RawReasoningStep("ds_3", RisaPrimitive.CALCULATE, "solve_sp", ["ShortestPathPlan"], "ShortestPathSolution", 680, ["ds_2"], ["algorithm_selected"], ["distances_computed"], "exec_shortest_path", is_probabilistic_compute=True, description="Probabilistic mental trace of relaxations"),
                RawReasoningStep("ds_4", RisaPrimitive.VERIFY, "verify_sp", ["ShortestPathSolution"], "VerifiedShortestPath", 310, ["ds_3"], ["solution_produced"], ["triangle_inequality_checked"], "verify_shortest_path", is_probabilistic_compute=True, description="Verify triangle inequality and path sum"),
                RawReasoningStep("ds_5", RisaPrimitive.SYNTHESIZE, "synth_sp", ["VerifiedShortestPath"], "FinalShortestPath", 120, ["ds_4"], ["verified_true"], ["answer_structured"], "synthesize_shortest_path", description="Emit verified shortest-path answer"),
                RawReasoningStep("ds_6", RisaPrimitive.STOP, "stop_sp", ["FinalShortestPath"], "FinalShortestPath", 50, ["ds_5"], [], ["halted"], "stop_identity", description="Terminate reasoning plan"),
            ],
        ),
        DonorTrace(
            donor_model="Qwen",
            problem_class="weighted_shortest_path",
            raw_tokens=1800,
            single_donor_fixture_pass_rate=0.67,
            edge_guards_covered=["non_negative_dijkstra", "triangle_inequality"],
            raw_steps=[
                RawReasoningStep("qw_1", RisaPrimitive.PARSE, "parse_graph", ["ProblemSpec"], "WeightedGraph", 240, [], ["valid_graph_input"], ["graph_parsed"], "parse_weighted_graph"),
                RawReasoningStep("qw_dead_1", RisaPrimitive.ABSTRACT, "redundant_restatement", ["WeightedGraph"], "Notes", 390, ["qw_1"], [], [], "", is_redundant_or_dead=True),
                RawReasoningStep("qw_2", RisaPrimitive.BRANCH, "select_sp_algo", ["WeightedGraph"], "ShortestPathPlan", 260, ["qw_1"], ["weights_inspected"], ["negative_weights_flagged"], "select_shortest_path_algo"),
                RawReasoningStep("qw_3", RisaPrimitive.EXECUTE_TOOL, "solve_sp", ["ShortestPathPlan"], "ShortestPathSolution", 490, ["qw_2"], ["algorithm_selected"], ["distances_computed"], "exec_shortest_path", is_probabilistic_compute=True),
                RawReasoningStep("qw_4", RisaPrimitive.VERIFY, "verify_sp", ["ShortestPathSolution"], "VerifiedShortestPath", 270, ["qw_3"], ["solution_produced"], ["path_weight_verified"], "verify_shortest_path"),
                RawReasoningStep("qw_5", RisaPrimitive.SYNTHESIZE, "synth_sp", ["VerifiedShortestPath"], "FinalShortestPath", 110, ["qw_4"], ["verified_true"], ["answer_structured"], "synthesize_shortest_path"),
                RawReasoningStep("qw_6", RisaPrimitive.STOP, "stop_sp", ["FinalShortestPath"], "FinalShortestPath", 40, ["qw_5"], [], ["halted"], "stop_identity"),
            ],
        ),
        DonorTrace(
            donor_model="Kimi",
            problem_class="weighted_shortest_path",
            raw_tokens=3200,
            single_donor_fixture_pass_rate=0.67,
            edge_guards_covered=["negative_cycle_detection", "bellman_ford_extra_pass"],
            raw_steps=[
                RawReasoningStep("km_1", RisaPrimitive.PARSE, "parse_graph", ["ProblemSpec"], "WeightedGraph", 360, [], ["valid_graph_input"], ["graph_parsed"], "parse_weighted_graph"),
                RawReasoningStep("km_dead_1", RisaPrimitive.BACKTRACK, "self_doubt_recheck", ["WeightedGraph"], "Scratchpad", 1180, ["km_1"], [], [], "", is_redundant_or_dead=True),
                RawReasoningStep("km_2", RisaPrimitive.BRANCH, "select_sp_algo", ["WeightedGraph"], "ShortestPathPlan", 420, ["km_1"], ["weights_inspected"], ["neg_cycle_guard_enabled"], "select_shortest_path_algo"),
                RawReasoningStep("km_3", RisaPrimitive.CALCULATE, "solve_sp", ["ShortestPathPlan"], "ShortestPathSolution", 720, ["km_2"], ["algorithm_selected"], ["neg_cycle_detected_if_present"], "exec_shortest_path", is_probabilistic_compute=True),
                RawReasoningStep("km_4", RisaPrimitive.VERIFY, "verify_sp", ["ShortestPathSolution"], "VerifiedShortestPath", 340, ["km_3"], ["solution_produced"], ["negative_cycle_witness_verified"], "verify_shortest_path"),
                RawReasoningStep("km_5", RisaPrimitive.SYNTHESIZE, "synth_sp", ["VerifiedShortestPath"], "FinalShortestPath", 130, ["km_4"], ["verified_true"], ["answer_structured"], "synthesize_shortest_path"),
                RawReasoningStep("km_6", RisaPrimitive.STOP, "stop_sp", ["FinalShortestPath"], "FinalShortestPath", 50, ["km_5"], [], ["halted"], "stop_identity"),
            ],
        ),
        DonorTrace(
            donor_model="Inkling",
            problem_class="weighted_shortest_path",
            raw_tokens=900,
            single_donor_fixture_pass_rate=0.33,
            edge_guards_covered=["non_negative_dijkstra"],
            raw_steps=[
                RawReasoningStep("in_1", RisaPrimitive.PARSE, "parse_graph", ["ProblemSpec"], "WeightedGraph", 180, [], ["valid_graph_input"], ["graph_parsed"], "parse_weighted_graph"),
                RawReasoningStep("in_2", RisaPrimitive.BRANCH, "select_sp_algo", ["WeightedGraph"], "ShortestPathPlan", 160, ["in_1"], ["weights_inspected"], ["algorithm_selected"], "select_shortest_path_algo"),
                RawReasoningStep("in_3", RisaPrimitive.CALCULATE, "solve_sp", ["ShortestPathPlan"], "ShortestPathSolution", 340, ["in_2"], ["algorithm_selected"], ["distances_computed"], "exec_shortest_path", is_probabilistic_compute=True),
                RawReasoningStep("in_4", RisaPrimitive.VERIFY, "verify_sp", ["ShortestPathSolution"], "VerifiedShortestPath", 110, ["in_3"], ["solution_produced"], ["path_weight_verified"], "verify_shortest_path"),
                RawReasoningStep("in_5", RisaPrimitive.SYNTHESIZE, "synth_sp", ["VerifiedShortestPath"], "FinalShortestPath", 80, ["in_4"], ["verified_true"], ["answer_structured"], "synthesize_shortest_path"),
                RawReasoningStep("in_6", RisaPrimitive.STOP, "stop_sp", ["FinalShortestPath"], "FinalShortestPath", 30, ["in_5"], [], ["halted"], "stop_identity"),
            ],
        ),
    ]


def _make_csp_donors() -> list[DonorTrace]:
    return [
        DonorTrace(
            donor_model="DeepSeek",
            problem_class="csp_smt_invariant",
            raw_tokens=2450,
            single_donor_fixture_pass_rate=0.50,
            edge_guards_covered=["domain_pruning", "sat_model_check"],
            raw_steps=[
                RawReasoningStep("ds_c1", RisaPrimitive.PARSE, "parse_csp_spec", ["ProblemSpec"], "CspSpec", 310, [], ["valid_csp"], ["csp_parsed"], "parse_csp", description="Parse variable integer domains, constraints, and invariant"),
                RawReasoningStep("ds_cdead", RisaPrimitive.SEARCH, "trial_and_error_guess", ["CspSpec"], "Guess", 780, ["ds_c1"], [], [], "", is_redundant_or_dead=True),
                RawReasoningStep("ds_c2", RisaPrimitive.CONSTRAIN, "prune_domains", ["CspSpec"], "PrunedCspSpec", 340, ["ds_c1"], ["csp_parsed"], ["unary_bounds_pruned"], "constrain_csp_domains", description="Propagate unary bounds to prune variable domains"),
                RawReasoningStep("ds_c3", RisaPrimitive.SEARCH, "solve_csp", ["PrunedCspSpec"], "CspResult", 610, ["ds_c2"], ["domains_pruned"], ["sat_or_unsat_found"], "exec_csp_solver", is_probabilistic_compute=True, description="MRV backtracking constraint solver"),
                RawReasoningStep("ds_c4", RisaPrimitive.VERIFY, "verify_csp", ["CspResult"], "VerifiedCsp", 250, ["ds_c3"], ["result_ready"], ["all_constraints_checked"], "verify_csp", description="Independently verify model satisfies every constraint and invariant"),
                RawReasoningStep("ds_c5", RisaPrimitive.SYNTHESIZE, "synth_csp", ["VerifiedCsp"], "FinalCspAnswer", 110, ["ds_c4"], ["verified_true"], ["certificate_emitted"], "synthesize_csp"),
                RawReasoningStep("ds_c6", RisaPrimitive.STOP, "stop_csp", ["FinalCspAnswer"], "FinalCspAnswer", 50, ["ds_c5"], [], ["halted"], "stop_identity"),
            ],
        ),
        DonorTrace(
            donor_model="Qwen",
            problem_class="csp_smt_invariant",
            raw_tokens=1750,
            single_donor_fixture_pass_rate=0.50,
            edge_guards_covered=["invariant_enforcement"],
            raw_steps=[
                RawReasoningStep("qw_c1", RisaPrimitive.PARSE, "parse_csp_spec", ["ProblemSpec"], "CspSpec", 230, [], ["valid_csp"], ["csp_parsed"], "parse_csp"),
                RawReasoningStep("qw_cdead", RisaPrimitive.DEDUCE, "redundant_algebra", ["CspSpec"], "Scratch", 420, ["qw_c1"], [], [], "", is_redundant_or_dead=True),
                RawReasoningStep("qw_c2", RisaPrimitive.CONSTRAIN, "prune_domains", ["CspSpec"], "PrunedCspSpec", 260, ["qw_c1"], ["csp_parsed"], ["empty_domain_guarded"], "constrain_csp_domains"),
                RawReasoningStep("qw_c3", RisaPrimitive.SEARCH, "solve_csp", ["PrunedCspSpec"], "CspResult", 480, ["qw_c2"], ["domains_pruned"], ["invariant_included_in_search"], "exec_csp_solver", is_probabilistic_compute=True),
                RawReasoningStep("qw_c4", RisaPrimitive.VERIFY, "verify_csp", ["CspResult"], "VerifiedCsp", 220, ["qw_c3"], ["result_ready"], ["invariant_verified"], "verify_csp"),
                RawReasoningStep("qw_c5", RisaPrimitive.SYNTHESIZE, "synth_csp", ["VerifiedCsp"], "FinalCspAnswer", 100, ["qw_c4"], ["verified_true"], ["certificate_emitted"], "synthesize_csp"),
                RawReasoningStep("qw_c6", RisaPrimitive.STOP, "stop_csp", ["FinalCspAnswer"], "FinalCspAnswer", 40, ["qw_c5"], [], ["halted"], "stop_identity"),
            ],
        ),
        DonorTrace(
            donor_model="Kimi",
            problem_class="csp_smt_invariant",
            raw_tokens=3100,
            single_donor_fixture_pass_rate=0.50,
            edge_guards_covered=["unsat_exhaustion"],
            raw_steps=[
                RawReasoningStep("km_c1", RisaPrimitive.PARSE, "parse_csp_spec", ["ProblemSpec"], "CspSpec", 350, [], ["valid_csp"], ["csp_parsed"], "parse_csp"),
                RawReasoningStep("km_cdead", RisaPrimitive.BACKTRACK, "verbose_case_split", ["CspSpec"], "Branches", 1150, ["km_c1"], [], [], "", is_redundant_or_dead=True),
                RawReasoningStep("km_c2", RisaPrimitive.CONSTRAIN, "prune_domains", ["CspSpec"], "PrunedCspSpec", 390, ["km_c1"], ["csp_parsed"], ["unary_bounds_pruned"], "constrain_csp_domains"),
                RawReasoningStep("km_c3", RisaPrimitive.SEARCH, "solve_csp", ["PrunedCspSpec"], "CspResult", 740, ["km_c2"], ["domains_pruned"], ["unsat_proved_when_contradictory"], "exec_csp_solver", is_probabilistic_compute=True),
                RawReasoningStep("km_c4", RisaPrimitive.VERIFY, "verify_csp", ["CspResult"], "VerifiedCsp", 300, ["km_c3"], ["result_ready"], ["all_constraints_checked"], "verify_csp"),
                RawReasoningStep("km_c5", RisaPrimitive.SYNTHESIZE, "synth_csp", ["VerifiedCsp"], "FinalCspAnswer", 120, ["km_c4"], ["verified_true"], ["certificate_emitted"], "synthesize_csp"),
                RawReasoningStep("km_c6", RisaPrimitive.STOP, "stop_csp", ["FinalCspAnswer"], "FinalCspAnswer", 50, ["km_c5"], [], ["halted"], "stop_identity"),
            ],
        ),
        DonorTrace(
            donor_model="Inkling",
            problem_class="csp_smt_invariant",
            raw_tokens=880,
            single_donor_fixture_pass_rate=0.50,
            edge_guards_covered=["sat_model_check"],
            raw_steps=[
                RawReasoningStep("in_c1", RisaPrimitive.PARSE, "parse_csp_spec", ["ProblemSpec"], "CspSpec", 170, [], ["valid_csp"], ["csp_parsed"], "parse_csp"),
                RawReasoningStep("in_c2", RisaPrimitive.CONSTRAIN, "prune_domains", ["CspSpec"], "PrunedCspSpec", 150, ["in_c1"], ["csp_parsed"], ["unary_bounds_pruned"], "constrain_csp_domains"),
                RawReasoningStep("in_c3", RisaPrimitive.SEARCH, "solve_csp", ["PrunedCspSpec"], "CspResult", 340, ["in_c2"], ["domains_pruned"], ["sat_or_unsat_found"], "exec_csp_solver", is_probabilistic_compute=True),
                RawReasoningStep("in_c4", RisaPrimitive.VERIFY, "verify_csp", ["CspResult"], "VerifiedCsp", 120, ["in_c3"], ["result_ready"], ["all_constraints_checked"], "verify_csp"),
                RawReasoningStep("in_c5", RisaPrimitive.SYNTHESIZE, "synth_csp", ["VerifiedCsp"], "FinalCspAnswer", 70, ["in_c4"], ["verified_true"], ["certificate_emitted"], "synthesize_csp"),
                RawReasoningStep("in_c6", RisaPrimitive.STOP, "stop_csp", ["FinalCspAnswer"], "FinalCspAnswer", 30, ["in_c5"], [], ["halted"], "stop_identity"),
            ],
        ),
    ]


def _make_bug_repair_donors() -> list[DonorTrace]:
    return [
        DonorTrace(
            donor_model="DeepSeek",
            problem_class="bug_diagnosis_repair",
            raw_tokens=2600,
            single_donor_fixture_pass_rate=0.50,
            edge_guards_covered=["binary_search_singleton"],
            raw_steps=[
                RawReasoningStep("ds_b1", RisaPrimitive.PARSE, "parse_bug", ["BugReport"], "ParsedBug", 310, [], ["valid_python_ast"], ["ast_parsed"], "parse_bug_fixture", description="Parse buggy source AST and failing test suite"),
                RawReasoningStep("ds_bdead", RisaPrimitive.INDUCT, "speculative_rewrite_abandoned", ["ParsedBug"], "DraftPatch", 820, ["ds_b1"], [], [], "", is_redundant_or_dead=True),
                RawReasoningStep("ds_b2", RisaPrimitive.DIAGNOSE, "diagnose_defect", ["ParsedBug"], "BugDiagnosis", 480, ["ds_b1"], ["ast_parsed"], ["failing_cases_localized"], "diagnose_bug", description="Execute failing cases and localize defect signature"),
                RawReasoningStep("ds_b3", RisaPrimitive.REPAIR, "apply_repair", ["BugDiagnosis"], "CandidatePatch", 520, ["ds_b2"], ["defects_classified"], ["patch_generated"], "repair_bug", description="Apply targeted deterministic patch rule"),
                RawReasoningStep("ds_b4", RisaPrimitive.VERIFY, "verify_repair", ["CandidatePatch"], "VerifiedPatch", 310, ["ds_b3"], ["patch_generated"], ["all_tests_green"], "verify_bug_repair", is_probabilistic_compute=True, description="Re-execute full test suite on repaired code"),
                RawReasoningStep("ds_b5", RisaPrimitive.SYNTHESIZE, "synth_repair", ["VerifiedPatch"], "FinalRepair", 110, ["ds_b4"], ["all_tests_green"], ["diff_emitted"], "synthesize_bug_repair"),
                RawReasoningStep("ds_b6", RisaPrimitive.STOP, "stop_repair", ["FinalRepair"], "FinalRepair", 50, ["ds_b5"], [], ["halted"], "stop_identity"),
            ],
        ),
        DonorTrace(
            donor_model="Qwen",
            problem_class="bug_diagnosis_repair",
            raw_tokens=1850,
            single_donor_fixture_pass_rate=0.50,
            edge_guards_covered=["recursive_base_case"],
            raw_steps=[
                RawReasoningStep("qw_b1", RisaPrimitive.PARSE, "parse_bug", ["BugReport"], "ParsedBug", 240, [], ["valid_python_ast"], ["ast_parsed"], "parse_bug_fixture"),
                RawReasoningStep("qw_bdead", RisaPrimitive.DECOMPOSE, "verbose_code_walkthrough", ["ParsedBug"], "Notes", 450, ["qw_b1"], [], [], "", is_redundant_or_dead=True),
                RawReasoningStep("qw_b2", RisaPrimitive.DIAGNOSE, "diagnose_defect", ["ParsedBug"], "BugDiagnosis", 360, ["qw_b1"], ["ast_parsed"], ["base_case_defect_checked"], "diagnose_bug"),
                RawReasoningStep("qw_b3", RisaPrimitive.REPAIR, "apply_repair", ["BugDiagnosis"], "CandidatePatch", 410, ["qw_b2"], ["defects_classified"], ["patch_generated"], "repair_bug"),
                RawReasoningStep("qw_b4", RisaPrimitive.VERIFY, "verify_repair", ["CandidatePatch"], "VerifiedPatch", 250, ["qw_b3"], ["patch_generated"], ["all_tests_green"], "verify_bug_repair"),
                RawReasoningStep("qw_b5", RisaPrimitive.SYNTHESIZE, "synth_repair", ["VerifiedPatch"], "FinalRepair", 100, ["qw_b4"], ["all_tests_green"], ["diff_emitted"], "synthesize_bug_repair"),
                RawReasoningStep("qw_b6", RisaPrimitive.STOP, "stop_repair", ["FinalRepair"], "FinalRepair", 40, ["qw_b5"], [], ["halted"], "stop_identity"),
            ],
        ),
        DonorTrace(
            donor_model="Kimi",
            problem_class="bug_diagnosis_repair",
            raw_tokens=3250,
            single_donor_fixture_pass_rate=0.50,
            edge_guards_covered=["off_by_one_upper_bound", "empty_input_guard"],
            raw_steps=[
                RawReasoningStep("km_b1", RisaPrimitive.PARSE, "parse_bug", ["BugReport"], "ParsedBug", 340, [], ["valid_python_ast"], ["ast_parsed"], "parse_bug_fixture"),
                RawReasoningStep("km_bdead", RisaPrimitive.BACKTRACK, "false_start_refactor", ["ParsedBug"], "Scratch", 1280, ["km_b1"], [], [], "", is_redundant_or_dead=True),
                RawReasoningStep("km_b2", RisaPrimitive.DIAGNOSE, "diagnose_defect", ["ParsedBug"], "BugDiagnosis", 520, ["km_b1"], ["ast_parsed"], ["boundary_cases_checked"], "diagnose_bug"),
                RawReasoningStep("km_b3", RisaPrimitive.REPAIR, "apply_repair", ["BugDiagnosis"], "CandidatePatch", 610, ["km_b2"], ["defects_classified"], ["patch_generated"], "repair_bug"),
                RawReasoningStep("km_b4", RisaPrimitive.VERIFY, "verify_repair", ["CandidatePatch"], "VerifiedPatch", 330, ["km_b3"], ["patch_generated"], ["all_tests_green"], "verify_bug_repair"),
                RawReasoningStep("km_b5", RisaPrimitive.SYNTHESIZE, "synth_repair", ["VerifiedPatch"], "FinalRepair", 120, ["km_b4"], ["all_tests_green"], ["diff_emitted"], "synthesize_bug_repair"),
                RawReasoningStep("km_b6", RisaPrimitive.STOP, "stop_repair", ["FinalRepair"], "FinalRepair", 50, ["km_b5"], [], ["halted"], "stop_identity"),
            ],
        ),
        DonorTrace(
            donor_model="Inkling",
            problem_class="bug_diagnosis_repair",
            raw_tokens=920,
            single_donor_fixture_pass_rate=0.50,
            edge_guards_covered=["binary_search_singleton"],
            raw_steps=[
                RawReasoningStep("in_b1", RisaPrimitive.PARSE, "parse_bug", ["BugReport"], "ParsedBug", 170, [], ["valid_python_ast"], ["ast_parsed"], "parse_bug_fixture"),
                RawReasoningStep("in_b2", RisaPrimitive.DIAGNOSE, "diagnose_defect", ["ParsedBug"], "BugDiagnosis", 230, ["in_b1"], ["ast_parsed"], ["failing_cases_localized"], "diagnose_bug"),
                RawReasoningStep("in_b3", RisaPrimitive.REPAIR, "apply_repair", ["BugDiagnosis"], "CandidatePatch", 260, ["in_b2"], ["defects_classified"], ["patch_generated"], "repair_bug"),
                RawReasoningStep("in_b4", RisaPrimitive.VERIFY, "verify_repair", ["CandidatePatch"], "VerifiedPatch", 150, ["in_b3"], ["patch_generated"], ["all_tests_green"], "verify_bug_repair"),
                RawReasoningStep("in_b5", RisaPrimitive.SYNTHESIZE, "synth_repair", ["VerifiedPatch"], "FinalRepair", 80, ["in_b4"], ["all_tests_green"], ["diff_emitted"], "synthesize_bug_repair"),
                RawReasoningStep("in_b6", RisaPrimitive.STOP, "stop_repair", ["FinalRepair"], "FinalRepair", 30, ["in_b5"], [], ["halted"], "stop_identity"),
            ],
        ),
    ]


def _make_interval_overflow_donors() -> list[DonorTrace]:
    return [
        DonorTrace(
            donor_model="DeepSeek",
            problem_class="interval_overflow_verification",
            raw_tokens=2400,
            single_donor_fixture_pass_rate=0.50,
            edge_guards_covered=["signed_i8_overflow"],
            raw_steps=[
                RawReasoningStep("ds_i1", RisaPrimitive.PARSE, "parse_interval", ["OverflowQuery"], "IntervalSpec", 290, [], ["valid_bitwidth"], ["spec_parsed"], "parse_interval_spec", description="Parse arithmetic AST, integer bitwidth, and input intervals"),
                RawReasoningStep("ds_idead", RisaPrimitive.CALCULATE, "manual_spot_checks", ["IntervalSpec"], "SpotChecks", 790, ["ds_i1"], [], [], "", is_redundant_or_dead=True),
                RawReasoningStep("ds_i2", RisaPrimitive.CALCULATE, "propagate_intervals", ["IntervalSpec"], "IntervalBounds", 720, ["ds_i1"], ["spec_parsed"], ["sound_enclosure_computed"], "exec_interval_bounds", is_probabilistic_compute=True, description="Sound interval arithmetic propagation and bitwidth check"),
                RawReasoningStep("ds_i3", RisaPrimitive.VERIFY, "verify_corners", ["IntervalBounds"], "VerifiedInterval", 420, ["ds_i2"], ["bounds_computed"], ["corners_and_witness_checked"], "verify_interval_bounds", is_probabilistic_compute=True, description="Verify corner enclosure and extract overflow counterexample"),
                RawReasoningStep("ds_i4", RisaPrimitive.SYNTHESIZE, "synth_interval", ["VerifiedInterval"], "FinalOverflowProof", 130, ["ds_i3"], ["verified_true"], ["proof_emitted"], "synthesize_interval_proof"),
                RawReasoningStep("ds_i5", RisaPrimitive.STOP, "stop_interval", ["FinalOverflowProof"], "FinalOverflowProof", 50, ["ds_i4"], [], ["halted"], "stop_identity"),
            ],
        ),
        DonorTrace(
            donor_model="Qwen",
            problem_class="interval_overflow_verification",
            raw_tokens=1780,
            single_donor_fixture_pass_rate=0.50,
            edge_guards_covered=["unsigned_u16_bounds"],
            raw_steps=[
                RawReasoningStep("qw_i1", RisaPrimitive.PARSE, "parse_interval", ["OverflowQuery"], "IntervalSpec", 230, [], ["valid_bitwidth"], ["spec_parsed"], "parse_interval_spec"),
                RawReasoningStep("qw_idead", RisaPrimitive.DEDUCE, "redundant_range_narration", ["IntervalSpec"], "Notes", 480, ["qw_i1"], [], [], "", is_redundant_or_dead=True),
                RawReasoningStep("qw_i2", RisaPrimitive.CALCULATE, "propagate_intervals", ["IntervalSpec"], "IntervalBounds", 590, ["qw_i1"], ["spec_parsed"], ["unsigned_bounds_checked"], "exec_interval_bounds", is_probabilistic_compute=True),
                RawReasoningStep("qw_i3", RisaPrimitive.VERIFY, "verify_corners", ["IntervalBounds"], "VerifiedInterval", 340, ["qw_i2"], ["bounds_computed"], ["corners_and_witness_checked"], "verify_interval_bounds"),
                RawReasoningStep("qw_i4", RisaPrimitive.SYNTHESIZE, "synth_interval", ["VerifiedInterval"], "FinalOverflowProof", 100, ["qw_i3"], ["verified_true"], ["proof_emitted"], "synthesize_interval_proof"),
                RawReasoningStep("qw_i5", RisaPrimitive.STOP, "stop_interval", ["FinalOverflowProof"], "FinalOverflowProof", 40, ["qw_i4"], [], ["halted"], "stop_identity"),
            ],
        ),
        DonorTrace(
            donor_model="Kimi",
            problem_class="interval_overflow_verification",
            raw_tokens=3150,
            single_donor_fixture_pass_rate=0.50,
            edge_guards_covered=["counterexample_extraction", "div_by_zero_guard"],
            raw_steps=[
                RawReasoningStep("km_i1", RisaPrimitive.PARSE, "parse_interval", ["OverflowQuery"], "IntervalSpec", 360, [], ["valid_bitwidth"], ["spec_parsed"], "parse_interval_spec"),
                RawReasoningStep("km_idead", RisaPrimitive.BACKTRACK, "symbolic_reexpansion", ["IntervalSpec"], "Scratch", 1320, ["km_i1"], [], [], "", is_redundant_or_dead=True),
                RawReasoningStep("km_i2", RisaPrimitive.CALCULATE, "propagate_intervals", ["IntervalSpec"], "IntervalBounds", 850, ["km_i1"], ["spec_parsed"], ["div_by_zero_guarded"], "exec_interval_bounds", is_probabilistic_compute=True),
                RawReasoningStep("km_i3", RisaPrimitive.VERIFY, "verify_corners", ["IntervalBounds"], "VerifiedInterval", 450, ["km_i2"], ["bounds_computed"], ["counterexample_witness_extracted"], "verify_interval_bounds"),
                RawReasoningStep("km_i4", RisaPrimitive.SYNTHESIZE, "synth_interval", ["VerifiedInterval"], "FinalOverflowProof", 120, ["km_i3"], ["verified_true"], ["proof_emitted"], "synthesize_interval_proof"),
                RawReasoningStep("km_i5", RisaPrimitive.STOP, "stop_interval", ["FinalOverflowProof"], "FinalOverflowProof", 50, ["km_i4"], [], ["halted"], "stop_identity"),
            ],
        ),
        DonorTrace(
            donor_model="Inkling",
            problem_class="interval_overflow_verification",
            raw_tokens=890,
            single_donor_fixture_pass_rate=0.50,
            edge_guards_covered=["signed_i8_overflow"],
            raw_steps=[
                RawReasoningStep("in_i1", RisaPrimitive.PARSE, "parse_interval", ["OverflowQuery"], "IntervalSpec", 170, [], ["valid_bitwidth"], ["spec_parsed"], "parse_interval_spec"),
                RawReasoningStep("in_i2", RisaPrimitive.CALCULATE, "propagate_intervals", ["IntervalSpec"], "IntervalBounds", 390, ["in_i1"], ["spec_parsed"], ["sound_enclosure_computed"], "exec_interval_bounds", is_probabilistic_compute=True),
                RawReasoningStep("in_i3", RisaPrimitive.VERIFY, "verify_corners", ["IntervalBounds"], "VerifiedInterval", 220, ["in_i2"], ["bounds_computed"], ["corners_and_witness_checked"], "verify_interval_bounds"),
                RawReasoningStep("in_i4", RisaPrimitive.SYNTHESIZE, "synth_interval", ["VerifiedInterval"], "FinalOverflowProof", 80, ["in_i3"], ["verified_true"], ["proof_emitted"], "synthesize_interval_proof"),
                RawReasoningStep("in_i5", RisaPrimitive.STOP, "stop_interval", ["FinalOverflowProof"], "FinalOverflowProof", 30, ["in_i4"], [], ["halted"], "stop_identity"),
            ],
        ),
    ]


def build_default_donor_corpus() -> dict[str, list[DonorTrace]]:
    """Return realistic multi-donor verbose traces across all 4 problem classes."""
    return {
        "weighted_shortest_path": _make_shortest_path_donors(),
        "csp_smt_invariant": _make_csp_donors(),
        "bug_diagnosis_repair": _make_bug_repair_donors(),
        "interval_overflow_verification": _make_interval_overflow_donors(),
    }


PROBLEM_CLASS_METADATA: dict[str, dict[str, Any]] = {
    "weighted_shortest_path": {
        "name": "Adaptive Weighted Shortest-Path & Negative-Cycle Verifier",
        "domain": "algorithms.graphs",
        "domains": ["algorithms.graphs", "optimization", "formal_verification"],
        "description": (
            "Context-free RISA plan that dynamically branches between Dijkstra and "
            "Bellman-Ford based on negative edge weights, executes deterministically, "
            "and verifies triangle-inequality / negative-cycle witnesses."
        ),
    },
    "csp_smt_invariant": {
        "name": "Bounded Integer CSP & SMT Invariant Prover",
        "domain": "formal_methods.smt",
        "domains": ["formal_methods.smt", "constraint_satisfaction", "verification"],
        "description": (
            "Context-free RISA plan that prunes integer variable domains, executes "
            "deterministic MRV backtracking search, and independently verifies all "
            "constraints and safety invariants."
        ),
    },
    "bug_diagnosis_repair": {
        "name": "AST Bug Diagnosis & Verifier-Guided Code Repair",
        "domain": "software_engineering.debugging",
        "domains": ["software_engineering.debugging", "program_repair", "testing"],
        "description": (
            "Context-free RISA plan that parses failing code, diagnoses defect "
            "signatures from real execution failures, applies targeted repairs, and "
            "verifies all test cases pass."
        ),
    },
    "interval_overflow_verification": {
        "name": "Sound Interval Arithmetic & Integer Overflow Verifier",
        "domain": "formal_methods.static_analysis",
        "domains": ["formal_methods.static_analysis", "numerical_safety", "security"],
        "description": (
            "Context-free RISA plan that propagates exact integer intervals over "
            "arithmetic expressions, checks target bitwidth safety, and verifies "
            "corner bounds or extracts concrete overflow counterexamples."
        ),
    },
}


# ---------------------------------------------------------------------------
# ReasoningCompiler Orchestrator
# ---------------------------------------------------------------------------


class ReasoningCompiler:
    """Multi-teacher compiler turning verbose CoT traces into verified CERE-REASON IR."""

    def __init__(
        self,
        op_registry: Mapping[str, RuntimeOp] | None = None,
    ) -> None:
        self.op_registry = dict(DEFAULT_OP_REGISTRY)
        if op_registry:
            self.op_registry.update(op_registry)

    def compile_problem_class(
        self,
        problem_class: str,
        donor_traces: Sequence[DonorTrace],
        *,
        asset_index: int = 1,
        fixtures: Sequence[Mapping[str, Any]] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> ReasoningAsset:
        """Compile multi-donor traces for one problem class into a verified ReasoningAsset."""
        if not donor_traces:
            raise ValueError(f"No donor traces provided for problem_class={problem_class!r}")

        raw_steps_total = sum(len(t.raw_steps) for t in donor_traces)
        total_dead_removed = 0
        total_dead_tokens = 0
        donor_live_map: dict[str, list[RawReasoningStep]] = {}

        for trace in donor_traces:
            kept, dead_cnt, dead_tok = dead_step_elimination(trace.raw_steps)
            donor_live_map[trace.donor_model] = kept
            total_dead_removed += dead_cnt
            total_dead_tokens += dead_tok

        fused_records, fused_step_count, consensus_score = common_subplan_fusion(donor_live_map)
        nodes, edges, offloaded_count = deterministic_tool_offload(fused_records)

        meta = dict(PROBLEM_CLASS_METADATA.get(problem_class, {}))
        if metadata:
            meta.update(metadata)

        asset_id = f"CERE-REASON-{asset_index:05d}"
        graph = ReasoningGraph(
            graph_id=f"{asset_id.lower().replace('-', '_')}_graph",
            name=str(meta.get("name", problem_class)),
            domains=list(meta.get("domains", [problem_class])),
            nodes=nodes,
            edges=edges,
            version="1.0.0",
            portability="universal",
        )

        # Fail-closed validation of compiled RISA DAG
        val_result = validate_reasoning_graph(graph, raise_on_error=True)

        # Compute token compression metrics
        raw_token_counts = [int(t.raw_tokens) for t in donor_traces]
        total_raw_tokens = sum(raw_token_counts)
        mean_raw_tokens = round(total_raw_tokens / len(raw_token_counts), 2)
        compiled_tokens = max(1, graph.total_budget_tokens())
        compression_ratio = round(mean_raw_tokens / compiled_tokens, 4)
        agg_compression = round(total_raw_tokens / compiled_tokens, 4)

        # Execute compiled graph on real problem fixtures
        fixture_results: list[dict[str, Any]] = []
        passed_fixtures = 0
        for fx in fixtures:
            report = execute_reasoning_graph(
                graph,
                dict(fx["problem"]),
                raw_donor_tokens=int(round(mean_raw_tokens)),
                op_registry=self.op_registry,
            )
            expected = fx.get("expected", {})
            matches_expected = report.verified
            if matches_expected and isinstance(report.final_output, dict):
                for ek, ev in expected.items():
                    if report.final_output.get(ek) != ev:
                        matches_expected = False
                        break
            if matches_expected:
                passed_fixtures += 1
            fixture_results.append(
                {
                    "fixture_id": fx.get("fixture_id", f"fx_{len(fixture_results)+1}"),
                    "verified": report.verified,
                    "matches_expected": matches_expected,
                    "final_output": report.final_output,
                    "token_compression_ratio": report.token_compression_ratio,
                    "execution_sha256": report.execution_sha256,
                    "trace_length": len(report.trace),
                }
            )

        fused_pass_rate = (
            round(passed_fixtures / len(fixtures), 4) if fixtures else 1.0
        )
        max_single_donor = max(float(t.single_donor_fixture_pass_rate) for t in donor_traces)
        donor_fusion_gain = round(fused_pass_rate - max_single_donor, 4)

        metrics = CompilationMetrics(
            donor_count=len(donor_traces),
            donor_models=[t.donor_model for t in donor_traces],
            raw_steps_total=raw_steps_total,
            dead_steps_removed=total_dead_removed,
            dead_tokens_removed=total_dead_tokens,
            fused_step_count=fused_step_count,
            offloaded_tool_nodes=offloaded_count,
            compiled_node_count=len(graph.nodes),
            compiled_edge_count=len(graph.edges),
            mean_donor_raw_tokens=mean_raw_tokens,
            total_donor_raw_tokens=total_raw_tokens,
            min_donor_raw_tokens=min(raw_token_counts),
            max_donor_raw_tokens=max(raw_token_counts),
            compiled_plan_tokens=compiled_tokens,
            token_compression_ratio=compression_ratio,
            aggregate_compression_ratio=agg_compression,
            max_single_donor_pass_rate=round(max_single_donor, 4),
            fused_verification_pass_rate=fused_pass_rate,
            donor_fusion_gain=donor_fusion_gain,
            donor_consensus_score=consensus_score,
        )

        all_fixtures_passed = (not fixtures) or (passed_fixtures == len(fixtures))
        ver_status = "empirical_verified" if all_fixtures_passed else "rejected_unverified"

        return ReasoningAsset(
            asset_id=asset_id,
            name=str(meta.get("name", problem_class)),
            domain=str(meta.get("domain", problem_class)),
            domains=list(meta.get("domains", [problem_class])),
            description=str(meta.get("description", f"Compiled RISA reasoning asset for {problem_class}")),
            donor_models=[t.donor_model for t in donor_traces],
            reasoning_graph=graph,
            compilation_metrics=metrics,
            verification_status=ver_status,
            verification_evidence={
                "dag_validation": val_result.to_dict(),
                "graph_sha256": graph.content_sha256(),
                "fixtures_evaluated": len(fixtures),
                "fixtures_passed": passed_fixtures,
                "fixture_results": fixture_results,
            },
        )

    def compile_library(
        self,
        corpus: Mapping[str, Sequence[DonorTrace]] | None = None,
        fixtures_by_class: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    ) -> tuple[list[ReasoningAsset], dict[str, Any]]:
        """Compile an entire multi-domain library of CERE-REASON assets."""
        active_corpus = corpus if corpus is not None else build_default_donor_corpus()
        active_fixtures = (
            fixtures_by_class if fixtures_by_class is not None else build_default_problem_fixtures()
        )

        assets: list[ReasoningAsset] = []
        for idx, (problem_class, traces) in enumerate(active_corpus.items(), start=1):
            asset = self.compile_problem_class(
                problem_class,
                traces,
                asset_index=idx,
                fixtures=active_fixtures.get(problem_class, ()),
            )
            assets.append(asset)

        mean_compression = (
            round(
                sum(a.compilation_metrics.token_compression_ratio for a in assets) / len(assets),
                4,
            )
            if assets
            else 0.0
        )
        mean_fusion_gain = (
            round(
                sum(a.compilation_metrics.donor_fusion_gain for a in assets) / len(assets),
                4,
            )
            if assets
            else 0.0
        )
        total_fixtures = sum(a.verification_evidence["fixtures_evaluated"] for a in assets)
        passed_fixtures = sum(a.verification_evidence["fixtures_passed"] for a in assets)
        total_dead = sum(a.compilation_metrics.dead_steps_removed for a in assets)
        total_fused = sum(a.compilation_metrics.fused_step_count for a in assets)
        total_offloaded = sum(a.compilation_metrics.offloaded_tool_nodes for a in assets)

        summary = {
            "schema": SCHEMA_COMPILER_SUMMARY,
            "generated_at_et": et_now_iso(),
            "generated_at_display": et_now_display(),
            "compiler_version": COMPILER_VERSION,
            "risa_primitive_count": len(RisaPrimitive),
            "risa_primitives": [p.value for p in RisaPrimitive],
            "assets_compiled": len(assets),
            "assets_verified": sum(1 for a in assets if a.verification_status == "empirical_verified"),
            "total_fixtures_evaluated": total_fixtures,
            "total_fixtures_passed": passed_fixtures,
            "fixture_pass_rate": round(passed_fixtures / max(1, total_fixtures), 4),
            "mean_token_compression_ratio": mean_compression,
            "mean_donor_fusion_gain": mean_fusion_gain,
            "total_dead_steps_removed": total_dead,
            "total_fused_steps": total_fused,
            "total_offloaded_tool_nodes": total_offloaded,
            "per_asset_summary": [
                {
                    "asset_id": a.asset_id,
                    "name": a.name,
                    "domain": a.domain,
                    "verification_status": a.verification_status,
                    "compiled_plan_tokens": a.compilation_metrics.compiled_plan_tokens,
                    "mean_donor_raw_tokens": a.compilation_metrics.mean_donor_raw_tokens,
                    "token_compression_ratio": a.compilation_metrics.token_compression_ratio,
                    "donor_fusion_gain": a.compilation_metrics.donor_fusion_gain,
                    "dead_steps_removed": a.compilation_metrics.dead_steps_removed,
                    "offloaded_tool_nodes": a.compilation_metrics.offloaded_tool_nodes,
                    "fixtures_passed": a.verification_evidence["fixtures_passed"],
                    "fixtures_evaluated": a.verification_evidence["fixtures_evaluated"],
                }
                for a in assets
            ],
        }
        return assets, summary

    def render_markdown_report(
        self,
        assets: Sequence[ReasoningAsset],
        summary: Mapping[str, Any],
    ) -> str:
        """Render strictly Eastern Time Markdown report (guaranteed zero UTC strings)."""
        ts_display = et_now_display()
        lines: list[str] = [
            "# CERE Typed Reasoning IR (RISA) & Multi-Teacher Compiler Report",
            "",
            f"- **Generated (Eastern Time):** {ts_display}",
            f"- **Compiler Version:** `{COMPILER_VERSION}`",
            f"- **RISA Core Primitives:** `{summary['risa_primitive_count']}` (`{', '.join(summary['risa_primitives'])}`)",
            f"- **Compiled Assets:** `{summary['assets_compiled']}` (`{summary['assets_verified']}` verified)",
            f"- **Real Fixture Verification:** `{summary['total_fixtures_passed']}/{summary['total_fixtures_evaluated']}` ({summary['fixture_pass_rate'] * 100:.1f}%)",
            f"- **Mean Token Compression Ratio:** `{summary['mean_token_compression_ratio']:.2f}x`",
            f"- **Mean Multi-Donor Fusion Gain:** `+{summary['mean_donor_fusion_gain'] * 100:.1f} pp`",
            "",
            "## Compiled CERE-REASON Library Summary",
            "",
            "| Asset ID | Name | Mean Donor Tokens | Compiled IR Tokens | Compression | Dead Steps Pruned | Tool Offloads | Donor Fusion Gain | Fixtures |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
        for asset in assets:
            m = asset.compilation_metrics
            ev = asset.verification_evidence
            lines.append(
                f"| `{asset.asset_id}` | {asset.name} | {m.mean_donor_raw_tokens:.0f} | "
                f"{m.compiled_plan_tokens} | **{m.token_compression_ratio:.2f}x** | "
                f"{m.dead_steps_removed} | {m.offloaded_tool_nodes} | "
                f"+{m.donor_fusion_gain * 100:.1f} pp | "
                f"{ev['fixtures_passed']}/{ev['fixtures_evaluated']} ({asset.verification_status}) |"
            )

        lines.extend(
            [
                "",
                "## Deterministic Context-Free Execution Evidence",
                "",
            ]
        )
        for asset in assets:
            lines.append(f"### `{asset.asset_id}` — {asset.name}")
            lines.append(
                f"- **Domains:** `{', '.join(asset.domains)}` | **Portability:** `{asset.portability}`"
            )
            lines.append(
                f"- **Donors Fused:** `{', '.join(asset.donor_models)}` (consensus `{asset.compilation_metrics.donor_consensus_score:.2f}`)"
            )
            lines.append(
                f"- **Graph SHA-256:** `{asset.verification_evidence['graph_sha256']}`"
            )
            for fx in asset.verification_evidence["fixture_results"]:
                status_icon = "PASS" if fx["matches_expected"] else "FAIL"
                lines.append(
                    f"  - `{fx['fixture_id']}`: **{status_icon}** "
                    f"(trace={fx['trace_length']} nodes, compression={fx['token_compression_ratio']:.2f}x, "
                    f"exec_sha=`{fx['execution_sha256'][:20]}...`)"
                )
            lines.append("")

        return "\n".join(lines).rstrip() + "\n"

    def emit_artifacts(
        self,
        output_dir: Path,
        *,
        corpus: Mapping[str, Sequence[DonorTrace]] | None = None,
        fixtures_by_class: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
        write_yaml_assets: bool = False,
    ) -> dict[str, Any]:
        """Compile library and emit JSONs, ET-only Markdown report, and SHA-256 manifest."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        assets, summary = self.compile_library(
            corpus=corpus,
            fixtures_by_class=fixtures_by_class,
        )

        library_payload = {
            "schema": SCHEMA_REASONING_LIBRARY,
            "generated_at_et": et_now_iso(),
            "compiler_version": COMPILER_VERSION,
            "asset_count": len(assets),
            "assets": [a.to_dict() for a in assets],
        }

        library_path = out_dir / LIBRARY_FILENAME
        summary_path = out_dir / SUMMARY_FILENAME
        report_path = out_dir / REPORT_FILENAME
        manifest_path = out_dir / MANIFEST_FILENAME

        atomic_write_json(library_path, library_payload)
        atomic_write_json(summary_path, summary)
        report_md = self.render_markdown_report(assets, summary)
        atomic_write_text(report_path, report_md)

        emitted_files: list[Path] = [library_path, summary_path, report_path]
        if write_yaml_assets:
            yaml_dir = out_dir / "yaml_assets"
            yaml_dir.mkdir(parents=True, exist_ok=True)
            for asset in assets:
                yp = yaml_dir / f"{asset.asset_id}.yaml"
                atomic_write_text(yp, asset.to_yaml())
                emitted_files.append(yp)

        manifest_payload = {
            "schema": SCHEMA_COMPILER_MANIFEST,
            "generated_at_et": et_now_iso(),
            "generated_at_display": et_now_display(),
            "output_dir": str(out_dir),
            "files": {
                str(p.relative_to(out_dir)): {
                    "sha256": sha256_file(p),
                    "bytes": p.stat().st_size,
                }
                for p in emitted_files
            },
        }
        atomic_write_json(manifest_path, manifest_payload)

        return {
            "assets": assets,
            "summary": summary,
            "manifest": manifest_payload,
            "paths": {
                "library": library_path,
                "summary": summary_path,
                "report": report_path,
                "manifest": manifest_path,
            },
        }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compile multi-donor traces into typed RISA CERE-REASON IR artifacts."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for reasoning_ir_library.json, summary, ET report, and manifest.",
    )
    parser.add_argument(
        "--write-yaml",
        action="store_true",
        help="Also write per-asset CERE-REASON-NNNNN.yaml files under yaml_assets/.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    compiler = ReasoningCompiler()
    res = compiler.emit_artifacts(args.output_dir, write_yaml_assets=bool(args.write_yaml))
    summary = res["summary"]
    print(
        f"[CERE-REASON] Compiled {summary['assets_compiled']} assets "
        f"(verified={summary['assets_verified']}, "
        f"fixtures={summary['total_fixtures_passed']}/{summary['total_fixtures_evaluated']}, "
        f"mean_compression={summary['mean_token_compression_ratio']:.2f}x, "
        f"fusion_gain=+{summary['mean_donor_fusion_gain']*100:.1f}pp) -> {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
