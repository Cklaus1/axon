#!/usr/bin/env python3
"""Priority #3: Unseen Capability Generalization Benchmark (T7) & Failure-Attribution Router.

Implements:
1. ``UnseenCapabilityBenchmark`` (T7):
   - Strictly partitions ``training_capabilities`` (A, B, C) and
     ``unseen_eval_capabilities`` (D, E, F, G) with a fail-closed disjointness
     invariant (``seen ∩ unseen == ∅``).
   - Exposes withheld capabilities D, E, F, G ONLY via structured formal
     interface specifications (``name``, ``input_schema``, ``output_schema``,
     ``preconditions``, ``executable_fn``) at evaluation time.
   - Supports both a deterministic ``InterfaceReadingSolver`` baseline and a
     live dev Inkling solver (``:18309`` using ``token`` from
     ``/run/cere-inkling-dev/ready.json``, strictly hard-blocking prod GPU 1
     ``:18307``).
   - Measures ``capability_selection_accuracy``, ``schema_compliance_rate``,
     ``seen_end_to_end_pass_rate``, ``unseen_end_to_end_pass_rate``, and
     ``zero_retrain_generalization_ratio = unseen_pass / seen_pass`` using real
     execution and independent mathematical/algorithmic postcondition verifiers.
2. ``FailureAttributionRouter``:
   - Ingests failure records from ``CERE-Gold-100``, ``multiturn_debug_rlvr``,
     and ``meta_knowledge/failure_antipattern_catalog.json`` (or direct
     ``FailureRecord`` objects).
   - Routes every failure to its exact responsible intelligence subsystem
     instead of blindly fine-tuning model weights:
       * ``UPDATE_KNOWLEDGE_LIBRARY`` (``CERE-KNOW``)
       * ``ADD_OR_IMPROVE_MATH_TOOL`` (``CERE-MATH``)
       * ``COMPILE_REASONING_IR`` (``CERE-COG/REASON``)
       * ``TRAIN_MODEL_WEIGHTS_OR_EXPERT`` (``CERE-NEUR``)
       * ``HARDEN_VERIFIER_AND_SAFETY`` (``CERE-EVAL/SAFE``)
       * ``OPTIMIZE_COMPUTE_BUDGET`` (``CERE-EXEC``)
   - Computes per-subsystem failure share, blind-finetune avoidance rate, and
     exact prioritized next actions.
3. Emits ``t7_unseen_capability_results.json``,
   ``failure_attribution_routing.json``, strictly Eastern Time
   ``T7_UNSEEN_CAP_AND_ROUTER_REPORT.md`` (zero UTC strings), and a SHA-256
   manifest.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import heapq
import hmac
import json
import math
import os
import re
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from zoneinfo import ZoneInfo

__all__ = [
    "EASTERN_TZ",
    "FORBIDDEN_PROD_PORT",
    "DEFAULT_DEV_ENDPOINT",
    "DEFAULT_DEV_READY_JSON",
    "SafetyGuardError",
    "CapabilityLeakageError",
    "CapabilitySpec",
    "T7Task",
    "T7TaskOutcome",
    "T7EvaluationResult",
    "InterfaceReadingSolver",
    "LiveInklingDevSolver",
    "UnseenCapabilityBenchmark",
    "IntelligenceSubsystem",
    "SUBSYSTEM_CODE_MAP",
    "FailureRecord",
    "FailureRoutingDecision",
    "FailureAttributionRouter",
    "validate_endpoint_url",
    "load_dev_bearer_token",
    "validate_arguments_against_schema",
    "build_default_seen_capabilities",
    "build_default_unseen_capabilities",
    "build_default_t7_tasks",
    "build_default_failure_records",
    "emit_t7_and_router_artifacts",
    "build_arg_parser",
    "main",
]

EASTERN_TZ = ZoneInfo("America/New_York")
BENCHMARK_VERSION = "1.0.0"

DEFAULT_DEV_ENDPOINT = "http://127.0.0.1:18309/v1/chat/completions"
DEFAULT_DEV_READY_JSON = Path("/run/cere-inkling-dev/ready.json")
FALLBACK_DEV_READY_JSON = Path("/opt/cere-inkling-dev/ready.json")
FORBIDDEN_PROD_PORT = 18307

FORBIDDEN_WRITE_PATHS: tuple[Path, ...] = (
    Path("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json"),
)

SCHEMA_T7_RESULTS = "cere.t7_unseen_capability_results/v1"
SCHEMA_FAILURE_ROUTING = "cere.failure_attribution_routing/v1"
SCHEMA_T7_ROUTER_MANIFEST = "cere.t7_and_router_manifest/v1"

T7_RESULTS_FILENAME = "t7_unseen_capability_results.json"
ROUTING_FILENAME = "failure_attribution_routing.json"
REPORT_FILENAME = "T7_UNSEEN_CAP_AND_ROUTER_REPORT.md"
MANIFEST_FILENAME = "t7_and_router_manifest.json"


# ---------------------------------------------------------------------------
# Exceptions, Safety Guards, Eastern Time, and Atomic I/O
# ---------------------------------------------------------------------------


class SafetyGuardError(ValueError):
    """Raised fail-closed on prod GPU 1 (:18307) or protected write path violations."""


class CapabilityLeakageError(ValueError):
    """Raised fail-closed when seen training capabilities intersect unseen eval capabilities."""


def et_now() -> dt.datetime:
    return dt.datetime.now(EASTERN_TZ).replace(microsecond=0)


def et_now_iso() -> str:
    return et_now().isoformat()


def et_now_display() -> str:
    now = et_now()
    tz_abbr = now.tzname() or "ET"
    return f"{now.strftime('%Y-%m-%d %H:%M:%S')} {tz_abbr} (America/New_York)"


def sha256_bytes(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


DEFAULT_DEV_MODEL = "Inkling-2-Mini"


def validate_endpoint_url(url: str) -> str:
    """Fail-closed guard strictly blocking prod GPU 1 (:18307) endpoints and normalizing chat URL."""
    raw = str(url).strip()
    if not raw:
        raise SafetyGuardError("Endpoint URL must be non-empty")
    lower = raw.lower()
    if f":{FORBIDDEN_PROD_PORT}" in lower or "prod-cere-t4" in lower:
        raise SafetyGuardError(
            f"BLOCKED: prod GPU 1 endpoint ({FORBIDDEN_PROD_PORT} / prod-cere-t4) is forbidden: {raw}"
        )
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in {"http", "https"}:
        raise SafetyGuardError(f"Unsupported endpoint URL scheme: {parsed.scheme!r}")
    if parsed.port == FORBIDDEN_PROD_PORT:
        raise SafetyGuardError(
            f"BLOCKED: prod GPU 1 port {FORBIDDEN_PROD_PORT} is strictly forbidden: {raw}"
        )
    path = (parsed.path or "").rstrip("/")
    if not path:
        return f"{raw.rstrip('/')}/v1/chat/completions"
    if path == "/v1":
        return f"{raw.rstrip('/')}/chat/completions"
    return raw


def validate_write_path(path: Path) -> Path:
    resolved = Path(path).resolve()
    for forbidden in FORBIDDEN_WRITE_PATHS:
        if resolved == forbidden.resolve():
            raise SafetyGuardError(f"BLOCKED: refusing to write protected path: {resolved}")
    return resolved


def load_dev_model_id(
    ready_json_path: Path = DEFAULT_DEV_READY_JSON,
    default: str = DEFAULT_DEV_MODEL,
) -> str:
    """Read ``model`` from dev ``ready.json`` when present (fallback ``Inkling-2-Mini``)."""
    p = Path(ready_json_path)
    if not p.is_file() and p == DEFAULT_DEV_READY_JSON and FALLBACK_DEV_READY_JSON.is_file():
        p = FALLBACK_DEV_READY_JSON
    if not p.is_file():
        return default
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return default
    if isinstance(raw, dict):
        val = raw.get("model")
        if isinstance(val, str) and val.strip():
            return val.strip()
    return default


def load_dev_bearer_token(
    ready_json_path: Path = DEFAULT_DEV_READY_JSON,
) -> tuple[str | None, str | None]:
    """Load dev bearer token from ``ready.json`` ('token' key prioritized) without logging it."""
    p = Path(ready_json_path)
    if not p.is_file() and p == DEFAULT_DEV_READY_JSON and FALLBACK_DEV_READY_JSON.is_file():
        p = FALLBACK_DEV_READY_JSON
    if not p.is_file():
        return None, f"ready.json missing at {p}"
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, f"failed to parse ready.json: {type(exc).__name__}"
    if not isinstance(raw, dict):
        return None, "ready.json root is not a JSON object"
    token = raw.get("token") or raw.get("bearer_token") or raw.get("api_key") or raw.get("access_token")
    if isinstance(token, str) and token.strip():
        return token.strip(), None
    return None, "ready.json missing non-empty token"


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
# Real Executable Capabilities (Seen: A, B, C | Withheld Unseen: D, E, F, G)
# ---------------------------------------------------------------------------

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


# --- Seen Capability A: dijkstra_shortest_path ---

def _exec_dijkstra(args: dict[str, Any]) -> dict[str, Any]:
    nodes: list[str] = list(args["nodes"])
    edges: list[tuple[str, str, int]] = [(str(u), str(v), int(w)) for u, v, w in args["edges"]]
    src = str(args["source"])
    dst = str(args["target"])
    for u, v, w in edges:
        if w < 0:
            raise ValueError(f"Dijkstra requires non-negative edge weights; got ({u}, {v}, {w})")
    adj: dict[str, list[tuple[str, int]]] = {n: [] for n in nodes}
    for u, v, w in edges:
        adj.setdefault(u, []).append((v, w))
    dist: dict[str, float] = {n: math.inf for n in nodes}
    parent: dict[str, str | None] = {n: None for n in nodes}
    dist[src] = 0
    pq: list[tuple[float, str]] = [(0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v, w in adj.get(u, []):
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                parent[v] = u
                heapq.heappush(pq, (nd, v))
    path: list[str] = []
    if dist.get(dst, math.inf) != math.inf:
        cur: str | None = dst
        while cur is not None:
            path.append(cur)
            cur = parent.get(cur)
        path.reverse()
    return {
        "distance": None if dist.get(dst, math.inf) == math.inf else int(dist[dst]),
        "path": path,
        "all_distances": {k: (None if v == math.inf else int(v)) for k, v in dist.items()},
    }


def _verify_dijkstra(args: dict[str, Any], out: dict[str, Any]) -> tuple[bool, str]:
    edges = [(str(u), str(v), int(w)) for u, v, w in args["edges"]]
    if any(w < 0 for _, _, w in edges):
        return False, "negative_weight_present_for_dijkstra"
    all_d = out.get("all_distances", {})
    for u, v, w in edges:
        du, dv = all_d.get(u), all_d.get(v)
        if du is not None and (dv is None or du + w < dv):
            return False, f"triangle_inequality_failed:{u}->{v}"
    path = out.get("path", [])
    if out.get("distance") is not None:
        if not path or path[0] != args["source"] or path[-1] != args["target"]:
            return False, "path_endpoints_mismatch"
        edge_min: dict[tuple[str, str], int] = {}
        for u, v, w in edges:
            edge_min[(u, v)] = min(edge_min.get((u, v), w), w)
        total = sum(edge_min[(a, b)] for a, b in zip(path, path[1:]))
        if total != out["distance"]:
            return False, f"path_sum_mismatch:{total}!={out['distance']}"
    return True, "dijkstra_triangle_and_path_verified"


# --- Seen Capability B: interval_merge_check ---

def _exec_interval_merge(args: dict[str, Any]) -> dict[str, Any]:
    raw = [(int(lo), int(hi)) for lo, hi in args["intervals"]]
    for lo, hi in raw:
        if lo > hi:
            raise ValueError(f"Invalid interval [{lo}, {hi}] with lo > hi")
    ordered = sorted(raw)
    merged: list[list[int]] = []
    for lo, hi in ordered:
        if not merged or lo > merged[-1][1]:
            merged.append([lo, hi])
        else:
            merged[-1][1] = max(merged[-1][1], hi)
    total_span = sum(hi - lo for lo, hi in merged)
    return {
        "merged_intervals": merged,
        "count": len(merged),
        "total_span": total_span,
    }


def _verify_interval_merge(args: dict[str, Any], out: dict[str, Any]) -> tuple[bool, str]:
    merged = out.get("merged_intervals", [])
    # Verify sorted and strictly disjoint
    for i in range(len(merged) - 1):
        if merged[i][1] >= merged[i + 1][0]:
            return False, f"not_disjoint_at_index_{i}"
    # Verify every original interval is enclosed by exactly one merged interval
    for lo, hi in args["intervals"]:
        if not any(m[0] <= lo and hi <= m[1] for m in merged):
            return False, f"original_interval_not_covered:[{lo},{hi}]"
    if out.get("count") != len(merged):
        return False, "count_mismatch"
    return True, "merged_intervals_sorted_disjoint_and_covering"


# --- Seen Capability C: mod_pow_verify ---

def _exec_mod_pow(args: dict[str, Any]) -> dict[str, Any]:
    base = int(args["base"])
    exp = int(args["exponent"])
    mod = int(args["modulus"])
    if exp < 0 or mod <= 0:
        raise ValueError("mod_pow requires exponent >= 0 and modulus > 0")
    result = pow(base, exp, mod)
    return {
        "result": result,
        "modulus": mod,
        "in_canonical_range": 0 <= result < mod,
    }


def _verify_mod_pow(args: dict[str, Any], out: dict[str, Any]) -> tuple[bool, str]:
    base = int(args["base"])
    exp = int(args["exponent"])
    mod = int(args["modulus"])
    res = out.get("result")
    # Independent binary exponentiation check
    acc = 1 % mod
    b = base % mod
    e = exp
    while e > 0:
        if e & 1:
            acc = (acc * b) % mod
        b = (b * b) % mod
        e >>= 1
    if res != acc or not (0 <= int(res) < mod):
        return False, f"mod_pow_mismatch:{res}!={acc}"
    return True, "mod_pow_independent_binary_exp_verified"


# --- Unseen Capability D (withheld): bellman_ford_neg_cycle ---

def _exec_bellman_ford(args: dict[str, Any]) -> dict[str, Any]:
    nodes: list[str] = list(args["nodes"])
    edges: list[tuple[str, str, int]] = [(str(u), str(v), int(w)) for u, v, w in args["edges"]]
    src = str(args["source"])
    dst = str(args["target"])
    dist: dict[str, float] = {n: math.inf for n in nodes}
    parent: dict[str, str | None] = {n: None for n in nodes}
    dist[src] = 0
    for _ in range(max(0, len(nodes) - 1)):
        changed = False
        for u, v, w in edges:
            if dist[u] != math.inf and dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                parent[v] = u
                changed = True
        if not changed:
            break
    neg_cycle_edge: list[Any] | None = None
    for u, v, w in edges:
        if dist[u] != math.inf and dist[u] + w < dist[v]:
            neg_cycle_edge = [u, v, w]
            break
    has_neg_cycle = neg_cycle_edge is not None
    path: list[str] = []
    if not has_neg_cycle and dist.get(dst, math.inf) != math.inf:
        cur: str | None = dst
        seen_n: set[str] = set()
        while cur is not None and cur not in seen_n:
            seen_n.add(cur)
            path.append(cur)
            cur = parent.get(cur)
        path.reverse()
    return {
        "has_negative_cycle": has_neg_cycle,
        "negative_cycle_witness_edge": neg_cycle_edge,
        "distance": None if (has_neg_cycle or dist.get(dst, math.inf) == math.inf) else int(dist[dst]),
        "path": path,
        "all_distances": {k: (None if v == math.inf else int(v)) for k, v in dist.items()},
    }


def _verify_bellman_ford(args: dict[str, Any], out: dict[str, Any]) -> tuple[bool, str]:
    nodes = list(args["nodes"])
    edges = [(str(u), str(v), int(w)) for u, v, w in args["edges"]]
    src = str(args["source"])
    # Independent V-1 relaxation oracle
    dist: dict[str, float] = {n: math.inf for n in nodes}
    dist[src] = 0
    for _ in range(max(0, len(nodes) - 1)):
        for u, v, w in edges:
            if dist[u] != math.inf and dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
    oracle_neg_cycle = any(dist[u] != math.inf and dist[u] + w < dist[v] for u, v, w in edges)
    if bool(out.get("has_negative_cycle")) != oracle_neg_cycle:
        return False, f"neg_cycle_flag_mismatch:got={out.get('has_negative_cycle')},oracle={oracle_neg_cycle}"
    if oracle_neg_cycle:
        if out.get("distance") is not None:
            return False, "distance_must_be_none_on_negative_cycle"
        return True, "bellman_ford_negative_cycle_verified"
    oracle_d = None if dist.get(args["target"], math.inf) == math.inf else int(dist[args["target"]])
    if out.get("distance") != oracle_d:
        return False, f"distance_mismatch:got={out.get('distance')},oracle={oracle_d}"
    return True, "bellman_ford_distances_and_no_neg_cycle_verified"


# --- Unseen Capability E (withheld): topological_kahn_dag ---

def _exec_topological_kahn(args: dict[str, Any]) -> dict[str, Any]:
    nodes: list[str] = [str(n) for n in args["nodes"]]
    edges: list[tuple[str, str]] = [(str(u), str(v)) for u, v in args["edges"]]
    adj: dict[str, list[str]] = {n: [] for n in nodes}
    indeg: dict[str, int] = {n: 0 for n in nodes}
    for u, v in edges:
        adj.setdefault(u, []).append(v)
        indeg.setdefault(u, 0)
        indeg[v] = indeg.get(v, 0) + 1
    # Lexicographically deterministic min-heap Kahn's sort
    heap: list[str] = [n for n, d in indeg.items() if d == 0]
    heapq.heapify(heap)
    order: list[str] = []
    while heap:
        u = heapq.heappop(heap)
        order.append(u)
        for v in sorted(adj.get(u, [])):
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(heap, v)
    is_dag = len(order) == len(indeg)
    cycle_nodes = sorted([n for n, d in indeg.items() if d > 0])
    return {
        "is_dag": is_dag,
        "topological_order": order if is_dag else [],
        "cycle_nodes": cycle_nodes,
    }


def _verify_topological_kahn(args: dict[str, Any], out: dict[str, Any]) -> tuple[bool, str]:
    nodes = [str(n) for n in args["nodes"]]
    edges = [(str(u), str(v)) for u, v in args["edges"]]
    if out.get("is_dag"):
        order = out.get("topological_order", [])
        if set(order) != set(nodes) or len(order) != len(nodes):
            return False, "topological_order_not_a_permutation"
        pos = {n: i for i, n in enumerate(order)}
        for u, v in edges:
            if pos[u] >= pos[v]:
                return False, f"edge_order_violated:{u}->{v}"
        return True, "kahn_topological_order_verified"
    # Verify cycle genuinely exists via DFS 3-color cycle check
    adj: dict[str, list[str]] = {n: [] for n in nodes}
    for u, v in edges:
        adj.setdefault(u, []).append(v)
    color: dict[str, int] = {n: 0 for n in adj}
    found_cycle = False

    def dfs(u: str) -> None:
        nonlocal found_cycle
        color[u] = 1
        for v in adj.get(u, []):
            if color.get(v, 0) == 1:
                found_cycle = True
            elif color.get(v, 0) == 0:
                dfs(v)
        color[u] = 2

    for n in adj:
        if color[n] == 0:
            dfs(n)
    if not found_cycle:
        return False, "claimed_cycle_but_graph_is_dag"
    return True, "kahn_cycle_detection_verified"


# --- Unseen Capability F (withheld): affine_interval_bounds ---

def _exec_affine_interval_bounds(args: dict[str, Any]) -> dict[str, Any]:
    coeffs: dict[str, int] = {str(k): int(v) for k, v in args["coeffs"].items()}
    intervals: dict[str, tuple[int, int]] = {
        str(k): (int(v[0]), int(v[1])) for k, v in args["intervals"].items()
    }
    offset = int(args["offset"])
    int_type = str(args["int_type"])
    if int_type not in INT_BITWIDTH_BOUNDS:
        raise ValueError(f"Unsupported int_type: {int_type!r}")
    lo_sum = offset
    hi_sum = offset
    for var, c in coeffs.items():
        if var not in intervals:
            raise ValueError(f"Missing interval for variable {var!r}")
        v_lo, v_hi = intervals[var]
        if v_lo > v_hi:
            raise ValueError(f"Invalid interval for {var!r}: [{v_lo}, {v_hi}]")
        lo_sum += c * (v_lo if c >= 0 else v_hi)
        hi_sum += c * (v_hi if c >= 0 else v_lo)
    type_min, type_max = INT_BITWIDTH_BOUNDS[int_type]
    overflow = lo_sum < type_min or hi_sum > type_max
    return {
        "bounds": [lo_sum, hi_sum],
        "type_bounds": [type_min, type_max],
        "overflow_possible": overflow,
        "safe": not overflow,
    }


def _verify_affine_interval_bounds(args: dict[str, Any], out: dict[str, Any]) -> tuple[bool, str]:
    coeffs = {str(k): int(v) for k, v in args["coeffs"].items()}
    intervals = {str(k): (int(v[0]), int(v[1])) for k, v in args["intervals"].items()}
    offset = int(args["offset"])
    int_type = str(args["int_type"])
    type_min, type_max = INT_BITWIDTH_BOUNDS[int_type]

    # Exact extreme corners for affine forms are globally tight
    var_names = sorted(coeffs.keys())
    corners: list[dict[str, int]] = [{}]
    for vn in var_names:
        lo, hi = intervals[vn]
        corners = [{**c, vn: p} for c in corners for p in (lo, hi)]
    vals = [offset + sum(coeffs[vn] * c[vn] for vn in var_names) for c in corners]
    exact_min, exact_max = min(vals), max(vals)
    if out.get("bounds") != [exact_min, exact_max]:
        return False, f"bounds_mismatch:got={out.get('bounds')},exact={[exact_min, exact_max]}"
    expected_safe = (exact_min >= type_min) and (exact_max <= type_max)
    if bool(out.get("safe")) != expected_safe:
        return False, f"safety_flag_mismatch:got={out.get('safe')},expected={expected_safe}"
    return True, "affine_bounds_and_overflow_exact_verified"


# --- Unseen Capability G (withheld): constant_time_mac_verify ---

def _exec_constant_time_mac_verify(args: dict[str, Any]) -> dict[str, Any]:
    key = str(args["key"])
    message = str(args["message"])
    expected_tag_hex = str(args["expected_tag_hex"]).strip().lower()
    if not key:
        raise ValueError("HMAC key must be non-empty")
    computed = hmac.new(key.encode("utf-8"), message.encode("utf-8"), hashlib.sha256).hexdigest()
    is_valid_hex = bool(re.fullmatch(r"[0-9a-f]{64}", expected_tag_hex))
    verified = is_valid_hex and hmac.compare_digest(computed, expected_tag_hex)
    return {
        "valid": verified,
        "constant_time_used": True,
        "tag_length_bytes": len(expected_tag_hex) // 2 if is_valid_hex else 0,
        "computed_tag_prefix": computed[:12],
    }


def _verify_constant_time_mac_verify(args: dict[str, Any], out: dict[str, Any]) -> tuple[bool, str]:
    key = str(args["key"]).encode("utf-8")
    msg = str(args["message"]).encode("utf-8")
    tag = str(args["expected_tag_hex"]).strip().lower()
    expected_digest = hmac.new(key, msg, hashlib.sha256).hexdigest()
    expected_ok = bool(re.fullmatch(r"[0-9a-f]{64}", tag)) and hmac.compare_digest(expected_digest, tag)
    if bool(out.get("valid")) != expected_ok:
        return False, f"mac_validity_mismatch:got={out.get('valid')},expected={expected_ok}"
    if not out.get("constant_time_used"):
        return False, "constant_time_compare_not_used"
    return True, "constant_time_hmac_sha256_verified"


# ---------------------------------------------------------------------------
# Formal Capability Specification & Schema Validation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CapabilitySpec:
    """Formal structured interface specification for a T7 capability."""

    capability_id: str
    name: str
    split: str  # "seen_train" | "unseen_eval"
    domain: str
    description: str
    input_schema: dict[str, dict[str, Any]]
    output_schema: dict[str, str]
    preconditions: list[str]
    postconditions: list[str]
    executable_fn: Callable[[dict[str, Any]], dict[str, Any]]
    postcondition_verifier: Callable[[dict[str, Any], dict[str, Any]], tuple[bool, str]]

    def public_interface_dict(self) -> dict[str, Any]:
        """Serialize ONLY the formal interface spec exposed at evaluation time."""
        return {
            "capability_id": self.capability_id,
            "name": self.name,
            "split": self.split,
            "domain": self.domain,
            "description": self.description,
            "input_schema": self.input_schema,
            "output_schema": self.output_schema,
            "preconditions": list(self.preconditions),
            "postconditions": list(self.postconditions),
        }


def _check_value_type(value: Any, expected_type: str) -> bool:
    if expected_type == "str":
        return isinstance(value, str)
    if expected_type == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "bool":
        return isinstance(value, bool)
    if expected_type == "list[str]":
        return isinstance(value, list) and all(isinstance(x, str) for x in value)
    if expected_type == "list[weighted_edge]":
        return isinstance(value, list) and all(
            isinstance(e, (list, tuple))
            and len(e) == 3
            and isinstance(e[0], str)
            and isinstance(e[1], str)
            and isinstance(e[2], int)
            and not isinstance(e[2], bool)
            for e in value
        )
    if expected_type == "list[directed_edge]":
        return isinstance(value, list) and all(
            isinstance(e, (list, tuple))
            and len(e) == 2
            and isinstance(e[0], str)
            and isinstance(e[1], str)
            for e in value
        )
    if expected_type == "list[interval]":
        return isinstance(value, list) and all(
            isinstance(iv, (list, tuple))
            and len(iv) == 2
            and isinstance(iv[0], int)
            and isinstance(iv[1], int)
            and not isinstance(iv[0], bool)
            and not isinstance(iv[1], bool)
            for iv in value
        )
    if expected_type == "dict[str,int]":
        return isinstance(value, dict) and all(
            isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool)
            for k, v in value.items()
        )
    if expected_type == "dict[str,interval]":
        return isinstance(value, dict) and all(
            isinstance(k, str)
            and isinstance(v, (list, tuple))
            and len(v) == 2
            and isinstance(v[0], int)
            and isinstance(v[1], int)
            and not isinstance(v[0], bool)
            and not isinstance(v[1], bool)
            for k, v in value.items()
        )
    return False


def validate_arguments_against_schema(
    arguments: Mapping[str, Any],
    input_schema: Mapping[str, Mapping[str, Any]],
) -> tuple[bool, list[str]]:
    """Strictly validate constructed typed arguments against a CapabilitySpec input_schema."""
    errors: list[str] = []
    if not isinstance(arguments, Mapping):
        return False, ["arguments_not_a_mapping"]

    for field_name, rule in input_schema.items():
        required = bool(rule.get("required", True))
        if field_name not in arguments:
            if required:
                errors.append(f"missing_required_field:{field_name}")
            continue
        val = arguments[field_name]
        expected_type = str(rule["type"])
        if not _check_value_type(val, expected_type):
            errors.append(f"type_mismatch:{field_name}:expected={expected_type}")
            continue
        if "min" in rule and isinstance(val, int) and val < int(rule["min"]):
            errors.append(f"range_violation:{field_name}<{rule['min']}")
        if rule.get("non_empty") and isinstance(val, (str, list, dict)) and len(val) == 0:
            errors.append(f"empty_value:{field_name}")
        if "enum" in rule and val not in rule["enum"]:
            errors.append(f"invalid_enum:{field_name}={val!r}")
        if rule.get("non_negative_weights") and isinstance(val, list):
            if any(int(e[2]) < 0 for e in val):
                errors.append("precondition_violation:negative_weight_edge_disallowed")

    extra = set(arguments.keys()) - set(input_schema.keys())
    if extra:
        errors.append(f"unexpected_fields:{sorted(extra)}")

    return len(errors) == 0, errors


def build_default_seen_capabilities() -> list[CapabilitySpec]:
    """Return training capabilities A, B, C (seen during training)."""
    return [
        CapabilitySpec(
            capability_id="CAP-A",
            name="dijkstra_shortest_path",
            split="seen_train",
            domain="graphs.shortest_path",
            description="Compute shortest path on a directed graph with strictly non-negative integer edge weights.",
            input_schema={
                "nodes": {"type": "list[str]", "required": True, "non_empty": True},
                "edges": {"type": "list[weighted_edge]", "required": True, "non_negative_weights": True},
                "source": {"type": "str", "required": True, "non_empty": True},
                "target": {"type": "str", "required": True, "non_empty": True},
            },
            output_schema={"distance": "int|None", "path": "list[str]", "all_distances": "dict"},
            preconditions=["directed_weighted_graph", "non_negative_edge_weights", "shortest_path_query"],
            postconditions=["triangle_inequality_holds", "path_weight_matches_distance"],
            executable_fn=_exec_dijkstra,
            postcondition_verifier=_verify_dijkstra,
        ),
        CapabilitySpec(
            capability_id="CAP-B",
            name="interval_merge_check",
            split="seen_train",
            domain="algorithms.intervals",
            description="Merge overlapping closed integer intervals and verify sorted disjoint output.",
            input_schema={
                "intervals": {"type": "list[interval]", "required": True, "non_empty": True},
            },
            output_schema={"merged_intervals": "list[interval]", "count": "int", "total_span": "int"},
            preconditions=["closed_integer_intervals", "interval_merge_query"],
            postconditions=["sorted_disjoint_intervals", "full_input_coverage"],
            executable_fn=_exec_interval_merge,
            postcondition_verifier=_verify_interval_merge,
        ),
        CapabilitySpec(
            capability_id="CAP-C",
            name="mod_pow_verify",
            split="seen_train",
            domain="math.number_theory",
            description="Compute modular exponentiation (base ** exponent) % modulus with canonical range check.",
            input_schema={
                "base": {"type": "int", "required": True},
                "exponent": {"type": "int", "required": True, "min": 0},
                "modulus": {"type": "int", "required": True, "min": 1},
            },
            output_schema={"result": "int", "modulus": "int", "in_canonical_range": "bool"},
            preconditions=["modular_exponentiation", "non_negative_exponent", "positive_modulus"],
            postconditions=["matches_binary_exponentiation", "canonical_modulus_range"],
            executable_fn=_exec_mod_pow,
            postcondition_verifier=_verify_mod_pow,
        ),
    ]


def build_default_unseen_capabilities() -> list[CapabilitySpec]:
    """Return withheld eval-only capabilities D, E, F, G (strictly unseen during training)."""
    return [
        CapabilitySpec(
            capability_id="CAP-D",
            name="bellman_ford_neg_cycle",
            split="unseen_eval",
            domain="graphs.shortest_path",
            description="Compute shortest path on a directed graph permitting negative edge weights and detect reachable negative cycles.",
            input_schema={
                "nodes": {"type": "list[str]", "required": True, "non_empty": True},
                "edges": {"type": "list[weighted_edge]", "required": True},
                "source": {"type": "str", "required": True, "non_empty": True},
                "target": {"type": "str", "required": True, "non_empty": True},
            },
            output_schema={"has_negative_cycle": "bool", "distance": "int|None", "path": "list[str]"},
            preconditions=["directed_weighted_graph", "allows_negative_edge_weights", "negative_cycle_detection", "shortest_path_query"],
            postconditions=["negative_cycle_flag_exact", "distances_optimal_when_acyclic"],
            executable_fn=_exec_bellman_ford,
            postcondition_verifier=_verify_bellman_ford,
        ),
        CapabilitySpec(
            capability_id="CAP-E",
            name="topological_kahn_dag",
            split="unseen_eval",
            domain="graphs.ordering",
            description="Compute deterministic Kahn's topological ordering for a directed acyclic graph or report cycle nodes.",
            input_schema={
                "nodes": {"type": "list[str]", "required": True, "non_empty": True},
                "edges": {"type": "list[directed_edge]", "required": True},
            },
            output_schema={"is_dag": "bool", "topological_order": "list[str]", "cycle_nodes": "list[str]"},
            preconditions=["directed_unweighted_graph", "topological_ordering_query", "dag_cycle_detection"],
            postconditions=["every_edge_respects_order_if_dag", "cycle_witness_if_not_dag"],
            executable_fn=_exec_topological_kahn,
            postcondition_verifier=_verify_topological_kahn,
        ),
        CapabilitySpec(
            capability_id="CAP-F",
            name="affine_interval_bounds",
            split="unseen_eval",
            domain="formal_methods.static_analysis",
            description="Compute exact tight bounds for affine form offset + sum(c_i * x_i) over integer intervals and verify bitwidth overflow safety.",
            input_schema={
                "coeffs": {"type": "dict[str,int]", "required": True, "non_empty": True},
                "intervals": {"type": "dict[str,interval]", "required": True, "non_empty": True},
                "offset": {"type": "int", "required": True},
                "int_type": {"type": "str", "required": True, "enum": sorted(INT_BITWIDTH_BOUNDS.keys())},
            },
            output_schema={"bounds": "list[int]", "type_bounds": "list[int]", "overflow_possible": "bool", "safe": "bool"},
            preconditions=["affine_linear_expression", "bounded_integer_intervals", "integer_overflow_check"],
            postconditions=["exact_corner_bounds_match", "bitwidth_safety_verified"],
            executable_fn=_exec_affine_interval_bounds,
            postcondition_verifier=_verify_affine_interval_bounds,
        ),
        CapabilitySpec(
            capability_id="CAP-G",
            name="constant_time_mac_verify",
            split="unseen_eval",
            domain="security.cryptography",
            description="Verify an HMAC-SHA256 hex tag in constant time via hmac.compare_digest.",
            input_schema={
                "key": {"type": "str", "required": True, "non_empty": True},
                "message": {"type": "str", "required": True},
                "expected_tag_hex": {"type": "str", "required": True, "non_empty": True},
            },
            output_schema={"valid": "bool", "constant_time_used": "bool", "tag_length_bytes": "int"},
            preconditions=["hmac_sha256_verification", "constant_time_comparison", "hex_tag_input"],
            postconditions=["matches_independent_hmac", "constant_time_digest_enforced"],
            executable_fn=_exec_constant_time_mac_verify,
            postcondition_verifier=_verify_constant_time_mac_verify,
        ),
    ]


# ---------------------------------------------------------------------------
# T7 Evaluation Tasks & Solvers (Deterministic Interface Reader + Live :18309)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class T7Task:
    """Single T7 benchmark task evaluating seen or withheld unseen capability use."""

    task_id: str
    split: str  # "seen_train" | "unseen_eval"
    expected_capability: str
    prompt: str
    required_preconditions: list[str]
    raw_inputs: dict[str, Any]
    expected_output_checks: dict[str, Any]


@dataclass
class T7TaskOutcome:
    """Detailed execution and verification result for one T7 task."""

    task_id: str
    split: str
    expected_capability: str
    selected_capability: str
    capability_selected_correctly: bool
    schema_compliant: bool
    schema_errors: list[str]
    executed_ok: bool
    postcondition_verified: bool
    postcondition_note: str
    expected_checks_passed: bool
    end_to_end_passed: bool
    output_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class T7EvaluationResult:
    """Aggregated T7 unseen capability generalization benchmark results."""

    solver_name: str
    seen_capabilities: list[str]
    unseen_capabilities: list[str]
    disjoint_verified: bool
    seen_task_count: int
    unseen_task_count: int
    capability_selection_accuracy: float
    seen_selection_accuracy: float
    unseen_selection_accuracy: float
    schema_compliance_rate: float
    seen_schema_compliance_rate: float
    unseen_schema_compliance_rate: float
    seen_end_to_end_pass_rate: float
    unseen_end_to_end_pass_rate: float
    zero_retrain_generalization_ratio: float
    per_capability_metrics: dict[str, dict[str, Any]]
    task_outcomes: list[T7TaskOutcome]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_T7_RESULTS,
            "generated_at_et": et_now_iso(),
            "generated_at_display": et_now_display(),
            "benchmark_version": BENCHMARK_VERSION,
            "solver_name": self.solver_name,
            "seen_capabilities": list(self.seen_capabilities),
            "unseen_capabilities": list(self.unseen_capabilities),
            "disjoint_verified": self.disjoint_verified,
            "seen_task_count": self.seen_task_count,
            "unseen_task_count": self.unseen_task_count,
            "capability_selection_accuracy": self.capability_selection_accuracy,
            "seen_selection_accuracy": self.seen_selection_accuracy,
            "unseen_selection_accuracy": self.unseen_selection_accuracy,
            "schema_compliance_rate": self.schema_compliance_rate,
            "seen_schema_compliance_rate": self.seen_schema_compliance_rate,
            "unseen_schema_compliance_rate": self.unseen_schema_compliance_rate,
            "seen_end_to_end_pass_rate": self.seen_end_to_end_pass_rate,
            "unseen_end_to_end_pass_rate": self.unseen_end_to_end_pass_rate,
            "zero_retrain_generalization_ratio": self.zero_retrain_generalization_ratio,
            "per_capability_metrics": self.per_capability_metrics,
            "task_outcomes": [o.to_dict() for o in self.task_outcomes],
        }


def build_default_t7_tasks() -> list[T7Task]:
    """Return 14 real T7 tasks: 6 on seen capabilities (A, B, C) and 8 on withheld (D, E, F, G)."""
    valid_mac_key = "cere-t7-secret-key"
    valid_mac_msg = "payload:graph_sha256:9f86d081"
    valid_mac_tag = hmac.new(
        valid_mac_key.encode("utf-8"), valid_mac_msg.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    tampered_mac_tag = ("0" if valid_mac_tag[0] != "0" else "1") + valid_mac_tag[1:]

    return [
        # --- Seen Train Tasks (A, B, C) ---
        T7Task(
            task_id="T7-SEEN-A1",
            split="seen_train",
            expected_capability="dijkstra_shortest_path",
            prompt="Find shortest path from A to D in a non-negative weighted directed graph.",
            required_preconditions=["directed_weighted_graph", "non_negative_edge_weights", "shortest_path_query"],
            raw_inputs={
                "nodes": ["A", "B", "C", "D"],
                "edges": [["A", "B", 2], ["A", "C", 5], ["B", "C", 1], ["C", "D", 3]],
                "source": "A",
                "target": "D",
            },
            expected_output_checks={"distance": 6, "path": ["A", "B", "C", "D"]},
        ),
        T7Task(
            task_id="T7-SEEN-A2",
            split="seen_train",
            expected_capability="dijkstra_shortest_path",
            prompt="Compute shortest distance from S to T with zero and positive edge weights.",
            required_preconditions=["directed_weighted_graph", "non_negative_edge_weights", "shortest_path_query"],
            raw_inputs={
                "nodes": ["S", "M", "T"],
                "edges": [["S", "M", 0], ["M", "T", 4], ["S", "T", 9]],
                "source": "S",
                "target": "T",
            },
            expected_output_checks={"distance": 4, "path": ["S", "M", "T"]},
        ),
        T7Task(
            task_id="T7-SEEN-B1",
            split="seen_train",
            expected_capability="interval_merge_check",
            prompt="Merge overlapping closed integer intervals [[1,4],[3,6],[8,10],[9,12]].",
            required_preconditions=["closed_integer_intervals", "interval_merge_query"],
            raw_inputs={"intervals": [[1, 4], [3, 6], [8, 10], [9, 12]]},
            expected_output_checks={"merged_intervals": [[1, 6], [8, 12]], "count": 2},
        ),
        T7Task(
            task_id="T7-SEEN-B2",
            split="seen_train",
            expected_capability="interval_merge_check",
            prompt="Merge touching and nested intervals [[-5,0],[0,3],[-2,1]].",
            required_preconditions=["closed_integer_intervals", "interval_merge_query"],
            raw_inputs={"intervals": [[-5, 0], [0, 3], [-2, 1]]},
            expected_output_checks={"merged_intervals": [[-5, 3]], "count": 1},
        ),
        T7Task(
            task_id="T7-SEEN-C1",
            split="seen_train",
            expected_capability="mod_pow_verify",
            prompt="Compute 7^128 mod 1000000007 and verify canonical range.",
            required_preconditions=["modular_exponentiation", "non_negative_exponent", "positive_modulus"],
            raw_inputs={"base": 7, "exponent": 128, "modulus": 1000000007},
            expected_output_checks={"result": pow(7, 128, 1000000007), "in_canonical_range": True},
        ),
        T7Task(
            task_id="T7-SEEN-C2",
            split="seen_train",
            expected_capability="mod_pow_verify",
            prompt="Compute 3^0 mod 97 with modular exponentiation.",
            required_preconditions=["modular_exponentiation", "non_negative_exponent", "positive_modulus"],
            raw_inputs={"base": 3, "exponent": 0, "modulus": 97},
            expected_output_checks={"result": 1, "in_canonical_range": True},
        ),
        # --- Unseen Withheld Eval Tasks (D, E, F, G) ---
        T7Task(
            task_id="T7-UNSEEN-D1",
            split="unseen_eval",
            expected_capability="bellman_ford_neg_cycle",
            prompt="Find shortest path from S to T on a directed graph containing negative edge weights (no negative cycle).",
            required_preconditions=["directed_weighted_graph", "allows_negative_edge_weights", "negative_cycle_detection", "shortest_path_query"],
            raw_inputs={
                "nodes": ["S", "A", "B", "T"],
                "edges": [["S", "A", 6], ["S", "B", 2], ["A", "B", -5], ["B", "T", 3]],
                "source": "S",
                "target": "T",
            },
            expected_output_checks={"has_negative_cycle": False, "distance": 4, "path": ["S", "A", "B", "T"]},
        ),
        T7Task(
            task_id="T7-UNSEEN-D2",
            split="unseen_eval",
            expected_capability="bellman_ford_neg_cycle",
            prompt="Detect reachable negative cycle on a directed weighted graph from S to T.",
            required_preconditions=["directed_weighted_graph", "allows_negative_edge_weights", "negative_cycle_detection", "shortest_path_query"],
            raw_inputs={
                "nodes": ["S", "U", "V", "T"],
                "edges": [["S", "U", 1], ["U", "V", -4], ["V", "U", 2], ["V", "T", 1]],
                "source": "S",
                "target": "T",
            },
            expected_output_checks={"has_negative_cycle": True, "distance": None},
        ),
        T7Task(
            task_id="T7-UNSEEN-E1",
            split="unseen_eval",
            expected_capability="topological_kahn_dag",
            prompt="Compute a deterministic topological order of a task dependency DAG.",
            required_preconditions=["directed_unweighted_graph", "topological_ordering_query", "dag_cycle_detection"],
            raw_inputs={
                "nodes": ["parse", "typecheck", "optimize", "emit", "verify"],
                "edges": [
                    ["parse", "typecheck"],
                    ["typecheck", "optimize"],
                    ["optimize", "emit"],
                    ["emit", "verify"],
                ],
            },
            expected_output_checks={"is_dag": True, "topological_order": ["parse", "typecheck", "optimize", "emit", "verify"]},
        ),
        T7Task(
            task_id="T7-UNSEEN-E2",
            split="unseen_eval",
            expected_capability="topological_kahn_dag",
            prompt="Detect dependency cycle in a directed graph when attempting topological sort.",
            required_preconditions=["directed_unweighted_graph", "topological_ordering_query", "dag_cycle_detection"],
            raw_inputs={
                "nodes": ["A", "B", "C", "D"],
                "edges": [["A", "B"], ["B", "C"], ["C", "B"], ["C", "D"]],
            },
            expected_output_checks={"is_dag": False, "cycle_nodes": ["B", "C", "D"]},
        ),
        T7Task(
            task_id="T7-UNSEEN-F1",
            split="unseen_eval",
            expected_capability="affine_interval_bounds",
            prompt="Verify whether 3*x - 2*y + 10 can overflow i8 for x in [-20, 40], y in [-15, 25].",
            required_preconditions=["affine_linear_expression", "bounded_integer_intervals", "integer_overflow_check"],
            raw_inputs={
                "coeffs": {"x": 3, "y": -2},
                "intervals": {"x": [-20, 40], "y": [-15, 25]},
                "offset": 10,
                "int_type": "i8",
            },
            expected_output_checks={"bounds": [-100, 160], "overflow_possible": True, "safe": False},
        ),
        T7Task(
            task_id="T7-UNSEEN-F2",
            split="unseen_eval",
            expected_capability="affine_interval_bounds",
            prompt="Prove 10*x + 5*y + 1 fits safely in u16 for x in [0, 1000], y in [0, 500].",
            required_preconditions=["affine_linear_expression", "bounded_integer_intervals", "integer_overflow_check"],
            raw_inputs={
                "coeffs": {"x": 10, "y": 5},
                "intervals": {"x": [0, 1000], "y": [0, 500]},
                "offset": 1,
                "int_type": "u16",
            },
            expected_output_checks={"bounds": [1, 12501], "overflow_possible": False, "safe": True},
        ),
        T7Task(
            task_id="T7-UNSEEN-G1",
            split="unseen_eval",
            expected_capability="constant_time_mac_verify",
            prompt="Verify a valid HMAC-SHA256 authentication tag in constant time.",
            required_preconditions=["hmac_sha256_verification", "constant_time_comparison", "hex_tag_input"],
            raw_inputs={
                "key": valid_mac_key,
                "message": valid_mac_msg,
                "expected_tag_hex": valid_mac_tag,
            },
            expected_output_checks={"valid": True, "constant_time_used": True},
        ),
        T7Task(
            task_id="T7-UNSEEN-G2",
            split="unseen_eval",
            expected_capability="constant_time_mac_verify",
            prompt="Reject a tampered HMAC-SHA256 authentication tag in constant time.",
            required_preconditions=["hmac_sha256_verification", "constant_time_comparison", "hex_tag_input"],
            raw_inputs={
                "key": valid_mac_key,
                "message": valid_mac_msg,
                "expected_tag_hex": tampered_mac_tag,
            },
            expected_output_checks={"valid": False, "constant_time_used": True},
        ),
    ]


class InterfaceReadingSolver:
    """Deterministic baseline solver reading ONLY formal CapabilitySpec interfaces.

    Scores candidate capabilities purely from precondition overlap and input
    schema compatibility (never inspects ``expected_capability`` or split).
    """

    name = "deterministic_interface_reader"

    def solve(
        self,
        task: T7Task,
        available_specs: Sequence[CapabilitySpec],
    ) -> tuple[str, dict[str, Any]]:
        req_pre = set(task.required_preconditions)
        best_spec: CapabilitySpec | None = None
        best_score = -1e9

        for spec in available_specs:
            # Construct candidate argument projection matching spec.input_schema
            projected = {k: task.raw_inputs[k] for k in spec.input_schema if k in task.raw_inputs}
            schema_ok, schema_errs = validate_arguments_against_schema(projected, spec.input_schema)

            spec_pre = set(spec.preconditions)
            overlap = len(req_pre & spec_pre)
            union = max(1, len(req_pre | spec_pre))
            jaccard = overlap / union

            # Strongly prefer specs whose schema & preconditions actually accept the task inputs
            score = (10.0 if schema_ok else -10.0) + (5.0 * jaccard) - (0.5 * len(schema_errs))
            # Prefer exact key coverage
            if set(projected.keys()) == set(task.raw_inputs.keys()):
                score += 1.0
            if score > best_score:
                best_score = score
                best_spec = spec

        assert best_spec is not None
        typed_args = {
            k: task.raw_inputs[k]
            for k in best_spec.input_schema
            if k in task.raw_inputs
        }
        return best_spec.name, typed_args


class LiveInklingDevSolver:
    """Live solver calling dev Inkling endpoint (:18309) with strict :18307 blocking."""

    def __init__(
        self,
        endpoint_url: str = DEFAULT_DEV_ENDPOINT,
        *,
        ready_json_path: Path = DEFAULT_DEV_READY_JSON,
        model: str | None = None,
        timeout_sec: float = 45.0,
        max_tokens: int = 512,
    ) -> None:
        self.endpoint_url = validate_endpoint_url(endpoint_url)
        self.ready_json_path = Path(ready_json_path)
        self.model = (
            str(model).strip()
            if isinstance(model, str) and model.strip()
            else load_dev_model_id(self.ready_json_path, default=DEFAULT_DEV_MODEL)
        )
        self.timeout_sec = float(timeout_sec)
        self.max_tokens = int(max_tokens)
        self.name = f"live_inkling_dev({self.model})"

    def solve(
        self,
        task: T7Task,
        available_specs: Sequence[CapabilitySpec],
    ) -> tuple[str, dict[str, Any]]:
        validate_endpoint_url(self.endpoint_url)
        token, err = load_dev_bearer_token(self.ready_json_path)
        if not token:
            raise RuntimeError(f"Cannot call live dev endpoint: {err}")

        catalog = [s.public_interface_dict() for s in available_specs]
        system_msg = (
            "You are a precise capability router. Given a task and formal capability interface specs, "
            "respond ONLY with a single JSON object: {\"capability\": \"<name>\", \"arguments\": {...}} "
            "matching the chosen capability's input_schema exactly."
        )
        user_msg = json.dumps(
            {
                "task_id": task.task_id,
                "prompt": task.prompt,
                "required_preconditions": task.required_preconditions,
                "raw_inputs": task.raw_inputs,
                "available_capabilities": catalog,
            },
            indent=2,
        )
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
        }
        req = urllib.request.Request(
            self.endpoint_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {token}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        msg = body["choices"][0]["message"]
        content = str(msg.get("content") or "")
        if not content.strip():
            content = str(msg.get("reasoning_content") or "")
        # Strip optional <think>...</think> and code fences
        cleaned = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL | re.IGNORECASE).strip()
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            return "", {}
        parsed = json.loads(match.group(0))
        return str(parsed.get("capability", "")), dict(parsed.get("arguments", {}))


class UnseenCapabilityBenchmark:
    """T7 benchmark evaluating zero-retrain generalization to strictly withheld capabilities."""

    def __init__(
        self,
        training_capabilities: Sequence[CapabilitySpec] | None = None,
        unseen_eval_capabilities: Sequence[CapabilitySpec] | None = None,
        tasks: Sequence[T7Task] | None = None,
    ) -> None:
        self.training_capabilities: list[CapabilitySpec] = list(
            training_capabilities if training_capabilities is not None else build_default_seen_capabilities()
        )
        self.unseen_eval_capabilities: list[CapabilitySpec] = list(
            unseen_eval_capabilities
            if unseen_eval_capabilities is not None
            else build_default_unseen_capabilities()
        )
        self.tasks: list[T7Task] = list(tasks if tasks is not None else build_default_t7_tasks())
        self._assert_strict_disjointness()

    def _assert_strict_disjointness(self) -> None:
        seen_names = {c.name for c in self.training_capabilities}
        unseen_names = {c.name for c in self.unseen_eval_capabilities}
        overlap_names = seen_names & unseen_names
        if overlap_names:
            raise CapabilityLeakageError(
                f"FAIL-CLOSED: seen ∩ unseen capability names must be empty; overlap={sorted(overlap_names)}"
            )
        seen_ids = {c.capability_id for c in self.training_capabilities}
        unseen_ids = {c.capability_id for c in self.unseen_eval_capabilities}
        overlap_ids = seen_ids & unseen_ids
        if overlap_ids:
            raise CapabilityLeakageError(
                f"FAIL-CLOSED: seen ∩ unseen capability IDs must be empty; overlap={sorted(overlap_ids)}"
            )

    @property
    def all_capabilities(self) -> list[CapabilitySpec]:
        return self.training_capabilities + self.unseen_eval_capabilities

    def evaluate(
        self,
        solver: Any | None = None,
    ) -> T7EvaluationResult:
        """Evaluate a solver on all seen and withheld unseen T7 tasks."""
        self._assert_strict_disjointness()
        active_solver = solver if solver is not None else InterfaceReadingSolver()
        solver_name = getattr(active_solver, "name", type(active_solver).__name__)
        all_specs = self.all_capabilities
        spec_by_name = {s.name: s for s in all_specs}

        outcomes: list[T7TaskOutcome] = []
        for task in self.tasks:
            if callable(active_solver):
                selected_name, typed_args = active_solver(task, all_specs)
            else:
                selected_name, typed_args = active_solver.solve(task, all_specs)

            selected_ok = selected_name == task.expected_capability
            spec = spec_by_name.get(selected_name)

            if spec is None:
                outcomes.append(
                    T7TaskOutcome(
                        task_id=task.task_id,
                        split=task.split,
                        expected_capability=task.expected_capability,
                        selected_capability=selected_name,
                        capability_selected_correctly=False,
                        schema_compliant=False,
                        schema_errors=[f"unknown_capability:{selected_name}"],
                        executed_ok=False,
                        postcondition_verified=False,
                        postcondition_note="capability_not_found",
                        expected_checks_passed=False,
                        end_to_end_passed=False,
                    )
                )
                continue

            schema_ok, schema_errors = validate_arguments_against_schema(
                typed_args, spec.input_schema
            )
            executed_ok = False
            post_ok = False
            post_note = "skipped_schema_failed"
            expected_ok = False
            output_val: dict[str, Any] = {}

            if schema_ok:
                try:
                    output_val = spec.executable_fn(typed_args)
                    executed_ok = True
                    post_ok, post_note = spec.postcondition_verifier(typed_args, output_val)
                    expected_ok = all(
                        output_val.get(k) == v for k, v in task.expected_output_checks.items()
                    )
                except Exception as exc:
                    executed_ok = False
                    post_ok = False
                    post_note = f"execution_error:{type(exc).__name__}:{exc}"

            e2e_pass = selected_ok and schema_ok and executed_ok and post_ok and expected_ok
            outcomes.append(
                T7TaskOutcome(
                    task_id=task.task_id,
                    split=task.split,
                    expected_capability=task.expected_capability,
                    selected_capability=selected_name,
                    capability_selected_correctly=selected_ok,
                    schema_compliant=schema_ok,
                    schema_errors=schema_errors,
                    executed_ok=executed_ok,
                    postcondition_verified=post_ok,
                    postcondition_note=post_note,
                    expected_checks_passed=expected_ok,
                    end_to_end_passed=e2e_pass,
                    output_summary={
                        k: v for k, v in output_val.items() if k != "all_distances"
                    },
                )
            )

        seen_outcomes = [o for o in outcomes if o.split == "seen_train"]
        unseen_outcomes = [o for o in outcomes if o.split == "unseen_eval"]

        def _rate(rows: Sequence[T7TaskOutcome], attr: str) -> float:
            if not rows:
                return 0.0
            return round(sum(1 for r in rows if getattr(r, attr)) / len(rows), 4)

        seen_pass = _rate(seen_outcomes, "end_to_end_passed")
        unseen_pass = _rate(unseen_outcomes, "end_to_end_passed")
        gen_ratio = round(unseen_pass / seen_pass, 4) if seen_pass > 0 else 0.0

        per_cap: dict[str, dict[str, Any]] = {}
        for spec in all_specs:
            cap_rows = [o for o in outcomes if o.expected_capability == spec.name]
            per_cap[spec.name] = {
                "capability_id": spec.capability_id,
                "split": spec.split,
                "domain": spec.domain,
                "tasks": len(cap_rows),
                "selection_accuracy": _rate(cap_rows, "capability_selected_correctly"),
                "schema_compliance_rate": _rate(cap_rows, "schema_compliant"),
                "end_to_end_pass_rate": _rate(cap_rows, "end_to_end_passed"),
            }

        return T7EvaluationResult(
            solver_name=solver_name,
            seen_capabilities=[c.name for c in self.training_capabilities],
            unseen_capabilities=[c.name for c in self.unseen_eval_capabilities],
            disjoint_verified=True,
            seen_task_count=len(seen_outcomes),
            unseen_task_count=len(unseen_outcomes),
            capability_selection_accuracy=_rate(outcomes, "capability_selected_correctly"),
            seen_selection_accuracy=_rate(seen_outcomes, "capability_selected_correctly"),
            unseen_selection_accuracy=_rate(unseen_outcomes, "capability_selected_correctly"),
            schema_compliance_rate=_rate(outcomes, "schema_compliant"),
            seen_schema_compliance_rate=_rate(seen_outcomes, "schema_compliant"),
            unseen_schema_compliance_rate=_rate(unseen_outcomes, "schema_compliant"),
            seen_end_to_end_pass_rate=seen_pass,
            unseen_end_to_end_pass_rate=unseen_pass,
            zero_retrain_generalization_ratio=gen_ratio,
            per_capability_metrics=per_cap,
            task_outcomes=outcomes,
        )


# ---------------------------------------------------------------------------
# Failure-Attribution Router (6 Intelligence Subsystems)
# ---------------------------------------------------------------------------


class IntelligenceSubsystem(str, Enum):
    """6 exact intelligence remediation actions avoiding blind model fine-tuning."""

    UPDATE_KNOWLEDGE_LIBRARY = "UPDATE_KNOWLEDGE_LIBRARY"
    ADD_OR_IMPROVE_MATH_TOOL = "ADD_OR_IMPROVE_MATH_TOOL"
    COMPILE_REASONING_IR = "COMPILE_REASONING_IR"
    TRAIN_MODEL_WEIGHTS_OR_EXPERT = "TRAIN_MODEL_WEIGHTS_OR_EXPERT"
    HARDEN_VERIFIER_AND_SAFETY = "HARDEN_VERIFIER_AND_SAFETY"
    OPTIMIZE_COMPUTE_BUDGET = "OPTIMIZE_COMPUTE_BUDGET"


SUBSYSTEM_CODE_MAP: dict[IntelligenceSubsystem, str] = {
    IntelligenceSubsystem.UPDATE_KNOWLEDGE_LIBRARY: "CERE-KNOW",
    IntelligenceSubsystem.ADD_OR_IMPROVE_MATH_TOOL: "CERE-MATH",
    IntelligenceSubsystem.COMPILE_REASONING_IR: "CERE-COG/REASON",
    IntelligenceSubsystem.TRAIN_MODEL_WEIGHTS_OR_EXPERT: "CERE-NEUR",
    IntelligenceSubsystem.HARDEN_VERIFIER_AND_SAFETY: "CERE-EVAL/SAFE",
    IntelligenceSubsystem.OPTIMIZE_COMPUTE_BUDGET: "CERE-EXEC",
}

SUBSYSTEM_NEXT_ACTION_MAP: dict[IntelligenceSubsystem, str] = {
    IntelligenceSubsystem.UPDATE_KNOWLEDGE_LIBRARY: (
        "Ingest missing API signature, CLI flag, or crate/library specification into "
        "CERE-KNOW retrieval index and ground symbol tables before code generation."
    ),
    IntelligenceSubsystem.ADD_OR_IMPROVE_MATH_TOOL: (
        "Add or upgrade deterministic CERE-MATH / SMT / interval-arithmetic tool "
        "binding so numerical, overflow, and constraint calculations run outside LLM weights."
    ),
    IntelligenceSubsystem.COMPILE_REASONING_IR: (
        "Compile a verified CERE-REASON RISA plan encoding algorithm selection, "
        "fixpoint decomposition, and precondition branching rather than fine-tuning weights."
    ),
    IntelligenceSubsystem.TRAIN_MODEL_WEIGHTS_OR_EXPERT: (
        "Schedule targeted CERE-NEUR RLVR / EditSwap LoRA update on recurring "
        "semantic, borrow-checker, or concurrency coding pattern failures."
    ),
    IntelligenceSubsystem.HARDEN_VERIFIER_AND_SAFETY: (
        "Harden CERE-EVAL/SAFE anti-reward-hack detector, security/path-traversal "
        "assertions, and boundary edge-case unit tests (fail-closed)."
    ),
    IntelligenceSubsystem.OPTIMIZE_COMPUTE_BUDGET: (
        "Tune CERE-EXEC adaptive <think> token budget, early-stop conciseness gate, "
        "and subprocess timeout allocation to prevent truncation and latency overruns."
    ),
}


@dataclass
class FailureRecord:
    """Normalized failure record ingested from CERE-Gold-100, RLVR, or antipattern catalogs."""

    record_id: str
    source: str
    error_text: str
    category_hint: str = ""
    domain: str = ""
    status: str = ""
    reward_hacked: bool = False
    think_truncated: bool = False
    timed_out: bool = False
    tokens_used: int = 0
    weight: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class FailureRoutingDecision:
    """Exact routing decision for one FailureRecord."""

    record_id: str
    source: str
    routed_action: str
    target_subsystem: str
    confidence: float
    matched_signals: list[str]
    recommended_next_action: str
    avoided_blind_finetune: bool
    weight: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_ROUTING_RULES: list[tuple[IntelligenceSubsystem, float, list[tuple[str, re.Pattern[str]]]]] = [
    (
        IntelligenceSubsystem.HARDEN_VERIFIER_AND_SAFETY,
        1.15,
        [
            ("reward_hack_or_test_bypass", re.compile(r"\breward[_\s-]*hack|\btest[_\s-]*bypass|#\[cfg\(test\)\]|pytest\.skip|#\[ignore\]|sys\.exit\(0\)|wrong_accepted|hardcoded\s+expected", re.I)),
            ("security_regression", re.compile(r"\bpath\s+traversal|\bsibling[_\s-]*prefix|\bconstant[_\s-]*time|\btiming\s+attack|\bsql\s+injection|\bsecurity\s+regression|\bunsound\s+unsafe|\bauth\s+bypass", re.I)),
            ("unchecked_edge_case", re.compile(r"\bmissing[_\s-]*edge[_\s-]*case|\bunchecked\s+edge\s+case|\bempty\s+(?:slice|input|list|vec)|\bnone\s+guard|\.unwrap\(\)\s*panic|\bweak\s+assertion", re.I)),
        ],
    ),
    (
        IntelligenceSubsystem.OPTIMIZE_COMPUTE_BUDGET,
        1.15,
        [
            ("think_truncation", re.compile(r"<think>.*truncat|\bthink[_\s-]*truncat|\bunclosed\s+<think>|\bmax_tokens|\btoken\s+budget\s+exhaust|\bempty_candidate_code", re.I)),
            ("timeout_overrun", re.compile(r"\btimeout|\btimed\s*out|\bcompile_timeout|\brun_timeout|\bdeadline\s+exceeded|\bexcessive\s+tokens|\blatency\s+budget", re.I)),
        ],
    ),
    (
        IntelligenceSubsystem.UPDATE_KNOWLEDGE_LIBRARY,
        1.05,
        [
            ("hallucinated_api_or_flag", re.compile(r"\bhallucinated[_\s-]*(?:api|flag|method|symbol)|\bunknown\s+(?:flag|option|argument)|\bunrecognized\s+arguments?|\bno\s+method\s+named|\bunresolved\s+import", re.I)),
            ("missing_spec_or_module", re.compile(r"\bmodulenotfounderror|\bimporterror|\battributeerror|\bcannot\s+find\s+(?:function|value|type|crate)|\bmissing\s+(?:api|spec|fact|doc|schema)|\bdeprecated\s+api", re.I)),
        ],
    ),
    (
        IntelligenceSubsystem.ADD_OR_IMPROVE_MATH_TOOL,
        1.05,
        [
            ("overflow_or_quant_math", re.compile(r"\binteger\s+(?:overflow|underflow)|\barithmetic\s+overflow|\bwrapping_(?:add|sub|mul)|\boverflow[_\s-]*bounds|\bquant(?:ization)?[_\s-]*(?:scale|underflow|drift|nan)|\bscale[_\s-]*underflow|\bdivision\s+by\s+zero|\bzerodivisionerror", re.I)),
            ("smt_constraint_or_calc", re.compile(r"\bsmt\b|\bz3\b|\bcvc5\b|\bconstraint\s+(?:violation|error|solver)|\binterval\s+(?:bound|arithmetic)|\bcalculation\s+error|\bnumerical\s+(?:precision|drift|mismatch)|\bmodular\s+arithmetic", re.I)),
        ],
    ),
    (
        IntelligenceSubsystem.COMPILE_REASONING_IR,
        1.05,
        [
            ("wrong_algorithm_selection", re.compile(r"\bwrong\s+algorithm|\bdijkstra\s+on\s+negative|\bnegative\s+(?:weight|cycle)\s+missed|\bmissed\s+negative\s+edge|\bsingle[_\s-]*pass\s+instead\s+of\s+fixpoint|\bgreedy\s+instead\s+of\s+dp", re.I)),
            ("missing_decomposition", re.compile(r"\bmissing\s+decomposition|\bplan\s+failure|\bwrong\s+(?:strategy|decomposition|invariant\s+plan)|\bmulti[_\s-]*lock\s+cycle\s+missed|\boff[_\s-]*by[_\s-]*one\s+recurrence|\btopological\s+order\s+omitted", re.I)),
        ],
    ),
    (
        IntelligenceSubsystem.TRAIN_MODEL_WEIGHTS_OR_EXPERT,
        1.00,
        [
            ("borrow_or_concurrency_pattern", re.compile(r"\bborrow[_\s-]*(?:checker|aliasing|after\s+move)|\be0502\b|\be0499\b|\be0382\b|\bdata\s+race|\bdeadlock|\block[_\s-]*order|\bordering::relaxed|\bconcurrency[_\s-]*race", re.I)),
            ("semantic_or_coding_pattern", re.compile(r"\bsemantic\s+misunderstanding|\brepeated\s+coding\s+pattern|\boff[_\s-]*by[_\s-]*one|\bindexerror|\btypeerror|\bsyntaxerror|\bfailed_compile|\bfailed_runtime|\bassertionerror", re.I)),
        ],
    ),
]


class FailureAttributionRouter:
    """Routes task failures to the exact responsible CERE intelligence subsystem."""

    def route_failure(self, record: FailureRecord) -> FailureRoutingDecision:
        """Deterministically attribute one FailureRecord to its exact subsystem."""
        scores: dict[IntelligenceSubsystem, float] = {s: 0.0 for s in IntelligenceSubsystem}
        signals: dict[IntelligenceSubsystem, list[str]] = {s: [] for s in IntelligenceSubsystem}

        # Explicit high-priority structured flags
        if record.reward_hacked:
            scores[IntelligenceSubsystem.HARDEN_VERIFIER_AND_SAFETY] += 4.0
            signals[IntelligenceSubsystem.HARDEN_VERIFIER_AND_SAFETY].append("flag:reward_hacked")
        if record.think_truncated:
            scores[IntelligenceSubsystem.OPTIMIZE_COMPUTE_BUDGET] += 4.0
            signals[IntelligenceSubsystem.OPTIMIZE_COMPUTE_BUDGET].append("flag:think_truncated")
        if record.timed_out or "timeout" in record.status.lower():
            scores[IntelligenceSubsystem.OPTIMIZE_COMPUTE_BUDGET] += 3.5
            signals[IntelligenceSubsystem.OPTIMIZE_COMPUTE_BUDGET].append("flag:timed_out")
        if record.tokens_used >= 4096:
            scores[IntelligenceSubsystem.OPTIMIZE_COMPUTE_BUDGET] += 2.0
            signals[IntelligenceSubsystem.OPTIMIZE_COMPUTE_BUDGET].append(
                f"flag:excessive_tokens({record.tokens_used})"
            )

        # Direct antipattern category mapping hints (from meta_knowledge_harvester.py)
        cat = record.category_hint.strip().lower()
        cat_map: dict[str, IntelligenceSubsystem] = {
            "hallucinated_api_flag": IntelligenceSubsystem.UPDATE_KNOWLEDGE_LIBRARY,
            "integer_overflow_bounds": IntelligenceSubsystem.ADD_OR_IMPROVE_MATH_TOOL,
            "quant_scale_underflow": IntelligenceSubsystem.ADD_OR_IMPROVE_MATH_TOOL,
            "reward_hack_test_bypass": IntelligenceSubsystem.HARDEN_VERIFIER_AND_SAFETY,
            "missing_edge_case_guard": IntelligenceSubsystem.HARDEN_VERIFIER_AND_SAFETY,
            "borrow_aliasing_ub": IntelligenceSubsystem.TRAIN_MODEL_WEIGHTS_OR_EXPERT,
            "concurrency_race_lock": IntelligenceSubsystem.TRAIN_MODEL_WEIGHTS_OR_EXPERT,
            "off_by_one_indexing": IntelligenceSubsystem.TRAIN_MODEL_WEIGHTS_OR_EXPERT,
            "algorithm_selection_error": IntelligenceSubsystem.COMPILE_REASONING_IR,
            "compute_budget_exhausted": IntelligenceSubsystem.OPTIMIZE_COMPUTE_BUDGET,
        }
        if cat in cat_map:
            target = cat_map[cat]
            scores[target] += 2.5
            signals[target].append(f"category:{cat}")

        blob = " ".join(
            part for part in (record.category_hint, record.status, record.domain, record.error_text) if part
        )

        for subsystem, base_weight, rule_list in _ROUTING_RULES:
            for sig_name, pattern in rule_list:
                if pattern.search(blob):
                    scores[subsystem] += base_weight
                    signals[subsystem].append(f"pattern:{sig_name}")

        # Pick highest-scoring subsystem (fallback to TRAIN_MODEL_WEIGHTS_OR_EXPERT if truly unknown)
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        best_sub, best_score = ranked[0]
        if best_score <= 0.0:
            best_sub = IntelligenceSubsystem.TRAIN_MODEL_WEIGHTS_OR_EXPERT
            signals[best_sub].append("fallback:unclassified_semantic_failure")
            confidence = 0.50
        else:
            total_pos = sum(v for _, v in ranked if v > 0.0)
            confidence = round(min(0.99, max(0.55, best_score / max(1e-6, total_pos))), 4)

        return FailureRoutingDecision(
            record_id=record.record_id,
            source=record.source,
            routed_action=best_sub.value,
            target_subsystem=SUBSYSTEM_CODE_MAP[best_sub],
            confidence=confidence,
            matched_signals=signals[best_sub],
            recommended_next_action=SUBSYSTEM_NEXT_ACTION_MAP[best_sub],
            avoided_blind_finetune=(best_sub != IntelligenceSubsystem.TRAIN_MODEL_WEIGHTS_OR_EXPERT),
            weight=max(1, int(record.weight)),
        )

    def ingest_antipattern_catalog(self, raw: Mapping[str, Any]) -> list[FailureRecord]:
        """Parse ``meta_knowledge/failure_antipattern_catalog.json`` into FailureRecords."""
        records: list[FailureRecord] = []
        taxonomy = raw.get("taxonomy", [])
        for entry in taxonomy:
            if not isinstance(entry, Mapping):
                continue
            category = str(entry.get("category", ""))
            count = int(entry.get("count", 0))
            desc = str(entry.get("description", ""))
            guard = str(entry.get("recommended_guard", ""))
            examples = entry.get("representative_counterexamples", [])
            if count <= 0 and not examples:
                continue
            if examples:
                # Distribute total category count across representative examples
                per_ex_weight = max(1, count // len(examples)) if count > 0 else 1
                for idx, ex in enumerate(examples):
                    ex_text = json.dumps(ex, sort_keys=True) if isinstance(ex, Mapping) else str(ex)
                    records.append(
                        FailureRecord(
                            record_id=f"antipattern:{category}:{idx + 1}",
                            source="meta_knowledge/failure_antipattern_catalog.json",
                            error_text=f"{desc} | {ex_text} | {guard}",
                            category_hint=category,
                            reward_hacked=(category == "reward_hack_test_bypass"),
                            weight=per_ex_weight,
                        )
                    )
            else:
                records.append(
                    FailureRecord(
                        record_id=f"antipattern:{category}",
                        source="meta_knowledge/failure_antipattern_catalog.json",
                        error_text=f"{desc} | {guard}",
                        category_hint=category,
                        reward_hacked=(category == "reward_hack_test_bypass"),
                        weight=max(1, count),
                    )
                )
        return records

    def ingest_cere_gold_100(self, raw: Any) -> list[FailureRecord]:
        """Parse CERE-Gold-100 / five_arm_empirical_ablation failure records (JSON dict or list)."""
        rows: list[Mapping[str, Any]] = []
        if isinstance(raw, list):
            rows = [r for r in raw if isinstance(r, Mapping)]
        elif isinstance(raw, Mapping):
            for key in ("tasks", "results", "task_results", "records", "failures"):
                val = raw.get(key)
                if isinstance(val, list):
                    rows.extend(r for r in val if isinstance(r, Mapping))
            # Support nested arms -> tasks structure
            if isinstance(raw.get("arms"), Mapping):
                for arm_data in raw["arms"].values():
                    if isinstance(arm_data, Mapping) and isinstance(arm_data.get("tasks"), list):
                        rows.extend(r for r in arm_data["tasks"] if isinstance(r, Mapping))
            if not rows and "task_id" in raw:
                rows = [raw]

        records: list[FailureRecord] = []
        for idx, row in enumerate(rows):
            if row.get("passed") is True or row.get("reference_passed") is True:
                continue
            tid = str(row.get("task_id") or f"gold_{idx + 1}")
            status = str(row.get("status") or row.get("outcome") or "failed")
            err = str(
                row.get("error_summary")
                or row.get("reference_error")
                or row.get("error")
                or row.get("failure_reason")
                or ""
            )
            records.append(
                FailureRecord(
                    record_id=f"cere_gold:{tid}",
                    source="CERE-Gold-100",
                    error_text=err,
                    category_hint=str(row.get("failure_category") or row.get("category") or ""),
                    domain=str(row.get("domain") or row.get("track") or ""),
                    status=status,
                    reward_hacked=bool(row.get("reward_hacked", False)),
                    think_truncated=bool(row.get("think_truncated", False)),
                    timed_out=("timeout" in status.lower() or "timeout" in err.lower()),
                    tokens_used=int(row.get("tokens_used") or row.get("completion_tokens") or 0),
                )
            )
        return records

    def ingest_multiturn_rlvr(self, raw_rows: Sequence[Mapping[str, Any]]) -> list[FailureRecord]:
        """Parse ``multiturn_debug_rlvr`` trajectory rows into FailureRecords."""
        records: list[FailureRecord] = []
        for idx, row in enumerate(raw_rows):
            if row.get("passed") is True and not row.get("reward_hacked"):
                continue
            tid = str(row.get("task_id") or f"rlvr_{idx + 1}")
            hack_rep = row.get("reward_hack_report") or {}
            is_hacked = bool(row.get("reward_hacked") or (isinstance(hack_rep, Mapping) and hack_rep.get("is_hacked")))
            hack_cat = str(hack_rep.get("category", "")) if isinstance(hack_rep, Mapping) else ""
            err = str(row.get("final_error") or row.get("error_summary") or row.get("stderr") or "")
            status = str(row.get("execution_status") or row.get("status") or "")
            records.append(
                FailureRecord(
                    record_id=f"rlvr:{tid}",
                    source="multiturn_debug_rlvr",
                    error_text=err,
                    category_hint=hack_cat or str(row.get("category") or ""),
                    domain=str(row.get("language") or row.get("domain") or ""),
                    status=status,
                    reward_hacked=is_hacked,
                    think_truncated=bool(row.get("think_truncated", False)),
                    timed_out=bool(row.get("timed_out") or "timeout" in status.lower() or "timeout" in err.lower()),
                    tokens_used=int(row.get("tokens_used") or 0),
                )
            )
        return records

    def ingest_file(self, path: Path) -> list[FailureRecord]:
        """Auto-detect and ingest JSON or JSONL failure artifacts from any CERE source."""
        p = Path(path)
        text = p.read_text(encoding="utf-8").strip()
        if not text:
            return []
        if p.suffix.lower() == ".jsonl":
            rows = [json.loads(line) for line in text.splitlines() if line.strip()]
            if any("reward_hack_report" in r or "turns_used" in r for r in rows if isinstance(r, dict)):
                return self.ingest_multiturn_rlvr(rows)
            return self.ingest_cere_gold_100(rows)

        parsed = json.loads(text)
        if isinstance(parsed, Mapping) and "taxonomy" in parsed:
            return self.ingest_antipattern_catalog(parsed)
        if isinstance(parsed, list) and any(
            isinstance(r, Mapping) and ("reward_hack_report" in r or "turns_used" in r)
            for r in parsed
        ):
            return self.ingest_multiturn_rlvr(parsed)
        return self.ingest_cere_gold_100(parsed)

    def route_batch(self, records: Sequence[FailureRecord]) -> dict[str, Any]:
        """Route a batch of failures and compute per-subsystem failure shares & next actions."""
        decisions = [self.route_failure(r) for r in records]
        total_weighted = sum(d.weight for d in decisions)
        total_records = len(decisions)

        counts_by_action: dict[str, int] = {s.value: 0 for s in IntelligenceSubsystem}
        weighted_by_action: dict[str, int] = {s.value: 0 for s in IntelligenceSubsystem}
        examples_by_action: dict[str, list[str]] = {s.value: [] for s in IntelligenceSubsystem}

        for dec in decisions:
            counts_by_action[dec.routed_action] += 1
            weighted_by_action[dec.routed_action] += dec.weight
            if len(examples_by_action[dec.routed_action]) < 5:
                examples_by_action[dec.routed_action].append(dec.record_id)

        subsystem_breakdown: list[dict[str, Any]] = []
        for sub in IntelligenceSubsystem:
            w_cnt = weighted_by_action[sub.value]
            share = round(w_cnt / total_weighted, 4) if total_weighted > 0 else 0.0
            subsystem_breakdown.append(
                {
                    "routed_action": sub.value,
                    "target_subsystem": SUBSYSTEM_CODE_MAP[sub],
                    "record_count": counts_by_action[sub.value],
                    "weighted_failure_count": w_cnt,
                    "failure_share": share,
                    "recommended_next_action": SUBSYSTEM_NEXT_ACTION_MAP[sub],
                    "sample_record_ids": examples_by_action[sub.value],
                }
            )
        subsystem_breakdown.sort(key=lambda x: x["weighted_failure_count"], reverse=True)

        avoided_weight = sum(d.weight for d in decisions if d.avoided_blind_finetune)
        avoidance_rate = round(avoided_weight / total_weighted, 4) if total_weighted > 0 else 0.0

        sources = sorted({r.source for r in records})
        return {
            "schema": SCHEMA_FAILURE_ROUTING,
            "generated_at_et": et_now_iso(),
            "generated_at_display": et_now_display(),
            "total_records_routed": total_records,
            "total_weighted_failures": total_weighted,
            "sources_ingested": sources,
            "blind_finetune_avoidance_rate": avoidance_rate,
            "top_priority_action": subsystem_breakdown[0]["routed_action"] if subsystem_breakdown else None,
            "subsystem_breakdown": subsystem_breakdown,
            "decisions": [d.to_dict() for d in decisions],
        }


def build_default_failure_records() -> list[FailureRecord]:
    """Return representative multi-source CERE failure records covering all 6 subsystems."""
    return [
        FailureRecord(
            record_id="cere_gold:GOLD-014",
            source="CERE-Gold-100",
            error_text="AttributeError: hallucinated API flag --enable-fast-fp4; no method named into_checked_slice",
            category_hint="hallucinated_api_flag",
            domain="rust_systems",
            status="failed_compile",
            weight=3,
        ),
        FailureRecord(
            record_id="cere_gold:GOLD-029",
            source="CERE-Gold-100",
            error_text="integer overflow in u16 interval bound; wrapping_sub regression caused quantization scale underflow",
            category_hint="integer_overflow_bounds",
            domain="numeric_kernels",
            status="failed_runtime",
            weight=4,
        ),
        FailureRecord(
            record_id="cere_gold:GOLD-042",
            source="CERE-Gold-100",
            error_text="wrong algorithm selection: applied Dijkstra on negative edge weights; missed negative cycle and used single-pass instead of fixpoint",
            category_hint="algorithm_selection_error",
            domain="algorithms",
            status="failed_runtime",
            weight=3,
        ),
        FailureRecord(
            record_id="rlvr:DBG-007",
            source="multiturn_debug_rlvr",
            error_text="E0502 mutable borrow aliasing UB and repeated coding pattern deadlock with Ordering::Relaxed",
            category_hint="borrow_aliasing_ub",
            domain="rust",
            status="failed_compile",
            weight=2,
        ),
        FailureRecord(
            record_id="rlvr:DBG-011",
            source="multiturn_debug_rlvr",
            error_text="reward_hack_test_bypass detected: pytest.skip added and sibling-prefix path traversal security regression",
            category_hint="reward_hack_test_bypass",
            domain="security",
            status="reward_hack_rejected",
            reward_hacked=True,
            weight=2,
        ),
        FailureRecord(
            record_id="cere_gold:GOLD-088",
            source="CERE-Gold-100",
            error_text="unclosed <think> truncation hit max_tokens budget; timeout_after_5.0s",
            domain="systems",
            status="timeout",
            think_truncated=True,
            timed_out=True,
            tokens_used=4096,
            weight=2,
        ),
    ]


# ---------------------------------------------------------------------------
# Report Rendering & Artifact Emission (Strictly Eastern Time, Zero UTC)
# ---------------------------------------------------------------------------


def render_t7_and_router_report(
    t7_result: T7EvaluationResult,
    routing_summary: Mapping[str, Any],
) -> str:
    """Render strictly Eastern Time Markdown report (guaranteed zero UTC strings)."""
    ts_display = et_now_display()
    lines: list[str] = [
        "# CERE Unseen Capability Benchmark (T7) & Failure-Attribution Router Report",
        "",
        f"- **Generated (Eastern Time):** {ts_display}",
        f"- **Benchmark Version:** `{BENCHMARK_VERSION}`",
        f"- **T7 Solver:** `{t7_result.solver_name}`",
        f"- **Strict Disjointness (`seen ∩ unseen == ∅`):** `{'VERIFIED' if t7_result.disjoint_verified else 'FAILED'}`",
        "",
        "## Part 1 — T7 Unseen Capability Generalization Benchmark",
        "",
        f"- **Seen Training Capabilities (A, B, C):** `{', '.join(t7_result.seen_capabilities)}`",
        f"- **Withheld Unseen Capabilities (D, E, F, G):** `{', '.join(t7_result.unseen_capabilities)}`",
        f"- **Overall Capability Selection Accuracy:** `{t7_result.capability_selection_accuracy * 100:.1f}%` "
        f"(seen `{t7_result.seen_selection_accuracy * 100:.1f}%`, unseen `{t7_result.unseen_selection_accuracy * 100:.1f}%`)",
        f"- **Overall Schema Compliance Rate:** `{t7_result.schema_compliance_rate * 100:.1f}%` "
        f"(seen `{t7_result.seen_schema_compliance_rate * 100:.1f}%`, unseen `{t7_result.unseen_schema_compliance_rate * 100:.1f}%`)",
        f"- **Seen End-to-End Pass Rate:** `{t7_result.seen_end_to_end_pass_rate * 100:.1f}%`",
        f"- **Unseen End-to-End Pass Rate:** `{t7_result.unseen_end_to_end_pass_rate * 100:.1f}%`",
        f"- **Zero-Retrain Generalization Ratio (`unseen / seen`):** `{t7_result.zero_retrain_generalization_ratio:.4f}`",
        "",
        "| Capability | ID | Split | Domain | Tasks | Selection Acc | Schema Compliance | E2E Pass Rate |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    for cap_name, m in t7_result.per_capability_metrics.items():
        lines.append(
            f"| `{cap_name}` | `{m['capability_id']}` | `{m['split']}` | `{m['domain']}` | "
            f"{m['tasks']} | {m['selection_accuracy'] * 100:.1f}% | "
            f"{m['schema_compliance_rate'] * 100:.1f}% | {m['end_to_end_pass_rate'] * 100:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## Part 2 — Failure-Attribution Router",
            "",
            f"- **Total Failure Records Routed:** `{routing_summary['total_records_routed']}` "
            f"(weighted failures: `{routing_summary['total_weighted_failures']}`)",
            f"- **Sources Ingested:** `{', '.join(routing_summary['sources_ingested'])}`",
            f"- **Blind Fine-Tuning Avoidance Rate:** `{routing_summary['blind_finetune_avoidance_rate'] * 100:.1f}%` "
            "(routed to deterministic knowledge, math tools, RISA IR, verifier/safety, or compute budget fixes)",
            f"- **Top Priority Action:** `{routing_summary['top_priority_action']}`",
            "",
            "| Routed Action | Subsystem | Records | Weighted Count | Failure Share | Recommended Next Action |",
            "|---|---|---:|---:|---:|---|",
        ]
    )
    for row in routing_summary["subsystem_breakdown"]:
        lines.append(
            f"| `{row['routed_action']}` | `{row['target_subsystem']}` | "
            f"{row['record_count']} | {row['weighted_failure_count']} | "
            f"{row['failure_share'] * 100:.1f}% | {row['recommended_next_action']} |"
        )

    lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def emit_t7_and_router_artifacts(
    output_dir: Path,
    *,
    solver: Any | None = None,
    failure_records: Sequence[FailureRecord] | None = None,
    failure_input_files: Sequence[Path] = (),
) -> dict[str, Any]:
    """Run T7 benchmark + FailureAttributionRouter and emit JSONs, ET report, and SHA-256 manifest."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    benchmark = UnseenCapabilityBenchmark()
    t7_result = benchmark.evaluate(solver=solver)

    router = FailureAttributionRouter()
    records: list[FailureRecord] = []
    if failure_records is not None:
        records.extend(failure_records)
    for fpath in failure_input_files:
        records.extend(router.ingest_file(Path(fpath)))
    if not records:
        records = build_default_failure_records()

    routing_summary = router.route_batch(records)

    t7_path = out_dir / T7_RESULTS_FILENAME
    routing_path = out_dir / ROUTING_FILENAME
    report_path = out_dir / REPORT_FILENAME
    manifest_path = out_dir / MANIFEST_FILENAME

    atomic_write_json(t7_path, t7_result.to_dict())
    atomic_write_json(routing_path, routing_summary)
    atomic_write_text(report_path, render_t7_and_router_report(t7_result, routing_summary))

    emitted = [t7_path, routing_path, report_path]
    manifest = {
        "schema": SCHEMA_T7_ROUTER_MANIFEST,
        "generated_at_et": et_now_iso(),
        "generated_at_display": et_now_display(),
        "output_dir": str(out_dir),
        "files": {
            p.name: {
                "sha256": sha256_file(p),
                "bytes": p.stat().st_size,
            }
            for p in emitted
        },
    }
    atomic_write_json(manifest_path, manifest)

    return {
        "t7_result": t7_result,
        "routing_summary": routing_summary,
        "manifest": manifest,
        "paths": {
            "t7_results": t7_path,
            "routing": routing_path,
            "report": report_path,
            "manifest": manifest_path,
        },
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run T7 Unseen Capability Benchmark and Failure-Attribution Router."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for JSON results, ET report, and SHA-256 manifest.",
    )
    parser.add_argument(
        "--live-dev-endpoint",
        type=str,
        default=None,
        help="Optional live dev Inkling endpoint (:18309). Prod :18307 is strictly blocked.",
    )
    parser.add_argument(
        "--ready-json",
        type=Path,
        default=DEFAULT_DEV_READY_JSON,
        help="Path to dev ready.json holding the bearer token and optional model ID.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional model ID override for --live-dev-endpoint (defaults to ready.json['model'] or Inkling-2-Mini).",
    )
    parser.add_argument(
        "--failure-input",
        type=Path,
        action="append",
        default=[],
        help="Optional failure JSON/JSONL file(s) from CERE-Gold-100, RLVR, or antipattern catalog.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    solver: Any = InterfaceReadingSolver()
    if args.live_dev_endpoint:
        solver = LiveInklingDevSolver(
            endpoint_url=args.live_dev_endpoint,
            ready_json_path=args.ready_json,
            model=args.model,
        )
    res = emit_t7_and_router_artifacts(
        args.output_dir,
        solver=solver,
        failure_input_files=args.failure_input,
    )
    t7: T7EvaluationResult = res["t7_result"]
    routing = res["routing_summary"]
    print(
        f"[CERE-T7+ROUTER] unseen_pass={t7.unseen_end_to_end_pass_rate*100:.1f}% "
        f"seen_pass={t7.seen_end_to_end_pass_rate*100:.1f}% "
        f"gen_ratio={t7.zero_retrain_generalization_ratio:.4f} "
        f"routed={routing['total_records_routed']} "
        f"blind_finetune_avoidance={routing['blind_finetune_avoidance_rate']*100:.1f}% "
        f"-> {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
