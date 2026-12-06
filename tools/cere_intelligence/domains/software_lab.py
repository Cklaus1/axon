"""CERE Intelligence domain lab: software engineering (domain_id='software').

Real, mathematically verified analyzers and solvers:

1. Python AST static analysis: McCabe cyclomatic complexity, call graph with
   Tarjan/DFS recursion detection, and lock-order / wait-for deadlock detection
   (from event traces, from source AST, and from runtime resource-allocation
   graphs).
2. Database isolation verifier: dirty read, non-repeatable read, lost update and
   write skew detection plus a conflict-serializability precedence graph.
3. Distributed consensus quorum verifier (Raft/Paxos/flexible quorums) and a
   B-tree vs LSM-tree (leveled / tiered) analytical storage cost model.
4. Software-Comp-10: ten non-trivial verification cases (``run_verification_suite``).

Pure stdlib (numpy is not even required here). All timestamps are US Eastern
Time. Heavy storage defaults to the UGREEN NAS and is never created on import.
``domain_sdk`` is imported lazily and optionally; this module is self-contained.
"""
from __future__ import annotations

import ast
import dataclasses
import importlib
import itertools
import math
import random
import re
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple
from zoneinfo import ZoneInfo

DOMAIN_ID = "software"
DOMAIN_TITLE = "Software Engineering Lab"
DOMAIN_VERSION = "1.0.0"
SUITE_ID = "Software-Comp-10"
ET = ZoneInfo("America/New_York")
DEFAULT_STORAGE_ROOT = Path("/mnt/nas/Models/cere-intelligence-library/domains/software")

COMPONENTS = (
    "python_ast_cyclomatic_complexity",
    "python_call_graph_recursion",
    "lock_order_deadlock_detector",
    "wait_for_graph_runtime_deadlock",
    "db_isolation_anomaly_detector",
    "conflict_serializability_graph",
    "quorum_split_brain_verifier",
    "btree_vs_lsm_cost_model",
)


# --------------------------------------------------------------------------
# Common self-contained manifest / verification / export types
# --------------------------------------------------------------------------
def now_et_iso() -> str:
    """Current time as an ISO-8601 string in US Eastern Time."""
    return datetime.now(ET).isoformat()


def _try_import_domain_sdk() -> Optional[Any]:
    """Lazily import the optional ``domain_sdk`` sibling module."""
    candidates = []
    if __package__:
        candidates.append(f"{__package__}.domain_sdk")
    candidates.append("tools.cere_intelligence.domains.domain_sdk")
    for name in candidates:
        try:
            return importlib.import_module(name)
        except ImportError:
            continue
    return None


@dataclass
class DomainLabManifest:
    domain_id: str
    title: str
    version: str
    storage_root: str
    components: List[str]
    verification_suite: str
    generated_at_et: str
    domain_sdk_available: bool = False
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class VerificationCaseResult:
    case_id: str
    title: str
    passed: bool
    detail: str
    metrics: Dict[str, Any] = field(default_factory=dict)
    elapsed_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class VerificationSuiteReport:
    suite_id: str
    domain_id: str
    total: int
    passed: int
    failed: int
    all_passed: bool
    cases: List[VerificationCaseResult]
    generated_at_et: str

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class HorizontalExportBundle:
    domain_id: str
    schema_version: str
    generated_at_et: str
    heavy_storage_root: str
    manifest: Dict[str, Any]
    verification: Optional[Dict[str, Any]]
    capabilities: List[str]
    entrypoints: List[str]
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def get_manifest(storage_root: Optional[Path] = None) -> DomainLabManifest:
    root = Path(storage_root) if storage_root is not None else DEFAULT_STORAGE_ROOT
    return DomainLabManifest(
        domain_id=DOMAIN_ID,
        title=DOMAIN_TITLE,
        version=DOMAIN_VERSION,
        storage_root=str(root),
        components=list(COMPONENTS),
        verification_suite=SUITE_ID,
        generated_at_et=now_et_iso(),
        domain_sdk_available=_try_import_domain_sdk() is not None,
        notes=["heavy artifacts live on the UGREEN NAS; nothing is created on import"],
    )


def export_horizontal_bundle(
    run_verification: bool = True, storage_root: Optional[Path] = None
) -> HorizontalExportBundle:
    manifest = get_manifest(storage_root)
    report = run_verification_suite() if run_verification else None
    return HorizontalExportBundle(
        domain_id=DOMAIN_ID,
        schema_version="1",
        generated_at_et=now_et_iso(),
        heavy_storage_root=manifest.storage_root,
        manifest=manifest.to_dict(),
        verification=report.to_dict() if report else None,
        capabilities=list(COMPONENTS),
        entrypoints=[
            "cyclomatic_complexity",
            "build_call_graph",
            "analyze_lock_trace",
            "analyze_source_lock_order",
            "detect_waitfor_cycles",
            "analyze_schedule",
            "build_precedence_graph",
            "quorum_check",
            "split_brain_check",
            "btree_cost_model",
            "lsm_cost_model",
            "run_verification_suite",
        ],
        tags=["software", "stem", "verified", "horizontal"],
    )


# --------------------------------------------------------------------------
# Graph utilities
# --------------------------------------------------------------------------
Graph = Mapping[Any, Iterable[Any]]


def _all_nodes(graph: Graph) -> List[Any]:
    nodes = set(graph)
    for vs in graph.values():
        nodes.update(vs)
    return sorted(nodes, key=str)


def tarjan_scc(graph: Graph) -> List[List[Any]]:
    """Iterative Tarjan strongly connected components (deterministic order)."""
    index: Dict[Any, int] = {}
    low: Dict[Any, int] = {}
    on_stack: Set[Any] = set()
    stack: List[Any] = []
    sccs: List[List[Any]] = []
    counter = 0
    for root in _all_nodes(graph):
        if root in index:
            continue
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        work = [(root, iter(sorted(set(graph.get(root, ())), key=str)))]
        while work:
            v, it = work[-1]
            advanced = False
            for w in it:
                if w not in index:
                    index[w] = low[w] = counter
                    counter += 1
                    stack.append(w)
                    on_stack.add(w)
                    work.append((w, iter(sorted(set(graph.get(w, ())), key=str))))
                    advanced = True
                    break
                if w in on_stack:
                    low[v] = min(low[v], index[w])
            if advanced:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[v])
            if low[v] == index[v]:
                comp = []
                while True:
                    w = stack.pop()
                    on_stack.discard(w)
                    comp.append(w)
                    if w == v:
                        break
                sccs.append(sorted(comp, key=str))
    return sccs


def find_cycle_dfs(graph: Graph) -> Optional[List[Any]]:
    """Iterative 3-colour DFS; returns one cycle ``[a, b, ..., a]`` or None."""
    WHITE, GREY, BLACK = 0, 1, 2
    color: Dict[Any, int] = defaultdict(int)
    for root in _all_nodes(graph):
        if color[root] != WHITE:
            continue
        color[root] = GREY
        path = [root]
        work = [iter(sorted(set(graph.get(root, ())), key=str))]
        while work:
            advanced = False
            for w in work[-1]:
                if color[w] == GREY:
                    return path[path.index(w):] + [w]
                if color[w] == WHITE:
                    color[w] = GREY
                    path.append(w)
                    work.append(iter(sorted(set(graph.get(w, ())), key=str)))
                    advanced = True
                    break
            if not advanced:
                work.pop()
                color[path.pop()] = BLACK
    return None


def _cycle_in_scc(graph: Graph, scc: Sequence[Any]) -> List[Any]:
    """Shortest cycle through ``scc[0]`` staying inside the SCC."""
    members = set(scc)
    start = scc[0]
    prev: Dict[Any, Any] = {}
    queue = deque()
    for w in sorted(set(graph.get(start, ())), key=str):
        if w in members and w not in prev:
            prev[w] = start
            queue.append(w)
    while queue:
        v = queue.popleft()
        if v == start:
            break
        for w in sorted(set(graph.get(v, ())), key=str):
            if w in members and w not in prev:
                prev[w] = v
                queue.append(w)
    if start not in prev:
        return [start, start]
    path = [start]
    cur = prev[start]
    while cur != start:
        path.append(cur)
        cur = prev[cur]
    path.append(start)
    path.reverse()
    return path


# --------------------------------------------------------------------------
# 1a. Python AST: cyclomatic complexity + call graph
# --------------------------------------------------------------------------
_FUNC_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef)


@dataclass
class _FuncInfo:
    qualname: str
    node: ast.AST
    cls: Optional[str]


def _collect_functions(tree: ast.AST) -> Dict[str, _FuncInfo]:
    funcs: Dict[str, _FuncInfo] = {}

    def walk(node: ast.AST, prefix: str, cls: Optional[str]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, _FUNC_TYPES):
                q = prefix + child.name
                funcs[q] = _FuncInfo(q, child, cls)
                walk(child, q + ".", cls)
            elif isinstance(child, ast.ClassDef):
                walk(child, prefix + child.name + ".", prefix + child.name)
            else:
                walk(child, prefix, cls)

    walk(tree, "", None)
    return funcs


def _own_nodes(func: ast.AST) -> Iterable[ast.AST]:
    """Nodes of a function body excluding nested function/class definitions."""
    stack = list(reversed(getattr(func, "body", [])))
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node, _FUNC_TYPES + (ast.ClassDef,)):
            continue
        stack.extend(reversed(list(ast.iter_child_nodes(node))))


def _is_wildcard_case(case: ast.AST) -> bool:
    pat = getattr(case, "pattern", None)
    return (
        getattr(case, "guard", None) is None
        and type(pat).__name__ == "MatchAs"
        and getattr(pat, "pattern", None) is None
    )


def _function_complexity(func: ast.AST) -> int:
    cc = 1
    for node in _own_nodes(func):
        if isinstance(node, (ast.If, ast.IfExp, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler)):
            cc += 1
        elif isinstance(node, ast.BoolOp):
            cc += len(node.values) - 1
        elif isinstance(node, ast.comprehension):
            cc += len(node.ifs)
        elif type(node).__name__ == "match_case":
            if not _is_wildcard_case(node):
                cc += 1
    return cc


def cyclomatic_complexity(source: str) -> Dict[str, int]:
    """McCabe complexity per function / async function / method (qualified name).

    ``1 + #(If, IfExp, For, AsyncFor, While, ExceptHandler) + sum(len(BoolOp)-1)
    + #comprehension-ifs + #non-wildcard match cases``. Nested functions are
    reported separately and do not inflate the enclosing function.
    """
    tree = ast.parse(source)
    return {q: _function_complexity(info.node) for q, info in _collect_functions(tree).items()}


def build_call_graph(source: str) -> Dict[str, Set[str]]:
    """Intra-module call graph restricted to functions defined in ``source``."""
    tree = ast.parse(source)
    funcs = _collect_functions(tree)
    classes = {
        n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)
    }
    graph: Dict[str, Set[str]] = {q: set() for q in funcs}
    for q, info in funcs.items():
        parts = q.split(".")
        scopes = [q]
        for i in range(len(parts) - 1, 0, -1):
            anc = ".".join(parts[:i])
            if anc in funcs:
                scopes.append(anc)
        for node in _own_nodes(info.node):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            target: Optional[str] = None
            if isinstance(fn, ast.Name):
                for scope in scopes:
                    cand = f"{scope}.{fn.id}"
                    if cand in funcs:
                        target = cand
                        break
                if target is None and fn.id in funcs:
                    target = fn.id
                if target is None and fn.id in classes and f"{fn.id}.__init__" in funcs:
                    target = f"{fn.id}.__init__"
            elif isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
                owner = fn.value.id
                if owner in ("self", "cls") and info.cls:
                    cand = f"{info.cls}.{fn.attr}"
                    target = cand if cand in funcs else None
                elif owner in classes:
                    cand = f"{owner}.{fn.attr}"
                    target = cand if cand in funcs else None
            if target is not None:
                graph[q].add(target)
    return graph


@dataclass
class RecursionReport:
    self_recursive: List[str]
    mutual_cycles: List[List[str]]
    cycle_witnesses: List[List[str]]
    recursive_functions: List[str]


def find_recursion(graph: Graph) -> RecursionReport:
    self_rec = sorted(n for n, vs in graph.items() if n in set(vs))
    mutual: List[List[str]] = []
    witnesses: List[List[str]] = []
    for scc in tarjan_scc(graph):
        if len(scc) > 1:
            mutual.append(scc)
            witnesses.append(_cycle_in_scc(graph, scc))
    rec = set(self_rec)
    for scc in mutual:
        rec.update(scc)
    return RecursionReport(self_rec, mutual, witnesses, sorted(rec))


# --------------------------------------------------------------------------
# 1b. Lock-order / wait-for deadlock detection
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class LockEvent:
    thread: str
    action: str  # 'acquire' | 'release' | 'reacquire' (state restore, no edges)
    lock: str


@dataclass
class LockCycle:
    locks: Tuple[str, ...]  # l0 -> l1 -> ... -> l0 (thread i holds l_i, wants l_{i+1})
    threads: Tuple[str, ...]


@dataclass
class DeadlockReport:
    deadlock_free: bool
    cycles: List[LockCycle]
    guarded_cycles: List[Tuple[str, ...]]
    lock_order_edges: List[Tuple[str, str, str]]
    unmatched_releases: List[Tuple[str, str]]
    held_at_end: Dict[str, List[str]]


_ACTION_ALIASES = {"lock": "acquire", "unlock": "release", "acquire": "acquire",
                   "release": "release", "reacquire": "reacquire"}


def _normalize_events(events: Iterable[Any]) -> List[LockEvent]:
    out = []
    for e in events:
        if isinstance(e, LockEvent):
            out.append(e)
            continue
        thread, action, lock = e
        act = _ACTION_ALIASES.get(str(action).lower())
        if act is None:
            raise ValueError(f"unknown lock action {action!r}")
        out.append(LockEvent(str(thread), act, str(lock)))
    return out


def _enumerate_lock_cycles(adj: Mapping[str, Set[str]], max_len: int, max_cycles: int) -> List[Tuple[str, ...]]:
    order = sorted(set(adj) | {w for vs in adj.values() for w in vs})
    rank = {n: i for i, n in enumerate(order)}
    cycles: List[Tuple[str, ...]] = []

    def dfs(start: str, node: str, path: List[str]) -> None:
        if len(cycles) >= max_cycles:
            return
        for w in sorted(adj.get(node, ())):
            if w == start and len(path) >= 2:
                cycles.append(tuple(path))
            elif rank[w] > rank[start] and w not in path and len(path) < max_len:
                path.append(w)
                dfs(start, w, path)
                path.pop()

    for s in order:
        dfs(s, s, [s])
    return cycles


def analyze_lock_trace(
    events: Iterable[Any], max_cycle_len: int = 8, max_cycles: int = 1000
) -> DeadlockReport:
    """Goodlock-style lock-order analysis of per-thread acquire/release traces.

    Builds the directed ``held -> requested`` graph; every elementary cycle
    whose edges can be attributed to pairwise-distinct threads that hold
    pairwise-disjoint lock sets (no common gate lock) is a real potential
    deadlock. Re-entrant acquisitions create no edges.
    """
    held: Dict[str, List[str]] = defaultdict(list)
    edges: Dict[Tuple[str, str], Set[Tuple[str, frozenset]]] = defaultdict(set)
    unmatched: List[Tuple[str, str]] = []
    for ev in _normalize_events(events):
        stack = held[ev.thread]
        if ev.action == "acquire":
            if ev.lock not in stack:
                snapshot = frozenset(stack)
                for h in snapshot:
                    edges[(h, ev.lock)].add((ev.thread, snapshot))
            stack.append(ev.lock)
        elif ev.action == "reacquire":
            stack.append(ev.lock)
        else:
            if ev.lock in stack:
                idx = len(stack) - 1 - stack[::-1].index(ev.lock)
                del stack[idx]
            else:
                unmatched.append((ev.thread, ev.lock))
    adj: Dict[str, Set[str]] = defaultdict(set)
    for (a, b) in edges:
        adj[a].add(b)
    real: List[LockCycle] = []
    guarded: List[Tuple[str, ...]] = []
    for cyc in _enumerate_lock_cycles(adj, max_cycle_len, max_cycles):
        k = len(cyc)
        options = [sorted(edges[(cyc[i], cyc[(i + 1) % k])], key=lambda x: (x[0], sorted(x[1]))) for i in range(k)]

        def assign(i: int, used: Set[str], union: frozenset, chosen: List[str]) -> Optional[List[str]]:
            if i == k:
                return list(chosen)
            for thread, hs in options[i]:
                if thread in used or (hs & union):
                    continue
                chosen.append(thread)
                res = assign(i + 1, used | {thread}, union | hs, chosen)
                chosen.pop()
                if res is not None:
                    return res
            return None

        sol = assign(0, set(), frozenset(), [])
        if sol is None:
            guarded.append(cyc)
        else:
            real.append(LockCycle(cyc, tuple(sol)))
    return DeadlockReport(
        deadlock_free=not real,
        cycles=real,
        guarded_cycles=guarded,
        lock_order_edges=sorted((a, b, t) for (a, b), s in edges.items() for t, _ in s),
        unmatched_releases=unmatched,
        held_at_end={t: list(s) for t, s in held.items() if s},
    )


_LOCK_HINTS = ("lock", "mutex", "semaphore")
_LOCK_CTORS = {"Lock", "RLock", "Semaphore", "BoundedSemaphore", "Condition"}


def _known_lock_names(tree: ast.AST) -> Set[str]:
    names: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Call):
            f = node.value.func
            ctor = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            if ctor in _LOCK_CTORS:
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                names.update(ast.unparse(t) for t in targets)
    return names


class _LockWalker:
    def __init__(self, thread: str, known: Set[str]):
        self.thread = thread
        self.known = known
        self.events: List[LockEvent] = []
        self.held: List[str] = []

    def lock_name(self, expr: ast.AST) -> Optional[str]:
        name = ast.unparse(expr)
        low = name.lower()
        if name in self.known or any(h in low for h in _LOCK_HINTS):
            return name
        return None

    def acquire(self, name: str) -> None:
        self.events.append(LockEvent(self.thread, "acquire", name))
        self.held.append(name)

    def release(self, name: str) -> None:
        self.events.append(LockEvent(self.thread, "release", name))
        if name in self.held:
            idx = len(self.held) - 1 - self.held[::-1].index(name)
            del self.held[idx]

    def restore(self, before: List[str]) -> None:
        extra = Counter(self.held) - Counter(before)
        missing = Counter(before) - Counter(self.held)
        for lock, c in extra.items():
            for _ in range(c):
                self.events.append(LockEvent(self.thread, "release", lock))
        for lock, c in missing.items():
            for _ in range(c):
                self.events.append(LockEvent(self.thread, "reacquire", lock))
        self.held = list(before)

    def branch(self, stmts: Sequence[ast.stmt]) -> None:
        before = list(self.held)
        self.body(stmts)
        self.restore(before)

    def body(self, stmts: Sequence[ast.stmt]) -> None:
        for s in stmts:
            self.stmt(s)

    def _call_stmt(self, call: ast.AST) -> None:
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute):
            if call.func.attr == "acquire":
                self.acquire(ast.unparse(call.func.value))
            elif call.func.attr == "release":
                self.release(ast.unparse(call.func.value))

    def stmt(self, s: ast.stmt) -> None:
        if isinstance(s, (ast.With, ast.AsyncWith)):
            taken = []
            for item in s.items:
                n = self.lock_name(item.context_expr)
                if n is not None:
                    self.acquire(n)
                    taken.append(n)
            self.body(s.body)
            for n in reversed(taken):
                self.release(n)
        elif isinstance(s, ast.Expr):
            self._call_stmt(s.value)
        elif isinstance(s, (ast.Assign, ast.AnnAssign)):
            self._call_stmt(s.value)
        elif isinstance(s, ast.If):
            self.branch(s.body)
            self.branch(s.orelse)
        elif isinstance(s, (ast.For, ast.AsyncFor, ast.While)):
            self.branch(s.body)
            self.branch(s.orelse)
        elif isinstance(s, ast.Try) or type(s).__name__ == "TryStar":
            self.body(s.body)
            for h in s.handlers:
                self.branch(h.body)
            self.body(s.orelse)
            self.body(s.finalbody)
        elif type(s).__name__ == "Match":
            for case in s.cases:
                self.branch(case.body)


def extract_lock_events_from_source(source: str) -> List[LockEvent]:
    """Nested ``with`` / sequential ``acquire()``-``release()`` events per function.

    Each function (qualified name) is treated as one thread of control.
    """
    tree = ast.parse(source)
    known = _known_lock_names(tree)
    events: List[LockEvent] = []
    for q, info in _collect_functions(tree).items():
        w = _LockWalker(q, known)
        w.body(info.node.body)  # type: ignore[attr-defined]
        w.restore([])
        events.extend(ev for ev in w.events)
    return events


def analyze_source_lock_order(source: str) -> DeadlockReport:
    """Static lock-order inversion detection straight from Python source."""
    return analyze_lock_trace(extract_lock_events_from_source(source))


@dataclass
class WaitForCycle:
    threads: Tuple[str, ...]  # thread i waits for locks[i], held by thread i+1
    locks: Tuple[str, ...]


def detect_waitfor_cycles(
    holding: Mapping[str, str], waiting: Mapping[str, Any]
) -> List[WaitForCycle]:
    """Runtime resource-allocation graph: thread -> waiting_lock -> holding_thread.

    ``holding`` maps lock -> owning thread; ``waiting`` maps thread -> lock (or an
    iterable of locks). Returns one witness cycle per deadlocked component.
    """
    graph: Dict[str, Set[str]] = defaultdict(set)
    via: Dict[Tuple[str, str], str] = {}
    for thread, want in waiting.items():
        locks = [want] if isinstance(want, str) else list(want)
        for lock in locks:
            owner = holding.get(lock)
            if owner is not None and owner != thread:
                graph[thread].add(owner)
                via.setdefault((thread, owner), lock)
    out = []
    for scc in tarjan_scc(graph):
        has_cycle = len(scc) > 1
        if has_cycle:
            cyc = _cycle_in_scc(graph, scc)
            threads = tuple(cyc[:-1])
            locks = tuple(via[(cyc[i], cyc[i + 1])] for i in range(len(cyc) - 1))
            out.append(WaitForCycle(threads, locks))
    return out


# --------------------------------------------------------------------------
# 2. Database isolation & concurrency verifier
# --------------------------------------------------------------------------
_OPS = ("BEGIN", "READ", "WRITE", "COMMIT", "ABORT")


@dataclass(frozen=True)
class Operation:
    tx_id: str
    op: str
    item: Optional[str] = None
    value: Any = None

    def __post_init__(self) -> None:
        if self.op not in _OPS:
            raise ValueError(f"invalid op {self.op!r}; expected one of {_OPS}")
        if self.op in ("READ", "WRITE") and self.item is None:
            raise ValueError(f"{self.op} requires an item")


@dataclass(frozen=True)
class Anomaly:
    kind: str
    items: Tuple[str, ...]
    txs: Tuple[str, ...]
    positions: Tuple[int, ...]
    detail: str


_TOKEN = re.compile(r"^([BRWCA])(\d+)(?:\((\w+)\))?$")
_TOKEN_OPS = {"B": "BEGIN", "R": "READ", "W": "WRITE", "C": "COMMIT", "A": "ABORT"}


def parse_schedule(text: str) -> List[Operation]:
    """Parse e.g. ``"B1 R1(x) W2(x) C2 A1"`` (transactions become ``T1``...)."""
    ops = []
    for tok in text.split():
        m = _TOKEN.match(tok)
        if not m:
            raise ValueError(f"bad schedule token {tok!r}")
        ops.append(Operation(f"T{m.group(2)}", _TOKEN_OPS[m.group(1)], m.group(3)))
    return ops


@dataclass
class _TxInfo:
    begin: int
    commit: Optional[int] = None
    abort: Optional[int] = None
    reads: Dict[str, List[int]] = field(default_factory=lambda: defaultdict(list))
    writes: Dict[str, List[int]] = field(default_factory=lambda: defaultdict(list))

    @property
    def end(self) -> Optional[int]:
        return self.commit if self.commit is not None else self.abort


def _tx_table(ops: Sequence[Operation]) -> Dict[str, _TxInfo]:
    table: Dict[str, _TxInfo] = {}
    for pos, o in enumerate(ops):
        info = table.get(o.tx_id)
        if info is None:
            info = table[o.tx_id] = _TxInfo(begin=pos)
        if o.op == "COMMIT":
            info.commit = pos
        elif o.op == "ABORT":
            info.abort = pos
        elif o.op == "READ":
            info.reads[o.item].append(pos)  # type: ignore[index]
        elif o.op == "WRITE":
            info.writes[o.item].append(pos)  # type: ignore[index]
    return table


def detect_dirty_reads(ops: Sequence[Operation]) -> List[Anomaly]:
    table = _tx_table(ops)
    out = []
    for p, o in enumerate(ops):
        if o.op != "READ":
            continue
        for q in range(p - 1, -1, -1):
            w = ops[q]
            if w.op != "WRITE" or w.item != o.item:
                continue
            wt = table[w.tx_id]
            if wt.abort is not None and wt.abort < p:
                continue  # rolled back before the read: write is not visible
            if w.tx_id != o.tx_id and (wt.commit is None or wt.commit > p):
                fate = "aborts later" if wt.abort is not None else ("commits later" if wt.commit is not None else "never terminates")
                out.append(Anomaly("dirty_read", (o.item,), (o.tx_id, w.tx_id), (q, p),  # type: ignore[arg-type]
                                   f"{o.tx_id} read {o.item} written by uncommitted {w.tx_id} ({fate})"))
            break
    return out


def detect_non_repeatable_reads(ops: Sequence[Operation]) -> List[Anomaly]:
    table = _tx_table(ops)
    out = []
    for t, ti in table.items():
        for item, rpos in ti.reads.items():
            for p1, p2 in itertools.combinations(rpos, 2):
                if any(p1 < w < p2 for w in ti.writes.get(item, ())):
                    continue
                for u, ui in table.items():
                    if u == t or ui.commit is None or item not in ui.writes:
                        continue
                    if p1 < ui.commit < p2:
                        out.append(Anomaly("non_repeatable_read", (item,), (t, u), (p1, ui.commit, p2),
                                           f"{t} read {item} twice; {u} committed a write in between"))
    return _dedupe(out)


def detect_lost_updates(ops: Sequence[Operation]) -> List[Anomaly]:
    table = _tx_table(ops)
    out = []
    for a, b in itertools.permutations(table, 2):
        ta, tb = table[a], table[b]
        if ta.abort is not None or tb.abort is not None:
            continue
        for item in set(ta.writes) & set(tb.writes) & set(ta.reads) & set(tb.reads):
            for wa in ta.writes[item]:
                wbs = [w for w in tb.writes[item] if w > wa]
                if not wbs or not any(r < wa for r in ta.reads[item]):
                    continue
                wb = wbs[0]
                if any(r < wa for r in tb.reads[item]) and not any(wa < r < wb for r in tb.reads[item]):
                    out.append(Anomaly("lost_update", (item,), (a, b), (wa, wb),
                                       f"{b} overwrote {a}'s update to {item} without observing it"))
                    break
    return _dedupe(out)


def detect_write_skew(ops: Sequence[Operation]) -> List[Anomaly]:
    table = {t: i for t, i in _tx_table(ops).items() if i.commit is not None}
    out = []
    for a, b in itertools.combinations(sorted(table), 2):
        ta, tb = table[a], table[b]
        if not (ta.begin < tb.commit and tb.begin < ta.commit):  # type: ignore[operator]
            continue
        wa, wb, ra, rb = set(ta.writes), set(tb.writes), set(ta.reads), set(tb.reads)
        if wa & wb:
            continue  # overlapping writes are lost-update / first-committer-wins territory
        if (wa & rb) and (wb & ra):
            items = tuple(sorted((wa & rb) | (wb & ra)))
            out.append(Anomaly("write_skew", items, (a, b), (ta.begin, tb.begin),
                               f"{a} and {b} run concurrently, read each other's write sets and write disjoint items"))
    return out


def _dedupe(anoms: List[Anomaly]) -> List[Anomaly]:
    seen, out = set(), []
    for a in anoms:
        key = (a.kind, a.items, a.txs)
        if key not in seen:
            seen.add(key)
            out.append(a)
    return out


@dataclass
class PrecedenceResult:
    nodes: List[str]
    edges: Dict[Tuple[str, str], List[str]]  # (Ti, Tj) -> ["WR(x)", ...]
    serializable: bool
    cycle: Optional[List[str]]
    serial_order: Optional[List[str]]


def build_precedence_graph(ops: Sequence[Operation]) -> PrecedenceResult:
    """Conflict-serializability precedence graph over committed transactions."""
    table = _tx_table(ops)
    committed = [t for t, i in table.items() if i.commit is not None]
    cset = set(committed)
    edges: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    data = [(p, o) for p, o in enumerate(ops) if o.op in ("READ", "WRITE") and o.tx_id in cset]
    for i, (p, a) in enumerate(data):
        for q, b in data[i + 1:]:
            if a.tx_id == b.tx_id or a.item != b.item:
                continue
            if a.op == "READ" and b.op == "READ":
                continue
            label = f"{'W' if a.op == 'WRITE' else 'R'}{'W' if b.op == 'WRITE' else 'R'}({a.item})"
            if label not in edges[(a.tx_id, b.tx_id)]:
                edges[(a.tx_id, b.tx_id)].append(label)
    adj: Dict[str, Set[str]] = {t: set() for t in committed}
    for (a, b) in edges:
        adj[a].add(b)
    cycle = find_cycle_dfs(adj)
    order = None
    if cycle is None:
        indeg = {t: 0 for t in committed}
        for (_, b) in edges:
            indeg[b] += 1
        ready = deque(t for t in committed if indeg[t] == 0)
        order = []
        while ready:
            t = ready.popleft()
            order.append(t)
            for w in sorted(adj[t], key=committed.index):
                indeg[w] -= 1
                if indeg[w] == 0:
                    ready.append(w)
    return PrecedenceResult(committed, dict(edges), cycle is None, cycle, order)


@dataclass
class ScheduleAnalysis:
    anomalies: List[Anomaly]
    precedence: PrecedenceResult

    @property
    def kinds(self) -> List[str]:
        return sorted({a.kind for a in self.anomalies})


def analyze_schedule(ops: Sequence[Operation]) -> ScheduleAnalysis:
    anomalies = (detect_dirty_reads(ops) + detect_non_repeatable_reads(ops)
                 + detect_lost_updates(ops) + detect_write_skew(ops))
    return ScheduleAnalysis(anomalies, build_precedence_graph(ops))


# --------------------------------------------------------------------------
# 3a. Quorum / split-brain verifier
# --------------------------------------------------------------------------
@dataclass
class QuorumReport:
    n: int
    q_read: int
    q_write: int
    read_write_intersect: bool  # Q_r + Q_w > N
    write_write_intersect: bool  # 2 * Q_w > N
    safe: bool
    write_fault_tolerance: int
    read_fault_tolerance: int
    availability_fault_tolerance: int


def majority(n: int) -> int:
    return n // 2 + 1


def quorum_check(n: int, q_read: int, q_write: int) -> QuorumReport:
    if n < 1 or not (1 <= q_read <= n) or not (1 <= q_write <= n):
        raise ValueError("require n >= 1 and 1 <= Q_r, Q_w <= n")
    rw = q_read + q_write > n
    ww = 2 * q_write > n
    return QuorumReport(n, q_read, q_write, rw, ww, rw and ww, n - q_write, n - q_read, n - max(q_read, q_write))


@dataclass
class SplitBrainReport:
    n: int
    quorum: int
    partition_sizes: List[int]
    partitions_with_quorum: List[int]
    split_brain: bool
    safe_by_construction: bool


def split_brain_check(
    partition_sizes: Sequence[int], quorum: Optional[int] = None, n: Optional[int] = None
) -> SplitBrainReport:
    """Can more than one network partition form a write quorum / elect a leader?

    ``n`` defaults to the sum of partition sizes (extra nodes = crashed).
    ``quorum`` defaults to a majority of ``n`` (Raft).
    """
    sizes = list(partition_sizes)
    if any(s < 0 for s in sizes):
        raise ValueError("partition sizes must be non-negative")
    total = n if n is not None else sum(sizes)
    if sum(sizes) > total:
        raise ValueError("partitions exceed cluster size")
    q = quorum if quorum is not None else majority(total)
    if not 1 <= q <= total:
        raise ValueError("quorum out of range")
    winners = [i for i, s in enumerate(sizes) if s >= q]
    return SplitBrainReport(total, q, sizes, winners, len(winners) > 1, 2 * q > total)


def exhaustive_quorum_intersection(n: int, q_read: int, q_write: int) -> Dict[str, bool]:
    """Brute-force subset check used to validate the closed-form conditions."""
    nodes = range(n)
    rq = [set(c) for c in itertools.combinations(nodes, q_read)]
    wq = [set(c) for c in itertools.combinations(nodes, q_write)]
    return {
        "read_write": all(r & w for r in rq for w in wq),
        "write_write": all(a & b for a in wq for b in wq),
    }


def integer_partitions(n: int, max_part: Optional[int] = None) -> Iterable[Tuple[int, ...]]:
    if max_part is None:
        max_part = n
    if n == 0:
        yield ()
        return
    for k in range(min(n, max_part), 0, -1):
        for rest in integer_partitions(n - k, k):
            yield (k,) + rest


# --------------------------------------------------------------------------
# 3b. B-tree vs LSM-tree analytical cost model
# --------------------------------------------------------------------------
LN2 = math.log(2.0)


def bloom_fpr(bits_per_key: float) -> float:
    """Optimal-k Bloom filter false-positive rate: exp(-bits_per_key * ln(2)^2)."""
    if bits_per_key < 0:
        raise ValueError("bits_per_key must be >= 0")
    return math.exp(-bits_per_key * LN2 * LN2)


@dataclass
class StorageCost:
    engine: str
    policy: str
    levels: int
    runs: float
    write_amplification: float
    read_amplification: float  # I/Os for an existing-key point lookup
    space_amplification: float
    point_lookup_io: float
    zero_result_lookup_io: float
    range_scan_io: float
    bloom_fpr: float


def btree_cost_model(
    n_entries: int,
    entry_bytes: int = 128,
    page_bytes: int = 4096,
    key_pointer_bytes: int = 16,
    fill_factor: float = 0.69,
    scan_entries: int = 1000,
    cached_levels: int = 0,
) -> StorageCost:
    if n_entries < 1 or entry_bytes < 1 or page_bytes < entry_bytes or not 0 < fill_factor <= 1:
        raise ValueError("invalid B-tree parameters")
    leaf_cap = max(1, int(page_bytes // entry_bytes * fill_factor))
    fanout = max(2, int(page_bytes // key_pointer_bytes * fill_factor))
    nodes = math.ceil(n_entries / leaf_cap)
    height = 1
    while nodes > 1:
        nodes = math.ceil(nodes / fanout)
        height += 1
    io = max(1, height - cached_levels)
    scan = io + max(0, math.ceil(scan_entries / leaf_cap) - 1)
    return StorageCost(
        engine="btree", policy="in_place", levels=height, runs=1.0,
        write_amplification=page_bytes / entry_bytes,
        read_amplification=float(io), space_amplification=1.0 / fill_factor,
        point_lookup_io=float(io), zero_result_lookup_io=float(io),
        range_scan_io=float(scan), bloom_fpr=1.0,
    )


def lsm_levels(n_entries: int, entry_bytes: int, memtable_bytes: int, size_ratio: int) -> int:
    data = n_entries * entry_bytes
    levels, cap, total = 0, float(memtable_bytes), 0.0
    while total < data:
        cap *= size_ratio
        total += cap
        levels += 1
    return max(1, levels)


def lsm_cost_model(
    n_entries: int,
    policy: str = "leveled",
    entry_bytes: int = 128,
    page_bytes: int = 4096,
    memtable_bytes: int = 64 * 1024 * 1024,
    size_ratio: int = 10,
    bits_per_key: float = 10.0,
    scan_entries: int = 1000,
) -> StorageCost:
    if policy not in ("leveled", "tiered"):
        raise ValueError("policy must be 'leveled' or 'tiered'")
    if size_ratio < 2 or n_entries < 1:
        raise ValueError("size_ratio must be >= 2 and n_entries >= 1")
    T = size_ratio
    L = lsm_levels(n_entries, entry_bytes, memtable_bytes, T)
    if policy == "leveled":
        wa = L * (T + 1) / 2.0  # per level: 1 arrival + (T-1)/2 average re-merges
        runs = float(L)
        sa = 1.0 + 1.0 / T
    else:
        wa = float(L)  # each entry is written once per level
        runs = float(L * (T - 1))  # worst case: T-1 runs resident per level
        sa = float(T)  # worst-case obsolete versions
    fpr = bloom_fpr(bits_per_key)
    zero_io = runs * fpr
    exist_io = 1.0 + max(0.0, runs - 1.0) * fpr
    scan_pages = math.ceil(scan_entries * entry_bytes * sa / page_bytes)
    return StorageCost(
        engine="lsm", policy=policy, levels=L, runs=runs,
        write_amplification=wa, read_amplification=exist_io, space_amplification=sa,
        point_lookup_io=exist_io, zero_result_lookup_io=zero_io,
        range_scan_io=runs + scan_pages, bloom_fpr=fpr,
    )


def compare_storage_engines(n_entries: int, **kw: Any) -> Dict[str, StorageCost]:
    bt_keys = {"entry_bytes", "page_bytes", "scan_entries"}
    lsm_keys = bt_keys | {"memtable_bytes", "size_ratio", "bits_per_key"}
    return {
        "btree": btree_cost_model(n_entries, **{k: v for k, v in kw.items() if k in bt_keys}),
        "lsm_leveled": lsm_cost_model(n_entries, "leveled", **{k: v for k, v in kw.items() if k in lsm_keys}),
        "lsm_tiered": lsm_cost_model(n_entries, "tiered", **{k: v for k, v in kw.items() if k in lsm_keys}),
    }


# --------------------------------------------------------------------------
# 4. Software-Comp-10 verification suite
# --------------------------------------------------------------------------
CaseFn = Callable[[], Tuple[bool, str, Dict[str, Any]]]


def _case_cyclomatic():
    src = '''
def f(a, b, xs):
    if a and b or a:          # if +1, or +1, and +1
        pass
    for i in xs:              # +1
        pass
    while a:                  # +1
        a -= 1
    try:
        pass
    except ValueError:        # +1
        pass
    ys = [y for y in xs if y > 0 if y < 5]   # +2
    return 1 if a else 2      # +1

async def g(x):
    async for i in x:         # +1
        if i:                 # +1
            pass

class C:
    def m(self, v):
        match v:
            case 1:           # +1
                pass
            case 2:           # +1
                pass
            case _:           # wildcard: +0
                pass
    def outer(self):
        def inner(z):
            return z or 1     # inner: 2
        return 0              # outer unaffected: 1
'''
    cc = cyclomatic_complexity(src)
    expected = {"f": 10, "g": 3, "C.m": 3, "C.outer": 1, "C.outer.inner": 2}
    return cc == expected, f"got {cc}", {"complexities": cc}


def _case_call_graph():
    src = '''
def fact(n):
    return 1 if n < 2 else n * fact(n - 1)
def a(): return b()
def b(): return c()
def c(): return a()
def lone(): return fact(3)
def ping(n): return pong(n)
def pong(n): return ping(n) if n else 0
class K:
    def __init__(self): self.run()
    def run(self): return self.helper()
    def helper(self): return self.run()
def make(): return K()
'''
    g = build_call_graph(src)
    r = find_recursion(g)
    ok = (
        r.self_recursive == ["fact"]
        and sorted(map(tuple, r.mutual_cycles)) == [("K.helper", "K.run"), ("a", "b", "c"), ("ping", "pong")]
        and "lone" not in r.recursive_functions
        and "K.__init__" in g["make"]
        and all(w[0] == w[-1] for w in r.cycle_witnesses)
    )
    return ok, f"self={r.self_recursive} mutual={r.mutual_cycles}", {"edges": {k: sorted(v) for k, v in g.items()}}


def _case_lock_trace():
    ab_ba = [("T1", "acquire", "A"), ("T1", "acquire", "B"), ("T1", "release", "B"), ("T1", "release", "A"),
             ("T2", "acquire", "B"), ("T2", "acquire", "A"), ("T2", "release", "A"), ("T2", "release", "B")]
    r1 = analyze_lock_trace(ab_ba)
    three = [("T1", "acquire", "A"), ("T1", "acquire", "B"), ("T1", "release", "B"), ("T1", "release", "A"),
             ("T2", "acquire", "B"), ("T2", "acquire", "C"), ("T2", "release", "C"), ("T2", "release", "B"),
             ("T3", "acquire", "C"), ("T3", "acquire", "A"), ("T3", "release", "A"), ("T3", "release", "C")]
    r3 = analyze_lock_trace(three)
    gated = [("T1", "acquire", "G"), ("T1", "acquire", "A"), ("T1", "acquire", "B"),
             ("T1", "release", "B"), ("T1", "release", "A"), ("T1", "release", "G"),
             ("T2", "acquire", "G"), ("T2", "acquire", "B"), ("T2", "acquire", "A"),
             ("T2", "release", "A"), ("T2", "release", "B"), ("T2", "release", "G")]
    rg = analyze_lock_trace(gated)
    same_thread = [("T1", "acquire", "A"), ("T1", "acquire", "B"), ("T1", "release", "B"), ("T1", "release", "A"),
                   ("T1", "acquire", "B"), ("T1", "acquire", "A"), ("T1", "release", "A"), ("T1", "release", "B")]
    rs = analyze_lock_trace(same_thread)
    ordered = [("T1", "acquire", "A"), ("T1", "acquire", "B"), ("T2", "acquire", "A"), ("T2", "acquire", "B")]
    ro = analyze_lock_trace(ordered)
    ok = (
        not r1.deadlock_free and len(r1.cycles) == 1 and set(r1.cycles[0].threads) == {"T1", "T2"}
        and not r3.deadlock_free and any(len(c.locks) == 3 and set(c.threads) == {"T1", "T2", "T3"} for c in r3.cycles)
        and rg.deadlock_free and len(rg.guarded_cycles) >= 1
        and rs.deadlock_free and ro.deadlock_free
    )
    return ok, f"AB-BA cycles={len(r1.cycles)}, 3-way cycles={len(r3.cycles)}, gated guarded={len(rg.guarded_cycles)}", {}


def _case_lock_source():
    bad = '''
import threading
lock_a = threading.Lock()
lock_b = threading.Lock()
def worker1():
    with lock_a:
        with lock_b:
            pass
def worker2():
    lock_b.acquire()
    lock_a.acquire()
    lock_a.release()
    lock_b.release()
'''
    good = bad.replace("lock_b.acquire()\n    lock_a.acquire()\n    lock_a.release()\n    lock_b.release()",
                       "lock_a.acquire()\n    lock_b.acquire()\n    lock_b.release()\n    lock_a.release()")
    multi = '''
def w1():
    with lock_a, lock_b:
        pass
def w2():
    with lock_b:
        if cond:
            with lock_a:
                pass
'''
    rb, rg, rm = analyze_source_lock_order(bad), analyze_source_lock_order(good), analyze_source_lock_order(multi)
    ok = (not rb.deadlock_free and set(rb.cycles[0].locks) == {"lock_a", "lock_b"}
          and set(rb.cycles[0].threads) == {"worker1", "worker2"}
          and rg.deadlock_free and not rm.deadlock_free)
    return ok, f"bad cycles={len(rb.cycles)} good free={rg.deadlock_free} multi cycles={len(rm.cycles)}", {}


def _case_waitfor():
    holding = {"L1": "T1", "L2": "T2", "L3": "T3", "L4": "T4"}
    waiting = {"T1": "L2", "T2": "L3", "T3": "L1", "T4": "L1"}
    cyc = detect_waitfor_cycles(holding, waiting)
    ok_cycle = (len(cyc) == 1 and set(cyc[0].threads) == {"T1", "T2", "T3"}
                and all(holding[cyc[0].locks[i]] == cyc[0].threads[(i + 1) % 3] for i in range(3))
                and all(waiting[cyc[0].threads[i]] == cyc[0].locks[i] for i in range(3)))
    chain = detect_waitfor_cycles({"L1": "T1", "L2": "T2"}, {"T3": "L1", "T1": "L2"})
    multi = detect_waitfor_cycles({"L1": "T1", "L2": "T2"}, {"T1": ["L9", "L2"], "T2": ["L1"]})
    ok = ok_cycle and chain == [] and len(multi) == 1
    return ok, f"cycles={[(c.threads, c.locks) for c in cyc]}", {}


def _case_db_anomalies():
    dirty = analyze_schedule(parse_schedule("B1 B2 W1(x) R2(x) A1 C2"))
    dirty_commit = analyze_schedule(parse_schedule("B1 B2 W1(x) R2(x) C1 C2"))
    nrr = analyze_schedule(parse_schedule("B1 B2 R1(x) W2(x) C2 R1(x) C1"))
    lost = analyze_schedule(parse_schedule("B1 B2 R1(x) R2(x) W1(x) W2(x) C1 C2"))
    skew = analyze_schedule(parse_schedule("B1 B2 R1(x) R1(y) R2(x) R2(y) W1(x) W2(y) C1 C2"))
    clean = analyze_schedule(parse_schedule("B1 R1(x) W1(x) C1 B2 R2(x) W2(x) C2"))
    own = analyze_schedule(parse_schedule("B1 W1(x) R1(x) C1"))
    rolled_back = analyze_schedule(parse_schedule("B1 B2 W1(x) A1 R2(x) C2"))
    ok = (
        "dirty_read" in dirty.kinds and "dirty_read" in dirty_commit.kinds
        and "non_repeatable_read" in nrr.kinds and "dirty_read" not in nrr.kinds
        and "lost_update" in lost.kinds
        and "write_skew" in skew.kinds and "lost_update" not in skew.kinds
        and clean.anomalies == [] and own.anomalies == [] and rolled_back.anomalies == []
    )
    return ok, f"dirty={dirty.kinds} nrr={nrr.kinds} lost={lost.kinds} skew={skew.kinds}", {}


def _brute_force_serializable(ops: Sequence[Operation]) -> bool:
    txs = sorted({o.tx_id for o in ops})
    data = [(p, o) for p, o in enumerate(ops) if o.op in ("READ", "WRITE")]
    pairs = [(a.tx_id, b.tx_id) for i, (_, a) in enumerate(data) for (_, b) in data[i + 1:]
             if a.tx_id != b.tx_id and a.item == b.item and "WRITE" in (a.op, b.op)]
    for perm in itertools.permutations(txs):
        rank = {t: i for i, t in enumerate(perm)}
        if all(rank[a] < rank[b] for a, b in pairs):
            return True
    return False


def _case_precedence():
    bad = build_precedence_graph(parse_schedule("B1 B2 R1(x) W2(x) W2(y) C2 R1(y) C1"))
    good = build_precedence_graph(parse_schedule("B1 B2 R1(x) W1(x) R2(x) W2(y) C1 C2"))
    rng = random.Random(20260713)
    agree, n_ser = 0, 0
    trials = 300
    for _ in range(trials):
        per_tx = {}
        for t in ("T1", "T2", "T3"):
            per_tx[t] = [Operation(t, rng.choice(("READ", "WRITE")), rng.choice("xy")) for _ in range(rng.randint(1, 3))]
            per_tx[t].append(Operation(t, "COMMIT"))
        queues = {t: deque(v) for t, v in per_tx.items()}
        sched: List[Operation] = []
        while any(queues.values()):
            t = rng.choice([k for k, q in queues.items() if q])
            sched.append(queues[t].popleft())
        res = build_precedence_graph(sched)
        ref = _brute_force_serializable(sched)
        if res.serializable == ref:
            agree += 1
        n_ser += int(ref)
        if res.serial_order is not None:
            pos = {t: i for i, t in enumerate(res.serial_order)}
            if not all(pos[a] < pos[b] for (a, b) in res.edges):
                return False, "topological order violates an edge", {}
    ok = (not bad.serializable and bad.cycle is not None and bad.cycle[0] == bad.cycle[-1]
          and good.serializable and good.serial_order == ["T1", "T2"] and agree == trials and 0 < n_ser < trials)
    return ok, f"brute-force agreement {agree}/{trials}, serializable={n_ser}", {"agree": agree, "serializable": n_ser}


def _case_quorum():
    mismatches = 0
    for n in range(1, 7):
        for qr in range(1, n + 1):
            for qw in range(1, n + 1):
                rep = quorum_check(n, qr, qw)
                brute = exhaustive_quorum_intersection(n, qr, qw)
                if brute["read_write"] != rep.read_write_intersect or brute["write_write"] != rep.write_write_intersect:
                    mismatches += 1
    sb_wrong = 0
    for n in range(2, 10):
        for qw in range(1, n + 1):
            possible = any(split_brain_check(p, qw, n).split_brain for p in integer_partitions(n))
            if possible != (2 * qw <= n):
                sb_wrong += 1
    raft5 = quorum_check(5, 3, 3)
    flex = quorum_check(5, 2, 4)
    bad = quorum_check(6, 3, 3)
    ok = (
        mismatches == 0 and sb_wrong == 0
        and raft5.safe and raft5.write_fault_tolerance == 2
        and flex.safe and flex.read_fault_tolerance == 3 and flex.write_fault_tolerance == 1
        and not bad.safe and not bad.write_write_intersect
        and split_brain_check([3, 2]).split_brain is False
        and split_brain_check([3, 3], quorum=3).split_brain is True
        and split_brain_check([2, 2, 1]).partitions_with_quorum == []
    )
    return ok, f"formula-vs-brute mismatches={mismatches}, split-brain mismatches={sb_wrong}", {}


def _case_storage():
    fpr10 = bloom_fpr(10)
    bt = btree_cost_model(10**9, entry_bytes=128, page_bytes=4096, key_pointer_bytes=16, fill_factor=1.0)
    # leaf cap 32 -> 31,250,000 leaves; fanout 256 -> ceil: 122071 -> 477 -> 2 -> 1  => 5 levels
    lv = lsm_cost_model(10**9, "leveled", memtable_bytes=64 * 2**20, size_ratio=10)
    tr = lsm_cost_model(10**9, "tiered", memtable_bytes=64 * 2**20, size_ratio=10)
    small = lsm_cost_model(10, "leveled", memtable_bytes=2**20)
    no_bloom = lsm_cost_model(10**9, "leveled", bits_per_key=0.0)
    ok = (
        abs(fpr10 - 0.008194) < 1e-5 and abs(fpr10 - math.exp(-10 * math.log(2) ** 2)) < 1e-15
        and bt.levels == 5 and bt.write_amplification == 32.0 and bt.space_amplification == 1.0
        and lv.levels == tr.levels == lsm_levels(10**9, 128, 64 * 2**20, 10)
        and 128e9 <= sum(64 * 2**20 * 10 ** i for i in range(1, lv.levels + 1))
        and tr.write_amplification < lv.write_amplification
        and lv.zero_result_lookup_io < tr.zero_result_lookup_io
        and lv.range_scan_io < tr.range_scan_io
        and lv.space_amplification < tr.space_amplification
        and abs(no_bloom.zero_result_lookup_io - no_bloom.runs) < 1e-12
        and small.levels == 1
        and bt.point_lookup_io == 5.0 and lv.point_lookup_io < 1.2
    )
    return ok, f"fpr10={fpr10:.6f} btree_h={bt.levels} lsm_L={lv.levels} WA(lv/tr)={lv.write_amplification}/{tr.write_amplification}", \
        {"btree": dataclasses.asdict(bt), "leveled": dataclasses.asdict(lv), "tiered": dataclasses.asdict(tr)}


def _case_random_lock_property():
    rng = random.Random(4242)
    locks = [f"L{i}" for i in range(6)]
    false_pos = 0
    for _ in range(100):
        events = []
        for t in range(4):
            picks = sorted(rng.sample(locks, rng.randint(2, 4)), key=locks.index)
            events += [(f"T{t}", "acquire", l) for l in picks]
            events += [(f"T{t}", "release", l) for l in reversed(picks)]
        if not analyze_lock_trace(events).deadlock_free:
            false_pos += 1
    inverted = 0
    for _ in range(100):
        picks = sorted(rng.sample(locks, rng.randint(2, 4)), key=locks.index)
        events = [("T0", "acquire", l) for l in picks] + [("T0", "release", l) for l in reversed(picks)]
        events += [("T1", "acquire", l) for l in reversed(picks)] + [("T1", "release", l) for l in picks]
        if not analyze_lock_trace(events).deadlock_free:
            inverted += 1
    return false_pos == 0 and inverted == 100, f"globally ordered false positives={false_pos}, reversed detected={inverted}/100", {}


_CASES: List[Tuple[str, str, CaseFn]] = [
    ("SW-01", "McCabe cyclomatic complexity (if/or/and/for/while/except/comprehension/async/match/nested)", _case_cyclomatic),
    ("SW-02", "Call graph + Tarjan: self and mutual recursion incl. methods", _case_call_graph),
    ("SW-03", "Lock trace: AB-BA, 3-way cycle, gate lock, re-entrance", _case_lock_trace),
    ("SW-04", "Static lock-order inversion from Python source AST", _case_lock_source),
    ("SW-05", "Runtime wait-for graph deadlock cycles", _case_waitfor),
    ("SW-06", "DB anomalies: dirty/non-repeatable/lost update/write skew", _case_db_anomalies),
    ("SW-07", "Precedence graph vs brute-force serial-order oracle (300 random schedules)", _case_precedence),
    ("SW-08", "Quorum conditions vs exhaustive subset check; split-brain over all partitions", _case_quorum),
    ("SW-09", "B-tree vs LSM cost model: bloom FPR, height, WA/RA/SA ordering", _case_storage),
    ("SW-10", "Randomized lock-order property: ordered -> no deadlock, inverted -> detected", _case_random_lock_property),
]


def run_verification_suite() -> VerificationSuiteReport:
    results: List[VerificationCaseResult] = []
    for case_id, title, fn in _CASES:
        t0 = time.perf_counter()
        try:
            passed, detail, metrics = fn()
        except Exception as exc:  # a crashing case is a failing case
            passed, detail, metrics = False, f"exception: {type(exc).__name__}: {exc}", {}
        results.append(VerificationCaseResult(case_id, title, bool(passed), detail, metrics,
                                              time.perf_counter() - t0))
    n_pass = sum(r.passed for r in results)
    return VerificationSuiteReport(
        suite_id=SUITE_ID, domain_id=DOMAIN_ID, total=len(results), passed=n_pass,
        failed=len(results) - n_pass, all_passed=n_pass == len(results),
        cases=results, generated_at_et=now_et_iso(),
    )


if __name__ == "__main__":
    rep = run_verification_suite()
    for c in rep.cases:
        print(f"{'PASS' if c.passed else 'FAIL'} {c.case_id} {c.title} :: {c.detail}")
    print(f"{rep.suite_id}: {rep.passed}/{rep.total}")
