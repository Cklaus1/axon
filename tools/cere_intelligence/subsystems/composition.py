"""#27 ``cere/composition`` — Compositional Generalization.

Six verified algorithmic primitives (Dijkstra, Bayes, interval algebra, DAG scheduling,
structural-causal ``do()`` evaluation, modular arithmetic) and the ``CompGen-12``
benchmark: 12 novel skill-combination tasks where the exact output of one primitive
feeds the next.  The composed solver computes every answer from ``task.inputs`` (no answer
table); every single-skill baseline and the trivial baseline must fail all 12 tasks.

Standalone: standard library only.  ``spine`` is imported lazily.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime
from fractions import Fraction
from typing import Any, Callable, Mapping, Sequence
from zoneinfo import ZoneInfo

try:  # lazy / optional
    from . import spine as _spine
except ImportError:  # pragma: no cover
    _spine = None

SUBSYSTEM_ID = "cere/composition"
SUBSYSTEM_NUMBER = 27
SPINE_AVAILABLE = _spine is not None
ET_ZONE = ZoneInfo("America/New_York")

PRIMITIVES: tuple[str, ...] = (
    "graph_shortest_path",
    "probability_bayes",
    "temporal_interval",
    "constraint_schedule",
    "causal_intervention",
    "modular_arithmetic",
)


def now_et_iso() -> str:
    return datetime.now(ET_ZONE).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# 1. graph shortest path
# ---------------------------------------------------------------------------
def graph_shortest_path(
    edges: Sequence[tuple[Any, Any, float]], source: Any, target: Any
) -> tuple[float, list[Any]]:
    """Dijkstra on a directed graph with non-negative weights.

    Returns ``(distance, path)``; ``(inf, [])`` when unreachable.  Equal-distance ties are
    broken by the lexicographically smallest path, so the result is deterministic.
    """
    adj: dict[Any, list[tuple[Any, float]]] = {}
    nodes = {source, target}
    for e in edges:
        if len(e) != 3:
            raise ValueError("edges must be (u, v, weight) triples")
        u, v, w = e
        if isinstance(w, bool) or not isinstance(w, (int, float, Fraction)) or not math.isfinite(float(w)):
            raise ValueError(f"edge {u}->{v}: weight must be finite")
        if w < 0:
            raise ValueError(f"edge {u}->{v}: negative weight {w} not allowed")
        adj.setdefault(u, []).append((v, w))
        nodes.update((u, v))
    if source not in nodes or target not in nodes:
        raise ValueError("source/target not in graph")
    best: dict[Any, float] = {}
    heap: list[tuple[float, tuple[Any, ...]]] = [(0, (source,))]
    while heap:
        d, path = heapq.heappop(heap)
        node = path[-1]
        if node in best:
            continue
        best[node] = d
        if node == target:
            return d, list(path)
        for v, w in sorted(adj.get(node, ()), key=lambda t: (str(t[0]), t[1])):
            if v not in best:
                heapq.heappush(heap, (d + w, path + (v,)))
    return math.inf, []


# ---------------------------------------------------------------------------
# 2. Bayes
# ---------------------------------------------------------------------------
def _check_prob(name: str, p: Any) -> None:
    if isinstance(p, bool) or not isinstance(p, (int, float, Fraction)):
        raise ValueError(f"{name} must be a real number")
    if not math.isfinite(float(p)) or not (0 <= p <= 1):
        raise ValueError(f"{name} must be a probability in [0, 1]; got {p!r}")


def probability_bayes(prior: Any, likelihood_given_h: Any, likelihood_given_not_h: Any) -> Any:
    """``P(H|E) = P(E|H)P(H) / (P(E|H)P(H) + P(E|¬H)(1-P(H)))`` (exact for ``Fraction`` inputs)."""
    for n, p in (("prior", prior), ("likelihood_given_h", likelihood_given_h), ("likelihood_given_not_h", likelihood_given_not_h)):
        _check_prob(n, p)
    num = likelihood_given_h * prior
    den = num + likelihood_given_not_h * (1 - prior)
    if den == 0:
        raise ValueError("evidence has zero probability under the model")
    return num / den


def probability_bayes_multi(priors: Sequence[Any], likelihoods: Sequence[Any]) -> list[Any]:
    """Exact posterior over mutually exclusive hypotheses; priors must sum to 1."""
    if len(priors) != len(likelihoods) or len(priors) == 0:
        raise ValueError("priors and likelihoods must be non-empty and equal length")
    for i, (p, l) in enumerate(zip(priors, likelihoods)):
        _check_prob(f"priors[{i}]", p)
        _check_prob(f"likelihoods[{i}]", l)
    total = sum(priors)
    if abs(float(total) - 1.0) > 1e-9:
        raise ValueError(f"priors must sum to 1; got {float(total)}")
    joint = [p * l for p, l in zip(priors, likelihoods)]
    z = sum(joint)
    if z == 0:
        raise ValueError("evidence has zero probability under every hypothesis")
    return [j / z for j in joint]


# ---------------------------------------------------------------------------
# 3. temporal intervals (half-open [start, end))
# ---------------------------------------------------------------------------
Interval = tuple[float, float]


def _normalize(name: str, ivs: Sequence[Interval]) -> list[Interval]:
    clean: list[Interval] = []
    for iv in ivs:
        if len(iv) != 2:
            raise ValueError(f"{name}: intervals must be (start, end)")
        s, e = iv
        if not (math.isfinite(float(s)) and math.isfinite(float(e))) or s >= e:
            raise ValueError(f"{name}: invalid interval {iv!r} (need finite start < end)")
        clean.append((s, e))
    clean.sort()
    merged: list[Interval] = []
    for s, e in clean:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def temporal_interval(
    intervals_a: Sequence[Interval],
    intervals_b: Sequence[Interval],
    mode: str = "intersection",
    duration: float | None = None,
) -> Any:
    """Exact interval algebra.

    ``intersection`` / ``union`` -> merged interval list; ``overlap_duration`` -> total measure of the
    intersection; ``earliest_slot`` -> earliest start of a window of length ``duration`` inside the
    intersection (``None`` if none exists).
    """
    a, b = _normalize("intervals_a", intervals_a), _normalize("intervals_b", intervals_b)
    inter: list[Interval] = []
    i = j = 0
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if s < e:
            inter.append((s, e))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    if mode == "intersection":
        return inter
    if mode == "union":
        return _normalize("union", a + b)
    if mode == "overlap_duration":
        return sum(e - s for s, e in inter)
    if mode == "earliest_slot":
        if duration is None or not math.isfinite(float(duration)) or duration <= 0:
            raise ValueError("earliest_slot requires a positive finite duration")
        for s, e in inter:
            if e - s >= duration:
                return s
        return None
    raise ValueError(f"unknown temporal mode {mode!r}")


# ---------------------------------------------------------------------------
# 4. constraint scheduling
# ---------------------------------------------------------------------------
@dataclass
class ScheduleResult:
    start: dict[str, float]
    finish: dict[str, float]
    order: tuple[str, ...]
    makespan: float
    critical_path: tuple[str, ...]
    deadlines_met: bool
    violations: tuple[str, ...]


def constraint_schedule(tasks: Mapping[str, Mapping[str, Any]]) -> ScheduleResult:
    """Earliest-start schedule of a precedence DAG (unlimited parallelism).

    ``tasks[name] = {"duration": d, "deps": [...], "deadline": optional}``.
    """
    if not tasks:
        raise ValueError("tasks must be non-empty")
    deps: dict[str, list[str]] = {}
    dur: dict[str, float] = {}
    for name, spec in tasks.items():
        d = spec["duration"]
        if isinstance(d, bool) or not math.isfinite(float(d)) or d < 0:
            raise ValueError(f"task {name!r}: duration must be finite and >= 0")
        dur[name] = d
        deps[name] = list(spec.get("deps", ()))
        for p in deps[name]:
            if p not in tasks:
                raise ValueError(f"task {name!r} depends on unknown task {p!r}")
    indeg = {n: len(set(deps[n])) for n in tasks}
    children: dict[str, list[str]] = {n: [] for n in tasks}
    for n, ps in deps.items():
        for p in set(ps):
            children[p].append(n)
    ready = sorted(n for n, k in indeg.items() if k == 0)
    order: list[str] = []
    while ready:
        n = ready.pop(0)
        order.append(n)
        for c in sorted(children[n]):
            indeg[c] -= 1
            if indeg[c] == 0:
                ready.append(c)
        ready.sort()
    if len(order) != len(tasks):
        raise ValueError("precedence graph contains a cycle")
    start: dict[str, float] = {}
    finish: dict[str, float] = {}
    pred: dict[str, str | None] = {}
    for n in order:
        if deps[n]:
            p = max(sorted(set(deps[n])), key=lambda q: (finish[q], q))
            start[n], pred[n] = finish[p], p
        else:
            start[n], pred[n] = 0, None
        finish[n] = start[n] + dur[n]
    end = max(sorted(finish), key=lambda q: (finish[q], q))
    path: list[str] = []
    cur: str | None = end
    while cur is not None:
        path.append(cur)
        cur = pred[cur]
    viol = tuple(
        sorted(n for n, s in tasks.items() if s.get("deadline") is not None and finish[n] > s["deadline"])
    )
    return ScheduleResult(
        start=start,
        finish=finish,
        order=tuple(order),
        makespan=finish[end],
        critical_path=tuple(reversed(path)),
        deadlines_met=not viol,
        violations=viol,
    )


# ---------------------------------------------------------------------------
# 5. structural causal model
# ---------------------------------------------------------------------------
def causal_intervention(
    scm: Mapping[str, Mapping[str, Any]], interventions: Mapping[str, float], target: str
) -> float:
    """Evaluate ``target`` under ``do(interventions)`` on a deterministic SCM.

    ``scm[var] = {"parents": [...], "coef": {parent: c}, "bias": b}`` (linear) or
    ``{"parents": [...], "fn": callable(values_dict)}``.  Intervened variables are cut from their
    parents (graph surgery) and pinned to the given constant.
    """
    if target not in scm:
        raise ValueError(f"unknown target {target!r}")
    for k in interventions:
        if k not in scm:
            raise ValueError(f"unknown intervention variable {k!r}")
    values: dict[str, float] = {}
    state: dict[str, int] = {}

    def ev(v: str) -> float:
        if v in values:
            return values[v]
        if state.get(v) == 1:
            raise ValueError("structural causal model contains a cycle")
        state[v] = 1
        if v in interventions:
            out = interventions[v]
        else:
            eq = scm[v]
            parents = list(eq.get("parents", ()))
            pv = {p: ev(p) for p in parents if p in scm}
            for p in parents:
                if p not in scm:
                    raise ValueError(f"variable {v!r} has unknown parent {p!r}")
            if "fn" in eq:
                out = eq["fn"](pv)
            else:
                out = eq.get("bias", 0) + sum(eq.get("coef", {}).get(p, 0) * pv[p] for p in parents)
        if isinstance(out, bool) or not math.isfinite(float(out)):
            raise ValueError(f"variable {v!r} evaluated to a non-finite/non-numeric value")
        values[v] = out
        state[v] = 2
        return out

    return ev(target)


# ---------------------------------------------------------------------------
# 6. modular arithmetic
# ---------------------------------------------------------------------------
def _int(name: str, x: Any) -> int:
    if isinstance(x, bool) or not isinstance(x, int):
        raise ValueError(f"{name} must be an int")
    return x


def modular_arithmetic(op: str, *args: Any) -> int:
    """``("pow", a, e, m)`` -> ``a**e mod m``; ``("inv", a, m)`` -> inverse; ``("crt", rems, mods)``."""
    if op == "pow":
        if len(args) != 3:
            raise ValueError("pow needs (a, e, m)")
        a, e, m = (_int(n, v) for n, v in zip("aem", args))
        if m < 1 or e < 0:
            raise ValueError("pow needs m >= 1 and e >= 0")
        return pow(a, e, m)
    if op == "inv":
        if len(args) != 2:
            raise ValueError("inv needs (a, m)")
        a, m = _int("a", args[0]), _int("m", args[1])
        if m < 2:
            raise ValueError("inv needs m >= 2")
        try:
            return pow(a, -1, m)
        except ValueError as exc:
            raise ValueError(f"{a} has no inverse modulo {m}") from exc
    if op == "crt":
        if len(args) != 2:
            raise ValueError("crt needs (remainders, moduli)")
        rems, mods = [_int("r", r) for r in args[0]], [_int("m", m) for m in args[1]]
        if len(rems) != len(mods) or not rems:
            raise ValueError("crt needs equal-length non-empty remainders/moduli")
        if any(m < 2 for m in mods):
            raise ValueError("crt moduli must be >= 2")
        for i in range(len(mods)):
            for j in range(i + 1, len(mods)):
                if math.gcd(mods[i], mods[j]) != 1:
                    raise ValueError("crt moduli must be pairwise coprime")
        x, mod = 0, 1
        for r, m in zip(rems, mods):
            k = ((r - x) * pow(mod, -1, m)) % m
            x, mod = x + mod * k, mod * m
        return x % mod
    raise ValueError(f"unknown modular op {op!r}")


# ---------------------------------------------------------------------------
# CompGen-12
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CompGenTask:
    task_id: str
    name: str
    required_primitives: tuple[str, ...]
    description: str
    inputs: dict[str, Any]
    expected_answer: Any
    answer_tolerance: float = 0.0


_G = [
    ("A", "B", 4), ("A", "C", 2), ("C", "B", 1), ("B", "D", 5), ("C", "D", 8),
    ("C", "E", 10), ("D", "E", 2), ("D", "F", 6), ("E", "F", 3),
]
_SCM_LIN = {
    "Z": {"parents": [], "bias": 4},
    "X": {"parents": ["Z"], "coef": {"Z": 0.5}, "bias": 1.0},
    "Y": {"parents": ["X", "Z"], "coef": {"X": 3.0, "Z": 2.0}, "bias": -1.0},
}
_SCM_INT = {
    "A": {"parents": [], "bias": 5},
    "B": {"parents": ["A"], "coef": {"A": 2}, "bias": 1},
    "C": {"parents": ["B"], "fn": lambda v: v["B"] * v["B"] + 1},
}
_CHAIN_TASKS = {  # used by T3 (nodes) -- durations per graph node
    "A": 1, "B": 3, "C": 2, "D": 4, "E": 2, "F": 1,
}


# Each task's ``expected_answer`` is filled in below by an INDEPENDENT closed-form derivation
# (pure python, no primitive calls) so that the composed solver is cross-checked rather than self-referential.
def _build_tasks() -> tuple[CompGenTask, ...]:
    G, P = "graph_shortest_path", "probability_bayes"
    T, S = "temporal_interval", "constraint_schedule"
    C, M = "causal_intervention", "modular_arithmetic"
    defs: list[CompGenTask] = []

    # T01 graph -> modular: 3^(dist A->F) mod 1009.   dist = 2+1+5+2+3 = 13
    defs.append(CompGenTask(
        "CG12-01", "path-length-power", (G, M),
        "Shortest-path distance A->F becomes the exponent of a modular power.",
        {"graph": {"edges": _G, "source": "A", "target": "F"}, "modular": {"base": 3, "mod": 1009}},
        pow(3, 13, 1009)))
    # T02 graph -> bayes: n = hops on the shortest path (A,C,B,D,E,F -> 5 hops) positive tests.
    p = Fraction(1, 10)
    for _ in range(5):
        p = Fraction(9, 10) * p / (Fraction(9, 10) * p + Fraction(1, 5) * (1 - p))
    defs.append(CompGenTask(
        "CG12-02", "hops-as-evidence", (G, P),
        "Hop count of the shortest path A->F is the number of independent positive tests applied sequentially.",
        {"graph": {"edges": _G, "source": "A", "target": "F"},
         "bayes": {"prior": 0.1, "likelihood_given_h": 0.9, "likelihood_given_not_h": 0.2}},
        float(p), 1e-9))
    # T03 graph -> schedule: chain of path nodes; durations A1 C2 B3 D4 E2 F1 = 13, deadline 12 on F
    defs.append(CompGenTask(
        "CG12-03", "path-as-pipeline", (G, S),
        "Nodes on the shortest path A->F form a sequential pipeline with per-node durations; check the deadline.",
        {"graph": {"edges": _G, "source": "A", "target": "F"},
         "schedule": {"node_durations": _CHAIN_TASKS, "deadline_task": "F", "deadline": 12}},
        (13, False)))
    # T04 temporal -> schedule: slot start (len 3) in availabilities, then 2-stage work: 4 + 5 after release
    defs.append(CompGenTask(
        "CG12-04", "release-time-schedule", (T, S),
        "Earliest common slot start becomes the release time of a precedence-constrained job.",
        {"temporal": {"a": [(0, 4), (6, 12)], "b": [(2, 3), (7, 11)], "duration": 3},
         "schedule": {"tasks": {"x": {"duration": 4, "deps": []}, "y": {"duration": 5, "deps": ["x"]},
                                "z": {"duration": 2, "deps": ["x"]}}}},
        7 + 9))
    # T05 temporal -> modular: overlap total = (3-2)+(11-7)=5 -> inverse of 5 mod 97 = 39
    defs.append(CompGenTask(
        "CG12-05", "overlap-inverse", (T, M),
        "Total overlapping availability is inverted modulo a prime.",
        {"temporal": {"a": [(0, 4), (6, 12)], "b": [(2, 3), (7, 11)]}, "modular": {"mod": 97}},
        39))
    # T06 bayes -> causal: posterior of H2 then do(X = 10*posterior)
    pri = [Fraction(1, 2), Fraction(3, 10), Fraction(1, 5)]
    lik = [Fraction(1, 5), Fraction(4, 5), Fraction(1, 2)]
    z = sum(a * b for a, b in zip(pri, lik))
    post = pri[1] * lik[1] / z
    defs.append(CompGenTask(
        "CG12-06", "posterior-intervention", (P, C),
        "The posterior of hypothesis 1 (x10) is the value forced onto X in a structural causal model.",
        {"bayes": {"priors": pri, "likelihoods": lik, "index": 1},
         "causal": {"scm": _SCM_LIN, "var": "X", "scale": 10, "target": "Y"}},
        float(3.0 * (10 * post) + 2.0 * 4 - 1.0), 1e-9))
    # T07 causal -> modular: do(A=7): B=15, C=226 ; inverse of 226 mod 1009
    c_val = (2 * 7 + 1) ** 2 + 1
    defs.append(CompGenTask(
        "CG12-07", "intervention-inverse", (C, M),
        "do(A=7) output C is inverted modulo a prime.",
        {"causal": {"scm": _SCM_INT, "var": "A", "value": 7, "target": "C"}, "modular": {"mod": 1009}},
        pow(c_val, -1, 1009)))
    # T08 causal -> graph: do(Z=3) gives W = 3*3+1 = 10 as the weight of B->D, so A,C,B,D costs 13
    # while A,C,D costs 10 -> shortest A->F is A,C,D,F with length 16.
    defs.append(CompGenTask(
        "CG12-08", "intervention-reroutes-path", (C, G),
        "do(Z=3) fixes the weight of edge B->D, which reroutes the shortest path A->F.",
        {"causal": {"scm": {"Z": {"parents": [], "bias": 1}, "W": {"parents": ["Z"], "coef": {"Z": 3}, "bias": 1}},
                    "var": "Z", "value": 3, "target": "W"},
         "graph": {"base_edges": [("A", "B", 4), ("A", "C", 2), ("C", "B", 1), ("C", "D", 8), ("D", "F", 6)],
                   "weighted_edge": ("B", "D"), "source": "A", "target": "F"}},
        (16, ("A", "C", "D", "F"))))
    # T09 schedule -> modular: finish times of a, b, c -> CRT with moduli 5,7,9
    # a:3 ; b: after a, 4 -> 7 ; c: after a,b 6 -> 13 ; remainders 3,7,13 -> (3 mod 5, 7 mod 7 = 0, 13 mod 9 = 4)
    def _crt(rs: list[int], ms: list[int]) -> int:
        n = 1
        for m in ms:
            n *= m
        return next(x for x in range(n) if all(x % m == r % m for r, m in zip(rs, ms)))
    defs.append(CompGenTask(
        "CG12-09", "finish-times-crt", (S, M),
        "Finish times of three scheduled jobs are the remainders of a CRT system.",
        {"schedule": {"tasks": {"a": {"duration": 3, "deps": []}, "b": {"duration": 4, "deps": ["a"]},
                                "c": {"duration": 6, "deps": ["a", "b"]}}, "report": ["a", "b", "c"]},
         "modular": {"moduli": [5, 7, 9]}},
        _crt([3, 7, 13], [5, 7, 9])))
    # T10 graph -> temporal -> schedule: d(S->T)=4; common slot of length 4 starts at 5 (intersection
    # (1,2),(5,20)); meeting 5..9, review 9..12 (<=15), ship 12..14 (<=16) -> makespan 14, deadlines met.
    g2 = [("S", "M", 1), ("M", "T", 3), ("S", "T", 9)]
    defs.append(CompGenTask(
        "CG12-10", "route-meeting-deadline", (G, T, S),
        "Route length S->T is the meeting length; its earliest common slot releases a follow-up job checked against deadlines.",
        {"graph": {"edges": g2, "source": "S", "target": "T"},
         "temporal": {"a": [(0, 3), (5, 20)], "b": [(1, 2), (4, 30)]},
         "schedule": {"followups": {"review": {"duration": 3, "deps": ["meeting"], "deadline": 15},
                                    "ship": {"duration": 2, "deps": ["review"], "deadline": 16}}}},
        (14, True)))
    # T11 temporal -> bayes -> causal: overlap T=5 -> n=5 updates -> posterior -> do(X=10p)
    q = Fraction(1, 5)
    for _ in range(5):
        q = Fraction(3, 5) * q / (Fraction(3, 5) * q + Fraction(1, 4) * (1 - q))
    defs.append(CompGenTask(
        "CG12-11", "overlap-evidence-intervention", (T, P, C),
        "Overlap hours are the number of sequential positive observations; the posterior (x10) is forced onto X in an SCM.",
        {"temporal": {"a": [(0, 4), (6, 12)], "b": [(2, 3), (7, 11)]},
         "bayes": {"prior": 0.2, "likelihood_given_h": 0.6, "likelihood_given_not_h": 0.25},
         "causal": {"scm": _SCM_LIN, "var": "X", "scale": 10, "target": "Y"}},
        float(3.0 * (10 * q) + 2.0 * 4 - 1.0), 1e-9))
    # T12 causal -> schedule -> modular: do(A=7) C=226?? use duration = B at A=2 -> B=5 ; schedule build(5)->test(3)->ship(2)
    defs.append(CompGenTask(
        "CG12-12", "intervention-schedule-power", (C, S, M),
        "do(A=2) yields B, the duration of 'build' in a 3-stage pipeline; the makespan is the exponent of a modular power.",
        {"causal": {"scm": _SCM_INT, "var": "A", "value": 2, "target": "B"},
         "schedule": {"template": {"build": {"deps": []}, "test": {"duration": 3, "deps": ["build"]},
                                   "ship": {"duration": 2, "deps": ["test"]}}},
         "modular": {"base": 7, "mod": 1000003}},
        pow(7, 5 + 3 + 2, 1000003)))
    return tuple(defs)


COMPGEN_12_TASKS: tuple[CompGenTask, ...] = _build_tasks()


# ---- stage runners (shared by composed solver and single-skill baselines) --------------------
def _stage_graph(sec: Mapping[str, Any], extra_weight: float | None = None) -> tuple[float, list[Any]]:
    if "edges" in sec:
        return graph_shortest_path(sec["edges"], sec["source"], sec["target"])
    u, v = sec["weighted_edge"]
    w = 0 if extra_weight is None else extra_weight
    return graph_shortest_path(list(sec["base_edges"]) + [(u, v, w)], sec["source"], sec["target"])


def _stage_bayes_sequential(sec: Mapping[str, Any], n: int) -> float:
    p = sec["prior"]
    for _ in range(int(n)):
        p = probability_bayes(p, sec["likelihood_given_h"], sec["likelihood_given_not_h"])
    return p


def _stage_causal(sec: Mapping[str, Any], value: float | None) -> float:
    v = sec.get("value", 0) if value is None else value
    return causal_intervention(sec["scm"], {sec["var"]: v}, sec["target"])


def _run_schedule(tasks: Mapping[str, Mapping[str, Any]]) -> ScheduleResult:
    return constraint_schedule(tasks)


def _with_release(tasks: Mapping[str, Mapping[str, Any]], release: float) -> dict[str, dict[str, Any]]:
    out = {k: dict(v) for k, v in tasks.items()}
    roots = [k for k, v in out.items() if not v.get("deps")]
    out["__release__"] = {"duration": release, "deps": []}
    for r in roots:
        out[r]["deps"] = ["__release__"]
    return out


def _solve(task: CompGenTask) -> Any:
    i, tid = task.inputs, task.task_id
    if tid == "CG12-01":
        d, _ = _stage_graph(i["graph"])
        return modular_arithmetic("pow", i["modular"]["base"], int(d), i["modular"]["mod"])
    if tid == "CG12-02":
        _, path = _stage_graph(i["graph"])
        return _stage_bayes_sequential(i["bayes"], len(path) - 1)
    if tid == "CG12-03":
        _, path = _stage_graph(i["graph"])
        s = i["schedule"]
        tasks: dict[str, dict[str, Any]] = {}
        for k, node in enumerate(path):
            tasks[node] = {"duration": s["node_durations"][node], "deps": [path[k - 1]] if k else []}
        tasks[s["deadline_task"]]["deadline"] = s["deadline"]
        r = _run_schedule(tasks)
        return (r.makespan, r.deadlines_met)
    if tid == "CG12-04":
        t = i["temporal"]
        s0 = temporal_interval(t["a"], t["b"], "earliest_slot", t["duration"])
        if s0 is None:
            raise ValueError("no common slot")
        return _run_schedule(_with_release(i["schedule"]["tasks"], s0)).makespan
    if tid == "CG12-05":
        t = i["temporal"]
        total = temporal_interval(t["a"], t["b"], "overlap_duration")
        return modular_arithmetic("inv", int(total), i["modular"]["mod"])
    if tid == "CG12-06":
        b = i["bayes"]
        post = probability_bayes_multi(b["priors"], b["likelihoods"])[b["index"]]
        c = i["causal"]
        return float(_stage_causal(c, float(post) * c["scale"]))
    if tid == "CG12-07":
        y = _stage_causal(i["causal"], None)
        return modular_arithmetic("inv", int(y), i["modular"]["mod"])
    if tid == "CG12-08":
        w = _stage_causal(i["causal"], None)
        d, path = _stage_graph(i["graph"], extra_weight=w)
        return (d, tuple(path))
    if tid == "CG12-09":
        sc = i["schedule"]
        r = _run_schedule(sc["tasks"])
        rem = [int(r.finish[n]) for n in sc["report"]]
        return modular_arithmetic("crt", rem, i["modular"]["moduli"])
    if tid == "CG12-10":
        d, _ = _stage_graph(i["graph"])
        t = i["temporal"]
        s0 = temporal_interval(t["a"], t["b"], "earliest_slot", d)
        if s0 is None:
            raise ValueError("no common slot")
        tasks = {"meeting": {"duration": d, "deps": []}}
        tasks.update({k: dict(v) for k, v in i["schedule"]["followups"].items()})
        r = _run_schedule(_with_release(tasks, s0))
        return (r.makespan, r.deadlines_met)
    if tid == "CG12-11":
        t = i["temporal"]
        n = int(temporal_interval(t["a"], t["b"], "overlap_duration"))
        p = _stage_bayes_sequential(i["bayes"], n)
        c = i["causal"]
        return float(_stage_causal(c, float(p) * c["scale"]))
    if tid == "CG12-12":
        dur = _stage_causal(i["causal"], None)
        tasks = {k: dict(v) for k, v in i["schedule"]["template"].items()}
        tasks["build"]["duration"] = dur
        r = _run_schedule(tasks)
        return modular_arithmetic("pow", i["modular"]["base"], int(r.makespan), i["modular"]["mod"])
    raise ValueError(f"unknown CompGen-12 task {tid!r}")


def solve_compgen12_composed(task: CompGenTask) -> Any:
    """Run the real multi-stage pipeline; the answer is computed from ``task.inputs`` only."""
    return _solve(task)


def _close(pred: Any, exp: Any, tol: float) -> bool:
    if isinstance(exp, bool) or isinstance(pred, bool):
        return isinstance(exp, bool) and isinstance(pred, bool) and exp == pred
    if isinstance(exp, (tuple, list)):
        return (
            isinstance(pred, (tuple, list))
            and len(pred) == len(exp)
            and all(_close(p, e, tol) for p, e in zip(pred, exp))
        )
    if isinstance(exp, (int, float, Fraction)):
        if not isinstance(pred, (int, float, Fraction)):
            return False
        try:
            pf, ef = float(pred), float(exp)
        except (OverflowError, ValueError):
            return False
        if not (math.isfinite(pf) and math.isfinite(ef)):
            return False
        if isinstance(exp, int) and tol == 0.0:
            return pred == exp
        return abs(pf - ef) <= tol
    return pred == exp


def verify_compgen12_answer(task: CompGenTask, predicted: Any) -> bool:
    """Deterministic exact (or ``answer_tolerance``) check against the task's expected answer."""
    if predicted is None:
        return False
    return _close(predicted, task.expected_answer, task.answer_tolerance)


# ---- baselines ---------------------------------------------------------------------------------
_PRIM_SECTION = {
    "graph_shortest_path": "graph",
    "probability_bayes": "bayes",
    "temporal_interval": "temporal",
    "constraint_schedule": "schedule",
    "causal_intervention": "causal",
    "modular_arithmetic": "modular",
}


def run_single_skill_baseline(primitive_name: str, task: CompGenTask) -> Any:
    """Solve ``task`` with ONLY ``primitive_name``.

    The primitive is applied to its own section of the inputs; whatever quantity would have been
    delivered by an upstream primitive is replaced by a naive default (1 observation, exponent 1,
    no release time, zero intervention, ...).  Returns ``None`` if the task never uses that primitive.
    """
    if primitive_name == "trivial_baseline":
        return 0
    if primitive_name not in _PRIM_SECTION:
        raise ValueError(f"unknown primitive {primitive_name!r}")
    sec = task.inputs.get(_PRIM_SECTION[primitive_name])
    if sec is None:
        return None
    try:
        if primitive_name == "graph_shortest_path":
            d, _ = _stage_graph(sec)
            return d
        if primitive_name == "probability_bayes":
            if "priors" in sec:
                return float(probability_bayes_multi(sec["priors"], sec["likelihoods"])[sec["index"]])
            return float(_stage_bayes_sequential(sec, 1))
        if primitive_name == "temporal_interval":
            return temporal_interval(sec["a"], sec["b"], "earliest_slot", sec.get("duration", 1))
        if primitive_name == "constraint_schedule":
            tasks = sec.get("tasks") or sec.get("template") or sec.get("followups")
            if tasks is None:
                tasks = {n: {"duration": d, "deps": []} for n, d in sec["node_durations"].items()}
            tasks = {k: {"duration": v.get("duration", 1), **{x: y for x, y in v.items() if x != "duration"}}
                     for k, v in tasks.items()}
            for v in tasks.values():
                v["deps"] = [d for d in v.get("deps", []) if d in tasks]
            return constraint_schedule(tasks).makespan
        if primitive_name == "causal_intervention":
            return float(_stage_causal(sec, None))
        if primitive_name == "modular_arithmetic":
            if "moduli" in sec:
                return modular_arithmetic("crt", [0] * len(sec["moduli"]), sec["moduli"])
            if "base" in sec:
                return modular_arithmetic("pow", sec["base"], 1, sec["mod"])
            return modular_arithmetic("inv", 1, sec["mod"])
    except (ValueError, KeyError, TypeError):
        return None
    return None


@dataclass
class CompGenBenchmarkReport:
    n_tasks: int
    composed_passed: int
    baseline_passed: dict[str, int]
    per_task: dict[str, dict[str, bool]]
    composed_all_pass: bool
    baselines_all_fail: bool
    valid: bool
    timestamp_et: str = field(default_factory=now_et_iso)
    subsystem_id: str = SUBSYSTEM_ID
    subsystem_number: int = SUBSYSTEM_NUMBER

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_compgen12(tasks: Sequence[CompGenTask] | None = None) -> CompGenBenchmarkReport:
    ts = tuple(COMPGEN_12_TASKS if tasks is None else tasks)
    if not ts:
        raise ValueError("tasks must be non-empty")
    names = list(PRIMITIVES) + ["trivial_baseline"]
    per_task: dict[str, dict[str, bool]] = {}
    composed = 0
    base = {n: 0 for n in names}
    for t in ts:
        row: dict[str, bool] = {}
        try:
            ok = verify_compgen12_answer(t, solve_compgen12_composed(t))
        except (ValueError, KeyError, TypeError):
            ok = False
        row["composed"] = ok
        composed += ok
        for n in names:
            b = verify_compgen12_answer(t, run_single_skill_baseline(n, t))
            row[n] = b
            base[n] += b
        per_task[t.task_id] = row
    all_pass = composed == len(ts)
    all_fail = all(v == 0 for v in base.values())
    return CompGenBenchmarkReport(
        n_tasks=len(ts),
        composed_passed=composed,
        baseline_passed=base,
        per_task=per_task,
        composed_all_pass=all_pass,
        baselines_all_fail=all_fail,
        valid=bool(len(ts) == 12 and all_pass and all_fail),
    )
