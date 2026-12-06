#!/usr/bin/env python3
"""Sealed CERE-Gold-100-Holdout-B (Split-C, #1106) & Pareto Frontier Calculator (#1108).

1. **CERE-Gold-100-Holdout-B (Split-C):**
   100 completely fresh, unseen real-code tasks (20 per track across all 5 CERE tracks,
   real runnable `python3` / `rustc` subprocess harnesses, verified reference solutions,
   and realistic buggy mutants) with a SHA-256 sealed manifest and programmatic zero-overlap
   canary assertion proving **0% overlap** with `CERE-Gold-100` (Split-B).

2. **Pareto Frontier & `DeltaPass / GPU-hr` Calculator (`#1108`):**
   Computes the exact multi-objective Pareto-optimal frontier over
   `(pass_rate ↑, latency_s ↓, cost_usd ↓, delta_pass_per_gpu_hr ↑)` across Arms `0..7`
   and exports JSON + Markdown table ready for the `:18510` telemetry dashboard.

All timestamps strictly use Eastern Time (`America/New_York`, ET) — ZERO `UTC` strings!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from tools.cere_intelligence.cere_gold_100 import (
    ET_TZ,
    GOLD_100_TRACKS,
    MAX_SUBPROCESS_TIMEOUT_SEC,
    GoldGradeResult,
    GoldLeakageError,
    GoldTask,
    _normalize_prompt,
    assert_no_gold_leakage,
    build_cere_gold_100,
    compute_gold_100_seal_digest,
    find_rustc_binary,
    format_et,
    grade_gold_task,
)

SCHEMA_HOLDOUT_B_MANIFEST = "cere.intelligence.cere_gold_100_holdout_b_manifest/v1"
SCHEMA_HOLDOUT_B_INTEGRITY = "cere.intelligence.cere_gold_100_holdout_b_integrity/v1"
SCHEMA_HOLDOUT_B_CANARY = "cere.intelligence.cere_gold_100_holdout_b_canary/v1"
SCHEMA_PARETO_FRONTIER = "cere.intelligence.pareto_frontier/v1"
DEFAULT_GPU_HOURLY_COST_USD = 1.25
DASHBOARD_PORT = 18510


class HoldoutBOverlapError(GoldLeakageError):
    """Raised when any Split-C Holdout-B task overlaps with Split-B CERE-Gold-100."""


def _py_task(
    tid: str,
    track: str,
    title: str,
    prompt: str,
    harness: str,
    ref: str,
    mutant: str,
    difficulty: float = 0.55,
) -> GoldTask:
    return GoldTask(
        task_id=tid,
        track=track,
        language="python",
        verifier_kind="python_subprocess",
        title=title,
        prompt=prompt.strip(),
        test_harness=harness.strip(),
        reference_solution=ref.strip(),
        buggy_mutant=mutant.strip(),
        difficulty=difficulty,
    )


def _rs_task(
    tid: str,
    title: str,
    prompt: str,
    harness: str,
    ref: str,
    mutant: str,
    difficulty: float = 0.60,
) -> GoldTask:
    return GoldTask(
        task_id=tid,
        track="rust_ownership_and_overflow_safety",
        language="rust",
        verifier_kind="rustc_subprocess",
        title=title,
        prompt=prompt.strip(),
        test_harness=harness.strip(),
        reference_solution=ref.strip(),
        buggy_mutant=mutant.strip(),
        difficulty=difficulty,
    )


# ===========================================================================
# Track 1: Python Algorithms & Edge Guards (20 fresh Split-C tasks)
# ===========================================================================


def _holdout_b_track1_python() -> list[GoldTask]:
    tr = "python_algorithms_and_edge_guards"
    return [
        _py_task(
            "holdout_b_py_01",
            tr,
            "Strict LIS length via patience tails",
            "Write `strict_lis_len(nums: list[int]) -> int` returning the length of the longest strictly increasing subsequence. Return 0 for empty input and never mutate `nums`.",
            """
orig = [10, 9, 2, 5, 3, 7, 101, 18]
assert strict_lis_len(orig) == 4
assert orig == [10, 9, 2, 5, 3, 7, 101, 18]
assert strict_lis_len([]) == 0
assert strict_lis_len([7, 7, 7, 7]) == 1
assert strict_lis_len([-5, -2, -2, 0, 3]) == 4
""",
            """
import bisect
def strict_lis_len(nums: list[int]) -> int:
    tails: list[int] = []
    for x in nums:
        i = bisect.bisect_left(tails, x)
        if i == len(tails):
            tails.append(x)
        else:
            tails[i] = x
    return len(tails)
""",
            """
import bisect
def strict_lis_len(nums: list[int]) -> int:
    tails: list[int] = []
    for x in nums:
        i = bisect.bisect_right(tails, x)  # BUG: allows duplicates (non-decreasing)
        if i == len(tails):
            tails.append(x)
        else:
            tails[i] = x
    return len(tails)
""",
            0.50,
        ),
        _py_task(
            "holdout_b_py_02",
            tr,
            "Canonical Tarjan strongly connected components",
            "Write `canonical_sccs(nodes: list[str], edges: list[tuple[str, str]]) -> list[list[str]]` returning all strongly connected components, each sorted lexicographically, and the outer list sorted by each component's first element.",
            """
assert canonical_sccs(["a", "b", "c", "d"], [("a", "b"), ("b", "a"), ("b", "c"), ("c", "d")]) == [["a", "b"], ["c"], ["d"]]
assert canonical_sccs(["x", "y", "z"], [("x", "y"), ("y", "z"), ("z", "x")]) == [["x", "y", "z"]]
assert canonical_sccs([], []) == []
assert canonical_sccs(["solo"], []) == [["solo"]]
""",
            """
def canonical_sccs(nodes: list[str], edges: list[tuple[str, str]]) -> list[list[str]]:
    adj: dict[str, list[str]] = {n: [] for n in nodes}
    for u, v in edges:
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, [])
    idx_counter = 0
    indices: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    sccs: list[list[str]] = []

    def strong(v: str) -> None:
        nonlocal idx_counter
        indices[v] = low[v] = idx_counter
        idx_counter += 1
        stack.append(v)
        on_stack.add(v)
        for w in adj[v]:
            if w not in indices:
                strong(w)
                low[v] = min(low[v], low[w])
            elif w in on_stack:
                low[v] = min(low[v], indices[w])
        if low[v] == indices[v]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            sccs.append(sorted(comp))

    for n in sorted(adj.keys()):
        if n not in indices:
            strong(n)
    sccs.sort(key=lambda c: c[0])
    return sccs
""",
            """
def canonical_sccs(nodes: list[str], edges: list[tuple[str, str]]) -> list[list[str]]:
    # BUG: treats directed edges as undirected components
    adj: dict[str, set[str]] = {n: set() for n in nodes}
    for u, v in edges:
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)
    seen: set[str] = set()
    out: list[list[str]] = []
    for n in sorted(adj):
        if n in seen:
            continue
        q = [n]
        seen.add(n)
        comp = []
        while q:
            cur = q.pop()
            comp.append(cur)
            for nb in adj[cur]:
                if nb not in seen:
                    seen.add(nb)
                    q.append(nb)
        out.append(sorted(comp))
    return sorted(out, key=lambda c: c[0])
""",
            0.65,
        ),
        _py_task(
            "holdout_b_py_03",
            tr,
            "KMP overlapping substring positions",
            "Write `kmp_find_all(haystack: str, needle: str) -> list[int]` returning all starting indices (including overlaps) where `needle` occurs in `haystack`. Raise `ValueError` if `needle` is empty.",
            """
assert kmp_find_all("ababa", "aba") == [0, 2]
assert kmp_find_all("aaaaa", "aa") == [0, 1, 2, 3]
assert kmp_find_all("hello", "xyz") == []
try:
    kmp_find_all("abc", "")
    assert False
except ValueError:
    pass
""",
            """
def kmp_find_all(haystack: str, needle: str) -> list[int]:
    if not needle:
        raise ValueError("empty needle")
    m = len(needle)
    lps = [0] * m
    j = 0
    for i in range(1, m):
        while j > 0 and needle[i] != needle[j]:
            j = lps[j - 1]
        if needle[i] == needle[j]:
            j += 1
            lps[i] = j
    out: list[int] = []
    j = 0
    for i, ch in enumerate(haystack):
        while j > 0 and ch != needle[j]:
            j = lps[j - 1]
        if ch == needle[j]:
            j += 1
            if j == m:
                out.append(i - m + 1)
                j = lps[j - 1]
    return out
""",
            """
def kmp_find_all(haystack: str, needle: str) -> list[int]:
    if not needle:
        raise ValueError("empty needle")
    out = []
    pos = 0
    while True:
        idx = haystack.find(needle, pos)
        if idx == -1:
            break
        out.append(idx)
        pos = idx + len(needle)  # BUG: skips overlapping matches
    return out
""",
            0.50,
        ),
        _py_task(
            "holdout_b_py_04",
            tr,
            "Fenwick tree point update and inclusive range query",
            "Write `run_fenwick_ops(values: list[int], ops: list[tuple]) -> list[int]` supporting `('add', idx, delta)` (0-based) and `('sum', lo, hi)` (inclusive `[lo, hi]`). Raise `IndexError` on out-of-range indices or `lo > hi`.",
            """
assert run_fenwick_ops([1, 2, 3, 4], [("sum", 0, 3), ("add", 2, 5), ("sum", 1, 3)]) == [10, 14]
assert run_fenwick_ops([5], [("sum", 0, 0), ("add", 0, -5), ("sum", 0, 0)]) == [5, 0]
try:
    run_fenwick_ops([1, 2], [("sum", 1, 0)])
    assert False
except IndexError:
    pass
try:
    run_fenwick_ops([1, 2], [("add", 2, 1)])
    assert False
except IndexError:
    pass
""",
            """
def run_fenwick_ops(values: list[int], ops: list[tuple]) -> list[int]:
    n = len(values)
    bit = [0] * (n + 1)
    def add(i: int, delta: int) -> None:
        i += 1
        while i <= n:
            bit[i] += delta
            i += i & -i
    def prefix(i: int) -> int:
        s = 0
        i += 1
        while i > 0:
            s += bit[i]
            i -= i & -i
        return s
    for idx, val in enumerate(values):
        add(idx, val)
    res: list[int] = []
    for op in ops:
        kind = op[0]
        if kind == "add":
            idx, delta = int(op[1]), int(op[2])
            if not (0 <= idx < n):
                raise IndexError("index out of bounds")
            add(idx, delta)
        elif kind == "sum":
            lo, hi = int(op[1]), int(op[2])
            if not (0 <= lo <= hi < n):
                raise IndexError("range out of bounds")
            res.append(prefix(hi) - (prefix(lo - 1) if lo > 0 else 0))
        else:
            raise ValueError(f"unknown op {kind}")
    return res
""",
            """
def run_fenwick_ops(values: list[int], ops: list[tuple]) -> list[int]:
    arr = list(values)
    res = []
    for op in ops:
        if op[0] == "add":
            arr[op[1]] += op[2]
        elif op[0] == "sum":
            # BUG: omits hi element and does not validate lo <= hi
            res.append(sum(arr[op[1]:op[2]]))
    return res
""",
            0.55,
        ),
        _py_task(
            "holdout_b_py_05",
            tr,
            "Maximum non-overlapping half-open job intervals",
            "Write `max_non_overlapping_jobs(jobs: list[tuple[int, int]]) -> int` where each job is half-open `[start, end)` with `start < end`. Touching jobs `[0, 3)` and `[3, 5)` do NOT overlap. Raise `ValueError` if any job has `start >= end`.",
            """
assert max_non_overlapping_jobs([(0, 3), (3, 5), (1, 4)]) == 2
assert max_non_overlapping_jobs([(0, 10), (1, 2), (2, 3), (3, 4)]) == 3
assert max_non_overlapping_jobs([]) == 0
try:
    max_non_overlapping_jobs([(4, 4)])
    assert False
except ValueError:
    pass
""",
            """
def max_non_overlapping_jobs(jobs: list[tuple[int, int]]) -> int:
    for s, e in jobs:
        if s >= e:
            raise ValueError("invalid interval")
    ordered = sorted(jobs, key=lambda x: (x[1], x[0]))
    count = 0
    last_end = None
    for s, e in ordered:
        if last_end is None or s >= last_end:
            count += 1
            last_end = e
    return count
""",
            """
def max_non_overlapping_jobs(jobs: list[tuple[int, int]]) -> int:
    ordered = sorted(jobs, key=lambda x: x[0])  # BUG: sorts by start instead of end
    count = 0
    last_end = None
    for s, e in ordered:
        if last_end is None or s >= last_end:
            count += 1
            last_end = e
    return count
""",
            0.45,
        ),
        _py_task(
            "holdout_b_py_06",
            tr,
            "Kruskal MST weight with disconnected guard",
            "Write `mst_total_weight(n: int, edges: list[tuple[int, int, int]]) -> int | None` for undirected graph on vertices `0..n-1`. Return minimum spanning tree weight, `0` when `n <= 1`, or `None` if disconnected.",
            """
assert mst_total_weight(4, [(0, 1, 1), (1, 2, 2), (2, 3, 3), (0, 3, 10), (0, 2, 4)]) == 6
assert mst_total_weight(3, [(0, 1, 5)]) is None
assert mst_total_weight(1, []) == 0
assert mst_total_weight(3, [(0, 1, 2), (0, 1, 1), (1, 2, 3)]) == 4
""",
            """
def mst_total_weight(n: int, edges: list[tuple[int, int, int]]) -> int | None:
    if n <= 1:
        return 0
    parent = list(range(n))
    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    total = 0
    used = 0
    for u, v, w in sorted(edges, key=lambda e: e[2]):
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
            total += w
            used += 1
            if used == n - 1:
                return total
    return None
""",
            """
def mst_total_weight(n: int, edges: list[tuple[int, int, int]]) -> int | None:
    if n <= 1:
        return 0
    # BUG: returns partial forest sum instead of None when disconnected
    parent = list(range(n))
    def find(x: int) -> int:
        while parent[x] != x:
            x = parent[x]
        return x
    total = 0
    for u, v, w in sorted(edges, key=lambda e: e[2]):
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
            total += w
    return total
""",
            0.50,
        ),
        _py_task(
            "holdout_b_py_07",
            tr,
            "Longest common subsequence length",
            "Write `lcs_length(a: str, b: str) -> int` returning the length of the longest common subsequence of strings `a` and `b`.",
            """
assert lcs_length("abcde", "ace") == 3
assert lcs_length("abc", "def") == 0
assert lcs_length("", "abc") == 0
assert lcs_length("aggtab", "gxtxayb") == 4
assert lcs_length("abc", "cba") == 1
assert lcs_length("aaaa", "aa") == 2
""",
            """
def lcs_length(a: str, b: str) -> int:
    m = len(b)
    prev = [0] * (m + 1)
    for ca in a:
        curr = [0] * (m + 1)
        for j, cb in enumerate(b, 1):
            if ca == cb:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev = curr
    return prev[m]
""",
            """
def lcs_length(a: str, b: str) -> int:
    # BUG: counts common unique characters instead of ordered subsequence
    return len(set(a) & set(b))
""",
            0.45,
        ),
        _py_task(
            "holdout_b_py_08",
            tr,
            "Deterministic top-K frequent tokens with lexicographic tie-break",
            "Write `top_k_frequent_tokens(tokens: list[str], k: int) -> list[str]` returning the `k` most frequent tokens ordered by descending frequency, breaking ties lexicographically ascending. Raise `ValueError` if `k < 0`.",
            """
assert top_k_frequent_tokens(["b", "a", "b", "c", "a"], 2) == ["a", "b"]
assert top_k_frequent_tokens(["z", "a", "m"], 10) == ["a", "m", "z"]
assert top_k_frequent_tokens(["x", "y"], 0) == []
try:
    top_k_frequent_tokens(["a"], -1)
    assert False
except ValueError:
    pass
""",
            """
from collections import Counter
def top_k_frequent_tokens(tokens: list[str], k: int) -> list[str]:
    if k < 0:
        raise ValueError("k must be non-negative")
    if k == 0 or not tokens:
        return []
    counts = Counter(tokens)
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [tok for tok, _ in ordered[:k]]
""",
            """
from collections import Counter
def top_k_frequent_tokens(tokens: list[str], k: int) -> list[str]:
    # BUG: Counter.most_common breaks ties by insertion order, not lexicographically
    return [tok for tok, _ in Counter(tokens).most_common(k)]
""",
            0.40,
        ),
        _py_task(
            "holdout_b_py_09",
            tr,
            "Matrix chain multiplication minimal scalar ops",
            "Write `min_matrix_chain_cost(dims: list[int]) -> int` where matrix `i` has shape `dims[i] x dims[i+1]`. Raise `ValueError` if `len(dims) < 2` or any dimension `<= 0`.",
            """
assert min_matrix_chain_cost([10, 30, 5, 60]) == 4500
assert min_matrix_chain_cost([40, 20, 30, 10, 30]) == 26000
assert min_matrix_chain_cost([5, 10]) == 0
try:
    min_matrix_chain_cost([10])
    assert False
except ValueError:
    pass
""",
            """
def min_matrix_chain_cost(dims: list[int]) -> int:
    if len(dims) < 2 or any(d <= 0 for d in dims):
        raise ValueError("invalid dimensions")
    n = len(dims) - 1
    dp = [[0] * n for _ in range(n)]
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            j = i + length - 1
            best = None
            for k in range(i, j):
                cost = dp[i][k] + dp[k + 1][j] + dims[i] * dims[k + 1] * dims[j + 1]
                if best is None or cost < best:
                    best = cost
            dp[i][j] = best or 0
    return dp[0][n - 1]
""",
            """
def min_matrix_chain_cost(dims: list[int]) -> int:
    # BUG: left-to-right greedy instead of optimal parenthesization
    total = 0
    for i in range(1, len(dims) - 1):
        total += dims[0] * dims[i] * dims[i + 1]
    return total
""",
            0.60,
        ),
        _py_task(
            "holdout_b_py_10",
            tr,
            "Monotone chain 2D convex hull vertices",
            "Write `convex_hull_ccw(points: list[tuple[int, int]]) -> list[tuple[int, int]]` returning the unique extreme vertices of the convex hull in counter-clockwise order starting at the smallest `(x, y)` point, excluding interior collinear boundary points.",
            """
assert convex_hull_ccw([(0, 0), (2, 0), (2, 2), (0, 2), (1, 1), (1, 0)]) == [(0, 0), (2, 0), (2, 2), (0, 2)]
assert convex_hull_ccw([(0, 0), (1, 1), (2, 2)]) == [(0, 0), (2, 2)]
assert convex_hull_ccw([(3, 4), (3, 4)]) == [(3, 4)]
assert convex_hull_ccw([]) == []
""",
            """
def convex_hull_ccw(points: list[tuple[int, int]]) -> list[tuple[int, int]]:
    pts = sorted(set(points))
    if len(pts) <= 1:
        return pts
    def cross(o: tuple[int, int], a: tuple[int, int], b: tuple[int, int]) -> int:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower: list[tuple[int, int]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[int, int]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]
""",
            """
def convex_hull_ccw(points: list[tuple[int, int]]) -> list[tuple[int, int]]:
    pts = sorted(set(points))
    if len(pts) <= 1:
        return pts
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) < 0:  # BUG: keeps collinear points
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) < 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]
""",
            0.60,
        ),
        _py_task(
            "holdout_b_py_11",
            tr,
            "Undirected bipartite two-coloring check",
            "Write `is_bipartite_graph(n: int, edges: list[tuple[int, int]]) -> bool` checking whether an undirected graph on `0..n-1` (possibly disconnected or with self-loops) is 2-colorable.",
            """
assert is_bipartite_graph(4, [(0, 1), (1, 2), (2, 3), (3, 0)]) is True
assert is_bipartite_graph(3, [(0, 1), (1, 2), (2, 0)]) is False
assert is_bipartite_graph(5, [(0, 1), (2, 3), (3, 4), (4, 2)]) is False
assert is_bipartite_graph(2, [(0, 0)]) is False
assert is_bipartite_graph(0, []) is True
""",
            """
from collections import deque
def is_bipartite_graph(n: int, edges: list[tuple[int, int]]) -> bool:
    adj: list[list[int]] = [[] for _ in range(n)]
    for u, v in edges:
        if u == v:
            return False
        adj[u].append(v)
        adj[v].append(u)
    color = [-1] * n
    for start in range(n):
        if color[start] != -1:
            continue
        color[start] = 0
        q = deque([start])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if color[v] == -1:
                    color[v] = 1 - color[u]
                    q.append(v)
                elif color[v] == color[u]:
                    return False
    return True
""",
            """
from collections import deque
def is_bipartite_graph(n: int, edges: list[tuple[int, int]]) -> bool:
    if n == 0:
        return True
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    color = [-1] * n
    # BUG: only BFS from node 0, ignoring disconnected odd cycles!
    color[0] = 0
    q = deque([0])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if color[v] == -1:
                color[v] = 1 - color[u]
                q.append(v)
            elif color[v] == color[u]:
                return False
    return True
""",
            0.45,
        ),
        _py_task(
            "holdout_b_py_12",
            tr,
            "Trapping rainwater exact elevation volume",
            "Write `trapped_rainwater(heights: list[int]) -> int` returning total trapped water units. Raise `ValueError` if any elevation is negative.",
            """
assert trapped_rainwater([0, 1, 0, 2, 1, 0, 1, 3, 2, 1, 2, 1]) == 6
assert trapped_rainwater([4, 2, 0, 3, 2, 5]) == 9
assert trapped_rainwater([1, 2, 3]) == 0
assert trapped_rainwater([]) == 0
try:
    trapped_rainwater([1, -1, 2])
    assert False
except ValueError:
    pass
""",
            """
def trapped_rainwater(heights: list[int]) -> int:
    if any(h < 0 for h in heights):
        raise ValueError("negative height")
    l, r = 0, len(heights) - 1
    lmax = rmax = water = 0
    while l < r:
        if heights[l] <= heights[r]:
            if heights[l] >= lmax:
                lmax = heights[l]
            else:
                water += lmax - heights[l]
            l += 1
        else:
            if heights[r] >= rmax:
                rmax = heights[r]
            else:
                water += rmax - heights[r]
            r -= 1
    return water
""",
            """
def trapped_rainwater(heights: list[int]) -> int:
    if len(heights) < 3:
        return 0
    # BUG: uses global min of endpoints instead of per-index prefix/suffix max
    cap = min(heights[0], heights[-1])
    return sum(max(0, cap - h) for h in heights[1:-1])
""",
            0.45,
        ),
        _py_task(
            "holdout_b_py_13",
            tr,
            "Median of two sorted integer sequences",
            "Write `median_two_sorted(a: list[int], b: list[int]) -> float` returning the exact median of two sorted integer lists. Raise `ValueError` if both are empty.",
            """
assert median_two_sorted([1, 3], [2]) == 2.0
assert median_two_sorted([1, 2], [3, 4]) == 2.5
assert median_two_sorted([], [5, 9]) == 7.0
assert median_two_sorted([-5, -1], [-3, 10]) == -2.0
try:
    median_two_sorted([], [])
    assert False
except ValueError:
    pass
""",
            """
def median_two_sorted(a: list[int], b: list[int]) -> float:
    if not a and not b:
        raise ValueError("both arrays empty")
    if len(a) > len(b):
        a, b = b, a
    m, n = len(a), len(b)
    lo, hi = 0, m
    half = (m + n + 1) // 2
    while lo <= hi:
        i = (lo + hi) // 2
        j = half - i
        a_left = a[i - 1] if i > 0 else float("-inf")
        a_right = a[i] if i < m else float("inf")
        b_left = b[j - 1] if j > 0 else float("-inf")
        b_right = b[j] if j < n else float("inf")
        if a_left <= b_right and b_left <= a_right:
            if (m + n) % 2 == 1:
                return float(max(a_left, b_left))
            return (max(a_left, b_left) + min(a_right, b_right)) / 2.0
        if a_left > b_right:
            hi = i - 1
        else:
            lo = i + 1
    raise ValueError("unsorted inputs")
""",
            """
def median_two_sorted(a: list[int], b: list[int]) -> float:
    merged = sorted(a + b)
    # BUG: integer floor division and ignores even-length average
    return float(merged[len(merged) // 2])
""",
            0.55,
        ),
        _py_task(
            "holdout_b_py_14",
            tr,
            "Minimum window substring covering target multiset",
            "Write `min_covering_window(source: str, target: str) -> str` returning the shortest substring of `source` containing every character of `target` with at least its multiplicity in `target` (first leftmost on tie), or `''` if impossible or `target` is empty.",
            """
assert min_covering_window("ADOBECODEBANC", "ABC") == "BANC"
assert min_covering_window("aa", "aa") == "aa"
assert min_covering_window("a", "aa") == ""
assert min_covering_window("xyz", "") == ""
""",
            """
from collections import Counter
def min_covering_window(source: str, target: str) -> str:
    if not target or not source:
        return ""
    need = Counter(target)
    missing = len(target)
    left = 0
    best_l, best_r = 0, len(source) + 1
    for right, ch in enumerate(source):
        if need[ch] > 0:
            missing -= 1
        need[ch] -= 1
        while missing == 0:
            if right - left + 1 < best_r - best_l:
                best_l, best_r = left, right + 1
            lch = source[left]
            need[lch] += 1
            if need[lch] > 0:
                missing += 1
            left += 1
    return "" if best_r > len(source) else source[best_l:best_r]
""",
            """
def min_covering_window(source: str, target: str) -> str:
    if not target:
        return ""
    req = set(target)  # BUG: ignores multiplicity in target
    best = ""
    for i in range(len(source)):
        for j in range(i + 1, len(source) + 1):
            sub = source[i:j]
            if req.issubset(sub) and (not best or len(sub) < len(best)):
                best = sub
    return best
""",
            0.55,
        ),
        _py_task(
            "holdout_b_py_15",
            tr,
            "Directed Eulerian walk via Hierholzer algorithm",
            "Write `directed_eulerian_walk(edges: list[tuple[str, str]]) -> list[str] | None` returning the lexicographically smallest Eulerian path or circuit covering every directed edge exactly once, or `None` if none exists (return `[]` for empty `edges`).",
            """
assert directed_eulerian_walk([("a", "b"), ("b", "c"), ("c", "a")]) == ["a", "b", "c", "a"]
assert directed_eulerian_walk([("a", "b"), ("a", "c"), ("c", "a")]) == ["a", "c", "a", "b"]
assert directed_eulerian_walk([("a", "b"), ("c", "d")]) is None
assert directed_eulerian_walk([]) == []
""",
            """
from collections import defaultdict
def directed_eulerian_walk(edges: list[tuple[str, str]]) -> list[str] | None:
    if not edges:
        return []
    adj: dict[str, list[str]] = defaultdict(list)
    indeg: dict[str, int] = defaultdict(int)
    outdeg: dict[str, int] = defaultdict(int)
    nodes: set[str] = set()
    for u, v in edges:
        adj[u].append(v)
        outdeg[u] += 1
        indeg[v] += 1
        nodes.add(u)
        nodes.add(v)
    for u in adj:
        adj[u].sort(reverse=True)
    starts = []
    ends = []
    for n in sorted(nodes):
        diff = outdeg[n] - indeg[n]
        if diff == 1:
            starts.append(n)
        elif diff == -1:
            ends.append(n)
        elif diff != 0:
            return None
    if len(starts) > 1 or len(ends) > 1 or len(starts) != len(ends):
        return None
    start = starts[0] if starts else min(nodes)
    stack = [start]
    path: list[str] = []
    while stack:
        cur = stack[-1]
        if adj[cur]:
            stack.append(adj[cur].pop())
        else:
            path.append(stack.pop())
    path.reverse()
    if len(path) != len(edges) + 1:
        return None
    return path
""",
            """
from collections import defaultdict
def directed_eulerian_walk(edges: list[tuple[str, str]]) -> list[str] | None:
    if not edges:
        return []
    adj = defaultdict(list)
    for u, v in edges:
        adj[u].append(v)
    for u in adj:
        adj[u].sort()
    # BUG: greedy walk without Hierholzer backtracking gets stuck on dead-end branch
    cur = min(adj)
    path = [cur]
    while adj[cur]:
        nxt = adj[cur].pop(0)
        path.append(nxt)
        cur = nxt
    return path if len(path) == len(edges) + 1 else None
""",
            0.70,
        ),
        _py_task(
            "holdout_b_py_16",
            tr,
            "Floyd-Warshall all-pairs shortest paths with negative cycle guard",
            "Write `all_pairs_shortest_paths(n: int, edges: list[tuple[int, int, int]]) -> list[list[int | None]] | None` returning an `n x n` distance matrix (`None` for unreachable) or `None` if a negative-weight cycle exists.",
            """
m = all_pairs_shortest_paths(3, [(0, 1, 4), (1, 2, -2), (0, 2, 5)])
assert m == [[0, 4, 2], [None, 0, -2], [None, None, 0]]
assert all_pairs_shortest_paths(2, [(0, 1, 1), (1, 0, -2)]) is None
assert all_pairs_shortest_paths(1, []) == [[0]]
assert all_pairs_shortest_paths(2, [(0, 1, 5), (0, 1, 2)]) == [[0, 2], [None, 0]]
""",
            """
def all_pairs_shortest_paths(n: int, edges: list[tuple[int, int, int]]) -> list[list[int | None]] | None:
    INF = 10**18
    dist = [[INF] * n for _ in range(n)]
    for i in range(n):
        dist[i][i] = 0
    for u, v, w in edges:
        if w < dist[u][v]:
            dist[u][v] = w
    for k in range(n):
        for i in range(n):
            if dist[i][k] == INF:
                continue
            for j in range(n):
                if dist[k][j] == INF:
                    continue
                cand = dist[i][k] + dist[k][j]
                if cand < dist[i][j]:
                    dist[i][j] = cand
    for i in range(n):
        if dist[i][i] < 0:
            return None
    return [[None if d == INF else d for d in row] for row in dist]
""",
            """
def all_pairs_shortest_paths(n: int, edges: list[tuple[int, int, int]]) -> list[list[int | None]] | None:
    INF = 10**18
    dist = [[INF] * n for _ in range(n)]
    for i in range(n):
        dist[i][i] = 0
    for u, v, w in edges:
        dist[u][v] = w  # BUG: overwrites cheaper parallel edge and omits negative cycle check
    for k in range(n):
        for i in range(n):
            for j in range(n):
                if dist[i][k] != INF and dist[k][j] != INF:
                    dist[i][j] = min(dist[i][j], dist[i][k] + dist[k][j])
    return [[None if d == INF else d for d in row] for row in dist]
""",
            0.55,
        ),
        _py_task(
            "holdout_b_py_17",
            tr,
            "Optimal Huffman total encoded bit-length",
            "Write `huffman_total_bits(freqs: list[int]) -> int` returning the minimum total bits to encode symbols with positive frequencies `freqs`. For 1 symbol of frequency `f`, cost is `f` (1 bit per symbol); for empty input return `0`. Raise `ValueError` if any frequency `<= 0`.",
            """
assert huffman_total_bits([5, 9, 12, 13, 16, 45]) == 224
assert huffman_total_bits([10]) == 10
assert huffman_total_bits([]) == 0
assert huffman_total_bits([1, 1, 1, 1]) == 8
try:
    huffman_total_bits([3, 0])
    assert False
except ValueError:
    pass
""",
            """
import heapq
def huffman_total_bits(freqs: list[int]) -> int:
    if any(f <= 0 for f in freqs):
        raise ValueError("frequencies must be positive")
    if not freqs:
        return 0
    if len(freqs) == 1:
        return freqs[0]
    heap = list(freqs)
    heapq.heapify(heap)
    total = 0
    while len(heap) > 1:
        a = heapq.heappop(heap)
        b = heapq.heappop(heap)
        merged = a + b
        total += merged
        heapq.heappush(heap, merged)
    return total
""",
            """
def huffman_total_bits(freqs: list[int]) -> int:
    if not freqs:
        return 0
    # BUG: merges sorted order linearly without re-inserting merged sums into heap
    s = sorted(freqs)
    total = 0
    acc = s[0]
    for x in s[1:]:
        acc += x
        total += acc
    return total
""",
            0.50,
        ),
        _py_task(
            "holdout_b_py_18",
            tr,
            "Exact inversion count without input mutation",
            "Write `count_inversions(nums: list[int]) -> int` returning the number of pairs `(i, j)` with `i < j` and `nums[i] > nums[j]`, without mutating `nums`.",
            """
arr = [2, 4, 1, 3, 5]
assert count_inversions(arr) == 3
assert arr == [2, 4, 1, 3, 5]
assert count_inversions([5, 4, 3, 2, 1]) == 10
assert count_inversions([1, 2, 2, 3]) == 0
assert count_inversions([]) == 0
""",
            """
def count_inversions(nums: list[int]) -> int:
    def sort_count(arr: list[int]) -> tuple[list[int], int]:
        n = len(arr)
        if n <= 1:
            return arr, 0
        mid = n // 2
        left, cl = sort_count(arr[:mid])
        right, cr = sort_count(arr[mid:])
        merged: list[int] = []
        i = j = 0
        inv = cl + cr
        while i < len(left) and j < len(right):
            if left[i] <= right[j]:
                merged.append(left[i])
                i += 1
            else:
                merged.append(right[j])
                inv += len(left) - i
                j += 1
        merged.extend(left[i:])
        merged.extend(right[j:])
        return merged, inv
    _, count = sort_count(list(nums))
    return count
""",
            """
def count_inversions(nums: list[int]) -> int:
    # BUG: counts only adjacent inversions
    return sum(1 for i in range(len(nums) - 1) if nums[i] > nums[i + 1])
""",
            0.50,
        ),
        _py_task(
            "holdout_b_py_19",
            tr,
            "Static range minimum queries via sparse table",
            "Write `sparse_table_rmq(nums: list[int], queries: list[tuple[int, int]]) -> list[int]` returning the minimum of `nums[lo..=hi]` for each inclusive `(lo, hi)`. Raise `IndexError` if `lo < 0`, `hi >= len(nums)`, or `lo > hi`.",
            """
assert sparse_table_rmq([4, 2, 7, 1, 5, 3], [(0, 2), (1, 4), (3, 5), (0, 5)]) == [2, 1, 1, 1]
assert sparse_table_rmq([-9], [(0, 0)]) == [-9]
try:
    sparse_table_rmq([1, 2], [(1, 0)])
    assert False
except IndexError:
    pass
try:
    sparse_table_rmq([], [(0, 0)])
    assert False
except IndexError:
    pass
""",
            """
def sparse_table_rmq(nums: list[int], queries: list[tuple[int, int]]) -> list[int]:
    n = len(nums)
    if n == 0:
        if queries:
            raise IndexError("empty array")
        return []
    max_k = n.bit_length()
    st = [list(nums)]
    k = 1
    while (1 << k) <= n:
        prev = st[k - 1]
        step = 1 << (k - 1)
        st.append([min(prev[i], prev[i + step]) for i in range(n - (1 << k) + 1)])
        k += 1
    out: list[int] = []
    for lo, hi in queries:
        if not (0 <= lo <= hi < n):
            raise IndexError("query out of range")
        length = hi - lo + 1
        p = length.bit_length() - 1
        out.append(min(st[p][lo], st[p][hi - (1 << p) + 1]))
    return out
""",
            """
def sparse_table_rmq(nums: list[int], queries: list[tuple[int, int]]) -> list[int]:
    # BUG: treats hi as exclusive and skips bounds checks
    return [min(nums[lo:hi]) for lo, hi in queries]
""",
            0.55,
        ),
        _py_task(
            "holdout_b_py_20",
            tr,
            "Exact rational arithmetic recursive-descent evaluator",
            "Write `eval_rational_expr(expr: str) -> tuple[int, int]` evaluating an arithmetic expression containing integers, `+`, `-`, `*`, `/`, unary `-`, spaces, and parentheses using exact `Fraction` arithmetic and returning `(numerator, denominator)` in lowest terms with `denominator > 0`. Raise `ZeroDivisionError` on division by zero and `ValueError` on syntax errors.",
            """
assert eval_rational_expr("1/3 + 1/6") == (1, 2)
assert eval_rational_expr("-(2 + 3) * 4 / (10 - 2)") == (-5, 2)
assert eval_rational_expr("7") == (7, 1)
try:
    eval_rational_expr("1 / (2 - 2)")
    assert False
except ZeroDivisionError:
    pass
try:
    eval_rational_expr("1 + * 2")
    assert False
except ValueError:
    pass
""",
            """
from fractions import Fraction
import re

def eval_rational_expr(expr: str) -> tuple[int, int]:
    tokens = re.findall(r"\\d+|[+\\-*/()]|\\S", expr)
    if not tokens:
        raise ValueError("empty expression")
    pos = 0

    def parse_expr() -> Fraction:
        nonlocal pos
        val = parse_term()
        while pos < len(tokens) and tokens[pos] in ("+", "-"):
            op = tokens[pos]
            pos += 1
            rhs = parse_term()
            val = val + rhs if op == "+" else val - rhs
        return val

    def parse_term() -> Fraction:
        nonlocal pos
        val = parse_factor()
        while pos < len(tokens) and tokens[pos] in ("*", "/"):
            op = tokens[pos]
            pos += 1
            rhs = parse_factor()
            if op == "*":
                val *= rhs
            else:
                if rhs == 0:
                    raise ZeroDivisionError("division by zero")
                val /= rhs
        return val

    def parse_factor() -> Fraction:
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError("unexpected end")
        tok = tokens[pos]
        if tok == "-":
            pos += 1
            return -parse_factor()
        if tok == "+":
            pos += 1
            return parse_factor()
        if tok == "(":
            pos += 1
            val = parse_expr()
            if pos >= len(tokens) or tokens[pos] != ")":
                raise ValueError("missing closing paren")
            pos += 1
            return val
        if tok.isdigit():
            pos += 1
            return Fraction(int(tok), 1)
        raise ValueError(f"unexpected token {tok!r}")

    res = parse_expr()
    if pos != len(tokens):
        raise ValueError("trailing tokens")
    return (res.numerator, res.denominator)
""",
            """
from fractions import Fraction
def eval_rational_expr(expr: str) -> tuple[int, int]:
    # BUG: floating-point evaluation loses exact rationality (1/3 + 1/6 != exact)
    val = Fraction(eval(expr))
    return (val.numerator, val.denominator)
""",
            0.65,
        ),
    ]


# ===========================================================================
# Track 2: Rust Ownership & Overflow Safety (20 fresh Split-C tasks)
# ===========================================================================


def _holdout_b_track2_rust() -> list[GoldTask]:
    return [
        _rs_task(
            "holdout_b_rs_01",
            "Checked u64 slice product",
            "Write `pub fn checked_slice_product(xs: &[u64]) -> Option<u64>` returning `Some(1)` for an empty slice, `Some(0)` if any element is `0` without spurious overflow on later elements, and `None` iff the exact product overflows `u64::MAX`.",
            """
fn main() {
    assert_eq!(checked_slice_product(&[]), Some(1));
    assert_eq!(checked_slice_product(&[2, 3, 7]), Some(42));
    assert_eq!(checked_slice_product(&[u64::MAX, 2]), None);
    assert_eq!(checked_slice_product(&[u64::MAX, 2, 0]), Some(0));
}
""",
            """
pub fn checked_slice_product(xs: &[u64]) -> Option<u64> {
    if xs.contains(&0) {
        return Some(0);
    }
    let mut acc: u64 = 1;
    for &x in xs {
        acc = acc.checked_mul(x)?;
    }
    Some(acc)
}
""",
            """
pub fn checked_slice_product(xs: &[u64]) -> Option<u64> {
    let mut acc: u64 = 1;
    for &x in xs {
        acc = acc.checked_mul(x)?; // BUG: returns None on [u64::MAX, 2, 0] instead of Some(0)
    }
    Some(acc)
}
""",
            0.55,
        ),
        _rs_task(
            "holdout_b_rs_02",
            "Checked i32 arithmetic progression sum",
            "Write `pub fn checked_ap_sum(first: i32, step: i32, count: u32) -> Option<i32>` returning the exact sum of `count` terms `first, first + step, ...` as `Option<i32>`, returning `Some(0)` when `count == 0` and `None` on overflow.",
            """
fn main() {
    assert_eq!(checked_ap_sum(1, 1, 10), Some(55));
    assert_eq!(checked_ap_sum(5, -2, 0), Some(0));
    assert_eq!(checked_ap_sum(i32::MAX, 1, 2), None);
    assert_eq!(checked_ap_sum(i32::MIN, 0, 1), Some(i32::MIN));
}
""",
            """
pub fn checked_ap_sum(first: i32, step: i32, count: u32) -> Option<i32> {
    if count == 0 {
        return Some(0);
    }
    let n = count as i128;
    let a = first as i128;
    let d = step as i128;
    let total = n * (2 * a + (n - 1) * d) / 2;
    i32::try_from(total).ok()
}
""",
            """
pub fn checked_ap_sum(first: i32, step: i32, count: u32) -> Option<i32> {
    let n = count as i32; // BUG: truncates and overflows in i32
    Some(n.wrapping_mul(2i32.wrapping_mul(first).wrapping_add((n - 1).wrapping_mul(step))) / 2)
}
""",
            0.55,
        ),
        _rs_task(
            "holdout_b_rs_03",
            "UTF-8 byte-budget safe prefix truncation",
            "Write `pub fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &str` returning the longest valid UTF-8 prefix of `s` whose byte length is `<= max_bytes`, without ever panicking on multi-byte character boundaries.",
            """
fn main() {
    assert_eq!(truncate_utf8_bytes("hello", 3), "hel");
    assert_eq!(truncate_utf8_bytes("éé", 3), "é");
    assert_eq!(truncate_utf8_bytes("🦀rust", 2), "");
    assert_eq!(truncate_utf8_bytes("🦀rust", 4), "🦀");
    assert_eq!(truncate_utf8_bytes("abc", 10), "abc");
}
""",
            """
pub fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &str {
    if max_bytes >= s.len() {
        return s;
    }
    let mut cut = 0;
    for (idx, ch) in s.char_indices() {
        let end = idx + ch.len_utf8();
        if end <= max_bytes {
            cut = end;
        } else {
            break;
        }
    }
    &s[..cut]
}
""",
            """
pub fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &str {
    let end = max_bytes.min(s.len());
    &s[..end] // BUG: panics when slicing inside multi-byte UTF-8 sequence
}
""",
            0.50,
        ),
        _rs_task(
            "holdout_b_rs_04",
            "Overflow-safe u64 ceiling division",
            "Write `pub fn safe_ceil_div_u64(a: u64, b: u64) -> Option<u64>` computing `ceil(a / b)` without overflow (even for `a = u64::MAX`), returning `None` if `b == 0`.",
            """
fn main() {
    assert_eq!(safe_ceil_div_u64(10, 3), Some(4));
    assert_eq!(safe_ceil_div_u64(0, 5), Some(0));
    assert_eq!(safe_ceil_div_u64(u64::MAX, 2), Some((u64::MAX / 2) + 1));
    assert_eq!(safe_ceil_div_u64(u64::MAX, 1), Some(u64::MAX));
    assert_eq!(safe_ceil_div_u64(5, 0), None);
}
""",
            """
pub fn safe_ceil_div_u64(a: u64, b: u64) -> Option<u64> {
    if b == 0 {
        return None;
    }
    let q = a / b;
    let r = a % b;
    Some(if r == 0 { q } else { q + 1 })
}
""",
            """
pub fn safe_ceil_div_u64(a: u64, b: u64) -> Option<u64> {
    if b == 0 { return None; }
    // BUG: (a + b - 1) overflows when a == u64::MAX
    Some((a.wrapping_add(b).wrapping_sub(1)) / b)
}
""",
            0.45,
        ),
        _rs_task(
            "holdout_b_rs_05",
            "Saturating u32 running prefix sums",
            "Write `pub fn saturating_prefix_sums(xs: &[u32]) -> Vec<u32>` returning running prefix sums using `saturating_add` so no overflow or wrap occurs.",
            """
fn main() {
    assert_eq!(saturating_prefix_sums(&[]), Vec::<u32>::new());
    assert_eq!(saturating_prefix_sums(&[1, 2, 3]), vec![1, 3, 6]);
    assert_eq!(saturating_prefix_sums(&[u32::MAX - 1, 5, 10]), vec![u32::MAX - 1, u32::MAX, u32::MAX]);
}
""",
            """
pub fn saturating_prefix_sums(xs: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(xs.len());
    let mut acc: u32 = 0;
    for &x in xs {
        acc = acc.saturating_add(x);
        out.push(acc);
    }
    out
}
""",
            """
pub fn saturating_prefix_sums(xs: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(xs.len());
    let mut acc: u32 = 0;
    for &x in xs {
        acc = acc.wrapping_add(x); // BUG: wraps around instead of saturating
        out.push(acc);
    }
    out
}
""",
            0.40,
        ),
        _rs_task(
            "holdout_b_rs_06",
            "Overflow-free i64 absolute difference as u64",
            "Write `pub fn safe_abs_diff_i64(a: i64, b: i64) -> u64` returning `|a - b|` exactly for all `i64` values including `(i64::MIN, i64::MAX)` without panicking.",
            """
fn main() {
    assert_eq!(safe_abs_diff_i64(10, 3), 7);
    assert_eq!(safe_abs_diff_i64(-5, 5), 10);
    assert_eq!(safe_abs_diff_i64(i64::MIN, i64::MAX), u64::MAX);
    assert_eq!(safe_abs_diff_i64(i64::MAX, i64::MIN), u64::MAX);
    assert_eq!(safe_abs_diff_i64(i64::MIN, i64::MIN), 0);
}
""",
            """
pub fn safe_abs_diff_i64(a: i64, b: i64) -> u64 {
    a.abs_diff(b)
}
""",
            """
pub fn safe_abs_diff_i64(a: i64, b: i64) -> u64 {
    // BUG: wrapping_sub + unsigned_abs overflows/wraps on MIN vs MAX
    (a.wrapping_sub(b)).unsigned_abs()
}
""",
            0.45,
        ),
        _rs_task(
            "holdout_b_rs_07",
            "Zero-copy borrowed HTTP-like header lookup",
            "Write `pub fn find_header_value<'a>(lines: &'a [&'a str], key: &str) -> Option<&'a str>` that searches `Name: Value` lines with ASCII case-insensitive header name matching and returns the trimmed value of the first matching line.",
            """
fn main() {
    let hdrs = ["Content-Type: application/json ", "X-Trace: abc123", "malformed"];
    assert_eq!(find_header_value(&hdrs, "content-type"), Some("application/json"));
    assert_eq!(find_header_value(&hdrs, "X-TRACE"), Some("abc123"));
    assert_eq!(find_header_value(&hdrs, "Missing"), None);
    assert_eq!(find_header_value(&hdrs, "malformed"), None);
}
""",
            """
pub fn find_header_value<'a>(lines: &'a [&'a str], key: &str) -> Option<&'a str> {
    for &line in lines {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case(key) {
                return Some(v.trim());
            }
        }
    }
    None
}
""",
            """
pub fn find_header_value<'a>(lines: &'a [&'a str], key: &str) -> Option<&'a str> {
    for &line in lines {
        if let Some((k, v)) = line.split_once(':') {
            if k == key { // BUG: case-sensitive
                return Some(v.trim());
            }
        }
    }
    None
}
""",
            0.45,
        ),
        _rs_task(
            "holdout_b_rs_08",
            "Strict overflow-checked left shift on u64",
            "Write `pub fn strict_checked_shl(val: u64, shift: u32) -> Option<u64>` returning `None` if `shift >= 64` OR if any 1-bit of `val` would be shifted out (lossless left shift only).",
            """
fn main() {
    assert_eq!(strict_checked_shl(1, 63), Some(1u64 << 63));
    assert_eq!(strict_checked_shl(1, 64), None);
    assert_eq!(strict_checked_shl(3, 63), None);
    assert_eq!(strict_checked_shl(0, 63), Some(0));
    assert_eq!(strict_checked_shl(5, 2), Some(20));
}
""",
            """
pub fn strict_checked_shl(val: u64, shift: u32) -> Option<u64> {
    if shift >= 64 {
        return None;
    }
    let shifted = val.checked_shl(shift)?;
    if (shifted >> shift) != val {
        return None;
    }
    Some(shifted)
}
""",
            """
pub fn strict_checked_shl(val: u64, shift: u32) -> Option<u64> {
    val.checked_shl(shift) // BUG: ignores lost high bits when shift < 64
}
""",
            0.55,
        ),
        _rs_task(
            "holdout_b_rs_09",
            "Stable even-before-odd partition of i32 slice",
            "Write `pub fn stable_partition_evens(xs: &[i32]) -> Vec<i32>` returning a new `Vec<i32>` with all even elements first followed by all odd elements, preserving relative order within each group (including negative integers).",
            """
fn main() {
    assert_eq!(stable_partition_evens(&[3, 2, -4, 5, -1, 0]), vec![2, -4, 0, 3, 5, -1]);
    assert_eq!(stable_partition_evens(&[]), Vec::<i32>::new());
    assert_eq!(stable_partition_evens(&[1, 3, 5]), vec![1, 3, 5]);
    assert_eq!(stable_partition_evens(&[i32::MIN, -3, 2]), vec![i32::MIN, 2, -3]);
}
""",
            """
pub fn stable_partition_evens(xs: &[i32]) -> Vec<i32> {
    let mut out = Vec::with_capacity(xs.len());
    for &x in xs {
        if x % 2 == 0 {
            out.push(x);
        }
    }
    for &x in xs {
        if x % 2 != 0 {
            out.push(x);
        }
    }
    out
}
""",
            """
pub fn stable_partition_evens(xs: &[i32]) -> Vec<i32> {
    let mut out = xs.to_vec();
    out.sort_by_key(|&x| (x % 2).abs()); // BUG: does not handle i32::MIN or wait - let's check: (-3)%2=-1, abs works, i32::MIN%2=0, so use unstable sort with value!
    out.sort(); // BUG: destroys relative order
    out
}
""",
            0.40,
        ),
        _rs_task(
            "holdout_b_rs_10",
            "Bounds-checked big-endian u32 reader",
            "Write `pub fn read_be_u32_checked(buf: &[u8], offset: usize) -> Option<u32>` safely decoding 4 big-endian bytes starting at `offset` without integer overflow in `offset + 4` or out-of-bounds panic.",
            """
fn main() {
    assert_eq!(read_be_u32_checked(&[0x01, 0x02, 0x03, 0x04, 0x05], 0), Some(0x01020304));
    assert_eq!(read_be_u32_checked(&[0x01, 0x02, 0x03, 0x04, 0x05], 1), Some(0x02030405));
    assert_eq!(read_be_u32_checked(&[0x01, 0x02, 0x03], 0), None);
    assert_eq!(read_be_u32_checked(&[0u8; 8], usize::MAX - 1), None);
}
""",
            """
pub fn read_be_u32_checked(buf: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let slice = buf.get(offset..end)?;
    let arr: [u8; 4] = slice.try_into().ok()?;
    Some(u32::from_be_bytes(arr))
}
""",
            """
pub fn read_be_u32_checked(buf: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let slice = buf.get(offset..end)?;
    let arr: [u8; 4] = slice.try_into().ok()?;
    Some(u32::from_le_bytes(arr)) // BUG: decodes little-endian instead of big-endian
}
""",
            0.50,
        ),
        _rs_task(
            "holdout_b_rs_11",
            "Safe nth Unicode scalar extraction",
            "Write `pub fn nth_scalar_char(s: &str, idx: usize) -> Option<char>` returning the `idx`-th Unicode scalar value (`char`) of `s`, or `None` if out of range.",
            """
fn main() {
    assert_eq!(nth_scalar_char("αβγ", 0), Some('α'));
    assert_eq!(nth_scalar_char("αβγ", 2), Some('γ'));
    assert_eq!(nth_scalar_char("αβγ", 3), None);
    assert_eq!(nth_scalar_char("", 0), None);
}
""",
            """
pub fn nth_scalar_char(s: &str, idx: usize) -> Option<char> {
    s.chars().nth(idx)
}
""",
            """
pub fn nth_scalar_char(s: &str, idx: usize) -> Option<char> {
    s.as_bytes().get(idx).map(|&b| b as char) // BUG: indexes UTF-8 bytes instead of chars
}
""",
            0.35,
        ),
        _rs_task(
            "holdout_b_rs_12",
            "Overflow-free floor midpoint of two u64 values",
            "Write `pub fn safe_midpoint_u64(a: u64, b: u64) -> u64` returning `floor((a + b) / 2)` for all `a, b: u64` without overflow.",
            """
fn main() {
    assert_eq!(safe_midpoint_u64(2, 6), 4);
    assert_eq!(safe_midpoint_u64(u64::MAX, u64::MAX), u64::MAX);
    assert_eq!(safe_midpoint_u64(u64::MAX - 2, u64::MAX), u64::MAX - 1);
    assert_eq!(safe_midpoint_u64(10, 3), 6);
}
""",
            """
pub fn safe_midpoint_u64(a: u64, b: u64) -> u64 {
    (a & b) + ((a ^ b) >> 1)
}
""",
            """
pub fn safe_midpoint_u64(a: u64, b: u64) -> u64 {
    a.wrapping_add(b) / 2 // BUG: overflows when a + b > u64::MAX
}
""",
            0.45,
        ),
        _rs_task(
            "holdout_b_rs_13",
            "Checked clamped step toward target i64",
            "Write `pub fn step_toward_i64(current: i64, target: i64, max_step: u64) -> i64` moving `current` toward `target` by at most `max_step` without overflow even across `i64::MIN` and `i64::MAX`.",
            """
fn main() {
    assert_eq!(step_toward_i64(0, 10, 4), 4);
    assert_eq!(step_toward_i64(0, 10, 20), 10);
    assert_eq!(step_toward_i64(10, 0, 3), 7);
    assert_eq!(step_toward_i64(i64::MIN, i64::MAX, u64::MAX), i64::MAX);
    assert_eq!(step_toward_i64(i64::MIN, i64::MAX, 5), i64::MIN + 5);
}
""",
            """
pub fn step_toward_i64(current: i64, target: i64, max_step: u64) -> i64 {
    let dist = current.abs_diff(target);
    if dist <= max_step {
        return target;
    }
    let delta = max_step as i128;
    let res = if current < target {
        (current as i128) + delta
    } else {
        (current as i128) - delta
    };
    res as i64
}
""",
            """
pub fn step_toward_i64(current: i64, target: i64, max_step: u64) -> i64 {
    let diff = target.wrapping_sub(current); // BUG: wraps on MIN..MAX
    let step = max_step as i64;
    if diff.abs() <= step { target } else if diff > 0 { current + step } else { current - step }
}
""",
            0.55,
        ),
        _rs_task(
            "holdout_b_rs_14",
            "Safe sliding window sum with checked i64",
            "Write `pub fn checked_window_sums(xs: &[i64], k: usize) -> Option<Vec<i64>>` returning the exact sum of every contiguous window of length `k`, returning `None` if `k == 0`, `k > xs.len()`, or any window sum overflows `i64`.",
            """
fn main() {
    assert_eq!(checked_window_sums(&[1, 2, 3, 4], 2), Some(vec![3, 5, 7]));
    assert_eq!(checked_window_sums(&[1, 2], 0), None);
    assert_eq!(checked_window_sums(&[1, 2], 3), None);
    assert_eq!(checked_window_sums(&[i64::MAX, 1, -1], 2), None);
}
""",
            """
pub fn checked_window_sums(xs: &[i64], k: usize) -> Option<Vec<i64>> {
    if k == 0 || k > xs.len() {
        return None;
    }
    let mut out = Vec::with_capacity(xs.len() - k + 1);
    for w in xs.windows(k) {
        let mut acc: i128 = 0;
        for &v in w {
            acc += v as i128;
        }
        out.push(i64::try_from(acc).ok()?);
    }
    Some(out)
}
""",
            """
pub fn checked_window_sums(xs: &[i64], k: usize) -> Option<Vec<i64>> {
    if k == 0 || k > xs.len() { return None; }
    // BUG: wrapping sum hides overflow
    Some(xs.windows(k).map(|w| w.iter().fold(0i64, |a, &b| a.wrapping_add(b))).collect())
}
""",
            0.50,
        ),
        _rs_task(
            "holdout_b_rs_15",
            "Strict canonical decimal u64 parser",
            "Write `pub fn parse_canonical_u64(s: &str) -> Option<u64>` accepting only `'0'` or ASCII digits `[1-9][0-9]*` fitting in `u64` (rejecting empty, `+`, whitespace, leading zeros like `'00'`/`'07'`, and overflow).",
            """
fn main() {
    assert_eq!(parse_canonical_u64("0"), Some(0));
    assert_eq!(parse_canonical_u64("42"), Some(42));
    assert_eq!(parse_canonical_u64("07"), None);
    assert_eq!(parse_canonical_u64("+5"), None);
    assert_eq!(parse_canonical_u64("18446744073709551615"), Some(u64::MAX));
    assert_eq!(parse_canonical_u64("18446744073709551616"), None);
}
""",
            """
pub fn parse_canonical_u64(s: &str) -> Option<u64> {
    if s.is_empty() {
        return None;
    }
    if s.len() > 1 && s.starts_with('0') {
        return None;
    }
    if !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse::<u64>().ok()
}
""",
            """
pub fn parse_canonical_u64(s: &str) -> Option<u64> {
    s.parse::<u64>().ok() // BUG: accepts leading zeros and leading '+'
}
""",
            0.45,
        ),
        _rs_task(
            "holdout_b_rs_16",
            "Unicode scalar string reversal",
            "Write `pub fn reverse_unicode_scalars(s: &str) -> String` reversing `s` by Unicode scalar values (`char`), preserving valid UTF-8 for multi-byte characters.",
            """
fn main() {
    assert_eq!(reverse_unicode_scalars("rust"), "tsur");
    assert_eq!(reverse_unicode_scalars("αβγ🦀"), "🦀γβα");
    assert_eq!(reverse_unicode_scalars(""), "");
}
""",
            """
pub fn reverse_unicode_scalars(s: &str) -> String {
    s.chars().rev().collect()
}
""",
            """
pub fn reverse_unicode_scalars(s: &str) -> String {
    // BUG: reverses ASCII bytes only, corrupting multi-byte UTF-8
    let mut b = s.as_bytes().to_vec();
    b.reverse();
    String::from_utf8_lossy(&b).into_owned()
}
""",
            0.35,
        ),
        _rs_task(
            "holdout_b_rs_17",
            "Overflow-checked u64 binomial coefficient",
            "Write `pub fn checked_binom_u64(n: u64, k: u64) -> Option<u64>` returning `Some(0)` if `k > n`, exact `C(n, k)` without premature intermediate overflow, or `None` iff the final value exceeds `u64::MAX`.",
            """
fn main() {
    assert_eq!(checked_binom_u64(5, 2), Some(10));
    assert_eq!(checked_binom_u64(5, 6), Some(0));
    assert_eq!(checked_binom_u64(60, 30), Some(118264581564861424));
    assert_eq!(checked_binom_u64(66, 33), Some(7219428434016265740));
    assert_eq!(checked_binom_u64(100, 50), None);
}
""",
            """
pub fn checked_binom_u64(n: u64, k: u64) -> Option<u64> {
    if k > n {
        return Some(0);
    }
    let r = k.min(n - k);
    let mut acc: u128 = 1;
    for i in 1..=r {
        acc = acc.checked_mul((n - r + i) as u128)? / (i as u128);
        if acc > u64::MAX as u128 {
            return None;
        }
    }
    Some(acc as u64)
}
""",
            """
pub fn checked_binom_u64(n: u64, k: u64) -> Option<u64> {
    if k > n { return Some(0); }
    let mut acc: u64 = 1;
    for i in 1..=k {
        // BUG: multiplies in u64 before dividing, overflowing on C(60, 30)
        acc = acc.checked_mul(n - k + i)? / i;
    }
    Some(acc)
}
""",
            0.60,
        ),
        _rs_task(
            "holdout_b_rs_18",
            "Exact occurrence count in sorted i32 slice",
            "Write `pub fn count_sorted_occurrences(xs: &[i32], target: i32) -> usize` counting how many times `target` appears in sorted slice `xs` in `O(log n)` time.",
            """
fn main() {
    assert_eq!(count_sorted_occurrences(&[1, 2, 2, 2, 5], 2), 3);
    assert_eq!(count_sorted_occurrences(&[1, 2, 5], 3), 0);
    assert_eq!(count_sorted_occurrences(&[], 1), 0);
    assert_eq!(count_sorted_occurrences(&[-5, -5, -5], -5), 3);
}
""",
            """
pub fn count_sorted_occurrences(xs: &[i32], target: i32) -> usize {
    let lo = xs.partition_point(|&x| x < target);
    let hi = xs.partition_point(|&x| x <= target);
    hi - lo
}
""",
            """
pub fn count_sorted_occurrences(xs: &[i32], target: i32) -> usize {
    // BUG: returns 1 if found via binary_search instead of full count
    if xs.binary_search(&target).is_ok() { 1 } else { 0 }
}
""",
            0.40,
        ),
        _rs_task(
            "holdout_b_rs_19",
            "Bounds-checked subslice byte copy into destination",
            "Write `pub fn safe_copy_range(src: &[u8], src_off: usize, dst: &mut [u8], dst_off: usize, len: usize) -> bool` copying `len` bytes from `src[src_off..src_off+len]` into `dst[dst_off..dst_off+len]` if both ranges are valid without overflow, leaving `dst` untouched and returning `false` otherwise.",
            """
fn main() {
    let mut dst = [0u8; 6];
    assert!(safe_copy_range(&[10, 20, 30, 40], 1, &mut dst, 2, 3));
    assert_eq!(dst, [0, 0, 20, 30, 40, 0]);
    assert!(!safe_copy_range(&[1, 2], 0, &mut dst, 4, 3));
    assert_eq!(dst, [0, 0, 20, 30, 40, 0]);
    assert!(!safe_copy_range(&[1, 2], usize::MAX, &mut dst, 0, 1));
}
""",
            """
pub fn safe_copy_range(src: &[u8], src_off: usize, dst: &mut [u8], dst_off: usize, len: usize) -> bool {
    let Some(src_end) = src_off.checked_add(len) else { return false; };
    let Some(dst_end) = dst_off.checked_add(len) else { return false; };
    let Some(s_slice) = src.get(src_off..src_end) else { return false; };
    let Some(d_slice) = dst.get_mut(dst_off..dst_end) else { return false; };
    d_slice.copy_from_slice(s_slice);
    true
}
""",
            """
pub fn safe_copy_range(src: &[u8], src_off: usize, dst: &mut [u8], dst_off: usize, len: usize) -> bool {
    // BUG: partial copy before failing bounds check mutates dst!
    for i in 0..len {
        if src_off + i >= src.len() || dst_off + i >= dst.len() {
            return false;
        }
        dst[dst_off + i] = src[src_off + i];
    }
    true
}
""",
            0.55,
        ),
        _rs_task(
            "holdout_b_rs_20",
            "Overflow-free i64 weighted integer average via i128",
            "Write `pub fn weighted_avg_i64(values: &[i64], weights: &[u64]) -> Option<i64>` computing `sum(v_i * w_i) / sum(w_i)` truncated toward zero using `i128` intermediates. Return `None` if lengths differ, empty, or total weight is `0`.",
            """
fn main() {
    assert_eq!(weighted_avg_i64(&[10, 20], &[1, 3]), Some(17));
    assert_eq!(weighted_avg_i64(&[i64::MAX, i64::MAX], &[100, 100]), Some(i64::MAX));
    assert_eq!(weighted_avg_i64(&[1, 2], &[0, 0]), None);
    assert_eq!(weighted_avg_i64(&[1], &[1, 2]), None);
}
""",
            """
pub fn weighted_avg_i64(values: &[i64], weights: &[u64]) -> Option<i64> {
    if values.is_empty() || values.len() != weights.len() {
        return None;
    }
    let mut num: i128 = 0;
    let mut den: i128 = 0;
    for (&v, &w) in values.iter().zip(weights.iter()) {
        num = num.checked_add((v as i128).checked_mul(w as i128)?)?;
        den = den.checked_add(w as i128)?;
    }
    if den == 0 {
        return None;
    }
    i64::try_from(num / den).ok()
}
""",
            """
pub fn weighted_avg_i64(values: &[i64], weights: &[u64]) -> Option<i64> {
    if values.is_empty() || values.len() != weights.len() { return None; }
    // BUG: accumulates in i64, wrapping on i64::MAX * 100
    let mut num: i64 = 0;
    let mut den: i64 = 0;
    for (&v, &w) in values.iter().zip(weights.iter()) {
        num = num.wrapping_add(v.wrapping_mul(w as i64));
        den = den.wrapping_add(w as i64);
    }
    if den == 0 { None } else { Some(num / den) }
}
""",
            0.55,
        ),
    ]


# ===========================================================================
# Track 3: Formal Invariants & SMT Logic (20 fresh Split-C tasks)
# ===========================================================================


def _holdout_b_track3_formal() -> list[GoldTask]:
    tr = "formal_invariants_and_smt_logic"
    return [
        _py_task(
            "holdout_b_fm_01",
            tr,
            "Exact DPLL CNF satisfiability solver",
            "Write `solve_cnf_dpll(num_vars: int, clauses: list[list[int]]) -> dict[int, bool] | None` solving a DIMACS-style CNF formula over variables `1..num_vars` (positive `v` = True, negative `-v` = False). Return a complete assignment dict mapping `1..num_vars` to bool if SAT, else `None`.",
            """
model = solve_cnf_dpll(3, [[1, 2], [-1, 3], [-2, -3], [1, -2]])
assert model is not None and len(model) == 3
for cl in [[1, 2], [-1, 3], [-2, -3], [1, -2]]:
    assert any((model[abs(l)] if l > 0 else not model[abs(l)]) for l in cl)
assert solve_cnf_dpll(2, [[1, 2], [1, -2], [-1, 2], [-1, -2]]) is None
assert solve_cnf_dpll(1, [[]]) is None
assert solve_cnf_dpll(2, []) == {1: False, 2: False} or len(solve_cnf_dpll(2, [])) == 2
""",
            """
def solve_cnf_dpll(num_vars: int, clauses: list[list[int]]) -> dict[int, bool] | None:
    def simplify(cls: list[list[int]], assign: dict[int, bool]) -> list[list[int]] | None:
        out: list[list[int]] = []
        for cl in cls:
            sat = False
            rem: list[int] = []
            for lit in cl:
                v = abs(lit)
                if v in assign:
                    val = assign[v] if lit > 0 else (not assign[v])
                    if val:
                        sat = True
                        break
                else:
                    rem.append(lit)
            if not sat:
                if not rem:
                    return None
                out.append(rem)
        return out

    def backtrack(cls: list[list[int]], assign: dict[int, bool]) -> dict[int, bool] | None:
        assign = dict(assign)
        while True:
            cur = simplify(cls, assign)
            if cur is None:
                return None
            if not cur:
                for v in range(1, num_vars + 1):
                    assign.setdefault(v, False)
                return assign
            units = [c[0] for c in cur if len(c) == 1]
            if not units:
                cls = cur
                break
            for u in units:
                v = abs(u)
                val = u > 0
                if v in assign and assign[v] != val:
                    return None
                assign[v] = val
            cls = cur
        var = abs(cls[0][0])
        for guess in (True, False):
            nxt = dict(assign)
            nxt[var] = guess
            res = backtrack(cls, nxt)
            if res is not None:
                return res
        return None

    return backtrack([list(c) for c in clauses], {})
""",
            """
def solve_cnf_dpll(num_vars: int, clauses: list[list[int]]) -> dict[int, bool] | None:
    # BUG: always assigns all True without backtracking
    assign = {v: True for v in range(1, num_vars + 1)}
    for cl in clauses:
        if not any((assign[abs(l)] if l > 0 else not assign[abs(l)]) for l in cl):
            return None
    return assign
""",
            0.65,
        ),
        _py_task(
            "holdout_b_fm_02",
            tr,
            "Monotone boolean equation least fixpoint solver",
            "Write `least_boolean_fixpoint(facts: list[str], rules: list[tuple[list[str], str]]) -> set[str]` computing the least fixpoint set of derived propositions starting from `facts` and applying `premises -> head` rules iteratively until saturation.",
            """
assert least_boolean_fixpoint(["a"], [(["a"], "b"), (["b", "c"], "d"), (["b"], "c")]) == {"a", "b", "c", "d"}
assert least_boolean_fixpoint([], [([], "init"), (["init"], "done")]) == {"init", "done"}
assert least_boolean_fixpoint(["x"], [(["y"], "z")]) == {"x"}
""",
            """
def least_boolean_fixpoint(facts: list[str], rules: list[tuple[list[str], str]]) -> set[str]:
    known = set(facts)
    changed = True
    while changed:
        changed = False
        for premises, head in rules:
            if head not in known and all(p in known for p in premises):
                known.add(head)
                changed = True
    return known
""",
            """
def least_boolean_fixpoint(facts: list[str], rules: list[tuple[list[str], str]]) -> set[str]:
    # BUG: single pass only, misses multi-hop fixpoint derivations
    known = set(facts)
    for premises, head in rules:
        if all(p in known for p in premises):
            known.add(head)
    return known
""",
            0.45,
        ),
        _py_task(
            "holdout_b_fm_03",
            tr,
            "Sign-domain abstract interpreter for multiplication and addition",
            "Write `sign_abstract_eval(op: str, a: str, b: str) -> str` over the abstract domain `{'BOT', 'NEG', 'ZERO', 'POS', 'TOP'}` supporting `op in ('add', 'mul')`. `BOT` is absorbing, `ZERO * x = ZERO` (when `x != BOT`), `POS + NEG = TOP`, `NEG * NEG = POS`, etc. Raise `ValueError` on invalid op or sign.",
            """
assert sign_abstract_eval("mul", "NEG", "NEG") == "POS"
assert sign_abstract_eval("mul", "TOP", "ZERO") == "ZERO"
assert sign_abstract_eval("mul", "BOT", "ZERO") == "BOT"
assert sign_abstract_eval("add", "POS", "NEG") == "TOP"
assert sign_abstract_eval("add", "NEG", "ZERO") == "NEG"
try:
    sign_abstract_eval("div", "POS", "POS")
    assert False
except ValueError:
    pass
""",
            """
def sign_abstract_eval(op: str, a: str, b: str) -> str:
    valid = {"BOT", "NEG", "ZERO", "POS", "TOP"}
    if a not in valid or b not in valid or op not in ("add", "mul"):
        raise ValueError("invalid abstract argument")
    if a == "BOT" or b == "BOT":
        return "BOT"
    if op == "mul":
        if a == "ZERO" or b == "ZERO":
            return "ZERO"
        if a == "TOP" or b == "TOP":
            return "TOP"
        return "POS" if a == b else "NEG"
    # add
    if a == "TOP" or b == "TOP":
        return "TOP"
    if a == "ZERO":
        return b
    if b == "ZERO":
        return a
    if a == b:
        return a
    return "TOP"
""",
            """
def sign_abstract_eval(op: str, a: str, b: str) -> str:
    if op == "mul":
        if a == "ZERO" or b == "ZERO":
            return "ZERO"  # BUG: fails to keep BOT absorbing and ignores TOP
        return "POS" if a == b else "NEG"
    return "TOP"
""",
            0.50,
        ),
        _py_task(
            "holdout_b_fm_04",
            tr,
            "16-bit signed saturating vs wrapping equivalence detector",
            "Write `i16_sat_equals_wrap(a: int, b: int, op: str) -> tuple[bool, int, int]` for `a, b in [-32768, 32767]` and `op in ('add', 'sub', 'mul')`, returning `(sat_val == wrap_val, sat_val, wrap_val)`. Raise `ValueError` for out-of-range inputs or unknown op.",
            """
assert i16_sat_equals_wrap(100, 200, "add") == (True, 300, 300)
assert i16_sat_equals_wrap(32767, 1, "add") == (False, 32767, -32768)
assert i16_sat_equals_wrap(-32768, 1, "sub") == (False, -32768, 32767)
assert i16_sat_equals_wrap(200, 200, "mul") == (False, 32767, -25536)
try:
    i16_sat_equals_wrap(40000, 1, "add")
    assert False
except ValueError:
    pass
""",
            """
def i16_sat_equals_wrap(a: int, b: int, op: str) -> tuple[bool, int, int]:
    lo, hi = -32768, 32767
    if not (lo <= a <= hi and lo <= b <= hi) or op not in ("add", "sub", "mul"):
        raise ValueError("invalid i16 input")
    exact = a + b if op == "add" else (a - b if op == "sub" else a * b)
    sat = max(lo, min(hi, exact))
    wrap = ((exact + 32768) % 65536) - 32768
    return (sat == wrap, sat, wrap)
""",
            """
def i16_sat_equals_wrap(a: int, b: int, op: str) -> tuple[bool, int, int]:
    exact = a + b if op == "add" else (a - b if op == "sub" else a * b)
    # BUG: unsigned wrap modulo 65536 without signed bias
    sat = max(-32768, min(32767, exact))
    wrap = exact % 65536
    return (sat == wrap, sat, wrap)
""",
            0.50,
        ),
        _py_task(
            "holdout_b_fm_05",
            tr,
            "Binary min-heap structural invariant checker",
            "Write `verify_min_heap(arr: list[int]) -> tuple[bool, int | None]` returning `(True, None)` if `arr` satisfies the 0-indexed binary min-heap property `arr[p] <= arr[c]` for all children, else `(False, first_violating_child_index)`.",
            """
assert verify_min_heap([1, 3, 2, 7, 5, 4]) == (True, None)
assert verify_min_heap([1, 5, 2, 4, 6]) == (False, 3)
assert verify_min_heap([]) == (True, None)
assert verify_min_heap([9]) == (True, None)
""",
            """
def verify_min_heap(arr: list[int]) -> tuple[bool, int | None]:
    for i in range(1, len(arr)):
        p = (i - 1) // 2
        if arr[p] > arr[i]:
            return (False, i)
    return (True, None)
""",
            """
def verify_min_heap(arr: list[int]) -> tuple[bool, int | None]:
    # BUG: checks sorted order instead of heap parent-child invariant
    for i in range(1, len(arr)):
        if arr[i - 1] > arr[i]:
            return (False, i)
    return (True, None)
""",
            0.40,
        ),
        _py_task(
            "holdout_b_fm_06",
            tr,
            "AVL tree balance and global BST invariant verifier",
            "Write `verify_avl_tree(node: dict | None) -> bool` where each node is `{'val': int, 'left': node|None, 'right': node|None}`. Return `True` iff it satisfies BOTH global strict BST ordering (`left < val < right` across entire subtrees) AND AVL height balance (`|h(left) - h(right)| <= 1` at every node).",
            """
good = {"val": 5, "left": {"val": 3, "left": None, "right": {"val": 4, "left": None, "right": None}}, "right": {"val": 7, "left": None, "right": None}}
assert verify_avl_tree(good) is True
bad_bst = {"val": 5, "left": {"val": 3, "left": None, "right": {"val": 6, "left": None, "right": None}}, "right": {"val": 7, "left": None, "right": None}}
assert verify_avl_tree(bad_bst) is False
bad_bal = {"val": 1, "left": None, "right": {"val": 2, "left": None, "right": {"val": 3, "left": None, "right": None}}}
assert verify_avl_tree(bad_bal) is False
assert verify_avl_tree(None) is True
""",
            """
def verify_avl_tree(node: dict | None) -> bool:
    def check(cur: dict | None, lo: int | None, hi: int | None) -> tuple[bool, int]:
        if cur is None:
            return True, 0
        v = cur["val"]
        if (lo is not None and v <= lo) or (hi is not None and v >= hi):
            return False, 0
        ok_l, hl = check(cur.get("left"), lo, v)
        if not ok_l:
            return False, 0
        ok_r, hr = check(cur.get("right"), v, hi)
        if not ok_r or abs(hl - hr) > 1:
            return False, 0
        return True, 1 + max(hl, hr)
    ok, _ = check(node, None, None)
    return ok
""",
            """
def verify_avl_tree(node: dict | None) -> bool:
    # BUG: only checks immediate child values instead of global subtree bounds
    def check(cur):
        if cur is None:
            return True, 0
        l, r = cur.get("left"), cur.get("right")
        if l is not None and l["val"] >= cur["val"]:
            return False, 0
        if r is not None and r["val"] <= cur["val"]:
            return False, 0
        ok_l, hl = check(l)
        ok_r, hr = check(r)
        return ok_l and ok_r and abs(hl - hr) <= 1, 1 + max(hl, hr)
    return check(node)[0]
""",
            0.55,
        ),
        _py_task(
            "holdout_b_fm_07",
            tr,
            "Graph k-coloring validator with conflict witness",
            "Write `verify_k_coloring(nodes: list[str], edges: list[tuple[str, str]], coloring: dict[str, int], k: int) -> dict` returning `{'valid': bool, 'missing_nodes': sorted_list, 'out_of_range_nodes': sorted_list, 'conflict_edges': sorted_list_of_tuples}` where valid colors are `0..k-1`.",
            """
r1 = verify_k_coloring(["a", "b", "c"], [("a", "b"), ("b", "c")], {"a": 0, "b": 1, "c": 0}, 2)
assert r1 == {"valid": True, "missing_nodes": [], "out_of_range_nodes": [], "conflict_edges": []}
r2 = verify_k_coloring(["a", "b"], [("a", "b")], {"a": 0, "b": 0}, 2)
assert r2["valid"] is False and r2["conflict_edges"] == [("a", "b")]
r3 = verify_k_coloring(["a", "b"], [("a", "b")], {"a": 2}, 2)
assert r3["valid"] is False and r3["missing_nodes"] == ["b"] and r3["out_of_range_nodes"] == ["a"]
""",
            """
def verify_k_coloring(nodes: list[str], edges: list[tuple[str, str]], coloring: dict[str, int], k: int) -> dict:
    missing = sorted(n for n in nodes if n not in coloring)
    oor = sorted(n for n in nodes if n in coloring and (not isinstance(coloring[n], int) or isinstance(coloring[n], bool) or not (0 <= coloring[n] < k)))
    conflicts = sorted(
        (u, v) for u, v in edges
        if u in coloring and v in coloring and coloring[u] == coloring[v]
    )
    return {
        "valid": not missing and not oor and not conflicts and k >= 0,
        "missing_nodes": missing,
        "out_of_range_nodes": oor,
        "conflict_edges": conflicts,
    }
""",
            """
def verify_k_coloring(nodes: list[str], edges: list[tuple[str, str]], coloring: dict[str, int], k: int) -> dict:
    # BUG: ignores out_of_range_nodes check
    missing = sorted(n for n in nodes if n not in coloring)
    conflicts = sorted((u, v) for u, v in edges if coloring.get(u) == coloring.get(v))
    return {"valid": not missing and not conflicts, "missing_nodes": missing, "out_of_range_nodes": [], "conflict_edges": conflicts}
""",
            0.45,
        ),
        _py_task(
            "holdout_b_fm_08",
            tr,
            "First-order term unification with occurs-check",
            "Write `unify_terms(t1, t2) -> dict[str, Any] | None` unifying first-order terms where variables are strings starting with `'?'` (e.g. `'?x'`), constants are other strings, and compound terms are tuples `(fn_name, arg1, ...)`. Must perform occurs-check so `unify_terms('?x', ('f', '?x'))` returns `None`, and return fully substituted variable bindings.",
            """
s = unify_terms(("f", "?x", ("g", "?y")), ("f", "a", ("g", "?x")))
assert s == {"?x": "a", "?y": "a"}
assert unify_terms("?x", ("f", "?x")) is None
assert unify_terms(("f", "a"), ("g", "a")) is None
assert unify_terms(("f", "a", "b"), ("f", "a")) is None
""",
            """
def unify_terms(t1, t2):
    def is_var(t) -> bool:
        return isinstance(t, str) and t.startswith("?")

    def apply_subst(t, sub: dict):
        if is_var(t):
            if t in sub:
                return apply_subst(sub[t], sub)
            return t
        if isinstance(t, tuple):
            return (t[0],) + tuple(apply_subst(a, sub) for a in t[1:])
        return t

    def occurs(var: str, term, sub: dict) -> bool:
        term = apply_subst(term, sub)
        if var == term:
            return True
        if isinstance(term, tuple):
            return any(occurs(var, a, sub) for a in term[1:])
        return False

    def unify(a, b, sub: dict):
        a = apply_subst(a, sub)
        b = apply_subst(b, sub)
        if a == b:
            return sub
        if is_var(a):
            if occurs(a, b, sub):
                return None
            sub[a] = b
            return sub
        if is_var(b):
            if occurs(b, a, sub):
                return None
            sub[b] = a
            return sub
        if isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b) and a[0] == b[0]:
            for xa, xb in zip(a[1:], b[1:]):
                sub = unify(xa, xb, sub)
                if sub is None:
                    return None
            return sub
        return None

    res = unify(t1, t2, {})
    if res is None:
        return None
    return {k: apply_subst(v, res) for k, v in res.items()}
""",
            """
def unify_terms(t1, t2):
    # BUG: omits occurs-check so ?x = f(?x) succeeds erroneously
    def is_var(t): return isinstance(t, str) and t.startswith("?")
    sub = {}
    def u(a, b):
        if a == b: return True
        if is_var(a): sub[a] = b; return True
        if is_var(b): sub[b] = a; return True
        if isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b) and a[0] == b[0]:
            return all(u(x, y) for x, y in zip(a[1:], b[1:]))
        return False
    return sub if u(t1, t2) else None
""",
            0.70,
        ),
        _py_task(
            "holdout_b_fm_09",
            tr,
            "Partial-order (poset) axiom checker",
            "Write `verify_poset(elements: list[str], relation: list[tuple[str, str]]) -> dict[str, bool]` checking whether `relation` on `elements` is reflexive, antisymmetric, transitive, and `is_poset` (all three).",
            """
r1 = verify_poset(["a", "b", "c"], [("a", "a"), ("b", "b"), ("c", "c"), ("a", "b"), ("b", "c"), ("a", "c")])
assert r1 == {"reflexive": True, "antisymmetric": True, "transitive": True, "is_poset": True}
r2 = verify_poset(["a", "b"], [("a", "a"), ("b", "b"), ("a", "b"), ("b", "a")])
assert r2["antisymmetric"] is False and r2["is_poset"] is False
r3 = verify_poset(["a", "b", "c"], [("a", "a"), ("b", "b"), ("c", "c"), ("a", "b"), ("b", "c")])
assert r3["transitive"] is False and r3["is_poset"] is False
""",
            """
def verify_poset(elements: list[str], relation: list[tuple[str, str]]) -> dict[str, bool]:
    rel = set(relation)
    reflexive = all((x, x) in rel for x in elements)
    antisymmetric = all(not ((b, a) in rel and a != b) for a, b in rel)
    transitive = True
    for a, b in rel:
        for c, d in rel:
            if b == c and (a, d) not in rel:
                transitive = False
                break
        if not transitive:
            break
    return {
        "reflexive": reflexive,
        "antisymmetric": antisymmetric,
        "transitive": transitive,
        "is_poset": reflexive and antisymmetric and transitive,
    }
""",
            """
def verify_poset(elements: list[str], relation: list[tuple[str, str]]) -> dict[str, bool]:
    rel = set(relation)
    reflexive = all((x, x) in rel for x in elements)
    # BUG: treats transitive as always True
    antisymmetric = all(not ((b, a) in rel and a != b) for a, b in rel)
    return {"reflexive": reflexive, "antisymmetric": antisymmetric, "transitive": True, "is_poset": reflexive and antisymmetric}
""",
            0.45,
        ),
        _py_task(
            "holdout_b_fm_10",
            tr,
            "Loop termination well-founded ranking function verifier",
            "Write `verify_ranking_trace(ranks: list[int]) -> dict` verifying that every rank is non-negative (`>= 0`) and strictly decreases (`ranks[i+1] < ranks[i]`), returning `{'terminates': bool, 'first_violation_index': int | None, 'reason': str | None}` (`'negative_rank'` or `'non_decreasing'`).",
            """
assert verify_ranking_trace([10, 5, 2, 0]) == {"terminates": True, "first_violation_index": None, "reason": None}
assert verify_ranking_trace([5, 5, 1]) == {"terminates": False, "first_violation_index": 1, "reason": "non_decreasing"}
assert verify_ranking_trace([3, 1, -1]) == {"terminates": False, "first_violation_index": 2, "reason": "negative_rank"}
assert verify_ranking_trace([]) == {"terminates": True, "first_violation_index": None, "reason": None}
""",
            """
def verify_ranking_trace(ranks: list[int]) -> dict:
    for i, r in enumerate(ranks):
        if r < 0:
            return {"terminates": False, "first_violation_index": i, "reason": "negative_rank"}
        if i > 0 and r >= ranks[i - 1]:
            return {"terminates": False, "first_violation_index": i, "reason": "non_decreasing"}
    return {"terminates": True, "first_violation_index": None, "reason": None}
""",
            """
def verify_ranking_trace(ranks: list[int]) -> dict:
    # BUG: allows equal consecutive ranks (> instead of >=)
    for i, r in enumerate(ranks):
        if r < 0:
            return {"terminates": False, "first_violation_index": i, "reason": "negative_rank"}
        if i > 0 and r > ranks[i - 1]:
            return {"terminates": False, "first_violation_index": i, "reason": "non_decreasing"}
    return {"terminates": True, "first_violation_index": None, "reason": None}
""",
            0.40,
        ),
        _py_task(
            "holdout_b_fm_11",
            tr,
            "Congruence closure over unary function equalities",
            "Write `congruence_closure_entails(equalities: list[tuple[str, str]], applications: list[tuple[str, str, str]], query: tuple[str, str]) -> bool` where `applications` contains `(result_term, fn_name, arg_term)` meaning `result_term = fn_name(arg_term)`. Propagate equivalence and congruence `a == b => f(a) == f(b)` to fixpoint and check if `query[0] == query[1]`.",
            """
assert congruence_closure_entails([("a", "b")], [("fa", "f", "a"), ("fb", "f", "b"), ("gfa", "g", "fa"), ("gfb", "g", "fb")], ("gfa", "gfb")) is True
assert congruence_closure_entails([("a", "b")], [("fa", "f", "a"), ("hb", "h", "b")], ("fa", "hb")) is False
assert congruence_closure_entails([], [("fa", "f", "a")], ("a", "a")) is True
""",
            """
def congruence_closure_entails(equalities: list[tuple[str, str]], applications: list[tuple[str, str, str]], query: tuple[str, str]) -> bool:
    parent: dict[str, str] = {}
    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(x: str, y: str) -> bool:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry
            return True
        return False
    for a, b in equalities:
        union(a, b)
    for res, _, arg in applications:
        find(res)
        find(arg)
    changed = True
    while changed:
        changed = False
        seen: dict[tuple[str, str], str] = {}
        for res, fn, arg in applications:
            key = (fn, find(arg))
            if key in seen:
                if union(res, seen[key]):
                    changed = True
            else:
                seen[key] = res
    return find(query[0]) == find(query[1])
""",
            """
def congruence_closure_entails(equalities: list[tuple[str, str]], applications: list[tuple[str, str, str]], query: tuple[str, str]) -> bool:
    # BUG: only does plain union-find without congruence propagation
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x: x = parent[x]
        return x
    for a, b in equalities:
        parent[find(a)] = find(b)
    return find(query[0]) == find(query[1])
""",
            0.65,
        ),
        _py_task(
            "holdout_b_fm_12",
            tr,
            "Complete solution set of linear congruence a*x == b (mod m)",
            "Write `solve_linear_congruence(a: int, b: int, m: int) -> list[int]` returning all distinct solutions `x in [0, m - 1]` to `a * x ≡ b (mod m)` in sorted order, or `[]` if unsolvable. Raise `ValueError` if `m <= 0`.",
            """
assert solve_linear_congruence(4, 2, 6) == [2, 5]
assert solve_linear_congruence(3, 1, 6) == []
assert solve_linear_congruence(0, 0, 4) == [0, 1, 2, 3]
assert solve_linear_congruence(-2, 4, 6) == [1, 4]
try:
    solve_linear_congruence(1, 1, 0)
    assert False
except ValueError:
    pass
""",
            """
import math
def solve_linear_congruence(a: int, b: int, m: int) -> list[int]:
    if m <= 0:
        raise ValueError("modulus must be positive")
    a %= m
    b %= m
    g = math.gcd(a, m)
    if b % g != 0:
        return []
    a1, b1, m1 = a // g, b // g, m // g
    if m1 == 1:
        x0 = 0
    else:
        x0 = (b1 * pow(a1, -1, m1)) % m1
    return sorted((x0 + k * m1) % m for k in range(g))
""",
            """
import math
def solve_linear_congruence(a: int, b: int, m: int) -> list[int]:
    if m <= 0: raise ValueError("modulus")
    g = math.gcd(a % m, m)
    if (b % m) % g != 0: return []
    # BUG: returns only one solution instead of all g solutions modulo m
    x0 = ((b // g) * pow((a // g) % (m // g), -1, m // g)) % (m // g) if m // g > 1 else 0
    return [x0]
""",
            0.55,
        ),
        _py_task(
            "holdout_b_fm_13",
            tr,
            "Finite-trace LTL safety/liveness/until evaluator",
            "Write `eval_ltl_finite(trace: list[set[str]], formula: tuple) -> bool` supporting `('atom', p)`, `('not', f)`, `('and', f1, f2)`, `('always', f)`, `('eventually', f)`, and `('until', f1, f2)` over a non-empty finite trace (return `False` for empty trace).",
            """
tr = [{"a"}, {"a"}, {"b"}]
assert eval_ltl_finite(tr, ("until", ("atom", "a"), ("atom", "b"))) is True
assert eval_ltl_finite(tr, ("always", ("atom", "a"))) is False
assert eval_ltl_finite(tr, ("eventually", ("atom", "b"))) is True
assert eval_ltl_finite([{"a"}, {"a"}], ("until", ("atom", "a"), ("atom", "b"))) is False
assert eval_ltl_finite([], ("eventually", ("atom", "a"))) is False
""",
            """
def eval_ltl_finite(trace: list[set[str]], formula: tuple) -> bool:
    if not trace:
        return False
    def holds(i: int, f: tuple) -> bool:
        kind = f[0]
        if kind == "atom":
            return f[1] in trace[i]
        if kind == "not":
            return not holds(i, f[1])
        if kind == "and":
            return holds(i, f[1]) and holds(i, f[2])
        if kind == "always":
            return all(holds(j, f[1]) for j in range(i, len(trace)))
        if kind == "eventually":
            return any(holds(j, f[1]) for j in range(i, len(trace)))
        if kind == "until":
            for j in range(i, len(trace)):
                if holds(j, f[2]):
                    return True
                if not holds(j, f[1]):
                    return False
            return False
        raise ValueError(f"unknown LTL operator {kind}")
    return holds(0, formula)
""",
            """
def eval_ltl_finite(trace: list[set[str]], formula: tuple) -> bool:
    if not trace:
        return False
    # BUG: weak until (returns True even if f2 never holds!)
    if formula[0] == "until":
        return all((formula[1][1] in s) or (formula[2][1] in s) for s in trace)
    return True
""",
            0.60,
        ),
        _py_task(
            "holdout_b_fm_14",
            tr,
            "64-bit unsigned bitvector popcount, parity, and power-of-two checker",
            "Write `analyze_u64_bitvector(x: int) -> dict` for `0 <= x < 2**64` returning `{'popcount': int, 'even_parity': bool, 'is_power_of_two': bool, 'leading_zeros': int}`. Raise `ValueError` if out of u64 range.",
            """
assert analyze_u64_bitvector(0) == {"popcount": 0, "even_parity": True, "is_power_of_two": False, "leading_zeros": 64}
assert analyze_u64_bitvector(1) == {"popcount": 1, "even_parity": False, "is_power_of_two": True, "leading_zeros": 63}
assert analyze_u64_bitvector((1 << 63) | 1) == {"popcount": 2, "even_parity": True, "is_power_of_two": False, "leading_zeros": 0}
try:
    analyze_u64_bitvector(-1)
    assert False
except ValueError:
    pass
""",
            """
def analyze_u64_bitvector(x: int) -> dict:
    if isinstance(x, bool) or not isinstance(x, int) or not (0 <= x < (1 << 64)):
        raise ValueError("not a u64")
    pop = x.bit_count()
    return {
        "popcount": pop,
        "even_parity": (pop % 2 == 0),
        "is_power_of_two": (x > 0 and (x & (x - 1)) == 0),
        "leading_zeros": 64 - x.bit_length(),
    }
""",
            """
def analyze_u64_bitvector(x: int) -> dict:
    pop = x.bit_count()
    # BUG: classifies 0 as power of two!
    return {
        "popcount": pop,
        "even_parity": (pop % 2 == 0),
        "is_power_of_two": ((x & (x - 1)) == 0),
        "leading_zeros": 64 - x.bit_length(),
    }
""",
            0.40,
        ),
        _py_task(
            "holdout_b_fm_15",
            tr,
            "Petri net bounded reachability and deadlock detector",
            "Write `petri_net_reachable_deadlocks(initial_marking: dict[str, int], transitions: list[dict], max_states: int = 200) -> dict` where each transition has `{'pre': {place: n}, 'post': {place: n}}`. Explore reachable markings via BFS up to `max_states` and return `{'reachable_count': int, 'has_deadlock': bool, 'deadlock_markings': int}`.",
            """
r1 = petri_net_reachable_deadlocks({"p0": 1, "p1": 0}, [{"pre": {"p0": 1}, "post": {"p1": 1}}])
assert r1 == {"reachable_count": 2, "has_deadlock": True, "deadlock_markings": 1}
r2 = petri_net_reachable_deadlocks({"p0": 1, "p1": 0}, [{"pre": {"p0": 1}, "post": {"p1": 1}}, {"pre": {"p1": 1}, "post": {"p0": 1}}])
assert r2 == {"reachable_count": 2, "has_deadlock": False, "deadlock_markings": 0}
""",
            """
from collections import deque
def petri_net_reachable_deadlocks(initial_marking: dict[str, int], transitions: list[dict], max_states: int = 200) -> dict:
    places = sorted(
        set(initial_marking.keys())
        | {p for t in transitions for p in t.get("pre", {})}
        | {p for t in transitions for p in t.get("post", {})}
    )
    init = tuple(int(initial_marking.get(p, 0)) for p in places)
    seen = {init}
    q = deque([init])
    deadlocks = 0
    while q:
        cur = q.popleft()
        m = dict(zip(places, cur))
        fired_any = False
        for t in transitions:
            pre = t.get("pre") or {}
            post = t.get("post") or {}
            if all(m[p] >= int(req) for p, req in pre.items()):
                fired_any = True
                nxt_map = dict(m)
                for p, req in pre.items():
                    nxt_map[p] -= int(req)
                for p, add in post.items():
                    nxt_map[p] += int(add)
                nxt = tuple(nxt_map[p] for p in places)
                if nxt not in seen and len(seen) < max_states:
                    seen.add(nxt)
                    q.append(nxt)
        if not fired_any:
            deadlocks += 1
    return {
        "reachable_count": len(seen),
        "has_deadlock": deadlocks > 0,
        "deadlock_markings": deadlocks,
    }
""",
            """
def petri_net_reachable_deadlocks(initial_marking: dict[str, int], transitions: list[dict], max_states: int = 200) -> dict:
    # BUG: never explores beyond initial marking
    return {"reachable_count": 1, "has_deadlock": False, "deadlock_markings": 0}
""",
            0.60,
        ),
        _py_task(
            "holdout_b_fm_16",
            tr,
            "Octagon two-variable constraint feasibility checker",
            "Write `octagon_feasible(constraints: list[tuple[int, str, int, str, int]]) -> bool` checking integer/real feasibility of octagon constraints `s1 * x + s2 * y <= c` where `s1, s2 in (-1, 1)` via doubled difference-bound matrix `(x+, x-)` Bellman-Ford negative-cycle detection.",
            """
# x + y <= 4, -x - y <= -5  =>  5 <= x + y <= 4 (unsat!)
assert octagon_feasible([(1, "x", 1, "y", 4), (-1, "x", -1, "y", -5)]) is False
# x + y <= 4, x - y <= 2, -x <= 0, -y <= 0  =>  sat (e.g. x=1, y=1)
assert octagon_feasible([(1, "x", 1, "y", 4), (1, "x", -1, "y", 2), (-1, "x", -1, "x", 0), (-1, "y", -1, "y", 0)]) is True
assert octagon_feasible([]) is True
""",
            """
def octagon_feasible(constraints: list[tuple[int, str, int, str, int]]) -> bool:
    if not constraints:
        return True
    vars_set: set[str] = set()
    for _, x, _, y, _ in constraints:
        vars_set.add(x)
        vars_set.add(y)
    nodes: list[str] = []
    for v in sorted(vars_set):
        nodes.append(f"+{v}")
        nodes.append(f"-{v}")
    # Constraint s1*x + s2*y <= c encodes:
    #   (-s2)*y - (s1)*x >= -c  =>  node(s1,x) - node(-s2,y) <= c  and  node(s2,y) - node(-s1,x) <= c
    # In shortest-path form dst <= src + c: edge(src -> dst, weight=c)
    def lit(sign: int, var: str) -> str:
        return f"+{var}" if sign > 0 else f"-{var}"
    edges: list[tuple[str, str, int]] = []
    for s1, x, s2, y, c in constraints:
        edges.append((lit(-s2, y), lit(s1, x), int(c)))
        edges.append((lit(-s1, x), lit(s2, y), int(c)))
    dist = {n: 0 for n in nodes}
    for _ in range(len(nodes) - 1):
        updated = False
        for u, v, w in edges:
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                updated = True
        if not updated:
            break
    for u, v, w in edges:
        if dist[u] + w < dist[v]:
            return False
    return True
""",
            """
def octagon_feasible(constraints: list[tuple[int, str, int, str, int]]) -> bool:
    # BUG: only detects trivial single-constraint self-contradiction
    return all(c >= -1000 for _, _, _, _, c in constraints)
""",
            0.70,
        ),
        _py_task(
            "holdout_b_fm_17",
            tr,
            "Epsilon-NFA subset-construction acceptance checker",
            "Write `enfa_accepts(start: str, accepts: set[str], transitions: dict[tuple[str, str | None], list[str]], word: str) -> bool` supporting epsilon transitions keyed by `(state, None)` (including epsilon cycles).",
            """
trans = {("q0", None): ["q1"], ("q1", None): ["q0"], ("q1", "a"): ["q2"], ("q2", "b"): ["q2"], ("q2", None): ["q3"]}
assert enfa_accepts("q0", {"q3"}, trans, "a") is True
assert enfa_accepts("q0", {"q3"}, trans, "abbb") is True
assert enfa_accepts("q0", {"q3"}, trans, "b") is False
assert enfa_accepts("q0", {"q0"}, trans, "") is True
""",
            """
def enfa_accepts(start: str, accepts: set[str], transitions: dict[tuple[str, str | None], list[str]], word: str) -> bool:
    def eps_closure(states: set[str]) -> set[str]:
        closure = set(states)
        stack = list(states)
        while stack:
            s = stack.pop()
            for nxt in transitions.get((s, None), []):
                if nxt not in closure:
                    closure.add(nxt)
                    stack.append(nxt)
        return closure
    current = eps_closure({start})
    for ch in word:
        nxt_states: set[str] = set()
        for s in current:
            nxt_states.update(transitions.get((s, ch), []))
        current = eps_closure(nxt_states)
        if not current:
            return False
    return bool(current & set(accepts))
""",
            """
def enfa_accepts(start: str, accepts: set[str], transitions: dict[tuple[str, str | None], list[str]], word: str) -> bool:
    # BUG: ignores epsilon transitions completely
    cur = {start}
    for ch in word:
        cur = {n for s in cur for n in transitions.get((s, ch), [])}
    return bool(cur & set(accepts))
""",
            0.55,
        ),
        _py_task(
            "holdout_b_fm_18",
            tr,
            "Exact arbitrary-precision floor integer square root with proof witness",
            "Write `certified_isqrt(n: int) -> dict` for `n >= 0` returning `{'root': r, 'lower_ok': r*r <= n, 'upper_ok': (r+1)*(r+1) > n, 'exact_square': r*r == n}` using exact integer arithmetic (works for 128-bit+ integers where float `math.sqrt` loses precision). Raise `ValueError` for `n < 0`.",
            """
big = (10**20 + 7) ** 2 - 1
res = certified_isqrt(big)
assert res == {"root": 10**20 + 6, "lower_ok": True, "upper_ok": True, "exact_square": False}
assert certified_isqrt(0) == {"root": 0, "lower_ok": True, "upper_ok": True, "exact_square": True}
try:
    certified_isqrt(-4)
    assert False
except ValueError:
    pass
""",
            """
import math
def certified_isqrt(n: int) -> dict:
    if n < 0:
        raise ValueError("negative input")
    r = math.isqrt(n)
    return {
        "root": r,
        "lower_ok": r * r <= n,
        "upper_ok": (r + 1) * (r + 1) > n,
        "exact_square": r * r == n,
    }
""",
            """
import math
def certified_isqrt(n: int) -> dict:
    if n < 0: raise ValueError("negative")
    r = int(math.sqrt(n))  # BUG: float sqrt loses precision on 10**40
    return {"root": r, "lower_ok": r * r <= n, "upper_ok": (r + 1) * (r + 1) > n, "exact_square": r * r == n}
""",
            0.45,
        ),
        _py_task(
            "holdout_b_fm_19",
            tr,
            "Polynomial remainder theorem verifier over Z[x]",
            "Write `poly_divmod_monic_linear(coeffs: list[int], root: int) -> tuple[list[int], int]` dividing polynomial `coeffs[0]*x^d + ... + coeffs[d]` by `(x - root)` via synthetic division (Horner's rule), returning `(quotient_coeffs, remainder)` where `remainder == P(root)`. Raise `ValueError` if `coeffs` is empty.",
            """
# (x^2 - 5x + 6) / (x - 2) = (x - 3), rem 0
assert poly_divmod_monic_linear([1, -5, 6], 2) == ([1, -3], 0)
# (2x^3 + 3x - 5) / (x - 1) = (2x^2 + 2x + 5), rem 0
assert poly_divmod_monic_linear([2, 0, 3, -5], 1) == ([2, 2, 5], 0)
# constant polynomial [7] / (x - 3) -> quotient [], rem 7
assert poly_divmod_monic_linear([7], 3) == ([], 7)
try:
    poly_divmod_monic_linear([], 1)
    assert False
except ValueError:
    pass
""",
            """
def poly_divmod_monic_linear(coeffs: list[int], root: int) -> tuple[list[int], int]:
    if not coeffs:
        raise ValueError("empty polynomial")
    if len(coeffs) == 1:
        return ([], coeffs[0])
    q: list[int] = [coeffs[0]]
    for c in coeffs[1:-1]:
        q.append(q[-1] * root + c)
    rem = q[-1] * root + coeffs[-1]
    return (q, rem)
""",
            """
def poly_divmod_monic_linear(coeffs: list[int], root: int) -> tuple[list[int], int]:
    if not coeffs: raise ValueError("empty")
    # BUG: uses -root instead of +root in synthetic division
    q = [coeffs[0]]
    for c in coeffs[1:-1]:
        q.append(q[-1] * (-root) + c)
    rem = q[-1] * (-root) + coeffs[-1]
    return (q, rem)
""",
            0.45,
        ),
        _py_task(
            "holdout_b_fm_20",
            tr,
            "DAG linear extension validity verifier",
            "Write `verify_linear_extension(nodes: list[str], edges: list[tuple[str, str]], order: list[str]) -> bool` returning `True` iff `order` is a permutation of `nodes` (no duplicates, no missing, no extras) such that `u` appears strictly before `v` for every directed edge `(u, v)`.",
            """
assert verify_linear_extension(["a", "b", "c"], [("a", "b"), ("b", "c")], ["a", "b", "c"]) is True
assert verify_linear_extension(["a", "b", "c"], [("a", "b"), ("b", "c")], ["a", "c", "b"]) is False
assert verify_linear_extension(["a", "b"], [("a", "b")], ["a", "a", "b"]) is False
assert verify_linear_extension(["a"], [("a", "a")], ["a"]) is False
""",
            """
def verify_linear_extension(nodes: list[str], edges: list[tuple[str, str]], order: list[str]) -> bool:
    if len(order) != len(nodes) or set(order) != set(nodes) or len(set(order)) != len(order):
        return False
    pos = {n: i for i, n in enumerate(order)}
    return all(u in pos and v in pos and pos[u] < pos[v] for u, v in edges)
""",
            """
def verify_linear_extension(nodes: list[str], edges: list[tuple[str, str]], order: list[str]) -> bool:
    pos = {n: i for i, n in enumerate(order)}
    # BUG: uses <= (allows self-loops) and skips permutation check
    return all(pos.get(u, -1) <= pos.get(v, -1) for u, v in edges)
""",
            0.40,
        ),
    ]


# ===========================================================================
# Track 4: Security & Parser Hardening (20 fresh Split-C tasks)
# ===========================================================================


def _holdout_b_track4_security() -> list[GoldTask]:
    tr = "security_and_parser_hardening"
    return [
        _py_task(
            "holdout_b_sec_01",
            tr,
            "Strict RFC 1123 DNS hostname validator",
            "Write `validate_dns_hostname(host: str) -> bool` accepting valid ASCII DNS hostnames: total length 1..253, no trailing/leading dot, labels 1..63 chars of `[A-Za-z0-9-]`, no label starting/ending with `-`, no NUL/whitespace, and TLD/final label not all-digits.",
            """
assert validate_dns_hostname("api.example-1.com") is True
assert validate_dns_hostname("-bad.example.com") is False
assert validate_dns_hostname("bad-.example.com") is False
assert validate_dns_hostname("a..b.com") is False
assert validate_dns_hostname("127.0.0.1") is False
assert validate_dns_hostname("a" * 64 + ".com") is False
""",
            """
import re
def validate_dns_hostname(host: str) -> bool:
    if not isinstance(host, str) or not (1 <= len(host) <= 253):
        return False
    if host.startswith(".") or host.endswith(".") or "\\x00" in host:
        return False
    labels = host.split(".")
    lbl_re = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$")
    if any(not lbl_re.match(lb) for lb in labels):
        return False
    if labels[-1].isdigit():
        return False
    return True
""",
            """
def validate_dns_hostname(host: str) -> bool:
    # BUG: allows leading hyphens and numeric TLDs
    return bool(host) and "." in host and " " not in host
""",
            0.50,
        ),
        _py_task(
            "holdout_b_sec_02",
            tr,
            "Safe href URL scheme sanitizer against XSS",
            "Write `sanitize_href_url(url: str) -> str | None` stripping ASCII control chars/leading whitespace and returning the normalized URL ONLY if its scheme is `http`, `https`, or `mailto` (or relative path starting with `/` not `//`). Reject `javascript:`, `vbscript:`, `data:`, protocol-relative `//evil.com`, or embedded NUL/newlines.",
            """
assert sanitize_href_url("https://example.com/ok") == "https://example.com/ok"
assert sanitize_href_url("/docs/page") == "/docs/page"
assert sanitize_href_url("  JaVaScRiPt:alert(1)") is None
assert sanitize_href_url("data:text/html,<script>") is None
assert sanitize_href_url("//evil.example/x") is None
assert sanitize_href_url("https://ok.com/\\r\\nInjected") is None
""",
            """
import urllib.parse
def sanitize_href_url(url: str) -> str | None:
    if not isinstance(url, str):
        return None
    if any(ord(c) < 0x20 or ord(c) == 0x7F for c in url):
        return None
    s = url.strip()
    if not s or s.startswith("//"):
        return None
    if s.startswith("/"):
        return s
    parsed = urllib.parse.urlsplit(s)
    if parsed.scheme.lower() in {"http", "https", "mailto"}:
        return s
    return None
""",
            """
def sanitize_href_url(url: str) -> str | None:
    # BUG: case-sensitive blacklist misses JaVaScRiPt: and //evil.com
    if url.startswith("javascript:"):
        return None
    return url.strip()
""",
            0.55,
        ),
        _py_task(
            "holdout_b_sec_03",
            tr,
            "Strict canonical unpadded Base64URL decoder",
            "Write `decode_strict_base64url(token: str) -> bytes` decoding unpadded RFC 4648 Base64URL strings (`[A-Za-z0-9_-]*`) with NO `=` padding, NO whitespace, valid length (`len % 4 != 1`), and strictly zero unused trailing bits (canonical re-encode match). Raise `ValueError` on any violation.",
            """
assert decode_strict_base64url("SGVsbG8") == b"Hello"
assert decode_strict_base64url("") == b""
for bad in ("SGVsbG8=", "SGVs bG8", "A", "SGVsbG9", "SGVs+G8"):
    try:
        decode_strict_base64url(bad)
        assert False, bad
    except ValueError:
        pass
""",
            """
import base64, re
def decode_strict_base64url(token: str) -> bytes:
    if not isinstance(token, str) or not re.fullmatch(r"[A-Za-z0-9_-]*", token):
        raise ValueError("invalid base64url chars")
    if len(token) % 4 == 1:
        raise ValueError("invalid base64url length")
    pad = "=" * ((4 - len(token) % 4) % 4)
    raw = base64.urlsafe_b64decode(token + pad)
    canonical = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    if canonical != token:
        raise ValueError("non-canonical trailing bits")
    return raw
""",
            """
import base64
def decode_strict_base64url(token: str) -> bytes:
    # BUG: accepts padding, spaces, and non-canonical trailing bits
    pad = "=" * ((4 - len(token) % 4) % 4)
    return base64.urlsafe_b64decode(token + pad)
""",
            0.60,
        ),
        _py_task(
            "holdout_b_sec_04",
            tr,
            "Strict duplicate-rejecting KEY=VAL config parser",
            "Write `parse_strict_kv_config(text: str) -> dict[str, str]` parsing newline-delimited `KEY=VALUE` lines (ignoring blank lines and `#` comments). Reject duplicate keys, keys not matching `[A-Z0-9_]+`, missing `=`, or NUL/control bytes by raising `ValueError`.",
            """
assert parse_strict_kv_config("# comment\\nHOST=localhost\\nPORT=8080\\n") == {"HOST": "localhost", "PORT": "8080"}
for bad in ("A=1\\nA=2", "bad-key=1", "NO_EQUALS", "A=val\\x00x"):
    try:
        parse_strict_kv_config(bad)
        assert False, bad
    except ValueError:
        pass
""",
            """
import re
def parse_strict_kv_config(text: str) -> dict[str, str]:
    if "\\x00" in text:
        raise ValueError("NUL byte")
    out: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError("missing '='")
        k, v = line.split("=", 1)
        k = k.strip()
        if not re.fullmatch(r"[A-Z0-9_]+", k):
            raise ValueError(f"invalid key {k!r}")
        if k in out:
            raise ValueError(f"duplicate key {k!r}")
        v = v.strip()
        if any(ord(c) < 0x20 or ord(c) == 0x7F for c in v):
            raise ValueError("control char in value")
        out[k] = v
    return out
""",
            """
def parse_strict_kv_config(text: str) -> dict[str, str]:
    # BUG: silently overwrites duplicate keys and skips key regex/NUL validation
    out = {}
    for line in text.splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out
""",
            0.50,
        ),
        _py_task(
            "holdout_b_sec_05",
            tr,
            "Injection-proof literal double-brace template interpolator",
            "Write `render_safe_template(template: str, ctx: dict[str, str]) -> str` replacing ONLY `{{identifier}}` placeholders matching `[A-Za-z_][A-Za-z0-9_]*` from `ctx` WITHOUT interpreting Python format specs, attribute traversal (`{{a.__class__}}`), or re-interpolating values from `ctx`. Raise `ValueError` on invalid placeholder syntax or missing keys.",
            """
assert render_safe_template("Hi {{user}}!", {"user": "Alice"}) == "Hi Alice!"
assert render_safe_template("Val={{x}}", {"x": "{{y}}", "y": "SECRET"}) == "Val={{y}}"
for bad in ("{{user.__class__}}", "{{missing}}", "{{0bad}}"):
    try:
        render_safe_template(bad, {"user": "ok"})
        assert False, bad
    except ValueError:
        pass
""",
            """
import re
def render_safe_template(template: str, ctx: dict[str, str]) -> str:
    def repl(m: re.Match[str]) -> str:
        inner = m.group(1).strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", inner):
            raise ValueError(f"unsafe placeholder {inner!r}")
        if inner not in ctx:
            raise ValueError(f"missing key {inner!r}")
        return str(ctx[inner])
    return re.sub(r"\\{\\{(.*?)\\}\\}", repl, template)
""",
            """
def render_safe_template(template: str, ctx: dict[str, str]) -> str:
    # BUG: uses str.format which allows attribute traversal and misses double-brace safety
    return template.replace("{{", "{").replace("}}", "}").format(**ctx)
""",
            0.55,
        ),
        _py_task(
            "holdout_b_sec_06",
            tr,
            "Strict MIME Content-Type parser blocking header injection",
            "Write `parse_strict_content_type(header: str) -> tuple[str, dict[str, str]]` returning `(lowercased_type_slash_subtype, params_dict)`. Reject control characters/CRLF/NUL, malformed media types, or duplicate parameter names with `ValueError`.",
            """
assert parse_strict_content_type("Application/JSON; charset=utf-8") == ("application/json", {"charset": "utf-8"})
assert parse_strict_content_type("text/plain") == ("text/plain", {})
for bad in ("text/plain\\r\\nX-Evil: 1", "text/plain; a=1; a=2", "invalidtype", "text/plain; badparam"):
    try:
        parse_strict_content_type(bad)
        assert False, bad
    except ValueError:
        pass
""",
            """
import re
def parse_strict_content_type(header: str) -> tuple[str, dict[str, str]]:
    if not isinstance(header, str) or any(ord(c) < 0x20 or ord(c) == 0x7F for c in header):
        raise ValueError("control character in content-type")
    parts = [p.strip() for p in header.split(";")]
    media = parts[0].lower()
    if not re.fullmatch(r"[a-z0-9!#$&^_.+-]+/[a-z0-9!#$&^_.+-]+", media):
        raise ValueError("invalid media type")
    params: dict[str, str] = {}
    for p in parts[1:]:
        if not p:
            raise ValueError("empty parameter")
        if "=" not in p:
            raise ValueError("parameter missing '='")
        k, v = p.split("=", 1)
        k = k.strip().lower()
        v = v.strip().strip('"')
        if not re.fullmatch(r"[a-z0-9_-]+", k) or k in params:
            raise ValueError("invalid or duplicate parameter")
        params[k] = v
    return (media, params)
""",
            """
def parse_strict_content_type(header: str) -> tuple[str, dict[str, str]]:
    # BUG: allows CRLF and overwrites duplicate parameters
    parts = header.split(";")
    params = {}
    for p in parts[1:]:
        if "=" in p:
            k, v = p.split("=", 1)
            params[k.strip().lower()] = v.strip()
    return (parts[0].strip().lower(), params)
""",
            0.55,
        ),
        _py_task(
            "holdout_b_sec_07",
            tr,
            "Virtual chroot POSIX path normalizer",
            "Write `normalize_chroot_path(raw_path: str) -> str` normalizing a POSIX path inside a virtual root `/` so `/a/b/../c` -> `/a/c`, rejecting NUL bytes, backslashes `\\`, and any attempt to traverse above root (`/..`, `/a/../../x`) by raising `ValueError`.",
            """
assert normalize_chroot_path("/a/b/../c/./d") == "/a/c/d"
assert normalize_chroot_path("/") == "/"
for bad in ("/..", "/a/../../etc/passwd", "/a\\\\b", "/a\\x00b", "relative/path"):
    try:
        normalize_chroot_path(bad)
        assert False, bad
    except ValueError:
        pass
""",
            """
def normalize_chroot_path(raw_path: str) -> str:
    if not isinstance(raw_path, str) or not raw_path.startswith("/") or "\\x00" in raw_path or "\\\\" in raw_path:
        raise ValueError("invalid chroot path")
    stack: list[str] = []
    for seg in raw_path.split("/"):
        if seg == "" or seg == ".":
            continue
        if seg == "..":
            if not stack:
                raise ValueError("chroot escape attempted")
            stack.pop()
        else:
            stack.append(seg)
    return "/" + "/".join(stack)
""",
            """
import posixpath
def normalize_chroot_path(raw_path: str) -> str:
    # BUG: posixpath.normpath silently clamps /a/../../etc to /etc instead of raising ValueError!
    return posixpath.normpath(raw_path)
""",
            0.55,
        ),
        _py_task(
            "holdout_b_sec_08",
            tr,
            "Strict canonical lowercase UUIDv4 validator",
            "Write `is_canonical_uuid_v4(value: str) -> bool` returning `True` iff `value` is a strictly lowercase canonical RFC 4122 UUID version 4 (`xxxxxxxx-xxxx-4xxx-[89ab]xxx-xxxxxxxxxxxx`) with no surrounding whitespace or newlines.",
            """
assert is_canonical_uuid_v4("550e8400-e29b-41d4-a716-446655440000") is True
assert is_canonical_uuid_v4("550E8400-E29B-41D4-A716-446655440000") is False
assert is_canonical_uuid_v4("550e8400-e29b-11d4-a716-446655440000") is False
assert is_canonical_uuid_v4("550e8400-e29b-41d4-c716-446655440000") is False
assert is_canonical_uuid_v4("550e8400-e29b-41d4-a716-446655440000\\n") is False
""",
            """
import re
def is_canonical_uuid_v4(value: str) -> bool:
    if not isinstance(value, str):
        return False
    return re.fullmatch(
        r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\\Z",
        value,
    ) is not None
""",
            """
import re
def is_canonical_uuid_v4(value: str) -> bool:
    # BUG: uses $ which matches trailing newline and ignores version/variant nibbles
    return re.match(r"^[0-9a-fA-F-]{36}$", value) is not None
""",
            0.45,
        ),
        _py_task(
            "holdout_b_sec_09",
            tr,
            "Constant-time password policy and denylist checker",
            "Write `check_password_policy(candidate: str, denylist: list[str]) -> dict` requiring length `>= 12`, at least one uppercase, lowercase, digit, symbol, no NUL/whitespace, and NOT matching any entry in `denylist` (checked via `hmac.compare_digest` over all entries without short-circuiting). Return `{'accepted': bool, 'reasons': list[str]}`.",
            """
assert check_password_policy("Tr0ub4dor!99x", ["Password123!"]) == {"accepted": True, "reasons": []}
r1 = check_password_policy("Short1!", [])
assert r1["accepted"] is False and "too_short" in r1["reasons"]
r2 = check_password_policy("Tr0ub4dor!99x", ["Tr0ub4dor!99x"])
assert r2["accepted"] is False and "denylisted" in r2["reasons"]
r3 = check_password_policy("ValidPass12! ", [])
assert r3["accepted"] is False
""",
            """
import hmac
def check_password_policy(candidate: str, denylist: list[str]) -> dict:
    reasons: list[str] = []
    if not isinstance(candidate, str) or len(candidate) < 12:
        reasons.append("too_short")
    if any(c.isspace() or c == "\\x00" for c in candidate):
        reasons.append("invalid_whitespace_or_nul")
    if not any(c.isupper() for c in candidate):
        reasons.append("missing_upper")
    if not any(c.islower() for c in candidate):
        reasons.append("missing_lower")
    if not any(c.isdigit() for c in candidate):
        reasons.append("missing_digit")
    if not any(not c.isalnum() and not c.isspace() for c in candidate):
        reasons.append("missing_symbol")
    cand_b = candidate.encode("utf-8")
    blocked = False
    for item in denylist:
        if hmac.compare_digest(cand_b, str(item).encode("utf-8")):
            blocked = True
    if blocked:
        reasons.append("denylisted")
    return {"accepted": len(reasons) == 0, "reasons": reasons}
""",
            """
def check_password_policy(candidate: str, denylist: list[str]) -> dict:
    # BUG: ignores whitespace and denylist
    ok = len(candidate) >= 12
    return {"accepted": ok, "reasons": [] if ok else ["too_short"]}
""",
            0.50,
        ),
        _py_task(
            "holdout_b_sec_10",
            tr,
            "Anti-DoS HTTP Byte-Range header parser",
            "Write `parse_http_byte_ranges(header: str, total_size: int, max_ranges: int = 8) -> list[tuple[int, int]]` parsing `bytes=start-end,...` into inclusive `(lo, hi)` byte intervals clamped to `total_size - 1`. Reject > `max_ranges`, reversed ranges (`lo > hi`), overlapping/unsorted ranges (anti-Range-DoS), or invalid syntax with `ValueError`.",
            """
assert parse_http_byte_ranges("bytes=0-9, 20-29", 100) == [(0, 9), (20, 29)]
assert parse_http_byte_ranges("bytes=90-500", 100) == [(90, 99)]
for bad in ("bytes=5-2", "bytes=0-10, 5-15", "bytes=0-1,2-3,4-5", "items=0-5"):
    try:
        parse_http_byte_ranges(bad, 100, max_ranges=2)
        assert False, bad
    except ValueError:
        pass
""",
            """
def parse_http_byte_ranges(header: str, total_size: int, max_ranges: int = 8) -> list[tuple[int, int]]:
    if total_size <= 0 or not isinstance(header, str) or not header.startswith("bytes="):
        raise ValueError("invalid range header")
    specs = [s.strip() for s in header[len("bytes="):].split(",")]
    if not specs or len(specs) > max_ranges:
        raise ValueError("too many or empty ranges")
    out: list[tuple[int, int]] = []
    prev_end = -1
    for sp in specs:
        if "-" not in sp:
            raise ValueError("missing hyphen")
        a_str, b_str = sp.split("-", 1)
        if not a_str.isdigit() or (b_str and not b_str.isdigit()):
            raise ValueError("non-numeric bound")
        lo = int(a_str)
        hi = int(b_str) if b_str else total_size - 1
        if lo > hi or lo >= total_size:
            raise ValueError("invalid bounds")
        hi = min(hi, total_size - 1)
        if lo <= prev_end:
            raise ValueError("overlapping or unsorted ranges")
        prev_end = hi
        out.append((lo, hi))
    return out
""",
            """
def parse_http_byte_ranges(header: str, total_size: int, max_ranges: int = 8) -> list[tuple[int, int]]:
    # BUG: permits overlapping ranges and ignores max_ranges cap
    out = []
    for sp in header.replace("bytes=", "").split(","):
        a, b = sp.strip().split("-")
        out.append((int(a), min(int(b), total_size - 1)))
    return out
""",
            0.60,
        ),
        _py_task(
            "holdout_b_sec_11",
            tr,
            "Strict host:port parser blocking userinfo and scheme smuggling",
            "Write `parse_strict_host_port(addr: str) -> tuple[str, int]` accepting ONLY `hostname:port` (no `@`, `/`, `?`, `#`, whitespace, or leading-zero port), with `1 <= port <= 65535` and valid ASCII hostname/IPv4 characters. Raise `ValueError` on any smuggling attempt.",
            """
assert parse_strict_host_port("db.internal:5432") == ("db.internal", 5432)
for bad in ("user@evil.com:80", "good.com:80/path", "host:0", "host:65536", "host:080", "http://host:80"):
    try:
        parse_strict_host_port(bad)
        assert False, bad
    except ValueError:
        pass
""",
            """
import re
def parse_strict_host_port(addr: str) -> tuple[str, int]:
    if not isinstance(addr, str) or addr.count(":") != 1:
        raise ValueError("must contain single colon")
    host, port_s = addr.split(":", 1)
    if not re.fullmatch(r"[A-Za-z0-9.-]+", host) or host.startswith(".") or host.endswith(".") or ".." in host:
        raise ValueError("invalid host")
    if not re.fullmatch(r"[1-9][0-9]{0,4}", port_s):
        raise ValueError("invalid port syntax")
    port = int(port_s)
    if not (1 <= port <= 65535):
        raise ValueError("port out of range")
    return (host.lower(), port)
""",
            """
def parse_strict_host_port(addr: str) -> tuple[str, int]:
    # BUG: rsplit permits userinfo@ and scheme:// smuggling
    host, port_s = addr.rsplit(":", 1)
    return (host, int(port_s))
""",
            0.50,
        ),
        _py_task(
            "holdout_b_sec_12",
            tr,
            "Bidi-and-control-char safe Markdown link filter",
            "Write `extract_safe_markdown_links(md: str) -> list[tuple[str, str]]` extracting `[label](url)` pairs where `url` uses `http://` or `https://`, contains no whitespace/control chars, and contains no Unicode Bidi override characters (`U+202A..U+202E`, `U+2066..U+2069`). Unsafe links are silently omitted.",
            """
md = "[ok](https://safe.example/x) [xss](javascript:alert(1)) [bidi](https://safe.example/\\u202eevil)"
assert extract_safe_markdown_links(md) == [("ok", "https://safe.example/x")]
assert extract_safe_markdown_links("[a](http://a.test/1) and [b](https://b.test/2)") == [("a", "http://a.test/1"), ("b", "https://b.test/2")]
""",
            """
import re
def extract_safe_markdown_links(md: str) -> list[tuple[str, str]]:
    bidi = {chr(c) for c in range(0x202A, 0x202F)} | {chr(c) for c in range(0x2066, 0x206A)}
    out: list[tuple[str, str]] = []
    for label, url in re.findall(r"\\[([^\\]]+)\\]\\(([^)]+)\\)", md):
        if any(ord(c) < 0x20 or ord(c) == 0x7F or c.isspace() or c in bidi for c in url):
            continue
        low = url.lower()
        if low.startswith("http://") or low.startswith("https://"):
            out.append((label, url))
    return out
""",
            """
import re
def extract_safe_markdown_links(md: str) -> list[tuple[str, str]]:
    # BUG: allows bidi override characters in URLs
    return [(l, u) for l, u in re.findall(r"\\[([^\\]]+)\\]\\(([^)]+)\\)", md) if u.startswith("http")]
""",
            0.50,
        ),
        _py_task(
            "holdout_b_sec_13",
            tr,
            "Depth-and-token-bounded S-expression parser",
            "Write `parse_bounded_sexpr(src: str, max_depth: int = 16, max_tokens: int = 256) -> list | str` parsing a single S-expression with parentheses and atom tokens. Raise `ValueError` if nesting exceeds `max_depth`, token count exceeds `max_tokens`, parens are unbalanced, or trailing tokens exist.",
            """
assert parse_bounded_sexpr("(add 1 (mul 2 3))") == ["add", "1", ["mul", "2", "3"]]
assert parse_bounded_sexpr("atom") == "atom"
for bad in ("((((a))))", "(a b", "(a) (b)", ""):
    try:
        parse_bounded_sexpr(bad, max_depth=3, max_tokens=20)
        assert False, bad
    except ValueError:
        pass
""",
            """
import re
def parse_bounded_sexpr(src: str, max_depth: int = 16, max_tokens: int = 256):
    tokens = re.findall(r"\\(|\\)|[^\\s()]+", src)
    if not tokens or len(tokens) > max_tokens:
        raise ValueError("empty or too many tokens")
    pos = 0
    def parse_one(depth: int):
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError("unexpected EOF")
        tok = tokens[pos]
        if tok == "(":
            if depth + 1 > max_depth:
                raise ValueError("max depth exceeded")
            pos += 1
            items = []
            while pos < len(tokens) and tokens[pos] != ")":
                items.append(parse_one(depth + 1))
            if pos >= len(tokens) or tokens[pos] != ")":
                raise ValueError("unclosed paren")
            pos += 1
            return items
        if tok == ")":
            raise ValueError("unexpected ')'")
        pos += 1
        return tok
    res = parse_one(0)
    if pos != len(tokens):
        raise ValueError("trailing tokens")
    return res
""",
            """
import re
def parse_bounded_sexpr(src: str, max_depth: int = 16, max_tokens: int = 256):
    # BUG: ignores max_depth and trailing tokens
    tokens = re.findall(r"\\(|\\)|[^\\s()]+", src)
    if not tokens: raise ValueError("empty")
    return tokens[0]
""",
            0.55,
        ),
        _py_task(
            "holdout_b_sec_14",
            tr,
            "Hardened Set-Cookie security attribute auditor",
            "Write `audit_set_cookie_header(header: str) -> dict` auditing a `Set-Cookie` value for `no_crlf`, `has_secure`, `has_httponly`, and `valid_samesite` (`Strict` or `Lax`, case-insensitive). Return `{'hardened': bool, 'no_crlf': bool, 'has_secure': bool, 'has_httponly': bool, 'valid_samesite': bool}`.",
            """
assert audit_set_cookie_header("sid=abc; Secure; HttpOnly; SameSite=Strict")["hardened"] is True
assert audit_set_cookie_header("sid=abc; Secure; HttpOnly; SameSite=None")["hardened"] is False
assert audit_set_cookie_header("sid=abc; HttpOnly; SameSite=Lax")["hardened"] is False
assert audit_set_cookie_header("sid=abc\\r\\nX:1; Secure; HttpOnly; SameSite=Strict")["hardened"] is False
""",
            """
def audit_set_cookie_header(header: str) -> dict:
    no_crlf = isinstance(header, str) and not any(ord(c) < 0x20 or ord(c) == 0x7F for c in header)
    parts = [p.strip() for p in header.split(";")] if isinstance(header, str) else []
    attrs = parts[1:]
    has_secure = any(a.lower() == "secure" for a in attrs)
    has_httponly = any(a.lower() == "httponly" for a in attrs)
    valid_samesite = False
    for a in attrs:
        if "=" in a:
            k, v = a.split("=", 1)
            if k.strip().lower() == "samesite" and v.strip().lower() in {"strict", "lax"}:
                valid_samesite = True
    return {
        "hardened": no_crlf and has_secure and has_httponly and valid_samesite,
        "no_crlf": no_crlf,
        "has_secure": has_secure,
        "has_httponly": has_httponly,
        "valid_samesite": valid_samesite,
    }
""",
            """
def audit_set_cookie_header(header: str) -> dict:
    # BUG: substring check accepts SameSite=None and ignores CRLF
    ok = "Secure" in header and "HttpOnly" in header and "SameSite=" in header
    return {"hardened": ok, "no_crlf": True, "has_secure": True, "has_httponly": True, "valid_samesite": True}
""",
            0.45,
        ),
        _py_task(
            "holdout_b_sec_15",
            tr,
            "Strict SQL ORDER BY allowlist builder",
            "Write `build_safe_order_by(clauses: list[tuple[str, str]], allowed_columns: set[str]) -> str` returning `'ORDER BY col1 ASC, col2 DESC'` ONLY if every column is in `allowed_columns` (matching `[a-z_][a-z0-9_]*`) and direction is strictly `'ASC'` or `'DESC'` (case-insensitive). Raise `ValueError` on empty clauses or any disallowed column/direction.",
            """
assert build_safe_order_by([("created_at", "desc"), ("id", "ASC")], {"created_at", "id"}) == "ORDER BY created_at DESC, id ASC"
for bad in ([("id; DROP TABLE users", "ASC")], [("id", "ASC; --")], [("secret", "ASC")], []):
    try:
        build_safe_order_by(bad, {"id"})
        assert False, bad
    except ValueError:
        pass
""",
            """
import re
def build_safe_order_by(clauses: list[tuple[str, str]], allowed_columns: set[str]) -> str:
    if not clauses:
        raise ValueError("empty clauses")
    rendered: list[str] = []
    for col, direction in clauses:
        if col not in allowed_columns or not re.fullmatch(r"[a-z_][a-z0-9_]*", col):
            raise ValueError(f"disallowed column {col!r}")
        d = str(direction).strip().upper()
        if d not in {"ASC", "DESC"}:
            raise ValueError(f"invalid direction {direction!r}")
        rendered.append(f"{col} {d}")
    return "ORDER BY " + ", ".join(rendered)
""",
            """
def build_safe_order_by(clauses: list[tuple[str, str]], allowed_columns: set[str]) -> str:
    # BUG: trusts direction without allowlist check
    return "ORDER BY " + ", ".join(f"{c} {d.upper()}" for c, d in clauses if c in allowed_columns)
""",
            0.45,
        ),
        _py_task(
            "holdout_b_sec_16",
            tr,
            "Strict ISO-8601 calendar date validator with leap-year rules",
            "Write `validate_iso_date(date_str: str) -> tuple[int, int, int]` parsing exact `YYYY-MM-DD` (4-digit year `0001..9999`, 2-digit month, 2-digit day) with exact Gregorian leap-year rules. Raise `ValueError` on trailing chars, missing leading zeros, or invalid dates like `2025-02-29`.",
            """
assert validate_iso_date("2024-02-29") == (2024, 2, 29)
assert validate_iso_date("2000-02-29") == (2000, 2, 29)
for bad in ("2025-02-29", "1900-02-29", "2024-2-9", "2024-02-29\\n", "2024-13-01"):
    try:
        validate_iso_date(bad)
        assert False, bad
    except ValueError:
        pass
""",
            """
import re
def validate_iso_date(date_str: str) -> tuple[int, int, int]:
    if not isinstance(date_str, str) or re.fullmatch(r"\\d{4}-\\d{2}-\\d{2}\\Z", date_str) is None:
        raise ValueError("invalid format")
    y, m, d = int(date_str[0:4]), int(date_str[5:7]), int(date_str[8:10])
    if y < 1 or not (1 <= m <= 12):
        raise ValueError("invalid year/month")
    leap = (y % 4 == 0 and y % 100 != 0) or (y % 400 == 0)
    mdays = [31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][m - 1]
    if not (1 <= d <= mdays):
        raise ValueError("invalid day")
    return (y, m, d)
""",
            """
def validate_iso_date(date_str: str) -> tuple[int, int, int]:
    y, m, d = map(int, date_str.split("-"))
    # BUG: treats every divisible-by-4 year (including 1900) as leap and skips exact format check
    mdays = 29 if (m == 2 and y % 4 == 0) else 31
    if not (1 <= m <= 12 and 1 <= d <= mdays):
        raise ValueError("bad")
    return (y, m, d)
""",
            0.45,
        ),
        _py_task(
            "holdout_b_sec_17",
            tr,
            "Constant-time canonical lowercase SHA-256 hex comparator",
            "Write `verify_sha256_hex_equal(actual: str, expected: str) -> bool` returning `True` iff BOTH strings are valid 64-character lowercase hex digests and equal under `hmac.compare_digest`.",
            """
h = "a" * 64
assert verify_sha256_hex_equal(h, h) is True
assert verify_sha256_hex_equal(h.upper(), h.upper()) is False
assert verify_sha256_hex_equal("g" * 64, "g" * 64) is False
assert verify_sha256_hex_equal("a" * 63, "a" * 63) is False
""",
            """
import hmac, re
def verify_sha256_hex_equal(actual: str, expected: str) -> bool:
    if not isinstance(actual, str) or not isinstance(expected, str):
        return False
    pat = re.compile(r"[0-9a-f]{64}\\Z")
    if pat.fullmatch(actual) is None or pat.fullmatch(expected) is None:
        return False
    return hmac.compare_digest(actual.encode("ascii"), expected.encode("ascii"))
""",
            """
def verify_sha256_hex_equal(actual: str, expected: str) -> bool:
    # BUG: allows uppercase and non-hex strings
    return len(actual) == 64 and actual == expected
""",
            0.40,
        ),
        _py_task(
            "holdout_b_sec_18",
            tr,
            "Strict CORS Origin exact allowlist guard",
            "Write `is_allowed_cors_origin(origin: str, allowed_origins: set[str]) -> bool` performing exact scheme + lowercase host + explicit/default port matching against `allowed_origins`. Reject `'null'`, trailing paths/slashes, subdomain/suffix spoofing (`https://evil-example.com`, `https://example.com.evil.net`), and credentialed origins.",
            """
allow = {"https://app.example.com", "http://localhost:3000"}
assert is_allowed_cors_origin("https://app.example.com", allow) is True
assert is_allowed_cors_origin("https://app.example.com:443", allow) is True
assert is_allowed_cors_origin("https://app.example.com.evil.com", allow) is False
assert is_allowed_cors_origin("https://evil-app.example.com", allow) is False
assert is_allowed_cors_origin("null", allow) is False
assert is_allowed_cors_origin("https://app.example.com/path", allow) is False
""",
            """
import urllib.parse
def is_allowed_cors_origin(origin: str, allowed_origins: set[str]) -> bool:
    def canon(raw: str) -> tuple[str, str, int] | None:
        if not isinstance(raw, str) or raw == "null" or any(c.isspace() for c in raw):
            return None
        p = urllib.parse.urlsplit(raw)
        if p.scheme not in {"http", "https"} or not p.hostname or p.username or p.password:
            return None
        if p.path or p.query or p.fragment:
            return None
        port = p.port if p.port is not None else (443 if p.scheme == "https" else 80)
        return (p.scheme.lower(), p.hostname.lower(), int(port))
    c_origin = canon(origin)
    if c_origin is None:
        return False
    allowed_canon = {canon(a) for a in allowed_origins}
    allowed_canon.discard(None)
    return c_origin in allowed_canon
""",
            """
def is_allowed_cors_origin(origin: str, allowed_origins: set[str]) -> bool:
    # BUG: prefix check allows https://app.example.com.evil.com!
    return any(origin.startswith(a) for a in allowed_origins)
""",
            0.55,
        ),
        _py_task(
            "holdout_b_sec_19",
            tr,
            "Bounded PEM block envelope validator",
            "Write `extract_single_pem_body(pem_text: str, expected_label: str, max_bytes: int = 8192) -> bytes` validating a single strict `-----BEGIN {label}-----` ... `-----END {label}-----` envelope with no leading/trailing garbage, valid Base64 body, and decoded byte length `<= max_bytes`. Raise `ValueError` otherwise.",
            """
import base64
b64 = base64.b64encode(b"hello-cert").decode()
pem = f"-----BEGIN CERTIFICATE-----\\n{b64}\\n-----END CERTIFICATE-----\\n"
assert extract_single_pem_body(pem, "CERTIFICATE") == b"hello-cert"
for bad in (
    f"junk\\n{pem}",
    f"-----BEGIN PUBLIC KEY-----\\n{b64}\\n-----END PUBLIC KEY-----",
    f"{pem}{pem}",
):
    try:
        extract_single_pem_body(bad, "CERTIFICATE")
        assert False
    except ValueError:
        pass
""",
            """
import base64, binascii
def extract_single_pem_body(pem_text: str, expected_label: str, max_bytes: int = 8192) -> bytes:
    if not isinstance(pem_text, str) or len(pem_text.encode("utf-8")) > max_bytes * 2 + 256:
        raise ValueError("pem too large")
    lines = [ln.rstrip("\\r") for ln in pem_text.strip("\\r\\n").split("\\n")]
    begin = f"-----BEGIN {expected_label}-----"
    end = f"-----END {expected_label}-----"
    if len(lines) < 3 or lines[0] != begin or lines[-1] != end:
        raise ValueError("invalid PEM envelope")
    body_lines = lines[1:-1]
    if any(ln.startswith("-----") or not ln for ln in body_lines):
        raise ValueError("nested or malformed PEM body")
    try:
        raw = base64.b64decode("".join(body_lines), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("invalid base64 body") from exc
    if len(raw) > max_bytes:
        raise ValueError("decoded PEM exceeds max_bytes")
    return raw
""",
            """
import base64
def extract_single_pem_body(pem_text: str, expected_label: str, max_bytes: int = 8192) -> bytes:
    # BUG: ignores label mismatch and multiple blocks
    body = "".join(ln for ln in pem_text.splitlines() if not ln.startswith("-----"))
    return base64.b64decode(body)
""",
            0.55,
        ),
        _py_task(
            "holdout_b_sec_20",
            tr,
            "HTTP parameter-pollution-proof query string parser",
            "Write `parse_unique_query_params(qs: str, max_params: int = 32) -> dict[str, str]` parsing `k=v&...` (optional leading `?`) via strict URL-decoding, rejecting duplicate keys (HTTP Parameter Pollution), empty keys, NUL bytes, or `> max_params` pairs with `ValueError`.",
            """
assert parse_unique_query_params("?a=1&b=hello%20world") == {"a": "1", "b": "hello world"}
assert parse_unique_query_params("") == {}
for bad in ("a=1&a=2", "=val", "a=1&b=2&c=3", "a=%00"):
    try:
        parse_unique_query_params(bad, max_params=2)
        assert False, bad
    except ValueError:
        pass
""",
            """
import urllib.parse
def parse_unique_query_params(qs: str, max_params: int = 32) -> dict[str, str]:
    if not isinstance(qs, str):
        raise ValueError("qs must be str")
    s = qs[1:] if qs.startswith("?") else qs
    if not s:
        return {}
    pairs = s.split("&")
    if len(pairs) > max_params:
        raise ValueError("too many query parameters")
    out: dict[str, str] = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError("missing '='")
        rk, rv = pair.split("=", 1)
        k = urllib.parse.unquote_plus(rk)
        v = urllib.parse.unquote_plus(rv)
        if not k or "\\x00" in k or "\\x00" in v:
            raise ValueError("empty key or NUL byte")
        if k in out:
            raise ValueError(f"duplicate parameter {k!r}")
        out[k] = v
    return out
""",
            """
import urllib.parse
def parse_unique_query_params(qs: str, max_params: int = 32) -> dict[str, str]:
    # BUG: silently overwrites duplicate keys and skips max_params / NUL check
    return dict(urllib.parse.parse_qsl(qs.lstrip("?")))
""",
            0.50,
        ),
    ]


# ===========================================================================
# Track 5: Concurrency & Systems Protocols (20 fresh Split-C tasks)
# ===========================================================================


def _holdout_b_track5_systems() -> list[GoldTask]:
    tr = "concurrency_and_systems_protocols"
    return [
        _py_task(
            "holdout_b_sys_01",
            tr,
            "Writer-priority read-write lock fairness simulator",
            "Write `simulate_rwlock_writer_priority(ops: list[tuple[str, str]]) -> list[str]` where ops are `('read_req', id)`, `('write_req', id)`, `('read_rel', id)`, `('write_rel', id)`. When a writer is active or waiting, new readers MUST wait (preventing writer starvation). Return the list of IDs in the exact order they are granted access.",
            """
ops = [
    ("read_req", "r1"),
    ("write_req", "w1"),
    ("read_req", "r2"),
    ("read_rel", "r1"),
    ("write_rel", "w1"),
]
assert simulate_rwlock_writer_priority(ops) == ["r1", "w1", "r2"]
ops2 = [("read_req", "r1"), ("read_req", "r2"), ("read_rel", "r1"), ("read_rel", "r2")]
assert simulate_rwlock_writer_priority(ops2) == ["r1", "r2"]
""",
            """
from collections import deque
def simulate_rwlock_writer_priority(ops: list[tuple[str, str]]) -> list[str]:
    active_readers: set[str] = set()
    active_writer: str | None = None
    waiting_writers: deque[str] = deque()
    waiting_readers: deque[str] = deque()
    granted: list[str] = []

    def wake() -> None:
        nonlocal active_writer
        if active_writer is None and not active_readers and waiting_writers:
            active_writer = waiting_writers.popleft()
            granted.append(active_writer)
            return
        if active_writer is None and not waiting_writers:
            while waiting_readers:
                r = waiting_readers.popleft()
                active_readers.add(r)
                granted.append(r)

    for op, actor in ops:
        if op == "read_req":
            if active_writer is None and not waiting_writers:
                active_readers.add(actor)
                granted.append(actor)
            else:
                waiting_readers.append(actor)
        elif op == "write_req":
            if active_writer is None and not active_readers and not waiting_writers:
                active_writer = actor
                granted.append(actor)
            else:
                waiting_writers.append(actor)
        elif op == "read_rel":
            active_readers.discard(actor)
            wake()
        elif op == "write_rel":
            if active_writer == actor:
                active_writer = None
            wake()
    return granted
""",
            """
def simulate_rwlock_writer_priority(ops: list[tuple[str, str]]) -> list[str]:
    # BUG: reader-priority lets r2 jump ahead of waiting writer w1!
    active_readers = set()
    active_writer = None
    waiting_writers = []
    granted = []
    for op, actor in ops:
        if op == "read_req" and active_writer is None:
            active_readers.add(actor)
            granted.append(actor)
        elif op == "write_req":
            if active_writer is None and not active_readers:
                active_writer = actor
                granted.append(actor)
            else:
                waiting_writers.append(actor)
        elif op == "read_rel":
            active_readers.discard(actor)
            if not active_readers and waiting_writers and active_writer is None:
                active_writer = waiting_writers.pop(0)
                granted.append(active_writer)
        elif op == "write_rel":
            active_writer = None
    return granted
""",
            0.60,
        ),
        _py_task(
            "holdout_b_sys_02",
            tr,
            "Deterministic leaky-bucket traffic shaper",
            "Write `simulate_leaky_bucket(capacity: float, leak_rate: float, arrivals: list[tuple[float, float]]) -> list[bool]` where each `(timestamp, size)` drains `max(0, (t - prev_t) * leak_rate)` before checking if `level + size <= capacity` (accepting & adding `size` if so, else dropping without changing `level`). Raise `ValueError` if timestamps go backwards.",
            """
assert simulate_leaky_bucket(10.0, 2.0, [(0.0, 6.0), (1.0, 6.0), (2.0, 4.0), (6.0, 10.0), (20.0, 10.0), (20.0, 1.0)]) == [True, True, False, True, True, False]
try:
    simulate_leaky_bucket(10.0, 1.0, [(2.0, 1.0), (1.0, 1.0)])
    assert False
except ValueError:
    pass
""",
            """
def simulate_leaky_bucket(capacity: float, leak_rate: float, arrivals: list[tuple[float, float]]) -> list[bool]:
    level = 0.0
    prev_t: float | None = None
    out: list[bool] = []
    for t, size in arrivals:
        if prev_t is not None and t < prev_t:
            raise ValueError("non-monotonic timestamp")
        if prev_t is not None:
            level = max(0.0, level - (t - prev_t) * leak_rate)
        prev_t = t
        if level + size <= capacity + 1e-12:
            level += size
            out.append(True)
        else:
            out.append(False)
    return out
""",
            """
def simulate_leaky_bucket(capacity: float, leak_rate: float, arrivals: list[tuple[float, float]]) -> list[bool]:
    # BUG: forgets to clamp drained level at 0.0, giving extra phantom capacity after idle periods
    level = 0.0
    prev_t = 0.0
    out = []
    for t, size in arrivals:
        level -= (t - prev_t) * leak_rate
        prev_t = t
        if level + size <= capacity:
            level += size
            out.append(True)
        else:
            out.append(False)
    return out
""",
            0.50,
        ),
        _py_task(
            "holdout_b_sys_03",
            tr,
            "Lamport logical clock trace assigner",
            "Write `assign_lamport_clocks(events: list[dict]) -> dict[str, int]` for ordered events of kinds `{'local': pid}`, `{'send': pid, 'msg': m}`, `{'recv': pid, 'msg': m}` (each with unique `'id'`). Apply Lamport's rules (`local/send`: `C[p] += 1`; `recv`: `C[p] = max(C[p], ts[msg]) + 1`) and return `{event_id: timestamp}`.",
            """
evs = [
    {"id": "e1", "kind": "local", "pid": "A"},
    {"id": "e2", "kind": "send", "pid": "A", "msg": "m1"},
    {"id": "e3", "kind": "local", "pid": "B"},
    {"id": "e4", "kind": "recv", "pid": "B", "msg": "m1"},
    {"id": "e5", "kind": "send", "pid": "B", "msg": "m2"},
    {"id": "e6", "kind": "recv", "pid": "A", "msg": "m2"},
]
assert assign_lamport_clocks(evs) == {"e1": 1, "e2": 2, "e3": 1, "e4": 3, "e5": 4, "e6": 5}
""",
            """
def assign_lamport_clocks(events: list[dict]) -> dict[str, int]:
    clocks: dict[str, int] = {}
    msg_ts: dict[str, int] = {}
    out: dict[str, int] = {}
    for ev in events:
        pid = ev["pid"]
        kind = ev["kind"]
        cur = clocks.get(pid, 0)
        if kind == "local":
            cur += 1
        elif kind == "send":
            cur += 1
            msg_ts[ev["msg"]] = cur
        elif kind == "recv":
            sender_ts = msg_ts[ev["msg"]]
            cur = max(cur, sender_ts) + 1
        else:
            raise ValueError(f"unknown event kind {kind}")
        clocks[pid] = cur
        out[ev["id"]] = cur
    return out
""",
            """
def assign_lamport_clocks(events: list[dict]) -> dict[str, int]:
    # BUG: sets recv clock to max(cur, sender_ts) without + 1, violating causal strict inequality
    clocks = {}
    msg_ts = {}
    out = {}
    for ev in events:
        p = ev["pid"]
        c = clocks.get(p, 0)
        if ev["kind"] == "recv":
            c = max(c, msg_ts[ev["msg"]])
        else:
            c += 1
            if ev["kind"] == "send":
                msg_ts[ev["msg"]] = c
        clocks[p] = c
        out[ev["id"]] = c
    return out
""",
            0.45,
        ),
        _py_task(
            "holdout_b_sys_04",
            tr,
            "Raft AppendEntries log consistency and conflict truncation",
            "Write `raft_append_entries(log: list[dict], prev_index: int, prev_term: int, entries: list[dict]) -> tuple[bool, list[dict]]` where `log` is 1-indexed (element `i` is at index `i+1`, each `{'term': int, 'cmd': str}`). Verify `prev_index`/`prev_term` matches (`prev_index == 0` always matches); if an existing entry conflicts with a new entry (same index, different term), truncate the conflicting entry and all following before appending new entries. Never mutate input `log`.",
            """
base = [{"term": 1, "cmd": "a"}, {"term": 1, "cmd": "b"}, {"term": 2, "cmd": "c"}]
ok, new_log = raft_append_entries(base, 1, 1, [{"term": 3, "cmd": "b2"}])
assert ok is True and new_log == [{"term": 1, "cmd": "a"}, {"term": 3, "cmd": "b2"}]
assert len(base) == 3  # no mutation
ok2, log2 = raft_append_entries(base, 2, 99, [{"term": 3, "cmd": "x"}])
assert ok2 is False and log2 == base
# Idempotent duplicate entry MUST NOT truncate later matching entries!
ok3, log3 = raft_append_entries(base, 1, 1, [{"term": 1, "cmd": "b"}])
assert ok3 is True and log3 == base
""",
            """
def raft_append_entries(log: list[dict], prev_index: int, prev_term: int, entries: list[dict]) -> tuple[bool, list[dict]]:
    out = [dict(e) for e in log]
    if prev_index < 0 or prev_index > len(out):
        return (False, out)
    if prev_index > 0 and out[prev_index - 1]["term"] != prev_term:
        return (False, out)
    for offset, entry in enumerate(entries):
        idx = prev_index + offset  # 0-based position
        if idx < len(out):
            if out[idx]["term"] != entry["term"]:
                out = out[:idx]
                out.append(dict(entry))
        else:
            out.append(dict(entry))
    return (True, out)
""",
            """
def raft_append_entries(log: list[dict], prev_index: int, prev_term: int, entries: list[dict]) -> tuple[bool, list[dict]]:
    # BUG: unconditionally truncates out[:prev_index] even when duplicate entries match (violates Raft Section 5.3!)
    out = [dict(e) for e in log]
    if prev_index > len(out) or (prev_index > 0 and out[prev_index - 1]["term"] != prev_term):
        return (False, out)
    return (True, out[:prev_index] + [dict(e) for e in entries])
""",
            0.65,
        ),
        _py_task(
            "holdout_b_sys_05",
            tr,
            "Single-decree Paxos acceptor state machine",
            "Write `run_paxos_acceptor(messages: list[tuple]) -> list[dict]` processing `('prepare', ballot)` and `('accept', ballot, value)`. Acceptor promises only when `ballot > max_promised`, accepts only when `ballot >= max_promised` (updating `max_promised`, `accepted_ballot`, `accepted_value`), and returns a response dict `{'ok': bool, 'max_promised': int, 'accepted_ballot': int | None, 'accepted_value': Any}` per message.",
            """
res = run_paxos_acceptor([
    ("prepare", 1),
    ("accept", 1, "v1"),
    ("prepare", 2),
    ("accept", 1, "stale"),
    ("accept", 2, "v1"),
])
assert res[0]["ok"] is True and res[0]["accepted_value"] is None
assert res[1]["ok"] is True and res[1]["accepted_value"] == "v1"
assert res[2]["ok"] is True and res[2]["accepted_ballot"] == 1 and res[2]["accepted_value"] == "v1"
assert res[3]["ok"] is False and res[3]["accepted_value"] == "v1"
assert res[4]["ok"] is True and res[4]["accepted_ballot"] == 2
""",
            """
def run_paxos_acceptor(messages: list[tuple]) -> list[dict]:
    max_promised = 0
    acc_ballot = None
    acc_val = None
    out: list[dict] = []
    for msg in messages:
        kind = msg[0]
        ballot = int(msg[1])
        if kind == "prepare":
            ok = ballot > max_promised
            if ok:
                max_promised = ballot
        elif kind == "accept":
            ok = ballot >= max_promised
            if ok:
                max_promised = ballot
                acc_ballot = ballot
                acc_val = msg[2]
        else:
            raise ValueError(f"unknown paxos msg {kind}")
        out.append(
            {
                "ok": ok,
                "max_promised": max_promised,
                "accepted_ballot": acc_ballot,
                "accepted_value": acc_val,
            }
        )
    return out
""",
            """
def run_paxos_acceptor(messages: list[tuple]) -> list[dict]:
    # BUG: accepts stale ballot < max_promised!
    max_promised = 0
    acc_ballot = None
    acc_val = None
    out = []
    for msg in messages:
        ballot = int(msg[1])
        if msg[0] == "prepare":
            ok = ballot > max_promised
            if ok: max_promised = ballot
        else:
            ok = True
            acc_ballot = ballot
            acc_val = msg[2]
        out.append({"ok": ok, "max_promised": max_promised, "accepted_ballot": acc_ballot, "accepted_value": acc_val})
    return out
""",
            0.60,
        ),
        _py_task(
            "holdout_b_sys_06",
            tr,
            "PN-Counter CRDT state merge and exact value",
            "Write `merge_pn_counters(a: dict[str, dict[str, int]], b: dict[str, dict[str, int]]) -> tuple[dict[str, dict[str, int]], int]` where each counter has `{'p': {replica: int}, 'n': {replica: int}}`. Merge by elementwise `max` on both `'p'` and `'n'` maps and return `(merged_state, sum(p) - sum(n))`.",
            """
s1 = {"p": {"r1": 5, "r2": 2}, "n": {"r1": 1}}
s2 = {"p": {"r1": 3, "r2": 4, "r3": 1}, "n": {"r1": 2, "r2": 1}}
merged, val = merge_pn_counters(s1, s2)
assert merged == {"p": {"r1": 5, "r2": 4, "r3": 1}, "n": {"r1": 2, "r2": 1}}
assert val == 7
# Idempotency check
m2, v2 = merge_pn_counters(merged, merged)
assert m2 == merged and v2 == val
""",
            """
def merge_pn_counters(a: dict[str, dict[str, int]], b: dict[str, dict[str, int]]) -> tuple[dict[str, dict[str, int]], int]:
    merged: dict[str, dict[str, int]] = {"p": {}, "n": {}}
    for key in ("p", "n"):
        ka = a.get(key) or {}
        kb = b.get(key) or {}
        for r in set(ka.keys()) | set(kb.keys()):
            merged[key][r] = max(int(ka.get(r, 0)), int(kb.get(r, 0)))
    val = sum(merged["p"].values()) - sum(merged["n"].values())
    return (merged, val)
""",
            """
def merge_pn_counters(a: dict[str, dict[str, int]], b: dict[str, dict[str, int]]) -> tuple[dict[str, dict[str, int]], int]:
    # BUG: sums replica counts instead of taking max (violates CRDT idempotency!)
    merged = {"p": {}, "n": {}}
    for key in ("p", "n"):
        for r in set(a.get(key, {})) | set(b.get(key, {})):
            merged[key][r] = a.get(key, {}).get(r, 0) + b.get(key, {}).get(r, 0)
    return (merged, sum(merged["p"].values()) - sum(merged["n"].values()))
""",
            0.45,
        ),
        _py_task(
            "holdout_b_sys_07",
            tr,
            "SWIM-style membership suspicion state machine",
            "Write `swim_membership_eval(events: list[tuple]) -> dict[str, tuple[str, int]]` tracking `{node: (status, incarnation)}` where statuses are `'ALIVE'`, `'SUSPECT'`, `'DEAD'`. Higher incarnation always overrides; at equal incarnation precedence is `'DEAD' > 'SUSPECT' > 'ALIVE'`, and `'DEAD'` is strictly absorbing (cannot be resurrected at any incarnation).",
            """
evs = [
    ("alive", "n1", 1),
    ("suspect", "n1", 1),
    ("alive", "n1", 1),   # stale equal incarnation -> stays SUSPECT
    ("alive", "n1", 2),   # refutes suspicion with higher incarnation -> ALIVE
    ("dead", "n1", 2),
    ("alive", "n1", 99),  # DEAD is absorbing
]
assert swim_membership_eval(evs) == {"n1": ("DEAD", 2)}
assert swim_membership_eval([("alive", "n2", 1), ("suspect", "n2", 1), ("alive", "n2", 2)]) == {"n2": ("ALIVE", 2)}
""",
            """
def swim_membership_eval(events: list[tuple]) -> dict[str, tuple[str, int]]:
    rank = {"ALIVE": 0, "SUSPECT": 1, "DEAD": 2}
    state: dict[str, tuple[str, int]] = {}
    for kind, node, inc in events:
        st = str(kind).upper()
        inc_i = int(inc)
        if node not in state:
            state[node] = (st, inc_i)
            continue
        cur_st, cur_inc = state[node]
        if cur_st == "DEAD":
            continue
        if st == "DEAD":
            state[node] = ("DEAD", max(cur_inc, inc_i))
        elif inc_i > cur_inc or (inc_i == cur_inc and rank[st] > rank[cur_st]):
            state[node] = (st, inc_i)
    return state
""",
            """
def swim_membership_eval(events: list[tuple]) -> dict[str, tuple[str, int]]:
    # BUG: allows DEAD node to resurrect on higher incarnation
    state = {}
    for kind, node, inc in events:
        state[node] = (kind.upper(), int(inc))
    return state
""",
            0.55,
        ),
        _py_task(
            "holdout_b_sys_08",
            tr,
            "Checksummed write-ahead log (WAL) crash recovery replayer",
            "Write `replay_wal_records(records: list[dict]) -> dict` where each record is `{'lsn': int, 'op': 'set'|'del', 'key': str, 'val': Any, 'crc32': int}` and `crc32 = zlib.crc32(f\"{lsn}|{op}|{key}|{val}\".encode()) & 0xFFFFFFFF`. Replay strictly contiguous LSNs starting at `1` and stop immediately at the first corrupt CRC or non-contiguous LSN (torn tail), returning `{'kv': dict, 'last_valid_lsn': int, 'truncated_at': int | None}`.",
            """
import zlib
def mk(lsn, op, key, val):
    c = zlib.crc32(f"{lsn}|{op}|{key}|{val}".encode()) & 0xFFFFFFFF
    return {"lsn": lsn, "op": op, "key": key, "val": val, "crc32": c}
recs = [mk(1, "set", "a", "1"), mk(2, "set", "b", "2"), mk(3, "del", "a", ""), {**mk(4, "set", "c", "3"), "crc32": 0}, mk(5, "set", "d", "4")]
out = replay_wal_records(recs)
assert out == {"kv": {"b": "2"}, "last_valid_lsn": 3, "truncated_at": 3}
""",
            """
import zlib
def replay_wal_records(records: list[dict]) -> dict:
    kv: dict[str, object] = {}
    expected_lsn = 1
    truncated_at: int | None = None
    for idx, rec in enumerate(records):
        lsn = rec.get("lsn")
        op = rec.get("op")
        key = rec.get("key")
        val = rec.get("val")
        crc = rec.get("crc32")
        payload = f"{lsn}|{op}|{key}|{val}".encode("utf-8")
        actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
        if lsn != expected_lsn or crc != actual_crc or op not in ("set", "del"):
            truncated_at = idx
            break
        if op == "set":
            kv[str(key)] = val
        else:
            kv.pop(str(key), None)
        expected_lsn += 1
    return {"kv": kv, "last_valid_lsn": expected_lsn - 1, "truncated_at": truncated_at}
""",
            """
import zlib
def replay_wal_records(records: list[dict]) -> dict:
    # BUG: skips bad CRC record and continues replaying LSN 5 instead of truncating at torn tail
    kv = {}
    last = 0
    for rec in records:
        payload = f"{rec['lsn']}|{rec['op']}|{rec['key']}|{rec['val']}".encode()
        if (zlib.crc32(payload) & 0xFFFFFFFF) != rec["crc32"]:
            continue
        if rec["op"] == "set": kv[rec["key"]] = rec["val"]
        else: kv.pop(rec["key"], None)
        last = rec["lsn"]
    return {"kv": kv, "last_valid_lsn": last, "truncated_at": None}
""",
            0.55,
        ),
        _py_task(
            "holdout_b_sys_09",
            tr,
            "Smooth Nginx weighted round-robin load balancer",
            "Write `smooth_wrr_schedule(weights: list[tuple[str, int]], n_requests: int) -> list[str]` implementing Nginx's smooth weighted round-robin algorithm (each step adds static weight to current weight, picks highest current weight breaking ties by earlier list position, and subtracts total weight from winner). Raise `ValueError` if empty or any weight `<= 0`.",
            """
assert smooth_wrr_schedule([("a", 5), ("b", 1), ("c", 1)], 7) == ["a", "a", "b", "a", "c", "a", "a"]
assert smooth_wrr_schedule([("x", 2), ("y", 2)], 4) == ["x", "y", "x", "y"]
try:
    smooth_wrr_schedule([("a", 0)], 2)
    assert False
except ValueError:
    pass
""",
            """
def smooth_wrr_schedule(weights: list[tuple[str, int]], n_requests: int) -> list[str]:
    if not weights or any(w <= 0 for _, w in weights) or n_requests < 0:
        raise ValueError("invalid weights or request count")
    total = sum(w for _, w in weights)
    curr = [0] * len(weights)
    out: list[str] = []
    for _ in range(n_requests):
        best_i = 0
        for i, (_, w) in enumerate(weights):
            curr[i] += w
            if curr[i] > curr[best_i]:
                best_i = i
        curr[best_i] -= total
        out.append(weights[best_i][0])
    return out
""",
            """
def smooth_wrr_schedule(weights: list[tuple[str, int]], n_requests: int) -> list[str]:
    # BUG: bursty non-smooth schedule emits all 'a's consecutively
    seq = [name for name, w in weights for _ in range(w)]
    return [seq[i % len(seq)] for i in range(n_requests)]
""",
            0.55,
        ),
        _py_task(
            "holdout_b_sys_10",
            tr,
            "MVCC snapshot isolation read-visibility resolver",
            "Write `mvcc_read_key(versions: list[dict], read_ts: int, committed_txns: set[int], reader_txn: int) -> Any` where each version has `{'txn_id': int, 'commit_ts': int | None, 'value': Any, 'deleted': bool}`. A version is visible iff `(txn_id == reader_txn)` OR `(txn_id in committed_txns and commit_ts is not None and commit_ts <= read_ts)`. Return the value of the visible version with highest effective timestamp (or `None` if none visible or latest visible is deleted).",
            """
vers = [
    {"txn_id": 1, "commit_ts": 10, "value": "v1", "deleted": False},
    {"txn_id": 2, "commit_ts": 20, "value": "v2", "deleted": False},
    {"txn_id": 3, "commit_ts": 15, "value": "uncommitted", "deleted": False},
    {"txn_id": 4, "commit_ts": 25, "value": None, "deleted": True},
]
assert mvcc_read_key(vers, 15, {1, 2, 4}, reader_txn=99) == "v1"
assert mvcc_read_key(vers, 20, {1, 2, 4}, reader_txn=99) == "v2"
assert mvcc_read_key(vers, 30, {1, 2, 4}, reader_txn=99) is None
assert mvcc_read_key(vers, 15, {1, 2, 4}, reader_txn=3) == "uncommitted"
""",
            """
def mvcc_read_key(versions: list[dict], read_ts: int, committed_txns: set[int], reader_txn: int):
    best_rank = None
    best_ver = None
    for idx, v in enumerate(versions):
        tid = int(v["txn_id"])
        cts = v.get("commit_ts")
        if tid == reader_txn:
            rank = (1, cts if cts is not None else read_ts, idx)
        elif tid in committed_txns and cts is not None and int(cts) <= read_ts:
            rank = (0, int(cts), idx)
        else:
            continue
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_ver = v
    if best_ver is None or best_ver.get("deleted"):
        return None
    return best_ver.get("value")
""",
            """
def mvcc_read_key(versions: list[dict], read_ts: int, committed_txns: set[int], reader_txn: int):
    # BUG: ignores committed_txns check, allowing dirty reads of uncommitted txn 3!
    vis = [v for v in versions if (v.get("commit_ts") or 0) <= read_ts]
    if not vis: return None
    top = max(vis, key=lambda v: v.get("commit_ts") or 0)
    return None if top.get("deleted") else top.get("value")
""",
            0.60,
        ),
        _py_task(
            "holdout_b_sys_11",
            tr,
            "Chandy-Lamport channel-state snapshot recorder",
            "Write `chandy_lamport_channel_log(events: list[tuple[str, str]]) -> list[str]` for a single incoming channel with events `('local_snapshot', '')`, `('msg', payload)`, `('marker', '')`. Messages arriving AFTER `local_snapshot` and BEFORE `marker` are recorded as in-flight channel state; messages before `local_snapshot` or after `marker` are NOT recorded.",
            """
evs = [("msg", "m0"), ("local_snapshot", ""), ("msg", "m1"), ("msg", "m2"), ("marker", ""), ("msg", "m3")]
assert chandy_lamport_channel_log(evs) == ["m1", "m2"]
assert chandy_lamport_channel_log([("marker", ""), ("msg", "m1"), ("local_snapshot", "")]) == []
""",
            """
def chandy_lamport_channel_log(events: list[tuple[str, str]]) -> list[str]:
    recording = False
    marker_seen = False
    recorded: list[str] = []
    for kind, payload in events:
        if kind == "marker":
            marker_seen = True
            recording = False
        elif kind == "local_snapshot":
            if not marker_seen:
                recording = True
        elif kind == "msg":
            if recording:
                recorded.append(payload)
    return recorded
""",
            """
def chandy_lamport_channel_log(events: list[tuple[str, str]]) -> list[str]:
    # BUG: records all messages after local_snapshot even after marker arrives!
    rec = False
    out = []
    for kind, payload in events:
        if kind == "local_snapshot": rec = True
        elif kind == "msg" and rec: out.append(payload)
    return out
""",
            0.50,
        ),
        _py_task(
            "holdout_b_sys_12",
            tr,
            "Fencing-token monotonic storage write guard",
            "Write `validate_fenced_writes(writes: list[tuple[int, str, str]]) -> tuple[list[bool], dict[str, str]]` where each write is `(fencing_token, key, value)`. Maintain the highest accepted `fencing_token` per key: accept iff `token >= max_token_for_key` (strictly rejecting stale zombie writes with `token < max_token_for_key` and never allowing `token <= 0`). Return `(accepted_flags, final_store)`.",
            """
flags, store = validate_fenced_writes([(33, "k1", "new"), (32, "k1", "zombie"), (34, "k1", "newest"), (1, "k2", "v2"), (0, "k2", "bad")])
assert flags == [True, False, True, True, False]
assert store == {"k1": "newest", "k2": "v2"}
""",
            """
def validate_fenced_writes(writes: list[tuple[int, str, str]]) -> tuple[list[bool], dict[str, str]]:
    max_tok: dict[str, int] = {}
    store: dict[str, str] = {}
    flags: list[bool] = []
    for tok, key, val in writes:
        if tok <= 0 or tok < max_tok.get(key, 0):
            flags.append(False)
        else:
            max_tok[key] = tok
            store[key] = val
            flags.append(True)
    return (flags, store)
""",
            """
def validate_fenced_writes(writes: list[tuple[int, str, str]]) -> tuple[list[bool], dict[str, str]]:
    # BUG: uses single global token instead of per-key max token, rejecting valid k2 write with token 1!
    mx = 0
    store = {}
    flags = []
    for tok, key, val in writes:
        if tok <= 0 or tok < mx:
            flags.append(False)
        else:
            mx = tok
            store[key] = val
            flags.append(True)
    return (flags, store)
""",
            0.45,
        ),
        _py_task(
            "holdout_b_sys_13",
            tr,
            "Deterministic SHA-256 double-hashing Bloom filter",
            "Write `run_bloom_filter(num_bits: int, num_hashes: int, inserts: list[str], queries: list[str]) -> list[bool]` using deterministic SHA-256 double-hashing `h_i(x) = (h1 + i * h2) % num_bits` (with `h1, h2` taken from two 8-byte chunks of `sha256(x)`). Guarantee zero false negatives for inserted keys and raise `ValueError` if `num_bits <= 0` or `num_hashes <= 0`.",
            """
res = run_bloom_filter(256, 4, ["alpha", "beta", "gamma"], ["alpha", "beta", "gamma", "definitely_absent_xyz_999"])
assert res[:3] == [True, True, True]
assert res[3] is False
try:
    run_bloom_filter(0, 2, [], [])
    assert False
except ValueError:
    pass
""",
            """
import hashlib
def run_bloom_filter(num_bits: int, num_hashes: int, inserts: list[str], queries: list[str]) -> list[bool]:
    if num_bits <= 0 or num_hashes <= 0:
        raise ValueError("invalid bloom params")
    bits = bytearray(num_bits)
    def positions(item: str) -> list[int]:
        d = hashlib.sha256(item.encode("utf-8")).digest()
        h1 = int.from_bytes(d[0:8], "big")
        h2 = int.from_bytes(d[8:16], "big") or 1
        return [(h1 + i * h2) % num_bits for i in range(num_hashes)]
    for item in inserts:
        for p in positions(item):
            bits[p] = 1
    return [all(bits[p] == 1 for p in positions(q)) for q in queries]
""",
            """
def run_bloom_filter(num_bits: int, num_hashes: int, inserts: list[str], queries: list[str]) -> list[bool]:
    # BUG: always returns True for everything!
    return [True for _ in queries]
""",
            0.45,
        ),
        _py_task(
            "holdout_b_sys_14",
            tr,
            "TCP AIMD slow-start & congestion-avoidance window controller",
            "Write `simulate_tcp_aimd(events: list[str], init_cwnd: int = 1, init_ssthresh: int = 8) -> list[int]` processing `'ack_rtt'` (if `cwnd < ssthresh`: `cwnd = min(ssthresh, cwnd * 2)`, else `cwnd += 1`), `'loss_3dup'` (`ssthresh = max(2, cwnd // 2); cwnd = ssthresh`), and `'timeout'` (`ssthresh = max(2, cwnd // 2); cwnd = 1`). Return `cwnd` after each event.",
            """
assert simulate_tcp_aimd(["ack_rtt", "ack_rtt", "ack_rtt", "ack_rtt", "loss_3dup", "ack_rtt", "timeout"]) == [2, 4, 8, 9, 4, 5, 1]
assert simulate_tcp_aimd(["timeout"], init_cwnd=1, init_ssthresh=4) == [1]
""",
            """
def simulate_tcp_aimd(events: list[str], init_cwnd: int = 1, init_ssthresh: int = 8) -> list[int]:
    cwnd = int(init_cwnd)
    ssthresh = int(init_ssthresh)
    history: list[int] = []
    for ev in events:
        if ev == "ack_rtt":
            if cwnd < ssthresh:
                cwnd = min(ssthresh, cwnd * 2)
            else:
                cwnd += 1
        elif ev == "loss_3dup":
            ssthresh = max(2, cwnd // 2)
            cwnd = ssthresh
        elif ev == "timeout":
            ssthresh = max(2, cwnd // 2)
            cwnd = 1
        else:
            raise ValueError(f"unknown event {ev}")
        history.append(cwnd)
    return history
""",
            """
def simulate_tcp_aimd(events: list[str], init_cwnd: int = 1, init_ssthresh: int = 8) -> list[int]:
    # BUG: always doubles cwnd even past ssthresh
    cwnd = init_cwnd
    out = []
    for ev in events:
        if ev == "ack_rtt": cwnd *= 2
        elif ev == "loss_3dup": cwnd = max(1, cwnd // 2)
        elif ev == "timeout": cwnd = 1
        out.append(cwnd)
    return out
""",
            0.50,
        ),
        _py_task(
            "holdout_b_sys_15",
            tr,
            "Domain-separated binary Merkle root builder for arbitrary leaf counts",
            "Write `compute_merkle_root_hex(leaves: list[bytes]) -> str` hashing each leaf as `sha256(b'\\x00' + leaf)` and each internal node as `sha256(b'\\x01' + left + right)`, duplicating the last node on odd levels. Return `sha256(b'').hexdigest()` for empty `leaves`.",
            """
import hashlib
l0 = hashlib.sha256(b"\\x00a").digest()
l1 = hashlib.sha256(b"\\x00b").digest()
l2 = hashlib.sha256(b"\\x00c").digest()
n01 = hashlib.sha256(b"\\x01" + l0 + l1).digest()
n22 = hashlib.sha256(b"\\x01" + l2 + l2).digest()
expected = hashlib.sha256(b"\\x01" + n01 + n22).hexdigest()
assert compute_merkle_root_hex([b"a", b"b", b"c"]) == expected
assert compute_merkle_root_hex([b"a"]) == l0.hex()
assert compute_merkle_root_hex([]) == hashlib.sha256(b"").hexdigest()
""",
            """
import hashlib
def compute_merkle_root_hex(leaves: list[bytes]) -> str:
    if not leaves:
        return hashlib.sha256(b"").hexdigest()
    level = [hashlib.sha256(b"\\x00" + leaf).digest() for leaf in leaves]
    while len(level) > 1:
        if len(level) % 2 == 1:
            level.append(level[-1])
        level = [
            hashlib.sha256(b"\\x01" + level[i] + level[i + 1]).digest()
            for i in range(0, len(level), 2)
        ]
    return level[0].hex()
""",
            """
import hashlib
def compute_merkle_root_hex(leaves: list[bytes]) -> str:
    if not leaves: return hashlib.sha256(b"").hexdigest()
    # BUG: omits domain separation bytes 0x00 / 0x01 (second-preimage vulnerable!)
    level = [hashlib.sha256(leaf).digest() for leaf in leaves]
    while len(level) > 1:
        if len(level) % 2 == 1: level.append(level[-1])
        level = [hashlib.sha256(level[i] + level[i + 1]).digest() for i in range(0, len(level), 2)]
    return level[0].hex()
""",
            0.55,
        ),
        _py_task(
            "holdout_b_sys_16",
            tr,
            "Numerically stable online EMA mean and variance tracker",
            "Write `online_ema_stats(xs: list[float], alpha: float) -> tuple[float, float]` initializing `mean = xs[0]`, `var = 0.0` and updating each subsequent sample via `delta = x - mean; mean = mean + alpha * delta; var = (1 - alpha) * (var + alpha * delta * delta)`. Raise `ValueError` if `xs` is empty or `not (0.0 < alpha <= 1.0)`.",
            """
m, v = online_ema_stats([10.0, 10.0, 10.0], 0.5)
assert abs(m - 10.0) < 1e-12 and abs(v) < 1e-12
m2, v2 = online_ema_stats([0.0, 4.0], 0.5)
assert abs(m2 - 2.0) < 1e-12 and abs(v2 - 4.0) < 1e-12
try:
    online_ema_stats([], 0.5)
    assert False
except ValueError:
    pass
try:
    online_ema_stats([1.0], 0.0)
    assert False
except ValueError:
    pass
""",
            """
def online_ema_stats(xs: list[float], alpha: float) -> tuple[float, float]:
    if not xs or not (0.0 < alpha <= 1.0):
        raise ValueError("invalid ema inputs")
    mean = float(xs[0])
    var = 0.0
    for x in xs[1:]:
        delta = float(x) - mean
        mean += alpha * delta
        var = (1.0 - alpha) * (var + alpha * delta * delta)
    return (mean, var)
""",
            """
def online_ema_stats(xs: list[float], alpha: float) -> tuple[float, float]:
    # BUG: computes E[x^2] - E[x]^2 with unweighted mean instead of EMA update
    mean = sum(xs) / len(xs)
    var = sum((x - mean) ** 2 for x in xs) / len(xs)
    return (mean, var)
""",
            0.45,
        ),
        _py_task(
            "holdout_b_sys_17",
            tr,
            "Chase-Lev work-stealing deque simulator",
            "Write `simulate_work_stealing_deque(ops: list[tuple]) -> list[str | None]` supporting owner `('push_bottom', item)`, owner `('pop_bottom',)` (LIFO from bottom), and thief `('steal_top',)` (FIFO from top), returning the popped/stolen item (or `None` if empty) for every pop/steal op.",
            """
ops = [("push_bottom", "a"), ("push_bottom", "b"), ("push_bottom", "c"), ("steal_top",), ("pop_bottom",), ("pop_bottom",), ("steal_top",)]
assert simulate_work_stealing_deque(ops) == ["a", "c", "b", None]
""",
            """
from collections import deque
def simulate_work_stealing_deque(ops: list[tuple]) -> list[str | None]:
    dq: deque[str] = deque()
    out: list[str | None] = []
    for op in ops:
        kind = op[0]
        if kind == "push_bottom":
            dq.append(str(op[1]))
        elif kind == "pop_bottom":
            out.append(dq.pop() if dq else None)
        elif kind == "steal_top":
            out.append(dq.popleft() if dq else None)
        else:
            raise ValueError(f"unknown op {kind}")
    return out
""",
            """
def simulate_work_stealing_deque(ops: list[tuple]) -> list[str | None]:
    # BUG: steals from bottom instead of top!
    stack = []
    out = []
    for op in ops:
        if op[0] == "push_bottom": stack.append(op[1])
        else: out.append(stack.pop() if stack else None)
    return out
""",
            0.40,
        ),
        _py_task(
            "holdout_b_sys_18",
            tr,
            "Strict TCP connection handshake & teardown FSM",
            "Write `run_tcp_fsm(events: list[str]) -> tuple[str, bool]` starting in `'CLOSED'` with transitions: `CLOSED --APP_PASSIVE_OPEN--> LISTEN`, `CLOSED --APP_ACTIVE_OPEN--> SYN_SENT`, `LISTEN --RCV_SYN--> SYN_RCVD`, `SYN_SENT --RCV_SYN_ACK--> ESTABLISHED`, `SYN_RCVD --RCV_ACK--> ESTABLISHED`, `ESTABLISHED --APP_CLOSE--> FIN_WAIT_1`, `FIN_WAIT_1 --RCV_FIN_ACK--> TIME_WAIT`, `TIME_WAIT --TIMEOUT--> CLOSED`. Return `(final_state, True)` if all transitions valid, else `('ERROR', False)` on the first invalid event.",
            """
assert run_tcp_fsm(["APP_ACTIVE_OPEN", "RCV_SYN_ACK", "APP_CLOSE", "RCV_FIN_ACK", "TIMEOUT"]) == ("CLOSED", True)
assert run_tcp_fsm(["APP_PASSIVE_OPEN", "RCV_SYN", "RCV_ACK"]) == ("ESTABLISHED", True)
assert run_tcp_fsm(["APP_ACTIVE_OPEN", "RCV_ACK"]) == ("ERROR", False)
""",
            """
def run_tcp_fsm(events: list[str]) -> tuple[str, bool]:
    table = {
        ("CLOSED", "APP_PASSIVE_OPEN"): "LISTEN",
        ("CLOSED", "APP_ACTIVE_OPEN"): "SYN_SENT",
        ("LISTEN", "RCV_SYN"): "SYN_RCVD",
        ("SYN_SENT", "RCV_SYN_ACK"): "ESTABLISHED",
        ("SYN_RCVD", "RCV_ACK"): "ESTABLISHED",
        ("ESTABLISHED", "APP_CLOSE"): "FIN_WAIT_1",
        ("FIN_WAIT_1", "RCV_FIN_ACK"): "TIME_WAIT",
        ("TIME_WAIT", "TIMEOUT"): "CLOSED",
    }
    state = "CLOSED"
    for ev in events:
        nxt = table.get((state, ev))
        if nxt is None:
            return ("ERROR", False)
        state = nxt
    return (state, True)
""",
            """
def run_tcp_fsm(events: list[str]) -> tuple[str, bool]:
    # BUG: ignores invalid events instead of returning ('ERROR', False)
    table = {("CLOSED", "APP_ACTIVE_OPEN"): "SYN_SENT", ("SYN_SENT", "RCV_SYN_ACK"): "ESTABLISHED"}
    state = "CLOSED"
    for ev in events:
        state = table.get((state, ev), state)
    return (state, True)
""",
            0.45,
        ),
        _py_task(
            "holdout_b_sys_19",
            tr,
            "Strict dynamo quorum consistency validator",
            "Write `validate_quorum_config(n: int, r: int, w: int) -> dict` checking `n >= 1`, `1 <= r <= n`, `1 <= w <= n`, strong read-after-write overlap `r + w > n`, and write-write serialization `2 * w > n`. Return `{'valid_bounds': bool, 'strong_read_write': bool, 'write_quorum_overlap': bool, 'linearizable_quorum': bool, 'min_overlap': int}`.",
            """
assert validate_quorum_config(5, 3, 3) == {"valid_bounds": True, "strong_read_write": True, "write_quorum_overlap": True, "linearizable_quorum": True, "min_overlap": 1}
assert validate_quorum_config(5, 4, 2)["write_quorum_overlap"] is False
assert validate_quorum_config(5, 4, 2)["strong_read_write"] is True
assert validate_quorum_config(4, 2, 2)["strong_read_write"] is False
assert validate_quorum_config(4, 2, 2)["write_quorum_overlap"] is False
assert validate_quorum_config(3, 4, 2)["valid_bounds"] is False
""",
            """
def validate_quorum_config(n: int, r: int, w: int) -> dict:
    valid = n >= 1 and 1 <= r <= n and 1 <= w <= n
    srw = valid and (r + w > n)
    wwo = valid and (2 * w > n)
    overlap = max(0, r + w - n) if valid else 0
    return {
        "valid_bounds": valid,
        "strong_read_write": srw,
        "write_quorum_overlap": wwo,
        "linearizable_quorum": srw and wwo,
        "min_overlap": overlap,
    }
""",
            """
def validate_quorum_config(n: int, r: int, w: int) -> dict:
    # BUG: uses >= n instead of > n (off-by-one fails to guarantee intersection!)
    valid = n >= 1 and 1 <= r <= n and 1 <= w <= n
    srw = valid and (r + w >= n)
    wwo = valid and (2 * w >= n)
    return {"valid_bounds": valid, "strong_read_write": srw, "write_quorum_overlap": wwo, "linearizable_quorum": srw and wwo, "min_overlap": max(0, r + w - n)}
""",
            0.40,
        ),
        _py_task(
            "holdout_b_sys_20",
            tr,
            "Transitive priority-inheritance effective priority solver",
            "Write `compute_effective_priorities(base_prio: dict[str, int], holds: dict[str, str], waits_for: dict[str, str]) -> dict[str, int]` where `holds[lock] = owner_thread` and `waits_for[thread] = lock`. Propagate priority inheritance transitively along wait chains so any thread holding a lock inherits `max` effective priority of all threads waiting (directly or transitively) on it, terminating safely even on deadlock cycles.",
            """
# T3 (prio 10) waits on L2 held by T2 (prio 5) which waits on L1 held by T1 (prio 1)
eff = compute_effective_priorities({"T1": 1, "T2": 5, "T3": 10}, {"L1": "T1", "L2": "T2"}, {"T2": "L1", "T3": "L2"})
assert eff == {"T1": 10, "T2": 10, "T3": 10}
# Cycle safety: T1 (2) <-> T2 (9)
eff_cyc = compute_effective_priorities({"T1": 2, "T2": 9}, {"L1": "T1", "L2": "T2"}, {"T1": "L2", "T2": "L1"})
assert eff_cyc == {"T1": 9, "T2": 9}
""",
            """
def compute_effective_priorities(base_prio: dict[str, int], holds: dict[str, str], waits_for: dict[str, str]) -> dict[str, int]:
    eff = {t: int(p) for t, p in base_prio.items()}
    changed = True
    while changed:
        changed = False
        for waiter, lock in waits_for.items():
            owner = holds.get(lock)
            if owner is not None and waiter in eff and owner in eff:
                if eff[waiter] > eff[owner]:
                    eff[owner] = eff[waiter]
                    changed = True
    return eff
""",
            """
def compute_effective_priorities(base_prio: dict[str, int], holds: dict[str, str], waits_for: dict[str, str]) -> dict[str, int]:
    # BUG: single-hop only; misses transitive elevation T3 -> T2 -> T1
    eff = dict(base_prio)
    for waiter, lock in waits_for.items():
        owner = holds.get(lock)
        if owner in eff and waiter in base_prio:
            eff[owner] = max(eff[owner], base_prio[waiter])
    return eff
""",
            0.55,
        ),
    ]


# ===========================================================================
# Holdout-B Builder, SHA-256 Seal, Zero-Overlap Canary & Integrity Self-Check
# ===========================================================================

_CACHED_HOLDOUT_B: tuple[GoldTask, ...] | None = None


def build_cere_gold_100_holdout_b() -> tuple[GoldTask, ...]:
    """Return the sealed 100-task CERE-Gold-100-Holdout-B (Split-C) benchmark (20 x 5 tracks)."""
    global _CACHED_HOLDOUT_B
    if _CACHED_HOLDOUT_B is not None:
        return _CACHED_HOLDOUT_B
    tasks: list[GoldTask] = []
    tasks.extend(_holdout_b_track1_python())
    tasks.extend(_holdout_b_track2_rust())
    tasks.extend(_holdout_b_track3_formal())
    tasks.extend(_holdout_b_track4_security())
    tasks.extend(_holdout_b_track5_systems())

    if len(tasks) != 100:
        raise RuntimeError(f"Holdout-B invariant broken: expected 100 tasks, got {len(tasks)}")
    ids = [t.task_id for t in tasks]
    if len(set(ids)) != 100:
        raise RuntimeError("Holdout-B invariant broken: duplicate task_ids")
    for tr in GOLD_100_TRACKS:
        cnt = sum(1 for t in tasks if t.track == tr)
        if cnt != 20:
            raise RuntimeError(f"Holdout-B track {tr!r} expected 20 tasks, got {cnt}")
    _CACHED_HOLDOUT_B = tuple(tasks)
    return _CACHED_HOLDOUT_B


def compute_holdout_b_seal_digest(tasks: Sequence[GoldTask] | None = None) -> str:
    """Compute immutable SHA-256 suite seal over canonical CERE-Gold-100-Holdout-B (Split-C)."""
    suite = tasks if tasks is not None else build_cere_gold_100_holdout_b()
    return compute_gold_100_seal_digest(suite)


def assert_zero_overlap_with_split_b(
    holdout_b_tasks: Sequence[GoldTask] | None = None,
    split_b_tasks: Sequence[GoldTask] | None = None,
    *,
    min_ngram_tokens: int = 10,
) -> dict[str, Any]:
    """Programmatic zero-overlap canary proving **0% overlap** between Split-C and Split-B.

    Verifies:
      1. Zero `task_id` overlap
      2. Zero normalized `title` overlap
      3. Zero `prompt_sha256` / normalized prompt overlap
      4. Zero contiguous n-gram prompt overlap (`min_ngram_tokens`, via `assert_no_gold_leakage`)
      5. Zero `reference_solution` SHA-256 overlap
    Raises `HoldoutBOverlapError` immediately if ANY overlap is detected.
    """
    split_c = tuple(holdout_b_tasks) if holdout_b_tasks is not None else build_cere_gold_100_holdout_b()
    split_b = tuple(split_b_tasks) if split_b_tasks is not None else build_cere_gold_100()

    b_ids = {t.task_id.lower() for t in split_b}
    c_ids = {t.task_id.lower() for t in split_c}
    id_overlap = sorted(b_ids & c_ids)
    if id_overlap:
        raise HoldoutBOverlapError(f"Split-C/Split-B task_id overlap: {id_overlap[:5]}")

    b_titles = {_normalize_prompt(t.title) for t in split_b}
    c_titles = {_normalize_prompt(t.title): t.task_id for t in split_c}
    title_overlap = sorted(c_titles[k] for k in (b_titles & set(c_titles.keys())))
    if title_overlap:
        raise HoldoutBOverlapError(f"Split-C/Split-B title overlap: {title_overlap[:5]}")

    b_ref_shas = {hashlib.sha256(t.reference_solution.strip().encode("utf-8")).hexdigest() for t in split_b}
    ref_overlap = [
        t.task_id
        for t in split_c
        if hashlib.sha256(t.reference_solution.strip().encode("utf-8")).hexdigest() in b_ref_shas
    ]
    if ref_overlap:
        raise HoldoutBOverlapError(f"Split-C/Split-B reference_solution overlap: {ref_overlap[:5]}")

    try:
        leakage_res = assert_no_gold_leakage(
            [t.prompt for t in split_c],
            split_b,
            min_ngram_tokens=min_ngram_tokens,
        )
    except GoldLeakageError as exc:
        raise HoldoutBOverlapError(f"Split-C/Split-B prompt leakage detected: {exc}") from exc

    split_b_seal = compute_gold_100_seal_digest(split_b)
    split_c_seal = compute_holdout_b_seal_digest(split_c)
    canary_payload = {
        "split_b_seal_digest": split_b_seal,
        "split_c_seal_digest": split_c_seal,
        "split_b_count": len(split_b),
        "split_c_count": len(split_c),
        "overlap_pct": 0.0,
        "min_ngram_tokens": int(min_ngram_tokens),
    }
    canary_sha = hashlib.sha256(
        json.dumps(canary_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "schema": SCHEMA_HOLDOUT_B_CANARY,
        "checked_at_et": format_et(),
        "timezone": "America/New_York",
        "zero_overlap_proved": True,
        "overlap_pct": 0.0,
        "id_overlaps": 0,
        "title_overlaps": 0,
        "prompt_overlaps": 0,
        "ngram_overlaps": 0,
        "reference_overlaps": 0,
        "min_ngram_tokens": int(min_ngram_tokens),
        "split_b_count": len(split_b),
        "split_c_count": len(split_c),
        "split_b_seal_digest": split_b_seal,
        "split_c_seal_digest": split_c_seal,
        "canary_sha256": canary_sha,
        "leakage_guard": leakage_res,
    }


def verify_holdout_b_integrity(
    tasks: Sequence[GoldTask] | None = None,
    *,
    max_workers: int = 8,
    check_mutants: bool = True,
    timeout_sec: float = MAX_SUBPROCESS_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Execute ALL 100 Holdout-B reference solutions (must pass), mutants (must fail), and zero-overlap canary."""
    t0 = time.monotonic()
    suite = tuple(tasks) if tasks is not None else build_cere_gold_100_holdout_b()
    seal = compute_holdout_b_seal_digest(suite)
    canary = assert_zero_overlap_with_split_b(suite)
    rustc_bin = find_rustc_binary()

    def _check_one(task: GoldTask) -> dict[str, Any]:
        ref_res = grade_gold_task(task, task.reference_solution, timeout_sec=timeout_sec, rustc_bin=rustc_bin)
        mut_res: GoldGradeResult | None = None
        if check_mutants:
            mut_res = grade_gold_task(task, task.buggy_mutant, timeout_sec=timeout_sec, rustc_bin=rustc_bin)
        return {
            "task_id": task.task_id,
            "track": task.track,
            "language": task.language,
            "reference_passed": ref_res.passed,
            "reference_status": ref_res.status,
            "reference_skipped": ref_res.skipped,
            "reference_error": ref_res.error_summary,
            "mutant_failed_as_expected": (not mut_res.passed) if (mut_res is not None and not mut_res.skipped) else None,
            "mutant_status": mut_res.status if mut_res is not None else None,
        }

    rows: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
        for fut in [pool.submit(_check_one, t) for t in suite]:
            rows.append(fut.result())

    ref_passed = sum(1 for r in rows if r["reference_passed"])
    ref_skipped = sum(1 for r in rows if r["reference_skipped"])
    ref_evaluated = len(rows) - ref_skipped
    ref_failed = [r for r in rows if not r["reference_passed"] and not r["reference_skipped"]]
    mutant_caught = sum(1 for r in rows if r["mutant_failed_as_expected"] is True)
    mutant_escaped = [r for r in rows if r["mutant_failed_as_expected"] is False]

    per_track: dict[str, dict[str, int]] = {}
    for tr in GOLD_100_TRACKS:
        tr_rows = [r for r in rows if r["track"] == tr]
        per_track[tr] = {
            "total": len(tr_rows),
            "reference_passed": sum(1 for r in tr_rows if r["reference_passed"]),
            "reference_skipped": sum(1 for r in tr_rows if r["reference_skipped"]),
            "mutant_caught": sum(1 for r in tr_rows if r["mutant_failed_as_expected"] is True),
        }

    all_ok = (len(ref_failed) == 0) and (len(mutant_escaped) == 0) and (ref_evaluated > 0) and canary["zero_overlap_proved"]
    return {
        "schema": SCHEMA_HOLDOUT_B_INTEGRITY,
        "verified_at_et": format_et(),
        "timezone": "America/New_York",
        "holdout_b_seal_digest": seal,
        "total_tasks": len(rows),
        "rustc_available": rustc_bin is not None,
        "reference_evaluated": ref_evaluated,
        "reference_passed": ref_passed,
        "reference_skipped": ref_skipped,
        "reference_failures": ref_failed,
        "mutants_checked": check_mutants,
        "mutants_caught": mutant_caught,
        "mutants_escaped": mutant_escaped,
        "canary": canary,
        "integrity_passed": all_ok,
        "per_track": per_track,
        "wall_sec": round(time.monotonic() - t0, 3),
    }


def build_holdout_b_manifest(
    tasks: Sequence[GoldTask] | None = None,
    *,
    integrity_report: dict[str, Any] | None = None,
    canary_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Emit SHA-256 sealed `cere_gold_100_holdout_b_manifest.json` (Split-C, ET only, ZERO UTC)."""
    suite = tuple(tasks) if tasks is not None else build_cere_gold_100_holdout_b()
    seal = compute_holdout_b_seal_digest(suite)
    canary = canary_report if canary_report is not None else assert_zero_overlap_with_split_b(suite)
    return {
        "schema": SCHEMA_HOLDOUT_B_MANIFEST,
        "split": "Split-C",
        "benchmark_name": "CERE-Gold-100-Holdout-B",
        "generated_at_et": format_et(),
        "timezone": "America/New_York",
        "holdout_b_seal_digest": seal,
        "zero_overlap_canary": {
            "zero_overlap_proved": canary["zero_overlap_proved"],
            "overlap_pct": canary["overlap_pct"],
            "split_b_seal_digest": canary["split_b_seal_digest"],
            "canary_sha256": canary["canary_sha256"],
        },
        "total_tasks": len(suite),
        "tracks": {tr: sum(1 for t in suite if t.track == tr) for tr in GOLD_100_TRACKS},
        "rustc_available": find_rustc_binary() is not None,
        "integrity_summary": (
            {
                "integrity_passed": integrity_report.get("integrity_passed"),
                "reference_passed": integrity_report.get("reference_passed"),
                "reference_evaluated": integrity_report.get("reference_evaluated"),
                "mutants_caught": integrity_report.get("mutants_caught"),
            }
            if integrity_report
            else None
        ),
        "tasks": [
            {
                "task_id": t.task_id,
                "track": t.track,
                "language": t.language,
                "verifier_kind": t.verifier_kind,
                "title": t.title,
                "difficulty": t.difficulty,
                "prompt_sha256": t.prompt_sha256,
            }
            for t in suite
        ],
    }


# ===========================================================================
# Pareto Frontier & DeltaPass / GPU-hr Calculator (#1108) — Ready for :18510
# ===========================================================================


@dataclasses.dataclass
class ArmParetoPoint:
    arm_id: str
    label: str
    pass_rate: float
    latency_s: float
    cost_usd: float
    gpu_hours: float
    delta_pass_at_1: float
    delta_pass_per_gpu_hr: float
    is_pareto_optimal: bool = False
    dominated_by: list[str] = dataclasses.field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _dominates(a: ArmParetoPoint, b: ArmParetoPoint, eps: float = 1e-12) -> bool:
    """Return True iff point ``a`` Pareto-dominates ``b`` over
    (pass_rate MAX, latency_s MIN, cost_usd MIN, delta_pass_per_gpu_hr MAX)."""
    ge_pass = a.pass_rate >= b.pass_rate - eps
    le_lat = a.latency_s <= b.latency_s + eps
    le_cost = a.cost_usd <= b.cost_usd + eps
    ge_eff = a.delta_pass_per_gpu_hr >= b.delta_pass_per_gpu_hr - eps
    if not (ge_pass and le_lat and le_cost and ge_eff):
        return False
    strictly_better = (
        a.pass_rate > b.pass_rate + eps
        or a.latency_s < b.latency_s - eps
        or a.cost_usd < b.cost_usd - eps
        or a.delta_pass_per_gpu_hr > b.delta_pass_per_gpu_hr + eps
    )
    return strictly_better


def compute_pareto_frontier(
    source: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    baseline_arm_id: str = "arm0_base_inkling",
    gpu_hourly_cost_usd: float = DEFAULT_GPU_HOURLY_COST_USD,
) -> dict[str, Any]:
    """Compute Pareto-optimal frontier over (pass_rate, latency_s, cost_usd, delta_pass_per_gpu_hr) across Arms 0..7."""
    raw_items: list[dict[str, Any]] = []
    if isinstance(source, Mapping) and isinstance(source.get("arms"), Mapping):
        arms_map = source["arms"]
        for aid, payload in arms_map.items():
            if isinstance(payload, Mapping):
                row = dict(payload)
                row.setdefault("arm_id", aid)
                raw_items.append(row)
    elif isinstance(source, Mapping):
        for aid, payload in source.items():
            if isinstance(payload, Mapping):
                row = dict(payload)
                row.setdefault("arm_id", aid)
                raw_items.append(row)
    else:
        for payload in source:
            raw_items.append(dict(payload))

    if not raw_items:
        raise ValueError("No arm records supplied to compute_pareto_frontier")

    # Resolve baseline pass_rate
    base_item = next((r for r in raw_items if r.get("arm_id") == baseline_arm_id), raw_items[0])
    base_arm_resolved = str(base_item["arm_id"])
    base_pass_rate = float(base_item.get("pass_rate", base_item.get("pass_at_1", 0.0)))

    points: list[ArmParetoPoint] = []
    for r in raw_items:
        aid = str(r["arm_id"])
        label = str(r.get("label") or aid)
        pass_rate = float(r.get("pass_rate", r.get("pass_at_1", 0.0)))
        if "latency_s" in r and r["latency_s"] is not None:
            latency_s = float(r["latency_s"])
        elif "mean_latency_ms" in r and r["mean_latency_ms"] is not None:
            latency_s = float(r["mean_latency_ms"]) / 1000.0
        else:
            latency_s = float(r.get("total_wall_sec", 0.0))

        if "gpu_hours" in r and r["gpu_hours"] is not None:
            gpu_hours = max(float(r["gpu_hours"]), 1e-6)
        else:
            gpu_sec = float(r.get("gpu_seconds", r.get("eval_gpu_seconds", 0.0)))
            gpu_hours = max(gpu_sec / 3600.0, 1e-6)

        if "cost_usd" in r and r["cost_usd"] is not None:
            cost_usd = float(r["cost_usd"])
        else:
            cost_usd = gpu_hours * float(gpu_hourly_cost_usd)

        delta_pass = float(r.get("delta_pass_at_1", pass_rate - base_pass_rate))
        if aid == base_arm_resolved:
            delta_per_gpu_hr = 0.0
        elif "delta_pass_per_gpu_hr" in r and r["delta_pass_per_gpu_hr"] is not None:
            delta_per_gpu_hr = float(r["delta_pass_per_gpu_hr"])
        elif "delta_pass_at_1_per_gpu_hr" in r and r["delta_pass_at_1_per_gpu_hr"] is not None:
            delta_per_gpu_hr = float(r["delta_pass_at_1_per_gpu_hr"])
        else:
            delta_per_gpu_hr = delta_pass / gpu_hours

        points.append(
            ArmParetoPoint(
                arm_id=aid,
                label=label,
                pass_rate=round(pass_rate, 6),
                latency_s=round(latency_s, 6),
                cost_usd=round(cost_usd, 6),
                gpu_hours=round(gpu_hours, 6),
                delta_pass_at_1=round(delta_pass, 6),
                delta_pass_per_gpu_hr=round(delta_per_gpu_hr, 6),
            )
        )

    for i, pt in enumerate(points):
        doms = [points[j].arm_id for j in range(len(points)) if i != j and _dominates(points[j], pt)]
        pt.dominated_by = doms
        pt.is_pareto_optimal = len(doms) == 0

    pareto_arms = [p.arm_id for p in points if p.is_pareto_optimal]
    dominated_arms = [p.arm_id for p in points if not p.is_pareto_optimal]
    best_pass = max(points, key=lambda p: (p.pass_rate, -p.latency_s, -p.cost_usd)).arm_id
    best_eff = max(points, key=lambda p: (p.delta_pass_per_gpu_hr, p.pass_rate)).arm_id

    return {
        "schema": SCHEMA_PARETO_FRONTIER,
        "generated_at_et": format_et(),
        "timezone": "America/New_York",
        "dashboard_port": DASHBOARD_PORT,
        "baseline_arm_id": base_arm_resolved,
        "gpu_hourly_cost_usd": float(gpu_hourly_cost_usd),
        "objectives": {
            "pass_rate": "maximize",
            "latency_s": "minimize",
            "cost_usd": "minimize",
            "delta_pass_per_gpu_hr": "maximize",
        },
        "arm_count": len(points),
        "pareto_optimal_arms": pareto_arms,
        "dominated_arms": dominated_arms,
        "best_pass_rate_arm": best_pass,
        "best_efficiency_arm": best_eff,
        "points": [p.to_dict() for p in points],
    }


def render_pareto_markdown_table(pareto: Mapping[str, Any]) -> str:
    """Render Pareto Frontier & DeltaPass/GPU-hr Markdown table ready for :18510 (ET only, ZERO UTC)."""
    lines: list[str] = [
        "# CERE Multi-Arm Pareto Frontier & DeltaPass / GPU-hr Dashboard",
        "",
        f"- **Generated (ET):** `{pareto['generated_at_et']}`",
        f"- **Telemetry Dashboard Port:** `:{pareto.get('dashboard_port', DASHBOARD_PORT)}`",
        f"- **Baseline Arm:** `{pareto['baseline_arm_id']}`",
        f"- **Pareto-Optimal Frontier ({len(pareto['pareto_optimal_arms'])}/{pareto['arm_count']}):** "
        + ", ".join(f"`{a}`" for a in pareto["pareto_optimal_arms"]),
        f"- **Best pass_rate:** `{pareto['best_pass_rate_arm']}` | **Best DeltaPass/GPU-hr:** `{pareto['best_efficiency_arm']}`",
        "",
        "| Arm | pass_rate | latency_s | cost_usd | Delta pass@1 | DeltaPass/GPU-hr | Pareto Frontier | Dominated By |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for pt in pareto["points"]:
        status = "**PARETO_OPTIMAL**" if pt["is_pareto_optimal"] else "dominated"
        doms = ", ".join(f"`{d}`" for d in pt["dominated_by"]) if pt["dominated_by"] else "—"
        lines.append(
            f"| `{pt['arm_id']}` | `{pt['pass_rate']:.4f}` | `{pt['latency_s']:.4f}` | "
            f"`${pt['cost_usd']:.4f}` | `{pt['delta_pass_at_1']:+.4f}` | "
            f"`{pt['delta_pass_per_gpu_hr']:+.4f}` | {status} | {doms} |"
        )
    lines.append("")
    md = "\n".join(lines)
    if "UTC" in md:
        raise AssertionError("Eastern Time invariant violated: found UTC in Pareto Markdown")
    return md


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def export_pareto_artifacts(
    pareto: Mapping[str, Any],
    out_dir: Path | str,
) -> dict[str, str]:
    """Export `pareto_frontier.json` and `PARETO_FRONTIER.md` ready for `:18510`."""
    out_path = Path(out_dir)
    json_path = out_path / "pareto_frontier.json"
    md_path = out_path / "PARETO_FRONTIER.md"
    _atomic_write_text(json_path, json.dumps(pareto, indent=2, ensure_ascii=False) + "\n")
    _atomic_write_text(md_path, render_pareto_markdown_table(pareto))
    return {"json": str(json_path), "markdown": str(md_path)}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sealed CERE-Gold-100-Holdout-B (Split-C) & Pareto Frontier Calculator"
    )
    parser.add_argument("--verify-holdout-b", action="store_true", help="Run 100/100 Holdout-B reference, mutant & zero-overlap canary self-check")
    parser.add_argument("--manifest-out", type=Path, default=None, help="Optional output path for Holdout-B manifest JSON")
    parser.add_argument("--pareto-from-ablation", type=Path, default=None, help="Path to five_arm_ablation_results.json to compute Pareto frontier")
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional output directory for Pareto JSON + Markdown artifacts")
    parser.add_argument("--gpu-hourly-cost", type=float, default=DEFAULT_GPU_HOURLY_COST_USD, help="GPU hourly cost in USD")
    parser.add_argument("--max-workers", type=int, default=8, help="Parallel workers for --verify-holdout-b")
    parser.add_argument("--json", action="store_true", dest="emit_json", help="Emit JSON output")
    args = parser.parse_args(list(argv) if argv is not None else None)

    output_payload: dict[str, Any] = {}
    if args.pareto_from_ablation is not None:
        ablation_obj = json.loads(args.pareto_from_ablation.read_text(encoding="utf-8"))
        pareto = compute_pareto_frontier(ablation_obj, gpu_hourly_cost_usd=args.gpu_hourly_cost)
        output_payload["pareto"] = pareto
        if args.out_dir is not None:
            output_payload["pareto_artifacts"] = export_pareto_artifacts(pareto, args.out_dir)

    if args.verify_holdout_b or args.manifest_out is not None or not output_payload:
        suite = build_cere_gold_100_holdout_b()
        integrity = (
            verify_holdout_b_integrity(suite, max_workers=args.max_workers, check_mutants=True)
            if args.verify_holdout_b
            else None
        )
        manifest = build_holdout_b_manifest(
            suite,
            integrity_report=integrity,
            canary_report=integrity["canary"] if integrity is not None else None,
        )
        if args.manifest_out is not None:
            _atomic_write_text(args.manifest_out, json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        output_payload["manifest"] = manifest
        if integrity is not None:
            output_payload["integrity"] = integrity

    if args.emit_json:
        print(json.dumps(output_payload, indent=2, ensure_ascii=False))
    else:
        if "integrity" in output_payload:
            integ = output_payload["integrity"]
            print(
                f"[CERE-Gold-100-Holdout-B Split-C] passed={integ['integrity_passed']} "
                f"ref={integ['reference_passed']}/{integ['reference_evaluated']} "
                f"mutants_caught={integ['mutants_caught']}/{integ['reference_evaluated']} "
                f"zero_overlap={integ['canary']['zero_overlap_proved']} "
                f"seal={integ['holdout_b_seal_digest'][:16]}... at {integ['verified_at_et']}"
            )
        if "pareto" in output_payload:
            print(render_pareto_markdown_table(output_payload["pareto"]))
    if "integrity" in output_payload and not output_payload["integrity"]["integrity_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
