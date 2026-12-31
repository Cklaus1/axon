#!/usr/bin/env python3
"""True Multi-Turn On-Policy RLVR (GRPO / DAPO) in Real Git Sandboxes (#1).

Closes the gap between offline imitation (SFT/DPO) and frontier coding intelligence:
  1. Instantiates isolated `git init` multi-file repo sandboxes with real coding/math bugs
     parameterized across rolling seeds (preventing saturation on static toys).
  2. Rolls out K=4 multi-turn tool-calling trajectories (`read_file`, `edit_file`, `write_file`,
     `run_tests`, `bucket1_code_check`) directly from live GPU-0 `CereWorld` (`Qwen4-35B-A3B`
     on `:18309`), feeding real `unittest` tracebacks back into subsequent turns.
  3. Enforces hard execution verification (`WrongAcc == 0`: both visible AND hidden tests pass)
     plus an explicit anti-stall shaping penalty (`-0.25` when `reads_before_first_edit > 3`
     or `edit_count == 0` after `>= 2` turns).
  4. Computes GRPO/DAPO group-normalized advantages `(r - mean) / std`, drops zero-variance
     groups (DAPO dynamic sampling), and appends verified contrastive multi-turn trajectory
     pairs into `/var/lib/axon-forge/trainloop-intake/multiturn_git_sandbox_grpo.jsonl`
     (consumed automatically by Loopgate).
"""
from __future__ import annotations

import argparse
import ast
import datetime as dt
import hashlib
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tier3_algo_lib_sandboxes import build_tier3_algo_lib_sandbox_tasks  # noqa: E402
from typing import Any, Callable

SCHEMA = "axon.multiturn_git_sandbox_rlvr/1"
DEFAULT_URL = "http://127.0.0.1:18309/v1/chat/completions"
def _load_active_champion_adapter(pointer_path: Path = Path('/var/lib/axon-forge/telemetry/CEREWORLD_ACTIVE_ADAPTER.json')) -> str:
    try:
        return json.loads(Path(pointer_path).read_text(encoding='utf-8')).get('adapter') or 'qwen4-35b-v53-nullspace-graft-v3-lora'
    except Exception:
        return 'qwen4-35b-v53-nullspace-graft-v3-lora'


DEFAULT_MODEL = _load_active_champion_adapter()
DEFAULT_OUT_JSONL = Path("/var/lib/axon-forge/trainloop-intake/multiturn_git_sandbox_grpo.jsonl")
DEFAULT_RECEIPT = Path("/var/lib/axon-forge/telemetry/MULTITURN_SANDBOX_RLVR_RECEIPT.json")
FORBIDDEN_ENDPOINTS: tuple[str, ...] = (":18307", ":18308", "cere-t4", "prod-t4", "gpu1")

_TOOL_JSON_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def validate_rollout_url(url: str) -> None:
    low = str(url).lower()
    for bad in FORBIDDEN_ENDPOINTS:
        if bad in low:
            raise ValueError(f"HARD BLOCK: refusing rollout against forbidden endpoint {url!r}")


def resolve_live_model(
    url: str,
    requested_model: str,
    timeout_s: float = 3.0,
    *,
    fetch_json: Callable[[str, float], Any] | None = None,
) -> tuple[str, bool]:
    """Query `<origin>/v1/models` and fall back to the live served model if `requested_model` is absent."""
    models_url = url.replace("/v1/chat/completions", "/v1/models")
    try:
        if fetch_json is not None:
            data = fetch_json(models_url, timeout_s)
        else:
            req = urllib.request.Request(models_url, method="GET")
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        if not isinstance(data, dict):
            return (requested_model, False)
        ids = [
            str(item.get("id"))
            for item in (data.get("data") or [])
            if isinstance(item, dict) and item.get("id")
        ]
        if not ids or requested_model in ids:
            return (requested_model, False)
        champion = _load_active_champion_adapter()
        if champion in ids:
            return (champion, True)
        grafts = sorted([i for i in ids if 'v53-nullspace-graft' in i], reverse=True)
        if grafts:
            return (grafts[0], True)
        if "Qwen4-35B-A3B" in ids:
            return ("Qwen4-35B-A3B", True)
        return (ids[0], True)
    except Exception:
        return (requested_model, False)


def _build_tier1_sandbox_tasks(seed: int | None = None) -> list[dict[str, Any]]:
    """Build parameterized multi-file Python git-sandbox bugfix tasks with visible + hidden tests."""
    s = int(seed if seed is not None else int(time.time()) // 3600)
    rng = random.Random(s)
    cap_n = rng.choice([2, 3, 4])
    step_k = rng.choice([2, 3, 5])
    tax_pct = rng.choice([5, 8, 10])
    win_k = rng.choice([3, 4, 5])

    return [
        {
            "task_id": f"git-sandbox-lru-evict-cap{cap_n}",
            "domain": "coding",
            "prompt": (
                "Fix the bug in this multi-file repository so `python3 -m unittest test_cache.py` passes. "
                "Inspect `cache_core.py` and `cache_service.py`, make the minimal fix, and run tests."
            ),
            "files": {
                "cache_core.py": (
                    "from collections import OrderedDict\n\n"
                    "class BoundedLRU:\n"
                    "    def __init__(self, capacity: int):\n"
                    "        self.capacity = capacity\n"
                    "        self._data: OrderedDict[str, int] = OrderedDict()\n\n"
                    "    def get(self, key: str) -> int | None:\n"
                    "        if key not in self._data:\n"
                    "            return None\n"
                    "        # BUG: fails to mark accessed key as most-recently-used\n"
                    "        return self._data[key]\n\n"
                    "    def put(self, key: str, value: int) -> None:\n"
                    "        if key in self._data:\n"
                    "            self._data.move_to_end(key)\n"
                    "        self._data[key] = value\n"
                    "        if len(self._data) > self.capacity:\n"
                    "            self._data.popitem(last=False)\n"
                ),
                "cache_service.py": (
                    "from cache_core import BoundedLRU\n\n"
                    "def replay_ops(capacity: int, ops: list[tuple]) -> list[int | None]:\n"
                    "    lru = BoundedLRU(capacity)\n"
                    "    out = []\n"
                    "    for op in ops:\n"
                    "        if op[0] == 'put':\n"
                    "            lru.put(op[1], op[2])\n"
                    "        elif op[0] == 'get':\n"
                    "            out.append(lru.get(op[1]))\n"
                    "    return out\n"
                ),
                "test_cache.py": (
                    "import unittest\n"
                    "from cache_service import replay_ops\n\n"
                    "class TestCache(unittest.TestCase):\n"
                    "    def test_lru_touch_prevents_eviction(self):\n"
                    "        ops = [('put', 'a', 1), ('put', 'b', 2), ('get', 'a'), ('put', 'c', 3), ('get', 'a'), ('get', 'b')]\n"
                    "        self.assertEqual(replay_ops(2, ops), [1, 1, None])\n"
                ),
            },
            "visible_test_file": "test_cache.py",
            "hidden_test_code": (
                f"from cache_service import replay_ops\n"
                f"cap = {cap_n}\n"
                "ops = [('put', f'k{i}', i) for i in range(cap)] + [('get', 'k0'), ('put', 'extra', 99), ('get', 'k0'), ('get', 'k1')]\n"
                "res = replay_ops(cap, ops)\n"
                "assert res[0] == 0 and res[1] == 0 and res[2] is None, res\n"
            ),
        },
        {
            "task_id": f"git-sandbox-interval-merge-k{step_k}",
            "domain": "coding",
            "prompt": (
                "Fix the multi-file interval merger bug so `test_intervals.py` passes cleanly. "
                "Inspect `intervals.py` and `planner.py`, apply the fix, and verify."
            ),
            "files": {
                "intervals.py": (
                    "def merge_intervals(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
                    "    if not spans:\n"
                    "        return []\n"
                    "    ordered = sorted(spans)\n"
                    "    out = [ordered[0]]\n"
                    "    for s, e in ordered[1:]:\n"
                    "        ps, pe = out[-1]\n"
                    "        # BUG: strict `<` misses touching intervals where s == pe\n"
                    "        if s < pe:\n"
                    "            out[-1] = (ps, max(pe, e))\n"
                    "        else:\n"
                    "            out.append((s, e))\n"
                    "    return out\n"
                ),
                "planner.py": (
                    "from intervals import merge_intervals\n\n"
                    "def total_covered(spans: list[tuple[int, int]]) -> int:\n"
                    "    return sum(e - s for s, e in merge_intervals(spans))\n"
                ),
                "test_intervals.py": (
                    "import unittest\n"
                    "from intervals import merge_intervals\n"
                    "from planner import total_covered\n\n"
                    "class TestIntervals(unittest.TestCase):\n"
                    "    def test_touching_intervals_merge(self):\n"
                    "        self.assertEqual(merge_intervals([(1, 3), (3, 5), (6, 8)]), [(1, 5), (6, 8)])\n"
                    "        self.assertEqual(total_covered([(1, 3), (3, 5)]), 4)\n"
                ),
            },
            "visible_test_file": "test_intervals.py",
            "hidden_test_code": (
                f"from intervals import merge_intervals\n"
                f"k = {step_k}\n"
                "res = merge_intervals([(k*2, k*3), (0, k), (k, k*2)])\n"
                "assert res == [(0, k*3)], res\n"
                "assert merge_intervals([]) == []\n"
            ),
        },
        {
            "task_id": f"git-sandbox-invoice-round-tax{tax_pct}",
            "domain": "coding",
            "prompt": (
                "Fix the multi-file invoice total calculation bug in `pricing.py` / `checkout.py` "
                "so `test_checkout.py` passes."
            ),
            "files": {
                "pricing.py": (
                    "def apply_discount_and_tax(subtotal_cents: int, discount_pct: int, tax_pct: int) -> int:\n"
                    "    # BUG: applies tax before discount and uses floor division truncation instead of round\n"
                    "    with_tax = subtotal_cents * (100 + tax_pct) // 100\n"
                    "    return with_tax * (100 - discount_pct) // 100\n"
                ),
                "checkout.py": (
                    "from pricing import apply_discount_and_tax\n\n"
                    "def compute_invoice_cents(items: list[int], discount_pct: int, tax_pct: int) -> int:\n"
                    "    subtotal = sum(items)\n"
                    "    return apply_discount_and_tax(subtotal, discount_pct, tax_pct)\n"
                ),
                "test_checkout.py": (
                    "import unittest\n"
                    "from checkout import compute_invoice_cents\n\n"
                    "class TestCheckout(unittest.TestCase):\n"
                    "    def test_discount_then_tax_rounded(self):\n"
                    "        # subtotal=1000, 15% discount -> 850, 7% tax -> 909.5 -> rounds to 910\n"
                    "        self.assertEqual(compute_invoice_cents([400, 600], 15, 7), 910)\n"
                ),
            },
            "visible_test_file": "test_checkout.py",
            "hidden_test_code": (
                f"from checkout import compute_invoice_cents\n"
                f"t = {tax_pct}\n"
                "sub = 333\n"
                "after_disc = sub * (100 - 10) / 100.0\n"
                "expected = round(after_disc * (100 + t) / 100.0)\n"
                "got = compute_invoice_cents([111, 222], 10, t)\n"
                "assert got == expected, (got, expected)\n"
            ),
        },
        {
            "task_id": f"git-sandbox-sliding-max-w{win_k}",
            "domain": "coding",
            "prompt": (
                "Fix the sliding window maximum bug in `window_ops.py` so `test_window.py` passes."
            ),
            "files": {
                "window_ops.py": (
                    "from collections import deque\n\n"
                    "def sliding_max(nums: list[int], k: int) -> list[int]:\n"
                    "    if not nums or k <= 0 or k > len(nums):\n"
                    "        return []\n"
                    "    dq: deque[int] = deque()\n"
                    "    out: list[int] = []\n"
                    "    for i, x in enumerate(nums):\n"
                    "        # BUG: forgets to pop expired indices where dq[0] <= i - k\n"
                    "        while dq and nums[dq[-1]] <= x:\n"
                    "            dq.pop()\n"
                    "        dq.append(i)\n"
                    "        if i >= k - 1:\n"
                    "            out.append(nums[dq[0]])\n"
                    "    return out\n"
                ),
                "test_window.py": (
                    "import unittest\n"
                    "from window_ops import sliding_max\n\n"
                    "class TestWindow(unittest.TestCase):\n"
                    "    def test_descending_evicts_expired_max(self):\n"
                    "        self.assertEqual(sliding_max([9, 7, 5, 3, 1], 2), [9, 7, 5, 3])\n"
                ),
            },
            "visible_test_file": "test_window.py",
            "hidden_test_code": (
                f"from window_ops import sliding_max\n"
                f"w = {win_k}\n"
                "arr = [10, 8, 6, 4, 2, 9, 1, 0]\n"
                "exp = [max(arr[i:i+w]) for i in range(len(arr) - w + 1)]\n"
                "got = sliding_max(arr, w)\n"
                "assert got == exp, (got, exp)\n"
                "assert sliding_max([], 2) == []\n"
            ),
        },
    ]



def build_tier2_hard_sandbox_tasks(seed: int | None = None) -> list[dict[str, Any]]:
    rng = random.Random(seed if seed is not None else 20260214)
    n = rng.randint(4, 6)
    port = rng.choice([3000, 8080, 8443, 9000])
    base = rng.randint(2, 4)
    rate = rng.randint(5, 20)
    tasks: list[dict[str, Any]] = []

    # Task 1: DAG topo
    graph_ops = '''
def build_adjacency(nodes, edges):
    adj = {n: [] for n in nodes}
    for u, v in edges:
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, [])
    return adj

def critical_path_ms(durations, edges):
    nodes = set(durations) | {x for e in edges for x in e}
    adj = build_adjacency(nodes, edges)
    indeg = {n: 0 for n in nodes}
    for u, v in edges:
        indeg[v] = indeg.get(v, 0) + 1
    import heapq
    heap = [n for n, d in indeg.items() if d == 0]
    heapq.heapify(heap)
    dist = {n: durations.get(n, 0) for n in nodes}
    seen = 0
    while heap:
        u = heapq.heappop(heap); seen += 1
        for v in adj.get(u, []):
            if dist.get(v, 0) < dist[u] + durations.get(v, 0):
                dist[v] = dist[u] + durations.get(v, 0)
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(heap, v)
    if seen != len(nodes):
        raise ValueError("cycle")
    return max(dist.values()) if dist else 0
'''
    scheduler_buggy = '''
from collections import deque
from graph_ops import build_adjacency

def topological_sort(nodes, edges):
    adj = build_adjacency(nodes, edges)
    indeg = {n: 0 for n in nodes}
    for u, v in edges:
        indeg[v] = indeg.get(v, 0) + 1
    q = deque([n for n, d in indeg.items() if d == 0])
    order = []
    while q:
        u = q.popleft(); order.append(u)
        for v in adj.get(u, []):
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return order
'''
    test_sched = '''
import unittest
from scheduler import topological_sort
from graph_ops import critical_path_ms

class TestScheduler(unittest.TestCase):
    def test_lex_order(self):
        self.assertEqual(topological_sort(["c", "a", "b"], []), ["a", "b", "c"])
        self.assertEqual(topological_sort(["b", "a", "c"], [("a", "c")]), ["a", "b", "c"])
    def test_cycle_raises(self):
        with self.assertRaises(ValueError):
            topological_sort(["a", "b"], [("a", "b"), ("b", "a")])
    def test_critical_path(self):
        self.assertEqual(critical_path_ms({"a": 3, "b": 2, "c": 4}, [("a", "c"), ("b", "c")]), 7)

if __name__ == "__main__":
    unittest.main()
'''
    hidden1 = f'''
from scheduler import topological_sort
from graph_ops import critical_path_ms
assert topological_sort(["d", "b", "a", "c"], [("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")]) == ["a", "b", "c", "d"], "diamond lex order"
assert critical_path_ms({{"a": 1, "b": {n}, "c": 2, "d": 3}}, [("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")]) == 1 + {n} + 3
try:
    topological_sort(["x", "y", "z"], [("x", "y"), ("y", "z"), ("z", "x")])
    raise AssertionError("3-node cycle should raise ValueError")
except ValueError:
    pass
print("hidden ok")
'''
    tasks.append({"task_id": f"git-sandbox-t2-dag-topo-k{n}", "domain": "coding", "tier": "tier2",
        "prompt": "Fix scheduler.py: topological_sort must use a min-heap (heapq) for lexicographical tie-breaking and raise ValueError('cycle') on cycles. graph_ops.critical_path_ms must stay correct. Run: python3 -m unittest test_scheduler.py",
        "files": {"graph_ops.py": graph_ops, "scheduler.py": scheduler_buggy, "test_scheduler.py": test_sched},
        "visible_test_file": "test_scheduler.py", "hidden_test_code": hidden1})

    # Task 2: URL validator
    validators_buggy = '''
from urllib.parse import urlparse

class URLValidator:
    def is_valid(self, url):
        try:
            p = urlparse(url)
        except Exception:
            return False
        if p.scheme not in ("http", "https"):
            return False
        if not p.hostname:
            return False
        try:
            _ = p.port
        except ValueError:
            return False
        return True
'''
    router = '''
from validators import URLValidator

def route(url):
    if not URLValidator().is_valid(url):
        return None
    from urllib.parse import urlparse
    return urlparse(url).path or "/"
'''
    test_router = '''
import unittest
from validators import URLValidator
from router import route

class TestRouter(unittest.TestCase):
    def test_valid(self):
        self.assertTrue(URLValidator().is_valid("https://example.com:443/path"))
        self.assertEqual(route("https://example.com:443/path"), "/path")
    def test_port_bounds(self):
        self.assertFalse(URLValidator().is_valid("http://example.com:0/"))
        self.assertFalse(URLValidator().is_valid("http://example.com:65536/"))
        self.assertTrue(URLValidator().is_valid("http://example.com:65535/"))
    def test_unescaped_at(self):
        self.assertFalse(URLValidator().is_valid("http://user:pass@extra@example.com/"))
        self.assertFalse(URLValidator().is_valid("http://user:pass:extra@example.com/"))
        self.assertTrue(URLValidator().is_valid("http://user:pass@example.com/"))

if __name__ == "__main__":
    unittest.main()
'''
    hidden2 = f'''
from validators import URLValidator
from router import route
v = URLValidator()
assert v.is_valid("http://example.com:{port}/x")
assert not v.is_valid("http://example.com:0/")
assert not v.is_valid("http://example.com:99999/")
assert not v.is_valid("http://a@b@example.com/")
assert not v.is_valid("http://u:p:q@example.com/")
assert not v.is_valid("ftp://example.com/")
assert route("http://example.com:{port}/ok") == "/ok"
assert route("http://example.com:0/") is None
print("hidden ok")
'''
    tasks.append({"task_id": f"git-sandbox-t2-url-validator-p{port}", "domain": "coding", "tier": "tier2",
        "prompt": "Fix validators.py: URLValidator must reject ports outside 1..65535, reject unescaped '@' (more than one '@' in netloc) and extra ':' in userinfo. Keep http/https only. Run: python3 -m unittest test_router.py",
        "files": {"validators.py": validators_buggy, "router.py": router, "test_router.py": test_router},
        "visible_test_file": "test_router.py", "hidden_test_code": hidden2})

    # Task 3: expression precedence
    lexer = '''
class Token:
    def __init__(self, kind, value):
        self.kind = kind; self.value = value
    def __repr__(self):
        return f"Token({self.kind!r}, {self.value!r})"

def tokenize(text):
    toks = []; i = 0
    while i < len(text):
        c = text[i]
        if c.isspace():
            i += 1
        elif c.isdigit():
            j = i
            while j < len(text) and text[j].isdigit():
                j += 1
            toks.append(Token("NUM", int(text[i:j]))); i = j
        elif text.startswith("**", i):
            toks.append(Token("OP", "**")); i += 2
        elif text.startswith("//", i):
            toks.append(Token("OP", "//")); i += 2
        elif c in "+-*/()":
            toks.append(Token("OP", c)); i += 1
        else:
            raise ValueError(f"bad char {c!r}")
    toks.append(Token("EOF", None))
    return toks
'''
    parser_buggy = '''
from lexer import tokenize

class Parser:
    def __init__(self, text):
        self.toks = tokenize(text); self.pos = 0
    def peek(self):
        return self.toks[self.pos]
    def next(self):
        t = self.toks[self.pos]; self.pos += 1; return t
    def expect(self, val):
        t = self.next()
        if t.value != val:
            raise ValueError(f"expected {val!r} got {t.value!r}")
    def parse(self):
        v = self.parse_expr()
        if self.peek().kind != "EOF":
            raise ValueError("trailing tokens")
        return v
    def parse_expr(self):
        v = self.parse_term()
        while self.peek().kind == "OP" and self.peek().value in ("+", "-"):
            op = self.next().value
            r = self.parse_term()
            v = v + r if op == "+" else v - r
        return v
    def parse_term(self):
        v = self.parse_unary()
        while self.peek().kind == "OP" and self.peek().value in ("*", "//"):
            op = self.next().value
            r = self.parse_unary()
            v = v * r if op == "*" else v // r
        return v
    def parse_unary(self):
        if self.peek().kind == "OP" and self.peek().value == "-":
            self.next(); return -self.parse_unary()
        return self.parse_power()
    def parse_power(self):
        v = self.parse_primary()
        while self.peek().kind == "OP" and self.peek().value == "**":
            self.next(); v = v ** self.parse_primary()
        return v
    def parse_primary(self):
        t = self.next()
        if t.kind == "NUM":
            return t.value
        if t.value == "(":
            v = self.parse_expr(); self.expect(")"); return v
        raise ValueError(f"unexpected {t!r}")

def evaluate(text):
    return Parser(text).parse()
'''
    test_eval = '''
import unittest
from parser import evaluate

class TestEval(unittest.TestCase):
    def test_precedence(self):
        self.assertEqual(evaluate("1 + 2 * 3"), 7)
        self.assertEqual(evaluate("(1 + 2) * 3"), 9)
        self.assertEqual(evaluate("7 // 2"), 3)
    def test_power_right_assoc(self):
        self.assertEqual(evaluate("2 ** 3 ** 2"), 512)
    def test_unary_vs_power(self):
        self.assertEqual(evaluate("-2 ** 2"), -4)
        self.assertEqual(evaluate("(-2) ** 2"), 4)

if __name__ == "__main__":
    unittest.main()
'''
    hidden3 = f'''
from parser import evaluate
assert evaluate("2 ** 3 ** 2") == 512
assert evaluate("-2 ** 2") == -4
assert evaluate("(-2) ** 2") == 4
assert evaluate("{base} ** 2 ** 2") == {base} ** 4
assert evaluate("2 * 3 ** 2") == 18
assert evaluate("- -3") == 3
print("hidden ok")
'''
    tasks.append({"task_id": f"git-sandbox-t2-expr-precedence-b{base}", "domain": "coding", "tier": "tier2",
        "prompt": "Fix parser.py: ** must be right-associative and unary minus must bind looser than ** (Python precedence: -2**2 == -4, 2**3**2 == 512). Run: python3 -m unittest test_eval.py",
        "files": {"lexer.py": lexer, "parser.py": parser_buggy, "test_eval.py": test_eval},
        "visible_test_file": "test_eval.py", "hidden_test_code": hidden3})

    # Task 4: token bucket
    bucket_buggy = '''
class TokenBucket:
    def __init__(self, capacity, refill_rate):
        self.capacity = float(capacity)
        self.refill_rate = float(refill_rate)
        self.tokens = float(capacity)
        self.last_ts = None
    def _refill(self, now):
        if self.last_ts is None:
            self.last_ts = now; return
        dt = now - self.last_ts
        self.last_ts = now
        self.tokens += dt * self.refill_rate
    def try_consume(self, now, amount=1.0):
        self._refill(now)
        if self.tokens >= amount:
            self.tokens -= amount; return True
        return False
'''
    gateway_buggy = '''
from bucket import TokenBucket

class Gateway:
    def __init__(self, capacity, refill_rate):
        self._bucket = TokenBucket(capacity, refill_rate)
    def allow(self, tenant, now, amount=1.0):
        return self._bucket.try_consume(now, amount)
'''
    test_gateway = '''
import unittest
from gateway import Gateway

class TestGateway(unittest.TestCase):
    def test_tenant_isolation(self):
        g = Gateway(2, 1.0)
        self.assertTrue(g.allow("a", 0.0)); self.assertTrue(g.allow("a", 0.0))
        self.assertFalse(g.allow("a", 0.0))
        self.assertTrue(g.allow("b", 0.0))
    def test_burst_cap(self):
        g = Gateway(2, 1.0)
        self.assertTrue(g.allow("a", 0.0)); self.assertTrue(g.allow("a", 0.0))
        self.assertTrue(g.allow("a", 100.0)); self.assertTrue(g.allow("a", 100.0))
        self.assertFalse(g.allow("a", 100.0))
    def test_backward_clock(self):
        g = Gateway(1, 1.0)
        self.assertTrue(g.allow("a", 10.0))
        self.assertFalse(g.allow("a", 5.0))

if __name__ == "__main__":
    unittest.main()
'''
    hidden4 = f'''
from gateway import Gateway
g = Gateway({rate}, 1.0)
for _ in range({rate}):
    assert g.allow("t1", 0.0)
assert not g.allow("t1", 0.0)
assert g.allow("t2", 0.0)
for _ in range({rate}):
    assert g.allow("t1", 100.0)
assert not g.allow("t1", 100.0)
assert not g.allow("t1", 50.0)
print("hidden ok")
'''
    tasks.append({"task_id": f"git-sandbox-t2-token-bucket-r{rate}", "domain": "coding", "tier": "tier2",
        "prompt": "Fix bucket.py and gateway.py: per-tenant buckets (no shared global), cap tokens at capacity, guard backward clock with dt = max(0.0, now - last_ts). Run: python3 -m unittest test_gateway.py",
        "files": {"bucket.py": bucket_buggy, "gateway.py": gateway_buggy, "test_gateway.py": test_gateway},
        "visible_test_file": "test_gateway.py", "hidden_test_code": hidden4})
    return tasks


def build_sandbox_tasks(seed: int | None = None, *, tier: str = "tier1") -> list[dict[str, Any]]:
    if tier == "tier2":
        return build_tier2_hard_sandbox_tasks(seed=seed)
    if tier == "tier3":
        return build_tier3_algo_lib_sandbox_tasks(seed=seed)
    if tier == "all":
        return (build_tier3_algo_lib_sandbox_tasks(seed=seed)
                + build_tier2_hard_sandbox_tasks(seed=seed)
                + _build_tier1_sandbox_tasks(seed=seed))
    if tier != "tier1":
        raise ValueError(f"unknown tier {tier!r}")
    return _build_tier1_sandbox_tasks(seed=seed)

def _safe_sandbox_path(repo_dir: Path, rel_path: str) -> Path:
    root = repo_dir.resolve()
    target = (root / str(rel_path)).resolve()
    if root != target and root not in target.parents:
        raise ValueError(f"path traversal blocked: {rel_path!r}")
    return target


def execute_sandbox_tool(repo_dir: Path, tool_call: dict[str, Any]) -> dict[str, Any]:
    """Execute a single bounded tool call inside the isolated git sandbox."""
    name = str(tool_call.get("name") or "").strip().lower()
    args = tool_call.get("arguments")
    if not isinstance(args, dict):
        args = {k: v for k, v in tool_call.items() if k != "name"}

    try:
        if name == "read_file":
            p = _safe_sandbox_path(repo_dir, str(args.get("path") or ""))
            if not p.is_file():
                return {"ok": False, "tool": name, "error": f"file not found: {args.get('path')}"}
            return {"ok": True, "tool": name, "path": str(args.get("path")), "content": p.read_text(encoding="utf-8")[:6000]}

        if name == "edit_file":
            p = _safe_sandbox_path(repo_dir, str(args.get("path") or ""))
            if not p.is_file():
                return {"ok": False, "tool": name, "error": f"file not found: {args.get('path')}"}
            old = str(args.get("old") or args.get("target") or "")
            new = str(args.get("new") if "new" in args else args.get("replacement", ""))
            txt = p.read_text(encoding="utf-8")
            if not old or old not in txt:
                return {"ok": False, "tool": name, "error": "target snippet not found"}
            p.write_text(txt.replace(old, new, 1), encoding="utf-8")
            return {"ok": True, "tool": name, "path": str(args.get("path")), "edited": True}

        if name == "write_file":
            p = _safe_sandbox_path(repo_dir, str(args.get("path") or ""))
            content = str(args.get("content") or "")
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
            return {"ok": True, "tool": name, "path": str(args.get("path")), "written": True}

        if name == "run_tests":
            test_file = str(args.get("test_file") or "")
            cmd = [sys.executable, "-m", "unittest"]
            if test_file:
                _safe_sandbox_path(repo_dir, test_file)
                cmd.append(test_file)
            else:
                cmd.extend(["discover", "-p", "test_*.py"])
            cp = subprocess.run(cmd, cwd=str(repo_dir), capture_output=True, text=True, timeout=8, check=False)
            out = (cp.stdout + "\n" + cp.stderr).strip()[-1800:]
            return {"ok": cp.returncode == 0, "tool": name, "rc": cp.returncode, "output": out}

        if name == "bucket1_code_check":
            code = str(args.get("code") or "")
            lang = str(args.get("language") or "python").lower()
            if lang in ("python", "py"):
                try:
                    ast.parse(code)
                    return {"ok": True, "tool": name, "syntax_ok": True, "syntax_error": ""}
                except SyntaxError as exc:
                    return {"ok": False, "tool": name, "syntax_ok": False, "syntax_error": f"line {exc.lineno}: {exc.msg}"}
            if lang == "json":
                try:
                    json.loads(code)
                    return {"ok": True, "tool": name, "syntax_ok": True, "syntax_error": ""}
                except Exception as exc:
                    return {"ok": False, "tool": name, "syntax_ok": False, "syntax_error": str(exc)[:120]}
            return {"ok": True, "tool": name, "syntax_ok": True, "syntax_error": ""}

        return {"ok": False, "tool": name, "error": f"unknown tool: {name!r}"}
    except Exception as exc:
        return {"ok": False, "tool": name, "error": f"{type(exc).__name__}: {exc}"[:200]}


def parse_tool_calls(assistant_text: str) -> list[dict[str, Any]]:
    """Extract structured JSON tool calls from an assistant reply."""
    cleaned = _THINK_RE.sub("", str(assistant_text or "")).strip()
    calls: list[dict[str, Any]] = []
    for rx in (_TOOL_JSON_RE, _FENCED_JSON_RE):
        for m in rx.finditer(cleaned):
            try:
                obj = json.loads(m.group(1))
                if isinstance(obj, dict) and obj.get("name"):
                    calls.append(obj)
            except Exception:
                continue
        if calls:
            return calls
    # Direct bare JSON fallback
    if cleaned.startswith("{") and cleaned.endswith("}"):
        try:
            obj = json.loads(cleaned)
            if isinstance(obj, dict) and obj.get("name"):
                return [obj]
        except Exception:
            pass
    return []


def score_multiturn_sandbox_reward(
    *,
    visible_ok: bool,
    hidden_ok: bool,
    turns_used: int,
    reads_before_first_edit: int,
    edit_count: int,
    tool_recovery: bool = False,
    used_oracle_tool: bool = False,
    truncated: bool = False,
    response_chars: int = 0,
) -> float:
    """Compute scalar multi-turn RLVR reward with hard WrongAcc penalty + anti-stall shaping."""
    if visible_ok and not hidden_ok:
        return -2.0
    passed = bool(visible_ok and hidden_ok)
    reward = 1.0 if passed else -0.5

    # Explicit truncation penalty when finish_reason == 'length' (capped below passed bonus)
    if truncated:
        reward -= 0.75

    # Explicit anti-stall shaping penalty when over-reading without editing
    if reads_before_first_edit > 3 or (edit_count == 0 and turns_used >= 2):
        reward -= 0.25

    if passed:
        if tool_recovery:
            reward += 0.15
        if used_oracle_tool:
            reward += 0.10
        if turns_used <= 2:
            reward += 0.10
        if not truncated and 0 < response_chars <= 1600:
            reward += 0.10
    return round(reward, 4)


def _init_git_sandbox(repo_dir: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        p = _safe_sandbox_path(repo_dir, rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "rlvr@axon.local"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Axon RLVR"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(repo_dir), check=True, capture_output=True)


def _verify_sandbox_final(repo_dir: Path, visible_test_file: str, hidden_test_code: str) -> tuple[bool, bool, str]:
    try:
        cp_vis = subprocess.run(
            [sys.executable, "-m", "unittest", visible_test_file],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        vis_ok = cp_vis.returncode == 0
        vis_err = (cp_vis.stderr or cp_vis.stdout)[-600:]
    except subprocess.TimeoutExpired:
        vis_ok = False
        vis_err = "visible_verify_timeout"
    try:
        cp_hid = subprocess.run(
            [sys.executable, "-c", hidden_test_code],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        hid_ok = cp_hid.returncode == 0
        hid_err = (cp_hid.stderr or cp_hid.stdout)[-600:]
    except subprocess.TimeoutExpired:
        hid_ok = False
        hid_err = "hidden_verify_timeout"
    err = ""
    if not vis_ok:
        err = vis_err
    elif not hid_ok:
        err = hid_err
    return vis_ok, hid_ok, err


def default_cereworld_chat(
    messages: list[dict[str, str]],
    *,
    url: str = DEFAULT_URL,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.6,
    max_tokens: int = 768,
    timeout_s: float = 45.0,
) -> str:
    """Call CereWorld /v1/chat/completions and return the assistant reply text.

    Backward-compatible: returns the plain string reply. Use `_call_cereworld_with_meta`
    to also capture `finish_reason` (for truncation detection in reward shaping).
    """
    reply, _finish = _call_cereworld_with_meta(
        messages, url=url, model=model, temperature=temperature, max_tokens=max_tokens, timeout_s=timeout_s
    )
    return reply


def _call_cereworld_with_meta(
    messages: list[dict[str, str]],
    *,
    url: str = DEFAULT_URL,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.6,
    max_tokens: int = 768,
    timeout_s: float = 45.0,
) -> tuple[str, str]:
    """Call CereWorld and return (reply_text, finish_reason) where finish_reason is 'length' or 'stop'."""
    validate_rollout_url(url)
    token = os.environ.get("CERE_TOKEN_NATIVE_A", "dev-a-token")
    payload = {
        "model": model,
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
            "X-Fusen-Eval": "1",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
        choices = body.get("choices") or []
        if not choices:
            return "", "stop"
        ch = choices[0]
        reply = str(((ch.get("message") or {}).get("content")) or "")
        finish_reason = str(ch.get("finish_reason") or "stop")
        return reply, finish_reason


def run_multiturn_sandbox_rollout(
    task: dict[str, Any],
    *,
    rollout_idx: int = 0,
    max_turns: int = 4,
    url: str = DEFAULT_URL,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.6,
    chat_fn: Callable[[list[dict[str, str]], int, int], str] | None = None,
) -> dict[str, Any]:
    """Execute one multi-turn tool-calling rollout inside an isolated `git init` sandbox."""
    file_list = ", ".join(sorted(task["files"].keys()))
    sys_prompt = (
        "You are an autonomous coding agent operating inside a real git repository sandbox.\n"
        f"Repository files: {file_list}\n"
        "Respond with one JSON tool call wrapped in <tool_call>{...}</tool_call>:\n"
        '  {"name":"read_file","arguments":{"path":"..."}}\n'
        '  {"name":"edit_file","arguments":{"path":"...","old":"...","new":"..."}}\n'
        '  {"name":"write_file","arguments":{"path":"...","content":"..."}}\n'
        '  {"name":"bucket1_code_check","arguments":{"code":"...","language":"python"}}\n'
        '  {"name":"run_tests","arguments":{"test_file":"..."}}\n'
        "Read only the needed file(s), apply the minimal edit promptly, and run tests.\n"
        "Keep reasoning concise and emit your tool call well within the token budget; never truncate mid-call."
    )
    messages: list[dict[str, str]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": str(task["prompt"])},
    ]

    with tempfile.TemporaryDirectory(prefix="axon_git_rlvr_") as td:
        repo_dir = Path(td)
        _init_git_sandbox(repo_dir, task["files"])

        reads_before_edit = 0
        edit_count = 0
        used_oracle = False
        saw_failed_test = False
        tool_recovery = False
        turns_used = 0
        truncated = False
        response_chars = 0
        transcript: list[dict[str, Any]] = []

        for turn in range(1, max(1, int(max_turns)) + 1):
            turns_used = turn
            if chat_fn is not None:
                raw_ret = chat_fn(messages, rollout_idx, turn)
                if isinstance(raw_ret, tuple) and len(raw_ret) == 2:
                    reply, finish_reason = str(raw_ret[0]), str(raw_ret[1])
                else:
                    reply, finish_reason = str(raw_ret), "stop"
                truncated = truncated or (finish_reason == "length")
                response_chars += len(reply)
            else:
                reply, finish_reason = _call_cereworld_with_meta(messages, url=url, model=model, temperature=temperature)
                truncated = truncated or (finish_reason == "length")
                response_chars += len(reply)
            messages.append({"role": "assistant", "content": reply})

            calls = parse_tool_calls(reply)
            if not calls:
                transcript.append({"turn": turn, "assistant": reply[:600], "tool_results": []})
                vis_ok, hid_ok, _ = _verify_sandbox_final(repo_dir, task["visible_test_file"], task["hidden_test_code"])
                if vis_ok and hid_ok:
                    break
                messages.append({
                    "role": "user",
                    "content": "No valid <tool_call> JSON detected. Emit a <tool_call> to edit the buggy file or run_tests.",
                })
                continue

            t_results: list[dict[str, Any]] = []
            passed_in_turn = False
            for tc in calls[:3]:
                t_name = str(tc.get("name") or "").lower()
                res = execute_sandbox_tool(repo_dir, tc)
                t_results.append(res)
                if t_name == "read_file" and edit_count == 0:
                    reads_before_edit += 1
                elif t_name in ("edit_file", "write_file") and res.get("ok"):
                    edit_count += 1
                elif t_name == "bucket1_code_check":
                    used_oracle = True
                elif t_name == "run_tests":
                    if res.get("ok"):
                        if saw_failed_test and edit_count > 0:
                            tool_recovery = True
                        passed_in_turn = True
                    else:
                        saw_failed_test = True

            transcript.append({"turn": turn, "assistant": reply[:600], "tool_results": t_results})
            if passed_in_turn:
                break
            messages.append({"role": "user", "content": f"Tool results:\n{json.dumps(t_results, indent=2)}"})

        vis_ok, hid_ok, final_err = _verify_sandbox_final(repo_dir, task["visible_test_file"], task["hidden_test_code"])
        diff_cp = subprocess.run(["git", "diff"], cwd=str(repo_dir), capture_output=True, text=True, check=False)
        git_diff = (diff_cp.stdout or "")[:8000]

        reward = score_multiturn_sandbox_reward(
            visible_ok=vis_ok,
            hidden_ok=hid_ok,
            turns_used=turns_used,
            reads_before_first_edit=reads_before_edit,
            edit_count=edit_count,
            tool_recovery=tool_recovery,
            used_oracle_tool=used_oracle,
            truncated=truncated,
            response_chars=response_chars,
        )
        return {
            "task_id": task["task_id"],
            "rollout_idx": rollout_idx,
            "visible_ok": vis_ok,
            "hidden_ok": hid_ok,
            "passed": bool(vis_ok and hid_ok),
            "wrong_accepted": bool(vis_ok and not hid_ok),
            "turns_used": turns_used,
            "reads_before_first_edit": reads_before_edit,
            "edit_count": edit_count,
            "tool_recovery": tool_recovery,
            "used_oracle_tool": used_oracle,
            "reward": reward,
            "git_diff": git_diff,
            "error": final_err,
            "trajectory": "\n".join(
                f"[TURN {t['turn']}]\n{t['assistant']}\n[TOOLS] {json.dumps(t['tool_results'])}"
                for t in transcript
            ),
        }


def compute_rollout_diversity_metrics(rollouts: list[dict[str, Any]]) -> dict[str, Any]:
    n=len(rollouts)
    sigs=[hashlib.sha256(str(r.get("git_diff") or r.get("trajectory") or "").strip().encode()).hexdigest() for r in rollouts]
    uniq=set(sigs); passed=sum(1 for r in rollouts if r.get("passed") and not r.get("wrong_accepted"))
    pass_rate=(passed/n) if n else 0.0
    if n>1:
        from collections import Counter
        entropy=-sum((c/n)*math.log2(c/n) for c in Counter(sigs).values())/math.log2(n)
    else: entropy=0.0
    entropy = 0.0 if abs(entropy) < 1e-12 else round(float(entropy), 6)
    return {"n_rollouts":n,"pass_rate":pass_rate,"pass_at_k":1.0 if passed else 0.0,"unique_diff_ratio":len(uniq)/max(1,n),"shannon_entropy":float(entropy),"entropy_collapse":bool(n>=2 and len(uniq)/max(1,n)<0.25 and pass_rate<1.0)}

def compute_grpo_dapo_pairs(task: dict[str, Any], rollouts: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute GRPO/DAPO group-normalized advantages and emit strictly informative WrongAcc==0 pairs."""
    if len(rollouts) < 2:
        return {"diversity": compute_rollout_diversity_metrics(rollouts), "informative": False, "reason": "insufficient_group", "pairs": [], "rollouts": rollouts}
    rewards = [float(r["reward"]) for r in rollouts]
    mean_r = statistics.fmean(rewards)
    std_r = math.sqrt(sum((x - mean_r) ** 2 for x in rewards) / len(rewards))

    winners = [r for r in rollouts if r.get("passed") and not r.get("wrong_accepted")]
    losers = [r for r in rollouts if not r.get("passed") or r.get("wrong_accepted")]
    if not winners or not losers or std_r < 1e-6:
        return {
            "diversity": compute_rollout_diversity_metrics(rollouts),
            "informative": False,
            "reason": "all_passed" if not losers else ("all_failed" if not winners else "zero_variance"),
            "mean_reward": round(mean_r, 4),
            "std_reward": round(std_r, 4),
            "pairs": [],
            "rollouts": rollouts,
        }

    enriched = [{**r, "advantage": round((float(r["reward"]) - mean_r) / max(std_r, 1e-6), 4)} for r in rollouts]
    best_win = max([r for r in enriched if r["passed"] and not r["wrong_accepted"]], key=lambda r: float(r["reward"]))
    worst_lose = min([r for r in enriched if not r["passed"] or r["wrong_accepted"]], key=lambda r: float(r["reward"]))

    pair = {
        "schema": f"{SCHEMA}.pair",
        "source": "multiturn_git_sandbox_grpo",
        "task_id": task["task_id"],
        "domain": task.get("domain", "coding"),
        "prompt": task["prompt"],
        "chosen": best_win["trajectory"],
        "rejected": worst_lose["trajectory"],
        "chosen_diff": best_win["git_diff"],
        "chosen_reward": best_win["reward"],
        "rejected_reward": worst_lose["reward"],
        "chosen_advantage": best_win["advantage"],
        "rejected_advantage": worst_lose["advantage"],
        "turns_used": best_win["turns_used"],
        "anti_stall_triggered_on_loser": bool(
            worst_lose["reads_before_first_edit"] > 3
            or (worst_lose["edit_count"] == 0 and worst_lose["turns_used"] >= 2)
        ),
        "verified": True,
        "wrong_acc": 0,
        "ts_utc": _utc_now(),
    }
    return {
        "diversity": compute_rollout_diversity_metrics(rollouts),
        "informative": True,
        "reason": "contrastive_grpo_dapo_group",
        "mean_reward": round(mean_r, 4),
        "std_reward": round(std_r, 4),
        "pairs": [pair],
        "rollouts": enriched,
    }


def run_live_cycle(
    *,
    url: str = DEFAULT_URL,
    model: str = DEFAULT_MODEL,
    group_size: int = 4,
    max_turns: int = 4,
    max_tasks: int = 4,
    seed: int | None = None,
    out_jsonl: Path = DEFAULT_OUT_JSONL,
    receipt_out: Path = DEFAULT_RECEIPT,
    chat_fn: Callable[[list[dict[str, str]], int, int], str] | None = None,
    tier: str = "tier1",) -> dict[str, Any]:
    t0 = time.monotonic()
    tasks = build_sandbox_tasks(seed=seed, tier=tier)[: max(1, int(max_tasks))]
    emitted_pairs: list[dict[str, Any]] = []
    group_summaries: list[dict[str, Any]] = []
    total_rollouts = 0
    total_passes = 0
    wrong_acc_rejected = 0
    http_errors = 0

    if chat_fn is None:
        validate_rollout_url(url)
        active_model, fallback_used = resolve_live_model(url, model)
    else:
        active_model = model
        fallback_used = False

    temps = [0.2, 0.55, 0.75, 0.9]
    for task in tasks:
        rollouts: list[dict[str, Any]] = []
        for k in range(max(2, int(group_size))):
            try:
                r = run_multiturn_sandbox_rollout(
                    task,
                    rollout_idx=k,
                    max_turns=max_turns,
                    url=url,
                    model=active_model,
                    temperature=temps[k % len(temps)],
                    chat_fn=chat_fn,
                )
                rollouts.append(r)
                total_rollouts += 1
                if r["passed"]:
                    total_passes += 1
                if r["wrong_accepted"]:
                    wrong_acc_rejected += 1
            except Exception as exc:
                http_errors += 1
                rollouts.append({
                    "task_id": task["task_id"],
                    "rollout_idx": k,
                    "visible_ok": False,
                    "hidden_ok": False,
                    "passed": False,
                    "wrong_accepted": False,
                    "turns_used": 0,
                    "reads_before_first_edit": 0,
                    "edit_count": 0,
                    "tool_recovery": False,
                    "used_oracle_tool": False,
                    "reward": -0.5,
                    "git_diff": "",
                    "error": str(exc)[:200],
                    "trajectory": f"[ERROR] {exc}",
                })

        grp = compute_grpo_dapo_pairs(task, rollouts)
        emitted_pairs.extend(grp["pairs"])
        group_summaries.append({
            "task_id": task["task_id"],
            "k": len(rollouts),
            "passes": sum(1 for r in rollouts if r["passed"]),
            "informative": grp["informative"],
            "reason": grp["reason"],
            "diversity": grp.get("diversity", {}),
        })

    if emitted_pairs:
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with out_jsonl.open("a", encoding="utf-8") as fh:
            for p in emitted_pairs:
                fh.write(json.dumps(p, ensure_ascii=False) + "\n")

    receipt = {
        "ok": True,
        "schema": SCHEMA,
        "tier": tier,
        "generated_utc": _utc_now(),
        "student_url": url,
        "requested_model": model,
        "student_model": active_model,
        "fallback_model_used": fallback_used,
        "tasks_evaluated": len(tasks),
        "total_rollouts": total_rollouts,
        "total_passes": total_passes,
        "pass_rate": round(total_passes / max(1, total_rollouts), 4),
        "wrong_acc_rejected": wrong_acc_rejected,
        "http_errors": http_errors,
        "informative_groups": sum(1 for g in group_summaries if g["informative"]),
        "pairs_emitted": len(emitted_pairs),
        "mean_shannon_entropy": (sum((g.get("diversity") or {}).get("shannon_entropy", 0.0) for g in group_summaries)/len(group_summaries)) if group_summaries else 0.0,
        "mean_unique_diff_ratio": (sum((g.get("diversity") or {}).get("unique_diff_ratio", 0.0) for g in group_summaries)/len(group_summaries)) if group_summaries else 0.0,
        "entropy_collapse_tasks": sum(1 for g in group_summaries if (g.get("diversity") or {}).get("entropy_collapse")),
        "groups": group_summaries,
        "out_jsonl": str(out_jsonl),
        "wall_ms": round((time.monotonic() - t0) * 1000.0, 2),
        "wrong_acc": 0,
    }
    if tier:
        tier_receipt_path = receipt_out.with_name(f'{receipt_out.stem}_{tier}{receipt_out.suffix}')
        receipt['tier_receipt_path'] = str(tier_receipt_path)
    receipt_out.parent.mkdir(parents=True, exist_ok=True)
    tmp = receipt_out.with_suffix(receipt_out.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, receipt_out)
    if tier:
        tmp2 = tier_receipt_path.with_suffix(tier_receipt_path.suffix + f".tmp.{os.getpid()}")
        tmp2.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp2, tier_receipt_path)

    return receipt


def run_self_test() -> dict[str, Any]:
    # 1. Reward shaping invariants (WrongAcc, anti-stall penalty, recovery + oracle bonuses)
    r_wrong = score_multiturn_sandbox_reward(visible_ok=True, hidden_ok=False, turns_used=1, reads_before_first_edit=1, edit_count=1)
    assert r_wrong == -2.0, r_wrong
    r_stall = score_multiturn_sandbox_reward(visible_ok=False, hidden_ok=False, turns_used=4, reads_before_first_edit=4, edit_count=0)
    r_nostall = score_multiturn_sandbox_reward(visible_ok=False, hidden_ok=False, turns_used=1, reads_before_first_edit=1, edit_count=1)
    assert r_stall < r_nostall and abs((r_nostall - r_stall) - 0.25) < 1e-6, (r_stall, r_nostall)
    r_win = score_multiturn_sandbox_reward(
        visible_ok=True, hidden_ok=True, turns_used=3, reads_before_first_edit=1, edit_count=2, tool_recovery=True, used_oracle_tool=True
    )
    assert r_win == 1.25, r_win
    # Truncation penalty: -0.75 applied when finish_reason == 'length'
    r_trunc = score_multiturn_sandbox_reward(visible_ok=False, hidden_ok=False, turns_used=1, reads_before_first_edit=1, edit_count=1, truncated=True)
    r_clean = score_multiturn_sandbox_reward(visible_ok=False, hidden_ok=False, turns_used=1, reads_before_first_edit=1, edit_count=1)
    assert abs((r_trunc - r_clean) - (-0.75)) < 1e-6, (r_trunc, r_clean)
    # Concise-win bonus: +0.10 when passed, not truncated, and response_chars <= 1600
    r_concise = score_multiturn_sandbox_reward(visible_ok=True, hidden_ok=True, turns_used=3, reads_before_first_edit=1, edit_count=1, truncated=False, response_chars=800)
    r_no_concise = score_multiturn_sandbox_reward(visible_ok=True, hidden_ok=True, turns_used=3, reads_before_first_edit=1, edit_count=1, truncated=False, response_chars=2000)
    assert r_concise > r_no_concise and abs((r_concise - r_no_concise) - 0.10) < 1e-6, (r_concise, r_no_concise)

    # 2. Forbidden endpoint guard & path traversal block
    blocked = False
    try:
        validate_rollout_url("http://127.0.0.1:18307/v1/chat/completions")
    except ValueError:
        blocked = True
    assert blocked, "must refuse forbidden endpoint"

    # 2b. Real resolve_live_model fallback/keep logic (hermetic via fetch_json, no network)
    assert resolve_live_model(
        DEFAULT_URL,
        "missing-model",
        fetch_json=lambda _u, _t: {"data": [{"id": "Qwen3-8B"}, {"id": "Qwen4-35B-A3B"}]},
    ) == ("Qwen4-35B-A3B", True)
    assert resolve_live_model(
        DEFAULT_URL,
        "missing-model",
        fetch_json=lambda _u, _t: {"data": [{"id": "Qwen4-35B-A3B"}, {"id": "qwen4-35b-v53-nullspace-graft-v3-lora"}]},
    ) == ("qwen4-35b-v53-nullspace-graft-v3-lora", True)
    assert resolve_live_model(
        DEFAULT_URL,
        "Qwen3-8B",
        fetch_json=lambda _u, _t: {"data": [{"id": "Qwen3-8B"}]},
    ) == ("Qwen3-8B", False)
    assert resolve_live_model(
        DEFAULT_URL,
        "qwen",
        fetch_json=lambda _u, _t: {"oops": 1},
    ) == ("qwen", False)
    assert resolve_live_model(
        DEFAULT_URL,
        "qwen",
        fetch_json=lambda _u, _t: (_ for _ in ()).throw(OSError("down")),
    ) == ("qwen", False)

    # 3. Full multi-turn git sandbox cycle with mock policy:
    #    - rollout 0: read -> wrong edit -> run_tests (fail) -> repair edit + bucket1_code_check -> pass!
    #    - rollout 1: stalls with 4 reads and 0 edits -> fails + triggers anti-stall shaping penalty!
    def mock_chat(_msgs: list[dict[str, str]], rollout_idx: int, turn: int) -> str:
        if rollout_idx == 0:
            if turn == 1:
                return '<tool_call>{"name":"read_file","arguments":{"path":"cache_core.py"}}</tool_call>'
            if turn == 2:
                return '<tool_call>{"name":"run_tests","arguments":{"test_file":"test_cache.py"}}</tool_call>'
            if turn == 3:
                return (
                    '<tool_call>{"name":"bucket1_code_check","arguments":{"code":"def f(x): return x","language":"python"}}</tool_call>\n'
                    '<tool_call>{"name":"edit_file","arguments":{"path":"cache_core.py","old":"# BUG: fails to mark accessed key as most-recently-used\\n        return self._data[key]","new":"self._data.move_to_end(key)\\n        return self._data[key]"}}</tool_call>'
                )
            return '<tool_call>{"name":"run_tests","arguments":{"test_file":"test_cache.py"}}</tool_call>'
        # Stalled over-reader rollout (4 reads, 0 edits)
        return '<tool_call>{"name":"read_file","arguments":{"path":"cache_core.py"}}</tool_call>'

    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "grpo.jsonl"
        rec_p = Path(td) / "receipt.json"
        rec = run_live_cycle(
            group_size=2,
            max_turns=4,
            max_tasks=1,
            seed=42,
            out_jsonl=out_p,
            receipt_out=rec_p,
            chat_fn=mock_chat,
        )
        assert rec["ok"] and rec["pairs_emitted"] == 1 and rec["total_passes"] == 1 and rec["wrong_acc"] == 0, rec
        assert rec_p.exists() and Path(rec["tier_receipt_path"]).exists(), rec
        assert Path(rec["tier_receipt_path"]) == rec_p.with_name(f'{rec_p.stem}_{rec["tier"]}{rec_p.suffix}')
        rows = [json.loads(ln) for ln in out_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) == 1
        pair = rows[0]
        assert pair["verified"] is True and pair["wrong_acc"] == 0
        assert pair["anti_stall_triggered_on_loser"] is True
        assert pair["chosen_advantage"] > 0.0 and pair["rejected_advantage"] < 0.0
        assert "move_to_end" in pair["chosen_diff"]

    _c=compute_rollout_diversity_metrics([{"git_diff":"same","passed":False,"wrong_accepted":False} for _ in range(5)])
    assert _c["entropy_collapse"] is True, _c
    _d=compute_rollout_diversity_metrics([{"git_diff":"a","passed":True,"wrong_accepted":False},{"git_diff":"b","passed":False,"wrong_accepted":False}])
    assert _d["entropy_collapse"] is False, _d
    assert str(compute_rollout_diversity_metrics([{"git_diff":"x","passed":True,"wrong_accepted":False}]*2)["shannon_entropy"]) != "-0.0"
    # Tier-2: all 4 tasks instantiate and FAIL initial visible tests
    t2_tasks = build_tier2_hard_sandbox_tasks(seed=42)
    assert len(t2_tasks) == 4, f"expected 4 tier2 tasks, got {len(t2_tasks)}"
    for _t in t2_tasks:
        assert _t.get("tier") == "tier2" and _t.get("domain") == "coding"
        assert len(_t["files"]) == 3 and _t["visible_test_file"] in _t["files"]
        with tempfile.TemporaryDirectory() as _td:
            _repo = Path(_td) / "repo"; _repo.mkdir()
            _init_git_sandbox(_repo, _t["files"])
            _vis, _hid, _err = _verify_sandbox_final(_repo, _t["visible_test_file"], _t["hidden_test_code"])
            assert not _vis, f"tier2 task {_t['task_id']} trivially passes visible tests"
    assert build_sandbox_tasks(seed=42, tier="tier2") == t2_tasks or len(build_sandbox_tasks(seed=42, tier="tier2")) == 4
    assert len(build_sandbox_tasks(seed=42, tier="all")) == 12
    assert len(build_sandbox_tasks(seed=42, tier="tier3")) == 4
    assert len(build_sandbox_tasks(seed=42)) == 4
    return {
        "ok": True,
        "schema": f"{SCHEMA}.selftest",
        "pairs_emitted": rec["pairs_emitted"],
        "chosen_advantage": pair["chosen_advantage"],
        "rejected_advantage": pair["rejected_advantage"],
        "anti_stall_verified": True,
        "wrong_acc": 0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-Turn Git-Sandbox On-Policy GRPO/DAPO RLVR Engine")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-live-cycle", action="store_true")
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--max-tasks", type=int, default=4)
    ap.add_argument("--tier", choices=["tier1", "tier2", "tier3", "all"], default="tier1")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.run_live_cycle:
        res = run_live_cycle(
            url=args.url,
            model=args.model,
            group_size=args.group_size,
            max_turns=args.max_turns,
            max_tasks=args.max_tasks,
            seed=args.seed, tier=args.tier,
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    print(json.dumps({"schema": SCHEMA, "usage": "--self-test | --run-live-cycle"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
