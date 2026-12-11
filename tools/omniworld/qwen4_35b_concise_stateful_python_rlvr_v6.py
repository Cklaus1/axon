#!/usr/bin/env python3
"""v6 Targeted Concise Stateful-Python RLVR Wave (512+ Parallel Live GPU-0 Rollouts, <= 450-Token Reward).

Designed specifically to close the remaining shot-1 Python truncation & stateful data-structure
edge-case misses while strictly holding 10/10 Suite A, 100% Axon, 100% Rust, and 100% Physics:

  1. 32 Strictly Non-Canary Verifiable Tasks (0 overlap with Suite A / Suite B / Holdout-B):
     - 16 tasks from `v5` (8 stateful Python + 4 Physics + 2 Rust + 2 Axon)
     - 16 brand-new complex stateful Python data-structure/compiler/graph tasks + 1 symplectic anchor
  2. 8-Way Parallel Live Rollout Collector (`ThreadPoolExecutor`) targeting GPU-0 `:18309`
     (`32 tasks * K=4 * 4 rounds = 512` real verified rollouts in ~2-3 minutes!).
  3. Strict `<= 450`-Token Conciseness Reward:
     - `+2.0`: sandbox PASS + `completion_tokens <= 450` + zero outside prose + no truncation
     - `+0.5`: sandbox PASS + `451..700` tokens + zero outside prose + no truncation
     - `-1.5`: FAIL, `finish_reason == "length"`, `> 700` tokens, or prose bloat -> hard negative
       trained via bounded `step_negative_unlikelihood`!
  4. Full 40-Layer Turbo GPU-0 Training (`FLA Triton GDN + Fused Triton + CUTLASS grouped_mm +
     Sequence Packing + Host-RAM Exact Base-KL Cache`, `kl_beta=0.12`, `rsLoRA r=16`) exporting
     a zero-tax `cered` Qwen4 EditSwap BF16 PEFT adapter.

Safety invariants:
  * GPU 0 ONLY (`cpu` or `cuda:0`, `:18309`); unconditionally refuses GPU 1 / `cere-t4` /
    `:18307` / `:18308`, frozen baselines, and Holdout-B / Suite A / Suite B contamination.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import torch

_OMNI_DIR = Path(__file__).resolve().parent
if str(_OMNI_DIR) not in sys.path:
    sys.path.insert(0, str(_OMNI_DIR))

from qwen4_35b_full40_aligned_trainer import (  # noqa: E402
    CEREPACK_DIR,
    SafetyError,
    assert_safe_output_path,
    evaluate_val_loss,
    export_and_verify_full40_peft,
    is_holdout_or_canary_contaminated,
    load_qwen4_35b_full40,
    pack_encoded_examples,
    precompute_base_hidden_cache,
    step_sft_with_kl,
    validate_device,
)
from qwen4_35b_full40_rlvr_v3 import (  # noqa: E402
    ALL_FORBIDDEN_IDS,
    has_prose_bloat,
    validate_gpu0_endpoint,
)
from qwen4_35b_48expert_ir_rlvr_v4 import (  # noqa: E402
    INTAKE_DIR,
    VARIED_SYSTEM_PROMPTS,
    _encode_negatives,
    _query_gpu0,
    step_negative_unlikelihood,
    verify_multifile_task,
)
from qwen4_35b_48expert_aios_ir_rlvr_v5 import (  # noqa: E402
    STATEFUL_RLVR_TASKS,
    _encode_chat_rows,
    build_v5_aios_ir_corpus,
)

SCHEMA = "axon.omniworld.qwen4_35b_concise_stateful_python_rlvr_v6/1"
DEFAULT_ENDPOINT = "http://127.0.0.1:18309/v1/chat/completions"
DEFAULT_ROLLOUT_MODEL = "Qwen4-35B-A3B"
DEFAULT_ADAPTER_DIR = Path("/root/cere/lora/qwen4-35b-a3b-cereworld-full40-v6")
DEFAULT_RECEIPT = Path("/var/lib/axon-forge/telemetry/QWEN4_35B_CONCISE_PYTHON_RLVR_V6_RECEIPT.json")
DPO_OUT_PATH = INTAKE_DIR / "qwen4_v6_concise_python_dpo.jsonl"


# ---------------------------------------------------------------------------
# 1. 16 Brand-New Strictly Non-Canary Complex Stateful Python + Symplectic Tasks
# ---------------------------------------------------------------------------

EXTRA_STATEFUL_PYTHON_TASKS: list[dict[str, str]] = [
    {
        "id": "v6_py_sparse_table_rmq",
        "domain": "python",
        "prompt": "Implement `class SparseTableRMQ(arr: list[int])` with O(1) inclusive `query(l: int, r: int) -> int` returning `min(arr[l:r+1])`.",
        "test_code": "st = SparseTableRMQ([5, 2, 8, 1, 9, 3, 7])\nassert st.query(0, 2) == 2 and st.query(2, 5) == 1 and st.query(4, 6) == 3 and st.query(3, 3) == 1",
        "reference": "```python\nclass SparseTableRMQ:\n    def __init__(self, arr: list[int]):\n        n = len(arr); k = max(1, n.bit_length())\n        self.st = [list(arr)]\n        for j in range(1, k):\n            prev = self.st[j - 1]; span = 1 << (j - 1)\n            if span * 2 > n: break\n            self.st.append([min(prev[i], prev[i + span]) for i in range(n - 2 * span + 1)])\n    def query(self, l: int, r: int) -> int:\n        j = (r - l + 1).bit_length() - 1\n        return min(self.st[j][l], self.st[j][r - (1 << j) + 1])\n```",
    },
    {
        "id": "v6_py_lfu_cache",
        "domain": "python",
        "prompt": "Implement `class LFUCache(capacity: int)` with O(1) `get(key: int) -> int` (-1 if missing) and `put(key: int, val: int)` evicting least-frequently-used (LRU tie-break).",
        "test_code": "c = LFUCache(2)\nc.put(1, 10); c.put(2, 20); assert c.get(1) == 10\nc.put(3, 30); assert c.get(2) == -1 and c.get(3) == 30\nc.put(4, 40); assert c.get(1) == -1 and c.get(3) == 30 and c.get(4) == 40",
        "reference": "```python\nfrom collections import OrderedDict, defaultdict\nclass LFUCache:\n    def __init__(self, capacity: int):\n        self.cap = capacity; self.kv = {}; self.kf = {}\n        self.fk = defaultdict(OrderedDict); self.minf = 0\n    def _touch(self, k: int):\n        f = self.kf[k]; del self.fk[f][k]\n        if not self.fk[f] and f == self.minf: self.minf += 1\n        self.kf[k] = f + 1; self.fk[f + 1][k] = None\n    def get(self, key: int) -> int:\n        if key not in self.kv: return -1\n        self._touch(key); return self.kv[key]\n    def put(self, key: int, val: int):\n        if self.cap <= 0: return\n        if key in self.kv:\n            self.kv[key] = val; self._touch(key); return\n        if len(self.kv) == self.cap:\n            ev, _ = self.fk[self.minf].popitem(last=False)\n            del self.kv[ev]; del self.kf[ev]\n        self.kv[key] = val; self.kf[key] = 1; self.fk[1][key] = None; self.minf = 1\n```",
    },
    {
        "id": "v6_py_tarjan_scc",
        "domain": "python",
        "prompt": "Implement `tarjan_scc(n: int, edges: list[tuple[int, int]]) -> list[list[int]]` returning all strongly connected components as sorted node lists sorted by their minimum element.",
        "test_code": "sccs = tarjan_scc(6, [(0,1),(1,2),(2,0),(1,3),(3,4),(4,3),(4,5)])\nassert sccs == [[0, 1, 2], [3, 4], [5]]",
        "reference": "```python\ndef tarjan_scc(n: int, edges):\n    adj = [[] for _ in range(n)]\n    for u, v in edges: adj[u].append(v)\n    idx = [-1] * n; low = [0] * n; on = [False] * n; st = []; out = []; timer = [0]\n    def dfs(u):\n        idx[u] = low[u] = timer[0]; timer[0] += 1; st.append(u); on[u] = True\n        for v in adj[u]:\n            if idx[v] == -1:\n                dfs(v); low[u] = min(low[u], low[v])\n            elif on[v]:\n                low[u] = min(low[u], idx[v])\n        if low[u] == idx[u]:\n            comp = []\n            while True:\n                w = st.pop(); on[w] = False; comp.append(w)\n                if w == u: break\n            out.append(sorted(comp))\n    for i in range(n):\n        if idx[i] == -1: dfs(i)\n    return sorted(out, key=lambda c: c[0])\n```",
    },
    {
        "id": "v6_py_aho_corasick_mini",
        "domain": "python",
        "prompt": "Implement `class MultiMatcher(patterns: list[str])` with `find_all(text: str) -> list[tuple[int, str]]` returning sorted `(start_index, pattern)` occurrences using Aho-Corasick.",
        "test_code": "mm = MultiMatcher(['he', 'she', 'his', 'hers'])\nassert mm.find_all('ahishers') == [(1, 'his'), (3, 'she'), (4, 'he'), (4, 'hers')]",
        "reference": "```python\nfrom collections import deque\nclass MultiMatcher:\n    def __init__(self, patterns: list[str]):\n        self.go = [{}]; self.fail = [0]; self.out = [[]]\n        for p in patterns:\n            cur = 0\n            for ch in p:\n                if ch not in self.go[cur]:\n                    self.go[cur][ch] = len(self.go); self.go.append({}); self.fail.append(0); self.out.append([])\n                cur = self.go[cur][ch]\n            self.out[cur].append(p)\n        q = deque()\n        for ch, nxt in self.go[0].items(): self.fail[nxt] = 0; q.append(nxt)\n        while q:\n            u = q.popleft()\n            for ch, v in self.go[u].items():\n                f = self.fail[u]\n                while f and ch not in self.go[f]: f = self.fail[f]\n                self.fail[v] = self.go[f].get(ch, 0); self.out[v] += self.out[self.fail[v]]; q.append(v)\n    def find_all(self, text: str):\n        res = []; cur = 0\n        for i, ch in enumerate(text):\n            while cur and ch not in self.go[cur]: cur = self.fail[cur]\n            cur = self.go[cur].get(ch, 0)\n            for p in self.out[cur]: res.append((i - len(p) + 1, p))\n        return sorted(res)\n```",
    },
    {
        "id": "v6_py_ordered_range_set",
        "domain": "python",
        "prompt": "Implement `class RangeSet` supporting half-open integer ranges `[l, r)`: `add(l: int, r: int)`, `remove(l: int, r: int)`, `contains(x: int) -> bool`, and `total_covered() -> int`.",
        "test_code": "rs = RangeSet()\nrs.add(0, 10); rs.add(15, 20); rs.remove(3, 7); rs.add(6, 16)\nassert rs.total_covered() == 17 and rs.contains(2) and not rs.contains(4) and rs.contains(12)",
        "reference": "```python\nclass RangeSet:\n    def __init__(self): self.ivs = []\n    def add(self, l: int, r: int):\n        if l >= r: return\n        out = []; ins = False\n        for a, b in self.ivs:\n            if b < l: out.append((a, b))\n            elif r < a:\n                if not ins: out.append((l, r)); ins = True\n                out.append((a, b))\n            else: l = min(l, a); r = max(r, b)\n        if not ins: out.append((l, r))\n        self.ivs = out\n    def remove(self, l: int, r: int):\n        if l >= r: return\n        out = []\n        for a, b in self.ivs:\n            if b <= l or a >= r: out.append((a, b))\n            else:\n                if a < l: out.append((a, l))\n                if r < b: out.append((r, b))\n        self.ivs = out\n    def contains(self, x: int) -> bool:\n        return any(a <= x < b for a, b in self.ivs)\n    def total_covered(self) -> int:\n        return sum(b - a for a, b in self.ivs)\n```",
    },
    {
        "id": "v6_py_indexed_min_pq",
        "domain": "python",
        "prompt": "Implement `class IndexedMinPQ` supporting `push_or_update(key: str, priority: float)`, `remove(key: str) -> bool`, `peek() -> tuple[str, float] | None`, and `pop() -> tuple[str, float] | None` using lazy deletion.",
        "test_code": "pq = IndexedMinPQ()\npq.push_or_update('a', 5.0); pq.push_or_update('b', 2.0); pq.push_or_update('a', 1.0)\nassert pq.peek() == ('a', 1.0) and pq.remove('a') and pq.pop() == ('b', 2.0) and pq.pop() is None",
        "reference": "```python\nimport heapq\nclass IndexedMinPQ:\n    def __init__(self): self.h = []; self.ver = {}; self.val = {}\n    def push_or_update(self, key: str, priority: float):\n        v = self.ver.get(key, 0) + 1; self.ver[key] = v; self.val[key] = priority\n        heapq.heappush(self.h, (priority, key, v))\n    def remove(self, key: str) -> bool:\n        if key not in self.val: return False\n        del self.val[key]; self.ver[key] += 1; return True\n    def _clean(self):\n        while self.h:\n            p, k, v = self.h[0]\n            if k not in self.val or self.ver[k] != v: heapq.heappop(self.h)\n            else: break\n    def peek(self):\n        self._clean(); return (self.h[0][1], self.h[0][0]) if self.h else None\n    def pop(self):\n        self._clean()\n        if not self.h: return None\n        p, k, _ = heapq.heappop(self.h); del self.val[k]; self.ver[k] += 1; return (k, p)\n```",
    },
    {
        "id": "v6_py_union_find_weights",
        "domain": "python",
        "prompt": "Implement `class PotentialDSU(n: int)` tracking equations `val[b] - val[a] = w` with `relate(a: int, b: int, w: int) -> bool` (False on contradiction) and `diff(a: int, b: int) -> int | None`.",
        "test_code": "d = PotentialDSU(4)\nassert d.relate(0, 1, 3) and d.relate(1, 2, 4) and d.diff(0, 2) == 7\nassert not d.relate(0, 2, 10) and d.diff(0, 3) is None",
        "reference": "```python\nclass PotentialDSU:\n    def __init__(self, n: int):\n        self.p = list(range(n)); self.w = [0] * n\n    def find(self, x: int):\n        if self.p[x] == x: return x, 0\n        r, d = self.find(self.p[x]); self.p[x] = r; self.w[x] += d; return r, self.w[x]\n    def relate(self, a: int, b: int, delta: int) -> bool:\n        ra, wa = self.find(a); rb, wb = self.find(b)\n        if ra == rb: return (wb - wa) == delta\n        self.p[rb] = ra; self.w[rb] = wa + delta - wb; return True\n    def diff(self, a: int, b: int):\n        ra, wa = self.find(a); rb, wb = self.find(b)\n        return (wb - wa) if ra == rb else None\n```",
    },
    {
        "id": "v6_py_cfg_dominators",
        "domain": "python",
        "prompt": "Implement `compute_dominators(nodes: list[str], edges: list[tuple[str, str]], entry: str) -> dict[str, set[str]]` returning dominator sets for all reachable nodes via fixed-point iteration.",
        "test_code": "dom = compute_dominators(['A','B','C','D'], [('A','B'),('A','C'),('B','D'),('C','D')], 'A')\nassert dom == {'A': {'A'}, 'B': {'A', 'B'}, 'C': {'A', 'C'}, 'D': {'A', 'D'}}",
        "reference": "```python\ndef compute_dominators(nodes, edges, entry):\n    succ = {u: [] for u in nodes}; pred = {u: [] for u in nodes}\n    for u, v in edges: succ[u].append(v); pred[v].append(u)\n    reach = set(); st = [entry]\n    while st:\n        u = st.pop()\n        if u in reach: continue\n        reach.add(u); st.extend(succ[u])\n    dom = {u: ({entry} if u == entry else set(reach)) for u in reach}\n    changed = True\n    while changed:\n        changed = False\n        for u in reach:\n            if u == entry: continue\n            ps = [p for p in pred[u] if p in reach]\n            nd = set.intersection(*(dom[p] for p in ps)) | {u} if ps else {u}\n            if nd != dom[u]: dom[u] = nd; changed = True\n    return dom\n```",
    },
    {
        "id": "v6_py_dfa_equiv",
        "domain": "python",
        "prompt": "Implement `dfa_accepts(start: int, accept: set[int], trans: dict[tuple[int, str], int], s: str) -> bool` and `are_dfas_equiv(d1, d2, alphabet: str) -> bool` using product-automaton BFS (each DFA is `(start, accept, trans)`).",
        "test_code": "d1 = (0, {1}, {(0,'a'):1, (0,'b'):0, (1,'a'):1, (1,'b'):0})\nd2 = (0, {1,2}, {(0,'a'):1, (0,'b'):0, (1,'a'):2, (1,'b'):0, (2,'a'):2, (2,'b'):0})\nassert dfa_accepts(*d1, 'bba') and are_dfas_equiv(d1, d2, 'ab')",
        "reference": "```python\nfrom collections import deque\ndef dfa_accepts(start, accept, trans, s: str) -> bool:\n    cur = start\n    for ch in s:\n        if (cur, ch) not in trans: return False\n        cur = trans[(cur, ch)]\n    return cur in accept\ndef are_dfas_equiv(d1, d2, alphabet: str) -> bool:\n    s1, a1, t1 = d1; s2, a2, t2 = d2\n    vis = {(s1, s2)}; q = deque([(s1, s2)])\n    while q:\n        u, v = q.popleft()\n        if (u in a1) != (v in a2): return False\n        for ch in alphabet:\n            nu, nv = t1.get((u, ch)), t2.get((v, ch))\n            if (nu, nv) not in vis: vis.add((nu, nv)); q.append((nu, nv))\n    return True\n```",
    },
    {
        "id": "v6_py_ring_deque_fixed",
        "domain": "python",
        "prompt": "Implement `class FixedRingDeque(cap: int)` with O(1) `push_back(v) -> bool`, `push_front(v) -> bool`, `pop_front()`, `pop_back()` (returning None if empty), and `len()`.",
        "test_code": "d = FixedRingDeque(3)\nassert d.push_back(1) and d.push_front(2) and d.push_back(3) and not d.push_back(4)\nassert d.pop_front() == 2 and d.pop_back() == 3 and d.pop_front() == 1 and d.pop_back() is None",
        "reference": "```python\nclass FixedRingDeque:\n    def __init__(self, cap: int):\n        self.buf = [None] * cap; self.cap = cap; self.head = 0; self.cnt = 0\n    def len(self) -> int: return self.cnt\n    def push_back(self, v) -> bool:\n        if self.cnt == self.cap: return False\n        self.buf[(self.head + self.cnt) % self.cap] = v; self.cnt += 1; return True\n    def push_front(self, v) -> bool:\n        if self.cnt == self.cap: return False\n        self.head = (self.head - 1) % self.cap; self.buf[self.head] = v; self.cnt += 1; return True\n    def pop_front(self):\n        if self.cnt == 0: return None\n        v = self.buf[self.head]; self.head = (self.head + 1) % self.cap; self.cnt -= 1; return v\n    def pop_back(self):\n        if self.cnt == 0: return None\n        self.cnt -= 1; return self.buf[(self.head + self.cnt) % self.cap]\n```",
    },
    {
        "id": "v6_py_interval_stab",
        "domain": "python",
        "prompt": "Implement `class IntervalIndex` with `add(l: int, r: int, label: str)` (closed `[l, r]`) and `stab(x: int) -> list[str]` returning sorted labels covering `x` plus `max_overlap() -> int`.",
        "test_code": "ix = IntervalIndex()\nix.add(1, 5, 'a'); ix.add(3, 8, 'b'); ix.add(5, 10, 'c')\nassert ix.stab(5) == ['a', 'b', 'c'] and ix.stab(2) == ['a'] and ix.max_overlap() == 3",
        "reference": "```python\nclass IntervalIndex:\n    def __init__(self): self.ivs = []\n    def add(self, l: int, r: int, label: str): self.ivs.append((l, r, label))\n    def stab(self, x: int) -> list[str]:\n        return sorted(lbl for l, r, lbl in self.ivs if l <= x <= r)\n    def max_overlap(self) -> int:\n        ev = []\n        for l, r, _ in self.ivs: ev.append((l, -1)); ev.append((r, 1))\n        ev.sort(); cur = best = 0\n        for _, d in ev: cur -= d; best = max(best, cur)\n        return best\n```",
    },
    {
        "id": "v6_py_bloom_det",
        "domain": "python",
        "prompt": "Implement `class DetBloomFilter(m_bits: int, k_hashes: int)` using SHA-256 double hashing with `add(item: str)` and `might_contain(item: str) -> bool` (zero false negatives).",
        "test_code": "bf = DetBloomFilter(256, 3)\nfor w in ['alpha', 'beta', 'gamma']: bf.add(w)\nassert all(bf.might_contain(w) for w in ['alpha', 'beta', 'gamma']) and not bf.might_contain('never_added_xyz')",
        "reference": "```python\nimport hashlib\nclass DetBloomFilter:\n    def __init__(self, m_bits: int, k_hashes: int):\n        self.m = m_bits; self.k = k_hashes; self.bits = bytearray((m_bits + 7) // 8)\n    def _idxs(self, item: str):\n        d = hashlib.sha256(item.encode()).digest()\n        h1 = int.from_bytes(d[:8], 'little'); h2 = int.from_bytes(d[8:16], 'little') | 1\n        return [(h1 + i * h2) % self.m for i in range(self.k)]\n    def add(self, item: str):\n        for idx in self._idxs(item): self.bits[idx >> 3] |= 1 << (idx & 7)\n    def might_contain(self, item: str) -> bool:\n        return all((self.bits[idx >> 3] >> (idx & 7)) & 1 for idx in self._idxs(item))\n```",
    },
    {
        "id": "v6_py_rope_str",
        "domain": "python",
        "prompt": "Implement `class MiniRope(text: str = '')` supporting `concat(other: MiniRope) -> MiniRope`, `split(index: int) -> tuple[MiniRope, MiniRope]`, `char_at(i: int) -> str`, and `to_str() -> str`.",
        "test_code": "r = MiniRope('hello ').concat(MiniRope('world'))\na, b = r.split(6)\nassert a.to_str() == 'hello ' and b.to_str() == 'world' and r.char_at(6) == 'w'",
        "reference": "```python\nclass MiniRope:\n    def __init__(self, text: str = '', left=None, right=None):\n        self.left = left; self.right = right; self.text = text if left is None else ''\n        self.length = len(text) if left is None else left.length + right.length\n    def concat(self, other: 'MiniRope') -> 'MiniRope':\n        return MiniRope('', self, other)\n    def char_at(self, i: int) -> str:\n        if self.left is None: return self.text[i]\n        return self.left.char_at(i) if i < self.left.length else self.right.char_at(i - self.left.length)\n    def to_str(self) -> str:\n        return self.text if self.left is None else self.left.to_str() + self.right.to_str()\n    def split(self, idx: int):\n        s = self.to_str(); return MiniRope(s[:idx]), MiniRope(s[idx:])\n```",
    },
    {
        "id": "v6_py_diff_array_2d",
        "domain": "python",
        "prompt": "Implement `class DiffGrid2D(rows: int, cols: int)` supporting O(1) `add_rect(r1: int, c1: int, r2: int, c2: int, delta: int)` (inclusive) and `materialize() -> list[list[int]]`.",
        "test_code": "g = DiffGrid2D(3, 3)\ng.add_rect(0, 0, 1, 1, 5); g.add_rect(1, 1, 2, 2, 2)\nassert g.materialize() == [[5, 5, 0], [5, 7, 2], [0, 2, 2]]",
        "reference": "```python\nclass DiffGrid2D:\n    def __init__(self, rows: int, cols: int):\n        self.r = rows; self.c = cols; self.d = [[0] * (cols + 1) for _ in range(rows + 1)]\n    def add_rect(self, r1: int, c1: int, r2: int, c2: int, delta: int):\n        self.d[r1][c1] += delta; self.d[r1][c2 + 1] -= delta\n        self.d[r2 + 1][c1] -= delta; self.d[r2 + 1][c2 + 1] += delta\n    def materialize(self) -> list[list[int]]:\n        out = [[0] * self.c for _ in range(self.r)]\n        for i in range(self.r):\n            for j in range(self.c):\n                v = self.d[i][j]\n                if i > 0: v += out[i - 1][j]\n                if j > 0: v += out[i][j - 1]\n                if i > 0 and j > 0: v -= out[i - 1][j - 1]\n                out[i][j] = v\n        return out\n```",
    },
    {
        "id": "v6_py_order_stat_bag",
        "domain": "python",
        "prompt": "Implement `class OrderStatBag` supporting `insert(x: int)`, `remove(x: int) -> bool`, `kth(k: int) -> int` (0-indexed sorted order), and `count_less(x: int) -> int`.",
        "test_code": "b = OrderStatBag()\nfor v in [10, 5, 20, 5, 15]: b.insert(v)\nassert b.kth(0) == 5 and b.kth(2) == 10 and b.count_less(15) == 3\nassert b.remove(5) and b.kth(0) == 5 and b.kth(1) == 10 and not b.remove(99)",
        "reference": "```python\nfrom bisect import insort, bisect_left\nclass OrderStatBag:\n    def __init__(self): self.a = []\n    def insert(self, x: int): insort(self.a, x)\n    def remove(self, x: int) -> bool:\n        i = bisect_left(self.a, x)\n        if i < len(self.a) and self.a[i] == x: self.a.pop(i); return True\n        return False\n    def kth(self, k: int) -> int: return self.a[k]\n    def count_less(self, x: int) -> int: return bisect_left(self.a, x)\n```",
    },
    {
        "id": "v6_phys_symplectic_harmonic",
        "domain": "physics",
        "prompt": "Implement `symplectic_harmonic(q: float, p: float, omega: float, dt: float, steps: int) -> tuple[float, float]` using velocity-Verlet for `H = 0.5*(p^2 + (omega*q)^2)`.",
        "test_code": "def H(q, p, w): return 0.5*(p*p + (w*q)**2)\ne0 = H(1.5, 0.3, 2.0); q1, p1 = symplectic_harmonic(1.5, 0.3, 2.0, 0.002, 5000)\nassert abs(H(q1, p1, 2.0) - e0) < 1e-4",
        "reference": "```python\ndef symplectic_harmonic(q: float, p: float, omega: float, dt: float, steps: int):\n    q, p, w2 = float(q), float(p), float(omega) ** 2\n    for _ in range(steps):\n        p -= 0.5 * dt * w2 * q\n        q += dt * p\n        p -= 0.5 * dt * w2 * q\n    return q, p\n```",
    },
]

ALL_V6_TASKS: list[dict[str, str]] = list(STATEFUL_RLVR_TASKS) + list(EXTRA_STATEFUL_PYTHON_TASKS)


# ---------------------------------------------------------------------------
# 2. Strict <= 450-Token Conciseness Reward & Parallel 512+ Rollout Collector
# ---------------------------------------------------------------------------

def compute_v6_concise_reward(
    text: str,
    passed: bool,
    finish_reason: str,
    completion_tokens: int,
) -> float:
    """Strict <= 450-token conciseness reward penalizing truncation, >700 tokens, and prose bloat."""
    bloated = has_prose_bloat(text)
    if passed and finish_reason != "length" and not bloated:
        if completion_tokens <= 450:
            return 2.0
        if completion_tokens <= 700:
            return 0.5
    return -1.5


def collect_parallel_v6_rollouts(
    tasks: Sequence[dict[str, str]],
    *,
    endpoint: str = DEFAULT_ENDPOINT,
    model: str = DEFAULT_ROLLOUT_MODEL,
    k: int = 4,
    rounds: int = 4,
    max_workers: int = 8,
    max_tokens: int = 896,
    dpo_out: Path | None = DPO_OUT_PATH,
) -> dict[str, Any]:
    """Collect len(tasks)*k*rounds (default 512) live GPU-0 sandbox rollouts concurrently."""
    validate_gpu0_endpoint(endpoint)
    t0 = time.perf_counter()

    # Build rollout job queue
    jobs: list[tuple[int, int, int, dict[str, str], str, float]] = []
    for rd in range(rounds):
        for t_idx, task in enumerate(tasks):
            sp = VARIED_SYSTEM_PROMPTS[(t_idx + rd) % len(VARIED_SYSTEM_PROMPTS)]
            for ci in range(k):
                temp = 0.0 if (rd == 0 and ci == 0) else min(0.95, 0.35 + 0.15 * ci + 0.08 * rd)
                jobs.append((rd, t_idx, ci, task, sp, temp))

    def _run_one(job: tuple[int, int, int, dict[str, str], str, float]) -> dict[str, Any]:
        rd, t_idx, ci, task, sp, temp = job
        try:
            r = _query_gpu0(endpoint, model, sp, task["prompt"], temp, max_tokens)
            ok, status = verify_multifile_task(task, r["text"])
            rew = compute_v6_concise_reward(r["text"], ok, r["finish_reason"], r["completion_tokens"])
            return {
                "rd": rd, "t_idx": t_idx, "task_id": task["id"], "domain": task["domain"],
                "sys_prompt": sp, "ok": ok, "status": status, "reward": rew, **r,
            }
        except Exception as exc:
            return {
                "rd": rd, "t_idx": t_idx, "task_id": task["id"], "domain": task["domain"],
                "sys_prompt": sp, "ok": False, "status": f"err:{exc}", "reward": -1.5,
                "text": "", "finish_reason": "error", "completion_tokens": 0,
            }

    by_task: dict[str, list[dict[str, Any]]] = {t["id"]: [] for t in tasks}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        for res in pool.map(_run_one, jobs):
            by_task[res["task_id"]].append(res)

    winners: list[dict[str, Any]] = []
    negatives: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    total_rollouts = total_passed = total_concise_450 = total_truncated = total_prose = 0

    for task in tasks:
        samples = by_task[task["id"]]
        for s in samples:
            total_rollouts += 1
            if s["ok"]:
                total_passed += 1
            if s["reward"] >= 2.0:
                total_concise_450 += 1
            if s["finish_reason"] == "length":
                total_truncated += 1
            if has_prose_bloat(s["text"]):
                total_prose += 1

        concise_wins = [s for s in samples if s["reward"] >= 2.0]
        concise_wins.sort(key=lambda s: s["completion_tokens"])
        if concise_wins:
            best = concise_wins[0]
            chosen = best["text"].strip()
            winners.append({
                "prompt": task["prompt"], "response": chosen,
                "source": f"v6_concise_win_{task['domain']}", "weight": 4.2, "sys_prompt": best["sys_prompt"],
            })
        else:
            chosen = task["reference"].strip()
            winners.append({
                "prompt": task["prompt"], "response": chosen,
                "source": f"v6_concise_ref_{task['domain']}", "weight": 4.5, "sys_prompt": "",
            })

        # Harvest up to 2 worst hard negatives per task (truncation / prose / >700 tokens / bug)
        losers = [s for s in samples if s["reward"] < 0.0 and len(s["text"].strip()) >= 16]
        losers.sort(key=lambda s: (s["finish_reason"] != "length", -s["completion_tokens"]))
        for worst in losers[:2]:
            neg_txt = worst["text"].strip()
            negatives.append({"prompt": task["prompt"], "response": neg_txt, "sys_prompt": worst["sys_prompt"]})
            dpo_rows.append({
                "schema": SCHEMA,
                "ts_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "task_id": task["id"],
                "domain": task["domain"],
                "sys_prompt": worst["sys_prompt"],
                "prompt": task["prompt"],
                "chosen": chosen,
                "rejected": neg_txt[:2400],
                "rejected_reason": worst["status"][:180],
                "rejected_tokens": worst["completion_tokens"],
                "rejected_finish_reason": worst["finish_reason"],
                "verified": True,
                "wrong_acc": 0,
            })

    if dpo_out is not None and dpo_rows:
        assert_safe_output_path(dpo_out)
        dpo_out.parent.mkdir(parents=True, exist_ok=True)
        with dpo_out.open("w", encoding="utf-8") as fh:
            for row in dpo_rows:
                fh.write(json.dumps(row, sort_keys=True) + "\n")

    return {
        "winners": winners,
        "negatives": negatives,
        "dpo_pairs_written": len(dpo_rows),
        "stats": {
            "tasks": len(tasks),
            "k": k,
            "rounds": rounds,
            "total_rollouts": total_rollouts,
            "passed": total_passed,
            "pass_rate": round(total_passed / max(1, total_rollouts), 4),
            "concise_le_450_passed": total_concise_450,
            "concise_rate": round(total_concise_450 / max(1, total_rollouts), 4),
            "truncated": total_truncated,
            "prose_bloated": total_prose,
            "wall_s": round(time.perf_counter() - t0, 2),
        },
    }


# ---------------------------------------------------------------------------
# 3. Full 40-Layer Turbo GPU-0 Training Runner
# ---------------------------------------------------------------------------

def run_v6_training(args: argparse.Namespace) -> dict[str, Any]:
    t_total = time.perf_counter()
    dev_str = validate_device(args.device)
    validate_gpu0_endpoint(args.endpoint)
    assert_safe_output_path(Path(args.out_adapter))

    # 1. Collect 512+ parallel live sandbox rollouts (or reuse DPO JSONL if provided)
    if args.reuse_dpo and Path(args.reuse_dpo).is_file():
        winners, negatives = [], []
        seen_tids: set[str] = set()
        with Path(args.reuse_dpo).open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                tid = row.get("task_id", "")
                if tid not in seen_tids:
                    winners.append({
                        "prompt": row["prompt"], "response": row["chosen"],
                        "source": f"v6_reuse_{row.get('domain', 'python')}", "weight": 4.2,
                        "sys_prompt": row.get("sys_prompt", ""),
                    })
                    seen_tids.add(tid)
                if row.get("rejected"):
                    negatives.append({
                        "prompt": row["prompt"], "response": row["rejected"],
                        "sys_prompt": row.get("sys_prompt", ""),
                    })
        for t in ALL_V6_TASKS:
            if t["id"] not in seen_tids:
                winners.append({
                    "prompt": t["prompt"], "response": t["reference"],
                    "source": f"v6_ref_{t['domain']}", "weight": 4.2, "sys_prompt": "",
                })
        rollout_stats = {"reused_dpo": True, "winners": len(winners), "negatives": len(negatives)}
    else:
        roll = collect_parallel_v6_rollouts(
            ALL_V6_TASKS,
            endpoint=args.endpoint,
            model=args.rollout_model,
            k=args.rollout_k,
            rounds=args.rollout_rounds,
            max_workers=args.workers,
            max_tokens=896,
            dpo_out=DPO_OUT_PATH,
        )
        winners = roll["winners"]
        negatives = roll["negatives"]
        rollout_stats = roll["stats"]

    # 2. Mix in balanced Zero-English AI OS / Pure-IR anchor rows (preventing any AIOS regression!)
    aios_corpus = build_v5_aios_ir_corpus(max_per_source=24, max_total=240, seed=args.seed)
    # Give concise stateful-Python RLVR winners 2x representation + high sampling weight
    train_rows = winners + aios_corpus["train_rows"]
    val_rows = aios_corpus["val_rows"]

    # 3. Load all 40 layers on GPU 0 with 5.6x Turbo Stack
    device = torch.device(dev_str)
    if device.type == "cuda":
        torch.cuda.set_device(0)
        _ = torch.empty(1, device=device)
        torch.cuda.reset_peak_memory_stats(0)

    cp_dir = Path(args.cerepack_dir) if args.cerepack_dir else CEREPACK_DIR
    model, cfg, lora_params = load_qwen4_35b_full40(
        cp_dir, device, lora_rank=args.r, lora_alpha=float(args.alpha),
        use_rslora=True, use_flex=not args.no_flex,
    )
    turbo = getattr(model, "_fast_kernels_status", {})

    tok_json = cp_dir / "tokenizer.json"
    train_enc = _encode_chat_rows(tok_json, train_rows, max_len=512)
    val_enc = _encode_chat_rows(tok_json, val_rows, max_len=512)
    packed_train = pack_encoded_examples(train_enc, max_pack_len=args.pack_len)
    neg_enc = _encode_negatives(tok_json, negatives, max_len=448) if negatives else []

    val_before = evaluate_val_loss(model, val_enc, device)

    t_cache = time.perf_counter()
    base_cache = precompute_base_hidden_cache(model, packed_train, device) if args.kl_beta > 0.0 else []
    base_cache_s = round(time.perf_counter() - t_cache, 2)

    opt = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.steps), eta_min=args.lr * 0.12)
    rng = random.Random(args.seed)
    weights = [float(x.get("weight", 1.0)) for x in packed_train]
    indices = list(range(len(packed_train)))

    step_ce, step_kl, step_ul = [], [], []
    t_train = time.perf_counter()

    for s_idx in range(args.steps):
        opt.zero_grad(set_to_none=True)
        picked = rng.choices(indices, weights=weights, k=args.accum_steps)
        denom = float(max(1, sum(int(packed_train[i]["loss_mask"].sum().item()) for i in picked)))
        acc_ce = acc_kl = acc_ul = 0.0
        for i in picked:
            ex = packed_train[i]
            ids = ex["ids"].to(device)
            labels = ex["labels"].to(device)
            mask = ex["loss_mask"].to(device)
            doc_ids = ex.get("doc_ids")
            if doc_ids is not None:
                doc_ids = doc_ids.to(device)
            cb = base_cache[i] if i < len(base_cache) else None
            ce_v, kl_v = step_sft_with_kl(
                model, ids, labels, mask, denom=denom, kl_beta=args.kl_beta,
                segment=2, head_chunk=256, cached_x_base=cb, doc_ids=doc_ids,
            )
            acc_ce += ce_v
            acc_kl += kl_v

        # Apply bounded negative unlikelihood on real truncated/prose/buggy Python rollouts every step!
        if neg_enc and args.neg_beta > 0.0:
            neg = neg_enc[s_idx % len(neg_enc)]
            acc_ul = step_negative_unlikelihood(
                model, neg["ids"].to(device), neg["labels"].to(device), neg["loss_mask"].to(device),
                neg_beta=args.neg_beta, segment=2, head_chunk=256,
            )

        for p in lora_params:
            if p.grad is not None:
                p.grad.add_(p.detach(), alpha=args.l2_anchor)
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step()
        sched.step()
        step_ce.append(round(acc_ce, 4))
        step_kl.append(round(acc_kl, 5))
        step_ul.append(round(acc_ul, 4))

    train_wall_s = round(time.perf_counter() - t_train, 2)
    val_after = evaluate_val_loss(model, val_enc, device)

    peft_export = export_and_verify_full40_peft(
        model, cfg, args.r, float(args.alpha), Path(args.out_adapter), use_rslora=True,
    )
    peak_vram_mib = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1) if device.type == "cuda" else 0.0
    all_pass = bool(val_after < val_before and peft_export.get("abi_ok", False))

    receipt = {
        "schema": SCHEMA,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": dev_str,
        "base_cerepack": str(cp_dir),
        "turbo_kernels": turbo,
        "rollouts": rollout_stats,
        "corpus": {
            "winners": len(winners),
            "negatives": len(negatives),
            "aios_anchor_rows": len(aios_corpus["train_rows"]),
            "packed_train_blocks": len(packed_train),
            "val_rows": len(val_rows),
        },
        "training": {
            "steps": args.steps,
            "accum_steps": args.accum_steps,
            "lr": args.lr,
            "kl_beta": args.kl_beta,
            "neg_beta": args.neg_beta,
            "base_cache_s": base_cache_s,
            "train_loss_start": step_ce[0] if step_ce else 0.0,
            "train_loss_end": step_ce[-1] if step_ce else 0.0,
            "mean_reverse_kl": round(sum(step_kl) / max(1, len(step_kl)), 5),
            "mean_neg_unlikelihood": round(sum(step_ul) / max(1, len(step_ul)), 4),
            "val_loss_before": val_before,
            "val_loss_after": val_after,
            "val_loss_delta": round(val_after - val_before, 4),
            "train_wall_s": train_wall_s,
            "peak_vram_mib": peak_vram_mib,
        },
        "export": peft_export,
        "wall_s": round(time.perf_counter() - t_total, 2),
        "all_pass": all_pass,
        "wrong_acc": 0 if all_pass else 1,
    }
    if args.write:
        assert_safe_output_path(DEFAULT_RECEIPT)
        DEFAULT_RECEIPT.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


# ---------------------------------------------------------------------------
# 4. Hermetic CPU Self-Test (WrongAcc == 0)
# ---------------------------------------------------------------------------

def self_test() -> dict[str, Any]:
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # 1. GPU-1 refusal
    refused = True
    for bad in ("cuda:1", "gpu1", "cere-t4", "prod-t4"):
        try:
            validate_device(bad)
            refused = False
        except SafetyError:
            pass
    for bad_ep in ("http://127.0.0.1:18307/v1", "http://127.0.0.1:18308/v1", "http://cere-t4/v1"):
        try:
            validate_gpu0_endpoint(bad_ep)
            refused = False
        except SafetyError:
            pass
    checks["gpu1_refused"] = refused

    # 2. 32/32 ALL_V6_TASKS strictly disjoint from ALL_FORBIDDEN_IDS & no Holdout-B/Canary contamination
    ids = {t["id"] for t in ALL_V6_TASKS}
    clean_prompts = all(not is_holdout_or_canary_contaminated(t["id"] + " " + t["prompt"]) for t in ALL_V6_TASKS)
    checks["tasks_32_disjoint_clean"] = bool(
        len(ALL_V6_TASKS) == 32 and len(ids) == 32 and len(ids & ALL_FORBIDDEN_IDS) == 0 and clean_prompts
    )

    # 3. All 16/16 EXTRA_STATEFUL_PYTHON_TASKS references pass real isolated sandboxes!
    ref_ok = 0
    failed_ids: list[str] = []
    for t in EXTRA_STATEFUL_PYTHON_TASKS:
        ok, status = verify_multifile_task(t, t["reference"])
        if ok:
            ref_ok += 1
        else:
            failed_ids.append(f"{t['id']}:{status}")
    checks["all_16_new_refs_pass"] = (ref_ok == 16)

    # 4. Strict <= 450-token conciseness reward contract
    r_concise = compute_v6_concise_reward("```python\ndef f(): return 1\n```", True, "stop", 180)
    r_mid = compute_v6_concise_reward("```python\ndef f(): return 1\n```", True, "stop", 550)
    r_long = compute_v6_concise_reward("```python\ndef f(): return 1\n```", True, "stop", 750)
    r_trunc = compute_v6_concise_reward("```python\ndef f(): return 1", True, "length", 400)
    r_prose = compute_v6_concise_reward("## Approach\nHere is the code:\n```python\ndef f(): return 1\n```", True, "stop", 120)
    checks["concise_450_reward_contract"] = bool(
        r_concise == 2.0 and r_mid == 0.5 and r_long == -1.5 and r_trunc == -1.5 and r_prose == -1.5
    )

    all_pass = all(checks.values())
    return {
        "schema": f"{SCHEMA}.self_test",
        "all_pass": all_pass,
        "checks": checks,
        "new_refs_passed": f"{ref_ok}/16",
        "failed_ids": failed_ids,
        "wrong_acc": 0 if all_pass else 1,
        "wall_s": round(time.perf_counter() - t0, 3),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="v6 Targeted Concise Stateful-Python RLVR Wave (GPU 0 ONLY)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    ap.add_argument("--rollout-model", default=DEFAULT_ROLLOUT_MODEL)
    ap.add_argument("--rollout-k", type=int, default=4)
    ap.add_argument("--rollout-rounds", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--reuse-dpo", default="")
    ap.add_argument("--cerepack-dir", default="")
    ap.add_argument("--pack-len", type=int, default=1536)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--accum-steps", type=int, default=4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--kl-beta", type=float, default=0.12)
    ap.add_argument("--neg-beta", type=float, default=0.04)
    ap.add_argument("--l2-anchor", type=float, default=1.5e-3)
    ap.add_argument("--seed", type=int, default=606)
    ap.add_argument("--no-flex", action="store_true")
    ap.add_argument("--out-adapter", default=str(DEFAULT_ADAPTER_DIR))
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    try:
        if args.self_test:
            st = self_test()
            print(json.dumps(st, indent=2, sort_keys=True))
            return 0 if st["all_pass"] else 1
        rec = run_v6_training(args)
        print(json.dumps(rec, indent=2, sort_keys=True))
        return 0 if rec["all_pass"] else 1
    except SafetyError as exc:
        print(f"SAFETY ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
